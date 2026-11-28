"""Append-only, hash-chained order journal (blueprint 3.4 and SEC-06).

Every intent, risk decision, order, cancel and close the executor handles is
written here before and after it reaches the exchange, including guard
rejections, drill blocks and dry-run orders.

File format: one JSON object per line (JSONL)::

    {"seq": 1, "prev_hash": "000...0", "entry_hash": "<sha256>", "ts": "...",
     "trace_id": "...", "kind": "order", "payload": {...},
     "client_order_id": "0x...", "exchange_response": {...}, "hmac": "<hex>"}

- ``entry_hash`` is the SHA-256 of the canonical JSON of every field except
  ``entry_hash`` and ``hmac``. ``prev_hash`` is the previous entry's
  ``entry_hash`` (64 zeros for the first entry), so editing, inserting,
  deleting or reordering any line breaks the chain.
- With a key file (``ORDER_JOURNAL_KEY_FILE``, owner-only, at least 32 bytes)
  each entry also carries ``hmac = HMAC-SHA256(key, entry_hash)``. Without the
  key an attacker who can write the file can rebuild a valid chain; with it
  they cannot. Keep the key off the trading host's writable paths if you can
  (systemd ``LoadCredential=``).
- Each append takes an exclusive ``flock`` on the file, writes one line and
  calls ``fsync``, so several processes (trader, emergency CLI) can share it.

Environment:

``ORDER_JOURNAL_PATH``        journal file (default ``runtime/journal/orders.jsonl``)
``ORDER_JOURNAL_KEY_FILE``    HMAC key file; required in strict mode
``ORDER_JOURNAL_ENABLED``     ``false`` turns the journal off, honoured only
                              in relaxed mode (explicit dev/test, no live trading)
``ORDER_JOURNAL_SHIP_DIR``    local-directory sink for :func:`ship_pending`
``ORDER_JOURNAL_SHIP_URL``    HTTP sink for :func:`ship_pending`
``ORDER_JOURNAL_SHIP_CURSOR_PATH``  last shipped ``seq`` (default ``<journal>.shipped``)

Off-host shipping: :func:`ship_pending` copies entries newer than the cursor
to a sink and advances the cursor (``python -m market_agent.execution journal
ship``, run from a timer every minute). Production targets:

- **S3 with Object Lock** (compliance mode, retention >= the audit retention
  period, 1-7 years for finance): point the HTTP sink at a small uploader, or
  mount a bucket and use the directory sink; Object Lock makes the copy
  immutable even for the account owner.
- **Remote syslog** (RFC 5424 over TLS) to a log host the trading host cannot
  rewrite: forward the directory sink's files with rsyslog ``imfile``.

The off-host copy is what makes tampering on the trading host detectable after
the fact: verify both copies and compare the last ``entry_hash``.
"""

from __future__ import annotations

import hashlib
import hmac as _hmac
import json
import logging
import os
import stat
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Protocol, Sequence

try:  # POSIX only; the journal is a Linux production component.
    import fcntl
except ImportError:  # pragma: no cover - Windows development machines
    fcntl = None  # type: ignore[assignment]

from market_agent.security.environment import is_strict

_logger = logging.getLogger("market_agent.execution.order_journal")

DEFAULT_JOURNAL_PATH = "runtime/journal/orders.jsonl"
GENESIS_HASH = "0" * 64
_HASHED_FIELDS = ("seq", "prev_hash", "ts", "trace_id", "kind", "payload", "client_order_id", "exchange_response")

KINDS = frozenset({
    "intent",
    "risk_decision",
    "drill_blocked",
    "untraced_order_refused",
    "order",
    "cancel",
    "close",
    "leverage",
    "halt",
    "note",
})


class JournalError(RuntimeError):
    """The journal could not be written or read."""


def _truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def journal_required(env: Optional[Mapping[str, str]] = None) -> bool:
    """True in strict mode (:func:`~market_agent.security.environment.is_strict`): the journal
    cannot be turned off and must be HMAC-signed (``ORDER_JOURNAL_KEY_FILE``)."""
    return is_strict(env)


def journal_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    source = os.environ if env is None else env
    if journal_required(source):
        return True
    raw = str(source.get("ORDER_JOURNAL_ENABLED", "") or "").strip()
    return True if not raw else _truthy(raw)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def compute_entry_hash(entry: Mapping[str, Any]) -> str:
    body = {name: entry.get(name) for name in _HASHED_FIELDS}
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


def compute_hmac(key: bytes, entry_hash: str) -> str:
    return _hmac.new(key, entry_hash.encode("ascii"), hashlib.sha256).hexdigest()


def load_hmac_key(path_text: str) -> bytes:
    """Read the HMAC key. The file must be a regular, owner-only file of >= 32 bytes."""
    path = Path(path_text).expanduser()
    try:
        info = path.stat()
    except OSError as exc:
        raise JournalError(f"ORDER_JOURNAL_KEY_FILE {path} is unreadable: {exc.strerror}") from None
    if not stat.S_ISREG(info.st_mode):
        raise JournalError(f"ORDER_JOURNAL_KEY_FILE {path} is not a regular file")
    if info.st_mode & 0o077:
        raise JournalError(f"ORDER_JOURNAL_KEY_FILE {path} must be owner-only (chmod 600)")
    key = path.read_bytes().strip()
    if len(key) < 32:
        raise JournalError("ORDER_JOURNAL_KEY_FILE must hold at least 32 bytes")
    return key


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value: Any) -> Any:
    """Round-trip through JSON so the stored entry equals what is hashed."""
    return json.loads(_canonical(value)) if value is not None else None


class JournalSink(Protocol):
    """Where :func:`ship_pending` copies entries. ``ship`` must raise on failure."""

    name: str

    def ship(self, entries: Sequence[Mapping[str, Any]]) -> None:
        ...


class LocalDirectorySink:
    """Append entries to ``<directory>/<journal name>`` and fsync.

    Use a directory on another host (NFS, a mounted Object Lock bucket, or a
    path an rsyslog ``imfile`` forwarder reads).
    """

    name = "directory"

    def __init__(self, directory: str | os.PathLike[str], filename: str = "orders.jsonl") -> None:
        self.directory = Path(directory)
        self.filename = filename

    def ship(self, entries: Sequence[Mapping[str, Any]]) -> None:
        if not entries:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        target = self.directory / self.filename
        data = "".join(_canonical(dict(entry)) + "\n" for entry in entries)
        fd = os.open(str(target), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, data.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)


class HttpSink:
    """POST entries as JSON lines to a collector (stub for an S3 or syslog relay).

    The body is signed with ``X-Journal-Signature: sha256=<hmac>`` when a key
    is given, so the collector can refuse forged batches.
    """

    name = "http"

    def __init__(self, url: str, *, key: Optional[bytes] = None, timeout: float = 10.0, session: Any = None) -> None:
        self.url = url
        self.key = key
        self.timeout = timeout
        self._session = session

    def ship(self, entries: Sequence[Mapping[str, Any]]) -> None:
        if not entries:
            return
        body = "".join(_canonical(dict(entry)) + "\n" for entry in entries).encode("utf-8")
        headers = {"Content-Type": "application/x-ndjson"}
        if self.key:
            headers["X-Journal-Signature"] = "sha256=" + _hmac.new(self.key, body, hashlib.sha256).hexdigest()
        session = self._session
        if session is None:
            import requests

            session = requests.Session()
        response = session.post(self.url, data=body, headers=headers, timeout=self.timeout)
        response.raise_for_status()


@dataclass
class VerifyResult:
    ok: bool
    entries: int
    last_seq: int = 0
    last_hash: str = GENESIS_HASH
    errors: List[Dict[str, Any]] = field(default_factory=list)
    hmac_checked: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "entries": self.entries,
            "last_seq": self.last_seq,
            "last_hash": self.last_hash,
            "hmac_checked": self.hmac_checked,
            "errors": list(self.errors),
        }


class OrderJournal:
    """Append-only hash-chained JSONL journal. Thread- and process-safe appends."""

    def __init__(self, path: str | os.PathLike[str] = DEFAULT_JOURNAL_PATH, *, hmac_key: Optional[bytes] = None) -> None:
        self.path = Path(path)
        self._key = hmac_key
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "OrderJournal":
        source = os.environ if env is None else env
        path = str(source.get("ORDER_JOURNAL_PATH", "") or DEFAULT_JOURNAL_PATH)
        key_file = str(source.get("ORDER_JOURNAL_KEY_FILE", "") or "").strip()
        if not key_file and journal_required(source):
            raise JournalError("ORDER_JOURNAL_KEY_FILE is required in strict mode (production-like or live trading)")
        key = load_hmac_key(key_file) if key_file else None
        return cls(path, hmac_key=key)

    @property
    def signed(self) -> bool:
        return self._key is not None

    @property
    def hmac_key(self) -> Optional[bytes]:
        return self._key

    # ------------------------------------------------------------------ writing

    def _tail(self, handle: Any) -> tuple[int, str]:
        """Seq and hash of the last complete line of an open (locked) file."""
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        if size == 0:
            return 0, GENESIS_HASH
        chunk = 4096
        data = b""
        position = size
        while position > 0:
            step = min(chunk, position)
            position -= step
            handle.seek(position)
            data = handle.read(step) + data
            lines = data.rstrip(b"\n").split(b"\n")
            if len(lines) > 1 or position == 0:
                last = lines[-1]
                break
            chunk *= 2
        else:  # pragma: no cover - loop always breaks
            last = data
        try:
            entry = json.loads(last.decode("utf-8"))
            return int(entry["seq"]), str(entry["entry_hash"])
        except (ValueError, KeyError, TypeError) as exc:
            raise JournalError("journal tail is corrupt; run `journal verify`") from exc

    def append(
        self,
        kind: str,
        payload: Optional[Mapping[str, Any]] = None,
        *,
        trace_id: str = "",
        client_order_id: str = "",
        exchange_response: Any = None,
    ) -> Dict[str, Any]:
        """Write one entry (fsynced) and return it. Raises :class:`JournalError`."""
        if kind not in KINDS:
            raise JournalError(f"unknown journal kind {kind!r}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            try:
                fd = os.open(str(self.path), os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
            except OSError as exc:
                raise JournalError(f"journal {self.path} cannot be opened: {exc.strerror}") from None
            try:
                with os.fdopen(fd, "r+b", buffering=0) as handle:
                    if fcntl is not None:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                    try:
                        last_seq, last_hash = self._tail(handle)
                        entry: Dict[str, Any] = {
                            "seq": last_seq + 1,
                            "prev_hash": last_hash,
                            "ts": _now_iso(),
                            "trace_id": str(trace_id or ""),
                            "kind": kind,
                            "payload": _json_safe(dict(payload or {})),
                            "client_order_id": str(client_order_id or ""),
                            "exchange_response": _json_safe(exchange_response),
                        }
                        entry["entry_hash"] = compute_entry_hash(entry)
                        if self._key is not None:
                            entry["hmac"] = compute_hmac(self._key, entry["entry_hash"])
                        handle.seek(0, os.SEEK_END)
                        handle.write((_canonical(entry) + "\n").encode("utf-8"))
                        os.fsync(handle.fileno())
                    finally:
                        if fcntl is not None:
                            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError as exc:
                raise JournalError(f"journal {self.path} write failed: {exc.strerror}") from None
        return entry

    # ------------------------------------------------------------------ reading

    def iter_entries(self, *, after_seq: int = 0) -> Iterator[Dict[str, Any]]:
        """Yield parsed entries with ``seq > after_seq``; unparseable lines are skipped."""
        try:
            handle = self.path.open("r", encoding="utf-8")
        except FileNotFoundError:
            return
        with handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                if isinstance(entry, dict) and int(entry.get("seq", 0) or 0) > after_seq:
                    yield entry

    def tail(self, count: int = 20) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        for entry in self.iter_entries():
            entries.append(entry)
            if len(entries) > count:
                entries.pop(0)
        return entries

    def verify(self, *, require_hmac: Optional[bool] = None) -> VerifyResult:
        """Check every line: JSON, contiguous seq, prev_hash link, entry_hash, HMAC."""
        check_hmac = self._key is not None if require_hmac is None else bool(require_hmac)
        result = VerifyResult(ok=True, entries=0, hmac_checked=check_hmac)
        if check_hmac and self._key is None:
            result.ok = False
            result.errors.append({"line": 0, "reason": "hmac verification requested but no key loaded"})
            return result
        try:
            handle = self.path.open("r", encoding="utf-8")
        except FileNotFoundError:
            return result
        expected_prev = GENESIS_HASH
        expected_seq = 1
        with handle:
            for line_no, line in enumerate(handle, start=1):
                text = line.rstrip("\n")
                if not text.strip():
                    result.errors.append({"line": line_no, "reason": "blank line"})
                    continue
                try:
                    entry = json.loads(text)
                    if not isinstance(entry, dict):
                        raise ValueError("not an object")
                except ValueError:
                    result.errors.append({"line": line_no, "reason": "not valid JSON"})
                    continue
                result.entries += 1
                seq = entry.get("seq")
                if seq != expected_seq:
                    result.errors.append({"line": line_no, "seq": seq, "reason": f"seq {seq} where {expected_seq} expected"})
                if entry.get("prev_hash") != expected_prev:
                    result.errors.append({"line": line_no, "seq": seq, "reason": "prev_hash does not match the previous entry"})
                recomputed = compute_entry_hash(entry)
                if entry.get("entry_hash") != recomputed:
                    result.errors.append({"line": line_no, "seq": seq, "reason": "entry_hash does not match the entry content"})
                if check_hmac and self._key is not None:
                    supplied = str(entry.get("hmac", "") or "")
                    if not supplied or not _hmac.compare_digest(supplied, compute_hmac(self._key, str(entry.get("entry_hash", "")))):
                        result.errors.append({"line": line_no, "seq": seq, "reason": "hmac missing or invalid"})
                expected_prev = str(entry.get("entry_hash", ""))
                expected_seq = (seq if isinstance(seq, int) else expected_seq) + 1
                result.last_seq = seq if isinstance(seq, int) else result.last_seq
                result.last_hash = expected_prev
        result.ok = not result.errors
        return result


# ---------------------------------------------------------------------- shipping


def _cursor_path(journal: OrderJournal, env: Mapping[str, str]) -> Path:
    configured = str(env.get("ORDER_JOURNAL_SHIP_CURSOR_PATH", "") or "").strip()
    return Path(configured) if configured else journal.path.with_name(journal.path.name + ".shipped")


def sinks_from_env(env: Optional[Mapping[str, str]] = None, *, key: Optional[bytes] = None) -> List[JournalSink]:
    source = os.environ if env is None else env
    sinks: List[JournalSink] = []
    directory = str(source.get("ORDER_JOURNAL_SHIP_DIR", "") or "").strip()
    if directory:
        sinks.append(LocalDirectorySink(directory))
    url = str(source.get("ORDER_JOURNAL_SHIP_URL", "") or "").strip()
    if url:
        sinks.append(HttpSink(url, key=key))
    return sinks


def ship_pending(
    journal: OrderJournal,
    sinks: Iterable[JournalSink],
    *,
    cursor_path: Optional[Path] = None,
    batch_size: int = 500,
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, Any]:
    """Copy entries newer than the cursor to every sink; advance the cursor only on success."""
    source = os.environ if env is None else env
    cursor = cursor_path or _cursor_path(journal, source)
    sink_list = list(sinks)
    if not sink_list:
        return {"ok": False, "shipped": 0, "error": "no sink configured (ORDER_JOURNAL_SHIP_DIR or ORDER_JOURNAL_SHIP_URL)"}
    try:
        shipped_seq = int(json.loads(cursor.read_text(encoding="utf-8")).get("seq", 0))
    except FileNotFoundError:
        shipped_seq = 0
    except (OSError, ValueError, AttributeError):
        return {"ok": False, "shipped": 0, "error": f"ship cursor {cursor} is unreadable"}
    pending = list(journal.iter_entries(after_seq=shipped_seq))
    shipped = 0
    for start in range(0, len(pending), max(1, batch_size)):
        batch = pending[start:start + batch_size]
        for sink in sink_list:
            try:
                sink.ship(batch)
            except Exception as exc:  # report and stop, cursor stays put
                return {"ok": False, "shipped": shipped, "cursor": shipped_seq, "sink": sink.name,
                        "error": f"{type(exc).__name__}"}
        shipped_seq = int(batch[-1]["seq"])
        shipped += len(batch)
        cursor.parent.mkdir(parents=True, exist_ok=True)
        tmp = cursor.with_name(cursor.name + ".tmp")
        tmp.write_text(json.dumps({"seq": shipped_seq, "ts": _now_iso()}), encoding="utf-8")
        os.replace(tmp, cursor)
    return {"ok": True, "shipped": shipped, "cursor": shipped_seq, "sinks": [sink.name for sink in sink_list]}


# ---------------------------------------------------------------------- process-wide default

_default_lock = threading.Lock()
_default_signature: Optional[tuple[str, str]] = None
_default_journal: Optional[OrderJournal] = None


def default_journal() -> Optional[OrderJournal]:
    """The journal for this process's environment, or ``None`` when disabled.

    Re-resolved when the relevant environment changes, so tests that point
    ``ORDER_JOURNAL_PATH`` at a temporary directory get their own file.
    Raises :class:`JournalError` when the key file is configured but unusable.
    """
    if not journal_enabled():
        return None
    signature = (
        os.environ.get("ORDER_JOURNAL_PATH", ""),
        os.environ.get("ORDER_JOURNAL_KEY_FILE", ""),
    )
    global _default_signature, _default_journal
    with _default_lock:
        if _default_journal is None or _default_signature != signature:
            _default_journal = OrderJournal.from_env()
            _default_signature = signature
        return _default_journal
