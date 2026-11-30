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
``ORDER_JOURNAL_SHIP_CURSOR_PATH``  last shipped ``seq`` and ``entry_hash`` (default ``<journal>.shipped``)
``ORDER_JOURNAL_ANCHOR_PATH`` high-water anchor (default ``<journal>.anchor``);
                              put it outside the journal directory if you can

High-water mark: the hash chain alone cannot see the *last* entries being cut
off, or the whole file being deleted (what is left is still a valid chain).
Every append therefore also records ``{seq, entry_hash}`` of the new entry in
the anchor file (HMAC-signed with the journal key when there is one), and
every ship records the same for the last shipped entry in the ship cursor.
:meth:`OrderJournal.verify` fails when the journal ends below either mark,
when the entry at a mark has another hash, or when the file is missing after
writes. Sequence numbers never go backwards: an append after truncation
continues from the highest mark, so the gap stays visible in every later
verify and new entries are never hidden below the ship cursor.
``python -m market_agent.execution journal verify --against <dir>`` also
compares the journal with the off-host copy shipped to ``<dir>``.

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
    # Blueprint 3.4: the TradeIntent of a live-engine (legacy) decision that
    # leads to an order (intent_id, expires_at, data_snapshot_ids).
    "trade_intent",
    "risk_decision",
    "drill_blocked",
    "untraced_order_refused",
    "order",
    "cancel",
    "close",
    "leverage",
    "halt",
    "note",
    # Convergence shadow (blueprint 3.5): a governed intent that was NOT
    # executed, and the legacy decision for the same trace.
    "shadow_intent",
    "legacy_decision",
    # AGT-04: a person's decision on an approval request (approved, rejected,
    # cancelled or refused by the re-check, consumed by the executor), with
    # the approver principal, the admin nonce id and the prices used.
    "approval_decision",
    # SAFE-03: every request to the signer daemon, signed or refused, with
    # its policy decision and the peer uid.
    "signature",
    # SAFE-07: an order refused because this trader does not hold the lease.
    "fencing_refused",
    "halt_control",  # SAFE-02 / 6.5: halts, two-person resume requests, approvals and refusals.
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

    def __init__(self, url: str, *, key: Optional[bytes] = None, timeout: float = 10.0, session: Any = None,
                 journal_name: str = "") -> None:
        self.url = url
        self.key = key
        self.timeout = timeout
        self._session = session
        self.journal_name = journal_name

    def ship(self, entries: Sequence[Mapping[str, Any]]) -> None:
        if not entries:
            return
        body = "".join(_canonical(dict(entry)) + "\n" for entry in entries).encode("utf-8")
        headers = {"Content-Type": "application/x-ndjson"}
        if self.journal_name:
            headers["X-Journal-Name"] = self.journal_name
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
    high_water: Dict[str, Any] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "entries": self.entries,
            "last_seq": self.last_seq,
            "last_hash": self.last_hash,
            "hmac_checked": self.hmac_checked,
            "high_water": dict(self.high_water),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


def _read_mark(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    """A high-water mark file ``{"seq", "entry_hash", ...}``; ``{}`` when unreadable, ``None`` when absent."""
    if path is None:
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        return {}
    return dict(data) if isinstance(data, dict) else {}


def _mark_seq(mark: Optional[Mapping[str, Any]]) -> int:
    try:
        return int((mark or {}).get("seq", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _anchor_mac(key: bytes, seq: int, entry_hash: str) -> str:
    return _hmac.new(key, f"anchor:{seq}:{entry_hash}".encode("ascii", "replace"), hashlib.sha256).hexdigest()


def _write_mark(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, json.dumps(dict(data), sort_keys=True).encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, path)


class OrderJournal:
    """Append-only hash-chained JSONL journal. Thread- and process-safe appends."""

    def __init__(self, path: str | os.PathLike[str] = DEFAULT_JOURNAL_PATH, *, hmac_key: Optional[bytes] = None,
                 anchor_path: Optional[str | os.PathLike[str]] = None,
                 cursor_path: Optional[str | os.PathLike[str]] = None) -> None:
        self.path = Path(path)
        self._key = hmac_key
        self._lock = threading.Lock()
        self.anchor_path = Path(anchor_path) if anchor_path else self.path.with_name(self.path.name + ".anchor")
        self.cursor_path = Path(cursor_path) if cursor_path else self.path.with_name(self.path.name + ".shipped")

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "OrderJournal":
        source = os.environ if env is None else env
        path = str(source.get("ORDER_JOURNAL_PATH", "") or DEFAULT_JOURNAL_PATH)
        key_file = str(source.get("ORDER_JOURNAL_KEY_FILE", "") or "").strip()
        if not key_file and journal_required(source):
            raise JournalError("ORDER_JOURNAL_KEY_FILE is required in strict mode (production-like or live trading)")
        key = load_hmac_key(key_file) if key_file else None
        anchor = str(source.get("ORDER_JOURNAL_ANCHOR_PATH", "") or "").strip() or None
        cursor = str(source.get("ORDER_JOURNAL_SHIP_CURSOR_PATH", "") or "").strip() or None
        return cls(path, hmac_key=key, anchor_path=anchor, cursor_path=cursor)

    # ------------------------------------------------------------------ high-water marks

    def anchor(self) -> Optional[Dict[str, Any]]:
        return _read_mark(self.anchor_path)

    def ship_cursor(self) -> Optional[Dict[str, Any]]:
        return _read_mark(self.cursor_path)

    def _high_water(self) -> tuple[int, str]:
        """Highest ``(seq, entry_hash)`` recorded outside the journal file itself."""
        best_seq, best_hash = 0, GENESIS_HASH
        for mark in (self.anchor(), self.ship_cursor()):
            seq = _mark_seq(mark)
            if seq > best_seq:
                best_seq, best_hash = seq, str((mark or {}).get("entry_hash", "") or GENESIS_HASH)
        return best_seq, best_hash

    def _write_anchor(self, seq: int, entry_hash: str) -> None:
        data: Dict[str, Any] = {"seq": seq, "entry_hash": entry_hash, "ts": _now_iso()}
        if self._key is not None:
            data["hmac"] = _anchor_mac(self._key, seq, entry_hash)
        _write_mark(self.anchor_path, data)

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
                        # Never go backwards: after a truncation (or a deleted
                        # file) continue above the anchor and the ship cursor,
                        # so the gap stays visible and nothing new is hidden
                        # below what was already shipped.
                        mark_seq, mark_hash = self._high_water()
                        if mark_seq > last_seq:
                            _logger.error("order journal %s ends at seq %s below its high-water mark %s; "
                                          "continuing from the mark", self.path, last_seq, mark_seq)
                            last_seq, last_hash = mark_seq, mark_hash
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
                        self._write_anchor(int(entry["seq"]), str(entry["entry_hash"]))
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
            self._check_high_water(result, {}, missing=True)
            result.ok = not result.errors
            return result
        hashes: Dict[int, str] = {}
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
                if isinstance(seq, int):
                    hashes[seq] = expected_prev
        self._check_high_water(result, hashes, missing=False)
        result.ok = not result.errors
        return result

    def _check_high_water(self, result: VerifyResult, hashes: Mapping[int, str], *, missing: bool) -> None:
        """The journal must reach the anchor and the ship cursor, with the same hashes there."""
        anchor = self.anchor()
        cursor = self.ship_cursor()
        result.high_water = {"anchor": anchor, "ship_cursor": cursor}
        for name, mark in (("anchor", anchor), ("ship cursor", cursor)):
            if mark is None:
                continue
            if not mark or "seq" not in mark:
                result.errors.append({"line": 0, "reason": f"{name} is unreadable"})
                continue
            seq = _mark_seq(mark)
            mark_hash = str(mark.get("entry_hash", "") or "")
            if name == "anchor" and self._key is not None and mark_hash:
                supplied = str(mark.get("hmac", "") or "")
                if not supplied or not _hmac.compare_digest(supplied, _anchor_mac(self._key, seq, mark_hash)):
                    result.errors.append({"line": 0, "seq": seq, "reason": "anchor hmac missing or invalid"})
            if seq <= 0:
                continue
            if missing:
                result.errors.append({"line": 0, "seq": seq,
                                      "reason": f"journal file is missing but its {name} records seq {seq}"})
            elif result.last_seq < seq:
                result.errors.append({"line": 0, "seq": seq, "reason": (
                    f"journal ends at seq {result.last_seq}, below its {name} seq {seq} "
                    "(entries were removed from the end)")})
            elif mark_hash and seq in hashes and hashes[seq] != mark_hash:
                result.errors.append({"line": 0, "seq": seq,
                                      "reason": f"entry {seq} has a different hash than its {name} recorded"})
            elif mark_hash and seq not in hashes:
                result.errors.append({"line": 0, "seq": seq, "reason": f"entry {seq} recorded by the {name} is missing"})
        if anchor is None and result.entries:
            result.warnings.append(f"no high-water anchor at {self.anchor_path}: truncation of the last entries "
                                   "cannot be detected on this host (compare with the off-host copy)")

    def verify_against(self, directory: str | os.PathLike[str], *, filename: str = "",
                       require_hmac: Optional[bool] = None) -> VerifyResult:
        """Verify this journal and compare it with the off-host copy in ``directory``.

        The copy must itself verify, every entry in it must be in this journal
        with the same ``entry_hash``, and this journal must not end below the
        copy. Entries newer than the copy are only "not yet shipped".
        """
        local = self.verify(require_hmac=require_hmac)
        target = Path(directory) / (filename or "orders.jsonl")
        if not filename and not target.exists() and (Path(directory) / self.path.name).exists():
            target = Path(directory) / self.path.name
        remote_journal = OrderJournal(target, hmac_key=self._key, anchor_path=target.with_name(target.name + ".anchor"),
                                      cursor_path=target.with_name(target.name + ".shipped"))
        local.high_water["offsite"] = {"path": str(target)}
        if not target.exists():
            shipped = _mark_seq(self.ship_cursor())
            if shipped > 0 or local.entries:
                local.errors.append({"line": 0, "reason": f"off-host copy {target} is missing"})
            local.ok = not local.errors
            return local
        remote = remote_journal.verify(require_hmac=require_hmac)
        local.high_water["offsite"].update({"last_seq": remote.last_seq, "entries": remote.entries,
                                            "last_hash": remote.last_hash})
        for error in remote.errors:
            local.errors.append({**error, "reason": f"off-host copy: {error.get('reason')}"})
        local_hashes = {int(e["seq"]): str(e.get("entry_hash", "")) for e in self.iter_entries()
                        if isinstance(e.get("seq"), int)}
        for entry in remote_journal.iter_entries():
            seq = entry.get("seq")
            if not isinstance(seq, int):
                continue
            if seq not in local_hashes:
                local.errors.append({"line": 0, "seq": seq, "reason": f"entry {seq} is in the off-host copy but not here"})
            elif local_hashes[seq] != str(entry.get("entry_hash", "")):
                local.errors.append({"line": 0, "seq": seq, "reason": f"entry {seq} differs from the off-host copy"})
        if remote.last_seq > local.last_seq:
            local.errors.append({"line": 0, "seq": remote.last_seq, "reason": (
                f"journal ends at seq {local.last_seq}, below the off-host copy's seq {remote.last_seq}")})
        elif local.last_seq > remote.last_seq:
            local.warnings.append(f"{local.last_seq - remote.last_seq} entries not yet shipped")
        local.ok = not local.errors
        return local


# ---------------------------------------------------------------------- shipping


def _cursor_path(journal: OrderJournal, env: Mapping[str, str]) -> Path:
    configured = str(env.get("ORDER_JOURNAL_SHIP_CURSOR_PATH", "") or "").strip()
    return Path(configured) if configured else journal.cursor_path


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


# The signer daemon's own journal (SAFE-03, kind ``signature``) is a second
# hash-chained file with its own key, written by the signer's user. It is
# shipped and verified by the same timer as the order journal:
#
# ``SIGNER_JOURNAL_PATH``               the signer journal (the signer unit's ORDER_JOURNAL_PATH)
# ``SIGNER_JOURNAL_KEY_FILE``           its HMAC key (the signer's ORDER_JOURNAL_KEY_FILE); required in strict mode
# ``SIGNER_JOURNAL_ANCHOR_PATH``        its high-water anchor (default ``<journal>.anchor``)
# ``SIGNER_JOURNAL_SHIP_CURSOR_PATH``   its ship cursor (default ``<journal>.shipped``); point it at a
#                                       path the shipping user can write
# ``SIGNER_JOURNAL_SHIP_DIR``           directory sink (default ``ORDER_JOURNAL_SHIP_DIR``), file
#                                       ``signer-journal.jsonl`` next to the order journal copy
# ``SIGNER_JOURNAL_SHIP_URL``           HTTP sink (default ``ORDER_JOURNAL_SHIP_URL``); batches carry
#                                       ``X-Journal-Name: signer``

SIGNER_SHIP_FILENAME = "signer-journal.jsonl"
JOURNAL_NAMES = ("orders", "signer", "hedge")


def signer_journal_configured(env: Optional[Mapping[str, str]] = None) -> bool:
    source = os.environ if env is None else env
    return bool(str(source.get("SIGNER_JOURNAL_PATH", "") or "").strip())


def signer_journal_from_env(env: Optional[Mapping[str, str]] = None) -> OrderJournal:
    """The signer journal named by ``SIGNER_JOURNAL_*``. Raises :class:`JournalError` when unusable."""
    source = os.environ if env is None else env
    path = str(source.get("SIGNER_JOURNAL_PATH", "") or "").strip()
    if not path:
        raise JournalError("SIGNER_JOURNAL_PATH is not set")
    key_file = str(source.get("SIGNER_JOURNAL_KEY_FILE", "") or "").strip()
    if not key_file and journal_required(source):
        raise JournalError("SIGNER_JOURNAL_KEY_FILE is required in strict mode (production-like or live trading)")
    key = load_hmac_key(key_file) if key_file else None
    anchor = str(source.get("SIGNER_JOURNAL_ANCHOR_PATH", "") or "").strip() or None
    cursor = str(source.get("SIGNER_JOURNAL_SHIP_CURSOR_PATH", "") or "").strip() or None
    return OrderJournal(path, hmac_key=key, anchor_path=anchor, cursor_path=cursor)


def signer_sinks_from_env(env: Optional[Mapping[str, str]] = None, *, key: Optional[bytes] = None) -> List[JournalSink]:
    source = os.environ if env is None else env
    sinks: List[JournalSink] = []
    directory = (str(source.get("SIGNER_JOURNAL_SHIP_DIR", "") or "").strip()
                 or str(source.get("ORDER_JOURNAL_SHIP_DIR", "") or "").strip())
    if directory:
        sinks.append(LocalDirectorySink(directory, SIGNER_SHIP_FILENAME))
    url = (str(source.get("SIGNER_JOURNAL_SHIP_URL", "") or "").strip()
           or str(source.get("ORDER_JOURNAL_SHIP_URL", "") or "").strip())
    if url:
        sinks.append(HttpSink(url, key=key, journal_name="signer"))
    return sinks


def signer_offsite_dir(env: Optional[Mapping[str, str]] = None, fallback: str = "") -> str:
    """Where the signer journal's off-host copy is compared from (``SIGNER_JOURNAL_SHIP_DIR`` or ``fallback``)."""
    source = os.environ if env is None else env
    return str(source.get("SIGNER_JOURNAL_SHIP_DIR", "") or "").strip() or fallback


def ship_signer_journal(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Ship the signer journal with its own cursor; same contract as :func:`ship_pending`."""
    source = os.environ if env is None else env
    journal = signer_journal_from_env(source)
    result = ship_pending(journal, signer_sinks_from_env(source, key=journal.hmac_key),
                          cursor_path=journal.cursor_path, env=source)
    if not result.get("ok") and "no sink configured" in str(result.get("error", "")):
        result["error"] = ("no sink configured (SIGNER_JOURNAL_SHIP_DIR/URL or ORDER_JOURNAL_SHIP_DIR/URL)")
    return {"journal": "signer", "path": str(journal.path), **result}


# The funding bot's hedge journal (market_agent/execution/gateway/funding.py):
# the order journal's path, anchor and ship cursor with the hedge account in
# the file name (``orders.jsonl`` -> ``orders.<account>.jsonl``), signed with
# the order journal's key. It is shipped next to the order journal copy under
# the same file name (HTTP batches carry ``X-Journal-Name: hedge``) and
# verified with the order journal whenever ``FUNDING_HEDGE_ACCOUNT_ADDRESS``
# is set.


def account_scoped_path(path: str | os.PathLike[str], account_address: str) -> str:
    """``path`` with the account in its name: ``orders.jsonl`` -> ``orders.0xabc....jsonl``."""
    account = "".join(ch for ch in str(account_address or "").strip().lower() if ch.isalnum()) or "unknown"
    target = Path(path)
    return str(target.with_name(f"{target.stem}.{account}{target.suffix}"))


def hedge_journal_configured(env: Optional[Mapping[str, str]] = None) -> bool:
    source = os.environ if env is None else env
    return bool(str(source.get("FUNDING_HEDGE_ACCOUNT_ADDRESS", "") or "").strip())


def hedge_journal_from_env(env: Optional[Mapping[str, str]] = None, account_address: str = "") -> OrderJournal:
    """The hedge account's journal. Raises :class:`JournalError` when unusable."""
    source = os.environ if env is None else env
    account = str(account_address or source.get("FUNDING_HEDGE_ACCOUNT_ADDRESS", "") or "").strip()
    if not account:
        raise JournalError("FUNDING_HEDGE_ACCOUNT_ADDRESS is not set")
    base = str(source.get("ORDER_JOURNAL_PATH", "") or "").strip() or DEFAULT_JOURNAL_PATH
    key_file = str(source.get("ORDER_JOURNAL_KEY_FILE", "") or "").strip()
    if not key_file and journal_required(source):
        raise JournalError("ORDER_JOURNAL_KEY_FILE is required in strict mode")
    anchor = str(source.get("ORDER_JOURNAL_ANCHOR_PATH", "") or "").strip()
    cursor = str(source.get("ORDER_JOURNAL_SHIP_CURSOR_PATH", "") or "").strip()
    return OrderJournal(
        account_scoped_path(base, account),
        hmac_key=load_hmac_key(key_file) if key_file else None,
        anchor_path=account_scoped_path(anchor, account) if anchor else None,
        cursor_path=account_scoped_path(cursor, account) if cursor else None,
    )


def hedge_sinks_from_env(journal: OrderJournal, env: Optional[Mapping[str, str]] = None) -> List[JournalSink]:
    source = os.environ if env is None else env
    sinks: List[JournalSink] = []
    directory = str(source.get("ORDER_JOURNAL_SHIP_DIR", "") or "").strip()
    if directory:
        sinks.append(LocalDirectorySink(directory, journal.path.name))
    url = str(source.get("ORDER_JOURNAL_SHIP_URL", "") or "").strip()
    if url:
        sinks.append(HttpSink(url, key=journal.hmac_key, journal_name="hedge"))
    return sinks


def ship_hedge_journal(env: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Ship the hedge journal with its own cursor; same contract as :func:`ship_pending`."""
    source = os.environ if env is None else env
    journal = hedge_journal_from_env(source)
    result = ship_pending(journal, hedge_sinks_from_env(journal, source), cursor_path=journal.cursor_path, env=source)
    return {"journal": "hedge", "path": str(journal.path), **result}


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
        cursor_data = json.loads(cursor.read_text(encoding="utf-8"))
        shipped_seq = int(cursor_data.get("seq", 0))
        cursor_hash = str(cursor_data.get("entry_hash", "") or "")
    except FileNotFoundError:
        shipped_seq, cursor_hash = 0, ""
    except (OSError, ValueError, AttributeError, TypeError):
        return {"ok": False, "shipped": 0, "error": f"ship cursor {cursor} is unreadable"}
    integrity = ""
    if shipped_seq > 0:
        at_cursor = [e for e in journal.iter_entries(after_seq=shipped_seq - 1) if e.get("seq") == shipped_seq]
        if not at_cursor:
            integrity = f"entry {shipped_seq} at the ship cursor is missing from the journal (truncated or deleted)"
        elif cursor_hash and str(at_cursor[0].get("entry_hash", "")) != cursor_hash:
            integrity = f"entry {shipped_seq} at the ship cursor was rewritten"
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
        _write_mark(cursor, {"seq": shipped_seq, "entry_hash": str(batch[-1].get("entry_hash", "")), "ts": _now_iso()})
    result: Dict[str, Any] = {"ok": not integrity, "shipped": shipped, "cursor": shipped_seq,
                              "sinks": [sink.name for sink in sink_list]}
    if integrity:
        # New entries were still shipped (they are evidence); the job fails so
        # the timer's failure alerts.
        result["error"] = integrity
    return result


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
