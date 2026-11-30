import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Tuple

from market_agent.constants import EVENT_TIME_KEYS
from market_agent.ops import structured_logging, tracing

logger = logging.getLogger(__name__)


def current_utc_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def parse_utc_iso(value: str) -> Optional[datetime]:
    text = str(value or "").strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except ValueError:
        try:
            return datetime.strptime(str(value).strip(), "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        except ValueError:
            return None


def _iter_jsonl_lines_reverse(path: Path, chunk_size: int = 65536):
    if chunk_size <= 0:
        chunk_size = 65536
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        position = handle.tell()
        buffer = b""
        while position > 0:
            read_size = min(chunk_size, position)
            position -= read_size
            handle.seek(position)
            chunk = handle.read(read_size)
            buffer = chunk + buffer
            parts = buffer.split(b"\n")
            buffer = parts[0]
            for raw_line in reversed(parts[1:]):
                if raw_line.strip():
                    yield raw_line.decode("utf-8")
        if buffer.strip():
            yield buffer.decode("utf-8")


def _extract_event_datetime(event: Dict[str, Any]) -> Tuple[Optional[datetime], str]:
    sources: List[Tuple[str, Any]] = []
    for key in EVENT_TIME_KEYS:
        sources.append((key, event.get(key)))
    raw = event.get("raw")
    if isinstance(raw, dict):
        for key in EVENT_TIME_KEYS:
            sources.append((f"raw.{key}", raw.get(key)))
    for key, value in sources:
        parsed = parse_utc_iso(str(value or ""))
        if parsed is not None:
            return parsed, key
    return None, ""


def normalize_event_record(event: Dict[str, Any], *, seen_at: Optional[str] = None) -> Dict[str, Any]:
    normalized = dict(event or {})
    seen_iso = str(normalized.get("seen_at", "") or seen_at or current_utc_iso()).strip()
    normalized["seen_at"] = seen_iso
    event_dt, source = _extract_event_datetime(normalized)
    if event_dt is not None:
        normalized["event_timestamp"] = event_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        normalized["event_time_source"] = source
    elif not normalized.get("event_timestamp"):
        normalized["event_timestamp"] = seen_iso
        normalized["event_time_source"] = "seen_at"
    return normalized


def strip_item_id_for_llm(value: Any) -> Any:
    if isinstance(value, dict):
        source = dict(value)
        if not str(source.get("event_timestamp", "") or "").strip():
            for time_key in ("published_at", "seen_at", "timestamp", "ts", "created_at", "updated_at", "event_time", "time"):
                fallback_time = str(source.get(time_key, "") or "").strip()
                if fallback_time:
                    source["event_timestamp"] = fallback_time
                    break
        if str(source.get("summary", "") or "").strip() == str(source.get("title", "") or "").strip():
            source.pop("summary", None)
        return {
            str(key): strip_item_id_for_llm(item)
            for key, item in source.items()
            if str(key)
            not in {
                "item_id",
                "event_id",
                "trace_id",
                "security_drill",
                "url",
                "raw",
                "attachments",
                "local_files",
                "category",
                "published_at",
                "seen_at",
                "event_time_source",
                "timestamp",
                "ts",
                "created_at",
                "updated_at",
                "event_time",
                "time",
            }
        }
    if isinstance(value, list):
        return [strip_item_id_for_llm(item) for item in value]
    return value


def build_recent_event_context(
    events: List[Dict[str, Any]],
    *,
    window_hours: float,
    max_items: int,
    now: Optional[datetime] = None,
) -> List[Dict[str, Any]]:
    ref = now or parse_utc_iso(current_utc_iso()) or datetime.now(timezone.utc)
    filtered: List[Tuple[datetime, Dict[str, Any]]] = []
    for raw in events:
        event = normalize_event_record(raw)
        event_dt = parse_utc_iso(str(event.get("event_timestamp", "") or ""))
        if event_dt is None:
            event_dt = parse_utc_iso(str(event.get("seen_at", "") or ""))
        if event_dt is None:
            continue
        age_hours = max(0.0, (ref - event_dt).total_seconds() / 3600.0)
        if window_hours > 0 and age_hours > window_hours:
            continue
        enriched = dict(event)
        enriched["event_age_hours"] = round(age_hours, 3)
        enriched["is_within_recent_window"] = True
        filtered.append((event_dt, enriched))
    filtered.sort(key=lambda item: item[0])
    if max_items > 0:
        filtered = filtered[-max_items:]
    return [item[1] for item in filtered]


# ---------------------------------------------------------------------------
# Durable event intake (REL-01)
#
# Watchers append one JSON object per line to events.jsonl.  The trader tails
# that file.  The consumer below keeps a persisted, atomically written offset
# keyed to the file identity (device + inode + size + a fingerprint of the
# head of the file) so that:
#   * a restart resumes where the previous process stopped instead of jumping
#     to the end of the file;
#   * events that piled up while the trader was down and are older than
#     ``resume_max_age_seconds`` are explicitly expired (counted and logged),
#     never silently skipped and never silently replayed;
#   * rotation / truncation restarts from offset 0 of the new file, with
#     deduplication by (source, item_id) so nothing is processed twice;
#   * a partial (not newline-terminated) last line is left for the next poll;
#   * malformed or oversized lines go to a dead-letter JSONL file with the
#     reason and never reach the agent.
# Delivery is at-most-once per (source, item_id): the offset and dedup keys
# are committed when poll() returns events.  Every event handed out is also
# recorded as "in flight" in the same state file until the agent calls
# mark_done() (handed to the decision path, decided, or skipped).  After a
# crash the leftover in-flight keys are expired on the next start -- logged
# and counted, never reprocessed, so orders stay at-most-once -- and a clean
# shutdown logs and counts every in-flight event it abandons.
# ---------------------------------------------------------------------------

DEFAULT_RESUME_MAX_AGE_SECONDS = 900.0
DEFAULT_MAX_LINE_BYTES = 1_048_576
DEFAULT_MAX_TEXT_CHARS = 50_000
DEFAULT_DEDUP_CAPACITY = 20_000
DEFAULT_PERSISTED_DEDUP_KEYS = 5_000
DEFAULT_MAX_IN_FLIGHT = 1_000
# REL-07: new events one poll hands the loop (EVENTS_MAX_PER_POLL); the rest wait in the file.
DEFAULT_MAX_EVENTS_PER_POLL = 100
EVENT_REQUIRED_FIELDS = ("source", "item_id")
EVENT_TEXT_FIELDS = ("title", "summary")
EVENT_OPTIONAL_STRING_FIELDS = ("title", "summary", "url", "event_id")
EVENT_OPTIONAL_TIME_FIELDS = ("published_at", "seen_at")
_HEAD_FINGERPRINT_BYTES = 4096
_OFFSET_STATE_VERSION = 1
_DEAD_LETTER_PREVIEW_BYTES = 4096


def _env_float(name: str, default: float) -> float:
    raw = str(os.getenv(name, "") or "").strip()
    if not raw:
        return float(default)
    try:
        return float(raw)
    except ValueError:
        logger.error("invalid %s=%r; using default %s", name, raw, default)
        return float(default)


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, float(default)))


def _fsync_directory(directory: Path) -> None:
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON to ``path`` via tmp file + fsync + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        view = memoryview(data)
        while view:
            written = os.write(fd, view)
            view = view[written:]
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.replace(str(tmp_path), str(path))
    except BaseException:
        try:
            os.unlink(str(tmp_path))
        except OSError:
            pass
        raise
    _fsync_directory(path.parent)


def validate_event_record(
    event: Any,
    *,
    required_fields: Tuple[str, ...] = EVENT_REQUIRED_FIELDS,
    max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
) -> Optional[str]:
    """Return ``None`` when ``event`` is acceptable, else a short reason code."""
    if not isinstance(event, dict):
        return "not_a_json_object"
    for field_name in required_fields:
        value = event.get(field_name)
        if not isinstance(value, str) or not value.strip():
            return f"missing_or_invalid_field:{field_name}"
    for field_name in EVENT_OPTIONAL_STRING_FIELDS + EVENT_OPTIONAL_TIME_FIELDS:
        value = event.get(field_name)
        if value is not None and not isinstance(value, str):
            return f"invalid_type:{field_name}"
    if max_text_chars > 0:
        for field_name in EVENT_TEXT_FIELDS:
            value = event.get(field_name)
            if isinstance(value, str) and len(value) > max_text_chars:
                return f"text_too_long:{field_name}"
    return None


def _event_dedup_key(event: Dict[str, Any]) -> str:
    return f"{str(event.get('source', '')).strip()}\x1f{str(event.get('item_id', '')).strip()}"


def event_intake_key(event: Any) -> str:
    """The (source, item_id) key the intake uses for dedup and in-flight tracking; "" if unknown."""
    if not isinstance(event, dict):
        return ""
    source = str(event.get("source", "") or "").strip()
    item_id = str(event.get("item_id", "") or "").strip()
    if not source or not item_id:
        return ""
    return f"{source}\x1f{item_id}"


def consumer_offset_path(events_path: Path, consumer_name: str = "") -> Path:
    """Default consumer offset path; ``consumer_name`` keys it per trader (account + network)."""
    events_path = Path(events_path)
    name = str(consumer_name or "").strip()
    if name.endswith(".lock"):
        name = name[: -len(".lock")]
    if not name:
        return events_path.with_name(events_path.name + ".consumer-offset.json")
    return events_path.with_name(f"{events_path.name}.consumer-offset.{name}.json")


def _metrics_hook(name: str, *args: Any) -> None:
    # trader_metrics hooks never raise; import lazily and guard anyway.
    try:
        from market_agent.ops import trader_metrics

        getattr(trader_metrics, name)(*args)
    except Exception:
        logger.debug("metrics hook %s failed", name, exc_info=True)


def _resolve_reader_signing(signing_key: Optional[bytes], require_signature: Optional[bool]) -> Tuple[Optional[bytes], bool]:
    if signing_key is None or require_signature is None:
        from market_agent.security.event_signing import load_signing_key
        from market_agent.security.event_signing import require_signature as _signature_required

        if require_signature is None:
            require_signature = _signature_required()
        if signing_key is None:
            signing_key = load_signing_key()
    if require_signature and signing_key is None:
        raise RuntimeError(
            "event signatures are required (EVENTS_REQUIRE_SIGNATURE or MARKET_AGENT_ENVIRONMENT) "
            "but EVENTS_SIGNING_KEY_FILE is not set"
        )
    return signing_key, bool(require_signature)


class EventFileWatcher:
    """Tails the watcher events JSONL file with a persisted consumer offset."""

    def __init__(
        self,
        path: Path,
        start_from: str,
        max_recent: int,
        *,
        recent_window_hours: float = 72.0,
        max_context_items: Optional[int] = None,
        offset_path: Optional[Path] = None,
        dead_letter_path: Optional[Path] = None,
        resume_max_age_seconds: Optional[float] = None,
        max_line_bytes: Optional[int] = None,
        max_text_chars: Optional[int] = None,
        required_fields: Tuple[str, ...] = EVENT_REQUIRED_FIELDS,
        dedup_capacity: int = DEFAULT_DEDUP_CAPACITY,
        persisted_dedup_keys: int = DEFAULT_PERSISTED_DEDUP_KEYS,
        consumer_name: str = "",
        signing_key: Optional[bytes] = None,
        require_signature: Optional[bool] = None,
        max_events_per_poll: Optional[int] = None,
    ):
        # SEC-01: verify the watcher's HMAC on every line before anything else
        # reads it. A missing key while signatures are required fails start-up.
        self.signing_key, self.require_signature = _resolve_reader_signing(signing_key, require_signature)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        self.max_recent = max_recent
        self.recent_window_hours = max(0.0, float(recent_window_hours or 0.0))
        self.max_context_items = int(max_context_items or max_recent or 0)
        self.recent_events: Deque[Dict[str, Any]] = deque(maxlen=max_recent)
        explicit_offset_path = offset_path or os.getenv("EVENTS_CONSUMER_OFFSET_PATH", "")
        self.offset_path = Path(explicit_offset_path or consumer_offset_path(self.path, consumer_name))
        # Before offsets were keyed per trader every consumer shared this file.
        self._legacy_offset_path: Optional[Path] = None
        if not explicit_offset_path and consumer_name:
            self._legacy_offset_path = consumer_offset_path(self.path, "")
        self.dead_letter_path = Path(
            dead_letter_path
            or os.getenv("EVENTS_DEAD_LETTER_PATH", "")
            or self.path.with_name(self.path.name + ".dead-letter.jsonl")
        )
        self.resume_max_age_seconds = float(
            resume_max_age_seconds
            if resume_max_age_seconds is not None
            else _env_float("EVENTS_RESUME_MAX_AGE_SECONDS", DEFAULT_RESUME_MAX_AGE_SECONDS)
        )
        self.max_line_bytes = max(
            256,
            int(max_line_bytes if max_line_bytes is not None else _env_int("EVENTS_MAX_LINE_BYTES", DEFAULT_MAX_LINE_BYTES)),
        )
        self.max_text_chars = int(
            max_text_chars if max_text_chars is not None else _env_int("EVENTS_MAX_TEXT_CHARS", DEFAULT_MAX_TEXT_CHARS)
        )
        self.required_fields = tuple(required_fields)
        # REL-07 bounded fan-out: one poll hands the loop at most this many new
        # events; the rest stay in the file (offset not advanced) for the next
        # poll, so a burst is spread over polls instead of fanned out at once.
        self.max_events_per_poll = max(
            1,
            int(max_events_per_poll if max_events_per_poll is not None
                else _env_int("EVENTS_MAX_PER_POLL", DEFAULT_MAX_EVENTS_PER_POLL)),
        )
        self.dedup_capacity = max(1, int(dedup_capacity))
        self.persisted_dedup_keys = max(0, min(int(persisted_dedup_keys), self.dedup_capacity))
        self._lock = threading.RLock()
        self._processed_keys: "OrderedDict[str, None]" = OrderedDict()
        self._in_flight: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._context_keys: Dict[str, int] = {}
        self._file_id: Optional[Tuple[int, int]] = None
        self._head_len = 0
        self._head_sha = ""
        self._backlog_end_offset = 0
        self._dirty = True
        self.stats: Dict[str, int] = {
            "delivered": 0,
            "expired": 0,
            "duplicates": 0,
            "dead_lettered": 0,
            "rotations": 0,
            "partial_line_waits": 0,
            "invalid_in_preload": 0,
            "completed": 0,
            "dropped": 0,
            "expired_in_flight": 0,
            "abandoned_on_shutdown": 0,
            "abandoned_in_flight_overflow": 0,
            "skipped_start_from_end": 0,
            "skipped_start_from_end_bytes": 0,
            "bad_signature": 0,
            "polls_capped": 0,
        }
        self.expired_in_flight_on_start: List[Dict[str, Any]] = []
        self.resume_mode = ""
        self.offset = 0

        file_size = self.path.stat().st_size
        state = self._load_offset_state()
        if state is not None:
            for key in state.get("processed_keys", []) or []:
                if isinstance(key, str):
                    self._remember_processed(key)
            persisted_stats = state.get("stats") if isinstance(state.get("stats"), dict) else {}
            try:
                # Nothing drains the dead-letter file, so its depth is cumulative.
                self.stats["dead_lettered"] = max(0, int(persisted_stats.get("dead_lettered", 0) or 0))
            except (TypeError, ValueError):
                pass
            self._expire_leftover_in_flight(state.get("in_flight"))
            if self._state_matches_file(state):
                self.offset = int(state["offset"])
                self.resume_mode = "resume"
            else:
                self.offset = 0
                self.resume_mode = "resume_after_rotation"
                self.stats["rotations"] += 1
                self._log_warning(
                    "events_consumer_file_changed_while_down",
                    path=str(self.path),
                    persisted_offset=state.get("offset"),
                    file_size=file_size,
                )
            self._backlog_end_offset = file_size
        elif str(start_from or "").strip().lower() == "end":
            # Never skip past a partial last line: resume at the last newline.
            # Everything before it is skipped; _load_existing_events counts it.
            self.offset = self._last_complete_line_end(file_size)
            self.resume_mode = "start_from_end"
            self.stats["skipped_start_from_end_bytes"] = self.offset
        else:
            self.offset = 0
            self.resume_mode = "start_from_beginning"
            self._backlog_end_offset = file_size
        self._set_file_identity()
        self._load_existing_events()
        skipped_text = ""
        if self.resume_mode == "start_from_end":
            skipped_text = (
                f" skipped_lines={self.stats['skipped_start_from_end']}"
                f" skipped_bytes={self.stats['skipped_start_from_end_bytes']}"
            )
        print(
            f"[events_consumer] mode={self.resume_mode} offset={self.offset} size={file_size} "
            f"backlog_bytes={max(0, self._backlog_end_offset - self.offset)}{skipped_text} "
            f"resume_max_age_seconds={self.resume_max_age_seconds:.0f} offset_path={self.offset_path}"
        )
        if self.resume_mode == "start_from_end" and self.stats["skipped_start_from_end_bytes"]:
            # No offset state: events written before this start (for example
            # while the trader was down) are never acted on. Say so.
            self._log_warning(
                "events_consumer_start_from_end_skipped",
                path=str(self.path),
                skipped_lines=self.stats["skipped_start_from_end"],
                skipped_bytes=self.stats["skipped_start_from_end_bytes"],
                offset_path=str(self.offset_path),
            )
            _metrics_hook("record_events_dropped", "skipped_start_from_end", self.stats["skipped_start_from_end"])
        _metrics_hook("set_dead_letter_depth", self.stats["dead_lettered"])
        self._dirty = True
        self._commit()

    # -- logging -----------------------------------------------------------
    @staticmethod
    def _log_warning(event: str, **fields: Any) -> None:
        payload = json.dumps(fields, ensure_ascii=False, default=str)
        print(f"[warn] {event} {payload}")
        logger.warning("%s %s", event, payload)

    # -- persisted offset --------------------------------------------------
    def _load_offset_state(self) -> Optional[Dict[str, Any]]:
        try:
            raw = self.offset_path.read_bytes()
        except FileNotFoundError:
            legacy = self._legacy_offset_path
            if legacy is None or not legacy.exists():
                return None
            # One-time migration from the shared (unkeyed) offset file; it is
            # left in place for any other trader still to migrate.
            try:
                raw = legacy.read_bytes()
            except OSError:
                return None
            self._log_warning(
                "events_consumer_offset_migrated",
                legacy_path=str(legacy),
                offset_path=str(self.offset_path),
            )
        except OSError as error:
            print(f"[error] events_consumer_offset_unreadable path={self.offset_path} error={error!r}")
            logger.error("events consumer offset %s unreadable: %r", self.offset_path, error)
            return None
        try:
            state = json.loads(raw.decode("utf-8"))
            if not isinstance(state, dict) or int(state.get("version", 0)) != _OFFSET_STATE_VERSION:
                raise ValueError("unsupported offset state")
            if int(state["offset"]) < 0:
                raise ValueError("negative offset")
            int(state["inode"])
            int(state["device"])
            return state
        except Exception as error:
            corrupt_copy = self.offset_path.with_name(
                f"{self.offset_path.name}.corrupt-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
            )
            try:
                corrupt_copy.write_bytes(raw)
            except OSError:
                pass
            print(
                f"[error] events_consumer_offset_corrupt path={self.offset_path} copy={corrupt_copy} "
                f"error={error!r}; falling back to START_FROM"
            )
            logger.error("events consumer offset %s is corrupt (%r); copy kept at %s", self.offset_path, error, corrupt_copy)
            return None

    def _head_fingerprint(self, length: int) -> str:
        if length <= 0:
            return ""
        with self.path.open("rb") as handle:
            data = handle.read(length)
        if len(data) != length:
            return ""
        return hashlib.sha256(data).hexdigest()

    def _state_matches_file(self, state: Dict[str, Any]) -> bool:
        try:
            stat = self.path.stat()
            if (int(state["device"]), int(state["inode"])) != (stat.st_dev, stat.st_ino):
                return False
            offset = int(state["offset"])
            if offset > stat.st_size:
                return False
            head_len = int(state.get("head_len", 0) or 0)
            if head_len > offset:
                return False
            if head_len and self._head_fingerprint(head_len) != str(state.get("head_sha256", "")):
                return False
            return True
        except (OSError, KeyError, TypeError, ValueError):
            return False

    def _set_file_identity(self) -> None:
        stat = self.path.stat()
        self._file_id = (stat.st_dev, stat.st_ino)
        self._refresh_head_fingerprint()

    def _refresh_head_fingerprint(self) -> None:
        head_len = min(_HEAD_FINGERPRINT_BYTES, self.offset)
        if head_len != self._head_len or (head_len and not self._head_sha):
            self._head_len = head_len
            self._head_sha = self._head_fingerprint(head_len)
            self._dirty = True

    def _commit(self) -> None:
        self._refresh_head_fingerprint()
        if not self._dirty:
            return
        keys = list(self._processed_keys.keys())
        keys = keys[-self.persisted_dedup_keys:] if self.persisted_dedup_keys else []
        payload = {
            "version": _OFFSET_STATE_VERSION,
            "events_path": str(self.path),
            "device": self._file_id[0] if self._file_id else 0,
            "inode": self._file_id[1] if self._file_id else 0,
            "offset": self.offset,
            "head_len": self._head_len,
            "head_sha256": self._head_sha,
            "processed_keys": keys,
            "in_flight": list(self._in_flight.values()),
            "updated_at": current_utc_iso(),
            "stats": dict(self.stats),
        }
        try:
            atomic_write_json(self.offset_path, payload)
            self._dirty = False
        except OSError as error:
            # Keep running on the in-memory offset, but loudly.
            print(f"[error] events_consumer_offset_write_failed path={self.offset_path} error={error!r}")
            logger.error("events consumer offset write failed: %r", error)

    # -- in flight ---------------------------------------------------------
    def _expire_leftover_in_flight(self, entries: Any) -> None:
        """Events handed out before a crash and never completed: expire, never replay."""
        expired: List[Dict[str, Any]] = []
        for entry in entries or []:
            if not isinstance(entry, dict):
                continue
            key = str(entry.get("key", "") or "")
            if not key:
                continue
            self._remember_processed(key)
            expired.append(entry)
        if not expired:
            return
        self.stats["expired_in_flight"] += len(expired)
        self.expired_in_flight_on_start = expired
        for entry in expired:
            self._log_warning(
                "events_in_flight_expired_on_restart",
                source=entry.get("source"),
                item_id=entry.get("item_id"),
                trace_id=entry.get("trace_id"),
                title=entry.get("title"),
                delivered_at=entry.get("delivered_at"),
            )
        self._log_warning(
            "events_in_flight_expired_on_restart_summary",
            count=len(expired),
            offset_path=str(self.offset_path),
        )
        _metrics_hook("record_events_dropped", "expired_in_flight", len(expired))
        self._dirty = True

    def _track_in_flight(self, key: str, normalized: Dict[str, Any]) -> None:
        self._in_flight[key] = {
            "key": key,
            "source": normalized.get("source"),
            "item_id": normalized.get("item_id"),
            "trace_id": normalized.get("trace_id"),
            "title": str(normalized.get("title", "") or "")[:120],
            "delivered_at": current_utc_iso(),
        }
        while len(self._in_flight) > DEFAULT_MAX_IN_FLIGHT:
            # A consumer that never calls mark_done() must not grow the state
            # file without bound; the oldest entry is given up, loudly.
            _key, entry = self._in_flight.popitem(last=False)
            self.stats["abandoned_in_flight_overflow"] += 1
            self._log_warning(
                "events_in_flight_overflow",
                source=entry.get("source"),
                item_id=entry.get("item_id"),
                trace_id=entry.get("trace_id"),
                limit=DEFAULT_MAX_IN_FLIGHT,
            )
            _metrics_hook("record_events_dropped", "in_flight_overflow", 1)
        self._dirty = True

    @staticmethod
    def _keys_of(items: Any) -> List[str]:
        if items is None:
            return []
        if isinstance(items, (str, dict)):
            items = [items]
        keys: List[str] = []
        for item in items:
            key = item if isinstance(item, str) else event_intake_key(item)
            if key:
                keys.append(key)
        return keys

    def in_flight_keys(self) -> List[str]:
        with self._lock:
            return list(self._in_flight.keys())

    def mark_done(self, events: Any, outcome: str = "completed") -> int:
        """Mark events (dicts or intake keys) done: handed to the decision path, decided or skipped.

        Returns how many were in flight. Unknown keys are ignored.
        """
        dropped = str(outcome or "").startswith("dropped")
        removed: List[Dict[str, Any]] = []
        with self._lock:
            for key in self._keys_of(events):
                entry = self._in_flight.pop(key, None)
                if entry is not None:
                    removed.append(entry)
            if removed:
                self.stats["dropped" if dropped else "completed"] += len(removed)
                self._dirty = True
                self._commit()
        if removed and dropped:
            # Read but never acted on (for example a loop error discarded the
            # pending decision): log every one and count them.
            for entry in removed:
                self._log_warning(
                    "events_in_flight_dropped",
                    reason=outcome,
                    source=entry.get("source"),
                    item_id=entry.get("item_id"),
                    trace_id=entry.get("trace_id"),
                    title=entry.get("title"),
                )
            _metrics_hook("record_events_dropped", outcome, len(removed))
        elif removed:
            logger.debug("events marked done count=%s outcome=%s", len(removed), outcome)
        return len(removed)

    def mark_done_except(self, held: Any, outcome: str = "completed") -> int:
        """Mark every in-flight event done except those the caller still ``held``s."""
        held_keys = set(self._keys_of(held))
        with self._lock:
            release = [key for key in self._in_flight if key not in held_keys]
        return self.mark_done(release, outcome) if release else 0

    def abandon_in_flight(self, reason: str = "shutdown") -> List[Dict[str, Any]]:
        """Log and count every in-flight event being abandoned (clean shutdown).

        They stay in the dedup set, so a restart never reprocesses them.
        """
        with self._lock:
            abandoned = list(self._in_flight.values())
            if not abandoned:
                return []
            self._in_flight.clear()
            self.stats["abandoned_on_shutdown"] += len(abandoned)
            self._dirty = True
            self._commit()
        for entry in abandoned:
            self._log_warning(
                "events_in_flight_abandoned",
                reason=reason,
                source=entry.get("source"),
                item_id=entry.get("item_id"),
                trace_id=entry.get("trace_id"),
                title=entry.get("title"),
                delivered_at=entry.get("delivered_at"),
            )
        _metrics_hook("record_events_dropped", "abandoned_on_shutdown", len(abandoned))
        return abandoned

    # -- dedup -------------------------------------------------------------
    def _remember_processed(self, key: str) -> None:
        self._processed_keys[key] = None
        self._processed_keys.move_to_end(key)
        while len(self._processed_keys) > self.dedup_capacity:
            self._processed_keys.popitem(last=False)
        self._dirty = True

    # -- file helpers ------------------------------------------------------
    def _last_complete_line_end(self, file_size: int) -> int:
        """Offset just after the last newline before ``file_size``."""
        if file_size <= 0:
            return 0
        with self.path.open("rb") as handle:
            position = file_size
            while position > 0:
                read_size = min(65536, position)
                position -= read_size
                handle.seek(position)
                chunk = handle.read(read_size)
                index = chunk.rfind(b"\n")
                if index >= 0:
                    return position + index + 1
        return 0

    def _check_file_identity(self) -> None:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            self.path.touch(exist_ok=True)
            stat = self.path.stat()
        reason = ""
        if self._file_id is not None and (stat.st_dev, stat.st_ino) != self._file_id:
            reason = "rotated"
        elif stat.st_size < self.offset:
            reason = "truncated"
        elif self._head_len and self._head_fingerprint(self._head_len) != self._head_sha:
            reason = "rewritten"
        if reason:
            self.stats["rotations"] += 1
            self._log_warning(
                "events_consumer_file_reset",
                reason=reason,
                path=str(self.path),
                previous_offset=self.offset,
                file_size=stat.st_size,
            )
            self.offset = 0
            self._head_len = 0
            self._head_sha = ""
            self._backlog_end_offset = 0
            self._file_id = (stat.st_dev, stat.st_ino)
            self._dirty = True

    def _dead_letter(self, reason: str, line: bytes, line_offset: int, line_bytes: int) -> None:
        self.stats["dead_lettered"] += 1
        stripped = line.rstrip(b"\r\n")
        record: Dict[str, Any] = {
            "dead_lettered_at": current_utc_iso(),
            "reason": reason,
            "events_path": str(self.path),
            "offset": line_offset,
            "line_bytes": line_bytes,
        }
        if reason == "line_too_large":
            record["line_preview"] = stripped[:_DEAD_LETTER_PREVIEW_BYTES].decode("utf-8", errors="replace")
        else:
            record["line_sha256"] = hashlib.sha256(stripped).hexdigest()
            record["line"] = stripped.decode("utf-8", errors="replace")
        self._log_warning(
            "events_dead_lettered",
            reason=reason,
            offset=line_offset,
            line_bytes=line_bytes,
            dead_letter_path=str(self.dead_letter_path),
        )
        try:
            self.dead_letter_path.parent.mkdir(parents=True, exist_ok=True)
            data = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
            fd = os.open(str(self.dead_letter_path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)
        except OSError as error:
            print(f"[error] events_dead_letter_write_failed path={self.dead_letter_path} error={error!r}")
            logger.error("dead-letter write failed: %r", error)

    def _parse_line(self, stripped: bytes) -> Tuple[Optional[Dict[str, Any]], str]:
        try:
            text = stripped.decode("utf-8")
        except UnicodeDecodeError:
            return None, "invalid_utf8"
        try:
            obj = json.loads(text)
        except Exception:
            return None, "malformed_json"
        reason = validate_event_record(obj, required_fields=self.required_fields, max_text_chars=self.max_text_chars)
        if reason:
            return None, reason
        from market_agent.security.event_signing import SIGNATURE_FIELD, verify_event

        ok, signature_problem = verify_event(obj, self.signing_key, required=self.require_signature)
        if not ok:
            self.stats["bad_signature"] = self.stats.get("bad_signature", 0) + 1
            logger.warning("events line rejected: bad_signature (%s)", signature_problem)
            return None, "bad_signature"
        if obj.get(SIGNATURE_FIELD) is not None and self.signing_key is not None:
            from market_agent.security.event_signing import mark_verified

            mark_verified(obj)
        obj.pop(SIGNATURE_FIELD, None)
        return obj, ""

    def _event_age_seconds(self, obj: Dict[str, Any]) -> Optional[float]:
        now = parse_utc_iso(self.current_utc_iso())
        if now is None:
            return None
        reference = parse_utc_iso(str(obj.get("seen_at", "") or ""))
        if reference is None:
            reference, _ = _extract_event_datetime(obj)
        if reference is None:
            return None
        return (now - reference).total_seconds()

    def _add_context(self, key: str, normalized: Dict[str, Any]) -> None:
        if key in self._context_keys:
            return
        if self.recent_events.maxlen is not None and len(self.recent_events) >= self.recent_events.maxlen:
            if self.recent_events.maxlen == 0:
                return
            evicted = _event_dedup_key(self.recent_events[0])
            self._context_keys.pop(evicted, None)
        self.recent_events.append(normalized)
        self._context_keys[key] = 1

    def _load_existing_events(self) -> None:
        """Load recent context from the file; lines before the offset count as processed."""
        try:
            handle = self.path.open("rb")
        except FileNotFoundError:
            return
        with handle:
            while True:
                raw = handle.readline(self.max_line_bytes + 1)
                if not raw:
                    break
                if not raw.endswith(b"\n"):
                    if len(raw) <= self.max_line_bytes:
                        break  # partial last line; poll() handles it once complete
                    while raw and not raw.endswith(b"\n"):
                        raw = handle.readline(65536)
                    self.stats["invalid_in_preload"] += 1
                    continue
                position = handle.tell()
                stripped = raw.strip()
                if not stripped:
                    continue
                obj, _reason = self._parse_line(stripped)
                if obj is None:
                    self.stats["invalid_in_preload"] += 1
                    continue
                key = _event_dedup_key(obj)
                if position <= self.offset:
                    self._remember_processed(key)
                    if self.resume_mode == "start_from_end":
                        self.stats["skipped_start_from_end"] += 1
                self._add_context(key, normalize_event_record(obj, seen_at=self.current_utc_iso()))
        if self.stats["invalid_in_preload"]:
            self._log_warning(
                "events_preload_skipped_invalid_lines",
                count=self.stats["invalid_in_preload"],
                path=str(self.path),
            )

    # -- public API --------------------------------------------------------
    def poll(self) -> List[Dict[str, Any]]:
        new_events: List[Dict[str, Any]] = []
        expired: List[Dict[str, Any]] = []
        with self._lock:
            self._check_file_identity()
            with self.path.open("rb") as handle:
                handle.seek(self.offset)
                while True:
                    if len(new_events) >= self.max_events_per_poll:
                        self.stats["polls_capped"] += 1  # REL-07: the rest waits for the next poll
                        break
                    line_start = self.offset
                    raw = handle.readline(self.max_line_bytes + 1)
                    if not raw:
                        break
                    if not raw.endswith(b"\n"):
                        if len(raw) <= self.max_line_bytes:
                            # The writer has not finished this line: do not advance.
                            self.stats["partial_line_waits"] += 1
                            break
                        total = len(raw)
                        complete = False
                        while True:
                            chunk = handle.readline(65536)
                            if not chunk:
                                break
                            total += len(chunk)
                            if chunk.endswith(b"\n"):
                                complete = True
                                break
                        if not complete:
                            break
                        self.offset = handle.tell()
                        self._dirty = True
                        self._dead_letter("line_too_large", raw, line_start, total)
                        continue
                    self.offset = handle.tell()
                    self._dirty = True
                    stripped = raw.strip()
                    if not stripped:
                        continue
                    obj, reason = self._parse_line(stripped)
                    if obj is None:
                        self._dead_letter(reason, stripped, line_start, len(stripped))
                        continue
                    key = _event_dedup_key(obj)
                    if key in self._processed_keys:
                        self.stats["duplicates"] += 1
                        continue
                    normalized = normalize_event_record(obj, seen_at=self.current_utc_iso())
                    structured_logging.ensure_event_trace_id(normalized)
                    if line_start < self._backlog_end_offset and self.resume_max_age_seconds > 0:
                        age = self._event_age_seconds(obj)
                        if age is None or age > self.resume_max_age_seconds:
                            self.stats["expired"] += 1
                            self._remember_processed(key)
                            self._add_context(key, normalized)
                            expired.append(
                                {
                                    "source": obj.get("source"),
                                    "item_id": obj.get("item_id"),
                                    "title": str(obj.get("title", "") or "")[:120],
                                    "seen_at": obj.get("seen_at"),
                                    "age_seconds": None if age is None else round(age, 1),
                                }
                            )
                            continue
                    self._remember_processed(key)
                    self._add_context(key, normalized)
                    self._track_in_flight(key, normalized)
                    tracing.record_event(normalized)  # OBS-02: the event span roots its trace
                    new_events.append(normalized)
            if self._backlog_end_offset and self.offset >= self._backlog_end_offset:
                self._backlog_end_offset = 0
            self.stats["delivered"] += len(new_events)
            self._commit()
            dead_lettered = self.stats["dead_lettered"]
        _metrics_hook("set_dead_letter_depth", dead_lettered)
        if expired:
            _metrics_hook("record_events_dropped", "expired_on_resume", len(expired))
        if expired:
            self._log_warning(
                "events_expired_on_resume",
                count=len(expired),
                max_age_seconds=self.resume_max_age_seconds,
                latest=expired[-3:],
            )
        return new_events

    def recent(self) -> List[Dict[str, Any]]:
        return build_recent_event_context(
            list(self.recent_events),
            window_hours=self.recent_window_hours,
            max_items=self.max_context_items,
            now=parse_utc_iso(self.current_utc_iso()),
        )

    def current_utc_iso(self) -> str:
        return current_utc_iso()


# ---------------------------------------------------------------------------
# Consumer-group intake on the durable event bus (REL-01, EVENT_BUS_BACKEND=redis)
#
# Same public API and the same checks as EventFileWatcher: signature
# verification (SEC-01), schema and size validation, (source, item_id)
# dedup, in-flight tracking until mark_done(), the bounded poll (REL-07) and
# the freshness check on the backlog.  What changes is where the state lives:
# the consumer group's last-delivered id is the persisted offset and its
# pending entries list is the in-flight record, both in Redis.  An event is
# acknowledged only after mark_done(); one a crashed consumer left pending is
# reclaimed by a live consumer of the same group and processed once (a shared
# done-marker stops a second processing); a message delivered more than
# EVENT_BUS_MAX_DELIVERIES times, or one that fails validation, goes to the
# dead-letter stream.  Events still pending after a crash are therefore
# processed by the next live consumer if they are fresh, or expired with a
# log line and a counter if they are older than EVENTS_RESUME_MAX_AGE_SECONDS.
# ---------------------------------------------------------------------------


class BusEventConsumer(EventFileWatcher):
    """Reads the Redis event stream through a consumer group (see the section comment above)."""

    def __init__(
        self,
        bus: Any,
        *,
        group: str,
        consumer: str,
        start_from: str = "beginning",
        max_recent: int = 200,
        recent_window_hours: float = 72.0,
        max_context_items: Optional[int] = None,
        resume_max_age_seconds: Optional[float] = None,
        max_text_chars: Optional[int] = None,
        required_fields: Tuple[str, ...] = EVENT_REQUIRED_FIELDS,
        dedup_capacity: int = DEFAULT_DEDUP_CAPACITY,
        signing_key: Optional[bytes] = None,
        require_signature: Optional[bool] = None,
        max_events_per_poll: Optional[int] = None,
        max_deliveries: int = 3,
        claim_idle_ms: int = 300_000,
        clock: Optional[Callable[[], str]] = None,
        wall_time_ms: Optional[Callable[[], int]] = None,
    ):
        # Deliberately not EventFileWatcher.__init__: there is no file and no offset file.
        self.signing_key, self.require_signature = _resolve_reader_signing(signing_key, require_signature)
        self.bus = bus
        self.group = str(group)
        self.consumer = str(consumer)
        self.max_deliveries = max(1, int(max_deliveries))
        self.claim_idle_ms = max(0, int(claim_idle_ms))
        self._clock = clock
        self._wall_time_ms: Callable[[], int] = wall_time_ms or (lambda: int(time.time() * 1000))
        self.path = Path(f"redis-stream:{getattr(bus, 'stream', '')}")
        self.offset_path = self.path
        self.dead_letter_path = Path(f"redis-stream:{getattr(bus, 'dead_letter_stream', '')}")
        self._legacy_offset_path = None
        self.max_recent = max_recent
        self.recent_window_hours = max(0.0, float(recent_window_hours or 0.0))
        self.max_context_items = int(max_context_items or max_recent or 0)
        self.recent_events = deque(maxlen=max_recent)
        self.resume_max_age_seconds = float(
            resume_max_age_seconds
            if resume_max_age_seconds is not None
            else _env_float("EVENTS_RESUME_MAX_AGE_SECONDS", DEFAULT_RESUME_MAX_AGE_SECONDS)
        )
        self.max_line_bytes = _env_int("EVENTS_MAX_LINE_BYTES", DEFAULT_MAX_LINE_BYTES)
        self.max_text_chars = int(
            max_text_chars if max_text_chars is not None else _env_int("EVENTS_MAX_TEXT_CHARS", DEFAULT_MAX_TEXT_CHARS)
        )
        self.required_fields = tuple(required_fields)
        self.max_events_per_poll = max(
            1,
            int(max_events_per_poll if max_events_per_poll is not None
                else _env_int("EVENTS_MAX_PER_POLL", DEFAULT_MAX_EVENTS_PER_POLL)),
        )
        self.dedup_capacity = max(1, int(dedup_capacity))
        self.persisted_dedup_keys = 0
        self._lock = threading.RLock()
        self._processed_keys = OrderedDict()
        self._in_flight = OrderedDict()
        self._message_ids: Dict[str, str] = {}
        self._context_keys = {}
        self._file_id = None
        self._head_len = 0
        self._head_sha = ""
        self._backlog_end_offset = 0
        self._dirty = False
        self.stats = {
            "delivered": 0, "expired": 0, "duplicates": 0, "dead_lettered": 0, "rotations": 0,
            "partial_line_waits": 0, "invalid_in_preload": 0, "completed": 0, "dropped": 0,
            "expired_in_flight": 0, "abandoned_on_shutdown": 0, "abandoned_in_flight_overflow": 0,
            "skipped_start_from_end": 0, "skipped_start_from_end_bytes": 0, "bad_signature": 0,
            "polls_capped": 0, "reclaimed": 0, "poison_dead_lettered": 0, "trimmed_before_processing": 0,
            "acked": 0,
        }
        self.expired_in_flight_on_start = []
        self.offset = 0
        self.started_at_ms = int(self._wall_time_ms())
        start_id = "$" if str(start_from or "").strip().lower() == "end" else "0"
        created = bus.ensure_group(self.group, start_id=start_id)
        self.resume_mode = ("start_from_end" if start_id == "$" else "start_from_beginning") if created else "resume"
        self._load_recent_context()
        print(
            f"[events_consumer] backend=redis mode={self.resume_mode} stream={getattr(bus, 'stream', '')} "
            f"group={self.group} consumer={self.consumer} max_deliveries={self.max_deliveries} "
            f"claim_idle_ms={self.claim_idle_ms} resume_max_age_seconds={self.resume_max_age_seconds:.0f}"
        )
        _metrics_hook("set_dead_letter_depth", self._dead_letter_depth())

    def current_utc_iso(self) -> str:
        if self._clock is not None:
            return str(self._clock())
        return current_utc_iso()

    # -- state lives in Redis ------------------------------------------------
    def _commit(self) -> None:
        self._dirty = False

    def _dead_letter_depth(self) -> int:
        try:
            return int(self.bus.dead_letter_length())
        except Exception:
            return int(self.stats["dead_lettered"])

    def _load_recent_context(self) -> None:
        try:
            messages = self.bus.recent(self.max_recent or 0)
        except Exception as error:
            self._log_warning("events_bus_recent_unavailable", error=type(error).__name__)
            return
        for message in messages:
            if not message.data:
                continue
            obj, _reason = self._parse_line(message.data.strip())
            if obj is None:
                self.stats["invalid_in_preload"] += 1
                continue
            self._add_context(_event_dedup_key(obj), normalize_event_record(obj, seen_at=self.current_utc_iso()))

    def _bus_dead_letter(self, message: Any, reason: str) -> None:
        self.stats["dead_lettered"] += 1
        if reason == "max_deliveries_exceeded":
            self.stats["poison_dead_lettered"] += 1
        self._log_warning(
            "events_dead_lettered",
            reason=reason,
            message_id=message.message_id,
            deliveries=message.deliveries,
            dead_letter_stream=str(getattr(self.bus, "dead_letter_stream", "")),
        )
        self.bus.dead_letter(self.group, message, reason)

    def _ack(self, message_ids: List[str]) -> None:
        if message_ids:
            self.stats["acked"] += int(self.bus.ack(self.group, message_ids) or 0)

    def _is_backlog(self, message: Any) -> bool:
        return bool(message.reclaimed) or (0 < int(message.timestamp_ms) < self.started_at_ms)

    # -- public API --------------------------------------------------------
    def poll(self) -> List[Dict[str, Any]]:
        new_events: List[Dict[str, Any]] = []
        expired: List[Dict[str, Any]] = []
        with self._lock:
            budget = self.max_events_per_poll
            own = set(self._message_ids.values())
            if own:
                # Still being decided here: keep them from looking abandoned.
                try:
                    self.bus.refresh(self.group, self.consumer, sorted(own))
                except Exception as error:
                    self._log_warning("events_bus_refresh_failed", error=type(error).__name__, count=len(own))
            messages = list(self.bus.claim_stale(self.group, self.consumer, min_idle_ms=self.claim_idle_ms,
                                                 count=budget))
            messages += list(self.bus.read_new(self.group, self.consumer, max(0, budget - len(messages))))
            if len(messages) >= budget:
                self.stats["polls_capped"] += 1  # REL-07: the rest waits in the stream
            for message in messages:
                if message.reclaimed:
                    self.stats["reclaimed"] += 1
                if message.data is None:
                    # Trimmed by retention before anyone finished it: loud, never silent.
                    self.stats["trimmed_before_processing"] += 1
                    self._log_warning("events_bus_entry_trimmed_before_processing",
                                      message_id=message.message_id, group=self.group)
                    _metrics_hook("record_events_dropped", "trimmed_before_processing", 1)
                    self._ack([message.message_id])
                    continue
                if message.message_id in own:
                    continue  # our own in-flight entry, claimed back by us: not a new delivery
                if message.deliveries > self.max_deliveries:
                    self._bus_dead_letter(message, "max_deliveries_exceeded")
                    continue
                stripped = message.data.strip()
                if len(stripped) > self.max_line_bytes:
                    self._bus_dead_letter(message, "line_too_large")
                    continue
                obj, reason = self._parse_line(stripped)
                if obj is None:
                    self._bus_dead_letter(message, reason)
                    continue
                key = _event_dedup_key(obj)
                if key in self._in_flight:
                    self.stats["duplicates"] += 1
                    continue
                if key in self._processed_keys or self.bus.is_done(self.group, key):
                    # Finished here or by another consumer, not yet acknowledged: never twice.
                    self.stats["duplicates"] += 1
                    self._ack([message.message_id])
                    continue
                normalized = normalize_event_record(obj, seen_at=self.current_utc_iso())
                structured_logging.ensure_event_trace_id(normalized)
                if self._is_backlog(message) and self.resume_max_age_seconds > 0:
                    age = self._event_age_seconds(obj)
                    if age is None or age > self.resume_max_age_seconds:
                        self.stats["expired"] += 1
                        self._remember_processed(key)
                        self._add_context(key, normalized)
                        self.bus.mark_done(self.group, key)
                        self._ack([message.message_id])
                        expired.append({
                            "source": obj.get("source"),
                            "item_id": obj.get("item_id"),
                            "title": str(obj.get("title", "") or "")[:120],
                            "seen_at": obj.get("seen_at"),
                            "age_seconds": None if age is None else round(age, 1),
                            "reclaimed": bool(message.reclaimed),
                        })
                        continue
                self._remember_processed(key)
                self._add_context(key, normalized)
                self._message_ids[key] = message.message_id
                self._track_in_flight(key, normalized)
                tracing.record_event(normalized)  # OBS-02: the event span roots its trace
                new_events.append(normalized)
            self.stats["delivered"] += len(new_events)
        _metrics_hook("set_dead_letter_depth", self._dead_letter_depth())
        if expired:
            _metrics_hook("record_events_dropped", "expired_on_resume", len(expired))
            self._log_warning(
                "events_expired_on_resume",
                count=len(expired),
                max_age_seconds=self.resume_max_age_seconds,
                latest=expired[-3:],
            )
        return new_events

    def _finish(self, keys: List[str]) -> None:
        """Done-marker, then XACK (marker first: a crash in between can only cause an ack later)."""
        ids: List[str] = []
        for key in keys:
            if not key:
                continue
            self.bus.mark_done(self.group, key)
            message_id = self._message_ids.pop(key, "")
            if message_id:
                ids.append(message_id)
        self._ack(ids)

    def mark_done(self, events: Any, outcome: str = "completed") -> int:
        with self._lock:
            keys = [key for key in self._keys_of(events) if key in self._in_flight]
            count = super().mark_done(keys, outcome)
            self._finish(keys)
        return count

    def abandon_in_flight(self, reason: str = "shutdown") -> List[Dict[str, Any]]:
        with self._lock:
            abandoned = super().abandon_in_flight(reason)
            # Same rule as the file intake: abandoned on a clean shutdown is never reprocessed.
            self._finish([str(entry.get("key", "") or "") for entry in abandoned])
        return abandoned

    def _track_in_flight(self, key: str, normalized: Dict[str, Any]) -> None:
        before = list(self._in_flight)
        super()._track_in_flight(key, normalized)
        overflowed = [old for old in before if old not in self._in_flight]
        if overflowed:
            self._finish(overflowed)


def create_event_consumer(
    path: Path,
    start_from: str,
    max_recent: int,
    *,
    file_consumer_class: Any = None,
    consumer_name: str = "",
    bus: Any = None,
    env: Optional[Mapping[str, str]] = None,
    clock: Optional[Callable[[], str]] = None,
    **kwargs: Any,
) -> Any:
    """The trader's event intake for ``EVENT_BUS_BACKEND``: the JSONL tail (default) or the Redis consumer group."""
    from market_agent.ingest import event_bus

    source = os.environ if env is None else env
    backend = "redis" if bus is not None else event_bus.resolve_backend(source)
    if backend == "file":
        cls = file_consumer_class or EventFileWatcher
        return cls(path, start_from, max_recent, consumer_name=consumer_name, **kwargs)
    settings = event_bus.consumer_settings_from_env(consumer_name, source)
    resolved_bus = bus if bus is not None else event_bus.redis_bus_from_env(source)
    for file_only in ("offset_path", "dead_letter_path", "max_line_bytes", "persisted_dedup_keys"):
        kwargs.pop(file_only, None)
    return BusEventConsumer(
        resolved_bus,
        group=settings.group,
        consumer=settings.consumer,
        start_from=start_from,
        max_recent=max_recent,
        max_deliveries=settings.max_deliveries,
        claim_idle_ms=settings.claim_idle_ms,
        clock=clock,
        **kwargs,
    )

