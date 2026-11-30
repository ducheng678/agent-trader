"""Durable event bus between the watchers and the trader (REL-01, blueprint 3.2 and 3.3).

The watchers publish signed events (SEC-01: one JSON object per event with an
HMAC in ``_sig``) and the trader consumes them. Two backends sit behind one
interface, chosen with ``EVENT_BUS_BACKEND``:

``file`` (default, development)
    The JSONL file the watchers have always written (``events.jsonl``). The
    publisher appends one complete line per ``O_APPEND`` write; the trader
    tails it with :class:`market_agent.events.EventFileWatcher` (persisted
    offset, in-flight tracking, dead-letter file).

``redis`` (production)
    A Redis stream. The trader reads through a **consumer group** (one group
    per trader, i.e. per account and network, so two traders each see every
    event; standby instances of the same trader share the group):

    * the group's last-delivered id is the persisted offset, and its pending
      entries list (PEL) is the in-flight record;
    * an event is **acknowledged** (``XACK``) only after the trader is done
      with it (``mark_done``), never on read;
    * entries left pending by a consumer that crashed are **reclaimed** with
      ``XAUTOCLAIM`` once idle for ``EVENT_BUS_CLAIM_IDLE_MS`` and delivered
      to the claiming consumer; a shared done-marker (``SET NX``) means an
      event that was finished but not yet acknowledged is never processed
      twice;
    * an entry delivered more than ``EVENT_BUS_MAX_DELIVERIES`` times (a
      poison message that keeps killing its consumer), or one that fails
      validation or its signature, goes to the **dead-letter stream**
      ``<stream>:dead-letter`` and is acknowledged;
    * the stream and its dead-letter stream are **bounded** with
      ``XADD MAXLEN ~`` (``EVENT_BUS_REDIS_MAXLEN``, default 500000 entries,
      at least 10000; ``EVENT_BUS_DEAD_LETTER_MAXLEN``); an entry trimmed
      before it was processed is logged and counted, never dropped silently:
      one trimmed while pending is reported by ``XAUTOCLAIM``, and one
      trimmed **before it was ever delivered** is found by comparing the
      group's last-delivered id with the stream's first id
      (:meth:`RedisStreamEventBus.trimmed_gap`, before every read: the
      group's ``entries-read`` against the stream's ``entries-added``,
      Redis 7). Both are counted in ``trader_events_dropped_total`` and
      alerted on (``ops/alerts/event-bus.rules.yml``);
    * the publisher refuses a ``(source, item_id)`` it already published
      within ``EVENT_BUS_DEDUP_TTL_SECONDS``, across processes. The marker is
      written only **after** the ``XADD`` succeeded: a crash between the two
      can publish an event twice (the consumer's ``(source, item_id)`` dedup
      and done-marker drop the copy), never lose it.

    With ``EVENT_BUS_FILE_MIRROR`` (default on) the publisher also appends
    every event to the JSONL file as an archive for replay and backups;
    nothing tails it.

Environment::

    EVENT_BUS_BACKEND             file | redis (default file)
    EVENT_BUS_REDIS_URL           Redis URL (default MARKET_AGENT_REDIS_URL)
    EVENT_BUS_REDIS_STREAM        stream key (default market_agent:events)
    EVENT_BUS_REDIS_GROUP         consumer group (default trader.<account-network>)
    EVENT_BUS_CONSUMER_ID         consumer name (default <hostname>-<pid>)
    EVENT_BUS_REDIS_MAXLEN        stream retention, entries (default 500000, minimum 10000)
    EVENT_BUS_DEAD_LETTER_MAXLEN  dead-letter retention, entries (default 10000)
    EVENT_BUS_MAX_DELIVERIES      deliveries before dead-letter (default 3)
    EVENT_BUS_CLAIM_IDLE_MS       idle time before a pending entry is reclaimed (default 300000);
                                  keep it above the longest decision a consumer can be busy with
    EVENT_BUS_DEDUP_TTL_SECONDS   publish and done-marker lifetime (default 604800)
    EVENT_BUS_FILE_MIRROR         also append to the JSONL file with redis (default true)

A Redis backend that cannot be reached is a start-up error: there is no
silent fallback to the file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Protocol, Sequence, Tuple

logger = logging.getLogger(__name__)

BACKEND_ENV = "EVENT_BUS_BACKEND"
BACKENDS = ("file", "redis")
DEFAULT_STREAM = "market_agent:events"
DEAD_LETTER_SUFFIX = ":dead-letter"
# Retention sized so a trader that is down for days still finds its backlog:
# at the watchers' peak rate (a few thousand events a day) this is months.
DEFAULT_MAXLEN = 500_000
MIN_MAXLEN = 10_000
DEFAULT_DEAD_LETTER_MAXLEN = 10_000
DEFAULT_MAX_DELIVERIES = 3
DEFAULT_CLAIM_IDLE_MS = 300_000
DEFAULT_DEDUP_TTL_SECONDS = 7 * 24 * 3600
EVENT_FIELD = "event"


class EventBusError(RuntimeError):
    """The configured event bus cannot be used."""


def _text(env: Mapping[str, str], name: str, default: str = "") -> str:
    return str(env.get(name, "") or "").strip() or default


def _int(env: Mapping[str, str], name: str, default: int, minimum: int = 1) -> int:
    raw = _text(env, name)
    if not raw:
        return default
    try:
        value = int(float(raw))
    except ValueError:
        raise EventBusError(f"{name}={raw!r} is not a number") from None
    if value < minimum:
        raise EventBusError(f"{name} must be at least {minimum}")
    return value


def _truthy(value: str, default: bool) -> bool:
    text = str(value or "").strip().lower()
    if not text:
        return default
    return text not in {"0", "false", "no", "off"}


def resolve_backend(env: Optional[Mapping[str, str]] = None) -> str:
    """``file`` or ``redis`` from ``EVENT_BUS_BACKEND``; anything else is an error."""
    source = os.environ if env is None else env
    value = _text(source, "EVENT_BUS_BACKEND", "file").lower()
    if value not in BACKENDS:
        raise EventBusError(f"{BACKEND_ENV} must be one of {', '.join(BACKENDS)}, got {value!r}")
    return value


def event_key(event: Mapping[str, Any]) -> str:
    """The ``(source, item_id)`` identity used for dedup everywhere (same as the intake key)."""
    source = str(event.get("source", "") or "").strip()
    item_id = str(event.get("item_id", "") or "").strip()
    if not source or not item_id:
        return ""
    return f"{source}\x1f{item_id}"


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return "" if value is None else str(value)


def _mapping(value: Any) -> Dict[str, Any]:
    """An XINFO reply as a ``str``-keyed dict (redis-py returns a dict; a raw reply is a flat list)."""
    if isinstance(value, Mapping):
        return {_decode(key): item for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        items = list(value)
        return {_decode(items[index]): items[index + 1] for index in range(0, len(items) - 1, 2)}
    return {}


def _stream_id_key(message_id: str) -> Tuple[int, int]:
    head, _, tail = str(message_id or "0-0").partition("-")
    try:
        return int(head or 0), int(tail or 0)
    except ValueError:
        return 0, 0


def _record_dropped(reason: str, count: int) -> None:
    try:
        from market_agent.ops import trader_metrics

        trader_metrics.record_events_dropped(reason, count)
    except Exception:  # metrics never break the bus
        logger.debug("metrics hook record_events_dropped failed", exc_info=True)


def _as_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    return ("" if value is None else str(value)).encode("utf-8")


def encode_event(payload: Mapping[str, Any]) -> bytes:
    """One event as its wire form: compact-free JSON exactly as the JSONL file holds it (no newline)."""
    return json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")


def append_line(path: Path, data: bytes, *, fsync: bool = True) -> None:
    """Append ``data`` plus a newline in one ``O_APPEND`` write (readers never see half a line)."""
    line = data.rstrip(b"\n") + b"\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        view = memoryview(line)
        view = view[os.write(fd, view):]
        while view:  # short writes are rare; finish the same line
            view = view[os.write(fd, view):]
        if fsync:
            os.fsync(fd)
    finally:
        os.close(fd)


# --------------------------------------------------------------------------- interface


@dataclass(frozen=True)
class BusMessage:
    """One entry read from the bus: its id, the event bytes and how often it was delivered."""

    message_id: str
    data: Optional[bytes]  # None: the entry was trimmed (retention) before it was processed
    deliveries: int = 1
    reclaimed: bool = False

    @property
    def timestamp_ms(self) -> int:
        """Milliseconds of the stream id (``<ms>-<seq>``); 0 when the id is not a stream id."""
        head = self.message_id.split("-", 1)[0]
        return int(head) if head.isdigit() else 0


class EventPublisher(Protocol):
    """Where the watchers write events."""

    backend: str

    def publish(self, payload: Mapping[str, Any]) -> Optional[str]:
        """Publish one signed event; returns its id, or ``None`` when it was already published."""
        ...


class FileEventBus:
    """The JSONL file backend: one complete line per event, consumed by ``EventFileWatcher``."""

    backend = "file"

    def __init__(self, path: Path, *, fsync: bool = True) -> None:
        self.path = Path(path)
        self.fsync = fsync

    def publish(self, payload: Mapping[str, Any]) -> Optional[str]:
        append_line(self.path, encode_event(payload), fsync=self.fsync)
        return event_key(payload) or None


class RedisStreamEventBus:
    """Redis Streams backend (see the module docstring for the guarantees)."""

    backend = "redis"

    def __init__(
        self,
        client: Any,
        *,
        stream: str = DEFAULT_STREAM,
        maxlen: int = DEFAULT_MAXLEN,
        dead_letter_maxlen: int = DEFAULT_DEAD_LETTER_MAXLEN,
        dedup_ttl_seconds: int = DEFAULT_DEDUP_TTL_SECONDS,
        mirror_path: Optional[Path] = None,
        mirror_fsync: bool = True,
    ) -> None:
        if client is None:
            raise EventBusError("a Redis client is required")
        if not str(stream or "").strip():
            raise EventBusError("the event stream name is empty")
        if min(int(maxlen), int(dead_letter_maxlen), int(dedup_ttl_seconds)) < 1:
            raise EventBusError("retention and dedup TTL must be positive")
        self.client = client
        self.stream = str(stream)
        self.dead_letter_stream = self.stream + DEAD_LETTER_SUFFIX
        self.maxlen = int(maxlen)
        self.dead_letter_maxlen = int(dead_letter_maxlen)
        self.dedup_ttl_seconds = int(dedup_ttl_seconds)
        self.mirror_path = Path(mirror_path) if mirror_path else None
        self.mirror_fsync = mirror_fsync
        # Entries retention trimmed before any consumer of a group read them (this process's count).
        self.trimmed_undelivered = 0

    # ------------------------------------------------------------------ keys

    def _published_key(self, key: str) -> str:
        return f"{self.stream}:published:{_digest(key)}"

    def _done_key(self, group: str, key: str) -> str:
        return f"{self.stream}:group:{group}:done:{_digest(key)}"

    def _trim_accounted_key(self, group: str) -> str:
        return f"{self.stream}:group:{group}:trimmed-undelivered"

    # ------------------------------------------------------------------ publishing

    def _xadd(self, stream: str, fields: Dict[str, Any], maxlen: int) -> str:
        return _decode(self.client.xadd(stream, fields, maxlen=maxlen, approximate=True))

    def publish(self, payload: Mapping[str, Any]) -> Optional[str]:
        """XADD, then the dedup marker: a crash in between duplicates an event, never loses it.

        The marker used to be set first (``SET NX``) and the ``XADD`` sent
        after it, so a process that died in between left a marker for an
        event that was never in the stream, and every retry was refused for
        the marker's lifetime (7 days). Now the marker is checked, the entry
        added, and only then the marker set. Two publishers racing on the
        same event can both add it; the consumer group drops the second by
        its ``(source, item_id)`` key and done-marker.
        """
        key = event_key(payload)
        marker = self._published_key(key) if key else ""
        if marker and self.client.get(marker):
            return None  # another watcher process (or an earlier run) already published it
        data = encode_event(payload)
        message_id = self._xadd(self.stream, {EVENT_FIELD: data}, self.maxlen)
        if marker:
            try:
                if not self.client.set(marker, "1", ex=self.dedup_ttl_seconds, nx=True):
                    logger.info("event bus: %s was published concurrently by another process; the consumer "
                                "deduplicates it", self.stream)
            except Exception as error:  # the entry is in the stream: a missing marker only risks a duplicate
                logger.warning("event bus dedup marker write failed after XADD (%s): a retry may duplicate "
                               "the event; the consumer deduplicates it", type(error).__name__)
        if self.mirror_path is not None:
            try:
                append_line(self.mirror_path, data, fsync=self.mirror_fsync)
            except OSError as error:  # the stream copy is authoritative; the mirror is an archive
                logger.error("event bus file mirror %s write failed: %r", self.mirror_path, error)
        return message_id

    # ------------------------------------------------------------------ consuming

    def ensure_group(self, group: str, *, start_id: str = "0") -> bool:
        """Create the consumer group (and the stream) if needed; ``True`` when it was created now."""
        try:
            self.client.xgroup_create(self.stream, group, id=start_id, mkstream=True)
            return True
        except Exception as error:
            if "BUSYGROUP" in str(error):
                return False
            raise

    @staticmethod
    def _entries(raw: Any) -> List[Tuple[str, Optional[bytes]]]:
        entries: List[Tuple[str, Optional[bytes]]] = []
        for item in raw or []:
            if not item:
                continue
            message_id, fields = item[0], item[1] if len(item) > 1 else None
            data: Optional[bytes] = None
            if isinstance(fields, Mapping):
                for name, value in fields.items():
                    if _decode(name) == EVENT_FIELD:
                        data = _as_bytes(value)
                        break
                else:
                    data = b""
            entries.append((_decode(message_id), data))
        return entries

    # ------------------------------------------------------------------ retention gaps

    def trimmed_gap(self, group: str) -> int:
        """Entries ``MAXLEN ~`` trimmed before they were ever delivered to ``group`` (newly found).

        A gap exists when the group's last-delivered id is older than the
        stream's first retained id: every entry between them is gone. How
        many is ``entries-added - entries-read`` (the group's lag) minus the
        entries still in the stream (all of them come after the last
        delivered one). ``entries-read`` is not re-estimated after Redis
        delivers past a gap, so the entries already reported are kept in a
        per-group counter in Redis and subtracted: each lost entry is counted
        once, across consumers and restarts. Returns 0 when there is no new
        gap, or when the server does not report the counters (Redis < 7).
        """
        try:
            stream_info = self.client.xinfo_stream(self.stream)
            groups = self.client.xinfo_groups(self.stream)
        except Exception as error:  # older server, missing stream, or a client without XINFO
            logger.debug("event bus gap check unavailable: %s", type(error).__name__)
            return 0
        info = _mapping(stream_info)
        group_info = next((_mapping(item) for item in groups or []
                           if _decode(_mapping(item).get("name")) == group), None)
        if group_info is None:
            return 0
        last_delivered = _decode(group_info.get("last-delivered-id")) or "0-0"
        first_entry = info.get("first-entry")
        first_id = _decode(first_entry[0]) if first_entry else ""
        added, read = info.get("entries-added"), group_info.get("entries-read")
        if added is None or read is None:
            return 0
        length = int(info.get("length", 0) or 0)
        if first_id and _stream_id_key(last_delivered) >= _stream_id_key(first_id):
            return 0  # the next entry this group reads is still in the stream
        missing = int(added) - int(read) - length
        if missing <= 0:
            return 0
        accounted_key = self._trim_accounted_key(group)
        accounted = int(_decode(self.client.get(accounted_key)) or 0)
        new = missing - accounted
        if new <= 0:
            return 0
        self.client.set(accounted_key, str(missing))
        logger.error("event bus %s: %d entries were trimmed (MAXLEN %d) before group %s ever read them "
                     "(last delivered %s, first retained %s)", self.stream, new, self.maxlen, group,
                     last_delivered, first_id or "-")
        return new

    def read_new(self, group: str, consumer: str, count: int) -> List[BusMessage]:
        """Entries never delivered to this group (``XREADGROUP >``); they join the PEL.

        Before reading, :meth:`trimmed_gap` checks for entries retention
        removed before this group got them; they are counted
        (``trimmed_undelivered``, ``trader_events_dropped_total{reason=
        "trimmed_before_delivery"}``) and logged, never dropped silently.
        """
        if count <= 0:
            return []
        lost = self.trimmed_gap(group)
        if lost > 0:
            self.trimmed_undelivered += lost
            _record_dropped("trimmed_before_delivery", lost)
        raw = self.client.xreadgroup(group, consumer, {self.stream: ">"}, count=count)
        messages: List[BusMessage] = []
        for _stream, items in raw or []:
            for message_id, data in self._entries(items):
                messages.append(BusMessage(message_id, data, 1, False))
        return messages

    def _delivery_counts(self, group: str, ids: Sequence[str]) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for message_id in ids:
            try:
                rows = self.client.xpending_range(self.stream, group, min=message_id, max=message_id, count=1)
            except Exception:
                logger.debug("xpending_range failed for %s", message_id, exc_info=True)
                rows = []
            for row in rows or []:
                if isinstance(row, Mapping):
                    counts[_decode(row.get("message_id"))] = int(row.get("times_delivered", 1) or 1)
        return counts

    def claim_stale(self, group: str, consumer: str, *, min_idle_ms: int, count: int) -> List[BusMessage]:
        """Take over entries another consumer left pending for at least ``min_idle_ms`` (``XAUTOCLAIM``)."""
        if count <= 0:
            return []
        result = self.client.xautoclaim(self.stream, group, consumer, min_idle_ms, start_id="0-0", count=count)
        claimed: List[Tuple[str, Optional[bytes]]] = []
        deleted: List[str] = []
        if result:
            claimed = self._entries(result[1] if len(result) > 1 else [])
            if len(result) > 2:
                deleted = [_decode(item) for item in result[2] or []]
        counts = self._delivery_counts(group, [message_id for message_id, _ in claimed])
        messages = [BusMessage(message_id, data, counts.get(message_id, 2), True) for message_id, data in claimed]
        # Redis 7 reports entries trimmed while pending separately; they are
        # removed from the PEL by XAUTOCLAIM itself.
        messages.extend(BusMessage(message_id, None, 0, True) for message_id in deleted)
        return messages

    def refresh(self, group: str, consumer: str, message_ids: Iterable[str]) -> int:
        """Reset the idle time of entries this consumer still works on (``XCLAIM JUSTID``: no delivery counted).

        Without it a decision that takes longer than the claim idle time would
        be reclaimed by another consumer while this one is still acting on it.
        """
        ids = [message_id for message_id in message_ids if message_id]
        if not ids:
            return 0
        claimed = self.client.xclaim(self.stream, group, consumer, 0, ids, justid=True)
        return len(claimed or [])

    def ack(self, group: str, message_ids: Iterable[str]) -> int:
        ids = [message_id for message_id in message_ids if message_id]
        if not ids:
            return 0
        return int(self.client.xack(self.stream, group, *ids) or 0)

    def is_done(self, group: str, key: str) -> bool:
        return bool(key) and bool(self.client.get(self._done_key(group, key)))

    def mark_done(self, group: str, key: str) -> bool:
        """Record that ``group`` finished ``key``; ``False`` when it was already recorded."""
        if not key:
            return False
        return bool(self.client.set(self._done_key(group, key), "1", ex=self.dedup_ttl_seconds, nx=True))

    def dead_letter(self, group: str, message: BusMessage, reason: str) -> str:
        """Copy ``message`` with ``reason`` to the dead-letter stream, then acknowledge it."""
        fields: Dict[str, Any] = {
            "reason": str(reason),
            "source_id": message.message_id,
            "group": group,
            "deliveries": str(int(message.deliveries)),
            EVENT_FIELD: message.data or b"",
        }
        dead_id = self._xadd(self.dead_letter_stream, fields, self.dead_letter_maxlen)
        self.ack(group, [message.message_id])
        return dead_id

    def recent(self, count: int) -> List[BusMessage]:
        """The newest ``count`` entries, oldest first (context only; nothing is delivered)."""
        if count <= 0:
            return []
        raw = self.client.xrevrange(self.stream, count=count)
        return [BusMessage(message_id, data, 0, False) for message_id, data in reversed(self._entries(raw))]

    def length(self) -> int:
        return int(self.client.xlen(self.stream) or 0)

    def dead_letter_length(self) -> int:
        return int(self.client.xlen(self.dead_letter_stream) or 0)


# --------------------------------------------------------------------------- construction from the environment


def redis_client_from_env(env: Optional[Mapping[str, str]] = None) -> Any:
    source = os.environ if env is None else env
    url = _text(source, "EVENT_BUS_REDIS_URL") or _text(source, "MARKET_AGENT_REDIS_URL")
    if not url:
        raise EventBusError("EVENT_BUS_BACKEND=redis needs EVENT_BUS_REDIS_URL or MARKET_AGENT_REDIS_URL")
    try:
        import redis
    except ImportError as error:  # pragma: no cover - redis is a locked dependency
        raise EventBusError("EVENT_BUS_BACKEND=redis needs the redis package") from error
    from market_agent.execution.key_custody import redis_url_with_credentials

    url = redis_url_with_credentials(url, source)
    client = redis.Redis.from_url(url, socket_timeout=5.0, socket_connect_timeout=5.0)
    try:
        client.ping()
    except Exception as error:
        raise EventBusError(f"event bus Redis is unreachable ({type(error).__name__})") from None
    return client


def redis_bus_from_env(env: Optional[Mapping[str, str]] = None, *, client: Any = None,
                       mirror_path: Optional[Path] = None) -> RedisStreamEventBus:
    source = os.environ if env is None else env
    mirror = mirror_path if _truthy(_text(source, "EVENT_BUS_FILE_MIRROR"), True) else None
    return RedisStreamEventBus(
        client if client is not None else redis_client_from_env(source),
        stream=_text(source, "EVENT_BUS_REDIS_STREAM", DEFAULT_STREAM),
        maxlen=_int(source, "EVENT_BUS_REDIS_MAXLEN", DEFAULT_MAXLEN, minimum=MIN_MAXLEN),
        dead_letter_maxlen=_int(source, "EVENT_BUS_DEAD_LETTER_MAXLEN", DEFAULT_DEAD_LETTER_MAXLEN),
        dedup_ttl_seconds=_int(source, "EVENT_BUS_DEDUP_TTL_SECONDS", DEFAULT_DEDUP_TTL_SECONDS),
        mirror_path=mirror,
        mirror_fsync=_truthy(_text(source, "WATCH_EVENTS_FSYNC"), True),
    )


def publisher_from_env(path: Path, env: Optional[Mapping[str, str]] = None, *, client: Any = None,
                       fsync: bool = True) -> EventPublisher:
    """The watchers' publisher: the JSONL file at ``path``, or the Redis stream (mirrored to ``path``)."""
    source = os.environ if env is None else env
    if resolve_backend(source) == "redis":
        return redis_bus_from_env(source, client=client, mirror_path=Path(path))
    return FileEventBus(Path(path), fsync=fsync)


def consumer_group_name(consumer_name: str = "", env: Optional[Mapping[str, str]] = None) -> str:
    source = os.environ if env is None else env
    configured = _text(source, "EVENT_BUS_REDIS_GROUP")
    if configured:
        return configured
    name = str(consumer_name or "").strip()
    if name.endswith(".lock"):
        name = name[: -len(".lock")]
    return f"trader.{name or 'default'}"


def consumer_id(env: Optional[Mapping[str, str]] = None) -> str:
    source = os.environ if env is None else env
    return _text(source, "EVENT_BUS_CONSUMER_ID") or f"{socket.gethostname()}-{os.getpid()}"


@dataclass(frozen=True)
class ConsumerSettings:
    group: str
    consumer: str
    max_deliveries: int
    claim_idle_ms: int


def consumer_settings_from_env(consumer_name: str = "", env: Optional[Mapping[str, str]] = None) -> ConsumerSettings:
    source = os.environ if env is None else env
    return ConsumerSettings(
        group=consumer_group_name(consumer_name, source),
        consumer=consumer_id(source),
        max_deliveries=_int(source, "EVENT_BUS_MAX_DELIVERIES", DEFAULT_MAX_DELIVERIES),
        claim_idle_ms=_int(source, "EVENT_BUS_CLAIM_IDLE_MS", DEFAULT_CLAIM_IDLE_MS, minimum=0),
    )
