"""REL-01: the durable event bus (Redis Streams consumer groups, and the JSONL file default).

The Redis backend is exercised against an in-memory fake that implements the
stream commands the bus uses (fakeredis when installed). The fake follows
Redis semantics: XREADGROUP ``>`` adds entries to the pending list,
XAUTOCLAIM moves idle pending entries to the claimer and increments their
delivery count, XADD MAXLEN trims the oldest entries.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from market_agent.events import BusEventConsumer, EventFileWatcher, create_event_consumer
from market_agent.ingest import event_bus
from market_agent.ingest.event_bus import EventBusError, FileEventBus, RedisStreamEventBus
from market_agent.security.event_signing import sign_event

KEY = b"k" * 48


class FakeRedis:
    """In-memory subset of Redis: strings with NX/EX and the stream commands used by the bus."""

    def __init__(self) -> None:
        self.now_ms = 1_700_000_000_000
        self.strings: Dict[str, str] = {}
        self.streams: Dict[str, List[tuple]] = {}
        self.groups: Dict[tuple, Dict[str, Any]] = {}
        self._seq = 0

    # strings
    def ping(self) -> bool:
        return True

    def set(self, key, value, ex=None, nx=False):
        if nx and key in self.strings:
            return None
        self.strings[key] = value
        return True

    def get(self, key):
        return self.strings.get(key)

    def delete(self, *keys):
        return sum(1 for key in keys if self.strings.pop(key, None) is not None)

    # streams
    def _next_id(self) -> str:
        self._seq += 1
        return f"{self.now_ms}-{self._seq}"

    def xadd(self, name, fields, id="*", maxlen=None, approximate=True):
        entries = self.streams.setdefault(name, [])
        message_id = self._next_id()
        entries.append((message_id, {str(k).encode(): v if isinstance(v, bytes) else str(v).encode()
                                     for k, v in fields.items()}))
        if maxlen is not None:
            del entries[:max(0, len(entries) - int(maxlen))]
        return message_id.encode()

    def xlen(self, name):
        return len(self.streams.get(name, []))

    def xgroup_create(self, name, groupname, id="$", mkstream=False):
        if name not in self.streams:
            if not mkstream:
                raise RuntimeError("ERR no such key")
            self.streams[name] = []
        if (name, groupname) in self.groups:
            raise RuntimeError("BUSYGROUP Consumer Group name already exists")
        last = self.streams[name][-1][0] if id == "$" and self.streams[name] else "0-0"
        self.groups[(name, groupname)] = {"last": last, "pending": {}}
        return True

    @staticmethod
    def _key(message_id: str) -> tuple:
        ms, seq = message_id.split("-")
        return int(ms), int(seq)

    def _fields(self, name, message_id):
        for entry_id, fields in self.streams.get(name, []):
            if entry_id == message_id:
                return fields
        return None

    def xreadgroup(self, groupname, consumername, streams, count=None, block=None):
        out = []
        for name, cursor in streams.items():
            group = self.groups[(name, groupname)]
            assert cursor == ">"
            items = []
            for entry_id, fields in self.streams.get(name, []):
                if self._key(entry_id) <= self._key(group["last"]):
                    continue
                if count is not None and len(items) >= count:
                    break
                group["last"] = entry_id
                group["pending"][entry_id] = {"consumer": consumername, "delivered_ms": self.now_ms, "count": 1}
                items.append((entry_id.encode(), dict(fields)))
            if items:
                out.append([name.encode(), items])
        return out

    def xack(self, name, groupname, *ids):
        if (name, groupname) not in self.groups:
            return 0
        pending = self.groups[(name, groupname)]["pending"]
        return sum(1 for message_id in ids if pending.pop(message_id, None) is not None)

    def xautoclaim(self, name, groupname, consumername, min_idle_time, start_id="0-0", count=None):
        pending = self.groups[(name, groupname)]["pending"]
        claimed, deleted = [], []
        for message_id in sorted(pending, key=self._key):
            info = pending[message_id]
            if self.now_ms - info["delivered_ms"] < int(min_idle_time):
                continue
            if count is not None and len(claimed) + len(deleted) >= count:
                break
            fields = self._fields(name, message_id)
            if fields is None:
                del pending[message_id]
                deleted.append(message_id.encode())
                continue
            info.update(consumer=consumername, delivered_ms=self.now_ms, count=info["count"] + 1)
            claimed.append((message_id.encode(), dict(fields)))
        return [b"0-0", claimed, deleted]

    def xclaim(self, name, groupname, consumername, min_idle_time, message_ids, justid=False):
        pending = self.groups[(name, groupname)]["pending"]
        claimed = []
        for message_id in message_ids:
            info = pending.get(message_id)
            if info is None or self.now_ms - info["delivered_ms"] < int(min_idle_time):
                continue
            info.update(consumer=consumername, delivered_ms=self.now_ms,
                        count=info["count"] + (0 if justid else 1))
            claimed.append(message_id.encode())
        return claimed

    def xpending_range(self, name, groupname, min, max, count, consumername=None, idle=None):
        pending = self.groups[(name, groupname)]["pending"]
        rows = []
        for message_id in sorted(pending, key=self._key):
            if self._key(min) <= self._key(message_id) <= self._key(max):
                info = pending[message_id]
                rows.append({"message_id": message_id.encode(), "consumer": info["consumer"].encode(),
                             "time_since_delivered": self.now_ms - info["delivered_ms"],
                             "times_delivered": info["count"]})
        return rows[:count]

    def xrevrange(self, name, max="+", min="-", count=None):
        entries = list(reversed(self.streams.get(name, [])))
        return [(entry_id.encode(), dict(fields)) for entry_id, fields in entries[:count]]


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _event(item_id: str, *, seen_at: Optional[datetime] = None) -> dict:
    payload = {"source": "unit", "item_id": item_id, "title": f"headline {item_id}", "url": "",
               "seen_at": _iso(seen_at or datetime.now(timezone.utc))}
    return sign_event(payload, KEY)


@pytest.fixture
def redis_bus() -> RedisStreamEventBus:
    return RedisStreamEventBus(FakeRedis(), stream="test:events", maxlen=1000, dead_letter_maxlen=100)


def _consumer(bus: RedisStreamEventBus, name: str, **kwargs: Any) -> BusEventConsumer:
    fake = bus.client
    kwargs.setdefault("claim_idle_ms", 1000)
    kwargs.setdefault("max_deliveries", 3)
    return BusEventConsumer(bus, group="trader.unit", consumer=name, signing_key=KEY, require_signature=True,
                            wall_time_ms=lambda: fake.now_ms + 1, **kwargs)


def _ids(events) -> list:
    return [event["item_id"] for event in events]


def test_backend_selection_is_explicit(monkeypatch):
    assert event_bus.resolve_backend({}) == "file"
    assert event_bus.resolve_backend({"EVENT_BUS_BACKEND": "redis"}) == "redis"
    with pytest.raises(EventBusError):
        event_bus.resolve_backend({"EVENT_BUS_BACKEND": "kafka"})
    # Redis selected without a URL is a start-up error, never a silent fallback to the file.
    with pytest.raises(EventBusError):
        event_bus.redis_client_from_env({"EVENT_BUS_BACKEND": "redis"})


def test_file_backend_is_the_default_consumer(tmp_path):
    consumer = create_event_consumer(tmp_path / "events.jsonl", "beginning", 10, env={},
                                     signing_key=KEY, require_signature=True)
    assert type(consumer) is EventFileWatcher
    FileEventBus(tmp_path / "events.jsonl").publish(_event("f1"))
    assert _ids(consumer.poll()) == ["f1"]


def test_ack_only_after_processing(redis_bus):
    consumer = _consumer(redis_bus, "c1")
    redis_bus.publish(_event("a"))
    events = consumer.poll()
    assert _ids(events) == ["a"]
    group = redis_bus.client.groups[("test:events", "trader.unit")]
    assert len(group["pending"]) == 1, "read is not an acknowledgement"
    consumer.mark_done(events)
    assert group["pending"] == {}
    assert consumer.stats["acked"] == 1


def test_crash_before_ack_redelivers_exactly_once_to_another_consumer(redis_bus):
    fake = redis_bus.client
    crashed = _consumer(redis_bus, "host-a")
    redis_bus.publish(_event("crash-me"))
    assert _ids(crashed.poll()) == ["crash-me"]
    # host-a dies here: no mark_done, no ack.
    survivor = _consumer(redis_bus, "host-b")
    third = _consumer(redis_bus, "host-c")
    assert survivor.poll() == [], "not reclaimed before the idle threshold"
    fake.now_ms += 1500
    redelivered = survivor.poll()
    assert _ids(redelivered) == ["crash-me"]
    assert survivor.stats["reclaimed"] == 1
    # Already owned by host-b now: nobody else gets it.
    assert third.poll() == []
    survivor.mark_done(redelivered)
    fake.now_ms += 5000
    assert third.poll() == [] and survivor.poll() == []
    assert fake.groups[("test:events", "trader.unit")]["pending"] == {}


def test_finished_but_unacked_event_is_not_processed_twice(redis_bus, monkeypatch):
    fake = redis_bus.client
    first = _consumer(redis_bus, "host-a")
    redis_bus.publish(_event("done-not-acked"))
    events = first.poll()
    # The done-marker is written, then the process dies before XACK.
    monkeypatch.setattr(first, "_ack", lambda ids: None)
    first.mark_done(events)
    assert len(fake.groups[("test:events", "trader.unit")]["pending"]) == 1
    second = _consumer(redis_bus, "host-b")
    fake.now_ms += 1500
    assert second.poll() == []
    assert second.stats["duplicates"] == 1
    assert fake.groups[("test:events", "trader.unit")]["pending"] == {}


def test_republished_event_is_deduplicated(redis_bus):
    consumer = _consumer(redis_bus, "c1")
    assert redis_bus.publish(_event("once")) is not None
    assert redis_bus.publish(_event("once")) is None  # publisher dedup (SET NX)
    # Even if a second copy reaches the stream, the consumer's dedup drops it.
    redis_bus.client.xadd("test:events", {"event": event_bus.encode_event(_event("once"))})
    events = consumer.poll()
    assert _ids(events) == ["once"]
    consumer.mark_done(events)
    assert consumer.poll() == []


def test_retention_is_bounded(redis_bus):
    bus = RedisStreamEventBus(redis_bus.client, stream="bounded:events", maxlen=5, dead_letter_maxlen=2)
    for index in range(20):
        bus.publish(_event(f"r{index}"))
    assert bus.length() == 5
    for index in range(4):
        bus.dead_letter("g", event_bus.BusMessage(f"1-{index}", b"{}"), "test")
    assert bus.dead_letter_length() == 2


def test_entry_trimmed_while_pending_is_counted_not_silent(redis_bus):
    fake = redis_bus.client
    bus = RedisStreamEventBus(fake, stream="trim:events", maxlen=1)
    consumer = BusEventConsumer(bus, group="g", consumer="a", signing_key=KEY, require_signature=True,
                                claim_idle_ms=0, wall_time_ms=lambda: fake.now_ms - 10)
    bus.publish(_event("t1"))
    assert _ids(consumer.poll()) == ["t1"]  # pending, never acked (crash)
    bus.publish(_event("t2"))  # trims t1 out of the stream while it is pending
    other = BusEventConsumer(bus, group="g", consumer="b", signing_key=KEY, require_signature=True,
                             claim_idle_ms=0, wall_time_ms=lambda: fake.now_ms - 10)
    events = other.poll()
    assert _ids(events) == ["t2"]
    assert other.stats["trimmed_before_processing"] == 1


def test_poison_message_ends_in_dead_letter(redis_bus):
    fake = redis_bus.client
    redis_bus.publish(_event("poison"))
    # Each consumer takes it and dies before acknowledging it.
    for attempt in range(3):
        consumer = _consumer(redis_bus, f"victim-{attempt}")
        fake.now_ms += 1500
        assert _ids(consumer.poll()) == ["poison"], attempt
    last = _consumer(redis_bus, "survivor")
    fake.now_ms += 1500
    assert last.poll() == []
    assert last.stats["poison_dead_lettered"] == 1
    assert redis_bus.dead_letter_length() == 1
    _dead_id, fields = fake.streams["test:events:dead-letter"][0]
    assert fields[b"reason"] == b"max_deliveries_exceeded"
    assert json.loads(fields[b"event"])["item_id"] == "poison"
    assert fake.groups[("test:events", "trader.unit")]["pending"] == {}


def test_bad_signature_and_malformed_entries_are_dead_lettered(redis_bus):
    consumer = _consumer(redis_bus, "c1")
    forged = _event("forged")
    forged["title"] = "tampered"
    redis_bus.publish(forged)
    redis_bus.client.xadd("test:events", {"event": b"{not json"})
    assert consumer.poll() == []
    reasons = [fields[b"reason"] for _id, fields in redis_bus.client.streams["test:events:dead-letter"]]
    assert reasons == [b"bad_signature", b"malformed_json"]
    assert redis_bus.client.groups[("test:events", "trader.unit")]["pending"] == {}


def test_backlog_older_than_resume_window_is_expired_explicitly(redis_bus):
    old = datetime.now(timezone.utc) - timedelta(hours=2)
    redis_bus.publish(_event("stale", seen_at=old))
    redis_bus.publish(_event("fresh"))
    consumer = _consumer(redis_bus, "c1", resume_max_age_seconds=900)
    events = consumer.poll()
    assert _ids(events) == ["fresh"]
    assert consumer.stats["expired"] == 1
    assert len(redis_bus.client.groups[("test:events", "trader.unit")]["pending"]) == 1  # only "fresh"


def test_clean_shutdown_abandons_and_acks(redis_bus):
    consumer = _consumer(redis_bus, "c1")
    redis_bus.publish(_event("in-flight"))
    consumer.poll()
    abandoned = consumer.abandon_in_flight("shutdown")
    assert [entry["item_id"] for entry in abandoned] == ["in-flight"]
    assert redis_bus.client.groups[("test:events", "trader.unit")]["pending"] == {}
    restarted = _consumer(redis_bus, "c2")
    redis_bus.client.now_ms += 5000
    assert restarted.poll() == []


def test_poll_is_bounded(redis_bus):
    consumer = _consumer(redis_bus, "c1", max_events_per_poll=2)
    for index in range(5):
        redis_bus.publish(_event(f"b{index}"))
    assert _ids(consumer.poll()) == ["b0", "b1"]
    assert consumer.stats["polls_capped"] == 1
    assert _ids(consumer.poll()) == ["b2", "b3"]


def test_two_traders_each_get_every_event(redis_bus):
    fake = redis_bus.client
    one = BusEventConsumer(redis_bus, group="trader.a", consumer="x", signing_key=KEY, require_signature=True,
                           wall_time_ms=lambda: fake.now_ms - 10)
    two = BusEventConsumer(redis_bus, group="trader.b", consumer="y", signing_key=KEY, require_signature=True,
                           wall_time_ms=lambda: fake.now_ms - 10)
    redis_bus.publish(_event("shared"))
    assert _ids(one.poll()) == ["shared"] and _ids(two.poll()) == ["shared"]


def test_create_event_consumer_redis_uses_group_per_trader(redis_bus):
    consumer = create_event_consumer(Path("unused"), "beginning", 10, bus=redis_bus,
                                     consumer_name="trader-0xabc-testnet.lock",
                                     env={"EVENT_BUS_CONSUMER_ID": "host-1"},
                                     signing_key=KEY, require_signature=True, offset_path=Path("ignored"))
    assert isinstance(consumer, BusEventConsumer)
    assert consumer.group == "trader.trader-0xabc-testnet" and consumer.consumer == "host-1"


def test_watcher_publishes_through_the_bus_keeping_signature_and_dedup(tmp_path, redis_bus):
    from watchers.common import Event, JsonlWriter

    mirror = tmp_path / "events.jsonl"
    bus = RedisStreamEventBus(redis_bus.client, stream="test:events", mirror_path=mirror)
    writer = JsonlWriter(mirror, signing_key=KEY, bus=bus)
    event = Event(source="unit", item_id="w1", title="watcher headline", url="", published_at="",
                  seen_at=_iso(datetime.now(timezone.utc)))
    assert writer.append(event) is True
    assert writer.append(event) is False  # writer dedup
    # A second watcher process (fresh writer, same stream) cannot publish it again.
    other = JsonlWriter(tmp_path / "other.jsonl", signing_key=KEY, bus=bus)
    assert other.append(event) is False
    assert bus.length() == 1
    consumer = _consumer(bus, "c1")
    events = consumer.poll()
    assert _ids(events) == ["w1"] and "_sig" not in events[0]
    # The mirror holds the same signed line the file backend would have written.
    line = json.loads(mirror.read_text(encoding="utf-8").strip())
    assert line["_sig"].startswith("v1:")


def test_watcher_file_backend_unchanged(tmp_path):
    from watchers.common import Event, JsonlWriter

    path = tmp_path / "events.jsonl"
    writer = JsonlWriter(path, signing_key=KEY, env={})
    event = Event(source="unit", item_id="f1", title="t", url="", published_at="", seen_at="2026-01-01T00:00:00Z")
    assert writer.append(event) is True and writer.append(event) is False
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_fakeredis_when_installed():
    fakeredis = pytest.importorskip("fakeredis")
    client = fakeredis.FakeRedis()
    bus = RedisStreamEventBus(client, stream="fr:events", maxlen=10)
    consumer = BusEventConsumer(bus, group="g", consumer="c", signing_key=KEY, require_signature=True,
                                claim_idle_ms=0)
    bus.publish(_event("fr1"))
    events = consumer.poll()
    assert _ids(events) == ["fr1"]
    consumer.mark_done(events)
    assert consumer.stats["acked"] == 1


def test_slow_decision_is_not_stolen_while_its_consumer_is_alive(redis_bus):
    fake = redis_bus.client
    busy = _consumer(redis_bus, "busy")
    standby = _consumer(redis_bus, "standby")
    redis_bus.publish(_event("slow"))
    events = busy.poll()
    for _ in range(5):  # a long decision; the busy consumer keeps polling between steps
        fake.now_ms += 900
        assert busy.poll() == []
        assert standby.poll() == [], "an entry its consumer is still working on is never redelivered"
    pending = fake.groups[("test:events", "trader.unit")]["pending"]
    assert [info["count"] for info in pending.values()] == [1]  # refresh is not a delivery
    busy.mark_done(events)
    assert pending == {}


def test_real_redis_when_configured():
    """The crash, reclaim, ack and poison path against a real Redis (``TEST_REDIS_URL``)."""
    import os
    import time as _time
    import uuid

    url = os.environ.get("TEST_REDIS_URL", "").strip()
    if not url:
        pytest.skip("TEST_REDIS_URL is not set")
    import redis

    client = redis.Redis.from_url(url)
    stream = f"p7test:{uuid.uuid4().hex}"
    bus = RedisStreamEventBus(client, stream=stream, maxlen=50, dead_letter_maxlen=10)
    try:
        def consumer(name):
            return BusEventConsumer(bus, group="g", consumer=name, signing_key=KEY, require_signature=True,
                                    claim_idle_ms=50, max_deliveries=2)

        crashed = consumer("a")
        bus.publish(_event("real-1"))
        assert _ids(crashed.poll()) == ["real-1"]
        _time.sleep(0.1)
        survivor = consumer("b")
        redelivered = survivor.poll()
        assert _ids(redelivered) == ["real-1"] and survivor.stats["reclaimed"] == 1
        survivor.mark_done(redelivered)
        assert client.xpending(stream, "g")["pending"] == 0
        bus.publish(_event("real-poison"))
        assert _ids(consumer("c").poll()) == ["real-poison"]
        _time.sleep(0.1)
        assert _ids(consumer("d").poll()) == ["real-poison"]
        _time.sleep(0.1)
        last = consumer("e")
        assert last.poll() == [] and last.stats["poison_dead_lettered"] == 1
        assert bus.dead_letter_length() == 1
        for index in range(80):
            bus.publish(_event(f"bulk-{index}"))
        assert bus.length() <= 150  # MAXLEN ~ trims in whole macro nodes
    finally:
        client.delete(stream, stream + ":dead-letter")
        for key in client.scan_iter(f"{stream}:*"):
            client.delete(key)
