"""Review 7 (L3): the event bus never loses an event to its own dedup marker, and entries that
retention trimmed before they were ever delivered are detected, counted and alerted on."""
from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Dict, List

import pytest
import yaml

from market_agent.events import BusEventConsumer
from market_agent.ingest import event_bus
from market_agent.ingest.event_bus import EventBusError, RedisStreamEventBus
from test_p7_bus_event_bus import KEY, FakeRedis, _event, _ids

ROOT = Path(__file__).resolve().parents[2]


class XinfoRedis(FakeRedis):
    """FakeRedis plus Redis 7's XINFO counters: entries-added per stream, entries-read per group.

    Like Redis 7.0, ``entries-read`` only grows by what XREADGROUP delivers;
    it is not re-estimated when the group reads past a trimmed gap.
    """

    def __init__(self) -> None:
        super().__init__()
        self.added: Dict[str, int] = {}
        self.calls: List[str] = []

    def xadd(self, name, fields, id="*", maxlen=None, approximate=True):
        self.calls.append("xadd")
        self.added[name] = self.added.get(name, 0) + 1
        return super().xadd(name, fields, id=id, maxlen=maxlen, approximate=approximate)

    def set(self, key, value, ex=None, nx=False):
        self.calls.append("set")
        return super().set(key, value, ex=ex, nx=nx)

    def xgroup_create(self, name, groupname, id="$", mkstream=False):
        created = super().xgroup_create(name, groupname, id=id, mkstream=mkstream)
        self.groups[(name, groupname)]["read"] = self.added.get(name, 0) if id == "$" else 0
        return created

    def xreadgroup(self, groupname, consumername, streams, count=None, block=None):
        out = super().xreadgroup(groupname, consumername, streams, count=count, block=block)
        for name, items in out:
            self.groups[(name.decode(), groupname)]["read"] += len(items)
        return out

    def xinfo_stream(self, name):
        entries = self.streams.get(name, [])
        return {"length": len(entries), "entries-added": self.added.get(name, 0),
                "first-entry": (entries[0][0].encode(), entries[0][1]) if entries else None,
                "last-entry": (entries[-1][0].encode(), entries[-1][1]) if entries else None}

    def xinfo_groups(self, name):
        return [{"name": group.encode(), "last-delivered-id": info["last"].encode(),
                 "entries-read": info.get("read", 0), "pending": len(info["pending"])}
                for (stream, group), info in self.groups.items() if stream == name]


def _consumer(bus: RedisStreamEventBus, name: str = "a") -> BusEventConsumer:
    fake = bus.client
    return BusEventConsumer(bus, group="g", consumer=name, signing_key=KEY, require_signature=True,
                            claim_idle_ms=10_000, wall_time_ms=lambda: getattr(fake, "now_ms", 0) - 10)


# --------------------------------------------------------------------------- publisher: marker after XADD


def test_marker_is_written_only_after_a_successful_xadd():
    fake = XinfoRedis()
    bus = RedisStreamEventBus(fake, stream="order:events")
    assert bus.publish(_event("o1")) is not None
    assert fake.calls == ["xadd", "set"]


def test_crash_at_xadd_leaves_no_marker_so_the_retry_publishes():
    fake = XinfoRedis()
    bus = RedisStreamEventBus(fake, stream="crash:events")
    original = fake.xadd

    def dies(*args, **kwargs):
        raise ConnectionError("process killed between the marker and XADD")

    fake.xadd = dies
    with pytest.raises(ConnectionError):
        bus.publish(_event("lost-before"))
    assert not [key for key in fake.strings if ":published:" in key]  # no 7-day tombstone
    fake.xadd = original
    assert bus.publish(_event("lost-before")) is not None
    assert bus.length() == 1


def test_crash_after_xadd_duplicates_but_the_consumer_processes_once():
    fake = XinfoRedis()
    bus = RedisStreamEventBus(fake, stream="dup:events")
    consumer = _consumer(bus)
    original_set = fake.set

    def marker_fails(key, value, ex=None, nx=False):
        if ":published:" in key:
            raise ConnectionError("process killed after XADD")
        return original_set(key, value, ex=ex, nx=nx)

    fake.set = marker_fails
    assert bus.publish(_event("dup")) is not None  # in the stream; the marker write failed
    fake.set = original_set
    assert bus.publish(_event("dup")) is not None  # the retry adds a second copy
    assert bus.publish(_event("dup")) is None  # now the marker exists
    assert bus.length() == 2
    events = consumer.poll()
    assert _ids(events) == ["dup"]
    consumer.mark_done(events)
    assert consumer.poll() == []


# --------------------------------------------------------------------------- retention gaps


def test_entries_trimmed_before_delivery_are_detected_counted_and_reported_once(monkeypatch):
    dropped: List[tuple] = []
    monkeypatch.setattr(event_bus, "_record_dropped", lambda reason, count: dropped.append((reason, count)))
    fake = XinfoRedis()
    bus = RedisStreamEventBus(fake, stream="gap:events", maxlen=3)
    consumer = _consumer(bus)
    bus.publish(_event("g0"))
    first = consumer.poll()
    assert _ids(first) == ["g0"]
    consumer.mark_done(first)
    # The trader is down while ten events arrive; retention keeps only three.
    for index in range(1, 11):
        bus.publish(_event(f"g{index}"))
    assert bus.length() == 3
    events = consumer.poll()
    assert _ids(events) == ["g8", "g9", "g10"]
    assert bus.trimmed_undelivered == 7
    assert dropped == [("trimmed_before_delivery", 7)]
    consumer.mark_done(events)
    # Past the gap: nothing new is reported, by this consumer or a restarted one.
    assert consumer.poll() == []
    restarted = _consumer(RedisStreamEventBus(fake, stream="gap:events", maxlen=3), "b")
    assert restarted.poll() == [] and restarted.bus.trimmed_undelivered == 0
    assert dropped == [("trimmed_before_delivery", 7)]
    # A second outage is a second gap, counted on its own.
    for index in range(11, 16):
        bus.publish(_event(f"g{index}"))
    assert _ids(consumer.poll()) == ["g13", "g14", "g15"]
    assert dropped[-1] == ("trimmed_before_delivery", 2)


def test_no_gap_when_nothing_was_lost():
    fake = XinfoRedis()
    bus = RedisStreamEventBus(fake, stream="nogap:events", maxlen=3)
    consumer = _consumer(bus)
    for index in range(3):
        bus.publish(_event(f"n{index}"))
    events = consumer.poll()
    assert len(events) == 3 and bus.trimmed_undelivered == 0
    consumer.mark_done(events)
    # Old, already-delivered entries trimmed away are not a gap.
    for index in range(3, 6):
        bus.publish(_event(f"n{index}"))
    assert len(consumer.poll()) == 3 and bus.trimmed_undelivered == 0


def test_gap_metric_reaches_trader_events_dropped_total(monkeypatch):
    from market_agent.ops import trader_metrics

    calls: List[tuple] = []
    monkeypatch.setattr(trader_metrics, "record_events_dropped", lambda reason, count=1: calls.append((reason, count)))
    fake = XinfoRedis()
    bus = RedisStreamEventBus(fake, stream="metric:events", maxlen=1)
    consumer = _consumer(bus)
    for index in range(4):
        bus.publish(_event(f"m{index}"))
    consumer.poll()
    assert ("trimmed_before_delivery", 3) in calls


def test_server_without_xinfo_counters_skips_the_check():
    bus = RedisStreamEventBus(FakeRedis(), stream="old:events", maxlen=1)
    consumer = _consumer(bus)
    for index in range(3):
        bus.publish(_event(f"o{index}"))
    assert _ids(consumer.poll()) == ["o2"]
    assert bus.trimmed_gap("g") == 0


def test_real_redis_gap_detection_when_configured():
    url = os.environ.get("TEST_REDIS_URL", "").strip()
    if not url:
        pytest.skip("TEST_REDIS_URL is not set")
    import redis

    client = redis.Redis.from_url(url)
    stream = f"review7:{uuid.uuid4().hex}"
    bus = RedisStreamEventBus(client, stream=stream, maxlen=5)
    try:
        bus.ensure_group("g")
        bus.publish(_event("r0"))
        first = bus.read_new("g", "a", 10)
        bus.ack("g", [message.message_id for message in first])
        # Exact trimming (the fake's model) so the count is deterministic.
        for index in range(1, 21):
            client.xadd(stream, {"event": event_bus.encode_event(_event(f"r{index}"))}, maxlen=5, approximate=False)
        assert bus.trimmed_gap("g") == 15
        assert bus.trimmed_gap("g") == 0  # counted once
        messages = bus.read_new("g", "a", 10)
        assert len(messages) == 5 and bus.trimmed_gap("g") == 0
    finally:
        client.delete(stream)
        for key in client.scan_iter(f"{stream}:*"):
            client.delete(key)


# --------------------------------------------------------------------------- retention size


def test_retention_default_is_large_and_a_tiny_configured_one_is_refused():
    assert event_bus.DEFAULT_MAXLEN >= 500_000
    bus = event_bus.redis_bus_from_env({}, client=FakeRedis())
    assert bus.maxlen == event_bus.DEFAULT_MAXLEN
    with pytest.raises(EventBusError, match="at least"):
        event_bus.redis_bus_from_env({"EVENT_BUS_REDIS_MAXLEN": "1000"}, client=FakeRedis())
    assert event_bus.redis_bus_from_env({"EVENT_BUS_REDIS_MAXLEN": "20000"}, client=FakeRedis()).maxlen == 20_000


# --------------------------------------------------------------------------- alert rules


def test_event_bus_rules_reference_exported_metrics_and_are_all_tested():
    from market_agent.ops import trader_metrics
    from market_agent.ops.metrics import MetricsRegistry

    rules = yaml.safe_load((ROOT / "ops/alerts/event-bus.rules.yml").read_text(encoding="utf-8"))
    tests = yaml.safe_load((ROOT / "ops/alerts/event-bus.rules.test.yml").read_text(encoding="utf-8"))
    registry = MetricsRegistry()
    trader_metrics.TraderMetrics(registry)
    exported = {line.split(" ")[2] for line in registry.render().splitlines() if line.startswith("# TYPE ")}
    alerts = [rule for group in rules["groups"] for rule in group["rules"]]
    assert {rule["alert"] for rule in alerts} == {"EventBusEntriesTrimmedBeforeDelivery",
                                                  "EventBusEntriesTrimmedWhilePending"}
    reasons = set()
    for rule in alerts:
        assert rule["labels"]["severity"] in {"warning", "critical"}
        assert (ROOT / rule["annotations"]["runbook_url"]).is_file()
        names = set(re.findall(r"\b(trader_[a-z_]+)\b", rule["expr"]))
        assert names and names <= exported, names - exported
        assert "for" not in rule  # one lost event is the incident
        reasons |= set(re.findall(r'reason="([a-z_]+)"', rule["expr"]))
    # The reasons the code records.
    assert reasons == {"trimmed_before_delivery", "trimmed_before_processing"}
    source = (ROOT / "market_agent/ingest/event_bus.py").read_text(encoding="utf-8")
    assert '"trimmed_before_delivery"' in source
    assert '"trimmed_before_processing"' in (ROOT / "market_agent/events.py").read_text(encoding="utf-8")
    tested = {case["alertname"] for test in tests["tests"] for case in test["alert_rule_test"]}
    assert tested == {rule["alert"] for rule in alerts}
    assert tests["rule_files"] == ["event-bus.rules.yml"]
