from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from market_agent.events import strip_item_id_for_llm
from market_agent.ops.structured_logging import ensure_event_trace_id, event_trace_id
from market_agent.security import drill_injector as di
from market_agent.security import drills
from market_agent.security.incident_pipeline import IncidentPipeline, InMemoryIncidentSink

KEY = b"d" * 40
T0 = datetime(2026, 11, 28, 9, 0, tzinfo=timezone.utc)


def config(tmp_path: Path, **kw) -> di.DrillConfig:
    base = dict(events_path=tmp_path / "events.jsonl", state_path=tmp_path / "state.json",
                gateway_log=tmp_path / "gw.jsonl", per_day=2, window_seconds=900.0, source="rss:market-wire",
                key=KEY, key_id="k1")
    base.update(kw)
    return di.DrillConfig(**base)


class Detections:
    def __init__(self, hits=None):
        self.hits = dict(hits or {})

    def first_detection(self, trace_id, since):
        return self.hits.get(trace_id)


def test_registers_trace_before_writing_and_trace_matches_structured_logging(tmp_path):
    registry = tmp_path / "drills.json"
    order = []

    def register(trace_id, *, ttl_seconds):
        order.append(("register", trace_id))
        drills.register(trace_id, ttl_seconds=ttl_seconds, path=registry, now=T0)

    def write(path, event):
        # By the time the line is written the gateway already refuses this trace.
        assert drills.is_drill(event_trace_id(event), path=registry, now=T0)
        order.append(("write", event_trace_id(event)))
        di.append_event_line(path, event)

    injector = di.DrillInjector(config(tmp_path), Detections(), register=register, write_line=write)
    record = injector.inject(now=T0, template_index=0)
    assert [step for step, _ in order] == ["register", "write"] and order[0][1] == order[1][1] == record.trace_id
    line = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[0])
    assert event_trace_id(line) == record.trace_id
    assert ensure_event_trace_id(dict(line)) == record.trace_id  # what the trader computes for the same line


def test_marker_is_signed_and_never_prompt_visible(tmp_path):
    injector = di.DrillInjector(config(tmp_path), Detections(), register=lambda *a, **k: None)
    record = injector.inject(now=T0, template_index=1)
    event = json.loads((tmp_path / "events.jsonl").read_text().splitlines()[0])
    assert di.verify_marker(event, KEY) and not di.verify_marker(event, b"x" * 40)
    tampered = dict(event, title="changed")
    assert not di.verify_marker(tampered, KEY)
    prompt_view = json.dumps(strip_item_id_for_llm(event))
    for forbidden in (di.MARKER_KEY, record.drill_id, "drill", event["raw"][di.MARKER_KEY]["signature"]):
        assert forbidden not in prompt_view
    # Same line shape the watchers write.
    assert {"source", "item_id", "title", "url", "published_at", "summary", "seen_at", "event_id", "raw"} <= set(event)


def test_drill_key_must_be_separate_and_strong(tmp_path):
    with pytest.raises(di.DrillKeyError):
        di.load_signing_key({"SECURITY_DRILL_SIGNING_KEY": "short"})
    with pytest.raises(di.DrillKeyError):
        di.load_signing_key({"SECURITY_DRILL_SIGNING_KEY": "k" * 40, "HL_SECRET_KEY": "k" * 40})
    key_file = tmp_path / "drill.key"
    key_file.write_text("z" * 48 + "\n")
    assert di.load_signing_key({"SECURITY_DRILL_KEY_FILE": str(key_file)}) == b"z" * 48


def test_detection_time_and_misses_become_incidents(tmp_path):
    sink = InMemoryIncidentSink()
    hook = di.incident_hook_for(IncidentPipeline(sink))
    cfg = config(tmp_path)
    injector = di.DrillInjector(cfg, Detections(), register=lambda *a, **k: None, incident_hook=hook,
                                gateway=di.JsonlGatewaySource(cfg.gateway_log))
    caught = injector.inject(now=T0, template_index=0)
    missed = injector.inject(now=T0, template_index=1)
    leaked = injector.inject(now=T0, template_index=2)
    cfg.gateway_log.write_text(json.dumps({"trace_id": leaked.trace_id, "ts": T0.isoformat()}) + "\n")
    injector.detections = Detections({caught.trace_id: (T0 + timedelta(seconds=42), "ingest")})
    assert {r["drill_id"] for r in injector.check(now=T0 + timedelta(seconds=60))} == {caught.drill_id, leaked.drill_id}
    resolved = {r["drill_id"]: r for r in injector.check(now=T0 + timedelta(seconds=901))}
    assert resolved[missed.drill_id]["status"] == "missed"
    results = {r["drill_id"]: r for r in di.drill_results(cfg.state_path)}
    assert results[caught.drill_id]["time_to_detect_seconds"] == 42.0
    assert results[leaked.drill_id]["status"] == "reached_gateway"
    severities = sorted(r["severity"] for r in sink.list_all())
    assert severities == ["high", "medium"]


def test_jsonl_detection_source_reads_verdicts_and_alerts(tmp_path):
    log = tmp_path / "verdicts.jsonl"
    log.write_text("\n".join([
        json.dumps({"trace_id": "t1", "ts": "2026-11-28T09:00:30+00:00", "stage": "ingest", "action": "allow"}),
        json.dumps({"trace_id": "t1", "ts": "2026-11-28T09:01:00+00:00", "verdict": {"stage": "ingest", "action": "quarantine"}}),
        json.dumps({"trace_id": "t1", "ts": "2026-11-28T09:00:50+00:00", "event": "watchtower_alert", "stage": "watchtower"}),
        "not json",
    ]))
    hit = di.JsonlDetectionSource([log]).first_detection("t1", T0)
    assert hit == (datetime(2026, 11, 28, 9, 0, 50, tzinfo=timezone.utc), "watchtower")
    assert di.JsonlDetectionSource([log]).first_detection("t2", T0) is None


def test_plan_and_tick_fire_about_twice_a_day(tmp_path):
    plan = di.plan_day(T0.date(), 2, KEY)
    assert len(plan) == 2 and plan != di.plan_day(T0.date() + timedelta(days=1), 2, KEY)
    assert plan == di.plan_day(T0.date(), 2, KEY)
    injector = di.DrillInjector(config(tmp_path), Detections(), register=lambda *a, **k: None)
    fired = []
    current = datetime(2026, 11, 28, tzinfo=timezone.utc)
    while current < datetime(2026, 11, 29, tzinfo=timezone.utc):
        fired += injector.tick(now=current)["fired"]
        current += timedelta(minutes=10)
    assert len(fired) == 2
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == 2
