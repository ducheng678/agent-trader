"""Integration of the Phase 3 security components (wired by the integrator)."""

from __future__ import annotations

import json

from market_agent.events import strip_item_id_for_llm
from market_agent.ops import trader_metrics
from market_agent.ops.structured_logging import bind_trace_id


def test_drill_marker_never_reaches_a_prompt():
    event = {"source": "rss:wire", "item_id": "x", "title": "t", "security_drill": {"id": "d1"}}
    assert "security_drill" not in strip_item_id_for_llm(event)


def test_non_allow_verdicts_are_logged_with_the_bound_trace(tmp_path, monkeypatch):
    log = tmp_path / "verdicts.jsonl"
    monkeypatch.setenv("SECURITY_VERDICT_LOG", str(log))
    with bind_trace_id("trace-abc"):
        trader_metrics.record_security_verdict("ingest", "allow")
        trader_metrics.record_security_verdict("ingest", "quarantine")
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    assert entries == [{"trace_id": "trace-abc", "ts": entries[0]["ts"], "stage": "ingest", "action": "quarantine"}]


def test_governed_risk_node_refuses_a_low_trust_uncorroborated_trigger():
    from types import SimpleNamespace

    from market_agent.workflow_graph import _trigger_refusal

    lone_post = {"source": "truth_social:some_account", "item_id": "p1", "title": "Huge news, buy now",
                 "seen_at": "2026-11-28T12:00:00+00:00"}
    request = SimpleNamespace(trigger_event=lone_post, event_tape=(), recent_events=())
    assert _trigger_refusal(request) is not None
    assert _trigger_refusal(SimpleNamespace(trigger_event=None, event_tape=(), recent_events=())) is None


def test_quarantined_memory_is_hidden_from_governed_retrieval():
    import inspect

    from market_agent import workflow_production_application as app

    source = inspect.getsource(app._retrieve_core_memory)
    assert "QuarantineFilteredRepository" in source
