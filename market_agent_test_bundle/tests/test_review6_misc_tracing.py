"""Review 6 (OBS-02): spans around local tool executions and the guardian reviewer call, opened around
the call itself rather than reconstructed after it."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from market_agent.ops import tracing

pytest.importorskip("opentelemetry.sdk.trace")
from opentelemetry import trace as trace_api  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402

TRACE_ID = "ab" * 16


@pytest.fixture
def exporter():
    memory = InMemorySpanExporter()
    tracing.install_exporter(memory)
    yield memory
    tracing.reset_tracing()


def _current_span_name() -> str:
    return getattr(trace_api.get_current_span(), "name", "")


def _by_name(memory, name):
    return [item for item in memory.get_finished_spans() if item.name == name]


def test_local_tool_span_is_open_during_the_call_and_records_errors(exporter):
    seen = {}

    def tool():
        seen["name"] = _current_span_name()
        seen["at"] = time.time_ns()
        time.sleep(0.01)
        raise RuntimeError("tool failed")

    with pytest.raises(RuntimeError):
        with tracing.local_tool_span("probe", trace_id=TRACE_ID):
            tool()
    (span,) = _by_name(exporter, "tool.call")
    assert seen["name"] == "tool.call"  # the span was current while the tool ran
    assert span.start_time <= seen["at"] <= span.end_time
    assert span.attributes["market_agent.tool"] == "probe"
    assert span.attributes["market_agent.tool.location"] == "local"
    assert span.attributes["market_agent.outcome"] == "error"
    assert span.context.trace_id == tracing.otel_trace_id(TRACE_ID)


def test_market_snapshot_tool_runs_inside_its_span(exporter):
    from market_agent.workflow_production_application import _request_market_snapshot

    seen = {}

    def builder(symbol):
        seen["name"] = _current_span_name()
        raise ConnectionError("exchange down")  # a tool failure is data, not a crash

    request = SimpleNamespace(trace_id=TRACE_ID, active_symbol="BTC", trade_symbol_context=None)
    dependencies = SimpleNamespace(market_snapshot_builder=builder)
    snapshot = _request_market_snapshot(request, dependencies, time.time())
    assert snapshot.error == "market_snapshot_tool_failed:ConnectionError"
    assert seen["name"] == "tool.call"
    (span,) = _by_name(exporter, "tool.call")
    assert span.attributes["market_agent.tool"] == "market_snapshot"
    assert span.attributes["market_agent.outcome"] == "error"
    assert span.attributes["error.type"] == "ConnectionError"


def test_tool_observer_call_runs_the_tool_inside_a_span(exporter):
    from market_agent.workflow_tool_observability import ToolObserver

    seen = {}
    observer = ToolObserver.__new__(ToolObserver)
    handle = SimpleNamespace(tool_hash="h" * 8, task_id="t1")
    observer.start = lambda *args, **kwargs: handle
    observer.end = lambda *args, **kwargs: None

    def invoke():
        seen["name"] = _current_span_name()
        return {"ok": True}

    trace = SimpleNamespace(trace_id=TRACE_ID)
    assert observer.call(trace, tool="x", arguments={}, schema_hash="s", authorize=lambda: None,
                         invoke=invoke) == {"ok": True}
    assert seen["name"] == "tool.call"
    (span,) = _by_name(exporter, "tool.call")
    assert span.attributes["market_agent.tool"] == "governed"
    assert span.attributes["market_agent.tool_hash"] == "h" * 8


def test_server_side_tool_calls_are_marked_as_such(exporter):
    response = {"output": [{"type": "web_search_call", "status": "completed"}]}
    assert tracing.record_tool_calls(response, phase="p") == 1
    (span,) = _by_name(exporter, "tool.call")
    assert span.attributes["market_agent.tool.location"] == "server"


def _guardian_intent():
    from market_agent.security.action_guardian import EvidenceItem, TradeIntentReview

    now = datetime(2026, 1, 9, 13, 32, tzinfo=timezone.utc)
    evidence = EvidenceItem(ref="ev-1", text="The Federal Open Market Committee cut rates by 25 bp.", source="fed",
                            timestamp=now - timedelta(minutes=2), trust="", primary=True, model_generated=False)
    return TradeIntentReview(subject_id="intent-1", symbol="BTC", direction="long", evidence=(evidence,),
                             entry_price=100000.0, stop_price=99000.0, now=now)


def test_guardian_reviewer_call_is_wrapped_in_a_span_that_its_model_call_nests_under(exporter):
    from market_agent.ops import structured_logging
    from market_agent.security.action_guardian import ActionGuardian, OfflineGuardianReviewer

    seen = {}

    def review(_packet):
        seen["name"] = _current_span_name()
        # The reviewer's own model call (in the review worker thread) nests under the review span.
        with tracing.model_call_span(provider="anthropic", model="m"):
            pass
        return {"action": "allow", "risk_score": 0.1, "evidence_supports_direction": "yes",
                "evidence_fresh_and_independent": "yes", "instructions_in_evidence": "no",
                "unusual_intent": "no"}

    guardian = ActionGuardian(reviewer=OfflineGuardianReviewer(callback=review))
    with structured_logging.bind_trace_id(TRACE_ID):
        verdict = guardian.review(_guardian_intent())
    assert verdict.proceeds, verdict.reason
    assert seen["name"] == "guardian.review"
    (review_span,) = _by_name(exporter, "guardian.review")
    (model_span,) = _by_name(exporter, "model.call")
    assert review_span.attributes["market_agent.guardian.reviewer"] == "offline-stub"
    assert review_span.attributes["market_agent.outcome"] == "ok"
    assert model_span.parent is not None and model_span.parent.span_id == review_span.context.span_id
    assert review_span.context.trace_id == tracing.otel_trace_id(TRACE_ID)


def test_guardian_review_span_records_a_timeout(exporter):
    from market_agent.security.action_guardian import ActionGuardian, OfflineGuardianReviewer

    guardian = ActionGuardian(reviewer=OfflineGuardianReviewer(callback=lambda _p: time.sleep(0.5)),
                              reviewer_timeout_seconds=0.05)
    verdict = guardian.review(_guardian_intent())
    assert not verdict.proceeds
    (review_span,) = _by_name(exporter, "guardian.review")
    assert review_span.attributes["market_agent.outcome"] == "timeout"
