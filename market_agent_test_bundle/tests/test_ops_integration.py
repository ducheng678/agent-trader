from __future__ import annotations

from market_agent.events import strip_item_id_for_llm
from market_agent.ops import trader_metrics
from market_agent.ops.metrics import MetricsRegistry
from market_agent.ops.structured_logging import ensure_event_trace_id


def test_trace_id_is_stable_and_never_reaches_the_prompt():
    event = {"source": "fed", "item_id": "abc", "title": "Rate decision"}
    first = ensure_event_trace_id(dict(event))
    second = ensure_event_trace_id(dict(event))
    assert first == second
    tagged = dict(event)
    ensure_event_trace_id(tagged)
    assert "trace_id" in tagged
    assert "trace_id" not in strip_item_id_for_llm(tagged)


def test_guard_rejections_and_orders_reach_the_trader_metrics():
    from market_agent.execution.risk_guard import GuardDecision

    registry = MetricsRegistry()
    trader_metrics.use_registry(registry)
    try:
        trader_metrics.record_guard_decision(GuardDecision(False, "leverage_limit", "x"))
        trader_metrics.record_order("market", "accepted")
        trader_metrics.record_llm_call("gpt-5.4", "success", 0.01, agent="playbook")
        text = registry.render()
    finally:
        trader_metrics.use_registry(MetricsRegistry())
    assert 'risk_rejections_total{code="leverage_limit"}' in text
    assert "trader_orders_total" in text
    assert "llm_calls_total" in text
