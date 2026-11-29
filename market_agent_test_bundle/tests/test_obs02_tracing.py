"""OBS-02: OpenTelemetry spans for model calls, tool calls, the risk decision and orders, in one trace."""

from __future__ import annotations

import json
from dataclasses import dataclass
from types import SimpleNamespace
from unittest import mock

import pytest

from market_agent.ops import structured_logging, tracing

pytest.importorskip("opentelemetry.sdk.trace")
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter  # noqa: E402


@pytest.fixture
def exporter():
    memory = InMemorySpanExporter()
    tracing.install_exporter(memory)
    yield memory
    tracing.reset_tracing()


def spans_by_name(memory):
    result = {}
    for item in memory.get_finished_spans():
        result.setdefault(item.name, []).append(item)
    return result


class FakeAdapter:
    name = "openai"

    def complete(self, request):
        from market_agent.providers.base import ModelResponse

        return ModelResponse(provider="openai", model=request.model, text=json.dumps({"action": "long"}),
                             input_tokens=120, output_tokens=30, cached_input_tokens=20)


class FakeExchange:
    def order(self, name, is_buy, sz, limit_px, order_type, reduce_only=False, cloid=None, builder=None):
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 1}}]}}}


def test_scripted_decision_exports_event_model_tool_risk_and_order_spans_in_one_trace(exporter, tmp_path,
                                                                                   monkeypatch):
    from market_agent.execution.gateway.exchange_lanes import LaneLimitedExchange
    from market_agent.execution.risk_guard import PreTradeGuard, RiskLimits
    from market_agent.providers.base import ModelRequest
    from market_agent.providers.fallback import ProviderRouter

    event = {"source": "truth_social", "item_id": "12345", "title": "tariffs"}
    trace_id = structured_logging.ensure_event_trace_id(event)
    tracing.record_event(event)
    with structured_logging.bind_trace_id(trace_id):
        router = ProviderRouter({"openai": FakeAdapter()})
        decision, _ = router.complete_json(ModelRequest(model="gpt-5.4", system="s", user="u"), agent="playbook")
        response = SimpleNamespace(output=[SimpleNamespace(type="web_search_call", status="completed"),
                                           SimpleNamespace(type="message", status="completed")])
        assert tracing.record_tool_calls(response, phase="market_news_context") == 1
        monkeypatch.setenv("TRADING_HALT_PATH", str(tmp_path / "halt.json"))
        guard = PreTradeGuard(RiskLimits.from_env())
        verdict = guard.check_risk_increase(symbol="BTC", order_notional_usd=100.0,
                                            resulting_position_notional_usd=100.0, leverage=2,
                                            account_equity_usd=1_000.0)
        assert verdict.allowed and decision == {"action": "long"}
        exchange = LaneLimitedExchange(FakeExchange())
        exchange.order("BTC", True, 0.01, 100.0, {"limit": {"tif": "Gtc"}}, reduce_only=False,
                       cloid="0x" + "ab" * 16)
        exchange.order("BTC", False, 0.01, 95.0, {"trigger": {"isMarket": True}}, reduce_only=True)

    spans = spans_by_name(exporter)
    assert {"event", "model.call", "tool.call", "risk.check", "order"} <= set(spans)
    expected = tracing.otel_trace_id(trace_id)
    every = [item for group in spans.values() for item in group]
    assert {item.context.trace_id for item in every} == {expected}
    assert all(item.attributes["market_agent.trace_id"] == trace_id for item in every)

    model = spans["model.call"][0].attributes
    assert model["gen_ai.system"] == "openai" and model["gen_ai.request.model"] == "gpt-5.4"
    assert model["market_agent.phase"] == "playbook" and model["market_agent.outcome"] == "success"
    assert model["gen_ai.usage.input_tokens"] == 120 and model["gen_ai.usage.output_tokens"] == 30
    assert spans["tool.call"][0].attributes["market_agent.tool"] == "web_search"
    risk = spans["risk.check"][0].attributes
    assert risk["market_agent.outcome"] == "allowed" and risk["market_agent.risk.symbol"] == "BTC"
    entry, stop = sorted(spans["order"], key=lambda item: item.attributes["market_agent.order.reduce_only"])
    assert entry.attributes["market_agent.order.lane"] == "order"
    assert entry.attributes["market_agent.order.side"] == "buy"
    assert entry.attributes["market_agent.order.cloid"] == "0x" + "ab" * 16
    assert entry.attributes["market_agent.outcome"] == "ok"
    assert stop.attributes["market_agent.order.lane"] == "protective"
    # Nothing that looks like a key reaches an order span.
    for item in spans["order"]:
        assert not any("key" in name or "sign" in name or "wallet" in name for name in item.attributes)


def test_live_path_model_call_span_carries_phase_tokens_cost_and_outcome(exporter):
    from market_agent.tool_calling import ToolCallingMixin

    engine = ToolCallingMixin()
    engine.client = mock.Mock()
    usage = SimpleNamespace(input_tokens=1_000, output_tokens=200, total_tokens=1_200, input_tokens_details={},
                            output_tokens_details={})
    engine.client.create.return_value = SimpleNamespace(output=[], usage=usage, model="gpt-5.4")
    engine.retry_sleep = lambda _seconds: None
    with structured_logging.bind_trace_id("f" * 32):
        engine._provider_call_with_retry(phase="playbook", timeout_seconds=5,
                                         request_kwargs={"model": "gpt-5.4", "input": "x"}, model_label="gpt-5.4")
    (call,) = exporter.get_finished_spans()
    assert call.context.trace_id == int("f" * 32, 16)
    attributes = call.attributes
    assert attributes["market_agent.phase"] == "playbook" and attributes["market_agent.attempt"] == 1
    assert attributes["gen_ai.usage.input_tokens"] == 1_000 and attributes["market_agent.cost_usd"] > 0
    assert attributes["market_agent.outcome"] == "success"


def test_failed_attempts_are_error_spans(exporter):
    from market_agent.tool_calling import LLMCallError, ToolCallingMixin

    class Timeout(TimeoutError):
        pass

    engine = ToolCallingMixin()
    engine.client = mock.Mock()
    engine.client.create.side_effect = Timeout("slow")
    engine.retry_sleep = lambda _seconds: None
    engine.openai_max_attempts = 2
    with pytest.raises(LLMCallError):
        engine._provider_call_with_retry(phase="playbook", timeout_seconds=5,
                                         request_kwargs={"model": "gpt-5.4", "input": "x"}, model_label="gpt-5.4")
    spans = exporter.get_finished_spans()
    assert len(spans) == 2
    assert all(item.attributes["market_agent.outcome"] == "timeout" for item in spans)
    assert all(item.status.status_code.name == "ERROR" for item in spans)


def test_attributes_are_redacted(exporter):
    with tracing.span("probe", api_key="sk-proj-" + "a" * 30, note="Bearer abc.def.ghi",
                      detail={"private_key": "0x" + "1" * 64}, input_tokens=5):
        pass
    (probe,) = exporter.get_finished_spans()
    attributes = probe.attributes
    assert attributes["api_key"] == structured_logging.REDACTED
    assert "abc.def.ghi" not in attributes["note"]
    assert "1" * 64 not in attributes["detail"]
    assert attributes["input_tokens"] == 5


def test_frozen_exceptions_pass_through_a_span_untouched(exporter):
    @dataclass(frozen=True)
    class Frozen(Exception):
        code: str = "x"

    error = Frozen()
    with pytest.raises(Frozen) as raised:
        with tracing.model_call_span(provider="openai", model="m"):
            raise error
    assert raised.value is error
    (failed,) = exporter.get_finished_spans()
    assert failed.attributes["error.type"] == "Frozen" and failed.status.status_code.name == "ERROR"


def test_export_is_off_by_default_and_follows_standard_otel_variables():
    assert tracing.exporter_name_from_env({}) == "none"
    assert tracing.exporter_name_from_env({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://collector:4318"}) == "otlp"
    assert tracing.exporter_name_from_env({"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://c:4318/v1/traces"}) == "otlp"
    assert tracing.exporter_name_from_env({"OTEL_TRACES_EXPORTER": "console"}) == "console"
    assert tracing.exporter_name_from_env({"OTEL_TRACES_EXPORTER": "otlp", "OTEL_SDK_DISABLED": "true"}) == "none"
    assert tracing.exporter_name_from_env({"OTEL_TRACES_EXPORTER": "none",
                                           "OTEL_EXPORTER_OTLP_ENDPOINT": "http://c:4318"}) == "none"
    tracing.reset_tracing()
    try:
        assert tracing.configure_from_env({}) is False
        assert tracing.tracing_enabled() is False
        with tracing.span("noop") as handle:
            assert handle.recording is False
        assert tracing.configure_from_env({"OTEL_EXPORTER_OTLP_ENDPOINT": "http://127.0.0.1:1",
                                           "OTEL_SERVICE_NAME": "trader"}) is True
        assert tracing.tracing_enabled() is True
    finally:
        tracing.reset_tracing()


def test_governed_driver_model_calls_are_spans_in_the_run_trace(exporter):
    from market_agent.workflow_agent_driver import ModelRequest
    from market_agent.workflow_agent_contracts import ModelTier

    # The driver wraps exactly ``self._client.invoke(request)``; exercise the same helper call.
    request = ModelRequest(trace_id="a" * 32, model_tier=ModelTier.TERRA, messages=(("system", "s"),),
                           temperature=0.0, output_schema_id="workflow.technical.v1", output_schema_digest="d",
                           output_schema_json="{}", deadline_epoch=0.0, attempt=0, cost_limit_usd=0.1)
    with tracing.model_call_span(provider="openai", model=f"tier:{request.model_tier.value}",
                                 phase=request.output_schema_id, trace_id=request.trace_id,
                                 attempt=request.attempt) as span:
        span.record_usage(SimpleNamespace(input_tokens=10, output_tokens=2, cost_usd=0.001))
    (call,) = exporter.get_finished_spans()
    assert call.context.trace_id == int("a" * 32, 16)
    assert call.attributes["gen_ai.request.model"] == "tier:terra"
    assert call.attributes["market_agent.cost_usd"] == pytest.approx(0.001)
    import inspect

    from market_agent import workflow_agent_driver

    assert "tracing.model_call_span(" in inspect.getsource(workflow_agent_driver.AgentDriver)
