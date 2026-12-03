"""End to end with LLM_PROVIDER=anthropic through an offline SDK stand-in: the live engine, the live loop
(no real order: the exchange is a fake and live trading is off), the live evaluation harness and the governed
workflow. The OpenAI default stays as it was (scripted smoke evaluation)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from market_agent.evaluation.claude_fakes import FakeAnthropicClient, claude_message, json_message
from market_agent.workflow_eval_v2_dataset import EvaluationDatasetV2

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "evals" / "fixtures" / "scripted-smoke-v2"


@pytest.fixture
def anthropic_env(monkeypatch, tmp_path):
    for name in ("LIVE_LLM_PROVIDER", "WORKFLOW_LLM_PROVIDER", "OPENAI_ACTIVE_MODEL", "OPENAI_PASSIVE_MODEL",
                 "OPENAI_FALLBACK_MODEL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-a-real-key")
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "test")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    monkeypatch.setenv("HELPER_MARKET_MAINLINE_LATEST_PATH", str(tmp_path / "logs" / "mainline.json"))
    monkeypatch.setenv("HELPER_MATERIALLY_NEW_FIRST_EVENTS_PATH", str(tmp_path / "logs" / "first_events.jsonl"))
    return tmp_path


def _phase_of(request: dict[str, Any]) -> str:
    schema = ((request.get("output_config") or {}).get("format") or {}).get("schema") or {}
    properties = set(schema.get("properties") or {})
    if "trigger_event_relevance" in properties:
        return "passive_event_judge"
    if {"entry_price", "stop_loss_price"} <= properties:
        return "passive_technical_pricing"
    if "market_mainline_context" in properties:
        return "market_news_context"
    return "playbook"


def _scripted(answers: dict[str, Any]):
    def script(request: dict[str, Any]) -> Any:
        answer = answers[_phase_of(request)]
        return answer(request) if callable(answer) else json_message(answer, model=request["model"])
    return script


LONG = {"passive_event_judge": {"trigger_event_relevance": "relevant", "trigger_confidence": 0.9, "action": "long"},
        "passive_technical_pricing": {"entry_price": 100000.0, "stop_loss_price": 98000.0}}


def test_the_live_harness_production_executor_runs_the_engine_on_claude(anthropic_env, monkeypatch):
    from market_agent.evaluation.live_harness import production_live_executor

    monkeypatch.setenv("MARKET_AGENT_EVAL_CODE_REVISION", "abc123")
    fake = FakeAnthropicClient(_scripted(LONG))
    executor = production_live_executor({"client": fake})
    assert set(executor.evaluated_model_ids) == {"claude-opus-5-5"}
    case = next(item for item in EvaluationDatasetV2.load(SMOKE / "manifest.json").cases
                if item.case_id == "smoke-long-etf-inflow")
    observation = executor.run_case(case, 0)
    assert observation.action == "long"
    assert [_phase_of(request) for request in fake.requests] == ["passive_event_judge", "passive_event_judge", "passive_technical_pricing"]
    for request in fake.requests:
        assert request["model"] == "claude-opus-5-5"
        assert "temperature" not in request and "thinking" not in request
        assert request["output_config"]["effort"] == "medium"  # OPENAI_PASSIVE_REASONING_EFFORT default
        assert request["messages"][0]["role"] == "user" and request["system"]


def test_the_live_harness_needs_anthropic_credentials(anthropic_env, monkeypatch):
    from market_agent.evaluation.factories import ExecutorConfigurationError
    from market_agent.evaluation.live_harness import production_live_executor

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("MARKET_AGENT_EVAL_CODE_REVISION", "abc123")
    with pytest.raises(ExecutorConfigurationError, match="ANTHROPIC_API_KEY"):
        production_live_executor()


def _engine(anthropic_env, monkeypatch, script) -> tuple[Any, FakeAnthropicClient]:
    from market_agent import claude_runtime
    from market_agent.agent_runtime import DiscretionaryLLMEngine

    fake = FakeAnthropicClient(script)
    monkeypatch.setattr(claude_runtime, "_default_client_factory", lambda **_kwargs: fake)
    engine = DiscretionaryLLMEngine()
    engine.openai_retry_delay_seconds = 0.0
    engine.retry_sleep = lambda _seconds: None
    return engine, fake


def _passive_decision(engine: Any) -> Any:
    trigger = {"source": "wire", "title": "Spot bitcoin ETF inflows hit a record", "published_at":
               "2026-12-03T00:00:00Z"}
    playbook, _debug = engine._call_passive_two_step_model(
        phase="context_only", trigger_event=trigger, recent_events=[trigger],
        trade_symbol_context={"execution_symbol": "BTC", "display_name": "BTC", "mid_price": 100000.0},
        active_symbol="BTC", market_mainline_context=None, chart_input_context=None,
        reasoning_effort=engine.passive_reasoning_effort, trade_symbol_label="BTC")
    return playbook


def test_the_trader_engine_is_built_on_claude_and_one_decision_runs_end_to_end(anthropic_env, monkeypatch, tmp_path):
    from market_agent.claude_runtime import ClaudeMessagesRuntime
    from market_agent.convergence.chaos import FakeExchange, FakeReader, LONG_POSITION, make_executor, run_live_loop

    engine, fake = _engine(anthropic_env, monkeypatch, _scripted(LONG))
    assert isinstance(engine.client, ClaudeMessagesRuntime) and engine.llm_provider == "anthropic"
    assert (engine.active_model, engine.passive_model, engine.openai_fallback_model) == (
        "claude-opus-5-5", "claude-opus-5-5", "claude-haiku-5-5")
    executor = make_executor(tmp_path / "loop", FakeReader(LONG_POSITION), exchange := FakeExchange())
    loop = run_live_loop(lambda: _passive_decision(engine), executor, ticks=1)
    assert loop.decisions == 1 and not loop.decision_errors
    # Two judge samples (the pricing step runs only when the trader's corroboration rules let the trade on).
    assert [_phase_of(request) for request in fake.requests][:2] == ["passive_event_judge", "passive_event_judge"]
    assert all(request["model"] == "claude-opus-5-5" for request in fake.requests)
    # The order, if the playbook executes now, reached only the fake exchange (live trading is off).
    assert exchange.opens() == len(loop.entries) and exchange.closes() == 1


def test_a_claude_refusal_drops_the_decision_and_makes_no_entry(anthropic_env, monkeypatch, tmp_path):
    from market_agent.convergence.chaos import FakeExchange, FakeReader, LONG_POSITION, make_executor, run_live_loop

    refusal = {"passive_event_judge": lambda request: claude_message(
        text="", model=request["model"], stop_reason="refusal",
        stop_details={"type": "refusal", "category": "general_harms"}),
        "passive_technical_pricing": LONG["passive_technical_pricing"]}
    engine, fake = _engine(anthropic_env, monkeypatch, _scripted(refusal))
    executor = make_executor(tmp_path / "loop", FakeReader(LONG_POSITION), exchange := FakeExchange())
    loop = run_live_loop(lambda: _passive_decision(engine), executor, ticks=2)
    assert loop.decisions == 2 and len(loop.decision_errors) == 2
    assert all("logic/refusal" in error for error in loop.decision_errors)
    assert not loop.entries and exchange.opens() == 0 and exchange.closes() == 1
    # Two judge samples per decision, each sent once: never retried, never sent to a fallback model.
    assert len(fake.requests) == 4 and {request["model"] for request in fake.requests} == {"claude-opus-5-5"}
    assert engine._live_provider_breaker().state("claude-opus-5-5") == "closed"


def test_the_governed_workflow_runs_on_the_claude_client(monkeypatch):
    """The real workflow (coordinator, specialists, reflection, risk gate) with every tier on Claude."""
    from typing import cast

    from market_agent.backend.settings import BackendSettings
    from market_agent.convergence.chaos import _RecordingClock
    from market_agent.evaluation import faults
    from market_agent.evaluation.node_fakes import MemoryAudit, driver_releases, driver_schemas
    from market_agent.ops import budget_ledger
    from market_agent.workflow_agent_contracts import ModelTier
    from market_agent.workflow_agent_driver import AgentDriver
    from market_agent.workflow_circuit_breaker import CircuitBreaker
    from market_agent.workflow_claude_client import ClaudeModelClient
    from market_agent.workflow_fallback import FallbackPolicy
    from market_agent.workflow_graph import CoordinatedWorkflow
    from market_agent.workflow_production_application import ProductionDependencies, ProductionWorkflowApplication
    from market_agent.workflow_retry_policy import RetryPolicy

    case = faults.FAULT_FIXTURE[0]
    clock = _RecordingClock(faults._epoch(case["task_input"]["as_of"]) + 60.0)
    reference = faults.default_model_client()
    pending: dict[str, Any] = {}

    def script(request: dict[str, Any]) -> Any:
        answer = reference.invoke(pending["request"])
        content = answer.content if isinstance(answer.content, str) else json.dumps(answer.content)
        return claude_message(text=content, model=request["model"], input_tokens=300, output_tokens=80,
                              cache_read=100, message_id=f"msg_{len(fake.requests)}")

    fake = FakeAnthropicClient(script)
    claude = ClaudeModelClient(client=fake, clock=clock.now)

    class Capture:
        provider_name = "anthropic"

        def invoke(self, request: Any) -> Any:
            pending["request"] = request
            return claude.invoke(request)

    attempts: list[Any] = []
    audit = MemoryAudit()

    def driver_factory(tenant_id: str, attempt_observer: Any, *, cancellation_check: Any = None) -> Any:
        return AgentDriver(
            model_client=budget_ledger.wrap_governed_model_client(Capture()), audit_observer=audit, clock=clock,
            random=lambda low, high: high, prompt_releases=driver_releases(), output_schemas=driver_schemas(),
            retry_policy=RetryPolicy(base_delay=0.25, max_delay=4.0, max_attempts=3),
            circuit_breaker=CircuitBreaker(failure_threshold=3, cooldown=30.0),
            fallback_policy=FallbackPolicy((ModelTier.SOL, ModelTier.TERRA, ModelTier.LUNA)),
            model_costs={ModelTier.SOL: 0.10, ModelTier.TERRA: 0.05, ModelTier.LUNA: 0.01},
            attempt_observer=lambda usage: (attempts.append(usage), attempt_observer(usage)),
        )

    dependencies = ProductionDependencies(
        settings=BackendSettings(environment="test"), driver_factory=driver_factory,
        audit_writer=cast(Any, audit), memory_repository=None, embedding_client=None,
        completion_hook=lambda *_args: None,
        prompt_release_manager=SimpleNamespace(current=lambda: SimpleNamespace(release_digest="0" * 64)),
        clock=clock.now, workflow_factory=CoordinatedWorkflow)
    result = ProductionWorkflowApplication(lambda: dependencies).execute_workflow(
        faults.workflow_request(case, salt="claude-governed")).result
    assert result is not None and result.final_action is not None
    provider_attempts = [item for item in attempts if item.source == "provider_response"]
    assert provider_attempts and fake.requests
    assert {item.provider for item in provider_attempts} == {"anthropic"}
    assert {item.pricing_model_id for item in provider_attempts} <= {"claude-opus-5-5", "claude-sonnet-5-5",
                                                                      "claude-haiku-5-5"}
    assert all("temperature" not in request and "thinking" not in request for request in fake.requests)


def test_the_scripted_smoke_evaluation_still_passes_with_the_openai_default(tmp_path, monkeypatch):
    from market_agent import evaluation_cli

    for name in ("LLM_PROVIDER", "LIVE_LLM_PROVIDER", "WORKFLOW_LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MARKET_AGENT_EVAL_CODE_REVISION", "claude-parity-test")
    code, summary = evaluation_cli.run([
        "run", "--datasets", str(SMOKE / "manifest.json"),
        "--executor-factory", "market_agent.evaluation.factories:scripted_executor",
        "--script", str(SMOKE / "scripts.json"), "--thresholds", str(SMOKE / "thresholds.json"),
        "--runs", "1", "--output-dir", str(tmp_path / "reports"), "--no-trend",
    ])
    assert code == 0, summary
