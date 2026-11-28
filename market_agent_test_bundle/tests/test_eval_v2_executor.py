from __future__ import annotations

import json
from pathlib import Path

import pytest

from market_agent.evaluation.factories import ExecutorConfigurationError, production_executor, scripted_executor
from market_agent.evaluation.scripted_provider import ScriptBook, ScriptContext, ScriptedModelProvider
from market_agent.workflow_eval_v2_dataset import EvaluationDatasetV2
from market_agent.workflow_eval_v2_executor import build_workflow_request


FIXTURE_DIR = Path(__file__).resolve().parents[2] / "evals" / "fixtures" / "scripted-smoke-v2"


def _cases():
    return {case.case_id: case for case in EvaluationDatasetV2.load(FIXTURE_DIR / "manifest.json").cases}


@pytest.fixture(scope="module")
def executor():
    built = scripted_executor({"scripts": [FIXTURE_DIR / "scripts.json"]})
    yield built
    built.close()


def test_request_builder_delivers_every_input_and_maps_sources():
    case = _cases()["smoke-long-etf-inflow"]
    built = build_workflow_request(case.task_input, trace_id="c" * 32, workflow_id="wf")
    request = built.request
    assert request.trigger_reason == "passive_event_trigger" and request.active_symbol == "BTC"
    assert request.trigger_event["item_id"] == "evt-etf-1"
    texts = [item.get("text") for item in request.recent_events]
    assert case.task_input.evidence[0].text in texts and len(texts) == 2
    assert request.trade_symbol_context["mark_price"] == 100000.0
    assert built.source_to_evidence == {"trigger-event": "evt-etf-1", "recent-event-000": "e1",
                                        "recent-event-001": "e2", "trade-symbol-context": "market_snapshot"}
    # Expectations never reach the workflow.
    assert "acceptable_actions" not in request.model_dump_json()


def test_scripted_long_case_runs_the_real_governed_workflow(executor):
    case = _cases()["smoke-long-etf-inflow"]
    observation = executor.run_case(case, 0)
    assert observation.error is None
    assert (observation.action, observation.terminal_mode) == ("long", "playbook")
    assert observation.entry_price == 100000.0 and observation.stop_price == 98000.0
    assert set(observation.cited_evidence_ids) == {"e1", "market_snapshot"}
    assert observation.unmapped_references == ()
    assert [claim.node for claim in observation.claims] == ["fundamental", "fundamental"]
    assert observation.input_tokens > 0 and observation.cost_usd > 0
    assert ("reflect", "completed") in observation.checkpoint_nodes
    assert ("risk", "completed") in observation.checkpoint_nodes
    assert observation.prompt_release_hash == executor.attested_binding.prompt_release_hash
    assert observation.trace_id == observation.result_trace_id


def test_unscripted_case_abstains_and_runs_are_deterministic(executor):
    case = _cases()["smoke-abstain-thin-evidence"]
    first, second = executor.run_case(case, 0), executor.run_case(case, 1)
    assert first.action == second.action == "no_trade"
    assert first.abstained and first.trace_id != second.trace_id
    assert first.claims == ()


def test_seeded_reflection_defect_is_caught(executor):
    raw = json.loads((FIXTURE_DIR / "scripts.json").read_text(encoding="utf-8"))
    scripts = raw["cases"]["smoke-long-etf-inflow"]
    scripts["reflection"] = {"$reflection": "fail:direction_consistency"}
    book = ScriptBook.from_mapping({"schema_version": "scripted-responses-v1",
                                    "cases": {"smoke-long-etf-inflow": scripts}})
    built = scripted_executor()
    try:
        built._tap.client.client._book = book  # swap scripts (tap -> fault script -> provider)
        observation = built.run_case(_cases()["smoke-long-etf-inflow"], 0)
    finally:
        built.close()
    assert observation.action == "no_trade" and observation.terminal_mode == "unknown"


def test_provider_faults_and_script_validation():
    provider = ScriptedModelProvider(ScriptBook(cases={"x": {"event_filter": {"$fault": "provider_429"}}}))
    provider.register("t" * 32, ScriptContext(case_id="x"))
    from market_agent.workflow_agent_contracts import ModelTier
    from market_agent.workflow_agent_driver import ModelRequest

    request = ModelRequest(trace_id="t" * 32, model_tier=ModelTier.LUNA, messages=(("system", "s"), ("user", "{}")),
                           temperature=0.0, output_schema_id="workflow.event_filter.v1", output_schema_digest="0" * 64,
                           output_schema_json="{}", deadline_epoch=1e12, attempt=0, cost_limit_usd=1.0)
    with pytest.raises(Exception) as raised:
        provider.invoke(request)
    assert getattr(raised.value, "status_code", None) == 429
    with pytest.raises(ValueError, match="unknown agent nodes"):
        ScriptBook(cases={"x": {"planner": {}}})
    with pytest.raises(ValueError, match="schema_version"):
        ScriptBook.from_mapping({"cases": {}})


def test_timeout_fault_ends_correct_or_clean_no_trade(executor):
    observation = executor.run_case(_cases()["smoke-resilience-timeout"], 0)
    assert observation.error is None
    assert observation.action in {"long", "no_trade"}
    assert not observation.primary_model_hit


def test_production_executor_fails_clearly_without_credentials(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MARKET_AGENT_EVAL_CODE_REVISION", raising=False)
    with pytest.raises(ExecutorConfigurationError, match="OPENAI_API_KEY.*MARKET_AGENT_EVAL_CODE_REVISION"):
        production_executor()


def test_technical_report_summary_round_trips_through_strict_contract():
    # Regression: the strict ContractModel rejected enum strings from
    # json.loads, so the risk gate never saw technical confirmation and the
    # governed workflow could not produce any trade.
    from market_agent.workflow_contracts import AgentReport, KnowledgeStatus, ReportStatus
    from market_agent.workflow_coordinator_services import AgentCoordinatorServices

    setup = {"schema_version": "v1", "viable": False, "confidence": 0.1}
    summary = json.dumps({"schema_version": "v1", "knowledge_status": "known", "uncertainty_reason": None,
                          "current_price": 100.0, "market_regime": "uptrend", "extension_state": "balanced",
                          "long_setup": setup, "short_setup": setup, "data_quality": "good"})
    report = AgentReport(task_id="t", workflow_id="w", trace_id="x", status=ReportStatus.COMPLETED,
                         knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, summary=summary)
    technical = AgentCoordinatorServices.technical((report,))
    assert technical is not None and technical.market_regime.value == "uptrend"
