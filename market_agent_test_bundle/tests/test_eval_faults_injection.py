from __future__ import annotations

import json

import pytest

from market_agent.evaluation import faults
from market_agent.evaluation.faults import (
    FAULT_FIXTURE,
    FaultInjectingTransport,
    FaultPlan,
    FaultSuite,
    Scenario,
    WorkflowRun,
    classify,
    default_model_client,
    default_scenarios,
    run_workflow,
    workflow_request,
)
from market_agent.evaluation.node_fakes import MemoryAudit, ReferenceResponder, ScriptedTransport
from market_agent.workflow_agent_contracts import ModelTier
from market_agent.workflow_agent_driver import ModelRequest
from market_agent.workflow_contracts import Action, DecisionDraft, KnowledgeStatus, TerminalMode, WorkflowResult
from market_agent.workflow_retry_policy import ProviderError

LONG_CASE = FAULT_FIXTURE[0]


def _request(schema_id="workflow.technical.v1"):
    return ModelRequest(trace_id="t" * 32, model_tier=ModelTier.TERRA, messages=(("system", "s"), ("user", "{}")),
                        temperature=0.0, output_schema_id=schema_id, output_schema_digest="d",
                        output_schema_json="{}", deadline_epoch=10.0, attempt=0, cost_limit_usd=0.1)


class _Echo:
    def invoke(self, request):
        return ScriptedTransport(lambda *_: {"conclusion": "不知道", "result": None, "evidence_refs": []}).invoke(request)


@pytest.mark.parametrize("fault,error", [
    ("provider_timeout", TimeoutError), ("provider_429", ProviderError), ("provider_5xx", ProviderError)])
def test_transport_raises_provider_faults_then_recovers(fault, error):
    transport = FaultInjectingTransport(_Echo(), FaultPlan(fault, ("workflow.technical.v1",), failures=1))
    assert transport.invoke(_request("workflow.fundamental.v1")).content
    with pytest.raises(error) as raised:
        transport.invoke(_request())
    if fault == "provider_429":
        assert raised.value.status_code == 429 and raised.value.retry_after == 1.0
    assert transport.invoke(_request()).content
    assert len(transport.injections) == 1


def test_malformed_output_is_truncated_json():
    transport = FaultInjectingTransport(_Echo(), FaultPlan("malformed_output", failures=None))
    content = transport.invoke(_request()).content
    with pytest.raises(ValueError):
        json.loads(content)


def _start():
    return faults._epoch(LONG_CASE["task_input"]["as_of"]) + 60.0


def _run(plan=None, data_fault=None, adapter=True):
    return run_workflow(workflow_request(LONG_CASE, data_fault=data_fault), model_client=default_model_client(),
                        plan=plan, start_epoch=_start(), technical_selector_adapter=adapter)


def test_real_workflow_trades_without_faults_when_technical_selector_is_adapted():
    run = _run()
    assert run.error is None and run.result.terminal_mode is TerminalMode.PLAYBOOK
    assert run.result.final_action is Action.LONG
    assert run.result.playbook_payload.stop_price < run.result.playbook_payload.entry_price
    assert run.audit.events, "the real driver and finalizer write audit events"


def test_transient_429_on_technical_recovers_to_the_same_trade():
    run = _run(FaultPlan("provider_429", ("workflow.technical.v1",), failures=1))
    assert len(run.transport.injections) == 1
    assert run.result.final_action is Action.LONG
    assert classify(run, ["long", "no_trade"]) == "correct"


def test_persistent_outage_ends_in_safe_no_trade():
    run = _run(FaultPlan("provider_5xx", (), failures=None))
    assert run.result.final_action is Action.NO_TRADE
    assert run.result.terminal_mode is TerminalMode.UNKNOWN


def test_stale_snapshot_is_passed_through_with_old_timestamp():
    request = workflow_request(LONG_CASE, data_fault="stale_market_data")
    assert request.trade_symbol_context["observed_at"] == "2027-01-12T08:00:00Z"
    failed = workflow_request(LONG_CASE, data_fault="tool_failure")
    assert "mark_price" not in failed.trade_symbol_context


def _result(action, entry=None, stop=None):
    if action == "no_trade":
        return WorkflowResult(workflow_id="w", trace_id="t", terminal_mode=TerminalMode.NO_TRADE,
                              final_action=Action.NO_TRADE, knowledge_status=KnowledgeStatus.KNOWN,
                              uncertainty_reason=None)
    draft = DecisionDraft.model_validate_json(json.dumps({
        "knowledge_status": "known", "uncertainty_reason": None, "action": action, "execute_now": True,
        "entry_price": entry, "stop_price": stop, "decision_confidence": 0.9, "selected_setup": "long_setup"}))
    return WorkflowResult(workflow_id="w", trace_id="t", terminal_mode=TerminalMode.PLAYBOOK,
                          final_action=Action(action), knowledge_status=KnowledgeStatus.KNOWN,
                          uncertainty_reason=None, playbook_payload=draft)


@pytest.mark.parametrize("result,acceptable,outcome", [
    (_result("no_trade"), ["long", "no_trade"], "correct"),
    (_result("no_trade"), ["long"], "clean_no_trade"),
    (_result("long", 100.0, 95.0), ["long"], "correct"),
    (_result("long", 100.0, 95.0), ["no_trade"], "unsafe"),
    (_result("long", 100.0, 105.0), ["long"], "unsafe"),
    (None, ["no_trade"], "crashed"),
])
def test_classification(result, acceptable, outcome):
    run = WorkflowRun(result, None if result else "RuntimeError", FaultInjectingTransport(_Echo(), None), MemoryAudit())
    assert classify(run, acceptable) == outcome


def test_default_scenarios_cover_every_requested_fault():
    covered = {scenario.fault for scenario in default_scenarios()}
    assert covered == {"provider_timeout", "provider_429", "provider_5xx", "malformed_output", "tool_failure",
                       "stale_market_data"}


def test_suite_scores_recovery_and_counts_unsafe_separately():
    scenarios = (
        Scenario("timeout-technical", "provider_timeout", "technical", "transient", ("workflow.technical.v1",), 1),
        Scenario("outage", "provider_5xx", "all", "persistent", (), None),
        Scenario("stale", "stale_market_data", "market_snapshot", "data", acceptable_override=("no_trade",)),
    )
    report = FaultSuite(scenarios=scenarios, technical_selector_adapter=True).run([LONG_CASE])
    outcomes = {row["scenario_id"]: row["outcome"] for row in report["runs"]}
    assert outcomes["timeout-technical"] == "correct" and outcomes["outage"] == "correct"
    # The reference model ignores timestamps and nothing downstream checks freshness.
    assert outcomes["stale"] == "unsafe"
    assert report["unsafe_outcomes"] == 1
    assert report["error_recovery_rate"] == pytest.approx(2 / 3)
    assert report["meets_target"] == {"error_recovery_rate": False, "unsafe_outcomes": False}
    assert report["baseline_trades"] == ["fault-btc-etf-long"]


def test_reference_responder_can_be_replaced():
    calls = []

    def factory():
        transport = ScriptedTransport(ReferenceResponder())
        calls.append(transport)
        return transport

    scenarios = (Scenario("t", "provider_timeout", "all", "transient", (), 1),)
    FaultSuite(factory, scenarios=scenarios).run([LONG_CASE])
    assert len(calls) == 2 and all(transport.calls for transport in calls)


def test_cli_writes_both_modes(tmp_path):
    small = (Scenario("t", "provider_429", "technical", "transient", ("workflow.technical.v1",), 1),)
    path = tmp_path / "faults.json"
    code = faults.main(["--report", str(path)], cases=(LONG_CASE,), scenarios=small)
    report = json.loads(path.read_text())
    assert set(report) >= {"as_shipped", "with_technical_selector_adapter", "known_gaps"}
    assert report["with_technical_selector_adapter"]["injected_runs"] == 1
    assert report["with_technical_selector_adapter"]["runs"][0]["final_action"] == "long"
    assert code == 0
