"""AGT-06: deterministic conflict handling, near ties and reachable reconciliation."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from market_agent.evaluation import faults
from market_agent.evaluation.node_fakes import ReferenceResponder
from market_agent.workflow_conflicts import (
    FUNDAMENTAL_CONFLICT,
    NEAR_TIE,
    SPECIALIST_CONFLICT,
    SpecialistViews,
    annotate_decision,
    decision_conflicts,
    mark_specialist_conflict,
    near_tie,
    specialist_views,
)
from market_agent.workflow_context_summary import select_context, summarize_context
from market_agent.workflow_contracts import (
    Action,
    AgentReport,
    DecisionDraft,
    FundamentalAnalysis,
    KnowledgeStatus,
    ReportStatus,
    TaskType,
    TechnicalAnalysis,
    WorkflowBudgetState,
    WorkflowMode,
    WorkflowRequest,
)
from market_agent.workflow_coordinator_agent import CoordinatorDirective, reconcile_reports
from market_agent.workflow_production_application import _conflict_group_records
from market_agent.workflow_risk_gate import MarketDataFreshness, RiskPolicy, evaluate_risk

from test_agt_02_market_snapshot import _run_production

TRACE = "b" * 32


def _fundamental(action="short", confidence=0.8) -> FundamentalAnalysis:
    return FundamentalAnalysis.model_validate_json(json.dumps({
        "knowledge_status": "known", "uncertainty_reason": None, "action": action,
        "direction_confidence": confidence, "primary_driver": "exchange hack", "event_alignment": "reinforces"}))


def _setup(viable, confidence, entry=100.0, stop=97.0):
    if not viable:
        return {"viable": False, "confidence": confidence}
    return {"viable": True, "confidence": confidence, "entry_price": entry, "stop_price": stop,
            "observation_low": 99.0, "observation_high": 101.0, "candidate_condition": "hold the range"}


def _technical(long=(True, 0.7), short=(False, 0.2)) -> TechnicalAnalysis:
    return TechnicalAnalysis.model_validate_json(json.dumps({
        "knowledge_status": "known", "uncertainty_reason": None, "current_price": 100.0,
        "market_regime": "uptrend", "extension_state": "balanced", "data_quality": "good",
        "long_setup": _setup(*long), "short_setup": _setup(*short, stop=103.0)}))


def _long(confidence=0.8, codes=()) -> DecisionDraft:
    return DecisionDraft.model_validate_json(json.dumps({
        "knowledge_status": "known", "uncertainty_reason": None, "action": "long", "execute_now": True,
        "entry_price": 100.0, "stop_price": 97.0, "decision_confidence": confidence,
        "selected_setup": "long_setup", "conflict_codes": list(codes)}))


def _report(task_id, value) -> AgentReport:
    return AgentReport(task_id=task_id, workflow_id="wf", trace_id=TRACE, status=ReportStatus.COMPLETED,
                       knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None,
                       summary=value.model_dump_json(), evidence_refs=("ev-1",))


def test_confident_long_against_a_confident_bearish_view_is_a_conflict():
    assert decision_conflicts(_long(0.8), _fundamental("short", 0.8)) == (FUNDAMENTAL_CONFLICT,)
    assert decision_conflicts(_long(0.8), _fundamental("short", 0.5)) == ()
    assert decision_conflicts(_long(0.5), _fundamental("short", 0.9)) == ()
    assert decision_conflicts(_long(0.9), _fundamental("long", 0.9)) == ()


def test_near_tie_needs_support_on_both_sides():
    tie = SpecialistViews(technical=_technical(long=(True, 0.65), short=(True, 0.65)))
    assert near_tie(tie)
    assert not near_tie(SpecialistViews(fundamental=_fundamental("long", 0.7), technical=tie.technical))
    assert not near_tie(SpecialistViews(technical=_technical()))


def test_annotation_adds_codes_but_never_changes_direction():
    reports = (_report("f", _fundamental("short", 0.8)), _report("t", _technical()))
    task_types = {"f": TaskType.FUNDAMENTAL, "t": TaskType.TECHNICAL}
    annotated = annotate_decision(_long(0.8), reports, task_types=task_types)
    # The bearish view also leaves the two directions within the near-tie gap.
    assert annotated.action is Action.LONG and annotated.conflict_codes == (FUNDAMENTAL_CONFLICT, NEAR_TIE)
    clean = annotate_decision(_long(0.8), (_report("t", _technical()),), task_types=task_types)
    assert clean.conflict_codes == ()


def test_risk_gate_turns_conflicts_into_escalated_rejections_after_hard_constraints():
    conflicted = _long(0.9, codes=(NEAR_TIE,))
    risk = evaluate_risk(conflicted, technical=_technical(), policy=RiskPolicy())
    assert not risk.accepted and risk.requires_escalation and NEAR_TIE in risk.reason_codes
    stale = RiskPolicy(market_data=MarketDataFreshness(age_seconds=10_000.0))
    hard = evaluate_risk(conflicted, technical=_technical(), policy=stale)
    assert hard.reason_codes == ("market_data_stale",) and not hard.requires_escalation
    snapshot = evaluate_risk(_long(0.9), technical=_technical(), policy=RiskPolicy(market_snapshot_status="conflict"))
    assert snapshot.reason_codes == ("market_data_conflict",) and not snapshot.accepted
    ineligible = evaluate_risk(conflicted, technical=_technical(), policy=RiskPolicy(trigger_refusal="trigger_context_only"))
    assert not ineligible.requires_escalation
    assert evaluate_risk(_long(0.9), technical=_technical(), policy=RiskPolicy()).accepted


def test_specialist_pair_disagreement_becomes_a_typed_conflict_and_schedules_reconciliation():
    from market_agent.workflow_coordinator_agent import plan_request


    request = WorkflowRequest(workflow_id="wf", trace_id=TRACE, user_query="decide", trigger_reason="manual_once")
    budget = WorkflowBudgetState(mode=WorkflowMode.ACTIVE, elapsed_seconds=0.0, remaining_cost=0.6,
                                 reserved_cost=0.1, settled_cost=0.0, remaining_attempts=8)
    plan = plan_request(request, budget)
    by_type = {task.task_type: task.task_id for task in plan.tasks}
    reports = (
        AgentReport(task_id=by_type[TaskType.MARKET_CONTEXT], workflow_id="wf", trace_id=TRACE,
                    status=ReportStatus.COMPLETED, knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None,
                    summary="{}", evidence_refs=("ev-1",)),
        _report(by_type[TaskType.FUNDAMENTAL], _fundamental("short", 0.8)),
        _report(by_type[TaskType.TECHNICAL], _technical()),
    )
    task_types = {task.task_id: task.task_type for task in plan.tasks}
    before = reconcile_reports(plan, reports, budget)
    assert before.action == "continue"  # the disagreement used to be invisible
    marked = mark_specialist_conflict(reports, task_types)
    fundamental = next(r for r in marked if r.task_id == by_type[TaskType.FUNDAMENTAL])
    assert fundamental.status is ReportStatus.CONFLICT and fundamental.error_category == SPECIALIST_CONFLICT
    after = reconcile_reports(plan, marked, budget)
    assert after.action == "schedule_reconciliation" and after.task_ids == (by_type[TaskType.FUNDAMENTAL],)
    assert specialist_views(marked, task_types).fundamental is None

    records = _conflict_group_records(marked, after, datetime(2027, 1, 15, tzinfo=timezone.utc))
    assert len(records) == 2 and len({record.conflict_group_id for record in records}) == 1
    summary = summarize_context(select_context(tuple(records), max_records=30, max_bytes=12000),
                                workflow_id="wf", trace_id=TRACE, task_id="r", user_objective="reconcile").summary
    assert summary.conflicts and "specialist direction conflict" in summary.conflicts[0]
    unrelated = _conflict_group_records(marked, CoordinatorDirective(action="reschedule", task_ids=("x",)),
                                        datetime(2027, 1, 15, tzinfo=timezone.utc))
    assert unrelated == []


def test_governed_run_reconciles_a_specialist_conflict_and_never_trades_it():
    reference = ReferenceResponder()

    def bearish_fundamental(request, payload):
        value = reference(request, payload)
        if request.output_schema_id == "workflow.fundamental.v1" and value.get("result"):
            value = json.loads(json.dumps(value))
            value["result"].update(action="short", direction_confidence=0.8)
        return value

    # BTC, 1h/4h trend up: only long is viable. Active mode has the budget
    # for a reconciliation task (passive mode ends in safe no-trade at once).
    passive = faults.workflow_request(faults.FAULT_FIXTURE[0])
    request = WorkflowRequest.model_validate_json(
        passive.model_copy(update={"trigger_reason": "manual_once"}).model_dump_json())
    result, transport = _run_production(request, responder=bearish_fundamental)
    assert result.final_action is Action.NO_TRADE
    passive_result, _ = _run_production(passive, responder=bearish_fundamental)
    assert passive_result.final_action is Action.NO_TRADE
    reconciliation = [call for call in transport.calls if call.schema_id == "workflow.reconciliation.v1"]
    assert reconciliation, "reconciliation must be reachable in production"
    assert reconciliation[0].payload["context_summary"]["conflicts"]
