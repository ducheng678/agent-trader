"""Regression: the decision verifier must accept a valid corrected decision.

The correction path used to validate ``json.loads(outcome.output_json)``,
which the strict contract rejects (plain-string enums), so a successfully
corrected decision was always dropped. It now uses ``model_validate_json``
(``market_agent/workflow_decision_verifier.py``), mirroring the technical
selector fix in ``test_workflow_technical_selector.py``.
"""

from __future__ import annotations

from types import SimpleNamespace

import market_agent.workflow_decision_verifier as verifier_module
from market_agent.workflow_contracts import (
    Action,
    AgentReport,
    AgentTask,
    ContextSummary,
    CoordinatorPlan,
    DecisionDraft,
    KnowledgeStatus,
    ModelTier,
    ReportStatus,
    SummaryCompleteness,
    TaskDifficulty,
    TaskType,
    WorkflowMode,
    WorkflowRequest,
)
from market_agent.workflow_decision_verifier import ObjectiveDecisionVerifier


def _inputs():
    request = WorkflowRequest(workflow_id="workflow-1", trace_id="1" * 32, user_query="Assess BTC",
                              trigger_reason="manual_once")
    task = AgentTask(
        task_id="technical-1", workflow_id=request.workflow_id, trace_id=request.trace_id,
        task_type=TaskType.TECHNICAL, objective="Analyze technical evidence.", context_summary_id="summary-1",
        allowed_data=("context_summary",), allowed_tools=(), expected_output="technical-v1",
        acceptance_criteria=("Return a bounded report.",), difficulty=TaskDifficulty.NORMAL,
        model_tier=ModelTier.TERRA, prompt_version="technical-v1", attempt_timeout_seconds=30,
        maximum_retries=1, reserved_cost=0.05, remaining_workflow_cost=0.10,
        analysis_steps=("Inspect evidence.", "Assess setup.", "Return conclusion."),
        escalation_rule="return_to_coordinator", conflict_return_rule="return_typed_conflict",
    )
    plan = CoordinatorPlan(workflow_id=request.workflow_id, trace_id=request.trace_id, revision=1,
                           mode=WorkflowMode.ACTIVE, tasks=(task,))
    report = AgentReport(task_id=task.task_id, workflow_id=request.workflow_id, trace_id=request.trace_id,
                         status=ReportStatus.COMPLETED, knowledge_status=KnowledgeStatus.KNOWN,
                         uncertainty_reason=None, summary="Supported bounded evidence.")
    context = ContextSummary(
        summary_id="summary-1", task_id="decision-1", workflow_id=request.workflow_id, trace_id=request.trace_id,
        user_objective="make a bounded decision", immutable_constraints=("No execution authority.",),
        source_references=("source-1",), token_estimate=10, completeness=SummaryCompleteness.COMPLETE,
        summary_version="test-v1", summarizer_model=ModelTier.LUNA, source_record_hash="c" * 64,
    )
    return request, plan, (report,), context


def test_corrected_decision_round_trips_through_the_strict_contract(monkeypatch):
    request, plan, reports, context = _inputs()
    original = DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
                             execute_now=True, entry_price=100.0, stop_price=101.0, decision_confidence=0.7,
                             selected_setup="long")
    corrected = original.model_copy(update={"stop_price": 98.0})
    monkeypatch.setattr(verifier_module, "reflect_output",
                        lambda *_args, **_kwargs: SimpleNamespace(disposition="retry_original"))
    monkeypatch.setattr(verifier_module, "correct_output", lambda *_args, **_kwargs: SimpleNamespace(
        disposition="accept", output_json=corrected.model_dump_json()))
    verifier = ObjectiveDecisionVerifier(context_factory=lambda *_args: context, reviewer=lambda _request: None,
                                         generate_patch=lambda _context: None,
                                         generate_rewrite=lambda _context: corrected)
    result = verifier(request, plan, reports, original)
    # model_validate(json.loads(...)) rejected the plain-string enum and returned nothing.
    assert result == corrected
    assert result is not None and result.action is Action.LONG and result.stop_price == 98.0


def test_rejected_correction_still_returns_none(monkeypatch):
    request, plan, reports, context = _inputs()
    original = DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.NO_TRADE,
                             execute_now=False, decision_confidence=0.1)
    monkeypatch.setattr(verifier_module, "reflect_output",
                        lambda *_args, **_kwargs: SimpleNamespace(disposition="retry_original"))
    monkeypatch.setattr(verifier_module, "correct_output",
                        lambda *_args, **_kwargs: SimpleNamespace(disposition="reject", output_json=None))
    verifier = ObjectiveDecisionVerifier(context_factory=lambda *_args: context, reviewer=lambda _request: None,
                                         generate_patch=lambda _context: None, generate_rewrite=lambda _context: None)
    assert verifier(request, plan, reports, original) is None
