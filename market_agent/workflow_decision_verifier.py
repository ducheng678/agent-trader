"""Objective, bounded verification and correction for core decision outputs."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

from market_agent.workflow_contracts import (
    Action,
    AgentReport,
    ContextSummary,
    CoordinatorPlan,
    DecisionDraft,
    WorkflowRequest,
)
from market_agent.workflow_reflection_agent import (
    CorrectionContext,
    CorrectionPatch,
    ObjectiveReview,
    ReflectionRequest,
    ReflectionResult,
    correct_output,
    reflect_output,
)


DecisionContextFactory = Callable[
    [WorkflowRequest, CoordinatorPlan, tuple[AgentReport, ...], DecisionDraft],
    ContextSummary,
]
ReflectionReviewer = Callable[[ReflectionRequest], ObjectiveReview]
PatchGenerator = Callable[[CorrectionContext], CorrectionPatch]
RewriteGenerator = Callable[[CorrectionContext], DecisionDraft]


@dataclass(frozen=True, slots=True)
class ObjectiveDecisionVerifier:
    """Use Luna reflection only on the decision, then bound correction to two attempts.

    AGT-05: the correction loop (``correct_output``) runs at most
    ``max_correction_rounds`` rounds (patch, then rewrite) and stops as soon as
    a round does not lower the objective issue count.
    """

    context_factory: DecisionContextFactory
    reviewer: ReflectionReviewer
    generate_patch: PatchGenerator
    generate_rewrite: RewriteGenerator
    cancellation_check: Callable[[], bool] = lambda: False
    max_correction_rounds: int = 2
    allowed_patch_paths: tuple[str, ...] = (
        "/action",
        "/execute_now",
        "/entry_price",
        "/stop_price",
        "/observation_scenario",
        "/decision_confidence",
        "/selected_setup",
        "/conflict_codes",
        "/knowledge_status",
        "/uncertainty_reason",
    )

    def __call__(
        self,
        request: WorkflowRequest,
        plan: CoordinatorPlan,
        reports: tuple[AgentReport, ...],
        decision: DecisionDraft,
    ) -> DecisionDraft | None:
        if self.cancellation_check():
            return None
        request = WorkflowRequest.model_validate(request)
        plan = CoordinatorPlan.model_validate(plan)
        reports = tuple(AgentReport.model_validate(report) for report in reports)
        decision = DecisionDraft.model_validate(decision)
        context = ContextSummary.model_validate(
            self.context_factory(request, plan, reports, decision)
        )
        if (context.workflow_id, context.trace_id) != (plan.workflow_id, plan.trace_id):
            raise ValueError("decision verification context crossed workflow identity")

        def reflect(candidate: DecisionDraft) -> ReflectionResult:
            if self.cancellation_check():
                raise RuntimeError("decision verification cancelled")
            return reflect_output(
                candidate,
                target_kind="decision_planner",
                context=context,
                output_model=DecisionDraft,
                reviewer=self.reviewer,
            )

        initial = reflect(decision)
        if initial.disposition == "accept":
            return decision
        if initial.disposition != "retry_original":
            return None
        outcome = correct_output(
            decision,
            initial,
            task_summary=request.user_query,
            generate_patch=self.generate_patch,
            generate_rewrite=self.generate_rewrite,
            reflect=reflect,
            allowed_paths=self.allowed_patch_paths,
            output_model=DecisionDraft,
            cancellation_check=self.cancellation_check,
        )
        if outcome.disposition != "accept" or outcome.output_json is None:
            return None
        if len(getattr(outcome, "attempted_modes", ())) > self.max_correction_rounds:
            return None
        corrected = DecisionDraft.model_validate_json(outcome.output_json)
        # AGT-05: a correction may fix levels (copied from the technical setup)
        # but may only downgrade the direction, never invent or flip a trade.
        if corrected.action not in (decision.action, Action.NO_TRADE):
            return None
        return corrected
