from __future__ import annotations

from market_agent.workflow_contracts import (
    Action,
    DecisionDraft,
    KnowledgeStatus,
    RiskAssessment,
    TerminalMode,
    WorkflowResult,
)


def unknown_playbook(
    *, workflow_id: str, trace_id: str, reason: str, route_history: tuple[str, ...] = (),
) -> WorkflowResult:
    return WorkflowResult(
        workflow_id=workflow_id,
        trace_id=trace_id,
        knowledge_status=KnowledgeStatus.INSUFFICIENT,
        uncertainty_reason=reason,
        terminal_mode=TerminalMode.UNKNOWN,
        final_action=Action.NO_TRADE,
        route_history=route_history,
    )


def assemble_playbook(
    *,
    workflow_id: str,
    trace_id: str,
    decision: DecisionDraft | None,
    risk: RiskAssessment | None,
    evidence_references: tuple[str, ...] = (),
    route_history: tuple[str, ...] = (),
    approval_reasons: tuple[str, ...] = (),
    approval_request_id: str | None = None,
) -> WorkflowResult:
    """Assemble the terminal result; never a playbook for an escalated intent.

    ``risk.requires_escalation`` (or any exceptional-action reason) turns an
    accepted intent into the terminal-safe ``needs_approval`` outcome when a
    durable approval request was recorded, and into ``unknown``/no-trade
    when none could be recorded. Either way nothing executes unreviewed.
    """
    if decision is None:
        return unknown_playbook(
            workflow_id=workflow_id,
            trace_id=trace_id,
            reason="decision draft is unavailable",
            route_history=route_history + ("safe_unknown",),
        )
    if decision.knowledge_status is KnowledgeStatus.INSUFFICIENT:
        return unknown_playbook(
            workflow_id=workflow_id,
            trace_id=trace_id,
            reason=decision.uncertainty_reason or "decision evidence is insufficient",
            route_history=route_history + ("safe_unknown",),
        )
    if decision.action is Action.NO_TRADE:
        return WorkflowResult(
            workflow_id=workflow_id,
            trace_id=trace_id,
            knowledge_status=KnowledgeStatus.KNOWN,
            uncertainty_reason=None,
            terminal_mode=TerminalMode.NO_TRADE,
            final_action=Action.NO_TRADE,
            evidence_references=evidence_references,
            route_history=route_history + ("no_trade",),
        )
    if risk is None or not risk.accepted or risk.knowledge_status is KnowledgeStatus.INSUFFICIENT:
        return unknown_playbook(
            workflow_id=workflow_id,
            trace_id=trace_id,
            reason="risk gate did not accept the decision",
            route_history=route_history + ("risk_rejected",),
        )
    if risk.requires_escalation or approval_reasons:
        if approval_request_id is None:
            return unknown_playbook(
                workflow_id=workflow_id,
                trace_id=trace_id,
                reason="approval is required but no approval request could be recorded",
                route_history=route_history + ("needs_approval", "approval_unavailable"),
            )
        return WorkflowResult(
            workflow_id=workflow_id,
            trace_id=trace_id,
            knowledge_status=KnowledgeStatus.KNOWN,
            uncertainty_reason=None,
            terminal_mode=TerminalMode.NEEDS_APPROVAL,
            final_action=Action.NO_TRADE,
            evidence_references=evidence_references,
            route_history=(
                route_history + ("needs_approval",)
                + tuple(f"approval_reason:{code}"[:256] for code in approval_reasons[:5])
                + (f"approval_request:{approval_request_id}"[:256],)
            )[-50:],
        )
    return WorkflowResult(
        workflow_id=workflow_id,
        trace_id=trace_id,
        knowledge_status=KnowledgeStatus.KNOWN,
        uncertainty_reason=None,
        terminal_mode=TerminalMode.PLAYBOOK,
        final_action=decision.action,
        evidence_references=evidence_references,
        route_history=route_history + ("playbook_assembled",),
        playbook_payload=decision,
    )
