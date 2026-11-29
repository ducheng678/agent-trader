"""Deterministic conflict handling for the governed decision (AGT-06).

Three checks, all in code and all fail-closed:

* **decision against the fundamental view**: a long against a bearish
  fundamental view (or a short against a bullish one) with both the decision
  and the fundamental view at high confidence is a conflict;
* **specialist pair disagreement**: a confident fundamental direction while
  the technical specialist only supports the opposite setup. The fundamental
  report is turned into a typed ``CONFLICT`` report so the coordinator's
  reconciliation path runs (production never produced one before);
* **near tie**: when the combined direction scores of the two specialists are
  within ``NEAR_TIE_GAP`` the decision has no clear direction.

None of them picks a side. They add conflict codes to the decision, and the
risk gate (after the hard constraints) rejects any decision that carries one,
with ``requires_escalation=True``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from market_agent.workflow_contracts import (
    Action,
    AgentReport,
    DecisionDraft,
    FundamentalAnalysis,
    KnowledgeStatus,
    ReportStatus,
    TaskType,
    TechnicalAnalysis,
)

FUNDAMENTAL_CONFLICT = "fundamental_direction_conflict"
SPECIALIST_CONFLICT = "specialist_direction_conflict"
NEAR_TIE = "near_tie"
CONFLICT_CODES = frozenset({FUNDAMENTAL_CONFLICT, SPECIALIST_CONFLICT, NEAR_TIE})
HIGH_CONFIDENCE = 0.65
NEAR_TIE_GAP = 0.10
_TECHNICAL_KEYS = frozenset({"market_regime", "extension_state", "long_setup", "short_setup", "data_quality"})
_FUNDAMENTAL_KEYS = frozenset({"action", "direction_confidence", "primary_driver", "event_alignment"})


def _opposite(action: Action) -> Action | None:
    return {Action.LONG: Action.SHORT, Action.SHORT: Action.LONG}.get(action)


@dataclass(frozen=True, slots=True)
class SpecialistViews:
    fundamental: FundamentalAnalysis | None = None
    fundamental_task_id: str | None = None
    technical: TechnicalAnalysis | None = None
    technical_task_id: str | None = None


def specialist_views(reports: Sequence[AgentReport],
                     task_types: Mapping[str, TaskType] | None = None) -> SpecialistViews:
    """Parse the completed fundamental and technical reports (first of each)."""

    fundamental = technical = None
    fundamental_id = technical_id = None
    for report in reports:
        if report.status is not ReportStatus.COMPLETED:
            continue
        kind = (task_types or {}).get(report.task_id)
        try:
            value = json.loads(report.summary)
        except ValueError:
            continue
        if not isinstance(value, dict):
            continue
        try:
            if fundamental is None and (kind is TaskType.FUNDAMENTAL or (kind is None and _FUNDAMENTAL_KEYS <= set(value))):
                fundamental = FundamentalAnalysis.model_validate_json(report.summary)
                fundamental_id = report.task_id
            elif technical is None and (kind is TaskType.TECHNICAL or (kind is None and _TECHNICAL_KEYS <= set(value))):
                technical = TechnicalAnalysis.model_validate_json(report.summary)
                technical_id = report.task_id
        except ValueError:
            continue
    return SpecialistViews(fundamental, fundamental_id, technical, technical_id)


def _fundamental_direction(view: FundamentalAnalysis | None) -> tuple[Action, float] | None:
    if view is None or view.knowledge_status is not KnowledgeStatus.KNOWN or view.action is Action.NO_TRADE:
        return None
    return view.action, view.direction_confidence


def decision_conflicts(decision: DecisionDraft, fundamental: FundamentalAnalysis | None, *,
                       threshold: float = HIGH_CONFIDENCE) -> tuple[str, ...]:
    """``fundamental_direction_conflict`` when a confident trade opposes a confident fundamental view."""

    direction = _fundamental_direction(fundamental)
    if direction is None or decision.action is Action.NO_TRADE:
        return ()
    action, confidence = direction
    if (action is _opposite(decision.action) and confidence >= threshold
            and decision.decision_confidence >= threshold):
        return (FUNDAMENTAL_CONFLICT,)
    return ()


def direction_scores(views: SpecialistViews) -> dict[Action, float]:
    """Equal-weight support for each direction from the two specialists, in [0, 1]."""

    scores = {Action.LONG: 0.0, Action.SHORT: 0.0}
    technical = views.technical
    if technical is not None and technical.knowledge_status is KnowledgeStatus.KNOWN:
        for action, setup in ((Action.LONG, technical.long_setup), (Action.SHORT, technical.short_setup)):
            if setup.viable:
                scores[action] += 0.5 * setup.confidence
    direction = _fundamental_direction(views.fundamental)
    if direction is not None:
        scores[direction[0]] += 0.5 * direction[1]
    return scores


def near_tie(views: SpecialistViews, *, gap: float = NEAR_TIE_GAP) -> bool:
    """Both directions have support and their scores differ by less than ``gap``."""

    scores = direction_scores(views)
    long_score, short_score = scores[Action.LONG], scores[Action.SHORT]
    return long_score > 0.0 and short_score > 0.0 and abs(long_score - short_score) < gap


def specialist_conflict(views: SpecialistViews, *, threshold: float = HIGH_CONFIDENCE) -> tuple[str, str] | None:
    """The two disputed claims when the specialist pair disagrees on direction."""

    direction = _fundamental_direction(views.fundamental)
    technical = views.technical
    if direction is None or technical is None or technical.knowledge_status is not KnowledgeStatus.KNOWN:
        return None
    action, confidence = direction
    opposite = _opposite(action)
    if opposite is None or confidence < threshold:
        return None
    same = technical.long_setup if action is Action.LONG else technical.short_setup
    other = technical.short_setup if action is Action.LONG else technical.long_setup
    if other.viable and other.confidence >= threshold and (not same.viable or same.confidence < threshold):
        return (f"fundamental view: {action.value} at confidence {confidence:.2f}",
                f"technical view: only the {opposite.value} setup is viable, at confidence {other.confidence:.2f}")
    return None


def mark_specialist_conflict(reports: tuple[AgentReport, ...], task_types: Mapping[str, TaskType],
                             *, threshold: float = HIGH_CONFIDENCE) -> tuple[AgentReport, ...]:
    """Turn the fundamental report into a typed conflict when the pair disagrees.

    Only one report of the pair is marked, so the coordinator schedules one
    reconciliation (Sol) task that reads both claims; the technical report is
    kept. Nothing is chosen here.
    """

    views = specialist_views(reports, task_types)
    claims = specialist_conflict(views, threshold=threshold)
    if claims is None or views.fundamental_task_id is None:
        return reports
    marked = []
    for report in reports:
        if report.task_id != views.fundamental_task_id:
            marked.append(report)
            continue
        marked.append(AgentReport(
            task_id=report.task_id, workflow_id=report.workflow_id, trace_id=report.trace_id,
            status=ReportStatus.CONFLICT, knowledge_status=KnowledgeStatus.INSUFFICIENT,
            uncertainty_reason="Fundamental and technical specialists disagree on direction.",
            summary="不知道", evidence_refs=report.evidence_refs, disputed_claims=claims,
            error_category=SPECIALIST_CONFLICT, consumed_cost=report.consumed_cost,
            safe_fallback=Action.NO_TRADE,
        ))
    return tuple(marked)


def annotate_decision(decision: DecisionDraft, reports: Sequence[AgentReport], *,
                      task_types: Mapping[str, TaskType] | None = None,
                      threshold: float = HIGH_CONFIDENCE, gap: float = NEAR_TIE_GAP) -> DecisionDraft:
    """Add conflict and near-tie codes to a trade decision; never change its direction."""

    decision = DecisionDraft.model_validate(decision)
    if decision.action is Action.NO_TRADE:
        return decision
    views = specialist_views(reports, task_types)
    codes = list(decision_conflicts(decision, views.fundamental, threshold=threshold))
    if near_tie(views, gap=gap):
        codes.append(NEAR_TIE)
    if not codes:
        return decision
    merged = tuple(dict.fromkeys((*codes, *decision.conflict_codes)))[:5]
    return DecisionDraft.model_validate({**decision.model_dump(mode="python"), "conflict_codes": merged})
