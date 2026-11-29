from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

from market_agent.data.grounding import ENTRY_ATR_MULTIPLE, ENTRY_MIN_FRACTION, level_violation
from market_agent.workflow_contracts import (
    Action,
    DecisionDraft,
    KnowledgeStatus,
    RiskAssessment,
    TechnicalAnalysis,
)


DEFAULT_MAX_MARKET_DATA_AGE_SECONDS = 900.0
# A snapshot stamped later than the request by more than this is treated as an
# invalid timestamp (clock skew or a fabricated value), not as fresh data.
MAX_MARKET_DATA_FUTURE_SKEW_SECONDS = 60.0
MARKET_DATA_TIMESTAMP_KEYS = ("observed_at", "timestamp", "as_of", "created_at", "time")


@dataclass(frozen=True, slots=True)
class MarketDataFreshness:
    """How old the price context behind entry and stop was when the request ran.

    Measured once per request against the request's own clock (never wall
    time inside the gate). ``age_seconds`` is ``None`` when the context or its
    timestamp is missing or unparseable; ``unavailable`` marks a context that
    reports a market-data tool failure instead of prices.
    """

    age_seconds: float | None
    max_age_seconds: float = DEFAULT_MAX_MARKET_DATA_AGE_SECONDS
    unavailable: bool = False

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_age_seconds) or self.max_age_seconds <= 0.0:
            raise ValueError("max_age_seconds must be a positive finite number")

    def violation(self) -> str | None:
        """Reason code when the context cannot back a trade, else ``None``. Fails closed."""

        if self.unavailable:
            return "market_data_unavailable"
        if self.age_seconds is None or not math.isfinite(self.age_seconds):
            return "market_data_timestamp_missing"
        if self.age_seconds < -MAX_MARKET_DATA_FUTURE_SKEW_SECONDS:
            return "market_data_timestamp_invalid"
        if self.age_seconds > self.max_age_seconds:
            return "market_data_stale"
        return None


def _parse_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None  # a naive timestamp has no defined age
    return parsed.astimezone(timezone.utc)


def measure_market_data_freshness(
    context: Mapping[str, object] | None,
    *,
    request_epoch: float,
    max_age_seconds: float = DEFAULT_MAX_MARKET_DATA_AGE_SECONDS,
) -> MarketDataFreshness:
    """Age of ``context`` (the request's trade-symbol/market snapshot) at ``request_epoch``."""

    if context is None:
        return MarketDataFreshness(None, max_age_seconds)
    if context.get("error") is not None:
        return MarketDataFreshness(None, max_age_seconds, unavailable=True)
    for key in MARKET_DATA_TIMESTAMP_KEYS:
        if key in context:
            parsed = _parse_timestamp(context.get(key))
            if parsed is None:
                break  # the first timestamp present is authoritative; a bad one is missing
            return MarketDataFreshness(request_epoch - parsed.timestamp(), max_age_seconds)
    return MarketDataFreshness(None, max_age_seconds)


@dataclass(frozen=True, slots=True)
class RiskPolicy:
    min_confidence: float = 0.60
    maximum_stop_distance_fraction: float = 0.20
    require_technical_confirmation: bool = True
    market_data: MarketDataFreshness | None = None
    """Freshness of the price context for this request. The governed workflow
    always sets it (``ProductionWorkflowApplication``); when set, a trade is
    rejected unless the context is present, timestamped and recent enough."""
    market_snapshot_status: str | None = None
    """AGT-02 status of the request's ``MarketSnapshot`` (``ok``, ``degraded``,
    ``conflict`` or ``unavailable``). A ``conflict`` (the two price sources
    disagree) is a hard constraint: no trade may be priced from it."""
    trigger_refusal: str | None = None
    """SEC-03 trigger eligibility, computed by the host before the graph runs.
    The graph enforces it after the gate; here it only keeps an ineligible
    trigger out of conflict scoring, so it is never escalated (hard
    constraints are filtered before any scoring)."""

    mark_price: float | None = None
    """The request snapshot's mark (AGT-02). When known, a trade's entry must
    lie within ``max(entry_mark_atr_multiple * ATR, entry_mark_min_fraction)``
    of it (review M3: a model-stated level is never trusted on its own)."""
    atr_pct: float | None = None
    """ATR in percent from the same snapshot; widens the entry band."""
    require_mark_price: bool = False
    """Fail closed when no mark is known for a trade (the governed workflow
    sets this; unit policies that carry no snapshot leave it off)."""
    entry_mark_min_fraction: float = ENTRY_MIN_FRACTION
    entry_mark_atr_multiple: float = ENTRY_ATR_MULTIPLE

    def __post_init__(self) -> None:
        if self.mark_price is not None and (not math.isfinite(self.mark_price) or self.mark_price <= 0.0):
            raise ValueError("mark_price must be a positive finite price")
        if self.atr_pct is not None and (not math.isfinite(self.atr_pct) or self.atr_pct < 0.0):
            raise ValueError("atr_pct must be a non-negative finite percentage")
        if not 0.0 < self.entry_mark_min_fraction < 1.0 or not math.isfinite(self.entry_mark_min_fraction):
            raise ValueError("entry_mark_min_fraction must be between zero and one")
        if not 0.0 <= self.entry_mark_atr_multiple <= 20.0 or not math.isfinite(self.entry_mark_atr_multiple):
            raise ValueError("entry_mark_atr_multiple must be between zero and twenty")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be between zero and one")
        if not 0.0 < self.maximum_stop_distance_fraction < 1.0:
            raise ValueError("maximum_stop_distance_fraction must be between zero and one")


def _rejected(*codes: str, insufficient: bool = False, escalate: bool = False) -> RiskAssessment:
    return RiskAssessment(
        knowledge_status=KnowledgeStatus.INSUFFICIENT if insufficient else KnowledgeStatus.KNOWN,
        uncertainty_reason="risk gate lacks sufficient evidence" if insufficient else None,
        accepted=False,
        reason_codes=tuple(code[:256] for code in codes)[:10],
        requires_escalation=escalate,
    )


def _hard_constraint_violation(decision: DecisionDraft, policy: RiskPolicy) -> RiskAssessment | None:
    """Deterministic limits every trade must meet before any scoring (AGT-06)."""

    if policy.market_snapshot_status == "conflict":
        return _rejected("market_data_conflict", insufficient=True)
    if policy.market_data is not None:
        stale = policy.market_data.violation()
        if stale is not None:
            # Entry and stop were read off this context: without fresh prices they are unverified.
            return _rejected(stale, insufficient=True)
    if decision.entry_price is None or decision.stop_price is None:
        return _rejected("missing_trade_levels", insufficient=True)
    if decision.action is Action.LONG and decision.stop_price >= decision.entry_price:
        return _rejected("long_stop_not_below_entry")
    if decision.action is Action.SHORT and decision.stop_price <= decision.entry_price:
        return _rejected("short_stop_not_above_entry")
    distance = abs(decision.entry_price - decision.stop_price) / decision.entry_price
    if distance > policy.maximum_stop_distance_fraction:
        return _rejected("stop_distance_exceeds_policy")
    if policy.require_mark_price or policy.mark_price is not None:
        # Entry versus the market (review M3), deterministic and independent
        # of any specialist claim. An unknown mark fails closed.
        reason = level_violation(
            decision.action.value, decision.entry_price, None, mark=policy.mark_price, atr_pct=policy.atr_pct,
            minimum_fraction=policy.entry_mark_min_fraction, atr_multiple=policy.entry_mark_atr_multiple,
        )
        if reason == "mark_price_unknown":
            return _rejected("market_price_unknown", insufficient=True)
        if reason is not None:
            return _rejected("entry_too_far_from_mark")
    return None


def evaluate_risk(
    decision: DecisionDraft,
    *,
    technical: TechnicalAnalysis | None,
    policy: RiskPolicy = RiskPolicy(),
) -> RiskAssessment:
    """Hard constraints first, then conflict and near-tie scoring, then confidence.

    A decision that carries conflict codes (decision against a confident
    fundamental view, a specialist disagreement, or a near tie between
    directions, see ``workflow_conflicts``) is never traded: it ends in a
    rejection with ``requires_escalation=True`` so a reviewer can look at it.
    """

    if decision.knowledge_status is KnowledgeStatus.INSUFFICIENT:
        return _rejected("insufficient_decision_evidence", insufficient=True)
    if decision.action is Action.NO_TRADE:
        return _rejected("no_trade_decision")
    violation = _hard_constraint_violation(decision, policy)
    if violation is not None:
        return violation
    if policy.trigger_refusal is None:
        # Scoring (``workflow_conflicts.annotate_decision``) runs on the
        # specialist reports and records near ties and conflicts as codes.
        codes = tuple(dict.fromkeys(decision.conflict_codes))
        if codes:
            return _rejected("decision_conflict", *codes, escalate=True)
    if decision.decision_confidence < policy.min_confidence:
        return _rejected("confidence_below_policy")
    if policy.require_technical_confirmation:
        if technical is None or technical.knowledge_status is KnowledgeStatus.INSUFFICIENT:
            return _rejected("technical_confirmation_missing", insufficient=True)
        setup = technical.long_setup if decision.action is Action.LONG else technical.short_setup
        if not setup.viable:
            return _rejected("technical_setup_not_viable")
    return RiskAssessment(
        knowledge_status=KnowledgeStatus.KNOWN,
        uncertainty_reason=None,
        accepted=True,
        reason_codes=("risk_policy_satisfied",),
        requires_escalation=decision.decision_confidence < min(0.85, policy.min_confidence + 0.20),
    )
