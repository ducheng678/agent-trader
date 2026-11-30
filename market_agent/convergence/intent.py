"""The governed ``TradeIntent`` (blueprint 3.4) and the checks that make it executable.

A governed intent may reach the execution gateway only when

* the governed workflow ran through the Harness and the run's terminal
  success transition carries a host-signed receipt that verifies against the
  trusted keys (``verify_committed_transition_receipt`` and
  ``verify_committed_execution_snapshot``) and names this run and trace, and
* it has not expired: ``expires_at`` is set at decision time from a short
  TTL (``GOVERNED_INTENT_TTL_SECONDS``, default 120 s).

:class:`GovernedIntentGuard` enforces both at order time: it wraps the
canary-scaled :class:`~market_agent.execution.risk_guard.PreTradeGuard` and
refuses every risk-increasing order unless the active governed intent is
verified, unexpired and for the order's symbol.

Legacy decisions (blueprint 3.4 for the live single-prompt engine) use the
same record with ``source="legacy"`` and no Harness receipt
(:func:`legacy_trade_intent`): every live decision that leads to an order is
recorded as a ``trade_intent`` journal entry with its ``intent_id``,
``expires_at`` and ``data_snapshot_ids``, and its ``intent_id`` is bound in
the gateway's order context
(:func:`market_agent.risk_engine.origin_trace.bound_order_context`). The
legacy ``intent_id`` is deterministic in the trace, the triggering events,
the decision kind, symbol and side, so a re-decided redelivered event reuses
its client order id. A legacy intent never satisfies
:class:`GovernedIntentGuard`, and an expired one is never executed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Optional

from market_agent.execution.risk_guard import GuardDecision, HaltSwitch, PreTradeGuard, RiskLimits

DEFAULT_INTENT_TTL_SECONDS = 120.0
INTENT_TTL_ENV = "GOVERNED_INTENT_TTL_SECONDS"
INTENT_FORMAT = "governed-trade-intent-v1"
LEGACY_INTENT_FORMAT = "legacy-trade-intent-v1"
LEGACY_INTENT_TTL_ENV = "LEGACY_INTENT_TTL_SECONDS"
LEGACY_INTENT_ID_FORMAT = "legacy-intent-id-v2"
INTENT_SOURCES = ("governed", "legacy")


def intent_ttl_from_env(env: Optional[Mapping[str, str]] = None) -> float:
    """``GOVERNED_INTENT_TTL_SECONDS`` in (0, 3600]; the default when unset or invalid."""
    source = os.environ if env is None else env
    return _ttl(source.get("GOVERNED_INTENT_TTL_SECONDS", ""))


def legacy_intent_ttl_from_env(env: Optional[Mapping[str, str]] = None) -> float:
    """``LEGACY_INTENT_TTL_SECONDS`` (live-engine intents) in (0, 3600]; the default when unset or invalid."""
    source = os.environ if env is None else env
    return _ttl(source.get("LEGACY_INTENT_TTL_SECONDS", ""))


def _ttl(value: Any) -> float:
    raw = str(value or "").strip()
    if not raw:
        return DEFAULT_INTENT_TTL_SECONDS
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_INTENT_TTL_SECONDS
    if not math.isfinite(value) or value <= 0:
        return DEFAULT_INTENT_TTL_SECONDS
    return min(value, 3600.0)


@dataclass(frozen=True)
class HarnessReceiptRef:
    """What the intent keeps of the verified terminal Harness receipt."""

    run_id: str
    trace_id: str
    run_state: str
    receipt_digest: str
    transition_digest: str
    event_head_hash: str
    trust_key_id: str
    verified: bool


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_harness_receipt(receipt: Any, *, workflow_id: str, trace_id: str) -> Optional[HarnessReceiptRef]:
    """A :class:`HarnessReceiptRef` when ``receipt`` is a trusted terminal success receipt for this run.

    ``None`` when the receipt is missing, not the exact contract type, not
    signed by a trusted key (transition receipt and both committed
    snapshots), names another run or trace, or does not end in SUCCEEDED.
    """
    from market_agent.workflow_execution_backend import (
        CommittedTransitionReceipt,
        verify_committed_execution_snapshot,
        verify_committed_transition_receipt,
    )
    from market_agent.workflow_harness_contracts import RunState

    if type(receipt) is not CommittedTransitionReceipt:
        return None
    try:
        if not verify_committed_transition_receipt(receipt):
            return None
        if not (verify_committed_execution_snapshot(receipt.pre) and verify_committed_execution_snapshot(receipt.post)):
            return None
        post = receipt.post
        if post.run_id != workflow_id or post.trace_id != trace_id:
            return None
        view = post.folded_view
        if view is None or view.run_state is not RunState.SUCCEEDED:
            return None
        return HarnessReceiptRef(
            run_id=str(post.run_id), trace_id=str(post.trace_id), run_state=view.run_state.value,
            receipt_digest=_canonical_digest(receipt.model_dump(mode="json")),
            transition_digest=str(receipt.transition_digest), event_head_hash=str(post.event_head_hash),
            trust_key_id=str(receipt.trust_key_id), verified=True,
        )
    except Exception:
        return None


@dataclass(frozen=True)
class GovernedTradeIntent:
    """Blueprint 3.4 ``TradeIntent``: no size, notional or leverage; never executed once expired."""

    intent_id: str
    trace_id: str
    workflow_id: str
    symbol: str
    action: str
    entry_price: float
    stop_price: float
    confidence: Optional[float]
    created_at: float
    expires_at: float
    harness_receipt: Optional[HarnessReceiptRef]
    data_snapshot_ids: tuple[str, ...] = ()
    evidence_refs: tuple[str, ...] = ()
    prompt_release_digest: str = ""
    model_policy_hash: str = ""
    security_verdict_ids: tuple[str, ...] = field(default_factory=tuple)
    format: str = INTENT_FORMAT
    # "governed" (Harness receipt required) or "legacy" (live engine; no receipt).
    source: str = "governed"

    def refusal(self, now: float, *, symbol: str = "") -> str:
        """"" when this intent may be executed now (for ``symbol``), else the reason it may not."""
        if self.source not in INTENT_SOURCES:
            return "intent_source_unknown"
        prefix = "legacy_intent" if self.source == "legacy" else "governed_intent"
        if self.source == "governed":
            receipt = self.harness_receipt
            if receipt is None or not receipt.verified:
                return "governed_intent_unverified"
            if receipt.run_id != self.workflow_id or receipt.trace_id != self.trace_id:
                return "governed_intent_receipt_mismatch"
        if not math.isfinite(self.expires_at) or now >= self.expires_at:
            return f"{prefix}_expired"
        if symbol and self.symbol and symbol.strip().upper() != self.symbol.strip().upper():
            return f"{prefix}_symbol_mismatch"
        return ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def legacy_trade_intent(
    *,
    trace_id: str,
    plan_name: str,
    symbol: str,
    action: str,
    entry_price: Optional[float],
    stop_price: Optional[float],
    confidence: Optional[float],
    created_at: float,
    ttl_seconds: float,
    data_snapshot_ids: tuple[str, ...] = (),
    evidence_refs: tuple[str, ...] = (),
    prompt_release_digest: str = "",
    model_policy_hash: str = "",
    security_verdict_ids: tuple[str, ...] = (),
    side: str = "",
    trigger_event_ids: tuple[str, ...] = (),
) -> GovernedTradeIntent:
    """The blueprint 3.4 ``TradeIntent`` of one live-engine decision (``source="legacy"``, no receipt).

    ``intent_id`` is deterministic (review 7 H2): it hashes the trace id, the
    triggering event id(s), the decision kind (``plan_name`` and action), the
    symbol and the side, and **no** timestamp or model-chosen level. A
    decision re-made after a crash for a reclaimed (redelivered) event, whose
    trace id is derived from the event, gets the same ``intent_id``, so the
    gateway derives the same client order id and its lookup-before-send finds
    the first order instead of placing a second.

    With neither a trace id nor a trigger event there is nothing stable to
    bind; the decision time is hashed in then, so unrelated decisions never
    share an id (and never suppress each other's orders).
    """
    from market_agent.convergence import decisions

    def level(value: Optional[float]) -> float:
        try:
            number = float(value) if value is not None else 0.0
        except (TypeError, ValueError):
            return 0.0
        return number if math.isfinite(number) and number > 0 else 0.0

    trace = str(trace_id or "")
    # The workflow id names this decision run (approval requests are keyed on it).
    workflow_id = f"live-engine:{plan_name}:{int(round(float(created_at) * 1000))}"[:200]
    events = tuple(sorted({str(item).strip() for item in trigger_event_ids if str(item or "").strip()}))
    record: dict[str, Any] = {
        "format": LEGACY_INTENT_ID_FORMAT, "kind": {"plan_name": str(plan_name or ""), "action": str(action or "")},
        "symbol": str(symbol or "").strip().upper(), "side": str(side or "").strip().lower(),
        "trigger_event_ids": list(events),
    }
    if not trace and not events:
        record["decided_at_ms"] = int(round(float(created_at) * 1000))
    return GovernedTradeIntent(
        intent_id=decisions.intent_id(trace, f"live-engine:{plan_name}"[:200], record), trace_id=trace,
        workflow_id=workflow_id,
        symbol=str(symbol or ""), action=str(action or ""), entry_price=level(entry_price),
        stop_price=level(stop_price), confidence=confidence, created_at=float(created_at),
        expires_at=float(created_at) + float(ttl_seconds), harness_receipt=None,
        data_snapshot_ids=tuple(str(item) for item in data_snapshot_ids),
        evidence_refs=tuple(str(item) for item in evidence_refs), prompt_release_digest=str(prompt_release_digest),
        model_policy_hash=str(model_policy_hash), security_verdict_ids=tuple(security_verdict_ids),
        format=LEGACY_INTENT_FORMAT, source="legacy",
    )


class GovernedIntentGuard(PreTradeGuard):
    """Canary-scaled pre-trade guard that also requires a verified, unexpired governed intent.

    ``intent_source`` returns the intent the governed engine produced for the
    decision being executed (``None`` when it produced none). Without one,
    or with an unverified, expired or other-symbol intent, every
    risk-increasing order is refused; reductions are never routed here.
    """

    def __init__(
        self,
        limits: RiskLimits,
        *,
        intent_source: Callable[[], Optional[GovernedTradeIntent]],
        clock: Callable[[], float] = time.time,
        halt_switch: Optional[HaltSwitch] = None,
    ) -> None:
        super().__init__(limits, clock=clock, halt_switch=halt_switch)
        if not callable(intent_source):
            raise TypeError("governed intent guard needs an intent source")
        self._intent_source = intent_source
        self._intent_clock = clock

    def check_risk_increase(
        self,
        *,
        symbol: str,
        order_notional_usd: float,
        resulting_position_notional_usd: float,
        leverage: int,
        account_equity_usd: Any,
    ) -> GuardDecision:
        try:
            intent = self._intent_source()
        except Exception:
            intent = None
        if not isinstance(intent, GovernedTradeIntent) or intent.source != "governed":
            return GuardDecision(False, "governed_intent_missing",
                                 "No verified governed intent is active; risk-increasing orders are refused.")
        reason = intent.refusal(self._intent_clock(), symbol=symbol)
        if reason:
            return GuardDecision(False, reason, f"Governed intent {intent.intent_id} refused: {reason}.")
        return super().check_risk_increase(
            symbol=symbol, order_notional_usd=order_notional_usd,
            resulting_position_notional_usd=resulting_position_notional_usd, leverage=leverage,
            account_equity_usd=account_equity_usd,
        )
