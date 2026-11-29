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


def intent_ttl_from_env(env: Optional[Mapping[str, str]] = None) -> float:
    """``GOVERNED_INTENT_TTL_SECONDS`` in (0, 3600]; the default when unset or invalid."""
    source = os.environ if env is None else env
    raw = str(source.get("GOVERNED_INTENT_TTL_SECONDS", "") or "").strip()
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

    def refusal(self, now: float, *, symbol: str = "") -> str:
        """"" when this intent may be executed now (for ``symbol``), else the reason it may not."""
        receipt = self.harness_receipt
        if receipt is None or not receipt.verified:
            return "governed_intent_unverified"
        if receipt.run_id != self.workflow_id or receipt.trace_id != self.trace_id:
            return "governed_intent_receipt_mismatch"
        if not math.isfinite(self.expires_at) or now >= self.expires_at:
            return "governed_intent_expired"
        if symbol and self.symbol and symbol.strip().upper() != self.symbol.strip().upper():
            return "governed_intent_symbol_mismatch"
        return ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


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
        if not isinstance(intent, GovernedTradeIntent):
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
