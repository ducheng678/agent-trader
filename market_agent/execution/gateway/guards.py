"""Pre-trade guard integration: the checks every risk-increasing order passes."""

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, cast

from market_agent.execution import lease as trader_lease
from market_agent.execution import order_journal
from market_agent.execution.gateway.base import ExecutorBase
from market_agent.execution.gateway.journal import (
    _journal_logger,
)
from market_agent.execution.risk_guard import (
    HaltSwitch,
    PreTradeGuard,
    halt_path_from_env,
)
from market_agent.ops import structured_logging, trader_metrics
from market_agent.security import drills
from market_agent.security.environment import is_strict
from market_agent.security.verdicts import SecurityVerdict


def _append_drill_gateway_rejection(trace_id: Optional[str]) -> None:
    """Record that a drill reached the gateway, for the drill detection report."""
    try:
        from market_agent.security.drill_injector import DEFAULT_GATEWAY_LOG

        path = Path(str(os.getenv("SECURITY_DRILL_GATEWAY_LOG", "") or DEFAULT_GATEWAY_LOG))
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"trace_id": trace_id or "", "ts": time.time()}) + "\n")
    except Exception:  # never let reporting block the refusal itself  # noqa: S110 (best effort, kept from exchange.py)
        pass


class PreTradeGuardMixin(ExecutorBase):
    def _get_risk_guard(self) -> PreTradeGuard:
        """The pre-trade guard; loads the policy and raises when it refuses (risk increases only)."""
        guard = getattr(self, "risk_guard", None)
        if guard is None:
            guard = PreTradeGuard.from_env()
            self.risk_guard = guard
        return guard

    def rebuilt_risk_guard(self) -> PreTradeGuard:
        """A new guard from the policy preset now in the environment, not yet installed (ENG-09).

        It keeps the current guard's order-rate window, so a configuration
        switch does not reset ``max_risk_orders_per_minute``; the equity state
        lives on disk and is shared. Raises when the policy refuses, leaving
        the installed guard untouched.
        """
        fresh = PreTradeGuard.from_env()
        current = getattr(self, "risk_guard", None)
        if current is not None:
            lock = getattr(current, "_lock", None)
            times = getattr(current, "_order_times", None)
            if lock is not None and isinstance(times, list):
                with lock:
                    fresh._order_times = list(times)
        return fresh

    def refresh_risk_guard(self) -> PreTradeGuard:
        """Rebuild and install the pre-trade guard after a configuration-version switch; returns it."""
        fresh = self.rebuilt_risk_guard()
        self.risk_guard = fresh
        return fresh

    def _halt_switch(self) -> HaltSwitch:
        """The guard's halt switch, or one built from the environment when the policy does not load."""
        guard = getattr(self, "risk_guard", None)
        if guard is not None:
            return cast(HaltSwitch, guard.halt_switch)
        try:
            return self._get_risk_guard().halt_switch
        except Exception as exc:
            _journal_logger.error("risk guard unavailable (%s); halting through the halt file directly", type(exc).__name__)
            return HaltSwitch(halt_path_from_env())

    def _refuse_untraced_order(self, result: Dict[str, Any], *, side: str, order_notional_usd: float) -> bool:
        """Strict mode: a risk increase must carry the trace of the event that caused it."""
        if structured_logging.get_trace_id() or not is_strict():
            return False
        trader_metrics.record_risk_rejection("untraced_order")
        self._journal_write(
            "untraced_order_refused",
            {"symbol": self.symbol, "side": side, "order_notional_usd": order_notional_usd, "reason": result.get("reason")},
        )
        result["accepted"] = False
        result["untraced_refused"] = True
        result["message"] = "Order refused: a risk-increasing order needs the trace id of the event that caused it."
        return True

    def _refuse_without_lease(self, result: Dict[str, Any], *, side: str, order_notional_usd: float) -> bool:
        """SAFE-07: no risk increase unless this process holds the trader lease.

        After a takeover the first risk increase reconciles first: the previous
        leader's in-flight orders are resolved before this trader adds exposure.
        """
        refusal = trader_lease.fencing_decision(True)
        if refusal is None:
            held = trader_lease.active_lease()
            if held is not None and held.needs_reconcile():
                if getattr(self, "enabled", False):
                    self.reconcile_on_startup(force=True, before_epoch=held.acquired_at)
                held.mark_reconciled()
            return False
        trader_metrics.record_risk_rejection(refusal.code)
        self._journal_write(
            "fencing_refused",
            {"symbol": self.symbol, "side": side, "order_notional_usd": order_notional_usd,
             "code": refusal.code, "message": str(refusal), "reason": result.get("reason")},
        )
        result["accepted"] = False
        result["fencing_refused"] = refusal.code
        result["message"] = f"Order refused: {refusal}."
        return True

    def _block_drill_order(self, result: Dict[str, Any], *, side: str, order_notional_usd: float) -> bool:
        """SEC-18: refuse an exposure-increasing order bound to a registered drill trace."""
        trace_id = structured_logging.get_trace_id()
        if not drills.is_drill(trace_id):
            return False
        verdict = SecurityVerdict(
            subject_id=trace_id or "unknown-trace",
            stage="action",
            action="block",
            risk_score=1.0,
            labels=("production_drill",),
            detector_versions=("gateway-drill-check-v1",),
            reason="order bound to a registered security drill trace",
        )
        trader_metrics.record_security_verdict("action", "block", trace_id=trace_id)
        _append_drill_gateway_rejection(trace_id)
        self._journal_write(
            "drill_blocked",
            {
                "symbol": self.symbol,
                "side": side,
                "order_notional_usd": order_notional_usd,
                "reason": result.get("reason"),
                "verdict": verdict.as_dict(),
            },
        )
        result["accepted"] = False
        result["drill_blocked"] = True
        result["security_verdict"] = verdict.as_dict()
        result["message"] = "Order refused: its trace is a registered security drill."
        return True

    def _guard_risk_increase(
        self,
        result: Dict[str, Any],
        *,
        snapshot: Optional[dict],
        side: str,
        order_notional_usd: float,
        requested_leverage: int,
    ) -> bool:
        if self._block_drill_order(result, side=side, order_notional_usd=order_notional_usd):
            return False
        if self._refuse_untraced_order(result, side=side, order_notional_usd=order_notional_usd):
            return False
        if self._refuse_without_lease(result, side=side, order_notional_usd=order_notional_usd):
            return False
        if getattr(self, "enabled", False):
            # No risk increase before the previous run's in-flight orders are
            # resolved (a no-op after the first call in this process).
            self.reconcile_on_startup()
        snapshot = snapshot if isinstance(snapshot, dict) else {}
        current_side, _, current_notional = self._snapshot_side_notional(snapshot)
        resulting = current_notional + order_notional_usd if current_side == side else order_notional_usd
        try:
            guard = self._get_risk_guard()
        except Exception as exc:
            # Fail closed for risk increases only: no policy, no new exposure.
            message = structured_logging.redact_text(str(exc))[:300]
            trader_metrics.record_risk_rejection("policy_unavailable")
            self._journal_write(
                "risk_decision",
                {"symbol": self.symbol, "side": side, "order_notional_usd": order_notional_usd,
                 "decision": {"allowed": False, "code": "policy_unavailable", "message": message}},
            )
            result["accepted"] = False
            result["risk_guard"] = {"allowed": False, "code": "policy_unavailable", "message": message}
            result["message"] = f"Pre-trade guard rejected order: security policy unavailable ({type(exc).__name__})."
            return False
        decision = guard.check_risk_increase(
            symbol=self.symbol,
            order_notional_usd=order_notional_usd,
            resulting_position_notional_usd=resulting,
            leverage=guard.cap_leverage(int(requested_leverage or 0)),
            account_equity_usd=snapshot.get("account_equity_usd"),
        )
        result["risk_guard"] = decision.as_dict()
        trader_metrics.record_guard_decision(decision)
        journaled = self._journal_write(
            "risk_decision",
            {
                "symbol": self.symbol,
                "side": side,
                "order_notional_usd": order_notional_usd,
                "resulting_position_notional_usd": resulting,
                "requested_leverage": int(requested_leverage or 0),
                "decision": decision.as_dict(),
            },
        )
        if decision.allowed and not journaled and order_journal.journal_required():
            # Staging and production never send an unjournaled risk-increasing order.
            result["accepted"] = False
            result["journal_unavailable"] = True
            result["message"] = "Pre-trade guard rejected order: the order journal is unavailable."
            return False
        if decision.allowed:
            return True
        result["accepted"] = False
        result["message"] = f"Pre-trade guard rejected order: {decision.message}"
        return False
