"""Pre-trade guard integration: the checks every risk-increasing order passes.

Before the guard runs, the gateway gathers the order facts its SAFE-01 checks
need (:class:`~market_agent.execution.risk_guard.OrderInputs`): the total
notional of every open position after the order (from the exchange's
positions), a fresh mark price and the time of that read, the order's entry
price, and from the order context the intent id, planned stop, hedge flag and
the time of the triggering event. Each is read only when a check that uses it
is enabled. The guard's :class:`~market_agent.execution.risk_guard.RiskDecision`
is journaled as ``risk_decision`` with those facts, allowed or not.
"""

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, cast

from market_agent.execution import lease as trader_lease
from market_agent.execution import order_journal
from market_agent.execution.gateway.base import ExecutorBase
from market_agent.execution.gateway.journal import (
    _journal_logger,
)
from market_agent.execution.risk_guard import (
    GuardDecision,
    HaltSwitch,
    OrderInputs,
    PreTradeGuard,
    RiskDecision,
    bound_order_inputs,
    halt_path_from_env,
)
from market_agent.ops import structured_logging, trader_metrics
from market_agent.risk_engine.origin_trace import current_order_context, current_origin_event
from market_agent.security import drills
from market_agent.security.environment import is_strict
from market_agent.security.verdicts import SecurityVerdict
from market_agent.symbols import canonicalize_execution_symbol, split_execution_symbol
from market_agent.utils import safe_float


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

    # ---- SAFE-01 order facts ------------------------------------------------
    def _total_notional_after(self, resulting_symbol_notional: float) -> Tuple[Optional[float], str]:
        """Total notional of every open position after this order, from the exchange's positions.

        ``(None, why)`` when the positions cannot be read or are malformed: the
        total-notional caps then fail closed.
        """
        getter = getattr(self.reader, "get_all_positions", None)
        if not callable(getter):
            return None, "the reader cannot list positions"
        try:
            data = getter()
        except Exception as exc:
            return None, f"positions read failed ({type(exc).__name__})"
        if not isinstance(data, dict) or data.get("known") is False:
            return None, "positions unknown"
        positions = data.get("positions")
        if not isinstance(positions, list):
            return None, "positions malformed"
        own = canonicalize_execution_symbol(self.symbol)
        others = 0.0
        for position in positions:
            if not isinstance(position, dict):
                return None, "position entry malformed"
            notional = safe_float(position.get("notional_usd"), None)
            if notional is None or not math.isfinite(notional):
                return None, "position notional malformed"
            if canonicalize_execution_symbol(str(position.get("symbol", "") or "")) == own:
                continue
            others += abs(notional)
        return others + max(0.0, float(resulting_symbol_notional)), ""

    def _read_mark_for_guard(self) -> Tuple[Optional[float], Optional[float], str]:
        """``(mark, read_at, error)``: a fresh mark price and the epoch time of the read that returned it.

        A reader may offer ``get_mark_price_snapshot(symbol)`` returning
        ``{"mark_price", "read_at"}``; otherwise the gateway reads the
        exchange's asset contexts itself (the reader's cached copy is never
        used for this check).
        """
        snapshot_reader = getattr(self.reader, "get_mark_price_snapshot", None)
        try:
            if callable(snapshot_reader):
                data = snapshot_reader(self.symbol)
                if not isinstance(data, dict):
                    return None, None, "mark snapshot malformed"
                return (safe_float(data.get("mark_price"), None), safe_float(data.get("read_at"), None), "")
            post_info = getattr(self.reader, "post_info", None)
            if not callable(post_info):
                return None, None, "the reader cannot read mark prices"
            symbol = canonicalize_execution_symbol(self.symbol)
            dex, market_name = split_execution_symbol(symbol)
            payload: Dict[str, Any] = {"type": "metaAndAssetCtxs"}
            if dex:
                payload["dex"] = dex.lower()
            response = post_info(payload)
            read_at = time.time()
        except Exception as exc:
            return None, None, f"mark read failed ({type(exc).__name__})"
        if not (isinstance(response, list) and len(response) >= 2 and isinstance(response[0], dict)
                and isinstance(response[1], list)):
            return None, None, "asset contexts malformed"
        universe = response[0].get("universe")
        if not isinstance(universe, list):
            return None, None, "asset contexts malformed"
        targets = {symbol, canonicalize_execution_symbol(market_name or symbol)}
        for index, asset in enumerate(universe):
            if index >= len(response[1]) or not isinstance(asset, dict) or not isinstance(response[1][index], dict):
                continue
            if canonicalize_execution_symbol(str(asset.get("name", "") or "")) in targets:
                return safe_float(response[1][index].get("markPx"), None), read_at, ""
        return None, None, f"no mark price for {symbol}"

    def _order_inputs_for_guard(
        self,
        guard: PreTradeGuard,
        *,
        side: str,
        resulting: float,
        entry_price: Optional[float],
    ) -> OrderInputs:
        """The facts the guard's SAFE-01 checks need; reads only what an enabled check uses."""
        limits = guard.limits
        context = current_order_context()
        intent_id, stop, planned_entry = context.intent_id, context.stop_price, context.entry_price
        governed = _governed_intent(guard)
        if governed is not None:
            intent_id = intent_id or str(getattr(governed, "intent_id", "") or "")
            stop = stop or safe_float(getattr(governed, "stop_price", None), None)
            planned_entry = planned_entry or safe_float(getattr(governed, "entry_price", None), None)
        total: Optional[float] = None
        positions_error = ""
        if limits.max_total_notional_usd > 0 or limits.max_total_notional_to_equity > 0:
            total, positions_error = self._total_notional_after(resulting)
        mark: Optional[float] = None
        mark_read_at: Optional[float] = None
        mark_error = ""
        if limits.max_entry_deviation_from_mark > 0 or limits.max_mark_age_seconds > 0:
            mark, mark_read_at, mark_error = self._read_mark_for_guard()
        entry = safe_float(entry_price, None)
        if (entry is None or entry <= 0) and (
            limits.max_entry_deviation_from_mark > 0 or limits.max_planned_loss_to_equity > 0
        ):
            # The price this order will be sized at: the reader's mid.
            try:
                entry = safe_float(self.reader.get_mid_price(self.symbol), None)
            except Exception:
                entry = None
            if entry is None or entry <= 0:
                entry = planned_entry
        origin = current_origin_event()
        return OrderInputs(
            intent_id=intent_id,
            side=side,
            entry_price=entry if entry is not None and entry > 0 else None,
            mark_price=mark,
            mark_read_at=mark_read_at,
            mark_error=mark_error,
            total_notional_usd=total,
            positions_error=positions_error,
            stop_price=stop,
            hedge=context.hedge,
            event_triggered=bool(origin is not None and origin.triggered),
            event_time=origin.event_time if origin is not None else None,
        )

    def _guard_risk_increase(
        self,
        result: Dict[str, Any],
        *,
        snapshot: Optional[dict],
        side: str,
        order_notional_usd: float,
        requested_leverage: int,
        entry_price: Optional[float] = None,
    ) -> bool:
        # The intent id the next risk-increasing order derives its client order id from.
        self._checked_intent_id = ""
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
        leverage = int(requested_leverage or 0)
        try:
            guard = self._get_risk_guard()
        except Exception as exc:
            # Fail closed for risk increases only: no policy, no new exposure.
            message = structured_logging.redact_text(str(exc))[:300]
            trader_metrics.record_risk_rejection("policy_unavailable")
            refused = RiskDecision.from_guard_decision(
                GuardDecision(False, "policy_unavailable", message), symbol=self.symbol,
                notional_usd=order_notional_usd, leverage=leverage,
                inputs=OrderInputs(intent_id=current_order_context().intent_id, side=side),
            )
            self._journal_write(
                "risk_decision",
                {"symbol": self.symbol, "side": side, "order_notional_usd": order_notional_usd,
                 "decision": refused.as_dict()},
            )
            result["accepted"] = False
            result["risk_guard"] = refused.as_dict()
            result["message"] = f"Pre-trade guard rejected order: security policy unavailable ({type(exc).__name__})."
            return False
        capped_leverage = guard.cap_leverage(leverage)
        inputs = self._order_inputs_for_guard(guard, side=side, resulting=resulting, entry_price=entry_price)
        with bound_order_inputs(inputs):
            checked = guard.check_risk_increase(
                symbol=self.symbol,
                order_notional_usd=order_notional_usd,
                resulting_position_notional_usd=resulting,
                leverage=capped_leverage,
                account_equity_usd=snapshot.get("account_equity_usd"),
            )
        # A guard subclass may still answer with a plain GuardDecision.
        decision = RiskDecision.from_guard_decision(
            checked, limits=guard.limits, symbol=self.symbol, notional_usd=order_notional_usd,
            leverage=capped_leverage, inputs=inputs,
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
                "requested_leverage": leverage,
                "decision": decision.as_dict(),
                "inputs": inputs.as_dict(),
            },
        )
        if decision.allowed and not journaled and order_journal.journal_required():
            # Staging and production never send an unjournaled risk-increasing order.
            result["accepted"] = False
            result["journal_unavailable"] = True
            result["message"] = "Pre-trade guard rejected order: the order journal is unavailable."
            return False
        if decision.allowed:
            self._checked_intent_id = inputs.intent_id
            return True
        result["accepted"] = False
        result["message"] = f"Pre-trade guard rejected order: {decision.message}"
        return False


def _governed_intent(guard: PreTradeGuard) -> Any:
    """The governed intent a governed-intent guard is checking against (None for the plain guard)."""
    source = getattr(guard, "_intent_source", None)
    if not callable(source):
        return None
    try:
        return source()
    except Exception:
        return None
