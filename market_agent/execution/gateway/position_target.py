"""Exposure targeting: turns a target side/notional or a decision into primitive orders."""

import time
from typing import Any, Dict, Optional

from market_agent.constants import (
    MANAGEMENT_EXPOSURE_ACTION_VALUES,
)
from market_agent.execution.gateway.base import ExecutorBase
from market_agent.execution.gateway.journal import (
    _carry_order_error,
    _journaled,
)
from market_agent.models import ManagementDecision, StrategyDecision
from market_agent.risk_engine.origin_trace import bound_order_context
from market_agent.utils import safe_float


class PositionTargetMixin(ExecutorBase):
    @_journaled("order", preallocate=False)
    def execute_position_target(
        self,
        *,
        target_side: str,
        target_notional_usd: float,
        requested_leverage: int,
        reason: str,
        plan_name: Optional[str] = None,
        position_before: Optional[dict] = None,
        execution_mid_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        snapshot = position_before if isinstance(position_before, dict) else self.reader.get_position_snapshot(self.symbol)
        current_side, current_sz, current_notional = self._snapshot_side_notional(snapshot)
        target_side = str(target_side or "flat").strip().lower()
        requested_target_notional_usd = max(0.0, float(target_notional_usd or 0.0))
        target_notional_usd = requested_target_notional_usd
        result = self._position_result(snapshot, plan_name, reason)
        result.update(
            {
                "current_side": current_side,
                "current_notional_usd": current_notional,
                "target_side": target_side,
                "requested_target_notional_usd": requested_target_notional_usd,
                "target_notional_usd": target_notional_usd,
                "requested_leverage": int(requested_leverage or 0),
            }
        )
        if target_side not in {"long", "short", "flat"}:
            result["message"] = f"Unsupported target side: {target_side or '<empty>'}."
            return result

        def apply_leverage_if_needed() -> None:
            leverage_update = self.apply_requested_leverage(int(requested_leverage or 0))
            if leverage_update:
                result["leverage_update"] = leverage_update

        def open_notional_delta(open_side: str, open_notional_usd: float) -> bool:
            result["open_notional_usd"] = max(0.0, float(open_notional_usd or 0.0))
            if result["open_notional_usd"] <= 0:
                result["message"] = "Target notional is 0, so no open order is needed."
                return False
            if not self._guard_risk_increase(
                result,
                snapshot=snapshot if current_side == open_side else {**snapshot, "size": 0.0, "notional_usd": 0.0},
                side=open_side,
                order_notional_usd=result["open_notional_usd"],
                requested_leverage=int(requested_leverage or 0),
                entry_price=safe_float(execution_mid_price, None),
            ):
                return False
            if not self.enabled:
                apply_leverage_if_needed()
                result["message"] = "ENABLE_LIVE_TRADING=false, so target adjustment is dry-run only."
                return False
            mid = safe_float(execution_mid_price, None)
            if mid is not None and mid > 0:
                result["mid_source"] = "execution_context"
            else:
                mid = self.reader.get_mid_price(self.symbol)
                result["mid_source"] = "fresh_mid_price"
            result["mid"] = mid
            if mid is None or mid <= 0:
                result["message"] = "Could not fetch valid mid price; skipped target open order."
                return False
            apply_leverage_if_needed()
            self._ensure_exchange()
            qty = self.usd_to_size(result["open_notional_usd"], mid)
            result["open_qty"] = qty
            if qty <= 0:
                result["message"] = "Target size rounded to 0 after precision handling; skipped."
                return False
            is_buy = open_side == "long"
            order_started = time.monotonic()
            open_attempt = self._market_open_with_qty_backoff(is_buy=is_buy, qty=qty)
            self._record_exchange_order("position_target", self._order_outcome(open_attempt), order_started)
            final_qty = float(open_attempt.get("final_qty", qty) or 0.0)
            result["open_requested_qty"] = float(open_attempt.get("requested_qty", qty) or 0.0)
            result["open_qty"] = final_qty
            result["open_attempt_count"] = int(open_attempt.get("attempt_count", 0) or 0)
            result["open_attempted_qtys"] = [float(item or 0.0) for item in list(open_attempt.get("attempted_qtys", []) or [])]
            result["accepted"] = bool(open_attempt.get("accepted", False))
            _carry_order_error(result, open_attempt)
            if not result["accepted"]:
                result["message"] = str(open_attempt.get("message", "") or "Exchange rejected market open.")
            open_res = open_attempt.get("exchange_result", {})
            result["actions"].append({
                "open": open_res,
                "symbol": self.symbol,
                "is_buy": is_buy,
                "qty": final_qty,
                "requested_qty": result["open_requested_qty"],
                "attempt_count": result["open_attempt_count"],
                "attempted_qtys": result["open_attempted_qtys"],
                "mid": mid,
            })
            return True

        if target_side == "flat" or target_notional_usd <= 0:
            if current_side == "flat":
                result["message"] = "Already flat; no target adjustment needed."
                return result
            close_result = self.close_position(current_side, reason, plan_name, position_before=snapshot)
            close_result.update(
                {
                    "current_side": current_side,
                    "current_notional_usd": current_notional,
                    "target_side": "flat",
                    "target_notional_usd": 0.0,
                    "requested_leverage": int(requested_leverage or 0),
                }
            )
            return close_result

        if current_side == "flat":
            open_notional_delta(target_side, target_notional_usd)
            return result

        if current_side != target_side:
            result["reverse_order_notional_usd"] = current_notional + target_notional_usd
            open_notional_delta(target_side, result["reverse_order_notional_usd"])
            return result

        result["notional_delta_usd"] = target_notional_usd - current_notional
        if result["notional_delta_usd"] > 0:
            result["additional_notional_usd"] = result["notional_delta_usd"]
            open_notional_delta(target_side, result["notional_delta_usd"])
            return result
        if result["notional_delta_usd"] < 0:
            current_notional_safe = max(current_notional, 1e-12)
            target_fraction = max(0.0, min(1.0, target_notional_usd / current_notional_safe))
            requested_close_size = abs(current_sz) * max(0.0, 1.0 - target_fraction)
            reduce_result = self.reduce_position(current_side, requested_close_size, reason, plan_name, position_before=snapshot)
            reduce_result.update(
                {
                    "current_side": current_side,
                    "current_notional_usd": current_notional,
                    "target_side": target_side,
                    "target_notional_usd": target_notional_usd,
                    "requested_leverage": int(requested_leverage or 0),
                    "notional_delta_usd": result["notional_delta_usd"],
                }
            )
            return reduce_result

        apply_leverage_if_needed()
        result["message"] = "Position already matches target exposure."
        return result

    @_journaled("intent")
    def execute(self, decision: StrategyDecision, plan_name: Optional[str] = None, trigger_confidence_raw: Optional[float] = None) -> Dict[str, Any]:
        # SAFE-01: the decision's planned stop and entry go to the pre-trade guard.
        with bound_order_context(stop_price=decision.stop_loss_price, entry_price=decision.entry_price):
            return self._execute_strategy_decision(decision, plan_name)

    def _execute_strategy_decision(self, decision: StrategyDecision, plan_name: Optional[str]) -> Dict[str, Any]:
        position = self.reader.get_position_snapshot(self.symbol)
        current_side, _, _ = self._snapshot_side_notional(position)
        result: Dict[str, Any] = {
            "mode": "live" if self.enabled else "dry_run",
            "symbol": self.symbol,
            "plan_name": plan_name,
            "position_before": position,
            "decision": decision.to_dict(),
            "actions": [],
        }
        if decision.action == "no_trade":
            result["message"] = "No trade action."
            return result
        if decision.action not in {"long", "short"}:
            result["message"] = "Unsupported trade action."
            return result
        if current_side == "flat":
            initial_entry_price = decision.entry_price
            target_result = self.execute_position_target(
                target_side=decision.action,
                target_notional_usd=decision.suggested_notional_usd,
                requested_leverage=decision.requested_leverage,
                reason="entry_target_adjustment_from_flat",
                plan_name=plan_name,
            )
            target_result["decision"] = decision.to_dict()
            target_result["risk_plan"] = {
                "initial_entry_price": float(initial_entry_price or 0.0),
                "stop_loss_price": float(decision.stop_loss_price or 0.0),
            }
            return target_result
        initial_entry_price = position.get("mid_price")
        target_result = self.execute_position_target(
            target_side=decision.action,
            target_notional_usd=decision.suggested_notional_usd,
            requested_leverage=decision.requested_leverage,
            reason="entry_target_adjustment",
            plan_name=plan_name,
        )
        target_result["decision"] = decision.to_dict()
        target_result["risk_plan"] = {
            "initial_entry_price": float(initial_entry_price or 0.0),
            "stop_loss_price": float(decision.stop_loss_price or 0.0),
        }
        return target_result

    @_journaled("intent")
    def execute_management(
        self,
        decision: ManagementDecision,
        plan_name: Optional[str] = None,
        trigger_confidence_raw: Optional[float] = None,
        position_before: Optional[dict] = None,
        execution_mid_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        # SAFE-01: the decision's planned stop and entry go to the pre-trade guard.
        with bound_order_context(stop_price=decision.stop_loss_price, entry_price=decision.entry_price):
            return self._execute_management_decision(decision, plan_name, position_before, execution_mid_price)

    def _execute_management_decision(
        self,
        decision: ManagementDecision,
        plan_name: Optional[str],
        position_before: Optional[dict],
        execution_mid_price: Optional[float],
    ) -> Dict[str, Any]:
        snapshot = position_before if isinstance(position_before, dict) else self.reader.get_position_snapshot(self.symbol)
        current_side, _, current_notional = self._snapshot_side_notional(snapshot)
        result: Dict[str, Any] = {
            "mode": "live" if self.enabled else "dry_run",
            "symbol": self.symbol,
            "plan_name": plan_name,
            "position_before": snapshot,
            "decision": decision.to_dict(),
            "actions": [],
        }
        if decision.action == "no_change":
            leverage_update = self.apply_requested_leverage(int(decision.leverage or 0))
            if leverage_update:
                result["leverage_update"] = leverage_update
                result["message"] = "Leverage updated without changing position size."
            else:
                result["message"] = "No immediate management action."
            return result
        if decision.action in {"long", "short"}:
            target_result = self.execute_position_target(
                target_side=decision.action,
                target_notional_usd=decision.new_notional_usd,
                requested_leverage=decision.leverage,
                reason="management_target_adjustment_from_flat",
                plan_name=plan_name,
                position_before=snapshot,
                execution_mid_price=execution_mid_price,
            )
            target_result["decision"] = decision.to_dict()
            return target_result
        if current_side == "flat" and decision.action not in MANAGEMENT_EXPOSURE_ACTION_VALUES:
            result["message"] = "No open position to manage."
            return result
        if decision.action == "close":
            target_result = self.execute_position_target(
                target_side="flat",
                target_notional_usd=0.0,
                requested_leverage=0,
                reason="management_close",
                plan_name=plan_name,
                position_before=snapshot,
                execution_mid_price=execution_mid_price,
            )
            target_result["decision"] = decision.to_dict()
            return target_result
        if decision.action == "trim":
            target_notional = current_notional * max(0.0, 1.0 - float(decision.close_fraction or 0.0))
            target_result = self.execute_position_target(
                target_side=current_side,
                target_notional_usd=target_notional,
                requested_leverage=decision.leverage,
                reason="management_trim",
                plan_name=plan_name,
                position_before=snapshot,
                execution_mid_price=execution_mid_price,
            )
            target_result["decision"] = decision.to_dict()
            target_result["trim_close_fraction"] = float(decision.close_fraction or 0.0)
            return target_result
        if decision.action in {"add_to_long", "add_to_short"}:
            target_side = "long" if decision.action == "add_to_long" else "short"
            if current_side != target_side:
                result["message"] = f"Cannot {decision.action} without an existing {target_side} position."
                return result
            target_result = self.execute_position_target(
                target_side=target_side,
                target_notional_usd=decision.new_notional_usd,
                requested_leverage=decision.leverage,
                reason="management_add_on",
                plan_name=plan_name,
                position_before=snapshot,
                execution_mid_price=execution_mid_price,
            )
            target_result["decision"] = decision.to_dict()
            return target_result
        if decision.action in {"reverse_to_long", "reverse_to_short"}:
            target_side = "long" if decision.action == "reverse_to_long" else "short"
            target_result = self.execute_position_target(
                target_side=target_side,
                target_notional_usd=decision.new_notional_usd,
                requested_leverage=decision.leverage,
                reason="management_reverse",
                plan_name=plan_name,
                position_before=snapshot,
                execution_mid_price=execution_mid_price,
            )
            target_result["decision"] = decision.to_dict()
            return target_result
        result["message"] = "Unsupported management action."
        return result
