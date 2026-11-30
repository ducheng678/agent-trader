"""Executing risk-session exits the Risk Engine proposes: soft stop, basis profit lock, time decay, no follow-through."""

import time
from typing import Any, Optional

from market_agent.models import (
    PositionManagementPlan,
    RiskSession,
)
from market_agent.positions import snapshot_has_open_position
from market_agent.utils import safe_float


class RiskProfitActionsMixin:
    """Executing risk-session exits the Risk Engine proposes: soft stop, basis profit lock, time decay, no follow-through."""

    def _risk_executor_result_accepted(self, result: Any) -> bool:
        if isinstance(result, dict) and "accepted" in result:
            return bool(result.get("accepted"))
        if not isinstance(result, dict):
            return False
        if hasattr(self.executor, "_result_has_exchange_error") and self.executor._result_has_exchange_error(result):
            return False
        return bool(result.get("actions"))

    def _cancel_risk_session_resting_refs_for_keys(
        self,
        session: RiskSession,
        keys: set,
        *,
        reason: str,
    ) -> bool:
        target_keys = {str(item or "") for item in set(keys or set()) if str(item or "")}
        refs = [
            dict(item)
            for item in list(getattr(session, "resting_exit_orders", []) or [])
            if str(item.get("key", "") or "") in target_keys
        ]
        if not refs:
            return True
        reason_key = str(reason or "")
        if reason_key == "tp1_no_follow_through":
            event_prefix = "risk_session_tp1_no_follow_through"
        elif reason_key == "tp2_no_continuation":
            event_prefix = "risk_session_tp2_no_continuation"
        elif reason_key == "basis_profit_lock":
            event_prefix = "risk_session_basis_profit_lock"
        else:
            event_prefix = "risk_session_time_decay_take_profit"
        if not hasattr(self.executor, "cancel_reduce_only_tpsl_orders"):
            self._audit_event(
                f"{event_prefix}_cancel_skipped",
                {
                    "plan_name": session.plan_name,
                    "reason": "cancel_method_unavailable",
                    "keys": sorted(target_keys),
                },
            )
            return False
        cancel_result = self.executor.cancel_reduce_only_tpsl_orders(refs, plan_name=session.plan_name)
        accepted = self._risk_executor_result_accepted(cancel_result)
        self._audit_event(
            f"{event_prefix}_cancel",
            {
                "plan_name": session.plan_name,
                "reason": reason,
                "keys": sorted(target_keys),
                "result": cancel_result,
                "accepted": accepted,
            },
        )
        if not accepted:
            return False
        session.resting_exit_orders = [
            ref
            for ref in list(getattr(session, "resting_exit_orders", []) or [])
            if str(ref.get("key", "") or "") not in target_keys
        ]
        session.use_resting_exit_orders = bool(session.resting_exit_orders)
        return True

    def _maybe_execute_risk_session_basis_profit_lock(
        self,
        rs: RiskSession,
        snapshot: dict,
        *,
        price: Optional[float],
        now: float,
    ) -> Optional[str]:
        mark = safe_float(price, None)
        if mark is None or mark <= 0.0:
            return None
        candidate = self._risk_session_basis_profit_lock_candidate(rs, snapshot, price=mark, now=now)
        if candidate is None:
            return None

        action = str(candidate.get("action", "") or "")
        self._audit_event(
            "risk_session_basis_profit_lock",
            {
                "plan_name": rs.plan_name,
                "side": rs.side,
                "candidate": candidate,
                "position_before": snapshot,
            },
        )

        if action == "tighten_tail_stop":
            target_stop = max(0.0, float(candidate.get("target_trailing_soft_stop_price", 0.0) or 0.0))
            if target_stop <= 0.0:
                return None
            previous_stop = max(
                0.0,
                float(getattr(rs, "trailing_soft_stop_price", 0.0) or 0.0)
                or float(getattr(rs, "stop_loss_price", 0.0) or 0.0),
            )
            previous_locked_floor = max(0.0, float(getattr(rs, "locked_floor_price", 0.0) or 0.0))
            rs.trailing_soft_stop_price = target_stop
            rs.stop_loss_price = target_stop
            if str(getattr(rs, "side", "") or "") == "long":
                rs.locked_floor_price = max(previous_locked_floor, target_stop)
            elif str(getattr(rs, "side", "") or "") == "short":
                rs.locked_floor_price = (
                    min(previous_locked_floor, target_stop)
                    if previous_locked_floor > 0.0
                    else target_stop
                )
            rs.basis_profit_observation_active = False
            rs.basis_profit_observation_started_at = 0.0
            rs.basis_profit_observation_basis_start = 0.0
            if getattr(rs, "basis_profit_history", None) is not None:
                rs.basis_profit_history.clear()
            self._persist_risk_session_state()
            self._audit_event(
                "risk_session_basis_profit_lock_applied",
                {
                    "plan_name": rs.plan_name,
                    "action": action,
                    "candidate": candidate,
                    "previous_trailing_soft_stop_price": previous_stop,
                    "new_trailing_soft_stop_price": target_stop,
                    "previous_locked_floor_price": previous_locked_floor,
                    "new_locked_floor_price": float(getattr(rs, "locked_floor_price", 0.0) or 0.0),
                    "remaining_size_abs": abs(float(snapshot.get("size", 0.0) or 0.0)),
                    "position_after": snapshot,
                },
            )
            return "basis_profit_lock"

        if action != "take_profit_like_reduce":
            return None
        leg_key = str(candidate.get("leg_key", "") or "")
        if not leg_key:
            return None
        cancel_ok = self._cancel_risk_session_resting_refs_for_keys(
            rs,
            {leg_key},
            reason="basis_profit_lock",
        )
        if not cancel_ok:
            self._audit_event(
                "risk_session_basis_profit_lock_skipped",
                {
                    "plan_name": rs.plan_name,
                    "candidate": candidate,
                    "reason": "resting_tp_cancel_failed",
                },
            )
            return None

        close_size = float(candidate.get("close_size", 0.0) or 0.0)
        reduce_result = self.executor.reduce_position(
            rs.side,
            close_size,
            "basis_profit_lock",
            rs.plan_name,
            position_before=snapshot,
        )
        accepted = self._risk_executor_result_accepted(reduce_result)
        self._audit_event(
            "risk_session_basis_profit_lock_result",
            {
                "plan_name": rs.plan_name,
                "side": rs.side,
                "candidate": candidate,
                "result": reduce_result,
                "accepted": accepted,
            },
        )
        if not accepted:
            self._sync_risk_session_resting_orders(rs)
            self._persist_risk_session_state()
            return None

        refreshed_snapshot = self.reader.get_position_snapshot(self.symbol)
        before_abs = abs(float(snapshot.get("size", 0.0) or 0.0))
        after_abs = abs(float(refreshed_snapshot.get("size", 0.0) or 0.0))
        qty_tol = self._risk_session_order_qty_tolerance()
        position_delta_closed_abs = self._decimal_size_delta_abs(before_abs, after_abs)
        exchange_filled_abs = self._clamp_accounting_size_abs(
            self._extract_filled_size_from_execution_result(reduce_result),
            max_size=before_abs,
        )
        closed_abs = position_delta_closed_abs
        closed_size_source = "position_delta"
        if exchange_filled_abs > qty_tol:
            closed_abs = exchange_filled_abs
            closed_size_source = "exchange_fill"
            expected_after_abs = self._decimal_size_delta_abs(before_abs, closed_abs)
            if abs(after_abs - expected_after_abs) > qty_tol:
                after_abs = expected_after_abs
                refreshed_snapshot = dict(refreshed_snapshot)
                refreshed_snapshot["size"] = after_abs if rs.side == "long" else -after_abs
                refreshed_snapshot["side"] = rs.side if after_abs > qty_tol else "flat"
                self._audit_event(
                    "risk_session_basis_profit_lock_position_synthesized_from_fill",
                    {
                        "plan_name": rs.plan_name,
                        "candidate": candidate,
                        "exchange_filled_size_abs": exchange_filled_abs,
                        "position_delta_closed_size_abs": position_delta_closed_abs,
                        "position_before": snapshot,
                        "position_after": refreshed_snapshot,
                    },
                )
        if closed_abs <= qty_tol:
            fallback_closed_abs = min(before_abs, close_size)
            if fallback_closed_abs > qty_tol:
                closed_abs = fallback_closed_abs
                closed_size_source = "requested_size_fallback"
                after_abs = self._decimal_size_delta_abs(before_abs, closed_abs)
                refreshed_snapshot = dict(refreshed_snapshot)
                refreshed_snapshot["size"] = after_abs if rs.side == "long" else -after_abs
                refreshed_snapshot["side"] = rs.side if after_abs > qty_tol else "flat"
                self._audit_event(
                    "risk_session_basis_profit_lock_size_fallback",
                    {
                        "plan_name": rs.plan_name,
                        "candidate": candidate,
                        "position_before": snapshot,
                        "position_after": refreshed_snapshot,
                    },
                )

        if after_abs <= qty_tol or not snapshot_has_open_position(refreshed_snapshot):
            self._clear_position_basis_state(reason="basis_profit_lock_flat", position_snapshot=refreshed_snapshot)
            self._replace_risk_session(None)
            self._audit_event(
                "risk_session_basis_profit_lock_applied",
                {
                    "plan_name": rs.plan_name,
                    "action": action,
                    "closed_size_abs": before_abs,
                    "closed_size_source": closed_size_source,
                    "exchange_filled_size_abs": exchange_filled_abs,
                    "position_delta_closed_size_abs": position_delta_closed_abs,
                    "remaining_size_abs": 0.0,
                    "candidate": candidate,
                    "position_after": refreshed_snapshot,
                },
            )
            return "basis_profit_lock"
        if closed_abs <= qty_tol:
            self._audit_event(
                "risk_session_basis_profit_lock_no_size_change",
                {
                    "plan_name": rs.plan_name,
                    "candidate": candidate,
                    "position_before": snapshot,
                    "position_after": refreshed_snapshot,
                },
            )
            self._sync_risk_session_resting_orders(rs)
            self._persist_risk_session_state()
            return None

        rs.expected_size = float(refreshed_snapshot.get("size", 0.0) or 0.0)
        rs.baseline_size = rs.expected_size
        rs.side = str(refreshed_snapshot.get("side", rs.side) or rs.side)
        rs.prev_price = safe_float(refreshed_snapshot.get("mid_price"), mark) or mark
        tail_lock_adjustment = None
        if str(candidate.get("leg_name", "") or "") == "stage_tp2":
            tail_lock_adjustment = self._adjust_time_decay_tp2_tail_locked_floor(rs, candidate)
        completed_keys = self._apply_staged_exit_early_take_profit_trim(rs, closed_abs, now=now)
        rs.basis_profit_observation_active = False
        rs.basis_profit_observation_started_at = 0.0
        rs.basis_profit_observation_basis_start = 0.0
        if getattr(rs, "basis_profit_history", None) is not None:
            rs.basis_profit_history.clear()
        self._sync_risk_session_resting_orders(rs)
        self._persist_risk_session_state()
        self._log_risk_session_ready(rs, reason="basis_profit_lock", position_after=refreshed_snapshot)
        self._audit_event(
            "risk_session_basis_profit_lock_applied",
            {
                "plan_name": rs.plan_name,
                "action": action,
                "closed_size_abs": closed_abs,
                "closed_size_source": closed_size_source,
                "exchange_filled_size_abs": exchange_filled_abs,
                "position_delta_closed_size_abs": position_delta_closed_abs,
                "remaining_size_abs": after_abs,
                "completed_keys": completed_keys,
                "candidate": candidate,
                "tail_lock_adjustment": tail_lock_adjustment,
                "position_after": refreshed_snapshot,
            },
        )
        return "basis_profit_lock"

    def _maybe_execute_risk_session_time_decay_take_profit(
        self,
        rs: RiskSession,
        snapshot: dict,
        *,
        price: Optional[float],
        now: float,
    ) -> Optional[str]:
        mark = safe_float(price, None)
        if mark is None or mark <= 0.0:
            return None
        candidate = self._risk_session_time_decay_tp_candidate(rs, snapshot, price=mark, now=now)
        if candidate is None:
            return None
        leg_key = str(candidate.get("leg_key", "") or "")
        cancel_ok = self._cancel_risk_session_resting_refs_for_keys(
            rs,
            {leg_key},
            reason="time_decay_take_profit",
        )
        if not cancel_ok:
            self._audit_event(
                "risk_session_time_decay_take_profit_skipped",
                {
                    "plan_name": rs.plan_name,
                    "candidate": candidate,
                    "reason": "resting_tp_cancel_failed",
                },
            )
            return None

        close_size = float(candidate.get("close_size", 0.0) or 0.0)
        reduce_result = self.executor.reduce_position(
            rs.side,
            close_size,
            "time_decay_take_profit",
            rs.plan_name,
            position_before=snapshot,
        )
        accepted = self._risk_executor_result_accepted(reduce_result)
        self._audit_event(
            "risk_session_time_decay_take_profit",
            {
                "plan_name": rs.plan_name,
                "side": rs.side,
                "candidate": candidate,
                "result": reduce_result,
                "accepted": accepted,
            },
        )
        if not accepted:
            self._sync_risk_session_resting_orders(rs)
            self._persist_risk_session_state()
            return None

        refreshed_snapshot = self.reader.get_position_snapshot(self.symbol)
        before_abs = abs(float(snapshot.get("size", 0.0) or 0.0))
        after_abs = abs(float(refreshed_snapshot.get("size", 0.0) or 0.0))
        qty_tol = self._risk_session_order_qty_tolerance()
        position_delta_closed_abs = self._decimal_size_delta_abs(before_abs, after_abs)
        exchange_filled_abs = self._clamp_accounting_size_abs(
            self._extract_filled_size_from_execution_result(reduce_result),
            max_size=before_abs,
        )
        closed_abs = position_delta_closed_abs
        closed_size_source = "position_delta"
        if exchange_filled_abs > qty_tol:
            closed_abs = exchange_filled_abs
            closed_size_source = "exchange_fill"
            expected_after_abs = self._decimal_size_delta_abs(before_abs, closed_abs)
            if abs(after_abs - expected_after_abs) > qty_tol:
                after_abs = expected_after_abs
                refreshed_snapshot = dict(refreshed_snapshot)
                refreshed_snapshot["size"] = after_abs if rs.side == "long" else -after_abs
                refreshed_snapshot["side"] = rs.side if after_abs > qty_tol else "flat"
                self._audit_event(
                    "risk_session_time_decay_take_profit_position_synthesized_from_fill",
                    {
                        "plan_name": rs.plan_name,
                        "candidate": candidate,
                        "exchange_filled_size_abs": exchange_filled_abs,
                        "position_delta_closed_size_abs": position_delta_closed_abs,
                        "position_before": snapshot,
                        "position_after": refreshed_snapshot,
                    },
                )
        if closed_abs <= qty_tol:
            fallback_closed_abs = min(before_abs, close_size)
            if fallback_closed_abs > qty_tol:
                closed_abs = fallback_closed_abs
                closed_size_source = "requested_size_fallback"
                after_abs = self._decimal_size_delta_abs(before_abs, closed_abs)
                refreshed_snapshot = dict(refreshed_snapshot)
                refreshed_snapshot["size"] = after_abs if rs.side == "long" else -after_abs
                refreshed_snapshot["side"] = rs.side if after_abs > qty_tol else "flat"
                self._audit_event(
                    "risk_session_time_decay_take_profit_size_fallback",
                    {
                        "plan_name": rs.plan_name,
                        "candidate": candidate,
                        "position_before": snapshot,
                        "position_after": refreshed_snapshot,
                    },
                )
        if after_abs <= qty_tol or not snapshot_has_open_position(refreshed_snapshot):
            self._clear_position_basis_state(reason="time_decay_take_profit_flat", position_snapshot=refreshed_snapshot)
            self._replace_risk_session(None)
            return "take_profit_hit"
        if closed_abs <= qty_tol:
            self._audit_event(
                "risk_session_time_decay_take_profit_no_size_change",
                {
                    "plan_name": rs.plan_name,
                    "candidate": candidate,
                    "position_before": snapshot,
                    "position_after": refreshed_snapshot,
                },
            )
            self._sync_risk_session_resting_orders(rs)
            self._persist_risk_session_state()
            return None

        rs.expected_size = float(refreshed_snapshot.get("size", 0.0) or 0.0)
        rs.baseline_size = rs.expected_size
        rs.side = str(refreshed_snapshot.get("side", rs.side) or rs.side)
        rs.prev_price = safe_float(refreshed_snapshot.get("mid_price"), mark) or mark
        tail_lock_adjustment = None
        if str(candidate.get("leg_name", "") or "") == "stage_tp2":
            tail_lock_adjustment = self._adjust_time_decay_tp2_tail_locked_floor(rs, candidate)
        completed_keys = self._apply_staged_exit_early_take_profit_trim(rs, closed_abs, now=now)
        self._sync_risk_session_resting_orders(rs)
        self._persist_risk_session_state()
        self._log_risk_session_ready(rs, reason="time_decay_take_profit", position_after=refreshed_snapshot)
        self._audit_event(
            "risk_session_time_decay_take_profit_applied",
            {
                "plan_name": rs.plan_name,
                "closed_size_abs": closed_abs,
                "closed_size_source": closed_size_source,
                "exchange_filled_size_abs": exchange_filled_abs,
                "position_delta_closed_size_abs": position_delta_closed_abs,
                "remaining_size_abs": after_abs,
                "completed_keys": completed_keys,
                "candidate": candidate,
                "tail_lock_adjustment": tail_lock_adjustment,
            },
        )
        return "take_profit_hit"

    def _maybe_execute_risk_session_tp1_no_follow_through(
        self,
        rs: RiskSession,
        snapshot: dict,
        *,
        price: Optional[float],
        now: float,
    ) -> Optional[str]:
        mark = safe_float(price, None)
        if mark is None or mark <= 0.0:
            return None
        candidate = self._risk_session_tp1_no_follow_through_candidate(rs, snapshot, price=mark, now=now)
        if candidate is None:
            return None

        action = str(candidate.get("action", "") or "")
        close_size = float(candidate.get("close_size", 0.0) or 0.0)
        self._audit_event(
            "risk_session_tp1_no_follow_through",
            {
                "plan_name": rs.plan_name,
                "side": rs.side,
                "candidate": candidate,
                "position_before": snapshot,
            },
        )

        if action == "flatten":
            close_result = self.executor.close_position(
                rs.side,
                "tp1_no_follow_through",
                rs.plan_name,
                position_before=snapshot,
            )
        elif action == "trim":
            resting_keys = {
                str(ref.get("key", "") or "")
                for ref in list(getattr(rs, "resting_exit_orders", []) or [])
                if isinstance(ref, dict) and str(ref.get("key", "") or "")
            }
            cancel_ok = self._cancel_risk_session_resting_refs_for_keys(
                rs,
                resting_keys,
                reason="tp1_no_follow_through",
            )
            if not cancel_ok:
                self._audit_event(
                    "risk_session_tp1_no_follow_through_skipped",
                    {
                        "plan_name": rs.plan_name,
                        "candidate": candidate,
                        "reason": "resting_exit_cancel_failed",
                    },
                )
                return None
            close_result = self.executor.reduce_position(
                rs.side,
                close_size,
                "tp1_no_follow_through",
                rs.plan_name,
                position_before=snapshot,
            )
        else:
            return None

        accepted = self._risk_executor_result_accepted(close_result)
        self._audit_event(
            "risk_session_tp1_no_follow_through_result",
            {
                "plan_name": rs.plan_name,
                "side": rs.side,
                "candidate": candidate,
                "result": close_result,
                "accepted": accepted,
            },
        )
        if not accepted:
            self._sync_risk_session_resting_orders(rs)
            self._persist_risk_session_state()
            return None

        refreshed_snapshot = self.reader.get_position_snapshot(self.symbol)
        before_abs = abs(float(snapshot.get("size", 0.0) or 0.0))
        after_abs = abs(float(refreshed_snapshot.get("size", 0.0) or 0.0))
        qty_tol = self._risk_session_order_qty_tolerance()
        position_delta_closed_abs = self._decimal_size_delta_abs(before_abs, after_abs)
        exchange_filled_abs = self._clamp_accounting_size_abs(
            self._extract_filled_size_from_execution_result(close_result),
            max_size=before_abs,
        )
        closed_abs = position_delta_closed_abs
        closed_size_source = "position_delta"
        if exchange_filled_abs > qty_tol:
            closed_abs = exchange_filled_abs
            closed_size_source = "exchange_fill"
            expected_after_abs = self._decimal_size_delta_abs(before_abs, closed_abs)
            if abs(after_abs - expected_after_abs) > qty_tol:
                after_abs = expected_after_abs
                refreshed_snapshot = dict(refreshed_snapshot)
                refreshed_snapshot["size"] = after_abs if rs.side == "long" else -after_abs
                refreshed_snapshot["side"] = rs.side if after_abs > qty_tol else "flat"
                self._audit_event(
                    "risk_session_tp1_no_follow_through_position_synthesized_from_fill",
                    {
                        "plan_name": rs.plan_name,
                        "candidate": candidate,
                        "exchange_filled_size_abs": exchange_filled_abs,
                        "position_delta_closed_size_abs": position_delta_closed_abs,
                        "position_before": snapshot,
                        "position_after": refreshed_snapshot,
                    },
                )
        if closed_abs <= qty_tol and action == "trim":
            fallback_closed_abs = min(before_abs, close_size)
            if fallback_closed_abs > qty_tol:
                closed_abs = fallback_closed_abs
                closed_size_source = "requested_size_fallback"
                after_abs = self._decimal_size_delta_abs(before_abs, closed_abs)
                refreshed_snapshot = dict(refreshed_snapshot)
                refreshed_snapshot["size"] = after_abs if rs.side == "long" else -after_abs
                refreshed_snapshot["side"] = rs.side if after_abs > qty_tol else "flat"
                self._audit_event(
                    "risk_session_tp1_no_follow_through_size_fallback",
                    {
                        "plan_name": rs.plan_name,
                        "candidate": candidate,
                        "position_before": snapshot,
                        "position_after": refreshed_snapshot,
                    },
                )

        if after_abs <= qty_tol or not snapshot_has_open_position(refreshed_snapshot):
            self._clear_position_basis_state(reason="tp1_no_follow_through_flat", position_snapshot=refreshed_snapshot)
            self._replace_risk_session(None)
            self._audit_event(
                "risk_session_tp1_no_follow_through_applied",
                {
                    "plan_name": rs.plan_name,
                    "action": action,
                    "closed_size_abs": before_abs,
                    "closed_size_source": closed_size_source,
                    "exchange_filled_size_abs": exchange_filled_abs,
                    "position_delta_closed_size_abs": position_delta_closed_abs,
                    "remaining_size_abs": 0.0,
                    "position_size_before": before_abs,
                    "position_size_after": 0.0,
                    "initial_entry_price": float(getattr(rs, "initial_entry_price", 0.0) or 0.0),
                    "initial_sl_price": float(getattr(rs, "initial_stop_price", 0.0) or 0.0),
                    "initial_risk_price_distance": float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0),
                    "candidate": candidate,
                    "position_after": refreshed_snapshot,
                },
            )
            return "tp1_no_follow_through"

        if closed_abs <= qty_tol:
            self._audit_event(
                "risk_session_tp1_no_follow_through_no_size_change",
                {
                    "plan_name": rs.plan_name,
                    "candidate": candidate,
                    "position_before": snapshot,
                    "position_after": refreshed_snapshot,
                },
            )
            self._sync_risk_session_resting_orders(rs)
            self._persist_risk_session_state()
            return None

        rs.expected_size = float(refreshed_snapshot.get("size", 0.0) or 0.0)
        rs.baseline_size = rs.expected_size
        rs.side = str(refreshed_snapshot.get("side", rs.side) or rs.side)
        rs.prev_price = safe_float(refreshed_snapshot.get("mid_price"), mark) or mark
        rs.tp1_no_follow_through_applied = True
        if float(getattr(rs, "tp1_no_follow_through_at", 0.0) or 0.0) <= 0.0:
            rs.tp1_no_follow_through_at = float(now or time.time())
        self._retarget_staged_exit_size_basis_after_risk_reduce(rs, after_abs)

        tightened_stop = max(0.0, float(candidate.get("tightened_strategy_stop_price", 0.0) or 0.0))
        if tightened_stop > 0.0:
            self._set_stage_soft_hard_stop(
                rs,
                tightened_stop,
                name="stage_initial_stop",
                note="tp1_no_follow_through_tightened_soft_stop",
            )

        if isinstance(getattr(rs, "position_management", None), PositionManagementPlan):
            rs.position_management.action_decision.action = "no_change"
            rs.position_management.action_decision.close_fraction = 0.0
            rs.position_management.action_decision.entry_price = max(0.0, float(getattr(rs, "initial_entry_price", 0.0) or 0.0))
            rs.position_management.action_decision.stop_loss_price = max(0.0, float(getattr(rs, "stop_loss_price", 0.0) or 0.0))

        self._sync_risk_session_resting_orders(rs)
        self._persist_risk_session_state()
        self._log_risk_session_ready(rs, reason="tp1_no_follow_through", position_after=refreshed_snapshot)
        self._audit_event(
            "risk_session_tp1_no_follow_through_applied",
            {
                "plan_name": rs.plan_name,
                "action": action,
                "closed_size_abs": closed_abs,
                "closed_size_source": closed_size_source,
                "exchange_filled_size_abs": exchange_filled_abs,
                "position_delta_closed_size_abs": position_delta_closed_abs,
                "remaining_size_abs": after_abs,
                "tp1_no_follow_through_at": float(getattr(rs, "tp1_no_follow_through_at", 0.0) or 0.0),
                "tp1_hit_at": float(getattr(rs, "tp1_hit_at", 0.0) or 0.0),
                "position_size_before": before_abs,
                "position_size_after": after_abs,
                "initial_entry_price": float(getattr(rs, "initial_entry_price", 0.0) or 0.0),
                "initial_sl_price": float(getattr(rs, "initial_stop_price", 0.0) or 0.0),
                "initial_risk_price_distance": float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0),
                "active_soft_stop_price": float(getattr(rs, "active_soft_stop_price", 0.0) or 0.0),
                "candidate": candidate,
                "position_after": refreshed_snapshot,
            },
        )
        return "tp1_no_follow_through"

    def _maybe_execute_risk_session_tp2_no_continuation(
        self,
        rs: RiskSession,
        snapshot: dict,
        *,
        price: Optional[float],
        now: float,
    ) -> Optional[str]:
        mark = safe_float(price, None)
        if mark is None or mark <= 0.0:
            return None
        candidate = self._risk_session_tp2_no_continuation_candidate(rs, snapshot, price=mark, now=now)
        if candidate is None:
            return None

        action = str(candidate.get("action", "") or "")
        close_size = float(candidate.get("close_size", 0.0) or 0.0)
        self._audit_event(
            "risk_session_tp2_no_continuation",
            {
                "plan_name": rs.plan_name,
                "side": rs.side,
                "candidate": candidate,
                "position_before": snapshot,
            },
        )

        if action == "flatten":
            close_result = self.executor.close_position(
                rs.side,
                "tp2_no_continuation",
                rs.plan_name,
                position_before=snapshot,
            )
        elif action == "trim":
            resting_keys = {
                str(ref.get("key", "") or "")
                for ref in list(getattr(rs, "resting_exit_orders", []) or [])
                if isinstance(ref, dict) and str(ref.get("key", "") or "")
            }
            cancel_ok = self._cancel_risk_session_resting_refs_for_keys(
                rs,
                resting_keys,
                reason="tp2_no_continuation",
            )
            if not cancel_ok:
                self._audit_event(
                    "risk_session_tp2_no_continuation_skipped",
                    {
                        "plan_name": rs.plan_name,
                        "candidate": candidate,
                        "reason": "resting_exit_cancel_failed",
                    },
                )
                return None
            close_result = self.executor.reduce_position(
                rs.side,
                close_size,
                "tp2_no_continuation",
                rs.plan_name,
                position_before=snapshot,
            )
        else:
            return None

        accepted = self._risk_executor_result_accepted(close_result)
        self._audit_event(
            "risk_session_tp2_no_continuation_result",
            {
                "plan_name": rs.plan_name,
                "side": rs.side,
                "candidate": candidate,
                "result": close_result,
                "accepted": accepted,
            },
        )
        if not accepted:
            self._sync_risk_session_resting_orders(rs)
            self._persist_risk_session_state()
            return None

        refreshed_snapshot = self.reader.get_position_snapshot(self.symbol)
        before_abs = abs(float(snapshot.get("size", 0.0) or 0.0))
        after_abs = abs(float(refreshed_snapshot.get("size", 0.0) or 0.0))
        qty_tol = self._risk_session_order_qty_tolerance()
        position_delta_closed_abs = self._decimal_size_delta_abs(before_abs, after_abs)
        exchange_filled_abs = self._clamp_accounting_size_abs(
            self._extract_filled_size_from_execution_result(close_result),
            max_size=before_abs,
        )
        closed_abs = position_delta_closed_abs
        closed_size_source = "position_delta"
        if exchange_filled_abs > qty_tol:
            closed_abs = exchange_filled_abs
            closed_size_source = "exchange_fill"
            expected_after_abs = self._decimal_size_delta_abs(before_abs, closed_abs)
            if abs(after_abs - expected_after_abs) > qty_tol:
                after_abs = expected_after_abs
                refreshed_snapshot = dict(refreshed_snapshot)
                refreshed_snapshot["size"] = after_abs if rs.side == "long" else -after_abs
                refreshed_snapshot["side"] = rs.side if after_abs > qty_tol else "flat"
                self._audit_event(
                    "risk_session_tp2_no_continuation_position_synthesized_from_fill",
                    {
                        "plan_name": rs.plan_name,
                        "candidate": candidate,
                        "exchange_filled_size_abs": exchange_filled_abs,
                        "position_delta_closed_size_abs": position_delta_closed_abs,
                        "position_before": snapshot,
                        "position_after": refreshed_snapshot,
                    },
                )
        if closed_abs <= qty_tol and action == "trim":
            fallback_closed_abs = min(before_abs, close_size)
            if fallback_closed_abs > qty_tol:
                closed_abs = fallback_closed_abs
                closed_size_source = "requested_size_fallback"
                after_abs = self._decimal_size_delta_abs(before_abs, closed_abs)
                refreshed_snapshot = dict(refreshed_snapshot)
                refreshed_snapshot["size"] = after_abs if rs.side == "long" else -after_abs
                refreshed_snapshot["side"] = rs.side if after_abs > qty_tol else "flat"
                self._audit_event(
                    "risk_session_tp2_no_continuation_size_fallback",
                    {
                        "plan_name": rs.plan_name,
                        "candidate": candidate,
                        "position_before": snapshot,
                        "position_after": refreshed_snapshot,
                    },
                )

        if after_abs <= qty_tol or not snapshot_has_open_position(refreshed_snapshot):
            self._clear_position_basis_state(reason="tp2_no_continuation_flat", position_snapshot=refreshed_snapshot)
            self._replace_risk_session(None)
            self._audit_event(
                "risk_session_tp2_no_continuation_applied",
                {
                    "plan_name": rs.plan_name,
                    "action": action,
                    "closed_size_abs": before_abs,
                    "closed_size_source": closed_size_source,
                    "exchange_filled_size_abs": exchange_filled_abs,
                    "position_delta_closed_size_abs": position_delta_closed_abs,
                    "remaining_size_abs": 0.0,
                    "position_size_before": before_abs,
                    "position_size_after": 0.0,
                    "initial_entry_price": float(getattr(rs, "initial_entry_price", 0.0) or 0.0),
                    "initial_sl_price": float(getattr(rs, "initial_stop_price", 0.0) or 0.0),
                    "initial_risk_price_distance": float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0),
                    "candidate": candidate,
                    "position_after": refreshed_snapshot,
                },
            )
            return "tp2_no_continuation"

        if closed_abs <= qty_tol:
            self._audit_event(
                "risk_session_tp2_no_continuation_no_size_change",
                {
                    "plan_name": rs.plan_name,
                    "candidate": candidate,
                    "position_before": snapshot,
                    "position_after": refreshed_snapshot,
                },
            )
            self._sync_risk_session_resting_orders(rs)
            self._persist_risk_session_state()
            return None

        rs.expected_size = float(refreshed_snapshot.get("size", 0.0) or 0.0)
        rs.baseline_size = rs.expected_size
        rs.side = str(refreshed_snapshot.get("side", rs.side) or rs.side)
        rs.prev_price = safe_float(refreshed_snapshot.get("mid_price"), mark) or mark
        rs.tp2_no_continuation_applied = True
        self._retarget_staged_exit_size_basis_after_risk_reduce(rs, after_abs)

        tightened_stop = max(0.0, float(candidate.get("tightened_strategy_stop_price", 0.0) or 0.0))
        if tightened_stop > 0.0:
            rs.post_tp1_stop_price = tightened_stop
            self._set_stage_soft_hard_stop(
                rs,
                tightened_stop,
                name="stage_post_tp1_stop",
                note="tp2_no_continuation_tightened_soft_stop",
            )

        if isinstance(getattr(rs, "position_management", None), PositionManagementPlan):
            rs.position_management.action_decision.action = "no_change"
            rs.position_management.action_decision.close_fraction = 0.0
            rs.position_management.action_decision.entry_price = max(0.0, float(getattr(rs, "initial_entry_price", 0.0) or 0.0))
            rs.position_management.action_decision.stop_loss_price = max(0.0, float(getattr(rs, "stop_loss_price", 0.0) or 0.0))

        self._sync_risk_session_resting_orders(rs)
        self._persist_risk_session_state()
        self._log_risk_session_ready(rs, reason="tp2_no_continuation", position_after=refreshed_snapshot)
        self._audit_event(
            "risk_session_tp2_no_continuation_applied",
            {
                "plan_name": rs.plan_name,
                "action": action,
                "closed_size_abs": closed_abs,
                "closed_size_source": closed_size_source,
                "exchange_filled_size_abs": exchange_filled_abs,
                "position_delta_closed_size_abs": position_delta_closed_abs,
                "remaining_size_abs": after_abs,
                "position_size_before": before_abs,
                "position_size_after": after_abs,
                "initial_entry_price": float(getattr(rs, "initial_entry_price", 0.0) or 0.0),
                "initial_sl_price": float(getattr(rs, "initial_stop_price", 0.0) or 0.0),
                "initial_risk_price_distance": float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0),
                "active_soft_stop_price": float(getattr(rs, "active_soft_stop_price", 0.0) or 0.0),
                "candidate": candidate,
                "position_after": refreshed_snapshot,
            },
        )
        return "tp2_no_continuation"

    def _maybe_execute_risk_session_soft_stop(
        self,
        rs: RiskSession,
        snapshot: dict,
        *,
        price: Optional[float],
        now: float,
    ) -> Optional[str]:
        candidate = self._risk_session_soft_stop_candidate(rs, price=price, now=now)
        if candidate is None:
            return None
        close_result = self.executor.close_position(rs.side, "soft_stop", rs.plan_name, position_before=snapshot)
        accepted = self._risk_executor_result_accepted(close_result)
        self._audit_event(
            "risk_session_soft_stop_triggered",
            {
                "plan_name": rs.plan_name,
                "side": rs.side,
                "candidate": candidate,
                "position_before": snapshot,
                "result": close_result,
                "accepted": accepted,
            },
        )
        if not accepted:
            return None
        refreshed_snapshot = self.reader.get_position_snapshot(self.symbol)
        if snapshot_has_open_position(refreshed_snapshot):
            rs.expected_size = float(refreshed_snapshot.get("size", 0.0) or 0.0)
            rs.side = str(refreshed_snapshot.get("side", rs.side) or rs.side)
            rs.pending_fill_reconcile_since = now
            rs.soft_stop_breach_since = 0.0
            rs.soft_stop_last_breach_price = 0.0
            self._persist_risk_session_state()
        else:
            self._clear_position_basis_state(reason="soft_stop_flat", position_snapshot=refreshed_snapshot)
            self._replace_risk_session(None)
        return "soft_stop_hit"
