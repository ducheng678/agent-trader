"""Startup restore: rebuild the risk session from persisted state, recent fills and resting exchange orders."""

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from market_agent.models import (
    ManagementDecision,
    PositionManagementPlan,
    RiskSession,
)
from market_agent.positions import snapshot_has_open_position
from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import safe_float


class StartupRestoreMixin:
    """Startup restore: rebuild the risk session from persisted state, recent fills and resting exchange orders."""

    def _build_startup_post_tp1_risk_session(
        self,
        position_snapshot: dict,
        *,
        side: str,
        initial_entry_price: float,
        post_tp1_stop_price: float,
        tp2_order_ref: Dict[str, Any],
        staged_exit_params_override: Optional[Dict[str, Any]] = None,
    ) -> Optional[RiskSession]:
        symbol = canonicalize_execution_symbol(position_snapshot.get("symbol", "") or getattr(self, "symbol", "") or "")
        staged_exit_params = dict(staged_exit_params_override) if isinstance(staged_exit_params_override, dict) else (self._staged_exit_params_for_symbol(symbol) if hasattr(self, "_staged_exit_params_for_symbol") else {})
        post_tp1_multiple = float(staged_exit_params.get("post_tp1_stop_r_multiple", getattr(self, "risk_post_tp1_stop_r_multiple", -0.40)) or -0.40)
        if post_tp1_multiple == 0.0:
            return None
        risk_distance = abs(float(initial_entry_price - post_tp1_stop_price)) / abs(post_tp1_multiple)
        if risk_distance <= 0.0:
            return None
        initial_stop_price = self._price_from_r_multiple(side, initial_entry_price, risk_distance, -1.0)
        tp1_r_multiple = float(staged_exit_params.get("tp1_r_multiple", getattr(self, "risk_tp1_r_multiple", 1.0)) or 1.0)
        tp2_r_multiple = float(staged_exit_params.get("tp2_r_multiple", getattr(self, "risk_tp2_r_multiple", 2.0)) or 2.0)
        tp1_price = self._price_from_r_multiple(side, initial_entry_price, risk_distance, tp1_r_multiple)
        tp2_price = self._price_from_r_multiple(side, initial_entry_price, risk_distance, tp2_r_multiple)
        if not self._restore_price_matches(tp2_price, float(tp2_order_ref.get("trigger_price", 0.0) or 0.0)):
            return None
        tp1_fraction = min(max(0.0, float(staged_exit_params.get("tp1_close_fraction", getattr(self, "risk_tp1_close_fraction", 0.30)) or 0.0)), 1.0)
        tp2_fraction = min(max(0.0, float(staged_exit_params.get("tp2_close_fraction", getattr(self, "risk_tp2_close_fraction", 0.40)) or 0.0)), 1.0)
        remaining_size_abs = abs(float(position_snapshot.get("size", 0.0) or 0.0))
        initial_size_abs = remaining_size_abs / max(1.0 - tp1_fraction, 1e-12)
        tp2_ref_size = max(0.0, float(tp2_order_ref.get("close_size", 0.0) or 0.0))
        if tp2_ref_size > 0.0 and tp2_fraction > 0.0:
            initial_size_abs = max(initial_size_abs, tp2_ref_size / tp2_fraction)
        tp2_leg = self._build_single_exit_leg(
            side=side,
            trigger_price=tp2_price,
            exit_kind="take_profit",
            name="stage_tp2",
            note="staged_take_profit_tp2",
            close_fraction=tp2_fraction,
        )
        take_profit_legs = [tp2_leg] if tp2_leg is not None else []
        if not take_profit_legs:
            return None
        risk_plan = PositionManagementPlan(
            execute_now=False,
            action_decision=ManagementDecision(
                action="no_change",
                close_fraction=0.0,
                new_notional_usd=max(0.0, float(position_snapshot.get("notional_usd", 0.0) or 0.0)),
                entry_price=max(0.0, float(initial_entry_price or 0.0)),
                stop_loss_price=post_tp1_stop_price,
                planned_max_loss_usd=0.0,
                leverage=max(0, int(position_snapshot.get("leverage", 0) or 0)),
                margin_basis_usd=max(0.0, float(position_snapshot.get("margin_used", 0.0) or 0.0)),
            ),
            scenario=None,
        )
        session = RiskSession(
            plan_name="startup_exchange_restore",
            side=side,
            stop_loss_price=post_tp1_stop_price,
            start_time=time.time(),
            baseline_size=float(position_snapshot.get("size", 0.0) or 0.0),
            position_management=risk_plan,
            expected_size=float(position_snapshot.get("size", 0.0) or 0.0),
            initial_size_abs=initial_size_abs,
            take_profit_legs=list(take_profit_legs),
            stop_loss_legs=[],
            runtimes={},
            history_seconds=float(getattr(self, "price_history_seconds", 1800) or 1800),
            executed_leg_names={"take_profit::stage_tp1"},
            take_profit_legs_scale_from_initial_size=True,
            staged_exit_enabled=True,
            staged_exit_size_basis_abs=initial_size_abs,
            tp1_completed_size_abs=self._align_risk_exit_size_to_precision(initial_size_abs * tp1_fraction, symbol),
            initial_entry_price=initial_entry_price,
            initial_stop_price=initial_stop_price,
            initial_risk_price_distance=risk_distance,
            tp1_price=tp1_price,
            tp2_price=tp2_price,
            tp1_hit=True,
            tp2_hit=False,
            tp1_hit_at=max(0.0, float(int(safe_float(tp2_order_ref.get("created_time_ms"), 0.0) or 0) / 1000.0)),
            active_soft_stop_price=post_tp1_stop_price,
            active_hard_stop_price=0.0,
            post_tp1_stop_price=post_tp1_stop_price,
            locked_floor_price=self._price_from_r_multiple(
                side,
                initial_entry_price,
                risk_distance,
                float(staged_exit_params.get("post_tp2_locked_r_multiple", getattr(self, "risk_post_tp2_locked_r_multiple", 1.0)) or 1.0),
            ),
            trailing_timeframe=str(getattr(self, "risk_trailing_timeframe", "15m") or "15m"),
            trailing_atr_period=int(getattr(self, "risk_trailing_atr_period", 14) or 14),
            trailing_atr_lookback_bars=int(getattr(self, "risk_trailing_atr_lookback_bars", 200) or 200),
            trailing_soft_atr_mult=float(staged_exit_params.get("trailing_soft_atr_multiple", getattr(self, "risk_trailing_soft_atr_multiple", 2.5)) or 2.5),
            trailing_hard_atr_mult=float(staged_exit_params.get("trailing_hard_atr_multiple", getattr(self, "risk_trailing_hard_atr_multiple", 3.5)) or 3.5),
        )
        self._normalize_risk_session_size_state(session)
        return session

    def _build_startup_tail_risk_session(
        self,
        position_snapshot: dict,
        *,
        side: str,
        initial_entry_price: float,
        hard_stop_price: float,
        staged_exit_params_override: Optional[Dict[str, Any]] = None,
    ) -> Optional[RiskSession]:
        symbol = canonicalize_execution_symbol(position_snapshot.get("symbol", "") or getattr(self, "symbol", "") or "")
        staged_exit_params = dict(staged_exit_params_override) if isinstance(staged_exit_params_override, dict) else (self._staged_exit_params_for_symbol(symbol) if hasattr(self, "_staged_exit_params_for_symbol") else {})
        risk_plan = PositionManagementPlan(
            execute_now=False,
            action_decision=ManagementDecision(
                action="no_change",
                close_fraction=0.0,
                new_notional_usd=max(0.0, float(position_snapshot.get("notional_usd", 0.0) or 0.0)),
                entry_price=max(0.0, float(initial_entry_price or 0.0)),
                stop_loss_price=hard_stop_price,
                planned_max_loss_usd=0.0,
                leverage=max(0, int(position_snapshot.get("leverage", 0) or 0)),
                margin_basis_usd=max(0.0, float(position_snapshot.get("margin_used", 0.0) or 0.0)),
            ),
            scenario=None,
        )
        baseline_size = float(position_snapshot.get("size", 0.0) or 0.0)
        return RiskSession(
            plan_name="startup_exchange_restore",
            side=side,
            stop_loss_price=hard_stop_price,
            start_time=time.time(),
            baseline_size=baseline_size,
            position_management=risk_plan,
            expected_size=baseline_size,
            initial_size_abs=abs(baseline_size),
            take_profit_legs=[],
            stop_loss_legs=[],
            runtimes={},
            history_seconds=float(getattr(self, "price_history_seconds", 1800) or 1800),
            take_profit_legs_scale_from_initial_size=True,
            staged_exit_enabled=True,
            staged_exit_size_basis_abs=abs(baseline_size),
            initial_entry_price=initial_entry_price,
            initial_stop_price=hard_stop_price,
            initial_risk_price_distance=abs(float(initial_entry_price - hard_stop_price)),
            tp1_hit=True,
            tp2_hit=True,
            locked_floor_price=hard_stop_price,
            trailing_soft_stop_price=hard_stop_price,
            trailing_hard_stop_price=0.0,
            trailing_timeframe=str(getattr(self, "risk_trailing_timeframe", "15m") or "15m"),
            trailing_atr_period=int(getattr(self, "risk_trailing_atr_period", 14) or 14),
            trailing_atr_lookback_bars=int(getattr(self, "risk_trailing_atr_lookback_bars", 200) or 200),
            trailing_soft_atr_mult=float(staged_exit_params.get("trailing_soft_atr_multiple", getattr(self, "risk_trailing_soft_atr_multiple", 2.5)) or 2.5),
            trailing_hard_atr_mult=float(staged_exit_params.get("trailing_hard_atr_multiple", getattr(self, "risk_trailing_hard_atr_multiple", 3.5)) or 3.5),
        )

    @staticmethod
    def _startup_restore_fill_time_ms(fill: Dict[str, Any]) -> int:
        return int(safe_float((fill or {}).get("time"), 0.0) or 0.0)

    @staticmethod
    def _startup_restore_ms_to_utc_datetime(value_ms: Any) -> Optional[datetime]:
        value = int(safe_float(value_ms, 0.0) or 0)
        if value <= 0:
            return None
        try:
            return datetime.fromtimestamp(value / 1000.0, tz=timezone.utc)
        except Exception:
            return None

    @staticmethod
    def _startup_restore_order_refs_time_ms(order_refs: List[Dict[str, Any]]) -> int:
        values = [
            int(safe_float((item or {}).get("created_time_ms"), 0.0) or 0)
            for item in list(order_refs or [])
            if int(safe_float((item or {}).get("created_time_ms"), 0.0) or 0) > 0
        ]
        return min(values) if values else 0

    @staticmethod
    def _startup_restore_fill_price(fill: Dict[str, Any]) -> float:
        for key in ("px", "price", "avgPx", "avg_px", "average_price"):
            value = safe_float((fill or {}).get(key), 0.0)
            if value and value > 0.0:
                return float(value)
        return 0.0

    @staticmethod
    def _startup_restore_fill_reduce_only_hint(fill: Dict[str, Any]) -> bool:
        if bool((fill or {}).get("reduceOnly", False) or (fill or {}).get("reduce_only", False)):
            return True
        text = " ".join(
            str((fill or {}).get(key, "") or "")
            for key in ("dir", "side", "crossed", "feeToken")
        ).lower()
        if "close" in text or "reduce" in text:
            return True
        return False

    @staticmethod
    def _startup_restore_state_time_seconds(state_payload: Optional[dict]) -> float:
        payload = state_payload if isinstance(state_payload, dict) else {}
        updated_at_ms = int(safe_float(payload.get("updated_at_ms"), 0.0) or 0)
        if updated_at_ms > 0:
            return updated_at_ms / 1000.0
        updated_at = str(payload.get("updated_at", "") or "").strip()
        if updated_at:
            try:
                parsed = datetime.fromisoformat(updated_at.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                return parsed.timestamp()
            except Exception:
                return 0.0
        return 0.0

    def _startup_restore_latest_reduction_fill_seconds(self, fills: List[Dict[str, Any]]) -> float:
        values = [
            self._startup_restore_fill_time_ms(fill) / 1000.0
            for fill in list(fills or [])
            if isinstance(fill, dict)
            and self._startup_restore_fill_reduce_only_hint(fill)
            and self._startup_restore_fill_time_ms(fill) > 0
        ]
        return max(values) if values else 0.0

    def _startup_restore_active_tp_order_seconds(self, session: RiskSession, exchange_order_refs: List[Dict[str, Any]], leg_name: str) -> float:
        price = float(getattr(session, f"{leg_name.replace('stage_', '')}_price", 0.0) or 0.0)
        if price <= 0.0:
            for spec in self._iter_risk_session_exit_order_specs(session):
                if str(spec.get("name", "") or "") == leg_name:
                    price = float(spec.get("trigger_price", 0.0) or 0.0)
                    break
        values = [
            int(safe_float((ref or {}).get("created_time_ms"), 0.0) or 0) / 1000.0
            for ref in list(exchange_order_refs or [])
            if isinstance(ref, dict)
            and str(ref.get("leg_type", "") or "") == "take_profit"
            and self._restore_price_matches(price, float(ref.get("trigger_price", 0.0) or 0.0))
            and int(safe_float(ref.get("created_time_ms"), 0.0) or 0) > 0
        ]
        return min(values) if values else 0.0

    def _startup_restore_tp1_completed_at_seconds(
        self,
        session: RiskSession,
        exchange_order_refs: List[Dict[str, Any]],
        recent_fills: List[Dict[str, Any]],
        state_payload: Optional[dict],
        now: float,
    ) -> Tuple[float, str]:
        existing = float(getattr(session, "tp1_hit_at", 0.0) or 0.0)
        if existing > 0.0:
            return existing, "persisted_tp1_hit_at"
        reduction_fill_seconds = self._startup_restore_latest_reduction_fill_seconds(recent_fills)
        if reduction_fill_seconds > 0.0:
            return reduction_fill_seconds, "recent_reduction_fill"
        tp2_order_seconds = self._startup_restore_active_tp_order_seconds(session, exchange_order_refs, "stage_tp2")
        if tp2_order_seconds > 0.0:
            return tp2_order_seconds, "active_tp2_order_created_time"
        state_seconds = self._startup_restore_state_time_seconds(state_payload)
        if state_seconds > 0.0:
            return state_seconds, "persisted_state_updated_at"
        return float(now or time.time()), "startup_now_fallback"

    def _startup_restore_open_take_profit_ref_for_leg(
        self,
        session: RiskSession,
        exchange_order_refs: List[Dict[str, Any]],
        leg_name: str,
    ) -> Optional[Dict[str, Any]]:
        price_attr = "tp1_price" if leg_name == "stage_tp1" else "tp2_price"
        price = float(getattr(session, price_attr, 0.0) or 0.0)
        if price <= 0.0:
            for spec in self._iter_risk_session_exit_order_specs(session):
                if str(spec.get("name", "") or "") == leg_name:
                    price = float(spec.get("trigger_price", 0.0) or 0.0)
                    break
        if price <= 0.0:
            return None
        matches = [
            dict(ref)
            for ref in list(exchange_order_refs or [])
            if isinstance(ref, dict)
            and str(ref.get("leg_type", "") or "") == "take_profit"
            and self._restore_price_matches(price, float(ref.get("trigger_price", 0.0) or 0.0))
        ]
        if not matches:
            return None
        return min(matches, key=lambda item: abs(float(item.get("close_size", 0.0) or 0.0)))

    def _startup_restore_reconcile_staged_progress(
        self,
        session: RiskSession,
        position_snapshot: dict,
        exchange_order_refs: List[Dict[str, Any]],
        completed_keys: set,
        recent_fills: List[Dict[str, Any]],
        state_payload: Optional[dict],
        now: float,
    ) -> Tuple[set, float]:
        completed = set(completed_keys or set())
        if not bool(getattr(session, "staged_exit_enabled", False)):
            return completed, float(now or time.time())
        initial_size_abs = abs(float(getattr(session, "staged_exit_size_basis_abs", 0.0) or getattr(session, "initial_size_abs", 0.0) or 0.0))
        current_size_abs = abs(float(position_snapshot.get("size", 0.0) or 0.0))
        if initial_size_abs <= 0.0:
            return completed, float(now or time.time())
        qty_tol = max(self._risk_session_order_qty_tolerance(), initial_size_abs * 0.01)
        total_closed_abs = max(0.0, initial_size_abs - current_size_abs)
        tp1_target = self._staged_tp_target_size_abs(session, "stage_tp1")
        tp2_target = self._staged_tp_target_size_abs(session, "stage_tp2")
        original = {
            "tp1_completed_size_abs": float(getattr(session, "tp1_completed_size_abs", 0.0) or 0.0),
            "tp2_completed_size_abs": float(getattr(session, "tp2_completed_size_abs", 0.0) or 0.0),
            "tp1_hit": bool(getattr(session, "tp1_hit", False)),
            "tp2_hit": bool(getattr(session, "tp2_hit", False)),
            "tp1_hit_at": float(getattr(session, "tp1_hit_at", 0.0) or 0.0),
        }

        def completed_from_open_order(leg_name: str, target_size: float) -> Optional[float]:
            ref = self._startup_restore_open_take_profit_ref_for_leg(session, exchange_order_refs, leg_name)
            if ref is None or target_size <= 0.0:
                return None
            open_size = max(0.0, float(ref.get("close_size", 0.0) or 0.0))
            return self._align_risk_close_size_for_session(
                session,
                max(0.0, min(target_size, target_size - open_size)),
                max_size=target_size,
            )

        tp1_completed = max(0.0, float(getattr(session, "tp1_completed_size_abs", 0.0) or 0.0))
        open_tp1_completed = completed_from_open_order("stage_tp1", tp1_target)
        if open_tp1_completed is not None:
            tp1_completed = max(tp1_completed, open_tp1_completed)
        elif tp1_target > 0.0:
            if bool(getattr(session, "tp1_hit", False)) or "take_profit::stage_tp1" in completed or total_closed_abs >= tp1_target - qty_tol:
                tp1_completed = max(tp1_completed, tp1_target)
            else:
                tp1_completed = max(tp1_completed, min(tp1_target, total_closed_abs))
        tp1_completed = self._align_risk_close_size_for_session(session, max(0.0, min(tp1_target, tp1_completed)), max_size=tp1_target) if tp1_target > 0.0 else 0.0
        if tp1_target > 0.0 and tp1_completed >= tp1_target - qty_tol:
            completed.add("take_profit::stage_tp1")

        tp2_completed = max(0.0, float(getattr(session, "tp2_completed_size_abs", 0.0) or 0.0))
        open_tp2_completed = completed_from_open_order("stage_tp2", tp2_target)
        if open_tp2_completed is not None:
            tp2_completed = max(tp2_completed, open_tp2_completed)
        elif tp2_target > 0.0:
            if bool(getattr(session, "tp2_hit", False)) or "take_profit::stage_tp2" in completed or total_closed_abs >= tp1_target + tp2_target - qty_tol:
                tp2_completed = max(tp2_completed, tp2_target)
            elif "take_profit::stage_tp1" in completed or tp1_completed >= tp1_target - qty_tol:
                tp2_completed = max(tp2_completed, min(tp2_target, max(0.0, total_closed_abs - tp1_target)))
        tp2_completed = self._align_risk_close_size_for_session(session, max(0.0, min(tp2_target, tp2_completed)), max_size=tp2_target) if tp2_target > 0.0 else 0.0
        if tp2_target > 0.0 and tp2_completed >= tp2_target - qty_tol:
            completed.add("take_profit::stage_tp2")

        session.tp1_completed_size_abs = tp1_completed
        session.tp2_completed_size_abs = tp2_completed
        tp1_completed_at, tp1_completed_at_source = self._startup_restore_tp1_completed_at_seconds(
            session,
            exchange_order_refs,
            recent_fills,
            state_payload,
            now,
        )
        if "take_profit::stage_tp1" in completed and float(getattr(session, "tp1_hit_at", 0.0) or 0.0) <= 0.0:
            session.tp1_hit_at = tp1_completed_at

        changed = (
            abs(original["tp1_completed_size_abs"] - float(getattr(session, "tp1_completed_size_abs", 0.0) or 0.0)) > qty_tol
            or abs(original["tp2_completed_size_abs"] - float(getattr(session, "tp2_completed_size_abs", 0.0) or 0.0)) > qty_tol
            or original["tp1_hit_at"] != float(getattr(session, "tp1_hit_at", 0.0) or 0.0)
            or ("take_profit::stage_tp1" in completed and not original["tp1_hit"])
            or ("take_profit::stage_tp2" in completed and not original["tp2_hit"])
        )
        if changed:
            self._audit_event(
                "startup_live_tpsl_restore_staged_progress_reconciled",
                {
                    "completed_keys": sorted(completed),
                    "tp1_completed_size_abs": float(getattr(session, "tp1_completed_size_abs", 0.0) or 0.0),
                    "tp2_completed_size_abs": float(getattr(session, "tp2_completed_size_abs", 0.0) or 0.0),
                    "tp1_hit_at": float(getattr(session, "tp1_hit_at", 0.0) or 0.0),
                    "tp1_completed_at_source": tp1_completed_at_source if "take_profit::stage_tp1" in completed else "",
                    "initial_size_abs": initial_size_abs,
                    "current_size_abs": current_size_abs,
                    "total_closed_abs": total_closed_abs,
                    "exchange_order_refs": exchange_order_refs,
                    "position_snapshot": position_snapshot,
                },
            )
        apply_time = tp1_completed_at if "take_profit::stage_tp1" in completed else float(now or time.time())
        return completed, apply_time

    def _startup_restore_recent_user_fills(
        self,
        state_payload: Optional[dict],
        now: float,
        position_snapshot: Optional[dict] = None,
    ) -> List[Dict[str, Any]]:
        if not hasattr(self.reader, "get_user_fills_by_time"):
            return []
        address = str(getattr(self, "user_fills_address", "") or getattr(self.reader, "account_address", "") or "").strip()
        if not address:
            return []
        payload = state_payload if isinstance(state_payload, dict) else {}
        updated_at_ms = int(safe_float(payload.get("updated_at_ms"), 0.0) or 0.0)
        base_lookback = max(float(getattr(self, "user_fills_backfill_lookback_seconds", 120.0) or 120.0), 1.0)
        restore_lookback = max(float(getattr(self, "risk_session_restore_fill_lookback_seconds", 21600.0) or 21600.0), base_lookback)
        grace_ms = int(max(float(getattr(self, "user_fills_reconcile_grace_seconds", 3.0) or 3.0), 0.0) * 1000)
        end_ms = int(now * 1000)
        start_ms = max(0, (updated_at_ms - grace_ms) if updated_at_ms > 0 else (end_ms - int(restore_lookback * 1000)))
        try:
            fills = [
                dict(item)
                for item in list(self.reader.get_user_fills_by_time(address, start_ms, end_ms, aggregate_by_time=False) or [])
                if isinstance(item, dict)
            ]
        except Exception as exc:
            self._audit_event(
                "startup_live_tpsl_restore_fills_backfill_failed",
                {"start_time_ms": start_ms, "end_time_ms": end_ms, "error": str(exc)},
            )
            return []
        symbol = canonicalize_execution_symbol((position_snapshot or {}).get("symbol", "") or getattr(self, "symbol", "") or "")
        if not symbol:
            return sorted(fills, key=self._startup_restore_fill_time_ms)
        return sorted(
            [
                fill
                for fill in fills
                if not canonicalize_execution_symbol(fill.get("coin", "") or "") or canonicalize_execution_symbol(fill.get("coin", "") or "") == symbol
            ],
            key=self._startup_restore_fill_time_ms,
        )

    def _startup_restore_open_order_keys(self, session: RiskSession, exchange_order_refs: List[Dict[str, Any]]) -> set:
        open_keys: set = set()
        saved_refs = [dict(item) for item in list(getattr(session, "resting_exit_orders", []) or []) if isinstance(item, dict)]
        for exchange_ref in list(exchange_order_refs or []):
            for saved_ref in saved_refs:
                if self._order_ref_identity_matches(exchange_ref, saved_ref):
                    key = str(saved_ref.get("key", "") or "")
                    if key:
                        open_keys.add(key)
                    break
        if open_keys:
            return open_keys
        desired_specs = self._iter_risk_session_exit_order_specs(session)
        for exchange_ref in list(exchange_order_refs or []):
            for saved_ref in saved_refs + desired_specs:
                if str(exchange_ref.get("tpsl", "") or "") != str(saved_ref.get("tpsl", "") or ""):
                    continue
                if self._restore_price_matches(float(saved_ref.get("trigger_price", 0.0) or 0.0), float(exchange_ref.get("trigger_price", 0.0) or 0.0)):
                    key = str(saved_ref.get("key", "") or "")
                    if key:
                        open_keys.add(key)
                    break
        return open_keys

    def _startup_restore_key_for_fill(self, session: RiskSession, fill: Dict[str, Any]) -> Tuple[str, float]:
        saved_refs = [dict(item) for item in list(getattr(session, "resting_exit_orders", []) or []) if isinstance(item, dict)]
        for ref in saved_refs:
            if self._order_ref_identity_matches(fill, ref):
                return str(ref.get("key", "") or ""), self._align_risk_close_size_for_session(session, abs(float(ref.get("close_size", 0.0) or 0.0)))
        fill_price = self._startup_restore_fill_price(fill)
        if fill_price <= 0.0:
            return "", 0.0
        for spec in self._iter_risk_session_exit_order_specs(session):
            if self._restore_price_matches(float(spec.get("trigger_price", 0.0) or 0.0), fill_price):
                return str(spec.get("key", "") or ""), abs(float(spec.get("close_size", 0.0) or 0.0))
        return "", 0.0

    def _startup_restore_completed_keys_from_fills(self, session: RiskSession, fills: List[Dict[str, Any]]) -> set:
        completed: set = set()
        fill_sizes_by_key: Dict[str, float] = {}
        for fill in sorted(list(fills or []), key=self._startup_restore_fill_time_ms):
            if not isinstance(fill, dict):
                continue
            key, close_size = self._startup_restore_key_for_fill(session, fill)
            if not key:
                continue
            fill_size = abs(float(safe_float(fill.get("sz"), 0.0) or 0.0))
            if fill_size <= 0.0:
                continue
            fill_sizes_by_key[key] = fill_sizes_by_key.get(key, 0.0) + fill_size
            if close_size <= 0.0 or fill_sizes_by_key[key] + self._risk_session_order_qty_tolerance() >= close_size:
                completed.add(key)
        return completed

    def _startup_restore_infer_completed_keys(
        self,
        session: RiskSession,
        position_snapshot: dict,
        exchange_order_refs: List[Dict[str, Any]],
        fill_completed_keys: set,
    ) -> set:
        completed = set(fill_completed_keys or set())
        current_size_abs = abs(float(position_snapshot.get("size", 0.0) or 0.0))
        initial_size_abs = abs(float(getattr(session, "initial_size_abs", 0.0) or getattr(session, "staged_exit_size_basis_abs", 0.0) or 0.0))
        qty_tol = max(self._risk_session_order_qty_tolerance(), initial_size_abs * 0.01)
        open_keys = self._startup_restore_open_order_keys(session, exchange_order_refs)
        tp1_key = "take_profit::stage_tp1"
        tp2_key = "take_profit::stage_tp2"
        stop_keys = {
            str(ref.get("key", "") or "")
            for ref in list(getattr(session, "resting_exit_orders", []) or [])
            if str(ref.get("leg_type", "") or "") == "stop_loss"
        }
        if current_size_abs <= qty_tol:
            completed.update(stop_keys or {"stop_loss::stage_initial_stop", "stop_loss::stage_post_tp1_stop", "stop_loss::stage_tail_hard_stop"})
            return completed
        tp1_target = self._staged_tp_target_size_abs(session, "stage_tp1")
        tp2_target = self._staged_tp_target_size_abs(session, "stage_tp2")
        if tp1_key not in open_keys and initial_size_abs > 0.0 and tp1_target > 0.0:
            if current_size_abs <= initial_size_abs - tp1_target + qty_tol:
                completed.add(tp1_key)
        if tp2_key not in open_keys and initial_size_abs > 0.0 and tp2_target > 0.0:
            if current_size_abs <= initial_size_abs - tp1_target - tp2_target + qty_tol:
                completed.add(tp1_key)
                completed.add(tp2_key)
        return completed

    def _startup_restore_apply_completed_keys(self, session: RiskSession, completed_keys: set, position_snapshot: dict, now: float) -> Optional[RiskSession]:
        stop_completed = [key for key in set(completed_keys or set()) if str(key).startswith("stop_loss::")]
        if stop_completed:
            return None
        ordered_keys = []
        if "take_profit::stage_tp1" in completed_keys:
            ordered_keys.append("take_profit::stage_tp1")
        if "take_profit::stage_tp2" in completed_keys:
            ordered_keys.append("take_profit::stage_tp2")
        if ordered_keys:
            self._update_staged_risk_session_after_completed_keys(session, ordered_keys, now=now)
            session.executed_leg_names.update(ordered_keys)
        session.expected_size = float(position_snapshot.get("size", 0.0) or 0.0)
        session.baseline_size = float(position_snapshot.get("size", 0.0) or 0.0)
        session.side = str(position_snapshot.get("side", session.side) or session.side)
        return session

    def _restore_risk_session_from_persisted_state(self, position_snapshot: dict) -> Optional[RiskSession]:
        state_payload = self._load_risk_session_state_payload()
        if not state_payload:
            return None
        now = time.time()
        session = self._risk_session_from_state_payload(state_payload, position_snapshot)
        if session is None:
            if snapshot_has_open_position(position_snapshot):
                self._record_position_mismatch(
                    "startup_persisted_state_disagrees_with_exchange_position",
                    symbol=str(position_snapshot.get("symbol", "") or ""),
                    local={"symbol": state_payload.get("symbol"), "side": state_payload.get("side")},
                    exchange={"symbol": position_snapshot.get("symbol"), "side": position_snapshot.get("side")},
                )
            return None
        symbol = canonicalize_execution_symbol(position_snapshot.get("symbol", "") or getattr(self, "symbol", "") or "")
        exchange_order_refs, _, _, _ = self._exchange_reduce_only_order_refs_from_snapshot(
            position_snapshot,
            entry_price=float(getattr(session, "initial_entry_price", 0.0) or 0.0),
        )
        recent_fills = self._startup_restore_recent_user_fills(state_payload, now, position_snapshot)
        fill_completed_keys = self._startup_restore_completed_keys_from_fills(session, recent_fills)
        completed_keys = self._startup_restore_infer_completed_keys(session, position_snapshot, exchange_order_refs, fill_completed_keys)
        completed_keys, apply_time = self._startup_restore_reconcile_staged_progress(
            session,
            position_snapshot,
            exchange_order_refs,
            completed_keys,
            recent_fills,
            state_payload,
            now,
        )
        restored_session = self._startup_restore_apply_completed_keys(session, completed_keys, position_snapshot, apply_time)
        if restored_session is None:
            self._clear_risk_session_state()
            self._audit_event(
                "startup_live_tpsl_restore_state_cleared",
                {
                    "reason": "stop_loss_completed_or_position_flat",
                    "completed_keys": sorted(completed_keys),
                    "position_snapshot": position_snapshot,
                },
            )
            return None
        finalized = self._finalize_restored_risk_session_order_refs(restored_session, exchange_order_refs, symbol, allow_resync=True)
        if finalized is not None:
            return finalized
        subset = self._match_exchange_order_refs_subset_to_risk_session_specs(restored_session, exchange_order_refs, symbol, check_sizes=False)
        if subset is not None:
            restored_session.resting_exit_orders = [dict(item) for item in list(exchange_order_refs or []) if isinstance(item, dict)]
            restored_session.use_resting_exit_orders = bool(restored_session.resting_exit_orders)
            setattr(restored_session, "_startup_restore_needs_order_resync", True)
            return restored_session
        open_keys = self._startup_restore_open_order_keys(session, exchange_order_refs)
        if completed_keys and (open_keys or not exchange_order_refs):
            restored_session.resting_exit_orders = [dict(item) for item in list(exchange_order_refs or []) if isinstance(item, dict)]
            restored_session.use_resting_exit_orders = bool(restored_session.resting_exit_orders)
            setattr(restored_session, "_startup_restore_needs_order_resync", True)
            return restored_session
        if not exchange_order_refs:
            restored_session.resting_exit_orders = []
            restored_session.use_resting_exit_orders = False
            setattr(restored_session, "_startup_restore_needs_order_resync", True)
            return restored_session
        self._record_position_mismatch(
            "startup_persisted_exit_orders_disagree_with_exchange",
            symbol=symbol,
            local=sorted(completed_keys),
            exchange=sorted(open_keys),
        )
        self._audit_event(
            "startup_live_tpsl_restore_persisted_state_mismatch",
            {
                "completed_keys": sorted(completed_keys),
                "open_order_keys": sorted(open_keys),
                "exchange_order_refs": exchange_order_refs,
                "state_resting_exit_orders": list(getattr(session, "resting_exit_orders", []) or []),
                "position_snapshot": position_snapshot,
            },
        )
        return None

    def _startup_restore_infer_strategy_entry_candidates(
        self,
        *,
        side: str,
        take_profit_refs: List[Dict[str, Any]],
        stop_refs: List[Dict[str, Any]],
        staged_exit_params: Dict[str, Any],
    ) -> List[float]:
        tp1_mult = float(staged_exit_params.get("tp1_r_multiple", getattr(self, "risk_tp1_r_multiple", 1.0)) or 1.0)
        tp2_mult = float(staged_exit_params.get("tp2_r_multiple", getattr(self, "risk_tp2_r_multiple", 2.0)) or 2.0)
        if tp1_mult <= 0.0 or tp2_mult <= tp1_mult:
            return []
        candidates: List[float] = []
        tp_prices = sorted([float(ref.get("trigger_price", 0.0) or 0.0) for ref in take_profit_refs if float(ref.get("trigger_price", 0.0) or 0.0) > 0.0])
        if side == "short":
            tp_prices = list(reversed(tp_prices))
        stop_prices = [float(ref.get("trigger_price", 0.0) or 0.0) for ref in stop_refs if float(ref.get("trigger_price", 0.0) or 0.0) > 0.0]
        for stop_price in stop_prices:
            for tp_price in tp_prices:
                for multiple in (tp1_mult, tp2_mult):
                    entry = (tp_price + (multiple * stop_price)) / (1.0 + multiple)
                    if entry > 0.0:
                        candidates.append(entry)
        if len(tp_prices) >= 2:
            tp1_price = tp_prices[0]
            tp2_price = tp_prices[1]
            entry = ((tp2_mult * tp1_price) - (tp1_mult * tp2_price)) / (tp2_mult - tp1_mult)
            if entry > 0.0:
                candidates.append(entry)
        deduped: List[float] = []
        for price in candidates:
            if any(self._restore_price_matches(existing, price) for existing in deduped):
                continue
            deduped.append(price)
        return deduped

    def _startup_restore_staged_exit_params_at_ms(self, symbol: str, value_ms: Any) -> Optional[Dict[str, Any]]:
        when = self._startup_restore_ms_to_utc_datetime(value_ms)
        if when is None or not hasattr(self, "_staged_exit_params_for_symbol"):
            return None
        return self._staged_exit_params_for_symbol(symbol, now_utc=when)

    def _startup_restore_strategy_param_variants(self, symbol: str) -> List[Dict[str, Any]]:
        variants: List[Dict[str, Any]] = []
        seen: set = set()
        if hasattr(self, "_staged_exit_params_for_profile_band"):
            for liquidity_band in ("normal_liquidity", "low_liquidity"):
                params = self._staged_exit_params_for_profile_band(symbol, liquidity_band)
                key = (
                    float(params.get("tp1_r_multiple", 0.0) or 0.0),
                    float(params.get("tp2_r_multiple", 0.0) or 0.0),
                    float(params.get("tp1_close_fraction", 0.0) or 0.0),
                    float(params.get("tp2_close_fraction", 0.0) or 0.0),
                    float(params.get("post_tp1_stop_r_multiple", 0.0) or 0.0),
                    float(params.get("post_tp2_locked_r_multiple", 0.0) or 0.0),
                    float(params.get("trailing_soft_atr_multiple", 0.0) or 0.0),
                    float(params.get("trailing_hard_atr_multiple", 0.0) or 0.0),
                )
                if key in seen:
                    continue
                seen.add(key)
                variants.append(params)
        if not variants:
            variants.append(self._staged_exit_params_for_symbol(symbol) if hasattr(self, "_staged_exit_params_for_symbol") else {})
        return variants

    def _startup_restore_anchor_candidates(
        self,
        position_snapshot: dict,
        exchange_order_refs: List[Dict[str, Any]],
        take_profit_refs: List[Dict[str, Any]],
        stop_refs: List[Dict[str, Any]],
        recent_fills: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []

        def add_candidate(
            source: str,
            price: float,
            evidence: str = "",
            *,
            anchor_time_ms: int = 0,
            staged_exit_params: Optional[Dict[str, Any]] = None,
            requires_unique_match: bool = False,
        ) -> None:
            price = safe_float(price, 0.0) or 0.0
            if price <= 0.0:
                return
            liquidity_band = str((staged_exit_params or {}).get("liquidity_band", "") or "")
            if any(
                self._restore_price_matches(float(item.get("entry_price", 0.0) or 0.0), price)
                and str(item.get("source", "")) == source
                and int(item.get("anchor_time_ms", 0) or 0) == int(anchor_time_ms or 0)
                and str((item.get("staged_exit_params") or {}).get("liquidity_band", "") or "") == liquidity_band
                for item in candidates
            ):
                return
            item: Dict[str, Any] = {"source": source, "entry_price": float(price), "evidence": evidence}
            if anchor_time_ms > 0:
                item["anchor_time_ms"] = int(anchor_time_ms)
            if isinstance(staged_exit_params, dict):
                item["staged_exit_params"] = dict(staged_exit_params)
            if requires_unique_match:
                item["requires_unique_match"] = True
            candidates.append(item)

        side = str(position_snapshot.get("side", "") or "")
        symbol = canonicalize_execution_symbol(position_snapshot.get("symbol", self.symbol))
        matching_open_fills: List[Tuple[Dict[str, Any], float, int]] = []
        for fill in reversed(list(recent_fills or [])):
            if self._startup_restore_fill_reduce_only_hint(fill):
                continue
            price = self._startup_restore_fill_price(fill)
            text = " ".join(str(fill.get(key, "") or "") for key in ("dir", "side")).lower()
            if "open long" in text and side == "short":
                continue
            if "open short" in text and side == "long":
                continue
            fill_time_ms = self._startup_restore_fill_time_ms(fill)
            if price > 0.0:
                matching_open_fills.append((fill, price, fill_time_ms))
            if len(matching_open_fills) >= 20:
                break

        latest_open_fill_time_ms = next((fill_time_ms for _, _, fill_time_ms in matching_open_fills if fill_time_ms > 0), 0)
        position_entry = safe_float(position_snapshot.get("entry_price"), 0.0) or 0.0
        add_candidate("position_entry_price", position_entry, "position_snapshot.entry_price", anchor_time_ms=latest_open_fill_time_ms)

        for _, price, fill_time_ms in matching_open_fills:
            add_candidate("add_fill_avg_price", price, "recent_non_reduce_only_fill", anchor_time_ms=fill_time_ms)

        order_time_ms = self._startup_restore_order_refs_time_ms(exchange_order_refs)
        strategy_param_variants: List[Tuple[Dict[str, Any], int, str, bool]] = []
        if order_time_ms > 0:
            params_at_order_time = self._startup_restore_staged_exit_params_at_ms(symbol, order_time_ms)
            if isinstance(params_at_order_time, dict):
                strategy_param_variants.append((params_at_order_time, order_time_ms, "open_tpsl_price_inference_order_time", False))
        else:
            for params in self._startup_restore_strategy_param_variants(symbol):
                strategy_param_variants.append((params, 0, "open_tpsl_price_inference_no_order_time", True))

        for staged_exit_params, anchor_time_ms, evidence, requires_unique_match in strategy_param_variants:
            for inferred_entry in self._startup_restore_infer_strategy_entry_candidates(
                side=side,
                take_profit_refs=take_profit_refs,
                stop_refs=stop_refs,
                staged_exit_params=staged_exit_params,
            ):
                add_candidate(
                    "strategy_entry_price",
                    inferred_entry,
                    evidence,
                    anchor_time_ms=anchor_time_ms,
                    staged_exit_params=staged_exit_params,
                    requires_unique_match=requires_unique_match,
                )
        return candidates

    def _startup_restore_seed_initial_size_from_orders(self, session: RiskSession, exchange_order_refs: List[Dict[str, Any]]) -> None:
        current_size_abs = abs(float(getattr(session, "expected_size", 0.0) or 0.0))
        max_stop_size = max(
            [abs(float(ref.get("close_size", 0.0) or 0.0)) for ref in list(exchange_order_refs or []) if str(ref.get("leg_type", "") or "") == "stop_loss"] or [0.0]
        )
        seeded_initial_size = max(abs(float(getattr(session, "initial_size_abs", 0.0) or 0.0)), current_size_abs, max_stop_size)
        if seeded_initial_size > 0.0:
            session.initial_size_abs = seeded_initial_size
            session.staged_exit_size_basis_abs = max(float(getattr(session, "staged_exit_size_basis_abs", 0.0) or 0.0), seeded_initial_size)

    def _startup_restore_try_anchor_candidate(
        self,
        *,
        position_snapshot: dict,
        candidate: Dict[str, Any],
        recent_fills: List[Dict[str, Any]],
    ) -> Optional[RiskSession]:
        side = str(position_snapshot.get("side", "flat") or "flat")
        symbol = canonicalize_execution_symbol(position_snapshot.get("symbol", self.symbol))
        entry_price = safe_float(candidate.get("entry_price"), 0.0) or 0.0
        source = str(candidate.get("source", "") or "")
        if side not in {"long", "short"} or entry_price <= 0.0:
            return None
        staged_exit_params_override = candidate.get("staged_exit_params") if isinstance(candidate.get("staged_exit_params"), dict) else None
        if staged_exit_params_override is None:
            params_at_anchor_time = self._startup_restore_staged_exit_params_at_ms(symbol, candidate.get("anchor_time_ms"))
            if isinstance(params_at_anchor_time, dict):
                staged_exit_params_override = params_at_anchor_time
        exchange_order_refs, take_profit_refs, stop_refs, stop_loss_refs = self._exchange_reduce_only_order_refs_from_snapshot(position_snapshot, entry_price=entry_price)
        if not exchange_order_refs:
            return None
        for stop_loss_ref in list(stop_loss_refs or []):
            stop_loss_price = float(stop_loss_ref.get("trigger_price", 0.0) or 0.0)
            risk_plan = PositionManagementPlan(
                execute_now=False,
                action_decision=ManagementDecision(
                    action="no_change",
                    close_fraction=0.0,
                    new_notional_usd=max(0.0, float(position_snapshot.get("notional_usd", 0.0) or 0.0)),
                    entry_price=max(0.0, float(entry_price or 0.0)),
                    stop_loss_price=stop_loss_price,
                    planned_max_loss_usd=0.0,
                    leverage=max(0, int(position_snapshot.get("leverage", 0) or 0)),
                    margin_basis_usd=max(0.0, float(position_snapshot.get("margin_used", 0.0) or 0.0)),
                ),
                scenario=None,
            )
            initial_session = self._build_staged_risk_session_from_stop(
                position_after=position_snapshot,
                plan_name="startup_exchange_restore",
                initial_entry_price=entry_price,
                stop_loss_price=stop_loss_price,
                position_management=risk_plan,
                risk_entry_source=source,
                staged_exit_params_override=staged_exit_params_override,
                apply_stop_hard_buffer=False,
            )
            if initial_session is None:
                continue
            self._startup_restore_seed_initial_size_from_orders(initial_session, exchange_order_refs)
            open_keys_before = self._startup_restore_open_order_keys(initial_session, exchange_order_refs)
            fill_completed_keys = self._startup_restore_completed_keys_from_fills(initial_session, recent_fills)
            completed_keys = self._startup_restore_infer_completed_keys(initial_session, position_snapshot, exchange_order_refs, fill_completed_keys)
            completed_keys, apply_time = self._startup_restore_reconcile_staged_progress(
                initial_session,
                position_snapshot,
                exchange_order_refs,
                completed_keys,
                recent_fills,
                None,
                time.time(),
            )
            restored_session = self._startup_restore_apply_completed_keys(initial_session, completed_keys, position_snapshot, apply_time)
            if restored_session is None:
                self._audit_event(
                    "startup_live_tpsl_restore_stop_completed",
                    {
                        "anchor_source": source,
                        "entry_price": entry_price,
                        "completed_keys": sorted(completed_keys),
                        "position_snapshot": position_snapshot,
                    },
                )
                return None
            setattr(restored_session, "risk_entry_source", source)
            finalized = self._finalize_restored_risk_session_order_refs(restored_session, exchange_order_refs, symbol, allow_resync=True)
            if finalized is not None:
                return finalized
            take_profit_overlap = any(str(key).startswith("take_profit::") for key in open_keys_before)
            if completed_keys and open_keys_before and (take_profit_overlap or fill_completed_keys):
                restored_session.resting_exit_orders = [dict(item) for item in list(exchange_order_refs or []) if isinstance(item, dict)]
                restored_session.use_resting_exit_orders = bool(restored_session.resting_exit_orders)
                setattr(restored_session, "_startup_restore_needs_order_resync", True)
                return restored_session

        if len(stop_loss_refs) == 1 and len(take_profit_refs) == 1:
            post_tp1_session = self._build_startup_post_tp1_risk_session(
                position_snapshot,
                side=side,
                initial_entry_price=entry_price,
                post_tp1_stop_price=float(stop_loss_refs[0].get("trigger_price", 0.0) or 0.0),
                tp2_order_ref=take_profit_refs[0],
                staged_exit_params_override=staged_exit_params_override,
            )
            if post_tp1_session is not None:
                setattr(post_tp1_session, "risk_entry_source", source)
                finalized = self._finalize_restored_risk_session_order_refs(post_tp1_session, exchange_order_refs, symbol, allow_resync=True)
                if finalized is not None:
                    return finalized

        if len(stop_refs) == 1 and not take_profit_refs:
            hard_stop_price = float(stop_refs[0].get("trigger_price", 0.0) or 0.0)
            if not self._trigger_price_is_loss_side(side, hard_stop_price, entry_price):
                tail_session = self._build_startup_tail_risk_session(
                    position_snapshot,
                    side=side,
                    initial_entry_price=entry_price,
                    hard_stop_price=hard_stop_price,
                    staged_exit_params_override=staged_exit_params_override,
                )
                if tail_session is not None:
                    setattr(tail_session, "risk_entry_source", source)
                    finalized = self._finalize_restored_risk_session_order_refs(tail_session, exchange_order_refs, symbol, allow_resync=True)
                    if finalized is not None:
                        return finalized
        return None

    def _rebuild_risk_session_from_exchange_reduce_only_orders(self, position_snapshot: dict) -> Optional[RiskSession]:
        if not snapshot_has_open_position(position_snapshot):
            return None
        side = str(position_snapshot.get("side", "flat") or "flat")
        if side not in {"long", "short"}:
            return None
        symbol = canonicalize_execution_symbol(position_snapshot.get("symbol", self.symbol))
        exchange_order_refs, take_profit_refs, stop_refs, _ = self._exchange_reduce_only_order_refs_from_snapshot(position_snapshot)
        if not exchange_order_refs:
            return None
        recent_fills = self._startup_restore_recent_user_fills(None, time.time(), position_snapshot)
        candidates = self._startup_restore_anchor_candidates(position_snapshot, exchange_order_refs, take_profit_refs, stop_refs, recent_fills)
        deferred_unique_matches: List[Tuple[Dict[str, Any], RiskSession]] = []
        for candidate in candidates:
            restored = self._startup_restore_try_anchor_candidate(
                position_snapshot=position_snapshot,
                candidate=candidate,
                recent_fills=recent_fills,
            )
            if restored is not None:
                if bool(candidate.get("requires_unique_match", False)):
                    deferred_unique_matches.append((candidate, restored))
                    continue
                self._audit_event(
                    "startup_live_tpsl_restore_fallback_anchor_selected",
                    {
                        "anchor_source": candidate.get("source"),
                        "entry_price": candidate.get("entry_price"),
                        "evidence": candidate.get("evidence"),
                        "anchor_time_ms": candidate.get("anchor_time_ms"),
                        "liquidity_band": (candidate.get("staged_exit_params") or {}).get("liquidity_band") if isinstance(candidate.get("staged_exit_params"), dict) else None,
                        "symbol": symbol,
                    },
                )
                return restored
        if len(deferred_unique_matches) == 1:
            candidate, restored = deferred_unique_matches[0]
            self._audit_event(
                "startup_live_tpsl_restore_fallback_anchor_selected",
                {
                    "anchor_source": candidate.get("source"),
                    "entry_price": candidate.get("entry_price"),
                    "evidence": candidate.get("evidence"),
                    "anchor_time_ms": candidate.get("anchor_time_ms"),
                    "liquidity_band": (candidate.get("staged_exit_params") or {}).get("liquidity_band") if isinstance(candidate.get("staged_exit_params"), dict) else None,
                    "symbol": symbol,
                },
            )
            return restored
        if len(deferred_unique_matches) > 1:
            self._audit_event(
                "startup_live_tpsl_restore_fallback_ambiguous",
                {
                    "symbol": symbol,
                    "matches": [
                        {
                            "anchor_source": item.get("source"),
                            "entry_price": item.get("entry_price"),
                            "evidence": item.get("evidence"),
                            "liquidity_band": (item.get("staged_exit_params") or {}).get("liquidity_band") if isinstance(item.get("staged_exit_params"), dict) else None,
                        }
                        for item, _ in deferred_unique_matches[:20]
                    ],
                    "exchange_order_refs": exchange_order_refs,
                },
            )
            return None
        self._audit_event(
            "startup_live_tpsl_restore_fallback_failed",
            {
                "symbol": symbol,
                "candidate_count": len(candidates),
                "candidates": candidates[:20],
                "exchange_order_refs": exchange_order_refs,
            },
        )
        return None

    def _maybe_restore_startup_live_tpsl(self, position_snapshot: dict) -> bool:
        if bool(getattr(self, "_startup_live_tpsl_restore_attempted", False)):
            return False
        if self.risk_session is not None:
            return False
        if not snapshot_has_open_position(position_snapshot):
            stale_state = self._load_risk_session_state_payload() if hasattr(self, "_load_risk_session_state_payload") else None
            if isinstance(stale_state, dict) and str(stale_state.get("side", "") or "") in {"long", "short"}:
                # Local state says a position is open; the exchange says flat.
                self._record_position_mismatch(
                    "startup_persisted_position_but_exchange_flat",
                    symbol=str(stale_state.get("symbol", "") or position_snapshot.get("symbol", "") or ""),
                    local={"side": stale_state.get("side"), "expected_size": stale_state.get("expected_size")},
                    exchange={"size": position_snapshot.get("size", 0.0)},
                )
            self._clear_risk_session_state()
            return False
        self._startup_live_tpsl_restore_attempted = True
        restore_symbol = canonicalize_execution_symbol(position_snapshot.get("symbol", "") or "")
        configured_context = dict(getattr(self, "trade_symbol_context", {}) or {})
        configured_symbols = {canonicalize_execution_symbol(configured_context.get("execution_symbol", "") or "")}
        configured_symbols.discard("")
        runtime_symbol = canonicalize_execution_symbol(getattr(self, "symbol", "") or "")
        if not configured_symbols and runtime_symbol:
            configured_symbols.add(runtime_symbol)
        if restore_symbol and configured_symbols and restore_symbol not in configured_symbols:
            self._audit_event(
                "startup_live_tpsl_restore_skipped_unconfigured_symbol",
                {
                    "configured_symbols": sorted(configured_symbols),
                    "position_symbol": restore_symbol,
                    "position_snapshot": position_snapshot,
                },
            )
            return False
        if restore_symbol:
            self._set_active_symbol(restore_symbol, reason="startup_live_tpsl_restore")
        restore_source = "persisted_state"
        restored_session = self._restore_risk_session_from_persisted_state(position_snapshot)
        if restored_session is None:
            restore_source = "exchange_open_orders"
            restored_session = self._rebuild_risk_session_from_exchange_reduce_only_orders(position_snapshot)
        if restored_session is None:
            exchange_order_refs, _, _, _ = self._exchange_reduce_only_order_refs_from_snapshot(position_snapshot)
            self._audit_event(
                "startup_live_tpsl_restore_missing",
                {
                    "symbol": position_snapshot.get("symbol", self.symbol),
                    "position_snapshot": position_snapshot,
                    "exchange_order_refs": exchange_order_refs,
                },
            )
            return False
        if restore_source == "persisted_state":
            # Keep the originating trace across a restart; an exchange rebuild has none,
            # so strict mode refuses its risk increases (its exits never need a trace).
            from market_agent.agent_risk_session import (
                ORIGIN_TRACE_ATTR,
                stamp_origin_trace,
            )

            persisted = self._load_risk_session_state_payload() if hasattr(self, "_load_risk_session_state_payload") else None
            stamp_origin_trace(restored_session, str((persisted or {}).get(ORIGIN_TRACE_ATTR, "") or ""))
        self.risk_session = restored_session
        if hasattr(self, "_ensure_cross_asset_soft_stop_poller"):
            self._ensure_cross_asset_soft_stop_poller()
        if hasattr(self, "_initialize_risk_session_cross_asset_reference"):
            self._initialize_risk_session_cross_asset_reference(restored_session)
        self._sync_position_basis_from_session(restored_session, reason="startup_restore")
        needs_order_resync = bool(getattr(restored_session, "_startup_restore_needs_order_resync", False))
        order_resync_attempted = False
        if needs_order_resync and bool(getattr(self.executor, "enabled", False)):
            order_resync_attempted = True
            self._sync_risk_session_resting_orders(restored_session)
        self._log_risk_session_ready(restored_session, reason="startup_restore", position_after=position_snapshot)
        self._persist_risk_session_state()
        self._audit_event(
            "startup_live_tpsl_restore_succeeded",
            {
                "symbol": position_snapshot.get("symbol", self.symbol),
                "position_snapshot": position_snapshot,
                "position_management": restored_session.position_management.to_dict() if restored_session.position_management is not None else None,
                "resting_exit_orders": list(restored_session.resting_exit_orders or []),
                "order_resync_needed": needs_order_resync,
                "order_resync_attempted": order_resync_attempted,
                "restore_source": restore_source,
            },
        )
        return True
