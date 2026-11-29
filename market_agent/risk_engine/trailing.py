"""Risk Engine trailing and profit-taking candidates: they decide, the orchestration layer acts (no I/O)."""

import time
from typing import Any, Dict, Optional

from market_agent.models import (
    RiskSession,
)
from market_agent.positions import snapshot_has_open_position
from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import safe_float


class RiskTrailingMixin:
    """Risk Engine trailing and profit-taking candidates: they decide, the orchestration layer acts (no I/O)."""

    def _initialize_risk_session_cross_asset_reference(self, session: Optional[RiskSession]) -> None:
        if session is None or not bool(getattr(self, "risk_cross_asset_soft_stop_enabled", False)):
            return
        symbol = self._cross_asset_soft_stop_symbol()
        if not symbol:
            return
        current_symbol = canonicalize_execution_symbol(getattr(session, "cross_asset_soft_stop_symbol", "") or "")
        entry_price = safe_float(getattr(session, "cross_asset_entry_price", 0.0), 0.0) or 0.0
        if current_symbol == symbol and entry_price > 0.0:
            return
        cache = self._cross_asset_soft_stop_cache_snapshot()
        if canonicalize_execution_symbol(cache.get("symbol", "") or "") != symbol:
            return
        price = safe_float(cache.get("price"), None)
        updated_at = float(cache.get("updated_at", 0.0) or 0.0)
        max_age = max(
            float(getattr(self, "risk_cross_asset_soft_stop_poll_seconds", 10.0) or 10.0) * 3.0,
            float(getattr(self, "risk_cross_asset_soft_stop_cache_max_age_seconds", 30.0) or 30.0),
        )
        now = time.time()
        if price is None or price <= 0.0 or updated_at <= 0.0 or now - updated_at > max_age:
            return
        session.cross_asset_soft_stop_symbol = symbol
        session.cross_asset_entry_price = float(price)
        session.cross_asset_entry_time = updated_at
        session.cross_asset_peak_adverse_pct = 0.0

    @staticmethod
    def _risk_session_profit_r(rs: RiskSession, price: float) -> Optional[float]:
        side = str(getattr(rs, "side", "") or "")
        entry = max(0.0, float(getattr(rs, "initial_entry_price", 0.0) or 0.0))
        risk_distance = max(0.0, float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0))
        mark = max(0.0, float(price or 0.0))
        if side not in {"long", "short"} or entry <= 0.0 or risk_distance <= 0.0 or mark <= 0.0:
            return None
        if side == "long":
            return (mark - entry) / risk_distance
        return (entry - mark) / risk_distance

    def _risk_session_locked_floor_r(self, rs: RiskSession) -> Optional[float]:
        side = str(getattr(rs, "side", "") or "")
        entry = max(0.0, float(getattr(rs, "initial_entry_price", 0.0) or 0.0))
        risk_distance = max(0.0, float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0))
        locked_price = max(0.0, float(getattr(rs, "locked_floor_price", 0.0) or 0.0))
        if side not in {"long", "short"} or entry <= 0.0 or risk_distance <= 0.0 or locked_price <= 0.0:
            return None
        if side == "long":
            return max(0.0, (locked_price - entry) / risk_distance)
        return max(0.0, (entry - locked_price) / risk_distance)

    def _update_risk_session_mfe(self, rs: RiskSession, price: float) -> Optional[float]:
        current_r = self._risk_session_profit_r(rs, price)
        if current_r is None:
            return None
        prior_mfe = max(0.0, float(getattr(rs, "max_favorable_excursion_r", 0.0) or 0.0))
        rs.max_favorable_excursion_r = max(prior_mfe, current_r)
        return current_r

    def _risk_time_decay_tp_params_for_session(self, rs: RiskSession) -> Dict[str, float]:
        band = str(getattr(rs, "staged_exit_liquidity_band", "") or "").strip().lower()
        prefix = "low" if band == "low_liquidity" else "normal"
        return {
            "tp1_bars": max(1.0, float(getattr(self, f"risk_time_decay_{prefix}_tp1_bars", 4.0 if prefix == "low" else 8.0) or 1.0)),
            "tp1_mfe_r": max(0.0, float(getattr(self, f"risk_time_decay_{prefix}_tp1_mfe_r", 0.50 if prefix == "low" else 0.60) or 0.0)),
            "tp1_current_r": max(0.0, float(getattr(self, f"risk_time_decay_{prefix}_tp1_current_r", 0.25 if prefix == "low" else 0.30) or 0.0)),
            "tp2_bars": max(1.0, float(getattr(self, f"risk_time_decay_{prefix}_tp2_bars", 18.0 if prefix == "low" else 6.0) or 1.0)),
            "tp2_mfe_r": max(0.0, float(getattr(self, f"risk_time_decay_{prefix}_tp2_mfe_r", 1.00 if prefix == "low" else 1.50) or 0.0)),
            "tp2_current_r": max(0.0, float(getattr(self, f"risk_time_decay_{prefix}_tp2_current_r", 0.75 if prefix == "low" else 1.00) or 0.0)),
        }

    def _risk_session_time_decay_tp_candidate(
        self,
        rs: RiskSession,
        snapshot: dict,
        *,
        price: float,
        now: float,
    ) -> Optional[Dict[str, Any]]:
        if not bool(getattr(self, "risk_time_decay_tp_enabled", False)):
            return None
        if not bool(getattr(rs, "staged_exit_enabled", False)):
            return None
        if not snapshot_has_open_position(snapshot):
            return None
        side = str(getattr(rs, "side", "") or "")
        snapshot_side = str(snapshot.get("side", "") or "")
        if side not in {"long", "short"} or snapshot_side != side:
            return None
        current_r = self._update_risk_session_mfe(rs, price)
        if current_r is None:
            return None
        mfe_r = max(0.0, float(getattr(rs, "max_favorable_excursion_r", 0.0) or 0.0))
        params = self._risk_time_decay_tp_params_for_session(rs)
        timeframe_seconds = max(1.0, float(getattr(self, "risk_time_decay_tp_timeframe_seconds", 300.0) or 300.0))
        qty_tol = self._risk_session_order_qty_tolerance()
        position_abs = abs(float(snapshot.get("size", 0.0) or 0.0))
        if position_abs <= qty_tol:
            return None

        leg_name = ""
        leg_key = ""
        anchor_source = ""
        elapsed_seconds = 0.0
        required_seconds = 0.0
        required_mfe_r = 0.0
        required_current_r = 0.0
        if not self._risk_session_tp1_completed(rs):
            leg_name = "stage_tp1"
            leg_key = "take_profit::stage_tp1"
            anchor_source = "entry_start"
            elapsed_seconds = max(0.0, float(now or 0.0) - float(getattr(rs, "start_time", 0.0) or 0.0))
            required_seconds = float(params["tp1_bars"]) * timeframe_seconds
            required_mfe_r = float(params["tp1_mfe_r"])
            required_current_r = float(params["tp1_current_r"])
        elif not self._risk_session_tp2_completed(rs):
            tp1_no_follow_applied = bool(getattr(rs, "tp1_no_follow_through_applied", False))
            tp1_no_follow_at = float(getattr(rs, "tp1_no_follow_through_at", 0.0) or 0.0)
            tp1_hit_at = float(getattr(rs, "tp1_hit_at", 0.0) or 0.0)
            if tp1_no_follow_applied and tp1_no_follow_at > 0.0:
                anchor = tp1_no_follow_at
                anchor_source = "tp1_no_follow_through"
            else:
                anchor = tp1_hit_at
                anchor_source = "tp1_hit"
            if anchor <= 0.0:
                return None
            leg_name = "stage_tp2"
            leg_key = "take_profit::stage_tp2"
            elapsed_seconds = max(0.0, float(now or 0.0) - anchor)
            required_seconds = float(params["tp2_bars"]) * timeframe_seconds
            required_mfe_r = float(params["tp2_mfe_r"])
            required_current_r = float(params["tp2_current_r"])
        else:
            return None

        if leg_key in set(getattr(rs, "executed_leg_names", set()) or set()):
            return None
        trigger_mode = "elapsed_full_threshold"
        if leg_name == "stage_tp1":
            current_threshold_met = current_r >= required_current_r
            mfe_threshold_met = mfe_r >= required_mfe_r
            elapsed_threshold_met = elapsed_seconds >= required_seconds
            tp1_no_follow_applied = bool(getattr(rs, "tp1_no_follow_through_applied", False))
            if not mfe_threshold_met:
                return None
            if not elapsed_threshold_met and not current_threshold_met:
                return None
            if elapsed_threshold_met and tp1_no_follow_applied and not current_threshold_met:
                return None
            if not elapsed_threshold_met:
                trigger_mode = "early_profit_threshold"
            elif not current_threshold_met:
                trigger_mode = "elapsed_mfe_threshold"
        else:
            current_threshold_met = current_r >= required_current_r
            mfe_threshold_met = mfe_r >= required_mfe_r
            elapsed_threshold_met = elapsed_seconds >= required_seconds
            tp2_no_continuation_applied = bool(getattr(rs, "tp2_no_continuation_applied", False))
            if not mfe_threshold_met:
                return None
            if not elapsed_threshold_met and not current_threshold_met:
                return None
            if elapsed_threshold_met and tp2_no_continuation_applied and not current_threshold_met:
                return None
            if not elapsed_threshold_met:
                trigger_mode = "early_profit_threshold"
            elif not current_threshold_met:
                trigger_mode = "elapsed_mfe_threshold"
        target_size = self._staged_tp_target_size_abs(rs, leg_name)
        completed_size = self._staged_tp_completed_size_abs(rs, leg_name)
        close_size = min(position_abs, max(0.0, target_size - completed_size))
        if close_size <= qty_tol:
            return None
        return {
            "leg_name": leg_name,
            "leg_key": leg_key,
            "close_size": close_size,
            "current_profit_r": current_r,
            "max_favorable_excursion_r": mfe_r,
            "elapsed_seconds": elapsed_seconds,
            "time_decay_anchor_source": anchor_source,
            "tp1_no_follow_through_at": float(getattr(rs, "tp1_no_follow_through_at", 0.0) or 0.0),
            "tp1_hit_at": float(getattr(rs, "tp1_hit_at", 0.0) or 0.0),
            "required_seconds": required_seconds,
            "required_mfe_r": required_mfe_r,
            "required_current_r": required_current_r,
            "time_decay_trigger_mode": trigger_mode,
            "liquidity_band": str(getattr(rs, "staged_exit_liquidity_band", "") or ""),
            "price": float(price or 0.0),
        }

    def _risk_session_tp1_no_follow_through_candidate(
        self,
        rs: RiskSession,
        snapshot: dict,
        *,
        price: float,
        now: float,
    ) -> Optional[Dict[str, Any]]:
        if not bool(getattr(self, "risk_tp1_no_follow_through_enabled", True)):
            return None
        if not bool(getattr(rs, "staged_exit_enabled", False)):
            return None
        if bool(getattr(rs, "tp1_no_follow_through_applied", False)):
            return None
        if self._risk_session_tp1_completed(rs):
            return None
        if not snapshot_has_open_position(snapshot):
            return None
        side = str(getattr(rs, "side", "") or "")
        snapshot_side = str(snapshot.get("side", "") or "")
        if side not in {"long", "short"} or snapshot_side != side:
            return None

        current_r = self._update_risk_session_mfe(rs, price)
        if current_r is None:
            return None
        mfe_r = max(0.0, float(getattr(rs, "max_favorable_excursion_r", 0.0) or 0.0))
        params = self._risk_time_decay_tp_params_for_session(rs)
        timeframe_seconds = max(1.0, float(getattr(self, "risk_time_decay_tp_timeframe_seconds", 300.0) or 300.0))
        elapsed_seconds = max(0.0, float(now or 0.0) - float(getattr(rs, "start_time", 0.0) or 0.0))
        required_seconds = float(params["tp1_bars"]) * timeframe_seconds
        required_mfe_r = float(params["tp1_mfe_r"])
        if elapsed_seconds < required_seconds or mfe_r >= required_mfe_r:
            return None

        qty_tol = self._risk_session_order_qty_tolerance()
        position_abs = abs(float(snapshot.get("size", 0.0) or 0.0))
        if position_abs <= qty_tol:
            return None

        action = "trim"
        close_fraction = min(
            1.0,
            max(0.0, float(getattr(self, "risk_tp1_no_follow_through_normal_close_fraction", 0.50) or 0.0)),
        )
        close_size = self._align_risk_close_size_for_session(rs, position_abs * close_fraction, max_size=position_abs)
        entry = max(0.0, float(getattr(rs, "initial_entry_price", 0.0) or 0.0))
        risk_distance = max(0.0, float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0))
        soft_stop_r = max(0.0, float(getattr(self, "risk_tp1_no_follow_through_normal_soft_stop_r", 0.40) or 0.0))
        if entry > 0.0 and risk_distance > 0.0 and soft_stop_r > 0.0:
            raw_stop = entry - (soft_stop_r * risk_distance) if side == "long" else entry + (soft_stop_r * risk_distance)
            tightened_stop_price = self._align_price_for_symbol(self.symbol, raw_stop)
        else:
            tightened_stop_price = 0.0
        if close_size <= qty_tol:
            return None

        target_size = self._staged_tp_target_size_abs(rs, "stage_tp1")
        completed_size = self._staged_tp_completed_size_abs(rs, "stage_tp1")
        return {
            "action": action,
            "close_size": close_size,
            "close_fraction": close_fraction,
            "current_profit_r": current_r,
            "max_favorable_excursion_r": mfe_r,
            "elapsed_seconds": elapsed_seconds,
            "required_seconds": required_seconds,
            "required_mfe_r": required_mfe_r,
            "required_current_r": float(params["tp1_current_r"]),
            "liquidity_band": str(getattr(rs, "staged_exit_liquidity_band", "") or ""),
            "price": float(price or 0.0),
            "tp1_completed": False,
            "tp1_target_size_abs": target_size,
            "tp1_completed_size_abs": completed_size,
            "position_size_before": position_abs,
            "initial_entry_price": float(getattr(rs, "initial_entry_price", 0.0) or 0.0),
            "initial_sl_price": float(getattr(rs, "initial_stop_price", 0.0) or 0.0),
            "initial_risk_price_distance": float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0),
            "tightened_strategy_stop_price": tightened_stop_price,
        }

    def _risk_session_tp2_no_continuation_candidate(
        self,
        rs: RiskSession,
        snapshot: dict,
        *,
        price: float,
        now: float,
    ) -> Optional[Dict[str, Any]]:
        if not bool(getattr(self, "risk_tp2_no_continuation_enabled", True)):
            return None
        if not bool(getattr(rs, "staged_exit_enabled", False)):
            return None
        if bool(getattr(rs, "tp2_no_continuation_applied", False)):
            return None
        tp1_completed = self._risk_session_tp1_completed(rs)
        tp1_no_follow_applied = bool(getattr(rs, "tp1_no_follow_through_applied", False))
        if not tp1_completed and not tp1_no_follow_applied:
            return None
        if self._risk_session_tp2_completed(rs):
            return None
        if not snapshot_has_open_position(snapshot):
            return None
        side = str(getattr(rs, "side", "") or "")
        snapshot_side = str(snapshot.get("side", "") or "")
        if side not in {"long", "short"} or snapshot_side != side:
            return None

        tp1_no_follow_at = float(getattr(rs, "tp1_no_follow_through_at", 0.0) or 0.0)
        tp1_hit_at = float(getattr(rs, "tp1_hit_at", 0.0) or 0.0)
        if tp1_no_follow_applied and tp1_no_follow_at > 0.0:
            anchor = tp1_no_follow_at
            anchor_source = "tp1_no_follow_through"
        else:
            anchor = tp1_hit_at
            anchor_source = "tp1_hit"
        if anchor <= 0.0:
            return None
        current_r = self._update_risk_session_mfe(rs, price)
        if current_r is None:
            return None
        mfe_r = max(0.0, float(getattr(rs, "max_favorable_excursion_r", 0.0) or 0.0))
        params = self._risk_time_decay_tp_params_for_session(rs)
        timeframe_seconds = max(1.0, float(getattr(self, "risk_time_decay_tp_timeframe_seconds", 300.0) or 300.0))
        elapsed_seconds = max(0.0, float(now or 0.0) - anchor)
        required_seconds = float(params["tp2_bars"]) * timeframe_seconds
        required_mfe_r = float(params["tp2_mfe_r"])
        if elapsed_seconds < required_seconds or mfe_r >= required_mfe_r:
            return None

        qty_tol = self._risk_session_order_qty_tolerance()
        position_abs = abs(float(snapshot.get("size", 0.0) or 0.0))
        if position_abs <= qty_tol:
            return None

        action = "flatten"
        close_fraction = 1.0
        close_size = position_abs
        tightened_stop_price = 0.0
        stop_already_crossed = False
        entry = max(0.0, float(getattr(rs, "initial_entry_price", 0.0) or 0.0))
        risk_distance = max(0.0, float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0))
        soft_stop_r = max(0.0, float(getattr(self, "risk_tp2_no_continuation_normal_soft_stop_r", 0.25) or 0.0))
        if entry > 0.0 and risk_distance > 0.0 and soft_stop_r > 0.0:
            target_stop = entry + (soft_stop_r * risk_distance) if side == "long" else entry - (soft_stop_r * risk_distance)
            target_stop = self._align_price_for_symbol(self.symbol, target_stop)
            current_soft = max(0.0, float(self._risk_session_active_soft_stop_price(rs) or 0.0))
            if side == "long":
                tightened_stop_price = max(current_soft, target_stop) if current_soft > 0.0 else target_stop
                stop_already_crossed = float(price or 0.0) <= tightened_stop_price
            else:
                tightened_stop_price = min(current_soft, target_stop) if current_soft > 0.0 else target_stop
                stop_already_crossed = float(price or 0.0) >= tightened_stop_price
        if not stop_already_crossed:
            action = "trim"
            close_fraction = min(
                1.0,
                max(0.0, float(getattr(self, "risk_tp2_no_continuation_normal_close_fraction", 0.50) or 0.0)),
            )
            close_size = self._align_risk_close_size_for_session(rs, position_abs * close_fraction, max_size=position_abs)
        if close_size <= qty_tol:
            return None

        return {
            "action": action,
            "close_size": close_size,
            "close_fraction_of_remaining": close_fraction,
            "current_profit_r": current_r,
            "max_favorable_excursion_r": mfe_r,
            "elapsed_since_tp1_seconds": elapsed_seconds,
            "continuation_anchor_source": anchor_source,
            "tp1_no_follow_through_at": tp1_no_follow_at,
            "tp1_hit_at": tp1_hit_at,
            "required_seconds": required_seconds,
            "required_mfe_r": required_mfe_r,
            "required_current_r": float(params["tp2_current_r"]),
            "liquidity_band": str(getattr(rs, "staged_exit_liquidity_band", "") or ""),
            "price": float(price or 0.0),
            "tp1_completed": tp1_completed,
            "tp1_no_follow_through_applied": tp1_no_follow_applied,
            "tp2_completed": False,
            "position_size_before": position_abs,
            "initial_entry_price": float(getattr(rs, "initial_entry_price", 0.0) or 0.0),
            "initial_sl_price": float(getattr(rs, "initial_stop_price", 0.0) or 0.0),
            "initial_risk_price_distance": float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0),
            "new_soft_stop_price": tightened_stop_price,
            "tightened_strategy_stop_price": tightened_stop_price,
            "stop_already_crossed": stop_already_crossed,
        }
