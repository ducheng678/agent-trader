"""Risk-session state codec: conditions, exit legs, plans and sessions to and from JSON payloads (no file I/O)."""

import time
from datetime import datetime, timezone
from typing import Any

from market_agent.calibration import extract_raw_confidence_value
from market_agent.models import (
    Condition,
    ExitLeg,
    ManagementDecision,
    PositionManagementPlan,
    RiskSession,
)
from market_agent.risk_engine.origin_trace import ORIGIN_TRACE_ATTR, origin_trace_of
from market_agent.symbols import canonicalize_execution_symbol


class RiskStateCodecMixin:
    """Risk-session state codec: conditions, exit legs, plans and sessions to and from JSON payloads (no file I/O)."""

    @staticmethod
    def _risk_condition_to_dict(condition: Condition) -> dict:
        return {
            "type": str(getattr(condition, "type", "") or ""),
            "level": float(getattr(condition, "level", 0.0) or 0.0),
            "low": float(getattr(condition, "low", 0.0) or 0.0),
            "high": float(getattr(condition, "high", 0.0) or 0.0),
            "timer_seconds": int(getattr(condition, "timer_seconds", 0) or 0),
            "tolerance_bps": float(getattr(condition, "tolerance_bps", 0.0) or 0.0),
            "min_ratio": float(getattr(condition, "min_ratio", 0.0) or 0.0),
            "note": str(getattr(condition, "note", "") or ""),
        }

    @classmethod
    def _risk_exit_leg_to_dict(cls, leg: ExitLeg) -> dict:
        return {
            "name": str(getattr(leg, "name", "") or ""),
            "note": str(getattr(leg, "note", "") or ""),
            "when_all": [cls._risk_condition_to_dict(item) for item in list(getattr(leg, "when_all", []) or [])],
            "close_fraction": float(getattr(leg, "close_fraction", 0.0) or 0.0),
        }

    @staticmethod
    def _risk_condition_from_dict(payload: Any) -> Condition:
        data = payload if isinstance(payload, dict) else {}
        return Condition(
            type=str(data.get("type", "") or ""),
            level=float(data.get("level", 0.0) or 0.0),
            low=float(data.get("low", 0.0) or 0.0),
            high=float(data.get("high", 0.0) or 0.0),
            timer_seconds=int(data.get("timer_seconds", data.get("seconds", 0)) or 0),
            tolerance_bps=float(data.get("tolerance_bps", 0.0) or 0.0),
            min_ratio=float(data.get("min_ratio", 0.0) or 0.0),
            note=str(data.get("note", "") or ""),
        )

    @classmethod
    def _risk_exit_leg_from_dict(cls, payload: Any) -> ExitLeg:
        data = payload if isinstance(payload, dict) else {}
        return ExitLeg(
            name=str(data.get("name", "") or ""),
            note=str(data.get("note", "") or ""),
            when_all=[cls._risk_condition_from_dict(item) for item in list(data.get("when_all") or [])],
            close_fraction=float(data.get("close_fraction", 0.0) or 0.0),
        )

    @staticmethod
    def _risk_management_plan_from_dict(payload: Any, fallback_entry: float, fallback_stop: float, fallback_leverage: int = 0) -> PositionManagementPlan:
        data = payload if isinstance(payload, dict) else {}
        decision_data = data.get("action_decision") if isinstance(data.get("action_decision"), dict) else {}
        decision = ManagementDecision(
            action=str(decision_data.get("action", "no_change") or "no_change"),
            close_fraction=float(decision_data.get("close_fraction", 0.0) or 0.0),
            new_notional_usd=float(decision_data.get("new_notional_usd", 0.0) or 0.0),
            entry_price=float(decision_data.get("entry_price", fallback_entry) or fallback_entry or 0.0),
            stop_loss_price=float(decision_data.get("stop_loss_price", fallback_stop) or fallback_stop or 0.0),
            planned_max_loss_usd=float(decision_data.get("planned_max_loss_usd", 0.0) or 0.0),
            leverage=int(decision_data.get("leverage", fallback_leverage) or fallback_leverage or 0),
            margin_basis_usd=float(decision_data.get("margin_basis_usd", 0.0) or 0.0),
            continue_entry_plan_after_close=bool(decision_data.get("continue_entry_plan_after_close", False)),
        )
        return PositionManagementPlan(
            execute_now=False,
            action_decision=decision,
            scenario=None,
        )

    @staticmethod
    def _risk_session_stage_name(session: RiskSession) -> str:
        if bool(getattr(session, "tp2_hit", False)):
            return "tail"
        if bool(getattr(session, "tp1_hit", False)):
            return "post_tp1"
        return "initial"

    def _risk_session_state_payload(self, session: RiskSession) -> dict:
        return {
            "version": 2,
            "updated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "updated_at_ms": int(time.time() * 1000),
            "symbol": canonicalize_execution_symbol(getattr(self, "symbol", "") or ""),
            "plan_name": str(getattr(session, "plan_name", "") or ""),
            "side": str(getattr(session, "side", "") or ""),
            ORIGIN_TRACE_ATTR: origin_trace_of(session),
            "anchor_source": str(getattr(session, "risk_entry_source", "") or ""),
            "risk_entry_source": str(getattr(session, "risk_entry_source", "") or ""),
            "stage": self._risk_session_stage_name(session),
            "stop_loss_price": float(getattr(session, "stop_loss_price", 0.0) or 0.0),
            "start_time": float(getattr(session, "start_time", 0.0) or 0.0),
            "baseline_size": float(getattr(session, "baseline_size", 0.0) or 0.0),
            "expected_size": float(getattr(session, "expected_size", 0.0) or 0.0),
            "initial_size_abs": float(getattr(session, "initial_size_abs", 0.0) or 0.0),
            "take_profit_legs": [self._risk_exit_leg_to_dict(item) for item in list(getattr(session, "take_profit_legs", []) or [])],
            "stop_loss_legs": [self._risk_exit_leg_to_dict(item) for item in list(getattr(session, "stop_loss_legs", []) or [])],
            "completed_leg_keys": sorted(str(item) for item in set(getattr(session, "executed_leg_names", set()) or set())),
            "executed_leg_names": sorted(str(item) for item in set(getattr(session, "executed_leg_names", set()) or set())),
            "resting_exit_orders": self._normalized_risk_session_order_refs(session),
            "use_resting_exit_orders": bool(getattr(session, "use_resting_exit_orders", False)),
            "take_profit_legs_scale_from_initial_size": bool(getattr(session, "take_profit_legs_scale_from_initial_size", False)),
            "staged_exit_enabled": bool(getattr(session, "staged_exit_enabled", False)),
            "staged_exit_size_basis_abs": float(getattr(session, "staged_exit_size_basis_abs", 0.0) or 0.0),
            "tp1_completed_size_abs": self._aligned_risk_completed_size_for_session(session, "stage_tp1"),
            "tp2_completed_size_abs": self._aligned_risk_completed_size_for_session(session, "stage_tp2"),
            "initial_entry_price": float(getattr(session, "initial_entry_price", 0.0) or 0.0),
            "initial_stop_price": float(getattr(session, "initial_stop_price", 0.0) or 0.0),
            "initial_risk_price_distance": float(getattr(session, "initial_risk_price_distance", 0.0) or 0.0),
            "tp1_price": float(getattr(session, "tp1_price", 0.0) or 0.0),
            "tp2_price": float(getattr(session, "tp2_price", 0.0) or 0.0),
            "tp1_hit": bool(getattr(session, "tp1_hit", False)),
            "tp2_hit": bool(getattr(session, "tp2_hit", False)),
            "tp1_hit_at": float(getattr(session, "tp1_hit_at", 0.0) or 0.0),
            "tp2_hit_at": float(getattr(session, "tp2_hit_at", 0.0) or 0.0),
            "staged_exit_liquidity_band": str(getattr(session, "staged_exit_liquidity_band", "") or ""),
            "max_favorable_excursion_r": float(getattr(session, "max_favorable_excursion_r", 0.0) or 0.0),
            "tp1_no_follow_through_applied": bool(getattr(session, "tp1_no_follow_through_applied", False)),
            "tp1_no_follow_through_at": float(getattr(session, "tp1_no_follow_through_at", 0.0) or 0.0),
            "tp2_no_continuation_applied": bool(getattr(session, "tp2_no_continuation_applied", False)),
            "post_tp1_stop_price": float(getattr(session, "post_tp1_stop_price", 0.0) or 0.0),
            "locked_floor_price": float(getattr(session, "locked_floor_price", 0.0) or 0.0),
            "active_soft_stop_price": float(getattr(session, "active_soft_stop_price", 0.0) or 0.0),
            "active_hard_stop_price": float(getattr(session, "active_hard_stop_price", 0.0) or 0.0),
            "cross_asset_soft_stop_symbol": str(getattr(session, "cross_asset_soft_stop_symbol", "") or ""),
            "cross_asset_entry_price": float(getattr(session, "cross_asset_entry_price", 0.0) or 0.0),
            "cross_asset_entry_time": float(getattr(session, "cross_asset_entry_time", 0.0) or 0.0),
            "cross_asset_peak_adverse_pct": max(0.0, float(getattr(session, "cross_asset_peak_adverse_pct", 0.0) or 0.0)),
            "soft_stop_breach_since": float(getattr(session, "soft_stop_breach_since", 0.0) or 0.0),
            "soft_stop_last_breach_price": float(getattr(session, "soft_stop_last_breach_price", 0.0) or 0.0),
            "exchange_hard_stop_buffer_usd": float(getattr(session, "exchange_hard_stop_buffer_usd", 0.0) or 0.0),
            "exchange_hard_stop_min_buffer_usd": float(getattr(session, "exchange_hard_stop_min_buffer_usd", 0.0) or 0.0),
            "exchange_hard_stop_atr_buffer_usd": float(getattr(session, "exchange_hard_stop_atr_buffer_usd", 0.0) or 0.0),
            "exchange_hard_stop_r_buffer_usd": float(getattr(session, "exchange_hard_stop_r_buffer_usd", 0.0) or 0.0),
            "exchange_hard_stop_atr_value": float(getattr(session, "exchange_hard_stop_atr_value", 0.0) or 0.0),
            "trailing_timeframe": str(getattr(session, "trailing_timeframe", "15m") or "15m"),
            "trailing_atr_period": int(getattr(session, "trailing_atr_period", 14) or 14),
            "trailing_atr_lookback_bars": int(getattr(session, "trailing_atr_lookback_bars", 200) or 200),
            "trailing_soft_atr_mult": float(getattr(session, "trailing_soft_atr_mult", 2.5) or 2.5),
            "trailing_hard_atr_mult": float(getattr(session, "trailing_hard_atr_mult", 3.5) or 3.5),
            "trailing_highest_close": float(getattr(session, "trailing_highest_close", 0.0) or 0.0),
            "trailing_lowest_close": float(getattr(session, "trailing_lowest_close", 0.0) or 0.0),
            "trailing_soft_stop_price": float(getattr(session, "trailing_soft_stop_price", 0.0) or 0.0),
            "trailing_hard_stop_price": float(getattr(session, "trailing_hard_stop_price", 0.0) or 0.0),
            "trailing_last_bar_ms": int(getattr(session, "trailing_last_bar_ms", 0) or 0),
            "trailing_last_close_price": float(getattr(session, "trailing_last_close_price", 0.0) or 0.0),
            "position_basis_confidence_raw": extract_raw_confidence_value(getattr(session, "position_basis_confidence_raw", None)),
            "position_basis_validity": max(0.0, min(1.0, float(getattr(session, "position_basis_validity", 0.0) or 0.0))),
            "basis_profit_observation_active": bool(getattr(session, "basis_profit_observation_active", False)),
            "basis_profit_observation_started_at": float(getattr(session, "basis_profit_observation_started_at", 0.0) or 0.0),
            "basis_profit_observation_basis_start": float(getattr(session, "basis_profit_observation_basis_start", 0.0) or 0.0),
            "position_management": session.position_management.to_dict() if isinstance(getattr(session, "position_management", None), PositionManagementPlan) else None,
        }
