"""Risk-session state file: load, persist, clear and decode the persisted session."""

import json
import time
from pathlib import Path
from typing import Any, Optional

from market_agent.calibration import extract_raw_confidence_value
from market_agent.models import (
    RiskSession,
)
from market_agent.positions import snapshot_has_open_position
from market_agent.risk_engine.origin_trace import (  # re-exported: callers import them from here
    ORIGIN_TRACE_ATTR,
    stamp_origin_trace,
)
from market_agent.symbols import canonicalize_execution_symbol


class RiskSessionPersistenceMixin:
    """Risk-session state file: load, persist, clear and decode the persisted session."""

    def _risk_session_state_file_path(self) -> Optional[Path]:
        if not bool(getattr(self, "risk_session_state_enabled", False)):
            return None
        raw_path = getattr(self, "risk_session_state_path", None)
        if raw_path is None:
            return None
        try:
            return Path(raw_path)
        except TypeError:
            return None

    def _risk_session_from_state_payload(self, payload: Any, position_snapshot: dict) -> Optional[RiskSession]:
        data = payload if isinstance(payload, dict) else {}
        if not data or not snapshot_has_open_position(position_snapshot):
            return None
        state_symbol = canonicalize_execution_symbol(data.get("symbol", "") or "")
        snapshot_symbol = canonicalize_execution_symbol(position_snapshot.get("symbol", "") or getattr(self, "symbol", "") or "")
        if state_symbol and snapshot_symbol and state_symbol != snapshot_symbol:
            return None
        state_side = str(data.get("side", "") or "")
        snapshot_side = str(position_snapshot.get("side", "") or "")
        if state_side not in {"long", "short"} or snapshot_side not in {"long", "short"} or state_side != snapshot_side:
            return None
        position_management = self._risk_management_plan_from_dict(
            data.get("position_management"),
            float(data.get("initial_entry_price", 0.0) or 0.0),
            float(data.get("stop_loss_price", data.get("initial_stop_price", 0.0)) or 0.0),
            int(position_snapshot.get("leverage", 0) or 0),
        )
        completed_keys = list(data.get("completed_leg_keys") or data.get("executed_leg_names") or [])
        session = RiskSession(
            plan_name=str(data.get("plan_name", "") or "startup_persisted_restore"),
            side=state_side,
            stop_loss_price=float(data.get("stop_loss_price", 0.0) or 0.0),
            start_time=float(data.get("start_time", 0.0) or time.time()),
            baseline_size=float(data.get("baseline_size", position_snapshot.get("size", 0.0)) or 0.0),
            position_management=position_management,
            expected_size=float(data.get("expected_size", position_snapshot.get("size", 0.0)) or 0.0),
            initial_size_abs=float(data.get("initial_size_abs", 0.0) or abs(float(position_snapshot.get("size", 0.0) or 0.0))),
            take_profit_legs=[self._risk_exit_leg_from_dict(item) for item in list(data.get("take_profit_legs") or [])],
            stop_loss_legs=[self._risk_exit_leg_from_dict(item) for item in list(data.get("stop_loss_legs") or [])],
            runtimes={},
            history_seconds=float(data.get("history_seconds", getattr(self, "price_history_seconds", 1800)) or getattr(self, "price_history_seconds", 1800)),
            executed_leg_names=set(str(item) for item in completed_keys if str(item or "")),
            resting_exit_orders=[dict(item) for item in list(data.get("resting_exit_orders") or []) if isinstance(item, dict)],
            use_resting_exit_orders=bool(data.get("use_resting_exit_orders", False)),
            take_profit_legs_scale_from_initial_size=bool(data.get("take_profit_legs_scale_from_initial_size", False)),
            staged_exit_enabled=bool(data.get("staged_exit_enabled", False)),
            staged_exit_size_basis_abs=float(data.get("staged_exit_size_basis_abs", 0.0) or 0.0),
            tp1_completed_size_abs=float(data.get("tp1_completed_size_abs", 0.0) or 0.0),
            tp2_completed_size_abs=float(data.get("tp2_completed_size_abs", 0.0) or 0.0),
            initial_entry_price=float(data.get("initial_entry_price", 0.0) or 0.0),
            initial_stop_price=float(data.get("initial_stop_price", 0.0) or 0.0),
            initial_risk_price_distance=float(data.get("initial_risk_price_distance", 0.0) or 0.0),
            tp1_price=float(data.get("tp1_price", 0.0) or 0.0),
            tp2_price=float(data.get("tp2_price", 0.0) or 0.0),
            tp1_hit=bool(data.get("tp1_hit", False)),
            tp2_hit=bool(data.get("tp2_hit", False)),
            tp1_hit_at=float(data.get("tp1_hit_at", 0.0) or 0.0),
            tp2_hit_at=float(data.get("tp2_hit_at", 0.0) or 0.0),
            staged_exit_liquidity_band=str(data.get("staged_exit_liquidity_band", "") or ""),
            max_favorable_excursion_r=max(0.0, float(data.get("max_favorable_excursion_r", 0.0) or 0.0)),
            tp1_no_follow_through_applied=bool(data.get("tp1_no_follow_through_applied", False)),
            tp1_no_follow_through_at=float(data.get("tp1_no_follow_through_at", 0.0) or 0.0),
            tp2_no_continuation_applied=bool(data.get("tp2_no_continuation_applied", False)),
            post_tp1_stop_price=float(data.get("post_tp1_stop_price", 0.0) or 0.0),
            locked_floor_price=float(data.get("locked_floor_price", 0.0) or 0.0),
            active_soft_stop_price=float(data.get("active_soft_stop_price", 0.0) or 0.0),
            active_hard_stop_price=float(data.get("active_hard_stop_price", 0.0) or 0.0),
            cross_asset_soft_stop_symbol=str(data.get("cross_asset_soft_stop_symbol", "") or ""),
            cross_asset_entry_price=float(data.get("cross_asset_entry_price", 0.0) or 0.0),
            cross_asset_entry_time=float(data.get("cross_asset_entry_time", 0.0) or 0.0),
            cross_asset_peak_adverse_pct=max(0.0, float(data.get("cross_asset_peak_adverse_pct", 0.0) or 0.0)),
            soft_stop_breach_since=float(data.get("soft_stop_breach_since", 0.0) or 0.0),
            soft_stop_last_breach_price=float(data.get("soft_stop_last_breach_price", 0.0) or 0.0),
            exchange_hard_stop_buffer_usd=float(data.get("exchange_hard_stop_buffer_usd", 0.0) or 0.0),
            exchange_hard_stop_min_buffer_usd=float(data.get("exchange_hard_stop_min_buffer_usd", 0.0) or 0.0),
            exchange_hard_stop_atr_buffer_usd=float(data.get("exchange_hard_stop_atr_buffer_usd", 0.0) or 0.0),
            exchange_hard_stop_r_buffer_usd=float(data.get("exchange_hard_stop_r_buffer_usd", 0.0) or 0.0),
            exchange_hard_stop_atr_value=float(data.get("exchange_hard_stop_atr_value", 0.0) or 0.0),
            trailing_timeframe=str(data.get("trailing_timeframe", "15m") or "15m"),
            trailing_atr_period=int(data.get("trailing_atr_period", 14) or 14),
            trailing_atr_lookback_bars=int(data.get("trailing_atr_lookback_bars", 200) or 200),
            trailing_soft_atr_mult=float(data.get("trailing_soft_atr_mult", 2.5) or 2.5),
            trailing_hard_atr_mult=float(data.get("trailing_hard_atr_mult", 3.5) or 3.5),
            trailing_highest_close=float(data.get("trailing_highest_close", 0.0) or 0.0),
            trailing_lowest_close=float(data.get("trailing_lowest_close", 0.0) or 0.0),
            trailing_soft_stop_price=float(data.get("trailing_soft_stop_price", 0.0) or 0.0),
            trailing_hard_stop_price=float(data.get("trailing_hard_stop_price", 0.0) or 0.0),
            trailing_last_bar_ms=int(data.get("trailing_last_bar_ms", 0) or 0),
            trailing_last_close_price=float(data.get("trailing_last_close_price", 0.0) or 0.0),
            position_basis_confidence_raw=extract_raw_confidence_value(data.get("position_basis_confidence_raw")),
            position_basis_validity=max(0.0, min(1.0, float(data.get("position_basis_validity", 0.0) or 0.0))),
            basis_profit_observation_active=bool(data.get("basis_profit_observation_active", False)),
            basis_profit_observation_started_at=float(data.get("basis_profit_observation_started_at", 0.0) or 0.0),
            basis_profit_observation_basis_start=float(data.get("basis_profit_observation_basis_start", 0.0) or 0.0),
        )
        if bool(getattr(session, "staged_exit_enabled", False)) and not bool(getattr(session, "tp2_hit", False)):
            apply_stop_buffer = True
            if bool(getattr(session, "tp1_hit", False)):
                soft_stop = max(0.0, float(getattr(session, "post_tp1_stop_price", 0.0) or getattr(session, "active_soft_stop_price", 0.0) or 0.0))
                stop_name = "stage_post_tp1_stop"
                stop_note = "staged_post_tp1_soft_stop"
            else:
                active_soft = max(0.0, float(getattr(session, "active_soft_stop_price", 0.0) or 0.0))
                if bool(getattr(session, "tp1_no_follow_through_applied", False)) and active_soft > 0.0:
                    soft_stop = active_soft
                    apply_stop_buffer = False
                else:
                    soft_stop = max(0.0, float(getattr(session, "initial_stop_price", 0.0) or active_soft or getattr(session, "stop_loss_price", 0.0) or 0.0))
                stop_name = "stage_initial_stop"
                stop_note = "staged_initial_soft_stop"
            if soft_stop > 0.0:
                self._set_stage_soft_hard_stop(
                    session,
                    soft_stop,
                    name=stop_name,
                    note=stop_note,
                    apply_hard_buffer=apply_stop_buffer,
                )
        self._normalize_risk_session_size_state(session)
        setattr(session, "risk_entry_source", str(data.get("risk_entry_source", data.get("anchor_source", "")) or "persisted_state"))
        stamp_origin_trace(session, str(data.get(ORIGIN_TRACE_ATTR, "") or ""))
        return session

    def _load_risk_session_state_payload(self) -> Optional[dict]:
        path = self._risk_session_state_file_path()
        if path is None or not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            self._audit_event("risk_session_state_load_failed", {"path": str(path), "error": str(exc)})
            return None
        return payload if isinstance(payload, dict) else None

    def _persist_risk_session_state(self) -> None:
        path = self._risk_session_state_file_path()
        session = getattr(self, "risk_session", None)
        if path is None:
            return
        if session is None:
            self._clear_risk_session_state()
            return
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_name(f"{path.name}.tmp")
            tmp_path.write_text(json.dumps(self._risk_session_state_payload(session), ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8")
            tmp_path.replace(path)
        except Exception as exc:
            self._audit_event("risk_session_state_persist_failed", {"path": str(path), "error": str(exc)})

    def _clear_risk_session_state(self) -> None:
        path = self._risk_session_state_file_path()
        if path is None:
            return
        try:
            if path.exists():
                path.unlink()
        except Exception as exc:
            self._audit_event("risk_session_state_clear_failed", {"path": str(path), "error": str(exc)})
