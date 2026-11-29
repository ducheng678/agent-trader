import contextlib
import json
import os
import statistics
import threading
import time
from collections import deque
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_DOWN
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from market_agent.calibration import extract_raw_confidence_value
from market_agent.constants import MANAGEMENT_EXPOSURE_ACTION_VALUES
from market_agent.exchange import HyperliquidExecutor
from market_agent.market_profiles import InstrumentMarketProfile
from market_agent.ops import structured_logging, trader_metrics
from market_agent.models import (
    SCENARIO_RUNTIME_KEY,
    Condition,
    ExitLeg,
    ManagementDecision,
    PendingEntryOrderSession,
    PositionManagementPlan,
    PositionManagementSession,
    RiskSession,
    ScenarioRuntime,
    StrategyDecision,
)
from market_agent.playbook import GenericPlaybook
from market_agent.positions import snapshot_has_open_position
from market_agent.presentation import _status_format_price
from market_agent.runtime_views import (
    build_effective_target_position,
    build_empty_management_decision,
    build_management_exposure_entry_decision,
    compare_position_management_plans,
    position_management_plan_has_content,
)
from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import format_query_amount, safe_float
from market_agent.risk_engine import RiskEngineMixin
from market_agent.risk_engine.origin_trace import (  # re-exported: callers import them from here
    ORIGIN_TRACE_ATTR,
    bound_origin_trace,
    origin_trace_of,
    stamp_origin_trace,
)
from market_agent.risk_session import RiskSessionPartsMixin
from market_agent.risk_session.locking import holds_risk_state_lock




class RiskSessionMixin(RiskSessionPartsMixin, RiskEngineMixin):
    def _cross_asset_soft_stop_symbol(self) -> str:
        return canonicalize_execution_symbol(
            str(getattr(self, "risk_cross_asset_soft_stop_symbol", "") or "").strip()
        )

    def _cross_asset_soft_stop_cache_snapshot(self) -> Dict[str, Any]:
        lock = getattr(self, "_cross_asset_soft_stop_lock", None)
        cache = getattr(self, "_cross_asset_soft_stop_cache", None)
        if lock is None or cache is None:
            return {}
        with lock:
            return dict(cache)

    def _ensure_cross_asset_soft_stop_poller(self) -> None:
        if not bool(getattr(self, "risk_cross_asset_soft_stop_enabled", False)):
            return
        symbol = self._cross_asset_soft_stop_symbol()
        if not symbol:
            return
        if getattr(self, "_cross_asset_soft_stop_lock", None) is None:
            self._cross_asset_soft_stop_lock = threading.Lock()
        if getattr(self, "_cross_asset_soft_stop_stop_event", None) is None:
            self._cross_asset_soft_stop_stop_event = threading.Event()
        if getattr(self, "_cross_asset_soft_stop_cache", None) is None:
            self._cross_asset_soft_stop_cache = {}
        thread = getattr(self, "_cross_asset_soft_stop_thread", None)
        if thread is not None and thread.is_alive():
            return
        stop_event = self._cross_asset_soft_stop_stop_event
        stop_event.clear()
        thread = threading.Thread(
            target=self._cross_asset_soft_stop_poll_loop,
            name="cross-asset-soft-stop",
            daemon=True,
        )
        self._cross_asset_soft_stop_thread = thread
        thread.start()

    def _shutdown_cross_asset_soft_stop_poller(self) -> None:
        stop_event = getattr(self, "_cross_asset_soft_stop_stop_event", None)
        if stop_event is not None:
            stop_event.set()
        thread = getattr(self, "_cross_asset_soft_stop_thread", None)
        if thread is not None and thread.is_alive():
            try:
                thread.join(timeout=1.0)
            except Exception:
                pass
        self._cross_asset_soft_stop_thread = None

    def _cross_asset_soft_stop_poll_loop(self) -> None:
        interval = max(1.0, float(getattr(self, "risk_cross_asset_soft_stop_poll_seconds", 10.0) or 10.0))
        stop_event = getattr(self, "_cross_asset_soft_stop_stop_event", None)
        while stop_event is not None and not stop_event.is_set():
            symbol = self._cross_asset_soft_stop_symbol()
            now = time.time()
            if not symbol:
                if stop_event.wait(interval):
                    break
                continue
            try:
                price = safe_float(self.reader.get_mid_price(symbol), None)
                if price is not None and price > 0.0:
                    payload = {
                        "symbol": symbol,
                        "price": float(price),
                        "updated_at": now,
                        "error": "",
                    }
                else:
                    payload = {
                        "symbol": symbol,
                        "price": 0.0,
                        "updated_at": 0.0,
                        "error": "missing_price",
                        "error_at": now,
                    }
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                payload = {
                    "symbol": symbol,
                    "price": 0.0,
                    "updated_at": 0.0,
                    "error": str(exc),
                    "error_at": now,
                }
            lock = getattr(self, "_cross_asset_soft_stop_lock", None)
            if lock is not None:
                with lock:
                    if payload.get("error"):
                        previous = dict(getattr(self, "_cross_asset_soft_stop_cache", {}) or {})
                        if safe_float(previous.get("price"), 0.0) and float(previous.get("updated_at", 0.0) or 0.0) > 0.0:
                            previous["error"] = payload.get("error", "")
                            previous["error_at"] = payload.get("error_at", now)
                            previous["symbol"] = symbol
                            payload = previous
                    self._cross_asset_soft_stop_cache = payload
            if stop_event.wait(interval):
                break

    def _risk_session_cross_asset_soft_stop_adjustment(
        self,
        rs: RiskSession,
        *,
        base_soft_stop: float,
        side: str,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "enabled": False,
            "base_soft_stop_price": float(base_soft_stop or 0.0),
            "effective_soft_stop_price": float(base_soft_stop or 0.0),
            "buffer_r": 0.0,
            "buffer_usd": 0.0,
        }
        if not bool(getattr(self, "risk_cross_asset_soft_stop_enabled", False)):
            return payload
        if side not in {"long", "short"} or base_soft_stop <= 0.0:
            return payload
        self._initialize_risk_session_cross_asset_reference(rs)
        symbol = self._cross_asset_soft_stop_symbol()
        entry_price = safe_float(getattr(rs, "cross_asset_entry_price", 0.0), 0.0) or 0.0
        session_symbol = canonicalize_execution_symbol(getattr(rs, "cross_asset_soft_stop_symbol", "") or "")
        if not symbol or session_symbol != symbol or entry_price <= 0.0:
            return payload
        cache = self._cross_asset_soft_stop_cache_snapshot()
        current_price = safe_float(cache.get("price"), None)
        updated_at = float(cache.get("updated_at", 0.0) or 0.0)
        max_age = max(1.0, float(getattr(self, "risk_cross_asset_soft_stop_cache_max_age_seconds", 30.0) or 30.0))
        now = time.time()
        if (
            canonicalize_execution_symbol(cache.get("symbol", "") or "") != symbol
            or current_price is None
            or current_price <= 0.0
            or updated_at <= 0.0
            or now - updated_at > max_age
        ):
            payload.update(
                {
                    "enabled": True,
                    "symbol": symbol,
                    "entry_price": entry_price,
                    "current_price": current_price or 0.0,
                    "cache_age_seconds": max(0.0, now - updated_at) if updated_at > 0.0 else 0.0,
                    "status": "cache_unavailable",
                }
            )
            return payload
        move_pct = (float(current_price) / entry_price - 1.0) * 100.0
        current_adverse_pct = max(0.0, move_pct if side == "long" else -move_pct)
        previous_peak = max(0.0, float(getattr(rs, "cross_asset_peak_adverse_pct", 0.0) or 0.0))
        peak_adverse_pct = max(previous_peak, current_adverse_pct)
        if peak_adverse_pct > previous_peak:
            rs.cross_asset_peak_adverse_pct = peak_adverse_pct
            last_persist = float(getattr(self, "_cross_asset_soft_stop_peak_persist_at", 0.0) or 0.0)
            if now - last_persist >= 30.0:
                self._cross_asset_soft_stop_peak_persist_at = now
                persist_state = getattr(self, "_persist_risk_session_state", None)
                if callable(persist_state):
                    try:
                        persist_state()
                    except Exception:
                        pass
        release_pct = max(0.0, float(getattr(self, "risk_cross_asset_soft_stop_release_pct", 0.05) or 0.0))
        if release_pct > 0.0 and current_adverse_pct <= max(0.0, peak_adverse_pct - release_pct):
            buffer_basis_pct = min(peak_adverse_pct, current_adverse_pct + release_pct * 0.5)
        else:
            buffer_basis_pct = peak_adverse_pct
        start_pct = max(0.0, float(getattr(self, "risk_cross_asset_soft_stop_start_pct", 0.04) or 0.0))
        full_pct = max(start_pct + 1e-9, float(getattr(self, "risk_cross_asset_soft_stop_full_pct", 0.14) or 0.14))
        max_buffer_r = max(0.0, float(getattr(self, "risk_cross_asset_soft_stop_max_buffer_r", 0.20) or 0.0))
        strength = min(1.0, max(0.0, (buffer_basis_pct - start_pct) / (full_pct - start_pct)))
        buffer_r = strength * max_buffer_r
        risk_distance = max(0.0, float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0))
        buffer_usd = buffer_r * risk_distance
        effective_soft_stop = float(base_soft_stop or 0.0)
        if buffer_usd > 0.0:
            if side == "long":
                effective_soft_stop = max(0.0, effective_soft_stop - buffer_usd)
            else:
                effective_soft_stop = effective_soft_stop + buffer_usd
        payload.update(
            {
                "enabled": True,
                "status": "ok",
                "symbol": symbol,
                "entry_price": entry_price,
                "entry_time": float(getattr(rs, "cross_asset_entry_time", 0.0) or 0.0),
                "current_price": float(current_price),
                "current_price_updated_at": updated_at,
                "cache_age_seconds": max(0.0, now - updated_at),
                "move_pct": move_pct,
                "current_adverse_pct": current_adverse_pct,
                "peak_adverse_pct": peak_adverse_pct,
                "buffer_basis_pct": buffer_basis_pct,
                "release_pct": release_pct,
                "start_pct": start_pct,
                "full_pct": full_pct,
                "max_buffer_r": max_buffer_r,
                "buffer_r": buffer_r,
                "buffer_usd": buffer_usd,
                "effective_soft_stop_price": effective_soft_stop,
            }
        )
        return payload

    def _build_fallback_staged_risk_session(self, decision: StrategyDecision, position_after: dict, plan_name: str) -> Optional[RiskSession]:
        entry_price = safe_float(position_after.get("entry_price"), 0.0) or safe_float(position_after.get("mid_price"), 0.0) or 0.0
        management_plan = PositionManagementPlan(
            execute_now=False,
            action_decision=ManagementDecision(
                **{
                    **build_empty_management_decision().to_dict(),
                    "entry_price": entry_price,
                    "stop_loss_price": float(decision.stop_loss_price or 0.0),
                    "leverage": int(decision.requested_leverage or 0),
                }
            ),
            scenario=None,
        )
        return self._build_staged_risk_session_from_stop(
            position_after=position_after,
            plan_name=plan_name,
            initial_entry_price=entry_price,
            stop_loss_price=float(decision.stop_loss_price or 0.0),
            position_management=management_plan,
            risk_entry_source="position_entry_price",
        )
    def _build_management_session(self, plan: PositionManagementPlan, position_after: dict, plan_name: str) -> Optional[RiskSession]:
        if not snapshot_has_open_position(position_after):
            return None
        decision = getattr(plan, "action_decision", None)
        action = str(getattr(decision, "action", "") or "")
        plan_entry = safe_float(getattr(decision, "entry_price", 0.0), 0.0) or 0.0
        position_entry = safe_float(position_after.get("entry_price"), 0.0) or safe_float(position_after.get("mid_price"), 0.0) or 0.0
        ref = plan_entry if action in {"no_change", "add_to_long", "add_to_short"} and plan_entry > 0.0 else position_entry
        risk_entry_source = "strategy_entry_price" if action in {"no_change", "add_to_long", "add_to_short"} and plan_entry > 0.0 else "position_entry_price"
        stop_loss_price = max(0.0, float(getattr(decision, "stop_loss_price", 0.0) or 0.0))
        tp1_protect_price = position_entry if action == "no_change" and plan_entry > 0.0 and position_entry > 0.0 else 0.0
        return self._build_staged_risk_session_from_stop(
            position_after=position_after,
            plan_name=plan_name,
            initial_entry_price=ref,
            stop_loss_price=stop_loss_price,
            position_management=plan,
            risk_entry_source=risk_entry_source,
            tp1_position_entry_protect_price=tp1_protect_price,
        )
    def _risk_exchange_hard_stop_buffer_details(self, session: RiskSession) -> Dict[str, float]:
        min_buffer = max(
            0.0,
            float(
                getattr(
                    self,
                    "risk_soft_stop_min_buffer_usd",
                    getattr(self, "risk_exchange_hard_stop_min_buffer_usd", 0.0),
                )
                or 0.0
            ),
        )
        atr_multiple = max(
            0.0,
            float(
                getattr(
                    self,
                    "risk_soft_stop_atr_multiple",
                    getattr(self, "risk_exchange_hard_stop_atr_multiple", 0.0),
                )
                or 0.0
            ),
        )
        r_multiple = max(
            0.0,
            float(
                getattr(
                    self,
                    "risk_soft_stop_r_multiple",
                    getattr(self, "risk_exchange_hard_stop_r_multiple", 0.0),
                )
                or 0.0
            ),
        )
        risk_distance = max(0.0, float(getattr(session, "initial_risk_price_distance", 0.0) or 0.0))
        r_buffer = risk_distance * r_multiple
        atr_value = 0.0
        atr_buffer = 0.0
        if atr_multiple > 0.0:
            try:
                candles = self._latest_completed_candles_for_risk_session(
                    session,
                    now=time.time(),
                    interval=getattr(session, "trailing_timeframe", "15m"),
                    min_bars=max(int(getattr(session, "trailing_atr_period", 14) or 14) + 5, 24),
                )
                atr = self._atr_from_completed_candles(candles, int(getattr(session, "trailing_atr_period", 14) or 14))
                if atr is not None and atr > 0.0:
                    atr_value = float(atr)
                    atr_buffer = atr_value * atr_multiple
            except Exception:
                atr_value = 0.0
                atr_buffer = 0.0
        buffer_usd = max(min_buffer, atr_buffer, r_buffer)
        return {
            "buffer_usd": buffer_usd,
            "min_buffer_usd": min_buffer,
            "atr_buffer_usd": atr_buffer,
            "r_buffer_usd": r_buffer,
            "atr_value": atr_value,
        }

    def _risk_exchange_hard_stop_price(self, session: RiskSession, soft_stop_price: float) -> float:
        soft = max(0.0, float(soft_stop_price or 0.0))
        if soft <= 0.0:
            return 0.0
        details = self._risk_exchange_hard_stop_buffer_details(session)
        buffer_usd = max(0.0, float(details.get("buffer_usd", 0.0) or 0.0))
        session.exchange_hard_stop_buffer_usd = buffer_usd
        session.exchange_hard_stop_min_buffer_usd = max(0.0, float(details.get("min_buffer_usd", 0.0) or 0.0))
        session.exchange_hard_stop_atr_buffer_usd = max(0.0, float(details.get("atr_buffer_usd", 0.0) or 0.0))
        session.exchange_hard_stop_r_buffer_usd = max(0.0, float(details.get("r_buffer_usd", 0.0) or 0.0))
        session.exchange_hard_stop_atr_value = max(0.0, float(details.get("atr_value", 0.0) or 0.0))
        if session.side == "long":
            hard = max(0.0, soft - buffer_usd)
        elif session.side == "short":
            hard = soft + buffer_usd
        else:
            hard = soft
        return self._align_price_for_symbol(self.symbol, hard)

    def _set_stage_soft_hard_stop(
        self,
        session: RiskSession,
        soft_stop_price: float,
        *,
        name: str,
        note: str,
        apply_hard_buffer: bool = True,
    ) -> None:
        strategy_stop = self._align_price_for_symbol(self.symbol, max(0.0, float(soft_stop_price or 0.0)))
        if apply_hard_buffer:
            soft = self._risk_exchange_hard_stop_price(session, strategy_stop)
        else:
            soft = strategy_stop
            session.exchange_hard_stop_buffer_usd = 0.0
            session.exchange_hard_stop_min_buffer_usd = 0.0
            session.exchange_hard_stop_atr_buffer_usd = 0.0
            session.exchange_hard_stop_r_buffer_usd = 0.0
            session.exchange_hard_stop_atr_value = 0.0
        session.stop_loss_price = soft
        session.active_soft_stop_price = soft
        session.active_hard_stop_price = 0.0
        session.soft_stop_breach_since = 0.0
        session.soft_stop_last_breach_price = 0.0
        session.stop_loss_legs = []

    def _build_staged_risk_session_from_stop(
        self,
        *,
        position_after: dict,
        plan_name: str,
        initial_entry_price: float,
        stop_loss_price: float,
        position_management: Optional[PositionManagementPlan] = None,
        risk_entry_source: str = "",
        staged_exit_params_override: Optional[Dict[str, Any]] = None,
        tp1_position_entry_protect_price: float = 0.0,
        apply_stop_hard_buffer: bool = True,
    ) -> Optional[RiskSession]:
        if not snapshot_has_open_position(position_after):
            return None
        side = str(position_after.get("side", "flat") or "flat")
        entry_price = max(0.0, float(initial_entry_price or 0.0))
        stop_price = max(0.0, float(stop_loss_price or 0.0))
        if side not in {"long", "short"} or entry_price <= 0.0 or stop_price <= 0.0:
            return None
        risk_distance = abs(entry_price - stop_price)
        if risk_distance <= 0.0:
            return None
        symbol = canonicalize_execution_symbol(position_after.get("symbol", "") or getattr(self, "symbol", "") or "")
        staged_exit_params = dict(staged_exit_params_override) if isinstance(staged_exit_params_override, dict) else self._staged_exit_params_for_symbol(symbol)
        staged_legs = self._build_risk_session_stage_exit_legs(
            side=side,
            entry_price=entry_price,
            stop_loss_price=stop_price,
            staged_exit_params=staged_exit_params,
        )
        if staged_legs is None:
            return None
        take_profit_legs, stop_loss_legs = staged_legs
        tp1_price = self._price_from_r_multiple(side, entry_price, risk_distance, float(staged_exit_params.get("tp1_r_multiple", 1.0) or 1.0))
        tp2_price = self._price_from_r_multiple(side, entry_price, risk_distance, float(staged_exit_params.get("tp2_r_multiple", 2.0) or 2.0))
        if tp1_price <= 0.0 or tp2_price <= 0.0:
            return None
        tp1_price = self._protect_stage_tp1_against_position_entry(
            side=side,
            take_profit_legs=take_profit_legs,
            tp1_price=tp1_price,
            position_entry_price=tp1_position_entry_protect_price,
        )
        post_tp1_stop_r_multiple = float(staged_exit_params.get("post_tp1_stop_r_multiple", -0.40) or -0.40)
        post_tp2_locked_r_multiple = float(staged_exit_params.get("post_tp2_locked_r_multiple", 1.0) or 1.0)
        post_tp1_stop_price = self._price_from_r_multiple(side, entry_price, risk_distance, post_tp1_stop_r_multiple)
        locked_floor_price = self._price_from_r_multiple(side, entry_price, risk_distance, post_tp2_locked_r_multiple)
        baseline_size = float(position_after.get("size", 0.0) or 0.0)
        session = RiskSession(
            plan_name=plan_name,
            side=side,
            stop_loss_price=stop_price,
            start_time=time.time(),
            baseline_size=baseline_size,
            position_management=position_management,
            expected_size=baseline_size,
            initial_size_abs=abs(baseline_size),
            take_profit_legs=take_profit_legs,
            stop_loss_legs=stop_loss_legs,
            runtimes={},
            history_seconds=float(getattr(self, "price_history_seconds", 1800) or 1800),
            take_profit_legs_scale_from_initial_size=True,
            staged_exit_enabled=True,
            staged_exit_size_basis_abs=abs(baseline_size),
            initial_entry_price=entry_price,
            initial_stop_price=stop_price,
            initial_risk_price_distance=risk_distance,
            tp1_price=tp1_price,
            tp2_price=tp2_price,
            staged_exit_liquidity_band=str(staged_exit_params.get("liquidity_band", "") or ""),
            post_tp1_stop_price=post_tp1_stop_price,
            locked_floor_price=locked_floor_price,
            trailing_timeframe=str(getattr(self, "risk_trailing_timeframe", "15m") or "15m"),
            trailing_atr_period=int(getattr(self, "risk_trailing_atr_period", 14) or 14),
            trailing_atr_lookback_bars=int(getattr(self, "risk_trailing_atr_lookback_bars", 200) or 200),
            trailing_soft_atr_mult=float(staged_exit_params.get("trailing_soft_atr_multiple", 2.5) or 2.5),
            trailing_hard_atr_mult=float(staged_exit_params.get("trailing_hard_atr_multiple", 3.5) or 3.5),
        )
        self._set_stage_soft_hard_stop(
            session,
            stop_price,
            name="stage_initial_stop",
            note="staged_initial_soft_stop",
            apply_hard_buffer=apply_stop_hard_buffer,
        )
        basis_state = self._current_position_basis_state(side) if hasattr(self, "_current_position_basis_state") else {}
        basis_raw = extract_raw_confidence_value((basis_state or {}).get("position_basis_confidence_raw"))
        if basis_raw is not None:
            session.position_basis_confidence_raw = basis_raw
            session.position_basis_validity = max(0.0, min(1.0, float((basis_state or {}).get("position_basis_validity", 1.0) or 0.0)))
        setattr(session, "risk_entry_source", str(risk_entry_source or ""))
        self._ensure_cross_asset_soft_stop_poller()
        self._initialize_risk_session_cross_asset_reference(session)
        return session
    def _set_position_management_session_from_plan(self, plan: PositionManagementPlan, position_snapshot: dict, plan_name: str) -> None:
        current_session = getattr(self, "position_management_session", None)
        current_plan = getattr(current_session, "position_management", None) if current_session is not None else None
        if (
            current_session is not None
            and current_plan is not None
            and not current_session.scenarios_completed()
        ):
            compare_result = compare_position_management_plans(current_plan, plan)
            if not compare_result.get("should_replace", True):
                if isinstance(getattr(self, "current_playbook", None), GenericPlaybook):
                    self.current_playbook.position_management = current_plan
                    self.current_playbook.target_position = build_effective_target_position(self.current_playbook, position_snapshot)
                self._audit_event(
                    "position_management_session_retained",
                    {
                        "plan_name": plan_name,
                        "position_management": current_plan.to_dict(),
                        "incoming_position_management": plan.to_dict(),
                        "position_snapshot": position_snapshot,
                        "compare_result": compare_result,
                    },
                )
                return
            self._audit_event(
                "position_management_session_replaced",
                {
                    "plan_name": plan_name,
                    "position_management": plan.to_dict(),
                    "previous_position_management": current_plan.to_dict(),
                    "position_snapshot": position_snapshot,
                    "compare_result": compare_result,
                },
            )
        self.position_management_session = self._build_position_management_session(plan, position_snapshot, plan_name)
        stamp_origin_trace(self.position_management_session, origin_trace_of(getattr(self, "current_playbook", None)) or None)
    def _log_risk_session_ready(
        self,
        session: Optional[RiskSession],
        *,
        reason: str,
        position_after: Optional[dict] = None,
    ) -> None:
        if session is None:
            return
        tp_items = self._risk_session_leg_log_items(getattr(session, "take_profit_legs", []) or [])
        sl_items = self._risk_session_leg_log_items(getattr(session, "stop_loss_legs", []) or [])
        payload = {
            "reason": str(reason or "unknown"),
            "plan_name": str(getattr(session, "plan_name", "") or ""),
            "side": str(getattr(session, "side", "") or ""),
            "expected_size": float(getattr(session, "expected_size", 0.0) or 0.0),
            "baseline_size": float(getattr(session, "baseline_size", 0.0) or 0.0),
            "initial_size_abs": float(getattr(session, "initial_size_abs", 0.0) or 0.0),
            "staged_exit_size_basis_abs": float(getattr(session, "staged_exit_size_basis_abs", 0.0) or 0.0),
            "initial_entry_price": float(getattr(session, "initial_entry_price", 0.0) or 0.0),
            "initial_stop_price": float(getattr(session, "initial_stop_price", 0.0) or 0.0),
            "initial_risk_price_distance": float(getattr(session, "initial_risk_price_distance", 0.0) or 0.0),
            "tp1_price": float(getattr(session, "tp1_price", 0.0) or 0.0),
            "tp2_price": float(getattr(session, "tp2_price", 0.0) or 0.0),
            "stop_loss_price": float(getattr(session, "stop_loss_price", 0.0) or 0.0),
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
            "tp1_hit": bool(getattr(session, "tp1_hit", False)),
            "tp2_hit": bool(getattr(session, "tp2_hit", False)),
            "tp1_no_follow_through_applied": bool(getattr(session, "tp1_no_follow_through_applied", False)),
            "tp1_no_follow_through_at": float(getattr(session, "tp1_no_follow_through_at", 0.0) or 0.0),
            "position_basis_confidence_raw": extract_raw_confidence_value(getattr(session, "position_basis_confidence_raw", None)),
            "position_basis_validity": max(0.0, min(1.0, float(getattr(session, "position_basis_validity", 0.0) or 0.0))),
            "take_profit_legs": tp_items,
            "stop_loss_legs": sl_items,
            "resting_exit_orders_count": len(list(getattr(session, "resting_exit_orders", []) or [])),
            "use_resting_exit_orders": bool(getattr(session, "use_resting_exit_orders", False)),
            "trailing": {
                "timeframe": str(getattr(session, "trailing_timeframe", "") or ""),
                "atr_period": int(getattr(session, "trailing_atr_period", 0) or 0),
                "atr_lookback_bars": int(getattr(session, "trailing_atr_lookback_bars", 0) or 0),
                "soft_atr_mult": float(getattr(session, "trailing_soft_atr_mult", 0.0) or 0.0),
                "hard_atr_mult": float(getattr(session, "trailing_hard_atr_mult", 0.0) or 0.0),
                "soft_stop_price": float(getattr(session, "trailing_soft_stop_price", 0.0) or 0.0),
                "hard_stop_price": float(getattr(session, "trailing_hard_stop_price", 0.0) or 0.0),
            },
        }
        if isinstance(position_after, dict):
            payload["position_after_side"] = str(position_after.get("side", "") or "")
            payload["position_after_size"] = float(position_after.get("size", 0.0) or 0.0)
            payload["position_after_entry_price"] = float(position_after.get("entry_price", 0.0) or 0.0)
            payload["position_after_mid_price"] = float(position_after.get("mid_price", 0.0) or 0.0)

        print(
            "[risk_session_ready] "
            f"reason={payload['reason']} "
            f"plan={payload['plan_name'] or 'unknown'} "
            f"side={payload['side'] or 'unknown'} "
            f"size={format_query_amount(abs(payload['expected_size']))} "
            f"entry0={_status_format_price(payload['initial_entry_price']) or 'n/a'} "
            f"stop0={_status_format_price(payload['initial_stop_price']) or 'n/a'} "
            f"R={_status_format_price(payload['initial_risk_price_distance']) or 'n/a'} "
            f"tp1={_status_format_price(payload['tp1_price']) or 'n/a'} "
            f"tp2={_status_format_price(payload['tp2_price']) or 'n/a'} "
            f"sl={_status_format_price(payload['stop_loss_price']) or 'n/a'} "
            f"soft_sl={_status_format_price(payload['active_soft_stop_price']) or 'n/a'} "
            f"soft_buf={_status_format_price(payload['exchange_hard_stop_buffer_usd']) or 'n/a'} "
            f"hits=tp1:{payload['tp1_hit']}/tp2:{payload['tp2_hit']} "
            f"tp_legs={self._risk_session_leg_brief(tp_items)} "
            f"sl_legs={self._risk_session_leg_brief(sl_items)} "
            f"orders={payload['resting_exit_orders_count']} "
            f"trailing={payload['trailing']['timeframe']}/ATR{payload['trailing']['atr_period']}"
            f"/{format_query_amount(payload['trailing']['soft_atr_mult'])}x"
            f"/{format_query_amount(payload['trailing']['hard_atr_mult'])}x"
        )
        self._print_json_block("risk_session_ready", payload)

    def _maybe_audit_risk_session_market_context(self, snapshot: dict, now: float) -> None:
        session = getattr(self, "risk_session", None)
        if session is None:
            return
        try:
            interval = max(0.0, float(os.getenv("RISK_SESSION_MARK_PRICE_AUDIT_INTERVAL_SECONDS", "3") or 3.0))
        except (TypeError, ValueError):
            interval = 3.0
        if interval <= 0.0:
            return
        if not hasattr(self.reader, "get_market_asset_context"):
            return
        last_at = float(getattr(self, "_last_risk_session_market_context_audit_at", 0.0) or 0.0)
        if now - last_at < interval:
            return
        setattr(self, "_last_risk_session_market_context_audit_at", now)
        payload: Dict[str, Any] = {
            "plan_name": str(getattr(session, "plan_name", "") or ""),
            "symbol": canonicalize_execution_symbol(getattr(self, "symbol", "") or ""),
            "side": str(getattr(session, "side", "") or ""),
            "expected_size": float(getattr(session, "expected_size", 0.0) or 0.0),
            "snapshot_mid_price": safe_float((snapshot or {}).get("mid_price"), None),
            "active_soft_stop_price": float(getattr(session, "active_soft_stop_price", 0.0) or 0.0),
            "active_hard_stop_price": float(getattr(session, "active_hard_stop_price", 0.0) or 0.0),
            "soft_stop_breach_since": float(getattr(session, "soft_stop_breach_since", 0.0) or 0.0),
            "exchange_hard_stop_buffer_usd": float(getattr(session, "exchange_hard_stop_buffer_usd", 0.0) or 0.0),
            "exchange_hard_stop_min_buffer_usd": float(getattr(session, "exchange_hard_stop_min_buffer_usd", 0.0) or 0.0),
            "exchange_hard_stop_atr_buffer_usd": float(getattr(session, "exchange_hard_stop_atr_buffer_usd", 0.0) or 0.0),
            "exchange_hard_stop_r_buffer_usd": float(getattr(session, "exchange_hard_stop_r_buffer_usd", 0.0) or 0.0),
            "exchange_hard_stop_atr_value": float(getattr(session, "exchange_hard_stop_atr_value", 0.0) or 0.0),
            "source": "metaAndAssetCtxs",
            "at": now,
        }
        try:
            market_context = self.reader.get_market_asset_context(getattr(self, "symbol", ""))
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            payload["error"] = str(exc)
            self._audit_event("risk_session_market_context", payload)
            return
        for key in ("markPx", "oraclePx", "midPx", "impactPxs", "premium", "openInterest", "funding"):
            if key in market_context:
                payload[key] = market_context.get(key)
        for key in ("execution_symbol", "dex", "market_name", "asset_name", "asset_index"):
            if key in market_context:
                payload[key] = market_context.get(key)
        self._audit_event("risk_session_market_context", payload)

    def _market_basis_context_for_side(
        self,
        *,
        symbol: str,
        side: str,
        snapshot_mid_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        target_symbol = canonicalize_execution_symbol(symbol or getattr(self, "symbol", "") or "")
        target_side = str(side or "").strip().lower()
        payload: Dict[str, Any] = {
            "available": False,
            "symbol": target_symbol,
            "side": target_side,
        }
        if target_side not in {"long", "short"} or not target_symbol:
            payload["reason"] = "missing_side_or_symbol"
            return payload
        if not hasattr(self.reader, "get_market_asset_context"):
            payload["reason"] = "market_asset_context_unavailable"
            return payload
        try:
            market_context = self.reader.get_market_asset_context(target_symbol)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            payload["reason"] = "market_asset_context_error"
            payload["error"] = str(exc)
            return payload
        if not isinstance(market_context, dict):
            payload["reason"] = "market_asset_context_not_dict"
            return payload
        oracle_px = safe_float(market_context.get("oraclePx"), None)
        mid_px = safe_float(market_context.get("midPx"), None)
        if mid_px is None or mid_px <= 0.0:
            mid_px = safe_float(snapshot_mid_price, None)
        if oracle_px is None or oracle_px <= 0.0 or mid_px is None or mid_px <= 0.0:
            payload["reason"] = "missing_oracle_or_mid"
            payload["oraclePx"] = oracle_px
            payload["midPx"] = mid_px
            return payload
        basis = float(oracle_px) - float(mid_px)
        favorable_basis = basis if target_side == "short" else -basis
        payload.update(
            {
                "available": True,
                "reason": "ok",
                "oraclePx": float(oracle_px),
                "midPx": float(mid_px),
                "basis": basis,
                "favorable_basis": favorable_basis,
                "raw_market_context": {
                    key: market_context.get(key)
                    for key in ("markPx", "oraclePx", "midPx", "impactPxs", "premium", "openInterest", "funding")
                    if key in market_context
                },
            }
        )
        return payload

    def _clear_risk_session_basis_profit_observation(
        self,
        rs: RiskSession,
        *,
        reason: str,
        basis_context: Optional[Dict[str, Any]] = None,
        current_profit_r: Optional[float] = None,
        now: Optional[float] = None,
    ) -> None:
        if not bool(getattr(rs, "basis_profit_observation_active", False)):
            return
        payload = {
            "plan_name": str(getattr(rs, "plan_name", "") or ""),
            "side": str(getattr(rs, "side", "") or ""),
            "reason": str(reason or ""),
            "started_at": float(getattr(rs, "basis_profit_observation_started_at", 0.0) or 0.0),
            "basis_start": float(getattr(rs, "basis_profit_observation_basis_start", 0.0) or 0.0),
            "current_profit_r": current_profit_r,
            "basis_context": dict(basis_context or {}),
            "at": float(now or time.time()),
        }
        rs.basis_profit_observation_active = False
        rs.basis_profit_observation_started_at = 0.0
        rs.basis_profit_observation_basis_start = 0.0
        if getattr(rs, "basis_profit_history", None) is not None:
            rs.basis_profit_history.clear()
        self._audit_event("risk_session_basis_profit_observation_cleared", payload)
        self._persist_risk_session_state()

    def _update_position_protection_metrics(self, snapshot: Any, now: Optional[float] = None) -> None:
        """Feed trader_position_notional_usd / trader_unprotected_position_seconds (never raises)."""
        try:
            if not isinstance(snapshot, dict):
                return
            symbol = canonicalize_execution_symbol(snapshot.get("symbol", "") or getattr(self, "symbol", "") or "")
            if not symbol:
                return
            now_value = float(now if now is not None else time.time())
            since: Dict[str, float] = getattr(self, "_unprotected_position_since", None) or {}
            self._unprotected_position_since = since
            if not snapshot_has_open_position(snapshot):
                since.pop(symbol, None)
                trader_metrics.clear_position(symbol)
                return
            notional = abs(float(snapshot.get("notional_usd", 0.0) or 0.0))
            if self._risk_session_has_resting_stop(symbol):
                since.pop(symbol, None)
                unprotected_seconds = 0.0
            else:
                started = since.setdefault(symbol, now_value)
                unprotected_seconds = max(0.0, now_value - started)
            trader_metrics.set_position(symbol, notional, unprotected_seconds=unprotected_seconds)
        except Exception:
            return

    def _replace_risk_session(self, session: Optional[RiskSession]) -> None:
        previous = getattr(self, "risk_session", None)
        if previous is not None and previous is not session:
            self._cancel_risk_session_resting_orders(previous)
        self.risk_session = session
        if self.risk_session is not None:
            stamp_origin_trace(self.risk_session)
            self._ensure_cross_asset_soft_stop_poller()
            self._initialize_risk_session_cross_asset_reference(self.risk_session)
            sync_basis = getattr(self, "_sync_position_basis_from_session", None)
            if callable(sync_basis):
                sync_basis(self.risk_session, reason="risk_session_replace")
            self._sync_risk_session_resting_orders(self.risk_session)
            self._log_risk_session_ready(self.risk_session, reason="replace")
            self._persist_risk_session_state()
        else:
            self._clear_risk_session_state()
    def _set_pending_entry_order_session(
        self,
        *,
        plan_name: str,
        management_decision: ManagementDecision,
        position_management: PositionManagementPlan,
        post_fill_risk_template: Optional[PositionManagementPlan],
        execution_result: Dict[str, Any],
    ) -> None:
        self.pending_entry_order_session = PendingEntryOrderSession(
            plan_name=plan_name,
            symbol=canonicalize_execution_symbol(self.symbol or ""),
            side="long" if str(management_decision.action or "") == "long" else "short",
            management_decision=management_decision,
            position_management=position_management,
            post_fill_risk_template=post_fill_risk_template,
            oid=int(execution_result.get("oid")) if execution_result.get("oid") is not None else None,
            cloid=str(execution_result.get("cloid", "") or "").strip(),
            limit_price=float(execution_result.get("limit_price", 0.0) or 0.0),
            requested_qty=float(execution_result.get("open_qty", 0.0) or 0.0),
            created_at=time.time(),
        )
        stamp_origin_trace(self.pending_entry_order_session)
        self._audit_event(
            "pending_entry_order_created",
            {
                "plan_name": plan_name,
                "symbol": self.symbol,
                "decision": management_decision.to_dict(),
                "execution_result": execution_result,
            },
        )
    def _cancel_pending_entry_order(self, reason: str) -> Optional[Dict[str, Any]]:
        session = getattr(self, "pending_entry_order_session", None)
        if session is None:
            return None
        executor = self.executor if canonicalize_execution_symbol(self.symbol or "") == canonicalize_execution_symbol(session.symbol or "") else HyperliquidExecutor(self.reader, session.symbol)
        cancel_result = executor.cancel_entry_order(
            oid=session.oid,
            cloid=session.cloid,
            reason=reason,
            plan_name=session.plan_name,
        )
        self._audit_event(
            "pending_entry_order_cancelled",
            {
                "reason": reason,
                "symbol": session.symbol,
                "plan_name": session.plan_name,
                "result": cancel_result,
            },
        )
        self.pending_entry_order_session = None
        return cancel_result
    def _finalize_pending_entry_order_fill(self, position_after: dict, *, source: str) -> None:
        session = getattr(self, "pending_entry_order_session", None)
        if session is None:
            return
        open_orders = self.reader.get_frontend_open_orders(session.symbol)
        if self._pending_entry_order_matches_open_orders(session, open_orders):
            executor = self.executor if canonicalize_execution_symbol(self.symbol or "") == canonicalize_execution_symbol(session.symbol or "") else HyperliquidExecutor(self.reader, session.symbol)
            cancel_result = executor.cancel_entry_order(
                oid=session.oid,
                cloid=session.cloid,
                reason="pending_entry_filled_cancel_residual",
                plan_name=session.plan_name,
            )
            self._audit_event(
                "pending_entry_order_residual_cancelled",
                {
                    "symbol": session.symbol,
                    "plan_name": session.plan_name,
                    "result": cancel_result,
                },
            )
        self.pending_entry_order_session = None
        self._set_risk_session_after_management_decision(
            session.management_decision,
            session.position_management,
            session.post_fill_risk_template,
            position_after,
            session.plan_name,
        )
        self._schedule_next_active_query(position_after)
        self._audit_event(
            "pending_entry_order_filled",
            {
                "source": source,
                "symbol": session.symbol,
                "plan_name": session.plan_name,
                "position_after": position_after,
            },
        )
    @holds_risk_state_lock
    def step_pending_entry_order_session(self, now: float) -> Optional[str]:
        with bound_origin_trace(getattr(self, "pending_entry_order_session", None)):
            return self._step_pending_entry_order_session(now)

    def _step_pending_entry_order_session(self, now: float) -> Optional[str]:
        session = getattr(self, "pending_entry_order_session", None)
        if session is None:
            return None
        symbol = canonicalize_execution_symbol(session.symbol or "")
        if not symbol:
            self.pending_entry_order_session = None
            return None
        snapshot = self.reader.get_position_snapshot(symbol)
        if snapshot_has_open_position(snapshot):
            self._finalize_pending_entry_order_fill(snapshot, source="position_opened")
            return None
        open_orders = self.reader.get_frontend_open_orders(symbol)
        if self._pending_entry_order_matches_open_orders(session, open_orders):
            return None
        self._audit_event(
            "pending_entry_order_missing",
            {
                "symbol": symbol,
                "plan_name": session.plan_name,
                "at": now,
            },
        )
        self.pending_entry_order_session = None
        self._schedule_next_active_query(snapshot)
        return None
    def _completed_candles_for_risk_session(
        self,
        rs: RiskSession,
        *,
        now: float,
        interval: Optional[str] = None,
        min_bars: int = 0,
    ) -> List[Dict[str, Any]]:
        timeframe = str(interval or getattr(rs, "trailing_timeframe", "15m") or "15m").strip().lower() or "15m"
        interval_seconds = self._timeframe_to_seconds(timeframe)
        if interval_seconds <= 0 or not hasattr(self.reader, "get_candles_snapshot"):
            return []
        entry_time = max(0.0, float(getattr(rs, "start_time", 0.0) or 0.0))
        lookback_bars = max(
            int(min_bars or 0),
            int(getattr(rs, "trailing_atr_lookback_bars", 200) or 200),
            int(getattr(rs, "trailing_atr_period", 14) or 14) + 10,
        )
        start_ms = max(
            0,
            int((entry_time - (lookback_bars * interval_seconds)) * 1000),
        )
        end_ms = max(start_ms + (interval_seconds * 1000), int(float(now or time.time()) * 1000))
        try:
            rows = list(self.reader.get_candles_snapshot(self.symbol, timeframe, start_ms, end_ms) or [])
        except Exception:
            return []
        completed: List[Dict[str, Any]] = []
        now_ms = int(float(now or time.time()) * 1000)
        for row in rows:
            try:
                open_ms = int(row.get("t", 0) or 0)
                close_ms = open_ms + (interval_seconds * 1000)
                if close_ms > now_ms:
                    continue
                completed.append(
                    {
                        "open_ms": open_ms,
                        "close_ms": close_ms,
                        "high": float(row.get("h", 0.0) or 0.0),
                        "low": float(row.get("l", 0.0) or 0.0),
                        "close": float(row.get("c", 0.0) or 0.0),
                    }
                )
            except Exception:
                continue
        return sorted(completed, key=lambda item: int(item.get("close_ms", 0) or 0))
    def _latest_completed_candles_for_risk_session(
        self,
        rs: RiskSession,
        *,
        now: float,
        interval: Optional[str] = None,
        min_bars: int = 0,
        use_trailing_lookback: bool = True,
    ) -> List[Dict[str, Any]]:
        timeframe = str(interval or getattr(rs, "trailing_timeframe", "15m") or "15m").strip().lower() or "15m"
        interval_seconds = self._timeframe_to_seconds(timeframe)
        if interval_seconds <= 0 or not hasattr(self.reader, "get_candles_snapshot"):
            return []
        if use_trailing_lookback:
            lookback_bars = max(
                int(min_bars or 0),
                int(getattr(rs, "trailing_atr_lookback_bars", 200) or 200),
                int(getattr(rs, "trailing_atr_period", 14) or 14) + 10,
            )
        else:
            lookback_bars = max(int(min_bars or 0), 2)
        end_ms = int(float(now or time.time()) * 1000)
        start_ms = max(0, end_ms - ((lookback_bars + 2) * interval_seconds * 1000))
        try:
            rows = list(self.reader.get_candles_snapshot(self.symbol, timeframe, start_ms, end_ms) or [])
        except Exception:
            return []
        now_ms = int(float(now or time.time()) * 1000)
        completed: List[Dict[str, Any]] = []
        for row in rows:
            try:
                open_ms = int(row.get("t", 0) or 0)
                close_ms = open_ms + (interval_seconds * 1000)
                if close_ms > now_ms:
                    continue
                completed.append(
                    {
                        "open_ms": open_ms,
                        "close_ms": close_ms,
                        "high": float(row.get("h", 0.0) or 0.0),
                        "low": float(row.get("l", 0.0) or 0.0),
                        "close": float(row.get("c", 0.0) or 0.0),
                    }
                )
            except Exception:
                continue
        completed = sorted(completed, key=lambda item: int(item.get("close_ms", 0) or 0))
        if len(completed) > lookback_bars:
            completed = completed[-lookback_bars:]
        return completed
    def _profile_normal_liquidity_atr_ref(
        self,
        *,
        symbol: str,
        profile: InstrumentMarketProfile,
        now_utc: datetime,
    ) -> Dict[str, Any]:
        timeframe = str(profile.atr_ref_timeframe or "15m").strip().lower() or "15m"
        interval_seconds = self._timeframe_to_seconds(timeframe)
        period = max(1, int(profile.atr_ref_period or 14))
        completed_close_ms = self._completed_bar_close_ms(now_utc, timeframe)
        cache_key = (
            canonicalize_execution_symbol(symbol or ""),
            profile.name,
            timeframe,
            period,
            int(profile.atr_ref_lookback_days or 0),
            completed_close_ms,
        )
        cached = dict(getattr(self, "atr_ref_cache", {}).get(cache_key) or {})
        if cached:
            return cached
        if interval_seconds <= 0 or completed_close_ms <= 0:
            return {"available": False, "code": "invalid_timeframe"}
        start_fetch = time.perf_counter()
        end_ms = int(now_utc.timestamp() * 1000)
        lookback_bars = max(period + 10, int(profile.atr_ref_lookback_bars or 700))
        start_ms = max(0, end_ms - ((lookback_bars + 2) * interval_seconds * 1000))
        try:
            rows = list(self.reader.get_candles_snapshot(symbol, timeframe, start_ms, end_ms) or [])
        except Exception as exc:
            return {"available": False, "code": "fetch_failed", "error": str(exc)}
        fetch_seconds = time.perf_counter() - start_fetch
        candles = self._normalize_completed_candle_rows(rows, interval_seconds=interval_seconds, now_ms=end_ms)
        atr_rows = self._wilder_atr_rows(candles, period)
        zone = self._profile_timezone(profile)
        local_now = now_utc.astimezone(zone)
        sample_dates: List[Any] = []
        for row in reversed(atr_rows):
            atr = row.get("atr")
            if atr is None:
                continue
            local_close = datetime.fromtimestamp(int(row.get("close_ms", 0) or 0) / 1000, tz=timezone.utc).astimezone(zone)
            if local_close >= local_now:
                continue
            if local_close.weekday() >= 5:
                continue
            if not any(window.contains(local_close) for window in list(profile.normal_liquidity_windows or ())):
                continue
            if local_close.date() not in sample_dates:
                sample_dates.append(local_close.date())
            if len(sample_dates) >= max(1, int(profile.atr_ref_lookback_days or 5)):
                break
        sample_date_set = set(sample_dates)
        samples: List[float] = []
        for row in atr_rows:
            atr = row.get("atr")
            if atr is None:
                continue
            local_close = datetime.fromtimestamp(int(row.get("close_ms", 0) or 0) / 1000, tz=timezone.utc).astimezone(zone)
            if local_close.date() not in sample_date_set:
                continue
            if local_close.weekday() >= 5:
                continue
            if any(window.contains(local_close) for window in list(profile.normal_liquidity_windows or ())):
                samples.append(float(atr))
        if not samples:
            result = {
                "available": False,
                "code": "no_normal_liquidity_samples",
                "raw_rows": len(rows),
                "completed_candles": len(candles),
                "fetch_seconds": fetch_seconds,
            }
        else:
            result = {
                "available": True,
                "code": "ok",
                "atr_ref": float(statistics.median(samples)),
                "timeframe": timeframe,
                "period": period,
                "sample_count": len(samples),
                "sample_dates": [str(item) for item in sorted(sample_date_set)],
                "raw_rows": len(rows),
                "completed_candles": len(candles),
                "fetch_seconds": fetch_seconds,
                "completed_close_ms": completed_close_ms,
            }
        self.atr_ref_cache[cache_key] = dict(result)
        return result
    def _maybe_clip_profile_stop_loss(
        self,
        *,
        side: str,
        entry_price: float,
        stop_price: float,
        symbol: str,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        original_stop = max(0.0, float(stop_price or 0.0))
        entry = max(0.0, float(entry_price or 0.0))
        if side not in {"long", "short"} or entry <= 0.0 or original_stop <= 0.0:
            return {"applied": False, "code": "invalid_input", "stop_loss_price": original_stop}
        if side == "long" and original_stop >= entry:
            return {"applied": False, "code": "invalid_long_stop", "stop_loss_price": original_stop}
        if side == "short" and original_stop <= entry:
            return {"applied": False, "code": "invalid_short_stop", "stop_loss_price": original_stop}
        now = now_utc or datetime.now(timezone.utc)
        profile, liquidity_band = self._profile_liquidity_band_for_symbol(symbol, now)
        if profile is None:
            return {"applied": False, "code": "no_profile", "stop_loss_price": original_stop}
        if liquidity_band not in {"normal_liquidity", "low_liquidity"}:
            return {
                "applied": False,
                "code": liquidity_band,
                "profile": profile.name,
                "stop_loss_price": original_stop,
            }
        atr_ref = self._profile_normal_liquidity_atr_ref(symbol=symbol, profile=profile, now_utc=now)
        if not atr_ref.get("available"):
            return {
                "applied": False,
                "code": str(atr_ref.get("code") or "atr_ref_unavailable"),
                "stop_loss_price": original_stop,
                "atr_ref": atr_ref,
            }
        atr_value = max(0.0, float(atr_ref.get("atr_ref", 0.0) or 0.0))
        min_multiple, max_multiple = self._profile_r_clip_multiples(profile, liquidity_band)
        r_min = max(0.0, min_multiple * atr_value)
        r_max = max(0.0, max_multiple * atr_value)
        if r_max > 0.0:
            r_max = max(r_min, r_max)
        r_raw = abs(entry - original_stop)
        if r_min <= 0.0 and r_max <= 0.0:
            return {
                "applied": False,
                "code": "profile_r_clip_disabled",
                "stop_loss_price": original_stop,
                "profile": profile.name,
                "liquidity_band": liquidity_band,
                "entry_price": entry,
                "r_raw": r_raw,
                "r_min": r_min,
                "r_max": r_max,
                "atr_ref": atr_ref,
            }
        r_clipped = max(r_raw, r_min)
        if r_max > 0.0:
            r_clipped = min(r_clipped, r_max)
        if abs(r_clipped - r_raw) <= max(1.0, entry) * 1e-12:
            return {
                "applied": False,
                "code": "already_in_profile_r_range",
                "stop_loss_price": original_stop,
                "profile": profile.name,
                "liquidity_band": liquidity_band,
                "entry_price": entry,
                "r_raw": r_raw,
                "r_min": r_min,
                "r_max": r_max,
                "r_clipped": r_clipped,
                "atr_ref": atr_ref,
            }
        clip_reason = "r_min_applied" if r_clipped > r_raw else "r_max_applied"
        corrected = entry - r_clipped if side == "long" else entry + r_clipped
        corrected = self._align_price_for_symbol(symbol, corrected)
        if side == "long" and corrected >= entry:
            return {"applied": False, "code": "corrected_long_stop_invalid", "stop_loss_price": original_stop, "atr_ref": atr_ref}
        if side == "short" and corrected <= entry:
            return {"applied": False, "code": "corrected_short_stop_invalid", "stop_loss_price": original_stop, "atr_ref": atr_ref}
        if abs(corrected - original_stop) <= max(1.0, entry) * 1e-12:
            return {
                "applied": False,
                "code": "aligned_stop_unchanged",
                "stop_loss_price": original_stop,
                "profile": profile.name,
                "liquidity_band": liquidity_band,
                "entry_price": entry,
                "r_raw": r_raw,
                "r_min": r_min,
                "r_max": r_max,
                "r_clipped": r_clipped,
                "atr_ref": atr_ref,
            }
        return {
            "applied": True,
            "code": f"profile_{liquidity_band}_{clip_reason}",
            "profile": profile.name,
            "symbol": canonicalize_execution_symbol(symbol or ""),
            "liquidity_band": liquidity_band,
            "side": side,
            "entry_price": entry,
            "original_stop_loss_price": original_stop,
            "stop_loss_price": corrected,
            "r_raw": r_raw,
            "r_min": r_min,
            "r_max": r_max,
            "r_clipped": r_clipped,
            "r_min_atr_multiple": min_multiple,
            "r_max_atr_multiple": max_multiple,
            "atr_ref": atr_ref,
        }

    def _update_staged_risk_session_after_completed_keys(self, rs: RiskSession, completed_keys: List[str], *, now: float) -> bool:
        if not bool(getattr(rs, "staged_exit_enabled", False)):
            return False
        completed = {str(item or "") for item in list(completed_keys or []) if str(item or "")}
        changed = False
        if "take_profit::stage_tp1" in completed and not bool(getattr(rs, "tp1_hit", False)):
            rs.tp1_hit = True
            if float(getattr(rs, "tp1_hit_at", 0.0) or 0.0) <= 0.0:
                rs.tp1_hit_at = float(now or time.time())
            rs.tp1_completed_size_abs = max(
                float(getattr(rs, "tp1_completed_size_abs", 0.0) or 0.0),
                self._staged_tp_target_size_abs(rs, "stage_tp1"),
            )
            rs.take_profit_legs = [
                leg
                for leg in list(getattr(rs, "take_profit_legs", []) or [])
                if str(getattr(leg, "name", "") or "") != "stage_tp1"
            ]
            if float(getattr(rs, "post_tp1_stop_price", 0.0) or 0.0) > 0.0:
                self._set_stage_soft_hard_stop(
                    rs,
                    float(rs.post_tp1_stop_price),
                    name="stage_post_tp1_stop",
                    note="staged_post_tp1_soft_stop",
                )
            changed = True
        if "take_profit::stage_tp2" in completed and not bool(getattr(rs, "tp2_hit", False)):
            rs.tp2_hit = True
            if float(getattr(rs, "tp2_hit_at", 0.0) or 0.0) <= 0.0:
                rs.tp2_hit_at = float(now or time.time())
            rs.tp2_completed_size_abs = max(
                float(getattr(rs, "tp2_completed_size_abs", 0.0) or 0.0),
                self._staged_tp_target_size_abs(rs, "stage_tp2"),
            )
            rs.take_profit_legs = []
            self._update_staged_risk_session_trailing_state(rs, now=now)
            soft_stop_price = max(0.0, float(getattr(rs, "trailing_soft_stop_price", 0.0) or 0.0))
            if soft_stop_price <= 0.0:
                soft_stop_price = max(0.0, float(getattr(rs, "locked_floor_price", 0.0) or 0.0))
            rs.stop_loss_price = soft_stop_price
            rs.stop_loss_legs = []
            rs.active_soft_stop_price = 0.0
            rs.active_hard_stop_price = 0.0
            rs.soft_stop_breach_since = 0.0
            rs.soft_stop_last_breach_price = 0.0
            rs.exchange_hard_stop_buffer_usd = 0.0
            rs.exchange_hard_stop_min_buffer_usd = 0.0
            rs.exchange_hard_stop_atr_buffer_usd = 0.0
            rs.exchange_hard_stop_r_buffer_usd = 0.0
            rs.exchange_hard_stop_atr_value = 0.0
            changed = True
        return changed

    def _adjust_time_decay_tp2_tail_locked_floor(
        self,
        rs: RiskSession,
        candidate: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        current_r = safe_float(candidate.get("current_profit_r"), None)
        profile_locked_r = self._risk_session_locked_floor_r(rs)
        if current_r is None or profile_locked_r is None:
            return None
        buffer_r = max(0.0, float(getattr(self, "risk_time_decay_tp2_tail_lock_buffer_r", 0.15) or 0.0))
        adjusted_locked_r = max(0.0, min(float(profile_locked_r), float(current_r) - buffer_r))
        old_locked_price = max(0.0, float(getattr(rs, "locked_floor_price", 0.0) or 0.0))
        new_locked_price = self._price_from_r_multiple(
            str(getattr(rs, "side", "") or ""),
            max(0.0, float(getattr(rs, "initial_entry_price", 0.0) or 0.0)),
            max(0.0, float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0)),
            adjusted_locked_r,
        )
        if new_locked_price <= 0.0:
            return None
        rs.locked_floor_price = new_locked_price
        rs.trailing_soft_stop_price = 0.0
        rs.trailing_hard_stop_price = 0.0
        rs.trailing_highest_close = 0.0
        rs.trailing_lowest_close = 0.0
        rs.trailing_last_bar_ms = 0
        rs.trailing_last_close_price = 0.0
        payload = {
            "plan_name": str(getattr(rs, "plan_name", "") or ""),
            "side": str(getattr(rs, "side", "") or ""),
            "current_profit_r": float(current_r),
            "buffer_r": buffer_r,
            "profile_locked_r": float(profile_locked_r),
            "adjusted_locked_r": adjusted_locked_r,
            "old_locked_floor_price": old_locked_price,
            "new_locked_floor_price": new_locked_price,
            "leg_name": str(candidate.get("leg_name", "") or ""),
            "liquidity_band": str(candidate.get("liquidity_band", "") or getattr(rs, "staged_exit_liquidity_band", "") or ""),
        }
        self._audit_event("risk_session_time_decay_tp2_tail_lock_adjusted", payload)
        return payload

    def _risk_session_basis_profit_lock_candidate(
        self,
        rs: RiskSession,
        snapshot: dict,
        *,
        price: float,
        now: float,
    ) -> Optional[Dict[str, Any]]:
        if not bool(getattr(self, "risk_basis_profit_lock_enabled", False)):
            return None
        if not bool(getattr(rs, "staged_exit_enabled", False)):
            return None
        if not snapshot_has_open_position(snapshot):
            self._clear_risk_session_basis_profit_observation(rs, reason="position_not_open", now=now)
            return None
        side = str(getattr(rs, "side", "") or "")
        snapshot_side = str(snapshot.get("side", "") or "")
        if side not in {"long", "short"} or snapshot_side != side:
            self._clear_risk_session_basis_profit_observation(rs, reason="side_mismatch", now=now)
            return None
        current_r = self._update_risk_session_mfe(rs, price)
        if current_r is None or current_r <= 0.0:
            self._clear_risk_session_basis_profit_observation(rs, reason="not_profitable", current_profit_r=current_r, now=now)
            return None
        basis_context = self._market_basis_context_for_side(
            symbol=str(getattr(self, "symbol", "") or getattr(rs, "symbol", "") or ""),
            side=side,
            snapshot_mid_price=price,
        )
        if not bool(basis_context.get("available")):
            return None
        current_basis = float(basis_context.get("favorable_basis", 0.0) or 0.0)
        min_basis = max(0.0, float(getattr(self, "risk_basis_profit_lock_min_basis_usd", 1.0) or 1.0))
        observe_threshold = max(min_basis, float(getattr(self, "risk_basis_profit_lock_observe_threshold_usd", 1.5) or 1.5))
        if current_basis < min_basis:
            self._clear_risk_session_basis_profit_observation(
                rs,
                reason="basis_below_min",
                basis_context=basis_context,
                current_profit_r=current_r,
                now=now,
            )
            return None

        history = getattr(rs, "basis_profit_history", None)
        if history is None:
            history = deque()
            rs.basis_profit_history = history
        history.append((float(now or time.time()), current_basis))
        keep_seconds = max(
            float(getattr(self, "risk_basis_profit_lock_slope_lookback_seconds", 180.0) or 180.0) + 120.0,
            float(getattr(self, "risk_basis_profit_lock_min_observation_seconds", 300.0) or 300.0) + 60.0,
        )
        while history and float(history[0][0]) < float(now or time.time()) - keep_seconds:
            history.popleft()

        if not bool(getattr(rs, "basis_profit_observation_active", False)):
            if current_basis < observe_threshold:
                return None
            rs.basis_profit_observation_active = True
            rs.basis_profit_observation_started_at = float(now or time.time())
            rs.basis_profit_observation_basis_start = current_basis
            payload = {
                "plan_name": str(getattr(rs, "plan_name", "") or ""),
                "side": side,
                "current_profit_r": current_r,
                "observe_threshold_usd": observe_threshold,
                "min_basis_usd": min_basis,
                "basis_context": dict(basis_context),
                "at": float(now or time.time()),
            }
            self._audit_event("risk_session_basis_profit_observation_started", payload)
            self._persist_risk_session_state()
            return None

        started_at = float(getattr(rs, "basis_profit_observation_started_at", 0.0) or 0.0)
        elapsed = max(0.0, float(now or time.time()) - started_at)
        required_elapsed = max(1.0, float(getattr(self, "risk_basis_profit_lock_min_observation_seconds", 300.0) or 300.0))
        if elapsed < required_elapsed:
            return None

        lookback_seconds = max(30.0, float(getattr(self, "risk_basis_profit_lock_slope_lookback_seconds", 180.0) or 180.0))
        slope_debug = self._basis_history_slope_usd_per_min(list(history), now=float(now or time.time()), lookback_seconds=lookback_seconds)
        if slope_debug is None:
            return None
        trigger_slope = float(getattr(self, "risk_basis_profit_lock_trigger_slope_usd_per_min", -0.01) or -0.01)
        if float(slope_debug.get("slope_usd_per_min", 0.0) or 0.0) <= trigger_slope:
            return None

        position_abs = abs(float(snapshot.get("size", 0.0) or 0.0))
        qty_tol = self._risk_session_order_qty_tolerance()
        if position_abs <= qty_tol:
            return None
        leg_name = ""
        leg_key = ""
        close_size = 0.0
        action = "tighten_tail_stop"
        if not self._risk_session_tp1_completed(rs):
            leg_name = "stage_tp1"
            leg_key = "take_profit::stage_tp1"
        elif not self._risk_session_tp2_completed(rs):
            leg_name = "stage_tp2"
            leg_key = "take_profit::stage_tp2"
        if leg_name:
            target_size = self._staged_tp_target_size_abs(rs, leg_name)
            completed_size = self._staged_tp_completed_size_abs(rs, leg_name)
            close_size = min(position_abs, max(0.0, target_size - completed_size))
            if close_size <= qty_tol:
                return None
            action = "take_profit_like_reduce"
        target_stop = 0.0
        if not leg_name:
            entry = max(0.0, float(getattr(rs, "initial_entry_price", 0.0) or 0.0))
            risk_distance = max(0.0, float(getattr(rs, "initial_risk_price_distance", 0.0) or 0.0))
            buffer_r = max(0.0, float(getattr(self, "risk_basis_profit_lock_tail_buffer_r", 0.15) or 0.15))
            if entry <= 0.0 or risk_distance <= 0.0:
                return None
            raw_stop = float(price or 0.0) - (buffer_r * risk_distance) if side == "long" else float(price or 0.0) + (buffer_r * risk_distance)
            raw_stop = self._align_price_for_symbol(self.symbol, raw_stop)
            current_stop = max(
                0.0,
                float(getattr(rs, "trailing_soft_stop_price", 0.0) or 0.0)
                or float(getattr(rs, "stop_loss_price", 0.0) or 0.0)
                or float(getattr(rs, "locked_floor_price", 0.0) or 0.0),
            )
            if side == "long":
                target_stop = max(current_stop, raw_stop) if current_stop > 0.0 else raw_stop
                if target_stop <= current_stop + 1e-12:
                    return None
            else:
                target_stop = min(current_stop, raw_stop) if current_stop > 0.0 else raw_stop
                if current_stop > 0.0 and target_stop >= current_stop - 1e-12:
                    return None

        return {
            "action": action,
            "leg_name": leg_name,
            "leg_key": leg_key,
            "close_size": close_size,
            "current_profit_r": current_r,
            "max_favorable_excursion_r": max(0.0, float(getattr(rs, "max_favorable_excursion_r", 0.0) or 0.0)),
            "price": float(price or 0.0),
            "position_size_before": position_abs,
            "basis_context": dict(basis_context),
            "basis_observation_elapsed_seconds": elapsed,
            "basis_observation_required_seconds": required_elapsed,
            "basis_observation_started_at": started_at,
            "basis_observation_basis_start": float(getattr(rs, "basis_profit_observation_basis_start", 0.0) or 0.0),
            "basis_min_required_usd": min_basis,
            "basis_observe_threshold_usd": observe_threshold,
            "basis_slope": slope_debug,
            "trigger_slope_usd_per_min": trigger_slope,
            "target_trailing_soft_stop_price": target_stop,
            "tail_buffer_r": max(0.0, float(getattr(self, "risk_basis_profit_lock_tail_buffer_r", 0.15) or 0.15)),
            "liquidity_band": str(getattr(rs, "staged_exit_liquidity_band", "") or ""),
        }

    def _risk_session_soft_stop_candidate(
        self,
        rs: RiskSession,
        *,
        price: Optional[float],
        now: float,
    ) -> Optional[Dict[str, Any]]:
        if not bool(getattr(self, "risk_soft_stop_enabled", True)):
            return None
        if not bool(getattr(rs, "staged_exit_enabled", False)) or bool(getattr(rs, "tp2_hit", False)):
            return None
        mark = safe_float(price, None)
        side = str(getattr(rs, "side", "") or "")
        soft_stop = self._risk_session_active_soft_stop_price(rs)
        if side not in {"long", "short"} or soft_stop <= 0.0:
            return None
        timeframe = str(getattr(self, "risk_soft_stop_confirm_timeframe", "1m") or "1m").strip().lower() or "1m"
        try:
            candles = self._latest_completed_candles_for_risk_session(
                rs,
                now=now,
                interval=timeframe,
                min_bars=2,
                use_trailing_lookback=False,
            )
        except Exception:
            return None
        if not candles:
            return None
        latest_bar = candles[-1]
        close_price = safe_float(latest_bar.get("close"), None)
        if close_price is None or close_price <= 0.0:
            return None
        cross_asset_adjustment = self._risk_session_cross_asset_soft_stop_adjustment(
            rs,
            base_soft_stop=soft_stop,
            side=side,
        )
        effective_soft_stop = safe_float(cross_asset_adjustment.get("effective_soft_stop_price"), soft_stop) or soft_stop
        breach_amount = self._risk_session_stop_breach_amount(side, close_price, effective_soft_stop)
        if breach_amount <= 0.0:
            rs.soft_stop_breach_since = 0.0
            rs.soft_stop_last_breach_price = 0.0
            return None
        rs.soft_stop_breach_since = 0.0
        rs.soft_stop_last_breach_price = close_price
        current_breach_amount = self._risk_session_stop_breach_amount(side, mark, effective_soft_stop) if mark is not None else 0.0
        return {
            "plan_name": rs.plan_name,
            "side": side,
            "soft_stop_price": effective_soft_stop,
            "base_soft_stop_price": soft_stop,
            "effective_soft_stop_price": effective_soft_stop,
            "cross_asset_soft_stop": cross_asset_adjustment,
            "hard_stop_price": float(getattr(rs, "active_hard_stop_price", 0.0) or 0.0),
            "soft_stop_buffer_usd": float(getattr(rs, "exchange_hard_stop_buffer_usd", 0.0) or 0.0),
            "hard_stop_buffer_usd": float(getattr(rs, "exchange_hard_stop_buffer_usd", 0.0) or 0.0),
            "hard_stop_min_buffer_usd": float(getattr(rs, "exchange_hard_stop_min_buffer_usd", 0.0) or 0.0),
            "hard_stop_atr_buffer_usd": float(getattr(rs, "exchange_hard_stop_atr_buffer_usd", 0.0) or 0.0),
            "hard_stop_r_buffer_usd": float(getattr(rs, "exchange_hard_stop_r_buffer_usd", 0.0) or 0.0),
            "hard_stop_atr_value": float(getattr(rs, "exchange_hard_stop_atr_value", 0.0) or 0.0),
            "price": mark if mark is not None else close_price,
            "current_price": mark,
            "breach_amount": breach_amount,
            "current_breach_amount": current_breach_amount,
            "confirm_timeframe": timeframe,
            "candle_close_price": close_price,
            "candle_close_ms": int(latest_bar.get("close_ms", 0) or 0),
            "confirmed_by": "candle_close",
            "stage": self._risk_session_stage_name(rs),
        }

    def _update_staged_risk_session_trailing_state(self, rs: RiskSession, *, now: float) -> bool:
        if not bool(getattr(rs, "staged_exit_enabled", False)) or not bool(getattr(rs, "tp2_hit", False)):
            return False
        anchor_candles = self._completed_candles_for_risk_session(
            rs,
            now=now,
            interval=getattr(rs, "trailing_timeframe", "15m"),
            min_bars=max(int(getattr(rs, "trailing_atr_period", 14) or 14) + 5, 24),
        )
        atr_candles = self._latest_completed_candles_for_risk_session(
            rs,
            now=now,
            interval=getattr(rs, "trailing_timeframe", "15m"),
            min_bars=max(int(getattr(rs, "trailing_atr_period", 14) or 14) + 5, 24),
        )
        if not anchor_candles or not atr_candles:
            return False
        latest_bar = atr_candles[-1]
        latest_bar_ms = int(latest_bar.get("close_ms", 0) or 0)
        if latest_bar_ms <= int(getattr(rs, "trailing_last_bar_ms", 0) or 0):
            return False
        atr = self._atr_from_completed_candles(atr_candles, int(getattr(rs, "trailing_atr_period", 14) or 14))
        if atr is None or atr <= 0.0:
            return False
        completed_since_entry = [
            candle for candle in anchor_candles
            if int(candle.get("close_ms", 0) or 0) >= int(float(getattr(rs, "start_time", 0.0) or 0.0) * 1000)
        ]
        if not completed_since_entry:
            return False
        if rs.side == "long":
            highest_close = max(float(candle.get("close", 0.0) or 0.0) for candle in completed_since_entry)
            rs.trailing_highest_close = max(float(getattr(rs, "trailing_highest_close", 0.0) or 0.0), highest_close)
            soft_atr_stop = self._align_price_for_symbol(
                self.symbol,
                rs.trailing_highest_close - (float(getattr(rs, "trailing_soft_atr_mult", 2.5) or 2.5) * atr),
            )
            hard_atr_stop = self._align_price_for_symbol(
                self.symbol,
                rs.trailing_highest_close - (float(getattr(rs, "trailing_hard_atr_mult", 3.5) or 3.5) * atr),
            )
            current_soft_stop = max(0.0, float(getattr(rs, "trailing_soft_stop_price", 0.0) or 0.0))
            locked_floor = max(
                0.0,
                float(getattr(rs, "locked_floor_price", 0.0) or 0.0),
                current_soft_stop,
            )
            rs.trailing_soft_stop_price = max(locked_floor, soft_atr_stop)
            rs.trailing_hard_stop_price = max(locked_floor, hard_atr_stop)
        elif rs.side == "short":
            lowest_close = min(float(candle.get("close", 0.0) or 0.0) for candle in completed_since_entry)
            prior_lowest = float(getattr(rs, "trailing_lowest_close", 0.0) or 0.0)
            rs.trailing_lowest_close = lowest_close if prior_lowest <= 0.0 else min(prior_lowest, lowest_close)
            soft_atr_stop = self._align_price_for_symbol(
                self.symbol,
                rs.trailing_lowest_close + (float(getattr(rs, "trailing_soft_atr_mult", 2.5) or 2.5) * atr),
            )
            hard_atr_stop = self._align_price_for_symbol(
                self.symbol,
                rs.trailing_lowest_close + (float(getattr(rs, "trailing_hard_atr_mult", 3.5) or 3.5) * atr),
            )
            current_soft_stop = max(0.0, float(getattr(rs, "trailing_soft_stop_price", 0.0) or 0.0))
            locked_ceiling = max(0.0, float(getattr(rs, "locked_floor_price", 0.0) or 0.0))
            if current_soft_stop > 0.0:
                locked_ceiling = min(locked_ceiling, current_soft_stop) if locked_ceiling > 0.0 else current_soft_stop
            rs.trailing_soft_stop_price = min(locked_ceiling, soft_atr_stop) if locked_ceiling > 0.0 else soft_atr_stop
            rs.trailing_hard_stop_price = min(locked_ceiling, hard_atr_stop) if locked_ceiling > 0.0 else hard_atr_stop
        else:
            return False
        rs.trailing_last_bar_ms = latest_bar_ms
        rs.trailing_last_close_price = float(latest_bar.get("close", 0.0) or 0.0)
        if float(getattr(rs, "trailing_soft_stop_price", 0.0) or 0.0) > 0.0:
            rs.stop_loss_price = float(rs.trailing_soft_stop_price)
            rs.stop_loss_legs = []
        return True
    def _staged_risk_session_soft_stop_trigger_candidate(self, rs: RiskSession, *, now: float) -> Optional[Dict[str, Any]]:
        if not bool(getattr(rs, "staged_exit_enabled", False)) or not bool(getattr(rs, "tp2_hit", False)):
            return None
        soft_stop = float(getattr(rs, "trailing_soft_stop_price", 0.0) or 0.0)
        if soft_stop <= 0.0:
            return None
        confirm_timeframe = str(getattr(self, "risk_soft_stop_confirm_timeframe", "1m") or "1m").strip().lower() or "1m"
        try:
            candles = self._latest_completed_candles_for_risk_session(
                rs,
                now=now,
                interval=confirm_timeframe,
                min_bars=2,
                use_trailing_lookback=False,
            )
        except Exception:
            return None
        if not candles:
            return None
        latest_bar = candles[-1]
        close_price = safe_float(latest_bar.get("close"), None)
        if close_price is None or close_price <= 0.0:
            return None
        breached = False
        if rs.side == "long":
            breached = close_price <= soft_stop
        elif rs.side == "short":
            breached = close_price >= soft_stop
        if not breached:
            return None
        return {
            "soft_stop_price": soft_stop,
            "hard_stop_price": float(getattr(rs, "trailing_hard_stop_price", 0.0) or 0.0),
            "last_close_price": close_price,
            "confirm_timeframe": confirm_timeframe,
            "candle_close_price": close_price,
            "candle_close_ms": int(latest_bar.get("close_ms", 0) or 0),
            "confirmed_by": "candle_close",
            "trailing_timeframe": str(getattr(rs, "trailing_timeframe", "") or ""),
            "trailing_last_bar_ms": int(getattr(rs, "trailing_last_bar_ms", 0) or 0),
            "trailing_last_close_price": float(getattr(rs, "trailing_last_close_price", 0.0) or 0.0),
        }
    def _refresh_position_management_session_from_current_playbook(
        self,
        position_snapshot: dict,
        all_positions: Optional[Dict[str, Any]] = None,
    ) -> None:
        playbook = getattr(self, "current_playbook", None)
        if not isinstance(playbook, GenericPlaybook):
            self.position_management_session = None
            return
        if all_positions is None:
            symbol = canonicalize_execution_symbol(position_snapshot.get("symbol", "") or getattr(self, "symbol", "") or "")
            if symbol and hasattr(self.reader, "get_selected_symbol_position_context"):
                context = self.reader.get_selected_symbol_position_context(symbol)
                if isinstance(context, dict):
                    all_positions = context.get("all_positions") if isinstance(context.get("all_positions"), dict) else {}
                    refreshed_snapshot = context.get("position_snapshot")
                    if isinstance(refreshed_snapshot, dict):
                        position_snapshot = refreshed_snapshot
            if all_positions is None:
                all_positions = self.reader.get_all_positions()
        self.current_playbook = self._materialize_live_position_management_from_entry_plan(
            playbook,
            position_snapshot,
            all_positions,
        )
        stamp_origin_trace(self.current_playbook, origin_trace_of(playbook) or None)
        self._set_position_management_session_from_plan(
            self.current_playbook.position_management,
            position_snapshot,
            "position_management",
        )
        if getattr(self, "position_management_session", None) is not None:
            self._audit_event(
                "position_management_session_refreshed",
                {
                    "plan_name": "position_management",
                    "position_management": self.current_playbook.position_management.to_dict(),
                    "position_snapshot": position_snapshot,
                },
            )
    def _apply_risk_session_passthrough_from_management(
        self,
        plan: PositionManagementPlan,
        position_after: dict,
        plan_name: str,
    ) -> bool:
        current_session = getattr(self, "risk_session", None)
        if current_session is None or not snapshot_has_open_position(position_after):
            return False
        after_side, after_size = self._snapshot_side_and_size(position_after)
        if after_side not in {"long", "short"}:
            return False
        if str(getattr(current_session, "side", "") or "") != after_side:
            return False
        qty_tol = self._risk_session_order_qty_tolerance(str(position_after.get("symbol", "") or getattr(self, "symbol", "") or ""))
        if abs(float(after_size or 0.0)) <= qty_tol:
            return False
        self._audit_event(
            "risk_session_passthrough",
            {
                "plan_name": plan_name,
                "position_management": plan.to_dict(),
                "position_after": position_after,
                "expected_size": float(getattr(current_session, "expected_size", 0.0) or 0.0),
                "baseline_size": float(getattr(current_session, "baseline_size", 0.0) or 0.0),
            },
        )
        self._log_risk_session_ready(current_session, reason="passthrough", position_after=position_after)
        return True
    def _set_risk_session_from_management(self, plan: PositionManagementPlan, position_after: dict, plan_name: str) -> None:
        if bool(getattr(plan, "risk_session_passthrough", False)) and self._apply_risk_session_passthrough_from_management(plan, position_after, plan_name):
            return
        if not position_management_plan_has_content(plan):
            self._replace_risk_session(None)
            return
        session = self._build_management_session(plan, position_after, plan_name)
        self._replace_risk_session(session)
        if self.risk_session is not None:
            self._audit_event(
                "risk_session_created",
                {
                    "plan_name": plan_name,
                    "position_management": plan.to_dict(),
                    "position_after": position_after,
                },
            )
    def _set_risk_session_after_management_decision(
        self,
        decision: ManagementDecision,
        management_plan: Optional[PositionManagementPlan],
        post_fill_risk_template: Optional[PositionManagementPlan],
        position_after: dict,
        plan_name: str,
        add_fill_entry_price: float = 0.0,
    ) -> None:
        if not snapshot_has_open_position(position_after):
            self._replace_risk_session(None)
            return
        if decision.action in MANAGEMENT_EXPOSURE_ACTION_VALUES:
            if decision.action in {"add_to_long", "add_to_short"}:
                add_plan = management_plan
                if add_plan is None or not position_management_plan_has_content(add_plan):
                    add_plan = PositionManagementPlan(
                        execute_now=False,
                        action_decision=decision,
                        scenario=None,
                    )
                risk_entry_price = safe_float(add_fill_entry_price, 0.0) or 0.0
                if risk_entry_price > 0.0:
                    self._replace_risk_session(
                        self._build_staged_risk_session_from_stop(
                            position_after=position_after,
                            plan_name=plan_name,
                            initial_entry_price=risk_entry_price,
                            stop_loss_price=max(0.0, float(getattr(decision, "stop_loss_price", 0.0) or 0.0)),
                            position_management=add_plan,
                            risk_entry_source="add_fill_avg_price",
                        )
                    )
                    risk_entry_source = "add_fill_avg_price"
                else:
                    self._set_risk_session_from_management(add_plan, position_after, plan_name)
                    risk_entry_price = safe_float(getattr(add_plan.action_decision, "entry_price", 0.0), 0.0) or 0.0
                    risk_entry_source = "strategy_entry_price"
                self._audit_event(
                    "risk_session_created" if self.risk_session is not None else "risk_session_create_skipped",
                    {
                        "plan_name": plan_name,
                        "exposure_management_decision": decision.to_dict(),
                        "position_management": add_plan.to_dict(),
                        "position_after": position_after,
                        "risk_entry_source": risk_entry_source,
                        "risk_entry_price": risk_entry_price,
                    },
                )
                return
            exposure_entry = build_management_exposure_entry_decision(decision)
            self._replace_risk_session(self._build_fallback_staged_risk_session(exposure_entry, position_after, plan_name))
            self._audit_event(
                "risk_session_created" if self.risk_session is not None else "risk_session_create_skipped",
                {
                    "plan_name": plan_name,
                    "exposure_management_decision": decision.to_dict(),
                    "position_after": position_after,
                },
            )
            return
        if management_plan is not None:
            self._set_risk_session_from_management(management_plan, position_after, plan_name)
            return
        self._replace_risk_session(None)
    def _apply_staged_exit_early_take_profit_trim(self, rs: RiskSession, closed_size_abs: float, *, now: float) -> List[str]:
        remaining_credit = max(0.0, float(closed_size_abs or 0.0))
        completed_keys: List[str] = []
        qty_tol = self._risk_session_order_qty_tolerance()
        for leg_name, attr_name, hit_attr in [
            ("stage_tp1", "tp1_completed_size_abs", "tp1_hit"),
            ("stage_tp2", "tp2_completed_size_abs", "tp2_hit"),
        ]:
            if remaining_credit <= qty_tol:
                break
            target_size = self._staged_tp_target_size_abs(rs, leg_name)
            if target_size <= qty_tol:
                continue
            prior_completed = max(0.0, float(getattr(rs, attr_name, 0.0) or 0.0))
            if bool(getattr(rs, hit_attr, False)):
                setattr(rs, attr_name, max(prior_completed, target_size))
                continue
            unfilled_target = max(0.0, target_size - prior_completed)
            credited_size = min(remaining_credit, unfilled_target)
            updated_completed = self._align_risk_close_size_for_session(rs, prior_completed + credited_size, max_size=target_size)
            setattr(rs, attr_name, updated_completed)
            remaining_credit = max(0.0, remaining_credit - max(0.0, updated_completed - prior_completed))
            if updated_completed >= target_size - qty_tol:
                completed_keys.append(f"take_profit::{leg_name}")
        for key in completed_keys:
            rs.executed_leg_names.add(key)
        if completed_keys:
            self._update_staged_risk_session_after_completed_keys(rs, completed_keys, now=now)
        return completed_keys
    def _reuse_staged_risk_session_after_trim(
        self,
        *,
        decision: ManagementDecision,
        execution_result: Dict[str, Any],
        position_before: dict,
        position_after: dict,
    ) -> bool:
        if str(getattr(decision, "action", "") or "") != "trim":
            return False
        rs = getattr(self, "risk_session", None)
        if rs is None or not bool(getattr(rs, "staged_exit_enabled", False)):
            return False
        before_side, before_size = self._snapshot_side_and_size(position_before)
        after_side, after_size = self._snapshot_side_and_size(position_after)
        if before_side != after_side or after_side not in {"long", "short"}:
            return False
        if str(getattr(rs, "side", "") or "") != after_side:
            return False
        before_abs = abs(float(before_size or 0.0))
        after_abs = abs(float(after_size or 0.0))
        qty_tol = self._risk_session_order_qty_tolerance()
        if after_abs <= qty_tol or before_abs <= after_abs + qty_tol:
            return False
        position_delta_closed_abs = self._decimal_size_delta_abs(before_abs, after_abs)
        exchange_filled_abs = self._clamp_accounting_size_abs(
            self._extract_filled_size_from_execution_result(execution_result),
            max_size=before_abs,
        )
        closed_size_source = "exchange_fill" if exchange_filled_abs > qty_tol else "position_delta"
        closed_abs = exchange_filled_abs if exchange_filled_abs > qty_tol else position_delta_closed_abs
        fill_price = self._extract_filled_avg_price_from_execution_result(execution_result)
        if fill_price <= 0.0:
            fill_price = safe_float(position_after.get("mid_price"), 0.0) or safe_float(position_before.get("mid_price"), 0.0) or 0.0
        entry0 = max(
            0.0,
            float(getattr(rs, "initial_entry_price", 0.0) or 0.0)
            or safe_float(position_after.get("entry_price"), 0.0)
            or safe_float(position_before.get("entry_price"), 0.0)
            or 0.0,
        )
        if entry0 <= 0.0:
            self._audit_event(
                "risk_session_staged_trim_missing_initial_entry",
                {
                    "plan_name": str(getattr(rs, "plan_name", "") or ""),
                    "side": str(getattr(rs, "side", "") or ""),
                    "position_before": position_before,
                    "position_after": position_after,
                },
            )
            return False
        if float(getattr(rs, "initial_entry_price", 0.0) or 0.0) <= 0.0:
            self._audit_event(
                "risk_session_staged_trim_fallback_entry",
                {
                    "fallback_entry_price": entry0,
                    "position_before_entry_price": safe_float(position_before.get("entry_price"), 0.0),
                    "position_after_entry_price": safe_float(position_after.get("entry_price"), 0.0),
                    "plan_name": str(getattr(rs, "plan_name", "") or ""),
                    "side": str(getattr(rs, "side", "") or ""),
                },
            )
        trim_kind = "risk_reduce"
        if fill_price > 0.0 and entry0 > 0.0:
            if after_side == "long" and fill_price > entry0:
                trim_kind = "early_take_profit"
            elif after_side == "short" and fill_price < entry0:
                trim_kind = "early_take_profit"

        rs.expected_size = after_size
        rs.baseline_size = after_size
        rs.prev_price = safe_float(position_after.get("mid_price"), 0.0) or rs.prev_price
        if trim_kind == "early_take_profit":
            completed_keys = self._apply_staged_exit_early_take_profit_trim(rs, closed_abs, now=time.time())
        else:
            completed_keys = []
            self._retarget_staged_exit_size_basis_after_risk_reduce(rs, after_abs)

        if isinstance(getattr(rs, "position_management", None), PositionManagementPlan):
            rs.position_management.action_decision.action = "no_change"
            rs.position_management.action_decision.close_fraction = 0.0
            rs.position_management.action_decision.entry_price = max(0.0, float(getattr(rs, "initial_entry_price", 0.0) or 0.0))
            rs.position_management.action_decision.stop_loss_price = max(0.0, float(getattr(rs, "stop_loss_price", 0.0) or 0.0))

        self._sync_risk_session_resting_orders(rs)
        self._log_risk_session_ready(rs, reason=f"trim_{trim_kind}", position_after=position_after)
        self._persist_risk_session_state()
        self._audit_event(
            "risk_session_staged_trim_reused",
            {
                "trim_kind": trim_kind,
                "closed_size_abs": closed_abs,
                "closed_size_source": closed_size_source,
                "exchange_filled_size_abs": exchange_filled_abs,
                "position_delta_closed_size_abs": position_delta_closed_abs,
                "remaining_size_abs": after_abs,
                "fill_price": fill_price,
                "initial_entry_price": float(getattr(rs, "initial_entry_price", 0.0) or 0.0),
                "initial_stop_price": float(getattr(rs, "initial_stop_price", 0.0) or 0.0),
                "staged_exit_size_basis_abs": float(getattr(rs, "staged_exit_size_basis_abs", 0.0) or 0.0),
                "tp1_completed_size_abs": float(getattr(rs, "tp1_completed_size_abs", 0.0) or 0.0),
                "tp2_completed_size_abs": float(getattr(rs, "tp2_completed_size_abs", 0.0) or 0.0),
                "completed_keys": completed_keys,
            },
        )
        return True
