"""Risk Engine stops and targets: stop legs, staged exit parameters and stop profiles (no I/O)."""

import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from market_agent.calibration import extract_raw_confidence_value
from market_agent.constants import MANAGEMENT_EXPOSURE_ACTION_VALUES
from market_agent.market_profiles import InstrumentMarketProfile
from market_agent.models import (
    SCENARIO_RUNTIME_KEY,
    ExitLeg,
    ManagementDecision,
    PositionManagementPlan,
    PositionManagementSession,
    RiskSession,
    ScenarioRuntime,
    StrategyDecision,
)
from market_agent.presentation import _status_format_price
from market_agent.runtime_views import (
    build_management_exposure_entry_decision,
    position_management_plan_has_content,
)
from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import format_query_amount, safe_float


class RiskStopsMixin:
    """Risk Engine stops and targets: stop legs, staged exit parameters and stop profiles (no I/O)."""

    def _protect_stage_tp1_against_position_entry(
        self,
        *,
        side: str,
        take_profit_legs: List[ExitLeg],
        tp1_price: float,
        position_entry_price: float,
    ) -> float:
        protected_price = max(0.0, float(position_entry_price or 0.0))
        if protected_price <= 0.0:
            return tp1_price
        protected_price = self._align_price_for_symbol(self.symbol, protected_price)
        adjusted_price = tp1_price
        if side == "long" and tp1_price < protected_price:
            adjusted_price = protected_price
        elif side == "short" and tp1_price > protected_price:
            adjusted_price = protected_price
        else:
            return tp1_price
        for leg in take_profit_legs:
            if str(getattr(leg, "name", "") or "") != "stage_tp1":
                continue
            for condition in list(getattr(leg, "when_all", []) or []):
                if str(getattr(condition, "type", "") or "") in {"price_ge", "price_le"}:
                    condition.level = adjusted_price
        return adjusted_price

    def _build_stage_stop_leg_for_session(self, side: str, stop_price: float, *, name: str, note: str) -> List[ExitLeg]:
        leg = self._build_single_exit_leg(
            side=side,
            trigger_price=stop_price,
            exit_kind="stop_loss",
            name=name,
            note=note,
            close_fraction=1.0,
        )
        return [leg] if leg is not None else []

    def _build_position_management_session(self, plan: PositionManagementPlan, position_snapshot: dict, plan_name: str) -> Optional[PositionManagementSession]:
        if not position_management_plan_has_content(plan) or plan.scenario is None:
            return None
        snapshot_side = str(position_snapshot.get("side", "flat") or "flat")
        side = snapshot_side if snapshot_side in {"long", "short"} else "flat"
        if side == "flat":
            action = str(getattr(plan.action_decision, "action", "") or "")
            if action in {"long", "add_to_long", "reverse_to_long"}:
                side = "long"
            elif action in {"short", "add_to_short", "reverse_to_short"}:
                side = "short"
        ref, _ = self._resolve_decision_entry_reference(getattr(plan, "action_decision", None), position_snapshot)
        if not ref or ref <= 0:
            ref = safe_float(position_snapshot.get("entry_price"), 0.0) or safe_float(position_snapshot.get("mid_price"), 0.0) or 0.0
        baseline_size = float(position_snapshot.get("size", 0.0) or 0.0)
        basis_state = self._current_position_basis_state(side) if hasattr(self, "_current_position_basis_state") else {}
        return PositionManagementSession(
            plan_name=plan_name,
            side=side,
            playbook_reason=str(getattr(self, "current_playbook_reason", "") or ""),
            trigger_confidence_raw=extract_raw_confidence_value(getattr(getattr(self, "current_playbook", None), "trigger_confidence_raw", None)),
            position_basis_confidence_raw=extract_raw_confidence_value((basis_state or {}).get("position_basis_confidence_raw")),
            position_basis_validity=max(0.0, min(1.0, float((basis_state or {}).get("position_basis_validity", 0.0) or 0.0))),
            position_management=plan,
            start_time=time.time(),
            baseline_size=baseline_size,
            expected_size=baseline_size,
            initial_size_abs=abs(baseline_size),
            runtimes={SCENARIO_RUNTIME_KEY: ScenarioRuntime()} if plan.scenario is not None else {},
            history_seconds=self.price_history_seconds,
        )

    def _profile_liquidity_band_for_symbol(
        self,
        symbol: str,
        now_utc: datetime,
    ) -> Tuple[Optional[InstrumentMarketProfile], str]:
        profile = self._market_profile_for_symbol(symbol)
        if profile is None:
            return None, "no_profile"
        if self._profile_low_liquidity_weekday_contains(profile, now_utc):
            return profile, "low_liquidity"
        if self._profile_time_windows_contain(profile, profile.low_liquidity_windows, now_utc):
            return profile, "low_liquidity"
        if self._profile_time_windows_contain(profile, profile.normal_liquidity_windows, now_utc):
            return profile, "normal_liquidity"
        return profile, "outside_configured_liquidity_windows"

    @staticmethod
    def _profile_r_clip_multiples(profile: InstrumentMarketProfile, liquidity_band: str) -> Tuple[float, float]:
        if liquidity_band == "low_liquidity":
            return (
                max(0.0, float(profile.low_liquidity_r_min_atr_multiple or 0.0)),
                max(0.0, float(profile.low_liquidity_r_max_atr_multiple or 0.0)),
            )
        if liquidity_band == "normal_liquidity":
            return (
                max(0.0, float(profile.normal_liquidity_r_min_atr_multiple or 0.0)),
                max(0.0, float(profile.normal_liquidity_r_max_atr_multiple or 0.0)),
            )
        return 0.0, 0.0

    def _fallback_staged_exit_params(self) -> Dict[str, Any]:
        tp1_r_multiple = max(0.0, float(getattr(self, "risk_tp1_r_multiple", 1.0) or 0.0))
        tp2_r_multiple = max(tp1_r_multiple, float(getattr(self, "risk_tp2_r_multiple", 2.0) or 0.0))
        tp1_close_fraction = min(max(0.0, float(getattr(self, "risk_tp1_close_fraction", 0.30) or 0.0)), 1.0)
        tp2_close_fraction = min(max(0.0, float(getattr(self, "risk_tp2_close_fraction", 0.40) or 0.0)), 1.0)
        soft_atr_multiple = max(0.1, float(getattr(self, "risk_trailing_soft_atr_multiple", 2.5) or 2.5))
        hard_atr_multiple = max(soft_atr_multiple, float(getattr(self, "risk_trailing_hard_atr_multiple", 3.5) or 3.5))
        return {
            "source": "global_fallback",
            "profile_name": "",
            "liquidity_band": "no_profile",
            "tp1_r_multiple": tp1_r_multiple,
            "tp2_r_multiple": tp2_r_multiple,
            "tp1_close_fraction": tp1_close_fraction,
            "tp2_close_fraction": tp2_close_fraction,
            "post_tp1_stop_r_multiple": float(getattr(self, "risk_post_tp1_stop_r_multiple", -0.40) or -0.40),
            "post_tp2_locked_r_multiple": float(getattr(self, "risk_post_tp2_locked_r_multiple", 1.0) or 1.0),
            "trailing_soft_atr_multiple": soft_atr_multiple,
            "trailing_hard_atr_multiple": hard_atr_multiple,
        }

    def _staged_exit_params_for_symbol(
        self,
        symbol: str,
        now_utc: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        params = self._fallback_staged_exit_params()
        now = now_utc or datetime.now(timezone.utc)
        profile, liquidity_band = self._profile_liquidity_band_for_symbol(symbol, now)
        if profile is None or liquidity_band not in {"normal_liquidity", "low_liquidity"}:
            params["liquidity_band"] = liquidity_band
            return params
        return self._staged_exit_params_for_profile_band(symbol, liquidity_band)

    def _staged_exit_params_for_profile_band(
        self,
        symbol: str,
        liquidity_band: str,
    ) -> Dict[str, Any]:
        params = self._fallback_staged_exit_params()
        profile = self._market_profile_for_symbol(symbol)
        if profile is None or liquidity_band not in {"normal_liquidity", "low_liquidity"}:
            params["liquidity_band"] = liquidity_band or "no_profile"
            return params
        prefix = "low_liquidity" if liquidity_band == "low_liquidity" else "normal_liquidity"
        params.update(
            {
                "source": "instrument_market_profile",
                "profile_name": profile.name,
                "liquidity_band": liquidity_band,
                "tp1_r_multiple": max(0.0, float(getattr(profile, f"{prefix}_tp1_r_multiple"))),
                "tp2_r_multiple": max(0.0, float(getattr(profile, f"{prefix}_tp2_r_multiple"))),
                "tp1_close_fraction": min(max(0.0, float(getattr(profile, f"{prefix}_tp1_close_fraction"))), 1.0),
                "tp2_close_fraction": min(max(0.0, float(getattr(profile, f"{prefix}_tp2_close_fraction"))), 1.0),
                "post_tp1_stop_r_multiple": float(getattr(profile, f"{prefix}_post_tp1_stop_r_multiple")),
                "post_tp2_locked_r_multiple": float(getattr(profile, f"{prefix}_post_tp2_locked_r_multiple")),
                "trailing_soft_atr_multiple": max(0.1, float(getattr(profile, f"{prefix}_trailing_soft_atr_multiple"))),
                "trailing_hard_atr_multiple": max(0.1, float(getattr(profile, f"{prefix}_trailing_hard_atr_multiple"))),
            }
        )
        params["tp2_r_multiple"] = max(float(params["tp1_r_multiple"]), float(params["tp2_r_multiple"]))
        params["trailing_hard_atr_multiple"] = max(
            float(params["trailing_soft_atr_multiple"]),
            float(params["trailing_hard_atr_multiple"]),
        )
        return params

    def _resolve_decision_entry_reference(
        self,
        decision: Any,
        position_snapshot: dict,
    ) -> Tuple[Optional[float], str]:
        explicit_price = safe_float(getattr(decision, "entry_price", 0.0), None) if decision is not None else None
        if explicit_price is not None and explicit_price > 0:
            return explicit_price, "llm_entry_price"
        market_mid = safe_float(position_snapshot.get("mid_price"), None)
        if market_mid is not None and market_mid > 0:
            return market_mid, "market_mid_price"
        current_entry = safe_float(position_snapshot.get("entry_price"), None)
        if current_entry is not None and current_entry > 0:
            return current_entry, "position_entry_price"
        return None, "unavailable"

    @staticmethod
    def _management_immediate_reduce_fraction(plan: PositionManagementPlan) -> float:
        if not isinstance(plan, PositionManagementPlan) or not plan.execute_now:
            return 0.0
        action_decision = getattr(plan, "action_decision", None)
        action = str(getattr(action_decision, "action", "") or "").strip()
        if action == "close":
            return 1.0
        if action == "trim":
            return min(1.0, max(0.0, float(getattr(action_decision, "close_fraction", 0.0) or 0.0)))
        return 0.0

    def _build_stop_profile_from_management(
        self,
        side: str,
        entry_price: float,
        plan: PositionManagementPlan,
        *,
        apply_immediate_reduction: bool = False,
    ) -> dict:
        immediate_reduce_fraction = self._management_immediate_reduce_fraction(plan) if apply_immediate_reduction else 0.0
        required_coverage = max(0.0, 1.0 - immediate_reduce_fraction)
        action_decision = getattr(plan, "action_decision", None)
        stop_price = max(0.0, float(getattr(action_decision, "stop_loss_price", 0.0) or 0.0))
        if stop_price <= 0.0:
            if required_coverage <= 1e-9:
                return {
                    "allowed": True,
                    "code": "no_stop_needed_after_immediate_close",
                    "stop_coverage_fraction": 0.0,
                    "required_stop_coverage_fraction": required_coverage,
                    "immediate_reduce_fraction": immediate_reduce_fraction,
                    "weighted_loss_fraction": 0.0,
                    "legs": [],
                    "management_stop_mode": "current_managed_position" if apply_immediate_reduction else "new_exposure",
                }
            return {"allowed": False, "code": "missing_stop_loss", "message": "Position management plan is missing stop_loss_price."}
        if side == "long" and stop_price >= entry_price:
            return {"allowed": False, "code": "invalid_long_stop", "message": "Long management stop-loss must be below the assumed entry price."}
        if side == "short" and stop_price <= entry_price:
            return {"allowed": False, "code": "invalid_short_stop", "message": "Short management stop-loss must be above the assumed entry price."}
        coverage = 1.0
        loss_fraction = abs(entry_price - stop_price) / max(entry_price, 1e-12)
        weighted_loss_fraction = loss_fraction
        leg_details: List[dict] = [
            {
                "name": "management_stop",
                "close_fraction": 1.0,
                "stop_price": stop_price,
                "loss_fraction": loss_fraction,
            }
        ]
        if coverage + 1e-9 < required_coverage:
            requirement_message = (
                f"after the immediate management reduction, required stop coverage is {required_coverage * 100.0:.2f}%."
                if apply_immediate_reduction
                else f"new or reversed exposure requires stop coverage of {required_coverage * 100.0:.2f}%."
            )
            return {
                "allowed": False,
                "code": "partial_stop_coverage",
                "message": (
                    f"Stop-loss legs cover only {coverage * 100.0:.2f}% of the managed position; "
                    f"{requirement_message}"
                ),
                "stop_coverage_fraction": coverage,
                "required_stop_coverage_fraction": required_coverage,
                "immediate_reduce_fraction": immediate_reduce_fraction,
                "legs": leg_details,
                "management_stop_mode": "current_managed_position" if apply_immediate_reduction else "new_exposure",
            }
        if weighted_loss_fraction <= 0:
            return {"allowed": False, "code": "zero_stop_distance", "message": "Computed stop distance is zero.", "legs": leg_details}
        return {
            "allowed": True,
            "code": "ok",
            "stop_coverage_fraction": coverage,
            "required_stop_coverage_fraction": required_coverage,
            "immediate_reduce_fraction": immediate_reduce_fraction,
            "weighted_loss_fraction": weighted_loss_fraction,
            "legs": leg_details,
            "management_stop_mode": "current_managed_position" if apply_immediate_reduction else "new_exposure",
        }

    def _build_stop_profile_from_entry_decision(self, decision: StrategyDecision, entry_price: float) -> dict:
        stop_price = safe_float(decision.stop_loss_price, 0.0) or 0.0
        if stop_price <= 0:
            return {"allowed": False, "code": "missing_stop_loss", "message": "Entry decision is missing a usable stop-loss price."}
        side = decision.action
        if side == "long" and stop_price >= entry_price:
            return {"allowed": False, "code": "invalid_long_stop", "message": "Long entry stop-loss must be below the assumed entry price."}
        if side == "short" and stop_price <= entry_price:
            return {"allowed": False, "code": "invalid_short_stop", "message": "Short entry stop-loss must be above the assumed entry price."}
        loss_fraction = abs(entry_price - stop_price) / max(entry_price, 1e-12)
        if loss_fraction <= 0:
            return {"allowed": False, "code": "zero_stop_distance", "message": "Computed stop distance is zero."}
        return {
            "allowed": True,
            "code": "ok",
            "stop_coverage_fraction": 1.0,
            "weighted_loss_fraction": loss_fraction,
            "legs": [
                {
                    "name": "entry_stop",
                    "close_fraction": 1.0,
                    "stop_price": stop_price,
                    "loss_fraction": loss_fraction,
                }
            ],
        }

    def _build_stop_profile_from_management_decision(self, decision: ManagementDecision, entry_price: float) -> dict:
        if decision.action not in MANAGEMENT_EXPOSURE_ACTION_VALUES:
            return {"allowed": False, "code": "missing_stop_plan", "message": "Management decision does not define an exposure-increasing stop-loss plan."}
        synthetic_entry = build_management_exposure_entry_decision(decision)
        return self._build_stop_profile_from_entry_decision(synthetic_entry, entry_price)

    def _risk_session_active_soft_stop_price(self, rs: RiskSession) -> float:
        explicit = max(0.0, float(getattr(rs, "active_soft_stop_price", 0.0) or 0.0))
        if explicit > 0.0:
            return explicit
        if bool(getattr(rs, "tp2_hit", False)):
            return 0.0
        if bool(getattr(rs, "tp1_hit", False)):
            return max(0.0, float(getattr(rs, "post_tp1_stop_price", 0.0) or 0.0))
        return max(0.0, float(getattr(rs, "initial_stop_price", 0.0) or getattr(rs, "stop_loss_price", 0.0) or 0.0))

    @staticmethod
    def _risk_session_stop_breach_amount(side: str, price: float, stop_price: float) -> float:
        if side == "long":
            return max(0.0, float(stop_price or 0.0) - float(price or 0.0))
        if side == "short":
            return max(0.0, float(price or 0.0) - float(stop_price or 0.0))
        return 0.0

    def _risk_session_has_resting_stop(self, symbol: str) -> bool:
        """True when the risk session for ``symbol`` has a stop order resting on the exchange."""
        rs = getattr(self, "risk_session", None)
        if rs is None or not bool(getattr(rs, "use_resting_exit_orders", False)):
            return False
        session_symbol = canonicalize_execution_symbol(getattr(rs, "symbol", "") or getattr(self, "symbol", "") or "")
        if session_symbol and symbol and session_symbol != symbol:
            return False
        for ref in list(getattr(rs, "resting_exit_orders", None) or []):
            if not isinstance(ref, dict):
                continue
            if str(ref.get("tpsl", "") or "").lower() == "sl" or str(ref.get("leg_type", "") or "").lower() in {"stop", "stop_loss", "hard_stop"}:
                return True
        return False

    @staticmethod
    def _risk_session_leg_trigger_price(leg: ExitLeg) -> float:
        for condition in list(getattr(leg, "when_all", []) or []):
            level = max(0.0, float(getattr(condition, "level", 0.0) or 0.0))
            if level > 0.0:
                return level
        return 0.0

    def _risk_session_leg_log_items(self, legs: List[ExitLeg]) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for leg in list(legs or []):
            if leg is None:
                continue
            items.append(
                {
                    "name": str(getattr(leg, "name", "") or ""),
                    "trigger_price": self._risk_session_leg_trigger_price(leg),
                    "close_fraction": max(0.0, float(getattr(leg, "close_fraction", 0.0) or 0.0)),
                }
            )
        return items

    @staticmethod
    def _risk_session_leg_brief(items: List[Dict[str, Any]]) -> str:
        parts: List[str] = []
        for item in list(items or []):
            name = str(item.get("name", "") or "unknown")
            price = _status_format_price(item.get("trigger_price"))
            fraction = max(0.0, float(item.get("close_fraction", 0.0) or 0.0))
            part = name
            if price:
                part += f"@{price}"
            if fraction > 0.0:
                part += f"x{format_query_amount(fraction)}"
            parts.append(part)
        return ",".join(parts) if parts else "none"

    def _iter_risk_session_exit_order_specs(self, session: RiskSession, leg_type_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        remaining_size_abs = abs(float(session.expected_size or 0.0))
        if remaining_size_abs <= 0.0:
            return specs

        def append_specs(leg_type: str, legs: List[ExitLeg]) -> None:
            if leg_type_filter and leg_type != leg_type_filter:
                return
            active: List[Dict[str, Any]] = []
            for leg in list(legs or []):
                key = f"{leg_type}::{leg.name}"
                if key in session.executed_leg_names:
                    continue
                if len(list(leg.when_all or [])) != 1:
                    continue
                condition = leg.when_all[0]
                cond_type = str(getattr(condition, "type", "") or "")
                trigger_price = float(getattr(condition, "level", 0.0) or 0.0)
                if cond_type not in {"price_ge", "price_le"} or trigger_price <= 0.0:
                    continue
                active.append({
                    "key": key,
                    "name": leg.name,
                    "trigger_price": trigger_price,
                    "close_fraction": float(leg.close_fraction or 0.0),
                    "tpsl": "tp" if leg_type == "take_profit" else "sl",
                    "leg_type": leg_type,
                })
            total_fraction = sum(max(0.0, float(item.get("close_fraction", 0.0) or 0.0)) for item in active)
            if total_fraction <= 0.0:
                return
            if (
                leg_type == "take_profit"
                and bool(getattr(session, "staged_exit_enabled", False))
                and bool(getattr(session, "take_profit_legs_scale_from_initial_size", False))
            ):
                allocated_size = 0.0
                qty_tol = self._risk_session_order_qty_tolerance()
                for item in active:
                    close_fraction = float(item.get("close_fraction", 0.0) or 0.0)
                    target_size = (
                        self._staged_tp_target_size_abs(session, str(item.get("name", "") or ""))
                        if str(item.get("name", "") or "").startswith("stage_tp")
                        else self._align_risk_exit_size_to_precision(
                            abs(float(getattr(session, "staged_exit_size_basis_abs", 0.0) or getattr(session, "initial_size_abs", 0.0) or 0.0)) * close_fraction,
                            str(getattr(session, "symbol", "") or ""),
                        )
                    )
                    completed_size = self._staged_tp_completed_size_abs(session, str(item.get("name", "") or ""))
                    remaining_target = max(0.0, target_size - completed_size)
                    remaining_capacity = max(0.0, remaining_size_abs - allocated_size)
                    close_size = min(remaining_target, remaining_capacity)
                    if close_size <= qty_tol:
                        continue
                    item["close_size"] = close_size
                    allocated_size += close_size
                    specs.append(item)
                return
            for item in active:
                close_fraction = float(item.get("close_fraction", 0.0) or 0.0)
                if leg_type == "take_profit" and bool(getattr(session, "take_profit_legs_scale_from_initial_size", False)):
                    item["close_size"] = min(
                        remaining_size_abs,
                        self._align_risk_exit_size_to_precision(
                            abs(float(session.initial_size_abs or 0.0)) * close_fraction,
                            str(getattr(session, "symbol", "") or ""),
                        ),
                    )
                else:
                    item["close_size"] = self._align_risk_close_size_for_session(
                        session,
                        remaining_size_abs * (close_fraction / total_fraction),
                        max_size=remaining_size_abs,
                    )
                specs.append(item)

        append_specs("take_profit", session.take_profit_legs)
        append_specs("stop_loss", session.stop_loss_legs)
        return specs
