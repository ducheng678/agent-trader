"""Price alignment, exit legs, R multiples and the margin basis of a target position."""

import os
from typing import Any, Dict, List, Optional, Tuple

from market_agent.models import (
    Condition,
    ExitLeg,
    ManagementDecision,
    StrategyDecision,
)
from market_agent.playbook import GenericPlaybook
from market_agent.presentation import (
    normalize_entry_price,
)


class PricingMixin:
    """Price alignment, exit legs, R multiples and the margin basis of a target position."""

    def _current_max_planned_loss_usd(
        self,
        *,
        position_snapshot: Optional[dict] = None,
        all_positions: Optional[dict] = None,
    ) -> float:
        account_equity_usd = 0.0
        if isinstance(position_snapshot, dict):
            account_equity_usd = max(0.0, float(position_snapshot.get("account_equity_usd", 0.0) or 0.0))
        if account_equity_usd <= 0.0 and isinstance(all_positions, dict):
            account_equity_usd = max(0.0, float(all_positions.get("account_equity_usd", 0.0) or 0.0))
        max_planned_loss_ratio_raw = getattr(self, "max_planned_loss_ratio", None)
        max_planned_loss_usd_fallback_raw = getattr(
            self,
            "max_planned_loss_usd_fallback",
            getattr(self, "max_planned_loss_usd", None),
        )
        if max_planned_loss_ratio_raw is None and max_planned_loss_usd_fallback_raw is None:
            from market_agent.execution.risk_guard import RiskLimits

            max_planned_loss_ratio_raw = RiskLimits.from_env().max_planned_loss_ratio
        if max_planned_loss_usd_fallback_raw is None:
            max_planned_loss_usd_fallback_raw = os.getenv(
                "MAX_PLANNED_LOSS_USD",
                os.getenv("MAX_TRADE_LOSS_USD", os.getenv("PLANNED_MAX_LOSS_USD", "100")),
            )
        max_planned_loss_ratio = max(0.0, float(max_planned_loss_ratio_raw or 0.0))
        max_planned_loss_usd_fallback = max(0.0, float(max_planned_loss_usd_fallback_raw or 0.0))
        if max_planned_loss_ratio > 0.0 and account_equity_usd > 0.0:
            return account_equity_usd * max_planned_loss_ratio
        return max_planned_loss_usd_fallback

    @staticmethod
    def _available_perp_margin_for_symbol(position_snapshot: dict) -> float:
        snapshot = position_snapshot if isinstance(position_snapshot, dict) else {}
        symbol_available_margin_usd = max(
            0.0,
            float(
                snapshot.get(
                    "isolated_available_margin_usd" if bool(snapshot.get("only_isolated", False)) else "cross_available_margin_usd",
                    0.0,
                )
                or 0.0
            ),
        )
        if symbol_available_margin_usd > 0:
            return symbol_available_margin_usd
        account_available_margin_usd = max(0.0, float(snapshot.get("available_margin_usd", 0.0) or 0.0))
        if account_available_margin_usd > 0:
            return account_available_margin_usd
        return max(0.0, float(snapshot.get("remaining_capital_usd", 0.0) or 0.0))

    @staticmethod
    def _margin_basis_for_target_position(position_snapshot: dict) -> float:
        snapshot = position_snapshot if isinstance(position_snapshot, dict) else {}
        symbol_margin_basis_usd = max(
            0.0,
            float(
                snapshot.get(
                    "isolated_margin_basis_usd" if bool(snapshot.get("only_isolated", False)) else "cross_margin_basis_usd",
                    0.0,
                )
                or 0.0
            ),
        )
        if symbol_margin_basis_usd > 0:
            return symbol_margin_basis_usd
        perp_margin_basis_usd = max(0.0, float(snapshot.get("perp_account_equity_usd", 0.0) or 0.0))
        if perp_margin_basis_usd > 0:
            return perp_margin_basis_usd
        account_margin_basis_usd = max(0.0, float(snapshot.get("account_equity_usd", 0.0) or 0.0))
        if account_margin_basis_usd > 0:
            return account_margin_basis_usd
        legacy_available_margin_usd = PricingMixin._available_perp_margin_for_symbol(snapshot)
        legacy_current_margin_usd = max(0.0, float(snapshot.get("margin_used", 0.0) or 0.0))
        return legacy_available_margin_usd + legacy_current_margin_usd

    def _risk_direction_sign(self, side: str) -> int:
        return 1 if side == "long" else -1 if side == "short" else 0

    def _price_from_r_multiple(self, side: str, entry_price: float, risk_distance: float, r_multiple: float) -> float:
        sign = self._risk_direction_sign(side)
        if sign == 0 or entry_price <= 0.0 or risk_distance <= 0.0:
            return 0.0
        return self._align_price_for_symbol(self.symbol, entry_price + (sign * risk_distance * float(r_multiple or 0.0)))

    def _build_single_exit_leg(self, *, side: str, trigger_price: float, exit_kind: str, name: str, note: str, close_fraction: float) -> Optional[ExitLeg]:
        trigger_price = self._align_price_for_symbol(self.symbol, trigger_price)
        if trigger_price <= 0.0:
            return None
        if exit_kind == "take_profit":
            condition_type = "price_ge" if side == "long" else "price_le"
        else:
            condition_type = "price_le" if side == "long" else "price_ge"
        return ExitLeg(
            name=name,
            note=note,
            when_all=[Condition(type=condition_type, level=trigger_price, note=note)],
            close_fraction=min(max(float(close_fraction or 0.0), 0.0), 1.0),
        )

    def _build_risk_session_stage_exit_legs(
        self,
        *,
        side: str,
        entry_price: float,
        stop_loss_price: float,
        staged_exit_params: Optional[Dict[str, Any]] = None,
    ) -> Optional[Tuple[List[ExitLeg], List[ExitLeg]]]:
        if side not in {"long", "short"} or entry_price <= 0.0 or stop_loss_price <= 0.0:
            return None
        if side == "long" and stop_loss_price >= entry_price:
            return None
        if side == "short" and stop_loss_price <= entry_price:
            return None
        risk_distance = abs(float(entry_price - stop_loss_price))
        if risk_distance <= 0.0:
            return None
        params = dict(staged_exit_params or {})
        tp1_r_multiple = max(0.0, float(params.get("tp1_r_multiple", getattr(self, "risk_tp1_r_multiple", 1.0)) or 0.0))
        tp2_r_multiple = max(tp1_r_multiple, float(params.get("tp2_r_multiple", getattr(self, "risk_tp2_r_multiple", 2.0)) or 0.0))
        tp1_close_fraction = min(max(0.0, float(params.get("tp1_close_fraction", getattr(self, "risk_tp1_close_fraction", 0.30)) or 0.0)), 1.0)
        tp2_close_fraction = min(max(0.0, float(params.get("tp2_close_fraction", getattr(self, "risk_tp2_close_fraction", 0.40)) or 0.0)), 1.0)
        tp1_price = self._price_from_r_multiple(side, entry_price, risk_distance, tp1_r_multiple)
        tp2_price = self._price_from_r_multiple(side, entry_price, risk_distance, tp2_r_multiple)
        tp1_leg = self._build_single_exit_leg(
            side=side,
            trigger_price=tp1_price,
            exit_kind="take_profit",
            name="stage_tp1",
            note="staged_take_profit_tp1",
            close_fraction=tp1_close_fraction,
        )
        tp2_leg = self._build_single_exit_leg(
            side=side,
            trigger_price=tp2_price,
            exit_kind="take_profit",
            name="stage_tp2",
            note="staged_take_profit_tp2",
            close_fraction=tp2_close_fraction,
        )
        initial_stop_leg = self._build_single_exit_leg(
            side=side,
            trigger_price=stop_loss_price,
            exit_kind="stop_loss",
            name="stage_initial_stop",
            note="staged_initial_stop",
            close_fraction=1.0,
        )
        take_profit_legs = [leg for leg in [tp1_leg, tp2_leg] if leg is not None and leg.close_fraction > 0.0]
        stop_loss_legs = [leg for leg in [initial_stop_leg] if leg is not None]
        if not take_profit_legs or not stop_loss_legs:
            return None
        return take_profit_legs, stop_loss_legs

    def _fee_adjusted_exit_target_price(
        self,
        *,
        side: str,
        entry_price: float,
        target_price: float,
        include_entry_fee: bool,
    ) -> float:
        adjusted_target_price = max(0.0, float(target_price or 0.0))
        if side not in {"long", "short"} or adjusted_target_price <= 0.0 or entry_price <= 0.0:
            return adjusted_target_price
        fee_profile = self._build_fee_loss_profile(
            include_entry_fee=include_entry_fee,
            include_exit_fee=True,
        )
        total_fee_fraction = max(0.0, float(fee_profile.get("total_fee_fraction", 0.0) or 0.0))
        if total_fee_fraction <= 0.0:
            return adjusted_target_price
        fee_price_delta = entry_price * total_fee_fraction
        if side == "long":
            adjusted_target_price += fee_price_delta
        else:
            adjusted_target_price -= fee_price_delta
        return max(0.0, adjusted_target_price)

    def _align_price_for_symbol(self, symbol: str, price: float) -> float:
        raw = max(0.0, float(price or 0.0))
        if raw <= 0.0:
            return 0.0
        reader = getattr(self, "reader", None)
        if reader is not None and hasattr(reader, "align_price_to_wire"):
            try:
                return float(reader.align_price_to_wire(symbol, raw) or 0.0)
            except Exception:
                pass
        if reader is not None and hasattr(reader, "get_sz_decimals"):
            try:
                sz_decimals = int(reader.get_sz_decimals(symbol) or 0)
                return round(float(f"{raw:.5g}"), max(0, 6 - sz_decimals))
            except Exception:
                pass
        return raw

    def _normalize_condition_prices_for_symbol(self, condition: Condition, symbol: str) -> Condition:
        condition.level = self._align_price_for_symbol(symbol, condition.level)
        condition.low = self._align_price_for_symbol(symbol, condition.low)
        condition.high = self._align_price_for_symbol(symbol, condition.high)
        return condition

    def _normalize_strategy_decision_prices_for_symbol(self, decision: StrategyDecision, symbol: str) -> StrategyDecision:
        decision.entry_price = self._align_price_for_symbol(symbol, decision.entry_price)
        decision.entry_price = normalize_entry_price(decision.entry_price)
        decision.stop_loss_price = self._align_price_for_symbol(symbol, decision.stop_loss_price)
        return decision

    def _normalize_management_decision_prices_for_symbol(self, decision: ManagementDecision, symbol: str) -> ManagementDecision:
        decision.entry_price = self._align_price_for_symbol(symbol, decision.entry_price)
        decision.entry_price = normalize_entry_price(decision.entry_price)
        decision.stop_loss_price = self._align_price_for_symbol(symbol, decision.stop_loss_price)
        return decision

    def _normalize_playbook_prices_for_symbol(self, playbook: GenericPlaybook, symbol: str) -> GenericPlaybook:
        self._normalize_strategy_decision_prices_for_symbol(playbook.entry_plan.action_decision, symbol)
        for scenario in ([playbook.entry_plan.scenario] if playbook.entry_plan.scenario is not None else []):
            scenario.observe_when_all = self._normalize_observe_when_all_for_symbol(scenario.observe_when_all, symbol)
            if scenario.execute_when_all.condition is not None:
                self._normalize_condition_prices_for_symbol(scenario.execute_when_all.condition, symbol)
        self._normalize_management_decision_prices_for_symbol(playbook.position_management.action_decision, symbol)
        for scenario in ([playbook.position_management.scenario] if playbook.position_management.scenario is not None else []):
            scenario.observe_when_all = self._normalize_observe_when_all_for_symbol(scenario.observe_when_all, symbol)
            if scenario.execute_when_all.condition is not None:
                self._normalize_condition_prices_for_symbol(scenario.execute_when_all.condition, symbol)
        self._normalize_management_decision_prices_for_symbol(playbook.post_fill_risk_template.action_decision, symbol)
        for scenario in ([playbook.post_fill_risk_template.scenario] if playbook.post_fill_risk_template.scenario is not None else []):
            scenario.observe_when_all = self._normalize_observe_when_all_for_symbol(scenario.observe_when_all, symbol)
            if scenario.execute_when_all.condition is not None:
                self._normalize_condition_prices_for_symbol(scenario.execute_when_all.condition, symbol)
        return playbook

    def _estimate_live_position_target_notional_from_entry(
        self,
        decision: StrategyDecision,
        position_snapshot: dict,
        all_positions: Optional[Dict[str, Any]],
    ) -> Tuple[float, Dict[str, Any]]:
        snapshot = dict(position_snapshot or {})
        all_positions = all_positions if isinstance(all_positions, dict) else {}
        for key in ("account_equity_usd", "available_margin_usd", "withdrawable_usd", "remaining_capital_usd"):
            if key not in snapshot and key in all_positions:
                snapshot[key] = all_positions.get(key)
        fallback_notional = max(0.0, float(decision.suggested_notional_usd or 0.0))
        if decision.action not in {"long", "short"}:
            return fallback_notional, {"allowed": False, "code": "not_exposure_action"}
        sizing = self._derive_local_sizing(
            side=decision.action,
            decision_context=decision,
            position_snapshot=snapshot,
            management_plan=None,
        )
        if sizing.get("allowed"):
            return max(0.0, float(sizing.get("suggested_notional_usd", 0.0) or 0.0)), sizing
        current_notional = abs(float(snapshot.get("notional_usd", 0.0) or 0.0))
        if fallback_notional > 0:
            return fallback_notional, sizing
        return current_notional, sizing
