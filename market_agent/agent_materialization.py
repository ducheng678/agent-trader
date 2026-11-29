import math
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from market_agent.calibration import (
    extract_raw_confidence_value,
    get_opposite_event_config,
    normalize_confidence_value,
)
from market_agent.constants import MANAGEMENT_EXPOSURE_ACTION_VALUES
from market_agent.ops import trader_metrics
from market_agent.models import (
    Condition,
    EntryScenario,
    ExecuteWhenAll,
    ExitLeg,
    ManagementDecision,
    PositionManagementPlan,
    RiskSession,
    Scenario,
    StrategyDecision,
    _coerce_observe_when_all,
)
from market_agent.playbook import GenericPlaybook
from market_agent.positions import snapshot_has_open_position
from market_agent.presentation import default_observation_starts_when, normalize_entry_price
from market_agent.runtime_views import (
    build_empty_management_decision,
    build_empty_position_management_plan,
    build_empty_strategy_decision,
)
from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import format_query_amount, safe_float
from market_agent.materialization import MaterializationPartsMixin


class MaterializationMixin(MaterializationPartsMixin):
    def _record_position_mismatch(self, reason: str, *, symbol: str = "", local: Any = None, exchange: Any = None) -> None:
        """Local position state disagreed with the exchange: count it and say so (never raises)."""
        try:
            resolved = canonicalize_execution_symbol(symbol or getattr(self, "symbol", "") or "") or "unknown"
            trader_metrics.record_position_mismatch(resolved)
            print(f"[warn] position_mismatch symbol={resolved} reason={reason} local={local!r} exchange={exchange!r}")
            audit = getattr(self, "_audit_event", None)
            if callable(audit):
                audit("position_mismatch", {"symbol": resolved, "reason": reason, "local": local, "exchange": exchange})
        except Exception:
            return
        self._check_position_mismatch_persistence(reason, symbol=resolved, local=local, exchange=exchange)

    def _derive_local_sizing(
        self,
        *,
        side: str,
        decision_context: Any,
        position_snapshot: dict,
        management_plan: Optional[PositionManagementPlan] = None,
    ) -> dict:
        entry_price, entry_reference_source = self._resolve_decision_entry_reference(decision_context, position_snapshot)
        if entry_price is None or entry_price <= 0:
            return {"allowed": False, "code": "missing_entry_price", "message": "Could not determine a valid entry reference price."}
        def build_stop_profile() -> dict:
            if isinstance(decision_context, ManagementDecision) and decision_context.action in MANAGEMENT_EXPOSURE_ACTION_VALUES:
                return self._build_stop_profile_from_management_decision(decision_context, entry_price)
            if isinstance(decision_context, StrategyDecision):
                return self._build_stop_profile_from_entry_decision(decision_context, entry_price)
            if management_plan is not None:
                return self._build_stop_profile_from_management(side, entry_price, management_plan, apply_immediate_reduction=False)
            return {"allowed": False, "code": "missing_stop_plan", "message": "No stop-loss plan is available for local sizing."}

        stop_profile = build_stop_profile()
        if not stop_profile.get("allowed"):
            return dict(stop_profile)
        symbol_for_risk = canonicalize_execution_symbol(position_snapshot.get("symbol", "") or getattr(self, "symbol", "") or "")
        stop_price = safe_float((stop_profile.get("legs") or [{}])[0].get("stop_price"), 0.0) or 0.0
        correction = self._maybe_clip_profile_stop_loss(
            side=side,
            entry_price=float(entry_price),
            stop_price=stop_price,
            symbol=symbol_for_risk,
        )
        if correction.get("applied"):
            corrected_stop = float(correction.get("stop_loss_price", 0.0) or 0.0)
            if isinstance(decision_context, (StrategyDecision, ManagementDecision)):
                decision_context.stop_loss_price = corrected_stop
            if management_plan is not None and getattr(management_plan, "action_decision", None) is not None:
                management_plan.action_decision.stop_loss_price = corrected_stop
            stop_profile = build_stop_profile()
            if not stop_profile.get("allowed"):
                failed = dict(stop_profile)
                failed["profile_r_clip_correction"] = correction
                if correction.get("liquidity_band") == "low_liquidity":
                    failed["low_liquidity_r_correction"] = correction
                return failed
            self._audit_event("profile_stop_loss_clipped", correction)
        if correction:
            stop_profile["profile_r_clip_correction"] = correction
            if correction.get("liquidity_band") == "low_liquidity":
                stop_profile["low_liquidity_r_correction"] = correction
        weighted_stop_loss_fraction = float(stop_profile.get("weighted_loss_fraction", 0.0) or 0.0)
        if weighted_stop_loss_fraction <= 0:
            return {"allowed": False, "code": "zero_stop_distance", "message": "Computed stop distance is zero."}
        fee_profile = self._build_fee_loss_profile(
            include_entry_fee=True,
            include_exit_fee=True,
        )
        weighted_fee_fraction = float(fee_profile.get("total_fee_fraction", 0.0) or 0.0)
        weighted_total_loss_fraction = weighted_stop_loss_fraction + weighted_fee_fraction
        remaining_capital_usd = self._available_perp_margin_for_symbol(position_snapshot)
        margin_basis_usd = self._margin_basis_for_target_position(position_snapshot)
        max_leverage = int(position_snapshot.get("max_leverage", 0) or 0)
        if max_leverage <= 0:
            max_leverage = int((self.reader.get_market_spec(position_snapshot.get("symbol", self.symbol)) or {}).get("max_leverage", 0) or 0)
        if max_leverage <= 0:
            return {"allowed": False, "code": "missing_max_leverage", "message": "Could not determine symbol max leverage for local sizing."}
        max_planned_loss_usd = self._current_max_planned_loss_usd(position_snapshot=position_snapshot)
        max_notional_by_loss_usd = (
            max_planned_loss_usd / weighted_total_loss_fraction if max_planned_loss_usd > 0 and weighted_total_loss_fraction > 0 else 0.0
        )
        max_notional_by_margin_usd = margin_basis_usd * max_leverage
        max_allowed_notional_usd = min(max_notional_by_loss_usd, max_notional_by_margin_usd)
        if max_allowed_notional_usd <= 0:
            return {"allowed": False, "code": "zero_notional", "message": "Local sizing produced zero allowed notional."}
        if margin_basis_usd <= 0:
            return {"allowed": False, "code": "zero_capital", "message": "No capital is available for local sizing."}
        recommended_leverage = max(1, min(max_leverage, int(math.ceil(max_allowed_notional_usd / max(margin_basis_usd, 1e-12) - 1e-12))))
        estimated_margin_used_usd = margin_basis_usd
        return {
            "allowed": True,
            "code": "ok",
            "entry_price": entry_price,
            "entry_reference_source": entry_reference_source,
            "weighted_stop_loss_fraction": weighted_stop_loss_fraction,
            "weighted_fee_fraction": weighted_fee_fraction,
            "weighted_total_loss_fraction": weighted_total_loss_fraction,
            "fee_profile": fee_profile,
            "max_notional_by_loss_usd": max_notional_by_loss_usd,
            "max_notional_by_margin_usd": max_notional_by_margin_usd,
            "max_allowed_notional_usd": max_allowed_notional_usd,
            "suggested_notional_usd": max_allowed_notional_usd,
            "requested_leverage": recommended_leverage,
            "planned_margin_used_usd": estimated_margin_used_usd,
            "planned_max_loss_usd": max_planned_loss_usd,
            "max_planned_loss_usd": max_planned_loss_usd,
            "remaining_capital_usd": remaining_capital_usd,
            "margin_basis_usd": margin_basis_usd,
            "current_margin_credit_usd": 0.0,
            "released_margin_usd": 0.0,
            "max_leverage": max_leverage,
            "stop_profile": stop_profile,
            "source": "system_risk_bounded_from_entry_and_stop",
        }
    def _build_fee_loss_profile(self, *, include_entry_fee: bool, include_exit_fee: bool) -> dict:
        getter = getattr(self.reader, "get_user_fee_rates", None)
        fee_rates = {}
        if callable(getter):
            try:
                fee_rates = dict(getter() or {})
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                fee_rates = {"known": False, "error": str(exc)}
        taker_fee_rate = max(0.0, safe_float((fee_rates or {}).get("taker_fee_rate"), 0.0) or 0.0)
        entry_fee_fraction = taker_fee_rate if include_entry_fee else 0.0
        exit_fee_fraction = taker_fee_rate if include_exit_fee else 0.0
        total_fee_fraction = entry_fee_fraction + exit_fee_fraction
        return {
            "known": bool((fee_rates or {}).get("known", False) or total_fee_fraction > 0),
            "source": str((fee_rates or {}).get("source", "unavailable") or "unavailable"),
            "taker_fee_rate": taker_fee_rate,
            "entry_fee_fraction": entry_fee_fraction,
            "exit_fee_fraction": exit_fee_fraction,
            "total_fee_fraction": total_fee_fraction,
            "include_entry_fee": bool(include_entry_fee),
            "include_exit_fee": bool(include_exit_fee),
        }
    def _convert_entry_decision_to_management_decision(
        self,
        decision: StrategyDecision,
        position_snapshot: dict,
        all_positions: Optional[Dict[str, Any]] = None,
        allow_immediate_reverse: bool = False,
        trigger_confidence_raw: Optional[float] = None,
        debug_context: Optional[Dict[str, Any]] = None,
    ) -> ManagementDecision:
        current_side, current_notional = self._position_side_and_notional(position_snapshot)
        target_notional, sizing = self._estimate_live_position_target_notional_from_entry(decision, position_snapshot, all_positions)
        tolerance_usd = max(1.0, float(self.local_risk_tolerance_usd or 0.0))
        close_fraction_no_change_tolerance = min(max(float(getattr(self, "local_no_change_close_fraction_tolerance", 0.01) or 0.01), 0.0), 1.0)
        normalized_confidence = normalize_confidence_value(trigger_confidence_raw, symbol=self.symbol)
        action = "no_change"
        close_fraction = 0.0
        new_notional_usd = current_notional if current_side in {"long", "short"} else 0.0
        continue_entry_plan_after_close = False
        entry_action = str(decision.action or "no_trade")
        comparison_target_notional = target_notional
        target_side = entry_action if entry_action in {"long", "short"} else ""
        same_side_comparison_applied = False
        trigger_confidence_scaling_mode = "none"
        confidence_gated_no_change = False
        opposite_event_decision: Optional[Dict[str, Any]] = None
        no_change_reason = ""
        if entry_action == "no_trade":
            action = "no_change"
            no_change_reason = "entry_no_trade"
        elif entry_action in {"long", "short"}:
            is_opposite_signal = current_side in {"long", "short"} and target_side in {"long", "short"} and current_side != target_side
            if normalized_confidence is not None and normalized_confidence <= 0.0 and not is_opposite_signal:
                confidence_gated_no_change = True
                action = "no_change"
                new_notional_usd = current_notional if current_side in {"long", "short"} else 0.0
                no_change_reason = "confidence_gate"
            else:
                if current_side == target_side:
                    same_side_comparison_applied = True
                    comparison_target_notional = self._adjust_same_side_target_notional_for_comparison(
                        target_side=target_side,
                        target_notional=target_notional,
                        decision=decision,
                        position_snapshot=position_snapshot,
                    )
                    margin_cap_notional = max(0.0, float((sizing.get("max_notional_by_margin_usd") if sizing.get("allowed") else 0.0) or 0.0))
                    if margin_cap_notional > 0.0:
                        comparison_target_notional = min(comparison_target_notional, margin_cap_notional)
                    if normalized_confidence is not None:
                        trigger_confidence_scaling_mode = "same_side_delta"
                        comparison_target_notional = max(
                            0.0,
                            current_notional + normalized_confidence * (comparison_target_notional - current_notional),
                        )
                if current_side == "flat":
                    if normalized_confidence is not None:
                        trigger_confidence_scaling_mode = "flat_open_target"
                        comparison_target_notional = max(0.0, normalized_confidence * target_notional)
                    if target_notional > tolerance_usd:
                        if comparison_target_notional > tolerance_usd:
                            action = target_side
                            new_notional_usd = comparison_target_notional
                        else:
                            action = "no_change"
                            new_notional_usd = 0.0
                            no_change_reason = "flat_target_too_small"
                    else:
                        action = "no_change"
                        new_notional_usd = 0.0
                        no_change_reason = "flat_target_too_small"
                elif current_side == target_side:
                    if comparison_target_notional > current_notional + tolerance_usd:
                        action = "add_to_long" if target_side == "long" else "add_to_short"
                        new_notional_usd = comparison_target_notional
                    elif current_notional > tolerance_usd and comparison_target_notional <= tolerance_usd:
                        close_fraction = 1.0
                        action = "close"
                        new_notional_usd = 0.0
                    elif current_notional > tolerance_usd and comparison_target_notional < current_notional - tolerance_usd:
                        close_fraction = min(max((current_notional - comparison_target_notional) / max(current_notional, 1e-12), 0.0), 1.0)
                        if close_fraction >= 0.999999:
                            action = "close"
                            new_notional_usd = 0.0
                        elif close_fraction < close_fraction_no_change_tolerance:
                            action = "no_change"
                            close_fraction = 0.0
                            new_notional_usd = current_notional
                            no_change_reason = "same_side_delta_too_small"
                        else:
                            action = "trim"
                            new_notional_usd = comparison_target_notional
                    else:
                        action = "no_change"
                        new_notional_usd = current_notional
                        no_change_reason = "same_side_delta_too_small"
                else:
                    if normalized_confidence is not None:
                        trigger_confidence_scaling_mode = "reverse_new_side"
                        comparison_target_notional = max(0.0, normalized_confidence * target_notional)
                    raw_opposite_confidence = extract_raw_confidence_value(trigger_confidence_raw)
                    opposite_event_decision = self._decide_opposite_event_action(
                        current_side=current_side,
                        target_side=target_side,
                        opposite_conf_raw=raw_opposite_confidence,
                    )
                    opposite_decision = str((opposite_event_decision or {}).get("decision", "") or "")
                    if opposite_decision == "no_change":
                        action = "no_change"
                        new_notional_usd = current_notional
                        no_change_reason = str((opposite_event_decision or {}).get("reason", "") or "opposite_event_no_change")
                    elif opposite_decision == "reverse":
                        if comparison_target_notional > tolerance_usd and allow_immediate_reverse:
                            action = "reverse_to_long" if target_side == "long" else "reverse_to_short"
                            new_notional_usd = comparison_target_notional
                        elif comparison_target_notional > tolerance_usd:
                            action = "close"
                            close_fraction = 1.0
                            new_notional_usd = 0.0
                            continue_entry_plan_after_close = True
                        else:
                            action = "close"
                            close_fraction = 1.0
                            new_notional_usd = 0.0
                            continue_entry_plan_after_close = False
                            no_change_reason = "opposite_reverse_target_too_small_flatten"
                    elif opposite_decision == "flatten":
                        action = "close"
                        close_fraction = 1.0
                        new_notional_usd = 0.0
                        continue_entry_plan_after_close = False
                    elif opposite_decision == "trim":
                        close_fraction = min(max(float((opposite_event_decision or {}).get("close_fraction", 0.0) or 0.0), 0.0), 1.0)
                        if close_fraction >= 0.999999:
                            action = "close"
                            new_notional_usd = 0.0
                            continue_entry_plan_after_close = False
                        elif close_fraction < close_fraction_no_change_tolerance:
                            action = "no_change"
                            close_fraction = 0.0
                            new_notional_usd = current_notional
                            no_change_reason = "opposite_trim_too_small"
                        else:
                            action = "trim"
                            new_notional_usd = max(0.0, current_notional * (1.0 - close_fraction))
                    else:
                        if comparison_target_notional > tolerance_usd and allow_immediate_reverse:
                            action = "reverse_to_long" if target_side == "long" else "reverse_to_short"
                            new_notional_usd = comparison_target_notional
                        elif comparison_target_notional > tolerance_usd:
                            action = "close"
                            close_fraction = 1.0
                            new_notional_usd = 0.0
                            continue_entry_plan_after_close = True
                        else:
                            action = "close"
                            close_fraction = 1.0
                            new_notional_usd = 0.0
                            continue_entry_plan_after_close = False
        low_liquidity_trade_block: Optional[Dict[str, Any]] = None
        if action in MANAGEMENT_EXPOSURE_ACTION_VALUES:
            symbol_for_profile = canonicalize_execution_symbol(
                position_snapshot.get("symbol", "") or getattr(self, "symbol", "") or ""
            )
            low_liquidity_profile = self._low_liquidity_trade_disabled_profile_for_symbol(symbol_for_profile)
            if low_liquidity_profile is not None:
                low_liquidity_trade_block = {
                    "code": "low_liquidity_trading_disabled",
                    "profile": low_liquidity_profile.name,
                    "symbol": symbol_for_profile,
                    "low_liquidity_source": "trade_disabled_weekday",
                    "low_liquidity_trade_disabled_weekdays": list(
                        low_liquidity_profile.low_liquidity_trade_disabled_weekdays or ()
                    ),
                    "original_action": action,
                    "current_side": current_side,
                    "current_notional_usd": current_notional,
                    "target_notional_usd": target_notional,
                    "comparison_target_notional_usd": comparison_target_notional,
                    "entry_action": entry_action,
                }
                self._audit_event("low_liquidity_trade_blocked", low_liquidity_trade_block)
                action = "no_change"
                close_fraction = 0.0
                new_notional_usd = current_notional if current_side in {"long", "short"} else 0.0
                continue_entry_plan_after_close = False
                no_change_reason = "low_liquidity_trading_disabled"
        if debug_context is not None:
            debug_context.update(
                {
                    "current_side": current_side,
                    "current_notional_usd": current_notional,
                    "target_side": target_side,
                    "target_notional_usd": target_notional,
                    "trigger_confidence_raw": extract_raw_confidence_value(trigger_confidence_raw),
                    "trigger_confidence": normalized_confidence,
                    "trigger_confidence_scaling_mode": trigger_confidence_scaling_mode,
                    "comparison_target_notional_usd": comparison_target_notional,
                    "confidence_gated_no_change": confidence_gated_no_change,
                    "opposite_event_decision": opposite_event_decision,
                    "no_change_reason": no_change_reason,
                    "no_change_should_refresh": no_change_reason == "same_side_delta_too_small",
                    "low_liquidity_trade_block": low_liquidity_trade_block,
                    "same_side_comparison_applied": same_side_comparison_applied,
                    "tolerance_usd": tolerance_usd,
                    "materialized_action": action,
                }
            )
        if action == "close" and current_side in {"long", "short"}:
            continue_entry_plan_after_close = True
        margin_basis_usd = float((sizing.get("margin_basis_usd") if sizing.get("allowed") else 0.0) or 0.0)
        leverage = (
            max(1, int(math.ceil(max(0.0, float(new_notional_usd or 0.0)) / max(margin_basis_usd, 1e-12) - 1e-12)))
            if max(0.0, float(new_notional_usd or 0.0)) > 0 and margin_basis_usd > 0
            else 0
        )
        max_leverage = int((sizing.get("max_leverage") if sizing.get("allowed") else 0) or 0)
        if leverage > 0 and max_leverage > 0:
            leverage = min(leverage, max_leverage)
        planned_max_loss_usd = float((sizing.get("max_planned_loss_usd") if sizing.get("allowed") else decision.planned_max_loss_usd) or 0.0)
        materialized_decision = ManagementDecision(
            action=action,
            close_fraction=close_fraction,
            new_notional_usd=max(0.0, float(new_notional_usd or 0.0)),
            entry_price=float(decision.entry_price or 0.0),
            stop_loss_price=float(decision.stop_loss_price or 0.0),
            planned_max_loss_usd=planned_max_loss_usd,
            leverage=leverage,
            margin_basis_usd=margin_basis_usd,
            continue_entry_plan_after_close=continue_entry_plan_after_close,
        )
        if isinstance(opposite_event_decision, dict):
            setattr(materialized_decision, "opposite_event_decision", dict(opposite_event_decision))
        return materialized_decision
    def _convert_entry_scenario_to_management_scenario(
        self,
        scenario: EntryScenario,
    ) -> Optional[Scenario]:
        return Scenario(
            observe_when_all=_coerce_observe_when_all(scenario.observe_when_all),
            execute_when_all=ExecuteWhenAll(
                condition=scenario.execute_when_all.condition,
                timeout_seconds=int(scenario.execute_when_all.timeout_seconds or 0),
            ),
            observation_starts_when=default_observation_starts_when(scenario.observe_when_all, scenario.execute_when_all.condition),
        )
    def _materialize_live_position_management_from_entry_plan(
        self,
        playbook: GenericPlaybook,
        position_snapshot: dict,
        all_positions: Optional[Dict[str, Any]] = None,
    ) -> GenericPlaybook:
        current_side, current_notional = self._position_side_and_notional(position_snapshot)
        entry_action_decision = playbook.entry_plan.action_decision
        materialization_debug: Dict[str, Any] = {}
        converted_action_decision = self._convert_entry_decision_to_management_decision(
            entry_action_decision,
            position_snapshot,
            all_positions,
            allow_immediate_reverse=bool(playbook.entry_plan.execute_now),
            trigger_confidence_raw=playbook.trigger_confidence_raw,
            debug_context=materialization_debug,
        )
        converted_scenario = (
            self._convert_entry_scenario_to_management_scenario(playbook.entry_plan.scenario)
            if playbook.entry_plan.scenario is not None
            else None
        )
        forced_immediate_close_decision: Optional[ManagementDecision] = None
        forced_immediate_close_payload: Optional[Dict[str, Any]] = None
        if current_side in {"long", "short"} and converted_scenario is not None:
            if (
                str(getattr(converted_action_decision, "action", "") or "") == "close"
                and bool(getattr(converted_action_decision, "continue_entry_plan_after_close", False))
            ):
                source_action = str(getattr(entry_action_decision, "action", "") or "")
                if source_action == "long" and current_side == "short":
                    forced_reason = "trigger_reverse_long"
                elif source_action == "short" and current_side == "long":
                    forced_reason = "trigger_reverse_short"
                else:
                    forced_reason = "trigger_close"
                forced_immediate_close_decision = converted_action_decision
                forced_immediate_close_payload = {
                    "selected_symbol": playbook.selected_symbol,
                    "source_entry_action": source_action,
                    "forced_reason": forced_reason,
                    "forced_now_action": converted_action_decision.to_dict(),
                }
        no_change_should_refresh = bool(materialization_debug.get("no_change_should_refresh", False))
        immediate_same_side_refresh = bool(
            current_side in {"long", "short"}
            and playbook.entry_plan.execute_now
            and str(entry_action_decision.action or "") == current_side
            and converted_action_decision.action == "no_change"
            and no_change_should_refresh
            and (
                converted_action_decision.leverage > 0
                or float(converted_action_decision.stop_loss_price or 0.0) > 0.0
            )
        )
        execute_now = bool(
            playbook.entry_plan.execute_now
            and (
                converted_action_decision.action not in {"no_change"}
                or immediate_same_side_refresh
            )
        )
        materialized_action_decision = converted_action_decision
        materialized_scenario = None if execute_now else converted_scenario
        if forced_immediate_close_decision is not None:
            self._audit_event("position_management_forced_immediate_close", forced_immediate_close_payload)
            execute_now = True
            materialized_action_decision = forced_immediate_close_decision
            materialized_scenario = None
        risk_session_passthrough = bool(
            current_side in {"long", "short"}
            and str(getattr(materialized_action_decision, "action", "") or "") == "no_change"
            and not no_change_should_refresh
        )
        if str(getattr(materialized_action_decision, "action", "") or "") == "no_change" and not no_change_should_refresh:
            materialized_action_decision = ManagementDecision(
                **{
                    **materialized_action_decision.to_dict(),
                    "close_fraction": 0.0,
                    "entry_price": 0.0,
                    "stop_loss_price": 0.0,
                    "planned_max_loss_usd": 0.0,
                    "leverage": 0,
                    "margin_basis_usd": 0.0,
                    "continue_entry_plan_after_close": False,
                }
            )
        if bool(playbook.entry_plan.execute_now) and str(materialized_action_decision.action or "") == "close":
            materialized_action_decision = ManagementDecision(**{**materialized_action_decision.to_dict(), "continue_entry_plan_after_close": False})
        comparison_target_notional = safe_float(materialization_debug.get("comparison_target_notional_usd"), None)
        if comparison_target_notional is not None and current_side in {"long", "short"} and str(entry_action_decision.action or "") == current_side:
            raw_target_notional = safe_float(materialization_debug.get("target_notional_usd"), 0.0) or 0.0
            print(
                "[materialize_notional_compare] "
                f"current_notional_usd={format_query_amount(current_notional)} | "
                f"comparison_target_notional={format_query_amount(comparison_target_notional)} | "
                f"target_notional_usd={format_query_amount(raw_target_notional)} | "
                f"materialized_action={converted_action_decision.action}"
            )
        playbook.position_management = PositionManagementPlan(
            execute_now=execute_now,
            action_decision=materialized_action_decision,
            scenario=materialized_scenario,
        )
        if risk_session_passthrough:
            setattr(playbook.position_management, "risk_session_passthrough", True)
        if converted_action_decision.action in MANAGEMENT_EXPOSURE_ACTION_VALUES:
            playbook.post_fill_risk_template = PositionManagementPlan(
                execute_now=False,
                action_decision=ManagementDecision(
                    **{
                        **build_empty_management_decision().to_dict(),
                        "entry_price": float(entry_action_decision.entry_price or 0.0),
                        "stop_loss_price": float(entry_action_decision.stop_loss_price or 0.0),
                        "leverage": int(entry_action_decision.requested_leverage or 0),
                    }
                ),
                scenario=None,
            )
        self._audit_event(
            "entry_plan_materialized",
            {
                "selected_symbol": playbook.selected_symbol,
                "current_side": current_side,
                "current_notional_usd": current_notional,
                "target_notional_usd": safe_float(materialization_debug.get("target_notional_usd"), 0.0) or 0.0,
                "comparison_target_notional_usd": safe_float(materialization_debug.get("comparison_target_notional_usd"), 0.0) or 0.0,
                "same_side_comparison_applied": bool(materialization_debug.get("same_side_comparison_applied", False)),
                "opposite_event_decision": materialization_debug.get("opposite_event_decision"),
                "materialization_debug": materialization_debug,
                "entry_plan": playbook.entry_plan.to_dict(),
                "materialized_position_management": playbook.position_management.to_dict(),
                "materialized_post_fill_risk_template": playbook.post_fill_risk_template.to_dict(),
            },
        )
        return playbook
    def _disable_nontradable_entry(self, playbook: GenericPlaybook, candidate: Dict[str, Any]) -> GenericPlaybook:
        note = (
            f"当前最值得关注的候选是 {playbook.selected_symbol or candidate.get('trade_symbol_key') or candidate.get('candidate_key')}, "
            "但该候选当前不能直接在 Hyperliquid 执行，因此本地已拦截自动执行。"
        )
        playbook.entry_plan.execute_now = False
        playbook.entry_plan.action_decision = build_empty_strategy_decision()
        playbook.entry_plan.scenario = None
        playbook.position_management = build_empty_position_management_plan()
        playbook.post_fill_risk_template = build_empty_position_management_plan()
        playbook.display_answer = f"{playbook.display_answer}\n\n[本地执行校验] {note}".strip()
        return playbook
