"""Immediate playbook actions and decision execution through the Execution Gateway."""

from typing import Any, Dict, Optional

from market_agent.calibration import extract_raw_confidence_value
from market_agent.execution_loop.exceptional_actions import ExceptionalActionsMixin
from market_agent.logging_utils import print_line
from market_agent.models import (
    ManagementDecision,
    PositionManagementPlan,
    StrategyDecision,
)
from market_agent.playbook import GenericPlaybook
from market_agent.positions import snapshot_has_open_position
from market_agent.risk_engine.origin_trace import bound_order_context
from market_agent.security import action_guardian
from market_agent.presentation import (
    _status_decision_brief,
    _status_execution_result_brief,
)
from market_agent.runtime_views import (
    build_decision_execution_view,
    build_empty_position_management_plan,
)
from market_agent.utils import safe_float


class PlaybookActionsMixin(ExceptionalActionsMixin):
    """Immediate playbook actions and decision execution through the Execution Gateway."""

    def _resolve_immediate_playbook_action(
        self,
        playbook: GenericPlaybook,
        symbol_position: dict,
    ) -> Optional[Dict[str, Any]]:
        has_open_position = snapshot_has_open_position(symbol_position)
        position_state = "open" if has_open_position else "flat"
        if playbook.entry_plan.execute_now:
            self._audit_event(
                "playbook_immediate_action_ignored",
                {
                    "position_state": position_state,
                    "selected_symbol": playbook.selected_symbol,
                    "ignored_source": "entry_plan",
                    "reason": "runtime materializes entry_plan into position_management before execution.",
                    "ignored_decision_view": build_decision_execution_view(playbook.entry_plan.action_decision, trigger_confidence_raw=playbook.trigger_confidence_raw, symbol=playbook.selected_symbol),
                },
            )
        if playbook.position_management.execute_now:
            return {
                "kind": "management",
                "plan_name": "position_management_now",
                "decision": playbook.position_management.action_decision,
            }
        return None

    def _arm_follow_up_plan_for_current_state(
        self,
        playbook: GenericPlaybook,
        symbol_position: dict,
    ) -> None:
        if not snapshot_has_open_position(symbol_position):
            self._replace_risk_session(None)
        self._set_position_management_session_from_plan(playbook.position_management, symbol_position, "position_management")
        if getattr(self, "position_management_session", None) is not None:
            self._audit_event(
                "position_management_session_created",
                {
                    "plan_name": "position_management",
                    "position_management": playbook.position_management.to_dict(),
                    "position_snapshot": symbol_position,
                },
            )

    def _execute_immediate_playbook_action(
        self,
        playbook: GenericPlaybook,
        symbol_position: dict,
        execution_context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        immediate_action = self._resolve_immediate_playbook_action(playbook, symbol_position)
        if immediate_action is None:
            return None
        management_exec = self.execute_management_decision(
            playbook.position_management.action_decision,
            str(immediate_action.get("plan_name") or "position_management_now"),
            playbook.position_management,
            trigger_confidence_raw=playbook.trigger_confidence_raw,
            execution_context=execution_context,
        )
        position_after = management_exec["position_after"]
        position_before = management_exec.get("position_before") if isinstance(management_exec, dict) else None
        if not isinstance(position_before, dict):
            position_before = symbol_position
        effective_decision_payload = dict(management_exec.get("decision") or {})
        effective_action = str(effective_decision_payload.get("action") or playbook.position_management.action_decision.action or "").strip()
        should_apply_rebuilt_management = self._management_decision_reached_effective_state(
            playbook.position_management.action_decision,
            position_before,
            position_after,
        )
        action_decision = playbook.position_management.action_decision
        add_fill_entry_price = 0.0
        if str(getattr(action_decision, "action", "") or "") in {"add_to_long", "add_to_short"}:
            add_fill_entry_price = self._extract_filled_avg_price_from_execution_result(management_exec)
        if effective_action == "no_change":
            playbook.position_management.execute_now = False
            playbook.position_management.action_decision = ManagementDecision(
                action="no_change",
                close_fraction=min(max(float(effective_decision_payload.get("close_fraction", 0.0) or 0.0), 0.0), 1.0),
                new_notional_usd=max(0.0, float(effective_decision_payload.get("new_notional_usd", 0.0) or 0.0)),
                entry_price=max(0.0, float(effective_decision_payload.get("entry_price", 0.0) or 0.0)),
                stop_loss_price=max(0.0, float(effective_decision_payload.get("stop_loss_price", 0.0) or 0.0)),
                planned_max_loss_usd=max(0.0, float(effective_decision_payload.get("planned_max_loss_usd", 0.0) or 0.0)),
                leverage=max(0, int(effective_decision_payload.get("leverage", 0) or 0)),
                margin_basis_usd=max(0.0, float(effective_decision_payload.get("margin_basis_usd", 0.0) or 0.0)),
                continue_entry_plan_after_close=bool(effective_decision_payload.get("continue_entry_plan_after_close", False)),
            )
            playbook.post_fill_risk_template = build_empty_position_management_plan()
            self._audit_event(
                "position_management_immediate_no_change",
                {
                    "selected_symbol": playbook.selected_symbol,
                    "requested_decision": management_exec.get("requested_decision"),
                    "decision": effective_decision_payload,
                    "result": management_exec,
                    "tp_sl_refresh_applied": should_apply_rebuilt_management,
                },
            )
            if should_apply_rebuilt_management:
                self._set_risk_session_after_management_decision(
                    playbook.position_management.action_decision,
                    playbook.position_management,
                    playbook.post_fill_risk_template,
                    position_after,
                    "position_management",
                    add_fill_entry_price=add_fill_entry_price,
                )
        elif should_apply_rebuilt_management:
            if bool(management_exec.get("entry_order_pending", False)) and not snapshot_has_open_position(position_after):
                self._set_pending_entry_order_session(
                    plan_name="position_management",
                    management_decision=playbook.position_management.action_decision,
                    position_management=playbook.position_management,
                    post_fill_risk_template=playbook.post_fill_risk_template,
                    execution_result=management_exec,
                )
                self._replace_risk_session(None)
                self.position_management_session = None
            else:
                continue_after_close = bool(playbook.position_management.action_decision.continue_entry_plan_after_close) and not snapshot_has_open_position(position_after)
                staged_trim_reused = self._reuse_staged_risk_session_after_trim(
                    decision=playbook.position_management.action_decision,
                    execution_result=management_exec,
                    position_before=position_before,
                    position_after=position_after,
                )
                if not staged_trim_reused:
                    self._set_risk_session_after_management_decision(
                        playbook.position_management.action_decision,
                        playbook.position_management,
                        playbook.post_fill_risk_template,
                        position_after,
                        "position_management",
                        add_fill_entry_price=add_fill_entry_price,
                    )
                if continue_after_close:
                    self._refresh_position_management_session_from_current_playbook(position_after)
                else:
                    self.position_management_session = None
        else:
            self._audit_event(
                "position_management_immediate_rejected",
                {
                    "selected_symbol": playbook.selected_symbol,
                    "decision_view": build_decision_execution_view(playbook.position_management.action_decision),
                    "result": management_exec,
                    "tp_sl_refresh_applied": False,
                },
            )
            self._arm_follow_up_plan_for_current_state(playbook, position_after)
        self._schedule_next_active_query(position_after)
        return {"kind": "management", "result": management_exec, "position_after": position_after}

    def execute_decision(
        self,
        decision: StrategyDecision,
        plan_name: str,
        trigger_confidence_raw: Optional[float] = None,
    ) -> dict:
        intent, journaled = self._record_legacy_trade_intent(
            decision, plan_name=plan_name, position_before=None,  # type: ignore[arg-type]
            execution_mid_price=safe_float(getattr(decision, "entry_price", None), None),
        )
        refusal = self._legacy_intent_refusal(intent, journaled) if decision.action in {"long", "short"} else ""
        if refusal:
            result = {"mode": "dry_run", "symbol": self.symbol, "plan_name": plan_name, "decision": decision.to_dict(),
                      "actions": [], "local_blocked": True, "trade_intent": {"blocked": True, "reason": refusal},
                      "message": f"Order not sent: trade intent {refusal}."}
        else:
            with self._order_intent_context(intent):
                result = self.executor.execute(decision, plan_name=plan_name, trigger_confidence_raw=trigger_confidence_raw)
        result["trade_intent_id"] = intent.intent_id
        _, position_after, _ = self._fetch_selected_symbol_position_context(self.symbol)
        result["position_after"] = position_after
        if int(decision.requested_leverage or 0) > 0 and snapshot_has_open_position(position_after) and hasattr(self.executor, "reconcile_requested_leverage_after_execution"):
            leverage_reconcile = self.executor.reconcile_requested_leverage_after_execution(position_after, int(decision.requested_leverage or 0))
            if leverage_reconcile:
                result.update({k: v for k, v in leverage_reconcile.items() if k != "position_after"})
                position_after = leverage_reconcile.get("position_after", position_after)
                result["position_after"] = position_after
        result["accepted"] = not self.executor._result_has_exchange_error(result)
        if not result["accepted"] and not str(result.get("message", "") or "").strip():
            result["message"] = "Exchange rejected at least one order action."
        basis_update = None
        if result.get("accepted", False):
            if snapshot_has_open_position(position_after) and decision.action in {"long", "short"} and extract_raw_confidence_value(trigger_confidence_raw) is not None:
                basis_update = self._set_position_basis_state(
                    side=decision.action,
                    confidence_raw=trigger_confidence_raw,
                    validity=1.0,
                    reason=f"entry_{decision.action}_basis_reset",
                    position_snapshot=position_after,
                )
            elif not snapshot_has_open_position(position_after):
                basis_update = self._clear_position_basis_state(
                    reason=f"entry_{decision.action}_flat",
                    position_snapshot=position_after,
                )
            if basis_update is not None:
                result["position_basis_update"] = basis_update
        print(f"[execution] {_status_decision_brief(build_decision_execution_view(decision, trigger_confidence_raw=trigger_confidence_raw, symbol=self.symbol))} | {_status_execution_result_brief(result)}")
        self._print_json_block("execution", result)
        if decision.action in {"long", "short"} and snapshot_has_open_position(position_after):
            self._replace_risk_session(None)
            print(f"[risk_monitor_plan_missing] {plan_name} | side={decision.action} | no post-fill risk template")
            self._print_json_block("risk_monitor_plan_missing", {
                "plan_name": plan_name,
                "side": decision.action,
                "initial_entry_price": float(position_after.get("entry_price") or position_after.get("current_price") or 0.0),
                "message": "No post-fill risk template was available after entry execution; legacy risk session fallback disabled.",
            })
            self._audit_event(
                "risk_monitor_plan_missing",
                {
                    "plan_name": plan_name,
                    "side": decision.action,
                    "position_after": position_after,
                    "message": "No post-fill risk template was available after entry execution; legacy risk session fallback disabled.",
                },
            )
        else:
            pass
        self._audit_event(
            "entry_execution_result",
            {
                "plan_name": plan_name,
                "decision": decision.to_dict(),
                "decision_view": build_decision_execution_view(decision, trigger_confidence_raw=trigger_confidence_raw, symbol=self.symbol),
                "result": result,
            },
        )
        return result

    def _send_management_decision(
        self,
        decision: ManagementDecision,
        *,
        plan_name: str,
        playbook_reason: str,
        trigger_confidence_raw: Optional[float],
        position_before: dict,
        execution_mid_price: Optional[float],
    ) -> dict:
        """Hand one checked management decision to the executor (the Execution Gateway)."""
        if (
            playbook_reason == "passive_event_trigger"
            and str(getattr(decision, "action", "") or "") in {"long", "short"}
            and not snapshot_has_open_position(position_before)
            and hasattr(self.executor, "execute_position_target")
        ):
            # SAFE-01: the playbook's planned stop and entry go to the pre-trade
            # guard (a strict-mode entry without a stop is refused there).
            with bound_order_context(stop_price=decision.stop_loss_price, entry_price=decision.entry_price):
                result = self._call_with_optional_position_before(
                    self.executor.execute_position_target,
                    target_side=str(decision.action or ""),
                    target_notional_usd=float(decision.new_notional_usd or 0.0),
                    requested_leverage=int(decision.leverage or 0),
                    reason="management_market_open_from_flat_passive",
                    plan_name=plan_name,
                    position_before=position_before,
                    execution_mid_price=execution_mid_price,
                )
            result["decision"] = decision.to_dict()
            return result
        if hasattr(self.executor, "execute_management"):
            return self._call_with_optional_position_before(
                self.executor.execute_management,
                decision,
                plan_name=plan_name,
                trigger_confidence_raw=trigger_confidence_raw,
                position_before=position_before,
                execution_mid_price=execution_mid_price,
            )
        return {
            "mode": "dry_run",
            "symbol": self.symbol,
            "plan_name": plan_name,
            "decision": decision.to_dict(),
            "actions": [],
            "message": "Executor does not implement execute_management.",
        }

    def execute_management_decision(
        self,
        decision: ManagementDecision,
        plan_name: str,
        management_plan: Optional[PositionManagementPlan] = None,
        trigger_confidence_raw: Optional[float] = None,
        execution_context: Optional[Dict[str, Any]] = None,
        approved_exception: Optional[Dict[str, Any]] = None,
    ) -> dict:
        """Execute one management decision through the Execution Gateway.

        Blueprint 3.4: the decision is recorded as a legacy TradeIntent first
        (journal kind ``trade_intent``); its ``intent_id`` is bound in the
        gateway's order context for the order call, and a risk-increasing order whose intent expired is
        not sent. Blueprint 6.5 / AGT-04: an exceptional risk-increasing
        decision waits for a person (``exceptional_actions``);
        ``approved_exception`` marks the execution of an approved, consumed
        intent (the approval gate is not asked again, every other guard is).
        """
        context = dict(execution_context or {}) if isinstance(execution_context, dict) else {}
        position_before = context.get("position_before") if isinstance(context.get("position_before"), dict) else None
        execution_mid_price = safe_float(context.get("execution_mid_price"), None)
        if not isinstance(position_before, dict):
            position_before, execution_mid_price = self._fetch_execution_position_context()
        intent, intent_journaled = self._record_legacy_trade_intent(
            decision, plan_name=plan_name, position_before=position_before,
            execution_mid_price=execution_mid_price, approved_exception=approved_exception,
        )
        original_decision = decision
        management_playbook_reason = str(getattr(self, "current_playbook_reason", "") or "")
        current_pm_session = getattr(self, "position_management_session", None)
        if (
            management_plan is not None
            and current_pm_session is not None
            and getattr(current_pm_session, "position_management", None) is management_plan
        ):
            management_playbook_reason = str(
                getattr(current_pm_session, "playbook_reason", "") or management_playbook_reason
            )
        guardian_blocked = self._security_guardian_gate(
            decision,
            plan_name=plan_name,
            position_before=position_before,
            playbook_reason=management_playbook_reason,
        )
        vetoed_reverse: Optional[Dict[str, Any]] = None
        if (
            guardian_blocked is not None
            and not guardian_blocked.get("state_changed")
            and str(getattr(decision, "action", "") or "") in {"reverse_to_long", "reverse_to_short"}
            and snapshot_has_open_position(position_before)
        ):
            # A vetoed reverse still closes the current position (reduce-only);
            # only the new opposite entry is skipped.
            vetoed_reverse = dict(guardian_blocked.get("security_guardian") or {})
            decision = ManagementDecision(**{**decision.to_dict(), "action": "close", "close_fraction": 1.0, "new_notional_usd": 0.0})
            guardian_blocked = None
            print_line(f"[security_guardian] reverse vetoed for {plan_name}: closing the current position, skipping the new entry")
            # The order is now a close: record it as its own intent.
            intent, intent_journaled = self._record_legacy_trade_intent(
                decision, plan_name=plan_name, position_before=position_before,
                execution_mid_price=execution_mid_price, approved_exception=approved_exception,
            )
        guard_result = None
        if guardian_blocked is None and management_playbook_reason == "passive_event_trigger":
            guard_result = self._passive_entry_deviation_guard(
                decision,
                plan_name=plan_name,
                position_before=position_before,
                execution_mid_price=execution_mid_price,
            )
        if guardian_blocked is not None:
            result = guardian_blocked
        elif guard_result is not None:
            result = guard_result
        elif management_playbook_reason == "passive_event_trigger":
            guard_result = self._passive_basis_chase_guard(
                decision,
                plan_name=plan_name,
                position_before=position_before,
                execution_mid_price=execution_mid_price,
            )
            if guard_result is not None:
                result = guard_result
            else:
                result = None
        else:
            result = None
        risk_increasing = action_guardian.entry_direction(str(getattr(decision, "action", "") or "")) is not None
        if result is None and risk_increasing:
            refusal = self._legacy_intent_refusal(intent, intent_journaled)
            if refusal:
                print_line(f"[trade_intent] {plan_name} not executed: {refusal}")
                result = self._blocked_execution_result(
                    decision, plan_name, position_before, "trade_intent",
                    {"blocked": True, "reason": refusal, "intent_id": getattr(intent, "intent_id", None)},
                    f"Order not sent: trade intent {refusal}.",
                )
        if result is None and risk_increasing and approved_exception is None:
            result = self._exceptional_action_gate(
                decision, intent=intent, plan_name=plan_name, position_before=position_before,
                execution_mid_price=execution_mid_price, management_plan=management_plan,
                trigger_confidence_raw=trigger_confidence_raw, playbook_reason=management_playbook_reason,
            )
        if result is None:
            with self._order_intent_context(intent):
                result = self._send_management_decision(
                    decision, plan_name=plan_name, playbook_reason=management_playbook_reason,
                    trigger_confidence_raw=trigger_confidence_raw, position_before=position_before,
                    execution_mid_price=execution_mid_price,
                )
        if intent is not None:
            result["trade_intent_id"] = intent.intent_id
        requested_decision_dict = original_decision.to_dict()
        decision_dict = decision.to_dict()
        if decision_dict != requested_decision_dict:
            result["requested_decision"] = requested_decision_dict
        result["decision"] = decision_dict
        if vetoed_reverse is not None:
            result["security_guardian"] = vetoed_reverse
            result["reverse_entry_vetoed"] = True
        _, position_after, _ = self._fetch_selected_symbol_position_context(self.symbol)
        result["position_after"] = position_after
        if int(decision.leverage or 0) > 0 and snapshot_has_open_position(result["position_after"]) and hasattr(self.executor, "reconcile_requested_leverage_after_execution"):
            leverage_reconcile = self.executor.reconcile_requested_leverage_after_execution(result["position_after"], int(decision.leverage or 0))
            if leverage_reconcile:
                result.update({k: v for k, v in leverage_reconcile.items() if k != "position_after"})
                result["position_after"] = leverage_reconcile.get("position_after", result["position_after"])
        result["accepted"] = False if result.get("local_blocked") else not self.executor._result_has_exchange_error(result)
        if not result["accepted"] and not str(result.get("message", "") or "").strip():
            result["message"] = "Exchange rejected at least one order action."
        basis_update = self._update_position_basis_after_management_execution(
            decision=decision,
            trigger_confidence_raw=trigger_confidence_raw,
            position_before=position_before,
            position_after=result["position_after"],
            accepted=bool(result.get("accepted", False)),
        )
        if basis_update is not None:
            result["position_basis_update"] = basis_update
        print(f"[management_execution] {_status_decision_brief(build_decision_execution_view(decision, trigger_confidence_raw=trigger_confidence_raw, symbol=self.symbol))} | {_status_execution_result_brief(result)}")
        self._print_json_block("management_execution", result)
        self._audit_event(
            "management_execution_result",
            {
                "plan_name": plan_name,
                "requested_decision": requested_decision_dict if decision_dict != requested_decision_dict else None,
                "decision": decision_dict,
                "decision_view": build_decision_execution_view(decision, trigger_confidence_raw=trigger_confidence_raw, symbol=self.symbol),
                "result": result,
            },
        )
        return result
