"""Entry guards: passive-entry deviation and basis-chase checks, and the security action guardian gate."""

import contextlib
import time
from datetime import datetime, timezone
from typing import Any, ContextManager, Dict, List, Optional, Tuple

from market_agent.logging_utils import print_line
from market_agent.models import (
    ManagementDecision,
)
from market_agent.ops import trader_metrics
from market_agent.positions import snapshot_has_open_position
from market_agent.security import action_guardian
from market_agent.security import policy as security_policy
from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import format_display_price, safe_float


class EntryGuardsMixin:
    """Entry guards: passive-entry deviation and basis-chase checks, and the security action guardian gate."""

    @staticmethod
    def _management_exposure_target_side(action: str) -> str:
        action = str(action or "").strip()
        if action in {"long", "add_to_long", "reverse_to_long"}:
            return "long"
        if action in {"short", "add_to_short", "reverse_to_short"}:
            return "short"
        return ""

    def _passive_entry_deviation_guard(
        self,
        decision: ManagementDecision,
        *,
        plan_name: str,
        position_before: dict,
        execution_mid_price: Optional[float],
    ) -> Optional[dict]:
        action = str(getattr(decision, "action", "") or "").strip()
        target_side = self._management_exposure_target_side(action)
        if not target_side:
            return None
        entry_price = safe_float(getattr(decision, "entry_price", None), None)
        stop_loss_price = safe_float(getattr(decision, "stop_loss_price", None), None)
        mid_price = safe_float(execution_mid_price, None)
        if entry_price is None or stop_loss_price is None or mid_price is None:
            return None
        if entry_price <= 0 or stop_loss_price <= 0 or mid_price <= 0:
            return None
        risk_distance = abs(entry_price - stop_loss_price)
        if risk_distance <= 0:
            return None
        tolerance_r = 0.25
        tolerance_usd = risk_distance * tolerance_r
        if target_side == "long":
            adverse_deviation = mid_price - entry_price
            allowed_price = entry_price + tolerance_usd
            blocked = mid_price > allowed_price
            comparator = "execution_mid_price > entry_price + 0.25R"
        else:
            adverse_deviation = entry_price - mid_price
            allowed_price = entry_price - tolerance_usd
            blocked = mid_price < allowed_price
            comparator = "execution_mid_price < entry_price - 0.25R"
        if not blocked:
            return None
        guard = {
            "enabled": True,
            "blocked": True,
            "reason": "entry_deviation_exceeds_0_25R",
            "action": action,
            "target_side": target_side,
            "entry_price": entry_price,
            "stop_loss_price": stop_loss_price,
            "execution_mid_price": mid_price,
            "risk_distance": risk_distance,
            "tolerance_r": tolerance_r,
            "tolerance_usd": tolerance_usd,
            "allowed_price": allowed_price,
            "adverse_deviation_usd": adverse_deviation,
            "adverse_deviation_r": adverse_deviation / risk_distance,
            "comparator": comparator,
        }
        return {
            "mode": "live" if bool(getattr(self.executor, "enabled", False)) else "dry_run",
            "symbol": self.symbol,
            "plan_name": plan_name,
            "position_before": position_before,
            "decision": decision.to_dict(),
            "actions": [],
            "local_blocked": True,
            "entry_deviation_guard": guard,
            "message": (
                "Entry deviation guard blocked passive market execution: "
                f"{format_display_price(mid_price)} is more than 0.25R away from "
                f"strategy entry {format_display_price(entry_price)} for {target_side}."
            ),
        }

    def _passive_basis_chase_guard(
        self,
        decision: ManagementDecision,
        *,
        plan_name: str,
        position_before: dict,
        execution_mid_price: Optional[float],
    ) -> Optional[dict]:
        if not bool(getattr(self, "risk_basis_chase_guard_enabled", False)):
            return None
        action = str(getattr(decision, "action", "") or "").strip()
        target_side = self._management_exposure_target_side(action)
        if not target_side:
            return None
        basis_context = self._market_basis_context_for_side(
            symbol=str(getattr(self, "symbol", "") or ""),
            side=target_side,
            snapshot_mid_price=execution_mid_price,
        )
        if not bool(basis_context.get("available")):
            return None
        has_open_position = snapshot_has_open_position(position_before)
        first_entry_actions = {"long", "short"}
        if action in first_entry_actions and not has_open_position:
            threshold = max(0.0, float(getattr(self, "risk_basis_chase_first_entry_threshold_usd", 1.5) or 1.5))
            threshold_kind = "first_entry"
        else:
            threshold = max(0.0, float(getattr(self, "risk_basis_chase_add_reverse_threshold_usd", 1.0) or 1.0))
            threshold_kind = "add_or_reverse"
        favorable_basis = float(basis_context.get("favorable_basis", 0.0) or 0.0)
        if threshold <= 0.0 or favorable_basis < threshold:
            return None
        guard = {
            "enabled": True,
            "blocked": True,
            "reason": "oracle_mid_favorable_basis_exceeds_chase_threshold",
            "action": action,
            "target_side": target_side,
            "threshold_kind": threshold_kind,
            "threshold_usd": threshold,
            "favorable_basis_usd": favorable_basis,
            "basis_context": basis_context,
        }
        self._audit_event("basis_chase_guard_blocked", guard)
        oracle_px = safe_float(basis_context.get("oraclePx"), None)
        mid_px = safe_float(basis_context.get("midPx"), None)
        return {
            "mode": "live" if bool(getattr(self.executor, "enabled", False)) else "dry_run",
            "symbol": self.symbol,
            "plan_name": plan_name,
            "position_before": position_before,
            "decision": decision.to_dict(),
            "actions": [],
            "local_blocked": True,
            "basis_chase_guard": guard,
            "message": (
                "Basis chase guard blocked passive market execution: "
                f"favorable oracle-mid basis {format_display_price(favorable_basis)} >= "
                f"threshold {format_display_price(threshold)} for {target_side} "
                f"(oracle {format_display_price(oracle_px)}, mid {format_display_price(mid_px)})."
            ),
        }

    def _remember_security_guardian_context(
        self,
        reason: str,
        trigger_event: Optional[Dict[str, Any]],
        recent_events: Optional[List[Dict[str, Any]]],
    ) -> None:
        """Keep the evidence behind the current playbook for the Action Guardian."""
        self._security_guardian_context = {
            "reason": str(reason or ""),
            "trigger_event": dict(trigger_event) if isinstance(trigger_event, dict) else None,
            "recent_events": [dict(item) for item in list(recent_events or [])[-20:] if isinstance(item, dict)],
        }

    def _security_guardian_gate(
        self,
        decision: ManagementDecision,
        *,
        plan_name: str,
        position_before: dict,
        playbook_reason: str,
    ) -> Optional[dict]:
        """SEC-04 on the live path: review a risk-increasing management decision.

        Mode: the policy's ``guardian.mode`` (``SECURITY_GUARDIAN_MODE`` only in
        relaxed mode). ``off`` skips review; ``shadow`` (default)
        computes, audits and counts the verdict but never blocks; ``enforce``
        blocks a vetoed entry. Exits, stops, trims and closes are never reviewed,
        so they can never be blocked. Returns a blocked execution result, or None.
        """
        entry = action_guardian.entry_direction(str(getattr(decision, "action", "") or ""))
        if entry is None:
            return None
        policy_error: Optional[Exception] = None
        try:
            # The policy's guardian.mode; SECURITY_GUARDIAN_MODE only in relaxed (dev/test) mode.
            mode = security_policy.guardian_mode()
        except Exception as exc:  # strict mode without a usable policy: entries fail closed
            mode, policy_error = "enforce", exc
        if mode == "off":
            return None
        direction, kind = entry
        if policy_error is not None:
            verdict = action_guardian.fail_closed(
                f"live-intent:{plan_name}", "action", f"guardian policy unavailable: {type(policy_error).__name__}"
            )
        else:
            before = self._risk_state_fingerprint()
            try:
                verdict = self._security_guardian_review(decision, direction, kind, position_before, playbook_reason)
            except Exception as exc:  # a crashed guardian fails closed (blocks only in enforce)
                verdict = action_guardian.fail_closed(
                    f"live-intent:{plan_name}", "action", f"guardian unavailable: {type(exc).__name__}"
                )
            # SAFE-04: the review ran with the risk-state lock released, so the
            # risk thread may have stepped meanwhile. Re-validate before acting.
            changed = self._risk_state_changed_since(before, position_before)
            if changed:
                return self._risk_state_changed_result(decision, plan_name, position_before, changed)
        blocked = mode == "enforce" and not verdict.proceeds
        trader_metrics.record_security_verdict("action", verdict.action)
        self._audit_event(
            "security_guardian_verdict",
            {
                "mode": mode,
                "plan_name": plan_name,
                "playbook_reason": playbook_reason,
                "action": str(getattr(decision, "action", "") or ""),
                "direction": direction,
                "kind": kind,
                "blocked": blocked,
                "verdict": verdict.as_dict(),
            },
        )
        if not blocked:
            if not verdict.proceeds:
                print_line(f"[security_guardian] shadow veto (not enforced) {plan_name} {direction}: {verdict.reason}")
            return None
        print_line(f"[security_guardian] entry vetoed {plan_name} {direction}: {verdict.reason}")
        return {
            "mode": "live" if bool(getattr(self.executor, "enabled", False)) else "dry_run",
            "symbol": self.symbol,
            "plan_name": plan_name,
            "position_before": position_before,
            "decision": decision.to_dict(),
            "actions": [],
            "local_blocked": True,
            "security_guardian": {"blocked": True, "verdict": verdict.as_dict()},
            "message": f"Action Guardian vetoed the entry: {verdict.reason}",
        }

    def _security_guardian_review(
        self,
        decision: ManagementDecision,
        direction: str,
        kind: str,
        position_before: dict,
        playbook_reason: str,
    ) -> Any:
        context = dict(getattr(self, "_security_guardian_context", None) or {})
        trigger = context.get("trigger_event")
        evidence = []
        if isinstance(trigger, dict):
            item = action_guardian.evidence_from_event(trigger, primary=True)
            if item is not None:
                evidence.append(item)
        evidence.extend(action_guardian.evidence_from_events(context.get("recent_events") or []))
        now_epoch = time.time()
        now = datetime.fromtimestamp(now_epoch, tz=timezone.utc)
        history = list(getattr(self, "_security_guardian_intent_history", []) or [])
        history = [item for item in history if (now - item.at).total_seconds() <= 3600]
        side = ""
        if snapshot_has_open_position(position_before):
            side = str((position_before or {}).get("side", "") or "").strip().lower()
        symbol = canonicalize_execution_symbol(str(getattr(self, "symbol", "") or ""))
        intent = action_guardian.TradeIntentReview(
            subject_id=f"live-intent:{symbol}:{direction}:{int(now_epoch)}",
            symbol=symbol,
            direction=direction,
            evidence=tuple(evidence),
            entry_price=safe_float(getattr(decision, "entry_price", None), None),
            stop_price=safe_float(getattr(decision, "stop_loss_price", None), None),
            # A reverse is itself the reversal under review; adds keep the side.
            open_position_side="" if kind == "add" else side,
            recent_intents=tuple(history),
            now=now,
            # Only event-triggered playbooks cite events; scheduled reviews still
            # get the instruction and behaviour checks on whatever is attached.
            require_event_evidence=playbook_reason == "passive_event_trigger",
            action_kind=kind,
        )
        guardian = getattr(self, "_security_guardian", None)
        if guardian is None:
            guardian = action_guardian.ActionGuardian(
                policy=action_guardian.GuardianPolicy.from_env(),
                reviewer=action_guardian.reviewer_from_env(),
            )
            self._security_guardian = guardian
        # The guardian may call a model (up to its timeout): let the risk thread run meanwhile.
        with self._guardian_review_unlocked():
            verdict = guardian.review(intent)
        history.append(action_guardian.PriorIntent(at=now, symbol=symbol, direction=direction))
        self._security_guardian_intent_history = history[-50:]
        return verdict

    # ------------------------------------------------------------------ SAFE-04 re-validation

    def _guardian_review_unlocked(self) -> ContextManager[None]:
        unlocked = getattr(self, "_model_call_unlocked", None)
        return unlocked() if callable(unlocked) else contextlib.nullcontext()

    def _risk_state_fingerprint(self) -> Tuple[Any, ...]:
        """What the risk thread can change while the lock is released: sessions and step counters."""
        return (
            id(getattr(self, "risk_session", None)),
            id(getattr(self, "position_management_session", None)),
            id(getattr(self, "pending_entry_order_session", None)),
            int(getattr(self, "_risk_loop_step_count", 0) or 0),
            int(getattr(self, "_risk_loop_pending_step_count", 0) or 0),
            len(list(getattr(self, "_risk_loop_deferred_statuses", None) or [])),
        )

    def _risk_state_changed_since(self, before: Tuple[Any, ...], position_before: Any) -> str:
        """Why the decision's state is stale after an unlocked review, or "" when it still holds."""
        after = self._risk_state_fingerprint()
        if after == before:
            return ""
        if after[:3] != before[:3]:
            return "a risk, position-management or pending-entry session changed during the guardian review"
        if after[5] > before[5]:
            return "the risk thread reported a risk-session status during the guardian review"
        # The risk thread only stepped: the decision holds while the position is unchanged.
        fetch = getattr(self, "_fetch_execution_position_context", None)
        if not callable(fetch):
            return ""
        try:
            position_now, _ = fetch()
        except Exception as exc:  # unknown state: do not add exposure on a stale view
            return f"the position could not be re-read after the guardian review ({type(exc).__name__})"
        if _position_key(position_now) != _position_key(position_before):
            return "the position changed during the guardian review"
        return ""

    def _risk_state_changed_result(self, decision: ManagementDecision, plan_name: str, position_before: dict,
                                   why: str) -> dict:
        print_line(f"[security_guardian] entry skipped {plan_name}: {why}")
        self._audit_event(
            "security_guardian_state_changed",
            {"plan_name": plan_name, "action": str(getattr(decision, "action", "") or ""), "reason": why},
        )
        return {
            "mode": "live" if bool(getattr(self.executor, "enabled", False)) else "dry_run",
            "symbol": self.symbol,
            "plan_name": plan_name,
            "position_before": position_before,
            "decision": decision.to_dict(),
            "actions": [],
            "local_blocked": True,
            "state_changed": True,
            "security_guardian": {"blocked": False, "state_changed": True, "reason": why},
            "message": f"Entry skipped: {why}; the next decision sees the current state.",
        }


def _position_key(snapshot: Any) -> Tuple[str, float]:
    if not snapshot_has_open_position(snapshot if isinstance(snapshot, dict) else {}):
        return ("flat", 0.0)
    side = str((snapshot or {}).get("side", "") or "").strip().lower()
    size = abs(safe_float((snapshot or {}).get("size"), 0.0) or 0.0)
    return (side, round(size, 12))
