"""Position basis state: the side, confidence and notional the agent believes it holds."""

import math
from typing import Any, Dict, List, Optional, Tuple

from market_agent.calibration import (
    extract_raw_confidence_value,
    get_opposite_event_config,
)
from market_agent.models import (
    ManagementDecision,
    StrategyDecision,
)
from market_agent.positions import snapshot_has_open_position
from market_agent.utils import safe_float


class PositionBasisMixin:
    """Position basis state: the side, confidence and notional the agent believes it holds."""

    def _position_side_and_notional(self, position_snapshot: dict) -> Tuple[str, float]:
        current_sz = float(position_snapshot.get("size", 0.0) or 0.0)
        current_side = "long" if current_sz > 0 else "short" if current_sz < 0 else "flat"
        current_notional = abs(float(position_snapshot.get("notional_usd", 0.0) or 0.0))
        return current_side, current_notional

    def _position_used_leverage(self, position_snapshot: dict) -> float:
        leverage = max(0.0, float(safe_float(position_snapshot.get("leverage"), 0.0) or 0.0))
        if leverage > 0:
            return leverage
        current_notional = abs(float(position_snapshot.get("notional_usd", 0.0) or 0.0))
        margin_used = max(0.0, float(position_snapshot.get("margin_used", 0.0) or 0.0))
        if current_notional > 0.0 and margin_used > 0.0:
            derived = current_notional / max(margin_used, 1e-12)
            if math.isfinite(derived) and derived > 0.0:
                return float(derived)
        return 0.0

    @staticmethod
    def _clamp_float(value: Any, lower: float, upper: float) -> float:
        numeric = safe_float(value, None)
        if numeric is None or not math.isfinite(float(numeric)):
            return lower
        return min(max(float(numeric), lower), upper)

    def _audit_position_basis_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        audit = getattr(self, "_audit_event", None)
        if callable(audit):
            audit(event_type, payload)

    def _set_position_basis_state(
        self,
        *,
        side: str,
        confidence_raw: Any,
        validity: Any,
        reason: str,
        position_snapshot: Optional[dict] = None,
    ) -> Dict[str, Any]:
        normalized_side = str(side or "").strip().lower()
        raw = extract_raw_confidence_value(confidence_raw)
        if normalized_side not in {"long", "short"} or raw is None:
            return self._clear_position_basis_state(reason=reason, position_snapshot=position_snapshot)
        raw = self._clamp_float(raw, 0.0, 1.0)
        validity_value = self._clamp_float(validity, 0.0, 1.0)
        self.position_basis_side = normalized_side
        self.position_basis_confidence_raw = raw
        self.position_basis_validity = validity_value
        for session_name in ("risk_session", "position_management_session"):
            session = getattr(self, session_name, None)
            if session is None or str(getattr(session, "side", "") or "").strip().lower() != normalized_side:
                continue
            setattr(session, "position_basis_confidence_raw", raw)
            setattr(session, "position_basis_validity", validity_value)
        payload = {
            "reason": str(reason or ""),
            "side": normalized_side,
            "position_basis_confidence_raw": raw,
            "position_basis_validity": validity_value,
            "basis_eff": raw * validity_value,
            "position_snapshot": position_snapshot if isinstance(position_snapshot, dict) else None,
        }
        self._audit_position_basis_event("position_basis_updated", payload)
        return payload

    def _clear_position_basis_state(
        self,
        *,
        reason: str,
        position_snapshot: Optional[dict] = None,
    ) -> Dict[str, Any]:
        previous = {
            "position_basis_side": str(getattr(self, "position_basis_side", "") or ""),
            "position_basis_confidence_raw": extract_raw_confidence_value(getattr(self, "position_basis_confidence_raw", None)),
            "position_basis_validity": safe_float(getattr(self, "position_basis_validity", None), None),
        }
        self.position_basis_side = ""
        self.position_basis_confidence_raw = None
        self.position_basis_validity = 0.0
        for session_name in ("risk_session", "position_management_session"):
            session = getattr(self, session_name, None)
            if session is None:
                continue
            try:
                setattr(session, "position_basis_confidence_raw", None)
                setattr(session, "position_basis_validity", 0.0)
            except Exception:
                pass
        payload = {
            "reason": str(reason or ""),
            "previous": previous,
            "position_snapshot": position_snapshot if isinstance(position_snapshot, dict) else None,
        }
        self._audit_position_basis_event("position_basis_cleared", payload)
        return payload

    def _sync_position_basis_from_session(self, session: Any, *, reason: str = "session_sync") -> Optional[Dict[str, Any]]:
        if session is None:
            return None
        side = str(getattr(session, "side", "") or "").strip().lower()
        raw = extract_raw_confidence_value(getattr(session, "position_basis_confidence_raw", None))
        if raw is None:
            raw = extract_raw_confidence_value(getattr(session, "trigger_confidence_raw", None))
        if side not in {"long", "short"} or raw is None:
            return None
        validity = safe_float(getattr(session, "position_basis_validity", None), None)
        if validity is None:
            validity = 1.0
        return self._set_position_basis_state(
            side=side,
            confidence_raw=raw,
            validity=validity,
            reason=reason,
        )

    def _current_position_basis_state(self, current_side: str) -> Dict[str, Any]:
        side = str(current_side or "").strip().lower()
        if side not in {"long", "short"}:
            return {
                "position_basis_confidence_raw": None,
                "position_basis_validity": 0.0,
                "basis_eff": None,
                "basis_source": "flat",
            }
        candidates: List[Tuple[str, Any]] = [
            ("agent", self),
            ("risk_session", getattr(self, "risk_session", None)),
            ("position_management_session", getattr(self, "position_management_session", None)),
        ]
        for source, holder in candidates:
            if holder is None:
                continue
            holder_side = str(getattr(holder, "position_basis_side", "") or getattr(holder, "side", "") or "").strip().lower()
            if holder_side and holder_side != side:
                continue
            raw = extract_raw_confidence_value(getattr(holder, "position_basis_confidence_raw", None))
            if raw is None and source == "position_management_session":
                raw = extract_raw_confidence_value(getattr(holder, "trigger_confidence_raw", None))
            if raw is None:
                continue
            validity = safe_float(getattr(holder, "position_basis_validity", None), None)
            if validity is None:
                validity = 1.0
            raw = self._clamp_float(raw, 0.0, 1.0)
            validity = self._clamp_float(validity, 0.0, 1.0)
            return {
                "position_basis_confidence_raw": raw,
                "position_basis_validity": validity,
                "basis_eff": raw * validity,
                "basis_source": source,
            }
        return {
            "position_basis_confidence_raw": None,
            "position_basis_validity": 0.0,
            "basis_eff": None,
            "basis_source": "missing",
        }

    def _decide_opposite_event_action(
        self,
        *,
        current_side: str,
        target_side: str,
        opposite_conf_raw: Optional[float],
    ) -> Dict[str, Any]:
        symbol = getattr(self, "symbol", "") or ""
        config = get_opposite_event_config(symbol)
        basis_state = self._current_position_basis_state(current_side)
        basis_eff = safe_float(basis_state.get("basis_eff"), None)
        if opposite_conf_raw is None:
            return {
                **config,
                **basis_state,
                "position_side": current_side,
                "signal_action": target_side,
                "opposite_conf_raw": None,
                "decision": "legacy_missing_confidence",
                "close_fraction": 0.0,
                "open_reverse": True,
                "reason": "missing_opposite_confidence_raw",
            }
        opposite_conf = self._clamp_float(opposite_conf_raw, 0.0, 1.0)
        trim_threshold = float(config["trim_threshold"])
        if opposite_conf < trim_threshold:
            return {
                **config,
                **basis_state,
                "position_side": current_side,
                "signal_action": target_side,
                "opposite_conf_raw": opposite_conf,
                "decision": "no_change",
                "close_fraction": 0.0,
                "open_reverse": False,
                "reason": "opposite_conf_below_trim_threshold",
            }
        if basis_eff is not None:
            reverse_threshold = max(
                float(basis_eff) + float(config["reverse_edge"]),
                float(config["min_reverse_confidence"]),
            )
            should_reverse = opposite_conf >= reverse_threshold
            reverse_reason = "opposite_conf_stronger_than_current_basis"
        else:
            reverse_threshold = float(config["unknown_basis_reverse_threshold"])
            should_reverse = opposite_conf >= reverse_threshold
            reverse_reason = "opposite_conf_exceeds_unknown_basis_reverse_threshold"
        if should_reverse:
            return {
                **config,
                **basis_state,
                "position_side": current_side,
                "signal_action": target_side,
                "opposite_conf_raw": opposite_conf,
                "reverse_threshold": reverse_threshold,
                "decision": "reverse",
                "close_fraction": 1.0,
                "open_reverse": True,
                "reason": reverse_reason,
            }
        basis_for_trim = float(basis_eff) if basis_eff is not None else 0.50
        strength = self._clamp_float(
            (opposite_conf - trim_threshold)
            / max(float(config["full_confidence"]) - trim_threshold, 0.01),
            0.0,
            1.0,
        )
        close_fraction = self._clamp_float(
            0.15 + (0.85 * strength) - (0.10 * basis_for_trim),
            0.0,
            0.95,
        )
        if close_fraction >= float(config["flatten_close_fraction"]):
            return {
                **config,
                **basis_state,
                "position_side": current_side,
                "signal_action": target_side,
                "opposite_conf_raw": opposite_conf,
                "reverse_threshold": reverse_threshold,
                "basis_for_trim": basis_for_trim,
                "strength": strength,
                "decision": "flatten",
                "close_fraction": 1.0,
                "open_reverse": False,
                "reason": "opposite_signal_strong_enough_to_flatten_but_not_reverse",
            }
        return {
            **config,
            **basis_state,
            "position_side": current_side,
            "signal_action": target_side,
            "opposite_conf_raw": opposite_conf,
            "reverse_threshold": reverse_threshold,
            "basis_for_trim": basis_for_trim,
            "strength": strength,
            "decision": "trim",
            "close_fraction": close_fraction,
            "open_reverse": False,
            "reason": "opposite_signal_valid_but_not_stronger_than_current_basis",
        }

    def _update_position_basis_after_management_execution(
        self,
        *,
        decision: ManagementDecision,
        trigger_confidence_raw: Any,
        position_before: dict,
        position_after: dict,
        accepted: bool,
    ) -> Optional[Dict[str, Any]]:
        if not accepted:
            return None
        before_side, before_notional = self._position_side_and_notional(position_before or {})
        after_side, after_notional = self._position_side_and_notional(position_after or {})
        action = str(getattr(decision, "action", "") or "").strip()
        raw = extract_raw_confidence_value(trigger_confidence_raw)
        if after_side == "flat" or not snapshot_has_open_position(position_after):
            return self._clear_position_basis_state(reason=f"management_{action or 'unknown'}_flat", position_snapshot=position_after)
        if action in {"long", "short", "reverse_to_long", "reverse_to_short"}:
            if raw is None:
                return None
            return self._set_position_basis_state(
                side=after_side,
                confidence_raw=raw,
                validity=1.0,
                reason=f"management_{action}_basis_reset",
                position_snapshot=position_after,
            )
        if action in {"add_to_long", "add_to_short"} and raw is not None:
            basis_state = self._current_position_basis_state(after_side)
            old_raw = extract_raw_confidence_value(basis_state.get("position_basis_confidence_raw"))
            old_validity = safe_float(basis_state.get("position_basis_validity"), None)
            added_notional = max(0.0, float(after_notional or 0.0) - max(0.0, float(before_notional or 0.0)))
            if old_raw is not None and before_notional > 0.0 and added_notional > 0.0:
                new_raw = ((float(old_raw) * float(before_notional)) + (float(raw) * added_notional)) / max(float(before_notional) + added_notional, 1e-12)
                new_validity = 1.0 if old_validity is None else old_validity
            else:
                new_raw = raw
                new_validity = 1.0
            return self._set_position_basis_state(
                side=after_side,
                confidence_raw=new_raw,
                validity=new_validity,
                reason=f"management_{action}_basis_weighted",
                position_snapshot=position_after,
            )
        opposite_decision = getattr(decision, "opposite_event_decision", None)
        if action == "trim" and isinstance(opposite_decision, dict):
            basis_state = self._current_position_basis_state(before_side)
            old_raw = extract_raw_confidence_value(basis_state.get("position_basis_confidence_raw"))
            if old_raw is None:
                return None
            old_validity = self._clamp_float(basis_state.get("position_basis_validity"), 0.0, 1.0)
            close_fraction = self._clamp_float(getattr(decision, "close_fraction", 0.0), 0.0, 1.0)
            decay = self._clamp_float(
                opposite_decision.get("basis_validity_decay", get_opposite_event_config(getattr(self, "symbol", ""))["basis_validity_decay"]),
                0.0,
                1.0,
            )
            new_validity = self._clamp_float(old_validity * (1.0 - decay * close_fraction), 0.0, 1.0)
            return self._set_position_basis_state(
                side=after_side,
                confidence_raw=old_raw,
                validity=new_validity,
                reason="opposite_event_trim_basis_decay",
                position_snapshot=position_after,
            )
        return None

    def _adjust_same_side_target_notional_for_comparison(
        self,
        *,
        target_side: str,
        target_notional: float,
        decision: StrategyDecision,
        position_snapshot: dict,
    ) -> float:
        adjusted_target = max(0.0, float(target_notional or 0.0))
        if target_side not in {"long", "short"} or adjusted_target <= 0.0:
            return adjusted_target
        current_entry_price = safe_float(position_snapshot.get("entry_price"), None)
        new_entry_price = safe_float(getattr(decision, "entry_price", 0.0), None)
        if current_entry_price is None or current_entry_price <= 0.0 or new_entry_price is None or new_entry_price <= 0.0:
            return adjusted_target
        raw_change_fraction = (new_entry_price - current_entry_price) / current_entry_price
        comparison_change_fraction = raw_change_fraction if target_side == "long" else -raw_change_fraction
        if comparison_change_fraction >= 0.0:
            return adjusted_target
        used_leverage = self._position_used_leverage(position_snapshot)
        if used_leverage <= 0.0:
            return adjusted_target
        numerator = 1.0 + comparison_change_fraction
        denominator = 1.0 + (used_leverage * comparison_change_fraction)
        if numerator <= 0.0 or denominator <= 0.0:
            return adjusted_target
        adjusted = adjusted_target * numerator / denominator
        if not math.isfinite(adjusted) or adjusted < 0.0:
            return adjusted_target
        return float(adjusted)
