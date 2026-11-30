"""Risk Engine state checks: fill-to-order matching and management target checks (pure)."""

from typing import Any, Dict, List, Optional, Tuple

from market_agent.models import (
    ManagementDecision,
    PendingEntryOrderSession,
    RiskSession,
)
from market_agent.symbols import canonicalize_execution_symbol


class RiskTransitionsMixin:
    """Risk Engine state checks: fill-to-order matching and management target checks (pure)."""

    def _pending_entry_order_matches_open_orders(
        self,
        session: PendingEntryOrderSession,
        open_orders: List[Dict[str, Any]],
    ) -> bool:
        target_oid = session.oid
        target_cloid = str(session.cloid or "").strip()
        for item in list(open_orders or []):
            if not isinstance(item, dict):
                continue
            if target_oid is not None:
                try:
                    if int(item.get("oid")) == int(target_oid):
                        return True
                except Exception:
                    pass
            item_cloid = str(item.get("cloid", "") or "").strip()
            if target_cloid and item_cloid and item_cloid == target_cloid:
                return True
        return False

    def _find_resting_exit_order_ref_for_fill(self, session: RiskSession, fill: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        fill_coin = canonicalize_execution_symbol(fill.get("coin", ""))
        active_symbol = canonicalize_execution_symbol(getattr(self, "symbol", ""))
        if fill_coin and active_symbol and fill_coin != active_symbol:
            return None
        fill_oid: Optional[int] = None
        try:
            if fill.get("oid") is not None:
                fill_oid = int(fill.get("oid"))
        except Exception:
            fill_oid = None
        fill_cloid = str(fill.get("cloid", "") or "").strip().lower()
        for ref in list(getattr(session, "resting_exit_orders", []) or []):
            oid_value = ref.get("oid")
            if fill_oid is not None and oid_value is not None:
                try:
                    if int(oid_value) == fill_oid:
                        return ref
                except Exception:
                    pass
            cloid_value = str(ref.get("cloid", "") or "").strip().lower()
            if fill_cloid and cloid_value and cloid_value == fill_cloid:
                return ref
        return None

    @classmethod
    def _order_status_indicates_exchange_hit(cls, payload: Any) -> bool:
        text = cls._order_status_text(payload)
        return bool(text and ("filled" in text or "triggered" in text))

    def _match_risk_session_reduction(
        self,
        session: RiskSession,
        new_size: float,
    ) -> Optional[Tuple[str, List[str]]]:
        delta_abs = abs(float(session.expected_size or 0.0)) - abs(float(new_size or 0.0))
        if delta_abs <= 0.0:
            return None
        qty_tol = self._risk_session_order_qty_tolerance()
        best_match: Optional[Tuple[str, List[str], float]] = None
        for leg_type in ("take_profit", "stop_loss"):
            matching_refs = [ref for ref in list(getattr(session, "resting_exit_orders", []) or []) if str(ref.get("leg_type", "") or "") == leg_type]
            cumulative = 0.0
            keys: List[str] = []
            for ref in matching_refs:
                cumulative += self._align_risk_close_size_for_session(session, abs(float(ref.get("close_size", 0.0) or 0.0)))
                keys.append(str(ref.get("key", "") or ""))
                error = abs(cumulative - delta_abs)
                if error <= qty_tol and (best_match is None or error < best_match[2]):
                    best_match = (leg_type, list(keys), error)
        if best_match is None:
            return None
        return best_match[0], best_match[1]

    def _management_decision_reached_effective_state(
        self,
        decision: ManagementDecision,
        position_before: dict,
        position_after: dict,
    ) -> bool:
        action = str(getattr(decision, "action", "") or "").strip()
        if not action:
            return False
        if action == "no_change":
            return self._requested_leverage_is_satisfied(position_after, int(getattr(decision, "leverage", 0) or 0))
        before_side, before_size = self._snapshot_side_and_size(position_before)
        after_side, after_size = self._snapshot_side_and_size(position_after)
        size_tol = self._risk_session_order_qty_tolerance()
        before_abs = abs(before_size)
        after_abs = abs(after_size)
        if action == "close":
            return after_side == "flat" or after_abs <= size_tol
        if action == "trim":
            return after_side == before_side and after_side in {"long", "short"} and after_abs < before_abs - size_tol
        if action in {"long", "short"}:
            return before_abs <= size_tol and after_side == action and after_abs > size_tol
        if action in {"add_to_long", "add_to_short"}:
            target_side = "long" if action == "add_to_long" else "short"
            return before_side == target_side and after_side == target_side and after_abs > before_abs + size_tol
        if action in {"reverse_to_long", "reverse_to_short"}:
            target_side = "long" if action == "reverse_to_long" else "short"
            return after_side == target_side and after_abs > size_tol
        return False
