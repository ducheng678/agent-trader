"""Risk Engine sizing: exit-size precision, completed-size accounting and fill parsing (pure)."""

from decimal import ROUND_DOWN, Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

from market_agent.models import (
    RiskSession,
)
from market_agent.positions import snapshot_has_open_position
from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import safe_float


class RiskSizingMixin:
    """Risk Engine sizing: exit-size precision, completed-size accounting and fill parsing (pure)."""

    def _risk_session_order_qty_tolerance(self, symbol: str = "") -> float:
        base_tol = max(1e-9, float(getattr(self, "position_size_change_tol", 0.0) or 0.0))
        target_symbol = canonicalize_execution_symbol(symbol or getattr(self, "symbol", "") or "")
        if not target_symbol:
            return base_tol
        reader = getattr(self, "reader", None)
        if reader is None or not hasattr(reader, "get_sz_decimals"):
            return base_tol
        try:
            sz_decimals = int(reader.get_sz_decimals(target_symbol) or 0)
        except Exception:
            return base_tol
        quantum = 10 ** (-sz_decimals) if sz_decimals > 0 else 1.0
        return max(base_tol, quantum / 2.0)

    @staticmethod
    def _staged_tp_leg_fraction(rs: RiskSession, leg_name: str) -> float:
        target_name = str(leg_name or "")
        for leg in list(getattr(rs, "take_profit_legs", []) or []):
            if str(getattr(leg, "name", "") or "") == target_name:
                return min(max(0.0, float(getattr(leg, "close_fraction", 0.0) or 0.0)), 1.0)
        if target_name == "stage_tp1":
            return 0.30
        if target_name == "stage_tp2":
            return 0.40
        return 0.0

    def _align_risk_exit_size_to_precision(self, size: float, symbol: str = "") -> float:
        raw_size = max(0.0, float(size or 0.0))
        if raw_size <= 0.0:
            return 0.0
        target_symbol = canonicalize_execution_symbol(symbol or getattr(self, "symbol", "") or "")
        reader = getattr(self, "reader", None)
        if reader is None or not hasattr(reader, "get_sz_decimals"):
            return raw_size
        try:
            decimals = max(0, int(reader.get_sz_decimals(target_symbol) or 0))
            quantum = Decimal(1).scaleb(-decimals)
            raw_decimal = Decimal(str(raw_size))
        except (InvalidOperation, ValueError, TypeError):
            return raw_size
        if not raw_decimal.is_finite() or raw_decimal <= 0 or quantum <= 0:
            return 0.0
        epsilon = quantum * Decimal("1e-9")
        return float((raw_decimal + epsilon).quantize(quantum, rounding=ROUND_DOWN))

    @staticmethod
    def _decimal_size_delta_abs(before_abs: float, after_abs: float) -> float:
        try:
            before_decimal = Decimal(str(max(0.0, float(before_abs or 0.0))))
            after_decimal = Decimal(str(max(0.0, float(after_abs or 0.0))))
            delta = before_decimal - after_decimal
        except (InvalidOperation, ValueError, TypeError):
            return max(0.0, float(before_abs or 0.0) - float(after_abs or 0.0))
        if not delta.is_finite() or delta <= 0:
            return 0.0
        return float(delta)

    @staticmethod
    def _clamp_accounting_size_abs(size: float, *, max_size: Optional[float] = None) -> float:
        try:
            size_decimal = Decimal(str(max(0.0, float(size or 0.0))))
            if max_size is not None:
                max_decimal = Decimal(str(max(0.0, float(max_size or 0.0))))
                size_decimal = min(size_decimal, max_decimal)
        except (InvalidOperation, ValueError, TypeError):
            raw_size = max(0.0, float(size or 0.0))
            if max_size is not None:
                raw_size = min(raw_size, max(0.0, float(max_size or 0.0)))
            return raw_size
        if not size_decimal.is_finite() or size_decimal <= 0:
            return 0.0
        return float(size_decimal)

    def _staged_tp_target_size_abs(self, rs: RiskSession, leg_name: str) -> float:
        basis = abs(float(getattr(rs, "staged_exit_size_basis_abs", 0.0) or getattr(rs, "initial_size_abs", 0.0) or 0.0))
        fraction = self._staged_tp_leg_fraction(rs, leg_name)
        return self._align_risk_exit_size_to_precision(max(0.0, basis * fraction), str(getattr(rs, "symbol", "") or ""))

    def _align_risk_close_size_for_session(self, rs: RiskSession, size: float, *, max_size: Optional[float] = None) -> float:
        raw_size = max(0.0, float(size or 0.0))
        if max_size is not None:
            raw_size = min(max(0.0, float(max_size or 0.0)), raw_size)
        return self._align_risk_exit_size_to_precision(raw_size, str(getattr(rs, "symbol", "") or ""))

    def _aligned_risk_completed_size_for_session(self, rs: RiskSession, leg_name: str) -> float:
        attr_name = "tp1_completed_size_abs" if str(leg_name or "") == "stage_tp1" else "tp2_completed_size_abs"
        raw_completed = max(0.0, float(getattr(rs, attr_name, 0.0) or 0.0))
        target_size = self._staged_tp_target_size_abs(rs, leg_name)
        max_size = target_size if target_size > 0.0 else None
        return self._align_risk_close_size_for_session(rs, raw_completed, max_size=max_size)

    def _normalized_risk_session_order_ref(self, rs: RiskSession, ref: Dict[str, Any]) -> Dict[str, Any]:
        item = dict(ref) if isinstance(ref, dict) else {}
        if "close_size" in item:
            item["close_size"] = self._align_risk_close_size_for_session(
                rs,
                abs(float(safe_float(item.get("close_size"), 0.0) or 0.0)),
            )
        if "filled_size" in item:
            max_size = float(item.get("close_size", 0.0) or 0.0) if "close_size" in item else None
            item["filled_size"] = self._align_risk_close_size_for_session(
                rs,
                abs(float(safe_float(item.get("filled_size"), 0.0) or 0.0)),
                max_size=max_size,
            )
        return item

    def _normalized_risk_session_order_refs(self, rs: RiskSession, refs: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
        source_refs = list(getattr(rs, "resting_exit_orders", []) or []) if refs is None else list(refs or [])
        return [
            self._normalized_risk_session_order_ref(rs, item)
            for item in source_refs
            if isinstance(item, dict)
        ]

    def _normalize_risk_session_size_state(self, rs: RiskSession) -> None:
        rs.resting_exit_orders = self._normalized_risk_session_order_refs(rs)
        if bool(getattr(rs, "staged_exit_enabled", False)):
            rs.tp1_completed_size_abs = self._aligned_risk_completed_size_for_session(rs, "stage_tp1")
            rs.tp2_completed_size_abs = self._aligned_risk_completed_size_for_session(rs, "stage_tp2")

    def _staged_tp_completed_size_abs(self, rs: RiskSession, leg_name: str) -> float:
        if str(leg_name or "") == "stage_tp1":
            completed = max(0.0, float(getattr(rs, "tp1_completed_size_abs", 0.0) or 0.0))
            return max(completed, self._staged_tp_target_size_abs(rs, "stage_tp1") if bool(getattr(rs, "tp1_hit", False)) else 0.0)
        if str(leg_name or "") == "stage_tp2":
            completed = max(0.0, float(getattr(rs, "tp2_completed_size_abs", 0.0) or 0.0))
            return max(completed, self._staged_tp_target_size_abs(rs, "stage_tp2") if bool(getattr(rs, "tp2_hit", False)) else 0.0)
        return 0.0

    def _risk_session_tp1_completed(self, rs: RiskSession) -> bool:
        if bool(getattr(rs, "tp1_hit", False)):
            return True
        if "take_profit::stage_tp1" in set(getattr(rs, "executed_leg_names", set()) or set()):
            return True
        target_size = self._staged_tp_target_size_abs(rs, "stage_tp1")
        qty_tol = self._risk_session_order_qty_tolerance()
        if target_size <= qty_tol:
            return True
        completed_size = max(0.0, float(getattr(rs, "tp1_completed_size_abs", 0.0) or 0.0))
        return completed_size >= max(0.0, target_size - qty_tol)

    def _risk_session_tp2_completed(self, rs: RiskSession) -> bool:
        if bool(getattr(rs, "tp2_hit", False)):
            return True
        if "take_profit::stage_tp2" in set(getattr(rs, "executed_leg_names", set()) or set()):
            return True
        target_size = self._staged_tp_target_size_abs(rs, "stage_tp2")
        qty_tol = self._risk_session_order_qty_tolerance()
        if target_size <= qty_tol:
            return True
        completed_size = max(0.0, float(getattr(rs, "tp2_completed_size_abs", 0.0) or 0.0))
        return completed_size >= max(0.0, target_size - qty_tol)

    @staticmethod
    def _extract_filled_avg_price_from_execution_result(result: Any) -> float:
        stack = [result]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                filled = item.get("filled")
                if isinstance(filled, dict):
                    for key in ("avgPx", "avg_px", "average_price", "price", "px"):
                        value = safe_float(filled.get(key), 0.0)
                        if value and value > 0.0:
                            return value
                for key in ("avgPx", "avg_px", "average_price", "price", "px"):
                    value = safe_float(item.get(key), 0.0)
                    if value and value > 0.0:
                        return value
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
        return 0.0

    @staticmethod
    def _extract_filled_size_from_execution_result(result: Any) -> float:
        stack = [result]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                filled = item.get("filled")
                if isinstance(filled, dict):
                    for key in ("totalSz", "total_sz", "total_size", "size", "sz", "qty"):
                        value = safe_float(filled.get(key), 0.0)
                        if value and value > 0.0:
                            return abs(float(value))
                if (
                    any(key in item for key in ("totalSz", "total_sz", "total_size"))
                    and any(key in item for key in ("avgPx", "avg_px", "average_price", "price", "px", "oid"))
                ):
                    for key in ("totalSz", "total_sz", "total_size"):
                        value = safe_float(item.get(key), 0.0)
                        if value and value > 0.0:
                            return abs(float(value))
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
        return 0.0

    def _retarget_staged_exit_size_basis_after_risk_reduce(self, rs: RiskSession, remaining_size_abs: float) -> None:
        old_basis = max(0.0, float(getattr(rs, "staged_exit_size_basis_abs", 0.0) or getattr(rs, "initial_size_abs", 0.0) or 0.0))
        if old_basis <= 0.0:
            rs.staged_exit_size_basis_abs = max(0.0, remaining_size_abs)
            rs.tp1_completed_size_abs = 0.0
            rs.tp2_completed_size_abs = 0.0
            return
        tp1_fraction = self._staged_tp_leg_fraction(rs, "stage_tp1")
        tp2_fraction = self._staged_tp_leg_fraction(rs, "stage_tp2")
        tp1_completed_fraction = tp1_fraction if bool(getattr(rs, "tp1_hit", False)) else min(tp1_fraction, max(0.0, float(getattr(rs, "tp1_completed_size_abs", 0.0) or 0.0)) / old_basis)
        tp2_completed_fraction = tp2_fraction if bool(getattr(rs, "tp2_hit", False)) else min(tp2_fraction, max(0.0, float(getattr(rs, "tp2_completed_size_abs", 0.0) or 0.0)) / old_basis)
        completed_fraction = min(1.0, max(0.0, tp1_completed_fraction + tp2_completed_fraction))
        active_fraction = max(1e-12, 1.0 - completed_fraction)
        new_basis = max(0.0, remaining_size_abs) / active_fraction
        rs.staged_exit_size_basis_abs = new_basis
        rs.tp1_completed_size_abs = self._align_risk_close_size_for_session(rs, new_basis * tp1_completed_fraction)
        rs.tp2_completed_size_abs = self._align_risk_close_size_for_session(rs, new_basis * tp2_completed_fraction)

    @staticmethod
    def _snapshot_side_and_size(snapshot: dict) -> Tuple[str, float]:
        size = float((snapshot or {}).get("size", 0.0) or 0.0)
        side = "long" if size > 0.0 else "short" if size < 0.0 else "flat"
        return side, size

    def _requested_leverage_is_satisfied(self, position_after: dict, requested_leverage: int) -> bool:
        target_leverage = max(0, int(requested_leverage or 0))
        if not snapshot_has_open_position(position_after):
            return target_leverage <= 0
        if target_leverage <= 0:
            return False
        current_leverage = max(0.0, float((position_after or {}).get("leverage", 0.0) or 0.0))
        return abs(current_leverage - float(target_leverage)) < 1e-9
