"""Exchange open-order parsing and matching of resting orders to risk-session exit legs."""

from typing import Any, Dict, List, Optional, Tuple

from market_agent.models import (
    RiskSession,
)
from market_agent.positions import snapshot_has_open_position
from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import safe_float


class OrderRefsMixin:
    """Exchange open-order parsing and matching of resting orders to risk-session exit legs."""

    @staticmethod
    def _extract_open_order_trigger_price(item: Dict[str, Any]) -> float:
        trigger_price = safe_float((item or {}).get("triggerPx"), 0.0) or 0.0
        if trigger_price > 0.0:
            return trigger_price
        order_type = (item or {}).get("orderType")
        if isinstance(order_type, dict):
            trigger_payload = dict(order_type.get("trigger") or {})
            return safe_float(trigger_payload.get("triggerPx"), 0.0) or 0.0
        trigger_payload = dict((item or {}).get("trigger") or {})
        return safe_float(trigger_payload.get("triggerPx"), 0.0) or 0.0

    @staticmethod
    def _extract_open_order_limit_price(item: Dict[str, Any]) -> float:
        for key in ("limitPx", "limit_px", "px", "price"):
            limit_price = safe_float((item or {}).get(key), 0.0) or 0.0
            if limit_price > 0.0:
                return limit_price
        order_payload = dict((item or {}).get("order") or {})
        for key in ("limitPx", "limit_px", "px", "price"):
            limit_price = safe_float(order_payload.get(key), 0.0) or 0.0
            if limit_price > 0.0:
                return limit_price
        return 0.0

    @classmethod
    def _extract_open_order_exit_price(cls, item: Dict[str, Any]) -> float:
        if bool((item or {}).get("isTrigger", False)):
            return cls._extract_open_order_trigger_price(item)
        return cls._extract_open_order_limit_price(item)

    @staticmethod
    def _extract_open_order_time_ms(item: Dict[str, Any]) -> int:
        for key in ("timestamp", "time", "createdAt", "created_at", "createdTime", "orderTime", "statusTimestamp"):
            value = int(safe_float((item or {}).get(key), 0.0) or 0)
            if value > 0:
                return value
        order_payload = dict((item or {}).get("order") or {})
        for key in ("timestamp", "time", "createdAt", "created_at", "createdTime", "orderTime", "statusTimestamp"):
            value = int(safe_float(order_payload.get(key), 0.0) or 0)
            if value > 0:
                return value
        return 0

    @staticmethod
    def _extract_open_order_tpsl(item: Dict[str, Any]) -> str:
        direct = str((item or {}).get("tpsl", "") or "").strip().lower()
        if direct in {"tp", "sl"}:
            return direct
        order_type = (item or {}).get("orderType")
        if isinstance(order_type, dict):
            trigger_payload = dict(order_type.get("trigger") or {})
            nested = str(trigger_payload.get("tpsl", "") or "").strip().lower()
            if nested in {"tp", "sl"}:
                return nested
        trigger_payload = dict((item or {}).get("trigger") or {})
        nested = str(trigger_payload.get("tpsl", "") or "").strip().lower()
        if nested in {"tp", "sl"}:
            return nested
        order_type_text = str(order_type or "").strip().lower()
        if order_type_text == "take profit market":
            return "tp"
        if order_type_text == "stop market":
            return "sl"
        return ""

    def _infer_tpsl_from_trigger_price(self, side: str, trigger_price: float, entry_price: float) -> str:
        if side not in {"long", "short"} or trigger_price <= 0.0 or entry_price <= 0.0:
            return ""
        if side == "long":
            return "tp" if trigger_price >= entry_price else "sl"
        return "tp" if trigger_price <= entry_price else "sl"

    @staticmethod
    def _trigger_price_is_loss_side(side: str, trigger_price: float, entry_price: float) -> bool:
        if side == "long":
            return 0.0 < trigger_price < entry_price
        if side == "short":
            return trigger_price > entry_price > 0.0
        return False

    @staticmethod
    def _restore_price_matches(expected: float, actual: float) -> bool:
        if expected <= 0.0 or actual <= 0.0:
            return False
        return abs(float(expected) - float(actual)) <= max(1e-8, abs(float(expected)) * 1e-5)

    def _match_exchange_order_refs_subset_to_risk_session_specs(
        self,
        session: RiskSession,
        exchange_order_refs: List[Dict[str, Any]],
        symbol: str = "",
        *,
        check_sizes: bool = True,
    ) -> Optional[List[Dict[str, Any]]]:
        desired_specs = self._iter_risk_session_exit_order_specs(session)
        remaining_specs = [dict(item) for item in list(desired_specs or []) if isinstance(item, dict)]
        refs = [dict(item) for item in list(exchange_order_refs or []) if isinstance(item, dict)]
        if not remaining_specs or len(refs) > len(remaining_specs):
            return None
        matched_refs: List[Dict[str, Any]] = []
        qty_tol = max(self._risk_session_order_qty_tolerance(symbol), abs(float(session.initial_size_abs or 0.0)) * 0.01)
        for ref in refs:
            match_index: Optional[int] = None
            for index, spec in enumerate(remaining_specs):
                if str(ref.get("tpsl", "") or "") != str(spec.get("tpsl", "") or ""):
                    continue
                if not self._restore_price_matches(
                    float(spec.get("trigger_price", 0.0) or 0.0),
                    float(ref.get("trigger_price", 0.0) or 0.0),
                ):
                    continue
                spec_size = max(0.0, float(spec.get("close_size", 0.0) or 0.0))
                ref_size = max(0.0, float(ref.get("close_size", 0.0) or 0.0))
                if check_sizes and ref_size > 0.0 and spec_size > 0.0 and abs(ref_size - spec_size) > qty_tol:
                    continue
                match_index = index
                break
            if match_index is None:
                return None
            matched_spec = dict(remaining_specs.pop(match_index))
            matched_ref = dict(ref)
            matched_ref.update(
                {
                    "key": str(matched_spec.get("key", "") or ""),
                    "name": str(matched_spec.get("name", "") or ""),
                    "leg_type": str(matched_spec.get("leg_type", "") or ""),
                    "tpsl": str(matched_spec.get("tpsl", "") or ""),
                    "trigger_price": float(matched_spec.get("trigger_price", 0.0) or 0.0),
                    "close_size": float(matched_spec.get("close_size", 0.0) or matched_ref.get("close_size", 0.0) or 0.0),
                }
            )
            matched_refs.append(matched_ref)
        return matched_refs

    def _exchange_take_profit_refs_match_risk_session_specs(
        self,
        session: RiskSession,
        exchange_order_refs: List[Dict[str, Any]],
    ) -> bool:
        specs = [dict(item) for item in list(self._iter_risk_session_exit_order_specs(session) or []) if isinstance(item, dict)]
        refs = [dict(item) for item in list(exchange_order_refs or []) if isinstance(item, dict)]
        if not specs:
            return bool(refs)
        take_profit_refs = [ref for ref in refs if str(ref.get("leg_type", "") or "") == "take_profit"]
        if not take_profit_refs:
            return False
        take_profit_specs = [spec for spec in specs if str(spec.get("leg_type", "") or "") == "take_profit"]
        if not take_profit_specs:
            return False
        for ref in take_profit_refs:
            matched = False
            for spec in take_profit_specs:
                if str(ref.get("tpsl", "") or "") != str(spec.get("tpsl", "") or ""):
                    continue
                if self._restore_price_matches(
                    float(spec.get("trigger_price", 0.0) or 0.0),
                    float(ref.get("trigger_price", 0.0) or 0.0),
                ):
                    matched = True
                    break
            if not matched:
                return False
        return True

    @staticmethod
    def _restored_exit_order_refs_need_resync(order_refs: List[Dict[str, Any]]) -> bool:
        return any(
            str(item.get("leg_type", "") or "") == "take_profit"
            and str(item.get("order_kind", "") or "").lower() != "limit"
            for item in list(order_refs or [])
            if isinstance(item, dict)
        )

    def _finalize_restored_risk_session_order_refs(
        self,
        session: RiskSession,
        exchange_order_refs: List[Dict[str, Any]],
        symbol: str,
        *,
        allow_resync: bool,
    ) -> Optional[RiskSession]:
        matched_refs = self._match_exchange_order_refs_subset_to_risk_session_specs(
            session,
            exchange_order_refs,
            symbol,
            check_sizes=True,
        )
        loose_matched_refs = matched_refs
        if loose_matched_refs is None and allow_resync:
            loose_matched_refs = self._match_exchange_order_refs_subset_to_risk_session_specs(
                session,
                exchange_order_refs,
                symbol,
                check_sizes=False,
            )
        if loose_matched_refs is None:
            if allow_resync and self._exchange_take_profit_refs_match_risk_session_specs(session, exchange_order_refs):
                session.resting_exit_orders = [dict(item) for item in list(exchange_order_refs or []) if isinstance(item, dict)]
                session.use_resting_exit_orders = bool(session.resting_exit_orders)
                setattr(session, "_startup_restore_needs_order_resync", bool(session.resting_exit_orders))
                return session
            return None
        desired_count = len(self._iter_risk_session_exit_order_specs(session))
        if matched_refs is not None and len(matched_refs) == desired_count:
            needs_order_resync = self._restored_exit_order_refs_need_resync(matched_refs)
            if needs_order_resync and not allow_resync:
                return None
            session.resting_exit_orders = matched_refs
            session.use_resting_exit_orders = True
            setattr(session, "_startup_restore_needs_order_resync", needs_order_resync)
            return session
        if not allow_resync:
            return None
        session.resting_exit_orders = [dict(item) for item in list(exchange_order_refs or []) if isinstance(item, dict)]
        session.use_resting_exit_orders = bool(session.resting_exit_orders)
        setattr(session, "_startup_restore_needs_order_resync", bool(session.resting_exit_orders))
        return session

    def _exchange_reduce_only_order_refs_from_snapshot(
        self,
        position_snapshot: dict,
        *,
        entry_price: Optional[float] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        if not snapshot_has_open_position(position_snapshot):
            return [], [], [], []
        side = str(position_snapshot.get("side", "flat") or "flat")
        if side not in {"long", "short"}:
            return [], [], [], []
        symbol = canonicalize_execution_symbol(position_snapshot.get("symbol", self.symbol))
        ref_entry_price = (
            safe_float(entry_price, 0.0)
            or safe_float(position_snapshot.get("entry_price"), 0.0)
            or safe_float(position_snapshot.get("mid_price"), 0.0)
            or 0.0
        )
        try:
            open_orders = list(self.reader.get_frontend_open_orders(symbol) or [])
        except Exception:
            return [], [], [], []

        exchange_order_refs: List[Dict[str, Any]] = []
        take_profit_refs: List[Dict[str, Any]] = []
        stop_refs: List[Dict[str, Any]] = []
        stop_loss_refs: List[Dict[str, Any]] = []
        for raw_item in open_orders:
            if not isinstance(raw_item, dict):
                continue
            if canonicalize_execution_symbol(raw_item.get("coin") or "") != symbol:
                continue
            if not bool(raw_item.get("reduceOnly", False)):
                continue
            is_trigger = bool(raw_item.get("isTrigger", False))
            trigger_price = self._extract_open_order_exit_price(raw_item)
            if trigger_price <= 0.0:
                continue
            tpsl = self._extract_open_order_tpsl(raw_item) or self._infer_tpsl_from_trigger_price(side, trigger_price, ref_entry_price)
            if tpsl not in {"tp", "sl"}:
                continue
            if not is_trigger and tpsl != "tp":
                continue
            leg_type = "take_profit" if tpsl == "tp" else "stop_loss"
            close_size = max(
                0.0,
                float(
                    safe_float(raw_item.get("sz"), None)
                    or safe_float(raw_item.get("origSz"), None)
                    or safe_float(raw_item.get("size"), 0.0)
                    or 0.0
                ),
            )
            ref = {
                "key": f"exchange_restore::{leg_type}::{len(exchange_order_refs) + 1}",
                "name": f"exchange_restore_{'tp' if tpsl == 'tp' else 'sl'}_{len(exchange_order_refs) + 1}",
                "leg_type": leg_type,
                "tpsl": tpsl,
                "trigger_price": float(trigger_price),
                "limit_price": float(trigger_price) if not is_trigger else 0.0,
                "close_size": float(close_size),
                "oid": raw_item.get("oid"),
                "cloid": str(raw_item.get("cloid", "") or "").strip(),
                "created_time_ms": self._extract_open_order_time_ms(raw_item),
                "order_kind": "trigger" if is_trigger else "limit",
                "is_trigger": is_trigger,
            }
            exchange_order_refs.append(ref)
            if leg_type == "take_profit":
                take_profit_refs.append(ref)
            else:
                stop_refs.append(ref)
                if self._trigger_price_is_loss_side(side, trigger_price, ref_entry_price):
                    stop_loss_refs.append(ref)
        return exchange_order_refs, take_profit_refs, stop_refs, stop_loss_refs

    @staticmethod
    def _order_ref_identity_matches(left: Dict[str, Any], right: Dict[str, Any]) -> bool:
        left_oid = left.get("oid")
        right_oid = right.get("oid")
        if left_oid is not None and right_oid is not None:
            try:
                if int(left_oid) == int(right_oid):
                    return True
            except Exception:
                pass
        left_cloid = str(left.get("cloid", "") or "").strip().lower()
        right_cloid = str(right.get("cloid", "") or "").strip().lower()
        return bool(left_cloid and right_cloid and left_cloid == right_cloid)
