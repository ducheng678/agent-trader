"""Pure sizing, precision and exchange-result parsing helpers (no exchange calls)."""

import time
from decimal import ROUND_DOWN, ROUND_UP, Decimal, InvalidOperation
from typing import Any, Dict, Optional, Tuple

from market_agent.execution.gateway.base import ExecutorBase
from market_agent.ops import structured_logging, trader_metrics
from market_agent.positions import snapshot_has_open_position
from market_agent.utils import safe_float


class SizingMixin(ExecutorBase):
    def usd_to_size(self, notional_usd: float, mid_price: float) -> float:
        decimals = self.reader.get_sz_decimals(self.symbol)
        try:
            notional = Decimal(str(max(0.0, float(notional_usd or 0.0))))
            price = Decimal(str(max(float(mid_price or 0.0), 1e-12)))
            return self._quantize_size_decimal(notional / price, decimals)
        except (InvalidOperation, ValueError, TypeError, ZeroDivisionError):
            return 0.0

    @staticmethod
    def _quantize_size_decimal(size: Decimal, decimals: int) -> float:
        decimals = max(0, int(decimals or 0))
        if not size.is_finite() or size <= 0:
            return 0.0
        quantum = Decimal(1).scaleb(-decimals)
        epsilon = quantum * Decimal("1e-9")
        return float((size + epsilon).quantize(quantum, rounding=ROUND_DOWN))

    def _round_size_to_precision(self, size: float) -> float:
        decimals = max(0, int(self.reader.get_sz_decimals(self.symbol) or 0))
        try:
            raw = Decimal(str(max(0.0, float(size or 0.0))))
            return self._quantize_size_decimal(raw, decimals)
        except (InvalidOperation, ValueError, TypeError):
            return 0.0

    def _round_price_to_wire_precision(self, price: float) -> float:
        raw = float(price or 0.0)
        if raw <= 0.0:
            return 0.0
        if hasattr(self.reader, "align_price_to_wire"):
            return float(self.reader.align_price_to_wire(self.symbol, raw) or 0.0)
        if hasattr(self.reader, "get_sz_decimals"):
            try:
                sz_decimals = int(self.reader.get_sz_decimals(self.symbol) or 0)
                return round(float(f"{raw:.5g}"), max(0, 6 - sz_decimals))
            except Exception:  # noqa: S110 (best effort, kept from exchange.py)
                pass
        return raw

    def _result_has_exchange_error(self, payload: Any) -> bool:
        if isinstance(payload, dict):
            status = str(payload.get("status", "") or "").strip().lower()
            if status == "err":
                return True
            error = payload.get("error")
            if isinstance(error, str) and error.strip():
                return True
            return any(self._result_has_exchange_error(value) for value in payload.values())
        if isinstance(payload, list):
            return any(self._result_has_exchange_error(item) for item in payload)
        return False

    def _payload_contains_text(self, payload: Any, needles: Tuple[str, ...]) -> bool:
        if isinstance(payload, dict):
            return any(self._payload_contains_text(value, needles) for value in payload.values())
        if isinstance(payload, list):
            return any(self._payload_contains_text(item, needles) for item in payload)
        if isinstance(payload, str):
            text = payload.lower()
            return any(needle in text for needle in needles)
        return False

    @staticmethod
    def _filled_qty_from_exchange_result(payload: Any) -> float:
        statuses = (((payload or {}).get("response") or {}).get("data") or {}).get("statuses") or []
        filled_qty = 0.0
        for status in statuses:
            filled = status.get("filled") if isinstance(status, dict) else {}
            if not isinstance(filled, dict):
                continue
            filled_qty += safe_float(filled.get("totalSz", filled.get("sz")), 0.0) or 0.0
        return max(0.0, filled_qty)

    def _is_partial_fill(self, requested_qty: float, filled_qty: float) -> bool:
        requested = max(0.0, float(requested_qty or 0.0))
        filled = max(0.0, float(filled_qty or 0.0))
        if requested <= 0.0 or filled <= 0.0:
            return False
        decimals = max(0, int(self.reader.get_sz_decimals(self.symbol) or 0))
        tolerance = float(Decimal(1).scaleb(-decimals)) / 2.0
        return filled < max(0.0, requested - tolerance)

    def _leverage_update_has_exchange_error(self, update: Any) -> bool:
        exchange = update.get("exchange") if isinstance(update, dict) else {}
        if isinstance(exchange, dict) and str(exchange.get("status", "") or "").strip().lower() == "err":
            return True
        return self._result_has_exchange_error(exchange)

    @staticmethod
    def _leverage_update_needs_more_margin(update: Any) -> bool:
        exchange = update.get("exchange") if isinstance(update, dict) else {}
        response = str((exchange or {}).get("response", "") or "").strip().lower()
        if not response:
            return False
        return "sufficient margin" in response or "add margin" in response

    def _estimate_isolated_margin_top_up_usd(self, snapshot: dict, requested_leverage: int) -> float:
        if not isinstance(snapshot, dict) or not snapshot_has_open_position(snapshot):
            return 0.0
        if not bool(snapshot.get("only_isolated", False)):
            return 0.0
        target_leverage = max(1, int(requested_leverage or 0))
        current_leverage = max(0.0, float(snapshot.get("leverage", 0.0) or 0.0))
        if current_leverage <= 0.0 or target_leverage >= current_leverage:
            return 0.0
        notional_usd = max(0.0, float(snapshot.get("notional_usd", 0.0) or 0.0))
        margin_used = max(0.0, float(snapshot.get("margin_used", 0.0) or 0.0))
        if notional_usd <= 0.0 or margin_used <= 0.0:
            return 0.0
        required_margin = notional_usd / max(float(target_leverage), 1e-12)
        shortfall = required_margin - margin_used
        if shortfall <= 0.0:
            return 0.0
        buffer_usd = max(0.10, required_margin * 0.01)
        return max(0.0, shortfall + buffer_usd)

    @staticmethod
    def _quantize_usd_amount_for_exchange(amount: float) -> float:
        normalized = max(0.0, float(amount or 0.0))
        if normalized <= 0.0:
            return 0.0
        return float(Decimal(str(normalized)).quantize(Decimal("0.000001"), rounding=ROUND_UP))

    def _position_result(self, snapshot: dict, plan_name: Optional[str], reason: str) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "mode": "live" if self.enabled else "dry_run",
            "symbol": self.symbol,
            "plan_name": plan_name,
            "reason": reason,
            "position_before": snapshot,
            "actions": [],
        }
        # OBS-01: orders placed while handling an event carry its trace ID.
        trace_id = structured_logging.get_trace_id()
        if trace_id:
            result["trace_id"] = trace_id
        return result

    @staticmethod
    def _order_outcome(result: Any) -> str:
        if not isinstance(result, dict):
            return "error"
        if result.get("ambiguous"):
            return "ambiguous"
        return "accepted" if result.get("accepted") else "rejected"

    @staticmethod
    def _record_exchange_order(kind: str, outcome: str, started_monotonic: Optional[float] = None) -> None:
        """One ``trader_orders_total`` sample per request sent to the exchange (never raises)."""
        latency = None if started_monotonic is None else max(0.0, time.monotonic() - started_monotonic)
        trader_metrics.record_order(kind, outcome, ack_latency_seconds=latency)

    def _snapshot_side_notional(self, snapshot: dict) -> Tuple[str, float, float]:
        current_sz = float(snapshot.get("size", 0.0) or 0.0)
        current_side = "long" if current_sz > 0 else "short" if current_sz < 0 else "flat"
        current_notional = abs(float(snapshot.get("notional_usd", 0.0) or 0.0))
        return current_side, current_sz, current_notional
