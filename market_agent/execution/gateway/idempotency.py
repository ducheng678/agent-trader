"""Client order ids (cloids) and lost-response lookup by cloid."""

import os
import time
from typing import Any, Dict, List

from market_agent.execution.gateway.base import ExecutorBase
from market_agent.execution.gateway.journal import (
    _journal_call,
    _journal_cloids,
    _journal_error,
)
from market_agent.utils import safe_float


def _refused_before_send(error: BaseException) -> bool:
    """A signer refusal or a fencing refusal: the action never reached the exchange."""
    from market_agent.execution.lease import FencingRefused
    from market_agent.execution.signer.client import RemoteSignerError

    return isinstance(error, (FencingRefused, RemoteSignerError))


class IdempotencyMixin(ExecutorBase):
    @staticmethod
    def _cloid_object(cloid: str) -> Any:
        try:
            from hyperliquid.utils.types import Cloid
        except ImportError:  # offline tests without the SDK
            return cloid
        return Cloid.from_str(cloid)

    def _query_order_status_by_cloid(self, cloid: str) -> Any:
        info = self.reader.get_info_client() if hasattr(self.reader, "get_info_client") else None
        if info is None or not hasattr(info, "query_order_by_cloid"):
            raise RuntimeError("order status lookup by cloid is unavailable")
        return info.query_order_by_cloid(self.reader.account_address, self._cloid_object(cloid))

    def _resolve_ambiguous_market_open(
        self,
        *,
        cloid: str,
        error: BaseException,
        requested_qty: float,
        attempt_qty: float,
        attempted_qtys: List[float],
    ) -> Dict[str, Any]:
        base: Dict[str, Any] = {
            "requested_qty": requested_qty,
            "final_qty": attempt_qty,
            "attempt_count": len(attempted_qtys),
            "attempted_qtys": attempted_qtys,
            "cloid": cloid,
            # A lost or failed order keeps a bounded, redacted error message,
            # not only the error class.
            "order_error": _journal_error(error),
        }
        base["transport_error"] = f"{base['order_error']['type']}: {base['order_error']['message']}"
        if _refused_before_send(error):
            # The signer or the lease fencing refused it before anything was
            # posted: the outcome is known, nothing to look up.
            return {
                **base,
                "exchange_result": {},
                "accepted": False,
                "ambiguous": False,
                "refused_before_send": True,
                "message": f"market_open for {self.symbol} was refused before it was sent: {error}",
            }
        try:
            status = self._query_order_status_by_cloid(cloid)
            if not (isinstance(status, dict) and isinstance(status.get("order"), dict)):
                # An order still in flight may not be visible yet; look once more.
                time.sleep(max(0.0, float(os.getenv("HYPERLIQUID_AMBIGUOUS_ORDER_RECHECK_SECONDS", "1.0") or 1.0)))
                status = self._query_order_status_by_cloid(cloid)
        except Exception as lookup_error:
            reason = (
                f"market_open for {self.symbol} failed ({type(error).__name__}) and its outcome "
                f"could not be confirmed ({type(lookup_error).__name__}); reconcile before trading"
            )
            halt = self._halt_switch().halt(reason, actor="executor")
            return {
                **base,
                "lookup_error": _journal_error(lookup_error),
                "exchange_result": {},
                "accepted": False,
                "ambiguous": True,
                "halt": halt,
                "message": f"Order outcome unknown; trading halted. {reason}.",
            }
        order_block = status.get("order") if isinstance(status, dict) else None
        order_state = str((order_block or {}).get("status", "") or "").strip().lower()
        order = (order_block or {}).get("order") if isinstance(order_block, dict) else None
        if not isinstance(order, dict) or order_state in {"", "canceled", "rejected", "margincanceled"} or order_state.endswith("rejected"):
            return {
                **base,
                "exchange_result": {"order_status": status},
                "accepted": False,
                "ambiguous": False,
                "message": f"market_open failed ({type(error).__name__}); the exchange has no live or filled order for it.",
            }
        orig = safe_float(order.get("origSz"), 0.0) or 0.0
        remaining = safe_float(order.get("sz"), 0.0) or 0.0
        filled_qty = max(0.0, orig - remaining)
        return {
            **base,
            "exchange_result": {"order_status": status},
            "filled_qty": filled_qty,
            "partial_fill": self._is_partial_fill(attempt_qty, filled_qty),
            "accepted": True,
            "ambiguous": False,
            "message": f"market_open response was lost ({type(error).__name__}); the exchange reports the order as {order_state}.",
        }

    def _allocate_cloid(self) -> str:
        self._risk_order_nonce = int(getattr(self, "_risk_order_nonce", 0) or 0) + 1
        raw = (int(time.time_ns()) + self._risk_order_nonce) & ((1 << 128) - 1)
        return f"0x{raw:032x}"

    def _next_risk_order_cloid(self) -> str:
        """The client order id of the next order this call sends (journaled before it is sent)."""
        call = _journal_call.get()
        if call is not None and call.preallocated and not call.preallocated_used:
            call.preallocated_used = True
            cloid = call.preallocated
        else:
            cloid = self._allocate_cloid()
            if call is not None:
                self._journal_write(
                    call.kind, {**call.base, "phase": "submitting", "client_order_id": cloid}, client_order_id=cloid
                )
        sink = _journal_cloids.get()
        if sink is not None:
            sink.append(cloid)
        return cloid
