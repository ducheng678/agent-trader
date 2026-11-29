"""Client order ids (cloids) and lost-response lookup by cloid."""

import hashlib
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from market_agent.execution.gateway.base import ExecutorBase
from market_agent.execution.gateway.journal import (
    _journal_call,
    _journal_cloids,
    _journal_error,
)
from market_agent.risk_engine.origin_trace import current_order_context
from market_agent.utils import safe_float

# Exchange order states after which the order neither rests nor fills.
_DEAD_ORDER_STATES = frozenset({"", "canceled", "rejected", "margincanceled"})
# Intent-derived ids this executor remembers (to look them up before a send).
_INTENT_CLOID_MEMORY = 1024
CLOID_DERIVATION = "agent-trader-cloid-v1"


def intent_cloid(intent_id: str, leg: int = 0, attempt: int = 0) -> str:
    """The client order id of leg ``leg``, qty-backoff attempt ``attempt``, of intent ``intent_id``.

    The first 16 bytes of SHA-256 over the intent id, the leg and the
    attempt, in Hyperliquid's cloid format (``0x`` and 32 hex digits). The
    same intent, leg and attempt always give the same id.
    """
    text = str(intent_id or "").strip()
    if not text:
        raise ValueError("intent_cloid needs an intent id")
    material = f"{CLOID_DERIVATION}\n{text}\n{max(0, int(leg))}\n{max(0, int(attempt))}"
    return "0x" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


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
        """A time-based client order id: the fallback for an order with no intent id."""
        self._risk_order_nonce = int(getattr(self, "_risk_order_nonce", 0) or 0) + 1
        raw = (int(time.time_ns()) + self._risk_order_nonce) & ((1 << 128) - 1)
        return f"0x{raw:032x}"

    def _order_intent(self) -> Tuple[str, int]:
        """``(intent_id, leg)`` of the risk-increasing order being placed ("" when it has none).

        The bound order context wins; otherwise the intent the pre-trade guard
        just checked (a governed intent) is used.
        """
        context = current_order_context()
        intent_id = context.intent_id or str(getattr(self, "_checked_intent_id", "") or "")
        return intent_id, context.leg

    def _remember_intent_cloid(self, cloid: str, intent_id: str, leg: int, attempt: int) -> None:
        derived = getattr(self, "_intent_cloids", None)
        if not isinstance(derived, dict):
            derived = {}
            self._intent_cloids = derived
        if len(derived) >= _INTENT_CLOID_MEMORY:
            derived.pop(next(iter(derived)))
        derived[cloid] = {"intent_id": intent_id, "leg": leg, "attempt": attempt}

    def _is_intent_cloid(self, cloid: str) -> bool:
        derived = getattr(self, "_intent_cloids", None)
        return isinstance(derived, dict) and cloid in derived

    def _next_risk_order_cloid(self, *, intent_attempt: Optional[int] = None) -> str:
        """The client order id of the next order this call sends (journaled before it is sent).

        A risk-increasing send passes ``intent_attempt`` (its qty-backoff
        attempt index). When the order has an intent id, the id is derived
        from the intent, the leg and the attempt (:func:`intent_cloid`), so a
        retried intent sends the same id and :meth:`_existing_intent_order`
        finds the first one instead of placing a second. Otherwise, and for
        every reduce-only order, it is time-based. The ``submitting`` entry
        records which (``cloid_source``).
        """
        call = _journal_call.get()
        intent_id, leg = self._order_intent() if intent_attempt is not None else ("", 0)
        if intent_id:
            attempt = max(0, int(intent_attempt or 0))
            cloid = intent_cloid(intent_id, leg, attempt)
            self._remember_intent_cloid(cloid, intent_id, leg, attempt)
            if call is not None:
                self._journal_write(
                    call.kind,
                    {**call.base, "phase": "submitting", "client_order_id": cloid, "cloid_source": "intent",
                     "intent_id": intent_id, "leg": leg, "attempt": attempt},
                    client_order_id=cloid,
                )
        elif call is not None and call.preallocated and not call.preallocated_used:
            call.preallocated_used = True
            cloid = call.preallocated
        else:
            cloid = self._allocate_cloid()
            if call is not None:
                self._journal_write(
                    call.kind,
                    {**call.base, "phase": "submitting", "client_order_id": cloid, "cloid_source": "time"},
                    client_order_id=cloid,
                )
        sink = _journal_cloids.get()
        if sink is not None:
            sink.append(cloid)
        return cloid

    def _existing_intent_order(
        self, *, cloid: str, requested_qty: float, attempt_qty: float, attempted_qtys: List[float]
    ) -> Optional[Dict[str, Any]]:
        """Before an intent-derived id is sent: the outcome of an order already placed with it.

        None when the exchange has no live or filled order with this id (send
        it). A result dict when it has one (the retry does not send again) or
        when the lookup fails (nothing is sent: a retry must never risk a
        second order). Time-based ids are never looked up.
        """
        if not self._is_intent_cloid(cloid):
            return None
        base: Dict[str, Any] = {
            "requested_qty": requested_qty,
            "final_qty": attempt_qty,
            "attempt_count": len(attempted_qtys),
            "attempted_qtys": attempted_qtys,
            "cloid": cloid,
            "cloid_source": "intent",
        }
        try:
            status = self._query_order_status_by_cloid(cloid)
        except Exception as lookup_error:
            return {
                **base,
                "exchange_result": {},
                "accepted": False,
                "ambiguous": False,
                "duplicate_check_failed": True,
                "lookup_error": _journal_error(lookup_error),
                "message": (
                    f"Order for {self.symbol} not sent: could not check whether intent client order id "
                    f"{cloid} was already placed ({type(lookup_error).__name__})."
                ),
            }
        order_block = status.get("order") if isinstance(status, dict) else None
        order = order_block.get("order") if isinstance(order_block, dict) else None
        order_state = str((order_block or {}).get("status", "") or "").strip().lower() if isinstance(order_block, dict) else ""
        if not isinstance(order, dict) or order_state in _DEAD_ORDER_STATES or order_state.endswith("rejected"):
            return None
        orig = safe_float(order.get("origSz"), 0.0) or 0.0
        remaining = safe_float(order.get("sz"), 0.0) or 0.0
        result: Dict[str, Any] = {
            **base,
            "exchange_result": {"order_status": status},
            "filled_qty": max(0.0, orig - remaining),
            "accepted": True,
            "ambiguous": False,
            "duplicate_intent": True,
            "message": (
                f"An order with intent client order id {cloid} is already {order_state or 'known'} on the "
                "exchange; it was not sent again."
            ),
        }
        oid = order.get("oid")
        if oid is not None:
            try:
                result["oid"] = int(oid)
            except (TypeError, ValueError):
                pass
        return result
