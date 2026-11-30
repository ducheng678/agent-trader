"""Client order ids (cloids) and lost-response lookup by cloid.

Two rules hold for every risk-increasing order:

* A client order id names exactly one order. Hyperliquid's ``orderStatus``
  lookup by cloid answers with one order, and neither the SDK nor its
  documentation promises anything about an id that is sent again (the SDK
  passes ``cloid`` through untouched), so an id that already has an order
  record on the exchange (resting, filled, cancelled or rejected) is never
  sent again. A retry of an intent whose earlier order ended with no fill
  at all sends under the next *generation* of the intent's id
  (:func:`intent_cloid`). An order that filled at all, even partially
  before it was cancelled, counts as placed: the retry sends nothing, and
  only a new leg (a new id) may send the unfilled remainder, through the
  pre-trade guard again, while the intent is still valid.
* A lost response is concluded "not accepted" only once the signed action
  can no longer land: after its ``expiresAfter`` plus
  :data:`SIGNATURE_EXPIRY_MARGIN_MS`. Until then the order stays ambiguous
  and risk increases of the same intent are refused
  (:meth:`IdempotencyMixin._pending_ambiguous_order`).
"""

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

# Exchange order states after which the order neither rests nor fills (every
# ``...Canceled`` / ``...Rejected`` variant counts too, see _order_record).
_DEAD_ORDER_STATES = frozenset({"", "canceled", "cancelled", "rejected", "margincanceled"})
_DEAD_ORDER_SUFFIXES = ("canceled", "cancelled", "cancel", "rejected")
# Intent-derived ids this executor remembers (to look them up before a send).
_INTENT_CLOID_MEMORY = 1024
CLOID_DERIVATION = "agent-trader-cloid-v1"
# A lost order is not concluded "not accepted" before its signature's
# expiresAfter plus this margin (clock skew, requests still in flight).
SIGNATURE_EXPIRY_MARGIN_MS = 2000
# Generations of one (intent, leg, attempt) id tried before refusing to send.
_MAX_CLOID_GENERATIONS = 8


def intent_cloid(intent_id: str, leg: int = 0, attempt: int = 0, generation: int = 0) -> str:
    """The client order id of leg ``leg``, qty-backoff attempt ``attempt``, of intent ``intent_id``.

    The first 16 bytes of SHA-256 over the intent id, the leg and the
    attempt, in Hyperliquid's cloid format (``0x`` and 32 hex digits). The
    same intent, leg and attempt always give the same id. ``generation`` > 0
    gives a fresh id for a resend after the earlier order of that attempt
    ended with no fill (generation 0 is the original derivation, unchanged).
    """
    text = str(intent_id or "").strip()
    if not text:
        raise ValueError("intent_cloid needs an intent id")
    material = f"{CLOID_DERIVATION}\n{text}\n{max(0, int(leg))}\n{max(0, int(attempt))}"
    if int(generation) > 0:
        material += f"\n{int(generation)}"
    return "0x" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]


def _dead_state(state: str) -> bool:
    return state in _DEAD_ORDER_STATES or state.endswith(_DEAD_ORDER_SUFFIXES)


def _order_record(status: Any) -> Tuple[str, str, float, Optional[Dict[str, Any]]]:
    """``(kind, state, filled_qty, order)`` of an ``orderStatus`` answer.

    ``kind`` is ``none`` (the exchange has no order with this id),
    ``dead_unfilled`` (it ended cancelled or rejected without any fill) or
    ``placed`` (it rests, filled, or filled partially before it ended). The
    fill is ``origSz - sz``; should the exchange report a cancelled order
    with ``sz`` 0, it reads as filled, the side that never sends twice.
    """
    order_block = status.get("order") if isinstance(status, dict) else None
    order = order_block.get("order") if isinstance(order_block, dict) else None
    if not isinstance(order_block, dict) or not isinstance(order, dict):
        return "none", "", 0.0, None
    state = str(order_block.get("status", "") or "").strip().lower()
    orig = safe_float(order.get("origSz"), 0.0) or 0.0
    remaining = safe_float(order.get("sz"), 0.0) or 0.0
    filled = max(0.0, orig - remaining)
    if _dead_state(state) and filled <= 0.0:
        return "dead_unfilled", state, 0.0, order
    return "placed", state, filled, order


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
        known_expiry, expires_after_ms = self._signature_expiry_ms()
        try:
            status = self._query_order_status_by_cloid(cloid)
            if _order_record(status)[0] == "none":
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
        kind, order_state, filled_qty, order = _order_record(status)
        if kind == "none" and known_expiry:
            pending = self._still_landable(cloid, base, status, error, expires_after_ms)
            if pending is not None:
                return pending
        if kind != "placed" or order is None:
            return {
                **base,
                "exchange_result": {"order_status": status},
                "accepted": False,
                "ambiguous": False,
                "message": f"market_open failed ({type(error).__name__}); the exchange has no live or filled order for it.",
            }
        return {
            **base,
            "exchange_result": {"order_status": status},
            "filled_qty": filled_qty,
            "partial_fill": self._is_partial_fill(attempt_qty, filled_qty),
            "accepted": True,
            "ambiguous": False,
            "message": f"market_open response was lost ({type(error).__name__}); the exchange reports the order as {order_state}.",
        }

    # ---- signature expiry and lost orders that may still land (L2) --------------------

    def _signature_expiry_ms(self) -> Tuple[bool, Optional[int]]:
        """``(known, expiresAfter in ms)`` of the last action the exchange client posted.

        The gateway's exchange client
        (:func:`~market_agent.execution.signer.client.gateway_exchange_class`)
        records the value it posted as ``last_expires_after_ms`` (``None``:
        the action never expires). A client that only carries the SDK's own
        ``expires_after`` attribute is read next. ``(False, None)`` when the
        client says nothing about it (offline fakes): then the one recheck
        decides, as before.
        """
        client = getattr(self, "_exchange", None)
        from market_agent.execution.gateway.exchange_lanes import LaneLimitedExchange

        while isinstance(client, LaneLimitedExchange):  # the rate-limit proxy around the SDK client
            client = client.inner
        recorded = getattr(client, "__dict__", None) if client is not None else None
        if not isinstance(recorded, dict):
            return False, None
        if "last_expires_after_ms" in recorded:
            value = recorded.get("last_expires_after_ms")
            return True, (int(value) if isinstance(value, int) and not isinstance(value, bool) else None)
        value = recorded.get("expires_after")
        if isinstance(value, int) and not isinstance(value, bool):
            return True, int(value)
        return False, None

    def _still_landable(
        self, cloid: str, base: Dict[str, Any], status: Any, error: BaseException, expires_after_ms: Optional[int]
    ) -> Optional[Dict[str, Any]]:
        """The ambiguous result while a lost, not-yet-visible order's signature is valid (None once it is not)."""
        settle_ms = None if expires_after_ms is None else int(expires_after_ms) + SIGNATURE_EXPIRY_MARGIN_MS
        if settle_ms is not None and int(time.time() * 1000) >= settle_ms:
            return None
        self._remember_pending_ambiguous(cloid, settle_ms)
        pending: Dict[str, Any] = {
            **base,
            "exchange_result": {"order_status": status},
            "accepted": False,
            "ambiguous": True,
            "pending_until_ms": settle_ms,
        }
        if settle_ms is None:
            reason = (
                f"market_open for {self.symbol} failed ({type(error).__name__}), the exchange does not show it, "
                "and its signature carries no expiry, so it could still land; reconcile before trading"
            )
            pending["halt"] = self._halt_switch().halt(reason, actor="executor")
            pending["message"] = f"Order outcome unknown; trading halted. {reason}."
            return pending
        pending["message"] = (
            f"Order outcome unknown: market_open for {self.symbol} failed ({type(error).__name__}) and the "
            f"exchange does not show it yet; its signature is valid until {int(expires_after_ms or 0)} ms, so it "
            f"stays ambiguous until {settle_ms} ms and risk increases of this intent are refused until then."
        )
        return pending

    def _remember_pending_ambiguous(self, cloid: str, settle_ms: Optional[int]) -> None:
        pending = getattr(self, "_pending_ambiguous", None)
        if not isinstance(pending, dict):
            pending = {}
            self._pending_ambiguous = pending
        intent = ""
        derived = getattr(self, "_intent_cloids", None)
        if isinstance(derived, dict) and cloid in derived:
            intent = str(derived[cloid].get("intent_id", "") or "")
        if len(pending) >= _INTENT_CLOID_MEMORY:
            pending.pop(next(iter(pending)))
        pending[cloid] = {"intent_id": intent, "settle_ms": settle_ms}

    def _pending_ambiguous_order(self, intent_id: str) -> Optional[Tuple[str, Optional[int]]]:
        """``(cloid, settle_ms)`` of an unsettled lost order of ``intent_id`` ("": orders with no intent)."""
        pending = getattr(self, "_pending_ambiguous", None)
        if not isinstance(pending, dict):
            return None
        now_ms = int(time.time() * 1000)
        for cloid, item in list(pending.items()):
            settle_ms = item.get("settle_ms")
            if settle_ms is not None and now_ms >= int(settle_ms):
                pending.pop(cloid, None)
                continue
            if str(item.get("intent_id", "") or "") == str(intent_id or ""):
                return cloid, settle_ms
        return None

    # ---- client order ids ------------------------------------------------------------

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

    def _remember_intent_cloid(
        self, cloid: str, intent_id: str, leg: int, attempt: int, generation: int = 0, lookup: Any = None
    ) -> None:
        derived = getattr(self, "_intent_cloids", None)
        if not isinstance(derived, dict):
            derived = {}
            self._intent_cloids = derived
        if len(derived) >= _INTENT_CLOID_MEMORY:
            derived.pop(next(iter(derived)))
        derived[cloid] = {"intent_id": intent_id, "leg": leg, "attempt": attempt, "generation": generation}
        if lookup is not None:
            derived[cloid]["lookup"] = lookup

    def _is_intent_cloid(self, cloid: str) -> bool:
        derived = getattr(self, "_intent_cloids", None)
        return isinstance(derived, dict) and cloid in derived

    def _fresh_intent_cloid(self, intent_id: str, leg: int, attempt: int) -> Tuple[str, int, Any]:
        """``(cloid, generation, lookup)``: the id this attempt may use.

        Generation 0, or the first generation whose id has no order that
        ended unfilled (a cloid is never reused for a second order).
        ``lookup`` is the status answer for that id, or the exception its
        lookup raised (nothing is sent then); :meth:`_existing_intent_order`
        uses it instead of asking again.
        """
        cloid, generation, lookup = intent_cloid(intent_id, leg, attempt), 0, None
        for generation in range(_MAX_CLOID_GENERATIONS):
            cloid = intent_cloid(intent_id, leg, attempt, generation)
            try:
                lookup = self._query_order_status_by_cloid(cloid)
            except Exception as exc:
                return cloid, generation, exc
            if _order_record(lookup)[0] != "dead_unfilled":
                return cloid, generation, lookup
        return cloid, generation, lookup

    def _next_risk_order_cloid(self, *, intent_attempt: Optional[int] = None) -> str:
        """The client order id of the next order this call sends (journaled before it is sent).

        A risk-increasing send passes ``intent_attempt`` (its qty-backoff
        attempt index). When the order has an intent id, the id is derived
        from the intent, the leg and the attempt (:func:`intent_cloid`), so a
        retried intent sends the same id and :meth:`_existing_intent_order`
        finds the first one instead of placing a second; when that id's
        order ended with no fill, the next generation's id is used, never the
        same one. Otherwise, and for every reduce-only order, it is
        time-based. The ``submitting`` entry records which (``cloid_source``).
        """
        call = _journal_call.get()
        intent_id, leg = self._order_intent() if intent_attempt is not None else ("", 0)
        if intent_id:
            attempt = max(0, int(intent_attempt or 0))
            if self._pending_ambiguous_order(intent_id) is not None:
                # L2: an earlier order of this intent may still land; it is refused below.
                cloid, generation, lookup = intent_cloid(intent_id, leg, attempt), 0, None
            else:
                cloid, generation, lookup = self._fresh_intent_cloid(intent_id, leg, attempt)
            self._remember_intent_cloid(cloid, intent_id, leg, attempt, generation, lookup)
            if call is not None:
                payload = {**call.base, "phase": "submitting", "client_order_id": cloid, "cloid_source": "intent",
                           "intent_id": intent_id, "leg": leg, "attempt": attempt}
                if generation:
                    payload["generation"] = generation
                self._journal_write(call.kind, payload, client_order_id=cloid)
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
        """Before a risk-increasing id is sent: why it must not be (None when it may be sent).

        A result dict, and nothing is sent, when:

        * an earlier lost order of the same intent (for an order with no
          intent: any earlier lost order with none) could still land (L2);
        * the exchange already has an order with this intent id that rests or
          filled at all, a cancelled order with a partial fill included (only
          a new leg, a new id, may send its remainder);
        * the id already names any other order (a cloid names one order);
        * the lookup fails (a retry must never risk a second order).

        Time-based ids are not looked up.
        """
        base: Dict[str, Any] = {
            "requested_qty": requested_qty,
            "final_qty": attempt_qty,
            "attempt_count": len(attempted_qtys),
            "attempted_qtys": attempted_qtys,
            "cloid": cloid,
        }
        derived = getattr(self, "_intent_cloids", None)
        entry = derived.get(cloid) if isinstance(derived, dict) else None
        intent_id = str((entry or {}).get("intent_id", "") or "")
        blocking = self._pending_ambiguous_order(intent_id)
        if blocking is not None:
            pending_cloid, settle_ms = blocking
            return {
                **base,
                "exchange_result": {},
                "accepted": False,
                "ambiguous": True,
                "pending_ambiguous_cloid": pending_cloid,
                "pending_until_ms": settle_ms,
                "message": (
                    f"Order for {self.symbol} not sent: the earlier order {pending_cloid} "
                    f"({'of this intent' if intent_id else 'with no intent'}) lost its response and could still "
                    f"land until {settle_ms if settle_ms is not None else 'it is reconciled'}."
                ),
            }
        if entry is None:
            return None
        base["cloid_source"] = "intent"
        lookup = entry.pop("lookup", None)
        try:
            if isinstance(lookup, BaseException):
                raise lookup
            status = lookup if lookup is not None else self._query_order_status_by_cloid(cloid)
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
        kind, order_state, filled_qty, order = _order_record(status)
        if kind == "none":
            return None
        if kind == "dead_unfilled" or order is None:
            return {
                **base,
                "exchange_result": {"order_status": status},
                "accepted": False,
                "ambiguous": False,
                "duplicate_intent": True,
                "message": (
                    f"Order for {self.symbol} not sent: intent client order id {cloid} already names an order "
                    f"that ended {order_state or 'unfilled'}, and a client order id is never reused."
                ),
            }
        result: Dict[str, Any] = {
            **base,
            "exchange_result": {"order_status": status},
            "filled_qty": filled_qty,
            "partial_fill": self._is_partial_fill(attempt_qty, filled_qty),
            "accepted": True,
            "ambiguous": False,
            "duplicate_intent": True,
            "message": (
                f"An order with intent client order id {cloid} is already {order_state or 'known'} on the "
                f"exchange (filled {filled_qty:g}); it was not sent again."
            ),
        }
        if _dead_state(order_state):
            # Filled in part, then ended: the remainder is a new leg's order (a new id), never this one.
            result["remaining_qty"] = max(0.0, (safe_float(order.get("origSz"), 0.0) or 0.0) - filled_qty)
        oid = order.get("oid")
        if oid is not None:
            try:
                result["oid"] = int(oid)
            except (TypeError, ValueError):
                pass
        return result
