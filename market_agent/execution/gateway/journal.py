"""Journal decoration: one ``requested`` entry before and one ``completed``/``error`` entry after
every executor call (SEC-06), plus the per-call client-order-id context."""

import contextvars
import functools
import logging
import uuid
from typing import Any, Callable, Dict, List, Optional, TypeVar, cast

from market_agent.execution import order_journal
from market_agent.execution.gateway.base import ExecutorBase
from market_agent.ops import structured_logging

_Method = TypeVar("_Method", bound=Callable[..., Any])
_journal_logger = logging.getLogger("market_agent.exchange.journal")
# Client order ids generated while a journaled executor call is running (SEC-06).
_journal_cloids: contextvars.ContextVar[Optional[List[str]]] = contextvars.ContextVar(
    "market_agent_journal_cloids", default=None
)


class _JournalCall:
    """One journaled executor call in progress (the innermost one is current).

    ``preallocated`` is the client order id named by the call's ``requested``
    entry; only an order this call places itself consumes it. Every further
    order (a qty-backoff retry, the open leg of a composite call) gets a fresh
    id that is journaled as a ``submitting`` entry before it is sent, so each
    journaled request names exactly the orders it places, and a nested call
    (``execute_position_target`` -> ``reduce_position``) never takes the outer
    call's id.
    """

    __slots__ = ("base", "kind", "preallocated", "preallocated_used")

    def __init__(self, kind: str, base: Dict[str, Any], preallocated: str = "") -> None:
        self.kind = kind
        self.base = base
        self.preallocated = preallocated
        self.preallocated_used = False


_journal_call: contextvars.ContextVar[Optional[_JournalCall]] = contextvars.ContextVar(
    "market_agent_journal_call", default=None
)
_JOURNAL_DROPPED_KEYS = frozenset({"position_before", "position_after", "actions"})
# Executor calls that place an exchange order with a client order id.
_JOURNAL_ORDER_KINDS = frozenset({"order", "close"})
# Bound on a journaled error message (after redaction).
_JOURNAL_ERROR_LIMIT = 300


def _journal_error(error: BaseException) -> Dict[str, str]:
    """The error's class and a bounded, redacted message for the order journal."""
    try:
        text = str(error)
    except Exception:
        text = ""
    return {
        "type": type(error).__name__,
        "message": structured_logging.redact_text(text)[:_JOURNAL_ERROR_LIMIT],
    }


def _journal_value(value: Any, depth: int = 0) -> Any:
    """A JSON-friendly summary of an executor argument or result for the journal."""
    if depth > 6:
        return str(value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            value = to_dict()
        except Exception:
            return str(value)
    if isinstance(value, dict):
        return {
            str(key): _journal_value(item, depth + 1)
            for key, item in value.items()
            if key not in _JOURNAL_DROPPED_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_journal_value(item, depth + 1) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def _carry_order_error(result: Dict[str, Any], attempt: Dict[str, Any]) -> None:
    """Copy a lost/failed order's bounded error detail onto the executor result."""
    for key in ("order_error", "lookup_error"):
        value = attempt.get(key)
        if isinstance(value, dict):
            result[key] = dict(value)


def _journaled(kind: str, *, preallocate: Optional[bool] = None) -> Callable[[_Method], _Method]:
    """Journal an executor call: one ``requested`` entry before, one ``completed``/``error`` after.

    Covers every return path (guard rejection, drill block, dry-run, exchange
    error), so the journal shows each intent, order, cancel and close whether
    or not it reached the exchange. Every entry of one call carries the same
    ``call_id``, which startup reconciliation pairs on.

    ``preallocate`` (default: order and close kinds) allocates the client order
    id of the call's own first order before the ``requested`` entry, so that
    entry names it. Composite calls whose orders may all be placed by nested
    journaled calls (``execute_position_target``) pass ``preallocate=False``:
    their own orders are journaled as ``submitting`` entries instead.
    """
    allocate = kind in _JOURNAL_ORDER_KINDS if preallocate is None else bool(preallocate)

    def decorate(method: _Method) -> _Method:
        @functools.wraps(method)
        def wrapper(self: ExecutorBase, *args: Any, **kwargs: Any) -> Any:
            parent = _journal_cloids.get()
            cloids: List[str] = []
            token = _journal_cloids.set(cloids)
            base = {
                "method": method.__name__,
                "symbol": str(getattr(self, "symbol", "") or ""),
                "mode": "live" if getattr(self, "enabled", False) else "dry_run",
                "call_id": uuid.uuid4().hex,
            }
            requested_cloid = self._allocate_cloid() if allocate else ""
            call_token = _journal_call.set(_JournalCall(kind, base, requested_cloid))
            requested = {**base, "phase": "requested", "request": _journal_value({"args": list(args), **kwargs})}
            if requested_cloid:
                requested["client_order_id"] = requested_cloid
            self._journal_write(kind, requested, client_order_id=requested_cloid)
            try:
                result = method(self, *args, **kwargs)
            except BaseException as exc:
                error = _journal_error(exc)
                self._journal_write(
                    kind,
                    {**base, "phase": "error", "error_type": error["type"], "error": error["message"],
                     "client_order_ids": list(cloids)},
                    client_order_id=cloids[-1] if cloids else requested_cloid,
                )
                raise
            finally:
                _journal_call.reset(call_token)
                _journal_cloids.reset(token)
                if parent is not None:
                    parent.extend(cloids)
            outcome = _journal_value(result) if isinstance(result, dict) else {"value": _journal_value(result)}
            client_order_id = ""
            if isinstance(result, dict):
                client_order_id = str(result.get("cloid", "") or "")
            if not client_order_id and cloids:
                client_order_id = cloids[-1]
            self._journal_write(
                kind,
                {**base, "phase": "completed", "client_order_ids": list(cloids), "outcome": outcome},
                client_order_id=client_order_id,
                exchange_response=_journal_value(result.get("actions")) if isinstance(result, dict) else None,
            )
            return result

        return cast(_Method, wrapper)

    return decorate


class JournalMixin(ExecutorBase):
    """Order-journal access for the executor."""

    def _get_order_journal(self) -> Optional[order_journal.OrderJournal]:
        journal: Optional[order_journal.OrderJournal] = getattr(self, "order_journal", None)
        if journal is not None:
            return journal
        return order_journal.default_journal()

    def _journal_write(
        self,
        kind: str,
        payload: Dict[str, Any],
        *,
        client_order_id: str = "",
        exchange_response: Any = None,
    ) -> bool:
        """Append one journal entry; never raises. False when a required entry was not written."""
        try:
            journal = self._get_order_journal()
            if journal is None:
                return not order_journal.journal_required()
            journal.append(
                kind,
                structured_logging.redact(payload),
                trace_id=structured_logging.get_trace_id(),
                client_order_id=client_order_id,
                exchange_response=structured_logging.redact(exchange_response),
            )
            return True
        except Exception as exc:
            _journal_logger.error("order journal write failed: %s", type(exc).__name__)
            return False
