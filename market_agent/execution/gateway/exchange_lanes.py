"""Exchange call lanes and order spans (REL-07, OBS-02).

Every call the executor makes on the Hyperliquid SDK ``Exchange`` passes
through :class:`LaneLimitedExchange`, installed by the
:class:`GatedExchangeAttribute` descriptor on ``HyperliquidExecutor._exchange``
(so the executor's call sites stay as they are). Each action is classified:

* **protective**: ``cancel``, ``cancel_by_cloid``, ``bulk_cancel``,
  ``bulk_cancel_by_cloid``, ``schedule_cancel``, ``market_close``,
  ``modify_order``, ``bulk_modify_orders_new``, and ``order`` /
  ``bulk_orders`` whose every order is ``reduce_only``. This lane is never
  refused by the client limiter (see :mod:`market_agent.ops.rate_limit`).
* **order** (risk-increasing): ``market_open``, ``order`` without
  ``reduce_only``, ``update_leverage``, ``update_isolated_margin``, and any
  other signed action.

The request weight is Hyperliquid's documented ``1 + floor(batch / 40)``.
Each action is one ``order`` span (action, symbol, side, reduce_only, cloid,
lane, result status); arguments that carry keys or signatures are never read.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from market_agent.ops import rate_limit, tracing

PROTECTIVE_ACTIONS = frozenset({
    "cancel", "cancel_by_cloid", "bulk_cancel", "bulk_cancel_by_cloid", "schedule_cancel", "market_close",
    "modify_order", "bulk_modify_orders_new",
})
ORDER_ACTIONS = frozenset({"order", "bulk_orders"})
RISK_ACTIONS = frozenset({
    "market_open", "update_leverage", "update_isolated_margin", "usd_class_transfer", "usd_transfer",
    "spot_transfer", "withdraw_from_bridge", "vault_usd_transfer", "sub_account_transfer",
})
LIMITED_ACTIONS = PROTECTIVE_ACTIONS | ORDER_ACTIONS | RISK_ACTIONS


def _argument(args: Tuple[Any, ...], kwargs: Dict[str, Any], index: int, name: str) -> Any:
    if name in kwargs:
        return kwargs[name]
    return args[index] if len(args) > index else None


def _batch_length(value: Any) -> int:
    return len(value) if isinstance(value, (list, tuple)) else 1


def classify_action(action: str, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """``(lane, span attributes)`` for one SDK ``Exchange`` call."""
    attributes: Dict[str, Any] = {}
    weight = 1
    if action == "order":
        reduce_only = bool(_argument(args, kwargs, 5, "reduce_only"))
        is_buy = _argument(args, kwargs, 1, "is_buy")
        attributes = {"symbol": _argument(args, kwargs, 0, "name"), "reduce_only": reduce_only,
                      "side": None if is_buy is None else ("buy" if is_buy else "sell"),
                      "cloid": _argument(args, kwargs, 6, "cloid")}
        lane = rate_limit.PROTECTIVE if reduce_only else rate_limit.ORDER
    elif action == "bulk_orders":
        requests = _argument(args, kwargs, 0, "order_requests")
        items = list(requests) if isinstance(requests, (list, tuple)) else []
        reduce_only = bool(items) and all(isinstance(item, dict) and bool(item.get("reduce_only")) for item in items)
        weight = 1 + len(items) // 40
        first = items[0] if items and isinstance(items[0], dict) else {}
        attributes = {"symbol": first.get("coin"), "reduce_only": reduce_only, "batch": len(items)}
        lane = rate_limit.PROTECTIVE if reduce_only else rate_limit.ORDER
    elif action in PROTECTIVE_ACTIONS:
        lane = rate_limit.PROTECTIVE
        first_argument = args[0] if args else None
        if isinstance(first_argument, (list, tuple)):
            weight = 1 + _batch_length(first_argument) // 40
            attributes = {"batch": _batch_length(first_argument)}
        elif action in {"cancel", "cancel_by_cloid"}:
            attributes = {"symbol": _argument(args, kwargs, 0, "name")}
            if action == "cancel_by_cloid":
                attributes["cloid"] = _argument(args, kwargs, 1, "cloid")
        elif action == "market_close":
            attributes = {"symbol": _argument(args, kwargs, 0, "coin"), "reduce_only": True,
                          "cloid": _argument(args, kwargs, 4, "cloid")}
        elif action == "modify_order":
            reduce_only = bool(_argument(args, kwargs, 6, "reduce_only"))
            attributes = {"symbol": _argument(args, kwargs, 1, "name"), "reduce_only": reduce_only,
                          "cloid": _argument(args, kwargs, 7, "cloid")}
            lane = rate_limit.PROTECTIVE if reduce_only else rate_limit.ORDER
        if action == "bulk_modify_orders_new":
            modifies = first_argument if isinstance(first_argument, (list, tuple)) else []
            orders = [item.get("order") if isinstance(item, dict) else None for item in modifies]
            reduce_only = bool(orders) and all(isinstance(order, dict) and bool(order.get("reduce_only"))
                                               for order in orders)
            attributes["reduce_only"] = reduce_only
            lane = rate_limit.PROTECTIVE if reduce_only else rate_limit.ORDER
    else:
        lane = rate_limit.ORDER
        if action == "market_open":
            is_buy = _argument(args, kwargs, 1, "is_buy")
            attributes = {"symbol": _argument(args, kwargs, 0, "name"), "reduce_only": False,
                          "side": None if is_buy is None else ("buy" if is_buy else "sell"),
                          "cloid": _argument(args, kwargs, 5, "cloid")}
    attributes["weight"] = weight
    return lane, attributes


def result_status(result: Any) -> str:
    """``ok`` / ``err`` / ``unknown`` from an SDK response, without reading anything else."""
    if isinstance(result, dict):
        status = result.get("status")
        if isinstance(status, str) and status:
            return status[:32]
    return "unknown"


class _LimitedAction:
    """A callable stand-in for one SDK method; attribute access goes to the method (mocks stay inspectable)."""

    def __init__(self, name: str, method: Any) -> None:
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_method", method)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        name: str = object.__getattribute__(self, "_name")
        method = object.__getattribute__(self, "_method")
        lane, attributes = classify_action(name, args, kwargs)
        weight = int(attributes.pop("weight", 1) or 1)
        with tracing.order_span(name, lane=lane, symbol=attributes.pop("symbol", None),
                                side=attributes.pop("side", None), reduce_only=attributes.pop("reduce_only", None),
                                cloid=attributes.pop("cloid", None),
                                **{f"market_agent.order.{key}": value for key, value in attributes.items()}) as span:
            waited = rate_limit.acquire_exchange(lane, weight=weight, label=name)
            if waited > 0:
                span.set(**{"market_agent.rate_limit.waited_seconds": round(waited, 3)})
            result = method(*args, **kwargs)
            span.set_outcome(result_status(result))
            return result

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_method"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_method"), name, value)


class LaneLimitedExchange:
    """Delegating proxy around an SDK ``Exchange`` (or a test double)."""

    def __init__(self, inner: Any) -> None:
        object.__setattr__(self, "_inner", inner)

    @property
    def inner(self) -> Any:
        return object.__getattribute__(self, "_inner")

    def __getattr__(self, name: str) -> Any:
        value = getattr(object.__getattribute__(self, "_inner"), name)
        if name in LIMITED_ACTIONS and callable(value):
            return _LimitedAction(name, value)
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(object.__getattribute__(self, "_inner"), name, value)


class GatedExchangeAttribute:
    """Descriptor: whatever is assigned to the attribute is wrapped in :class:`LaneLimitedExchange`."""

    def __init__(self) -> None:
        self._slot = "_gated_exchange"

    def __set_name__(self, owner: type, name: str) -> None:
        self._slot = f"_gated_{name}"

    def __get__(self, instance: Any, owner: Optional[type] = None) -> Any:
        if instance is None:
            return self
        return instance.__dict__.get(self._slot)

    def __set__(self, instance: Any, value: Any) -> None:
        if value is not None and not isinstance(value, LaneLimitedExchange):
            value = LaneLimitedExchange(value)
        instance.__dict__[self._slot] = value
