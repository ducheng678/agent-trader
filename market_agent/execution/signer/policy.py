"""What the signer agrees to sign (SAFE-03).

The signer refuses anything it does not recognise. It knows exactly the
Hyperliquid L1 actions the gateway sends: ``order``, ``cancel``,
``cancelByCloid``, ``batchModify`` / ``modify``, ``updateLeverage``,
``updateIsolatedMargin`` and ``scheduleCancel``. Transfers, withdrawals,
agent approvals, vault and sub-account actions are never signed.

Every action is classified as *risk-increasing* or not:

- an order (or a modified order) that is not reduce-only increases risk;
- ``updateLeverage`` increases risk (it is only sent before an entry);
- ``updateIsolatedMargin`` with a negative amount (margin withdrawn) does;
- cancels, ``scheduleCancel``, reduce-only orders and margin top-ups do not.

Risk-increasing actions are refused while the halt file is set, when the
risk limits cannot be loaded, and when they break one of the stateless hard
caps the signer can check from the action alone: leverage, order notional,
position notional (an action can never exceed the position cap), the symbol
allowlist and a backstop on orders in risk-increasing signatures per minute.
An action carries at most one non-reduce-only order (grouped TP/SL legs must
be reduce-only), and notional is summed over the whole action. The notional
of an order is computed against a reference (mid) price the signer fetches
itself: ``max(limit, trigger, reference) * size`` for buys and
``max(trigger, reference) * size`` for sells, so a sell priced far below
the market cannot understate its exposure. Without a fresh reference price a
risk-increasing order is refused. The equity-based caps (position-to-equity,
daily loss, drawdown) need account state and stay with the gateway's
pre-trade guard. Risk-reducing actions are always signed, halted or not, so
exits and stops keep working.

Every signature is time-bound: ``expires_after`` (milliseconds) is required
and must lie within ``[now, now + HL_SIGNER_MAX_VALIDITY_SECONDS]`` (default
5 s) for a risk increase, or ``HL_SIGNER_EXIT_VALIDITY_SECONDS`` (default
60 s) otherwise. The signer signs exactly that value, so the exchange
rejects a signature posted late. Risk increases also carry the trader's
fencing token, checked against the lease in Redis (:mod:`.fencing`).

``scheduleCancel`` without a ``time`` removes the dead man's switch: it is
refused while halted, and in strict mode unless
``HL_SIGNER_ALLOW_DEADMAN_REMOVAL=true``.

The classifier is shared with the gateway's fencing check
(:mod:`market_agent.execution.lease`), so both agree on what an action does.
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional

from market_agent.execution.risk_guard import HaltSwitch, RiskLimits, halt_path_from_env
from market_agent.execution.signer.fencing import LeaseFenceCheck

ORDER_KEYS = frozenset({"a", "b", "p", "s", "r", "t", "c"})
LIMIT_TIFS = frozenset({"Alo", "Ioc", "Gtc"})
TPSL_KINDS = frozenset({"tp", "sl"})
GROUPINGS = frozenset({"na", "normalTpsl", "positionTpsl"})
KNOWN_ACTION_TYPES = frozenset({
    "order",
    "cancel",
    "cancelByCloid",
    "batchModify",
    "modify",
    "updateLeverage",
    "updateIsolatedMargin",
    "scheduleCancel",
})
# Default: up to 4 quantity back-off attempts plus the leverage update per entry.
DEFAULT_RATE_MULTIPLIER = 5
DEFAULT_MAX_NONCE_SKEW_MS = 60_000
DEFAULT_MAX_VALIDITY_SECONDS = 5.0
DEFAULT_EXIT_VALIDITY_SECONDS = 60.0


class ActionRefused(ValueError):
    """The action is malformed or outside what the signer will sign."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class OrderSummary:
    asset: int
    is_buy: bool
    price: float
    size: float
    reduce_only: bool
    trigger_price: float = 0.0

    @property
    def notional(self) -> float:
        """Notional at the order's own prices (informational; caps use :meth:`exposure`)."""
        return max(self.price, self.trigger_price) * self.size

    def exposure(self, reference_price: float) -> float:
        """Worst-case notional: a buy may fill up to its limit, a sell fills at the market or its trigger."""
        prices = [reference_price, self.trigger_price]
        if self.is_buy:
            prices.append(self.price)
        return max(prices) * self.size


@dataclass(frozen=True)
class ActionClass:
    """What an action does, as far as risk is concerned."""

    action_type: str
    risk_increasing: bool
    orders: tuple[OrderSummary, ...] = ()
    leverage: int = 0
    assets: tuple[int, ...] = ()
    removes_dead_mans_switch: bool = False

    @property
    def risk_orders(self) -> tuple[OrderSummary, ...]:
        return tuple(order for order in self.orders if not order.reduce_only)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "action_type": self.action_type,
            "risk_increasing": self.risk_increasing,
            "order_count": len(self.orders),
            "max_order_notional": max((order.notional for order in self.orders), default=0.0),
            "leverage": self.leverage,
            "assets": list(self.assets),
            "risk_order_count": len(self.risk_orders),
            "removes_dead_mans_switch": self.removes_dead_mans_switch,
        }


def _require_dict(value: Any, what: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise ActionRefused("malformed", f"{what} must be an object")
    return value


def _require_int(value: Any, what: str, *, minimum: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ActionRefused("malformed", f"{what} must be an integer")
    if minimum is not None and value < minimum:
        raise ActionRefused("malformed", f"{what} must be >= {minimum}")
    return value


def _require_bool(value: Any, what: str) -> bool:
    if not isinstance(value, bool):
        raise ActionRefused("malformed", f"{what} must be a boolean")
    return value


def _require_decimal(value: Any, what: str) -> float:
    if not isinstance(value, str) or not value or len(value) > 40:
        raise ActionRefused("malformed", f"{what} must be a decimal string")
    try:
        number = float(value)
    except ValueError:
        raise ActionRefused("malformed", f"{what} must be a decimal string") from None
    if not math.isfinite(number) or number <= 0.0:
        raise ActionRefused("malformed", f"{what} must be positive")
    return number


def _exact_keys(item: Mapping[str, Any], allowed: frozenset[str], required: frozenset[str], what: str) -> None:
    keys = set(item)
    unknown = keys - allowed
    if unknown:
        raise ActionRefused("malformed", f"{what} has unknown fields {sorted(unknown)}")
    missing = required - keys
    if missing:
        raise ActionRefused("malformed", f"{what} is missing fields {sorted(missing)}")


def _parse_order_wire(raw: Any, what: str) -> OrderSummary:
    wire = _require_dict(raw, what)
    _exact_keys(wire, ORDER_KEYS, frozenset({"a", "b", "p", "s", "r", "t"}), what)
    asset = _require_int(wire["a"], f"{what}.a", minimum=0)
    is_buy = _require_bool(wire["b"], f"{what}.b")
    price = _require_decimal(wire["p"], f"{what}.p")
    size = _require_decimal(wire["s"], f"{what}.s")
    reduce_only = _require_bool(wire["r"], f"{what}.r")
    if "c" in wire and not (isinstance(wire["c"], str) and wire["c"].startswith("0x") and len(wire["c"]) == 34):
        raise ActionRefused("malformed", f"{what}.c must be a 16-byte hex client order id")
    order_type = _require_dict(wire["t"], f"{what}.t")
    if set(order_type) == {"limit"}:
        limit = _require_dict(order_type["limit"], f"{what}.t.limit")
        _exact_keys(limit, frozenset({"tif"}), frozenset({"tif"}), f"{what}.t.limit")
        if limit["tif"] not in LIMIT_TIFS:
            raise ActionRefused("malformed", f"{what}.t.limit.tif must be one of {sorted(LIMIT_TIFS)}")
        trigger_price = 0.0
    elif set(order_type) == {"trigger"}:
        trigger = _require_dict(order_type["trigger"], f"{what}.t.trigger")
        _exact_keys(trigger, frozenset({"isMarket", "triggerPx", "tpsl"}),
                    frozenset({"isMarket", "triggerPx", "tpsl"}), f"{what}.t.trigger")
        _require_bool(trigger["isMarket"], f"{what}.t.trigger.isMarket")
        trigger_price = _require_decimal(trigger["triggerPx"], f"{what}.t.trigger.triggerPx")
        if trigger["tpsl"] not in TPSL_KINDS:
            raise ActionRefused("malformed", f"{what}.t.trigger.tpsl must be tp or sl")
    else:
        raise ActionRefused("malformed", f"{what}.t must be a limit or a trigger order type")
    return OrderSummary(asset, is_buy, price, size, reduce_only, trigger_price)


def classify_action(action: Any) -> ActionClass:
    """Validate ``action`` strictly and say whether it increases risk. Raises :class:`ActionRefused`."""
    body = _require_dict(action, "action")
    action_type = body.get("type")
    if action_type not in KNOWN_ACTION_TYPES:
        raise ActionRefused("action_type_not_allowed", f"action type {action_type!r} is not signed by this signer")
    if action_type == "order":
        _exact_keys(body, frozenset({"type", "orders", "grouping"}), frozenset({"type", "orders", "grouping"}), "order action")
        if body["grouping"] not in GROUPINGS:
            raise ActionRefused("malformed", "order action grouping is not recognised")
        raw_orders = body["orders"]
        if not isinstance(raw_orders, list) or not raw_orders or len(raw_orders) > 50:
            raise ActionRefused("malformed", "order action needs 1-50 orders")
        orders = tuple(_parse_order_wire(item, f"orders[{index}]") for index, item in enumerate(raw_orders))
        return ActionClass("order", any(not order.reduce_only for order in orders), orders,
                           assets=tuple(order.asset for order in orders))
    if action_type in {"batchModify", "modify"}:
        if action_type == "batchModify":
            _exact_keys(body, frozenset({"type", "modifies"}), frozenset({"type", "modifies"}), "batchModify action")
            raw_modifies = body["modifies"]
            if not isinstance(raw_modifies, list) or not raw_modifies or len(raw_modifies) > 50:
                raise ActionRefused("malformed", "batchModify needs 1-50 modifies")
        else:
            _exact_keys(body, frozenset({"type", "oid", "order"}), frozenset({"type", "oid", "order"}), "modify action")
            raw_modifies = [{"oid": body["oid"], "order": body["order"]}]
        orders_list: List[OrderSummary] = []
        for index, raw in enumerate(raw_modifies):
            modify = _require_dict(raw, f"modifies[{index}]")
            _exact_keys(modify, frozenset({"oid", "order"}), frozenset({"oid", "order"}), f"modifies[{index}]")
            oid = modify["oid"]
            if not ((isinstance(oid, int) and not isinstance(oid, bool) and oid >= 0) or isinstance(oid, str)):
                raise ActionRefused("malformed", f"modifies[{index}].oid must be an order id or a client order id")
            orders_list.append(_parse_order_wire(modify["order"], f"modifies[{index}].order"))
        orders = tuple(orders_list)
        return ActionClass(action_type, any(not order.reduce_only for order in orders), orders,
                           assets=tuple(order.asset for order in orders))
    if action_type == "cancel":
        _exact_keys(body, frozenset({"type", "cancels"}), frozenset({"type", "cancels"}), "cancel action")
        cancels = body["cancels"]
        if not isinstance(cancels, list) or not cancels or len(cancels) > 100:
            raise ActionRefused("malformed", "cancel action needs 1-100 cancels")
        assets = []
        for index, raw in enumerate(cancels):
            item = _require_dict(raw, f"cancels[{index}]")
            _exact_keys(item, frozenset({"a", "o"}), frozenset({"a", "o"}), f"cancels[{index}]")
            assets.append(_require_int(item["a"], f"cancels[{index}].a", minimum=0))
            _require_int(item["o"], f"cancels[{index}].o", minimum=0)
        return ActionClass("cancel", False, assets=tuple(assets))
    if action_type == "cancelByCloid":
        _exact_keys(body, frozenset({"type", "cancels"}), frozenset({"type", "cancels"}), "cancelByCloid action")
        cancels = body["cancels"]
        if not isinstance(cancels, list) or not cancels or len(cancels) > 100:
            raise ActionRefused("malformed", "cancelByCloid action needs 1-100 cancels")
        assets = []
        for index, raw in enumerate(cancels):
            item = _require_dict(raw, f"cancels[{index}]")
            _exact_keys(item, frozenset({"asset", "cloid"}), frozenset({"asset", "cloid"}), f"cancels[{index}]")
            assets.append(_require_int(item["asset"], f"cancels[{index}].asset", minimum=0))
            if not isinstance(item["cloid"], str):
                raise ActionRefused("malformed", f"cancels[{index}].cloid must be a string")
        return ActionClass("cancelByCloid", False, assets=tuple(assets))
    if action_type == "updateLeverage":
        _exact_keys(body, frozenset({"type", "asset", "isCross", "leverage"}),
                    frozenset({"type", "asset", "isCross", "leverage"}), "updateLeverage action")
        asset = _require_int(body["asset"], "updateLeverage.asset", minimum=0)
        _require_bool(body["isCross"], "updateLeverage.isCross")
        leverage = _require_int(body["leverage"], "updateLeverage.leverage", minimum=1)
        return ActionClass("updateLeverage", True, leverage=leverage, assets=(asset,))
    if action_type == "updateIsolatedMargin":
        _exact_keys(body, frozenset({"type", "asset", "isBuy", "ntli"}),
                    frozenset({"type", "asset", "isBuy", "ntli"}), "updateIsolatedMargin action")
        asset = _require_int(body["asset"], "updateIsolatedMargin.asset", minimum=0)
        _require_bool(body["isBuy"], "updateIsolatedMargin.isBuy")
        amount = _require_int(body["ntli"], "updateIsolatedMargin.ntli")
        # Adding margin protects a position; withdrawing it raises its risk.
        return ActionClass("updateIsolatedMargin", amount <= 0, assets=(asset,))
    # scheduleCancel: the dead man's switch only ever cancels.
    _exact_keys(body, frozenset({"type", "time"}), frozenset({"type"}), "scheduleCancel action")
    if "time" in body:
        _require_int(body["time"], "scheduleCancel.time", minimum=0)
    return ActionClass("scheduleCancel", False, removes_dead_mans_switch="time" not in body)


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    code: str
    message: str
    classification: Optional[ActionClass] = None
    risk_notional: Optional[float] = None

    def as_dict(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"allowed": self.allowed, "code": self.code, "message": self.message}
        if self.classification is not None:
            payload["action"] = self.classification.as_dict()
        if self.risk_notional is not None:
            payload["risk_notional"] = round(self.risk_notional, 6)
        return payload


def _truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class SignerPolicy:
    """The signer's own checks; independent of the trading process."""

    limits: Optional[RiskLimits]
    limits_error: str = ""
    halt_switch: HaltSwitch = field(default_factory=lambda: HaltSwitch(halt_path_from_env()))
    is_mainnet: bool = True
    asset_names: Mapping[int, str] = field(default_factory=dict)
    rate_multiplier: int = DEFAULT_RATE_MULTIPLIER
    max_nonce_skew_ms: int = DEFAULT_MAX_NONCE_SKEW_MS
    # Asset id -> fresh reference (mid) price or None; None here refuses every risk-increasing order.
    reference_price: Optional[Callable[[int], Optional[float]]] = None
    # The lease check; None when no trader lease is configured.
    lease_check: Optional[LeaseFenceCheck] = None
    max_validity_ms: int = int(DEFAULT_MAX_VALIDITY_SECONDS * 1000)
    exit_validity_ms: int = int(DEFAULT_EXIT_VALIDITY_SECONDS * 1000)
    strict: bool = False
    allow_dead_mans_switch_removal: bool = False
    clock: Callable[[], float] = time.time
    _risk_times: List[float] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, *,
                 asset_names: Optional[Mapping[int, str]] = None,
                 reference_price: Optional[Callable[[int], Optional[float]]] = None,
                 lease_check: Optional[LeaseFenceCheck] = None) -> "SignerPolicy":
        """Limits from the signer's own environment (read-only use of the risk guard's loader)."""
        from market_agent.execution.risk_guard import require_explicit_network
        from market_agent.security.environment import is_strict

        source = os.environ if env is None else env
        network = require_explicit_network(source)
        limits: Optional[RiskLimits]
        try:
            limits = RiskLimits.from_env(source)
            error = ""
        except Exception as exc:
            limits, error = None, f"{type(exc).__name__}: {exc}"[:300]
        multiplier = int(str(source.get("HL_SIGNER_RATE_MULTIPLIER", "") or DEFAULT_RATE_MULTIPLIER))
        skew = int(str(source.get("HL_SIGNER_MAX_NONCE_SKEW_MS", "") or DEFAULT_MAX_NONCE_SKEW_MS))
        validity = float(str(source.get("HL_SIGNER_MAX_VALIDITY_SECONDS", "") or DEFAULT_MAX_VALIDITY_SECONDS))
        exit_validity = float(str(source.get("HL_SIGNER_EXIT_VALIDITY_SECONDS", "") or DEFAULT_EXIT_VALIDITY_SECONDS))
        if not (math.isfinite(validity) and 0.5 <= validity <= 60.0):
            raise RuntimeError("HL_SIGNER_MAX_VALIDITY_SECONDS must be between 0.5 and 60")
        if not (math.isfinite(exit_validity) and validity <= exit_validity <= 600.0):
            raise RuntimeError("HL_SIGNER_EXIT_VALIDITY_SECONDS must be between HL_SIGNER_MAX_VALIDITY_SECONDS and 600")
        return cls(
            limits=limits,
            limits_error=error,
            halt_switch=HaltSwitch(halt_path_from_env(source)),
            is_mainnet=network == "mainnet",
            asset_names=dict(asset_names or {}),
            rate_multiplier=max(1, multiplier),
            max_nonce_skew_ms=max(1_000, skew),
            reference_price=reference_price,
            lease_check=lease_check,
            max_validity_ms=int(validity * 1000),
            exit_validity_ms=int(exit_validity * 1000),
            strict=is_strict(source),
            allow_dead_mans_switch_removal=_truthy(source.get("HL_SIGNER_ALLOW_DEADMAN_REMOVAL")),
        )

    def _refuse(self, code: str, message: str, classification: Optional[ActionClass] = None,
                risk_notional: Optional[float] = None) -> PolicyDecision:
        return PolicyDecision(False, code, message, classification, risk_notional)

    def check(
        self,
        action: Any,
        *,
        vault_address: Any,
        nonce: Any,
        expires_after: Any,
        is_mainnet: Any,
        fencing_token: Any = None,
    ) -> PolicyDecision:
        """Decide whether to sign. Never raises."""
        try:
            classification = classify_action(action)
        except ActionRefused as exc:
            return self._refuse(exc.code, str(exc))
        if vault_address is not None:
            return self._refuse("vault_not_allowed", "the signer does not sign for vaults or sub-accounts", classification)
        if not isinstance(is_mainnet, bool) or is_mainnet != self.is_mainnet:
            return self._refuse("network_mismatch", "the action is for another network than the signer's HYPERLIQUID_NETWORK",
                                classification)
        if isinstance(nonce, bool) or not isinstance(nonce, int):
            return self._refuse("malformed", "nonce must be an integer (milliseconds)", classification)
        now_ms = int(self.clock() * 1000)
        if abs(now_ms - nonce) > self.max_nonce_skew_ms:
            return self._refuse("nonce_out_of_window", "the nonce is too far from the signer's clock", classification)
        risk_increasing = classification.risk_increasing
        if expires_after is None:
            return self._refuse("expiry_required", "expiresAfter is required: the signer signs only time-bound actions",
                                classification)
        if isinstance(expires_after, bool) or not isinstance(expires_after, int):
            return self._refuse("malformed", "expiresAfter must be an integer (milliseconds)", classification)
        window_ms = self.max_validity_ms if risk_increasing else self.exit_validity_ms
        if expires_after < now_ms or expires_after > now_ms + window_ms:
            return self._refuse("expiry_out_of_window",
                                f"expiresAfter must lie within {window_ms} ms from the signer's clock", classification)
        if classification.removes_dead_mans_switch:
            refusal = self._check_dead_mans_switch_removal(classification)
            if refusal is not None:
                return refusal
        if self.lease_check is not None:
            fence = self.lease_check.refusal(fencing_token, risk_increasing=risk_increasing)
            if fence is not None:
                return self._refuse(fence.code, fence.message, classification)
        if not risk_increasing:
            return PolicyDecision(True, "risk_reducing", "risk-reducing action", classification)
        return self._check_risk_increase(classification)

    def _check_dead_mans_switch_removal(self, classification: ActionClass) -> Optional[PolicyDecision]:
        halt = self.halt_switch.status()
        if halt.get("halted"):
            return self._refuse("deadman_removal_halted",
                                "removing the dead man's switch is refused while trading is halted", classification)
        if self.strict and not self.allow_dead_mans_switch_removal:
            return self._refuse("deadman_removal_not_allowed",
                                "removing the dead man's switch needs HL_SIGNER_ALLOW_DEADMAN_REMOVAL=true in strict mode",
                                classification)
        return None

    def _check_risk_increase(self, classification: ActionClass) -> PolicyDecision:
        halt = self.halt_switch.status()
        if halt.get("halted"):
            return self._refuse("trading_halted", f"Trading halted: {halt.get('reason', 'unspecified')}", classification)
        limits = self.limits
        if limits is None:
            return self._refuse("policy_unavailable", f"risk limits unavailable: {self.limits_error}", classification)
        for asset in classification.assets:
            # An asset the signer cannot name is refused whether or not an
            # allowlist is configured (asset names failed to load at start).
            name = str(self.asset_names.get(asset, "") or "").strip().upper()
            if not name:
                return self._refuse("symbol_unknown", f"asset {asset} is not known to the signer", classification)
            if limits.symbol_allowlist and name not in limits.symbol_allowlist:
                return self._refuse("symbol_not_allowed", f"{name} is not in the symbol allowlist", classification)
        if limits.max_leverage > 0 and classification.leverage > limits.max_leverage:
            return self._refuse("leverage_limit", f"Leverage {classification.leverage} exceeds cap {limits.max_leverage}.",
                                classification)
        risk_orders = classification.risk_orders
        if len(risk_orders) > 1:
            return self._refuse("multiple_risk_orders",
                                f"{len(risk_orders)} non-reduce-only orders in one action; the signer signs at most one",
                                classification)
        total = 0.0
        for order in risk_orders:
            reference = self._reference(order.asset)
            if reference is None:
                return self._refuse("reference_price_unavailable",
                                    f"no fresh reference price for asset {order.asset}; risk increases are refused",
                                    classification)
            total += order.exposure(reference)
        if limits.max_order_notional_usd > 0 and total > limits.max_order_notional_usd:
            return self._refuse("order_notional_limit",
                                f"Order notional {total:.2f} exceeds cap {limits.max_order_notional_usd:.2f}.",
                                classification, total)
        if limits.max_position_notional_usd > 0 and total > limits.max_position_notional_usd:
            return self._refuse("position_notional_limit",
                                f"Order notional {total:.2f} exceeds the position cap "
                                f"{limits.max_position_notional_usd:.2f}.", classification, total)
        if limits.max_risk_orders_per_minute > 0:
            cap = limits.max_risk_orders_per_minute * self.rate_multiplier
            weight = max(1, len(classification.orders))
            with self._lock:
                now = self.clock()
                self._risk_times = [stamp for stamp in self._risk_times if now - stamp < 60.0]
                if len(self._risk_times) + weight > cap:
                    return self._refuse("signature_rate_limit",
                                        f"More than {cap} orders in risk-increasing signatures in 60 s.",
                                        classification, total)
                self._risk_times.extend([now] * weight)
        return PolicyDecision(True, "allowed", "risk-increasing action within the signer's caps", classification,
                              total if risk_orders else None)

    def _reference(self, asset: int) -> Optional[float]:
        source = self.reference_price
        if source is None:
            return None
        try:
            price = source(asset)
        except Exception:
            return None
        if price is None or isinstance(price, bool):
            return None
        try:
            number = float(price)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) and number > 0.0 else None


def require_allowlist_assets(env: Optional[Mapping[str, str]] = None) -> bool:
    """True when the signer must resolve asset ids (a symbol allowlist is configured)."""
    try:
        limits = RiskLimits.from_env(env)
    except Exception:
        return False
    return bool(limits.symbol_allowlist)


__all__ = [
    "KNOWN_ACTION_TYPES",
    "ActionClass",
    "ActionRefused",
    "OrderSummary",
    "PolicyDecision",
    "SignerPolicy",
    "classify_action",
    "require_allowlist_assets",
]
