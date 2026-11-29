"""HyperliquidExecutor: order placement, cancel and modify primitives (the only code that signs)."""

import os
import time
from typing import Any, Dict, List, Optional, cast

from market_agent.execution.gateway.exchange_lanes import GatedExchangeAttribute
from market_agent.execution.gateway.guards import PreTradeGuardMixin
from market_agent.execution.gateway.idempotency import IdempotencyMixin
from market_agent.execution.gateway.journal import (
    JournalMixin,
    _carry_order_error,
    _journal_value,
    _journaled,
)
from market_agent.execution.gateway.position_target import PositionTargetMixin
from market_agent.execution.gateway.reconciliation import StartupReconcileMixin
from market_agent.execution.gateway.rest_reader import HyperliquidRestReader
from market_agent.execution.gateway.sizing import SizingMixin
from market_agent.execution.key_custody import load_signing_key
from market_agent.execution.risk_guard import (
    PreTradeGuard,
    require_explicit_network,
    verify_signer_is_not_account,
)
from market_agent.ops import rate_limit
from market_agent.positions import snapshot_has_open_position
from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import safe_float


class HyperliquidExecutor(
    PositionTargetMixin,
    StartupReconcileMixin,
    PreTradeGuardMixin,
    IdempotencyMixin,
    JournalMixin,
    SizingMixin,
):
    # REL-07/OBS-02: every SDK Exchange call goes through its rate-limit lane
    # (exits, stops and cancels on the protective lane) and one order span.
    _exchange = GatedExchangeAttribute()

    def __init__(self, reader: HyperliquidRestReader, symbol: str):
        self.reader = reader
        self.symbol = canonicalize_execution_symbol(symbol)
        self.enabled = os.getenv("ENABLE_LIVE_TRADING", "false").lower() == "true"
        self.slippage = float(os.getenv("HYPERLIQUID_SLIPPAGE", "0.01"))
        self._exchange = None
        self._wallet = None
        self._risk_order_nonce = 0
        # Built lazily, on the first risk increase: the guard loads the security
        # policy, and a policy that refuses to load must never stop this
        # executor from cancelling, reducing, closing or flattening.
        self.risk_guard: Optional[PreTradeGuard] = None
        if self.enabled:
            # Trader start: resolve what a previous run left in flight before trading.
            self.reconcile_on_startup()

    def _ensure_exchange(self) -> None:
        if self._exchange is not None:
            return
        # SAFE-03: HL_SIGNER=remote never reads a key in this process; the
        # signer daemon signs. local (development default) loads it here.
        from market_agent.execution import lease
        from market_agent.execution.signer.client import RemoteSigner, gateway_exchange_class, signer_mode

        remote = signer_mode() == "remote"
        secret_key = None if remote else load_signing_key()
        try:
            import eth_account
            gateway_exchange = gateway_exchange_class()
        except ImportError as exc:
            raise RuntimeError(
                "Missing live-trading dependencies. Install: pip install hyperliquid-python-sdk eth-account"
            ) from exc
        require_explicit_network()
        self._wallet = RemoteSigner.from_env() if remote else eth_account.Account.from_key(secret_key)
        verify_signer_is_not_account(self._wallet.address, self.reader.account_address)
        exchange_kwargs = {"account_address": self.reader.account_address}
        if hasattr(self.reader, "get_meta"):
            exchange_kwargs["meta"] = self.reader.get_meta()
        if hasattr(self.reader, "get_safe_spot_meta"):
            exchange_kwargs["spot_meta"] = self.reader.get_safe_spot_meta()
        if hasattr(self.reader, "list_perp_dex_names"):
            exchange_kwargs["perp_dexs"] = [""] + list(self.reader.list_perp_dex_names())  # noqa: RUF005 (kept verbatim from exchange.py)
        # The SDK default is no timeout at all, which can hang the trading
        # loop indefinitely on a stalled connection.
        exchange_kwargs["timeout"] = max(1.0, float(os.getenv("HYPERLIQUID_EXCHANGE_TIMEOUT_SECONDS", "10") or 10.0))
        # SAFE-07: every signed action passes the lease fencing check first.
        self._exchange = gateway_exchange(self._wallet, self.reader.base, action_check=lease.check_action, **exchange_kwargs)

    def _market_open_with_qty_backoff(self, *, is_buy: bool, qty: float) -> Dict[str, Any]:
        requested_qty = self._round_size_to_precision(qty)
        attempt_qty = requested_qty
        attempted_qtys: List[float] = []
        last_exchange_result: Dict[str, Any] = {}
        max_attempts = 4
        for _ in range(max_attempts):
            if attempt_qty <= 0:
                break
            attempted_qtys.append(attempt_qty)
            cloid = self._next_risk_order_cloid(intent_attempt=len(attempted_qtys) - 1)
            # A retried intent reuses its client order id: never place it twice.
            existing = self._existing_intent_order(
                cloid=cloid, requested_qty=requested_qty, attempt_qty=attempt_qty, attempted_qtys=attempted_qtys
            )
            if existing is not None:
                return existing
            try:
                exchange_result = self._exchange.market_open(
                    self.symbol, is_buy, attempt_qty, None, self.slippage, cloid=self._cloid_object(cloid)
                )
            except Exception as exc:
                # The order may or may not have reached the exchange. Never
                # resend blindly: look it up by its client order id.
                return self._resolve_ambiguous_market_open(
                    cloid=cloid,
                    error=exc,
                    requested_qty=requested_qty,
                    attempt_qty=attempt_qty,
                    attempted_qtys=attempted_qtys,
                )
            last_exchange_result = exchange_result
            if not self._result_has_exchange_error(exchange_result):
                filled_qty = self._filled_qty_from_exchange_result(exchange_result)
                partial_fill = self._is_partial_fill(attempt_qty, filled_qty)
                message = ""
                if partial_fill:
                    message = f"Market order partially filled: filled {filled_qty:g} / requested {attempt_qty:g} {self.symbol}."
                return {
                    "exchange_result": exchange_result,
                    "requested_qty": requested_qty,
                    "final_qty": attempt_qty,
                    "filled_qty": filled_qty,
                    "partial_fill": partial_fill,
                    "attempt_count": len(attempted_qtys),
                    "attempted_qtys": attempted_qtys,
                    "accepted": True,
                    "message": message,
                }
            if self._payload_contains_text(
                exchange_result,
                ("mintradentlrejected", "minimum trade", "min trade", "minimum notional"),
            ):
                return {
                    "exchange_result": exchange_result,
                    "requested_qty": requested_qty,
                    "final_qty": attempt_qty,
                    "attempt_count": len(attempted_qtys),
                    "attempted_qtys": attempted_qtys,
                    "accepted": False,
                    "message": "Exchange rejected market_open: below minimum trade notional.",
                }
            if self._payload_contains_text(
                exchange_result,
                ("perpmarginrejected", "insufficient margin", "not enough margin", "margin rejected"),
            ):
                return {
                    "exchange_result": exchange_result,
                    "requested_qty": requested_qty,
                    "final_qty": attempt_qty,
                    "attempt_count": len(attempted_qtys),
                    "attempted_qtys": attempted_qtys,
                    "accepted": False,
                    "message": "Exchange rejected market_open: insufficient margin.",
                }
            next_qty = self._round_size_to_precision(attempt_qty * 0.99)
            if next_qty <= 0 or next_qty >= attempt_qty:
                break
            attempt_qty = next_qty
        return {
            "exchange_result": last_exchange_result,
            "requested_qty": requested_qty,
            "final_qty": attempt_qty,
            "attempt_count": len(attempted_qtys),
            "attempted_qtys": attempted_qtys,
            "accepted": False,
            "message": "Exchange rejected market_open after qty backoff retries.",
        }

    def _entry_limit_with_qty_backoff(
        self, *, is_buy: bool, qty: float, limit_price: float, first_cloid: str = ""
    ) -> Dict[str, Any]:
        from hyperliquid.utils.types import Cloid

        requested_qty = self._round_size_to_precision(qty)
        attempt_qty = requested_qty
        attempted_qtys: List[float] = []
        last_exchange_result: Dict[str, Any] = {}
        order_type = {"limit": {"tif": "Gtc"}}
        max_attempts = 4
        for _ in range(max_attempts):
            if attempt_qty <= 0:
                break
            attempted_qtys.append(attempt_qty)
            # The first attempt sends the id the caller already reported (and
            # the ``requested`` entry named); each retry gets its own.
            cloid_raw, first_cloid = (
                first_cloid or self._next_risk_order_cloid(intent_attempt=len(attempted_qtys) - 1)
            ), ""
            existing = self._existing_intent_order(
                cloid=cloid_raw, requested_qty=requested_qty, attempt_qty=attempt_qty, attempted_qtys=attempted_qtys
            )
            if existing is not None:
                return existing
            exchange_result = self._exchange.order(
                self.symbol,
                is_buy,
                attempt_qty,
                limit_price,
                order_type,
                reduce_only=False,
                cloid=Cloid.from_str(cloid_raw),
            )
            last_exchange_result = exchange_result
            if not self._result_has_exchange_error(exchange_result):
                result = {
                    "exchange_result": exchange_result,
                    "requested_qty": requested_qty,
                    "final_qty": attempt_qty,
                    "attempt_count": len(attempted_qtys),
                    "attempted_qtys": attempted_qtys,
                    "accepted": True,
                    "cloid": cloid_raw,
                }
                try:
                    statuses = (((exchange_result or {}).get("response") or {}).get("data") or {}).get("statuses") or []
                    first_status = statuses[0] if statuses else {}
                    resting = first_status.get("resting") if isinstance(first_status, dict) else {}
                    if isinstance(resting, dict):
                        oid_value = resting.get("oid")
                        if oid_value is not None:
                            result["oid"] = int(oid_value)
                        resting_cloid = str(resting.get("cloid", "") or "").strip()
                        if resting_cloid:
                            result["cloid"] = resting_cloid
                except Exception:  # noqa: S110 (best effort, kept from exchange.py)
                    pass
                return result
            next_qty = self._round_size_to_precision(attempt_qty * 0.99)
            if next_qty <= 0 or next_qty >= attempt_qty:
                break
            attempt_qty = next_qty
        return {
            "exchange_result": last_exchange_result,
            "requested_qty": requested_qty,
            "final_qty": attempt_qty,
            "attempt_count": len(attempted_qtys),
            "attempted_qtys": attempted_qtys,
            "accepted": False,
            "message": "Exchange rejected entry limit order after qty backoff retries.",
        }

    @_journaled("order")
    def place_market_order(
        self,
        *,
        side: str,
        notional_usd: float,
        requested_leverage: int,
        reason: str,
        plan_name: Optional[str] = None,
        position_before: Optional[dict] = None,
        execution_mid_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        snapshot = position_before if isinstance(position_before, dict) else self.reader.get_position_snapshot(self.symbol)
        result = self._position_result(snapshot, plan_name, reason)
        side = str(side or "").strip().lower()
        requested_notional_usd = max(0.0, float(notional_usd or 0.0))
        result.update(
            {
                "target_side": side,
                "order_notional_usd": requested_notional_usd,
                "requested_leverage": int(requested_leverage or 0),
            }
        )
        if side not in {"long", "short"}:
            result["message"] = f"Unsupported target side for market order: {side or '<empty>'}."
            result["accepted"] = False
            return result
        if requested_notional_usd <= 0:
            result["message"] = "Market order skipped due to non-positive order notional."
            result["accepted"] = False
            return result
        mid = safe_float(execution_mid_price, None)
        if mid is not None and mid > 0:
            result["mid_source"] = "execution_context"
        else:
            mid = self.reader.get_mid_price(self.symbol)
            result["mid_source"] = "fresh_mid_price"
        result["mid"] = mid
        if mid is None or mid <= 0:
            result["message"] = "Could not fetch valid mid price; skipped market order."
            result["accepted"] = False
            return result
        if not self._guard_risk_increase(
            result,
            snapshot=snapshot,
            side=side,
            order_notional_usd=requested_notional_usd,
            requested_leverage=int(requested_leverage or 0),
            entry_price=mid,
        ):
            return result
        leverage_update = self.apply_requested_leverage(int(requested_leverage or 0))
        if leverage_update:
            result["leverage_update"] = leverage_update
        qty = self.usd_to_size(requested_notional_usd, mid)
        result["requested_qty"] = qty
        result["open_qty"] = qty
        if qty <= 0:
            result["message"] = "Market order size rounded to 0 after precision handling; skipped."
            result["accepted"] = False
            return result
        if not self.enabled:
            result["message"] = "ENABLE_LIVE_TRADING=false, so market order is dry-run only."
            return result
        self._ensure_exchange()
        is_buy = side == "long"
        order_started = time.monotonic()
        open_attempt = self._market_open_with_qty_backoff(is_buy=is_buy, qty=qty)
        exchange_result = open_attempt.get("exchange_result", {})
        final_qty = float(open_attempt.get("final_qty", qty) or 0.0)
        filled_qty = float(open_attempt.get("filled_qty", 0.0) or 0.0)
        result["requested_qty"] = float(open_attempt.get("requested_qty", qty) or 0.0)
        result["open_qty"] = final_qty
        result["filled_qty"] = filled_qty
        result["partial_fill"] = bool(open_attempt.get("partial_fill", False))
        if filled_qty > 0.0 and mid and mid > 0:
            result["filled_notional_usd"] = filled_qty * float(mid)
        result["attempt_count"] = int(open_attempt.get("attempt_count", 0) or 0)
        result["attempted_qtys"] = [float(item or 0.0) for item in list(open_attempt.get("attempted_qtys", []) or [])]
        result["accepted"] = bool(open_attempt.get("accepted", False))
        _carry_order_error(result, open_attempt)
        result["actions"].append(
            {
                "market_open": exchange_result,
                "symbol": self.symbol,
                "is_buy": is_buy,
                "qty": final_qty,
                "requested_qty": result["requested_qty"],
                "filled_qty": filled_qty,
                "attempt_count": result["attempt_count"],
                "attempted_qtys": result["attempted_qtys"],
                "mid": mid,
            }
        )
        self._record_exchange_order("market", self._order_outcome(open_attempt), order_started)
        if result["accepted"]:
            result["message"] = str(open_attempt.get("message", "") or "Placed market order.")
        else:
            result["message"] = str(open_attempt.get("message", "") or "Exchange rejected market order.")
        return result

    @_journaled("order")
    def place_entry_limit_order(
        self,
        *,
        side: str,
        notional_usd: float,
        requested_leverage: int,
        limit_price: float,
        reason: str,
        plan_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        snapshot = self.reader.get_position_snapshot(self.symbol)
        result = self._position_result(snapshot, plan_name, reason)
        side = str(side or "").strip().lower()
        rounded_limit_price = self._round_price_to_wire_precision(limit_price)
        requested_notional_usd = max(0.0, float(notional_usd or 0.0))
        result.update(
            {
                "target_side": side,
                "target_notional_usd": requested_notional_usd,
                "requested_leverage": int(requested_leverage or 0),
                "requested_limit_price": float(limit_price or 0.0),
                "limit_price": rounded_limit_price,
            }
        )
        if side not in {"long", "short"}:
            result["message"] = f"Unsupported target side for entry limit order: {side or '<empty>'}."
            result["accepted"] = False
            result["entry_order_pending"] = False
            return result
        if requested_notional_usd <= 0 or rounded_limit_price <= 0:
            result["message"] = "Entry limit order skipped due to non-positive target notional or limit price."
            result["accepted"] = False
            result["entry_order_pending"] = False
            return result
        if not self._guard_risk_increase(
            result,
            snapshot=snapshot,
            side=side,
            order_notional_usd=requested_notional_usd,
            requested_leverage=int(requested_leverage or 0),
            entry_price=rounded_limit_price,
        ):
            result["entry_order_pending"] = False
            return result
        leverage_update = self.apply_requested_leverage(int(requested_leverage or 0))
        if leverage_update:
            result["leverage_update"] = leverage_update
        qty = self.usd_to_size(requested_notional_usd, rounded_limit_price)
        result["requested_qty"] = qty
        result["open_qty"] = qty
        if qty <= 0:
            result["message"] = "Entry limit size rounded to 0 after precision handling; skipped."
            result["accepted"] = False
            result["entry_order_pending"] = False
            return result
        cloid_raw = self._next_risk_order_cloid(intent_attempt=0)
        result["cloid"] = cloid_raw
        if not self.enabled:
            result["message"] = "ENABLE_LIVE_TRADING=false, so entry limit order is dry-run only."
            result["accepted"] = False
            result["entry_order_pending"] = False
            return result
        self._ensure_exchange()
        is_buy = side == "long"
        order_started = time.monotonic()
        try:
            open_attempt = self._entry_limit_with_qty_backoff(
                is_buy=is_buy, qty=qty, limit_price=rounded_limit_price, first_cloid=cloid_raw
            )
        except Exception:
            self._record_exchange_order("entry_limit", "error", order_started)
            raise
        self._record_exchange_order("entry_limit", self._order_outcome(open_attempt), order_started)
        exchange_result = open_attempt.get("exchange_result", {})
        final_qty = float(open_attempt.get("final_qty", qty) or 0.0)
        result["requested_qty"] = float(open_attempt.get("requested_qty", qty) or 0.0)
        result["open_qty"] = final_qty
        result["attempt_count"] = int(open_attempt.get("attempt_count", 0) or 0)
        result["attempted_qtys"] = [float(item or 0.0) for item in list(open_attempt.get("attempted_qtys", []) or [])]
        result["actions"].append(
            {
                "entry_limit": exchange_result,
                "symbol": self.symbol,
                "is_buy": is_buy,
                "qty": final_qty,
                "requested_qty": result["requested_qty"],
                "attempt_count": result["attempt_count"],
                "attempted_qtys": result["attempted_qtys"],
                "limit_price": rounded_limit_price,
            }
        )
        result["accepted"] = bool(open_attempt.get("accepted", False))
        result["entry_order_pending"] = bool(result["accepted"])
        if result["accepted"]:
            oid_value = open_attempt.get("oid")
            if oid_value is not None:
                result["oid"] = int(oid_value)
            cloid_value = str(open_attempt.get("cloid", "") or "").strip()
            if cloid_value:
                result["cloid"] = cloid_value
            result["message"] = "Placed resting entry limit order."
            return result
        if not str(result.get("message", "") or "").strip():
            result["message"] = str(open_attempt.get("message", "") or "Exchange rejected entry limit order.")
        return result

    @rate_limit.protective
    @_journaled("cancel")
    def cancel_entry_order(
        self,
        *,
        oid: Optional[int] = None,
        cloid: str = "",
        reason: str,
        plan_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        snapshot = self.reader.get_position_snapshot(self.symbol)
        result = self._position_result(snapshot, plan_name, reason)
        result["oid"] = int(oid) if oid is not None else None
        result["cloid"] = str(cloid or "")
        if oid is None and not str(cloid or "").strip():
            result["message"] = "No entry order identifier available for cancellation."
            result["accepted"] = False
            return result
        if not self.enabled:
            result["message"] = "ENABLE_LIVE_TRADING=false, so entry order cancel is dry-run only."
            result["accepted"] = False
            return result
        self._ensure_exchange()
        actions = []
        order_started = time.monotonic()
        try:
            if oid is not None:
                actions.append({"cancel_entry_order": self._exchange.cancel(self.symbol, int(oid))})
            elif str(cloid or "").strip():
                from hyperliquid.utils.types import Cloid

                cancel_result = self._exchange.bulk_cancel_by_cloid([
                    {"coin": self.symbol, "cloid": Cloid.from_str(str(cloid).strip())}
                ])
                actions.append({"cancel_entry_order_by_cloid": cancel_result})
        except Exception:
            self._record_exchange_order("cancel", "error", order_started)
            raise
        result["actions"] = actions
        result["accepted"] = not self._result_has_exchange_error(actions)
        self._record_exchange_order("cancel", self._order_outcome(result), order_started)
        if result["accepted"]:
            result["message"] = "Cancelled pending entry order."
        elif not str(result.get("message", "") or "").strip():
            result["message"] = "Exchange rejected entry order cancellation."
        return result

    def apply_requested_leverage(self, requested_leverage: int) -> Dict[str, Any]:
        spec = self.reader.get_market_spec(self.symbol)
        allowed_max = int(spec.get("max_leverage", 0) or 0)
        if requested_leverage <= 0 or allowed_max <= 0:
            return {}
        try:
            guard = self._get_risk_guard()
        except Exception as exc:
            # No policy, no leverage change: the caller's reduce or close still runs.
            return {
                "requested_leverage": int(requested_leverage),
                "skipped": True,
                "message": f"Leverage update skipped: security policy unavailable ({type(exc).__name__}).",
            }
        leverage = max(1, min(guard.cap_leverage(int(requested_leverage)), allowed_max))
        is_cross = not bool(spec.get("only_isolated", False))
        result: Dict[str, Any] = {
            "requested_leverage": int(requested_leverage),
            "applied_leverage": leverage,
            "max_leverage": allowed_max,
            "is_cross": is_cross,
        }
        if not self.enabled:
            result["message"] = "ENABLE_LIVE_TRADING=false, so leverage update is dry-run only."
            return result
        self._ensure_exchange()
        result["exchange"] = self._exchange.update_leverage(leverage, self.symbol, is_cross=is_cross)
        self._journal_write("leverage", {"method": "apply_requested_leverage", "symbol": self.symbol,
                                         "outcome": _journal_value(result)},
                            exchange_response=_journal_value(result.get("exchange")))
        return result

    def _add_isolated_margin_if_needed(self, snapshot: dict, requested_leverage: int) -> Dict[str, Any]:
        raw_requested_amount = self._estimate_isolated_margin_top_up_usd(snapshot, requested_leverage)
        requested_amount = self._quantize_usd_amount_for_exchange(raw_requested_amount)
        if requested_amount <= 0.0:
            return {}
        result = {
            "raw_requested_amount_usd": raw_requested_amount,
            "requested_amount_usd": requested_amount,
            "symbol": self.symbol,
        }
        if not self.enabled:
            result["message"] = "ENABLE_LIVE_TRADING=false, so isolated margin update is dry-run only."
            return result
        self._ensure_exchange()
        result["exchange"] = self._exchange.update_isolated_margin(requested_amount, self.symbol)
        self._journal_write("leverage", {"method": "update_isolated_margin", "symbol": self.symbol,
                                         "outcome": _journal_value(result)},
                            exchange_response=_journal_value(result.get("exchange")))
        return result

    def reconcile_requested_leverage_after_execution(self, position_after: dict, requested_leverage: int) -> Dict[str, Any]:
        def refresh_symbol_snapshot() -> dict:
            if hasattr(self.reader, "get_selected_symbol_position_context"):
                try:
                    context = self.reader.get_selected_symbol_position_context(self.symbol)
                    snapshot = context.get("position_snapshot") if isinstance(context, dict) else None
                    if isinstance(snapshot, dict):
                        return snapshot
                except Exception:  # noqa: S110 (best effort, kept from exchange.py)
                    pass
            return cast(dict, self.reader.get_position_snapshot(self.symbol))

        target_leverage = max(0, int(requested_leverage or 0))
        snapshot = dict(position_after or {}) if isinstance(position_after, dict) else {}
        if target_leverage <= 0 or not snapshot_has_open_position(snapshot):
            return {}
        current_leverage = max(0.0, float(snapshot.get("leverage", 0.0) or 0.0))
        if current_leverage > 0.0 and abs(current_leverage - float(target_leverage)) < 1e-9:
            return {}
        result: Dict[str, Any] = {}
        only_isolated = bool(snapshot.get("only_isolated", False))
        if only_isolated and current_leverage > 0.0 and target_leverage < current_leverage:
            isolated_margin_update = self._add_isolated_margin_if_needed(snapshot, target_leverage)
            if isolated_margin_update:
                result["isolated_margin_update"] = isolated_margin_update
                snapshot = refresh_symbol_snapshot()
        leverage_update = self.apply_requested_leverage(target_leverage)
        if leverage_update:
            result["leverage_update"] = leverage_update
        if (
            only_isolated
            and target_leverage < current_leverage
            and self._leverage_update_has_exchange_error(leverage_update)
            and self._leverage_update_needs_more_margin(leverage_update)
        ):
            retry_snapshot = refresh_symbol_snapshot()
            isolated_margin_retry = self._add_isolated_margin_if_needed(retry_snapshot, target_leverage)
            if isolated_margin_retry:
                result["isolated_margin_update_retry"] = isolated_margin_retry
                retry_snapshot = refresh_symbol_snapshot()
            leverage_retry = self.apply_requested_leverage(target_leverage)
            if leverage_retry:
                result["leverage_update_retry"] = leverage_retry
                result["leverage_update"] = leverage_retry
            snapshot = refresh_symbol_snapshot()
        else:
            snapshot = refresh_symbol_snapshot()
        result["position_after"] = snapshot
        return result

    @rate_limit.protective
    @_journaled("order")
    def place_reduce_only_tpsl_order(
        self,
        *,
        side: str,
        close_size: float,
        trigger_price: float,
        tpsl: str,
        plan_name: Optional[str] = None,
        leg_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        snapshot = self.reader.get_position_snapshot(self.symbol)
        result = self._position_result(snapshot, plan_name, f"risk_tpsl_{tpsl}_order")
        requested_qty = max(0.0, float(close_size or 0.0))
        qty = self._round_size_to_precision(requested_qty)
        trigger_price = float(trigger_price or 0.0)
        rounded_trigger_price = self._round_price_to_wire_precision(trigger_price)
        cloid_raw = self._next_risk_order_cloid()
        result.update({
            "leg_name": str(leg_name or ""),
            "requested_close_size": requested_qty,
            "close_size": qty,
            "trigger_price": rounded_trigger_price,
            "requested_trigger_price": trigger_price,
            "tpsl": str(tpsl or ""),
            "order_kind": "trigger",
            "is_trigger": True,
            "cloid": cloid_raw,
        })
        if qty <= 0 or rounded_trigger_price <= 0:
            result["message"] = "Reduce-only TP/SL order skipped due to non-positive size or trigger price."
            result["accepted"] = False
            return result
        if not self.enabled:
            result["message"] = "ENABLE_LIVE_TRADING=false, so reduce-only trigger order is dry-run only."
            result["accepted"] = False
            return result
        self._ensure_exchange()
        from hyperliquid.utils.types import Cloid

        is_buy = side == "short"
        order_type = {"trigger": {"triggerPx": rounded_trigger_price, "isMarket": True, "tpsl": str(tpsl or "sl")}}
        order_kind = "take_profit" if str(tpsl or "sl") == "tp" else "stop"
        order_started = time.monotonic()
        try:
            exchange_result = self._exchange.order(
                self.symbol,
                is_buy,
                qty,
                rounded_trigger_price,
                order_type,
                reduce_only=True,
                cloid=Cloid.from_str(cloid_raw),
            )
        except Exception:
            self._record_exchange_order(order_kind, "error", order_started)
            raise
        result["actions"].append({"reduce_only_tpsl_order": exchange_result})
        result["accepted"] = not self._result_has_exchange_error(exchange_result)
        self._record_exchange_order(order_kind, self._order_outcome(result), order_started)
        if result["accepted"]:
            try:
                statuses = (((exchange_result or {}).get("response") or {}).get("data") or {}).get("statuses") or []
                first_status = statuses[0] if statuses else {}
                resting = first_status.get("resting") if isinstance(first_status, dict) else {}
                if isinstance(resting, dict):
                    oid_value = resting.get("oid")
                    if oid_value is not None:
                        result["oid"] = int(oid_value)
                    resting_cloid = str(resting.get("cloid", "") or "").strip()
                    if resting_cloid:
                        result["cloid"] = resting_cloid
            except Exception:  # noqa: S110 (best effort, kept from exchange.py)
                pass
        if not result["accepted"] and not str(result.get("message", "") or "").strip():
            result["message"] = "Exchange rejected reduce-only trigger order."
        return result

    @rate_limit.protective
    @_journaled("order")
    def place_reduce_only_limit_order(
        self,
        *,
        side: str,
        close_size: float,
        limit_price: float,
        plan_name: Optional[str] = None,
        leg_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        snapshot = self.reader.get_position_snapshot(self.symbol)
        result = self._position_result(snapshot, plan_name, "risk_take_profit_limit_order")
        requested_qty = max(0.0, float(close_size or 0.0))
        qty = self._round_size_to_precision(requested_qty)
        limit_price = float(limit_price or 0.0)
        rounded_limit_price = self._round_price_to_wire_precision(limit_price)
        cloid_raw = self._next_risk_order_cloid()
        result.update(
            {
                "leg_name": str(leg_name or ""),
                "requested_close_size": requested_qty,
                "close_size": qty,
                "limit_price": rounded_limit_price,
                "requested_limit_price": limit_price,
                "trigger_price": rounded_limit_price,
                "requested_trigger_price": limit_price,
                "tpsl": "tp",
                "order_kind": "limit",
                "is_trigger": False,
                "cloid": cloid_raw,
            }
        )
        if qty <= 0 or rounded_limit_price <= 0:
            result["message"] = "Reduce-only limit order skipped due to non-positive size or limit price."
            result["accepted"] = False
            return result
        if not self.enabled:
            result["message"] = "ENABLE_LIVE_TRADING=false, so reduce-only limit order is dry-run only."
            result["accepted"] = False
            return result
        self._ensure_exchange()
        from hyperliquid.utils.types import Cloid

        is_buy = side == "short"
        order_type = {"limit": {"tif": "Gtc"}}
        order_started = time.monotonic()
        try:
            exchange_result = self._exchange.order(
                self.symbol,
                is_buy,
                qty,
                rounded_limit_price,
                order_type,
                reduce_only=True,
                cloid=Cloid.from_str(cloid_raw),
            )
        except Exception:
            self._record_exchange_order("take_profit", "error", order_started)
            raise
        result["actions"].append({"reduce_only_limit_order": exchange_result})
        result["accepted"] = not self._result_has_exchange_error(exchange_result)
        self._record_exchange_order("take_profit", self._order_outcome(result), order_started)
        if result["accepted"]:
            try:
                statuses = (((exchange_result or {}).get("response") or {}).get("data") or {}).get("statuses") or []
                first_status = statuses[0] if statuses else {}
                resting = first_status.get("resting") if isinstance(first_status, dict) else {}
                filled = first_status.get("filled") if isinstance(first_status, dict) else {}
                order_status = resting if isinstance(resting, dict) and resting else filled if isinstance(filled, dict) else {}
                if isinstance(order_status, dict):
                    oid_value = order_status.get("oid")
                    if oid_value is not None:
                        result["oid"] = int(oid_value)
                    resting_cloid = str(order_status.get("cloid", "") or "").strip()
                    if resting_cloid:
                        result["cloid"] = resting_cloid
            except Exception:  # noqa: S110 (best effort, kept from exchange.py)
                pass
        if not result["accepted"] and not str(result.get("message", "") or "").strip():
            result["message"] = "Exchange rejected reduce-only limit order."
        return result

    @rate_limit.protective
    @_journaled("cancel")
    def cancel_reduce_only_tpsl_orders(self, order_refs: List[Dict[str, Any]], plan_name: Optional[str] = None) -> Dict[str, Any]:
        snapshot = self.reader.get_position_snapshot(self.symbol)
        result = self._position_result(snapshot, plan_name, "risk_tpsl_order_cancel")
        refs = [dict(item) for item in list(order_refs or []) if isinstance(item, dict)]
        result["order_refs"] = refs
        if not refs:
            result["message"] = "No reduce-only exit orders to cancel."
            result["accepted"] = True
            return result
        if not self.enabled:
            result["message"] = "ENABLE_LIVE_TRADING=false, so reduce-only order cancel is dry-run only."
            result["accepted"] = False
            return result
        self._ensure_exchange()
        oid_cancel_requests = []
        cloid_cancel_requests = []
        for ref in refs:
            oid_value = ref.get("oid")
            if oid_value is not None:
                try:
                    oid_cancel_requests.append({"coin": self.symbol, "oid": int(oid_value)})
                    continue
                except Exception:  # noqa: S110 (best effort, kept from exchange.py)
                    pass
            cloid_raw = str(ref.get("cloid", "") or "").strip()
            if cloid_raw:
                from hyperliquid.utils.types import Cloid

                cloid_cancel_requests.append({"coin": self.symbol, "cloid": Cloid.from_str(cloid_raw)})
        order_started = time.monotonic()
        try:
            if oid_cancel_requests:
                exchange_result = self._exchange.bulk_cancel(oid_cancel_requests)
                result["actions"].append({"cancel_reduce_only_tpsl_orders": exchange_result})
            if cloid_cancel_requests:
                cloid_cancel_result = self._exchange.bulk_cancel_by_cloid(cloid_cancel_requests)
                result["actions"].append({"cancel_reduce_only_tpsl_orders_by_cloid": cloid_cancel_result})
        except Exception:
            self._record_exchange_order("cancel", "error", order_started)
            raise
        result["accepted"] = not self._result_has_exchange_error(result.get("actions", []))
        if oid_cancel_requests or cloid_cancel_requests:
            self._record_exchange_order("cancel", self._order_outcome(result), order_started)
        if not result["accepted"] and not str(result.get("message", "") or "").strip():
            result["message"] = "Exchange rejected risk order cancellation."
        return result

    @rate_limit.protective
    @_journaled("order", preallocate=False)
    def modify_reduce_only_tpsl_orders(
        self,
        order_updates: List[Dict[str, Any]],
        *,
        side: str,
        plan_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        snapshot = self.reader.get_position_snapshot(self.symbol)
        result = self._position_result(snapshot, plan_name, "risk_tpsl_order_modify")
        updates = [dict(item) for item in list(order_updates or []) if isinstance(item, dict)]
        result["order_updates"] = updates
        if not updates:
            result["message"] = "No reduce-only TP/SL orders to modify."
            result["accepted"] = True
            result["updated_refs"] = []
            return result
        if not self.enabled:
            result["message"] = "ENABLE_LIVE_TRADING=false, so reduce-only order modify is dry-run only."
            result["accepted"] = False
            result["updated_refs"] = []
            return result
        self._ensure_exchange()
        from hyperliquid.utils.types import Cloid

        is_buy = side == "short"
        modify_requests = []
        updated_refs: List[Dict[str, Any]] = []
        for item in updates:
            requested_qty = max(0.0, float(item.get("close_size", 0.0) or 0.0))
            qty = self._round_size_to_precision(requested_qty)
            trigger_price = float(item.get("trigger_price", 0.0) or 0.0)
            rounded_trigger_price = self._round_price_to_wire_precision(trigger_price)
            tpsl = str(item.get("tpsl", "") or "sl")
            oid_or_cloid: Any = None
            oid_value = item.get("oid")
            if oid_value is not None:
                try:
                    oid_or_cloid = int(oid_value)
                except Exception:
                    oid_or_cloid = None
            if oid_or_cloid is None:
                cloid_raw = str(item.get("cloid", "") or "").strip()
                if cloid_raw:
                    oid_or_cloid = Cloid.from_str(cloid_raw)
            if oid_or_cloid is None or qty <= 0 or rounded_trigger_price <= 0:
                continue
            order_type = {"trigger": {"triggerPx": rounded_trigger_price, "isMarket": True, "tpsl": tpsl}}
            modify_requests.append(
                {
                    "oid": oid_or_cloid,
                    "order": {
                        "coin": self.symbol,
                        "is_buy": is_buy,
                        "sz": qty,
                        "limit_px": rounded_trigger_price,
                        "order_type": order_type,
                        "reduce_only": True,
                    },
                }
            )
            updated_refs.append(
                {
                    "key": str(item.get("key", "") or ""),
                    "name": str(item.get("name", "") or ""),
                    "leg_type": str(item.get("leg_type", "") or ""),
                    "tpsl": tpsl,
                    "trigger_price": rounded_trigger_price,
                    "close_size": qty,
                    "cloid": str(item.get("cloid", "") or ""),
                    "oid": oid_value,
                    "order_kind": "trigger",
                    "is_trigger": True,
                }
            )
        if not modify_requests:
            result["message"] = "Reduce-only TP/SL modify skipped due to missing identifiers or non-positive size/trigger price."
            result["accepted"] = False
            result["updated_refs"] = []
            return result
        order_started = time.monotonic()
        try:
            exchange_result = self._exchange.bulk_modify_orders_new(modify_requests)
        except Exception:
            self._record_exchange_order("modify", "error", order_started)
            raise
        result["actions"].append({"modify_reduce_only_tpsl_orders": exchange_result})
        result["accepted"] = not self._result_has_exchange_error(exchange_result)
        self._record_exchange_order("modify", self._order_outcome(result), order_started)
        if result["accepted"]:
            try:
                statuses = (((exchange_result or {}).get("response") or {}).get("data") or {}).get("statuses") or []
                for idx, first_status in enumerate(statuses):
                    if idx >= len(updated_refs):
                        break
                    resting = first_status.get("resting") if isinstance(first_status, dict) else {}
                    if isinstance(resting, dict):
                        oid_value = resting.get("oid")
                        if oid_value is not None:
                            updated_refs[idx]["oid"] = int(oid_value)
                        resting_cloid = str(resting.get("cloid", "") or "").strip()
                        if resting_cloid:
                            updated_refs[idx]["cloid"] = resting_cloid
            except Exception:  # noqa: S110 (best effort, kept from exchange.py)
                pass
        if not result["accepted"] and not str(result.get("message", "") or "").strip():
            result["message"] = "Exchange rejected risk order modification."
        result["updated_refs"] = updated_refs
        return result

    @rate_limit.protective
    @_journaled("close")
    def reduce_position(
        self,
        side: str,
        close_size: float,
        reason: str,
        plan_name: Optional[str] = None,
        position_before: Optional[dict] = None,
    ) -> Dict[str, Any]:
        snapshot = position_before if isinstance(position_before, dict) else self.reader.get_position_snapshot(self.symbol)
        result = self._position_result(snapshot, plan_name, reason)
        current_sz = float(snapshot.get("size", 0.0) or 0.0)
        expected = 1 if side == "long" else -1
        if current_sz == 0 or (current_sz > 0 and expected < 0) or (current_sz < 0 and expected > 0):
            result["message"] = "No matching position to reduce."
            return result
        requested_qty = min(abs(current_sz), max(0.0, float(close_size or 0.0)))
        qty = self._round_size_to_precision(requested_qty)
        result["requested_close_size"] = requested_qty
        result["close_size"] = qty
        if qty <= 0:
            result["message"] = "Requested close size rounded to 0 after precision handling."
            return result
        if not self.enabled:
            result["message"] = "ENABLE_LIVE_TRADING=false, so reduce is dry-run only."
            return result
        self._ensure_exchange()
        cloid = self._next_risk_order_cloid()
        result["cloid"] = cloid
        order_kind = "close" if qty >= self._round_size_to_precision(abs(current_sz)) else "reduce"
        order_started = time.monotonic()
        try:
            close_result = self._exchange.market_close(
                self.symbol, sz=qty, slippage=self.slippage, cloid=self._cloid_object(cloid)
            )
        except Exception as exc:
            # Never resend a close blindly: a retried partial reduce could
            # close more than intended. Look the order up by its id.
            resolved = self._resolve_ambiguous_market_open(
                cloid=cloid, error=exc, requested_qty=qty, attempt_qty=qty, attempted_qtys=[qty]
            )
            result["actions"].append({"market_close_resolved": resolved.get("exchange_result", {})})
            result["accepted"] = bool(resolved.get("accepted"))
            result["ambiguous"] = bool(resolved.get("ambiguous"))
            result["message"] = str(resolved.get("message", "")).replace("market_open", "market_close")
            _carry_order_error(result, resolved)
            if "halt" in resolved:
                result["halt"] = resolved["halt"]
            self._record_exchange_order(order_kind, self._order_outcome(result), order_started)
            return result
        result["actions"].append({"market_close": close_result})
        self._record_exchange_order(
            order_kind,
            "rejected" if self._result_has_exchange_error(close_result) else "accepted",
            order_started,
        )
        return result

    @rate_limit.protective
    def close_position(
        self,
        side: str,
        reason: str,
        plan_name: Optional[str] = None,
        position_before: Optional[dict] = None,
    ) -> Dict[str, Any]:
        snapshot = position_before if isinstance(position_before, dict) else self.reader.get_position_snapshot(self.symbol)
        current_sz = abs(float(snapshot.get("size", 0.0) or 0.0))
        return self.reduce_position(side, current_sz, reason, plan_name, position_before=snapshot)
