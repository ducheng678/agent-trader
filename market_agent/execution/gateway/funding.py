"""Funding-bot hedge orders through the gateway (blueprint 3.1 #2, Phase 7 "funding bot through the gateway").

The funding bot (``funding_fee_avoidance``) hedges a paying position in a
separate hedge account (a sub-account or an independent wallet,
``FUNDING_HEDGE_ACCOUNT_ADDRESS``). :class:`FundingHedgeGateway` is its only
write boundary and is built from the same gateway layers as
``HyperliquidExecutor``, so every hedge order gets:

* the pre-trade guard with limits resolved from the active security policy
  (:meth:`RiskLimits.from_env`, with the policy's ``funding_hedge`` allowlist
  and caps in place of the trader's, :func:`hedge_risk_limits`) and the
  hedge account's total notional across its positions, plus the drill,
  untraced-order and lease (SAFE-07) refusals of :class:`PreTradeGuardMixin`;
* the halt: the trader's local halt file, the shared halt in the lease's
  Redis for the trader and hedge accounts (read on every risk increase,
  fail closed when it cannot be read) and the hedge account's own halt;
* client order ids (the bot's deterministic ids) journaled as ``submitting``
  before each order is sent, and lookup by client order id when a response
  is lost (:class:`IdempotencyMixin`);
* the hash-chained order journal (one ``requested`` and one
  ``completed``/``error`` entry per call, :func:`_journaled`);
* the exchange rate-limit lanes and one order span per action
  (:class:`GatedExchangeAttribute`);
* signing through the signer daemon when ``FUNDING_HEDGE_SIGNER`` (or, when
  unset, ``HL_SIGNER``) is ``remote``; the gateway exchange client runs the
  lease fencing check before every post.

Per-account state: the hedge account's guard state, halt file and journal
are separate files keyed by the account address
(:func:`account_scoped_path`), so the hedge account's daily-loss and
drawdown baselines never mix with the trader's, and a halt the hedge guard
trips stops hedge opens without halting the trader. A halt of the trader
(local or shared) always stops hedge opens.

Hedge opens are risk-increasing and pass every check. Hedge closes are
reduce-only: never blocked by the guard or the halt; only the lease fencing
check of the exchange client (a lost lease) can refuse them, as for the
trader.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from market_agent.execution import order_journal
from market_agent.execution.gateway.exchange_lanes import GatedExchangeAttribute
from market_agent.execution.gateway.guards import PreTradeGuardMixin
from market_agent.execution.gateway.idempotency import IdempotencyMixin
from market_agent.execution.gateway.journal import (
    JournalMixin,
    _journal_call,
    _journal_cloids,
    _journal_value,
    _journaled,
)
from market_agent.execution.risk_guard import (
    DEFAULT_STATE_PATH,
    HaltSwitch,
    OrderInputs,
    PreTradeGuard,
    RiskLimits,
    SharedSafetyState,
    bound_order_inputs,
    halt_path_from_env,
    verify_signer_is_not_account,
)
from market_agent.ops import structured_logging, trader_metrics
from market_agent.risk_engine.origin_trace import bound_order_context, current_order_context
from market_agent.symbols import canonicalize_execution_symbol, split_execution_symbol

ACCOUNT_KINDS = frozenset({"subaccount", "wallet"})


# --------------------------------------------------------------------------- response parsing


def exchange_error(payload: Any) -> str:
    """The first error message in an SDK response ("" when there is none)."""
    if isinstance(payload, Mapping):
        if str(payload.get("status", "") or "").lower() == "err":
            return str(payload.get("response") or payload.get("error") or "exchange error")
        error = payload.get("error")
        if isinstance(error, str) and error.strip():
            return error.strip()
        for value in payload.values():
            nested = exchange_error(value)
            if nested:
                return nested
    elif isinstance(payload, list):
        for value in payload:
            nested = exchange_error(value)
            if nested:
                return nested
    return ""


def reported_fill(payload: Any) -> Decimal:
    """The total filled size an SDK order response reports."""
    total = Decimal("0")
    if isinstance(payload, Mapping):
        filled = payload.get("filled")
        if isinstance(filled, Mapping):
            value = filled.get("totalSz", filled.get("sz"))
            try:
                total += Decimal(str(value))
            except (InvalidOperation, TypeError, ValueError):
                pass
        for value in payload.values():
            total += reported_fill(value)
    elif isinstance(payload, list):
        for value in payload:
            total += reported_fill(value)
    return total


def accepted_response(payload: Any) -> bool:
    return (
        isinstance(payload, Mapping)
        and str(payload.get("status", "") or "").strip().lower() == "ok"
        and not exchange_error(payload)
    )


def _setting(env: Mapping[str, str], name: str) -> str:
    """One stripped setting from ``env`` ("" when unset)."""
    return str(env.get(name, "") or "").strip()


def _decimal(value: Any) -> Optional[Decimal]:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return result if result.is_finite() else None


def _canonical_market_name(raw: Any, dex: str) -> str:
    value = canonicalize_execution_symbol(str(raw or ""))
    if not value:
        return ""
    raw_dex, asset = split_execution_symbol(value)
    return canonicalize_execution_symbol(f"{dex}:{asset}") if dex and not raw_dex else value


# --------------------------------------------------------------------------- per-account state


# ``orders.jsonl`` -> ``orders.<account>.jsonl`` (shared with the journal ship/verify commands).
account_scoped_path = order_journal.account_scoped_path


class AccountHaltSwitch(HaltSwitch):
    """The halt that covers one hedge account.

    Halted when the trader is halted (its local halt file, or ``TRADING_HALTED``),
    when a shared halt in the lease's Redis covers the trader or the hedge
    account (unreadable shared state reads as halted), or when this account's
    own halt file exists. :meth:`halt` writes this account's file only, so a
    guard trip on the hedge account never halts the trader. Resume it with
    ``TRADING_HALT_PATH=<this file> python -m market_agent.execution resume``.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        trader_halt: HaltSwitch,
        shared_halt: Optional[Callable[[], Optional[Dict[str, Any]]]] = None,
    ) -> None:
        super().__init__(path)
        self.trader_halt = trader_halt
        self._shared_halt = shared_halt

    def status(self) -> Dict[str, Any]:
        trader = self.trader_halt.status()
        if trader.get("halted"):
            return {**trader, "scope": "trader"}
        if self._shared_halt is not None:
            shared = self._shared_halt()
            if shared is not None:
                return shared
        own = super().status()
        if own.get("halted"):
            return {**own, "scope": "hedge_account"}
        return own


class SharedHaltReader:
    """Reads the shared halt of each covered account from the lease's Redis (SAFE-07 keys).

    Returns None when no lease backend is configured or no shared halt is
    set; a halt record when one is; and a fail-closed halt record when the
    backend cannot be read.
    """

    def __init__(
        self,
        env: Mapping[str, str],
        *,
        accounts: Sequence[str],
        network: str,
        client: Any = None,
    ) -> None:
        self._env = env
        seen: List[str] = []
        for account in accounts:
            value = str(account or "").strip().lower()
            if value and value not in seen:
                seen.append(value)
        self.accounts: Tuple[str, ...] = tuple(seen)
        self.network = str(network or "mainnet")
        self._client = client
        self._lock = threading.Lock()

    def _configured(self) -> bool:
        return self._client is not None or bool(_setting(self._env, "TRADER_LEASE_BACKEND"))

    def _redis(self) -> Any:
        with self._lock:
            if self._client is None:
                from market_agent.execution.lease import LeaseConfig

                config = LeaseConfig.from_env(self._env)
                import redis

                self._client = redis.Redis.from_url(
                    config.redis_url, socket_timeout=2.0, socket_connect_timeout=2.0, decode_responses=True
                )
            return self._client

    def __call__(self) -> Optional[Dict[str, Any]]:
        if not self._configured():
            return None
        try:
            client = self._redis()
            for account in self.accounts:
                store = SharedSafetyState(
                    client,
                    account_address=account,
                    network=self.network,
                    halt_path=halt_path_from_env(self._env),
                    state_path=(_setting(self._env, "RISK_GUARD_STATE_PATH") or DEFAULT_STATE_PATH),
                )
                record = store.read_halt()
                if record is not None:
                    return {**record, "halted": True, "source": "shared", "account": account}
        except Exception as exc:  # fail closed: risk increases stop, exits keep working
            return {
                "halted": True,
                "source": "error",
                "reason": f"shared halt unreadable ({type(exc).__name__}); reconcile before trading",
            }
        return None


# --------------------------------------------------------------------------- hedge limits

#: Fields of the policy's ``funding_hedge`` section that replace the trader's
#: ``risk`` values for hedge opens (everything else, the loss and drawdown
#: limits, the order rate and the SAFE-01 price and age checks, stays shared).
HEDGE_LIMIT_FIELDS: Tuple[str, ...] = (
    "symbol_allowlist",
    "max_leverage",
    "max_order_notional_usd",
    "max_position_notional_usd",
    "max_total_notional_usd",
    "max_total_notional_to_equity",
)


def hedge_risk_limits(limits: RiskLimits, env: Optional[Mapping[str, str]] = None) -> RiskLimits:
    """``limits`` with the active policy's ``funding_hedge`` section applied (unchanged without one).

    The hedge account holds the funding bot's HIP-3 hedges, not the
    trader's positions, so it has its own reviewed allowlist and caps
    (security/policy/testnet.yaml and live.yaml). A preset without the
    section (dev, shadow) leaves the hedge on the trader's ``risk`` limits.
    The section is read from the same released, hash-checked policy as the
    rest; a policy that does not load raises, and the open is refused.
    """
    from market_agent.security.policy import active_policy

    policy = active_policy(env)
    section = policy.data.get("funding_hedge")
    if not isinstance(section, Mapping):
        return limits
    if limits.policy_hash and policy.hash != limits.policy_hash:
        # The limits came from another policy load (a test double or a race with a policy edit).
        return limits
    allowlist = section.get("symbol_allowlist")
    return replace(
        limits,
        symbol_allowlist=frozenset(str(item).strip().upper() for item in (allowlist or ()) if str(item).strip()),
        max_leverage=int(section.get("max_leverage", limits.max_leverage)),
        max_order_notional_usd=float(section.get("max_order_notional_usd", limits.max_order_notional_usd)),
        max_position_notional_usd=float(section.get("max_position_notional_usd", limits.max_position_notional_usd)),
        max_total_notional_usd=float(section.get("max_total_notional_usd", limits.max_total_notional_usd)),
        max_total_notional_to_equity=float(
            section.get("max_total_notional_to_equity", limits.max_total_notional_to_equity)
        ),
    )


# --------------------------------------------------------------------------- the gateway


@dataclass(frozen=True)
class HedgeAccountSettings:
    """What the gateway needs to know about the hedge account (from the funding bot's configuration)."""

    account_address: str
    account_kind: str
    primary_address: str
    network: str
    perp_dexs: Tuple[str, ...] = ()
    http_timeout_seconds: float = 5.0
    action_expiry_seconds: int = 15
    max_order_slippage: float = 0.002
    margin_mode: str = "cross"

    def __post_init__(self) -> None:
        if not self.account_address or not self.primary_address:
            raise ValueError("both primary and hedge account addresses are required")
        if self.account_address.strip().lower() == self.primary_address.strip().lower():
            raise ValueError("the hedge gateway cannot route orders to the primary account")
        if self.account_kind not in ACCOUNT_KINDS:
            raise ValueError(f"hedge account kind must be one of {sorted(ACCOUNT_KINDS)}")


class FundingHedgeGateway(PreTradeGuardMixin, IdempotencyMixin, JournalMixin):
    """Hedge-account order primitives: open (risk-increasing) and reduce-only close, both IOC."""

    # REL-07/OBS-02: every SDK Exchange call goes through its rate-limit lane and one order span.
    _exchange = GatedExchangeAttribute()

    def __init__(
        self,
        reader: Any,
        settings: HedgeAccountSettings,
        *,
        env: Optional[Mapping[str, str]] = None,
        exchange_factory: Optional[Callable[..., Any]] = None,
        wallet_factory: Optional[Callable[[str], Any]] = None,
        shared_halt_client: Any = None,
    ) -> None:
        self.reader = reader
        self.settings = settings
        self.env: Mapping[str, str] = os.environ if env is None else env
        self.symbol = ""
        # The funding bot calls this gateway only when execution is enabled.
        self.enabled = True
        self.slippage = float(settings.max_order_slippage)
        self._exchange = None
        self._wallet = None
        self._risk_order_nonce = 0
        self._loaded_dexes: set[str] = set()
        self._exchange_factory = exchange_factory
        self._wallet_factory = wallet_factory
        self._call_lock = threading.RLock()
        self.risk_guard: Optional[PreTradeGuard] = None
        account = settings.account_address
        self.account_halt = AccountHaltSwitch(
            account_scoped_path(halt_path_from_env(self.env), account),
            trader_halt=HaltSwitch(halt_path_from_env(self.env)),
            shared_halt=SharedHaltReader(
                self.env,
                accounts=(_setting(self.env, "HL_ACCOUNT_ADDRESS"), settings.primary_address, account),
                network=settings.network,
                client=shared_halt_client,
            ),
        )
        self.order_journal: Optional[order_journal.OrderJournal] = None
        self._journal_loaded = False

    @property
    def account_address(self) -> str:
        return self.settings.account_address

    # ---- per-account guard, halt and journal ------------------------------------------

    def _get_risk_guard(self) -> PreTradeGuard:
        """The hedge account's guard: policy limits, its own state file, the covering halt."""
        guard = self.risk_guard
        if guard is None:
            limits = hedge_risk_limits(RiskLimits.from_env(self.env), self.env)
            limits = replace(limits, state_path=account_scoped_path(limits.state_path, self.account_address))
            guard = PreTradeGuard(limits, halt_switch=self.account_halt)
            self.risk_guard = guard
        return guard

    def _halt_switch(self) -> HaltSwitch:
        # Never the trader's halt file: a hedge-account problem halts hedge opens only.
        return self.account_halt

    def _get_order_journal(self) -> Optional[order_journal.OrderJournal]:
        if self._journal_loaded:
            return self.order_journal
        if not order_journal.journal_enabled(self.env):
            self._journal_loaded = True
            return None
        # The same file `journal ship/verify --journal hedge` reads.
        self.order_journal = order_journal.hedge_journal_from_env(self.env, self.account_address)
        self._journal_loaded = True
        return self.order_journal

    def reconcile_on_startup(self, *, force: bool = False, before_epoch: Optional[float] = None) -> Any:
        """The funding bot reconciles its own cycles by client order id; nothing to do here."""
        return None

    def _is_partial_fill(self, requested_qty: float, filled_qty: float) -> bool:
        requested = max(0.0, float(requested_qty or 0.0))
        filled = max(0.0, float(filled_qty or 0.0))
        return 0.0 < filled < requested * (1.0 - 1e-9)

    def _query_order_status_by_cloid(self, cloid: str) -> Any:
        """Lost-response lookup on the hedge account (never the trader's)."""
        return self.reader.post_info({"type": "orderStatus", "user": self.account_address, "oid": cloid})

    # ---- signing and the exchange client ----------------------------------------------

    def signer_mode(self) -> str:
        from market_agent.execution.signer.client import SIGNER_MODES, signer_mode

        raw = _setting(self.env, "FUNDING_HEDGE_SIGNER").lower()
        if not raw:
            return signer_mode(self.env)
        if raw not in SIGNER_MODES:
            raise RuntimeError(f"FUNDING_HEDGE_SIGNER must be local or remote (got {raw!r})")
        return raw

    def _build_wallet(self) -> Any:
        if self.signer_mode() == "remote":
            from market_agent.execution.signer.client import RemoteSigner

            if _setting(self.env, "FUNDING_HEDGE_SECRET_KEY"):
                raise RuntimeError("FUNDING_HEDGE_SECRET_KEY must not be set when the hedge signer is remote")
            if self.settings.account_kind == "subaccount":
                raise RuntimeError(
                    "the signer daemon does not sign for sub-accounts; use an independent-wallet hedge "
                    "account with its own signer, or FUNDING_HEDGE_SIGNER=local"
                )
            source = dict(self.env)
            socket_path = _setting(source, "FUNDING_HEDGE_SIGNER_SOCKET")
            if socket_path:
                source["HL_SIGNER_SOCKET"] = socket_path
            return RemoteSigner.from_env(source)
        secret = _setting(self.env, "FUNDING_HEDGE_SECRET_KEY")
        if not secret:
            raise RuntimeError("FUNDING_HEDGE_SECRET_KEY is required for execution")
        factory = self._wallet_factory
        if factory is None:
            try:
                import eth_account
            except ImportError as exc:
                raise RuntimeError("eth-account is required for execution") from exc
            factory = eth_account.Account.from_key
        return factory(secret)

    def _verify_signer(self, wallet: Any) -> None:
        signer = str(getattr(wallet, "address", "") or "")
        if self.settings.account_kind == "wallet":
            if signer.lower() != self.account_address.lower():
                raise RuntimeError("independent-wallet signer does not match FUNDING_HEDGE_ACCOUNT_ADDRESS")
            return
        # Sub-account: an API wallet of the master signs with vaultAddress; never the master key itself.
        verify_signer_is_not_account(signer, self.settings.primary_address, self.env)

    def _ensure_exchange(self, required_symbol: str = "") -> None:
        required_dex, _ = split_execution_symbol(required_symbol) if required_symbol else ("", "")
        if self._exchange is not None and required_dex in self._loaded_dexes:
            return
        wallet = self._build_wallet()
        self._verify_signer(wallet)
        factory = self._exchange_factory
        if factory is None:
            try:
                from market_agent.execution.signer.client import gateway_exchange_class

                factory = gateway_exchange_class()
            except ImportError as exc:
                raise RuntimeError("hyperliquid-python-sdk is required for execution") from exc
        dexes: List[str] = [""]
        for name in [*sorted(self._loaded_dexes), *self.settings.perp_dexs, required_dex]:
            if name and name not in dexes:
                dexes.append(name)
        from market_agent.execution import lease

        kwargs: Dict[str, Any] = {
            "account_address": self.account_address,
            "perp_dexs": dexes,
            "timeout": self.settings.http_timeout_seconds,
            # Hyperliquid's SDK names the action-routing field vault_address;
            # _post_action serializes it as vaultAddress for sub-accounts.
            "vault_address": self.account_address if self.settings.account_kind == "subaccount" else None,
            # SAFE-07: every signed action passes the lease fencing check first.
            "action_check": lease.check_action,
        }
        self._wallet = wallet
        self._exchange = factory(wallet, self.reader.base, **kwargs)
        self._loaded_dexes = set(dexes)

    def _set_action_expiry(self, deadline_ms: Optional[int] = None) -> None:
        now_ms = int(time.time() * 1000)
        expiry_ms = now_ms + int(self.settings.action_expiry_seconds) * 1000
        if deadline_ms is not None:
            if now_ms >= deadline_ms:
                raise RuntimeError("hedge open deadline has already passed")
            expiry_ms = min(expiry_ms, deadline_ms)
        self._exchange.set_expires_after(expiry_ms)

    def _ioc_price(self, symbol: str, is_buy: bool) -> float:
        price_fn = getattr(self._exchange, "_slippage_price", None)
        if not callable(price_fn):
            raise RuntimeError("installed Hyperliquid SDK does not expose the required IOC price helper")
        return float(price_fn(symbol, is_buy, float(self.settings.max_order_slippage), None))

    # ---- market data for the guard ---------------------------------------------------

    def _info(self, payload_type: str, dex: str, **extra: Any) -> Any:
        payload: Dict[str, Any] = {"type": payload_type, **extra}
        if dex:
            payload["dex"] = dex
        return self.reader.post_info(payload)

    def _mark_price(self, symbol: str) -> Optional[Decimal]:
        dex, _ = split_execution_symbol(symbol)
        raw = self._info("metaAndAssetCtxs", dex)
        if not isinstance(raw, list) or len(raw) < 2:
            return None
        meta = raw[0] if isinstance(raw[0], Mapping) else {}
        contexts = raw[1] if isinstance(raw[1], list) else []
        universe = meta.get("universe", [])
        for index, asset in enumerate(universe if isinstance(universe, list) else []):
            if not isinstance(asset, Mapping) or index >= len(contexts):
                continue
            if _canonical_market_name(asset.get("name"), dex) != symbol:
                continue
            context = contexts[index] if isinstance(contexts[index], Mapping) else {}
            for key in ("markPx", "midPx", "oraclePx"):
                price = _decimal(context.get(key))
                if price is not None and price > 0:
                    return price
        return None

    def _account_state(self, symbol: str) -> Tuple[Optional[Decimal], Decimal]:
        """``(equity across the hedge account's dexes, signed position size in symbol)``."""
        equity, position, _, _ = self._account_positions(symbol)
        return equity, position

    def _account_positions(self, symbol: str) -> Tuple[Optional[Decimal], Decimal, Optional[Decimal], str]:
        """``(equity, signed size in symbol, notional of every other position, why that is unknown)``.

        Read from the hedge account's clearinghouse on every dex it trades
        (the main dex, the configured perp dexes and the symbol's dex). The
        other positions are valued at the exchange's ``positionValue``; when
        one cannot be valued the notional is ``None`` and the reason is
        returned, so the guard's total-notional cap fails closed.
        """
        symbol_dex, _ = split_execution_symbol(symbol)
        dexes: List[str] = [""]
        for name in [*self.settings.perp_dexs, symbol_dex]:
            if name and name not in dexes:
                dexes.append(name)
        equity = Decimal("0")
        position = Decimal("0")
        others: Optional[Decimal] = Decimal("0")
        problem = ""
        for dex in dexes:
            state = self._info("clearinghouseState", dex, user=self.account_address)
            if not isinstance(state, Mapping):
                return None, position, None, f"clearinghouseState of dex {dex or 'main'} unreadable"
            summary = state.get("marginSummary")
            value = _decimal(summary.get("accountValue")) if isinstance(summary, Mapping) else None
            if value is None:
                return None, position, None, f"account value of dex {dex or 'main'} unknown"
            equity += value
            entries = state.get("assetPositions", [])
            if not isinstance(entries, list):
                others, problem = None, f"positions of dex {dex or 'main'} unreadable"
                continue
            for wrapper in entries:
                item = wrapper.get("position", {}) if isinstance(wrapper, Mapping) else {}
                if not isinstance(item, Mapping):
                    others, problem = None, f"malformed position on dex {dex or 'main'}"
                    continue
                coin = _canonical_market_name(item.get("coin"), dex)
                if coin == symbol:
                    position = _decimal(item.get("szi")) or Decimal("0")
                    continue
                size = _decimal(item.get("szi"))
                if size is None or size == 0:
                    if size is None:
                        others, problem = None, f"position size of {coin or '<unnamed>'} unknown"
                    continue
                worth = _decimal(item.get("positionValue"))
                if worth is None:
                    others, problem = None, f"position value of {coin or '<unnamed>'} unknown"
                    continue
                if others is not None:
                    others += abs(worth)
        return equity, position, others, problem

    # ---- the guard -------------------------------------------------------------------

    def _guard_hedge_open(self, result: Dict[str, Any], *, symbol: str, signed_size: Decimal, leverage: int) -> bool:
        """Every check a risk increase passes; True when the open may be sent."""
        side = "long" if signed_size > 0 else "short"
        mark: Optional[Decimal] = None
        mark_read_at: Optional[float] = None
        equity: Optional[Decimal] = None
        position = Decimal("0")
        others: Optional[Decimal] = None
        positions_error = "hedge account positions not read"
        try:
            mark = self._mark_price(symbol)
            mark_read_at = time.time()
            equity, position, others, positions_error = self._account_positions(symbol)
        except Exception as exc:  # unknown market data: the guard fails closed below
            result["market_data_error"] = f"{type(exc).__name__}: {structured_logging.redact_text(str(exc))[:200]}"
            positions_error = "hedge account positions unreadable"
        # The IOC limit can trade up to the configured slippage away from the mark.
        price = (mark or Decimal("0")) * (Decimal("1") + Decimal(str(self.settings.max_order_slippage)))
        order_notional = float(abs(signed_size) * price)
        resulting_notional = float(abs(position + signed_size) * price)
        # SAFE-01 total notional of the hedge account after this open: every
        # other position at its exchange value plus this symbol's resulting one.
        total_notional = float(others) + resulting_notional if others is not None and mark is not None else None
        result["total_notional_usd"] = total_notional
        result.update({"target_side": side, "order_notional_usd": order_notional, "requested_leverage": leverage,
                       "mark_price": float(mark) if mark is not None else None})
        if self._block_drill_order(result, side=side, order_notional_usd=order_notional):
            return False
        if self._refuse_untraced_order(result, side=side, order_notional_usd=order_notional):
            return False
        if self._refuse_without_lease(result, side=side, order_notional_usd=order_notional):
            return False
        try:
            guard = self._get_risk_guard()
        except Exception as exc:
            message = structured_logging.redact_text(str(exc))[:300]
            trader_metrics.record_risk_rejection("policy_unavailable")
            decision_dict: Dict[str, Any] = {"allowed": False, "code": "policy_unavailable", "message": message}
            self._journal_write("risk_decision", {"symbol": symbol, "side": side, "order_notional_usd": order_notional,
                                                  "account": self.account_address, "decision": decision_dict})
            result["accepted"] = False
            result["risk_guard"] = decision_dict
            result["message"] = f"Pre-trade guard rejected order: security policy unavailable ({type(exc).__name__})."
            return False
        if mark is None:
            # No price, no notional: refuse (the guard cannot bound an order it cannot size).
            decision_dict = {"allowed": False, "code": "price_unknown", "message": f"No mark price for {symbol}."}
            trader_metrics.record_risk_rejection("price_unknown")
            self._journal_write("risk_decision", {"symbol": symbol, "side": side, "account": self.account_address,
                                                  "decision": decision_dict})
            result["accepted"] = False
            result["risk_guard"] = decision_dict
            result["message"] = f"Pre-trade guard rejected order: {decision_dict['message']}"
            return False
        # The leverage the bot sets on the exchange is checked as is (not capped):
        # a hedge needing more leverage than the policy allows is refused.
        # The SAFE-01 facts of the open: a hedge leg (open_hedge binds hedge=True),
        # so the strict-mode stop requirement does not apply to it.
        inputs = OrderInputs(side=side, entry_price=float(price), mark_price=float(mark),
                             mark_read_at=mark_read_at, hedge=current_order_context().hedge,
                             total_notional_usd=total_notional,
                             positions_error="" if total_notional is not None else positions_error)
        with bound_order_inputs(inputs):
            decision = guard.check_risk_increase(
                symbol=symbol,
                order_notional_usd=order_notional,
                resulting_position_notional_usd=resulting_notional,
                leverage=int(leverage),
                account_equity_usd=float(equity) if equity is not None else None,
            )
        result["risk_guard"] = decision.as_dict()
        trader_metrics.record_guard_decision(decision)
        journaled = self._journal_write(
            "risk_decision",
            {
                "symbol": symbol,
                "side": side,
                "account": self.account_address,
                "order_notional_usd": order_notional,
                "resulting_position_notional_usd": resulting_notional,
                "total_notional_usd": total_notional,
                "requested_leverage": int(leverage),
                "policy_preset": guard.limits.policy_preset,
                "policy_hash": guard.limits.policy_hash,
                "decision": decision.as_dict(),
            },
        )
        if decision.allowed and not journaled and order_journal.journal_required(self.env):
            result["accepted"] = False
            result["journal_unavailable"] = True
            result["message"] = "Pre-trade guard rejected order: the order journal is unavailable."
            return False
        if decision.allowed:
            return True
        result["accepted"] = False
        result["message"] = f"Pre-trade guard rejected order: {decision.message}"
        return False

    # ---- orders ----------------------------------------------------------------------

    def _submitting(self, cloid: str) -> None:
        """Journal the bot's client order id as ``submitting`` before the order is sent."""
        call = _journal_call.get()
        if call is not None:
            self._journal_write(call.kind, {**call.base, "phase": "submitting", "client_order_id": cloid},
                                client_order_id=cloid)
        sink = _journal_cloids.get()
        if sink is not None:
            sink.append(cloid)

    def _send_ioc(self, *, symbol: str, is_buy: bool, size: Decimal, limit_price: float, reduce_only: bool,
                  cloid: str, result: Dict[str, Any]) -> Dict[str, Any]:
        self._submitting(cloid)
        result["cloid"] = cloid
        result["limit_price"] = limit_price
        try:
            raw = self._exchange.order(
                symbol, is_buy, float(size), limit_price, {"limit": {"tif": "Ioc"}},
                reduce_only=reduce_only, cloid=self._cloid_object(cloid),
            )
        except Exception as exc:
            resolution = self._resolve_ambiguous_market_open(
                cloid=cloid, error=exc, requested_qty=float(size), attempt_qty=float(size), attempted_qtys=[float(size)]
            )
            result["lost_response"] = _journal_value(resolution)
            if resolution.get("ambiguous"):
                raise RuntimeError(str(resolution.get("message") or "order outcome unknown")) from exc
            result["accepted"] = bool(resolution.get("accepted"))
            result["sent"] = not resolution.get("refused_before_send")
            result["exchange_result"] = resolution.get("exchange_result", {})
            result["filled_size"] = str(Decimal(str(resolution.get("filled_qty", 0.0) or 0.0)))
            result["error"] = "" if result["accepted"] else str(resolution.get("message") or type(exc).__name__)
            result["message"] = str(resolution.get("message") or "")
            return result
        error = exchange_error(raw)
        accepted = accepted_response(raw)
        if not accepted and not error:
            raise RuntimeError(
                "unrecognized exchange response after hedge " + ("close" if reduce_only else "open")
            )
        result.update({"accepted": accepted, "sent": True, "exchange_result": raw, "error": error,
                       "filled_size": str(reported_fill(raw))})
        result["actions"] = [{"hedge_close" if reduce_only else "hedge_open": raw, "symbol": symbol,
                              "is_buy": is_buy, "size": float(size), "limit_price": limit_price}]
        return result

    @_journaled("order", preallocate=False)
    def _open_hedge(self, *, symbol: str, signed_size: Decimal, cloid: str, leverage: int,
                    deadline_ms: int) -> Dict[str, Any]:
        result: Dict[str, Any] = {"accepted": False, "sent": False, "account": self.account_address,
                                  "symbol": symbol, "cloid": cloid, "error": "", "filled_size": "0"}
        if int(time.time() * 1000) >= deadline_ms:
            raise RuntimeError("hedge open deadline has already passed")
        if not self._guard_hedge_open(result, symbol=symbol, signed_size=signed_size, leverage=leverage):
            result["error"] = str(result.get("message") or "pre-trade guard rejected the hedge open")
            return result
        self._ensure_exchange(symbol)
        self._set_action_expiry(deadline_ms)
        leverage_result = self._exchange.update_leverage(
            int(leverage), symbol, is_cross=self.settings.margin_mode == "cross"
        )
        result["leverage_update"] = leverage_result
        if not accepted_response(leverage_result):
            raise RuntimeError(
                "failed to set hedge leverage/margin mode: "
                + (exchange_error(leverage_result) or "unrecognized exchange response")
            )
        is_buy = signed_size > 0
        limit_price = self._ioc_price(symbol, is_buy)
        # Metadata/mids and updateLeverage can consume the remaining window.
        # Start action expiry only after those reads, immediately before POST.
        self._set_action_expiry(deadline_ms)
        return self._send_ioc(symbol=symbol, is_buy=is_buy, size=abs(signed_size), limit_price=limit_price,
                              reduce_only=False, cloid=cloid, result=result)

    @_journaled("close", preallocate=False)
    def _close_hedge(self, *, symbol: str, current_signed_size: Decimal, size: Decimal, cloid: str) -> Dict[str, Any]:
        # Reduce-only: no guard and no halt (exits always go out); only the
        # exchange client's lease fencing check can refuse it.
        result: Dict[str, Any] = {"accepted": False, "sent": False, "account": self.account_address,
                                  "symbol": symbol, "cloid": cloid, "error": "", "filled_size": "0",
                                  "reduce_only": True}
        self._ensure_exchange(symbol)
        is_buy = current_signed_size < 0
        limit_price = self._ioc_price(symbol, is_buy)
        # Set expiry after the price read so slow /info calls cannot consume
        # the action's entire validity window.
        self._set_action_expiry()
        return self._send_ioc(symbol=symbol, is_buy=is_buy, size=size, limit_price=limit_price,
                              reduce_only=True, cloid=cloid, result=result)

    def _traced(self, call: Callable[[], Dict[str, Any]]) -> Dict[str, Any]:
        # Each hedge order carries a trace id (the bot's poll cycle is its cause).
        with self._call_lock, structured_logging.bind_trace_id(structured_logging.get_trace_id() or None):
            return call()

    def open_hedge(self, symbol: str, signed_size: Decimal, cloid: str, *, leverage: int,
                   deadline_ms: int) -> Dict[str, Any]:
        """Open (risk-increasing) IOC hedge order with the bot's client order id; guarded and journaled."""
        canonical = canonicalize_execution_symbol(symbol)

        def run() -> Dict[str, Any]:
            self.symbol = canonical
            # SAFE-01: a hedge open is an explicit hedge leg for the pre-trade guard.
            with bound_order_context(hedge=True):
                return self._open_hedge(symbol=canonical, signed_size=signed_size, cloid=cloid,
                                        leverage=int(leverage), deadline_ms=int(deadline_ms))

        return self._traced(run)

    def close_hedge(self, symbol: str, current_signed_size: Decimal, size: Decimal, cloid: str) -> Dict[str, Any]:
        """Reduce-only IOC close of the hedge; never blocked by the guard or the halt."""
        canonical = canonicalize_execution_symbol(symbol)

        def run() -> Dict[str, Any]:
            self.symbol = canonical
            return self._close_hedge(symbol=canonical, current_signed_size=current_signed_size, size=size,
                                     cloid=cloid)

        return self._traced(run)
