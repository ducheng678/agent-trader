"""The funding bot's write boundary: every hedge order goes through the execution gateway.

This module holds no exchange client and no signing code of its own. It
validates the bot's order (allowlisted symbol, positive size, 16-byte client
order id) and hands it to
:class:`market_agent.execution.gateway.funding.FundingHedgeGateway`, which
applies the pre-trade guard with policy limits, the local and shared halt,
the order journal, rate-limit lanes, order spans, lost-response lookup by
client order id and remote signing (blueprint 3.1 #2: one order path).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Callable, Dict, Mapping, Optional

from market_agent.exchange import HyperliquidRestReader
from market_agent.execution.gateway.funding import (
    FundingHedgeGateway,
    HedgeAccountSettings,
)
from market_agent.symbols import canonicalize_execution_symbol, split_execution_symbol

from .config import StrategyConfig


@dataclass(frozen=True)
class ExecutionResult:
    accepted: bool
    requested_size: Decimal
    reported_filled_size: Decimal
    raw: Any
    error: str = ""


def _result(payload: Dict[str, Any], requested_size: Decimal) -> ExecutionResult:
    try:
        filled = Decimal(str(payload.get("filled_size", "0") or "0"))
    except Exception:
        filled = Decimal("0")
    return ExecutionResult(
        accepted=bool(payload.get("accepted")),
        requested_size=requested_size,
        reported_filled_size=filled,
        raw=payload.get("exchange_result", payload),
        error=str(payload.get("error", "") or ""),
    )


class HyperliquidHedgeExecutor:
    """The bot's only write boundary; it is permanently bound to the hedge address."""

    def __init__(
        self,
        config: StrategyConfig,
        reader: HyperliquidRestReader,
        *,
        exchange_factory: Optional[Callable[..., Any]] = None,
        wallet_factory: Optional[Callable[[str], Any]] = None,
        env: Optional[Mapping[str, str]] = None,
        shared_halt_client: Any = None,
    ) -> None:
        self.config = config
        self.reader = reader
        self.env = os.environ if env is None else env
        primary = config.primary_account_address or str(
            getattr(reader, "account_address", "") or ""
        )
        if not primary or not config.hedge_account_address:
            raise ValueError("both primary and hedge account addresses are required")
        if primary.lower() == config.hedge_account_address.lower():
            raise ValueError("executor cannot route orders to the primary account")
        dexes = []
        for symbol in config.symbols:
            dex, _ = split_execution_symbol(symbol)
            if dex and dex not in dexes:
                dexes.append(dex)
        self.gateway = FundingHedgeGateway(
            reader,
            HedgeAccountSettings(
                account_address=config.hedge_account_address,
                account_kind=config.hedge_account_kind,
                primary_address=primary,
                network=config.network,
                perp_dexs=tuple(dexes),
                http_timeout_seconds=config.http_timeout_seconds,
                action_expiry_seconds=config.action_expiry_seconds,
                max_order_slippage=float(config.max_order_slippage),
                margin_mode=config.hedge_margin_mode,
            ),
            env=self.env,
            exchange_factory=exchange_factory,
            wallet_factory=wallet_factory,
            shared_halt_client=shared_halt_client,
        )

    @property
    def hedge_address(self) -> str:
        return self.config.hedge_account_address

    def _validate_order(
        self,
        symbol: str,
        size: Decimal,
        cloid: str,
        *,
        require_allowlisted: bool,
    ) -> str:
        canonical = canonicalize_execution_symbol(symbol)
        if require_allowlisted and canonical not in self.config.symbols:
            raise ValueError(f"symbol {canonical!r} is not in FUNDING_HEDGE_SYMBOLS")
        if size <= 0:
            raise ValueError("order size must be positive")
        if not cloid.startswith("0x") or len(cloid) != 34:
            raise ValueError("cloid must be a 16-byte 0x-prefixed hex string")
        return canonical

    @staticmethod
    def _deadline_ms(submit_deadline: datetime) -> int:
        if submit_deadline.tzinfo is None or submit_deadline.utcoffset() is None:
            raise ValueError("submit_deadline must include a timezone")
        return int(submit_deadline.astimezone(timezone.utc).timestamp() * 1000)

    def open_hedge(
        self,
        symbol: str,
        signed_size: Decimal,
        cloid: str,
        *,
        submit_deadline: datetime,
    ) -> ExecutionResult:
        """Risk-increasing: passes the guard, the halt and the journal, or is not sent (accepted=False)."""
        canonical = self._validate_order(
            symbol, abs(signed_size), cloid, require_allowlisted=True
        )
        payload = self.gateway.open_hedge(
            canonical,
            signed_size,
            cloid,
            leverage=int(self.config.assumed_hedge_leverage),
            deadline_ms=self._deadline_ms(submit_deadline),
        )
        return _result(payload, abs(signed_size))

    def close_hedge(
        self,
        symbol: str,
        current_signed_size: Decimal,
        size: Decimal,
        cloid: str,
    ) -> ExecutionResult:
        """Reduce-only: never blocked by the guard or a halt (only a lost lease refuses it)."""
        if current_signed_size == 0:
            raise ValueError("current_signed_size must be non-zero for reduce-only close")
        canonical = self._validate_order(
            symbol, size, cloid, require_allowlisted=False
        )
        payload = self.gateway.close_hedge(canonical, current_signed_size, size, cloid)
        return _result(payload, size)
