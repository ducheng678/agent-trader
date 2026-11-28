"""Fill simulation from the candle tape.

Assumptions (also written into every report):

* **Entry** is a market (taker) order at the open of the first bar that opens at or
  after the decision time, moved against the trader by the slippage model.
* **Slippage** = ``slippage_bps`` of price plus ``range_fraction`` of the fill bar's
  high-low range, always adverse, applied to market entries, stop exits and timed exits.
  Take-profit exits are resting limit orders: filled at the target, no slippage, maker fee.
* **Stops and targets** are checked bar by bar from the entry bar on. A bar that opens
  beyond the stop (a gap) fills at the open, not the stop. If the stop and the target
  both lie inside one bar's range the stop is assumed to fill first (conservative).
  On the entry bar, only the part of the bar after the open is known, which the same
  rule covers.
* **Fees** are a fraction of fill notional. Defaults are Hyperliquid's base tier for
  perpetuals (tier 0, no staking discount, no referral): taker 0.045%, maker 0.015%.
* **Funding** accrues at each funding print strictly after entry and at or before exit:
  ``-side * size * price * rate`` where ``price`` is the last close at the print and
  ``side`` is +1 long / -1 short (longs pay positive funding). Hyperliquid prints hourly.
* **Partial fills are not modelled**: every order fills in full at the simulated price.
  Size is bounded by the production sizing and guard, so for liquid perps at these
  notionals full fills are a reasonable simplification; thin books are not covered.
* A position is closed at the close of the bar where ``max_holding`` is reached, or at
  the last bar of the tape, as a taker order with slippage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from market_agent.backtest.tape import Candle, Tape

HYPERLIQUID_BASE_TAKER_FEE = 0.00045
HYPERLIQUID_BASE_MAKER_FEE = 0.00015


@dataclass(frozen=True)
class FeeModel:
    taker_fee_rate: float = HYPERLIQUID_BASE_TAKER_FEE
    maker_fee_rate: float = HYPERLIQUID_BASE_MAKER_FEE

    def fee(self, notional_usd: float, *, maker: bool) -> float:
        return abs(notional_usd) * (self.maker_fee_rate if maker else self.taker_fee_rate)


@dataclass(frozen=True)
class SlippageModel:
    slippage_bps: float = 2.0
    range_fraction: float = 0.0

    def adverse_offset(self, price: float, bar: Candle) -> float:
        return price * self.slippage_bps / 1e4 + self.range_fraction * max(0.0, bar.high - bar.low)


@dataclass
class SimulatedTrade:
    event_id: str
    symbol: str
    side: str
    size: float
    entry_time_ms: int
    entry_reference: float
    entry_fill: float
    entry_slippage_usd: float
    stop: float
    take_profit: Optional[float]
    exit_time_ms: int
    exit_price: float
    exit_reason: str
    exit_slippage_usd: float
    entry_fee_usd: float
    exit_fee_usd: float
    funding_usd: float
    gross_pnl_usd: float
    net_pnl_usd: float
    mae_price: float
    mfe_price: float
    bars_held: int

    @property
    def sign(self) -> float:
        return 1.0 if self.side == "long" else -1.0

    @property
    def fees_usd(self) -> float:
        return self.entry_fee_usd + self.exit_fee_usd

    def as_dict(self) -> dict[str, Any]:
        return {key: getattr(self, key) for key in self.__dataclass_fields__}


def _funding_between(tape: Tape, symbol: str, side_sign: float, size: float, start_ms: int, end_ms: int) -> float:
    total = 0.0
    for print_ in tape.funding(symbol):
        if start_ms < print_.time <= end_ms:
            price = tape.last_close_at_or_before(symbol, print_.time)
            if price is None:
                continue
            total += -side_sign * size * price * print_.rate
    return total


def simulate_trade(
    *,
    tape: Tape,
    event_id: str,
    symbol: str,
    side: str,
    size: float,
    entry_bar_index: int,
    entry_reference: float,
    stop: float,
    take_profit: Optional[float],
    fees: FeeModel,
    slippage: SlippageModel,
    max_holding_ms: int,
) -> SimulatedTrade:
    bars = tape.candles(symbol)
    sign = 1.0 if side == "long" else -1.0
    entry_bar = bars[entry_bar_index]
    entry_offset = slippage.adverse_offset(entry_bar.open, entry_bar)
    entry_fill = entry_bar.open + sign * entry_offset
    entry_time = entry_bar.open_time
    deadline = entry_time + max_holding_ms if max_holding_ms > 0 else None

    exit_price: Optional[float] = None
    exit_reason = ""
    exit_slip_usd = 0.0
    exit_time = entry_time
    maker_exit = False
    worst = entry_fill
    best = entry_fill
    held = 0
    last_index = entry_bar_index

    def stop_hit(bar: Candle) -> bool:
        return bar.low <= stop if side == "long" else bar.high >= stop

    def tp_hit(bar: Candle) -> bool:
        if take_profit is None:
            return False
        return bar.high >= take_profit if side == "long" else bar.low <= take_profit

    # A fill already through the stop (gap or slippage past it) is stopped at once.
    if (side == "long" and entry_fill <= stop) or (side == "short" and entry_fill >= stop):
        exit_offset = slippage.adverse_offset(entry_fill, entry_bar)
        exit_price = entry_fill - sign * exit_offset
        exit_slip_usd = exit_offset * size
        exit_reason = "stop_through_fill"
        exit_time = entry_bar.open_time
        worst = min(worst, exit_price) if side == "long" else max(worst, exit_price)
        held = 1
    else:
        for idx in range(entry_bar_index, len(bars)):
            bar = bars[idx]
            last_index = idx
            held += 1
            first = idx == entry_bar_index
            if side == "long":
                worst = min(worst, bar.low)
                best = max(best, bar.high)
            else:
                worst = max(worst, bar.high)
                best = min(best, bar.low)
            if stop_hit(bar):
                gapped = (bar.open <= stop) if side == "long" else (bar.open >= stop)
                base = bar.open if (gapped and not first) else stop
                exit_offset = slippage.adverse_offset(base, bar)
                exit_price = base - sign * exit_offset
                exit_slip_usd = exit_offset * size
                exit_reason = "stop_gap" if (gapped and not first) else ("stop_and_target_same_bar_stop_first" if tp_hit(bar) else "stop")
                exit_time = bar.close_time
                break
            if tp_hit(bar):
                gapped = take_profit is not None and ((bar.open >= take_profit) if side == "long" else (bar.open <= take_profit))
                exit_price = bar.open if (gapped and not first) else float(take_profit or 0.0)
                maker_exit = True
                exit_reason = "take_profit"
                exit_time = bar.close_time
                break
            if deadline is not None and bar.close_time >= deadline:
                exit_offset = slippage.adverse_offset(bar.close, bar)
                exit_price = bar.close - sign * exit_offset
                exit_slip_usd = exit_offset * size
                exit_reason = "max_holding"
                exit_time = bar.close_time
                break
        if exit_price is None:
            bar = bars[last_index]
            exit_offset = slippage.adverse_offset(bar.close, bar)
            exit_price = bar.close - sign * exit_offset
            exit_slip_usd = exit_offset * size
            exit_reason = "end_of_tape"
            exit_time = bar.close_time

    entry_notional = size * entry_fill
    exit_notional = size * exit_price
    entry_fee = fees.fee(entry_notional, maker=False)
    exit_fee = fees.fee(exit_notional, maker=maker_exit)
    funding = _funding_between(tape, symbol, sign, size, entry_time, exit_time)
    gross = sign * (exit_price - entry_fill) * size
    net = gross - entry_fee - exit_fee + funding
    mae = abs(worst - entry_fill)
    mfe = abs(best - entry_fill)
    return SimulatedTrade(
        event_id=event_id,
        symbol=symbol,
        side=side,
        size=size,
        entry_time_ms=entry_time,
        entry_reference=entry_reference,
        entry_fill=entry_fill,
        entry_slippage_usd=entry_offset * size,
        stop=stop,
        take_profit=take_profit,
        exit_time_ms=exit_time,
        exit_price=exit_price,
        exit_reason=exit_reason,
        exit_slippage_usd=exit_slip_usd,
        entry_fee_usd=entry_fee,
        exit_fee_usd=exit_fee,
        funding_usd=funding,
        gross_pnl_usd=gross,
        net_pnl_usd=net,
        mae_price=mae,
        mfe_price=mfe,
        bars_held=held,
    )
