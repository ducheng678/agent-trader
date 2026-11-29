---
id: instrument-sol-perp
title: SOL perpetual instrument profile (Hyperliquid SOL-USD perp)
as_of: 2026-11-29T00:00:00Z
valid_until: 2027-05-31T00:00:00Z
source: Hyperliquid public documentation and info API meta endpoint, desk notes; verify specs against the live meta response before trading
owner: trading-desk
kind: instrument_profile
instruments: [SOL]
tags: [solana, sol, perpetual, contract-spec, funding, volatility, leverage]
---

# SOL perpetual

## Contract specification

- Venue: Hyperliquid perpetual futures, symbol `SOL`. Linear contract settled in USDC; size is quoted in SOL.
- Size precision (`szDecimals`): 2, so the smallest size step is 0.01 SOL. Prices carry at most 5 significant figures and at most `6 - szDecimals` decimals. The exchange minimum order notional is 10 USD.
- Maximum leverage published by the exchange has been around 20x for SOL. The risk policy caps the agent at 5x and 3x equity notional regardless.
- Mark price blends the oracle with the Hyperliquid book; SOL's oracle has fewer deep spot venues than BTC, so the mark can lag fast moves more.

## Funding mechanics

- Hourly funding with the same formula as the other perps: one eighth of an eight-hour premium-plus-interest rate, interest 0.01% per eight hours, cap 4% per hour.
- SOL funding swings more than BTC funding. Readings above +0.05% per hour appear during memecoin and ecosystem rallies and tend to precede sharp long liquidations.
- A negative SOL funding rate while price holds a range is a crowded short and a squeeze risk for short entries.

## Typical volatility (reference, recompute from candles)

- Realised volatility has mostly been 70-100% annualised, roughly 4-6% per day, about 1.6-2x BTC.
- The 15-minute ATR is commonly 0.5-1% of price.
- Gaps through stops are more frequent than on BTC or ETH, especially during low-liquidity windows; planned loss per trade must assume some slippage beyond the stop.
- Network incidents and validator outages have caused abrupt SOL-specific drops; treat a credible outage headline as a high-impact event for SOL only.

## Desk rules specific to SOL

- Size SOL positions from the stop distance in price, never by matching BTC notional; the 1% planned-loss cap per trade (`MAX_PLANNED_LOSS_RATIO`) does the sizing.
- Widen the low-liquidity stop multiple to the top of the configured range at weekends.
- Avoid entering SOL in the five minutes before a scheduled US macro release; spreads widen and the first move often reverses.
