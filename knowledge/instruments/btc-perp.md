---
id: instrument-btc-perp
title: BTC perpetual instrument profile (Hyperliquid BTC-USD perp)
as_of: 2026-11-29T00:00:00Z
valid_until: 2027-05-31T00:00:00Z
source: Hyperliquid public documentation and info API meta endpoint, desk notes; verify specs against the live meta response before trading
owner: trading-desk
kind: instrument_profile
instruments: [BTC]
tags: [bitcoin, btc, perpetual, contract-spec, funding, volatility, leverage]
---

# BTC perpetual

## Contract specification

- Venue: Hyperliquid perpetual futures, symbol `BTC`. The contract is linear: profit and loss are settled in USDC and the position size is quoted in BTC.
- Collateral: USDC cross or isolated margin. The agent trades one symbol per process and treats the account as cross margin.
- Size precision (`szDecimals`): 5, so the smallest size step is 0.00001 BTC. Prices may carry at most 5 significant figures and at most `6 - szDecimals` decimals. Orders below 10 USD notional are rejected by the exchange.
- Maximum leverage published by the exchange has been around 40x for BTC. This number changes and is not the agent's limit: the risk policy caps leverage at 5x (`RISK_MAX_LEVERAGE`) and position notional at 3x equity, and the executor uses the lower of the two.
- Mark price combines the oracle price (a weighted median of large spot venues) with the Hyperliquid order book. Margining, liquidation and the agent's entry band all use the mark, not the last trade.

## Funding mechanics

- Funding is exchanged every hour between longs and shorts. The hourly rate is one eighth of an eight-hour rate built from the premium of the perp over the oracle plus an interest component of 0.01% per eight hours.
- A positive rate means longs pay shorts. Funding is capped at 4% per hour by the exchange; in practice BTC funding sits between roughly -0.01% and +0.03% per hour outside of squeezes.
- A sustained positive rate with rising open interest marks a crowded long. The funding squeeze playbook (`playbook-funding-squeeze`) covers how the desk trades that state; the funding-fee-avoidance bot closes hedges before a large payment.
- Funding is charged on position notional at the mark, so a 5x position pays five times the rate on equity.

## Typical volatility (reference, recompute from candles)

- Realised volatility has mostly been 40-65% annualised, which is roughly 2-3.5% per day and 0.5-1% per hour in normal sessions.
- The 15-minute ATR is commonly 0.25-0.5% of price in the US session and lower in the Asia session and at weekends.
- Scheduled US macro releases (CPI, payrolls, FOMC) routinely move BTC 1-3% within the first hour; see the macro release playbook.
- Liquidity thins between Friday evening and Sunday evening US time; spreads widen and stop runs are more common. See `playbook-weekend-liquidity`.

## Desk rules specific to BTC

- Stops sit beyond the 15-minute structure and at least 1.5 ATR from entry in normal liquidity, 2.5 ATR in low liquidity (`config/instrument_market_profiles.json`).
- The entry must be within max(2 ATR, 1.5%) of the mark; the governed risk gate enforces this.
- BTC leads ETH and SOL during macro shocks; a BTC stop-out during a macro event is treated as information for open ETH and SOL positions.
