---
id: instrument-eth-perp
title: ETH perpetual instrument profile (Hyperliquid ETH-USD perp)
as_of: 2026-11-29T00:00:00Z
valid_until: 2027-05-31T00:00:00Z
source: Hyperliquid public documentation and info API meta endpoint, desk notes; verify specs against the live meta response before trading
owner: trading-desk
kind: instrument_profile
instruments: [ETH]
tags: [ether, ethereum, eth, perpetual, contract-spec, funding, volatility, leverage]
---

# ETH perpetual

## Contract specification

- Venue: Hyperliquid perpetual futures, symbol `ETH`. Linear contract settled in USDC; size is quoted in ETH.
- Size precision (`szDecimals`): 4, so the smallest size step is 0.0001 ETH. Prices carry at most 5 significant figures and at most `6 - szDecimals` decimals. The exchange minimum order notional is 10 USD.
- Maximum leverage published by the exchange has been around 25x for ETH. The agent never uses it: the risk policy caps leverage at 5x (`RISK_MAX_LEVERAGE`) and notional at 3x equity.
- Mark price is the oracle (weighted median of spot venues) blended with the Hyperliquid book; margin, liquidation and the entry band use the mark.

## Funding mechanics

- Hourly funding, one eighth of an eight-hour rate made of the premium over the oracle plus 0.01% per eight hours of interest. Positive funding means longs pay shorts; the exchange cap is 4% per hour.
- ETH funding usually tracks BTC but overshoots it when ETH-specific flows dominate, for example around staking or ETF headlines and large unlocks of liquid staking tokens.
- Funding is paid on notional at the mark. Check the hourly rate before holding a leveraged ETH position through several funding times.

## Typical volatility (reference, recompute from candles)

- Realised volatility has mostly been 55-80% annualised, roughly 3-4.5% per day, about 1.3x BTC.
- The 15-minute ATR is commonly 0.35-0.7% of price in the US session.
- ETH reacts to US macro releases with BTC but with a larger move, often 1.5-4% in the first hour after a surprise.
- Beta to BTC is typically 1.1-1.4; when BTC breaks a level on a macro release, ETH usually follows within minutes.

## Desk rules specific to ETH

- Use the same ATR stop multiples as BTC, applied to ETH's own ATR; never copy a BTC stop distance in percent.
- Do not hold an ETH and a BTC position in the same direction at full size each: the correlated exposure counts against the total notional cap.
- When ETH funding is more than twice BTC funding and open interest is rising, apply the funding squeeze playbook before adding to a long.
