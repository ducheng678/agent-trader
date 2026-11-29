---
id: playbook-stops-and-sizing
title: Stop placement, position sizing and risk per trade playbook
as_of: 2026-11-29T00:00:00Z
valid_until: 2027-11-29T00:00:00Z
source: internal risk policy (market_agent/execution/risk_guard.py, blueprint Appendix C decisions)
owner: risk-owner
kind: playbook
instruments: [BTC, ETH, SOL]
tags: [stop loss, stop placement, atr, position size, sizing, risk per trade, leverage, r multiple, take profit]
---

# Stops and sizing playbook

The model proposes direction, entry, stop and confidence. Code decides size, leverage and whether an order may be placed. This playbook explains the rules the code enforces so that a proposal is placeable.

## Stop placement

- The stop is on the losing side of the entry: below for a long, above for a short. A stop on the wrong side makes the decision invalid.
- Distance is measured in ATR of the decision timeframe (15 minutes by default). Normal liquidity: 1.5-2.5 ATR. Low liquidity: 2.5-3 ATR (`config/instrument_market_profiles.json`).
- Put the stop beyond structure: the last swing, the release candle extreme, or the range edge that invalidates the thesis. A stop that merely fits the ATR band but sits inside structure gets run.
- The entry must be within max(2 ATR, 1.5%) of the mark; a level far from the mark is a different trade and the risk gate rejects it.
- The exchange holds a resting reduce-only stop for every open position. If it cannot be placed, the position is closed and trading halts (SAFE-04).

## Sizing

- Planned loss per trade is at most 1% of equity (`MAX_PLANNED_LOSS_RATIO`). Size equals planned loss divided by the stop distance in price.
- Leverage is at most 5x (`RISK_MAX_LEVERAGE`); position notional is at most 3x equity. When the stop is tight, the notional cap, not the planned loss, sets the size.
- The daily loss limit (3% from the day's starting equity) and the drawdown limit (10% from peak) trip a halt that a person must lift.
- Never move a stop further away to avoid a loss. Moving it closer, to lock profit, is allowed.

## R multiples and exits

- One R is the planned loss. A trade stopped at the planned stop is -1R; slippage can make it worse.
- The staged exit plan takes a partial at TP1 (around 1R in normal liquidity) and TP2 (around 2R), then moves the stop to reduce risk and trails the rest by ATR.
- Every closed trade is recorded with R multiple, PnL, holding time, maximum adverse and favourable excursion and exit reason. Lessons are promoted into memory only from these market-verified outcomes.

## When not to trade

- Confidence below the calibrated threshold, conflicting evidence, a stale or conflicting market snapshot, or an unprotected open position.
- Inside the no-entry windows of the macro release and FOMC playbooks.
