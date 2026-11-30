---
id: playbook-funding-squeeze
title: Funding rate squeeze and crowded positioning playbook
as_of: 2026-11-29T00:00:00Z
valid_until: 2027-05-31T00:00:00Z
source: internal desk playbook, reviewed against journal outcomes
owner: trading-desk
kind: playbook
instruments: [BTC, ETH, SOL]
tags: [funding, funding rate, open interest, squeeze, liquidation, crowded, positioning, basis]
---

# Funding squeeze playbook

Perpetual funding is the price longs and shorts pay each other to keep the perp near the oracle. On Hyperliquid it is paid every hour. Extreme funding with rising open interest marks a crowded trade, and crowded trades unwind violently through liquidations.

## Recognising a crowded long

- Hourly funding above roughly three times its 30-day median, positive, for at least four consecutive hours.
- Open interest rising while price stalls or makes marginal new highs.
- Perp trading at a premium to the oracle that persists between funding times.
- Retail-facing headlines and social media celebrating the move.

A crowded short is the mirror image: persistently negative funding while price holds a range or grinds higher.

## What to do

1. Do not add to a position in the crowded direction. A long entry while funding is extreme pays the funding and carries squeeze risk.
2. A fade (short into a crowded long) needs a trigger: a 15-minute close back below the breakout level, or a funding reset after a liquidation cascade. Funding alone is not an entry signal.
3. Place the stop beyond the squeeze high; liquidation cascades overshoot, so use the low-liquidity stop multiple.
4. Expect the unwind to be fast. Take the first partial at 1R and let the trailing stop handle the rest.
5. After a cascade, funding normalises within a few hours. Re-entries in the original direction wait until funding is back near its median.

## Holding through funding times

- A position held through many funding times at extreme funding loses meaningfully even if price is flat. At 0.05% per hour a 5x position pays 6% of equity per day.
- The funding fee avoidance bot closes hedges before large payments; the agent itself does not time funding, but the playbook decision should account for the carry when the thesis needs more than a few hours.

## Invalidation

- Funding extremes driven by a single venue or a stale oracle are data problems, not crowding; confirm with the market snapshot's second price source.
- A fundamental catalyst (ETF approval, major listing) can keep funding high for days; fading it without a price trigger is not part of this playbook.
