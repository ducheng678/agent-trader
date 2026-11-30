---
id: playbook-weekend-liquidity
title: Weekend and low-liquidity session playbook
as_of: 2026-11-29T00:00:00Z
valid_until: 2027-05-31T00:00:00Z
source: internal desk playbook, liquidity windows from config/instrument_market_profiles.json
owner: trading-desk
kind: playbook
instruments: [BTC, ETH, SOL]
tags: [weekend, low liquidity, thin book, asia session, holiday, spread, stop run, slippage]
---

# Low-liquidity playbook

Crypto trades around the clock, but depth does not. From Friday evening to Sunday evening New York time, on US holidays and in the late Asia session, books are thinner, spreads wider and moves on small flows larger.

## Rules

- Use the low-liquidity parameters of the instrument profile: wider stops (2.5-3 ATR), earlier partial profit (TP1 around 0.75R) and tighter trailing.
- Halve the planned loss for breakouts that start in a thin window; many weekend breakouts reverse when Europe opens on Monday.
- Do not trade a weekend move that is not confirmed by a second price source. A single-venue print in a thin book is a data risk.
- Expect stop runs around round numbers and recent highs and lows. Place stops beyond them, not on them.
- Funding still accrues every hour at weekends; a crowded weekend move is a squeeze candidate (see the funding squeeze playbook).

## Monday open

- The CME bitcoin futures gap between Friday's close and Monday's open is widely watched; price often trades back toward it, but this is a tendency, not a rule.
- Re-evaluate every weekend position before the US session opens on Monday and close those whose thesis depended on thin-market momentum.

## Holidays

- US market holidays thin liquidity in the same way. Macro data are not released, so the macro release playbook does not apply, but headline risk remains.
