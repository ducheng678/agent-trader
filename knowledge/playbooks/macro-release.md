---
id: playbook-macro-release
title: Macro data release playbook (CPI, PCE, payrolls)
as_of: 2026-11-29T00:00:00Z
valid_until: 2027-05-31T00:00:00Z
source: internal desk playbook, reviewed against journal outcomes
owner: trading-desk
kind: playbook
instruments: [BTC, ETH, SOL]
tags: [cpi, pce, inflation, payrolls, nfp, jobs, macro, release, event]
---

# Macro data release playbook

Applies to scheduled US releases that move crypto: CPI and core CPI, PCE, non-farm payrolls and the unemployment rate. The release time comes from the event calendar (`knowledge/calendar/`), never from a headline that claims a release is coming.

## Before the release

1. Confirm the release time from a calendar row whose status is `confirmed`. A `tentative` or missing row means no pre-positioning.
2. Do not open a new position in the 10 minutes before the release. Spreads widen and the first print often runs stops in both directions.
3. Existing positions keep their resting stops. Do not tighten a stop into the release; slippage on a gap is larger than the saved risk.
4. Note the consensus and the prior reading. The surprise against consensus, not the level, drives the move.

## Reading the print

- A hot inflation print (core CPI or core PCE at least 0.1 percentage point above consensus month on month) has usually pushed BTC down 1-3% within the first hour, with ETH and SOL falling further.
- A cool print has usually produced a smaller, slower rally; fades by the US close are common.
- A strong payrolls number with rising wages behaves like a hot inflation print; a weak one with a rising unemployment rate is mixed, because growth fears can offset rate-cut hopes.
- Revisions to prior months matter. A headline beat with a large downward revision is not a clean beat.
- Cross-check the number on the official source (BLS for CPI and payrolls, BEA for PCE). A watcher event without a verified source is unconfirmed and cannot be traded on its own.

## Entering after the release

1. Wait for the first 15-minute candle to close. Trading the first seconds is not part of this playbook.
2. Enter in the direction of the surprise only if the 15-minute candle closes beyond the pre-release range and the move is confirmed by BTC when trading ETH or SOL.
3. The stop goes beyond the opposite side of the release candle and at least 1.5 ATR from entry; if that makes the planned loss exceed 1% of equity, reduce size, never widen the risk cap.
4. Take the first partial at 1R and move the stop to reduce the loss at TP1 (the staged exit plan handles this).
5. If price returns inside the pre-release range within an hour, the thesis failed; close rather than wait for the stop.

## Things that invalidate the trade

- The number conflicts between two sources, or the official page is not yet updated.
- The move is driven by an unrelated headline at the same time (geopolitics, an exchange incident).
- Funding is already extreme in the trade direction, which makes a squeeze against the entry likely.

## Review

Every trade taken under this playbook is recorded with its R multiple and exit reason by the outcome recorder; the weekly review compares hot-print and cool-print outcomes and updates the numbers above.
