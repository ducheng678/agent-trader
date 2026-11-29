---
id: postmortem-example-cpi-stop-run
title: Example post-mortem (illustrative) - ETH long stopped out ahead of a CPI release
as_of: 2026-11-29T00:00:00Z
valid_until: 2027-11-29T00:00:00Z
source: ILLUSTRATIVE EXAMPLE written to show the template; not a real trade
owner: trading-desk
kind: post_mortem
status: example
instruments: [ETH]
tags: [post-mortem, cpi, stop run, example, losing trade]
---

# Example post-mortem: ETH long stopped out ahead of CPI

This is an illustrative example of the template. It describes no real trade and is excluded from production retrieval (`status: example`).

## Summary

An ETH long was opened eight minutes before a CPI release on a breakout above the overnight range. The release was hot; ETH fell 2.4% in four minutes and the stop filled 0.3R beyond its price. Realised outcome: -1.3R, holding time 11 minutes, maximum favourable excursion +0.2R, exit reason stop loss.

## What went wrong

The entry broke the macro release playbook's rule against new entries in the 10 minutes before a release. The calendar row was confirmed; the decision did not cite it.

## Lessons and actions

- Lesson: entries inside the pre-release window carry gap risk beyond the stop.
- Action: cite the event calendar in every decision inside a release day; the knowledge retrieval now supplies the calendar row as evidence.
