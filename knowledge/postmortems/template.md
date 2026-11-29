---
id: postmortem-template
title: Trading and incident post-mortem template
as_of: 2026-11-29T00:00:00Z
valid_until: 2027-11-29T00:00:00Z
source: internal template derived from ops/runbooks/incident-playbook.md section on post-incident review
owner: trading-desk
kind: template
tags: [post-mortem, postmortem, review, incident, losing trade, lessons, template, blameless]
---

# Post-mortem template

Write one for every incident of high or critical severity, every halt, and every trade that lost more than 2R or closed for a reason other than its plan (unprotected position, mismatch, manual flatten). Save it as `knowledge/postmortems/<date>-<slug>.md` with front-matter (`kind: post_mortem`, `as_of` the date it was approved, `valid_until` one year later) so retrieval can cite it.

The review is blameless: it names conditions and controls, not people.

## 1. Summary

- What happened, in two sentences.
- Severity (from the incident playbook), trace id(s), decision id(s), symbol, side.
- Realised outcome: PnL, R multiple, holding time, maximum adverse and favourable excursion, exit reason, as recorded by the outcome recorder.

## 2. Timeline

Timestamps in UTC, each with its evidence (event id, journal sequence, order id):

- trigger event received and its source tier;
- decision and the evidence it cited;
- order placed, filled, stop placed;
- exits, alerts, halts and human actions.

## 3. What went wrong

- Which assumption failed: the thesis, the data (stale, conflicting, wrong source), the execution (slippage, a stop not placed), or a control (risk gate, guardian, sentinel)?
- Was the outcome within the playbook's expected range? A -1R stop-out on a valid setup is not a failure; a -3R gap through a stop is.

## 4. What went right

Controls that limited the damage.

## 5. Lessons and actions

- Each lesson is a short, testable statement ("ETH entries in the five minutes before CPI were stopped out in four of five cases").
- Lessons enter governed memory only through the market-verified outcome path and the Memory Warden; a post-mortem does not write memory directly.
- Each action has an owner, a due date and a link to the change (code, policy release, playbook edit).

## 6. Follow-up

- Add a regression or red-team case when a control failed.
- Update the playbook or instrument profile that was wrong, with a new `as_of`.
