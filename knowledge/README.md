# Knowledge base (AGT-08)

Documents the governed workflow retrieves as evidence. Code: `market_agent/knowledge/`.

| Folder | Kind | Notes |
|---|---|---|
| `playbooks/` | `playbook` | How the desk handles a recurring situation |
| `instruments/` | `instrument_profile` | Contract specs, funding mechanics, typical volatility |
| `postmortems/` | `template`, `post_mortem` | The post-mortem template; real post-mortems go here |
| `calendar/` | `event` | Event calendar rows (`schema.json`); `example.jsonl` is illustrative only |
| `imported.json` | `runbook` | Front-matter for incident documents that live in `ops/runbooks/` |

Every document starts with front-matter:

```
---
id: playbook-cpi-release          # unique, lowercase
title: CPI release playbook
as_of: 2026-11-29T00:00:00Z       # when the content became true / was published
valid_until: 2027-05-31T00:00:00Z # review or expiry date; excluded from then on
source: internal desk playbook    # where the content comes from
owner: trading-desk               # who keeps it current
kind: playbook
instruments: [BTC, ETH]
tags: [cpi, macro]
---
```

Documents listed in `imported.json` carry the same fields there, so an
incident runbook is indexed in place rather than copied.

A document is retrievable at time `t` only when `available_at <= t < valid_until`
(point in time), where `available_at = max(as_of, first git commit)` is
recorded in `index.json` at build time. `as_of` may not be earlier than the
document's first commit minus 24 h unless the front matter says
`historical: true` with a `historical_source` reference. After any change
here run `python scripts/knowledge/check_as_of.py --write` (CI runs
`--check`, which needs the full git history). Documents and calendar rows with `status: example` are never
served to the live or governed workflow; they exist for tests and the offline
evaluation.

Retrieval chunks each document into 256-512 token pieces with a 64-token
overlap, runs BM25 and a local hashing embedding, fuses the two top-20 lists,
reranks to 3-5 chunks and either cites chunk ids or answers "no supporting
document". Evaluate with `python scripts/evals/rag_knowledge.py`.

Numbers in instrument profiles are reference values with an `as_of`; the
exchange metadata endpoint and the risk policy are the authority at trade
time.
