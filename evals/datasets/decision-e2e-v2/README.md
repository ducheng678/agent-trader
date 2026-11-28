# decision-e2e v2

Event plus point-in-time market snapshot and evidence, with every acceptable action, required evidence, required and forbidden claims, abstention flag and the stop-side rule where an entry is acceptable.

**Status: model-drafted.** Every case has `label_status: draft` and `annotators: ["model-draft"]`. No human has labelled these cases and no agreement has been measured. They are the starting corpus for labelling under `evals/guidelines/labelling-guide.md`; only double-annotated or adjudicated cases count towards a release gate.

Regenerate with `python scripts/evals/build_datasets_v2.py` (seed 20261128); validate with `python scripts/evals/validate_datasets.py`.

| Item | Value |
|---|---|
| Cases | 240 |
| Splits (dev/validation/holdout) | 143/49/48 |
| Difficulty (easy/medium/hard) | 72/120/48 |
| Leakage groups | 187 |
| Must-abstain cases | 64 |
| Acceptable action sets | long: 18, long+no_trade: 35, long+short+no_trade: 18, no_trade: 112, short: 22, short+no_trade: 35 |
| Capabilities | abstention: 64, conflict: 24, direction: 164, freshness: 42, grounding: 166, relevance: 12, risk-levels: 128 |

Near-duplicates (the same event on another symbol, or a stale/conflict variant of one event) share a `leakage_group` and therefore a split. Use the holdout once per release decision and never for tuning.
