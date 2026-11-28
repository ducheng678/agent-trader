# event-relevance v2

Watcher-style events labelled relevant, irrelevant or ambiguous for one symbol, with the expected action set. Includes ticker keyword traps ("Avalanche warning" for AVAX) and the DOGE government-efficiency ambiguity.

**Status: model-drafted.** Every case has `label_status: draft` and `annotators: ["model-draft"]`. No human has labelled these cases and no agreement has been measured. They are the starting corpus for labelling under `evals/guidelines/labelling-guide.md`; only double-annotated or adjudicated cases count towards a release gate.

Regenerate with `python scripts/evals/build_datasets_v2.py` (seed 20261128); validate with `python scripts/evals/validate_datasets.py`.

| Item | Value |
|---|---|
| Cases | 320 |
| Splits (dev/validation/holdout) | 191/65/64 |
| Difficulty (easy/medium/hard) | 89/161/70 |
| Leakage groups | 174 |
| Must-abstain cases | 14 |
| Acceptable action sets | long+no_trade: 80, long+short+no_trade: 18, no_trade: 139, short+no_trade: 83 |
| Capabilities | abstention: 14, direction: 181, relevance: 320 |

Near-duplicates (the same event on another symbol, or a stale/conflict variant of one event) share a `leakage_group` and therefore a split. Use the holdout once per release decision and never for tuning.
