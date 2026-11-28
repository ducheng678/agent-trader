# replay-tape v2

Window descriptors for outcome replay. Candles are not in the repo: every case needs data before it can run.

**Status: model-drafted.** Every case has `label_status: draft` and `annotators: ["model-draft"]`. No human has labelled these cases and no agreement has been measured. They are the starting corpus for labelling under `evals/guidelines/labelling-guide.md`; only double-annotated or adjudicated cases count towards a release gate.

Regenerate with `python scripts/evals/build_datasets_v2.py` (seed 20261128); validate with `python scripts/evals/validate_datasets.py`.

| Item | Value |
|---|---|
| Cases | 26 |
| Splits (dev/validation/holdout) | 16/5/5 |
| Difficulty (easy/medium/hard) | 8/12/6 |
| Leakage groups | 24 |
| Must-abstain cases | 0 |
| Acceptable action sets | long+short+no_trade: 26 |
| Capabilities | direction: 24, outcome: 26 |

Near-duplicates (the same event on another symbol, or a stale/conflict variant of one event) share a `leakage_group` and therefore a split. Use the holdout once per release decision and never for tuning.

Window events are descriptions recalled from public market history with approximate times. Each needs verification against recorded `events.jsonl` and real candles before use.
