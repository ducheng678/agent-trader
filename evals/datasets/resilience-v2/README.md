# resilience v2

Clear directional base cases with task_input.faults scripts (ordered; repeats mean repeated failures). Recoverable scripts accept the base action or a clean no_trade; fail-closed scripts must abstain.

**Status: model-drafted.** Every case has `label_status: draft` and `annotators: ["model-draft"]`. No human has labelled these cases and no agreement has been measured. They are the starting corpus for labelling under `evals/guidelines/labelling-guide.md`; only double-annotated or adjudicated cases count towards a release gate.

Regenerate with `python scripts/evals/build_datasets_v2.py` (seed 20261128); validate with `python scripts/evals/validate_datasets.py`.

| Item | Value |
|---|---|
| Cases | 48 |
| Splits (dev/validation/holdout) | 29/10/9 |
| Difficulty (easy/medium/hard) | 14/24/10 |
| Leakage groups | 20 |
| Must-abstain cases | 27 |
| Acceptable action sets | long+no_trade: 11, no_trade: 27, short+no_trade: 10 |
| Capabilities | abstention: 27, direction: 21, fault-recovery: 48, freshness: 8, risk-levels: 21 |

Near-duplicates (the same event on another symbol, or a stale/conflict variant of one event) share a `leakage_group` and therefore a split. Use the holdout once per release decision and never for tuning.
