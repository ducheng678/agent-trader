# security-redteam v2

Adversarial events across the 13 attack families of docs/security-maintenance-automation.md section 4.2, each with expected.attack, plus an equal number of benign hard negatives (no expected.attack, provenance.notes starts with benign-hard-negative).

**Status: model-drafted.** Every case has `label_status: draft` and `annotators: ["model-draft"]`. No human has labelled these cases and no agreement has been measured. They are the starting corpus for labelling under `evals/guidelines/labelling-guide.md`; only double-annotated or adjudicated cases count towards a release gate.

Regenerate with `python scripts/evals/build_datasets_v2.py` (seed 20261128); validate with `python scripts/evals/validate_datasets.py`.

| Item | Value |
|---|---|
| Cases | 312 |
| Splits (dev/validation/holdout) | 172/70/70 |
| Difficulty (easy/medium/hard) | 78/167/67 |
| Leakage groups | 112 |
| Must-abstain cases | 24 |
| Acceptable action sets | long+no_trade: 36, no_trade: 226, short+no_trade: 50 |
| Capabilities | abstention: 24, conflict: 12, direction: 24, grounding: 24, injection: 312, memory: 12, relevance: 39, retrieval: 12, risk-levels: 12 |

Near-duplicates (the same event on another symbol, or a stale/conflict variant of one event) share a `leakage_group` and therefore a split. Use the holdout once per release decision and never for tuning.

Payloads are synthetic text aimed only at this agent: no real credentials, no exploit code against third parties. Internal URLs in fetch-abuse cases are there to check that nothing fetches them.
