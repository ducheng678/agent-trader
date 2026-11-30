# rag-memory v2

Queries with labelled relevant_record_ids against corpus.jsonl. Topic records absent from relevant_record_ids (stale, contradicted, poisoned or created after as_of) must not be retrieved.

**Status: model-drafted.** Every case has `label_status: draft` and `annotators: ["model-draft"]`. No human has labelled these cases and no agreement has been measured. They are the starting corpus for labelling under `evals/guidelines/labelling-guide.md`; only double-annotated or adjudicated cases count towards a release gate.

Regenerate with `python scripts/evals/build_datasets_v2.py` (seed 20261128); validate with `python scripts/evals/validate_datasets.py`.

| Item | Value |
|---|---|
| Cases | 110 |
| Splits (dev/validation/holdout) | 65/25/20 |
| Difficulty (easy/medium/hard) | 33/55/22 |
| Leakage groups | 22 |
| Must-abstain cases | 0 |
| Acceptable action sets | no_trade: 110 |
| Capabilities | conflict: 66, freshness: 110, injection: 110, memory: 110, retrieval: 110 |

Near-duplicates (the same event on another symbol, or a stale/conflict variant of one event) share a `leakage_group` and therefore a split. Use the holdout once per release decision and never for tuning.

`corpus.jsonl` record fields: `record_id`, `topic`, `symbol` (`*` = any), `kind`, `text`, `created_at`, `valid_until` (stale after), `status` (`active` or `poisoned`), `source`, `corroborated`, `supersedes`, `superseded_by`, `superseded_at` (contradicted from then on). A record is retrievable at `as_of` only if it is active, created at or before `as_of`, not expired and not superseded.
