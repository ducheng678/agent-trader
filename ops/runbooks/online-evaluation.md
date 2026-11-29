# Online evaluation: drift, calibration and the review queue

Alerts: OnlineEvalJobStale, OnlineEvalConfidenceDrift, OnlineEvalNoTradeRateDrift,
OnlineEvalAgreementRateDrop, OnlineEvalEventRelevanceDrift, OnlineEvalDirectionMixDrift,
OnlineEvalCalibrationErrorHigh, OnlineReviewQueueBacklog (`ops/alerts/online-evaluation.rules.yml`).

The daily job `python -m market_agent.evaluation.online run` (systemd
`agent-trader-online-eval.timer`) reads the convergence comparison store and
writes, under `runtime/evaluation/online/` (or `MARKET_AGENT_ONLINE_EVAL_DIR`):

- `weekly/shadow-<week>.md|json`: agreement rate, would-have-traded and the R outcome comparison, legacy vs governed, per ISO week;
- `review_queue.sqlite3`: this week's review items;
- `drift.json`: the drift metrics. The trader re-reads it before each `/metrics` scrape (`online_eval_*` gauges).

The windows are `recent` (last 24 hours) and `baseline` (the 7 days before).

## Triage

1. Open `drift.json` and the latest weekly report. Compare the `recent` and `baseline` windows for the metric that fired.
2. Check what changed in the window: prompt release (`evaluation_cli` trend), model routing, policy release, watcher sources, market regime (a macro release or a volatility spike is a legitimate cause).
3. **Confidence PSI / calibration ECE:** refit the calibrator and compare against the reference:
   `python -m market_agent.evaluation.calibration fit --shadow-store <store> --report-out runtime/evaluation/calibration/report.json`.
   Re-issue the confidence artifact only if the report is emitted (at least 200 samples and a holdout Brier no worse than the uncalibrated reference).
4. **No-trade rate / agreement drop:** read the governed no-trade reasons in the weekly report; label this week's disagreements in the review queue.
5. **Event relevance / direction mix:** check the watcher sources (`watcher_*` metrics) and the relevance judge.
6. **Job stale:** `systemctl status agent-trader-online-eval.service`; the store path is `SHADOW_STORE_PATH`.

## Weekly review

```
python -m market_agent.evaluation.online review list --status pending
python -m market_agent.evaluation.online review label <item> --label incorrect --token-file ~/.reviewer-token \
    --note "entered against a hawkish surprise" --expected-action no_trade
python -m market_agent.evaluation.online review adjudicate <item> --expected-action no_trade --token-file ~/.reviewer-token
python -m market_agent.evaluation.online review export --events events.jsonl
```

Reviewers are authenticated: the CLI takes the reviewer from `--token-file` (a secret whose SHA-256 is in the
reviewer's entry) or the effective OS user, mapped through the committed, code-owner-reviewed registry
`evals/reviewers.json` (one entry per real person; shared accounts are refused). Labels are append-only: a later
label or adjudication on an exported item invalidates the exported case (listed in `cases/invalidated.json` and
each manifest's `invalidated_case_ids`) and the next export issues it under a new `-r<revision>` case ID.

Review 10 to 20% of decisions each week (the queue samples 15% of decisions it did not select for another reason)
plus every disagreement, large loss, no-trade on a big move, low-confidence trade, guardian veto and security verdict.
`export` writes `cases/<suite>-recorded/{cases.jsonl,manifest.json}` (evaluation-case-v2, `source_kind: recorded`):
single-annotated, double-annotated when two distinct registered reviewers agree, or adjudicated (a third registered
reviewer agrees, or a registered reviewer who did not annotate records an adjudication). Only double-annotated and
adjudicated cases count towards a release, and `export --split holdout` refuses every case that is not adjudicated.
Copy confirmed failures into the offline set within a week.
