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
python -m market_agent.evaluation.online review label <item> --label incorrect --reviewer <name> \
    --note "entered against a hawkish surprise" --expected-action no_trade
python -m market_agent.evaluation.online review export --events events.jsonl
```

Review 10 to 20% of decisions each week (the queue samples 15% of decisions it did not select for another reason)
plus every disagreement, large loss, no-trade on a big move, low-confidence trade, guardian veto and security verdict.
`export` writes `cases/<suite>-recorded/{cases.jsonl,manifest.json}` (evaluation-case-v2, `source_kind: recorded`):
single-annotated, or double-annotated when two reviewers agree. Only double-annotated cases count towards a release.
Copy confirmed failures into the offline set within a week.
