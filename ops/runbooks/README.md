# Runbooks

One runbook per alert in `ops/alerts/agent-trader.rules.yml`, `ops/alerts/watchers.rules.yml` and the other rule files listed below.

| Alert | Severity | Runbook |
|---|---|---|
| TradingHalted | critical | [trading-halted.md](trading-halted.md) |
| DailyLossLimitReached | critical | [daily-loss-limit.md](daily-loss-limit.md) |
| UnprotectedPosition | critical | [unprotected-position.md](unprotected-position.md) |
| PositionMismatchWithExchange | critical | [position-mismatch.md](position-mismatch.md) |
| RiskRejectionBurst | warning | [risk-rejection-burst.md](risk-rejection-burst.md) |
| TraderDown | critical | [process-down.md](process-down.md) |
| WatcherDown | critical | [process-down.md](process-down.md) |
| TraderLoopStalled | critical | [loop-stalled.md](loop-stalled.md) |
| TraderEventLagHigh | warning | [event-lag.md](event-lag.md) |
| WorkflowSuccessRateLow | critical | [workflow-success-rate.md](workflow-success-rate.md) |
| DecisionLatencyAboveTarget | warning | [decision-latency.md](decision-latency.md) |
| DecisionLatencyAboveBaseline | warning | [decision-latency.md](decision-latency.md) |
| TraderErrorRateHigh | warning | [error-rate.md](error-rate.md) |
| BackendErrorRateHigh | warning | [error-rate.md](error-rate.md) |
| ModelCallFailureRateHigh | critical | [model-call-failures.md](model-call-failures.md) |
| PrimaryModelHitRateLow | warning | [primary-model-hit-rate.md](primary-model-hit-rate.md) |
| ModelDailyCostAbove80Percent | warning / critical | [model-cost.md](model-cost.md) |
| ModelDailyBudgetExhausted | warning / critical | [model-cost.md](model-cost.md) |
| WatcherSourceStale (`watchers.rules.yml`) | warning (critical for top-tier sources in `WATCHER_TOP_TIER_SOURCES`) | [watcher-stale.md](watcher-stale.md) |
| WatcherTopTierSourceStale | warning (critical for top-tier sources in `WATCHER_TOP_TIER_SOURCES`) | [watcher-stale.md](watcher-stale.md) |
| WatcherSourceNeverSucceeded | warning (critical for top-tier sources in `WATCHER_TOP_TIER_SOURCES`) | [watcher-stale.md](watcher-stale.md) |
| WatcherSourceFailing, WatcherPollWorkerRestarts (`watchers.rules.yml`) | warning | [watcher-stale.md](watcher-stale.md) |
| SecurityBlockRateAboveBaseline | warning / critical | [security-verdicts.md](security-verdicts.md) |
| SecurityDeniedCapabilityBurst | warning / critical | [security-verdicts.md](security-verdicts.md) |
| DeadLetterStreamNotEmpty | warning | [dead-letter.md](dead-letter.md) |
| OnlineEvalJobStale, OnlineEvalConfidenceDrift, OnlineEvalNoTradeRateDrift, OnlineEvalAgreementRateDrop, OnlineEvalEventRelevanceDrift, OnlineEvalDirectionMixDrift, OnlineEvalCalibrationErrorHigh, OnlineReviewQueueBacklog (`online-evaluation.rules.yml`) | warning | [online-evaluation.md](online-evaluation.md) |

## Common tools

- `curl -s http://127.0.0.1:9310/healthz` (trader) or `:9311/healthz` (watcher): `ok`, `last_loop_tick_age_seconds`, `halted`.
- Trader logs (JSON when `LOG_FORMAT=json`): filter by `level` and `event`, then follow one `trace_id` from the watcher event to the order.
- Grafana dashboard **agent-trader operations** (`ops/dashboards/agent-trader.json`).
- Metrics: `curl -s http://127.0.0.1:9310/metrics` (trader), `:9311/metrics` (watcher).

## Security procedures

Not tied to a single alert:

- [incident-playbook.md](incident-playbook.md): classify, contain, communicate and review a security incident.
- [key-rotation.md](key-rotation.md): emergency rotation of the Hyperliquid agent wallet, model provider keys, Truth Social cookie, web_trade token, API tokens and journal/event signing keys.
