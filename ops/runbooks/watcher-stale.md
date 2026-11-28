# WatcherSourceStale / WatcherTopTierSourceStale / WatcherSourceNeverSucceeded

**Severity:** warning (critical for top-tier sources in `WATCHER_TOP_TIER_SOURCES`)

## What it means

A source has had no successful poll for three of its poll intervals, or never succeeded since the watcher started. The trader is blind to that source.

## First three checks

1. `watcher_poll_failures_total{source=...}` by `reason` (error vs timeout) and the `[ERROR] polling ...` log lines for the source.
2. The source itself: site down, layout change, blocked by the proxy, or rate limited (`probe_protected_sources.py` for protected sources).
3. Watcher `/healthz` on 127.0.0.1:9311 and `watcher_polls_inflight`: a hung poll holds its slot until it returns.

Also useful: `curl -s http://127.0.0.1:9310/healthz` (trader) or `:9311/healthz` (watcher): `ok`, `last_loop_tick_age_seconds`, `halted`. Grafana dashboard **agent-trader operations** (`ops/dashboards/agent-trader.json`).

## Immediate action

For a top-tier source that the strategy depends on, consider `halt` until it is back, so the agent does not trade without the news it expects.

## Halt or flatten

```bash
python -m market_agent.execution status                         # current halt state and reason
python -m market_agent.execution halt --reason "<alert>: <what you saw>"
python -m market_agent.execution cancel-all --yes               # cancels every resting order, stops included
python -m market_agent.execution flatten --reason "<alert>" --yes   # halt + cancel all + close all at market
```

`halt` blocks every risk-increasing order in every process that reads the same
halt file (`TRADING_HALT_PATH`, default `runtime/trading_halt.json`); exits and
existing stops keep working. `cancel-all` and `flatten` only act with
`ENABLE_LIVE_TRADING=true` and otherwise print what they would do. Exit code 1
means a step failed: read the `failed` list and repeat or finish by hand on the
exchange.

## When to resume

When the source polls successfully again; restart the watcher if polls stay hung.

```bash
python -m market_agent.execution resume
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```
