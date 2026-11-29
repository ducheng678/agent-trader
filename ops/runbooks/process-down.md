# TraderDown / WatcherDown

**Severity:** critical

## What it means

Prometheus cannot scrape the status endpoint: the process died, hung, or the status server failed to bind (`TRADER_STATUS_PORT` / `WATCHER_STATUS_PORT`).

## First three checks

1. Is the process running (`pgrep -af unified_market_agent.py`, `pgrep -af watch_free_sources_modular.py`) and what did the supervisor log?
2. The last log lines before it stopped (exception, OOM, SIGTERM).
3. If the trader is down with open positions, confirm the stops are resting on the exchange.

Also useful: `curl -s http://127.0.0.1:9310/healthz` (trader) or `:9311/healthz` (watcher): `ok`, `last_loop_tick_age_seconds`, `halted`. Grafana dashboard **agent-trader operations** (`ops/dashboards/agent-trader.json`).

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

Restart through the supervisor. A second trader refuses to start while the leader lock is held, so check for a stale instance first. Confirm `/healthz` is `ok`.

```bash
python -m market_agent.execution resume --request --reason "<why it is safe now>" --operator <you>
python -m market_agent.execution resume --approve <request_id> --operator <a second operator>   # within 30 min
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```
