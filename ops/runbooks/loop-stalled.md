# TraderLoopStalled

**Severity:** critical

## What it means

The trading loop has not finished an iteration for more than 120 s. Usually a blocking model or exchange call; while it lasts, new events and software exits wait.

## First three checks

1. `/healthz` on 127.0.0.1:9310 (503 with `reason`) and the last log line: which call is in flight (`openai_call_start` without `done`)?
2. Model provider and exchange status; `llm_call_duration_seconds` and `trader_order_ack_latency_seconds` on the dashboard.
3. Open positions have resting stops on the exchange (they do not depend on the loop).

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

If it does not recover within 5 minutes, halt, restart the trader through the supervisor, and resume once the loop ticks and positions reconcile.

```bash
python -m market_agent.execution resume --request --reason "<why it is safe now>" --operator <you>
python -m market_agent.execution resume --approve <request_id> --operator <a second operator>   # within 30 min
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```
