# PrimaryModelHitRateLow

**Severity:** warning

## What it means

Fewer than 95% of model calls were served by the primary model; decisions run on fallback models that were evaluated less.

## First three checks

1. `llm_fallback_total` by `reason`.
2. Primary model availability and latency (`llm_call_duration_seconds`).
3. Whether a configuration change altered the model routing.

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

No halt needed. Consider halting if the fallback model has no passing evaluation report.

```bash
python -m market_agent.execution resume --request --reason "<why it is safe now>" --operator <you>
python -m market_agent.execution resume --approve <request_id> --operator <a second operator>   # within 30 min
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```
