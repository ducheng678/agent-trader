# UnprotectedPosition

**Severity:** critical

## What it means

A position has had no working stop for more than 10 seconds (SAFE-04: never a position without a working stop).

## First three checks

1. On the exchange: is the position open, and is there a reduce-only stop for its full size?
2. Trader logs for the stop placement attempt for that symbol (`place_reduce_only_tpsl_order`, stop failure audit events).
3. Exchange status and the trader's network: rejected orders, rate limits or timeouts in `trader_orders_total{outcome!~"accepted|filled"}`.

Also useful: `curl -s http://127.0.0.1:9310/healthz` (trader) or `:9311/healthz` (watcher): `ok`, `last_loop_tick_age_seconds`, `halted`. Grafana dashboard **agent-trader operations** (`ops/dashboards/agent-trader.json`).

## Immediate action

If a stop cannot be placed within a minute, flatten: `python -m market_agent.execution flatten --reason "unprotected position" --yes`.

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

After the stop failure cause is fixed and a stop placement has been verified on testnet or on a small position.

```bash
python -m market_agent.execution resume --request --reason "<why it is safe now>" --operator <you>
python -m market_agent.execution resume --approve <request_id> --operator <a second operator>   # within 30 min
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```
