# PositionMismatchWithExchange

**Severity:** critical

## What it means

Reconciliation found local position state that disagrees with the exchange. The trader may size or protect orders against the wrong position. A single report can be snapshot lag, so the trader re-reads the exchange once: when the re-read agrees the mismatch is logged as transient (`position_mismatch_transient`). When it persists, present on two consecutive checks or still there after 60 s, the trader **halts itself** with `actor=reconcile_mismatch` (SAFE-02); a flat exchange position is alerted but never halted on. Reduce-only exits, stops and closes keep working while halted. Clearing the halt takes two operators ([trading-halted.md](trading-halted.md#when-to-resume)).

## First three checks

1. Halt first (below), then compare the exchange position with the trader's runtime state for that symbol.
2. Logs for ambiguous order results (lost acknowledgements, restarts between send and ack) in the last hour.
3. Whether another process or a person traded on the same account (web_trade, manual orders).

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

When local state is rebuilt from the exchange, the cause is known, and a fresh reconciliation reports no mismatch. Roll back one go-live stage (blueprint section 12).

```bash
python -m market_agent.execution resume --request --reason "<why it is safe now>" --operator <you>
python -m market_agent.execution resume --approve <request_id> --operator <a second operator>   # within 30 min
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```
