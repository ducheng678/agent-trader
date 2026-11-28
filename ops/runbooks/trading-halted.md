# TradingHalted

**Severity:** critical

## What it means

`trader_halt_state` is 1: the halt file exists or `TRADING_HALTED` is set. Risk-increasing orders are refused; exits and stops still work. The halt is tripped by an operator, by the risk guard on a daily-loss or drawdown breach, or by a failed stop placement.

## First three checks

1. `python -m market_agent.execution status`: read `reason`, `actor` and `halted_at`. `actor=risk_guard` means a limit tripped it; `source=error` means the halt file is unreadable (fail-closed).
2. Open positions and resting stops on the exchange (dashboard *Position notional* and *Unprotected position seconds*). Every open position must have a working stop.
3. Trader logs around `halted_at` for the triggering event: `daily_loss_limit`, `max_drawdown`, stop-placement failure, or an operator command.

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

Resume only after the cause is understood and fixed, positions match the exchange, and every open position has a stop. A halt from `risk_guard` for a loss limit stays in place for the rest of the UTC day unless the owner approves otherwise.

```bash
python -m market_agent.execution resume
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```
