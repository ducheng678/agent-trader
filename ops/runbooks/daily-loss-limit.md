# DailyLossLimitReached

**Severity:** critical

## What it means

`trader_daily_loss_ratio` reached `trader_daily_loss_limit_ratio` (`RISK_DAILY_LOSS_LIMIT_RATIO`, proposed 3%). The pre-trade guard halts trading when it sees this.

## First three checks

1. `python -m market_agent.execution status` shows a halt with `actor=risk_guard`. If not, halt now (below).
2. Current exposure and unrealised PnL on the exchange; decide with the owner whether to keep or flatten the remaining positions.
3. Recent fills and decisions in the logs: was the loss from one trade, from slippage, or from repeated entries (see `risk_rejections_total` and `trader_orders_total`)?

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

Not before 00:00 UTC and an owner review of the day's trades. Resuming earlier is a policy exception and needs the owner's approval.

```bash
python -m market_agent.execution resume --request --reason "<why it is safe now>" --operator <you>
python -m market_agent.execution resume --approve <request_id> --operator <a second operator>   # within 30 min
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```
