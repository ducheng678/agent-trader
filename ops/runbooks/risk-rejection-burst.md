# RiskRejectionBurst

**Severity:** warning

## What it means

More than 5 orders in 10 minutes were refused by the pre-trade guard for the same `code`. The guard is doing its job, but the agent keeps proposing orders outside policy.

## First three checks

1. The `code` label: `trading_halted` (expected while halted), `leverage_limit`, `symbol_not_allowed`, `equity_unknown`, `risk_state_unavailable`, rate limit.
2. For `equity_unknown` or `risk_state_unavailable`: exchange reachability and the risk-guard state file (`RISK_GUARD_STATE_PATH`).
3. The decisions that produced the orders (logs by `trace_id`): a prompt or playbook regression?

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

No halt needed for a pure policy rejection. Halt if the rejections come from unknown equity or unreadable state, and resume once those read correctly.

```bash
python -m market_agent.execution resume --request --reason "<why it is safe now>" --operator <you>
python -m market_agent.execution resume --approve <request_id> --operator <a second operator>   # within 30 min
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```
