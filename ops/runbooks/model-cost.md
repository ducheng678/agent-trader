# ModelDailyCostAbove80Percent / ModelDailyBudgetExhausted

**Severity:** warning / critical

## What it means

Model spend since 00:00 UTC (`llm_cost_usd_today`) passed 80% / 100% of `LLM_DAILY_BUDGET_USD`. Policy: a hard stop to no-trade at 100% (OBS-05 enforces it; until then, halt by hand).

## First three checks

1. Spend rate by agent and model on the dashboard: which agent drives it?
2. Event volume: a burst or a loop re-querying the same event (`trader_decisions_total`, event lag).
3. Retries and long prompts in the logs.

Also useful: `curl -s http://127.0.0.1:9310/healthz` (trader) or `:9311/healthz` (watcher): `ok`, `last_loop_tick_age_seconds`, `halted`. Grafana dashboard **agent-trader operations** (`ops/dashboards/agent-trader.json`).

## Immediate action

At 100%: `python -m market_agent.execution halt --reason "daily model budget exhausted"`.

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

After 00:00 UTC, or after the owner raises the budget as a signed configuration change.

```bash
python -m market_agent.execution resume --request --reason "<why it is safe now>" --operator <you>
python -m market_agent.execution resume --approve <request_id> --operator <a second operator>   # within 30 min
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```
