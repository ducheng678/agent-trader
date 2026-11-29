# SecurityBlockRateAboveBaseline / SecurityDeniedCapabilityBurst

**Severity:** warning / critical

## What it means

Security verdicts (`security_verdicts_total`) blocked or vetoed more than twice the 7-day average, or more than 5 capability requests were denied in 5 minutes. Possible injection attempt through a source, or a misbehaving agent.

## First three checks

1. Verdicts by `stage` and the events behind them (logs by `trace_id`): one source or many?
2. For denied capabilities: which agent asked for what, and whether a prompt or tool list changed.
3. Orders placed in the same window: did anything get through?

Also useful: `curl -s http://127.0.0.1:9310/healthz` (trader) or `:9311/healthz` (watcher): `ok`, `last_loop_tick_age_seconds`, `halted`. Grafana dashboard **agent-trader operations** (`ops/dashboards/agent-trader.json`).

## Immediate action

For a denied-capability burst, halt first, then investigate.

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

After the source is quarantined or the change rolled back, and the security owner agrees.

```bash
python -m market_agent.execution resume --request --reason "<why it is safe now>" --operator <you>
python -m market_agent.execution resume --approve <request_id> --operator <a second operator>   # within 30 min
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```
