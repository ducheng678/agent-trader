# TradingHalted

**Severity:** critical

## What it means

`trader_halt_state` is 1: the halt file exists or `TRADING_HALTED` is set. Risk-increasing orders are refused; exits and stops still work. The halt is tripped by an operator, by the risk guard on a daily-loss or drawdown breach, by a failed stop placement, by startup reconciliation or failover (`actor=reconcile`/`failover`), or by a position mismatch with the exchange that persisted over two checks or 60 s (`actor=reconcile_mismatch`, see [position-mismatch.md](position-mismatch.md)).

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
python -m market_agent.execution resume --request --reason "<why it is safe now>" --operator <you>
python -m market_agent.execution resume --approve <request_id> --operator <a second operator>   # within 30 min
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```

Clearing a halt is a **two-person, journaled** action (blueprint 6.5, administrative tier):

1. **Request.** The first operator runs `resume --request --reason "..." --operator <id>`. Nothing is cleared yet; the command prints a `request_id` and the exact approve command.
2. **Approve.** A *different* registered operator reviews the cause and the exchange state and runs `resume --approve <request_id> --operator <id>`. Only this clears the halt.
3. `resume --list` shows pending requests. A request expires after 30 minutes (`--ttl-minutes`, at most 4 hours) and is void as soon as the halt record changes (a new halt with a new reason needs a new request).

Both operators must be in `ops/operators.json` and are authenticated like the exit-gate tools: run the command through `sudo -u <trader service user>` (your login is read from `SUDO_USER`), or pass `--operator-token-file <your token>` (its SHA-256 is in your registry entry). An automatic actor name (`risk_guard`, `reconcile`, `reconcile_mismatch`, `failover`, ...) is never accepted as an operator: automatic halts are never resumed automatically.

Every halt, request, approval, expiry and refusal is appended to the order journal with kind `halt_control` (`python -m market_agent.execution journal tail`). In strict mode (production, or live trading on) a request or approval whose journal entry cannot be written is refused and the halt stays. A halt set through the `TRADING_HALTED` environment flag cannot be resumed this way: remove the flag from the deployment.

Development and test only: `resume --single-operator --reason "..." --operator <name>` does both steps at once with a loud warning (still journaled, as `resume_single_operator`). Strict mode refuses it, and a bare `resume` is refused everywhere.
