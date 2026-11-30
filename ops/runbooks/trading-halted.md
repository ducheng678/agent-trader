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
sudo -u agent-trader /usr/local/sbin/agent-trader-halt status
sudo -u agent-trader /usr/local/sbin/agent-trader-halt request --reason "<why it is safe now>" --operator <you>
sudo -u agent-trader /usr/local/sbin/agent-trader-halt approve <request_id> --operator <a second operator>  # within 30 min
sudo -u agent-trader /usr/local/sbin/agent-trader-halt list
curl -s http://127.0.0.1:9310/healthz    # expect "halted": false and a fresh loop tick
```

In development and test the same steps are `python -m market_agent.execution
resume --request|--approve|--list ... --operator <id>` (optionally with
`--operator-token-file`).

Clearing a halt is a **two-person, journaled** action (blueprint 6.5, administrative tier):

1. **Request.** The first operator runs `agent-trader-halt request --reason "..." --operator <id>`. Nothing is cleared yet; the command prints a `request_id`. The request is HMAC-signed with the halt-control key and records the requester's login uid.
2. **Approve.** A *different* registered operator, logged in as themselves (a different login uid), reviews the cause and the exchange state and runs `agent-trader-halt approve <request_id> --operator <id>`. Only this clears the halt, here and (through a signed `resumed` record) on every host that shares the lease's Redis.
3. `agent-trader-halt list` shows pending requests. A request expires after 30 minutes (`--ttl-minutes`, at most 4 hours) and is void as soon as the halt gains a cause: **every** halt is recorded and journaled, also one that arrives while already halted (its cause is appended to `causes` in the halt record), and it supersedes pending requests (`resume_superseded` in the journal). Make a new request that covers the new cause.

**Who you are** comes from the kernel, not from the command line or the environment: your audit login uid (`/proc/self/loginuid`, set at SSH/console login and unchanged by `sudo`), else the real uid, mapped to your entry in `ops/operators.json` through `os_users` (`market_agent/ops/invoker_identity.py`, shared with the exit-gate recorder). `SUDO_USER` is ignored. Strict mode refuses `--operator-token-file` (development and test only) and refuses to run as an operator's own account: the command must run through the helper, the only way to the halt-control key. An automatic actor name (`risk_guard`, `reconcile`, `reconcile_mismatch`, `failover`, ...) is never accepted as an operator: automatic halts are never resumed automatically.

**Shared halt (several hosts).** The halt and guard state in Redis are HMAC-signed with `SAFETY_STATE_KEY_FILE`. A deleted or missing halt key is **not** a resume: each host keeps its halt and writes it back. Only a signed `resumed` record that clears every cause of a host's halt, carrying the two-person approval (two operators, two login uids), clears it there. An unsigned or unapproved `resumed` record, or an unsigned halt record, halts every host (`actor=failover`, "unsigned or lacks a two-person approval"): check who can write Redis, then run the two-person resume. An unsigned guard state in Redis is ignored and replaced by the signed, more conservative local one.

### Production setup: the halt helper (once per host)

Operators never run the resume steps as themselves, and never get a general
`sudo -u agent-trader` (that would let anyone set `SUDO_USER`, read every
token file and the keys). They get exactly one sudoers rule for a root-owned
wrapper that runs `market_agent/execution/halt_helper.py` as the service user:

```bash
# Kernel login uids: pam_loginuid on SSH and console logins (the default on
# Debian/Ubuntu/RHEL), immutable after login (systemd's loginuid_immutable).
grep -l pam_loginuid /etc/pam.d/sshd /etc/pam.d/login
cat /proc/self/loginuid            # as an operator: your own uid, not 4294967295

# The halt-control key (signs requests and approvals) and the shared-safety key
# (signs the shared halt and guard state; the SAME file on every host).
for key in halt_control safety_state; do
  head -c 48 /dev/urandom | base64 | sudo install -o agent-trader -g agent-trader -m 0600 /dev/stdin /etc/agent-trader/keys/$key.key
done

# The wrapper: root-owned, operators cannot change it. It runs the helper with
# python -I (no PYTHON* variables, no user site); the helper loads only the
# root-owned /etc/agent-trader/agent-trader.env and stage.env.
sudo install -o root -g root -m 0755 /dev/stdin /usr/local/sbin/agent-trader-halt <<'SH'
#!/bin/sh
cd /opt/agent-trader || exit 2
exec /opt/agent-trader/.venv/bin/python -I -m market_agent.execution.halt_helper "$@"
SH

# One rule for the operators' group; env_reset (the sudo default) stays on.
sudo groupadd --system agent-trader-operators      # add each person in ops/operators.json
sudo install -o root -g root -m 0440 /dev/stdin /etc/sudoers.d/agent-trader-halt <<'SUDO'
Defaults!/usr/local/sbin/agent-trader-halt env_reset, !setenv
%agent-trader-operators ALL=(agent-trader) NOPASSWD: /usr/local/sbin/agent-trader-halt
SUDO
sudo visudo -c
```

Each operator's `os_users` entry in `ops/operators.json` names the account they
log in with. Two operators never share an account (the approval needs two
different login uids). An operator account must not be in the `agent-trader`
or `docker` group and must have no other sudo rule to `agent-trader` or root:
anyone who can act as the service user can read the keys and the halt file.
Development and test may still use `python -m market_agent.execution resume`
with `--operator-token-file`; strict mode refuses token files.


Every halt, request, approval, expiry and refusal is appended to the order journal with kind `halt_control` (`python -m market_agent.execution journal tail`). In strict mode (production, or live trading on) a request or approval whose journal entry cannot be written is refused and the halt stays. A halt set through the `TRADING_HALTED` environment flag cannot be resumed this way: remove the flag from the deployment.

Development and test only: `resume --single-operator --reason "..." --operator <name>` does both steps at once with a loud warning (still journaled, as `resume_single_operator`). Strict mode refuses it, and a bare `resume` is refused everywhere.
