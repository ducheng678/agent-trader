#!/usr/bin/env bash
# DEPRECATED. This script used to pkill the trader and the watchers. Killing
# the trader does not close positions or cancel orders: open positions are
# left on the exchange, protected only by whatever stops were already resting.
set -euo pipefail

cat >&2 <<'EOF'
kill_all.sh is deprecated and no longer kills anything (pkill leaves positions open).

To stop new risk immediately (every process honours the halt file; exits and stops keep working):
    python -m market_agent.execution halt --reason "why you are stopping"
    python -m market_agent.execution status

To close everything (halts, cancels every resting order, closes every position at market):
    python -m market_agent.execution flatten --reason "why" --yes

To stop the processes gracefully (the trader finishes its current loop iteration):
    Docker:  docker compose -f deploy/docker/compose.yaml stop
    systemd: sudo systemctl stop agent-trader-trader agent-trader-watchers agent-trader-backend

See deploy/README.md.
EOF
exit 1
