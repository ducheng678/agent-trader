#!/usr/bin/env bash
# DEPRECATED. This script used to start the trader and the watchers as
# unsupervised background processes: nothing restarted them, nothing checked
# their health, and two copies could run at once. Use deploy/ instead.
set -euo pipefail

cat >&2 <<'EOF'
run_all.sh is deprecated and no longer starts anything.

Start the stack with one of the supervised options in deploy/ (see deploy/README.md):

  Development (Docker Compose, orders are dry runs by default):
    docker compose -f deploy/docker/compose.yaml up -d --build

  Production (systemd):
    sudo systemctl start agent-trader-watchers agent-trader-trader agent-trader-backend

Both restart a crashed process and check its health. Run exactly one trader per account.
EOF
exit 1
