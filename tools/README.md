# tools/

One-off operator and debugging scripts, moved out of the repository root
(blueprint ENG-08). None of them is started by `deploy/` (systemd units or
Docker Compose); the deployed entry points stay at the top level:

| Entry point (top level) | Started by |
|---|---|
| `unified_market_agent.py` | `deploy/systemd/agent-trader-trader.service`, `deploy/docker/compose.yaml` |
| `watch_free_sources_modular.py` | `deploy/systemd/agent-trader-watchers.service`, `deploy/docker/compose.yaml` |

Run a tool from the repository root, either as a module or as a file (both
put the repository on `sys.path`):

```bash
python -m tools.soak_all_watchers --help
python tools/soak_all_watchers.py --help
```

| Tool | What it does | Touches |
|---|---|---|
| `soak_all_watchers.py` | Polls every configured watcher for a number of rounds and writes a JSON pass/fail summary under `WATCH_OUTPUT_DIR` | Network (news sources) |
| `gate_then_run_live_watchers.py` | Runs the soak above as a gate and, if few enough rounds fail, starts `watch_free_sources_modular.py` detached with its output in a log file. Development only: production starts the watcher from `deploy/` | Network, starts a process |
| `probe_protected_sources.py` | One-shot probe of the sources behind a proxy or login (Truth Social, BLS, DOL, IRNA, Bloomberg); see `ops/runbooks/watcher-stale.md` | Network (proxy) |
| `soak_protected_sources.py` | Repeats `probe_protected_sources.py` for several rounds and summarises the results | Network (proxy) |
| `watch_truth_print.py` | Standalone Truth Social printer using `truthbrush` (legacy; the fleet uses `watchers/truth_social_*`) | Network, Truth Social credentials |
| `hyperliquid_account_debug.py` | Read-only dump of a Hyperliquid account: role, clearinghouse state, portfolio, sub-accounts and vaults | Hyperliquid info API, `HL_ACCOUNT_ADDRESS` |
| `check_hyperliquid_all_positions_fixed.py` | Read-only list of every open Hyperliquid position for an address | Hyperliquid info API, `HL_ACCOUNT_ADDRESS` |

None of these scripts places orders. They read `.env` like the rest of the
repository; see `.env.example` for the variables each one reads.

Add a new one-off script here rather than at the top level, and list it in
this table.
