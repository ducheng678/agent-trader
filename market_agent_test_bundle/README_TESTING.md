# Test suite

`market_agent_test_bundle/tests/` holds the offline test suite for the live
trader (`unified_market_agent.py` and `market_agent/`), the governed workflow,
the backend, the security agents and the evaluation system. It runs in CI
(`.github/workflows/offline-evaluation.yml`, job `python-tests`) together
with `funding_fee_avoidance/tests` and `web_trade/backend/tests`.

## Running it

Install the hash-locked dependencies (Python 3.11):

```bash
python -m pip install --require-hashes -r requirements.lock
```

Run the whole offline suite from the repository root, exactly as CI does:

```bash
python -m pytest -q -p no:cacheprovider \
  market_agent_test_bundle/tests funding_fee_avoidance/tests web_trade/backend/tests
```

`pyproject.toml` sets the test paths, `--strict-markers`, a 300 s per-test
timeout and these markers:

| Marker | Meaning |
| --- | --- |
| `unit` | Offline, deterministic, no network (most tests) |
| `replay` | Deterministic replays of recorded sessions or market data |
| `live_provider` | Calls a real model provider; skipped unless `RUN_REAL_OPENAI_TESTS` and credentials are set |
| `live_testnet` | Talks to Hyperliquid testnet; skipped unless the `RUN_REAL_HYPERLIQUID_*` flags and a testnet account are set |
| `chaos` | Fault injection (kills, restarts, dropped connections) |

Select with `-m`, for example `-m "not chaos"`. The suite must not write into
the checkout: CI fails if `./runtime` exists afterwards, so tests use
`tmp_path`. `tests/conftest.py` sets `MARKET_AGENT_ENVIRONMENT=test`, which
keeps the strict production checks (`market_agent/security/environment.py`)
off unless a test turns them on.

Coverage has an 85% floor on `market_agent/execution` (the risk guard, halt,
order journal and reconciliation):

```bash
python -m pytest -q -p no:cacheprovider --cov=market_agent.execution market_agent_test_bundle/tests
```

## Where to look

Test files are named after the work item or module they cover, for example:

| Area | Files |
| --- | --- |
| Live trader state machine and replay | `test_unified_market_agent_*.py` |
| Risk guard, halt, journal, reconciliation | `test_execution_risk_guard.py`, `test_order_journal_completeness.py`, `test_sec_journal_*.py` |
| Governed workflow, Harness, approvals | `test_workflow_*.py`, `test_task*_*.py`, `test_agt_*.py` |
| Evaluation system | `test_eval*.py`, `test_executed_evaluation.py`, `test_review2_gate_*.py` |
| Security agents | `test_sec_*.py` |
| Prompt releases, model policy, docs checks | `test_agt09_*.py`, `test_agt10_*.py`, `test_agt11_*.py` |
| Convergence bridge and chaos scenarios | `test_convergence_bridge.py`, `test_chaos_suite.py` |

## Legacy bundle scripts

`run_all_tests.sh` and `replay_agent_harness.py` date from when this directory
was a standalone bundle. They still work against the repository's
`unified_market_agent.py` (or any copy named by `TARGET_MODULE_PATH`), and run
only the four original files: unit, state machine, replay and the
deterministic replay harness.

```bash
market_agent_test_bundle/run_all_tests.sh "$PWD/unified_market_agent.py"
python market_agent_test_bundle/replay_agent_harness.py --target "$PWD/unified_market_agent.py"
```

They are a quick smoke check, not a substitute for the full suite. Neither
the full suite nor these scripts call a real model or exchange: before any
live use, follow the dry-run, shadow and canary steps in
[docs/PRODUCTION_BLUEPRINT.md](../docs/PRODUCTION_BLUEPRINT.md).
