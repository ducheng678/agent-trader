# Auto Trade Runtime

Market-news watchers, a Mihomo proxy layer, and an LLM trading agent that
places orders on Hyperliquid. The production plan and its status are in
[docs/PRODUCTION_BLUEPRINT.md](docs/PRODUCTION_BLUEPRINT.md); module ownership
is in [ARCHITECTURE.md](ARCHITECTURE.md).

## Processes

| Process | Command | Role |
| --- | --- | --- |
| Proxy | `scripts/proxy/start_mihomo.sh` | Mihomo proxy for watcher sources |
| Watchers | `python -u watch_free_sources_modular.py` | Poll news sources, publish signed events (file or Redis event bus) |
| Signer | `python -m market_agent.execution.signer` | Holds the Hyperliquid key and signs only allowed actions |
| Trader | `python -u unified_market_agent.py` | Decides and trades through the execution gateway |
| Backend | `python -m market_agent.backend` | Governed workflow API, approvals, metrics |

Production runs these under systemd or Docker Compose with a stage overlay
(development, staging on testnet, production); see
[deploy/README.md](deploy/README.md) and
[docs/release-process.md](docs/release-process.md). One-off operator scripts
are in [tools/](tools/README.md).

## Install

Python 3.11+:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock
```

`requirements.lock` is hash-locked and used everywhere (CI, Docker, systemd).
Configuration comes from the environment; every variable is documented in
`.env.example`, and the production template is
[config/production.env.example](config/production.env.example).

## How decisions are made

Two decision paths exist:

- **Live path** (default): `unified_market_agent.py` calls the single-prompt
  `DiscretionaryLLMEngine`.
- **Governed workflow** (`market_agent/workflow_*`): parallel specialists under
  a Harness that signs every completed run. It runs as `shadow` beside the live
  path, or decides when `DECISION_SOURCE=governed`, which needs a released
  policy `convergence` section and a verified, unexpired intent per order
  (`market_agent/convergence/`).

Model IDs, prices and effort settings live in `config/model_policy.json`.
OpenAI decides by default; `LLM_PROVIDER=anthropic` (or `LIVE_LLM_PROVIDER` /
`WORKFLOW_LLM_PROVIDER` for one path) serves every path with the same-level
Claude model through the `anthropic` SDK, with `ANTHROPIC_API_KEY` in `.env`.
Claude also serves the judge, sentinel adjudicator and guardian reviewer
whatever the provider.

| OpenAI model | Path | Claude equivalent |
|---|---|---|
| `gpt-5.4` | live active and passive decisions | `claude-opus-5-5` |
| `gpt-5.4-mini` | live fallback (non-decision phases) | `claude-haiku-5-5` |
| `gpt-5.6-sol` / `-terra` / `-luna` | governed tiers | `claude-opus-5-5` / `claude-sonnet-5-5` / `claude-haiku-5-5` |
| `gpt-5` / `gpt-5-mini` | price lookups | `claude-opus-5-5` / `claude-haiku-5-5` |
| `text-embedding-3-small` | governed memory, semantic cache | none: local hashing embedding (Anthropic has no embeddings endpoint) |

A Claude model needs its own signed evaluation reports before it may serve in
strict mode. Prompts are sealed release
bundles in `prompts/`, promoted draft → shadow → canary → active only with a
signed evaluation report ([docs/prompt-releases.md](docs/prompt-releases.md)).

## Safeguards

Every order path (live trader, governed executor, `web_trade`, funding bot)
goes through the execution gateway in `market_agent/execution/`:

| Safeguard | Where | What it does |
| --- | --- | --- |
| Pre-trade risk guard | `market_agent/execution/risk_guard.py` | Caps from the active policy preset: leverage, order, position and total notional, symbol allowlist, entry band against mark, mark and event age, planned loss to the stop, order rate, daily loss and drawdown (which halt). Every check is journaled as a risk decision |
| Halt | `python -m market_agent.execution halt\|status\|resume\|cancel-all\|flatten` | A halt blocks risk increases everywhere, shared across hosts; clearing it needs two operators (`resume --request` / `--approve`). Exits are never blocked |
| Order journal | `market_agent/execution/order_journal.py` | Hash-chained, signed record of every order, shipped off-host; startup reconciles unresolved orders |
| Idempotent orders | `market_agent/execution/gateway/` | Client order IDs derived from the intent, looked up before sending; a lost response is never resent |
| Separate signer | `market_agent/execution/signer/` | The trader never holds the key; the signer enforces its own caps, expiries and the lease token |
| Lease | `market_agent/execution/lease.py` | One active trader per account across hosts (fencing token); a standby reconciles before trading |
| Ingest Sentinel | `market_agent/security/ingest_sentinel.py` | Screens events before they reach a prompt; untrusted text is framed as data |
| Action Guardian | `market_agent/security/action_guardian.py` | Vetoes risk-increasing intents; enforces on the governed path, runs in **shadow** (logs only) on the live path |
| Human approval | `market_agent/approvals.py` | Reversals, new symbols, above-envelope size and single low-trust triggers wait for an approval step on both paths; a timeout cancels |
| Budgets and rate limits | `market_agent/ops/budget_ledger.py`, `market_agent/ops/rate_limit.py` | An exhausted model budget stops new entries; exits keep a reserved exchange lane |
| Watchtower | `python -m market_agent.security.watchtower` | Separate detector that can halt but never resume |

Strict mode (any environment not explicitly `development` or `test`) takes
limits only from the signed policy preset (`security/policy/`) and refuses to
start with missing keys, an unsigned looser policy release, or unsafe settings.

## Evaluation

```bash
# Offline, deterministic (CI): the real governed workflow with a scripted model
python -m market_agent.evaluation_cli run \
  --datasets evals/fixtures/scripted-smoke-v2/manifest.json \
  --executor-factory market_agent.evaluation.factories:scripted_executor \
  --script evals/fixtures/scripted-smoke-v2/scripts.json \
  --thresholds evals/fixtures/scripted-smoke-v2/thresholds.json --runs 3

# Release decision: production executor, holdout split, signed report
python -m market_agent.evaluation_cli run \
  --executor-factory market_agent.evaluation.factories:production_executor \
  --splits holdout --runs 3
```

Scripted and recorded results are never release eligible. The dry-run exit
gate (blueprint section 12.1) is `python -m market_agent.ops.exit_gate check`.

## Tests

```bash
python -m pytest -q -p no:cacheprovider \
  market_agent_test_bundle/tests funding_fee_avoidance/tests web_trade/backend/tests
cd web_trade/frontend && npm test
python scripts/chaos/run.py
```

CI also runs ruff, mypy, the security workflow (pinned actions, secret and
dependency scans, threat-model surface lock, policy diff) and promtool on
`ops/alerts/`.

## Proxy

`scripts/proxy/render_mihomo_config.py` derives source-specific Mihomo groups
and domain rules from the watcher source URLs (for example a `TruthSocial
Proxy` group for `truthsocial.com`). Key settings:

```env
TROJANFLARE_SUBSCRIPTION_URL_1=...
MIHOMO_MIXED_PORT=7897
MIHOMO_EXTERNAL_CONTROLLER=127.0.0.1:9097
MIHOMO_HEALTHCHECK_INTERVAL_SECONDS=3600
MIHOMO_PROVIDER_INTERVAL_SECONDS=43200
PROXY_WATCHER_SOURCES=aaa,conference_board
```

`scripts/proxy/install_mihomo_refresh_cron.sh` installs an hourly cron that
re-renders and reloads Mihomo once the provider interval has elapsed
(`scripts/proxy/uninstall_mihomo_refresh_cron.sh` removes it). Sources in
`PROXY_WATCHER_SOURCES` rotate proxy nodes after repeated network failures.

Run watchers and the trader under a supervisor, not attached to an
interactive terminal: a full PTY buffer blocks their main loops. When moving
hosts, keep `data/free_sources_watch/state.json` and `events.jsonl` to preserve
watcher state.

## Backend

A FastAPI service with scoped per-principal tokens
(`MARKET_AGENT_API_TOKENS_FILE` in strict mode), durable tasks, approvals and
Prometheus metrics. For local development:

```bash
MARKET_AGENT_ENVIRONMENT=development MARKET_AGENT_API_TOKEN=local-token python -m market_agent.backend
```

`POST /v1/workflows` starts a Harness-governed workflow (status, cancel and
events under `/v1/workflows/{run_id}`; replay-safe with `Idempotency-Key`).
The Harness kernel, receipt signer and completion-candidate factory come from
`MARKET_AGENT_HARNESS_HOST_FACTORY`; the reference implementation is
`deployment.host:create_bindings` ([docs/harness-host-factory.md](docs/harness-host-factory.md)).
Without trusted bindings the service fails closed to no-trade.
