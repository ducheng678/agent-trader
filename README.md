# Auto Trade Runtime

This repository runs the market-news watcher stack, the Mihomo proxy layer, and the event-driven trading agent.

## Main Entry Points

Proxy:

```bash
scripts/proxy/start_mihomo.sh
```

Watcher:

```bash
nohup .venv/bin/python -u watch_free_sources_modular.py >> logs/watch_free_sources_console.log 2>&1 &
```

Trading agent:

```bash
nohup .venv/bin/python -u unified_market_agent.py >> logs/unified_market_agent_console.log 2>&1 &
```

The `>> logs/...` redirects above grow without bound. For the watcher, set
`WATCH_LOG_FILE` (with `WATCH_LOG_MAX_BYTES`, `WATCH_LOG_BACKUP_COUNT`) to get a
rotated file instead, or run it under `deploy/`, where journald or Docker
rotates the output. Per-source health: `python -m watchers.heartbeat`.

One-off operator scripts (watcher soak tests, protected-source probes,
read-only Hyperliquid account checks) live in `tools/`; see
[tools/README.md](tools/README.md).

## LLM Architecture

Two decision paths exist. The **live path** (`unified_market_agent.py` and the
`market_agent/agent_*.py` mixins) calls the single-prompt
`DiscretionaryLLMEngine` and places orders. The **governed workflow**
(`market_agent/workflow_*`) runs specialists under a Harness and produces a
trade intent; it decides live orders only when `DECISION_SOURCE=governed`
(see Safeguards below).

Trading decisions use OpenAI models. LangChain `ChatOpenAI` calls the
Responses API for structured output, web search, reasoning and chart-image
input on the live path; LangGraph orchestrates the passive event-judgment ->
conditional technical-pricing flow. Anthropic Claude is the second provider:
the evaluation judge uses it when `ANTHROPIC_API_KEY` is set, and the sentinel
adjudicator and guardian reviewer also need the optional `anthropic` package
(not in `requirements.lock`; without it they fail closed).
`market_agent/providers/` has an adapter for each provider, each SDK imported
lazily.

- **Model policy.** Every model ID, its per-token prices (with `price_as_of`,
  source and whether it was verified), and the effort setting live in
  `config/model_policy.json`. A fallback model serves in strict mode only with
  a signed evaluation report for (prompt digest, model ID).
- **Prompt releases.** Prompt text lives in `prompts/` and is verified against
  `prompts/MANIFEST.sha256`; a release moves draft -> shadow -> canary ->
  active, each step after shadow needing a passing evaluation report. See
  [docs/prompt-releases.md](docs/prompt-releases.md).

Existing `OPENAI_*` environment variables, startup commands, JSON Schemas,
and `DiscretionaryLLMEngine` callers remain compatible.

## Evaluation

Pull requests run the scripted smoke evaluation: the real governed workflow
with a deterministic scripted model (`market_agent.evaluation.factories:scripted_executor`).
It checks the pipeline and the gate; it is never release eligible.

A release decision needs the production executor on a host with model
credentials, the release suites on the holdout split, three runs per case and
an HMAC-signed report:

```bash
python -m market_agent.evaluation_cli run \
  --executor-factory market_agent.evaluation.factories:production_executor \
  --splits holdout --runs 3
```

Prompt activation (and canary) is refused without such a report for the
release's digest. Recorded results are always rejected by the release gate.

## Safeguards on the live path

These run on every order the live trader places, whatever the model says:

| Safeguard | Where | What it does |
| --- | --- | --- |
| Pre-trade risk guard | `market_agent/execution/risk_guard.py` | Checks every exposure-increasing order against leverage, notional, position, order-rate, daily-loss and drawdown limits (`RISK_*`); a breached loss limit halts trading |
| Halt and kill switch | `python -m market_agent.execution halt\|resume\|status\|cancel-all\|flatten` | A halt blocks risk increases on every path, including `web_trade` and the funding bot; closes are never blocked |
| Order journal | `market_agent/execution/order_journal.py` | Hash-chained, signed record of every order (mandatory in strict mode); startup reconciles unresolved orders and halts risk increases until resolved |
| Lost-response handling | `market_agent/exchange.py` | Client order IDs; an unconfirmed outcome is looked up, never resent, and halts trading if it stays unknown |
| Single instance | `market_agent/execution/process_guard.py` | One trader per account and network; SIGTERM stops at a loop boundary |
| Ingest Sentinel and data-only framing | `market_agent/security/ingest_sentinel.py`, `market_agent/security/framing.py` | Screens watcher events and news before they reach a prompt; untrusted text is wrapped as data |
| Action Guardian | `market_agent/security/action_guardian.py` | Vetoes risk-increasing intents; enforces on the governed path, runs in **shadow** (logs only) on the live path |
| Watchtower | `python -m market_agent.security.watchtower` | Separate detector process that can halt trading but never resume it |
| Startup validation | `market_agent/runtime_config.py` | The trader refuses to start with unsafe or contradictory safety settings |

The convergence bridge (`DECISION_SOURCE`, `market_agent/convergence/`)
chooses who decides: `legacy` (default, the single-prompt engine), `shadow`
(the governed workflow runs alongside and is journaled and compared, `python -m market_agent.convergence report`),
or `governed` (needs a policy `convergence` section and a Harness-verified
intent per risk-increasing order). Human approval with timeout-means-cancel
(`market_agent/approvals.py`) applies to the governed path only: on the live
path with `DECISION_SOURCE=legacy` there is no approval step.

## Install

Use Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock
```

`requirements.lock` is hash-locked and used everywhere (CI, Docker, systemd);
`requirements.txt` lists the direct dependencies it is compiled from.

System tools expected by the proxy scripts:

```text
bash
curl
tar
cron / crontab
flock
```

`scripts/proxy/start_mihomo.sh` downloads Mihomo automatically if `runtime/proxy/mihomo/mihomo` is missing.

## Required Configuration

Runtime configuration is read from `.env`.

Prompt caching is enabled by default. The stable system prompt remains the first input item, dynamic request context stays after it, and every Responses request receives a deterministic cache key derived from the model and request phase.

```env
OPENAI_PROMPT_CACHE_ENABLED=true
OPENAI_PROMPT_CACHE_KEY_PREFIX=market-agent
```

Important proxy keys:

```env
TROJANFLARE_SUBSCRIPTION_URL_1=...
TROJANFLARE_SUBSCRIPTION_URL_2=...
MIHOMO_MIXED_PORT=7897
MIHOMO_EXTERNAL_CONTROLLER=127.0.0.1:9097
MIHOMO_HEALTHCHECK_INTERVAL_SECONDS=3600
MIHOMO_PROVIDER_INTERVAL_SECONDS=43200
```

Truth Social watcher keys:

```env
TRUTHSOCIAL_TOKEN=...
TRUTHSOCIAL_HANDLES=realDonaldTrump,rapidresponse47
TRUTHSOCIAL_HTTP_PROXY=http://127.0.0.1:7897
TRUTHSOCIAL_HTTPS_PROXY=http://127.0.0.1:7897
PROXY_WATCHER_SOURCES=aaa,conference_board
```

The TruthSocial proxy group, healthcheck URL, and domain rules are auto-derived from watcher source URLs. You do not need to set `TRUTHSOCIAL_PROXY_SELECTOR_GROUP`, `TRUTHSOCIAL_PROXY_HEALTHCHECK_URL`, or `TRUTHSOCIAL_PROXY_RULE_DOMAINS` unless you intentionally want to override defaults.

`PROXY_WATCHER_SOURCES` enables the local Mihomo proxy for regular watcher sources that do not have their own source-specific proxy env. The source list is comma-separated and uses watcher source bases such as `aaa` and `conference_board`.
For these sources, repeated HTTP/proxy/TLS failures trigger the matching Mihomo selector to rotate nodes before retrying.

## Startup Order

Start Mihomo first:

```bash
scripts/proxy/start_mihomo.sh
```

Install the provider refresh cron:

```bash
scripts/proxy/install_mihomo_refresh_cron.sh
```

Start watchers:

```bash
nohup .venv/bin/python -u watch_free_sources_modular.py >> logs/watch_free_sources_console.log 2>&1 &
```

Start the trading agent in a separate process:

```bash
nohup .venv/bin/python -u unified_market_agent.py >> logs/unified_market_agent_console.log 2>&1 &
```

For supervised deployment (Docker compose for development, systemd units with
restart policy and health checks for production) see [deploy/README.md](deploy/README.md).

Do not leave the watcher or trading agent stdout/stderr attached to an interactive PTY. If terminal output is not consumed and the PTY buffer fills, writes to stdout/stderr can block the process main loop. For the watcher this can stop source polling and `events.jsonl` writes; for the agent this can stop reading new `events.jsonl` entries.

## Proxy Refresh Behavior

`scripts/proxy/render_mihomo_config.py` builds watcher instances without polling them, extracts source URLs such as `url`, `feed_url`, `target_url`, `base_url`, and `feed_urls`, then generates source-specific Mihomo groups and domain rules.

For TruthSocial this generates:

```text
TruthSocial Auto  -> url-test against https://truthsocial.com/
TruthSocial Proxy -> select group used by TruthSocial watchers
DOMAIN-SUFFIX,truthsocial.com,TruthSocial Proxy
```

`MIHOMO_HEALTHCHECK_INTERVAL_SECONDS` controls Mihomo url-test interval.

`MIHOMO_PROVIDER_INTERVAL_SECONDS` controls subscription-node refresh. The cron calls:

```bash
scripts/proxy/refresh_mihomo_if_due.sh
```

The cron runs hourly, but the script exits unless the provider interval has elapsed. When due, it:

```text
1. Re-renders Mihomo config from subscription URLs.
2. Tries to reload Mihomo through /configs?force=true.
3. Falls back to restarting Mihomo only if reload fails.
```

To remove the cron:

```bash
scripts/proxy/uninstall_mihomo_refresh_cron.sh
```

## Migration To A New Machine

1. Clone the repository.
2. Install Python dependencies with `python -m pip install --require-hashes -r requirements.lock`.
3. Copy or recreate `.env`.
4. Start Mihomo with `scripts/proxy/start_mihomo.sh`.
5. Install refresh cron with `scripts/proxy/install_mihomo_refresh_cron.sh`.
6. Start `watch_free_sources_modular.py`.
7. Start `unified_market_agent.py`.

To preserve watcher state, also migrate:

```text
data/free_sources_watch/state.json
data/free_sources_watch/events.jsonl
```

If you do not migrate those files, the watcher stack can still run, but warmup/seen-state behavior will be reset.

## Quick Checks

Check Mihomo is running:

```bash
cat runtime/proxy/mihomo/mihomo.pid
tail -50 runtime/proxy/mihomo/mihomo.log
```

Check the refresh cron:

```bash
crontab -l | grep AUTO_TROJANFLARE_MIHOMO
```

Run the focused proxy/watcher tests:

```bash
pytest -q market_agent_test_bundle/tests/test_truth_social_watcher_failover.py
```

Run the focused market-agent regression suite:

```bash
pytest -q \
  market_agent_test_bundle/tests/test_unified_market_agent_unit.py \
  market_agent_test_bundle/tests/test_unified_market_agent_adapters.py \
  market_agent_test_bundle/tests/test_unified_market_agent_state_machine.py \
  market_agent_test_bundle/tests/test_unified_market_agent_replay.py \
  market_agent_test_bundle/tests/test_unified_market_agent_passive_irrelevant_openai.py
```

## Production Backend

The agent runtime is decomposed into named modules for runtime, model routing, tool calling, prompt/context engineering, memory/state, RAG, and structured output. A FastAPI production backend adds authenticated asynchronous task submission, idempotency, SQLite WAL task/event persistence, a bounded TTL cache, bounded task admission, classified retries, a message-bus boundary, structured logs, health checks, and Prometheus metrics. The built-in executor is a single-process baseline; horizontal deployment requires the documented external database, cache, and broker adapters.

See [ARCHITECTURE.md](ARCHITECTURE.md) for module ownership, API contracts, configuration, and deployment replacement points, and [docs/PRODUCTION_BLUEPRINT.md](docs/PRODUCTION_BLUEPRINT.md) for the production plan and its status.

Run locally after installing the root requirements:

```bash
MARKET_AGENT_ENVIRONMENT=development MARKET_AGENT_API_TOKEN=local-token python -m market_agent.backend
```

The single `MARKET_AGENT_API_TOKEN` works only in an explicit development or
test environment. Staging and production (strict mode) need
`MARKET_AGENT_API_TOKENS_FILE` with per-principal scoped tokens; see
[config/production.env.example](config/production.env.example) and
[deploy/README.md](deploy/README.md).

### Governed Workflow API

`POST /v1/workflows` creates an asynchronous, Harness-governed workflow; the
status, cancellation, and event endpoints are `/v1/workflows/{run_id}`,
`/v1/workflows/{run_id}:cancel`, and `/v1/workflows/{run_id}/events`.
Supply the same `Idempotency-Key` to safely replay a submission. The response
always returns the original run trace on a replay; requests without that key
are intentionally independent runs.
It also returns `job_id` and `job_status_url`, which expose the asynchronous
result payload through the existing durable task API.

The API deliberately requires a deployment-owned `HarnessKernel`. Construct
the container with `BackendContainer.create(harness_kernel=kernel)`; it builds
the paired `HarnessWorkflowApplication` around the production runner. The
kernel's receipt issuer and signing capability must be provisioned by the
trusted execution host; the HTTP service returns `503` rather than create an
untrusted local replacement when that authority is absent.

For a workflow to reach a successful terminal state, the same trusted host
also supplies `harness_completion_candidate_factory`. It receives the immutable
request, validated workflow result, and current Harness view, and must return
the independently signed confidence/evidence candidate expected by the kernel.
Without it, the default is intentional fail-closed degradation to no-trade.

In staging and production, the legacy `POST /v1/tasks/generate_playbook`
compatibility route is disabled by default so it cannot bypass Harness control.
Set `MARKET_AGENT_LEGACY_PLAYBOOK_API_ENABLED=true` only for a deliberately
isolated compatibility deployment.

Deployment code should construct the trusted `HarnessKernel` and then call
`market_agent.backend.governed_app.create_governed_app(...)`. The normal
`python -m market_agent.backend` launcher is a development/legacy launcher and
does not fabricate the production signing authority. In staging or production,
set `MARKET_AGENT_HARNESS_HOST_FACTORY=your_package.host:create_bindings`; the
factory returns `HarnessHostBindings(kernel=..., completion_candidate_factory=...)`
and owns all HSM/KMS signing integration.
See [the host factory contract](docs/harness-host-factory.md) for the required
trust and evidence boundaries.
