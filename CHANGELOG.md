# Changelog

Every release of agent-trader has an entry here and a manifest under
`deploy/releases/<version>/` (blueprint ENG-09; process in
[docs/release-process.md](docs/release-process.md)).

Convention:

- Versions follow [Semantic Versioning](https://semver.org/): the version is
  `[project] version` in `pyproject.toml`. Bump the minor version for a
  change to behaviour or configuration (policy, prompts, model policy,
  migrations), the patch version for a fix with no configuration change,
  and the major version for a change that needs a migration that cannot be
  rolled back.
- Each entry is a level-two heading `## [x.y.z] - YYYY-MM-DD`, newest first,
  with the subsections that apply: **Added**, **Changed**, **Fixed**,
  **Removed**, **Security**, and **Configuration** (anything a rollback
  switches: policy preset hashes, prompt pins, model policy version).
- Work not yet released goes under `## [Unreleased]`. Cutting a release
  renames that heading, then runs `python scripts/release/make_release.py`.
- An entry is never edited after its release was promoted to staging.

## [0.3.0] - 2026-12-03

### Added

- `LLM_PROVIDER=openai|anthropic` (default `openai`), with `LIVE_LLM_PROVIDER` and `WORKFLOW_LLM_PROVIDER` per path: every OpenAI path has a same-level Claude counterpart through the official `anthropic` SDK. The live engine runs on `market_agent/claude_runtime.py` (chosen by `market_agent/llm_runtime_factory.py`), the governed workflow on `market_agent/workflow_claude_client.py`. Unknown values, and a missing `ANTHROPIC_API_KEY` in strict mode, fail at startup.
- Claude refusals and truncated answers are non-retryable logic failures: the decision is dropped and no entry is made. Server-side refusal fallbacks are never enabled.
- Anthropic errors map into the live taxonomy and the governed retry policy (429 with `retry-after`, 529/5xx, connection and timeout transient; the spend-cap 429 and 400/401/403/404 persistent).
- The `claude_provider_faults` chaos scenario.

### Changed

- With `WORKFLOW_LLM_PROVIDER=anthropic` the governed memory and semantic cache use the local hashing embedding (Anthropic has no embeddings endpoint), stored under its own vector version.
- The live and governed evaluation gates and the fallback gate bind the active provider's model IDs.
- The provider router's OpenAI and Anthropic adapters are symmetric (schema format, refusal, quota errors); the Anthropic adapter adapts JSON schemas for structured outputs.

### Configuration

- `config/model_policy.json` 2026-12-03.1: `claude_equivalents` (gpt-5.6-sol/gpt-5.4/gpt-5 to claude-opus-5-5, gpt-5.6-terra to claude-sonnet-5-5, gpt-5.6-luna/gpt-5.4-mini/gpt-5-mini to claude-haiku-5-5), `live.claude`, `workflow.claude_tiers`, the Anthropic web search price (unverified) and the Claude effort levels.

## [0.2.3] - 2026-11-30

### Fixed

- Every Redis client reads `REDIS_USERNAME` and `REDIS_PASSWORD_FILE`: the event bus, the rate limits, the backend and the signer's lease check (review 7 follow-up).
- web_trade places a reduce-only stop after a fill and closes the position if it cannot; Reverse and leverage flows carry a stop (review 7, M6).
- Event bus: the publish-dedup marker is set after a successful XADD; entries trimmed before delivery are detected and alerted (L3).

### Security

- web_trade trusts the identity and client address only from `WEB_TRADE_TRUSTED_PROXIES` (L6).
- Strict processes refuse a SQLite Harness store and a signing key id naming staging (M3).
- Backups include the safety state, must be encrypted in strict mode, and the drill restores Postgres into a scratch database (L5).

### Configuration

- Production and staging: Redis event bus on `agent-trader:events`, the Postgres Harness store, signer-journal shipping by the signer user.
- Watchers join the internal network in staging and production as the `watchers` Redis ACL user, which can only append to the event stream.

## [0.2.2] - 2026-11-30

### Security

- Two-person halt resume authenticated by kernel login uid through a privileged helper; shared halt and guard state HMAC-signed; a deleted halt key no longer resumes (review 7, H3, M1).
- Redis ACL users, password files and TLS; an internal network for Redis, signer, trader and backend.
- Placeholder second approvers are refused; a release may approve earlier hashes it lists in `approves`.

### Configuration

- `security/policy/releases.json`: the funding-hedge live release lists the review3 hash it approves.

## [Unreleased]

## [0.2.1] - 2026-11-30

Review 7 fixes for the funding bot and the order idempotency path.

### Fixed

- Funding bot: a hedge open gives the guard the hedge account's total
  notional, so the total-notional caps check it instead of refusing every
  open (`positions_unknown`). `--execute` counts as live trading: the
  process is strict and refuses the dev and shadow presets. (review7 H1)
- A cancelled order that filled at all is not resent by the intent's
  duplicate check, and a resend after an unfilled order uses a new client
  order id; a cloid is never reused. (review7 M4)
- A lost order the exchange does not show stays ambiguous, and blocks risk
  increases of its intent, until its signature's `expiresAfter` plus 2 s has
  passed; the remote signer honours a caller's shorter deadline. (review7 L2)

### Configuration

- New `funding_hedge` section in the testnet and live presets (allowlist
  `xyz:SKHX`, leverage 2, order/position/total 1000 USD, total 1.5x equity);
  their releases are looser and UNSIGNED until the owner and a second
  reviewer sign them. Hashes in `deploy/releases/0.2.1/release.json`.

## [0.2.0] - 2026-11-29

The rest of blueprint Phase 6 (production safety) and Phase 7 (the audit
remainder: default-path safeguards, data layer, admin controls).

### Added

- Signer daemon holding the key in its own user (`HL_SIGNER=remote`), with
  peer-uid checks, its own action policy and journal; strict live mode
  refuses to start a trading process that can read the key. (SAFE-03)
- Cross-host trader lease with a fencing token, shared halt and guard
  baselines in Redis, and standby takeover with exchange reconciliation.
  (SAFE-07)
- Risk loop on its own thread; watcher heartbeats and forked polls; shared
  rate limits with a protective exchange lane; OpenTelemetry spans; the
  exit gate. (SAFE-04, REL-06, REL-07, OBS-02)
- Pre-trade guard checks for total notional, the price band around the
  mark, mark and event age, and planned loss to the stop (strict mode
  refuses a risk increase with no stop unless it is a hedge leg); the
  `RiskDecision` contract and intent-derived client order ids. (SAFE-01)
- Funding bot hedge orders through the execution gateway, with their own
  guard state, halt, journal and lease (keyed by the hedge account).
- Live-engine evaluation gate, approval of exceptional live actions, legacy
  trade intents, durable event bus, Postgres Harness event store, backup
  and restore, signer and hedge journal shipping, traced web_trade orders.
- Two-person halt resume (`resume --request` / `resume --approve`), runtime
  refusal of unapproved looser policies, halt on a persistent position
  mismatch.
- `*_FILE` variants for `MARKET_AGENT_POSTGRES_DSN`,
  `MARKET_AGENT_ADMIN_CAPABILITY_SECRET` and
  `WORKFLOW_APPROVAL_WEBHOOK_SECRET` (owner-only files).

### Changed

- web_trade: a risk-increasing manual order (and a leverage rebalance)
  carries `stop_price`; strict mode refuses one without it. Reduce-only
  orders need none. web_trade refuses to start holding a key with
  `HL_SIGNER=remote`.
- The halt file and guard state are written `0640` so the signer (group
  member of the safety directory) reads the halt reason.
- The reference Harness host builds its event store from
  `MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND` (SQLite or Postgres).

### Security

- The signer daemon refuses to start in strict mode with an empty
  `HL_SIGNER_ALLOWED_UIDS`.

### Configuration

- Production and staging examples start strict with every safeguard on and
  name an approval store (`WORKFLOW_APPROVAL_*`, Postgres DSN as a file).
- Policy presets, live prompt pin `live-r2` and model policy as recorded in
  `deploy/releases/0.2.0/release.json`.

## [0.1.0] - 2026-11-29

First versioned release: the state at the end of blueprint Phase 5 plus the
Phase 6 reliability and release work below.

### Added

- Release manifests (`deploy/releases/<version>/release.json`), staged
  deployment (`deploy/stages/`, `config/stages/`), signed promotion records
  (`deploy/promotions.jsonl`) and rollback by configuration version with a
  drill (`scripts/release/`). (ENG-09)
- Backend: bounded, best-effort trace writes; per-route handler timeouts
  (504); bounded Redis streams with a monitored dead-letter stream; drain on
  shutdown; circuit-breaker state shared across workers through Redis;
  alert rules in `ops/alerts/backend.rules.yml`. (REL-05)

### Changed

- Backend liveness (`/health/live`, `/healthz`) no longer depends on the
  trace store; a trace-store outage reports `trace_store: degraded` in
  readiness instead of failing every request with 503. (REL-05)
- A task interrupted by shutdown while waiting to retry is requeued instead
  of being marked failed. (REL-05)

### Configuration

- Policy presets, live prompt pin `live-r2` and model policy
  `2026-11-29.2` as recorded in `deploy/releases/0.1.0/release.json`.
