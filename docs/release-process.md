# Release process

Blueprint ENG-09 (and the backend reliability rules of REL-05 that the
release path relies on). The pipeline is: commit, build, tests and scans,
evaluation gate, **staging on testnet**, **production**, monitoring with fast
rollback. This page says how a version is cut, how it moves between stages
and how it is rolled back in under five minutes without a redeploy.

## 1. Versions and the changelog

* The version is `[project] version` in [`pyproject.toml`](../pyproject.toml), a
  semantic version.
* Every version has an entry `## [x.y.z] - YYYY-MM-DD` in
  [`CHANGELOG.md`](../CHANGELOG.md); the convention is at the top of that file.
  Work not yet released goes under `## [Unreleased]`.
* Bump the **minor** version for any change a rollback switches (policy
  presets, prompt pins, model policy) or any schema migration, the **patch**
  version for a fix with no configuration change, the **major** version for a
  migration that cannot be rolled back.

## 2. The release manifest

```bash
python scripts/release/make_release.py            # writes deploy/releases/<version>/
python scripts/release/make_release.py --check    # CI and before every promotion
python scripts/release/make_release.py --print    # what the tree would produce
```

`deploy/releases/<version>/release.json` records:

| Field | Meaning |
|---|---|
| `version`, `created_at`, `changelog` | the release and its changelog anchor |
| `git_sha` | the commit the release was cut from (`--git-sha` to name another) |
| `image_digest` | `sha256:…` of the built image; `sha256:pending` until CI passes `--image-digest` |
| `policy.presets`, `policy_hash` | the canonical hash of every security policy preset (`market_agent/security/policy.py`) and a digest over them; `policy.releases_sha256` pins `security/policy/releases.json` |
| `prompt_pins` | the live pin from `prompts/live/ACTIVE` (release and bundle digest) and the SHA-256 of every prompt release file |
| `model_policy`, `model_policy_hash` | `config/model_policy.json` version and SHA-256; a byte copy sits next to the manifest as `model_policy.json` |
| `migrations` | the schema version of each migrated store |
| `config_version` | `cfg-…`, a digest of what a configuration rollback switches (policy hashes, live prompt pin, model policy) |

`--check` fails when a manifest is malformed, its snapshot does not match, a
released version has no changelog entry, the `pyproject.toml` version has no
manifest, or the newest manifest no longer describes the tree. The last one
is the usual failure after a policy, prompt, model-policy or migration
change: bump the version, add the changelog entry, run `make_release.py`.

A version that was promoted is immutable: `make_release.py` refuses to
rewrite it.

## 3. Stages

[`deploy/stages/stages.json`](../deploy/stages/stages.json) defines three stages.
Each loads a configuration overlay from `config/stages/` and runs the release
it is pinned to.

| Stage | Network | Policy preset | Overlay | How it runs |
|---|---|---|---|---|
| development | testnet, dry run | `dev` | [`config/stages/development.env`](../config/stages/development.env) | `docker compose -f deploy/docker/compose.yaml up` |
| staging | Hyperliquid **testnet**, testnet orders | `testnet` | [`config/stages/staging.env`](../config/stages/staging.env) | `docker compose -f deploy/docker/compose.yaml -f deploy/stages/compose.staging.yaml up -d` |
| production | mainnet | `shadow` until the go/no-go policy release, then `live` | [`config/stages/production.env`](../config/stages/production.env) | systemd units in `deploy/systemd/`; install the overlay's values in `/etc/agent-trader/agent-trader.env` |

Production starts in the `shadow` preset (go-live ladder stage 2). Moving to
`live` is a policy release with two approvers and the go/no-go sign-off
(blueprint section 12.1), followed by a release promotion.

## 4. Promotion

```bash
python scripts/release/promote.py promote 0.2.0 --to staging --by alice
python scripts/release/promote.py ran 0.2.0 --stage staging --hours 336 --by alice --evidence staging-run.json
python scripts/release/promote.py promote 0.2.0 --to production --by alice --scorecard scorecard.json
python scripts/release/promote.py verify        # chain and signatures
python scripts/release/promote.py status        # stage pins
```

Each command appends one line to `deploy/promotions.jsonl` and `promote`
updates the stage pin in `stages.json`; commit both. The file is append-only:
every line holds the SHA-256 of the previous one, and with
`RELEASE_PROMOTION_KEY_FILE` (an owner-only file of at least 32 bytes) an HMAC
made with the order journal's helper. A broken chain refuses new lines.

Production refuses a release unless:

1. its manifest passes the checks;
2. it was promoted to staging **and** a staging run of at least
   `min_prior_stage_hours` (336 h, the proposed two-week testnet run) is
   recorded for the same configuration version;
3. a scorecard is attached (its SHA-256 is recorded; a `release` or
   `release_version` field in it must name the release);
4. the record is signed, and only signed staging records count as evidence.

## 5. Rollback by configuration version (no redeploy)

Every process that reads policy, prompts and model policy (the backend, and
the trader once it calls the reload hook below) watches a
**configuration-version pointer**, a JSON file named by
`MARKET_AGENT_CONFIG_VERSION_FILE`:

```json
{"release": "0.1.0", "policy_preset": "shadow", "set_at": 1764400000.0, "set_by": "alice", "reason": "alert X"}
```

`policy_preset` is optional. The process re-reads the pointer on **SIGHUP**
(`systemctl reload agent-trader-trader agent-trader-backend`, or
`docker compose kill -s SIGHUP trader backend`) and every
`MARKET_AGENT_CONFIG_VERSION_CHECK_SECONDS` (default 30, at most 300). On a
change it checks the target release and then switches, under one lock and
together, `SECURITY_POLICY_PRESET`, `LIVE_PROMPT_RELEASE`,
`LIVE_PROMPT_RELEASE_DIGEST` and `MODEL_POLICY_PATH` (the release's model
policy snapshot). It writes `<pointer>.status/<process>.json` with the time it
applied the switch.

To roll back:

```bash
python scripts/release/promote.py rollback 0.1.0 --stage production \
  --pointer /opt/agent-trader/runtime/release/config-version.json \
  --by alice --reason "success rate below 90% for 5 minutes" \
  --pid "$(systemctl show -p MainPID --value agent-trader-trader)" --process trader
```

The command makes the same checks first, writes the pointer, signals the
processes, waits for the status file and records the rollback with its switch
time.

A pointer is **refused** (the process keeps running its current release,
readiness reports `config_version: degraded`, and the
`ConfigVersionPointerRejected` alert fires) when:

* the release manifest is missing or malformed, or its model policy snapshot
  does not match;
* the preset is not allowed for the process (live trading refuses `dev` and
  `shadow`; the `testnet` preset refuses mainnet);
* the preset's hash, computed from the policy files on the host, differs from
  the hash the release recorded. The pointer does not switch policy files: a
  release with different policy content needs a redeploy;
* the live prompt release is withdrawn or its digest differs;
* the switch would **loosen any risk limit** (leverage, notional ratios and
  caps, loss and drawdown limits, order rate, planned loss, symbol allowlist,
  environment overrides) and the target preset's hash is not an approved
  release in `security/policy/releases.json` (a `looser` release needs its
  `second_approver`). Rollbacks may always tighten.

### Drill

```bash
python scripts/release/rollback_drill.py              # offline: two releases from the tree, SIGHUP
python scripts/release/rollback_drill.py --no-signal  # periodic check only (worst case, about 30 s)
python scripts/release/rollback_drill.py --live --pointer <path> --to <version> --process trader --pid <pid>
```

The offline drill builds two releases from the working tree in a temporary
store, runs the same watcher the processes run, switches to the second
release and back and fails unless each switch completes in under 300 s. The
live drill switches running processes to `--to` and back. The test suite runs
the offline drill (`test_eng09_release.py`).

### Wiring the trader

The trader process must install the reload hook once at startup, before it
reads its policy, prompt pin or model policy:

```python
from market_agent.backend.config_version import install_config_version_reload; install_config_version_reload()
```

Code that needs one consistent configuration across several reads (a loop
iteration) holds `market_agent.backend.config_version.config_version_lock`
around it; a switch then waits for the iteration to end.

## 6. Backend behaviour during releases (REL-05)

* **Liveness** (`/health/live`, `/healthz`) depends on nothing: a trace-store
  outage never fails a request. Trace writes go through a bounded buffer;
  drops are counted in `market_agent_trace_events_dropped_total`
  (`BackendTraceEventsDropped`) and readiness reports `trace_store` or
  `shared_trace_state` as `degraded` without failing.
* **Handler timeouts**: `MARKET_AGENT_API_TIMEOUT_SECONDS` (default 30) and
  per-route `MARKET_AGENT_API_ROUTE_TIMEOUTS`
  (`"POST /v1/workflows=15; /v1/traces/*=5"`, first match wins). A handler
  past its timeout gets a 504; an async handler is cancelled, a synchronous
  one has its result discarded and can stop early with
  `market_agent.backend.api.request_deadline_exceeded(request)`.
* **Bounded streams**: every stream the backend writes is trimmed with
  `MAXLEN ~ MARKET_AGENT_REDIS_STREAM_MAXLEN` (dead-letter streams with
  `MARKET_AGENT_REDIS_DEAD_LETTER_MAXLEN`). A message that fails
  `MARKET_AGENT_REDIS_MAX_DELIVERY_ATTEMPTS` times, or fails terminally, moves
  to the topic's `:dead` stream (`BackendDeadLetterMessages`,
  `BackendDeadLetterStreamNotEmpty`).
* **Drain**: on SIGTERM the server stops accepting connections, then the task
  queue stops taking work, requeues tasks that had not started and gives
  running ones `MARKET_AGENT_DRAIN_DEADLINE_SECONDS` (default 20, inside the
  unit's 30 s stop timeout). A task still running at the deadline is fenced
  and its lease expires, so another worker recovers it.
* **Shared breaker state**: with Redis configured, the governed workflow's
  model circuit breakers share state across backend workers
  (`market_agent/workflow_circuit_breaker.py`, `RedisBreakerStore`); without
  Redis, or while it is down, each worker uses in-process state
  (`BackendSharedBreakerDegraded`).

Alert rules: [`ops/alerts/backend.rules.yml`](../ops/alerts/backend.rules.yml),
tested by `promtool test rules ops/alerts/backend.rules.test.yml`.
