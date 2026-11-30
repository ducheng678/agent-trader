# Release process

Blueprint ENG-09 (and the backend reliability rules of REL-05 that the
release path relies on). The pipeline is: commit, build, tests and scans,
evaluation gate, **staging on testnet**, **production**, monitoring with fast
rollback. This page says how a version is cut, how it moves between stages
and how it is rolled back in under five minutes without a redeploy.

> **Production refuses to start until the policy loosenings are signed (SEC-13, blueprint 6.5).**
> A strict process (production-like `MARKET_AGENT_ENVIRONMENT`, an unset one, or
> `ENABLE_LIVE_TRADING=true`) refuses to load the `testnet`, `shadow` or `live`
> preset when any release of that preset up to the active hash in
> `security/policy/releases.json` is `direction: looser` (or a later
> `initial`, judged as looser) and lacks a `second_approver` who is not its
> author. A `tighter` release on top of an unapproved loosening does not cure
> it. Today the `review3 policy fixes` releases of all three presets are
> looser and unsigned, so **production, shadow and testnet processes stop
> with `PolicyError` until a second person signs them**:
>
> | preset | release entry to sign (hash) |
> |---|---|
> | testnet | `fcc02a6dbc59f009de7ccf94daa270860a7b051fca4f770fe470fbb67f1f26da` |
> | shadow | `fa4987c8d88ea80c94878a8f674e04e62ff68744f8a7bbed420e376f8ec523be` |
> | live | `ada660493abf08693bb8726abb9b5a1389a0cd9787dcef201f98e6e78d6ccfe3` |
>
> To sign: a reviewer other than the author reads the loosening
> (`python scripts/security/policy_diff.py diff --base-ref <ref before it>`),
> then adds `"second_approver": "<their name>"` to that entry in a pull request
> that gets code-owner review. Alternatively a **later** release of the same
> preset may approve it explicitly: it lists the earlier hash in
> `"approves": ["<hash>"]` and is signed by a `second_approver` who is neither
> its own author nor the author of the approved release (author and second
> approver both signed, no `UNSIGNED:` placeholder). The live release
> `7c006416…` lists `ada66049…` this way, so signing that entry (author and
> second approver) also approves the review3 loosening of `live`. An
> `UNSIGNED:` placeholder is never accepted as a second approver. The startup error names the exact entry
> (`releases[N]`, preset, hash, author, date). Development and test
> (`MARKET_AGENT_ENVIRONMENT=development|test` with live trading off) and the
> `dev` preset (refused with live trading; its limits are env-overridable) are
> not affected. The check is `release_approval_problem` in
> `market_agent/security/policy.py`; it has only the hashes of earlier
> releases, so the leaf-by-leaf direction is still checked in CI by
> `policy_diff.py diff`.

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
python scripts/release/promote.py promote 0.2.0 --to production --by alice --scorecard scorecard.json \
  --scorecard-sha256 "$(sha256sum scorecard.json | cut -d' ' -f1)"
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
3. the dry-run exit-gate scorecard is attached
   (`python -m market_agent.ops.exit_gate check`, see
   [ops/runbooks/exit-gate.md](../ops/runbooks/exit-gate.md)): it must
   validate as `exit-gate-scorecard-v1` (every dimension, the minimum
   evidence and the checklist present, each section's status the roll-up of
   its items, the verdict the roll-up of the sections; `{}` or a hand-written
   `{"verdict": "PASS"}` is refused), its verdict must be `PASS`, and it is
   referenced by its SHA-256 (`--scorecard-sha256`, the hash the go/no-go
   reviewers signed off). The record keeps the hash, verdict, generation time
   and code revision; a `release` or `release_version` field in the scorecard
   must name the release;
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
change the watcher thread checks the target release and **stages** it; it
never writes the environment itself. The process applies the staged release
at a boundary of its own work:

* the **trader** between iterations of its main loop (after the loop's wait;
  staging wakes the loop early), so no decision runs half on one release and
  half on the other;
* the **backend** before it handles the next request.

Applying runs under `config_version_lock`: it sets `SECURITY_POLICY_PRESET`,
`LIVE_PROMPT_RELEASE`, `LIVE_PROMPT_RELEASE_DIGEST`, `MODEL_POLICY_PATH` (the
release's model policy snapshot), `MARKET_AGENT_RELEASE` and
`MARKET_AGENT_CONFIG_VERSION` together and calls the process's `on_switch`.
The trader's re-runs its startup checks (`validate_live_runtime_config`, the
live prompt pin verification and fallback-model gate), loads the active
security policy of the new preset, the model policy snapshot and the prompt
release, rebuilds its pre-trade guard (`rebuilt_risk_guard`, keeping the
order-rate window) and the engine's prompt release and model defaults
(`reload_live_release`); everything is built before anything is installed.
The backend's checks the policy, model policy and prompt release
(`config_version.runtime_checks`).

`<pointer>.status/<process>.json` says `staged`, then `applied` (with
`applied_at` and the seconds since `set_at`) only once `on_switch` returned.
If it raises, the environment is restored, the process keeps its release,
the status says `rejected` with the reason,
`market_agent_config_version_apply_failures` (backend) and
`trader_config_version_apply_failures` / `trader_config_version_rejected`
(trader) count it, readiness reports `config_version: degraded`, and the same
pointer is not retried until it is written again.

To roll back:

```bash
python scripts/release/promote.py rollback 0.1.0 --stage production \
  --pointer /opt/agent-trader/runtime/release/config-version.json \
  --by alice --reason "success rate below 90% for 5 minutes" \
  --pid "$(systemctl show -p MainPID --value agent-trader-trader)" --process trader
```

The command makes the same checks first, writes the pointer, signals the
processes, waits until `--process` reports the release **applied** (staged
does not count; a `rejected` status fails at once) and records the rollback
with that time. In production it needs `RELEASE_PROMOTION_KEY_FILE`: it
verifies the promotion history with it and signs the rollback record.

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
  environment overrides) and the target preset's hash is not a release in
  `security/policy/releases.json` with a `second_approver` other than its
  author. The loosening is computed from the two presets' risk sections; the
  release's `direction` label does not matter (a release labelled `tighter`
  that is looser still needs the second approver). Rollbacks may always
  tighten;
* in the **production stage** (a strict process, `MARKET_AGENT_ENVIRONMENT`
  other than `staging`) the release has no signed `promote` record into
  `production` for its configuration version in `deploy/promotions.jsonl`, and
  no signed production `rollback` record (it was never active there). Unsigned
  lines never count, and a history whose hash chain (or, where the process has
  `RELEASE_PROMOTION_KEY_FILE`, whose HMACs) does not verify admits nothing.
  The pointer is not a way around staged promotion.

### Drill

```bash
python scripts/release/rollback_drill.py              # offline: two releases from the tree, SIGHUP
python scripts/release/rollback_drill.py --no-signal  # periodic check only (worst case, about 30 s)
python scripts/release/rollback_drill.py --live --pointer <path> --to <version> --process trader --pid <pid>
```

The offline drill builds two releases from the working tree in a temporary
store, runs the same watcher the processes run (its thread stages, the
drill's loop applies with `runtime_checks`), switches to the second release
and back and fails unless each switch is **applied** in under 300 s. Both
drills report `"measured_to": "applied"`: the time runs from the pointer
write until the status file says `applied`, so a trader in the middle of a
long model call counts that wait. The live drill switches running processes
to `--to` and back. The test suite runs the offline drill
(`test_eng09_release.py`).

### Wiring the trader

`unified_market_agent.main` installs the reload hook once at startup, before
it reads its policy, prompt pin or model policy (startup is a boundary: the
pointer applies synchronously), then, once the agent is built, registers
`on_switch` and a wake-up with `_register_config_version_switch`, and
`UnifiedMarketAgent._wait_for_loop_wake` calls `apply_pending` after each
loop iteration. Another process does the same:

```python
watcher = install_config_version_reload(process="name")
watcher.set_listeners(on_switch=rebuild_everything_from_the_environment)
...
watcher.apply_pending()   # at each boundary of a unit of work
```

Code that needs one consistent configuration across several reads on
another thread holds `market_agent.backend.config_version.config_version_lock`
around it; an apply then waits for it to finish.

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
