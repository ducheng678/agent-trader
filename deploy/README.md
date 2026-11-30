# Deploying agent-trader

This directory holds the two supported ways to run the stack (blueprint REL-02):

| | Docker Compose (`deploy/docker/`) | systemd (`deploy/systemd/`) |
|---|---|---|
| Use for | Development, testnet dry runs; staging (`deploy/stages/compose.staging.yaml`) and a container production host (`deploy/docker/compose.production.yaml`) as overlays | Production on one host |
| Processes | `watchers`, `trader`, `backend`, `redis`, `postgres`; the overlays add `signer`, and production also `web_trade`, `otel-collector`, `prometheus`, `alertmanager`, `oauth2-proxy`, `caddy` | `agent-trader-signer`, `agent-trader-watchers`, `agent-trader-trader`, `agent-trader-backend` (Redis, Postgres and the monitoring stack are managed separately; see "Monitoring and edge") |
| Restart | `restart:` policy with Docker's back-off | `Restart=on-failure` with exponential back-off (5 s to 2 min) |
| Health | `GET /healthz` (trader on `TRADER_STATUS_PORT`, default 9310; watchers on `WATCHER_STATUS_PORT`, default 9311), backend `GET /health/live` on 8080 | Same endpoints, polled by your monitoring |
| Signing key | Compose secret file mounted at `/run/secrets/hl_api_wallet_key` | `LoadCredential=` into the service's private credentials directory |

`run_all.sh` and `kill_all.sh` are deprecated and only print a pointer here.

## Rules that apply to both

**One active trader per account.** The trader takes an exclusive `flock` on
`TRADER_LOCK_DIR/trader-<network>-<account>.lock`
(`market_agent/execution/process_guard.py`) and exits if another instance holds
it. A second trader would place every decision twice. The lock is per host: it
does not protect you from starting a trader for the same account on a second
machine (see "Active host and standby" below).

**The signing key is a file, never an environment variable.** `.env` is loaded
by every watcher, and watchers parse untrusted web content. Both options force
`HL_REQUIRE_KEY_FILE=true` and point `HL_SECRET_KEY_FILE` at a mounted file.
The trader refuses a key file that is not a regular file, is readable by group
or others, or is not owned by the user the trader runs as
(`market_agent/execution/key_custody.py`). The one documented exception is a
key file inside systemd's `$CREDENTIALS_DIRECTORY` (see Option 2). Use a
Hyperliquid API wallet, not the account's own key.

**Dependencies are installed from the hash-locked `requirements.lock`** with
`pip install --require-hashes -r requirements.lock`, in the image and on the
host. After changing `requirements.txt` (including a Dependabot pip pull
request, which fails the lock-sync check until this is done) regenerate it with
Python 3.11:

```bash
pip-compile --generate-hashes --allow-unsafe --strip-extras \
  --output-file=requirements.lock requirements.txt
python scripts/security/check_lock_sync.py
```

**Prompt manifests are verified at start-up.** The backend loads
`prompts/*.json` only if they are tracked by git or, where there is no `.git`
or no git binary (the Docker image), only if every manifest matches
`prompts/MANIFEST.sha256` (same file set, same SHA-256). It refuses to start
otherwise. Regenerate the digest with `python scripts/prompts/manifest_digest.py`
after editing a manifest; CI runs it with `--check`.

**Logs are JSON lines.** Compose and the systemd units set `LOG_FORMAT=json`
for the trader, watchers and backend (`market_agent/ops/structured_logging.py`):
one object per line with `ts`, `level`, `service`, `trace_id` and `message`,
secrets redacted.

**Strict mode.** Every production-only control asks one function,
`market_agent/security/environment.py:is_strict()`. A process is strict when
`MARKET_AGENT_ENVIRONMENT` names a production-like environment, is unset or
unknown, or `ENABLE_LIVE_TRADING=true`. Only an explicit `development`/`dev`/
`local`/`test`/`testing` with live trading off is relaxed. The systemd units
set `MARKET_AGENT_ENVIRONMENT=production` for every service; Compose sets it
for every service (default `development`). In strict mode:

| Setting | Required | What it does |
| --- | --- | --- |
| `SECURITY_POLICY_PRESET` | `live` for real money (`testnet` only on `HYPERLIQUID_NETWORK=testnet`) | Policy preset in `security/policy/`. Strict processes load only a hash listed in `releases.json`, for every preset. Live trading refuses `dev` and `shadow` (shadow journals intents, it never executes); `testnet` refuses `HYPERLIQUID_NETWORK=mainnet`. A refused policy blocks risk increases only: cancels, reduces, closes, `flatten` and `halt` still work. |
| `ORDER_JOURNAL_PATH` | yes (default `runtime/journal/orders.jsonl`) | Hash-chained order journal; cannot be turned off. |
| `ORDER_JOURNAL_KEY_FILE` | yes | Owner-only file, >= 32 bytes, HMAC key for the journal. Without it every risk-increasing order is refused (exits continue); `journal verify` requires signed entries. |
| `EVENTS_SIGNING_KEY_FILE` | yes (watchers and trader) | HMAC key for the event bus; signatures are required (`EVENTS_REQUIRE_SIGNATURE` defaults to true). Unsigned events are dead-lettered. |
| `MARKET_AGENT_API_TOKENS_FILE` | yes (backend) | Per-principal scoped tokens; the single `MARKET_AGENT_API_TOKEN` is refused. Mutating admin calls need `X-Admin-Capability` and `X-Admin-Nonce`. |
| `SECURITY_MEMORY_QUARANTINE_PATH` | recommended | Where quarantined memory writes go (default under `runtime/security/`). |
| `SECURITY_DRILL_KEY_FILE` (or `SECURITY_DRILL_SIGNING_KEY`), `SECURITY_DRILL_REGISTRY_PATH`, `SECURITY_DRILL_GATEWAY_LOG` | for production drills | Drill key (>= 32 bytes), the registry of active drill traces the executor refuses, and the gateway rejection log. |
| `SECURITY_INCIDENT_DB` | yes (maintenance timers) | SQLite incident database of the incident pipeline. |
| `HL_SIGNER=remote`, `HL_SIGNER_SOCKET` | yes for live trading (trader, web_trade) | The trader holds no key; the signer daemon signs. Strict live mode refuses to start otherwise. |
| `TRADER_LEASE_BACKEND=redis`, `TRADER_LEASE_REDIS_URL`, `TRADER_REQUIRE_LEASE=true` | yes for live trading | Cross-host lease and fencing token; a required lease without a backend refuses to start. |
| `ORDER_JOURNAL_SHIP_DIR` or `ORDER_JOURNAL_SHIP_URL` | yes (journal timer) | Off-host copy the journal is verified against. |
| `WORKFLOW_DEGRADATION_ENABLED=true` | recommended | Degradation ladder of the governed workflow (off when unset). |
| `WORKFLOW_APPROVAL_BACKEND`, `WORKFLOW_APPROVAL_NOTIFIER` | yes (backend) | Durable approvals store and how approvers are told. |
| `OTEL_TRACES_EXPORTER=otlp`, `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` | recommended | Spans to the local collector (`ops/otel/collector.yaml`). |
| `LLM_*` budgets | yes | Per-request, daily, per-tenant and monthly model budgets. |
| `LOG_FORMAT` | optional | Defaults to `json` in strict mode. |

`config/production.env.example` (with `config/stages/production.env`) sets
every row. Strict processes take the risk limits from the policy preset; a
`RISK_*` or `MAX_PLANNED_LOSS_RATIO` override outside the dev preset refuses
to load the policy, so the production files set none.

`SECURITY_GUARDIAN_MODE` and `SECURITY_SOURCE_TRUST_PATH` are honoured only in
relaxed mode; strict processes take the guardian mode and the source-trust
tiers (`security/policy/source-trust.yaml`, hashed into the policy) from the
policy. A risk-increasing order must carry the trace id of the event (or
decision) that caused it: plans remember their originating trace, and strict
processes refuse an untraced risk increase (journal entry
`untraced_order_refused`, metric `risk_rejections_total{code="untraced_order"}`).
A playbook triggered by a drill stays bound to the drill trace when it executes
later, so the gateway refuses it.

Policy changes: CODEOWNERS requires review of `security/**`,
`market_agent/security/**`, `market_agent/execution/**` and `.github/**`.
`python scripts/security/policy_diff.py release --preset P --author A --reason R
--direction tighter|looser|neutral [--second-approver B]` records a release;
the CI diff fails when a changed preset has no release, or a loosening's entry
lacks `direction: looser` and a `second_approver` other than the author.

**Orders are dry runs unless `ENABLE_LIVE_TRADING=true`.** Compose pins it to
`false` unless the shell that runs compose sets it; a value in `.env` is not
enough.

**Configuration is validated at start-up.** `market_agent/runtime_config.py`
checks the safety-critical settings (live switch, network, account address, key
source and file permissions, slippage, loss limits, every `RISK_*`, model names
and timeouts, loop intervals) and fails with one error listing every problem.
Every variable the code reads is listed, with its default, in the root
`.env.example`; `python scripts/config/env_inventory.py --check` fails when code
reads a variable that is not listed there.

**Stopping is not flattening.** SIGTERM makes the trader stop at its next loop
boundary: it finishes the current iteration (which can include a model call),
runs its shutdown, and exits. A second SIGTERM forces exit. Stopping leaves open
positions and resting stop orders on the exchange. To stop new risk, or to
close everything, use the execution commands, which work while the trader runs:

```bash
python -m market_agent.execution halt --reason "investigating fills"   # blocks risk-increasing orders everywhere
python -m market_agent.execution status
python -m market_agent.execution flatten --reason "runaway agent" --yes  # halt, cancel all orders, close all positions
```

Clearing a halt takes two registered operators (blueprint 6.5,
`market_agent/execution/halt_control.py`): one requests the resume, a
different one approves it within 30 minutes. Every step is journaled.

```bash
python -m market_agent.execution resume --request --reason "cause fixed" --operator alice   # prints the request id
python -m market_agent.execution resume --list                                              # pending requests
python -m market_agent.execution resume --approve resume-1a2b3c4d5e6f --operator bob        # a second person
```

In production (strict mode) operators run these steps only through the
privileged halt helper, `sudo -u agent-trader /usr/local/sbin/agent-trader-halt
request|approve|list|status` (`market_agent/execution/halt_helper.py`), which
one sudoers rule allows. Who is acting comes from the kernel: the audit login
uid (`/proc/self/loginuid`, unchanged by sudo), mapped through `os_users` in
`ops/operators.json`; `SUDO_USER` is never read. Requests and approvals are
HMAC-signed with `HALT_CONTROL_KEY_FILE` (agent-trader 0600, unreadable by
operators); the approver needs another operator id and another login uid. A
halt while already halted is appended to the halt record's `causes`, journaled,
and supersedes pending requests. `--operator-token-file` and
`resume --single-operator` are development and test only. Setup (pam_loginuid,
keys, wrapper, sudoers rule): ops/runbooks/trading-halted.md, "Production
setup: the halt helper".

In Compose, run them inside the trader container so they use the same halt file
and key: `docker compose -f deploy/docker/compose.yaml exec trader python -m market_agent.execution status`.

## Option 1: Docker Compose (development)

```bash
# Once: a key file. Empty is fine for dry runs; the key is only read when live.
install -d -m 700 deploy/docker/secrets      # ignored by the repository's secrets* rule
install -m 600 /dev/null deploy/docker/secrets/hl_api_wallet.key

# Non-secret settings (watcher sources, TRADE_SYMBOL, HL_ACCOUNT_ADDRESS, models, risk limits)
# and OPENAI_API_KEY go in the repository .env, which is git-ignored. Start from .env.example.

docker compose -f deploy/docker/compose.yaml up -d --build
docker compose -f deploy/docker/compose.yaml ps        # health column
docker compose -f deploy/docker/compose.yaml logs -f trader
```

* One image (`deploy/docker/Dockerfile`, `python:3.11-slim`) serves every role.
  It runs as uid 10001 with a read-only root filesystem. State is written to
  the `runtime`, `logs` and `data` volumes (`/app/runtime`, `/app/logs`,
  `/app/data`) and `/tmp` (tmpfs). The watchers and the trader share `data`
  for the event file and `runtime` for the halt file, guard state and lock.
* `.dockerignore` keeps `.env*`, key files, `runtime/`, `logs/`, `data/`,
  `node_modules` and `.git` out of the build context, so no secret is baked into
  the image.
* Compose bind-mounts the secret file as is, keeping its owner and mode. The
  trader must own it: `sudo chown 10001:10001 deploy/docker/secrets/hl_api_wallet.key`
  (or build with `--build-arg APP_UID=$(id -u)`). Set `HL_SECRET_KEY_HOST_FILE`
  to use a key file elsewhere.
* Live on testnet: put a testnet API-wallet key in the file, then
  `ENABLE_LIVE_TRADING=true HYPERLIQUID_NETWORK=testnet docker compose -f deploy/docker/compose.yaml up -d trader`.
* The trader uses `restart: on-failure`, so a crash or `docker kill` restarts it
  and a clean stop does not; `stop_grace_period` is 300 s. The other services use
  `restart: unless-stopped`.
* Ports are published on 127.0.0.1 only: 8080 (backend), 9310 (trader status),
  9311 (watcher status). The container healthchecks call the endpoints from
  inside the container, so they work even when a status server binds to
  loopback only.
* The Postgres password in `compose.yaml` is for the local container only.

## Option 2: systemd (production)

Layout assumed by the units (edit them if yours differs):

```
/opt/agent-trader/                 checkout, owned by root, read-only to the service
/opt/agent-trader/.venv/           python -m venv .venv && .venv/bin/pip install --require-hashes -r requirements.lock
/opt/agent-trader/{runtime,logs,data}/   owned by agent-trader, mode 0750 (writable by the services)
/opt/agent-trader/safety/                 halt file and guard state: agent-trader:agent-trader-sign 2750,
                                          read-only to the signer
/etc/agent-trader/agent-trader.env        config/production.env.example, root:agent-trader 0640
/etc/agent-trader/stage.env               config/stages/production.env, root:agent-trader 0640 (loaded second)
/etc/agent-trader/backend.secrets.env     the backend's remaining secrets (OPENAI_API_KEY), root:root 0600
/etc/agent-trader/keys/                   root:agent-trader 0750; HMAC keys agent-trader 0600:
                                          order_journal.key, events_signing.key, security_drill.key,
                                          release_promotion.key; api_tokens.json root:agent-trader 0640;
                                          secret files agent-trader 0600 (the *_FILE variables):
                                          postgres_dsn, admin_capability_secret, approval_webhook_secret
/etc/agent-trader/credentials/hl_api_wallet.key   API-wallet key, root:root 0400 (signer unit only)
/etc/agent-trader/credentials/signer_journal.key  signer's journal HMAC key, root:root 0400
```

The backend's API tokens are per-principal digests in
`MARKET_AGENT_API_TOKENS_FILE`: `{"tokens": {"sha256:<hex of the raw token>":
{"principal": "operator", "scopes": ["*"]}}}`. The single
`MARKET_AGENT_API_TOKEN` is refused in strict mode. Give Prometheus its own
principal with `["metrics:read"]`.

```bash
# Users and the group the trader and the signer share (socket, halt directory).
sudo useradd --system --home-dir /opt/agent-trader --shell /usr/sbin/nologin agent-trader
sudo useradd --system --no-create-home --shell /usr/sbin/nologin agent-trader-signer
sudo groupadd --system agent-trader-sign
sudo usermod -aG agent-trader-sign agent-trader-signer
sudo usermod -aG agent-trader-sign agent-trader
sudo install -d -o agent-trader -g agent-trader -m 0750 /opt/agent-trader/{runtime,logs,data}
sudo install -d -o agent-trader -g agent-trader-sign -m 2750 /opt/agent-trader/safety
sudo install -d -o root -g agent-trader -m 0750 /etc/agent-trader/keys
for key in order_journal events_signing security_drill release_promotion; do
  head -c 48 /dev/urandom | base64 | sudo install -o agent-trader -g agent-trader -m 0600 /dev/stdin /etc/agent-trader/keys/$key.key
done
sudo install -o root -g agent-trader -m 0640 config/production.env.example /etc/agent-trader/agent-trader.env   # then fill in NEEDS A PERSON
sudo install -o root -g agent-trader -m 0640 config/stages/production.env /etc/agent-trader/stage.env
sudo install -m 0644 deploy/systemd/agent-trader-*.service deploy/systemd/agent-trader-*.timer /etc/systemd/system/
# The signer refuses to start until it knows the trader's uid:
sudo systemctl edit agent-trader-signer      # [Service] then Environment=HL_SIGNER_ALLOWED_UIDS=<id -u agent-trader>
sudo systemctl daemon-reload
sudo systemctl enable --now agent-trader-watchers agent-trader-backend
sudo systemctl enable --now agent-trader-signer agent-trader-trader      # active host only
journalctl -u agent-trader-trader -f
```

`market_agent_test_bundle/tests/test_p7_production_config.py` runs every
start-up check of the trader, signer client, watchers and backend against
the two files and lists what still needs a person: `HL_ACCOUNT_ADDRESS`, the
Harness trust roots, receipt signing key and signed confidence artifact, the
backend secrets file, the approval webhook (URL and secret) and, before
going live, a running signer.

* **Signer (SAFE-03).** The key lives only in `agent-trader-signer.service`,
  which runs as its own user (`agent-trader-signer`, group `agent-trader-sign`)
  and signs over `/run/agent-trader-signer/signer.sock`. The trader unit sets
  `HL_SIGNER=remote`, joins the `agent-trader-sign` group and never loads the
  key; strict live mode refuses to start if the trader can read the key file.
  Create the user and group, set `HL_SIGNER_ALLOWED_UIDS` to the trader's uid
  (`systemctl edit agent-trader-signer`), and enable the signer before the
  trader. The unit refuses to start while `HL_SIGNER_ALLOWED_UIDS` is empty
  (an empty list would make the daemon refuse every trader request); do not
  set it in `agent-trader.env`, whose values override the drop-in. The
  signer reads the halt file from `/opt/agent-trader/safety` (group
  `agent-trader-sign`, mode 2750, `ReadOnlyPaths=` in its unit; the trader,
  backend and watchtower have it in `ReadWritePaths=`); it cannot enter
  `runtime/` (0750 agent-trader:agent-trader). Its own key path and journal
  are set on its `ExecStart` lines, so `agent-trader.env` cannot redirect
  them. The notes below on `LoadCredential=` now apply to the signer unit.
* **Signer journal (SEC-06, REL-04).** The signer journal sits in the
  signer's 0700 `StateDirectory`, which no other user can read, so
  `agent-trader-journal.service` ships only the order journal
  (`--journal orders`) and `agent-trader-backup.service` runs without
  `SIGNER_JOURNAL_PATH`. `agent-trader-signer-journal-ship.{service,timer}`
  runs as `agent-trader-signer` every 5 minutes: it ships the signer journal
  to the same off-host sink (`ORDER_JOURNAL_SHIP_DIR` / `_URL`; make the
  directory `agent-trader:agent-trader-sign 2770`), verifies it against the
  shipped copy, and once a day writes an encrypted backup of it to
  `/var/lib/agent-trader-signer-backup`.
* `LoadCredential=` copies the key into a private credentials directory
  (`$CREDENTIALS_DIRECTORY`, `%d` in the unit) that only this service can read,
  and `HL_SECRET_KEY_FILE` points there. Do not set `HL_SECRET_KEY` or
  `HL_SECRET_KEY_FILE` in `agent-trader.env`; `EnvironmentFile=` would override
  the unit's value. The watchers and backend units unset both.
  **Credentials-directory mode:** depending on the systemd version, the
  credential copy may be owned by root with a read ACL for the service user
  (mode `0440`). When `HL_SECRET_KEY_FILE` resolves to a file inside
  `$CREDENTIALS_DIRECTORY`, the key-custody check (and the start-up config
  check) therefore accepts any owner as long as the file has no write bit for
  anyone and no permission bits for others. A key file anywhere else must still
  be owned by the trader's user with mode `0600`. Check once on your systemd
  version (for example with `systemd-run -p User=agent-trader
  -p LoadCredential=...`) that the trader starts.
* Do not keep a `.env` in `/opt/agent-trader`: the processes still call
  `load_dotenv()` and would read it.
* Hardening: `NoNewPrivileges`, `ProtectSystem=strict` with `ReadWritePaths`
  for `runtime`, `logs` and `data` only, `PrivateTmp`, `ProtectHome`, no
  capabilities, `UMask=0077` (`systemd-analyze security agent-trader-trader`
  rates it 3.0, OK).
* Restart: `Restart=on-failure`, `RestartSec=5s` rising to `RestartMaxDelaySec`
  over `RestartSteps` (systemd 254 or later; older versions ignore those two
  lines and restart every 5 s). After 5 failed starts in 10 minutes the trader
  unit stops trying and needs an operator (`systemctl reset-failed`).
* Stop: `KillSignal=SIGTERM`, `KillMode=mixed`, `TimeoutStopSec=300` for the
  trader, then SIGKILL. 300 s covers one active model call at the default
  180 s timeout. A call that retries can run up to `OPENAI_MAX_ATTEMPTS` x
  the timeout; if that outlives `TimeoutStopSec` the trader is killed while
  waiting for the model (no order is in flight then, but its shutdown hook does
  not run). Raise `TimeoutStopSec` and `stop_grace_period` together with the
  OpenAI timeouts.

## Staging and production on Compose

`deploy/stages/compose.staging.yaml` (testnet, live testnet orders) and
`deploy/docker/compose.production.yaml` (mainnet, shadow preset until the
go-live policy release) are overlays on `compose.yaml` and need Docker Compose
2.24.4 or later. Both run every strict-mode safeguard:

* **Signer split.** A `signer` service (`deploy/docker/signer.compose.yaml`,
  image user `signer`, uid 10002) is the only container with
  `hl_api_wallet_key` mounted. The trader runs with `HL_SIGNER=remote` and no
  key; both mount the `signer-socket` volume (`/run/agent-trader-signer`,
  socket mode 0660, group `agent-trader-sign`, which the image's trader user
  joins), and `HL_SIGNER_ALLOWED_UIDS` is the trader's uid (`APP_UID`, 10001).
  The `safety` volume (`/app/safety`, 2750) holds the halt file and guard
  state; the signer mounts it read-only.
* **Secret files** in `deploy/docker/secrets/` (git-ignored, chmod 600):
  `hl_api_wallet.key` and `signer_journal.key` owned by 10002;
  `order_journal.key`, `events_signing.key`, `security_drill.key`
  (>= 32 random bytes each), `api_tokens.json` and `backend.secrets.env`
  owned by 10001. Production also needs the database, Prometheus,
  Alertmanager, oauth2-proxy and trace-backend files listed at the top of
  `compose.production.yaml`, and `deploy/docker/.env.edge` (from
  `.env.edge.example`).
* **Lease, journal, events:** Redis lease with `TRADER_REQUIRE_LEASE=true`,
  signed journal shipped to the `journal-ship` volume
  (`docker compose exec trader python -m market_agent.execution journal ship --journal orders`;
  the `signer-journal-ship` service ships the signer journal there as the
  signer user every 5 minutes), signed event bus on the Redis stream
  (`EVENT_BUS_BACKEND=redis`), the Harness event store in Postgres, drill
  key, incident database. The `journal-ship` volume is
  `agent:agent-trader-sign 2770` in the image; a volume created by an older
  image keeps its old mode (`chmod 2770` it once).

## Monitoring and edge

Committed configuration, used by `compose.production.yaml` and by hand on a
systemd host:

| File | What it does |
| --- | --- |
| `ops/prometheus/prometheus.yml` | Scrapes trader (`:9310`), watchers (`:9311`), backend (`/metrics` with a `metrics:read` bearer token from a file) and the collector; loads every `ops/alerts/*.rules.yml` (not the `*.rules.test.yml` promtool tests); sends to Alertmanager. `prometheus.host.yml` is the same on loopback for a bare-metal host. |
| `ops/alertmanager/alertmanager.yml` | Routes by `severity` and `team`; critical pages on call. Every receiver is a placeholder `*_file`. |
| `ops/otel/collector.yaml` | OTLP/HTTP receiver on 4318 (what `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` points at), memory limit, batching, forward to `OTEL_UPSTREAM_ENDPOINT`. |
| `deploy/edge/Caddyfile` | TLS for the API domain (reverse proxy to the backend, `/metrics` not exposed) and the web_trade domain, which goes through oauth2-proxy `forward_auth` first. |
| `deploy/edge/oauth2-proxy.cfg` | OIDC sign-in with an email allow list; client and cookie secrets are files. |

Validate with `promtool check config ops/prometheus/prometheus.yml`,
`amtool check-config ops/alertmanager/alertmanager.yml`,
`otelcol-contrib validate --config=ops/otel/collector.yaml` and
`caddy validate --config deploy/edge/Caddyfile --adapter caddyfile`.

**Bare metal (systemd).** The backend unit pins `MARKET_AGENT_API_HOST=127.0.0.1`
and web_trade defaults to `WEB_TRADE_HOST=127.0.0.1`, so the proxy is the
only way in:

* Prometheus and Alertmanager from the distribution packages:
  `prometheus --config.file=/opt/agent-trader/ops/prometheus/prometheus.host.yml`
  (put the `metrics:read` token in `/etc/prometheus/secrets/agent_trader_backend_token`,
  prometheus 0400) and `alertmanager --config.file=/opt/agent-trader/ops/alertmanager/alertmanager.yml`
  with the receiver files in place of `/run/secrets/…` (or a drop-in
  `LoadCredential=` per file and the paths changed to `%d/…`).
* `otelcol-contrib` with `Environment=OTEL_RECEIVER_HOST=127.0.0.1` and
  `OTEL_UPSTREAM_ENDPOINT`, `--config=/opt/agent-trader/ops/otel/collector.yaml`.
* Caddy with `/opt/agent-trader/deploy/edge/Caddyfile` and
  `BACKEND_UPSTREAM=127.0.0.1:8080`, `WEB_TRADE_UPSTREAM=127.0.0.1:8787`,
  `OAUTH2_PROXY_UPSTREAM=127.0.0.1:4180` in its unit's environment;
  oauth2-proxy with `deploy/edge/oauth2-proxy.cfg` and
  `http_address = "127.0.0.1:4180"`.
* Run each as its own system user; none of them joins `agent-trader` or
  `agent-trader-sign`.

## Redis (lease, shared halt and guard state)

Whoever can write the lease's Redis can take the lease or overwrite the
shared safety state, so Redis is locked down (review 7):

* **Auth, one ACL user per service, no default user.** Start from
  `deploy/docker/redis/users.acl.example` (users `trader`, `backend`,
  `watchers` append-only on the event stream, `signer` read-only on the
  lease keys, `healthcheck`). Each process gets its user in
  `REDIS_USERNAME` and the password from an owner-only file in
  `REDIS_PASSWORD_FILE` (the `*_FILE` rules of
  `market_agent/execution/key_custody.py`); `redis_url_with_credentials`
  adds them to every Redis URL the process opens: the lease, the shared
  safety state, the funding gateway, the event bus (`EVENT_BUS_REDIS_URL`),
  the rate limits and the backend (`MARKET_AGENT_REDIS_URL`), and the
  signer's lease check. Do not put credentials in the URLs themselves (that
  is refused when a password file is also set).
* **TLS in production:** `rediss://...?ssl_ca_certs=<CA file>`; Redis
  listens on its TLS port only (`--port 0`), with a certificate whose SAN is
  the host name in the URL.
* **A separate network.** Compose puts `redis` on the `internal` network
  (`internal: true`, no route out) with the signer, trader and backend. The
  watchers join it in staging and production to publish events, as the
  `watchers` user that can only append to `agent-trader:events`; caddy and
  oauth2-proxy are not attached. On systemd hosts Redis
  listens only on the private interface of the trading hosts, firewalled to
  them.
* **Signed state.** The shared halt and guard state are HMAC-signed
  (`SAFETY_STATE_KEY_FILE`, >= 32 random bytes, agent-trader 0600, the same
  file on every host). Rotating it: halt, replace the file on every host,
  restart the traders, then the two-person resume (records signed with the
  old key read as unsigned and keep every host halted).

## Active host and standby

The system trades one account, so it runs as **one active machine plus a warm
standby**, not as several active replicas (blueprint section 3.5).

* **Active host:** watchers, trader and backend enabled.
* **Standby host:** same checkout, virtualenv, configuration and key, with
  watchers and backend optionally running (they do not trade).
* **Automatic failover (SAFE-07)** with `TRADER_LEASE_BACKEND=redis` and
  `TRADER_LEASE_REDIS_URL` on both hosts (the `flock` alone only stops two
  traders on the same host). Both hosts run `agent-trader-trader`; the standby
  waits for the lease and takes over when it expires (`TRADER_LEASE_TTL_MS`,
  default 15 s). What the new leader does before it trades:
  1. **Renews from acquisition.** The lease is renewed every ttl/3 from the
     moment it is held, while the agent is still being built; a lease lost
     then still shuts the trader down.
  2. **Shared halt and guard state.** The halt flag and the guard baselines
     (`risk_guard_state.json`: day-start equity, drawdown peak) are kept in the
     lease's Redis (`agent-trader:safety:<network>:<account>:halt` and
     `:risk_guard_state`), HMAC-signed with `SAFETY_STATE_KEY_FILE` (the same
     key on both hosts), and mirrored to the local files every ttl/3. Halted
     anywhere means halted everywhere: a halt on either host, or in Redis,
     halts both (an unsigned halt record too). Only a signed `resumed` record
     written by the two-person resume (from any host with the lease settings)
     clears both; a missing halt key is never a resume, and an unsigned guard
     state is ignored.
     On conflict the more conservative baseline wins (the higher peak, the
     later day, and for the same day the higher day-start equity). **If the
     shared state is unreadable at takeover the trader starts halted** (exits
     allowed); check Redis, then `status` and the two-person resume
     (`resume --request`, then `resume --approve`).
  3. **Reconciles against the exchange**, not only its own journal (the old
     leader's journal is on the old host). Rule for each open order:
     reduce-only orders (stops, take-profits, exits) are **adopted** and left
     resting; risk-increasing orders named by this host's journal go through the
     normal journal reconciliation; **risk-increasing orders this host's journal
     does not know are cancelled** (the old leader's plan for them is gone).
     Open positions are adopted, and the risk session restores their
     protection from exchange state. If the orders or positions cannot be
     read, or a cancel fails, the trader halts risk increases.
  An old leader that is partitioned from Redis checks its lease locally, never
  waiting on Redis per order: within one ttl of its last confirmed renewal it
  may still exit and cancel but not add exposure; after a ttl without
  confirmation (a standby may lead by then) it sends **reduce-only orders
  only, no cancels** (a cancel could remove the new leader's stops); once a
  renewal sees the newer fencing token it sends nothing and shuts down.
* **Manual failover** (no lease backend):
  1. `python -m market_agent.execution halt --reason "failover"` on the new
     active host before starting (the halt file is per host).
  2. Make sure the old trader is stopped: `systemctl stop agent-trader-trader` and
     `systemctl disable agent-trader-trader`, or power the old host off.
  3. On the standby: `systemctl enable --now agent-trader-trader`, check
     `/healthz` and `python -m market_agent.execution status`, then the two-person
     resume (`resume --request`, then `resume --approve` by a second operator).
  Copy `runtime/risk_guard_state.json` and `runtime/risk_session_state.json`
  to the standby when you can; without them the daily-loss baseline restarts
  from current equity and the risk session is rebuilt from exchange fills.
* The stateless backend may run on both hosts behind a load balancer; only it
  follows the multi-replica advice.

## Releases, stages and rollback (ENG-09)

Each deployment runs a versioned release (`deploy/releases/<version>/`) in one
of three stages defined in `deploy/stages/stages.json` (development, staging
on Hyperliquid testnet, production), with the stage's overlay from
`config/stages/`. Staging uses the compose override
`deploy/stages/compose.staging.yaml`. Promotions are recorded in the
append-only `deploy/promotions.jsonl`. A rollback switches the
configuration-version pointer and reloads the processes (`systemctl reload`
sends SIGHUP); no redeploy. See [docs/release-process.md](../docs/release-process.md).
