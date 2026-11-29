# Harness Host Factory Contract

Production sets `MARKET_AGENT_HARNESS_HOST_FACTORY=package.module:create_bindings`.
The callable returns `HarnessHostBindings` from
`market_agent.backend.governed_bootstrap`.

The host constructs the exact `HarnessKernel`. Its receipt issuer must use the
private key corresponding to a trusted execution public key; private key bytes,
KMS credentials, and signing RPC credentials must never be supplied to the HTTP
application or environment-based application configuration.

The optional completion candidate factory receives an immutable
`WorkflowRequest`, validated `WorkflowResult`, and folded `HarnessSessionView`.
It may return a candidate only after independent evidence collection,
deterministic field validation, conflict checks, and signature verification. The
candidate is passed to the Harness confidence gate; it cannot choose graph
edges, permissions, cache writes, or durable state directly.

If the factory is unavailable or cannot issue valid evidence, omit the
completion candidate factory (or return the empty candidate `{}`). The workflow
then terminates through the existing fail-closed no-trade degradation path.

## Trust roots

`market_agent/workflow_execution_backend.py` compiles one default public key
(`host-rsa-2026-01`). At startup `create_governed_app_from_environment` calls
`install_trusted_keys_from_environment()`, which adds the keys of the file named
by `MARKET_AGENT_HARNESS_TRUSTED_KEYS`:

```json
{"schema_version": "harness-trusted-keys-v1",
 "keys": {"host-rsa-staging-1": "-----BEGIN PUBLIC KEY-----\n...\n-----END PUBLIC KEY-----"}}
```

Only RSA-2048 / e=65537 public keys (SubjectPublicKeyInfo or PKCS#1 PEM) are
accepted; a private key, a duplicate ID with a different key, or a malformed
file stops startup. The compiled default is always kept. The same set verifies
execution receipts (`verify_committed_*`, `LangGraphExecutionBackend`) and the
confidence calibrator artifact (`TrustedKeyArtifactVerifier` in
`market_agent/workflow_confidence_calibration.py`).

## Reference implementation: `deployment.host`

`MARKET_AGENT_HARNESS_HOST_FACTORY=deployment.host:create_bindings` builds a
working host from repository code only.

| Part | Module | What it does |
|---|---|---|
| Plans | `deployment/host/plans.py` | `PlanTemplate`s for passive-event (PASSIVE/INFORMATIONAL) and active-refresh (ACTIVE/DECISION_PLANNER/TRADING) runs. Workers per specialist (coordinator catalog: passive `event_filter, fundamental, technical`; active `market_context, fundamental, technical`; then `decision_planner` and reflection) with limits from `workflow_model_routing.policy_for`. Schema and prompt hashes are the real digests. Every stage and template has `allows_side_effects=False`: the gateway places orders, never the Harness. |
| Signer | `deployment/host/signers.py` | `ReceiptSigner` protocol (RSA-2048 PKCS#1 v1.5 / SHA-256). `FileKeyReceiptSigner` reads `MARKET_AGENT_HARNESS_SIGNING_KEY_FILE` (owner-only, the `key_custody` rule) with `MARKET_AGENT_HARNESS_SIGNING_KEY_ID`. `KmsReceiptSigner` delegates to a `KmsSigningClient` (`sign_digest`, `public_key_pem`) and re-verifies each signature. In a strict environment (`security.environment.is_strict`) startup fails unless the signer's public key is trusted; a relaxed development environment self-trusts it with a warning. |
| Receipt issuer | `deployment/host/receipt_issuer.py` | Folds snapshots from the event store and signs `canonical_authority_signing_bytes`. |
| Confidence | `deployment/host/confidence.py`, `make_confidence_artifact.py`, `confidence_parameters.json` | Signed artifact made from an explicit parameter file. It is **not a calibration**: `calibration_basis: "uncalibrated-reference"`, bound into `dataset_hash` and therefore the signature. Coefficients sum to the existing 0.85 success threshold (thresholds unchanged), so a run succeeds only when every evidence, source, output and risk target is met. The per-run gate keeps its evidence and risk hard gates closed until the completion factory binds that run's evidence hashes. |
| Completion candidates | `deployment/host/completion.py` | Re-checks independently: identity and request digest; a known long/short playbook whose route passed risk and assembly; any guardian verdict allowed it; every cited evidence ID exists in the request's screened context (rebuilt with the production context builder and Ingest Sentinel), is not withheld, has its own timestamp, is not later than the run's creation time and not older than `WORKFLOW_MAX_MARKET_DATA_AGE_SECONDS`; cited market snapshot records are rebuilt from the request and a `conflict` snapshot supports no playbook; the deterministic risk gate accepts the playbook against the request's market-data freshness and the snapshot mark. Otherwise `derive` returns `None` and the kernel gets `{}` (DEGRADED, no trade). |
| Event store | `bindings.py` | `SQLiteHarnessEventStore` at `MARKET_AGENT_HARNESS_EVENT_STORE_PATH`. |

Key material and artifact for development or staging:

```bash
python -m deployment.host.keygen --out-dir /etc/agent-trader/harness --key-id host-rsa-staging-1
export MARKET_AGENT_HARNESS_SIGNING_KEY_FILE=/etc/agent-trader/harness/host-rsa-staging-1.key
export MARKET_AGENT_HARNESS_SIGNING_KEY_ID=host-rsa-staging-1
export MARKET_AGENT_HARNESS_TRUSTED_KEYS=/etc/agent-trader/harness/trusted_keys.json
python -m deployment.host.make_confidence_artifact --out /etc/agent-trader/harness/confidence_artifact.json
export MARKET_AGENT_HARNESS_CONFIDENCE_ARTIFACT=/etc/agent-trader/harness/confidence_artifact.json
```

The artifact expires after `validity_days`; re-issue it before then.

### Staging run (Phase 4 exit criterion)

```bash
python -m deployment.host.staging_run --mode passive_event \
    --script deployment/host/staging/passive_event_playbook.json --expect succeeded
python -m deployment.host.staging_run --mode passive_event \
    --script deployment/host/staging/passive_event_no_trade.json --expect degraded
```

This builds the governed API over a `BackendContainer` with the reference
bindings and runs one workflow through `/v1/workflows`, the durable queue, the
Harness kernel with the LangGraph execution backend and signed receipts, and the
production coordinated workflow. Only the model provider is the scripted one
(`market_agent/evaluation/scripted_provider.py`). Without configured keys it
generates an ephemeral key, a trusted-keys file and an artifact in its work
directory. `market_agent_test_bundle/tests/test_host_staging_run.py` runs both
cases offline: the first reaches `succeeded` with a playbook and a verified
terminal receipt, the second `degraded` / no trade.

## What production must replace

1. **Signer.** Implement `KmsSigningClient` for the key service and pass
   `signer=KmsReceiptSigner(client, key_reference=..., key_id=...)` from a
   production factory that wraps `deployment.host.bindings.create_bindings`.
   No private key file on the API host.
2. **Trusted keys.** Ship a trusted-keys file with only the key service's
   public key (and the next rotation key). The compiled default stays trusted;
   remove it in source when that key is retired.
3. **Artifact.** Replace `confidence_parameters.json` with an outcome-based
   calibration (EVAL-10) and a non-reference `calibration_basis`, signed by the
   key service.
4. **Event store.** The reference host uses SQLite; a standby or second worker
   needs a shared, durable Harness event store.
5. **Evidence.** The factory trusts only the request's screened context and
   the AGT-02 market snapshot it rebuilds from the request (a `conflict`
   snapshot supports no playbook; entry is checked against the snapshot mark).
   A production host whose market data comes from another source must rebuild
   and check that source's `data_source` and `as_of` records the same way.
