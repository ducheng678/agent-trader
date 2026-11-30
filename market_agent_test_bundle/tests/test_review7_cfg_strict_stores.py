"""Review 7 (M3): strict processes never open a SQLite Harness store, strict production never signs
with a staging key, and the Compose overlays run the Phase 7 stores and the signer-journal shipper."""
from __future__ import annotations

from pathlib import Path

import pytest

from market_agent.workflow_session import (
    HARNESS_STORE_ALLOW_SQLITE_ENV,
    HarnessStoreConfigurationError,
    SQLiteHarnessEventStore,
    harness_event_store_from_environment,
)
from test_p7_deploy_compose import PRODUCTION, SIGNER, STAGING, _load

ROOT = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- the Harness event store


@pytest.mark.parametrize("environment", ["development", "dev", "local", "test"])
def test_relaxed_environments_may_use_sqlite(tmp_path, environment):
    store = harness_event_store_from_environment(
        {"MARKET_AGENT_ENVIRONMENT": environment, "MARKET_AGENT_HARNESS_EVENT_STORE_PATH": str(tmp_path / "h.db")})
    assert isinstance(store, SQLiteHarnessEventStore)


@pytest.mark.parametrize("env", [
    {"MARKET_AGENT_ENVIRONMENT": "production"},
    {"MARKET_AGENT_ENVIRONMENT": "staging", "MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND": "sqlite"},
    {},  # unset is strict
    {"MARKET_AGENT_ENVIRONMENT": "development", "ENABLE_LIVE_TRADING": "true"},  # live trading is strict
], ids=["production-default", "staging-explicit", "unset", "dev-live"])
def test_strict_processes_refuse_sqlite(tmp_path, env):
    path = tmp_path / "h.db"
    with pytest.raises(HarnessStoreConfigurationError, match="refused in strict mode"):
        harness_event_store_from_environment({**env, "MARKET_AGENT_HARNESS_EVENT_STORE_PATH": str(path)})
    assert not path.exists()  # refused before anything is created


def test_explicit_override_allows_sqlite_for_a_single_host_rig(tmp_path):
    store = harness_event_store_from_environment({
        "MARKET_AGENT_ENVIRONMENT": "staging", HARNESS_STORE_ALLOW_SQLITE_ENV: "true",
        "MARKET_AGENT_HARNESS_EVENT_STORE_PATH": str(tmp_path / "h.db")})
    assert isinstance(store, SQLiteHarnessEventStore)
    with pytest.raises(HarnessStoreConfigurationError):
        harness_event_store_from_environment({
            "MARKET_AGENT_ENVIRONMENT": "staging", HARNESS_STORE_ALLOW_SQLITE_ENV: "no",
            "MARKET_AGENT_HARNESS_EVENT_STORE_PATH": str(tmp_path / "h2.db")})


def test_host_bindings_refuse_sqlite_in_strict_mode(tmp_path):
    from deployment.host.bindings import create_bindings
    from deployment.host.keygen import write_key_pair

    write_key_pair(tmp_path, "host-rsa-review7-1")
    env = {"MARKET_AGENT_ENVIRONMENT": "staging",
           "MARKET_AGENT_HARNESS_SIGNING_KEY_FILE": str(tmp_path / "host-rsa-review7-1.key"),
           "MARKET_AGENT_HARNESS_SIGNING_KEY_ID": "host-rsa-review7-1",
           "MARKET_AGENT_HARNESS_TRUSTED_KEYS": str(tmp_path / "trusted_keys.json"),
           "MARKET_AGENT_HARNESS_EVENT_STORE_PATH": str(tmp_path / "events.sqlite3")}
    import market_agent.workflow_execution_backend as execution_backend

    saved = (execution_backend._PINNED_PUBLIC_KEYS, execution_backend._EXPECTED_TRUST_CONFIG_DIGEST)
    try:
        with pytest.raises(HarnessStoreConfigurationError):
            create_bindings(env=env)
    finally:
        execution_backend._PINNED_PUBLIC_KEYS, execution_backend._EXPECTED_TRUST_CONFIG_DIGEST = saved


# --------------------------------------------------------------------------- the receipt signing key id


def test_strict_production_refuses_a_staging_key_id(tmp_path):
    from deployment.host.keygen import write_key_pair
    from deployment.host.signers import (
        FileKeyReceiptSigner,
        SignerConfigurationError,
        check_signer_trusted,
        signer_from_environment,
        signing_key_id_problems,
    )

    production = {"MARKET_AGENT_ENVIRONMENT": "production"}
    assert signing_key_id_problems("host-rsa-staging-1", production)
    assert signing_key_id_problems("HOST-RSA-STAGING", production)
    assert signing_key_id_problems("host-rsa-production-1", production) == []
    # Staging and development may sign with a staging key.
    assert signing_key_id_problems("host-rsa-staging-1", {"MARKET_AGENT_ENVIRONMENT": "staging"}) == []
    assert signing_key_id_problems("host-rsa-staging-1", {"MARKET_AGENT_ENVIRONMENT": "development"}) == []

    key_path, _trusted = write_key_pair(tmp_path, "host-rsa-staging-1")
    key_path.chmod(0o600)
    env = {**production, "MARKET_AGENT_HARNESS_SIGNING_KEY_FILE": str(key_path),
           "MARKET_AGENT_HARNESS_SIGNING_KEY_ID": "host-rsa-staging-1"}
    with pytest.raises(SignerConfigurationError, match="names a staging key"):
        signer_from_environment(env)
    # A signer built elsewhere (the KMS factory) is checked at the trust check too.
    signer = FileKeyReceiptSigner(key_path, "host-rsa-staging-1", env={})
    with pytest.raises(SignerConfigurationError, match="names a staging key"):
        check_signer_trusted(signer, production)


# --------------------------------------------------------------------------- Compose


@pytest.mark.parametrize("overlay,anchor", [(STAGING, "x-staging-env"), (PRODUCTION, "x-prod-env")],
                         ids=["staging", "production"])
def test_compose_overlays_run_the_phase7_stores(overlay, anchor):
    document = _load(overlay)
    env = document[anchor]
    assert env["EVENT_BUS_BACKEND"] == "redis"
    assert env["MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND"] == "postgres"
    assert env["SIGNER_JOURNAL_PATH"] == "/var/lib/agent-trader-signer/signer-journal.jsonl"
    ship = document["services"]["signer-journal-ship"]
    assert ship["extends"] == {"file": "../docker/signer.compose.yaml", "service": "signer-journal-ship"}
    assert ship["depends_on"]["signer"]["condition"] == "service_healthy"


def test_compose_signer_journal_shipper_runs_as_the_signer_without_the_trading_key():
    services = _load(SIGNER)["services"]
    signer, ship = services["signer"], services["signer-journal-ship"]
    assert ship["user"] == signer["user"] == "signer"
    assert [item["source"] if isinstance(item, dict) else item for item in ship["secrets"]] == ["signer_journal_key"]
    volumes = {item.split(":")[1]: item.split(":")[0] for item in ship["volumes"]}
    assert volumes["/var/lib/agent-trader-signer"] == "signer-state"
    assert volumes[ship["environment"]["SIGNER_JOURNAL_SHIP_DIR"]] == "journal-ship"  # the order journal's sink
    assert ship["environment"]["SIGNER_JOURNAL_PATH"] == signer["environment"]["ORDER_JOURNAL_PATH"]
    assert ship["environment"]["SIGNER_JOURNAL_KEY_FILE"] == signer["environment"]["ORDER_JOURNAL_KEY_FILE"]
    command = " ".join(ship["command"])
    assert "journal ship --journal signer" in command and "journal verify --journal signer" in command
    # The shared sink is group-writable for both users (agent-trader-sign).
    dockerfile = (ROOT / "deploy/docker/Dockerfile").read_text(encoding="utf-8")
    assert "chown agent:agent-trader-sign /app/journal-ship && chmod 2770 /app/journal-ship" in dockerfile
