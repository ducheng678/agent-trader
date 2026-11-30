"""Phase 7: the production example starts in strict mode with every built safeguard on.

Loads ``config/production.env.example`` with a stage overlay
(``config/stages/production.env``, and the staging and go-live variants),
moves every host path into a temporary directory, creates the HMAC key files
and the API token file a person would create, and runs every start-up check
the trader (``unified_market_agent.main``), the signer, the watchers and the
backend (``market_agent/backend/container.py``, ``api._build_security``,
``__main__``) run. No problem may remain except the ones listed in
``NEEDS_A_PERSON``: values and files that only an operator can provide (an
account address, signed Harness artifacts, a running signer, a webhook
secret, the Postgres DSN and admin capability secret).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Callable, Dict, List, Mapping

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "config" / "production.env.example"
STAGES = ROOT / "config" / "stages"

# Problems a person must resolve before the first start, by start-up check.
# Each entry is (check, regular expression of the problem, what the person does).
NEEDS_A_PERSON: tuple[tuple[str, str, str], ...] = (
    ("validate_live_runtime_config", r"HL_ACCOUNT_ADDRESS: is required",
     "set HL_ACCOUNT_ADDRESS to the trading account"),
    ("harness_files", r"MARKET_AGENT_HARNESS_(TRUSTED_KEYS|SIGNING_KEY_FILE|CONFIDENCE_ARTIFACT) .* does not exist",
     "install the Harness trust roots, receipt signing key (or the KMS factory) and the signed confidence artifact"),
    ("harness_signer", r"(points at a missing file|not in the trusted execution key set)",
     "install the Harness receipt signing key and add its public key to the trust roots"),
    ("approval_notifier", r"WORKFLOW_APPROVAL_WEBHOOK_SECRET_FILE .* does not exist",
     "write the approvers' webhook HMAC secret to WORKFLOW_APPROVAL_WEBHOOK_SECRET_FILE (owner-only) "
     "and point the URL at the approvers' webhook"),
    ("backend_secrets", r"MARKET_AGENT_(POSTGRES_DSN|ADMIN_CAPABILITY_SECRET)_FILE .* does not exist",
     "write the Postgres DSN and the admin capability secret to their owner-only *_FILE files"),
    ("approval_store", r"MARKET_AGENT_POSTGRES_DSN_FILE .* does not exist",
     "write the Postgres DSN the trader and the backend share to MARKET_AGENT_POSTGRES_DSN_FILE"),
    ("risk_limits_from_policy", r"release \w+ is not signed: .*UNSIGNED: placeholder",
     "sign the preset's release in security/policy/releases.json (author, and a distinct second_approver for live)"),
    ("lease_startup_problems", r"REDIS_PASSWORD_FILE .* does not exist",
     "write this service's Redis ACL password to REDIS_PASSWORD_FILE (owner-only; review 7: Redis requires auth)"),
    ("backend_settings", r"REDIS_PASSWORD_FILE .* does not exist",
     "write the backend's Redis ACL password to REDIS_PASSWORD_FILE (owner-only)"),
    ("signer_startup_problems", r"HL_SIGNER=remote: the signer at .* is unavailable",
     "start agent-trader-signer (key installed, HL_SIGNER_ALLOWED_UIDS set) before the trader"),
)

# Host paths in the examples and where the test puts them. Paths into the
# checkout resolve to this repository; everything else to tmp_path.
_CHECKOUT_DIRS = ("deploy", "config", "prompts", "security")
_HOST_PREFIXES = ("/etc/agent-trader", "/opt/agent-trader", "/srv/agent-trader-journal-ship",
                  "/run/agent-trader-signer", "/var/lib/agent-trader-signer", "/run/secrets", "/app")
# HMAC keys a person generates (>= 32 random bytes, owner-only).
_HMAC_KEY_VARS = ("ORDER_JOURNAL_KEY_FILE", "EVENTS_SIGNING_KEY_FILE", "SECURITY_DRILL_KEY_FILE",
                  "RELEASE_PROMOTION_KEY_FILE")
_PERSON_SECRETS = ("MARKET_AGENT_POSTGRES_DSN", "MARKET_AGENT_ADMIN_CAPABILITY_SECRET")
_PERSON_SECRET_FILES = tuple(f"{name}_FILE" for name in _PERSON_SECRETS)


def parse_env_file(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.partition("=")
        assert sep, f"{path.name}: not NAME=value: {raw!r}"
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", name), f"{path.name}: bad name {name!r}"
        values[name] = value
    return values


def _relocate(value: str, tmp: Path) -> str:
    for prefix in _HOST_PREFIXES:
        if value == prefix or value.startswith(prefix + "/"):
            rest = value[len(prefix):].lstrip("/")
            if prefix in ("/opt/agent-trader", "/app") and rest.split("/", 1)[0] in _CHECKOUT_DIRS:
                return str(ROOT / rest)
            return str(tmp / prefix.strip("/").replace("/", "_") / rest)
    return value


def build_environment(overlay: str, tmp: Path, **extra: str) -> Dict[str, str]:
    env = parse_env_file(EXAMPLE)
    env.update(parse_env_file(STAGES / f"{overlay}.env"))
    env.update(extra)
    env = {name: _relocate(value, tmp) for name, value in env.items()}
    for name in _HMAC_KEY_VARS:
        if env.get(name):
            key = Path(env[name])
            key.parent.mkdir(parents=True, exist_ok=True)
            key.write_bytes(hashlib.sha256(name.encode()).hexdigest().encode())  # 64 bytes
            key.chmod(0o600)
    tokens = Path(env["MARKET_AGENT_API_TOKENS_FILE"])
    tokens.parent.mkdir(parents=True, exist_ok=True)
    tokens.write_text(json.dumps({"tokens": {
        "sha256:" + hashlib.sha256(b"operator-token").hexdigest(): {"principal": "operator", "scopes": ["*"]},
        "sha256:" + hashlib.sha256(b"prometheus-token").hexdigest(): {"principal": "prometheus",
                                                                       "scopes": ["metrics:read"]},
    }}), encoding="utf-8")
    tokens.chmod(0o640)
    for name in ("TRADING_HALT_PATH", "RISK_GUARD_STATE_PATH", "RISK_SESSION_STATE_PATH"):
        Path(env[name]).parent.mkdir(parents=True, exist_ok=True)
    Path(env["TRADER_LOCK_DIR"]).mkdir(parents=True, exist_ok=True)
    return env


@pytest.fixture
def apply_env(monkeypatch):
    def apply(env: Mapping[str, str]) -> None:
        for name in list(os.environ):
            if name.startswith(("MARKET_AGENT_", "HL_", "RISK_", "ORDER_JOURNAL_", "EVENTS_", "SECURITY_",
                                "TRADER_", "OTEL_", "WORKFLOW_", "LLM_", "LIVE_PROMPT_", "OUTCOME_",
                                "TRADING_", "MAX_PLANNED_", "ENABLE_LIVE", "HYPERLIQUID_", "DECISION_")):
                monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)

    return apply


def _run(checks: Dict[str, Callable[[], object]]) -> Dict[str, List[str]]:
    found: Dict[str, List[str]] = {}
    for name, check in checks.items():
        try:
            result = check()
        except Exception as exc:  # every refusal is reported, not raised
            problems = getattr(exc, "problems", None)
            found[name] = [str(item) for item in problems] if problems else [f"{type(exc).__name__}: {exc}"]
            continue
        if isinstance(result, list):
            found[name] = [str(item) for item in result]
    return {name: items for name, items in found.items() if items}


def startup_checks(env: Mapping[str, str]) -> Dict[str, Callable[[], object]]:
    """Every start-up check of the trader, signer client, watchers and backend, on ``env``."""
    from market_agent import convergence
    from market_agent.approvals import notifier_from_environment, store_from_environment
    from market_agent.backend import api as backend_api
    from market_agent.backend.api_security import TokenRegistry, strict_environment
    from market_agent.backend.settings import BackendSettings
    from market_agent.execution import lease
    from market_agent.execution.key_custody import signer_startup_problems
    from market_agent.execution.order_journal import OrderJournal
    from market_agent.execution.risk_guard import RiskLimits
    from market_agent.ops import budget_ledger, tracing
    from market_agent.prompt_bundles import live_bundle
    from market_agent.providers.policy import load_model_policy
    from market_agent.runtime_config import validate_live_runtime_config
    from market_agent.security import drill_injector, event_signing
    from market_agent.security.policy import active_policy
    from market_agent.workflow_degradation import DegradationPolicy, default_degradation_ladder

    def backend_settings() -> object:
        # The DSN and the admin secret are files a person writes (checked
        # by backend_secrets); a placeholder DSN stands in so every other
        # backend setting is validated.
        saved = {name: os.environ.pop(name, None) for name in _PERSON_SECRET_FILES}
        previous = os.environ.get("MARKET_AGENT_POSTGRES_DSN")
        os.environ.setdefault("MARKET_AGENT_POSTGRES_DSN", "postgresql://market_agent@postgres.internal/market_agent")
        try:
            settings = BackendSettings.from_env().validate()
        finally:
            if previous is None:
                os.environ.pop("MARKET_AGENT_POSTGRES_DSN", None)
            for name, value in saved.items():
                if value is not None:
                    os.environ[name] = value
        assert settings.redis_url and settings.api_tokens_file
        assert settings.environment == env["MARKET_AGENT_ENVIRONMENT"]
        # Loopback only on the host; the TLS proxy in deploy/edge/ is the way in.
        assert settings.api_host == "127.0.0.1" or env["MARKET_AGENT_ENVIRONMENT"] == "staging"
        return None

    def backend_tokens() -> object:
        # api._build_security: strict needs a non-empty per-principal registry.
        assert backend_api.ConfigurationError  # the error the backend raises
        registry = TokenRegistry.from_file(env["MARKET_AGENT_API_TOKENS_FILE"])
        assert strict_environment(env["MARKET_AGENT_ENVIRONMENT"]) and len(registry) >= 1
        assert "MARKET_AGENT_API_TOKEN" not in env
        return None

    def event_bus() -> object:
        key, required = event_signing.resolve_signing(env)
        assert required and key is not None
        return None

    def order_journal() -> object:
        journal = OrderJournal.from_env(env)
        assert journal.hmac_key is not None
        assert env.get("ORDER_JOURNAL_SHIP_DIR") or env.get("ORDER_JOURNAL_SHIP_URL")
        return None

    def harness_files() -> object:
        return [f"{name} {env[name]} does not exist" for name in (
            "MARKET_AGENT_HARNESS_TRUSTED_KEYS", "MARKET_AGENT_HARNESS_SIGNING_KEY_FILE",
            "MARKET_AGENT_HARNESS_CONFIDENCE_ARTIFACT") if not Path(env[name]).exists()]

    def harness_signer() -> object:
        from deployment.host.signers import check_signer_trusted, signer_from_environment

        check_signer_trusted(signer_from_environment(env), env)
        return None

    def backend_secrets() -> object:
        # Secrets come from owner-only files (*_FILE), never from the example.
        assert not any(env.get(name) for name in _PERSON_SECRETS)
        return [f"{name} {env[name]} does not exist" for name in _PERSON_SECRET_FILES
                if env.get(name) and not Path(env[name]).exists()] + [
            f"{name} is not set" for name in _PERSON_SECRET_FILES
            if not env.get(name) and env["MARKET_AGENT_ENVIRONMENT"] == "production"]

    def approval_store() -> object:
        # Strict mode refuses every exceptional action (the first trade on a
        # symbol among them) when no approval store is configured.
        assert env.get("WORKFLOW_APPROVAL_DATABASE_PATH")
        assert store_from_environment(env) is not None
        return None

    def degradation() -> object:
        DegradationPolicy.from_environment(env)
        assert default_degradation_ladder(env) is not None
        return None

    def otel() -> object:
        assert tracing.exporter_name_from_env(env) == "otlp"
        return None

    def budgets() -> object:
        limits = budget_ledger.BudgetLimits.from_env(env)
        assert limits.shared_limits_set
        return None

    def lease_settings() -> object:
        config = lease.LeaseConfig.from_env(env)
        assert config.configured and config.required
        return lease.lease_startup_problems(env)

    return {
        # unified_market_agent.main, in order
        "validate_live_runtime_config": lambda: validate_live_runtime_config(env),
        "resolve_decision_source": lambda: convergence.resolve_decision_source(env),
        "signer_startup_problems": lambda: signer_startup_problems(env),
        "lease_startup_problems": lease_settings,
        # what building the agent and the executor loads
        "security_policy": lambda: active_policy(env),
        "risk_limits_from_policy": lambda: RiskLimits.from_env(env),
        "order_journal": order_journal,
        "live_prompt_release": lambda: live_bundle().release_id == env["LIVE_PROMPT_RELEASE"] or ["pin mismatch"],
        "model_policy": load_model_policy,
        "budgets": budgets,
        "otel": otel,
        "degradation": degradation,
        # watchers and the event reader
        "event_bus": event_bus,
        "drill_key": lambda: drill_injector.load_signing_key(env),
        # backend: __main__, container.create, api._build_security, governed host
        "backend_settings": backend_settings,
        "backend_tokens": backend_tokens,
        "backend_secrets": backend_secrets,
        "approval_notifier": lambda: notifier_from_environment(env),
        "approval_store": approval_store,
        "harness_files": harness_files,
        "harness_signer": harness_signer,
    }


def _unexpected(found: Dict[str, List[str]]) -> Dict[str, List[str]]:
    left: Dict[str, List[str]] = {}
    for check, problems in found.items():
        rest = [problem for problem in problems
                if not any(check == name and re.search(pattern, problem) for name, pattern, _ in NEEDS_A_PERSON)]
        if rest:
            left[check] = rest
    return left


def _needs_person(found: Dict[str, List[str]]) -> set[str]:
    return {name for name, pattern, _ in NEEDS_A_PERSON
            if any(re.search(pattern, problem) for problem in found.get(name, []))}


def test_production_example_is_strict_with_every_safeguard_on(tmp_path, apply_env):
    from market_agent.security.environment import is_strict

    env = build_environment("production", tmp_path)
    apply_env(env)
    assert is_strict(env)
    assert env["SECURITY_POLICY_PRESET"] == "shadow" and env["ENABLE_LIVE_TRADING"] == "false"
    assert env["HL_SIGNER"] == "remote" and env["TRADER_LEASE_BACKEND"] == "redis"
    assert env["TRADER_REQUIRE_LEASE"] == "true" and env["WORKFLOW_DEGRADATION_ENABLED"] == "true"
    found = _run(startup_checks(env))
    assert _unexpected(found) == {}, json.dumps(_unexpected(found), indent=1)
    assert _needs_person(found) == {"validate_live_runtime_config", "harness_files", "harness_signer",
                                    "approval_notifier", "backend_secrets", "approval_store", "lease_startup_problems",
                                    "backend_settings"}


def test_production_go_live_needs_only_people(tmp_path, apply_env):
    """The same files with the go-live switch: live preset, live trading on."""
    env = build_environment("production", tmp_path, ENABLE_LIVE_TRADING="true", SECURITY_POLICY_PRESET="live")
    apply_env(env)
    found = _run(startup_checks(env))
    assert _unexpected(found) == {}, json.dumps(_unexpected(found), indent=1)
    assert {"signer_startup_problems", "risk_limits_from_policy"} <= _needs_person(found)


def test_staging_overlay_starts_with_the_remote_signer(tmp_path, apply_env):
    from market_agent.execution.key_custody import signer_startup_problems

    env = build_environment("staging", tmp_path)
    apply_env(env)
    assert env["ENABLE_LIVE_TRADING"] == "true" and env["SECURITY_POLICY_PRESET"] == "testnet"
    # The audit's refusal ("HL_SIGNER=remote is required") is gone; only the
    # signer daemon itself must be running.
    assert all("HL_SIGNER=remote is required" not in problem for problem in signer_startup_problems(env, probe=False))
    assert signer_startup_problems(env, probe=False) == []
    found = _run(startup_checks(env))
    assert _unexpected(found) == {}, json.dumps(_unexpected(found), indent=1)


def test_strict_mode_ignores_no_risk_override_in_the_examples():
    """RISK_* overrides are refused outside the dev preset, so the strict files set none."""
    from market_agent.security.policy import RISK_ENV_OVERRIDES

    names = {name for group in RISK_ENV_OVERRIDES.values() for name in group}
    for path in (EXAMPLE, STAGES / "production.env", STAGES / "staging.env"):
        assert names.isdisjoint(parse_env_file(path)), path.name
    text = EXAMPLE.read_text(encoding="utf-8")
    assert "take every hard limit" in text and "security/policy/<preset>.yaml" in text


def test_examples_hold_no_secret_values():
    for path in (EXAMPLE, *sorted(STAGES.glob("*.env"))):
        values = parse_env_file(path)
        assert "MARKET_AGENT_API_TOKEN" not in values
        assert "HL_SECRET_KEY" not in values and "HL_SECRET_KEY_FILE" not in values
        assert "HL_SIGNER_ALLOWED_UIDS" not in values  # the signer unit's drop-in sets it
        for name, value in values.items():
            if name.endswith(("_SECRET", "_PASSWORD", "_TOKEN")):
                pytest.fail(f"{path.name}: {name} must come from a secrets file")
            assert not re.search(r"0x[0-9a-fA-F]{64}", value), f"{path.name}: {name} looks like a key"


def test_needs_a_person_list_is_documented():
    assert len({name for name, _, _ in NEEDS_A_PERSON}) == len(NEEDS_A_PERSON)
    assert all(action for _, _, action in NEEDS_A_PERSON)


@pytest.mark.parametrize("overlay", ["development", "staging", "production"])
def test_every_stage_names_an_approval_store(overlay, tmp_path, apply_env, monkeypatch):
    """Without an approval store strict mode refuses every first trade on a symbol (AGT-04)."""
    import psycopg

    from market_agent import approvals
    from market_agent.approvals import SqliteApprovalStore, store_from_environment

    dsns: List[str] = []
    monkeypatch.setattr(psycopg, "connect", lambda dsn: dsns.append(dsn))
    monkeypatch.setattr(approvals, "PostgresApprovalStore",
                        lambda factory, namespace: ("postgres", factory()))

    env = build_environment(overlay, tmp_path)
    assert env.get("WORKFLOW_APPROVAL_DATABASE_PATH"), overlay
    stage = parse_env_file(STAGES / f"{overlay}.env")
    assert stage.get("WORKFLOW_APPROVAL_DATABASE_PATH"), f"{overlay}.env must name the approval store itself"
    if env.get("WORKFLOW_APPROVAL_BACKEND") == "postgres":
        # The trader reaches the shared store through the DSN file, not backend.secrets.env.
        dsn_file = Path(env["MARKET_AGENT_POSTGRES_DSN_FILE"])
        dsn_file.parent.mkdir(parents=True, exist_ok=True)
        dsn_file.write_text("postgresql://agent_trader@postgres.internal/agent_trader\n", encoding="utf-8")
        dsn_file.chmod(0o600)
        apply_env(env)
        assert store_from_environment(env)[0] == "postgres"
        assert dsns == ["postgresql://agent_trader@postgres.internal/agent_trader"]
    else:
        env["WORKFLOW_APPROVAL_DATABASE_PATH"] = str(tmp_path / "approvals.sqlite3")
        apply_env(env)
        assert isinstance(store_from_environment(env), SqliteApprovalStore)


# --------------------------------------------------------------------------- Phase 7 stores (review 7, M3)

SYSTEMD = ROOT / "deploy" / "systemd"


def _never_connect() -> object:
    raise RuntimeError("the test never connects to Postgres")


@pytest.mark.parametrize("overlay", ["staging", "production"])
def test_strict_stages_turn_on_the_phase7_stores(overlay, tmp_path, apply_env):
    """Redis event bus, Postgres Harness event store and the named signer journal in every strict stage."""
    from market_agent.ingest import event_bus
    from market_agent.security.environment import is_strict
    from market_agent.workflow_session import PostgresHarnessEventStore, harness_event_store_from_environment

    stage = parse_env_file(STAGES / f"{overlay}.env")
    for name in ("EVENT_BUS_BACKEND", "MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND", "SIGNER_JOURNAL_PATH"):
        assert stage.get(name), f"{overlay}.env must set {name} itself"
    env = build_environment(overlay, tmp_path)
    apply_env(env)
    assert is_strict(env)
    assert event_bus.resolve_backend(env) == "redis"
    assert env["MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND"] == "postgres"
    assert "MARKET_AGENT_HARNESS_ALLOW_SQLITE_IN_STRICT" not in env
    import market_agent.workflow_session as workflow_session

    created: List[object] = []
    original = workflow_session.PostgresHarnessEventStore.__init__

    def record(self, factory, *args, **kwargs):  # no database in the test: record the choice only
        created.append(factory)

    workflow_session.PostgresHarnessEventStore.__init__ = record  # type: ignore[method-assign]
    try:
        store = harness_event_store_from_environment(env, connection_factory=_never_connect)
    finally:
        workflow_session.PostgresHarnessEventStore.__init__ = original  # type: ignore[method-assign]
    assert isinstance(store, PostgresHarnessEventStore) and created == [_never_connect]
    # The same files with SQLite are refused in strict mode (REL-04).
    with pytest.raises(ValueError, match="refused in strict mode"):
        harness_event_store_from_environment({**env, "MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND": "sqlite"})
    assert env["SIGNER_JOURNAL_PATH"].endswith("signer-journal.jsonl")


def test_production_example_sets_the_phase7_stores():
    example = parse_env_file(EXAMPLE)
    assert example["EVENT_BUS_BACKEND"] == "redis"
    assert example["MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND"] == "postgres"
    assert example["SIGNER_JOURNAL_PATH"] == "/var/lib/agent-trader-signer/signer-journal.jsonl"
    # The signer unit writes exactly that journal.
    signer_unit = (SYSTEMD / "agent-trader-signer.service").read_text(encoding="utf-8")
    assert f"ORDER_JOURNAL_PATH={example['SIGNER_JOURNAL_PATH']}" in signer_unit


def test_production_signs_with_a_production_key_id(tmp_path, apply_env):
    from deployment.host.signers import SignerConfigurationError, signer_from_environment

    for path in (EXAMPLE, STAGES / "production.env"):
        values = parse_env_file(path)
        for name in ("MARKET_AGENT_HARNESS_SIGNING_KEY_ID", "MARKET_AGENT_HARNESS_SIGNING_KEY_FILE"):
            assert "staging" not in values.get(name, "").lower(), (path.name, name)
    env = build_environment("production", tmp_path)
    assert env["MARKET_AGENT_HARNESS_SIGNING_KEY_ID"] == "host-rsa-production-1"
    # Strict production refuses the staging key id before it even opens the key file.
    staged = {**env, "MARKET_AGENT_HARNESS_SIGNING_KEY_ID": "host-rsa-staging-1"}
    apply_env(staged)
    with pytest.raises(SignerConfigurationError, match="staging"):
        signer_from_environment(staged)


def test_signer_journal_is_shipped_and_backed_up_by_the_signer_user():
    service = (SYSTEMD / "agent-trader-signer-journal-ship.service").read_text(encoding="utf-8")
    timer = (SYSTEMD / "agent-trader-signer-journal-ship.timer").read_text(encoding="utf-8")
    signer_unit = (SYSTEMD / "agent-trader-signer.service").read_text(encoding="utf-8")
    user = re.search(r"^User=(\S+)", signer_unit, re.M).group(1)
    assert re.search(rf"^User={re.escape(user)}$", service, re.M), "ship unit runs as the signer user"
    assert "StateDirectoryMode=0700" in signer_unit  # why it must
    assert "journal ship --journal signer" in service
    assert "journal verify --journal signer --require-anchor" in service
    # Same off-host sink as the order journal (ORDER_JOURNAL_SHIP_DIR / _URL from agent-trader.env).
    assert "EnvironmentFile=/etc/agent-trader/agent-trader.env" in service
    assert "ORDER_JOURNAL_SHIP_DIR" in service and "/srv/agent-trader-journal-ship" in service
    journal_unit = (SYSTEMD / "agent-trader-journal.service").read_text(encoding="utf-8")
    assert re.search(r"ReadWritePaths=.*/srv/agent-trader-journal-ship", journal_unit)
    assert "LoadCredential=signer_journal_key:" in service
    assert "SIGNER_JOURNAL_KEY_FILE=%d/signer_journal_key" in service
    assert "scripts/backup/backup.py --only signer_journal" in service
    assert "OnUnitActiveSec=5min" in timer and "WantedBy=timers.target" in timer
    # The agent-trader units leave the signer journal alone (they cannot read it).
    assert "--journal orders" in journal_unit
    backup_unit = (SYSTEMD / "agent-trader-backup.service").read_text(encoding="utf-8")
    assert re.search(r"^UnsetEnvironment=.*\bSIGNER_JOURNAL_PATH\b", backup_unit, re.M)
