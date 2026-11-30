"""Reference Harness host (AGT-01): trust roots, signers, artifact, plans, evidence re-check."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import os
from pathlib import Path

import pytest

import market_agent.workflow_execution_backend as execution_backend
from deployment.host import plans
from deployment.host.bindings import create_bindings
from deployment.host.confidence import ConfidenceArtifactError, load_confidence_artifact
from deployment.host.keygen import write_key_pair
from deployment.host.make_confidence_artifact import DEFAULT_PARAMETERS, build_artifact, load_parameters, write_artifact
from deployment.host.rsa_keys import parse_private_key_pem, private_key_pem, public_key_pem
from deployment.host.signers import (
    FileKeyReceiptSigner,
    KmsReceiptSigner,
    SignerConfigurationError,
    check_signer_trusted,
    signer_from_environment,
)
from deployment.host.staging_run import default_payload
from market_agent.workflow_contracts import (
    Action,
    DecisionDraft,
    KnowledgeStatus,
    TerminalMode,
    WorkflowRequest,
    WorkflowResult,
)
from market_agent.workflow_harness_contracts import RunState


@pytest.fixture(autouse=True)
def _restore_trust_roots(monkeypatch):
    monkeypatch.setattr(execution_backend, "_PINNED_PUBLIC_KEYS", execution_backend._PINNED_PUBLIC_KEYS)
    monkeypatch.setattr(
        execution_backend, "_EXPECTED_TRUST_CONFIG_DIGEST", execution_backend._EXPECTED_TRUST_CONFIG_DIGEST
    )


@pytest.fixture(scope="module")
def key_dir(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("host-keys")
    write_key_pair(directory, "host-rsa-test-1")
    write_key_pair(directory / "other", "host-rsa-test-2")
    return directory


def _env(key_dir: Path, **extra: str) -> dict[str, str]:
    return {
        "MARKET_AGENT_ENVIRONMENT": "staging",
        "MARKET_AGENT_HARNESS_SIGNING_KEY_FILE": str(key_dir / "host-rsa-test-1.key"),
        "MARKET_AGENT_HARNESS_SIGNING_KEY_ID": "host-rsa-test-1",
        "MARKET_AGENT_HARNESS_TRUSTED_KEYS": str(key_dir / "trusted_keys.json"),
        # Single-host test rig: the explicit SQLite override (REL-04).
        "MARKET_AGENT_HARNESS_ALLOW_SQLITE_IN_STRICT": "true",
        **extra,
    }


# --- trusted keys ---------------------------------------------------------------


def test_trusted_keys_file_adds_keys_and_keeps_the_compiled_default(key_dir: Path) -> None:
    default_ids = set(execution_backend._DEFAULT_PINNED_PUBLIC_KEYS)
    digest = execution_backend.install_trusted_keys_from_environment(_env(key_dir))

    trusted = execution_backend.trusted_execution_public_keys()
    assert default_ids <= set(trusted)
    assert "host-rsa-test-1" in trusted
    assert digest == execution_backend.trusted_execution_config_digest()
    assert digest != "b2c85efa22de500b345d39fe9b7452395b8f3a54e4972d2bbf3ebabcd0312103"


def test_unset_trusted_keys_leaves_the_compiled_default() -> None:
    digest = execution_backend.install_trusted_keys_from_environment({})
    assert digest == "b2c85efa22de500b345d39fe9b7452395b8f3a54e4972d2bbf3ebabcd0312103"


def test_trusted_keys_cannot_replace_an_existing_key(key_dir: Path, tmp_path: Path) -> None:
    other = (key_dir / "other" / "trusted_keys.json").read_text()
    pem = json.loads(other)["keys"]["host-rsa-test-2"]
    (tmp_path / "keys.json").write_text(json.dumps({
        "schema_version": "harness-trusted-keys-v1", "keys": {"host-rsa-2026-01": pem},
    }))
    with pytest.raises(execution_backend.InvalidExecutionInputError):
        execution_backend.install_trusted_execution_keys(
            execution_backend.load_trusted_keys_file(tmp_path / "keys.json")
        )


def test_trusted_keys_file_rejects_private_keys(key_dir: Path, tmp_path: Path) -> None:
    private = (key_dir / "host-rsa-test-1.key").read_text()
    (tmp_path / "keys.json").write_text(json.dumps({
        "schema_version": "harness-trusted-keys-v1", "keys": {"leaked": private},
    }))
    with pytest.raises(execution_backend.InvalidExecutionInputError):
        execution_backend.load_trusted_keys_file(tmp_path / "keys.json")


def test_pem_round_trip_and_signature_verifies(key_dir: Path) -> None:
    key = parse_private_key_pem((key_dir / "host-rsa-test-1.key").read_text())
    assert parse_private_key_pem(private_key_pem(key)) == key
    assert execution_backend.parse_rsa_public_key_pem(public_key_pem(key.public_key)) == key.public_key
    signature = key.sign_pkcs1v15_sha256(b"payload")
    assert execution_backend.verify_rsa_pkcs1v15_sha256(key.public_key, b"payload", signature)
    assert not execution_backend.verify_rsa_pkcs1v15_sha256(key.public_key, b"other", signature)


# --- signers --------------------------------------------------------------------


def test_strict_environment_refuses_an_untrusted_signer(key_dir: Path) -> None:
    env = _env(key_dir)
    del env["MARKET_AGENT_HARNESS_TRUSTED_KEYS"]
    signer = signer_from_environment(env)
    with pytest.raises(SignerConfigurationError, match="not in the trusted"):
        check_signer_trusted(signer, env)
    with pytest.raises(SignerConfigurationError):
        create_bindings(env=env)


def test_relaxed_environment_self_trusts_a_development_signer(key_dir: Path) -> None:
    env = _env(key_dir, MARKET_AGENT_ENVIRONMENT="development")
    del env["MARKET_AGENT_HARNESS_TRUSTED_KEYS"]
    signer = signer_from_environment(env)
    check_signer_trusted(signer, env)
    # Review L3: trusted for execution receipts only, never as an artifact trust root.
    assert execution_backend.receipt_verification_public_keys()["host-rsa-test-1"] == signer.public_key()
    assert "host-rsa-test-1" not in execution_backend.trusted_execution_public_keys()


def test_file_signer_requires_an_owner_only_key_file(key_dir: Path, tmp_path: Path) -> None:
    loose = tmp_path / "loose.key"
    loose.write_text((key_dir / "host-rsa-test-1.key").read_text())
    os.chmod(loose, 0o644)
    with pytest.raises(SignerConfigurationError, match="chmod 600"):
        FileKeyReceiptSigner(loose, "host-rsa-test-1", env={})


def test_kms_signer_delegates_signing_and_checks_the_result(key_dir: Path) -> None:
    key = parse_private_key_pem((key_dir / "host-rsa-test-1.key").read_text())

    class FakeKms:
        def public_key_pem(self, key_reference: str) -> str:
            return public_key_pem(key.public_key)

        def sign_digest(self, key_reference: str, digest: bytes) -> bytes:
            assert len(digest) == 32
            return bytes.fromhex(key.sign_pkcs1v15_sha256(b"message"))

    signer = KmsReceiptSigner(FakeKms(), key_reference="kms://key/1", key_id="host-rsa-test-1")
    assert execution_backend.verify_rsa_pkcs1v15_sha256(signer.public_key(), b"message", signer.sign(b"message"))
    with pytest.raises(SignerConfigurationError):
        signer.sign(b"a different message")
    with pytest.raises(SignerConfigurationError, match="KmsSigningClient"):
        signer_from_environment({"MARKET_AGENT_HARNESS_SIGNER": "kms"})


# --- plans ----------------------------------------------------------------------


def test_reference_plans_cover_both_modes_without_side_effects() -> None:
    compiler = plans.plan_compiler()
    for trigger, template in (("passive_event_trigger", "reference-passive-v1"), ("active_refresh", "reference-active-v1")):
        plan = compiler.compile(
            WorkflowRequest(workflow_id="run", trace_id="trace", user_query="q", trigger_reason=trigger),
            plans.pinned_versions(),
        )
        assert plan.template_id == template
        assert plan.allows_side_effects is False
        assert not any(stage.allows_side_effects for stage in plan.stages)
        assert {worker.worker_id for worker in plan.workers} >= {"decision_planner-agent", "reflection-agent"}


# --- confidence artifact ------------------------------------------------------------


def _artifact(key_dir: Path, tmp_path: Path, **updates: object) -> Path:
    execution_backend.install_trusted_keys_from_environment(_env(key_dir))
    signer = FileKeyReceiptSigner(key_dir / "host-rsa-test-1.key", "host-rsa-test-1", env={})
    parameters = {**load_parameters(DEFAULT_PARAMETERS), **updates}
    return write_artifact(build_artifact(parameters, signer), tmp_path / "artifact.json")


def test_signed_artifact_loads_and_declares_it_is_uncalibrated(key_dir: Path, tmp_path: Path) -> None:
    loaded = load_confidence_artifact(_artifact(key_dir, tmp_path), policy_version=plans.POLICY_VERSION)
    assert loaded.calibration_basis == "uncalibrated-reference"
    assert sum(spec.coefficient for spec in loaded.artifact.feature_specs) + loaded.artifact.intercept == Decimal("0.85")


@pytest.mark.parametrize("tamper", ("parameters", "signature", "policy"))
def test_tampered_artifact_is_refused(key_dir: Path, tmp_path: Path, tamper: str) -> None:
    path = _artifact(key_dir, tmp_path)
    document = json.loads(path.read_text())
    if tamper == "parameters":
        document["parameters"]["coefficients"]["conflict_resolution"] = "0.60"
    elif tamper == "signature":
        document["detached_signature"] = "0" * 511 + "1"
    path.write_text(json.dumps(document))
    version = "another-policy" if tamper == "policy" else plans.POLICY_VERSION
    with pytest.raises(ConfidenceArtifactError):
        load_confidence_artifact(path, policy_version=version)


def test_artifact_signed_by_an_untrusted_key_is_refused(key_dir: Path, tmp_path: Path) -> None:
    signer = FileKeyReceiptSigner(key_dir / "other" / "host-rsa-test-2.key", "host-rsa-test-2", env={})
    path = write_artifact(build_artifact(load_parameters(DEFAULT_PARAMETERS), signer), tmp_path / "a.json")
    with pytest.raises(ConfidenceArtifactError, match="trusted key"):
        load_confidence_artifact(path, policy_version=plans.POLICY_VERSION)


def test_expired_artifact_is_refused(key_dir: Path, tmp_path: Path) -> None:
    path = _artifact(key_dir, tmp_path)
    with pytest.raises(ConfidenceArtifactError, match="expired"):
        load_confidence_artifact(path, policy_version=plans.POLICY_VERSION, now=4102444800.0)


# --- completion-candidate factory -----------------------------------------------------


def _running(key_dir: Path, tmp_path: Path, payload: dict) -> tuple[object, WorkflowRequest]:
    env = _env(key_dir, MARKET_AGENT_HARNESS_CONFIDENCE_ARTIFACT=str(_artifact(key_dir, tmp_path)),
               MARKET_AGENT_HARNESS_EVENT_STORE_PATH=str(tmp_path / "events.sqlite3"))
    bindings = create_bindings(env=env)
    payload = dict(payload)
    payload.pop("tenant_id")
    request = WorkflowRequest(workflow_id="wf-host", trace_id="0af7651916cd43dd8448eb211c80319c", **payload)
    kernel = bindings.kernel
    kernel.create(request)
    for _ in range(4):
        kernel.advance(request.workflow_id)
    assert kernel.snapshot(request.workflow_id).run_state is RunState.RUNNING
    return bindings, request


def _playbook(request: WorkflowRequest, *, evidence: tuple[str, ...] = ("trigger-event", "trade-symbol-context"),
              route: tuple[str, ...] = ("coordinated_graph", "plan", "dispatch", "recover", "risk",
                                        "guardian_allow", "assemble", "playbook_assembled"),
              stop: float = 98000.0) -> WorkflowResult:
    return WorkflowResult(
        workflow_id=request.workflow_id, trace_id=request.trace_id,
        knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None,
        terminal_mode=TerminalMode.PLAYBOOK, final_action=Action.LONG,
        evidence_references=evidence, route_history=route,
        playbook_payload=DecisionDraft(
            knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
            execute_now=True, entry_price=100000.0, stop_price=stop, decision_confidence=0.9,
            selected_setup="long_setup",
        ),
    )


def test_completion_factory_accepts_independently_verified_evidence(key_dir: Path, tmp_path: Path) -> None:
    bindings, request = _running(key_dir, tmp_path, default_payload("passive_event"))
    factory = bindings.completion_candidate_factory
    view = bindings.kernel.snapshot(request.workflow_id)

    candidate = factory(request, _playbook(request), view)

    assert set(candidate) == {"confidence_observation", "confidence_artifact"}
    decision = bindings.kernel.advance(request.workflow_id, candidate=candidate)
    assert decision.run_state is RunState.SUMMARIZING
    assert bindings.kernel.advance(request.workflow_id).run_state is RunState.SUCCEEDED


@pytest.mark.parametrize(("case", "reason"), (
    ("unknown_evidence", "evidence_not_in_context"),
    ("guardian_veto", "guardian_blocked"),
    ("risk_rejected_route", "route_rejected"),
    ("stop_too_far", "risk_rejected"),
    ("stale_evidence", "evidence_stale"),
    ("future_evidence", "evidence_after_request"),
))
def test_completion_factory_withholds_unverifiable_candidates(
    key_dir: Path, tmp_path: Path, case: str, reason: str,
) -> None:
    payload = default_payload("passive_event")
    if case == "stale_evidence":
        payload = default_payload("passive_event", now=datetime.now(timezone.utc) - timedelta(hours=2))
    if case == "future_evidence":
        payload["trigger_event"]["observed_at"] = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
    bindings, request = _running(key_dir, tmp_path, payload)
    result = {
        "unknown_evidence": lambda: _playbook(request, evidence=("trigger-event", "invented-source")),
        "guardian_veto": lambda: _playbook(request, route=(
            "coordinated_graph", "plan", "dispatch", "recover", "risk", "guardian_veto", "assemble")),
        "risk_rejected_route": lambda: _playbook(request, route=(
            "coordinated_graph", "plan", "dispatch", "recover", "risk", "assemble", "risk_rejected")),
        "stop_too_far": lambda: _playbook(request, stop=50000.0),
        "stale_evidence": lambda: _playbook(request),
        "future_evidence": lambda: _playbook(request),
    }[case]()
    factory = bindings.completion_candidate_factory
    view = bindings.kernel.snapshot(request.workflow_id)

    assert factory.derive(request, result, view) is None
    assert factory.last_rejection == reason
    candidate = factory(request, result, view)
    assert candidate == {}
    decision = bindings.kernel.advance(request.workflow_id, candidate=candidate)
    assert decision.run_state is RunState.DEGRADING
    assert decision.no_trade is True


def test_completion_factory_accepts_cited_market_snapshot_records(key_dir: Path, tmp_path: Path) -> None:
    # The AGT-02 snapshot records the specialists see (market_agent.data) are
    # rebuilt from the request, so their IDs are valid evidence.
    bindings, request = _running(key_dir, tmp_path, default_payload("passive_event"))
    factory = bindings.completion_candidate_factory
    view = bindings.kernel.snapshot(request.workflow_id)
    evidence = ("trade-symbol-context", "trade-symbol-context-sources", "trigger-event")

    candidate = factory(request, _playbook(request, evidence=evidence), view)

    assert factory.last_rejection is None
    assert set(candidate) == {"confidence_observation", "confidence_artifact"}


def test_completion_factory_refuses_a_conflicted_market_snapshot(key_dir: Path, tmp_path: Path) -> None:
    payload = default_payload("passive_event")
    # A second price source 1% away from the mark: the snapshot is ``conflict``.
    payload["trade_symbol_context"] = {**payload["trade_symbol_context"], "mid_price": 101000.0}
    bindings, request = _running(key_dir, tmp_path, payload)
    factory = bindings.completion_candidate_factory
    view = bindings.kernel.snapshot(request.workflow_id)

    assert factory.derive(request, _playbook(request), view) is None
    assert factory.last_rejection == "market_snapshot_conflict"
    # Citing only non-market evidence does not get around the conflict.
    assert factory.derive(request, _playbook(request, evidence=("trigger-event",)), view) is None
    assert factory.last_rejection == "market_snapshot_conflict"


def test_completion_factory_refuses_a_snapshot_record_absent_from_the_request(
    key_dir: Path, tmp_path: Path,
) -> None:
    bindings, request = _running(key_dir, tmp_path, default_payload("passive_event"))
    factory = bindings.completion_candidate_factory
    view = bindings.kernel.snapshot(request.workflow_id)
    result = _playbook(request, evidence=("trigger-event", "trade-symbol-context-9"))
    assert factory.derive(request, result, view) is None
    assert factory.last_rejection == "evidence_not_in_context"


def test_receipts_are_signed_by_the_configured_trusted_key(key_dir: Path, tmp_path: Path) -> None:
    bindings, request = _running(key_dir, tmp_path, default_payload("passive_event"))
    kernel = bindings.kernel
    snapshot = kernel._receipt_issuer.issue_snapshot(kernel._load(request.workflow_id)[1])
    assert snapshot.trust_key_id == "host-rsa-test-1"
    assert execution_backend.verify_committed_execution_snapshot(snapshot)
    assert len(snapshot.signature) == 512


# --- the Harness event store and the admin secret come from the configured factories ------

def _dev_env(key_dir: Path, **extra: str) -> dict[str, str]:
    env = _env(key_dir, MARKET_AGENT_ENVIRONMENT="development", **extra)
    del env["MARKET_AGENT_HARNESS_TRUSTED_KEYS"]
    return env


def test_bindings_use_the_configured_harness_event_store_backend(key_dir: Path, tmp_path: Path,
                                                                 monkeypatch) -> None:
    """MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND=postgres is honoured, never a silent SQLite fallback."""
    import market_agent.workflow_session as workflow_session
    from market_agent import postgres_pool

    with pytest.raises(ValueError, match="requires MARKET_AGENT_POSTGRES_DSN"):
        create_bindings(env=_dev_env(key_dir, MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND="postgres"))
    dsn_file = tmp_path / "postgres_dsn"
    dsn_file.write_text("postgresql://harness@db.internal/harness\n", encoding="utf-8")
    dsn_file.chmod(0o600)
    opened: list = []

    class Store(workflow_session.SQLiteHarnessEventStore):
        def __init__(self, factory) -> None:
            opened.append(factory)
            super().__init__(tmp_path / "stand-in.sqlite3")

    monkeypatch.setattr(postgres_pool, "pooled_connection_factory", lambda dsn, env=None: ("pool", dsn))
    monkeypatch.setattr(workflow_session, "PostgresHarnessEventStore", Store)
    bindings = create_bindings(env=_dev_env(
        key_dir, MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND="postgres", MARKET_AGENT_POSTGRES_DSN_FILE=str(dsn_file),
        MARKET_AGENT_HARNESS_EVENT_STORE_PATH=str(tmp_path / "unused.sqlite3")))
    assert opened == [("pool", "postgresql://harness@db.internal/harness")]
    assert bindings.kernel is not None
    assert not (tmp_path / "unused.sqlite3").exists()


def test_bindings_read_the_admin_capability_secret_from_an_owner_only_file(key_dir: Path, tmp_path: Path) -> None:
    secret = tmp_path / "admin_capability_secret"
    secret.write_text("a" * 40, encoding="utf-8")
    secret.chmod(0o600)
    store = str(tmp_path / "events.sqlite3")
    bindings = create_bindings(env=_dev_env(key_dir, MARKET_AGENT_ADMIN_CAPABILITY_SECRET_FILE=str(secret),
                                            MARKET_AGENT_HARNESS_EVENT_STORE_PATH=store))
    assert bindings.admin_capability_verifier is not None
    secret.chmod(0o640)
    with pytest.raises(ValueError, match="readable by group or others"):
        create_bindings(env=_dev_env(key_dir, MARKET_AGENT_ADMIN_CAPABILITY_SECRET_FILE=str(secret),
                                     MARKET_AGENT_HARNESS_EVENT_STORE_PATH=store))
