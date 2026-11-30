"""Phase 5 integration (EVAL-10): the confidence gate uses the calibrated probability of an outcomes artifact."""

from __future__ import annotations

import copy
from decimal import Decimal
from pathlib import Path

import pytest

import market_agent.workflow_execution_backend as execution_backend
from deployment.host.confidence import (
    ARTIFACT_ENV,
    ConfidenceGateBinder,
    load_confidence_artifact,
    outcome_thresholds,
)
from deployment.host.keygen import write_key_pair
from deployment.host.make_confidence_artifact import (
    DEFAULT_PARAMETERS,
    build_artifact,
    load_parameters,
    parameters_from_calibration_report,
    write_artifact,
)
from deployment.host.signers import FileKeyReceiptSigner
from deployment.host.staging_run import STAGING_DIR, run_staging
from market_agent.evaluation import calibration as cal
from market_agent_test_bundle.tests.test_eval10_calibration import OVER, synthetic

KEY_ID = "p5int-rsa-1"
SCRIPT = STAGING_DIR / "passive_event_playbook.json"


@pytest.fixture(autouse=True)
def _restore_trust_roots(monkeypatch):
    monkeypatch.setattr(execution_backend, "_PINNED_PUBLIC_KEYS", execution_backend._PINNED_PUBLIC_KEYS)
    monkeypatch.setattr(
        execution_backend, "_EXPECTED_TRUST_CONFIG_DIGEST", execution_backend._EXPECTED_TRUST_CONFIG_DIGEST
    )


@pytest.fixture(scope="module")
def report() -> dict:
    fitted = cal.calibrate(synthetic(400, OVER))
    assert fitted["emitted"]
    return fitted


def _environment(tmp_path: Path) -> dict[str, str]:
    key_path, trusted_path = write_key_pair(tmp_path / "keys", KEY_ID)
    return {
        "MARKET_AGENT_ENVIRONMENT": "staging",
        "MARKET_AGENT_HARNESS_SIGNING_KEY_FILE": str(key_path),
        "MARKET_AGENT_HARNESS_SIGNING_KEY_ID": KEY_ID,
        "MARKET_AGENT_HARNESS_TRUSTED_KEYS": str(trusted_path),
    }


def _signer(env: dict[str, str]) -> FileKeyReceiptSigner:
    execution_backend.install_trusted_keys_from_environment(env)
    return FileKeyReceiptSigner(env["MARKET_AGENT_HARNESS_SIGNING_KEY_FILE"], KEY_ID, env={})


def _outcomes_artifact(report: dict, env: dict[str, str], path: Path, *, intercept: float,
                       thresholds: dict | None = None) -> Path:
    """An outcomes artifact whose calibrator returns sigmoid(intercept) whatever the raw confidence."""
    edited = copy.deepcopy(report)
    edited["model"] = {"method": "logistic", "intercept": intercept,
                       "coefficients": {name: 0.0 for name in cal.FEATURES}}
    if thresholds is not None:
        edited["thresholds"] = thresholds
    parameters = parameters_from_calibration_report(edited)
    return write_artifact(build_artifact(parameters, _signer(env)), path)


def _run(tmp_path: Path, env: dict[str, str]) -> dict:
    # A fresh work directory (and Harness event store) per run.
    return run_staging(mode="passive_event", script=SCRIPT, workdir=tmp_path / "run", environ=env)


def test_reference_artifact_keeps_the_kernel_score_and_succeeds(tmp_path):
    env = _environment(tmp_path)
    reference = write_artifact(build_artifact(load_parameters(DEFAULT_PARAMETERS), _signer(env)),
                               tmp_path / "reference.json")
    summary = _run(tmp_path, {**env, ARTIFACT_ENV: str(reference)})
    assert summary["state"] == "succeeded" and "confidence_sufficient" in summary["transition_reasons"]
    assert summary["terminal_receipt_verified"] is True


def test_outcomes_artifact_with_a_high_calibrated_probability_succeeds(tmp_path, report):
    env = _environment(tmp_path)
    artifact = _outcomes_artifact(report, env, tmp_path / "high.json", intercept=3.0)
    summary = _run(tmp_path, {**env, ARTIFACT_ENV: str(artifact)})
    assert summary["state"] == "succeeded" and "confidence_sufficient" in summary["transition_reasons"]


def test_outcomes_artifact_with_a_low_calibrated_probability_degrades_despite_high_raw_confidence(tmp_path, report):
    # The scripted decision reports raw confidence 0.9 and the reference
    # artifact lets it through; calibrated P(outcome positive) ~0.05 does not.
    env = _environment(tmp_path)
    artifact = _outcomes_artifact(report, env, tmp_path / "low.json", intercept=-3.0)
    summary = _run(tmp_path, {**env, ARTIFACT_ENV: str(artifact)})
    assert summary["state"] == "degraded"
    assert "confidence_fail_closed" in summary["transition_reasons"]
    assert summary["final_action"] in (None, "no_trade")


def test_signed_thresholds_decide_the_outcome(tmp_path, report):
    # sigmoid(0.4) ~ 0.599: below the default success threshold 0.60, above a signed 0.55.
    env = _environment(tmp_path)
    strict = _outcomes_artifact(report, env, tmp_path / "strict.json", intercept=0.4)
    assert _run(tmp_path / "a", {**env, ARTIFACT_ENV: str(strict)})["state"] == "degraded"
    lenient = _outcomes_artifact(report, env, tmp_path / "lenient.json", intercept=0.4,
                                 thresholds={"success": "0.55", "recovery": "0.50"})
    assert _run(tmp_path / "b", {**env, ARTIFACT_ENV: str(lenient)})["state"] == "succeeded"


def test_binder_scores_the_bound_features_and_fails_closed_without_them(tmp_path, report):
    env = _environment(tmp_path)
    artifact = _outcomes_artifact(report, env, tmp_path / "a.json", intercept=1.0)
    loaded = load_confidence_artifact(artifact, policy_version="reference-host-policy-v1")
    assert outcome_thresholds(loaded.parameters) == (Decimal("0.6000"), Decimal("0.5000"))
    binder = ConfidenceGateBinder(loaded, policy_version="reference-host-policy-v1")
    assert binder.calibration_basis == "outcomes"
    assert binder.calibrated_probability("run-1") is None
    binder.bind("run-1", "a" * 64, "b" * 64, raw_confidence=0.9,
                features={"trigger_trust": "high", "evidence_count": 2, "snapshot_cross_check": "ok",
                          "degradation_rung": 0})
    assert binder.calibrated_probability("run-1") == pytest.approx(cal._sigmoid(1.0))
    assert binder._outcome_score("run-2", None) is None


def test_thresholds_must_be_ordered(report):
    parameters = parameters_from_calibration_report(report)
    parameters["calibration"]["thresholds"] = {"success": "0.40", "recovery": "0.50"}
    with pytest.raises(ValueError):
        outcome_thresholds(parameters)


def test_decision_features_match_the_calibration_inputs():
    features = cal.decision_features(
        trigger_event={"trust": "high"}, evidence_references=("e1", "e2", "e1"),
        trade_symbol_context={"market_snapshot_status": "conflict"},
        route_history=("plan", "degradation:minimal", "guardian_allow"))
    assert features == {"trigger_trust": "high", "evidence_count": 2, "snapshot_cross_check": "conflict",
                        "degradation_rung": 2}
    sample = cal.sample_from_mapping({**features, "confidence": 0.7}, source="t", decided_at=0.0, r_multiple=1.0)
    assert sample is not None
    assert (sample.trigger_trust, sample.evidence_count, sample.snapshot_cross_check,
            sample.degradation_rung) == (1.0, 0.2, 0.0, pytest.approx(2 / 3))


def test_shadow_rows_feed_their_features_into_calibration_samples(tmp_path):
    from market_agent.convergence.store import ComparisonStore

    store = ComparisonStore(tmp_path / "shadow.sqlite3")
    governed = {"action": "long", "entry_price": 100.0, "stop_price": 98.0, "confidence": 0.8, "symbol": "BTC"}
    store.record(workflow_id="w1", trace_id="t1", reason="r", symbol="BTC", decision_source="shadow",
                 governed_status="completed", legacy={"action": "no_trade"}, governed=governed,
                 comparison={}, legacy_latency_ms=None, governed_latency_ms=None, legacy_cost_usd=None,
                 governed_cost_usd=None, mark_at_decision=100.0, created_at=1_000.0,
                 calibration_features={"trigger_trust": "low", "evidence_count": 5,
                                       "snapshot_cross_check": "ok", "degradation_rung": 1})
    store.set_mark("w1", "24h", 104.0, 1_000.0 + 86_400)
    (sample,) = cal.samples_from_shadow_rows(store.rows())
    assert (sample.trigger_trust, sample.evidence_count, sample.snapshot_cross_check) == (0.0, 0.5, 1.0)
    assert sample.degradation_rung == pytest.approx(1 / 3) and sample.outcome == 1
    store.close()


def test_comparison_store_migration_is_additive(tmp_path):
    import sqlite3

    from market_agent.convergence import store as store_module

    path = tmp_path / "old.sqlite3"
    old_columns = [column for column in store_module._COLUMNS if not column.startswith("calibration_features_json")]
    connection = sqlite3.connect(path)
    connection.execute(f"CREATE TABLE shadow_decisions ({', '.join(old_columns)})")
    connection.execute(
        "INSERT INTO shadow_decisions (workflow_id, trace_id, created_at, reason, symbol, decision_source, "
        "governed_status, legacy_json, governed_json, legacy_action, governed_action, action_agreement, "
        "direction_agreement) VALUES ('old', 't', 1.0, 'r', 'BTC', 'shadow', 'completed', '{}', '{}', "
        "'no_trade', 'no_trade', 1, 1)")
    connection.commit()
    connection.close()
    migrated = store_module.ComparisonStore(path)
    (row,) = migrated.rows()
    assert row["workflow_id"] == "old" and row["calibration_features"] == {}
    migrated.close()
