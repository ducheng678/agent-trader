"""Review 5 (M8): the host applies its own calibration floors and falls back to the reference artifact."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from deployment.host import plans
from deployment.host.confidence import (
    ConfidenceCalibrationRefused,
    HOST_MIN_SAMPLES,
    load_confidence_artifact,
    load_confidence_artifact_or_reference,
    validate_outcome_calibration,
)

SOUND = {"calibration": {
    "schema_version": "confidence-calibration-v1", "method": "isotonic",
    "model": {"method": "isotonic", "thresholds": [0.5], "values": [0.9]},
    "sample_count": 400, "min_samples": 200, "data_window": {"start": "a", "end": "b"},
    "metrics": {"holdout": {"brier": 0.10, "reference_brier": 0.20, "ece": 0.02}},
    "thresholds": {"success": "0.6000", "recovery": "0.5000"}}}


def _with(**changes) -> dict:
    parameters = copy.deepcopy(SOUND)
    for key, value in changes.items():
        if key in {"success", "recovery"}:
            parameters["calibration"]["thresholds"][key] = value
        elif key in {"brier", "reference_brier"}:
            parameters["calibration"]["metrics"]["holdout"][key] = value
        else:
            parameters["calibration"][key] = value
    return parameters


def test_sound_calibration_passes() -> None:
    validate_outcome_calibration(SOUND, env={})


def test_self_declared_tiny_minimum_is_refused() -> None:
    # The review's case: 3 samples, declared minimum 1, success threshold 0.
    tiny = _with(sample_count=3, min_samples=1, success="0.0000", recovery="0.0000", brier=0.1, reference_brier=0.1)
    with pytest.raises(ValueError):
        validate_outcome_calibration(tiny, env={})
    with pytest.raises(ValueError, match="host floor"):
        validate_outcome_calibration(_with(sample_count=150, min_samples=100), env={})
    with pytest.raises(ValueError, match="host floor"):
        validate_outcome_calibration(_with(sample_count=400, min_samples=50), env={})
    assert HOST_MIN_SAMPLES == 200


@pytest.mark.parametrize("changes, message", [
    ({"success": "0.4000", "recovery": "0.3000"}, "success threshold"),
    ({"success": "0.6000", "recovery": "0.7000"}, "recovery"),
    ({"brier": 0.20, "reference_brier": 0.20}, "does not beat"),
    ({"brier": 0.25, "reference_brier": 0.20}, "does not beat"),
])
def test_threshold_and_brier_floors(changes, message) -> None:
    with pytest.raises(ValueError, match=message):
        validate_outcome_calibration(_with(**changes), env={})


def test_sample_floor_override_only_outside_strict() -> None:
    small = _with(sample_count=60, min_samples=50)
    validate_outcome_calibration(small, env={"MARKET_AGENT_CONFIDENCE_MIN_SAMPLES": "50",
                                             "MARKET_AGENT_ENVIRONMENT": "development"})
    with pytest.raises(ValueError, match="strict"):
        validate_outcome_calibration(small, env={"MARKET_AGENT_CONFIDENCE_MIN_SAMPLES": "50",
                                                 "MARKET_AGENT_ENVIRONMENT": "production"})
    with pytest.raises(ValueError, match="at least"):
        validate_outcome_calibration(_with(sample_count=3, min_samples=1),
                                     env={"MARKET_AGENT_CONFIDENCE_MIN_SAMPLES": "1",
                                          "MARKET_AGENT_ENVIRONMENT": "development"})


@pytest.fixture(autouse=True)
def _restore_trust_roots(monkeypatch):
    from market_agent import workflow_execution_backend as execution_backend

    for name in ("_TRUST_LATCH", "_RECEIPT_ONLY_KEYS", "_PINNED_PUBLIC_KEYS", "_EXPECTED_TRUST_CONFIG_DIGEST"):
        monkeypatch.setattr(execution_backend, name, getattr(execution_backend, name))


@pytest.fixture()
def signer(tmp_path: Path):
    from deployment.host.keygen import write_key_pair
    from deployment.host.signers import FileKeyReceiptSigner
    from market_agent import workflow_execution_backend as execution_backend

    directory = tmp_path / "keys"
    write_key_pair(directory, "review5-rsa-1")
    execution_backend.install_trusted_keys_from_environment({
        "MARKET_AGENT_ENVIRONMENT": "staging",
        "MARKET_AGENT_HARNESS_SIGNING_KEY_FILE": str(directory / "review5-rsa-1.key"),
        "MARKET_AGENT_HARNESS_SIGNING_KEY_ID": "review5-rsa-1",
        "MARKET_AGENT_HARNESS_TRUSTED_KEYS": str(directory / "trusted_keys.json"),
    })
    return FileKeyReceiptSigner(directory / "review5-rsa-1.key", "review5-rsa-1", env={})


def test_signed_artifact_below_the_floor_falls_back_to_the_reference(signer, tmp_path: Path, monkeypatch) -> None:
    import deployment.host.make_confidence_artifact as maker
    from deployment.host.confidence import OUTCOMES_BASIS, dataset_hash

    base = maker.load_parameters(maker.DEFAULT_PARAMETERS)
    weak = {**base, "calibration_basis": OUTCOMES_BASIS, "artifact_id": "weak-outcomes",
            "calibration": _with(sample_count=3, min_samples=1, success="0.0000", recovery="0.0000",
                                 brier=0.1, reference_brier=0.1)["calibration"]}
    # Signed anyway (as a compromised or careless builder could): the host must still refuse it.
    original = maker.validate_outcome_calibration
    monkeypatch.setattr(maker, "validate_outcome_calibration", lambda *_args, **_kwargs: None)
    document = maker.build_artifact(weak, signer)
    monkeypatch.setattr(maker, "validate_outcome_calibration", original)
    path = tmp_path / "weak.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ConfidenceCalibrationRefused):
        load_confidence_artifact(path, policy_version=plans.POLICY_VERSION, env={})
    loaded = load_confidence_artifact_or_reference(path, policy_version=plans.POLICY_VERSION, signer=signer, env={})
    assert loaded.calibration_basis == "uncalibrated-reference"
    assert loaded.artifact.dataset_hash == dataset_hash("uncalibrated-reference", loaded.parameters)
    assert loaded.parameters["artifact_id"] == base["artifact_id"]

    # Tampering (not a floor) still stops startup: no silent fallback.
    tampered = json.loads(path.read_text())
    tampered["parameters"]["artifact_id"] = "other"
    path.write_text(json.dumps(tampered))
    with pytest.raises(Exception) as raised:
        load_confidence_artifact_or_reference(path, policy_version=plans.POLICY_VERSION, signer=signer, env={})
    assert not isinstance(raised.value, ConfidenceCalibrationRefused)
