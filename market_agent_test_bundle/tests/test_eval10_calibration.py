"""EVAL-10: outcome-based confidence calibration, refusal rules, signed artifact and scorecard."""

from __future__ import annotations

import json
from pathlib import Path
import random

import pytest

import market_agent.workflow_execution_backend as execution_backend
from deployment.host import plans
from deployment.host.confidence import ConfidenceArtifactError, load_confidence_artifact
from deployment.host.keygen import write_key_pair
from deployment.host.make_confidence_artifact import (
    DEFAULT_PARAMETERS,
    build_artifact,
    load_parameters,
    main as make_artifact_main,
    parameters_from_calibration_report,
    write_artifact,
)
from deployment.host.signers import FileKeyReceiptSigner
from market_agent.convergence.store import ComparisonStore
from market_agent.evaluation import calibration as cal
from market_agent.evaluation.report import calibration_summary, render_calibration_section, seal_report

START = 1_780_000_000.0


@pytest.fixture(autouse=True)
def _restore_trust_roots(monkeypatch):
    monkeypatch.setattr(execution_backend, "_PINNED_PUBLIC_KEYS", execution_backend._PINNED_PUBLIC_KEYS)
    monkeypatch.setattr(
        execution_backend, "_EXPECTED_TRUST_CONFIG_DIGEST", execution_backend._EXPECTED_TRUST_CONFIG_DIGEST
    )


@pytest.fixture(scope="module")
def key_dir(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("eval10-keys")
    write_key_pair(directory, "eval10-rsa-1")
    return directory


def _trust(key_dir: Path) -> FileKeyReceiptSigner:
    execution_backend.install_trusted_keys_from_environment({
        "MARKET_AGENT_ENVIRONMENT": "staging",
        "MARKET_AGENT_HARNESS_SIGNING_KEY_FILE": str(key_dir / "eval10-rsa-1.key"),
        "MARKET_AGENT_HARNESS_SIGNING_KEY_ID": "eval10-rsa-1",
        "MARKET_AGENT_HARNESS_TRUSTED_KEYS": str(key_dir / "trusted_keys.json"),
    })
    return FileKeyReceiptSigner(key_dir / "eval10-rsa-1.key", "eval10-rsa-1", env={})


def OVER(confidence: float) -> float:
    """Overconfident raw confidence: the real win rate moves only 0.3 per unit of confidence."""
    return 0.5 + 0.3 * (confidence - 0.5)


def synthetic(n: int, truth, *, seed: int = 7, start: float = START) -> list[cal.OutcomeSample]:
    """``truth(c)`` is the real P(win) for raw confidence ``c``."""

    rng = random.Random(seed)
    samples = []
    for index in range(n):
        confidence = rng.uniform(0.02, 0.98)
        win = rng.random() < truth(confidence)
        samples.append(cal.OutcomeSample(raw_confidence=confidence, outcome=int(win), decided_at=start + index * 600,
                                         source="synthetic", r_multiple=1.5 if win else -1.0))
    return samples


# --------------------------------------------------------------------- metrics


def test_well_calibrated_synthetic_set_has_low_ece() -> None:
    report = cal.calibrate(synthetic(2000, lambda c: c))
    holdout = report["metrics"]["holdout"]
    assert report["sample_count"] == 2000 and report["holdout_count"] == 600
    assert holdout["ece"] < 0.06 and holdout["reference_ece"] < 0.06
    # Already calibrated: the fitted map can only match the reference, within noise.
    assert abs(holdout["brier"] - holdout["reference_brier"]) < 0.005
    assert len(report["reliability"]) == 10 and sum(row["count"] for row in report["reliability"]) == 600
    assert report["data_window"]["start"] < report["data_window"]["end"]


def test_miscalibrated_set_is_emitted_with_metrics() -> None:
    report = cal.calibrate(synthetic(2000, OVER))
    assert report["emitted"] and report["refusal_reasons"] == []
    assert report["metrics"]["holdout"]["ece"] < 0.06


def test_overconfident_raw_confidence_is_corrected() -> None:
    report = cal.calibrate(synthetic(2000, OVER))
    holdout = report["metrics"]["holdout"]
    assert report["emitted"]
    assert holdout["reference_ece"] > 0.1
    assert holdout["ece"] < holdout["reference_ece"] / 2
    assert holdout["brier"] < holdout["reference_brier"]
    model = cal.CalibratedConfidence(report["model"])
    assert model.probability(0.95) < 0.75 and model.probability(0.05) > 0.25


def test_isotonic_method_is_monotone() -> None:
    report = cal.calibrate(synthetic(1500, OVER), cal.CalibrationConfig(method="isotonic"))
    model = cal.CalibratedConfidence(report["model"])
    values = [model.probability(x / 20) for x in range(21)]
    assert values == sorted(values)
    assert report["metrics"]["holdout"]["ece"] < report["metrics"]["holdout"]["reference_ece"]


def test_brier_and_ece_reference_values() -> None:
    assert cal.brier_score([1.0, 0.0], [1, 0]) == 0.0
    assert cal.brier_score([0.5, 0.5], [1, 0]) == 0.25
    assert cal.expected_calibration_error([0.9] * 10, [1] * 9 + [0]) == pytest.approx(0.0)
    assert cal.expected_calibration_error([0.9] * 10, [0] * 10) == pytest.approx(0.9)


# --------------------------------------------------------------------- refusals


def test_too_few_samples_refuses_and_no_artifact_can_be_built(key_dir: Path, tmp_path: Path) -> None:
    report = cal.calibrate(synthetic(150, OVER))
    assert not report["emitted"]
    assert report["refusal_reasons"] == ["insufficient_samples:150<200"]
    assert report["metrics"]["holdout"]["brier"] is not None  # still reported
    with pytest.raises(cal.CalibrationRefused, match="insufficient_samples"):
        cal.emit_artifact(report, _trust(key_dir), tmp_path / "artifact.json")
    assert not (tmp_path / "artifact.json").exists()


def test_minimum_sample_count_is_configurable() -> None:
    report = cal.calibrate(synthetic(150, OVER), cal.CalibrationConfig(min_samples=100))
    assert report["emitted"]
    assert not cal.calibrate(synthetic(2000, OVER), cal.CalibrationConfig(min_samples=5000))["emitted"]


def test_holdout_worse_than_uncalibrated_reference_refuses() -> None:
    # The older (training) period has inverted outcomes; the holdout is calibrated as is.
    inverted = [cal.OutcomeSample(raw_confidence=s.raw_confidence, outcome=1 - s.outcome, decided_at=s.decided_at,
                                  source=s.source) for s in synthetic(1400, lambda c: c, seed=3)]
    recent = synthetic(600, lambda c: c, seed=4, start=START + 1400 * 600)
    report = cal.calibrate(inverted + recent)
    assert not report["emitted"]
    assert report["refusal_reasons"] == ["holdout_brier_worse_than_uncalibrated_reference"]
    assert report["metrics"]["holdout"]["brier"] > report["metrics"]["holdout"]["reference_brier"]


def test_hand_edited_outcome_parameters_are_refused(tmp_path: Path) -> None:
    report = cal.calibrate(synthetic(400, OVER))
    parameters = parameters_from_calibration_report(report)
    for mutate in ("sample_count", "brier"):
        broken = json.loads(json.dumps(parameters))
        if mutate == "sample_count":
            broken["calibration"]["sample_count"] = 50
        else:
            broken["calibration"]["metrics"]["holdout"]["brier"] = 0.9
        path = tmp_path / f"{mutate}.json"
        path.write_text(json.dumps(broken))
        with pytest.raises(ValueError):
            load_parameters(path)


# --------------------------------------------------------------------- artifact


def test_outcome_artifact_is_signed_and_verifies(key_dir: Path, tmp_path: Path) -> None:
    report = cal.calibrate(synthetic(1000, OVER))
    document = cal.emit_artifact(report, _trust(key_dir), tmp_path / "artifact.json")
    assert document["calibration_basis"] == "outcomes"
    loaded = load_confidence_artifact(tmp_path / "artifact.json", policy_version=plans.POLICY_VERSION)
    assert loaded.calibration_basis == "outcomes"
    block = loaded.parameters["calibration"]
    assert block["sample_count"] == 1000 and block["data_window"] == report["data_window"]
    assert block["metrics"]["holdout"]["brier"] == report["metrics"]["holdout"]["brier"]
    assert loaded.artifact.artifact_id.startswith("outcome-confidence-")
    # The kernel coefficients are those of the reference file.
    reference = load_parameters(DEFAULT_PARAMETERS)
    assert loaded.parameters["coefficients"] == reference["coefficients"]
    calibrated = cal.CalibratedConfidence.from_parameters(loaded.parameters)
    assert calibrated.probability(0.9) == pytest.approx(cal.CalibratedConfidence(report["model"]).probability(0.9))


def test_tampered_outcome_artifact_is_refused(key_dir: Path, tmp_path: Path) -> None:
    report = cal.calibrate(synthetic(1000, OVER))
    path = tmp_path / "artifact.json"
    cal.emit_artifact(report, _trust(key_dir), path)
    document = json.loads(path.read_text())
    document["parameters"]["calibration"]["model"]["intercept"] = 3.0
    path.write_text(json.dumps(document))
    with pytest.raises(ConfidenceArtifactError, match="dataset hash"):
        load_confidence_artifact(path, policy_version=plans.POLICY_VERSION)


def test_signed_artifact_with_unsound_calibration_is_refused_at_load(key_dir: Path, tmp_path: Path) -> None:
    signer = _trust(key_dir)
    report = cal.calibrate(synthetic(400, OVER))
    parameters = parameters_from_calibration_report(report)
    parameters["calibration"]["min_samples"] = 1000  # signed, but below its own minimum
    path = write_artifact(build_artifact(parameters, signer), tmp_path / "artifact.json")
    with pytest.raises(ConfidenceArtifactError, match="calibration is not acceptable"):
        load_confidence_artifact(path, policy_version=plans.POLICY_VERSION)


def test_make_confidence_artifact_cli_accepts_a_calibration_report(key_dir: Path, tmp_path: Path) -> None:
    _trust(key_dir)
    report_path, _ = cal.write_report(cal.calibrate(synthetic(500, OVER)), tmp_path / "report.json")
    out = tmp_path / "artifact.json"
    assert make_artifact_main(["--calibration-report", str(report_path), "--out", str(out),
                               "--key-file", str(key_dir / "eval10-rsa-1.key"), "--key-id", "eval10-rsa-1"]) == 0
    assert load_confidence_artifact(out, policy_version=plans.POLICY_VERSION).calibration_basis == "outcomes"


def test_reference_artifact_still_loads(key_dir: Path, tmp_path: Path) -> None:
    path = write_artifact(build_artifact(load_parameters(DEFAULT_PARAMETERS), _trust(key_dir)), tmp_path / "ref.json")
    assert load_confidence_artifact(path, policy_version=plans.POLICY_VERSION).calibration_basis == "uncalibrated-reference"


# --------------------------------------------------------------------- data sources


def _decision(action: str, confidence: float | None, entry: float = 100.0, stop: float = 98.0) -> dict:
    trade = action in {"long", "short"}
    return {"action": action, "entry_price": entry if trade else None, "stop_price": stop if trade else None,
            "confidence": confidence, "execute_now": trade, "symbol": "BTC", "no_trade_reason": "" if trade else "x"}


def test_shadow_store_outcomes_use_r_at_the_horizon(tmp_path: Path) -> None:
    store = ComparisonStore(tmp_path / "shadow.sqlite3")
    marks = {"w-win": (101.0, 103.0, 104.0), "w-loss": (99.0, 97.5, 103.0), "w-pending": (None, None, None)}
    for index, (workflow, (m1, m4, m24)) in enumerate(marks.items()):
        store.record(workflow_id=workflow, trace_id=f"t{index}", reason="r", symbol="BTC", decision_source="shadow",
                     governed_status="completed", legacy=_decision("no_trade", None),
                     governed=_decision("long", 0.7), comparison={"action_agreement": False},
                     legacy_latency_ms=None, governed_latency_ms=None, legacy_cost_usd=None, governed_cost_usd=None,
                     mark_at_decision=100.0, created_at=START + index)
        for horizon, mark in zip(("1h", "4h", "24h"), (m1, m4, m24)):
            if mark is not None:
                store.set_mark(workflow, horizon, mark, START + 99999)
    store.close()
    samples = cal.load_shadow_samples(tmp_path / "shadow.sqlite3", horizon="24h")
    assert [(s.outcome, s.r_multiple) for s in samples] == [(1, 2.0), (0, -1.0)]  # stop crossed at +4h stays -1R
    assert all(s.source == "shadow:governed" for s in samples)
    with pytest.raises(FileNotFoundError):
        cal.load_shadow_samples(tmp_path / "missing.sqlite3")


def test_backtest_and_realised_outcomes_load(tmp_path: Path) -> None:
    report = {"candidate": "model", "sources": {"model": {"trades": [
        {"confidence": 0.8, "r_multiple": 1.2, "decision_time": "2026-10-01T00:00:00Z"},
        {"confidence": 0.6, "r_multiple": -0.4, "decision_time": "2026-10-02T00:00:00Z"},
        {"confidence": None, "r_multiple": 1.0, "decision_time": "2026-10-03T00:00:00Z"},
    ]}}}
    (tmp_path / "report.json").write_text(json.dumps(report))
    samples = cal.load_backtest_samples(tmp_path / "report.json")
    assert [(s.raw_confidence, s.outcome, s.source) for s in samples] == [(0.8, 1, "backtest:model"),
                                                                          (0.6, 0, "backtest:model")]
    (tmp_path / "realised.jsonl").write_text(json.dumps({
        "confidence": 0.7, "r_multiple": 0.5, "decided_at": "2026-10-04T00:00:00Z", "trigger_trust": "high",
        "evidence_count": 4, "snapshot_cross_check": "ok", "degradation_rung": 1}) + "\n")
    [realised] = cal.load_outcome_jsonl(tmp_path / "realised.jsonl")
    assert realised.features() == (0.7, 1.0, 0.4, 1.0, pytest.approx(1 / 3))


def test_cli_fit_writes_report_and_refuses_small_sets(key_dir: Path, tmp_path: Path) -> None:
    _trust(key_dir)
    lines = [json.dumps({"confidence": s.raw_confidence, "r_multiple": s.r_multiple, "decided_at": s.decided_at})
             for s in synthetic(300, OVER)]
    (tmp_path / "outcomes.jsonl").write_text("\n".join(lines) + "\n")
    args = ["fit", "--outcomes", str(tmp_path / "outcomes.jsonl"), "--report-out", str(tmp_path / "r" / "report.json"),
            "--artifact-out", str(tmp_path / "artifact.json"), "--key-file", str(key_dir / "eval10-rsa-1.key"),
            "--key-id", "eval10-rsa-1"]
    assert cal.main(args) == 0
    assert (tmp_path / "r" / "report.md").read_text().startswith("# Confidence calibration report")
    assert load_confidence_artifact(tmp_path / "artifact.json", policy_version=plans.POLICY_VERSION)
    assert cal.main([*args[:-6], "--min-samples", "1000"]) == 1


# --------------------------------------------------------------------- scorecard


def test_scorecard_shows_brier_and_ece(monkeypatch, tmp_path: Path) -> None:
    report = cal.calibrate(synthetic(1000, OVER))
    path, _ = cal.write_report(report, tmp_path / "calibration.json")
    monkeypatch.setenv("MARKET_AGENT_EVAL_CALIBRATION_REPORT", str(path))
    sealed = seal_report({"run_hash": "x" * 64})
    section = sealed["calibration"]
    assert section["brier"] == report["metrics"]["holdout"]["brier"]
    assert section["ece"] == report["metrics"]["holdout"]["ece"] and section["sample_count"] == 1000
    text = "\n".join(render_calibration_section(section))
    assert "Holdout Brier" in text and "ECE" in text and "| Bin | Count |" in text
    monkeypatch.delenv("MARKET_AGENT_EVAL_CALIBRATION_REPORT")
    assert "calibration" not in seal_report({"run_hash": "y" * 64})
    assert "none: no outcome calibration report" in "\n".join(render_calibration_section(None))
    assert calibration_summary(report)["emitted"] is True
