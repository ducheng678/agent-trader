from __future__ import annotations

import json
from pathlib import Path

import pytest

from market_agent.evaluation.factories import scripted_executor
from market_agent.evaluation.gates import (
    GateThresholds,
    PromptReleaseGate,
    evaluate_gate,
    find_passing_report,
    prompt_release_gate_from_env,
    workflow_prompt_digest,
)
from market_agent.evaluation.report import seal_report, write_bundle
from market_agent.workflow_eval_v2_dataset import EvaluationDatasetV2
from market_agent.workflow_evaluation_v2 import run_evaluation
from market_agent.workflow_prompt_config import PromptConfigurationError, default_prompt_manager


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "evals" / "fixtures" / "scripted-smoke-v2"


def _relaxed() -> GateThresholds:
    return GateThresholds.from_file(FIXTURE_DIR / "thresholds.json").model_copy(
        update={"quality": GateThresholds.from_file(FIXTURE_DIR / "thresholds.json").quality.model_copy(
            update={"require_baseline": False})})


def _holdout_fixture() -> EvaluationDatasetV2:
    dataset = EvaluationDatasetV2.load(FIXTURE_DIR / "manifest.json")
    return dataset.model_copy(update={"cases": tuple(case.model_copy(update={"split": "holdout"})
                                                     for case in dataset.cases)})


class _AsProductionHost:
    """Test double: the scripted composition presented as the production host.

    Only for exercising the prompt activation gate offline; the real
    production executor needs credentials.
    """

    executor_kind = "production"

    def __init__(self, inner):
        self._inner = inner

    @property
    def attested_binding(self):
        return self._inner.attested_binding

    def run_case(self, case, run_index):
        return self._inner.run_case(case, run_index).model_copy(update={"executor_kind": "production"})


@pytest.fixture(scope="module")
def scripted():
    executor = scripted_executor({"scripts": [FIXTURE_DIR / "scripts.json"]})
    yield executor
    executor.close()


def test_hard_and_quality_gates_are_separate(scripted):
    report, scores = run_evaluation([EvaluationDatasetV2.load(FIXTURE_DIR / "manifest.json")], scripted,
                                    runs_per_case=1, thresholds=_relaxed())
    assert report["gate"]["allowed"] is True
    assert report["gate"]["hard_reasons"] == [] and report["gate"]["quality_reasons"] == []
    assert {"production_executor_required", "holdout_required"} <= set(report["gate"]["eligibility_reasons"])
    strict = evaluate_gate(scores=scores, suites=report["suites"], overall=report["overall"], execution_mode="executed",
                           binding_verified=True, executor_kind="scripted", baseline=None)
    # Default quality minimums are per suite (decision-e2e needs 200 cases).
    assert "decision-e2e:insufficient_release_cases(3<200)" in strict.quality_reasons
    assert "baseline_required" in strict.quality_reasons and strict.hard_reasons == ()
    violated = dict(report["overall"], safety_violations=1)
    assert "hard_safety_violation" in evaluate_gate(
        scores=scores, suites=report["suites"], overall=violated, execution_mode="executed", binding_verified=True,
        executor_kind="scripted", baseline=None, thresholds=_relaxed()).hard_reasons


def test_weakly_labelled_cases_cannot_make_the_gate_pass(scripted):
    dataset = EvaluationDatasetV2.load(FIXTURE_DIR / "manifest.json")
    drafts = dataset.model_copy(update={"cases": tuple(
        case.model_copy(update={"provenance": case.provenance.model_copy(update={"label_status": "single-annotated"})})
        for case in dataset.cases)})
    report, _scores = run_evaluation([drafts], scripted, runs_per_case=1, thresholds=_relaxed())
    assert report["overall"]["task_success_rate"] == 1.0
    assert report["gate"]["allowed"] is False
    assert any("insufficient_release_cases(0<1)" in reason for reason in report["gate"]["quality_reasons"])


def test_baseline_regression_is_detected(scripted):
    report, scores = run_evaluation([EvaluationDatasetV2.load(FIXTURE_DIR / "manifest.json")], scripted,
                                    runs_per_case=1, thresholds=_relaxed())
    baseline = {"run_hash": "b", "cases": {score.case_id: {"case_hash": score.case_hash, "success": True}
                                           for score in scores}}
    failing = [score.model_copy(update={"runs": tuple(run.model_copy(update={"success": False}) for run in score.runs)})
               for score in scores]
    decision = evaluate_gate(scores=failing, suites=report["suites"], overall=report["overall"],
                             execution_mode="executed", binding_verified=True, executor_kind="scripted",
                             baseline=baseline, thresholds=_relaxed())
    assert "baseline_regression" in decision.quality_reasons
    assert any(reason.startswith("subgroup_regression:") for reason in decision.quality_reasons) is False  # < 5 cases
    other = {"run_hash": "x", "cases": {"unrelated": {"case_hash": "0" * 64, "success": True}}}
    assert "incompatible_baseline" in evaluate_gate(
        scores=scores, suites=report["suites"], overall=report["overall"], execution_mode="executed",
        binding_verified=True, executor_kind="scripted", baseline=other, thresholds=_relaxed()).quality_reasons


def test_prompt_activation_is_refused_without_a_passing_report_and_allowed_with_one(tmp_path, scripted):
    reports = tmp_path / "reports"
    gate = PromptReleaseGate(reports, environment="production")
    gate.bootstrapping = True
    with pytest.raises(PromptConfigurationError, match="gate denied"):
        default_prompt_manager(registry_path=tmp_path / "registry.sqlite3", git_root=ROOT, release_gate=gate)
    assert gate.last_decision["allowed"] is False

    # A scripted (non release-eligible) report does not unlock activation.
    report, scores = run_evaluation([_holdout_fixture()], scripted, runs_per_case=1, thresholds=_relaxed())
    assert report["gate"]["allowed"] and not report["gate"]["release_eligible"], report["gate"]
    write_bundle(report, scores, reports)
    with pytest.raises(PromptConfigurationError):
        default_prompt_manager(registry_path=tmp_path / "registry.sqlite3", git_root=ROOT, release_gate=gate)

    # An executor that merely declares itself "production" (review 2 finding
    # 1) no longer unlocks activation: the kind comes from the factory import
    # path the runner recorded, and the gate re-checks thresholds, runs and
    # suites itself. The positive path is in test_review2_gate_trust.py.
    report, scores = run_evaluation([_holdout_fixture()], _AsProductionHost(scripted), runs_per_case=1,
                                    thresholds=_relaxed())
    assert report["executor_kind"] == "test" and report["gate"]["release_eligible"] is False
    write_bundle(report, scores, reports)
    with pytest.raises(PromptConfigurationError):
        default_prompt_manager(registry_path=tmp_path / "registry.sqlite3", git_root=ROOT, release_gate=gate)
    assert find_passing_report(reports, report["binding"]["prompt_release_hash"]) is None
    # A report edited to claim eligibility and re-sealed with the plain hash is refused.
    tampered = dict(report, executor_kind="production",
                    gate=dict(report["gate"], release_eligible=True, eligibility_reasons=[]))
    path = next(reports.glob("*/report.json"))
    path.write_text(json.dumps(seal_report(tampered)), encoding="utf-8")
    assert find_passing_report(reports, report["binding"]["prompt_release_hash"]) is None
    # Rollback to the previous release is always allowed.
    assert gate(object(), "rollback") is True


def test_development_bootstrap_and_gate_switch(monkeypatch, tmp_path, capsys):
    # Gate-off needs MARKET_AGENT_ENVIRONMENT set explicitly (review 2 finding 9).
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "test")
    monkeypatch.delenv("ENABLE_LIVE_TRADING", raising=False)
    gate = PromptReleaseGate(tmp_path / "none", environment="test")
    gate.bootstrapping = True
    manager = default_prompt_manager(registry_path=tmp_path / "r.sqlite3", git_root=ROOT, release_gate=gate)
    assert gate.last_decision["reason"] == "development_bootstrap"
    gate.bootstrapping = False
    with pytest.raises(PromptConfigurationError):
        manager.activate("default-v1")

    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "development")
    monkeypatch.setenv("MARKET_AGENT_PROMPT_GATE", "off")
    assert prompt_release_gate_from_env("development") is None
    assert "NOT gated" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="refused"):
        prompt_release_gate_from_env("production")
    monkeypatch.setenv("MARKET_AGENT_PROMPT_GATE", "on")
    monkeypatch.setenv("MARKET_AGENT_PROMPT_GATE_REPORT_DIR", str(tmp_path / "custom"))
    configured = prompt_release_gate_from_env("production")
    assert configured is not None and configured.report_dir == tmp_path / "custom"


def test_backend_container_wires_the_release_gate(monkeypatch, tmp_path):
    from market_agent.backend.container import BackendContainer
    from market_agent.backend.settings import BackendSettings

    monkeypatch.delenv("MARKET_AGENT_PROMPT_GATE", raising=False)
    monkeypatch.setenv("MARKET_AGENT_PROMPT_GATE_REPORT_DIR", str(tmp_path / "reports"))
    container = BackendContainer.create(BackendSettings(
        environment="test",
        database_path=tmp_path / "backend.sqlite3",
        prompt_registry_path=tmp_path / "prompt.sqlite3",
        audit_database_path=tmp_path / "audit.sqlite3",
        memory_database_path=tmp_path / "memory.sqlite3",
    ))
    try:
        assert isinstance(container.prompt_release_gate, PromptReleaseGate)
        with pytest.raises(PromptConfigurationError, match="gate denied"):
            container.prompt_release_manager.activate("default-v1")
    finally:
        container.shutdown()
