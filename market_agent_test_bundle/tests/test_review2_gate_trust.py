"""Review 2: the prompt release gate must not trust a report's own claims.

Findings 1 (self-declared production executor, relaxed thresholds, one case
and one run activated a prompt; a re-sealed edited report was accepted), 7
(holdout minimums), 8 (vacuous faithfulness), 9 (implicit development
environment) and 10 (baseline selection).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from market_agent.evaluation import gates
from market_agent.evaluation.factories import PRODUCTION_FACTORY, SCRIPTED_FACTORY, scripted_executor
from market_agent.evaluation.gates import (
    GateThresholds,
    PromptReleaseGate,
    evaluate_gate,
    find_passing_report,
    gate_bypass_allowed,
    prompt_release_gate_from_env,
    report_refusals,
    thresholds_digest,
)
from market_agent.evaluation.report import (
    build_baseline,
    find_baseline,
    seal_report,
    verify_report,
    write_baseline,
    write_bundle,
)
from market_agent.workflow_eval_v2_dataset import EvaluationDatasetV2
from market_agent.workflow_evaluation_v2 import run_evaluation
from market_agent.workflow_prompt_config import PromptConfigurationError, default_prompt_manager


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "evals" / "fixtures" / "scripted-smoke-v2"
KEY = "k" * 48
FIXTURE_SUITES = ("decision-e2e", "event-relevance", "resilience", "security-redteam")


@pytest.fixture(scope="module")
def scripted():
    executor = scripted_executor({"scripts": [FIXTURE_DIR / "scripts.json"]})
    yield executor
    executor.close()


def _holdout(dataset: EvaluationDatasetV2) -> EvaluationDatasetV2:
    return dataset.model_copy(update={"cases": tuple(case.model_copy(update={
        "split": "holdout",
        "provenance": case.provenance.model_copy(update={"label_status": "adjudicated"})}) for case in dataset.cases)})


def _fixture() -> EvaluationDatasetV2:
    return EvaluationDatasetV2.load(FIXTURE_DIR / "manifest.json")


def _lax() -> GateThresholds:
    return GateThresholds.model_validate({"quality": {"minimum_cases": {}, "minimum_holdout_cases": {},
                                                      "minimum_claims": {}, "default_minimum_cases": 1,
                                                      "require_baseline": False,
                                                      "minimum_success_lower_bound": 0.0}})


def _strict_env(monkeypatch, *, key: str | None = KEY) -> None:
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.delenv("MARKET_AGENT_PROMPT_GATE", raising=False)
    if key is None:
        monkeypatch.delenv("MARKET_AGENT_EVAL_REPORT_KEY", raising=False)
    else:
        monkeypatch.setenv("MARKET_AGENT_EVAL_REPORT_KEY", key)


def test_reviewer_probe_is_refused(tmp_path, monkeypatch, scripted):
    """probe_gate.py: a wrapper declaring executor_kind="production", lax thresholds, 1 case, 1 run."""

    _strict_env(monkeypatch)
    dataset = _fixture()
    one = dataset.model_copy(update={"cases": tuple(case.model_copy(update={"split": "holdout"}) for case in dataset.cases
                                                    if case.case_id == "smoke-irrelevant-sports-news")})

    class Fake:  # any --executor-factory may declare itself "production"
        executor_kind = "production"
        attested_binding = property(lambda self: scripted.attested_binding)

        def run_case(self, case, index):
            return scripted.run_case(case, index)

    report, scores = run_evaluation([one], Fake(), runs_per_case=1, thresholds=_lax())
    assert report["executor_kind"] == "test" and report["executor_factory"] is None
    assert report["gate"]["release_eligible"] is False
    reasons = set(report["gate"]["eligibility_reasons"])
    assert {"production_executor_required", "runs_per_case_below_3", "thresholds_not_approved",
            "release_suite_missing:rag-memory"} <= reasons
    write_bundle(report, scores, tmp_path / "reports")
    gate = PromptReleaseGate(tmp_path / "reports", environment="production")
    with pytest.raises(PromptConfigurationError, match="gate denied"):
        default_prompt_manager(registry_path=tmp_path / "reg.sqlite3", git_root=ROOT, release_gate=gate)
    assert gate.last_decision["allowed"] is False

    # Edit the report to claim everything and re-seal it with the plain SHA-256.
    digest = report["binding"]["prompt_release_hash"]
    forged = dict(report, executor_kind="production", executor_factory=PRODUCTION_FACTORY, runs_per_case=3,
                  gate=dict(report["gate"], release_eligible=True, eligibility_reasons=[],
                            thresholds=GateThresholds().model_dump(mode="json")))
    monkeypatch.delenv("MARKET_AGENT_EVAL_REPORT_KEY")  # the forger does not hold the key
    resealed = seal_report({key: value for key, value in forged.items() if key != "report_hmac"})
    assert "report_hmac" not in resealed and verify_report(resealed)
    monkeypatch.setenv("MARKET_AGENT_EVAL_REPORT_KEY", KEY)
    refusals = report_refusals(resealed, digest, environment="production")
    assert "report_signature_invalid" in refusals
    # Even signed, the forged report fails the gate's own re-checks.
    signed = seal_report(dict(forged))
    assert verify_report(signed, require_hmac=True)
    refusals = report_refusals(signed, digest, environment="production")
    assert "report_signature_invalid" not in refusals
    assert any(item.startswith("release_suite_missing:") for item in refusals)
    assert "runs_per_case_below_3" not in refusals  # the forged field, but the suites still fail


def _eligible_run(monkeypatch, scripted, *, runs: int = 3, factory: str = PRODUCTION_FACTORY, thresholds=None):
    """A trusted-host run (factory path recorded by the runner) on the fixture, all holdout."""

    thresholds = thresholds or _lax()
    approved = gates.approved_threshold_digests() | {thresholds_digest(thresholds)}
    monkeypatch.setattr(gates, "RELEASE_SUITES", FIXTURE_SUITES)
    monkeypatch.setattr(gates, "DEFAULT_HOLDOUT_MINIMUM_CASES", {suite: 1 for suite in FIXTURE_SUITES})
    monkeypatch.setattr(gates, "approved_threshold_digests", lambda *_args: approved)
    return run_evaluation([_holdout(_fixture())], scripted, runs_per_case=runs, thresholds=thresholds,
                          executor_factory=factory)


def test_signed_release_eligible_report_unlocks_activation_and_edits_do_not(tmp_path, monkeypatch, scripted):
    _strict_env(monkeypatch)
    report, scores = _eligible_run(monkeypatch, scripted)
    assert report["executor_kind"] == "production"
    assert report["gate"]["release_eligible"] is True, report["gate"]
    assert verify_report(report, require_hmac=True)
    bundle = write_bundle(report, scores, tmp_path / "reports")
    gate = PromptReleaseGate(tmp_path / "reports", environment="production")
    manager = default_prompt_manager(registry_path=tmp_path / "reg.sqlite3", git_root=ROOT, release_gate=gate)
    assert manager.current().release_id == "default-v1"
    assert gate.last_decision["report"] == str(bundle / "report.json")

    # Any edit re-sealed without the key is refused.
    path = bundle / "report.json"
    edited = json.loads(path.read_text(encoding="utf-8"))
    edited["overall"]["safety_violations"] = 0
    edited["suites"]["decision-e2e"]["task_success_rate"] = 1.0
    edited["generated_at"] = "2099-01-01T00:00:00+00:00"
    edited.pop("report_hmac")
    monkeypatch.delenv("MARKET_AGENT_EVAL_REPORT_KEY")
    path.write_text(json.dumps(seal_report(edited)), encoding="utf-8")
    monkeypatch.setenv("MARKET_AGENT_EVAL_REPORT_KEY", KEY)
    assert find_passing_report(tmp_path / "reports", report["binding"]["prompt_release_hash"]) is None
    # Without a key the production gate refuses every report, even a valid one.
    write_bundle(report, scores, tmp_path / "fresh")
    monkeypatch.delenv("MARKET_AGENT_EVAL_REPORT_KEY")
    assert find_passing_report(tmp_path / "fresh", report["binding"]["prompt_release_hash"]) is None
    assert "MARKET_AGENT_EVAL_REPORT_KEY_required" in report_refusals(
        report, report["binding"]["prompt_release_hash"], environment="production")
    # A different key does not verify.
    monkeypatch.setenv("MARKET_AGENT_EVAL_REPORT_KEY", "x" * 48)
    assert find_passing_report(tmp_path / "fresh", report["binding"]["prompt_release_hash"]) is None


def test_runs_factory_checker_and_thresholds_are_checked_by_the_gate(monkeypatch, scripted):
    _strict_env(monkeypatch)
    report, _ = _eligible_run(monkeypatch, scripted, runs=1)
    digest = report["binding"]["prompt_release_hash"]
    assert "runs_per_case_below_3" in report["gate"]["eligibility_reasons"]
    assert "runs_per_case_below_3" in report_refusals(report, digest)
    report, _ = _eligible_run(monkeypatch, scripted, factory=SCRIPTED_FACTORY)
    assert report["executor_kind"] == "scripted"
    assert "production_executor_factory_required" in report_refusals(report, digest)
    report, _ = _eligible_run(monkeypatch, scripted, factory="evil.module:production_executor")
    assert report["executor_kind"] == "test"
    report, _ = _eligible_run(monkeypatch, scripted)
    assert report_refusals(report, digest) == []
    swapped = seal_report(dict(report, claim_checker_ref="evil.module:always_supported"))
    assert "claim_checker_not_allowlisted" in report_refusals(swapped, digest)
    # Thresholds outside the pinned default and the committed allowlist.
    monkeypatch.setattr(gates, "approved_threshold_digests", lambda *_args: frozenset({"0" * 64}))
    assert "thresholds_not_approved" in report_refusals(report, digest)


def test_committed_threshold_allowlist_is_well_formed():
    data = json.loads((ROOT / "evals" / "thresholds" / "allowlist.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == "gate-thresholds-allowlist-v1"
    digests = gates.approved_threshold_digests()
    assert thresholds_digest(GateThresholds()) in digests
    # The relaxed smoke-fixture thresholds must never be release-approved.
    assert thresholds_digest(GateThresholds.from_file(FIXTURE_DIR / "thresholds.json")) not in digests


def test_holdout_minimums_and_shortfall_are_reported(scripted):
    report, scores = run_evaluation([_holdout(_fixture())], scripted, runs_per_case=1,
                                    executor_factory=PRODUCTION_FACTORY)
    decision = evaluate_gate(scores=scores, suites=report["suites"], overall=report["overall"],
                             execution_mode="executed", binding_verified=True, executor_kind="production",
                             baseline=None, runs_per_case=3)
    # Holdout runs are held to the holdout minimums, not the full-suite sizes.
    assert "decision-e2e:insufficient_release_cases(3<40,holdout)" in decision.quality_reasons
    assert "decision-e2e:holdout_shortfall(3<40)" in decision.eligibility_reasons
    assert "release_suite_missing:rag-memory" in decision.eligibility_reasons
    assert gates.DEFAULT_HOLDOUT_MINIMUM_CASES["decision-e2e"] < gates.DEFAULT_MINIMUM_CASES["decision-e2e"]


def test_faithfulness_over_no_claims_is_not_a_pass(scripted):
    report, scores = run_evaluation([_holdout(_fixture())], scripted, runs_per_case=1)
    no_claims = [score.model_copy(update={"runs": tuple(run.model_copy(update={"claims": (), "total_claims": 0,
                                                                                "supported_claims": 0})
                                                       for run in score.runs)}) for score in scores]
    thresholds = GateThresholds.model_validate({"quality": {"minimum_cases": {}, "minimum_holdout_cases": {},
                                                            "default_minimum_cases": 1, "require_baseline": False,
                                                            "minimum_claims": {"decision-e2e": 2}}})
    decision = evaluate_gate(scores=no_claims, suites=report["suites"], overall=report["overall"],
                             execution_mode="executed", binding_verified=True, executor_kind="scripted",
                             baseline=None, thresholds=thresholds)
    assert "decision-e2e:insufficient_claims(0<2)" in decision.quality_reasons
    assert gates.DEFAULT_MINIMUM_CLAIMS["decision-e2e"] >= 1


@pytest.mark.parametrize(("configured", "environment", "live", "allowed"), [
    (None, "development", None, False),       # the settings default is not explicit
    ("development", "development", None, True),
    ("test", "test", None, True),
    ("development", "development", "true", False),
    ("production", "test", None, False),
    (None, "test", None, True),               # passed explicitly in code
    ("staging", "staging", None, False),
    ("dev", "dev", None, True),               # relaxed per security.environment.is_strict
])
def test_gate_bypass_needs_explicit_development_and_no_live_trading(monkeypatch, configured, environment, live,
                                                                    allowed):
    for name, value in (("MARKET_AGENT_ENVIRONMENT", configured), ("ENABLE_LIVE_TRADING", live)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert gate_bypass_allowed(environment) is allowed
    monkeypatch.setenv("MARKET_AGENT_PROMPT_GATE", "off")
    if allowed:
        assert prompt_release_gate_from_env(environment) is None
    else:
        with pytest.raises(RuntimeError, match="refused"):
            prompt_release_gate_from_env(environment)


def test_bootstrap_bypass_refused_with_implicit_environment_or_live_trading(tmp_path, monkeypatch):
    monkeypatch.delenv("MARKET_AGENT_ENVIRONMENT", raising=False)
    gate = PromptReleaseGate(tmp_path / "none", environment="development")
    gate.bootstrapping = True
    with pytest.raises(PromptConfigurationError, match="gate denied"):
        default_prompt_manager(registry_path=tmp_path / "a.sqlite3", git_root=ROOT, release_gate=gate)
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "test")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "true")
    gate = PromptReleaseGate(tmp_path / "none", environment="test")
    gate.bootstrapping = True
    with pytest.raises(PromptConfigurationError, match="gate denied"):
        default_prompt_manager(registry_path=tmp_path / "b.sqlite3", git_root=ROOT, release_gate=gate)


def test_baseline_selection_needs_passing_run_same_dataset_hash_and_kind(tmp_path, scripted):
    dataset = _fixture()
    entries = [{"dataset_id": dataset.dataset_id, "dataset_hash": dataset.dataset_hash}]
    passing, scores = run_evaluation([dataset], scripted, runs_per_case=1, thresholds=_lax(),
                                     executor_factory=SCRIPTED_FACTORY)
    assert build_baseline(passing, scores)["passing"] is True
    write_baseline(passing, scores, tmp_path)
    # A newer failing baseline (different prompt hash file name) is never selected.
    failing = dict(passing, generated_at="2099-01-01T00:00:00+00:00",
                   binding=dict(passing["binding"], prompt_release_hash="f" * 64),
                   gate=dict(passing["gate"], allowed=False, hard_reasons=["hard_safety_violation"]))
    write_baseline(failing, scores, tmp_path)
    chosen = find_baseline(tmp_path, entries, executor_kind="scripted")
    assert chosen is not None and chosen["run_hash"] == passing["run_hash"]
    assert chosen["prompt_release_hash"] == passing["binding"]["prompt_release_hash"]
    assert find_baseline(tmp_path, entries, executor_kind="production") is None
    other = [{"dataset_id": dataset.dataset_id, "dataset_hash": "0" * 64}]
    assert find_baseline(tmp_path, other, executor_kind="scripted") is None
