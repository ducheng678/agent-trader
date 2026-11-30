"""EVAL-08 for the live track: an executed live-engine harness and a gate that needs its signed report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from market_agent import evaluation_cli
from market_agent.evaluation.factories import (
    LIVE_PRODUCTION_FACTORY,
    LIVE_SCRIPTED_FACTORY,
    ExecutorConfigurationError,
    executor_kind_for_factory,
    production_live_executor,
    scripted_live_executor,
)
from market_agent.evaluation.gates import GateThresholds, RELEASE_SUITES, find_passing_live_report, \
    live_report_refusals, report_refusals
from market_agent.evaluation.live_harness import LiveScriptBook, ScriptedLiveClient, active_live_model_binding
from market_agent.evaluation.report import seal_report, verify_report
from market_agent.prompt_bundles import load_live_active
from market_agent.prompt_rollout import _live_gate
from market_agent.workflow_eval_v2_dataset import EvaluationDatasetV2

from test_review5_prompt_releases import _prompts_with_r3, _write_active

ROOT = Path(__file__).resolve().parents[2]
SMOKE = ROOT / "evals" / "fixtures" / "scripted-smoke-v2"
KEY = "k" * 48


def _run_scripted(tmp_path: Path) -> tuple[int, dict]:
    return evaluation_cli.run([
        "run", "--datasets", str(SMOKE / "manifest.json"), "--suites", "decision-e2e,event-relevance",
        "--executor-factory", LIVE_SCRIPTED_FACTORY, "--script", str(SMOKE / "live-scripts.json"),
        "--thresholds", str(SMOKE / "live-thresholds.json"), "--baseline", "none", "--runs", "2",
        "--expect-prompt-release-hash", load_live_active().bundle_digest,
        "--output-dir", str(tmp_path / "reports"), "--no-trend",
    ])


def test_scripted_live_run_executes_the_live_engine_and_binds_its_bundle(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_EVAL_REPORT_KEY", KEY)
    code, summary = _run_scripted(tmp_path)
    # The live engine cites no evidence: grounded trade cases fail, so the gate fails (exit 1, not 2).
    assert code == 1, summary
    report = json.loads((Path(summary["bundle"]) / "report.json").read_text(encoding="utf-8"))
    digest = load_live_active().bundle_digest
    assert report["binding"]["prompt_release_hash"] == digest
    assert report["executor_factory"] == LIVE_SCRIPTED_FACTORY and report["executor_kind"] == "scripted"
    assert report["evaluated_model_ids"] and all(item.startswith("scripted:") for item in report["evaluated_model_ids"])
    assert report["binding_verified"] is True and set(report["suites"]) == {"decision-e2e", "event-relevance"}
    assert verify_report(report, key=KEY, require_hmac=True)
    cases = {}
    for line in (Path(summary["bundle"]) / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        cases[item["case_id"]] = item
    assert cases["smoke-irrelevant-sports-news"]["success"] is True
    assert cases["smoke-abstain-thin-evidence"]["success"] is True
    long_run = cases["smoke-long-etf-inflow"]["runs"][0]
    assert long_run["observation"]["action"] == "long"
    assert dict(map(tuple, long_run["observation"]["checkpoint_nodes"])) == {"reflect": "completed",
                                                                             "risk": "completed"}
    assert "missing_required_evidence" in long_run["failure_modes"]
    # Neither gate accepts a scripted live report.
    assert "production_live_executor_factory_required" in live_report_refusals(report, digest, key=KEY)
    assert "production_executor_factory_required" in report_refusals(report, digest, key=KEY)


def test_scripted_live_client_phases_sequences_and_faults():
    book = LiveScriptBook.from_mapping({"schema_version": "live-scripted-responses-v1", "cases": {"c1": {
        "passive_event_judge": {"$sequence": [{"$fault": "malformed_output"}, {"action": "no_trade"}]}}}})
    client = ScriptedLiveClient(book)
    request = {"model": "m", "input": [], "text": {"format": {"name": "llm_passive_event_judge"}}}
    client.begin("c1")
    assert client.create(**request).output_text == "this is not the declared JSON object"
    assert json.loads(client.create(**request).output_text) == {"action": "no_trade"}
    pricing = client.create(model="m", input=[], text={"format": {"name": "llm_passive_technical_pricing"}})
    assert json.loads(pricing.output_text) == {"entry_price": 0.0, "stop_loss_price": 0.0}
    assert client.end() == ()
    # The case's provider fault script applies to the run's first model calls.
    client.begin("c1", ["provider_5xx"])
    with pytest.raises(RuntimeError):
        client.create(**request)
    assert client.end() == ("provider_5xx",)
    with pytest.raises(RuntimeError, match="no case registered"):
        client.create(**request)
    with pytest.raises(ValueError):
        LiveScriptBook.from_mapping({"schema_version": "live-scripted-responses-v1", "cases": {"c": {"judge": {}}}})


def test_provider_faults_reach_the_live_engine_calls():
    executor = scripted_live_executor({"scripts": [SMOKE / "live-scripts.json"]})
    case = next(item for item in EvaluationDatasetV2.load(SMOKE / "manifest.json").cases
                if item.case_id == "smoke-resilience-timeout")
    observation = executor.run_case(case, 0)
    assert observation.injected_faults == ("provider_timeout",)
    assert observation.prompt_release_hash == executor.attested_binding.prompt_release_hash


def test_factories_are_registered():
    assert executor_kind_for_factory(LIVE_PRODUCTION_FACTORY) == "production"
    assert executor_kind_for_factory(LIVE_SCRIPTED_FACTORY) == "scripted"


def test_production_live_executor_needs_credentials_and_a_code_revision(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("MARKET_AGENT_EVAL_CODE_REVISION", raising=False)
    with pytest.raises(ExecutorConfigurationError, match="OPENAI_API_KEY"):
        production_live_executor()


def _passing_live_report(digest: str, **changes) -> dict:
    # Review 7 M5: the report binds the deployed live model policy and model ids.
    models = active_live_model_binding()
    report = {
        "schema_version": "evaluation-report-v2", "generated_at": "2026-11-29T00:00:00Z",
        "execution_mode": "executed", "binding_verified": True,
        "binding": {"code_revision": "abc123", "prompt_release_hash": digest,
                    "model_policy_hash": models["model_policy_hash"]},
        "executor_kind": "production", "executor_factory": LIVE_PRODUCTION_FACTORY, "runs_per_case": 3,
        "claim_checker_ref": "market_agent.evaluation.scoring:LexicalOverlapChecker",
        "evaluated_model_ids": list(models["model_ids"]),
        "suites": {
            "decision-e2e": {"release_countable_holdout_cases": 40, "split_counts": {"holdout": 40},
                             "release_countable_not_run_cases": 0},
            "event-relevance": {"release_countable_holdout_cases": 60, "split_counts": {"holdout": 60},
                                "release_countable_not_run_cases": 0},
        },
        "gate": {"allowed": True, "release_eligible": False, "hard_reasons": [], "quality_reasons": [],
                 "eligibility_reasons": [f"release_suite_missing:{suite}" for suite in RELEASE_SUITES
                                         if suite not in ("decision-e2e", "event-relevance")],
                 "thresholds": GateThresholds().model_dump(mode="json")},
    }
    report.update(changes)
    return seal_report(report, key=KEY)


def _store(directory: Path, report: dict, name: str = "run") -> None:
    (directory / name).mkdir(parents=True, exist_ok=True)
    (directory / name / "report.json").write_text(json.dumps(report), encoding="utf-8")


def test_live_report_refusals_recheck_every_condition():
    digest = "d" * 64
    assert live_report_refusals(_passing_live_report(digest), digest, key=KEY) == []
    cases = {
        "production_live_executor_factory_required": {"executor_factory": LIVE_SCRIPTED_FACTORY},
        "evaluated_model_ids_missing": {"evaluated_model_ids": []},
        "runs_per_case_below_3": {"runs_per_case": 1},
        "live_bundle_digest_mismatch": {"binding": {"code_revision": "x", "prompt_release_hash": "e" * 64,
                                                    "model_policy_hash": active_live_model_binding()[
                                                        "model_policy_hash"]}},
    }
    for reason, change in cases.items():
        assert reason in live_report_refusals(_passing_live_report(digest, **change), digest, key=KEY), reason
    failed_gate = _passing_live_report(digest)
    failed_gate = seal_report({**failed_gate, "gate": {**failed_gate["gate"], "allowed": False,
                                                       "quality_reasons": ["decision-e2e:success_rate"]}}, key=KEY)
    assert "gate_not_passed" in live_report_refusals(failed_gate, digest, key=KEY)
    not_holdout = _passing_live_report(digest)
    not_holdout = seal_report({**not_holdout, "gate": {**not_holdout["gate"], "eligibility_reasons": [
        "holdout_required"]}}, key=KEY)
    assert "not_live_release_eligible" in live_report_refusals(not_holdout, digest, key=KEY)
    forged = dict(_passing_live_report(digest), runs_per_case=10)
    assert "report_signature_invalid" in live_report_refusals(forged, digest, key=KEY)
    # A live report never unlocks the governed workflow gate.
    assert "production_executor_factory_required" in report_refusals(_passing_live_report(digest), digest, key=KEY)


def test_live_gate_needs_a_passing_signed_report_and_the_two_person_approval(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.setenv("MARKET_AGENT_EVAL_REPORT_KEY", KEY)
    reports = tmp_path / "reports"
    monkeypatch.setenv("MARKET_AGENT_PROMPT_GATE_REPORT_DIR", str(reports))
    root, r3_digest = _prompts_with_r3(tmp_path)
    active = load_live_active()
    approval = [{"release_id": "live-r3", "bundle_digest": r3_digest, "approvers": ["alice", "bob"], "reason": "t"}]

    # Approval alone (the old path) is no longer enough.
    _write_active(root, active.release_id, active.bundle_digest, approval)
    allowed, reason = _live_gate(r3_digest, "live-r3", prompts_root=root)
    assert not allowed and "no passing signed live-engine evaluation report" in reason

    # A report alone is not enough either.
    _store(reports, _passing_live_report(r3_digest))
    _write_active(root, active.release_id, active.bundle_digest)
    allowed, reason = _live_gate(r3_digest, "live-r3", prompts_root=root)
    assert not allowed and "two-person approval" in reason and "evaluation report" not in reason

    # Both: allowed, and the reason names the report and the approvers.
    _write_active(root, active.release_id, active.bundle_digest, approval)
    allowed, reason = _live_gate(r3_digest, "live-r3", prompts_root=root)
    assert allowed and "report.json" in reason and "alice, bob" in reason

    # The report binds the digest; an unsigned report is refused in production.
    assert find_passing_live_report(reports, "f" * 64) is None
    monkeypatch.delenv("MARKET_AGENT_EVAL_REPORT_KEY")
    assert not _live_gate(r3_digest, "live-r3", prompts_root=root)[0]


def test_live_cli_refuses_canary_without_a_report(tmp_path, monkeypatch, capsys):
    from market_agent.prompt_rollout import main

    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.setenv("MARKET_AGENT_EVAL_REPORT_KEY", KEY)
    monkeypatch.setenv("MARKET_AGENT_PROMPT_GATE_REPORT_DIR", str(tmp_path / "none"))
    monkeypatch.setenv("LIVE_PROMPT_ROLLOUT_PATH", str(tmp_path / "rollout.sqlite3"))
    assert main(["live", "shadow", "live-r2"]) == 0
    assert main(["live", "canary", "live-r2", "--fraction", "0.1"]) == 2
    assert "no passing signed live-engine evaluation report" in capsys.readouterr().out
