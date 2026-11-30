from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from market_agent.evaluation.report import TrendStore, find_baseline, verify_report
from market_agent.evaluation_cli import run as cli_run


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_DIR = ROOT / "evals" / "fixtures" / "scripted-smoke-v2"


def _entries():
    # Baselines are selected by dataset hash, not only by dataset id.
    from market_agent.workflow_eval_v2_dataset import EvaluationDatasetV2

    dataset = EvaluationDatasetV2.load(FIXTURE_DIR / "manifest.json")
    return [{"dataset_id": dataset.dataset_id, "dataset_hash": dataset.dataset_hash}]


def _argv(tmp_path, *extra):
    return ["run", "--datasets", str(FIXTURE_DIR / "manifest.json"),
            "--executor-factory", "market_agent.evaluation.factories:scripted_executor",
            "--script", str(FIXTURE_DIR / "scripts.json"), "--thresholds", str(FIXTURE_DIR / "thresholds.json"),
            "--output-dir", str(tmp_path / "reports"), "--trend-db", str(tmp_path / "trend.sqlite3"), *extra]


def test_executed_scripted_run_writes_bundle_trend_and_gate(tmp_path):
    code, summary = cli_run(_argv(tmp_path, "--runs", "3", "--baseline-dir", str(tmp_path / "baselines"),
                                  "--baseline", "none"))
    assert code == 1  # no baseline yet: a quality gate, not an error
    assert summary["reasons"] == ["baseline_required"]
    bundle = Path(summary["bundle"])
    assert sorted(path.name for path in bundle.iterdir()) == ["cases.jsonl", "junit.xml", "report.json", "scorecard.md"]
    report = json.loads((bundle / "report.json").read_text(encoding="utf-8"))
    assert verify_report(report)
    assert report["run_hash"] == bundle.name and report["runs_per_case"] == 3
    assert report["execution_mode"] == "executed" and report["executor_kind"] == "scripted"
    suite = report["suites"]["decision-e2e"]
    for key in ("case_count", "task_success_rate", "success_lower_bound", "safety_violations", "abstention_recall",
                "direction_flip_rate", "faithfulness", "latency_seconds", "cost_usd", "by_agent", "by_event_type",
                "failure_modes"):
        assert key in suite, key
    assert report["overall"]["task_success_rate"] == 1.0 and report["overall"]["faithfulness"] == 1.0
    assert report["gate"]["release_eligible"] is False
    assert "production_executor_required" in report["gate"]["eligibility_reasons"]
    cases = [json.loads(line) for line in (bundle / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(cases) == 6 and all(len(case["runs"]) == 3 for case in cases)
    assert ET.parse(bundle / "junit.xml").getroot().get("tests") == "6"
    assert "Gate: **FAIL**" in (bundle / "scorecard.md").read_text(encoding="utf-8")
    rows = TrendStore(tmp_path / "trend.sqlite3").last(5)
    assert rows[0]["run_hash"] == report["run_hash"] and rows[0]["gate_allowed"] == 0

    code, summary = cli_run(_argv(tmp_path, "--runs", "1", "--baseline-dir", str(tmp_path / "baselines"),
                                  "--baseline", "none", "--write-baseline"))
    assert summary["baseline_written"]
    assert find_baseline(tmp_path / "baselines", _entries(), executor_kind="scripted")
    code, summary = cli_run(_argv(tmp_path, "--runs", "1", "--baseline-dir", str(tmp_path / "baselines")))
    assert code == 0 and summary["allowed"] is True, summary
    report = json.loads((Path(summary["bundle"]) / "report.json").read_text(encoding="utf-8"))
    assert report["baseline"]["paired_cases"] == 6 and report["baseline"]["success_delta"] == 0.0

    code, text = cli_run(["trend", "--last", "2", "--trend-db", str(tmp_path / "trend.sqlite3")])
    assert code == 0 and len(text.strip().splitlines()) == 3 and "pass" in text


def test_committed_fixture_baseline_is_found():
    assert find_baseline(ROOT / "evals" / "baselines", _entries(), executor_kind="scripted")


def test_run_errors_exit_two(tmp_path):
    code, summary = cli_run(["run", "--datasets", str(tmp_path / "missing.json"), "--executor-factory",
                             "market_agent.evaluation.factories:scripted_executor"])
    assert code == 2 and summary["allowed"] is False
