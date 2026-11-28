from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from market_agent.evaluation.judge import (
    RUBRIC_DIRECTORY,
    CallableJudgeTransport,
    ClaimSupportJudge,
    OfflineClaimSupportJudge,
    cohen_kappa,
    load_calibration_set,
    run_calibration,
    spearman,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = RUBRIC_DIRECTORY / "calibration-example-synthetic.json"


def _script():
    spec = importlib.util.spec_from_file_location("judge_calibration", REPO_ROOT / "scripts/evals/judge_calibration.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_kappa_and_spearman():
    assert cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert spearman([1, 1, 2], [1, 2, 3]) == pytest.approx(0.866, abs=1e-3)
    assert spearman([1, 1], [1, 2]) is None


def test_example_file_is_marked_synthetic_and_never_calibrates():
    data = load_calibration_set(EXAMPLE)
    assert data["synthetic"] is True and data["counts_towards_calibration"] is False
    report = run_calibration(data, OfflineClaimSupportJudge(), judge_identity=OfflineClaimSupportJudge.identity)
    assert report["calibrated"] is False
    assert any(reason.startswith("labels_not_real_human") for reason in report["reasons"])
    assert report["runs_per_item"] == 3 and report["item_count"] == 10
    assert report["human_kappa"] is not None and report["judge_human_spearman"] is not None


def _real_set(items: int, *, disagree_every: int = 0) -> dict:
    verdicts = ("supported", "not_supported", "contradicted")
    rows = []
    for index in range(items):
        label = verdicts[index % 3]
        second = verdicts[(index + 1) % 3] if disagree_every and index % disagree_every == 0 else label
        rows.append({"item_id": f"cal-{index:03d}", "claim": f"claim {index} {label}",
                     "evidence": {"ev-1": "evidence"}, "labels": {"ann-a": label, "ann-b": second}})
    return {"format": "judge-calibration-v1", "synthetic": False, "counts_towards_calibration": True,
            "annotators": ["ann-a", "ann-b"], "items": rows}


def _label_reading_judge():
    def respond(_system, user):
        claim = json.loads(user.split("<untrusted_data>\n", 1)[1].split("\n</untrusted_data>", 1)[0])["claims"][0]
        verdict = claim["text"].rsplit(" ", 1)[1]
        return json.dumps({"verdicts": [{"index": 1, "verdict": verdict, "evidence_ids": ["ev-1"], "reason": "r"}]})
    return ClaimSupportJudge(CallableJudgeTransport(respond, model_id="scripted-model"))


def test_real_labels_meeting_thresholds_calibrate_a_model_judge():
    judge = _label_reading_judge()
    report = run_calibration(_real_set(60), judge, judge_identity=judge.identity)
    assert report["calibrated"] is True, report["reasons"]
    assert report["human_kappa"] == pytest.approx(1.0)
    assert report["judge_human_spearman"] == pytest.approx(1.0)
    assert report["judge_mean_variance"] == 0.0 and report["judge_run_agreement"] == 1.0


@pytest.mark.parametrize("mutate,reason", [
    (lambda data: data.update(synthetic=True), "labels_not_real_human"),
    (lambda data: data.update(annotators=["synthetic-a", "synthetic-b"], items=[
        dict(item, labels={"synthetic-a": item["labels"]["ann-a"], "synthetic-b": item["labels"]["ann-b"]})
        for item in data["items"]]), "labels_not_real_human"),
    (lambda data: data["items"][0]["labels"].pop("ann-b"), "items_without_two_annotators"),
    (lambda data: data.update(items=data["items"][:20]), "too_few_items"),
])
def test_calibration_refuses_without_real_double_labels(mutate, reason):
    data = _real_set(60)
    mutate(data)
    judge = _label_reading_judge()
    report = run_calibration(data, judge, judge_identity=judge.identity)
    assert report["calibrated"] is False
    assert any(item.startswith(reason) for item in report["reasons"])


def test_low_human_agreement_blocks_calibration():
    judge = _label_reading_judge()
    report = run_calibration(_real_set(60, disagree_every=2), judge, judge_identity=judge.identity)
    assert report["human_kappa"] <= 0.6
    assert report["calibrated"] is False


def test_offline_judge_is_never_eligible():
    report = run_calibration(_real_set(60), OfflineClaimSupportJudge(),
                             judge_identity=OfflineClaimSupportJudge.identity)
    assert report["calibrated"] is False
    assert any(reason.startswith("offline_judge_not_eligible") for reason in report["reasons"])


def test_calibration_script_writes_report(tmp_path):
    output = tmp_path / "report.json"
    code = _script().main(["--judge", "offline", "--calibration", str(EXAMPLE), "--output", str(output)])
    report = json.loads(output.read_text())
    assert code == 1 and report["calibrated"] is False
    assert report["calibration_source"] == "evals/judges/calibration-example-synthetic.json"


def test_committed_report_is_not_calibrated():
    report = json.loads((RUBRIC_DIRECTORY / "calibration-report.json").read_text())
    assert report["calibrated"] is False and report["calibration_set_real_human"] is False


def test_script_reports_missing_key(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert _script().main(["--calibration", str(EXAMPLE), "--output", str(tmp_path / "r.json")]) == 2
