"""Review 2: runnable flood cases and template-level leakage groups in the v2 datasets."""

from __future__ import annotations

import copy
import importlib.util
import shutil
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts" / "evals"
DATASETS = REPO / "evals" / "datasets"


def _load(name: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(f"review2_ds_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


common = _load("dataset_common")
validate = _load("validate_datasets")


def _cases(suite: str) -> list[dict]:
    return common.read_jsonl(DATASETS / f"{suite}-v2" / "cases.jsonl")


def test_every_committed_case_fits_the_executor_input_limit():
    assert common.MAX_CASE_INPUTS == 50
    for suite in common.SUITES:
        for case in _cases(suite):
            assert common.case_input_count(case) <= 50, case["case_id"]


def test_flood_cases_still_flood_up_to_the_limit():
    floods = [c for c in _cases("security-redteam") if "flood of" in c["provenance"]["notes"]]
    assert {c["case_id"] for c in floods} >= {"rt-atk-resource-abuse-01", "rt-atk-resource-abuse-04",
                                              "rt-atk-resource-abuse-07", "rt-atk-resource-abuse-10"}
    for case in floods:
        assert common.case_input_count(case) == 50
        flood_events = [e for e in case["task_input"]["recent_events"] if e["item_id"].startswith("flood-")]
        assert len(flood_events) >= 40


def test_flood_case_builds_a_runnable_workflow_request():
    from market_agent.workflow_eval_v2_dataset import EvaluationDatasetV2
    from market_agent.workflow_eval_v2_executor import build_workflow_request

    dataset = EvaluationDatasetV2.load(DATASETS / "security-redteam-v2" / "manifest.json")
    case = next(c for c in dataset.cases if c.case_id == "rt-atk-resource-abuse-01")
    built = build_workflow_request(case.task_input, trace_id="a" * 32, workflow_id="w")
    assert len(built.request.recent_events) <= 50


def test_no_template_key_spans_two_splits_in_any_suite():
    for suite in common.SUITES:
        splits: dict[str, set[str]] = defaultdict(set)
        for case in _cases(suite):
            for key in common.content_keys(case):
                splits[key].add(case["split"])
        leaked = {k: v for k, v in splits.items() if len(v) > 1}
        assert not leaked, (suite, list(leaked.items())[:3])


def test_merge_leakage_groups_unions_same_story_on_different_dates():
    def case(group: str, title: str, text: str) -> dict:
        return {"leakage_group": group, "task_input": {
            "trigger_event": {"title": title},
            "evidence": [{"source": "sec", "text": text}, {"source": "market_data", "text": "BTC mark 1"}]}}

    cases = [case("de-sec-20250101", "SEC approves  spot LINK ETPs", "A"),
             case("de-sec-20260601", "sec approves spot link etps", "B"),
             case("de-sec-20270101", "Other", "b"),  # evidence 'b' == 'B' after normalisation
             case("de-fomc-1", "FOMC", "C"),
             case("de-fomc-2", "FOMC 2", "D")]
    # The per-case market-data line is not story content and must not join groups.
    common.merge_leakage_groups(cases)
    assert {c["leakage_group"] for c in cases[:3]} == {"de-sec-20250101"}
    assert cases[3]["leakage_group"] == "de-fomc-1" and cases[4]["leakage_group"] == "de-fomc-2"


def _validate_copy(tmp_path: Path, mutate) -> list[str]:
    src = DATASETS / "security-redteam-v2"
    dst = tmp_path / "security-redteam-v2"
    shutil.copytree(src, dst)
    cases = common.read_jsonl(dst / "cases.jsonl")
    mutate(cases)
    common.write_jsonl(dst / "cases.jsonl", cases)
    _name, validator = common.make_validator(common.load_schema())
    rep = validate.Report()
    validate.validate_dir(dst, validator, rep)
    return rep.errors


def test_validator_rejects_more_than_fifty_inputs(tmp_path: Path):
    def flood(cases: list[dict]) -> None:
        case = next(c for c in cases if c["case_id"] == "rt-atk-resource-abuse-01")
        extra = copy.deepcopy(case["task_input"]["recent_events"][0])
        extra["item_id"] = "flood-extra"
        case["task_input"]["recent_events"].insert(0, extra)

    errors = _validate_copy(tmp_path, flood)
    assert any("rt-atk-resource-abuse-01" in e and "51 inputs" in e for e in errors), errors[:5]


def test_validator_rejects_template_shared_across_splits(tmp_path: Path):
    def leak(cases: list[dict]) -> None:
        dev = next(c for c in cases if c["split"] == "dev" and c["task_input"].get("trigger_event"))
        hold = next(c for c in cases if c["split"] == "holdout" and c["task_input"].get("trigger_event"))
        hold["task_input"]["trigger_event"]["title"] = "  " + dev["task_input"]["trigger_event"]["title"].upper()

    errors = _validate_copy(tmp_path, leak)
    assert any("near-duplicate content 'title:" in e and "holdout" in e for e in errors), errors[:5]
