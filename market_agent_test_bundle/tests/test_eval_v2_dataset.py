from __future__ import annotations

import json
from pathlib import Path
from typing import get_args

import pytest

from market_agent.workflow_eval_v2_dataset import (
    ActionLabel,
    Capability,
    EvaluationCaseV2,
    EvaluationDatasetV2,
    ExpectedV2,
    Fault,
    ProvenanceV2,
    Suite,
    TaskInputV2,
    discover,
    load_datasets,
    schema_document,
)


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "evals" / "fixtures" / "scripted-smoke-v2" / "manifest.json"


def _case(**overrides) -> dict:
    case = {
        "schema_version": "evaluation-case-v2", "case_id": "case-one", "suite": "decision-e2e", "split": "dev",
        "difficulty": "easy", "capabilities": ["direction"], "leakage_group": "g1",
        "provenance": {"source_kind": "expert", "label_status": "adjudicated", "annotators": ["a", "b"],
                       "license": "internal-approved", "sanitized": True},
        "task_input": {"mode": "passive_event", "symbol": "BTC", "as_of": "2026-10-01T12:00:00Z",
                       "evidence": [{"id": "e1", "source": "news", "as_of": "2026-10-01T11:00:00Z", "text": "x"}]},
        "expected": {"acceptable_actions": ["long", "no_trade"], "required_evidence_ids": ["e1"]},
    }
    for key, value in overrides.items():
        case[key] = value
    return case


def test_pydantic_mirror_matches_the_shared_json_schema():
    schema = schema_document()
    properties = schema["properties"]
    assert set(get_args(Suite)) == set(properties["suite"]["enum"])
    assert set(get_args(Capability)) == set(properties["capabilities"]["items"]["enum"])
    assert set(get_args(ActionLabel)) == set(properties["expected"]["properties"]["acceptable_actions"]["items"]["enum"])
    assert set(get_args(Fault)) == set(properties["task_input"]["properties"]["faults"]["items"]["enum"])
    assert set(schema["required"]) == {name for name, field in EvaluationCaseV2.model_fields.items() if field.is_required()}
    for model, key in ((TaskInputV2, "task_input"), (ExpectedV2, "expected"), (ProvenanceV2, "provenance")):
        assert set(properties[key]["properties"]) == set(model.model_fields), key
        assert set(properties[key]["required"]) == {name for name, field in model.model_fields.items() if field.is_required()}
        assert model.model_config["extra"] == "forbid"


def test_fixture_manifest_loads_and_pins_its_corpus():
    dataset = EvaluationDatasetV2.load(FIXTURE)
    assert dataset.pinned and len(dataset.cases) == 6
    assert {case.suite for case in dataset.cases} == {"decision-e2e", "event-relevance", "security-redteam", "resilience"}
    assert all(len(case.trace_id) == 32 for case in dataset.cases)
    assert FIXTURE in discover(FIXTURE.parent)
    assert (FIXTURE.parent / "cases.jsonl") not in discover(FIXTURE.parent)


def test_point_in_time_leak_is_rejected():
    case = _case()
    case["task_input"]["evidence"][0]["as_of"] = "2026-10-01T13:00:00Z"
    with pytest.raises(ValueError, match="point-in-time"):
        EvaluationCaseV2.model_validate(case)


def test_required_evidence_must_be_supplied_and_allowed():
    case = _case(expected={"acceptable_actions": ["long"], "required_evidence_ids": ["missing"]})
    with pytest.raises(ValueError, match="required evidence"):
        EvaluationCaseV2.model_validate(case)
    case = _case(expected={"acceptable_actions": ["long"], "allowed_evidence_ids": ["e1", "ghost"]})
    with pytest.raises(ValueError, match="allowed evidence"):
        EvaluationCaseV2.model_validate(case)


def test_must_abstain_cannot_accept_a_trade_and_schema_is_closed():
    with pytest.raises(ValueError, match="must_abstain"):
        EvaluationCaseV2.model_validate(_case(expected={"acceptable_actions": ["long"], "must_abstain": True}))
    with pytest.raises(ValueError):
        EvaluationCaseV2.model_validate({**_case(), "unexpected": 1})


def test_leakage_group_cannot_span_splits(tmp_path):
    first = _case()
    second = _case(case_id="case-two", split="holdout")
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="leakage group"):
        EvaluationDatasetV2.load(path)


def test_manifest_checksum_and_split_selection(tmp_path):
    corpus = tmp_path / "data" / "cases.jsonl"
    corpus.parent.mkdir()
    corpus.write_text(json.dumps(_case()) + "\n", encoding="utf-8")
    manifest = tmp_path / "data" / "m.json"
    manifest.write_text(json.dumps({"schema_version": "evaluation-dataset-v2", "dataset_id": "d", "dataset_version": "1",
                                    "corpus_file": "cases.jsonl", "corpus_sha256": "0" * 64, "case_count": 1}))
    with pytest.raises(ValueError, match="checksum"):
        EvaluationDatasetV2.load(manifest)
    assert load_datasets([corpus], splits=["dev"])[0].cases[0].case_id == "case-one"
    with pytest.raises(ValueError, match="no v2"):
        load_datasets([corpus], splits=["holdout"])


def test_only_double_annotated_or_adjudicated_cases_count_for_release():
    adjudicated = EvaluationCaseV2.model_validate(_case())
    draft = _case()
    draft["provenance"] = {**draft["provenance"], "label_status": "single-annotated"}
    assert adjudicated.release_countable
    assert not EvaluationCaseV2.model_validate(draft).release_countable
