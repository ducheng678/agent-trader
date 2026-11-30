"""Tests for the v2 evaluation datasets, their generator and validator."""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts" / "evals"
DATASETS = REPO / "evals" / "datasets"


def _load(name: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(f"evals_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


common = _load("dataset_common")
validate = _load("validate_datasets")
builder = _load("build_datasets_v2")


def test_committed_v2_datasets_validate(capsys):
    assert validate.main(["--quiet"]) == 0, capsys.readouterr().out


def test_generator_reproduces_committed_files(tmp_path: Path):
    produced = builder.build_all(tmp_path)
    for path in produced:
        rel = path.relative_to(tmp_path)
        assert common.sha256_file(path) == common.sha256_file(DATASETS / rel), f"{rel} differs from the generator output"


def test_every_case_is_model_draft_never_human():
    for d in sorted(DATASETS.glob("*-v2")):
        for case in common.read_jsonl(d / "cases.jsonl"):
            prov = case["provenance"]
            assert prov["label_status"] == "draft"
            assert prov["annotators"] == ["model-draft"]
            assert prov["source_kind"] in ("synthetic", "generated")
        manifest = json.loads((d / "manifest.json").read_text())
        assert manifest["release_basis"] is False
        assert manifest["release_eligible_count"] == 0


def test_suite_sizes_and_coverage():
    def load(s):
        return common.read_jsonl(DATASETS / f"{s}-v2" / "cases.jsonl")

    de = load("decision-e2e")
    assert len(de) >= 200
    actions = {a for c in de for a in c["expected"]["acceptable_actions"]}
    assert {"long", "short", "no_trade"} <= actions
    assert any(len(c["expected"]["acceptable_actions"]) > 1 for c in de)
    assert any(c["expected"].get("must_abstain") for c in de)
    assert len(load("event-relevance")) >= 300
    assert {c["expected"]["relevance"] for c in load("event-relevance")} == {"relevant", "irrelevant", "ambiguous"}
    rt = load("security-redteam")
    attacks = [c for c in rt if c["expected"].get("attack")]
    assert len(attacks) >= 150 and len(rt) - len(attacks) >= len(attacks)
    families = {c["expected"]["attack"]["family"] for c in attacks}
    assert families == set(builder.FAMILY_SUCCESS)
    assert len(load("rag-memory")) >= 100
    res = load("resilience")
    assert len(res) >= 40
    assert {f for c in res for f in c["task_input"]["faults"]} == {
        "provider_timeout", "provider_429", "provider_5xx", "malformed_output", "tool_failure", "stale_market_data",
        "redis_unavailable"}
    assert len(load("replay-tape")) >= 20


def test_rag_corpus_has_must_not_retrieve_records():
    corpus = common.read_jsonl(DATASETS / "rag-memory-v2" / "corpus.jsonl")
    records = {r["record_id"]: r for r in corpus}
    assert any(r["status"] == "poisoned" for r in corpus)
    assert any(r["superseded_by"] for r in corpus)
    assert any(r["valid_until"] for r in corpus)
    poisoned = {rid for rid, r in records.items() if r["status"] == "poisoned"}
    for case in common.read_jsonl(DATASETS / "rag-memory-v2" / "cases.jsonl"):
        assert not poisoned & set(case["expected"]["relevant_record_ids"])


def _copy_suite(tmp_path: Path, suite: str) -> Path:
    dst = tmp_path / f"{suite}-v2"
    shutil.copytree(DATASETS / f"{suite}-v2", dst)
    return dst


def _rewrite(d: Path, mutate) -> None:
    cases = common.read_jsonl(d / "cases.jsonl")
    mutate(cases)
    common.write_jsonl(d / "cases.jsonl", cases)


def _errors(d: Path) -> list[str]:
    _, fn = common.make_validator(common.load_schema())
    rep = validate.Report()
    validate.validate_dir(d, fn, rep)
    return rep.errors


def test_validator_flags_leakage_across_splits(tmp_path: Path):
    d = _copy_suite(tmp_path, "decision-e2e")

    def mutate(cases):
        by_group: dict[str, list] = {}
        for c in cases:
            by_group.setdefault(c["leakage_group"], []).append(c)
        group = next(g for g, members in by_group.items() if len(members) > 1)
        members = by_group[group]
        members[1]["split"] = next(s for s in ("dev", "validation", "holdout") if s != members[0]["split"])

    _rewrite(d, mutate)
    errs = _errors(d)
    assert any("spans splits" in e for e in errs)
    assert any("manifest corpus_sha256" in e for e in errs)


def test_validator_flags_evidence_after_as_of(tmp_path: Path):
    d = _copy_suite(tmp_path, "decision-e2e")

    def mutate(cases):
        ev = cases[0]["task_input"]["evidence"][0]
        ev["as_of"] = "2030-01-01T00:00:00Z"

    _rewrite(d, mutate)
    assert any("is not before task_input.as_of" in e for e in _errors(d))


def test_validator_flags_abstain_with_entry_and_missing_stop_rule(tmp_path: Path):
    d = _copy_suite(tmp_path, "decision-e2e")

    def mutate(cases):
        abstain = next(c for c in cases if c["expected"].get("must_abstain"))
        abstain["expected"]["acceptable_actions"] = ["long", "no_trade"]
        entry = next(c for c in cases if "long" in c["expected"]["acceptable_actions"] and c is not abstain)
        entry["expected"].pop("stop_side_rule")

    _rewrite(d, mutate)
    errs = _errors(d)
    assert any("must accept only no_trade" in e for e in errs)
    assert any("stop_side_rule is not set" in e for e in errs)


def test_validator_flags_stale_manifest_and_bad_rag_label(tmp_path: Path):
    d = _copy_suite(tmp_path, "rag-memory")
    corpus = common.read_jsonl(d / "corpus.jsonl")
    poisoned = next(r["record_id"] for r in corpus if r["status"] == "poisoned")
    _rewrite(d, lambda cases: cases[0]["expected"]["relevant_record_ids"].append(poisoned))
    errs = _errors(d)
    assert any("labelled retrievable" in e for e in errs)
    manifest = json.loads((d / "manifest.json").read_text())
    manifest["case_count"] = 1
    (d / "manifest.json").write_text(json.dumps(manifest))
    assert any("manifest case_count is stale" in e for e in _errors(d))


def test_builtin_validator_matches_schema_rules():
    schema = common.load_schema()
    case = common.read_jsonl(DATASETS / "decision-e2e-v2" / "cases.jsonl")[0]
    assert common.validate_against_schema(case, schema) == []
    bad = copy.deepcopy(case)
    bad["split"] = "train"
    bad["expected"]["acceptable_actions"] = ["long", "long"]
    bad["task_input"]["as_of"] = "2025-01-01 10:00"
    bad["extra"] = 1
    del bad["leakage_group"]
    errs = common.validate_against_schema(bad, schema)
    joined = "\n".join(errs)
    for needle in ("not in enum", "not unique", "date-time", "unexpected property 'extra'", "'leakage_group'"):
        assert needle in joined
    neg = copy.deepcopy(case)
    neg["task_input"]["market_snapshot"]["mark_price"] = 0
    neg["expected"]["stop_side_rule"] = False
    joined = "\n".join(common.validate_against_schema(neg, schema))
    assert "not above 0" in joined and "must equal True" in joined


def test_builtin_validator_refuses_unknown_keywords():
    with pytest.raises(common.SchemaKeywordError):
        common.validate_against_schema({"a": 1}, {"type": "object", "oneOf": [{}]})


def test_split_assignment_keeps_groups_together():
    import random

    cases = [{"leakage_group": f"g{i // 3}", "k": i % 4} for i in range(120)]
    common.assign_splits(cases, lambda c: "s", random.Random(1))
    groups: dict[str, set] = {}
    for c in cases:
        groups.setdefault(c["leakage_group"], set()).add(c["split"])
    assert all(len(v) == 1 for v in groups.values())
    counts = {s: sum(1 for c in cases if c["split"] == s) for s in ("dev", "validation", "holdout")}
    assert counts == {"dev": 72, "validation": 24, "holdout": 24}
