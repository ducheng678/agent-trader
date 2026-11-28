"""Tests for scripts/evals/agreement.py (Cohen's kappa and adjudication)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts" / "evals"


def _load(name: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(f"evals_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


agreement = _load("agreement")
common = _load("dataset_common")


def _ratings(pairs: dict[tuple[str, str], int]) -> tuple[list[str], list[str]]:
    a: list[str] = []
    b: list[str] = []
    for (x, y), n in pairs.items():
        a += [x] * n
        b += [y] * n
    return a, b


def test_kappa_textbook_example_point_four():
    # 50 items: yes/yes 20, yes/no 5, no/yes 10, no/no 15 -> po 0.70, pe 0.50, kappa 0.40.
    a, b = _ratings({("yes", "yes"): 20, ("yes", "no"): 5, ("no", "yes"): 10, ("no", "no"): 15})
    out = agreement.cohen_kappa(a, b)
    assert out["n"] == 50
    assert out["observed"] == pytest.approx(0.70)
    assert out["expected"] == pytest.approx(0.50)
    assert out["kappa"] == pytest.approx(0.40)


def test_kappa_second_textbook_example():
    # 100 items: 45/15/25/15 -> po 0.60, pe 0.54, kappa 0.1304.
    a, b = _ratings({("yes", "yes"): 45, ("yes", "no"): 15, ("no", "yes"): 25, ("no", "no"): 15})
    out = agreement.cohen_kappa(a, b)
    assert out["expected"] == pytest.approx(0.54)
    assert out["kappa"] == pytest.approx(0.06 / 0.46)


def test_kappa_three_categories():
    # Diagonal 10/10/10 with 10 off-diagonal: po 0.75; marginals A (15,15,10), B (12,13,15).
    a, b = _ratings({("r", "r"): 10, ("i", "i"): 10, ("a", "a"): 10, ("r", "i"): 3, ("r", "a"): 2,
                     ("i", "a"): 3, ("i", "r"): 2})
    out = agreement.cohen_kappa(a, b)
    pe = (15 * 12 + 15 * 13 + 10 * 15) / 40**2
    assert out["observed"] == pytest.approx(0.75)
    assert out["expected"] == pytest.approx(pe)
    assert out["kappa"] == pytest.approx((0.75 - pe) / (1 - pe))


def test_kappa_perfect_systematic_disagreement_and_degenerate():
    assert agreement.cohen_kappa(["x", "y"] * 5, ["x", "y"] * 5)["kappa"] == pytest.approx(1.0)
    assert agreement.cohen_kappa(["x", "y"] * 5, ["y", "x"] * 5)["kappa"] == pytest.approx(-1.0)
    # One category used by both throughout: chance agreement is 1, kappa reported as 1.0 when all agree.
    assert agreement.cohen_kappa(["no_trade"] * 4, ["no_trade"] * 4)["kappa"] == 1.0
    with pytest.raises(ValueError):
        agreement.cohen_kappa(["a"], ["a", "b"])


def test_set_labels_are_order_insensitive():
    la = {"c1": {"acceptable_actions": ["no_trade", "long"]}, "c2": {"acceptable_actions": ["short"]}}
    lb = {"c1": {"acceptable_actions": ["long", "no_trade"]}, "c2": {"acceptable_actions": ["short", "no_trade"]}}
    res = agreement.agreement(la, lb, ["acceptable_actions"])
    stats = res["fields"]["acceptable_actions"]
    assert stats["disagreements"] == 1
    assert stats["mean_jaccard"] == pytest.approx((1.0 + 0.5) / 2)
    assert res["disagreements"] == [{"case_id": "c2", "field": "acceptable_actions", "a": ["short"], "b": ["short", "no_trade"]}]
    # Membership over {long, short, no_trade} x 2 cases: 5 of 6 agree.
    assert 0 < stats["membership_kappa"] < 1


def _mini_dataset(tmp_path: Path) -> Path:
    src = REPO / "evals" / "datasets" / "decision-e2e-v2" / "cases.jsonl"
    cases = common.read_jsonl(src)[:6]
    d = tmp_path / "decision-e2e-v2"
    common.write_jsonl(d / "cases.jsonl", cases)
    return d


def _write_labels(path: Path, annotator: str, labels: dict[str, dict]) -> Path:
    common.write_jsonl(path, [{"case_id": cid, "annotator": annotator, "labels": lab} for cid, lab in labels.items()])
    return path


def test_kappa_cli_and_adjudication_flow(tmp_path: Path, capsys):
    d = _mini_dataset(tmp_path)
    cases = common.read_jsonl(d / "cases.jsonl")
    ids = [c["case_id"] for c in cases]
    base = {cid: {"acceptable_actions": c["expected"]["acceptable_actions"], "must_abstain": c["expected"]["must_abstain"],
                  "relevance": c["expected"]["relevance"], "difficulty": c["difficulty"]} for cid, c in zip(ids, cases, strict=True)}
    alice = {cid: dict(v) for cid, v in base.items()}
    bob = {cid: dict(v) for cid, v in base.items()}
    bob[ids[0]]["acceptable_actions"] = ["long", "short", "no_trade"]  # disputed, adjudicated below
    bob[ids[1]]["relevance"] = "ambiguous"  # disputed, left unresolved
    del bob[ids[5]]  # only alice labelled this one
    pa = _write_labels(tmp_path / "alice.jsonl", "alice", alice)
    pb = _write_labels(tmp_path / "bob.jsonl", "bob", bob)
    dis = tmp_path / "dis.jsonl"

    rc = agreement.main(["kappa", "--dataset", str(d), "--a", str(pa), "--b", str(pb), "--min-kappa", "0.8",
                         "--disagreements", str(dis), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["cases_both"] == 5 and out["only_a"] == [ids[5]]
    assert out["fields"]["must_abstain"]["kappa"] == pytest.approx(1.0)
    assert out["fields"]["acceptable_actions"]["disagreements"] == 1
    assert {(r["case_id"], r["field"]) for r in common.read_jsonl(dis)} == {(ids[0], "acceptable_actions"), (ids[1], "relevance")}
    assert rc == (0 if out["passes"] else 1)

    expert = _write_labels(tmp_path / "expert.jsonl", "carol", {ids[0]: {"acceptable_actions": ["long", "no_trade"]}})
    out_dir = tmp_path / "adjudicated"
    rc = agreement.main(["adjudicate", "--dataset", str(d), "--a", str(pa), "--b", str(pb), "--adjudication", str(expert),
                         "--out-dir", str(out_dir), "--update-manifest", "--require-complete"])
    assert rc == 1  # ids[1] unresolved
    adjudicated = {c["case_id"]: c for c in common.read_jsonl(out_dir / "cases.jsonl")}
    assert adjudicated[ids[0]]["provenance"]["label_status"] == "adjudicated"
    assert adjudicated[ids[0]]["provenance"]["annotators"] == ["alice", "bob", "carol"]
    assert adjudicated[ids[0]]["expected"]["acceptable_actions"] == ["long", "no_trade"]
    assert adjudicated[ids[0]]["expected"]["stop_side_rule"] is True
    assert adjudicated[ids[1]]["provenance"]["label_status"] == "draft"
    for cid in ids[2:5]:
        assert adjudicated[cid]["provenance"]["label_status"] == "double-annotated"
        assert adjudicated[cid]["provenance"]["annotators"] == ["alice", "bob"]
    assert adjudicated[ids[5]]["provenance"]["label_status"] == "single-annotated"
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["release_eligible_count"] == 4
    assert manifest["release_basis"] is False
    assert manifest["corpus_sha256"] == common.sha256_file(out_dir / "cases.jsonl")
    schema = common.load_schema()
    for case in adjudicated.values():
        assert common.validate_against_schema(case, schema) == []


def test_model_annotator_is_refused(tmp_path: Path):
    d = _mini_dataset(tmp_path)
    cid = common.read_jsonl(d / "cases.jsonl")[0]["case_id"]
    pa = _write_labels(tmp_path / "a.jsonl", "model-draft", {cid: {"relevance": "relevant"}})
    pb = _write_labels(tmp_path / "b.jsonl", "bob", {cid: {"relevance": "relevant"}})
    with pytest.raises(SystemExit):
        agreement.main(["kappa", "--dataset", str(d), "--a", str(pa), "--b", str(pb)])


def test_template_is_blind(tmp_path: Path):
    d = _mini_dataset(tmp_path)
    out = tmp_path / "sheet.jsonl"
    assert agreement.main(["template", "--dataset", str(d), "--annotator", "alice", "--out", str(out)]) == 0
    rows = common.read_jsonl(out)
    assert len(rows) == 6
    assert all(v is None for r in rows for v in r["labels"].values())
