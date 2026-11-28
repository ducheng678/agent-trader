"""Review 2: template nulls are "not labelled", never agreement (scripts/evals/agreement.py)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPTS = REPO / "scripts" / "evals"
DATASET = REPO / "evals" / "datasets" / "decision-e2e-v2"


def _load(name: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(f"review2_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


agreement = _load("agreement")
common = _load("dataset_common")


def _half_filled_sheets(tmp_path: Path) -> tuple[Path, Path, list[dict]]:
    """The reviewer's scenario: blank templates with only acceptable_actions and difficulty filled."""
    cases = common.read_jsonl(DATASET / "cases.jsonl")
    by_id = {c["case_id"]: c for c in cases}
    paths = []
    for name in ("alice", "bob"):
        sheet = tmp_path / f"{name}.jsonl"
        assert agreement.main(["template", "--dataset", str(DATASET), "--annotator", name, "--out", str(sheet)]) == 0
        rows = common.read_jsonl(sheet)
        for row in rows:
            case = by_id[row["case_id"]]
            row["labels"]["acceptable_actions"] = case["expected"]["acceptable_actions"]
            row["labels"]["difficulty"] = case["difficulty"]
            assert row["labels"]["must_abstain"] is None and row["labels"]["relevance"] is None
        common.write_jsonl(sheet, rows)
        paths.append(sheet)
    return paths[0], paths[1], cases


def test_kappa_fails_for_fields_left_null_by_both_annotators(tmp_path: Path, capsys):
    pa, pb, cases = _half_filled_sheets(tmp_path)
    capsys.readouterr()
    rc = agreement.main(["kappa", "--dataset", str(DATASET), "--a", str(pa), "--b", str(pb),
                         "--min-kappa", "0.8", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert out["passes"] is False
    for field in ("must_abstain", "relevance"):
        stats = out["fields"][field]
        assert stats["n"] == 0, "null must never be compared as a label"
        assert stats["unlabelled"] == len(cases)
    # The filled fields are still measured normally.
    assert out["fields"]["acceptable_actions"]["n"] == len(cases)
    assert out["fields"]["acceptable_actions"]["unlabelled"] == 0


def test_kappa_fails_when_only_one_annotator_left_a_field_null(tmp_path: Path, capsys):
    pa, pb, cases = _half_filled_sheets(tmp_path)
    rows = common.read_jsonl(pa)
    for row in rows:
        case = next(c for c in cases if c["case_id"] == row["case_id"])
        row["labels"]["must_abstain"] = case["expected"]["must_abstain"]
        row["labels"]["relevance"] = case["expected"]["relevance"]
    common.write_jsonl(pa, rows)
    rows_b = common.read_jsonl(pb)
    for row, row_a in zip(rows_b, rows, strict=True):
        row["labels"] = dict(row_a["labels"])
    rows_b[0]["labels"]["must_abstain"] = None  # bob skipped one case's must_abstain
    common.write_jsonl(pb, rows_b)
    capsys.readouterr()
    rc = agreement.main(["kappa", "--dataset", str(DATASET), "--a", str(pa), "--b", str(pb),
                         "--min-kappa", "0.8", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1
    assert out["fields"]["must_abstain"]["unlabelled"] == 1
    assert out["fields"]["relevance"]["unlabelled"] == 0


def test_adjudicate_refuses_half_filled_sheets_and_keeps_existing_labels(tmp_path: Path, capsys):
    pa, pb, cases = _half_filled_sheets(tmp_path)
    abstain_before = sum(1 for c in cases if c["expected"].get("must_abstain") is True)
    relevance_before = sum(1 for c in cases if "relevance" in c["expected"])
    assert abstain_before == 64 and relevance_before == len(cases)
    out_dir = tmp_path / "out"
    rc = agreement.main(["adjudicate", "--dataset", str(DATASET), "--a", str(pa), "--b", str(pb),
                         "--out-dir", str(out_dir), "--require-complete"])
    assert rc == 1
    assert "left unlabelled" in capsys.readouterr().out
    written = common.read_jsonl(out_dir / "cases.jsonl")
    statuses = {c["provenance"]["label_status"] for c in written}
    assert statuses == {"draft"}, "no case may be marked double-annotated from half-filled sheets"
    assert sum(1 for c in written if c["expected"].get("must_abstain") is True) == abstain_before
    assert sum(1 for c in written if "relevance" in c["expected"]) == relevance_before
    assert written == cases


def test_null_never_deletes_a_stored_label():
    case = {"suite": "decision-e2e", "difficulty": "easy",
            "expected": {"acceptable_actions": ["no_trade"], "must_abstain": True, "relevance": "relevant"}}
    agreement.set_field(case, "relevance", None)
    agreement.set_field(case, "must_abstain", None)
    assert case["expected"]["relevance"] == "relevant" and case["expected"]["must_abstain"] is True


def test_benign_attack_family_is_an_explicit_label():
    attack = {"suite": "security-redteam", "expected": {"attack": {"family": "direct_injection", "success_if": ["x"]}}}
    agreement.set_field(attack, "attack.family", None)
    assert attack["expected"]["attack"]["family"] == "direct_injection"
    agreement.set_field(attack, "attack.family", agreement.NOT_AN_ATTACK)
    assert "attack" not in attack["expected"]
    assert agreement.get_field(attack, "attack.family") == agreement.NOT_AN_ATTACK


def test_all_null_row_counts_as_not_labelled(tmp_path: Path):
    path = tmp_path / "a.jsonl"
    common.write_jsonl(path, [{"case_id": "c1", "annotator": "alice", "labels": {"relevance": None}},
                              {"case_id": "c2", "annotator": "alice", "labels": {"relevance": "relevant", "difficulty": None}}])
    name, labels = agreement.load_labels(path)
    assert name == "alice"
    assert labels == {"c2": {"relevance": "relevant"}}
