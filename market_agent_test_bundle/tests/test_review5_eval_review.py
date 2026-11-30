"""Review 5 (M7): review labels come from authenticated, distinct registered reviewers; holdout needs adjudication."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import pytest

from market_agent.evaluation.online import reviewers as reviewers_module
from market_agent.evaluation.online.__main__ import main as online_main
from market_agent.evaluation.online.review import ReviewQueue, export_cases
from market_agent.evaluation.online.reviewers import ReviewerAuthError, ReviewerRegistry, authenticate

ROOT = Path(__file__).resolve().parents[2]
WEEK = "2026-W48"
TOKENS = {"alice": "alice-token-" + "a" * 32, "bob": "bob-token-" + "b" * 32, "carol": "carol-token-" + "c" * 32}


def _document() -> dict:
    return {"schema_version": "reviewer-registry-v1", "reviewers": [
        {"reviewer_id": name, "name": f"{name.title()} Example", "github": f"{name}-gh", "os_users": [name],
         "token_sha256": [sha256(TOKENS[name].encode()).hexdigest()]} for name in ("alice", "bob", "carol")]}


REGISTRY = ReviewerRegistry.from_document(_document())


def _item(item_id: str = "item-1") -> dict:
    return {"item_id": item_id, "week": WEEK, "categories": ["disagreement"], "workflow_id": f"wf-{item_id}",
            "trace_id": f"trace-{item_id}", "symbol": "BTC", "created_at": 1795700000.0,
            "payload": {"governed": {"action": "no_trade", "no_trade_reason": "no_edge"},
                        "legacy": {"action": "long"}, "mark_at_decision": 100.0, "moves": {"24h": 0.01}}}


@pytest.fixture()
def queue(tmp_path: Path):
    queue = ReviewQueue(tmp_path / "queue.sqlite3", registry=REGISTRY)
    queue.add([_item("item-1"), _item("item-2")], now=1795700000.0)
    yield queue
    queue.close()


def _cases(directory: Path) -> list[dict]:
    path = directory / "decision-e2e-recorded" / "cases.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def test_registry_refuses_one_person_twice_and_shared_accounts() -> None:
    duplicate = _document()
    duplicate["reviewers"][1]["name"] = "Alice Example"  # bob's entry is alice again
    with pytest.raises(ValueError, match="distinct person"):
        ReviewerRegistry.from_document(duplicate)
    shared = _document()
    shared["reviewers"][0]["os_users"] = ["root"]
    with pytest.raises(ValueError, match="shared"):
        ReviewerRegistry.from_document(shared)
    same_account = _document()
    same_account["reviewers"][1]["os_users"] = ["alice"]
    with pytest.raises(ValueError, match="os_user"):
        ReviewerRegistry.from_document(same_account)


def test_committed_registry_is_valid_and_code_owned() -> None:
    registry = ReviewerRegistry.load(ROOT / "evals" / "reviewers.json")
    assert registry.digest
    owners = (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    assert any(line.split()[:1] == ["/evals/reviewers.json"] for line in owners.splitlines())


def test_unregistered_reviewer_cannot_label(queue: ReviewQueue) -> None:
    with pytest.raises(ReviewerAuthError):
        queue.label("item-1", reviewer="mallory", label="correct")


def test_authentication_uses_token_or_effective_os_user(tmp_path: Path, monkeypatch) -> None:
    token = tmp_path / "token"
    token.write_text(TOKENS["bob"])
    assert authenticate(REGISTRY, token_file=token) == "bob"
    token.write_text("x" * 40)
    with pytest.raises(ReviewerAuthError):
        authenticate(REGISTRY, token_file=token)
    assert authenticate(REGISTRY, os_user="carol") == "carol"
    with pytest.raises(ReviewerAuthError):
        authenticate(REGISTRY, os_user="root")
    # $USER / $LOGNAME do not choose the identity: the effective UID does.
    monkeypatch.setenv("USER", "alice")
    monkeypatch.setenv("LOGNAME", "alice")
    monkeypatch.setattr(reviewers_module, "effective_os_user", lambda: "nobody-mapped")
    with pytest.raises(ReviewerAuthError):
        authenticate(REGISTRY)


def test_one_reviewer_labelling_twice_stays_single_annotated(queue: ReviewQueue, tmp_path: Path) -> None:
    queue.label("item-1", reviewer="alice", label="correct")
    queue.label("item-1", reviewer="alice", label="correct", note="again")
    export_cases(queue, tmp_path / "cases", now=1795700000.0)
    case = next(case for case in _cases(tmp_path / "cases") if case["provenance"]["reference"] == "convergence:wf-item-1")
    assert case["provenance"]["label_status"] == "single-annotated"
    assert case["provenance"]["annotators"] == ["alice"]


def test_labels_from_reviewers_dropped_from_the_registry_do_not_count(queue: ReviewQueue, tmp_path: Path) -> None:
    queue.label("item-1", reviewer="alice", label="correct")
    queue.label("item-1", reviewer="bob", label="correct")
    reduced = _document()
    reduced["reviewers"] = [entry for entry in reduced["reviewers"] if entry["reviewer_id"] != "bob"]
    queue._registry = ReviewerRegistry.from_document(reduced)
    export_cases(queue, tmp_path / "cases", now=1795700000.0)
    case = _cases(tmp_path / "cases")[0]
    assert case["provenance"]["label_status"] == "single-annotated"


def test_holdout_export_requires_adjudication(queue: ReviewQueue, tmp_path: Path) -> None:
    queue.label("item-1", reviewer="alice", label="correct")
    queue.label("item-1", reviewer="bob", label="correct")
    result = export_cases(queue, tmp_path / "holdout", split="holdout", now=1795700000.0)
    assert result["exported"] == 0 and result["skipped"] == {"holdout_requires_adjudication": 1}
    with pytest.raises(ValueError, match="annotators"):
        queue.adjudicate("item-1", adjudicator="alice", expected_actions=["no_trade"])
    with pytest.raises(ValueError, match="two registered"):
        queue.adjudicate("item-2", adjudicator="carol", expected_actions=["no_trade"])
    queue.adjudicate("item-1", adjudicator="carol", expected_actions=["no_trade"], note="confirmed")
    result = export_cases(queue, tmp_path / "holdout", split="holdout", now=1795700000.0)
    assert result["exported"] == 1
    case = _cases(tmp_path / "holdout")[0]
    assert case["split"] == "holdout" and case["provenance"]["label_status"] == "adjudicated"
    assert case["provenance"]["annotators"] == ["alice", "bob", "carol"]


def test_three_agreeing_registered_reviewers_adjudicate(queue: ReviewQueue, tmp_path: Path) -> None:
    for name in ("alice", "bob", "carol"):
        queue.label("item-1", reviewer=name, label="correct")
    result = export_cases(queue, tmp_path / "holdout", split="holdout", now=1795700000.0)
    assert result["exported"] == 1 and _cases(tmp_path / "holdout")[0]["provenance"]["label_status"] == "adjudicated"


def test_labels_are_immutable_and_relabel_invalidates_the_export(queue: ReviewQueue, tmp_path: Path) -> None:
    queue.label("item-1", reviewer="alice", label="correct")
    queue.label("item-1", reviewer="bob", label="correct")
    first = export_cases(queue, tmp_path / "cases", now=1795700000.0)
    old_id = _cases(tmp_path / "cases")[0]["case_id"]
    assert first["exported"] == 1 and queue.get("item-1")["status"] == "exported"
    with sqlite3.connect(queue.path) as connection, pytest.raises(sqlite3.DatabaseError, match="immutable"):
        connection.execute("UPDATE review_label_revisions SET label = 'incorrect'")
    with sqlite3.connect(queue.path) as connection, pytest.raises(sqlite3.DatabaseError, match="immutable"):
        connection.execute("DELETE FROM review_label_revisions")
    assert queue.label("item-1", reviewer="bob", label="incorrect", expected_actions=["long"]) == 2
    item = queue.get("item-1")
    assert item["status"] == "labelled" and item["exported_case_id"] == ""
    assert [record["case_id"] for record in queue.invalidations()] == [old_id]
    second = export_cases(queue, tmp_path / "cases", now=1795700000.0)
    assert old_id in second["invalidated"]
    assert json.loads((tmp_path / "cases" / "invalidated.json").read_text())[0]["case_id"] == old_id
    assert second["skipped"] == {"reviewers_disagree": 1}
    queue.label("item-1", reviewer="bob", label="correct")
    export_cases(queue, tmp_path / "cases", now=1795700000.0)
    new_id = _cases(tmp_path / "cases")[0]["case_id"]
    assert new_id != old_id and new_id.endswith("-r4")


def test_legacy_mutable_label_table_is_migrated(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE review_labels (item_id TEXT NOT NULL, reviewer TEXT NOT NULL, label TEXT NOT NULL, "
            "note TEXT NOT NULL, expected_actions TEXT NOT NULL, relevance TEXT NOT NULL, labelled_at REAL NOT NULL, "
            "PRIMARY KEY (item_id, reviewer))")
        connection.execute("INSERT INTO review_labels VALUES ('item-1', 'alice', 'correct', '', '[]', '', 1.0)")
    queue = ReviewQueue(path, registry=REGISTRY)
    try:
        queue.add([_item("item-1")], now=1.0)
        assert [label["reviewer"] for label in queue.get("item-1")["labels"]] == ["alice"]
    finally:
        queue.close()


def test_cli_takes_the_reviewer_from_authentication(tmp_path: Path, monkeypatch, capsys) -> None:
    registry_file = tmp_path / "reviewers.json"
    registry_file.write_text(json.dumps(_document()))
    monkeypatch.setattr(reviewers_module, "DEFAULT_REGISTRY", registry_file)
    out = tmp_path / "online"
    queue = ReviewQueue(out / "review_queue.sqlite3", registry=REGISTRY)
    queue.add([_item("item-1")], now=1795700000.0)
    queue.close()
    token = tmp_path / "alice.token"
    token.write_text(TOKENS["alice"])
    base = ["--out-dir", str(out), "review"]
    # Claiming another identity than the token's is refused.
    assert online_main([*base, "label", "item-1", "--label", "correct", "--token-file", str(token),
                        "--reviewer", "bob"]) == 2
    # Without a token the OS user (root here, a shared account) is refused.
    monkeypatch.setattr(reviewers_module, "effective_os_user", lambda: "root")
    assert online_main([*base, "label", "item-1", "--label", "correct"]) == 2
    assert online_main([*base, "label", "item-1", "--label", "correct", "--token-file", str(token)]) == 0
    assert "by alice" in capsys.readouterr().out
    assert online_main([*base, "export", "--split", "holdout"]) == 0
    assert json.loads(capsys.readouterr().out)["skipped"] == {"holdout_requires_adjudication": 1}
