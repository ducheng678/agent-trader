"""Review 5 (AGT-08): knowledge as_of is checked against git, availability is max(as_of, first commit)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

import pytest

from market_agent.knowledge import availability
from market_agent.knowledge.corpus import load_corpus
from market_agent.knowledge.retrieval import KnowledgeBase, _fingerprint

ROOT = Path(__file__).resolve().parents[2]


def _shallow() -> bool:
    try:
        out = subprocess.run(("git", "-C", str(ROOT), "rev-parse", "--is-shallow-repository"),
                             capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        return True
    return out != "false"


def _doc(doc_id: str, as_of: str, *, extra: str = "") -> str:
    return (f"---\nid: {doc_id}\ntitle: {doc_id} title\nas_of: {as_of}\nvalid_until: 2030-01-01T00:00:00Z\n"
            f"source: test\nowner: desk\nkind: playbook\ntags: [funding, squeeze]\n{extra}---\n\n"
            "Funding squeeze playbook body about perpetual funding rate spikes and squeezes.\n")


def _git(repo: Path, *args: str, when: str | None = None) -> None:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid"}
    if when:
        env.update(GIT_AUTHOR_DATE=when, GIT_COMMITTER_DATE=when)
    subprocess.run(("git", "-C", str(repo), *args), check=True, capture_output=True, env=env)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    corpus = tmp_path / "knowledge" / "playbooks"
    corpus.mkdir(parents=True)
    (corpus / "honest.md").write_text(_doc("honest", "2026-06-01T00:00:00Z"), encoding="utf-8")
    (corpus / "backdated.md").write_text(_doc("backdated", "2025-01-01T00:00:00Z"), encoding="utf-8")
    (corpus / "history.md").write_text(_doc("history", "2024-03-01T00:00:00Z",
                                            extra="historical: true\nhistorical_source: FOMC minutes 2024-03\n"),
                                       encoding="utf-8")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "docs", when="2026-06-01T12:00:00+00:00")
    return tmp_path


def test_backdated_as_of_fails_the_check_unless_historical(repo: Path) -> None:
    entries = availability.collect(repo / "knowledge", repo, availability.GitHistory(repo))
    found = availability.problems(entries)
    assert len(found) == 1 and found[0].startswith("backdated")
    by_id = {entry.doc_id: entry for entry in entries}
    assert by_id["honest"].first_commit_at == datetime(2026, 6, 1, 12, tzinfo=timezone.utc).timestamp()
    # historical without a source reference is refused too.
    path = repo / "knowledge" / "playbooks" / "history.md"
    path.write_text(_doc("history", "2024-03-01T00:00:00Z", extra="historical: true\n"), encoding="utf-8")
    found = availability.problems(availability.collect(repo / "knowledge", repo, availability.GitHistory(repo)))
    assert any("historical_source" in item for item in found)


def test_index_sets_availability_to_the_first_commit_for_point_in_time(repo: Path) -> None:
    index = availability.build_index(repo / "knowledge", repo)
    assert index["documents"]["backdated"]["available_at"] == "2026-06-01T12:00:00Z"
    assert index["documents"]["honest"]["available_at"] == "2026-06-01T12:00:00Z"
    (repo / "knowledge" / availability.INDEX_FILE).write_text(json.dumps(index), encoding="utf-8")
    assert availability.check_index(repo / "knowledge", repo) == []
    corpus = load_corpus(repo / "knowledge", repo_root=repo)
    base = KnowledgeBase(corpus)
    backdated = corpus.get("backdated")
    assert backdated.as_of.year == 2025 and backdated.effective_available_at.year == 2026
    query = "perpetual funding squeeze playbook"
    # A backtest in 2025 never sees the document, whatever its as_of claims.
    assert "backdated" not in base.retrieve(query, at=datetime(2025, 6, 1, tzinfo=timezone.utc)).doc_ids
    assert "backdated" in base.retrieve(query, at=datetime(2026, 7, 1, tzinfo=timezone.utc)).doc_ids
    # Editing the corpus without rebuilding the index is caught.
    (repo / "knowledge" / "playbooks" / "honest.md").write_text(_doc("honest", "2026-06-02T00:00:00Z"),
                                                                encoding="utf-8")
    assert any("stale" in item for item in availability.check_index(repo / "knowledge", repo))


def test_committed_corpus_passes_the_check() -> None:
    corpus = ROOT / "knowledge"
    # The index always matches the committed corpus (no git needed for this part).
    index = json.loads((corpus / availability.INDEX_FILE).read_text(encoding="utf-8"))
    assert index["corpus_sha256"] == availability.corpus_sha256(corpus)
    documents = load_corpus(corpus, include_examples=True).documents
    assert {document.doc_id for document in documents} <= set(index["documents"])
    if _shallow():
        pytest.skip("git history is shallow; scripts/knowledge/check_as_of.py --check needs fetch-depth: 0")
    history = availability.GitHistory(ROOT)
    assert availability.problems(availability.collect(corpus, ROOT, history)) == []
    assert availability.check_index(corpus, ROOT, history=history) == []


def test_fingerprint_does_not_stat_every_file(tmp_path: Path, monkeypatch) -> None:
    corpus = tmp_path / "knowledge"
    (corpus / "playbooks").mkdir(parents=True)
    for number in range(20):
        (corpus / "playbooks" / f"doc{number}.md").write_text(_doc(f"doc{number}", "2026-01-01T00:00:00Z"))
    seen: list[str] = []
    original = Path.stat

    def counting(self, *args, **kwargs):
        seen.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", counting)
    first = _fingerprint(corpus)
    assert not any(name.startswith("doc") for name in seen)
    monkeypatch.setattr(Path, "stat", original)
    assert _fingerprint(corpus) == first
    (corpus / "playbooks" / "new.md").write_text(_doc("new", "2026-01-01T00:00:00Z"))
    os.utime(corpus / "playbooks", ns=(1, 2))
    assert _fingerprint(corpus) != first
