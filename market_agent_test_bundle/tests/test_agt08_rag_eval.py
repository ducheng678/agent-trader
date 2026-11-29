"""AGT-08: rag-memory evaluation of the knowledge corpus (Recall@k, MRR, refusal)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from market_agent.knowledge import KnowledgeBase, load_corpus
from market_agent.knowledge.evaluation import evaluate, load_cases

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "evals" / "datasets" / "rag-knowledge-v1"


def test_dataset_manifest_matches_and_labels_are_never_release_countable():
    manifest = json.loads((DATASET / "manifest.json").read_text(encoding="utf-8"))
    cases_path = DATASET / "cases.jsonl"
    assert hashlib.sha256(cases_path.read_bytes()).hexdigest() == manifest["corpus_sha256"]
    rows = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == manifest["case_count"]
    assert all(row["provenance"]["label_status"] == "draft" for row in rows)
    assert manifest["release_basis"] is False and manifest["release_eligible_count"] == 0
    corpus = load_corpus(include_examples=True)
    known = {document.doc_id for document in corpus.documents}
    assert {doc for row in rows for doc in row["relevant_doc_ids"]} <= known


def test_hybrid_rerank_meets_floors_and_beats_the_exact_token_baseline():
    manifest = json.loads((DATASET / "manifest.json").read_text(encoding="utf-8"))
    base = KnowledgeBase(load_corpus(include_examples=True))
    report = evaluate(base, load_cases(DATASET / "cases.jsonl"), k=5)
    assert report["release_countable"] is False
    after, before = report["results"]["hybrid-rerank"], report["results"]["legacy-exact-token"]
    for metric, floor in manifest["floors"].items():
        assert after[metric] >= floor, metric
    assert after["recall_at_5"] > before["recall_at_5"] and after["mrr"] > before["mrr"]
    assert after["false_support"] == 0
