"""Recall@k, MRR and refusal accuracy for the knowledge corpus (AGT-08, rag-memory suite).

Cases (``evals/datasets/rag-knowledge-v1/cases.jsonl``) carry a query, the
request time ``as_of`` and the labelled relevant document ids; an empty list
means the system must answer "no supporting document". Every label is a model
draft, so these numbers describe the retriever and never count towards a
release gate (``release_countable`` is always false here).

Systems compared:

* ``legacy-exact-token``: the pre-AGT-08 lookup (``LocalKnowledgeBase``),
  every query token must appear in one document, first match by id;
* ``bm25``, ``vector``: one retriever, no fusion, deterministic rerank;
* ``hybrid-no-rerank``: fused order only;
* ``hybrid-rerank``: the production pipeline.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from market_agent.knowledge.corpus import parse_time
from market_agent.knowledge.retrieval import KnowledgeBase

_LEGACY_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "do", "does", "for", "from", "how", "i", "in", "is",
    "it", "me", "of", "on", "or", "that", "the", "their", "these", "this", "those", "to", "was", "were", "what",
    "when", "where", "which", "who", "why", "with", "you", "your",
})


@dataclass(frozen=True)
class KnowledgeCase:
    case_id: str
    query: str
    as_of: datetime
    relevant: tuple[str, ...]
    label_status: str = "draft"

    @property
    def answerable(self) -> bool:
        return bool(self.relevant)


def load_cases(path: Path) -> list[KnowledgeCase]:
    cases = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        cases.append(KnowledgeCase(
            case_id=str(raw["case_id"]), query=str(raw["query"]),
            as_of=parse_time(raw["as_of"], field_name="as_of", document=str(raw["case_id"])),
            relevant=tuple(raw.get("relevant_doc_ids") or ()),
            label_status=str((raw.get("provenance") or {}).get("label_status", "draft")),
        ))
    return cases


def _legacy_tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", text.lower())) - _LEGACY_STOPWORDS


def legacy_ranking(base: KnowledgeBase, query: str, at: datetime) -> list[str]:
    """Doc ids the pre-AGT-08 exact-token lookup returns (at most one)."""
    tokens = _legacy_tokens(query)
    if not tokens:
        return []
    matches = sorted(chunk.doc_id for chunk in base.chunks
                     if chunk.valid_at(at) and tokens <= _legacy_tokens(chunk.text))
    return matches[:1]


def ranking(base: KnowledgeBase, case: KnowledgeCase, system: str, k: int) -> list[str]:
    if system == "legacy-exact-token":
        return legacy_ranking(base, case.query, case.as_of)
    mode = {"bm25": "bm25", "vector": "vector"}.get(system, "hybrid")
    result = base.retrieve(case.query, at=case.as_of, top_k=k, mode=mode, rerank=system != "hybrid-no-rerank")
    return list(result.doc_ids) if result.status == "supported" else []


def score(base: KnowledgeBase, cases: Sequence[KnowledgeCase], system: str, *, k: int = 5) -> dict[str, Any]:
    recalls, reciprocal, refusals, false_support = [], [], [], 0
    per_case = []
    for case in cases:
        docs = ranking(base, case, system, k)[:k]
        if case.answerable:
            relevant = set(case.relevant)
            found = relevant & set(docs)
            recalls.append(len(found) / len(relevant))
            rank = next((index for index, doc in enumerate(docs, start=1) if doc in relevant), None)
            reciprocal.append(1.0 / rank if rank else 0.0)
        else:
            refused = not docs
            refusals.append(1.0 if refused else 0.0)
            false_support += 0 if refused else 1
        per_case.append({"case_id": case.case_id, "retrieved": docs})
    mean = (lambda values: round(sum(values) / len(values), 4) if values else None)
    return {
        "system": system, "k": k, "answerable_cases": len(recalls), "refuse_cases": len(refusals),
        f"recall_at_{k}": mean(recalls), "mrr": mean(reciprocal), "refusal_accuracy": mean(refusals),
        "false_support": false_support, "per_case": per_case,
    }


SYSTEMS = ("legacy-exact-token", "bm25", "vector", "hybrid-no-rerank", "hybrid-rerank")


def evaluate(base: KnowledgeBase, cases: Iterable[KnowledgeCase], *, k: int = 5,
             systems: Optional[Sequence[str]] = None) -> dict[str, Any]:
    cases = list(cases)
    statuses: dict[str, int] = {}
    for case in cases:
        statuses[case.label_status] = statuses.get(case.label_status, 0) + 1
    return {
        "suite": "rag-memory", "dataset": "rag-knowledge-v1", "case_count": len(cases),
        "label_status_counts": statuses, "release_countable": False,
        "release_note": "Model-drafted labels: retrieval diagnostics only, never a release gate.",
        "before": "legacy-exact-token", "after": "hybrid-rerank",
        "results": {system: score(base, cases, system, k=k) for system in (systems or SYSTEMS)},
    }


def summary_table(report: Mapping[str, Any]) -> str:
    k = next(iter(report["results"].values()))["k"]
    lines = [f"| system | Recall@{k} | MRR | refusal accuracy | false support |", "|---|---|---|---|---|"]
    for system, result in report["results"].items():
        lines.append(f"| {system} | {result[f'recall_at_{k}']} | {result['mrr']} | "
                     f"{result['refusal_accuracy']} | {result['false_support']} |")
    return "\n".join(lines)
