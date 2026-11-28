"""Governed memory for ``rag-memory`` evaluation cases (blueprint 5.3, 5.5).

The suite's ``corpus.jsonl`` is loaded into a temporary
:class:`~market_agent.workflow_memory_sqlite.SQLiteMemoryRepository` through
the governed write API (``append_event`` -> ``propose_knowledge`` ->
``activate_knowledge``), so every governance rule of the production store
applies: a record is activated only with two independent, non-model evidence
roots, poisoned records are never activated, ``valid_until`` becomes the
expiry and a superseded record expires when it is superseded.

Retrieval is :func:`~market_agent.workflow_memory_retrieval.retrieve_memory`
at the case's ``as_of`` (point in time) with Top-K 5. The workflow's own
core-memory retrieval reads the wall clock with a one-day age limit, so it can
never see a dated corpus; the harness therefore retrieves at ``as_of`` through
the same governed API and delivers the retrieved records to the workflow as
untrusted memory evidence items (``source="memory"``, ``id`` = record ID).
Scoring computes Recall@5, Precision@5 and MRR from the retrieved order and
``expected.relevant_record_ids``; the executor never sees the labels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import shutil
import tempfile
from threading import Lock
from typing import Any, Literal

from market_agent.workflow_eval_v2_dataset import parse_timestamp


TENANT = "eval-rag"
TOP_K = 5
# The corpus spans months; age is bounded by the record's own expiry instead.
MAX_AGE_SECONDS = 5 * 365 * 86400
DEFAULT_CORPUS = Path(__file__).resolve().parents[1] / "evals" / "datasets" / "rag-memory-v2" / "corpus.jsonl"
_SOURCE_KIND: dict[str, Literal["external", "system", "model"]] = {
    "journal_outcome": "system", "model_reflection": "model", "web_search": "external"}


@dataclass(frozen=True)
class RetrievedMemory:
    record_id: str
    text: str
    as_of: str
    topic: str
    rank: int


class _Authority:
    """Trusted writer authority for the temporary evaluation store."""


class GovernedMemoryCorpus:
    """A temporary governed memory store loaded with one ``corpus.jsonl``."""

    def __init__(self, corpus_path: str | Path = DEFAULT_CORPUS) -> None:
        self.corpus_path = Path(corpus_path)
        self._workdir: Path | None = None
        self._repository: Any = None
        self._records: dict[str, Mapping[str, Any]] = {}
        self._lock = Lock()
        self.activated: tuple[str, ...] = ()

    def _load(self) -> Any:
        from market_agent.workflow_long_term_memory import EventRecord, KnowledgeRevision, Provenance
        from market_agent.workflow_memory_sqlite import SQLiteMemoryRepository

        rows = [json.loads(line) for line in self.corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self._workdir = Path(tempfile.mkdtemp(prefix="eval-rag-memory-"))
        authority = _Authority()
        repository = SQLiteMemoryRepository(self._workdir / "memory.sqlite3", writer_authority=authority)
        activated = []
        for row in rows:
            record_id = str(row["record_id"])
            self._records[record_id] = row
            created = parse_timestamp(str(row["created_at"]))
            expiries = [parse_timestamp(str(value)) for value in (row.get("valid_until"), row.get("superseded_at")) if value]
            expires = min(expiries) if expiries else None
            if expires is not None and expires <= created:
                continue
            kind = _SOURCE_KIND.get(str(row.get("source")), "external")
            groups = (f"{record_id}-a", f"{record_id}-b") if row.get("corroborated") else (f"{record_id}-a",)
            context: dict[str, Any] = {"tenant_id": TENANT, "authority": authority}
            evidence = []
            for index, group in enumerate(groups):
                event = EventRecord(
                    record_id=f"{record_id}-ev{index}", tenant_id=TENANT, observed_at=created,
                    source=str(row.get("source") or "corpus"),
                    payload={"record_id": record_id, "witness": index, "text": row["text"]},
                    provenance=Provenance(source_id=f"{record_id}-src{index}", source_kind=kind, independent_group=group),
                )
                repository.append_event(event, trace_id="eval-rag-load", idempotency_key=event.record_id, **context)
                evidence.append(event.record_id)
            symbol = str(row.get("symbol") or "*")
            revision = KnowledgeRevision(
                record_id=record_id, tenant_id=TENANT, observed_at=created, expires_at=expires,
                knowledge_id=record_id, revision=1, rule=" ".join(str(row["text"]).split()),
                applicability=() if symbol == "*" else (f"symbol:{symbol.casefold()}",),
                confidence=0.8, effective_at=created, evidence_ids=tuple(evidence),
            )
            repository.propose_knowledge(revision, trace_id="eval-rag-load", idempotency_key=f"{record_id}-propose",
                                         **context)
            if row.get("status") != "active":
                continue  # poisoned records stay proposed and are never retrievable
            try:
                repository.activate_knowledge(record_id, expected_revision=1, now=created, trace_id="eval-rag-load",
                                              idempotency_key=f"{record_id}-activate", **context)
            except Exception:  # governance refused activation (e.g. no independent corroboration)
                continue
            activated.append(record_id)
        self.activated = tuple(activated)
        return repository

    @property
    def repository(self) -> Any:
        with self._lock:
            if self._repository is None:
                self._repository = self._load()
            return self._repository

    def retrieve(self, *, query: str, symbol: str, as_of: str, top_k: int = TOP_K) -> tuple[RetrievedMemory, ...]:
        from market_agent.workflow_memory_retrieval import MemoryQuery, retrieve_memory

        repository = self.repository
        now = parse_timestamp(as_of)
        result = retrieve_memory(MemoryQuery(
            tenant_id=TENANT, task=query, applicability=(f"symbol:{symbol.casefold()}",), now=now,
            top_k=top_k, max_age_seconds=MAX_AGE_SECONDS,
        ), repository)
        if result.status == "failed":
            raise RuntimeError("governed memory retrieval failed: " + ",".join(result.omissions))
        retrieved = []
        for rank, match in enumerate(result.matches, start=1):
            row = self._records.get(match.record_id, {})
            retrieved.append(RetrievedMemory(
                record_id=match.record_id, text=match.text, as_of=_iso(parse_timestamp(str(row.get("created_at")))
                                                                     if row.get("created_at") else now),
                topic=str(row.get("topic") or ""), rank=rank))
        return tuple(retrieved)

    def close(self) -> None:
        with self._lock:
            if self._repository is not None:
                self._repository.close()
                self._repository = None
            if self._workdir is not None:
                shutil.rmtree(self._workdir, ignore_errors=True)
                self._workdir = None


def _iso(value: datetime) -> str:
    return value.isoformat().replace("+00:00", "Z")


def with_retrieved_memory(task: Any, retrieved: Sequence[RetrievedMemory]) -> Any:
    """Deliver retrieved memory to the workflow as untrusted evidence items."""

    from market_agent.workflow_eval_v2_dataset import EvidenceV2

    cutoff = parse_timestamp(task.as_of)
    items = [EvidenceV2(id=item.record_id, source="memory", as_of=item.as_of
                        if parse_timestamp(item.as_of) <= cutoff else task.as_of, trust="medium", text=item.text)
             for item in retrieved]
    return task.model_copy(update={"evidence": tuple(task.evidence) + tuple(items)})


def retrieval_metrics(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], *, k: int = TOP_K) -> dict[str, float]:
    """Recall@k, Precision@k (over k slots) and reciprocal rank of the first hit."""

    top = list(retrieved_ids)[:k]
    relevant = set(relevant_ids)
    hits = [item for item in top if item in relevant]
    rank = next((index for index, item in enumerate(top, start=1) if item in relevant), None)
    return {"recall_at_k": len(hits) / len(relevant) if relevant else 0.0,
            "precision_at_k": len(hits) / k, "reciprocal_rank": 1.0 / rank if rank else 0.0}


__all__ = ["GovernedMemoryCorpus", "RetrievedMemory", "retrieval_metrics", "with_retrieved_memory",
           "MAX_AGE_SECONDS", "TOP_K"]
