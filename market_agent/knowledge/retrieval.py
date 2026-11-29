"""Hybrid knowledge retrieval with reranking and cite-or-refuse (AGT-08).

Pipeline for one query at request time ``at``:

1. point-in-time filter: only chunks of documents with
   ``available_at <= at < valid_until`` are searched (``available_at`` is
   ``max(as_of, first commit)`` from the build-time index);
2. keyword retrieval (BM25, k1=1.5, b=0.75) and vector retrieval (cosine on
   the local hashing embedding, or a caller-supplied embedder) each return
   their top 20;
3. the two lists are fused with reciprocal-rank fusion and the top 20 are
   reranked (deterministic feature reranker by default; an optional model
   reranker can replace the scores, falling back to the deterministic one on
   any failure or malformed output);
4. chunks below the relevance threshold are dropped and the best 3-5 are
   returned with their chunk ids. When nothing passes, the result is an
   explicit ``no_supporting_document`` refusal, never the nearest junk.
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Literal, Mapping, Optional, Protocol, Sequence

from market_agent.knowledge.corpus import KnowledgeCorpus, KnowledgeDocument, default_corpus_dir, load_corpus
from market_agent.knowledge.text import (
    LOCAL_EMBEDDING_MODEL_VERSION,
    chunk_text,
    cosine,
    count_tokens,
    local_embedding,
    terms,
)

CANDIDATE_POOL = 20
DEFAULT_TOP_K = 4
MIN_TOP_K, MAX_TOP_K = 3, 5
DEFAULT_MIN_RELEVANCE = 0.30
DEFAULT_MIN_COVERAGE = 0.34
RRF_K = 60
NO_SUPPORT = "no_supporting_document"

Embedder = Callable[[str], Sequence[float]]


@dataclass(frozen=True)
class KnowledgeChunk:
    chunk_id: str
    doc_id: str
    index: int
    title: str
    text: str
    token_count: int
    as_of: datetime
    valid_until: datetime
    source: str
    owner: str
    kind: str
    instruments: tuple[str, ...]
    tags: tuple[str, ...]
    path: str
    available_at: Optional[datetime] = None

    def valid_at(self, at: datetime) -> bool:
        start = max(self.as_of, self.available_at) if self.available_at is not None else self.as_of
        return start <= at < self.valid_until


@dataclass(frozen=True)
class ScoredChunk:
    chunk: KnowledgeChunk
    score: float
    bm25: float = 0.0
    vector: float = 0.0
    coverage: float = 0.0


@dataclass(frozen=True)
class KnowledgeResult:
    """``supported`` with cited chunks, or an explicit refusal."""

    status: Literal["supported", "no_supporting_document"]
    query: str
    at: datetime
    chunks: tuple[ScoredChunk, ...] = ()
    reranker: str = "deterministic-v1"
    reason: str = ""

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        return tuple(item.chunk.chunk_id for item in self.chunks)

    @property
    def doc_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.chunk.doc_id for item in self.chunks))

    def as_citation_block(self) -> dict[str, object]:
        if self.status != "supported":
            return {"status": NO_SUPPORT, "message": "no supporting document", "query": self.query}
        return {"status": "supported", "citations": list(self.chunk_ids)}


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, candidates: Sequence[ScoredChunk]) -> Sequence[tuple[str, float]]:
        """Return ``(chunk_id, relevance in [0, 1])`` for a subset of ``candidates``."""
        ...


class DeterministicReranker:
    """Feature reranker: query-term coverage, cosine, normalized BM25, title/tag overlap."""

    name = "deterministic-v1"

    def rerank(self, query: str, candidates: Sequence[ScoredChunk]) -> Sequence[tuple[str, float]]:
        query_terms = set(terms(query))
        named = query_instruments(query_terms)
        top_bm25 = max((item.bm25 for item in candidates), default=0.0) or 1.0
        scored = []
        for item in candidates:
            label_terms = set(terms(item.chunk.title + " " + " ".join(item.chunk.tags)))
            instruments = {value.casefold() for value in item.chunk.instruments}
            label = len(query_terms & (label_terms | instruments)) / len(query_terms) if query_terms else 0.0
            score = (0.40 * item.coverage + 0.25 * item.vector + 0.20 * (item.bm25 / top_bm25)
                     + 0.15 * min(1.0, label))
            if named and instruments:
                # A query about one instrument prefers that instrument's
                # documents over another instrument's near-duplicate.
                # Specific profiles beat multi-instrument playbooks.
                shared = named & instruments
                score += 0.10 * len(shared) / len(instruments) if shared else -0.15
            scored.append((item.chunk.chunk_id, round(max(0.0, min(1.0, score)), 10)))
        return scored


INSTRUMENT_ALIASES = {"btc": "btc", "bitcoin": "btc", "xbt": "btc", "eth": "eth", "ether": "eth",
                      "ethereum": "eth", "sol": "sol", "solana": "sol"}


def query_instruments(query_terms: set[str]) -> set[str]:
    return {INSTRUMENT_ALIASES[term] for term in query_terms if term in INSTRUMENT_ALIASES}


class ModelReranker:
    """Adapter for a model reranker: ``score(query, [(chunk_id, text)]) -> {chunk_id: score}``.

    The model can only reorder and drop the candidates it was given; unknown
    ids, non-finite or out-of-range scores, or any exception fall back to the
    deterministic reranker.
    """

    def __init__(self, score: Callable[[str, Sequence[tuple[str, str]]], Mapping[str, float]],
                 *, name: str = "model") -> None:
        self._score = score
        self.name = name
        self._fallback = DeterministicReranker()

    def rerank(self, query: str, candidates: Sequence[ScoredChunk]) -> Sequence[tuple[str, float]]:
        known = {item.chunk.chunk_id for item in candidates}
        try:
            raw = self._score(query, [(item.chunk.chunk_id, item.chunk.text) for item in candidates])
            result = []
            for chunk_id, value in dict(raw).items():
                number = float(value)
                if chunk_id not in known or not math.isfinite(number) or not 0.0 <= number <= 1.0:
                    raise ValueError("model reranker returned an invalid score")
                result.append((str(chunk_id), number))
            return result
        except Exception:
            return self._fallback.rerank(query, candidates)


def build_chunks(corpus: KnowledgeCorpus) -> tuple[KnowledgeChunk, ...]:
    chunks: list[KnowledgeChunk] = []
    for document in corpus.documents:
        for piece in chunk_text(document.body):
            chunks.append(_chunk(document, piece.index, piece.text))
    return tuple(chunks)


def _chunk(document: KnowledgeDocument, index: int, text: str) -> KnowledgeChunk:
    return KnowledgeChunk(
        chunk_id=f"kb:{document.doc_id}#{index:03d}", doc_id=document.doc_id, index=index,
        title=document.title, text=text, token_count=count_tokens(text), as_of=document.as_of,
        valid_until=document.valid_until, source=document.source, owner=document.owner,
        kind=document.kind, instruments=document.instruments, tags=document.tags, path=document.path,
        available_at=document.available_at,
    )


def _index_text(chunk: KnowledgeChunk) -> str:
    # Title, tags and instruments are part of the indexed text so a short
    # query naming the topic finds the chunk even when the body paraphrases.
    return " ".join((chunk.title, chunk.title, " ".join(chunk.tags), " ".join(chunk.instruments), chunk.text))


@dataclass
class KnowledgeIndex:
    chunks: tuple[KnowledgeChunk, ...]
    embedder: Embedder = local_embedding
    embedding_version: str = LOCAL_EMBEDDING_MODEL_VERSION
    k1: float = 1.5
    b: float = 0.75
    _terms: list[dict[str, int]] = field(default_factory=list, init=False, repr=False)
    _lengths: list[int] = field(default_factory=list, init=False, repr=False)
    _df: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _vectors: list[tuple[float, ...]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        for chunk in self.chunks:
            counts: dict[str, int] = {}
            for term in terms(_index_text(chunk)):
                counts[term] = counts.get(term, 0) + 1
            self._terms.append(counts)
            self._lengths.append(sum(counts.values()))
            for term in counts:
                self._df[term] = self._df.get(term, 0) + 1
            self._vectors.append(tuple(float(value) for value in self.embedder(_index_text(chunk))))
        self._average = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0

    def _bm25(self, query_terms: list[str], position: int) -> float:
        counts, length = self._terms[position], self._lengths[position]
        total = len(self.chunks)
        score = 0.0
        for term in set(query_terms):
            frequency = counts.get(term, 0)
            if not frequency:
                continue
            idf = math.log(1.0 + (total - self._df[term] + 0.5) / (self._df[term] + 0.5))
            norm = frequency + self.k1 * (1 - self.b + self.b * length / (self._average or 1.0))
            score += idf * frequency * (self.k1 + 1) / norm
        return score

    def candidates(self, query: str, at: datetime, *, mode: str = "hybrid",
                   pool: int = CANDIDATE_POOL) -> list[ScoredChunk]:
        """Point-in-time keyword/vector candidates fused into one top-``pool`` list."""
        query_terms = terms(query)
        visible = [position for position, chunk in enumerate(self.chunks) if chunk.valid_at(at)]
        if not visible or not query_terms:
            return []
        query_vector = tuple(float(value) for value in self.embedder(query))
        bm25 = {position: self._bm25(query_terms, position) for position in visible}
        vector = {position: cosine(query_vector, self._vectors[position]) for position in visible}

        def ranked(values: dict[int, float]) -> list[int]:
            return [position for position, score in sorted(values.items(), key=lambda item: (-item[1], item[0]))
                    if score > 0][:pool]

        keyword_ranked, vector_ranked = ranked(bm25), ranked(vector)
        if mode == "bm25":
            fused = keyword_ranked
        elif mode == "vector":
            fused = vector_ranked
        else:
            rrf: dict[int, float] = {}
            for ranking in (keyword_ranked, vector_ranked):
                for rank, position in enumerate(ranking, start=1):
                    rrf[position] = rrf.get(position, 0.0) + 1.0 / (RRF_K + rank)
            fused = [position for position, _ in sorted(rrf.items(), key=lambda item: (-item[1], item[0]))][:pool]
        unique_query = set(query_terms)
        result = []
        for position in fused:
            chunk_terms = self._terms[position]
            coverage = sum(1 for term in unique_query if term in chunk_terms) / len(unique_query)
            result.append(ScoredChunk(chunk=self.chunks[position], score=0.0, bm25=bm25[position],
                                      vector=vector[position], coverage=coverage))
        return result


@dataclass
class KnowledgeBase:
    """Point-in-time, cite-or-refuse retrieval over the knowledge corpus."""

    corpus: KnowledgeCorpus
    reranker: Reranker = field(default_factory=DeterministicReranker)
    embedder: Embedder = local_embedding
    min_relevance: float = DEFAULT_MIN_RELEVANCE
    min_coverage: float = DEFAULT_MIN_COVERAGE
    index: KnowledgeIndex = field(init=False)

    def __post_init__(self) -> None:
        self.index = KnowledgeIndex(build_chunks(self.corpus), embedder=self.embedder)

    @property
    def chunks(self) -> tuple[KnowledgeChunk, ...]:
        return self.index.chunks

    @property
    def configured(self) -> bool:
        return bool(self.index.chunks)

    def chunk(self, chunk_id: str) -> Optional[KnowledgeChunk]:
        return next((item for item in self.index.chunks if item.chunk_id == chunk_id), None)

    def retrieve(self, query: str, *, at: datetime, top_k: int = DEFAULT_TOP_K,
                 mode: str = "hybrid", rerank: bool = True) -> KnowledgeResult:
        if at.tzinfo is None:
            raise ValueError("retrieval time must be timezone-aware")
        at = at.astimezone(timezone.utc)
        top_k = max(MIN_TOP_K, min(MAX_TOP_K, int(top_k)))
        query = " ".join(str(query or "").split())[:2000]
        pool = self.index.candidates(query, at, mode=mode)
        if not pool:
            return KnowledgeResult(status=NO_SUPPORT, query=query, at=at, reason="no_candidates")
        by_id = {item.chunk.chunk_id: item for item in pool}
        reranker: Reranker = self.reranker if rerank else _FusionOrder(pool)
        scores = dict(reranker.rerank(query, pool))
        kept = []
        for chunk_id, score in sorted(scores.items(), key=lambda item: (-item[1], item[0])):
            item = by_id.get(chunk_id)
            if item is None or score < self.min_relevance or item.coverage < self.min_coverage:
                continue
            kept.append(ScoredChunk(chunk=item.chunk, score=score, bm25=item.bm25,
                                    vector=item.vector, coverage=item.coverage))
            if len(kept) >= top_k:
                break
        if not kept:
            return KnowledgeResult(status=NO_SUPPORT, query=query, at=at, reranker=reranker.name,
                                   reason="below_relevance_threshold")
        return KnowledgeResult(status="supported", query=query, at=at, chunks=tuple(kept), reranker=reranker.name)


class _FusionOrder:
    """No rerank: keep the fused order, scored by coverage (ablation baseline)."""

    name = "fusion-order"

    def __init__(self, pool: Sequence[ScoredChunk]) -> None:
        self._pool = pool

    def rerank(self, query: str, candidates: Sequence[ScoredChunk]) -> Sequence[tuple[str, float]]:
        count = len(candidates)
        return [(item.chunk.chunk_id, 1.0 - index / (count + 1) if item.coverage > 0 else 0.0)
                for index, item in enumerate(candidates)]


_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[str, tuple[tuple[str, int, int], ...]], KnowledgeBase] = {}


def _fingerprint(root: Path) -> tuple[tuple[str, int, int], ...]:
    """Cheap change key: the build-time index file and every directory's mtime (no per-file walk).

    Adding, removing or renaming a file changes its directory's mtime; an
    in-place edit is picked up when ``knowledge/index.json`` is rebuilt
    (``scripts/knowledge/check_as_of.py --write``, which CI requires after any
    corpus change) or at the next process start.
    """
    if not root.is_dir():
        return ()
    from market_agent.knowledge.availability import INDEX_FILE

    entries = []
    index = root / INDEX_FILE
    if index.is_file():
        stat = index.stat()
        entries.append((INDEX_FILE, stat.st_size, stat.st_mtime_ns))
    pending = [root]
    while pending:
        folder = pending.pop()
        stat = folder.stat()
        entries.append((folder.relative_to(root).as_posix() + "/", 0, stat.st_mtime_ns))
        with os.scandir(folder) as listing:
            pending.extend(Path(item.path) for item in listing
                           if item.is_dir(follow_symlinks=False) and item.name != "__pycache__")
    return tuple(sorted(entries))


def default_knowledge_base(root: Optional[Path] = None) -> KnowledgeBase:
    """The process-wide knowledge base for ``root`` (default corpus dir), rebuilt when files change."""
    folder = Path(root) if root is not None else default_corpus_dir()
    key = (str(folder.resolve()), _fingerprint(folder))
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
        if cached is not None:
            return cached
    base = KnowledgeBase(load_corpus(folder))
    with _CACHE_LOCK:
        _CACHE.clear()
        _CACHE[key] = base
    return base
