"""Deterministic local-knowledge fallback with mandatory source citations.

AGT-08: an optional knowledge-base corpus (``market_agent.knowledge``) backs
the approved policy documents. A query the exact-token policy lookup cannot
answer goes to point-in-time hybrid retrieval; a supported result answers
with an extract of the top chunk and cites every chunk id it kept, and
anything below the relevance threshold still abstains.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Callable, Iterable


_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "do", "does", "for",
    "from", "how", "i", "in", "is", "it", "me", "of", "on", "or", "that", "the",
    "their", "these", "this", "those", "to", "was", "were", "what", "when", "where",
    "which", "who", "why", "with", "you", "your",
})


@dataclass(frozen=True, slots=True)
class KnowledgeDocument:
    document_id: str
    text: str
    answer: str | None = None
    provenance: str = "local"

    def __post_init__(self) -> None:
        if not isinstance(self.document_id, str) or not self.document_id.strip():
            raise ValueError("knowledge document ID must be non-empty")
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("knowledge document text must be non-empty")
        if self.answer is not None and (not isinstance(self.answer, str) or not self.answer.strip()):
            raise ValueError("knowledge document answer must be non-empty when present")
        if not isinstance(self.provenance, str) or not self.provenance.strip() or len(self.provenance) > 256:
            raise ValueError("knowledge document provenance must be non-empty and bounded")


@dataclass(frozen=True, slots=True)
class LocalKnowledgeAnswer:
    answer: str
    citations: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.answer or not self.citations:
            raise ValueError("local knowledge answers require text and a local document citation")


class LocalKnowledgeBase:
    """Conservative lexical lookup for a local document collection.

    Every substantive query token must occur in one document, and configured
    answers must be extracts of that document. This intentionally abstains on
    paraphrases that would require semantic inference.
    """

    def __init__(self, documents: Iterable[KnowledgeDocument] = (), *, corpus: Any = None,
                 clock: Callable[[], datetime] | None = None) -> None:
        self._documents = tuple(documents)
        self._corpus = corpus
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        identifiers = [document.document_id for document in self._documents]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("local knowledge document IDs must be unique")

    @classmethod
    def from_jsonl(cls, path: str | Path, *, maximum_bytes: int = 8 * 1024 * 1024,
                   corpus: Any = None) -> "LocalKnowledgeBase":
        """Load a bounded, provenance-carrying local fallback corpus."""

        source = Path(path)
        if source.stat().st_size > maximum_bytes:
            raise ValueError("local knowledge corpus exceeds its size bound")
        documents: list[KnowledgeDocument] = []
        for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                if not isinstance(value, dict) or set(value) - {"document_id", "text", "answer", "provenance"}:
                    raise ValueError
                documents.append(KnowledgeDocument(
                    document_id=value["document_id"], text=value["text"],
                    answer=value.get("answer"), provenance=value.get("provenance", "local"),
                ))
            except Exception as error:
                raise ValueError(f"invalid local knowledge record at line {number}") from error
        return cls(documents, corpus=corpus)

    @property
    def configured(self) -> bool:
        return bool(self._documents) or bool(getattr(self._corpus, "configured", False))

    def lookup(self, query: str) -> LocalKnowledgeAnswer | None:
        query_tokens = _tokens(query)
        if not query_tokens:
            return None
        answer = self._policy_lookup(query_tokens)
        if answer is None and self._corpus is not None:
            answer = self._corpus_lookup(query)
        return answer

    def _corpus_lookup(self, query: str) -> LocalKnowledgeAnswer | None:
        try:
            result = self._corpus.retrieve(query, at=self._clock())
        except Exception:
            return None
        if result.status != "supported" or not result.chunks:
            return None  # cite or refuse: no supporting document
        sentence = _best_sentence(query, result.chunks[0].chunk.text)
        if sentence is None:
            return None
        return LocalKnowledgeAnswer(answer=sentence, citations=result.chunk_ids)

    def _policy_lookup(self, query_tokens: frozenset[str]) -> LocalKnowledgeAnswer | None:
        ranked = sorted(
            (
                document
                for document in self._documents
                if query_tokens <= _tokens(document.text) and _has_supported_answer(document)
            ),
            key=lambda document: document.document_id,
        )
        if not ranked:
            return None
        document = ranked[0]
        return LocalKnowledgeAnswer(answer=document.answer or document.text, citations=(document.document_id,))


def _tokens(value: str) -> frozenset[str]:
    if not isinstance(value, str):
        raise ValueError("knowledge queries must be text")
    return frozenset(re.findall(r"[a-z0-9]+", value.lower())) - _STOPWORDS


def _best_sentence(query: str, text: str) -> str | None:
    """The chunk sentence sharing the most query tokens (an exact extract)."""
    query_tokens = _tokens(query)
    best, best_score = None, 0
    for raw in re.split(r"(?<=[.!?])\s+|\n+", text):
        sentence = " ".join(raw.strip().lstrip("-#* ").split())
        if len(sentence) < 20 or len(sentence) > 1000:
            continue
        score = len(query_tokens & _tokens(sentence))
        if score > best_score:
            best, best_score = sentence, score
    return best


def _has_supported_answer(document: KnowledgeDocument) -> bool:
    if document.answer is None:
        return True
    answer = " ".join(document.answer.split()).casefold()
    text = " ".join(document.text.split()).casefold()
    return re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", text) is not None
