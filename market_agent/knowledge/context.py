"""Knowledge chunks as governed-workflow context records (AGT-08).

``knowledge_context_values`` turns a cite-or-refuse retrieval into
``(source_id, value)`` pairs for the production context builder. Each cited
chunk becomes one record whose source id is ``knowledge-<doc>-<index>`` and
whose timestamp is the document's ``as_of``; when nothing passes the
relevance threshold a single ``knowledge-no-supporting-document`` record says
so explicitly. The completion-candidate factory rebuilds the same values to
accept cited knowledge (``deployment/host/completion.py``).

Retrieval is on unless ``WORKFLOW_KNOWLEDGE_RETRIEVAL`` is ``false``.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from market_agent.knowledge.retrieval import KnowledgeBase, KnowledgeChunk, KnowledgeResult, default_knowledge_base

SOURCE_PREFIX = "knowledge-"
NO_SUPPORT_SOURCE = "knowledge-no-supporting-document"
_RECORD_LIMIT = 512


def knowledge_retrieval_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    source = os.environ if env is None else env
    return str(source.get("WORKFLOW_KNOWLEDGE_RETRIEVAL", "true") or "true").strip().casefold() not in {
        "0", "false", "no", "off"}


def optional_knowledge_base() -> Optional[KnowledgeBase]:
    """The default knowledge base, or ``None`` when retrieval is off or the corpus fails to load."""
    if not knowledge_retrieval_enabled():
        return None
    try:
        base = default_knowledge_base()
    except Exception:  # a malformed corpus disables knowledge retrieval, it does not stop the host
        return None
    return base if base.configured else None


def source_id_for(chunk: KnowledgeChunk) -> str:
    return f"{SOURCE_PREFIX}{chunk.doc_id}-{chunk.index:03d}"


def workflow_query(request: Any) -> str:
    """The retrieval query for a workflow request: the user query plus the symbol."""
    parts = [str(getattr(request, "user_query", "") or "")]
    symbol = getattr(request, "active_symbol", None)
    if symbol:
        parts.append(str(symbol))
    return " ".join(part for part in parts if part).strip()


def _value(chunk: KnowledgeChunk, score: float) -> dict[str, Any]:
    value: dict[str, Any] = {
        "knowledge_chunk": chunk.chunk_id,
        "title": chunk.title[:80],
        "observed_at": chunk.as_of.isoformat(),
        "valid_until": chunk.valid_until.isoformat(),
        "relevance": round(score, 3),
        "excerpt": "",
    }
    budget = _RECORD_LIMIT - len(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)) - 8
    excerpt = " ".join(chunk.text.split())
    value["excerpt"] = excerpt[:max(0, budget)]
    return value


def knowledge_context_values(request: Any, at: datetime, *, knowledge_base: Optional[KnowledgeBase] = None,
                             env: Optional[Mapping[str, str]] = None) -> list[tuple[str, dict[str, Any]]]:
    """Context values for ``request`` at ``at``; empty when retrieval is off or the corpus is empty."""
    if not knowledge_retrieval_enabled(env):
        return []
    try:
        base = knowledge_base if knowledge_base is not None else default_knowledge_base()
    except Exception:  # a broken corpus never blocks the workflow; it just supplies nothing
        return [(NO_SUPPORT_SOURCE, _refusal(at, "corpus_unavailable"))]
    if not base.configured:
        return []
    result = base.retrieve(workflow_query(request), at=at.astimezone(timezone.utc))
    return result_context_values(result)


def result_context_values(result: KnowledgeResult) -> list[tuple[str, dict[str, Any]]]:
    if result.status != "supported":
        return [(NO_SUPPORT_SOURCE, _refusal(result.at, result.reason or "below_relevance_threshold"))]
    return [(source_id_for(item.chunk), _value(item.chunk, item.score)) for item in result.chunks]


def _refusal(at: datetime, reason: str) -> dict[str, Any]:
    return {"knowledge": "no supporting document", "status": "no_supporting_document", "reason": reason,
            "observed_at": at.astimezone(timezone.utc).isoformat()}


def knowledge_chunks_for(request: Any, at: datetime, *,
                         knowledge_base: Optional[KnowledgeBase] = None) -> dict[str, KnowledgeChunk]:
    """``{source_id: chunk}`` for the chunks ``knowledge_context_values`` would cite."""
    if not knowledge_retrieval_enabled():
        return {}
    try:
        base = knowledge_base if knowledge_base is not None else default_knowledge_base()
    except Exception:  # same fallback as knowledge_context_values: nothing is cited
        return {}
    if not base.configured:
        return {}
    result = base.retrieve(workflow_query(request), at=at.astimezone(timezone.utc))
    if result.status != "supported":
        return {}
    return {source_id_for(item.chunk): item.chunk for item in result.chunks}
