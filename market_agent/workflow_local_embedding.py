"""The governed workflow's embedding when its provider has no embeddings endpoint (Anthropic).

Anthropic offers no embedding model, and this repository adds no third-party
embedding provider. With ``WORKFLOW_LLM_PROVIDER=anthropic``:

* memory retrieval runs without a provider embedding (``embedding_client`` is
  ``None``), which is the existing local path: records embedded with the
  deterministic hashing embedding (:func:`market_agent.knowledge.text.local_embedding`)
  match a query whose embedding is recomputed locally;
* the semantic request cache embeds requests with :class:`LocalSemanticEmbedder`:
  the same local embedding, zero-padded to the store's configured dimension
  (``MARKET_AGENT_EMBEDDING_DIMENSION``, so pgvector columns keep one size)
  and versioned ``local-hash-embedding-v1`` / ``local-hash-384-v1-pad<dim>``,
  so it is never compared with an OpenAI vector (the cache matches on vector
  and model version). Zero padding leaves cosine similarity unchanged.

It costs nothing and makes no network call.
"""

from __future__ import annotations

from market_agent.knowledge.text import (
    LOCAL_EMBEDDING_DIMENSION,
    LOCAL_EMBEDDING_MODEL_VERSION,
    LOCAL_EMBEDDING_VECTOR_VERSION,
    local_embedding,
)


class LocalSemanticEmbedder:
    """Deterministic local embedding padded to ``dimension`` (at least the local 384)."""

    provider_name = "local"
    model_version = LOCAL_EMBEDDING_MODEL_VERSION

    def __init__(self, dimension: int) -> None:
        if type(dimension) is not int or dimension < LOCAL_EMBEDDING_DIMENSION or dimension > 2000:
            raise ValueError(f"local embedding needs a store dimension between {LOCAL_EMBEDDING_DIMENSION} and 2000")
        self.dimension = dimension
        self.vector_version = f"{LOCAL_EMBEDDING_VECTOR_VERSION}-pad{dimension}"

    def embed(self, text: str) -> tuple[float, ...] | None:
        """The padded vector, or ``None`` for text with no features (an all-zero vector is unusable)."""
        vector = local_embedding(str(text or ""))
        if not any(vector):
            return None
        return tuple(vector) + (0.0,) * (self.dimension - len(vector))

    @property
    def identity(self) -> tuple[str, str, str]:
        """``(model id, model version, vector version)`` for the evaluation binding."""
        return ("local-hash-embedding", self.model_version, self.vector_version)


__all__ = ["LocalSemanticEmbedder"]
