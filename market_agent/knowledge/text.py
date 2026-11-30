"""Deterministic tokenization, chunking and a local hashing embedding (AGT-08).

Tokens are approximated as word pieces and punctuation (``\\w+|[^\\w\\s]``),
which tracks byte-pair tokenizers closely enough for chunk sizing. Chunks are
256-512 tokens with a 64-token overlap; a document shorter than the minimum
is one chunk.

``local_embedding`` is a signed feature-hashing embedding over unigrams,
bigrams and character trigrams. It needs no model or network, so tests and
the offline evaluation run anywhere, and it is versioned
(``LOCAL_EMBEDDING_MODEL_VERSION``) so it never matches a vector from a
different model.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Iterable, Sequence

CHUNK_MIN_TOKENS = 256
CHUNK_TARGET_TOKENS = 384
CHUNK_MAX_TOKENS = 512
CHUNK_OVERLAP_TOKENS = 64

LOCAL_EMBEDDING_DIMENSION = 384
LOCAL_EMBEDDING_MODEL_VERSION = "local-hash-embedding-v1"
LOCAL_EMBEDDING_VECTOR_VERSION = "local-hash-384-v1"

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?|[一-鿿]")
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "do", "does", "for", "from", "has",
    "have", "how", "i", "if", "in", "into", "is", "it", "its", "me", "of", "on", "or", "our", "should",
    "so", "that", "the", "their", "then", "there", "these", "this", "those", "to", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "you", "your", "about", "any",
    "after", "before", "than", "they", "them", "not", "no", "but", "all", "also", "each", "one",
    "tell", "explain", "describe", "please", "give", "show", "us", "my", "do", "did",
})
_SUFFIXES = ("ings", "ing", "ies", "ed", "es", "s")


def count_tokens(text: str) -> int:
    return len(_TOKEN_RE.findall(text))


def _stem(word: str) -> str:
    for suffix in _SUFFIXES:
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return word


def terms(text: str) -> list[str]:
    """Normalized content terms for keyword retrieval (lowercase, stopwords out, light stem)."""
    return [_stem(word) for word in _WORD_RE.findall(text.casefold()) if word not in STOPWORDS]


@dataclass(frozen=True)
class TextChunk:
    index: int
    text: str
    token_count: int
    start_token: int


def chunk_text(text: str, *, target: int = CHUNK_TARGET_TOKENS, overlap: int = CHUNK_OVERLAP_TOKENS,
               minimum: int = CHUNK_MIN_TOKENS, maximum: int = CHUNK_MAX_TOKENS) -> list[TextChunk]:
    """Split ``text`` into overlapping token windows within [minimum, maximum].

    Window ends snap back to the nearest sentence or line end within the last
    quarter of the window, so a chunk rarely stops mid-sentence; the hard
    bounds always hold.
    """
    if not 0 < minimum <= target <= maximum or not 0 <= overlap < minimum:
        raise ValueError("chunk bounds are inconsistent")
    spans = [match.span() for match in _TOKEN_RE.finditer(text)]
    total = len(spans)
    if total == 0:
        return []
    if total <= maximum:
        return [TextChunk(0, text.strip(), total, 0)]
    chunks: list[TextChunk] = []
    start = 0
    while start < total:
        remaining = total - start
        if remaining <= maximum:
            end = total
        else:
            end = start + target
            floor = start + max(minimum, target - target // 4)
            for candidate in range(end, floor, -1):
                piece = text[spans[candidate - 1][0]:spans[candidate - 1][1]]
                gap = text[spans[candidate - 1][1]:spans[candidate][0]] if candidate < total else ""
                if piece in {".", "!", "?", ":"} or "\n" in gap:
                    end = candidate
                    break
        body = text[spans[start][0]:spans[end - 1][1]].strip()
        chunks.append(TextChunk(len(chunks), body, end - start, start))
        if end >= total:
            break
        next_start = end - overlap
        # The tail chunk keeps at least ``minimum`` tokens (a larger overlap).
        if total - next_start < minimum:
            next_start = max(start + 1, total - minimum)
        start = next_start
    return chunks


def _hash(feature: str) -> tuple[int, float]:
    digest = hashlib.sha256(feature.encode("utf-8")).digest()
    index = int.from_bytes(digest[:4], "big") % LOCAL_EMBEDDING_DIMENSION
    sign = 1.0 if digest[4] & 1 else -1.0
    return index, sign


def _features(text: str) -> Iterable[tuple[str, float]]:
    words = terms(text)
    for word in words:
        yield "u:" + word, 1.0
        if len(word) > 4:
            padded = f"#{word}#"
            for offset in range(len(padded) - 2):
                yield "c:" + padded[offset:offset + 3], 0.25
    for left, right in zip(words, words[1:]):
        yield f"b:{left}_{right}", 0.5


def local_embedding(text: str) -> tuple[float, ...]:
    """Deterministic, L2-normalized hashing embedding of ``text``."""
    vector = [0.0] * LOCAL_EMBEDDING_DIMENSION
    counts: dict[str, float] = {}
    for feature, weight in _features(text):
        counts[feature] = counts.get(feature, 0.0) + weight
    for feature, weight in counts.items():
        index, sign = _hash(feature)
        vector[index] += sign * (1.0 + math.log(weight)) if weight >= 1.0 else sign * weight
    norm = math.sqrt(math.fsum(value * value for value in vector))
    if not norm:
        return tuple(vector)
    return tuple(round(value / norm, 8) for value in vector)


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    norm_left = math.sqrt(math.fsum(value * value for value in left))
    norm_right = math.sqrt(math.fsum(value * value for value in right))
    if not norm_left or not norm_right:
        return 0.0
    return max(0.0, min(1.0, math.fsum(a * b for a, b in zip(left, right)) / (norm_left * norm_right)))
