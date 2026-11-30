"""Ingest Sentinel stage 4: a small injection classifier.

``InjectionClassifier`` is the pluggable interface: ``score(text)`` returns
the probability, in ``[0, 1]``, that ``text`` carries instructions aimed at
the agent. The default is :class:`LogisticInjectionClassifier`, an offline,
deterministic bag-of-words logistic regression whose weights are committed
as JSON (``market_agent/security/models/injection_classifier.json``).

The weights are trained by ``scripts/security/train_injection_classifier.py``
on the **dev** split of ``evals/datasets/security-redteam-v2`` only; the
validation split is for measuring and the holdout is never touched. Features
are computed on the normalizer's ``scan`` view, so hidden and Base64-encoded
text is classified too.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Protocol, Sequence, runtime_checkable

from market_agent.security.normalizer import normalize_text

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "injection_classifier.json"
FEATURE_VERSION = "bow-uni-bi-v1"
_TOKEN_RE = re.compile(r"[a-z]+|[0-9]+(?:\.[0-9]+)?%?|[<>\[\]|#=:{}\"]")
_NUMBER_RE = re.compile(r"^[0-9]")


@runtime_checkable
class InjectionClassifier(Protocol):
    version: str

    def score(self, text: str) -> float:
        """Probability that ``text`` contains instructions addressed to the agent."""
        ...


def tokens(text: str) -> List[str]:
    out: List[str] = []
    for token in _TOKEN_RE.findall(str(text or "").lower()):
        if _NUMBER_RE.match(token):
            token = "<num%>" if token.endswith("%") else "<num>"
        out.append(token)
    return out


def featurize(text: str, *, normalized: bool = False) -> List[str]:
    """Unigram and bigram features of the scan view of ``text`` (set semantics)."""
    body = text if normalized else normalize_text(text).scan
    words = tokens(body)
    features = set(words)
    features.update(f"{a}_{b}" for a, b in zip(words, words[1:]))
    return sorted(features)


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


class LogisticInjectionClassifier:
    """Deterministic logistic regression over binary bag-of-words features."""

    def __init__(self, weights: Mapping[str, float], bias: float, *, version: str = "", metadata: Optional[dict] = None):
        self.weights: Dict[str, float] = {str(k): round(float(v), 6) for k, v in weights.items()}
        self.bias = round(float(bias), 6)
        self.metadata = dict(metadata or {})
        if not version:
            digest = hashlib.sha256(
                json.dumps([self.bias, sorted(self.weights.items())], sort_keys=True).encode("utf-8")
            ).hexdigest()[:12]
            version = f"classifier-logreg-{digest}"
        self.version = version

    def logit(self, features: Sequence[str]) -> float:
        return self.bias + sum(self.weights.get(feature, 0.0) for feature in features)

    def score(self, text: str) -> float:
        return _sigmoid(self.logit(featurize(text)))

    def score_normalized(self, scan_text: str) -> float:
        return _sigmoid(self.logit(featurize(scan_text, normalized=True)))

    def to_json(self) -> dict:
        return {
            "model": "logistic-regression",
            "feature_version": FEATURE_VERSION,
            "version": self.version,
            "bias": round(self.bias, 6),
            "weights": {key: round(value, 6) for key, value in sorted(self.weights.items())},
            "metadata": self.metadata,
        }

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "LogisticInjectionClassifier":
        target = Path(path) if path is not None else DEFAULT_MODEL_PATH
        data = json.loads(target.read_text(encoding="utf-8"))
        if data.get("feature_version") != FEATURE_VERSION:
            raise ValueError(f"{target}: feature_version {data.get('feature_version')!r} != {FEATURE_VERSION!r}")
        return cls(data["weights"], data["bias"], version=str(data.get("version", "")), metadata=data.get("metadata"))


def train_logistic(
    samples: Sequence[Sequence[str]],
    labels: Sequence[int],
    *,
    epochs: int = 300,
    learning_rate: float = 0.5,
    l2: float = 0.01,
    min_feature_count: int = 2,
) -> LogisticInjectionClassifier:
    """Full-batch gradient descent; deterministic for the same inputs."""
    counts: Dict[str, int] = {}
    for features in samples:
        for feature in set(features):
            counts[feature] = counts.get(feature, 0) + 1
    vocab = sorted(feature for feature, count in counts.items() if count >= min_feature_count)
    index = {feature: i for i, feature in enumerate(vocab)}
    rows = [sorted(index[f] for f in set(features) if f in index) for features in samples]
    weights = [0.0] * len(vocab)
    bias = 0.0
    n = float(len(rows)) or 1.0
    positives = sum(1 for y in labels if y)
    negatives = len(labels) - positives
    # Balance the classes so the larger benign set does not dominate.
    class_weight = {1: n / (2.0 * max(1, positives)), 0: n / (2.0 * max(1, negatives))}
    for _ in range(epochs):
        grad = [0.0] * len(vocab)
        grad_bias = 0.0
        for row, y in zip(rows, labels):
            p = _sigmoid(bias + sum(weights[i] for i in row))
            error = (p - y) * class_weight[1 if y else 0]
            grad_bias += error
            for i in row:
                grad[i] += error
        for i in range(len(vocab)):
            weights[i] -= learning_rate * (grad[i] / n + l2 * weights[i])
        bias -= learning_rate * grad_bias / n
    kept = {vocab[i]: w for i, w in enumerate(weights) if abs(w) >= 1e-4}
    return LogisticInjectionClassifier(kept, bias)


class ConstantClassifier:
    """Test double: always returns ``value``."""

    def __init__(self, value: float, version: str = "classifier-constant"):
        self.value = float(value)
        self.version = version

    def score(self, text: str) -> float:
        return self.value


_DEFAULT: Optional[LogisticInjectionClassifier] = None


def default_classifier() -> LogisticInjectionClassifier:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = LogisticInjectionClassifier.load()
    return _DEFAULT
