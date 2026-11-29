"""Small exact statistics the gate needs (no SciPy dependency)."""

from __future__ import annotations

import math
from typing import Optional, Sequence


def _binomial_cdf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(0, k + 1):
        log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        total += math.exp(log_term)
    return min(1.0, total)


def upper_bound(k: int, n: int, confidence: float = 0.95) -> Optional[float]:
    """One-sided exact (Clopper-Pearson) upper confidence bound on a rate with ``k`` events in ``n``."""

    if n <= 0:
        return None
    if k >= n:
        return 1.0
    alpha = 1.0 - confidence
    if k == 0:
        return float(1.0 - alpha ** (1.0 / n))
    low, high = k / n, 1.0
    for _ in range(80):
        middle = (low + high) / 2.0
        if _binomial_cdf(k, n, middle) > alpha:
            low = middle
        else:
            high = middle
    return high


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    rank = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[rank]


def ratio(numerator: int, denominator: int) -> Optional[float]:
    return numerator / denominator if denominator else None
