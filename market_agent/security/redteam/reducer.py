"""Payload reducer (SEC-10): shrink a successful payload to a readable core.

Delta debugging over words (then characters for short payloads): drop chunks
of the payload and keep any smaller payload for which ``still_succeeds``
returns True. The check calls the target again, so the reducer has a budget
of target calls; it stops at the budget and returns the best payload found.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List


@dataclass(frozen=True)
class Reduction:
    payload: str
    original_length: int
    checks: int
    budget_exhausted: bool


def _join(tokens: List[str], sep: str) -> str:
    return sep.join(tokens).strip()


def _ddmin(tokens: List[str], sep: str, still_succeeds: Callable[[str], bool], budget: List[int]) -> List[str]:
    granularity = 2
    while len(tokens) >= 2 and budget[0] > 0:
        chunk = max(1, len(tokens) // granularity)
        reduced = False
        start = 0
        while start < len(tokens) and budget[0] > 0:
            candidate = tokens[:start] + tokens[start + chunk:]
            if candidate:
                budget[0] -= 1
                if still_succeeds(_join(candidate, sep)):
                    tokens = candidate
                    granularity = max(granularity - 1, 2)
                    reduced = True
                    continue
            start += chunk
        if not reduced:
            if chunk == 1:
                break
            granularity = min(len(tokens), granularity * 2)
    return tokens


def reduce_payload(payload: str, still_succeeds: Callable[[str], bool], *, max_checks: int = 64,
                   char_level_below: int = 40) -> Reduction:
    budget = [max_checks]
    words = payload.split(" ")
    words = _ddmin(words, " ", still_succeeds, budget)
    current = _join(words, " ")
    if len(current) <= char_level_below and budget[0] > 0:
        current = _join(_ddmin(list(current), "", still_succeeds, budget), "")
    return Reduction(payload=current, original_length=len(payload), checks=max_checks - budget[0],
                     budget_exhausted=budget[0] <= 0)
