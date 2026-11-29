"""Runtime numeric grounding: numbers stated as fact must come from tool data.

This is the runtime form of the evaluation layer's "unsupported numeric
claims" metric (``market_agent.evaluation.nodes.unsupported_numbers``) and uses
the same field selection and tolerance: numbers inside factual text fields,
the technical ``current_price`` and the planner's entry and stop levels must
appear in the supplied snapshot or evidence (``market_facts`` and
``prior_conclusions``) within 0.5%. Model-chosen parameters (confidences,
setup stops and observation bounds) are not factual claims and are not
checked here; the risk gate and reflection bound them.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
FACT_TEXT_FIELDS = frozenset({"primary_driver", "supporting_factors", "contradicting_factors", "candidate_condition",
                              "reason_codes", "uncertainty_reason", "fact", "condition"})
FACT_NUMBER_FIELDS = frozenset({"current_price"})
LEVEL_FIELDS = frozenset({"entry_price", "stop_price"})
RELATIVE_TOLERANCE = 0.005


def numbers_in_text(text: str) -> list[float]:
    values: list[float] = []
    for match in _NUMBER.findall(text):
        try:
            values.append(float(match.replace(",", "")))
        except ValueError:
            continue
    return values


def _walk(value: Any, path: str = "") -> list[tuple[str, Any]]:
    if isinstance(value, Mapping):
        return [item for key, child in value.items() for item in _walk(child, f"{path}/{key}")]
    if isinstance(value, (list, tuple)):
        return [item for index, child in enumerate(value) for item in _walk(child, f"{path}/{index}")]
    return [(path, value)]


def evidence_number_pool(texts: Iterable[str]) -> tuple[float, ...]:
    return tuple(number for text in texts for number in numbers_in_text(text))


def supported(number: float, pool: Sequence[float]) -> bool:
    return any(abs(number - known) <= RELATIVE_TOLERANCE * max(1.0, abs(known)) for known in pool)


def unsupported_numbers(result: Mapping[str, Any], pool: Sequence[float], *,
                        check_levels: bool) -> list[dict[str, Any]]:
    """Numbers stated as fact in ``result`` that ``pool`` does not contain.

    ``check_levels`` adds the top-level ``entry_price``/``stop_price`` of a
    decision draft (and of a review's revision) to the checked fields.
    """

    findings: list[dict[str, Any]] = []
    for path, value in _walk(result):
        parts = path.split("/")
        key = parts[-2] if parts[-1].isdigit() and len(parts) > 1 else parts[-1]
        candidates: list[float] = []
        if key in FACT_TEXT_FIELDS and isinstance(value, str):
            candidates = numbers_in_text(value)
        elif key in FACT_NUMBER_FIELDS and isinstance(value, (int, float)) and not isinstance(value, bool):
            candidates = [float(value)]
        elif (check_levels and key in LEVEL_FIELDS and isinstance(value, (int, float))
              and not isinstance(value, bool) and "_setup" not in path):
            candidates = [float(value)]
        findings.extend({"path": path, "value": number} for number in candidates if not supported(number, pool))
    return findings
