"""Runtime numeric grounding: numbers stated as fact must come from tool data.

This is the runtime form of the evaluation layer's "unsupported numeric
claims" metric (``market_agent.evaluation.nodes.unsupported_numbers``) and uses
the same field selection and tolerance: numbers inside factual text fields,
the technical ``current_price`` and the planner's entry and stop levels must
appear in the supplied snapshot or evidence (``market_facts`` and
``prior_conclusions``) within 0.5%.

Trade levels are also checked against the market itself (review M3): a
technical setup's entry and stop, and a decision's entry and stop, must sit
inside a band derived from the snapshot price and ATR (:func:`level_violation`:
entry within ``max(2 * ATR, 1.5%)`` of the mark, stop on the losing side of the
entry and no further than 20% from it). Without this a specialist could
invent setup levels that the planner then "grounds" by citing them. The price
anchor comes from the evidence itself (the snapshot's ``mark_price``, or a
specialist's already-grounded ``current_price``); when no anchor exists the
level check cannot run here and the risk gate's entry-versus-mark constraint
fails the trade closed instead. Confidences and observation bounds are
model-chosen parameters, not factual claims, and are not checked here.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
FACT_TEXT_FIELDS = frozenset({"primary_driver", "supporting_factors", "contradicting_factors", "candidate_condition",
                              "reason_codes", "uncertainty_reason", "fact", "condition"})
FACT_NUMBER_FIELDS = frozenset({"current_price"})
LEVEL_FIELDS = frozenset({"entry_price", "stop_price"})
RELATIVE_TOLERANCE = 0.005
# Entry-versus-mark band (fractions): ``max(ENTRY_ATR_MULTIPLE * ATR, ENTRY_MIN_FRACTION)``.
ENTRY_MIN_FRACTION = 0.015
ENTRY_ATR_MULTIPLE = 2.0
# Largest entry-to-stop distance a level may claim (the risk gate's default).
MAX_STOP_DISTANCE_FRACTION = 0.20
# Anchor keys, most authoritative first. ``current_price`` is a specialist
# claim, but one that was itself grounded against the snapshot.
_MARK_KEYS = ("mark_price", "current_price", "mid_price", "book_mid_price", "all_mids_price", "oracle_price")
_ANCHOR = re.compile(r"(?<![\w])(" + "|".join(_MARK_KEYS + ("atr_pct",))
                     + r")\"?\s*[:=]?\s*\"?(\d[\d,]*(?:\.\d+)?)")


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


def _mappings(value: Any, path: str = "") -> list[tuple[str, Mapping[str, Any]]]:
    found: list[tuple[str, Mapping[str, Any]]] = []
    if isinstance(value, Mapping):
        found.append((path, value))
        for key, child in value.items():
            found.extend(_mappings(child, f"{path}/{key}"))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            found.extend(_mappings(child, f"{path}/{index}"))
    return found


class EvidencePool(tuple):
    """The evidence numbers, plus the price anchors found in the same texts.

    A plain tuple of floats for :func:`supported`; ``mark`` and ``atr_pct``
    are the first mark-like price and ATR% the evidence states (``None`` when
    it states none).
    """

    mark: float | None
    atr_pct: float | None

    def __new__(cls, numbers: Iterable[float], *, mark: float | None = None,
                atr_pct: float | None = None) -> EvidencePool:
        value = super().__new__(cls, tuple(numbers))
        value.mark = mark
        value.atr_pct = atr_pct
        return value


def _positive(text: str) -> float | None:
    try:
        number = float(text.replace(",", ""))
    except ValueError:
        return None
    return number if math.isfinite(number) and number > 0 else None


def price_anchors(texts: Iterable[str]) -> tuple[float | None, float | None]:
    """``(mark, atr_pct)`` stated by the evidence texts, by key priority."""

    found: dict[str, float] = {}
    for text in texts:
        for key, raw in _ANCHOR.findall(text):
            number = _positive(raw)
            if number is not None:
                found.setdefault(key, number)
    mark = next((found[key] for key in _MARK_KEYS if key in found), None)
    return mark, found.get("atr_pct")


def evidence_number_pool(texts: Iterable[str]) -> EvidencePool:
    materialized = tuple(texts)
    mark, atr = price_anchors(materialized)
    return EvidencePool((number for text in materialized for number in numbers_in_text(text)),
                        mark=mark, atr_pct=atr)


def supported(number: float, pool: Sequence[float]) -> bool:
    return any(abs(number - known) <= RELATIVE_TOLERANCE * max(1.0, abs(known)) for known in pool)


def entry_tolerance_fraction(atr_pct: float | None, *, minimum_fraction: float = ENTRY_MIN_FRACTION,
                             atr_multiple: float = ENTRY_ATR_MULTIPLE) -> float:
    """Largest relative entry-versus-mark gap: ``max(atr_multiple * ATR, minimum_fraction)``."""

    atr = (atr_pct / 100.0) if atr_pct is not None and math.isfinite(atr_pct) and atr_pct > 0 else 0.0
    return max(atr_multiple * atr, minimum_fraction)


def level_violation(side: str, entry: float | None, stop: float | None, *, mark: float | None,
                    atr_pct: float | None, minimum_fraction: float = ENTRY_MIN_FRACTION,
                    atr_multiple: float = ENTRY_ATR_MULTIPLE,
                    max_stop_distance_fraction: float = MAX_STOP_DISTANCE_FRACTION) -> str | None:
    """Why ``entry``/``stop`` for ``side`` cannot be a real level at ``mark``, else ``None``.

    Fails closed: an unknown mark is itself a violation (``mark_price_unknown``).
    """

    if side not in ("long", "short"):
        return "trade_side_unknown"
    if mark is None or not math.isfinite(mark) or mark <= 0:
        return "mark_price_unknown"
    if entry is None or not math.isfinite(entry) or entry <= 0:
        return "entry_price_missing"
    tolerance = entry_tolerance_fraction(atr_pct, minimum_fraction=minimum_fraction, atr_multiple=atr_multiple)
    if abs(entry / mark - 1.0) > tolerance + 1e-12:
        return "entry_outside_mark_band"
    if stop is None:
        return None
    if not math.isfinite(stop) or stop <= 0:
        return "stop_price_invalid"
    if (side == "long" and stop >= entry) or (side == "short" and stop <= entry):
        return "stop_not_on_losing_side"
    if abs(entry - stop) / entry > max_stop_distance_fraction:
        return "stop_distance_implausible"
    return None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def implausible_levels(result: Mapping[str, Any], *, mark: float | None,
                       atr_pct: float | None) -> list[dict[str, Any]]:
    """Setup and decision levels outside the market band around ``mark``.

    Checks every viable ``*_setup`` (side from its name) and every mapping
    with a long/short ``action`` that states an entry. Without a mark there
    is nothing to compare with and nothing is reported here (the risk gate
    fails such a trade closed).
    """

    if mark is None:
        return []
    findings: list[dict[str, Any]] = []
    for path, mapping in _mappings(result):
        name = path.rsplit("/", 1)[-1]
        if name.endswith("_setup"):
            if mapping.get("viable") is False:
                continue
            side = "long" if name.startswith("long") else "short" if name.startswith("short") else ""
        else:
            action = mapping.get("action")
            side = action if action in ("long", "short") else ""
        entry = _number(mapping.get("entry_price"))
        if not side or entry is None:
            continue
        reason = level_violation(side, entry, _number(mapping.get("stop_price")), mark=mark, atr_pct=atr_pct)
        if reason is not None:
            findings.append({"path": f"{path}/entry_price", "value": entry, "reason": reason})
    return findings


def unsupported_numbers(result: Mapping[str, Any], pool: Sequence[float], *,
                        check_levels: bool) -> list[dict[str, Any]]:
    """Numbers stated as fact in ``result`` that ``pool`` does not contain.

    ``check_levels`` adds the top-level ``entry_price``/``stop_price`` of a
    decision draft (and of a review's revision) to the checked fields. Setup
    levels are never grounded by pool membership alone: when ``pool`` is an
    :class:`EvidencePool` with a price anchor, every setup and decision level
    must also lie inside the market band (:func:`implausible_levels`).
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
    if isinstance(pool, EvidencePool):
        known = {item["path"] for item in findings}
        findings.extend(item for item in implausible_levels(result, mark=pool.mark, atr_pct=pool.atr_pct)
                        if item["path"] not in known)
    return findings
