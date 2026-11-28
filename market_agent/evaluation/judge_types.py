"""Shared types for claim-support checking (EVAL-04).

The evaluation runner (``market_agent.evaluation.scoring``) imports these to
plug a judge into the faithfulness metric. Any checker, model-backed or
deterministic, implements :class:`ClaimSupportChecker`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, runtime_checkable

Verdict = Literal["supported", "contradicted", "not_supported"]
VERDICTS: tuple[Verdict, ...] = ("supported", "contradicted", "not_supported")

PairwiseWinner = Literal["a", "b", "draw"]


@dataclass(frozen=True, slots=True)
class ClaimVerdict:
    """The judge's decision for one claim against the cited evidence.

    ``evidence_ids`` lists only ids that were supplied to the checker; a
    checker must never return an id it was not given.
    """

    claim: str
    verdict: Verdict
    evidence_ids: tuple[str, ...] = field(default_factory=tuple)
    reason: str = ""

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"unknown claim verdict: {self.verdict!r}")
        object.__setattr__(self, "evidence_ids", tuple(self.evidence_ids))


@runtime_checkable
class ClaimSupportChecker(Protocol):
    """Decide, per claim, whether the evidence supports it.

    ``evidence`` maps evidence id to its text. The result has one verdict per
    claim, in the same order as ``claims``.
    """

    def check(self, claims: Sequence[str], evidence: Mapping[str, str]) -> Sequence[ClaimVerdict]: ...


def faithfulness(verdicts: Sequence[ClaimVerdict]) -> float | None:
    """Supported claims over all claims; ``None`` when there are no claims."""

    if not verdicts:
        return None
    return sum(item.verdict == "supported" for item in verdicts) / len(verdicts)


@dataclass(frozen=True, slots=True)
class PairwiseResult:
    """Outcome of comparing two candidate outputs in both presentation orders."""

    winner: PairwiseWinner
    forward: PairwiseWinner
    reverse: PairwiseWinner
    reason: str = ""
