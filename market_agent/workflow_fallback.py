"""One-way fallback decisions for model availability failures.

This is the per-call rung (next lower tier, local knowledge, abstention).
The per-run rung is the REL-08 degradation ladder in
:mod:`market_agent.workflow_degradation`: calls that end here as failures
are observed by the graph and raise the provider error rate the ladder reads.
Neither layer can skip the risk gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

from market_agent.local_knowledge_base import LocalKnowledgeAnswer, LocalKnowledgeBase
from market_agent.workflow_agent_contracts import ModelTier


@dataclass(frozen=True, slots=True)
class Downgrade:
    tier: ModelTier


@dataclass(frozen=True, slots=True)
class UseLocalKnowledge:
    pass


@dataclass(frozen=True, slots=True)
class Abstain:
    conclusion: str = "不知道"

    def __post_init__(self) -> None:
        if self.conclusion != "不知道":
            raise ValueError('fallback abstention conclusion must be exactly "不知道"')


DowngradeGate = Callable[[str | None, ModelTier], bool]
"""``(run prompt digest, candidate tier) -> may that tier serve as a downgrade``."""


class FallbackPolicy:
    """Return only the next lower tier, local knowledge, or the fixed abstention."""

    def __init__(
        self, permitted_tiers: Iterable[ModelTier], *, knowledge_base: LocalKnowledgeBase | None = None,
        disabled_downgrades: Iterable[ModelTier] = (),
        downgrade_gate: DowngradeGate | None = None,
    ) -> None:
        self._tiers = tuple(permitted_tiers)
        # AGT-10: tiers whose model has no evaluation report for the run's
        # prompt digest never serve as a downgrade target (strict mode).
        # ``disabled_downgrades`` is a fixed list; ``downgrade_gate`` decides
        # per call with the digest the run pinned, so an activation, rollback
        # or canary is honoured without a restart.
        self._disabled = frozenset(ModelTier(item) for item in disabled_downgrades)
        self._gate = downgrade_gate
        if len(set(self._tiers)) != len(self._tiers):
            raise ValueError("fallback model tiers cannot repeat")
        expected_order = tuple(tier for tier in (ModelTier.SOL, ModelTier.TERRA, ModelTier.LUNA) if tier in self._tiers)
        if self._tiers != expected_order:
            raise ValueError("fallback model tiers must be in strict descending order")
        self._knowledge_base = knowledge_base

    def next(self, current_tier: ModelTier | str | None, failure: Any, *,
             prompt_digest: str | None = None) -> Downgrade | UseLocalKnowledge | Abstain:
        del failure  # Failure classification belongs to retry policy; fallback order is fixed.
        if current_tier is None or current_tier == "local_knowledge":
            return Abstain()
        try:
            current = ModelTier(current_tier)
        except ValueError:
            return Abstain()
        if current not in self._tiers:
            return Abstain()
        current_index = self._tiers.index(current)
        for candidate in self._tiers[current_index + 1:]:
            if candidate not in self._disabled and self._gate_allows(prompt_digest, candidate):
                return Downgrade(candidate)
        if self._knowledge_base is not None:
            return UseLocalKnowledge()
        return Abstain()

    def _gate_allows(self, prompt_digest: str | None, tier: ModelTier) -> bool:
        if self._gate is None:
            return True
        try:
            return self._gate(prompt_digest, tier) is True
        except Exception:
            return False  # an unreadable gate disables the downgrade (fail closed)

    def resolve_local_knowledge(self, query: str) -> LocalKnowledgeAnswer | None:
        if self._knowledge_base is None:
            return None
        return self._knowledge_base.lookup(query)
