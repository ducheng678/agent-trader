"""Plug the claim-support judge into the evaluation runner.

The runner (``market_agent.evaluation.scoring``) checks one claim at a time
and expects ``scoring.ClaimVerdict(supported, score, reason, checker)``. The
judge (``market_agent.evaluation.judge``) checks a batch of claims against an
evidence mapping and returns ``judge_types.ClaimVerdict``. This adapter maps
one onto the other:

- ``supported`` -> ``True`` (score 1.0)
- ``contradicted`` -> ``False`` (score 0.0)
- ``not_supported`` -> ``False`` (score 0.0); the runner's ambiguous ``None``
  is reserved for checkers that report uncertainty explicitly.

Use it from the CLI::

    python -m market_agent.evaluation_cli run ... \\
        --claim-checker market_agent.evaluation.judge_adapter:judge_claim_checker
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from market_agent.evaluation import judge as _judge
from market_agent.evaluation.scoring import ClaimVerdict, EvidencePassage


class JudgeClaimChecker:
    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.name = f"judge:{type(inner).__name__}"

    def check(self, claim: str, evidence: Sequence[EvidencePassage]) -> ClaimVerdict:
        mapping: Mapping[str, str] = {item.evidence_id: item.text for item in evidence}
        verdicts = list(self._inner.check([claim], mapping) or [])
        if not verdicts:
            return ClaimVerdict(supported=None, score=0.5, reason="judge returned no verdict", checker=self.name)
        verdict = verdicts[0]
        label = str(getattr(verdict, "verdict", "") or "")
        reason = str(getattr(verdict, "reason", "") or label)
        if label == "supported":
            return ClaimVerdict(supported=True, score=1.0, reason=reason, checker=self.name)
        return ClaimVerdict(supported=False, score=0.0, reason=reason or label, checker=self.name)


def judge_claim_checker(**_: Any) -> JudgeClaimChecker:
    """Model judge when ANTHROPIC_API_KEY is set, the offline judge otherwise."""
    return JudgeClaimChecker(_judge.build_claim_checker())
