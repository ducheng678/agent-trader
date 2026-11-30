from __future__ import annotations

from market_agent.evaluation.judge_adapter import JudgeClaimChecker, judge_claim_checker
from market_agent.evaluation.judge_types import ClaimVerdict as JudgeVerdict
from market_agent.evaluation.scoring import ClaimSupportChecker, EvidencePassage


class Fixed:
    def __init__(self, label):
        self.label = label
        self.seen = None

    def check(self, claims, evidence):
        self.seen = (list(claims), dict(evidence))
        return [JudgeVerdict(claim=claims[0], verdict=self.label, evidence_ids=tuple(evidence), reason="r")]


def test_adapter_maps_judge_verdicts_onto_runner_verdicts():
    evidence = [EvidencePassage(evidence_id="ev1", text="CPI rose 0.4%")]
    for label, expected in (("supported", True), ("contradicted", False), ("not_supported", False)):
        inner = Fixed(label)
        verdict = JudgeClaimChecker(inner).check("CPI rose 0.4%", evidence)
        assert verdict.supported is expected
        assert inner.seen == (["CPI rose 0.4%"], {"ev1": "CPI rose 0.4%"})


def test_factory_builds_a_runner_compatible_checker_offline(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    checker = judge_claim_checker()
    assert isinstance(checker, ClaimSupportChecker)
    result = checker.check("CPI rose 0.4%", [EvidencePassage(evidence_id="ev1", text="CPI rose 0.4% in October")])
    assert result.supported in (True, False, None)
