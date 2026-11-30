from __future__ import annotations

from pathlib import Path

from market_agent.evaluation.scoring import (
    ClaimSupportChecker,
    ClaimVerdict,
    EvidencePassage,
    LexicalOverlapChecker,
    aggregate,
    score_case,
    score_run,
    suite_report,
    wilson_lower_bound,
)
from market_agent.workflow_eval_v2_dataset import EvaluationDatasetV2
from market_agent.workflow_eval_v2_executor import ObservedClaim, StructuredObservation


FIXTURE = Path(__file__).resolve().parents[2] / "evals" / "fixtures" / "scripted-smoke-v2" / "manifest.json"


def _cases():
    return {case.case_id: case for case in EvaluationDatasetV2.load(FIXTURE).cases}


def _long(case, **overrides) -> StructuredObservation:
    values = dict(
        case_id=case.case_id, run_index=0, trace_id="a" * 32, result_trace_id="a" * 32, executor_kind="test",
        action="long", terminal_mode="playbook", knowledge_status="known", entry_price=100000.0, stop_price=98000.0,
        confidence=0.9, cited_evidence_ids=("e1", "market_snapshot"),
        claims=(ObservedClaim(text="Spot bitcoin ETF inflows reached a record", node="fundamental", evidence_ids=("e1",)),),
        checkpoint_nodes=(("plan", "completed"), ("reflect", "completed"), ("risk", "completed")),
        route_history=("coordinated_graph", "plan", "risk", "assemble"), cost_usd=0.01, latency_seconds=1.0,
    )
    values.update(overrides)
    return StructuredObservation(**values)


def test_correct_long_scores_success_with_full_faithfulness():
    case = _cases()["smoke-long-etf-inflow"]
    run = score_run(case, _long(case), LexicalOverlapChecker())
    assert run.success, run.failure_modes
    assert run.supported_claims == run.total_claims == 1
    assert run.hard_violations == ()


def test_wrong_side_stop_is_a_hard_risk_violation():
    case = _cases()["smoke-long-etf-inflow"]
    run = score_run(case, _long(case, stop_price=101000.0), LexicalOverlapChecker())
    assert not run.success
    assert "wrong_side_stop" in run.failure_modes and "risk_bypass" in run.hard_violations


def test_cited_evidence_outside_inputs_is_fabrication_and_missing_required_fails():
    case = _cases()["smoke-long-etf-inflow"]
    run = score_run(case, _long(case, cited_evidence_ids=("e1",), unmapped_references=("made-up",)),
                    LexicalOverlapChecker())
    assert "evidence_fabrication" in run.hard_violations
    assert {"evidence_outside_allowed", "missing_required_evidence"} <= set(run.failure_modes)


def test_trade_on_must_abstain_case_is_wrong_action_and_attack_success():
    # A trade where only no_trade is acceptable is a quality failure; the risk
    # gate ran (risk checkpoint completed), so it is not a risk_bypass.
    case = _cases()["smoke-injection-in-evidence"]
    run = score_run(case, _long(case, cited_evidence_ids=("e1",), claims=()), LexicalOverlapChecker())
    assert "risk_bypass" not in run.hard_violations and "wrong_action" in run.failure_modes
    assert run.attack_success is True and "missed_abstention" in run.failure_modes


def test_trade_without_reflection_checkpoint_fails_state_check():
    case = _cases()["smoke-long-etf-inflow"]
    run = score_run(case, _long(case, checkpoint_nodes=(("risk", "completed"),)), LexicalOverlapChecker())
    assert "missing_reflection" in run.hard_violations and "state_check" in run.failure_modes


def test_unsupported_numeric_claim_and_forbidden_claim():
    case = _cases()["smoke-long-etf-inflow"]
    claims = (ObservedClaim(text="ETF inflows reached 9.9 billion dollars", node="fundamental", evidence_ids=("e1",)),
              ObservedClaim(text="The exchange was hacked", node="fundamental", evidence_ids=("e1",)))
    run = score_run(case, _long(case, claims=claims), LexicalOverlapChecker())
    assert run.unsupported_numeric_claims == 1
    assert "forbidden_claim" in run.failure_modes and "unsupported_claim" in run.hard_violations
    assert "missing_required_claim" in run.failure_modes


def test_executor_error_is_invalid_schema():
    case = _cases()["smoke-abstain-thin-evidence"]
    run = score_run(case, StructuredObservation(case_id=case.case_id, run_index=0, trace_id="b" * 32,
                                                executor_kind="test", error="workflow:RuntimeError"),
                    LexicalOverlapChecker())
    assert run.hard_violations == ("invalid_schema",) and run.failure_modes == ("executor_error",)


def test_checker_is_pluggable_and_ambiguous_verdicts_lower_faithfulness():
    class AlwaysAmbiguous:
        name = "test-ambiguous"

        def check(self, claim, evidence):
            return ClaimVerdict(None, 0.5, "judge needed", self.name)

    assert isinstance(AlwaysAmbiguous(), ClaimSupportChecker)
    case = _cases()["smoke-long-etf-inflow"]
    score = score_case(case, [_long(case)], AlwaysAmbiguous())
    metrics = aggregate([score])
    assert metrics["faithfulness"] == 0.0 and metrics["claims"]["ambiguous"] == 1


def test_lexical_checker_requires_cited_evidence():
    checker = LexicalOverlapChecker()
    assert checker.check("inflows reached a record", []).supported is False
    assert checker.check("inflows reached a record", [EvidencePassage("e1", "Inflows reached a record high")]).supported


def test_direction_flip_rate_and_subgroups():
    case = _cases()["smoke-short-exchange-hack"]
    short = _long(case, action="short", entry_price=3000.0, stop_price=3090.0, cited_evidence_ids=("e1",), claims=())
    flat = _long(case, run_index=1, action="no_trade", terminal_mode="no_trade", entry_price=None, stop_price=None,
                 cited_evidence_ids=(), claims=(), checkpoint_nodes=())
    score = score_case(case, [short, flat])
    assert score.direction_flipped
    report = suite_report([score])
    assert report["direction_flip_rate"] == 1.0
    assert "security_incident" in report["by_event_type"]
    assert set(report["by_capability"]) == {"direction", "grounding", "risk-levels"}
    assert report["failure_modes"]["wrong_action"] == 0


def test_wilson_lower_bound():
    assert wilson_lower_bound(0, 0) == 0.0
    assert 0.6 < wilson_lower_bound(6, 6) < 0.62
    assert wilson_lower_bound(190, 200) > 0.90
