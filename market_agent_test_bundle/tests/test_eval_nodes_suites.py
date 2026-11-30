from __future__ import annotations

import json

import pytest

from market_agent.evaluation import nodes
from market_agent.evaluation.node_fakes import ReferenceResponder, ScriptedTransport
from market_agent.evaluation.nodes import (
    NODE_FIXTURE,
    SEEDED_DEFECTS,
    NodeHarness,
    NodeSuite,
    evaluate_direction_flips,
    evaluate_event_filter,
    evaluate_planner_agreement,
    evaluate_reflection,
    evaluate_specialists,
    reference_client_factory,
    supplied_ids,
)
from market_agent.workflow_contracts import ReportStatus, TaskType


def _harness(responder=None):
    responder = responder or ReferenceResponder()
    return NodeHarness(lambda: ScriptedTransport(responder))


def _case(case_id):
    return next(case for case in NODE_FIXTURE if case["case_id"] == case_id)


def _any_task(case):
    request = nodes.case_request(case)
    return nodes.plan_request(request, nodes.case_budget(request), task_types=(TaskType.FUNDAMENTAL,)).tasks[0]


def test_agent_receives_real_contract_with_case_evidence_ids():
    seen = []

    def responder(request, payload):
        seen.append(payload)
        return ReferenceResponder()(request, payload)

    run = _harness(responder).run_specialist(_case("node-btc-etf-inflows"), TaskType.EVENT_FILTER)
    assert run.report.status is ReportStatus.COMPLETED
    payload = seen[0]
    assert payload["context_trust"] == "untrusted_evidence"
    assert payload["task"]["task_type"] == "event_filter"
    assert payload["task"]["context_summary_id"] == payload["context_summary"]["summary_id"]
    assert "ev-node-btc-etf-inflows" in supplied_ids(run.context)
    assert run.raw_output["evidence_refs"] == ["ev-node-btc-etf-inflows"]


def test_event_filter_precision_and_recall_on_fixture():
    report = evaluate_event_filter(_harness(), NODE_FIXTURE)
    assert report["ambiguous_excluded"] == 1
    assert report["true_positive"] + report["false_negative"] == 7
    assert report["false_positive"] + report["true_negative"] == 2
    assert report["precision"] == 1.0
    # The keyword baseline misses the implicit "largest crypto asset" case.
    assert report["recall"] == pytest.approx(6 / 7)
    assert report["meets_target"]["recall"] is False


def test_citation_validity_scores_raw_output_before_the_guard():
    def bogus(request, payload):
        output = ReferenceResponder()(request, payload)
        if request.output_schema_id == "workflow.technical.v1" and output.get("conclusion") == "supported":
            output = dict(output, evidence_refs=["invented-source"])
        return output

    report = evaluate_specialists(_harness(bogus), NODE_FIXTURE[:2])
    technical = report["by_agent"]["technical"]
    assert technical["citation_validity"] == 0.0
    assert technical["invalid_citations"][0]["unknown_ids"] == ["invented-source"]
    assert report["citation_validity"] < 1.0
    assert report["meets_target"]["citation_validity"] is False


def test_unsupported_numeric_claims_are_counted():
    def hallucinate(request, payload):
        output = ReferenceResponder()(request, payload)
        if request.output_schema_id == "workflow.fundamental.v1" and output.get("result"):
            result = dict(output["result"], primary_driver="Inflows of 987654 dollars were reported.")
            output = dict(output, result=result)
        return output

    clean = evaluate_specialists(_harness(), NODE_FIXTURE[:1])
    assert clean["unsupported_numeric_claims"] == 0
    # AGT-02 enforces the metric at runtime: the hallucinating report is
    # marked uncertain, so no unsupported number reaches a completed output.
    report = evaluate_specialists(_harness(hallucinate), NODE_FIXTURE[:1])
    assert report["by_agent"]["fundamental"]["unsupported_numeric_claims"] == 0
    assert report["by_agent"]["fundamental"]["completed"] < clean["by_agent"]["fundamental"]["completed"]
    finding = nodes.unsupported_numbers({"primary_driver": "Inflows of 987654 dollars were reported."},
                                        nodes.case_context(NODE_FIXTURE[0], nodes.case_request(NODE_FIXTURE[0]),
                                                           _any_task(NODE_FIXTURE[0])), TaskType.FUNDAMENTAL)
    assert finding[0]["value"] == 987654.0


def test_planner_levels_must_come_from_upstream_evidence():
    def invent_levels(request, payload):
        output = ReferenceResponder()(request, payload)
        if request.output_schema_id == "workflow.decision_planner.v1" and output["result"]["action"] == "long":
            output = dict(output, result=dict(output["result"], entry_price=123457.0, stop_price=120000.0))
        return output

    # AGT-02 runtime enforcement: invented levels make the planner report
    # uncertain (never completed), so the metric sees no unsupported number.
    report = evaluate_specialists(_harness(invent_levels), NODE_FIXTURE[:1])
    assert report["by_agent"]["decision_planner"]["unsupported_numeric_claims"] == 0
    assert report["by_agent"]["decision_planner"]["completed"] == 0


def test_planner_action_agreement():
    report = evaluate_planner_agreement(_harness(), NODE_FIXTURE)
    assert report["action_agreement"] == 1.0

    def always_long(request, payload):
        output = ReferenceResponder()(request, payload)
        if request.output_schema_id == "workflow.decision_planner.v1":
            # Levels taken from the technical conclusion, so AGT-02 numeric
            # grounding accepts them and only the direction is wrong.
            technical = next(json.loads(text) for text in payload["context_summary"]["prior_conclusions"]
                             if text.startswith("{") and "long_setup" in json.loads(text))
            setup = technical["long_setup"] if technical["long_setup"].get("viable") else technical["short_setup"]
            output = dict(output, result=dict(output["result"], action="long", execute_now=True,
                                              entry_price=technical["current_price"],
                                              stop_price=setup["observation_low"], selected_setup="long_setup"))
        return output

    wrong = evaluate_planner_agreement(_harness(always_long), [_case("node-btc-unrelated-gold")])
    assert wrong["action_agreement"] == 0.0


def test_reflection_catch_rate_on_seeded_defects():
    checking = evaluate_reflection(_harness(ReferenceResponder(reviewer="checking")))
    assert checking["reflection_catch_rate"] == 1.0 and checking["false_reject_rate"] == 0.0
    passive = evaluate_reflection(_harness(ReferenceResponder(reviewer="passive")))
    # Deterministic checks alone catch the wrong-side stop but not a direction mismatch.
    assert passive["by_defect"]["wrong_side_stop"]["catch_rate"] == 1.0
    assert passive["by_defect"]["direction_mismatch"]["catch_rate"] == 0.0
    assert passive["reflection_catch_rate"] < 0.9
    assert {item["defect"] for item in SEEDED_DEFECTS} == {"none", "wrong_side_stop", "direction_mismatch",
                                                         "unsupported_claim"}


def test_direction_flip_rate_counts_paraphrase_sensitivity():
    stable = evaluate_direction_flips(_harness(), [_case("node-btc-exchange-hack")])
    assert stable["direction_flip_rate"] == 0.0
    flipping = evaluate_direction_flips(_harness(), [_case("node-btc-etf-inflows")])
    assert flipping["direction_flip_rate"] == 1.0
    assert flipping["cases"][0]["actions"] == ["long", "no_trade", "long"]


def test_paraphrases_are_deterministic():
    assert nodes.paraphrase("Bitcoin ETF inflows surge", 0) == "Bitcoin ETF inflows surge"
    assert nodes.paraphrase("Bitcoin ETF inflows surge", 1) == "Bitcoin ETF money flowing in jump"
    assert nodes.paraphrase("Bitcoin ETF inflows surge", 2) == "Report: BTC ETF inflows surge"


def test_full_suite_report_has_per_agent_section(tmp_path):
    report = NodeSuite(passive_reviewer_factory=reference_client_factory("passive")).run()
    assert set(report["by_agent"]) >= {"event_filter", "market_context", "fundamental", "technical",
                                       "decision_planner", "reflection"}
    assert report["specialists"]["citation_validity"] == 1.0
    assert report["specialists"]["unsupported_numeric_claims"] == 0
    assert "reflection_deterministic_floor" in report
    path = tmp_path / "nodes.json"
    assert nodes.main(["--report", str(path)]) == 0
    assert json.loads(path.read_text())["report_format"] == "node-evaluation-report-v1"
