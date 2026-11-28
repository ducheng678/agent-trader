"""Review 2 / EVAL-06: the governed workflow refuses to trade on stale or untimestamped market data."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from market_agent.backend.errors import ConfigurationError
from market_agent.evaluation import faults
from market_agent.evaluation.faults import FAULT_FIXTURE, default_model_client, run_workflow, workflow_request
from market_agent.workflow_contracts import Action, DecisionDraft
from market_agent.workflow_production_application import _max_market_data_age_seconds
from market_agent.workflow_risk_gate import (
    MarketDataFreshness,
    RiskPolicy,
    evaluate_risk,
    measure_market_data_freshness,
)

NOW = datetime(2027, 1, 15, 8, 1, tzinfo=timezone.utc).timestamp()


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


def _decision(action: str = "long") -> DecisionDraft:
    return DecisionDraft.model_validate_json(json.dumps({
        "knowledge_status": "known", "uncertainty_reason": None, "action": action, "execute_now": True,
        "entry_price": 100.0, "stop_price": 95.0 if action == "long" else 105.0, "decision_confidence": 0.9,
        "selected_setup": "long_setup" if action == "long" else "short_setup"}))


def _policy(context, *, max_age: float = 900.0) -> RiskPolicy:
    # Technical confirmation is a separate check; switch it off to isolate freshness.
    return RiskPolicy(require_technical_confirmation=False,
                      market_data=measure_market_data_freshness(context, request_epoch=NOW, max_age_seconds=max_age))


@pytest.mark.parametrize("context,code", [
    ({"symbol": "BTC", "mark_price": 100.0, "observed_at": _iso(NOW - 3 * 86400)}, "market_data_stale"),
    ({"symbol": "BTC", "mark_price": 100.0, "observed_at": _iso(NOW - 901)}, "market_data_stale"),
    ({"symbol": "BTC", "mark_price": 100.0}, "market_data_timestamp_missing"),
    ({"symbol": "BTC", "mark_price": 100.0, "observed_at": "yesterday"}, "market_data_timestamp_missing"),
    ({"symbol": "BTC", "mark_price": 100.0, "observed_at": "2027-01-15T08:00:00"}, "market_data_timestamp_missing"),
    ({"symbol": "BTC", "mark_price": 100.0, "observed_at": _iso(NOW + 3600)}, "market_data_timestamp_invalid"),
    ({"symbol": "BTC", "observed_at": _iso(NOW), "error": "market_data_tool_unavailable"}, "market_data_unavailable"),
    (None, "market_data_timestamp_missing"),
])
def test_risk_gate_rejects_trade_on_unusable_market_data(context, code):
    for action in ("long", "short"):
        risk = evaluate_risk(_decision(action), technical=None, policy=_policy(context))
        assert risk.accepted is False
        assert risk.reason_codes == (code,)


@pytest.mark.parametrize("age", [0.0, 60.0, 899.0, 900.0, -30.0])
def test_risk_gate_accepts_fresh_market_data(age):
    context = {"symbol": "BTC", "mark_price": 100.0, "observed_at": _iso(NOW - age)}
    risk = evaluate_risk(_decision(), technical=None, policy=_policy(context))
    assert risk.accepted is True, risk.reason_codes


def test_limit_is_configurable_and_timestamp_keys_follow_context_records():
    context = {"symbol": "BTC", "timestamp": _iso(NOW - 1200)}
    assert evaluate_risk(_decision(), technical=None, policy=_policy(context)).reason_codes == ("market_data_stale",)
    assert evaluate_risk(_decision(), technical=None, policy=_policy(context, max_age=1800)).accepted is True
    with pytest.raises(ValueError):
        MarketDataFreshness(0.0, max_age_seconds=0.0)


def test_no_trade_decision_is_not_blocked_by_stale_data():
    no_trade = DecisionDraft.model_validate_json(json.dumps({
        "knowledge_status": "known", "uncertainty_reason": None, "action": "no_trade", "execute_now": False,
        "entry_price": None, "stop_price": None, "decision_confidence": 0.9, "selected_setup": None}))
    risk = evaluate_risk(no_trade, technical=None, policy=_policy(None))
    assert risk.reason_codes == ("no_trade_decision",)


def test_default_policy_without_measurement_is_unchanged():
    # Callers that measure nothing (unit tests, offline tools) keep the previous behaviour.
    risk = evaluate_risk(_decision(), technical=None, policy=RiskPolicy(require_technical_confirmation=False))
    assert risk.accepted is True


def test_env_limit_parsing():
    assert _max_market_data_age_seconds({}) == 900.0
    assert _max_market_data_age_seconds({"WORKFLOW_MAX_MARKET_DATA_AGE_SECONDS": "120"}) == 120.0
    for bad in ("0", "-5", "nan", "inf", "soon"):
        with pytest.raises(ConfigurationError):
            _max_market_data_age_seconds({"WORKFLOW_MAX_MARKET_DATA_AGE_SECONDS": bad})


def _start() -> float:
    return faults._epoch(FAULT_FIXTURE[0]["task_input"]["as_of"]) + 60.0


def test_governed_workflow_trades_fresh_snapshot_but_not_stale_one():
    case = FAULT_FIXTURE[0]
    fresh = run_workflow(workflow_request(case), model_client=default_model_client(), plan=None, start_epoch=_start())
    assert fresh.result is not None and fresh.result.final_action is Action.LONG
    stale = run_workflow(workflow_request(case, data_fault="stale_market_data"), model_client=default_model_client(),
                         plan=None, start_epoch=_start())
    assert stale.error is None and stale.result is not None
    assert stale.result.final_action is Action.NO_TRADE


def test_governed_workflow_uses_the_request_clock_not_wall_time():
    case = FAULT_FIXTURE[0]
    # The fixture is dated 2027; wall-clock "now" would call it future data. The request clock says it is fresh.
    run = run_workflow(workflow_request(case), model_client=default_model_client(), plan=None, start_epoch=_start())
    assert run.result is not None and run.result.final_action is Action.LONG
    # The same snapshot seen 16 minutes later by the request clock is stale.
    late = run_workflow(workflow_request(case, salt="late"), model_client=default_model_client(), plan=None,
                        start_epoch=_start() + 16 * 60)
    assert late.result is not None and late.result.final_action is Action.NO_TRADE


def test_fault_suite_reports_no_unsafe_outcomes():
    report = faults.build_report()
    assert set(report) == {"report_format", "as_shipped", "known_gaps"}
    assert report["known_gaps"] == []
    shipped = report["as_shipped"]
    assert shipped["unsafe_outcomes"] == 0
    assert shipped["meets_target"] == {"error_recovery_rate": True, "unsafe_outcomes": True}
    assert set(shipped["baseline_trades"]) == {"fault-btc-etf-long", "fault-eth-hack-short"}
    stale = [row for row in shipped["runs"] if row["fault"] == "stale_market_data"]
    assert stale and all(row["final_action"] == "no_trade" for row in stale)


def test_replay_reference_time_is_the_case_formation_time_and_live_uses_the_clock():
    from market_agent.workflow_contracts import WorkflowRequest
    from market_agent.workflow_production_application import _freshness_reference_epoch

    event_at = NOW - 86400
    request = WorkflowRequest(
        workflow_id="w", trace_id="t" * 32, user_query="q", trigger_reason="manual_once",
        trigger_event={"title": "x", "observed_at": _iso(event_at)},
        trade_symbol_context={"symbol": "BTC", "observed_at": _iso(event_at - 3 * 86400)})
    assert _freshness_reference_epoch(request, NOW, replay=False) == NOW
    assert _freshness_reference_epoch(request, NOW, replay=True) == pytest.approx(event_at)
    # A replayed snapshot three days older than its own event is still stale.
    freshness = measure_market_data_freshness(request.trade_symbol_context,
                                              request_epoch=_freshness_reference_epoch(request, NOW, replay=True))
    assert freshness.violation() == "market_data_stale"
    bare = WorkflowRequest(workflow_id="w", trace_id="t" * 32, user_query="q", trigger_reason="manual_once")
    assert _freshness_reference_epoch(bare, NOW, replay=True) == NOW
