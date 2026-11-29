"""P7: the pre-trade guard returns a blueprint 3.4 RiskDecision, and the gateway journals every one."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from market_agent.execution import GuardDecision
from market_agent.execution.order_journal import KINDS, OrderJournal
from market_agent.execution.risk_guard import (
    OUTCOME_ALLOW,
    OUTCOME_REDUCE_ONLY,
    OUTCOME_REJECT,
    RISK_OUTCOMES,
    OrderInputs,
    PreTradeGuard,
    RiskDecision,
    RiskLimits,
    bound_order_inputs,
)
from market_agent.risk_engine.origin_trace import bound_order_context

T0 = 1_800_000_000.0
CONTRACT_FIELDS = {
    "allowed", "code", "message", "format", "intent_id", "outcome", "symbol", "size", "notional_usd", "leverage",
    "limits_checked", "reason_codes", "policy_version", "policy_hash", "timestamp",
}


def make_guard(tmp_path, **overrides):
    limits = RiskLimits(halt_path=str(tmp_path / "halt.json"), state_path=str(tmp_path / "state.json"),
                        policy_preset="testnet", policy_hash="f" * 64, **overrides)
    return PreTradeGuard(limits, clock=lambda: T0, strict=lambda: False)


def decide(guard, *, order=100.0, inputs=None, equity=10_000.0, leverage=3):
    with bound_order_inputs(inputs or OrderInputs(intent_id="i-1", side="long", entry_price=100.0)):
        return guard.check_risk_increase(symbol="btc", order_notional_usd=order,
                                         resulting_position_notional_usd=order, leverage=leverage,
                                         account_equity_usd=equity)


def test_allowed_decision_carries_the_whole_contract(tmp_path):
    decision = decide(make_guard(tmp_path, max_order_notional_usd=500.0))
    assert isinstance(decision, RiskDecision) and isinstance(decision, GuardDecision)
    assert (decision.allowed, decision.code) == (True, "allowed")
    assert decision.outcome == OUTCOME_ALLOW and decision.reason_codes == ()
    assert decision.intent_id == "i-1" and decision.symbol == "BTC"
    assert decision.size == pytest.approx(1.0) and decision.notional_usd == 100.0 and decision.leverage == 3
    assert decision.policy_version == "testnet@ffffffffffff" and decision.policy_hash == "f" * 64
    assert decision.timestamp == T0
    order_cap = [item for item in decision.limits_checked if item.name == "max_order_notional_usd"]
    assert order_cap and (order_cap[0].limit, order_cap[0].observed, order_cap[0].passed) == (500.0, 100.0, True)
    record = decision.as_dict()
    assert set(record) == CONTRACT_FIELDS
    assert json.loads(json.dumps(record)) == record, "the record is plain JSON"


def test_rejection_names_the_failed_limit_and_stops_there(tmp_path):
    decision = decide(make_guard(tmp_path, max_order_notional_usd=50.0, max_risk_orders_per_minute=6))
    assert decision.allowed is False and decision.outcome == OUTCOME_REJECT
    assert decision.reason_codes == ("order_notional_limit",) and decision.code == "order_notional_limit"
    last = decision.limits_checked[-1]
    assert (last.name, last.limit, last.observed, last.passed) == ("max_order_notional_usd", 50.0, 100.0, False)
    assert all(item.passed for item in decision.limits_checked[:-1])
    assert "max_risk_orders_per_minute" not in {item.name for item in decision.limits_checked}


def test_halt_is_reduce_only_allowed(tmp_path):
    guard = make_guard(tmp_path)
    guard.halt_switch.halt("drill")
    decision = decide(guard)
    assert decision.allowed is False and decision.outcome == OUTCOME_REDUCE_ONLY
    assert decision.code == "trading_halted"


def test_size_is_unknown_without_an_entry_price(tmp_path):
    decision = decide(make_guard(tmp_path), inputs=OrderInputs(side="long"))
    assert decision.size is None and decision.intent_id == ""


def test_outcomes_are_the_three_contract_values():
    assert RISK_OUTCOMES == ("allow", "reject", "reduce_only_allowed")


def test_plain_guard_decision_is_wrapped(tmp_path):
    limits = make_guard(tmp_path).limits
    wrapped = RiskDecision.from_guard_decision(GuardDecision(False, "governed_intent_missing", "no intent"),
                                               limits=limits, symbol="BTC", notional_usd=10.0, leverage=2,
                                               inputs=OrderInputs(intent_id="x", entry_price=5.0))
    assert wrapped.outcome == OUTCOME_REJECT and wrapped.reason_codes == ("governed_intent_missing",)
    assert wrapped.size == 2.0 and wrapped.intent_id == "x" and wrapped.policy_hash == "f" * 64
    assert RiskDecision.from_guard_decision(wrapped) is wrapped


def test_risk_decision_is_a_journal_kind():
    assert "risk_decision" in KINDS


class Reader:
    def get_position_snapshot(self, symbol):
        return {"symbol": "BTC", "size": 0.0, "notional_usd": 0.0, "account_equity_usd": 10_000.0}

    def get_mid_price(self, symbol):
        return 100.0

    def get_sz_decimals(self, symbol):
        return 3

    def get_market_spec(self, symbol):
        return {"max_leverage": 40, "only_isolated": False}


def make_executor(uma, tmp_path, guard):
    executor = uma.HyperliquidExecutor(Reader(), "BTC")
    executor.risk_guard = guard
    executor.order_journal = OrderJournal(tmp_path / "journal" / "orders.jsonl")
    executor.enabled = True
    executor._ensure_exchange = lambda: None
    executor._exchange = SimpleNamespace(
        market_open=lambda *args, **kwargs: {"status": "ok"},
        update_leverage=lambda *args, **kwargs: {"status": "ok"},
    )
    return executor


def _risk_entries(executor):
    return [entry for entry in executor.order_journal.iter_entries() if entry["kind"] == "risk_decision"]


@pytest.mark.parametrize("cap, allowed", [(1_000.0, True), (50.0, False)])
def test_gateway_journals_every_risk_decision(uma, tmp_path, cap, allowed):
    executor = make_executor(uma, tmp_path, make_guard(tmp_path, max_order_notional_usd=cap))
    with bound_order_context(intent_id="intent-7", stop_price=99.0):
        result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=3, reason="t")
    entries = _risk_entries(executor)
    assert len(entries) == 1
    payload = entries[0]["payload"]
    assert set(payload["decision"]) == CONTRACT_FIELDS
    assert payload["decision"]["allowed"] is allowed
    assert payload["decision"]["intent_id"] == "intent-7"
    assert payload["inputs"]["stop_price"] == 99.0 and payload["inputs"]["entry_price"] == 100.0
    assert result["risk_guard"]["outcome"] == ("allow" if allowed else "reject")
    assert executor.order_journal.verify().ok


def test_policy_unavailable_is_journaled_as_a_risk_decision(uma, tmp_path):
    executor = make_executor(uma, tmp_path, make_guard(tmp_path))
    executor.risk_guard = None

    def refuse():
        raise RuntimeError("policy refused")

    executor._get_risk_guard = refuse
    result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=3, reason="t")
    assert result["accepted"] is False
    payload = _risk_entries(executor)[0]["payload"]
    assert payload["decision"]["code"] == "policy_unavailable"
    assert payload["decision"]["outcome"] == "reject" and set(payload["decision"]) == CONTRACT_FIELDS


def test_governed_guard_answers_are_journaled_as_risk_decisions(uma, tmp_path):
    from market_agent.convergence.intent import GovernedIntentGuard

    limits = make_guard(tmp_path).limits
    guard = GovernedIntentGuard(limits, intent_source=lambda: None, clock=lambda: T0)
    executor = make_executor(uma, tmp_path, guard)
    result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=3, reason="t")
    assert result["risk_guard"]["code"] == "governed_intent_missing"
    assert result["risk_guard"]["outcome"] == "reject"
    assert set(_risk_entries(executor)[0]["payload"]["decision"]) == CONTRACT_FIELDS


def test_metrics_accept_the_risk_decision(tmp_path):
    from market_agent.ops import trader_metrics

    trader_metrics.record_guard_decision(decide(make_guard(tmp_path, max_order_notional_usd=50.0)))
