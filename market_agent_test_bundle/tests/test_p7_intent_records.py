"""TradeIntent records for live-engine (legacy) decisions (blueprint 3.4)."""

from __future__ import annotations

import time

import pytest

import test_unified_market_agent_state_machine as sm
from market_agent.convergence.intent import GovernedIntentGuard, legacy_trade_intent
from market_agent.execution.gateway.base import ExecutorBase
from market_agent.execution.order_journal import KINDS, OrderJournal
from market_agent.execution.risk_guard import RiskLimits

FLAT = {
    "known": True, "account_address": "0xabc", "network": "mainnet", "symbol": "BTC", "side": "flat", "size": 0.0,
    "entry_price": 0.0, "mid_price": 100000.0, "notional_usd": 0.0, "leverage": 0.0, "max_leverage": 20,
    "remaining_capital_usd": 1000.0, "available_margin_usd": 1000.0, "withdrawable_usd": 1000.0, "margin_used": 0.0,
}
LONG = dict(FLAT, side="long", size=0.1, entry_price=100000.0, notional_usd=10000.0, leverage=5.0)


class RecordingExecutor(sm.FakeExecutor):
    def __init__(self, reader, symbol, journal):
        super().__init__(reader, symbol)
        self.order_journal = journal
        self.seen_intent_ids: list[str] = []

    def _get_order_journal(self):
        return self.order_journal

    def execute_management(self, decision, plan_name=None, trigger_confidence_raw=None, **kwargs):
        self.seen_intent_ids.append(getattr(self, "intent_id", ""))
        return super().execute_management(decision, plan_name, trigger_confidence_raw, **kwargs)


@pytest.fixture
def agent_for(uma, tmp_path, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")

    def build(snapshot):
        journal = OrderJournal(tmp_path / "orders.jsonl")
        journal.append("order", {"symbol": "BTC", "phase": "completed", "outcome": {"accepted": True}},
                       exchange_response=[{"status": "filled"}])
        reader = sm.FakeReader(symbol_snapshots=[dict(snapshot)])
        executor = RecordingExecutor(reader, "BTC", journal)
        agent = sm.make_agent(uma, reader=reader, executor=executor)
        agent.approval_gateway = None
        agent._remember_security_guardian_context(
            "passive_event_trigger", {"source": "sec", "item_id": "ev-1", "title": "t"}, [])
        agent._decision_inputs = {"context_fetched_at": 1_800_000_000.0}
        return agent, executor, journal

    return build


def _long(uma):
    return uma.ManagementDecision(action="long", close_fraction=0.0, new_notional_usd=1000.0, entry_price=100000.0,
                                  stop_loss_price=99000.0, planned_max_loss_usd=10.0, leverage=2, margin_basis_usd=0.0)


def _intents(journal):
    return [entry for entry in journal.iter_entries() if entry["kind"] == "trade_intent"]


def test_trade_intent_is_a_journal_kind_and_the_gateway_has_an_intent_id_attribute():
    assert "trade_intent" in KINDS
    assert ExecutorBase.intent_id == ""


def test_an_order_leading_decision_journals_a_legacy_trade_intent(uma, agent_for):
    agent, executor, journal = agent_for(FLAT)
    before = time.time()
    result = agent.execute_management_decision(_long(uma), "position_management_now")
    assert result["accepted"] is True
    [entry] = _intents(journal)
    payload = entry["payload"]
    assert payload["source"] == "legacy" and payload["harness_receipt"] is None
    assert payload["format"] == "legacy-trade-intent-v1"
    assert len(payload["intent_id"]) == 64 and payload["intent_id"] == result["trade_intent_id"]
    assert before + 119.0 <= payload["expires_at"] <= time.time() + 120.0
    assert payload["symbol"] == "BTC" and payload["action"] == "long"
    assert payload["entry_price"] == 100000.0 and payload["stop_price"] == 99000.0
    snapshot_ids = payload["data_snapshot_ids"]
    assert snapshot_ids[0] == "event:ev-1"
    assert any(item.startswith("decision_context@") for item in snapshot_ids)
    assert any(item.startswith("position:BTC:flat:0@") for item in snapshot_ids)
    assert any(item.startswith("mid:100000@") for item in snapshot_ids)
    assert payload["evidence_refs"] == ["ev-1"]
    # The gateway order context carries the intent ID for the call, and only for it.
    assert executor.seen_intent_ids == [payload["intent_id"]]
    assert "intent_id" not in executor.__dict__


def test_exits_also_record_an_intent(uma, agent_for):
    agent, executor, journal = agent_for(LONG)
    agent.execute_management_decision(sm.make_management_decision(uma, action="close", close_fraction=1.0), "close_now")
    assert [entry["payload"]["action"] for entry in _intents(journal)] == ["close"]
    assert executor.seen_intent_ids == [_intents(journal)[0]["payload"]["intent_id"]]


def test_an_expired_intent_is_not_executed(uma, agent_for, monkeypatch):
    monkeypatch.setenv("LEGACY_INTENT_TTL_SECONDS", "0.001")
    agent, executor, journal = agent_for(FLAT)

    def slow_review(*_args, **_kwargs):
        time.sleep(0.01)  # e.g. a long Action Guardian review

    agent._security_guardian_gate = slow_review
    result = agent.execute_management_decision(_long(uma), "position_management_now")
    assert result["local_blocked"] is True
    assert result["trade_intent"]["reason"] == "legacy_intent_expired"
    assert executor.management_executions == []
    assert len(_intents(journal)) == 1


def test_an_expired_intent_never_blocks_an_exit(uma, agent_for, monkeypatch):
    monkeypatch.setenv("LEGACY_INTENT_TTL_SECONDS", "0.001")
    agent, executor, _journal = agent_for(LONG)
    agent._security_guardian_gate = lambda *_args, **_kwargs: time.sleep(0.01)
    agent.execute_management_decision(sm.make_management_decision(uma, action="close", close_fraction=1.0), "close_now")
    assert executor.management_executions == [("close_now", "close")]


def test_strict_mode_refuses_a_risk_increasing_order_whose_intent_was_not_journaled(uma, agent_for, monkeypatch):
    agent, executor, journal = agent_for(FLAT)
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")

    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(journal, "append", broken)
    agent._security_guardian_gate = lambda *_args, **_kwargs: None
    result = agent.execute_management_decision(_long(uma), "position_management_now")
    assert result["trade_intent"]["reason"] == "legacy_intent_unjournaled"
    assert executor.management_executions == []


def test_legacy_intent_contract():
    first = legacy_trade_intent(trace_id="t1", plan_name="p", symbol="BTC", action="long", entry_price=100.0,
                                stop_price=99.0, confidence=None, created_at=1000.0, ttl_seconds=120.0)
    again = legacy_trade_intent(trace_id="t1", plan_name="p", symbol="BTC", action="long", entry_price=100.0,
                                stop_price=99.0, confidence=None, created_at=1000.0, ttl_seconds=120.0)
    later = legacy_trade_intent(trace_id="t1", plan_name="p", symbol="BTC", action="long", entry_price=100.0,
                                stop_price=99.0, confidence=None, created_at=1001.0, ttl_seconds=120.0)
    assert first.intent_id == again.intent_id != later.intent_id
    assert first.harness_receipt is None and first.source == "legacy" and first.expires_at == 1120.0
    assert first.refusal(1100.0, symbol="BTC") == ""
    assert first.refusal(1120.0, symbol="BTC") == "legacy_intent_expired"
    assert first.refusal(1100.0, symbol="ETH") == "legacy_intent_symbol_mismatch"
    for field in ("size", "notional_usd", "leverage"):
        assert field not in first.as_dict()


def test_a_legacy_intent_never_satisfies_the_governed_guard(tmp_path):
    intent = legacy_trade_intent(trace_id="t1", plan_name="p", symbol="BTC", action="long", entry_price=100.0,
                                 stop_price=99.0, confidence=None, created_at=time.time(), ttl_seconds=120.0)
    guard = GovernedIntentGuard(RiskLimits(state_path=str(tmp_path / "state.json")), intent_source=lambda: intent)
    decision = guard.check_risk_increase(symbol="BTC", order_notional_usd=10.0, resulting_position_notional_usd=10.0,
                                         leverage=1, account_equity_usd=1000.0)
    assert not decision.allowed and decision.code == "governed_intent_missing"
