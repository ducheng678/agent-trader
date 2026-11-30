"""Exceptional actions on the live default path wait for approval (blueprint 6.5, AGT-04)."""

from __future__ import annotations

import pytest

import test_unified_market_agent_state_machine as sm
from market_agent import approvals
from market_agent.execution.order_journal import OrderJournal
from market_agent.execution.risk_guard import RiskLimits
from market_agent.risk_engine.origin_trace import current_order_context
from market_agent.security import source_trust

FLAT = {
    "known": True, "account_address": "0xabc", "network": "mainnet", "symbol": "BTC", "side": "flat", "size": 0.0,
    "entry_price": 0.0, "mid_price": 100000.0, "notional_usd": 0.0, "leverage": 0.0, "max_leverage": 20,
    "remaining_capital_usd": 1000.0, "available_margin_usd": 1000.0, "withdrawable_usd": 1000.0, "margin_used": 0.0,
}
LONG = dict(FLAT, side="long", size=0.1, entry_price=100000.0, notional_usd=10000.0, leverage=5.0)
WIDE = RiskLimits(max_order_notional_usd=1_000_000.0, max_position_notional_usd=0.0,
                  max_position_notional_to_equity=0.0)


class Clock:
    def __init__(self, now: float = 1_800_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class Notifier:
    def __init__(self) -> None:
        self.sent: list[str] = []

    def notify(self, record: approvals.ApprovalRecord) -> None:
        self.sent.append(record.approval_id)


class JournalExecutor(sm.FakeExecutor):
    def __init__(self, reader, symbol, journal):
        super().__init__(reader, symbol)
        self.order_journal = journal
        self.intent_ids: list[str] = []

    def _get_order_journal(self):
        return self.order_journal

    def execute_management(self, decision, plan_name=None, trigger_confidence_raw=None, **kwargs):
        # The gateway reads the bound order context (review 7 H2), not an executor attribute.
        self.intent_ids.append(current_order_context().intent_id)
        return super().execute_management(decision, plan_name, trigger_confidence_raw, **kwargs)


def _journal(tmp_path, *, traded=("BTC",)):
    journal = OrderJournal(tmp_path / "orders.jsonl")
    for symbol in traded:
        journal.append("order", {"method": "place_market_order", "symbol": symbol, "phase": "completed",
                                 "outcome": {"accepted": True}}, exchange_response=[{"status": "filled"}])
    return journal


@pytest.fixture
def make(uma, tmp_path):
    def build(snapshot, *, traded=("BTC",), limits=WIDE, clock=None, store=True):
        reader = sm.FakeReader(symbol_snapshots=[dict(snapshot)])
        executor = JournalExecutor(reader, "BTC", _journal(tmp_path, traded=traded))
        agent = sm.make_agent(uma, reader=reader, executor=executor)
        audits: list[tuple[str, dict]] = []
        agent._audit_event = lambda event, payload=None: audits.append((event, payload or {}))
        notifier = Notifier()
        gateway = None
        if store:
            gateway = approvals.ApprovalGateway(
                store=approvals.SqliteApprovalStore(tmp_path / "approvals.sqlite3"), notifier=notifier,
                policy=approvals.ApprovalPolicy(known_symbols={"BTC"}, risk_limits=limits, ttl_seconds=600.0),
                clock=clock or Clock(), journal=None, guardian=None,
            )
        agent.approval_gateway = gateway
        return agent, executor, reader, gateway, notifier, audits

    return build


def _requested(audits):
    return [payload for event, payload in audits if event == "exceptional_action_approval_requested"]


def _reverse(uma):
    return sm.make_management_decision(uma, action="reverse_to_short", notional=5000.0, leverage=5,
                                       stop_loss_price=101000.0)


def _long(uma, notional=5000.0):
    return uma.ManagementDecision(action="long", close_fraction=0.0, new_notional_usd=notional, entry_price=100000.0,
                                  stop_loss_price=99000.0, planned_max_loss_usd=50.0, leverage=5, margin_basis_usd=0.0)


def test_reversal_of_an_open_position_waits_for_approval(uma, make, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    agent, executor, _reader, gateway, notifier, audits = make(LONG)
    result = agent.execute_management_decision(_reverse(uma), "reverse_now")
    assert result["local_blocked"] is True and executor.management_executions == []
    detail = result["exceptional_action"]
    assert detail["outcome"] == "approval_pending" and detail["reasons"] == ["reversal_of_open_position"]
    record = gateway.get(detail["approval_id"])
    assert record.status == "pending" and record.action == "short" and record.symbol == "BTC"
    assert approvals.LIVE_ENGINE_REASON in record.reasons and "reversal_of_open_position" in record.reasons
    assert "Intent: short BTC entry=100000.0 stop=101000.0" in record.evidence_summary
    assert notifier.sent == [record.approval_id] and record.notification == "sent"
    assert _requested(audits)[0]["intent_id"] == result["trade_intent_id"]


def test_new_symbol_never_traded_waits_for_approval(uma, make, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    agent, executor, *_rest, audits = make(FLAT, traded=())
    result = agent.execute_management_decision(_long(uma), "position_management_now")
    assert executor.management_executions == []
    assert result["exceptional_action"]["reasons"] == ["new_symbol"]
    # Outside the configured tradeable symbols counts as new too, even when traded before.
    agent2, executor2, _r, gateway2, *_ = make(FLAT)
    gateway2.policy = approvals.ApprovalPolicy(known_symbols={"ETH"}, risk_limits=WIDE)
    result2 = agent2.execute_management_decision(_long(uma), "position_management_now")
    assert executor2.management_executions == [] and "new_symbol" in result2["exceptional_action"]["reasons"]


def test_above_envelope_size_waits_for_approval(uma, make, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    agent, executor, *_rest = make(FLAT, limits=RiskLimits(max_order_notional_usd=20_000.0,
                                                          max_position_notional_usd=0.0,
                                                          max_position_notional_to_equity=0.0))
    inside = agent.execute_management_decision(_long(uma, 15_000.0), "position_management_now")
    assert inside.get("local_blocked") is not True
    assert executor.management_executions == [("position_management_now", "long")]
    above = agent.execute_management_decision(_long(uma, 25_000.0), "position_management_now")
    assert above["exceptional_action"]["reasons"] == ["above_envelope_size"]
    assert len(executor.management_executions) == 1


def test_single_low_trust_source_trigger_waits_for_approval(uma, make, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    lenient = source_trust.SourceTrustPolicy(
        version="test", default_tier="low", rules=(("high", ("sec",)),),
        corroboration=source_trust.CorroborationPolicy(enforce=False))
    monkeypatch.setattr(source_trust, "load_policy", lambda *args, **kwargs: lenient)
    agent, executor, *_rest = make(FLAT)
    agent.current_playbook_reason = "passive_event_trigger"
    rumor = {"source": "anon_telegram", "item_id": "t1", "title": "BTC ETF approved, sources say",
             "event_timestamp": "2026-11-29T00:00:00Z"}
    agent._remember_security_guardian_context("passive_event_trigger", rumor, [])
    result = agent.execute_management_decision(_long(uma), "position_management_now")
    assert result["exceptional_action"]["reasons"] == [approvals.LOW_TRUST_TRIGGER_CODE]
    assert executor.management_executions == []
    # A high-trust trigger is a bounded write.
    official = dict(rumor, source="sec", item_id="s1")
    agent._remember_security_guardian_context("passive_event_trigger", official, [])
    agent.execute_management_decision(_long(uma), "position_management_now")
    assert executor.management_executions == [("position_management_now", "long")]


@pytest.mark.parametrize("action,fraction", [("close", 1.0), ("trim", 0.5), ("no_change", 0.0)])
def test_exits_reductions_and_no_change_are_never_gated(uma, make, monkeypatch, action, fraction):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    agent, executor, *_rest, audits = make(LONG, traded=())
    result = agent.execute_management_decision(
        sm.make_management_decision(uma, action=action, close_fraction=fraction), f"{action}_now")
    assert "exceptional_action" not in result
    assert executor.management_executions == [(f"{action}_now", action)]
    assert _requested(audits) == []


def test_strict_mode_without_an_approval_store_refuses(uma, make, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    agent, executor, *_rest, audits = make(FLAT, traded=(), store=False)
    agent._security_guardian_gate = lambda *args, **kwargs: None
    result = agent.execute_management_decision(_long(uma), "position_management_now")
    assert executor.management_executions == []
    assert result["exceptional_action"]["outcome"] == "refused_no_approval_store"
    assert [event for event, _ in audits if event == "exceptional_action_refused"]


def test_relaxed_mode_without_a_store_executes_and_audits(uma, make, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    agent, executor, *_rest, audits = make(FLAT, traded=(), store=False)
    agent.execute_management_decision(_long(uma), "position_management_now")
    assert executor.management_executions == [("position_management_now", "long")]
    assert [payload["reasons"] for event, payload in audits if event == "exceptional_action_unapproved"] == [
        ["new_symbol"]]


def _approve(gateway, approval_id, price=100000.0):
    return gateway.approve(approval_id, principal="alice", quote=approvals.MarketQuote(price, gateway.clock()))


def test_approved_reversal_is_consumed_once_and_executed_through_the_gateway(uma, make, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    agent, executor, _reader, gateway, _notifier, audits = make(LONG)
    blocked = agent.execute_management_decision(_reverse(uma), "reverse_now", sm.make_management_plan(
        uma, stop_price=101000.0, stop_type="price_ge"))
    approval_id = blocked["exceptional_action"]["approval_id"]
    # Still pending: nothing runs; a repeated decision does not open a second request.
    assert agent._step_live_approvals() == []
    again = agent.execute_management_decision(_reverse(uma), "reverse_now")
    assert again["exceptional_action"]["outcome"] == "approval_already_pending"
    _approve(gateway, approval_id)
    [outcome] = agent._step_live_approvals()
    assert outcome == {"approval_id": approval_id, "outcome": "executed", "result_message": ""}
    assert executor.management_executions == [("reverse_now", "reverse_to_short")]
    assert executor.intent_ids and executor.intent_ids[0]
    assert gateway.get(approval_id).consumed_at is not None
    with pytest.raises(approvals.ApprovalError) as error:
        gateway.consume_approved_intent(approval_id, consumer="other")
    assert error.value.code == "approved_intent_consumed"
    assert agent._step_live_approvals() == []
    assert len(executor.management_executions) == 1
    executed = [payload for event, payload in audits if event == "trade_intent" and "approval:" in str(payload)]
    assert executed and executed[-1]["intent"]["source"] == "legacy"


def test_main_loop_polls_approvals_before_its_snapshot_not_in_the_risk_step(uma, make, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    agent, executor, _reader, gateway, *_rest = make(LONG)
    blocked = agent.execute_management_decision(_reverse(uma), "reverse_now")
    _approve(gateway, blocked["exceptional_action"]["approval_id"])
    # Review 7 C1: the risk step never executes approvals (its snapshot predates them).
    agent.step_risk_session(dict(LONG), 1.0)
    assert executor.management_executions == []
    assert agent._poll_live_approvals_before_snapshot(1.0) is True
    assert executor.management_executions == [("reverse_now", "reverse_to_short")]


def test_timeout_cancels_and_nothing_executes(uma, make, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    clock = Clock()
    agent, executor, _reader, gateway, _notifier, audits = make(LONG, clock=clock)
    blocked = agent.execute_management_decision(_reverse(uma), "reverse_now")
    approval_id = blocked["exceptional_action"]["approval_id"]
    clock.now += 601.0
    [outcome] = agent._step_live_approvals()
    assert outcome["outcome"] == "expired" and executor.management_executions == []
    with pytest.raises(approvals.ApprovalError):
        _approve(gateway, approval_id)
    assert agent._step_live_approvals() == []


def test_rejected_request_is_dropped(uma, make, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    agent, executor, _reader, gateway, *_rest = make(LONG)
    blocked = agent.execute_management_decision(_reverse(uma), "reverse_now")
    gateway.reject(blocked["exceptional_action"]["approval_id"], principal="bob")
    assert agent._step_live_approvals()[0]["outcome"] == "rejected"
    assert executor.management_executions == []


def test_price_moved_after_approval_is_not_executed_or_consumed(uma, make, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    agent, executor, reader, gateway, *_rest = make(LONG)
    blocked = agent.execute_management_decision(_reverse(uma), "reverse_now")
    approval_id = blocked["exceptional_action"]["approval_id"]
    _approve(gateway, approval_id)
    monkeypatch.setattr(agent, "_fetch_execution_position_context", lambda: (dict(LONG, mid_price=102000.0), 102000.0))
    [outcome] = agent._step_live_approvals()
    assert outcome["outcome"] == "market_moved_beyond_tolerance"
    assert executor.management_executions == [] and gateway.get(approval_id).consumed_at is None


def test_position_changed_after_approval_is_not_executed(uma, make, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    agent, executor, _reader, gateway, *_rest = make(LONG)
    blocked = agent.execute_management_decision(_reverse(uma), "reverse_now")
    _approve(gateway, blocked["exceptional_action"]["approval_id"])
    monkeypatch.setattr(agent, "_fetch_execution_position_context", lambda: (dict(FLAT), 100000.0))
    assert agent._step_live_approvals()[0]["outcome"] == "position_changed"
    assert executor.management_executions == []


def test_approval_recheck_refuses_a_live_intent_whose_stop_was_crossed(uma, make, monkeypatch):
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")
    agent, _executor, _reader, gateway, *_rest = make(LONG)
    blocked = agent.execute_management_decision(_reverse(uma), "reverse_now")
    with pytest.raises(approvals.ApprovalError) as error:
        _approve(gateway, blocked["exceptional_action"]["approval_id"], price=101500.0)
    assert error.value.code in {"market_moved_beyond_tolerance", "market_crossed_stop"}


def test_governed_records_keep_the_governed_recheck(tmp_path):
    """A request that only looks like a live-engine one (no live reason) gets the governed re-check."""
    from market_agent.workflow_contracts import Action, DecisionDraft, KnowledgeStatus, WorkflowRequest

    clock = Clock()
    gateway = approvals.ApprovalGateway(store=approvals.SqliteApprovalStore(tmp_path / "a.sqlite3"),
                                        policy=approvals.ApprovalPolicy(known_symbols=None, risk_limits=WIDE),
                                        clock=clock, journal=None, guardian=None)
    request = WorkflowRequest(workflow_id="live-engine:forged", trace_id="t" * 16, user_query="q",
                              trigger_reason="manual", trade_symbol_context={"execution_symbol": "BTC"},
                              active_symbol="BTC")
    draft = DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
                          execute_now=True, entry_price=100000.0, stop_price=99000.0, decision_confidence=0.7,
                          selected_setup="long_setup")
    record = gateway.request_approval(request, draft, (), None, ("risk_gate_escalation",))
    with pytest.raises(approvals.ApprovalRecheckFailed) as error:
        _approve(gateway, record.approval_id)
    assert "technical_confirmation_missing" in error.value.reasons
