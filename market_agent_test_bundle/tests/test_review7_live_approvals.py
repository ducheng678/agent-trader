"""Review 7: approved exceptional entries on the live default path.

C1  an approved entry must never cancel its own stops in the same tick: the
    main loop polls approvals before it reads its snapshot (never inside the
    risk step), skips the risk step on the tick an approval executed, and the
    risk step refuses to act on a session created after the snapshot it was
    handed (main loop and SAFE-04 risk thread).
M2  the approver sees size, notional and leverage; execution may only reduce them.
L4  a live-engine approved intent outlives the longest model call.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, List

import pytest

import test_unified_market_agent_state_machine as sm
from test_p7_exceptional_actions import FLAT, LONG, WIDE, Clock, JournalExecutor, Notifier, _approve, _journal, _long
from test_safe04_risk_loop import LoopAgent, _run

from market_agent import approvals
from market_agent.risk_session.locking import risk_state_lock

LONG_FILLED = dict(LONG, size=0.05, notional_usd=5000.0)


class FillingExecutor(JournalExecutor):
    """Execution fills the entry: the reader shows the new long afterwards."""

    def __init__(self, reader, symbol, journal):
        super().__init__(reader, symbol, journal)
        self.notionals: List[float] = []
        self.leverages: List[int] = []

    def execute_management(self, decision, plan_name=None, trigger_confidence_raw=None, **kwargs):
        self.notionals.append(float(decision.new_notional_usd))
        self.leverages.append(int(decision.leverage))
        super().execute_management(decision, plan_name, trigger_confidence_raw, **kwargs)
        self.reader._symbol_snapshots = []
        self.reader._last_symbol_snapshot = dict(LONG_FILLED)
        return {"mode": "live", "symbol": "BTC", "plan_name": plan_name, "decision": decision.to_dict(),
                "actions": [], "accepted": True}


@pytest.fixture
def approved_entry(uma, tmp_path, monkeypatch):
    """A flat account, a new-symbol long that waits for approval, and its approval."""
    monkeypatch.setenv("SECURITY_GUARDIAN_MODE", "off")

    def build(*, decision=None, approve=True):
        reader = sm.FakeReader(symbol_snapshots=[dict(FLAT)], ws_healthy=True)
        executor = FillingExecutor(reader, "BTC", _journal(tmp_path, traded=()))
        agent = sm.make_agent(uma, reader=reader, executor=executor)
        audits: List[tuple] = []
        agent._audit_event = lambda event, payload=None: audits.append((event, payload or {}))
        clock = Clock()
        gateway = approvals.ApprovalGateway(
            store=approvals.SqliteApprovalStore(tmp_path / "approvals.sqlite3"), notifier=Notifier(),
            policy=approvals.ApprovalPolicy(known_symbols={"BTC"}, risk_limits=WIDE, ttl_seconds=600.0),
            clock=clock, journal=None, guardian=None)
        agent.approval_gateway = gateway
        plan = sm.make_management_plan(uma, stop_price=99000.0)
        blocked = agent.execute_management_decision(decision or _long(uma), "position_management_now", plan)
        agent.blocked_result = blocked
        approval_id = blocked["exceptional_action"].get("approval_id")
        if approve and approval_id:
            _approve(gateway, approval_id)
        cancelled: List[Any] = []
        agent._cancel_risk_session_resting_orders = lambda session: cancelled.append(session)
        agent.last_risk_tick_at = 0.0
        return agent, executor, reader, gateway, clock, approval_id, cancelled, audits

    return build


# ----------------------------------------------------------------------------- C1


def test_risk_step_never_executes_approvals(approved_entry):
    agent, executor, *_rest = approved_entry()
    agent.step_risk_session(dict(FLAT), 1_800_000_100.0)
    assert executor.management_executions == []
    assert agent._live_approval_requests, "the approval is still pending for the main loop"


def test_a_session_created_after_the_snapshot_is_never_dropped(approved_entry):
    """The review's sequence: snapshot (flat) -> approval executes -> risk step on the old snapshot."""
    agent, executor, _reader, _gateway, _clock, _id, cancelled, audits = approved_entry()
    with risk_state_lock(agent):
        agent._capture_risk_snapshot_token()
        stale = dict(FLAT)  # read before the order
        assert agent._poll_live_approvals_before_snapshot(1_800_000_100.0) is True
        session = agent.risk_session
        assert session is not None and session.expected_size == pytest.approx(0.05)
        cancelled.clear()  # placing its resting orders first cancels any stale ones of the session
        assert agent.step_risk_session(stale, 1_800_000_100.0) is None
    assert agent.risk_session is session, "the approved entry's risk session must survive"
    assert cancelled == [], "its resting SL/TP must not be cancelled"
    assert executor.management_executions == [("position_management_now", "long")]
    assert [event for event, _ in audits].count("risk_step_skipped_stale_snapshot") == 1
    # The next tick's token names this session: its fresh snapshot is acted on as before.
    from market_agent.execution_loop.session_steps import _session_newer_than_snapshot

    agent._capture_risk_snapshot_token()
    assert _session_newer_than_snapshot(agent._risk_snapshot_token, session) is False


def test_without_the_guard_the_stale_snapshot_would_drop_the_new_session(approved_entry):
    """Documents what the guard prevents (no snapshot token: the old behaviour)."""
    agent, _executor, *_rest, cancelled, _audits = approved_entry()
    agent._poll_live_approvals_before_snapshot(1_800_000_100.0)
    session = agent.risk_session
    cancelled.clear()
    agent.step_risk_session(dict(FLAT), 1_800_000_100.0)
    assert agent.risk_session is None and cancelled == [session]


def test_a_resized_session_is_not_acted_on_with_an_older_snapshot(approved_entry):
    agent, *_rest, cancelled, _audits = approved_entry()
    agent._poll_live_approvals_before_snapshot(1_800_000_100.0)
    session = agent.risk_session
    cancelled.clear()
    with risk_state_lock(agent):
        agent._capture_risk_snapshot_token()
        session.expected_size = 0.08  # e.g. an add filled after the read
        assert agent.step_risk_session(dict(LONG_FILLED), 1_800_000_100.0) is None
    assert agent.risk_session is session and cancelled == []


class _ApprovalLoop(LoopAgent):
    """SAFE-04's real ``run_forever`` with an approval that executes on the first tick."""

    def __init__(self) -> None:
        super().__init__(model_call=lambda _agent: None, tick_seconds=0.0)
        self.risk_session = None
        self.flat = True
        self.order: List[str] = []
        self._live_approval_requests = {"apr-1": {}}

    def _step_live_approvals(self, now: Any = None) -> List[Dict[str, Any]]:
        self.order.append("approvals")
        if not self._live_approval_requests:
            return []
        self._live_approval_requests.clear()
        self.risk_session = _NewSession()
        return [{"approval_id": "apr-1", "outcome": "executed"}]

    def _drain_pending_user_fill_events(self) -> List[Dict[str, Any]]:
        self.order.append("drain_fills")
        return []


class _NewSession:
    side = "long"
    expected_size = 1.0
    origin_trace_id = ""

    def is_observing(self) -> bool:
        return False


def test_main_loop_polls_approvals_before_its_snapshot_and_skips_that_ticks_risk_step():
    agent = _ApprovalLoop()
    reads: List[str] = []
    original = agent.reader.get_all_positions

    def read_positions() -> Dict[str, Any]:
        agent.order.append("snapshot")
        reads.append("snapshot")
        return original()

    agent.reader.get_all_positions = read_positions  # type: ignore[method-assign]
    _run(agent)
    assert agent.order[:2] == ["approvals", "snapshot"], agent.order
    assert "drain_fills" not in agent.order[:2], "fills wait for the next tick's risk step"
    assert agent.steps == [], "no risk step on the tick the approval executed"
    assert isinstance(agent.risk_session, _NewSession)
    assert not agent.errors


def test_risk_thread_never_drops_a_session_created_after_its_snapshot():
    agent = LoopAgent(model_call=lambda _agent: None, tick_seconds=0.01)
    old = agent.risk_session
    new = _NewSession()
    snapshot = agent.reader.get_position_snapshot

    def read_then_replace(symbol: str, **kwargs: Any) -> Dict[str, Any]:
        value = snapshot(symbol, **kwargs)
        agent.risk_session = new  # a session created after this snapshot was read
        return value

    agent.reader.get_position_snapshot = read_then_replace  # type: ignore[method-assign]
    assert agent.risk_session is old
    assert agent._risk_loop_tick_once(now=5.0, lock_timeout=1.0) is True
    assert agent.steps == [] and agent.risk_session is new
    # With an unchanged session the risk thread steps as before.
    agent.reader.get_position_snapshot = snapshot  # type: ignore[method-assign]
    agent._risk_last_step_monotonic = None
    assert agent._risk_loop_tick_once(now=7.0, lock_timeout=1.0) is True
    assert len(agent.steps) == 1 and agent.steps[0]["thread"] == threading.get_ident()


def test_the_risk_thread_never_executes_approvals(approved_entry):
    agent, executor, *_rest = approved_entry()
    agent._risk_loop_thread = threading.current_thread()
    try:
        assert agent._poll_live_approvals_before_snapshot(1_800_000_100.0) is False
    finally:
        agent._risk_loop_thread = None
    assert executor.management_executions == []


# ----------------------------------------------------------------------------- M2


def test_the_approver_sees_size_notional_and_leverage(approved_entry):
    agent, _executor, _reader, gateway, _clock, approval_id, *_rest = approved_entry(approve=False)
    record = gateway.get(approval_id)
    assert record.requested_sizing == {"notional_usd": 5000.0, "leverage": 5.0, "size": pytest.approx(0.05)}
    assert "Size: 0.05 units notional=5000.00 USD leverage=5x" in record.evidence_summary
    assert record.public()["requested_sizing"]["notional_usd"] == 5000.0
    context = dict(approvals._load_recheck(record.recheck_json)[0].trade_symbol_context)
    assert context["requested_notional_usd"] == 5000.0 and context["requested_leverage"] == 5.0
    assert agent._live_approval_requests[approval_id]["decision"].new_notional_usd == 5000.0


@pytest.mark.parametrize("field,value,reason", [
    ("new_notional_usd", 9000.0, "executed_notional_usd_above_approved"),
    ("leverage", 10, "executed_leverage_above_approved"),
])
def test_execution_refuses_more_than_was_approved(uma, approved_entry, field, value, reason):
    agent, executor, _reader, gateway, _clock, approval_id, *_rest = approved_entry()
    item = agent._live_approval_requests[approval_id]
    item["decision"] = uma.ManagementDecision(**{**item["decision"].to_dict(), field: value})
    [outcome] = agent._step_live_approvals()
    assert outcome["outcome"] == reason
    assert executor.management_executions == []
    assert gateway.get(approval_id).consumed_at is None, "a refused intent is not consumed"


def test_execution_refuses_another_stop_than_was_approved(uma, approved_entry):
    agent, executor, _reader, _gateway, _clock, approval_id, *_rest = approved_entry()
    item = agent._live_approval_requests[approval_id]
    item["decision"] = uma.ManagementDecision(**{**item["decision"].to_dict(), "stop_loss_price": 95000.0})
    assert agent._step_live_approvals()[0]["outcome"] == "approved_levels_mismatch"
    assert executor.management_executions == []


def test_execution_may_reduce_and_never_exceeds_the_approved_size_at_the_fresh_price(uma, approved_entry, monkeypatch):
    agent, executor, _reader, _gateway, _clock, approval_id, *_rest = approved_entry()
    item = agent._live_approval_requests[approval_id]
    item["decision"] = uma.ManagementDecision(**{**item["decision"].to_dict(), "leverage": 3})
    # The price fell 0.2% since the approval (inside the tolerance): 5000 USD would buy more than 0.05 BTC.
    monkeypatch.setattr(agent, "_fetch_execution_position_context", lambda: (dict(FLAT, mid_price=99800.0), 99800.0))
    [outcome] = agent._step_live_approvals()
    assert outcome["outcome"] == "executed"
    assert executor.leverages == [3]
    assert executor.notionals == [pytest.approx(0.05 * 99800.0)]


def test_a_live_entry_without_a_size_is_refused_not_sent_for_approval(uma, approved_entry):
    decision = uma.ManagementDecision(action="long", close_fraction=0.0, new_notional_usd=0.0, entry_price=100000.0,
                                      stop_loss_price=99000.0, planned_max_loss_usd=50.0, leverage=5,
                                      margin_basis_usd=0.0)
    agent, executor, _reader, gateway, *_rest = approved_entry(decision=decision, approve=False)
    detail = agent.blocked_result["exceptional_action"]
    assert detail["outcome"] == "refused_without_size" and "approval_id" not in detail
    assert gateway.store.list() == () and executor.management_executions == []


def test_sizing_refusal_allows_only_a_reduction():
    approved = approvals.requested_sizing(notional_usd=1000.0, leverage=4, entry_price=100.0)
    assert approved == {"notional_usd": 1000.0, "leverage": 4.0, "size": 10.0}
    assert approvals.sizing_refusal(approved, notional_usd=1000.0, leverage=4, size=10.0) == ""
    assert approvals.sizing_refusal(approved, notional_usd=500.0, leverage=2, size=5.0) == ""
    assert approvals.sizing_refusal(approved, notional_usd=1000.01, leverage=4) == "executed_notional_usd_above_approved"
    assert approvals.sizing_refusal(approved, notional_usd=1000.0, leverage=5) == "executed_leverage_above_approved"
    assert approvals.sizing_refusal(approved, notional_usd=1000.0, leverage=4, size=10.5) == "executed_size_above_approved"
    assert approvals.sizing_refusal(None, notional_usd=1.0, leverage=1) == "approved_sizing_missing"
    assert approvals.sizing_refusal(approved, notional_usd=0.0, leverage=1) == "executed_notional_usd_invalid"
    assert approvals.requested_sizing(notional_usd=0.0, leverage=4, entry_price=100.0) is None


# ----------------------------------------------------------------------------- L4


def test_a_live_engine_approval_outlives_the_longest_model_call(approved_entry):
    agent, executor, _reader, gateway, clock, approval_id, *_rest = approved_entry()
    record = gateway.get(approval_id)
    window = record.approved_until - record.decided_at
    assert window == pytest.approx(approvals.DEFAULT_LIVE_ENGINE_APPROVED_INTENT_TTL_SECONDS)
    assert window >= 180.0 * 3, "an active model call is up to 180 s x 3 attempts"
    clock.now += 540.0  # the main loop was inside model calls the whole time
    agent._fetch_execution_position_context = lambda: (dict(FLAT), 100000.0)
    [outcome] = agent._step_live_approvals()
    assert outcome["outcome"] == "executed"


def test_the_price_is_still_rechecked_after_a_long_wait(approved_entry):
    agent, executor, _reader, gateway, clock, approval_id, *_rest = approved_entry()
    clock.now += 300.0
    agent._fetch_execution_position_context = lambda: (dict(FLAT, mid_price=101000.0), 101000.0)
    [outcome] = agent._step_live_approvals()
    assert outcome["outcome"] == "market_moved_beyond_tolerance"
    assert executor.management_executions == [] and gateway.get(approval_id).consumed_at is None


def test_the_live_engine_window_follows_the_model_call_configuration():
    assert approvals.live_engine_approved_intent_ttl({}) == 600.0
    assert approvals.live_engine_approved_intent_ttl({"OPENAI_ACTIVE_REQUEST_TIMEOUT_SECONDS": "100",
                                                      "OPENAI_MAX_ATTEMPTS": "2"}) == 260.0
    assert approvals.live_engine_approved_intent_ttl({"OPENAI_REQUEST_TIMEOUT_SECONDS": "600"}) == 900.0
    policy = approvals.ApprovalPolicy.from_environment({"OPENAI_ACTIVE_REQUEST_TIMEOUT_SECONDS": "100",
                                                        "OPENAI_MAX_ATTEMPTS": "2"})
    assert policy.live_engine_approved_intent_ttl_seconds == 260.0
    assert policy.approved_intent_ttl_seconds == approvals.DEFAULT_APPROVED_INTENT_TTL_SECONDS


def test_governed_approvals_keep_the_short_window(tmp_path):
    from market_agent.workflow_contracts import Action, DecisionDraft, KnowledgeStatus, WorkflowRequest

    clock = Clock()
    gateway = approvals.ApprovalGateway(store=approvals.SqliteApprovalStore(tmp_path / "a.sqlite3"),
                                        policy=approvals.ApprovalPolicy(known_symbols=None, risk_limits=WIDE),
                                        clock=clock, journal=None, guardian=None)
    request = WorkflowRequest(workflow_id="governed-1", trace_id="t" * 16, user_query="q", trigger_reason="manual",
                              trade_symbol_context={"execution_symbol": "BTC"}, active_symbol="BTC")
    draft = DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
                          execute_now=True, entry_price=100000.0, stop_price=99000.0, decision_confidence=0.7,
                          selected_setup="long_setup")
    record = gateway.request_approval(request, draft, (), None, ("new_symbol",))
    assert record.requested_sizing is None and "Size:" not in record.evidence_summary
