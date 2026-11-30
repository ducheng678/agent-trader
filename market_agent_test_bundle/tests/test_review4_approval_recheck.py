"""Phase 4 review (M5, AGT-04): approvals are re-checked server-side and never execute directly."""

from __future__ import annotations

import json
import time

import pytest

from market_agent import approvals as approvals_module
from market_agent.approvals import (
    ApprovalError,
    ApprovalGateway,
    ApprovalPolicy,
    ApprovalRecheckFailed,
    ApprovalRecord,
    MarketQuote,
    SqliteApprovalStore,
    configured_tradeable_symbols,
    detect_exceptional_actions,
    envelope_size,
    quote_from_snapshot,
    snapshot_price_source,
)
from market_agent.data.snapshot import MarketSnapshot, SourcedValue
from market_agent.execution.order_journal import KINDS, OrderJournal
from market_agent.execution.risk_guard import RiskLimits
from market_agent.security.verdicts import SecurityVerdict
from market_agent.workflow_contracts import Action, DecisionDraft, KnowledgeStatus, TerminalMode
from market_agent.workflow_graph import CoordinatedWorkflow
from market_agent.workflow_risk_gate import RiskPolicy
from market_agent_test_bundle.tests.test_agt_approval_flow import (
    Clock,
    Recorder,
    _decision,
    _request,
    _services,
    allow_guardian,
    journal_decisions,
)


@pytest.fixture(autouse=True)
def _no_configured_symbols(monkeypatch):
    for name in ("TRADE_SYMBOL", "TRADE_SYMBOLS", "WORKFLOW_APPROVAL_KNOWN_SYMBOLS", "RISK_SYMBOL_ALLOWLIST"):
        monkeypatch.delenv(name, raising=False)


def _quote(clock, price=100.1, status="ok"):
    return MarketQuote(price=price, as_of=clock() - 1, source="test.server", snapshot_status=status)


def _gateway(tmp_path, *, source=None, guardian=allow_guardian, policy=None, **values):
    clock = Clock()
    gateway = ApprovalGateway(
        store=SqliteApprovalStore(tmp_path / "approvals.sqlite3"), notifier=Recorder(), clock=clock,
        price_source=None if source is None else source(clock),  # source: clock -> price source
        risk_policy=values.pop("risk_policy", RiskPolicy(require_technical_confirmation=False)),
        guardian=guardian, journal=values.pop("journal", OrderJournal(tmp_path / "orders.jsonl")),
        policy=policy or ApprovalPolicy(known_symbols=None, risk_limits=None), **values,
    )
    gateway.test_clock = clock  # type: ignore[attr-defined]
    return gateway


def _pending(gateway, **context):
    request = _request(**context)
    result = CoordinatedWorkflow().invoke(request, _services(request, _decision(0.7), gateway))
    assert result.terminal_mode is TerminalMode.NEEDS_APPROVAL, result.route_history
    return next(step.split(":", 1)[1] for step in result.route_history if step.startswith("approval_request:"))


def _strict(monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")


# -- scratch finding 4: the approver's quote no longer overrides the price source --

def test_caller_quote_cannot_override_the_configured_price_source(tmp_path):
    with_source = _gateway(tmp_path, source=lambda clock: lambda symbol: MarketQuote(price=110.0, as_of=time.time()))
    with_source.clock = time.time
    store = with_source.store
    now = time.time()
    draft = DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
                          execute_now=True, entry_price=100.0, stop_price=95.0, decision_confidence=0.7,
                          selected_setup="breakout")
    store.create(ApprovalRecord(approval_id="apr-1", workflow_id="w", trace_id="t", symbol="BTC", action="long",
                                intent_json=draft.model_dump_json(), reasons=("x",), evidence_summary="",
                                created_at=now, expires_at=now + 600))
    with pytest.raises(ApprovalError) as error:
        with_source.approve("apr-1", principal="p", quote=MarketQuote(price=100.0, as_of=time.time()))
    # The server-side price (10% away) decides: the intent is cancelled, nothing is approved.
    assert error.value.code == "market_moved_beyond_tolerance"
    record = store.get("apr-1")
    assert record.status == "cancelled" and record.playbook_json is None
    (entry,) = journal_decisions(with_source.journal)
    assert entry["prices"]["market"]["price"] == 110.0 and entry["prices"]["client"]["price"] == 100.0
    assert entry["prices"]["client_quote_used"] is False


def test_strict_mode_ignores_a_client_price_and_fails_closed_without_a_source(tmp_path, monkeypatch):
    gateway = _gateway(tmp_path)
    approval_id = _pending(gateway)
    _strict(monkeypatch)
    with pytest.raises(ApprovalError) as error:
        gateway.approve(approval_id, principal="alice", quote=MarketQuote(price=100.0, as_of=gateway.test_clock()))
    assert error.value.code == "market_recheck_unavailable"
    assert gateway.store.get(approval_id).status == "pending"
    (entry,) = journal_decisions(gateway.journal)
    assert entry["outcome"] == "refused" and entry["prices"]["client"]["price"] == 100.0


def test_explicit_strict_flag_ignores_a_client_price(tmp_path):
    gateway = _gateway(tmp_path)
    approval_id = _pending(gateway)
    with pytest.raises(ApprovalError) as error:
        gateway.approve(approval_id, principal="alice", strict=True,
                        quote=MarketQuote(price=100.0, as_of=gateway.test_clock()))
    assert error.value.code == "market_recheck_unavailable"


def test_a_failing_price_source_refuses(tmp_path):
    def broken(symbol):
        raise ConnectionError("down")

    gateway = _gateway(tmp_path, source=lambda clock: broken)
    approval_id = _pending(gateway)
    with pytest.raises(ApprovalError) as error:
        gateway.approve(approval_id, principal="alice", quote=MarketQuote(price=100.0, as_of=gateway.test_clock()))
    assert error.value.code == "market_recheck_unavailable"


# -- server-side price source over the AGT-02 snapshot builder --

def test_snapshot_price_source_uses_the_mark_and_reports_conflicts():
    now = time.time()
    snapshot = MarketSnapshot(symbol="BTC", built_at=now, values=(
        SourcedValue("mark_price", 100.0, "hyperliquid.metaAndAssetCtxs", now - 2),
        SourcedValue("all_mids_price", 100.05, "hyperliquid.allMids", now)), cross_check="agreed")
    quote = quote_from_snapshot(snapshot)
    assert quote.price == 100.0 and quote.as_of == now - 2 and quote.snapshot_status == "ok"
    assert quote.source.endswith("mark_price")
    assert quote_from_snapshot(MarketSnapshot(symbol="BTC", built_at=now, values=(), error="down")) is None

    class Builder:
        def build(self, symbol):
            return snapshot

    attempts = []

    def factory():
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("HL_ACCOUNT_ADDRESS unset")
        return Builder()

    source = snapshot_price_source(factory)
    assert source("BTC") is None  # reader unavailable: refused, retried next time
    assert source("BTC").price == 100.0 and len(attempts) == 2


def test_backend_container_wires_a_server_side_price_source(tmp_path):
    from market_agent_test_bundle.tests.test_sec_api_hardening import _admin_client

    container, _client = _admin_client(tmp_path / "api")
    try:
        assert callable(container.approval_price_source)
    finally:
        container.shutdown()


# -- the deterministic checks re-run on approval --

def test_risk_gate_rerun_rejects_the_approval(tmp_path):
    # The gateway's gate requires technical confirmation the stored reports do not carry.
    gateway = _gateway(tmp_path, source=lambda clock: lambda symbol: _quote(clock), risk_policy=RiskPolicy())
    approval_id = _pending(gateway)
    with pytest.raises(ApprovalRecheckFailed) as error:
        gateway.approve(approval_id, principal="alice")
    assert error.value.reasons[:2] == ("risk_gate_rejected", "technical_confirmation_missing")
    record = gateway.store.get(approval_id)
    assert record.status == "rejected" and record.decision_note.startswith("recheck_failed:risk_gate_rejected")
    assert record.playbook_json is None and journal_decisions(gateway.journal)[-1]["outcome"] == "rejected"


def test_conflicting_fresh_snapshot_rejects_the_approval(tmp_path):
    gateway = _gateway(tmp_path, source=lambda clock: lambda symbol: _quote(clock, status="conflict"))
    approval_id = _pending(gateway)
    with pytest.raises(ApprovalRecheckFailed) as error:
        gateway.approve(approval_id, principal="alice")
    assert "market_data_conflict" in error.value.reasons


def test_stale_fresh_price_is_refused(tmp_path):
    gateway = _gateway(tmp_path, source=lambda clock: lambda symbol: MarketQuote(price=100.0, as_of=clock() - 3600))
    approval_id = _pending(gateway)
    with pytest.raises(ApprovalError) as error:
        gateway.approve(approval_id, principal="alice")
    assert error.value.code == "market_price_stale" and gateway.store.get(approval_id).status == "pending"


def test_freshness_is_measured_on_the_fresh_price_context(tmp_path):
    seen = []

    def guardian(request, decision, reports):
        seen.append(dict(request.trade_symbol_context))
        return allow_guardian(request, decision, reports)

    gateway = _gateway(tmp_path, source=lambda clock: lambda symbol: _quote(clock, price=100.2), guardian=guardian)
    approval_id = _pending(gateway, observed_at="2020-01-01T00:00:00Z", current_price=90.0)
    outcome = gateway.approve(approval_id, principal="alice")
    assert outcome.record.status == "approved"
    assert seen[0]["current_price"] == 100.2 and seen[0]["observed_at"] != "2020-01-01T00:00:00Z"


def test_guardian_veto_rejects_the_approval(tmp_path):
    def veto(request, decision, reports):
        return SecurityVerdict(subject_id="intent-x", stage="action", action="veto", risk_score=1.0,
                               labels=("unsupported_claim",))

    gateway = _gateway(tmp_path, source=lambda clock: lambda symbol: _quote(clock), guardian=veto)
    approval_id = _pending(gateway)
    with pytest.raises(ApprovalRecheckFailed) as error:
        gateway.approve(approval_id, principal="alice")
    assert error.value.reasons == ("security_guardian_veto", "unsupported_claim")
    assert gateway.store.get(approval_id).status == "rejected"


def test_crashed_or_disabled_guardian_fails_closed(tmp_path, monkeypatch):
    def crash(*_args):
        raise RuntimeError("boom")

    gateway = _gateway(tmp_path, source=lambda clock: lambda symbol: _quote(clock), guardian=crash)
    with pytest.raises(ApprovalRecheckFailed) as error:
        gateway.approve(_pending(gateway), principal="alice")
    assert error.value.reasons[0] == "guardian_unavailable"
    disabled = _gateway(tmp_path / "b", source=lambda clock: lambda symbol: _quote(clock), guardian=None)
    approval_id = _pending(disabled)
    with pytest.raises(ApprovalRecheckFailed) as error:
        disabled.approve(approval_id, principal="alice", strict=True)
    assert error.value.reasons == ("guardian_unavailable",)


def test_trigger_eligibility_is_rechecked(tmp_path, monkeypatch):
    import market_agent.workflow_graph as graph

    gateway = _gateway(tmp_path, source=lambda clock: lambda symbol: _quote(clock))
    approval_id = _pending(gateway)
    monkeypatch.setattr(graph, "_trigger_refusal", lambda request: "trigger_block")
    with pytest.raises(ApprovalRecheckFailed) as error:
        gateway.approve(approval_id, principal="alice")
    assert error.value.reasons == ("security_trigger_not_eligible", "trigger_block")


def test_stop_side_is_rechecked(tmp_path):
    gateway = _gateway(tmp_path, source=lambda clock: lambda symbol: _quote(clock, price=97.0),
                       policy=ApprovalPolicy(known_symbols=None, risk_limits=None, price_tolerance_fraction=0.5))
    with pytest.raises(ApprovalError) as error:
        gateway.approve(_pending(gateway), principal="alice")
    assert error.value.code == "market_crossed_stop"


def test_a_record_without_recheck_context_is_rejected(tmp_path):
    gateway = _gateway(tmp_path, source=lambda clock: lambda symbol: _quote(clock, price=100.0))
    now = gateway.test_clock()
    gateway.store.create(ApprovalRecord(approval_id="apr-legacy", workflow_id="w", trace_id="t", symbol="BTC",
                                        action="long", intent_json=_decision(0.7).model_dump_json(), reasons=("x",),
                                        evidence_summary="", created_at=now, expires_at=now + 600))
    with pytest.raises(ApprovalRecheckFailed) as error:
        gateway.approve("apr-legacy", principal="alice")
    assert error.value.reasons == ("recheck_context_missing",)


# -- approved intents expire and are consumed once; nothing executes here --

def test_approved_intent_is_consumed_once_before_it_expires(tmp_path):
    gateway = _gateway(tmp_path, source=lambda clock: lambda symbol: _quote(clock))
    assert not hasattr(gateway, "playbook_sink")
    approval_id = _pending(gateway)
    outcome = gateway.approve(approval_id, principal="alice", nonce_id="nonce-abc")
    assert outcome.record.approved_until == pytest.approx(gateway.test_clock() + 60.0)
    entry = journal_decisions(gateway.journal)[-1]
    assert entry["outcome"] == "approved" and entry["nonce_id"] == "nonce-abc" and entry["approved_until"]
    assert entry["prices"] == {"entry_price": 100.0, "stop_price": 98.0, "client": None, "client_quote_used": False,
                               "market": {"price": 100.1, "as_of": entry["prices"]["market"]["as_of"],
                                          "source": "test.server", "snapshot_status": "ok"}}
    result = gateway.consume_approved_intent(approval_id, consumer="governed-executor")
    assert result.terminal_mode is TerminalMode.PLAYBOOK and result.playbook_payload == _decision(0.7)
    with pytest.raises(ApprovalError) as error:
        gateway.consume_approved_intent(approval_id, consumer="governed-executor")
    assert error.value.code == "approved_intent_consumed"
    assert gateway.store.get(approval_id).public()["consumed_at"] is not None


def test_approved_intent_expires_unconsumed(tmp_path):
    gateway = _gateway(tmp_path, source=lambda clock: lambda symbol: _quote(clock))
    approval_id = _pending(gateway)
    gateway.approve(approval_id, principal="alice")
    gateway.test_clock.now += 61
    with pytest.raises(ApprovalError) as error:
        gateway.consume_approved_intent(approval_id, consumer="governed-executor")
    assert error.value.code == "approved_intent_expired"
    pending = _gateway(tmp_path / "b")
    with pytest.raises(ApprovalError) as error:
        pending.consume_approved_intent(_pending(pending), consumer="governed-executor")
    assert error.value.code == "approval_not_approved"


def test_unjournaled_approval_is_refused(tmp_path):
    class Broken:
        def append(self, *_args, **_kwargs):
            raise OSError("disk full")

    gateway = _gateway(tmp_path, source=lambda clock: lambda symbol: _quote(clock), journal=Broken())
    approval_id = _pending(gateway)
    with pytest.raises(ApprovalError) as error:
        gateway.approve(approval_id, principal="alice")
    assert error.value.code == "approval_journal_unavailable"
    assert gateway.store.get(approval_id).status == "pending"


def test_rejection_is_journaled_and_the_kind_exists(tmp_path):
    assert "approval_decision" in KINDS
    gateway = _gateway(tmp_path)
    approval_id = _pending(gateway)
    gateway.reject(approval_id, principal="bob", nonce_id="nonce-1")
    (entry,) = journal_decisions(gateway.journal)
    assert entry["outcome"] == "rejected" and entry["principal"] == "bob" and entry["nonce_id"] == "nonce-1"


def test_old_schema_gains_the_new_columns(tmp_path):
    import sqlite3

    path = tmp_path / "old.sqlite3"
    connection = sqlite3.connect(path)
    connection.execute("""CREATE TABLE market_agent_workflow_approvals (
        namespace TEXT NOT NULL, approval_id TEXT NOT NULL, workflow_id TEXT NOT NULL,
        trace_id TEXT NOT NULL, symbol TEXT NOT NULL, action TEXT NOT NULL,
        intent_json TEXT NOT NULL, reasons_json TEXT NOT NULL, evidence_summary TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL, expires_at DOUBLE PRECISION NOT NULL,
        status TEXT NOT NULL, decided_by TEXT, decided_at DOUBLE PRECISION,
        decision_note TEXT, playbook_json TEXT, notification TEXT NOT NULL,
        PRIMARY KEY(namespace, approval_id))""")
    connection.commit()
    connection.close()
    store = SqliteApprovalStore(path)
    assert store.list() == ()
    SqliteApprovalStore(path)  # idempotent


# -- AGT-04: exceptional actions are detected by default and route to approval --

def test_known_symbols_default_to_the_configured_tradeable_symbols(monkeypatch):
    monkeypatch.setenv("TRADE_SYMBOL", "BTC:BTC")
    assert {"BTC"} <= configured_tradeable_symbols()
    decision = _decision(0.95)
    assert detect_exceptional_actions(_request(), decision, ApprovalPolicy(risk_limits=RiskLimits())) == ()
    other = _request().model_copy(update={"active_symbol": "ETH"})
    assert detect_exceptional_actions(other, decision, ApprovalPolicy(risk_limits=RiskLimits())) == ("new_symbol",)
    monkeypatch.setenv("WORKFLOW_APPROVAL_KNOWN_SYMBOLS", "ETH,SOL")
    assert detect_exceptional_actions(other, decision, ApprovalPolicy(risk_limits=None)) == ()


def test_unknown_symbol_configuration_fails_closed_in_a_trading_process(monkeypatch):
    decision = _decision(0.95)
    assert detect_exceptional_actions(_request(), decision, ApprovalPolicy(risk_limits=None)) == ()  # relaxed: off
    _strict(monkeypatch)
    # A strict process that cannot trade (backend API, offline evaluation) leaves the check off.
    assert detect_exceptional_actions(_request(), decision, ApprovalPolicy(risk_limits=RiskLimits())) == ()
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "true")
    assert detect_exceptional_actions(_request(), decision, ApprovalPolicy(risk_limits=RiskLimits())) == ("new_symbol",)
    monkeypatch.setenv("TRADE_SYMBOL", "BTC")
    assert detect_exceptional_actions(_request(), decision, ApprovalPolicy(risk_limits=RiskLimits())) == ()
    # Risk limits that cannot be loaded leave the size unbounded: approval, not a silent pass.
    monkeypatch.setattr(approvals_module, "_risk_limits_from_environment", lambda environ=None: None)
    assert detect_exceptional_actions(_request(), decision, ApprovalPolicy()) == ("envelope_limits_unavailable",)


def test_envelope_size_is_computed_from_the_intent_and_risk_limits():
    limits = RiskLimits(max_position_notional_to_equity=3.0, max_order_notional_usd=0.0, max_planned_loss_ratio=0.01)
    policy = ApprovalPolicy(known_symbols=None, risk_limits=limits)
    # Equity 10k, 1% planned loss = 100 USD over a 2% stop = 5000 requested; envelope 3x equity = 30000.
    size = envelope_size(_request(account_equity_usd=10_000.0), _decision(0.95), policy)
    assert (size.requested_notional_usd, size.envelope_notional_usd, size.above) == (5000.0, 30000.0, False)
    tight = _decision(0.95).model_copy(update={"stop_price": 99.9})  # 0.1% stop -> 100k requested
    assert envelope_size(_request(account_equity_usd=10_000.0), tight, policy).above
    # Open same-side exposure uses up the envelope; the order cap binds too.
    held = _request(account_equity_usd=10_000.0, symbol_position={"side": "long", "notional_usd": 27_000.0})
    assert envelope_size(held, _decision(0.95), policy).envelope_notional_usd == 3000.0
    capped = ApprovalPolicy(known_symbols=None, risk_limits=RiskLimits(max_order_notional_usd=1000.0))
    no_equity = envelope_size(_request(), _decision(0.95), capped)  # MAX_PLANNED_LOSS_USD fallback: 100 / 2%
    assert (no_equity.requested_notional_usd, no_equity.envelope_notional_usd) == (5000.0, 1000.0)
    # Every cap disabled: the envelope is unknown and the pre-trade guard is the bound.
    disabled = ApprovalPolicy(known_symbols=None, risk_limits=RiskLimits(max_position_notional_to_equity=0.0))
    assert envelope_size(_request(), _decision(0.95), disabled).envelope_notional_usd is None


@pytest.mark.parametrize("context, policy_values, reason", [
    ({"symbol_position": {"side": "short", "size": 1.0}}, {}, "reversal_of_open_position"),
    ({}, {"known_symbols": {"ETH"}}, "new_symbol"),
    ({"account_equity_usd": 2_000.0}, {"risk_limits": RiskLimits(max_order_notional_usd=500.0)},
     "above_envelope_size"),
])
def test_each_exceptional_action_routes_to_approval(tmp_path, context, policy_values, reason):
    policy = ApprovalPolicy(**{"known_symbols": None, "risk_limits": None, **policy_values})
    gateway = _gateway(tmp_path, policy=policy)
    request = _request(**context)
    result = CoordinatedWorkflow().invoke(request, _services(request, _decision(0.95), gateway))
    assert result.terminal_mode is TerminalMode.NEEDS_APPROVAL and result.final_action is Action.NO_TRADE
    assert f"approval_reason:{reason}" in result.route_history
    approval_id = next(step.split(":", 1)[1] for step in result.route_history if step.startswith("approval_request:"))
    assert gateway.store.get(approval_id).reasons == (reason,)
    stored = json.loads(gateway.store.get(approval_id).recheck_json)
    assert set(stored) == {"request", "reports"}
