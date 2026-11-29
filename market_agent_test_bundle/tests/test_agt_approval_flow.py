"""AGT-04: escalated or exceptional intents wait for a person; a timeout cancels."""

from __future__ import annotations

import json

import pytest

from market_agent.approvals import (
    ApprovalError,
    ApprovalGateway,
    ApprovalPolicy,
    MarketQuote,
    SlackNotifier,
    SqliteApprovalStore,
    TelegramNotifier,
    WebhookNotifier,
    detect_exceptional_actions,
    main,
    verify_webhook,
)
from market_agent.workflow_contracts import (
    Action,
    AgentReport,
    AgentTask,
    CoordinatorPlan,
    DecisionDraft,
    KnowledgeStatus,
    ModelTier,
    ReportStatus,
    RiskAssessment,
    TaskDifficulty,
    TaskType,
    TerminalMode,
    WorkflowMode,
    WorkflowRequest,
    WorkflowResult,
)
from market_agent.execution.order_journal import OrderJournal
from market_agent.security.verdicts import SecurityVerdict
from market_agent.workflow_graph import CoordinatedWorkflow, WorkflowServices
from market_agent.workflow_playbook_assembler import assemble_playbook
from market_agent.workflow_risk_gate import RiskPolicy
from market_agent.workflow_state_machine import approval_transition_allowed

TRACE = "4" * 32


class Clock:
    def __init__(self, now: float = 1_800_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class Recorder:
    def __init__(self) -> None:
        self.sent = []

    def notify(self, record) -> None:
        self.sent.append(record.approval_id)


def _request(**context) -> WorkflowRequest:
    return WorkflowRequest(
        workflow_id="workflow-approval", trace_id=TRACE, user_query="BTC", trigger_reason="manual",
        trade_symbol_context={"execution_symbol": "BTC", **context}, active_symbol="BTC",
    )


def _decision(confidence: float) -> DecisionDraft:
    return DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
                         execute_now=True, entry_price=100.0, stop_price=98.0, decision_confidence=confidence,
                         selected_setup="breakout")


def _services(request: WorkflowRequest, decision: DecisionDraft, gateway, **overrides) -> WorkflowServices:
    task = AgentTask(
        task_id="technical-1", workflow_id=request.workflow_id, trace_id=request.trace_id,
        task_type=TaskType.TECHNICAL, objective="Analyze technical evidence.", context_summary_id="summary-1",
        allowed_data=("context_summary",), allowed_tools=(), expected_output="technical-v1",
        acceptance_criteria=("Return report.",), difficulty=TaskDifficulty.NORMAL, model_tier=ModelTier.TERRA,
        prompt_version="technical-v1", attempt_timeout_seconds=30, maximum_retries=1, reserved_cost=0.05,
        remaining_workflow_cost=0.10, analysis_steps=("Inspect.", "Assess.", "Return."),
        escalation_rule="return_to_coordinator", conflict_return_rule="return_typed_conflict",
    )
    plan = CoordinatorPlan(workflow_id=request.workflow_id, trace_id=request.trace_id, revision=0,
                           mode=WorkflowMode.ACTIVE, tasks=(task,))
    report = AgentReport(task_id=task.task_id, workflow_id=request.workflow_id, trace_id=request.trace_id,
                         status=ReportStatus.COMPLETED, knowledge_status=KnowledgeStatus.KNOWN,
                         uncertainty_reason=None, summary=json.dumps({"action": "long", "setup": "breakout"}),
                         evidence_refs=("e1",))
    values = dict(plan=lambda _r: plan, dispatch=lambda _p: (report,), recover=lambda p, r: (p, r),
                  decide=lambda *_a: decision, technical=lambda _r: None, verify=lambda *_a: decision,
                  risk_policy=RiskPolicy(require_technical_confirmation=False), guardian=None,
                  approvals=gateway, degradation=None)
    values.update(overrides)
    return WorkflowServices(**values)


@pytest.fixture(autouse=True)
def _no_configured_symbols(monkeypatch):
    # The new-symbol check defaults to the configured tradeable symbols; these
    # tests run without a configured symbol (relaxed mode: check off).
    for name in ("TRADE_SYMBOL", "TRADE_SYMBOLS", "WORKFLOW_APPROVAL_KNOWN_SYMBOLS", "RISK_SYMBOL_ALLOWLIST"):
        monkeypatch.delenv(name, raising=False)


def allow_guardian(request, decision, reports):
    return SecurityVerdict(subject_id="intent-test", stage="action", action="allow", risk_score=0.0,
                           labels=("test_allow",))


def journal_decisions(journal: OrderJournal) -> list[dict]:
    return [entry["payload"] for entry in journal.iter_entries() if entry["kind"] == "approval_decision"]


@pytest.fixture()
def gateway(tmp_path):
    clock = Clock()
    journal = OrderJournal(tmp_path / "orders.jsonl")
    # The graph below runs without technical confirmation and Guardian; the
    # approval re-check uses the same policy (and a permissive Guardian).
    built = ApprovalGateway(store=SqliteApprovalStore(tmp_path / "approvals.sqlite3"), notifier=Recorder(),
                            clock=clock, risk_policy=RiskPolicy(require_technical_confirmation=False),
                            guardian=allow_guardian, journal=journal)
    built.test_clock, built.test_journal = clock, journal  # type: ignore[attr-defined]
    return built


def _needs_approval(gateway, confidence=0.70, **context):
    request = _request(**context)
    result = CoordinatedWorkflow().invoke(request, _services(request, _decision(confidence), gateway))
    assert result.terminal_mode is TerminalMode.NEEDS_APPROVAL
    approval_id = next(step.split(":", 1)[1] for step in result.route_history if step.startswith("approval_request:"))
    return result, approval_id


def test_confidence_band_escalation_ends_in_needs_approval_with_a_durable_request(gateway):
    result, approval_id = _needs_approval(gateway)
    assert result.final_action is Action.NO_TRADE and result.playbook_payload is None
    assert "approval_reason:risk_requires_escalation" in result.route_history
    record = gateway.store.get(approval_id)
    assert record is not None and record.status == "pending"
    assert record.intent == _decision(0.70)
    assert record.expires_at - record.created_at == pytest.approx(600.0)
    assert "confidence=0.70" in record.evidence_summary and "risk_policy_satisfied" in record.evidence_summary
    assert gateway.notifier.sent == [approval_id] and record.notification == "sent"
    # Re-delivery of the same workflow writes nothing new and does not re-notify.
    _, again = _needs_approval(gateway)
    assert again == approval_id and gateway.notifier.sent == [approval_id]


def test_high_confidence_bounded_write_still_becomes_a_playbook(gateway):
    request = _request()
    result = CoordinatedWorkflow().invoke(request, _services(request, _decision(0.90), gateway))
    assert result.terminal_mode is TerminalMode.PLAYBOOK
    assert gateway.store.list() == ()


def test_without_an_approval_store_an_escalated_intent_is_no_trade():
    request = _request()
    result = CoordinatedWorkflow().invoke(request, _services(request, _decision(0.70), None))
    assert result.terminal_mode is TerminalMode.UNKNOWN and result.final_action is Action.NO_TRADE
    assert result.route_history[-2:] == ("needs_approval", "approval_unavailable")


def test_store_failure_fails_closed(gateway):
    class Broken:
        policy = ApprovalPolicy()

        def request_approval(self, *_args):
            raise OSError("disk full")

    request = _request()
    result = CoordinatedWorkflow().invoke(request, _services(request, _decision(0.70), Broken()))
    assert result.terminal_mode is TerminalMode.UNKNOWN


def test_assembler_never_turns_an_escalated_risk_into_a_playbook():
    risk = RiskAssessment(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, accepted=True,
                          reason_codes=("risk_policy_satisfied",), requires_escalation=True)
    result = assemble_playbook(workflow_id="w", trace_id="t", decision=_decision(0.7), risk=risk)
    assert result.terminal_mode is TerminalMode.UNKNOWN
    with pytest.raises(ValueError):
        WorkflowResult(workflow_id="w", trace_id="t", knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None,
                       terminal_mode=TerminalMode.NEEDS_APPROVAL, final_action=Action.NO_TRADE,
                       playbook_payload=_decision(0.7))


def test_exceptional_actions_route_to_approval(gateway):
    decision = _decision(0.95)
    assert detect_exceptional_actions(_request(symbol_is_new=True), decision) == ("new_symbol",)
    assert detect_exceptional_actions(_request(), decision, ApprovalPolicy(known_symbols={"ETH"})) == (
        "new_symbol",)
    assert detect_exceptional_actions(_request(symbol_position={"side": "short"}), decision) == (
        "reversal_of_open_position",)
    assert detect_exceptional_actions(_request(requested_notional_usd=5000, envelope_notional_usd=1000),
                                      decision) == ("above_envelope_size",)
    assert detect_exceptional_actions(_request(symbol_position={"side": "long"}), decision) == ()
    result, approval_id = _needs_approval(gateway, confidence=0.95, symbol_is_new=True)
    assert "approval_reason:new_symbol" in result.route_history
    assert gateway.store.get(approval_id).reasons == ("new_symbol",)


def test_approval_in_time_and_within_tolerance_records_an_approved_intent(gateway):
    _, approval_id = _needs_approval(gateway)
    clock = gateway.test_clock
    clock.now += 120
    outcome = gateway.approve(approval_id, principal="alice", quote=MarketQuote(price=100.2, as_of=clock.now - 5))
    assert outcome.record.status == "approved" and outcome.record.decided_by == "alice"
    assert outcome.playbook.terminal_mode is TerminalMode.PLAYBOOK
    assert outcome.playbook.playbook_payload == _decision(0.70)
    assert "approval_recheck_passed" in outcome.playbook.route_history
    assert outcome.record.approved_until == pytest.approx(clock.now + 60.0)
    assert json.loads(gateway.store.get(approval_id).playbook_json)["terminal_mode"] == "playbook"
    (decision,) = journal_decisions(gateway.test_journal)
    assert decision["outcome"] == "approved" and decision["principal"] == "alice"
    assert decision["prices"]["market"]["price"] == 100.2 and decision["prices"]["client_quote_used"] is True
    with pytest.raises(ApprovalError) as error:
        gateway.approve(approval_id, principal="alice", quote=MarketQuote(price=100.0, as_of=clock.now))
    assert error.value.code == "approval_not_pending"


def test_timeout_cancels_and_a_late_approval_never_executes(gateway):
    _, approval_id = _needs_approval(gateway)
    clock = gateway.test_clock
    clock.now += 601
    with pytest.raises(ApprovalError) as error:
        gateway.approve(approval_id, principal="alice", quote=MarketQuote(price=100.0, as_of=clock.now))
    assert error.value.code == "approval_expired"
    record = gateway.store.get(approval_id)
    assert record.status == "expired" and record.playbook_json is None
    assert [item["outcome"] for item in journal_decisions(gateway.test_journal)] == ["refused"]


def test_expiry_sweep_cancels_pending_requests(gateway):
    _, approval_id = _needs_approval(gateway)
    gateway.test_clock.now += 3600
    assert gateway.expire_due() == (approval_id,)
    assert gateway.store.get(approval_id).decision_note == "approval_timeout_cancelled"


@pytest.mark.parametrize("price, code", [(101.0, "market_moved_beyond_tolerance"), (97.0, "market_crossed_stop")])
def test_market_moved_cancels_the_intent(gateway, price, code):
    gateway.policy = ApprovalPolicy(price_tolerance_fraction=0.005 if code != "market_crossed_stop" else 0.5)
    _, approval_id = _needs_approval(gateway)
    with pytest.raises(ApprovalError) as error:
        gateway.approve(approval_id, principal="alice", quote=MarketQuote(price=price, as_of=gateway.test_clock()))
    assert error.value.code == code
    assert gateway.store.get(approval_id).status == "cancelled"
    assert [item["outcome"] for item in journal_decisions(gateway.test_journal)] == ["cancelled"]


def test_unverifiable_market_refuses_but_keeps_the_request(gateway):
    _, approval_id = _needs_approval(gateway)
    for quote, code in ((None, "market_recheck_unavailable"),
                        (MarketQuote(price=100.0, as_of=gateway.test_clock() - 3600), "market_price_stale")):
        with pytest.raises(ApprovalError) as error:
            gateway.approve(approval_id, principal="alice", quote=quote)
        assert error.value.code == code
    assert gateway.store.get(approval_id).status == "pending"


def test_reject_is_final(gateway):
    _, approval_id = _needs_approval(gateway)
    assert gateway.reject(approval_id, principal="bob", note="too risky").status == "rejected"
    with pytest.raises(ApprovalError):
        gateway.approve(approval_id, principal="alice", quote=MarketQuote(price=100.0, as_of=gateway.test_clock()))
    assert not approval_transition_allowed("rejected", "approved")
    assert approval_transition_allowed("pending", "expired") and not approval_transition_allowed(None, "approved")


def test_notification_failure_is_recorded_and_the_request_still_expires(tmp_path):
    class Down:
        def notify(self, _record):
            raise ConnectionError("unreachable")

    clock = Clock()
    gateway = ApprovalGateway(store=SqliteApprovalStore(tmp_path / "a.sqlite3"), notifier=Down(), clock=clock)
    _, approval_id = _needs_approval(gateway)
    assert gateway.store.get(approval_id).notification == "failed:ConnectionError"


def test_webhook_notifier_signs_with_hmac_and_requires_https(gateway):
    _, approval_id = _needs_approval(gateway)
    sent = []
    notifier = WebhookNotifier("https://hooks.example.test/approvals", "s" * 32, clock=lambda: 1_800_000_000,
                               transport=lambda url, body, headers, timeout: sent.append((url, body, headers)) or 204)
    notifier.notify(gateway.store.get(approval_id))
    url, body, headers = sent[0]
    assert verify_webhook(b"s" * 32, headers["X-Approval-Timestamp"], body, headers["X-Approval-Signature"])
    assert not verify_webhook(b"s" * 32, headers["X-Approval-Timestamp"], body + b" ", headers["X-Approval-Signature"])
    assert json.loads(body)["approval_id"] == approval_id and "intent" not in json.loads(body)
    with pytest.raises(ValueError):
        WebhookNotifier("http://hooks.example.test/approvals", "s" * 32)
    with pytest.raises(ValueError):
        WebhookNotifier("https://hooks.example.test/approvals", "short")
    failing = WebhookNotifier("https://hooks.example.test/approvals", "s" * 32, transport=lambda *_a: 500)
    with pytest.raises(RuntimeError):
        failing.notify(gateway.store.get(approval_id))


def test_chat_adapters_are_stubs_until_a_sender_is_injected(gateway):
    _, approval_id = _needs_approval(gateway)
    record = gateway.store.get(approval_id)
    with pytest.raises(NotImplementedError):
        TelegramNotifier("chat-1").notify(record)
    with pytest.raises(NotImplementedError):
        SlackNotifier().notify(record)
    messages = []
    TelegramNotifier("chat-1", send=messages.append).notify(record)
    SlackNotifier(send=messages.append).notify(record)
    assert messages[0]["chat_id"] == "chat-1" and approval_id in messages[0]["text"]
    assert approval_id in messages[1]["text"]


def test_cli_lists_approves_and_rejects(gateway, capsys):
    _, approval_id = _needs_approval(gateway)
    assert main(["list"], gateway=gateway) == 0
    assert approval_id in capsys.readouterr().out
    now = gateway.test_clock()
    assert main(["approve", approval_id, "--by", "carol", "--price", "100.1", "--as-of", str(now)],
                gateway=gateway) == 0
    assert gateway.store.get(approval_id).decided_by == "cli:carol"
    assert main(["reject", approval_id, "--by", "carol"], gateway=gateway) == 1
    assert "approval_not_pending" in capsys.readouterr().err
