"""REL-08: degradation ladder rungs, triggers, recovery, and risk checks at every rung."""

from __future__ import annotations

import pytest

import market_agent.workflow_graph as graph_module
from market_agent.ops import trader_metrics
from market_agent.ops.metrics import MetricsRegistry
from market_agent.security.verdicts import SecurityVerdict
from market_agent.workflow_contracts import (
    Action,
    AgentReport,
    DecisionDraft,
    KnowledgeStatus,
    ModelTier,
    ReportStatus,
    TaskType,
    TerminalMode,
    WorkflowBudgetState,
    WorkflowMode,
    WorkflowRequest,
)
from market_agent.workflow_coordinator_agent import plan_request
from market_agent.workflow_degradation import (
    DegradationLadder,
    DegradationLevel,
    DegradationPolicy,
    DegradationSignals,
    default_degradation_ladder,
    evaluate_signals,
)
from market_agent.workflow_graph import CoordinatedWorkflow, WorkflowServices
from market_agent.workflow_observation import CoreNodeName, ExecutionObservationCollector
from market_agent.workflow_risk_gate import MarketDataFreshness, RiskPolicy


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def registry():
    registry = MetricsRegistry()
    trader_metrics.use_registry(registry)
    yield registry
    trader_metrics.use_registry(MetricsRegistry())


def _gauge(registry) -> float:
    for line in registry.render().splitlines():
        if line.startswith("workflow_degradation_level "):
            return float(line.split()[1])
    raise AssertionError("workflow_degradation_level is not exported")


# -- triggers ---------------------------------------------------------------

@pytest.mark.parametrize("signals, level, trigger", [
    (DegradationSignals(), DegradationLevel.FULL, None),
    (DegradationSignals(provider_error_rate=0.25), DegradationLevel.REDUCED, "provider_error_rate"),
    (DegradationSignals(provider_error_rate=0.5), DegradationLevel.MINIMAL, "provider_error_rate"),
    (DegradationSignals(provider_error_rate=0.9), DegradationLevel.NO_TRADE, "provider_error_rate"),
    (DegradationSignals(breaker_open=True), DegradationLevel.MINIMAL, "breaker_open"),
    (DegradationSignals(breaker_open=True, all_breakers_open=True), DegradationLevel.NO_TRADE, "breaker_open"),
    (DegradationSignals(budget_pressure=0.75), DegradationLevel.REDUCED, "budget_pressure"),
    (DegradationSignals(budget_pressure=1.0), DegradationLevel.NO_TRADE, "budget_pressure"),
    (DegradationSignals(latency_seconds=25.0), DegradationLevel.REDUCED, "latency_over_target"),
    (DegradationSignals(latency_seconds=35.0), DegradationLevel.MINIMAL, "latency_over_target"),
    (DegradationSignals(data_stale=True), DegradationLevel.NO_TRADE, "data_staleness"),
])
def test_each_trigger_selects_its_rung(signals, level, trigger):
    decision = evaluate_signals(signals, DegradationPolicy())
    assert decision.level is level
    assert decision.triggers == ((trigger,) if trigger else ())


def test_ladder_degrades_on_errors_and_recovers_one_rung_per_quiet_window(registry):
    clock = Clock()
    changes = []
    ladder = DegradationLadder(policy=DegradationPolicy(quiet_window_seconds=60, window_seconds=120),
                               clock=clock, listener=lambda old, new, why: changes.append((old, new, why)))
    assert ladder.level() is DegradationLevel.FULL and _gauge(registry) == 0
    for ok in (False, False, True, False, False):
        ladder.record_provider_call(success=ok, latency_seconds=1.0)
    assert ladder.level() is DegradationLevel.NO_TRADE and _gauge(registry) == 3
    assert changes[-1][2] == ("provider_error_rate",)
    clock.now += 130  # the failures leave the measurement window
    assert ladder.level() is DegradationLevel.MINIMAL  # quiet since the last pressure -> one rung up
    clock.now += 30
    assert ladder.level() is DegradationLevel.MINIMAL  # not yet a full quiet window
    clock.now += 31
    assert ladder.level() is DegradationLevel.REDUCED
    clock.now += 61
    assert ladder.level() is DegradationLevel.FULL and _gauge(registry) == 0
    assert [new for _old, new, _why in changes] == [DegradationLevel.NO_TRADE, DegradationLevel.MINIMAL,
                                                   DegradationLevel.REDUCED, DegradationLevel.FULL]


def test_breaker_and_budget_triggers_and_recovery():
    clock = Clock()
    ladder = DegradationLadder(policy=DegradationPolicy(quiet_window_seconds=10, window_seconds=20), clock=clock)
    ladder.set_breaker(open_=True)
    assert ladder.level() is DegradationLevel.MINIMAL
    ladder.set_breaker(open_=False)
    ladder.record_budget_pressure(0.95)
    assert ladder.level() is DegradationLevel.MINIMAL
    clock.now += 25  # budget reading is older than the window and the ladder was quiet
    assert ladder.level() is DegradationLevel.REDUCED


def test_ladder_is_off_unless_enabled():
    assert default_degradation_ladder({}) is None
    assert isinstance(default_degradation_ladder({"WORKFLOW_DEGRADATION_ENABLED": "true"}), DegradationLadder)


# -- rungs in the graph -----------------------------------------------------

def _request(**context) -> WorkflowRequest:
    return WorkflowRequest(workflow_id="workflow-ladder", trace_id="5" * 32, user_query="BTC", trigger_reason="manual",
                           trade_symbol_context={"execution_symbol": "BTC", **context} if context else None,
                           active_symbol="BTC")


def _decision() -> DecisionDraft:
    return DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
                         execute_now=True, entry_price=100.0, stop_price=98.0, decision_confidence=0.9,
                         selected_setup="breakout")


class Spy:
    def __init__(self) -> None:
        self.dispatched: list[tuple] = []
        self.risk_policies: list[RiskPolicy] = []
        self.guardian_calls = 0
        self.trigger_checks = 0
        self.planned = 0


def _services(request, ladder, spy, *, risk_policy=None, observer=None) -> WorkflowServices:
    budget = WorkflowBudgetState(mode=WorkflowMode.ACTIVE, elapsed_seconds=0.0, remaining_cost=0.6,
                                 reserved_cost=0.0, settled_cost=0.0, remaining_attempts=8)

    def plan(value):
        spy.planned += 1
        return plan_request(value, budget)

    def dispatch(plan_value):
        spy.dispatched.append(tuple((task.task_type, task.model_tier) for task in plan_value.tasks))
        return tuple(AgentReport(task_id=task.task_id, workflow_id=request.workflow_id, trace_id=request.trace_id,
                                 status=ReportStatus.COMPLETED, knowledge_status=KnowledgeStatus.KNOWN,
                                 uncertainty_reason=None, summary="ok", evidence_refs=("e1",))
                     for task in plan_value.tasks)

    def guardian(*_args):
        spy.guardian_calls += 1
        return SecurityVerdict(subject_id="x", stage="action", action="allow", risk_score=0.0)

    return WorkflowServices(
        plan=plan, dispatch=dispatch, recover=lambda p, r: (p, r), decide=lambda *_a: _decision(),
        technical=lambda _r: None, verify=lambda *_a: _decision(),
        risk_policy=risk_policy or RiskPolicy(require_technical_confirmation=False),
        guardian=guardian, approvals=None, degradation=ladder, execution_observer=observer,
    )


@pytest.fixture()
def spied(monkeypatch):
    spy = Spy()
    real_risk, real_trigger = graph_module.evaluate_risk, graph_module._trigger_refusal

    def risk(decision, *, technical, policy):
        spy.risk_policies.append(policy)
        return real_risk(decision, technical=technical, policy=policy)

    def trigger(request):
        spy.trigger_checks += 1
        return real_trigger(request)

    monkeypatch.setattr(graph_module, "evaluate_risk", risk)
    monkeypatch.setattr(graph_module, "_trigger_refusal", trigger)
    return spy


def _ladder_at(level: DegradationLevel) -> DegradationLadder:
    ladder = DegradationLadder(clock=Clock())
    ladder.force(level, "test")
    return ladder


def test_full_rung_runs_every_specialist_and_every_check(spied):
    request = _request()
    result = CoordinatedWorkflow().invoke(request, _services(request, _ladder_at(DegradationLevel.FULL), spied))
    assert result.terminal_mode is TerminalMode.PLAYBOOK
    assert "degradation:full" in result.route_history
    assert [kind for kind, _tier in spied.dispatched[0]] == [TaskType.MARKET_CONTEXT, TaskType.FUNDAMENTAL,
                                                             TaskType.TECHNICAL]
    assert (len(spied.risk_policies), spied.trigger_checks, spied.guardian_calls) == (1, 1, 1)


def test_reduced_rung_skips_optional_specialists_but_keeps_every_check(spied):
    request = _request()
    result = CoordinatedWorkflow().invoke(request, _services(request, _ladder_at(DegradationLevel.REDUCED), spied))
    assert result.terminal_mode is TerminalMode.PLAYBOOK
    assert "degradation:reduced" in result.route_history
    assert [kind for kind, _tier in spied.dispatched[0]] == [TaskType.FUNDAMENTAL, TaskType.TECHNICAL]
    assert (len(spied.risk_policies), spied.trigger_checks, spied.guardian_calls) == (1, 1, 1)


def test_minimal_rung_uses_cheap_model_and_requires_technical_confirmation(spied):
    request = _request()
    result = CoordinatedWorkflow().invoke(request, _services(request, _ladder_at(DegradationLevel.MINIMAL), spied))
    assert spied.dispatched[0] == ((TaskType.TECHNICAL, ModelTier.LUNA),)
    # The host policy did not require confirmation; MINIMAL does, so without a
    # technical analysis the risk gate refuses the trade.
    assert spied.risk_policies[0].require_technical_confirmation is True
    assert result.terminal_mode is TerminalMode.UNKNOWN and result.final_action is Action.NO_TRADE


def test_no_trade_rung_dispatches_nothing_and_ends_in_no_trade(spied):
    request = _request()
    observer = ExecutionObservationCollector(request.workflow_id, request.trace_id)
    result = CoordinatedWorkflow().invoke(request, _services(request, _ladder_at(DegradationLevel.NO_TRADE), spied,
                                                             observer=observer))
    assert result.terminal_mode is TerminalMode.NO_TRADE and result.final_action is Action.NO_TRADE
    assert "degradation:no_trade" in result.route_history
    assert (spied.planned, spied.dispatched) == (0, [])
    assert tuple(item.node for item in observer.checkpoints()) == (CoreNodeName.PLAN,)


@pytest.mark.parametrize("level", [DegradationLevel.FULL, DegradationLevel.REDUCED, DegradationLevel.MINIMAL])
def test_risk_freshness_trigger_and_guardian_checks_run_at_every_trading_rung(spied, level):
    request = _request()
    fresh = MarketDataFreshness(age_seconds=5.0)
    policy = RiskPolicy(require_technical_confirmation=False, min_confidence=0.95, market_data=fresh)
    result = CoordinatedWorkflow().invoke(request, _services(request, _ladder_at(level), spied, risk_policy=policy))
    # The host's stricter confidence floor still rejects at every rung.
    assert result.terminal_mode is not TerminalMode.PLAYBOOK
    assert len(spied.risk_policies) == 1 and spied.risk_policies[0].market_data is fresh
    assert spied.risk_policies[0].min_confidence == 0.95


@pytest.mark.parametrize("level", [DegradationLevel.FULL, DegradationLevel.REDUCED, DegradationLevel.MINIMAL])
def test_guardian_veto_holds_at_every_rung(spied, level, monkeypatch):
    request = _request()
    services = _services(request, _ladder_at(level), spied)
    services = WorkflowServices(**{**{name: getattr(services, name) for name in services.__dataclass_fields__},
                                   "guardian": lambda *_a: SecurityVerdict(subject_id="x", stage="action",
                                                                           action="veto", risk_score=1.0)})
    result = CoordinatedWorkflow().invoke(request, services)
    assert result.final_action is Action.NO_TRADE and result.playbook_payload is None
    if level is DegradationLevel.MINIMAL:
        # The stricter MINIMAL gate refuses first (no technical confirmation).
        assert result.route_history[-1] == "risk_rejected"
    else:
        assert result.terminal_mode is TerminalMode.NO_TRADE and "guardian_veto" in result.route_history


def test_stale_data_moves_the_run_to_no_trade(spied):
    request = _request()
    stale = MarketDataFreshness(age_seconds=10_000.0, max_age_seconds=900.0)
    result = CoordinatedWorkflow().invoke(request, _services(
        request, _ladder_at(DegradationLevel.FULL), spied,
        risk_policy=RiskPolicy(require_technical_confirmation=False, market_data=stale)))
    assert result.terminal_mode is TerminalMode.NO_TRADE
    assert "degradation_trigger:data_staleness" in result.route_history and spied.dispatched == []


def test_graph_feeds_provider_errors_back_into_the_ladder():
    from market_agent.workflow_observation import AttemptUsage

    request = _request()
    clock = Clock()
    ladder = DegradationLadder(policy=DegradationPolicy(minimum_samples=2), clock=clock)
    observer = ExecutionObservationCollector(request.workflow_id, request.trace_id)
    spy = Spy()
    services = _services(request, ladder, spy, observer=observer)
    plan_task = plan_request(request, WorkflowBudgetState(
        mode=WorkflowMode.ACTIVE, elapsed_seconds=0.0, remaining_cost=0.6, reserved_cost=0.0, settled_cost=0.0,
        remaining_attempts=8)).tasks[2]
    for attempt in range(2):
        observer.record_attempt(AttemptUsage(
            workflow_id=request.workflow_id, trace_id=request.trace_id, task_id=plan_task.task_id, attempt=attempt,
            node=CoreNodeName.DISPATCH, provider="openai", provider_request_id=f"failed-{attempt}",
            model_id="gpt-5.6-luna", model_tier="luna", pricing_version="reservation-v1",
            pricing_model_id="gpt-5.6-luna", pricing_band="short", tokens=None, estimated_cost_usd=0.01,
            latency_ms=100, source="provider_usage_unavailable",
        ))
    CoordinatedWorkflow().invoke(request, services)
    assert ladder.level() is DegradationLevel.NO_TRADE


def test_open_circuit_breaker_moves_the_ladder_down():
    from market_agent.workflow_circuit_breaker import CircuitBreaker
    from market_agent.workflow_degradation import observe_breaker

    ladder = DegradationLadder(clock=Clock())
    breaker = CircuitBreaker(failure_threshold=1, cooldown=30.0)
    breaker.record("gpt-5.6-sol", "technical", False, 1.0)
    breaker.record("gpt-5.6-luna", "technical", True, 1.0)
    observe_breaker(ladder, breaker)
    assert ladder.level() is DegradationLevel.MINIMAL
    breaker.record("gpt-5.6-luna", "technical", False, 2.0)
    observe_breaker(ladder, breaker)
    assert ladder.level() is DegradationLevel.NO_TRADE
    observe_breaker(ladder, object())  # unreadable breaker fails closed
    assert ladder.level() is DegradationLevel.NO_TRADE
