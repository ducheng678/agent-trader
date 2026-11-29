"""Regression tests for the Phase 4 review (M3, M6, L2, L3, AGT-02 cross-check, recovery rounds)."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import market_agent.workflow_execution_backend as execution_backend
import market_agent.workflow_production_application as production_module
from market_agent.data import MarketSnapshotBuilder, SnapshotPolicy, snapshot_from_context
from market_agent.data.grounding import evidence_number_pool, level_violation, unsupported_numbers
from market_agent.workflow_circuit_breaker import CircuitBreaker
from market_agent.workflow_contracts import (
    Action,
    AgentReport,
    DecisionDraft,
    KnowledgeStatus,
    ReportStatus,
    TerminalMode,
    WorkflowBudgetState,
    WorkflowMode,
)
from market_agent.workflow_coordinator_agent import _OrderedObservations
from market_agent.workflow_degradation import DegradationLadder, DegradationLevel, DegradationPolicy
from market_agent.workflow_graph import CoordinatedWorkflow, RecoveryAbandoned, _feed_ladder
from market_agent.workflow_graph_checkpoint import SqliteGraphCheckpointer
from market_agent.workflow_harness import HarnessKernel
from market_agent.workflow_observation import CoreNodeName, ExecutionObservationCollector
from market_agent.workflow_risk_gate import RiskPolicy, evaluate_risk
from market_agent_test_bundle.tests.test_agt_02_market_snapshot import NOW, FakeReader
from market_agent_test_bundle.tests.test_agt_05_self_correction import (
    _TECHNICAL,
    _context,
    _digest,
    _wrong_side_long,
)
from market_agent_test_bundle.tests.test_agt_05_self_correction import _services as _coordinator_services
from market_agent_test_bundle.tests.test_agt_graph_resume import LEGAL, ProcessCrash, _fixture
from market_agent_test_bundle.tests.test_agt_graph_resume import _services as _graph_services
from market_agent_test_bundle.tests.test_host_bindings import (  # noqa: F401 - fixtures
    _playbook,
    _restore_trust_roots,
    _running,
    key_dir,
)
from market_agent_test_bundle.tests.test_workflow_harness import (  # noqa: F401 - autouse fixture
    _pin_signed_harness_receipts,
    _request,
)
from deployment.host.completion import CompletionCandidateFactory
from deployment.host.staging_run import default_payload


@pytest.fixture(autouse=True)
def _restore_trust_latch(monkeypatch):
    monkeypatch.setattr(execution_backend, "_TRUST_LATCH", None)
    monkeypatch.setattr(execution_backend, "_RECEIPT_ONLY_KEYS", None)


def _decision(action: str = "long", entry: float = 100.0, stop: float = 97.0) -> DecisionDraft:
    return DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action(action),
                         execute_now=True, entry_price=entry, stop_price=stop, decision_confidence=0.9,
                         selected_setup=f"{action}_setup")


# --- M3: setup levels are checked against the market -----------------------------


def test_invented_setup_levels_are_not_grounded_by_citing_them():
    # Converted from the review's scratch test: the snapshot says mark 80, the
    # technical specialist invents a long setup at 95/93 with current_price 80.
    technical = {"current_price": 80.0, "long_setup": {"viable": True, "confidence": 0.8,
                                                       "entry_price": 95.0, "stop_price": 93.0}}
    tech_findings = unsupported_numbers(technical, evidence_number_pool(["mark_price 80.0"]), check_levels=False)
    assert [item["path"] for item in tech_findings] == ["/long_setup/entry_price"]
    assert tech_findings[0]["reason"] == "entry_outside_mark_band"
    # The planner sees only specialist JSON; its grounded current_price anchors the check.
    planner = {"action": "long", "entry_price": 95.0, "stop_price": 93.0}
    findings = unsupported_numbers(planner, evidence_number_pool([json.dumps(technical)]), check_levels=True)
    assert findings and findings[0]["reason"] == "entry_outside_mark_band"


def test_plausible_setup_levels_pass_and_atr_widens_the_band():
    snapshot_fact = json.dumps({"data_kind": "market_snapshot", "mark_price": 100.0, "atr_pct": 2.0})
    pool = evidence_number_pool([snapshot_fact])
    assert (pool.mark, pool.atr_pct) == (100.0, 2.0)
    near = {"current_price": 100.0, "long_setup": {"viable": True, "entry_price": 103.5, "stop_price": 100.5}}
    assert unsupported_numbers(near, pool, check_levels=False) == []  # 3.5% < 2 * ATR (4%)
    assert level_violation("long", 103.5, None, mark=100.0, atr_pct=None) == "entry_outside_mark_band"
    assert level_violation("long", 101.0, 102.0, mark=100.0, atr_pct=None) == "stop_not_on_losing_side"
    assert level_violation("short", 100.0, 130.0, mark=100.0, atr_pct=None) == "stop_distance_implausible"
    assert level_violation("long", 100.0, 97.0, mark=None, atr_pct=None) == "mark_price_unknown"
    # A non-viable setup states no level to trade, so it is not checked.
    idle = {"short_setup": {"viable": False, "entry_price": 140.0}}
    assert unsupported_numbers(idle, pool, check_levels=False) == []


def test_risk_gate_rejects_an_entry_far_from_the_mark_and_fails_closed_without_one():
    policy = RiskPolicy(require_technical_confirmation=False, mark_price=100.0, atr_pct=0.5,
                        require_mark_price=True)
    assert evaluate_risk(_decision(), technical=None, policy=policy).accepted
    far = evaluate_risk(_decision(entry=95.0, stop=93.0), technical=None, policy=policy)
    assert not far.accepted and far.reason_codes == ("entry_too_far_from_mark",)
    unknown = evaluate_risk(_decision(), technical=None,
                            policy=RiskPolicy(require_technical_confirmation=False, require_mark_price=True))
    assert unknown.reason_codes == ("market_price_unknown",)
    assert unknown.knowledge_status is KnowledgeStatus.INSUFFICIENT
    # Configurable band.
    loose = RiskPolicy(require_technical_confirmation=False, mark_price=100.0, entry_mark_min_fraction=0.06)
    assert evaluate_risk(_decision(entry=95.0, stop=93.0), technical=None, policy=loose).accepted


def test_level_repair_copies_only_levels_that_pass_the_market_check():
    decision = _wrong_side_long()
    near = _coordinator_services()  # the helper passes the snapshot mark 100
    near._technical_levels[_digest(decision.model_dump(mode="json"))] = _TECHNICAL
    assert {i.path: i.value for i in near._repair_patch(_context(decision)).replacements} == {
        "/entry_price": 100.0, "/stop_price": 97.0}
    for mark in (None, 80.0):  # unknown mark, or the setup is 25% away from it
        services = _coordinator_services(market_mark=mark)
        services._technical_levels[_digest(decision.model_dump(mode="json"))] = _TECHNICAL
        patch = {i.path: i.value for i in services._repair_patch(_context(decision)).replacements}
        assert patch["/action"] == "no_trade"


# --- AGT-02: the cross-check needs an independent source ---------------------------


def test_cross_check_agreement_requires_a_different_call_and_records_sources():
    snapshot = MarketSnapshotBuilder(FakeReader(), clock=lambda: NOW, policy=SnapshotPolicy()).build("BTC")
    assert snapshot.cross_check == "agreed"
    assert set(snapshot.cross_check_sources) == {"hyperliquid.allMids", "hyperliquid.l2Book"}
    assert snapshot.context_records()[0][1]["cross_check_sources"]
    # Only midPx (same metaAndAssetCtxs response as the mark) is left: no agreement.
    same_call = MarketSnapshotBuilder(FakeReader(fail={"mids", "book"}), clock=lambda: NOW,
                                      policy=SnapshotPolicy()).build("BTC")
    assert same_call.value("mid_price") is not None
    assert same_call.cross_check == "unavailable" and same_call.cross_check_sources == ()
    # A same-call value can still raise a conflict.
    request = snapshot_from_context({"observed_at": "2027-01-15T08:00:00Z", "mark_price": 100.0, "mid_price": 100.1},
                                    symbol="BTC", now=1_800_000_000.0 + 0, max_age_seconds=10**9)
    assert request.cross_check == "unavailable"


# --- M6: resumed runs keep the original request time and never pass risk ----------


def test_graph_state_keeps_the_original_admission_time(tmp_path):
    request = _request()
    saver = SqliteGraphCheckpointer(tmp_path / "graph.sqlite")
    calls: list[str] = []
    with pytest.raises(ProcessCrash):
        CoordinatedWorkflow(checkpointer=saver).invoke(
            request, _graph_services(request, ExecutionObservationCollector(request.workflow_id, request.trace_id),
                                     calls, crash_at="decide"), started_at=1234.5)
    assert CoordinatedWorkflow(checkpointer=saver).saved_started_at(request) == 1234.5


def test_crash_after_the_risk_gate_is_not_resumed_past_it(tmp_path):
    request = _request()
    saver = SqliteGraphCheckpointer(tmp_path / "graph.sqlite")
    calls: list[str] = []
    first = ExecutionObservationCollector(request.workflow_id, request.trace_id)
    services = _graph_services(request, first, calls, crash_at=None)
    finalize_calls = []

    def crash_in_assemble(_result):
        finalize_calls.append(1)
        raise ProcessCrash()

    # Crash after the assemble checkpoint, in finalize (next node: finalize).
    from dataclasses import replace
    with pytest.raises(ProcessCrash):
        CoordinatedWorkflow(checkpointer=saver).invoke(request, replace(services, finalize=crash_in_assemble))
    assert tuple(item.node for item in first.checkpoints()) == LEGAL
    second = ExecutionObservationCollector(request.workflow_id, request.trace_id,
                                           prior_checkpoints=first.checkpoints())
    result = CoordinatedWorkflow(checkpointer=saver).invoke(request, _graph_services(request, second, calls,
                                                                                     crash_at=None))
    assert result.terminal_mode is TerminalMode.UNKNOWN and result.final_action is Action.NO_TRADE
    assert "risk gate" in (result.uncertainty_reason or "")
    assert saver.get_tuple({"configurable": {"thread_id": request.workflow_id}}) is None


def test_resume_refusal_rules():
    refusal = production_module._resume_refusal
    assert refusal(None, 100.0, 300.0) == "resumed run has no saved graph state with its original request time"
    assert refusal(1000.0, 1200.0, 300.0) is None
    assert "maximum resume age" in refusal(1000.0, 1301.0, 300.0)
    assert "invalid" in refusal(1000.0, 900.0, 300.0)


def test_resumed_production_run_beyond_the_resume_age_ends_safe_no_trade(tmp_path, monkeypatch):
    from market_agent.backend.settings import BackendSettings

    request = _request()
    saver = SqliteGraphCheckpointer(tmp_path / "graph.sqlite")
    crashed = ExecutionObservationCollector(request.workflow_id, request.trace_id)
    with pytest.raises(ProcessCrash):
        CoordinatedWorkflow(checkpointer=saver).invoke(
            request, _graph_services(request, crashed, [], crash_at="decide"), started_at=1000.0)
    clock = {"now": 1000.0 + 301.0}
    audit = SimpleNamespace(healthy=True, write=lambda *_a, **_k: None)
    dependencies = production_module.ProductionDependencies(
        settings=BackendSettings(environment="test"), driver_factory=lambda *_args, **_kw: object(),
        audit_writer=audit, memory_repository=None, embedding_client=None,
        completion_hook=lambda *_args: None,
        prompt_release_manager=SimpleNamespace(current=lambda: SimpleNamespace(release_digest="a" * 64)),
        clock=lambda: clock["now"], workflow_factory=lambda: CoordinatedWorkflow(checkpointer=saver),
        max_resume_age_seconds=300.0,
    )
    application = production_module.ProductionWorkflowApplication(lambda: dependencies)
    execution = application.execute_workflow(request, prior_checkpoints=crashed.checkpoints())
    assert execution.result.terminal_mode is TerminalMode.UNKNOWN
    assert "maximum resume age" in (execution.result.uncertainty_reason or "")
    assert execution.checkpoints == crashed.checkpoints()  # the durable prefix is extended by nothing
    assert saver.get_tuple({"configurable": {"thread_id": request.workflow_id}}) is None


def test_completion_factory_measures_age_at_acceptance(key_dir, tmp_path):
    bindings, request = _running(key_dir, tmp_path, default_payload("passive_event"))
    factory = bindings.completion_candidate_factory
    view = bindings.kernel.snapshot(request.workflow_id)
    late = CompletionCandidateFactory(binder=factory._binder, event_store=factory._store,
                                      clock=lambda: time.time() + 1000.0)
    assert late.derive(request, _playbook(request), view) is None
    assert late.last_rejection == "run_too_old_at_acceptance"
    # Entry far from the request snapshot's mark (100000) is rejected by the re-run gate.
    far = _playbook(request)
    far = far.model_copy(update={"playbook_payload": far.playbook_payload.model_copy(
        update={"entry_price": 90000.0, "stop_price": 88000.0})})
    assert factory.derive(request, far, view) is None and factory.last_rejection == "risk_rejected"


# --- L2: parallel dispatch accounting and a thread-safe breaker --------------------


def test_stopped_specialist_is_charged_its_in_flight_call_and_late_usage_is_refused():
    recorded: list[Any] = []
    buffer = _OrderedObservations(SimpleNamespace(record=lambda _event: None), recorded.append)
    buffer.attempt("attempt-0")
    buffer.in_flight("reservation-1")
    assert buffer.close(charge_in_flight=True) is True
    with pytest.raises(RuntimeError):
        buffer.attempt("late-attempt-1")
    buffer.flush()
    assert recorded == ["attempt-0", "reservation-1"]
    settled = _OrderedObservations(SimpleNamespace(record=lambda _event: None), recorded.append)
    settled.in_flight("reservation-0")
    settled.attempt("attempt-0")  # the call settled: nothing is pending
    assert settled.close(charge_in_flight=True) is False


def test_buffered_driver_clone_announces_calls_before_sending():
    from market_agent.evaluation.node_fakes import FakeClock, ReferenceResponder, ScriptedTransport, build_driver
    from market_agent.workflow_coordinator_agent import _buffered_driver

    driver = build_driver(ScriptedTransport(ReferenceResponder()), clock=FakeClock(), attempt_observer=lambda v: v)
    clone, buffer = _buffered_driver(driver)
    assert clone._in_flight_observer == buffer.in_flight and driver._in_flight_observer is None


def test_circuit_breaker_is_thread_safe():
    breaker = CircuitBreaker(failure_threshold=1000, cooldown=0.0)
    barrier = threading.Barrier(8)

    def hammer():
        barrier.wait()
        for _ in range(500):
            breaker.record("terra", "technical", False, 0.0)

    threads = [threading.Thread(target=hammer) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert breaker._states[("terra", "technical")].failures == 4000
    breaker.record("terra", "technical", False, 0.0)
    assert breaker.statuses() == {("terra", "technical"): "open"}
    probes = []
    barrier = threading.Barrier(8)

    def acquire():
        barrier.wait()
        probes.append(breaker.acquire("terra", "technical", 1.0).kind)

    threads = [threading.Thread(target=acquire) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert probes.count("probe") == 1  # exactly one recovery probe


# --- L3: ladder inputs, trust-install latch, relaxed signer scope ------------------


def _ladder() -> DegradationLadder:
    return DegradationLadder(policy=DegradationPolicy(minimum_samples=1), clock=lambda: 0.0)


def test_breaker_state_reaches_the_ladder_and_seeded_attempts_are_not_recounted():
    request = _request()
    breaker = CircuitBreaker(failure_threshold=1, cooldown=30.0)
    breaker.record("terra", "technical", False, 0.0)
    ladder = _ladder()
    services = _graph_services(request, None, [], crash_at=None)
    from dataclasses import replace
    _feed_ladder({"services": replace(services, degradation=ladder, circuit_breaker=breaker)})  # type: ignore[typeddict-item]
    assert ladder.signals().breaker_open and ladder.level() >= DegradationLevel.MINIMAL

    observer = SimpleNamespace(usage=lambda: SimpleNamespace(attempts=(
        SimpleNamespace(source="provider_usage_unavailable", latency_ms=10),
        SimpleNamespace(source="provider_response", latency_ms=10))))
    fresh = _ladder()
    state = {"services": replace(services, degradation=fresh, execution_observer=observer),
             "seeded_attempt_count": 1}
    _feed_ladder(state)  # type: ignore[arg-type]
    assert fresh.signals().provider_error_rate == 0.0  # only the new (successful) call counted


def test_trusted_key_install_is_once_only(key_dir):
    from market_agent_test_bundle.tests.test_host_bindings import _env

    loaded = execution_backend.load_trusted_keys_file(key_dir / "trusted_keys.json")
    digest = execution_backend.install_trusted_execution_keys(loaded)
    assert execution_backend.install_trusted_execution_keys(loaded) == digest  # same keys: no-op
    other = execution_backend.load_trusted_keys_file(key_dir / "other" / "trusted_keys.json")
    with pytest.raises(execution_backend.InvalidExecutionInputError, match="already installed"):
        execution_backend.install_trusted_execution_keys(other)
    assert "host-rsa-test-2" not in execution_backend.trusted_execution_public_keys()
    assert execution_backend.install_trusted_keys_from_environment(_env(key_dir)) == digest


def test_relaxed_development_signer_is_trusted_for_receipts_but_never_for_artifacts(key_dir, tmp_path):
    from deployment.host.confidence import ConfidenceArtifactError, load_confidence_artifact
    from deployment.host.make_confidence_artifact import (
        DEFAULT_PARAMETERS,
        build_artifact,
        load_parameters,
        write_artifact,
    )
    from deployment.host.signers import check_signer_trusted, signer_from_environment
    from market_agent_test_bundle.tests.test_host_bindings import _env

    env = _env(key_dir, MARKET_AGENT_ENVIRONMENT="development")
    del env["MARKET_AGENT_HARNESS_TRUSTED_KEYS"]
    signer = signer_from_environment(env)
    check_signer_trusted(signer, env)
    assert execution_backend.receipt_verification_public_keys()["host-rsa-test-1"] == signer.public_key()
    assert "host-rsa-test-1" not in execution_backend.trusted_execution_public_keys()
    path = write_artifact(build_artifact(load_parameters(DEFAULT_PARAMETERS), signer), tmp_path / "artifact.json")
    from deployment.host import plans
    with pytest.raises(ConfidenceArtifactError):
        load_confidence_artifact(path, policy_version=plans.POLICY_VERSION)


# --- recovery: one round per checkpoint ---------------------------------------------


def _uncertain(task_id: str, request) -> AgentReport:
    return AgentReport(task_id=task_id, workflow_id=request.workflow_id, trace_id=request.trace_id,
                       status=ReportStatus.UNCERTAIN, knowledge_status=KnowledgeStatus.INSUFFICIENT,
                       uncertainty_reason="missing", summary="不知道", missing_evidence=("x",),
                       safe_fallback=Action.NO_TRADE)


def test_recovery_needing_a_second_round_stops_after_one_with_legal_checkpoints(monkeypatch):
    request = _request()
    plan, _report, _decision_value = _fixture(request)
    dispatched: list[int] = []

    def fake_dispatch(bound, *_args, **_kwargs):
        dispatched.append(bound.revision)
        return tuple(_uncertain(task.task_id, request) for task in bound.tasks)

    monkeypatch.setattr(production_module, "dispatch_tasks", fake_dispatch)
    monkeypatch.setattr(production_module, "bind_contexts", lambda plan_value, _contexts: plan_value)
    runtime = SimpleNamespace(
        budget=WorkflowBudgetState(mode=WorkflowMode.ACTIVE, elapsed_seconds=0.0, remaining_cost=0.6,
                                   reserved_cost=0.0, settled_cost=0.0, remaining_attempts=8),
        recovery_contexts=None, contexts=lambda _plan: {}, grants=lambda _plan: {}, driver=None,
        deadline_epoch=time.time() + 60, authorize=lambda *_a: None, memory_context=None,
        memory_tenant_id=None, memory_scope=None, prompt_pin=None, cancellation_check=lambda: False,
    )
    # Without the cap the loop would dispatch revisions 1, 2 and 3 in one recover node.
    with pytest.raises(RecoveryAbandoned) as abandoned:
        production_module._recover_one_round(runtime, plan, (_uncertain(plan.tasks[0].task_id, request),),
                                             conflicted=False)
    assert dispatched == [1] and abandoned.value.plan.revision == 1

    # Through the graph: the recover checkpoint advances the revision by exactly one,
    # the Harness accepts the sequence, and the run ends safe-unknown.
    observer = ExecutionObservationCollector(request.workflow_id, request.trace_id)
    services = _graph_services(request, observer, [], crash_at=None)
    from dataclasses import replace
    services = replace(services,
                       dispatch=lambda *_args: (_uncertain(plan.tasks[0].task_id, request),),
                       recover=lambda current, reports: production_module._recover_one_round(
                           runtime, current, reports, conflicted=False))
    result = CoordinatedWorkflow().invoke(request, services)
    assert result.terminal_mode is TerminalMode.UNKNOWN and result.final_action is Action.NO_TRADE
    checkpoints = observer.checkpoints()
    assert [item.node for item in checkpoints] == [CoreNodeName.PLAN, CoreNodeName.DISPATCH, CoreNodeName.RECOVER]
    assert [item.plan_revision for item in checkpoints] == [0, 0, 1]
    HarnessKernel._validate_checkpoint_sequence(checkpoints, type("P", (), {"revision": 0})())


def test_planner_context_carries_the_snapshot_anchor_so_atr_applies():
    services = _coordinator_services(market_mark=100.0)
    services._market_atr_pct = 2.0
    anchor = services._market_anchor()
    assert anchor is not None
    technical = {"current_price": 100.0, "long_setup": {"viable": True, "entry_price": 103.0, "stop_price": 100.0}}
    planner = {"action": "long", "entry_price": 103.0, "stop_price": 100.0}
    # Without the anchor the planner band falls back to 1.5% (no ATR in specialist JSON).
    assert unsupported_numbers(planner, evidence_number_pool([json.dumps(technical)]), check_levels=True)
    assert unsupported_numbers(planner, evidence_number_pool([json.dumps(technical), anchor]),
                               check_levels=True) == []
