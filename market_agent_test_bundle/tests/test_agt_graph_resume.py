"""AGT-03: the governed graph is checkpointed by workflow_id and resumes mid-graph.

A crash after some nodes completed resumes from the next node (completed
nodes are not re-run, no provider call is replayed), the Harness checkpoint
sequence stays a legal prefix, and the run can still reach SUCCEEDED with a
receipt that verifies.
"""

from __future__ import annotations

import pytest

from market_agent.workflow_contracts import (
    Action,
    AgentReport,
    AgentTask,
    CoordinatorPlan,
    DecisionDraft,
    KnowledgeStatus,
    ModelTier,
    ReportStatus,
    TaskDifficulty,
    TaskType,
    TerminalMode,
    WorkflowMode,
    WorkflowRequest,
)
from market_agent.workflow_graph import CoordinatedWorkflow, WorkflowServices
from market_agent.workflow_graph_checkpoint import GraphStateSerializer, SqliteGraphCheckpointer
from market_agent.workflow_harness import HarnessKernel
from market_agent.workflow_harness_application import HarnessWorkflowApplication
from market_agent.workflow_harness_contracts import RunState
from market_agent.workflow_observation import CoreNodeName, ExecutionObservationCollector, WorkflowExecution
from market_agent.workflow_risk_gate import RiskPolicy
from market_agent_test_bundle.tests.test_workflow_harness import (
    _advance_to_running,
    _confidence_material,
    _kernel,
    _pin_signed_harness_receipts,  # noqa: F401 - autouse fixture: receipt signing key
    _request,
)

LEGAL = (CoreNodeName.PLAN, CoreNodeName.DISPATCH, CoreNodeName.RECOVER, CoreNodeName.DECIDE,
         CoreNodeName.REFLECT, CoreNodeName.RISK, CoreNodeName.ASSEMBLE)


class ProcessCrash(BaseException):
    """Stands in for the process dying between two graph nodes."""


def _fixture(request: WorkflowRequest):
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
                           mode=WorkflowMode.PASSIVE, tasks=(task,))
    report = AgentReport(task_id=task.task_id, workflow_id=request.workflow_id, trace_id=request.trace_id,
                         status=ReportStatus.COMPLETED, knowledge_status=KnowledgeStatus.KNOWN,
                         uncertainty_reason=None, summary="Supportive setup.", evidence_refs=("e1",))
    decision = DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
                             execute_now=True, entry_price=100.0, stop_price=98.0, decision_confidence=0.9,
                             selected_setup="breakout")
    return plan, report, decision


def _services(request, observer, calls, *, crash_at: str | None):
    plan, report, decision = _fixture(request)

    def step(name, value):
        def run(*_args):
            calls.append(name)
            if crash_at == name:
                raise ProcessCrash()
            return value
        return run

    return WorkflowServices(
        plan=step("plan", plan),
        dispatch=step("dispatch", (report,)),
        recover=lambda current, reports: (current, reports),
        decide=step("decide", decision),
        technical=lambda _reports: None,
        verify=lambda *_args: decision,
        risk_policy=RiskPolicy(require_technical_confirmation=False),
        execution_observer=observer,
        guardian=None,
        approvals=None,
        degradation=None,
    )


def test_crash_mid_graph_resumes_from_the_next_node_with_harness_checkpoints(tmp_path):
    kernel, _, _, _ = _kernel(tmp_path)
    request = _request()
    handle = kernel.create(request)
    _advance_to_running(kernel, handle.run_id)

    def sink(checkpoint):
        return kernel.record_checkpoint(handle.run_id, checkpoint)

    calls: list[str] = []
    first = ExecutionObservationCollector(request.workflow_id, request.trace_id, checkpoint_sink=sink)
    with pytest.raises(ProcessCrash):
        CoordinatedWorkflow(checkpointer=SqliteGraphCheckpointer(tmp_path / "graph.sqlite")).invoke(
            request, _services(request, first, calls, crash_at="decide"))
    durable = kernel.checkpoint_history(handle.run_id)
    assert tuple(item.node for item in durable) == LEGAL[:3]

    # A new process: new checkpointer object over the same file, observer
    # seeded with the Harness's durable checkpoints.
    second = ExecutionObservationCollector(request.workflow_id, request.trace_id, checkpoint_sink=sink,
                                           prior_checkpoints=durable)
    result = CoordinatedWorkflow(checkpointer=SqliteGraphCheckpointer(tmp_path / "graph.sqlite")).invoke(
        request, _services(request, second, calls, crash_at=None))

    assert result.terminal_mode is TerminalMode.PLAYBOOK and result.final_action is Action.LONG
    assert calls == ["plan", "dispatch", "decide", "decide"]  # plan and dispatch were not re-run
    history = kernel.checkpoint_history(handle.run_id)
    assert tuple(item.node for item in history) == LEGAL
    assert history[:3] == durable
    HarnessKernel._validate_checkpoint_sequence(history, type("P", (), {"revision": 0})())


def test_saved_state_that_does_not_match_durable_checkpoints_never_resumes(tmp_path):
    request = _request()
    calls: list[str] = []
    saver = SqliteGraphCheckpointer(tmp_path / "graph.sqlite")
    crashed = ExecutionObservationCollector(request.workflow_id, request.trace_id)
    with pytest.raises(ProcessCrash):
        CoordinatedWorkflow(checkpointer=saver).invoke(request, _services(request, crashed, calls,
                                                                          crash_at="decide"))
    assert len(crashed.checkpoints()) == 3
    # The host holds only two durable checkpoints (it lost the third): the
    # graph state is one node ahead and must not be resumed.
    mismatched = ExecutionObservationCollector(request.workflow_id, request.trace_id,
                                               prior_checkpoints=crashed.checkpoints()[:2])
    result = CoordinatedWorkflow(checkpointer=saver).invoke(
        request, _services(request, mismatched, calls, crash_at=None))
    assert result.terminal_mode is TerminalMode.UNKNOWN and result.final_action is Action.NO_TRADE
    assert "does not match" in (result.uncertainty_reason or "")
    assert calls == ["plan", "dispatch", "decide"]  # nothing ran on the mismatched resume
    # And a host with durable checkpoints but no saved graph state cannot resume either.
    orphan = ExecutionObservationCollector(request.workflow_id, request.trace_id,
                                           prior_checkpoints=crashed.checkpoints())
    result = CoordinatedWorkflow(checkpointer=SqliteGraphCheckpointer(tmp_path / "empty.sqlite")).invoke(
        request, _services(request, orphan, calls, crash_at=None))
    assert result.terminal_mode is TerminalMode.UNKNOWN


def test_fresh_start_discards_stale_state_when_host_has_no_checkpoints(tmp_path):
    request = _request()
    saver = SqliteGraphCheckpointer(tmp_path / "graph.sqlite")
    calls: list[str] = []
    with pytest.raises(ProcessCrash):
        CoordinatedWorkflow(checkpointer=saver).invoke(
            request, _services(request, ExecutionObservationCollector(request.workflow_id, request.trace_id),
                               calls, crash_at="decide"))
    observer = ExecutionObservationCollector(request.workflow_id, request.trace_id)
    result = CoordinatedWorkflow(checkpointer=saver).invoke(request, _services(request, observer, calls,
                                                                              crash_at=None))
    assert result.terminal_mode is TerminalMode.PLAYBOOK
    assert calls == ["plan", "dispatch", "decide", "plan", "dispatch", "decide"]
    assert tuple(item.node for item in observer.checkpoints()) == LEGAL
    # Completed runs leave no graph state behind.
    assert saver.get_tuple({"configurable": {"thread_id": request.workflow_id}}) is None


def test_harness_application_resumes_instead_of_degrading_and_receipt_verifies(tmp_path):
    import market_agent.workflow_execution_backend as backend_module

    material: dict[str, object] = {}

    def gate_factory(plan):
        gate, observation, artifact = _confidence_material(plan)
        material.update(observation=observation, artifact=artifact)
        return gate

    kernel, _, _, _ = _kernel(tmp_path, confidence_gate_factory=gate_factory)
    request = _request()
    path = tmp_path / "graph.sqlite"
    calls: list[str] = []
    crash = {"at": "decide"}

    def observed(req, sink, prior=()):
        observer = ExecutionObservationCollector(req.workflow_id, req.trace_id, checkpoint_sink=sink,
                                                 prior_checkpoints=prior)
        result = CoordinatedWorkflow(checkpointer=SqliteGraphCheckpointer(path)).invoke(
            req, _services(req, observer, calls, crash_at=crash["at"]))
        return WorkflowExecution(result=result, usage=observer.usage(), checkpoints=observer.checkpoints(),
                                 prompt_release_digest="e" * 64)

    application = HarnessWorkflowApplication(
        kernel=kernel,
        run_workflow=lambda _request: (_ for _ in ()).throw(AssertionError("legacy runner")),
        run_observed_workflow=observed,
        resume_observed_workflow=observed,
        completion_candidate_factory=lambda *_args: {
            "confidence_observation": material["observation"],
            "confidence_artifact": material["artifact"],
        },
    )
    with pytest.raises(ProcessCrash):
        application.execute(request)
    crash["at"] = None
    execution = application.execute(request)

    assert execution.workflow_error is None
    assert execution.view.run_state is RunState.SUCCEEDED
    assert execution.workflow_result is not None and execution.workflow_result.terminal_mode is TerminalMode.PLAYBOOK
    assert calls == ["plan", "dispatch", "decide", "decide"]
    assert tuple(item.node for item in execution.checkpoints) == LEGAL
    receipt = kernel.terminal_receipt(execution.handle.run_id)
    assert backend_module.verify_committed_transition_receipt(receipt)


def test_without_a_resumable_runner_an_interrupted_run_still_degrades(tmp_path):
    kernel, _, _, _ = _kernel(tmp_path)
    request = _request()
    path = tmp_path / "graph.sqlite"

    def observed(req, sink):
        observer = ExecutionObservationCollector(req.workflow_id, req.trace_id, checkpoint_sink=sink)
        CoordinatedWorkflow(checkpointer=SqliteGraphCheckpointer(path)).invoke(
            req, _services(req, observer, [], crash_at="decide"))

    application = HarnessWorkflowApplication(kernel=kernel, run_workflow=lambda _r: None,
                                             run_observed_workflow=observed)
    with pytest.raises(ProcessCrash):
        application.execute(request)
    execution = application.execute(request)
    assert execution.workflow_error == "ObservedExecutionInterrupted"
    assert execution.view.run_state is RunState.DEGRADED


def test_checkpoint_codec_preserves_types_and_refuses_unknown_classes():
    serde = GraphStateSerializer()
    request = _request()
    plan, report, decision = _fixture(request)
    value = {"request": request, "plan": plan, "reports": (report,), "decision": decision, "n": [1, (2, 3)]}
    assert serde.loads_typed(serde.dumps_typed(value)) == value
    with pytest.raises(TypeError):
        serde.dumps_typed({"services": object()})
    with pytest.raises(ValueError):
        serde.loads_typed(("workflow-json", b'{"__model__": "os:system", "value": "{}"}'))
    with pytest.raises(ValueError):
        serde.loads_typed(("pickle", b""))
