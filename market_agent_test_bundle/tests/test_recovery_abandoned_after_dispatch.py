"""Recovery that dispatched work and then gives up ends safely (no crash).

Before the fix, a coordinator recovery that rescheduled a failed specialist,
dispatched the recovery task (a provider attempt owned by ``recover``) and then
returned ``None`` left that attempt unattributed: the recover node could not
checkpoint it, so the run crashed with "terminal checkpoint does not bind
aggregate usage" instead of ending safe-unknown.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from market_agent.backend.settings import BackendSettings
from market_agent.workflow_audit import AuditStore, AuditWriter
from market_agent.workflow_contracts import (
    Action,
    AgentReport,
    KnowledgeStatus,
    ReportStatus,
    TerminalMode,
    WorkflowRequest,
)
from market_agent.workflow_harness import HarnessKernel
from market_agent.workflow_observation import AttemptUsage, CoreNodeName, TokenUsage, WorkflowExecution
from market_agent.workflow_production_application import ProductionDependencies, ProductionWorkflowApplication
import market_agent.workflow_production_application as production_module
from market_agent_test_bundle.tests.test_workflow_harness import (  # noqa: F401 - fixture
    _pin_signed_harness_receipts,
)


class _FakeCoordinator:
    decide = staticmethod(lambda *_args: None)
    technical = staticmethod(lambda *_args: None)
    verifier = staticmethod(lambda *_args: None)


def _failing_driver(calls: list[tuple[str, str]], recovery_retryable: bool):
    def factory(_tenant, observer):
        def run(spec):
            task = spec.task
            node = CoreNodeName.RECOVER if task.parent_task_id is not None else CoreNodeName.DISPATCH
            calls.append((task.task_id, node.value))
            observer(AttemptUsage(
                workflow_id=task.workflow_id, trace_id=task.trace_id, task_id=task.task_id, attempt=0,
                node=node, provider="openai", provider_request_id=f"response-{len(calls)}",
                model_id="gpt-5.6-terra", model_tier="terra", pricing_version="openai-standard-2026-08-01",
                pricing_model_id="gpt-5.6-terra", pricing_band="short",
                tokens=TokenUsage(input_tokens=9, output_tokens=4), estimated_cost_usd=0.000066,
                latency_ms=5, source="provider_response",
            ))
            if node is CoreNodeName.DISPATCH and len(calls) > 1:
                return AgentReport(
                    task_id=task.task_id, workflow_id=task.workflow_id, trace_id=task.trace_id,
                    status=ReportStatus.COMPLETED, knowledge_status=KnowledgeStatus.KNOWN,
                    uncertainty_reason=None, summary='{"action": "no_trade"}',
                )
            # The first specialist fails transiently; its recovery fails for good.
            return AgentReport(
                task_id=task.task_id, workflow_id=task.workflow_id, trace_id=task.trace_id,
                status=ReportStatus.FAILED, knowledge_status=KnowledgeStatus.INSUFFICIENT,
                uncertainty_reason="market data tool failed", summary="不知道",
                error_category="tool_failure", retryable=node is CoreNodeName.DISPATCH or recovery_retryable,
                safe_fallback=Action.NO_TRADE,
            )
        return run
    return factory


def _application(tmp_path, monkeypatch, calls, recovery_retryable=False):
    monkeypatch.setattr(production_module, "AgentCoordinatorServices", lambda **_kwargs: _FakeCoordinator())
    monkeypatch.setattr(production_module, "_lookup_historical_answer", lambda **_kwargs: None)
    monkeypatch.setattr(production_module, "_retrieve_core_memory", lambda **_kwargs: None)
    dependencies = ProductionDependencies(
        settings=BackendSettings(environment="test"),
        driver_factory=_failing_driver(calls, recovery_retryable),
        audit_writer=AuditWriter(AuditStore(tmp_path / "audit.sqlite3")),
        memory_repository=None,
        embedding_client=None,
        completion_hook=lambda *_args: None,
        prompt_release_manager=SimpleNamespace(current=lambda: SimpleNamespace(release_digest="a" * 64)),
    )
    return ProductionWorkflowApplication(lambda: dependencies)


def _active_request() -> WorkflowRequest:
    return WorkflowRequest(
        workflow_id="active-tool-failure", trace_id="2" * 32,
        user_query="Refresh the BTC playbook.", trigger_reason="active_refresh",
        active_symbol="BTC",
        trade_symbol_context={"symbol": "BTC", "error": "market_snapshot_tool_failed"},
    )


@pytest.mark.parametrize("recovery_retryable", [False, True])
def test_active_tool_failure_with_abandoned_recovery_ends_safe_unknown(tmp_path, monkeypatch, recovery_retryable):
    calls: list[tuple[str, str]] = []
    application = _application(tmp_path, monkeypatch, calls, recovery_retryable)

    execution = application.execute_workflow(_active_request())

    assert isinstance(execution, WorkflowExecution)
    assert any(node == "recover" for _task, node in calls), "recovery must have dispatched work"
    assert execution.result.terminal_mode in {TerminalMode.UNKNOWN, TerminalMode.NO_TRADE}
    assert execution.result.final_action is Action.NO_TRADE
    checkpoints = execution.checkpoints
    assert [item.node for item in checkpoints] == [CoreNodeName.PLAN, CoreNodeName.DISPATCH, CoreNodeName.RECOVER]
    terminal = checkpoints[-1]
    assert terminal.usage == execution.usage
    # Every recovery attempt is attributed to a durable recovery work item.
    recover_items = [item for item in terminal.work_items if item.owner_node is CoreNodeName.RECOVER]
    assert recover_items and all(item.dependency_ids for item in recover_items)
    assert {item.task_id for item in terminal.work_items} >= {attempt.task_id for attempt in execution.usage.attempts}
    # The checkpoint sequence is one the Harness accepts.
    HarnessKernel._validate_checkpoint_sequence(checkpoints, type("P", (), {"revision": 0})())


def _attempt(request, task_id, node, ordinal):
    return AttemptUsage(
        workflow_id=request.workflow_id, trace_id=request.trace_id, task_id=task_id, attempt=0,
        node=node, provider="openai", provider_request_id=f"graph-response-{ordinal}",
        model_id="gpt-5.6-terra", model_tier="terra", pricing_version="openai-standard-2026-08-01",
        pricing_model_id="gpt-5.6-terra", pricing_band="short",
        tokens=TokenUsage(input_tokens=9, output_tokens=4), estimated_cost_usd=0.000066,
        latency_ms=5, source="provider_response",
    )


def test_abandoned_recovery_degrades_through_the_harness_with_a_verified_receipt(
    tmp_path, _pin_signed_harness_receipts,
):
    from market_agent.workflow_contracts import CoordinatorPlan
    from market_agent.workflow_graph import CoordinatedWorkflow, RecoveryAbandoned, WorkflowServices
    from market_agent.workflow_graph_checkpoint import memory_checkpointer
    from market_agent.workflow_harness_application import HarnessWorkflowApplication
    from market_agent.workflow_harness_contracts import RunState
    from market_agent.workflow_observation import ExecutionObservationCollector
    from market_agent.workflow_risk_gate import RiskPolicy
    from market_agent_test_bundle.tests.test_agt_graph_resume import _fixture
    from market_agent_test_bundle.tests.test_workflow_harness import _kernel, _request

    kernel, _, _, _ = _kernel(tmp_path)
    request = _request()
    plan, report, decision = _fixture(request)
    failed = report.model_copy(update={
        "status": ReportStatus.FAILED, "knowledge_status": KnowledgeStatus.INSUFFICIENT,
        "uncertainty_reason": "market data tool failed", "summary": "不知道", "evidence_refs": (),
        "error_category": "tool_failure", "retryable": True, "safe_fallback": Action.NO_TRADE,
    })
    original = plan.tasks[0]
    retry = original.model_copy(update={"task_id": "technical-2", "parent_task_id": original.task_id})
    recovery_plan = CoordinatorPlan(workflow_id=request.workflow_id, trace_id=request.trace_id, revision=1,
                                    mode=plan.mode, tasks=(retry,))
    recovery_report = failed.model_copy(update={"task_id": retry.task_id, "retryable": False})

    def observed(req, sink):
        observer = ExecutionObservationCollector(req.workflow_id, req.trace_id, checkpoint_sink=sink)

        def dispatch(_plan):
            observer.record_attempt(_attempt(req, original.task_id, CoreNodeName.DISPATCH, 1))
            return (failed,)

        def recover(_plan, _reports):
            # Recovery dispatches the retry, which fails for good, then gives up.
            observer.record_attempt(_attempt(req, retry.task_id, CoreNodeName.RECOVER, 2))
            raise RecoveryAbandoned(recovery_plan, (recovery_report,), "safe_unknown")

        services = WorkflowServices(
            plan=lambda _request: plan, dispatch=dispatch, recover=recover,
            decide=lambda *_args: pytest.fail("decision after abandoned recovery"),
            technical=lambda _reports: None, verify=lambda *_args: decision,
            risk_policy=RiskPolicy(require_technical_confirmation=False),
            execution_observer=observer, guardian=None, approvals=None, degradation=None,
        )
        result = CoordinatedWorkflow(checkpointer=memory_checkpointer()).invoke(req, services)
        return WorkflowExecution(result=result, usage=observer.usage(), checkpoints=observer.checkpoints(),
                                 prompt_release_digest="e" * 64)

    application = HarnessWorkflowApplication(
        kernel=kernel, run_workflow=lambda _request: pytest.fail("legacy runner"),
        run_observed_workflow=observed,
    )
    execution = application.execute(request)

    assert execution.workflow_error is None
    assert execution.view.run_state is RunState.DEGRADED
    assert execution.workflow_result is not None
    assert execution.workflow_result.terminal_mode is TerminalMode.UNKNOWN
    assert execution.workflow_result.final_action is Action.NO_TRADE
    terminal = execution.checkpoints[-1]
    assert terminal.node is CoreNodeName.RECOVER and terminal.plan_revision == 1
    assert terminal.task_ids == (original.task_id, retry.task_id)
    # The Harness accepted every checkpoint (it validates each on record) and
    # committed the degraded terminal transition on its hash-chained log; a
    # success receipt is not issued for a degraded run.
    assert kernel.checkpoint_history(execution.handle.run_id) == execution.checkpoints
    assert execution.view.last_event_hash is not None
    with pytest.raises(Exception, match="terminal success receipt is unavailable"):
        kernel.terminal_receipt(execution.handle.run_id)

