"""AGT-03 end to end: the backend container resumes an interrupted production run.

The container builds the durable graph checkpointer from
``WORKFLOW_GRAPH_CHECKPOINT_PATH`` and wires ``resume_observed_workflow`` into
the Harness application, which hands the Harness's durable checkpoints to
``ProductionWorkflowApplication.execute_workflow``. The production run seeds
its observation collector with them and the graph continues after the last
completed node: the run resumes (and can succeed) instead of degrading. Graph
state that does not line up with the durable checkpoints ends safe-unknown.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import market_agent.workflow_execution_backend as backend_module
import market_agent.workflow_production_application as production_module
from market_agent.backend.container import BackendContainer
from market_agent.backend.settings import BackendSettings
from market_agent.workflow_contracts import Action, TerminalMode
from market_agent.workflow_graph import CoordinatedWorkflow
from market_agent.workflow_graph_checkpoint import SqliteGraphCheckpointer
from market_agent.workflow_harness_contracts import RunState
from market_agent.workflow_production_application import ProductionDependencies, ProductionWorkflowApplication
from market_agent_test_bundle.tests.test_agt_graph_resume import LEGAL, ProcessCrash, _services
from market_agent_test_bundle.tests.test_workflow_harness import (
    _confidence_material,
    _kernel,
    _pin_signed_harness_receipts,  # noqa: F401 - autouse fixture: receipt signing key
    _request,
)


class _FakeCoordinator:
    decide = staticmethod(lambda *_args: None)
    technical = staticmethod(lambda *_args: None)
    verifier = staticmethod(lambda *_args: None)


def _container(tmp_path, monkeypatch, calls, crash):
    graph_path = tmp_path / "graph.sqlite3"
    monkeypatch.setenv("WORKFLOW_GRAPH_CHECKPOINT_PATH", str(graph_path))
    monkeypatch.delenv("WORKFLOW_GRAPH_CHECKPOINT_BACKEND", raising=False)
    monkeypatch.setattr(production_module, "AgentCoordinatorServices", lambda **_kwargs: _FakeCoordinator())
    monkeypatch.setattr(production_module, "_lookup_historical_answer", lambda **_kwargs: None)
    monkeypatch.setattr(production_module, "_retrieve_core_memory", lambda **_kwargs: None)
    captured: dict[str, object] = {}

    def from_backend(cls, **kwargs):
        captured.update(kwargs)
        checkpointer = kwargs["graph_checkpointer"]

        class ScriptedGraph:
            """The real checkpointed graph over scripted specialists.

            It keeps the production observer (seeded with the durable
            checkpoints) and the container's checkpointer.
            """

            def invoke(self, request, services, *, started_at=None):
                scripted = _services(request, services.execution_observer, calls, crash_at=crash["at"])
                return CoordinatedWorkflow(checkpointer=checkpointer).invoke(request, scripted,
                                                                             started_at=started_at)

            def saved_started_at(self, request):
                # Review M6: a resume is anchored on the stored admission time.
                return CoordinatedWorkflow(checkpointer=checkpointer).saved_started_at(request)

            def discard_saved_state(self, request):
                CoordinatedWorkflow(checkpointer=checkpointer).discard_saved_state(request)

        dependencies = ProductionDependencies(
            settings=BackendSettings(environment="test"),
            driver_factory=lambda _tenant, _observer: object(),
            audit_writer=SimpleNamespace(healthy=True),
            memory_repository=None, embedding_client=None,
            completion_hook=lambda *_args: None,
            prompt_release_manager=SimpleNamespace(current=lambda: SimpleNamespace(release_digest="a" * 64)),
            workflow_factory=ScriptedGraph,
        )
        return cls(lambda: dependencies)

    monkeypatch.setattr(ProductionWorkflowApplication, "from_backend", classmethod(from_backend))
    material: dict[str, object] = {}

    def gate_factory(plan):
        gate, observation, artifact = _confidence_material(plan)
        material.update(observation=observation, artifact=artifact)
        return gate

    kernel, _, _, _ = _kernel(tmp_path, confidence_gate_factory=gate_factory)
    container = BackendContainer.create(
        BackendSettings(
            environment="test", database_path=tmp_path / "jobs.sqlite3",
            memory_database_path=tmp_path / "memory.sqlite3",
            prompt_registry_path=tmp_path / "prompts.sqlite3",
            audit_database_path=tmp_path / "audit.sqlite3",
            redis_url="", postgres_dsn="",
        ),
        harness_kernel=kernel,
        # Like the host factory, only a playbook result gets completion evidence.
        harness_completion_candidate_factory=lambda _request, result, _view: {
            "confidence_observation": material["observation"],
            "confidence_artifact": material["artifact"],
        } if result.terminal_mode is TerminalMode.PLAYBOOK else {},
    )
    return container, kernel, captured, graph_path


def test_container_resumes_an_interrupted_production_run_instead_of_degrading(tmp_path, monkeypatch):
    calls: list[str] = []
    crash = {"at": "decide"}
    container, kernel, captured, graph_path = _container(tmp_path, monkeypatch, calls, crash)
    try:
        checkpointer = captured["graph_checkpointer"]
        assert isinstance(checkpointer, SqliteGraphCheckpointer)
        assert container.graph_checkpointer is checkpointer
        assert graph_path.exists()
        assert container.harness_application._resume_observed_workflow is not None
        request = _request()

        with pytest.raises(ProcessCrash):
            container.harness_application.execute(request)
        durable = kernel.checkpoint_history(request.workflow_id)
        assert tuple(item.node for item in durable) == LEGAL[:3]

        crash["at"] = None
        execution = container.harness_application.execute(request)

        assert execution.workflow_error is None
        assert execution.view.run_state is RunState.SUCCEEDED
        assert execution.workflow_result is not None
        assert execution.workflow_result.terminal_mode is TerminalMode.PLAYBOOK
        assert calls == ["plan", "dispatch", "decide", "decide"]  # completed nodes were not re-run
        assert tuple(item.node for item in execution.checkpoints) == LEGAL
        assert execution.checkpoints[:3] == durable
        receipt = kernel.terminal_receipt(execution.handle.run_id)
        assert backend_module.verify_committed_transition_receipt(receipt)
        # A completed run leaves no graph state behind.
        assert checkpointer.get_tuple({"configurable": {"thread_id": request.workflow_id}}) is None
    finally:
        container.shutdown()


def test_container_resume_with_mismatched_graph_state_ends_safe_unknown(tmp_path, monkeypatch):
    calls: list[str] = []
    crash = {"at": "decide"}
    container, kernel, captured, _graph_path = _container(tmp_path, monkeypatch, calls, crash)
    try:
        request = _request()
        with pytest.raises(ProcessCrash):
            container.harness_application.execute(request)
        assert len(kernel.checkpoint_history(request.workflow_id)) == 3
        # The saved graph state is lost (or belongs elsewhere): the durable
        # Harness checkpoints no longer line up with any graph state.
        captured["graph_checkpointer"].delete_thread(request.workflow_id)

        crash["at"] = None
        execution = container.harness_application.execute(request)

        assert execution.view.run_state is RunState.DEGRADED
        assert execution.workflow_result is not None
        assert execution.workflow_result.terminal_mode is TerminalMode.UNKNOWN
        assert execution.workflow_result.final_action is Action.NO_TRADE
        assert "no saved graph state" in (execution.workflow_result.uncertainty_reason or "")
        assert calls == ["plan", "dispatch", "decide"]  # nothing ran on the mismatched resume
        assert tuple(item.node for item in kernel.checkpoint_history(request.workflow_id)) == LEGAL[:3]
    finally:
        container.shutdown()
