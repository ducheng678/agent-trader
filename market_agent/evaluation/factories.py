"""Executor factories for ``evaluation_cli run --execution-mode executed``.

``production_executor``
    The production composition (``_production_dependencies``: OpenAI model
    client, retry, circuit breaker, fallback, the deployed prompt registry)
    with a response tap around the model client. It needs
    ``OPENAI_API_KEY`` and a host-supplied code revision in
    ``MARKET_AGENT_EVAL_CODE_REVISION`` (the host attestation bound into
    the report). Audit goes to a temporary store and no accepted result is
    committed to memory.

``scripted_executor``
    The same governed workflow (coordinator, specialists, reflection, risk
    gate, assembly, audit, checkpoints) with
    :class:`~market_agent.evaluation.scripted_provider.ScriptedModelProvider`
    in place of the model client. Deterministic and offline; reports from it
    are never release eligible.

A factory is called with one optional ``options`` mapping:
``scripts`` (paths of ``scripted-responses-v1`` files), ``default_policy``
(``"abstain"`` or ``"error"``) and ``code_revision``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Any

from market_agent.evaluation.scripted_provider import ScriptBook, ScriptContext, ScriptedModelProvider
from market_agent.workflow_eval_v2_executor import BuiltRequest, ResponseTap, WorkflowCaseExecutor
from market_agent.workflow_eval_v2_dataset import EvaluationCaseV2


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CODE_REVISION_ENV = "MARKET_AGENT_EVAL_CODE_REVISION"


class ExecutorConfigurationError(RuntimeError):
    """The executor cannot be built in this environment."""


class _Clock:
    @staticmethod
    def now() -> float:
        return time.time()

    @staticmethod
    def sleep(_seconds: float) -> None:
        # Scripted runs never wait for backoff.
        return None


def _option(options: Mapping[str, Any] | None, name: str, default: Any = None) -> Any:
    return default if options is None else options.get(name, default)


def scripted_executor(options: Mapping[str, Any] | None = None) -> WorkflowCaseExecutor:
    """Governed workflow + deterministic scripted model provider (offline)."""

    from market_agent.backend.settings import BackendSettings
    from market_agent.local_knowledge_base import LocalKnowledgeBase
    from market_agent.workflow_agent_contracts import ModelTier
    from market_agent.workflow_agent_driver import AgentDriver
    from market_agent.workflow_agents.common import output_schemas
    from market_agent.workflow_audit import AuditStore, AuditWriter
    from market_agent.workflow_circuit_breaker import CircuitBreaker
    from market_agent.workflow_fallback import FallbackPolicy
    from market_agent.workflow_informational_agent import informational_output_schema
    from market_agent.workflow_production_application import ProductionDependencies, ProductionWorkflowApplication
    from market_agent.workflow_prompt_config import default_prompt_manager
    from market_agent.workflow_reflection_agent import reflection_output_schema
    from market_agent.workflow_retry_policy import RetryPolicy

    scripts: Sequence[str | Path] = _option(options, "scripts", ()) or ()
    book = ScriptBook.merge([ScriptBook.from_file(path) for path in scripts]) if scripts else ScriptBook()
    provider = ScriptedModelProvider(book, default_policy=_option(options, "default_policy", "abstain"))
    tap = ResponseTap(provider)
    workdir = Path(tempfile.mkdtemp(prefix="eval-scripted-"))
    settings = BackendSettings(
        environment="test",
        prompt_registry_path=workdir / "prompt_releases.sqlite3",
        audit_database_path=workdir / "audit.sqlite3",
    )
    prompt_manager = default_prompt_manager(registry_path=settings.prompt_registry_path, git_root=REPOSITORY_ROOT)
    audit_writer = AuditWriter(AuditStore(settings.audit_database_path))
    schemas = (*output_schemas(), reflection_output_schema(), informational_output_schema())
    knowledge_base = LocalKnowledgeBase()
    breaker_by_tenant: dict[str, CircuitBreaker] = {}

    def driver_factory(tenant_id: str, observer: Callable[..., object], *,
                       cancellation_check: Callable[[], bool] = lambda: False) -> AgentDriver:
        del cancellation_check
        # A fresh breaker per run keeps cases independent of each other.
        breaker_by_tenant[tenant_id] = CircuitBreaker(failure_threshold=3, cooldown=30.0)
        return AgentDriver(
            model_client=tap, audit_observer=audit_writer, clock=_Clock(), random=random.Random(0),  # noqa: S311 - jitter only
            prompt_releases=prompt_manager, output_schemas=schemas,
            retry_policy=RetryPolicy(base_delay=0.0, max_delay=0.0, max_attempts=3),
            circuit_breaker=breaker_by_tenant[tenant_id],
            fallback_policy=FallbackPolicy((ModelTier.SOL, ModelTier.TERRA, ModelTier.LUNA),
                                           knowledge_base=knowledge_base),
            model_costs={ModelTier.SOL: 0.10, ModelTier.TERRA: 0.05, ModelTier.LUNA: 0.01},
            attempt_observer=observer,
        )

    dependencies = ProductionDependencies(
        settings=settings, driver_factory=driver_factory, audit_writer=audit_writer,
        memory_repository=None, embedding_client=None, completion_hook=lambda *_args: None,
        prompt_release_manager=prompt_manager, local_knowledge_base=knowledge_base,
    )
    revision = str(_option(options, "code_revision", "") or os.getenv("MARKET_AGENT_EVAL_CODE_REVISION", "") or "scripted-local")
    application = ProductionWorkflowApplication(lambda: dependencies, evaluation_code_revision=revision)
    base_binding = application.evaluation_binding

    class _ScriptedApplication:
        """Binds the scripted provider's identity into the model policy hash."""

        @property
        def evaluation_binding(self) -> Any:
            from hashlib import sha256

            return base_binding.model_copy(update={"model_policy_hash": sha256(
                f"scripted-model-policy-v1:{provider.digest}".encode("utf-8")).hexdigest()})

        def execute_workflow(self, request: Any) -> Any:
            return application.execute_workflow(request)

    def before_run(case: EvaluationCaseV2, trace_id: str, built: BuiltRequest) -> None:
        provider.register(trace_id, ScriptContext(case_id=case.case_id, source_map=built.evidence_to_source,
                                                  faults=tuple(case.task_input.faults)))

    return WorkflowCaseExecutor(
        _ScriptedApplication(), executor_kind="scripted", tap=tap, before_run=before_run,
        after_run=provider.release, close=lambda: shutil.rmtree(workdir, ignore_errors=True),
    )


def production_executor(options: Mapping[str, Any] | None = None) -> WorkflowCaseExecutor:
    """Production workflow with the real model provider (needs credentials)."""

    from market_agent.backend.settings import BackendSettings
    from market_agent.workflow_audit import AuditStore, AuditWriter
    from market_agent.workflow_production_application import (
        ProductionWorkflowApplication,
        _production_dependencies,
    )

    missing = [] if os.getenv("OPENAI_API_KEY", "").strip() else ["OPENAI_API_KEY"]
    revision = str(_option(options, "code_revision", "") or os.getenv("MARKET_AGENT_EVAL_CODE_REVISION", "")).strip()
    if not revision:
        missing.append(CODE_REVISION_ENV)
    if missing:
        raise ExecutorConfigurationError(
            "production_executor needs model credentials and a host attestation; missing: "
            + ", ".join(missing)
            + ". Set OPENAI_API_KEY and MARKET_AGENT_EVAL_CODE_REVISION (the deployed commit) on the "
            "evaluation host, or use market_agent.evaluation.factories:scripted_executor offline."
        )
    settings = BackendSettings().validate()
    workdir = Path(tempfile.mkdtemp(prefix="eval-production-"))
    tap_holder: dict[str, ResponseTap] = {}

    def dependency_factory() -> Any:
        dependencies = _production_dependencies(
            settings=settings, memory_repository=None, semantic_cache=None, historical_answer_cache=None,
            prompt_release_manager=None, completion_hook=lambda *_args: None,
            audit_writer=AuditWriter(AuditStore(workdir / "audit.sqlite3")),
        )
        original = dependencies.driver_factory

        def tapped_driver_factory(*args: Any, **kwargs: Any) -> Any:
            driver = original(*args, **kwargs)
            tap = tap_holder.get("tap")
            if tap is None or tap.client is not driver._client:
                tap = ResponseTap(driver._client)
                tap_holder["tap"] = tap
            driver._client = tap
            return driver

        return replace(dependencies, driver_factory=tapped_driver_factory)

    application = ProductionWorkflowApplication(dependency_factory, evaluation_code_revision=revision)

    class _LazyTap(ResponseTap):
        def __init__(self) -> None:  # noqa: D401 - delegate to the tap the driver created
            pass

        def take(self, trace_id: str) -> Any:
            tap = tap_holder.get("tap")
            return tap.take(trace_id) if tap is not None else ()

    return WorkflowCaseExecutor(application, executor_kind="production", tap=_LazyTap(),
                                close=lambda: shutil.rmtree(workdir, ignore_errors=True))
