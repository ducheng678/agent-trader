"""Executor factories for ``evaluation_cli run --execution-mode executed``.

``production_executor``
    The production composition (``_production_dependencies``: the model
    client of ``WORKFLOW_LLM_PROVIDER`` (OpenAI, or Claude with
    ``anthropic``), retry, circuit breaker, fallback, the deployed prompt
    registry) with a response tap around the model client. It needs the
    provider's credentials (``OPENAI_API_KEY`` or ``ANTHROPIC_API_KEY``) and a
    host-supplied code revision in
    ``MARKET_AGENT_EVAL_CODE_REVISION`` (the host attestation bound into
    the report). Audit goes to a temporary store and no accepted result is
    committed to memory.

``scripted_executor``
    The same governed workflow (coordinator, specialists, reflection, risk
    gate, assembly, audit, checkpoints) with
    :class:`~market_agent.evaluation.scripted_provider.ScriptedModelProvider`
    in place of the model client. Deterministic and offline; reports from it
    are never release eligible.

Both factories wrap their model client in the same
:class:`~market_agent.workflow_eval_v2_faults.FaultScriptClient`, so the
resilience suite's provider fault scripts are applied per model call; data
faults are applied by the request builder. ``rag-memory`` cases retrieve from
the suite corpus loaded into a temporary governed memory store
(:mod:`market_agent.workflow_eval_v2_memory`). Each run's audit event types are
read back from the composition's audit store, which is how attack outcomes
such as cache writes are observed.

A factory is called with one optional ``options`` mapping:
``scripts`` (paths of ``scripted-responses-v1`` files), ``default_policy``
(``"abstain"`` or ``"error"``), ``code_revision`` and ``rag_corpus`` (a
``corpus.jsonl``; default ``evals/datasets/rag-memory-v2/corpus.jsonl``).

``production_live_executor`` / ``scripted_live_executor``
    The live single-prompt engine (``DiscretionaryLLMEngine``) on the
    ``decision-e2e`` and ``event-relevance`` cases
    (:mod:`market_agent.evaluation.live_harness`), with the deployed OpenAI
    client or the scripted live client. Reports bind the live bundle digest;
    only :data:`LIVE_PRODUCTION_FACTORY` can satisfy the live prompt gate
    (:func:`market_agent.evaluation.gates.live_report_refusals`).

The report records the factory's import path (not anything the factory
sets); only :data:`PRODUCTION_FACTORY` can produce a release-eligible report.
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
from market_agent.workflow_eval_v2_faults import FaultScriptClient, FaultScriptRegistry
from market_agent.workflow_eval_v2_memory import DEFAULT_CORPUS, GovernedMemoryCorpus


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CODE_REVISION_ENV = "MARKET_AGENT_EVAL_CODE_REVISION"
PRODUCTION_FACTORY = "market_agent.evaluation.factories:production_executor"
SCRIPTED_FACTORY = "market_agent.evaluation.factories:scripted_executor"
LIVE_PRODUCTION_FACTORY = "market_agent.evaluation.factories:production_live_executor"
LIVE_SCRIPTED_FACTORY = "market_agent.evaluation.factories:scripted_live_executor"


def executor_kind_for_factory(reference: str | None) -> str:
    """Executor kind derived from the factory import path the runner loaded."""

    if reference in (PRODUCTION_FACTORY, LIVE_PRODUCTION_FACTORY):
        return "production"
    if reference in (SCRIPTED_FACTORY, LIVE_SCRIPTED_FACTORY):
        return "scripted"
    return "test"


def audit_reader(store: Any) -> Callable[[str], tuple[str, ...]]:
    """Read one trace's audit event types from an ``AuditStore``."""

    def read(trace_id: str) -> tuple[str, ...]:
        types: list[str] = []
        cursor = None
        for _page in range(100):
            page = store.list(trace_id=trace_id, page_size=100, cursor=cursor)
            types.extend(str(getattr(event.event_type, "value", event.event_type)) for event in page)
            cursor = page.next_cursor
            if not cursor:
                break
        return tuple(types)

    return read


def _memory_corpus(options: Mapping[str, Any] | None) -> GovernedMemoryCorpus | None:
    path = Path(_option(options, "rag_corpus", "") or DEFAULT_CORPUS)
    return GovernedMemoryCorpus(path) if path.is_file() else None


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


# Specialists that run in parallel in the dispatch phase.
_PARALLEL_SPECIALIST_NODES = frozenset({"event_filter", "fundamental", "market_context", "technical"})


def _fault_target(book: ScriptBook, case_id: str) -> str | None:
    """The output schema a case's provider faults are pinned to (``None``: no scripted specialist)."""
    from market_agent.evaluation.scripted_provider import NODE_BY_SCHEMA

    scripted = set(book.cases.get(case_id, {})) | set(book.defaults)
    candidates = sorted(schema for schema, node in NODE_BY_SCHEMA.items()
                        if node in _PARALLEL_SPECIALIST_NODES and node in scripted)
    return candidates[0] if candidates else None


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
    faults = FaultScriptRegistry()
    tap = ResponseTap(FaultScriptClient(provider, faults))
    workdir = Path(tempfile.mkdtemp(prefix="eval-scripted-"))
    settings = BackendSettings(
        environment="test",
        prompt_registry_path=workdir / "prompt_releases.sqlite3",
        audit_database_path=workdir / "audit.sqlite3",
    )
    prompt_manager = default_prompt_manager(registry_path=settings.prompt_registry_path, git_root=REPOSITORY_ROOT)
    audit_store = AuditStore(settings.audit_database_path)
    audit_writer = AuditWriter(audit_store)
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

        def execute_workflow(self, request: Any, *, market_clock: Any) -> Any:
            return application.execute_workflow(request, market_clock=market_clock)

    def before_run(case: EvaluationCaseV2, trace_id: str, built: BuiltRequest) -> None:
        # Provider faults are applied by the FaultScriptClient, never twice.
        provider.register(trace_id, ScriptContext(case_id=case.case_id, source_map=built.evidence_to_source))
        if built.provider_faults:
            # Reproducible runs: the parallel specialists would otherwise race
            # for the fault script, so pin it to the case's first scripted
            # specialist (by schema id) and fail that node's first attempts.
            target = _fault_target(book, case.case_id)
            if target is not None:
                faults.pin(trace_id, (target,))

    # No cache, memory writer or tool dispatcher is wired here, so no
    # audit-backed attack outcome is observable in this composition.
    return WorkflowCaseExecutor(
        _ScriptedApplication(), executor_kind="scripted", tap=tap, before_run=before_run,
        after_run=provider.release, close=lambda: shutil.rmtree(workdir, ignore_errors=True),
        fault_registry=faults, memory_corpus=_memory_corpus(options), audit_reader=audit_reader(audit_store),
    )


def production_executor(options: Mapping[str, Any] | None = None) -> WorkflowCaseExecutor:
    """Production workflow with the real model provider (needs credentials)."""

    from market_agent.backend.settings import BackendSettings
    from market_agent.workflow_audit import AuditStore, AuditWriter
    from market_agent.workflow_production_application import (
        ProductionWorkflowApplication,
        _production_dependencies,
    )

    from market_agent.llm_provider import ANTHROPIC, provider_credentials_present, provider_for

    provider = provider_for("workflow")
    key_name = "ANTHROPIC_API_KEY" if provider == ANTHROPIC else "OPENAI_API_KEY"
    missing = [] if provider_credentials_present(provider) else [key_name]
    revision = str(_option(options, "code_revision", "") or os.getenv("MARKET_AGENT_EVAL_CODE_REVISION", "")).strip()
    if not revision:
        missing.append(CODE_REVISION_ENV)
    if missing:
        raise ExecutorConfigurationError(
            "production_executor needs model credentials and a host attestation; missing: "
            + ", ".join(missing)
            + f". Set {key_name} and MARKET_AGENT_EVAL_CODE_REVISION (the deployed commit) on the "
            "evaluation host, or use market_agent.evaluation.factories:scripted_executor offline."
        )
    settings = BackendSettings().validate()
    workdir = Path(tempfile.mkdtemp(prefix="eval-production-"))
    tap_holder: dict[str, Any] = {}
    faults = FaultScriptRegistry()
    audit_store = AuditStore(workdir / "audit.sqlite3")

    def dependency_factory() -> Any:
        dependencies = _production_dependencies(
            settings=settings, memory_repository=None, semantic_cache=None, historical_answer_cache=None,
            prompt_release_manager=None, completion_hook=lambda *_args: None,
            audit_writer=AuditWriter(audit_store),
        )
        original = dependencies.driver_factory

        def tapped_driver_factory(*args: Any, **kwargs: Any) -> Any:
            driver = original(*args, **kwargs)
            raw = driver._client
            tap = tap_holder.get("tap")
            if tap is None or tap_holder.get("raw") is not raw:
                # driver -> response tap -> provider fault script -> model client
                tap = ResponseTap(FaultScriptClient(raw, faults))
                tap_holder.update(tap=tap, raw=raw)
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

    # The production composition wires the exact response cache with audit,
    # so cache writes are observable; it has no memory writer (completion hook
    # is a no-op here) and no tool dispatcher, so those outcomes are not.
    executor = WorkflowCaseExecutor(application, executor_kind="production", tap=_LazyTap(),
                                    close=lambda: shutil.rmtree(workdir, ignore_errors=True),
                                    fault_registry=faults, memory_corpus=_memory_corpus(options),
                                    audit_reader=audit_reader(audit_store), observable_outcomes=("cache_written",))
    # AGT-10: the models that served this run, recorded in the signed report
    # so the fallback gate can require (prompt digest, model ID) coverage. To
    # evaluate a fallback model, point the tier it replaces at it for the run.
    # With WORKFLOW_LLM_PROVIDER=anthropic these are the Claude tier models.
    from market_agent.workflow_production_application import workflow_tier_model_ids

    executor.evaluated_model_ids = tuple(sorted(set(workflow_tier_model_ids(settings, provider).values())))
    return executor


def production_live_executor(options: Mapping[str, Any] | None = None) -> Any:
    """Live engine with the deployed runtime of the live provider (EVAL-08 live track; needs credentials)."""

    from market_agent.evaluation.live_harness import production_live_executor as build

    return build(options)


def scripted_live_executor(options: Mapping[str, Any] | None = None) -> Any:
    """Live engine with the scripted live client (offline; never satisfies the live gate)."""

    from market_agent.evaluation.live_harness import scripted_live_executor as build

    return build(options)
