from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import logging
import os
import sys
import weakref
from pathlib import Path
from typing import Any

from market_agent.backend.cache import TTLCache
from market_agent.backend.database import JobRepository, PostgresJobRepository
from market_agent.backend.message_bus import InMemoryMessageBus
from market_agent.backend.observability import MetricsRegistry, configure_structured_logging
from market_agent.backend.settings import BackendSettings
from market_agent.backend.task_queue import BackgroundTaskQueue
from market_agent.backend.trace_observability import BackendObservability, BoundedTraceSink
from market_agent.workflow_cancellation import WorkflowCancellationRegistry

_logger = logging.getLogger(__name__)

# Only these environments may replace a configured-but-unreachable
# PostgreSQL/Redis with the local SQLite / in-memory implementations.  Every
# other value (staging, production, or anything unrecognised) fails startup.
DEPENDENCY_FALLBACK_ENVIRONMENTS = frozenset({"development", "dev", "local", "test"})


def dependency_fallback_allowed(environment: str) -> bool:
    return str(environment or "").strip().lower() in DEPENDENCY_FALLBACK_ENVIRONMENTS


def _dependency_unavailable(dependency: str, fallback: str, environment: str, error: BaseException) -> None:
    if not dependency_fallback_allowed(environment):
        raise RuntimeError(
            f"configured {dependency} backend is unavailable in environment "
            f"{environment!r}; refusing to fall back to {fallback}"
        ) from error
    message = (
        f"configured {dependency} backend is unavailable ({type(error).__name__}: {error}); "
        f"DEVELOPMENT FALLBACK to {fallback} (environment={environment!r}). "
        "This fallback is refused in staging and production."
    )
    _logger.warning(message)
    print(f"[warn] {message}", file=sys.stderr, flush=True)


class _SharedBreakerFactory:
    """Builds Redis-backed breaker stores and reports whether any runs on its fallback.

    Each store keeps its own in-process fallback, so while Redis is down a
    breaker behaves exactly as an unshared one did before REL-05.
    """

    def __init__(self, client: Any, *, prefix: str) -> None:
        self._client = client
        self._prefix = prefix
        self._stores: "weakref.WeakSet[Any]" = weakref.WeakSet()

    def __call__(self) -> Any:
        from market_agent.workflow_circuit_breaker import RedisBreakerStore

        store = RedisBreakerStore(self._client, prefix=self._prefix)
        self._stores.add(store)
        return store

    def probe(self) -> bool:
        """``True`` while any store built here runs on its in-process fallback."""

        return any(store.degraded for store in tuple(self._stores))


@dataclass
class BackendContainer:
    settings: BackendSettings
    repository: JobRepository
    cache: Any
    message_bus: Any
    metrics: MetricsRegistry
    task_queue: BackgroundTaskQueue
    agent_service: Any = None
    observability: BackendObservability | None = None
    memory_repository: Any = None
    memory_maintenance: Any = None
    memory_promotion_scheduler: Any = None
    memory_promotion_cursor_store: Any = None
    governed_memory_repository: Any = None
    semantic_response_cache: Any = None
    historical_answer_cache: Any = None
    memory_authority: object | None = None
    harness_kernel: Any = None
    harness_application: Any = None
    harness_completion_candidate_factory: Any = None
    prompt_release_manager: Any = None
    prompt_release_gate: Any = None
    cancellation_registry: WorkflowCancellationRegistry | None = None
    admin_capability_verifier: Any = None
    local_knowledge_base: Any = None
    audit_writer: Any = None
    workflow_result_store: Any = None
    # AGT-03: the durable LangGraph checkpointer (WORKFLOW_GRAPH_CHECKPOINT_PATH
    # or _BACKEND); ``None`` keeps a per-run in-memory saver, so an
    # interrupted run cannot resume and degrades safely instead.
    graph_checkpointer: Any = None
    prompt_activation_store: Any = None
    prompt_audit_recovery: Any = None
    cancellation_store: Any = None
    trace_store: Any = None
    memory_candidate_pipeline: Any = None
    # AGT-04: the approval gateway (``None``: the configured process default)
    # and the server-side market price its re-check uses. ``create`` wires the
    # Hyperliquid market snapshot; without a price source an approval is
    # refused, never accepted on a price the approver typed.
    approval_gateway: Any = None
    approval_price_source: Any = None
    # REL-05 / ENG-09
    breaker_store_factory: Any = None
    previous_breaker_store_factory: Any = None
    config_version_watcher: Any = None
    drain_report: Any = None

    def __post_init__(self) -> None:
        if self.cancellation_registry is None:
            self.cancellation_registry = WorkflowCancellationRegistry()
        if self.harness_application is not None:
            application_kernel = getattr(self.harness_application, "kernel", None)
            if self.harness_kernel is None or application_kernel is not self.harness_kernel:
                raise ValueError(
                    "Harness application and API kernel must share one host authority"
                )
        if self.observability is None:
            self.observability = BackendObservability.create(
                event_capacity=self.settings.trace_event_capacity,
                maximum_query=self.settings.trace_query_limit,
                maximum_metric_series=self.settings.workflow_metric_series_limit,
            )

    @classmethod
    def create(
        cls,
        settings: BackendSettings | None = None,
        *,
        observability: BackendObservability | None = None,
        harness_kernel: Any = None,
        harness_application: Any = None,
        harness_completion_candidate_factory: Any = None,
        admin_capability_verifier: Any = None,
    ) -> "BackendContainer":
        resolved_settings = (settings or BackendSettings.from_env()).validate()
        configure_structured_logging()
        repository: Any = JobRepository(resolved_settings.database_path)
        if resolved_settings.postgres_dsn:
            try:
                import psycopg
                postgres_repository = PostgresJobRepository(
                    lambda: psycopg.connect(resolved_settings.postgres_dsn)
                )
                postgres_repository.migrate()
                repository = postgres_repository
            except Exception as error:
                _dependency_unavailable("PostgreSQL job", "SQLite", resolved_settings.environment, error)
        cache: Any = TTLCache(resolved_settings.cache_max_entries, resolved_settings.cache_default_ttl_seconds)
        metrics = MetricsRegistry()
        trace_observability = observability or BackendObservability.create(
            event_capacity=resolved_settings.trace_event_capacity,
            maximum_query=resolved_settings.trace_query_limit,
            maximum_metric_series=resolved_settings.workflow_metric_series_limit,
        )
        if observability is None:
            from market_agent.backend.shared_trace_store import (
                PostgresSharedTraceSink, SQLiteSharedTraceSink,
            )
            if isinstance(repository, PostgresJobRepository):
                import psycopg

                trace_store = PostgresSharedTraceSink(
                    lambda: psycopg.connect(resolved_settings.postgres_dsn),
                    namespace=resolved_settings.tenant_id,
                    capacity=resolved_settings.trace_event_capacity,
                    maximum_query=resolved_settings.trace_query_limit,
                )
                trace_store.migrate()
            else:
                job_path = Path(resolved_settings.database_path)
                trace_store = SQLiteSharedTraceSink(
                    job_path.with_name(job_path.stem + ".traces.sqlite3"),
                    namespace=resolved_settings.tenant_id,
                    capacity=resolved_settings.trace_event_capacity,
                    maximum_query=resolved_settings.trace_query_limit,
                )
            trace_observability.sink = trace_store
        else:
            trace_store = trace_observability.sink
        if not isinstance(trace_observability.sink, BoundedTraceSink):
            # REL-05: a shared trace store is written off the request path.
            trace_observability.enable_write_buffer(
                capacity=int(getattr(resolved_settings, "trace_buffer_capacity", 4096)))
        message_bus: Any = InMemoryMessageBus()
        shared_breaker_client: Any = None
        if resolved_settings.redis_url:
            try:
                import redis
                from market_agent.backend.redis_adapters import (
                    RedisMessageBusAdapter,
                    RedisJobCache,
                    RedisAuditWriter,
                    RedisStreamMessageBus,
                    RedisTenantCache,
                )
                redis_client = redis.Redis.from_url(resolved_settings.redis_url)
                # from_url() is lazy: probe now so an unreachable Redis is
                # detected at startup, not on the first request.
                if not redis_client.ping():
                    raise ConnectionError("Redis PING was not acknowledged")
                redis_cache = RedisJobCache(RedisTenantCache(
                    redis_client, tenant_id=resolved_settings.tenant_id,
                    default_ttl_seconds=max(1, int(resolved_settings.cache_default_ttl_seconds))))
                redis_bus = RedisMessageBusAdapter(
                    RedisStreamMessageBus(
                        redis_client, tenant_id=resolved_settings.tenant_id,
                        stream_maxlen=resolved_settings.redis_stream_maxlen,
                        dead_letter_maxlen=resolved_settings.redis_dead_letter_maxlen,
                    ),
                    max_delivery_attempts=resolved_settings.redis_max_delivery_attempts,
                )
                cache, message_bus = redis_cache, redis_bus
                # Breaker state sits in front of every model call: a hung
                # Redis must cost at most half a second, then the store
                # falls back to in-process state.
                try:
                    shared_breaker_client = redis.Redis.from_url(
                        resolved_settings.redis_url, socket_timeout=0.5, socket_connect_timeout=0.5)
                except TypeError:
                    shared_breaker_client = redis_client
            except Exception as error:
                _dependency_unavailable("Redis", "in-memory cache and message bus", resolved_settings.environment, error)
        task_queue = BackgroundTaskQueue(
            repository=repository,
            cache=cache,
            message_bus=message_bus,
            metrics=metrics,
            max_workers=resolved_settings.task_workers,
            queue_capacity=resolved_settings.task_queue_capacity,
            default_max_attempts=resolved_settings.task_max_attempts,
            retry_delay_seconds=resolved_settings.task_retry_delay_seconds,
            trace_observability=trace_observability,
        )
        if admin_capability_verifier is None and resolved_settings.admin_capability_secret:
            from market_agent.workflow_capabilities import SignedCapabilityVerifier
            admin_capability_verifier = SignedCapabilityVerifier(
                resolved_settings.admin_capability_secret
            )
        if admin_capability_verifier is not None and not callable(getattr(admin_capability_verifier, "authorize", None)):
            raise TypeError("admin capability verifier must expose authorize")
        container = cls(
            settings=resolved_settings,
            repository=repository,
            cache=cache,
            message_bus=message_bus,
            metrics=metrics,
            task_queue=task_queue,
            observability=trace_observability,
            trace_store=trace_store,
            harness_kernel=harness_kernel,
            harness_application=harness_application,
            harness_completion_candidate_factory=harness_completion_candidate_factory,
            cancellation_registry=WorkflowCancellationRegistry(),
            admin_capability_verifier=admin_capability_verifier,
            audit_writer=(
                RedisAuditWriter(getattr(message_bus, "_bus"))
                if resolved_settings.redis_url and hasattr(message_bus, "_bus") else None
            ),
        )
        if shared_breaker_client is not None:
            # REL-05: model circuit breakers built from here on (the governed
            # workflow's among them) share state across backend workers.
            container.install_shared_breaker_state(shared_breaker_client)
        if str(getattr(resolved_settings, "config_version_file", "") or "").strip():
            # ENG-09: the configuration-version pointer, applied before any
            # workflow application is built so it starts on the pinned values.
            # Later switches are staged by the watcher thread and applied at a
            # request boundary (api.attach_request_context), checked by runtime_checks.
            from market_agent.backend.config_version import ConfigVersionWatcher, runtime_checks

            container.config_version_watcher = ConfigVersionWatcher.from_settings(
                resolved_settings, on_switch=runtime_checks)
            container.config_version_watcher.check()
            container.config_version_watcher.start()
        # AGT-04: approvals are re-checked against a server-side price (the
        # Hyperliquid market snapshot, built lazily on the first approval), so
        # a price in the approve request body can never decide an approval.
        from market_agent.approvals import hyperliquid_price_source

        container.approval_price_source = hyperliquid_price_source()
        try:
            from market_agent.backend.cancellation_store import (
                PostgresCancellationStore, SQLiteCancellationStore,
            )
            if isinstance(repository, PostgresJobRepository):
                container.cancellation_store = PostgresCancellationStore(
                    lambda: psycopg.connect(resolved_settings.postgres_dsn),
                    namespace=resolved_settings.tenant_id,
                )
                container.cancellation_store.migrate()
            else:
                job_path = Path(resolved_settings.database_path)
                container.cancellation_store = SQLiteCancellationStore(
                    job_path.with_name(job_path.stem + ".cancellations.sqlite3"),
                    namespace=resolved_settings.tenant_id,
                )
            container.cancellation_registry = WorkflowCancellationRegistry(
                container.cancellation_store,
            )
            from market_agent.workflow_result_store import (
                PostgresWorkflowResultStore, SqliteWorkflowResultStore,
            )
            if isinstance(repository, PostgresJobRepository):
                from market_agent.backend.prompt_activation_store import PostgresPromptActivationStore

                container.workflow_result_store = PostgresWorkflowResultStore(
                    lambda: psycopg.connect(resolved_settings.postgres_dsn),
                    namespace=resolved_settings.tenant_id,
                )
                container.prompt_activation_store = PostgresPromptActivationStore(
                    lambda: psycopg.connect(resolved_settings.postgres_dsn),
                    namespace=resolved_settings.tenant_id,
                )
                container.prompt_activation_store.migrate()
            else:
                job_path = Path(resolved_settings.database_path)
                container.workflow_result_store = SqliteWorkflowResultStore(
                    job_path.with_name(job_path.stem + ".workflow_results.sqlite3"),
                    namespace=resolved_settings.tenant_id,
                )
            from market_agent.backend.memory_maintenance import MemoryMaintenanceScheduler
            from market_agent.backend.agent_service import register_agent_tasks
            from market_agent.workflow_memory_lifecycle import LifecycleWorker
            from market_agent.workflow_memory_promotion import PromotionScheduler
            from market_agent.workflow_long_term_memory import KnowledgeRevision, Lifecycle
            from market_agent.workflow_memory_sqlite import SQLiteMemoryRepository
            from market_agent.workflow_prompt_config import default_prompt_manager
            from market_agent.local_knowledge_base import LocalKnowledgeBase
            from market_agent.workflow_audit import AuditStore, AuditWriter

            memory_authority = object()
            container.memory_authority = memory_authority
            resolved_settings.memory_database_path.parent.mkdir(parents=True, exist_ok=True)
            container.memory_repository = SQLiteMemoryRepository(
                resolved_settings.memory_database_path, writer_authority=memory_authority)
            # Follow the job repository: in development a configured but
            # unreachable PostgreSQL has already been replaced by SQLite above.
            if isinstance(repository, PostgresJobRepository):
                import psycopg
                from market_agent.workflow_historical_answer_cache import PostgresHistoricalAnswerCache
                from market_agent.workflow_memory_postgres import PostgresMemoryRepository
                from market_agent.workflow_semantic_cache_postgres import PostgresSemanticRequestCache

                connection_factory = lambda: psycopg.connect(resolved_settings.postgres_dsn)
                container.governed_memory_repository = PostgresMemoryRepository(
                    connection_factory, embedding_dimension=resolved_settings.embedding_dimension,
                    writer_authority=memory_authority)
                container.governed_memory_repository.migrate()
                container.semantic_response_cache = PostgresSemanticRequestCache(
                    connection_factory, embedding_dimension=resolved_settings.embedding_dimension)
                container.semantic_response_cache.migrate()
                container.historical_answer_cache = PostgresHistoricalAnswerCache(
                    connection_factory, embedding_dimension=resolved_settings.embedding_dimension)
                container.historical_answer_cache.migrate()

            # Keep a durable local audit projection whenever Redis is not the
            # configured audit transport.  The production application and
            # the maintenance worker then share the same append-only writer;
            # promotion decisions cannot disappear into an in-memory callback.
            if container.audit_writer is None:
                resolved_settings.audit_database_path.parent.mkdir(parents=True, exist_ok=True)
                container.audit_writer = AuditWriter(
                    AuditStore(resolved_settings.audit_database_path)
                )

            promotion_repository = (
                container.governed_memory_repository or container.memory_repository
            )
            from market_agent.backend.promotion_cursor_store import (
                PostgresPromotionCursorStore, SQLitePromotionCursorStore,
            )
            if container.governed_memory_repository is not None:
                container.memory_promotion_cursor_store = PostgresPromotionCursorStore(
                    lambda: psycopg.connect(resolved_settings.postgres_dsn),
                )
                container.memory_promotion_cursor_store.migrate()
            else:
                job_path = Path(resolved_settings.database_path)
                container.memory_promotion_cursor_store = SQLitePromotionCursorStore(
                    job_path.with_name(job_path.stem + ".promotion_cursor.sqlite3"),
                )
            from market_agent.workflow_memory_candidate_pipeline import AcceptedResultMemoryPipeline
            from market_agent.workflow_memory_result_writer import MemoryResultWriter

            container.memory_candidate_pipeline = AcceptedResultMemoryPipeline(
                writer=MemoryResultWriter(
                    repository=promotion_repository,
                    authority=memory_authority,
                    tenant_id=resolved_settings.tenant_id,
                ),
                repository=promotion_repository,
                authority=memory_authority,
                tenant_id=resolved_settings.tenant_id,
            )

            def observe_promotion(evaluation: object) -> None:
                # PromotionEvaluation is a closed contract.  Importing the
                # type here keeps backend composition one-way while making
                # malformed host callbacks fail closed.
                from market_agent.workflow_memory_promotion import PromotionEvaluation
                from market_agent.workflow_tracing import TraceContext
                from market_agent.workflow_structured_logging import summarize_payload

                if not isinstance(evaluation, PromotionEvaluation):
                    raise TypeError("promotion observer received an invalid evaluation")
                container.metrics.increment(
                    "market_agent_memory_promotion_evaluations_total",
                    labels={
                        "status": evaluation.status,
                        "reason": evaluation.reason_code,
                    },
                )
                container.observability.record_component(
                    TraceContext(
                        trace_id=evaluation.trace_id,
                        span_id=evaluation.evaluation_id[:16],
                    ),
                    event="memory_completed",
                    status=("succeeded" if evaluation.status == "promoted" else "rejected"),
                    component="memory",
                    workflow_id="memory-promotion",
                    task_id=evaluation.candidate_id,
                    reason={
                        "promoted": "none",
                        "verified_outcome_required": "insufficient_evidence",
                        "expired_or_forgotten": "unavailable",
                        "contradictory_evidence": "invalid_output",
                        "evidence_mismatch": "invalid_output",
                        "repository_rejected": "unavailable",
                        "cancelled": "none",
                    }[evaluation.reason_code],
                    payload=summarize_payload({"reason_code": evaluation.reason_code}),
                )
                # The configured audit writer is the host-owned append-only
                # projection for both request and maintenance traces.  Only
                # bounded identifiers and registry codes are persisted here.
                from market_agent.workflow_audit import (
                    AuditActor, AuditEvent, AuditEventType, AuditOutcome,
                    AuditPayload, AuditReason, AuditStatus,
                )
                reason_map = {
                    "promoted": None,
                    "verified_outcome_required": AuditReason.MISSING_EVIDENCE.value,
                    "expired_or_forgotten": AuditReason.MEMORY_CONTEXT_EXPIRED.value,
                    "contradictory_evidence": AuditReason.UNRESOLVED_CONFLICT.value,
                    "evidence_mismatch": AuditReason.EVALUATION_FAILURE.value,
                    "repository_rejected": AuditReason.EVALUATION_FAILURE.value,
                    "cancelled": AuditReason.CANCELLATION.value,
                }
                reason_code = reason_map[evaluation.reason_code]
                container.audit_writer.record(AuditEvent(
                    event_id="memory-promotion-" + evaluation.evaluation_id[:32],
                    trace_id=evaluation.trace_id,
                    workflow_id="memory-promotion",
                    task_id=evaluation.candidate_id,
                    occurred_at=evaluation.evaluated_at,
                    actor=AuditActor.SCHEDULER.value,
                    event_type=AuditEventType.MEMORY_PROMOTED.value,
                    status=(AuditStatus.PROMOTED.value
                            if evaluation.status == "promoted"
                            else AuditStatus.REJECTED.value),
                    input_hash=evaluation.evaluation_id,
                    source_references=(evaluation.candidate_id,),
                    payload=AuditPayload(
                        kind="selection",
                        subject_ids=(evaluation.candidate_id,),
                        outcome_code=(AuditOutcome.PROMOTED.value
                                      if evaluation.status == "promoted"
                                      else AuditOutcome.REJECTED.value),
                        reason_code=reason_code,
                        item_count=1,
                    ),
                ))

            container.memory_promotion_scheduler = PromotionScheduler(
                repository=promotion_repository,
                authority=memory_authority,
                tenant_id=resolved_settings.tenant_id,
                max_candidates_per_run=10,
                evaluation_observer=observe_promotion,
                cursor_store=container.memory_promotion_cursor_store,
            )

            def run_memory_promotion(epoch: float) -> tuple[object, ...]:
                now = datetime.fromtimestamp(epoch, timezone.utc)
                candidates = tuple(
                    record for record in promotion_repository.list_records(
                        tenant_id=resolved_settings.tenant_id
                    )
                    if isinstance(record, KnowledgeRevision)
                    and record.lifecycle is Lifecycle.PROPOSED
                )
                if not candidates:
                    return ()
                trace_id = sha256(
                    f"memory-promotion:{resolved_settings.tenant_id}:"
                    f"{now.strftime('%Y%m%d%H')}".encode("utf-8")
                ).hexdigest()[:32]
                return container.memory_promotion_scheduler.evaluate(
                    candidates,
                    now=now,
                    trace_id=trace_id,
                )

            cleanup_callbacks = []
            def retry_accepted_candidates(_epoch: float) -> tuple[object, ...]:
                reports = container.memory_candidate_pipeline.retry_pending(max_outcomes=100)
                for report in reports:
                    container.metrics.increment(
                        "market_agent_candidate_extraction_total",
                        labels={"status": report.status},
                    )
                return reports

            cleanup_callbacks.append(retry_accepted_candidates)
            if container.semantic_response_cache is not None:
                cleanup_callbacks.append(lambda now: container.semantic_response_cache.cleanup(now=now))
            if container.historical_answer_cache is not None:
                cleanup_callbacks.append(lambda now: container.historical_answer_cache.cleanup(now=now))
            container.memory_maintenance = MemoryMaintenanceScheduler(
                LifecycleWorker(promotion_repository), tenant_id=resolved_settings.tenant_id,
                authority=memory_authority,
                interval_seconds=resolved_settings.memory_maintenance_interval_seconds,
                cleanup_callbacks=cleanup_callbacks,
                promotion_callback=run_memory_promotion,
                error_observer=lambda event, error: container.metrics.increment(
                    "market_agent_maintenance_errors_total", labels={"event": event, "kind": type(error).__name__}),
            )
            container.memory_maintenance.start()
            # EVAL-08: activation needs a passing, release-eligible evaluation
            # report for the release digest (MARKET_AGENT_PROMPT_GATE=off is
            # honoured only in development and test, with a warning).
            from market_agent.evaluation.gates import prompt_release_gate_from_env

            prompt_gate = prompt_release_gate_from_env(
                resolved_settings.environment, repository_root=Path(__file__).resolve().parents[2])
            container.prompt_release_gate = prompt_gate
            if prompt_gate is not None:
                prompt_gate.bootstrapping = True
            try:
                container.prompt_release_manager = default_prompt_manager(
                    registry_path=resolved_settings.prompt_registry_path,
                    activation_store=container.prompt_activation_store,
                    git_root=Path(__file__).resolve().parents[2],
                    release_gate=prompt_gate,
                    audit_hook=(
                        __import__("market_agent.backend.redis_adapters", fromlist=["RedisPromptActivationMirror"])
                        .RedisPromptActivationMirror(getattr(message_bus, "_bus"))
                        if resolved_settings.redis_url and hasattr(message_bus, "_bus") else None
                    ),
                    metric_hook=lambda activation, _pin: container.metrics.increment(
                        "market_agent_prompt_release_actions_total",
                        labels={"action": activation.action},
                    ),
                )
            finally:
                if prompt_gate is not None:
                    prompt_gate.bootstrapping = False
            from market_agent.backend.prompt_audit_recovery import PromptAuditRecoveryScheduler

            container.prompt_audit_recovery = PromptAuditRecoveryScheduler(
                container.prompt_release_manager,
                error_observer=lambda event, error: container.metrics.increment(
                    "market_agent_maintenance_errors_total",
                    labels={"event": event, "kind": type(error).__name__},
                ),
            )
            container.prompt_audit_recovery.start()
            try:
                knowledge_path = resolved_settings.local_knowledge_path
                if not knowledge_path.is_absolute():
                    knowledge_path = Path(__file__).resolve().parents[2] / knowledge_path
                # AGT-08: the knowledge corpus backs the approved policy
                # documents (point-in-time, cite or refuse).
                from market_agent.knowledge.context import optional_knowledge_base

                container.local_knowledge_base = LocalKnowledgeBase.from_jsonl(
                    knowledge_path, corpus=optional_knowledge_base(),
                )
            except FileNotFoundError:
                # The local provider is optional in development.  Production
                # readiness reports the missing configured provider explicitly.
                container.local_knowledge_base = LocalKnowledgeBase()

            from market_agent.workflow_graph_checkpoint import (
                checkpointer_from_environment,
                durable_checkpoint_configured,
            )

            # AGT-03: one durable graph checkpointer per host, keyed by
            # workflow id, so a run interrupted mid-graph resumes after its
            # last completed node (WORKFLOW_GRAPH_CHECKPOINT_PATH for SQLite,
            # WORKFLOW_GRAPH_CHECKPOINT_BACKEND=postgres for Postgres).
            if durable_checkpoint_configured():
                checkpoint_environ = dict(os.environ)
                checkpoint_environ.setdefault("MARKET_AGENT_POSTGRES_DSN", resolved_settings.postgres_dsn or "")
                checkpoint_environ["MARKET_AGENT_TENANT_ID"] = resolved_settings.tenant_id
                container.graph_checkpointer = checkpointer_from_environment(checkpoint_environ)

            def application_factory():
                from market_agent.workflow_production_application import ProductionWorkflowApplication

                return ProductionWorkflowApplication.from_backend(
                    graph_checkpointer=container.graph_checkpointer,
                    settings=resolved_settings,
                    memory_repository=(container.governed_memory_repository
                                       or container.memory_repository),
                    semantic_cache=container.semantic_response_cache,
                    historical_answer_cache=container.historical_answer_cache,
                    prompt_release_manager=container.prompt_release_manager,
                    completion_hook=container.memory_candidate_pipeline.record,
                    local_knowledge_base=container.local_knowledge_base,
                    trace_observability=container.observability,
                    audit_writer=container.audit_writer,
                    result_store=container.workflow_result_store,
                )

            if container.harness_kernel is not None and container.harness_application is None:
                from market_agent.workflow_harness_application import HarnessWorkflowApplication

                production_application = application_factory()
                container.harness_application = HarnessWorkflowApplication(
                    kernel=container.harness_kernel,
                    run_workflow=lambda request: production_application.run_workflow(
                        request,
                        cancellation_signal=container.cancellation_registry.signal(request.workflow_id),
                    ),
                    run_observed_workflow=lambda request, checkpoint_sink: production_application.execute_workflow(
                        request,
                        cancellation_signal=container.cancellation_registry.signal(request.workflow_id),
                        checkpoint_sink=checkpoint_sink,
                    ),
                    # AGT-03: an interrupted run continues from the Harness's
                    # durable checkpoints instead of degrading.
                    resume_observed_workflow=lambda request, checkpoint_sink, prior: (
                        production_application.execute_workflow(
                            request,
                            cancellation_signal=container.cancellation_registry.signal(request.workflow_id),
                            checkpoint_sink=checkpoint_sink,
                            prior_checkpoints=prior,
                        )
                    ),
                    completion_candidate_factory=container.harness_completion_candidate_factory,
                    accepted_result_committer=production_application.commit_accepted_result,
                    cancellation_signal_factory=container.cancellation_registry.signal,
                    result_store=container.workflow_result_store,
                )

            container.agent_service = register_agent_tasks(
                task_queue,
                application_factory=application_factory,
            )
            if container.harness_application is not None:
                from market_agent.backend.harness_service import HarnessWorkflowService

                container.task_queue.register(
                    "execute_harness_workflow",
                    HarnessWorkflowService(container.harness_application).execute,
                )
        except BaseException:
            container.shutdown()
            raise
        return container

    def readiness(self) -> dict[str, str]:
        try:
            database_status = "ok" if self.repository.healthcheck() else "failed"
        except Exception:
            database_status = "failed"
        cache_stats = getattr(self.cache, "stats", None)
        if callable(cache_stats):
            stats = cache_stats()
            self.metrics.set_gauge("market_agent_cache_entries", stats.size)
            self.metrics.set_gauge("market_agent_cache_hits_total", stats.hits)
            self.metrics.set_gauge("market_agent_cache_misses_total", stats.misses)
            cache_status = "ok"
        else:
            cache_health = getattr(self.cache, "health", lambda: None)()
            cache_status = getattr(cache_health, "status", "failed")
        task_queue_status = "ok" if self.task_queue.is_healthy() else "failed"
        bus_health = getattr(self.message_bus, "health", lambda: None)()
        bus_status = getattr(bus_health, "status", "ok" if isinstance(self.message_bus, InMemoryMessageBus) else "failed")
        components = {"database": database_status, "task_queue": task_queue_status,
                      "cache": cache_status, "message_bus": bus_status}
        if self.settings.postgres_dsn:
            components["postgres"] = self._probe_postgres()
        if self.settings.environment in {"production", "prod", "staging"}:
            components["redis"] = self._probe_redis()
            components["prompt_registry"] = self._probe_prompt_registry()
            components["prompt_activation_state"] = self._probe_prompt_activation()
            components["model_configuration"] = self._probe_model_configuration()
            components["local_knowledge"] = (
                "ok" if bool(getattr(self.local_knowledge_base, "configured", False)) else "failed"
            )
            components["completion_evidence_issuer"] = (
                "ok" if callable(self.harness_completion_candidate_factory) else "failed"
            )
            audit_health = getattr(self.audit_writer, "healthy", False)
            components["audit_state"] = "ok" if audit_health else "failed"
            components["shared_job_state"] = "ok" if isinstance(self.repository, PostgresJobRepository) else "failed"
            components["workflow_result_state"] = self._probe_workflow_results()
            components["shared_cancellation_state"] = self._probe_shared_cancellation()
            components["shared_trace_state"] = self._probe_shared_trace()
            components["governed_memory_lifecycle"] = self._probe_governed_memory_lifecycle()
            components["shared_promotion_cursor"] = self._probe_shared_promotion_cursor()
            components["admin_capability"] = (
                "ok" if self.admin_capability_verifier is not None else "failed"
            )
        trace_stats = getattr(self.observability, "buffer_stats", lambda: None)()
        if trace_stats is not None:
            # REL-05: a trace-store outage degrades readiness, never fails it.
            components["trace_store"] = "degraded" if trace_stats.degraded() else "ok"
        if components.get("shared_trace_state") == "failed" and self._shared_trace_wired():
            components["shared_trace_state"] = "degraded"
        if self.config_version_watcher is not None:
            components["config_version"] = self.config_version_watcher.readiness()
        if getattr(self.task_queue, "draining", False):
            components["lifecycle"] = "draining"
        self.refresh_runtime_metrics(trace_stats)
        if self.settings.environment in {"production", "prod", "staging"}:
            components["harness"] = (
                "ok"
                if self.harness_kernel is not None and self.harness_application is not None
                else "failed"
            )
        return components

    def _probe_redis(self) -> str:
        health = getattr(self.message_bus, "health", lambda: None)()
        return "ok" if getattr(health, "status", "failed") == "ok" else "failed"

    def _probe_postgres(self) -> str:
        repository = self.governed_memory_repository
        probe = getattr(repository, "healthcheck", None)
        if callable(probe):
            try:
                return "ok" if probe() else "failed"
            except Exception:
                return "failed"
        return "ok" if repository is not None else "failed"

    def _probe_prompt_registry(self) -> str:
        manager = self.prompt_release_manager
        try:
            return "ok" if manager is not None and manager.current() is not None else "failed"
        except Exception:
            return "failed"

    def _probe_workflow_results(self) -> str:
        from market_agent.workflow_result_store import PostgresWorkflowResultStore

        try:
            return "ok" if (
                isinstance(self.workflow_result_store, PostgresWorkflowResultStore)
                and getattr(self.harness_application, "result_store", None) is self.workflow_result_store
                and self.workflow_result_store.healthcheck()
            ) else "failed"
        except Exception:
            return "failed"

    def _probe_shared_cancellation(self) -> str:
        from market_agent.backend.cancellation_store import PostgresCancellationStore

        try:
            return "ok" if (
                isinstance(self.cancellation_store, PostgresCancellationStore)
                and self.cancellation_registry.store is self.cancellation_store
                and self.cancellation_store.healthcheck()
            ) else "failed"
        except Exception:
            return "failed"

    def _probe_shared_trace(self) -> str:
        from market_agent.backend.shared_trace_store import PostgresSharedTraceSink

        try:
            return "ok" if (
                isinstance(self.trace_store, PostgresSharedTraceSink)
                and self.observability.sink is self.trace_store
                and self.trace_store.healthcheck()
            ) else "failed"
        except Exception:
            return "failed"

    def _shared_trace_wired(self) -> bool:
        from market_agent.backend.shared_trace_store import PostgresSharedTraceSink

        return isinstance(self.trace_store, PostgresSharedTraceSink) and self.observability.sink is self.trace_store

    def refresh_runtime_metrics(self, trace_stats: Any = None) -> None:
        """Export REL-05 counters and gauges (called on readiness and /metrics)."""

        metrics = self.metrics
        stats = trace_stats if trace_stats is not None else getattr(self.observability, "buffer_stats", lambda: None)()
        if stats is not None:
            metrics.describe("market_agent_trace_events_dropped_total",
                             "Trace events dropped instead of blocking a request (reason: buffer_full, write_failed)")
            self._export_counter("market_agent_trace_events_dropped_total", stats.dropped_buffer_full,
                                 {"reason": "buffer_full"})
            self._export_counter("market_agent_trace_events_dropped_total", stats.dropped_write_failed,
                                 {"reason": "write_failed"})
            self._export_counter("market_agent_trace_events_written_total", stats.written, {})
            metrics.set_gauge("market_agent_trace_buffer_depth", stats.depth)
            metrics.set_gauge("market_agent_trace_buffer_capacity", stats.capacity)
            metrics.set_gauge("market_agent_trace_store_degraded", 1.0 if stats.degraded() else 0.0)
        counts = getattr(self.message_bus, "dead_letter_counts", None)
        if callable(counts):
            metrics.describe("market_agent_dead_letter_messages_total",
                             "Redis stream messages moved to a dead-letter stream by this process")
            for (topic, reason), value in counts().items():
                self._export_counter("market_agent_dead_letter_messages_total", value,
                                     {"topic": topic, "reason": reason})
        depths = getattr(self.message_bus, "dead_letter_depths", None)
        if callable(depths):
            try:
                for topic, depth in depths().items():
                    metrics.set_gauge("market_agent_dead_letter_stream_length", depth, {"topic": topic})
            except Exception:
                metrics.increment("market_agent_observability_failures_total", labels={"phase": "dead_letter_depth"})
        factory = self.breaker_store_factory
        if factory is not None:
            metrics.set_gauge("market_agent_shared_breaker_degraded", 1.0 if factory.probe() else 0.0)
        if self.config_version_watcher is not None:
            self.config_version_watcher.export_metrics(metrics)

    def _export_counter(self, name: str, total: float, labels: dict[str, Any]) -> None:
        """Bring a counter up to ``total`` (the sources keep absolute counts)."""

        reported = self.__dict__.setdefault("_reported_counters", {})
        key = (name, tuple(sorted(labels.items())))
        delta = float(total) - reported.get(key, 0.0)
        if delta > 0 or key not in reported:
            self.metrics.increment(name, max(delta, 0.0), labels=labels)
            reported[key] = max(float(total), reported.get(key, 0.0))

    def install_shared_breaker_state(self, client: Any) -> None:
        from market_agent import workflow_circuit_breaker as breakers

        factory = _SharedBreakerFactory(client, prefix=f"market-agent:{self.settings.tenant_id}:breaker")
        self.previous_breaker_store_factory = breakers.install_default_store(factory)
        self.breaker_store_factory = factory

    def drain(self, deadline_seconds: float | None = None) -> Any:
        """REL-05: stop taking tasks and finish or requeue in-flight ones within the deadline."""

        deadline = float(getattr(self.settings, "drain_deadline_seconds", 20.0)
                         if deadline_seconds is None else deadline_seconds)
        self.drain_report = self.task_queue.drain(deadline)
        _logger.info("backend drained: %s", self.drain_report.as_dict())
        return self.drain_report

    def drain_and_shutdown(self, deadline_seconds: float | None = None) -> Any:
        report = self.drain(deadline_seconds)
        # Do not block on a task that outlived the deadline: its lease expires.
        self.shutdown(wait=report.within_deadline)
        return report

    def _probe_governed_memory_lifecycle(self) -> str:
        from market_agent.workflow_memory_postgres import PostgresMemoryRepository

        try:
            repository = self.governed_memory_repository
            scheduler = self.memory_maintenance
            return "ok" if (
                isinstance(repository, PostgresMemoryRepository)
                and scheduler is not None
                and scheduler._worker._repository is repository
                and scheduler._thread.is_alive()
                and repository.healthcheck()
            ) else "failed"
        except Exception:
            return "failed"

    def _probe_shared_promotion_cursor(self) -> str:
        from market_agent.backend.promotion_cursor_store import PostgresPromotionCursorStore

        try:
            return "ok" if (
                isinstance(self.memory_promotion_cursor_store, PostgresPromotionCursorStore)
                and self.memory_promotion_scheduler._cursor_store is self.memory_promotion_cursor_store
                and self.memory_promotion_cursor_store.healthcheck()
            ) else "failed"
        except Exception:
            return "failed"

    def _probe_prompt_activation(self) -> str:
        from market_agent.backend.prompt_activation_store import PostgresPromptActivationStore

        try:
            return "ok" if (
                isinstance(self.prompt_activation_store, PostgresPromptActivationStore)
                and self.prompt_release_manager.activation_store is self.prompt_activation_store
                and self.prompt_activation_store.healthcheck()
                and self._probe_prompt_registry() == "ok"
            ) else "failed"
        except Exception:
            return "failed"

    def _probe_model_configuration(self) -> str:
        from market_agent.llm_provider import LLMProviderConfigError, provider_credentials_present, provider_for

        try:
            # The governed workflow's provider (WORKFLOW_LLM_PROVIDER / LLM_PROVIDER) and its credentials.
            api_key = provider_credentials_present(provider_for("workflow"))
        except LLMProviderConfigError:
            return "failed"
        model_ids = (
            self.settings.workflow_sol_model_id,
            self.settings.workflow_terra_model_id,
            self.settings.workflow_luna_model_id,
            self.settings.embedding_model_id,
        )
        versions = (
            self.settings.workflow_sol_model_version,
            self.settings.workflow_terra_model_version,
            self.settings.workflow_luna_model_version,
            self.settings.embedding_model_version,
            self.settings.embedding_vector_version,
            self.settings.prompt_cache_namespace,
        )
        return (
            "ok"
            if api_key
            and all(isinstance(value, str) and value.strip() for value in model_ids + versions)
            else "failed"
        )

    def shutdown(self, wait: bool = True) -> None:
        if self.config_version_watcher is not None:
            self.config_version_watcher.stop()
        if self.breaker_store_factory is not None:
            from market_agent import workflow_circuit_breaker as breakers

            breakers.install_default_store(self.previous_breaker_store_factory)
            self.breaker_store_factory = None
        buffer = getattr(self.observability, "write_buffer", None)
        if buffer is not None:
            buffer.flush(1.0)
        self.task_queue.shutdown(wait=wait)
        if self.prompt_audit_recovery is not None:
            self.prompt_audit_recovery.close()
        close_bus = getattr(self.message_bus, "close", None)
        if callable(close_bus):
            close_bus()
        if self.memory_maintenance is not None:
            self.memory_maintenance.close()
        if self.memory_repository is not None:
            self.memory_repository.close()
        self.repository.close()
