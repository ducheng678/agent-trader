from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import fnmatch
import functools
import inspect
import json
from hashlib import sha256
import logging
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

from fastapi import Depends, FastAPI, Header, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.routing import APIRoute

from market_agent.backend.api_contracts import (
    ErrorResponse,
    HealthResponse,
    TaskAcceptedResponse,
    TaskEventListResponse,
    TaskEventResponse,
    TaskStatusResponse,
    TaskSubmissionRequest,
    TraceEventResponse,
    TraceQueryResponse,
    WorkflowAcceptedResponse,
    WorkflowEventListResponse,
    WorkflowEventResponse,
    PromptReleaseActivationResponse,
    PromptRolloutResponse,
    PromptReleaseResponse,
    WorkflowStatusResponse,
    WorkflowSubmissionRequest,
)
from market_agent.backend.api_security import (
    ALL_SCOPES,
    ApiSecurity,
    BodySizeLimitMiddleware,
    Principal,
    RedisNonceStore,
    RedisRateLimiter,
    SecurityAuditLog,
    TokenBucketLimiter,
    prompt_capability_action,
    TokenRegistry,
    TokenRegistryError,
    is_development,
    strict_environment,
)
from market_agent.backend.container import BackendContainer
from market_agent.backend.database import JobRecord
from market_agent.backend.errors import (
    AuthenticationError,
    AuthorizationError,
    BackendError,
    ConflictError,
    ConfigurationError,
    DependencyUnavailableError,
    NotFoundError,
    ValidationError,
)
from market_agent.backend.observability import current_request_id, request_context
from market_agent.workflow_tracing import TraceContext, TraceId
from market_agent.ops import budget_ledger
from market_agent.ops.structured_logging import redact, redact_logger_handlers, redact_text
from market_agent.workflow_capabilities import CapabilityDeniedError, InMemoryNonceStore
from market_agent.workflow_contracts import WorkflowRequest, WorkflowResult
from market_agent.workflow_execution_backend import ExecutionRegistrationError
from market_agent.workflow_harness import InvalidHarnessInputError, UnknownHarnessRunError
from market_agent.workflow_harness_contracts import HarnessSessionView, RunState

_logger = logging.getLogger("market_agent.backend.api")
# REL-05: liveness and readiness never carry a handler timeout, a rate limit,
# or a dependency on the trace store.
# Components whose trouble degrades readiness (status "degraded", HTTP 200)
# instead of failing it: a trace-store outage loses diagnostics, not
# correctness; a refused configuration-version pointer leaves the process on
# its previous, checked release (and alerts). Taking every replica out of
# rotation for either would turn them into an outage.
DEGRADABLE_COMPONENTS = frozenset({"trace_store", "shared_trace_state", "config_version"})


def _is_health_path(path: str) -> bool:
    return path == "/healthz" or path.startswith("/health/")


def route_timeout(settings: Any, method: str, path: str) -> float | None:
    """The handler timeout for ``method path`` (first matching entry, else the default)."""

    if _is_health_path(path):
        return None
    route_timeouts = getattr(settings, "route_timeouts", None)
    for entry in (route_timeouts() if callable(route_timeouts) else ()):
        if (entry.method is None or entry.method == method) and fnmatch.fnmatchcase(path, entry.pattern):
            return entry.seconds
    default = getattr(settings, "api_timeout_seconds", None)
    return float(default) if default else None


def request_deadline_exceeded(request: Request) -> bool:
    """For synchronous handlers: ``True`` once the route's timeout has passed.

    A timed-out async handler is cancelled. A synchronous one runs in a worker
    thread that cannot be interrupted, so long synchronous work should call
    this between steps and stop; its result is discarded either way.
    """

    deadline = getattr(request.state, "deadline", None)
    return deadline is not None and time.monotonic() >= deadline


def readiness_status(components: dict[str, str]) -> tuple[str, int]:
    """``("ok"|"degraded", http_status)`` for a readiness component map."""

    failed = [name for name, value in components.items()
              if value != "ok" and not (value == "degraded" and name in DEGRADABLE_COMPONENTS)]
    if failed:
        return "degraded", 503
    return ("ok" if all(value == "ok" for value in components.values()) else "degraded"), 200

_request_id_pattern = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
DEFAULT_SECURITY_AUDIT_LOG_PATH = "runtime/security/api_audit.jsonl"


class RateLimitedError(BackendError):
    status_code = 429
    error_code = "rate_limited"

    def __init__(self, retry_after_seconds: int):
        super().__init__("rate limit exceeded", {"retry_after_seconds": int(retry_after_seconds)})
        self.retry_after_seconds = int(retry_after_seconds)


def _task_response(job: JobRecord) -> TaskStatusResponse:
    # SEC-11: task results and errors pass the same redaction as the logs.
    return TaskStatusResponse(
        job_id=job.job_id,
        task_name=job.task_name,
        status=job.status,
        result=redact(job.result),
        error=redact(job.error),
        attempt_count=job.attempt_count,
        max_attempts=job.max_attempts,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


def workflow_status(view: HarnessSessionView, job: JobRecord | None = None) -> WorkflowStatusResponse:
    trusted_result: WorkflowResult | None = None
    dispatcher_status = job.status if job is not None else None
    if (
        job is not None
        and view.run_state is RunState.SUCCEEDED
        and job.task_name == "execute_harness_workflow"
        and job.idempotency_key == view.run_id
        and job.request_id == view.trace_id
        and job.status == "succeeded"
        and isinstance(job.result, dict)
        and isinstance(job.result.get("workflow_result"), dict)
    ):
        try:
            candidate = WorkflowResult.model_validate_json(
                json.dumps(job.result["workflow_result"], ensure_ascii=False)
            )
        except (TypeError, ValueError):
            candidate = None
        if (
            candidate is not None
            and candidate.workflow_id == view.run_id
            and candidate.trace_id == view.trace_id
        ):
            trusted_result = candidate
    return WorkflowStatusResponse(
        run_id=view.run_id,
        trace_id=view.trace_id,
        state=view.run_state.value if view.run_state is not None else None,
        sequence=view.sequence,
        state_revision=view.state_revision,
        plan_revision=view.plan_revision,
        reconciliation_required=bool(
            view.external_side_effect_unknown
            or view.run_state is RunState.WAITING_RECONCILIATION
        ),
        dispatcher_status=dispatcher_status,
        result=trusted_result,
    )


def _normalize_request_id(value: str | None) -> str:
    candidate = str(value or "").strip()
    return candidate if _request_id_pattern.fullmatch(candidate) else uuid.uuid4().hex


def _request_id(request: Request) -> str:
    stored = str(getattr(request.state, "request_id", "") or "")
    return stored or _normalize_request_id(request.headers.get("X-Request-ID"))


def _route_label(request: Request) -> str:
    route = request.scope.get("route")
    return str(getattr(route, "path", "") or "__unmatched__")


def get_request_trace(request: Request) -> TraceContext:
    value = getattr(request.state, "trace_context", None)
    if value is None:
        raise DependencyUnavailableError("request trace context is unavailable")
    return TraceContext.model_validate(value)


def _response_headers(request: Request) -> dict[str, str]:
    headers = {"X-Request-ID": _request_id(request)}
    trace = getattr(request.state, "trace_context", None)
    if trace is not None:
        trace = TraceContext.model_validate(trace)
        headers.update({"X-Trace-ID": trace.trace_id, "traceparent": trace.inject()["traceparent"]})
    return headers


def _normalize_idempotency_key(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    if not normalized:
        raise ValidationError("idempotency key cannot be blank")
    if len(normalized) > 256:
        raise ValidationError("idempotency key cannot exceed 256 characters")
    return normalized


def _resolve_idempotency_key(body_value: str | None, header_value: str | None) -> str | None:
    body_key = _normalize_idempotency_key(body_value)
    header_key = _normalize_idempotency_key(header_value)
    if body_key is not None and header_key is not None and body_key != header_key:
        raise ValidationError("idempotency key header and body must match")
    return body_key or header_key


def _safe_validation_errors(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [redact({key: value for key, value in error.items() if key not in {"input", "url", "ctx"}}) for error in errors]


def _client_ip(request: Request) -> str:
    client = request.client
    return str(getattr(client, "host", "") or "unknown")


def _build_security(container: BackendContainer) -> ApiSecurity:
    settings = container.settings
    environment = str(settings.environment or "").strip().lower()
    tokens_file = str(getattr(settings, "api_tokens_file", "") or "").strip()
    try:
        registry = TokenRegistry.from_file(tokens_file) if tokens_file else TokenRegistry()
    except TokenRegistryError as error:
        raise ConfigurationError(str(error)) from None
    if strict_environment(environment) and not len(registry):
        raise ConfigurationError(
            "MARKET_AGENT_API_TOKENS_FILE with per-principal scoped tokens is required in strict mode "
            "(production-like or unset MARKET_AGENT_ENVIRONMENT, or live trading); "
            "the single MARKET_AGENT_API_TOKEN is accepted only in an explicit development or test environment"
        )
    principal_rate = float(getattr(settings, "api_rate_limit_per_minute", 120.0))
    ip_rate = float(getattr(settings, "api_ip_rate_limit_per_minute", 240.0))
    principal_limiter: Any = TokenBucketLimiter(principal_rate)
    ip_limiter: Any = TokenBucketLimiter(ip_rate)
    nonce_store: Any = InMemoryNonceStore()
    if settings.redis_url:
        try:
            import redis

            client = redis.Redis.from_url(settings.redis_url)
            prefix = f"market-agent:{settings.tenant_id}"
            principal_limiter = RedisRateLimiter(client, principal_rate, prefix=prefix + ":rl:principal",
                                                 fallback=principal_limiter)
            ip_limiter = RedisRateLimiter(client, ip_rate, prefix=prefix + ":rl:ip", fallback=ip_limiter)
            nonce_store = RedisNonceStore(client, prefix=prefix + ":nonce")
        except Exception:  # keep the in-process limiters
            _logger.error("redis-backed rate limits unavailable; using in-process limits")
    audit_path = str(getattr(settings, "security_audit_log_path", "") or "").strip()
    if not audit_path and strict_environment(environment):
        audit_path = DEFAULT_SECURITY_AUDIT_LOG_PATH
    return ApiSecurity(
        environment=environment,
        registry=registry,
        legacy_token=str(settings.api_token or ""),
        principal_limiter=principal_limiter,
        ip_limiter=ip_limiter,
        nonce_store=nonce_store,
        audit=SecurityAuditLog(audit_path or None),
    )


class ReadinessProbe:
    """REL-05: readiness that the request thread pool cannot starve.

    ``container.readiness()`` is synchronous (database, Redis and registry
    probes). It runs on this probe's own single thread, never on the shared
    worker pool that timed-out synchronous handlers can fill, and the async
    route waits at most ``timeout`` seconds for it, answering 503 when the
    probe does not finish. Concurrent readiness requests share the probe in
    flight (single flight), so a hung probe never piles up threads.
    """

    def __init__(self, check: Any, *, timeout: float) -> None:
        self._check = check
        self.timeout = max(0.01, float(timeout))
        self._lock = threading.Lock()
        self._inflight: concurrent.futures.Future[Any] | None = None

    def _run(self, future: "concurrent.futures.Future[Any]") -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(self._check())
        except BaseException as error:  # noqa: BLE001 - reported to the awaiting route
            future.set_exception(error)

    def _future(self) -> "concurrent.futures.Future[Any]":
        with self._lock:
            if self._inflight is None or self._inflight.done():
                future: concurrent.futures.Future[Any] = concurrent.futures.Future()
                # A daemon thread of its own: a hung probe never blocks shutdown or the worker pool.
                threading.Thread(target=self._run, args=(future,), name="readiness-probe", daemon=True).start()
                self._inflight = future
            return self._inflight

    async def components(self) -> dict[str, str] | None:
        """The readiness components, or ``None`` when the probe did not finish in time."""
        future = asyncio.wrap_future(self._future())
        try:
            return dict(await asyncio.wait_for(asyncio.shield(future), timeout=self.timeout))
        except asyncio.TimeoutError:
            future.add_done_callback(_discard_task_result)
            return None


class HandlerSlot:
    """One request's synchronous handler work, seen from :class:`HandlerTimeoutMiddleware`.

    :class:`TrackedRoute` counts the synchronous endpoint while its worker
    thread runs it; once the request has timed out, the slot stays in the
    middleware's set of timed-out handlers until that thread returns.
    """

    __slots__ = ("running", "timed_out", "_owner", "_lock")

    def __init__(self, owner: "HandlerTimeoutMiddleware") -> None:
        self.running = 0
        self.timed_out = False
        self._owner = owner
        self._lock = threading.Lock()

    def enter(self) -> None:
        with self._lock:
            self.running += 1

    def exit(self) -> None:
        with self._lock:
            self.running = max(0, self.running - 1)
            finished = self.running == 0 and self.timed_out
        if finished:
            self._owner._release(self)

    def mark_timed_out(self) -> bool:
        """Mark the request timed out; True while its handler thread is still running."""
        with self._lock:
            self.timed_out = True
            return self.running > 0


_handler_slot: contextvars.ContextVar[HandlerSlot | None] = contextvars.ContextVar(
    "market_agent_handler_slot", default=None)


def _tracked_endpoint(endpoint: Any) -> Any:
    """Wrap a synchronous endpoint so its worker-thread run is counted in the request's slot."""

    if inspect.iscoroutinefunction(inspect.unwrap(endpoint)) or not callable(endpoint):
        return endpoint
    if inspect.isgeneratorfunction(inspect.unwrap(endpoint)):
        return endpoint

    @functools.wraps(endpoint)
    def tracked(*args: Any, **kwargs: Any) -> Any:
        slot = _handler_slot.get()
        if slot is None:
            return endpoint(*args, **kwargs)
        slot.enter()
        try:
            return endpoint(*args, **kwargs)
        finally:
            slot.exit()

    return tracked


class TrackedRoute(APIRoute):
    """The app's route class: synchronous endpoints report when their worker thread finishes."""

    def __init__(self, path: str, endpoint: Any, **kwargs: Any) -> None:
        super().__init__(path, _tracked_endpoint(endpoint), **kwargs)


class HandlerTimeoutMiddleware:
    """REL-05: answer 504 when a route's handler outlives its configured timeout.

    The handler runs as a separate task. At the deadline, if it has not
    started its response, the middleware sends a 504 itself, swallows any
    later output of the handler and cancels the task without waiting: an
    async handler stops at its next ``await``; a synchronous one (a worker
    thread, which cannot be interrupted) finishes in the background, its
    result discarded, and can stop early by checking
    :func:`request_deadline_exceeded`. A response already started (streaming)
    is left to finish. Health routes have no timeout.

    A timed-out synchronous handler keeps its worker thread until it returns.
    At most ``api_max_timed_out_handlers`` such handlers may still be running;
    while the cap is reached every new non-health request is answered 503
    (``handler_capacity_exhausted``, counted in
    ``market_agent_http_timed_out_handler_rejections_total``) instead of
    queueing behind them. Health routes are never refused here.
    """

    def __init__(self, app: Any, *, settings: Any, metrics: Any = None) -> None:
        self.app = app
        self.settings = settings
        self.metrics = metrics
        self.max_timed_out = max(1, int(getattr(settings, "api_max_timed_out_handlers", 16) or 16))
        self._timed_out: set[HandlerSlot] = set()
        self._slots_lock = threading.Lock()

    @property
    def timed_out_running(self) -> int:
        with self._slots_lock:
            return len(self._timed_out)

    def _gauge(self) -> None:
        if self.metrics is not None:
            try:
                self.metrics.set_gauge("market_agent_http_timed_out_handlers_running", self.timed_out_running)
            except Exception:  # noqa: BLE001 - metrics never fail a request
                _logger.debug("timed-out handler gauge failed", exc_info=True)

    def _hold(self, slot: HandlerSlot) -> None:
        with self._slots_lock:
            self._timed_out.add(slot)
        self._gauge()

    def _release(self, slot: HandlerSlot) -> None:
        """Called from the worker thread when a timed-out handler finally returns."""
        with self._slots_lock:
            self._timed_out.discard(slot)
        self._gauge()

    async def _reject_overloaded(self, scope: Any, send: Any) -> None:
        if self.metrics is not None:
            try:
                self.metrics.increment("market_agent_http_timed_out_handler_rejections_total")
            except Exception:  # noqa: BLE001
                _logger.debug("timed-out handler rejection metric failed", exc_info=True)
        state = scope.setdefault("state", {})
        body = json.dumps(jsonable_encoder(ErrorResponse(
            error="handler_capacity_exhausted",
            message="too many timed-out request handlers are still running",
            request_id=str(state.get("request_id", "") or ""),
            details={"timed_out_handlers_running": self.timed_out_running, "limit": self.max_timed_out},
        ))).encode("utf-8")
        await send({"type": "http.response.start", "status": 503,
                    "headers": [(b"content-type", b"application/json"), (b"retry-after", b"1"),
                                (b"content-length", str(len(body)).encode("ascii"))]})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", ""))
        if not _is_health_path(path) and self.timed_out_running >= self.max_timed_out:
            await self._reject_overloaded(scope, send)
            return
        timeout = route_timeout(self.settings, method, path)
        if timeout is None:
            await self.app(scope, receive, send)
            return
        state = scope.setdefault("state", {})
        state["deadline"] = time.monotonic() + timeout
        started = False
        timed_out = False

        async def guarded_send(message: Any) -> None:
            nonlocal started
            if timed_out:
                return
            if message.get("type") == "http.response.start":
                started = True
            await send(message)

        slot = HandlerSlot(self)
        token = _handler_slot.set(slot)
        try:
            # The task copies this context, so the endpoint's worker thread sees the slot.
            task = asyncio.ensure_future(self.app(scope, receive, guarded_send))
        finally:
            _handler_slot.reset(token)
        done, _ = await asyncio.wait({task}, timeout=timeout)
        if task in done:
            task.result()
            return
        if started:
            await task  # a streaming response already began; let it finish
            return
        timed_out = True
        state["handler_timed_out"] = True
        task.cancel()
        task.add_done_callback(_discard_task_result)
        if slot.mark_timed_out():
            # A synchronous handler's thread runs on; it holds a slot until it returns.
            self._hold(slot)
            if slot.running == 0:  # it returned meanwhile
                self._release(slot)
        body = json.dumps(jsonable_encoder(ErrorResponse(
            error="handler_timeout", message="request handler timed out",
            request_id=str(state.get("request_id", "") or ""), details={"timeout_seconds": timeout},
        ))).encode("utf-8")
        await send({"type": "http.response.start", "status": 504,
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(body)).encode("ascii"))]})
        await send({"type": "http.response.body", "body": body, "more_body": False})


def _discard_task_result(task: "asyncio.Future[Any]") -> None:
    if not task.cancelled():
        task.exception()


def create_app(container: BackendContainer | None = None) -> FastAPI:
    owns_container = container is None
    resolved_container = container or BackendContainer.create()
    security = _build_security(resolved_container)
    redact_logger_handlers(logging.getLogger("market_agent.backend"))
    development = is_development(resolved_container.settings.environment)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            yield
        finally:
            if owns_container:
                # REL-05: finish or requeue in-flight tasks within the deadline.
                resolved_container.drain_and_shutdown()

    app = FastAPI(
        title="Market Agent Backend",
        version="1.0.0",
        lifespan=lifespan,
        # SEC-08: interactive docs and the schema only in development.
        docs_url="/docs" if development else None,
        openapi_url="/openapi.json" if development else None,
        redoc_url=None,
    )
    app.router.route_class = TrackedRoute
    app.state.container = resolved_container
    app.state.security = security
    # Innermost (added before the request-context middleware below), so a 504
    # still gets the request ID, trace headers, metrics and audit record.
    app.add_middleware(HandlerTimeoutMiddleware, settings=resolved_container.settings,
                       metrics=getattr(resolved_container, "metrics", None))
    readiness_probe = ReadinessProbe(
        lambda: resolved_container.readiness(),
        timeout=float(getattr(resolved_container.settings, "api_readiness_timeout_seconds", 5.0) or 5.0))
    app.state.readiness_probe = readiness_probe

    @app.middleware("http")
    async def attach_request_context(request: Request, call_next: Any):
        request_id = _normalize_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        malformed_upstream = False
        upstream_headers = request.headers.getlist("traceparent")
        try:
            if len(upstream_headers) > 1:
                raise ValueError("duplicate traceparent")
            trace = TraceContext.new_request(upstream={"traceparent": upstream_headers[0]} if upstream_headers else None)
        except ValueError:
            trace = TraceContext.new_request()
            malformed_upstream = True
        request.state.trace_context = trace
        started_at = time.perf_counter()
        status_code = 500
        method = request.method if request.method in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "TRACE", "CONNECT"} else "OTHER"
        with request_context(request_id):
            response = None
            observability_degraded = False
            try:
                # REL-05: trace writes are best-effort (buffered, dropped and
                # counted on failure); they never refuse a request.
                resolved_container.observability.started(trace, request_id=request_id, malformed_upstream=malformed_upstream)
            except Exception:
                observability_degraded = True
                resolved_container.metrics.increment(
                    "market_agent_observability_failures_total", labels={"phase": "request_start"})
            if response is None and not _is_health_path(request.url.path):
                ip_decision = security.ip_limiter.hit(_client_ip(request))
                if not ip_decision.allowed:
                    security.audit.write("rate_limited", scope="ip", ip=_client_ip(request),
                                         route=request.url.path, trace_id=trace.trace_id)
                    response = JSONResponse(status_code=429, content=jsonable_encoder(ErrorResponse(
                        error="rate_limited", message="rate limit exceeded", request_id=request_id,
                        details={"retry_after_seconds": ip_decision.retry_after_seconds})),
                        headers={"Retry-After": str(ip_decision.retry_after_seconds)})
            watcher = getattr(resolved_container, "config_version_watcher", None)
            if watcher is not None:
                # ENG-09 request boundary: a staged configuration version applies
                # before this request is handled, never in the middle of one.
                watcher.apply_pending()
            if response is None:
                try:
                    response = await call_next(request)
                    if response.status_code == 504 and getattr(request.state, "handler_timed_out", False):
                        resolved_container.metrics.increment(
                            "market_agent_http_request_timeouts_total",
                            labels={"method": method, "path": _route_label(request)})
                except Exception:
                    resolved_container.metrics.increment("market_agent_http_requests_failed_total",
                        labels={"method": method, "path": _route_label(request)})
                    _logger.error("unhandled HTTP request error")
                    response = JSONResponse(status_code=500, content=jsonable_encoder(ErrorResponse(
                        error="internal_server_error", message="internal server error", request_id=request_id)))
            status_code = response.status_code
            labels = {"method": method, "path": _route_label(request)}
            latency = time.perf_counter() - started_at
            resolved_container.metrics.increment(
                "market_agent_http_requests_total", labels={**labels, "status_code": status_code})
            resolved_container.metrics.observe("market_agent_http_request_duration_seconds", latency, labels=labels)
            try:
                resolved_container.observability.completed(trace, request_id=request_id, method=method,
                    route=_route_label(request), status_code=status_code, latency_seconds=latency)
            except Exception:
                observability_degraded = True
                resolved_container.metrics.increment(
                    "market_agent_observability_failures_total", labels={"phase": "request_completion"}
                )
                _logger.error("request completion observability unavailable")
            if observability_degraded:
                response.headers["X-Observability-Degraded"] = "1"
        if not _is_health_path(request.url.path):
            security.audit.write(
                "api_request", principal=getattr(request.state, "principal_name", "") or "",
                route=_route_label(request), method=method, status=status_code,
                ip=_client_ip(request), trace_id=trace.trace_id,
            )
        response.headers.update(_response_headers(request))
        return response

    def require_scope(scope: str) -> Any:
        """Dependency: authenticate the bearer token, check ``scope``, apply the per-principal limit."""

        def dependency(request: Request, authorization: str | None = Header(default=None)) -> Principal:
            trace_id = getattr(getattr(request.state, "trace_context", None), "trace_id", "")
            if authorization is None and security.anonymous_allowed:
                principal = Principal(name="anonymous-dev", scopes=frozenset({ALL_SCOPES}), source="development")
            else:
                scheme, separator, supplied_token = str(authorization or "").partition(" ")
                supplied = supplied_token.strip()
                found = security.authenticate(supplied) if separator and scheme.lower() == "bearer" and supplied else None
                if found is None:
                    security.audit.write("auth_denied", route=_route_label(request), ip=_client_ip(request),
                                         trace_id=trace_id)
                    raise AuthenticationError("valid bearer token required")
                principal = found
            request.state.principal_name = principal.name
            if not principal.allows(scope):
                security.audit.write("scope_denied", principal=principal.name, scope=scope,
                                     route=_route_label(request), ip=_client_ip(request), trace_id=trace_id)
                raise AuthorizationError("token scope does not permit this route", {"required_scope": scope})
            decision = security.principal_limiter.hit(principal.name)
            if not decision.allowed:
                security.audit.write("rate_limited", scope="principal", principal=principal.name,
                                     route=_route_label(request), trace_id=trace_id)
                raise RateLimitedError(decision.retry_after_seconds)
            return principal

        return dependency

    def require_harness():
        kernel = getattr(resolved_container, "harness_kernel", None)
        if kernel is None:
            raise DependencyUnavailableError("Harness kernel is not configured")
        return kernel

    def require_harness_workflow() -> Any:
        application = getattr(resolved_container, "harness_application", None)
        if application is None:
            raise DependencyUnavailableError("Harness workflow application is not configured")
        return application

    def require_prompt_manager() -> Any:
        manager = getattr(resolved_container, "prompt_release_manager", None)
        if manager is None:
            raise DependencyUnavailableError("prompt release manager is not configured")
        return manager

    def require_admin_capability(request: Request, action: str, principal: Principal, *,
                                 release_id: str | None = None, fraction: float | None = None) -> None:
        """Require a separate, scoped admin grant for mutating operations.

        Outside development the caller sends ``X-Admin-Capability`` (minted for
        ``admin_capability_scope(principal=<its API principal>, tenant_id, nonce)``)
        and ``X-Admin-Nonce``. Each nonce is accepted once. A prompt-release
        route binds its release ID (and canary fraction) into the action the
        capability must name (:func:`prompt_capability_action`), so a grant
        for one release or fraction cannot be spent on another.
        """

        trace_id = get_request_trace(request).trace_id
        bound: dict[str, Any] = {}
        verified_action = action
        if release_id is not None:
            try:
                verified_action = prompt_capability_action(action, release_id, fraction)
            except ValueError as error:
                raise ValidationError(str(error)) from error
            bound = {"release_id": release_id} if fraction is None else {"release_id": release_id,
                                                                          "fraction": float(fraction)}
        if not strict_environment(resolved_container.settings.environment):
            security.audit.write("capability_used", principal=principal.name, action=action, trace_id=trace_id,
                                 **bound)
            return
        verifier = getattr(resolved_container, "admin_capability_verifier", None)
        token = request.headers.get("X-Admin-Capability")
        nonce = request.headers.get("X-Admin-Nonce", "")
        if verifier is None or not token or not nonce:
            security.audit.write("capability_denied", principal=principal.name, action=action,
                                 reason="missing_capability_or_nonce", trace_id=trace_id, **bound)
            raise AuthorizationError("scoped admin capability and nonce required")
        try:
            verifier.authorize_admin(token, principal=principal.name, tenant_id=resolved_container.settings.tenant_id,
                                     nonce=nonce, action=verified_action, nonce_store=security.nonce_store)
        except CapabilityDeniedError as error:
            replay = error.denial.code == "admin_nonce_replayed"
            security.audit.write("nonce_replay" if replay else "capability_denied", principal=principal.name,
                                 action=action, reason=error.denial.code, trace_id=trace_id, **bound)
            raise AuthorizationError("admin capability nonce was already used" if replay
                                     else "scoped admin capability denied") from error
        security.audit.write("capability_used", principal=principal.name, action=action, trace_id=trace_id, **bound)

    def prompt_release_response(manager: Any) -> PromptReleaseResponse:
        pin = manager.current()
        return PromptReleaseResponse(
            release_id=pin.release_id, release_digest=pin.release_digest,
            output_schema_hash=pin.output_schema_hash, manifest_hash=pin.manifest_hash,
        )

    def workflow_view(kernel: Any, run_id: str) -> HarnessSessionView:
        try:
            return kernel.snapshot(run_id)
        except UnknownHarnessRunError as error:
            raise NotFoundError("workflow run was not found") from error
        except InvalidHarnessInputError as error:
            raise ValidationError("workflow run identifier is invalid") from error

    @app.exception_handler(RequestValidationError)
    async def request_validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        request_id = _request_id(request)
        payload = ErrorResponse(
            error="request_validation_error",
            message="request validation failed",
            request_id=request_id,
            details={"errors": _safe_validation_errors(exc.errors())},
        )
        return JSONResponse(status_code=422, content=jsonable_encoder(payload), headers=_response_headers(request))

    @app.exception_handler(BackendError)
    async def backend_error_handler(request: Request, exc: BackendError) -> JSONResponse:
        request_id = current_request_id() or _request_id(request)
        payload = ErrorResponse(
            error=exc.error_code,
            message=redact_text(str(exc.message)),
            request_id=request_id,
            details=redact(exc.details),
        )
        headers = _response_headers(request)
        if isinstance(exc, RateLimitedError):
            headers["Retry-After"] = str(exc.retry_after_seconds)
        return JSONResponse(status_code=exc.status_code, content=jsonable_encoder(payload), headers=headers)

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
        request_id = _request_id(request)
        with request_context(request_id):
            _logger.error("unhandled HTTP request error")
        payload = ErrorResponse(
            error="internal_server_error",
            message="internal server error",
            request_id=request_id,
        )
        return JSONResponse(status_code=500, content=jsonable_encoder(payload), headers=_response_headers(request))

    # REL-05: liveness depends on nothing but the event loop answering.
    @app.get("/health/live", response_model=HealthResponse, tags=["health"])
    async def live() -> HealthResponse:
        return HealthResponse(status="ok", components={"service": "ok"})

    @app.get("/healthz", response_model=HealthResponse, tags=["health"], include_in_schema=False)
    async def healthz() -> HealthResponse:
        return HealthResponse(status="ok", components={"service": "ok"})

    # REL-05: async, and its probes run on their own thread with a deadline, so
    # timed-out synchronous handlers filling the worker pool cannot hang it.
    @app.get("/health/ready", response_model=HealthResponse, tags=["health"])
    async def ready(response: Response) -> HealthResponse:
        components = await readiness_probe.components()
        if components is None:
            resolved_container.metrics.increment("market_agent_readiness_probe_timeouts_total")
            response.status_code = 503
            return HealthResponse(status="degraded", components={"readiness_probe": "timeout"})
        status, code = readiness_status(components)
        response.status_code = code
        return HealthResponse(status=status, components=components)

    @app.get("/v1/prompt-releases/current", response_model=PromptReleaseResponse, tags=["prompts"])
    def current_prompt_release(_: Principal = Depends(require_scope("prompts:read"))) -> PromptReleaseResponse:
        return prompt_release_response(require_prompt_manager())

    @app.post("/v1/prompt-releases/{release_id}:activate", response_model=PromptReleaseActivationResponse, tags=["prompts"])
    def activate_prompt_release(request: Request, release_id: str,
                                principal: Principal = Depends(require_scope("prompts:admin"))) -> PromptReleaseActivationResponse:
        require_admin_capability(request, "prompt.activate", principal, release_id=release_id)
        manager = require_prompt_manager()
        activation = manager.activate(release_id)
        current = prompt_release_response(manager)
        return PromptReleaseActivationResponse(**current.model_dump(), action=activation.action,
                                               previous_release_id=activation.previous_release_id)

    def prompt_rollout_response(manager: Any) -> PromptRolloutResponse:
        state = manager.rollout.state()
        return PromptRolloutResponse(track=state.track, active=state.active, previous=state.previous,
                                     shadow=state.shadow, canary=state.canary,
                                     canary_fraction=state.canary_fraction)

    @app.get("/v1/prompt-releases/rollout", response_model=PromptRolloutResponse, tags=["prompts"])
    def prompt_rollout_state(_: Principal = Depends(require_scope("prompts:read"))) -> PromptRolloutResponse:
        return prompt_rollout_response(require_prompt_manager())

    @app.post("/v1/prompt-releases/{release_id}:shadow", response_model=PromptRolloutResponse, tags=["prompts"])
    def shadow_prompt_release(request: Request, release_id: str,
                              principal: Principal = Depends(require_scope("prompts:admin"))) -> PromptRolloutResponse:
        require_admin_capability(request, "prompt.shadow", principal, release_id=release_id)
        manager = require_prompt_manager()
        manager.begin_shadow(release_id)
        return prompt_rollout_response(manager)

    @app.post("/v1/prompt-releases/{release_id}:canary", response_model=PromptRolloutResponse, tags=["prompts"])
    def canary_prompt_release(request: Request, release_id: str, fraction: float,
                              principal: Principal = Depends(require_scope("prompts:admin"))) -> PromptRolloutResponse:
        require_admin_capability(request, "prompt.canary", principal, release_id=release_id, fraction=fraction)
        manager = require_prompt_manager()
        manager.begin_canary(release_id, fraction)
        return prompt_rollout_response(manager)

    @app.post("/v1/prompt-releases/{release_id}:abort", response_model=PromptRolloutResponse, tags=["prompts"])
    def abort_prompt_rollout(request: Request, release_id: str,
                             principal: Principal = Depends(require_scope("prompts:admin"))) -> PromptRolloutResponse:
        require_admin_capability(request, "prompt.abort", principal, release_id=release_id)
        manager = require_prompt_manager()
        manager.abort_rollout(release_id)
        return prompt_rollout_response(manager)

    @app.post("/v1/prompt-releases:rollback", response_model=PromptReleaseActivationResponse, tags=["prompts"])
    def rollback_prompt_release(request: Request,
                                principal: Principal = Depends(require_scope("prompts:admin"))) -> PromptReleaseActivationResponse:
        require_admin_capability(request, "prompt.rollback", principal)
        manager = require_prompt_manager()
        activation = manager.rollback_previous()
        current = prompt_release_response(manager)
        return PromptReleaseActivationResponse(**current.model_dump(), action=activation.action,
                                               previous_release_id=activation.previous_release_id)

    @app.post(
        "/v1/tasks/{task_name}",
        response_model=TaskAcceptedResponse,
        status_code=202,
        tags=["tasks"],
    )
    def submit_task(
        request: Request,
        task_name: str,
        body: TaskSubmissionRequest,
        idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
        principal: Principal = Depends(require_scope("tasks:write")),
    ) -> TaskAcceptedResponse:
        if task_name == "execute_harness_workflow":
            raise AuthorizationError(
                "execute_harness_workflow is an internal dispatcher task; use /v1/workflows"
            )
        idempotency_key = _resolve_idempotency_key(body.idempotency_key, idempotency_key_header)
        task_payload = dict(body.payload)
        if task_name == "generate_playbook":
            if not resolved_container.settings.legacy_playbook_api_enabled:
                raise DependencyUnavailableError(
                    "legacy generate_playbook API is disabled; use /v1/workflows"
                )
            task_payload["trace_id"] = get_request_trace(request).trace_id
        # OBS-05: the principal is the budget tenant; the queue carries it to the worker thread.
        with budget_ledger.tenant_scope(principal.name):
            submission = resolved_container.task_queue.submit(
                task_name,
                task_payload,
                idempotency_key=idempotency_key,
                request_id=get_request_trace(request).trace_id,
                tenant=principal.name,
            )
        return TaskAcceptedResponse(
            job_id=submission.job.job_id,
            status=submission.job.status,
            reused=submission.reused,
        )

    @app.post("/v1/workflows", response_model=WorkflowAcceptedResponse, status_code=202, tags=["workflows"])
    def create_workflow(
        request: Request,
        body: WorkflowSubmissionRequest,
        idempotency_key_header: str | None = Header(default=None, alias="Idempotency-Key"),
        principal: Principal = Depends(require_scope("workflows:write")),
    ) -> WorkflowAcceptedResponse:
        kernel = require_harness()
        require_harness_workflow()
        key = _resolve_idempotency_key(body.idempotency_key, idempotency_key_header)
        trace_id = get_request_trace(request).trace_id
        # A missing key deliberately means a distinct user request.  Never use
        # the request trace as implicit idempotency: upstream retries normally
        # receive a new trace identifier.
        run_id = (
            "wf-" + sha256(f"{resolved_container.settings.tenant_id}:{key}".encode("utf-8")).hexdigest()[:32]
            if key is not None
            else "wf-" + uuid.uuid4().hex
        )
        payload = body.payload
        if payload.tenant_id != resolved_container.settings.tenant_id:
            raise AuthorizationError("workflow tenant does not match the configured host scope")
        workflow_request = WorkflowRequest(
            workflow_id=run_id, trace_id=trace_id, user_query=payload.user_query,
            event_tape=tuple(payload.event_tape), trigger_reason=payload.trigger_reason,
            trigger_event=payload.trigger_event, recent_events=tuple(payload.recent_events or ()),
            trade_symbol_context=payload.trade_symbol_context, active_symbol=payload.active_symbol,
            has_live_position=payload.has_live_position,
            prefetched_passive_event_judge=payload.prefetched_passive_event_judge,
        )
        created = False
        try:
            handle = kernel.create(workflow_request)
            status = handle.run_state.value
            created = True
        except ExecutionRegistrationError as error:
            if str(error) != "run already exists":
                raise
            view = workflow_view(kernel, run_id)
            trace_id = view.trace_id
            status = view.run_state.value if view.run_state is not None else "created"
            workflow_request = WorkflowRequest.model_validate({
                **workflow_request.model_dump(mode="python"),
                "trace_id": trace_id,
            })
        try:
            with budget_ledger.tenant_scope(principal.name):
                submission = resolved_container.task_queue.submit(
                    "execute_harness_workflow",
                    workflow_request.model_dump(mode="json"),
                    idempotency_key=run_id,
                    request_id=trace_id,
                    tenant=principal.name,
                )
        except Exception:
            if created:
                # Do not leave an admitted run permanently stranded when the
                # durable dispatcher cannot accept it.
                kernel.cancel(run_id, "workflow_dispatch_unavailable")
            raise
        return WorkflowAcceptedResponse(
            run_id=run_id,
            trace_id=trace_id,
            status=status,
            status_url=f"/v1/workflows/{run_id}",
            job_id=submission.job.job_id,
            job_status_url=f"/v1/tasks/{submission.job.job_id}",
        )

    @app.get("/v1/workflows/{run_id}", response_model=WorkflowStatusResponse, tags=["workflows"])
    def get_workflow(run_id: str, _: Principal = Depends(require_scope("workflows:read"))) -> WorkflowStatusResponse:
        view = workflow_view(require_harness(), run_id)
        job = resolved_container.task_queue.get_job_by_idempotency_key(run_id)
        return workflow_status(view, job)

    @app.post("/v1/workflows/{run_id}:cancel", response_model=WorkflowStatusResponse, tags=["workflows"])
    def cancel_workflow(request: Request, run_id: str,
                        principal: Principal = Depends(require_scope("workflows:admin"))) -> WorkflowStatusResponse:
        require_admin_capability(request, "workflow.cancel", principal)
        kernel = require_harness()
        resolved_container.cancellation_registry.cancel(run_id)
        kernel.cancel(run_id, "api_cancellation")
        view = workflow_view(kernel, run_id)
        job = resolved_container.task_queue.get_job_by_idempotency_key(run_id)
        return workflow_status(view, job)

    @app.get("/v1/workflows/{run_id}/events", response_model=WorkflowEventListResponse, tags=["workflows"])
    def get_workflow_events(run_id: str, after_sequence: int = Query(default=0, ge=0),
                            limit: int = Query(default=100, ge=1, le=500),
                            _: Principal = Depends(require_scope("workflows:read"))) -> WorkflowEventListResponse:
        kernel = require_harness()
        # Establish existence through the authoritative projection first; a
        # direct empty event-store read cannot distinguish an unknown run.
        workflow_view(kernel, run_id)
        events = kernel.event_store.load(run_id)
        selected = [event for event in events if event.sequence > after_sequence]
        page = selected[:limit]
        return WorkflowEventListResponse(items=[WorkflowEventResponse(
            sequence=event.sequence, event_type=event.event_type,
            state_revision=event.state_revision, payload=redact(dict(event.payload)),
        ) for event in page], next_cursor=page[-1].sequence if page else after_sequence,
            has_more=len(selected) > len(page))

    @app.get("/v1/tasks/{job_id}", response_model=TaskStatusResponse, tags=["tasks"])
    def get_task(job_id: str, _: Principal = Depends(require_scope("tasks:read"))) -> TaskStatusResponse:
        return _task_response(resolved_container.task_queue.get_job(job_id))

    @app.get("/v1/tasks/{job_id}/events", response_model=TaskEventListResponse, tags=["tasks"])
    def get_task_events(
        job_id: str,
        limit: int = Query(default=100, ge=1, le=1000),
        _: Principal = Depends(require_scope("tasks:read")),
    ) -> TaskEventListResponse:
        events = resolved_container.task_queue.list_events(job_id, limit=limit)
        return TaskEventListResponse(
            items=[
                TaskEventResponse(
                    event_id=event.event_id,
                    job_id=event.job_id,
                    event_type=event.event_type,
                    payload=redact(event.payload),
                    created_at=event.created_at,
                )
                for event in events
            ]
        )

    @app.get("/metrics", response_class=PlainTextResponse, tags=["operations"])
    def metrics(_: Principal = Depends(require_scope("metrics:read"))) -> PlainTextResponse:
        resolved_container.readiness()
        return PlainTextResponse(resolved_container.metrics.render_prometheus() + resolved_container.observability.metrics.render_prometheus(),
                                 media_type="text/plain; version=0.0.4")

    @app.get("/v1/traces/{trace_id}", response_model=TraceQueryResponse, tags=["operations"])
    def get_trace(trace_id: TraceId, after_sequence: int = Query(default=0, ge=0),
                  limit: int = Query(default=100, ge=1, le=500),
                  _: Principal = Depends(require_scope("traces:read"))) -> TraceQueryResponse:
        try:
            page = resolved_container.observability.query(trace_id, after_sequence=after_sequence, limit=limit)
        except Exception:
            raise DependencyUnavailableError("trace query storage is unavailable") from None
        return TraceQueryResponse(trace_id=trace_id,
            items=[TraceEventResponse(sequence=item.sequence, event=item.event) for item in page.items],
            next_cursor=page.next_cursor, oldest_available_sequence=page.oldest_available_sequence,
            has_more=page.has_more, truncated=page.truncated)

    # -- AGT-04 approvals of exceptional governed-workflow intents ------------
    def require_approvals() -> Any:
        gateway = getattr(resolved_container, "approval_gateway", None)
        if gateway is None:
            from market_agent.approvals import default_approval_gateway

            try:
                gateway = default_approval_gateway()
            except Exception:
                raise DependencyUnavailableError("approval store configuration is invalid") from None
        if gateway is None:
            raise DependencyUnavailableError("approval store is not configured")
        # The server-side market price for the approval re-check (the container
        # wires the Hyperliquid snapshot); a gateway's own source wins.
        source = getattr(resolved_container, "approval_price_source", None)
        if source is not None:
            from market_agent.approvals import with_price_source

            gateway = with_price_source(gateway, source)
        return gateway

    def approval_call(action: Any) -> dict[str, Any]:
        from market_agent.approvals import ApprovalError, ApprovalNotFound, ApprovalRecheckFailed

        try:
            return action()
        except ApprovalNotFound:
            raise NotFoundError("approval request was not found") from None
        except ApprovalRecheckFailed as error:
            raise ConflictError(f"approval refused: {error.code}",
                                {"reason": error.code, "reasons": list(error.reasons)}) from None
        except ApprovalError as error:
            raise ConflictError(f"approval refused: {error.code}", {"reason": error.code}) from None

    def approval_body(raw: Any) -> dict[str, Any]:
        if not isinstance(raw, dict) or set(raw) - {"note", "market_price", "market_as_of"}:
            raise ValidationError("approval body accepts only note, market_price and market_as_of")
        note = raw.get("note", "")
        if not isinstance(note, str) or len(note) > 500:
            raise ValidationError("approval note must be a string of at most 500 characters")
        return raw

    def approval_nonce_id(request: Request) -> str | None:
        """A stable id of the single-use admin nonce for the journal (a digest, not the nonce)."""

        nonce = request.headers.get("X-Admin-Nonce", "")
        return "nonce-" + sha256(nonce.encode("utf-8")).hexdigest()[:24] if nonce else None

    @app.get("/v1/approvals", tags=["approvals"])
    def list_approvals(status: str = Query(default="pending", pattern="^(pending|approved|rejected|expired|cancelled|all)$"),
                       limit: int = Query(default=100, ge=1, le=500),
                       _: Principal = Depends(require_scope("workflows:read"))) -> dict[str, Any]:
        gateway = require_approvals()
        gateway.expire_due()
        items = gateway.store.list(status=None if status == "all" else status, limit=limit)
        return {"items": [redact(item.public()) for item in items]}

    @app.get("/v1/approvals/{approval_id}", tags=["approvals"])
    def get_approval(approval_id: str, _: Principal = Depends(require_scope("workflows:read"))) -> dict[str, Any]:
        gateway = require_approvals()
        return approval_call(lambda: redact(gateway.get(approval_id).public()))

    @app.post("/v1/approvals/{approval_id}:approve", tags=["approvals"])
    async def approve_approval(request: Request, approval_id: str,
                               principal: Principal = Depends(require_scope("workflows:admin"))) -> dict[str, Any]:
        from market_agent.approvals import MarketQuote

        require_admin_capability(request, "approval.approve", principal)
        try:
            body = approval_body(await request.json() if await request.body() else {})
        except ValueError:
            raise ValidationError("approval body must be a JSON object") from None
        gateway = require_approvals()
        # A price in the body is a development/test convenience only: the
        # gateway re-checks against its server-side price source and ignores
        # a client price whenever one is configured and always in strict mode.
        strict = strict_environment(resolved_container.settings.environment)
        quote = None
        if "market_price" in body or "market_as_of" in body:
            try:
                as_of = body.get("market_as_of")
                as_of_epoch = (float(as_of) if isinstance(as_of, (int, float)) and not isinstance(as_of, bool)
                               else datetime.fromisoformat(str(as_of).replace("Z", "+00:00")).timestamp())
                quote = MarketQuote(price=float(body["market_price"]), as_of=as_of_epoch)
            except (KeyError, TypeError, ValueError):
                raise ValidationError("market_price and market_as_of must be a positive price and a timestamp") from None
        trace_id = get_request_trace(request).trace_id
        nonce_id = approval_nonce_id(request)

        def decide() -> dict[str, Any]:
            with budget_ledger.tenant_scope(principal.name):
                outcome = gateway.approve(approval_id, principal=principal.name, quote=quote,
                                          note=body.get("note", ""), nonce_id=nonce_id, strict=strict,
                                          tenant=principal.name)
            security.audit.write("approval_approved", principal=principal.name, action="approval.approve",
                                 trace_id=trace_id)
            return redact(outcome.record.public())

        return approval_call(decide)

    @app.post("/v1/approvals/{approval_id}:reject", tags=["approvals"])
    async def reject_approval(request: Request, approval_id: str,
                              principal: Principal = Depends(require_scope("workflows:admin"))) -> dict[str, Any]:
        require_admin_capability(request, "approval.reject", principal)
        try:
            body = approval_body(await request.json() if await request.body() else {})
        except ValueError:
            raise ValidationError("approval body must be a JSON object") from None
        gateway = require_approvals()
        trace_id = get_request_trace(request).trace_id
        nonce_id = approval_nonce_id(request)

        def decide() -> dict[str, Any]:
            record = gateway.reject(approval_id, principal=principal.name, note=body.get("note", ""),
                                    nonce_id=nonce_id)
            security.audit.write("approval_rejected", principal=principal.name, action="approval.reject",
                                 trace_id=trace_id)
            return redact(record.public())

        return approval_call(decide)

    # Outermost: refuse oversized bodies before any route or dependency runs.
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=int(getattr(resolved_container.settings, "api_max_body_bytes", 1048576)))
    return app
