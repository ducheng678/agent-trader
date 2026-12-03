from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from market_agent.calibration import extract_raw_confidence_value, get_trigger_confidence_calibration
from market_agent.constants import (
    CONDITION_TYPES,
    DEFAULT_DIAGNOSTIC_INSTRUMENT_UNIVERSE,
    ENTRY_ACTION_VALUES,
    MANAGEMENT_QUERY_OMIT_MARKET_SPEC_FIELDS,
    PM_SCENARIO_REQUERY_LOCK_REASONS,
    SEARCH_MODES,
)
from market_agent.events import _iter_jsonl_lines_reverse, parse_utc_iso, strip_item_id_for_llm
from market_agent.logging_utils import print_line
from market_agent.models import (
    Condition,
    EntryPlan,
    EntryScenario,
    ExecuteWhenAll,
    ManagementDecision,
    ObserveWhenAll,
    StrategyDecision,
    _coerce_observe_when_all,
)
from market_agent.openai_usage import (
    _response_attr,
    analyze_web_search_calls,
    count_web_search_tool_calls,
    estimate_openai_usage_cost,
    extract_response_usage,
    extract_web_search_call_details,
    merge_usage_costs,
    merge_usage_dicts,
    normalize_image_input_context,
    sanitize_response_input_messages,
)
from market_agent.playbook import GenericPlaybook
from market_agent.presentation import normalize_entry_price
from market_agent.runtime_views import (
    build_effective_target_position,
    build_empty_strategy_decision,
    build_playbook_execution_view,
)
from market_agent.schemas import (
    HELPER_MARKET_NEWS_CONTEXT_SCHEMA,
    PASSIVE_EVENT_JUDGE_SCHEMA,
    PASSIVE_TECHNICAL_PRICING_SCHEMA,
    PLAYBOOK_SCHEMA,
)
from market_agent.symbols import (
    build_default_query,
    canonicalize_execution_symbol,
    normalize_candidate_key,
    parse_symbol_universe,
)
from market_agent.utils import safe_float
from market_agent.ops import budget_ledger, rate_limit, tracing, trader_metrics
from market_agent.ops.replay import capture as replay_capture



def _response_cost_usd(model: str, response: Any) -> float:
    """Estimated USD cost of one response, including web-search tool calls.

    Uses the same estimator as the per-decision cost reports so the daily
    budget metric and alert agree with them.
    """
    return budget_ledger.response_cost_usd(model, response)


# --------------------------------------------------------------------------- REL-03
#
# Live-path model resilience. Every provider call of the legacy engine goes
# through ``_responses_create_with_retry``:
#
# * an error taxonomy (``classify_provider_error``) decides whether an attempt
#   may be retried: transient errors (timeout, connection, 429, 408, 409, 5xx,
#   and failed responses / stream errors whose provider code is
#   ``server_error``, ``rate_limit_exceeded`` or a timeout)
#   retry with full-jitter exponential backoff that honours ``Retry-After``;
#   persistent errors (authentication, permission, unknown model, other 4xx,
#   unknown exception types) and logic errors (schema, validation, parse)
#   are never retried at the transport level;
# * a circuit breaker per model (``LiveProviderBreaker``) opens after
#   consecutive transient failures and refuses calls until a cool-down probe
#   succeeds, so a timeout storm costs ``threshold`` attempts, not
#   ``attempts x calls``;
# * a fallback chain to a cheaper model serves NON-decision phases only
#   (``OPENAI_FALLBACK_PHASES``, default ``market_news_context``). The decision
#   phases (``DECISION_PHASES``) are never downgraded: with the breaker open
#   they raise, the main loop drops the decision, so no new entry is made while
#   the risk session (stops, take-profits, exits) keeps running.


TRANSIENT = "transient"
PERSISTENT = "persistent"
LOGIC = "logic"
CIRCUIT_OPEN = "circuit_open"
# OBS-05: a budget scope refused the call before it was sent (never retried,
# never served by a fallback model).
BUDGET = "budget"

# Phases whose output is (part of) the trading decision: the playbook itself,
# passive pricing, and the passive judge whose confidence gates a trade. They
# are never served by a fallback model, whatever OPENAI_FALLBACK_PHASES says.
DECISION_PHASES = frozenset({"playbook", "passive_technical_pricing", "passive_event_judge"})
DEFAULT_FALLBACK_PHASES = frozenset({"market_news_context"})
# AGT-10: the model ID comes from config/model_policy.json (live.fallback_model).
DEFAULT_FALLBACK_MODEL = __import__("market_agent.providers.policy", fromlist=["model_policy"]).model_policy().live_fallback_model
_MAX_RETRY_AFTER_SECONDS = 120.0


class LLMCallError(RuntimeError):
    """A provider call failed for good. ``error_class`` is the taxonomy class of the last error."""

    def __init__(self, message: str, *, error_class: str, reason: str, phase: str, model: str) -> None:
        super().__init__(message)
        self.error_class = error_class
        self.reason = reason
        self.phase = phase
        self.model = model


class ProviderCircuitOpenError(LLMCallError):
    """The breaker for this model is open; the call was not sent."""


class LLMBudgetExceededError(LLMCallError):
    """A budget scope (request, tenant, daily, global) refused the call; it was not sent (OBS-05)."""

    def __init__(self, message: str, *, scope: str, phase: str, model: str) -> None:
        super().__init__(message, error_class=BUDGET, reason=f"budget_{scope}", phase=phase, model=model)
        self.scope = scope


def _status_code(exc: BaseException) -> Optional[int]:
    for candidate in (
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(exc, "http_status", None),
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool) and 100 <= candidate <= 599:
            return candidate
    return None


def _retry_after_seconds(exc: BaseException) -> Optional[float]:
    """``Retry-After`` from the error (attribute or response header), in seconds."""
    direct = getattr(exc, "retry_after", None)
    if isinstance(direct, (int, float)) and not isinstance(direct, bool) and direct >= 0:
        return float(direct)
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None
    try:
        millis = headers.get("retry-after-ms")
        if millis is not None:
            return max(0.0, float(millis) / 1000.0)
        raw = headers.get("retry-after")
    except Exception:
        return None
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        pass
    try:
        from email.utils import parsedate_to_datetime

        return max(0.0, parsedate_to_datetime(str(raw)).timestamp() - time.time())
    except Exception:
        return None


# Provider error codes (``response.error.code`` of a failed Responses-API
# response, ``code`` of a status-less ``openai.APIError`` from a stream error
# event) that name a transient condition. Every other code is persistent.
_TRANSIENT_CODE_REASONS = {
    "server_error": "server_error",
    "internal_error": "server_error",
    "internal_server_error": "server_error",
    "server_overloaded": "server_error",
    "overloaded": "server_error",
    "service_unavailable": "server_error",
    "bad_gateway": "server_error",
    "rate_limit_exceeded": "rate_limit",
    "rate_limit": "rate_limit",
    "rate_limited": "rate_limit",
    "too_many_requests": "rate_limit",
}


def classify_provider_code(code: str) -> Tuple[str, str]:
    """``(error_class, reason)`` for a provider error code."""
    normalized = str(code or "").strip().lower()
    if normalized in _TRANSIENT_CODE_REASONS:
        return TRANSIENT, _TRANSIENT_CODE_REASONS[normalized]
    if "timeout" in normalized or "timed_out" in normalized:
        return TRANSIENT, "timeout"
    if normalized in {"insufficient_quota", "billing_hard_limit_reached"}:
        return PERSISTENT, "quota"
    return PERSISTENT, "provider_error"


def _provider_error_code(exc: BaseException) -> Optional[str]:
    """The provider error code carried by ``exc``, if any.

    ``ProviderResponseError.provider_error_code`` (the LangChain runtime's typed
    failed response); a ``ValueError`` wrapping a ``ResponseError``/dict with a
    code, as ``langchain_openai`` raises it; ``code`` of an ``openai.APIError``.
    """
    direct = getattr(exc, "provider_error_code", None)
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    if isinstance(exc, ValueError) and len(exc.args) == 1:
        from market_agent.langchain_runtime import provider_error_fields

        fields = provider_error_fields(exc.args[0])
        if fields is not None:
            return fields[0]
    if "APIError" in {klass.__name__ for klass in type(exc).__mro__}:
        code = getattr(exc, "code", None)
        if isinstance(code, str) and code.strip():
            return code.strip()
    return None


# Anthropic error types (``error.type`` of an error body) of a failure without
# an HTTP status (a stream ``error`` event): transient ones and the reason.
_ANTHROPIC_TRANSIENT_TYPES = {
    "overloaded_error": "server_error",
    "api_error": "server_error",
    "rate_limit_error": "rate_limit",
    "timeout_error": "timeout",
}
# ``error.details.error_code`` of an Anthropic 429 that no retry can clear.
_ANTHROPIC_QUOTA_CODES = frozenset({"enforced_spend_limit_reached"})


def _anthropic_error_fields(exc: BaseException) -> Tuple[str, str]:
    """``(error.type, error.details.error_code)`` of an ``anthropic`` SDK error, else ``("", "")``."""
    if not any(klass.__module__.split(".")[0] == "anthropic" for klass in type(exc).__mro__):
        return "", ""
    error_type = getattr(exc, "type", None)
    error_code = getattr(exc, "error_code", None)
    body = getattr(exc, "body", None)
    inner = body.get("error") if isinstance(body, dict) and isinstance(body.get("error"), dict) else body
    if isinstance(inner, dict):
        if not isinstance(error_type, str):
            error_type = inner.get("type")
        details = inner.get("details")
        if not isinstance(error_code, str) and isinstance(details, dict):
            error_code = details.get("error_code")
    return (error_type if isinstance(error_type, str) else "", error_code if isinstance(error_code, str) else "")


def classify_provider_error(exc: BaseException) -> Tuple[str, str, Optional[float]]:
    """``(error_class, reason, retry_after_seconds)`` for one failed provider attempt.

    Duck-typed on status codes, provider error codes and class names, so it
    works for the OpenAI SDK, the Anthropic SDK, httpx and LangChain wrappers
    without importing them. Anthropic: ``RateLimitError`` (429) is transient
    with its ``retry-after`` unless the 429 is the spend cap
    (``enforced_spend_limit_reached``: persistent quota); 5xx and 529
    ``OverloadedError`` are transient; ``APIConnectionError`` and
    ``APITimeoutError`` are transient; 400/401/403/404 are persistent.
    A Claude answer that cannot be used (refusal, truncation, schema
    violation: :class:`market_agent.claude_runtime.ClaudeOutputError`) is a
    logic failure named by its ``logic_reason``.
    """
    import concurrent.futures
    import socket

    if isinstance(exc, ProviderCircuitOpenError):
        return CIRCUIT_OPEN, "circuit_open", None
    logic_reason = getattr(exc, "logic_reason", None)
    if isinstance(exc, ValueError) and isinstance(logic_reason, str) and logic_reason:
        return LOGIC, logic_reason, None
    names = {klass.__name__ for klass in type(exc).__mro__}
    retry_after = _retry_after_seconds(exc)
    status = _status_code(exc)
    anthropic_type, anthropic_code = _anthropic_error_fields(exc)
    if anthropic_code in _ANTHROPIC_QUOTA_CODES:
        return PERSISTENT, "quota", None  # monthly spend cap: retrying cannot help
    if status is None and anthropic_type and "APIConnectionError" not in names:
        if anthropic_type in _ANTHROPIC_TRANSIENT_TYPES:
            return TRANSIENT, _ANTHROPIC_TRANSIENT_TYPES[anthropic_type], retry_after
        return PERSISTENT, "provider_error", None
    if "APIResponseValidationError" in names:
        # The SDK could not parse a response it received: not a transport fault.
        return LOGIC, "validation", None
    code = _provider_error_code(exc) if status is None else None
    if code is not None:
        error_class, reason = classify_provider_code(code)
        return error_class, reason, retry_after if error_class == TRANSIENT else None
    if status is not None:
        if status == 429:
            if classify_provider_code(_provider_error_code(exc) or "")[1] == "quota":
                return PERSISTENT, "quota", None  # out of credit: retrying cannot help
            return TRANSIENT, "rate_limit", retry_after
        if status == 408:
            return TRANSIENT, "timeout", retry_after
        if status == 409 or 500 <= status <= 599:
            return TRANSIENT, "server_error", retry_after
        if status in {401, 403}:
            return PERSISTENT, "auth", None
        if status == 404:
            return PERSISTENT, "invalid_model", None
        if 400 <= status <= 499:
            return PERSISTENT, "client_error", None
    if names & {"AuthenticationError", "PermissionDeniedError"}:
        return PERSISTENT, "auth", None
    if "NotFoundError" in names:
        return PERSISTENT, "invalid_model", None
    if "RateLimitError" in names:
        return TRANSIENT, "rate_limit", retry_after
    if "InternalServerError" in names:
        return TRANSIENT, "server_error", retry_after
    if isinstance(exc, (TimeoutError, socket.timeout, concurrent.futures.TimeoutError)) or any(
        "Timeout" in name for name in names
    ):
        return TRANSIENT, "timeout", retry_after
    if isinstance(exc, ConnectionError) or names & {
        "APIConnectionError", "ConnectError", "RemoteProtocolError", "ReadError", "NetworkError",
    }:
        return TRANSIENT, "connection", retry_after
    if names & {"BadRequestError", "UnprocessableEntityError"}:
        return PERSISTENT, "client_error", None
    if "APIError" in names and status is None:
        # A status-less ``openai.APIError`` without a code is a stream error
        # event: the server failed mid-response.
        return TRANSIENT, "server_error", retry_after
    if isinstance(exc, (ValueError, TypeError, KeyError)) or "ValidationError" in names:
        return LOGIC, "validation", None
    return PERSISTENT, "unclassified", None


class LiveProviderBreaker:
    """Thread-safe per-model circuit breaker for the live engine's provider calls.

    Wraps the governed workflow's :class:`CircuitBreaker` (consecutive-failure
    threshold, cool-down, one half-open probe) behind a lock: the passive
    judge prefetch calls the provider from worker threads.
    """

    def __init__(self, *, failure_threshold: int = 5, cooldown_seconds: float = 60.0,
                 clock: Any = time.monotonic) -> None:
        import threading

        from market_agent.workflow_circuit_breaker import CircuitBreaker

        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._breaker = CircuitBreaker(failure_threshold=self.failure_threshold, cooldown=self.cooldown_seconds)
        self._lock = threading.Lock()
        self._clock = clock
        self._status: Dict[str, str] = {}
        self._failures: Dict[str, int] = {}
        self.opened: Dict[str, int] = {}

    def acquire(self, model: str) -> str:
        """``allow``, ``probe`` or ``reject``."""
        key = model or "unknown"
        with self._lock:
            kind = self._breaker.acquire(key, "live", self._clock()).kind
            if kind == "probe":
                self._status[key] = "half_open"
            return kind

    def record(self, model: str, success: bool) -> bool:
        """Record one attempt; True when this failure opened the circuit."""
        key = model or "unknown"
        with self._lock:
            self._breaker.record(key, "live", success, self._clock())
            before = self._status.get(key, "closed")
            if success:
                self._status[key] = "closed"
                self._failures[key] = 0
                return False
            self._failures[key] = self._failures.get(key, 0) + 1
            if before == "half_open" or self._failures[key] >= self.failure_threshold:
                self._status[key] = "open"
                if before != "open":
                    self.opened[key] = self.opened.get(key, 0) + 1
                    return True
            return False

    def state(self, model: str) -> str:
        with self._lock:
            return self._status.get(model or "unknown", "closed")


def full_jitter_delay(attempt: int, *, base: float, cap: float, retry_after: Optional[float], uniform: Any) -> float:
    """Full-jitter backoff ``U(0, min(cap, base * 2**(attempt-1)))``, but never below ``Retry-After``."""
    ceiling = max(0.0, min(cap, base * (2 ** max(0, attempt - 1))))
    delay = float(uniform(0.0, ceiling)) if ceiling > 0 else 0.0
    if retry_after is not None:
        delay = max(delay, min(float(retry_after), _MAX_RETRY_AFTER_SECONDS))
    return delay


class ToolCallingMixin:
    def _live_provider_breaker(self) -> LiveProviderBreaker:
        breaker = getattr(self, "provider_breaker", None)
        if breaker is None:
            breaker = LiveProviderBreaker(
                failure_threshold=int(getattr(self, "openai_breaker_failure_threshold", 5) or 5),
                cooldown_seconds=float(getattr(self, "openai_breaker_cooldown_seconds", 60.0) or 0.0),
            )
            self.provider_breaker = breaker
        return breaker

    def _fallback_model_for(self, phase: str, primary_model: str) -> str:
        """The cheaper model that may serve ``phase``, or "" (always "" for a decision phase)."""
        if phase in DECISION_PHASES:
            return ""
        phases = getattr(self, "openai_fallback_phases", None)
        allowed = DEFAULT_FALLBACK_PHASES if phases is None else frozenset(phases)
        if phase not in allowed:
            return ""
        model = str(getattr(self, "openai_fallback_model", DEFAULT_FALLBACK_MODEL) or "").strip()
        if not model or model == primary_model:
            return ""
        return model

    def _responses_create_with_retry(self, *, phase: str, timeout_seconds: Optional[float] = None, **create_kwargs) -> Any:
        request_kwargs = dict(create_kwargs)
        if not request_kwargs.get("prompt_cache_key"):
            prompt_cache_key = self._build_prompt_cache_key(phase=phase, create_kwargs=request_kwargs)
            if prompt_cache_key:
                request_kwargs["prompt_cache_key"] = prompt_cache_key
        model_label = str(request_kwargs.get("model", "") or "unknown")
        try:
            return self._provider_call_with_retry(
                phase=phase, timeout_seconds=timeout_seconds, request_kwargs=request_kwargs, model_label=model_label
            )
        except LLMCallError as primary_error:
            if primary_error.error_class not in {TRANSIENT, CIRCUIT_OPEN} and primary_error.reason != "invalid_model":
                raise
            fallback_model = self._fallback_model_for(phase, model_label)
            if not fallback_model:
                raise
            reason = primary_error.reason
            print_line(
                f"[openai_call_fallback] phase={phase} primary={model_label} fallback={fallback_model} reason={reason}"
            )
            response = self._provider_call_with_retry(
                phase=phase,
                timeout_seconds=timeout_seconds,
                request_kwargs={**request_kwargs, "model": fallback_model},
                model_label=fallback_model,
                fallback_reason=reason,
            )
            fallbacks = getattr(self, "last_fallbacks", None)
            if not isinstance(fallbacks, dict):
                fallbacks = {}
                self.last_fallbacks = fallbacks
            fallbacks[phase] = {"primary_model": model_label, "fallback_model": fallback_model, "reason": reason}
            return response

    def _provider_call_with_retry(
        self,
        *,
        phase: str,
        timeout_seconds: Optional[float],
        request_kwargs: Dict[str, Any],
        model_label: str,
        fallback_reason: Optional[str] = None,
    ) -> Any:
        max_attempts = max(1, int(getattr(self, "openai_max_attempts", 3) or 3))
        timeout_seconds = max(1.0, float(timeout_seconds if timeout_seconds is not None else 180.0))
        base_delay = max(0.0, float(getattr(self, "openai_retry_delay_seconds", 0.0) or 0.0))
        max_delay = max(base_delay, float(getattr(self, "openai_retry_max_delay_seconds", 30.0) or 0.0))
        uniform = getattr(getattr(self, "retry_random", None), "uniform", None)
        if uniform is None:
            import random as _random

            uniform = _random.uniform
        sleep = getattr(self, "retry_sleep", None) or time.sleep
        breaker = self._live_provider_breaker()
        # The live runtime's provider (openai, or anthropic for the Claude runtime) labels
        # the model.call span and selects the REL-07 rate-limit buckets.
        provider = str(getattr(self.client, "provider_name", "") or "openai")
        quiet_success_log = phase in {"passive_event_judge"}
        call_started = time.monotonic()
        last_class, last_reason, last_message = PERSISTENT, "no_attempt", ""
        for attempt in range(1, max_attempts + 1):
            try:
                request_budget = budget_ledger.admit_live_call(
                    phase=phase, model=model_label, request_kwargs=request_kwargs
                )
            except budget_ledger.BudgetExhaustedError as exc:
                print_line(
                    f"[openai_call_refused] phase={phase} model={model_label} reason=budget_{exc.scope} detail={exc}"
                )
                trader_metrics.record_llm_call(
                    model_label, "refused", agent=phase, duration_seconds=time.monotonic() - call_started
                )
                raise LLMBudgetExceededError(
                    f"OpenAI {phase} refused: {exc.scope} budget exhausted ({exc})",
                    scope=exc.scope, phase=phase, model=model_label,
                ) from exc
            admission = breaker.acquire(model_label)
            if admission == "reject":
                print_line(f"[openai_call_refused] phase={phase} model={model_label} reason=circuit_open")
                trader_metrics.record_llm_call(
                    model_label, "refused", agent=phase, duration_seconds=time.monotonic() - call_started
                )
                detail = f" after {last_class}/{last_reason}: {last_message}" if last_message else ""
                raise ProviderCircuitOpenError(
                    f"OpenAI {phase} refused: circuit open for model {model_label}{detail}",
                    error_class=CIRCUIT_OPEN, reason="circuit_open", phase=phase, model=model_label,
                )
            if not quiet_success_log:
                print_line(f"[openai_call_start] phase={phase} attempt={attempt}/{max_attempts}")
            # OBS-02: one model.call span per attempt, in the bound event's trace.
            call_trace = contextlib.ExitStack()
            call_span = call_trace.enter_context(
                tracing.model_call_span(provider=provider, model=model_label, phase=phase, attempt=attempt,
                                        **{"market_agent.fallback_reason": fallback_reason})
            )
            try:
                def invoke_once():
                    if hasattr(self.client, "create"):
                        return self.client.create(timeout=timeout_seconds, **request_kwargs)
                    return self.client.responses.create(timeout=timeout_seconds, **request_kwargs)

                workflow = getattr(self, "llm_workflow", None)
                # REL-07: requests/tokens-per-minute buckets and the concurrency cap for this
                # model; an empty bucket waits a bounded time, then raises a retryable 429.
                with rate_limit.model_call(
                    provider, model_label, tokens=sum(budget_ledger.estimate_request_tokens(request_kwargs)),
                ):
                    response = workflow.run_single(invoke_once) if workflow is not None else invoke_once()
            except Exception as exc:
                error_class, reason, retry_after = classify_provider_error(exc)
                message = f"{type(exc).__name__}: {exc}".strip()
                last_class, last_reason, last_message = error_class, reason, message
                call_span.record_error(exc).set_outcome(
                    "rate_limited" if reason == "rate_limit" else ("timeout" if reason == "timeout" else "error"),
                    **{"market_agent.error_class": error_class, "market_agent.error_reason": reason},
                )
                call_trace.close()
                if error_class == TRANSIENT:
                    if breaker.record(model_label, False):
                        print_line(
                            f"[openai_breaker_open] phase={phase} model={model_label} reason={reason} "
                            f"threshold={breaker.failure_threshold} cooldown={breaker.cooldown_seconds:.0f}s"
                        )
                elif admission == "probe":
                    # A non-transient answer still proves the provider is reachable.
                    breaker.record(model_label, True)
                if error_class == TRANSIENT and attempt < max_attempts and breaker.state(model_label) != "open":
                    retry_in_seconds = full_jitter_delay(
                        attempt, base=base_delay, cap=max_delay, retry_after=retry_after, uniform=uniform
                    )
                    print_line(
                        f"[openai_call_retry] phase={phase} attempt={attempt}/{max_attempts} class={error_class} "
                        f"reason={reason} error={message} retry_in={retry_in_seconds:.1f}s"
                    )
                    if retry_in_seconds > 0:
                        sleep(retry_in_seconds)
                    continue
                print_line(
                    f"[openai_call_failed] phase={phase} attempt={attempt}/{max_attempts} class={error_class} "
                    f"reason={reason} error={message}"
                )
                trader_metrics.record_llm_call(
                    model_label,
                    "timeout" if reason == "timeout" else "error",
                    agent=phase,
                    duration_seconds=time.monotonic() - call_started,
                )
                raise LLMCallError(
                    f"OpenAI {phase} failed after {attempt} attempts ({error_class}/{reason}): {message}",
                    error_class=error_class, reason=reason, phase=phase, model=model_label,
                ) from exc
            breaker.record(model_label, True)
            if not quiet_success_log:
                print_line(f"[openai_call_done] phase={phase} attempt={attempt}/{max_attempts}")
            try:
                cost_usd = budget_ledger.charge_live_call(
                    request_budget, phase=phase, model=model_label, response=response
                )
                if call_span.recording:
                    try:
                        call_span.record_usage(extract_response_usage(response), cost_usd=cost_usd)
                        tracing.record_tool_calls(response, phase=phase)
                    except Exception:  # tracing never fails a served call
                        pass
                    call_span.set_outcome("success")
            finally:
                call_trace.close()
            trader_metrics.record_llm_call(
                model_label, "success", cost_usd,
                agent=phase, duration_seconds=time.monotonic() - call_started,
                fallback_reason=fallback_reason,
            )
            replay_capture.record_legacy_model_call(phase=phase, request_kwargs=request_kwargs, response=response,
                                                    provider=provider)
            return response
        raise LLMCallError(
            f"OpenAI {phase} failed before any attempt completed",
            error_class=last_class, reason=last_reason, phase=phase, model=model_label,
        )
