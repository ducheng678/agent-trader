"""OpenTelemetry tracing export (OBS-02).

One span per model call, tool call, risk decision and order, all in the trace
of the event that caused them: the span's OpenTelemetry trace ID is the
OBS-01 trace ID (:func:`market_agent.ops.structured_logging.get_trace_id`),
so the watcher event, every agent's model calls, the risk guard's decision and
the order share one trace in the backend even when they run in different
processes. A 32-hex trace ID is used as is; any other value is hashed to one
(the original is kept in ``market_agent.trace_id``). Spans with no live parent
hang under a deterministic virtual root derived from the trace ID.

**Off by default.** Export starts only when ``OTEL_TRACES_EXPORTER`` names an
exporter (``otlp`` or ``console``) or an OTLP endpoint is set
(``OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`` / ``OTEL_EXPORTER_OTLP_ENDPOINT``);
``OTEL_SDK_DISABLED=true`` or ``OTEL_TRACES_EXPORTER=none`` keeps it off. The
OTLP exporter is OTLP/HTTP (protobuf) and reads the standard ``OTEL_EXPORTER_OTLP_*``
variables itself (headers, timeout, certificate). ``OTEL_SERVICE_NAME``
names the service (default: the structured-logging service name). Spans are
exported in batches off the calling thread.

Without the SDK, or with export off, every helper is a no-op context manager
that costs one flag check.

**Redaction.** Every attribute passes through the OBS-01 redaction: a
credential-like key (``api_key``, ``authorization``, ``private_key``...) is
replaced, and strings that look like private keys, bearer tokens or provider
keys are masked. Order spans carry symbol, side, reduce_only, cloid, lane and
result only; never a key, signature or wallet.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from typing import Any, Mapping, Optional

from market_agent.ops import structured_logging

_logger = logging.getLogger("market_agent.ops.tracing")

TRACER_NAME = "market_agent"
_HEX32 = re.compile(r"^[0-9a-f]{32}$")
_MAX_ATTRIBUTE_CHARS = 1024


# --------------------------------------------------------------------------- span handle


class SpanHandle:
    """What a ``with`` block gets: set attributes and the outcome on the span."""

    __slots__ = ("_span", "outcome")

    def __init__(self, span: Any = None) -> None:
        self._span = span
        self.outcome = ""

    @property
    def recording(self) -> bool:
        return self._span is not None

    def set(self, **attributes: Any) -> "SpanHandle":
        if self._span is not None:
            for key, value in attributes.items():
                _set_attribute(self._span, key, value)
        return self

    def set_outcome(self, outcome: str, **attributes: Any) -> "SpanHandle":
        self.outcome = str(outcome or "")
        if self._span is not None:
            _set_attribute(self._span, "market_agent.outcome", self.outcome)
            self.set(**attributes)
            if self.outcome in {"error", "timeout", "rejected", "refused", "rate_limited"}:
                from opentelemetry.trace import Status, StatusCode

                self._span.set_status(Status(StatusCode.ERROR, self.outcome))
        return self

    def record_usage(self, usage: Any = None, *, input_tokens: Any = None, output_tokens: Any = None,
                     cost_usd: Any = None, cached_input_tokens: Any = None) -> "SpanHandle":
        """Token and cost attributes from explicit values or a usage object / mapping."""
        if self._span is None:
            return self

        def pick(name: str, explicit: Any) -> Any:
            if explicit is not None:
                return explicit
            if isinstance(usage, Mapping):
                return usage.get(name)
            return getattr(usage, name, None) if usage is not None else None

        values = {
            "gen_ai.usage.input_tokens": pick("input_tokens", input_tokens),
            "gen_ai.usage.output_tokens": pick("output_tokens", output_tokens),
            "gen_ai.usage.cached_input_tokens": pick("cached_input_tokens", cached_input_tokens),
            "market_agent.cost_usd": pick("cost_usd", cost_usd),
        }
        for key, value in values.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                _set_attribute(self._span, key, value)
        return self

    def record_error(self, error: BaseException) -> "SpanHandle":
        if self._span is not None:
            from opentelemetry.trace import Status, StatusCode

            self.outcome = self.outcome or "error"
            _set_attribute(self._span, "market_agent.outcome", self.outcome)
            _set_attribute(self._span, "error.type", type(error).__name__)
            status = getattr(error, "status_code", None)
            if isinstance(status, int) and not isinstance(status, bool):
                _set_attribute(self._span, "http.response.status_code", status)
            self._span.set_status(Status(StatusCode.ERROR, structured_logging.redact_text(str(error))[:256]))
        return self


_NOOP = SpanHandle()


# --------------------------------------------------------------------------- attributes


def _attribute_value(key: str, value: Any) -> Any:
    if structured_logging.is_sensitive_key(key):
        return structured_logging.REDACTED
    if isinstance(value, bool) or isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        return structured_logging.redact_text(value)[:_MAX_ATTRIBUTE_CHARS]
    if isinstance(value, (list, tuple)) and all(isinstance(item, (str, bool, int, float)) for item in value):
        return [structured_logging.redact_text(item)[:_MAX_ATTRIBUTE_CHARS] if isinstance(item, str) else item
                for item in value][:64]
    try:
        text = json.dumps(structured_logging.redact(value), default=str, sort_keys=True)
    except Exception:  # noqa: BLE001
        text = type(value).__name__
    return structured_logging.redact_text(text)[:_MAX_ATTRIBUTE_CHARS]


def _set_attribute(span: Any, key: str, value: Any) -> None:
    if value is None or not key:
        return
    try:
        span.set_attribute(key, _attribute_value(key, value))
    except Exception:  # noqa: BLE001 - tracing never breaks the traced call
        _logger.debug("span attribute %s dropped", key, exc_info=True)


def redacted_attributes(attributes: Mapping[str, Any]) -> dict[str, Any]:
    """The attribute values a span would carry (tests and audits)."""
    return {key: _attribute_value(key, value) for key, value in attributes.items() if value is not None}


# --------------------------------------------------------------------------- trace IDs


def otel_trace_id(trace_id: str) -> int:
    """The 128-bit OpenTelemetry trace ID for an OBS-01 trace ID."""
    text = str(trace_id or "").strip().lower()
    if not _HEX32.match(text) or not int(text, 16):
        text = hashlib.sha256(str(trace_id).encode("utf-8")).hexdigest()[:32]
    return int(text, 16) or 1


def _root_span_id(trace_id: str) -> int:
    return int(hashlib.sha256(f"root\x1f{trace_id}".encode("utf-8")).hexdigest()[:16], 16) or 1


def otel_trace_id_hex(trace_id: str) -> str:
    return format(otel_trace_id(trace_id), "032x")


# --------------------------------------------------------------------------- provider state


class _State:
    def __init__(self, provider: Any, tracer: Any) -> None:
        self.provider = provider
        self.tracer = tracer


_state: Optional[_State] = None
_configured = False
_lock = threading.Lock()


def _truthy(value: str) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def exporter_name_from_env(env: Optional[Mapping[str, str]] = None) -> str:
    """``otlp``, ``console`` or ``none`` (the default: export off)."""
    source = os.environ if env is None else env
    if _truthy(source.get("OTEL_SDK_DISABLED", "")):
        return "none"
    raw = str(source.get("OTEL_TRACES_EXPORTER", "") or "").strip().lower()
    name = raw.split(",")[0].strip() if raw else ""
    if not name:
        endpoint = (str(source.get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "") or "").strip()
                    or str(source.get("OTEL_EXPORTER_OTLP_ENDPOINT", "") or "").strip())
        name = "otlp" if endpoint else "none"
    return name if name in {"otlp", "console", "none"} else "none"


def _build_provider(exporter: Any, *, simple: bool, service_name: str) -> Any:
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(SimpleSpanProcessor(exporter) if simple else BatchSpanProcessor(exporter))
    return provider


def configure_from_env(env: Optional[Mapping[str, str]] = None) -> bool:
    """Start export as the ``OTEL_*`` variables say; True when spans are now exported."""
    global _state, _configured
    source = os.environ if env is None else env
    name = exporter_name_from_env(source)
    with _lock:
        _configured = True
        if name == "none":
            return _state is not None
        try:
            if name == "console":
                from opentelemetry.sdk.trace.export import ConsoleSpanExporter

                exporter: Any = ConsoleSpanExporter()
            else:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

                exporter = OTLPSpanExporter()
            service = (str(source.get("OTEL_SERVICE_NAME", "") or "").strip()
                       or structured_logging.current_service() or "market-agent")
            provider = _build_provider(exporter, simple=False, service_name=service)
        except Exception as error:  # noqa: BLE001 - no SDK / bad config: tracing stays off
            _logger.warning("tracing export disabled: %s: %s", type(error).__name__,
                            structured_logging.redact_text(str(error)))
            return False
        _state = _State(provider, provider.get_tracer(TRACER_NAME))
        return True


def install_exporter(exporter: Any, *, simple: bool = True, service_name: str = "market-agent") -> Any:
    """Export every span to ``exporter`` (tests: an ``InMemorySpanExporter``). Returns the provider."""
    global _state, _configured
    provider = _build_provider(exporter, simple=simple, service_name=service_name)
    with _lock:
        previous = _state
        _state = _State(provider, provider.get_tracer(TRACER_NAME))
        _configured = True
    if previous is not None:
        _shutdown(previous)
    return provider


def _shutdown(state: _State) -> None:
    try:
        state.provider.shutdown()
    except Exception:  # noqa: BLE001
        _logger.debug("tracer provider shutdown failed", exc_info=True)


def reset_tracing() -> None:
    """Stop export and forget the configuration (the next span re-reads the environment)."""
    global _state, _configured
    with _lock:
        previous, _state, _configured = _state, None, False
    if previous is not None:
        _shutdown(previous)


def tracing_enabled() -> bool:
    if not _configured:
        configure_from_env()
    return _state is not None


# --------------------------------------------------------------------------- spans


def _parent_context(trace_id: str) -> Any:
    from opentelemetry import trace as trace_api
    from opentelemetry.trace import NonRecordingSpan, SpanContext, TraceFlags

    current = trace_api.get_current_span().get_span_context()
    if not trace_id:
        return None  # inside a live span: nest; else a new trace
    wanted = otel_trace_id(trace_id)
    if current.is_valid and current.trace_id == wanted:
        return None
    root = SpanContext(trace_id=wanted, span_id=_root_span_id(trace_id), is_remote=True,
                       trace_flags=TraceFlags(TraceFlags.SAMPLED))
    return trace_api.set_span_in_context(NonRecordingSpan(root))


class span:
    """``with span(name, **attributes) as handle:`` -- one span in the current (or given) OBS-01 trace.

    An exception leaving the block marks the span as an error and propagates
    unchanged (the exception object is never touched, so frozen exception
    types pass through). Tracing failures never reach the caller.
    """

    __slots__ = ("_name", "_trace_id", "_attributes", "_manager", "_handle")

    def __init__(self, name: str, *, trace_id: Optional[str] = None, **attributes: Any) -> None:
        self._name = name
        self._trace_id = trace_id
        self._attributes = attributes
        self._manager: Any = None
        self._handle = _NOOP

    def __enter__(self) -> SpanHandle:
        if not tracing_enabled():
            return _NOOP
        state = _state
        if state is None:
            return _NOOP
        resolved = str(self._trace_id or "") or structured_logging.get_trace_id()
        try:
            manager = state.tracer.start_as_current_span(
                self._name, context=_parent_context(resolved), record_exception=False,
                set_status_on_exception=False)
            otel_span = manager.__enter__()
        except Exception:  # noqa: BLE001
            _logger.debug("span %s not started", self._name, exc_info=True)
            return _NOOP
        self._manager = manager
        self._handle = SpanHandle(otel_span)
        if resolved:
            _set_attribute(otel_span, "market_agent.trace_id", resolved)
        self._handle.set(**self._attributes)
        return self._handle

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        manager, self._manager = self._manager, None
        if manager is None:
            return
        handle = self._handle
        try:
            if exc is not None:
                handle.record_error(exc)
            elif not handle.outcome and handle._span is not None:
                _set_attribute(handle._span, "market_agent.outcome", "ok")
            # The error is already recorded: end the span as a clean exit.
            manager.__exit__(None, None, None)
        except Exception:  # noqa: BLE001
            _logger.debug("span %s not ended cleanly", self._name, exc_info=True)


def event_span(event: Any, **attributes: Any) -> "span":
    """The span of one watcher event entering the trader (its trace is the event's trace)."""
    record = event if isinstance(event, Mapping) else {}
    return span("event", trace_id=structured_logging.event_trace_id(event),
                **{"market_agent.event.source": record.get("source"),
                   "market_agent.event.item_id": record.get("item_id"),
                   **attributes})


def record_event(event: Any) -> None:
    """An instant ``event`` span when a watcher event enters the trader (the root of its trace)."""
    if tracing_enabled():
        with event_span(event):
            pass


def model_call_span(*, provider: str, model: str, phase: str = "", trace_id: Optional[str] = None,
                    attempt: Optional[int] = None, **attributes: Any) -> "span":
    return span("model.call", trace_id=trace_id,
                **{"gen_ai.system": provider or "unknown", "gen_ai.request.model": model or "unknown",
                   "market_agent.phase": phase or None, "market_agent.attempt": attempt, **attributes})


def tool_call_span(tool: str, *, trace_id: Optional[str] = None,
                   **attributes: Any) -> "span":
    return span("tool.call", trace_id=trace_id, **{"market_agent.tool": tool or "unknown", **attributes})


def local_tool_span(tool: str, *, trace_id: Optional[str] = None, **attributes: Any) -> "span":
    """``with local_tool_span(...)`` around a tool this process runs itself (market snapshot, memory
    retrieval, local knowledge): the span opens before the call and ends when it returns or raises."""
    return tool_call_span(tool, trace_id=trace_id, **{"market_agent.tool.location": "local", **attributes})


def guardian_review_span(*, reviewer: str, model: str, trace_id: Optional[str] = None,
                         **attributes: Any) -> "span":
    """``with guardian_review_span(...)`` around the Action Guardian's reviewer model call (SEC-04)."""
    return span("guardian.review", trace_id=trace_id,
                **{"market_agent.guardian.reviewer": reviewer or "unknown",
                   "gen_ai.request.model": model or "unknown", **attributes})


def risk_span(**attributes: Any) -> "span":
    return span("risk.check", **{f"market_agent.risk.{key}": value for key, value in attributes.items()})


def order_span(action: str, *, symbol: Any = None, side: Any = None, reduce_only: Any = None, cloid: Any = None,
               lane: str = "", **attributes: Any) -> "span":
    """An exchange order action. Only order identity and result: never a key, signature or wallet."""
    return span("order", **{"market_agent.order.action": action, "market_agent.order.symbol": symbol,
                            "market_agent.order.side": side, "market_agent.order.reduce_only": reduce_only,
                            "market_agent.order.cloid": None if cloid is None else str(cloid),
                            "market_agent.order.lane": lane or None, **attributes})


def record_tool_calls(response: Any, *, phase: str = "") -> int:
    """One ``tool.call`` span per server-side tool call (web search) in a Responses-API response.

    The provider ran these inside the model call, so their timing is unknown here: each span is
    an instant marker nested in the open ``model.call`` span and flagged
    ``market_agent.tool.location=server``. Tools this process runs get a real span around the
    call instead (:func:`local_tool_span`).
    """
    if not tracing_enabled():
        return 0
    output = getattr(response, "output", None)
    if output is None and isinstance(response, Mapping):
        output = response.get("output")
    count = 0
    for item in output or ():
        item_type = item.get("type") if isinstance(item, Mapping) else getattr(item, "type", None)
        if not isinstance(item_type, str) or not item_type.endswith("_call") or item_type == "function_call_output":
            continue
        status = item.get("status") if isinstance(item, Mapping) else getattr(item, "status", None)
        with tool_call_span(item_type.removesuffix("_call"), **{"market_agent.phase": phase or None,
                                                                "market_agent.tool.location": "server"}) as handle:
            handle.set_outcome("ok" if status in (None, "completed") else str(status))
        count += 1
    return count
