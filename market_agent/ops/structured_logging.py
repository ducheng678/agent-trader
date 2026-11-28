"""Structured process logging (OBS-01).

One JSON object per line with ``ts``, ``level``, ``logger``, ``message``,
``service`` and ``trace_id``, plus any extra fields. Every value passes through
:func:`redact` before it is written, so keys such as ``api_key`` or
``Authorization`` and strings that look like private keys or bearer tokens
never reach the log.

``LOG_FORMAT=json|text`` picks the format. Without it, production
(``MARKET_AGENT_ENVIRONMENT=production``) logs JSON and everything else keeps
the historic plain-text console output.

Trace IDs: :func:`bind_trace_id` sets the current trace for a block, and
:func:`ensure_event_trace_id` gives a watcher event a stable trace ID (derived
from its source and item ID when the record has none), so the watcher and the
trader log the same ID for the same event.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import os
import re
import sys
import threading
import uuid
from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from typing import Any, Optional

REDACTED = "***REDACTED***"
LOG_FORMAT_ENV = "LOG_FORMAT"
ENVIRONMENT_ENV = "MARKET_AGENT_ENVIRONMENT"
_PRODUCTION_ENVIRONMENTS = {"production", "prod", "live"}
_VALID_FORMATS = {"json", "text"}

# --------------------------------------------------------------------------- trace IDs

_trace_id: contextvars.ContextVar[str] = contextvars.ContextVar("market_agent_trace_id", default="")


def new_trace_id() -> str:
    """A random 32-hex trace ID (W3C trace-context width)."""
    return uuid.uuid4().hex


def get_trace_id() -> str:
    return _trace_id.get()


def set_trace_id(trace_id: str) -> contextvars.Token:
    """Set the trace ID for the current context; pass the token to :func:`reset_trace_id`."""
    return _trace_id.set(str(trace_id or ""))


def reset_trace_id(token: contextvars.Token) -> None:
    _trace_id.reset(token)


@contextlib.contextmanager
def bind_trace_id(trace_id: Optional[str] = None) -> Iterator[str]:
    """Bind ``trace_id`` (or a new one) for the duration of the block."""
    value = str(trace_id or "") or new_trace_id()
    token = _trace_id.set(value)
    try:
        yield value
    finally:
        _trace_id.reset(token)


def event_trace_id(event: Any) -> str:
    """Return the event's trace ID without changing it.

    Uses ``trace_id`` on the record (or in its ``raw`` dict) when present.
    Otherwise derives one from ``source`` and ``item_id`` so every process that
    sees the same event computes the same ID. Falls back to a random ID.
    """
    record = _as_mapping(event)
    for container in (record, _as_mapping(record.get("raw"))):
        existing = str(container.get("trace_id", "") or "").strip()
        if existing:
            return existing
    source = str(record.get("source", "") or "").strip()
    item_id = str(record.get("item_id", "") or "").strip()
    if source or item_id:
        return hashlib.sha256(f"{source}\x1f{item_id}".encode("utf-8")).hexdigest()[:32]
    return new_trace_id()


def ensure_event_trace_id(event: Any) -> str:
    """Give ``event`` a ``trace_id`` if it lacks one and return it.

    Mutates dict records in place (``event["trace_id"] = ...``) and sets the
    attribute on objects that allow it. Safe to call more than once.
    """
    trace_id = event_trace_id(event)
    if isinstance(event, dict):
        event.setdefault("trace_id", trace_id)
        if not event.get("trace_id"):
            event["trace_id"] = trace_id
    elif event is not None:
        try:
            if not getattr(event, "trace_id", ""):
                setattr(event, "trace_id", trace_id)
        except Exception:
            pass
    return trace_id


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if value is None:
        return {}
    data = getattr(value, "__dict__", None)
    return data if isinstance(data, Mapping) else {}


# --------------------------------------------------------------------------- redaction

# A field name is a credential when one of its segments says so outright...
_SENSITIVE_SEGMENTS = {
    "secret",
    "password",
    "passwd",
    "passphrase",
    "cookie",
    "authorization",
    "credential",
    "credentials",
    "apikey",
    "privatekey",
    "secretkey",
    "accesskey",
    "signingkey",
}
# ...or when ``key`` follows one of these (``api_key``, ``HL_PRIVATE_KEY``, ``x-api-key``).
# A bare ``key`` segment is NOT sensitive: ``event_key`` and ``candidate_key`` are join keys.
_KEY_QUALIFIERS = {"api", "private", "secret", "access", "signing", "encryption", "auth", "client", "wallet"}
# ``*_token`` (``access_token``, ``auth_token``) and ``token`` itself; ``input_tokens`` stays visible.
_TOKEN_SEGMENTS = {"token", "accesstoken", "refreshtoken", "authtoken", "apitoken", "bearertoken"}
_SEGMENT_SPLIT = re.compile(r"[_\-\s.:]+|(?<=[a-z0-9])(?=[A-Z])")
_PRIVATE_KEY_RE = re.compile(r"(?<![0-9A-Za-z])0x[0-9a-fA-F]{64}(?![0-9A-Za-z])")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
# Provider API keys that appear bare in exception text (OpenAI ``sk-...``/``sk-proj-...``, Anthropic ``sk-ant-...``).
_PROVIDER_KEY_RE = re.compile(r"(?<![A-Za-z0-9])sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}")
_CREDENTIAL_NAME = (
    r"(?:[a-z0-9]+[_\-.])*"
    r"(?:(?:api|private|secret|access|signing|encryption|auth|client|wallet)[_\-]?key"
    r"|secret|token|password|passwd|passphrase|cookie|authorization|credentials?)"
    r"(?![a-z0-9_])"
)
# ``api_key=...`` / ``password: ...`` in free text.
_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(" + _CREDENTIAL_NAME + r")"
    r"(\s*[=:]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s,;&]+)"
)
# ``"api_key": "sk-..."`` in JSON (or a Python dict repr) embedded in a message.
_QUOTED_ASSIGNMENT_RE = re.compile(
    r"(?i)([\"'])(" + _CREDENTIAL_NAME + r")\1(\s*:\s*)"
    r"(\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'|[^\s,}\]]+)"
)
# ``scheme://user:password@host``: keep the user, mask the password.
_URL_CREDENTIALS_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.\-]*://)([^/\s:@]*):([^/\s@]+)@")


def is_sensitive_key(key: Any) -> bool:
    """True when a field name names a credential (``api_key``, ``HL_SECRET_KEY``, ``set-cookie``...).

    Matches whole name segments, so ``input_tokens``, ``keyword``, ``event_key``
    or ``trade_symbol_key`` stay visible.
    """
    text = str(key or "")
    if not text:
        return False
    segments = [part.lower() for part in _SEGMENT_SPLIT.split(text) if part]
    if not segments:
        return False
    if any(part in _SENSITIVE_SEGMENTS for part in segments):
        return True
    if any(part == "key" and index > 0 and segments[index - 1] in _KEY_QUALIFIERS
           for index, part in enumerate(segments)):
        return True
    if segments[-1] in _TOKEN_SEGMENTS:
        return True
    joined = "".join(segments)
    return joined in _SENSITIVE_SEGMENTS or joined in _TOKEN_SEGMENTS


def _mask_quoted(match: re.Match[str]) -> str:
    value = match.group(4)
    if value[:1] in ("\"", "'"):
        masked = value[0] + REDACTED + value[0]
    else:
        masked = REDACTED
    return f"{match.group(1)}{match.group(2)}{match.group(1)}{match.group(3)}{masked}"


def redact_text(text: str) -> str:
    """Mask private keys, bearer tokens, URL passwords and ``secret=...`` / ``"secret": ...`` in free text."""
    if not text:
        return text
    masked = _PRIVATE_KEY_RE.sub(REDACTED, text)
    masked = _BEARER_RE.sub("Bearer " + REDACTED, masked)
    masked = _PROVIDER_KEY_RE.sub(REDACTED, masked)
    masked = _URL_CREDENTIALS_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}:{REDACTED}@", masked)
    masked = _QUOTED_ASSIGNMENT_RE.sub(_mask_quoted, masked)
    masked = _ASSIGNMENT_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", masked)
    return masked


def redact(value: Any, *, _depth: int = 0) -> Any:
    """Return a copy of ``value`` with sensitive keys and secret-looking strings masked."""
    if _depth > 8:
        return value
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, Mapping):
        return {
            key: (REDACTED if is_sensitive_key(key) and item not in (None, "") else redact(item, _depth=_depth + 1))
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        items = [redact(item, _depth=_depth + 1) for item in value]
        return items if isinstance(value, list) else tuple(items)
    return value


class RedactingFilter(logging.Filter):
    """Logging filter that masks secrets in the message and in extra fields."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        record.msg = redact_text(message)
        record.args = ()
        for key, value in list(record.__dict__.items()):
            if key in _RESERVED_RECORD_ATTRS:
                continue
            record.__dict__[key] = REDACTED if is_sensitive_key(key) and value not in (None, "") else redact(value)
        return True


class RedactingFormatter(logging.Formatter):
    """Wrap another formatter and redact its whole output (message, extras and traceback)."""

    def __init__(self, inner: Optional[logging.Formatter] = None) -> None:
        super().__init__()
        self.inner = inner or logging.Formatter()

    def format(self, record: logging.LogRecord) -> str:
        return redact_text(self.inner.format(record))


def redact_logger_handlers(logger: logging.Logger) -> logging.Logger:
    """Make every handler on ``logger`` redact its output (idempotent).

    Used for loggers that keep their own formatter, such as the backend's JSON
    logger (SEC-11), so that one redaction applies to every log line.
    """
    for handler in logger.handlers:
        if not isinstance(handler.formatter, RedactingFormatter):
            handler.setFormatter(RedactingFormatter(handler.formatter))
    return logger


# --------------------------------------------------------------------------- formatting

_RESERVED_RECORD_ATTRS = frozenset(
    logging.LogRecord("x", logging.INFO, "x", 0, "x", None, None).__dict__.keys()
) | {"message", "asctime", "taskName", "trace_id", "service"}


def _utc_timestamp(created: float) -> str:
    return datetime.fromtimestamp(created, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class JsonLinesFormatter(logging.Formatter):
    """Formats a record as one JSON object; extra fields are copied after redaction."""

    def __init__(self, service: str = "") -> None:
        super().__init__()
        self.service = str(service or "")

    def format(self, record: logging.LogRecord) -> str:
        try:
            message = record.getMessage()
        except Exception:
            message = str(record.msg)
        payload: dict[str, Any] = {
            "ts": _utc_timestamp(record.created),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(message),
            "trace_id": str(getattr(record, "trace_id", "") or get_trace_id() or ""),
        }
        service = str(getattr(record, "service", "") or self.service or "")
        if service:
            payload["service"] = service
        for key, value in record.__dict__.items():
            if key in _RESERVED_RECORD_ATTRS or key.startswith("_") or key in payload:
                continue
            payload[key] = REDACTED if is_sensitive_key(key) and value not in (None, "") else redact(value)
        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))
        elif record.exc_text:
            payload["exception"] = redact_text(record.exc_text)
        if record.stack_info:
            payload["stack"] = redact_text(self.formatStack(record.stack_info))
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


def _real_stdout():
    """``sys.stdout``, or the stream underneath the stdout bridge when one is installed."""
    current = sys.stdout
    return getattr(current, "_market_agent_original", current)


class _StdoutHandler(logging.StreamHandler):
    """Writes to whatever ``sys.stdout`` is at emit time (keeps pytest capture working)."""

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    @property
    def stream(self):  # type: ignore[override]
        return _real_stdout()

    @stream.setter
    def stream(self, _value) -> None:
        pass


# --------------------------------------------------------------------------- configuration

_config_lock = threading.Lock()
_configured: dict[str, str] = {}
_emit_lock = threading.Lock()


def resolve_log_format(env: Optional[Mapping[str, str]] = None) -> str:
    """``json`` or ``text`` from ``LOG_FORMAT``, else JSON only in production."""
    source = os.environ if env is None else env
    explicit = str(source.get(LOG_FORMAT_ENV, "") or "").strip().lower()
    if explicit in _VALID_FORMATS:
        return explicit
    environment = str(source.get(ENVIRONMENT_ENV, "") or "").strip().lower()
    return "json" if environment in _PRODUCTION_ENVIRONMENTS else "text"


def current_log_format() -> str:
    """The configured format, or the one the environment selects right now."""
    configured = _configured.get("format")
    return configured or resolve_log_format()


def current_service() -> str:
    return _configured.get("service", "")


def configure_process_logging(
    service: str,
    *,
    level: Optional[str] = None,
    log_format: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
    stream: Any = None,
    bridge_stdout: bool = True,
) -> logging.Logger:
    """Install one stdout handler on the root logger for this process.

    Idempotent: a second call replaces the handler installed by the first.
    ``LOG_LEVEL`` sets the level when ``level`` is not given (default INFO).
    In JSON mode with ``bridge_stdout`` (the default) bare ``print()`` output
    is converted to JSON lines too, so no call site has to change.
    Returns the ``service`` logger.
    """
    source = os.environ if env is None else env
    chosen = str(log_format or "").strip().lower() or resolve_log_format(source)
    if chosen not in _VALID_FORMATS:
        raise ValueError(f"LOG_FORMAT must be json or text, got {chosen!r}")
    level_name = str(level or source.get("LOG_LEVEL", "") or "INFO").strip().upper()
    root = logging.getLogger()
    with _config_lock:
        for handler in list(root.handlers):
            if getattr(handler, "_market_agent_process", False):
                root.removeHandler(handler)
        handler: logging.Handler = logging.StreamHandler(stream) if stream is not None else _StdoutHandler()
        handler._market_agent_process = True  # type: ignore[attr-defined]
        handler.addFilter(RedactingFilter())
        if chosen == "json":
            handler.setFormatter(JsonLinesFormatter(service))
        else:
            handler.setFormatter(logging.Formatter("%(message)s"))
        root.addHandler(handler)
        root.setLevel(level_name)
        _configured["format"] = chosen
        _configured["service"] = str(service or "")
    if chosen == "json" and bridge_stdout and stream is None:
        install_stdout_bridge()
    else:
        uninstall_stdout_bridge()
    return logging.getLogger(str(service or "market_agent"))


def reset_process_logging() -> None:
    """Undo :func:`configure_process_logging` (used by tests)."""
    uninstall_stdout_bridge()
    root = logging.getLogger()
    with _config_lock:
        for handler in list(root.handlers):
            if getattr(handler, "_market_agent_process", False):
                root.removeHandler(handler)
        _configured.clear()


# --------------------------------------------------------------------------- console lines

_TAG_RE = re.compile(r"^\s*\[([A-Za-z0-9_.:\-]+)\]\s*(.*)$", re.DOTALL)
_FIELD_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_.\-]*)=(\"[^\"]*\"|'[^']*'|\S+)")


def parse_console_line(message: str) -> dict[str, Any]:
    """Pull ``event`` and ``key=value`` fields out of a legacy ``[tag] k=v`` console line."""
    match = _TAG_RE.match(message or "")
    if not match:
        return {}
    parsed: dict[str, Any] = {"event": match.group(1)}
    fields: dict[str, str] = {}
    for field_match in _FIELD_RE.finditer(match.group(2)):
        value = field_match.group(2)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        fields[field_match.group(1)] = value
    if fields:
        parsed["fields"] = fields
    return parsed


def emit_structured(
    message: str,
    *,
    logger_name: str = "market_agent.console",
    level: int = logging.INFO,
    fields: Optional[Mapping[str, Any]] = None,
) -> None:
    """Write one JSON log line, through the process handler when it is configured."""
    extra = dict(fields or {})
    record = logging.LogRecord(logger_name, level, "", 0, message, None, None)
    for key, value in extra.items():
        if key in _RESERVED_RECORD_ATTRS:
            key = f"field_{key}"
        record.__dict__[key] = value
    if _configured.get("format") == "json":
        logger = logging.getLogger(logger_name)
        if logger.isEnabledFor(level):
            logger.handle(record)
        return
    line = JsonLinesFormatter(current_service()).format(record)
    with _emit_lock:
        out = _real_stdout()
        out.write(line + "\n")
        out.flush()


def emit_console_line(message: str, *, logger_name: str = "market_agent.console") -> None:
    """JSON form of a legacy ``print_line`` call."""
    level = logging.INFO
    parsed = parse_console_line(message)
    tag = str(parsed.get("event", "")).lower()
    if "error" in tag or "failed" in tag or tag in {"err", "fatal"}:
        level = logging.ERROR
    elif "warn" in tag or "timeout" in tag:
        level = logging.WARNING
    emit_structured(message, logger_name=logger_name, level=level, fields=parsed)


class StdoutJsonBridge:
    """Replaces ``sys.stdout`` so bare ``print()`` calls become JSON log lines.

    Each thread buffers its own output; a buffer that ends in a newline is
    emitted as one record, so ``print("a\\nb")`` stays one record. Only
    installed in JSON mode, by :func:`configure_process_logging`.
    """

    def __init__(self, original: Any, logger_name: str = "market_agent.stdout") -> None:
        self._market_agent_original = original
        self._logger_name = logger_name
        self._local = threading.local()

    def write(self, data: str) -> int:
        text = str(data)
        buffer = getattr(self._local, "buffer", "") + text
        if buffer.endswith("\n"):
            self._local.buffer = ""
            message = buffer.rstrip("\n")
            if message.strip():
                emit_console_line(message, logger_name=self._logger_name)
        else:
            self._local.buffer = buffer
        return len(text)

    def flush(self) -> None:
        # ``print(..., end="")`` followed by a flush must still reach the log:
        # emit this thread's partial line as its own record.
        buffer = getattr(self._local, "buffer", "")
        if buffer:
            self._local.buffer = ""
            if buffer.strip():
                emit_console_line(buffer, logger_name=self._logger_name)
        try:
            self._market_agent_original.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._market_agent_original, name)


def install_stdout_bridge(logger_name: str = "market_agent.stdout") -> StdoutJsonBridge:
    current = sys.stdout
    if isinstance(current, StdoutJsonBridge):
        return current
    bridge = StdoutJsonBridge(current, logger_name)
    sys.stdout = bridge  # type: ignore[assignment]
    return bridge


def uninstall_stdout_bridge() -> None:
    current = sys.stdout
    if isinstance(current, StdoutJsonBridge):
        current.flush()
        sys.stdout = current._market_agent_original
