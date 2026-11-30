"""Console output helpers shared by the trader.

With ``LOG_FORMAT=text`` (the default outside production) ``print_line`` prints
exactly what it always printed. With ``LOG_FORMAT=json`` (the default when
``MARKET_AGENT_ENVIRONMENT=production``) each call becomes one redacted JSON log
line carrying the current trace ID, and a leading ``[tag] k=v`` is parsed into
``event`` and ``fields``. See ``market_agent/ops/structured_logging.py``.
"""

from threading import Lock
from typing import Any

from market_agent.ops import structured_logging as _structured

_PRINT_LINE_LOCK = Lock()


def print_line(*values: Any, sep: str = " ", end: str = "\n") -> None:
    if _structured.current_log_format() == "json":
        message = (sep if sep is not None else " ").join(str(value) for value in values)
        _structured.emit_console_line(message.rstrip("\n"))
        return
    with _PRINT_LINE_LOCK:
        print(*values, sep=sep, end=end, flush=True)


def log_event(event: str, *, level: str = "info", message: str = "", **fields: Any) -> None:
    """Log a named event with fields.

    Text mode prints ``[event] k=v ...`` (or ``message`` when given); JSON mode
    writes ``{"event": ..., "fields": {...}}`` with secrets redacted.
    """
    if _structured.current_log_format() == "json":
        import logging

        _structured.emit_structured(
            message or event,
            level=getattr(logging, str(level or "info").upper(), logging.INFO),
            fields={"event": event, "fields": dict(fields)},
        )
        return
    text = message or " ".join([f"[{event}]", *(f"{key}={value}" for key, value in fields.items())])
    with _PRINT_LINE_LOCK:
        print(_structured.redact_text(text), flush=True)
