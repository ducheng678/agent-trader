"""Optional size-based rotation for the watcher's own log file (REL-06).

Default: no file. Under ``deploy/`` the watcher writes to stdout and journald
(systemd) or the Docker ``json-file`` driver (Compose, ``max-size``) rotates it.
Set ``WATCH_LOG_FILE`` to also keep a rotated file, for a host that runs the
watcher by hand:

* ``WATCH_LOG_FILE``          path of the active log file (empty = off)
* ``WATCH_LOG_MAX_BYTES``     rotate when the file reaches this size (default 50 MiB)
* ``WATCH_LOG_BACKUP_COUNT``  rotated files kept (default 5)

In JSON mode (``LOG_FORMAT=json``) every line already goes through ``logging``,
so a ``RotatingFileHandler`` on the root logger receives it. In text mode the
watcher prints, so standard output is teed line by line into the same handler.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys
import threading
from pathlib import Path
from typing import Any, Mapping, Optional

from market_agent.ops import structured_logging

from .poll_isolation import register_fork_lock

DEFAULT_MAX_BYTES = 50 * 1024 * 1024
DEFAULT_BACKUP_COUNT = 5


class _LineTee:
    """Wraps a text stream; complete lines are also written to a logging handler."""

    def __init__(self, original: Any, handler: logging.Handler) -> None:
        self._original = original
        self._handler = handler
        self._buffer = ""
        self._lock = register_fork_lock(threading.Lock())

    def write(self, text: str) -> int:
        written = int(self._original.write(text) or 0)
        with self._lock:
            self._buffer += text
            *lines, self._buffer = self._buffer.split("\n")
        for line in lines:
            record = logging.makeLogRecord({"msg": line, "levelno": logging.INFO, "levelname": "INFO",
                                            "name": "watcher.stdout"})
            try:
                self._handler.handle(record)
            except Exception:
                pass
        return written

    def flush(self) -> None:
        self._original.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._original, name)


def _int(raw: Optional[str], default: int) -> int:
    try:
        value = int(str(raw or default))
    except ValueError:
        return default
    return value if value >= 0 else default


def configure_log_rotation(
    service: str = "watcher", *, env: Optional[Mapping[str, str]] = None
) -> Optional[logging.handlers.RotatingFileHandler]:
    """Attach a rotating log file when ``WATCH_LOG_FILE`` is set. Returns the handler or None."""
    source = os.environ if env is None else env
    raw_path = str(source.get("WATCH_LOG_FILE", "") or "").strip()
    if not raw_path:
        return None
    path = Path(raw_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        str(path),
        maxBytes=_int(source.get("WATCH_LOG_MAX_BYTES", "52428800"), DEFAULT_MAX_BYTES),
        backupCount=_int(source.get("WATCH_LOG_BACKUP_COUNT", "5"), DEFAULT_BACKUP_COUNT),
        encoding="utf-8",
    )
    handler.addFilter(structured_logging.RedactingFilter())
    if structured_logging.current_log_format() == "json":
        handler.setFormatter(structured_logging.JsonLinesFormatter(service))
        logging.getLogger().addHandler(handler)
    else:
        handler.setFormatter(logging.Formatter("%(message)s"))
        sys.stdout = _LineTee(sys.stdout, handler)
    return handler
