"""Best-effort trace writes off the request path (blueprint REL-05).

A failed or slow trace store must never fail a request, and above all never
liveness. :class:`TraceWriteBuffer` takes events from callers without
blocking: each event goes into a bounded in-memory queue and one background
thread writes them to the store. When the queue is full the event is dropped
and counted (``buffer_full``); when the store rejects a write the event is
dropped and counted (``write_failed``); for a short, growing back-off after
a failure further events are dropped without a write attempt, so a dead store
is neither hammered nor allowed to stall the queue. Nothing is retried: traces are diagnostic, and an
unbounded retry queue is exactly the failure this module removes.

Reads keep read-your-writes inside one process: :func:`flush_all` waits (with
a short bound) for every live buffer in the process to drain before a trace
query runs. Another replica sees the events once its writer has stored them.

The writer thread exits after an idle period and is restarted by the next
event, so many short-lived containers (tests) do not leave threads behind.
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_logger = logging.getLogger("market_agent.backend.trace_buffer")

DEFAULT_CAPACITY = 4096
DEFAULT_FLUSH_TIMEOUT_SECONDS = 0.5
# A store that failed this recently makes the buffer report degraded.
DEGRADED_WINDOW_SECONDS = 60.0
_IDLE_EXIT_SECONDS = 2.0
_BACKOFF_INITIAL_SECONDS = 0.05
_BACKOFF_MAX_SECONDS = 2.0

_live_buffers: "weakref.WeakSet[TraceWriteBuffer]" = weakref.WeakSet()
_live_lock = threading.Lock()


@dataclass(frozen=True, slots=True)
class TraceBufferStats:
    capacity: int
    depth: int
    written: int
    dropped_buffer_full: int
    dropped_write_failed: int
    last_failure_at: float | None
    last_success_at: float | None

    @property
    def dropped(self) -> int:
        return self.dropped_buffer_full + self.dropped_write_failed

    def degraded(self, now: float | None = None) -> bool:
        """The store failed within the degraded window and has not succeeded since."""

        if self.last_failure_at is None:
            return False
        if self.last_success_at is not None and self.last_success_at > self.last_failure_at:
            return False
        current = time.time() if now is None else now
        return current - self.last_failure_at <= DEGRADED_WINDOW_SECONDS


class TraceWriteBuffer:
    """A bounded, non-blocking queue in front of a trace store's ``record``."""

    def __init__(self, write: Callable[[Any], None], *, capacity: int = DEFAULT_CAPACITY,
                 idle_exit_seconds: float = _IDLE_EXIT_SECONDS) -> None:
        if not callable(write):
            raise TypeError("trace buffer needs a write callable")
        if type(capacity) is not int or not 1 <= capacity <= 1_000_000:
            raise ValueError("trace buffer capacity must be between 1 and 1000000")
        self._write = write
        self._capacity = capacity
        self._idle_exit = float(idle_exit_seconds)
        self._queue: deque[Any] = deque()
        self._lock = threading.Lock()
        self._changed = threading.Condition(self._lock)
        self._thread: threading.Thread | None = None
        self._in_flight = 0
        self._closed = False
        self._written = 0
        self._dropped_full = 0
        self._dropped_failed = 0
        self._last_failure_at: float | None = None
        self._last_success_at: float | None = None
        self._backoff = 0.0
        self._retry_at = 0.0
        with _live_lock:
            _live_buffers.add(self)

    # -- producer side -------------------------------------------------------
    def submit(self, event: Any) -> bool:
        """Queue ``event``; ``False`` (and a counted drop) when the buffer is full or closed."""

        with self._changed:
            if self._closed or len(self._queue) >= self._capacity:
                self._dropped_full += 1
                return False
            self._queue.append(event)
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="market-agent-trace-writer", daemon=True)
                self._thread.start()
            self._changed.notify_all()
        return True

    def flush(self, timeout: float = DEFAULT_FLUSH_TIMEOUT_SECONDS) -> bool:
        """Wait until every queued event was written or dropped; ``False`` on timeout."""

        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._changed:
            while self._queue or self._in_flight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._changed.wait(remaining)
        return True

    def stats(self) -> TraceBufferStats:
        with self._lock:
            return TraceBufferStats(
                capacity=self._capacity, depth=len(self._queue) + self._in_flight, written=self._written,
                dropped_buffer_full=self._dropped_full, dropped_write_failed=self._dropped_failed,
                last_failure_at=self._last_failure_at, last_success_at=self._last_success_at,
            )

    def close(self, timeout: float = 1.0) -> None:
        """Stop accepting events and give the writer ``timeout`` seconds to drain."""

        self.flush(timeout)
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    # -- writer side ---------------------------------------------------------
    def _run(self) -> None:
        while True:
            with self._changed:
                if not self._queue:
                    self._changed.wait(self._idle_exit)
                if not self._queue:
                    # Idle (or closed and drained): exit; submit() restarts us.
                    self._thread = None
                    self._changed.notify_all()
                    return
                event = self._queue.popleft()
                if time.monotonic() < self._retry_at:
                    # The store failed recently: drop without trying, so a dead
                    # store neither stalls the queue nor gets hammered.
                    self._dropped_failed += 1
                    self._changed.notify_all()
                    continue
                self._in_flight += 1
            try:
                self._write(event)
            except Exception as error:  # the store is down or rejected the event
                with self._changed:
                    first = self._last_failure_at is None or (
                        self._last_success_at is not None and self._last_success_at > self._last_failure_at)
                    self._dropped_failed += 1
                    self._last_failure_at = time.time()
                    self._backoff = min(_BACKOFF_MAX_SECONDS, max(_BACKOFF_INITIAL_SECONDS, self._backoff * 2))
                    self._retry_at = time.monotonic() + self._backoff
                if first:
                    _logger.error("trace store write failed (%s); trace events are being dropped",
                                  type(error).__name__)
            else:
                with self._changed:
                    self._written += 1
                    self._last_success_at = time.time()
                    self._backoff = 0.0
                    self._retry_at = 0.0
            finally:
                with self._changed:
                    self._in_flight -= 1
                    self._changed.notify_all()


def flush_all(timeout: float = DEFAULT_FLUSH_TIMEOUT_SECONDS) -> bool:
    """Flush every live buffer in this process within one shared ``timeout``."""

    deadline = time.monotonic() + max(0.0, float(timeout))
    with _live_lock:
        buffers = tuple(_live_buffers)
    complete = True
    for buffer in buffers:
        complete = buffer.flush(max(0.0, deadline - time.monotonic())) and complete
    return complete
