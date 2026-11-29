"""Run each source poll in a child process that can be killed (REL-06).

A poll running in a thread cannot be stopped: a fetch stuck below the
``requests`` timeout (a slow-drip response, a DNS stall, a C extension) kept
its thread, and the source never polled again until it returned.
:class:`ProcessPollExecutor` forks one short-lived child per poll instead. The
child runs the poll and sends its result back through a pipe; when the poll
deadline passes the parent kills the child, frees the source's slot, and the
source is polled again after its backoff (see ``watchers/heartbeat.py``).

Only the parent writes the event log and the state file, and only from a
result it received in full, so a killed child can never emit a duplicate or a
partial event. The child works on a fork of the state; changes to simple
watcher attributes (cursors, counters, timestamps) are sent back and applied
by the parent, so a watcher behaves as it did when polls ran in threads.

``WATCH_POLL_ISOLATION=process`` (default where ``fork`` exists) or ``thread``
(the previous behaviour, and the fallback elsewhere).
"""

from __future__ import annotations

import multiprocessing
import os
import threading
import time
import warnings
from collections.abc import Callable
from typing import Any, Optional

_SIMPLE_TYPES = (bool, int, float, str, type(None))
_MAX_SIMPLE_ITEMS = 10_000


class PollWorkerDied(RuntimeError):
    """The child exited without sending a result (crash, OOM kill, signal)."""


class PollWorkerKilled(TimeoutError):
    """The parent killed the child after its deadline."""


def isolation_mode(env: Optional[dict] = None) -> str:
    source = os.environ if env is None else env
    raw = str(source.get("WATCH_POLL_ISOLATION", "process") or "").strip().lower()
    if raw in {"thread", "threads"}:
        return "thread"
    if raw in {"", "process", "processes", "fork"}:
        return "process" if "fork" in multiprocessing.get_all_start_methods() else "thread"
    raise ValueError(f"WATCH_POLL_ISOLATION must be process or thread, got {raw!r}")


def _is_simple(value: Any, depth: int = 0) -> bool:
    if isinstance(value, _SIMPLE_TYPES):
        return True
    if depth > 3:
        return False
    if isinstance(value, (list, tuple, set, frozenset)):
        return len(value) <= _MAX_SIMPLE_ITEMS and all(_is_simple(item, depth + 1) for item in value)
    if isinstance(value, dict):
        return len(value) <= _MAX_SIMPLE_ITEMS and all(
            isinstance(key, _SIMPLE_TYPES) and _is_simple(item, depth + 1) for key, item in value.items()
        )
    return False


def simple_attributes(obj: Any) -> dict[str, Any]:
    """Snapshot of an object's plain-data attributes (the ones a child can hand back)."""
    try:
        items = vars(obj).items()
    except TypeError:
        return {}
    out: dict[str, Any] = {}
    for name, value in items:
        if _is_simple(value):
            try:
                out[name] = _copy_simple(value)
            except Exception:
                continue
    return out


def _copy_simple(value: Any) -> Any:
    if isinstance(value, list):
        return [_copy_simple(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_simple(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return type(value)(value)
    if isinstance(value, dict):
        return {key: _copy_simple(item) for key, item in value.items()}
    return value


def changed_attributes(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in after.items() if name not in before or before[name] != value}


def _child_main(conn: Any, fn: Callable[..., Any], args: tuple, kwargs: dict) -> None:
    try:
        try:
            result = fn(*args, **kwargs)
            message: tuple[str, Any] = ("ok", result)
        except BaseException as error:  # the child reports everything, the parent decides
            message = ("error", error)
        try:
            conn.send(message)
        except Exception as send_error:  # result or exception not picklable
            detail = message[1] if message[0] == "error" else send_error
            conn.send(("error", RuntimeError(f"{type(detail).__name__}: {detail}")))
    finally:
        try:
            conn.close()
        except Exception:
            pass


class ChildPollFuture:
    """Future-like handle on one child process: ``done()``, ``result()``, ``kill()``."""

    def __init__(self, ctx: Any, fn: Callable[..., Any], args: tuple, kwargs: dict) -> None:
        reader, writer = ctx.Pipe(duplex=False)
        self._conn = reader
        self._lock = threading.Lock()
        self._outcome: Optional[tuple[str, Any]] = None
        self.process = ctx.Process(target=_child_main, args=(writer, fn, args, kwargs), daemon=True)
        with warnings.catch_warnings():
            # Forking a process that has other threads (status server) is fine
            # here: the child only runs the poll and exits, it takes no lock the
            # parent's other threads hold across a fork.
            warnings.simplefilter("ignore", DeprecationWarning)
            self.process.start()
        writer.close()
        self.started_monotonic = time.monotonic()

    @property
    def pid(self) -> Optional[int]:
        pid = self.process.pid
        return None if pid is None else int(pid)

    def _settle(self, outcome: tuple[str, Any]) -> None:
        if self._outcome is None:
            self._outcome = outcome
        try:
            self._conn.close()
        except Exception:
            pass
        self.process.join(timeout=1.0)

    def _try_receive(self) -> bool:
        if self._outcome is not None:
            return True
        try:
            if self._conn.poll():
                self._settle(self._conn.recv())
                return True
        except (EOFError, OSError):
            pass
        if not self.process.is_alive():
            try:
                if self._conn.poll():
                    self._settle(self._conn.recv())
                    return True
            except (EOFError, OSError):
                pass
            self._settle(("error", PollWorkerDied(f"poll worker exited with code {self.process.exitcode}")))
            return True
        return False

    def done(self) -> bool:
        with self._lock:
            return self._try_receive()

    def running(self) -> bool:
        return not self.done()

    def result(self, timeout: Optional[float] = None) -> Any:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                if self._try_receive():
                    break
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("poll worker still running")
            try:
                self._conn.poll(0.05)
            except (EOFError, OSError):
                time.sleep(0.01)
        kind, value = self._outcome  # type: ignore[misc]
        if kind == "ok":
            return value
        raise value

    def kill(self, reason: str = "deadline passed") -> bool:
        """Kill the child if it is still running. Returns True if it was killed."""
        with self._lock:
            if self._try_receive():
                return False
            try:
                self.process.kill()
            except Exception:
                pass
            self._settle(("error", PollWorkerKilled(f"poll worker killed: {reason}")))
            return True


class ProcessPollExecutor:
    """Executor-like: ``submit`` forks a child per call; ``shutdown`` kills the rest."""

    isolation = "process"

    def __init__(self, max_workers: Optional[int] = None) -> None:
        self.max_workers = max_workers
        self._ctx = multiprocessing.get_context("fork")
        self._live: set[ChildPollFuture] = set()
        self._lock = threading.Lock()

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> ChildPollFuture:
        future = ChildPollFuture(self._ctx, fn, args, kwargs)
        with self._lock:
            self._live = {item for item in self._live if item._outcome is None}
            self._live.add(future)
        return future

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        with self._lock:
            live, self._live = list(self._live), set()
        for future in live:
            future.kill("executor shut down")

    def __enter__(self) -> "ProcessPollExecutor":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.shutdown()
