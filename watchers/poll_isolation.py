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

**Why fork, and how the child stays safe.** ``spawn`` / ``forkserver`` would
start the child without the parent's threads, but they must pickle the poll
target, and a watcher is not picklable (``requests`` sessions, the state
store's ``RLock``, compiled parsers, callbacks). So the child is still forked
while the parent has other threads (status server, heartbeat writer), and a
lock one of them held at the fork would stay held forever in the child. The
child therefore:

* re-initialises every known lock right after the fork, through
  ``os.register_at_fork(after_in_child=...)``: the console line lock, the
  structured-logging locks, the metric registries, and every lock registered
  with :func:`register_fork_lock` (state store, event writer, dedup index,
  heartbeat tracker, stdout tee). An ``RLock`` the forking thread itself holds
  is kept (it is still valid in the child);
* never prints: ``sys.stdout`` / ``sys.stderr`` (and logging stream handlers
  on them) are replaced by an in-memory capture, which is sent back with the
  result and printed by the parent. The inherited stream objects, whose C-level
  buffer locks cannot be reset, are never touched, and the child ends with
  ``os._exit`` so not even a final flush reaches them;
* dies with its parent: on Linux ``prctl(PR_SET_PDEATHSIG, SIGKILL)`` (set only
  when the main thread forks, since the signal follows the forking *thread*),
  and everywhere a watchdog thread that exits the child once its parent PID
  changes. A SIGKILLed parent therefore leaves no hung poll behind.

**Handing state back.** :func:`simple_attributes` copies plain data (numbers,
strings, ``datetime`` / ``date`` / ``time`` / ``timedelta``, ``Decimal``, and
containers of them up to :data:`_MAX_SIMPLE_ITEMS` items). A container that is
too large or holds anything else is not copied back: that is logged once per
attribute and counted in ``watcher_attributes_not_copied_total{reason}``.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import datetime as _dt
import io
import logging
import multiprocessing
import os
import signal
import sys
import threading
import time
import warnings
import weakref
from collections.abc import Callable
from decimal import Decimal
from typing import Any, Optional

_logger = logging.getLogger("watchers.poll_isolation")
_SIMPLE_TYPES = (bool, int, float, str, type(None), _dt.datetime, _dt.date, _dt.time, _dt.timedelta, Decimal)
_CONTAINER_TYPES = (list, tuple, set, frozenset, dict)
_MAX_SIMPLE_ITEMS = 10_000
_MAX_DEPTH = 3
_MAX_CAPTURED_OUTPUT = 64 * 1024
_PARENT_WATCH_SECONDS = 0.5
_PR_SET_PDEATHSIG = 1
_PARENT_GONE_EXIT_CODE = 70


# --------------------------------------------------------------------------- fork safety

_fork_locks: "weakref.WeakSet[Any]" = weakref.WeakSet()
# (module, attribute) of module-level locks re-initialised in a forked child.
_MODULE_LOCKS = (
    ("market_agent.logging_utils", "_PRINT_LINE_LOCK"),
    ("market_agent.ops.structured_logging", "_config_lock"),
    ("market_agent.ops.structured_logging", "_emit_lock"),
    ("market_agent.ops.watcher_metrics", "_lock"),
    ("market_agent.ops.trader_metrics", "_metrics_lock"),
    ("market_agent.ops.status_server", "_heartbeat_lock"),
    ("watchers.heartbeat", "_tracker_lock"),
)


def register_fork_lock(lock: Any) -> Any:
    """Re-initialise ``lock`` in every forked poll child (see the module docstring). Returns ``lock``."""
    try:
        _fork_locks.add(lock)
    except TypeError:
        pass
    return lock


def _reinit_lock(lock: Any) -> bool:
    is_owned = getattr(lock, "_is_owned", None)
    try:
        if callable(is_owned) and is_owned():
            return False  # an RLock the forking thread holds: still valid here
    except Exception:
        pass
    reinit = getattr(lock, "_at_fork_reinit", None)
    if not callable(reinit):
        return False
    try:
        reinit()
        return True
    except Exception:
        return False


def _reinit_registry(registry: Any) -> None:
    _reinit_lock(getattr(registry, "_lock", None))
    for metric in list(getattr(registry, "_metrics", {}).values()):
        _reinit_lock(getattr(metric, "_lock", None))


def reinit_locks_after_fork() -> int:
    """Re-initialise every known lock. Runs in the child, which has a single thread. Returns the count."""
    count = 0
    for lock in list(_fork_locks):
        count += _reinit_lock(lock)
    for module_name, attribute in _MODULE_LOCKS:
        module = sys.modules.get(module_name)
        lock = getattr(module, attribute, None) if module is not None else None
        if lock is not None:
            count += _reinit_lock(lock)
    metrics_module = sys.modules.get("market_agent.ops.metrics")
    registry = getattr(metrics_module, "_default_registry", None) if metrics_module is not None else None
    if registry is not None:
        _reinit_registry(registry)
    for module_name in ("market_agent.ops.watcher_metrics", "market_agent.ops.trader_metrics"):
        module = sys.modules.get(module_name)
        bound = getattr(getattr(module, "_metrics", None), "registry", None) if module is not None else None
        if bound is not None and bound is not registry:
            _reinit_registry(bound)
    return count


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=reinit_locks_after_fork)


def set_parent_death_signal(sig: int = signal.SIGKILL) -> bool:
    """Linux: ``prctl(PR_SET_PDEATHSIG, sig)``, so this process gets ``sig`` when its parent dies.

    A no-op returning False elsewhere or when ``prctl`` is unavailable.
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        return int(libc.prctl(_PR_SET_PDEATHSIG, int(sig), 0, 0, 0)) == 0
    except Exception:
        return False


def _watch_parent(parent_pid: int, interval: float = _PARENT_WATCH_SECONDS) -> None:
    """Exit the child as soon as ``parent_pid`` is no longer its parent (the parent died)."""

    def loop() -> None:
        while True:
            if os.getppid() != parent_pid:
                os._exit(_PARENT_GONE_EXIT_CODE)
            time.sleep(interval)

    threading.Thread(target=loop, name="poll-parent-watch", daemon=True).start()


class _BoundedCapture(io.StringIO):
    """In-memory stdout/stderr of a poll child, truncated at ``limit`` characters."""

    def __init__(self, limit: int = _MAX_CAPTURED_OUTPUT) -> None:
        super().__init__()
        self._limit = limit
        self.truncated = False

    def write(self, text: str) -> int:
        room = self._limit - self.tell()
        if room <= 0:
            self.truncated = True
            return len(text)
        if len(text) > room:
            self.truncated = True
        super().write(text[:room])
        return len(text)


def _capture_child_output() -> _BoundedCapture:
    """Point stdout, stderr and the logging stream handlers on them at one in-memory capture."""
    capture = _BoundedCapture()
    originals = {id(sys.stdout), id(sys.stderr), id(sys.__stdout__), id(sys.__stderr__)}
    sys.stdout = capture
    sys.stderr = capture
    loggers: list[Any] = [logging.getLogger(), *logging.Logger.manager.loggerDict.values()]
    for logger in loggers:
        for handler in getattr(logger, "handlers", ()):
            if not isinstance(handler, logging.StreamHandler) or isinstance(handler, logging.FileHandler):
                continue
            stream = getattr(handler, "stream", None)
            if id(stream) in originals or type(stream).__name__ == "_LineTee":
                handler.stream = capture  # not setStream(): it would flush the inherited stream
    return capture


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


def _not_simple_reason(value: Any, depth: int = 0) -> Optional[str]:
    """``None`` when ``value`` is plain data a child can hand back, else why not
    (``too_large``, ``too_deep`` or ``unsupported_type``)."""
    if isinstance(value, _SIMPLE_TYPES):
        return None
    if not isinstance(value, _CONTAINER_TYPES):
        return "unsupported_type"
    if depth > _MAX_DEPTH:
        return "too_deep"
    if len(value) > _MAX_SIMPLE_ITEMS:
        return "too_large"
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, _SIMPLE_TYPES):
                return "unsupported_type"
            reason = _not_simple_reason(item, depth + 1)
            if reason is not None:
                return reason
        return None
    for item in value:
        reason = _not_simple_reason(item, depth + 1)
        if reason is not None:
            return reason
    return None


def _is_simple(value: Any, depth: int = 0) -> bool:
    return _not_simple_reason(value, depth) is None


_warned_not_copied: set[tuple[str, str, str]] = set()
_warned_lock = register_fork_lock(threading.Lock())
# In a poll child, reports are collected and sent back: the parent logs and counts them
# (metrics recorded in the child would die with it).
_in_poll_child = False
_child_reports: list[tuple[str, str, str]] = []
_MAX_CHILD_REPORTS = 256


def _report_not_copied(obj: Any, name: str, reason: str) -> None:
    key = (type(obj).__name__, name, reason)
    if _in_poll_child:
        if key not in _child_reports and len(_child_reports) < _MAX_CHILD_REPORTS:
            _child_reports.append(key)
        return
    report_not_copied(*key)


def report_not_copied(type_name: str, name: str, reason: str) -> None:
    """Warn (once per attribute and reason) and count an attribute the child could not hand back."""
    key = (str(type_name), str(name), str(reason))
    with _warned_lock:
        first = key not in _warned_not_copied
        if first and len(_warned_not_copied) < 4096:
            _warned_not_copied.add(key)
    if first:
        _logger.warning("poll isolation: %s.%s is not copied back from the poll child (%s); changes the poll "
                        "makes to it are lost", key[0], key[1], key[2])
    try:
        from market_agent.ops import watcher_metrics

        watcher_metrics.record_attribute_not_copied(key[2])
    except Exception:  # noqa: BLE001 - a metric never breaks a poll
        _logger.debug("attribute-not-copied metric failed", exc_info=True)


def simple_attributes(obj: Any) -> dict[str, Any]:
    """Snapshot of an object's plain-data attributes (the ones a child can hand back).

    Objects that are not data (sessions, locks, callables) are skipped quietly.
    A container that cannot be handed back (too large, too deep, or holding a
    non-plain value) is skipped with a warning (once per attribute) and counted.
    """
    try:
        items = vars(obj).items()
    except TypeError:
        return {}
    out: dict[str, Any] = {}
    for name, value in items:
        reason = _not_simple_reason(value)
        if reason is not None:
            if isinstance(value, _CONTAINER_TYPES):
                _report_not_copied(obj, name, reason)
            continue
        try:
            out[name] = _copy_simple(value)
        except Exception:
            _report_not_copied(obj, name, "copy_failed")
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


def _child_main(conn: Any, fn: Callable[..., Any], args: tuple, kwargs: dict,
                parent_pid: Optional[int] = None, death_signal: bool = False) -> None:
    global _in_poll_child
    exit_code = 0
    _in_poll_child = True
    _child_reports.clear()
    try:
        if death_signal:
            set_parent_death_signal()
        if parent_pid is not None:
            if os.getppid() != parent_pid:
                os._exit(_PARENT_GONE_EXIT_CODE)  # the parent died before the death signal was armed
            _watch_parent(parent_pid)
        capture = _capture_child_output()
        kind = "ok"
        try:
            value: Any = fn(*args, **kwargs)
        except BaseException as error:  # the child reports everything, the parent decides
            kind, value = "error", error
        output = capture.getvalue() + ("\n[poll output truncated]\n" if capture.truncated else "")
        try:
            conn.send((kind, value, output, list(_child_reports)))
        except Exception as send_error:  # result or exception not picklable
            detail = value if kind == "error" else send_error
            conn.send(("error", RuntimeError(f"{type(detail).__name__}: {detail}"), output, list(_child_reports)))
    except BaseException:
        exit_code = 1
    finally:
        try:
            conn.close()
        except Exception:
            pass
        # Skip interpreter teardown: it would flush the inherited stdout/stderr, whose
        # buffer locks a parent thread may have held at the fork.
        os._exit(exit_code)


class ChildPollFuture:
    """Future-like handle on one child process: ``done()``, ``result()``, ``kill()``."""

    def __init__(self, ctx: Any, fn: Callable[..., Any], args: tuple, kwargs: dict) -> None:
        reader, writer = ctx.Pipe(duplex=False)
        self._conn = reader
        self._lock = threading.Lock()
        self._outcome: Optional[tuple[str, Any]] = None
        self.output = ""
        # PR_SET_PDEATHSIG follows the forking thread, so arm it only when the main thread forks.
        death_signal = threading.current_thread() is threading.main_thread()
        self.process = ctx.Process(target=_child_main, args=(writer, fn, args, kwargs, os.getpid(), death_signal),
                                   daemon=True)
        with warnings.catch_warnings():
            # Forking with other threads alive (status server) is handled: the child
            # re-initialises the known locks and never prints (see the module docstring).
            warnings.simplefilter("ignore", DeprecationWarning)
            self.process.start()
        writer.close()
        self.started_monotonic = time.monotonic()

    @property
    def pid(self) -> Optional[int]:
        pid = self.process.pid
        return None if pid is None else int(pid)

    def _settle(self, outcome: tuple[Any, ...]) -> None:
        if self._outcome is None:
            self._outcome = (outcome[0], outcome[1])
            if len(outcome) > 2 and outcome[2]:
                self.output = str(outcome[2])
                _replay_output(self.output)
            for report in (outcome[3] if len(outcome) > 3 and isinstance(outcome[3], list) else ()):
                if isinstance(report, (tuple, list)) and len(report) == 3:
                    report_not_copied(*report)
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


def _replay_output(text: str) -> None:
    """Write a child's captured output from the parent (the only process that prints).

    Written as is: in JSON mode the child's lines are already formatted log lines.
    """
    try:
        from market_agent.logging_utils import _PRINT_LINE_LOCK

        with _PRINT_LINE_LOCK:
            sys.stdout.write(text if text.endswith("\n") else text + "\n")
            sys.stdout.flush()
    except Exception:  # noqa: BLE001
        _logger.debug("could not replay poll output", exc_info=True)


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
