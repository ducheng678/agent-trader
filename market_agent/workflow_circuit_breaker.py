"""Model/task-isolated circuit breaker for provider invocation admission.

One breaker is shared by every driver of a run, including the shallow driver
clones parallel dispatch makes (``workflow_coordinator_agent``), and by the
timed-out specialist threads that may still be finishing, so every state
transition happens under one lock (review L2).

REL-05: the circuit state lives in a pluggable :class:`BreakerStateStore`.
:class:`InProcessBreakerStore` (the default) keeps it in this process;
:class:`RedisBreakerStore` shares it between backend workers, so a provider
that failed on one worker is not hammered by the others and only one worker
across the fleet sends the half-open probe. Each transition is one atomic
read-modify-write (``WATCH``/``MULTI`` in Redis). When Redis fails the store
falls back to its in-process state for that call and reports itself
degraded; it never raises into the model-call path.

The backend container installs a Redis store as the process default with
:func:`install_default_store` when Redis is configured, so every breaker built
without an explicit ``store`` (the governed workflow's model breaker among
them) shares state.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar

CircuitStatus = Literal["closed", "open", "half_open"]
_STATUSES = frozenset({"closed", "open", "half_open"})
_logger = logging.getLogger("market_agent.workflow_circuit_breaker")
T = TypeVar("T")


@dataclass(frozen=True, slots=True)
class CircuitDecision:
    kind: Literal["allow", "probe", "reject"]


@dataclass(slots=True)
class _CircuitState:
    status: CircuitStatus = "closed"
    failures: int = 0
    opened_at: float | None = None

    def encode(self) -> str:
        return json.dumps({"status": self.status, "failures": self.failures, "opened_at": self.opened_at},
                          separators=(",", ":"))

    @classmethod
    def decode(cls, raw: object) -> _CircuitState:
        if raw is None:
            return cls()
        text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        data = json.loads(text)
        status = data.get("status")
        failures = data.get("failures")
        opened_at = data.get("opened_at")
        if status not in _STATUSES or type(failures) is not int or failures < 0:
            raise ValueError("stored circuit state is invalid")
        if opened_at is not None and not isinstance(opened_at, (int, float)):
            raise ValueError("stored circuit opened_at is invalid")
        return cls(status=status, failures=failures, opened_at=None if opened_at is None else float(opened_at))


Key = tuple[str, str]


class BreakerStateStore(Protocol):
    def transact(self, key: Key, operation: Callable[[_CircuitState], T]) -> T:
        """Run ``operation`` on the key's state and persist what it leaves, atomically."""
        ...

    def snapshot(self) -> dict[Key, _CircuitState]:
        """A consistent copy of every circuit this store knows."""
        ...


class InProcessBreakerStore:
    """Circuit state in a dict under one lock (the historical behaviour)."""

    def __init__(self) -> None:
        self._states: dict[Key, _CircuitState] = {}
        self._lock = threading.Lock()

    def transact(self, key: Key, operation: Callable[[_CircuitState], T]) -> T:
        with self._lock:
            return operation(self._states.setdefault(key, _CircuitState()))

    def snapshot(self) -> dict[Key, _CircuitState]:
        with self._lock:
            return {key: _CircuitState(state.status, state.failures, state.opened_at)
                    for key, state in self._states.items()}


class RedisBreakerStore:
    """Circuit state shared by every worker that uses the same Redis and prefix.

    One JSON value per ``(model, task_kind)`` under ``{prefix}:{model}:{task}``,
    updated with optimistic ``WATCH``/``MULTI`` transactions and an expiry so
    abandoned circuits disappear. ``client`` is a redis-py client (anything
    with ``pipeline()`` returning a WATCH-capable pipeline).
    """

    _MAX_CONFLICT_RETRIES = 16
    RETRY_AFTER_SECONDS = 5.0

    def __init__(self, client: Any, *, prefix: str = "market-agent:breaker", ttl_seconds: int = 86_400,
                 fallback: InProcessBreakerStore | None = None) -> None:
        if not isinstance(prefix, str) or not prefix.strip() or any(c.isspace() for c in prefix):
            raise ValueError("breaker store prefix must be a compact non-empty string")
        if type(ttl_seconds) is not int or ttl_seconds < 1:
            raise ValueError("breaker state ttl must be a positive integer")
        self._client = client
        self._prefix = prefix
        self._ttl = ttl_seconds
        self._fallback = fallback or InProcessBreakerStore()
        self._lock = threading.Lock()
        self._known: set[Key] = set()
        self._retry_at = 0.0
        self.fallback_operations = 0
        self.last_error: str | None = None

    @property
    def degraded(self) -> bool:
        return self.last_error is not None

    def _key(self, key: Key) -> str:
        model, task = key
        return f"{self._prefix}:{model}:{task}"

    def transact(self, key: Key, operation: Callable[[_CircuitState], T]) -> T:
        with self._lock:
            self._known.add(key)
            retry_at = self._retry_at
        if time.monotonic() < retry_at:
            # Redis failed moments ago: do not put a round trip that will
            # likely time out in front of every model call.
            self.fallback_operations += 1
            return self._fallback.transact(key, operation)
        name = self._key(key)
        try:
            for _ in range(self._MAX_CONFLICT_RETRIES):
                pipe = self._client.pipeline()
                try:
                    pipe.watch(name)
                    state = _CircuitState.decode(pipe.get(name))
                    result = operation(state)
                    pipe.multi()
                    pipe.set(name, state.encode(), ex=self._ttl)
                    pipe.execute()
                except Exception as error:
                    if type(error).__name__ == "WatchError":
                        continue  # another worker moved this circuit: re-read and retry
                    raise
                finally:
                    reset = getattr(pipe, "reset", None)
                    if callable(reset):
                        reset()
                if self.last_error is not None:
                    _logger.warning("shared circuit-breaker state recovered")
                    self.last_error = None
                return result
            raise RuntimeError("circuit state transaction kept conflicting")
        except Exception as error:
            self.fallback_operations += 1
            if self.last_error is None:
                _logger.error("shared circuit-breaker state unavailable (%s); using in-process state",
                              type(error).__name__)
            self.last_error = type(error).__name__
            with self._lock:
                self._retry_at = time.monotonic() + self.RETRY_AFTER_SECONDS
            return self._fallback.transact(key, operation)

    def snapshot(self) -> dict[Key, _CircuitState]:
        with self._lock:
            keys = tuple(self._known)
        states: dict[Key, _CircuitState] = {}
        try:
            for key in keys:
                raw = self._client.get(self._key(key))
                if raw is not None:
                    states[key] = _CircuitState.decode(raw)
            return states
        except Exception as error:
            self.last_error = type(error).__name__
            return self._fallback.snapshot()


StoreFactory = Callable[[], BreakerStateStore]
_default_lock = threading.Lock()
_default_factory: StoreFactory | None = None


def install_default_store(factory: StoreFactory | None) -> StoreFactory | None:
    """Make ``factory`` build the store of every breaker created without one.

    Returns the previous factory so the caller can restore it; ``None``
    restores the in-process default.
    """

    global _default_factory
    if factory is not None and not callable(factory):
        raise TypeError("breaker store factory must be callable")
    with _default_lock:
        previous, _default_factory = _default_factory, factory
    return previous


def default_store() -> BreakerStateStore:
    with _default_lock:
        factory = _default_factory
    return InProcessBreakerStore() if factory is None else factory()


class CircuitBreaker:
    """Open after consecutive failures, with one recovery probe per keyed circuit."""

    def __init__(self, *, failure_threshold: int = 3, cooldown: float = 30.0,
                 store: BreakerStateStore | None = None) -> None:
        if failure_threshold < 1 or cooldown < 0:
            raise ValueError("breaker threshold must be positive and cooldown non-negative")
        self._failure_threshold = failure_threshold
        self._cooldown = cooldown
        self._store: BreakerStateStore = store if store is not None else default_store()

    @property
    def store(self) -> BreakerStateStore:
        return self._store

    @property
    def _states(self) -> dict[Key, _CircuitState]:
        """Snapshot of every known circuit (kept for diagnostics and tests)."""

        return self._store.snapshot()

    def acquire(self, model: str, task_kind: str, now: float) -> CircuitDecision:
        def operation(state: _CircuitState) -> CircuitDecision:
            if state.status == "closed":
                return CircuitDecision("allow")
            if state.status == "half_open":
                return CircuitDecision("reject")
            if state.opened_at is None or now < state.opened_at + self._cooldown:
                return CircuitDecision("reject")
            state.status = "half_open"
            return CircuitDecision("probe")

        return self._store.transact(self._key(model, task_kind), operation)

    def record(self, model: str, task_kind: str, success: bool, now: float) -> None:
        def operation(state: _CircuitState) -> None:
            if success:
                state.status = "closed"
                state.failures = 0
                state.opened_at = None
                return
            if state.status == "half_open":
                state.status = "open"
                state.opened_at = now
                return
            state.failures += 1
            if state.failures >= self._failure_threshold:
                state.status = "open"
                state.opened_at = now

        self._store.transact(self._key(model, task_kind), operation)

    def statuses(self) -> dict[Key, CircuitStatus]:
        """A consistent snapshot of every known circuit's status."""

        return {key: state.status for key, state in self._store.snapshot().items()}

    @staticmethod
    def _key(model: str, task_kind: str) -> Key:
        if not model or not task_kind:
            raise ValueError("model and task_kind must be non-empty")
        return (model, task_kind)
