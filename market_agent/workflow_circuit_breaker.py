"""Model/task-isolated circuit breaker for provider invocation admission.

One breaker is shared by every driver of a run, including the shallow driver
clones parallel dispatch makes (``workflow_coordinator_agent``), and by the
timed-out specialist threads that may still be finishing, so every state
transition happens under one lock (review L2).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Literal

CircuitStatus = Literal["closed", "open", "half_open"]


@dataclass(frozen=True, slots=True)
class CircuitDecision:
    kind: Literal["allow", "probe", "reject"]


@dataclass(slots=True)
class _CircuitState:
    status: CircuitStatus = "closed"
    failures: int = 0
    opened_at: float | None = None


class CircuitBreaker:
    """Open after consecutive failures, with one recovery probe per keyed circuit."""

    def __init__(self, *, failure_threshold: int = 3, cooldown: float = 30.0) -> None:
        if failure_threshold < 1 or cooldown < 0:
            raise ValueError("breaker threshold must be positive and cooldown non-negative")
        self._failure_threshold = failure_threshold
        self._cooldown = cooldown
        self._states: dict[tuple[str, str], _CircuitState] = {}
        self._lock = threading.Lock()

    def acquire(self, model: str, task_kind: str, now: float) -> CircuitDecision:
        with self._lock:
            state = self._state_for(model, task_kind)
            if state.status == "closed":
                return CircuitDecision("allow")
            if state.status == "half_open":
                return CircuitDecision("reject")
            assert state.opened_at is not None
            if now < state.opened_at + self._cooldown:
                return CircuitDecision("reject")
            state.status = "half_open"
            return CircuitDecision("probe")

    def record(self, model: str, task_kind: str, success: bool, now: float) -> None:
        with self._lock:
            state = self._state_for(model, task_kind)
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

    def statuses(self) -> dict[tuple[str, str], CircuitStatus]:
        """A consistent snapshot of every known circuit's status."""

        with self._lock:
            return {key: state.status for key, state in self._states.items()}

    def _state_for(self, model: str, task_kind: str) -> _CircuitState:
        if not model or not task_kind:
            raise ValueError("model and task_kind must be non-empty")
        return self._states.setdefault((model, task_kind), _CircuitState())
