"""The risk-state lock shared by the risk thread and the decision path (SAFE-04).

See :mod:`market_agent.execution_loop.risk_loop`. It lives here, with no
imports from the agent, so the risk-session mixins can use it without an
import cycle.
"""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Callable, Iterator, Optional, TypeVar, cast

F = TypeVar("F", bound=Callable[..., Any])

_creation_lock = threading.Lock()


class RiskStateLock:
    """A re-entrant lock its owner can release completely around a blocking call."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner: Optional[int] = None
        self._depth = 0

    def acquire(self, timeout: Optional[float] = None) -> bool:
        me = threading.get_ident()
        if self._owner == me:
            self._depth += 1
            return True
        acquired = self._lock.acquire() if timeout is None else self._lock.acquire(timeout=max(0.0, timeout))
        if acquired:
            self._owner = me
            self._depth = 1
        return acquired

    def release(self) -> None:
        if self._owner != threading.get_ident():
            raise RuntimeError("risk state lock released by a thread that does not hold it")
        self._depth -= 1
        if self._depth == 0:
            self._owner = None
            self._lock.release()

    def held_by_current_thread(self) -> bool:
        return self._owner == threading.get_ident()

    def __enter__(self) -> "RiskStateLock":
        self.acquire()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()

    @contextlib.contextmanager
    def released(self) -> Iterator[None]:
        """Release every level this thread holds for the block, then take them back."""
        if self._owner != threading.get_ident():
            yield
            return
        depth = self._depth
        self._depth = 0
        self._owner = None
        self._lock.release()
        try:
            yield
        finally:
            self._lock.acquire()
            self._owner = threading.get_ident()
            self._depth = depth


def risk_state_lock(agent: Any) -> RiskStateLock:
    lock = getattr(agent, "_risk_state_lock", None)
    if isinstance(lock, RiskStateLock):
        return lock
    with _creation_lock:
        lock = getattr(agent, "_risk_state_lock", None)
        if not isinstance(lock, RiskStateLock):
            lock = RiskStateLock()
            agent._risk_state_lock = lock
        return lock


def holds_risk_state_lock(method: F) -> F:
    """Run ``method`` with the agent's risk-state lock held."""

    def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
        with risk_state_lock(self):
            return method(self, *args, **kwargs)

    wrapper.__name__ = getattr(method, "__name__", "wrapper")
    wrapper.__qualname__ = getattr(method, "__qualname__", wrapper.__name__)
    wrapper.__doc__ = method.__doc__
    wrapper.__wrapped__ = method  # type: ignore[attr-defined]
    return cast(F, wrapper)


__all__ = ["RiskStateLock", "holds_risk_state_lock", "risk_state_lock"]
