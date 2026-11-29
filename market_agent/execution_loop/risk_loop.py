"""Risk loop on its own thread (blueprint SAFE-04).

The main loop steps the risk session once per tick, but not while a model
call is in flight: a passive event judge running in the background makes it
skip the step, and an active decision blocks the loop inside the model call
for up to timeout x attempts. Exchange-resting stops protect the position in
that window; software exits (soft stops, time-decay take-profits, fill
reconciliation) did not run.

This module adds a dedicated risk thread with its own tick
(``RISK_LOOP_TICK_SECONDS``, default ``RISK_POLL_SECONDS``):

- all risk-session state is guarded by one :class:`RiskStateLock`. The main
  loop's risk step, the pending-entry step, the position-management step and
  the whole decision path (``_run_playbook_decision``) hold it;
- the decision path releases it around each model call
  (:meth:`RiskLoopMixin._model_call_unlocked`), so the risk thread can take it;
- each tick, the risk thread steps the risk session itself when the main loop
  has not done so within the last tick (the main loop is in a model call or
  is waiting for a passive judge). Otherwise it only counts the tick, so
  behaviour is unchanged while the main loop is free;
- a status the background step returns that would start a new decision is
  kept and handed to the main loop at its next risk step, where it is handled
  exactly as before.

The thread is started by ``run_forever`` only when ``risk_loop_tick_seconds``
is positive (set by the trader; ``RISK_LOOP_THREAD_ENABLED=false`` turns it
off), so test doubles of the loop keep their single-threaded behaviour.
"""

from __future__ import annotations

import contextlib
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, cast

from market_agent.risk_session.locking import RiskStateLock, holds_risk_state_lock, risk_state_lock

# A background status the main loop drops anyway (it only reacts to the others).
_IGNORED_STATUSES = frozenset({"take_profit_hit", "stop_loss_hit"})
_status_lock = threading.Lock()


class RiskLoopMixin:
    """The risk thread and the lock it shares with the decision path."""

    # ------------------------------------------------------------------ lock helpers

    @contextlib.contextmanager
    def _model_call_unlocked(self) -> Iterator[None]:
        """Around a model call: let the risk thread run while this thread waits for the model."""
        with risk_state_lock(self).released():
            yield

    def _note_risk_step(self, now: Optional[float] = None) -> None:
        """Record a risk step taken by the main loop (the risk thread's own steps do not count)."""
        if threading.current_thread() is not getattr(self, "_risk_loop_thread", None):
            self._risk_last_step_monotonic = time.monotonic()

    # ------------------------------------------------------------------ deferred status

    def _defer_risk_loop_status(self, status: Optional[str]) -> None:
        if status is None or status in _IGNORED_STATUSES:
            return
        with _status_lock:
            pending: List[str] = list(getattr(self, "_risk_loop_deferred_statuses", None) or [])
            pending.append(status)
            self._risk_loop_deferred_statuses = pending

    def _consume_risk_loop_status(self) -> Optional[str]:
        with _status_lock:
            pending: List[str] = list(getattr(self, "_risk_loop_deferred_statuses", None) or [])
            if not pending:
                return None
            status = pending.pop(0)
            self._risk_loop_deferred_statuses = pending
            return status

    # ------------------------------------------------------------------ one background tick

    def _risk_loop_tick_seconds(self) -> float:
        try:
            return max(0.0, float(getattr(self, "risk_loop_tick_seconds", 0.0) or 0.0))
        except (TypeError, ValueError):
            return 0.0

    def _risk_loop_snapshot(self) -> Dict[str, Any]:
        loop_positions = self.reader.get_all_positions()  # type: ignore[attr-defined]
        runtime_symbol = self._runtime_symbol(loop_positions)  # type: ignore[attr-defined]
        if runtime_symbol:
            return cast(Dict[str, Any], self.reader.get_position_snapshot(runtime_symbol, all_positions=loop_positions))  # type: ignore[attr-defined]
        return cast(Dict[str, Any], self._empty_runtime_snapshot(loop_positions))  # type: ignore[attr-defined]

    def _risk_loop_tick_once(self, now: Optional[float] = None, *, lock_timeout: Optional[float] = None) -> bool:
        """One risk-thread tick. True when it stepped the risk session. Never raises."""
        self._risk_loop_tick_count = int(getattr(self, "_risk_loop_tick_count", 0) or 0) + 1
        tick = self._risk_loop_tick_seconds()
        lock = risk_state_lock(self)
        if not lock.acquire(timeout=tick if lock_timeout is None else lock_timeout):
            # The main loop is busy outside a model call (REST, orders): it steps itself.
            return False
        try:
            if getattr(self, "risk_session", None) is None:
                return False
            last = getattr(self, "_risk_last_step_monotonic", None)
            if last is not None and time.monotonic() - float(last) < tick:
                return False
            clock = getattr(self, "_risk_loop_clock", None)
            step_now = float(now if now is not None else (clock() if callable(clock) else time.time()))
            fill_events = self._drain_pending_user_fill_events()  # type: ignore[attr-defined]
            snapshot = self._risk_loop_snapshot()
            status = self.step_risk_session(snapshot, step_now, fill_events=fill_events)  # type: ignore[attr-defined]
            self._risk_loop_step_count = int(getattr(self, "_risk_loop_step_count", 0) or 0) + 1
            self._defer_risk_loop_status(status)
            return True
        except Exception as exc:  # noqa: BLE001 - the risk thread must survive any one tick
            self._risk_loop_error_count = int(getattr(self, "_risk_loop_error_count", 0) or 0) + 1
            recorder = getattr(self, "_record_runtime_error", None)
            if callable(recorder):
                try:
                    recorder("risk_loop", exc, {"has_risk_session": getattr(self, "risk_session", None) is not None},
                             retry_after_seconds=tick)
                except Exception:  # noqa: BLE001,S110 - reporting must not stop the thread
                    pass
            return False
        finally:
            lock.release()

    # ------------------------------------------------------------------ thread

    def _start_risk_loop(self) -> bool:
        tick = self._risk_loop_tick_seconds()
        if tick <= 0.0:
            return False
        thread = getattr(self, "_risk_loop_thread", None)
        if thread is not None and thread.is_alive():
            return True
        stop = threading.Event()
        self._risk_loop_stop = stop
        risk_state_lock(self)

        def run() -> None:
            while not stop.wait(tick):
                requested = getattr(self, "shutdown_requested", None)
                if requested is not None and requested.is_set():
                    break
                self._risk_loop_tick_once()

        thread = threading.Thread(target=run, name="risk-loop", daemon=True)
        self._risk_loop_thread = thread
        thread.start()
        return True

    def _stop_risk_loop(self, timeout: float = 5.0) -> None:
        stop = getattr(self, "_risk_loop_stop", None)
        if stop is not None:
            stop.set()
        thread = getattr(self, "_risk_loop_thread", None)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        self._risk_loop_thread = None


__all__ = ["RiskLoopMixin", "RiskStateLock", "holds_risk_state_lock", "risk_state_lock"]
