"""SAFE-04: the risk loop keeps its tick during a long model call.

The real live loop (``ExecutionLoopMixin.run_forever``), the real
``_run_playbook_decision`` and the real ``step_risk_session`` run with fake
I/O edges. The decision's model call blocks for a simulated 180 s (a fake
clock advances 2 s per risk tick); the risk thread must step the risk session
on every tick of that window, then hand control back to the main loop.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

import pytest

from market_agent.agent_execution_loop import ExecutionLoopMixin
from market_agent.risk_session.locking import RiskStateLock, risk_state_lock

MODEL_CALL_SECONDS = 180.0
RISK_POLL_SECONDS = 2.0


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000_000.0
        self._lock = threading.Lock()

    def tick(self) -> float:
        with self._lock:
            self.now += RISK_POLL_SECONDS
            return self.now


class _Events:
    def poll(self) -> List[Dict[str, Any]]:
        return []


class _Reader:
    def __init__(self) -> None:
        self.calls = 0

    def get_all_positions(self) -> Dict[str, Any]:
        self.calls += 1
        return {"positions": [{"coin": "BTC", "szi": "1"}]}

    def get_position_snapshot(self, symbol: str, **_: Any) -> Dict[str, Any]:
        return {"symbol": symbol, "size": 1.0, "mid_price": 100.0}


class _Session:
    side = "long"
    origin_trace_id = ""

    def is_observing(self) -> bool:
        return False


class LoopAgent(ExecutionLoopMixin):
    """The loop's I/O edges as fakes; the loop, decision path and risk-step wrapper are production code."""

    def __init__(self, *, model_call: Any, tick_seconds: float = 0.005) -> None:
        self.events = _Events()
        self.enable_passive_event_query = False
        self.enable_active_query = True
        self.enable_active_playbook = True
        self.passive_event_relevance_filter = False
        self.current_playbook = None
        self.risk_session = _Session()
        self.position_management_session = None
        self.loop_sleep_seconds = 0.0
        self.fast_replan_delay_seconds = 0.0
        self.next_active_query_due_at = float("inf")
        self.shutdown_requested = threading.Event()
        self.reader = _Reader()
        self.risk_loop_tick_seconds = tick_seconds
        self.risk_poll_seconds = RISK_POLL_SECONDS
        self.clock = FakeClock()
        self._risk_loop_clock = self.clock.tick
        self.model_call = model_call
        self.steps: List[Dict[str, Any]] = []
        self.decisions = 0
        self.errors: List[str] = []
        self.main_thread = threading.get_ident()
        self.status_queue: List[Optional[str]] = []
        self.reasons: List[str] = []
        self.stop_after = 1

    # I/O edges
    def _warm_up_market_catalog(self) -> None:
        return None

    def log_startup(self) -> None:
        return None

    def _emit_startup_ready(self) -> None:
        return None

    def _print_json_block(self, *_args: Any) -> None:
        return None

    def _emit_status_line(self, *_args: Any) -> None:
        return None

    def _audit_event(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def _maintain_user_fills_subscription(self, now: Any = None) -> bool:
        return False

    def _drain_pending_user_fill_events(self) -> List[Dict[str, Any]]:
        return []

    def step_pending_entry_order_session(self, now: Any) -> None:
        return None

    def _runtime_symbol(self, all_positions: Any = None) -> str:
        return "BTC"

    def _empty_runtime_snapshot(self, all_positions: Any = None, symbol: str = "") -> Dict[str, Any]:
        return {"symbol": symbol, "size": 0.0}

    def _maybe_restore_startup_live_tpsl(self, snapshot: Any) -> bool:
        return False

    def _perform_helper_reset(self, now_utc: Any) -> bool:
        return False

    def active_query_allowed_now(self) -> bool:
        return False

    def _runtime_error_sleep_seconds(self, exc: BaseException) -> float:
        return 0.0

    def _record_runtime_error(self, scope: str, exc: BaseException, *_args: Any, **_kwargs: Any) -> None:
        self.errors.append(f"{scope}: {type(exc).__name__}: {exc}")
        if scope == "main_loop":
            raise KeyboardInterrupt

    def _update_daily_loss_metric(self, snapshot: Any) -> None:
        return None

    # The risk session's own logic is faked; the production wrapper
    # (step_risk_session: lock, trace binding, step bookkeeping) is not.
    def _step_risk_session(self, snapshot: dict, now: float, fill_events: Any = None) -> Optional[str]:
        lock = risk_state_lock(self)
        assert lock.held_by_current_thread()
        self.steps.append({"now": now, "thread": threading.get_ident(), "in_model_call": self.in_model_call})
        if threading.get_ident() != self.main_thread and self.status_queue:
            return self.status_queue.pop(0)
        return None

    in_model_call = False

    def query_new_playbook(self, reason: str, trigger_event: Any, recent_events: Any = None,
                           prefetched_passive_event_judge: Any = None) -> None:
        self.decisions += 1
        self.reasons.append(reason)
        # As in production: the model call runs with the risk-state lock released.
        with self._model_call_unlocked():
            self.in_model_call = True
            try:
                self.model_call(self)
            finally:
                self.in_model_call = False
        self.current_playbook = object()
        if self.decisions >= self.stop_after:
            self.shutdown_requested.set()


def _run(agent: LoopAgent, timeout: float = 30.0) -> None:
    finished = threading.Event()

    def target() -> None:
        try:
            agent.run_forever()
        except KeyboardInterrupt:
            pass
        finally:
            agent._stop_risk_loop()
            finished.set()

    agent.main_thread = -1
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    agent.main_thread = thread.ident or -1
    assert finished.wait(timeout), "the live loop did not finish"


def test_risk_loop_keeps_its_tick_during_a_180s_model_call():
    expected_ticks = int(MODEL_CALL_SECONDS / RISK_POLL_SECONDS)

    def model_call(agent: LoopAgent) -> None:
        # Blocks until 180 s of fake time have passed on the risk loop's clock.
        started = agent.clock.now
        deadline = time.monotonic() + 20.0
        while agent.clock.now - started < MODEL_CALL_SECONDS and time.monotonic() < deadline:
            time.sleep(0.001)

    agent = LoopAgent(model_call=model_call)
    _run(agent)
    assert agent.decisions == 1
    during_call = [step for step in agent.steps if step["in_model_call"]]
    assert len(during_call) >= expected_ticks, f"risk loop stepped {len(during_call)} times in a 180 s model call"
    assert all(step["thread"] != agent.main_thread for step in during_call)
    stamps = [step["now"] for step in during_call]
    assert stamps == sorted(stamps) and all(b - a == RISK_POLL_SECONDS for a, b in zip(stamps, stamps[1:]))
    assert agent._risk_loop_tick_count >= expected_ticks
    assert not agent.errors


def test_risk_thread_never_steps_while_the_decision_path_holds_the_lock():
    agent = LoopAgent(model_call=lambda _agent: None)
    lock = risk_state_lock(agent)
    lock.acquire()
    try:
        holder = threading.Thread(target=lambda: agent._risk_loop_tick_once(lock_timeout=0.05))
        holder.start()
        holder.join(2.0)
        assert agent.steps == []
    finally:
        lock.release()
    # Released around a model call: now the risk thread steps.
    with lock:
        with agent._model_call_unlocked():
            stepper = threading.Thread(target=lambda: agent._risk_loop_tick_once(lock_timeout=1.0))
            stepper.start()
            stepper.join(2.0)
        assert lock.held_by_current_thread()
    assert len(agent.steps) == 1


def test_risk_thread_skips_when_the_main_loop_just_stepped():
    agent = LoopAgent(model_call=lambda _agent: None, tick_seconds=60.0)
    agent.step_risk_session({"size": 1.0}, 1.0)
    assert len(agent.steps) == 1
    assert agent._risk_loop_tick_once(lock_timeout=0.1) is False
    assert len(agent.steps) == 1


def test_risk_thread_skips_without_a_risk_session():
    agent = LoopAgent(model_call=lambda _agent: None)
    agent.risk_session = None
    assert agent._risk_loop_tick_once(lock_timeout=0.1) is False
    assert agent.reader.calls == 0


def test_background_status_is_handed_to_the_main_loop():
    def model_call(agent: LoopAgent) -> None:
        deadline = time.monotonic() + 10.0
        while not agent.status_queue_drained.is_set() and time.monotonic() < deadline:
            if not agent.status_queue:
                agent.status_queue_drained.set()
            time.sleep(0.001)

    agent = LoopAgent(model_call=model_call)
    agent.status_queue_drained = threading.Event()  # type: ignore[attr-defined]
    agent.status_queue = ["take_profit_hit", "risk_session_closed"]
    agent.stop_after = 2
    _run(agent)
    # take_profit_hit is dropped (as the main loop always did); the other one
    # starts the next decision from the main loop, exactly as a main-loop step would.
    assert agent.reasons == ["no_active_playbook", "risk_session_closed"]
    assert getattr(agent, "_risk_loop_deferred_statuses", []) == []


def test_risk_thread_survives_a_failing_tick():
    agent = LoopAgent(model_call=lambda _agent: None)

    def broken() -> Dict[str, Any]:
        raise ConnectionError("rest down")

    agent.reader.get_all_positions = broken  # type: ignore[method-assign]
    assert agent._risk_loop_tick_once(lock_timeout=0.1) is False
    assert agent._risk_loop_error_count == 1
    assert agent.errors and agent.errors[0].startswith("risk_loop")


def test_no_thread_without_a_tick():
    agent = LoopAgent(model_call=lambda _agent: None, tick_seconds=0.0)
    assert agent._start_risk_loop() is False


def test_risk_state_lock_released_restores_depth():
    lock = RiskStateLock()
    with lock:
        with lock:
            with lock.released():
                assert not lock.held_by_current_thread()
                assert lock.acquire(timeout=0.1)
                lock.release()
            assert lock.held_by_current_thread()
        assert lock.held_by_current_thread()
    assert not lock.held_by_current_thread()
    with pytest.raises(RuntimeError):
        lock.release()


def test_trader_reads_the_risk_loop_tick(uma, monkeypatch):
    source = open(uma.__file__, encoding="utf-8").read()
    assert "RISK_LOOP_TICK_SECONDS" in source and "RISK_LOOP_THREAD_ENABLED" in source
