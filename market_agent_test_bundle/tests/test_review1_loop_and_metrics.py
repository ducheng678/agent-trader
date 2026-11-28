"""Review 1 fixes in the trading loop and the metrics wiring (findings 1-4, 6)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from market_agent.agent_execution_loop import ExecutionLoopMixin
from market_agent.agent_materialization import MaterializationMixin
from market_agent.agent_passive_events import PassiveEventsMixin
from market_agent.agent_risk_session import RiskSessionMixin
from market_agent.events import EventFileWatcher
from market_agent.ops import status_server, structured_logging, trader_metrics
from market_agent.ops.metrics import MetricsRegistry


@pytest.fixture
def registry():
    reg = MetricsRegistry()
    trader_metrics.use_registry(reg)
    yield reg
    trader_metrics.use_registry(MetricsRegistry())


@pytest.fixture(autouse=True)
def _no_offset_env(monkeypatch):
    monkeypatch.delenv("EVENTS_CONSUMER_OFFSET_PATH", raising=False)
    monkeypatch.delenv("EVENTS_DEAD_LETTER_PATH", raising=False)


def _iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def _event(item_id: str, **extra: Any) -> dict:
    return {"source": "unit", "item_id": item_id, "title": f"t {item_id}", "seen_at": _iso(datetime.now(timezone.utc)), **extra}


def _append(path: Path, *events: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


# -- a minimal agent that drives the real run_forever --------------------------


class _Reader:
    def get_all_positions(self) -> dict:
        return {"positions": []}

    def get_position_snapshot(self, symbol, all_positions=None) -> dict:
        return {"symbol": symbol, "size": 0.0}


class _LoopAgent(ExecutionLoopMixin):
    def __init__(self, events: EventFileWatcher, *, passive: bool, iterations: int, ignore: bool = False):
        self.events = events
        self.enable_passive_event_query = passive
        self.enable_active_query = False
        self.enable_active_playbook = False
        self.passive_event_relevance_filter = False
        self.current_playbook = None
        self.risk_session = None
        self.position_management_session = None
        self.loop_sleep_seconds = 0.0
        self.fast_replan_delay_seconds = 0.0
        self.next_active_query_due_at = float("inf")
        self.shutdown_requested = Event()
        self.reader = _Reader()
        self.executor = SimpleNamespace()
        self._ignore = ignore
        self._iterations = iterations
        self._waits = 0
        self.decisions: List[Dict[str, Any]] = []
        self.audits: List[str] = []

    # stubs for the rest of the agent
    def _warm_up_market_catalog(self) -> None: ...
    def log_startup(self) -> None: ...
    def _emit_startup_ready(self) -> None: ...
    def _print_json_block(self, *_args) -> None: ...
    def _emit_status_line(self, *_args) -> None: ...
    def _audit_event(self, event_type, payload=None) -> None:
        self.audits.append(event_type)
    def _maintain_user_fills_subscription(self, now=None) -> bool:
        return False
    def _drain_pending_user_fill_events(self) -> list:
        return []
    def step_pending_entry_order_session(self, now) -> None:
        return None
    def _runtime_symbol(self, all_positions=None) -> str:
        return ""
    def _empty_runtime_snapshot(self, all_positions=None, symbol="") -> dict:
        return {"symbol": symbol, "size": 0.0}
    def _maybe_restore_startup_live_tpsl(self, snapshot) -> bool:
        return False
    def _perform_helper_reset(self, now_utc) -> bool:
        return False
    def active_query_allowed_now(self) -> bool:
        return False
    def _event_allows_passive_query(self, event):
        return (not self._ignore), {}
    def _event_allows_passive_realtime_trigger(self, event):
        return True, {}
    def _build_passive_event_judge_batch_prefetch_request(self, events):
        return None  # no judge: the event is queued for a direct decision
    def _runtime_error_sleep_seconds(self, exc) -> float:
        return 0.0
    def _record_runtime_error(self, *args, **kwargs) -> None:
        raise AssertionError(f"unexpected loop error {args!r}")

    def query_new_playbook(self, reason, trigger_event, recent_events=None, prefetched_passive_event_judge=None):
        self.decisions.append(
            {
                "reason": reason,
                "item_id": (trigger_event or {}).get("item_id"),
                "trace_id": structured_logging.get_trace_id(),
                "in_flight_during_decision": list(self.events.in_flight_keys()),
            }
        )

    def _wait_for_loop_wake(self, timeout_seconds: float) -> None:
        self._waits += 1
        if self._waits >= self._iterations:
            self.shutdown_requested.set()
        super()._wait_for_loop_wake(0.0)


def _run(agent: _LoopAgent) -> None:
    with pytest.raises(KeyboardInterrupt):
        agent.run_forever()


def test_loop_keeps_event_in_flight_until_decided_then_marks_it_done(tmp_path, registry):
    path = tmp_path / "events.jsonl"
    watcher = EventFileWatcher(path, "beginning", 50)
    event = _event("e1")
    _append(path, event)
    agent = _LoopAgent(watcher, passive=True, iterations=3)
    _run(agent)
    assert [d["item_id"] for d in agent.decisions] == ["e1"]
    decision = agent.decisions[0]
    # Still in flight while the decision path ran (a crash there expires it).
    assert decision["in_flight_during_decision"] == ["unit\x1fe1"]
    # OBS-01: the decision ran under the event's trace ID.
    assert decision["trace_id"] == structured_logging.event_trace_id(event)
    assert watcher.in_flight_keys() == []
    assert watcher.stats["completed"] == 1
    decisions = registry.get("trader_decisions_total")
    assert decisions.value({"kind": "passive", "outcome": "success"}) == 1
    assert registry.get("trader_decision_latency_seconds").snapshot({"kind": "passive"})[1] == 1


def test_loop_marks_ignored_and_context_only_events_done(tmp_path, registry):
    for passive, ignore in ((False, False), (True, True)):
        path = tmp_path / f"events-{passive}-{ignore}.jsonl"
        watcher = EventFileWatcher(path, "beginning", 50)
        _append(path, _event("a"), _event("b"))
        agent = _LoopAgent(watcher, passive=passive, iterations=1, ignore=ignore)
        _run(agent)
        assert agent.decisions == []
        assert watcher.in_flight_keys() == []
        assert watcher.stats["completed"] == 2


def test_loop_heartbeat_and_tick(tmp_path, registry):
    status_server.reset_heartbeats()
    path = tmp_path / "events.jsonl"
    agent = _LoopAgent(EventFileWatcher(path, "beginning", 50), passive=False, iterations=2)
    _run(agent)
    assert status_server.heartbeat_age(trader_metrics.LOOP_NAME) is not None
    assert registry.get("trader_last_loop_heartbeat_timestamp_seconds").value() is not None
    assert registry.get("trader_loop_ticks_total").value() >= 1


def test_shutdown_logs_and_counts_running_and_queued_judge_work(tmp_path, registry, capsys):
    from concurrent.futures import Future

    path = tmp_path / "events.jsonl"
    watcher = EventFileWatcher(path, "beginning", 50)
    _append(path, _event("running"), _event("queued"))
    running, queued = watcher.poll()
    agent = _LoopAgent(watcher, passive=True, iterations=1)
    agent._passive_event_judge_future = Future()
    agent._passive_event_judge_request = {"trigger_event": running, "event_requests": [{"trigger_event": running}]}
    agent._passive_event_judge_queued_event = [queued]
    capsys.readouterr()
    agent._shutdown_passive_event_judge_prefetch()
    out = capsys.readouterr().out
    assert "passive_event_judge_work_abandoned count=2" in out
    assert out.count("events_in_flight_abandoned ") == 2
    assert registry.get("trader_events_dropped_total").value({"reason": "abandoned_on_shutdown"}) == 2
    assert watcher.in_flight_keys() == []


def test_release_keeps_events_the_judge_still_holds(tmp_path, registry):
    from concurrent.futures import Future

    path = tmp_path / "events.jsonl"
    watcher = EventFileWatcher(path, "beginning", 50)
    _append(path, _event("held"), _event("queued"), _event("done"), _event("local"))
    held, queued, _done, local = watcher.poll()
    agent = _LoopAgent(watcher, passive=True, iterations=1)
    agent._passive_event_judge_future = Future()
    agent._passive_event_judge_request = {"event_requests": [{"trigger_event": dict(held)}]}
    agent._passive_event_judge_queued_event = [queued]
    agent._release_completed_intake_events([dict(local), None], "completed")
    assert sorted(watcher.in_flight_keys()) == sorted(["unit\x1fheld", "unit\x1fqueued", "unit\x1flocal"])


def test_decision_failure_is_recorded_and_reraised(tmp_path, registry):
    agent = _LoopAgent(EventFileWatcher(tmp_path / "e.jsonl", "beginning", 50), passive=True, iterations=1)

    def boom(*_a, **_k):
        raise RuntimeError("model down")

    agent.query_new_playbook = boom  # type: ignore[method-assign]
    with pytest.raises(RuntimeError):
        agent._run_playbook_decision("no_active_playbook", None)
    assert registry.get("trader_decisions_total").value({"kind": "active", "outcome": "failure"}) == 1


# -- finding 4: health --------------------------------------------------------


def test_trader_stale_limit_defaults_above_model_budget():
    assert status_server.trader_model_call_budget_seconds({}) == (180.0 + 60.0) * 3
    assert status_server.default_max_tick_age_seconds("trader", {}) == (180.0 + 60.0) * 3 + 60.0
    env = {"OPENAI_REQUEST_TIMEOUT_SECONDS": "20", "OPENAI_MAX_ATTEMPTS": "1"}
    assert status_server.default_max_tick_age_seconds("trader", env) == 120.0  # never below the old default
    assert status_server.default_max_tick_age_seconds("trader", {"TRADER_MAX_LOOP_TICK_AGE_SECONDS": "45"}) == 45.0
    assert status_server.default_max_tick_age_seconds("watcher", {}) == 60.0


def test_health_is_starting_until_first_tick_then_tracks_beats(monkeypatch):
    status_server.reset_heartbeats()
    halt = lambda: {"halted": False}  # noqa: E731
    doc = status_server.build_health("trader", loop_name="loop_x", halt_reader=halt, env={})
    assert doc["ok"] is True and doc["reason"] == "starting"
    assert doc["max_loop_tick_age_seconds"] == 780.0
    # Grace is bounded: a loop that never ticks eventually fails closed.
    monkeypatch.setattr(status_server, "_PROCESS_STARTED_MONOTONIC", status_server.time.monotonic() - 10_000)
    doc = status_server.build_health("trader", loop_name="loop_x", halt_reader=halt, env={})
    assert doc["ok"] is False and doc["reason"] == "loop has never ticked"
    status_server.beat("loop_x")
    doc = status_server.build_health("trader", loop_name="loop_x", halt_reader=halt, env={})
    assert doc["ok"] is True and "reason" not in doc


# -- finding 3: metrics wiring -------------------------------------------------


def test_unlabelled_gauges_are_absent_until_set_but_counters_start_at_zero():
    reg = MetricsRegistry()
    gauge = reg.gauge("last_tick_timestamp_seconds", "x")
    reg.counter("ticks_total", "x")
    text = reg.render()
    samples = [line for line in text.splitlines() if not line.startswith("#")]
    assert not any(line.startswith("last_tick_timestamp_seconds") for line in samples)
    assert "\nticks_total 0" in text
    assert gauge.value() is None
    gauge.set(5)
    assert "last_tick_timestamp_seconds 5" in reg.render()


def test_trader_metrics_halt_and_tick_gauges_absent_before_first_set():
    reg = MetricsRegistry()
    trader_metrics.use_registry(reg)
    try:
        assert reg.get("trader_last_loop_tick_timestamp_seconds").value() is None
        assert reg.get("trader_halt_state").value() is None
        assert reg.get("event_dead_letter_depth").value() is None
    finally:
        trader_metrics.use_registry(MetricsRegistry())


def _executor(uma, tmp_path, snapshot):
    from market_agent.execution.risk_guard import PreTradeGuard, RiskLimits

    class Reader:
        def get_position_snapshot(self, symbol):
            return dict(snapshot)

        def get_mid_price(self, symbol):
            return 100.0

        def get_sz_decimals(self, symbol):
            return 3

        def get_market_spec(self, symbol):
            return {"max_leverage": 40, "only_isolated": False}

    executor = uma.HyperliquidExecutor(Reader(), "BTC")
    executor.risk_guard = PreTradeGuard(
        RiskLimits(halt_path=str(tmp_path / "halt.json"), state_path=str(tmp_path / "state.json"))
    )
    executor.enabled = True
    executor._ensure_exchange = lambda: None
    ok = {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 7}}]}}}
    err = {"status": "err", "response": "rejected"}
    executor._exchange = SimpleNamespace(
        order=lambda *a, **k: ok,
        cancel=lambda *a, **k: ok,
        bulk_cancel=lambda *a, **k: err,
        bulk_cancel_by_cloid=lambda *a, **k: ok,
        bulk_modify_orders_new=lambda *a, **k: ok,
        market_close=lambda *a, **k: ok,
        market_open=lambda *a, **k: {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "1", "avgPx": "100"}}]}}},
        update_leverage=lambda *a, **k: ok,
    )
    return executor


def test_every_order_path_records_an_order_metric_and_carries_trace_id(uma, tmp_path, registry, no_bound_trace):
    position = {"symbol": "BTC", "size": 2.0, "side": "long", "notional_usd": 200.0, "account_equity_usd": 10_000.0}
    executor = _executor(uma, tmp_path, position)
    with structured_logging.bind_trace_id("trace-abc"):
        results = [
            executor.place_reduce_only_tpsl_order(side="long", close_size=1.0, trigger_price=90.0, tpsl="sl"),
            executor.place_reduce_only_tpsl_order(side="long", close_size=1.0, trigger_price=110.0, tpsl="tp"),
            executor.place_reduce_only_limit_order(side="long", close_size=1.0, limit_price=120.0),
            executor.cancel_entry_order(oid=5, reason="t"),
            executor.cancel_reduce_only_tpsl_orders([{"oid": 1}]),
            executor.modify_reduce_only_tpsl_orders(
                [{"oid": 1, "close_size": 1.0, "trigger_price": 91.0, "tpsl": "sl"}], side="long"
            ),
            executor.reduce_position("long", 1.0, "t"),
            executor.close_position("long", "t"),
        ]
    assert all(result.get("trace_id") == "trace-abc" for result in results)
    orders = registry.get("trader_orders_total")
    assert orders.value({"kind": "stop", "outcome": "accepted"}) == 1
    assert orders.value({"kind": "take_profit", "outcome": "accepted"}) == 2
    assert orders.value({"kind": "cancel", "outcome": "accepted"}) == 1
    assert orders.value({"kind": "cancel", "outcome": "rejected"}) == 1
    assert orders.value({"kind": "modify", "outcome": "accepted"}) == 1
    assert orders.value({"kind": "reduce", "outcome": "accepted"}) == 1
    assert orders.value({"kind": "close", "outcome": "accepted"}) == 1
    assert registry.get("trader_order_ack_latency_seconds").snapshot({"kind": "stop"})[1] == 1
    # No trace bound: no trace_id key (results stay as before).
    assert "trace_id" not in executor.cancel_entry_order(oid=5, reason="t")


def test_entry_limit_and_position_target_record_orders(uma, tmp_path, registry, monkeypatch):
    flat = {"symbol": "BTC", "size": 0.0, "notional_usd": 0.0, "account_equity_usd": 10_000.0}
    executor = _executor(uma, tmp_path, flat)
    monkeypatch.setattr(
        executor,
        "_entry_limit_with_qty_backoff",
        lambda **kwargs: {"accepted": True, "oid": 9, "final_qty": 1.0, "requested_qty": 1.0},
    )
    executor.place_entry_limit_order(side="long", notional_usd=100.0, requested_leverage=1, limit_price=100.0, reason="t")
    executor.execute_position_target(target_side="long", target_notional_usd=100.0, requested_leverage=1, reason="t")
    orders = registry.get("trader_orders_total")
    assert orders.value({"kind": "entry_limit", "outcome": "accepted"}) == 1
    assert orders.value({"kind": "position_target", "outcome": "accepted"}) == 1


def test_order_hook_failure_never_reaches_the_trading_path(uma, tmp_path, monkeypatch):
    position = {"symbol": "BTC", "size": 2.0, "side": "long", "notional_usd": 200.0, "account_equity_usd": 10_000.0}
    executor = _executor(uma, tmp_path, position)
    monkeypatch.setattr(trader_metrics, "metrics", lambda: (_ for _ in ()).throw(RuntimeError("registry broken")))
    result = executor.place_reduce_only_tpsl_order(side="long", close_size=1.0, trigger_price=90.0, tpsl="sl")
    assert result["accepted"] is True


class _RiskAgent(RiskSessionMixin, MaterializationMixin):
    def __init__(self, session=None):
        self.symbol = "BTC"
        self.risk_session = session
        self.audits: List[tuple] = []
        self.state: Optional[dict] = None

    def _audit_event(self, event_type, payload=None):
        self.audits.append((event_type, payload))

    def _load_risk_session_state_payload(self):
        return self.state

    def _clear_risk_session_state(self):
        self.state = None


def test_unprotected_position_seconds_and_notional(registry):
    agent = _RiskAgent()
    snapshot = {"symbol": "BTC", "size": 1.0, "side": "long", "notional_usd": -250.0}
    agent._update_position_protection_metrics(snapshot, now=1000.0)
    agent._update_position_protection_metrics(snapshot, now=1030.0)
    labels = {"symbol": "BTC"}
    assert registry.get("trader_position_notional_usd").value(labels) == 250.0
    assert registry.get("trader_unprotected_position_seconds").value(labels) == 30.0
    agent.risk_session = SimpleNamespace(use_resting_exit_orders=True, resting_exit_orders=[{"tpsl": "sl", "oid": 1}])
    agent._update_position_protection_metrics(snapshot, now=1060.0)
    assert registry.get("trader_unprotected_position_seconds").value(labels) == 0.0
    agent._update_position_protection_metrics({"symbol": "BTC", "size": 0.0}, now=1090.0)
    assert registry.get("trader_position_notional_usd").value(labels) is None


def test_position_mismatch_on_startup_when_state_says_open_but_exchange_is_flat(registry):
    agent = _RiskAgent()
    agent.state = {"symbol": "BTC", "side": "long", "expected_size": 1.0}
    agent._startup_live_tpsl_restore_attempted = False
    assert agent._maybe_restore_startup_live_tpsl({"symbol": "BTC", "size": 0.0}) is False
    assert registry.get("trader_position_mismatch_total").value({"symbol": "BTC"}) == 1
    assert agent.state is None
    assert agent._maybe_restore_startup_live_tpsl({"symbol": "BTC", "size": 0.0}) is False
    assert registry.get("trader_position_mismatch_total").value({"symbol": "BTC"}) == 1  # once


def test_position_mismatch_when_persisted_side_disagrees(registry):
    agent = _RiskAgent()
    agent.state = {"symbol": "BTC", "side": "short"}
    snapshot = {"symbol": "BTC", "size": 1.0, "side": "long", "notional_usd": 100.0}
    assert agent._restore_risk_session_from_persisted_state(snapshot) is None
    assert registry.get("trader_position_mismatch_total").value({"symbol": "BTC"}) == 1
    assert any(event == "position_mismatch" for event, _ in agent.audits)


def test_daily_loss_ratio_is_read_only_and_feeds_the_gauge(tmp_path, registry):
    from market_agent.execution.risk_guard import PreTradeGuard, RiskLimits

    clock = lambda: 1_800_000_000.0  # noqa: E731
    state_path = tmp_path / "state.json"
    guard = PreTradeGuard(RiskLimits(halt_path=str(tmp_path / "h.json"), state_path=str(state_path)), clock=clock)
    assert guard.daily_loss_ratio(900.0) is None  # no day start recorded yet
    assert not state_path.exists()  # and nothing written
    day = datetime.fromtimestamp(clock(), tz=timezone.utc).date().isoformat()
    state_path.write_text(json.dumps({"day": day, "day_start_equity_usd": 1000.0}))
    assert guard.daily_loss_ratio(900.0) == pytest.approx(0.1)
    assert guard.daily_loss_ratio(1100.0) == 0.0
    assert guard.daily_loss_ratio(None) is None
    agent = _LoopAgent(EventFileWatcher(tmp_path / "e.jsonl", "beginning", 5), passive=False, iterations=1)
    agent.executor = SimpleNamespace(_get_risk_guard=lambda: guard)
    agent._update_daily_loss_metric({"account_equity_usd": 950.0})
    assert registry.get("trader_daily_loss_ratio").value() == pytest.approx(0.05)


# -- finding 2: published_at fallback metric ------------------------------------


def test_unparsable_published_at_fallback_is_counted(registry):
    class Gate(PassiveEventsMixin):
        passive_max_published_age_on_seen_hours = 0.05

    now = datetime.now(timezone.utc)
    ok, debug = Gate()._event_allows_passive_realtime_trigger(
        {"published_at": "October 2026", "seen_at": _iso(now - timedelta(seconds=20))}
    )
    assert ok is True
    counter = registry.get("trader_event_time_fallback_total")
    assert counter.value({"reason": "age_from_seen_at_unparsable_published_at"}) == 1
