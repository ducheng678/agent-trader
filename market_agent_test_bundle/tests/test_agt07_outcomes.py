"""AGT-07: deterministic outcome recording from the live path and from shadow intents."""

from __future__ import annotations

from collections import deque

import pytest

from market_agent.agent_execution_loop import ExecutionLoopMixin
from market_agent.agent_risk_session import stamp_origin_trace
from market_agent.convergence.store import ComparisonStore
from market_agent.models import RiskSession
from market_agent.outcomes import (
    OutcomeRecorder,
    compute_trade_outcome,
    notify_risk_session_ended,
    outcome_from_risk_session,
    shadow_outcomes,
)

OPENED = 1_790_000_000.0


def _session(*, side="long", entry=60000.0, stop=59000.0, prices=(), trace="trace-live-1"):
    session = RiskSession(plan_name="btc breakout above range", side=side, stop_loss_price=stop,
                          start_time=OPENED, baseline_size=0.2, initial_entry_price=entry,
                          initial_stop_price=stop)
    session.history = deque((OPENED + 60.0 * index, price) for index, price in enumerate(prices, start=1))
    stamp_origin_trace(session, trace)
    return session


class _Loop(ExecutionLoopMixin):
    """The real ``step_risk_session`` wrapper around a scripted session step."""

    symbol = "BTC"

    def __init__(self, recorder, session, status, end_session=True):
        self.outcome_recorder = recorder
        self.risk_session = session
        self._status = status
        self._end = end_session

    def _step_risk_session(self, snapshot, now, fill_events=None):
        if self._end:
            self.risk_session = None
        return self._status


def test_losing_trade_closed_by_stop_records_minus_one_r(tmp_path):
    recorder = OutcomeRecorder(tmp_path / "outcomes.jsonl")
    session = _session(prices=(59800.0, 60300.0, 59400.0, 59000.0))
    loop = _Loop(recorder, session, "stop_loss_hit")
    fills = [{"coin": "BTC", "px": "59000", "sz": "0.2", "dir": "Close Long", "fee": "1.5",
              "time": int((OPENED + 7200) * 1000)}]
    status = loop.step_risk_session({"size": 0.0, "mid_price": 59010.0}, OPENED + 7201, fill_events=fills)

    assert status == "stop_loss_hit"  # trading behaviour is untouched
    [outcome] = recorder.read()
    assert outcome.source == "realised" and outcome.trace_id == "trace-live-1"
    assert outcome.r_multiple == pytest.approx(-1.0)
    assert outcome.pnl_usd == pytest.approx(-0.2 * 1000.0 - 1.5)
    assert outcome.holding_seconds == pytest.approx(7200.0)
    assert outcome.max_adverse_excursion_r == pytest.approx(-1.0)
    assert outcome.max_favourable_excursion_r == pytest.approx(0.3)
    assert outcome.excursion_basis == "price_path"
    assert outcome.exit_reason == "stop_loss_hit"
    assert not outcome.won


def test_winning_short_records_positive_r_and_is_idempotent(tmp_path):
    recorder = OutcomeRecorder(tmp_path / "outcomes.jsonl")
    session = _session(side="short", entry=3000.0, stop=3060.0, prices=(3020.0, 2950.0, 2880.0))
    outcome = outcome_from_risk_session(session, snapshot={"size": 0.0, "mid_price": 2880.0},
                                        now=OPENED + 3600, status="take_profit_hit", symbol="ETH")
    assert outcome is not None and outcome.won
    assert outcome.r_multiple == pytest.approx(2.0)
    assert outcome.max_adverse_excursion_r == pytest.approx(-20.0 / 60.0, abs=1e-6)
    assert outcome.max_favourable_excursion_r == pytest.approx(2.0)
    assert recorder.record(outcome) is True
    assert recorder.record(outcome) is False  # same trace/decision/times: one row
    assert len(recorder.read()) == 1


def test_session_ended_with_position_still_open_is_not_an_outcome(tmp_path):
    recorder = OutcomeRecorder(tmp_path / "outcomes.jsonl")
    loop = _Loop(recorder, _session(), None)
    loop.step_risk_session({"size": 0.13, "mid_price": 60100.0}, OPENED + 60)
    assert recorder.read() == []


def test_hook_is_off_without_a_recorder_and_never_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("OUTCOME_RECORDER_PATH", raising=False)

    class Agent:
        symbol = "BTC"

    assert notify_risk_session_ended(Agent(), _session(), snapshot={"size": 0}, now=OPENED + 1,
                                     status="stop_loss_hit") is None

    class Broken:
        symbol = "BTC"

        @property
        def outcome_recorder(self):
            raise RuntimeError("boom")

    assert notify_risk_session_ended(Broken(), _session(), snapshot={"size": 0}, now=OPENED + 1,
                                     status="stop_loss_hit") is None
    monkeypatch.setenv("OUTCOME_RECORDER_PATH", str(tmp_path / "env.jsonl"))
    outcome = notify_risk_session_ended(Agent(), _session(), snapshot={"size": 0, "mid_price": 61000.0},
                                        now=OPENED + 600, status="take_profit_hit")
    assert outcome is not None and OutcomeRecorder(tmp_path / "env.jsonl").read()[0].outcome_id == outcome.outcome_id


def test_compute_rejects_unusable_inputs_and_drops_r_without_a_valid_stop():
    with pytest.raises(ValueError):
        compute_trade_outcome(trace_id="t", source="realised", symbol="BTC", side="flat", entry_price=1,
                              exit_price=1, opened_at=0, closed_at=1, exit_reason="x")
    outcome = compute_trade_outcome(trace_id="t", source="realised", symbol="BTC", side="long",
                                    entry_price=100, exit_price=110, stop_price=105, size=1,
                                    opened_at=0, closed_at=10, exit_reason="x")
    assert outcome.r_multiple is None and outcome.pnl_usd == pytest.approx(10.0)


def test_shadow_intents_from_the_comparison_store_become_outcomes(tmp_path):
    store = ComparisonStore(tmp_path / "shadow.sqlite3")
    created = OPENED
    base = dict(reason="passive_event_trigger", symbol="BTC", decision_source="shadow", governed_status="succeeded",
                legacy={"action": "no_trade"}, legacy_latency_ms=1.0, governed_latency_ms=2.0,
                legacy_cost_usd=0.0, governed_cost_usd=0.0, mark_at_decision=60000.0, comparison={})
    for workflow_id, governed, marks in (
        ("wf-loss", {"action": "long", "entry_price": 60000.0, "stop_price": 59000.0}, (59500.0, 58900.0, 61000.0)),
        ("wf-win", {"action": "short", "entry_price": 60000.0, "stop_price": 61000.0}, (59500.0, 59000.0, 58000.0)),
        ("wf-none", {"action": "no_trade"}, (60000.0, 60000.0, 60000.0)),
    ):
        store.record(workflow_id=workflow_id, trace_id="trace-" + workflow_id, governed=governed,
                     created_at=created, **base)
        for horizon, mark in zip(("1h", "4h", "24h"), marks):
            store.set_mark(workflow_id, horizon, mark, created + 60)
    outcomes = {item.decision_id: item for item in shadow_outcomes(store.rows())}
    store.close()

    assert set(outcomes) == {"wf-loss", "wf-win"}
    loss, win = outcomes["wf-loss"], outcomes["wf-win"]
    assert loss.source == "shadow" and loss.exit_reason == "stop_crossed_4h"
    assert loss.r_multiple == pytest.approx(-1.0) and loss.pnl_usd is None
    assert win.exit_reason == "horizon_24h" and win.r_multiple == pytest.approx(2.0)
    assert win.holding_seconds == pytest.approx(24 * 3600.0)
