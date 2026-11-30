"""AGT-07 gap closed under ENG-07: a close found by the user-fills backfill records its real exit price."""

from __future__ import annotations

from collections import deque

import pytest

from market_agent.agent_execution_loop import ExecutionLoopMixin
from market_agent.agent_risk_session import stamp_origin_trace
from market_agent.models import RiskSession
from market_agent.outcomes import OutcomeRecorder

OPENED = 1_790_000_000.0


def _session() -> RiskSession:
    session = RiskSession(plan_name="btc breakout", side="long", stop_loss_price=59000.0, start_time=OPENED,
                          baseline_size=0.2, initial_entry_price=60000.0, initial_stop_price=59000.0)
    session.history = deque([(OPENED + 60.0, 60500.0)])
    session.use_resting_exit_orders = True
    session.expected_size = 0.2
    session.prev_price = 61900.0  # the last price the loop saw: the old fallback exit price
    stamp_origin_trace(session, "trace-backfill-1")
    return session


class _Loop(ExecutionLoopMixin):
    """The real ``step_risk_session`` and ``_step_risk_session`` up to the user-fill processing."""

    symbol = "BTC"
    last_risk_tick_at = 0.0
    risk_poll_seconds = 0.0
    position_size_change_tol = 1e-9

    def __init__(self, recorder: OutcomeRecorder, backfilled: list) -> None:
        self.outcome_recorder = recorder
        self.risk_session = _session()
        self._backfilled = backfilled
        self.processed: list = []

    def _maintain_user_fills_subscription(self, now):
        return None

    def _user_fills_ws_is_active(self):
        return True

    def _maybe_audit_risk_session_market_context(self, snapshot, now):
        return None

    def _backfill_recent_user_fills(self, now, *, force=False):
        return list(self._backfilled)

    def _process_risk_session_user_fill_events(self, snapshot, events, now, source="ws"):
        self.processed.append(list(events))
        if events:
            self.risk_session = None  # the take-profit fill closed the position
            return "take_profit_filled"
        return None


def _close_fill(px: str) -> dict:
    return {"coin": "BTC", "px": px, "sz": "0.2", "dir": "Close Long", "fee": "0.5",
            "time": int((OPENED + 3600) * 1000), "oid": 7}


def test_backfilled_close_records_the_backfilled_fill_price(tmp_path):
    recorder = OutcomeRecorder(tmp_path / "outcomes.jsonl")
    loop = _Loop(recorder, [_close_fill("62000")])
    status = loop.step_risk_session({"size": 0.0, "mid_price": 61950.0}, OPENED + 3700)

    assert status == "take_profit_filled"  # trading path unchanged
    assert loop.processed == [[_close_fill("62000")]]
    [outcome] = recorder.read()
    assert outcome.exit_price == pytest.approx(62000.0)  # not prev_price (61900) or mid (61950)
    assert outcome.r_multiple == pytest.approx(2.0)
    assert outcome.fees_usd == pytest.approx(0.5)
    assert outcome.closed_at == pytest.approx(OPENED + 3600)
    assert outcome.trace_id == "trace-backfill-1"


def test_passed_in_and_backfilled_fills_are_both_used_once(tmp_path):
    recorder = OutcomeRecorder(tmp_path / "outcomes.jsonl")
    first = dict(_close_fill("61000"), sz="0.1", oid=8)
    second = dict(_close_fill("63000"), sz="0.1")
    loop = _Loop(recorder, [second])
    loop.step_risk_session({"size": 0.0, "mid_price": 61950.0}, OPENED + 3700, fill_events=[first])

    [outcome] = recorder.read()
    assert outcome.exit_price == pytest.approx(62000.0)  # size-weighted over both fills


def test_without_fills_the_exit_price_still_falls_back_to_the_last_price(tmp_path):
    recorder = OutcomeRecorder(tmp_path / "outcomes.jsonl")

    class _Stopped(_Loop):
        def _process_risk_session_user_fill_events(self, snapshot, events, now, source="ws"):
            self.risk_session = None
            return "stop_loss_hit"

    loop = _Stopped(recorder, [])
    loop.step_risk_session({"size": 0.0, "mid_price": 61950.0}, OPENED + 3700)
    [outcome] = recorder.read()
    assert outcome.exit_price == pytest.approx(61900.0)


def test_a_stale_tick_does_not_leak_fills_into_the_next_outcome(tmp_path):
    recorder = OutcomeRecorder(tmp_path / "outcomes.jsonl")
    loop = _Loop(recorder, [])
    loop._risk_tick_fill_events = [_close_fill("99999")]  # left over from an earlier tick
    loop.risk_session = None  # nothing to step: the hook sees no session end
    assert loop.step_risk_session({"size": 0.0, "mid_price": 61950.0}, OPENED + 3700) is None
    assert loop._outcome_fill_events(None) == []
    assert recorder.read() == []
