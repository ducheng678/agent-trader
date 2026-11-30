"""Review 2: candle close-time validation and the model-cutoff override (market_agent/backtest)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from market_agent.backtest import BacktestConfig, Candle, NoTradeSource, RecordedDecisionSource, ReplayEvent, Tape, run_backtest
from market_agent.backtest.engine import effective_cutoff
from market_agent.backtest.events import iso
from market_agent.backtest.tape import parse_candle

M = 60_000
STEP = 5 * M
T0 = 1_767_571_200_000  # 2026-01-05T00:00:00Z


def _raw(t: int, close: int | None) -> dict:
    row = {"t": t, "o": "100", "h": "101", "l": "99", "c": "100.5", "v": "1"}
    if close is not None:
        row["T"] = close
    return row


def test_parse_candle_accepts_inclusive_and_exclusive_close_and_normalises():
    for close in (T0 + STEP, T0 + STEP - 1, None):
        candle = parse_candle(_raw(T0, close), STEP)
        assert candle.close_time == T0 + STEP


@pytest.mark.parametrize("close", [T0 + 60 * M, T0 + 60 * M - 1, T0 + STEP + 1, T0 + STEP - 2, T0, T0 - 1])
def test_parse_candle_rejects_a_bar_of_another_interval(close):
    # A 1h bar in a 5m tape used to be rewritten to close after 5 minutes,
    # exposing 55 minutes of future prices.
    with pytest.raises(ValueError, match="closes at"):
        parse_candle(_raw(T0, close), STEP)


def test_tape_from_payload_refuses_mismatched_interval_bar():
    payload = {"interval": "5m", "candles": {"BTC": [_raw(T0, T0 + 60 * M - 1)]}}
    with pytest.raises(ValueError):
        Tape.from_dict(payload)


def test_effective_cutoff_is_the_later_date():
    assert effective_cutoff("2026-01-06", "2025-01-01") == "2026-01-06"
    assert effective_cutoff("2025-01-01", "2026-01-06") == "2026-01-06"
    assert effective_cutoff(None, "2025-01-01") == "2025-01-01"
    assert effective_cutoff("2025-01-01", None) == "2025-01-01"
    assert effective_cutoff(None, None) is None


def _flat_tape(n: int = 40) -> Tape:
    rows = [Candle(T0 + i * STEP, T0 + (i + 1) * STEP, 100.0, 100.2, 99.8, 100.0) for i in range(n)]
    return Tape("5m", {"BTC": rows}, {"BTC": []})


def test_earlier_model_cutoff_cannot_move_contaminated_events_into_headline(tmp_path: Path):
    event = ReplayEvent("e1", "BTC", T0 + 50 * M, T0 + 50 * M)  # 2026-01-05
    path = tmp_path / "rec.jsonl"
    path.write_text(json.dumps({"event_id": "e1", "decision_time": iso(event.decision_time_ms), "action": "no_trade",
                                "model": "m", "model_cutoff": "2026-06-01"}) + "\n")
    source = RecordedDecisionSource(path)
    assert source.model_cutoff == "2026-06-01"
    recorded_only = run_backtest(_flat_tape(), [event], source, baselines=[NoTradeSource()])
    assert recorded_only["contamination"]["pre_cutoff_events"] == 1
    assert recorded_only["headline"]["events"] == 0
    # Supplying an earlier cutoff must not relabel the event as out-of-sample.
    earlier = run_backtest(_flat_tape(), [event], RecordedDecisionSource(path), BacktestConfig(model_cutoff="2025-01-01"),
                           baselines=[NoTradeSource()])
    assert earlier["model_cutoff"] == "2026-06-01"
    assert earlier["contamination"]["post_cutoff_events"] == 0
    assert earlier["headline"]["events"] == 0
    # A later supplied cutoff is honoured (more conservative).
    later = run_backtest(_flat_tape(), [event], RecordedDecisionSource(path), BacktestConfig(model_cutoff="2027-01-01"),
                         baselines=[NoTradeSource()])
    assert later["model_cutoff"] == "2027-01-01"
