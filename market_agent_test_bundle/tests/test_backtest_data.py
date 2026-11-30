from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from market_agent.backtest import Tape, load_events

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "backtest" / "fetch_hyperliquid_candles.py"
T0 = 1_767_571_200_000
STEP = 300_000


def _load_fetch():
    spec = importlib.util.spec_from_file_location("fetch_hyperliquid_candles_under_test", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hl_bar(t: int) -> dict:
    return {"t": t, "T": t + STEP - 1, "s": "BTC", "i": "5m", "o": "100.0", "h": "101.0", "l": "99.0", "c": "100.5", "v": "3.2", "n": 10}


def test_candle_paging_advances_from_last_bar(monkeypatch):
    fetch = _load_fetch()
    monkeypatch.setattr(fetch, "CANDLE_PAGE", 3)
    requests = []

    def poster(body):
        requests.append(body)
        start = body["req"]["startTime"]
        end = body["req"]["endTime"]
        return [_hl_bar(t) for t in range(start, end, STEP)][:3]

    rows = fetch.fetch_candles(poster, "BTC", "5m", T0, T0 + 7 * STEP)
    assert [r["t"] for r in rows] == [T0 + i * STEP for i in range(7)]
    assert [r["req"]["startTime"] for r in requests] == [T0, T0 + 3 * STEP, T0 + 6 * STEP]
    assert all(r["type"] == "candleSnapshot" for r in requests)


def test_funding_paging(monkeypatch):
    fetch = _load_fetch()
    monkeypatch.setattr(fetch, "FUNDING_PAGE", 2)
    hour = 3_600_000
    prints = [{"coin": "BTC", "fundingRate": "0.0000125", "premium": "0.0001", "time": T0 + i * hour} for i in range(5)]

    def poster(body):
        assert body["type"] == "fundingHistory"
        return [p for p in prints if body["startTime"] <= p["time"] <= body["endTime"]][:2]

    rows = fetch.fetch_funding(poster, "BTC", T0, T0 + 10 * hour)
    assert [r["time"] for r in rows] == [p["time"] for p in prints]
    assert rows[0]["rate"] == pytest.approx(0.0000125)


def test_fetched_format_loads_as_tape(tmp_path):
    data = {
        "interval": "5m",
        "candles": {"BTC": [{**_hl_bar(T0 + i * STEP), "o": 100.0, "h": 101.0, "l": 99.0, "c": 100.5, "v": 3.2} for i in range(3)]},
        "funding": {"BTC": [{"time": T0 + 3_600_000, "rate": 0.0001, "premium": 0.0}]},
    }
    path = tmp_path / "tape.json"
    path.write_text(json.dumps(data))
    tape = Tape.load(path)
    candles = tape.candles("BTC")
    assert candles[0].close_time == T0 + STEP  # inclusive HL end normalised to exclusive
    assert tape.view(T0 + STEP).candles("BTC")[-1].open_time == T0


def test_tape_rejects_bad_ohlc(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"interval": "5m", "symbol": "BTC", "candles": [{"t": T0, "o": 10, "h": 9, "l": 8, "c": 9}]}))
    with pytest.raises(ValueError):
        Tape.load(path)


def test_events_default_decision_delay(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps({"event_id": "a", "symbol": "btc", "event_time": "2026-01-05T00:00:00Z", "impact": "HIGH"}) + "\n")
    [event] = load_events(path, default_decision_delay_ms=5 * 60_000)
    assert event.symbol == "BTC" and event.impact == "high"
    assert event.decision_time_ms == T0 + 5 * 60_000
