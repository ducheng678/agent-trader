"""SEC-06 journal completeness: requested entries name the order, failures keep a redacted message.

* The ``requested`` entry of an order call carries the client order id (cloid)
  of the order the call then places, so an order that never completes (crash,
  lost response) is still identifiable by cloid from its first entry.
* A lost or failed order records a bounded, redacted error message next to
  the error class.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from market_agent.exchange import HyperliquidExecutor
from market_agent.execution.order_journal import OrderJournal
from market_agent.ops import structured_logging

SECRET_KEY = "0x" + "ab" * 32


class _Reader:
    account_address = "0x" + "11" * 20

    def __init__(self, size=0.0, notional=0.0, info=None):
        self.size = size
        self.notional = notional
        self._info = info

    def get_position_snapshot(self, symbol):
        return {"symbol": symbol, "size": self.size, "account_equity_usd": 100000.0, "notional_usd": self.notional}

    def get_sz_decimals(self, symbol):
        return 4

    def get_mid_price(self, symbol):
        return 100.0

    def get_market_spec(self, symbol):
        return {"max_leverage": 20, "only_isolated": False}

    def get_info_client(self):
        return self._info


@pytest.fixture()
def journal_path(tmp_path, monkeypatch):
    path = tmp_path / "orders.jsonl"
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(path))
    monkeypatch.setenv("TRADING_HALT_PATH", str(tmp_path / "halt.json"))
    monkeypatch.setenv("RISK_GUARD_STATE_PATH", str(tmp_path / "guard.json"))
    monkeypatch.setenv("HYPERLIQUID_AMBIGUOUS_ORDER_RECHECK_SECONDS", "0")
    return path


def _order_entries(path, kind="order"):
    return [entry for entry in OrderJournal(path).iter_entries() if entry["kind"] == kind]


def _lost(*_args, **_kwargs):
    raise ConnectionError(
        f"connection reset by peer while signing with private_key={SECRET_KEY} " + "x" * 2000
    )


def test_requested_entry_carries_the_client_order_id_of_the_placed_order(journal_path):
    executor = HyperliquidExecutor(_Reader(), "BTC")
    executor.enabled = True
    seen: list[str] = []

    def market_open(symbol, is_buy, qty, price, slippage, cloid=None):
        seen.append(str(cloid))
        return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": str(qty)}}]}}}

    executor._exchange = SimpleNamespace(market_open=market_open, update_leverage=lambda *a, **k: {"status": "ok"})
    with structured_logging.bind_trace_id("trace-cloid"):
        result = executor.place_market_order(side="long", notional_usd=50.0, requested_leverage=2, reason="t")
    assert result["accepted"] is True
    entries = _order_entries(journal_path)
    requested = [entry for entry in entries if entry["payload"]["phase"] == "requested"]
    completed = [entry for entry in entries if entry["payload"]["phase"] == "completed"]
    assert len(requested) == 1 and len(completed) == 1
    assert seen and requested[0]["client_order_id"] == seen[0]
    assert requested[0]["payload"]["client_order_id"] == seen[0]
    assert completed[0]["client_order_id"] == seen[-1]
    assert completed[0]["payload"]["client_order_ids"] == seen
    assert OrderJournal(journal_path).verify().ok


def test_requested_close_entry_carries_its_client_order_id(journal_path):
    executor = HyperliquidExecutor(_Reader(size=0.5, notional=50.0), "BTC")
    executor.enabled = True
    seen: list[str] = []

    def market_close(symbol, sz=None, slippage=None, cloid=None):
        seen.append(str(cloid))
        return {"status": "ok"}

    executor._exchange = SimpleNamespace(market_close=market_close)
    executor.close_position("long", "test_close")
    closes = _order_entries(journal_path, "close")
    assert [entry["payload"]["phase"] for entry in closes] == ["requested", "completed"]
    assert closes[0]["client_order_id"] == seen[0] == closes[1]["client_order_id"]


def test_lost_order_records_a_bounded_redacted_error_message(journal_path):
    # The response is lost and the order cannot be looked up: trading halts.
    info = SimpleNamespace(query_order_by_cloid=lambda *_args: (_ for _ in ()).throw(
        TimeoutError(f"lookup timed out; api_key=sk-live-123 {SECRET_KEY}")))
    executor = HyperliquidExecutor(_Reader(info=info), "BTC")
    executor.enabled = True
    executor._exchange = SimpleNamespace(market_open=_lost, update_leverage=lambda *a, **k: {"status": "ok"})
    result = executor.place_market_order(side="long", notional_usd=50.0, requested_leverage=2, reason="t")
    assert result["accepted"] is False

    completed = [e for e in _order_entries(journal_path) if e["payload"]["phase"] == "completed"][-1]
    outcome = completed["payload"]["outcome"]
    error = outcome["order_error"]
    assert error["type"] == "ConnectionError"
    assert error["message"].startswith("connection reset by peer")
    assert len(error["message"]) <= 300
    assert outcome["lookup_error"]["type"] == "TimeoutError"
    assert "lookup timed out" in outcome["lookup_error"]["message"]
    rendered = str(completed)
    assert SECRET_KEY not in rendered and "sk-live-123" not in rendered
    assert completed["client_order_id"]


def test_failed_order_resolved_by_lookup_keeps_the_error_message(journal_path):
    # The response is lost and the exchange has no such order: a failed order.
    info = SimpleNamespace(query_order_by_cloid=lambda *_args: {"status": "unknownOid"})
    executor = HyperliquidExecutor(_Reader(info=info), "BTC")
    executor.enabled = True
    executor._exchange = SimpleNamespace(market_open=_lost, update_leverage=lambda *a, **k: {"status": "ok"})
    result = executor.place_market_order(side="long", notional_usd=50.0, requested_leverage=2, reason="t")
    assert result["accepted"] is False
    assert result["order_error"]["type"] == "ConnectionError"
    completed = [e for e in _order_entries(journal_path) if e["payload"]["phase"] == "completed"][-1]
    message = completed["payload"]["outcome"]["order_error"]["message"]
    assert "connection reset by peer" in message and SECRET_KEY not in message and len(message) <= 300


def test_raised_order_error_entry_is_bounded_and_redacted(journal_path):
    executor = HyperliquidExecutor(_Reader(size=0.5, notional=50.0), "BTC")
    executor.enabled = True

    def explode(*_args, **_kwargs):
        raise RuntimeError(f"position lookup failed private_key={SECRET_KEY} " + "y" * 2000)

    executor.reader.get_position_snapshot = explode
    with pytest.raises(RuntimeError):
        executor.reduce_position("long", 0.5, "test_close")
    error = [e for e in _order_entries(journal_path, "close") if e["payload"]["phase"] == "error"][-1]
    assert error["payload"]["error_type"] == "RuntimeError"
    assert "position lookup failed" in error["payload"]["error"]
    assert SECRET_KEY not in error["payload"]["error"] and len(error["payload"]["error"]) <= 300
    # The requested entry already named the order the call would have placed.
    requested = [e for e in _order_entries(journal_path, "close") if e["payload"]["phase"] == "requested"][-1]
    assert requested["client_order_id"] and error["client_order_id"] == requested["client_order_id"]
