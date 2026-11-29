"""SAFE-06: every web_trade request that can place an order runs under its own trace id,
with an origin record (``origin: manual`` and the authenticated operator) in the order journal."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from market_agent.exchange import HyperliquidExecutor
from market_agent.execution.order_journal import OrderJournal
from market_agent.ops import structured_logging
from web_trade.backend.web_trade.api import TRACE_HEADER, create_app
from web_trade.backend.web_trade.ledger import SyntheticPositionLedger
from web_trade.backend.web_trade.service import WebTradeService

TOKEN = "test-admin-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class _Reader:
    account_address = "0x1234567890abcdef1234567890abcdef12345678"
    network = "testnet"

    def get_position_snapshot(self, symbol: str, **kwargs: Any) -> dict:
        return {"symbol": symbol, "size": 0.0, "side": "", "account_equity_usd": 100000.0, "notional_usd": 0.0,
                "mid_price": 100.0, "available_margin_usd": 5000.0}

    def get_market_catalog(self) -> dict:
        return {"BTC": {"symbol": "BTC", "display_name": "BTC-USDC", "max_leverage": 20, "only_isolated": False}}

    def get_sz_decimals(self, symbol: str) -> int:
        return 4

    def get_mid_price(self, symbol: str) -> float:
        return 100.0

    def get_mids(self, ttl_seconds: float = 2.0, dex: str = "") -> dict:
        return {"BTC": "100"}

    def get_market_spec(self, symbol: str) -> dict:
        return {"max_leverage": 20, "only_isolated": False}


@pytest.fixture
def placed(tmp_path, monkeypatch):
    monkeypatch.setenv("WEB_ADMIN_TOKEN", TOKEN)
    monkeypatch.setenv("WEB_TRADE_OPERATOR", "alice")
    calls: list = []
    traces: list = []

    def factory(reader: Any, symbol: str) -> HyperliquidExecutor:
        executor = HyperliquidExecutor(reader, symbol)
        executor.enabled = True
        executor._ensure_exchange = lambda: None

        def market_open(*args: Any, **kwargs: Any) -> dict:
            calls.append("open")
            traces.append(structured_logging.get_trace_id())
            return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "0.5"}}]}}}

        executor._exchange = SimpleNamespace(market_open=market_open, update_leverage=lambda *a, **k: {"status": "ok"})
        return executor

    service = WebTradeService(reader=_Reader(), ledger=SyntheticPositionLedger(tmp_path / "positions.json"),
                              executor_factory=factory, favorites_path=tmp_path / "favorites.json")
    client = TestClient(create_app(service=service))
    return SimpleNamespace(client=client, calls=calls, traces=traces)


def _order(client: TestClient):
    return client.post("/api/orders", headers=AUTH,
                       json={"symbol": "BTC", "order_type": "market", "side": "long", "margin_usd": 50.0,
                             "leverage": 2})


def test_strict_mode_manual_order_passes_the_trace_check_and_is_journaled_with_the_operator(
        placed, monkeypatch, tmp_path):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    # The order arrives on a request thread with no trace bound at all.
    token = structured_logging.set_trace_id("")
    try:
        response = _order(placed.client)
    finally:
        structured_logging.reset_trace_id(token)
    assert response.status_code == 200, response.text
    body = response.json()
    trace_id = response.headers[TRACE_HEADER]
    assert len(trace_id) == 32
    assert not body["result"].get("untraced_refused"), body
    entries = list(OrderJournal(tmp_path / "journal" / "orders.jsonl").iter_entries())
    kinds = [entry["kind"] for entry in entries]
    assert "untraced_order_refused" not in kinds
    origin = next(entry for entry in entries if entry["kind"] == "intent")
    assert origin["trace_id"] == trace_id
    assert origin["payload"]["origin"] == "manual" and origin["payload"]["operator"] == "alice"
    assert origin["payload"]["request"]["symbol"] == "BTC"
    # The gateway's own entries for this order carry the same trace.
    assert all(entry["trace_id"] == trace_id for entry in entries)
    outcome = entries[-1]
    assert outcome["kind"] == "note" and outcome["payload"]["status"] == "completed"
    assert outcome["payload"]["operator"] == "alice"
    # It reached the (mocked) exchange, under the request's trace.
    assert placed.calls == ["open"] and placed.traces == [trace_id]
    assert {"order", "risk_decision"} <= set(kinds)


def test_each_request_gets_its_own_trace(placed):
    first, second = _order(placed.client), _order(placed.client)
    assert first.headers[TRACE_HEADER] != second.headers[TRACE_HEADER]
    assert placed.calls == ["open", "open"]
    assert placed.traces == [first.headers[TRACE_HEADER], second.headers[TRACE_HEADER]]


def test_unauthenticated_request_writes_nothing(placed, tmp_path):
    response = placed.client.post("/api/orders", json={"symbol": "BTC", "order_type": "market", "side": "long",
                                                       "margin_usd": 50.0, "leverage": 2})
    assert response.status_code == 401
    assert list(OrderJournal(tmp_path / "journal" / "orders.jsonl").iter_entries()) == []


def test_strict_mode_refuses_when_the_origin_cannot_be_journaled(placed, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.setenv("ORDER_JOURNAL_KEY_FILE", "/nonexistent/key")
    response = _order(placed.client)
    assert response.status_code == 503
    assert placed.calls == []


def test_rejected_request_records_the_outcome(placed, tmp_path):
    response = placed.client.post("/api/orders", headers=AUTH,
                                  json={"symbol": "BTC", "order_type": "stop", "side": "long", "margin_usd": 5.0})
    assert response.status_code == 400
    entries = list(OrderJournal(tmp_path / "journal" / "orders.jsonl").iter_entries())
    assert [entry["kind"] for entry in entries] == ["intent", "note"]
    assert entries[1]["payload"] == {"origin": "manual", "operator": "alice", "surface": "web_trade",
                                     "action": "place_order", "status": "rejected", "http_status": 400}
