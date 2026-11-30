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


def _order(client: TestClient, **extra: Any):
    payload = {"symbol": "BTC", "order_type": "market", "side": "long", "margin_usd": 50.0, "leverage": 2}
    payload.update(extra)
    return client.post("/api/orders", headers=AUTH, json=payload)


def test_strict_mode_manual_order_passes_the_trace_check_and_is_journaled_with_the_operator(
        placed, monkeypatch, tmp_path):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    # The order arrives on a request thread with no trace bound at all.
    token = structured_logging.set_trace_id("")
    try:
        response = _order(placed.client, stop_price=95.0)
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


def test_strict_mode_refuses_a_risk_increasing_manual_order_without_a_stop(placed, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    response = _order(placed.client)
    assert response.status_code == 400
    assert "stop_price is required" in response.json()["detail"]
    assert placed.calls == []


def test_manual_stop_on_the_wrong_side_of_the_entry_is_refused(placed):
    response = _order(placed.client, stop_price=105.0)
    assert response.status_code == 400
    assert placed.calls == []


def test_manual_stop_reaches_the_pre_trade_planned_loss_guard(placed, monkeypatch, tmp_path):
    """With the planned-loss limit on, the manual order's stop is what the guard measures."""
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.setenv("RISK_MAX_PLANNED_LOSS_TO_EQUITY", "0.01")
    response = _order(placed.client, stop_price=95.0)
    assert response.status_code == 200, response.text
    assert response.json()["stop_price"] == 95.0
    assert placed.calls == ["open"]
    decisions = [entry["payload"] for entry in OrderJournal(tmp_path / "journal" / "orders.jsonl").iter_entries()
                 if entry["kind"] == "risk_decision"]
    assert decisions and all(d["decision"]["allowed"] for d in decisions)
    assert decisions[0]["inputs"]["stop_price"] == 95.0
    checks = {c["name"]: c for c in decisions[0]["decision"]["limits_checked"]}
    assert checks["max_planned_loss_to_equity"]["passed"] is True


def test_strict_mode_reduce_only_order_needs_no_stop(placed, monkeypatch):
    """Exits stay available: a reduce-only order is never refused for a missing stop."""
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    snapshot = {"symbol": "BTC", "size": 1.0, "side": "long", "account_equity_usd": 100000.0, "notional_usd": 100.0,
                "mid_price": 100.0, "available_margin_usd": 5000.0}
    monkeypatch.setattr(_Reader, "get_position_snapshot", lambda self, symbol, **kwargs: dict(snapshot))
    response = _order(placed.client, side="short", reduce_only=True, close_all=True)
    assert response.status_code == 200, response.text


def test_strict_mode_leverage_rebalance_without_a_stop_is_refused_before_the_close(placed, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    snapshot = {"symbol": "BTC", "size": 1.0, "side": "long", "account_equity_usd": 100000.0, "notional_usd": 100.0,
                "mid_price": 100.0, "leverage": 2.0, "margin_used": 50.0, "max_leverage": 20}
    monkeypatch.setattr(_Reader, "get_position_snapshot", lambda self, symbol, **kwargs: dict(snapshot))
    response = placed.client.post("/api/positions/BTC/leverage", headers=AUTH, json={"leverage": 4})
    assert response.status_code == 400
    assert "stop_price is required" in response.json()["detail"]
    assert placed.calls == []


def test_remote_signer_mode_signs_through_the_signer_client_and_loads_no_key(tmp_path, monkeypatch):
    """SAFE-03: with HL_SIGNER=remote web_trade's executor never loads a key; the signer client signs."""
    from market_agent.execution.gateway import orders as gateway_orders
    from market_agent.execution.signer import client as signer_client

    monkeypatch.setenv("WEB_ADMIN_TOKEN", TOKEN)
    monkeypatch.setenv("HL_SIGNER", "remote")
    monkeypatch.setenv("HYPERLIQUID_NETWORK", "testnet")
    monkeypatch.delenv("HL_SECRET_KEY", raising=False)
    monkeypatch.delenv("HL_SECRET_KEY_FILE", raising=False)

    def no_key(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("web_trade loaded a signing key with HL_SIGNER=remote")

    monkeypatch.setattr(gateway_orders, "load_signing_key", no_key)
    remote_wallet = SimpleNamespace(address="0x9999999999999999999999999999999999999999")
    monkeypatch.setattr(signer_client.RemoteSigner, "from_env", classmethod(lambda cls, env=None: remote_wallet))
    built: list = []

    class FakeExchange:
        def __init__(self, wallet: Any, base: Any, **kwargs: Any) -> None:
            built.append(wallet)

        def market_open(self, *args: Any, **kwargs: Any) -> dict:
            return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "0.5"}}]}}}

        def update_leverage(self, *args: Any, **kwargs: Any) -> dict:
            return {"status": "ok"}

    monkeypatch.setattr(signer_client, "gateway_exchange_class", lambda: FakeExchange)
    reader = _Reader()
    reader.base = "https://api.hyperliquid-testnet.xyz"  # type: ignore[attr-defined]

    def factory(reader_: Any, symbol: str) -> HyperliquidExecutor:
        executor = HyperliquidExecutor(reader_, symbol)
        executor.enabled = True
        return executor

    service = WebTradeService(reader=reader, ledger=SyntheticPositionLedger(tmp_path / "positions.json"),
                              executor_factory=factory, favorites_path=tmp_path / "favorites.json")
    response = _order(TestClient(create_app(service=service)))
    assert response.status_code == 200, response.text
    assert built == [remote_wallet]


def test_web_trade_refuses_to_start_holding_a_key_in_remote_mode(monkeypatch):
    from web_trade.backend.web_trade.api import signer_problems

    monkeypatch.setenv("HL_SIGNER", "remote")
    monkeypatch.setenv("HL_SECRET_KEY", "0x" + "1" * 64)
    assert any("HL_SECRET_KEY must not be set" in problem for problem in signer_problems())
    monkeypatch.delenv("HL_SECRET_KEY")
    assert signer_problems() == []
    # Strict live mode requires the remote signer.
    monkeypatch.setenv("HL_SIGNER", "local")
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "true")
    assert any("HL_SIGNER=remote is required" in problem for problem in signer_problems())
    with pytest.raises(RuntimeError, match="refuses to start"):
        with TestClient(create_app(service=SimpleNamespace())):
            pass
