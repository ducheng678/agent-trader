"""Review 7 (L6): web_trade journals the oauth2-proxy identity (only from the trusted proxy) and keys
its lockout on the forwarded client address the trusted proxy set, never on spoofable headers."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from market_agent.exchange import HyperliquidExecutor
from market_agent.execution.order_journal import OrderJournal
from web_trade.backend.tests.test_api import FakeService
from web_trade.backend.tests.test_p7_manual_order_trace import _Reader
from web_trade.backend.web_trade import api
from web_trade.backend.web_trade.api import TokenAuth, create_app
from web_trade.backend.web_trade.ledger import SyntheticPositionLedger
from web_trade.backend.web_trade.service import WebTradeService

TOKEN = "test-admin-token-0123456789abcdef"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
CADDY = ("172.20.0.5", 41000)
STRANGER = ("172.20.0.9", 41000)


@pytest.fixture(autouse=True)
def _token(monkeypatch):
    monkeypatch.setenv("WEB_ADMIN_TOKEN", TOKEN)
    monkeypatch.setenv("WEB_TRADE_OPERATOR", "static-operator")
    monkeypatch.setenv("WEB_TRADE_TRUSTED_PROXIES", "172.20.0.5/32")


def _client(peer: tuple, *, service: Any = None, auth: Any = None) -> TestClient:
    return TestClient(create_app(service=service or FakeService(), token_auth=auth), client=peer)


@pytest.fixture
def journaled(tmp_path, monkeypatch):
    def factory(reader: Any, symbol: str) -> HyperliquidExecutor:
        executor = HyperliquidExecutor(reader, symbol)
        executor.enabled = True
        executor._ensure_exchange = lambda: None
        executor._exchange = SimpleNamespace(
            market_open=lambda *a, **k: {"status": "ok", "response": {"data": {"statuses": [
                {"filled": {"totalSz": "0.5"}}]}}},
            update_leverage=lambda *a, **k: {"status": "ok"})
        return executor

    service = WebTradeService(reader=_Reader(), ledger=SyntheticPositionLedger(tmp_path / "positions.json"),
                              executor_factory=factory, favorites_path=tmp_path / "favorites.json")

    def order(peer: tuple, headers: dict) -> tuple:
        response = _client(peer, service=service).post(
            "/api/orders", headers={**AUTH, **headers},
            json={"symbol": "BTC", "order_type": "market", "side": "long", "margin_usd": 50.0, "leverage": 2})
        entries = list(OrderJournal(tmp_path / "journal" / "orders.jsonl").iter_entries())
        return response, entries

    return order


# --------------------------------------------------------------------------- identity


@pytest.mark.parametrize("header", ["X-Forwarded-Email", "X-Auth-Request-User", "X-Auth-Request-Email"])
def test_manual_order_is_journaled_with_the_proxy_identity(journaled, header):
    response, entries = journaled(CADDY, {header: "Alice@Example.com"})
    assert response.status_code == 200, response.text
    intents = [entry for entry in entries if entry["kind"] == "intent"]
    assert intents[-1]["payload"]["operator"] == "alice@example.com"
    assert entries[-1]["kind"] == "note" and entries[-1]["payload"]["operator"] == "alice@example.com"


def test_identity_header_from_an_untrusted_peer_is_ignored(journaled):
    response, entries = journaled(STRANGER, {"X-Forwarded-Email": "mallory@example.com"})
    assert response.status_code == 200
    operators = {entry["payload"].get("operator") for entry in entries if entry["kind"] in {"intent", "note"}}
    assert operators == {"static-operator"}


def test_without_a_trusted_proxy_configured_no_header_is_believed(journaled, monkeypatch):
    monkeypatch.delenv("WEB_TRADE_TRUSTED_PROXIES")
    response, entries = journaled(CADDY, {"X-Forwarded-Email": "mallory@example.com"})
    assert response.status_code == 200
    assert {entry["payload"].get("operator") for entry in entries if entry["kind"] == "intent"} == {"static-operator"}


def test_strict_mode_behind_the_proxy_requires_the_identity(monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    assert _client(CADDY).get("/api/session", headers=AUTH).status_code == 401
    assert _client(STRANGER).get("/api/session", headers={**AUTH, "X-Forwarded-Email": "a@b.c"}).status_code == 401
    ok = _client(CADDY).get("/api/session", headers={**AUTH, "X-Auth-Request-User": "alice"})
    assert ok.status_code == 200


def test_malformed_identity_is_refused():
    response = _client(CADDY).get("/api/session", headers={**AUTH, "X-Forwarded-Email": "alice bob;drop"})
    assert response.status_code == 401


def test_trusted_proxies_accept_host_names(monkeypatch):
    monkeypatch.setenv("WEB_TRADE_TRUSTED_PROXIES", "localhost")
    networks = api.trusted_proxy_networks()
    assert any(str(network.network_address) in {"127.0.0.1", "::1"} for network in networks)


# --------------------------------------------------------------------------- lockout key


def _request(peer: str, headers: dict) -> Any:
    raw = [(name.lower().encode(), value.encode()) for name, value in headers.items()]
    from starlette.requests import Request

    return Request({"type": "http", "headers": raw, "client": (peer, 1234), "method": "GET", "path": "/"})


def test_lockout_key_uses_the_forwarded_client_only_from_the_trusted_proxy():
    via_caddy = _request("172.20.0.5", {"X-Forwarded-For": "203.0.113.9", "X-Auth-Request-User": "alice"})
    assert TokenAuth.client_key(via_caddy) == "203.0.113.9|alice"
    # A client-supplied X-Forwarded-For before Caddy's own entry is not the client.
    chained = _request("172.20.0.5", {"X-Forwarded-For": "198.51.100.1, 203.0.113.9"})
    assert TokenAuth.client_key(chained) == "203.0.113.9"
    # From any other peer the headers are spoofable and ignored.
    spoofed = _request("172.20.0.9", {"X-Forwarded-For": "203.0.113.9", "X-Auth-Request-User": "alice"})
    assert TokenAuth.client_key(spoofed) == "172.20.0.9"


def test_cf_connecting_ip_is_never_trusted(monkeypatch):
    monkeypatch.setenv("WEB_TRADE_TRUSTED_PROXIES", "127.0.0.1")
    loopback = _request("127.0.0.1", {"CF-Connecting-IP": "203.0.113.50"})
    assert TokenAuth.client_key(loopback) == "127.0.0.1"


def test_one_clients_failures_behind_caddy_do_not_lock_out_the_others():
    auth = TokenAuth(max_failures=2)
    attacker = {"Authorization": "Bearer wrong", "X-Forwarded-For": "203.0.113.9", "X-Auth-Request-User": "mallory"}
    owner = {**AUTH, "X-Forwarded-For": "198.51.100.7", "X-Auth-Request-User": "alice"}
    client = _client(CADDY, auth=auth)
    assert client.get("/api/session", headers=attacker).status_code == 401
    assert client.get("/api/session", headers=attacker).status_code == 401
    assert client.get("/api/session", headers={**attacker, "Authorization": f"Bearer {TOKEN}"}).status_code == 429
    assert client.get("/api/session", headers=owner).status_code == 200


def test_spoofed_forwarded_for_cannot_dodge_the_lockout():
    auth = TokenAuth(max_failures=2)
    client = _client(STRANGER, auth=auth)
    for index in range(2):
        client.get("/api/session", headers={"Authorization": "Bearer wrong", "X-Forwarded-For": f"10.9.9.{index}"})
    locked = client.get("/api/session", headers={**AUTH, "X-Forwarded-For": "10.9.9.99"})
    assert locked.status_code == 429
