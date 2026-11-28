from __future__ import annotations

from fastapi.testclient import TestClient

from web_trade.backend.web_trade.api import create_app


class FakeService:
    def __init__(self):
        self.tpsl_calls = []

    def session(self):
        return {
            "network": "testnet",
            "account_address": "0x1234567890abcdef1234567890abcdef12345678",
            "account_address_masked": "0x1234...5678",
            "live_trading": False,
        }

    def markets(self):
        return [{"symbol": "BTC", "display_name": "BTC-USDC"}]

    def account(self):
        return {"positions": [], "open_orders": []}

    def account_history(self, window_days=90):
        return {
            "account_address": "0x1234567890abcdef1234567890abcdef12345678",
            "window_days": window_days,
            "trade_history": [{"coin": "BTC", "oid": 1}],
            "funding_history": [],
            "order_history": [],
        }

    def margin_limits(self, symbol, safety_buffer_usd=None):
        return {"enabled": True, "symbol": symbol, "max_add_margin_usd": 100.0, "max_remove_margin_usd": 50.0}

    def market_book(self, symbol):
        return {
            "symbol": symbol,
            "time": 1700000123000,
            "mid_price": 100.5,
            "bids": [{"price": 100.0, "size": 2.0, "total": 2.0, "orders": 3}],
            "asks": [{"price": 101.0, "size": 1.5, "total": 1.5, "orders": 2}],
        }

    def market_bars(self, symbol, resolution="1", from_s=None, to_s=None, count_back=None):
        return {
            "symbol": symbol,
            "resolution": resolution,
            "interval": "1m",
            "bars": [{"time": 1700000000, "open": 100.0, "high": 110.0, "low": 95.0, "close": 105.0, "volume": 12.5}],
            "no_data": False,
        }

    def favorite_markets(self):
        return [{"symbol": "BTC", "display_name": "BTC-USDC"}]

    def update_favorite_markets(self, symbols):
        return [{"symbol": symbol, "display_name": f"{symbol}-USDC"} for symbol in symbols if symbol == "BTC"]

    def place_order(self, **kwargs):
        return {"accepted": True, **kwargs}

    def set_position_tpsl(self, **kwargs):
        self.tpsl_calls.append(kwargs)
        return {"accepted": True, **kwargs}


def test_api_requires_bearer_token(monkeypatch):
    monkeypatch.setenv("WEB_ADMIN_TOKEN", "test-admin-token-0123456789abcdef")
    client = TestClient(create_app(service=FakeService()))

    unauthenticated = client.get("/api/session")
    authenticated = client.get("/api/session", headers={"Authorization": "Bearer test-admin-token-0123456789abcdef"})

    assert unauthenticated.status_code == 401
    assert authenticated.status_code == 200
    assert authenticated.json()["account_address"] is None
    assert authenticated.json()["account_address_masked"] == "0x1234...5678"


def test_api_exposes_margin_limits_and_order_route(monkeypatch):
    monkeypatch.setenv("WEB_ADMIN_TOKEN", "test-admin-token-0123456789abcdef")
    client = TestClient(create_app(service=FakeService()))
    headers = {"Authorization": "Bearer test-admin-token-0123456789abcdef"}

    limits = client.get("/api/positions/BTC/margin-limits", headers=headers)
    order = client.post(
        "/api/orders",
        headers=headers,
        json={
            "symbol": "BTC",
            "order_type": "market",
            "side": "long",
            "margin_usd": 200,
            "leverage": 5,
            "close_all": True,
        },
    )

    assert limits.status_code == 200
    assert limits.json()["max_add_margin_usd"] == 100.0
    assert order.status_code == 200
    assert order.json()["accepted"] is True
    assert order.json()["close_all"] is True


def test_api_exposes_position_tpsl_route(monkeypatch):
    monkeypatch.setenv("WEB_ADMIN_TOKEN", "test-admin-token-0123456789abcdef")
    service = FakeService()
    client = TestClient(create_app(service=service))

    response = client.post(
        "/api/positions/BTC/tpsl",
        headers={"Authorization": "Bearer test-admin-token-0123456789abcdef"},
        json={"take_profit_price": 105000, "stop_loss_price": 99000},
    )

    assert response.status_code == 200
    assert response.json()["accepted"] is True
    assert service.tpsl_calls == [
        {"symbol": "BTC", "take_profit_price": 105000.0, "stop_loss_price": 99000.0}
    ]


def test_api_exposes_market_book_route(monkeypatch):
    monkeypatch.setenv("WEB_ADMIN_TOKEN", "test-admin-token-0123456789abcdef")
    client = TestClient(create_app(service=FakeService()))

    response = client.get("/api/market/BTC/book", headers={"Authorization": "Bearer test-admin-token-0123456789abcdef"})

    assert response.status_code == 200
    assert response.json()["mid_price"] == 100.5
    assert response.json()["bids"][0]["total"] == 2.0


def test_api_exposes_account_history_without_real_address(monkeypatch):
    monkeypatch.setenv("WEB_ADMIN_TOKEN", "test-admin-token-0123456789abcdef")
    client = TestClient(create_app(service=FakeService()))

    response = client.get("/api/account/history?window_days=30", headers={"Authorization": "Bearer test-admin-token-0123456789abcdef"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["window_days"] == 30
    assert payload["trade_history"][0]["coin"] == "BTC"
    assert "account_address" not in payload


def test_api_exposes_tradingview_bars_route(monkeypatch):
    monkeypatch.setenv("WEB_ADMIN_TOKEN", "test-admin-token-0123456789abcdef")
    client = TestClient(create_app(service=FakeService()))

    response = client.get(
        "/api/market/BTC/bars?resolution=60&from=1700000000&to=1700003600&count_back=100",
        headers={"Authorization": "Bearer test-admin-token-0123456789abcdef"},
    )

    assert response.status_code == 200
    assert response.json()["symbol"] == "BTC"
    assert response.json()["resolution"] == "60"
    assert response.json()["bars"][0]["volume"] == 12.5


def test_api_exposes_file_backed_favorites_routes(monkeypatch):
    monkeypatch.setenv("WEB_ADMIN_TOKEN", "test-admin-token-0123456789abcdef")
    client = TestClient(create_app(service=FakeService()))
    headers = {"Authorization": "Bearer test-admin-token-0123456789abcdef"}

    before = client.get("/api/favorites/markets", headers=headers)
    after = client.put("/api/favorites/markets", headers=headers, json={"symbols": ["BTC", "DOGE"]})

    assert before.status_code == 200
    assert before.json()[0]["symbol"] == "BTC"
    assert after.status_code == 200
    assert after.json() == [{"symbol": "BTC", "display_name": "BTC-USDC"}]


def test_create_app_defers_default_service_initialization(monkeypatch):
    from web_trade.backend.web_trade import api as api_module

    calls = {"count": 0}

    class FailingService:
        def __init__(self):
            calls["count"] += 1
            raise RuntimeError("service initialized")

    monkeypatch.setattr(api_module, "WebTradeService", FailingService)
    application = api_module.create_app()
    assert application.title == "Private Hyperliquid Trade Web"
    assert calls["count"] == 0


TOKEN = "test-admin-token-0123456789abcdef"


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_weak_or_short_token_refuses_to_serve(monkeypatch):
    client = TestClient(create_app(service=FakeService()))
    for weak in ("change-this-token", "short-token"):
        monkeypatch.setenv("WEB_ADMIN_TOKEN", weak)
        response = client.get("/api/session", headers={"Authorization": f"Bearer {weak}"})
        assert response.status_code == 500
        assert "at least" in response.json()["detail"]


def test_repeated_failures_lock_the_client_out(monkeypatch):
    from web_trade.backend.web_trade.api import TokenAuth

    monkeypatch.setenv("WEB_ADMIN_TOKEN", TOKEN)
    clock = Clock()
    client = TestClient(create_app(service=FakeService(), token_auth=TokenAuth(max_failures=3, clock=clock)))
    for _ in range(3):
        assert client.get("/api/session", headers={"Authorization": "Bearer wrong"}).status_code == 401
    locked = client.get("/api/session", headers={"Authorization": f"Bearer {TOKEN}"})
    assert locked.status_code == 429
    assert int(locked.headers["Retry-After"]) > 0
    clock.now += 901
    assert client.get("/api/session", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200


def test_lockout_is_per_tunnel_client(monkeypatch):
    from web_trade.backend.web_trade.api import TokenAuth

    monkeypatch.setenv("WEB_ADMIN_TOKEN", TOKEN)
    client = TestClient(create_app(service=FakeService(), token_auth=TokenAuth(max_failures=2)))
    attacker = {"Authorization": "Bearer wrong", "CF-Connecting-IP": "203.0.113.9"}
    owner = {"Authorization": f"Bearer {TOKEN}", "CF-Connecting-IP": "198.51.100.7"}
    # TestClient connects from "testclient", so treat it as the tunnel's loopback peer.
    monkeypatch.setattr(TokenAuth, "client_key", staticmethod(lambda request: request.headers.get("cf-connecting-ip", "")))
    client.get("/api/session", headers=attacker)
    client.get("/api/session", headers=attacker)
    assert client.get("/api/session", headers={**attacker, "Authorization": f"Bearer {TOKEN}"}).status_code == 429
    assert client.get("/api/session", headers=owner).status_code == 200


def test_api_docs_are_off_by_default(monkeypatch):
    monkeypatch.setenv("WEB_ADMIN_TOKEN", TOKEN)
    monkeypatch.delenv("WEB_TRADE_ENABLE_DOCS", raising=False)
    client = TestClient(create_app(service=FakeService()))
    # With a built frontend, the SPA catch-all answers unknown paths with
    # index.html, so check content rather than only the status code.
    docs = client.get("/docs")
    assert docs.status_code == 404 or "swagger" not in docs.text.lower()
    schema = client.get("/openapi.json")
    assert schema.status_code == 404 or '"openapi"' not in schema.text
    monkeypatch.setenv("WEB_TRADE_ENABLE_DOCS", "true")
    enabled = TestClient(create_app(service=FakeService())).get("/openapi.json")
    assert enabled.status_code == 200 and enabled.json()["openapi"]
