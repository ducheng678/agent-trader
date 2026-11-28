"""Review 3: exits, cancels, closes, flatten and halt never depend on the policy loading."""

from __future__ import annotations

from types import SimpleNamespace

from market_agent.exchange import HyperliquidExecutor
from market_agent.execution import emergency
from market_agent.execution.risk_guard import HaltSwitch


class _Reader:
    account_address = "0x0"

    def get_all_positions(self):
        return {"positions": [{"symbol": "BTC", "size": 0.5, "side": "long", "notional_usd": 50000.0}]}

    def get_position_snapshot(self, symbol, **kwargs):
        return {"symbol": symbol, "size": 0.5, "side": "long", "notional_usd": 50000.0, "account_equity_usd": 1e5,
                "mid_price": 100000.0}

    def get_frontend_open_orders(self, *args, **kwargs):
        return [{"coin": "BTC", "oid": 7, "reduceOnly": True}]

    def get_open_orders(self, *args, **kwargs):
        return []

    def get_sz_decimals(self, symbol):
        return 4

    def get_mid_price(self, symbol):
        return 100000.0

    def get_market_spec(self, symbol):
        return {"max_leverage": 20, "only_isolated": False}

    def __getattr__(self, name):
        return lambda *args, **kwargs: []


def _refusing_policy(monkeypatch, tmp_path):
    # The live preset refuses any RISK_* override, so the policy never loads.
    monkeypatch.setenv("SECURITY_POLICY_PRESET", "live")
    monkeypatch.setenv("RISK_MAX_LEVERAGE", "3")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "true")
    monkeypatch.setenv("HYPERLIQUID_NETWORK", "mainnet")
    monkeypatch.setenv("TRADING_HALT_PATH", str(tmp_path / "halt.json"))


def _executor(reader, symbol, calls):
    executor = HyperliquidExecutor(reader, symbol)
    executor._ensure_exchange = lambda: None
    ok = {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "0.5"}}]}}}
    executor._exchange = SimpleNamespace(
        market_close=lambda *a, **k: calls.append("close") or ok,
        cancel=lambda *a, **k: calls.append("cancel") or {"status": "ok", "response": {"data": {"statuses": ["success"]}}},
        market_open=lambda *a, **k: calls.append("open") or ok,
        update_leverage=lambda *a, **k: {"status": "ok"},
    )
    return executor


def test_executor_constructs_without_loading_the_policy(monkeypatch, tmp_path):
    _refusing_policy(monkeypatch, tmp_path)
    executor = HyperliquidExecutor(_Reader(), "BTC")
    assert executor.risk_guard is None


def test_flatten_closes_and_cancels_with_a_refused_policy(monkeypatch, tmp_path):
    _refusing_policy(monkeypatch, tmp_path)
    reader = _Reader()
    calls: list = []
    cache: dict = {}

    def executor_for(symbol):
        if symbol not in cache:
            cache[symbol] = _executor(reader, symbol, calls)
        return cache[symbol]

    out = emergency.flatten(reader, reason="probe", executor_for=executor_for)
    assert out["halt"]["halted"] is True
    assert HaltSwitch(str(tmp_path / "halt.json")).status()["halted"] is True
    assert "cancel" in calls and "close" in calls
    assert out["closed"] and out["cancelled"]
    assert not [item for item in out["failed"] if item.get("stage") != "cancel"]


def test_risk_increase_fails_closed_with_a_refused_policy(monkeypatch, tmp_path):
    _refusing_policy(monkeypatch, tmp_path)
    calls: list = []
    executor = _executor(_Reader(), "ETH", calls)
    result = executor.place_market_order(side="long", notional_usd=50.0, requested_leverage=2, reason="test")
    assert result["accepted"] is False
    assert result["risk_guard"]["code"] == "policy_unavailable"
    assert "open" not in calls


def test_ambiguous_order_halt_works_without_the_policy(monkeypatch, tmp_path):
    _refusing_policy(monkeypatch, tmp_path)
    executor = HyperliquidExecutor(_Reader(), "BTC")
    halt = executor._halt_switch().halt("probe", actor="test")
    assert halt["halted"] is True
