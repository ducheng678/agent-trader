"""Review 7 (M6): the stop a risk-increasing manual order carries is placed on the exchange after the
fill (reduce-only, through the gateway); when it cannot be placed the position is closed and journaled."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from market_agent.exchange import HyperliquidExecutor
from market_agent.execution.order_journal import OrderJournal
from web_trade.backend.tests.test_trade_service import FakeExecutor, FakeReader
from web_trade.backend.web_trade.ledger import SyntheticPositionLedger
from web_trade.backend.web_trade.service import PROTECTIVE_STOP_LEG, WebTradeService


class StopRejectExecutor(FakeExecutor):
    def place_reduce_only_tpsl_order(self, **kwargs):
        self.calls.append(("place_reduce_only_tpsl_order", kwargs))
        return {"accepted": False, "message": "Exchange rejected reduce-only trigger order."}


class StopRaisesExecutor(FakeExecutor):
    def place_reduce_only_tpsl_order(self, **kwargs):
        self.calls.append(("place_reduce_only_tpsl_order", kwargs))
        raise TimeoutError("signer did not answer")


class DryRunExecutor(FakeExecutor):
    def __init__(self, reader, symbol):
        super().__init__(reader, symbol)
        self.enabled = False


def _service(tmp_path: Path, executor_class: Any = FakeExecutor, reader: Any = None) -> WebTradeService:
    FakeExecutor.instances.clear()
    return WebTradeService(reader=reader or FakeReader(), ledger=SyntheticPositionLedger(tmp_path / "ledger.json"),
                           executor_factory=executor_class, favorites_path=tmp_path / "favorites.json")


def _calls(name: str) -> list:
    return [call for executor in FakeExecutor.instances for call in executor.calls if call[0] == name]


def _journal(tmp_path: Path) -> list:
    path = tmp_path / "journal" / "orders.jsonl"
    return list(OrderJournal(path).iter_entries()) if path.exists() else []


def test_market_entry_places_a_reduce_only_stop_for_the_filled_position(tmp_path):
    service = _service(tmp_path)
    response = service.place_order(symbol="BTC", order_type="market", side="long", margin_usd=100.0, leverage=2,
                                   stop_price=95000.0)
    assert response["accepted"] is True
    [stop] = _calls("place_reduce_only_tpsl_order")
    assert stop[1] == {"side": "long", "close_size": 0.1, "trigger_price": 95000.0, "tpsl": "sl",
                       "plan_name": "web_trade", "leg_name": PROTECTIVE_STOP_LEG}
    assert response["protective_stop"]["status"] == "placed"
    assert _calls("close_position") == []


@pytest.mark.parametrize("executor_class", [StopRejectExecutor, StopRaisesExecutor], ids=["rejected", "raises"])
def test_stop_that_cannot_be_placed_closes_the_position_and_is_journaled(tmp_path, executor_class):
    service = _service(tmp_path, executor_class)
    response = service.place_order(symbol="BTC", order_type="market", side="long", margin_usd=100.0, leverage=2,
                                   stop_price=95000.0)
    assert response["accepted"] is False and response["stage"] == "stop_placement_failed"
    assert response["protective_stop"]["status"] == "failed_flattened"
    assert response["protective_stop"]["flattened"] is True
    assert "could not be placed" in response["message"]
    assert _calls("close_position") == [("close_position", "long", "web_stop_placement_failed_flatten")]
    notes = [entry["payload"] for entry in _journal(tmp_path) if entry["kind"] == "note"]
    failure = next(note for note in notes if note.get("event") == "web_trade_stop_placement_failed_flattened")
    assert failure["symbol"] == "BTC" and failure["stop_price"] == 95000.0 and failure["flattened"] is True


def test_reverse_places_the_stop_on_the_new_side(tmp_path):
    service = _service(tmp_path)
    response = service.place_order(symbol="BTC", order_type="market", side="short", margin_usd=100.0, leverage=2,
                                   position_action="reverse", stop_price=106000.0)
    assert response["accepted"] is True
    [stop] = _calls("place_reduce_only_tpsl_order")
    assert stop[1]["side"] == "short" and stop[1]["trigger_price"] == 106000.0 and stop[1]["tpsl"] == "sl"
    assert stop[1]["close_size"] == 0.05  # the reversed position's size
    assert response["protective_stop"]["status"] == "placed"


def test_leverage_rebalance_places_the_stop_after_the_reopen(tmp_path):
    service = _service(tmp_path)
    response = service.rebalance_leverage("BTC", 5, stop_price=95000.0)
    assert response["accepted"] is True and response["stage"] == "complete"
    executor = FakeExecutor.instances[-1]
    names = [call[0] for call in executor.calls]
    assert names.index("execute_position_target") < names.index("place_reduce_only_tpsl_order")
    assert response["protective_stop"]["status"] == "placed"


def test_leverage_rebalance_flattens_when_the_stop_fails(tmp_path):
    service = _service(tmp_path, StopRejectExecutor)
    response = service.rebalance_leverage("BTC", 5, stop_price=95000.0)
    assert response["accepted"] is False and response["stage"] == "stop_placement_failed"
    closes = _calls("close_position")
    assert closes[-1] == ("close_position", "long", "web_stop_placement_failed_flatten")


def test_dry_run_places_nothing(tmp_path):
    service = _service(tmp_path, DryRunExecutor)
    response = service.place_order(symbol="BTC", order_type="market", side="long", margin_usd=100.0, leverage=2,
                                   stop_price=95000.0)
    assert response["protective_stop"]["status"] == "dry_run"
    assert _calls("place_reduce_only_tpsl_order") == [] and _calls("close_position") == []


def test_resting_limit_entry_without_a_fill_is_reported_pending(tmp_path):
    reader = FakeReader()
    reader.snapshot = {**reader.snapshot, "side": "flat", "size": 0.0, "notional_usd": 0.0}
    service = _service(tmp_path, reader=reader)
    response = service.place_order(symbol="BTC", order_type="limit", side="long", margin_usd=100.0, leverage=2,
                                   limit_price=99000.0, stop_price=95000.0)
    assert response["accepted"] is True
    assert response["protective_stop"]["status"] == "pending_fill"
    assert _calls("place_reduce_only_tpsl_order") == [] and _calls("close_position") == []
    assert any(entry["payload"].get("event") == "web_trade_protective_stop_pending_fill"
               for entry in _journal(tmp_path) if entry["kind"] == "note")


def test_reduce_only_orders_place_no_stop(tmp_path):
    service = _service(tmp_path)
    response = service.place_order(symbol="BTC", order_type="market", side="short", margin_usd=100.0, leverage=2,
                                   reduce_only=True, close_all=True, stop_price=95000.0)
    assert "protective_stop" not in response
    assert _calls("place_reduce_only_tpsl_order") == []


def test_real_gateway_places_a_reduce_only_trigger_stop(tmp_path, monkeypatch):
    """End to end through HyperliquidExecutor: the stop is an exchange trigger order with reduce_only."""
    orders: list = []

    class Reader:
        account_address = "0x1234567890abcdef1234567890abcdef12345678"
        network = "testnet"

        def __init__(self) -> None:
            self.size = 0.0

        def get_position_snapshot(self, symbol: str, **kwargs: Any) -> dict:
            side = "long" if self.size > 0 else ""
            return {"symbol": symbol, "size": self.size, "side": side, "account_equity_usd": 100000.0,
                    "notional_usd": self.size * 100.0, "mid_price": 100.0, "available_margin_usd": 5000.0,
                    "entry_price": 100.0 if self.size else 0.0}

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

    reader = Reader()

    def factory(rest: Any, symbol: str) -> HyperliquidExecutor:
        executor = HyperliquidExecutor(rest, symbol)
        executor.enabled = True
        executor._ensure_exchange = lambda: None

        def market_open(*args: Any, **kwargs: Any) -> dict:
            reader.size = 1.0
            return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "1.0"}}]}}}

        def order(*args: Any, **kwargs: Any) -> dict:
            orders.append((args, kwargs))
            return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 7}}]}}}

        executor._exchange = SimpleNamespace(market_open=market_open, order=order,
                                             update_leverage=lambda *a, **k: {"status": "ok"})
        return executor

    service = WebTradeService(reader=reader, ledger=SyntheticPositionLedger(tmp_path / "positions.json"),
                              executor_factory=factory, favorites_path=tmp_path / "favorites.json")
    response = service.place_order(symbol="BTC", order_type="market", side="long", margin_usd=50.0, leverage=2,
                                   stop_price=95.0)
    assert response["protective_stop"]["status"] == "placed", response
    [(args, kwargs)] = orders
    assert kwargs["reduce_only"] is True
    assert args[1] is False  # a sell closes the long
    assert args[4]["trigger"]["tpsl"] == "sl" and float(args[4]["trigger"]["triggerPx"]) == 95.0
