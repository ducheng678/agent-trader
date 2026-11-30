"""HyperliquidExecutor order primitives against a fake exchange.

Covers order placement, qty backoff, partial fills, lost responses, cancels,
modifies, reduce-only TP/SL legs, leverage updates and exposure targeting.
Reduce-only orders must travel the protective rate-limit lane and stay
reduce-only; risk increases go through the pre-trade guard and the order lane.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import eth_account
import pytest

from market_agent.exchange import HyperliquidExecutor
from market_agent.execution.order_journal import OrderJournal
from market_agent.execution.risk_guard import HaltSwitch
from market_agent.models import ManagementDecision, StrategyDecision
from market_agent.ops import rate_limit

ACCOUNT = "0x" + "34" * 20
OK_FILL = {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"filled": {"totalSz": "1.0", "avgPx": "100"}}]}}}


def _filled(size: str) -> Dict[str, Any]:
    return {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"filled": {"totalSz": size}}]}}}


def _resting(oid: int, cloid: str = "") -> Dict[str, Any]:
    return {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"resting": {"oid": oid, "cloid": cloid}}]}}}


def _err(text: str) -> Dict[str, Any]:
    return {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"error": text}]}}}


class _Reader:
    account_address = ACCOUNT
    base = "https://api.hyperliquid-testnet.xyz"

    def __init__(self, *, size: float = 0.0, mid: Optional[float] = 100.0, sz_decimals: int = 3,
                 max_leverage: int = 20, only_isolated: bool = False, leverage: float = 0.0) -> None:
        self.snapshot: Dict[str, Any] = {
            "symbol": "BTC", "size": size, "side": "long" if size > 0 else "short" if size < 0 else "flat",
            "notional_usd": abs(size) * float(mid or 100.0), "account_equity_usd": 100_000.0, "mid_price": mid,
            "leverage": leverage, "only_isolated": only_isolated, "margin_used": 0.0,
        }
        self.mid = mid
        self.sz_decimals = sz_decimals
        self.spec = {"max_leverage": max_leverage, "only_isolated": only_isolated}
        self.info: Any = None
        self.snapshot_reads = 0

    def get_position_snapshot(self, symbol: str, **kwargs: Any) -> Dict[str, Any]:
        self.snapshot_reads += 1
        return dict(self.snapshot)

    def get_all_positions(self) -> Dict[str, Any]:
        return {"known": True, "positions": []}

    def get_mid_price(self, symbol: str) -> Optional[float]:
        return self.mid

    def get_sz_decimals(self, symbol: str) -> int:
        return self.sz_decimals

    def get_market_spec(self, symbol: str) -> Dict[str, Any]:
        return dict(self.spec)

    def get_info_client(self) -> Any:
        return self.info


class _Exchange:
    """Records every SDK call; ``answers[name]`` is a value, a list of answers in turn, or an exception."""

    def __init__(self, **answers: Any) -> None:
        self.answers = answers
        self.calls: List[tuple] = []

    def _answer(self, name: str, default: Any) -> Any:
        answer = self.answers.get(name, default)
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def market_open(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("market_open", args, kwargs))
        return self._answer("market_open", OK_FILL)

    def market_close(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("market_close", args, kwargs))
        return self._answer("market_close", OK_FILL)

    def order(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("order", args, kwargs))
        return self._answer("order", _resting(11))

    def cancel(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("cancel", args, kwargs))
        return self._answer("cancel", {"status": "ok", "response": {"data": {"statuses": ["success"]}}})

    def bulk_cancel(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("bulk_cancel", args, kwargs))
        return self._answer("bulk_cancel", {"status": "ok", "response": {"data": {"statuses": ["success"]}}})

    def bulk_cancel_by_cloid(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("bulk_cancel_by_cloid", args, kwargs))
        return self._answer("bulk_cancel_by_cloid", {"status": "ok", "response": {"data": {"statuses": ["success"]}}})

    def bulk_modify_orders_new(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("bulk_modify_orders_new", args, kwargs))
        return self._answer("bulk_modify_orders_new", {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 99}}]}}})

    def update_leverage(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("update_leverage", args, kwargs))
        return self._answer("update_leverage", {"status": "ok"})

    def update_isolated_margin(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("update_isolated_margin", args, kwargs))
        return self._answer("update_isolated_margin", {"status": "ok"})

    def names(self) -> List[str]:
        return [call[0] for call in self.calls]


@pytest.fixture
def lanes(monkeypatch):
    seen: List[tuple] = []
    monkeypatch.setattr(rate_limit, "acquire_exchange", lambda lane, **kw: seen.append((kw.get("label"), lane)) or 0.0)
    return seen


@pytest.fixture
def live(monkeypatch, tmp_path):
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "true")
    monkeypatch.setenv("HYPERLIQUID_NETWORK", "testnet")
    return tmp_path


def _executor(reader: _Reader, exchange: Optional[_Exchange] = None, *, tmp_path: Any = None) -> HyperliquidExecutor:
    executor = HyperliquidExecutor(reader, "BTC")
    if tmp_path is not None:
        executor.order_journal = OrderJournal(tmp_path / "journal.jsonl")
    if exchange is not None:
        executor._exchange = exchange
    return executor


def _journal_phases(executor: HyperliquidExecutor) -> List[tuple]:
    journal = executor.order_journal
    return [(entry["kind"], entry["payload"].get("phase")) for entry in journal.iter_entries()]


# --------------------------------------------------------------------------- market orders


def test_market_order_dry_run_sizes_but_never_touches_the_exchange(monkeypatch):
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    exchange = _Exchange()
    executor = _executor(_Reader(), exchange)
    result = executor.place_market_order(side="LONG", notional_usd=250.0, requested_leverage=3, reason="t")
    assert result["mode"] == "dry_run" and "dry-run" in result["message"]
    assert result["requested_qty"] == 2.5 and result["mid_source"] == "fresh_mid_price"
    assert result["leverage_update"]["applied_leverage"] == 3
    assert exchange.calls == []


@pytest.mark.parametrize(
    "side,notional,mid,message",
    [("up", 100.0, 100.0, "Unsupported target side"), ("long", 0.0, 100.0, "non-positive order notional"),
     ("long", 100.0, None, "Could not fetch valid mid price"), ("long", 0.01, 100.0, "rounded to 0")],
)
def test_market_order_refuses_bad_inputs_before_any_send(live, lanes, side, notional, mid, message):
    exchange = _Exchange()
    executor = _executor(_Reader(mid=mid), exchange)
    result = executor.place_market_order(side=side, notional_usd=notional, requested_leverage=0, reason="t")
    assert result["accepted"] is False and message in result["message"]
    assert "market_open" not in exchange.names()


def test_live_market_order_fills_on_the_order_lane_and_is_journaled(live, lanes):
    exchange = _Exchange(market_open=_filled("1.0"))
    executor = _executor(_Reader(), exchange, tmp_path=live)
    result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=0, reason="t",
                                         execution_mid_price=100.0)
    assert result["accepted"] is True and result["partial_fill"] is False
    assert result["filled_qty"] == 1.0 and result["filled_notional_usd"] == 100.0
    assert result["mid_source"] == "execution_context"
    name, args, kwargs = exchange.calls[0]
    assert name == "market_open" and args[:3] == ("BTC", True, 1.0) and kwargs["cloid"] is not None
    assert ("market_open", rate_limit.ORDER) in lanes
    phases = _journal_phases(executor)
    assert ("order", "requested") in phases and ("order", "completed") in phases


def test_market_order_reports_a_partial_fill(live, lanes):
    exchange = _Exchange(market_open=_filled("0.4"))
    result = _executor(_Reader(), exchange).place_market_order(side="short", notional_usd=100.0, requested_leverage=0,
                                                              reason="t")
    assert result["accepted"] is True and result["partial_fill"] is True
    assert result["filled_qty"] == 0.4 and "partially filled" in result["message"]
    assert exchange.calls[0][1][1] is False  # a short sells


def test_market_order_backs_off_qty_after_a_generic_rejection(live, lanes):
    exchange = _Exchange(market_open=[{"status": "err", "response": "Order could not immediately match"}, _filled("0.99")])
    result = _executor(_Reader(), exchange).place_market_order(side="long", notional_usd=100.0, requested_leverage=0,
                                                              reason="t")
    assert result["accepted"] is True
    assert result["attempted_qtys"] == [1.0, 0.99] and result["attempt_count"] == 2
    # Each retry is its own order with its own client order id.
    assert exchange.calls[0][2]["cloid"] != exchange.calls[1][2]["cloid"]


@pytest.mark.parametrize(
    "error,message",
    [("Order has invalid size: MinTradeNtlRejected", "below minimum trade notional"),
     ("Insufficient margin to place order. PerpMarginRejected", "insufficient margin")],
)
def test_market_order_stops_at_terminal_rejections(live, lanes, error, message):
    exchange = _Exchange(market_open=_err(error))
    result = _executor(_Reader(), exchange).place_market_order(side="long", notional_usd=100.0, requested_leverage=0,
                                                              reason="t")
    assert result["accepted"] is False and message in result["message"]
    assert exchange.names().count("market_open") == 1


def test_market_order_gives_up_after_bounded_backoff(live, lanes):
    exchange = _Exchange(market_open={"status": "err", "response": "nope"})
    result = _executor(_Reader(sz_decimals=1), exchange).place_market_order(
        side="long", notional_usd=1000.0, requested_leverage=0, reason="t")
    assert result["accepted"] is False and "after qty backoff retries" in result["message"]
    assert 1 < exchange.names().count("market_open") <= 4
    # Backoff stops when one more 1% step no longer changes the rounded size.
    tiny = _Exchange(market_open={"status": "err", "response": "nope"})
    _executor(_Reader(sz_decimals=0), tiny).place_market_order(side="long", notional_usd=100.0, requested_leverage=0,
                                                               reason="t")
    assert tiny.names().count("market_open") == 1


class _Info:
    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.queries = 0

    def query_order_by_cloid(self, user: str, cloid: Any) -> Any:
        self.queries += 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, BaseException):
            raise answer
        return answer


def _order_status(status: str, orig: str, sz: str, oid: int = 5) -> Dict[str, Any]:
    return {"status": "order", "order": {"status": status, "order": {"origSz": orig, "sz": sz, "oid": oid}}}


def test_lost_market_order_response_found_filled_is_accepted_not_resent(live, lanes):
    reader = _Reader()
    reader.info = _Info(_order_status("filled", "1.0", "0.0"))
    exchange = _Exchange(market_open=TimeoutError("read timed out"))
    result = _executor(reader, exchange).place_market_order(side="long", notional_usd=100.0, requested_leverage=0,
                                                           reason="t")
    assert result["accepted"] is True and result["filled_qty"] == 1.0
    assert exchange.names().count("market_open") == 1
    assert result["order_error"]["type"] == "TimeoutError"


def test_lost_market_order_absent_on_the_exchange_is_not_accepted(live, lanes):
    reader = _Reader()
    reader.info = _Info({"status": "unknownOid"})
    exchange = _Exchange(market_open=ConnectionError("reset"))
    result = _executor(reader, exchange).place_market_order(side="long", notional_usd=100.0, requested_leverage=0,
                                                           reason="t")
    assert result["accepted"] is False and "no live or filled order" in result["message"]
    assert reader.info.queries == 2  # looked once more before concluding
    assert exchange.names().count("market_open") == 1


def test_lost_market_order_that_cannot_be_looked_up_halts_trading(live, lanes, tmp_path):
    exchange = _Exchange(market_open=ConnectionError("reset"))
    executor = _executor(_Reader(), exchange)  # reader has no info client: lookup fails
    result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=0, reason="t")
    assert result["accepted"] is False and "trading halted" in result["message"]
    assert executor._halt_switch().status()["halted"] is True
    # Halted: the next risk increase is refused before it reaches the exchange.
    again = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=0, reason="t")
    assert again["accepted"] is False and exchange.names().count("market_open") == 1


def test_halt_blocks_risk_increases_but_not_exits(live, lanes, tmp_path):
    exchange = _Exchange()
    executor = _executor(_Reader(size=0.5), exchange)
    executor._halt_switch().halt("operator", actor="test")
    opened = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=0, reason="t")
    assert opened["accepted"] is False and "Pre-trade guard rejected" in opened["message"]
    closed = executor.close_position("long", "halt exit")
    assert closed["close_size"] == 0.5
    assert exchange.names() == ["market_close"]
    assert ("market_close", rate_limit.PROTECTIVE) in lanes


# --------------------------------------------------------------------------- entry limit orders


def test_entry_limit_order_rests_and_reports_its_ids(live, lanes):
    exchange = _Exchange(order=_resting(42, "0x" + "ab" * 16))
    result = _executor(_Reader(), exchange).place_entry_limit_order(
        side="long", notional_usd=100.0, requested_leverage=0, limit_price=95.0, reason="t")
    assert result["accepted"] is True and result["entry_order_pending"] is True
    assert result["oid"] == 42 and result["cloid"] == "0x" + "ab" * 16
    name, args, kwargs = exchange.calls[0]
    assert args[:5] == ("BTC", True, 1.052, 95.0, {"limit": {"tif": "Gtc"}}) and kwargs["reduce_only"] is False
    assert ("order", rate_limit.ORDER) in lanes


def test_entry_limit_order_backs_off_then_gives_up(live, lanes):
    exchange = _Exchange(order={"status": "err", "response": "bad"})
    result = _executor(_Reader(), exchange).place_entry_limit_order(
        side="short", notional_usd=100.0, requested_leverage=0, limit_price=100.0, reason="t")
    assert result["accepted"] is False and result["entry_order_pending"] is False
    assert "after qty backoff retries" in result["message"] and result["attempt_count"] == 4


@pytest.mark.parametrize("side,price,notional", [("flat", 100.0, 100.0), ("long", 0.0, 100.0), ("long", 100.0, 0.0),
                                                 ("long", 100.0, 0.001)])
def test_entry_limit_order_refuses_bad_inputs(live, lanes, side, price, notional):
    exchange = _Exchange()
    result = _executor(_Reader(), exchange).place_entry_limit_order(
        side=side, notional_usd=notional, requested_leverage=0, limit_price=price, reason="t")
    assert result["accepted"] is False and result["entry_order_pending"] is False
    assert "order" not in exchange.names()


def test_entry_limit_order_dry_run_and_halt(monkeypatch, lanes):
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    exchange = _Exchange()
    executor = _executor(_Reader(), exchange)
    result = executor.place_entry_limit_order(side="long", notional_usd=100.0, requested_leverage=0, limit_price=90.0,
                                              reason="t")
    assert result["accepted"] is False and "dry-run" in result["message"] and result["cloid"].startswith("0x")
    executor._halt_switch().halt("x", actor="test")
    halted = executor.place_entry_limit_order(side="long", notional_usd=100.0, requested_leverage=0, limit_price=90.0,
                                              reason="t")
    assert halted["entry_order_pending"] is False and "Pre-trade guard rejected" in halted["message"]
    assert exchange.calls == []


def test_entry_limit_order_exception_is_raised_and_journaled(live, lanes):
    exchange = _Exchange(order=RuntimeError("socket closed"))
    executor = _executor(_Reader(), exchange, tmp_path=live)
    with pytest.raises(RuntimeError):
        executor.place_entry_limit_order(side="long", notional_usd=100.0, requested_leverage=0, limit_price=90.0,
                                         reason="t")
    assert ("order", "error") in _journal_phases(executor)


# --------------------------------------------------------------------------- cancels


def test_cancel_entry_order_paths(live, lanes):
    exchange = _Exchange()
    executor = _executor(_Reader(), exchange)
    missing = executor.cancel_entry_order(reason="t")
    assert missing["accepted"] is False and "No entry order identifier" in missing["message"]
    by_oid = executor.cancel_entry_order(oid=7, reason="t")
    assert by_oid["accepted"] is True and exchange.calls[-1][1] == ("BTC", 7)
    by_cloid = executor.cancel_entry_order(cloid="0x" + "01" * 16, reason="t")
    assert by_cloid["accepted"] is True and exchange.calls[-1][0] == "bulk_cancel_by_cloid"
    assert ("cancel", rate_limit.PROTECTIVE) in lanes and ("bulk_cancel_by_cloid", rate_limit.PROTECTIVE) in lanes


def test_cancel_entry_order_rejection_and_exception(live, lanes):
    exchange = _Exchange(cancel=[{"status": "err", "response": "Order was never placed"}, OSError("down")])
    executor = _executor(_Reader(), exchange)
    rejected = executor.cancel_entry_order(oid=7, reason="t")
    assert rejected["accepted"] is False and rejected["message"] == "Exchange rejected entry order cancellation."
    with pytest.raises(OSError):
        executor.cancel_entry_order(oid=8, reason="t")


def test_cancel_entry_order_dry_run(monkeypatch):
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    exchange = _Exchange()
    result = _executor(_Reader(), exchange).cancel_entry_order(oid=1, reason="t")
    assert result["accepted"] is False and "dry-run" in result["message"] and exchange.calls == []


def test_cancel_reduce_only_orders_by_oid_and_cloid(live, lanes):
    exchange = _Exchange()
    executor = _executor(_Reader(), exchange)
    assert executor.cancel_reduce_only_tpsl_orders([])["accepted"] is True
    refs = [{"oid": 1}, {"oid": "not-a-number", "cloid": "0x" + "02" * 16}, {"cloid": ""}, "junk"]
    result = executor.cancel_reduce_only_tpsl_orders(refs)  # type: ignore[list-item]
    assert result["accepted"] is True
    assert exchange.calls[0][0] == "bulk_cancel" and exchange.calls[0][1][0] == [{"coin": "BTC", "oid": 1}]
    assert exchange.calls[1][0] == "bulk_cancel_by_cloid" and len(exchange.calls[1][1][0]) == 1
    # Refs without a usable id send nothing.
    before = len(exchange.calls)
    assert executor.cancel_reduce_only_tpsl_orders([{"cloid": ""}])["accepted"] is True
    assert len(exchange.calls) == before


def test_cancel_reduce_only_orders_rejection_exception_and_dry_run(live, lanes, monkeypatch):
    exchange = _Exchange(bulk_cancel=[{"status": "ok", "response": {"data": {"statuses": [{"error": "gone"}]}}},
                                      OSError("down")])
    executor = _executor(_Reader(), exchange)
    rejected = executor.cancel_reduce_only_tpsl_orders([{"oid": 1}])
    assert rejected["accepted"] is False and rejected["message"] == "Exchange rejected risk order cancellation."
    with pytest.raises(OSError):
        executor.cancel_reduce_only_tpsl_orders([{"oid": 2}])
    executor.enabled = False
    assert "dry-run" in executor.cancel_reduce_only_tpsl_orders([{"oid": 3}])["message"]


# --------------------------------------------------------------------------- reduce-only TP/SL


def test_stop_loss_order_is_reduce_only_on_the_protective_lane(live, lanes):
    exchange = _Exchange(order=_resting(77, "0x" + "cd" * 16))
    result = _executor(_Reader(size=1.0), exchange).place_reduce_only_tpsl_order(
        side="long", close_size=1.0, trigger_price=90.0, tpsl="sl", leg_name="stop")
    assert result["accepted"] is True and result["oid"] == 77 and result["cloid"] == "0x" + "cd" * 16
    name, args, kwargs = exchange.calls[0]
    # Closing a long sells; the trigger is a market stop.
    assert args[1] is False and kwargs["reduce_only"] is True
    assert args[4] == {"trigger": {"triggerPx": 90.0, "isMarket": True, "tpsl": "sl"}}
    assert ("order", rate_limit.PROTECTIVE) in lanes and ("order", rate_limit.ORDER) not in lanes


def test_take_profit_for_a_short_buys_and_rejections_are_reported(live, lanes):
    exchange = _Exchange(order=[{"status": "ok", "response": {"data": {"statuses": ["junk"]}}}, _err("no")])
    executor = _executor(_Reader(size=-1.0), exchange)
    ok = executor.place_reduce_only_tpsl_order(side="short", close_size=1.0, trigger_price=80.0, tpsl="tp")
    assert ok["accepted"] is True and "oid" not in ok
    assert exchange.calls[0][1][1] is True
    rejected = executor.place_reduce_only_tpsl_order(side="short", close_size=1.0, trigger_price=80.0, tpsl="tp")
    assert rejected["accepted"] is False and rejected["message"] == "Exchange rejected reduce-only trigger order."


def test_tpsl_order_skips_dry_runs_and_raises(live, lanes):
    exchange = _Exchange(order=OSError("down"))
    executor = _executor(_Reader(size=1.0), exchange)
    skipped = executor.place_reduce_only_tpsl_order(side="long", close_size=0.0001, trigger_price=90.0, tpsl="sl")
    assert skipped["accepted"] is False and "non-positive" in skipped["message"]
    with pytest.raises(OSError):
        executor.place_reduce_only_tpsl_order(side="long", close_size=1.0, trigger_price=90.0, tpsl="sl")
    executor.enabled = False
    dry = executor.place_reduce_only_tpsl_order(side="long", close_size=1.0, trigger_price=90.0, tpsl="sl")
    assert dry["accepted"] is False and "dry-run" in dry["message"]


def test_reduce_only_limit_take_profit(live, lanes):
    filled = {"status": "ok", "response": {"data": {"statuses": [{"filled": {"oid": 5, "totalSz": "1"}}]}}}
    exchange = _Exchange(order=[filled, _err("bad"), OSError("x")])
    executor = _executor(_Reader(size=1.0), exchange)
    result = executor.place_reduce_only_limit_order(side="long", close_size=1.0, limit_price=120.0, leg_name="tp1")
    assert result["accepted"] is True and result["oid"] == 5 and result["order_kind"] == "limit"
    assert exchange.calls[0][2]["reduce_only"] is True and exchange.calls[0][1][4] == {"limit": {"tif": "Gtc"}}
    assert ("order", rate_limit.PROTECTIVE) in lanes
    rejected = executor.place_reduce_only_limit_order(side="long", close_size=1.0, limit_price=120.0)
    assert rejected["accepted"] is False and rejected["message"] == "Exchange rejected reduce-only limit order."
    with pytest.raises(OSError):
        executor.place_reduce_only_limit_order(side="long", close_size=1.0, limit_price=120.0)
    assert executor.place_reduce_only_limit_order(side="long", close_size=0.0, limit_price=120.0)["accepted"] is False
    executor.enabled = False
    assert "dry-run" in executor.place_reduce_only_limit_order(side="long", close_size=1.0, limit_price=1.0)["message"]


def test_modify_reduce_only_orders(live, lanes):
    exchange = _Exchange()
    executor = _executor(_Reader(size=1.0), exchange)
    empty = executor.modify_reduce_only_tpsl_orders([], side="long")
    assert empty["accepted"] is True and empty["updated_refs"] == []
    updates = [
        {"oid": 3, "close_size": 1.0, "trigger_price": 88.0, "tpsl": "sl", "key": "stop"},
        {"oid": "x", "cloid": "0x" + "03" * 16, "close_size": 0.5, "trigger_price": 130.0, "tpsl": "tp"},
        {"close_size": 1.0, "trigger_price": 90.0},  # no id: skipped
        {"oid": 4, "close_size": 0.0, "trigger_price": 90.0},  # no size: skipped
    ]
    result = executor.modify_reduce_only_tpsl_orders(updates, side="long")
    assert result["accepted"] is True
    sent = exchange.calls[0][1][0]
    assert [item["oid"] for item in sent][0] == 3 and len(sent) == 2
    assert all(item["order"]["reduce_only"] is True and item["order"]["is_buy"] is False for item in sent)
    # The exchange's answer updates the first ref's oid.
    assert result["updated_refs"][0]["oid"] == 99 and result["updated_refs"][0]["key"] == "stop"
    assert ("bulk_modify_orders_new", rate_limit.PROTECTIVE) in lanes


def test_modify_reduce_only_orders_refusals(live, lanes):
    exchange = _Exchange(bulk_modify_orders_new=[{"status": "err", "response": "bad"}, OSError("down")])
    executor = _executor(_Reader(size=1.0), exchange)
    nothing = executor.modify_reduce_only_tpsl_orders([{"close_size": 1.0, "trigger_price": 1.0}], side="long")
    assert nothing["accepted"] is False and "missing identifiers" in nothing["message"] and exchange.calls == []
    update = [{"oid": 1, "close_size": 1.0, "trigger_price": 90.0}]
    rejected = executor.modify_reduce_only_tpsl_orders(update, side="long")
    assert rejected["accepted"] is False and rejected["message"] == "Exchange rejected risk order modification."
    with pytest.raises(OSError):
        executor.modify_reduce_only_tpsl_orders(update, side="long")
    executor.enabled = False
    dry = executor.modify_reduce_only_tpsl_orders(update, side="long")
    assert dry["accepted"] is False and dry["updated_refs"] == []


# --------------------------------------------------------------------------- reduce / close


def test_reduce_position_caps_at_the_open_size_and_uses_market_close(live, lanes):
    exchange = _Exchange()
    executor = _executor(_Reader(size=0.5), exchange)
    result = executor.reduce_position("long", 2.0, "trim")
    assert result["requested_close_size"] == 0.5 and result["close_size"] == 0.5
    name, args, kwargs = exchange.calls[0]
    assert name == "market_close" and args == ("BTC",) and kwargs["sz"] == 0.5
    assert result["cloid"].startswith("0x")


@pytest.mark.parametrize("size,side,close,message", [
    (0.0, "long", 1.0, "No matching position"), (0.5, "short", 1.0, "No matching position"),
    (-0.5, "long", 1.0, "No matching position"), (0.5, "long", 0.0001, "rounded to 0"),
])
def test_reduce_position_sends_nothing_without_a_matching_position(live, lanes, size, side, close, message):
    exchange = _Exchange()
    result = _executor(_Reader(size=size), exchange).reduce_position(side, close, "trim")
    assert message in result["message"] and exchange.calls == []


def test_reduce_position_dry_run(monkeypatch):
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    exchange = _Exchange()
    result = _executor(_Reader(size=-1.0), exchange).close_position("short", "exit")
    assert "dry-run" in result["message"] and result["close_size"] == 1.0 and exchange.calls == []


def test_lost_close_response_is_never_resent_and_halts_when_unknown(live, lanes):
    exchange = _Exchange(market_close=TimeoutError("lost"))
    executor = _executor(_Reader(size=1.0), exchange)
    result = executor.reduce_position("long", 0.4, "trim")
    assert result["ambiguous"] is True and result["accepted"] is False
    assert "market_close" in result["message"] and "market_open" not in result["message"]
    assert result["halt"]["halted"] is True
    assert exchange.names() == ["market_close"]


def test_lost_close_response_found_filled_is_accepted(live, lanes):
    reader = _Reader(size=1.0)
    reader.info = _Info(_order_status("filled", "1.0", "0"))
    exchange = _Exchange(market_close=TimeoutError("lost"))
    result = _executor(reader, exchange).close_position("long", "exit")
    assert result["accepted"] is True and result["ambiguous"] is False
    assert result["actions"][0]["market_close_resolved"]["order_status"]["status"] == "order"


# --------------------------------------------------------------------------- leverage


def test_leverage_is_capped_by_the_market_and_isolated_markets_stay_isolated(live, lanes):
    exchange = _Exchange()
    executor = _executor(_Reader(max_leverage=5, only_isolated=True), exchange, tmp_path=live)
    assert executor.apply_requested_leverage(0) == {}
    result = executor.apply_requested_leverage(50)
    assert result["applied_leverage"] == 5 and result["is_cross"] is False
    assert exchange.calls[-1] == ("update_leverage", (5, "BTC"), {"is_cross": False})
    assert ("leverage", None) in _journal_phases(executor)


def test_leverage_update_is_skipped_when_the_policy_does_not_load(live, lanes):
    exchange = _Exchange()
    executor = _executor(_Reader(), exchange)

    def refuse() -> Any:
        raise RuntimeError("policy refused")

    executor._get_risk_guard = refuse  # type: ignore[method-assign]
    result = executor.apply_requested_leverage(3)
    assert result["skipped"] is True and "policy unavailable" in result["message"]
    assert exchange.calls == []


def test_isolated_leverage_reduction_tops_up_margin_and_retries(live, lanes):
    reader = _Reader(size=1.0, only_isolated=True, leverage=10.0)
    reader.snapshot.update({"notional_usd": 1000.0, "margin_used": 100.0})
    need_margin = {"status": "err", "response": "Insufficient margin for leverage; add margin first"}
    exchange = _Exchange(update_leverage=[need_margin, {"status": "ok"}])
    executor = _executor(reader, exchange)
    result = executor.reconcile_requested_leverage_after_execution(dict(reader.snapshot), 5)
    names = exchange.names()
    # Margin first, the (rejected) leverage change, margin again, then the retry that succeeds.
    assert names == ["update_isolated_margin", "update_leverage", "update_isolated_margin", "update_leverage"]
    assert result["isolated_margin_update"]["requested_amount_usd"] == 102.0
    assert result["leverage_update_retry"]["exchange"] == {"status": "ok"}
    assert result["position_after"]["size"] == 1.0


def test_leverage_reconcile_noops(live, lanes):
    exchange = _Exchange()
    executor = _executor(_Reader(), exchange)
    assert executor.reconcile_requested_leverage_after_execution({"size": 0.0}, 5) == {}
    assert executor.reconcile_requested_leverage_after_execution({"size": 1.0, "leverage": 5}, 5) == {}
    assert executor.reconcile_requested_leverage_after_execution("junk", 5) == {}  # type: ignore[arg-type]
    result = executor.reconcile_requested_leverage_after_execution({"size": 1.0, "leverage": 3}, 5)
    assert result["leverage_update"]["applied_leverage"] == 5 and exchange.names() == ["update_leverage"]


def test_leverage_reconcile_prefers_the_selected_context_snapshot(live, lanes):
    reader = _Reader(size=1.0)
    reader.get_selected_symbol_position_context = lambda symbol: {"position_snapshot": {"size": 1.0, "fresh": True}}  # type: ignore[attr-defined]
    result = _executor(reader, _Exchange()).reconcile_requested_leverage_after_execution({"size": 1.0, "leverage": 2}, 4)
    assert result["position_after"] == {"size": 1.0, "fresh": True}
    reader.get_selected_symbol_position_context = lambda symbol: (_ for _ in ()).throw(OSError("x"))  # type: ignore[attr-defined]
    fallback = _executor(reader, _Exchange()).reconcile_requested_leverage_after_execution({"size": 1.0, "leverage": 2}, 4)
    assert fallback["position_after"]["symbol"] == "BTC"


def test_isolated_margin_dry_run(monkeypatch):
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    executor = _executor(_Reader(), _Exchange())
    snap = {"size": 1.0, "only_isolated": True, "leverage": 10.0, "notional_usd": 1000.0, "margin_used": 100.0}
    result = executor._add_isolated_margin_if_needed(snap, 5)
    assert "dry-run" in result["message"] and result["requested_amount_usd"] == 102.0
    assert executor._add_isolated_margin_if_needed({**snap, "only_isolated": False}, 5) == {}


# --------------------------------------------------------------------------- exchange construction


class _GatewayExchange:
    built: List[Dict[str, Any]] = []

    def __init__(self, wallet: Any, base_url: str, *, action_check: Any, **kwargs: Any) -> None:
        type(self).built.append({"wallet": wallet, "base_url": base_url, "action_check": action_check, **kwargs})


def test_exchange_is_built_once_with_the_reader_metadata(live, monkeypatch):
    from market_agent.execution import lease
    from market_agent.execution.signer import client

    monkeypatch.setenv("HL_SIGNER", "local")
    wallet = eth_account.Account.create()
    monkeypatch.setenv("HL_SECRET_KEY", wallet.key.hex())
    monkeypatch.setenv("HYPERLIQUID_EXCHANGE_TIMEOUT_SECONDS", "0.2")
    _GatewayExchange.built = []
    monkeypatch.setattr(client, "gateway_exchange_class", lambda: _GatewayExchange)
    reader = _Reader()
    reader.get_meta = lambda: {"universe": []}  # type: ignore[attr-defined]
    reader.get_safe_spot_meta = lambda: {"tokens": []}  # type: ignore[attr-defined]
    reader.list_perp_dex_names = lambda: ["xyz"]  # type: ignore[attr-defined]
    executor = _executor(reader)
    executor._ensure_exchange()
    executor._ensure_exchange()
    assert len(_GatewayExchange.built) == 1
    built = _GatewayExchange.built[0]
    assert built["wallet"].address == wallet.address and built["account_address"] == ACCOUNT
    assert built["perp_dexs"] == ["", "xyz"] and built["timeout"] == 1.0
    assert built["action_check"] is lease.check_action


def test_exchange_refuses_to_sign_with_the_account_key(live, monkeypatch):
    from market_agent.execution.signer import client

    monkeypatch.setenv("HL_SIGNER", "local")
    monkeypatch.delenv("HL_ALLOW_MAIN_WALLET_SIGNER", raising=False)
    wallet = eth_account.Account.create()
    monkeypatch.setenv("HL_SECRET_KEY", wallet.key.hex())
    monkeypatch.setattr(client, "gateway_exchange_class", lambda: _GatewayExchange)
    reader = _Reader()
    reader.account_address = wallet.address
    executor = _executor(reader)
    with pytest.raises(RuntimeError, match="API wallet"):
        executor._ensure_exchange()
    assert executor._exchange is None


def test_exchange_requires_an_explicit_network(live, monkeypatch):
    from market_agent.execution.signer import client

    monkeypatch.setenv("HL_SIGNER", "local")
    monkeypatch.setenv("HL_SECRET_KEY", eth_account.Account.create().key.hex())
    monkeypatch.setattr(client, "gateway_exchange_class", lambda: _GatewayExchange)
    executor = _executor(_Reader())
    monkeypatch.setenv("HYPERLIQUID_NETWORK", "")
    with pytest.raises(RuntimeError, match="HYPERLIQUID_NETWORK"):
        executor._ensure_exchange()


# --------------------------------------------------------------------------- exposure targeting


def test_position_target_opens_from_flat(live, lanes):
    exchange = _Exchange()
    result = _executor(_Reader(), exchange).execute_position_target(
        target_side="long", target_notional_usd=100.0, requested_leverage=0, reason="t")
    assert result["accepted"] is True and result["open_qty"] == 1.0 and result["mid_source"] == "fresh_mid_price"
    assert exchange.names() == ["market_open"]


def test_position_target_reverse_opens_through_the_current_position(live, lanes):
    exchange = _Exchange()
    result = _executor(_Reader(size=1.0), exchange).execute_position_target(
        target_side="short", target_notional_usd=50.0, requested_leverage=0, reason="t", execution_mid_price=100.0)
    assert result["reverse_order_notional_usd"] == 150.0
    assert exchange.calls[0][1][:3] == ("BTC", False, 1.5)


def test_position_target_adds_reduces_and_holds(live, lanes):
    exchange = _Exchange()
    executor = _executor(_Reader(size=1.0), exchange)
    added = executor.execute_position_target(target_side="long", target_notional_usd=150.0, requested_leverage=0, reason="t")
    assert added["additional_notional_usd"] == 50.0 and exchange.calls[-1][1][2] == 0.5
    reduced = executor.execute_position_target(target_side="long", target_notional_usd=25.0, requested_leverage=0, reason="t")
    assert reduced["notional_delta_usd"] == -75.0 and reduced["close_size"] == 0.75
    assert exchange.calls[-1][0] == "market_close"
    held = executor.execute_position_target(target_side="long", target_notional_usd=100.0, requested_leverage=0, reason="t")
    assert held["message"] == "Position already matches target exposure."
    closed = executor.execute_position_target(target_side="flat", target_notional_usd=0.0, requested_leverage=0, reason="t")
    assert closed["target_side"] == "flat" and closed["close_size"] == 1.0


def test_position_target_refusals(live, lanes):
    exchange = _Exchange()
    flat = _executor(_Reader(), exchange)
    assert "Unsupported target side" in flat.execute_position_target(
        target_side="up", target_notional_usd=1.0, requested_leverage=0, reason="t")["message"]
    assert flat.execute_position_target(target_side="flat", target_notional_usd=0.0, requested_leverage=0,
                                        reason="t")["message"] == "Already flat; no target adjustment needed."
    no_mid = _executor(_Reader(mid=None), exchange)
    assert "Could not fetch valid mid price" in no_mid.execute_position_target(
        target_side="long", target_notional_usd=100.0, requested_leverage=0, reason="t")["message"]
    tiny = flat.execute_position_target(target_side="long", target_notional_usd=0.01, requested_leverage=0, reason="t")
    assert "rounded to 0" in tiny["message"]
    assert exchange.calls == []
    rejecting = _Exchange(market_open=_err("Insufficient margin"))
    rejected = _executor(_Reader(), rejecting).execute_position_target(
        target_side="long", target_notional_usd=100.0, requested_leverage=0, reason="t")
    assert rejected["accepted"] is False and "insufficient margin" in rejected["message"]


def test_position_target_dry_run_and_halt(monkeypatch, lanes):
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    exchange = _Exchange()
    executor = _executor(_Reader(), exchange)
    dry = executor.execute_position_target(target_side="long", target_notional_usd=100.0, requested_leverage=2, reason="t")
    assert "dry-run" in dry["message"] and dry["leverage_update"]["applied_leverage"] == 2
    executor._halt_switch().halt("x", actor="test")
    halted = executor.execute_position_target(target_side="short", target_notional_usd=100.0, requested_leverage=0,
                                              reason="t")
    assert halted["accepted"] is False and exchange.calls == []


def _strategy(action: str, notional: float = 100.0) -> StrategyDecision:
    return StrategyDecision(action, notional, 100.0, 95.0, 20.0, 5.0, 2)  # type: ignore[arg-type]


def _management(action: str, **kwargs: Any) -> ManagementDecision:
    values = {"close_fraction": 0.0, "new_notional_usd": 100.0, "entry_price": 100.0, "planned_max_loss_usd": 5.0,
              "leverage": 0, "stop_loss_price": 95.0}
    values.update(kwargs)
    return ManagementDecision(action, **values)  # type: ignore[arg-type]


def test_strategy_decisions_route_to_position_targets(live, lanes):
    exchange = _Exchange()
    flat = _executor(_Reader(), exchange)
    assert flat.execute(_strategy("no_trade"))["message"] == "No trade action."
    assert flat.execute(_strategy("hold"))["message"] == "Unsupported trade action."
    opened = flat.execute(_strategy("long"))
    assert opened["risk_plan"] == {"initial_entry_price": 100.0, "stop_loss_price": 95.0}
    assert opened["decision"]["action"] == "long" and exchange.names()[-1] == "market_open"
    held = _executor(_Reader(size=1.0, mid=101.0), exchange).execute(_strategy("long", 101.0))
    assert held["risk_plan"]["initial_entry_price"] == 101.0


def test_management_decisions_route_to_position_targets(live, lanes):
    exchange = _Exchange()
    executor = _executor(_Reader(size=1.0), exchange)
    assert executor.execute_management(_management("no_change"))["message"] == "No immediate management action."
    lev = executor.execute_management(_management("no_change", leverage=3))
    assert lev["message"] == "Leverage updated without changing position size."
    trim = executor.execute_management(_management("trim", close_fraction=0.25))
    assert trim["trim_close_fraction"] == 0.25 and trim["close_size"] == 0.25
    add = executor.execute_management(_management("add_to_long", new_notional_usd=200.0))
    assert add["additional_notional_usd"] == 100.0
    wrong = executor.execute_management(_management("add_to_short"))
    assert "without an existing short position" in wrong["message"]
    rev = executor.execute_management(_management("reverse_to_short", new_notional_usd=100.0))
    assert rev["reverse_order_notional_usd"] == 200.0
    close = executor.execute_management(_management("close"))
    assert close["target_side"] == "flat" and close["decision"]["action"] == "close"
    assert executor.execute_management(_management("explode"))["message"] == "Unsupported management action."
    flat = _executor(_Reader(), exchange)
    assert flat.execute_management(_management("trim"))["message"] == "No open position to manage."
    opened = flat.execute_management(_management("short"), execution_mid_price=100.0)
    assert opened["decision"]["action"] == "short" and opened["accepted"] is True
