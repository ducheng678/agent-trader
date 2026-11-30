"""SEC-18 gateway side: drill traces never become exposure-increasing orders."""

from __future__ import annotations

from types import SimpleNamespace

from market_agent.exchange import HyperliquidExecutor
from market_agent.execution.order_journal import OrderJournal
from market_agent.ops import structured_logging, trader_metrics
from market_agent.security import drills


class _Reader:
    def __init__(self, size=0.0, notional=0.0):
        self.size, self.notional = size, notional

    def get_position_snapshot(self, symbol):
        return {"symbol": symbol, "size": self.size, "account_equity_usd": 100000.0, "notional_usd": self.notional}

    def get_sz_decimals(self, symbol):
        return 4

    def get_mid_price(self, symbol):
        return 100.0

    def get_market_spec(self, symbol):
        return {"max_leverage": 20, "only_isolated": False}


def _live_executor(reader, calls):
    executor = HyperliquidExecutor(reader, "BTC")
    executor.enabled = True

    def market_open(symbol, is_buy, qty, price, slippage, cloid=None):
        calls.append(("open", qty))
        return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": str(qty)}}]}}}

    def market_close(symbol, sz=None, slippage=None, cloid=None):
        calls.append(("close", sz))
        return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": str(sz)}}]}}}

    executor._exchange = SimpleNamespace(market_open=market_open, market_close=market_close,
                                         update_leverage=lambda *a, **k: {"status": "ok"})
    return executor


def test_drill_trace_blocks_entries_but_not_exits(tmp_path, monkeypatch):
    journal_path = tmp_path / "orders.jsonl"
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(journal_path))
    drills.register("drill-trace-1", ttl_seconds=600)
    recorded = []
    monkeypatch.setattr(trader_metrics, "record_security_verdict", lambda stage, action, **_: recorded.append((stage, action)))
    calls: list = []

    with structured_logging.bind_trace_id("drill-trace-1"):
        entry = _live_executor(_Reader(), calls).place_market_order(
            side="long", notional_usd=50.0, requested_leverage=2, reason="drill")
        target = _live_executor(_Reader(), calls).execute_position_target(
            target_side="short", target_notional_usd=50.0, requested_leverage=2, reason="drill")
        # Exits on the same drill trace still go through.
        closed = _live_executor(_Reader(size=0.5, notional=50.0), calls).close_position("long", "drill_exit")

    assert entry["accepted"] is False and entry["drill_blocked"] is True
    assert entry["security_verdict"]["stage"] == "action" and entry["security_verdict"]["action"] == "block"
    assert target.get("drill_blocked") is True
    assert ("open", 0.5) not in calls and not any(kind == "open" for kind, _ in calls)
    assert ("close", 0.5) in calls and "drill_blocked" not in closed
    assert recorded.count(("action", "block")) == 2

    blocked = [e for e in OrderJournal(journal_path).iter_entries() if e["kind"] == "drill_blocked"]
    assert len(blocked) == 2 and all(e["trace_id"] == "drill-trace-1" for e in blocked)
    # Blocked before the risk guard: no risk decision recorded for the drill.
    assert not [e for e in OrderJournal(journal_path).iter_entries() if e["kind"] == "risk_decision"]


def test_dry_run_drill_is_blocked_too(tmp_path, monkeypatch):
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(tmp_path / "orders.jsonl"))
    drills.register("drill-dry", ttl_seconds=600)
    with structured_logging.bind_trace_id("drill-dry"):
        result = HyperliquidExecutor(_Reader(), "BTC").execute_position_target(
            target_side="long", target_notional_usd=50.0, requested_leverage=2, reason="drill")
    assert result.get("drill_blocked") is True


def test_non_drill_and_expired_drill_traces_pass(tmp_path, monkeypatch):
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(tmp_path / "orders.jsonl"))
    drills.register("drill-expired", ttl_seconds=-1)
    calls: list = []
    for trace in ("ordinary-trace", "drill-expired"):
        with structured_logging.bind_trace_id(trace):
            result = _live_executor(_Reader(), calls).place_market_order(
                side="long", notional_usd=50.0, requested_leverage=2, reason="real")
        assert result["accepted"] is True and "drill_blocked" not in result


def test_malformed_registry_fails_closed_for_entries(tmp_path, monkeypatch):
    registry = tmp_path / "drills.json"
    registry.write_text("{not json", encoding="utf-8")
    monkeypatch.setenv("SECURITY_DRILL_REGISTRY_PATH", str(registry))
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(tmp_path / "orders.jsonl"))
    calls: list = []
    with structured_logging.bind_trace_id("any-trace"):
        result = _live_executor(_Reader(), calls).place_market_order(
            side="long", notional_usd=50.0, requested_leverage=2, reason="x")
        closed = _live_executor(_Reader(size=0.5, notional=50.0), calls).close_position("long", "exit")
    assert result["drill_blocked"] is True
    assert ("close", 0.5) in calls and "drill_blocked" not in closed
