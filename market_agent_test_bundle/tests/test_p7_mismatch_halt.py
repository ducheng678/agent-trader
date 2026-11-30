"""SAFE-02: a persistent position mismatch with the exchange trips the halt; a transient one does not."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from market_agent.agent_materialization import MaterializationMixin
from market_agent.execution.order_journal import OrderJournal
from market_agent.execution.risk_guard import HaltSwitch, PreTradeGuard, RiskLimits
from market_agent.materialization.mismatch_halt import (
    MISMATCH_HALT_ACTOR,
    PositionMismatchMonitor,
    confirm_against,
)


class Reader:
    def __init__(self, *snapshots):
        self.snapshots = list(snapshots)
        self.calls = 0

    def get_position_snapshot(self, symbol):
        self.calls += 1
        return dict(self.snapshots[min(self.calls - 1, len(self.snapshots) - 1)])

    def get_mid_price(self, symbol):
        return 100.0

    def get_sz_decimals(self, symbol):
        return 3

    def get_market_spec(self, symbol):
        return {"max_leverage": 40, "only_isolated": False}


class Agent(MaterializationMixin):
    def __init__(self, reader, halt_path):
        self.reader = reader
        self.symbol = "BTC"
        self.position_size_change_tol = 1e-9
        self.events = []
        guard = SimpleNamespace(halt_switch=HaltSwitch(halt_path))
        self.executor = SimpleNamespace(_get_risk_guard=lambda: guard)

    def _audit_event(self, kind, payload):
        self.events.append((kind, payload))


@pytest.fixture
def halt_path(tmp_path, monkeypatch):
    path = tmp_path / "halt.json"
    monkeypatch.setenv("TRADING_HALT_PATH", str(path))
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(tmp_path / "journal" / "orders.jsonl"))
    return path


LOCAL = {"side": "long", "expected_size": 1.0}


def test_mismatch_held_over_two_checks_halts(halt_path):
    # The loop saw 0.4 where it expected 1.0; the confirming re-read still shows 0.4.
    agent = Agent(Reader({"symbol": "BTC", "size": 0.4, "side": "long"}), halt_path)
    agent._record_position_mismatch("risk_session_unexplained_size_change", symbol="BTC",
                                    local=LOCAL, exchange={"size": 0.4})
    status = HaltSwitch(halt_path).status()
    assert status["halted"] is True and status["actor"] == MISMATCH_HALT_ACTOR
    assert "2 checks" in status["reason"]
    assert [kind for kind, _ in agent.events] == ["position_mismatch", "position_mismatch_halt"]
    journal = OrderJournal.from_env()
    halts = [e["payload"] for e in journal.iter_entries() if e["kind"] == "halt_control"]
    assert halts and halts[0]["action"] == "halt" and halts[0]["actor"] == MISMATCH_HALT_ACTOR


def test_transient_mismatch_from_snapshot_lag_does_not_halt(halt_path):
    # The first snapshot lagged a fill; the re-read agrees with the trader's view.
    agent = Agent(Reader({"symbol": "BTC", "size": 1.0, "side": "long"}), halt_path)
    agent._record_position_mismatch("risk_session_unexplained_size_change", symbol="BTC",
                                    local=LOCAL, exchange={"size": 0.4})
    assert HaltSwitch(halt_path).is_halted() is False
    # A later, unrelated transient one starts a new episode and does not halt either.
    agent._record_position_mismatch("risk_session_unexplained_size_change", symbol="BTC",
                                    local=LOCAL, exchange={"size": 0.4})
    assert HaltSwitch(halt_path).is_halted() is False


def test_mismatch_that_cannot_be_rechecked_halts_on_its_second_report(halt_path):
    agent = Agent(Reader({"symbol": "BTC", "size": 1.0}), halt_path)
    # Exit-order key sets cannot be re-read: the first report only counts.
    agent._record_position_mismatch("startup_persisted_exit_orders_disagree_with_exchange", symbol="BTC",
                                    local=["tp1"], exchange=["sl"])
    assert not HaltSwitch(halt_path).is_halted()
    agent._record_position_mismatch("startup_persisted_exit_orders_disagree_with_exchange", symbol="BTC",
                                    local=["tp1"], exchange=["sl"])
    assert HaltSwitch(halt_path).status()["actor"] == MISMATCH_HALT_ACTOR


def test_agreement_between_reports_resets_the_count(halt_path):
    agent = Agent(Reader({"symbol": "BTC", "size": 1.0}), halt_path)
    agent._record_position_mismatch("x", symbol="BTC", local=["a"], exchange=["b"])
    agent._record_position_agreement("BTC")
    agent._record_position_mismatch("x", symbol="BTC", local=["a"], exchange=["b"])
    assert not HaltSwitch(halt_path).is_halted()


def test_flat_exchange_is_counted_but_never_halts(halt_path):
    agent = Agent(Reader({"symbol": "BTC", "size": 0.0}), halt_path)
    agent._record_position_mismatch("startup_persisted_position_but_exchange_flat", symbol="BTC",
                                    local=LOCAL, exchange={"size": 0.0})
    assert not HaltSwitch(halt_path).is_halted()


def test_monitor_age_and_count_thresholds():
    monitor = PositionMismatchMonitor(checks=3, max_age_seconds=60, episode_gap_seconds=300)
    assert not monitor.observe("BTC", True, now=0).persistent
    assert not monitor.observe("BTC", True, now=30).persistent       # 2 checks, 30 s
    assert monitor.observe("BTC", True, now=61).persistent           # older than 60 s
    monitor.observe("ETH", True, now=0)
    assert not monitor.observe("ETH", True, now=400).persistent      # gap > 300 s: new episode
    default = PositionMismatchMonitor()
    assert not default.observe("SOL", True, now=0).persistent
    assert default.observe("SOL", True, now=1).persistent            # 2 consecutive checks
    default.observe("SOL", False, now=2)
    assert not default.observe("SOL", True, now=3).persistent


def test_confirm_against_reads_side_and_size():
    assert confirm_against(LOCAL, {"size": 1.0}) is False
    assert confirm_against(LOCAL, {"size": -1.0, "side": "short"}) is True
    assert confirm_against({"side": "short", "expected_size": 2.0}, {"size": -2.0, "side": "short"}) is False
    assert confirm_against({"side": "long"}, {"size": 3.0}) is False
    assert confirm_against({"side": "long"}, {"size": -3.0}) is True
    assert confirm_against(["tp1"], {"size": 1.0}) is None


def test_reduce_only_exits_keep_working_after_a_mismatch_halt(uma, halt_path, tmp_path):
    snapshot = {"symbol": "BTC", "size": 0.4, "side": "long", "notional_usd": 40.0, "account_equity_usd": 1_000.0}
    agent = Agent(Reader(snapshot), halt_path)
    agent._record_position_mismatch("risk_session_unexplained_size_change", symbol="BTC",
                                    local=LOCAL, exchange={"size": 0.4})
    assert HaltSwitch(halt_path).is_halted()

    executor = uma.HyperliquidExecutor(Reader(snapshot), "BTC")
    executor.risk_guard = PreTradeGuard(RiskLimits(), halt_switch=HaltSwitch(halt_path))
    calls = []
    executor.enabled = True
    executor._ensure_exchange = lambda: None
    executor._exchange = SimpleNamespace(
        market_open=lambda *a, **k: calls.append("market_open") or {"status": "ok"},
        market_close=lambda *a, **k: calls.append("market_close") or {"status": "ok"},
        order=lambda *a, **k: calls.append("order") or {"status": "ok"},
        update_leverage=lambda *a, **k: calls.append("update_leverage") or {"status": "ok"},
    )
    blocked = executor.place_market_order(side="long", notional_usd=50.0, requested_leverage=2, reason="t")
    assert blocked["accepted"] is False and blocked["risk_guard"]["code"] == "trading_halted"
    assert "market_open" not in calls
    executor.reduce_position("long", 0.2, "exit while halted")
    assert calls[-1] == "market_close"
    assert json.loads(halt_path.read_text())["actor"] == MISMATCH_HALT_ACTOR
