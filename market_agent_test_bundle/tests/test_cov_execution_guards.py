"""Gateway pre-trade checks: drill, untraced and lease refusals, and the SAFE-01 order facts
(total notional, mark price) that must fail closed when the exchange data is unreadable."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from market_agent.exchange import HyperliquidExecutor
from market_agent.execution import lease as trader_lease
from market_agent.execution.gateway import guards
from market_agent.execution.lease import FencingRefused
from market_agent.execution.order_journal import OrderJournal
from market_agent.execution.risk_guard import HaltSwitch
from market_agent.risk_engine.origin_trace import bound_order_context


class _Reader:
    account_address = "0x0"

    def __init__(self, **overrides: Any) -> None:
        self.mid: Optional[float] = 100.0
        for name, value in overrides.items():
            setattr(self, name, value)

    def get_position_snapshot(self, symbol: str, **kwargs: Any) -> Dict[str, Any]:
        return {"symbol": symbol, "size": 0.0, "notional_usd": 0.0, "account_equity_usd": 10_000.0}

    def get_mid_price(self, symbol: str) -> Optional[float]:
        if isinstance(self.mid, BaseException):
            raise self.mid
        return self.mid

    def get_sz_decimals(self, symbol: str) -> int:
        return 3

    def get_market_spec(self, symbol: str) -> Dict[str, Any]:
        return {"max_leverage": 10}


class _Exchange:
    def __init__(self) -> None:
        self.calls: List[str] = []

    def market_open(self, *a: Any, **k: Any) -> Any:
        self.calls.append("market_open")
        return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "1"}}]}}}


def _executor(reader: Any = None, *, tmp_path: Any = None, symbol: str = "BTC") -> HyperliquidExecutor:
    executor = HyperliquidExecutor(reader or _Reader(), symbol)
    if tmp_path is not None:
        executor.order_journal = OrderJournal(tmp_path / "j.jsonl")
    executor._exchange = _Exchange()
    return executor


def _kinds(executor: HyperliquidExecutor) -> List[str]:
    return [entry["kind"] for entry in executor.order_journal.iter_entries()]


@pytest.fixture
def live(monkeypatch):
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "true")
    monkeypatch.setenv("HYPERLIQUID_NETWORK", "testnet")


# --------------------------------------------------------------------------- refusals


def test_drill_trace_orders_are_blocked_and_reported(live, tmp_path, monkeypatch):
    log = tmp_path / "drills" / "gateway.jsonl"
    monkeypatch.setenv("SECURITY_DRILL_GATEWAY_LOG", str(log))
    monkeypatch.setattr(guards.drills, "is_drill", lambda trace_id: True)
    executor = _executor(tmp_path=tmp_path)
    result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=0, reason="t")
    assert result["accepted"] is False and result["drill_blocked"] is True
    assert result["security_verdict"]["action"] == "block"
    assert executor._exchange.calls == []
    assert "drill_blocked" in _kinds(executor)
    record = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert record["trace_id"].startswith("pytest-")


def test_drill_report_failure_never_unblocks_the_refusal(live, tmp_path, monkeypatch):
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("SECURITY_DRILL_GATEWAY_LOG", str(blocker / "cannot" / "be.jsonl"))
    monkeypatch.setattr(guards.drills, "is_drill", lambda trace_id: True)
    executor = _executor()
    assert executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=0,
                                       reason="t")["drill_blocked"] is True
    assert executor._exchange.calls == []


def test_untraced_risk_increase_is_refused_in_strict_mode(live, tmp_path, monkeypatch, no_bound_trace):
    monkeypatch.setattr(guards, "is_strict", lambda: True)
    executor = _executor(tmp_path=tmp_path)
    result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=0, reason="t")
    assert result["accepted"] is False and result["untraced_refused"] is True
    assert "untraced_order_refused" in _kinds(executor) and executor._exchange.calls == []


def test_risk_increase_without_the_lease_is_refused(live, tmp_path, monkeypatch):
    monkeypatch.setattr(trader_lease, "fencing_decision",
                        lambda risk_increasing: FencingRefused("lease_not_held", "another trader holds the lease"))
    executor = _executor(tmp_path=tmp_path)
    result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=0, reason="t")
    assert result["fencing_refused"] == "lease_not_held" and "another trader" in result["message"]
    assert "fencing_refused" in _kinds(executor) and executor._exchange.calls == []


def test_first_risk_increase_after_a_takeover_reconciles(live, monkeypatch):
    class Lease:
        acquired_at = 5.0

        def __init__(self) -> None:
            self.reconciled = False

        def needs_reconcile(self) -> bool:
            return not self.reconciled

        def mark_reconciled(self) -> None:
            self.reconciled = True

    held = Lease()
    executor = _executor()
    monkeypatch.setattr(trader_lease, "active_lease", lambda: held)
    monkeypatch.setattr(trader_lease, "fencing_decision", lambda risk_increasing: None)
    seen: List[Dict[str, Any]] = []
    monkeypatch.setattr(executor, "reconcile_on_startup", lambda **kw: seen.append(kw))
    result: Dict[str, Any] = {}
    assert executor._refuse_without_lease(result, side="long", order_notional_usd=1.0) is False
    assert seen == [{"force": True, "before_epoch": 5.0}] and held.reconciled


def test_policy_refusal_halts_through_the_halt_file(live, tmp_path, monkeypatch):
    executor = _executor()

    def refuse() -> Any:
        raise RuntimeError("policy refused")

    monkeypatch.setattr(guards.PreTradeGuard, "from_env", staticmethod(refuse))
    switch = executor._halt_switch()
    assert isinstance(switch, HaltSwitch)
    switch.halt("probe", actor="test")
    assert HaltSwitch(guards.halt_path_from_env()).status()["halted"] is True


def test_unjournaled_risk_increase_is_refused_when_the_journal_is_required(live, monkeypatch):
    executor = _executor()
    monkeypatch.setattr(executor, "_journal_write", lambda *a, **k: False)
    monkeypatch.setattr(guards.order_journal, "journal_required", lambda: True)
    monkeypatch.setattr(executor, "reconcile_on_startup", lambda **kw: None)
    result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=0, reason="t")
    assert result["journal_unavailable"] is True and executor._exchange.calls == []


def test_rebuilt_guard_keeps_the_order_rate_window(live):
    executor = _executor()
    current = executor._get_risk_guard()
    current._order_times = [1.0, 2.0]
    fresh = executor.rebuilt_risk_guard()
    assert fresh is not current and fresh._order_times == [1.0, 2.0]
    assert executor.risk_guard is current
    installed = executor.refresh_risk_guard()
    assert executor.risk_guard is installed and installed._order_times == [1.0, 2.0]


# --------------------------------------------------------------------------- total notional


@pytest.mark.parametrize("reader,error", [
    (SimpleNamespace(), "the reader cannot list positions"),
    (SimpleNamespace(get_all_positions=lambda: (_ for _ in ()).throw(OSError("x"))), "positions read failed (OSError)"),
    (SimpleNamespace(get_all_positions=lambda: {"known": False}), "positions unknown"),
    (SimpleNamespace(get_all_positions=lambda: "junk"), "positions unknown"),
    (SimpleNamespace(get_all_positions=lambda: {"positions": "junk"}), "positions malformed"),
    (SimpleNamespace(get_all_positions=lambda: {"positions": ["junk"]}), "position entry malformed"),
    (SimpleNamespace(get_all_positions=lambda: {"positions": [{"symbol": "ETH", "notional_usd": "x"}]}),
     "position notional malformed"),
    (SimpleNamespace(get_all_positions=lambda: {"positions": [{"symbol": "ETH", "notional_usd": "nan"}]}),
     "position notional malformed"),
])
def test_total_notional_fails_closed_on_unreadable_positions(reader, error):
    executor = object.__new__(HyperliquidExecutor)
    executor.reader = reader
    executor.symbol = "BTC"
    assert executor._total_notional_after(100.0) == (None, error)


def test_total_notional_counts_other_symbols_and_replaces_its_own():
    executor = object.__new__(HyperliquidExecutor)
    executor.symbol = "BTC"
    executor.reader = SimpleNamespace(get_all_positions=lambda: {"positions": [
        {"symbol": "BTC", "notional_usd": 999.0}, {"symbol": "eth", "notional_usd": -300.0},
        {"symbol": "SOL", "notional_usd": 50}]})
    assert executor._total_notional_after(100.0) == (450.0, "")
    assert executor._total_notional_after(-5.0) == (350.0, "")


# --------------------------------------------------------------------------- mark price


def _mark_executor(reader: Any, symbol: str = "BTC") -> HyperliquidExecutor:
    executor = object.__new__(HyperliquidExecutor)
    executor.reader = reader
    executor.symbol = symbol
    return executor


def test_mark_read_prefers_the_reader_snapshot():
    reader = SimpleNamespace(get_mark_price_snapshot=lambda symbol: {"mark_price": "101", "read_at": 5})
    assert _mark_executor(reader)._read_mark_for_guard() == (101.0, 5.0, "")
    bad = SimpleNamespace(get_mark_price_snapshot=lambda symbol: "junk")
    assert _mark_executor(bad)._read_mark_for_guard() == (None, None, "mark snapshot malformed")


def test_mark_read_from_asset_contexts_on_the_symbols_dex():
    payloads: List[Dict[str, Any]] = []

    def post_info(payload: Dict[str, Any]) -> Any:
        payloads.append(payload)
        return [{"universe": [{"name": "BAR"}, "junk", {"name": "FOO"}]}, [{"markPx": "1"}, {}, {"markPx": "2.5"}]]

    mark, read_at, error = _mark_executor(SimpleNamespace(post_info=post_info), "xyz:FOO")._read_mark_for_guard()
    assert (mark, error) == (2.5, "") and read_at is not None and math.isfinite(read_at)
    assert payloads == [{"type": "metaAndAssetCtxs", "dex": "xyz"}]


@pytest.mark.parametrize("reader,error", [
    (SimpleNamespace(), "the reader cannot read mark prices"),
    (SimpleNamespace(post_info=lambda p: (_ for _ in ()).throw(TimeoutError())), "mark read failed (TimeoutError)"),
    (SimpleNamespace(post_info=lambda p: {"not": "a list"}), "asset contexts malformed"),
    (SimpleNamespace(post_info=lambda p: [{"universe": "junk"}, []]), "asset contexts malformed"),
    (SimpleNamespace(post_info=lambda p: [{"universe": [{"name": "ETH"}]}, [{"markPx": "1"}]]), "no mark price for BTC"),
])
def test_mark_read_fails_closed(reader, error):
    assert _mark_executor(reader)._read_mark_for_guard() == (None, None, error)


# --------------------------------------------------------------------------- order facts


def _guard(**limits: float) -> Any:
    values = {"max_total_notional_usd": 0.0, "max_total_notional_to_equity": 0.0, "max_entry_deviation_from_mark": 0.0,
              "max_mark_age_seconds": 0.0, "max_planned_loss_to_equity": 0.0}
    values.update(limits)
    return SimpleNamespace(limits=SimpleNamespace(**values))


def test_order_facts_read_only_what_enabled_checks_need():
    reader = _Reader(get_all_positions=lambda: (_ for _ in ()).throw(AssertionError("not read")),
                     post_info=lambda p: (_ for _ in ()).throw(AssertionError("not read")))
    executor = _mark_executor(reader)
    inputs = executor._order_inputs_for_guard(_guard(), side="long", resulting=100.0, entry_price=None)
    assert inputs.total_notional_usd is None and inputs.mark_price is None and inputs.entry_price is None


def test_order_facts_with_every_check_enabled():
    reader = _Reader(get_all_positions=lambda: {"positions": [{"symbol": "ETH", "notional_usd": 10.0}]},
                     get_mark_price_snapshot=lambda s: {"mark_price": 99.0, "read_at": 1.0})
    guard = _guard(max_total_notional_usd=1e6, max_entry_deviation_from_mark=0.05, max_planned_loss_to_equity=0.1)
    guard._intent_source = lambda: SimpleNamespace(intent_id="intent-7", stop_price=90.0, entry_price=101.0)
    inputs = _mark_executor(reader)._order_inputs_for_guard(guard, side="long", resulting=100.0, entry_price=None)
    assert inputs.total_notional_usd == 110.0 and inputs.mark_price == 99.0
    # No entry price given: the reader's mid is the price the order is sized at.
    assert inputs.entry_price == 100.0
    assert inputs.intent_id == "intent-7" and inputs.stop_price == 90.0


def test_order_facts_fall_back_to_the_planned_entry_when_no_mid():
    reader = _Reader(mid=OSError("down"), get_mark_price_snapshot=lambda s: {"mark_price": 99.0, "read_at": 1.0})
    guard = _guard(max_entry_deviation_from_mark=0.05)
    with bound_order_context(stop_price=95.0, entry_price=98.0):
        inputs = _mark_executor(reader)._order_inputs_for_guard(guard, side="long", resulting=1.0, entry_price=0.0)
    assert inputs.entry_price == 98.0 and inputs.stop_price == 95.0
    none_known = _mark_executor(_Reader(mid=None, get_mark_price_snapshot=lambda s: {}))._order_inputs_for_guard(
        guard, side="long", resulting=1.0, entry_price=None)
    # Nothing known: unknown, which the enabled check then fails closed on.
    assert none_known.entry_price is None


def test_governed_intent_source_errors_mean_no_intent():
    assert guards._governed_intent(SimpleNamespace()) is None
    broken = SimpleNamespace(_intent_source=lambda: (_ for _ in ()).throw(RuntimeError("x")))
    assert guards._governed_intent(broken) is None
