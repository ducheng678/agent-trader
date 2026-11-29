"""Review 6 (SAFE-07 H5): after a takeover, reconcile against the exchange, not this host's journal.

The previous leader's journal is on its own host. The new leader lists the
exchange's open orders and positions: reduce-only orders are adopted,
risk-increasing orders its journal does not know are cancelled, positions
are adopted; anything it cannot read or cancel halts risk increases.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pytest
from test_safe07_lease import FakeClock, FakeRedis

from market_agent.execution import lease as L
from market_agent.execution import reconcile
from market_agent.execution.gateway.reconciliation import StartupReconcileMixin
from market_agent.execution.lease import RedisLease

ACCOUNT = "0x" + "12" * 20


class Journal:
    def __init__(self, entries: Optional[List[Dict[str, Any]]] = None) -> None:
        self.entries = list(entries or [])
        self.path = f"/journal/{id(self)}"

    def iter_entries(self) -> Any:
        return iter(list(self.entries))

    def append(self, kind: str, payload: Any = None, **kwargs: Any) -> Dict[str, Any]:
        entry = {"kind": kind, "payload": dict(payload or {}), **kwargs}
        self.entries.append(entry)
        return entry


class Halt:
    def __init__(self) -> None:
        self.halts: List[tuple] = []

    def halt(self, reason: str, *, actor: str = "operator") -> Dict[str, Any]:
        self.halts.append((reason, actor))
        return {"halted": True, "reason": reason, "actor": actor}


class Reader:
    def __init__(self, orders: Any, positions: Any = None) -> None:
        self.orders = orders
        self.positions = positions if positions is not None else {"positions": []}

    def get_frontend_open_orders(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        if isinstance(self.orders, Exception):
            raise self.orders
        return list(self.orders)

    def get_all_positions(self) -> Dict[str, Any]:
        if isinstance(self.positions, Exception):
            raise self.positions
        return self.positions


class Executor(StartupReconcileMixin):
    enabled = True

    def __init__(self, reader: Reader, symbol: str = "BTC", journal: Optional[Journal] = None,
                 cancel_ok: bool = True) -> None:
        self.reader = reader
        self.symbol = symbol
        self.journal = journal if journal is not None else Journal()
        self.cancelled: List[tuple] = []
        self.cancel_ok = cancel_ok
        self.halt = Halt()

    def cancel_entry_order(self, *, oid: Optional[int] = None, cloid: str = "", reason: str, **_: Any) -> Dict[str, Any]:
        self.cancelled.append((self.symbol, oid, reason))
        return {"accepted": self.cancel_ok, "message": "" if self.cancel_ok else "exchange rejected"}

    def _get_order_journal(self) -> Journal:
        return self.journal

    def _halt_switch(self) -> Halt:
        return self.halt

    def _query_order_status_by_cloid(self, cloid: str) -> Any:
        return {"status": "unknownOid"}


def _order(oid: int, *, coin: str = "BTC", reduce_only: bool = False, cloid: str = "") -> Dict[str, Any]:
    return {"coin": coin, "oid": oid, "cloid": cloid or None, "reduceOnly": reduce_only, "side": "B", "sz": "1",
            "orderType": "Limit"}


@pytest.fixture(autouse=True)
def _clear_lease():
    L.install_lease(None)
    yield
    L.install_lease(None)


def test_unknown_risk_increasing_orders_are_cancelled_reduce_only_and_known_ones_kept():
    journal = Journal([{"kind": "order", "client_order_id": "0xKNOWN", "payload": {"phase": "requested"}}])
    reader = Reader(
        [_order(1, reduce_only=True), _order(2), _order(3, cloid="0xknown"), _order(4, coin="ETH")],
        {"positions": [{"symbol": "BTC", "size": 0.5}, {"symbol": "SOL", "size": 0.0}]},
    )
    executor = Executor(reader, journal=journal)
    others: Dict[str, Executor] = {}

    def executor_for(symbol: str) -> Executor:
        others.setdefault(symbol, Executor(reader, symbol))
        return others[symbol]

    report = reconcile.reconcile_exchange_on_takeover(executor, journal=journal, executor_for=executor_for)
    assert report.ok and report.halt is None
    assert [item["oid"] for item in report.cancelled_orders] == [2, 4]
    assert executor.cancelled == [("BTC", 2, "takeover_unknown_order")]
    assert others["ETH"].cancelled == [("ETH", 4, "takeover_unknown_order")]
    rules = {item["oid"]: item["rule"] for item in report.adopted_orders}
    assert rules == {1: "reduce_only_adopted", 3: "journaled_left_to_journal_reconcile"}
    assert report.positions == [{"symbol": "BTC", "size": 0.5, "rule": "adopted"}]
    note = journal.entries[-1]
    assert note["kind"] == "note" and note["payload"]["event"] == "takeover_reconcile"


def test_a_failed_cancel_or_unreadable_exchange_halts_risk_increases():
    executor = Executor(Reader([_order(9)]), cancel_ok=False)
    report = reconcile.reconcile_exchange_on_takeover(executor, journal=executor.journal)
    assert not report.ok and report.halt is not None
    assert executor.halt.halts and executor.halt.halts[0][1] == "failover"

    executor = Executor(Reader(ConnectionError("info down"), ConnectionError("info down")))
    report = reconcile.reconcile_exchange_on_takeover(executor, journal=None)
    assert {item["stage"] for item in report.failed} == {"list_open_orders", "list_positions"}
    assert executor.halt.halts[0][1] == "failover"


def test_a_previous_takeover_note_does_not_make_an_order_known():
    journal = Journal([{"kind": "note", "payload": {"event": "takeover_reconcile", "failed": [{"oid": 9}]}}])
    executor = Executor(Reader([_order(9)]), journal=journal)
    report = reconcile.reconcile_exchange_on_takeover(executor, journal=journal)
    assert [item["oid"] for item in report.cancelled_orders] == [9]


def test_startup_reconcile_runs_the_takeover_once_per_lease_token():
    clock = FakeClock()
    redis = FakeRedis(clock)
    held = RedisLease(redis, account_address=ACCOUNT, network="mainnet", holder_id="B",
                      monotonic=clock, wall_clock=clock)
    assert held.try_acquire()
    L.install_lease(held)
    executor = Executor(Reader([_order(5)]))
    executor.reconcile_on_startup(force=True)
    assert executor.cancelled == [("BTC", 5, "takeover_unknown_order")]
    assert not held.needs_reconcile()
    executor.reconcile_on_startup(force=True)
    assert len(executor.cancelled) == 1

    # Without a lease (single host, no backend) nothing is cancelled.
    L.install_lease(None)
    plain = Executor(Reader([_order(6)]))
    plain.reconcile_on_startup(force=True)
    assert plain.cancelled == []
