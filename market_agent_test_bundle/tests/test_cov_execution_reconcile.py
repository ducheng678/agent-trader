"""Reconciliation edge cases: journal pairing, exchange state parsing, takeover rules and the
executor's startup hook. Anything that cannot be resolved halts risk increases."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from market_agent.execution import lease as trader_lease
from market_agent.execution import reconcile
from market_agent.execution.gateway import reconciliation as gateway_reconciliation
from market_agent.execution.reconcile import (
    _order_state,
    journaled_order_ids,
    pending_requests,
    reconcile_exchange_on_takeover,
    reconcile_order_journal,
)


def _entry(seq: int, kind: str, phase: str, *, call_id: str = "", method: str = "place_market_order",
           cloid: str = "", ts: str = "2026-01-01T00:00:00Z", **payload: Any) -> Dict[str, Any]:
    body = {"phase": phase, "method": method, **payload}
    if call_id:
        body["call_id"] = call_id
    return {"seq": seq, "kind": kind, "ts": ts, "client_order_id": cloid, "payload": body}


class _Halt:
    def __init__(self) -> None:
        self.reasons: List[tuple] = []

    def halt(self, reason: str, *, actor: str) -> Dict[str, Any]:
        self.reasons.append((reason, actor))
        return {"halted": True, "reason": reason, "actor": actor}


class _Journal:
    def __init__(self, entries: Optional[List[Dict[str, Any]]] = None, *, fail_append: bool = False,
                 fail_read: bool = False) -> None:
        self.entries = list(entries or [])
        self.appended: List[tuple] = []
        self.fail_append = fail_append
        self.fail_read = fail_read
        self.path = "/tmp/fake-journal"

    def iter_entries(self) -> Any:
        if self.fail_read:
            raise OSError("unreadable")
        return iter(self.entries)

    def append(self, kind: str, payload: Dict[str, Any], **kwargs: Any) -> None:
        if self.fail_append:
            raise OSError("disk full")
        self.appended.append((kind, payload, kwargs))


class _Exec:
    def __init__(self, statuses: Dict[str, Any], *, symbol: str = "BTC") -> None:
        self.statuses = statuses
        self.symbol = symbol
        self.halt = _Halt()

    def _query_order_status_by_cloid(self, cloid: str) -> Any:
        answer = self.statuses[cloid]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    def _halt_switch(self) -> _Halt:
        return self.halt

    def _get_order_journal(self) -> Any:
        return None


def _status(state: str) -> Dict[str, Any]:
    return {"status": "order", "order": {"status": state, "order": {"origSz": "1", "sz": "0", "oid": 7}}}


# --------------------------------------------------------------------------- pending_requests


def test_pending_requests_pair_by_call_id_request_seq_and_legacy_lifo():
    entries = [
        _entry(1, "order", "requested", call_id="a", cloid="0xa"),
        _entry(2, "order", "submitting", call_id="a", cloid="0xa2"),
        _entry(3, "order", "submitting", call_id="a", cloid="0xa2"),  # duplicate id ignored
        _entry(4, "order", "submitting", call_id="ghost", cloid="0xg"),  # no matching request
        _entry(5, "close", "requested", call_id="b", cloid="0xb"),
        _entry(6, "close", "completed", call_id="b"),
        _entry(7, "order", "requested", method="legacy"),
        _entry(8, "order", "requested", method="legacy"),
        _entry(9, "order", "completed", method="legacy"),  # pairs with the newest legacy request (8)
        _entry(10, "order", "requested", call_id="c", cloid="0xc"),
        _entry(11, "order", "reconciled", request_seq=10),
        _entry(12, "order", "reconcile_unresolved", request_seq=1),  # not terminal
        {"seq": 13, "kind": "order", "payload": "junk"},
        _entry(14, "cancel", "requested", call_id="d"),  # not an order kind
        _entry(15, "order", "error", call_id="unknown"),
    ]
    pending = pending_requests(entries)
    assert [item["seq"] for item in pending] == [1, 7]
    assert pending[0]["client_order_ids"] == ["0xa", "0xa2"]
    assert pending[1]["client_order_ids"] == []


def test_pending_requests_keep_only_calls_of_a_previous_process():
    entries = [
        _entry(1, "order", "requested", call_id="old", ts="2026-01-01T00:00:00Z"),
        _entry(2, "order", "requested", call_id="new", ts="2026-06-01T00:00:00Z"),
        _entry(3, "order", "requested", call_id="nots", ts="not a date"),
    ]
    cutoff = pending_requests(entries, before_epoch=1767225600.0 + 86400)  # 2026-01-02
    # An unparseable timestamp is kept: it may belong to a crashed run.
    assert [item["seq"] for item in cutoff] == [1, 3]


# --------------------------------------------------------------------------- order states


@pytest.mark.parametrize("status,state", [
    ("junk", "unknown"),
    ({"status": "unknownOid"}, "not_found"),
    ({"status": "order"}, "unknown"),
    (_status("filled"), "filled"),
    (_status("open"), "open"),
    (_status("triggered"), "open"),
    (_status("canceled"), "not_live"),
    (_status("perpMarginRejected"), "not_live"),
    (_status("reduceOnlyCanceled"), "not_live"),
    (_status("expired"), "not_live"),
    (_status("weird"), "unknown"),
    ({"status": "order", "order": {"status": "filled", "order": "junk"}}, "filled"),
])
def test_order_state_parsing(status, state):
    assert _order_state(status)[0] == state


# --------------------------------------------------------------------------- reconcile_order_journal


def test_reconcile_resolves_and_journals_each_outcome():
    journal = _Journal([
        _entry(1, "order", "requested", call_id="nosend"),
        _entry(2, "order", "requested", call_id="filled", cloid="0xf"),
        _entry(3, "order", "requested", call_id="tp", cloid="0xt", method="place_reduce_only_tpsl_order"),
        _entry(4, "order", "requested", call_id="dead", cloid="0xd"),
        _entry(5, "close", "requested", call_id="gone", cloid="0xn", method="reduce_position"),
    ])
    executor = _Exec({"0xf": _status("filled"), "0xt": _status("open"), "0xd": _status("canceled"),
                      "0xn": {"status": "unknownOid"}})
    report = reconcile_order_journal(executor, journal=journal)
    assert report.ok and report.halt is None and report.checked == 5
    assert [r.outcome for r in report.resolutions] == ["not_sent", "filled", "open_reduce_only", "not_live", "not_found"]
    assert [p["phase"] for _, p, _ in journal.appended] == ["reconciled"] * 5
    assert journal.appended[1][2]["client_order_id"] == "0xf"
    assert report.as_dict()["unresolved"] == 0


def test_reconcile_halts_on_a_resting_risk_increase_a_failed_lookup_or_an_unknown_answer():
    journal = _Journal([
        _entry(1, "order", "requested", call_id="open", cloid="0xo"),
        _entry(2, "order", "requested", call_id="lost", cloid="0xl"),
        _entry(3, "order", "requested", call_id="odd", cloid="0xu"),
    ])
    executor = _Exec({"0xo": _status("open"), "0xl": TimeoutError("info down"), "0xu": _status("weird")})
    report = reconcile_order_journal(executor, journal=journal)
    assert [r.outcome for r in report.unresolved] == ["open_order", "lookup_failed", "unknown"]
    assert [p["phase"] for _, p, _ in journal.appended] == ["reconcile_unresolved"] * 3
    assert report.halt["halted"] is True and executor.halt.reasons[0][1] == "reconcile"
    assert "3 journaled order call(s)" in executor.halt.reasons[0][0]
    assert report.resolutions[1].orders[0]["error"].startswith("TimeoutError")


def test_an_unjournaled_resolution_stays_unresolved_and_halts():
    journal = _Journal([_entry(1, "order", "requested", call_id="x", cloid="0xf")], fail_append=True)
    halt = _Halt()
    report = reconcile_order_journal(_Exec({"0xf": _status("filled")}), journal=journal, halt_switch=halt)
    assert report.resolutions[0].outcome == "filled+journal_failed" and not report.ok
    assert halt.reasons


def test_reconcile_without_a_journal_checks_nothing():
    report = reconcile_order_journal(_Exec({}))
    assert report.checked == 0 and report.ok


# --------------------------------------------------------------------------- takeover


class _Reader:
    def __init__(self, orders: Any, positions: Any) -> None:
        self.orders = orders
        self.positions = positions

    def get_frontend_open_orders(self) -> Any:
        if isinstance(self.orders, BaseException):
            raise self.orders
        return self.orders

    def get_all_positions(self) -> Any:
        if isinstance(self.positions, BaseException):
            raise self.positions
        return self.positions


class _Canceller:
    def __init__(self, symbol: str, answer: Any) -> None:
        self.symbol = symbol
        self.answer = answer
        self.calls: List[tuple] = []

    def cancel_entry_order(self, *, oid: int, reason: str) -> Any:
        self.calls.append((oid, reason))
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


def test_journaled_order_ids_ignore_notes_and_booleans():
    entries = [
        {"kind": "order", "client_order_id": "0xAB", "payload": {"orders": [{"oid": 5, "cloid": "0xCD"}],
                                                                "client_order_ids": ["0xEF", ""], "flag": True}},
        {"kind": "note", "payload": {"cloid": "0x99", "oid": 1}},
    ]
    cloids, oids = journaled_order_ids(entries)
    assert cloids == {"0xab", "0xcd", "0xef"} and oids == {"5"}


def test_takeover_adopts_exits_and_journaled_orders_and_cancels_unknown_ones():
    orders = [
        {"coin": "BTC", "oid": 1, "reduceOnly": True},
        {"coin": "BTC", "oid": 2, "cloid": "0xAA"},
        {"coin": "BTC", "oid": 3},
        {"coin": "ETH", "oid": 4, "reduceOnly": "false"},
        {"coin": "SOL", "oid": 5},
        {"coin": "DOGE", "oid": 6},
        {"coin": "", "oid": 7},
        "junk",
    ]
    positions = {"positions": [{"symbol": "BTC", "size": 0.5}, {"coin": "eth", "szi": "-1"}, {"symbol": "SOL", "size": 0},
                               "junk"]}
    own = _Canceller("BTC", {"accepted": True})
    others = {"ETH": _Canceller("ETH", {"accepted": True}), "SOL": _Canceller("SOL", OSError("timeout")),
              "DOGE": _Canceller("DOGE", {"accepted": False, "message": "rejected"})}
    executor = SimpleNamespace(symbol="BTC", reader=_Reader(orders, positions), cancel_entry_order=own.cancel_entry_order)
    journal = _Journal([{"kind": "order", "payload": {"cloid": "0xaa"}}])
    halt = _Halt()
    report = reconcile_exchange_on_takeover(executor, journal=journal, halt_switch=halt, executor_for=others.__getitem__)
    assert report.open_orders == 8
    assert [(o["oid"], o["rule"]) for o in report.adopted_orders] == [
        (1, "reduce_only_adopted"), (2, "journaled_left_to_journal_reconcile")]
    assert [o["oid"] for o in report.cancelled_orders] == [3, 4]
    assert own.calls == [(3, "takeover_unknown_order")] and others["ETH"].calls == [(4, "takeover_unknown_order")]
    failed = {(item.get("oid"), item["error"]) for item in report.failed}
    assert failed == {(5, "OSError: timeout"), (6, "rejected"), (7, "order missing coin or oid")}
    assert report.positions == [{"symbol": "BTC", "size": 0.5, "rule": "adopted"},
                                {"symbol": "ETH", "size": -1.0, "rule": "adopted"}]
    assert halt.reasons[0][1] == "failover" and report.halt["halted"] is True
    assert journal.appended[-1][0] == "note" and journal.appended[-1][1]["event"] == "takeover_reconcile"


def test_takeover_halts_when_nothing_can_be_read():
    executor = _Exec({})
    executor.reader = _Reader(ConnectionError("down"), ConnectionError("down"))
    journal = _Journal(fail_read=True, fail_append=True)
    report = reconcile_exchange_on_takeover(executor, journal=journal)
    assert [item["stage"] for item in report.failed] == ["list_open_orders", "list_positions"]
    assert executor.halt.reasons and report.as_dict()["ok"] is False


def test_clean_takeover_does_not_halt():
    executor = _Exec({})
    executor.reader = _Reader([], {"positions": []})
    report = reconcile_exchange_on_takeover(executor)
    assert report.ok and report.halt is None and executor.halt.reasons == []


# --------------------------------------------------------------------------- the executor's startup hook


class _Lease:
    def __init__(self) -> None:
        self.reconciled = False
        self.acquired_at = 0.0

    def needs_reconcile(self) -> bool:
        return not self.reconciled

    def mark_reconciled(self) -> None:
        self.reconciled = True


def _executor(monkeypatch, *, enabled: bool = True) -> Any:
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    from market_agent.exchange import HyperliquidExecutor

    reader = SimpleNamespace(account_address="0x0", get_frontend_open_orders=lambda: [],
                             get_all_positions=lambda: {"positions": []})
    executor = HyperliquidExecutor(reader, "BTC")
    executor.enabled = enabled
    return executor


def test_takeover_reconcile_runs_once_per_lease(monkeypatch, tmp_path):
    held = _Lease()
    monkeypatch.setattr(trader_lease, "active_lease", lambda: held)
    calls: List[Any] = []
    monkeypatch.setattr(reconcile, "reconcile_exchange_on_takeover",
                        lambda executor, **kw: calls.append(kw) or reconcile.TakeoverReport())
    executor = _executor(monkeypatch)
    assert executor._takeover_reconcile(None) is True
    assert held.reconciled and len(calls) == 1
    assert executor._takeover_reconcile(None) is False
    executor.enabled = False
    held.reconciled = False
    assert executor._takeover_reconcile(None) is False


def test_a_failing_takeover_reconcile_halts(monkeypatch, tmp_path):
    monkeypatch.setattr(trader_lease, "active_lease", lambda: _Lease())

    def boom(executor: Any, **kw: Any) -> Any:
        raise RuntimeError("exchange down")

    monkeypatch.setattr(reconcile, "reconcile_exchange_on_takeover", boom)
    executor = _executor(monkeypatch)
    assert executor._takeover_reconcile(None) is True
    status = executor._halt_switch().status()
    assert status["halted"] is True and "takeover reconciliation failed" in status["reason"]


def test_startup_reconcile_halts_in_strict_mode_when_the_journal_cannot_open(monkeypatch):
    executor = _executor(monkeypatch)

    def broken() -> Any:
        raise OSError("bad key")

    monkeypatch.setattr(executor, "_get_order_journal", broken)
    monkeypatch.setattr(gateway_reconciliation.order_journal, "journal_required", lambda: True)
    assert executor.reconcile_on_startup() is None
    assert executor._halt_switch().status()["halted"] is True


def test_startup_reconcile_halts_when_reconciliation_itself_fails(monkeypatch, tmp_path):
    executor = _executor(monkeypatch)
    executor.order_journal = _Journal()
    executor.order_journal.path = str(tmp_path / "unique.jsonl")

    def boom(executor: Any, **kw: Any) -> Any:
        raise ValueError("corrupt journal")

    monkeypatch.setattr(reconcile, "reconcile_order_journal", boom)
    assert executor.reconcile_on_startup(force=True) is None
    assert "startup reconciliation failed" in executor._halt_switch().status()["reason"]


def test_startup_reconcile_runs_once_per_journal_unless_forced(monkeypatch, tmp_path, capsys):
    executor = _executor(monkeypatch)
    executor.order_journal = _Journal([_entry(1, "order", "requested", call_id="x")])
    executor.order_journal.path = str(tmp_path / "once.jsonl")
    first = executor.reconcile_on_startup(before_epoch=10**10)
    assert first is not None and first.checked == 1 and first.ok
    assert "[startup_reconcile] checked=1" in capsys.readouterr().out
    assert executor.reconcile_on_startup() is None
    assert executor.reconcile_on_startup(force=True, before_epoch=0.0).checked == 0


def test_process_start_epoch_honours_the_compat_module_override(monkeypatch):
    compat = sys.modules.get("market_agent.exchange")
    assert compat is not None
    assert gateway_reconciliation._process_started_epoch() == gateway_reconciliation._PROCESS_STARTED_EPOCH
    monkeypatch.setattr(compat, "_PROCESS_STARTED_EPOCH", 123.0, raising=False)
    assert gateway_reconciliation._process_started_epoch() == 123.0


def test_executor_factory_caches_per_symbol(monkeypatch):
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    build = gateway_reconciliation._executor_factory(SimpleNamespace(account_address="0x0"))
    assert build("ETH") is build("ETH") and build("ETH").symbol == "ETH"
