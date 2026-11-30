"""Emergency cancel-all and flatten: every failure is reported, and one symbol's failure never
stops the others. The halt is tripped before anything else."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from market_agent.execution import emergency
from market_agent.execution.risk_guard import HaltSwitch


class _Reader:
    account_address = "0x0"

    def __init__(self, orders: Any = None, positions: Any = None) -> None:
        self.orders = orders if orders is not None else []
        self.positions = positions if positions is not None else []

    def get_frontend_open_orders(self) -> Any:
        if isinstance(self.orders, BaseException):
            raise self.orders
        return self.orders

    def get_all_positions(self) -> Any:
        if isinstance(self.positions, BaseException):
            raise self.positions
        return {"positions": self.positions}

    def get_position_snapshot(self, symbol: str) -> Dict[str, Any]:
        for position in self.positions:
            if position.get("symbol") == symbol:
                return dict(position)
        return {"symbol": symbol, "size": 0.0}


class _Executor:
    """Answers per call: ``cancel``/``close`` hold a result dict or an exception."""

    def __init__(self, symbol: str, *, cancel: Any = None, close: Any = None, detector: bool = True) -> None:
        self.symbol = symbol
        self.cancel = cancel if cancel is not None else {"accepted": True, "mode": "live", "actions": []}
        self.close = close if close is not None else {"mode": "live", "actions": [{"market_close": {"status": "ok"}}]}
        self.calls: List[tuple] = []
        if detector:
            self._result_has_exchange_error = lambda payload: "err" in repr(payload)

    def cancel_entry_order(self, *, oid: int, reason: str) -> Any:
        self.calls.append(("cancel", oid, reason))
        if isinstance(self.cancel, BaseException):
            raise self.cancel
        return self.cancel

    def close_position(self, side: str, reason: str, position_before: Optional[dict] = None) -> Any:
        self.calls.append(("close", side, reason, position_before))
        if isinstance(self.close, BaseException):
            raise self.close
        return self.close


def _factory(executors: Dict[str, Any]) -> Any:
    def build(symbol: str) -> Any:
        executor = executors[symbol]
        if isinstance(executor, BaseException):
            raise executor
        return executor

    return build


def test_cancel_all_reports_a_failed_order_listing():
    out = emergency.cancel_all(_Reader(orders=ConnectionError("info down")), executor_for=_factory({}))
    assert out["ok"] is False and out["cancelled"] == []
    assert out["failed"] == [{"stage": "list_open_orders", "error": "info down"}]


def test_cancel_all_files_every_order_and_continues_past_failures():
    orders = [
        {"coin": "BTC", "oid": 1, "reduceOnly": True},
        {"coin": "", "oid": 2},
        {"coin": "ETH"},
        {"coin": "SOL", "oid": 3},
        {"coin": "DOGE", "oid": 4},
        {"coin": "ARB", "oid": 5},
        {"coin": "OP", "oid": 6},
        {"coin": "XRP", "oid": 7},
    ]
    executors = {
        "BTC": _Executor("BTC"),
        "SOL": _Executor("SOL", cancel=OSError("cancel lost")),
        "DOGE": _Executor("DOGE", cancel={"accepted": False, "mode": "live", "message": "rejected"}),
        "ARB": _Executor("ARB", cancel={"mode": "live", "actions": [{"status": "err"}]}),
        "OP": _Executor("OP", cancel={"mode": "dry_run", "message": "dry"}),
        "XRP": RuntimeError("no executor"),
    }
    out = emergency.cancel_all(_Reader(orders=orders), executor_for=_factory(executors), reason="probe")
    assert out["ok"] is False
    assert out["cancelled"] == [{"symbol": "BTC", "oid": 1, "reduce_only": True, "message": ""}]
    assert out["dry_run"] == [{"symbol": "OP", "oid": 6, "reduce_only": False, "message": "dry"}]
    failed = {(item["symbol"], item.get("error", item.get("message"))) for item in out["failed"]}
    assert failed == {
        ("", "order missing coin or oid"),
        ("ETH", "order missing coin or oid"),
        ("SOL", "cancel lost"),
        ("DOGE", "rejected"),
        ("ARB", ""),  # exchange error inside the actions: not cancelled
        ("XRP", "no executor"),
    }
    assert executors["BTC"].calls == [("cancel", 1, "probe")]


def test_cancel_result_that_is_not_a_dict_is_a_failure():
    out = emergency.cancel_all(_Reader(orders=[{"coin": "BTC", "oid": 1}]),
                               executor_for=_factory({"BTC": _Executor("BTC", cancel="ok?")}))
    assert out["ok"] is False and out["failed"][0]["message"] == ""


def test_accepted_without_an_error_detector_trusts_the_result():
    assert emergency._accepted(object(), {"accepted": True, "actions": [{"status": "err"}]}) is True
    assert emergency._accepted(object(), {"accepted": False}) is False


def test_flatten_halts_first_then_cancels_and_closes(tmp_path):
    halt = HaltSwitch(str(tmp_path / "halt.json"))
    positions = [{"symbol": "BTC", "size": 0.5}, {"symbol": "eth", "size": -2.0}, {"symbol": "SOL", "size": 0.0},
                 {"symbol": "", "size": 1.0}]
    order_seen_halted: List[bool] = []

    class Recording(_Executor):
        def cancel_entry_order(self, *, oid: int, reason: str) -> Any:
            order_seen_halted.append(bool(halt.status()["halted"]))
            return super().cancel_entry_order(oid=oid, reason=reason)

    executors = {"BTC": Recording("BTC"), "ETH": _Executor("ETH")}
    reader = _Reader(orders=[{"coin": "BTC", "oid": 9}], positions=positions)
    out = emergency.flatten(reader, reason="drill", halt_switch=halt, executor_for=_factory(executors))
    assert out["ok"] is True and out["halt"]["halted"] is True
    assert order_seen_halted == [True]  # the halt was already set when the first cancel went out
    assert halt.status()["reason"] == "flatten: drill"
    assert [(c["symbol"], c["side"]) for c in out["closed"]] == [("BTC", "long"), ("ETH", "short")]
    assert executors["ETH"].calls[0][:3] == ("close", "short", "emergency_flatten")
    assert executors["BTC"].calls[0] == ("cancel", 9, "emergency_flatten")


def test_flatten_reports_every_failure_and_keeps_going(tmp_path):
    halt = HaltSwitch(str(tmp_path / "halt.json"))
    positions = [{"symbol": "BTC", "size": 1.0}, {"symbol": "ETH", "size": 1.0}, {"symbol": "SOL", "size": -1.0},
                 {"symbol": "OP", "size": 1.0}]
    executors = {
        "BTC": _Executor("BTC", close=TimeoutError("close lost")),
        "ETH": _Executor("ETH", close={"mode": "live", "actions": [{"market_close": {"status": "err"}}]}),
        "SOL": _Executor("SOL"),
        "OP": _Executor("OP", close={"mode": "dry_run", "message": "dry"}),
    }
    reader = _Reader(orders=[{"coin": "BTC"}], positions=positions)
    out = emergency.flatten(reader, reason="x", halt_switch=halt, executor_for=_factory(executors))
    assert out["ok"] is False
    assert [c["symbol"] for c in out["closed"]] == ["SOL"]
    assert [d["symbol"] for d in out["dry_run"]] == ["OP"]
    stages = [(item.get("stage"), item["symbol"]) for item in out["failed"]]
    assert (None, "BTC") in stages and (None, "ETH") in stages and ("cancel", "BTC") in stages
    assert out["failed"][0]["error"] == "close lost"


def test_flatten_reports_an_unreadable_position_list(tmp_path):
    halt = HaltSwitch(str(tmp_path / "halt.json"))
    out = emergency.flatten(_Reader(positions=ConnectionError("down")), reason="x", halt_switch=halt,
                            executor_for=_factory({}))
    assert out["ok"] is False and out["halt"]["halted"] is True
    assert out["failed"] == [{"stage": "list_positions", "error": "down"}]


def test_flatten_uses_the_halt_file_from_the_environment(tmp_path, monkeypatch):
    path = tmp_path / "env_halt.json"
    monkeypatch.setenv("TRADING_HALT_PATH", str(path))
    out = emergency.flatten(_Reader(), reason="env", executor_for=_factory({}))
    assert out["ok"] is True and HaltSwitch(str(path)).status()["halted"] is True


def test_default_executor_factory_builds_one_executor_per_symbol(monkeypatch):
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    build = emergency._executor_factory(_Reader())
    first = build("BTC")
    assert build("BTC") is first and build("ETH") is not first
    assert first.symbol == "BTC" and first.enabled is False
