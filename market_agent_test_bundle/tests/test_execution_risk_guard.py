from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from market_agent.execution import (
    HaltSwitch,
    PreTradeGuard,
    RiskLimits,
    require_explicit_network,
    verify_signer_is_not_account,
)
from market_agent.execution.__main__ import main as halt_cli


class Clock:
    def __init__(self, now: float = 1_800_000_000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


def make_guard(tmp_path, clock=None, **overrides) -> PreTradeGuard:
    limits = RiskLimits(
        halt_path=str(tmp_path / "halt.json"),
        state_path=str(tmp_path / "state.json"),
        **overrides,
    )
    return PreTradeGuard(limits, clock=clock or Clock())


def check(guard, *, order=1_000.0, position=None, leverage=3, equity=10_000.0, symbol="BTC"):
    return guard.check_risk_increase(
        symbol=symbol,
        order_notional_usd=order,
        resulting_position_notional_usd=order if position is None else position,
        leverage=leverage,
        account_equity_usd=equity,
    )


def test_defaults_are_conservative():
    limits = RiskLimits()
    assert limits.max_leverage == 5
    assert limits.max_position_notional_to_equity == 3.0
    assert limits.daily_loss_limit_ratio == 0.03
    assert limits.max_drawdown_ratio == 0.10


def test_allows_order_inside_envelope(tmp_path):
    assert check(make_guard(tmp_path)).allowed


@pytest.mark.parametrize("equity", [None, 0, -5, "nan-ish", float("nan")])
def test_unknown_equity_fails_closed(tmp_path, equity):
    decision = check(make_guard(tmp_path), equity=equity)
    assert not decision.allowed
    assert decision.code == "equity_unknown"


def test_leverage_above_cap_rejected_and_cap_applied(tmp_path):
    guard = make_guard(tmp_path)
    assert check(guard, leverage=6).code == "leverage_limit"
    assert guard.cap_leverage(40) == 5
    assert guard.cap_leverage(2) == 2


def test_position_to_equity_cap(tmp_path):
    guard = make_guard(tmp_path)
    assert check(guard, order=1_000.0, position=30_000.0).allowed
    assert check(guard, order=1_000.0, position=30_001.0).code == "position_to_equity_limit"


def test_absolute_notional_caps(tmp_path):
    guard = make_guard(tmp_path, max_order_notional_usd=500.0, max_position_notional_usd=2_000.0)
    assert check(guard, order=501.0).code == "order_notional_limit"
    assert check(guard, order=400.0, position=2_500.0).code == "position_notional_limit"


def test_symbol_allowlist(tmp_path):
    guard = make_guard(tmp_path, symbol_allowlist=frozenset({"BTC", "ETH"}))
    assert check(guard, symbol="eth").allowed
    assert check(guard, symbol="DOGE").code == "symbol_not_allowed"


def test_order_rate_limit_uses_sliding_window(tmp_path):
    clock = Clock()
    guard = make_guard(tmp_path, clock=clock, max_risk_orders_per_minute=2)
    assert check(guard).allowed
    assert check(guard).allowed
    assert check(guard).code == "order_rate_limit"
    clock.now += 61
    assert check(guard).allowed


def test_daily_loss_limit_trips_persistent_halt(tmp_path):
    clock = Clock()
    guard = make_guard(tmp_path, clock=clock, max_drawdown_ratio=0.0)
    assert check(guard, equity=10_000.0).allowed
    decision = check(guard, equity=9_700.0)
    assert decision.code == "daily_loss_limit"
    halt = json.loads((tmp_path / "halt.json").read_text())
    assert halt["actor"] == "risk_guard"
    # The halt survives recovery of equity and a new day until a person resumes.
    clock.now += 86_400
    assert check(guard, equity=10_500.0).code == "trading_halted"
    guard.halt_switch.resume()
    assert check(guard, equity=10_500.0).allowed


def test_drawdown_measured_from_peak_across_days(tmp_path):
    clock = Clock()
    guard = make_guard(tmp_path, clock=clock, daily_loss_limit_ratio=0.0)
    assert check(guard, equity=10_000.0).allowed
    clock.now += 86_400
    assert check(guard, equity=9_500.0).allowed
    clock.now += 86_400
    assert check(guard, equity=9_000.0).code == "max_drawdown"


def test_corrupt_state_fails_closed(tmp_path):
    guard = make_guard(tmp_path)
    (tmp_path / "state.json").write_text("[]")
    assert check(guard).code == "risk_state_unavailable"


def test_halt_file_and_env_flag_block_orders(tmp_path, monkeypatch):
    guard = make_guard(tmp_path)
    guard.halt_switch.halt("manual test")
    assert check(guard).code == "trading_halted"
    guard.halt_switch.resume()
    monkeypatch.setenv("TRADING_HALTED", "true")
    assert check(guard).code == "trading_halted"


def test_malformed_halt_file_counts_as_halted(tmp_path):
    (tmp_path / "halt.json").write_text("{not json")
    assert HaltSwitch(tmp_path / "halt.json").is_halted()


def test_halt_cli_round_trip(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TRADING_HALT_PATH", str(tmp_path / "halt.json"))
    assert halt_cli(["halt", "--reason", "drill"]) == 0
    assert json.loads(capsys.readouterr().out)["halted"] is True
    assert halt_cli(["status"]) == 0
    assert json.loads(capsys.readouterr().out)["reason"] == "drill"
    # A bare resume is refused: clearing a halt is a two-person action (blueprint 6.5).
    assert halt_cli(["resume"]) == 2
    capsys.readouterr()
    # The test environment allows the one-person path (strict mode refuses it).
    assert halt_cli(["resume", "--single-operator", "--reason", "drill over", "--operator", "tester"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == {"halted": False}


def test_env_limits_parse_and_reject_negative():
    limits = RiskLimits.from_env({"RISK_MAX_LEVERAGE": "3", "RISK_SYMBOL_ALLOWLIST": "btc, eth"})
    assert limits.max_leverage == 3
    assert limits.symbol_allowlist == frozenset({"BTC", "ETH"})
    with pytest.raises(ValueError):
        RiskLimits.from_env({"RISK_DAILY_LOSS_LIMIT_RATIO": "-1"})


def test_signer_must_not_be_account():
    with pytest.raises(RuntimeError):
        verify_signer_is_not_account("0xAbC", "0xabc", env={})
    verify_signer_is_not_account("0xdef", "0xabc", env={})
    verify_signer_is_not_account("0xabc", "0xabc", env={"HL_ALLOW_MAIN_WALLET_SIGNER": "true"})


def test_network_must_be_explicit():
    with pytest.raises(RuntimeError):
        require_explicit_network({})
    assert require_explicit_network({"HYPERLIQUID_NETWORK": "testnet"}) == "testnet"


# ---- executor integration -------------------------------------------------


class Reader:
    def __init__(self, snapshot):
        self.snapshot = snapshot

    def get_position_snapshot(self, symbol):
        return dict(self.snapshot)

    def get_mid_price(self, symbol):
        return 100.0

    def get_sz_decimals(self, symbol):
        return 3

    def get_market_spec(self, symbol):
        return {"max_leverage": 40, "only_isolated": False}


def make_executor(uma, tmp_path, snapshot, **limit_overrides):
    executor = uma.HyperliquidExecutor(Reader(snapshot), "BTC")
    executor.risk_guard = make_guard(tmp_path, **limit_overrides)
    calls = []
    executor.enabled = True
    executor._ensure_exchange = lambda: None
    executor._exchange = SimpleNamespace(
        market_open=lambda *args, **kwargs: calls.append(("market_open", args)) or {"status": "ok"},
        order=lambda *args, **kwargs: calls.append(("order", args)) or {"status": "ok"},
        update_leverage=lambda *args, **kwargs: calls.append(("update_leverage", args)) or {"status": "ok"},
    )
    return executor, calls


FLAT = {"symbol": "BTC", "size": 0.0, "notional_usd": 0.0, "account_equity_usd": 1_000.0}


def test_executor_market_order_over_equity_cap_never_reaches_exchange(uma, tmp_path):
    executor, calls = make_executor(uma, tmp_path, FLAT)
    result = executor.place_market_order(side="long", notional_usd=5_000.0, requested_leverage=3, reason="t")
    assert result["accepted"] is False
    assert result["risk_guard"]["code"] == "position_to_equity_limit"
    assert calls == []


def test_executor_entry_limit_blocked_while_halted(uma, tmp_path):
    executor, calls = make_executor(uma, tmp_path, FLAT)
    executor.risk_guard.halt_switch.halt("drill")
    result = executor.place_entry_limit_order(
        side="long", notional_usd=100.0, requested_leverage=3, limit_price=100.0, reason="t"
    )
    assert result["accepted"] is False
    assert result["entry_order_pending"] is False
    assert result["risk_guard"]["code"] == "trading_halted"
    assert calls == []


def test_executor_adding_to_position_counts_existing_notional(uma, tmp_path):
    snapshot = {**FLAT, "size": 25.0, "notional_usd": 2_500.0}
    executor, calls = make_executor(uma, tmp_path, snapshot)
    result = executor.place_market_order(side="long", notional_usd=600.0, requested_leverage=3, reason="t")
    assert result["risk_guard"]["code"] == "position_to_equity_limit"
    assert calls == []


def test_executor_position_target_open_is_guarded(uma, tmp_path):
    executor, calls = make_executor(uma, tmp_path, FLAT)
    result = executor.execute_position_target(
        target_side="long", target_notional_usd=5_000.0, requested_leverage=3, reason="t"
    )
    assert result["risk_guard"]["code"] == "position_to_equity_limit"
    assert not any(name == "market_open" for name, _ in calls)


def test_executor_caps_leverage_sent_to_exchange(uma, tmp_path):
    executor, calls = make_executor(uma, tmp_path, FLAT)
    result = executor.apply_requested_leverage(40)
    assert result["applied_leverage"] == 5
    assert calls[0][0] == "update_leverage" and calls[0][1][0] == 5


def test_executor_allows_order_inside_envelope(uma, tmp_path):
    executor, calls = make_executor(uma, tmp_path, FLAT)
    executor._market_open_with_qty_backoff = lambda **kwargs: {
        "accepted": True, "final_qty": kwargs["qty"], "filled_qty": kwargs["qty"], "requested_qty": kwargs["qty"]
    }
    result = executor.place_market_order(side="long", notional_usd=500.0, requested_leverage=3, reason="t")
    assert result["risk_guard"]["allowed"] is True
    assert result["accepted"] is True


# ---- process guard ---------------------------------------------------------

import os
import signal as _signal
import subprocess
import sys
import threading

from market_agent.execution.process_guard import (
    GracefulShutdown,
    InstanceAlreadyRunning,
    SingleInstanceLock,
    trader_lock_name,
)


def test_lock_name_is_per_account_and_network():
    assert trader_lock_name("0xAbC", "Mainnet") == "trader-mainnet-0xabc.lock"
    assert trader_lock_name("0xabc", "testnet") != trader_lock_name("0xabc", "mainnet")


def test_second_trader_on_same_account_is_refused(tmp_path):
    env = {"TRADER_LOCK_DIR": str(tmp_path), "HL_ACCOUNT_ADDRESS": "0xabc", "HYPERLIQUID_NETWORK": "testnet"}
    code = (
        "import sys; from market_agent.execution.process_guard import SingleInstanceLock, InstanceAlreadyRunning\n"
        "try:\n    SingleInstanceLock.for_trader(dict(%r)).acquire()\n"
        "except InstanceAlreadyRunning:\n    sys.exit(3)\n" % (env,)
    )
    with SingleInstanceLock.for_trader(env):
        holder = (tmp_path / "trader-testnet-0xabc.lock").read_text().strip()
        assert holder == str(os.getpid())
        result = subprocess.run([sys.executable, "-c", code], cwd=os.getcwd(), timeout=30)
        assert result.returncode == 3
    # Released: a new process can take it.
    result = subprocess.run([sys.executable, "-c", code], cwd=os.getcwd(), timeout=30)
    assert result.returncode == 0


def test_lock_conflict_message_names_holder(tmp_path):
    first = SingleInstanceLock(tmp_path / "x.lock").acquire()
    try:
        # flock locks are per open file description, so a second open in the
        # same process also conflicts.
        with pytest.raises(InstanceAlreadyRunning, match=str(os.getpid())):
            SingleInstanceLock(tmp_path / "x.lock").acquire()
    finally:
        first.release()


def test_sigterm_requests_shutdown_then_second_signal_forces_exit():
    woke = threading.Event()
    shutdown = GracefulShutdown(on_request=woke.set).install([_signal.SIGUSR1])
    try:
        os.kill(os.getpid(), _signal.SIGUSR1)
        assert shutdown.requested.is_set() and woke.is_set()
        with pytest.raises(KeyboardInterrupt):
            os.kill(os.getpid(), _signal.SIGUSR1)
    finally:
        shutdown.restore()


def test_loop_wait_honours_shutdown_request(uma):
    agent = object.__new__(uma.UnifiedMarketAgent)
    agent.shutdown_requested = threading.Event()
    agent._passive_event_judge_wake_event = lambda: threading.Event()
    agent._wait_for_loop_wake(0.0)
    agent.shutdown_requested.set()
    with pytest.raises(KeyboardInterrupt):
        agent._wait_for_loop_wake(0.0)


# ---- emergency cancel-all and flatten --------------------------------------

from market_agent.execution.emergency import cancel_all, flatten


class EmergencyReader:
    def __init__(self, orders, positions):
        self.orders = orders
        self.positions = positions

    def get_frontend_open_orders(self, symbol=None):
        return list(self.orders)

    def get_all_positions(self):
        return {"positions": list(self.positions)}

    def get_position_snapshot(self, symbol):
        for item in self.positions:
            if item["symbol"] == symbol:
                return dict(item)
        return {"symbol": symbol, "size": 0.0}


class EmergencyExecutor:
    def __init__(self, symbol, log, *, fail_close=False, mode="live"):
        self.symbol = symbol
        self.log = log
        self.fail_close = fail_close
        self.mode = mode

    def _result_has_exchange_error(self, actions):
        return any(isinstance(a, dict) and a.get("status") == "err" for a in actions)

    def cancel_entry_order(self, *, oid, reason):
        self.log.append(("cancel", self.symbol, oid))
        return {"mode": self.mode, "accepted": True, "actions": [{"status": "ok"}], "message": "Cancelled"}

    def close_position(self, side, reason, position_before=None):
        self.log.append(("close", self.symbol, side))
        if self.fail_close:
            return {"mode": self.mode, "actions": [{"status": "err"}], "message": "rejected"}
        return {"mode": self.mode, "actions": [{"status": "ok"}], "message": "closed"}


def test_flatten_halts_first_then_cancels_then_closes_everything(tmp_path):
    log = []
    halt = HaltSwitch(tmp_path / "halt.json")
    reader = EmergencyReader(
        orders=[{"coin": "BTC", "oid": 11}, {"coin": "ETH", "oid": 12, "reduceOnly": True}],
        positions=[{"symbol": "BTC", "size": 0.5}, {"symbol": "ETH", "size": -2.0}, {"symbol": "SOL", "size": 0.0}],
    )
    seen_halt_before_actions = []

    def executor_for(symbol):
        seen_halt_before_actions.append(halt.is_halted())
        return EmergencyExecutor(symbol, log)

    result = flatten(reader, reason="drill", halt_switch=halt, executor_for=executor_for)
    assert result["ok"] is True
    assert all(seen_halt_before_actions)
    assert log == [("cancel", "BTC", 11), ("cancel", "ETH", 12), ("close", "BTC", "long"), ("close", "ETH", "short")]
    assert halt.status()["actor"] == "emergency_flatten"


def test_flatten_reports_each_failure_and_keeps_going(tmp_path):
    log = []
    reader = EmergencyReader(orders=[], positions=[{"symbol": "BTC", "size": 1.0}, {"symbol": "ETH", "size": 1.0}])
    result = flatten(
        reader,
        reason="drill",
        halt_switch=HaltSwitch(tmp_path / "halt.json"),
        executor_for=lambda symbol: EmergencyExecutor(symbol, log, fail_close=(symbol == "BTC")),
    )
    assert result["ok"] is False
    assert [item["symbol"] for item in result["failed"]] == ["BTC"]
    assert [item["symbol"] for item in result["closed"]] == ["ETH"]


def test_dry_run_is_reported_not_failed(tmp_path):
    log = []
    reader = EmergencyReader(orders=[{"coin": "BTC", "oid": 1}], positions=[{"symbol": "BTC", "size": 1.0}])
    result = flatten(
        reader,
        reason="drill",
        halt_switch=HaltSwitch(tmp_path / "halt.json"),
        executor_for=lambda symbol: EmergencyExecutor(symbol, log, mode="dry_run"),
    )
    assert result["ok"] is True
    assert len(result["dry_run"]) == 2 and result["closed"] == [] and result["cancelled"] == []


def test_cancel_all_lists_failure_when_orders_cannot_be_read():
    class Broken:
        def get_frontend_open_orders(self, symbol=None):
            raise RuntimeError("info endpoint down")

    result = cancel_all(Broken(), executor_for=lambda symbol: None)
    assert result["ok"] is False and result["failed"][0]["stage"] == "list_open_orders"


def test_destructive_cli_commands_need_confirmation(capsys):
    assert halt_cli(["flatten", "--reason", "x"]) == 2
    assert halt_cli(["cancel-all"]) == 2


# ---- idempotent market orders ---------------------------------------------


class LookupReader(Reader):
    account_address = "0xabc"

    def __init__(self, snapshot, statuses):
        super().__init__(snapshot)
        self.statuses = list(statuses)
        self.queries = []

    def get_info_client(self):
        reader = self

        class Info:
            def query_order_by_cloid(self, user, cloid):
                reader.queries.append(str(cloid))
                item = reader.statuses.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        return Info()


def make_timeout_executor(uma, tmp_path, statuses):
    reader = LookupReader(FLAT, statuses)
    executor = uma.HyperliquidExecutor(reader, "BTC")
    executor.risk_guard = make_guard(tmp_path)
    sent = []

    def market_open(symbol, is_buy, qty, px, slippage, cloid=None):
        sent.append(str(cloid))
        raise TimeoutError("read timed out")

    executor._exchange = SimpleNamespace(market_open=market_open)
    return executor, reader, sent


def test_market_open_sends_a_client_order_id(uma, tmp_path):
    executor, _ = make_executor(uma, tmp_path, FLAT)
    seen = {}
    executor._exchange.market_open = lambda *args, cloid=None, **kwargs: seen.setdefault("cloid", cloid) and {
        "status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "5", "avgPx": "100"}}]}}
    }
    executor._market_open_with_qty_backoff(is_buy=True, qty=5.0)
    assert str(seen["cloid"]).startswith("0x") and len(str(seen["cloid"])) == 34


def test_lost_response_for_filled_order_is_not_resent(uma, tmp_path):
    filled = {"status": "order", "order": {"status": "filled", "order": {"origSz": "5.0", "sz": "0.0"}}}
    executor, reader, sent = make_timeout_executor(uma, tmp_path, [filled])
    result = executor._market_open_with_qty_backoff(is_buy=True, qty=5.0)
    assert len(sent) == 1, "a timed-out order must never be sent twice"
    assert result["accepted"] is True and result["filled_qty"] == pytest.approx(5.0)
    assert reader.queries == sent


def test_lost_response_for_unknown_order_rechecks_then_reports_failure(uma, tmp_path):
    executor, reader, sent = make_timeout_executor(uma, tmp_path, [{"status": "unknownOid"}, {"status": "unknownOid"}])
    result = executor._market_open_with_qty_backoff(is_buy=True, qty=5.0)
    assert len(sent) == 1 and len(reader.queries) == 2
    assert result["accepted"] is False and result["ambiguous"] is False
    assert executor.risk_guard.halt_switch.is_halted() is False


def test_unconfirmable_outcome_halts_trading(uma, tmp_path):
    executor, reader, sent = make_timeout_executor(uma, tmp_path, [ConnectionError("info down")])
    result = executor._market_open_with_qty_backoff(is_buy=True, qty=5.0)
    assert len(sent) == 1
    assert result["accepted"] is False and result["ambiguous"] is True
    assert executor.risk_guard.halt_switch.status()["actor"] == "executor"


# ---- key custody -----------------------------------------------------------

from market_agent.execution.key_custody import load_signing_key


def test_key_file_must_be_owner_only(tmp_path):
    key = tmp_path / "hl.key"
    key.write_text("0xkey\n")
    key.chmod(0o644)
    with pytest.raises(RuntimeError, match="chmod 600"):
        load_signing_key({"HL_SECRET_KEY_FILE": str(key)})
    key.chmod(0o600)
    assert load_signing_key({"HL_SECRET_KEY_FILE": str(key)}) == "0xkey"


def test_key_file_and_env_key_together_are_refused(tmp_path):
    key = tmp_path / "hl.key"
    key.write_text("0xkey")
    key.chmod(0o600)
    with pytest.raises(RuntimeError, match="only one"):
        load_signing_key({"HL_SECRET_KEY_FILE": str(key), "HL_SECRET_KEY": "0xother"})


def test_env_key_fallback_can_be_forbidden():
    assert load_signing_key({"HL_SECRET_KEY": "0xenv"}) == "0xenv"
    with pytest.raises(RuntimeError, match="HL_REQUIRE_KEY_FILE"):
        load_signing_key({"HL_SECRET_KEY": "0xenv", "HL_REQUIRE_KEY_FILE": "true"})
    with pytest.raises(RuntimeError, match="required"):
        load_signing_key({})


def test_reduce_close_sends_client_order_id_and_is_not_resent_after_lost_response(uma, tmp_path):
    filled = {"status": "order", "order": {"status": "filled", "order": {"origSz": "2.0", "sz": "0.0"}}}
    snapshot = {**FLAT, "size": 5.0, "notional_usd": 500.0}
    reader = LookupReader(snapshot, [filled])
    executor = uma.HyperliquidExecutor(reader, "BTC")
    executor.risk_guard = make_guard(tmp_path)
    executor.enabled = True
    executor._ensure_exchange = lambda: None
    sent = []

    def market_close(symbol, sz=None, px=None, slippage=0.05, cloid=None):
        sent.append((sz, str(cloid)))
        raise TimeoutError("read timed out")

    executor._exchange = SimpleNamespace(market_close=market_close)
    result = executor.reduce_position("long", 2.0, "trim", position_before=snapshot)
    assert len(sent) == 1 and sent[0][1].startswith("0x")
    assert result["accepted"] is True and result["ambiguous"] is False
    assert "market_close" in result["message"]
