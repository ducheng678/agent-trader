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
    assert halt_cli(["resume"]) == 0
    assert json.loads(capsys.readouterr().out) == {"halted": False}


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
