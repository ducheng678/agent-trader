"""Review 6 (SAFE-07 H5): the halt and the guard baselines follow the lease across hosts.

Two "hosts" are two directories with their own halt and guard-state files,
sharing one fake Redis. Halted anywhere means halted everywhere; the more
conservative baseline wins; unreadable shared state at takeover starts the
new leader halted, with exits still allowed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_safe07_lease import FakeClock, FakeRedis

from market_agent.execution import risk_guard
from market_agent.execution.lease import RedisLease
from market_agent.execution.risk_guard import (
    HaltSwitch,
    PreTradeGuard,
    RiskLimits,
    SharedSafetyState,
    merge_guard_state,
)

ACCOUNT = "0x" + "ef" * 20


class Host:
    def __init__(self, root: Path, redis: Any) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.halt_path = root / "trading_halt.json"
        self.state_path = root / "risk_guard_state.json"
        self.store = SharedSafetyState(redis, account_address=ACCOUNT, network="mainnet",
                                       halt_path=self.halt_path, state_path=self.state_path)

    def activate(self) -> "Host":
        risk_guard.install_shared_safety_state(self.store)
        return self

    def guard(self, clock: Any) -> PreTradeGuard:
        limits = RiskLimits(max_leverage=0, max_position_notional_to_equity=0.0, daily_loss_limit_ratio=0.03,
                            max_drawdown_ratio=0.10, max_risk_orders_per_minute=0,
                            halt_path=str(self.halt_path), state_path=str(self.state_path))
        return PreTradeGuard(limits, clock=clock)


@pytest.fixture(autouse=True)
def _clear_store():
    risk_guard.install_shared_safety_state(None)
    yield
    risk_guard.install_shared_safety_state(None)


@pytest.fixture
def redis() -> FakeRedis:
    return FakeRedis(FakeClock())


def _check(guard: PreTradeGuard, equity: float) -> Any:
    return guard.check_risk_increase(symbol="BTC", order_notional_usd=10.0, resulting_position_notional_usd=10.0,
                                     leverage=1, account_equity_usd=equity)


def test_a_halt_on_the_old_leader_halts_the_standby_that_takes_over(tmp_path, redis):
    leader = Host(tmp_path / "a", redis).activate()
    HaltSwitch(leader.halt_path).halt("daily loss", actor="risk_guard")
    assert json.loads(redis.data[leader.store.halt_key][0])["reason"] == "daily loss"

    standby = Host(tmp_path / "b", redis)
    assert not HaltSwitch(standby.halt_path).is_halted()
    risk_guard.install_shared_safety_state(None)  # the old leader died
    standby.activate()
    assert standby.store.sync()["halt"] == "mirrored_shared_halt"
    status = HaltSwitch(standby.halt_path).status()
    assert status["halted"] and status["reason"] == "daily loss"
    decision = _check(standby.guard(lambda: 1_700_000_000.0), 1000.0)
    assert decision.code == "trading_halted"


def test_a_local_halt_is_pushed_and_a_resume_clears_every_host(tmp_path, redis):
    a = Host(tmp_path / "a", redis)
    b = Host(tmp_path / "b", redis)
    # Halted locally while the shared store was unreachable: the next sync pushes it.
    a.halt_path.write_text(json.dumps({"reason": "operator", "actor": "operator"}), encoding="utf-8")
    assert a.store.sync()["halt"] == "pushed_local_halt"
    assert b.store.sync()["halt"] == "mirrored_shared_halt"
    assert HaltSwitch(b.halt_path).is_halted()

    b.activate()
    status = HaltSwitch(b.halt_path).resume()
    assert not status["halted"] and "shared_resume_error" not in status
    # Review 7: a signed "resumed" record, not a deleted key (a missing key is never a resume).
    assert json.loads(redis.data[b.store.halt_key][0])["state"] == "resumed"
    # The resume cleared every cause of host a's halt, so host a drops its copy instead of re-halting.
    assert a.store.sync()["halt"] == "resumed_elsewhere"
    assert not HaltSwitch(a.halt_path).is_halted()


def test_resume_reports_when_the_shared_halt_cannot_be_cleared(tmp_path, redis, monkeypatch):
    monkeypatch.setenv("TRADER_LEASE_BACKEND", "redis")
    host = Host(tmp_path / "a", redis).activate()
    HaltSwitch(host.halt_path).halt("x")
    redis.down = True
    status = HaltSwitch(host.halt_path).resume()
    assert status["shared_resume_error"].startswith("shared halt not cleared")
    redis.down = False
    host.store.sync()  # the shared halt still stands: this host is halted again
    assert HaltSwitch(host.halt_path).is_halted()


def test_failover_keeps_the_daily_loss_and_drawdown_baselines(tmp_path, redis):
    day = 1_700_000_000.0
    leader = Host(tmp_path / "a", redis).activate()
    guard = leader.guard(lambda: day)
    assert _check(guard, 1000.0).allowed  # day start 1000, peak 1000
    assert _check(guard, 1010.0).allowed  # peak 1010
    leader.store.sync()
    risk_guard.install_shared_safety_state(None)

    standby = Host(tmp_path / "b", redis).activate()
    standby.store.sync()
    state = json.loads(standby.state_path.read_text(encoding="utf-8"))
    assert state["day_start_equity_usd"] == 1000.0 and state["peak_equity_usd"] == 1010.0
    # 4 % below the old leader's day start: halted, not a fresh baseline at 960.
    decision = _check(standby.guard(lambda: day), 960.0)
    assert decision.code == "daily_loss_limit"
    assert HaltSwitch(standby.halt_path).is_halted()


def test_the_guard_uses_the_synced_shared_baseline_without_a_backend_call(tmp_path, redis):
    day = 1_700_000_000.0
    host = Host(tmp_path / "a", redis).activate()
    today = "2023-11-14"
    redis.set(host.store.state_key, host.store.signed(host.store.state_key, {
        "day": today, "day_start_equity_usd": 2000.0, "peak_equity_usd": 2000.0}))
    host.store.sync()
    host.state_path.write_text(json.dumps({"day": today, "day_start_equity_usd": 1000.0}), encoding="utf-8")
    redis.down = True  # the order path must not need Redis
    assert _check(host.guard(lambda: day), 1000.0).code == "daily_loss_limit"


def test_merge_takes_the_more_conservative_baseline():
    older = {"day": "2026-11-28", "day_start_equity_usd": 5000.0, "peak_equity_usd": 1200.0}
    newer = {"day": "2026-11-29", "day_start_equity_usd": 900.0, "peak_equity_usd": 1000.0}
    merged = merge_guard_state(newer, older)
    assert merged == {"day": "2026-11-29", "day_start_equity_usd": 900.0, "peak_equity_usd": 1200.0}
    same_day = merge_guard_state({"day": "d", "day_start_equity_usd": 900.0}, {"day": "d", "day_start_equity_usd": 950.0})
    assert same_day["day_start_equity_usd"] == 950.0
    assert merge_guard_state({}, {}) == {}


def test_unreadable_shared_state_at_takeover_starts_halted_with_exits_allowed(tmp_path, monkeypatch):
    clock = FakeClock()
    redis = FakeRedis(clock)
    held = RedisLease(redis, account_address=ACCOUNT, network="mainnet", holder_id="B",
                      monotonic=clock, wall_clock=clock)
    assert held.try_acquire()
    halt_path = tmp_path / "halt.json"
    env = {"HL_ACCOUNT_ADDRESS": ACCOUNT, "HYPERLIQUID_NETWORK": "mainnet", "TRADING_HALT_PATH": str(halt_path),
           "RISK_GUARD_STATE_PATH": str(tmp_path / "state.json")}
    redis.down = True
    store = risk_guard.start_shared_safety_for_lease(held, env)
    try:
        status = HaltSwitch(halt_path).status()
        assert status["halted"] and status["actor"] == "failover"
        assert "shared safety state unreadable" in status["reason"]
        assert risk_guard.shared_safety_state() is store
    finally:
        store.stop_sync()
    # Exits: the guard only gates risk increases, and the lease (held) lets reduce-only orders out.
    from market_agent.execution import lease as L

    L.install_lease(held)
    try:
        L.check_action({"type": "order", "grouping": "na",
                        "orders": [{"a": 0, "b": False, "p": "1", "s": "1", "r": True,
                                    "t": {"limit": {"tif": "Ioc"}}}]})
    finally:
        L.install_lease(None)


def test_a_store_only_applies_to_its_own_files(tmp_path, redis):
    Host(tmp_path / "a", redis).activate()
    other = tmp_path / "other_halt.json"
    HaltSwitch(other).halt("replay")
    assert not any(key.endswith(":halt") for key in redis.data)
