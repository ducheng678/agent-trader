"""Review 6 (SAFE-07 M1, M2): lease renewal from acquisition, and a local, conservative fencing check.

M1: the lease is renewed from the moment it is acquired, so a slow agent
build cannot let a standby take over; a loss before the agent exists still
requests shutdown.

M2: ``status()`` is served from the renewal thread's last confirmed result
(no Redis call on the order path). After a ttl without confirmation only
reduce-only orders go out (no cancels: they could remove the new leader's
stops); once the lease is known lost nothing goes out.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import pytest
from test_safe07_lease import FakeClock, FakeRedis

from market_agent.execution import lease as L
from market_agent.execution.lease import EXPIRED, HELD, LOST, UNKNOWN, FencingRefused, RedisLease

ACCOUNT = "0x" + "ab" * 20
ENTRY = {"type": "order", "grouping": "na",
         "orders": [{"a": 0, "b": True, "p": "100", "s": "1", "r": False, "t": {"limit": {"tif": "Gtc"}}}]}
REDUCE_ONLY = {"type": "order", "grouping": "na",
               "orders": [{"a": 0, "b": False, "p": "100", "s": "1", "r": True, "t": {"limit": {"tif": "Ioc"}}}]}
CANCEL = {"type": "cancel", "cancels": [{"a": 0, "o": 7}]}
MODIFY = {"type": "modify", "oid": 7, "order": REDUCE_ONLY["orders"][0]}


@pytest.fixture(autouse=True)
def _clear_registry():
    L.install_lease(None)
    yield
    L.install_lease(None)


def _lease(redis: Any, clock: Any, holder: str, ttl_ms: int = 15_000, **kwargs: Any) -> RedisLease:
    return RedisLease(redis, account_address=ACCOUNT, network="mainnet", ttl_ms=ttl_ms, holder_id=holder,
                      monotonic=kwargs.get("monotonic", clock), wall_clock=kwargs.get("wall_clock", clock))


class _CountingClient:
    """Wraps a client and counts calls; ``down`` makes every call fail like a partition."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls = 0
        self.down = False

    def __getattr__(self, name: str) -> Any:
        target = getattr(self.inner, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            if self.down:
                raise ConnectionError("partition")
            return target(*args, **kwargs)

        return call


# ---------------------------------------------------------------------- M1


class _RealTimeRedis(FakeRedis):
    """The fake Redis on the wall clock, so a real renewal thread keeps the key alive."""

    def __init__(self) -> None:
        super().__init__(time.time)  # type: ignore[arg-type]


def test_renewal_from_acquisition_keeps_the_lease_through_a_slow_agent_build():
    redis = _RealTimeRedis()
    first = RedisLease(redis, account_address=ACCOUNT, network="mainnet", ttl_ms=300, holder_id="A")
    assert first.try_acquire()
    first.start_renewal(on_lost=lambda: None)
    try:
        time.sleep(0.75)  # the agent build and convergence start take more than two ttls
        standby = RedisLease(redis, account_address=ACCOUNT, network="mainnet", ttl_ms=300, holder_id="B")
        assert not standby.try_acquire()
        assert first.status() == HELD
    finally:
        first.stop_renewal()


def test_trader_starts_renewal_before_building_the_agent(uma):
    source = open(uma.__file__, encoding="utf-8").read()
    main = source[source.index("def main("):source.index("def _install_config_version_reload")]
    assert main.index("_start_lease_renewal(held_lease") < main.index("UnifiedMarketAgent(args.query)")


def test_lease_lost_before_the_agent_exists_requests_shutdown(uma, monkeypatch):
    from market_agent.execution import risk_guard
    from market_agent.execution.process_guard import GracefulShutdown

    synced: list = []
    monkeypatch.setattr(risk_guard, "start_shared_safety_for_lease", lambda held: synced.append(held))

    class LostAtOnce:
        def start_renewal(self, on_lost: Any = None) -> None:
            on_lost()

    built: dict = {}
    shutdown = GracefulShutdown(on_request=lambda: uma._wake_built_agent(built))
    held = LostAtOnce()
    uma._start_lease_renewal(held, shutdown, built)
    assert shutdown.requested.is_set()
    assert synced == [held]

    class Agent:
        def __init__(self) -> None:
            self.wake = threading.Event()

        def _passive_event_judge_wake_event(self) -> threading.Event:
            return self.wake

    built["agent"] = Agent()
    uma._start_lease_renewal(held, GracefulShutdown(), built)
    assert built["agent"].wake.is_set()


def test_no_renewal_between_acquire_and_start_renewal_would_lose_the_lease():
    """Why M1 matters: 16 s without renewal lets the standby in."""
    clock = FakeClock()
    redis = FakeRedis(clock)
    first = _lease(redis, clock, "A")
    assert first.try_acquire()
    for _ in range(4):  # what the renewal thread does every ttl/3 during the build
        clock.advance(5.0)
        assert first.renew() == HELD
    assert not _lease(redis, clock, "B").try_acquire()
    clock.advance(16.0)  # renewals stop
    assert _lease(redis, clock, "B").try_acquire()
    assert first.renew() == LOST


# ---------------------------------------------------------------------- M2


def test_status_and_fencing_check_never_call_redis():
    clock = FakeClock()
    client = _CountingClient(FakeRedis(clock))
    held = _lease(client, clock, "A")
    assert held.try_acquire()
    L.install_lease(held)
    calls = client.calls
    for _ in range(50):
        assert held.status() == HELD
        L.check_action(ENTRY)
        L.check_action(CANCEL)
    assert client.calls == calls


def test_partitioned_old_leader_sends_only_reduce_only_orders_after_a_ttl_and_nothing_once_lost():
    clock = FakeClock()
    redis = FakeRedis(clock)
    partitioned = _CountingClient(redis)
    old = _lease(partitioned, clock, "A")
    assert old.try_acquire()
    L.install_lease(old)
    partitioned.down = True  # A can no longer reach Redis; B can
    clock.advance(5.0)
    assert old.renew() == UNKNOWN
    # Within one ttl of the last confirmation no one else can hold the key.
    L.check_action(CANCEL)
    L.check_action(REDUCE_ONLY)
    with pytest.raises(FencingRefused, match="no new exposure"):
        L.check_action(ENTRY)

    clock.advance(15.0)  # 20 s without confirmation
    new = _lease(redis, clock, "B")
    assert new.try_acquire()
    assert old.renew() == EXPIRED
    assert old.status() == EXPIRED
    L.check_action(REDUCE_ONLY)  # exits still go out
    for action in (CANCEL, MODIFY, {"type": "scheduleCancel", "time": 1}, ENTRY):
        with pytest.raises(FencingRefused) as refused:
            L.check_action(action)
        assert refused.value.code in {"lease_expired_reduce_only", "lease_expired"}
    assert L.fencing_decision(False) is not None  # an unnamed action is not a reduce-only order
    assert L.fencing_decision(False, action_type="cancel") is not None
    assert L.fencing_decision(False, action_type="order") is None

    partitioned.down = False  # the partition heals: the next renewal sees B's token
    assert old.renew() == LOST
    for action in (REDUCE_ONLY, CANCEL, ENTRY):
        with pytest.raises(FencingRefused) as refused:
            L.check_action(action)
        assert refused.value.code == "lease_lost"


def test_renewal_is_timed_from_the_request_not_the_answer():
    clock = FakeClock()
    redis = FakeRedis(clock)

    slow = _CountingClient(redis)
    held = _lease(slow, clock, "A")
    assert held.try_acquire()
    original = redis.pexpire

    def pexpire(key: str, px: int) -> bool:
        result = original(key, px)
        clock.advance(4.0)  # the answer arrives 4 s after Redis extended the key
        return result

    redis.pexpire = pexpire  # type: ignore[method-assign]
    clock.advance(1.0)
    assert held.renew() == HELD
    clock.advance(11.5)  # 15.5 s since the request reached Redis; the key is gone there
    assert held.status() == EXPIRED


def test_renewal_thread_survives_an_unexpected_error():
    clock = FakeClock()
    held = _lease(FakeRedis(clock), clock, "A", ttl_ms=150)
    assert held.try_acquire()
    calls: list = []

    def renew() -> str:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("bug")
        return LOST

    held.renew = renew  # type: ignore[method-assign]
    lost = threading.Event()
    held.start_renewal(on_lost=lost.set)
    try:
        assert lost.wait(5.0)
    finally:
        held.stop_renewal()
    assert len(calls) >= 2
