"""SAFE-07: cross-host leader lease with a fencing token and a standby.

A fake Redis (in memory, the commands the lease uses, with a controllable
clock for PX expiry) stands in for the shared Redis: a second host is
blocked, a standby takes over after expiry, and the stale holder's orders
are refused by the fencing check.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, Optional, Tuple

import pytest

from market_agent.execution import lease
from market_agent.execution.lease import FencingRefused, LeaseConfig, LeaseConfigError, RedisLease

ACCOUNT = "0x" + "cd" * 20


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeRedis:
    """GET, SET (NX/XX/PX), INCR, PEXPIRE, DELETE with millisecond expiry on a fake clock."""

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.data: Dict[str, Tuple[str, Optional[float]]] = {}
        self.down = False
        self._lock = threading.Lock()

    def _check(self) -> None:
        if self.down:
            raise ConnectionError("redis down")

    def _live(self, key: str) -> Optional[str]:
        item = self.data.get(key)
        if item is None:
            return None
        value, expires = item
        if expires is not None and self.clock() * 1000.0 >= expires:
            del self.data[key]
            return None
        return value

    def get(self, key: str) -> Optional[bytes]:
        self._check()
        with self._lock:
            value = self._live(key)
            return None if value is None else value.encode()  # bytes, like redis-py without decode_responses

    def set(self, key: str, value: Any, nx: bool = False, xx: bool = False, px: Optional[int] = None) -> Optional[bool]:
        self._check()
        with self._lock:
            exists = self._live(key) is not None
            if (nx and exists) or (xx and not exists):
                return None
            expires = self.clock() * 1000.0 + px if px is not None else None
            self.data[key] = (str(value), expires)
            return True

    def incr(self, key: str) -> int:
        self._check()
        with self._lock:
            current = self._live(key)
            value = int(current or 0) + 1
            expires = self.data[key][1] if key in self.data else None
            self.data[key] = (str(value), expires)
            return value

    def pexpire(self, key: str, px: int) -> bool:
        self._check()
        with self._lock:
            value = self._live(key)
            if value is None:
                return False
            self.data[key] = (value, self.clock() * 1000.0 + px)
            return True

    def delete(self, key: str) -> int:
        self._check()
        with self._lock:
            return 1 if self.data.pop(key, None) is not None else 0


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def redis(clock: FakeClock) -> FakeRedis:
    return FakeRedis(clock)


def _lease(redis: FakeRedis, clock: FakeClock, holder: str, ttl_ms: int = 15_000) -> RedisLease:
    return RedisLease(redis, account_address=ACCOUNT, network="mainnet", ttl_ms=ttl_ms, holder_id=holder,
                      monotonic=clock, wall_clock=clock)


@pytest.fixture(autouse=True)
def _clear_registry():
    lease.install_lease(None)
    yield
    lease.install_lease(None)


def test_second_host_is_blocked_while_the_lease_is_held(redis, clock):
    first = _lease(redis, clock, "host-a")
    second = _lease(redis, clock, "host-b")
    assert first.try_acquire() and first.token == 1
    assert not second.try_acquire()
    assert first.status() == lease.HELD
    clock.advance(10)
    assert first.renew() == lease.HELD
    clock.advance(10)  # 20 s since acquisition, 10 s since renewal: still held
    assert not second.try_acquire()
    assert first.status() == lease.HELD


def test_standby_takes_over_after_expiry_with_a_newer_token(redis, clock):
    first = _lease(redis, clock, "host-a")
    standby = _lease(redis, clock, "host-b")
    assert first.try_acquire()
    clock.advance(16)  # host-a stopped renewing (crash, partition)
    assert standby.try_acquire()
    assert standby.token == 2 and standby.token > (first.token or 0)
    assert standby.status() == lease.HELD
    # Without a confirmed renewal for a whole ttl the stale holder is expired
    # (served locally, no Redis call); its next renewal sees the newer token
    # and it is lost for good.
    assert first.status() == lease.EXPIRED
    assert first.renew() == lease.LOST
    assert first.status() == lease.LOST
    assert first.lost


def test_stale_holders_orders_are_refused_by_fencing_exits_included(redis, clock):
    first = _lease(redis, clock, "host-a")
    assert first.try_acquire()
    lease.install_lease(first)
    entry = {"type": "order", "grouping": "na",
             "orders": [{"a": 0, "b": True, "p": "100", "s": "1", "r": False, "t": {"limit": {"tif": "Ioc"}}}]}
    exit_order = {**entry, "orders": [{**entry["orders"][0], "r": True}]}
    lease.check_action(entry)
    clock.advance(16)
    standby = _lease(redis, clock, "host-b")
    assert standby.try_acquire()
    assert first.renew() == lease.LOST  # the renewal thread's next attempt
    for action in (entry, exit_order, {"type": "cancel", "cancels": [{"a": 0, "o": 1}]}):
        with pytest.raises(FencingRefused) as raised:
            lease.check_action(action)
        assert raised.value.code == "lease_lost"
    lease.install_lease(standby)
    lease.check_action(entry)


def test_backend_outage_refuses_risk_increases_but_keeps_exits(redis, clock):
    held = _lease(redis, clock, "host-a")
    assert held.try_acquire()
    lease.install_lease(held)
    redis.down = True
    assert held.renew() == lease.UNKNOWN
    entry = {"type": "updateLeverage", "asset": 0, "isCross": True, "leverage": 2}
    with pytest.raises(FencingRefused) as raised:
        lease.check_action(entry)
    assert raised.value.code == "lease_unknown"
    # Within one ttl of the last confirmation nobody else can hold the key: exits and cancels go out.
    lease.check_action({"type": "cancel", "cancels": [{"a": 0, "o": 1}]})
    clock.advance(16)
    with pytest.raises(FencingRefused) as raised:
        lease.check_action(entry)
    assert raised.value.code == "lease_expired"
    # Past a ttl a standby may lead: reduce-only orders only, no cancels.
    reduce_only = {"type": "order", "grouping": "na",
                   "orders": [{"a": 0, "b": False, "p": "100", "s": "1", "r": True, "t": {"limit": {"tif": "Ioc"}}}]}
    lease.check_action(reduce_only)
    with pytest.raises(FencingRefused) as raised:
        lease.check_action({"type": "scheduleCancel", "time": 1})
    assert raised.value.code == "lease_expired_reduce_only"
    # Back up after expiry: the key is gone, so the lease is lost (the process restarts as standby).
    redis.down = False
    assert held.renew() == lease.LOST
    assert held.status() == lease.LOST


def test_unclassifiable_action_is_treated_as_risk_increasing(redis, clock):
    held = _lease(redis, clock, "host-a")
    assert held.try_acquire()
    lease.install_lease(held)
    redis.down = True
    assert held.renew() == lease.UNKNOWN
    with pytest.raises(FencingRefused):
        lease.check_action({"type": "usdSend"})


def test_wait_acquire_blocks_until_expiry_then_takes_over(redis, clock):
    first = _lease(redis, clock, "host-a", ttl_ms=3_000)
    assert first.try_acquire()
    standby = _lease(redis, clock, "host-b", ttl_ms=3_000)
    waits = []

    def on_wait(reason: str) -> None:
        waits.append(reason)
        clock.advance(1.0)

    assert standby.wait_acquire(poll_seconds=0.0, on_wait=on_wait)
    assert len(waits) == 3 and waits[0] == "held by another trader"
    assert standby.token == 2


def test_wait_acquire_stops_on_shutdown(redis, clock):
    assert _lease(redis, clock, "host-a").try_acquire()
    stop = threading.Event()
    stop.set()
    assert _lease(redis, clock, "host-b").wait_acquire(stop, poll_seconds=0.01) is False


def test_renewal_thread_reports_loss(redis, clock):
    held = _lease(redis, clock, "host-a", ttl_ms=3_000)
    assert held.try_acquire()
    lost = threading.Event()
    redis.data[held.fence_key] = ("99", None)  # someone else acquired meanwhile
    held.start_renewal(on_lost=lost.set)
    assert lost.wait(5.0)
    held.stop_renewal()


def test_release_lets_the_standby_in_at_once(redis, clock):
    first = _lease(redis, clock, "host-a")
    assert first.try_acquire()
    first.release()
    assert _lease(redis, clock, "host-b").try_acquire()


def test_gateway_guard_refuses_risk_increase_without_the_lease_and_reconciles_after_takeover(redis, clock, monkeypatch):
    from market_agent.execution.gateway.guards import PreTradeGuardMixin

    class Guard(PreTradeGuardMixin):
        symbol = "BTC"
        enabled = True

        def __init__(self) -> None:
            self.journal: list = []
            self.reconciled: list = []

        def _journal_write(self, kind: str, payload: Dict[str, Any], **_k: Any) -> bool:
            self.journal.append((kind, payload))
            return True

        def reconcile_on_startup(self, *, force: bool = False, before_epoch: Optional[float] = None) -> None:
            self.reconciled.append((force, before_epoch))

    guard = Guard()
    monkeypatch.setenv("TRADER_LEASE_BACKEND", "redis")
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    result: Dict[str, Any] = {}
    assert guard._refuse_without_lease(result, side="long", order_notional_usd=10.0)
    assert result["fencing_refused"] == "lease_not_held"
    assert guard.journal[-1][0] == "fencing_refused"

    held = _lease(redis, clock, "host-b")
    assert held.try_acquire()
    lease.install_lease(held)
    result = {}
    assert not guard._refuse_without_lease(result, side="long", order_notional_usd=10.0)
    assert guard.reconciled == [(True, held.acquired_at)]
    assert not guard._refuse_without_lease({}, side="long", order_notional_usd=10.0)
    assert len(guard.reconciled) == 1  # once per token


def test_no_lease_configured_changes_nothing(monkeypatch):
    monkeypatch.delenv("TRADER_LEASE_BACKEND", raising=False)
    assert lease.fencing_decision(True) is None
    lease.check_action({"type": "order", "grouping": "na",
                        "orders": [{"a": 0, "b": True, "p": "1", "s": "1", "r": False, "t": {"limit": {"tif": "Gtc"}}}]})


def test_config_and_strict_startup_requirements():
    assert LeaseConfig.from_env({}).configured is False
    with pytest.raises(LeaseConfigError):
        LeaseConfig.from_env({"TRADER_LEASE_BACKEND": "zookeeper"})
    with pytest.raises(LeaseConfigError):
        LeaseConfig.from_env({"TRADER_LEASE_BACKEND": "redis"})
    with pytest.raises(LeaseConfigError):
        LeaseConfig.from_env({"TRADER_LEASE_BACKEND": "redis", "TRADER_LEASE_REDIS_URL": "redis://x", "TRADER_LEASE_TTL_MS": "10"})
    config = LeaseConfig.from_env({"TRADER_LEASE_BACKEND": "redis", "MARKET_AGENT_REDIS_URL": "redis://r:6379/0"})
    assert config.redis_url == "redis://r:6379/0" and config.ttl_ms == lease.DEFAULT_TTL_MS
    strict = {"ENABLE_LIVE_TRADING": "true", "MARKET_AGENT_ENVIRONMENT": "production", "TRADER_REQUIRE_LEASE": "true"}
    assert lease.lease_startup_problems(strict)
    assert lease.lease_startup_problems({**strict, "TRADER_LEASE_BACKEND": "redis", "TRADER_LEASE_REDIS_URL": "redis://x"}) == []
    assert lease.lease_startup_problems({**strict, "TRADER_REQUIRE_LEASE": "false"}) == []


def test_lease_key_is_per_account_and_network():
    assert lease.lease_key(ACCOUNT.upper(), "Mainnet") == f"agent-trader:lease:mainnet:{ACCOUNT}"
    assert lease.lease_key(ACCOUNT, "mainnet") != lease.lease_key(ACCOUNT, "testnet")


def test_local_flock_still_refuses_a_second_trader_on_the_same_host(tmp_path):
    from market_agent.execution.process_guard import InstanceAlreadyRunning, SingleInstanceLock

    env = {"TRADER_LOCK_DIR": str(tmp_path), "HL_ACCOUNT_ADDRESS": ACCOUNT, "HYPERLIQUID_NETWORK": "mainnet"}
    with SingleInstanceLock.for_trader(env):
        with pytest.raises(InstanceAlreadyRunning):
            SingleInstanceLock.for_trader(env).acquire()


def test_exchange_client_checks_the_fence_before_posting(redis, clock, monkeypatch):
    import eth_account
    from hyperliquid.utils.constants import TESTNET_API_URL

    from market_agent.execution.signer.client import gateway_exchange_class

    held = _lease(redis, clock, "host-a")
    assert held.try_acquire()
    lease.install_lease(held)
    exchange = gateway_exchange_class()(
        eth_account.Account.create(), TESTNET_API_URL, action_check=lease.check_action,
        meta={"universe": [{"name": "BTC", "szDecimals": 5}]}, spot_meta={"universe": [], "tokens": []},
        account_address=ACCOUNT,
    )
    posted: list = []
    monkeypatch.setattr(exchange, "post", lambda path, payload: posted.append(payload) or {"status": "ok"})
    exchange.order("BTC", True, 0.5, 100.0, {"limit": {"tif": "Gtc"}})
    assert len(posted) == 1
    clock.advance(16)
    assert _lease(redis, clock, "host-b").try_acquire()
    assert held.renew() == lease.LOST
    with pytest.raises(FencingRefused):
        exchange.order("BTC", True, 0.5, 100.0, {"limit": {"tif": "Gtc"}})
    with pytest.raises(FencingRefused):
        exchange.order("BTC", False, 0.5, 100.0, {"limit": {"tif": "Gtc"}}, reduce_only=True)
    assert len(posted) == 1
