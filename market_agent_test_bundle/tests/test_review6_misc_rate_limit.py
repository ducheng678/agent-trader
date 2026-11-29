"""Review 6: the Redis fallback keeps the shared limit, and the protective lane's debt is bounded."""

from __future__ import annotations

import threading

from market_agent.ops import rate_limit, trader_metrics
from market_agent.ops.metrics import MetricsRegistry


class VirtualClock:
    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start
        self.slept = 0.0
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self.now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.now += max(0.0, seconds)
            self.slept += max(0.0, seconds)


class DownRedis:
    def register_script(self, _script):
        def run(**_kwargs):
            raise ConnectionError("redis down")

        return run


class UpRedis:
    def register_script(self, _script):
        return lambda **_kwargs: b"0"


class StubPolicy:
    def __init__(self, section):
        self.rate_limits = section

    def model(self, model_id):
        raise KeyError(model_id)


def _sample(registry: MetricsRegistry, name: str) -> float:
    for line in registry.render().splitlines():
        if line.startswith(name + " ") or line.startswith(name + "{"):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{name} not exported")


def test_fallback_processes_setting():
    assert rate_limit.fallback_processes({}) == 4
    assert rate_limit.fallback_processes({"RATE_LIMIT_FALLBACK_PROCESSES": "8"}) == 8
    assert rate_limit.fallback_processes({"RATE_LIMIT_FALLBACK_PROCESSES": "0"}) == 1
    assert rate_limit.fallback_processes({"RATE_LIMIT_FALLBACK_PROCESSES": "x"}) == 4


def test_redis_fallback_divides_the_budget_across_processes():
    metrics = trader_metrics.use_registry(MetricsRegistry())
    try:
        limit_per_minute = 600.0  # capacity 120 at burst 0.2
        charge = rate_limit.bucket_charge("model:x:rpm", limit_per_minute, 1)
        processes = [rate_limit.RedisBucketStore(DownRedis(), processes=4) for _ in range(4)]
        granted = 0
        for store in processes:
            while store.take([charge], 1_000.0) == 0.0:
                granted += 1
        # Four processes together get one bucket, not four.
        assert granted == int(charge.capacity)
        assert all(store.in_fallback for store in processes)
        assert _sample(metrics.registry, "rate_limit_redis_fallback") == 1.0
        assert _sample(metrics.registry, "rate_limit_redis_fallback_total") >= granted
        # Refill also runs at a quarter of the rate in each process.
        store = processes[0]
        assert store.take([charge], 1_000.0 + 4.0 / charge.rate_per_second) == 0.0
        # Back on Redis: the gauge clears.
        store._client = UpRedis()
        store._script = None
        assert store.take([charge], 2_000.0) == 0.0
        assert not store.in_fallback
        assert _sample(metrics.registry, "rate_limit_redis_fallback") == 0.0
    finally:
        trader_metrics.use_registry(MetricsRegistry())


def test_scaled_charge_lets_an_oversized_request_pass_once_full():
    charge = rate_limit.bucket_charge("model:x:tpm", 10_000, 5_000)  # capacity 2000, cost capped at 2000
    scaled = rate_limit.scale_charge(charge, 0.25)
    assert scaled.capacity == charge.capacity / 4 and scaled.cost == scaled.capacity
    store = rate_limit.LocalBucketStore()
    assert store.take([scaled], 0.0) == 0.0


SECTION = {"burst_fraction": 0.2, "exchange": {
    "rest_weight_per_minute": 600, "info_weight_per_minute": 400, "protective_reserve_weight": 50,
    "info_reserve_weight": 80, "order_max_wait_seconds": 0, "info_max_wait_seconds": 0,
    "protective_max_wait_seconds": 30, "info_weight_default": 20}}


def _registry(clock: VirtualClock, store=None):
    store = store or rate_limit.LocalBucketStore()
    limiter = rate_limit.RateLimiter(store, clock=clock, sleep=clock.sleep)
    return rate_limit.RateLimitRegistry(policy=StubPolicy(SECTION), limiter=limiter, enabled=True), store


def test_protective_debt_is_bounded_and_exits_wait_at_most_two_seconds_then_send():
    clock = VirtualClock()
    registry, store = _registry(clock)
    capacity = rate_limit.bucket_charge("k", 600, 1).capacity  # 120
    key = "exchange:hyperliquid:rest"
    for _ in range(400):
        waited = registry.acquire_exchange(rate_limit.PROTECTIVE, weight=100)
        # Configured 30 s, but an exit never waits longer than the 2 s cap.
        assert waited <= rate_limit.PROTECTIVE_MAX_WAIT_CAP_SECONDS + 1e-9
        level = store.level(key)
        assert level is not None and level >= -capacity - 1e-9  # never more than one bucket of debt
    assert registry.stats["exchange_protective_overdraft"] > 0
    # Every exit was sent; the waits were bounded per exit.
    assert clock.slept <= 400 * rate_limit.PROTECTIVE_MAX_WAIT_CAP_SECONDS
    # An explicit longer wait is capped as well.
    assert registry.acquire_exchange(rate_limit.PROTECTIVE, weight=10, max_wait_seconds=60) <= 2.0 + 1e-9


def test_protective_lane_in_redis_fallback_is_never_refused():
    clock = VirtualClock()
    registry, _store = _registry(clock, rate_limit.RedisBucketStore(DownRedis(), processes=4))
    trader_metrics.use_registry(MetricsRegistry())
    try:
        for _ in range(200):
            registry.acquire_exchange(rate_limit.PROTECTIVE, weight=20)
        assert registry.stats["exchange_protective_overdraft"] > 0
    finally:
        trader_metrics.use_registry(MetricsRegistry())


def test_snapshot_names_the_store():
    registry, _ = _registry(VirtualClock())
    assert registry.snapshot()["store"] == "LocalBucketStore"
