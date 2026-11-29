"""REL-07: rate limiting toward the model providers and the exchange, and bounded fan-out."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest import mock

import pytest

from market_agent.ops import rate_limit
from market_agent.providers.base import ModelRequest, ModelResponse, ProviderError
from market_agent.providers.fallback import ProviderRouter
from market_agent.providers.policy import load_model_policy, model_policy


class VirtualClock:
    """Shared virtual time: ``sleep`` advances it (thread-safe), so waits cost no real time."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self.now

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self.now += max(0.0, seconds)


class RecordingStore(rate_limit.LocalBucketStore):
    """Local buckets that log every successful take: (time, key, cost)."""

    def __init__(self) -> None:
        super().__init__()
        self.grants: list[tuple[float, str, float]] = []
        self._log_lock = threading.Lock()

    def take(self, charges, now):
        wait = super().take(charges, now)
        if wait <= 0:
            with self._log_lock:
                self.grants.extend((now, charge.key, charge.cost) for charge in charges)
        return wait


class StubPolicy:
    def __init__(self, section, models):
        self.rate_limits = section
        self._models = models

    def model(self, model_id):
        if model_id not in self._models:
            raise KeyError(model_id)
        return SimpleNamespace(rate_limits=self._models[model_id])


def max_rolling_window(grants, key, window=60.0):
    """The most any rolling ``window`` seconds took from bucket ``key``."""
    points = sorted((at, cost) for at, name, cost in grants if name == key)
    best, start, total = 0.0, 0, 0.0
    for at, cost in points:
        total += cost
        while points[start][0] <= at - window:
            total -= points[start][1]
            start += 1
        best = max(best, total)
    return best


def registry_with(models, *, section=None, clock=None, store=None):
    clock = clock or VirtualClock()
    store = store or RecordingStore()
    limiter = rate_limit.RateLimiter(store, clock=clock, sleep=clock.sleep)
    policy = StubPolicy(section or {"burst_fraction": 0.2, "exchange": {}}, models)
    return rate_limit.RateLimitRegistry(policy=policy, limiter=limiter, enabled=True), clock, store


# ----------------------------------------------------------------- configuration


def test_policy_declares_rate_limits_per_model_as_unverified_configured_defaults():
    policy = load_model_policy()
    for model_id, entry in policy.models.items():
        limits = entry.rate_limits
        assert limits["requests_per_minute"] > 0 and limits["tokens_per_minute"] > 0, model_id
        assert limits["max_concurrent"] >= 1 and limits["verified"] is False, model_id
        assert "not a verified provider limit" in limits["source"]
    exchange = policy.rate_limits["exchange"]
    assert exchange["verified"] is False and exchange["rest_weight_per_minute"] < 1200
    assert exchange["info_reserve_weight"] > exchange["protective_reserve_weight"]


def test_policy_rejects_a_non_positive_rate_limit(tmp_path):
    from market_agent.providers.policy import ModelPolicyError

    content = json.loads(model_policy().path.read_text(encoding="utf-8"))
    content["models"]["gpt-5.4"]["rate_limits"]["requests_per_minute"] = 0
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ModelPolicyError, match="requests_per_minute"):
        load_model_policy(path)


def test_enforcement_switch_defaults_on_except_the_offline_test_environment():
    assert rate_limits_enabled({"MARKET_AGENT_ENVIRONMENT": "production"})
    assert rate_limits_enabled({})
    assert not rate_limits_enabled({"MARKET_AGENT_ENVIRONMENT": "test"})
    assert rate_limits_enabled({"MARKET_AGENT_ENVIRONMENT": "test", "RATE_LIMITS_ENABLED": "true"})
    assert not rate_limits_enabled({"MARKET_AGENT_ENVIRONMENT": "production", "RATE_LIMITS_ENABLED": "false"})


rate_limits_enabled = rate_limit.rate_limits_enabled


# ----------------------------------------------------------------- buckets


def test_no_rolling_minute_exceeds_the_configured_limit():
    clock = VirtualClock()
    store = RecordingStore()
    limiter = rate_limit.RateLimiter(store, clock=clock, sleep=clock.sleep)
    for _ in range(400):
        limiter.acquire([rate_limit.bucket_charge("k", 100, 1)], max_wait_seconds=10, label="t")
    assert max_rolling_window(store.grants, "k") <= 100 + 1e-6
    # 400 requests at 100/minute: the burst (20) plus 380 at the refill rate (80/minute).
    assert clock.now - 1_000.0 == pytest.approx(380 / 80 * 60, rel=0.01)


def test_empty_bucket_fails_fast_with_a_retryable_429_instead_of_queueing():
    clock = VirtualClock()
    limiter = rate_limit.RateLimiter(rate_limit.LocalBucketStore(), clock=clock, sleep=clock.sleep)
    charge = rate_limit.bucket_charge("k", 60, 12)  # burst 12: exactly one request
    limiter.acquire([charge], max_wait_seconds=0, label="t")
    with pytest.raises(rate_limit.RateLimitExceededError) as refused:
        limiter.acquire([charge], max_wait_seconds=1.0, label="t")
    error = refused.value
    assert error.status_code == 429 and error.retry_after > 1.0
    assert clock.now == 1_000.0  # it did not wait for a refill that could not come in time

    from market_agent.tool_calling import TRANSIENT, classify_provider_error
    from market_agent.workflow_retry_policy import RetryPolicy

    assert classify_provider_error(error)[:2] == (TRANSIENT, "rate_limit")
    assert classify_provider_error(error)[2] == pytest.approx(error.retry_after)
    assert RetryPolicy.is_retryable(error)


def test_a_charge_takes_every_bucket_or_none():
    store = rate_limit.LocalBucketStore()
    rpm = rate_limit.bucket_charge("rpm", 100, 1)
    tpm = rate_limit.bucket_charge("tpm", 1_000, 200)  # burst 200: one call
    assert store.take([rpm, tpm], 0.0) == 0.0
    assert store.take([rpm, tpm], 0.0) > 0.0
    assert store.level("rpm") == pytest.approx(19.0)  # the refused call took no request token


def test_redis_errors_fall_back_to_local_buckets():
    class BrokenRedis:
        def register_script(self, _script):
            def run(**_kwargs):
                raise ConnectionError("redis down")
            return run

    store = rate_limit.RedisBucketStore(BrokenRedis())
    charge = rate_limit.bucket_charge("k", 60, 12)
    assert store.take([charge], 0.0) == 0.0
    assert store.take([charge], 0.0) > 0.0  # still limited, locally
    assert store.errors == 2


def test_redis_store_runs_one_atomic_script_with_every_charge():
    seen = {}

    class FakeRedis:
        def register_script(self, script):
            seen["script"] = script

            def run(*, keys, args):
                seen["keys"], seen["args"] = keys, args
                return b"0"
            return run

    store = rate_limit.RedisBucketStore(FakeRedis(), prefix="p")
    charges = [rate_limit.bucket_charge("a", 60, 1), rate_limit.bucket_charge("b", 600, 5)]
    assert store.take(charges, 5.0) == 0.0
    assert seen["keys"] == ["p:a", "p:b"] and len(seen["args"]) == 1 + 4 * 2
    assert "HMGET" in seen["script"] and "EXPIRE" in seen["script"]


def test_redis_store_from_env_reuses_the_backend_redis_url():
    assert rate_limit.redis_store_from_env({}) is None
    store = rate_limit.redis_store_from_env({"MARKET_AGENT_REDIS_URL": "redis://127.0.0.1:1/0"})
    assert isinstance(store, rate_limit.RedisBucketStore)
    # Unreachable Redis: the take still answers from the local fallback.
    assert store.take([rate_limit.bucket_charge("k", 60, 1)], 0.0) == 0.0


# ----------------------------------------------------------------- models


def test_model_call_caps_concurrency_with_a_bounded_wait():
    registry, _clock, _store = registry_with(
        {"m": {"requests_per_minute": 10_000, "tokens_per_minute": 10_000_000, "max_concurrent": 2,
               "max_wait_seconds": 0.05}})
    first = registry.model_call("openai", "m", tokens=1)
    second = registry.model_call("openai", "m", tokens=1)
    first.__enter__()
    second.__enter__()
    with pytest.raises(rate_limit.RateLimitExceededError):
        with registry.model_call("openai", "m", tokens=1):
            pass
    second.__exit__(None, None, None)
    with registry.model_call("openai", "m", tokens=1):
        pass
    first.__exit__(None, None, None)
    assert registry.stats["model_concurrency_rejected"] == 1


def test_exceptions_from_the_call_pass_through_untouched():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Frozen(Exception):
        code: str = "x"

    registry, _clock, _store = registry_with({"m": {"requests_per_minute": 100, "tokens_per_minute": 10_000}})
    error = Frozen()
    with pytest.raises(Frozen) as raised:
        with registry.model_call("openai", "m", tokens=1):
            raise error
    assert raised.value is error
    assert registry.gate("model:openai:m", 4).active == 0


class FakeAdapter:
    name = "openai"

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, request):
        with self._lock:
            self.active += 1
            self.calls += 1
            self.peak = max(self.peak, self.active)
        time.sleep(0.0005)
        with self._lock:
            self.active -= 1
        return ModelResponse(provider="openai", model=request.model, text="{}", input_tokens=50, output_tokens=10)


def test_router_refusal_is_a_retryable_provider_error():
    registry, _clock, _store = registry_with(
        {"gpt-5.4": {"requests_per_minute": 5, "tokens_per_minute": 100_000, "max_wait_seconds": 0}})
    router = ProviderRouter({"openai": FakeAdapter()}, rate_limits=registry)
    request = ModelRequest(model="gpt-5.4", system="s", user="u", max_output_tokens=16)
    router.complete(request)  # burst of 1 (20% of 5)
    with pytest.raises(ProviderError) as refused:
        router.complete(request)
    assert refused.value.retryable is True and "rate limit" in str(refused.value)


def test_event_burst_of_500_stays_within_rpm_and_tpm_without_deadlock(tmp_path):
    from market_agent.events import EventFileWatcher

    path = tmp_path / "events.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for index in range(500):
            handle.write(json.dumps({"source": "burst", "item_id": f"e{index}", "title": f"event {index}",
                                     "seen_at": "2026-11-29T00:00:00+00:00"}) + "\n")
    watcher = EventFileWatcher(path, "beginning", 50, offset_path=tmp_path / "offset.json",
                               dead_letter_path=tmp_path / "dead.jsonl", signing_key=b"0" * 32,
                               require_signature=False, resume_max_age_seconds=0, max_events_per_poll=64)
    rpm, tpm = 120, 40_000
    registry, clock, store = registry_with(
        {"gpt-5.4": {"requests_per_minute": rpm, "tokens_per_minute": tpm, "max_concurrent": 4,
                     "max_wait_seconds": 20}})
    adapter = FakeAdapter()
    router = ProviderRouter({"openai": adapter}, rate_limits=registry)
    refusals = []
    served = []

    def decide(event):
        request = ModelRequest(model="gpt-5.4", system="system prompt " * 20, user=json.dumps(event),
                               max_output_tokens=128)
        for _ in range(200):
            try:
                router.complete(request)
                served.append(event["item_id"])
                return
            except ProviderError as error:
                assert error.retryable
                refusals.append(1)
                clock.sleep(1.0)  # backoff, in virtual time
        raise AssertionError("decision never served")

    polls = 0
    pool = ThreadPoolExecutor(max_workers=32)
    futures = []
    while True:
        batch = watcher.poll()
        if not batch:
            break
        polls += 1
        assert len(batch) <= 64
        futures.extend(pool.submit(decide, event) for event in batch)
    pool.shutdown(wait=False)
    deadline = time.monotonic() + 60
    for future in futures:
        future.result(timeout=max(0.1, deadline - time.monotonic()))  # a deadlock fails here
    assert polls >= 8 and watcher.stats["polls_capped"] >= 7
    assert len(served) == 500 == adapter.calls
    assert adapter.peak <= 4
    assert max_rolling_window(store.grants, "model:openai:gpt-5.4:rpm") <= rpm + 1e-6
    assert max_rolling_window(store.grants, "model:openai:gpt-5.4:tpm") <= tpm + 1e-6
    assert refusals  # the burst was pushed back, not queued without bound


# ----------------------------------------------------------------- live path


class _Breaker:
    def __init__(self):
        self.failures = 0

    def acquire(self, model):
        return "allow"

    def record(self, model, success):
        if not success:
            self.failures += 1
        return False

    def state(self, model):
        return "closed"

    failure_threshold = 5
    cooldown_seconds = 60.0


def _engine(client):
    from market_agent.tool_calling import ToolCallingMixin

    engine = ToolCallingMixin()
    engine.client = client
    engine.openai_max_attempts = 3
    engine.openai_retry_delay_seconds = 0.0
    engine.retry_sleep = lambda _seconds: None
    engine.provider_breaker = _Breaker()
    return engine


def test_live_path_rate_limit_is_a_transient_429_that_feeds_breaker_and_backoff(monkeypatch):
    from market_agent.tool_calling import LLMCallError

    registry, _clock, _store = registry_with(
        {"gpt-5.4": {"requests_per_minute": 5, "tokens_per_minute": 1_000_000, "max_wait_seconds": 0}})
    monkeypatch.setattr(rate_limit, "_default", registry)
    client = mock.Mock()
    client.create.return_value = SimpleNamespace(output=[], usage=None, model="gpt-5.4")
    engine = _engine(client)
    engine._provider_call_with_retry(phase="playbook", timeout_seconds=5, request_kwargs={"model": "gpt-5.4",
                                     "input": "x"}, model_label="gpt-5.4")
    with pytest.raises(LLMCallError) as refused:
        engine._provider_call_with_retry(phase="playbook", timeout_seconds=5,
                                         request_kwargs={"model": "gpt-5.4", "input": "x"}, model_label="gpt-5.4")
    assert refused.value.error_class == "transient" and refused.value.reason == "rate_limit"
    assert client.create.call_count == 1  # refused calls never reached the provider
    assert engine.provider_breaker.failures == 3  # every refused attempt counted by the breaker


def test_governed_client_wrapper_limits_each_invoke(monkeypatch):
    from market_agent.ops import budget_ledger

    registry, _clock, _store = registry_with(
        {"gpt-5.6-sol": {"requests_per_minute": 5, "tokens_per_minute": 10_000_000, "max_wait_seconds": 0}})
    monkeypatch.setattr(rate_limit, "_default", registry)

    class Inner:
        calls = 0

        def invoke(self, request):
            Inner.calls += 1
            return SimpleNamespace(usage=None)

    request = SimpleNamespace(model_tier=SimpleNamespace(value="sol"), messages=(("system", "s"), ("user", "u")),
                              output_schema_json="{}", deadline_epoch=time.time() + 30, cost_limit_usd=0.0,
                              output_schema_id="x", trace_id="t", model_id="")
    client = budget_ledger.BudgetedModelClient(Inner())
    client.invoke(request)
    with pytest.raises(rate_limit.RateLimitExceededError):
        client.invoke(request)
    assert Inner.calls == 1


def test_embedding_refusal_is_not_dispatched_and_retryable(monkeypatch):
    from market_agent import workflow_embedding_client as embeddings

    registry, _clock, _store = registry_with(
        {"text-embedding-3-small": {"requests_per_minute": 5, "tokens_per_minute": 10_000_000,
                                    "max_wait_seconds": 0}})
    monkeypatch.setattr(rate_limit, "_default", registry)
    client = embeddings.OpenAIEmbeddingClient(api_key="sk-test")
    dispatched = []

    def dispatch(request, remaining):
        dispatched.append(request)
        return embeddings.EmbeddingResponse(vector=(0.0,) * 8, prompt_tokens=3, total_tokens=3,
                                            model_id=request.model_id, provider_request_id="r",
                                            estimated_cost_usd=float(embeddings.embedding_cost(3)))

    monkeypatch.setattr(client, "_dispatch", dispatch)
    request = embeddings.EmbeddingRequest(text="hello", workflow_id="w", trace_id="t", task_id="k",
                                          deadline_epoch=time.time() + 30, cost_limit_usd=0.01, dimensions=8)
    client._dimensions = 8
    client.invoke(request)
    with pytest.raises(embeddings.EmbeddingRateLimited) as refused:
        client.invoke(request)
    assert isinstance(refused.value, embeddings.EmbeddingNotDispatched) and refused.value.status_code == 429
    assert len(dispatched) == 1


# ----------------------------------------------------------------- exchange


EXCHANGE = {"burst_fraction": 0.2, "exchange": {
    "rest_weight_per_minute": 600, "info_weight_per_minute": 400, "protective_reserve_weight": 50,
    "info_reserve_weight": 80, "order_max_wait_seconds": 0, "info_max_wait_seconds": 0,
    "protective_max_wait_seconds": 0, "info_weight_default": 20, "info_weight_by_type": {"allMids": 2}}}


def exchange_registry():
    clock = VirtualClock()
    registry, _clock, store = registry_with({}, section=EXCHANGE, clock=clock)
    return registry, store


def saturate(registry, lane, weight):
    sent = 0
    with pytest.raises(rate_limit.RateLimitExceededError):
        for _ in range(1000):
            registry.acquire_exchange(lane, weight=weight)
            sent += 1
    return sent


def test_info_polling_cannot_starve_orders_or_exits():
    registry, store = exchange_registry()
    assert saturate(registry, rate_limit.INFO, 20) == 2  # bucket 120: down to the info reserve (80)
    # Orders still have the room between the info and the protective reserve.
    assert saturate(registry, rate_limit.ORDER, 1) == 30
    # Exits, stops and cancels go through regardless, without waiting.
    for _ in range(100):
        assert registry.acquire_exchange(rate_limit.PROTECTIVE, weight=1) == 0.0
    assert "exchange_protective_overdraft" not in registry.stats
    # The protective debt now slows everything else.
    with pytest.raises(rate_limit.RateLimitExceededError):
        registry.acquire_exchange(rate_limit.ORDER, weight=1)
    with pytest.raises(rate_limit.RateLimitExceededError):
        registry.acquire_exchange(rate_limit.INFO, weight=2)


def test_protective_lane_is_never_refused_even_past_its_debt():
    registry, _store = exchange_registry()
    for _ in range(500):
        registry.acquire_exchange(rate_limit.PROTECTIVE, weight=1)
    assert registry.stats["exchange_protective_overdraft"] > 0


def test_info_reads_inside_an_exit_ride_the_protective_lane():
    registry, _store = exchange_registry()
    saturate(registry, rate_limit.INFO, 20)
    with rate_limit.protective_scope():
        assert registry.acquire_exchange(rate_limit.INFO, weight=20) == 0.0

    @rate_limit.protective
    def close_position():
        return registry.acquire_exchange(rate_limit.INFO, weight=20)

    assert close_position() == 0.0
    with pytest.raises(rate_limit.RateLimitExceededError):
        registry.acquire_exchange(rate_limit.INFO, weight=20)


class FakeExchange:
    def __init__(self):
        self.calls = []

    def market_open(self, name, is_buy, sz, px=None, slippage=0.01, cloid=None, builder=None):
        self.calls.append("market_open")
        return {"status": "ok"}

    def order(self, name, is_buy, sz, limit_px, order_type, reduce_only=False, cloid=None, builder=None):
        self.calls.append("order_reduce" if reduce_only else "order")
        return {"status": "ok"}

    def bulk_cancel_by_cloid(self, requests):
        self.calls.append("bulk_cancel_by_cloid")
        return {"status": "ok"}

    def market_close(self, coin, sz=None, px=None, slippage=0.01, cloid=None, builder=None):
        self.calls.append("market_close")
        return {"status": "ok"}


def test_exits_still_go_through_under_order_and_info_load(monkeypatch):
    from market_agent.execution.gateway.exchange_lanes import LaneLimitedExchange, classify_action

    registry, _store = exchange_registry()
    monkeypatch.setattr(rate_limit, "_default", registry)
    exchange = LaneLimitedExchange(FakeExchange())
    stop = threading.Event()
    refused = {"order": 0, "info": 0}

    def hammer(lane, call):
        while not stop.is_set():
            try:
                call()
            except rate_limit.RateLimitExceededError:
                refused[lane] += 1

    threads = [
        threading.Thread(target=hammer, args=("order", lambda: exchange.market_open("BTC", True, 0.1))),
        threading.Thread(target=hammer, args=("info", lambda: registry.acquire_exchange(rate_limit.INFO, weight=20))),
    ]
    for thread in threads:
        thread.start()
    try:
        deadline = time.monotonic() + 5
        while (refused["order"] == 0 or refused["info"] == 0) and time.monotonic() < deadline:
            time.sleep(0.001)
        assert refused["order"] and refused["info"]  # both lanes are saturated
        for _ in range(20):
            assert exchange.order("BTC", False, 0.1, 99.0, {"trigger": {}}, reduce_only=True)["status"] == "ok"
            assert exchange.bulk_cancel_by_cloid([{"coin": "BTC", "cloid": "0x1"}])["status"] == "ok"
            assert exchange.market_close("BTC", 0.1)["status"] == "ok"
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=5)
    assert not any(thread.is_alive() for thread in threads)
    assert classify_action("order", ("BTC", True, 1, 1, {}), {"reduce_only": False})[0] == rate_limit.ORDER
    assert classify_action("bulk_orders", ([{"coin": "BTC", "reduce_only": True}] * 41,), {})[1]["weight"] == 2


def test_executor_wraps_any_exchange_and_mocks_stay_inspectable():
    from market_agent.execution.gateway.exchange_lanes import LaneLimitedExchange
    from market_agent.execution.gateway.orders import HyperliquidExecutor

    executor = HyperliquidExecutor(SimpleNamespace(account_address="0x" + "1" * 40), "BTC")
    assert executor._exchange is None
    double = mock.MagicMock()
    double.cancel.return_value = {"status": "ok"}
    executor._exchange = double
    assert isinstance(executor._exchange, LaneLimitedExchange) and executor._exchange.inner is double
    assert executor._exchange.cancel("BTC", 7) == {"status": "ok"}
    executor._exchange.cancel.assert_called_once_with("BTC", 7)
    executor._exchange.order.return_value = {"status": "err"}
    assert executor._exchange.order("BTC", True, 1, 1, {}) == {"status": "err"}
    for name in ("reduce_position", "close_position", "cancel_reduce_only_tpsl_orders",
                 "place_reduce_only_tpsl_order", "modify_reduce_only_tpsl_orders"):
        assert getattr(HyperliquidExecutor, name).__wrapped__ is not None  # protective scope applied


def test_rest_reader_info_calls_take_the_info_lane(monkeypatch):
    from market_agent.execution.gateway.rest_reader import HyperliquidRestReader

    registry, _store = exchange_registry()
    monkeypatch.setattr(rate_limit, "_default", registry)
    monkeypatch.setenv("HL_ACCOUNT_ADDRESS", "0x" + "2" * 40)
    reader = HyperliquidRestReader()
    response = mock.Mock()
    response.json.return_value = {"ok": True}
    reader.session = mock.Mock()
    reader.session.post.return_value = response
    assert reader.post_info({"type": "metaAndAssetCtxs"}) == {"ok": True}
    assert reader.post_info({"type": "metaAndAssetCtxs"}) == {"ok": True}
    with pytest.raises(rate_limit.RateLimitExceededError):
        reader.post_info({"type": "metaAndAssetCtxs"})
    assert reader.session.post.call_count == 2
    with rate_limit.protective_scope():
        assert reader.post_info({"type": "clearinghouseState"}) == {"ok": True}


# ----------------------------------------------------------------- fan-out


def test_governed_decision_fanout_is_capped_and_drops_are_counted():
    registry, _clock, _store = registry_with({}, section={"fanout": {"governed_decisions": 2,
                                                                      "max_wait_seconds": 0.01}})
    assert registry.enter_fanout("governed_decisions")
    assert registry.enter_fanout("governed_decisions")
    assert not registry.enter_fanout("governed_decisions")
    registry.leave_fanout("governed_decisions")
    assert registry.enter_fanout("governed_decisions")
    assert registry.stats["fanout_governed_decisions_dropped"] == 1
    snapshot = registry.snapshot()["gates"]["fanout:governed_decisions"]
    assert snapshot["peak"] == 2 and snapshot["dropped"] == 1


def test_shadow_bridge_drops_a_governed_job_when_the_fanout_is_full(monkeypatch, tmp_path):
    from market_agent.convergence import bridge as bridge_module
    from market_agent.convergence.config import ShadowSettings
    from market_agent.convergence.request_builder import LiveContext

    runs = []
    monkeypatch.setattr(bridge_module.rate_limit, "enter_fanout", lambda name: False)
    settings = ShadowSettings(queue_size=4, run_timeout_seconds=5.0, daily_budget_usd=10.0, max_runs_per_hour=100,
                              runner_failure_threshold=3, runner_cooldown_seconds=60.0,
                              store_path=str(tmp_path / "shadow.sqlite3"))
    shadow = bridge_module.ShadowBridge(lambda request: runs.append(request), settings=settings,
                                        journal=SimpleNamespace(append=lambda *a, **k: None))
    context = LiveContext(trace_id="trace-1", reason="active_periodic_refresh", symbol="BTC",
                          trigger_event={"source": "x", "item_id": "1"}, recent_events=[],
                          trade_symbol_context={"execution_symbol": "BTC", "current_price": 100.0},
                          legacy_playbook=None, captured_at=time.time())
    shadow.process(context)
    assert runs == [] and shadow.stats["fanout_dropped"] == 1
