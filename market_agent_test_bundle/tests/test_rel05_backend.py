"""REL-05: backend fixes.

Liveness survives a trace-store outage; handler timeouts; bounded Redis
streams and a dead-letter stream; drain on shutdown; shared breaker state.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient

from market_agent.backend.api import create_app, readiness_status
from market_agent.backend.cache import TTLCache
from market_agent.backend.container import BackendContainer
from market_agent.backend.database import JobRepository
from market_agent.backend.errors import ConfigurationError, DependencyUnavailableError, TaskQueueFullError
from market_agent.backend.message_bus import InMemoryMessageBus, MessageEnvelope
from market_agent.backend.observability import MetricsRegistry
from market_agent.backend.redis_adapters import RedisMessageBusAdapter, RedisStreamMessageBus
from market_agent.backend.settings import BackendSettings, parse_route_timeouts
from market_agent.backend.task_queue import BackgroundTaskQueue
from market_agent.backend.trace_buffer import TraceWriteBuffer
from market_agent.workflow_circuit_breaker import (
    CircuitBreaker,
    InProcessBreakerStore,
    RedisBreakerStore,
    default_store,
    install_default_store,
)

ROOT = Path(__file__).resolve().parents[2]
TOKEN = {"Authorization": "Bearer test-token"}


def eventually(predicate, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


class DownTraceStore:
    """A trace store that is unreachable: every write and query fails."""

    def __init__(self) -> None:
        self.writes = 0

    def record(self, event) -> None:
        self.writes += 1
        raise ConnectionError("trace store is down")

    def query(self, *args, **kwargs):
        raise ConnectionError("trace store is down")


def _settings(tmp_path: Path, **overrides) -> BackendSettings:
    values = dict(database_path=tmp_path / "jobs.sqlite3", environment="test", api_token="test-token",
                  task_workers=1)
    values.update(overrides)
    return BackendSettings(**values)


# --------------------------------------------------------------------------- trace store off the request path


def test_trace_store_down_keeps_liveness_and_routes_and_counts_drops(tmp_path):
    container = BackendContainer.create(_settings(tmp_path))
    assert container.observability.write_buffer is not None  # the shared SQLite store is buffered
    down = DownTraceStore()
    container.observability.sink = down
    container.task_queue.register("echo", lambda payload: {"echo": payload["value"]})
    client = TestClient(create_app(container))
    try:
        for path in ("/health/live", "/healthz"):
            response = client.get(path)
            assert response.status_code == 200, path
            assert response.json()["status"] == "ok"
        accepted = client.post("/v1/tasks/echo", json={"payload": {"value": "hi"}}, headers=TOKEN)
        assert accepted.status_code == 202
        job_id = accepted.json()["job_id"]
        eventually(lambda: client.get(f"/v1/tasks/{job_id}", headers=TOKEN).json()["status"] == "succeeded")
        assert container.observability.write_buffer.flush(2.0)
        stats = container.observability.buffer_stats()
        assert down.writes > 0 and stats.dropped_write_failed >= down.writes and stats.degraded()
        assert stats.written == 0
        ready = client.get("/health/ready")
        assert ready.status_code == 200
        assert ready.json()["status"] == "degraded"
        assert ready.json()["components"]["trace_store"] == "degraded"
        metrics = client.get("/metrics", headers=TOKEN).text
        assert 'market_agent_trace_events_dropped_total{reason="write_failed"}' in metrics
        assert "market_agent_trace_store_degraded 1.0" in metrics
        # Only the trace query itself depends on the store.
        assert client.get("/v1/traces/" + "7" * 32, headers=TOKEN).status_code == 503
    finally:
        container.shutdown()


def test_synchronous_observability_failure_never_returns_503(tmp_path):
    container = BackendContainer.create(_settings(tmp_path))

    def broken(*args, **kwargs):
        raise RuntimeError("observability exploded")

    container.observability.started = broken
    container.observability.completed = broken
    client = TestClient(create_app(container))
    try:
        response = client.get("/health/live")
        assert response.status_code == 200
        assert response.headers["X-Observability-Degraded"] == "1"
        assert client.get("/v1/tasks/missing", headers=TOKEN).status_code == 404
    finally:
        container.shutdown()


def test_trace_buffer_is_bounded_and_counts_full_drops():
    gate = threading.Event()
    written = []

    def slow(event):
        gate.wait(2)
        written.append(event)

    buffer = TraceWriteBuffer(slow, capacity=2)
    results = [buffer.submit(index) for index in range(6)]
    assert results.count(False) >= 3  # one may be in flight, two queued, the rest dropped
    assert buffer.stats().dropped_buffer_full == results.count(False)
    gate.set()
    assert buffer.flush(2.0)
    assert buffer.stats().written == len(written) == results.count(True)
    assert not buffer.stats().degraded()


def test_trace_query_reads_this_process_writes():
    from market_agent.backend.trace_observability import BackendObservability, BoundedTraceSink
    from market_agent.workflow_tracing import TraceContext

    observability = BackendObservability.create()
    observability.sink = BoundedTraceSink()
    observability.enable_write_buffer(capacity=64)
    trace = TraceContext(trace_id="9" * 32, span_id="8" * 16)
    observability.record_component(trace, event="request_started", status="started", component="ingress")
    assert [item.event.event for item in observability.query(trace.trace_id).items] == ["request_started"]


def test_readiness_degraded_only_for_diagnostic_components():
    assert readiness_status({"database": "ok", "trace_store": "degraded"}) == ("degraded", 200)
    assert readiness_status({"database": "ok", "shared_trace_state": "degraded"}) == ("degraded", 200)
    assert readiness_status({"database": "degraded"}) == ("degraded", 503)
    assert readiness_status({"database": "ok", "lifecycle": "draining"}) == ("degraded", 503)
    assert readiness_status({"database": "ok"}) == ("ok", 200)


def test_production_trace_store_outage_is_degraded_not_failed():
    from types import SimpleNamespace

    from market_agent.backend.shared_trace_store import PostgresSharedTraceSink

    container = object.__new__(BackendContainer)
    store = object.__new__(PostgresSharedTraceSink)
    store.healthcheck = lambda: False
    container.trace_store = store
    container.observability = SimpleNamespace(sink=store)
    assert container._probe_shared_trace() == "failed"  # the probe itself is unchanged
    assert container._shared_trace_wired()  # wired: readiness downgrades it to degraded


# --------------------------------------------------------------------------- handler timeouts


def test_route_timeout_parsing():
    entries = parse_route_timeouts("POST /v1/workflows=15; /v1/traces/*=5,GET /slow=0.5")
    assert [(e.method, e.pattern, e.seconds) for e in entries] == [
        ("POST", "/v1/workflows", 15.0), (None, "/v1/traces/*", 5.0), ("GET", "/slow", 0.5)]
    for bad in ("/x", "x=1", "/x=abc", "/x=0", "A B /x=1"):
        with pytest.raises(ConfigurationError):
            parse_route_timeouts(bad)
    with pytest.raises(ConfigurationError):
        _settings(Path("/tmp"), api_timeout_seconds=0.0).validate()


def test_handler_timeout_returns_504_and_cancels(tmp_path):
    container = BackendContainer.create(_settings(
        tmp_path, api_route_timeouts="GET /slow-*=0.2", api_timeout_seconds=30.0))
    app = create_app(container)
    cancelled = threading.Event()
    sync_done = threading.Event()

    @app.get("/slow-async")
    async def slow_async():
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return {"late": True}

    @app.get("/slow-sync")
    def slow_sync():
        time.sleep(0.6)
        sync_done.set()
        return {"late": True}

    @app.get("/fast-ok")
    def fast_ok():
        return {"ok": True}

    client = TestClient(app)
    try:
        started = time.monotonic()
        response = client.get("/slow-async")
        assert response.status_code == 504
        assert response.json()["error"] == "handler_timeout"
        assert response.headers.get("X-Request-ID")
        assert time.monotonic() - started < 2.0
        eventually(cancelled.is_set)
        started = time.monotonic()
        assert client.get("/slow-sync").status_code == 504
        assert time.monotonic() - started < 0.55  # answered at the deadline, not when the thread ended
        eventually(sync_done.is_set)
        assert client.get("/fast-ok").status_code == 200
        assert client.get("/health/live").status_code == 200
        text = container.metrics.render_prometheus()
        assert "market_agent_http_request_timeouts_total" in text
    finally:
        container.shutdown()


# --------------------------------------------------------------------------- bounded streams and dead letters


class BoundedStreamClient:
    def __init__(self) -> None:
        self.calls: list[tuple[str, int | None, bool]] = []
        self.lengths: dict[str, int] = {}

    def xadd(self, name, fields, id="*", maxlen=None, approximate=True):
        self.calls.append((name, maxlen, approximate))
        self.lengths[name] = self.lengths.get(name, 0) + 1
        return b"1-0"

    def xlen(self, name):
        return self.lengths.get(name, 0)


class TrimOnlyClient:
    def __init__(self) -> None:
        self.trims: list[tuple[str, int]] = []

    def xadd(self, name, fields, id="*"):
        return "1-0"

    def xtrim(self, name, maxlen=None, approximate=True):
        self.trims.append((name, maxlen))


def _envelope(topic: str = "task.dispatch") -> MessageEnvelope:
    return MessageEnvelope(topic=topic, payload={"trace_id": "1" * 32}, request_id="1" * 32)


def test_every_stream_write_is_bounded():
    client = BoundedStreamClient()
    bus = RedisStreamMessageBus(client, tenant_id="t", stream_maxlen=500, dead_letter_maxlen=200)
    bus.publish(_envelope("audit.event"))
    from market_agent.backend.redis_adapters import StreamDelivery

    client.xack = lambda *args: None
    bus.dead_letter(StreamDelivery(stream=bus._stream("task.dispatch"), message_id="1-0", envelope=_envelope()),
                    group="g", reason="boom")
    assert client.calls[0][1:] == (500, True)
    assert client.calls[1][0].endswith(":dead") and client.calls[1][1:] == (200, True)
    assert bus.stream_length("task.dispatch", dead_letter=True) == 1

    trim = TrimOnlyClient()
    RedisStreamMessageBus(trim, tenant_id="t", stream_maxlen=300).publish(_envelope())
    assert trim.trims and trim.trims[0][1] == 300
    with pytest.raises(ValueError):
        RedisStreamMessageBus(trim, tenant_id="t", stream_maxlen=0)


class PoisonStreamClient:
    """One pending entry that is redelivered until acknowledged."""

    def __init__(self) -> None:
        self.fields = None
        self.delivered = False
        self.acks: list[str] = []
        self.dead: list[dict] = []

    def xgroup_create(self, *args, **kwargs):
        return None

    def xadd(self, stream, fields, id="*", maxlen=None, approximate=True):
        if stream.endswith(":dead"):
            self.dead.append(fields)
        else:
            self.fields = fields
        return "1-0"

    def xreadgroup(self, group, consumer, streams, **kwargs):
        if self.delivered or self.fields is None:
            time.sleep(0.005)
            return []
        self.delivered = True
        return [(next(iter(streams)), [("1-0", self.fields)])]

    def xautoclaim(self, stream, *args, **kwargs):
        if self.delivered and not self.acks:
            return ("0-0", [("1-0", self.fields)])
        return ("0-0", [])

    def xack(self, stream, group, identifier):
        self.acks.append(identifier)

    def xlen(self, name):
        return len(self.dead) if name.endswith(":dead") else 1


def test_message_failing_n_times_moves_to_dead_letter_and_is_counted():
    client = PoisonStreamClient()
    bus = RedisStreamMessageBus(client, tenant_id="t")
    bus.publish(_envelope())
    adapter = RedisMessageBusAdapter(bus, max_delivery_attempts=3)
    adapter._RETRY_BASE_SECONDS = 0.02
    attempts = []

    def handler(message):
        attempts.append(message)
        raise DependencyUnavailableError("still down")

    adapter.subscribe("task.dispatch", handler)
    try:
        eventually(lambda: len(client.dead) == 1)
        assert len(attempts) == 3 and client.acks == ["1-0"]
        assert adapter.dead_letter_counts() == {("task.dispatch", "max_delivery_attempts"): 1}
        assert adapter.dead_letter_depths() == {"task.dispatch": 1}
    finally:
        adapter.close()


def test_backpressure_is_not_counted_as_a_delivery_failure():
    client = PoisonStreamClient()
    bus = RedisStreamMessageBus(client, tenant_id="t")
    bus.publish(_envelope())
    adapter = RedisMessageBusAdapter(bus, max_delivery_attempts=1)
    adapter._RETRY_BASE_SECONDS = 0.02
    attempts = []

    def handler(message):
        attempts.append(message)
        if len(attempts) < 3:
            raise TaskQueueFullError("busy")

    adapter.subscribe("task.dispatch", handler)
    try:
        eventually(lambda: client.acks == ["1-0"])
        assert client.dead == [] and len(attempts) == 3
    finally:
        adapter.close()


def test_container_exports_dead_letter_metrics(tmp_path):
    container = BackendContainer.create(_settings(tmp_path))
    try:
        class FakeBus:
            def dead_letter_counts(self):
                return {("task.dispatch", "max_delivery_attempts"): 2}

            def dead_letter_depths(self):
                return {"task.dispatch": 2}

        container.message_bus = FakeBus()
        container.refresh_runtime_metrics()
        container.refresh_runtime_metrics()  # absolute counts are not double counted
        text = container.metrics.render_prometheus()
        assert 'market_agent_dead_letter_messages_total{reason="max_delivery_attempts",topic="task.dispatch"} 2.0' in text
        assert 'market_agent_dead_letter_stream_length{topic="task.dispatch"} 2.0' in text
    finally:
        container.message_bus = InMemoryMessageBus()
        container.shutdown()


# --------------------------------------------------------------------------- drain on shutdown


def _queue(tmp_path: Path, workers: int = 1) -> tuple[BackgroundTaskQueue, JobRepository]:
    repository = JobRepository(tmp_path / "queue.sqlite3")
    queue = BackgroundTaskQueue(repository=repository, cache=TTLCache(16, 60.0), message_bus=InMemoryMessageBus(),
                                metrics=MetricsRegistry(), max_workers=workers, queue_capacity=4,
                                default_max_attempts=2, retry_delay_seconds=0.0)
    return queue, repository


def test_drain_finishes_running_tasks_within_the_deadline(tmp_path):
    queue, repository = _queue(tmp_path)
    queue.register("quick", lambda payload: time.sleep(0.1) or {"ok": True})
    job = queue.submit("quick", {"n": 1}).job
    eventually(lambda: queue.inflight_count() == 1 or repository.get_job(job.job_id).status == "succeeded")
    report = queue.drain(2.0)
    assert report.within_deadline and report.abandoned == 0 and report.requeued == 0
    assert repository.get_job(job.job_id).status == "succeeded"
    with pytest.raises(DependencyUnavailableError):
        queue.submit("quick", {"n": 2})
    queue.shutdown(wait=True)


def test_drain_requeues_waiting_tasks_and_fences_stragglers(tmp_path):
    queue, repository = _queue(tmp_path, workers=1)
    release = threading.Event()
    started = threading.Event()

    def blocking(payload):
        started.set()
        release.wait(5)
        return {"done": payload["n"]}

    queue.register("block", blocking)
    running = queue.submit("block", {"n": 1}).job
    assert started.wait(2)
    waiting = queue.submit("block", {"n": 2}).job  # queued behind the single worker
    began = time.monotonic()
    report = queue.drain(0.3)
    assert time.monotonic() - began < 2.0
    assert report.requeued == 1 and report.abandoned == 1 and not report.within_deadline
    requeued = repository.get_job(waiting.job_id)
    assert requeued.status == "accepted" and requeued.execution_token is None  # any worker can take it now
    assert waiting.job_id in {job.job_id for job in repository.list_recoverable_jobs("block")}
    release.set()
    queue.shutdown(wait=True)
    # The straggler was fenced: it could not commit a result after the deadline.
    assert repository.get_job(running.job_id).status != "succeeded"


def test_container_drain_marks_readiness_draining(tmp_path):
    container = BackendContainer.create(_settings(tmp_path))
    client = TestClient(create_app(container))
    try:
        assert client.get("/health/ready").status_code == 200
        report = container.drain(1.0)
        assert report.within_deadline
        ready = client.get("/health/ready")
        assert ready.status_code == 503 and ready.json()["components"]["lifecycle"] == "draining"
        assert client.get("/health/live").status_code == 200
    finally:
        container.shutdown()


# --------------------------------------------------------------------------- shared breaker state


class WatchError(Exception):
    pass


class FakeRedis:
    """Enough of redis-py for WATCH/MULTI transactions on string keys."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}
        self.versions: dict[str, int] = {}
        self.lock = threading.Lock()
        self.down = False

    def get(self, key):
        if self.down:
            raise ConnectionError("redis down")
        return self.data.get(key)

    def pipeline(self):
        if self.down:
            raise ConnectionError("redis down")
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, redis: FakeRedis) -> None:
        self.redis = redis
        self.watched: dict[str, int] = {}
        self.queued: list[tuple[str, str]] = []

    def watch(self, *keys):
        for key in keys:
            self.watched[key] = self.redis.versions.get(key, 0)

    def get(self, key):
        return self.redis.get(key)

    def multi(self):
        pass

    def set(self, key, value, ex=None):
        assert ex and ex > 0
        self.queued.append((key, value))

    def execute(self):
        with self.redis.lock:
            for key, version in self.watched.items():
                if self.redis.versions.get(key, 0) != version:
                    raise WatchError("watched key changed")
            for key, value in self.queued:
                self.redis.data[key] = value
                self.redis.versions[key] = self.redis.versions.get(key, 0) + 1

    def reset(self):
        self.watched.clear()
        self.queued.clear()


def test_breaker_state_is_shared_between_workers():
    redis = FakeRedis()
    first = CircuitBreaker(failure_threshold=2, cooldown=10.0, store=RedisBreakerStore(redis, prefix="t:breaker"))
    second = CircuitBreaker(failure_threshold=2, cooldown=10.0, store=RedisBreakerStore(redis, prefix="t:breaker"))
    first.record("sol", "decide", False, 0.0)
    second.record("sol", "decide", False, 1.0)  # the second failure, seen by another worker
    assert first.acquire("sol", "decide", 2.0).kind == "reject"
    assert second.acquire("sol", "decide", 2.0).kind == "reject"
    # Exactly one probe across the fleet after the cooldown.
    assert first.acquire("sol", "decide", 12.0).kind == "probe"
    assert second.acquire("sol", "decide", 12.0).kind == "reject"
    second.record("sol", "decide", True, 13.0)
    assert first.acquire("sol", "decide", 13.0).kind == "allow"
    assert second.statuses() == {("sol", "decide"): "closed"}


def test_shared_breaker_transitions_are_atomic_under_contention():
    redis = FakeRedis()
    breakers = [CircuitBreaker(failure_threshold=10_000, cooldown=0.0, store=RedisBreakerStore(redis, prefix="p"))
                for _ in range(4)]
    barrier = threading.Barrier(4)

    def hammer(breaker):
        barrier.wait()
        for _ in range(50):
            breaker.record("terra", "technical", False, 0.0)

    threads = [threading.Thread(target=hammer, args=(breaker,)) for breaker in breakers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert breakers[0]._states[("terra", "technical")].failures == 200


def test_shared_breaker_falls_back_to_process_state_when_redis_is_down():
    redis = FakeRedis()
    store = RedisBreakerStore(redis, prefix="p")
    breaker = CircuitBreaker(failure_threshold=1, cooldown=10.0, store=store)
    redis.down = True
    breaker.record("luna", "extract", False, 0.0)
    assert breaker.acquire("luna", "extract", 1.0).kind == "reject"  # still a working breaker
    assert store.degraded and store.fallback_operations == 2
    redis.down = False
    store._retry_at = 0.0  # skip the 5 s pause before Redis is tried again
    breaker.record("luna", "extract", True, 2.0)
    assert not store.degraded


def test_default_store_can_be_installed_and_restored():
    redis = FakeRedis()
    previous = install_default_store(lambda: RedisBreakerStore(redis, prefix="d"))
    try:
        assert isinstance(CircuitBreaker().store, RedisBreakerStore)
    finally:
        install_default_store(previous)
    assert isinstance(default_store(), InProcessBreakerStore)
    assert isinstance(CircuitBreaker().store, InProcessBreakerStore)


def test_container_installs_shared_breaker_state_and_restores_on_shutdown(tmp_path):
    container = BackendContainer.create(_settings(tmp_path))
    redis = FakeRedis()
    container.install_shared_breaker_state(redis)
    try:
        breaker = CircuitBreaker(failure_threshold=1, cooldown=10.0)
        assert isinstance(breaker.store, RedisBreakerStore)
        breaker.record("sol", "decide", False, 0.0)
        assert any(key.startswith("market-agent:default:breaker:") for key in redis.data)
        container.refresh_runtime_metrics()
        assert "market_agent_shared_breaker_degraded 0.0" in container.metrics.render_prometheus()
    finally:
        container.shutdown()
    assert isinstance(CircuitBreaker().store, InProcessBreakerStore)


# --------------------------------------------------------------------------- alert rules


def test_backend_alert_rules_reference_exported_metrics_and_runbooks():
    rules = yaml.safe_load((ROOT / "ops/alerts/backend.rules.yml").read_text(encoding="utf-8"))
    tests = yaml.safe_load((ROOT / "ops/alerts/backend.rules.test.yml").read_text(encoding="utf-8"))
    assert tests["rule_files"] == ["backend.rules.yml"]
    code = "".join((ROOT / "market_agent/backend" / name).read_text(encoding="utf-8")
                   for name in ("container.py", "api.py", "config_version.py"))
    alerts = [rule for group in rules["groups"] for rule in group["rules"]]
    tested = {case["alertname"] for test in tests["tests"] for case in test["alert_rule_test"]}
    assert {rule["alert"] for rule in alerts} == tested
    for rule in alerts:
        assert rule["labels"]["severity"] in {"warning", "critical"}
        assert (ROOT / rule["annotations"]["runbook_url"]).is_file(), rule["alert"]
        metric = next(token for token in rule["expr"].replace("(", " ").replace(")", " ").split()
                      if token.startswith("market_agent_"))
        assert metric.split("{")[0].split("[")[0] in code, metric
