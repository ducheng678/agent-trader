from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest

from market_agent.execution.risk_guard import HaltSwitch
from market_agent.ops import status_server, trader_metrics, watcher_metrics
from market_agent.ops.metrics import MetricsRegistry


def _get(url: str) -> tuple[int, str, str]:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status, response.headers.get("Content-Type", ""), response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.headers.get("Content-Type", ""), error.read().decode("utf-8")


@pytest.fixture
def trader_server(tmp_path, monkeypatch):
    monkeypatch.setenv("TRADING_HALT_PATH", str(tmp_path / "halt.json"))
    registry = MetricsRegistry()
    trader_metrics.use_registry(registry)
    status_server.reset_heartbeats()
    server = trader_metrics.start_trader_status_server(port=0)
    assert server is not None
    yield server, tmp_path / "halt.json"
    server.stop()
    trader_metrics.use_registry(MetricsRegistry())
    status_server.reset_heartbeats()


def test_server_binds_loopback(trader_server):
    server, _ = trader_server
    assert server.host == "127.0.0.1"
    assert server.port > 0


def test_healthz_reports_tick_age_and_halt(trader_server):
    server, halt_path = trader_server
    trader_metrics.record_loop_tick()
    status, content_type, body = _get(server.url + "/healthz")
    assert status == 200 and content_type.startswith("application/json")
    document = json.loads(body)
    assert document["ok"] is True
    assert document["service"] == "trader"
    assert document["halted"] is False
    assert 0 <= document["last_loop_tick_age_seconds"] < 5

    HaltSwitch(halt_path).halt("drill", actor="test")
    document = json.loads(_get(server.url + "/healthz")[2])
    assert document["ok"] is True  # halted is a state, not a failure
    assert document["halted"] is True
    assert document["halt"]["reason"] == "drill"
    metrics_text = _get(server.url + "/metrics")[2]
    assert "trader_halt_state 1" in metrics_text


def test_healthz_is_503_when_loop_is_stale(trader_server, monkeypatch):
    server, _ = trader_server
    monkeypatch.setenv("TRADER_MAX_LOOP_TICK_AGE_SECONDS", "0.05")
    trader_metrics.record_loop_tick()
    time.sleep(0.12)
    status, _, body = _get(server.url + "/healthz")
    assert status == 503
    document = json.loads(body)
    assert document["ok"] is False and "old" in document["reason"]


def test_metrics_endpoint_serves_exposition(trader_server):
    server, _ = trader_server
    trader_metrics.record_order("entry", "accepted")
    status, content_type, body = _get(server.url + "/metrics")
    assert status == 200
    assert content_type.startswith("text/plain") and "version=0.0.4" in content_type
    assert "# TYPE trader_orders_total counter" in body
    assert 'trader_orders_total{kind="entry",outcome="accepted"} 1' in body
    assert "# TYPE process_start_time_seconds gauge" in body


def test_unknown_path_is_404(trader_server):
    server, _ = trader_server
    assert _get(server.url + "/")[0] == 404


def test_resolve_port_from_env():
    assert status_server.resolve_port("trader", {}) == 9310
    assert status_server.resolve_port("watcher", {}) == 9311
    assert status_server.resolve_port("trader", {"TRADER_STATUS_PORT": "9400"}) == 9400
    assert status_server.resolve_port("watcher", {"WATCHER_STATUS_PORT": "off"}) is None
    with pytest.raises(ValueError):
        status_server.resolve_port("trader", {"TRADER_STATUS_PORT": "70000"})


def test_start_returns_none_when_disabled_or_port_taken():
    assert status_server.start_status_server("trader", env={"TRADER_STATUS_PORT": "off"}) is None
    first = status_server.start_status_server("trader", port=0, registry=MetricsRegistry())
    try:
        assert status_server.start_status_server("trader", port=first.port, registry=MetricsRegistry()) is None
    finally:
        first.stop()


def test_build_health_before_first_tick_uses_startup_grace():
    status_server.reset_heartbeats()
    document = status_server.build_health("watcher", halt_reader=lambda: {"halted": False}, max_tick_age_seconds=1e9)
    assert document["ok"] is True and document["reason"] == "starting"
    assert document["last_loop_tick_age_seconds"] is None


def test_build_health_reports_halt_reader_failure_as_halted():
    def broken():
        raise OSError("disk")

    document = status_server.build_health("trader", halt_reader=broken, max_tick_age_seconds=1e9)
    assert document["halted"] is True


def test_watcher_poll_cycle_records_metrics(tmp_path, monkeypatch):
    from watchers.common import Event, JsonlWriter, StateStore
    from watchers.free_sources import process_poll_cycle

    registry = MetricsRegistry()
    watcher_metrics.use_registry(registry)
    monkeypatch.setenv("WATCH_POLL_TIMEOUT_SECONDS", "0.05")

    class Ok:
        source_name = "ok_source"
        interval_seconds = 999
        last_poll_at = 0.0

        def should_poll(self, ts):
            return ts - self.last_poll_at >= self.interval_seconds

        def poll(self, state):
            self.last_poll_at = time.time()
            return [Event(source=self.source_name, item_id="1", title="t", url="u")]

    class Broken(Ok):
        source_name = "broken_source"

        def poll(self, state):
            self.last_poll_at = time.time()
            raise RuntimeError("boom")

    class Slow(Ok):
        source_name = "slow_source"

        def poll(self, state):
            time.sleep(0.2)
            return []

    state = StateStore(tmp_path / "state.json")
    writer = JsonlWriter(tmp_path / "events.jsonl")
    watchers = [Ok(), Broken(), Slow()]
    inflight: dict = {}
    try:
        with ThreadPoolExecutor(max_workers=3) as executor:
            process_poll_cycle(watchers, state, writer, executor, inflight)
            time.sleep(0.1)
            process_poll_cycle(watchers, state, writer, executor, inflight)
            time.sleep(0.2)
            process_poll_cycle(watchers, state, writer, executor, inflight)
        text = registry.render()
    finally:
        watcher_metrics.use_registry(MetricsRegistry())
    assert 'watcher_last_success_timestamp_seconds{source="ok_source"}' in text
    assert 'watcher_events_emitted_total{source="ok_source"} 1' in text
    assert 'watcher_poll_failures_total{source="broken_source",reason="error"} 1' in text
    assert 'watcher_poll_failures_total{source="slow_source",reason="timeout"} 1' in text
    assert 'watcher_poll_timeouts_total{source="slow_source"} 1' in text
    assert 'watcher_last_success_timestamp_seconds{source="slow_source"}' not in text
    assert "watcher_loop_cycles_total 3" in text
    assert status_server.heartbeat_age(watcher_metrics.LOOP_NAME) is not None


def test_announce_event_json_mode_carries_trace_id(capsys, monkeypatch):
    from market_agent.ops import structured_logging
    from watchers.common import Event
    from watchers.free_sources import announce_event

    monkeypatch.setenv("LOG_FORMAT", "json")
    event = Event(source="fed", item_id="abc", title="Rate decision", url="https://x")
    announce_event(event)
    payload = json.loads(capsys.readouterr().out.strip())
    assert payload["event"] == "watcher_event_emitted"
    assert payload["trace_id"] == structured_logging.event_trace_id({"source": "fed", "item_id": "abc"})
    assert payload["fields"]["item_id"] == "abc"
