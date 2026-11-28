from __future__ import annotations

import re
import threading

import pytest

from market_agent.backend.observability import MetricsRegistry as BackendRegistry
from market_agent.ops import trader_metrics, watcher_metrics
from market_agent.ops.metrics import MetricsRegistry, format_value

_SAMPLE_RE = re.compile(
    r'^[a-zA-Z_:][a-zA-Z0-9_:]*(\{([a-zA-Z_][a-zA-Z0-9_]*="([^"\\]|\\.)*",?)*\})? '
    r"(NaN|[+-]Inf|-?[0-9.]+(e[+-]?[0-9]+)?)$"
)


def assert_valid_exposition(text: str) -> dict[str, str]:
    """Minimal 0.0.4 checker: every sample is preceded by HELP and TYPE for its family."""
    assert text.endswith("\n")
    types: dict[str, str] = {}
    current = None
    for line in text.rstrip("\n").split("\n"):
        if line.startswith("# HELP "):
            current = line.split(" ")[2]
            continue
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split(" ")
            assert name == current, f"TYPE without HELP for {name}"
            assert name not in types, f"duplicate TYPE for {name}"
            assert kind in {"counter", "gauge", "histogram", "summary", "untyped"}
            types[name] = kind
            continue
        assert _SAMPLE_RE.match(line), line
        sample_name = re.split(r"[{ ]", line, maxsplit=1)[0]
        family = current
        assert family is not None
        if types[family] == "histogram":
            assert sample_name in {f"{family}_bucket", f"{family}_sum", f"{family}_count"}
        else:
            assert sample_name == family
    return types


def _samples(text: str, prefix: str) -> list[str]:
    return [line for line in text.splitlines() if line.startswith(prefix)]


def test_counter_gauge_histogram_exposition():
    registry = MetricsRegistry()
    orders = registry.counter("orders_total", "Orders sent", ("kind",))
    orders.inc(labels={"kind": "entry"})
    orders.inc(2, labels={"kind": "entry"})
    registry.gauge("halt_state", "Halt").set(1)
    latency = registry.histogram("ack_seconds", "Ack latency", ("kind",), buckets=(0.1, 1.0, 5.0))
    for value in (0.05, 0.5, 0.5, 7.0):
        latency.observe(value, {"kind": "entry"})
    text = registry.render()
    types = assert_valid_exposition(text)
    assert types == {"ack_seconds": "histogram", "halt_state": "gauge", "orders_total": "counter"}
    assert 'orders_total{kind="entry"} 3' in text
    assert "halt_state 1" in text
    assert _samples(text, "ack_seconds_bucket") == [
        'ack_seconds_bucket{kind="entry",le="0.1"} 1',
        'ack_seconds_bucket{kind="entry",le="1"} 3',
        'ack_seconds_bucket{kind="entry",le="5"} 3',
        'ack_seconds_bucket{kind="entry",le="+Inf"} 4',
    ]
    assert 'ack_seconds_sum{kind="entry"} 8.05' in text
    assert 'ack_seconds_count{kind="entry"} 4' in text


def test_unlabelled_metrics_export_zero_before_use():
    registry = MetricsRegistry()
    registry.counter("ticks_total", "Ticks")
    registry.histogram("lag_seconds", "Lag", buckets=(1.0,))
    text = registry.render()
    assert "ticks_total 0" in text
    assert 'lag_seconds_bucket{le="+Inf"} 0' in text
    assert_valid_exposition(text)


def test_label_values_are_escaped():
    registry = MetricsRegistry()
    registry.counter("errors_total", "Errors", ("detail",)).inc(labels={"detail": 'a"b\\c\nd'})
    text = registry.render()
    assert 'errors_total{detail="a\\"b\\\\c\\nd"} 1' in text
    assert_valid_exposition(text)


def test_registry_validation():
    registry = MetricsRegistry()
    counter = registry.counter("x_total", "x", ("a",))
    assert registry.counter("x_total", "x", ("a",)) is counter
    with pytest.raises(ValueError):
        registry.gauge("x_total", "x", ("a",))
    with pytest.raises(ValueError):
        counter.inc(labels={"b": "1"})
    with pytest.raises(ValueError):
        counter.inc(-1, labels={"a": "1"})
    with pytest.raises(ValueError):
        registry.counter("bad-name", "x")
    with pytest.raises(ValueError):
        registry.histogram("h", "h", ("le",))


def test_series_limit_drops_and_reports():
    registry = MetricsRegistry(max_series=2)
    counter = registry.counter("calls_total", "Calls", ("id",))
    for index in range(5):
        counter.inc(labels={"id": str(index)})
    text = registry.render()
    assert len(_samples(text, "calls_total{")) == 2
    assert 'metrics_series_dropped_total{metric="calls_total"} 3' in text
    assert_valid_exposition(text)


def test_counter_is_thread_safe():
    registry = MetricsRegistry()
    counter = registry.counter("hits_total", "Hits")

    def work():
        for _ in range(2000):
            counter.inc()

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert counter.value() == 16000


def test_format_value():
    assert format_value(3.0) == "3"
    assert format_value(0.25) == "0.25"
    assert format_value(float("inf")) == "+Inf"
    assert format_value(float("nan")) == "NaN"


def test_trader_hooks_use_blueprint_names():
    registry = MetricsRegistry()
    trader_metrics.use_registry(registry)
    try:
        trader_metrics.record_loop_tick()
        trader_metrics.record_event_lag(3.2)
        trader_metrics.record_event_received({"event_timestamp": "2020-01-01T00:00:00Z"})
        trader_metrics.record_decision("success", 4.0)
        trader_metrics.record_order("entry", "accepted", ack_latency_seconds=0.2)
        trader_metrics.record_risk_rejection("max_leverage")
        trader_metrics.set_position("BTC", -1500.0, unprotected_seconds=3)
        trader_metrics.record_position_mismatch("BTC")
        trader_metrics.set_daily_loss_ratio(0.012)
        trader_metrics.set_halt_state(True)
        trader_metrics.record_llm_call("gpt-x", "success", 0.02, agent="decision", duration_seconds=1.5)
        trader_metrics.record_llm_call("gpt-y", "error", fallback_reason="timeout")
        trader_metrics.record_security_verdict("ingest", "block")
        trader_metrics.set_dead_letter_depth(2)
        trader_metrics.record_error("loop")
        text = registry.render()
    finally:
        trader_metrics.use_registry(MetricsRegistry())
    types = assert_valid_exposition(text)
    for name in (
        "trader_event_lag_seconds",
        "trader_decision_latency_seconds",
        "trader_orders_total",
        "trader_order_ack_latency_seconds",
        "trader_position_notional_usd",
        "trader_unprotected_position_seconds",
        "trader_daily_loss_ratio",
        "trader_halt_state",
        "risk_rejections_total",
        "security_verdicts_total",
        "llm_calls_total",
        "llm_fallback_total",
        "llm_cost_usd_total",
    ):
        assert name in types, name
    assert 'trader_orders_total{kind="entry",outcome="accepted"} 1' in text
    assert 'risk_rejections_total{code="max_leverage"} 1' in text
    assert 'trader_position_notional_usd{symbol="BTC"} 1500' in text
    assert "trader_halt_state 1" in text
    assert 'llm_cost_usd_total{agent="decision",model="gpt-x"} 0.02' in text
    assert 'llm_fallback_total{reason="timeout"} 1' in text
    assert "trader_event_lag_seconds_count 2" in text


def test_trader_hooks_never_raise():
    trader_metrics.record_event_lag("not a number")  # type: ignore[arg-type]
    trader_metrics.record_order(None, None)  # type: ignore[arg-type]


def test_set_halt_state_reads_halt_switch(tmp_path, monkeypatch):
    from market_agent.execution.risk_guard import HaltSwitch

    registry = MetricsRegistry()
    trader_metrics.use_registry(registry)
    try:
        halt_path = tmp_path / "halt.json"
        monkeypatch.setenv("TRADING_HALT_PATH", str(halt_path))
        trader_metrics.set_halt_state()
        assert registry.get("trader_halt_state").value() == 0
        HaltSwitch(halt_path).halt("drill")
        trader_metrics.set_halt_state()
        assert registry.get("trader_halt_state").value() == 1
    finally:
        trader_metrics.use_registry(MetricsRegistry())


def test_watcher_hooks():
    registry = MetricsRegistry()
    watcher_metrics.use_registry(registry)

    class W:
        source_name = "fed:press"
        interval_seconds = 30

    try:
        watcher_metrics.register_sources([W()])
        watcher_metrics.record_poll_success("fed:press", 0.4, 2)
        watcher_metrics.record_poll_failure("fed:press", 1.0, reason="error")
        watcher_metrics.record_poll_failure("fed:press", 5.0, reason="timeout")
        text = registry.render()
    finally:
        watcher_metrics.use_registry(MetricsRegistry())
    assert_valid_exposition(text)
    assert 'watcher_poll_interval_seconds{source="fed:press"} 30' in text
    assert 'watcher_top_tier{source="fed:press"} 1' in text
    assert re.search(r'watcher_last_success_timestamp_seconds\{source="fed:press"\} \d', text)
    assert 'watcher_poll_failures_total{source="fed:press",reason="timeout"} 1' in text
    assert 'watcher_poll_timeouts_total{source="fed:press"} 1' in text
    assert 'watcher_poll_duration_seconds_count{source="fed:press"} 3' in text
    assert 'watcher_events_emitted_total{source="fed:press"} 2' in text


def test_backend_registry_has_type_lines_and_buckets():
    registry = BackendRegistry()
    registry.increment("market_agent_http_requests_total", labels={"method": "GET", "status_code": 200})
    registry.set_gauge("market_agent_task_inflight", 3)
    registry.observe("market_agent_http_request_duration_seconds", 0.03, labels={"method": "GET", "path": "/"})
    registry.observe("market_agent_http_request_duration_seconds", 2.0, labels={"method": "GET", "path": "/"})
    text = registry.render_prometheus()
    types = assert_valid_exposition(text)
    assert types == {
        "market_agent_http_request_duration_seconds": "histogram",
        "market_agent_http_requests_total": "counter",
        "market_agent_task_inflight": "gauge",
    }
    assert 'market_agent_http_request_duration_seconds_bucket{method="GET",path="/",le="0.05"} 1' in text
    assert 'market_agent_http_request_duration_seconds_bucket{method="GET",path="/",le="2.5"} 2' in text
    assert 'market_agent_http_request_duration_seconds_bucket{method="GET",path="/",le="+Inf"} 2' in text
    assert 'market_agent_http_request_duration_seconds_count{method="GET",path="/"} 2' in text


def test_backend_registry_rejects_type_conflict_and_custom_buckets():
    registry = BackendRegistry()
    registry.describe("job_seconds", "Job time", buckets=(1.0, 10.0))
    registry.observe("job_seconds", 5)
    text = registry.render_prometheus()
    assert "# HELP job_seconds Job time" in text
    assert 'job_seconds_bucket{le="1"} 0' in text and 'job_seconds_bucket{le="10"} 1' in text
    with pytest.raises(ValueError):
        registry.increment("job_seconds")


def test_alert_rules_reference_exported_metrics_and_runbooks():
    from pathlib import Path

    yaml = pytest.importorskip("yaml")
    root = Path(__file__).resolve().parents[2]
    rules = yaml.safe_load((root / "ops/alerts/agent-trader.rules.yml").read_text(encoding="utf-8"))
    registry = MetricsRegistry()
    trader_metrics.use_registry(registry)
    watcher_metrics.use_registry(registry)
    try:
        exported = {line.split(" ")[2] for line in registry.render().splitlines() if line.startswith("# TYPE ")}
    finally:
        trader_metrics.use_registry(MetricsRegistry())
        watcher_metrics.use_registry(MetricsRegistry())
    exported |= {"up", "process_start_time_seconds", "market_agent_http_requests_total"}
    alerts = [rule for group in rules["groups"] for rule in group["rules"]]
    assert len(alerts) >= 20
    for rule in alerts:
        assert rule["labels"]["severity"] in {"warning", "critical"}
        assert (root / rule["annotations"]["runbook_url"]).is_file(), rule["alert"]
        pattern = r"\b([a-z_]+(?:_total|_seconds|_ratio|_state|_usd|_today|_tier|_depth|_bucket))\b"
        names = {re.sub(r"_(bucket|sum|count)$", "", name) for name in re.findall(pattern, rule["expr"])}
        missing = {name for name in names if name not in exported}
        assert not missing, (rule["alert"], missing)
