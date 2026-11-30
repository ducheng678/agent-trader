"""Per-source metrics for the watcher fleet (OBS-03, REL-06 detection).

``watcher_last_success_timestamp_seconds`` with ``watcher_poll_interval_seconds``
lets the alert rule fire when a source has had no successful poll for three of
its own intervals. ``watcher_top_tier`` marks sources listed in
``WATCHER_TOP_TIER_SOURCES`` (comma-separated source-name prefixes) so their
staleness alert is critical rather than a warning.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
import time
from collections.abc import Callable, Iterable
from typing import Any, Optional

from market_agent.ops import status_server
from market_agent.ops.metrics import MetricsRegistry, default_registry

_logger = logging.getLogger("market_agent.ops.watcher_metrics")
LOOP_NAME = "watcher_loop"
POLL_BUCKETS = (0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0)
DEFAULT_TOP_TIER = "truth_social,white_house,fed,bls,treasury"


def _never_raise(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except Exception:
            _logger.debug("watcher metric hook %s failed", func.__name__, exc_info=True)
            return None

    return wrapper


def top_tier_prefixes() -> tuple[str, ...]:
    raw = os.getenv("WATCHER_TOP_TIER_SOURCES", DEFAULT_TOP_TIER)
    return tuple(part.strip().lower() for part in str(raw or "").split(",") if part.strip())


def is_top_tier(source: str) -> bool:
    name = str(source or "").lower()
    return any(name.startswith(prefix) for prefix in top_tier_prefixes())


class WatcherMetrics:
    def __init__(self, registry: Optional[MetricsRegistry] = None) -> None:
        r = registry or default_registry()
        self.registry = r
        self.last_success = r.gauge(
            "watcher_last_success_timestamp_seconds", "Unix time of the last successful poll per source", ("source",)
        )
        self.last_attempt = r.gauge(
            "watcher_last_poll_timestamp_seconds", "Unix time of the last finished poll attempt per source", ("source",)
        )
        self.interval = r.gauge("watcher_poll_interval_seconds", "Configured poll interval per source", ("source",))
        self.top_tier = r.gauge("watcher_top_tier", "1 for sources whose staleness is critical", ("source",))
        self.polls = r.counter("watcher_polls_total", "Finished polls per source and outcome", ("source", "outcome"))
        self.failures = r.counter(
            "watcher_poll_failures_total", "Failed polls per source (reason: error or timeout)", ("source", "reason")
        )
        self.timeouts = r.counter("watcher_poll_timeouts_total", "Polls abandoned after their deadline", ("source",))
        self.duration = r.histogram("watcher_poll_duration_seconds", "Poll wall time per source", ("source",), POLL_BUCKETS)
        self.events = r.counter("watcher_events_emitted_total", "New events appended to the event log", ("source",))
        self.inflight = r.gauge("watcher_polls_inflight", "Polls currently running")
        self.cycles = r.counter("watcher_loop_cycles_total", "Iterations of the watcher scheduling loop")
        self.attributes_not_copied = r.counter(
            "watcher_attributes_not_copied_total",
            "Watcher attributes a poll child could not hand back to the parent, by reason",
            ("reason",),
        )


_lock = threading.Lock()
_metrics: Optional[WatcherMetrics] = None


def metrics() -> WatcherMetrics:
    global _metrics
    with _lock:
        if _metrics is None:
            _metrics = WatcherMetrics()
        return _metrics


def use_registry(registry: MetricsRegistry) -> WatcherMetrics:
    global _metrics
    with _lock:
        _metrics = WatcherMetrics(registry)
        return _metrics


@_never_raise
def register_sources(watchers: Iterable[Any]) -> None:
    """Export interval and tier for every watcher so staleness rules can use them."""
    m = metrics()
    for watcher in watchers:
        source = str(getattr(watcher, "source_name", "") or "unknown")
        labels = {"source": source}
        interval = getattr(watcher, "interval_seconds", None)
        if interval is not None:
            m.interval.set(float(interval), labels)
        m.top_tier.set(1.0 if is_top_tier(source) else 0.0, labels)


@_never_raise
def record_poll_success(source: str, duration_seconds: float, events_emitted: int = 0) -> None:
    m = metrics()
    labels = {"source": source}
    now = time.time()
    m.last_success.set(now, labels)
    m.last_attempt.set(now, labels)
    m.polls.inc(labels={"source": source, "outcome": "success"})
    m.duration.observe(max(0.0, float(duration_seconds)), labels)
    if events_emitted:
        m.events.inc(float(events_emitted), labels)


@_never_raise
def record_poll_failure(source: str, duration_seconds: Optional[float] = None, *, reason: str = "error") -> None:
    m = metrics()
    labels = {"source": source}
    m.last_attempt.set(time.time(), labels)
    m.polls.inc(labels={"source": source, "outcome": reason})
    m.failures.inc(labels={"source": source, "reason": reason})
    if reason == "timeout":
        m.timeouts.inc(labels=labels)
    if duration_seconds is not None:
        m.duration.observe(max(0.0, float(duration_seconds)), labels)


@_never_raise
def record_attribute_not_copied(reason: str) -> None:
    """``watcher_attributes_not_copied_total{reason}`` (REL-06): poll-child state that was not handed back."""
    metrics().attributes_not_copied.inc(labels={"reason": str(reason or "unknown")[:40]})


@_never_raise
def record_cycle(inflight: int) -> None:
    m = metrics()
    m.cycles.inc()
    m.inflight.set(float(inflight))
    status_server.beat(LOOP_NAME)


def watcher_health() -> dict[str, Any]:
    return status_server.build_health("watcher", loop_name=LOOP_NAME)


def start_watcher_status_server(**kwargs: Any) -> Optional["status_server.StatusServer"]:
    m = metrics()
    return status_server.start_status_server("watcher", registry=m.registry, health=watcher_health, **kwargs)
