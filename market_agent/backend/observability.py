from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import re
import threading
import time
from collections import defaultdict
from collections.abc import Iterator, Mapping
from typing import Any

_request_id = contextvars.ContextVar("market_agent_request_id", default="")
_job_id = contextvars.ContextVar("market_agent_job_id", default="")
_metric_name = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")


def current_request_id() -> str:
    return _request_id.get()


def current_job_id() -> str:
    return _job_id.get()


@contextlib.contextmanager
def request_context(request_id: str, job_id: str = "") -> Iterator[None]:
    request_token = _request_id.set(str(request_id or ""))
    job_token = _job_id.set(str(job_id or ""))
    try:
        yield
    finally:
        _request_id.reset(request_token)
        _job_id.reset(job_token)


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = current_request_id()
        job_id = current_job_id()
        if request_id:
            payload["request_id"] = request_id
        if job_id:
            payload["job_id"] = job_id
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


def configure_structured_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("market_agent.backend")
    if not any(getattr(handler, "_market_agent_structured", False) for handler in logger.handlers):
        handler = logging.StreamHandler()
        handler._market_agent_structured = True
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    logger.setLevel(str(level or "INFO").upper())
    logger.propagate = False
    return logger


DEFAULT_DURATION_BUCKETS: tuple[float, ...] = (
    0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
)


class MetricsRegistry:
    """Label-free-declaration registry used by the backend.

    Metrics are created on first use. ``render_prometheus`` writes ``# HELP``
    and ``# TYPE`` lines and renders ``observe`` series as real histograms with
    cumulative ``_bucket`` samples (``le`` up to ``+Inf``), ``_sum`` and
    ``_count``. ``describe`` sets help text and, for histograms, buckets.
    """

    def __init__(self, buckets: tuple[float, ...] = DEFAULT_DURATION_BUCKETS) -> None:
        self._lock = threading.RLock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._gauges: dict[tuple[str, tuple[tuple[str, str], ...]], float] = {}
        self._histograms: dict[tuple[str, tuple[tuple[str, str], ...]], tuple[int, float]] = {}
        self._histogram_buckets: dict[tuple[str, tuple[tuple[str, str], ...]], list[int]] = {}
        self._default_buckets = tuple(sorted(float(bound) for bound in buckets))
        self._bucket_overrides: dict[str, tuple[float, ...]] = {}
        self._help: dict[str, str] = {}
        self._types: dict[str, str] = {}

    def describe(self, name: str, help_text: str, *, buckets: tuple[float, ...] | None = None) -> None:
        self._key(name)
        with self._lock:
            self._help[name] = str(help_text)
            if buckets is not None:
                if name in self._types:
                    raise ValueError(f"buckets for {name} must be set before it is observed")
                self._bucket_overrides[name] = tuple(sorted(float(bound) for bound in buckets))

    def _claim(self, name: str, kind: str) -> None:
        existing = self._types.setdefault(name, kind)
        if existing != kind:
            raise ValueError(f"metric {name} is a {existing}, not a {kind}")

    def _buckets_for(self, name: str) -> tuple[float, ...]:
        return self._bucket_overrides.get(name, self._default_buckets)

    @staticmethod
    def _key(name: str, labels: Mapping[str, Any] | None = None) -> tuple[str, tuple[tuple[str, str], ...]]:
        if not _metric_name.match(name):
            raise ValueError(f"invalid metric name: {name}")
        return name, tuple(sorted((str(key), str(value)) for key, value in dict(labels or {}).items()))

    def increment(self, name: str, value: float = 1.0, labels: Mapping[str, Any] | None = None) -> None:
        key = self._key(name, labels)
        with self._lock:
            self._claim(name, "counter")
            self._counters[key] += float(value)

    def set_gauge(self, name: str, value: float, labels: Mapping[str, Any] | None = None) -> None:
        key = self._key(name, labels)
        with self._lock:
            self._claim(name, "gauge")
            self._gauges[key] = float(value)

    def observe(self, name: str, value: float, labels: Mapping[str, Any] | None = None) -> None:
        key = self._key(name, labels)
        number = float(value)
        with self._lock:
            self._claim(name, "histogram")
            buckets = self._buckets_for(name)
            count, total = self._histograms.get(key, (0, 0.0))
            self._histograms[key] = (count + 1, total + number)
            bucket_counts = self._histogram_buckets.setdefault(key, [0] * len(buckets))
            for index, bound in enumerate(buckets):
                if number <= bound:
                    bucket_counts[index] += 1

    @staticmethod
    def _render_labels(labels: tuple[tuple[str, str], ...]) -> str:
        if not labels:
            return ""

        def escape(value: str) -> str:
            return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')

        encoded = ",".join(f'{key}="{escape(value)}"' for key, value in labels)
        return "{" + encoded + "}"

    @staticmethod
    def _format_bound(bound: float) -> str:
        return str(int(bound)) if float(bound).is_integer() else repr(float(bound))

    def render_prometheus(self) -> str:
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            histograms = dict(self._histograms)
            bucket_counts = {key: list(value) for key, value in self._histogram_buckets.items()}
            help_text = dict(self._help)
            types = dict(self._types)
            bucket_bounds = {name: self._buckets_for(name) for name in types}
        grouped: dict[str, list[str]] = defaultdict(list)
        for (name, labels), value in sorted(counters.items()):
            grouped[name].append(f"{name}{self._render_labels(labels)} {value}")
        for (name, labels), value in sorted(gauges.items()):
            grouped[name].append(f"{name}{self._render_labels(labels)} {value}")
        for (name, labels), (count, total) in sorted(histograms.items()):
            label_text = self._render_labels(labels)
            counts = bucket_counts.get((name, labels), [])
            for bound, cumulative in zip(bucket_bounds[name], counts):
                bucket_labels = self._render_labels((*labels, ("le", self._format_bound(bound))))
                grouped[name].append(f"{name}_bucket{bucket_labels} {cumulative}")
            grouped[name].append(f"{name}_bucket{self._render_labels((*labels, ('le', '+Inf')))} {count}")
            grouped[name].append(f"{name}_count{label_text} {count}")
            grouped[name].append(f"{name}_sum{label_text} {total}")
        lines: list[str] = []
        for name in sorted(grouped):
            description = help_text.get(name) or name.replace("_", " ")
            lines.append(f"# HELP {name} {description}")
            lines.append(f"# TYPE {name} {types[name]}")
            lines.extend(grouped[name])
        return "\n".join(lines) + ("\n" if lines else "")


class TimedOperation:
    def __init__(self, metrics: MetricsRegistry, metric_name: str, labels: Mapping[str, Any] | None = None) -> None:
        self._metrics = metrics
        self._metric_name = metric_name
        self._labels = labels
        self._started_at = 0.0

    def __enter__(self) -> "TimedOperation":
        self._started_at = time.perf_counter()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self._metrics.observe(self._metric_name, time.perf_counter() - self._started_at, self._labels)
