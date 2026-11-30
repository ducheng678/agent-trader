"""A small thread-safe Prometheus registry (OBS-03).

Counters, gauges and histograms with real cumulative buckets, rendered in the
Prometheus text exposition format 0.0.4 with ``# HELP`` and ``# TYPE`` lines.
No third-party dependency.

    registry = MetricsRegistry()
    orders = registry.counter("trader_orders_total", "Orders sent", ("kind", "outcome"))
    orders.inc(labels={"kind": "entry", "outcome": "filled"})
    print(registry.render())

Each metric keeps at most ``max_series`` label combinations; further ones are
dropped and counted in ``metrics_series_dropped_total`` so a bad label cannot
exhaust memory.
"""

from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Optional

CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
DEFAULT_BUCKETS: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)
LATENCY_BUCKETS: tuple[float, ...] = (0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0)
DEFAULT_MAX_SERIES = 1000

_METRIC_NAME_RE = re.compile(r"^[a-zA-Z_:][a-zA-Z0-9_:]*$")
_LABEL_NAME_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

LabelKey = tuple[tuple[str, str], ...]


def format_value(value: float) -> str:
    """Prometheus sample value: ``+Inf``, ``-Inf``, ``NaN`` or a float repr."""
    number = float(value)
    if math.isnan(number):
        return "NaN"
    if math.isinf(number):
        return "+Inf" if number > 0 else "-Inf"
    if number.is_integer() and abs(number) < 1e15:
        return str(int(number))
    return repr(number)


def escape_label_value(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def escape_help(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace("\n", "\\n")


def render_labels(labels: Iterable[tuple[str, str]]) -> str:
    pairs = list(labels)
    if not pairs:
        return ""
    return "{" + ",".join(f'{key}="{escape_label_value(value)}"' for key, value in pairs) + "}"


def validate_metric_name(name: str) -> str:
    if not _METRIC_NAME_RE.match(str(name or "")):
        raise ValueError(f"invalid metric name: {name!r}")
    return name


class _Metric:
    kind = "untyped"

    def __init__(self, registry: "MetricsRegistry", name: str, help_text: str, labelnames: Sequence[str]) -> None:
        self.name = validate_metric_name(name)
        self.help = str(help_text or name)
        self.labelnames = tuple(labelnames)
        for label in self.labelnames:
            if not _LABEL_NAME_RE.match(label) or label.startswith("__") or label == "le":
                raise ValueError(f"invalid label name {label!r} for {name}")
        self._registry = registry
        self._lock = threading.Lock()
        self._series: dict[LabelKey, Any] = {}
        if not self.labelnames and isinstance(self, Counter):
            # Unlabelled counters export 0 from the start so rate() behaves.
            # Gauges stay absent until first set: a timestamp or state gauge
            # reading 0 before anything happened is misleading (absent()
            # alerts on it instead).
            self._series[()] = [0.0]

    def _key(self, labels: Optional[Mapping[str, Any]]) -> LabelKey:
        given = dict(labels or {})
        unknown = set(given) - set(self.labelnames)
        if unknown:
            raise ValueError(f"{self.name}: unknown labels {sorted(unknown)}")
        return tuple((label, str(given.get(label, ""))) for label in self.labelnames)

    def _slot(self, labels: Optional[Mapping[str, Any]], factory) -> Any:
        """Return the series for ``labels``, creating it; caller holds ``self._lock``."""
        key = self._key(labels)
        series = self._series.get(key)
        if series is None:
            if len(self._series) >= self._registry.max_series:
                return None
            series = factory()
            self._series[key] = series
        return series

    def _dropped(self) -> None:
        self._registry._record_drop(self.name)

    def clear(self) -> None:
        with self._lock:
            self._series.clear()

    def header(self) -> list[str]:
        return [f"# HELP {self.name} {escape_help(self.help)}", f"# TYPE {self.name} {self.kind}"]

    def samples(self) -> list[str]:  # pragma: no cover - overridden
        raise NotImplementedError


class Counter(_Metric):
    kind = "counter"

    def inc(self, value: float = 1.0, labels: Optional[Mapping[str, Any]] = None) -> None:
        amount = float(value)
        if amount < 0 or math.isnan(amount):
            raise ValueError(f"{self.name}: counters only increase")
        with self._lock:
            slot = self._slot(labels, lambda: [0.0])
            if slot is None:
                dropped = True
            else:
                slot[0] += amount
                dropped = False
        if dropped:
            self._dropped()

    def value(self, labels: Optional[Mapping[str, Any]] = None) -> float:
        with self._lock:
            slot = self._series.get(self._key(labels))
            return slot[0] if slot else 0.0

    def samples(self) -> list[str]:
        with self._lock:
            items = sorted((key, slot[0]) for key, slot in self._series.items())
        return [f"{self.name}{render_labels(key)} {format_value(value)}" for key, value in items]


class Gauge(_Metric):
    kind = "gauge"

    def set(self, value: float, labels: Optional[Mapping[str, Any]] = None) -> None:
        with self._lock:
            slot = self._slot(labels, lambda: [0.0])
            if slot is not None:
                slot[0] = float(value)
        if slot is None:
            self._dropped()

    def inc(self, value: float = 1.0, labels: Optional[Mapping[str, Any]] = None) -> None:
        with self._lock:
            slot = self._slot(labels, lambda: [0.0])
            if slot is not None:
                slot[0] += float(value)
        if slot is None:
            self._dropped()

    def dec(self, value: float = 1.0, labels: Optional[Mapping[str, Any]] = None) -> None:
        self.inc(-float(value), labels)

    def set_to_current_time(self, labels: Optional[Mapping[str, Any]] = None) -> None:
        self.set(time.time(), labels)

    def remove(self, labels: Optional[Mapping[str, Any]] = None) -> None:
        with self._lock:
            self._series.pop(self._key(labels), None)

    def value(self, labels: Optional[Mapping[str, Any]] = None) -> Optional[float]:
        with self._lock:
            slot = self._series.get(self._key(labels))
            return slot[0] if slot else None

    def samples(self) -> list[str]:
        with self._lock:
            items = sorted((key, slot[0]) for key, slot in self._series.items())
        return [f"{self.name}{render_labels(key)} {format_value(value)}" for key, value in items]


class _HistogramSeries:
    __slots__ = ("bucket_counts", "count", "total")

    def __init__(self, size: int) -> None:
        self.bucket_counts = [0] * size
        self.count = 0
        self.total = 0.0


class Histogram(_Metric):
    kind = "histogram"

    def __init__(self, registry, name, help_text, labelnames, buckets: Sequence[float] = DEFAULT_BUCKETS) -> None:
        super().__init__(registry, name, help_text, labelnames)
        bounds = sorted({float(bound) for bound in buckets if not math.isinf(float(bound))})
        if not bounds:
            raise ValueError(f"{name}: at least one finite bucket is required")
        self.buckets: tuple[float, ...] = tuple(bounds)
        if not self.labelnames:
            self._series[()] = _HistogramSeries(len(self.buckets))

    def observe(self, value: float, labels: Optional[Mapping[str, Any]] = None) -> None:
        number = float(value)
        if math.isnan(number):
            return
        with self._lock:
            series = self._slot(labels, lambda: _HistogramSeries(len(self.buckets)))
            if series is not None:
                for index, bound in enumerate(self.buckets):
                    if number <= bound:
                        series.bucket_counts[index] += 1
                series.count += 1
                series.total += number
        if series is None:
            self._dropped()

    def time(self, labels: Optional[Mapping[str, Any]] = None) -> "_Timer":
        return _Timer(self, labels)

    def snapshot(self, labels: Optional[Mapping[str, Any]] = None) -> tuple[list[int], int, float]:
        with self._lock:
            series = self._series.get(self._key(labels))
            if series is None:
                return [0] * len(self.buckets), 0, 0.0
            return list(series.bucket_counts), series.count, series.total

    def samples(self) -> list[str]:
        with self._lock:
            items = sorted(
                ((key, list(s.bucket_counts), s.count, s.total) for key, s in self._series.items()),
                key=lambda item: item[0],
            )
        lines: list[str] = []
        for key, bucket_counts, count, total in items:
            for bound, cumulative in zip(self.buckets, bucket_counts):
                lines.append(f"{self.name}_bucket{render_labels((*key, ('le', format_value(bound))))} {cumulative}")
            lines.append(f"{self.name}_bucket{render_labels((*key, ('le', '+Inf')))} {count}")
            lines.append(f"{self.name}_sum{render_labels(key)} {format_value(total)}")
            lines.append(f"{self.name}_count{render_labels(key)} {count}")
        return lines


class _Timer:
    def __init__(self, histogram: Histogram, labels: Optional[Mapping[str, Any]]) -> None:
        self._histogram = histogram
        self._labels = labels
        self._started = 0.0

    def __enter__(self) -> "_Timer":
        self._started = time.perf_counter()
        return self

    def __exit__(self, *_exc: object) -> None:
        self._histogram.observe(time.perf_counter() - self._started, self._labels)


class MetricsRegistry:
    """Holds named metrics; asking twice for the same name returns the same metric."""

    def __init__(self, *, max_series: int = DEFAULT_MAX_SERIES) -> None:
        self.max_series = max(1, int(max_series))
        self._lock = threading.Lock()
        self._metrics: dict[str, _Metric] = {}
        self._dropped: dict[str, int] = {}

    def _get_or_create(self, cls, name: str, help_text: str, labelnames: Sequence[str], **kwargs) -> Any:
        with self._lock:
            existing = self._metrics.get(name)
            if existing is not None:
                if not isinstance(existing, cls) or existing.labelnames != tuple(labelnames):
                    raise ValueError(f"metric {name} already registered as {existing.kind} {existing.labelnames}")
                return existing
            metric = cls(self, name, help_text, labelnames, **kwargs)
            self._metrics[name] = metric
            return metric

    def counter(self, name: str, help_text: str = "", labelnames: Sequence[str] = ()) -> Counter:
        return self._get_or_create(Counter, name, help_text, labelnames)

    def gauge(self, name: str, help_text: str = "", labelnames: Sequence[str] = ()) -> Gauge:
        return self._get_or_create(Gauge, name, help_text, labelnames)

    def histogram(
        self, name: str, help_text: str = "", labelnames: Sequence[str] = (), buckets: Sequence[float] = DEFAULT_BUCKETS
    ) -> Histogram:
        return self._get_or_create(Histogram, name, help_text, labelnames, buckets=buckets)

    def get(self, name: str) -> Optional[_Metric]:
        with self._lock:
            return self._metrics.get(name)

    def _record_drop(self, name: str) -> None:
        with self._lock:
            self._dropped[name] = self._dropped.get(name, 0) + 1

    def render(self) -> str:
        with self._lock:
            metrics = sorted(self._metrics.values(), key=lambda metric: metric.name)
            dropped = dict(self._dropped)
        lines: list[str] = []
        for metric in metrics:
            lines.extend(metric.header())
            lines.extend(metric.samples())
        if dropped:
            lines.append("# HELP metrics_series_dropped_total Samples dropped because a metric hit its series limit")
            lines.append("# TYPE metrics_series_dropped_total counter")
            for name, count in sorted(dropped.items()):
                lines.append(f"metrics_series_dropped_total{render_labels([('metric', name)])} {count}")
        return "\n".join(lines) + ("\n" if lines else "")


_default_registry = MetricsRegistry()


def default_registry() -> MetricsRegistry:
    """The process-wide registry served by ``status_server``."""
    return _default_registry
