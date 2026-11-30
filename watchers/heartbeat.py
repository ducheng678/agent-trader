"""Per-source heartbeat, staleness and restart backoff for the watcher fleet (REL-06).

Each source records its last successful poll, the last time it produced a new
item, and its consecutive failures. The numbers reach operators two ways:

* **Prometheus** (primary). The watcher process already serves ``/metrics`` on
  ``WATCHER_STATUS_PORT`` (default 9311, OBS-03). The gauges below are added to
  that same registry, next to ``watcher_last_success_timestamp_seconds`` and
  ``watcher_poll_interval_seconds``, which the staleness rule in
  ``ops/alerts/watchers.rules.yml`` compares.
* **Heartbeat file** (secondary, for hosts without a scraper and for the
  runbook): ``WATCH_HEARTBEAT_PATH`` (default ``<WATCH_OUTPUT_DIR>/heartbeat.json``),
  rewritten atomically at most every ``WATCH_HEARTBEAT_WRITE_SECONDS``
  (default 5). ``python -m watchers.heartbeat`` prints it with a stale flag.

Backoff: after a failed or hung poll a source waits
``min(WATCH_RESTART_BACKOFF_MAX_SECONDS, WATCH_RESTART_BACKOFF_BASE_SECONDS * 2**(n-1))``
before its next attempt (``n`` = consecutive failures; defaults 5 s and 300 s),
on top of its normal interval. A success resets it.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

from market_agent.ops import watcher_metrics

from .poll_isolation import register_fork_lock

STALE_INTERVALS = 3


def _float(raw: Optional[str], default: float) -> float:
    try:
        return float(raw or default)
    except ValueError:
        return default


def backoff_base_seconds() -> float:
    return max(0.0, _float(os.getenv("WATCH_RESTART_BACKOFF_BASE_SECONDS", "5"), 5.0))


def backoff_max_seconds() -> float:
    return max(0.0, _float(os.getenv("WATCH_RESTART_BACKOFF_MAX_SECONDS", "300"), 300.0))


def default_heartbeat_path() -> Path:
    raw = os.getenv("WATCH_HEARTBEAT_PATH", "").strip()
    if raw:
        return Path(raw)
    from .common import OUTPUT_ROOT

    return OUTPUT_ROOT / "heartbeat.json"


@dataclass
class SourceHeartbeat:
    source: str
    interval_seconds: float = 0.0
    last_success_ts: Optional[float] = None
    last_attempt_ts: Optional[float] = None
    last_item_ts: Optional[float] = None
    last_item_id: Optional[str] = None
    consecutive_failures: int = 0
    last_failure_reason: Optional[str] = None
    last_error: Optional[str] = None
    restarts: int = 0
    backoff_until_ts: float = 0.0

    def is_stale(self, now: float, *, started_at: float) -> bool:
        """No success within ``STALE_INTERVALS`` intervals (counted from start-up before the first success)."""
        if self.interval_seconds <= 0:
            return False
        reference = self.last_success_ts if self.last_success_ts is not None else started_at
        return (now - reference) > STALE_INTERVALS * self.interval_seconds


def _gauges() -> dict[str, Any]:
    registry = watcher_metrics.metrics().registry
    return {
        "last_item": registry.gauge(
            "watcher_last_item_timestamp_seconds", "Unix time a source last produced a new item", ("source",)
        ),
        "consecutive_failures": registry.gauge(
            "watcher_consecutive_failures", "Failed polls in a row per source (0 after a success)", ("source",)
        ),
        "restarts": registry.counter(
            "watcher_poll_restarts_total", "Hung poll workers killed and replaced per source", ("source",)
        ),
        "backoff_until": registry.gauge(
            "watcher_backoff_until_timestamp_seconds", "Unix time before which a failing source is not polled", ("source",)
        ),
        "heartbeat": registry.gauge(
            "watcher_heartbeat_timestamp_seconds", "Unix time of the last heartbeat file write"
        ),
    }


class HeartbeatTracker:
    def __init__(self, path: Optional[Path] = None, *, write_every_seconds: Optional[float] = None) -> None:
        self.path = Path(path) if path is not None else None
        self.write_every_seconds = (
            max(0.0, _float(os.getenv("WATCH_HEARTBEAT_WRITE_SECONDS", "5"), 5.0))
            if write_every_seconds is None
            else write_every_seconds
        )
        self.started_at = time.time()
        self._sources: dict[str, SourceHeartbeat] = {}
        self._lock = register_fork_lock(threading.RLock())
        self._last_write = 0.0

    # ------------------------------------------------------------------ recording

    def _entry(self, source: str) -> SourceHeartbeat:
        entry = self._sources.get(source)
        if entry is None:
            entry = SourceHeartbeat(source=source)
            self._sources[source] = entry
        return entry

    def register(self, watchers: Iterable[Any]) -> None:
        with self._lock:
            for watcher in watchers:
                source = str(getattr(watcher, "source_name", "") or "unknown")
                entry = self._entry(source)
                entry.interval_seconds = float(getattr(watcher, "interval_seconds", 0) or 0)
                try:
                    _gauges()["consecutive_failures"].set(0.0, {"source": source})
                except Exception:
                    pass

    def record_success(self, source: str, *, events: Iterable[Any] = (), now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        events = list(events)
        with self._lock:
            entry = self._entry(source)
            entry.last_success_ts = now
            entry.last_attempt_ts = now
            entry.consecutive_failures = 0
            entry.backoff_until_ts = 0.0
            entry.last_failure_reason = None
            if events:
                entry.last_item_ts = now
                entry.last_item_id = str(getattr(events[-1], "item_id", "") or "") or None
        try:
            gauges = _gauges()
            labels = {"source": source}
            gauges["consecutive_failures"].set(0.0, labels)
            gauges["backoff_until"].set(0.0, labels)
            if events:
                gauges["last_item"].set(now, labels)
        except Exception:
            pass

    def record_failure(self, source: str, *, reason: str, error: str = "", now: Optional[float] = None) -> float:
        """Count a failed poll and return the time before which the source must not be polled again."""
        now = time.time() if now is None else now
        with self._lock:
            entry = self._entry(source)
            entry.last_attempt_ts = now
            entry.consecutive_failures += 1
            entry.last_failure_reason = reason
            entry.last_error = (error or "")[:500] or None
            delay = min(backoff_max_seconds(), backoff_base_seconds() * (2 ** (entry.consecutive_failures - 1)))
            entry.backoff_until_ts = now + delay
            failures, until = entry.consecutive_failures, entry.backoff_until_ts
        try:
            gauges = _gauges()
            labels = {"source": source}
            gauges["consecutive_failures"].set(float(failures), labels)
            gauges["backoff_until"].set(until, labels)
        except Exception:
            pass
        return until

    def record_restart(self, source: str) -> None:
        with self._lock:
            self._entry(source).restarts += 1
        try:
            _gauges()["restarts"].inc(labels={"source": source})
        except Exception:
            pass

    # ------------------------------------------------------------------ reading

    def may_poll(self, source: str, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            entry = self._sources.get(source)
            return entry is None or now >= entry.backoff_until_ts

    def get(self, source: str) -> Optional[SourceHeartbeat]:
        with self._lock:
            entry = self._sources.get(source)
            return None if entry is None else SourceHeartbeat(**asdict(entry))

    def stale_sources(self, now: Optional[float] = None) -> list[str]:
        now = time.time() if now is None else now
        with self._lock:
            return sorted(s for s, e in self._sources.items() if e.is_stale(now, started_at=self.started_at))

    def snapshot(self, now: Optional[float] = None) -> dict[str, Any]:
        now = time.time() if now is None else now
        with self._lock:
            sources = {}
            for name, entry in sorted(self._sources.items()):
                row = asdict(entry)
                row["stale"] = entry.is_stale(now, started_at=self.started_at)
                sources[name] = row
        return {"generated_at": now, "pid": os.getpid(), "started_at": self.started_at,
                "stale_intervals": STALE_INTERVALS, "sources": sources}

    def maybe_write(self, now: Optional[float] = None, *, force: bool = False) -> bool:
        """Rewrite the heartbeat file atomically if it is due. Never raises."""
        if self.path is None:
            return False
        now = time.time() if now is None else now
        if not force and (now - self._last_write) < self.write_every_seconds:
            return False
        from .common import atomic_write_bytes

        try:
            payload = json.dumps(self.snapshot(now), ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
            atomic_write_bytes(self.path, payload)
        except Exception as error:
            print(f"[error] watcher_heartbeat_write_failed path={self.path} error={error!r}", file=sys.stderr, flush=True)
            return False
        self._last_write = now
        try:
            _gauges()["heartbeat"].set(now)
        except Exception:
            pass
        return True


_tracker_lock = threading.Lock()
_tracker: Optional[HeartbeatTracker] = None


def tracker() -> HeartbeatTracker:
    global _tracker
    with _tracker_lock:
        if _tracker is None:
            _tracker = HeartbeatTracker()
        return _tracker


def use_tracker(new_tracker: Optional[HeartbeatTracker] = None) -> HeartbeatTracker:
    """Replace the process-wide tracker (start-up and tests)."""
    global _tracker
    with _tracker_lock:
        _tracker = new_tracker if new_tracker is not None else HeartbeatTracker()
        return _tracker


def main(argv: Optional[list[str]] = None) -> int:
    """Print the heartbeat file; exit 1 if any source is stale or the file itself is stale."""
    args = list(sys.argv[1:] if argv is None else argv)
    path = Path(args[0]) if args else default_heartbeat_path()
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(f"cannot read heartbeat file {path}: {error}")
        return 1
    now = time.time()
    age = now - float(document.get("generated_at", 0) or 0)
    stale = []
    for name, row in sorted((document.get("sources") or {}).items()):
        interval = float(row.get("interval_seconds") or 0)
        reference = row.get("last_success_ts") or document.get("started_at") or 0
        is_stale = interval > 0 and (now - float(reference)) > STALE_INTERVALS * interval
        if is_stale:
            stale.append(name)
        print(f"{name:32s} stale={str(is_stale).lower():5s} failures={row.get('consecutive_failures', 0)} "
              f"restarts={row.get('restarts', 0)} last_success={row.get('last_success_ts')} "
              f"last_item={row.get('last_item_ts')}")
    print(f"heartbeat_age_seconds={age:.1f} stale_sources={len(stale)}")
    return 1 if stale or age > 60 else 0


if __name__ == "__main__":
    raise SystemExit(main())
