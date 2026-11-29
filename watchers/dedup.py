"""Bounded deduplication index for the watcher event log (REL-06).

The event writer used to keep every ``(source, item_id)`` ever written in an
unbounded set. :class:`BoundedKeyIndex` caps it: the oldest keys are evicted
first (LRU by insertion and re-touch), and an optional time window forgets keys
older than ``window_seconds``.

Persistence: the index is rebuilt at start-up from the event log itself
(``events.jsonl`` is append-only and fsynced), so it survives restarts without
a second file. A second, independent guard is the per-source ``seen`` list in
the watcher state file (capped by ``MAX_SEEN_PER_SOURCE``), which is written
atomically after every poll.

Configuration:

* ``WATCH_DEDUP_MAX_KEYS`` (default 200000): size cap; ``0`` keeps the cap at
  the default rather than disabling it.
* ``WATCH_DEDUP_WINDOW_SECONDS`` (default 0 = no time window).
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from collections.abc import Hashable
from typing import Optional

from .poll_isolation import register_fork_lock

DEFAULT_MAX_KEYS = 200_000


def configured_max_keys(env: Optional[dict] = None) -> int:
    source = os.environ if env is None else env
    try:
        value = int(str(source.get("WATCH_DEDUP_MAX_KEYS", "200000") or DEFAULT_MAX_KEYS))
    except ValueError:
        value = DEFAULT_MAX_KEYS
    return value if value > 0 else DEFAULT_MAX_KEYS


def configured_window_seconds(env: Optional[dict] = None) -> float:
    source = os.environ if env is None else env
    try:
        value = float(str(source.get("WATCH_DEDUP_WINDOW_SECONDS", "0") or 0))
    except ValueError:
        value = 0.0
    return max(0.0, value)


class BoundedKeyIndex:
    """A thread-safe set with a size cap (oldest evicted first) and an optional time window."""

    def __init__(self, max_keys: Optional[int] = None, window_seconds: Optional[float] = None) -> None:
        self.max_keys = configured_max_keys() if max_keys is None else max(1, int(max_keys))
        self.window_seconds = configured_window_seconds() if window_seconds is None else max(0.0, float(window_seconds))
        self._items: OrderedDict[Hashable, float] = OrderedDict()
        self._lock = register_fork_lock(threading.Lock())
        self.evicted = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def _expire(self, now: float) -> None:
        if self.window_seconds <= 0:
            return
        cutoff = now - self.window_seconds
        while self._items:
            key, stamp = next(iter(self._items.items()))
            if stamp >= cutoff:
                break
            self._items.popitem(last=False)
            self.evicted += 1

    def add(self, key: Hashable, seen_at: Optional[float] = None) -> None:
        stamp = time.time() if seen_at is None else float(seen_at)
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                stamp = max(stamp, self._items[key])
            self._items[key] = stamp
            while len(self._items) > self.max_keys:
                self._items.popitem(last=False)
                self.evicted += 1
            self._expire(time.time())

    def __contains__(self, key: object) -> bool:
        with self._lock:
            self._expire(time.time())
            return key in self._items
