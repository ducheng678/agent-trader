"""Halt on a persistent position mismatch with the exchange (SAFE-02).

A mismatch is local position state that disagrees with the exchange. One
report can be snapshot lag (a fill the snapshot has not caught up with), so a
single report only counts and alerts. The halt trips (``actor
"reconcile_mismatch"``) when the mismatch is **persistent**:

* present on ``checks`` consecutive checks (default 2) with no agreement in
  between, or
* first seen at least ``max_age_seconds`` ago (default 60) and still there.

A check is a mismatch report, or the confirming re-read of the exchange the
materialization mixin makes right after a report; an agreeing check (the
re-read matches what the trader expected) clears the episode. Reports more
than ``episode_gap_seconds`` apart (default 300) start a new episode.

The halt blocks only risk increases: reduce-only exits, stops and closes keep
working, and only two people clear it (:mod:`market_agent.execution.halt_control`).
An exchange position that is flat is never halted on (nothing is exposed);
it is still counted and alerted.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import safe_float

MISMATCH_HALT_ACTOR = "reconcile_mismatch"
DEFAULT_MISMATCH_CHECKS = 2
DEFAULT_MISMATCH_MAX_AGE_SECONDS = 60.0
DEFAULT_MISMATCH_EPISODE_GAP_SECONDS = 300.0


@dataclass(frozen=True)
class MismatchVerdict:
    symbol: str
    mismatched: bool
    consecutive: int
    first_seen: float
    age_seconds: float
    persistent: bool

    def as_dict(self) -> Dict[str, Any]:
        return {"symbol": self.symbol, "mismatched": self.mismatched, "consecutive": self.consecutive,
                "age_seconds": round(self.age_seconds, 3), "persistent": self.persistent}


class PositionMismatchMonitor:
    """Per-symbol mismatch episodes; says when one has become persistent."""

    def __init__(
        self,
        *,
        checks: int = DEFAULT_MISMATCH_CHECKS,
        max_age_seconds: float = DEFAULT_MISMATCH_MAX_AGE_SECONDS,
        episode_gap_seconds: float = DEFAULT_MISMATCH_EPISODE_GAP_SECONDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if int(checks) < 1:
            raise ValueError("checks must be at least 1")
        self.checks = int(checks)
        self.max_age_seconds = float(max_age_seconds)
        self.episode_gap_seconds = float(episode_gap_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._episodes: Dict[str, Dict[str, float]] = {}

    def observe(self, symbol: str, mismatched: bool, *, now: Optional[float] = None) -> MismatchVerdict:
        at = self._clock() if now is None else float(now)
        key = str(symbol or "unknown")
        with self._lock:
            if not mismatched:
                self._episodes.pop(key, None)
                return MismatchVerdict(key, False, 0, at, 0.0, False)
            episode = self._episodes.get(key)
            if episode is None or at - episode["last_seen"] > self.episode_gap_seconds:
                episode = {"first_seen": at, "last_seen": at, "count": 0.0}
                self._episodes[key] = episode
            episode["count"] += 1
            episode["last_seen"] = at
            count = int(episode["count"])
            age = max(0.0, at - episode["first_seen"])
            persistent = count >= self.checks or (count > 1 and age >= self.max_age_seconds)
            return MismatchVerdict(key, True, count, episode["first_seen"], age, persistent)

    def pending(self) -> Dict[str, Dict[str, float]]:
        with self._lock:
            return {key: dict(value) for key, value in self._episodes.items()}


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _side_of(size: float, side: Any) -> str:
    text = str(side or "").strip().lower()
    if text in {"long", "short"}:
        return text
    if size > 0:
        return "long"
    if size < 0:
        return "short"
    return "flat"


def confirm_against(local: Any, snapshot: Mapping[str, Any], *, tolerance: float = 1e-9) -> Optional[bool]:
    """Whether a fresh exchange ``snapshot`` still disagrees with ``local`` (None: cannot tell).

    ``local`` is what the mismatch report recorded as the trader's view:
    ``{"side": ..., "expected_size": ...}`` compares the size, ``{"side": ...}``
    alone compares the side; anything else cannot be re-checked.
    """

    if not isinstance(local, Mapping):
        return None
    size = _number(snapshot.get("size"))
    if size is None:
        return None
    expected = _number(local.get("expected_size"))
    local_side = str(local.get("side") or "").strip().lower()
    exchange_side = _side_of(size, snapshot.get("side") if size else "")
    if expected is not None:
        if abs(size - expected) <= tolerance:
            return False
        # Sizes may be recorded unsigned: same magnitude on the expected side agrees.
        return not (abs(abs(size) - abs(expected)) <= tolerance and local_side in {"long", "short"}
                    and exchange_side == local_side)
    if local_side in {"long", "short"}:
        return exchange_side != local_side
    return None


class MismatchHaltMixin:
    """The materialization side: count each mismatch report, re-check it once, halt when it persists.

    ``MaterializationMixin._record_position_mismatch`` calls
    :meth:`_check_position_mismatch_persistence` after counting and alerting.
    """

    def _position_mismatch_monitor(self) -> Any:
        monitor = getattr(self, "_mismatch_monitor", None)
        if not isinstance(monitor, PositionMismatchMonitor):
            monitor = PositionMismatchMonitor()
            self._mismatch_monitor = monitor
        return monitor

    def _record_position_agreement(self, symbol: str = "") -> None:
        """A check found local state and the exchange in agreement: the mismatch episode ends."""
        resolved = canonicalize_execution_symbol(symbol or getattr(self, "symbol", "") or "") or "unknown"
        self._position_mismatch_monitor().observe(resolved, False)

    def _confirm_position_mismatch(self, symbol: str, local: Any) -> Tuple[Optional[bool], Optional[dict]]:
        """Re-read the exchange: (still mismatched?, fresh snapshot); (None, ...) when it cannot be told."""
        reader = getattr(self, "reader", None)
        getter = getattr(reader, "get_position_snapshot", None)
        if not callable(getter):
            return None, None
        try:
            snapshot = getter(symbol)
        except Exception:
            return None, None
        if not isinstance(snapshot, dict):
            return None, None
        tolerance = float(getattr(self, "position_size_change_tol", 1e-9) or 1e-9)
        return confirm_against(local, snapshot, tolerance=tolerance), snapshot

    def _check_position_mismatch_persistence(self, reason: str, *, symbol: str, local: Any, exchange: Any) -> None:
        """Count this report; re-check once; halt (actor reconcile_mismatch) when the mismatch persists."""
        try:
            monitor = self._position_mismatch_monitor()
            verdict = monitor.observe(symbol, True)
            fresh: Optional[dict] = None
            if not verdict.persistent:
                still, fresh = self._confirm_position_mismatch(symbol, local)
                if still is False:
                    monitor.observe(symbol, False)
                    print(f"[info] position_mismatch_transient symbol={symbol} reason={reason}: a re-read agrees")
                    return
                if still is True:
                    verdict = monitor.observe(symbol, True)
            if not verdict.persistent:
                return
            exchange_size = safe_float((fresh or {}).get("size"), None) if fresh else None
            if exchange_size is None and isinstance(exchange, dict):
                exchange_size = safe_float(exchange.get("size"), None)
            if exchange_size is not None and abs(exchange_size) <= 0.0:
                # Flat on the exchange: nothing is exposed, so no halt (still counted and alerted).
                print(f"[warn] position_mismatch_persistent symbol={symbol} reason={reason} exchange flat: no halt")
                return
            self._halt_on_position_mismatch(reason, symbol=symbol, local=local, exchange=exchange, verdict=verdict)
        except Exception as exc:  # the mismatch path must never break the loop
            print(f"[error] position_mismatch_halt_check_failed {type(exc).__name__}: {exc}")

    def _halt_on_position_mismatch(self, reason: str, *, symbol: str, local: Any, exchange: Any, verdict: Any) -> None:
        text = (f"position mismatch with the exchange persisted ({verdict.consecutive} checks over "
                f"{verdict.age_seconds:.0f}s) on {symbol}: {reason}; local={local!r} exchange={exchange!r}. "
                "Reconcile by hand; two operators resume")
        guard_getter = getattr(getattr(self, "executor", None), "_get_risk_guard", None)
        if callable(guard_getter):
            status = guard_getter().halt_switch.halt(text, actor=MISMATCH_HALT_ACTOR)
        else:
            from market_agent.execution.risk_guard import HaltSwitch, halt_path_from_env

            status = HaltSwitch(halt_path_from_env()).halt(text, actor=MISMATCH_HALT_ACTOR)
        print(f"[critical] trading_halted actor={MISMATCH_HALT_ACTOR} symbol={symbol} reason={reason}")
        audit = getattr(self, "_audit_event", None)
        if callable(audit):
            audit("position_mismatch_halt", {"symbol": symbol, "reason": reason, "verdict": verdict.as_dict(),
                                             "halt": status})


__all__ = [
    "DEFAULT_MISMATCH_CHECKS",
    "DEFAULT_MISMATCH_EPISODE_GAP_SECONDS",
    "DEFAULT_MISMATCH_MAX_AGE_SECONDS",
    "MISMATCH_HALT_ACTOR",
    "MismatchHaltMixin",
    "MismatchVerdict",
    "PositionMismatchMonitor",
    "confirm_against",
]
