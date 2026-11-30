"""Degradation ladder for the governed workflow (blueprint REL-08, SD section 14).

The ladder has four rungs. Each rung lowers cost and dependence on the model
provider; the last rung is no-trade::

    FULL     all planned specialists, the routed (strong) model tiers
    REDUCED  optional specialists (market_context) skipped; technical,
             fundamental and every risk check kept
    MINIMAL  technical specialist only, on the cheap model tier; a trade
             additionally needs a completed, viable technical confirmation
    NO_TRADE no specialist is dispatched and the run ends in no_trade

Triggers move the ladder down automatically: provider error rate, an open
circuit breaker, budget pressure, latency over target and stale market data.
The ladder climbs back one rung at a time, only after a quiet window in which
no trigger asked for the current rung or a lower one.

What a rung never changes: the risk gate, the Action Guardian, the market-data
freshness check and the trigger eligibility check run at every rung that can
produce a trade. The ladder only chooses *how much analysis* is bought; it has
no switch for the checks (``WorkflowServices.risk_policy`` and
``guardian`` are applied by the graph unchanged, and MINIMAL can only make
the risk policy stricter).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
import logging
import math
import os
import threading
import time
from typing import Callable, Mapping

_logger = logging.getLogger("market_agent.workflow_degradation")


class DegradationLevel(IntEnum):
    FULL = 0
    REDUCED = 1
    MINIMAL = 2
    NO_TRADE = 3

    @property
    def label(self) -> str:
        return self.name.lower()


OPTIONAL_SPECIALISTS = frozenset({"market_context"})
MINIMAL_SPECIALISTS = frozenset({"technical", "event_filter"})


def _env_float(source: Mapping[str, str], name: str, default: float) -> float:
    raw = source.get(name, "")
    if not str(raw).strip():
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative number")
    return value


@dataclass(frozen=True, slots=True)
class DegradationPolicy:
    """Thresholds per trigger: (reduced, minimal, no_trade); crossing one selects that rung."""

    error_rate: tuple[float, float, float] = (0.20, 0.40, 0.75)
    budget_pressure: tuple[float, float, float] = (0.70, 0.90, 1.00)
    latency_ratio: tuple[float, float, float] = (1.00, 1.50, 3.00)
    latency_target_seconds: float = 20.0
    minimum_samples: int = 4
    window_seconds: float = 300.0
    quiet_window_seconds: float = 300.0
    # An open breaker on one model/task pair is enough to stop buying the
    # strong tier; when the provider is open for every route, stop trading.
    breaker_open_level: DegradationLevel = DegradationLevel.MINIMAL

    def __post_init__(self) -> None:
        for name in ("error_rate", "budget_pressure", "latency_ratio"):
            values = getattr(self, name)
            if len(values) != 3 or any(not math.isfinite(v) or v < 0 for v in values) or list(values) != sorted(values):
                raise ValueError(f"{name} thresholds must be three ascending non-negative numbers")
        if self.latency_target_seconds <= 0 or self.window_seconds <= 0 or self.quiet_window_seconds < 0:
            raise ValueError("degradation windows and latency target must be positive")
        if self.minimum_samples < 1:
            raise ValueError("degradation needs at least one sample")

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> DegradationPolicy:
        source = os.environ if environ is None else environ
        return cls(
            latency_target_seconds=_env_float(source, "WORKFLOW_DEGRADATION_LATENCY_TARGET_SECONDS", 20.0) or 20.0,
            quiet_window_seconds=_env_float(source, "WORKFLOW_DEGRADATION_QUIET_WINDOW_SECONDS", 300.0),
            window_seconds=_env_float(source, "WORKFLOW_DEGRADATION_WINDOW_SECONDS", 300.0) or 300.0,
        )


def _rung(value: float, thresholds: tuple[float, float, float]) -> DegradationLevel:
    if value >= thresholds[2]:
        return DegradationLevel.NO_TRADE
    if value >= thresholds[1]:
        return DegradationLevel.MINIMAL
    if value >= thresholds[0]:
        return DegradationLevel.REDUCED
    return DegradationLevel.FULL


@dataclass(frozen=True, slots=True)
class DegradationSignals:
    """One snapshot of the trigger inputs (all optional)."""

    provider_error_rate: float | None = None
    breaker_open: bool = False
    all_breakers_open: bool = False
    budget_pressure: float | None = None
    latency_seconds: float | None = None
    data_stale: bool = False


@dataclass(frozen=True, slots=True)
class DegradationDecision:
    level: DegradationLevel
    triggers: tuple[str, ...] = ()


def evaluate_signals(signals: DegradationSignals, policy: DegradationPolicy) -> DegradationDecision:
    """Pure trigger evaluation: the lowest rung any trigger asks for, and why."""

    asked: list[tuple[DegradationLevel, str]] = []
    if signals.provider_error_rate is not None:
        asked.append((_rung(signals.provider_error_rate, policy.error_rate), "provider_error_rate"))
    if signals.all_breakers_open:
        asked.append((DegradationLevel.NO_TRADE, "breaker_open"))
    elif signals.breaker_open:
        asked.append((policy.breaker_open_level, "breaker_open"))
    if signals.budget_pressure is not None:
        asked.append((_rung(signals.budget_pressure, policy.budget_pressure), "budget_pressure"))
    if signals.latency_seconds is not None:
        asked.append((_rung(signals.latency_seconds / policy.latency_target_seconds, policy.latency_ratio),
                      "latency_over_target"))
    if signals.data_stale:
        # Prices that are too old cannot price an entry or a stop: no-trade.
        asked.append((DegradationLevel.NO_TRADE, "data_staleness"))
    level = max((item[0] for item in asked), default=DegradationLevel.FULL)
    triggers = tuple(sorted({name for rung, name in asked if rung is level and rung is not DegradationLevel.FULL}))
    return DegradationDecision(level=level, triggers=triggers)


LevelListener = Callable[[DegradationLevel, DegradationLevel, tuple[str, ...]], None]


def _export_level(level: DegradationLevel) -> None:
    try:
        from market_agent.ops import trader_metrics

        trader_metrics.set_workflow_degradation_level(int(level))
    except Exception:  # metrics never break the workflow
        _logger.debug("degradation metric export failed", exc_info=True)


@dataclass
class DegradationLadder:
    """Thread-safe ladder state with automatic triggers and quiet-window recovery.

    Feed it with :meth:`record_provider_call`, :meth:`set_breaker`,
    :meth:`record_budget_pressure`, :meth:`record_data_staleness` (the graph
    does this from the attempts it observes); read the rung with
    :meth:`level`. Each change is logged and exported as the
    ``workflow_degradation_level`` gauge.
    """

    policy: DegradationPolicy = field(default_factory=DegradationPolicy)
    clock: Callable[[], float] = time.time
    listener: LevelListener | None = None
    _level: DegradationLevel = DegradationLevel.FULL
    _triggers: tuple[str, ...] = ()
    _last_pressure_at: float | None = None
    _calls: deque = field(default_factory=deque)
    _breaker_open: bool = False
    _all_breakers_open: bool = False
    _budget_pressure: tuple[float, float] | None = None
    _stale_at: float | None = None
    _lock: threading.RLock = field(default_factory=threading.RLock)

    def __post_init__(self) -> None:
        _export_level(self._level)

    # -- inputs -------------------------------------------------------------
    def record_provider_call(self, *, success: bool, latency_seconds: float | None = None) -> None:
        now = self.clock()
        with self._lock:
            latency = float(latency_seconds) if latency_seconds is not None and math.isfinite(latency_seconds) else None
            self._calls.append((now, bool(success), latency))
            self._trim(now)

    def set_breaker(self, *, open_: bool, all_routes: bool = False) -> None:
        with self._lock:
            self._breaker_open = bool(open_)
            self._all_breakers_open = bool(open_ and all_routes)

    def record_budget_pressure(self, fraction_used: float) -> None:
        if not math.isfinite(fraction_used):
            fraction_used = 1.0
        with self._lock:
            self._budget_pressure = (self.clock(), max(0.0, float(fraction_used)))

    def record_data_staleness(self, *, stale: bool) -> None:
        with self._lock:
            self._stale_at = self.clock() if stale else None

    # -- evaluation ----------------------------------------------------------
    def _trim(self, now: float) -> None:
        horizon = now - self.policy.window_seconds
        while self._calls and self._calls[0][0] < horizon:
            self._calls.popleft()

    def signals(self) -> DegradationSignals:
        now = self.clock()
        with self._lock:
            self._trim(now)
            calls = list(self._calls)
            error_rate = None
            latency = None
            if len(calls) >= self.policy.minimum_samples:
                error_rate = sum(1 for _, ok, _ in calls if not ok) / len(calls)
                latencies = sorted(item[2] for item in calls if item[2] is not None)
                if latencies:
                    latency = latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))]
            pressure = None
            if self._budget_pressure is not None and now - self._budget_pressure[0] <= self.policy.window_seconds:
                pressure = self._budget_pressure[1]
            stale = self._stale_at is not None and now - self._stale_at <= self.policy.window_seconds
            return DegradationSignals(
                provider_error_rate=error_rate,
                breaker_open=self._breaker_open,
                all_breakers_open=self._all_breakers_open,
                budget_pressure=pressure,
                latency_seconds=latency,
                data_stale=stale,
            )

    def level(self) -> DegradationLevel:
        return self.decision().level

    def decision(self) -> DegradationDecision:
        now = self.clock()
        with self._lock:
            asked = evaluate_signals(self.signals(), self.policy)
            previous = self._level
            if asked.level >= previous:
                # Down the ladder (or holding): immediate.
                if asked.level is not DegradationLevel.FULL:
                    self._last_pressure_at = now
                self._level = asked.level
                self._triggers = asked.triggers if asked.level is not DegradationLevel.FULL else ()
            elif self._last_pressure_at is None or now - self._last_pressure_at >= self.policy.quiet_window_seconds:
                # Recovery: one rung per quiet window, never past what is asked.
                self._level = DegradationLevel(max(asked.level, previous - 1))
                self._last_pressure_at = now if self._level is not DegradationLevel.FULL else None
                self._triggers = ("recovered",) if self._level < previous else self._triggers
            if self._level is not previous:
                self._changed(previous, self._level, self._triggers)
            return DegradationDecision(level=self._level, triggers=self._triggers)

    def _changed(self, previous: DegradationLevel, current: DegradationLevel, triggers: tuple[str, ...]) -> None:
        _logger.warning(
            "workflow degradation level changed: %s -> %s (triggers: %s)",
            previous.label, current.label, ",".join(triggers) or "none",
        )
        _export_level(current)
        if self.listener is not None:
            try:
                self.listener(previous, current, triggers)
            except Exception:
                _logger.debug("degradation listener failed", exc_info=True)

    def force(self, level: DegradationLevel, reason: str = "operator") -> None:
        """Operator override (also used by tests); recovery still needs a quiet window."""
        with self._lock:
            previous = self._level
            self._level = DegradationLevel(level)
            self._triggers = (reason,)
            self._last_pressure_at = self.clock()
            if previous is not self._level:
                self._changed(previous, self._level, self._triggers)


_DEFAULT_LADDER: DegradationLadder | None = None
_DEFAULT_LOCK = threading.Lock()


def default_degradation_ladder(environ: Mapping[str, str] | None = None) -> DegradationLadder | None:
    """Process-wide ladder, enabled by ``WORKFLOW_DEGRADATION_ENABLED`` (off when unset).

    The ladder is shared process state (error rates are measured across
    runs), so it is opt-in: tests and tools that do not enable it run at FULL.
    """

    global _DEFAULT_LADDER
    source = os.environ if environ is None else environ
    if str(source.get("WORKFLOW_DEGRADATION_ENABLED", "")).strip().lower() not in {"1", "true", "yes", "on"}:
        return None
    with _DEFAULT_LOCK:
        if _DEFAULT_LADDER is None:
            _DEFAULT_LADDER = DegradationLadder(policy=DegradationPolicy.from_environment(source))
        return _DEFAULT_LADDER


def observe_breaker(ladder: DegradationLadder, breaker: object) -> None:
    """Feed a ``CircuitBreaker``'s state to the ladder.

    The governed graph calls this after every run (``_feed_ladder``) with the
    run driver's breaker. Any open circuit asks for MINIMAL; every known
    circuit open asks for NO_TRADE. A breaker that cannot be read counts as
    open (fail closed).
    """

    try:
        reader = getattr(breaker, "statuses", None)
        if callable(reader):
            statuses = [str(status) for status in reader().values()]
        else:
            statuses = [str(getattr(state, "status")) for state in list(getattr(breaker, "_states").values())]
    except Exception:
        ladder.set_breaker(open_=True)
        return
    opened = [status != "closed" for status in statuses]
    ladder.set_breaker(open_=any(opened), all_routes=bool(opened) and all(opened))


def specialist_allowed(level: DegradationLevel, task_kind: str) -> bool:
    if level is DegradationLevel.NO_TRADE:
        return False
    if level is DegradationLevel.MINIMAL:
        return task_kind in MINIMAL_SPECIALISTS
    if level is DegradationLevel.REDUCED:
        return task_kind not in OPTIONAL_SPECIALISTS
    return True
