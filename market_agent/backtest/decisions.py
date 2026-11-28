"""Decision sources for the replay engine.

Every source answers ``decide(event, view) -> TradeIntent``. The engine hands it a
:class:`~market_agent.backtest.tape.PointInTimeView` that holds only data stamped at
or before the event's decision time.

Sources here:

* :class:`NoTradeSource` - the no-trade baseline; always flat.
* :class:`MomentumRuleSource` - a deterministic rule: after a high-impact print, trade in
  the direction of the first reaction if it is large enough, ATR stop, fixed R target.
* :class:`ModelEngineAdapter` - stub for the live single-prompt engine or the governed
  workflow. It turns the event and visible market data into a payload, calls an injected
  callable and parses the reply. Wrap it in :class:`RecordingDecisionSource` for a real run.
* :class:`RecordingDecisionSource` - writes every decision to JSONL with the model name
  and its knowledge cutoff.
* :class:`RecordedDecisionSource` - replays such a JSONL without calling any model.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol

from market_agent.backtest.events import ReplayEvent, iso, parse_time_ms
from market_agent.backtest.tape import Candle, PointInTimeView

ACTIONS = ("long", "short", "no_trade")


@dataclass(frozen=True)
class TradeIntent:
    """The part of a production TradeIntent the simulator needs."""

    action: str
    entry: Optional[float] = None
    """Reference entry used for sizing (production uses the model's entry price). ``None`` = last close."""
    stop: Optional[float] = None
    take_profit: Optional[float] = None
    confidence: Optional[float] = None
    trace_id: str = ""
    reason: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}, got {self.action!r}")
        if self.confidence is not None and not (0.0 <= float(self.confidence) <= 1.0):
            raise ValueError("confidence must be in [0, 1]")

    @property
    def is_trade(self) -> bool:
        return self.action in {"long", "short"}

    def as_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "entry": self.entry,
            "stop": self.stop,
            "take_profit": self.take_profit,
            "confidence": self.confidence,
            "trace_id": self.trace_id,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TradeIntent":
        def opt(key: str, *aliases: str) -> Optional[float]:
            for name in (key, *aliases):
                value = raw.get(name)
                if value not in (None, ""):
                    return float(value)
            return None

        return cls(
            action=str(raw.get("action", "no_trade") or "no_trade"),
            entry=opt("entry", "entry_price"),
            stop=opt("stop", "stop_loss_price", "stop_loss"),
            take_profit=opt("take_profit", "take_profit_price"),
            confidence=opt("confidence"),
            trace_id=str(raw.get("trace_id", "") or ""),
            reason=str(raw.get("reason", "") or ""),
        )


NO_TRADE = TradeIntent(action="no_trade", reason="baseline")


class DecisionSource(Protocol):
    name: str

    def decide(self, event: ReplayEvent, view: PointInTimeView) -> TradeIntent: ...


class NoTradeSource:
    name = "none"
    model_cutoff: Optional[str] = None
    uses_model = False

    def decide(self, event: ReplayEvent, view: PointInTimeView) -> TradeIntent:
        return TradeIntent(action="no_trade", trace_id=f"none:{event.event_id}", reason="no-trade baseline")


def average_true_range(candles: tuple[Candle, ...], period: int) -> Optional[float]:
    if len(candles) < period + 1:
        return None
    window = candles[-(period + 1):]
    ranges = []
    for prev, cur in zip(window, window[1:]):
        ranges.append(max(cur.high - cur.low, abs(cur.high - prev.close), abs(cur.low - prev.close)))
    return sum(ranges) / len(ranges)


@dataclass
class MomentumRuleSource:
    """Trade the first reaction to a high-impact print.

    Reaction = close of the last visible bar at decision time over the last close at or
    before the event time. If ``|reaction| >= min_move_bps`` trade with it; the stop is
    ``atr_stop_multiple`` ATRs (at least ``min_stop_bps``) from the reference entry, the target ``reward_r`` times the
    stop distance. Confidence grows with the size of the move, capped at ``max_confidence``.
    """

    min_move_bps: float = 15.0
    atr_period: int = 14
    atr_stop_multiple: float = 3.0
    min_stop_bps: float = 40.0
    reward_r: float = 2.0
    impacts: tuple[str, ...] = ("high",)
    max_confidence: float = 0.8
    name: str = "rule"
    model_cutoff: Optional[str] = None
    uses_model: bool = False

    def decide(self, event: ReplayEvent, view: PointInTimeView) -> TradeIntent:
        trace = f"rule:{event.event_id}"
        if event.impact not in self.impacts:
            return TradeIntent("no_trade", trace_id=trace, reason=f"impact {event.impact} not traded")
        before = view.last_close(event.symbol, event.event_time_ms)
        now = view.last_close(event.symbol)
        candles = view.last_candles(event.symbol, self.atr_period + 1)
        atr = average_true_range(candles, self.atr_period)
        if before is None or now is None or atr is None or atr <= 0 or before <= 0:
            return TradeIntent("no_trade", trace_id=trace, reason="not enough history")
        move_bps = (now - before) / before * 1e4
        if abs(move_bps) < self.min_move_bps:
            return TradeIntent("no_trade", trace_id=trace, reason=f"reaction {move_bps:.1f} bps below threshold")
        side = "long" if move_bps > 0 else "short"
        sign = 1.0 if side == "long" else -1.0
        risk = max(self.atr_stop_multiple * atr, now * self.min_stop_bps / 1e4)
        confidence = min(self.max_confidence, 0.5 + abs(move_bps) / 1000.0)
        return TradeIntent(
            action=side,
            entry=now,
            stop=now - sign * risk,
            take_profit=now + sign * risk * self.reward_r,
            confidence=round(confidence, 4),
            trace_id=trace,
            reason=f"momentum {move_bps:.1f} bps after {event.kind}",
        )


# ---------------------------------------------------------------------------
# Model adapter, recording and replay of recorded decisions
# ---------------------------------------------------------------------------

ModelCall = Callable[[Mapping[str, Any]], Mapping[str, Any]]


def build_model_payload(event: ReplayEvent, view: PointInTimeView, *, bars: int = 120) -> dict[str, Any]:
    """Point-in-time payload for the live engine: the event plus visible bars and funding only.

    ``web_search`` is switched off: a model with search could read the outcome (blueprint 5.8).
    """
    return {
        "event": event.as_dict(),
        "decision_time": iso(view.decision_time_ms),
        "market": {
            "symbol": event.symbol,
            "interval": view.interval,
            "candles": [c.as_dict() for c in view.last_candles(event.symbol, bars)],
            "funding": [{"time": f.time, "rate": f.rate} for f in view.funding(event.symbol)[-24:]],
        },
        "tools": {"web_search": False},
    }


class ModelEngineAdapter:
    """Adapter stub for the live single-prompt engine or the governed workflow.

    ``call`` receives :func:`build_model_payload` output and returns a dict with
    ``action``, ``entry``/``entry_price``, ``stop``/``stop_loss_price``, ``take_profit``,
    ``confidence`` and ``trace_id``. Wiring it to the real engine (prompt rendering,
    tool policy, budgets) is deliberately left to the caller so that importing this
    package never imports a model client and tests never call a model.
    """

    def __init__(self, call: Optional[ModelCall], *, model: str, model_cutoff: Optional[str], name: str = "model"):
        self._call = call
        self.uses_model = True
        self.model = model
        self.model_cutoff = model_cutoff
        self.name = name

    def decide(self, event: ReplayEvent, view: PointInTimeView) -> TradeIntent:
        if self._call is None:
            raise NotImplementedError(
                "No model callable configured. Record a run with RecordingDecisionSource, "
                "then replay it with --source recorded:<path>."
            )
        reply = self._call(build_model_payload(event, view))
        intent = TradeIntent.from_dict(reply)
        if not intent.trace_id:
            intent = replace(intent, trace_id=f"{self.name}:{event.event_id}")
        return intent


class RecordingDecisionSource:
    """Wrap any source and append each decision to a JSONL file for later replay."""

    def __init__(self, inner: DecisionSource, path: str | Path, *, model: str, model_cutoff: Optional[str]):
        self.inner = inner
        self.uses_model = bool(getattr(inner, "uses_model", True))
        self.path = Path(path)
        self.model = model
        self.model_cutoff = model_cutoff
        self.name = f"recording:{getattr(inner, 'name', 'source')}"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def decide(self, event: ReplayEvent, view: PointInTimeView) -> TradeIntent:
        intent = self.inner.decide(event, view)
        record = {
            "event_id": event.event_id,
            "decision_time": iso(event.decision_time_ms),
            **intent.as_dict(),
            "model": self.model,
            "model_cutoff": self.model_cutoff,
            "recorded_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        return intent


class RecordedDecisionSource:
    """Replay decisions recorded by :class:`RecordingDecisionSource`; never calls a model.

    A record must match the event's decision time, so a recording cannot be replayed
    against a shifted event set. Events with no record are flat (``missing_record``).
    """

    def __init__(self, path: str | Path, *, name: Optional[str] = None):
        self.path = Path(path)
        self.uses_model = True
        self.name = name or f"recorded:{self.path.name}"
        self._records: dict[str, dict[str, Any]] = {}
        models: set[str] = set()
        cutoffs: set[str] = set()
        for line_no, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            event_id = str(row.get("event_id", "") or "")
            if not event_id:
                raise ValueError(f"{self.path}:{line_no}: record has no event_id")
            self._records[event_id] = row
            if row.get("model"):
                models.add(str(row["model"]))
            if row.get("model_cutoff"):
                cutoffs.add(str(row["model_cutoff"]))
        if len(cutoffs) > 1:
            raise ValueError(f"{self.path}: records disagree on model_cutoff: {sorted(cutoffs)}")
        self.model = ",".join(sorted(models)) or None
        self.model_cutoff = next(iter(cutoffs)) if cutoffs else None
        self.missing: list[str] = []

    def decide(self, event: ReplayEvent, view: PointInTimeView) -> TradeIntent:
        row = self._records.get(event.event_id)
        if row is None:
            self.missing.append(event.event_id)
            return TradeIntent("no_trade", trace_id=f"missing:{event.event_id}", reason="missing_record")
        recorded_time = row.get("decision_time")
        if recorded_time and parse_time_ms(recorded_time) != event.decision_time_ms:
            raise ValueError(
                f"Recorded decision for {event.event_id} was made at {recorded_time}, "
                f"but the event decides at {iso(event.decision_time_ms)}"
            )
        intent = TradeIntent.from_dict(row)
        for value in (intent.entry, intent.stop, intent.take_profit):
            if value is not None and not math.isfinite(value):
                raise ValueError(f"Recorded decision for {event.event_id} has a non-finite price")
        return intent
