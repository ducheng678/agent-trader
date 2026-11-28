"""Candle and funding tape plus the point-in-time view handed to decision sources.

Time convention (all timestamps are UTC epoch milliseconds):

* A candle covers ``[open_time, close_time)`` where ``close_time = open_time + interval``.
  It is *visible* at decision time ``D`` only once it has closed: ``close_time <= D``.
  A bar that is still forming at ``D`` is not visible at all (its high, low and close
  are future information).
* A funding print is visible when ``time <= D``.

The view is built from a copy of the visible prefix of the tape. It never holds a
reference to later data, and any request that names a timestamp after ``D`` raises
:class:`LookAheadError`, so a decision source cannot read the outcome even by accident.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

INTERVAL_MS = {
    "1m": 60_000,
    "3m": 180_000,
    "5m": 300_000,
    "15m": 900_000,
    "30m": 1_800_000,
    "1h": 3_600_000,
}


class LookAheadError(RuntimeError):
    """A decision source asked for data stamped after its decision time."""


@dataclass(frozen=True)
class Candle:
    open_time: int
    close_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "t": self.open_time,
            "T": self.close_time,
            "o": self.open,
            "h": self.high,
            "l": self.low,
            "c": self.close,
            "v": self.volume,
        }


@dataclass(frozen=True)
class FundingRate:
    time: int
    rate: float
    """Hourly funding rate as a fraction (Hyperliquid ``fundingRate``). Longs pay when positive."""


def _f(value: Any) -> float:
    return float(value)


def parse_candle(raw: Mapping[str, Any], interval_ms: int) -> Candle:
    open_time = int(raw.get("t", raw.get("open_time", 0)))
    raw_close = raw.get("T", raw.get("close_time"))
    close_time = open_time + interval_ms
    # Hyperliquid reports T as the last millisecond of the bar (t + interval - 1);
    # an exclusive end (t + interval) is accepted too. Both normalise to the
    # exclusive end so visibility is exact. Any other close time means the bar
    # is not of this tape's interval (e.g. a 1h bar in a 5m tape), and
    # rewriting it would make an hour of future prices visible after five
    # minutes, so it is rejected.
    if raw_close is not None and int(raw_close) not in (close_time, close_time - 1):
        raise ValueError(
            f"Candle at {open_time} closes at {int(raw_close)}, expected {close_time} or {close_time - 1} "
            f"for a {interval_ms} ms interval"
        )
    candle = Candle(
        open_time=open_time,
        close_time=close_time,
        open=_f(raw.get("o", raw.get("open"))),
        high=_f(raw.get("h", raw.get("high"))),
        low=_f(raw.get("l", raw.get("low"))),
        close=_f(raw.get("c", raw.get("close"))),
        volume=_f(raw.get("v", raw.get("volume", 0.0)) or 0.0),
    )
    if not (candle.low <= min(candle.open, candle.close) and candle.high >= max(candle.open, candle.close)):
        raise ValueError(f"Candle at {open_time} has inconsistent OHLC values")
    return candle


def parse_funding(raw: Mapping[str, Any]) -> FundingRate:
    return FundingRate(time=int(raw["time"]), rate=_f(raw.get("rate", raw.get("fundingRate"))))


class Tape:
    """Historical OHLCV candles and funding prints for one or more symbols."""

    def __init__(
        self,
        interval: str,
        candles: Mapping[str, Sequence[Candle]],
        funding: Optional[Mapping[str, Sequence[FundingRate]]] = None,
        source: str = "",
    ):
        if interval not in INTERVAL_MS:
            raise ValueError(f"Unsupported interval {interval!r}; expected one of {sorted(INTERVAL_MS)}")
        self.interval = interval
        self.interval_ms = INTERVAL_MS[interval]
        self.source = source
        self._candles: dict[str, tuple[Candle, ...]] = {}
        self._close_times: dict[str, list[int]] = {}
        self._open_times: dict[str, list[int]] = {}
        for symbol, rows in candles.items():
            ordered = tuple(sorted(rows, key=lambda c: c.open_time))
            for prev, cur in zip(ordered, ordered[1:]):
                if cur.open_time <= prev.open_time:
                    raise ValueError(f"Duplicate candle for {symbol} at {cur.open_time}")
            key = symbol.upper()
            self._candles[key] = ordered
            self._close_times[key] = [c.close_time for c in ordered]
            self._open_times[key] = [c.open_time for c in ordered]
        self._funding: dict[str, tuple[FundingRate, ...]] = {}
        self._funding_times: dict[str, list[int]] = {}
        for symbol, prints in (funding or {}).items():
            ordered_f = tuple(sorted(prints, key=lambda f: f.time))
            self._funding[symbol.upper()] = ordered_f
            self._funding_times[symbol.upper()] = [f.time for f in ordered_f]

    # ---- loading ---------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Mapping[str, Any], source: str = "") -> "Tape":
        interval = str(data.get("interval", "") or "")
        if interval not in INTERVAL_MS:
            raise ValueError(f"Tape interval {interval!r} is not supported")
        interval_ms = INTERVAL_MS[interval]
        raw_candles = data.get("candles") or {}
        raw_funding = data.get("funding") or {}
        if isinstance(raw_candles, list):  # single-symbol shorthand
            symbol = str(data.get("symbol", "") or "")
            if not symbol:
                raise ValueError("Single-symbol tape needs a 'symbol' field")
            raw_candles = {symbol: raw_candles}
            raw_funding = {symbol: raw_funding} if isinstance(raw_funding, list) else raw_funding
        candles = {sym: [parse_candle(row, interval_ms) for row in rows] for sym, rows in raw_candles.items()}
        funding = {sym: [parse_funding(row) for row in rows] for sym, rows in raw_funding.items()}
        return cls(interval, candles, funding, source=source)

    @classmethod
    def load(cls, path: str | Path) -> "Tape":
        target = Path(path)
        return cls.from_dict(json.loads(target.read_text(encoding="utf-8")), source=str(target))

    @classmethod
    def load_many(cls, paths: Iterable[str | Path]) -> "Tape":
        tapes = [cls.load(p) for p in paths]
        if not tapes:
            raise ValueError("No tape files given")
        interval = tapes[0].interval
        candles: dict[str, list[Candle]] = {}
        funding: dict[str, list[FundingRate]] = {}
        for tape in tapes:
            if tape.interval != interval:
                raise ValueError("All tape files must share one interval")
            for sym in tape.symbols():
                candles.setdefault(sym, []).extend(tape._candles[sym])
                funding.setdefault(sym, []).extend(tape._funding.get(sym, ()))
        dedup = {sym: list({c.open_time: c for c in rows}.values()) for sym, rows in candles.items()}
        dedup_f = {sym: list({f.time: f for f in rows}.values()) for sym, rows in funding.items()}
        return cls(interval, dedup, dedup_f, source=",".join(t.source for t in tapes))

    # ---- full access (simulator only) -------------------------------------
    def symbols(self) -> list[str]:
        return sorted(self._candles)

    def candles(self, symbol: str) -> tuple[Candle, ...]:
        return self._candles.get(symbol.upper(), ())

    def funding(self, symbol: str) -> tuple[FundingRate, ...]:
        return self._funding.get(symbol.upper(), ())

    def first_bar_opening_at_or_after(self, symbol: str, ts: int) -> Optional[int]:
        """Index of the first candle whose open time is >= ``ts`` (the next bar open)."""
        opens = self._open_times.get(symbol.upper(), [])
        idx = bisect.bisect_left(opens, ts)
        return idx if idx < len(opens) else None

    def last_close_at_or_before(self, symbol: str, ts: int) -> Optional[float]:
        closes = self._close_times.get(symbol.upper(), [])
        idx = bisect.bisect_right(closes, ts) - 1
        if idx < 0:
            return None
        return self._candles[symbol.upper()][idx].close

    def span(self) -> tuple[int, int]:
        starts = [rows[0].open_time for rows in self._candles.values() if rows]
        ends = [rows[-1].close_time for rows in self._candles.values() if rows]
        return (min(starts), max(ends)) if starts else (0, 0)

    def view(self, decision_time_ms: int) -> "PointInTimeView":
        visible_candles: dict[str, tuple[Candle, ...]] = {}
        for sym, rows in self._candles.items():
            cut = bisect.bisect_right(self._close_times[sym], decision_time_ms)
            visible_candles[sym] = rows[:cut]
        visible_funding: dict[str, tuple[FundingRate, ...]] = {}
        for sym, prints in self._funding.items():
            cut = bisect.bisect_right(self._funding_times[sym], decision_time_ms)
            visible_funding[sym] = prints[:cut]
        return PointInTimeView(decision_time_ms, self.interval, visible_candles, visible_funding)


class PointInTimeView:
    """Read-only window on the tape as it stood at ``decision_time_ms``.

    Built from copies of the visible prefix only. Requests that reach past the
    decision time raise :class:`LookAheadError` instead of silently truncating,
    so a source that tries to peek fails loudly in tests.
    """

    __slots__ = ("_candles", "_funding", "decision_time_ms", "interval")

    def __init__(
        self,
        decision_time_ms: int,
        interval: str,
        candles: Mapping[str, tuple[Candle, ...]],
        funding: Mapping[str, tuple[FundingRate, ...]],
    ):
        self.decision_time_ms = int(decision_time_ms)
        self.interval = interval
        self._candles = dict(candles)
        self._funding = dict(funding)

    def _guard(self, ts: Optional[int], what: str) -> int:
        if ts is None:
            return self.decision_time_ms
        if int(ts) > self.decision_time_ms:
            raise LookAheadError(
                f"{what} requested data up to {int(ts)} but the decision time is {self.decision_time_ms}"
            )
        return int(ts)

    def symbols(self) -> list[str]:
        return sorted(self._candles)

    def candles(self, symbol: str, start_ms: Optional[int] = None, end_ms: Optional[int] = None) -> tuple[Candle, ...]:
        """Closed candles with ``start_ms <= open_time`` and ``close_time <= end_ms``."""
        end = self._guard(end_ms, "candles")
        if start_ms is not None:
            self._guard(start_ms, "candles")
        rows = self._candles.get(symbol.upper(), ())
        return tuple(c for c in rows if c.close_time <= end and (start_ms is None or c.open_time >= start_ms))

    def last_candles(self, symbol: str, count: int) -> tuple[Candle, ...]:
        rows = self._candles.get(symbol.upper(), ())
        return rows[-count:] if count > 0 else ()

    def last_close(self, symbol: str, at_ms: Optional[int] = None) -> Optional[float]:
        at = self._guard(at_ms, "last_close")
        rows = [c for c in self._candles.get(symbol.upper(), ()) if c.close_time <= at]
        return rows[-1].close if rows else None

    def funding(self, symbol: str, end_ms: Optional[int] = None) -> tuple[FundingRate, ...]:
        end = self._guard(end_ms, "funding")
        return tuple(f for f in self._funding.get(symbol.upper(), ()) if f.time <= end)

    def __getattr__(self, name: str) -> Any:  # pragma: no cover - defensive message only
        raise AttributeError(f"PointInTimeView has no attribute {name!r}; it exposes only data up to the decision time")
