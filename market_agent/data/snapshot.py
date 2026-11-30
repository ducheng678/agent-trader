"""Sourced, staleness-checked, cross-validated market snapshot (AGT-02).

``MarketSnapshotBuilder`` reads one symbol from the Hyperliquid REST reader
(``market_agent.exchange.HyperliquidRestReader``) and returns a
:class:`MarketSnapshot` in which every value carries the endpoint it came from
(``data_source``) and the time it describes (``as_of``). Indicators are
computed in code with the functions ``market_agent.charting`` already uses for
its chart summaries, so the numbers the workflow sees match the ones the chart
path computes.

Rules enforced here, not in a prompt:

* **staleness**: a value older than its field's limit (or stamped in the
  future beyond the skew allowance) is dropped and listed in
  ``stale_fields``;
* **cross-validation**: the mark price is compared with every second price
  value (the l2-book mid, the ``allMids`` mid, the asset context's ``midPx``
  and any injected secondary source). Disagreement beyond
  ``conflict_threshold_bps`` marks the snapshot ``conflict``; a conflicted
  snapshot carries no price level and the risk gate refuses to trade from it.
  ``agreed`` needs an *independent* source: a value from the same call as the
  mark (``midPx`` rides in the same ``metaAndAssetCtxs`` response) can raise a
  conflict but never confirm the mark. ``cross_check_sources`` records which
  independent sources agreed;
* **reader failures** are recorded as missing fields, never as zeros.

``snapshot_from_context`` applies the same rules to a snapshot that arrives
with the request (``WorkflowRequest.trade_symbol_context``), which is how the
offline evaluation suites and the agent runtime supply market data.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Protocol

from market_agent.charting import _build_chart_summary_record, _candle_timestamp_ms, _sorted_candles

SNAPSHOT_FORMAT = "market-snapshot-v1"
# Hard bound of one context claim (``workflow_context_summary.ClaimText``).
# The snapshot is split into several bounded records instead of truncated.
CLAIM_LIMIT = 512
PRICE_FIELDS = ("mark_price", "mid_price", "book_mid_price", "all_mids_price", "oracle_price")
SECONDARY_PRICE_FIELDS = ("book_mid_price", "all_mids_price", "mid_price")
TREND_VALUES = frozenset({"up", "down", "flat", "unknown"})
REQUEST_SOURCE = "request.trade_symbol_context"
_TIMESTAMP_KEYS = ("observed_at", "as_of", "timestamp", "time")
# Request-supplied fields the snapshot accepts, with their canonical names.
_CONTEXT_FIELDS: tuple[tuple[str, str], ...] = (
    ("mark_price", "mark_price"), ("current_price", "mark_price"),
    ("mid_price", "mid_price"), ("book_mid_price", "book_mid_price"), ("all_mids_price", "all_mids_price"),
    ("oracle_price", "oracle_price"), ("funding_rate", "funding_rate"),
    ("funding_rate_last", "funding_rate_last"), ("open_interest", "open_interest"),
    ("open_interest_usd", "open_interest_usd"), ("atr_pct", "atr_pct"),
    ("trend_1h", "trend_1h"), ("trend_4h", "trend_4h"),
    ("change_1h_window_pct", "change_1h_window_pct"), ("change_4h_window_pct", "change_4h_window_pct"),
    ("high_1h_window", "high_1h_window"), ("low_1h_window", "low_1h_window"),
    ("range_position_1h_pct", "range_position_1h_pct"), ("move_since_event_pct", "move_since_event_pct"),
)

SnapshotStatus = Literal["ok", "degraded", "conflict", "unavailable"]
CrossCheck = Literal["agreed", "conflict", "unavailable"]


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or value is None or value == "":
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_epoch(value: object) -> float | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed.timestamp()


@dataclass(frozen=True, slots=True)
class SnapshotPolicy:
    """Freshness limits (seconds) per value family and the cross-check threshold."""

    price_max_age_seconds: float = 120.0
    funding_max_age_seconds: float = 2 * 3600.0
    candle_1h_max_age_seconds: float = 2 * 3600.0
    candle_4h_max_age_seconds: float = 8 * 3600.0
    max_future_skew_seconds: float = 60.0
    conflict_threshold_bps: float = 50.0
    trend_flat_threshold_pct: float = 0.1
    candles_1h: int = 24
    candles_4h: int = 30

    def __post_init__(self) -> None:
        for name in ("price_max_age_seconds", "funding_max_age_seconds", "candle_1h_max_age_seconds",
                     "candle_4h_max_age_seconds", "conflict_threshold_bps"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
        if not math.isfinite(self.max_future_skew_seconds) or self.max_future_skew_seconds < 0:
            raise ValueError("max_future_skew_seconds must be finite and non-negative")
        if self.candles_1h < 2 or self.candles_4h < 2:
            raise ValueError("candle windows need at least two bars")

    def max_age_for(self, name: str) -> float:
        if name.startswith("funding_rate_last"):
            return self.funding_max_age_seconds
        if "_4h" in name:
            return self.candle_4h_max_age_seconds
        if "_1h" in name or name == "atr_pct":
            return self.candle_1h_max_age_seconds
        return self.price_max_age_seconds


@dataclass(frozen=True, slots=True)
class SourcedValue:
    """One number (or trend label) with the tool endpoint and time it came from."""

    name: str
    value: float | str
    data_source: str
    as_of: float

    def __post_init__(self) -> None:
        if not self.name or not self.data_source:
            raise ValueError("sourced values require a name and a data source")
        if not math.isfinite(self.as_of):
            raise ValueError("sourced values require a finite as_of")
        if isinstance(self.value, str):
            if self.value not in TREND_VALUES:
                raise ValueError("text values are limited to trend labels")
        elif isinstance(self.value, bool) or not math.isfinite(float(self.value)):
            raise ValueError("numeric values must be finite")

    @property
    def as_of_iso(self) -> str:
        return _iso(self.as_of)


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    symbol: str
    built_at: float
    values: tuple[SourcedValue, ...]
    stale_fields: tuple[str, ...] = ()
    missing_fields: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    cross_check: CrossCheck = "unavailable"
    error: str | None = None
    cross_check_sources: tuple[str, ...] = ()
    """The independent sources (``data_source`` of each second value) that agreed with the mark."""

    def value(self, name: str) -> SourcedValue | None:
        for item in self.values:
            if item.name == name:
                return item
        return None

    @property
    def has_price(self) -> bool:
        return any(self.value(name) is not None for name in PRICE_FIELDS)

    @property
    def status(self) -> SnapshotStatus:
        if self.conflicts:
            return "conflict"
        if self.error is not None or not self.has_price:
            return "unavailable"
        if self.stale_fields or self.missing_fields:
            return "degraded"
        return "ok"

    @property
    def usable_for_decision(self) -> bool:
        """A decision may be priced from this snapshot (``ok`` or ``degraded``)."""

        return self.status in ("ok", "degraded")

    @property
    def price_as_of(self) -> float | None:
        for name in PRICE_FIELDS:
            item = self.value(name)
            if item is not None:
                return item.as_of
        return None

    def freshness_context(self) -> dict[str, Any]:
        """The mapping the risk gate's freshness check reads (``observed_at``/``error``)."""

        if self.error is not None:
            return {"symbol": self.symbol, "error": self.error, "observed_at": _iso(self.built_at)}
        as_of = self.price_as_of
        if as_of is None:
            return {"symbol": self.symbol, "error": "market_price_unavailable", "observed_at": _iso(self.built_at)}
        return {"symbol": self.symbol, "observed_at": _iso(as_of), "status": self.status}

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": SNAPSHOT_FORMAT, "symbol": self.symbol, "built_at": _iso(self.built_at),
            "status": self.status, "cross_check": self.cross_check,
            "cross_check_sources": list(self.cross_check_sources), "error": self.error,
            "values": [{"name": item.name, "value": item.value, "data_source": item.data_source,
                        "as_of": item.as_of_iso} for item in self.values],
            "stale_fields": list(self.stale_fields), "missing_fields": list(self.missing_fields),
            "conflicts": list(self.conflicts),
        }

    def context_records(self, source_id: str = "market-snapshot") -> tuple[tuple[str, dict[str, Any]], ...]:
        """Bounded structured records for the specialists' context.

        The snapshot is split, never truncated: the first record holds the
        status and the price/indicator values (the mark first), later records
        hold the remaining values and the per-value provenance. A conflicted
        snapshot exposes no price level, only the disagreement.
        """

        observed = _iso(self.price_as_of if self.price_as_of is not None else self.built_at)
        base: dict[str, Any] = {"data_kind": "market_snapshot", "format": SNAPSHOT_FORMAT, "symbol": self.symbol,
                "observed_at": observed, "status": self.status, "cross_check": self.cross_check}
        if self.cross_check_sources:
            base["cross_check_sources"] = [source[:64] for source in self.cross_check_sources[:4]]
        if self.error is not None:
            base["error"] = self.error[:120]
        exposed = [item for item in self.values
                   if not (self.status == "conflict" and item.name in PRICE_FIELDS)]
        extras: list[tuple[str, Any]] = [(item.name, item.value) for item in exposed]
        if self.stale_fields:
            extras.append(("stale_fields", list(self.stale_fields)))
        if self.missing_fields:
            extras.append(("missing_fields", list(self.missing_fields)))
        extras.extend((f"conflict_{index}", text[:200]) for index, text in enumerate(self.conflicts))
        records = _pack(source_id, base, extras,
                        lambda index: {"data_kind": "market_snapshot_part", "symbol": self.symbol,
                                       "observed_at": observed, "part": index})
        groups: dict[tuple[str, float], list[str]] = {}
        for item in exposed:
            groups.setdefault((item.data_source, item.as_of), []).append(item.name)
        provenance = [(f"source_{index}", {"data_source": source[:64], "as_of": _iso(as_of), "fields": names})
                      for index, ((source, as_of), names) in enumerate(sorted(groups.items()))]
        if provenance:
            records += _pack(source_id + "-sources",
                             {"data_kind": "market_snapshot_sources", "symbol": self.symbol, "observed_at": observed},
                             provenance,
                             lambda index: {"data_kind": "market_snapshot_sources", "symbol": self.symbol,
                                            "observed_at": observed, "part": index})
        return records


def _render(value: Mapping[str, Any]) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _pack(source_id: str, base: dict[str, Any], items: Sequence[tuple[str, Any]],
          continuation: Callable[[int], dict[str, Any]]) -> tuple[tuple[str, dict[str, Any]], ...]:
    records: list[tuple[str, dict[str, Any]]] = []
    current = dict(base)
    for key, value in items:
        candidate = {**current, key: value}
        if len(_render(candidate)) <= CLAIM_LIMIT:
            current = candidate
            continue
        records.append((source_id if not records else f"{source_id}-{len(records) + 1}", current))
        current = {**continuation(len(records) + 1), key: value}
        if len(_render(current)) > CLAIM_LIMIT:
            raise ValueError(f"snapshot field {key} cannot fit one bounded context record")
    records.append((source_id if not records else f"{source_id}-{len(records) + 1}", current))
    return tuple(records)


def _call_identity(source: str) -> str:
    """The tool call a ``data_source`` names (derivations of one call are one call)."""

    return source.split("(", 1)[0].strip()


def _cross_check(values: Sequence[SourcedValue], threshold_bps: float,
                 primary_name: str = "mark_price") -> tuple[CrossCheck, tuple[str, ...], tuple[str, ...]]:
    """``(status, conflicts, agreeing independent sources)``.

    Every secondary price can raise a conflict, but only one read through a
    different call than the mark counts towards ``agreed``.
    """

    by_name = {item.name: item for item in values}
    primary = by_name.get(primary_name)
    if primary is None or not isinstance(primary.value, float) or primary.value <= 0:
        return "unavailable", (), ()
    conflicts: list[str] = []
    agreed: list[str] = []
    for name in SECONDARY_PRICE_FIELDS:
        secondary = by_name.get(name)
        if secondary is None or not isinstance(secondary.value, float) or secondary.value <= 0:
            continue
        gap_bps = abs(secondary.value / primary.value - 1.0) * 10_000.0
        if gap_bps > threshold_bps:
            conflicts.append(f"{name} {secondary.value:g} ({secondary.data_source}) vs {primary_name} "
                             f"{primary.value:g} ({primary.data_source}): {gap_bps:.1f} bps > {threshold_bps:g} bps")
        elif _call_identity(secondary.data_source) != _call_identity(primary.data_source):
            agreed.append(secondary.data_source)
    if conflicts:
        return "conflict", tuple(conflicts), ()
    sources = tuple(dict.fromkeys(agreed))
    return ("agreed" if sources else "unavailable"), (), sources


def _enforce_freshness(values: Sequence[SourcedValue], now: float, policy: SnapshotPolicy,
                       max_age: Callable[[str], float]) -> tuple[tuple[SourcedValue, ...], tuple[str, ...]]:
    fresh: list[SourcedValue] = []
    stale: list[str] = []
    for item in values:
        age = now - item.as_of
        if age > max_age(item.name) or age < -policy.max_future_skew_seconds:
            stale.append(item.name)
        else:
            fresh.append(item)
    return tuple(fresh), tuple(stale)


def _trend(change_pct: float | None, flat_threshold_pct: float) -> str:
    # Same labelling as ``cross_asset.trend_fetcher._direction_from_change_pct``.
    if change_pct is None:
        return "unknown"
    if change_pct > flat_threshold_pct:
        return "up"
    if change_pct < -flat_threshold_pct:
        return "down"
    return "flat"


class MarketDataReader(Protocol):
    """The read-only subset of ``HyperliquidRestReader`` the builder uses."""

    def get_mid_price(self, symbol: str) -> float | None: ...
    def get_market_asset_context(self, symbol: str) -> dict[str, Any]: ...
    def get_candles_snapshot(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> list[dict]: ...
    def get_funding_history(self, symbol: str, start_ms: int, end_ms: int) -> list[dict]: ...
    def get_l2_book_snapshot(self, symbol: str) -> dict: ...


SecondarySource = Callable[[str, float], "SourcedValue | None"]
_INTERVAL_SECONDS = {"1h": 3600.0, "4h": 4 * 3600.0}


class MarketSnapshotBuilder:
    """Build a :class:`MarketSnapshot` for one symbol at the clock's current time."""

    def __init__(self, reader: MarketDataReader, *, clock: Callable[[], float] = time.time,
                 policy: SnapshotPolicy | None = None,
                 secondary_sources: Sequence[SecondarySource] = ()) -> None:
        self._reader = reader
        self._clock = clock
        self._policy = policy or SnapshotPolicy()
        self._secondary = tuple(secondary_sources)

    def build(self, symbol: str) -> MarketSnapshot:
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("market snapshots require a symbol")
        symbol = symbol.strip()
        now = float(self._clock())
        values: list[SourcedValue] = []
        missing: list[str] = []
        values.extend(self._asset_context(symbol, now, missing))
        values.extend(self._mids(symbol, now, missing))
        values.extend(self._candles(symbol, now, values, missing))
        values.extend(self._funding_history(symbol, now, missing))
        for source in self._secondary:
            try:
                extra = source(symbol, now)
            except Exception:
                extra = None
            if isinstance(extra, SourcedValue) and extra.name not in {item.name for item in values}:
                values.append(extra)
        fresh, stale = _enforce_freshness(values, now, self._policy, self._policy.max_age_for)
        cross_check, conflicts, agreed = _cross_check(fresh, self._policy.conflict_threshold_bps)
        return MarketSnapshot(symbol=symbol, built_at=now, values=fresh, stale_fields=stale,
                              missing_fields=tuple(dict.fromkeys(missing)), conflicts=conflicts,
                              cross_check=cross_check, cross_check_sources=agreed)

    @staticmethod
    def _call(function: Callable[..., Any], *args: Any) -> Any:
        try:
            return function(*args)
        except Exception:
            return None

    def _asset_context(self, symbol: str, now: float, missing: list[str]) -> list[SourcedValue]:
        source = "hyperliquid.metaAndAssetCtxs"
        context = self._call(self._reader.get_market_asset_context, symbol)
        context = context if isinstance(context, Mapping) else {}
        values: list[SourcedValue] = []
        for key, name in (("markPx", "mark_price"), ("midPx", "mid_price"), ("oraclePx", "oracle_price"),
                          ("funding", "funding_rate"), ("openInterest", "open_interest")):
            number = _finite(context.get(key))
            if number is None or (name != "funding_rate" and number <= 0):
                missing.append(name)
                continue
            values.append(SourcedValue(name, number, source, now))
        by_name = {item.name: item for item in values}
        if "open_interest" in by_name and "mark_price" in by_name:
            usd = float(by_name["open_interest"].value) * float(by_name["mark_price"].value)
            values.append(SourcedValue("open_interest_usd", round(usd, 2), source + "(derived: open_interest*mark)", now))
        return values

    def _mids(self, symbol: str, now: float, missing: list[str]) -> list[SourcedValue]:
        values: list[SourcedValue] = []
        mid = _finite(self._call(self._reader.get_mid_price, symbol))
        if mid is not None and mid > 0:
            values.append(SourcedValue("all_mids_price", mid, "hyperliquid.allMids", now))
        else:
            missing.append("all_mids_price")
        book = self._call(self._reader.get_l2_book_snapshot, symbol)
        book_mid = None
        book_as_of = now
        if isinstance(book, Mapping):
            levels = book.get("levels")
            try:
                bid = _finite(levels[0][0]["px"])  # type: ignore[index]
                ask = _finite(levels[1][0]["px"])  # type: ignore[index]
            except (TypeError, IndexError, KeyError):
                bid = ask = None
            if bid is not None and ask is not None and 0 < bid <= ask:
                book_mid = (bid + ask) / 2.0
            stamp = _finite(book.get("time"))
            if stamp is not None and stamp > 0:
                book_as_of = stamp / 1000.0
        if book_mid is not None:
            values.append(SourcedValue("book_mid_price", book_mid, "hyperliquid.l2Book", book_as_of))
        else:
            missing.append("book_mid_price")
        return values

    def _candles(self, symbol: str, now: float, current: Sequence[SourcedValue],
                 missing: list[str]) -> list[SourcedValue]:
        mark = next((float(item.value) for item in current if item.name == "mark_price"), None)
        values: list[SourcedValue] = []
        end_ms = int(now * 1000)
        for interval, count in (("1h", self._policy.candles_1h), ("4h", self._policy.candles_4h)):
            seconds = _INTERVAL_SECONDS[interval]
            start_ms = end_ms - int(count * seconds * 1000)
            raw = self._call(self._reader.get_candles_snapshot, symbol, interval, start_ms, end_ms)
            candles = _sorted_candles(list(raw or [])) if isinstance(raw, list) else []
            if len(candles) < 2:
                missing.extend((f"trend_{interval}", f"change_{interval}_window_pct"))
                if interval == "1h":
                    missing.append("atr_pct")
                continue
            last_open_ms = _candle_timestamp_ms(candles[-1])
            as_of = min(now, last_open_ms / 1000.0 + seconds) if last_open_ms > 0 else now
            source = f"hyperliquid.candleSnapshot.{interval}(market_agent.charting)"
            summary = _build_chart_summary_record(candles=candles, timeframe=interval,
                                                  window_hours=count * seconds / 3600.0, current_price=mark)
            change = _finite(summary.get("window_change_pct"))
            values.append(SourcedValue(f"trend_{interval}", _trend(change, self._policy.trend_flat_threshold_pct),
                                       source, as_of))
            if change is not None:
                values.append(SourcedValue(f"change_{interval}_window_pct", round(change, 4), source, as_of))
            for key, name in (("window_high", f"high_{interval}_window"), ("window_low", f"low_{interval}_window")):
                number = _finite(summary.get(key))
                if number is not None and number > 0:
                    values.append(SourcedValue(name, number, source, as_of))
            if interval == "1h":
                atr = _finite(summary.get("avg_candle_range_pct"))
                if atr is not None and atr > 0:
                    # ``charting``'s average candle range ((high-low)/close) is the ATR% proxy.
                    values.append(SourcedValue("atr_pct", round(atr, 4), source, as_of))
                else:
                    missing.append("atr_pct")
                position = _finite(summary.get("range_position_pct")) if mark is not None else None
                if position is not None:
                    values.append(SourcedValue("range_position_1h_pct", round(position, 2), source, as_of))
        return values

    def _funding_history(self, symbol: str, now: float, missing: list[str]) -> list[SourcedValue]:
        end_ms = int(now * 1000)
        start_ms = end_ms - int(self._policy.funding_max_age_seconds * 4 * 1000)
        raw = self._call(self._reader.get_funding_history, symbol, start_ms, end_ms)
        rows = [row for row in (raw or []) if isinstance(row, Mapping)] if isinstance(raw, list) else []
        dated = [(stamp, rate) for row in rows
                 if (stamp := _finite(row.get("time"))) is not None and (rate := _finite(row.get("fundingRate"))) is not None]
        if not dated:
            missing.append("funding_rate_last")
            return []
        stamp, rate = max(dated)
        return [SourcedValue("funding_rate_last", rate, "hyperliquid.fundingHistory", stamp / 1000.0)]


def snapshot_from_context(context: Mapping[str, Any] | None, *, symbol: str | None, now: float,
                          max_age_seconds: float, policy: SnapshotPolicy | None = None) -> MarketSnapshot:
    """Apply the snapshot rules to a market context supplied with the request.

    Every value inherits the context's single timestamp and source; a missing
    or unparseable timestamp, or one older than ``max_age_seconds``, drops all
    values (staleness is decided here, not by the model).
    """

    policy = policy or SnapshotPolicy()
    if not math.isfinite(max_age_seconds) or max_age_seconds <= 0:
        raise ValueError("max_age_seconds must be positive")
    resolved = str((context or {}).get("symbol") or (context or {}).get("execution_symbol") or symbol or "unknown")[:64]
    if context is None:
        return MarketSnapshot(resolved, now, (), error="market_data_missing")
    if context.get("error") is not None:
        return MarketSnapshot(resolved, now, (), error=str(context.get("error"))[:120] or "market_data_unavailable")
    source = str(context.get("data_source") or context.get("source") or REQUEST_SOURCE)[:64]
    as_of = None
    for key in _TIMESTAMP_KEYS:
        if key in context:
            as_of = _parse_epoch(context.get(key))
            break  # the first timestamp present is authoritative, as in the risk gate
    values: list[SourcedValue] = []
    seen: set[str] = set()
    for key, name in _CONTEXT_FIELDS:
        if name in seen or key not in context:
            continue
        raw = context.get(key)
        if name.startswith("trend_"):
            if isinstance(raw, str) and raw in TREND_VALUES:
                seen.add(name)
                values.append(SourcedValue(name, raw, source, as_of if as_of is not None else now))
            continue
        number = _finite(raw)
        if number is None or (name in PRICE_FIELDS and number <= 0):
            continue
        seen.add(name)
        values.append(SourcedValue(name, number, source, as_of if as_of is not None else now))
    if as_of is None:
        return MarketSnapshot(resolved, now, (), stale_fields=tuple(item.name for item in values),
                              error="market_data_timestamp_missing")
    fresh, stale = _enforce_freshness(values, now, policy, lambda _name: max_age_seconds)
    cross_check, conflicts, agreed = _cross_check(fresh, policy.conflict_threshold_bps)
    return MarketSnapshot(resolved, now, fresh, stale_fields=stale, conflicts=conflicts, cross_check=cross_check,
                          cross_check_sources=agreed)
