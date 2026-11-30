"""Build a governed ``WorkflowRequest`` from the live loop's context.

The live loop hands the bridge a :class:`LiveContext`: the trigger event, the
recent events and event tape, the symbol, the market snapshot fields it used
(``trade_symbol_context``), whether a position was open, and the trace id it
bound.

Freshness (review M1): the snapshot is stamped with ``observed_at`` = the
time the loop actually *fetched* the market data (``context_fetched_at``),
never the decision or capture time, unless it already carries a timestamp.
Without a fetch time it stays untimestamped and the governed risk gate
refuses it. On the live governed/shadow path the AGT-02 Hyperliquid snapshot
(:func:`snapshot_trade_context`) replaces the loop's price fields with
sourced values and their real ``as_of``.

Open position (review H2): :func:`governed_trade_context` puts the live
position's side and size in ``trade_symbol_context["symbol_position"]``,
which the Action Guardian reversal veto and the approval reversal check
read. A live position whose side is unknown refuses the request.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional

from market_agent.workflow_contracts import WorkflowRequest
from market_agent.workflow_risk_gate import DEFAULT_MAX_MARKET_DATA_AGE_SECONDS, MARKET_DATA_TIMESTAMP_KEYS

MAX_EVENT_TAPE = 200
MAX_RECENT_EVENTS = 50
_MAX_TEXT = 4000
_MAX_ID = 256


@dataclass
class LiveContext:
    """Everything the live loop knew when the legacy engine decided."""

    trace_id: str
    reason: str
    symbol: str = ""
    trigger_event: Optional[Mapping[str, Any]] = None
    recent_events: List[Mapping[str, Any]] = field(default_factory=list)
    event_tape: List[Mapping[str, Any]] = field(default_factory=list)
    trade_symbol_context: Optional[Mapping[str, Any]] = None
    user_query: str = ""
    has_live_position: bool = False
    captured_at: float = 0.0
    # When the loop fetched the market data in ``trade_symbol_context``
    # (epoch seconds); ``None`` when unknown (the request is then untimestamped).
    context_fetched_at: Optional[float] = None
    # The live position of ``symbol`` ({"side", "size"}) when the loop knew it.
    position: Optional[Mapping[str, Any]] = None
    legacy_playbook: Any = None
    legacy_outcome: str = ""
    legacy_latency_ms: Optional[float] = None
    legacy_cost_usd: Optional[float] = None
    mark_price: Optional[float] = None


def _json_safe(value: Any, depth: int = 0) -> Any:
    """Strict-JSON copy: finite numbers, string keys, no private (``_``) keys, bounded depth."""
    if depth > 12:
        return None
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {
            str(key): _json_safe(item, depth + 1)
            for key, item in value.items()
            if not str(key).startswith("_")
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item, depth + 1) for item in value]
    return str(value)


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).isoformat()


def stamped_snapshot(context: Optional[Mapping[str, Any]], fetched_at: Optional[float]) -> Optional[Dict[str, Any]]:
    """The snapshot with ``observed_at`` set to the time its data was fetched, unless it has a timestamp.

    ``fetched_at`` must be when the market data was read, not the decision
    time: stamping a context with "now" makes every freshness check pass.
    Without a fetch time the snapshot stays untimestamped (the governed risk
    gate then refuses it as stale).
    """
    if not isinstance(context, Mapping):
        return None
    snapshot = _json_safe(dict(context))
    if not any(key in snapshot for key in MARKET_DATA_TIMESTAMP_KEYS) and fetched_at is not None and fetched_at > 0:
        snapshot["observed_at"] = _iso(fetched_at)
    return snapshot


POSITION_SIDES = ("long", "short", "flat")


def position_side(position: Optional[Mapping[str, Any]]) -> str:
    """``long``/``short``/``flat`` for a position snapshot, or "" when its side is unknown."""
    if not isinstance(position, Mapping):
        return ""
    side = str(position.get("side", "") or "").strip().lower()
    try:
        size = abs(float(position.get("size", 0.0) or 0.0))
    except (TypeError, ValueError):
        return ""
    if not math.isfinite(size):
        return ""
    if size == 0.0:
        return "flat" if side in POSITION_SIDES or not side else ""
    return side if side in ("long", "short") else ""


def position_from_all_positions(all_positions: Any, symbol: str) -> Optional[Dict[str, Any]]:
    """``{"symbol", "side", "size"}`` of ``symbol`` in a reader ``get_all_positions()`` result.

    Flat when the symbol has no entry; ``None`` (unknown) when the result is
    malformed or the symbol's entry has no readable side.
    """
    wanted = str(symbol or "").strip().upper()
    if not isinstance(all_positions, Mapping) or not isinstance(all_positions.get("positions"), (list, tuple)):
        return None
    for item in all_positions.get("positions") or []:
        if not isinstance(item, Mapping) or str(item.get("symbol", "") or "").strip().upper() != wanted:
            continue
        side = position_side(item)
        if not side:
            return None
        return {"symbol": wanted, "side": side, "size": abs(float(item.get("size", 0.0) or 0.0))}
    return {"symbol": wanted, "side": "flat", "size": 0.0}


def governed_trade_context(
    context: Optional[Mapping[str, Any]],
    *,
    position: Optional[Mapping[str, Any]],
    has_live_position: bool,
) -> tuple[Optional[Dict[str, Any]], str, bool]:
    """``(context, refusal, has_live_position)`` with the live position where the governed checks read it.

    The Action Guardian reversal veto and the approval
    ``reversal_of_open_position`` check read
    ``trade_symbol_context["symbol_position"]["side"]``. Any position the
    context already carries is replaced by ``position`` (the loop's live
    one). Fails closed: a live position whose side is unknown gives the
    refusal ``open_position_side_unknown``. ``position=None`` means the loop
    had no position to report: flat when ``has_live_position`` is false,
    unknown otherwise.
    """
    if not isinstance(context, Mapping):
        return None, "", bool(has_live_position)
    result = dict(context)
    result.pop("symbol_position", None)
    if position is None:
        if has_live_position:
            return result, "open_position_side_unknown", True
        result["symbol_position"] = {"side": "flat", "size": 0.0}
        return result, "", False
    side = position_side(position)
    if not side:
        return result, "open_position_side_unknown", True
    size = abs(float(position.get("size", 0.0) or 0.0))
    result["symbol_position"] = {"side": side, "size": size}
    return result, "", side in ("long", "short")


_SNAPSHOT_CONTEXT_KEYS = (
    "mark_price", "current_price", "mid_price", "book_mid_price", "all_mids_price", "oracle_price",
    "funding_rate", "funding_rate_last", "open_interest", "open_interest_usd", "atr_pct", "trend_1h", "trend_4h",
    "change_1h_window_pct", "change_4h_window_pct", "high_1h_window", "low_1h_window", "range_position_1h_pct",
    "data_source", "source", "error",
)


def snapshot_trade_context(
    context: Optional[Mapping[str, Any]],
    snapshot: Any,
    *,
    max_age_seconds: float = DEFAULT_MAX_MARKET_DATA_AGE_SECONDS,
) -> tuple[Optional[Dict[str, Any]], str, tuple[str, ...]]:
    """``(context, refusal, data_snapshot_ids)``: the live context priced from an AGT-02 ``MarketSnapshot``.

    The loop's own price fields and timestamps are dropped; the snapshot's
    sourced values whose ``as_of`` lies within ``max_age_seconds`` of the
    price's ``as_of`` are copied in, and ``observed_at`` is the OLDEST of
    those ``as_of`` values (the real age of the data, never "now"). A
    snapshot that is not usable for a decision (conflict, unavailable)
    gives the refusal ``market_snapshot_<status>``.
    """
    base = dict(context or {}) if isinstance(context, Mapping) else {}
    try:
        status = str(snapshot.status)
        usable = bool(snapshot.usable_for_decision)
        price_as_of = snapshot.price_as_of
        record = snapshot.to_dict()
        values = tuple(snapshot.values)
    except Exception:
        return base or None, "market_snapshot_invalid", ()
    snapshot_id = "market-snapshot:" + hashlib.sha256(
        json.dumps(record, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:24]
    if not usable or price_as_of is None:
        return base or None, f"market_snapshot_{status}", (snapshot_id,)
    for key in (*_SNAPSHOT_CONTEXT_KEYS, *MARKET_DATA_TIMESTAMP_KEYS):
        base.pop(key, None)
    oldest = float(price_as_of)
    for item in values:
        as_of = float(item.as_of)
        if abs(as_of - float(price_as_of)) > max_age_seconds:
            continue
        base[item.name] = item.value
        oldest = min(oldest, as_of)
    mark = next((base.get(name) for name in ("mark_price", "mid_price", "all_mids_price", "book_mid_price")
                 if base.get(name) is not None), None)
    if mark is not None:
        base["current_price"] = mark
    base["data_source"] = "hyperliquid.market_snapshot"
    base["market_snapshot_status"] = status
    base["market_snapshot_id"] = snapshot_id
    base["observed_at"] = _iso(oldest)
    return base, "", (snapshot_id,)


def context_snapshot_id(context: Optional[Mapping[str, Any]]) -> str:
    """Content id of a request's ``trade_symbol_context`` (the data the decision was made on)."""
    payload = json.dumps(_json_safe(dict(context or {})), sort_keys=True, default=str).encode("utf-8")
    return "trade-symbol-context:" + hashlib.sha256(payload).hexdigest()[:24]


def _short(value: str, fallback: str) -> str:
    text = " ".join(str(value or "").split())[:_MAX_ID]
    return text or fallback


def workflow_id_for(context: LiveContext, sequence: int = 0) -> str:
    digest = hashlib.sha256(
        json.dumps([context.trace_id, context.reason, context.captured_at, sequence], default=str).encode("utf-8")
    ).hexdigest()[:16]
    return f"shadow-{digest}"


def prepare_trade_context(
    context: LiveContext,
    *,
    snapshot: Any = None,
    max_age_seconds: float = DEFAULT_MAX_MARKET_DATA_AGE_SECONDS,
) -> tuple[Optional[Dict[str, Any]], str, bool, tuple[str, ...]]:
    """The governed ``trade_symbol_context`` for a live context, shared by the governed engine and the shadow.

    Returns ``(context, refusal, has_live_position, data_snapshot_ids)``.
    The market data is priced from ``snapshot`` (an AGT-02
    ``MarketSnapshot``) when given, else stamped with the loop's fetch time;
    the live position is put where the governed checks read it.
    """
    raw = context.trade_symbol_context
    snapshot_ids: tuple[str, ...] = ()
    refusal = ""
    if snapshot is not None:
        priced, refusal, snapshot_ids = snapshot_trade_context(raw, snapshot, max_age_seconds=max_age_seconds)
        stamped = stamped_snapshot(priced, None)
    else:
        stamped = stamped_snapshot(raw, context.context_fetched_at)
    trade_context, position_refusal, live = governed_trade_context(
        stamped, position=context.position, has_live_position=context.has_live_position,
    )
    if trade_context is not None and not snapshot_ids:
        snapshot_ids = (context_snapshot_id(trade_context),)
    return trade_context, refusal or position_refusal, live, snapshot_ids


def build_workflow_request(
    context: LiveContext,
    *,
    workflow_id: str,
    trade_symbol_context: Optional[Mapping[str, Any]] = None,
    has_live_position: Optional[bool] = None,
) -> WorkflowRequest:
    """A validated governed request for the same live context (raises on an invalid context).

    ``trade_symbol_context`` / ``has_live_position`` are the values
    :func:`prepare_trade_context` produced; without them the context is
    prepared here (fetch-time stamp, live position).
    """
    if trade_symbol_context is None:
        prepared, _, live, _ = prepare_trade_context(context)
    else:
        prepared = dict(trade_symbol_context)
        live = bool(context.has_live_position)
    if has_live_position is not None:
        live = bool(has_live_position)
    symbol = _short(context.symbol, "")
    query = " ".join(str(context.user_query or "").split())[:_MAX_TEXT] or (
        f"Decide whether to trade {symbol or 'the selected symbol'} now, given the trigger event and market context."
    )
    trigger = _json_safe(dict(context.trigger_event)) if isinstance(context.trigger_event, Mapping) else None
    recent = [_json_safe(dict(item)) for item in list(context.recent_events or [])[-MAX_RECENT_EVENTS:]
              if isinstance(item, Mapping)]
    tape = [_json_safe(dict(item)) for item in list(context.event_tape or [])[-MAX_EVENT_TAPE:]
            if isinstance(item, Mapping)]
    return WorkflowRequest(
        workflow_id=_short(workflow_id, "shadow"),
        trace_id=_short(context.trace_id, workflow_id),
        user_query=query,
        event_tape=tuple(tape),
        trigger_reason=_short(context.reason, "shadow"),
        trigger_event=trigger,
        recent_events=tuple(recent),
        trade_symbol_context=_json_safe(prepared) if prepared is not None else None,
        active_symbol=symbol or None,
        has_live_position=live,
    )
