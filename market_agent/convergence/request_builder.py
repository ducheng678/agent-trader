"""Build a governed ``WorkflowRequest`` from the live loop's context.

The live loop hands the bridge a :class:`LiveContext`: the trigger event, the
recent events and event tape, the symbol, the market snapshot fields it used
(``trade_symbol_context``), whether a position was open, and the trace id it
bound. The snapshot is stamped with ``observed_at`` = the time the loop
captured it (unless it already carries a timestamp), so the governed risk
gate measures its real age and rejects stale data.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional

from market_agent.workflow_contracts import WorkflowRequest
from market_agent.workflow_risk_gate import MARKET_DATA_TIMESTAMP_KEYS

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


def stamped_snapshot(context: Optional[Mapping[str, Any]], captured_at: float) -> Optional[Dict[str, Any]]:
    """The snapshot with ``observed_at`` set to the capture time unless it already has a timestamp."""
    if not isinstance(context, Mapping):
        return None
    snapshot = _json_safe(dict(context))
    if not any(key in snapshot for key in MARKET_DATA_TIMESTAMP_KEYS) and captured_at > 0:
        snapshot["observed_at"] = _iso(captured_at)
    return snapshot


def _short(value: str, fallback: str) -> str:
    text = " ".join(str(value or "").split())[:_MAX_ID]
    return text or fallback


def workflow_id_for(context: LiveContext, sequence: int = 0) -> str:
    digest = hashlib.sha256(
        json.dumps([context.trace_id, context.reason, context.captured_at, sequence], default=str).encode("utf-8")
    ).hexdigest()[:16]
    return f"shadow-{digest}"


def build_workflow_request(context: LiveContext, *, workflow_id: str) -> WorkflowRequest:
    """A validated governed request for the same live context (raises on an invalid context)."""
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
        trade_symbol_context=stamped_snapshot(context.trade_symbol_context, context.captured_at),
        active_symbol=symbol or None,
        has_live_position=bool(context.has_live_position),
    )
