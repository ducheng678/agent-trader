"""Timestamped events replayed through a decision source."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


def parse_time_ms(value: Any) -> int:
    """Accept epoch milliseconds, epoch seconds or an ISO-8601 string (UTC if naive)."""
    if isinstance(value, bool):
        raise ValueError("timestamp must not be a boolean")
    if isinstance(value, (int, float)):
        number = float(value)
        return int(number if number > 1e11 else number * 1000)
    text = str(value or "").strip()
    if not text:
        raise ValueError("timestamp is empty")
    if text.lstrip("-").isdigit():
        return parse_time_ms(int(text))
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def iso(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class ReplayEvent:
    """One historical event.

    ``event_time_ms`` is when the event happened (e.g. a CPI print). ``decision_time_ms``
    is when the agent decides; it defaults to the event time plus ``decision_delay_ms``
    so a source can react to the first bars after the print without seeing beyond them.
    """

    event_id: str
    symbol: str
    event_time_ms: int
    decision_time_ms: int
    kind: str = "macro"
    impact: str = "medium"
    title: str = ""
    payload: Mapping[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "symbol": self.symbol,
            "event_time": iso(self.event_time_ms),
            "decision_time": iso(self.decision_time_ms),
            "kind": self.kind,
            "impact": self.impact,
            "title": self.title,
            "payload": dict(self.payload),
        }


def event_from_dict(raw: Mapping[str, Any], *, default_decision_delay_ms: int = 0) -> ReplayEvent:
    event_time = parse_time_ms(raw["event_time"])
    decision_raw = raw.get("decision_time")
    decision_time = parse_time_ms(decision_raw) if decision_raw not in (None, "") else event_time + default_decision_delay_ms
    if decision_time < event_time:
        raise ValueError(f"Event {raw.get('event_id')!r}: decision_time precedes event_time")
    return ReplayEvent(
        event_id=str(raw["event_id"]),
        symbol=str(raw["symbol"]).upper(),
        event_time_ms=event_time,
        decision_time_ms=decision_time,
        kind=str(raw.get("kind", "macro") or "macro"),
        impact=str(raw.get("impact", "medium") or "medium").lower(),
        title=str(raw.get("title", "") or ""),
        payload=dict(raw.get("payload") or {}),
    )


def load_events(path: str | Path, *, default_decision_delay_ms: int = 0) -> list[ReplayEvent]:
    """Load events from JSONL (one object per line) or a JSON list, sorted by decision time."""
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        rows = json.loads(stripped)
    else:
        rows = [json.loads(line) for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
    events = [event_from_dict(row, default_decision_delay_ms=default_decision_delay_ms) for row in rows]
    ids = [e.event_id for e in events]
    if len(set(ids)) != len(ids):
        raise ValueError("Event ids must be unique")
    return sorted(events, key=lambda e: (e.decision_time_ms, e.event_id))
