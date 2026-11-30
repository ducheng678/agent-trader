"""Read every record of one trace from the stores a decision leaves behind (OBS-06).

All readers are read-only (SQLite files are opened ``mode=ro``) and never
raise: a missing or unreadable source is reported as such, so the report says
what could not be gathered instead of silently omitting it.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from market_agent.ops import structured_logging


@dataclass
class TimelineItem:
    ts: Optional[float]
    source: str
    kind: str
    summary: str
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"ts": self.ts, "time": iso(self.ts), "source": self.source, "kind": self.kind,
                "summary": self.summary, "detail": self.detail}


@dataclass
class SourceStatus:
    name: str
    location: str
    status: str  # found, empty, missing, error, not_configured
    count: int = 0
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "location": self.location, "status": self.status, "count": self.count,
                "note": self.note}


def iso(ts: Optional[float]) -> str:
    if ts is None:
        return ""
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_ts(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number / 1000.0 if number > 1e12 else number
    text = str(value).strip()
    if not text:
        return None
    try:
        return parse_ts(float(text))
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


_LOCATIONS: dict[str, tuple[str, str]] = {
    "journal": ("ORDER_JOURNAL_PATH", "runtime/journal/orders.jsonl"),
    "events": ("EVENTS_JSONL_PATH", "data/free_sources_watch/events.jsonl"),
    "events_offset": ("EVENTS_CONSUMER_OFFSET_PATH", ""),
    "verdicts": ("SECURITY_VERDICT_LOG", "runtime/security/verdicts.jsonl"),
    "audit_db": ("MARKET_AGENT_AUDIT_DATABASE_PATH", "runtime/workflow_audit.sqlite3"),
    "harness_db": ("MARKET_AGENT_HARNESS_EVENT_STORE_PATH", "runtime/harness_events.sqlite3"),
    "checkpoint_db": ("WORKFLOW_GRAPH_CHECKPOINT_PATH", ""),
    "shadow_db": ("SHADOW_STORE_PATH", "runtime/convergence/shadow.sqlite3"),
    "approvals_db": ("WORKFLOW_APPROVAL_DATABASE_PATH", ""),
    "ledger_db": ("LLM_BUDGET_DATABASE_PATH", "runtime/llm_budget.sqlite3"),
    "capture": ("DECISION_REPLAY_CAPTURE_PATH", ""),
}


@dataclass(frozen=True)
class ReplaySources:
    """Where each record lives. Defaults follow the production environment variables."""

    logs: tuple[Path, ...] = ()
    journal: Optional[Path] = None
    events: Optional[Path] = None
    events_offset: Optional[Path] = None
    verdicts: Optional[Path] = None
    audit_db: Optional[Path] = None
    harness_db: Optional[Path] = None
    checkpoint_db: Optional[Path] = None
    shadow_db: Optional[Path] = None
    approvals_db: Optional[Path] = None
    ledger_db: Optional[Path] = None
    capture: Optional[Path] = None

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, **overrides: Any) -> "ReplaySources":
        source = os.environ if env is None else env
        values: dict[str, Any] = {}
        # The variables each store is configured by in production (read here, owned elsewhere).
        for key, (name, default) in _LOCATIONS.items():
            raw = str(source.get(name, "") or "").strip() or default
            values[key] = Path(raw) if raw and raw.lower() != "off" else None
        logs_raw = str(source.get("DECISION_REPLAY_LOG_PATHS", "") or "")
        values["logs"] = tuple(Path(item) for item in logs_raw.split(os.pathsep) if item.strip())
        for key, value in overrides.items():
            if value is None or value == ():
                continue
            if key == "logs":
                values["logs"] = tuple(Path(item) for item in value)
            else:
                values[key] = Path(value)
        return cls(**values)


@dataclass
class Gathered:
    trace_id: str
    items: list[TimelineItem] = field(default_factory=list)
    sources: list[SourceStatus] = field(default_factory=list)
    workflow_ids: set[str] = field(default_factory=set)
    shadow_rows: list[dict[str, Any]] = field(default_factory=list)
    journal_entries: list[dict[str, Any]] = field(default_factory=list)
    approvals: list[dict[str, Any]] = field(default_factory=list)
    spend: list[dict[str, Any]] = field(default_factory=list)

    @property
    def found(self) -> bool:
        return bool(self.items)


def _jsonl(path: Path) -> Iterable[tuple[int, str]]:
    """``(byte_offset, line)`` for each line."""
    with path.open("rb") as handle:
        offset = 0
        for raw in handle:
            yield offset, raw.decode("utf-8", errors="replace").rstrip("\n")
            offset += len(raw)


def _connect_ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=5.0)


def _guarded(gathered: Gathered, name: str, path: Optional[Path], reader: Callable[[Path], int]) -> None:
    if path is None:
        gathered.sources.append(SourceStatus(name, "", "not_configured"))
        return
    if not path.exists():
        gathered.sources.append(SourceStatus(name, str(path), "missing"))
        return
    try:
        count = reader(path)
    except Exception as exc:
        gathered.sources.append(SourceStatus(name, str(path), "error", note=f"{type(exc).__name__}: {exc}"[:300]))
        return
    gathered.sources.append(SourceStatus(name, str(path), "found" if count else "empty", count))


def gather(trace_id: str, sources: ReplaySources) -> Gathered:
    gathered = Gathered(trace_id=trace_id)

    def logs() -> None:
        if not sources.logs:
            gathered.sources.append(SourceStatus("logs", "", "not_configured",
                                                 note="pass --logs <jsonl> (the process's JSON stdout)"))
        for path in sources.logs:
            _guarded(gathered, "logs", path, lambda p: _read_logs(gathered, p))

    logs()
    _guarded(gathered, "events", sources.events, lambda p: _read_events(gathered, p, sources.events_offset))
    _guarded(gathered, "security_verdicts", sources.verdicts, lambda p: _read_verdicts(gathered, p))
    _guarded(gathered, "order_journal", sources.journal, lambda p: _read_journal(gathered, p))
    _guarded(gathered, "convergence", sources.shadow_db, lambda p: _read_shadow(gathered, p))
    _guarded(gathered, "workflow_audit", sources.audit_db, lambda p: _read_audit(gathered, p))
    _guarded(gathered, "harness_events", sources.harness_db, lambda p: _read_harness(gathered, p))
    _guarded(gathered, "graph_checkpoints", sources.checkpoint_db, lambda p: _read_checkpoints(gathered, p))
    _guarded(gathered, "approvals", sources.approvals_db, lambda p: _read_approvals(gathered, p))
    _guarded(gathered, "spend_ledger", sources.ledger_db, lambda p: _read_spend(gathered, p))
    _guarded(gathered, "replay_capture", sources.capture, lambda p: _read_capture(gathered, p))
    gathered.items.sort(key=lambda item: (item.ts is None, item.ts or 0.0))
    return gathered


# --------------------------------------------------------------------------- readers


def _read_logs(gathered: Gathered, path: Path) -> int:
    count = 0
    for _offset, line in _jsonl(path):
        if gathered.trace_id not in line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            record = None
        if isinstance(record, dict):
            if str(record.get("trace_id", "")) != gathered.trace_id:
                continue
            message = str(record.get("message", ""))
            gathered.items.append(TimelineItem(
                parse_ts(record.get("ts")), "logs", str(record.get("level", "log")).lower(),
                message[:240], {k: v for k, v in record.items() if k not in {"message"}},
            ))
        else:
            gathered.items.append(TimelineItem(None, "logs", "text", line[:240], {"file": str(path)}))
        count += 1
    return count


def _read_events(gathered: Gathered, path: Path, offset_path: Optional[Path]) -> int:
    consumed_to: Optional[int] = None
    if offset_path is not None and offset_path.is_file():
        try:
            state = json.loads(offset_path.read_text(encoding="utf-8"))
            raw = state.get("offset") if isinstance(state, dict) else state
            consumed_to = int(raw) if raw is not None else None
        except (ValueError, TypeError):
            consumed_to = None
    count = 0
    for offset, line in _jsonl(path):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or structured_logging.event_trace_id(event) != gathered.trace_id:
            continue
        count += 1
        detail = {"offset": offset, "item_id": event.get("item_id"), "source": event.get("source"),
                  "published_at": event.get("published_at"), "seen_at": event.get("seen_at"),
                  "file": str(path)}
        if consumed_to is not None:
            detail["consumed"] = offset < consumed_to
        gathered.items.append(TimelineItem(
            parse_ts(event.get("seen_at") or event.get("published_at")), "events", "event",
            f"{event.get('source', '')}: {str(event.get('title') or event.get('text') or '')[:160]}"
            f" (item {event.get('item_id', '')}, offset {offset})", detail,
        ))
    return count


def _read_verdicts(gathered: Gathered, path: Path) -> int:
    count = 0
    for _offset, line in _jsonl(path):
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if not isinstance(record, dict) or record.get("trace_id") != gathered.trace_id:
            continue
        count += 1
        gathered.items.append(TimelineItem(parse_ts(record.get("ts")), "security_verdicts", "verdict",
                                           f"{record.get('stage', '')}: {record.get('action', '')}", record))
    return count


def _read_journal(gathered: Gathered, path: Path) -> int:
    count = 0
    for _offset, line in _jsonl(path):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if not isinstance(entry, dict) or entry.get("trace_id") != gathered.trace_id:
            continue
        count += 1
        gathered.journal_entries.append(entry)
        raw_payload = entry.get("payload")
        payload: dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}
        workflow_id = payload.get("workflow_id")
        if workflow_id:
            gathered.workflow_ids.add(str(workflow_id))
        kind = str(entry.get("kind", ""))
        summary = kind
        if kind == "shadow_intent":
            intent = payload.get("intent") or {}
            summary = f"shadow_intent {intent.get('action', '')} status={payload.get('status', '')} executed={payload.get('executed')}"
        elif kind == "legacy_decision":
            summary = f"legacy_decision {(payload.get('decision') or {}).get('action', '')} outcome={payload.get('outcome', '')}"
        elif kind in {"order", "close", "cancel", "intent", "risk_decision"}:
            summary = f"{kind} {payload.get('phase', '')} {payload.get('symbol', '')} {payload.get('side', '')}".strip()
            if entry.get("client_order_id"):
                summary += f" cloid={entry.get('client_order_id')}"
        gathered.items.append(TimelineItem(parse_ts(entry.get("ts")), "order_journal", kind, summary,
                                           {"seq": entry.get("seq"), "entry_hash": entry.get("entry_hash"),
                                            "payload": payload, "exchange_response": entry.get("exchange_response")}))
    return count


def _shadow_rows_ro(path: Path, trace_id: str) -> list[dict[str, Any]]:
    """Comparison rows of ``trace_id``, read through a read-only connection (never migrates or writes)."""
    with _connect_ro(path) as connection:
        connection.row_factory = sqlite3.Row
        rows = [dict(row) for row in connection.execute(
            "SELECT * FROM shadow_decisions WHERE trace_id=? ORDER BY created_at", (trace_id,)).fetchall()]
    for row in rows:
        for column, name in (("legacy_json", "legacy"), ("governed_json", "governed"),
                             ("calibration_features_json", "calibration_features")):
            raw = row.pop(column, None)
            try:
                row[name] = json.loads(raw or "{}")
            except ValueError:
                row[name] = {}
    return rows


def _read_shadow(gathered: Gathered, path: Path) -> int:
    rows = _shadow_rows_ro(path, gathered.trace_id)
    for row in rows:
        gathered.shadow_rows.append(row)
        gathered.workflow_ids.add(str(row.get("workflow_id", "")))
        gathered.items.append(TimelineItem(
            parse_ts(row.get("created_at")), "convergence", "comparison",
            f"legacy={row.get('legacy_action')} governed={row.get('governed_action')} "
            f"status={row.get('governed_status')} agree={bool(row.get('action_agreement'))}",
            row,
        ))
    return len(rows)


def _read_audit(gathered: Gathered, path: Path) -> int:
    with _connect_ro(path) as connection:
        rows = connection.execute(
            "SELECT occurred_at, workflow_id, actor, event_type, status, model, estimated_cost, latency_ms, "
            "token_usage, payload FROM audit_events WHERE trace_id=? ORDER BY sequence", (gathered.trace_id,)
        ).fetchall()
    for occurred_at, workflow_id, actor, event_type, status, model, cost, latency, tokens, payload in rows:
        gathered.workflow_ids.add(str(workflow_id))
        try:
            payload_value = json.loads(payload) if payload else {}
        except ValueError:
            payload_value = {"raw": str(payload)[:500]}
        gathered.items.append(TimelineItem(
            parse_ts(occurred_at), "workflow_audit", str(event_type),
            f"{actor} {event_type} {status}" + (f" model={model}" if model else "")
            + (f" cost=${float(cost):.4f}" if cost else ""),
            {"workflow_id": workflow_id, "latency_ms": latency, "tokens": tokens, "payload": payload_value},
        ))
    return len(rows)


def _read_harness(gathered: Gathered, path: Path) -> int:
    with _connect_ro(path) as connection:
        rows = connection.execute(
            "SELECT run_id, sequence, event_json FROM harness_events WHERE trace_id=? ORDER BY run_id, sequence",
            (gathered.trace_id,),
        ).fetchall()
    for run_id, sequence, event_json in rows:
        try:
            event = json.loads(event_json)
        except ValueError:
            continue
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        event_type = str(event.get("event_type", ""))
        kind = "receipt" if ("receipt" in event_type or "host_receipt" in payload) else (
            "checkpoint" if "checkpoint" in event_type else "harness")
        transition = event.get("transition") or {}
        summary = f"run {run_id} #{sequence} {event_type}"
        if transition:
            summary += f" {transition.get('from_state')}->{transition.get('to_state')} ({transition.get('reason_code')})"
        gathered.items.append(TimelineItem(parse_ts(event.get("occurred_at")), "harness_events", kind, summary,
                                           {"run_id": run_id, "sequence": sequence, "payload": payload}))
    return len(rows)


def _read_checkpoints(gathered: Gathered, path: Path) -> int:
    if not gathered.workflow_ids:
        return 0
    marks = ",".join("?" for _ in gathered.workflow_ids)
    with _connect_ro(path) as connection:
        rows = connection.execute(
            "SELECT thread_id, checkpoint_ns, checkpoint_id, parent_id FROM market_agent_graph_checkpoints "
            f"WHERE thread_id IN ({marks}) ORDER BY thread_id, checkpoint_id", tuple(sorted(gathered.workflow_ids)),
        ).fetchall()
    for thread_id, namespace, checkpoint_id, parent_id in rows:
        gathered.items.append(TimelineItem(None, "graph_checkpoints", "checkpoint",
                                           f"graph checkpoint {checkpoint_id} of {thread_id}",
                                           {"namespace": namespace, "parent_id": parent_id}))
    return len(rows)


def _read_approvals(gathered: Gathered, path: Path) -> int:
    with _connect_ro(path) as connection:
        connection.row_factory = sqlite3.Row
        rows = [dict(row) for row in connection.execute(
            "SELECT * FROM market_agent_workflow_approvals WHERE trace_id=? ORDER BY created_at", (gathered.trace_id,)
        ).fetchall()]
    for row in rows:
        gathered.approvals.append(row)
        gathered.workflow_ids.add(str(row.get("workflow_id", "")))
        gathered.items.append(TimelineItem(parse_ts(row.get("created_at")), "approvals", "approval_request",
                                           f"approval {row.get('approval_id')} {row.get('action')} {row.get('symbol')}"
                                           f" status={row.get('status')}", row))
        if row.get("decided_at"):
            gathered.items.append(TimelineItem(parse_ts(row.get("decided_at")), "approvals", "approval_decision",
                                               f"approval {row.get('approval_id')} {row.get('status')} by "
                                               f"{row.get('decided_by')}", {"note": row.get("decision_note")}))
    return len(rows)


def _read_spend(gathered: Gathered, path: Path) -> int:
    with _connect_ro(path) as connection:
        connection.row_factory = sqlite3.Row
        rows = [dict(row) for row in connection.execute(
            "SELECT * FROM market_agent_llm_spend WHERE trace_id=? ORDER BY recorded_at", (gathered.trace_id,)
        ).fetchall()]
    for row in rows:
        gathered.spend.append(row)
        gathered.items.append(TimelineItem(
            parse_ts(row.get("recorded_at")), "spend_ledger", "model_call",
            f"{row.get('path')} {row.get('agent')} {row.get('model')} ${float(row.get('cost_usd') or 0):.4f} "
            f"({int(row.get('input_tokens') or 0)} in / {int(row.get('output_tokens') or 0)} out)", row))
    return len(rows)


def _read_capture(gathered: Gathered, path: Path) -> int:
    from market_agent.ops.replay.capture import load_capture

    capture = load_capture(gathered.trace_id, path)
    for record in capture.requests:
        gathered.workflow_ids.add(str(record.get("workflow_id", "")))
        gathered.items.append(TimelineItem(parse_ts(record.get("captured_at")), "replay_capture", "request",
                                           f"governed request {record.get('workflow_id')} recorded", {}))
    if capture.responses:
        gathered.items.append(TimelineItem(parse_ts(capture.responses[-1].get("recorded_at")), "replay_capture",
                                           "model_responses", f"{len(capture.responses)} model responses recorded",
                                           {"schemas": sorted({str(r.get('schema_id')) for r in capture.responses})}))
    return len(capture.requests) + len(capture.responses)
