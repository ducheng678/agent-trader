"""Security incident store (automation design section 4.3).

A small SQLite store that every incident source writes to: the Watchtower,
red-team and drill jobs, vulnerability scans, secret-scan hits, journal chain
failures and risk-guard halts. The incident pipeline (deadlines, reminders,
enforced closure) is built on top of it.

Path: ``SECURITY_INCIDENT_DB`` (default ``runtime/security/incidents.sqlite3``).

API::

    from market_agent.security import incidents

    incident = incidents.open_incident(
        "watchtower", "critical", title="journal chain break",
        trace_ids=["t-1"], components=["order_journal"], dedup_key="journal_chain:orders.jsonl",
    )
    incidents.update(incident.id, status="contained", contained_at=incidents.now_iso())
    for item in incidents.list_open():
        ...

- ``open_incident`` returns the existing open incident when ``dedup_key``
  matches one that is not ``fixed``/``closed``, merging new trace IDs and
  components into it, so a detector that fires every minute opens one record.
- ``severity`` is one of ``critical``, ``high``, ``medium``, ``low``;
  ``sla_due`` is set from it (24 hours, 7 days, 30 days, 7 days batched).
- ``status`` is one of ``open``, ``contained``, ``fixed``, ``closed``,
  ``reopened``. ``list_open`` returns every incident not ``fixed``/``closed``.
- Times are ISO 8601 UTC strings. ``trace_ids``, ``components``, ``model_ids``
  and ``details`` are stored as JSON.

Schema (table ``incidents``): id, source, severity, title, first_seen,
detected_at, contained_at, fixed_at, trace_ids, components, policy_hash,
prompt_release, model_ids, code_revision, status, sla_due, dedup_key,
details, updated_at.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

DEFAULT_INCIDENT_DB = "runtime/security/incidents.sqlite3"

SEVERITIES = ("critical", "high", "medium", "low")
STATUSES = ("open", "contained", "fixed", "closed", "reopened")
CLOSED_STATUSES = frozenset({"fixed", "closed"})
SLA = {
    "critical": timedelta(hours=24),
    "high": timedelta(days=7),
    "medium": timedelta(days=30),
    "low": timedelta(days=7),
}
_JSON_FIELDS = ("trace_ids", "components", "model_ids", "details")
_UPDATABLE = frozenset({
    "severity", "title", "first_seen", "contained_at", "fixed_at", "trace_ids", "components",
    "policy_hash", "prompt_release", "model_ids", "code_revision", "status", "sla_due", "details",
})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    severity TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    first_seen TEXT NOT NULL,
    detected_at TEXT NOT NULL,
    contained_at TEXT,
    fixed_at TEXT,
    trace_ids TEXT NOT NULL DEFAULT '[]',
    components TEXT NOT NULL DEFAULT '[]',
    policy_hash TEXT NOT NULL DEFAULT '',
    prompt_release TEXT NOT NULL DEFAULT '',
    model_ids TEXT NOT NULL DEFAULT '[]',
    code_revision TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    sla_due TEXT NOT NULL,
    dedup_key TEXT,
    details TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS incidents_status ON incidents(status);
CREATE INDEX IF NOT EXISTS incidents_dedup ON incidents(dedup_key);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def sla_due_for(severity: str, detected_at: str) -> str:
    return (_parse(detected_at) + SLA[severity]).isoformat()


@dataclass(frozen=True)
class Incident:
    id: str
    source: str
    severity: str
    title: str
    first_seen: str
    detected_at: str
    contained_at: Optional[str]
    fixed_at: Optional[str]
    trace_ids: List[str]
    components: List[str]
    policy_hash: str
    prompt_release: str
    model_ids: List[str]
    code_revision: str
    status: str
    sla_due: str
    dedup_key: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    updated_at: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def _merge(existing: Sequence[str], new: Iterable[str]) -> List[str]:
    merged = list(existing)
    for item in new:
        if item and item not in merged:
            merged.append(str(item))
    return merged


class IncidentStore:
    def __init__(self, path: str | os.PathLike[str] = DEFAULT_INCIDENT_DB) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "IncidentStore":
        source = os.environ if env is None else env
        return cls(str(source.get("SECURITY_INCIDENT_DB", "") or DEFAULT_INCIDENT_DB))

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    @staticmethod
    def _row(row: sqlite3.Row) -> Incident:
        data = dict(row)
        for name in _JSON_FIELDS:
            data[name] = json.loads(data[name] or ("{}" if name == "details" else "[]"))
        return Incident(**data)

    def get(self, incident_id: str) -> Optional[Incident]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
        return self._row(row) if row else None

    def open_incident(
        self,
        source: str,
        severity: str,
        *,
        title: str = "",
        trace_ids: Iterable[str] = (),
        components: Iterable[str] = (),
        first_seen: Optional[str] = None,
        detected_at: Optional[str] = None,
        policy_hash: str = "",
        prompt_release: str = "",
        model_ids: Iterable[str] = (),
        code_revision: Optional[str] = None,
        dedup_key: Optional[str] = None,
        details: Optional[Mapping[str, Any]] = None,
    ) -> Incident:
        if severity not in SEVERITIES:
            raise ValueError(f"unknown severity {severity!r}")
        detected = detected_at or now_iso()
        revision = code_revision if code_revision is not None else os.getenv("MARKET_AGENT_CODE_REVISION", "")
        with self._lock, self._connect() as conn:
            if dedup_key:
                row = conn.execute(
                    "SELECT * FROM incidents WHERE dedup_key = ? AND status NOT IN ('fixed', 'closed') "
                    "ORDER BY detected_at DESC LIMIT 1",
                    (dedup_key,),
                ).fetchone()
                if row is not None:
                    current = self._row(row)
                    merged_traces = _merge(current.trace_ids, trace_ids)
                    merged_components = _merge(current.components, components)
                    escalate = SEVERITIES.index(severity) < SEVERITIES.index(current.severity)
                    new_severity = severity if escalate else current.severity
                    new_due = sla_due_for(new_severity, current.detected_at) if escalate else current.sla_due
                    conn.execute(
                        "UPDATE incidents SET trace_ids = ?, components = ?, severity = ?, sla_due = ?, updated_at = ? "
                        "WHERE id = ?",
                        (json.dumps(merged_traces), json.dumps(merged_components), new_severity, new_due,
                         now_iso(), current.id),
                    )
                    row = conn.execute("SELECT * FROM incidents WHERE id = ?", (current.id,)).fetchone()
                    return self._row(row)
            incident_id = "inc-" + uuid.uuid4().hex[:16]
            conn.execute(
                "INSERT INTO incidents (id, source, severity, title, first_seen, detected_at, trace_ids, components, "
                "policy_hash, prompt_release, model_ids, code_revision, status, sla_due, dedup_key, details, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?)",
                (
                    incident_id, str(source), severity, str(title), first_seen or detected, detected,
                    json.dumps(_merge([], trace_ids)), json.dumps(_merge([], components)),
                    str(policy_hash), str(prompt_release), json.dumps(_merge([], model_ids)), str(revision or ""),
                    sla_due_for(severity, detected), dedup_key, json.dumps(dict(details or {}), default=str), now_iso(),
                ),
            )
            row = conn.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
        return self._row(row)

    def update(self, incident_id: str, **fields: Any) -> Incident:
        unknown = set(fields) - _UPDATABLE
        if unknown:
            raise ValueError(f"fields cannot be updated: {sorted(unknown)}")
        if "status" in fields and fields["status"] not in STATUSES:
            raise ValueError(f"unknown status {fields['status']!r}")
        if "severity" in fields and fields["severity"] not in SEVERITIES:
            raise ValueError(f"unknown severity {fields['severity']!r}")
        values = {key: (json.dumps(list(value) if key != "details" else dict(value), default=str)
                        if key in _JSON_FIELDS else value) for key, value in fields.items()}
        values["updated_at"] = now_iso()
        assignments = ", ".join(f"{key} = ?" for key in values)
        with self._lock, self._connect() as conn:
            cursor = conn.execute(f"UPDATE incidents SET {assignments} WHERE id = ?",  # noqa: S608 - names allowlisted
                                  (*values.values(), incident_id))
            if cursor.rowcount == 0:
                raise KeyError(incident_id)
            row = conn.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
        return self._row(row)

    def list_open(self) -> List[Incident]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM incidents WHERE status NOT IN ('fixed', 'closed') ORDER BY detected_at"
            ).fetchall()
        return [self._row(row) for row in rows]

    def list_all(self, *, limit: int = 1000) -> List[Incident]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM incidents ORDER BY detected_at DESC LIMIT ?", (int(limit),)).fetchall()
        return [self._row(row) for row in rows]


def default_store() -> IncidentStore:
    return IncidentStore.from_env()


def open_incident(source: str, severity: str, **kwargs: Any) -> Incident:
    """Open (or merge into) an incident in the store at ``SECURITY_INCIDENT_DB``."""
    return default_store().open_incident(source, severity, **kwargs)


def update(incident_id: str, **fields: Any) -> Incident:
    return default_store().update(incident_id, **fields)


def list_open() -> List[Incident]:
    return default_store().list_open()
