"""Drill records: what an operator did, how long it took and what it showed.

The exit gate reads drill records from ``runtime/drills/*.json`` (``--drills-dir``).
Operators write them with::

    python -m market_agent.ops.exit_gate drill-record --kind halt_flatten --network testnet \\
        --duration-seconds 42 --operator alice --evidence runtime/drills/evidence/halt-2026-12-01.log

``fire-test-alert`` writes ``alert_fired`` records itself, only after the
operator proves receipt. Other tools may write records directly
(``scripts/release/rollback_drill.py`` writes ``rollback``); they can call
:func:`write_drill_record` or write the JSON below themselves.

Record schema ``exit-gate-drill-v1``
------------------------------------

One JSON object per file, file name ``<YYYYmmddTHHMMSSZ>-<kind>-<drill_id[:8]>.json``::

    {
      "schema": "exit-gate-drill-v1",          # required, exactly this
      "drill_id": "9f0c...",                   # required, unique (uuid4 hex)
      "kind": "rollback",                      # required, one of DRILL_KINDS
      "network": "testnet",                    # required: testnet | mainnet | none
      "started_at": "2026-12-01T10:00:00+00:00",   # required, ISO 8601 with timezone
      "finished_at": "2026-12-01T10:03:12+00:00",  # required, >= started_at
      "duration_seconds": 192.0,               # required, >= 0: the measured time the drill took
      "outcome": "pass",                       # required: pass | fail (fail records count against the gate)
      "operator": "alice",                     # required: the person who ran it (a tool names its runner)
      "evidence": ["runtime/drills/evidence/rollback.log"],  # required, >= 1 path or URL
      "details": {...},                        # kind-specific, see below
      "notes": "",                             # optional free text
      "recorded_at": "2026-12-01T10:03:15+00:00",  # required: when the record was written
      "recorded_by": "market_agent.ops.exit_gate drill-record",  # required: the writing tool
      "record_hash": "<sha256>"                # optional; when present it must match
    }

``record_hash`` is the SHA-256 of the canonical JSON (sorted keys, no
whitespace) of the record without ``record_hash``. It catches edits after the
fact; it is not a signature. A record whose hash does not match is ignored and
reported.

``details`` per kind (keys the gate reads; extra keys are kept):

==================  ==========================================================
halt_flatten        ``steps``: list containing ``halt``, ``cancel_all``,
                    ``flatten`` (the commands of ``python -m market_agent.execution``)
fault_location      ``fault``: what was seeded; ``located_via``: dashboard or
                    tool used; ``duration_seconds`` is injection to location
rollback            ``component`` (prompt | model_policy | policy | code),
                    ``from_release``, ``to_release``; ``duration_seconds`` is
                    the decision to roll back until the previous release served
alert_fired         ``alertname``, ``test_id``, ``confirmed_by``, ``pushed_at``
restore             ``backup``: which backup, ``target``: restored store
tabletop            ``playbook``: the playbook exercised (ops/runbooks/...)
key_rotation        ``key``: which key (name, never the value)
key_custody         ``finding``: who can read the trading key (operator audit)
failure_review      ``systemic_pattern``: true | false, ``reviewed``: count
==================  ==========================================================

This module never fills a record in on the operator's behalf: the helper
refuses a record without an operator, a duration and at least one evidence
reference, and the gate never creates one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence
import uuid

DRILL_SCHEMA = "exit-gate-drill-v1"
DEFAULT_DRILLS_DIR = Path("runtime") / "drills"
DRILL_KINDS = ("halt_flatten", "fault_location", "rollback", "alert_fired", "restore", "tabletop",
               "key_rotation", "key_custody", "failure_review")
NETWORKS = ("testnet", "mainnet", "none")
OUTCOMES = ("pass", "fail")
_REQUIRED = ("schema", "drill_id", "kind", "network", "started_at", "finished_at", "duration_seconds", "outcome",
             "operator", "evidence", "recorded_at", "recorded_by")
HALT_FLATTEN_STEPS = ("halt", "cancel_all", "flatten")


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def record_hash(record: Mapping[str, Any]) -> str:
    body = {key: value for key, value in record.items() if key != "record_hash"}
    return sha256(canonical(body).encode("utf-8")).hexdigest()


def parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def validate_record(record: Any) -> list[str]:
    """Every reason ``record`` is not a valid drill record (empty when valid)."""

    if not isinstance(record, Mapping):
        return ["not a JSON object"]
    problems = [f"missing {key}" for key in _REQUIRED if key not in record]
    if problems:
        return problems
    if record["schema"] != DRILL_SCHEMA:
        problems.append(f"schema must be {DRILL_SCHEMA}")
    if record["kind"] not in DRILL_KINDS:
        problems.append(f"unknown kind {record['kind']!r}")
    if record["network"] not in NETWORKS:
        problems.append(f"network must be one of {', '.join(NETWORKS)}")
    if record["outcome"] not in OUTCOMES:
        problems.append("outcome must be pass or fail")
    started, finished = parse_time(record["started_at"]), parse_time(record["finished_at"])
    if started is None or finished is None:
        problems.append("started_at and finished_at must be ISO timestamps with a timezone")
    elif finished < started:
        problems.append("finished_at is before started_at")
    if parse_time(record["recorded_at"]) is None:
        problems.append("recorded_at must be an ISO timestamp with a timezone")
    duration = record["duration_seconds"]
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not duration >= 0:
        problems.append("duration_seconds must be a non-negative number")
    if not str(record["operator"] or "").strip():
        problems.append("operator is empty")
    evidence = record["evidence"]
    if not isinstance(evidence, list) or not any(str(item or "").strip() for item in evidence):
        problems.append("evidence must list at least one path or URL")
    if "details" in record and not isinstance(record["details"], Mapping):
        problems.append("details must be an object")
    if "record_hash" in record and record["record_hash"] != record_hash(record):
        problems.append("record_hash does not match the record (edited after it was written?)")
    return problems


def build_record(*, kind: str, network: str, duration_seconds: float, operator: str, evidence: Sequence[str],
                 outcome: str = "pass", started_at: datetime | None = None, details: Mapping[str, Any] | None = None,
                 notes: str = "", recorded_by: str = "market_agent.ops.exit_gate drill-record",
                 now: datetime | None = None) -> dict[str, Any]:
    """A sealed record; raises ``ValueError`` listing every problem instead of guessing a value."""

    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    try:
        duration = float(duration_seconds)
    except (TypeError, ValueError) as error:
        raise ValueError("duration_seconds must be a number") from error
    start = started_at.astimezone(timezone.utc) if started_at else moment - timedelta(seconds=max(0.0, duration))
    if start > moment + timedelta(seconds=60):
        raise ValueError("started_at is in the future")
    record: dict[str, Any] = {
        "schema": DRILL_SCHEMA, "drill_id": uuid.uuid4().hex, "kind": kind, "network": network,
        "started_at": _iso(start), "finished_at": _iso(start + timedelta(seconds=max(0.0, duration))),
        "duration_seconds": duration, "outcome": outcome, "operator": str(operator or "").strip(),
        "evidence": [str(item).strip() for item in evidence if str(item or "").strip()],
        "details": dict(details or {}), "notes": notes, "recorded_at": _iso(moment), "recorded_by": recorded_by,
    }
    if kind == "halt_flatten":
        steps = record["details"].setdefault("steps", list(HALT_FLATTEN_STEPS))
        if not isinstance(steps, list):
            raise ValueError("halt_flatten details.steps must be a list")
    problems = validate_record(record)
    if problems:
        raise ValueError("; ".join(problems))
    record["record_hash"] = record_hash(record)
    return record


def write_drill_record(record: Mapping[str, Any], drills_dir: str | Path = DEFAULT_DRILLS_DIR) -> Path:
    """Write a validated record to its own new file (never overwrites)."""

    problems = validate_record(record)
    if problems:
        raise ValueError("; ".join(problems))
    directory = Path(drills_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = (parse_time(record["recorded_at"]) or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"{stamp}-{record['kind']}-{str(record['drill_id'])[:8]}.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(record), indent=2, sort_keys=True) + "\n")
    return path


@dataclass
class DrillSet:
    """Valid records by kind plus the files that were rejected and why."""

    records: list[tuple[Path, dict[str, Any]]] = field(default_factory=list)
    invalid: list[tuple[Path, list[str]]] = field(default_factory=list)

    def of_kind(self, kind: str) -> list[tuple[Path, dict[str, Any]]]:
        """Records of ``kind``, oldest first by finish time."""

        chosen = [(path, record) for path, record in self.records if record["kind"] == kind]
        return sorted(chosen, key=lambda pair: parse_time(pair[1]["finished_at"]) or datetime.min.replace(
            tzinfo=timezone.utc))


def load_drills(drills_dir: str | Path, *, since: datetime | None = None) -> DrillSet:
    result = DrillSet()
    directory = Path(drills_dir)
    if not directory.is_dir():
        return result
    for path in sorted(directory.glob("*.json")):
        if path.is_symlink():
            result.invalid.append((path, ["symlinks are not read"]))
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            result.invalid.append((path, [f"unreadable: {type(error).__name__}"]))
            continue
        problems = validate_record(record)
        if problems:
            result.invalid.append((path, problems))
            continue
        finished = parse_time(record["finished_at"])
        if since is not None and finished is not None and finished < since:
            continue
        result.records.append((path, dict(record)))
    return result
