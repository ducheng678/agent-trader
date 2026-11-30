"""Drill records: what an operator did, how long it took and what it showed, signed by the recorder.

The exit gate reads drill records from ``runtime/drills/*.json`` (``--drills-dir``).
Operators write them through the **exit-gate recorder**, which runs as its own
service account (``agent-trader-recorder``) and is the only account that can
read the recorder key (``EXIT_GATE_RECORDER_KEY_FILE``)::

    sudo -u agent-trader-recorder python -m market_agent.ops.exit_gate drill-record --kind halt_flatten \\
        --network testnet --duration-seconds 42 --operator alice --evidence /srv/drills/evidence/halt.log

``fire-test-alert --confirm`` writes ``alert_fired`` records itself, only
after the operator proves receipt with the code from the notification;
``drill-record`` refuses that kind. No other tool writes records: a record
that the recorder did not sign is no evidence.

What the checker accepts
------------------------

A record counts only when all of these hold (otherwise the file is listed as
invalid in MIN-5 and its drill item is ``NO-EVIDENCE``):

* it is well formed (schema below);
* ``signature.hmac`` is the HMAC-SHA256 (with the recorder key, via
  :func:`market_agent.execution.order_journal.compute_hmac`) of
  ``record_hash``, and ``record_hash`` is the SHA-256 of the canonical JSON of
  the record without ``record_hash`` and ``signature``. Without the recorder
  key the checker cannot verify anything, and nothing counts;
* every ``evidence`` entry is an existing regular file whose SHA-256 equals
  the one recorded in ``evidence_sha256`` when the record was written (the
  recorder refuses evidence that does not exist; URLs are not evidence);
* ``operator`` is in the operator registry ``ops/operators.json``
  (:mod:`.operators`); the recorder also authenticated that person;
* an ``alert_fired`` record was written by ``fire-test-alert`` after a
  verified receipt (``details.receipt_verified`` true, ``details.confirmed_by``
  the operator).

Record schema ``exit-gate-drill-v1``
------------------------------------

One JSON object per file, file name ``<YYYYmmddTHHMMSSZ>-<kind>-<drill_id[:8]>.json``::

    {
      "schema": "exit-gate-drill-v1",
      "drill_id": "9f0c...",                   # unique (uuid4 hex)
      "kind": "rollback",                      # one of DRILL_KINDS
      "network": "testnet",                    # testnet | mainnet | none
      "started_at": "2026-12-01T10:00:00+00:00",   # ISO 8601 with timezone
      "finished_at": "2026-12-01T10:03:12+00:00",  # >= started_at
      "duration_seconds": 192.0,               # >= 0: the measured time the drill took
      "outcome": "pass",                       # pass | fail (fail records count against the gate)
      "operator": "alice",                     # registered operator who ran it
      "evidence": ["/srv/drills/evidence/rollback.log"],      # >= 1 absolute file path
      "evidence_sha256": {"/srv/drills/evidence/rollback.log": "<sha256>"},
      "details": {...},                        # kind-specific, see below
      "notes": "",
      "recorded_at": "2026-12-01T10:03:15+00:00",
      "recorded_by": "market_agent.ops.exit_gate drill-record",
      "record_hash": "<sha256>",
      "signature": {"alg": "hmac-sha256", "key_id": "<16 hex>", "hmac": "<hex>"}
    }

``details`` per kind (keys the gate reads; extra keys are kept):

==================  ==========================================================
halt_flatten        ``steps``: list containing ``halt``, ``cancel_all``,
                    ``flatten`` (the commands of ``python -m market_agent.execution``)
fault_location      ``fault``: what was seeded; ``located_via``: dashboard or
                    tool used; ``duration_seconds`` is injection to location
rollback            ``component`` (prompt | model_policy | policy | code),
                    ``from_release``, ``to_release``; ``duration_seconds`` is
                    the decision to roll back until the previous release was
                    *applied* (``rollback_drill.py`` measures it)
alert_fired         ``alertname``, ``test_id``, ``confirmed_by``, ``pushed_at``,
                    ``receipt_verified``
restore             ``backup``: which backup, ``target``: restored store
tabletop            ``playbook``: the playbook exercised (ops/runbooks/...)
key_rotation        ``key``: which key (name, never the value)
key_custody         ``finding``: who can read the trading key (operator audit)
failure_review      ``systemic_pattern``: true | false, ``reviewed``: count
==================  ==========================================================

This module never fills a record in on the operator's behalf: the helper
refuses a record without an operator, a duration and at least one evidence
file, and the gate never creates one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import hmac
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence
import uuid

if TYPE_CHECKING:  # pragma: no cover
    from market_agent.evaluation.online.reviewers import ReviewerRegistry

DRILL_SCHEMA = "exit-gate-drill-v1"
DEFAULT_DRILLS_DIR = Path("runtime") / "drills"
DRILL_KINDS = ("halt_flatten", "fault_location", "rollback", "alert_fired", "restore", "tabletop",
               "key_rotation", "key_custody", "failure_review")
NETWORKS = ("testnet", "mainnet", "none")
OUTCOMES = ("pass", "fail")
_REQUIRED = ("schema", "drill_id", "kind", "network", "started_at", "finished_at", "duration_seconds", "outcome",
             "operator", "evidence", "evidence_sha256", "recorded_at", "recorded_by", "record_hash", "signature")
HALT_FLATTEN_STEPS = ("halt", "cancel_all", "flatten")
RECORDER_KEY_ENV = "EXIT_GATE_RECORDER_KEY_FILE"
SIGNATURE_ALG = "hmac-sha256"
DRILL_RECORDER = "market_agent.ops.exit_gate drill-record"
ALERT_RECORDER = "market_agent.ops.exit_gate fire-test-alert"
_UNSIGNED_FIELDS = frozenset({"record_hash", "signature"})


class RecorderKeyError(ValueError):
    """The recorder key is missing, readable by others or too short."""


# --------------------------------------------------------------------------- canonical form, key, signature


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def record_hash(record: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical record without ``record_hash`` and ``signature``."""

    body = {key: value for key, value in record.items() if key not in _UNSIGNED_FIELDS}
    return sha256(canonical(body).encode("utf-8")).hexdigest()


def load_recorder_key(path_text: str | Path) -> bytes:
    """The recorder HMAC key: a regular, owner-only file of at least 32 bytes (the order journal's rules)."""

    from market_agent.execution.order_journal import JournalError, load_hmac_key

    try:
        return load_hmac_key(str(path_text))
    except JournalError as error:
        raise RecorderKeyError(str(error).replace("ORDER_JOURNAL_KEY_FILE", RECORDER_KEY_ENV)) from None


def recorder_key_path(env: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    source = os.environ if env is None else env
    text = str(source.get("EXIT_GATE_RECORDER_KEY_FILE", "") or "").strip()
    return Path(text).expanduser() if text else None


def require_recorder_key(env: Optional[Mapping[str, str]] = None) -> bytes:
    path = recorder_key_path(env)
    if path is None:
        raise RecorderKeyError(f"{RECORDER_KEY_ENV} is not set: records are written by the exit-gate recorder, which "
                               "runs as its own service user (sudo -u agent-trader-recorder ...); see "
                               "ops/runbooks/exit-gate.md")
    return load_recorder_key(path)


def key_id(key: bytes) -> str:
    return sha256(b"exit-gate-recorder-key-id:" + key).hexdigest()[:16]


def compute_signature(key: bytes, digest: str) -> str:
    from market_agent.execution.order_journal import compute_hmac

    return compute_hmac(key, digest)


def sign_record(record: Mapping[str, Any], key: bytes) -> dict[str, Any]:
    """``record`` with ``record_hash`` and the recorder's ``signature`` (any earlier ones replaced)."""

    body = {name: value for name, value in record.items() if name not in _UNSIGNED_FIELDS}
    digest = record_hash(body)
    return {**body, "record_hash": digest,
            "signature": {"alg": SIGNATURE_ALG, "key_id": key_id(key), "hmac": compute_signature(key, digest)}}


def signature_problems(record: Mapping[str, Any], key: Optional[bytes]) -> list[str]:
    """Why ``record`` is not signed by the recorder key (empty when it is)."""

    if key is None:
        return [f"cannot be verified: {RECORDER_KEY_ENV} is not set, so no record counts"]
    signature = record.get("signature")
    if not isinstance(signature, Mapping) or signature.get("alg") != SIGNATURE_ALG:
        return ["not signed by the exit-gate recorder"]
    digest = record_hash(record)
    if record.get("record_hash") != digest:
        return ["record_hash does not match the record (edited after it was written?)"]
    if signature.get("key_id") != key_id(key):
        return ["signed with another key than the recorder key"]
    if not hmac.compare_digest(str(signature.get("hmac") or ""), compute_signature(key, digest)):
        return ["signature does not verify with the recorder key"]
    return []


# --------------------------------------------------------------------------- evidence files


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evidence_digests(paths: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    """Absolute paths and SHA-256 of every evidence file; ``ValueError`` when one is not a regular file."""

    resolved: list[str] = []
    digests: dict[str, str] = {}
    for item in paths:
        text = str(item or "").strip()
        if not text:
            continue
        if "://" in text:
            raise ValueError(f"evidence {text!r} is a URL; save it as a file and record the file")
        path = Path(text).expanduser()
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"evidence {text!r} is not an existing regular file")
        absolute = str(path.resolve())
        resolved.append(absolute)
        digests[absolute] = _sha256_file(path)
    return resolved, digests


def evidence_problems(record: Mapping[str, Any]) -> list[str]:
    """Evidence files that are gone or changed since the record was written."""

    problems: list[str] = []
    recorded = record.get("evidence_sha256") or {}
    for item in record.get("evidence") or ():
        path = Path(str(item))
        expected = recorded.get(str(item)) if isinstance(recorded, Mapping) else None
        if path.is_symlink() or not path.is_file():
            problems.append(f"evidence {item} does not exist")
            continue
        try:
            actual = _sha256_file(path)
        except OSError:
            problems.append(f"evidence {item} is unreadable")
            continue
        if expected != actual:
            problems.append(f"evidence {item} changed since it was recorded (sha256 mismatch)")
    return problems


# --------------------------------------------------------------------------- validation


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


def _shape_problems(record: Any, *, sealed: bool) -> list[str]:
    if not isinstance(record, Mapping):
        return ["not a JSON object"]
    required = _REQUIRED if sealed else tuple(key for key in _REQUIRED if key not in _UNSIGNED_FIELDS)
    problems = [f"missing {key}" for key in required if key not in record]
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
    evidence, digests = record["evidence"], record["evidence_sha256"]
    if not isinstance(evidence, list) or not any(str(item or "").strip() for item in evidence):
        problems.append("evidence must list at least one file")
    elif not isinstance(digests, Mapping) or any(str(item) not in digests for item in evidence):
        problems.append("evidence_sha256 must hold the SHA-256 of every evidence file")
    if "details" in record and not isinstance(record["details"], Mapping):
        problems.append("details must be an object")
    if sealed and record.get("record_hash") != record_hash(record):
        problems.append("record_hash does not match the record (edited after it was written?)")
    return problems


def validate_record(record: Any) -> list[str]:
    """Every reason ``record`` is not a well-formed, sealed drill record (signature not checked)."""

    return _shape_problems(record, sealed=True)


def verify_record(record: Mapping[str, Any], *, key: Optional[bytes],
                  operators: Optional["ReviewerRegistry"], operators_problem: str = "") -> list[str]:
    """Every reason a well-formed record is not evidence: signature, evidence files, operator, alert receipt."""

    problems = signature_problems(record, key)
    if problems:
        return problems
    problems = evidence_problems(record)
    operator = str(record.get("operator") or "").strip()
    if operators is None:
        problems.append(f"operator registry unavailable{': ' + operators_problem if operators_problem else ''}")
    elif not operators.is_registered(operator):
        problems.append(f"operator {operator!r} is not registered (ops/operators.json)")
    if record.get("kind") == "alert_fired":
        details = record.get("details") or {}
        if record.get("recorded_by") != ALERT_RECORDER or details.get("receipt_verified") is not True:
            problems.append("alert_fired records come only from fire-test-alert after a verified receipt")
        elif str(details.get("confirmed_by") or "").strip() != operator:
            problems.append("alert receipt confirmed_by is not the record's operator")
    return problems


# --------------------------------------------------------------------------- writing


def build_record(*, kind: str, network: str, duration_seconds: float, operator: str, evidence: Sequence[str],
                 outcome: str = "pass", started_at: datetime | None = None, details: Mapping[str, Any] | None = None,
                 notes: str = "", recorded_by: str = DRILL_RECORDER,
                 now: datetime | None = None) -> dict[str, Any]:
    """An unsigned record; raises ``ValueError`` listing every problem instead of guessing a value.

    Every evidence file must exist: its SHA-256 is recorded. Sign and write it
    with :func:`write_drill_record`.
    """

    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    try:
        duration = float(duration_seconds)
    except (TypeError, ValueError) as error:
        raise ValueError("duration_seconds must be a number") from error
    start = started_at.astimezone(timezone.utc) if started_at else moment - timedelta(seconds=max(0.0, duration))
    if start > moment + timedelta(seconds=60):
        raise ValueError("started_at is in the future")
    files, digests = evidence_digests(list(evidence))
    record: dict[str, Any] = {
        "schema": DRILL_SCHEMA, "drill_id": uuid.uuid4().hex, "kind": kind, "network": network,
        "started_at": _iso(start), "finished_at": _iso(start + timedelta(seconds=max(0.0, duration))),
        "duration_seconds": duration, "outcome": outcome, "operator": str(operator or "").strip(),
        "evidence": files, "evidence_sha256": digests,
        "details": dict(details or {}), "notes": notes, "recorded_at": _iso(moment), "recorded_by": recorded_by,
    }
    if kind == "halt_flatten":
        steps = record["details"].setdefault("steps", list(HALT_FLATTEN_STEPS))
        if not isinstance(steps, list):
            raise ValueError("halt_flatten details.steps must be a list")
    problems = _shape_problems(record, sealed=False)
    if problems:
        raise ValueError("; ".join(problems))
    return record


def write_drill_record(record: Mapping[str, Any], drills_dir: str | Path = DEFAULT_DRILLS_DIR, *,
                       key: bytes) -> Path:
    """Sign ``record`` with the recorder key and write it to its own new file (never overwrites)."""

    signed = sign_record(record, key)
    problems = validate_record(signed) + evidence_problems(signed)
    if problems:
        raise ValueError("; ".join(problems))
    directory = Path(drills_dir)
    directory.mkdir(parents=True, exist_ok=True)
    stamp = (parse_time(signed["recorded_at"]) or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    path = directory / f"{stamp}-{signed['kind']}-{str(signed['drill_id'])[:8]}.json"
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(signed, indent=2, sort_keys=True) + "\n")
    return path


# --------------------------------------------------------------------------- reading


@dataclass
class DrillSet:
    """Verified records by kind plus the files that were rejected and why."""

    records: list[tuple[Path, dict[str, Any]]] = field(default_factory=list)
    invalid: list[tuple[Path, list[str]]] = field(default_factory=list)

    def of_kind(self, kind: str) -> list[tuple[Path, dict[str, Any]]]:
        """Records of ``kind``, oldest first by finish time."""

        chosen = [(path, record) for path, record in self.records if record["kind"] == kind]
        return sorted(chosen, key=lambda pair: parse_time(pair[1]["finished_at"]) or datetime.min.replace(
            tzinfo=timezone.utc))


def load_drills(drills_dir: str | Path, *, since: datetime | None = None, key: Optional[bytes] = None,
                operators: Optional["ReviewerRegistry"] = None, operators_problem: str = "") -> DrillSet:
    """Records that are evidence (signed, evidence intact, registered operator); everything else is invalid."""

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
        problems = validate_record(record) or verify_record(record, key=key, operators=operators,
                                                             operators_problem=operators_problem)
        if problems:
            result.invalid.append((path, problems))
            continue
        finished = parse_time(record["finished_at"])
        if since is not None and finished is not None and finished < since:
            continue
        result.records.append((path, dict(record)))
    return result
