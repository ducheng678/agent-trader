from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import uuid
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

from market_agent.backend.errors import ExecutionLeaseLostError, IdempotencyConflictError, ValidationError

T = TypeVar("T")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_lease(execution_token: str, lease_seconds: float) -> float:
    if not isinstance(execution_token, str) or not execution_token.strip():
        raise ValueError("execution_token is required")
    seconds = float(lease_seconds)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("lease_seconds must be finite and positive")
    return seconds


def _lease_deadline(now: str, execution_token: str, lease_seconds: float) -> str:
    return (datetime.fromisoformat(now) + timedelta(seconds=_validate_lease(execution_token, lease_seconds))).isoformat()


def _check_lease(job: JobRecord, execution_token: str | None, now: str) -> None:
    if execution_token is None and job.execution_token is None and job.lease_expires_at is None:
        return
    if (execution_token is None or execution_token != job.execution_token
            or job.lease_expires_at is None
            or datetime.fromisoformat(job.lease_expires_at) <= datetime.fromisoformat(now)):
        raise ExecutionLeaseLostError("job execution lease is lost or expired")


def _json_dump(value: Any, *, sort_keys: bool = False) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys, default=str)


def _json_load(value: Any) -> Any:
    # SQLite returns JSON text while psycopg's JSONB adaptation returns native
    # Python values.  Keep the repository projection identical across both
    # backends.
    if value is None or isinstance(value, (dict, list, tuple, int, float, bool)):
        return value
    return json.loads(value)


def _payload_fingerprint(payload: dict[str, Any]) -> str:
    # The budget tenant is queue metadata (OBS-05), not part of the task's identity.
    material = {key: value for key, value in dict(payload or {}).items() if key != "_budget_tenant"}
    return hashlib.sha256(_json_dump(material, sort_keys=True).encode("utf-8")).hexdigest()


def _normalize_idempotency_key(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    if not normalized:
        raise ValidationError("idempotency key cannot be blank")
    if len(normalized) > 256:
        raise ValidationError("idempotency key cannot exceed 256 characters")
    return normalized


@dataclass(frozen=True)
class JobRecord:
    job_id: str
    task_name: str
    status: str
    payload: dict[str, Any]
    idempotency_key: str | None
    payload_fingerprint: str
    result: Any
    error: dict[str, Any] | None
    attempt_count: int
    max_attempts: int
    request_id: str
    created_at: str
    updated_at: str
    execution_token: str | None = None
    lease_expires_at: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "task_name": self.task_name,
            "status": self.status,
            "payload": self.payload,
            "idempotency_key": self.idempotency_key,
            "result": self.result,
            "error": self.error,
            "attempt_count": self.attempt_count,
            "max_attempts": self.max_attempts,
            "request_id": self.request_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class EventRecord:
    event_id: int
    job_id: str
    event_type: str
    payload: dict[str, Any]
    created_at: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "job_id": self.job_id,
            "event_type": self.event_type,
            "payload": self.payload,
            "created_at": self.created_at,
        }


# ---------------------------------------------------------------------------
# Versioned schema migrations (REL-04)
#
# Each component owns an ordered tuple of migrations.  Applied versions are
# recorded in ``schema_migrations`` (component, version, name, checksum,
# method, applied_at).  Startup applies missing versions idempotently inside
# one serialized transaction.  A database that already holds the baseline
# tables but has no migration record (created by the pre-migration inline
# DDL) is detected and *stamped* at 0001: no table is dropped or recreated,
# only missing columns/indexes from the baseline are added.  A database that
# records a version this code does not know, or a migration whose checksum
# changed, fails startup (fail closed).
# ---------------------------------------------------------------------------


class MigrationError(RuntimeError):
    """The database schema cannot be brought to the version this code expects."""


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    statements: tuple[str, ...]
    # SQLite only: (table, column, type) to add when missing.  Used by the
    # baseline so that legacy databases created before the lease columns
    # existed are stamped correctly.
    ensure_columns: tuple[tuple[str, str, str], ...] = ()

    @property
    def checksum(self) -> str:
        material = _json_dump(
            {"name": self.name, "statements": [" ".join(s.split()) for s in self.statements],
             "ensure_columns": [list(item) for item in self.ensure_columns]},
            sort_keys=True,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()


JOBS_COMPONENT = "jobs"

JOBS_SQLITE_MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        name="0001_baseline_jobs_and_events",
        statements=(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                task_name TEXT NOT NULL,
                status TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                idempotency_key TEXT UNIQUE,
                payload_fingerprint TEXT NOT NULL,
                result_json TEXT,
                error_json TEXT,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL,
                request_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                execution_token TEXT,
                lease_expires_at TEXT
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_jobs_status_updated_at ON jobs(status, updated_at)",
            """
            CREATE TABLE IF NOT EXISTS job_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_job_events_job_id_event_id ON job_events(job_id, event_id)",
        ),
        ensure_columns=(("jobs", "execution_token", "TEXT"), ("jobs", "lease_expires_at", "TEXT")),
    ),
)

JOBS_POSTGRES_MIGRATIONS: tuple[Migration, ...] = (
    Migration(
        version=1,
        name="0001_baseline_jobs_and_events",
        statements=(
            "CREATE TABLE IF NOT EXISTS market_agent_jobs (job_id TEXT PRIMARY KEY, task_name TEXT NOT NULL, status TEXT NOT NULL, payload_json JSONB NOT NULL, idempotency_key TEXT UNIQUE, payload_fingerprint TEXT NOT NULL, result_json JSONB, error_json JSONB, attempt_count INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL, request_id TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL, updated_at TIMESTAMPTZ NOT NULL)",
            "ALTER TABLE market_agent_jobs ADD COLUMN IF NOT EXISTS execution_token TEXT",
            "ALTER TABLE market_agent_jobs ADD COLUMN IF NOT EXISTS lease_expires_at TIMESTAMPTZ",
            "CREATE INDEX IF NOT EXISTS market_agent_jobs_status_idx ON market_agent_jobs (task_name, status, created_at)",
            "CREATE TABLE IF NOT EXISTS market_agent_job_events (event_id BIGSERIAL PRIMARY KEY, job_id TEXT NOT NULL REFERENCES market_agent_jobs(job_id) ON DELETE CASCADE, event_type TEXT NOT NULL, payload_json JSONB NOT NULL, created_at TIMESTAMPTZ NOT NULL)",
            "CREATE INDEX IF NOT EXISTS market_agent_job_events_job_idx ON market_agent_job_events (job_id, event_id)",
        ),
    ),
)

# Tables whose presence (without a schema_migrations record) marks a database
# created by the pre-migration inline DDL.
_LEGACY_BASELINE_TABLES = {
    ("sqlite", JOBS_COMPONENT): ("jobs",),
    ("postgres", JOBS_COMPONENT): ("market_agent_jobs",),
}

_SQLITE_SCHEMA_MIGRATIONS_DDL = (
    "CREATE TABLE IF NOT EXISTS schema_migrations ("
    "component TEXT NOT NULL, version INTEGER NOT NULL, name TEXT NOT NULL, "
    "checksum TEXT NOT NULL, method TEXT NOT NULL, applied_at TEXT NOT NULL, "
    "PRIMARY KEY (component, version))"
)
_POSTGRES_SCHEMA_MIGRATIONS_DDL = (
    "CREATE TABLE IF NOT EXISTS schema_migrations ("
    "component TEXT NOT NULL, version INTEGER NOT NULL, name TEXT NOT NULL, "
    "checksum TEXT NOT NULL, method TEXT NOT NULL, applied_at TIMESTAMPTZ NOT NULL, "
    "PRIMARY KEY (component, version))"
)
# Constant key for pg_advisory_xact_lock so concurrent workers migrate serially.
_POSTGRES_MIGRATION_LOCK_KEY = 0x6D61_6D69_6772  # "mamigr"


def _validate_migration_plan(migrations: tuple[Migration, ...]) -> tuple[Migration, ...]:
    ordered = tuple(sorted(migrations, key=lambda item: item.version))
    versions = [item.version for item in ordered]
    if not ordered or versions != list(range(1, len(ordered) + 1)):
        raise MigrationError(f"migration versions must be contiguous from 1, got {versions}")
    return ordered


def _check_applied(component: str, applied: dict[int, str], ordered: tuple[Migration, ...]) -> None:
    known = {item.version: item for item in ordered}
    unknown = sorted(version for version in applied if version not in known)
    if unknown:
        raise MigrationError(
            f"{component} schema has versions {unknown} unknown to this code "
            f"(latest known {ordered[-1].version}); refusing to start against a newer schema"
        )
    for version, checksum in applied.items():
        if known[version].checksum != checksum:
            raise MigrationError(
                f"{component} migration {known[version].name} was modified after it was applied "
                "(checksum mismatch); add a new migration instead of editing an applied one"
            )


def apply_sqlite_migrations(
    connection: sqlite3.Connection,
    component: str,
    migrations: tuple[Migration, ...],
) -> list[tuple[int, str]]:
    """Apply missing migrations; returns [(version, method)] for this call."""
    ordered = _validate_migration_plan(migrations)
    performed: list[tuple[int, str]] = []
    connection.execute("BEGIN IMMEDIATE")
    try:
        connection.execute(_SQLITE_SCHEMA_MIGRATIONS_DDL)
        applied = {
            int(row[0]): str(row[1])
            for row in connection.execute(
                "SELECT version, checksum FROM schema_migrations WHERE component = ?", (component,)
            )
        }
        _check_applied(component, applied, ordered)
        legacy_tables = _LEGACY_BASELINE_TABLES.get(("sqlite", component), ())
        legacy = not applied and bool(legacy_tables) and all(
            connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
            ).fetchone() is not None
            for table in legacy_tables
        )
        for migration in ordered:
            if migration.version in applied:
                continue
            method = "stamped" if legacy and migration.version == 1 else "applied"
            for statement in migration.statements:
                connection.execute(statement)
            for table, column, column_type in migration.ensure_columns:
                columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
                if column not in columns:
                    connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_type}")
            connection.execute(
                "INSERT INTO schema_migrations(component, version, name, checksum, method, applied_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (component, migration.version, migration.name, migration.checksum, method, _utc_now()),
            )
            performed.append((migration.version, method))
        connection.execute("COMMIT")
    except BaseException:
        with suppress(sqlite3.Error):
            connection.execute("ROLLBACK")
        raise
    return performed


def apply_postgres_migrations(cursor: Any, component: str, migrations: tuple[Migration, ...]) -> list[tuple[int, str]]:
    """Apply missing migrations on an open transaction cursor (caller commits)."""
    ordered = _validate_migration_plan(migrations)
    performed: list[tuple[int, str]] = []
    cursor.execute("SELECT pg_advisory_xact_lock(%s)", (_POSTGRES_MIGRATION_LOCK_KEY,))
    cursor.execute(_POSTGRES_SCHEMA_MIGRATIONS_DDL)
    cursor.execute("SELECT version, checksum FROM schema_migrations WHERE component = %s", (component,))
    applied: dict[int, str] = {}
    while True:
        row = cursor.fetchone()
        if row is None:
            break
        applied[int(row[0])] = str(row[1])
    _check_applied(component, applied, ordered)
    legacy = False
    legacy_tables = _LEGACY_BASELINE_TABLES.get(("postgres", component), ())
    if not applied and legacy_tables:
        legacy = True
        for table in legacy_tables:
            cursor.execute("SELECT to_regclass(%s) IS NOT NULL", (table,))
            row = cursor.fetchone()
            if not (row is not None and bool(row[0])):
                legacy = False
                break
    for migration in ordered:
        if migration.version in applied:
            continue
        method = "stamped" if legacy and migration.version == 1 else "applied"
        for statement in migration.statements:
            cursor.execute(statement)
        cursor.execute(
            "INSERT INTO schema_migrations(component, version, name, checksum, method, applied_at) "
            "VALUES (%s, %s, %s, %s, %s, now())",
            (component, migration.version, migration.name, migration.checksum, method),
        )
        performed.append((migration.version, method))
    return performed


class JobRepository:
    _allowed_transitions = {
        "accepted": {"running", "failed"},
        "running": {"accepted", "succeeded", "failed"},
        "succeeded": set(),
        "failed": set(),
    }

    def __init__(self, database_path: str | Path) -> None:
        raw_path = str(database_path)
        self._lock = threading.RLock()
        self._uses_uri = raw_path == ":memory:"
        self._anchor_connection: sqlite3.Connection | None = None
        if self._uses_uri:
            self._database_target = f"file:market_agent_backend_{uuid.uuid4().hex}?mode=memory&cache=shared"
            self._anchor_connection = self._connect()
        else:
            database_file = Path(raw_path)
            database_file.parent.mkdir(parents=True, exist_ok=True)
            self._database_target = str(database_file)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self._database_target,
            timeout=10.0,
            isolation_level=None,
            check_same_thread=False,
            uri=self._uses_uri,
        )
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA busy_timeout = 10000")
            if not self._uses_uri:
                connection.execute("PRAGMA journal_mode = WAL")
                connection.execute("PRAGMA synchronous = NORMAL")
            return connection
        except BaseException:
            connection.close()
            raise

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            apply_sqlite_migrations(connection, JOBS_COMPONENT, JOBS_SQLITE_MIGRATIONS)
        finally:
            connection.close()

    def schema_versions(self) -> list[tuple[int, str, str]]:
        """Applied (version, name, method) rows for the jobs component."""
        connection = self._connect()
        try:
            return [
                (int(row["version"]), str(row["name"]), str(row["method"]))
                for row in connection.execute(
                    "SELECT version, name, method FROM schema_migrations WHERE component = ? ORDER BY version",
                    (JOBS_COMPONENT,),
                )
            ]
        finally:
            connection.close()

    @staticmethod
    def _to_job(row: sqlite3.Row) -> JobRecord:
        return JobRecord(
            job_id=str(row["job_id"]),
            task_name=str(row["task_name"]),
            status=str(row["status"]),
            payload=dict(_json_load(row["payload_json"]) or {}),
            idempotency_key=row["idempotency_key"],
            payload_fingerprint=str(row["payload_fingerprint"]),
            result=_json_load(row["result_json"]),
            error=_json_load(row["error_json"]),
            attempt_count=int(row["attempt_count"]),
            max_attempts=int(row["max_attempts"]),
            request_id=str(row["request_id"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            execution_token=row["execution_token"],
            lease_expires_at=row["lease_expires_at"],
        )

    @staticmethod
    def _to_event(row: sqlite3.Row) -> EventRecord:
        return EventRecord(
            event_id=int(row["event_id"]),
            job_id=str(row["job_id"]),
            event_type=str(row["event_type"]),
            payload=dict(_json_load(row["payload_json"]) or {}),
            created_at=str(row["created_at"]),
        )

    def _transaction(self, operation: Callable[[sqlite3.Connection], T]) -> T:
        with self._lock:
            connection = self._connect()
            transaction_started = False
            try:
                connection.execute("BEGIN IMMEDIATE")
                transaction_started = True
                result = operation(connection)
                connection.execute("COMMIT")
                transaction_started = False
                return result
            except BaseException:
                if transaction_started:
                    with suppress(sqlite3.Error):
                        connection.execute("ROLLBACK")
                raise
            finally:
                connection.close()

    @staticmethod
    def _append_event(connection: sqlite3.Connection, job_id: str, event_type: str, payload: dict[str, Any]) -> None:
        connection.execute(
            "INSERT INTO job_events(job_id, event_type, payload_json, created_at) VALUES (?, ?, ?, ?)",
            (job_id, event_type, _json_dump(payload), _utc_now()),
        )

    @staticmethod
    def _validate_existing_job(existing: JobRecord, task_name: str, fingerprint: str) -> None:
        if existing.task_name != task_name or existing.payload_fingerprint != fingerprint:
            raise IdempotencyConflictError(
                "idempotency key was already used with a different task or payload",
                {"job_id": existing.job_id},
            )

    def find_idempotent_job(
        self,
        task_name: str,
        payload: dict[str, Any],
        idempotency_key: str | None,
    ) -> JobRecord | None:
        normalized_key = _normalize_idempotency_key(idempotency_key)
        if normalized_key is None:
            return None
        fingerprint = _payload_fingerprint(dict(payload or {}))
        connection = self._connect()
        try:
            row = connection.execute("SELECT * FROM jobs WHERE idempotency_key = ?", (normalized_key,)).fetchone()
            if row is None:
                return None
            existing = self._to_job(row)
            self._validate_existing_job(existing, str(task_name), fingerprint)
            return existing
        finally:
            connection.close()

    def create_or_get_job(
        self,
        task_name: str,
        payload: dict[str, Any],
        idempotency_key: str | None,
        max_attempts: int,
        request_id: str,
    ) -> tuple[JobRecord, bool]:
        normalized_payload = dict(payload or {})
        normalized_key = _normalize_idempotency_key(idempotency_key)
        fingerprint = _payload_fingerprint(normalized_payload)

        def operation(connection: sqlite3.Connection) -> tuple[JobRecord, bool]:
            if normalized_key:
                row = connection.execute("SELECT * FROM jobs WHERE idempotency_key = ?", (normalized_key,)).fetchone()
                if row is not None:
                    existing = self._to_job(row)
                    self._validate_existing_job(existing, task_name, fingerprint)
                    return existing, True
            now = _utc_now()
            job_id = uuid.uuid4().hex
            connection.execute(
                """
                INSERT INTO jobs(
                    job_id, task_name, status, payload_json, idempotency_key, payload_fingerprint,
                    result_json, error_json, attempt_count, max_attempts, request_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, 0, ?, ?, ?, ?)
                """,
                (job_id, task_name, "accepted", _json_dump(normalized_payload), normalized_key, fingerprint, int(max_attempts), request_id, now, now),
            )
            self._append_event(connection, job_id, "task_accepted", {"task_name": task_name, "request_id": request_id})
            row = connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._to_job(row), False

        return self._transaction(operation)

    def list_recoverable_jobs(self, task_name: str, limit: int = 1000) -> list[JobRecord]:
        connection = self._connect()
        try:
            rows = connection.execute(
                """
                SELECT * FROM jobs
                WHERE task_name = ? AND status IN (?, ?)
                  AND (execution_token IS NULL OR lease_expires_at IS NULL OR lease_expires_at <= ?)
                ORDER BY created_at ASC
                LIMIT ?
                """,
                (str(task_name), "accepted", "running", _utc_now(), max(1, min(int(limit), 10000))),
            ).fetchall()
            return [self._to_job(row) for row in rows]
        finally:
            connection.close()

    def get_job(self, job_id: str) -> JobRecord | None:
        connection = self._connect()
        try:
            row = connection.execute("SELECT * FROM jobs WHERE job_id = ?", (str(job_id),)).fetchone()
            return None if row is None else self._to_job(row)
        finally:
            connection.close()

    def get_job_by_idempotency_key(self, idempotency_key: str) -> JobRecord | None:
        normalized_key = _normalize_idempotency_key(idempotency_key)
        if normalized_key is None:
            return None
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM jobs WHERE idempotency_key = ?",
                (normalized_key,),
            ).fetchone()
            return None if row is None else self._to_job(row)
        finally:
            connection.close()

    def claim_job(
        self,
        job_id: str,
        execution_token: str,
        lease_seconds: float,
        *,
        recovery: bool = False,
    ) -> JobRecord | None:
        now = _utc_now()
        deadline = _lease_deadline(now, execution_token, lease_seconds)

        def operation(connection: sqlite3.Connection) -> JobRecord | None:
            statuses = ("accepted", "running") if recovery else ("accepted",)
            placeholders = ",".join("?" for _ in statuses)
            recovered_status = "CASE WHEN status = 'running' THEN 'accepted' ELSE status END" if recovery else "status"
            cursor = connection.execute(
                f"""
                UPDATE jobs
                SET status = {recovered_status}, execution_token = ?, lease_expires_at = ?, updated_at = ?
                WHERE job_id = ? AND status IN ({placeholders})
                  AND (execution_token IS NULL OR lease_expires_at IS NULL OR lease_expires_at <= ?)
                """,
                (execution_token, deadline, now, str(job_id), *statuses, now),
            )
            if cursor.rowcount != 1:
                return None
            if recovery:
                self._append_event(connection, str(job_id), "task_recovery_queued", {})
            row = connection.execute("SELECT * FROM jobs WHERE job_id = ?", (str(job_id),)).fetchone()
            return self._to_job(row)

        return self._transaction(operation)

    def renew_job_lease(self, job_id: str, execution_token: str, lease_seconds: float) -> bool:
        now = _utc_now()
        deadline = _lease_deadline(now, execution_token, lease_seconds)

        def operation(connection: sqlite3.Connection) -> bool:
            cursor = connection.execute(
                """
                UPDATE jobs SET lease_expires_at = ?, updated_at = ?
                WHERE job_id = ? AND execution_token = ? AND lease_expires_at > ?
                  AND status IN ('accepted', 'running')
                """,
                (deadline, now, str(job_id), execution_token, now),
            )
            return cursor.rowcount == 1

        return self._transaction(operation)

    def release_job_lease(self, job_id: str, execution_token: str) -> bool:
        if not isinstance(execution_token, str) or not execution_token.strip():
            raise ValueError("execution_token is required")

        def operation(connection: sqlite3.Connection) -> bool:
            cursor = connection.execute(
                """
                UPDATE jobs SET execution_token = NULL, lease_expires_at = NULL, updated_at = ?
                WHERE job_id = ? AND execution_token = ?
                  AND status IN ('accepted', 'running')
                """,
                (_utc_now(), str(job_id), execution_token),
            )
            return cursor.rowcount == 1

        return self._transaction(operation)

    def _transition(
        self,
        job_id: str,
        target_status: str,
        event_type: str,
        event_payload: dict[str, Any],
        *,
        result: Any = None,
        error: dict[str, Any] | None = None,
        attempt_count: int | None = None,
        execution_token: str | None = None,
    ) -> JobRecord:
        def operation(connection: sqlite3.Connection) -> JobRecord:
            row = connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            current = self._to_job(row)
            if target_status not in self._allowed_transitions.get(current.status, set()):
                raise RuntimeError(f"invalid job state transition: {current.status} -> {target_status}")
            now = _utc_now()
            _check_lease(current, execution_token, now)
            terminal = target_status in {"succeeded", "failed"}
            connection.execute(
                """
                UPDATE jobs
                SET status = ?, result_json = ?, error_json = ?, attempt_count = ?, updated_at = ?,
                    execution_token = ?, lease_expires_at = ?
                WHERE job_id = ?
                """,
                (
                    target_status,
                    _json_dump(result) if target_status == "succeeded" else None,
                    _json_dump(error) if target_status == "failed" else None,
                    current.attempt_count if attempt_count is None else int(attempt_count),
                    now,
                    None if terminal else current.execution_token,
                    None if terminal else current.lease_expires_at,
                    job_id,
                ),
            )
            self._append_event(connection, job_id, event_type, event_payload)
            updated = connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return self._to_job(updated)

        return self._transaction(operation)

    def mark_running(self, job_id: str, attempt_count: int, *, execution_token: str | None = None) -> JobRecord:
        return self._transition(
            str(job_id),
            "running",
            "task_started",
            {"attempt": int(attempt_count)},
            attempt_count=attempt_count,
            execution_token=execution_token,
        )

    def mark_retry_scheduled(self, job_id: str, payload: dict[str, Any], *, execution_token: str | None = None) -> JobRecord:
        return self._transition(str(job_id), "accepted", "task_retry_scheduled", dict(payload or {}), execution_token=execution_token)

    def mark_recovery_queued(self, job_id: str, payload: dict[str, Any], *, execution_token: str | None = None) -> JobRecord:
        return self._transition(str(job_id), "accepted", "task_recovery_queued", dict(payload or {}), execution_token=execution_token)

    def mark_succeeded(self, job_id: str, result: Any, *, execution_token: str | None = None) -> JobRecord:
        return self._transition(str(job_id), "succeeded", "task_succeeded", {"result": result}, result=result, execution_token=execution_token)

    def mark_failed(self, job_id: str, error: dict[str, Any], *, execution_token: str | None = None) -> JobRecord:
        return self._transition(str(job_id), "failed", "task_failed", {"error": error}, error=error, execution_token=execution_token)

    def append_event(self, job_id: str, event_type: str, payload: dict[str, Any]) -> None:
        def operation(connection: sqlite3.Connection) -> None:
            row = connection.execute("SELECT job_id FROM jobs WHERE job_id = ?", (str(job_id),)).fetchone()
            if row is None:
                raise KeyError(job_id)
            self._append_event(connection, str(job_id), event_type, dict(payload or {}))

        self._transaction(operation)

    def list_events(self, job_id: str, limit: int = 100) -> list[EventRecord]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT * FROM job_events WHERE job_id = ? ORDER BY event_id ASC LIMIT ?",
                (str(job_id), max(1, min(int(limit), 1000))),
            ).fetchall()
            return [self._to_event(row) for row in rows]
        finally:
            connection.close()

    def healthcheck(self) -> bool:
        connection = self._connect()
        try:
            return connection.execute("SELECT 1").fetchone()[0] == 1
        finally:
            connection.close()

    def close(self) -> None:
        if self._anchor_connection is not None:
            self._anchor_connection.close()
            self._anchor_connection = None


class PostgresJobRepository:
    """Shared PostgreSQL job/event projection used by multi-process workers."""

    _columns = (
        "job_id", "task_name", "status", "payload_json", "idempotency_key",
        "payload_fingerprint", "result_json", "error_json", "attempt_count",
        "max_attempts", "request_id", "created_at", "updated_at",
        "execution_token", "lease_expires_at",
    )
    _allowed_transitions = JobRepository._allowed_transitions
    _select_columns = (
        "job_id,task_name,status,payload_json,idempotency_key,payload_fingerprint,"
        "result_json,error_json,attempt_count,max_attempts,request_id,created_at,updated_at,"
        "execution_token,lease_expires_at"
    )

    def __init__(self, connection_factory: Callable[[], Any]) -> None:
        if not callable(connection_factory):
            raise TypeError("a PostgreSQL connection factory is required")
        self._factory = connection_factory

    def migrate(self) -> list[tuple[int, str]]:
        with self._transaction() as cursor:
            return apply_postgres_migrations(cursor, JOBS_COMPONENT, JOBS_POSTGRES_MIGRATIONS)

    @staticmethod
    def _to_job(row: Any) -> JobRecord:
        values = dict(zip(PostgresJobRepository._columns, tuple(row)))
        return JobRecord(
            job_id=str(values["job_id"]), task_name=str(values["task_name"]), status=str(values["status"]),
            payload=dict(_json_load(values["payload_json"]) or {}), idempotency_key=values["idempotency_key"],
            payload_fingerprint=str(values["payload_fingerprint"]), result=_json_load(values["result_json"]),
            error=_json_load(values["error_json"]), attempt_count=int(values["attempt_count"]),
            max_attempts=int(values["max_attempts"]), request_id=str(values["request_id"]),
            created_at=str(values["created_at"]), updated_at=str(values["updated_at"]),
            execution_token=values["execution_token"],
            lease_expires_at=None if values["lease_expires_at"] is None else str(values["lease_expires_at"]),
        )

    @staticmethod
    def _to_event(row: Any) -> EventRecord:
        return EventRecord(event_id=int(row[0]), job_id=str(row[1]), event_type=str(row[2]),
                           payload=dict(_json_load(row[3]) or {}), created_at=str(row[4]))

    def _transaction(self):
        from contextlib import contextmanager

        @contextmanager
        def transaction():
            connection = self._factory()
            cursor = connection.cursor()
            try:
                yield cursor
                connection.commit()
            except Exception:
                connection.rollback()
                raise
            finally:
                cursor.close()
                connection.close()
        return transaction()

    def _cursor(self):
        from contextlib import contextmanager

        @contextmanager
        def cursor_context():
            connection = self._factory()
            cursor = connection.cursor()
            try:
                yield cursor
            finally:
                cursor.close()
                connection.close()
        return cursor_context()

    @staticmethod
    def _select(cursor: Any, job_id: str, *, for_update: bool = False) -> JobRecord | None:
        query = f"SELECT {PostgresJobRepository._select_columns} FROM market_agent_jobs WHERE job_id = %s"
        if for_update:
            query += " FOR UPDATE"
        cursor.execute(query, (job_id,))
        row = cursor.fetchone()
        return None if row is None else PostgresJobRepository._to_job(row)

    def healthcheck(self) -> bool:
        with self._cursor() as cursor:
            cursor.execute("SELECT 1")
            row = cursor.fetchone()
        return bool(row and row[0] == 1)

    def find_idempotent_job(self, task_name: str, payload: dict[str, Any], idempotency_key: str | None) -> JobRecord | None:
        key = _normalize_idempotency_key(idempotency_key)
        if key is None:
            return None
        with self._cursor() as cursor:
            cursor.execute(f"SELECT {self._select_columns} FROM market_agent_jobs WHERE idempotency_key = %s", (key,))
            row = cursor.fetchone()
        if row is None:
            return None
        existing = self._to_job(row)
        JobRepository._validate_existing_job(existing, task_name, _payload_fingerprint(dict(payload or {})))
        return existing

    def create_or_get_job(self, task_name: str, payload: dict[str, Any], idempotency_key: str | None, max_attempts: int, request_id: str) -> tuple[JobRecord, bool]:
        normalized_payload, key = dict(payload or {}), _normalize_idempotency_key(idempotency_key)
        fingerprint = _payload_fingerprint(normalized_payload)
        with self._transaction() as cursor:
            now = _utc_now()
            job_id = uuid.uuid4().hex
            cursor.execute(
                "INSERT INTO market_agent_jobs (job_id,task_name,status,payload_json,idempotency_key,payload_fingerprint,result_json,error_json,attempt_count,max_attempts,request_id,created_at,updated_at) "
                "VALUES (%s,%s,%s,%s::jsonb,%s,%s,NULL,NULL,0,%s,%s,%s,%s) "
                f"ON CONFLICT (idempotency_key) DO NOTHING RETURNING {self._select_columns}",
                (job_id, task_name, "accepted", _json_dump(normalized_payload), key, fingerprint,
                 int(max_attempts), str(request_id or ""), now, now),
            )
            row = cursor.fetchone()
            if row is None:
                if key is None:
                    raise RuntimeError("PostgreSQL job insert returned no row")
                cursor.execute(
                    f"SELECT {self._select_columns} FROM market_agent_jobs WHERE idempotency_key = %s FOR UPDATE",
                    (key,),
                )
                row = cursor.fetchone()
                if row is None:
                    raise RuntimeError("PostgreSQL idempotency conflict could not be resolved")
                existing = self._to_job(row)
                JobRepository._validate_existing_job(existing, task_name, fingerprint)
                return existing, True
            created = self._to_job(row)
            self._append_event(cursor, job_id, "task_accepted", {"task_name": task_name, "request_id": request_id})
            return created, False

    def list_recoverable_jobs(self, task_name: str, limit: int = 1000) -> list[JobRecord]:
        with self._cursor() as cursor:
            cursor.execute(
                f"SELECT {self._select_columns} FROM market_agent_jobs "
                "WHERE task_name = %s AND status IN ('accepted','running') "
                "AND (execution_token IS NULL OR lease_expires_at IS NULL OR lease_expires_at <= clock_timestamp()) "
                "ORDER BY created_at ASC LIMIT %s",
                (str(task_name), max(1, min(int(limit), 10000))),
            )
            return [self._to_job(row) for row in cursor.fetchall()]

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._cursor() as cursor:
            return self._select(cursor, str(job_id))

    def get_job_by_idempotency_key(self, idempotency_key: str) -> JobRecord | None:
        key = _normalize_idempotency_key(idempotency_key)
        if key is None:
            return None
        with self._cursor() as cursor:
            cursor.execute(f"SELECT {self._select_columns} FROM market_agent_jobs WHERE idempotency_key = %s", (key,))
            row = cursor.fetchone()
        return None if row is None else self._to_job(row)

    def claim_job(
        self,
        job_id: str,
        execution_token: str,
        lease_seconds: float,
        *,
        recovery: bool = False,
    ) -> JobRecord | None:
        seconds = _validate_lease(execution_token, lease_seconds)
        statuses = "('accepted','running')" if recovery else "('accepted')"
        recovered_status = "CASE WHEN status = 'running' THEN 'accepted' ELSE status END" if recovery else "status"
        with self._transaction() as cursor:
            cursor.execute(
                f"UPDATE market_agent_jobs SET status = {recovered_status}, execution_token = %s, "
                "lease_expires_at = clock_timestamp() + (%s * INTERVAL '1 second'), "
                "updated_at = CURRENT_TIMESTAMP "
                f"WHERE job_id = %s AND status IN {statuses} "
                "AND (execution_token IS NULL OR lease_expires_at IS NULL OR lease_expires_at <= clock_timestamp()) "
                f"RETURNING {self._select_columns}",
                (execution_token, seconds, str(job_id)),
            )
            row = cursor.fetchone()
            if row is not None and recovery:
                self._append_event(cursor, str(job_id), "task_recovery_queued", {})
        return None if row is None else self._to_job(row)

    def renew_job_lease(self, job_id: str, execution_token: str, lease_seconds: float) -> bool:
        seconds = _validate_lease(execution_token, lease_seconds)
        with self._transaction() as cursor:
            cursor.execute(
                "UPDATE market_agent_jobs "
                "SET lease_expires_at = clock_timestamp() + (%s * INTERVAL '1 second'), updated_at = CURRENT_TIMESTAMP "
                "WHERE job_id = %s AND execution_token = %s AND lease_expires_at > clock_timestamp() "
                "AND status IN ('accepted','running') RETURNING job_id",
                (seconds, str(job_id), execution_token),
            )
            return cursor.fetchone() is not None

    def release_job_lease(self, job_id: str, execution_token: str) -> bool:
        if not isinstance(execution_token, str) or not execution_token.strip():
            raise ValueError("execution_token is required")
        with self._transaction() as cursor:
            cursor.execute(
                "UPDATE market_agent_jobs SET execution_token = NULL, lease_expires_at = NULL, "
                "updated_at = CURRENT_TIMESTAMP WHERE job_id = %s AND execution_token = %s "
                "AND status IN ('accepted','running') RETURNING job_id",
                (str(job_id), execution_token),
            )
            return cursor.fetchone() is not None

    def _transition(
        self,
        job_id: str,
        target: str,
        event: str,
        payload: dict[str, Any],
        *,
        result: Any = None,
        error: dict[str, Any] | None = None,
        attempt_count: int | None = None,
        execution_token: str | None = None,
    ) -> JobRecord:
        with self._transaction() as cursor:
            current = self._select(cursor, str(job_id), for_update=True)
            if current is None:
                raise KeyError(job_id)
            if target not in self._allowed_transitions.get(current.status, set()):
                raise RuntimeError(f"invalid job state transition: {current.status} -> {target}")
            terminal = target in {"succeeded", "failed"}
            cursor.execute(
                f"UPDATE market_agent_jobs SET status=%s,result_json=%s::jsonb,error_json=%s::jsonb,"
                "attempt_count=%s,updated_at=CURRENT_TIMESTAMP,"
                "execution_token=CASE WHEN %s THEN NULL ELSE execution_token END,"
                "lease_expires_at=CASE WHEN %s THEN NULL ELSE lease_expires_at END "
                "WHERE job_id=%s AND ((execution_token IS NULL AND lease_expires_at IS NULL AND %s IS NULL) "
                "OR (execution_token=%s AND lease_expires_at > clock_timestamp())) "
                f"RETURNING {self._select_columns}",
                (
                    target,
                    _json_dump(result) if target == "succeeded" else "null",
                    _json_dump(error) if target == "failed" else "null",
                    current.attempt_count if attempt_count is None else int(attempt_count),
                    terminal,
                    terminal,
                    str(job_id),
                    execution_token,
                    execution_token,
                ),
            )
            row = cursor.fetchone()
            if row is None:
                raise ExecutionLeaseLostError("job execution lease is lost or expired")
            self._append_event(cursor, str(job_id), event, payload)
            return self._to_job(row)

    def mark_running(self, job_id: str, attempt_count: int, *, execution_token: str | None = None) -> JobRecord:
        return self._transition(job_id, "running", "task_started", {"attempt": int(attempt_count)}, attempt_count=attempt_count, execution_token=execution_token)

    def mark_retry_scheduled(self, job_id: str, payload: dict[str, Any], *, execution_token: str | None = None) -> JobRecord:
        return self._transition(job_id, "accepted", "task_retry_scheduled", dict(payload or {}), execution_token=execution_token)

    def mark_recovery_queued(self, job_id: str, payload: dict[str, Any], *, execution_token: str | None = None) -> JobRecord:
        return self._transition(job_id, "accepted", "task_recovery_queued", dict(payload or {}), execution_token=execution_token)

    def mark_succeeded(self, job_id: str, result: Any, *, execution_token: str | None = None) -> JobRecord:
        return self._transition(job_id, "succeeded", "task_succeeded", {"result": result}, result=result, execution_token=execution_token)

    def mark_failed(self, job_id: str, error: dict[str, Any], *, execution_token: str | None = None) -> JobRecord:
        return self._transition(job_id, "failed", "task_failed", {"error": error}, error=error, execution_token=execution_token)

    @staticmethod
    def _append_event(cursor: Any, job_id: str, event_type: str, payload: dict[str, Any]) -> None:
        cursor.execute("INSERT INTO market_agent_job_events(job_id,event_type,payload_json,created_at) VALUES (%s,%s,%s::jsonb,%s)", (job_id, event_type, _json_dump(payload), _utc_now()))

    def append_event(self, job_id: str, event_type: str, payload: dict[str, Any]) -> None:
        with self._transaction() as cursor:
            if self._select(cursor, str(job_id)) is None:
                raise KeyError(job_id)
            self._append_event(cursor, str(job_id), event_type, dict(payload or {}))

    def list_events(self, job_id: str, limit: int = 100) -> list[EventRecord]:
        with self._cursor() as cursor:
            cursor.execute("SELECT event_id,job_id,event_type,payload_json,created_at FROM market_agent_job_events WHERE job_id = %s ORDER BY event_id ASC LIMIT %s", (str(job_id), max(1, min(int(limit), 1000))))
            return [self._to_event(row) for row in cursor.fetchall()]

    def close(self) -> None:
        return None
