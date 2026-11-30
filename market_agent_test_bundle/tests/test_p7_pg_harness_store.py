"""REL-04: the shared Harness event store on PostgreSQL, its migration and the connection pool.

Offline the store runs against a fake psycopg connection that executes the
store's SQL on SQLite (placeholders and PostgreSQL-only statements are
translated; the append-only trigger and row locks are PostgreSQL features and
are tested only against a real server). Set ``TEST_POSTGRES_DSN`` to run the
same contract against a real PostgreSQL.
"""
from __future__ import annotations

import os
import re
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from market_agent import postgres_pool
from market_agent.postgres_pool import BoundedConnectionPool, PoolTimeout
from market_agent.workflow_session import (
    HARNESS_POSTGRES_MIGRATION_STATEMENTS,
    LeaseConflictError,
    OptimisticConcurrencyError,
    PostgresHarnessEventStore,
    SQLiteHarnessEventStore,
    harness_event_store_from_environment,
)
from test_workflow_session import audit_event, run_event, work_event

ROOT = Path(__file__).resolve().parents[2]


class _FakeCursor:
    _SKIP = ("CREATE OR REPLACE FUNCTION", "CREATE TRIGGER", "DROP TRIGGER")

    def __init__(self, connection: "FakePgConnection") -> None:
        self._connection = connection
        self._cursor = connection.sqlite.cursor()
        self._rows: list = []

    def execute(self, sql: str, params: Any = None) -> None:
        text = " ".join(str(sql).split())
        self._connection.statements.append(text)
        if text.upper().startswith(self._SKIP):
            self._rows = []
            return
        if text.startswith("SELECT pg_advisory_xact_lock"):
            self._rows = [(None,)]
            return
        text = text.replace(" FOR UPDATE", "").replace("now()", "CURRENT_TIMESTAMP").replace("%s", "?")
        text = re.sub(r"to_regclass\(\?\) IS NOT NULL",
                      "EXISTS (SELECT 1 FROM sqlite_master WHERE name = ?)", text)
        self._connection.begin()
        self._cursor.execute(text, tuple(params or ()))
        self._rows = list(self._cursor.fetchall())

    def fetchone(self) -> Any:
        return self._rows.pop(0) if self._rows else None

    def fetchall(self) -> list:
        rows, self._rows = self._rows, []
        return rows

    def close(self) -> None:
        self._cursor.close()


class FakePgConnection:
    """psycopg-shaped connection over a shared SQLite file (BEGIN IMMEDIATE stands in for row locks)."""

    opened = 0

    def __init__(self, path: Path) -> None:
        FakePgConnection.opened += 1
        self.sqlite = sqlite3.connect(str(path), timeout=30.0, isolation_level=None, check_same_thread=False)
        self.closed = False
        self.statements: list = []
        self._in_transaction = False

    def begin(self) -> None:
        if not self._in_transaction:
            self.sqlite.execute("BEGIN IMMEDIATE")
            self._in_transaction = True

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self)

    def commit(self) -> None:
        if self._in_transaction:
            self.sqlite.execute("COMMIT")
            self._in_transaction = False

    def rollback(self) -> None:
        if self._in_transaction:
            self.sqlite.execute("ROLLBACK")
            self._in_transaction = False

    def close(self) -> None:
        self.rollback()
        self.sqlite.close()
        self.closed = True


def _fake_factory(tmp_path: Path):
    path = tmp_path / "fake-postgres.sqlite3"
    return lambda: FakePgConnection(path)


@pytest.fixture(params=["fake", "real"])
def pg_store(request, tmp_path):
    if request.param == "fake":
        yield PostgresHarnessEventStore(_fake_factory(tmp_path), monotonic=lambda: 5.0)
        return
    dsn = os.environ.get("TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("TEST_POSTGRES_DSN is not set")
    import psycopg

    schema = "p7_" + uuid.uuid4().hex[:12]
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(f"CREATE SCHEMA {schema}")

    def connect():
        connection = psycopg.connect(dsn)
        connection.execute(f"SET search_path TO {schema}")
        connection.commit()
        return connection

    try:
        yield PostgresHarnessEventStore(postgres_pool.BoundedConnectionPool(connect, max_size=4).connection,
                                        monotonic=lambda: 5.0)
    finally:
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(f"DROP SCHEMA {schema} CASCADE")


def test_append_load_and_hash_chain(pg_store):
    created = pg_store.append(run_event("run-created"), expected_sequence=0, expected_state_revision=0)
    observed = pg_store.append(audit_event("observed"), expected_sequence=1, expected_state_revision=1)
    assert (created.sequence, created.state_revision) == (1, 1)
    assert (observed.sequence, observed.state_revision) == (2, 1)
    assert observed.previous_event_hash == created.event_hash
    assert pg_store.load("run-1") == (created, observed)
    assert pg_store.snapshot("run-1").sequence == 2


def test_same_events_as_the_sqlite_store(pg_store, tmp_path):
    sqlite_store = SQLiteHarnessEventStore(tmp_path / "s.sqlite3", monotonic=lambda: 5.0)
    for store in (pg_store, sqlite_store):
        store.append(run_event("run-created"), expected_sequence=0, expected_state_revision=0)
        store.append(audit_event("observed"), expected_sequence=1, expected_state_revision=1)
    assert pg_store.load("run-1") == sqlite_store.load("run-1")


def test_optimistic_conflicts_roll_back(pg_store):
    with pytest.raises(OptimisticConcurrencyError):
        pg_store.append(run_event("run-created"), expected_sequence=1, expected_state_revision=0)
    assert pg_store.load("run-1") == ()


def test_concurrent_writers_commit_one_contiguous_sequence(pg_store):
    pg_store.append(run_event("run-created"), expected_sequence=0, expected_state_revision=0)

    def append_with_retry(index: int):
        while True:
            view = pg_store.snapshot("run-1")
            try:
                return pg_store.append(audit_event(f"observed-{index}"), expected_sequence=view.sequence,
                                       expected_state_revision=view.state_revision)
            except OptimisticConcurrencyError:
                continue

    with ThreadPoolExecutor(max_workers=4) as executor:
        committed = list(executor.map(append_with_retry, range(12)))
    assert sorted(event.sequence for event in committed) == list(range(2, 14))
    assert [event.sequence for event in pg_store.load("run-1")] == list(range(1, 14))


def test_leases_fence_stale_holders(pg_store):
    pg_store.append(run_event("run-created"), expected_sequence=0, expected_state_revision=0)
    stale = pg_store.acquire_lease("run-1", "work-1", "attempt-1", "worker-a",
                                   expires_at_monotonic=10.0, expected_lease_epoch=0)
    current = pg_store.acquire_lease("run-1", "work-1", "attempt-2", "worker-b",
                                     expires_at_monotonic=20.0, expected_lease_epoch=1)
    with pytest.raises(LeaseConflictError, match="epoch"):
        pg_store.acquire_lease("run-1", "work-1", "attempt-3", "worker-c",
                               expires_at_monotonic=30.0, expected_lease_epoch=0)
    with pytest.raises(LeaseConflictError, match="fencing"):
        pg_store.append(work_event("stale", stale), expected_sequence=1, expected_state_revision=1, lease=stale)
    with pytest.raises(LeaseConflictError, match="lease proof"):
        pg_store.append(work_event("no-proof", current), expected_sequence=1, expected_state_revision=1)
    committed = pg_store.append(work_event("fresh", current), expected_sequence=1, expected_state_revision=1,
                                lease=current)
    assert (committed.sequence, committed.state_revision) == (2, 2)
    assert pg_store.snapshot("run-1").work_item_states == (("work-1", "leased"),)


def test_expired_lease_is_refused(tmp_path):
    store = PostgresHarnessEventStore(_fake_factory(tmp_path), monotonic=lambda: 11.0)
    store.append(run_event("run-created"), expected_sequence=0, expected_state_revision=0)
    lease = store.acquire_lease("run-1", "work-1", "attempt-1", "worker-a",
                                expires_at_monotonic=10.0, expected_lease_epoch=0)
    with pytest.raises(LeaseConflictError, match="expired"):
        store.append(work_event("expired", lease), expected_sequence=1, expected_state_revision=1, lease=lease)


def test_migration_is_recorded_once_and_matches_the_sql_file(tmp_path):
    factory = _fake_factory(tmp_path)
    store = PostgresHarnessEventStore(factory)
    assert store.migrate() == []  # already applied by the constructor
    connection = factory()
    cursor = connection.cursor()
    cursor.execute("SELECT component, version, name, method FROM schema_migrations")
    assert cursor.fetchall() == [("harness_events", 1, "0001_harness_event_store", "applied")]
    connection.close()
    name, statements = HARNESS_POSTGRES_MIGRATION_STATEMENTS[0]
    text = (ROOT / "migrations" / "postgres" / "harness_events" / f"{name}.sql").read_text(encoding="utf-8")
    body = "\n".join(line for line in text.splitlines() if not line.startswith("--")).strip()
    assert [part.strip() for part in body.split(";\n\n")] == [s for s in statements[:-1]] + [statements[-1] + ";"]


def test_edited_migration_fails_closed(tmp_path, monkeypatch):
    from market_agent import workflow_session
    from market_agent.backend.database import MigrationError

    factory = _fake_factory(tmp_path)
    PostgresHarnessEventStore(factory)
    name, statements = HARNESS_POSTGRES_MIGRATION_STATEMENTS[0]
    monkeypatch.setattr(workflow_session, "HARNESS_POSTGRES_MIGRATION_STATEMENTS",
                        ((name, statements + ("SELECT 1",)),))
    with pytest.raises(MigrationError, match="checksum"):
        PostgresHarnessEventStore(factory)


def test_store_selection_never_falls_back(tmp_path):
    sqlite_store = harness_event_store_from_environment(
        {"MARKET_AGENT_ENVIRONMENT": "development", "MARKET_AGENT_HARNESS_EVENT_STORE_PATH": str(tmp_path / "h.sqlite3")})
    assert isinstance(sqlite_store, SQLiteHarnessEventStore)
    with pytest.raises(ValueError, match="MARKET_AGENT_POSTGRES_DSN"):
        harness_event_store_from_environment({"MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND": "postgres"})
    with pytest.raises(ValueError):
        harness_event_store_from_environment({"MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND": "mysql"})
    pg = harness_event_store_from_environment({"MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND": "postgres"},
                                              connection_factory=_fake_factory(tmp_path))
    assert isinstance(pg, PostgresHarnessEventStore)


# --------------------------------------------------------------------------- pool


class _Conn:
    def __init__(self) -> None:
        self.closed = False
        self.rollbacks = 0
        self.fail_rollback = False

    def rollback(self) -> None:
        self.rollbacks += 1
        if self.fail_rollback:
            raise RuntimeError("connection lost")

    def commit(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def test_pool_reuses_and_bounds_connections():
    created: list = []

    def connect():
        created.append(_Conn())
        return created[-1]

    pool = BoundedConnectionPool(connect, max_size=2, timeout=0.05)
    first = pool.connection()
    first.close()
    second = pool.connection()
    assert second.raw is created[0] and len(created) == 1  # reused, rolled back on return
    assert created[0].rollbacks == 1
    third = pool.connection()
    with pytest.raises(PoolTimeout):
        pool.connection()
    second.close()
    assert pool.connection().raw is created[0]
    third.close()
    assert pool.size <= 2


def test_pool_discards_broken_connections_and_waiters_get_a_slot():
    connections: list = []

    def connect():
        connections.append(_Conn())
        return connections[-1]

    pool = BoundedConnectionPool(connect, max_size=1, timeout=2.0)
    held = pool.connection()
    held.raw.fail_rollback = True
    got: list = []
    waiter = threading.Thread(target=lambda: got.append(pool.connection()))
    waiter.start()
    held.close()  # rollback fails: discarded, the waiter gets a new connection
    waiter.join(timeout=2.0)
    assert got and got[0].raw is connections[1]
    assert connections[0].closed and pool.stats["discarded"] == 1


def test_pooled_store_round_trip(tmp_path):
    FakePgConnection.opened = 0
    pool = BoundedConnectionPool(_fake_factory(tmp_path), max_size=2)
    store = PostgresHarnessEventStore(pool.connection)
    store.append(run_event("run-created"), expected_sequence=0, expected_state_revision=0)
    for index in range(5):
        view = store.snapshot("run-1")
        store.append(audit_event(f"e{index}"), expected_sequence=view.sequence,
                     expected_state_revision=view.state_revision)
    assert len(store.load("run-1")) == 6
    assert FakePgConnection.opened == 1  # one connection served every operation


def test_pooled_connection_factory_is_per_process_and_dsn(monkeypatch):
    made: list = []
    monkeypatch.setattr(postgres_pool, "create_pool", lambda dsn, env=None: made.append(dsn) or
                        BoundedConnectionPool(_Conn))
    postgres_pool.close_pools()
    factory = postgres_pool.pooled_connection_factory("postgresql://example/db")
    postgres_pool.pooled_connection_factory("postgresql://example/db")
    assert made == ["postgresql://example/db"]
    connection = factory()
    connection.close()
    with pytest.raises(ValueError):
        postgres_pool.pooled_connection_factory("")
    postgres_pool.close_pools()


def test_real_postgres_append_only_trigger():
    dsn = os.environ.get("TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("TEST_POSTGRES_DSN is not set")
    import psycopg

    schema = "p7_" + uuid.uuid4().hex[:12]
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(f"CREATE SCHEMA {schema}")
    try:
        def connect():
            connection = psycopg.connect(dsn)
            connection.execute(f"SET search_path TO {schema}")
            connection.commit()
            return connection

        store = PostgresHarnessEventStore(connect)
        store.append(run_event("run-created"), expected_sequence=0, expected_state_revision=0)
        with connect() as connection:
            with pytest.raises(psycopg.Error, match="append-only"):
                connection.execute("UPDATE market_agent_harness_events SET event_json = '{}'")
    finally:
        with psycopg.connect(dsn, autocommit=True) as admin:
            admin.execute(f"DROP SCHEMA {schema} CASCADE")
