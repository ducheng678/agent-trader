"""REL-04: versioned migrations, no silent fallback outside development, backup + restore drill."""
from __future__ import annotations

import importlib.util
import sqlite3
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from market_agent.backend import database
from market_agent.backend.database import (
    JOBS_POSTGRES_MIGRATIONS,
    JOBS_SQLITE_MIGRATIONS,
    JobRepository,
    Migration,
    MigrationError,
    PostgresJobRepository,
    apply_sqlite_migrations,
)

ROOT = Path(__file__).resolve().parents[2]

LEGACY_DDL_WITHOUT_LEASE = """
CREATE TABLE jobs (
    job_id TEXT PRIMARY KEY, task_name TEXT NOT NULL, status TEXT NOT NULL,
    payload_json TEXT NOT NULL, idempotency_key TEXT UNIQUE, payload_fingerprint TEXT NOT NULL,
    result_json TEXT, error_json TEXT, attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL, request_id TEXT NOT NULL, created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE job_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT NOT NULL, event_type TEXT NOT NULL,
    payload_json TEXT NOT NULL, created_at TEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES jobs(job_id) ON DELETE CASCADE
);
INSERT INTO jobs VALUES ('legacy-job', 'task', 'succeeded', '{}', 'key-1', 'fp', NULL, NULL, 1, 3,
                         'req', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00');
INSERT INTO job_events(job_id, event_type, payload_json, created_at)
    VALUES ('legacy-job', 'task_accepted', '{}', '2026-01-01T00:00:00+00:00');
"""


def test_migration_from_empty_database(tmp_path):
    repository = JobRepository(tmp_path / "jobs.sqlite3")
    assert repository.schema_versions() == [(1, "0001_baseline_jobs_and_events", "applied")]
    job, reused = repository.create_or_get_job("task", {"a": 1}, "key", 3, "req")
    assert not reused and job.status == "accepted"
    # Re-running startup is idempotent.
    again = JobRepository(tmp_path / "jobs.sqlite3")
    assert again.schema_versions() == [(1, "0001_baseline_jobs_and_events", "applied")]
    assert again.get_job(job.job_id).job_id == job.job_id


def test_existing_pre_migration_database_is_stamped_not_recreated(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    connection = sqlite3.connect(path)
    connection.executescript(LEGACY_DDL_WITHOUT_LEASE)
    connection.close()

    repository = JobRepository(path)
    assert repository.schema_versions() == [(1, "0001_baseline_jobs_and_events", "stamped")]
    legacy = repository.get_job("legacy-job")
    assert legacy.status == "succeeded" and legacy.execution_token is None
    connection = sqlite3.connect(path)
    columns = {row[1] for row in connection.execute("PRAGMA table_info(jobs)")}
    assert {"execution_token", "lease_expires_at"} <= columns
    assert connection.execute("SELECT COUNT(*) FROM job_events").fetchone()[0] == 1
    connection.close()


def test_new_migrations_apply_in_order_and_unknown_versions_fail_closed(tmp_path):
    path = tmp_path / "jobs.sqlite3"
    JobRepository(path)
    second = Migration(2, "0002_add_note", ("ALTER TABLE jobs ADD COLUMN note TEXT",))
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        assert apply_sqlite_migrations(connection, "jobs", JOBS_SQLITE_MIGRATIONS + (second,)) == [(2, "applied")]
        assert apply_sqlite_migrations(connection, "jobs", JOBS_SQLITE_MIGRATIONS + (second,)) == []
        # Older code against the newer schema refuses to start.
        with pytest.raises(MigrationError, match="unknown to this code"):
            apply_sqlite_migrations(connection, "jobs", JOBS_SQLITE_MIGRATIONS)
        # An applied migration that was edited is refused.
        edited = Migration(2, "0002_add_note", ("ALTER TABLE jobs ADD COLUMN note2 TEXT",))
        with pytest.raises(MigrationError, match="checksum"):
            apply_sqlite_migrations(connection, "jobs", JOBS_SQLITE_MIGRATIONS + (edited,))
    finally:
        connection.close()


def test_failed_migration_rolls_back(tmp_path):
    path = tmp_path / "jobs.sqlite3"
    JobRepository(path)
    broken = Migration(2, "0002_broken", ("CREATE TABLE extra (id INTEGER)", "THIS IS NOT SQL"))
    connection = sqlite3.connect(path, isolation_level=None)
    try:
        with pytest.raises(sqlite3.Error):
            apply_sqlite_migrations(connection, "jobs", JOBS_SQLITE_MIGRATIONS + (broken,))
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "extra" not in tables
        versions = [row[0] for row in connection.execute("SELECT version FROM schema_migrations")]
        assert versions == [1]
    finally:
        connection.close()


class _FakePostgres:
    def __init__(self, applied=(), tables=()):
        self.statements = []
        self.applied = list(applied)
        self.tables = set(tables)

    def __call__(self):
        return self

    def cursor(self):
        fake = self

        class Cursor:
            def __init__(self):
                self._rows = []

            def execute(self, statement, parameters=None):
                fake.statements.append((" ".join(statement.split()), parameters))
                if statement.startswith("SELECT version, checksum"):
                    self._rows = list(fake.applied)
                elif statement.startswith("SELECT to_regclass"):
                    self._rows = [(parameters[0] in fake.tables,)]
                else:
                    self._rows = []

            def fetchone(self):
                return self._rows.pop(0) if self._rows else None

            def close(self):
                pass

        return Cursor()

    def commit(self):
        pass

    def rollback(self):
        pass

    def close(self):
        pass


def test_postgres_migrations_apply_and_stamp():
    fresh = _FakePostgres()
    assert PostgresJobRepository(fresh).migrate() == [(1, "applied")]
    sql = [statement for statement, _ in fresh.statements]
    assert sql[0].startswith("SELECT pg_advisory_xact_lock")
    assert any("CREATE TABLE IF NOT EXISTS schema_migrations" in s for s in sql)
    assert any("CREATE TABLE IF NOT EXISTS market_agent_jobs" in s for s in sql)

    legacy = _FakePostgres(tables={"market_agent_jobs"})
    assert PostgresJobRepository(legacy).migrate() == [(1, "stamped")]

    current = _FakePostgres(applied=[(1, JOBS_POSTGRES_MIGRATIONS[0].checksum)])
    assert PostgresJobRepository(current).migrate() == []
    assert not any("market_agent_jobs (" in s for s, _ in current.statements)

    newer = _FakePostgres(applied=[(1, JOBS_POSTGRES_MIGRATIONS[0].checksum), (2, "x")])
    with pytest.raises(MigrationError):
        PostgresJobRepository(newer).migrate()


# -- container: no silent fallback outside development ------------------------

def _settings(tmp_path, **overrides):
    from market_agent.backend.settings import BackendSettings

    values = dict(
        database_path=tmp_path / "backend.sqlite3",
        prompt_registry_path=tmp_path / "prompts.sqlite3",
        audit_database_path=tmp_path / "audit.sqlite3",
        memory_database_path=tmp_path / "memory.sqlite3",
    )
    values.update(overrides)
    return BackendSettings(**values)


def _production_like(tmp_path, environment):
    return _settings(
        tmp_path,
        environment=environment,
        api_token="token",
        redis_url="redis://127.0.0.1:1/0",
        postgres_dsn="postgresql://unreachable.invalid/db",
        harness_host_factory="some.module:factory",
    )


@pytest.mark.parametrize("environment", ["production", "staging", "qa"])
def test_unreachable_postgres_refuses_fallback_outside_development(tmp_path, monkeypatch, environment):
    from market_agent.backend.container import BackendContainer

    def refuse(*_args, **_kwargs):
        raise OSError("connection refused")

    monkeypatch.setitem(sys.modules, "psycopg", types.SimpleNamespace(connect=refuse))
    with pytest.raises(RuntimeError, match="PostgreSQL job backend is unavailable.*refusing to fall back"):
        BackendContainer.create(_production_like(tmp_path, environment))


def test_unreachable_redis_refuses_fallback_in_production(tmp_path, monkeypatch):
    import redis

    from market_agent.backend.container import BackendContainer

    monkeypatch.setitem(sys.modules, "psycopg", types.SimpleNamespace(connect=lambda *_a, **_k: _FakePostgres()))

    class DeadRedis:
        def ping(self):
            raise ConnectionError("redis down")

    monkeypatch.setattr(redis.Redis, "from_url", classmethod(lambda cls, url: DeadRedis()))
    with pytest.raises(RuntimeError, match="Redis backend is unavailable"):
        BackendContainer.create(_production_like(tmp_path, "production"))


def test_development_falls_back_with_a_loud_warning(tmp_path, monkeypatch, capsys):
    from market_agent.backend.container import BackendContainer

    def refuse(*_args, **_kwargs):
        raise OSError("connection refused")

    monkeypatch.setitem(sys.modules, "psycopg", types.SimpleNamespace(connect=refuse))
    # The prompt-gate bootstrap bypass needs the environment set explicitly
    # (the settings default "development" does not count).
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "development")
    container = BackendContainer.create(_settings(
        tmp_path, environment="development", postgres_dsn="postgresql://unreachable.invalid/db",
        redis_url="redis://127.0.0.1:1/0",
    ))
    try:
        assert isinstance(container.repository, JobRepository)
        assert container.governed_memory_repository is None
        messages = capsys.readouterr().err
        assert "DEVELOPMENT FALLBACK to SQLite" in messages
        assert "DEVELOPMENT FALLBACK to in-memory" in messages
    finally:
        container.shutdown()


# -- backup and restore drill ---------------------------------------------------

def _load_script(name):
    path = ROOT / "scripts" / "backup" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"rel04_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations via sys.modules
    spec.loader.exec_module(module)
    return module


def test_backup_and_restore_drill(tmp_path):
    backup = _load_script("backup_sqlite")
    restore = _load_script("restore_check")

    jobs_path = tmp_path / "runtime" / "market_agent_backend.sqlite3"
    repository = JobRepository(jobs_path)
    for index in range(25):
        repository.create_or_get_job("task", {"n": index}, f"key-{index}", 3, f"req-{index}")
    # Keep a writer connection open with uncheckpointed WAL content: the
    # online backup must still capture a consistent snapshot.
    writer = sqlite3.connect(jobs_path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, body TEXT)")
    writer.executemany("INSERT INTO notes(body) VALUES (?)", [(f"n{i}",) for i in range(7)])
    writer.commit()

    other_path = tmp_path / "runtime" / "workflow_audit.sqlite3"
    other = sqlite3.connect(other_path)
    other.execute("CREATE TABLE audit (id INTEGER PRIMARY KEY)")
    other.executemany("INSERT INTO audit DEFAULT VALUES", [()] * 3)
    other.commit()
    other.close()

    sources = backup.discover_databases(tmp_path / "runtime", environ={})
    assert sorted(path.name for path in sources) == ["market_agent_backend.sqlite3", "workflow_audit.sqlite3"]
    root = tmp_path / "backups"
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    run = backup.backup_databases(sources, root, keep=3, now=start)
    counts = {Path(item["source"]).name: item["row_counts"] for item in run.files}
    assert counts["market_agent_backend.sqlite3"]["jobs"] == 25
    assert counts["market_agent_backend.sqlite3"]["job_events"] == 25
    assert counts["market_agent_backend.sqlite3"]["notes"] == 7
    assert counts["market_agent_backend.sqlite3"]["schema_migrations"] == 1
    assert counts["workflow_audit.sqlite3"] == {"audit": 3}

    report = restore.check_run(Path(run.run_dir), against_source=True, work_dir=tmp_path)
    assert report["ok"], report
    assert all(item["integrity"] == "ok" for item in report["files"])

    # The live database keeps growing: reported as growth, not a failure.
    writer.execute("INSERT INTO notes(body) VALUES ('later')")
    writer.commit()
    writer.close()
    report = restore.check_run(Path(run.run_dir), against_source=True, work_dir=tmp_path)
    assert report["ok"]
    assert report["files"][0]["live_growth"] == {"notes": 1}

    # Retention keeps the newest N runs.
    for day in range(1, 5):
        backup.backup_databases(sources, root, keep=3, now=start + timedelta(days=day))
    assert len(backup.list_runs(root)) == 3
    assert backup.list_runs(root)[0].name == (start + timedelta(days=2)).strftime(backup.RUN_NAME_FORMAT)

    # A tampered snapshot fails the drill.
    newest = backup.list_runs(root)[-1]
    snapshot = newest / "market_agent_backend.sqlite3"
    tampered = sqlite3.connect(snapshot)
    tampered.execute("DELETE FROM notes")
    tampered.commit()
    tampered.close()
    report = restore.check_run(newest, work_dir=tmp_path)
    assert not report["ok"]
    problems = " ".join(report["files"][0]["problems"])
    assert "sha256 mismatch" in problems and "row count mismatch" in problems

    assert restore.main(["--backup-root", str(root)]) == 1
    assert restore.main(["--run", str(backup.list_runs(root)[0])]) == 0


def test_backup_refuses_missing_source(tmp_path):
    backup = _load_script("backup_sqlite")
    with pytest.raises(backup.BackupError):
        backup.backup_databases([tmp_path / "missing.sqlite3"], tmp_path / "backups")
    assert backup.list_runs(tmp_path / "backups") == []
    assert not any((tmp_path / "backups").iterdir())
