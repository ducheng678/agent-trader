"""Review 7 (L5): the backup covers the safety state, refuses clear text in strict mode, and the
restore drill verifies the Postgres dump in a scratch database or is only partial."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from test_p7_backup_restore import _restore, _wipe, backup, recorder, restore, restore_drill, stores  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def safety(stores, monkeypatch):  # noqa: F811 - the imported fixture
    """A safety directory with the guard state and the halt file, and the risk session state."""
    directory = stores["tmp"] / "safety"
    directory.mkdir()
    guard = directory / "risk_guard_state.json"
    guard.write_text(json.dumps({"peak_equity_usd": 1250.0, "day_start_equity_usd": 1200.0}), encoding="utf-8")
    halt = directory / "trading_halt.json"
    halt.write_text(json.dumps({"halted": True, "reason": "drill"}), encoding="utf-8")
    session = stores["runtime"] / "risk_session_state.json"
    session.write_text(json.dumps({"sessions": [{"symbol": "BTC", "stop": 61000}]}), encoding="utf-8")
    monkeypatch.setenv("RISK_GUARD_STATE_PATH", str(guard))
    monkeypatch.setenv("TRADING_HALT_PATH", str(halt))
    monkeypatch.setenv("RISK_SESSION_STATE_PATH", str(session))
    return {"guard": guard, "halt": halt, "session": session, "dir": directory}


def test_safety_directory_and_risk_session_state_are_backed_up_and_restored(stores, safety):  # noqa: F811
    result = backup.run_backup(backup_root=stores["tmp"] / "backups", runtime_dir=stores["runtime"])
    names = {item["store"] for item in result["stores"]}
    assert {"safety:risk_guard_state", "safety:trading_halt", "risk_session_state"} <= names
    originals = {path: path.read_bytes() for path in (safety["guard"], safety["halt"], safety["session"])}
    _wipe(stores)
    shutil.rmtree(safety["dir"])
    report = _restore(stores, Path(result["archive"]), stores["tmp"] / "restored")
    assert report["ok"] is True, report
    by_original = {Path(item["original"]): Path(item["restored"]) for item in report["stores"]}
    for path, data in originals.items():
        assert by_original[path.resolve()].read_bytes() == data, path


def test_every_file_in_the_safety_directory_is_captured(stores, safety):  # noqa: F811
    (safety["dir"] / "risk_guard_state.json.lock").write_text("", encoding="utf-8")
    (safety["dir"] / "day_start.json").write_text('{"equity": 1200}', encoding="utf-8")
    result = backup.run_backup(backup_root=stores["tmp"] / "backups", runtime_dir=stores["runtime"])
    names = {item["store"] for item in result["stores"]}
    assert {"safety:day_start.json", "safety:risk_guard_state.json.lock"} <= names


def test_absent_halt_file_is_recorded_not_halted(stores, safety):  # noqa: F811
    safety["halt"].unlink()
    result = backup.run_backup(backup_root=stores["tmp"] / "backups", runtime_dir=stores["runtime"])
    skipped = {item["store"]: item["reason"] for item in result["skipped"]}
    assert "not halted" in skipped["safety:trading_halt"]


@pytest.mark.parametrize("environment", ["production", "staging"])
def test_strict_mode_refuses_a_clear_text_backup(stores, monkeypatch, environment):  # noqa: F811
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", environment)
    root = stores["tmp"] / "backups"
    with pytest.raises(backup.BackupError, match="clear-text"):
        backup.run_backup(backup_root=root, runtime_dir=stores["runtime"], encrypt="none")
    assert not root.exists() or not any(root.iterdir())
    assert backup.main(["--backup-root", str(root), "--runtime-dir", str(stores["runtime"])]) == 1


def test_live_trading_is_strict_for_the_backup_too(stores, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "development")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "true")
    assert backup.cleartext_refusal("none")
    assert backup.cleartext_refusal("age") == ""
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    assert backup.cleartext_refusal("none") == ""


@pytest.mark.skipif(shutil.which("age") is None or shutil.which("age-keygen") is None, reason="age is not installed")
def test_strict_mode_accepts_an_age_encrypted_backup(stores, monkeypatch):  # noqa: F811
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    identity = stores["tmp"] / "keys" / "backup.agekey"
    subprocess.run(["age-keygen", "-o", str(identity)], check=True, capture_output=True)
    recipient = subprocess.run(["age-keygen", "-y", str(identity)], check=True, capture_output=True,
                               text=True).stdout.strip()
    result = backup.run_backup(backup_root=stores["tmp"] / "backups", runtime_dir=stores["runtime"],
                               encrypt="age", recipient=recipient)
    assert result["archive"].endswith(".tar.gz.age")


def test_only_signer_journal_for_the_signer_user(stores):  # noqa: F811
    root = stores["tmp"] / "signer-backups"
    result = backup.run_backup(backup_root=root, runtime_dir=None, only=["signer_journal"])
    assert {item["store"] for item in result["stores"]} <= {"signer_journal", "signer_journal.anchor",
                                                            "signer_journal.cursor"}
    assert "signer_journal" in {item["store"] for item in result["stores"]}
    manifest = json.loads(backup.sidecar_path(Path(result["archive"])).read_text(encoding="utf-8"))
    assert manifest["manifest"]["only"] == ["signer_journal"]
    report = _restore(stores, Path(result["archive"]), stores["tmp"] / "restored")
    assert report["ok"] is True
    # Nothing to back up is a failure, never an empty archive.
    with pytest.raises(backup.BackupError, match="no durable store"):
        backup.run_backup(backup_root=stores["tmp"] / "empty", runtime_dir=None, only=["no_such_store"])


def test_every_hours_skips_while_the_newest_archive_is_young(stores):  # noqa: F811
    root = stores["tmp"] / "backups"
    start = datetime(2026, 11, 1, 2, 0, tzinfo=timezone.utc)
    first = backup.run_backup(backup_root=root, runtime_dir=stores["runtime"], now=start, every_hours=24)
    assert first["archive"]
    skipped = backup.run_backup(backup_root=root, runtime_dir=stores["runtime"], now=start + timedelta(hours=5),
                                every_hours=24)
    assert skipped["skipped_run"] is True and skipped["archive"] is None
    later = backup.run_backup(backup_root=root, runtime_dir=stores["runtime"], now=start + timedelta(hours=25),
                              every_hours=24)
    assert later["archive"] and len(backup.list_archives(root)) == 2


# --------------------------------------------------------------------------- Postgres in the drill


def _fake_postgres_archive(stores, monkeypatch) -> Path:  # noqa: F811
    """An archive with a (fake) Postgres dump, for the paths that need no server."""

    def fake_dump(dsn, destination, **_kwargs):
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(b"PGDMP fake")
        return {"row_counts": {"public.t": 3}}

    monkeypatch.setattr(backup, "dump_postgres", fake_dump)
    monkeypatch.setattr(restore, "_check_postgres", lambda entry, target, dsn: [])
    result = backup.run_backup(backup_root=stores["tmp"] / "backups", runtime_dir=stores["runtime"],
                               pg_dsn="postgresql://x@db.invalid/x")
    return Path(result["archive"])


def test_drill_without_a_scratch_postgres_is_partial_and_not_recorded(stores, recorder, monkeypatch,  # noqa: F811
                                                                       capsys):
    monkeypatch.delenv("TEST_POSTGRES_DSN", raising=False)
    monkeypatch.delenv("MARKET_AGENT_BACKUP_SCRATCH_POSTGRES_DSN", raising=False)
    archive = _fake_postgres_archive(stores, monkeypatch)
    drills = stores["tmp"] / "drills"
    code = restore_drill.main(["--archive", str(archive), "--evidence-dir", str(stores["tmp"] / "evidence"),
                               "--operator", "alice", "--operators", str(recorder["registry"]),
                               "--operator-token-file", str(recorder["token"]), "--drills-dir", str(drills)])
    output = json.loads(capsys.readouterr().out)
    assert code == restore_drill.PARTIAL_EXIT
    assert output["status"] == "partial" and output["ok"] is False and output["record"] is None
    assert output["postgres"]["status"] == "not verified"
    assert not drills.exists() or not list(drills.iterdir())
    evidence = json.loads(Path(output["evidence"]).read_text(encoding="utf-8"))
    assert evidence["status"] == "partial"


def test_drill_failing_the_scratch_restore_fails(stores, monkeypatch):  # noqa: F811
    archive = _fake_postgres_archive(stores, monkeypatch)
    monkeypatch.setattr(restore_drill, "verify_postgres_in_scratch",
                        lambda dump, entry, dsn: {"verified": False, "problems": ["row counts differ"]})
    drill = restore_drill.run_drill(archive=archive, evidence_dir=stores["tmp"] / "evidence",
                                    pg_scratch_dsn="postgresql://scratch@db.invalid/postgres")
    assert drill["status"] == "fail" and drill["ok"] is False


def test_drill_passes_when_the_scratch_restore_verifies(stores, monkeypatch):  # noqa: F811
    archive = _fake_postgres_archive(stores, monkeypatch)
    seen = {}

    def verified(dump, entry, dsn):
        seen.update(dump=dump.read_bytes(), entry=entry, dsn=dsn)
        return {"verified": True, "problems": [], "row_counts": entry["row_counts"], "dropped": True}

    monkeypatch.setattr(restore_drill, "verify_postgres_in_scratch", verified)
    drill = restore_drill.run_drill(archive=archive, evidence_dir=stores["tmp"] / "evidence",
                                    pg_scratch_dsn="postgresql://scratch@db.invalid/postgres")
    assert drill["status"] == "pass" and drill["ok"] is True
    assert seen["dump"] == b"PGDMP fake" and seen["entry"]["row_counts"] == {"public.t": 3}


def test_scratch_dsn_comes_from_the_configured_file_or_test_dsn(tmp_path, monkeypatch):
    monkeypatch.delenv("MARKET_AGENT_BACKUP_SCRATCH_POSTGRES_DSN", raising=False)
    monkeypatch.setenv("TEST_POSTGRES_DSN", "postgresql://test@localhost/t")
    assert restore_drill.scratch_postgres_dsn() == "postgresql://test@localhost/t"
    dsn_file = tmp_path / "scratch_dsn"
    dsn_file.write_text("postgresql://scratch@localhost/postgres\n", encoding="utf-8")
    dsn_file.chmod(0o600)
    monkeypatch.setenv("MARKET_AGENT_BACKUP_SCRATCH_POSTGRES_DSN_FILE", str(dsn_file))
    assert restore_drill.scratch_postgres_dsn() == "postgresql://scratch@localhost/postgres"


def _real_dsn() -> str:
    dsn = os.environ.get("TEST_POSTGRES_DSN", "").strip()
    if not dsn or shutil.which("pg_dump") is None or shutil.which("pg_restore") is None:
        pytest.skip("TEST_POSTGRES_DSN is not set (or pg_dump/pg_restore is missing)")
    return dsn


def test_real_postgres_dump_is_restored_into_a_scratch_database_and_dropped(stores, monkeypatch):  # noqa: F811
    dsn = _real_dsn()
    import psycopg

    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute("DROP TABLE IF EXISTS review7_backup_probe")
        connection.execute("CREATE TABLE review7_backup_probe (id INTEGER)")
        connection.execute("INSERT INTO review7_backup_probe SELECT generate_series(1, 11)")
    try:
        result = backup.run_backup(backup_root=stores["tmp"] / "backups", runtime_dir=stores["runtime"], pg_dsn=dsn)
        entry = next(item for item in json.loads(backup.sidecar_path(Path(result["archive"])).read_text(
            encoding="utf-8"))["manifest"]["stores"] if item["kind"] == "postgres")
        assert entry["row_counts"]["public.review7_backup_probe"] == 11
        drill = restore_drill.run_drill(archive=Path(result["archive"]), evidence_dir=stores["tmp"] / "evidence",
                                        pg_scratch_dsn=dsn)
        assert drill["status"] == "pass", drill["postgres"]
        assert drill["postgres"]["row_counts"]["public.review7_backup_probe"] == 11
        scratch = drill["postgres"]["database"]
        with psycopg.connect(dsn, autocommit=True) as connection:
            assert connection.execute("SELECT 1 FROM pg_database WHERE datname = %s", (scratch,)).fetchone() is None
        # Counts that differ from the backup fail, and the scratch database is still dropped.
        dump = stores["tmp"] / "dump"
        report = _restore(stores, Path(result["archive"]), dump)
        dump_path = next(Path(item["restored"]) for item in report["stores"] if item["kind"] == "postgres")
        wrong = restore.verify_postgres_in_scratch(
            dump_path, {"row_counts": {**entry["row_counts"], "public.review7_backup_probe": 10}}, dsn)
        assert wrong["verified"] is False and "row counts differ" in wrong["problems"][0]
        with psycopg.connect(dsn, autocommit=True) as connection:
            assert connection.execute("SELECT 1 FROM pg_database WHERE datname = %s",
                                      (wrong["database"],)).fetchone() is None
    finally:
        with psycopg.connect(dsn, autocommit=True) as connection:
            connection.execute("DROP TABLE IF EXISTS review7_backup_probe")


def test_units_back_up_the_safety_state_and_leave_the_signer_journal_to_the_signer_user():
    backup_unit = (ROOT / "deploy/systemd/agent-trader-backup.service").read_text(encoding="utf-8")
    assert "UnsetEnvironment=" in backup_unit and "SIGNER_JOURNAL_PATH" in backup_unit.split("UnsetEnvironment=")[1]
    ship = (ROOT / "deploy/systemd/agent-trader-signer-journal-ship.service").read_text(encoding="utf-8")
    assert "scripts/backup/backup.py --only signer_journal" in ship
    assert "--every-hours 24" in ship
