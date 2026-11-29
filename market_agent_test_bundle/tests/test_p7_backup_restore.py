"""REL-04 / section 12.1: backup of every durable store, wipe, restore, verify; the restore drill record."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import pytest

from market_agent.execution.order_journal import OrderJournal
from market_agent.workflow_session import SQLiteHarnessEventStore
from test_workflow_session import audit_event, run_event

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts" / "backup"
JOURNAL_KEY = b"j" * 48
SIGNER_KEY = b"s" * 48


def _load(name: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    # restore.py and restore_drill.py import "backup" and "restore" by name: load them under those names.
    module = sys.modules.get(name)
    if module is None or Path(getattr(module, "__file__", "")).resolve() != (SCRIPTS / f"{name}.py").resolve():
        spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module


backup = _load("backup")
restore = _load("restore")
restore_drill = _load("restore_drill")


def _key(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    path.chmod(0o600)
    return path


def _sqlite(path: Path, table: str, rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path))
    connection.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, value TEXT)")
    connection.executemany(f"INSERT INTO {table} (value) VALUES (?)", [(f"{table}-{i}",) for i in range(rows)])
    connection.commit()
    connection.close()


@pytest.fixture
def stores(tmp_path, monkeypatch):
    runtime = tmp_path / "runtime"
    keys = tmp_path / "keys"
    keys.mkdir()
    journal_key = _key(keys / "orders.key", JOURNAL_KEY)
    signer_key = _key(keys / "signer.key", SIGNER_KEY)
    env = {
        "ORDER_JOURNAL_PATH": runtime / "journal" / "orders.jsonl",
        "SIGNER_JOURNAL_PATH": tmp_path / "signer" / "signer-journal.jsonl",
        "WORKFLOW_APPROVAL_DATABASE_PATH": runtime / "approvals.sqlite3",
        "LLM_BUDGET_DATABASE_PATH": runtime / "llm_budget.sqlite3",
        "MARKET_AGENT_MEMORY_DATABASE_PATH": runtime / "workflow_memory.sqlite3",
        "SHADOW_STORE_PATH": runtime / "convergence" / "shadow.sqlite3",
        "MARKET_AGENT_HARNESS_EVENT_STORE_PATH": runtime / "harness_events.sqlite3",
        "OUTCOME_RECORDER_PATH": tmp_path / "outcomes" / "outcomes.jsonl",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.setenv("ORDER_JOURNAL_KEY_FILE", str(journal_key))
    monkeypatch.setenv("SIGNER_JOURNAL_KEY_FILE", str(signer_key))
    monkeypatch.delenv("MARKET_AGENT_POSTGRES_DSN", raising=False)
    orders = OrderJournal(env["ORDER_JOURNAL_PATH"], hmac_key=JOURNAL_KEY)
    for index in range(5):
        orders.append("order", {"symbol": "BTC", "n": index}, trace_id=f"t{index}")
    signer = OrderJournal(env["SIGNER_JOURNAL_PATH"], hmac_key=SIGNER_KEY)
    for index in range(3):
        signer.append("signature", {"decision": "signed", "n": index})
    _sqlite(env["WORKFLOW_APPROVAL_DATABASE_PATH"], "approvals", 4)
    _sqlite(env["LLM_BUDGET_DATABASE_PATH"], "spend", 7)
    _sqlite(env["MARKET_AGENT_MEMORY_DATABASE_PATH"], "memories", 3)
    _sqlite(env["SHADOW_STORE_PATH"], "shadow_intents", 2)
    harness = SQLiteHarnessEventStore(env["MARKET_AGENT_HARNESS_EVENT_STORE_PATH"])
    harness.append(run_event("run-created"), expected_sequence=0, expected_state_revision=0)
    harness.append(audit_event("observed"), expected_sequence=1, expected_state_revision=1)
    env["OUTCOME_RECORDER_PATH"].parent.mkdir(parents=True)
    env["OUTCOME_RECORDER_PATH"].write_text('{"trace_id": "t1", "r": 1.5}\n', encoding="utf-8")
    return {"tmp": tmp_path, "runtime": runtime, "env": env, "keys": {"orders": journal_key, "signer": signer_key},
            "harness_events": harness.load("run-1")}


def _wipe(stores) -> None:
    shutil.rmtree(stores["runtime"])
    shutil.rmtree(stores["env"]["SIGNER_JOURNAL_PATH"].parent)
    shutil.rmtree(stores["env"]["OUTCOME_RECORDER_PATH"].parent)


def _restore(stores, archive: Path, target: Path, **kwargs):
    return restore.restore_archive(archive, target, journal_key_file=str(stores["keys"]["orders"]),
                                   signer_journal_key_file=str(stores["keys"]["signer"]), **kwargs)


def test_backup_wipe_restore_and_everything_verifies(stores):
    result = backup.run_backup(backup_root=stores["tmp"] / "backups", runtime_dir=stores["runtime"])
    archive = Path(result["archive"])
    assert archive.is_file() and backup.sidecar_path(archive).is_file()
    captured = {item["store"] for item in result["stores"]}
    assert {"order_journal", "order_journal.anchor", "signer_journal", "signer_journal.anchor", "approvals",
            "budget_ledger", "memory", "convergence", "harness_events", "outcomes"} <= captured
    _wipe(stores)
    assert not stores["env"]["ORDER_JOURNAL_PATH"].exists()

    report = _restore(stores, archive, stores["tmp"] / "restored")
    assert report["ok"] is True, json.dumps(report, indent=2)
    by_store = {item["store"]: item for item in report["stores"]}
    assert by_store["order_journal"]["journal"] == {"ok": True, "entries": 5, "last_seq": 5, "hmac_checked": True}
    assert by_store["signer_journal"]["journal"]["entries"] == 3
    assert by_store["budget_ledger"]["integrity"] == "ok"
    # The restored stores are readable with the production code.
    restored_harness = SQLiteHarnessEventStore(by_store["harness_events"]["restored"])
    assert restored_harness.load("run-1") == stores["harness_events"]
    journal = OrderJournal(by_store["order_journal"]["restored"], hmac_key=JOURNAL_KEY,
                           anchor_path=by_store["order_journal.anchor"]["restored"])
    verified = journal.verify(require_hmac=True)
    assert verified.ok and verified.last_seq == 5 and verified.high_water["anchor"]["seq"] == 5
    connection = sqlite3.connect(by_store["approvals"]["restored"])
    assert connection.execute("SELECT COUNT(*) FROM approvals").fetchone()[0] == 4
    connection.close()
    assert Path(by_store["outcomes"]["restored"]).read_text(encoding="utf-8").startswith('{"trace_id": "t1"')
    assert by_store["order_journal"]["original"] == str(stores["env"]["ORDER_JOURNAL_PATH"].resolve())


def test_tampered_journal_fails_the_restore(stores):
    path = stores["env"]["ORDER_JOURNAL_PATH"]
    lines = path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[2])
    entry["payload"]["symbol"] = "ETH"
    lines[2] = json.dumps(entry, sort_keys=True, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = backup.run_backup(backup_root=stores["tmp"] / "backups", runtime_dir=stores["runtime"])
    report = _restore(stores, Path(result["archive"]), stores["tmp"] / "restored")
    assert report["ok"] is False
    journal = next(item for item in report["stores"] if item["store"] == "order_journal")
    assert any("entry_hash" in problem for problem in journal["problems"])


def test_corrupted_archive_and_unsafe_targets_are_refused(stores):
    result = backup.run_backup(backup_root=stores["tmp"] / "backups", runtime_dir=stores["runtime"])
    archive = Path(result["archive"])
    with archive.open("r+b") as handle:
        handle.seek(100)
        handle.write(b"\x00\x01\x02")
    with pytest.raises(restore.RestoreError, match="SHA-256"):
        _restore(stores, archive, stores["tmp"] / "restored")
    occupied = stores["tmp"] / "occupied"
    occupied.mkdir()
    (occupied / "something").write_text("x")
    with pytest.raises(restore.RestoreError, match="not empty"):
        _restore(stores, archive, occupied)


def test_archive_with_path_traversal_is_refused(tmp_path):
    import tarfile

    evil = tmp_path / "agent-trader-backup-20260101T000000Z.tar.gz"
    payload = tmp_path / "x.txt"
    payload.write_text("x")
    with tarfile.open(evil, "w:gz") as tar:
        tar.add(payload, arcname="../escape.txt")
    with pytest.raises(restore.RestoreError, match="outside the target"):
        restore.restore_archive(evil, tmp_path / "target")
    assert not (tmp_path / "escape.txt").exists()


def test_retention_keeps_the_newest(stores):
    root = stores["tmp"] / "backups"
    start = datetime(2026, 11, 1, tzinfo=timezone.utc)
    for day in range(3):
        backup.run_backup(backup_root=root, runtime_dir=stores["runtime"], keep=2, now=start + timedelta(days=day))
    names = [path.name for path in backup.list_archives(root)]
    assert names == ["agent-trader-backup-20261102T000000Z.tar.gz", "agent-trader-backup-20261103T000000Z.tar.gz"]
    assert len(list(root.glob("*.manifest.json"))) == 2


def test_missing_encryption_tool_never_writes_clear_text(stores, monkeypatch):
    monkeypatch.setattr(backup.shutil, "which", lambda name: None)
    root = stores["tmp"] / "backups"
    with pytest.raises(backup.BackupError, match="not installed"):
        backup.run_backup(backup_root=root, runtime_dir=stores["runtime"], encrypt="age", recipient="age1xyz")
    assert backup.list_archives(root) == [] and not any(root.glob("*.tar.gz*"))


@pytest.mark.skipif(shutil.which("age") is None or shutil.which("age-keygen") is None, reason="age is not installed")
def test_age_encrypted_backup_round_trip(stores):
    identity = stores["tmp"] / "keys" / "backup.agekey"
    subprocess.run(["age-keygen", "-o", str(identity)], check=True, capture_output=True)
    recipient = subprocess.run(["age-keygen", "-y", str(identity)], check=True, capture_output=True,
                               text=True).stdout.strip()
    result = backup.run_backup(backup_root=stores["tmp"] / "backups", runtime_dir=stores["runtime"],
                               encrypt="age", recipient=recipient)
    archive = Path(result["archive"])
    assert archive.name.endswith(".tar.gz.age")
    assert b"order" not in archive.read_bytes()[:4096]
    _wipe(stores)
    with pytest.raises(restore.RestoreError, match="identity"):
        _restore(stores, archive, stores["tmp"] / "no-identity")
    report = _restore(stores, archive, stores["tmp"] / "restored", identity=str(identity))
    assert report["ok"] is True


def test_postgres_dump_is_included_when_configured(stores, monkeypatch):
    dsn = os.environ.get("TEST_POSTGRES_DSN", "").strip()
    if not dsn or shutil.which("pg_dump") is None:
        pytest.skip("TEST_POSTGRES_DSN is not set (or pg_dump is missing)")
    import psycopg

    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS p7_backup_probe (id INTEGER)")
    result = backup.run_backup(backup_root=stores["tmp"] / "backups", runtime_dir=stores["runtime"], pg_dsn=dsn)
    assert "postgres" in {item["store"] for item in result["stores"]}
    report = _restore(stores, Path(result["archive"]), stores["tmp"] / "restored")
    assert report["ok"] is True
    with psycopg.connect(dsn, autocommit=True) as connection:
        connection.execute("DROP TABLE p7_backup_probe")


def test_dsn_credentials_go_to_the_environment_not_argv():
    env = backup.postgres_environment("postgresql://trader:s3cret@db.internal:5433/market?sslmode=require", base={})
    assert env == {"PGUSER": "trader", "PGPASSWORD": "s3cret", "PGHOST": "db.internal", "PGPORT": "5433",
                   "PGDATABASE": "market", "PGSSLMODE": "require"}


# --------------------------------------------------------------------------- the drill record

RECORDER_KEY = b"q" * 48
TOKEN = "alice-token-" + "a" * 32


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    key_file = _key(tmp_path / "recorder.key", RECORDER_KEY)
    monkeypatch.setenv("EXIT_GATE_RECORDER_KEY_FILE", str(key_file))
    monkeypatch.delenv("SUDO_USER", raising=False)
    monkeypatch.delenv("SUDO_UID", raising=False)
    registry = tmp_path / "operators.json"
    registry.write_text(json.dumps({"schema_version": "ops-operator-registry-v1", "operators": [
        {"operator_id": "alice", "name": "Alice", "github": "alice", "os_users": ["alice-login"],
         "token_sha256": [sha256(TOKEN.encode()).hexdigest()]}]}), encoding="utf-8")
    token = tmp_path / "alice.token"
    token.write_text(TOKEN, encoding="utf-8")
    return {"registry": registry, "token": token}


def test_restore_drill_writes_a_signed_restore_record(stores, recorder, capsys):
    from market_agent.ops.exit_gate.drills import load_drills
    from market_agent.ops.exit_gate.operators import load_operators

    drills = stores["tmp"] / "drills"
    code = restore_drill.main([
        "--backup-root", str(stores["tmp"] / "backups"), "--runtime-dir", str(stores["runtime"]),
        "--evidence-dir", str(stores["tmp"] / "evidence"), "--operator", "alice",
        "--operators", str(recorder["registry"]), "--operator-token-file", str(recorder["token"]),
        "--drills-dir", str(drills)])
    output = json.loads(capsys.readouterr().out)
    assert code == 0, output
    assert output["ok"] is True and output["restore"]["ok"] is True
    record = json.loads(Path(output["record"]).read_text(encoding="utf-8"))
    assert record["kind"] == "restore" and record["outcome"] == "pass" and record["operator"] == "alice"
    assert record["details"]["backup"].startswith("agent-trader-backup-")
    assert "order_journal" in record["details"]["stores"]
    loaded = load_drills(drills, key=RECORDER_KEY, operators=load_operators(recorder["registry"]))
    assert [item[1]["drill_id"] for item in loaded.records] == [record["drill_id"]]


def test_restore_drill_without_operator_records_nothing(stores, capsys):
    code = restore_drill.main(["--backup-root", str(stores["tmp"] / "backups"), "--runtime-dir",
                               str(stores["runtime"]), "--evidence-dir", str(stores["tmp"] / "evidence"),
                               "--drills-dir", str(stores["tmp"] / "drills")])
    output = json.loads(capsys.readouterr().out)
    assert code == 0 and output["record"] is None
    assert not (stores["tmp"] / "drills").exists()


def test_failed_restore_is_recorded_as_fail(stores, recorder, capsys):
    result = backup.run_backup(backup_root=stores["tmp"] / "backups", runtime_dir=stores["runtime"])
    archive = Path(result["archive"])
    archive.write_bytes(archive.read_bytes()[:-10])  # corrupted after the fact
    code = restore_drill.main(["--archive", str(archive), "--evidence-dir", str(stores["tmp"] / "evidence"),
                               "--operator", "alice", "--operators", str(recorder["registry"]),
                               "--operator-token-file", str(recorder["token"]),
                               "--drills-dir", str(stores["tmp"] / "drills")])
    output = json.loads(capsys.readouterr().out)
    assert code == 1 and output["ok"] is False
    record = json.loads(Path(output["record"]).read_text(encoding="utf-8"))
    assert record["outcome"] == "fail"
