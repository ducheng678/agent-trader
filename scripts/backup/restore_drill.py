#!/usr/bin/env python3
"""Restore drill: back up (or take an archive), restore into a scratch directory, verify, record it.

Section 12.1 asks that "a restore from backup has been performed". This
wrapper performs one end to end and, with ``--operator``, writes the
exit-gate drill record of kind ``restore`` through the exit-gate recorder
(:func:`market_agent.ops.exit_gate.drills.build_record` and
:func:`~market_agent.ops.exit_gate.drills.write_drill_record`): the record is
HMAC-signed with ``EXIT_GATE_RECORDER_KEY_FILE``, names a registered and
authenticated operator, and its evidence is the restore report written by
this run (SHA-256 recorded). Run it as the recorder service user::

    sudo -u agent-trader-recorder .venv/bin/python scripts/backup/restore_drill.py \\
        --operator alice --backup-root /var/backups/agent-trader

Without ``--operator`` it only runs and prints the drill (nothing counts for
the gate). A failed restore is recorded too, with outcome ``fail``.

PostgreSQL: when the archive holds a Postgres dump, the drill restores it
into a scratch database on ``--pg-scratch-dsn`` (default
``MARKET_AGENT_BACKUP_SCRATCH_POSTGRES_DSN`` / ``_FILE``, then
``TEST_POSTGRES_DSN``; a role that may ``CREATE DATABASE``), compares every
table's row count with the backup and drops it. Without a scratch server the
dump is only listed, the evidence says ``postgres: not verified`` and the
drill is **partial**: no exit-gate record is written (a partial drill is not
a pass) and the exit code is 3.

Exit code 0 means the restore verified (and the record, when asked for, was
written).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(1, str(ROOT))

from backup import BackupError, list_archives, run_backup  # noqa: E402
from restore import verify_postgres_in_scratch  # noqa: E402
from restore import restore_archive  # noqa: E402

DEFAULT_EVIDENCE_DIR = Path("runtime") / "drills" / "evidence"
PARTIAL_EXIT = 3


def scratch_postgres_dsn(env: Optional[Dict[str, str]] = None) -> str:
    """The scratch server for the Postgres part of the drill ("" when none is configured)."""
    source = dict(os.environ if env is None else env)
    from market_agent.execution.key_custody import secret_from_environment

    configured = secret_from_environment(source, "MARKET_AGENT_BACKUP_SCRATCH_POSTGRES_DSN",
                                         "MARKET_AGENT_BACKUP_SCRATCH_POSTGRES_DSN_FILE")
    return str(configured or source.get("TEST_POSTGRES_DSN", "") or "").strip()


def run_drill(*, archive: Optional[Path] = None, backup_root: Path = Path("backups"), runtime_dir: Path = Path("runtime"),
              take_backup: bool = True, evidence_dir: Path = DEFAULT_EVIDENCE_DIR, identity: str = "",
              journal_key_file: str = "", signer_journal_key_file: str = "", encrypt: str = "none",
              recipient: str = "", keep: int = 14, work_dir: Optional[Path] = None,
              pg_scratch_dsn: Optional[str] = None) -> Dict[str, Any]:
    started_at = datetime.now(timezone.utc)
    started = time.monotonic()
    backup_result: Dict[str, Any] = {}
    if archive is None:
        if take_backup:
            backup_result = run_backup(backup_root=backup_root, runtime_dir=runtime_dir, encrypt=encrypt,
                                       recipient=recipient, keep=keep)
            archive = Path(backup_result["archive"])
        else:
            archives = list_archives(backup_root)
            if not archives:
                raise BackupError(f"no backup archive under {backup_root}")
            archive = archives[-1]
    scratch_dsn = scratch_postgres_dsn() if pg_scratch_dsn is None else str(pg_scratch_dsn or "").strip()
    scratch = Path(tempfile.mkdtemp(prefix="restore-drill-", dir=work_dir))
    target = scratch / "restored"
    postgres: Dict[str, Any] = {"in_archive": False}
    try:
        try:
            report = restore_archive(archive, target, identity=identity, journal_key_file=journal_key_file,
                                     signer_journal_key_file=signer_journal_key_file)
            for item in report.get("stores", []):
                if item.get("kind") != "postgres":
                    continue
                postgres["in_archive"] = True
                if not item.get("ok"):
                    continue  # the dump itself failed: the restore report already fails
                if not scratch_dsn:
                    postgres.update(verified=False, status="not verified",
                                    reason="no scratch PostgreSQL (MARKET_AGENT_BACKUP_SCRATCH_POSTGRES_DSN "
                                           "or TEST_POSTGRES_DSN): the dump was only listed")
                    item["postgres"] = "not verified"
                    continue
                manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
                entry = next((store for store in manifest.get("stores", []) if store.get("kind") == "postgres"), {})
                checked = verify_postgres_in_scratch(Path(str(item["restored"])), entry, scratch_dsn)
                postgres.update(checked, status="verified" if checked["verified"] else "failed")
                item["scratch_restore"] = checked
                if not checked["verified"]:
                    item["problems"] = list(item.get("problems", [])) + list(checked["problems"])
                    item["ok"] = False
                    report["ok"] = False
        except Exception as error:  # a failed restore is a failed drill, still recorded
            report = {"ok": False, "archive": str(archive), "error": f"{type(error).__name__}: {error}", "stores": []}
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    duration = time.monotonic() - started
    ok = bool(report.get("ok"))
    if not ok:
        status = "fail"
    elif postgres.get("in_archive") and not postgres.get("verified"):
        status = "partial"
    else:
        status = "pass"
    drill = {
        "drill": "restore",
        "started_at": started_at.isoformat(),
        "duration_seconds": round(duration, 3),
        "archive": str(archive),
        "backup_taken": bool(backup_result),
        # ok: everything in the archive was restored and verified. A partial
        # drill (Postgres only listed) is not ok and is never a gate pass.
        "ok": status == "pass",
        "status": status,
        "postgres": postgres,
        "restore": report,
    }
    evidence_dir.mkdir(parents=True, exist_ok=True)
    evidence = evidence_dir / f"restore-drill-{started_at.strftime('%Y%m%dT%H%M%SZ')}.json"
    evidence.write_text(json.dumps(drill, indent=2, sort_keys=True), encoding="utf-8")
    drill["evidence"] = str(evidence.resolve())
    drill["_started_at"] = started_at
    return drill


def record_drill(drill: Dict[str, Any], *, operator: str, operators_path: Optional[str], token_file: Optional[str],
                 drills_dir: Path) -> Path:
    """Write the signed ``restore`` drill record with the exit-gate recorder's own writer."""
    from market_agent.ops.exit_gate.drills import build_record, recorder_key_path, require_recorder_key, write_drill_record
    from market_agent.ops.exit_gate.operators import authenticate_operator, ensure_separate_recorder, load_operators

    key = require_recorder_key()
    registry = load_operators(operators_path)
    ensure_separate_recorder(registry, recorder_key_path() or Path("."))
    who = authenticate_operator(registry, operator, token_file=token_file)
    stores = [item.get("store") for item in drill["restore"].get("stores", [])]
    record = build_record(
        kind="restore", network="none", duration_seconds=float(drill["duration_seconds"]), operator=who,
        evidence=[drill["evidence"]], outcome="pass" if drill["ok"] else "fail", started_at=drill["_started_at"],
        details={"backup": Path(str(drill["archive"])).name, "target": "scratch directory (verified, then removed)",
                 "stores": stores, "backup_taken": drill["backup_taken"],
                 "postgres": drill.get("postgres", {}).get("status", "not in archive")},
        notes="scripts/backup/restore_drill.py: hashes, SQLite integrity_check and journal chains verified"
        if drill["ok"] else "restore failed; see the evidence file",
    )
    return write_drill_record(record, drills_dir, key=key)


def main(argv: Optional[list] = None) -> int:
    from market_agent.ops.exit_gate.drills import DEFAULT_DRILLS_DIR

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", default="", help="restore this archive instead of taking a new backup")
    parser.add_argument("--latest", action="store_true", help="restore the newest archive instead of a new backup")
    parser.add_argument("--backup-root", default=os.getenv("MARKET_AGENT_BACKUP_ROOT", "backups"))
    parser.add_argument("--runtime-dir", default="runtime")
    parser.add_argument("--encrypt", default=os.getenv("MARKET_AGENT_BACKUP_ENCRYPTION", "none") or "none")
    parser.add_argument("--recipient", default=os.getenv("MARKET_AGENT_BACKUP_RECIPIENT", ""))
    parser.add_argument("--identity", default=os.getenv("MARKET_AGENT_BACKUP_IDENTITY_FILE", ""))
    parser.add_argument("--journal-key-file", default=os.getenv("ORDER_JOURNAL_KEY_FILE", ""))
    parser.add_argument("--signer-journal-key-file", default=os.getenv("SIGNER_JOURNAL_KEY_FILE", ""))
    parser.add_argument("--evidence-dir", default=str(DEFAULT_EVIDENCE_DIR))
    parser.add_argument("--operator", default="", help="registered operator running the drill (writes the record)")
    parser.add_argument("--operators", default=None, help="operator registry (default ops/operators.json)")
    parser.add_argument("--operator-token-file", default=None)
    parser.add_argument("--drills-dir", default=str(DEFAULT_DRILLS_DIR))
    parser.add_argument("--pg-scratch-dsn", default=None,
                        help="scratch PostgreSQL for the dump (default MARKET_AGENT_BACKUP_SCRATCH_POSTGRES_DSN(_FILE), "
                             "then TEST_POSTGRES_DSN)")
    args = parser.parse_args(argv)
    try:
        drill = run_drill(archive=Path(args.archive) if args.archive else None, backup_root=Path(args.backup_root),
                          runtime_dir=Path(args.runtime_dir), take_backup=not args.latest,
                          evidence_dir=Path(args.evidence_dir), identity=args.identity,
                          journal_key_file=args.journal_key_file,
                          signer_journal_key_file=args.signer_journal_key_file,
                          encrypt=args.encrypt, recipient=args.recipient, pg_scratch_dsn=args.pg_scratch_dsn)
    except Exception as error:
        print(json.dumps({"ok": False, "error": f"{type(error).__name__}: {error}"}), file=sys.stderr)
        return 1
    output = {key: value for key, value in drill.items() if not key.startswith("_")}
    if drill["status"] == "partial":
        output["record"] = None
        output["note"] = ("partial drill: the PostgreSQL dump was not restored and verified, so no exit-gate "
                          "record was written; rerun with a scratch PostgreSQL (--pg-scratch-dsn)")
        print(json.dumps(output, indent=2, sort_keys=True, default=str))
        return PARTIAL_EXIT
    if args.operator:
        try:
            output["record"] = str(record_drill(drill, operator=args.operator, operators_path=args.operators,
                                                token_file=args.operator_token_file, drills_dir=Path(args.drills_dir)))
        except Exception as error:
            output["record_error"] = f"{type(error).__name__}: {error}"
            print(json.dumps(output, indent=2, sort_keys=True, default=str))
            return 2
    else:
        output["record"] = None
        output["note"] = "no --operator: drill not recorded for the exit gate"
    print(json.dumps(output, indent=2, sort_keys=True, default=str))
    return 0 if drill["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
