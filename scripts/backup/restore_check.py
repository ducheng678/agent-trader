#!/usr/bin/env python3
"""Restore drill for backups written by ``backup_sqlite.py``.

For every database in a backup run's manifest this script:
  1. verifies the snapshot's sha256 against the manifest;
  2. restores it with the SQLite backup API into a temporary directory;
  3. runs ``PRAGMA integrity_check`` on the restored copy;
  4. compares per-table row counts of the restored copy with the counts
     recorded in the manifest (exact match required).
With ``--against-source`` it also reports how the live source differs (the
live database may legitimately have grown since the backup; growth is
reported, a table that shrank or disappeared fails the check).

Exit code 0 means every database restored cleanly.

Examples:
    python scripts/backup/restore_check.py --backup-root backups/sqlite          # newest run
    python scripts/backup/restore_check.py --run backups/sqlite/20261128T120000Z
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backup_sqlite import (  # noqa: E402
    MANIFEST_NAME,
    integrity_check,
    list_runs,
    sha256_file,
    table_row_counts,
)


def _restore(snapshot: Path, destination: Path) -> None:
    source = sqlite3.connect(f"file:{snapshot.resolve()}?mode=ro", uri=True)
    try:
        target = sqlite3.connect(str(destination))
        try:
            source.backup(target)
            target.commit()
        finally:
            target.close()
    finally:
        source.close()


def check_run(run_dir: Path, *, against_source: bool = False, work_dir: Optional[Path] = None) -> dict:
    run_dir = Path(run_dir)
    manifest_path = run_dir / MANIFEST_NAME
    report: dict = {"run_dir": str(run_dir), "ok": True, "files": []}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = list(manifest["files"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        report["ok"] = False
        report["error"] = f"unreadable manifest {manifest_path}: {error}"
        return report
    if not entries:
        report["ok"] = False
        report["error"] = "manifest lists no databases"
        return report
    with tempfile.TemporaryDirectory(prefix="restore-check-", dir=work_dir) as temp:
        for entry in entries:
            result: dict = {"backup": entry.get("backup"), "source": entry.get("source"), "problems": []}
            snapshot = run_dir / str(entry.get("backup", ""))
            try:
                if not snapshot.is_file():
                    raise FileNotFoundError(f"snapshot missing: {snapshot}")
                actual_sha = sha256_file(snapshot)
                if actual_sha != entry.get("sha256"):
                    result["problems"].append("sha256 mismatch: snapshot changed since backup")
                restored = Path(temp) / f"restored-{snapshot.name}"
                _restore(snapshot, restored)
                connection = sqlite3.connect(str(restored))
                try:
                    status = integrity_check(connection)
                    counts = table_row_counts(connection)
                finally:
                    connection.close()
                result["integrity"] = status
                result["row_counts"] = counts
                if status != "ok":
                    result["problems"].append(f"integrity_check: {status}")
                expected = dict(entry.get("row_counts") or {})
                if counts != expected:
                    diff = {
                        table: {"expected": expected.get(table), "restored": counts.get(table)}
                        for table in sorted(set(expected) | set(counts))
                        if expected.get(table) != counts.get(table)
                    }
                    result["problems"].append(f"row count mismatch: {json.dumps(diff, sort_keys=True)}")
                if against_source and entry.get("source"):
                    source_path = Path(str(entry["source"]))
                    if not source_path.is_file():
                        result["problems"].append(f"live source missing: {source_path}")
                    else:
                        live = sqlite3.connect(f"file:{source_path}?mode=ro", uri=True)
                        try:
                            live_counts = table_row_counts(live)
                        finally:
                            live.close()
                        result["live_growth"] = {
                            table: live_counts.get(table, 0) - count for table, count in counts.items()
                            if live_counts.get(table, 0) != count
                        }
                        shrunk = [table for table, count in counts.items()
                                  if table not in live_counts or live_counts[table] < count]
                        if shrunk:
                            result["problems"].append(f"live source lost rows/tables since backup: {shrunk}")
            except (OSError, sqlite3.Error) as error:
                result["problems"].append(f"{type(error).__name__}: {error}")
            result["ok"] = not result["problems"]
            report["ok"] = report["ok"] and result["ok"]
            report["files"].append(result)
    return report


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", help="backup run directory to check")
    group.add_argument("--backup-root", default="backups/sqlite", help="check the newest run under this root")
    parser.add_argument("--against-source", action="store_true",
                        help="also compare with the live source databases")
    args = parser.parse_args(argv)
    if args.run:
        run_dir = Path(args.run)
    else:
        runs = list_runs(Path(args.backup_root))
        if not runs:
            print(f"[restore_check] FAILED: no backup runs under {args.backup_root}", file=sys.stderr)
            return 1
        run_dir = runs[-1]
    report = check_run(run_dir, against_source=args.against_source)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["ok"]:
        print("[restore_check] FAILED", file=sys.stderr)
        return 1
    print("[restore_check] OK", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
