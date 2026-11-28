#!/usr/bin/env python3
"""Online backup of the runtime SQLite databases, with retention.

Uses the SQLite online backup API (``sqlite3.Connection.backup``), which takes
a consistent snapshot while the trader and backend keep writing (WAL mode
included).  Each run writes one timestamped directory:

    <backup-root>/<YYYYmmddTHHMMSSZ>/
        <database file name>          one snapshot per source database
        manifest.json                 sources, sha256, size, row counts

The run is assembled in a hidden temporary directory and renamed into place
only after every snapshot passed ``PRAGMA integrity_check``, so a partial run
never looks like a valid backup.  Retention keeps the newest ``--keep`` runs
(and optionally drops runs older than ``--max-age-days``).

Examples:
    python scripts/backup/backup_sqlite.py --backup-root backups/sqlite
    python scripts/backup/backup_sqlite.py --db runtime/market_agent_backend.sqlite3 --keep 7
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional

MANIFEST_NAME = "manifest.json"
RUN_NAME_FORMAT = "%Y%m%dT%H%M%SZ"
DEFAULT_RUNTIME_DIR = Path("runtime")
# Database paths the backend reads from the environment (settings.py).
DATABASE_ENV_VARS = (
    "MARKET_AGENT_DATABASE_PATH",
    "MARKET_AGENT_PROMPT_REGISTRY_PATH",
    "MARKET_AGENT_AUDIT_DATABASE_PATH",
    "MARKET_AGENT_MEMORY_DATABASE_PATH",
)
SQLITE_SUFFIXES = (".sqlite3", ".sqlite", ".db")


class BackupError(RuntimeError):
    pass


@dataclass
class BackupFile:
    source: str
    backup: str
    sha256: str
    bytes: int
    integrity: str
    row_counts: dict = field(default_factory=dict)


@dataclass
class BackupRun:
    created_at: str
    run_dir: str
    files: list
    pruned: list = field(default_factory=list)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _quote_identifier(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def table_row_counts(connection: sqlite3.Connection) -> dict:
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return {
        str(name): int(connection.execute(f"SELECT COUNT(*) FROM {_quote_identifier(name)}").fetchone()[0])
        for (name,) in rows
    }


def integrity_check(connection: sqlite3.Connection) -> str:
    results = [str(row[0]) for row in connection.execute("PRAGMA integrity_check").fetchall()]
    return "ok" if results == ["ok"] else "; ".join(results[:20])


def discover_databases(runtime_dir: Path = DEFAULT_RUNTIME_DIR, environ: Optional[dict] = None) -> list:
    environ = os.environ if environ is None else environ
    found: dict = {}
    runtime_dir = Path(runtime_dir)
    if runtime_dir.is_dir():
        for candidate in sorted(runtime_dir.iterdir()):
            if candidate.is_file() and candidate.suffix in SQLITE_SUFFIXES:
                found[candidate.resolve()] = candidate
    for name in DATABASE_ENV_VARS:
        value = str(environ.get(name, "") or "").strip()
        if value and Path(value).is_file():
            found[Path(value).resolve()] = Path(value)
    return list(found.values())


def _snapshot(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise BackupError(f"source database does not exist: {source}")
    # Read-only URI: never create or migrate the source by accident.
    source_connection = sqlite3.connect(f"file:{source.resolve()}?mode=ro", uri=True, timeout=30.0)
    try:
        destination_connection = sqlite3.connect(str(destination))
        try:
            source_connection.backup(destination_connection, pages=1024, sleep=0.05)
            destination_connection.commit()
        finally:
            destination_connection.close()
    finally:
        source_connection.close()


def _unique_names(sources: Iterable[Path]) -> dict:
    names: dict = {}
    used: set = set()
    for source in sources:
        base = Path(source).name
        name = base
        index = 2
        while name in used:
            name = f"{Path(base).stem}-{index}{Path(base).suffix}"
            index += 1
        used.add(name)
        names[Path(source)] = name
    return names


def list_runs(backup_root: Path) -> list:
    backup_root = Path(backup_root)
    if not backup_root.is_dir():
        return []
    runs = []
    for child in backup_root.iterdir():
        if not child.is_dir() or child.name.startswith("."):
            continue
        try:
            datetime.strptime(child.name, RUN_NAME_FORMAT)
        except ValueError:
            continue
        if (child / MANIFEST_NAME).is_file():
            runs.append(child)
    return sorted(runs, key=lambda item: item.name)


def apply_retention(backup_root: Path, keep: int, max_age_days: Optional[float] = None,
                    now: Optional[datetime] = None) -> list:
    if keep < 1:
        raise BackupError("retention must keep at least one backup run")
    now = now or datetime.now(timezone.utc)
    runs = list_runs(backup_root)
    pruned = []
    keep_set = set(runs[-keep:])
    for run in runs:
        expired = False
        if max_age_days is not None and max_age_days > 0:
            created = datetime.strptime(run.name, RUN_NAME_FORMAT).replace(tzinfo=timezone.utc)
            expired = now - created > timedelta(days=max_age_days)
        # The newest run is always kept, whatever its age.
        if run == runs[-1]:
            continue
        if run not in keep_set or expired:
            shutil.rmtree(run)
            pruned.append(str(run))
    return pruned


def backup_databases(sources: Iterable[Path], backup_root: Path, *, keep: int = 14,
                     max_age_days: Optional[float] = None, now: Optional[datetime] = None) -> BackupRun:
    sources = [Path(item) for item in sources]
    if not sources:
        raise BackupError("no databases to back up")
    if keep < 1:
        raise BackupError("retention must keep at least one backup run")
    now = now or datetime.now(timezone.utc)
    backup_root = Path(backup_root)
    backup_root.mkdir(parents=True, exist_ok=True)
    run_name = now.strftime(RUN_NAME_FORMAT)
    final_dir = backup_root / run_name
    if final_dir.exists():
        raise BackupError(f"backup run already exists: {final_dir}")
    staging_dir = backup_root / f".tmp-{run_name}-{os.getpid()}"
    staging_dir.mkdir(parents=True)
    files = []
    try:
        for source, name in _unique_names(sources).items():
            destination = staging_dir / name
            _snapshot(source, destination)
            connection = sqlite3.connect(str(destination))
            try:
                status = integrity_check(connection)
                counts = table_row_counts(connection)
            finally:
                connection.close()
            if status != "ok":
                raise BackupError(f"integrity_check failed for snapshot of {source}: {status}")
            files.append(BackupFile(
                source=str(source.resolve()), backup=name, sha256=sha256_file(destination),
                bytes=destination.stat().st_size, integrity=status, row_counts=counts,
            ))
        manifest = {
            "format": 1,
            "created_at": now.isoformat(),
            "files": [asdict(item) for item in files],
        }
        manifest_path = staging_dir / MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        for item in staging_dir.iterdir():
            with item.open("rb") as handle:
                os.fsync(handle.fileno())
        os.replace(staging_dir, final_dir)
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    pruned = apply_retention(backup_root, keep, max_age_days, now=now)
    return BackupRun(created_at=now.isoformat(), run_dir=str(final_dir),
                     files=[asdict(item) for item in files], pruned=pruned)


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", action="append", default=[], help="database to back up (repeatable); "
                        "default: every *.sqlite3 under --runtime-dir plus MARKET_AGENT_*_PATH databases")
    parser.add_argument("--runtime-dir", default=str(DEFAULT_RUNTIME_DIR))
    parser.add_argument("--backup-root", default=os.getenv("MARKET_AGENT_BACKUP_ROOT", "backups/sqlite"))
    parser.add_argument("--keep", type=int, default=int(os.getenv("MARKET_AGENT_BACKUP_KEEP", "14")),
                        help="number of newest backup runs to keep (default 14)")
    parser.add_argument("--max-age-days", type=float, default=None,
                        help="also delete runs older than this (the newest run is always kept)")
    args = parser.parse_args(argv)
    sources = [Path(item) for item in args.db] or discover_databases(Path(args.runtime_dir))
    try:
        run = backup_databases(sources, Path(args.backup_root), keep=args.keep, max_age_days=args.max_age_days)
    except (BackupError, sqlite3.Error, OSError) as error:
        print(f"[backup] FAILED: {error}", file=sys.stderr)
        return 1
    print(json.dumps(asdict(run), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    started = time.monotonic()
    code = main()
    print(f"[backup] finished in {time.monotonic() - started:.2f}s exit={code}", file=sys.stderr)
    sys.exit(code)
