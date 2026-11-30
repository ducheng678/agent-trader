#!/usr/bin/env python3
"""Back up every durable store of agent-trader into one timestamped archive (REL-04, section 12.1).

What is captured (each store only when it exists; the manifest lists what was
skipped and why):

==================  ==========================================================
SQLite databases    every ``*.sqlite3``/``*.sqlite``/``*.db`` under
                    ``--runtime-dir`` and every database named by the store
                    settings (backend jobs and traces, prompt registry, audit,
                    governed memory, approvals, budget ledger, convergence
                    shadow store, Harness event store, graph checkpoints,
                    outcome memory, security incidents), copied with the SQLite
                    online backup API, then ``PRAGMA integrity_check``
order journal       ``ORDER_JOURNAL_PATH`` with its high-water anchor and ship
                    cursor, copied under a shared ``flock`` so the journal and
                    its anchor are consistent with each other
signer journal      ``SIGNER_JOURNAL_PATH`` with its anchor and ship cursor
outcomes            ``OUTCOME_RECORDER_PATH`` (JSONL)
safety directory    every file in the directories of ``TRADING_HALT_PATH``
                    and ``RISK_GUARD_STATE_PATH`` (the risk guard state with
                    the peak and day-start equity, the halt file while
                    halted), copied under a shared ``flock``
risk session        ``RISK_SESSION_STATE_PATH`` (open sessions and their
                    stops)
PostgreSQL          ``pg_dump --format=custom`` of ``MARKET_AGENT_POSTGRES_DSN``
                    (or ``--pg-dsn``); the password is passed in the
                    environment, never on the command line. The row count of
                    every table is taken in the same snapshot as the dump
                    (``pg_export_snapshot`` + ``pg_dump --snapshot``), so the
                    restore drill can compare them
==================  ==========================================================

``--only STORE[,STORE]`` limits the run to the named stores (the signer user
backs up only ``signer_journal``: agent-trader-signer-journal-ship.service);
``--every-hours N`` skips the run while the newest archive is younger.

Output, under ``--backup-root`` (``MARKET_AGENT_BACKUP_ROOT``, default
``backups``)::

    agent-trader-backup-<YYYYmmddTHHMMSSZ>.tar.gz[.age|.gpg]   the archive
    agent-trader-backup-<YYYYmmddTHHMMSSZ>.manifest.json       sidecar: archive SHA-256 + manifest

Inside the archive, ``manifest.json`` lists every file with its SHA-256, size,
SQLite integrity result and row counts, and the journals' last sequence
number. The archive is written to a temporary name and renamed only when
complete; the newest ``--keep`` archives are kept.

Encryption (``--encrypt`` or ``MARKET_AGENT_BACKUP_ENCRYPTION``):

* ``age`` with ``--recipient``/``MARKET_AGENT_BACKUP_RECIPIENT`` (an age public
  key or ``-R`` recipients file path); restore needs the identity file;
* ``gpg`` with a recipient key id (``gpg --encrypt``); restore uses the
  operator's keyring;
* ``none`` (default in development). The archive then holds the journals and
  databases in clear text: keep the backup root owner-only (it is created
  ``0700``) and encrypt before it leaves the host. **Strict mode**
  (``market_agent.security.environment.is_strict``: production, staging, any
  live trading) refuses ``none``: the backup fails before anything is
  written. A requested tool that is not installed fails the backup; it never
  falls back to clear text.

Examples::

    python scripts/backup/backup.py --backup-root /var/backups/agent-trader
    python scripts/backup/backup.py --encrypt age --recipient age1...
    python scripts/backup/restore.py <archive> --target /srv/restore-check
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
# The repository root, for the shared secret-file rules (market_agent.execution.key_custody).
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from backup_sqlite import (  # noqa: E402
    SQLITE_SUFFIXES,
    _snapshot,
    integrity_check,
    sha256_file,
    table_row_counts,
)

ARCHIVE_PREFIX = "agent-trader-backup-"
RUN_FORMAT = "%Y%m%dT%H%M%SZ"
MANIFEST_NAME = "manifest.json"
MANIFEST_FORMAT = "agent-trader-backup-v1"
ENCRYPTIONS = ("none", "age", "gpg")

# (store name, environment variable, default path or "")
SQLITE_STORES = (
    ("backend_jobs", "MARKET_AGENT_DATABASE_PATH", "runtime/market_agent_backend.sqlite3"),
    ("prompt_registry", "MARKET_AGENT_PROMPT_REGISTRY_PATH", "runtime/prompt_releases.sqlite3"),
    ("workflow_audit", "MARKET_AGENT_AUDIT_DATABASE_PATH", "runtime/workflow_audit.sqlite3"),
    ("memory", "MARKET_AGENT_MEMORY_DATABASE_PATH", "runtime/workflow_memory.sqlite3"),
    ("approvals", "WORKFLOW_APPROVAL_DATABASE_PATH", ""),
    ("budget_ledger", "LLM_BUDGET_DATABASE_PATH", "runtime/llm_budget.sqlite3"),
    ("convergence", "SHADOW_STORE_PATH", "runtime/convergence/shadow.sqlite3"),
    ("harness_events", "MARKET_AGENT_HARNESS_EVENT_STORE_PATH", "runtime/harness_events.sqlite3"),
    ("graph_checkpoints", "WORKFLOW_GRAPH_CHECKPOINT_PATH", ""),
    ("outcome_memory", "OUTCOME_MEMORY_DB_PATH", ""),
    ("security_incidents", "SECURITY_INCIDENT_DB", ""),
)
JOURNALS = (
    # (store, path variable, default, anchor variable, cursor variable)
    ("order_journal", "ORDER_JOURNAL_PATH", "runtime/journal/orders.jsonl",
     "ORDER_JOURNAL_ANCHOR_PATH", "ORDER_JOURNAL_SHIP_CURSOR_PATH"),
    ("signer_journal", "SIGNER_JOURNAL_PATH", "",
     "SIGNER_JOURNAL_ANCHOR_PATH", "SIGNER_JOURNAL_SHIP_CURSOR_PATH"),
)
PLAIN_FILES = (
    ("outcomes", "OUTCOME_RECORDER_PATH", ""),
    # Open risk sessions (stops, exits) the trader resumes after a restart.
    ("risk_session_state", "RISK_SESSION_STATE_PATH", "runtime/risk_session_state.json"),
)
# The safety directory: the risk guard state (peak and day-start equity, the
# drawdown and daily-loss baselines) and the halt file. Every regular file in
# the directories of these paths is captured; the halt file exists only while
# trading is halted.
SAFETY_PATHS = (
    ("risk_guard_state", "RISK_GUARD_STATE_PATH", "runtime/risk_guard_state.json"),
    ("trading_halt", "TRADING_HALT_PATH", "runtime/trading_halt.json"),
)


class BackupError(RuntimeError):
    pass


@dataclass(frozen=True)
class Source:
    store: str
    kind: str  # sqlite | journal | journal_anchor | journal_cursor | file
    path: Path
    journal: str = ""  # for anchors and cursors: the journal store they belong to


def _env_path(env: Mapping[str, str], name: str, default: str) -> Optional[Path]:
    text = str(env.get(name, "") or "").strip() or default
    return Path(text) if text else None


def _store_selected(only: Optional[Sequence[str]], store: str) -> bool:
    if not only:
        return True
    base = store.split(".", 1)[0].split(":", 1)[0]
    return store in only or base in only


def discover_sources(env: Mapping[str, str], runtime_dir: Optional[Path],
                     only: Optional[Sequence[str]] = None) -> tuple[List[Source], List[Dict[str, str]]]:
    """Every durable store that exists, and the configured ones that do not (``skipped``).

    ``only`` limits discovery to those store names (``safety`` for the whole
    safety directory, ``runtime`` for the SQLite scan of ``runtime_dir``).
    """
    sources: List[Source] = []
    skipped: List[Dict[str, str]] = []
    seen: set = set()

    def add(source: Source) -> None:
        if not _store_selected(only, source.store):
            return
        key = source.path.resolve()
        if key in seen:
            return
        seen.add(key)
        sources.append(source)

    def wanted(store: str) -> bool:
        return _store_selected(only, store)

    for store, variable, default in SQLITE_STORES:
        path = _env_path(env, variable, default)
        if path is None or not wanted(store):
            continue
        if path.is_file():
            add(Source(store, "sqlite", path))
        elif str(env.get(variable, "") or "").strip():
            skipped.append({"store": store, "source": str(path), "reason": "configured but missing"})
    for store, variable, default, anchor_var, cursor_var in JOURNALS:
        path = _env_path(env, variable, default)
        if path is None or not wanted(store):
            continue
        if not path.is_file():
            skipped.append({"store": store, "source": str(path), "reason": "missing"})
            continue
        add(Source(store, "journal", path))
        anchor = _env_path(env, anchor_var, "") or path.with_name(path.name + ".anchor")
        cursor = _env_path(env, cursor_var, "") or path.with_name(path.name + ".shipped")
        for kind, mark in (("journal_anchor", anchor), ("journal_cursor", cursor)):
            if mark.is_file():
                add(Source(f"{store}.{kind.split('_')[1]}", kind, mark, journal=store))
    for store, variable, default in PLAIN_FILES:
        path = _env_path(env, variable, default)
        if path is None or not wanted(store):
            continue
        if path.is_file():
            add(Source(store, "file", path))
        else:
            skipped.append({"store": store, "source": str(path), "reason": "missing"})
    if wanted("safety"):
        directories: List[Path] = []
        for store, variable, default in SAFETY_PATHS:
            path = _env_path(env, variable, default)
            if path is None:
                continue
            if path.is_file():
                add(Source(f"safety:{store}", "file", path))
            elif store == "trading_halt":
                skipped.append({"store": f"safety:{store}", "source": str(path),
                                "reason": "absent (trading is not halted)"})
            else:
                skipped.append({"store": f"safety:{store}", "source": str(path), "reason": "missing"})
            # Only a configured path names the safety directory (the default
            # lives in runtime/, whose stores are discovered on their own).
            configured = bool(str(env.get(variable, "") or "").strip())
            if configured and path.parent.is_dir() and path.parent not in directories:
                directories.append(path.parent)
        for directory in directories:
            if runtime_dir is not None and directory.resolve() == runtime_dir.resolve():
                continue  # the runtime directory itself is not the safety directory
            for candidate in sorted(directory.iterdir()):
                if candidate.is_file() and not candidate.is_symlink() and not candidate.name.startswith("."):
                    add(Source(f"safety:{candidate.name}", "file", candidate))
    if runtime_dir is not None and wanted("runtime") and runtime_dir.is_dir():
        for candidate in sorted(runtime_dir.rglob("*")):
            if candidate.is_file() and candidate.suffix in SQLITE_SUFFIXES and not candidate.is_symlink():
                relative = candidate.relative_to(runtime_dir).as_posix()
                add(Source(f"runtime:{relative}", "sqlite", candidate))
    return sources, skipped


def _member_name(source: Source, used: set) -> str:
    folder = {"sqlite": "sqlite", "file": "files"}.get(source.kind, "journals")
    if source.kind == "file" and source.store.startswith("safety:"):
        folder = "safety"
    base = f"{folder}/{source.store.replace(':', '_').replace('/', '_')}"
    suffix = "".join(source.path.suffixes[-1:]) if source.kind in {"sqlite", "journal", "file"} else ".json"
    name, index = base + suffix, 2
    while name in used:
        name, index = f"{base}-{index}{suffix}", index + 1
    used.add(name)
    return name


def _copy_locked(source: Path, destination: Path) -> None:
    """Copy under a shared flock: journal appenders hold an exclusive one while writing line + anchor."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        try:
            with destination.open("wb") as out:
                shutil.copyfileobj(handle, out)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _journal_summary(path: Path) -> Dict[str, Any]:
    last_seq, entries = 0, 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            entries += 1
            try:
                last_seq = int(json.loads(line).get("seq", last_seq))
            except (ValueError, AttributeError, TypeError):
                pass
    return {"entries": entries, "last_seq": last_seq}


def _capture_journal_group(journal: Source, marks: Sequence[Source], names: Dict[Source, str], payload: Path) -> None:
    """Copy a journal and its anchor/cursor while holding the journal's shared lock."""
    with journal.path.open("rb") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_SH)
        try:
            target = payload / names[journal]
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as out:
                shutil.copyfileobj(handle, out)
            for mark in marks:
                mark_target = payload / names[mark]
                mark_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(mark.path, mark_target)
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# ------------------------------------------------------------------ PostgreSQL


_PG_ENV = {"host": "PGHOST", "hostaddr": "PGHOSTADDR", "port": "PGPORT", "user": "PGUSER", "password": "PGPASSWORD",
           "dbname": "PGDATABASE", "sslmode": "PGSSLMODE", "sslrootcert": "PGSSLROOTCERT", "sslcert": "PGSSLCERT",
           "sslkey": "PGSSLKEY", "connect_timeout": "PGCONNECT_TIMEOUT", "application_name": "PGAPPNAME",
           "options": "PGOPTIONS", "passfile": "PGPASSFILE", "service": "PGSERVICE"}


def postgres_environment(dsn: str, base: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """libpq environment variables for ``dsn``, so no credential appears in a process listing."""
    try:
        from psycopg.conninfo import conninfo_to_dict
    except ImportError as error:  # pragma: no cover - psycopg is a locked dependency
        raise BackupError("parsing the PostgreSQL DSN needs psycopg") from error
    try:
        params = conninfo_to_dict(dsn)
    except Exception as error:
        raise BackupError(f"MARKET_AGENT_POSTGRES_DSN is not a valid connection string ({type(error).__name__})") from None
    env = dict(os.environ if base is None else base)
    for key, value in params.items():
        variable = _PG_ENV.get(str(key))
        if variable is None:
            raise BackupError(f"DSN parameter {key!r} is not supported by the backup (use the libpq environment)")
        if value is not None:
            env[variable] = str(value)
    return env


_USER_TABLES_SQL = (
    "SELECT n.nspname, c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
    "WHERE c.relkind IN ('r', 'p') AND n.nspname NOT IN ('pg_catalog', 'information_schema') "
    "AND n.nspname NOT LIKE 'pg_toast%' AND n.nspname NOT LIKE 'pg_temp%' ORDER BY 1, 2"
)


def postgres_row_counts(connection: Any) -> Dict[str, int]:
    """``{"schema.table": rows}`` for every user table, on ``connection``'s current snapshot."""
    from psycopg import sql

    counts: Dict[str, int] = {}
    for schema, table in connection.execute(_USER_TABLES_SQL).fetchall():
        query = sql.SQL("SELECT count(*) FROM {}.{}").format(sql.Identifier(schema), sql.Identifier(table))
        row = connection.execute(query).fetchone()
        counts[f"{schema}.{table}"] = int(row[0]) if row else 0
    return counts


def dump_postgres(dsn: str, destination: Path, *, pg_dump: str = "pg_dump", pg_restore: str = "pg_restore") -> Dict[str, Any]:
    """``pg_dump`` of ``dsn`` plus the row count of every table, both on one exported snapshot."""
    if shutil.which(pg_dump) is None:
        raise BackupError("MARKET_AGENT_POSTGRES_DSN is set but pg_dump is not installed")
    env = postgres_environment(dsn)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        import psycopg
    except ImportError as error:  # pragma: no cover - psycopg is a locked dependency
        raise BackupError("the PostgreSQL backup needs psycopg") from error
    try:
        # autocommit: the explicit BEGIN below opens the one repeatable-read transaction.
        connection = psycopg.connect(dsn, autocommit=True)
    except Exception as error:
        raise BackupError(f"cannot connect to PostgreSQL for the backup ({type(error).__name__})") from None
    try:
        # A repeatable-read snapshot held open while pg_dump uses it: the row
        # counts describe exactly the data in the dump.
        connection.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        exported = connection.execute("SELECT pg_export_snapshot()").fetchone()
        if not exported:
            raise BackupError("PostgreSQL did not export a snapshot for the backup")
        snapshot = str(exported[0])
        row_counts = postgres_row_counts(connection)
        completed = subprocess.run(  # noqa: S603 - fixed argv, credentials only in env
            [pg_dump, "--format=custom", "--no-owner", "--no-privileges", f"--snapshot={snapshot}",
             f"--file={destination}"],
            env=env, capture_output=True, text=True, timeout=3600, check=False)
    finally:
        try:
            connection.execute("ROLLBACK")
        finally:
            connection.close()
    if completed.returncode != 0:
        raise BackupError(f"pg_dump failed (exit {completed.returncode}): {completed.stderr.strip()[-500:]}")
    listing: Dict[str, Any] = {"row_counts": row_counts}
    if shutil.which(pg_restore) is not None:
        checked = subprocess.run([pg_restore, "--list", str(destination)],  # noqa: S603
                                 capture_output=True, text=True, timeout=600, check=False)
        if checked.returncode != 0:
            raise BackupError(f"pg_restore --list cannot read the dump: {checked.stderr.strip()[-300:]}")
        listing["toc_entries"] = sum(1 for line in checked.stdout.splitlines() if line and not line.startswith(";"))
    return listing


# ------------------------------------------------------------------ encryption


def encrypt_file(path: Path, method: str, recipient: str) -> Path:
    if method == "none":
        return path
    if not recipient:
        raise BackupError(f"--encrypt {method} needs --recipient (or MARKET_AGENT_BACKUP_RECIPIENT)")
    tool = "age" if method == "age" else "gpg"
    if shutil.which(tool) is None:
        raise BackupError(f"--encrypt {method} requested but {tool} is not installed; refusing to write clear text")
    output = path.with_name(path.name + (".age" if method == "age" else ".gpg"))
    if method == "age":
        flag = "-R" if Path(recipient).is_file() else "-r"
        argv = ["age", flag, recipient, "-o", str(output), str(path)]
    else:
        argv = ["gpg", "--batch", "--yes", "--trust-model", "always", "--encrypt", "--recipient", recipient,
                "--output", str(output), str(path)]
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=3600, check=False)  # noqa: S603
    if completed.returncode != 0:
        output.unlink(missing_ok=True)
        raise BackupError(f"{tool} encryption failed: {completed.stderr.strip()[-300:]}")
    path.unlink()
    return output


# ------------------------------------------------------------------ the run


def list_archives(backup_root: Path) -> List[Path]:
    if not backup_root.is_dir():
        return []
    return sorted(path for path in backup_root.iterdir()
                  if path.name.startswith(ARCHIVE_PREFIX) and ".tar.gz" in path.name and path.is_file())


def sidecar_path(archive: Path) -> Path:
    stem = archive.name.split(".tar.gz", 1)[0]
    return archive.with_name(stem + ".manifest.json")


def apply_retention(backup_root: Path, keep: int) -> List[str]:
    if keep < 1:
        raise BackupError("retention must keep at least one archive")
    archives = list_archives(backup_root)
    pruned = []
    for archive in archives[:-keep]:
        archive.unlink()
        sidecar_path(archive).unlink(missing_ok=True)
        pruned.append(str(archive))
    return pruned


def cleartext_refusal(encrypt: str, env: Optional[Mapping[str, str]] = None) -> str:
    """Why a clear-text backup is refused here ("" when it is allowed: development only)."""
    from market_agent.security.environment import environment_name, is_strict

    source = os.environ if env is None else env
    if encrypt == "none" and is_strict(source):
        return (f"strict mode (MARKET_AGENT_ENVIRONMENT={environment_name(source) or 'unset'}) refuses a clear-text "
                "backup: set MARKET_AGENT_BACKUP_ENCRYPTION=age|gpg and MARKET_AGENT_BACKUP_RECIPIENT")
    return ""


def newest_archive_age_hours(backup_root: Path, now: datetime) -> Optional[float]:
    archives = list_archives(backup_root)
    if not archives:
        return None
    stamp = archives[-1].name[len(ARCHIVE_PREFIX):].split(".", 1)[0]
    try:
        created = datetime.strptime(stamp, RUN_FORMAT).replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    return (now - created).total_seconds() / 3600.0


def run_backup(*, backup_root: Path, runtime_dir: Optional[Path] = Path("runtime"),
               env: Optional[Mapping[str, str]] = None, pg_dsn: str = "", encrypt: str = "none",
               recipient: str = "", keep: int = 14, now: Optional[datetime] = None,
               only: Optional[Sequence[str]] = None, every_hours: float = 0.0) -> Dict[str, Any]:
    source_env = os.environ if env is None else env
    if encrypt not in ENCRYPTIONS:
        raise BackupError(f"--encrypt must be one of {', '.join(ENCRYPTIONS)}")
    refusal = cleartext_refusal(encrypt, source_env)
    if refusal:
        raise BackupError(refusal)
    moment = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    stamp = moment.strftime(RUN_FORMAT)
    if every_hours > 0:
        age = newest_archive_age_hours(backup_root, moment)
        if age is not None and age < every_hours:
            return {"ok": True, "skipped_run": True, "archive": None,
                    "reason": f"newest archive is {age:.1f} h old (< --every-hours {every_hours:g})"}
    backup_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    archive = backup_root / f"{ARCHIVE_PREFIX}{stamp}.tar.gz"
    if archive.exists() or any(path.name.startswith(archive.name) for path in backup_root.iterdir()):
        raise BackupError(f"backup {archive.name} already exists")
    sources, skipped = discover_sources(source_env, runtime_dir, only)
    from market_agent.execution.key_custody import secret_from_environment

    dsn = ""
    if _store_selected(only, "postgres"):
        dsn = pg_dsn or secret_from_environment(source_env, "MARKET_AGENT_POSTGRES_DSN",
                                                "MARKET_AGENT_POSTGRES_DSN_FILE")
    if not sources and not dsn:
        raise BackupError("no durable store found to back up")
    staging = backup_root / f".tmp-{stamp}-{os.getpid()}"
    staging.mkdir(mode=0o700)
    payload = staging / "payload"
    payload.mkdir()
    try:
        used: set = set()
        names = {source: _member_name(source, used) for source in sources}
        entries: List[Dict[str, Any]] = []
        journals = [source for source in sources if source.kind == "journal"]
        marks = {journal.store: [s for s in sources if s.journal == journal.store] for journal in journals}
        for journal in journals:
            _capture_journal_group(journal, marks[journal.store], names, payload)
        for source in sources:
            target = payload / names[source]
            entry: Dict[str, Any] = {"store": source.store, "kind": source.kind, "source": str(source.path.resolve()),
                                     "path": names[source]}
            if source.journal:
                entry["journal"] = source.journal
            if source.kind == "sqlite":
                target.parent.mkdir(parents=True, exist_ok=True)
                _snapshot(source.path, target)
                connection = sqlite3.connect(str(target))
                try:
                    entry["integrity"] = integrity_check(connection)
                    entry["row_counts"] = table_row_counts(connection)
                finally:
                    connection.close()
                if entry["integrity"] != "ok":
                    raise BackupError(f"integrity_check failed for the snapshot of {source.path}: {entry['integrity']}")
            elif source.kind == "file":
                _copy_locked(source.path, target)
            if source.kind == "journal":
                entry.update(_journal_summary(target))
            entry["sha256"] = sha256_file(target)
            entry["bytes"] = target.stat().st_size
            entries.append(entry)
        if dsn:
            target = payload / "postgres" / "market_agent.dump"
            listing = dump_postgres(dsn, target)
            entries.append({"store": "postgres", "kind": "postgres", "source": "MARKET_AGENT_POSTGRES_DSN",
                            "path": "postgres/market_agent.dump", "sha256": sha256_file(target),
                            "bytes": target.stat().st_size, **listing})
        manifest = {"format": MANIFEST_FORMAT, "created_at": moment.isoformat(), "host": socket.gethostname(),
                    "encryption": encrypt, "stores": entries, "skipped": skipped}
        if only:
            manifest["only"] = sorted(only)
        (payload / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        partial = staging / archive.name
        with tarfile.open(partial, "w:gz") as tar:
            for item in sorted(payload.rglob("*")):
                if item.is_file():
                    tar.add(item, arcname=item.relative_to(payload).as_posix(), recursive=False)
        final_partial = encrypt_file(partial, encrypt, recipient)
        archive_sha = sha256_file(final_partial)
        final = backup_root / final_partial.name
        with final_partial.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(final_partial, final)
        sidecar = {"archive": final.name, "archive_sha256": archive_sha, "manifest": manifest}
        sidecar_path(final).write_text(json.dumps(sidecar, indent=2, sort_keys=True), encoding="utf-8")
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    pruned = apply_retention(backup_root, keep)
    return {"ok": True, "archive": str(final), "archive_sha256": archive_sha, "encryption": encrypt,
            "stores": [{"store": e["store"], "kind": e["kind"], "sha256": e["sha256"]} for e in entries],
            "skipped": skipped, "pruned": pruned}


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backup-root", default=os.getenv("MARKET_AGENT_BACKUP_ROOT", "backups"))
    parser.add_argument("--runtime-dir", default="runtime")
    parser.add_argument("--pg-dsn", default="", help="default MARKET_AGENT_POSTGRES_DSN")
    parser.add_argument("--encrypt", choices=ENCRYPTIONS,
                        default=os.getenv("MARKET_AGENT_BACKUP_ENCRYPTION", "none") or "none")
    parser.add_argument("--recipient", default=os.getenv("MARKET_AGENT_BACKUP_RECIPIENT", ""),
                        help="age public key or recipients file, or gpg key id")
    parser.add_argument("--keep", type=int, default=int(os.getenv("MARKET_AGENT_BACKUP_KEEP", "14") or 14))
    parser.add_argument("--only", default="", help="comma-separated store names to back up (default: every store)")
    parser.add_argument("--every-hours", type=float, default=0.0,
                        help="skip the run while the newest archive is younger than this")
    args = parser.parse_args(argv)
    started = time.monotonic()
    only = [item.strip() for item in str(args.only or "").split(",") if item.strip()] or None
    try:
        result = run_backup(backup_root=Path(args.backup_root),
                            runtime_dir=Path(args.runtime_dir) if args.runtime_dir else None,
                            pg_dsn=args.pg_dsn, encrypt=args.encrypt, recipient=args.recipient, keep=args.keep,
                            only=only, every_hours=args.every_hours)
    except (BackupError, OSError, sqlite3.Error, subprocess.SubprocessError) as error:
        print(json.dumps({"ok": False, "error": str(error)}), file=sys.stderr)
        return 1
    result["seconds"] = round(time.monotonic() - started, 3)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
