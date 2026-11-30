#!/usr/bin/env python3
"""Restore an archive written by ``backup.py`` into a target directory and verify it (REL-04).

Steps, each of which fails the restore (exit 1) when it does not hold:

1. the archive's SHA-256 equals the one in its sidecar manifest (when the
   sidecar is next to it);
2. the archive is decrypted (``age -d -i <identity>`` or ``gpg --decrypt``)
   and extracted into ``--target``; members with absolute paths, ``..``,
   links or devices are refused;
3. every file's SHA-256 equals the manifest;
4. every SQLite database passes ``PRAGMA integrity_check`` and has the row
   counts recorded at backup time;
5. the order journal and the signer journal verify: contiguous sequence,
   hash links, entry hashes, the restored high-water anchor and ship cursor,
   and the HMAC when the key is given (``--journal-key-file``,
   ``--signer-journal-key-file``; default ``ORDER_JOURNAL_KEY_FILE`` and
   ``SIGNER_JOURNAL_KEY_FILE``);
6. a PostgreSQL dump is readable (``pg_restore --list``); with
   ``--pg-restore-dsn`` it is also restored into that database
   (``pg_restore --clean --if-exists --no-owner``); with
   ``--pg-scratch-dsn`` it is restored into a fresh scratch database on that
   server, every table's row count is compared with the backup, and the
   scratch database is dropped (the restore drill does this).

Nothing is written outside ``--target`` (except ``--pg-restore-dsn``). The
report (JSON on stdout) maps each store to its restored file and its original
path, so an operator can stop the services and move the files into place.

Examples::

    python scripts/backup/restore.py backups/agent-trader-backup-20261129T020000Z.tar.gz --target /srv/restore
    python scripts/backup/restore.py <archive>.tar.gz.age --identity ~/.config/age/backup.key --target /srv/restore
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(1, str(ROOT))

from backup import MANIFEST_FORMAT, MANIFEST_NAME, postgres_environment, sidecar_path  # noqa: E402
from backup_sqlite import integrity_check, sha256_file, table_row_counts  # noqa: E402


class RestoreError(RuntimeError):
    pass


def _decrypt(archive: Path, work: Path, identity: str) -> Path:
    name = archive.name
    if name.endswith(".tar.gz"):
        return archive
    output = work / name.rsplit(".", 1)[0]
    if name.endswith(".age"):
        if shutil.which("age") is None:
            raise RestoreError("the archive is age-encrypted but age is not installed")
        if not identity:
            raise RestoreError("an age-encrypted archive needs --identity (or MARKET_AGENT_BACKUP_IDENTITY_FILE)")
        argv = ["age", "-d", "-i", identity, "-o", str(output), str(archive)]
    elif name.endswith(".gpg"):
        if shutil.which("gpg") is None:
            raise RestoreError("the archive is gpg-encrypted but gpg is not installed")
        argv = ["gpg", "--batch", "--yes", "--decrypt", "--output", str(output), str(archive)]
    else:
        raise RestoreError(f"unknown archive type: {name}")
    completed = subprocess.run(argv, capture_output=True, text=True, timeout=3600, check=False)  # noqa: S603
    if completed.returncode != 0:
        raise RestoreError(f"decryption failed: {completed.stderr.strip()[-300:]}")
    return output


def _safe_extract(tar_path: Path, target: Path) -> List[str]:
    root = target.resolve()
    names: List[str] = []
    with tarfile.open(tar_path, "r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            if not member.isfile():
                raise RestoreError(f"archive member {member.name!r} is not a regular file")
            path = (root / member.name).resolve()
            if member.name.startswith("/") or ".." in Path(member.name).parts or root not in path.parents:
                raise RestoreError(f"archive member {member.name!r} would land outside the target")
        for member in members:
            destination = root / member.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:  # pragma: no cover - regular files always have data
                raise RestoreError(f"archive member {member.name!r} has no data")
            with source, destination.open("wb") as out:
                shutil.copyfileobj(source, out)
            os.chmod(destination, 0o600)
            names.append(member.name)
    return names


def _load_key(path_text: str) -> Optional[bytes]:
    if not path_text:
        return None
    from market_agent.execution.order_journal import load_hmac_key

    return load_hmac_key(path_text)


def _verify_journal(entry: Dict[str, Any], target: Path, stores: List[Dict[str, Any]],
                    key: Optional[bytes]) -> Dict[str, Any]:
    from market_agent.execution.order_journal import OrderJournal

    path = target / entry["path"]
    marks = {item["kind"]: target / item["path"] for item in stores if item.get("journal") == entry["store"]}
    journal = OrderJournal(path, hmac_key=key,
                           anchor_path=marks.get("journal_anchor", path.with_name(path.name + ".no-anchor")),
                           cursor_path=marks.get("journal_cursor", path.with_name(path.name + ".no-cursor")))
    result = journal.verify(require_hmac=key is not None)
    summary = result.as_dict()
    if entry.get("last_seq") is not None and result.last_seq != int(entry["last_seq"]):
        summary["errors"] = list(summary["errors"]) + [
            {"line": 0, "reason": f"restored journal ends at seq {result.last_seq}, backup recorded {entry['last_seq']}"}]
        summary["ok"] = False
    return summary


def _check_postgres(entry: Dict[str, Any], target: Path, restore_dsn: str) -> List[str]:
    problems: List[str] = []
    dump = target / entry["path"]
    if shutil.which("pg_restore") is None:
        return ["pg_restore is not installed: the PostgreSQL dump could not be checked"]
    listed = subprocess.run(["pg_restore", "--list", str(dump)], capture_output=True, text=True,  # noqa: S603
                            timeout=600, check=False)
    if listed.returncode != 0:
        problems.append(f"pg_restore --list failed: {listed.stderr.strip()[-300:]}")
    elif restore_dsn:
        env = postgres_environment(restore_dsn)
        dbname = env.get("PGDATABASE") or env.get("PGUSER") or "postgres"
        restored = subprocess.run(  # noqa: S603 - fixed argv, credentials only in env
            ["pg_restore", "--clean", "--if-exists", "--no-owner", "--no-privileges", "--exit-on-error",
             f"--dbname={dbname}", str(dump)],
            env=env, capture_output=True, text=True, timeout=3600, check=False)
        if restored.returncode != 0:
            problems.append(f"pg_restore into the target database failed: {restored.stderr.strip()[-300:]}")
    return problems


def verify_postgres_in_scratch(dump: Path, entry: Dict[str, Any], admin_dsn: str, *,
                               name: str = "") -> Dict[str, Any]:
    """Restore ``dump`` into a fresh scratch database on ``admin_dsn``, compare row counts, drop it.

    ``admin_dsn`` must be allowed to ``CREATE DATABASE``. The scratch
    database is always dropped, also when the restore fails. Returns
    ``{"verified": bool, "database": name, "row_counts": {...}, "problems": [...]}``;
    ``verified`` is true only when the restore succeeded and every table's
    row count equals the one recorded at backup time.
    """
    import secrets as _secrets

    import psycopg
    from psycopg import conninfo, sql

    from backup import postgres_row_counts

    database = name or f"agent_trader_restore_drill_{_secrets.token_hex(6)}"
    result: Dict[str, Any] = {"verified": False, "database": database, "problems": []}
    expected = entry.get("row_counts")
    if shutil.which("pg_restore") is None:
        result["problems"].append("pg_restore is not installed")
        return result
    try:
        admin = psycopg.connect(admin_dsn, autocommit=True)
    except Exception as error:
        result["problems"].append(f"cannot connect to the scratch PostgreSQL ({type(error).__name__})")
        return result
    try:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
        try:
            scratch_dsn = conninfo.make_conninfo(admin_dsn, dbname=database)
            env = postgres_environment(scratch_dsn)
            restored = subprocess.run(  # noqa: S603 - fixed argv, credentials only in env
                ["pg_restore", "--no-owner", "--no-privileges", "--exit-on-error", f"--dbname={database}",
                 str(dump)],
                env=env, capture_output=True, text=True, timeout=3600, check=False)
            if restored.returncode != 0:
                result["problems"].append(f"pg_restore into the scratch database failed: "
                                          f"{restored.stderr.strip()[-300:]}")
            else:
                with psycopg.connect(scratch_dsn) as scratch:
                    counts = postgres_row_counts(scratch)
                result["row_counts"] = counts
                if not isinstance(expected, dict):
                    result["problems"].append("the backup recorded no PostgreSQL row counts")
                elif counts != {str(k): int(v) for k, v in expected.items()}:
                    differing = sorted(set(counts) ^ set(expected)
                                       | {k for k in counts if k in expected and counts[k] != int(expected[k])})
                    result["problems"].append(f"row counts differ from the backup: {', '.join(differing[:10])}")
        finally:
            admin.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(database)))
            result["dropped"] = True
    except Exception as error:
        result["problems"].append(f"scratch PostgreSQL restore failed ({type(error).__name__}: {error})")
    finally:
        admin.close()
    result["verified"] = not result["problems"]
    return result


def restore_archive(archive: Path, target: Path, *, identity: str = "", journal_key_file: str = "",
                    signer_journal_key_file: str = "", pg_restore_dsn: str = "", force: bool = False,
                    pg_scratch_dsn: str = "") -> Dict[str, Any]:
    archive = Path(archive)
    target = Path(target)
    report: Dict[str, Any] = {"archive": str(archive), "target": str(target), "ok": False, "stores": [], "problems": []}
    if not archive.is_file():
        raise RestoreError(f"archive not found: {archive}")
    if target.exists() and any(target.iterdir()) and not force:
        raise RestoreError(f"target {target} is not empty (use an empty directory, or --force)")
    sidecar = sidecar_path(archive)
    if sidecar.is_file():
        expected = json.loads(sidecar.read_text(encoding="utf-8")).get("archive_sha256")
        actual = sha256_file(archive)
        report["archive_sha256"] = actual
        if expected != actual:
            raise RestoreError("archive SHA-256 does not match its sidecar manifest (corrupted or replaced)")
    else:
        report["problems_nonfatal"] = [f"no sidecar manifest {sidecar.name}: archive hash not checked"]
    target.mkdir(parents=True, exist_ok=True, mode=0o700)
    keys = {"order_journal": _load_key(journal_key_file), "signer_journal": _load_key(signer_journal_key_file)}
    with tempfile.TemporaryDirectory(prefix="restore-") as work:
        tar_path = _decrypt(archive, Path(work), identity)
        _safe_extract(tar_path, target)
    try:
        manifest = json.loads((target / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise RestoreError(f"archive has no readable {MANIFEST_NAME}: {error}") from None
    if manifest.get("format") != MANIFEST_FORMAT:
        raise RestoreError(f"unknown backup format {manifest.get('format')!r}")
    stores = list(manifest.get("stores") or [])
    report["created_at"] = manifest.get("created_at")
    report["skipped_at_backup"] = manifest.get("skipped", [])
    for entry in stores:
        path = target / str(entry.get("path", ""))
        result: Dict[str, Any] = {"store": entry.get("store"), "kind": entry.get("kind"), "restored": str(path),
                                  "original": entry.get("source"), "problems": []}
        if not path.is_file():
            result["problems"].append("file missing from the archive")
        elif sha256_file(path) != entry.get("sha256"):
            result["problems"].append("sha256 mismatch")
        elif entry.get("kind") == "sqlite":
            connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                result["integrity"] = integrity_check(connection)
                counts = table_row_counts(connection)
            finally:
                connection.close()
            if result["integrity"] != "ok":
                result["problems"].append(f"integrity_check: {result['integrity']}")
            if counts != dict(entry.get("row_counts") or {}):
                result["problems"].append("row counts differ from the backup")
        elif entry.get("kind") == "journal":
            verified = _verify_journal(entry, target, stores, keys.get(str(entry.get("store"))))
            result["journal"] = {k: verified[k] for k in ("ok", "entries", "last_seq", "hmac_checked")}
            if not verified["ok"]:
                result["problems"].extend(f"journal: {error.get('reason')}" for error in verified["errors"])
        elif entry.get("kind") == "postgres":
            result["problems"].extend(_check_postgres(entry, target, pg_restore_dsn))
            if pg_scratch_dsn and not result["problems"]:
                scratch = verify_postgres_in_scratch(path, entry, pg_scratch_dsn)
                result["scratch_restore"] = scratch
                result["problems"].extend(scratch["problems"])
            result["verified"] = bool(result.get("scratch_restore", {}).get("verified"))
        result["ok"] = not result["problems"]
        report["stores"].append(result)
    report["ok"] = bool(report["stores"]) and all(item["ok"] for item in report["stores"])
    if not report["stores"]:
        report["problems"].append("the archive lists no stores")
    return report


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive")
    parser.add_argument("--target", required=True, help="empty directory to restore into")
    parser.add_argument("--identity", default=os.getenv("MARKET_AGENT_BACKUP_IDENTITY_FILE", ""),
                        help="age identity file for an .age archive")
    parser.add_argument("--journal-key-file", default=os.getenv("ORDER_JOURNAL_KEY_FILE", ""))
    parser.add_argument("--signer-journal-key-file", default=os.getenv("SIGNER_JOURNAL_KEY_FILE", ""))
    parser.add_argument("--pg-restore-dsn", default="", help="also restore the PostgreSQL dump into this database")
    parser.add_argument("--pg-scratch-dsn", default="",
                        help="restore the PostgreSQL dump into a scratch database there, verify, drop it")
    parser.add_argument("--force", action="store_true", help="allow a non-empty target directory")
    args = parser.parse_args(argv)
    try:
        report = restore_archive(Path(args.archive), Path(args.target), identity=args.identity,
                                 journal_key_file=args.journal_key_file,
                                 signer_journal_key_file=args.signer_journal_key_file,
                                 pg_restore_dsn=args.pg_restore_dsn, force=args.force,
                                 pg_scratch_dsn=args.pg_scratch_dsn)
    except Exception as error:  # every failure is a failed restore, reported as JSON
        print(json.dumps({"ok": False, "error": f"{type(error).__name__}: {error}"}), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
