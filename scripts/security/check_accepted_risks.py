#!/usr/bin/env python3
"""Validate security/accepted-risks.yaml and fail on expired acceptances.

    python scripts/security/check_accepted_risks.py
    python scripts/security/check_accepted_risks.py --pip-audit-ignore-args

The first form exits 1 if any entry is malformed, duplicated, expired, or
accepted for longer than the maximum window. The second form validates the
same way and then prints ``--ignore-vuln <id>`` for each active pip-audit
entry, for use as ``pip-audit $(... --pip-audit-ignore-args)``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "security" / "accepted-risks.yaml"
TOOLS = {"pip-audit", "npm-audit", "bandit", "gitleaks", "other"}
REQUIRED = ("id", "tool", "owner", "reason", "accepted", "expires")
MAX_WINDOW_DAYS = 90


def _as_date(value: Any, field: str, index: int, errors: list[str]) -> dt.date | None:
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value.strip())
        except ValueError:
            pass
    errors.append(f"entry {index}: {field} must be a YYYY-MM-DD date, got {value!r}")
    return None


def validate(entries: Any, today: dt.date) -> tuple[list[str], list[dict[str, Any]]]:
    errors: list[str] = []
    active: list[dict[str, Any]] = []
    if entries is None:
        entries = []
    if not isinstance(entries, list):
        return ["top level must be a YAML list (use [] when empty)"], []
    seen: set[tuple[str, str]] = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"entry {index}: must be a mapping")
            continue
        missing = [name for name in REQUIRED if not str(entry.get(name, "") or "").strip()]
        if missing:
            errors.append(f"entry {index}: missing {', '.join(missing)}")
            continue
        unknown = set(entry) - set(REQUIRED) - {"package"}
        if unknown:
            errors.append(f"entry {index} ({entry['id']}): unknown field(s) {', '.join(sorted(unknown))}")
        tool = str(entry["tool"])
        if tool not in TOOLS:
            errors.append(f"entry {index} ({entry['id']}): tool must be one of {sorted(TOOLS)}")
        key = (tool, str(entry["id"]))
        if key in seen:
            errors.append(f"entry {index} ({entry['id']}): duplicate of an earlier entry")
        seen.add(key)
        accepted = _as_date(entry["accepted"], "accepted", index, errors)
        expires = _as_date(entry["expires"], "expires", index, errors)
        if accepted is None or expires is None:
            continue
        if expires < accepted:
            errors.append(f"entry {index} ({entry['id']}): expires is before accepted")
        elif (expires - accepted).days > MAX_WINDOW_DAYS:
            errors.append(f"entry {index} ({entry['id']}): acceptance window exceeds {MAX_WINDOW_DAYS} days")
        if expires < today:
            errors.append(
                f"entry {index} ({entry['id']}): EXPIRED on {expires.isoformat()} "
                f"(owner {entry['owner']}); fix the finding or re-accept it explicitly"
            )
            continue
        active.append(entry)
    return errors, active


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--file", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--today", type=dt.date.fromisoformat, default=None, help="override today's date (tests)")
    parser.add_argument("--pip-audit-ignore-args", action="store_true")
    args = parser.parse_args(argv)

    today = args.today or dt.datetime.now(dt.timezone.utc).date()
    try:
        entries = yaml.safe_load(args.file.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        print(f"accepted-risks: cannot read {args.file}: {exc}", file=sys.stderr)
        return 1

    errors, active = validate(entries, today)
    for error in errors:
        print(f"accepted-risks: {error}", file=sys.stderr)
    if errors:
        return 1

    if args.pip_audit_ignore_args:
        for entry in active:
            if entry["tool"] == "pip-audit":
                print(f"--ignore-vuln {entry['id']}")
    else:
        print(f"accepted-risks: ok ({len(active)} active acceptance(s))", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
