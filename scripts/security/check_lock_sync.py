#!/usr/bin/env python3
"""Fail if requirements.lock does not pin exactly what requirements.txt pins.

    python scripts/security/check_lock_sync.py [requirements.txt] [requirements.lock]

Every requirement in requirements.txt must be an exact ``name==version`` pin
and the lockfile must carry the same version with hashes. This catches a
dependency bump (for example from Dependabot) that forgot to regenerate the
lockfile.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REQ = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*==\s*(?P<version>[^\s;#]+)")
LOCK = re.compile(r"^(?P<name>[A-Za-z0-9][A-Za-z0-9._-]*)==(?P<version>[^\s;\\]+)")


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def main(argv: list[str]) -> int:
    req_path = Path(argv[1]) if len(argv) > 1 else Path("requirements.txt")
    lock_path = Path(argv[2]) if len(argv) > 2 else Path("requirements.lock")
    problems: list[str] = []

    locked: dict[str, str] = {}
    lock_lines = lock_path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lock_lines):
        match = LOCK.match(line)
        if not match:
            continue
        locked[_norm(match["name"])] = match["version"]
        following = lock_lines[index + 1] if index + 1 < len(lock_lines) else ""
        if "--hash=sha256:" not in line and "--hash=sha256:" not in following:
            problems.append(f"{lock_path}: {match['name']} has no --hash")

    for number, raw in enumerate(req_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = REQ.match(line)
        if not match:
            problems.append(f"{req_path}:{number}: '{line}' is not an exact name==version pin")
            continue
        name, version = _norm(match["name"]), match["version"]
        if name not in locked:
            problems.append(f"{req_path}:{number}: {name} is missing from {lock_path}")
        elif locked[name] != version:
            problems.append(f"{req_path}:{number}: {name}=={version} but {lock_path} has {locked[name]}")

    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        print("Regenerate the lockfile: see [tool.pip-tools] in pyproject.toml", file=sys.stderr)
        return 1
    print(f"lock-sync: ok ({len(locked)} locked packages)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
