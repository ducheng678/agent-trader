#!/usr/bin/env python3
"""Fail if any GitHub Actions `uses:` reference is not pinned to a commit SHA.

    python scripts/security/check_actions_pinned.py [.github/workflows]

Local actions (``./path``) and ``docker://`` images with a sha256 digest are
allowed. Everything else must look like ``owner/repo[/path]@<40-hex-sha>``.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

USES = re.compile(r"^\s*-?\s*uses:\s*(?P<ref>[^\s#]+)")
PINNED = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
DOCKER_DIGEST = re.compile(r"^docker://[^@\s]+@sha256:[0-9a-f]{64}$")


def check(root: Path) -> list[str]:
    problems: list[str] = []
    files = sorted([*root.rglob("*.yml"), *root.rglob("*.yaml")])
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            match = USES.match(line)
            if not match:
                continue
            ref = match.group("ref").strip("'\"")
            if ref.startswith("./") or PINNED.match(ref) or DOCKER_DIGEST.match(ref):
                continue
            problems.append(f"{path}:{number}: '{ref}' is not pinned to a full commit SHA")
    return problems


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path(".github")
    problems = check(root)
    for problem in problems:
        print(problem, file=sys.stderr)
    if problems:
        return 1
    print(f"actions-pinned: ok ({root})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
