#!/usr/bin/env python3
"""Fail when a Markdown file links to a repository file that does not exist (AGT-11).

    python scripts/docs/check_links.py            # every git-tracked *.md file
    python scripts/docs/check_links.py README.md  # only the named files

Checks inline links and images (``[text](target)``, ``![alt](target)``) and
reference definitions (``[id]: target``). External links (any URL scheme),
pure anchors (``#section``) and links inside fenced code blocks are skipped;
a ``#fragment`` or ``?query`` on a file link is ignored. A target is
resolved relative to the linking file, or to the repository root when it
starts with ``/``.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_INLINE = re.compile(r"!?\[(?:[^\]\[]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+[\"'][^)]*[\"'])?\s*\)")
_REFERENCE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s+.*)?$")
_FENCE = re.compile(r"^\s{0,3}(```|~~~)")
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
_SKIP_PARTS = {"node_modules", ".git"}


def tracked_markdown() -> list[Path]:
    try:
        output = subprocess.run(("git", "-C", str(ROOT), "ls-files", "-z", "--", "*.md"),
                                check=True, capture_output=True).stdout.decode("utf-8")
        paths = [ROOT / name for name in output.split("\0") if name]
    except (OSError, subprocess.CalledProcessError):
        paths = sorted(ROOT.rglob("*.md"))
    return [path for path in paths if not _SKIP_PARTS & set(path.relative_to(ROOT).parts) and path.is_file()]


def links(text: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    fenced = False
    for number, line in enumerate(text.splitlines(), start=1):
        if _FENCE.match(line):
            fenced = not fenced
            continue
        if fenced:
            continue
        stripped = re.sub(r"`[^`]*`", "", line)  # inline code is not a link
        found.extend((number, match.group(1)) for match in _INLINE.finditer(stripped))
        reference = _REFERENCE.match(stripped)
        if reference:
            found.append((number, reference.group(1)))
    return found


def broken_links(path: Path) -> list[str]:
    problems = []
    for number, target in links(path.read_text(encoding="utf-8")):
        if _SCHEME.match(target) or target.startswith("#"):
            continue
        file_part = re.split(r"[#?]", target, maxsplit=1)[0]
        if not file_part:
            continue
        resolved = (ROOT / file_part.lstrip("/")) if file_part.startswith("/") else (path.parent / file_part)
        if not resolved.exists():
            problems.append(f"{path.relative_to(ROOT)}:{number}: link to missing file {target}")
    return problems


def main(argv: list[str]) -> int:
    files = [Path(item).resolve() for item in argv[1:]] or tracked_markdown()
    problems = [problem for path in files for problem in broken_links(path)]
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print(f"{len(files)} Markdown file(s): every relative link resolves")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
