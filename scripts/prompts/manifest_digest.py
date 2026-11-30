#!/usr/bin/env python3
"""Generate or check prompts/MANIFEST.sha256.

    python scripts/prompts/manifest_digest.py           # rewrite the digest file
    python scripts/prompts/manifest_digest.py --check   # CI: fail if it is stale

The digest file lets the backend verify prompt manifests in a tree without
``.git`` (the Docker image, a ``git archive`` export). ``--check`` requires git
and verifies that the file lists exactly the git-tracked ``prompts/*.json``
manifests, that each tracked blob is unchanged in the working tree, and that
each digest matches the file content.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from market_agent.workflow_prompt_config import (  # noqa: E402
    MANIFEST_DIGEST_FILENAME,
    render_manifest_digest,
)

PROMPTS = ROOT / "prompts"
DIGEST = PROMPTS / MANIFEST_DIGEST_FILENAME


def _git_lines(*args: str) -> set[str]:
    output = subprocess.run(
        ("git", "-C", str(ROOT), *args), check=True, capture_output=True, text=True,
    ).stdout
    return {line for line in output.splitlines() if line}


def main(argv: list[str]) -> int:
    expected = render_manifest_digest(prompts_root=PROMPTS, git_root=ROOT)
    if "--check" not in argv:
        DIGEST.write_text(expected, encoding="utf-8")
        print(f"wrote {DIGEST.relative_to(ROOT)}")
        return 0
    problems: list[str] = []
    listed = {line.split("  ", 1)[1] for line in expected.splitlines()}
    tracked = {path for path in _git_lines("ls-files", "--", "prompts") if path.endswith(".json")}
    if listed != tracked:
        problems.append(f"untracked or missing manifests: {sorted(listed ^ tracked)}")
    dirty = sorted(path for path in _git_lines("diff", "--name-only", "HEAD", "--", "prompts")
                   if path.endswith(".json"))
    if dirty:
        problems.append(f"manifests differ from the committed content: {dirty}")
    current = DIGEST.read_text(encoding="utf-8") if DIGEST.is_file() else ""
    if current != expected:
        problems.append(f"{DIGEST.relative_to(ROOT)} is stale; run python scripts/prompts/manifest_digest.py")
    for problem in problems:
        print(problem, file=sys.stderr)
    if not problems:
        print(f"{DIGEST.relative_to(ROOT)} matches {len(tracked)} git-tracked manifest(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
