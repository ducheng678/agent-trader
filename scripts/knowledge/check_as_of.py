#!/usr/bin/env python3
"""Check knowledge ``as_of`` against git history and maintain the build-time index (AGT-08).

    python scripts/knowledge/check_as_of.py --check            # CI: as_of rule + index up to date
    python scripts/knowledge/check_as_of.py --write            # rebuild knowledge/index.json
    python scripts/knowledge/check_as_of.py --check --tolerance-hours 24

A document's ``as_of`` may not be earlier than the git commit time it was
first added minus the tolerance (24 h), unless its front matter says
``historical: true`` with a ``historical_source`` reference. The index records
``available_at = max(as_of, first commit)``, which point-in-time retrieval
uses; ``--check`` also fails when the index is missing or stale. See
:mod:`market_agent.knowledge.availability`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from market_agent.knowledge.availability import (  # noqa: E402
    DEFAULT_TOLERANCE_SECONDS,
    INDEX_FILE,
    GitHistory,
    build_index,
    check_index,
    collect,
    problems,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", type=Path, default=ROOT / "knowledge")
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--tolerance-hours", type=float, default=DEFAULT_TOLERANCE_SECONDS / 3600)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args(argv)
    history = GitHistory(args.repo_root)
    tolerance = args.tolerance_hours * 3600
    found = problems(collect(args.corpus, args.repo_root, history), tolerance_seconds=tolerance)
    if args.write:
        index = build_index(args.corpus, args.repo_root, history=history)
        (args.corpus / INDEX_FILE).write_text(json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.corpus / INDEX_FILE} ({len(index['documents'])} documents)")
    else:
        found += check_index(args.corpus, args.repo_root, history=history, tolerance_seconds=tolerance)
    for problem in found:
        print(f"knowledge: {problem}", file=sys.stderr)
    if found:
        return 1
    if args.check:
        print("knowledge as_of and index: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
