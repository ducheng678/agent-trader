#!/usr/bin/env python3
"""Recompute ``bundle_digest`` of prompt bundles under prompts/agents, prompts/live and prompts/support.

    python scripts/prompts/seal_bundle.py prompts/live/live-r3.json   # seal one
    python scripts/prompts/seal_bundle.py --check                     # CI: all sealed

A released bundle is never edited in place: copy it to a new release ID and
revision, edit the copy, seal it, then run ``manifest_digest.py``. The new
release reaches traffic only through shadow, canary and activation, each of
which needs a passing evaluation report for its digest, or for the live
track a two-person approval in ``prompts/live/ACTIVE`` (``docs/prompt-releases.md``).

``--check`` also validates ``prompts/live/ACTIVE``: the pinned release exists,
is not withdrawn and has the pinned bundle digest, and every approval names a
release and digest that exist.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from market_agent.prompt_bundles import (  # noqa: E402
    AGENT_BUNDLE_DIRECTORY,
    LIVE_BUNDLE_DIRECTORY,
    PROMPTS_ROOT,
    PromptBundleError,
    bundle_digest,
    load_live_active,
    load_live_bundle,
    parse_agent_bundle,
    parse_live_bundle,
)
from market_agent.support_prompts import SUPPORT_BUNDLE_DIRECTORY, parse_support_bundle  # noqa: E402


def _bundles() -> list[Path]:
    return sorted([*(PROMPTS_ROOT / AGENT_BUNDLE_DIRECTORY).glob("*.json"),
                   *(PROMPTS_ROOT / LIVE_BUNDLE_DIRECTORY).glob("*.json"),
                   *(PROMPTS_ROOT / SUPPORT_BUNDLE_DIRECTORY).glob("*.json")])


def render(content: dict) -> str:
    content = {key: value for key, value in content.items() if key != "bundle_digest"}
    content["bundle_digest"] = bundle_digest(content)
    return json.dumps(content, ensure_ascii=False, indent=2) + "\n"


def _validate(path: Path, content: dict) -> None:
    if path.parent.name == AGENT_BUNDLE_DIRECTORY:
        parse_agent_bundle(content)
    elif path.parent.name == SUPPORT_BUNDLE_DIRECTORY:
        parse_support_bundle(content)
    else:
        parse_live_bundle(content)


def _check_live_active() -> list[str]:
    try:
        active = load_live_active()
    except PromptBundleError as error:
        return [str(error)]
    problems = []
    for release_id, digest, what in ((active.release_id, active.bundle_digest, "pin"),
                                     *((item.release_id, item.bundle_digest, "approval")
                                       for item in active.approvals)):
        try:
            bundle = load_live_bundle(release_id, strict=True)
        except PromptBundleError as error:
            problems.append(f"prompts/live/ACTIVE {what} {release_id}: {error}")
            continue
        if bundle.bundle_digest != digest:
            problems.append(f"prompts/live/ACTIVE {what} {release_id}: digest does not match the bundle")
        if bundle.withdrawn:
            problems.append(f"prompts/live/ACTIVE {what} {release_id}: release is withdrawn")
    return problems


def main(argv: list[str]) -> int:
    if "--check" in argv:
        problems = []
        for path in _bundles():
            content = json.loads(path.read_text(encoding="utf-8"))
            if content.get("bundle_digest") != bundle_digest(content):
                problems.append(f"{path.relative_to(ROOT)}: bundle_digest is stale")
                continue
            try:
                _validate(path, content)
            except Exception as error:  # noqa: BLE001 - report every bundle
                problems.append(f"{path.relative_to(ROOT)}: {error}")
        problems.extend(_check_live_active())
        for problem in problems:
            print(problem, file=sys.stderr)
        if not problems:
            print(f"{len(_bundles())} prompt bundle(s) sealed and valid; prompts/live/ACTIVE is consistent")
        return 1 if problems else 0
    for name in argv[1:]:
        path = Path(name).resolve()
        content = json.loads(path.read_text(encoding="utf-8"))
        text = render(content)
        _validate(path, json.loads(text))
        path.write_text(text, encoding="utf-8")
        print(f"sealed {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
