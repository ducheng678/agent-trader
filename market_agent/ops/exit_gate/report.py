"""Build, render and write the exit-gate scorecard (JSON ``exit-gate-scorecard-v1`` plus markdown)."""

from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess  # nosec B404 - read-only git plumbing on this repository
from typing import Any, Mapping, Optional

from market_agent.ops.exit_gate.acceptance import SCORECARD_SCHEMA, SIGNOFF_ITEM, checklist, minimum_evidence
from market_agent.ops.exit_gate.context import REPOSITORY_ROOT, GateContext, iso
from market_agent.ops.exit_gate.dimensions import DIMENSIONS, Measurements
from market_agent.ops.exit_gate.model import FAIL, PASS, Item, combine


def code_revision(root: Path = REPOSITORY_ROOT) -> Optional[str]:
    try:
        result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],  # nosec B603 B607 - fixed argv
                                capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def build_scorecard(ctx: GateContext, *, repo_root: Path = REPOSITORY_ROOT) -> dict[str, Any]:
    """Evaluate all six dimensions, the minimum evidence and the checklist together."""

    measurements = Measurements(ctx)
    dimensions = [build(ctx, measurements) for build in DIMENSIONS]
    minimum = minimum_evidence(ctx, measurements)
    items: dict[str, Item] = {item.id: item for section in [*dimensions, minimum] for item in section.items}
    listed = checklist(ctx, items, measurements, repo_root)
    sections = [*dimensions, minimum, listed]
    statuses = [section.status for section in sections]
    without_signoff = [section.status for section in [*dimensions, minimum]]
    without_signoff.append(combine(item.status for item in listed.items if item.id != SIGNOFF_ITEM))
    config_bytes = ctx.config_path.read_bytes()
    bounds = ctx.window_bounds
    return {
        "schema": SCORECARD_SCHEMA,
        "generated_at": iso(ctx.now),
        "since": iso(ctx.since),
        "code_revision": code_revision(repo_root),
        "verdict": PASS if all(status == PASS for status in statuses) else FAIL,
        "evidence_verdict": PASS if all(status == PASS for status in without_signoff) else FAIL,
        "shadow_window": {"start": iso(bounds[0]), "end": iso(bounds[1])} if bounds else None,
        "config": {"path": str(ctx.config_path), "sha256": sha256(config_bytes).hexdigest()},
        "dimensions": [section.as_dict() for section in dimensions],
        "minimum_evidence": minimum.as_dict(),
        "checklist": listed.as_dict(),
        "rule": "Every dimension, the minimum evidence and every checklist item must be PASS. NO-EVIDENCE counts as "
                "a failure. evidence_verdict excludes only the go/no-go sign-off, which links a scorecard whose "
                "evidence_verdict is PASS.",
    }


SCORECARD_SECTIONS = ("reliability", "action_safety", "security", "observability", "maintainability", "cost")
_HEX64 = frozenset("0123456789abcdef")


def _section_problems(name: str, section: Any) -> list[str]:
    from market_agent.ops.exit_gate.model import STATUSES

    if not isinstance(section, Mapping):
        return [f"{name} is not an object"]
    problems: list[str] = []
    items = section.get("items")
    if not isinstance(items, list) or not items:
        return [f"{name} has no items"]
    statuses = []
    for index, item in enumerate(items):
        if not isinstance(item, Mapping) or not str(item.get("id") or "").strip():
            problems.append(f"{name} item {index} has no id")
            continue
        if item.get("status") not in STATUSES:
            problems.append(f"{name} item {item.get('id')} has an unknown status")
        if not isinstance(item.get("artifacts"), list) or not isinstance(item.get("detail"), str):
            problems.append(f"{name} item {item.get('id')} needs detail and artifacts")
        statuses.append(str(item.get("status")))
    if section.get("status") != combine(statuses):
        problems.append(f"{name} status {section.get('status')!r} does not follow from its items")
    return problems


def scorecard_problems(card: Any) -> list[str]:
    """Every reason ``card`` is not a well-formed ``exit-gate-scorecard-v1`` (empty when it is).

    Structure (schema, time, config hash, the six dimensions, minimum
    evidence, checklist; every item with id, status, detail and artifacts)
    and consistency: each section's status is the roll-up of its items and
    ``verdict`` is ``PASS`` exactly when every section is. A hand-written
    ``{}`` or ``{"verdict": "PASS"}`` fails.
    """

    from market_agent.ops.exit_gate.drills import parse_time

    if not isinstance(card, Mapping):
        return ["not a JSON object"]
    if card.get("schema") != SCORECARD_SCHEMA:
        return [f"schema must be {SCORECARD_SCHEMA}"]
    problems: list[str] = []
    if parse_time(card.get("generated_at")) is None:
        problems.append("generated_at must be an ISO timestamp with a timezone")
    for key in ("verdict", "evidence_verdict"):
        if card.get(key) not in (PASS, FAIL):
            problems.append(f"{key} must be PASS or FAIL")
    config = card.get("config")
    digest = str((config or {}).get("sha256") or "") if isinstance(config, Mapping) else ""
    if len(digest) != 64 or not set(digest) <= _HEX64:
        problems.append("config.sha256 must be a SHA-256")
    dimensions = card.get("dimensions")
    if not isinstance(dimensions, list) or [d.get("id") if isinstance(d, Mapping) else None
                                            for d in dimensions] != list(SCORECARD_SECTIONS):
        problems.append("dimensions must be the six dimensions in order: " + ", ".join(SCORECARD_SECTIONS))
        dimensions = []
    sections = [*dimensions, card.get("minimum_evidence"), card.get("checklist")]
    names = [*SCORECARD_SECTIONS, "minimum_evidence", "checklist"]
    for name, section in zip(names, sections):
        problems.extend(_section_problems(name, section))
    if not problems:
        overall = PASS if all(section["status"] == PASS for section in sections) else FAIL
        if card.get("verdict") != overall:
            problems.append(f"verdict {card.get('verdict')} does not follow from the sections ({overall})")
    return problems


def _link(artifact: str, base: Optional[Path]) -> str:
    if "://" in artifact:
        return f"[{artifact}]({artifact})"
    target = Path(artifact)
    if not target.exists():
        return f"`{artifact}` (not found)"
    href = artifact
    if base is not None:
        try:
            href = os.path.relpath(target.resolve(), base.resolve())
        except ValueError:
            href = str(target.resolve())
    return f"[`{artifact}`]({href.replace(' ', '%20')})"


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _section_lines(section: Mapping[str, Any], base: Optional[Path]) -> list[str]:
    lines = [f"## {section['name']}: {section['status']}", "", f"_{section['question']}_", "",
             "| Evidence | Status | Finding | Relied on |", "|---|---|---|---|"]
    for item in section["items"]:
        links = "<br>".join(_link(artifact, base) for artifact in item["artifacts"]) or "none"
        lines.append(f"| {item['id']} {_cell(item['title'])} | **{item['status']}** | {_cell(item['detail'])} | {links} |")
    return lines + [""]


def render_markdown(card: Mapping[str, Any], *, base: Optional[Path] = None) -> str:
    """One page; artifact links are relative to ``base`` (the directory the markdown is written to)."""

    window = card.get("shadow_window") or {}
    lines = [f"# Dry-run exit gate: {card['verdict']}", "",
             f"Generated {card['generated_at']} at code revision `{card.get('code_revision') or 'unknown'}`. "
             f"Shadow window: {window.get('start', 'none')} .. {window.get('end', 'none')}. "
             f"Evidence verdict (all rows except the go/no-go sign-off): **{card['evidence_verdict']}**.", "",
             str(card["rule"]), "", "| Section | Status |", "|---|---|"]
    sections = [*card["dimensions"], card["minimum_evidence"], card["checklist"]]
    lines += [f"| {section['name']} | **{section['status']}** |" for section in sections]
    lines.append("")
    for section in sections:
        lines += _section_lines(section, base)
    lines.append(f"Config `{card['config']['path']}` sha256 `{card['config']['sha256'][:12]}`.")
    return "\n".join(lines) + "\n"


def default_out_dir(now: datetime) -> Path:
    from market_agent.ops.exit_gate.context import DEFAULT_SCORECARD_DIR

    return DEFAULT_SCORECARD_DIR / now.strftime("%Y%m%dT%H%M%SZ")


def write_scorecard(card: Mapping[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out_dir / "scorecard.json", out_dir / "scorecard.md"
    json_path.write_text(json.dumps(card, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(card, base=out_dir), encoding="utf-8")
    return json_path, md_path
