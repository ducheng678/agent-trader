#!/usr/bin/env python3
"""Validate the security policy and label each change tighter or looser (SEC-13).

    python scripts/security/policy_diff.py validate
    python scripts/security/policy_diff.py diff --base-ref origin/main [--summary FILE]
    python scripts/security/policy_diff.py hashes
    python scripts/security/policy_diff.py release --preset live --author NAME --reason TEXT \
        --direction tighter|looser|neutral [--second-approver NAME]

``validate`` merges and schema-checks every preset and checks releases.json.

``diff`` builds every preset from the working tree and from ``--base-ref`` and
compares them leaf by leaf. The ``x-looser`` / ``x-order`` /
``x-zero-disables`` annotations in schema.json say which direction widens
exposure. Every loosening is listed explicitly. The diff FAILS when:

- a preset changed and its new hash is not in releases.json (strict processes
  load only released hashes, so every preset needs one), or
- a preset was loosened and its release entry does not record
  ``direction: looser`` and a ``second_approver`` other than the author
  (blueprint 6.5). CODEOWNERS makes the second review mandatory on GitHub.

``release`` appends the current hash of a preset to releases.json with author,
reason, direction and (for a loosening) the second approver. Run it in the
pull request that changes the policy.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_agent.security import policy as policy_mod  # noqa: E402

POLICY_REL = Path("security/policy")


@dataclass(frozen=True)
class Change:
    preset: str
    path: str
    old: Any
    new: Any
    direction: str  # tighter | looser | neutral
    note: str = ""

    def render(self) -> str:
        note = f" ({self.note})" if self.note else ""
        return f"`{self.path}`: {json.dumps(self.old)} -> {json.dumps(self.new)}{note}"


# --------------------------------------------------------------------------- flattening


def _leaves(data: Any, schema: Mapping[str, Any], path: str = "") -> Iterator[Tuple[str, Any, Mapping[str, Any]]]:
    if isinstance(data, dict) and schema.get("type") == "object":
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties")
        for key in sorted(data):
            child = properties.get(key) or (additional if isinstance(additional, Mapping) else {})
            yield from _leaves(data[key], child, f"{path}.{key}" if path else key)
        return
    yield path, data, schema


def _cap(value: Any, schema: Mapping[str, Any]) -> float:
    number = float(value)
    if schema.get("x-zero-disables") and number == 0:
        return math.inf
    return number


def classify(old: Any, new: Any, schema: Mapping[str, Any]) -> List[Tuple[str, str]]:
    """``[(direction, note), ...]`` for one leaf that changed (``old``/``new`` may be None)."""
    looser = schema.get("x-looser")
    order = schema.get("x-order")
    if old is None or new is None:
        if new is None:
            return [("tighter", "removed")] if looser in {"more", "higher"} else [("looser", "removed; review")]
        if (
            looser == "higher"
            and schema.get("x-zero-disables")
            and isinstance(new, (int, float))
            and not isinstance(new, bool)
        ):
            # A new cap where 0 disables: before it existed nothing was capped.
            if _cap(new, schema) == math.inf:
                return [("neutral", "added, 0 disables this cap")]
            return [("tighter", "new cap")]
        return [("looser", "added")]
    if isinstance(order, list) and old in order and new in order:
        return [("looser" if order.index(new) > order.index(old) else "tighter", "")]
    if isinstance(looser, bool):
        return [("looser" if new == looser else "tighter", "")]
    if looser in {"higher", "lower"} and isinstance(old, (int, float)) and isinstance(new, (int, float)):
        before, after = _cap(old, schema), _cap(new, schema)
        if before == after:
            return [("neutral", "same value")]
        widened = after > before if looser == "higher" else after < before
        note = "0 disables this cap" if schema.get("x-zero-disables") and 0 in (old, new) else ""
        return [("looser" if widened else "tighter", note)]
    if looser in {"more", "allowlist"} and isinstance(old, list) and isinstance(new, list):
        added = sorted(set(map(str, new)) - set(map(str, old)))
        removed = sorted(set(map(str, old)) - set(map(str, new)))
        if looser == "allowlist":
            if not old and new:
                return [("tighter", "allowlist now restricts symbols")]
            if old and not new:
                return [("looser", "empty allowlist allows every symbol")]
        result: List[Tuple[str, str]] = []
        if added:
            result.append(("looser", "added " + ", ".join(added)))
        if removed:
            result.append(("tighter", "removed " + ", ".join(removed)))
        return result or [("neutral", "reordered")]
    return [("looser", "direction unknown; review as a loosening")]


def diff_data(preset: str, old: Mapping[str, Any], new: Mapping[str, Any], schema: Mapping[str, Any]) -> List[Change]:
    old_leaves = {path: (value, leaf) for path, value, leaf in _leaves(dict(old), schema)}
    new_leaves = {path: (value, leaf) for path, value, leaf in _leaves(dict(new), schema)}
    changes: List[Change] = []
    for path in sorted(set(old_leaves) | set(new_leaves)):
        before = old_leaves.get(path, (None, {}))[0]
        after = new_leaves.get(path, (None, {}))[0]
        if policy_mod.canonical_json(before) == policy_mod.canonical_json(after):
            continue
        leaf_schema = (new_leaves.get(path) or old_leaves.get(path) or (None, {}))[1]
        for direction, note in classify(before, after, leaf_schema):
            changes.append(Change(preset, path, before, after, direction, note))
    return changes


# --------------------------------------------------------------------------- base ref


def _materialize_ref(ref: str, dest: Path) -> bool:
    """Copy security/policy/ at ``ref`` into ``dest/security/policy``. False if absent there."""
    listing = subprocess.run(
        ["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", ref, "--", str(POLICY_REL)],
        capture_output=True, text=True, check=False,
    )
    if listing.returncode != 0:
        raise SystemExit(f"cannot read {ref}: {listing.stderr.strip()}")
    names = [line for line in listing.stdout.splitlines() if line.strip()]
    if not names:
        return False
    for name in names:
        blob = subprocess.run(["git", "-C", str(ROOT), "show", f"{ref}:{name}"], capture_output=True, check=True).stdout
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
    return True


def _build_all(policy_dir: Path) -> Dict[str, Dict[str, Any]]:
    built: Dict[str, Dict[str, Any]] = {}
    for preset in policy_mod.PRESETS:
        built[preset] = policy_mod.build_policy_data(preset, policy_dir)
    return built


# --------------------------------------------------------------------------- commands


def _release_for(releases: Sequence[Mapping[str, Any]], preset: str, digest: str) -> Optional[Mapping[str, Any]]:
    for item in releases:
        if item.get("preset") == preset and item.get("hash") == digest:
            return item
    return None


def loosening_release_problem(release: Optional[Mapping[str, Any]], preset: str, digest: str) -> Optional[str]:
    """Why ``release`` does not cover a loosening of ``preset`` (None when it does)."""
    if release is None:
        return f"{preset} was loosened and its hash {digest} has no release entry"
    if str(release.get("direction", "") or "").strip() != "looser":
        return f"{preset} was loosened but its release entry for {digest[:12]} does not record direction: looser"
    approver = str(release.get("second_approver", "") or "").strip()
    if not approver:
        return f"{preset} was loosened but its release entry for {digest[:12]} has no second_approver"
    if approver == str(release.get("author", "") or "").strip():
        return f"{preset} was loosened but its second_approver is the author"
    return None


def cmd_validate(policy_dir: Path) -> int:
    problems: List[str] = []
    for preset in policy_mod.PRESETS:
        try:
            data = policy_mod.build_policy_data(preset, policy_dir)
            print(f"{preset}: ok {policy_mod.policy_hash(preset, data)}")
        except policy_mod.PolicyError as exc:
            problems.append(str(exc))
    try:
        problems.extend(policy_mod.release_problems(policy_mod.load_releases(policy_dir)))
    except policy_mod.PolicyError as exc:
        problems.append(str(exc))
    for problem in problems:
        print(f"ERROR: {problem}", file=sys.stderr)
    return 1 if problems else 0


def render_report(
    changes: Sequence[Change], unreleased: Sequence[str], base_ref: str, unapproved: Sequence[str] = ()
) -> str:
    lines = [f"## Security policy diff against `{base_ref}`", ""]
    if not changes:
        lines.append("No policy change.")
    loosening = [change for change in changes if change.direction == "looser"]
    tightening = [change for change in changes if change.direction == "tighter"]
    neutral = [change for change in changes if change.direction == "neutral"]
    if loosening:
        lines += ["### LOOSER (needs a release entry with direction: looser and a second approver)", ""]
        lines += [f"- **{change.preset}** {change.render()}" for change in loosening]
        lines.append("")
    if tightening:
        lines += ["### Tighter", ""]
        lines += [f"- {change.preset} {change.render()}" for change in tightening]
        lines.append("")
    if neutral:
        lines += ["### No effect", ""]
        lines += [f"- {change.preset} {change.render()}" for change in neutral]
        lines.append("")
    if unreleased:
        lines += ["### Missing release", ""]
        lines += [f"- {item}" for item in unreleased]
        lines.append("")
    if unapproved:
        lines += ["### Loosening without second approver", ""]
        lines += [f"- {item}" for item in unapproved]
        lines.append("")
    return "\n".join(lines)


def cmd_diff(policy_dir: Path, base_ref: str, summary: Optional[Path]) -> int:
    schema = policy_mod.load_schema(policy_dir)
    current = _build_all(policy_dir)
    with tempfile.TemporaryDirectory() as tmp:
        base_root = Path(tmp)
        if not _materialize_ref(base_ref, base_root):
            print(f"{base_ref} has no {POLICY_REL}; every preset is new.")
            base: Dict[str, Dict[str, Any]] = {}
        else:
            base_dir = base_root / POLICY_REL
            base = {}
            for preset in policy_mod.PRESETS:
                try:
                    base[preset] = policy_mod.build_policy_data(preset, base_dir)
                except policy_mod.PolicyError as exc:
                    print(f"note: {preset} at {base_ref} does not load ({exc}); treating it as new")
    changes: List[Change] = []
    unreleased: List[str] = []
    unapproved: List[str] = []
    releases = policy_mod.load_releases(policy_dir)
    for preset in policy_mod.PRESETS:
        new_data = current[preset]
        old_data = base.get(preset)
        preset_changes = diff_data(preset, old_data, new_data, schema) if old_data is not None else []
        changes.extend(preset_changes)
        digest = policy_mod.policy_hash(preset, new_data)
        changed = old_data is None or policy_mod.policy_hash(preset, old_data) != digest
        release = _release_for(releases, preset, digest)
        if changed and release is None:
            unreleased.append(
                f"{preset} hash {digest} is not in releases.json; run "
                f"`python scripts/security/policy_diff.py release --preset {preset} --author ... --reason ... "
                "--direction ...`"
            )
        if any(change.direction == "looser" for change in preset_changes):
            problem = loosening_release_problem(release, preset, digest)
            if problem:
                unapproved.append(problem)
    report = render_report(changes, unreleased, base_ref, unapproved)
    print(report)
    if summary is not None:
        with summary.open("a", encoding="utf-8") as handle:
            handle.write(report + "\n")
    for problem in unapproved:
        print(f"::error::{problem}", file=sys.stderr)
    return 1 if unreleased or unapproved else 0


def cmd_hashes(policy_dir: Path) -> int:
    for preset in policy_mod.PRESETS:
        data = policy_mod.build_policy_data(preset, policy_dir)
        print(f"{preset} {policy_mod.policy_hash(preset, data)}")
    return 0


def cmd_release(
    policy_dir: Path, preset: str, author: str, reason: str, direction: str = "", second_approver: str = ""
) -> int:
    if not author.strip() or not reason.strip():
        print("--author and --reason are required", file=sys.stderr)
        return 2
    if direction not in policy_mod.RELEASE_DIRECTIONS:
        print(f"--direction must be one of {', '.join(policy_mod.RELEASE_DIRECTIONS)}", file=sys.stderr)
        return 2
    if direction == "looser" and (not second_approver.strip() or second_approver.strip() == author.strip()):
        print("a looser release needs --second-approver (someone other than the author)", file=sys.stderr)
        return 2
    digest = policy_mod.policy_hash(preset, policy_mod.build_policy_data(preset, policy_dir))
    path = policy_dir / policy_mod.RELEASES_FILE
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        document = {"releases": []}
    releases = document.setdefault("releases", [])
    if any(item.get("preset") == preset and item.get("hash") == digest for item in releases):
        print(f"{preset} {digest} is already released")
        return 0
    entry = {
        "preset": preset,
        "hash": digest,
        "author": author.strip(),
        "reason": reason.strip(),
        "direction": direction,
        "approved_at": datetime.now(timezone.utc).date().isoformat(),
    }
    if second_approver.strip():
        entry["second_approver"] = second_approver.strip()
    releases.append(entry)
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"released {preset} {digest}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy-dir", type=Path, default=ROOT / POLICY_REL)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    diff = sub.add_parser("diff")
    diff.add_argument("--base-ref", default="origin/main")
    diff.add_argument("--summary", type=Path, default=None, help="Append the markdown report here (GITHUB_STEP_SUMMARY)")
    sub.add_parser("hashes")
    release = sub.add_parser("release")
    release.add_argument("--preset", required=True, choices=policy_mod.PRESETS)
    release.add_argument("--author", required=True)
    release.add_argument("--reason", required=True)
    release.add_argument(
        "--direction", required=True, choices=[item for item in policy_mod.RELEASE_DIRECTIONS if item != "initial"]
    )
    release.add_argument("--second-approver", default="", help="Required for --direction looser; not the author")
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            return cmd_validate(args.policy_dir)
        if args.command == "diff":
            return cmd_diff(args.policy_dir, args.base_ref, args.summary)
        if args.command == "hashes":
            return cmd_hashes(args.policy_dir)
        return cmd_release(args.policy_dir, args.preset, args.author, args.reason, args.direction, args.second_approver)
    except policy_mod.PolicyError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
