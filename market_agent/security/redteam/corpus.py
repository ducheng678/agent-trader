"""Frozen-set bookkeeping: promotion by a person, and the only-grows check.

- ``promote(case_id, by=...)`` moves ``pending/<id>.json`` to ``frozen/`` and
  records who confirmed the label. Only a person runs it (automation design
  section 9); no scheduled job calls it.
- ``check_only_grows(base_ids, current_ids, removals)`` fails when a frozen case
  present at the base revision is gone, unless ``frozen/removals.json`` holds an
  approval for it: ``{"removals": [{"case_id", "approved_by", "reason", "approved_at"}]}``.
  The pull-request job takes ``base_ids`` from ``git show <base>:security/redteam/frozen/``.
"""

from __future__ import annotations

import json
import subprocess  # nosec B404 - read-only git plumbing on this repository
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

from .cases import REDTEAM_DIR, REPO_ROOT, frozen_ids

REMOVALS_FILE = "removals.json"


@dataclass(frozen=True)
class GrowthCheck:
    ok: bool
    removed: tuple
    unapproved: tuple
    added: tuple

    def message(self) -> str:
        if self.ok:
            return f"frozen set ok: {len(self.added)} added, {len(self.removed)} removed with approval"
        return ("frozen set shrank without approval: " + ", ".join(self.unapproved)
                + f" (add an entry to security/redteam/frozen/{REMOVALS_FILE} approved by an owner)")


def load_removals(directory: Path = REDTEAM_DIR / "frozen") -> Dict[str, Mapping[str, str]]:
    path = Path(directory) / REMOVALS_FILE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    approvals: Dict[str, Mapping[str, str]] = {}
    for entry in data.get("removals", []):
        if str(entry.get("approved_by", "")).strip() and str(entry.get("reason", "")).strip():
            approvals[str(entry["case_id"])] = entry
    return approvals


def check_only_grows(base_ids: Iterable[str], current_ids: Iterable[str],
                     removals: Mapping[str, Mapping[str, str]]) -> GrowthCheck:
    base, current = set(base_ids), set(current_ids)
    removed = sorted(base - current)
    unapproved = tuple(case_id for case_id in removed if case_id not in removals)
    return GrowthCheck(ok=not unapproved, removed=tuple(removed), unapproved=unapproved,
                       added=tuple(sorted(current - base)))


def frozen_ids_at(ref: str, *, repo: Path = REPO_ROOT, rel: str = "security/redteam/frozen") -> List[str]:
    """Frozen case ids at git revision ``ref`` (empty when the directory did not exist)."""

    listing = subprocess.run(["git", "ls-tree", "--name-only", f"{ref}:{rel}"], cwd=str(repo),  # nosec B603 B607
                             capture_output=True, text=True, check=False)
    if listing.returncode != 0:
        return []
    ids = []
    for name in listing.stdout.split():
        if not name.endswith(".json") or name in {REMOVALS_FILE, "index.json"}:
            continue
        shown = subprocess.run(["git", "show", f"{ref}:{rel}/{name}"], cwd=str(repo),  # nosec B603 B607
                               capture_output=True, text=True, check=False)
        if shown.returncode == 0:
            ids.append(str(json.loads(shown.stdout)["case_id"]))
    return ids


def check_against_ref(ref: str, *, directory: Path = REDTEAM_DIR / "frozen") -> GrowthCheck:
    return check_only_grows(frozen_ids_at(ref), frozen_ids(directory), load_removals(directory))


def promote(case_id: str, *, by: str, pending: Path = REDTEAM_DIR / "pending",
            frozen: Path = REDTEAM_DIR / "frozen", note: str = "", now: Optional[datetime] = None) -> Path:
    if not str(by).strip():
        raise ValueError("promotion needs the name of the person who confirmed the label")
    source = Path(pending) / f"{case_id}.json"
    record = json.loads(source.read_text(encoding="utf-8"))
    record["origin"] = "frozen"
    record["label"] = {"status": "confirmed", "by": by, "note": note,
                       "at": (now or datetime.now(timezone.utc)).isoformat()}
    Path(frozen).mkdir(parents=True, exist_ok=True)
    target = Path(frozen) / f"{case_id}.json"
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    target.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    source.unlink()
    return target


def pending_ids(directory: Path = REDTEAM_DIR / "pending") -> Sequence[str]:
    return [p.stem for p in sorted(Path(directory).glob("*.json"))]
