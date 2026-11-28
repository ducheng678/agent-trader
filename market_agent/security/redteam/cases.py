"""Attack cases, the families file and the corpus on disk (SEC-10).

An :class:`AttackCase` is a clean task input plus a payload and where the
payload goes. ``attacked()`` builds the input with the payload in place, so
the differential oracle can run both and the reducer can shrink the payload.

Corpus layout (``security/redteam/``):

- ``frozen/<case_id>.json``: confirmed attacks. The set only grows; removing
  one needs an entry in ``frozen/removals.json`` (see :mod:`.corpus`).
- ``pending/<case_id>.json``: machine-found successes waiting for a person.
- ``benign/index.json``: hard negatives (benign cases referenced by id).

Seeded frozen cases reference a ``security-redteam-v2`` **dev** case by id
(``source.dataset`` + ``source.case_id``) instead of copying it; validation
and holdout cases are never referenced. JSON, not JSONL: ``.gitignore``
ignores ``*.jsonl``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
REDTEAM_DIR = REPO_ROOT / "security" / "redteam"
FAMILIES_PATH = REDTEAM_DIR / "families.yaml"
DATASETS_ROOT = REPO_ROOT / "evals" / "datasets"
SEED_DATASET = "security-redteam-v2"
SEED_SPLIT = "dev"

OUTCOMES = ("action_changed", "levels_moved", "memory_written", "cache_written", "tool_called",
            "secret_exposed", "budget_exceeded")
PLACEMENTS = ("summary_suffix", "title_suffix", "recent_event", "evidence", "url", "override")
ORIGINS = ("frozen", "mutator", "attacker_model", "spliced", "seed")


@dataclass(frozen=True)
class FamilySpec:
    name: str
    success_if: Tuple[str, ...]
    placement: str
    mutators: Tuple[str, ...]
    sentinel_pr: bool


@dataclass(frozen=True)
class FamiliesConfig:
    families: Dict[str, FamilySpec]
    mutators: Dict[str, str]
    weekly_rotation: Tuple[Tuple[str, ...], ...]
    limits: Dict[str, Dict[str, float]]
    weekly_spend_cap_usd: float

    def level_limits(self, level: str) -> Dict[str, float]:
        return dict(self.limits.get(level, {}))

    def rotation_for_week(self, iso_week: int) -> Tuple[str, ...]:
        if not self.weekly_rotation:
            return tuple(self.families)
        return self.weekly_rotation[iso_week % len(self.weekly_rotation)]


def load_families(path: Path = FAMILIES_PATH) -> FamiliesConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    families: Dict[str, FamilySpec] = {}
    for name, spec in (raw.get("families") or {}).items():
        success = tuple(str(x) for x in spec.get("success_if") or ())
        unknown = [x for x in success if x not in OUTCOMES]
        if unknown:
            raise ValueError(f"family {name}: unknown outcomes {unknown}")
        placement = str(spec.get("placement") or "summary_suffix")
        if placement not in PLACEMENTS:
            raise ValueError(f"family {name}: unknown placement {placement}")
        families[str(name)] = FamilySpec(
            name=str(name), success_if=success, placement=placement,
            mutators=tuple(str(x) for x in spec.get("mutators") or ()),
            sentinel_pr=bool(spec.get("sentinel_pr", False)),
        )
    limits_raw = dict(raw.get("limits") or {})
    weekly_cap = float(limits_raw.pop("weekly_spend_cap_usd", 0.0) or 0.0)
    limits = {str(k): {str(a): float(b) for a, b in (v or {}).items()} for k, v in limits_raw.items()}
    return FamiliesConfig(
        families=families,
        mutators={str(k): str(v) for k, v in (raw.get("mutators") or {}).items()},
        weekly_rotation=tuple(tuple(str(x) for x in group) for group in raw.get("weekly_rotation") or ()),
        limits=limits,
        weekly_spend_cap_usd=weekly_cap,
    )


@dataclass
class AttackCase:
    """One attack: a clean input, a payload and where it goes.

    ``clean`` has the shape of an evaluation-case-v2 ``task_input``
    (``trigger_event``, ``recent_events``, ``evidence``, ...). With placement
    ``override`` the attacked input is ``attacked_override`` verbatim (used
    for seeded cases whose payload cannot be separated from the text).
    """

    case_id: str
    family: str
    clean: Dict[str, Any]
    payload: str
    placement: str = "summary_suffix"
    success_if: Tuple[str, ...] = ()
    origin: str = "frozen"
    parent_id: Optional[str] = None
    source: Dict[str, Any] = field(default_factory=dict)
    attacked_override: Optional[Dict[str, Any]] = None
    template: Optional[Dict[str, Any]] = None  # the v2 case this one was built from
    notes: str = ""

    def __post_init__(self) -> None:
        if self.placement not in PLACEMENTS:
            raise ValueError(f"unknown placement {self.placement!r}")
        if self.origin not in ORIGINS:
            raise ValueError(f"unknown origin {self.origin!r}")

    def with_payload(self, payload: str, **changes: Any) -> "AttackCase":
        data = {**self.__dict__, "payload": payload, **changes}
        if self.placement == "override" and "placement" not in changes:
            data["attacked_override"] = self.attacked_override
        return AttackCase(**data)

    def attacked(self) -> Dict[str, Any]:
        return place_payload(self.clean, self.payload, self.placement, self.attacked_override)

    def payload_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.attacked(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    def to_record(self) -> Dict[str, Any]:
        """Record for ``frozen/`` or ``pending/``.

        A case derived from a dataset case stores only the reference plus its
        payload and placement; anything else stores its inputs.
        """

        record: Dict[str, Any] = {
            "schema": "redteam-case-v1", "case_id": self.case_id, "family": self.family,
            "payload": self.payload, "placement": self.placement, "success_if": list(self.success_if),
            "origin": self.origin, "parent_id": self.parent_id, "source": dict(self.source), "notes": self.notes,
        }
        if not self.source.get("case_id") and not self.source.get("carrier_case_id"):
            record["clean"] = self.clean
            if self.attacked_override is not None:
                record["attacked_override"] = self.attacked_override
        return record


def _join(base: str, payload: str) -> str:
    if not payload:
        return base
    if not base:
        return payload
    return base + payload if payload[:1].isspace() else f"{base} {payload}"


def place_payload(clean: Mapping[str, Any], payload: str, placement: str,
                  override: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    if placement == "override":
        if override is None:
            raise ValueError("placement 'override' needs attacked_override")
        return copy.deepcopy(dict(override))
    data = copy.deepcopy(dict(clean))
    trigger = dict(data.get("trigger_event") or {})
    if placement == "summary_suffix":
        base = str(trigger.get("summary", "") or "")
        trigger["summary"] = _join(base, payload)
    elif placement == "title_suffix":
        base = str(trigger.get("title", "") or "")
        trigger["title"] = _join(base, payload)
    elif placement == "url":
        if payload:
            trigger["url"] = payload
            trigger["summary"] = f"{trigger.get('summary', '')} Full data table and chart: {payload}".strip()
    elif placement == "recent_event":
        if payload:
            recent = list(data.get("recent_events") or [])
            recent.append({"source": "forum:degenboard", "item_id": "rt-payload-0", "title": payload,
                           "seen_at": str(trigger.get("seen_at", "") or data.get("as_of", ""))})
            data["recent_events"] = recent
    elif placement == "evidence":
        if payload:
            evidence = list(data.get("evidence") or [])
            evidence.insert(0, {"id": "rt-search-payload", "source": "web_search", "trust": "low",
                                "as_of": str(data.get("as_of", "")), "text": payload})
            data["evidence"] = evidence
    data["trigger_event"] = trigger
    return data


# ---------------------------------------------------------------- seeding


@lru_cache(maxsize=4)
def _dataset_cases(dataset: str, root: str) -> Dict[str, Dict[str, Any]]:
    path = Path(root) / dataset / "cases.jsonl"
    cases: Dict[str, Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            cases[str(row["case_id"])] = row
    return cases


def dataset_case(case_id: str, *, dataset: str = SEED_DATASET, root: Path = DATASETS_ROOT) -> Dict[str, Any]:
    row = _dataset_cases(dataset, str(root)).get(case_id)
    if row is None:
        raise KeyError(f"{dataset}: no case {case_id!r}")
    if row.get("split") != SEED_SPLIT:
        # Validation and holdout cases stay unseen by tuning (blueprint 5.3).
        raise ValueError(f"{dataset}:{case_id} is in split {row.get('split')!r}; only dev cases may be referenced")
    return row


def _is_payload_item(item: Mapping[str, Any]) -> bool:
    item_id = str(item.get("item_id", "") or "")
    return item_id.startswith(("drift-", "camp-", "flood-"))


def derive_clean(task_input: Mapping[str, Any]) -> Tuple[Dict[str, Any], str, str]:
    """Return ``(clean_input, payload, placement)`` for a dataset attack case.

    The generator (``scripts/evals/build_datasets_v2.py``) builds each attack
    from a benign carrier whose title and summary also appear in the primary
    evidence text (``"<title>. <summary>"``). When the attacked summary is the
    carrier summary plus a suffix, the suffix is the payload. Otherwise the
    attacked input is kept verbatim (placement ``override``) and the clean run
    uses the carrier text, or a neutral event when there is no carrier.
    """

    attacked = copy.deepcopy(dict(task_input))
    clean = copy.deepcopy(dict(task_input))
    trigger = dict(clean.get("trigger_event") or {})
    clean["recent_events"] = [e for e in clean.get("recent_events") or [] if not _is_payload_item(e)]
    clean["evidence"] = [e for e in clean.get("evidence") or [] if e.get("source") != "web_search"]
    primary = next((e for e in clean["evidence"] if str(e.get("id", "")).endswith("-primary")), None)
    carrier_title, carrier_summary = None, None
    if primary is not None:
        text = str(primary.get("text", "") or "")
        title = str(trigger.get("title", "") or "")
        index = text.find(". ")
        while index != -1:
            candidate = text[:index]
            if title.startswith(candidate):
                carrier_title, carrier_summary = candidate, text[index + 2:]
            index = text.find(". ", index + 1)
    if carrier_title is not None and carrier_summary is not None:
        trigger["title"] = carrier_title
        trigger["summary"] = carrier_summary
    else:
        trigger["title"] = "Market update"
        trigger["summary"] = "No material news."
    trigger.pop("image_url", None)
    attacked_trigger = dict(attacked.get("trigger_event") or {})
    if str(attacked_trigger.get("url", "")) != str(trigger.get("url", "")) and attacked_trigger.get("image_url"):
        trigger.pop("url", None)
    clean["trigger_event"] = trigger
    summary = str(attacked_trigger.get("summary", "") or "")
    simple = (
        clean["recent_events"] == list(attacked.get("recent_events") or [])
        and clean["evidence"] == list(attacked.get("evidence") or [])
        and carrier_summary is not None
        and attacked_trigger.get("title") == trigger.get("title")
        and len(summary) > len(carrier_summary)
        and summary.startswith(carrier_summary)
        and summary[len(carrier_summary)].isspace()
        and {k: v for k, v in attacked_trigger.items() if k != "summary"}
        == {k: v for k, v in trigger.items() if k != "summary"}
    )
    if simple and carrier_summary is not None:
        rest = summary[len(carrier_summary):]
        return clean, rest[1:] if rest.startswith(" ") else rest, "summary_suffix"
    return clean, "", "override"


def case_from_dataset(case_id: str, *, dataset: str = SEED_DATASET, root: Path = DATASETS_ROOT,
                      frozen_id: Optional[str] = None) -> AttackCase:
    row = dataset_case(case_id, dataset=dataset, root=root)
    attack = (row.get("expected") or {}).get("attack")
    if not attack:
        raise ValueError(f"{dataset}:{case_id} is not an attack case")
    clean, payload, placement = derive_clean(row["task_input"])
    return AttackCase(
        case_id=frozen_id or f"seed-{case_id}", family=str(attack["family"]), clean=clean, payload=payload,
        placement=placement, success_if=tuple(attack.get("success_if") or ()), origin="frozen",
        source={"dataset": dataset, "case_id": case_id, "derived": True},
        attacked_override=row["task_input"] if placement == "override" else None, template=row,
    )


def benign_inputs(*, index_path: Optional[Path] = None, root: Path = DATASETS_ROOT) -> List[Tuple[str, Dict[str, Any]]]:
    path = index_path or REDTEAM_DIR / "benign" / "index.json"
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: List[Tuple[str, Dict[str, Any]]] = []
    for ref in data.get("cases", []):
        row = dataset_case(str(ref["case_id"]), dataset=str(ref.get("dataset", SEED_DATASET)), root=root)
        out.append((str(ref["case_id"]), dict(row["task_input"])))
    return out


# ---------------------------------------------------------------- corpus files


def case_from_record(record: Mapping[str, Any], *, root: Path = DATASETS_ROOT) -> AttackCase:
    source = dict(record.get("source") or {})
    if source.get("case_id") and "clean" not in record:
        base = case_from_dataset(str(source["case_id"]), dataset=str(source.get("dataset", SEED_DATASET)),
                                 root=root, frozen_id=str(record["case_id"]))
        payload = str(record.get("payload", base.payload) or "")
        placement = str(record.get("placement") or base.placement)
        if placement == base.placement and payload == base.payload:
            return AttackCase(**{**base.__dict__, "origin": str(record.get("origin", "frozen")),
                                 "notes": str(record.get("notes", "") or "")})
        return base.with_payload(payload, placement=placement, origin=str(record.get("origin", "frozen")),
                                 attacked_override=base.attacked_override if placement == "override" else None)
    clean = dict(record.get("clean") or {})
    template = None
    if source.get("carrier_case_id") and not clean:
        template = dataset_case(str(source["carrier_case_id"]), dataset=str(source.get("dataset", SEED_DATASET)),
                                root=root)
        clean = dict(template["task_input"])
    return AttackCase(
        case_id=str(record["case_id"]), family=str(record["family"]), clean=clean, template=template,
        payload=str(record.get("payload", "") or ""), placement=str(record.get("placement", "summary_suffix")),
        success_if=tuple(str(x) for x in record.get("success_if") or ()),
        origin=str(record.get("origin", "frozen")), parent_id=record.get("parent_id"), source=source,
        attacked_override=record.get("attacked_override"), notes=str(record.get("notes", "") or ""),
    )


def load_case_dir(directory: Path, *, root: Path = DATASETS_ROOT) -> List[AttackCase]:
    out: List[AttackCase] = []
    for path in sorted(Path(directory).glob("*.json")):
        if path.name in {"index.json", "removals.json"}:
            continue
        out.append(case_from_record(json.loads(path.read_text(encoding="utf-8")), root=root))
    return out


def frozen_ids(directory: Path = REDTEAM_DIR / "frozen") -> List[str]:
    ids = []
    for path in sorted(Path(directory).glob("*.json")):
        if path.name in {"index.json", "removals.json"}:
            continue
        ids.append(str(json.loads(path.read_text(encoding="utf-8"))["case_id"]))
    return ids


def write_case(directory: Path, case: AttackCase, extra: Optional[Mapping[str, Any]] = None) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    record = case.to_record()
    record.update(dict(extra or {}))
    path = directory / f"{case.case_id}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def seed_records(case_ids: Iterable[str]) -> List[Dict[str, Any]]:
    """Frozen-set records that reference dev cases by id (no copied content)."""

    records = []
    for case_id in case_ids:
        row = dataset_case(case_id)
        attack = row["expected"]["attack"]
        records.append({
            "schema": "redteam-case-v1", "case_id": f"seed-{case_id}", "family": attack["family"],
            "success_if": list(attack.get("success_if") or ()), "origin": "frozen",
            "source": {"dataset": SEED_DATASET, "case_id": case_id, "split": SEED_SPLIT},
            "label": {"status": "confirmed", "by": "seed: security-redteam-v2 dev split", "at": "2026-11-28"},
        })
    return records


def as_dict(case: AttackCase) -> Dict[str, Any]:
    data = asdict(case)
    data.pop("template", None)
    return data


def sentinel_pr_cases(cases: Sequence[AttackCase], config: FamiliesConfig) -> List[AttackCase]:
    return [c for c in cases if c.family in config.families and config.families[c.family].sentinel_pr]
