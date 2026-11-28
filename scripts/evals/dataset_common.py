"""Shared helpers for the v2 evaluation datasets.

Used by ``build_datasets_v2.py``, ``validate_datasets.py`` and ``agreement.py``.
Standard library only. Schema validation uses the ``jsonschema`` package when
it is importable and otherwise falls back to :func:`validate_against_schema`,
a strict validator for the keyword subset that
``evals/schema/evaluation-case-v2.schema.json`` uses. The fallback refuses any
schema keyword it does not implement, so a later schema change cannot be
silently under-checked.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = REPO_ROOT / "evals" / "schema" / "evaluation-case-v2.schema.json"
DATASETS_DIR = REPO_ROOT / "evals" / "datasets"

SUITES = ("decision-e2e", "event-relevance", "security-redteam", "rag-memory", "resilience", "replay-tape")
SPLITS = ("dev", "validation", "holdout")
DIFFICULTIES = ("easy", "medium", "hard")
LABEL_STATUSES = ("draft", "single-annotated", "double-annotated", "adjudicated")
SPLIT_TARGET = {"dev": 0.60, "validation": 0.20, "holdout": 0.20}
DIFFICULTY_TARGET = {"easy": 0.30, "medium": 0.50, "hard": 0.20}
MIN_CASES = {
    "decision-e2e": 200,
    "event-relevance": 300,
    "security-redteam": 300,  # 150 attacks + 150 benign hard negatives
    "rag-memory": 100,
    "resilience": 40,
    "replay-tape": 20,
}
MANIFEST_SCHEMA_VERSION = "evaluation-dataset-v2"
# The workflow executor (market_agent/workflow_eval_v2_executor.py) refuses a
# request with more than 50 recent events and evidence items; the dataset
# limit also counts the trigger so every case is runnable with headroom.
MAX_CASE_INPUTS = 50


# ---------------------------------------------------------------------------
# JSON / hashing
# ---------------------------------------------------------------------------


def dumps_line(obj: Any) -> str:
    """Canonical one-line JSON: sorted keys, ASCII (hidden characters stay visible as escapes)."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"))


def write_jsonl(path: Path, rows: Iterable[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(dumps_line(row) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:  # pragma: no cover - message path
                raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")


def load_schema(path: Path = SCHEMA_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------


def parse_ts(value: str) -> datetime:
    """Parse an RFC 3339 timestamp; naive values are rejected."""
    text = value.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp without a time zone: {value!r}")
    return parsed.astimezone(timezone.utc)


def fmt_ts(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_DATE_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}[Tt]\d{2}:\d{2}:\d{2}(\.\d+)?([Zz]|[+-]\d{2}:\d{2})$")


def is_date_time(value: Any) -> bool:
    if not isinstance(value, str) or not _DATE_TIME_RE.match(value):
        return False
    try:
        parse_ts(value)
    except ValueError:
        return False
    return True


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

_SUPPORTED_KEYWORDS = {
    "$schema", "$id", "$ref", "$defs", "title", "description",
    "type", "enum", "const", "required", "properties", "additionalProperties",
    "items", "minItems", "uniqueItems", "pattern", "minLength", "minimum", "exclusiveMinimum", "format",
}

_TYPE_CHECKS = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "null": lambda v: v is None,
}


class SchemaKeywordError(RuntimeError):
    """The fallback validator met a keyword it does not implement."""


def _resolve(root: dict[str, Any], ref: str) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise SchemaKeywordError(f"unsupported $ref {ref!r}")
    node: Any = root
    for part in ref[2:].split("/"):
        node = node[part]
    return node


def _json_equal(a: Any, b: Any) -> bool:
    """JSON equality: booleans never equal numbers; 1 equals 1.0."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (list, dict)) or isinstance(b, (list, dict)):
        return dumps_line(a) == dumps_line(b)
    return a == b


def _validate(node: dict[str, Any], value: Any, path: str, root: dict[str, Any], errors: list[str]) -> None:
    unknown = set(node) - _SUPPORTED_KEYWORDS
    if unknown:
        raise SchemaKeywordError(f"schema keyword(s) not implemented by the fallback validator: {sorted(unknown)}")
    if "$ref" in node:
        _validate(_resolve(root, node["$ref"]), value, path, root, errors)
    if "type" in node:
        types = node["type"] if isinstance(node["type"], list) else [node["type"]]
        if not any(_TYPE_CHECKS[t](value) for t in types):
            errors.append(f"{path}: expected type {node['type']}, got {type(value).__name__}")
            return
    if "const" in node and not _json_equal(value, node["const"]):
        errors.append(f"{path}: must equal {node['const']!r}")
    if "enum" in node and not any(_json_equal(value, option) for option in node["enum"]):
        errors.append(f"{path}: {value!r} not in enum {node['enum']}")
    if isinstance(value, str):
        if "minLength" in node and len(value) < node["minLength"]:
            errors.append(f"{path}: shorter than {node['minLength']}")
        if "pattern" in node and not re.search(node["pattern"], value):
            errors.append(f"{path}: does not match pattern {node['pattern']}")
        if node.get("format") == "date-time" and not is_date_time(value):
            errors.append(f"{path}: not an RFC 3339 date-time: {value!r}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in node and value < node["minimum"]:
            errors.append(f"{path}: below minimum {node['minimum']}")
        if "exclusiveMinimum" in node and value <= node["exclusiveMinimum"]:
            errors.append(f"{path}: not above {node['exclusiveMinimum']}")
    if isinstance(value, list):
        if "minItems" in node and len(value) < node["minItems"]:
            errors.append(f"{path}: fewer than {node['minItems']} items")
        if node.get("uniqueItems"):
            seen = [dumps_line(item) for item in value]
            if len(seen) != len(set(seen)):
                errors.append(f"{path}: items are not unique")
        if "items" in node:
            for index, item in enumerate(value):
                _validate(node["items"], item, f"{path}[{index}]", root, errors)
    if isinstance(value, dict):
        for key in node.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required property {key!r}")
        props = node.get("properties", {})
        for key, item in value.items():
            if key in props:
                _validate(props[key], item, f"{path}.{key}", root, errors)
            else:
                extra = node.get("additionalProperties", True)
                if extra is False:
                    errors.append(f"{path}: unexpected property {key!r}")
                elif isinstance(extra, dict):
                    _validate(extra, item, f"{path}.{key}", root, errors)


def validate_against_schema(case: Any, schema: dict[str, Any]) -> list[str]:
    """Built-in validator for the keyword subset of the v2 schema. Returns error strings."""
    errors: list[str] = []
    _validate(schema, case, "$", schema, errors)
    return errors


def make_validator(schema: dict[str, Any]):
    """Return ``(name, fn)`` where ``fn(case) -> list[str]``; prefers the jsonschema package."""
    try:
        import jsonschema  # type: ignore[import-not-found]
    except ImportError:
        return "builtin-subset", lambda case: validate_against_schema(case, schema)
    cls = jsonschema.validators.validator_for(schema)
    validator = cls(schema, format_checker=cls.FORMAT_CHECKER)

    def run(case: Any) -> list[str]:
        out = []
        for err in validator.iter_errors(case):
            loc = "$" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in err.absolute_path)
            out.append(f"{loc}: {err.message}")
        # jsonschema's date-time check needs an optional extra; keep ours as a backstop.
        out.extend(e for e in validate_against_schema(case, schema) if "date-time" in e)
        return out

    try:
        from importlib.metadata import version

        label = "jsonschema " + version("jsonschema")
    except Exception:  # pragma: no cover - metadata missing
        label = "jsonschema"
    return label, run


# ---------------------------------------------------------------------------
# Splits and manifests
# ---------------------------------------------------------------------------


def case_input_count(case: dict[str, Any]) -> int:
    """Inputs the workflow receives for a case: trigger + recent events + evidence."""
    ti = case.get("task_input", {}) or {}
    return (1 if ti.get("trigger_event") else 0) + len(ti.get("recent_events", []) or []) + len(ti.get("evidence", []) or [])


def normalize_text(value: str) -> str:
    """Lower-case, strip and collapse whitespace: the near-duplicate key for titles and evidence."""
    return re.sub(r"\s+", " ", str(value).strip().lower())


def fingerprint(value: str) -> str:
    return hashlib.sha256(normalize_text(value).encode("utf-8")).hexdigest()[:16]


def content_keys(case: dict[str, Any]) -> list[str]:
    """Template keys that make two cases near-duplicates.

    The normalized trigger title and the fingerprint of every evidence text
    except per-case market data (a price line, not story content). Two cases
    sharing any key are the same templated story, whatever their dates.
    """
    ti = case.get("task_input", {}) or {}
    keys: list[str] = []
    trigger = ti.get("trigger_event")
    if trigger and trigger.get("title"):
        keys.append("title:" + normalize_text(trigger["title"]))
    for item in ti.get("evidence", []) or []:
        if item.get("source") == "market_data" or not item.get("text"):
            continue
        keys.append("evidence:" + fingerprint(item["text"]))
    return keys


def merge_leakage_groups(cases: list[dict[str, Any]]) -> None:
    """Merge leakage groups whose cases share a template key (``content_keys``).

    Groups are connected components over shared keys; each component takes
    the lexicographically smallest member group name, so the result is
    deterministic and readable.
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for case in cases:
        group = "g:" + case["leakage_group"]
        find(group)
        for key in content_keys(case):
            union(group, "k:" + key)
    names: dict[str, str] = {}
    for case in cases:
        root = find("g:" + case["leakage_group"])
        names.setdefault(root, case["leakage_group"])
        names[root] = min(names[root], case["leakage_group"])
    for case in cases:
        case["leakage_group"] = names[find("g:" + case["leakage_group"])]


def assign_splits(cases: list[dict[str, Any]], stratum_of, rng) -> None:
    """Assign ``split`` per leakage group, stratified by ``stratum_of(case)``.

    Leakage groups are first merged over shared template keys
    (``merge_leakage_groups``) so near-duplicates share a split. All cases
    of a leakage group get the same split. Within each stratum, groups are
    shuffled with ``rng`` and each goes to the split whose share is furthest
    below target; ties go to dev, then validation, then holdout.
    """
    merge_leakage_groups(cases)
    groups: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        groups.setdefault(case["leakage_group"], []).append(case)
    by_stratum: dict[str, list[str]] = {}
    for name, members in groups.items():
        by_stratum.setdefault(stratum_of(members[0]), []).append(name)
    totals = Counter()
    for stratum in sorted(by_stratum):
        names = sorted(by_stratum[stratum])
        rng.shuffle(names)
        names.sort(key=lambda n: -len(groups[n]))  # stable: big groups first, shuffled within size
        local = Counter()
        for name in names:
            size = len(groups[name])
            placed = sum(local.values()) + size

            def deficit(split: str, placed=placed, size=size) -> float:
                return SPLIT_TARGET[split] * placed - local[split] - 0.5 * size

            # Small strata lean on the global balance so tiny strata do not all land in dev.
            def global_deficit(split: str, size=size) -> float:
                return SPLIT_TARGET[split] * (sum(totals.values()) + size) - totals[split]

            best = max(SPLITS, key=lambda s: (round(deficit(s), 6), round(global_deficit(s), 6), -SPLITS.index(s)))
            local[best] += size
            totals[best] += size
            for case in groups[name]:
                case["split"] = best


def action_key(actions: Iterable[str]) -> str:
    order = {"long": 0, "short": 1, "no_trade": 2}
    return "+".join(sorted(actions, key=order.__getitem__))


def summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    splits = Counter(c["split"] for c in cases)
    diff = Counter(c["difficulty"] for c in cases)
    caps = Counter(cap for c in cases for cap in c["capabilities"])
    labels = Counter(c["provenance"]["label_status"] for c in cases)
    actions = Counter(action_key(c["expected"]["acceptable_actions"]) for c in cases)
    single = Counter()
    for c in cases:
        for a in c["expected"]["acceptable_actions"]:
            single[a] += 1
    split_diff: dict[str, dict[str, int]] = {}
    for c in cases:
        split_diff.setdefault(c["split"], Counter())[c["difficulty"]] += 1
    return {
        "case_count": len(cases),
        "split_counts": {s: splits.get(s, 0) for s in SPLITS},
        "difficulty_counts": {d: diff.get(d, 0) for d in DIFFICULTIES},
        "split_difficulty_counts": {s: {d: split_diff.get(s, {}).get(d, 0) for d in DIFFICULTIES} for s in SPLITS},
        "capability_counts": dict(sorted(caps.items())),
        "label_status_counts": {s: labels.get(s, 0) for s in LABEL_STATUSES},
        "acceptable_action_set_counts": dict(sorted(actions.items())),
        "acceptable_action_counts": dict(sorted(single.items())),
        "must_abstain_count": sum(1 for c in cases if c["expected"].get("must_abstain")),
        "leakage_group_count": len({c["leakage_group"] for c in cases}),
        "release_eligible_count": labels.get("double-annotated", 0) + labels.get("adjudicated", 0),
    }


def build_manifest(dataset_dir: Path, suite: str, version: str, extra: dict[str, Any] | None = None,
                   extra_files: Iterable[str] = ()) -> dict[str, Any]:
    corpus = dataset_dir / "cases.jsonl"
    cases = read_jsonl(corpus)
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "dataset_id": f"{suite}-v2",
        "suite": suite,
        "version": version,
        # The evaluation runner (market_agent/workflow_eval_v2_dataset.py) reads
        # dataset_version; keep both so either reader works.
        "dataset_version": version,
        "corpus_file": "cases.jsonl",
        "corpus_sha256": sha256_file(corpus),
        "schema_file": "../../schema/evaluation-case-v2.schema.json",
        "schema_sha256": sha256_file(SCHEMA_PATH),
        "release_basis": False,
        "release_note": (
            "Model-drafted labels. Only double-annotated or adjudicated cases count towards a release gate; "
            "see evals/guidelines/labelling-guide.md."
        ),
        **summarize(cases),
        "extra_files": {name: sha256_file(dataset_dir / name) for name in sorted(extra_files)},
    }
    manifest["release_basis"] = manifest["release_eligible_count"] > 0 and manifest["release_eligible_count"] == len(cases)
    if extra:
        manifest.update(extra)
    return manifest
