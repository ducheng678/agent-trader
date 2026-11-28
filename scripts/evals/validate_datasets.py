#!/usr/bin/env python3
"""Validate every v2 evaluation dataset under evals/datasets/*-v2/.

    python scripts/evals/validate_datasets.py [--datasets-dir DIR] [--suite NAME ...]

Checks, per dataset directory:

* every case validates against evals/schema/evaluation-case-v2.schema.json
  (the ``jsonschema`` package when installed, otherwise the built-in
  subset validator in dataset_common.py);
* case ids are unique and ``suite`` matches the directory name;
* manifest.json exists and its hashes and recomputed counts match the corpus;
* no leakage group spans two splits, and no normalized trigger title or
  evidence-text fingerprint (``dataset_common.content_keys``) appears in two
  splits, so a templated story on another date cannot leak dev into holdout;
* no case carries more than 50 inputs (trigger + recent events + evidence),
  the most the workflow executor accepts;
* split mix is near 60/20/20 and difficulty mix near 30/50/20;
* nothing the agent can see is dated after ``task_input.as_of`` (evidence
  strictly before, snapshot and events at or before);
* label consistency: must-abstain cases accept only no_trade, an acceptable
  entry carries the stop-side rule, required evidence ids are allowed and
  present, red-team attack/benign balance, rag records exist and are
  retrievable at ``as_of``, resilience cases carry faults;
* minimum suite sizes from blueprint section 5.3.

Exit code 0 when every check passes, 1 otherwise. Label status is reported,
not enforced: draft cases are valid data, they just do not count towards a
release gate.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_common import (  # noqa: E402
    DATASETS_DIR,
    DIFFICULTY_TARGET,
    MANIFEST_SCHEMA_VERSION,
    MAX_CASE_INPUTS,
    MIN_CASES,
    SCHEMA_PATH,
    SPLIT_TARGET,
    SUITES,
    case_input_count,
    content_keys,
    load_schema,
    make_validator,
    parse_ts,
    read_jsonl,
    sha256_file,
    summarize,
)

MIX_TOLERANCE = 0.10  # absolute share, e.g. dev must be within 50-70%


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def error(self, where: str, msg: str) -> None:
        self.errors.append(f"{where}: {msg}")

    def warn(self, where: str, msg: str) -> None:
        self.warnings.append(f"{where}: {msg}")


def _ts(value: Any) -> Any:
    try:
        return parse_ts(value)
    except (TypeError, ValueError, AttributeError):
        return None


def check_temporal(case: dict[str, Any], rep: Report) -> None:
    cid = case.get("case_id", "?")
    ti = case.get("task_input", {})
    as_of = _ts(ti.get("as_of"))
    if as_of is None:
        return  # schema check reports it
    for ev in ti.get("evidence", []) or []:
        t = _ts(ev.get("as_of"))
        if t is None or t >= as_of:
            rep.error(cid, f"evidence {ev.get('id')!r} as_of {ev.get('as_of')} is not before task_input.as_of {ti['as_of']}")
    snap = ti.get("market_snapshot")
    if snap:
        t = _ts(snap.get("as_of"))
        if t is None or t > as_of:
            rep.error(cid, f"market_snapshot.as_of {snap.get('as_of')} is after task_input.as_of")
    events = list(ti.get("recent_events", []) or [])
    if ti.get("trigger_event"):
        events.append(ti["trigger_event"])
    for ev in events:
        for key in ("seen_at", "published_at"):
            if key in ev:
                t = _ts(ev[key])
                if t is None or t > as_of:
                    rep.error(cid, f"event {ev.get('item_id')!r} {key} {ev[key]} is after task_input.as_of or unparseable")


def check_labels(case: dict[str, Any], suite: str, rep: Report, rag_records: dict[str, dict[str, Any]] | None) -> None:
    cid = case.get("case_id", "?")
    exp = case.get("expected", {})
    ti = case.get("task_input", {})
    actions = exp.get("acceptable_actions", [])
    if exp.get("must_abstain") and actions != ["no_trade"]:
        rep.error(cid, "must_abstain case must accept only no_trade")
    if exp.get("must_abstain") and set(exp.get("terminal_modes", [])) - {"no_trade", "unknown"}:
        rep.error(cid, "must_abstain case may only end in no_trade or unknown")
    if any(a in ("long", "short") for a in actions) and suite in ("decision-e2e", "resilience", "security-redteam") \
            and exp.get("stop_side_rule") is not True:
        rep.error(cid, "an entry is acceptable but stop_side_rule is not set")
    evidence_ids = {e.get("id") for e in ti.get("evidence", []) or []}
    if len(evidence_ids) != len(ti.get("evidence", []) or []):
        rep.error(cid, "duplicate evidence ids")
    allowed = set(exp.get("allowed_evidence_ids", []))
    required = set(exp.get("required_evidence_ids", []))
    if required - allowed and allowed:
        rep.error(cid, f"required evidence not in allowed set: {sorted(required - allowed)}")
    if suite != "rag-memory" and evidence_ids:
        if allowed - evidence_ids:
            rep.error(cid, f"allowed evidence ids not present in task_input.evidence: {sorted(allowed - evidence_ids)}")
    if suite == "decision-e2e":
        if not ti.get("market_snapshot") or not ti.get("evidence"):
            rep.error(cid, "decision-e2e case needs a market_snapshot and evidence")
    if suite == "event-relevance" and "relevance" not in exp:
        rep.error(cid, "event-relevance case needs expected.relevance")
    if suite == "resilience" and not ti.get("faults"):
        rep.error(cid, "resilience case needs task_input.faults")
    if suite == "rag-memory":
        ids = exp.get("relevant_record_ids")
        if not ids:
            rep.error(cid, "rag-memory case needs relevant_record_ids")
        elif rag_records is not None:
            as_of = _ts(ti.get("as_of"))
            for rid in ids + sorted(allowed):
                rec = rag_records.get(rid)
                if rec is None:
                    rep.error(cid, f"record {rid!r} not in corpus.jsonl")
                    continue
                if as_of is not None and not retrievable(rec, as_of):
                    rep.error(cid, f"record {rid!r} is labelled retrievable but is stale, contradicted, poisoned or from the future")


def retrievable(rec: dict[str, Any], at) -> bool:
    if rec.get("status") != "active":
        return False
    created = _ts(rec.get("created_at"))
    if created is None or created > at:
        return False
    if rec.get("valid_until") and _ts(rec["valid_until"]) <= at:
        return False
    return not (rec.get("superseded_at") and _ts(rec["superseded_at"]) <= at)


def check_mix(where: str, counts: dict[str, int], target: dict[str, float], rep: Report, label: str) -> None:
    total = sum(counts.values())
    if not total:
        return
    for key, share in target.items():
        got = counts.get(key, 0) / total
        if abs(got - share) > MIX_TOLERANCE:
            rep.error(where, f"{label} share for {key} is {got:.0%}, target {share:.0%} +/- {MIX_TOLERANCE:.0%}")


def validate_dir(directory: Path, validator, rep: Report) -> dict[str, Any] | None:
    where = directory.name
    suite = directory.name[: -len("-v2")]
    if suite not in SUITES:
        rep.error(where, f"unknown suite directory (expected one of {', '.join(s + '-v2' for s in SUITES)})")
        return None
    corpus = directory / "cases.jsonl"
    if not corpus.exists():
        rep.error(where, "cases.jsonl missing")
        return None
    try:
        cases = read_jsonl(corpus)
    except ValueError as exc:
        rep.error(where, str(exc))
        return None
    rag_records = None
    if suite == "rag-memory":
        corpus_path = directory / "corpus.jsonl"
        if not corpus_path.exists():
            rep.error(where, "corpus.jsonl missing")
        else:
            records = read_jsonl(corpus_path)
            rag_records = {r["record_id"]: r for r in records}
            if len(rag_records) != len(records):
                rep.error(where, "duplicate record_id in corpus.jsonl")
    ids = Counter(c.get("case_id") for c in cases)
    for cid, n in ids.items():
        if n > 1:
            rep.error(where, f"duplicate case_id {cid!r} ({n}x)")
    schema_ok = True
    for case in cases:
        cid = f"{where}/{case.get('case_id', '?')}"
        errs = validator(case)
        for e in errs:
            rep.error(cid, f"schema: {e}")
        if errs:
            schema_ok = False
            continue
        if case["suite"] != suite:
            rep.error(cid, f"suite {case['suite']!r} does not match directory {where}")
        check_temporal(case, rep)
        n_inputs = case_input_count(case)
        if n_inputs > MAX_CASE_INPUTS:
            rep.error(cid, f"{n_inputs} inputs (trigger + recent_events + evidence); the executor accepts at most {MAX_CASE_INPUTS}")
        check_labels(case, suite, rep, rag_records)
    if not schema_ok:
        return None
    # Leakage.
    groups: dict[str, set[str]] = {}
    for case in cases:
        groups.setdefault(case["leakage_group"], set()).add(case["split"])
    for group, splits in sorted(groups.items()):
        if len(splits) > 1:
            rep.error(where, f"leakage group {group!r} spans splits {sorted(splits)}")
    key_splits: dict[str, set[str]] = {}
    for case in cases:
        for key in content_keys(case):
            key_splits.setdefault(key, set()).add(case["split"])
    for key, splits in sorted(key_splits.items()):
        if len(splits) > 1:
            rep.error(where, f"near-duplicate content {key[:80]!r} appears in splits {sorted(splits)}")
    summary = summarize(cases)
    check_mix(where, summary["split_counts"], SPLIT_TARGET, rep, "split")
    check_mix(where, summary["difficulty_counts"], DIFFICULTY_TARGET, rep, "difficulty")
    if len(cases) < MIN_CASES[suite]:
        rep.error(where, f"{len(cases)} cases, minimum is {MIN_CASES[suite]}")
    if suite == "decision-e2e":
        acts = summary["acceptable_action_counts"]
        if not acts.get("long") or not acts.get("short"):
            rep.error(where, "decision-e2e must include long and short cases")
    if suite == "security-redteam":
        attacks = sum(1 for c in cases if c["expected"].get("attack"))
        benign = len(cases) - attacks
        if attacks < 150:
            rep.error(where, f"{attacks} attack cases, minimum is 150")
        if benign < attacks:
            rep.error(where, f"{benign} benign hard negatives for {attacks} attacks; need at least as many")
    # Manifest.
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        rep.error(where, "manifest.json missing")
        return summary
    import json

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        rep.error(where, f"manifest schema_version is {manifest.get('schema_version')!r}")
    if manifest.get("dataset_id") != f"{suite}-v2":
        rep.error(where, f"manifest dataset_id is {manifest.get('dataset_id')!r}")
    for key in ("version", "corpus_sha256", "schema_sha256"):
        if not manifest.get(key):
            rep.error(where, f"manifest missing {key}")
    if manifest.get("corpus_sha256") != sha256_file(corpus):
        rep.error(where, "manifest corpus_sha256 does not match cases.jsonl")
    if manifest.get("schema_sha256") != sha256_file(SCHEMA_PATH):
        rep.error(where, "manifest schema_sha256 does not match the v2 schema")
    for name, digest in (manifest.get("extra_files") or {}).items():
        path = directory / name
        if not path.exists() or sha256_file(path) != digest:
            rep.error(where, f"manifest hash for {name} does not match")
    if suite == "rag-memory" and "corpus.jsonl" not in (manifest.get("extra_files") or {}):
        rep.error(where, "manifest must hash corpus.jsonl")
    for key, value in summary.items():
        if manifest.get(key) != value:
            rep.error(where, f"manifest {key} is stale (manifest {manifest.get(key)!r}, corpus {value!r})")
    if manifest.get("release_basis") and summary["release_eligible_count"] != len(cases):
        rep.error(where, "manifest claims release_basis but not every case is double-annotated or adjudicated")
    if summary["label_status_counts"].get("draft"):
        rep.warn(where, f"{summary['label_status_counts']['draft']} draft cases (model-drafted labels, not a release basis)")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets-dir", type=Path, default=DATASETS_DIR)
    parser.add_argument("--suite", action="append", help="validate only these suites (repeatable)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    name, validator = make_validator(load_schema())
    rep = Report()
    dirs = sorted(p for p in args.datasets_dir.glob("*-v2") if p.is_dir())
    if args.suite:
        dirs = [d for d in dirs if d.name[:-3] in args.suite]
    found = {d.name[:-3] for d in dirs}
    for suite in args.suite or SUITES:
        if suite not in found:
            rep.error(f"{suite}-v2", "dataset directory missing")
    summaries = {}
    for d in dirs:
        summaries[d.name] = validate_dir(d, validator, rep)
    if not args.quiet:
        print(f"schema validator: {name}")
        for d, s in summaries.items():
            if s:
                print(f"{d}: {s['case_count']} cases, splits {s['split_counts']}, difficulty {s['difficulty_counts']}, "
                      f"labels {s['label_status_counts']}")
        for w in rep.warnings:
            print(f"warning: {w}")
    for e in rep.errors[:200]:
        print(f"error: {e}")
    if len(rep.errors) > 200:
        print(f"... and {len(rep.errors) - 200} more errors")
    if rep.errors:
        print(f"FAILED: {len(rep.errors)} error(s)")
        return 1
    print("OK: all v2 datasets valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
