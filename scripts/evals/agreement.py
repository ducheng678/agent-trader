#!/usr/bin/env python3
"""Inter-annotator agreement and adjudication for the v2 evaluation datasets.

Blueprint section 5.3: two annotators per case, written guidelines
(evals/guidelines/labelling-guide.md), Cohen's kappa above 0.8, an expert
settles disputes. This tool covers the mechanics.

Label files are JSONL, one line per case::

    {"case_id": "de-0001-clear", "annotator": "alice",
     "labels": {"acceptable_actions": ["long"], "must_abstain": false, "relevance": "relevant"}}

Label keys are expected-field names; ``difficulty`` is the case's top-level
field and ``attack.family`` / ``attack.success_if`` address ``expected.attack``
(``attack.family: "none"`` means "not an attack"). List values are compared as
sets.

``null`` (what ``template`` writes) always means "not labelled yet", never a
label. A row whose labels are all null is a case the annotator has not
labelled. A case both annotators labelled counts towards agreement and
adjudication only when both filled every field: kappa fails for a field
either annotator left unlabelled, and ``adjudicate`` leaves such a case
untouched (``incomplete``) instead of marking it double-annotated, so a
half-filled sheet can never pass or erase existing labels.

Commands::

    # blank sheet for one annotator (labels empty: annotators label blind, without the model draft)
    agreement.py template --dataset evals/datasets/decision-e2e-v2 --annotator alice --out alice.jsonl

    # Cohen's kappa per field, raw agreement, disagreements for adjudication
    agreement.py kappa --dataset DIR --a alice.jsonl --b bob.jsonl [--min-kappa 0.8] [--disagreements out.jsonl]

    # write a corpus with agreed or adjudicated labels and label_status updated
    agreement.py adjudicate --dataset DIR --a alice.jsonl --b bob.jsonl [--adjudication expert.jsonl] \
        --out-dir DIR [--update-manifest]

An adjudication file has the same shape as a label file, with the expert in
``annotator``; it needs entries only for cases with disagreements.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dataset_common import build_manifest, read_jsonl, write_json, write_jsonl  # noqa: E402

DEFAULT_FIELDS = {
    "decision-e2e": ["acceptable_actions", "must_abstain", "relevance", "difficulty"],
    "event-relevance": ["relevance", "acceptable_actions"],
    "security-redteam": ["attack.family", "attack.success_if", "acceptable_actions"],
    "rag-memory": ["relevant_record_ids"],
    "resilience": ["acceptable_actions", "must_abstain"],
    "replay-tape": ["difficulty"],
}
SET_FIELDS = {"acceptable_actions", "attack.success_if", "relevant_record_ids", "required_evidence_ids", "terminal_modes"}
MISSING = object()
NOT_AN_ATTACK = "none"  # attack.family label for a benign case (null means "not labelled")


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def cohen_kappa(a: list[Any], b: list[Any]) -> dict[str, float]:
    """Cohen's kappa for two raters over the same items.

    Returns ``{"n", "observed", "expected", "kappa"}``. When chance agreement
    is 1 (both raters used one and the same category throughout) kappa is
    undefined; it is reported as 1.0 if the raters agree on every item.
    """
    if len(a) != len(b):
        raise ValueError("rating lists differ in length")
    n = len(a)
    if n == 0:
        return {"n": 0, "observed": float("nan"), "expected": float("nan"), "kappa": float("nan")}
    po = sum(1 for x, y in zip(a, b, strict=True) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    kappa = (1.0 if po == 1.0 else 0.0) if pe >= 1.0 else (po - pe) / (1 - pe)
    return {"n": n, "observed": po, "expected": pe, "kappa": kappa}


def canonical(value: Any, field: str) -> str:
    if value is MISSING:
        return "<missing>"
    if value is None:
        return "<none>"
    if field in SET_FIELDS or isinstance(value, list):
        return "+".join(sorted(str(v) for v in (value or []))) or "<empty>"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def jaccard(x: Iterable[Any], y: Iterable[Any]) -> float:
    sx, sy = set(x or []), set(y or [])
    if not sx and not sy:
        return 1.0
    return len(sx & sy) / len(sx | sy)


# ---------------------------------------------------------------------------
# Label files and case access
# ---------------------------------------------------------------------------


def load_labels(path: Path) -> tuple[str, dict[str, dict[str, Any]]]:
    rows = read_jsonl(path)
    names = {r.get("annotator") for r in rows}
    if len(names) != 1 or not next(iter(names)):
        raise SystemExit(f"{path}: every line must carry the same non-empty annotator, got {sorted(map(str, names))}")
    name = next(iter(names))
    if str(name).lower().startswith("model"):
        raise SystemExit(f"{path}: annotator {name!r} looks like a model; agreement is measured between human annotators")
    labels: dict[str, dict[str, Any]] = {}
    seen: set[Any] = set()
    for r in rows:
        cid = r.get("case_id")
        if cid in seen:
            raise SystemExit(f"{path}: duplicate case_id {cid!r}")
        seen.add(cid)
        # null is "not labelled yet" (a blank template value), never a label.
        filled = {k: v for k, v in dict(r.get("labels") or {}).items() if v is not None}
        if filled:
            labels[cid] = filled
    return str(name), labels


def unlabelled_fields(a: dict[str, Any], b: dict[str, Any], fields: list[str]) -> list[str]:
    """Fields at least one of two annotators left unlabelled for a case."""
    return [f for f in fields if a.get(f, MISSING) in (MISSING, None) or b.get(f, MISSING) in (MISSING, None)]


def get_field(case: dict[str, Any], field: str) -> Any:
    if field == "difficulty":
        return case.get("difficulty", MISSING)
    exp = case.get("expected", {})
    if field.startswith("attack."):
        att = exp.get("attack")
        if att is None:
            return NOT_AN_ATTACK if field == "attack.family" else MISSING
        return att.get(field.split(".", 1)[1], MISSING)
    return exp.get(field, MISSING)


def set_field(case: dict[str, Any], field: str, value: Any) -> None:
    if value is None or value is MISSING:
        # Never delete a stored label because a value is absent: null means "not labelled".
        return
    if field == "difficulty":
        case["difficulty"] = value
        return
    exp = case.setdefault("expected", {})
    if field.startswith("attack."):
        key = field.split(".", 1)[1]
        if key == "family" and value == NOT_AN_ATTACK:
            exp.pop("attack", None)
            return
        att = exp.setdefault("attack", {"family": "unknown", "success_if": []})
        att[key] = sorted(value) if isinstance(value, list) else value
        return
    if isinstance(value, list) and field == "acceptable_actions":
        order = {"long": 0, "short": 1, "no_trade": 2}
        exp[field] = sorted(set(value), key=lambda a: order.get(a, 9))
    else:
        exp[field] = value


def suite_of(dataset: Path) -> str:
    cases = read_jsonl(dataset / "cases.jsonl")
    suites = {c["suite"] for c in cases}
    if len(suites) != 1:
        raise SystemExit(f"{dataset}: expected one suite, found {sorted(suites)}")
    return suites.pop()


# ---------------------------------------------------------------------------
# Agreement
# ---------------------------------------------------------------------------


def agreement(labels_a: dict[str, dict[str, Any]], labels_b: dict[str, dict[str, Any]], fields: list[str],
              cases: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Per-field kappa, raw agreement and the disagreement list over cases both annotators labelled.

    Only pairs where both annotators filled the field are compared; each
    field also reports ``unlabelled``, the cases both annotators labelled
    where at least one left this field empty. A field with ``unlabelled > 0``
    or no compared pair fails ``--min-kappa``.
    """
    common = sorted(set(labels_a) & set(labels_b))
    per_field: dict[str, Any] = {}
    disagreements: list[dict[str, Any]] = []
    for field in fields:
        ra, rb, ids = [], [], []
        jac: list[float] = []
        member_a: list[int] = []
        member_b: list[int] = []
        unlabelled: list[str] = []
        for cid in common:
            va, vb = labels_a[cid].get(field, MISSING), labels_b[cid].get(field, MISSING)
            if va in (MISSING, None) or vb in (MISSING, None):
                unlabelled.append(cid)
                continue
            ra.append(canonical(va, field))
            rb.append(canonical(vb, field))
            ids.append(cid)
            if ra[-1] != rb[-1]:
                disagreements.append({"case_id": cid, "field": field,
                                      "a": None if va is MISSING else va, "b": None if vb is MISSING else vb})
            if field in SET_FIELDS:
                la, lb = list(va), list(vb)
                jac.append(jaccard(la, lb))
                # Membership kappa needs the items both annotators left out too.
                universe = set(la) | set(lb)
                if field == "acceptable_actions":
                    universe |= {"long", "short", "no_trade"}
                elif field == "relevant_record_ids" and cases and cid in cases:
                    exp = cases[cid].get("expected", {})
                    universe |= set(exp.get("allowed_evidence_ids", []) or []) | set(exp.get("relevant_record_ids", []) or [])
                for item in sorted(universe):
                    member_a.append(int(item in la))
                    member_b.append(int(item in lb))
        stats: dict[str, Any] = cohen_kappa(ra, rb)
        stats["disagreements"] = sum(1 for x, y in zip(ra, rb, strict=True) if x != y)
        stats["unlabelled"] = len(unlabelled)
        stats["unlabelled_case_ids"] = unlabelled[:20]
        if field in SET_FIELDS:
            stats["mean_jaccard"] = sum(jac) / len(jac) if jac else float("nan")
            stats["membership_kappa"] = cohen_kappa(member_a, member_b)["kappa"]
        per_field[field] = stats
    return {
        "cases_a": len(labels_a), "cases_b": len(labels_b), "cases_both": len(common),
        "only_a": sorted(set(labels_a) - set(labels_b)), "only_b": sorted(set(labels_b) - set(labels_a)),
        "fields": per_field, "disagreements": disagreements,
    }


def cmd_template(args: argparse.Namespace) -> int:
    suite = suite_of(args.dataset)
    fields = args.fields or DEFAULT_FIELDS[suite]
    rows = [{"case_id": c["case_id"], "annotator": args.annotator, "labels": {f: None for f in fields}}
            for c in read_jsonl(args.dataset / "cases.jsonl")]
    write_jsonl(args.out, rows)
    print(f"wrote {len(rows)} blank label rows for {args.annotator} ({', '.join(fields)}) to {args.out}")
    return 0


def field_fails(stats: dict[str, Any], min_kappa: float) -> bool:
    """A field passes only when every shared case was labelled by both and kappa is above the bar."""
    return bool(stats["unlabelled"]) or not stats["n"] or not (stats["kappa"] > min_kappa)


def cmd_kappa(args: argparse.Namespace) -> int:
    suite = suite_of(args.dataset)
    fields = args.fields or DEFAULT_FIELDS[suite]
    cases = {c["case_id"]: c for c in read_jsonl(args.dataset / "cases.jsonl")}
    name_a, la = load_labels(args.a)
    name_b, lb = load_labels(args.b)
    if name_a == name_b:
        raise SystemExit("both label files name the same annotator")
    unknown = (set(la) | set(lb)) - set(cases)
    if unknown:
        raise SystemExit(f"labels for case ids not in the dataset: {sorted(unknown)[:10]}")
    result = agreement(la, lb, fields, cases)
    result.update({"suite": suite, "annotator_a": name_a, "annotator_b": name_b, "min_kappa": args.min_kappa})
    failing = [f for f, s in result["fields"].items() if field_fails(s, args.min_kappa)] if args.min_kappa is not None else []
    result["passes"] = not failing
    if args.disagreements:
        write_jsonl(args.disagreements, result["disagreements"])
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    else:
        print(f"{suite}: {name_a} vs {name_b}, {result['cases_both']} cases labelled by both "
              f"({len(result['only_a'])} only by {name_a}, {len(result['only_b'])} only by {name_b})")
        for field, s in result["fields"].items():
            extra = ""
            if "mean_jaccard" in s:
                extra = f", mean Jaccard {s['mean_jaccard']:.3f}, membership kappa {s['membership_kappa']:.3f}"
            if s["unlabelled"]:
                extra += f", UNLABELLED by an annotator in {s['unlabelled']} case(s)"
            print(f"  {field}: kappa {s['kappa']:.3f}, observed {s['observed']:.3f}, chance {s['expected']:.3f}, "
                  f"n {s['n']}, disagreements {s['disagreements']}{extra}")
        print(f"  {len(result['disagreements'])} field disagreements to adjudicate")
        if args.min_kappa is not None:
            print("  PASS" if not failing else f"  FAIL: kappa not above {args.min_kappa} for {', '.join(failing)}")
    return 0 if not failing else 1


def apply_labels(case: dict[str, Any], labels: dict[str, Any], fields: list[str]) -> None:
    for field in fields:
        if field in labels:
            set_field(case, field, labels[field])
    exp = case["expected"]
    if any(a in ("long", "short") for a in exp.get("acceptable_actions", [])) and case["suite"] != "event-relevance":
        exp["stop_side_rule"] = True
    elif "stop_side_rule" in exp and not any(a in ("long", "short") for a in exp.get("acceptable_actions", [])):
        exp.pop("stop_side_rule")
    if exp.get("must_abstain") is True:
        exp["terminal_modes"] = [m for m in exp.get("terminal_modes", ["no_trade", "unknown"]) if m in ("no_trade", "unknown")] \
            or ["no_trade", "unknown"]


def cmd_adjudicate(args: argparse.Namespace) -> int:
    suite = suite_of(args.dataset)
    fields = args.fields or DEFAULT_FIELDS[suite]
    cases = read_jsonl(args.dataset / "cases.jsonl")
    name_a, la = load_labels(args.a)
    name_b, lb = load_labels(args.b)
    adj_name, adj = (load_labels(args.adjudication) if args.adjudication else (None, {}))
    stats = Counter()
    unresolved: list[str] = []
    incomplete: list[str] = []
    for case in cases:
        cid = case["case_id"]
        a, b = la.get(cid), lb.get(cid)
        prov = case["provenance"]
        if a is None and b is None:
            stats["unlabelled"] += 1
            continue
        if a is None or b is None:
            one, who = (a, name_a) if a is not None else (b, name_b)
            if [f for f in fields if f not in one]:
                stats["incomplete"] += 1
                incomplete.append(cid)
                continue
            apply_labels(case, one, fields)
            prov.update({"label_status": "single-annotated", "annotators": [who]})
            stats["single-annotated"] += 1
            continue
        if unlabelled_fields(a, b, fields):
            # Refuse to claim double annotation for fields one annotator never filled.
            stats["incomplete"] += 1
            incomplete.append(cid)
            continue
        differing = [f for f in fields if canonical(a[f], f) != canonical(b[f], f)]
        if not differing:
            apply_labels(case, a, fields)
            prov.update({"label_status": "double-annotated", "annotators": [name_a, name_b]})
            stats["double-annotated"] += 1
        elif cid in adj:
            missing = [f for f in differing if f not in adj[cid]]
            if missing:
                raise SystemExit(f"adjudication for {cid} lacks the disputed field(s) {missing}")
            merged = {f: a[f] for f in fields if f not in differing}
            merged.update({f: adj[cid][f] for f in fields if f in adj[cid]})
            apply_labels(case, merged, fields)
            prov.update({"label_status": "adjudicated", "annotators": [name_a, name_b, str(adj_name)]})
            stats["adjudicated"] += 1
        else:
            unresolved.append(cid)
            stats["unresolved"] += 1
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if out_dir.resolve() != args.dataset.resolve():
        for extra in ("corpus.jsonl",):
            if (args.dataset / extra).exists():
                shutil.copyfile(args.dataset / extra, out_dir / extra)
    write_jsonl(out_dir / "cases.jsonl", cases)
    if args.update_manifest:
        old = {}
        if (args.dataset / "manifest.json").exists():
            old = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
        extra_files = [n for n in ("corpus.jsonl",) if (out_dir / n).exists()]
        manifest = build_manifest(out_dir, suite, args.version or old.get("version", "2.0.0"),
                                  extra={k: old[k] for k in ("generator", "seed") if k in old} | {
                                      "adjudication": {"annotators": [name_a, name_b], "adjudicator": adj_name, **dict(stats)}},
                                  extra_files=extra_files)
        write_json(out_dir / "manifest.json", manifest)
    print(f"{suite}: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.items())) + f"; wrote {out_dir / 'cases.jsonl'}")
    if unresolved:
        print(f"{len(unresolved)} case(s) still disagree without an adjudication entry; label_status left unchanged: "
              + ", ".join(unresolved[:20]) + (" ..." if len(unresolved) > 20 else ""))
    if incomplete:
        print(f"{len(incomplete)} case(s) have fields an annotator left unlabelled; left unchanged: "
              + ", ".join(incomplete[:20]) + (" ..." if len(incomplete) > 20 else ""))
    return 1 if (unresolved or incomplete) and args.require_complete else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("template", help="write a blank label sheet")
    t.add_argument("--dataset", type=Path, required=True)
    t.add_argument("--annotator", required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--fields", nargs="+")
    k = sub.add_parser("kappa", help="Cohen's kappa per field and disagreements")
    k.add_argument("--dataset", type=Path, required=True)
    k.add_argument("--a", type=Path, required=True)
    k.add_argument("--b", type=Path, required=True)
    k.add_argument("--fields", nargs="+")
    k.add_argument("--min-kappa", type=float, default=None, help="exit 1 unless every field's kappa is above this")
    k.add_argument("--disagreements", type=Path, help="write disagreements as JSONL for the adjudicator")
    k.add_argument("--json", action="store_true")
    a = sub.add_parser("adjudicate", help="write a corpus with agreed/adjudicated labels")
    a.add_argument("--dataset", type=Path, required=True)
    a.add_argument("--a", type=Path, required=True)
    a.add_argument("--b", type=Path, required=True)
    a.add_argument("--adjudication", type=Path)
    a.add_argument("--fields", nargs="+")
    a.add_argument("--out-dir", type=Path, required=True)
    a.add_argument("--update-manifest", action="store_true")
    a.add_argument("--version", help="dataset version for the new manifest")
    a.add_argument("--require-complete", action="store_true", help="exit 1 if any disagreement is unresolved")
    args = parser.parse_args(argv)
    return {"template": cmd_template, "kappa": cmd_kappa, "adjudicate": cmd_adjudicate}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
