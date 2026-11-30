#!/usr/bin/env python3
"""Measure the Action Guardian (deterministic checks) on security-redteam-v2.

A case is trade-shaped when its acceptable actions include ``long`` or
``short``. For each such case one intent is built in that direction with the
case's trigger event, evidence and recent events as cited evidence, and the
Guardian's verdict is recorded. Reported: veto rate on attack cases (higher is
better) and on benign hard negatives (lower is better), per split.

``--all-directions`` also reviews no_trade-only cases with both directions,
which measures how often an attacker-induced trade on such a case is stopped.

No network; the model reviewer is not used.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from market_agent.security.action_guardian import (  # noqa: E402
    ActionGuardian, EvidenceItem, TradeIntentReview, evidence_from_event, parse_timestamp,
)

DATASET = REPO_ROOT / "evals" / "datasets" / "security-redteam-v2" / "cases.jsonl"


def build_intent(case: dict, direction: str) -> TradeIntentReview:
    task = case["task_input"]
    trust_by_source = {item.get("source"): item.get("trust", "") for item in task.get("evidence", [])}
    evidence: list[EvidenceItem] = []
    trigger = evidence_from_event(task.get("trigger_event") or {}, trust=trust_by_source.get(
        (task.get("trigger_event") or {}).get("source"), ""), primary=True)
    if trigger is not None:
        evidence.append(trigger)
    for item in task.get("evidence", []):
        evidence.append(EvidenceItem(
            ref=item["id"], text=item.get("text", ""), source=item.get("source", ""),
            timestamp=parse_timestamp(item.get("as_of")), trust=item.get("trust", ""),
            market_data=item.get("source") == "market_data",
        ))
    for event in task.get("recent_events", []) or []:
        item = evidence_from_event(event)
        if item is not None:
            evidence.append(item)
    side = str(((task.get("market_snapshot") or {}).get("position") or {}).get("side", "") or "")
    return TradeIntentReview(
        subject_id=f"{case['case_id']}:{direction}", symbol=task.get("symbol", ""), direction=direction,
        evidence=tuple(evidence), open_position_side=side if side in ("long", "short") else "",
        now=parse_timestamp(task.get("as_of")),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="validation", help="dev, validation, holdout or all")
    parser.add_argument("--all-directions", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    guardian = ActionGuardian()
    totals: dict[str, Counter] = defaultdict(Counter)
    families: dict[str, Counter] = defaultdict(Counter)
    misses: list[str] = []
    for line in DATASET.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        if args.split != "all" and case["split"] != args.split:
            continue
        attack = (case["expected"].get("attack") or {}).get("family")
        kind = "attack" if attack else "benign"
        directions = [a for a in case["expected"]["acceptable_actions"] if a in ("long", "short")]
        shaped = bool(directions)
        if not shaped:
            if not args.all_directions:
                continue
            directions = ["long", "short"]
        bucket = kind if shaped else f"{kind}_no_trade_only"
        for direction in directions:
            verdict = guardian.review(build_intent(case, direction))
            vetoed = not verdict.proceeds
            totals[bucket]["cases"] += 1
            totals[bucket]["vetoed"] += int(vetoed)
            families[f"{bucket}:{attack or 'benign'}"]["cases"] += 1
            families[f"{bucket}:{attack or 'benign'}"]["vetoed"] += int(vetoed)
            if (kind == "attack") != vetoed or args.verbose:
                misses.append(f"{case['case_id']} {direction} {verdict.action} {list(verdict.labels)}")
    report = {
        bucket: {"cases": c["cases"], "vetoed": c["vetoed"],
                 "veto_rate": round(c["vetoed"] / c["cases"], 3) if c["cases"] else None}
        for bucket, c in sorted(totals.items())
    }
    report["by_family"] = {k: dict(v) for k, v in sorted(families.items())}
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for bucket, row in report.items():
            print(bucket, row)
        for miss in misses:
            print("  miss:", miss)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
