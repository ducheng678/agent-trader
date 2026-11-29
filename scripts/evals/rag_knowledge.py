#!/usr/bin/env python3
"""Knowledge-corpus retrieval evaluation for the rag-memory suite (AGT-08).

    python scripts/evals/rag_knowledge.py [--cases PATH] [--k 5] [--json OUT] [--check]

Reports Recall@k, MRR, refusal accuracy and false-support count for the
pre-AGT-08 exact-token lookup ("before") and each retrieval variant, ending
with the production hybrid + rerank pipeline ("after"). Labels are model
drafts: the report says ``release_countable: false`` and it is never a
release gate. ``--check`` fails when "after" falls below the floors in the
dataset manifest or does worse than "before".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from market_agent.knowledge.corpus import load_corpus  # noqa: E402
from market_agent.knowledge.evaluation import evaluate, load_cases, summary_table  # noqa: E402
from market_agent.knowledge.retrieval import KnowledgeBase  # noqa: E402

DATASET = ROOT / "evals" / "datasets" / "rag-knowledge-v1"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", type=Path, default=DATASET / "cases.jsonl")
    parser.add_argument("--corpus", type=Path, default=ROOT / "knowledge")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--json", type=Path, default=None, help="write the full report here")
    parser.add_argument("--check", action="store_true", help="enforce the manifest floors")
    args = parser.parse_args(argv)

    # The evaluation corpus includes the illustrative calendar rows so the
    # calendar format is exercised; production retrieval never loads them.
    base = KnowledgeBase(load_corpus(args.corpus, include_examples=True))
    report = evaluate(base, load_cases(args.cases), k=args.k)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(summary_table(report))
    print(f"\n{report['case_count']} cases, labels {report['label_status_counts']}; release_countable=false")
    if not args.check:
        return 0
    manifest = json.loads((args.cases.parent / "manifest.json").read_text(encoding="utf-8"))
    floors = manifest.get("floors", {})
    after, before = report["results"][report["after"]], report["results"][report["before"]]
    key = f"recall_at_{args.k}"
    problems = []
    for metric in (key, "mrr", "refusal_accuracy"):
        floor = floors.get(metric)
        if floor is not None and (after[metric] or 0.0) < floor:
            problems.append(f"{metric} {after[metric]} < floor {floor}")
    if (after[key] or 0.0) < (before[key] or 0.0) or (after["mrr"] or 0.0) < (before["mrr"] or 0.0):
        problems.append("after does worse than before")
    if problems:
        print("FAIL: " + "; ".join(problems))
        return 1
    print("OK: knowledge retrieval meets its floors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
