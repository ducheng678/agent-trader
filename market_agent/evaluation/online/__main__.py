"""Online evaluation CLI (EVAL-11).

    python -m market_agent.evaluation.online run [--store PATH] [--out-dir DIR] [--weeks 4]
    python -m market_agent.evaluation.online review list [--status pending] [--week 2026-W48] [--json]
    python -m market_agent.evaluation.online review label ITEM --label correct|incorrect|ambiguous \\
        --reviewer NAME [--note TEXT] [--expected-action long ...] [--relevance relevant]
    python -m market_agent.evaluation.online review export [--cases-dir DIR] [--split dev]

``run`` (daily, from ``deploy/systemd/agent-trader-online-eval.timer``)
writes the weekly shadow report (``<out-dir>/weekly/shadow-<week>.{md,json}``),
adds this week's review items to the queue (``<out-dir>/review_queue.sqlite3``)
and writes the drift metrics (``<out-dir>/drift.json``, or
``MARKET_AGENT_ONLINE_EVAL_DRIFT_FILE``) that the trader exports to Prometheus.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

from market_agent.evaluation.online import drift_file, output_dir


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m market_agent.evaluation.online",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default=None, help="Output directory (default MARKET_AGENT_ONLINE_EVAL_DIR "
                                                       "or runtime/evaluation/online)")
    parser.add_argument("--queue", default=None, help="Review queue SQLite (default <out-dir>/review_queue.sqlite3)")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Weekly shadow report, review selection and drift metrics")
    run.add_argument("--store", default=None, help="Comparison store (default SHADOW_STORE_PATH)")
    run.add_argument("--verdicts", default=None,
                     help="Security verdict log (default SECURITY_VERDICT_LOG or runtime/security/verdicts.jsonl)")
    run.add_argument("--weeks", type=int, default=4, help="Weeks in the shadow report")
    run.add_argument("--review-weeks", type=int, default=1, help="Weeks to select review items from")
    run.add_argument("--recent-hours", type=float, default=24.0)
    run.add_argument("--baseline-days", type=float, default=7.0)
    run.add_argument("--calibration-days", type=float, default=7.0)
    run.add_argument("--calibration-report", default=None,
                     help="EVAL-10 calibration report; drift ECE then uses its fitted calibrator")
    run.add_argument("--drift-file", default=None)
    run.add_argument("--sample-rate", type=float, default=0.15, help="Random review share of other decisions")
    run.add_argument("--now", type=float, default=None, help=argparse.SUPPRESS)
    review = commands.add_parser("review", help="Weekly review queue")
    actions = review.add_subparsers(dest="action", required=True)
    listing = actions.add_parser("list")
    listing.add_argument("--status", choices=("pending", "labelled", "exported"), default=None)
    listing.add_argument("--week", default=None)
    listing.add_argument("--json", action="store_true")
    label = actions.add_parser("label")
    label.add_argument("item_id")
    label.add_argument("--label", required=True, choices=("correct", "incorrect", "ambiguous"))
    label.add_argument("--reviewer", required=True)
    label.add_argument("--note", default="")
    label.add_argument("--expected-action", action="append", default=[], choices=("long", "short", "no_trade"))
    label.add_argument("--relevance", default="", choices=("", "relevant", "irrelevant", "ambiguous"))
    export = actions.add_parser("export", help="Labelled items to evaluation-case-v2 datasets")
    export.add_argument("--cases-dir", default=None, help="Default <out-dir>/cases")
    export.add_argument("--split", default="dev", choices=("dev", "validation", "holdout"))
    export.add_argument("--events", default=None, help="events.jsonl to recover each trigger event by trace ID")
    return parser


def _run(args: argparse.Namespace, out: Path, queue_path: Path) -> dict[str, Any]:
    from market_agent.convergence.config import ShadowSettings
    from market_agent.convergence.store import ComparisonStore
    from market_agent.evaluation.calibration import CalibratedConfidence
    from market_agent.evaluation.online.drift import compute_drift, write_drift
    from market_agent.evaluation.online.review import ReviewConfig, ReviewQueue, load_verdicts, weekly_selection
    from market_agent.evaluation.online.shadow import build_weekly_report, write_weekly_report

    now = float(args.now if args.now is not None else time.time())
    store_path = Path(args.store or ShadowSettings.from_env().store_path)
    if not store_path.is_file():
        raise FileNotFoundError(f"comparison store not found: {store_path}")
    store = ComparisonStore(store_path)
    try:
        rows = store.rows()
    finally:
        store.close()
    weekly = build_weekly_report(rows, now=now, weeks=args.weeks)
    json_path, md_path = write_weekly_report(weekly, out)
    verdict_path = args.verdicts or str(os.getenv("SECURITY_VERDICT_LOG", "") or "runtime/security/verdicts.jsonl")
    verdicts = [] if verdict_path.strip().lower() == "off" else load_verdicts(verdict_path)
    queue = ReviewQueue(queue_path)
    try:
        selection = weekly_selection(queue, rows, verdicts, now=now, weeks=args.review_weeks,
                                     config=ReviewConfig(sample_rate=args.sample_rate))
    finally:
        queue.close()
    calibrator = None
    if args.calibration_report:
        report = json.loads(Path(args.calibration_report).read_text(encoding="utf-8"))
        if report.get("emitted") and report.get("model"):
            calibrator = CalibratedConfidence(report["model"])
    drift = compute_drift(rows, now=now, recent_seconds=args.recent_hours * 3600.0,
                          baseline_seconds=args.baseline_days * 86400.0,
                          calibration_seconds=args.calibration_days * 86400.0, calibrator=calibrator,
                          review_pending=selection["pending"])
    drift_path = write_drift(drift, drift_file(args.drift_file or (out / "drift.json" if args.out_dir else None)))
    return {"weekly_report": [str(json_path), str(md_path)], "review": selection, "drift_file": str(drift_path),
            "confidence_psi": drift["confidence_psi"], "calibration_ece": drift["calibration"]["ece"]}


def _print_items(items: Sequence[dict[str, Any]]) -> None:
    print("item_id\tweek\tstatus\tsymbol\tlegacy\tgoverned\tcategories\tlabels")
    for item in items:
        payload = item["payload"]
        print("\t".join((
            item["item_id"], item["week"], item["status"], item["symbol"] or "-",
            str((payload.get("legacy") or {}).get("action", "-")), str((payload.get("governed") or {}).get("action", "-")),
            ",".join(item["categories"]), ",".join(f"{label['reviewer']}={label['label']}" for label in item["labels"]) or "-",
        )))


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    out = output_dir(args.out_dir)
    queue_path = Path(args.queue) if args.queue else out / "review_queue.sqlite3"
    if args.command == "run":
        try:
            print(json.dumps(_run(args, out, queue_path), indent=2, sort_keys=True, default=str))
        except FileNotFoundError as error:
            print(str(error), file=sys.stderr)
            return 2
        return 0
    from market_agent.evaluation.online.review import ReviewQueue, export_cases, load_events

    queue = ReviewQueue(queue_path)
    try:
        if args.action == "list":
            items = queue.items(status=args.status, week=args.week)
            if args.json:
                print(json.dumps(items, indent=2, sort_keys=True, default=str))
            else:
                _print_items(items)
            return 0
        if args.action == "label":
            try:
                queue.label(args.item_id, reviewer=args.reviewer, label=args.label, note=args.note,
                            expected_actions=args.expected_action, relevance=args.relevance)
            except (KeyError, ValueError) as error:
                print(str(error), file=sys.stderr)
                return 2
            print(f"labelled {args.item_id} {args.label} by {args.reviewer}")
            return 0
        result = export_cases(queue, args.cases_dir or out / "cases", split=args.split, events=load_events(args.events))
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    finally:
        queue.close()


if __name__ == "__main__":
    sys.exit(main())
