"""``python -m market_agent.ops.replay <trace_id>``: rebuild one decision from its trace (OBS-06).

Exit codes: 0 the trace was found (and a rerun, if asked, matched or had
nothing to diff against); 1 the rerun diverged from the recorded decision;
2 nothing was found for the trace, or ``--rerun`` could not run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from market_agent.ops.replay.report import build_report, render_markdown
from market_agent.ops.replay.sources import ReplaySources


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m market_agent.ops.replay", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trace_id")
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    parser.add_argument("--output", type=Path, help="write the report here instead of stdout")
    parser.add_argument("--rerun", action="store_true",
                        help="re-execute the governed decision offline from the recorded inputs and diff the outcome")
    parser.add_argument("--script", type=Path, help="scripted-responses-v1 file for the rerun's model provider")
    parser.add_argument("--script-case", default="", help="case id inside --script (default: the trace id)")
    parser.add_argument("--logs", type=Path, action="append", default=[],
                        help="JSON log file (repeatable; default DECISION_REPLAY_LOG_PATHS)")
    for flag, help_text in (
        ("--journal", "order journal (ORDER_JOURNAL_PATH)"),
        ("--events", "events.jsonl (EVENTS_JSONL_PATH)"),
        ("--events-offset", "consumer offset file (EVENTS_CONSUMER_OFFSET_PATH)"),
        ("--verdicts", "security verdict log (SECURITY_VERDICT_LOG)"),
        ("--audit-db", "workflow audit SQLite (MARKET_AGENT_AUDIT_DATABASE_PATH)"),
        ("--harness-db", "Harness event store SQLite (MARKET_AGENT_HARNESS_EVENT_STORE_PATH)"),
        ("--checkpoint-db", "graph checkpoint SQLite (WORKFLOW_GRAPH_CHECKPOINT_PATH)"),
        ("--shadow-db", "convergence comparison store (SHADOW_STORE_PATH)"),
        ("--approvals-db", "approval store SQLite (WORKFLOW_APPROVAL_DATABASE_PATH)"),
        ("--ledger-db", "model spend ledger SQLite (LLM_BUDGET_DATABASE_PATH)"),
        ("--capture", "replay capture JSONL (DECISION_REPLAY_CAPTURE_PATH)"),
    ):
        parser.add_argument(flag, type=Path, help=help_text)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    sources = ReplaySources.from_env(
        logs=tuple(args.logs), journal=args.journal, events=args.events, events_offset=args.events_offset,
        verdicts=args.verdicts, audit_db=args.audit_db, harness_db=args.harness_db,
        checkpoint_db=args.checkpoint_db, shadow_db=args.shadow_db, approvals_db=args.approvals_db,
        ledger_db=args.ledger_db, capture=args.capture,
    )
    report = build_report(args.trace_id, sources, rerun=args.rerun, script=args.script,
                          script_case=args.script_case)
    text = (json.dumps(report, indent=2, sort_keys=True, default=str) + "\n" if args.format == "json"
            else render_markdown(report))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if not report["found"]:
        return 2
    rerun = report.get("rerun")
    if rerun is not None:
        if not rerun.get("ran"):
            return 2
        if rerun.get("matches") is False:
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
