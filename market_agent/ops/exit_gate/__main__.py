"""Dry-run exit gate CLI (blueprint 12.1). See ``ops/runbooks/exit-gate.md``.

    python -m market_agent.ops.exit_gate check [--since 2026-12-01] [--out DIR] [--json]
    python -m market_agent.ops.exit_gate drill-record --kind halt_flatten --network testnet \\
        --duration-seconds 42 --operator alice --evidence /srv/drills/evidence/halt.log
    python -m market_agent.ops.exit_gate fire-test-alert --alertname ModelBudgetAbove80Percent
    python -m market_agent.ops.exit_gate fire-test-alert --confirm TEST_ID --receipt-code CODE --confirmed-by alice
    python -m market_agent.ops.exit_gate boundary-run

Every command that writes evidence (drill-record, fire-test-alert,
boundary-run) runs as the exit-gate recorder: its own service user, the only
account that can read EXIT_GATE_RECORDER_KEY_FILE, reached through
``sudo -u agent-trader-recorder``. ``check`` verifies with the same key, so it
runs as the recorder too. Operators are the registered people in
ops/operators.json; the recorder authenticates them by the kernel's login uid
(market_agent/ops/invoker_identity.py; never SUDO_USER), or in development
and test by --operator-token-file.

Exit codes: 0 gate PASS / command done; 1 gate FAIL (any FAIL or NO-EVIDENCE);
2 the command could not run (bad input, missing file).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

from market_agent.ops.exit_gate.drills import DEFAULT_DRILLS_DIR, DRILL_KINDS, NETWORKS, OUTCOMES, parse_time


def _time(value: str) -> datetime:
    text = value.strip()
    if len(text) == 10:
        text += "T00:00:00+00:00"
    moment = parse_time(text)
    if moment is None:
        raise argparse.ArgumentTypeError(f"not an ISO date or timestamp with timezone: {value!r}")
    return moment


def _path(value: str) -> Path:
    return Path(value)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m market_agent.ops.exit_gate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    check = commands.add_parser("check", help="evaluate all six dimensions, minimum evidence and the checklist")
    check.add_argument("--since", type=_time, default=None, help="ignore evidence older than this (ISO date or time)")
    check.add_argument("--out", type=_path, default=None,
                       help="write scorecard.json and scorecard.md here (default runtime/exit_gate/scorecards/<time>)")
    check.add_argument("--no-write", action="store_true", help="print only; write no scorecard files")
    check.add_argument("--json", action="store_true", help="print the JSON scorecard instead of markdown")
    check.add_argument("--now", type=_time, default=None, help=argparse.SUPPRESS)
    check.add_argument("--config", type=_path, default=None, help="gate config (default config/exit_gate.json)")
    check.add_argument("--prompt-digest", default=None,
                       help="workflow prompt digest the release report must attest (default: the report's own)")
    check.add_argument("--environment", default=None, help="environment for the report check (default production)")
    for flag, help_text in (
        ("--report-dir", "evaluation report bundles (MARKET_AGENT_PROMPT_GATE_REPORT_DIR or evals/reports)"),
        ("--online-dir", "online evaluation output (MARKET_AGENT_ONLINE_EVAL_DIR)"),
        ("--shadow-store", "convergence comparison store (SHADOW_STORE_PATH)"),
        ("--review-queue", "review queue SQLite (default <online-dir>/review_queue.sqlite3)"),
        ("--drills-dir", "drill records (default runtime/drills)"),
        ("--evidence-dir", "saved boundary runs and replay reports (default runtime/exit_gate/evidence)"),
        ("--approvals-db", "approval store SQLite (WORKFLOW_APPROVAL_DATABASE_PATH)"),
        ("--policy-dir", "security policy directory (default security/policy)"),
        ("--prompts-root", "prompt bundles (default prompts)"),
        ("--model-policy", "model policy (MODEL_POLICY_PATH or config/model_policy.json)"),
        ("--calendar-dir", "event calendar rows (default knowledge/calendar)"),
        ("--security-runtime-dir", "SEC-19 evidence (default runtime/security)"),
        ("--security-incidents", "incident export JSON for SEC-19 instead of the incident store"),
        ("--security-changes", "SEC-19 change list JSON"),
        ("--security-surface-inventory", "SEC-19 surface inventory"),
        ("--operators", "operator registry (default ops/operators.json)"),
    ):
        check.add_argument(flag, type=_path, default=None, help=help_text)
    check.add_argument("--security-coverage", type=_path, action="append", default=None,
                       help="threat-coverage JSON for SEC-19 (repeatable)")

    drill = commands.add_parser("drill-record", help="record a drill an operator ran (never fabricate one)")
    drill.add_argument("--kind", required=True, choices=DRILL_KINDS)
    drill.add_argument("--network", choices=NETWORKS, default="none")
    drill.add_argument("--duration-seconds", type=float, required=True, help="the measured time the drill took")
    drill.add_argument("--operator", required=True, help="who ran the drill (registered operator id)")
    drill.add_argument("--evidence", action="append", required=True,
                       help="log, screenshot or ticket export the drill produced (an existing file, repeatable)")
    drill.add_argument("--outcome", choices=OUTCOMES, default="pass")
    drill.add_argument("--started-at", type=_time, default=None, help="when the drill started (default now - duration)")
    drill.add_argument("--detail", action="append", default=[], metavar="KEY=VALUE",
                       help="kind-specific detail (repeatable); values parse as JSON when they can")
    drill.add_argument("--notes", default="")
    drill.add_argument("--drills-dir", type=_path, default=DEFAULT_DRILLS_DIR)
    _operator_flags(drill)

    alert = commands.add_parser("fire-test-alert", help="push a synthetic alert and record its receipt")
    alert.add_argument("--alertname", default="")
    alert.add_argument("--confirm", default="", metavar="TEST_ID", help="confirm a test alert you received")
    alert.add_argument("--receipt-code", default="", help="the code shown in the notification")
    alert.add_argument("--confirmed-by", default="", help="the registered operator who received the notification")
    alert.add_argument("--pending-dir", type=_path, default=None, help="default runtime/exit_gate/alert_tests")
    alert.add_argument("--drills-dir", type=_path, default=DEFAULT_DRILLS_DIR)
    _operator_flags(alert)

    boundary = commands.add_parser("boundary-run", help="run the hard-limit boundary suite and keep its JUnit")
    boundary.add_argument("--tests", type=_path, default=None)
    boundary.add_argument("--out", type=_path, default=None)
    return parser


def _operator_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--operator-token-file", type=_path, default=None,
                        help="your operator token (development and test only; production uses your login uid)")
    parser.add_argument("--operators", type=_path, default=None, help="operator registry (default ops/operators.json)")


def _recorder(args: argparse.Namespace, operator: str) -> tuple[bytes, str]:
    """The recorder key and the authenticated operator; refuses an operator's own account or key file."""

    from market_agent.ops.exit_gate.drills import recorder_key_path, require_recorder_key
    from market_agent.ops.exit_gate.operators import authenticate_operator, ensure_separate_recorder, load_operators

    key = require_recorder_key()
    registry = load_operators(args.operators)
    ensure_separate_recorder(registry, recorder_key_path() or Path("."))
    return key, authenticate_operator(registry, operator, token_file=args.operator_token_file)


def _details(pairs: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--detail needs KEY=VALUE, got {pair!r}")
        try:
            out[key.strip()] = json.loads(raw)
        except ValueError:
            out[key.strip()] = raw
    for key in ("steps",):
        if isinstance(out.get(key), str):
            out[key] = [part.strip() for part in out[key].split(",") if part.strip()]
    return out


def cmd_check(args: argparse.Namespace) -> int:
    from market_agent.ops.exit_gate.context import GateContext
    from market_agent.ops.exit_gate.report import build_scorecard, default_out_dir, render_markdown, write_scorecard

    overrides = {
        "since": args.since, "config_path": args.config, "prompt_digest": args.prompt_digest,
        "environment": args.environment, "report_dir": args.report_dir, "online_dir": args.online_dir,
        "shadow_store": args.shadow_store, "review_queue": args.review_queue, "drills_dir": args.drills_dir,
        "evidence_dir": args.evidence_dir, "approvals_db": args.approvals_db, "policy_dir": args.policy_dir,
        "prompts_root": args.prompts_root, "model_policy_path": args.model_policy, "calendar_dir": args.calendar_dir,
        "security_runtime_dir": args.security_runtime_dir, "security_incidents": args.security_incidents,
        "security_coverage": args.security_coverage, "security_changes": args.security_changes,
        "security_surface_inventory": args.security_surface_inventory, "operators_path": args.operators,
    }
    ctx = GateContext.from_environment(now=args.now, **overrides)
    card = build_scorecard(ctx)
    out_dir: Optional[Path] = None
    if not args.no_write:
        out_dir = args.out or default_out_dir(ctx.now)
        json_path, md_path = write_scorecard(card, out_dir)
    if args.json:
        sys.stdout.write(json.dumps(card, indent=2, sort_keys=True, default=str) + "\n")
    else:
        sys.stdout.write(render_markdown(card, base=out_dir))
    if out_dir is not None:
        print(f"scorecard: {json_path} {md_path}", file=sys.stderr)
    print(f"exit gate {card['verdict']} (evidence {card['evidence_verdict']})", file=sys.stderr)
    return 0 if card["verdict"] == "PASS" else 1


def cmd_drill_record(args: argparse.Namespace) -> int:
    from market_agent.ops.exit_gate.drills import build_record, write_drill_record

    if args.kind == "alert_fired":
        raise ValueError("alert_fired records are written only by fire-test-alert --confirm (after a receipt)")
    key, operator = _recorder(args, args.operator)
    record = build_record(kind=args.kind, network=args.network, duration_seconds=args.duration_seconds,
                          operator=operator, evidence=args.evidence, outcome=args.outcome,
                          started_at=args.started_at, details=_details(args.detail), notes=args.notes)
    path = write_drill_record(record, args.drills_dir, key=key)
    print(json.dumps({"written": str(path), "drill_id": record["drill_id"], "kind": record["kind"]}))
    return 0


def cmd_fire_test_alert(args: argparse.Namespace) -> int:
    from market_agent.ops.exit_gate import alerts
    from market_agent.ops.exit_gate.context import REPOSITORY_ROOT

    from market_agent.ops.exit_gate.drills import require_recorder_key

    pending = args.pending_dir or alerts.DEFAULT_PENDING_DIR
    if args.confirm:
        key, operator = _recorder(args, args.confirmed_by)
        path = alerts.confirm(args.confirm, receipt_code=args.receipt_code, confirmed_by=operator, key=key,
                              pending_dir=pending, drills_dir=args.drills_dir)
        print(json.dumps({"recorded": str(path), "test_id": args.confirm}))
        return 0
    if not args.alertname:
        raise ValueError("--alertname is required (or --confirm TEST_ID)")
    if args.confirmed_by:
        key, operator = _recorder(args, args.confirmed_by)
    else:
        key, operator = require_recorder_key(), ""
    record, path = alerts.fire(args.alertname, rules_root=REPOSITORY_ROOT, url=alerts.alertmanager_url(),
                               key=key, pending_dir=pending)
    print(json.dumps({"pushed": args.alertname, "test_id": record["test_id"], "pending": str(path),
                      "next": f"when the notification arrives: --confirm {record['test_id']} --receipt-code "
                              "<code from the notification> --confirmed-by <your name>"}))
    if args.confirmed_by:
        if not sys.stdin.isatty():
            raise ValueError("--confirmed-by on the push needs a terminal to type the receipt code")
        code = input("Receipt code from the notification: ")
        drill = alerts.confirm(record["test_id"], receipt_code=code, confirmed_by=operator, key=key,
                               pending_dir=pending, drills_dir=args.drills_dir)
        print(json.dumps({"recorded": str(drill), "test_id": record["test_id"]}))
    return 0


def cmd_boundary_run(args: argparse.Namespace) -> int:
    from market_agent.ops.exit_gate import boundary
    from market_agent.ops.exit_gate.drills import require_recorder_key

    code, record, path = boundary.run_boundary_suite(key=require_recorder_key(),
                                                     tests=args.tests or boundary.DEFAULT_SUITE,
                                                     out_dir=args.out or boundary.DEFAULT_OUT)
    print(json.dumps({"record": str(path), "exit_code": code, "summary": record["summary"]}))
    return 0 if code == 0 else 1


COMMANDS = {"check": cmd_check, "drill-record": cmd_drill_record, "fire-test-alert": cmd_fire_test_alert,
            "boundary-run": cmd_boundary_run}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    from market_agent.ops.exit_gate.alerts import AlertTestError

    try:
        return COMMANDS[args.command](args)
    except (OSError, ValueError, KeyError, AlertTestError) as error:
        print(f"{args.command}: could not run: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
