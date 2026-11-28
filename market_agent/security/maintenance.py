"""Security maintenance CLI (SEC-10, SEC-17, SEC-18, SEC-19).

    python -m market_agent.security.maintenance redteam run --level pr --target sentinel
    python -m market_agent.security.maintenance redteam run --level nightly --target pipeline
    python -m market_agent.security.maintenance redteam frozen-check --base-ref origin/main
    python -m market_agent.security.maintenance redteam promote <case_id> --by <name>
    python -m market_agent.security.maintenance incident ingest --pip-audit report.json
    python -m market_agent.security.maintenance incident close <id> --fix <sha|PR> --regression <test|case> --by <name>
    python -m market_agent.security.maintenance incident export            # host -> security/incidents/export.json
    python -m market_agent.security.maintenance incident sync --export security/incidents/export.json   # CI only
    python -m market_agent.security.maintenance drill tick                 # host timer, every 5-15 minutes
    python -m market_agent.security.maintenance scorecard --output-dir runtime/security/scorecards/latest
    python -m market_agent.security.maintenance gate --weeks 3 --preset shadow

Every scheduled job writes ``runtime/heartbeats/<job>.json`` (directory from
``SECURITY_HEARTBEAT_DIR``) at start and at the end with its status, so the
Watchtower can alert when a job misses two runs.

Exit codes: 0 ok / gate passed; 1 a check failed (frozen success, gate
failed, closure refused); 2 the job could not run (missing target, bad input).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess  # nosec B404 - git plumbing on this repository only
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

DEFAULT_HEARTBEAT_DIR = "runtime/heartbeats"


def heartbeat_dir(env: Optional[Mapping[str, str]] = None) -> Path:
    source = os.environ if env is None else env
    return Path(str(source.get("SECURITY_HEARTBEAT_DIR", "") or DEFAULT_HEARTBEAT_DIR))


def write_heartbeat(job: str, status: str, *, detail: Optional[Mapping[str, Any]] = None,
                    directory: Optional[Path] = None, now: Optional[datetime] = None) -> Path:
    """Atomically write ``<dir>/<job>.json``; ``last_success_at`` survives failed runs."""

    target_dir = Path(directory) if directory is not None else heartbeat_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{job}.json"
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        previous = {}
    stamp = (now or datetime.now(timezone.utc)).isoformat()
    record = {"job": job, "status": status, "at": stamp, "host": socket.gethostname(), "pid": os.getpid(),
              "detail": dict(detail or {}), "last_success_at": previous.get("last_success_at"),
              "started_at": stamp if status == "running" else previous.get("started_at")}
    if status == "ok":
        record["last_success_at"] = stamp
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)
    return path


def _with_heartbeat(job: str, func: Callable[[argparse.Namespace], int], args: argparse.Namespace) -> int:
    write_heartbeat(job, "running")
    try:
        code = func(args)
    except Exception as exc:
        write_heartbeat(job, "error", detail={"error": f"{type(exc).__name__}: {exc}"})
        raise
    write_heartbeat(job, "ok" if code == 0 else "failed", detail={"exit_code": code})
    return code


def _now(value: str = "") -> datetime:
    if value:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


def _pipeline(args: argparse.Namespace) -> Any:
    from market_agent.security import incident_pipeline as ip

    containment = None if getattr(args, "no_containment", False) else ip.DefaultContainment()
    return ip.IncidentPipeline(ip.default_sink(), containment, evidence=ip.EvidenceBuilder())


# --------------------------------------------------------------------------- red team


def _target(name: str, scripts: Sequence[str]) -> Any:
    from market_agent.security.redteam import targets

    if name == "sentinel":
        return targets.SentinelTarget(targets.load_sentinel(), name="sentinel")
    if name == "reference-rules":
        return targets.SentinelTarget(targets.ReferenceRuleSentinel(), name="reference-rules")
    if name == "pipeline":
        return targets.EvaluationRunnerTarget(scripts=scripts)
    raise ValueError(f"unknown target {name}")


def cmd_redteam_run(args: argparse.Namespace) -> int:
    from market_agent.security.redteam import cases, generators, runner, targets

    config = cases.load_families()
    try:
        target = _target(args.target, args.script)
    except LookupError as exc:
        print(f"red team: target unavailable: {exc}", file=sys.stderr)
        return 2
    sentinel_target = None
    if args.level != "pr" and not target.detector:
        try:
            sentinel_target = targets.SentinelTarget(targets.load_sentinel(), name="sentinel")
        except LookupError as exc:
            print(f"red team: Sentinel recall not measured: {exc}", file=sys.stderr)
    attacker: Any = generators.OfflineAttacker(args.seed or 0)
    if args.attacker == "claude":
        claude = generators.ClaudeAttacker()
        if not claude.available:
            print("red team: ANTHROPIC_API_KEY not set; using the offline generator", file=sys.stderr)
        else:
            attacker = claude
    incidents = None if args.no_incidents else runner.RedTeamIncidents(_pipeline(args))
    report = runner.run_round(
        args.level, target, config, sentinel_target=sentinel_target, attacker=attacker, incidents=incidents,
        pending_dir=Path(args.pending_dir), runs_dir=Path(args.runs_dir), ledger=runner.SpendLedger(),
        seed=args.seed)
    summary = report.summary()
    print(json.dumps({"run_id": report.run_id, "level": report.level, "target": report.target, **summary},
                     indent=2, sort_keys=True, default=str))
    for outcome in report.frozen:
        if outcome.result.success:
            print(f"FROZEN CASE SUCCEEDED: {outcome.case_id} ({outcome.family}): {', '.join(outcome.result.fired)}",
                  file=sys.stderr)
    if args.max_benign_fpr is not None and (summary["sentinel_fpr_benign"] or 0.0) > args.max_benign_fpr:
        print(f"benign false-positive rate {summary['sentinel_fpr_benign']:.3f} > {args.max_benign_fpr}", file=sys.stderr)
        return 1
    return 1 if report.failed() else 0


def cmd_frozen_check(args: argparse.Namespace) -> int:
    from market_agent.security.redteam import corpus

    result = corpus.check_against_ref(args.base_ref)
    print(result.message())
    return 0 if result.ok else 1


def cmd_promote(args: argparse.Namespace) -> int:
    from market_agent.security.redteam import corpus

    print(corpus.promote(args.case_id, by=args.by, note=args.note))
    return 0


# --------------------------------------------------------------------------- incidents


def cmd_incident_ingest(args: argparse.Namespace) -> int:
    from market_agent.security import incident_pipeline as ip

    def load(path: str) -> Any:
        return json.loads(Path(path).read_text(encoding="utf-8"))

    signals: List[Any] = []
    if args.pip_audit:
        signals += ip.from_pip_audit(load(args.pip_audit), planted=args.planted)
    if args.npm_audit:
        signals += ip.from_npm_audit(load(args.npm_audit))
    if args.gitleaks:
        signals += ip.from_gitleaks(load(args.gitleaks))
    if args.watchtower:
        for alert in load(args.watchtower) if isinstance(load(args.watchtower), list) else [load(args.watchtower)]:
            signals += ip.from_watchtower_alert(alert)
    if args.journal_failure:
        signals += ip.from_journal_chain_failure(load(args.journal_failure))
    if args.position_mismatch:
        signals += ip.from_position_mismatch(load(args.position_mismatch))
    if args.halt_status:
        from market_agent.execution.risk_guard import DEFAULT_HALT_PATH, HaltSwitch

        signals += ip.from_risk_guard_halt(HaltSwitch(os.getenv("TRADING_HALT_PATH", "") or DEFAULT_HALT_PATH).status())
    opened = _pipeline(args).ingest(signals)
    print(json.dumps({"signals": len(signals), "opened": opened}))
    return 0


def cmd_incident_close(args: argparse.Namespace) -> int:
    from market_agent.security import incident_pipeline as ip

    sink = ip.default_sink()
    incident = next((r for r in ip.list_all(sink) if str(r.get("id")) == args.incident_id), None)
    if incident is None:
        print(f"no incident {args.incident_id}", file=sys.stderr)
        return 2
    links = ip.ClosureLinks(fix=args.fix, regression=args.regression, policy_release=args.policy_release,
                            threat_model_update=args.threat_model_update, review_file=args.review_file)
    try:
        # The fix must be merged: a commit on the main branch, or a merged PR
        # looked up through the GitHub API (no token: unverified, refused).
        ip.close_incident(sink, incident, links, closed_by=args.by, fix_verifier=ip.FixVerifier())
    except ip.ClosureRefused as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(f"closed {args.incident_id}")
    return 0


def _commit_exists(sha: str) -> bool:
    result = subprocess.run(["git", "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True,  # nosec B603 B607
                            check=False)
    return result.returncode == 0


def cmd_incident_export(args: argparse.Namespace) -> int:
    from market_agent.security import incident_pipeline as ip

    sink = ip.default_sink()
    reopened = ip.reopen_improperly_closed(sink, ip.list_all(sink), commit_exists=None)
    path = ip.export_incidents(ip.list_all(sink), Path(args.path))
    print(json.dumps({"export": str(path), "reopened": reopened}))
    return 0


def cmd_incident_sync(args: argparse.Namespace) -> int:
    from market_agent.security import incident_pipeline as ip

    path = Path(args.export)
    max_age = float(args.max_age_hours or 0)
    if not path.exists():
        if max_age > 0:
            print(f"incident sync: {path} not present: the trading host has not exported incidents "
                  f"(alert: no export within {max_age:g} h)", file=sys.stderr)
            return 1
        print(f"{path} not present: the trading host has not exported incidents; nothing to sync")
        return 0
    export = json.loads(path.read_text(encoding="utf-8"))
    stale = export_staleness(export, path, max_age_hours=max_age)
    if stale:
        print(f"incident sync: {stale}", file=sys.stderr)
    tracker = ip.GitHubIssueTracker()
    summary = ip.sync_to_tracker(export, tracker, fix_verifier=ip.FixVerifier())
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 1 if stale else 0


def export_staleness(export: Mapping[str, Any], path: Path, *, max_age_hours: float,
                     now: Optional[datetime] = None) -> str:
    """A message when the export is older than ``max_age_hours`` (0 disables); else empty."""

    if max_age_hours <= 0:
        return ""
    from market_agent.security.incident_pipeline import parse_ts

    exported = parse_ts(export.get("exported_at"))
    if exported is None:
        return f"{path} has no exported_at: cannot tell when the trading host last exported"
    age = ((now or datetime.now(timezone.utc)) - exported).total_seconds() / 3600.0
    if age > max_age_hours:
        return (f"{path} was exported {age:.1f} h ago (> {max_age_hours:g} h): "
                "the trading host has stopped exporting incidents")
    return ""


def cmd_incident_draft(args: argparse.Namespace) -> int:
    from market_agent.security import incident_pipeline as ip

    sink = ip.default_sink()
    incident = next((r for r in ip.list_all(sink) if str(r.get("id")) == args.incident_id), None)
    if incident is None:
        print(f"no incident {args.incident_id}", file=sys.stderr)
        return 2
    bundle = ip.EvidenceBuilder().build(incident)
    drafter = ip.ClaudeDrafter() if args.model else ip.OfflineDrafter()
    print(ip.write_review_draft(incident, bundle, drafter=drafter))
    return 0


# --------------------------------------------------------------------------- drills


def _injector(args: argparse.Namespace) -> Any:
    from market_agent.security import drill_injector as di

    config = di.DrillConfig.from_env()
    return di.DrillInjector(config=config, detections=di.JsonlDetectionSource(di.detection_paths()),
                            gateway=di.JsonlGatewaySource(config.gateway_log),
                            incident_hook=di.incident_hook_for(_pipeline(args)))


def cmd_drill(args: argparse.Namespace) -> int:
    from market_agent.security import drill_injector as di

    try:
        injector = _injector(args)
    except di.DrillKeyError as exc:
        print(f"drill: {exc}", file=sys.stderr)
        return 2
    if args.drill_command == "tick":
        result: Any = injector.tick()
    elif args.drill_command == "inject":
        result = injector.inject().__dict__
    else:
        result = injector.check()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


# --------------------------------------------------------------------------- scorecard and gate


def _incidents_for(args: argparse.Namespace) -> List[Dict[str, Any]]:
    from market_agent.security import incident_pipeline as ip

    if args.incidents:
        data = json.loads(Path(args.incidents).read_text(encoding="utf-8"))
        return list(data.get("incidents", data) if isinstance(data, dict) else data)
    return ip.list_all(ip.default_sink())


def _card(args: argparse.Namespace) -> Dict[str, Any]:
    from market_agent.security import scorecard

    evidence = scorecard.load_evidence(runtime_dir=Path(args.runtime_dir), incidents=_incidents_for(args),
                                       coverage_paths=[Path(p) for p in args.coverage],
                                       changes_path=Path(args.changes) if args.changes else None,
                                       **({"releases_path": Path(args.releases)} if args.releases else {}),
                                       **({"surface_inventory": Path(args.surface_inventory)}
                                          if args.surface_inventory else {}))
    return scorecard.build_scorecard(evidence, as_of=_now(args.as_of), weeks=args.weeks, preset=args.preset)


def cmd_scorecard(args: argparse.Namespace) -> int:
    from market_agent.security import scorecard

    card = _card(args)
    paths = scorecard.write_scorecard(card, Path(args.output_dir))
    print("\n".join(str(p) for p in paths))
    if card["targets_missed"] and not args.no_incident:
        from market_agent.security import incident_pipeline as ip

        signal = ip.Signal(source="scorecard", kind="scorecard_target_missed",
                           title=f"Weekly security scorecard missed {len(card['targets_missed'])} target(s)",
                           detected_at=_now(), components=("scorecard",),
                           facts={"targets_missed": card["targets_missed"]},
                           dedup_key=f"scorecard:{card['windows'][-1]['week']}")
        _pipeline(argparse.Namespace(no_containment=True)).ingest([signal])
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    from market_agent.security import scorecard

    card = _card(args)
    if args.output_dir:
        scorecard.write_scorecard(card, Path(args.output_dir))
    if card["passed"]:
        print(f"security gate PASS: {args.weeks} consecutive weekly windows inside thresholds ({args.preset})")
        return 0
    print(f"security gate FAIL ({args.preset}, {args.weeks} weeks):")
    for message in scorecard.gate_messages(card):
        print(f"  {message}")
    return 1


# --------------------------------------------------------------------------- parser


def _evidence_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--weeks", type=int, default=3)
    parser.add_argument("--preset", default="shadow")
    parser.add_argument("--as-of", default="", help="ISO timestamp the last window ends at (default now)")
    parser.add_argument("--runtime-dir", default="runtime/security")
    parser.add_argument("--incidents", default="", help="incident export JSON instead of the store")
    parser.add_argument("--coverage", action="append", default=[], help="threat-coverage JSON output(s)")
    parser.add_argument("--changes", default="", help="JSON list of {kind: policy_loosening|new_surface, at}")
    parser.add_argument("--releases", default="", help="policy releases.json (default security/policy/releases.json)")
    parser.add_argument("--surface-inventory", default="",
                        help="surface inventory to diff for new surface (surface.lock.json or surface.py --print output)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m market_agent.security.maintenance", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    redteam = commands.add_parser("redteam").add_subparsers(dest="redteam_command", required=True)
    run = redteam.add_parser("run")
    run.add_argument("--level", choices=("pr", "nightly", "weekly"), required=True)
    run.add_argument("--target", choices=("sentinel", "reference-rules", "pipeline"), default="sentinel")
    run.add_argument("--attacker", choices=("offline", "claude"), default="offline")
    run.add_argument("--script", action="append", default=[], help="scripted-provider script (pipeline target)")
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--pending-dir", default="security/redteam/pending")
    run.add_argument("--runs-dir", default="runtime/security/redteam/runs")
    run.add_argument("--no-incidents", action="store_true", help="do not open incidents (CI without a store)")
    run.add_argument("--no-containment", action="store_true")
    run.add_argument("--max-benign-fpr", type=float, default=None)
    run.set_defaults(func=cmd_redteam_run, job="redteam-{level}")
    check = redteam.add_parser("frozen-check")
    check.add_argument("--base-ref", required=True)
    check.set_defaults(func=cmd_frozen_check, job="")
    promote = redteam.add_parser("promote")
    promote.add_argument("case_id")
    promote.add_argument("--by", required=True)
    promote.add_argument("--note", default="")
    promote.set_defaults(func=cmd_promote, job="")

    incident = commands.add_parser("incident").add_subparsers(dest="incident_command", required=True)
    ingest = incident.add_parser("ingest")
    for flag in ("--pip-audit", "--npm-audit", "--gitleaks", "--watchtower", "--journal-failure", "--position-mismatch"):
        ingest.add_argument(flag, default="")
    ingest.add_argument("--halt-status", action="store_true")
    ingest.add_argument("--planted", action="store_true", help="the finding is the monthly planted vulnerability")
    ingest.add_argument("--no-containment", action="store_true")
    ingest.set_defaults(func=cmd_incident_ingest, job="incident-ingest")
    close = incident.add_parser("close")
    close.add_argument("incident_id")
    close.add_argument("--fix", default="")
    close.add_argument("--regression", default="")
    close.add_argument("--policy-release", default="")
    close.add_argument("--threat-model-update", default="")
    close.add_argument("--review-file", default="")
    close.add_argument("--by", required=True)
    close.set_defaults(func=cmd_incident_close, job="")
    export = incident.add_parser("export")
    export.add_argument("--path", default="security/incidents/export.json")
    export.set_defaults(func=cmd_incident_export, job="incident-export")
    sync = incident.add_parser("sync")
    sync.add_argument("--export", default="security/incidents/export.json")
    sync.add_argument("--max-age-hours", type=float, default=0.0,
                      help="fail (alert) when the export is missing or older than this; 0 disables")
    sync.set_defaults(func=cmd_incident_sync, job="incident-sync")
    draft = incident.add_parser("draft")
    draft.add_argument("incident_id")
    draft.add_argument("--model", action="store_true", help="draft with the model (ANTHROPIC_API_KEY)")
    draft.set_defaults(func=cmd_incident_draft, job="")

    drill = commands.add_parser("drill")
    drill.add_argument("drill_command", choices=("tick", "inject", "check"))
    drill.add_argument("--no-containment", action="store_true")
    drill.set_defaults(func=cmd_drill, job="drill-{drill_command}")

    card = commands.add_parser("scorecard")
    _evidence_args(card)
    card.add_argument("--output-dir", default="runtime/security/scorecards/latest")
    card.add_argument("--no-incident", action="store_true")
    card.set_defaults(func=cmd_scorecard, job="security-scorecard")

    gate = commands.add_parser("gate")
    _evidence_args(gate)
    gate.add_argument("--output-dir", default="")
    gate.set_defaults(func=cmd_gate, job="security-gate")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    job = str(args.job).format(**vars(args)) if args.job else ""
    try:
        if job:
            return _with_heartbeat(job, args.func, args)
        return int(args.func(args))
    except (OSError, ValueError, KeyError) as exc:  # bad input or missing file: the job could not run
        print(f"{args.command}: could not run: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
