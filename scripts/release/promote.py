#!/usr/bin/env python3
"""Promote releases through the stages and roll back by configuration version (ENG-09).

    python scripts/release/promote.py promote 0.2.0 --to staging --by alice
    python scripts/release/promote.py ran 0.2.0 --stage staging --hours 336 --by alice [--evidence run.json]
    python scripts/release/promote.py promote 0.2.0 --to production --by alice --scorecard scorecard.json \\
        --scorecard-sha256 <sha256 of scorecard.json>
    python scripts/release/promote.py rollback 0.1.0 --stage production --pointer /var/lib/agent-trader/config-version.json \\
        --by alice --reason "alert X" [--preset shadow] [--pid 1234 --pid 1250] [--process trader]
    python scripts/release/promote.py verify
    python scripts/release/promote.py status

``promote`` appends a record to deploy/promotions.jsonl and pins the stage in
deploy/stages/stages.json (commit both). Production needs a staging promotion,
a staging run of at least the stage's minimum hours, the dry-run exit-gate
scorecard (schema exit-gate-scorecard-v1, verdict PASS, referenced by its
SHA-256) and a signed record (RELEASE_PROMOTION_KEY_FILE).

``rollback`` checks the target release on this host first (the same checks
the running processes make: tighter-only risk limits unless the target policy
release has a second approver, and in production a signed production
promotion, or an earlier production rollback, of that release), then writes
the configuration-version pointer, sends SIGHUP to each ``--pid``, waits for
``--process`` to report the release *applied* (not merely staged) and records
the rollback. Without ``--pid`` the processes pick the pointer up on their next
periodic check (MARKET_AGENT_CONFIG_VERSION_CHECK_SECONDS, default 30 s). See
docs/release-process.md.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_agent.backend import config_version as cv  # noqa: E402
from market_agent.backend import release_manifest as manifests  # noqa: E402
from market_agent.backend import release_promotion as promotion  # noqa: E402


def _key() -> bytes | None:
    return promotion.key_from_env()


def cmd_promote(args: argparse.Namespace) -> int:
    entry = promotion.promote(args.version, args.to, by=args.by, root=args.root, scorecard=args.scorecard,
                              note=args.note or "", key=_key(), scorecard_sha256=args.scorecard_sha256)
    print(f"promoted {args.version} to {args.to} (record {entry['seq']}, config {entry['config_version']}); "
          "commit deploy/promotions.jsonl and deploy/stages/stages.json")
    return 0


def cmd_ran(args: argparse.Namespace) -> int:
    entry = promotion.record_run(args.version, args.stage, hours=args.hours, by=args.by, root=args.root,
                                 note=args.note or "", evidence=args.evidence, key=_key())
    print(f"recorded {args.hours:g} h of {args.version} in {args.stage} (record {entry['seq']})")
    return 0


def cmd_rollback(args: argparse.Namespace) -> int:
    pointer_path = Path(args.pointer)
    env = dict(os.environ)
    releases = args.releases_dir or os.environ.get("MARKET_AGENT_RELEASES_DIR") or args.root / "deploy" / "releases"
    resolver = cv.ReleaseResolver(releases_dir=Path(releases))
    current = cv.read_pointer(pointer_path)
    current_preset = (current.policy_preset if current and current.policy_preset
                      else str(env.get("SECURITY_POLICY_PRESET", "") or "dev"))
    preset = (args.preset or current_preset).lower()
    target = resolver.resolve(args.version, preset, env)
    resolver.check_risk_direction(current_preset.lower(), target)
    stages = promotion.load_stages(args.root)
    if args.stage not in stages:
        raise promotion.PromotionError(f"unknown stage {args.stage!r}")
    key = _key()
    if args.stage == promotion.PRODUCTION_STAGE or cv.production_stage(env):
        # M5: the pointer is not a way around staged promotion.
        if key is None:
            raise promotion.PromotionError("a production rollback needs RELEASE_PROMOTION_KEY_FILE (it verifies the "
                                           "promotion history and signs the rollback record)")
        problem = promotion.production_admission_problem(
            args.version, target.config_version, promotions=args.root / promotion.PROMOTIONS_FILE, key=key)
        if problem:
            raise cv.ConfigVersionError(problem)
    set_at = time.time()
    cv.write_pointer(pointer_path, cv.Pointer(release=args.version, policy_preset=args.preset, set_at=set_at,
                                              set_by=args.by, reason=args.reason))
    for pid in args.pid or ():
        os.kill(pid, signal.SIGHUP)
    switch_seconds = None
    if args.process:
        # Time to *applied* (the process switched at its boundary and rebuilt), never to staged.
        deadline = set_at + cv.ROLLBACK_TARGET_SECONDS
        while time.time() < deadline:
            status = cv.read_status(pointer_path, args.process)
            switch_seconds = cv.applied_seconds(status, args.version, set_at)
            rejected = cv.rejected_reason(status, args.version, set_at)
            if switch_seconds is not None or rejected:
                break
            time.sleep(0.5)
        if rejected:
            print(f"rollback: {args.process} rejected {args.version}: {rejected}", file=sys.stderr)
        elif switch_seconds is None:
            print(f"rollback: {args.process} did not apply {args.version} within 300 s", file=sys.stderr)
    promotion.record_rollback(args.version, args.stage, by=args.by, reason=args.reason,
                              switch_seconds=switch_seconds, root=args.root, key=key,
                              releases_dir=Path(releases))
    print(json.dumps({"release": args.version, "config_version": target.config_version, "preset": preset,
                      "switch_seconds": switch_seconds}))
    return 0 if (switch_seconds is not None or not args.process) else 1


def cmd_verify(args: argparse.Namespace) -> int:
    entries = promotion.read_entries(args.root / promotion.PROMOTIONS_FILE)
    problems = promotion.verify_chain(entries, _key())
    for problem in problems:
        print(f"promotions: {problem}", file=sys.stderr)
    if not problems:
        print(f"promotions ok: {len(entries)} record(s)")
    return 1 if problems else 0


def cmd_status(args: argparse.Namespace) -> int:
    for stage in promotion.load_stages(args.root).values():
        print(f"{stage.name:12} network={stage.network:8} preset={stage.policy_preset:8} release={stage.release}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("promote")
    p.add_argument("version")
    p.add_argument("--to", required=True)
    p.add_argument("--by", required=True)
    p.add_argument("--scorecard", type=Path)
    p.add_argument("--scorecard-sha256", help="SHA-256 of --scorecard as signed off (required where a scorecard is)")
    p.add_argument("--note")
    p.set_defaults(func=cmd_promote)
    r = sub.add_parser("ran")
    r.add_argument("version")
    r.add_argument("--stage", required=True)
    r.add_argument("--hours", type=float, required=True)
    r.add_argument("--by", required=True)
    r.add_argument("--evidence", type=Path)
    r.add_argument("--note")
    r.set_defaults(func=cmd_ran)
    b = sub.add_parser("rollback")
    b.add_argument("version")
    b.add_argument("--stage", required=True)
    b.add_argument("--pointer", required=True)
    b.add_argument("--by", required=True)
    b.add_argument("--reason", required=True)
    b.add_argument("--preset")
    b.add_argument("--releases-dir", type=Path, help="release store (default: MARKET_AGENT_RELEASES_DIR or deploy/releases)")
    b.add_argument("--pid", type=int, action="append")
    b.add_argument("--process", help="wait for this process's status file (e.g. trader) and report the switch time")
    b.set_defaults(func=cmd_rollback)
    sub.add_parser("verify").set_defaults(func=cmd_verify)
    sub.add_parser("status").set_defaults(func=cmd_status)
    args = parser.parse_args(argv)
    args.root = args.root.resolve()
    try:
        return int(args.func(args))
    except (promotion.PromotionError, cv.ConfigVersionError, manifests.ReleaseError, OSError) as error:
        print(f"promote: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
