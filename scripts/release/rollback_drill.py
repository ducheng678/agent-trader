#!/usr/bin/env python3
"""Rollback drill: switch the configuration version and measure it (ENG-09, section 12.1).

The target is a configuration rollback in under 5 minutes without a redeploy.

Offline (default; CI and tests). Two releases are built from the working
tree in a temporary store (the second with a different model-policy
snapshot, so the switch is observable), a :class:`ConfigVersionWatcher` runs
in this process exactly as in the backend and the trader: its thread stages
the target, and the drill's main loop applies it at a loop boundary with an
``on_switch`` callback that reloads the switched values
(:func:`config_version.runtime_checks`). The drill moves the pointer to the
new release and back again with SIGHUP, timing each switch from the pointer
write until the status file says ``applied`` (a staged release does not
count)::

    python scripts/release/rollback_drill.py
    python scripts/release/rollback_drill.py --no-signal      # periodic check only (worst case)

Live (on a host). Switch running processes to ``--to`` and back to the
release they ran before, sending SIGHUP to each ``--pid``::

    python scripts/release/rollback_drill.py --live --pointer /var/lib/agent-trader/config-version.json \\
        --to 0.1.0 --process trader --pid "$(systemctl show -p MainPID --value agent-trader-trader)"

Live, the time is likewise measured to ``applied``: the trader applies at its
next loop boundary after rebuilding its guard and engine, so a long model call
in progress is part of the measured time. A ``rejected`` status ends the step
as failed at once.

Exit status 0 only when every switch completed inside the target.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_agent.backend import config_version as cv  # noqa: E402
from market_agent.backend import release_manifest as manifests  # noqa: E402

TARGET_SECONDS = cv.ROLLBACK_TARGET_SECONDS
DRILL_FROM = "0.0.0-drill.a"
DRILL_TO = "0.0.0-drill.b"


LOOP_BOUNDARY_SECONDS = 0.05


def _wait_for(pointer: Path, process: str, release: str, since: float, timeout: float,
              boundary: Any = None) -> float | None:
    """Seconds until ``process`` reported ``release`` *applied*; ``None`` on timeout or rejection.

    ``boundary`` (offline) is called on each turn of the wait, as the trader
    calls ``apply_pending`` between loop iterations.
    """

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if boundary is not None:
            boundary()
        status = cv.read_status(pointer, process)
        seconds = cv.applied_seconds(status, release, since)
        if seconds is not None:
            return seconds
        if cv.rejected_reason(status, release, since):
            return None
        time.sleep(LOOP_BOUNDARY_SECONDS)
    return None


def build_drill_store(store: Path, root: Path = ROOT) -> tuple[str, str]:
    """Two releases from the tree: ``DRILL_FROM`` as is, ``DRILL_TO`` with another model-policy version."""

    try:
        commit = manifests.git_sha(root)
    except manifests.ReleaseError:
        commit = "0" * 40
    first = manifests.build_manifest(root, version=DRILL_FROM, commit=commit)
    manifests.write_release(first, root=root, releases_dir=store)
    policy = json.loads((root / "config" / "model_policy.json").read_text(encoding="utf-8"))
    policy["policy_version"] = str(policy.get("policy_version", "")) + "-drill"
    alternate = store / "model_policy.drill.json"
    alternate.write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    second = dict(first, version=DRILL_TO)
    second["model_policy"] = manifests.model_policy_info(alternate)
    second["model_policy_hash"] = second["model_policy"]["sha256"]
    second["config_version"] = manifests.config_version_of(second["policy"], second["prompt_pins"], second["model_policy"])
    manifests.write_release(second, root=root, releases_dir=store, model_policy_source=alternate)
    return DRILL_FROM, DRILL_TO


def run_offline_drill(*, preset: str = "testnet", interval_seconds: float = 30.0, use_signal: bool = True,
                      workdir: Path | None = None, root: Path = ROOT) -> dict[str, Any]:
    owned = workdir is None
    base = Path(tempfile.mkdtemp(prefix="rollback-drill-")) if owned else Path(workdir)
    previous_handler: Any = None
    try:
        store = base / "releases"
        pointer = base / "config-version.json"
        start_release, new_release = build_drill_store(store, root)
        env = {"MARKET_AGENT_ENVIRONMENT": "test", "SECURITY_POLICY_PRESET": preset, "ENABLE_LIVE_TRADING": "false",
               "HYPERLIQUID_NETWORK": "testnet"}
        watcher = cv.ConfigVersionWatcher(pointer, resolver=cv.ReleaseResolver(releases_dir=store, repo_root=root),
                                          env=env, interval_seconds=interval_seconds, process="drill",
                                          on_switch=lambda target: cv.runtime_checks(target, env,
                                                                                     prompts_root=root / "prompts"))
        cv.write_pointer(pointer, cv.Pointer(release=start_release, set_by="drill", reason="baseline"))
        baseline = watcher.check()
        if not baseline.changed:
            raise SystemExit(f"rollback drill: baseline release not applied: {baseline.error}")
        before = dict(env)
        signalled = False
        if use_signal and threading.current_thread() is threading.main_thread() and hasattr(signal, "SIGHUP"):
            previous_handler = signal.getsignal(signal.SIGHUP)
            signalled = watcher.install_sighup()
        watcher.start()
        steps = []
        try:
            for release, reason in ((new_release, "drill: switch to the new release"),
                                    (start_release, "drill: roll back to the previous release")):
                set_at = time.time()
                cv.write_pointer(pointer, cv.Pointer(release=release, set_at=set_at, set_by="drill", reason=reason))
                if signalled:
                    os.kill(os.getpid(), signal.SIGHUP)
                seconds = _wait_for(pointer, "drill", release, set_at, TARGET_SECONDS, boundary=watcher.apply_pending)
                status = cv.read_status(pointer, "drill") or {}
                steps.append({"release": release, "seconds": seconds, "state": status.get("state"),
                              "measured_to": "applied", "model_policy_path": env.get("MODEL_POLICY_PATH")})
        finally:
            watcher.stop()
        after = dict(env)
        switched = all(step["seconds"] is not None for step in steps)
        worst = max((step["seconds"] for step in steps if step["seconds"] is not None), default=None)
        return {
            "mode": "offline", "measured_to": "applied", "trigger": "sighup" if signalled else "periodic", "steps": steps,
            "worst_seconds": worst, "target_seconds": TARGET_SECONDS,
            "passed": switched and worst is not None and worst < TARGET_SECONDS
            and steps[0]["model_policy_path"] != steps[1]["model_policy_path"] and after == before,
            "restored": after == before,
        }
    finally:
        if previous_handler is not None:
            signal.signal(signal.SIGHUP, previous_handler)
        if owned:
            shutil.rmtree(base, ignore_errors=True)


def run_live_drill(*, pointer: Path, target: str, process: str, pids: list[int], by: str) -> dict[str, Any]:
    previous = cv.read_pointer(pointer)
    if previous is None:
        raise SystemExit("rollback drill: the pointer has no release yet; nothing to return to")
    steps = []
    for release, preset, reason in ((target, None, "rollback drill"),
                                    (previous.release, previous.policy_preset, "rollback drill: restore")):
        set_at = time.time()
        cv.write_pointer(pointer, cv.Pointer(release=release, policy_preset=preset, set_at=set_at, set_by=by,
                                             reason=reason))
        for pid in pids:
            os.kill(pid, signal.SIGHUP)
        steps.append({"release": release, "seconds": _wait_for(pointer, process, release, set_at, TARGET_SECONDS)})
    worst = max((step["seconds"] for step in steps if step["seconds"] is not None), default=None)
    return {"mode": "live", "measured_to": "applied", "process": process, "steps": steps, "worst_seconds": worst,
            "target_seconds": TARGET_SECONDS,
            "passed": all(step["seconds"] is not None for step in steps) and worst is not None and worst < TARGET_SECONDS}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", default="testnet", help="policy preset of the drill process (offline)")
    parser.add_argument("--interval", type=float, default=30.0, help="periodic check interval (offline)")
    parser.add_argument("--no-signal", action="store_true", help="rely on the periodic check only")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--pointer", type=Path)
    parser.add_argument("--to")
    parser.add_argument("--process", default="trader")
    parser.add_argument("--pid", type=int, action="append", default=[])
    parser.add_argument("--by", default="rollback-drill")
    args = parser.parse_args(argv)
    if args.live:
        if args.pointer is None or not args.to:
            parser.error("--live needs --pointer and --to")
        report = run_live_drill(pointer=args.pointer, target=args.to, process=args.process, pids=args.pid, by=args.by)
    else:
        report = run_offline_drill(preset=args.preset, interval_seconds=args.interval, use_signal=not args.no_signal)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
