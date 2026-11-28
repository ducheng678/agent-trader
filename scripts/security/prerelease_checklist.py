#!/usr/bin/env python3
"""Pre-release security checklist as code (blueprint SEC-14).

    python scripts/security/prerelease_checklist.py [--junit pytest.xml --junit eval.xml]
        [--gitleaks-report report.json] [--pip-audit-report audit.json] [--npm-audit-report npm.json]
        [--json result.json] [--summary FILE] [--report-only]

Every item must PASS for a release. An item that cannot be checked here (a
tool or a report is missing) is NOT RUN, which also blocks the release:
nothing is assumed clean.

1. secret-scan    gitleaks finds nothing (a ``--gitleaks-report`` JSON from an
                  earlier step, or ``gitleaks`` on PATH scanning the history)
2. python-audit   pip-audit on requirements.lock finds nothing outside
                  security/accepted-risks.yaml (report or ``pip-audit`` on PATH)
3. npm-audit      no high or critical npm advisory (report or ``npm`` on PATH)
4. accepted-risks no accepted risk is past its expiry
5. threat-coverage  100% (with ``--junit``: every listed test ran and passed)
6. policy-released  every preset's policy hash is in releases.json
7. journal-verify   the order journal verifier passes on the committed fixture
                    ``security/fixtures/journal/orders.jsonl`` (``python -m
                    market_agent.execution journal verify --require-anchor
                    --against security/fixtures/journal/offsite``)
8. todo-security    no TODO-security / FIXME(security) marker in tracked files

``--report-only`` prints the result and exits 0 (pull requests); the release
gate runs without it.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

JOURNAL_MODULE = "market_agent.execution.order_journal"
JOURNAL_CLI = "market_agent.execution"
JOURNAL_FIXTURE = ROOT / "security" / "fixtures" / "journal" / "orders.jsonl"
TODO_MARKER = re.compile(r"\b(?:TODO|FIXME|XXX)[-_(: ]{0,2}SECURITY\b", re.IGNORECASE)
TODO_EXEMPT = {"scripts/security/prerelease_checklist.py", "market_agent_test_bundle/tests/test_sec_surface_inventory.py"}


@dataclass
class Item:
    name: str
    status: str  # PASS | FAIL | NOT RUN
    detail: str


def _run(command: Sequence[str], cwd: Path = ROOT) -> subprocess.CompletedProcess:
    return subprocess.run(list(command), cwd=str(cwd), capture_output=True, text=True, check=False)


def _load_script(name: str):
    path = ROOT / "scripts" / "security" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"prerelease_{name}", path)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------------- checks


def check_secret_scan(report: Optional[Path]) -> Item:
    if report is not None:
        try:
            findings = json.loads(report.read_text(encoding="utf-8") or "[]")
        except (OSError, ValueError) as exc:
            return Item("secret-scan", "NOT RUN", f"cannot read {report}: {exc}")
        count = len(findings) if isinstance(findings, list) else -1
        return Item("secret-scan", "PASS" if count == 0 else "FAIL", f"{max(count, 0)} finding(s) in {report.name}")
    if shutil.which("gitleaks") is None:
        return Item("secret-scan", "NOT RUN", "gitleaks not on PATH and no --gitleaks-report given")
    result = _run(["gitleaks", "git", "--config", ".github/gitleaks.toml", "--redact", "--no-banner", "."])
    return Item("secret-scan", "PASS" if result.returncode == 0 else "FAIL", (result.stdout + result.stderr).strip()[-300:])


def _accepted_pip_ids() -> List[str]:
    result = _run([sys.executable, "scripts/security/check_accepted_risks.py", "--pip-audit-ignore-args"])
    return re.findall(r"--ignore-vuln\s+(\S+)", result.stdout)


def check_python_audit(report: Optional[Path]) -> Item:
    accepted = set(_accepted_pip_ids())
    if report is not None:
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return Item("python-audit", "NOT RUN", f"cannot read {report}: {exc}")
        open_ids = sorted(
            {
                vuln.get("id")
                for dep in (data.get("dependencies", []) if isinstance(data, dict) else [])
                for vuln in dep.get("vulns", [])
                if vuln.get("id") not in accepted and not set(vuln.get("aliases", [])) & accepted
            }
        )
        return Item("python-audit", "FAIL" if open_ids else "PASS", ", ".join(open_ids) or "no unaccepted vulnerability")
    if shutil.which("pip-audit") is None:
        return Item("python-audit", "NOT RUN", "pip-audit not on PATH and no --pip-audit-report given")
    command = ["pip-audit", "--strict", "--disable-pip", "--require-hashes", "--progress-spinner", "off", "-r", "requirements.lock"]
    for vuln_id in sorted(accepted):
        command += ["--ignore-vuln", vuln_id]
    result = _run(command)
    return Item("python-audit", "PASS" if result.returncode == 0 else "FAIL", (result.stdout + result.stderr).strip()[-300:])


def check_npm_audit(report: Optional[Path]) -> Item:
    frontend = ROOT / "web_trade" / "frontend"
    if report is not None:
        try:
            data = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return Item("npm-audit", "NOT RUN", f"cannot read {report}: {exc}")
        counts = (data.get("metadata") or {}).get("vulnerabilities") or {}
        severe = int(counts.get("high", 0) or 0) + int(counts.get("critical", 0) or 0)
        return Item("npm-audit", "FAIL" if severe else "PASS", f"high+critical={severe}")
    if not (frontend / "package-lock.json").exists():
        return Item("npm-audit", "PASS", "no npm lockfile")
    if shutil.which("npm") is None:
        return Item("npm-audit", "NOT RUN", "npm not on PATH and no --npm-audit-report given")
    result = _run(["npm", "audit", "--audit-level=high"], cwd=frontend)
    return Item("npm-audit", "PASS" if result.returncode == 0 else "FAIL", (result.stdout + result.stderr).strip()[-300:])


def check_accepted_risks() -> Item:
    result = _run([sys.executable, "scripts/security/check_accepted_risks.py"])
    return Item("accepted-risks", "PASS" if result.returncode == 0 else "FAIL", (result.stdout + result.stderr).strip()[-300:])


def check_threat_coverage(junit: Sequence[Path]) -> Item:
    coverage = _load_script("threat_coverage")
    model = coverage.load_model(coverage.THREAT_MODEL_PATH)
    index = None
    if junit:
        index = coverage.JunitIndex()
        for path in junit:
            index.add(path)
    results = coverage.evaluate(model, junit=index)
    structure = coverage.structure_problems(model)
    percent = coverage.coverage_percent(results)
    uncovered = [result.threat_id for result in results if not result.covered]
    basis = "ran and passed" if junit else "exist"
    detail = f"{percent:.1f}% (tests {basis})" + (f"; uncovered: {', '.join(uncovered)}" if uncovered else "")
    if structure:
        detail += "; model problems: " + "; ".join(structure)
    return Item("threat-coverage", "PASS" if percent >= 100.0 and not structure else "FAIL", detail)


def check_policy_released() -> Item:
    from market_agent.security import policy as policy_mod

    problems: List[str] = []
    try:
        releases = policy_mod.load_releases()
        problems += policy_mod.release_problems(releases)
        for preset in policy_mod.PRESETS:
            digest = policy_mod.policy_hash(preset, policy_mod.build_policy_data(preset))
            if not any(item.get("preset") == preset and item.get("hash") == digest for item in releases):
                problems.append(f"{preset} {digest[:12]} not released")
    except policy_mod.PolicyError as exc:
        problems.append(str(exc))
    return Item("policy-released", "FAIL" if problems else "PASS", "; ".join(problems) or "every preset hash is released")


def check_journal(command: Optional[str], fixture: Path = JOURNAL_FIXTURE) -> Item:
    """Run the real journal verifier on the committed fixture journal and its off-host copy.

    The fixture is a valid chain with a high-water anchor; it is verified with
    ``--require-anchor --against`` so the anchor and off-host comparison run
    too. A missing fixture is NOT RUN (which blocks the release), never PASS.
    """

    env = None
    if command:
        argv = command.split()
    else:
        if importlib.util.find_spec(JOURNAL_MODULE) is None:
            return Item("journal-verify", "NOT RUN", f"{JOURNAL_MODULE} is not importable")
        if not fixture.exists():
            return Item("journal-verify", "NOT RUN", f"journal fixture {_rel(fixture)} is missing")
        offsite = fixture.parent / "offsite"
        argv = [sys.executable, "-m", JOURNAL_CLI, "journal", "verify", "--require-anchor"]
        if offsite.is_dir():
            argv += ["--against", str(offsite)]
        # The fixture is unsigned: never pick up the host's journal key or paths.
        env = {k: v for k, v in os.environ.items() if not k.startswith("ORDER_JOURNAL_")}
        env.update({"ORDER_JOURNAL_PATH": str(fixture),
                    "ORDER_JOURNAL_ANCHOR_PATH": str(fixture.with_name(fixture.name + ".anchor")),
                    "ORDER_JOURNAL_SHIP_CURSOR_PATH": str(fixture.with_name(fixture.name + ".shipped"))})
    result = subprocess.run(argv, cwd=str(ROOT), capture_output=True, text=True, check=False, env=env)
    detail = (result.stdout + result.stderr).strip()[-300:]
    if result.returncode == 0 and not command:
        try:
            verified = json.loads(result.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return Item("journal-verify", "FAIL", f"verifier printed no result: {detail}")
        if not verified.get("ok") or int(verified.get("entries", 0) or 0) <= 0:
            # A verifier that checked nothing did not pass.
            return Item("journal-verify", "FAIL", f"verifier checked no entries: {detail}")
    return Item("journal-verify", "PASS" if result.returncode == 0 else "FAIL", detail)


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def check_todo_markers(root: Path = ROOT) -> Item:
    output = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], capture_output=True, check=True).stdout.decode()
    hits: List[str] = []
    for rel in (item for item in output.split("\0") if item):
        if rel in TODO_EXEMPT:
            continue
        path = root / rel
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            if TODO_MARKER.search(line):
                hits.append(f"{rel}:{number}")
    return Item("todo-security", "FAIL" if hits else "PASS", ", ".join(hits[:20]) or "no marker")


def run_all(args: argparse.Namespace) -> List[Item]:
    checks: List[Callable[[], Item]] = [
        lambda: check_secret_scan(args.gitleaks_report),
        lambda: check_python_audit(args.pip_audit_report),
        lambda: check_npm_audit(args.npm_audit_report),
        check_accepted_risks,
        lambda: check_threat_coverage(args.junit),
        check_policy_released,
        lambda: check_journal(args.journal_cmd),
        check_todo_markers,
    ]
    items: List[Item] = []
    for check in checks:
        try:
            items.append(check())
        except Exception as exc:  # a crashing check never passes
            items.append(Item(getattr(check, "__name__", "check"), "FAIL", f"{type(exc).__name__}: {exc}"))
    return items


def render(items: Sequence[Item]) -> str:
    ok = all(item.status == "PASS" for item in items)
    lines = [f"## Pre-release security checklist: {'PASS' if ok else 'BLOCKED'}", "", "| Item | Status | Detail |", "|---|---|---|"]
    for item in items:
        detail = item.detail.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {item.name} | {item.status} | {detail} |")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--junit", type=Path, action="append", default=[])
    parser.add_argument("--junit-glob", action="append", default=[], help="Glob of JUnit XML files (may match none)")
    parser.add_argument("--gitleaks-report", type=Path)
    parser.add_argument("--pip-audit-report", type=Path)
    parser.add_argument("--npm-audit-report", type=Path)
    parser.add_argument("--journal-cmd", default="", help="Override the journal verify command")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--summary", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true", help="Always exit 0 (pull requests)")
    mode.add_argument("--gate", action="store_true", help="Exit 1 unless every item passes (the default)")
    args = parser.parse_args(argv)
    import glob

    args.junit = list(args.junit) + [Path(match) for pattern in args.junit_glob for match in sorted(glob.glob(pattern))]
    args.junit = [path for path in args.junit if path.exists()]
    items = run_all(args)
    report = render(items)
    print(report)
    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(report + "\n")
    if args.json is not None:
        args.json.write_text(json.dumps([item.__dict__ for item in items], indent=2), encoding="utf-8")
    if args.report_only:
        return 0
    return 0 if all(item.status == "PASS" for item in items) else 1


if __name__ == "__main__":
    raise SystemExit(main())
