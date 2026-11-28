#!/usr/bin/env python3
"""Threat-model coverage (blueprint 6.6 "threat-model coverage", SEC-16).

    python scripts/security/threat_coverage.py                       # existence only
    python scripts/security/threat_coverage.py --junit a.xml --junit b.xml --min 100
    python scripts/security/threat_coverage.py --json coverage.json

A threat in security/threat-model.yaml is **covered** only when

* it names at least one control, and every control is defined in the
  ``controls`` catalog with every ``implemented_by`` path present;
* it names at least one test, and every test exists:
  ``pytest:<file>[::<Class>][::<function>]`` (file present, class/function
  defined) or ``redteam:<suite>`` (a suite or dataset id in an evals manifest,
  or a family in security/redteam/families.yaml);
* when JUnit XML is given (CI, after the tests ran): every listed test ran and
  passed. A pytest file id needs at least one passing case from that file and
  no failing, erroring or skipped one; a function id needs every matching
  case (parametrizations included) to pass; a red-team id needs a passing
  test suite of that name with at least one case.

The model is also checked for structure: unique ids, a STRIDE category, an
owner, a ``reviewed`` date, and no catch-all ``*`` surface selector (that
would make the unmodeled-surface check in surface.py meaningless).
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import xml.etree.ElementTree as ET  # parses our own pytest/evaluation reports, not untrusted input
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[2]
THREAT_MODEL_PATH = ROOT / "security" / "threat-model.yaml"
STRIDE = ("spoofing", "tampering", "repudiation", "information_disclosure", "denial_of_service", "elevation_of_privilege")
REVIEW_MAX_AGE_DAYS = 90


@dataclass
class TestOutcome:
    passed: int = 0
    failed: int = 0
    skipped: int = 0


@dataclass
class JunitIndex:
    """Outcomes per (classname, name) and per test-suite name."""

    cases: Dict[Tuple[str, str], TestOutcome] = field(default_factory=dict)
    suites: Dict[str, TestOutcome] = field(default_factory=dict)

    def add(self, path: Path) -> None:
        root = ET.parse(path).getroot()  # noqa: S314 - local report written by our own CI step
        for suite in root.iter("testsuite"):
            suite_outcome = self.suites.setdefault(str(suite.get("name", "")), TestOutcome())
            for case in suite.iter("testcase"):
                key = (str(case.get("classname", "")), str(case.get("name", "")))
                outcome = self.cases.setdefault(key, TestOutcome())
                if case.find("failure") is not None or case.find("error") is not None:
                    outcome.failed += 1
                    suite_outcome.failed += 1
                elif case.find("skipped") is not None:
                    outcome.skipped += 1
                    suite_outcome.skipped += 1
                else:
                    outcome.passed += 1
                    suite_outcome.passed += 1


# --------------------------------------------------------------------------- existence


def _defined_names(path: Path) -> Set[str]:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return set()
    names: Set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.ClassDef):
            names.add(node.name)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.add(f"{node.name}::{item.name}")
    return names


def _redteam_ids(root: Path) -> Set[str]:
    ids: Set[str] = set()
    for manifest in list((root / "evals").rglob("manifest.json")) + list((root / "evals").rglob("*.manifest.json")):
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for key in ("suite", "dataset_id"):
            if isinstance(data.get(key), str):
                ids.add(data[key])
    families = root / "security" / "redteam" / "families.yaml"
    if families.exists():
        try:
            data = yaml.safe_load(families.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError:
            data = {}
        for item in data.get("families") or []:
            if isinstance(item, Mapping) and item.get("id"):
                ids.add(str(item["id"]))
    return ids


def parse_test_id(test_id: str) -> Tuple[str, str, str]:
    """``("pytest", file, node)`` or ``("redteam", suite, "")``."""
    kind, _, rest = str(test_id).partition(":")
    if kind == "pytest":
        file_part, _, node = rest.partition("::")
        return kind, file_part, node
    return kind, rest, ""


def test_exists(test_id: str, root: Path, redteam_ids: Set[str]) -> Optional[str]:
    """None when the test exists, else why not."""
    kind, target, node = parse_test_id(test_id)
    if kind == "pytest":
        path = root / target
        if not path.is_file():
            return f"{test_id}: file {target} does not exist"
        if node and node.split("[", 1)[0] not in _defined_names(path):
            return f"{test_id}: {node} is not defined in {target}"
        return None
    if kind == "redteam":
        return None if target in redteam_ids else f"{test_id}: no red-team suite or family {target!r}"
    return f"{test_id}: unknown test kind {kind!r} (use pytest: or redteam:)"


def _module_of(file_part: str) -> str:
    return file_part[:-3].replace("/", ".") if file_part.endswith(".py") else file_part.replace("/", ".")


def test_passed(test_id: str, junit: JunitIndex) -> Optional[str]:
    """None when the test ran and passed in the given reports, else why not."""
    kind, target, node = parse_test_id(test_id)
    if kind == "redteam":
        outcome = junit.suites.get(target)
        if outcome is None or outcome.passed == 0:
            return f"{test_id}: did not run"
        if outcome.failed:
            return f"{test_id}: {outcome.failed} case(s) failed"
        return None
    module = _module_of(target)
    class_name, _, function = node.rpartition("::") if "::" in node else ("", "", node)
    total = TestOutcome()
    for (classname, name), outcome in junit.cases.items():
        expected_class = f"{module}.{class_name}" if class_name else module
        if classname != expected_class and not (not node and classname.startswith(module + ".")):
            continue
        base = name.split("[", 1)[0]
        if function and base != function:
            continue
        total.passed += outcome.passed
        total.failed += outcome.failed
        total.skipped += outcome.skipped
    if total.passed == 0:
        return f"{test_id}: did not run"
    if total.failed or total.skipped:
        return f"{test_id}: {total.failed} failed, {total.skipped} skipped"
    return None


# --------------------------------------------------------------------------- model


@dataclass
class ThreatResult:
    threat_id: str
    title: str
    stride: str
    covered: bool
    problems: List[str]
    gaps: List[str]
    review_overdue: bool


def load_model(path: Path) -> Dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"{path} must hold a mapping")
    return data


def structure_problems(model: Mapping[str, Any]) -> List[str]:
    problems: List[str] = []
    seen: Set[str] = set()
    for threat in model.get("threats") or []:
        threat_id = str(threat.get("id", ""))
        if not threat_id or threat_id in seen:
            problems.append(f"threat id {threat_id!r} is missing or duplicated")
        seen.add(threat_id)
        if threat.get("stride") not in STRIDE:
            problems.append(f"{threat_id}: stride must be one of {', '.join(STRIDE)}")
        for key in ("title", "owner", "reviewed"):
            if not threat.get(key):
                problems.append(f"{threat_id}: missing {key}")
        for selector in threat.get("surfaces") or []:
            if str(selector).strip() in {"*", "*:*"}:
                problems.append(f"{threat_id}: catch-all surface selector {selector!r} is not allowed")
        if not threat.get("surfaces"):
            problems.append(f"{threat_id}: names no surfaces")
    stride_seen = {threat.get("stride") for threat in model.get("threats") or []}
    for category in STRIDE:
        if category not in stride_seen:
            problems.append(f"no threat in STRIDE category {category}")
    return problems


def _as_date(value: Any) -> Optional[date]:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def evaluate(
    model: Mapping[str, Any], *, root: Path = ROOT, junit: Optional[JunitIndex] = None, today: Optional[date] = None
) -> List[ThreatResult]:
    controls = model.get("controls") or {}
    redteam_ids = _redteam_ids(root)
    today = today or date.today()
    results: List[ThreatResult] = []
    for threat in model.get("threats") or []:
        problems: List[str] = []
        control_ids = [str(item) for item in threat.get("controls") or []]
        tests = [str(item) for item in threat.get("tests") or []]
        if not control_ids:
            problems.append("no control")
        for control_id in control_ids:
            control = controls.get(control_id)
            if not isinstance(control, Mapping):
                problems.append(f"control {control_id} is not defined")
                continue
            implemented = control.get("implemented_by") or []
            if not implemented:
                problems.append(f"control {control_id} names no implementation")
            for rel in implemented:
                if not (root / str(rel)).exists():
                    problems.append(f"control {control_id}: {rel} does not exist")
        if not tests:
            problems.append("no test")
        for test_id in tests:
            missing = test_exists(test_id, root, redteam_ids)
            if missing:
                problems.append(missing)
            elif junit is not None:
                failed = test_passed(test_id, junit)
                if failed:
                    problems.append(failed)
        reviewed = _as_date(threat.get("reviewed"))
        overdue = reviewed is None or (today - reviewed).days > REVIEW_MAX_AGE_DAYS
        results.append(
            ThreatResult(
                threat_id=str(threat.get("id")), title=str(threat.get("title", "")), stride=str(threat.get("stride", "")),
                covered=not problems, problems=problems, gaps=[str(gap) for gap in threat.get("gaps") or []],
                review_overdue=overdue,
            )
        )
    return results


def coverage_percent(results: Sequence[ThreatResult]) -> float:
    if not results:
        return 0.0
    return 100.0 * sum(1 for result in results if result.covered) / len(results)


def render(results: Sequence[ThreatResult], structure: Sequence[str], with_junit: bool) -> str:
    percent = coverage_percent(results)
    basis = "tests ran and passed" if with_junit else "tests exist (no JUnit given)"
    lines = [
        f"## Threat-model coverage: {percent:.1f}% ({sum(r.covered for r in results)}/{len(results)}; {basis})",
        "",
    ]
    for problem in structure:
        lines.append(f"- model problem: {problem}")
    for result in results:
        mark = "covered" if result.covered else "UNCOVERED"
        overdue = " (review overdue)" if result.review_overdue else ""
        lines.append(f"- {result.threat_id} [{result.stride}] {mark}{overdue}: {result.title}")
        lines += [f"    - {problem}" for problem in result.problems]
        lines += [f"    - known gap: {gap}" for gap in result.gaps]
    return "\n".join(lines)


def pytest_files(model: Mapping[str, Any]) -> List[str]:
    files = {
        parse_test_id(test_id)[1]
        for threat in model.get("threats") or []
        for test_id in threat.get("tests") or []
        if str(test_id).startswith("pytest:")
    }
    return sorted(files)


def expand_globs(patterns: Sequence[str]) -> List[Path]:
    import glob

    return [Path(match) for pattern in patterns for match in sorted(glob.glob(pattern))]


# --------------------------------------------------------------------------- quarterly review


def _git(*args: str) -> str:
    result = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False)
    return result.stdout if result.returncode == 0 else ""


def _lock_elements_at(revision: str) -> Set[str]:
    raw = _git("show", f"{revision}:security/surface.lock.json") if revision else ""
    try:
        return set((json.loads(raw) or {}).get("elements", {}))
    except ValueError:
        return set()


def quarterly_report(model: Mapping[str, Any], results: Sequence[ThreatResult], today: Optional[date] = None) -> str:
    """Body of the prefilled quarterly threat-model review issue (automation design 4.1)."""
    today = today or date.today()
    since = _as_date(model.get("last_quarterly_review")) or date(today.year, 1, 1)
    base = _git("rev-list", "-1", f"--before={since.isoformat()}", "HEAD").strip()
    before, after = _lock_elements_at(base), _lock_elements_at("HEAD")
    added, removed = sorted(after - before), sorted(before - after)
    lines = [
        f"Quarterly threat-model review, prepared {today.isoformat()} from the repository (last review {since.isoformat()}).",
        "",
        "Close only when `security/threat-model.yaml` carries the new `last_quarterly_review` date and every",
        "candidate threat below is accepted (added to the model) or rejected (reason in a comment).",
        "",
        f"### Surface drift since {since.isoformat()} ({len(added)} new, {len(removed)} removed)",
        "",
    ]
    lines += [f"- new: `{item}`" for item in added[:200]] or ["- none"]
    lines += [f"- removed: `{item}`" for item in removed[:200]]
    uncovered = [result for result in results if not result.covered]
    overdue = [result for result in results if result.review_overdue]
    lines += ["", f"### Uncovered threats ({len(uncovered)})", ""]
    lines += [f"- {result.threat_id}: {'; '.join(result.problems)}" for result in uncovered] or ["- none"]
    lines += ["", f"### Threats not reviewed for more than {REVIEW_MAX_AGE_DAYS} days ({len(overdue)})", ""]
    lines += [f"- {result.threat_id}: {result.title}" for result in overdue] or ["- none"]
    lines += ["", "### Known gaps", ""]
    lines += [f"- {result.threat_id}: {gap}" for result in results for gap in result.gaps] or ["- none"]
    log = _git("log", f"--since={since.isoformat()}", "--name-only", "--format=", "--", "security/incidents/")
    incidents = sorted({line for line in log.splitlines() if line.strip() and not line.endswith("TEMPLATE.md")})
    lines += ["", "### Incident reviews merged this quarter", ""]
    lines += [f"- {item}" for item in incidents] or ["- none"]
    releases_path = ROOT / "security" / "policy" / "releases.json"
    try:
        all_releases = json.loads(releases_path.read_text(encoding="utf-8")).get("releases") or []
    except (OSError, ValueError):
        all_releases = []
    releases = [item for item in all_releases if str(item.get("approved_at", "")) >= since.isoformat()]
    lines += ["", "### Policy releases this quarter", ""]
    lines += [
        f"- {item.get('preset')} `{str(item.get('hash'))[:12]}` by {item.get('author')}: {item.get('reason')}"
        for item in releases
    ] or ["- none"]
    lines += [
        "",
        "### Candidate threats",
        "",
        "Draft candidates from the drift above here (model-drafted text is a draft only; never merged automatically).",
        "",
        "### Red-team successes, vulnerability findings and scorecard trends",
        "",
        "Attach the weekly scorecards and red-team reports for the quarter (SEC-10, SEC-19).",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threat-model", type=Path, default=THREAT_MODEL_PATH)
    parser.add_argument("--quarterly-report", type=Path, default=None, help="Write the quarterly review issue body here")
    parser.add_argument("--junit-glob", action="append", default=[], help="Glob of JUnit XML files (repeatable; may match none)")
    parser.add_argument("--list-pytest-files", action="store_true", help="Print the pytest files the model names and exit")
    parser.add_argument("--junit", type=Path, action="append", default=[], help="JUnit XML from the test run (repeatable)")
    parser.add_argument("--min", type=float, default=None, help="Fail below this coverage percentage")
    parser.add_argument("--json", type=Path, default=None, help="Write the result as JSON")
    parser.add_argument("--summary", type=Path, default=None, help="Append the markdown report (GITHUB_STEP_SUMMARY)")
    args = parser.parse_args(argv)
    model = load_model(args.threat_model)
    if args.list_pytest_files:
        print("\n".join(pytest_files(model)))
        return 0
    args.junit = list(args.junit) + expand_globs(args.junit_glob)
    junit: Optional[JunitIndex] = None
    if args.junit:
        junit = JunitIndex()
        for path in args.junit:
            junit.add(path)
    results = evaluate(model, junit=junit)
    structure = structure_problems(model)
    report = render(results, structure, junit is not None)
    print(report)
    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(report + "\n")
    percent = coverage_percent(results)
    if args.quarterly_report is not None:
        args.quarterly_report.write_text(quarterly_report(model, results), encoding="utf-8")
    if args.json is not None:
        args.json.write_text(
            json.dumps(
                {
                    "coverage_percent": round(percent, 2),
                    "threats": [result.__dict__ for result in results],
                    "model_problems": list(structure),
                    "junit": [str(path) for path in args.junit],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    if structure:
        return 1
    if args.min is not None and percent < args.min:
        print(f"coverage {percent:.1f}% is below {args.min:g}%", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
