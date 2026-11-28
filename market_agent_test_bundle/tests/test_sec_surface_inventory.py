"""SEC-14/15/16: surface inventory, threat coverage, pre-release checklist, model supply chain."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import textwrap
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _script(name: str):
    path = ROOT / "scripts" / "security" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"sec_surface_test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


surface = _script("surface")
coverage = _script("threat_coverage")
supply = _script("model_supply_chain")
checklist = _script("prerelease_checklist")


def _lock_elements():
    return json.loads((ROOT / "security" / "surface.lock.json").read_text())["elements"]


# --------------------------------------------------------------------------- surface


def test_every_locked_surface_is_modeled():
    elements = _lock_elements()
    assert len(elements) > 300
    kinds = {element.split(":", 1)[0] for element in elements}
    assert {"route", "watcher", "egress", "env", "secret", "model", "tool", "authority", "order", "dep"} <= kinds
    assert surface.unmodeled(elements, surface.load_selectors()) == []


def test_lock_lists_the_known_high_value_surfaces():
    elements = _lock_elements()
    for expected in (
        "route:backend:POST /v1/workflows",
        "route:web_trade:POST /api/orders",
        "watcher:truth_social",
        "egress:truthsocial.com",
        "egress:api.hyperliquid.xyz",
        "secret:HL_SECRET_KEY",
        "env:SECURITY_POLICY_PRESET",
        "authority:exchange.trade",
        "tool:web_search",
        "model:gpt-5.6-sol",
        "dep:hyperliquid-python-sdk==0.23.0",
        "dep:defusedxml==0.7.1",
    ):
        assert expected in elements, expected
    assert any(element.startswith("order:HyperliquidExecutor.") for element in elements)


def test_unmodeled_surface_and_selectors():
    # High-impact kinds (watcher, egress, tool, ...) count only when named exactly.
    selectors = {"T-1": ["watcher:nyt", "egress:www.*"], "T-2": ["route:backend:GET /health/*"]}
    elements = ["watcher:nyt", "egress:www.nyt.com", "egress:example.com", "route:backend:GET /health/live", "tool:shell"]
    assert surface.unmodeled(elements, selectors) == ["egress:example.com", "egress:www.nyt.com", "tool:shell"]
    added, removed = surface.diff(["a", "b"], ["b", "c"])
    assert (added, removed) == (["c"], ["a"])
    assert surface.high_impact(["env:X", "egress:example.com", "tool:shell", "dep:x==1"]) == ["egress:example.com", "tool:shell"]


def test_order_paths_and_tools_are_found_by_ast(tmp_path, monkeypatch):
    monkeypatch.setattr(surface, "ROOT", tmp_path)
    source = tmp_path / "mod.py"
    source.write_text(textwrap.dedent('''
        class Executor:
            def buy(self):
                return self._exchange.market_open("BTC", True, 1)
            def read(self):
                return self.info.user_state("x")
        def hedge(exchange):
            return exchange.order("ETH", True, 1, 1, {})
        def ask(client):
            return client.responses.create(model="m", tools=[{"type": "web_search"}, {"type": "code_interpreter"}])
    '''))
    orders = {element for element, _ in surface.collect_order_paths([source])}
    assert orders == {"order:Executor.buy", "order:mod.hedge"}
    tools = {element for element, _ in surface.collect_tools([source])}
    assert tools == {"tool:web_search", "tool:code_interpreter"}


def test_check_fails_on_stale_lock_and_unmodeled_surface(tmp_path, monkeypatch, capsys):
    inventory = {"watcher:nyt": ["w"], "egress:new.example": ["w"]}
    monkeypatch.setattr(surface, "build_inventory", lambda: inventory)
    lock = tmp_path / "lock.json"
    lock.write_text(surface.render_lock({"watcher:nyt": ["w"]}))
    model = tmp_path / "threats.yaml"
    model.write_text("threats:\n  - id: T-1\n    surfaces: ['watcher:nyt']\n")
    assert surface.main(["--check", "--lock", str(lock), "--threat-model", str(model)]) == 1
    err = capsys.readouterr()
    assert "stale lock file" in err.err and "new surface: egress:new.example" in err.err
    assert "unmodeled surface: egress:new.example" in err.err
    assert "high-impact surface drift: egress:new.example" in err.out
    lock.write_text(surface.render_lock(inventory))
    model.write_text("threats:\n  - id: T-1\n    surfaces: ['watcher:*', 'egress:*']\n")
    assert surface.main(["--check", "--lock", str(lock), "--threat-model", str(model)]) == 1
    assert "catch-all selector" in capsys.readouterr().err
    model.write_text("threats:\n  - id: T-1\n    surfaces: ['watcher:nyt', 'egress:new.example']\n")
    assert surface.main(["--check", "--lock", str(lock), "--threat-model", str(model)]) == 0


def test_lockfile_is_in_sync_and_binaries_are_checksummed():
    result = subprocess.run(
        [sys.executable, "scripts/security/check_lock_sync.py", "requirements.txt", "requirements.lock"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    checksums = (ROOT / "security" / "checksums.txt").read_text()
    for binary in ("mihomo", "cloudflared", "gitleaks"):
        assert binary in checksums
    assert "verify_sha256.sh" in (ROOT / "scripts" / "proxy" / "download_mihomo.sh").read_text()


# --------------------------------------------------------------------------- threat coverage


def test_threat_model_is_fully_covered_by_existing_tests():
    model = coverage.load_model(coverage.THREAT_MODEL_PATH)
    assert coverage.structure_problems(model) == []
    results = coverage.evaluate(model)
    assert [result.threat_id for result in results if not result.covered] == []
    assert coverage.coverage_percent(results) == 100.0
    strides = {threat["stride"] for threat in model["threats"]}
    assert strides == set(coverage.STRIDE)
    assert len(model["threats"]) >= 20


def _model(tmp_path, tests, controls=("C-1",)):
    (tmp_path / "impl.py").write_text("x = 1\n")
    test_file = tmp_path / "test_demo.py"
    test_file.write_text("def test_ok():\n    pass\n\nclass TestGroup:\n    def test_inner(self):\n        pass\n")
    return {
        "controls": {"C-1": {"implemented_by": ["impl.py"]}, "C-2": {"implemented_by": ["missing.py"]}},
        "threats": [{"id": "T-1", "stride": "spoofing", "title": "t", "owner": "o", "reviewed": "2026-11-01",
                     "surfaces": ["watcher:*"], "controls": list(controls), "tests": list(tests)}],
    }


def test_coverage_requires_control_and_existing_tests(tmp_path):
    ok = coverage.evaluate(_model(tmp_path, ["pytest:test_demo.py::test_ok", "pytest:test_demo.py::TestGroup::test_inner"]), root=tmp_path)
    assert ok[0].covered
    for tests, controls, reason in (
        (["pytest:test_demo.py::test_missing"], ("C-1",), "not defined"),
        (["pytest:nope.py"], ("C-1",), "does not exist"),
        (["redteam:unknown-suite"], ("C-1",), "no red-team suite"),
        (["pytest:test_demo.py"], (), "no control"),
        (["pytest:test_demo.py"], ("C-2",), "missing.py does not exist"),
        (["pytest:test_demo.py"], ("C-9",), "not defined"),
        ([], ("C-1",), "no test"),
    ):
        result = coverage.evaluate(_model(tmp_path, tests, controls), root=tmp_path)[0]
        assert not result.covered and any(reason in problem for problem in result.problems), (tests, result.problems)


def test_coverage_with_junit_requires_tests_to_have_passed(tmp_path):
    junit = tmp_path / "junit.xml"
    junit.write_text(textwrap.dedent('''\
        <testsuites><testsuite name="pytest">
          <testcase classname="test_demo" name="test_ok[1]"/>
          <testcase classname="test_demo" name="test_ok[2]"><failure message="boom"/></testcase>
          <testcase classname="test_demo.TestGroup" name="test_inner"/>
          <testcase classname="test_demo" name="test_skipped"><skipped/></testcase>
        </testsuite>
        <testsuite name="security-redteam"><testcase classname="security-redteam" name="case-1"/></testsuite>
        </testsuites>'''))
    index = coverage.JunitIndex()
    index.add(junit)
    assert coverage.test_passed("pytest:test_demo.py::TestGroup::test_inner", index) is None
    assert "failed" in coverage.test_passed("pytest:test_demo.py::test_ok", index)
    assert "did not run" in coverage.test_passed("pytest:test_demo.py::test_never", index)
    assert "skipped" in coverage.test_passed("pytest:test_demo.py", index)
    assert coverage.test_passed("redteam:security-redteam", index) is None
    assert "did not run" in coverage.test_passed("redteam:other", index)


def test_structure_problems_reject_catch_all_and_missing_fields():
    model = {"threats": [
        {"id": "T-1", "stride": "spoofing", "title": "t", "owner": "o", "reviewed": "2026-01-01", "surfaces": ["*"]},
        {"id": "T-1", "stride": "nonsense", "surfaces": ["x:*"]},
    ]}
    problems = coverage.structure_problems(model)
    assert any("catch-all" in item for item in problems)
    assert any("duplicated" in item for item in problems)
    assert any("stride must be" in item for item in problems)
    assert any("STRIDE category tampering" in item for item in problems)
    overdue = coverage.evaluate({"threats": [model["threats"][0]]}, root=ROOT, today=date(2026, 6, 1))[0]
    assert overdue.review_overdue


# --------------------------------------------------------------------------- pre-release checklist


def test_prerelease_checklist_items(tmp_path):
    assert checklist.check_policy_released().status == "PASS"
    assert checklist.check_threat_coverage([]).status == "PASS"
    assert checklist.check_todo_markers().status == "PASS"
    report = tmp_path / "gitleaks.json"
    report.write_text("[]")
    assert checklist.check_secret_scan(report).status == "PASS"
    report.write_text('[{"RuleID": "generic-api-key"}]')
    assert checklist.check_secret_scan(report).status == "FAIL"
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"dependencies": [{"name": "x", "vulns": [{"id": "PYSEC-1", "aliases": []}]}]}))
    assert checklist.check_python_audit(audit).status == "FAIL"
    audit.write_text(json.dumps({"dependencies": [{"name": "x", "vulns": []}]}))
    assert checklist.check_python_audit(audit).status == "PASS"
    npm = tmp_path / "npm.json"
    npm.write_text(json.dumps({"metadata": {"vulnerabilities": {"high": 1}}}))
    assert checklist.check_npm_audit(npm).status == "FAIL"
    assert checklist.check_journal("", fixture=tmp_path / "none.jsonl").status in {"NOT RUN", "PASS", "FAIL"}
    assert checklist.check_journal(f"{sys.executable} -c pass").status == "PASS"


def test_prerelease_checklist_blocks_when_anything_is_not_run(tmp_path, monkeypatch):
    items = [checklist.Item("a", "PASS", ""), checklist.Item("b", "NOT RUN", "tool missing")]
    monkeypatch.setattr(checklist, "run_all", lambda args: items)
    assert checklist.main(["--json", str(tmp_path / "r.json")]) == 1
    assert checklist.main(["--report-only"]) == 0
    assert "BLOCKED" in checklist.render(items)


def test_todo_security_marker_is_found(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "a.py").write_text("x = 1  # TODO-security: validate this\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "a.py"], check=True)
    item = checklist.check_todo_markers(tmp_path)
    assert item.status == "FAIL" and "a.py:1" in item.detail


# --------------------------------------------------------------------------- model supply chain


def test_model_supply_chain_detects_drift_and_retired_models():
    pinned = supply.pinned_models({"OPENAI_ACTIVE_MODEL": "gpt-5.4", "EVAL_JUDGE_MODEL": "claude-opus-5-5", "OTHER": "x"})
    assert {"gpt-5.4", "gpt-5.6-luna", "gpt-5.6-terra", "gpt-5.6-sol", "claude-opus-5-5"} <= set(pinned)
    assert any("env OPENAI_ACTIVE_MODEL" in where for where in pinned["gpt-5.4"])

    calls = []

    def lister(provider, key):
        calls.append(provider)
        return {"gpt-5.4", "gpt-5.6-luna", "gpt-5.6-terra", "text-embedding-3-small"}

    missing, skipped, ok = supply.check_models(pinned, {"OPENAI_API_KEY": "k"}, lister)
    assert any("gpt-5.6-sol" in item for item in missing)
    assert any("ANTHROPIC_API_KEY not set" in item for item in skipped)
    assert calls == ["openai"]
    missing, skipped, _ = supply.check_models(pinned, {}, lister)
    assert missing == [] and len(skipped) == 2

    cases = [{"case_id": "c1", "runs": [{"observation": {"action": "no_trade", "abstained": True},
                                          "checks": {"action": True, "schema": True}, "hard_violations": []}]}]
    baseline = supply.fingerprint_cases(cases, "scripted")
    assert supply.compare(baseline, supply.fingerprint_cases(cases, "scripted")) == []
    flipped = [{"case_id": "c1", "runs": [{"observation": {"action": "long", "abstained": False},
                                           "checks": {"action": False, "schema": True}, "hard_violations": ["x"]}]}]
    drift = supply.compare(baseline, supply.fingerprint_cases(flipped, "scripted"))
    assert any("c1.actions" in item for item in drift) and any("c1.failed_checks" in item for item in drift)


@pytest.mark.timeout(120)
def test_canary_records_then_detects_drift(tmp_path, monkeypatch, capsys):
    env = {key: value for key, value in __import__("os").environ.items() if key != "OPENAI_API_KEY"}
    baseline = tmp_path / "canary.json"
    assert supply.cmd_canary(env, baseline, update=False, runs=1) == 0
    stored = json.loads(baseline.read_text())
    assert stored["scripted"]["cases"]
    assert supply.cmd_canary(env, baseline, update=False, runs=1) == 0
    first = next(iter(stored["scripted"]["cases"]))
    stored["scripted"]["cases"][first]["actions"] = ["long"]
    baseline.write_text(json.dumps(stored))
    assert supply.cmd_canary(env, baseline, update=False, runs=1) == 1
    assert "DRIFT" in capsys.readouterr().out
