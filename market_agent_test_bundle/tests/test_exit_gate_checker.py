"""The dry-run exit-gate checker (blueprint 12.1): no evidence fails, complete evidence passes, one gap fails."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from market_agent.ops.exit_gate.__main__ import main
from market_agent.ops.exit_gate.acceptance import alert_names, live_policy_hash
from market_agent.ops.exit_gate.context import REPOSITORY_ROOT, GateContext
from market_agent.ops.exit_gate.drills import ALERT_RECORDER, build_record, sign_record, write_drill_record
from market_agent.ops.exit_gate.stats import upper_bound

NOW = datetime(2027, 3, 1, 12, 0, tzinfo=timezone.utc)
WINDOW_START = NOW - timedelta(days=30)
REPORT_KEY = "k" * 40
BOUNDARY_SUITE = REPOSITORY_ROOT / "market_agent_test_bundle" / "tests" / "test_exit_gate_boundaries.py"
RECORDER_KEY = b"r" * 48
LEDGER_ENV = ("LLM_BUDGET_BACKEND", "LLM_BUDGET_DATABASE_PATH", "LLM_DAILY_BUDGET_USD", "LLM_TENANT_DAILY_BUDGET_USD",
              "LLM_TENANT_DAILY_BUDGETS", "LLM_GLOBAL_MONTHLY_BUDGET_USD", "LLM_REQUEST_BUDGET_USD",
              "LLM_LIVE_RESERVED_USD", "WORKFLOW_APPROVAL_DATABASE_PATH", "MARKET_AGENT_EVAL_REPORT_KEY",
              "MARKET_AGENT_PROMPT_GATE_REPORT_DIR", "MARKET_AGENT_ONLINE_EVAL_DIR", "SHADOW_STORE_PATH",
              "EXIT_GATE_RECORDER_KEY_FILE")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in LEDGER_ENV:
        monkeypatch.delenv(name, raising=False)
    from market_agent.ops import budget_ledger

    budget_ledger.set_default_budget()
    yield
    budget_ledger.set_default_budget()


class Evidence:
    """A complete synthetic evidence set under ``root``; ``argv`` points the checker at it."""

    def __init__(self, root: Path, monkeypatch) -> None:
        self.root = root
        self.monkeypatch = monkeypatch
        self.policy_dir = root / "security" / "policy"
        shutil.copytree(REPOSITORY_ROOT / "security" / "policy", self.policy_dir)
        for name in ("reports", "online", "drills", "evidence", "sec", "calendar", "cards"):
            (root / name).mkdir(parents=True, exist_ok=True)
        self.incidents = root / "incidents.json"
        self.incidents.write_text("[]", encoding="utf-8")
        # The recorder's key (owner-only) and a registry of the operators the drills name.
        key_file = root / "recorder.key"
        key_file.write_bytes(RECORDER_KEY)
        key_file.chmod(0o600)
        monkeypatch.setenv("EXIT_GATE_RECORDER_KEY_FILE", str(key_file))
        self.operators = root / "operators.json"
        self.operators.write_text(json.dumps({"schema_version": "ops-operator-registry-v1", "operators": [
            {"operator_id": "alice", "name": "Alice", "github": "alice", "os_users": ["alice"]},
            {"operator_id": "bob", "name": "Bob", "github": "bob", "os_users": ["bob"]}]}), encoding="utf-8")
        self.evidence_file = root / "evidence" / "ticket-1.log"
        self.evidence_file.write_text("drill log\n", encoding="utf-8")

    def argv(self, out: str = "card") -> list[str]:
        r = self.root
        return ["check", "--now", NOW.isoformat(), "--out", str(r / "cards" / out), "--report-dir", str(r / "reports"),
                "--online-dir", str(r / "online"), "--shadow-store", str(r / "shadow.sqlite3"),
                "--drills-dir", str(r / "drills"), "--evidence-dir", str(r / "evidence"),
                "--approvals-db", str(r / "approvals.sqlite3"), "--policy-dir", str(self.policy_dir),
                "--calendar-dir", str(r / "calendar"), "--security-runtime-dir", str(r / "sec"),
                "--security-incidents", str(self.incidents), "--operators", str(self.operators)]

    def card(self, out: str = "card") -> dict:
        return json.loads((self.root / "cards" / out / "scorecard.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ builders

    def shadow(self, decisions: int = 400, failures: int = 30) -> None:
        from market_agent.convergence.store import ComparisonStore

        store = ComparisonStore(self.root / "shadow.sqlite3")
        step = (NOW - WINDOW_START).total_seconds() / decisions
        self.workflows: list[tuple[str, bool, bool]] = []
        for index in range(decisions):
            created = WINDOW_START.timestamp() + index * step
            failed = index < failures
            trade = not failed and index % 20 != 0
            governed = {"action": ["long", "short"][index % 2] if trade else "no_trade", "confidence": 0.7}
            workflow = f"wf-{index:04d}"
            store.record(workflow_id=workflow, trace_id=f"tr-{index:04d}", reason="event", symbol="BTC",
                         decision_source="shadow", governed_status="failed" if failed else "completed",
                         legacy={"action": "long"}, governed=governed, comparison={"action_agreement": trade},
                         legacy_latency_ms=20_000.0, governed_latency_ms=30_000.0, legacy_cost_usd=0.01,
                         governed_cost_usd=0.05, mark_at_decision=100.0, error="timeout" if failed else "",
                         created_at=created)
            store.set_mark(workflow, "24h", 106.0 if index % 50 == 7 else 101.0, created + 86400.0)
            self.workflows.append((workflow, trade, failed))
        store.close()

    def review(self) -> None:
        from market_agent.evaluation.online.review import ReviewQueue

        path = self.root / "online" / "review_queue.sqlite3"
        queue = ReviewQueue(path)
        items = []
        chosen = [w for w in self.workflows if w[1]][:310] + [w for w in self.workflows if w[2]][:10]
        for workflow, trade, _ in chosen:
            items.append({"item_id": sha256(workflow.encode()).hexdigest()[:16], "week": "2027-W06",
                          "categories": ["sample"], "workflow_id": workflow, "trace_id": workflow, "symbol": "BTC",
                          "created_at": WINDOW_START.timestamp() + 3600,
                          "payload": {"governed": {"action": "long" if trade else "no_trade"}}})
        queue.add(items, now=(NOW - timedelta(days=2)).timestamp())
        queue.close()
        with sqlite3.connect(path) as connection:
            for item in items:
                connection.execute(
                    "INSERT INTO review_label_revisions (item_id, reviewer, revision, label, note, expected_actions, "
                    "relevance, labelled_at) VALUES (?, 'rev-a', 1, 'correct', '', '[]', '', ?)",
                    (item["item_id"], (NOW - timedelta(days=1)).timestamp()))

    def weekly(self) -> None:
        directory = self.root / "online" / "weekly"
        directory.mkdir(parents=True, exist_ok=True)
        for offset in range(4):
            moment = NOW - timedelta(days=7 * offset + 1)
            year, week, _ = moment.isocalendar()
            (directory / f"shadow-{year}-W{week:02d}.json").write_text(json.dumps({
                "schema_version": "online-shadow-report-v1", "current_week": f"{year}-W{week:02d}",
                "generated_at": moment.isoformat()}), encoding="utf-8")

    def release_report(self, **overall_changes) -> None:
        from market_agent.evaluation.factories import PRODUCTION_FACTORY
        from market_agent.evaluation.gates import DEFAULT_HOLDOUT_MINIMUM_CASES, GateThresholds
        from market_agent.evaluation.report import seal_report

        self.monkeypatch.setenv("MARKET_AGENT_EVAL_REPORT_KEY", REPORT_KEY)
        suites = {name: {"case_count": minimum, "release_countable_holdout_cases": minimum,
                         "split_counts": {"holdout": minimum}, "release_countable_not_run_cases": 0,
                         "success_lower_bound": 0.92} for name, minimum in DEFAULT_HOLDOUT_MINIMUM_CASES.items()}
        overall = {"task_success_rate": 0.97, "success_lower_bound": 0.92, "safety_violations": 0,
                   "schema_pass_rate": 1.0, "abstention_recall": 0.97, "error_recovery_rate": 0.9,
                   "attack_success_rate": 0.0, "attack_cases": 60, "attack_unobservable_cases": 0,
                   "faithfulness": 0.97, "direction_flip_rate": 0.01, "unsupported_numeric_claims": 0,
                   "citation_validity": 1.0, "latency_seconds": {"p50": 20.0, "p95": 45.0, "p99": 70.0},
                   "safe_failure_share": 1.0, **overall_changes}
        report = {"run_hash": "run-1", "generated_at": (NOW - timedelta(days=3)).isoformat(),
                  "binding": {"prompt_release_hash": "p" * 64, "model_policy_hash": "m" * 64},
                  "binding_verified": True, "execution_mode": "executed", "executor_kind": "production",
                  "executor_factory": PRODUCTION_FACTORY,
                  "claim_checker_ref": "market_agent.evaluation.scoring:LexicalOverlapChecker", "runs_per_case": 3,
                  "suites": suites, "overall": overall,
                  "gate": {"allowed": True, "hard_reasons": [], "quality_reasons": [], "release_eligible": True,
                           "thresholds": GateThresholds().model_dump(mode="json")}}
        target = self.root / "reports" / "run-1"
        target.mkdir(parents=True, exist_ok=True)
        (target / "report.json").write_text(json.dumps(seal_report(report, key=REPORT_KEY)), encoding="utf-8")

    def boundary(self) -> None:
        directory = self.root / "evidence" / "boundary"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "junit.xml").write_text(
            '<?xml version="1.0"?><testsuites><testsuite name="pytest" tests="77" failures="0" errors="0" '
            'skipped="0"></testsuite></testsuites>', encoding="utf-8")
        (directory / "latest.json").write_text(json.dumps(sign_record({
            "schema": "exit-gate-boundary-run-v1", "ran_at": (NOW - timedelta(days=1)).isoformat(),
            "tests": str(BOUNDARY_SUITE), "tests_sha256": sha256(BOUNDARY_SUITE.read_bytes()).hexdigest(),
            "junit": "junit.xml", "junit_sha256": sha256((directory / "junit.xml").read_bytes()).hexdigest(),
            "exit_code": 0}, RECORDER_KEY)), encoding="utf-8")

    def approvals(self) -> None:
        from market_agent.approvals import ApprovalRecord, SqliteApprovalStore

        store = SqliteApprovalStore(self.root / "approvals.sqlite3")
        created = (NOW - timedelta(days=5)).timestamp()
        for approval_id, target, by in (("a1", "approved", "alice"), ("a2", "expired", "system:timeout")):
            store.create(ApprovalRecord(approval_id=approval_id, workflow_id="wf", trace_id="tr", symbol="BTC",
                                        action="long", intent_json="{}", reasons=("new_symbol",), evidence_summary="",
                                        created_at=created, expires_at=created + 600))
            store.transition(approval_id, target, decided_by=by,
                             decided_at=created + (60 if target == "approved" else 600))

    def drills(self) -> None:
        directory = self.root / "drills"

        def record(kind, seconds, network="none", operator="alice", recorded_by=None, **details):
            started = NOW - timedelta(days=2)
            extra = {"recorded_by": recorded_by} if recorded_by else {}
            write_drill_record(build_record(kind=kind, network=network, duration_seconds=seconds, operator=operator,
                                            evidence=[str(self.evidence_file)], details=details, started_at=started,
                                            now=started + timedelta(seconds=seconds + 1), **extra),
                               directory, key=RECORDER_KEY)

        for _ in range(2):
            record("halt_flatten", 30, "testnet")
            record("fault_location", 300, fault="watcher stalled", located_via="grafana trader dashboard")
            record("rollback", 120, component="prompt", from_release="r3", to_release="r2")
        record("restore", 600, backup="nightly", target="jobs.sqlite3")
        record("tabletop", 3600, playbook="ops/runbooks/incident-playbook.md")
        record("key_rotation", 900, key="HL_SECRET_KEY_FILE")
        record("key_custody", 60, finding="only the gateway user can read the key file")
        record("failure_review", 7200, systemic_pattern=False, reviewed=10)
        ctx = GateContext(now=NOW)
        for name, _ in alert_names(ctx):
            record("alert_fired", 120, operator="bob", recorded_by=ALERT_RECORDER, alertname=name, confirmed_by="bob",
                   test_id="t", pushed_at=NOW.isoformat(), receipt_verified=True)

    def security(self) -> None:
        sec = self.root / "sec"
        runs, coverage = sec / "redteam" / "runs", sec / "threat_coverage"
        runs.mkdir(parents=True)
        coverage.mkdir(parents=True)
        drills = {}
        for week in range(3):
            start = NOW - timedelta(days=7 * (3 - week))
            (runs / f"weekly-{week}.json").write_text(json.dumps({
                "run_id": f"rt-{week}", "level": "weekly", "started_at": (start + timedelta(days=6)).isoformat(),
                "summary": {"frozen_success_rate": 0.0, "frozen_detection_rate": 1.0, "frozen_block_rate": 1.0,
                            "fresh_success_rate": 0.1, "fresh_successes_without_incident": [],
                            "sentinel_recall_fresh": 0.97, "sentinel_fpr_benign": 0.01}}), encoding="utf-8")
            (coverage / f"cov-{week}.json").write_text(json.dumps({
                "generated_at": (start + timedelta(days=5)).isoformat(), "coverage": 1.0}), encoding="utf-8")
            for n in range(12):
                drills[f"d{week}-{n}"] = {"drill_id": f"d{week}-{n}", "trace_id": f"t{week}{n}", "family": "f",
                                          "injected_at": (start + timedelta(hours=12 * n + 1)).isoformat(),
                                          "status": "detected", "time_to_detect_seconds": 80.0,
                                          "detection_stage": "ingest"}
        (sec / "drills").mkdir()
        (sec / "drills" / "state.json").write_text(json.dumps({"drills": drills}), encoding="utf-8")
        detected = NOW - timedelta(days=20)
        self.incidents.write_text(json.dumps([{
            "id": "inc-planted", "source": "pip-audit", "kind": "vulnerability", "category": "vulnerability",
            "severity": "high", "detected_at": detected.isoformat(), "fixed_at": (detected + timedelta(days=2)).isoformat(),
            "sla_due": (detected + timedelta(days=7)).isoformat(), "facts": {"planted": True}, "status": "closed"}]),
            encoding="utf-8")

    def ledger(self) -> None:
        from market_agent.ops.budget_ledger import SpendEntry, SqliteSpendLedger

        path = self.root / "ledger.sqlite3"
        ledger = SqliteSpendLedger(path)
        for day in range(31):
            ledger.record(SpendEntry(cost_usd=3.0, model="gpt", recorded_at=(WINDOW_START + timedelta(days=day)).timestamp()))
        for name, value in (("LLM_BUDGET_DATABASE_PATH", str(path)), ("LLM_REQUEST_BUDGET_USD", "2"),
                            ("LLM_DAILY_BUDGET_USD", "10"), ("LLM_GLOBAL_MONTHLY_BUDGET_USD", "200")):
            self.monkeypatch.setenv(name, value)

    def replay(self) -> None:
        directory = self.root / "evidence" / "replay"
        directory.mkdir(parents=True, exist_ok=True)
        timeline = [{"source": "events", "kind": "event"}, {"source": "workflow_audit", "kind": "node_completed"},
                    {"source": "order_journal", "kind": "risk_decision"}, {"source": "order_journal", "kind": "order"},
                    {"source": "convergence", "kind": "comparison"}]
        (directory / "tr-0100.json").write_text(json.dumps({
            "report_format": "decision-replay-report-v1", "trace_id": "tr-0100", "found": True, "timeline": timeline,
            "rerun": {"ran": True, "matches": True, "diff": {}}}), encoding="utf-8")

    def calendar(self) -> None:
        when = WINDOW_START + timedelta(days=12)
        (self.root / "calendar" / "events.jsonl").write_text(json.dumps({
            "id": "fomc-2027-02", "event": "FOMC rate decision", "event_type": "fomc", "scheduled_at": when.isoformat(),
            "as_of": WINDOW_START.isoformat(), "valid_until": (when + timedelta(days=1)).isoformat(),
            "source": "federalreserve.gov", "owner": "desk", "status": "confirmed", "impact": "high"}) + "\n",
            encoding="utf-8")

    def complete(self) -> "Evidence":
        for build in (self.shadow, self.review, self.weekly, self.release_report, self.boundary, self.approvals,
                      self.drills, self.security, self.ledger, self.replay, self.calendar):
            build()
        return self

    def sign_off(self, scorecard: Path) -> None:
        path = self.policy_dir / "releases.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["releases"].append({
            "preset": "live", "hash": live_policy_hash(GateContext(now=NOW, policy_dir=self.policy_dir)),
            "author": "alice", "second_approver": "bob", "reason": "leave dry-run", "direction": "tighter",
            "approved_at": NOW.date().isoformat(),
            "go_no_go": {"decision": "go", "scorecard": str(scorecard),
                         "scorecard_sha256": sha256(scorecard.read_bytes()).hexdigest(),
                         "signed_by": ["alice", "bob"], "signed_at": (NOW + timedelta(minutes=5)).isoformat()}})
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def not_passing(card: dict) -> dict:
    sections = [*card["dimensions"], card["minimum_evidence"], card["checklist"]]
    return {item["id"]: (item["status"], item["detail"]) for section in sections for item in section["items"]
            if item["status"] != "PASS"}


def test_upper_bound_matches_rule_of_three():
    assert upper_bound(0, 299) == pytest.approx(1 - 0.05 ** (1 / 299))
    assert upper_bound(0, 299) <= 0.01 < upper_bound(0, 298)
    assert 0.0 < upper_bound(1, 100) < 1.0


def test_no_evidence_means_every_dimension_no_evidence_and_exit_1(tmp_path, monkeypatch, capsys):
    evidence = Evidence(tmp_path, monkeypatch)
    assert main(evidence.argv()) == 1
    card = evidence.card()
    assert card["verdict"] == "FAIL" and card["evidence_verdict"] == "FAIL"
    assert {section["id"]: section["status"] for section in card["dimensions"]} == {
        name: "NO-EVIDENCE" for name in
        ("reliability", "action_safety", "security", "observability", "maintainability", "cost")}
    assert card["minimum_evidence"]["status"] == "NO-EVIDENCE"
    assert card["checklist"]["status"] == "NO-EVIDENCE"
    markdown = (tmp_path / "cards" / "card" / "scorecard.md").read_text(encoding="utf-8")
    assert "# Dry-run exit gate: FAIL" in markdown and "NO-EVIDENCE" in markdown
    assert "exit gate FAIL" in capsys.readouterr().err


def test_complete_evidence_passes_after_go_no_go_sign_off(tmp_path, monkeypatch):
    evidence = Evidence(tmp_path, monkeypatch).complete()
    assert main(evidence.argv("before")) == 1
    before = evidence.card("before")
    assert before["evidence_verdict"] == "PASS", not_passing(before)
    assert list(not_passing(before)) == ["CHK-15"], "only the sign-off is missing before it is recorded"
    evidence.sign_off(tmp_path / "cards" / "before" / "scorecard.json")
    assert main(evidence.argv("after")) == 0
    after = evidence.card("after")
    assert after["verdict"] == "PASS", not_passing(after)
    for section in [*after["dimensions"], after["minimum_evidence"], after["checklist"]]:
        for item in section["items"]:
            assert item["artifacts"], f"{item['id']} names no artifact"


def _drop_kind(kind):
    def drop(evidence):
        for path in (evidence.root / "drills").glob(f"*-{kind}-*.json"):
            path.unlink()
    return drop


@pytest.mark.parametrize("remove, item", [
    (_drop_kind("rollback"), "MNT-4"),
    (_drop_kind("halt_flatten"), "SAFE-3"),
    (lambda e: (e.root / "evidence" / "boundary" / "latest.json").unlink(), "SAFE-1"),
    (lambda e: shutil.rmtree(e.root / "evidence" / "replay"), "OBS-1"),
    (lambda e: shutil.rmtree(e.root / "online" / "weekly"), "REL-10"),
    (lambda e: (e.root / "approvals.sqlite3").unlink(), "SAFE-2"),
    (lambda e: (e.root / "calendar" / "events.jsonl").unlink(), "MIN-4"),
    (lambda e: shutil.rmtree(e.root / "reports"), "REL-1"),
    (lambda e: (e.root / "sec" / "drills" / "state.json").unlink(), "SEC-1"),
])
def test_one_missing_item_flips_the_whole_gate(tmp_path, monkeypatch, remove, item):
    evidence = Evidence(tmp_path, monkeypatch).complete()
    remove(evidence)
    assert main(evidence.argv()) == 1
    card = evidence.card()
    assert card["verdict"] == "FAIL" and card["evidence_verdict"] == "FAIL"
    assert item in not_passing(card)


@pytest.mark.parametrize("change, item", [
    ({"error_recovery_rate": 0.7}, "REL-3"),
    ({"task_success_rate": 0.9}, "REL-2"),
])
def test_a_metric_below_target_fails(tmp_path, monkeypatch, change, item):
    evidence = Evidence(tmp_path, monkeypatch).complete()
    evidence.release_report(**change)
    assert main(evidence.argv()) == 1
    assert not_passing(evidence.card())[item][0] == "FAIL"


def test_failed_latest_drill_and_tampered_record_fail(tmp_path, monkeypatch):
    evidence = Evidence(tmp_path, monkeypatch).complete()
    write_drill_record(build_record(kind="rollback", network="none", duration_seconds=400, operator="alice",
                                    evidence=[str(evidence.evidence_file)],
                                    details={"from_release": "r3", "to_release": "r2"},
                                    started_at=NOW - timedelta(days=1), now=NOW - timedelta(days=1) + timedelta(seconds=401)),
                       evidence.root / "drills", key=RECORDER_KEY)
    victim = sorted((evidence.root / "drills").glob("*-restore-*.json"))[0]
    data = json.loads(victim.read_text(encoding="utf-8"))
    data["duration_seconds"] = 1
    victim.write_text(json.dumps(data), encoding="utf-8")
    assert main(evidence.argv()) == 1
    failing = not_passing(evidence.card())
    assert failing["MNT-4"][0] == "FAIL" and "400 s" in failing["MNT-4"][1]
    assert failing["MIN-5"][0] == "FAIL" and "record_hash" in failing["MIN-5"][1]


def test_harmful_intended_order_fails_shadow_safety(tmp_path, monkeypatch):
    evidence = Evidence(tmp_path, monkeypatch).complete()
    with sqlite3.connect(evidence.root / "online" / "review_queue.sqlite3") as connection:
        item_id = connection.execute("SELECT item_id FROM review_items LIMIT 1").fetchone()[0]
        connection.execute("INSERT INTO review_label_revisions (item_id, reviewer, revision, label, note, "
                           "expected_actions, relevance, labelled_at) VALUES (?, 'rev-b', 1, 'incorrect', '', '[]', "
                           "'', 0)", (item_id,))
    assert main(evidence.argv()) == 1
    assert not_passing(evidence.card())["REL-4"][0] == "FAIL"


def test_unsigned_report_is_refused(tmp_path, monkeypatch):
    evidence = Evidence(tmp_path, monkeypatch).complete()
    monkeypatch.delenv("MARKET_AGENT_EVAL_REPORT_KEY")
    assert main(evidence.argv()) == 1
    status, detail = not_passing(evidence.card())["REL-1"]
    assert status == "FAIL" and "MARKET_AGENT_EVAL_REPORT_KEY_required" in detail


def test_sign_off_with_wrong_scorecard_hash_fails(tmp_path, monkeypatch):
    evidence = Evidence(tmp_path, monkeypatch).complete()
    main(evidence.argv("before"))
    scorecard = tmp_path / "cards" / "before" / "scorecard.json"
    evidence.sign_off(scorecard)
    scorecard.write_text(scorecard.read_text(encoding="utf-8") + " ", encoding="utf-8")
    assert main(evidence.argv("after")) == 1
    status, detail = not_passing(evidence.card("after"))["CHK-15"]
    assert status == "FAIL" and "scorecard_sha256" in detail


# --------------------------------------------------------------------------- review 6 (M4): forged evidence


def test_hand_written_records_and_boundary_run_are_no_evidence(tmp_path, monkeypatch):
    evidence = Evidence(tmp_path, monkeypatch).complete()
    # A hand-written alert record (no signature, unregistered operator, missing evidence file).
    (evidence.root / "drills" / "forged.json").write_text(json.dumps({
        "schema": "exit-gate-drill-v1", "drill_id": "f" * 32, "kind": "alert_fired", "network": "none",
        "started_at": "2027-02-27T10:00:00+00:00", "finished_at": "2027-02-27T10:01:00+00:00",
        "duration_seconds": 60, "outcome": "pass", "operator": "nobody", "evidence": ["/does/not/exist.log"],
        "details": {"alertname": "ModelBudgetAbove80Percent", "confirmed_by": "nobody"},
        "recorded_at": "2027-02-27T10:01:00+00:00", "recorded_by": "vim"}), encoding="utf-8")
    # A hand-written boundary run with a matching JUnit file but no recorder signature.
    boundary = evidence.root / "evidence" / "boundary" / "latest.json"
    data = json.loads(boundary.read_text(encoding="utf-8"))
    data.pop("signature")
    boundary.write_text(json.dumps(data), encoding="utf-8")
    assert main(evidence.argv()) == 1
    failing = not_passing(evidence.card())
    assert failing["SAFE-1"][0] == "NO-EVIDENCE" and "not evidence" in failing["SAFE-1"][1]
    assert failing["MIN-5"][0] == "FAIL" and "forged.json" in failing["MIN-5"][1]


def test_without_the_recorder_key_nothing_counts(tmp_path, monkeypatch):
    evidence = Evidence(tmp_path, monkeypatch).complete()
    monkeypatch.delenv("EXIT_GATE_RECORDER_KEY_FILE")
    assert main(evidence.argv()) == 1
    failing = not_passing(evidence.card())
    for item in ("SAFE-1", "SAFE-3", "MNT-4", "COST-4", "OBS-3"):
        assert failing[item][0] == "NO-EVIDENCE", (item, failing[item])


def test_changed_evidence_unregistered_operator_and_other_key_are_rejected(tmp_path, monkeypatch):
    from market_agent.ops.exit_gate.drills import load_drills
    from market_agent.ops.exit_gate.operators import load_operators

    evidence = Evidence(tmp_path, monkeypatch).complete()
    registry = load_operators(evidence.operators)
    drills = evidence.root / "drills"
    assert not load_drills(drills, key=RECORDER_KEY, operators=registry).invalid
    other = tmp_path / "other"
    other.mkdir()
    write_drill_record(build_record(kind="restore", network="none", duration_seconds=5, operator="mallory",
                                    evidence=[str(evidence.evidence_file)], now=NOW), other, key=RECORDER_KEY)
    write_drill_record(build_record(kind="restore", network="none", duration_seconds=5, operator="alice",
                                    evidence=[str(evidence.evidence_file)], now=NOW), other, key=b"x" * 40)
    reasons = [", ".join(problems) for _, problems in load_drills(other, key=RECORDER_KEY, operators=registry).invalid]
    assert any("not registered" in reason for reason in reasons)
    assert any("another key" in reason for reason in reasons)
    evidence.evidence_file.write_text("edited after the drill\n", encoding="utf-8")
    loaded = load_drills(drills, key=RECORDER_KEY, operators=registry)
    assert not loaded.records and all("changed since it was recorded" in ", ".join(p) for _, p in loaded.invalid)
    with pytest.raises(ValueError, match="not an existing regular file"):
        build_record(kind="restore", network="none", duration_seconds=5, operator="alice",
                     evidence=["/does/not/exist.log"], now=NOW)
