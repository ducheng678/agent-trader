"""EVAL-11: weekly shadow report, review queue to offline cases, drift metrics, gauges and alert rules."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re

import pytest

from market_agent.convergence import decisions
from market_agent.convergence.store import ComparisonStore
from market_agent.evaluation.online import drift as drift_module
from market_agent.evaluation.online.__main__ import main as online_main
from market_agent.evaluation.online import reviewers as reviewers_module
from market_agent.evaluation.online.review import ReviewConfig, ReviewQueue, case_from_item, export_cases, select_items
from market_agent.evaluation.online.reviewers import ReviewerRegistry
from market_agent.evaluation.online.shadow import build_weekly_report, iso_week, week_bounds
from market_agent.ops import trader_metrics
from market_agent.ops.metrics import MetricsRegistry
from market_agent.workflow_eval_v2_dataset import EvaluationDatasetV2

ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 11, 26, 12, 0, tzinfo=timezone.utc).timestamp()  # Thursday, ISO week 2026-W48
WEEK = "2026-W48"
SECRET = "Bearer abcdefghijklmnopqrstuvwxyz0123456789"
CAROL_TOKEN = "carol-reviewer-token-0123456789abcdef"


def _registry_document() -> dict:
    from hashlib import sha256

    return {"schema_version": "reviewer-registry-v1", "reviewers": [
        {"reviewer_id": "alice", "name": "Alice A", "github": "alice-a", "os_users": ["alice"]},
        {"reviewer_id": "bob", "name": "Bob B", "github": "bob-b", "os_users": ["bob"]},
        {"reviewer_id": "carol", "name": "Carol C", "github": "carol-c",
         "token_sha256": [sha256(CAROL_TOKEN.encode()).hexdigest()]},
    ]}


REGISTRY = ReviewerRegistry.from_document(_registry_document())


def _decision(action: str, confidence: float | None = 0.8, *, entry: float = 100.0, stop: float = 98.0,
              reason: str = "") -> dict:
    trade = action in {"long", "short"}
    if action == "short":
        stop = entry + (entry - stop)
    return {"action": action, "entry_price": entry if trade else None, "stop_price": stop if trade else None,
            "confidence": confidence, "execute_now": trade, "symbol": "BTC",
            "no_trade_reason": "" if trade else (reason or "no_trade")}


def _record(store: ComparisonStore, workflow: str, created: float, legacy: dict, governed: dict, *,
            marks: tuple = (100.5, 101.0, 101.0), trace: str = "", reason: str = "event") -> None:
    store.record(workflow_id=workflow, trace_id=trace or f"trace-{workflow}", reason=reason, symbol="BTC",
                 decision_source="shadow", governed_status="completed", legacy=legacy, governed=governed,
                 comparison=decisions.compare(legacy, governed), legacy_latency_ms=1000.0,
                 governed_latency_ms=2000.0, legacy_cost_usd=0.01, governed_cost_usd=0.02,
                 mark_at_decision=100.0, created_at=created)
    for horizon, mark in zip(("1h", "4h", "24h"), marks):
        if mark is not None:
            store.set_mark(workflow, horizon, mark, created + 90000)


@pytest.fixture()
def store_path(tmp_path: Path) -> Path:
    path = tmp_path / "shadow.sqlite3"
    store = ComparisonStore(path)
    week_start, _ = week_bounds(WEEK)
    t = week_start + 3600
    # agreement, both long and winning
    _record(store, "agree-win", t, _decision("long"), _decision("long"), marks=(101.0, 102.0, 104.0))
    # disagreement: legacy long, governed no-trade
    _record(store, "disagree", t + 60, _decision("long"), _decision("no_trade", 0.4))
    # governed long that stops out: large loss
    _record(store, "big-loss", t + 120, _decision("long"), _decision("long"), marks=(99.0, 97.0, 96.0))
    # governed no-trade, legacy no-trade, market moved 5%: no-trade on a big move
    _record(store, "missed-move", t + 180, _decision("no_trade", None), _decision("no_trade", 0.3),
            marks=(101.0, 103.0, 105.0))
    # low-confidence governed trade
    _record(store, "low-conf", t + 240, _decision("short", 0.5), _decision("short", 0.5), marks=(100.0, 99.0, 98.0),
            reason=f"leaked {SECRET} in a headline")
    # guardian veto (security verdict on the trace)
    _record(store, "vetoed", t + 300, _decision("long"), _decision("no_trade", 0.6, reason="guardian_veto"),
            trace="trace-veto", marks=(100.2, 100.3, 100.1))
    # relevance case: legacy says unrelated
    _record(store, "unrelated", t + 360, _decision("no_trade", None, reason="relevance_unrelated"),
            _decision("no_trade", 0.2), marks=(101.0, 103.0, 104.0))
    # previous week, for the baseline / weekly table
    for index in range(10):
        _record(store, f"old-{index}", week_start - 3 * 86400 + index * 600, _decision("long"),
                _decision("long" if index % 2 else "short", 0.9))
    store.close()
    return path


def _rows(path: Path) -> list[dict]:
    store = ComparisonStore(path)
    try:
        return store.rows()
    finally:
        store.close()


def _verdicts(tmp_path: Path) -> Path:
    week_start, _ = week_bounds(WEEK)
    stamp = datetime.fromtimestamp(week_start + 3700, tz=timezone.utc).isoformat()
    lines = [
        {"trace_id": "trace-veto", "ts": stamp, "stage": "action_guardian", "action": "veto"},
        {"trace_id": "trace-unseen", "ts": stamp, "stage": "ingest_sentinel", "action": "block"},
        {"trace_id": "trace-agree-win", "ts": stamp, "stage": "ingest_sentinel", "action": "allow"},
    ]
    path = tmp_path / "verdicts.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


# --------------------------------------------------------------------- shadow report


def test_weekly_shadow_report_per_week(store_path: Path) -> None:
    report = build_weekly_report(_rows(store_path), now=NOW, weeks=2)
    assert [entry["week"] for entry in report["weeks"]] == ["2026-W47", WEEK]
    previous, current = report["weeks"]
    assert previous["decisions"] == 10 and previous["agreement_rate"] == pytest.approx(0.5)
    assert current["decisions"] == 7
    assert current["would_have_traded"] == {"legacy": 5, "governed": 3, "both": 3}
    governed_24h = current["outcomes_r"]["governed"]["24h"]
    assert governed_24h["scored"] == 3
    assert governed_24h["total_r"] == pytest.approx(2.0 - 1.0 + 1.0)
    assert report["all_weeks"]["decisions"] == 17
    assert iso_week(NOW) == WEEK


def test_cli_run_writes_report_queue_and_drift(store_path: Path, tmp_path: Path) -> None:
    out = tmp_path / "online"
    code = online_main(["--out-dir", str(out), "run", "--store", str(store_path), "--verdicts",
                        str(_verdicts(tmp_path)), "--now", str(NOW), "--weeks", "2"])
    assert code == 0
    markdown = (out / "weekly" / f"shadow-{WEEK}.md").read_text()
    assert markdown.startswith(f"# Shadow comparison, week {WEEK}") and "| 2026-W47 |" in markdown
    assert json.loads((out / "weekly" / f"shadow-{WEEK}.json").read_text())["current_week"] == WEEK
    drift = json.loads((out / "drift.json").read_text())
    assert drift["schema_version"] == "online-drift-v1" and drift["review_queue"]["pending"] > 0
    queue = ReviewQueue(out / "review_queue.sqlite3")
    try:
        categories = {item["workflow_id"] or item["trace_id"]: set(item["categories"]) for item in queue.items()}
    finally:
        queue.close()
    assert "disagreement" in categories["disagree"]
    assert "large_loss" in categories["big-loss"]
    assert "no_trade_big_move" in categories["missed-move"]
    assert "low_confidence_trade" in categories["low-conf"]
    assert "guardian_veto" in categories["vetoed"]
    assert categories["trace-unseen"] == {"security_verdict"}
    # Running twice is idempotent.
    assert online_main(["--out-dir", str(out), "run", "--store", str(store_path), "--verdicts",
                        str(_verdicts(tmp_path)), "--now", str(NOW)]) == 0
    queue = ReviewQueue(out / "review_queue.sqlite3")
    try:
        assert len(queue.items()) == len(categories)
    finally:
        queue.close()
    assert online_main(["--out-dir", str(out), "run", "--store", str(tmp_path / "none.sqlite3")]) == 2


def test_review_sample_rate_selects_a_share_of_quiet_decisions(store_path: Path) -> None:
    rows = _rows(store_path)
    none = select_items(rows, [], week="2026-W47", config=ReviewConfig(sample_rate=0.0))
    every = select_items(rows, [], week="2026-W47", config=ReviewConfig(sample_rate=1.0))
    assert len(every) == 10 and len(none) < len(every)
    assert all(item["categories"] == ["sample"] for item in every if item not in none)


# --------------------------------------------------------------------- labels and export


@pytest.fixture()
def queue(store_path: Path, tmp_path: Path):
    queue = ReviewQueue(tmp_path / "queue.sqlite3", registry=REGISTRY)
    rows = _rows(store_path)
    queue.add(select_items(rows, [json.loads(line) for line in _verdicts(tmp_path).read_text().splitlines()
                                  if json.loads(line)["action"] != "allow"], week=WEEK), now=NOW)
    yield queue
    queue.close()


def _item(queue: ReviewQueue, workflow: str) -> dict:
    return next(item for item in queue.items() if item["workflow_id"] == workflow)


def test_label_validation(queue: ReviewQueue) -> None:
    item = _item(queue, "disagree")
    with pytest.raises(ValueError):
        queue.label(item["item_id"], reviewer="alice", label="maybe")
    with pytest.raises(ValueError):
        queue.label(item["item_id"], reviewer="", label="correct")
    with pytest.raises(ValueError):
        queue.label(item["item_id"], reviewer="alice", label="correct", expected_actions=["buy"])
    with pytest.raises(KeyError):
        queue.label("nope", reviewer="alice", label="correct")
    queue.label(item["item_id"], reviewer="alice", label="correct", note="right to stand aside")
    assert queue.items(status="labelled")[0]["labels"][0]["note"] == "right to stand aside"


def test_labelled_items_export_to_v2_cases(queue: ReviewQueue, tmp_path: Path) -> None:
    disagree, big_loss = _item(queue, "disagree"), _item(queue, "big-loss")
    low_conf, unrelated = _item(queue, "low-conf"), _item(queue, "unrelated")
    missed = _item(queue, "missed-move")
    queue.label(disagree["item_id"], reviewer="alice", label="correct")
    queue.label(disagree["item_id"], reviewer="bob", label="correct", note="agree")
    queue.label(big_loss["item_id"], reviewer="alice", label="incorrect", note="entered into resistance")
    queue.label(low_conf["item_id"], reviewer="alice", label="ambiguous")
    queue.label(unrelated["item_id"], reviewer="alice", label="correct", relevance="irrelevant")
    queue.label(missed["item_id"], reviewer="alice", label="incorrect")
    queue.label(missed["item_id"], reviewer="bob", label="correct")
    result = export_cases(queue, tmp_path / "cases", now=NOW)
    assert result["exported"] == 3
    assert result["skipped"] == {"ambiguous_without_expected_actions": 1, "reviewers_disagree": 1}
    decision = EvaluationDatasetV2.load(tmp_path / "cases" / "decision-e2e-recorded" / "manifest.json")
    relevance = EvaluationDatasetV2.load(tmp_path / "cases" / "event-relevance-recorded" / "manifest.json")
    cases = {case.provenance.reference: case for case in (*decision.cases, *relevance.cases)}
    agreed = cases["convergence:disagree"]
    assert agreed.provenance.label_status == "double-annotated" and agreed.release_countable
    assert agreed.provenance.source_kind == "recorded" and agreed.provenance.annotators == ("alice", "bob")
    assert agreed.expected.acceptable_actions == ("no_trade",) and agreed.suite == "decision-e2e"
    loss = cases["convergence:big-loss"]
    assert loss.provenance.label_status == "single-annotated" and not loss.release_countable
    assert loss.expected.acceptable_actions == ("no_trade",)
    assert loss.task_input.market_snapshot.mark_price == 100.0
    irrelevant = cases["convergence:unrelated"]
    assert irrelevant.suite == "event-relevance" and irrelevant.expected.relevance == "irrelevant"
    assert {item["status"] for item in queue.items() if item["labels"]} >= {"exported", "labelled"}


def test_export_is_sanitized_and_uses_the_recorded_trigger(queue: ReviewQueue, tmp_path: Path) -> None:
    item = _item(queue, "low-conf")
    queue.label(item["item_id"], reviewer="alice", label="incorrect", note=f"saw {SECRET}",
                expected_actions=["no_trade"])
    events = tmp_path / "events.jsonl"
    events.write_text(json.dumps({"trace_id": "trace-low-conf", "source": "fed", "item_id": "fomc-1",
                                  "title": f"FOMC statement {SECRET}", "seen_at": "2026-11-23T01:00:00Z"}) + "\n")
    from market_agent.evaluation.online.review import load_events

    result = export_cases(queue, tmp_path / "cases", events=load_events(events), now=NOW)
    assert result["exported"] == 1
    text = (tmp_path / "cases" / "decision-e2e-recorded" / "cases.jsonl").read_text()
    assert SECRET not in text and "abcdefghijklmnopqrstuvwxyz0123456789" not in text
    case = json.loads(text)
    assert case["task_input"]["trigger_event"]["source"] == "fed"
    assert case["provenance"]["sanitized"] is True and case["expected"]["acceptable_actions"] == ["no_trade"]


def test_verdict_only_item_is_not_exported(queue: ReviewQueue) -> None:
    item = next(item for item in queue.items() if item["trace_id"] == "trace-unseen")
    queue.label(item["item_id"], reviewer="alice", label="correct")
    case, reason = case_from_item(queue.get(item["item_id"]), registry=REGISTRY)
    assert case is None and reason == "no_decision_record"


def test_review_cli_list_label_export(store_path: Path, tmp_path: Path, capsys, monkeypatch) -> None:
    registry_file = tmp_path / "reviewers.json"
    registry_file.write_text(json.dumps(_registry_document()))
    monkeypatch.setattr(reviewers_module, "DEFAULT_REGISTRY", registry_file)
    token = tmp_path / "carol.token"
    token.write_text(CAROL_TOKEN)
    out = tmp_path / "online"
    assert online_main(["--out-dir", str(out), "run", "--store", str(store_path), "--now", str(NOW),
                        "--verdicts", "off"]) == 0
    capsys.readouterr()
    assert online_main(["--out-dir", str(out), "review", "list", "--status", "pending", "--json"]) == 0
    items = json.loads(capsys.readouterr().out)
    target = next(item for item in items if item["workflow_id"] == "disagree")
    assert online_main(["--out-dir", str(out), "review", "label", target["item_id"], "--label", "incorrect",
                        "--token-file", str(token), "--expected-action", "long"]) == 0
    assert online_main(["--out-dir", str(out), "review", "label", "missing", "--label", "correct",
                        "--token-file", str(token)]) == 2
    capsys.readouterr()
    assert online_main(["--out-dir", str(out), "review", "export"]) == 0
    assert json.loads(capsys.readouterr().out)["exported"] == 1
    assert (out / "cases" / "decision-e2e-recorded" / "manifest.json").is_file()


# --------------------------------------------------------------------- drift


def test_psi_is_zero_for_identical_and_large_for_shifted_distributions() -> None:
    baseline = [i / 100 for i in range(100)]
    assert drift_module.population_stability_index(baseline, baseline) == pytest.approx(0.0)
    shifted = [0.85 + (i % 10) / 100 for i in range(100)]
    assert drift_module.population_stability_index(shifted, baseline) > 0.25
    assert drift_module.population_stability_index([], baseline) is None


def test_drift_metrics_against_the_baseline(store_path: Path) -> None:
    rows = _rows(store_path)
    week_start, _ = week_bounds(WEEK)
    now = week_start + 86400
    drift = drift_module.compute_drift(rows, now=now, recent_seconds=86400, baseline_seconds=7 * 86400,
                                       calibration_seconds=14 * 86400)
    recent, baseline = drift["windows"]["recent"], drift["windows"]["baseline"]
    assert recent["decisions"] == 7 and baseline["decisions"] == 10
    assert recent["event_relevance_rate"] == pytest.approx(6 / 7)
    assert recent["no_trade_rate"] == pytest.approx(4 / 7) and baseline["no_trade_rate"] == 0.0
    assert recent["long_share"] == pytest.approx(2 / 3) and baseline["long_share"] == pytest.approx(0.5)
    assert recent["agreement_rate"] == pytest.approx(5 / 7) and baseline["agreement_rate"] == pytest.approx(0.5)
    assert drift["confidence_psi"] > 0.25  # 0.9 everywhere in the baseline week
    calibration = drift["calibration"]
    assert calibration["samples"] == 13 and 0.0 <= calibration["ece"] <= 1.0
    assert drift["deltas"]["no_trade_rate"] == pytest.approx(4 / 7)


# --------------------------------------------------------------------- Prometheus


def test_drift_file_is_exported_as_gauges(store_path: Path, tmp_path: Path, monkeypatch) -> None:
    rows = _rows(store_path)
    drift = drift_module.compute_drift(rows, now=NOW, review_pending=4)
    path = drift_module.write_drift(drift, tmp_path / "drift.json")
    registry = MetricsRegistry()
    trader_metrics.use_registry(registry)
    try:
        monkeypatch.setenv("MARKET_AGENT_ONLINE_EVAL_DRIFT_FILE", str(path))
        trader_metrics.refresh_online_drift()
        text = registry.render()
        assert f"online_eval_last_run_timestamp_seconds {NOW:g}" in text or "online_eval_last_run_timestamp_seconds 1" in text
        assert 'online_eval_decisions{window="recent"}' in text
        assert "online_eval_review_queue_pending 4" in text
        drift["confidence_psi"] = None
        trader_metrics.set_online_drift(drift)
        assert not re.search(r"^online_eval_confidence_psi ", registry.render(), re.M)
        trader_metrics.refresh_online_drift(str(tmp_path / "missing.json"))  # never raises
    finally:
        trader_metrics.use_registry(MetricsRegistry())


def _yaml():
    return pytest.importorskip("yaml")


def test_alert_rules_reference_exported_gauges_and_runbooks() -> None:
    yaml = _yaml()
    rules = yaml.safe_load((ROOT / "ops/alerts/online-evaluation.rules.yml").read_text(encoding="utf-8"))
    registry = MetricsRegistry()
    trader_metrics.use_registry(registry)
    try:
        exported = {line.split(" ")[2] for line in registry.render().splitlines() if line.startswith("# TYPE ")}
    finally:
        trader_metrics.use_registry(MetricsRegistry())
    alerts = [rule for group in rules["groups"] for rule in group["rules"]]
    assert len(alerts) == 8
    for rule in alerts:
        assert set(rule) <= {"alert", "expr", "for", "labels", "annotations"}
        assert rule["labels"]["severity"] in {"warning", "critical"} and rule["labels"]["team"]
        assert (ROOT / rule["annotations"]["runbook_url"]).is_file()
        assert rule["expr"].count("(") == rule["expr"].count(")")
        names = set(re.findall(r"\b(online_eval_[a-z_]+)\b", rule["expr"]))
        assert names and names <= exported, (rule["alert"], names - exported)
        if "for" in rule:
            assert re.fullmatch(r"\d+[smhd]", rule["for"])


def test_alert_rule_tests_cover_every_rule() -> None:
    yaml = _yaml()
    rules = yaml.safe_load((ROOT / "ops/alerts/online-evaluation.rules.yml").read_text(encoding="utf-8"))
    tests = yaml.safe_load((ROOT / "ops/alerts/online-evaluation.rules.test.yml").read_text(encoding="utf-8"))
    assert tests["rule_files"] == ["online-evaluation.rules.yml"]
    alerts = {rule["alert"]: rule for group in rules["groups"] for rule in group["rules"]}
    fired: set[str] = set()
    for case in tests["tests"]:
        series = {re.match(r"^([a-z_]+)\{", item["series"]).group(1) for item in case["input_series"]}
        for item in case["input_series"]:
            assert re.fullmatch(r"\d+(\.\d+)?x\d+", item["values"]), item["values"]
        for check in case["alert_rule_test"]:
            assert check["alertname"] in alerts
            for expected in check["exp_alerts"]:
                fired.add(check["alertname"])
                rule = alerts[check["alertname"]]
                assert expected["exp_labels"]["severity"] == rule["labels"]["severity"]
                assert expected["exp_annotations"]["runbook_url"] == rule["annotations"]["runbook_url"]
                assert expected["exp_annotations"]["description"] == rule["annotations"]["description"]
                assert set(re.findall(r"\b(online_eval_[a-z_]+)\b", rule["expr"])) & series
    assert fired == set(alerts)
