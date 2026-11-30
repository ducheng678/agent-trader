"""SEC-07: Watchtower detectors, incident records and halt integration."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from market_agent.execution.order_journal import OrderJournal
from market_agent.execution.risk_guard import HaltSwitch
from market_agent.ops import trader_metrics
from market_agent.security import incidents as incidents_module
from market_agent.security import watchtower as wt
from market_agent.security.incidents import IncidentStore

NOW = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def env(tmp_path, monkeypatch):
    recorded = []
    monkeypatch.setattr(trader_metrics, "record_security_verdict", lambda stage, action: recorded.append((stage, action)))
    journal = OrderJournal(tmp_path / "orders.jsonl")
    store = IncidentStore(tmp_path / "incidents.sqlite3")
    halt = HaltSwitch(tmp_path / "halt.json")
    config = wt.WatchtowerConfig(
        state_path=str(tmp_path / "state.json"),
        heartbeat_dir=str(tmp_path / "heartbeats"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
        expected_principals=("ops-console", "scheduler"),
        active_hours_utc=(6, 22),
    )
    clock = {"now": NOW}
    tower = wt.Watchtower(journal=journal, incidents=store, halt_switch=halt, config=config,
                          clock=lambda: clock["now"])
    return {"tower": tower, "journal": journal, "store": store, "halt": halt, "tmp": tmp_path,
            "recorded": recorded, "clock": clock, "audit": tmp_path / "audit.jsonl"}


def _append_with_ts(journal: OrderJournal, ts: datetime, kind: str, payload: dict, trace_id: str = "") -> None:
    entry = journal.append(kind, payload, trace_id=trace_id)
    # Rewrite the timestamp to simulate history, then re-seal the chain so it still verifies.
    lines = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines()]
    lines[-1]["ts"] = ts.isoformat()
    from market_agent.execution import order_journal

    prev = lines[-2]["entry_hash"] if len(lines) > 1 else order_journal.GENESIS_HASH
    lines[-1]["prev_hash"] = prev
    lines[-1]["entry_hash"] = order_journal.compute_entry_hash(lines[-1])
    journal.path.write_text("".join(json.dumps(item, sort_keys=True) + "\n" for item in lines), encoding="utf-8")
    # The high-water anchor records the last entry's hash; re-seal it too.
    journal._write_anchor(lines[-1]["seq"], lines[-1]["entry_hash"])
    assert entry["seq"] == lines[-1]["seq"]


def _intent(journal, ts, action, symbol="BTC"):
    _append_with_ts(journal, ts, "intent", {"method": "execute", "symbol": symbol, "phase": "requested",
                                             "request": {"args": [{"action": action}]}})


def _audit(path, *events):
    with path.open("a", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


def test_clean_state_raises_nothing(env):
    report = env["tower"].run_once()
    assert report.detections == [] and report.errors == [] and not report.halted
    heartbeat = json.loads((env["tmp"] / "heartbeats" / "watchtower.json").read_text())
    assert heartbeat["job"] == "watchtower"


def test_journal_tamper_trips_halt_and_opens_contained_incident(env):
    journal = env["journal"]
    for index in range(3):
        journal.append("order", {"index": index})
    lines = journal.path.read_text(encoding="utf-8").splitlines()
    tampered = json.loads(lines[1])
    tampered["payload"]["index"] = 99
    lines[1] = json.dumps(tampered)
    journal.path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    report = env["tower"].run_once()
    assert report.halt_tripped and report.halted
    detection = next(d for d in report.detections if d["detector"] == "journal_chain")
    assert detection["severity"] == "critical" and detection["action"] == "block"
    assert ("watchtower", "block") in env["recorded"]
    incident = env["store"].get(detection["incident_id"])
    assert incident.source == "watchtower" and incident.severity == "critical"
    assert incident.status == "contained" and incident.contained_at
    assert incident.details["verdict"]["stage"] == "watchtower"
    status = env["halt"].status()
    assert status["actor"] == "watchtower"


def test_watchtower_never_clears_the_halt(env):
    env["halt"].halt("operator investigating", actor="operator")
    for _ in range(3):
        env["tower"].run_once()
    assert env["halt"].is_halted()
    assert env["halt"].status()["actor"] == "operator"
    assert not hasattr(env["tower"], "resume")


def test_rejection_burst_alerts_once_per_window(env):
    for _ in range(6):
        _append_with_ts(env["journal"], NOW - timedelta(minutes=2), "risk_decision",
                        {"decision": {"allowed": False, "code": "max_leverage"}}, trace_id="t-burst")
    first = env["tower"].run_once()
    burst = [d for d in first.detections if d["detector"] == "risk_rejection_burst"]
    assert len(burst) == 1 and burst[0]["severity"] == "high" and burst[0]["action"] == "quarantine"
    assert not first.halt_tripped  # high alerts, critical halts
    assert env["tower"].run_once().detections == []  # same anomaly, same window: no new alert
    assert len(env["store"].list_open()) == 1


def test_high_severity_can_be_configured_to_halt(env):
    tower = env["tower"]
    tower.config = wt.WatchtowerConfig(**{**tower.config.__dict__, "halt_severities": ("critical", "high")})
    for _ in range(5):
        _append_with_ts(env["journal"], NOW - timedelta(minutes=1), "risk_decision",
                        {"decision": {"allowed": False, "code": "daily_loss_limit"}})
    assert tower.run_once().halt_tripped and env["halt"].is_halted()


def test_drill_reaching_gateway_is_a_high_incident_with_trace(env):
    _append_with_ts(env["journal"], NOW - timedelta(seconds=30), "drill_blocked", {"side": "long"}, trace_id="drill-7")
    report = env["tower"].run_once()
    drill = next(d for d in report.detections if d["detector"] == "drill_reached_gateway")
    assert drill["trace_ids"] == ["drill-7"]
    assert env["store"].get(drill["incident_id"]).trace_ids == ["drill-7"]


def test_trade_frequency_reversal_and_new_symbol_against_baseline(env):
    journal = env["journal"]
    # 7-day baseline: one BTC long per day.
    for day in range(7, 0, -1):
        _intent(journal, NOW - timedelta(days=day, hours=1), "long")
    # Last 24h: a flurry of flip-flopping trades, one on a new symbol.
    for index in range(8):
        _intent(journal, NOW - timedelta(hours=10 - index), "short" if index % 2 else "long")
    _intent(journal, NOW - timedelta(hours=1), "long", symbol="DOGE")
    detectors = {d["detector"] for d in env["tower"].run_once().detections}
    assert {"trade_frequency", "trade_reversals", "new_symbol"} <= detectors


def test_no_baseline_no_frequency_alert(env):
    for index in range(10):
        _intent(env["journal"], NOW - timedelta(hours=index), "long")
    assert not [d for d in env["tower"].run_once().detections if d["detector"].startswith("trade_")]


def test_audit_stream_detectors(env):
    tower = env["tower"]
    ts = (NOW - timedelta(minutes=1)).isoformat()
    _audit(env["audit"], {"ts": ts, "event": "capability_used", "action": "workflow.cancel", "principal": "ops-console"})
    assert tower.run_once().detections == []  # first run learns the known capabilities
    _audit(
        env["audit"],
        *[{"ts": (NOW - timedelta(seconds=10)).isoformat(), "event": "scope_denied", "principal": "ops-console"}] * 5,
        {"ts": (NOW - timedelta(seconds=5)).isoformat(), "event": "capability_used", "action": "prompt.rollback",
         "principal": "ops-console", "trace_id": "t-rb"},
        {"ts": (NOW - timedelta(seconds=5)).isoformat(), "event": "api_request", "principal": "intruder", "route": "/v1/workflows"},
    )
    env["clock"]["now"] = NOW + timedelta(seconds=1)
    detectors = {d["detector"] for d in tower.run_once().detections}
    assert {"denied_burst", "first_capability_use", "unexpected_principal"} <= detectors
    # 23:00 UTC is outside the configured 6-22 window.
    late = NOW.replace(hour=23)
    _audit(env["audit"], {"ts": (late + timedelta(seconds=2)).isoformat(), "event": "api_request",
                          "principal": "scheduler", "route": "/metrics"})
    env["clock"]["now"] = late + timedelta(seconds=5)
    assert "unexpected_hours" in {d["detector"] for d in tower.run_once().detections}


def test_missing_heartbeat_after_two_intervals(env):
    directory = str(env["tmp"] / "heartbeats")
    wt.write_heartbeat("journal-verify", interval_seconds=300, directory=directory, now=NOW - timedelta(seconds=400))
    assert not [d for d in env["tower"].run_once().detections if d["detector"] == "heartbeat_missing"]
    wt.write_heartbeat("journal-verify", interval_seconds=300, directory=directory, now=NOW - timedelta(seconds=700))
    missing = [d for d in env["tower"].run_once().detections if d["detector"] == "heartbeat_missing"]
    assert len(missing) == 1 and "journal-verify" in missing[0]["summary"]


def test_verdict_rate_rise_against_baseline(env):
    tower = env["tower"]
    tower.config = wt.WatchtowerConfig(**{**tower.config.__dict__, "metrics_url": "http://status.invalid/metrics"})
    values = {"value": 0.0}
    tower._metrics_fetcher = lambda url: f'security_verdicts_total{{stage="ingest",action="block"}} {values["value"]}\n'
    # Two days of one block per hour.
    for hour in range(48, 0, -1):
        env["clock"]["now"] = NOW - timedelta(hours=hour)
        values["value"] += 1
        tower.run_once()
    env["clock"]["now"] = NOW
    values["value"] += 40
    detectors = {d["detector"] for d in tower.run_once().detections}
    assert "verdict_rate" in detectors


def test_incident_store_api_dedups_and_updates(tmp_path, monkeypatch):
    monkeypatch.setenv("SECURITY_INCIDENT_DB", str(tmp_path / "inc.sqlite3"))
    first = incidents_module.open_incident("watchtower", "high", title="x", trace_ids=["a"], dedup_key="k")
    second = incidents_module.open_incident("watchtower", "critical", title="x", trace_ids=["b"], dedup_key="k")
    assert first.id == second.id and second.trace_ids == ["a", "b"] and second.severity == "critical"
    assert datetime.fromisoformat(second.sla_due) - datetime.fromisoformat(second.detected_at) == timedelta(hours=24)
    fixed = incidents_module.update(first.id, status="fixed", fixed_at=incidents_module.now_iso())
    assert fixed.status == "fixed" and incidents_module.list_open() == []
    third = incidents_module.open_incident("watchtower", "low", dedup_key="k")
    assert third.id != first.id
    with pytest.raises(ValueError):
        incidents_module.update(third.id, source="tampered")


def test_cli_run_once(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(tmp_path / "orders.jsonl"))
    monkeypatch.setenv("WATCHTOWER_STATE_PATH", str(tmp_path / "state.json"))
    monkeypatch.setenv("WATCHTOWER_HEARTBEAT_DIR", str(tmp_path / "hb"))
    assert wt.main(["run", "--once"]) == 0
    assert json.loads(capsys.readouterr().out)["detections"] == []
