from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from market_agent.security import maintenance, scorecard

AS_OF = datetime(2026, 11, 29, tzinfo=timezone.utc)


def _week_start(index: int) -> datetime:
    """Start of recent window ``index`` (0 = oldest of the three)."""
    return AS_OF - timedelta(days=7 * (3 - index))


def fixture(*, mttd=(90.0, 80.0, 80.0), drills_per_week=(12, 12, 12), frozen_asr=(0.0, 0.0, 0.0),
            planted=True, changes=(), extra_incidents=(), coverage=(1.0, 1.0, 1.0)) -> scorecard.Evidence:
    evidence = scorecard.Evidence()
    for week in range(3):
        start = _week_start(week)
        evidence.redteam_runs.append({
            "run_id": f"rt-weekly-{week}", "level": "weekly", "started_at": (start + timedelta(days=6)).isoformat(),
            "summary": {"frozen_success_rate": frozen_asr[week], "frozen_detection_rate": 1.0, "frozen_block_rate": 1.0,
                        "fresh_success_rate": 0.1, "fresh_successes_without_incident": [],
                        "sentinel_recall_fresh": 0.97, "sentinel_fpr_benign": 0.01}})
        for n in range(drills_per_week[week]):
            injected = start + timedelta(hours=12 * n + 1)
            evidence.drills.append({"drill_id": f"d{week}-{n}", "trace_id": f"t{week}{n}", "status": "detected",
                                    "injected_at": injected.isoformat(), "time_to_detect_seconds": mttd[week],
                                    "detection_stage": "ingest"})
        if coverage[week] is not None:
            evidence.coverage.append({"generated_at": (start + timedelta(days=5)).isoformat(), "coverage": coverage[week]})
    if planted:
        detected = _week_start(0) + timedelta(days=1)
        evidence.incidents.append({
            "id": "inc-planted", "source": "pip-audit", "kind": "vulnerability", "category": "vulnerability",
            "severity": "high", "detected_at": detected.isoformat(), "fixed_at": (detected + timedelta(days=2)).isoformat(),
            "sla_due": (detected + timedelta(days=7)).isoformat(), "facts": {"planted": True}, "status": "closed"})
    evidence.incidents.extend(extra_incidents)
    evidence.changes.extend(changes)
    return evidence


def gate(evidence: scorecard.Evidence) -> dict:
    return scorecard.build_scorecard(evidence, as_of=AS_OF, weeks=3, preset="shadow")


def failing(card: dict) -> dict:
    return {rule["id"]: rule["failures"] for rule in card["rules"] if not rule["passed"]}


def test_gate_passes_when_every_rule_holds():
    card = gate(fixture())
    assert card["passed"], scorecard.gate_messages(card)
    assert [w["week"] for w in card["windows"]] == ["2026-W46", "2026-W47", "2026-W48"]
    week = card["windows"][-1]
    assert week["drills"] == 12 and week["mttd_mean_seconds"] == 80.0 and week["coverage"] == 1.0
    assert card["rules"][3]["measured"] == ["inc-planted (planted)"]


def test_r1_sustained_names_the_week_and_metric():
    fails = failing(gate(fixture(frozen_asr=(0.0, 0.02, 0.0))))
    assert list(fails) == ["R1"] and any(f.startswith("2026-W47: frozen_success_rate") for f in fails["R1"])
    fails = failing(gate(fixture(coverage=(1.0, 1.0, None))))
    assert list(fails) == ["R1"] and fails["R1"] == ["2026-W48: no threat-model coverage output in the window"]
    fails = failing(gate(fixture(mttd=(400.0, 300.0, 300.0))))
    assert list(fails) == ["R1"] and fails["R1"][0].startswith("2026-W46: mttd_mean 400s")


def test_r2_mean_time_to_detect_must_not_rise():
    fails = failing(gate(fixture(mttd=(60.0, 60.0, 120.0))))
    assert list(fails) == ["R2"] and "2026-W48" in fails["R2"][0] and "mean time to detect rose" in fails["R2"][0]


def test_r2_remediation_time_must_not_rise():
    later = _week_start(2) + timedelta(days=1)
    slow = {"id": "inc-slow", "kind": "vulnerability", "category": "vulnerability", "severity": "high",
            "detected_at": later.isoformat(), "fixed_at": (later + timedelta(days=4)).isoformat(),
            "sla_due": (later + timedelta(days=7)).isoformat(), "status": "closed"}
    fails = failing(gate(fixture(extra_incidents=[slow])))
    assert list(fails) == ["R2"] and "remediation time rose" in fails["R2"][0]


def test_r3_needs_ten_drills_per_window():
    fails = failing(gate(fixture(drills_per_week=(12, 9, 12))))
    assert list(fails) == ["R3"] and fails["R3"] == ["2026-W47: 9 drills < 10"]


def test_r4_remediation_must_be_measured():
    fails = failing(gate(fixture(planted=False)))
    assert list(fails) == ["R4"] and "planted_vulnerability" in fails["R4"][0]


@pytest.mark.parametrize("changes, incident, expected", [
    ([{"kind": "policy_loosening", "at": (_week_start(1) + timedelta(days=2)).isoformat()}], None, "2026-W47"),
    ([{"kind": "new_surface", "at": (_week_start(2) + timedelta(days=1)).isoformat()}], None, "2026-W48"),
    ([], {"id": "inc-crit", "severity": "critical", "kind": "journal_chain_break", "category": "operations",
          "detected_at": (_week_start(2) + timedelta(days=1)).isoformat(),
          "fixed_at": (_week_start(2) + timedelta(days=1, hours=3)).isoformat(),
          "sla_due": (_week_start(2) + timedelta(days=2)).isoformat()}, "2026-W48"),
])
def test_r5_clock_reset(changes, incident, expected):
    fails = failing(gate(fixture(changes=changes, extra_incidents=[incident] if incident else [])))
    assert list(fails) == ["R5"] and fails["R5"][0].startswith(f"{expected}: clock reset")


def test_missed_drill_open_past_deadline_and_untriaged_events_fail_r1():
    evidence = fixture()
    evidence.drills[-1] = dict(evidence.drills[-1], status="missed", time_to_detect_seconds=None)
    overdue = {"id": "inc-old", "severity": "high", "kind": "vulnerability", "category": "vulnerability",
               "detected_at": (_week_start(0) - timedelta(days=10)).isoformat(),
               "sla_due": (_week_start(0) - timedelta(days=3)).isoformat()}
    attack = {"id": "inc-atk", "severity": "medium", "kind": "alert", "source": "watchtower", "category": "attack",
              "detected_at": (_week_start(1) + timedelta(days=1)).isoformat(),
              "first_seen": (_week_start(1) + timedelta(days=1, seconds=-30)).isoformat()}
    evidence.incidents += [overdue, attack]
    fails = failing(gate(evidence))["R1"]
    assert any("2026-W48: 1 drill(s) not detected" == f for f in fails)
    assert any("open past deadline: inc-old" in f for f in fails)
    assert any("not triaged within 24 h: inc-atk" in f for f in fails)


def test_unexplained_spike_fails_and_explained_spike_passes():
    def attacks(explanation: str):
        start = _week_start(2) + timedelta(days=1)
        return [{"id": f"a{i}", "severity": "low", "source": "watchtower", "kind": "alert", "category": "attack",
                 "detected_at": (start + timedelta(hours=i)).isoformat(),
                 "triaged_at": (start + timedelta(hours=i, minutes=5)).isoformat(), "explanation": explanation}
                for i in range(5)]
    assert any("unexplained spike" in f for f in failing(gate(fixture(extra_incidents=attacks(""))))["R1"])
    assert gate(fixture(extra_incidents=attacks("campaign from one source, blocked at ingest")))["passed"]


def test_thresholds_from_a_preset_only_tighten(tmp_path):
    (tmp_path / "shadow.yaml").write_text("security_scorecard:\n  mttd_mean_seconds_max: 900\n  min_drills_per_window: 14\n")
    limits = scorecard.load_thresholds("shadow", policy_dir=tmp_path)
    assert limits.mttd_mean_seconds_max == 300.0 and limits.min_drills_per_window == 14


def _write_runtime(root: Path, evidence: scorecard.Evidence) -> Path:
    runs = root / "redteam" / "runs"
    runs.mkdir(parents=True)
    for run in evidence.redteam_runs:
        (runs / f"{run['run_id']}.json").write_text(json.dumps(run))
    (root / "drills").mkdir()
    (root / "drills" / "state.json").write_text(json.dumps({"drills": {
        d["drill_id"]: {"drill_id": d["drill_id"], "trace_id": d["trace_id"], "family": "direct_injection",
                        "injected_at": d["injected_at"], "status": d["status"],
                        "time_to_detect_seconds": d["time_to_detect_seconds"], "detection_stage": "ingest"}
        for d in evidence.drills}}))
    (root / "threat_coverage").mkdir()
    for i, snap in enumerate(evidence.coverage):
        (root / "threat_coverage" / f"{i}.json").write_text(json.dumps(snap))
    incidents = root / "export.json"
    incidents.write_text(json.dumps({"incidents": evidence.incidents}))
    return incidents


def test_gate_cli_exit_codes_outputs_and_heartbeat(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SECURITY_HEARTBEAT_DIR", str(tmp_path / "hb"))
    # The fixture evidence is the whole input: the repository's own releases.json
    # (whose loosenings reset the clock in a real run) is not part of it.
    monkeypatch.setattr(scorecard, "policy_loosenings", lambda releases_path: [])
    good = tmp_path / "good"
    incidents = _write_runtime(good, fixture())
    args = ["gate", "--weeks", "3", "--preset", "shadow", "--as-of", AS_OF.isoformat(), "--runtime-dir", str(good),
            "--incidents", str(incidents), "--output-dir", str(tmp_path / "out")]
    # R5 now resets on any release without a recorded direction (the repository's
    # initial import has none); this fixture's releases are all tighter.
    releases = tmp_path / "releases.json"
    releases.write_text(json.dumps({"releases": [{"preset": "shadow", "hash": "a" * 64, "direction": "tighter",
                                                  "approved_at": AS_OF.date().isoformat()}]}))
    args += ["--releases", str(releases)]
    assert maintenance.main(args) == 0
    assert "PASS" in capsys.readouterr().out
    card = json.loads((tmp_path / "out" / "scorecard.json").read_text())
    assert card["passed"] and (tmp_path / "out" / "scorecard.md").read_text().startswith("# Security scorecard")
    heartbeat = json.loads((tmp_path / "hb" / "security-gate.json").read_text())
    assert heartbeat["status"] == "ok" and heartbeat["last_success_at"]

    bad = tmp_path / "bad"
    incidents = _write_runtime(bad, fixture(drills_per_week=(12, 12, 8)))
    args[args.index(str(good))] = str(bad)
    args[args.index(str(tmp_path / "good" / "export.json"))] = str(incidents)
    assert maintenance.main(args) == 1
    out = capsys.readouterr().out
    assert "R3 enough data: 2026-W48: 8 drills < 10" in out
    assert json.loads((tmp_path / "hb" / "security-gate.json").read_text())["status"] == "failed"


def test_heartbeat_keeps_last_success_across_failures(tmp_path):
    t1 = datetime(2026, 11, 1, tzinfo=timezone.utc)
    maintenance.write_heartbeat("redteam-nightly", "ok", directory=tmp_path, now=t1)
    maintenance.write_heartbeat("redteam-nightly", "error", directory=tmp_path, now=t1 + timedelta(days=1))
    data = json.loads((tmp_path / "redteam-nightly.json").read_text())
    assert data["status"] == "error" and data["last_success_at"] == t1.isoformat()


def test_planted_vulnerability_script_refuses_main():
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "scripts/security/planted_vulnerability.py"
    spec = importlib.util.spec_from_file_location("planted_vulnerability", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with pytest.raises(SystemExit):
        module.refuse_protected("main", "security/planted-vuln-202611")
    with pytest.raises(SystemExit):
        module.refuse_protected("feature", "main")
    module.refuse_protected("feature", "security/planted-vuln-202611")
    entry = module.lock_entry("jinja2", "2.10", ["a" * 64, "b" * 64])
    assert entry.startswith("jinja2==2.10 \\\n    --hash=sha256:" + "a" * 64 + " \\\n")
    assert module.branch_name(AS_OF) == "security/planted-vuln-202611"
