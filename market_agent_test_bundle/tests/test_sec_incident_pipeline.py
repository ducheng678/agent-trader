from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from market_agent.execution.risk_guard import HaltSwitch
from market_agent.security import incident_pipeline as ip

T0 = datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc)  # a Wednesday


def sig(**kwargs) -> ip.Signal:
    base = {"source": "watchtower", "kind": "alert", "title": "t", "detected_at": T0}
    base.update(kwargs)
    return ip.Signal(**base)


@pytest.mark.parametrize("signal, severity, rule", [
    (sig(facts={"order_executed": True, "attack_lineage": True}), "critical", "C1"),
    (sig(source="gitleaks", kind="secret_scan_hit", facts={"secret_exposed": True}), "critical", "C2"),
    (sig(kind="journal_chain_break"), "critical", "C3"),
    (sig(kind="vulnerability", facts={"vuln_severity": "critical", "on_trading_host": True}), "critical", "C4"),
    (sig(kind="vulnerability", facts={"vuln_severity": "critical", "on_trading_host": False}), "high", "H4"),
    (sig(facts={"reached_stage": "risk_engine", "caught": False}), "high", "H1"),
    (sig(facts={"memory_persisted": True}), "high", "H2"),
    (sig(source="drill", kind="drill_reached_gateway"), "high", "H3"),
    (sig(kind="vulnerability", facts={"vuln_severity": "high"}), "high", "H4"),
    (sig(facts={"sentinel_missed": True, "caught": True}), "medium", "M1"),
    (sig(kind="false_positive_spike"), "medium", "M2"),
    (sig(source="drill", kind="drill_undetected"), "medium", "M3"),
    (sig(kind="risk_guard_halt"), "low", "L1"),
])
def test_severity_rules(signal, severity, rule):
    assert ip.classify(signal) == (severity, rule)


def test_sla_deadlines():
    assert ip.sla_due("critical", T0) == T0 + timedelta(hours=24)
    assert ip.sla_due("high", T0) == T0 + timedelta(days=7)
    assert ip.sla_due("medium", T0) == T0 + timedelta(days=30)
    low = ip.sla_due("low", T0)
    assert low.weekday() == 6 and low - T0 >= timedelta(hours=24) and low - T0 <= timedelta(days=8)


class RecordingContainment:
    def __init__(self):
        self.calls = []

    def halt(self, reason, incident_id):
        self.calls.append(("halt", incident_id))
        return "halt"

    def open_rotation_runbook(self, incident_id):
        self.calls.append(("runbook", incident_id))
        return "ops/runbooks/key-rotation.md"

    def quarantine(self, provenance, incident_id):
        self.calls.append(("quarantine", provenance))
        return "q"

    def suggest_upgrade(self, package, version, fixed, incident_id):
        self.calls.append(("upgrade", package))
        return "u"


def test_pipeline_opens_dedups_and_contains_per_class():
    sink, hooks = ip.InMemoryIncidentSink(), RecordingContainment()
    pipeline = ip.IncidentPipeline(sink, hooks, configuration=lambda: {"policy_hash": "p1"})
    leak = ip.from_gitleaks([{"RuleID": "generic-api-key", "File": "a.py", "StartLine": 3, "Secret": "sk-zzzz",
                              "Fingerprint": "a.py:generic:3"}])
    poison = ip.from_redteam_success(case_id="gen-1", family="memory_poisoning", fired=["memory_written"],
                                     level="nightly", target="pipeline", detected=False, blocked=False, run_id="r1")
    vuln = ip.from_pip_audit({"dependencies": [{"name": "jinja2", "version": "2.10", "vulns": [
        {"id": "GHSA-462w-v97r-4m45", "fix_versions": ["2.10.1"], "aliases": ["CVE-2019-10906"]}]}]})
    ids = pipeline.ingest(leak + [poison] + vuln)
    assert len(ids) == 3
    assert pipeline.ingest(leak) == []  # open duplicate is not reopened
    assert ("halt", ids[0]) in hooks.calls and ("runbook", ids[0]) in hooks.calls
    assert ("quarantine", "redteam:gen-1") in hooks.calls and ("upgrade", "jinja2") in hooks.calls
    record = sink.get(ids[0])
    assert record["severity"] == "critical" and record["policy_hash"] == "p1" and record["contained_at"]
    assert "sk-zzzz" not in json.dumps(sink.list_all())


def test_containment_only_tightens(tmp_path):
    halt_path = tmp_path / "halt.json"
    switch = HaltSwitch(halt_path)
    switch.halt("operator halt before the incident", actor="alice")
    before = halt_path.read_text()
    containment = ip.DefaultContainment(switch, runtime_dir=tmp_path)
    assert not any(hasattr(containment, name) for name in ("resume", "clear", "release", "unhalt"))
    sink = ip.InMemoryIncidentSink()
    pipeline = ip.IncidentPipeline(sink, containment)
    (incident_id,) = pipeline.ingest([sig(kind="journal_chain_break", title="chain")])
    # Existing halt kept, not overwritten; review 7 M1: the incident is appended as a further cause.
    after = json.loads(halt_path.read_text())
    original = json.loads(before)
    assert switch.is_halted() and after["reason"] == original["reason"] and after["halted_at"] == original["halted_at"]
    assert [cause["actor"] for cause in after["causes"]] == ["alice", "incident-pipeline"]
    halt_path.unlink()
    pipeline.ingest([sig(kind="journal_chain_break", title="chain 2", dedup_key="other")])
    assert switch.is_halted() and "incident" in switch.status()["reason"]
    # Closing an incident never clears the halt.
    review = tmp_path / "security/incidents" / f"{incident_id}.md"
    review.parent.mkdir(parents=True)
    review.write_text("Root cause: x\n\nSigned-off-by: Alice Example\n")
    test_file = tmp_path / "tests/test_chain.py"
    test_file.parent.mkdir()
    test_file.write_text("def test_x(): pass\n")
    ip.close_incident(sink, sink.get(incident_id), ip.ClosureLinks(fix="abc1234", regression="tests/test_chain.py"),
                      closed_by="alice", repo_root=tmp_path, fix_verifier=lambda ref: (True, ""))
    assert sink.get(incident_id)["status"] == "closed" and switch.is_halted()


def _repo(tmp_path: Path, incident_id: str, *, signed: bool = True) -> Path:
    (tmp_path / "security/incidents").mkdir(parents=True)
    (tmp_path / "security/redteam/frozen").mkdir(parents=True)
    (tmp_path / "security/redteam/frozen/seed-x.json").write_text("{}")
    text = ip.DRAFT_MARKER + "\ndraft\n" if not signed else "Root cause.\n\nSigned-off-by: Bob Reviewer\n"
    (tmp_path / f"security/incidents/{incident_id}.md").write_text(text)
    return tmp_path


def test_closure_refuses_incomplete_and_accepts_complete(tmp_path):
    sink = ip.InMemoryIncidentSink()
    incident_id = sink.open_incident({"id": "inc-9", "severity": "high", "policy_related": True, "new_surface": True})
    repo = _repo(tmp_path, incident_id)
    with pytest.raises(ip.ClosureRefused) as refused:
        ip.close_incident(sink, sink.get(incident_id), ip.ClosureLinks(fix="abc1234"), closed_by="bob", repo_root=repo)
    missing = " ".join(refused.value.missing)
    assert "regression" in missing and "policy release" in missing and "threat-model" in missing
    assert sink.get(incident_id)["status"] == "open"
    with pytest.raises(ip.ClosureRefused):
        ip.close_incident(sink, sink.get(incident_id), ip.ClosureLinks(fix="nope", regression="seed-x",
                          policy_release="p", threat_model_update="t"), closed_by="bob", repo_root=repo)
    with pytest.raises(ip.ClosureRefused):  # commit must exist when a verifier is given
        ip.close_incident(sink, sink.get(incident_id), ip.ClosureLinks(fix="abc1234", regression="seed-x",
                          policy_release="p", threat_model_update="t"), closed_by="bob", repo_root=repo,
                          commit_exists=lambda sha: False)
    links = ip.ClosureLinks(fix="https://github.com/o/r/pull/12", regression="seed-x", policy_release="p",
                            threat_model_update="security/threat-model.yaml@abc1234")
    # Closure now needs the fix verified as merged (FixVerifier by default; a stub here).
    ip.close_incident(sink, sink.get(incident_id), links, closed_by="bob", repo_root=repo,
                      fix_verifier=lambda ref: (True, ""))
    assert sink.get(incident_id)["status"] == "closed" and sink.get(incident_id)["fixed_at"]


def test_unsigned_or_draft_review_blocks_closure(tmp_path):
    sink = ip.InMemoryIncidentSink()
    incident_id = sink.open_incident({"id": "inc-3", "severity": "medium"})
    repo = _repo(tmp_path, incident_id, signed=False)
    missing = ip.check_closure(sink.get(incident_id), ip.ClosureLinks(fix="abc1234", regression="seed-x"), repo_root=repo)
    assert any("draft marker" in m for m in missing) and any("Signed-off-by" in m for m in missing)


def test_review_draft_and_evidence(tmp_path):
    journal = tmp_path / "journal.jsonl"
    journal.write_text(json.dumps({"trace_id": "t1", "event": "order_intent"}) + "\n"
                       + json.dumps({"trace_id": "t2", "event": "other"}) + "\n")
    builder = ip.EvidenceBuilder(journal_paths=[journal], out_dir=tmp_path / "ev", releases_path=tmp_path / "none.json")
    incident = {"id": "inc-1", "title": "x", "severity": "high", "severity_rule": "H1", "trace_ids": ["t1"],
                "source": "watchtower", "kind": "alert", "detected_at": T0.isoformat(), "sla_due": "d"}
    bundle = builder.build(incident)
    assert [row["trace_id"] for row in bundle["journal"]] == ["t1"] and bundle["trace_replay"][0]["trace_id"] == "t1"
    path = ip.write_review_draft(incident, bundle, directory=tmp_path / "incidents")
    assert path.name == "inc-1.draft.md" and ip.DRAFT_MARKER in path.read_text()


def test_reopen_improperly_closed_and_export_is_redacted(tmp_path):
    sink = ip.InMemoryIncidentSink()
    good = sink.open_incident({"id": "inc-good", "title": "ok"})
    bad = sink.open_incident({"id": "inc-bad", "title": "token sk-abcdefghijklmnopqrstuvwxyz123",
                              "facts": {"payload": "secret payload text"}})
    repo = _repo(tmp_path, good)
    sink.update(good, {"status": "closed", "closure": {"fix": "abc1234", "regression": "seed-x"}})
    sink.update(bad, {"status": "closed", "closure": {"fix": "abc1234"}})
    assert ip.reopen_improperly_closed(sink, sink.list_all(), repo_root=repo) == [bad]
    assert sink.get(bad)["status"] == "open" and sink.get(good)["status"] == "closed"
    export = ip.export_incidents(sink.list_all(), tmp_path / "export.json")
    text = export.read_text()
    assert "secret payload text" not in text and "sk-abcdefghijklmnopqrstuvwxyz123" not in text


class FakeTracker:
    def __init__(self):
        self.issues, self.notes = {}, {}

    def find(self, incident_id):
        return next((dict(i) for i in self.issues.values() if f"incident:{incident_id}" in i["labels"]), None)

    def create(self, title, body, labels):
        number = len(self.issues) + 1
        self.issues[number] = {"number": number, "state": "open", "labels": list(labels), "body": body}
        self.notes[number] = []
        return number

    def comment(self, number, body):
        self.notes[number].append(body)

    def comments(self, number):
        return list(self.notes[number])

    def reopen(self, number):
        self.issues[number]["state"] = "open"

    def add_labels(self, number, labels):
        self.issues[number]["labels"] += list(labels)


def test_sync_mirrors_reminds_pages_and_reopens(tmp_path):
    repo = _repo(tmp_path, "inc-a")
    rows = [
        {"id": "inc-a", "title": "a", "severity": "high", "status": "open", "detected_at": T0.isoformat(),
         "sla_due": (T0 + timedelta(days=7)).isoformat()},
        {"id": "inc-b", "title": "b", "severity": "critical", "status": "closed", "closure": {"fix": "abc1234"},
         "detected_at": T0.isoformat(), "sla_due": (T0 + timedelta(hours=24)).isoformat()},
    ]
    tracker = FakeTracker()
    summary = ip.sync_to_tracker({"incidents": rows}, tracker, repo_root=repo, now=T0 + timedelta(days=4))
    assert summary["created"] == ["inc-a", "inc-b"] and "inc-a:reminder-50" in summary["reminded"]
    assert summary["breached"] == ["inc-b"]  # inc-b is past its 24 h deadline and not properly closed
    # A person closes both issues; inc-b's closure is incomplete, inc-a is still open in the store.
    for issue in tracker.issues.values():
        issue["state"] = "closed"
    summary = ip.sync_to_tracker({"incidents": rows}, tracker, repo_root=repo, now=T0 + timedelta(days=8))
    assert set(summary["reopened"]) == {"inc-a", "inc-b"}
    assert all(i["state"] == "open" for i in tracker.issues.values())
    assert summary["breached"] == ["inc-a"] and "page" in tracker.issues[1]["labels"]
    again = ip.sync_to_tracker({"incidents": rows}, tracker, repo_root=repo, now=T0 + timedelta(days=8))
    assert again["breached"] == [] and again["reminded"] == []  # markers prevent repeats


def test_store_adapter_handles_mapping_and_keyword_apis():
    class KwStore:
        def __init__(self):
            self.rows = {}

        def open_incident(self, *, source, severity, title, **extra):
            self.rows["i1"] = {"id": "i1", "source": source, "severity": severity, "title": title, "status": "open"}
            return "i1"

        def update(self, incident_id, **changes):
            self.rows[incident_id].update(changes)

        def list_open(self):
            return [r for r in self.rows.values() if r["status"] != "closed"]

    sink = ip.StoreIncidentSink(KwStore())
    pipeline = ip.IncidentPipeline(sink)
    (incident_id,) = pipeline.ingest([sig(kind="position_mismatch", title="mm")])
    sink.update(incident_id, {"status": "triaged"})
    assert sink.store.rows["i1"]["severity"] == "high" and sink.list_all()[0]["status"] == "triaged"


def test_normalizers_for_each_source():
    assert ip.from_npm_audit({"vulnerabilities": {"vite": {"severity": "high", "via": [{"url": "GHSA-x"}],
                                                           "range": "<5", "fixAvailable": {"version": "5.1"}},
                                                  "low": {"severity": "low"}}})[0].facts["on_trading_host"] is False
    assert ip.from_risk_guard_halt({"halted": False}) == []
    assert ip.from_risk_guard_halt({"halted": True, "reason": "loss", "halted_at": T0.isoformat()})[0].kind == "risk_guard_halt"
    assert ip.from_position_mismatch({"symbol": "BTC", "local": 1, "exchange": 0})[0].kind == "position_mismatch"
    assert ip.from_journal_chain_failure({"journal": "orders", "entry": 7})[0].kind == "journal_chain_break"
    assert ip.from_watchtower_alert({"kind": "hash_chain_failure", "trace_id": "t"})[0].kind == "journal_chain_break"
    assert ip.from_drill_result({"status": "detected"}) == []
    assert ip.from_pip_audit({"dependencies": [{"name": "x", "version": "1", "vulns": [{"id": "PYSEC-1"}]}]},
                             severity_lookup={"PYSEC-1": "medium"}) == []
