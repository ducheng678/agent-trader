"""OBS-06: rebuild one decision from its trace across every store, and re-run it offline."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from market_agent.ops.replay import capture as replay_capture
from market_agent.ops.replay.__main__ import main

SECRET = "sk-proj-" + "Z" * 40


def _record_decision(tmp_path: Path):
    """Run one governed decision offline (reference responder), recording its inputs and responses."""
    from market_agent.convergence import decisions
    from market_agent.evaluation import faults

    case = faults.FAULT_FIXTURE[0]
    request = faults.workflow_request(case, salt="obs06")
    start = faults._epoch(case["task_input"]["as_of"]) + 60.0
    from market_agent.ops.replay.rerun import prompt_manager_for_release

    capture_path = tmp_path / "replay" / "captures.jsonl"
    assert replay_capture.record_request(request, as_of_epoch=start, path=capture_path)
    client = replay_capture.RecordingModelClient(faults.default_model_client(), capture_path)
    manager, digest = prompt_manager_for_release("default-v1")
    run = faults.run_workflow(request, model_client=client, plan=None, start_epoch=start,
                              prompt_release_manager=manager)
    assert replay_capture.record_prompt_release(request, digest, path=capture_path)
    governed = decisions.governed_decision_from_result(run.result, symbol=request.active_symbol)
    assert governed["action"] == "long"
    return request, governed, capture_path, start


def _build_trace(tmp_path: Path):
    from market_agent.approvals import ApprovalRecord, SqliteApprovalStore
    from market_agent.convergence import decisions
    from market_agent.convergence.store import ComparisonStore
    from market_agent.execution.order_journal import OrderJournal
    from market_agent.ops import budget_ledger
    from market_agent.workflow_audit import AuditStore
    from market_agent.workflow_session import SQLiteHarnessEventStore

    request, governed, capture_path, start = _record_decision(tmp_path)
    trace = request.trace_id
    paths = {"capture": capture_path}

    # Watcher event (the trace's origin) and an unrelated one; the consumer offset is past both.
    events = tmp_path / "events.jsonl"
    other = {"source": "rss", "item_id": "other", "title": "Unrelated", "seen_at": "2027-01-01T00:00:00Z"}
    mine = {"source": "rss", "item_id": "etf-1", "title": "Bitcoin ETF inflows surge", "trace_id": trace,
            "seen_at": "2027-01-02T00:00:00Z"}
    events.write_text(json.dumps(other) + "\n" + json.dumps(mine) + "\n", encoding="utf-8")
    offset = tmp_path / "events.offset.json"
    offset.write_text(json.dumps({"offset": events.stat().st_size}), encoding="utf-8")
    paths.update(events=events, events_offset=offset)

    # Structured logs, one carrying a secret that must not reach the report.
    logs = tmp_path / "trader.log.jsonl"
    logs.write_text("\n".join([
        json.dumps({"ts": "2027-01-02T00:00:01.000Z", "level": "INFO", "message": "[decision_start] passive",
                    "trace_id": trace}),
        json.dumps({"ts": "2027-01-02T00:00:02.000Z", "level": "WARNING",
                    "message": f"provider said api_key={SECRET}", "trace_id": trace}),
        json.dumps({"ts": "2027-01-02T00:00:03.000Z", "level": "INFO", "message": "other", "trace_id": "x" * 32}),
        "not json at all",
    ]) + "\n", encoding="utf-8")
    paths["logs"] = logs

    verdicts = tmp_path / "verdicts.jsonl"
    verdicts.write_text(json.dumps({"trace_id": trace, "ts": "2027-01-02T00:00:01.500Z", "stage": "ingest",
                                    "action": "flag"}) + "\n", encoding="utf-8")
    paths["verdicts"] = verdicts

    journal = OrderJournal(tmp_path / "journal" / "orders.jsonl")
    workflow_id = request.workflow_id
    journal.append("legacy_decision", {"workflow_id": workflow_id, "decision": {"action": "long"},
                                       "outcome": "success"}, trace_id=trace)
    journal.append("shadow_intent", {"workflow_id": workflow_id, "intent": governed, "status": "completed",
                                     "executed": False}, trace_id=trace)
    journal.append("note", {"text": "other"}, trace_id="y" * 32)
    paths["journal"] = journal.path

    shadow = ComparisonStore(tmp_path / "shadow.sqlite3")
    legacy = {"action": "long", "entry_price": 100000.0, "stop_price": 98000.0, "confidence": 0.7,
              "execute_now": True, "symbol": "BTC", "no_trade_reason": ""}
    shadow.record(workflow_id=workflow_id, trace_id=trace, reason="passive_event_trigger", symbol="BTC",
                  decision_source="shadow", governed_status="completed", legacy=legacy, governed=governed,
                  comparison=decisions.compare(legacy, governed), legacy_latency_ms=1200.0,
                  governed_latency_ms=900.0, legacy_cost_usd=0.02, governed_cost_usd=0.01,
                  mark_at_decision=100000.0, created_at=start + 5)
    shadow.close()
    paths["shadow_db"] = tmp_path / "shadow.sqlite3"

    audit_path = tmp_path / "audit.sqlite3"
    AuditStore(audit_path)
    with sqlite3.connect(audit_path) as connection:
        connection.execute(
            "INSERT INTO audit_events (event_id, trace_id, workflow_id, sequence, occurred_at, actor, event_type, "
            "status, latency_ms, token_usage, cached_token_usage, estimated_cost, cumulative_cost, model, "
            "source_references, payload) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("ev-1", trace, workflow_id, 1, "2027-01-02T00:00:04+00:00", "coordinator", "model_call", "succeeded",
             120, 900, 0, 0.004, 0.004, "gpt-5.6-terra", "[]", json.dumps({"authorization": "Bearer " + SECRET})))
    paths["audit_db"] = audit_path

    harness_path = tmp_path / "harness.sqlite3"
    SQLiteHarnessEventStore(harness_path)
    with sqlite3.connect(harness_path) as connection:
        connection.execute("INSERT INTO harness_runs VALUES (?,?,?,?,?)", ("run-1", trace, 2, 2, "h2"))
        for sequence, event_type, payload in ((1, "node_checkpoint_recorded", {"node": "technical"}),
                                              (2, "run_succeeded", {"host_receipt": "{\"receipt\":1}"})):
            event = {"event_type": event_type, "occurred_at": f"2027-01-02T00:00:0{4 + sequence}+00:00",
                     "payload": payload, "transition": {"from_state": "running", "to_state": "succeeded",
                                                        "reason_code": "accepted"} if sequence == 2 else None}
            connection.execute("INSERT INTO harness_events VALUES (?,?,?,?,?,?,?,?)",
                               (f"he-{sequence}", "run-1", trace, sequence, sequence, f"h{sequence}", None,
                                json.dumps(event)))
    paths["harness_db"] = harness_path

    approvals = SqliteApprovalStore(tmp_path / "approvals.sqlite3")
    approvals.create(ApprovalRecord(
        approval_id="apr-1", workflow_id=workflow_id, trace_id=trace, symbol="BTC", action="long",
        intent_json="{}", reasons=("new_symbol",), evidence_summary="ETF inflows", created_at=start + 6,
        expires_at=start + 600))
    paths["approvals_db"] = tmp_path / "approvals.sqlite3"

    ledger = budget_ledger.SqliteSpendLedger(tmp_path / "ledger.sqlite3")
    ledger.record(budget_ledger.SpendEntry(cost_usd=0.004, model="gpt-5.6-terra", tenant="shadow", path="governed",
                                           agent="workflow.technical.v1", trace_id=trace, recorded_at=start + 3))
    paths["ledger_db"] = tmp_path / "ledger.sqlite3"
    return request, governed, paths


def _args(trace: str, paths: dict, *extra: str) -> list[str]:
    argv = [trace]
    for key, value in paths.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return argv + list(extra)


def test_replay_rebuilds_the_timeline_from_every_source(tmp_path, capsys):
    request, governed, paths = _build_trace(tmp_path)
    trace = request.trace_id
    assert main(_args(trace, paths, "--format", "json")) == 0
    raw = capsys.readouterr().out
    report = json.loads(raw)
    assert SECRET not in raw  # structured_logging redaction
    assert report["found"] and report["workflow_ids"] == [request.workflow_id]
    found = {status["name"]: status for status in report["sources"]}
    for name in ("logs", "events", "security_verdicts", "order_journal", "convergence", "workflow_audit",
                 "harness_events", "approvals", "spend_ledger", "replay_capture"):
        assert found[name]["status"] == "found", name
    assert found["logs"]["count"] == 2 and found["order_journal"]["count"] == 2
    assert found["graph_checkpoints"]["status"] == "not_configured"
    kinds = [(item["source"], item["kind"]) for item in report["timeline"]]
    assert ("harness_events", "receipt") in kinds and ("harness_events", "checkpoint") in kinds
    assert ("approvals", "approval_request") in kinds and ("security_verdicts", "verdict") in kinds
    event = next(item for item in report["timeline"] if item["source"] == "events")
    assert event["detail"]["item_id"] == "etf-1" and event["detail"]["consumed"] is True
    assert event["detail"]["offset"] > 0
    times = [item["ts"] for item in report["timeline"] if item["ts"] is not None]
    assert times == sorted(times)
    summary = report["summary"]
    assert summary["governed"]["action"] == "long" and summary["agreement"] is True
    assert summary["model_calls"] == 1 and summary["approvals"] == [{"approval_id": "apr-1", "status": "pending"}]

    assert main(_args(trace, paths)) == 0
    markdown = capsys.readouterr().out
    assert markdown.startswith(f"# Decision replay: trace `{trace}`")
    assert "## Timeline" in markdown and "shadow_intent long" in markdown and SECRET not in markdown


def test_rerun_with_recorded_responses_reproduces_the_decision(tmp_path, capsys):
    request, governed, paths = _build_trace(tmp_path)
    out = tmp_path / "report.json"
    assert main(_args(request.trace_id, paths, "--rerun", "--format", "json", "--output", str(out))) == 0
    rerun = json.loads(out.read_text(encoding="utf-8"))["rerun"]
    assert rerun["ran"] and rerun["provider"].startswith("recorded")
    assert rerun["matches"] is True and rerun["diff"] == [] and rerun["missing"] == []
    assert rerun["outcome"]["action"] == "long" and rerun["recorded_source"].startswith("convergence row")


def test_rerun_diff_and_scripted_provider(tmp_path, capsys):
    request, governed, paths = _build_trace(tmp_path)
    script = tmp_path / "abstain.json"
    script.write_text(json.dumps({"schema_version": "scripted-responses-v1", "cases": {}, "defaults": {}}),
                      encoding="utf-8")
    # Every specialist abstains under the script: the rerun is no-trade, the recorded decision was long.
    assert main(_args(request.trace_id, paths, "--rerun", "--script", str(script))) == 1
    markdown = capsys.readouterr().out
    assert "## Rerun" in markdown and "| action | long | no_trade |" in markdown


def test_rerun_says_what_is_missing(tmp_path, capsys):
    request, governed, paths = _build_trace(tmp_path)
    # No recorded request at all.
    empty = tmp_path / "empty-capture.jsonl"
    empty.write_text("", encoding="utf-8")
    assert main(_args(request.trace_id, {**paths, "capture": empty}, "--rerun", "--format", "json")) == 2
    rerun = json.loads(capsys.readouterr().out)["rerun"]
    assert rerun["ran"] is False and "WorkflowRequest" in rerun["missing"][0]
    # The request but no responses and no script.
    only_request = tmp_path / "request-only.jsonl"
    only_request.write_text("".join(line + "\n" for line in paths["capture"].read_text().splitlines()
                                    if '"kind": "request"' in line or '"kind": "prompt_release"' in line),
                            encoding="utf-8")
    assert main(_args(request.trace_id, {**paths, "capture": only_request}, "--rerun", "--format", "json")) == 2
    rerun = json.loads(capsys.readouterr().out)["rerun"]
    assert rerun["ran"] is False and "recorded model responses" in rerun["missing"][0]
    # Too few recorded responses: the rerun runs, names each missing response, and still diffs.
    partial = tmp_path / "partial.jsonl"
    lines = paths["capture"].read_text().splitlines()
    pins = [line for line in lines if '"kind": "prompt_release"' in line]
    partial.write_text("\n".join(lines[:2] + pins) + "\n", encoding="utf-8")
    code = main(_args(request.trace_id, {**paths, "capture": partial}, "--rerun", "--format", "json"))
    rerun = json.loads(capsys.readouterr().out)["rerun"]
    assert rerun["ran"] is True and any(item.startswith("recorded response for") for item in rerun["missing"])
    assert code in (0, 1)


def test_unknown_trace_and_capture_redaction(tmp_path, capsys, monkeypatch):
    assert main(["f" * 32, "--journal", str(tmp_path / "nope.jsonl"), "--format", "json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["found"] is False and "order_journal" in report["missing_sources"]
    # Capture is off unless configured; when on, secrets are redacted on write.
    monkeypatch.delenv("DECISION_REPLAY_CAPTURE_PATH", raising=False)
    assert replay_capture.maybe_recording_client(object.__new__(_Echo)).__class__ is _Echo
    monkeypatch.setenv("DECISION_REPLAY_CAPTURE_PATH", str(tmp_path / "cap.jsonl"))
    client = replay_capture.maybe_recording_client(_Echo())
    assert isinstance(client, replay_capture.RecordingModelClient)
    client.invoke(_Request())
    assert SECRET not in (tmp_path / "cap.jsonl").read_text(encoding="utf-8")


class _Request:
    trace_id = "c" * 32
    output_schema_id = "workflow.technical.v1"
    attempt = 1
    model_tier = None


class _Echo:
    def invoke(self, request):
        from types import SimpleNamespace

        return SimpleNamespace(content=f"token={SECRET}", usage=None)


def test_replay_capture_time_is_recorded(tmp_path):
    request, governed, capture_path, start = _record_decision(tmp_path)
    loaded = replay_capture.load_capture(request.trace_id, capture_path)
    assert loaded.request["as_of_epoch"] == pytest.approx(start)
    assert loaded.responses and all(item["schema_id"].startswith("workflow.") for item in loaded.responses)
    assert loaded.request["captured_at"] <= time.time()
