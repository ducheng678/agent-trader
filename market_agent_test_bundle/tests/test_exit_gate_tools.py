"""Exit-gate operator tools: drill-record, fire-test-alert (fake Alertmanager) and boundary-run."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import threading

import pytest

from market_agent.ops.exit_gate import alerts
from market_agent.ops.exit_gate.__main__ import main
from market_agent.ops.exit_gate.context import GateContext
from market_agent.ops.exit_gate.dimensions import _boundary_item, drill_item
from market_agent.ops.exit_gate.drills import DRILL_SCHEMA, build_record, load_drills, record_hash, validate_record

NOW = datetime(2027, 3, 1, 12, 0, tzinfo=timezone.utc)


# ---- drill-record ------------------------------------------------------------


def test_drill_record_cli_writes_a_sealed_record(tmp_path, capsys):
    code = main(["drill-record", "--kind", "halt_flatten", "--network", "testnet", "--duration-seconds", "42",
                 "--operator", "alice", "--evidence", "runtime/drills/evidence/halt.log",
                 "--detail", "steps=halt,cancel_all,flatten", "--detail", "orders_cancelled=3",
                 "--drills-dir", str(tmp_path)])
    assert code == 0
    written = Path(json.loads(capsys.readouterr().out)["written"])
    record = json.loads(written.read_text(encoding="utf-8"))
    assert record["schema"] == DRILL_SCHEMA and record["kind"] == "halt_flatten"
    assert record["details"] == {"steps": ["halt", "cancel_all", "flatten"], "orders_cancelled": 3}
    assert record["record_hash"] == record_hash(record) and validate_record(record) == []
    assert load_drills(tmp_path).records[0][1]["drill_id"] == record["drill_id"]


def test_drill_record_refuses_to_guess(tmp_path, capsys):
    with pytest.raises(SystemExit):  # --operator, --evidence and --duration-seconds are required
        main(["drill-record", "--kind", "rollback", "--drills-dir", str(tmp_path)])
    future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    assert main(["drill-record", "--kind", "rollback", "--duration-seconds", "10", "--operator", "a",
                 "--evidence", "x", "--started-at", future, "--drills-dir", str(tmp_path)]) == 2
    assert main(["drill-record", "--kind", "rollback", "--duration-seconds", "-1", "--operator", "a",
                 "--evidence", "x", "--drills-dir", str(tmp_path)]) == 2
    assert main(["drill-record", "--kind", "rollback", "--duration-seconds", "5", "--operator", " ",
                 "--evidence", "x", "--drills-dir", str(tmp_path)]) == 2
    assert not list(tmp_path.glob("*.json"))


def test_a_record_written_by_another_tool_is_accepted_without_a_hash(tmp_path):
    record = build_record(kind="rollback", network="none", duration_seconds=95, operator="rollback_drill.py",
                          evidence=["runtime/drills/evidence/rollback.log"], now=NOW,
                          details={"component": "prompt", "from_release": "r3", "to_release": "r2"},
                          recorded_by="scripts/release/rollback_drill.py")
    record.pop("record_hash")
    (tmp_path / "rollback.json").write_text(json.dumps(record), encoding="utf-8")
    ctx = GateContext(now=NOW, drills_dir=tmp_path)
    item = drill_item(ctx, "rollback", "MNT-4", "rollback", min_passing=1)
    assert item.status == "PASS", item.detail


def test_since_ignores_older_drills(tmp_path):
    for days in (10, 1):
        started = NOW - timedelta(days=days)
        record = build_record(kind="restore", network="none", duration_seconds=60, operator="a", evidence=["x"],
                              started_at=started, now=started + timedelta(seconds=61))
        (tmp_path / f"r{days}.json").write_text(json.dumps(record), encoding="utf-8")
    assert len(load_drills(tmp_path).records) == 2
    assert len(load_drills(tmp_path, since=NOW - timedelta(days=5)).records) == 1


# ---- fire-test-alert -----------------------------------------------------------


class FakeAlertmanager:
    def __init__(self) -> None:
        self.posts: list[tuple[str, list]] = []
        received = self.posts

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - http.server API
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                received.append((self.path, json.loads(body)))
                self.send_response(200)
                self.end_headers()

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> "FakeAlertmanager":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def no_proxy(monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


def test_fire_test_alert_records_only_after_receipt(tmp_path, monkeypatch, capsys, no_proxy):
    pending, drills = tmp_path / "pending", tmp_path / "drills"
    with FakeAlertmanager() as fake:
        monkeypatch.setenv("ALERTMANAGER_URL", fake.url + "/")
        assert main(["fire-test-alert", "--alertname", "ModelBudgetAbove80Percent", "--pending-dir", str(pending),
                     "--drills-dir", str(drills)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert not drills.exists(), "pushing alone records nothing"
    path, alerts_sent = fake.posts[0]
    assert path == "/api/v2/alerts"
    labels, summary = alerts_sent[0]["labels"], alerts_sent[0]["annotations"]["summary"]
    assert labels["alertname"] == "ModelBudgetAbove80Percent" and labels["severity"] == "warning"
    assert labels["exit_gate_test"] == "true"
    code = summary.split("Receipt code ")[1].rstrip(".")
    assert code not in json.dumps(out), "the receipt code is only in the notification"
    test_id = out["test_id"]

    assert main(["fire-test-alert", "--confirm", test_id, "--receipt-code", "WRONG1", "--confirmed-by", "bob",
                 "--pending-dir", str(pending), "--drills-dir", str(drills)]) == 2
    assert not drills.exists()
    assert main(["fire-test-alert", "--confirm", test_id, "--receipt-code", code.lower(), "--confirmed-by", "bob",
                 "--pending-dir", str(pending), "--drills-dir", str(drills)]) == 0
    records = load_drills(drills).records
    assert len(records) == 1
    record = records[0][1]
    assert record["kind"] == "alert_fired" and record["operator"] == "bob"
    assert record["details"]["alertname"] == "ModelBudgetAbove80Percent" and record["details"]["confirmed_by"] == "bob"
    assert main(["fire-test-alert", "--confirm", test_id, "--receipt-code", code, "--confirmed-by", "bob",
                 "--pending-dir", str(pending), "--drills-dir", str(drills)]) == 2, "a receipt counts once"


def test_fire_test_alert_refuses_unknown_alert_and_missing_url(tmp_path, monkeypatch):
    monkeypatch.delenv("ALERTMANAGER_URL", raising=False)
    assert main(["fire-test-alert", "--alertname", "ModelBudgetAbove80Percent", "--pending-dir", str(tmp_path)]) == 2
    monkeypatch.setenv("ALERTMANAGER_URL", "ftp://example.invalid")
    assert main(["fire-test-alert", "--alertname", "ModelBudgetAbove80Percent", "--pending-dir", str(tmp_path)]) == 2
    with pytest.raises(alerts.AlertTestError):
        alerts.fire("NoSuchAlert", rules_root=GateContext(now=NOW).alert_rules_root, url="http://127.0.0.1:9",
                    pending_dir=tmp_path, transport=lambda *a: 200)


def test_alertmanager_error_records_nothing(tmp_path):
    with pytest.raises(alerts.AlertTestError):
        alerts.fire("TradingHalted", rules_root=GateContext(now=NOW).alert_rules_root, url="http://127.0.0.1:9",
                    pending_dir=tmp_path, transport=lambda *a: 500)
    assert not list(tmp_path.glob("*.json"))


# ---- boundary-run -------------------------------------------------------------


@pytest.mark.parametrize("body, exit_code, status", [
    ("def test_ok():\n    assert True\n", 0, "PASS"),
    ("def test_bad():\n    assert False\n", 1, "FAIL"),
    ("import pytest\n\n@pytest.mark.skip\ndef test_s():\n    pass\n", 0, "FAIL"),  # a skip is not a pass
])
def test_boundary_run_keeps_junit_as_evidence(tmp_path, capsys, body, exit_code, status):
    suite = tmp_path / "suite" / "test_tiny_boundary.py"
    suite.parent.mkdir()
    suite.write_text(body, encoding="utf-8")
    out = tmp_path / "evidence" / "boundary"
    code = main(["boundary-run", "--tests", str(suite), "--out", str(out)])
    assert code == exit_code
    assert (out / "junit.xml").is_file() and (out / "latest.json").is_file()
    ctx = GateContext(now=datetime.now(timezone.utc), evidence_dir=tmp_path / "evidence", boundary_tests=suite)
    assert _boundary_item(ctx).status == status
    suite.write_text(body + "\n# edited\n", encoding="utf-8")
    assert _boundary_item(ctx).status == "FAIL", "a changed suite needs a new run"
