"""Exit-gate operator tools: drill-record, fire-test-alert (fake Alertmanager) and boundary-run.

Every tool writes through the recorder key (EXIT_GATE_RECORDER_KEY_FILE) for
an authenticated, registered operator; hand-written records are no evidence
(review 6, M4).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import threading

import pytest

from market_agent.ops.exit_gate import alerts
from market_agent.ops.exit_gate.__main__ import main
from market_agent.ops.exit_gate.context import GateContext
from market_agent.ops.exit_gate.dimensions import _boundary_item, drill_item
from market_agent.ops.exit_gate.drills import (
    DRILL_SCHEMA,
    build_record,
    load_drills,
    record_hash,
    signature_problems,
    validate_record,
    write_drill_record,
)
from market_agent.ops.exit_gate import operators as operators_mod
from market_agent.ops.invoker_identity import InvokerIdentity
from market_agent.ops.exit_gate.operators import (
    OperatorAuthError,
    authenticate_operator,
    ensure_separate_recorder,
    load_operators,
)

NOW = datetime(2027, 3, 1, 12, 0, tzinfo=timezone.utc)
KEY = b"q" * 48
TOKENS = {"alice": "alice-token-" + "a" * 32, "bob": "bob-token-" + "b" * 32}


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    """The recorder key, an operator registry (alice, bob) and each operator's token file."""

    key_file = tmp_path / "recorder.key"
    key_file.write_bytes(KEY)
    key_file.chmod(0o600)
    monkeypatch.setenv("EXIT_GATE_RECORDER_KEY_FILE", str(key_file))
    monkeypatch.delenv("SUDO_USER", raising=False)
    monkeypatch.delenv("SUDO_UID", raising=False)
    registry = tmp_path / "operators.json"
    registry.write_text(json.dumps({"schema_version": "ops-operator-registry-v1", "operators": [
        {"operator_id": name, "name": name.title(), "github": name, "os_users": [f"{name}-login"],
         "token_sha256": [sha256(token.encode()).hexdigest()]} for name, token in TOKENS.items()]}), encoding="utf-8")
    tokens = {}
    for name, token in TOKENS.items():
        tokens[name] = tmp_path / f"{name}.token"
        tokens[name].write_text(token, encoding="utf-8")
    evidence = tmp_path / "halt.log"
    evidence.write_text("halt, cancel_all, flatten: done\n", encoding="utf-8")
    return {"key_file": key_file, "registry": registry, "tokens": tokens, "evidence": evidence}


def _as(recorder, name: str) -> list[str]:
    return ["--operators", str(recorder["registry"]), "--operator-token-file", str(recorder["tokens"][name])]


def _ctx(recorder, **kwargs) -> GateContext:
    return GateContext(now=NOW, operators_path=recorder["registry"], recorder_key_file=recorder["key_file"], **kwargs)


# ---- drill-record ------------------------------------------------------------


def test_drill_record_cli_writes_a_signed_record(tmp_path, recorder, capsys):
    drills = tmp_path / "drills"
    code = main(["drill-record", "--kind", "halt_flatten", "--network", "testnet", "--duration-seconds", "42",
                 "--operator", "alice", "--evidence", str(recorder["evidence"]),
                 "--detail", "steps=halt,cancel_all,flatten", "--detail", "orders_cancelled=3",
                 "--drills-dir", str(drills), *_as(recorder, "alice")])
    assert code == 0
    written = Path(json.loads(capsys.readouterr().out)["written"])
    record = json.loads(written.read_text(encoding="utf-8"))
    assert record["schema"] == DRILL_SCHEMA and record["kind"] == "halt_flatten"
    assert record["details"] == {"steps": ["halt", "cancel_all", "flatten"], "orders_cancelled": 3}
    assert record["record_hash"] == record_hash(record) and validate_record(record) == []
    assert signature_problems(record, KEY) == []
    evidence = str(recorder["evidence"].resolve())
    assert record["evidence"] == [evidence]
    assert record["evidence_sha256"][evidence] == sha256(recorder["evidence"].read_bytes()).hexdigest()
    registry = load_operators(recorder["registry"])
    assert load_drills(drills, key=KEY, operators=registry).records[0][1]["drill_id"] == record["drill_id"]


def test_drill_record_refuses_to_guess(tmp_path, recorder, capsys):
    drills = tmp_path / "drills"
    with pytest.raises(SystemExit):  # --operator, --evidence and --duration-seconds are required
        main(["drill-record", "--kind", "rollback", "--drills-dir", str(drills)])
    evidence = str(recorder["evidence"])
    future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    base = ["drill-record", "--kind", "rollback", "--drills-dir", str(drills)]
    for argv in (
        ["--duration-seconds", "10", "--operator", "alice", "--evidence", evidence, "--started-at", future],
        ["--duration-seconds", "-1", "--operator", "alice", "--evidence", evidence],
        ["--duration-seconds", "5", "--operator", "alice", "--evidence", str(tmp_path / "missing.log")],
        ["--duration-seconds", "5", "--operator", "alice", "--evidence", "https://tickets.example/1"],
    ):
        assert main(base + argv + _as(recorder, "alice")) == 2, argv
    assert not drills.exists() or not list(drills.glob("*.json"))


def test_drill_record_needs_a_registered_authenticated_operator_and_the_recorder_key(tmp_path, recorder,
                                                                                     monkeypatch, capsys):
    drills = tmp_path / "drills"
    argv = ["drill-record", "--kind", "restore", "--duration-seconds", "60", "--evidence", str(recorder["evidence"]),
            "--drills-dir", str(drills), "--operators", str(recorder["registry"])]
    assert main(argv + ["--operator", "nobody", "--operator-token-file", str(recorder["tokens"]["alice"])]) == 2
    assert "not a registered operator" in capsys.readouterr().err
    assert main(argv + ["--operator", "alice", "--operator-token-file", str(recorder["tokens"]["bob"])]) == 2
    assert "authenticated as 'bob'" in capsys.readouterr().err
    assert main(argv + ["--operator", "alice"]) == 2, "no token and no SUDO_USER: not authenticated"
    assert main(["drill-record", "--kind", "alert_fired", "--duration-seconds", "1", "--operator", "alice",
                 "--evidence", str(recorder["evidence"]), "--drills-dir", str(drills), *_as(recorder, "alice")]) == 2
    monkeypatch.setenv("SUDO_USER", "alice-login")
    assert main(argv + ["--operator", "alice"]) == 2, "review 7: SUDO_USER is an env var and never authenticates"
    monkeypatch.setattr(operators_mod, "invoking_identity",
                        lambda: InvokerIdentity(2000, "alice-login", "loginuid"))
    assert main(argv + ["--operator", "alice"]) == 0, "the kernel's login uid authenticates the operator"
    monkeypatch.delenv("EXIT_GATE_RECORDER_KEY_FILE")
    assert main(argv + ["--operator", "alice"]) == 2
    assert "EXIT_GATE_RECORDER_KEY_FILE is not set" in capsys.readouterr().err
    loose = tmp_path / "loose.key"
    loose.write_bytes(KEY)
    loose.chmod(0o644)
    monkeypatch.setenv("EXIT_GATE_RECORDER_KEY_FILE", str(loose))
    assert main(argv + ["--operator", "alice"]) == 2
    assert "owner-only" in capsys.readouterr().err
    assert len(list(drills.glob("*.json"))) == 1


def test_recorder_refuses_an_operator_account_or_an_operator_owned_key(recorder):
    registry = load_operators(recorder["registry"])
    with pytest.raises(OperatorAuthError, match="operator account"):
        ensure_separate_recorder(registry, recorder["key_file"], env={}, effective_user="alice-login")
    ensure_separate_recorder(registry, recorder["key_file"], env={}, effective_user="agent-trader-recorder")
    owner = recorder["key_file"].stat().st_uid
    # Review 7: the invoking person is the kernel's login uid, never SUDO_UID / SUDO_USER.
    with pytest.raises(OperatorAuthError, match="belongs to the invoking operator"):
        ensure_separate_recorder(registry, recorder["key_file"], env={},
                                 effective_user="agent-trader-recorder",
                                 identity=InvokerIdentity(owner, "bob-login", "loginuid"))
    ensure_separate_recorder(registry, recorder["key_file"], env={"SUDO_UID": str(owner)},
                             effective_user="agent-trader-recorder",
                             identity=InvokerIdentity(owner + 1, "bob-login", "loginuid"))
    relaxed = {"MARKET_AGENT_ENVIRONMENT": "test"}
    assert authenticate_operator(registry, "bob", env=relaxed,
                                 identity=InvokerIdentity(2001, "bob-login", "loginuid")) == "bob"
    with pytest.raises(OperatorAuthError, match="authenticated as 'alice'"):
        authenticate_operator(registry, "bob", env={**relaxed, "SUDO_USER": "bob-login"},
                              identity=InvokerIdentity(2000, "alice-login", "loginuid"))
    with pytest.raises(OperatorAuthError):
        authenticate_operator(registry, "bob", env=relaxed, identity=InvokerIdentity(0, "root", "uid"))
    with pytest.raises(OperatorAuthError, match="development and test"):
        authenticate_operator(registry, "bob", env={"MARKET_AGENT_ENVIRONMENT": "production"},
                              token_file=recorder["tokens"]["bob"])


def test_unsigned_or_hand_written_records_are_no_evidence(tmp_path, recorder):
    drills = tmp_path / "drills"
    drills.mkdir()
    record = build_record(kind="rollback", network="none", duration_seconds=95, operator="alice",
                          evidence=[str(recorder["evidence"])], now=NOW,
                          details={"component": "prompt", "from_release": "r3", "to_release": "r2"},
                          recorded_by="scripts/release/rollback_drill.py")
    record["record_hash"] = record_hash(record)
    (drills / "rollback.json").write_text(json.dumps(record), encoding="utf-8")
    forged = {"schema": "exit-gate-drill-v1", "drill_id": "f" * 32, "kind": "alert_fired", "network": "none",
              "started_at": "2026-11-28T10:00:00+00:00", "finished_at": "2026-11-28T10:01:00+00:00",
              "duration_seconds": 60, "outcome": "pass", "operator": "nobody", "evidence": ["/does/not/exist.log"],
              "details": {"alertname": "ModelBudgetAbove80Percent", "confirmed_by": "nobody"},
              "recorded_at": "2026-11-28T10:01:00+00:00", "recorded_by": "vim"}
    (drills / "forged.json").write_text(json.dumps(forged), encoding="utf-8")
    ctx = _ctx(recorder, drills_dir=drills)
    assert drill_item(ctx, "rollback", "MNT-4", "rollback", min_passing=1).status == "NO-EVIDENCE"
    assert drill_item(ctx, "alert_fired", "COST-4", "alert").status == "NO-EVIDENCE"
    assert {path.name for path, _ in ctx.drills.invalid} == {"rollback.json", "forged.json"}
    # Even signed with the recorder key, an alert_fired record without a verified receipt does not count.
    write_drill_record(build_record(kind="alert_fired", network="none", duration_seconds=1, operator="alice",
                                    evidence=[str(recorder["evidence"])], now=NOW,
                                    details={"alertname": "ModelBudgetAbove80Percent", "confirmed_by": "alice"}),
                       drills, key=KEY)
    assert drill_item(_ctx(recorder, drills_dir=drills), "alert_fired", "COST-4", "alert").status == "NO-EVIDENCE"


def test_since_ignores_older_drills(tmp_path, recorder):
    for days in (10, 1):
        started = NOW - timedelta(days=days)
        write_drill_record(build_record(kind="restore", network="none", duration_seconds=60, operator="alice",
                                        evidence=[str(recorder["evidence"])], started_at=started,
                                        now=started + timedelta(seconds=61)), tmp_path / "d", key=KEY)
    registry = load_operators(recorder["registry"])
    assert len(load_drills(tmp_path / "d", key=KEY, operators=registry).records) == 2
    assert len(load_drills(tmp_path / "d", key=KEY, operators=registry, since=NOW - timedelta(days=5)).records) == 1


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


def test_fire_test_alert_records_only_after_receipt(tmp_path, recorder, monkeypatch, capsys, no_proxy):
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
    assert len(code) == 32 and int(code, 16) >= 0, "128-bit receipt code"
    assert code not in json.dumps(out), "the receipt code is only in the notification"
    test_id = out["test_id"]
    pending_file = pending / f"{test_id}.json"
    stored = pending_file.read_text(encoding="utf-8")
    assert pending_file.stat().st_mode & 0o777 == 0o600 and pending.stat().st_mode & 0o777 == 0o700
    assert code not in stored and sha256(code.encode()).hexdigest() not in stored
    assert "receipt_code_sha256" not in stored, "only an HMAC under the recorder key is kept"

    confirm = ["fire-test-alert", "--confirm", test_id, "--confirmed-by", "bob", "--pending-dir", str(pending),
               "--drills-dir", str(drills), *_as(recorder, "bob")]
    assert main(confirm + ["--receipt-code", "WRONG1"]) == 2
    assert not drills.exists()
    assert main(["fire-test-alert", "--confirm", test_id, "--confirmed-by", "mallory", "--receipt-code", code,
                 "--pending-dir", str(pending), "--drills-dir", str(drills), *_as(recorder, "bob")]) == 2
    assert main(confirm + ["--receipt-code", code.lower()]) == 0
    records = load_drills(drills, key=KEY, operators=load_operators(recorder["registry"])).records
    assert len(records) == 1
    record = records[0][1]
    assert record["kind"] == "alert_fired" and record["operator"] == "bob"
    assert record["details"]["alertname"] == "ModelBudgetAbove80Percent" and record["details"]["confirmed_by"] == "bob"
    assert record["details"]["receipt_verified"] is True
    receipt = Path(record["evidence"][0])
    assert receipt.name == f"{test_id}.receipt.json" and json.loads(receipt.read_text())["confirmed_by"] == "bob"
    assert main(confirm + ["--receipt-code", code]) == 2, "a receipt code is single use"
    ctx = _ctx(recorder, drills_dir=drills)
    assert drill_item(ctx, "alert_fired", "COST-4", "alert").status == "PASS"


def _fired(tmp_path, now=None):
    sent: dict = {}

    def transport(url, body, headers, timeout):
        sent["code"] = json.loads(body)[0]["annotations"]["summary"].split("Receipt code ")[1].rstrip(".")
        return 200

    record, path = alerts.fire("ModelBudgetAbove80Percent", rules_root=GateContext(now=NOW).alert_rules_root,
                               url="http://am:9093", key=KEY, pending_dir=tmp_path / "p", transport=transport, now=now)
    return record, sent["code"]


def test_receipt_code_expires_and_wrong_codes_void_the_test(tmp_path):
    record, code = _fired(tmp_path, now=NOW)
    with pytest.raises(alerts.AlertTestError, match="expired"):
        alerts.confirm(record["test_id"], receipt_code=code, confirmed_by="bob", key=KEY, pending_dir=tmp_path / "p",
                       drills_dir=tmp_path / "d", now=NOW + alerts.CONFIRM_WITHIN + timedelta(seconds=1))
    record, code = _fired(tmp_path)
    for _ in range(alerts.MAX_ATTEMPTS):
        with pytest.raises(alerts.AlertTestError, match="does not match"):
            alerts.confirm(record["test_id"], receipt_code="0" * 32, confirmed_by="bob", key=KEY,
                           pending_dir=tmp_path / "p", drills_dir=tmp_path / "d")
    with pytest.raises(alerts.AlertTestError, match="void"):
        alerts.confirm(record["test_id"], receipt_code=code, confirmed_by="bob", key=KEY,
                       pending_dir=tmp_path / "p", drills_dir=tmp_path / "d")
    with pytest.raises(alerts.AlertTestError, match="another recorder key"):
        other, other_code = _fired(tmp_path)
        alerts.confirm(other["test_id"], receipt_code=other_code, confirmed_by="bob", key=b"z" * 40,
                       pending_dir=tmp_path / "p", drills_dir=tmp_path / "d")
    assert not (tmp_path / "d").exists()


def test_fire_test_alert_refuses_unknown_alert_and_missing_url(tmp_path, recorder, monkeypatch):
    monkeypatch.delenv("ALERTMANAGER_URL", raising=False)
    assert main(["fire-test-alert", "--alertname", "ModelBudgetAbove80Percent", "--pending-dir", str(tmp_path)]) == 2
    monkeypatch.setenv("ALERTMANAGER_URL", "ftp://example.invalid")
    assert main(["fire-test-alert", "--alertname", "ModelBudgetAbove80Percent", "--pending-dir", str(tmp_path)]) == 2
    with pytest.raises(alerts.AlertTestError):
        alerts.fire("NoSuchAlert", rules_root=GateContext(now=NOW).alert_rules_root, url="http://127.0.0.1:9",
                    key=KEY, pending_dir=tmp_path, transport=lambda *a: 200)
    monkeypatch.setenv("ALERTMANAGER_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("EXIT_GATE_RECORDER_KEY_FILE")
    assert main(["fire-test-alert", "--alertname", "ModelBudgetAbove80Percent", "--pending-dir", str(tmp_path)]) == 2


def test_alertmanager_error_records_nothing(tmp_path):
    with pytest.raises(alerts.AlertTestError):
        alerts.fire("TradingHalted", rules_root=GateContext(now=NOW).alert_rules_root, url="http://127.0.0.1:9",
                    key=KEY, pending_dir=tmp_path, transport=lambda *a: 500)
    assert not list(tmp_path.glob("*.json"))


# ---- boundary-run -------------------------------------------------------------


@pytest.mark.parametrize("body, exit_code, status", [
    ("def test_ok():\n    assert True\n", 0, "PASS"),
    ("def test_bad():\n    assert False\n", 1, "FAIL"),
    ("import pytest\n\n@pytest.mark.skip\ndef test_s():\n    pass\n", 0, "FAIL"),  # a skip is not a pass
])
def test_boundary_run_keeps_signed_junit_as_evidence(tmp_path, recorder, capsys, body, exit_code, status):
    suite = tmp_path / "suite" / "test_tiny_boundary.py"
    suite.parent.mkdir()
    suite.write_text(body, encoding="utf-8")
    out = tmp_path / "evidence" / "boundary"
    code = main(["boundary-run", "--tests", str(suite), "--out", str(out)])
    assert code == exit_code
    assert (out / "junit.xml").is_file() and (out / "latest.json").is_file()
    ctx = _ctx(recorder, evidence_dir=tmp_path / "evidence", boundary_tests=suite)
    assert _boundary_item(ctx).status == status
    suite.write_text(body + "\n# edited\n", encoding="utf-8")
    assert _boundary_item(ctx).status == "FAIL", "a changed suite needs a new run"


def test_hand_written_boundary_junit_or_record_is_no_evidence(tmp_path, recorder):
    suite = tmp_path / "suite" / "test_tiny_boundary.py"
    suite.parent.mkdir()
    suite.write_text("def test_bad():\n    assert False\n", encoding="utf-8")
    out = tmp_path / "evidence" / "boundary"
    assert main(["boundary-run", "--tests", str(suite), "--out", str(out)]) == 1
    ctx = _ctx(recorder, evidence_dir=tmp_path / "evidence", boundary_tests=suite)
    assert _boundary_item(ctx).status == "FAIL"
    # Replace the failing JUnit with a hand-written passing one: the recorded hash no longer matches.
    (out / "junit.xml").write_text('<testsuite tests="77" failures="0" errors="0" skipped="0"/>', encoding="utf-8")
    assert _boundary_item(ctx).status == "NO-EVIDENCE"
    # Rewrite the record to match the forged JUnit: the signature no longer verifies.
    record = json.loads((out / "latest.json").read_text(encoding="utf-8"))
    record.update(exit_code=0, junit_sha256=sha256((out / "junit.xml").read_bytes()).hexdigest())
    (out / "latest.json").write_text(json.dumps(record), encoding="utf-8")
    item = _boundary_item(ctx)
    assert item.status == "NO-EVIDENCE" and "not evidence" in item.detail
    # And without the recorder key nothing verifies.
    no_key = GateContext(now=NOW, evidence_dir=tmp_path / "evidence", boundary_tests=suite, env={})
    assert _boundary_item(no_key).status == "NO-EVIDENCE"
    assert os.environ.get("EXIT_GATE_RECORDER_KEY_FILE")
