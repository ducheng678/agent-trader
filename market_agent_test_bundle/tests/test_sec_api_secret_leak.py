"""SEC-11: no secret reaches API responses, task results, backend logs, the audit stream or the journal.

The test drives the paths that used to echo exception text (``task_queue``
stored ``str(exc)``, the API returned it), plus error and validation responses,
then scans everything produced for the planted secrets and for generic key
patterns.
"""

from __future__ import annotations

import json
import logging
import re
import time
from types import SimpleNamespace

from fastapi.testclient import TestClient

from market_agent.backend.api import create_app
from market_agent.backend.api_security import hash_token
from market_agent.backend.container import BackendContainer
from market_agent.backend.errors import ValidationError
from market_agent.backend.settings import BackendSettings
from market_agent.exchange import HyperliquidExecutor
from market_agent.ops import structured_logging

OPENAI_KEY = "sk-proj-" + "Q" * 40
ANTHROPIC_KEY = "sk-ant-api03-" + "Z" * 40
HL_PRIVATE_KEY = "0x" + "ab" * 32
COOKIE = "truth_session=" + "c0ffee" * 8
API_TOKEN = "scheduler-token-" + "e" * 32
PLANTED = (OPENAI_KEY, ANTHROPIC_KEY, HL_PRIVATE_KEY, "c0ffee" * 8, API_TOKEN)
KEY_PATTERNS = (
    re.compile(r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}"),
    re.compile(r"(?<![0-9A-Za-z])0x[0-9a-fA-F]{64}(?![0-9A-Za-z])"),
    re.compile(r"(?i)bearer\s+(?!\[REDACTED\])[A-Za-z0-9\-._~+/]{8,}"),
)


def _leaks(text: str) -> list[str]:
    found = [secret for secret in PLANTED if secret in text]
    for pattern in KEY_PATTERNS:
        found.extend(match.group(0) for match in pattern.finditer(text))
    return found


def _wait(client, job_id, headers):
    body = {}
    for _ in range(200):
        body = client.get(f"/v1/tasks/{job_id}", headers=headers).json()
        if body.get("status") in {"succeeded", "failed"}:
            return body
        time.sleep(0.01)
    return body


def test_backend_and_executor_paths_leak_no_secrets(tmp_path, capfd, caplog, monkeypatch):
    tokens = tmp_path / "tokens.json"
    tokens.write_text(json.dumps({"tokens": {hash_token(API_TOKEN): {"principal": "scheduler", "scopes": ["*"]}}}),
                      encoding="utf-8")
    audit_path = tmp_path / "audit.jsonl"
    container = BackendContainer.create(BackendSettings(
        database_path=tmp_path / "backend.sqlite3", task_workers=1, task_max_attempts=1, environment="test",
        api_tokens_file=str(tokens), security_audit_log_path=str(audit_path),
    ))

    def leaky_failure(payload):
        raise RuntimeError(f"provider said no: {OPENAI_KEY} api_key={ANTHROPIC_KEY} cookie: {COOKIE}")

    def leaky_backend_error(payload):
        raise ValidationError(f"bad key {HL_PRIVATE_KEY}", {"authorization": f"Bearer {API_TOKEN}", "hint": OPENAI_KEY})

    container.task_queue.register("leaky_failure", leaky_failure)
    container.task_queue.register("leaky_backend_error", leaky_backend_error)
    container.task_queue.register("leaky_result", lambda payload: {"api_key": ANTHROPIC_KEY, "note": f"key {OPENAI_KEY}",
                                                                   "nested": {"password": "hunter2-" + "x" * 10}})
    headers = {"Authorization": f"Bearer {API_TOKEN}"}
    produced: list[str] = []
    caplog.set_level(logging.DEBUG)
    try:
        client = TestClient(create_app(container), raise_server_exceptions=False)
        for task in ("leaky_failure", "leaky_backend_error", "leaky_result"):
            accepted = client.post(f"/v1/tasks/{task}", headers=headers, json={"payload": {}})
            produced.append(accepted.text)
            body = _wait(client, accepted.json()["job_id"], headers)
            produced.append(json.dumps(body))
            events = client.get(f"/v1/tasks/{accepted.json()['job_id']}/events", headers=headers)
            produced.append(events.text)
        failed = json.loads(produced[1])
        assert failed["status"] == "failed" and failed["error"]["error_id"].startswith("err-")
        assert "see server logs" in failed["error"]["message"]
        # Validation errors never echo the submitted input.
        produced.append(client.post("/v1/tasks/leaky_result", headers=headers,
                                    json={"payload": {}, "idempotency_key": "   ", "secret": OPENAI_KEY}).text)
        # A route-level BackendError message with a secret in it.
        produced.append(client.get(f"/v1/tasks/job-{OPENAI_KEY}", headers=headers).text)
        produced.append(client.post("/v1/tasks/x", headers={"Authorization": f"Bearer {OPENAI_KEY}"}, json={}).text)
        for response_headers in (accepted.headers,):
            produced.append(json.dumps(dict(response_headers)))
    finally:
        container.shutdown()

    # The executor journals exceptions raised while sending an order.
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(tmp_path / "orders.jsonl"))

    class Reader:
        def get_position_snapshot(self, symbol):
            return {"symbol": symbol, "size": 0.0, "account_equity_usd": 1000.0, "notional_usd": 0.0}

        def get_sz_decimals(self, symbol):
            return 4

        def get_mid_price(self, symbol):
            return 100.0

        def get_market_spec(self, symbol):
            return {"max_leverage": 5}

    def explode(*args, **kwargs):
        raise RuntimeError(f"signer {HL_PRIVATE_KEY} rejected")

    executor = HyperliquidExecutor(Reader(), "BTC")
    executor.enabled = True
    executor._exchange = SimpleNamespace(market_open=explode, update_leverage=lambda *a, **k: {"status": "ok"})
    executor.reader.get_info_client = lambda: None
    with structured_logging.bind_trace_id("leak-trace"):
        executor.place_market_order(side="long", notional_usd=10.0, requested_leverage=1, reason="leak")

    captured = capfd.readouterr()
    sources = {
        "api responses": "\n".join(produced),
        "stderr/stdout": captured.out + captured.err,
        "log records": "\n".join(
            f"{record.name}: " + logging.Formatter("%(message)s").format(record) for record in caplog.records
            if not record.name.startswith("httpx")  # the test client logging its own request URL
        ),
        "audit stream": audit_path.read_text(encoding="utf-8") if audit_path.exists() else "",
        "order journal": (tmp_path / "orders.jsonl").read_text(encoding="utf-8"),
    }
    leaks = {name: _leaks(text) for name, text in sources.items()}
    assert all(not found for found in leaks.values()), leaks
    assert sources["order journal"] and sources["api responses"]


def test_redaction_masks_bare_provider_keys():
    text = f"error {OPENAI_KEY} and {ANTHROPIC_KEY}"
    masked = structured_logging.redact_text(text)
    assert OPENAI_KEY not in masked and ANTHROPIC_KEY not in masked
    assert structured_logging.redact_text("sk-short") == "sk-short"


def test_backend_log_handlers_redact_exception_text(tmp_path):
    container = BackendContainer.create(BackendSettings(database_path=tmp_path / "b.sqlite3", environment="test"))
    try:
        create_app(container)
        handlers = logging.getLogger("market_agent.backend").handlers
        assert handlers and all(isinstance(h.formatter, structured_logging.RedactingFormatter) for h in handlers)
        try:
            raise RuntimeError(f"upstream {OPENAI_KEY} token={API_TOKEN}")
        except RuntimeError as exc:
            record = logging.LogRecord("market_agent.backend.tasks", logging.ERROR, __file__, 1,
                                       "background task failed", (), (type(exc), exc, exc.__traceback__))
        for handler in handlers:
            assert not _leaks(handler.format(record))
    finally:
        container.shutdown()
