"""SEC-08: scoped principals, rate limits, body limits, admin nonce capabilities, signed calls."""

from __future__ import annotations

import dataclasses
import json
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from market_agent.backend.api import create_app
from market_agent.backend.api_security import (
    TokenBucketLimiter,
    hash_token,
    sign_service_request,
    verify_service_request,
)
from market_agent.backend.container import BackendContainer
from market_agent.backend.errors import ConfigurationError
from market_agent.backend.settings import BackendSettings
from market_agent.workflow_capabilities import (
    InMemoryNonceStore,
    SignedCapabilityVerifier,
    admin_capability_scope,
)
from market_agent.workflow_harness_contracts import RunState

ADMIN_TOKEN = "ops-console-token-" + "a" * 32
READER_TOKEN = "dashboard-token-" + "b" * 32
WRITER_TOKEN = "scheduler-token-" + "c" * 32
CAPABILITY_SECRET = "capability-secret-" + "d" * 32
TRACE = "1" * 32


def _tokens_file(tmp_path):
    path = tmp_path / "api_tokens.json"
    path.write_text(json.dumps({"version": 1, "tokens": {
        hash_token(ADMIN_TOKEN): {"principal": "ops-console", "scopes": ["workflows:read", "workflows:admin",
                                                                        "prompts:read", "prompts:admin"]},
        hash_token(READER_TOKEN): {"principal": "dashboard", "scopes": ["tasks:read"]},
        hash_token(WRITER_TOKEN): {"principal": "scheduler", "scopes": ["tasks:write", "tasks:read"]},
    }}), encoding="utf-8")
    return path


class FakeKernel:
    def __init__(self):
        self.cancelled = []
        self.state = RunState.RUNNING

    def snapshot(self, run_id):
        return SimpleNamespace(run_id=run_id, trace_id=TRACE, run_state=self.state, sequence=3, state_revision=3,
                               plan_revision=1, external_side_effect_unknown=False)

    def cancel(self, run_id, reason):
        self.cancelled.append((run_id, reason))
        self.state = RunState.CANCELLED if hasattr(RunState, "CANCELLED") else RunState.DEGRADED


class FakePromptManager:
    def __init__(self):
        self.release = "release-b"
        self.rollbacks = 0

    def current(self):
        return SimpleNamespace(release_id=self.release, release_digest="d" * 64, output_schema_hash="o" * 64,
                               manifest_hash="m" * 64)

    def rollback_previous(self):
        self.rollbacks += 1
        previous, self.release = self.release, "release-a"
        return SimpleNamespace(action="rollback", previous_release_id=previous)


def _container(tmp_path, *, environment="test", **overrides):
    tmp_path.mkdir(parents=True, exist_ok=True)
    base = dict(database_path=tmp_path / "backend.sqlite3", task_workers=1, environment="test",
                api_tokens_file=str(_tokens_file(tmp_path)),
                security_audit_log_path=str(tmp_path / "audit.jsonl"))
    base.update(overrides)
    settings = BackendSettings(**base)
    container = BackendContainer.create(settings)
    if environment != "test":
        # Production wiring (Redis, PostgreSQL, harness host) is out of scope here;
        # only the API's environment-dependent behaviour is under test.
        container.settings = dataclasses.replace(settings, environment=environment)
    return container


def _admin_client(tmp_path, environment="production"):
    container = _container(tmp_path, environment=environment)
    container.admin_capability_verifier = SignedCapabilityVerifier(CAPABILITY_SECRET)
    container.harness_kernel = FakeKernel()
    container.prompt_release_manager = FakePromptManager()
    return container, TestClient(create_app(container), raise_server_exceptions=False)


def _capability(principal, nonce, actions, *, ttl=120.0):
    scope = admin_capability_scope(principal=principal, tenant_id="default", nonce=nonce)
    return SignedCapabilityVerifier(CAPABILITY_SECRET).issue(scope=scope, actions=actions, ttl_seconds=ttl)


def _admin_headers(principal="ops-console", nonce="nonce-0000000000000001", actions=("workflow.cancel",), token=ADMIN_TOKEN):
    return {"Authorization": f"Bearer {token}", "X-Admin-Nonce": nonce,
            "X-Admin-Capability": _capability(principal, nonce, actions)}


def _audit_events(tmp_path):
    path = tmp_path / "audit.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


# ---------------------------------------------------------------------- scopes


def test_scoped_token_cannot_call_an_unscoped_route(tmp_path):
    container = _container(tmp_path)
    container.task_queue.register("echo", lambda payload: {"echo": payload.get("value")})
    client = TestClient(create_app(container))
    try:
        reader = {"Authorization": f"Bearer {READER_TOKEN}"}
        denied = client.post("/v1/tasks/echo", headers=reader, json={"payload": {"value": 1}})
        assert denied.status_code == 403
        assert denied.json()["details"]["required_scope"] == "tasks:write"
        assert client.get("/metrics", headers=reader).status_code == 403
        assert client.get("/v1/tasks/unknown-job", headers=reader).status_code == 404  # in scope
        writer = {"Authorization": f"Bearer {WRITER_TOKEN}"}
        assert client.post("/v1/tasks/echo", headers=writer, json={"payload": {"value": 1}}).status_code == 202
        assert client.post("/v1/tasks/echo", headers={"Authorization": "Bearer wrong"}, json={}).status_code == 401
        events = {e["event"] for e in _audit_events(tmp_path)}
        assert {"scope_denied", "auth_denied", "api_request"} <= events
        principals = {e.get("principal") for e in _audit_events(tmp_path) if e["event"] == "api_request"}
        assert {"dashboard", "scheduler"} <= principals
    finally:
        container.shutdown()


def test_legacy_single_token_is_admin_only_in_development(tmp_path):
    dev = _container(tmp_path, api_token="legacy-token", api_tokens_file="")
    client = TestClient(create_app(dev))
    try:
        assert client.get("/metrics", headers={"Authorization": "Bearer legacy-token"}).status_code == 200
        assert client.get("/metrics").status_code == 401
    finally:
        dev.shutdown()
    prod = _container(tmp_path / "p", environment="production", api_token="legacy-token", api_tokens_file="")
    try:
        with pytest.raises(ConfigurationError):
            create_app(prod)
    finally:
        prod.shutdown()
    # With a token file in production, the legacy token is not accepted.
    container, client = _admin_client(tmp_path / "q")
    container.settings = dataclasses.replace(container.settings, api_token="legacy-token")
    client = TestClient(create_app(container))
    try:
        assert client.get("/v1/prompt-releases/current", headers={"Authorization": "Bearer legacy-token"}).status_code == 401
    finally:
        container.shutdown()


def test_docs_only_in_development(tmp_path):
    dev = _container(tmp_path)
    try:
        client = TestClient(create_app(dev))
        assert client.get("/docs").status_code == 200
        assert client.get("/openapi.json").status_code == 200
    finally:
        dev.shutdown()
    container, client = _admin_client(tmp_path / "prod")
    try:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
    finally:
        container.shutdown()


# ---------------------------------------------------------------------- limits


def test_principal_rate_limit_returns_429_with_retry_after(tmp_path):
    container = _container(tmp_path, api_rate_limit_per_minute=2.0)
    client = TestClient(create_app(container))
    headers = {"Authorization": f"Bearer {READER_TOKEN}"}
    try:
        assert [client.get("/v1/tasks/x", headers=headers).status_code for _ in range(2)] == [404, 404]
        limited = client.get("/v1/tasks/x", headers=headers)
        assert limited.status_code == 429
        assert int(limited.headers["Retry-After"]) >= 1
        assert limited.json()["error"] == "rate_limited"
        # Another principal has its own budget.
        assert client.get("/v1/tasks/x", headers={"Authorization": f"Bearer {WRITER_TOKEN}"}).status_code == 404
        assert any(e["event"] == "rate_limited" for e in _audit_events(tmp_path))
    finally:
        container.shutdown()


def test_ip_rate_limit_applies_before_authentication(tmp_path):
    container = _container(tmp_path, api_ip_rate_limit_per_minute=3.0)
    client = TestClient(create_app(container))
    try:
        codes = [client.get("/v1/tasks/x", headers={"Authorization": "Bearer nope"}).status_code for _ in range(4)]
        assert codes == [401, 401, 401, 429]
        assert client.get("/health/live").status_code == 200  # probes are exempt
    finally:
        container.shutdown()


def test_token_bucket_refills():
    clock = {"t": 0.0}
    limiter = TokenBucketLimiter(60.0, capacity=1, clock=lambda: clock["t"])
    assert limiter.hit("k").allowed
    decision = limiter.hit("k")
    assert not decision.allowed and decision.retry_after_seconds == 1
    clock["t"] = 1.0
    assert limiter.hit("k").allowed


def test_oversized_body_is_refused_with_413(tmp_path):
    container = _container(tmp_path, api_max_body_bytes=2048)
    container.task_queue.register("echo", lambda payload: {"ok": True})
    client = TestClient(create_app(container))
    headers = {"Authorization": f"Bearer {WRITER_TOKEN}", "Content-Type": "application/json"}
    try:
        big = json.dumps({"payload": {"blob": "x" * 5000}})
        response = client.post("/v1/tasks/echo", headers=headers, content=big)
        assert response.status_code == 413 and response.json()["error"] == "payload_too_large"

        def chunks():
            for _ in range(10):
                yield b"x" * 512

        chunked = client.post("/v1/tasks/echo", headers=headers, content=chunks())
        assert chunked.status_code == 413
        small = client.post("/v1/tasks/echo", headers=headers, json={"payload": {"blob": "x"}})
        assert small.status_code == 202
    finally:
        container.shutdown()


# ---------------------------------------------------------------------- admin capability in production mode


def test_cancel_and_rollback_work_in_production_with_a_valid_capability(tmp_path):
    container, client = _admin_client(tmp_path)
    try:
        cancelled = client.post("/v1/workflows/wf-1:cancel", headers=_admin_headers())
        assert cancelled.status_code == 200, cancelled.text
        assert container.harness_kernel.cancelled == [("wf-1", "api_cancellation")]

        rollback = client.post("/v1/prompt-releases:rollback", headers=_admin_headers(
            nonce="nonce-0000000000000002", actions=("prompt.rollback",)))
        assert rollback.status_code == 200, rollback.text
        assert rollback.json()["release_id"] == "release-a" and container.prompt_release_manager.rollbacks == 1
        used = [e for e in _audit_events(tmp_path) if e["event"] == "capability_used"]
        assert {e["action"] for e in used} == {"workflow.cancel", "prompt.rollback"}
    finally:
        container.shutdown()


def test_cancel_and_rollback_fail_without_a_valid_capability(tmp_path):
    container, client = _admin_client(tmp_path)
    bearer = {"Authorization": f"Bearer {ADMIN_TOKEN}"}
    try:
        assert client.post("/v1/workflows/wf-1:cancel", headers=bearer).status_code == 403
        assert client.post("/v1/prompt-releases:rollback", headers=bearer).status_code == 403
        # Capability for another action, another principal, or without a nonce.
        wrong_action = _admin_headers(actions=("prompt.rollback",))
        assert client.post("/v1/workflows/wf-1:cancel", headers=wrong_action).status_code == 403
        other_principal = _admin_headers(principal="dashboard", nonce="nonce-0000000000000003")
        assert client.post("/v1/workflows/wf-1:cancel", headers=other_principal).status_code == 403
        no_nonce = {k: v for k, v in _admin_headers(nonce="nonce-0000000000000004").items() if k != "X-Admin-Nonce"}
        assert client.post("/v1/workflows/wf-1:cancel", headers=no_nonce).status_code == 403
        # A token without the admin scope is refused before the capability is checked.
        scoped = {**_admin_headers(nonce="nonce-0000000000000005"), "Authorization": f"Bearer {READER_TOKEN}"}
        assert client.post("/v1/workflows/wf-1:cancel", headers=scoped).status_code == 403
        # An expired capability.
        verifier = SignedCapabilityVerifier(CAPABILITY_SECRET, clock=lambda: time.time() - 600)
        stale = verifier.issue(scope=admin_capability_scope(principal="ops-console", tenant_id="default",
                                                            nonce="nonce-0000000000000006"),
                               actions=("workflow.cancel",), ttl_seconds=60)
        headers = {**bearer, "X-Admin-Nonce": "nonce-0000000000000006", "X-Admin-Capability": stale}
        assert client.post("/v1/workflows/wf-1:cancel", headers=headers).status_code == 403
        assert container.harness_kernel.cancelled == [] and container.prompt_release_manager.rollbacks == 0
    finally:
        container.shutdown()


def test_nonce_replay_is_refused(tmp_path):
    container, client = _admin_client(tmp_path)
    try:
        headers = _admin_headers(nonce="nonce-replay-000000001")
        assert client.post("/v1/workflows/wf-1:cancel", headers=headers).status_code == 200
        replay = client.post("/v1/workflows/wf-1:cancel", headers=headers)
        assert replay.status_code == 403 and "already used" in replay.json()["message"]
        assert len(container.harness_kernel.cancelled) == 1
        assert any(e["event"] == "nonce_replay" for e in _audit_events(tmp_path))
    finally:
        container.shutdown()


def test_signed_service_calls_have_a_replay_window():
    secret = b"s" * 32
    store = InMemoryNonceStore()
    body = b'{"job": 1}'
    headers = sign_service_request(secret, method="POST", path="/internal/jobs", body=body, nonce="svc-nonce-000000001")
    ok, reason = verify_service_request(secret, headers, method="POST", path="/internal/jobs", body=body, nonce_store=store)
    assert ok, reason
    assert verify_service_request(secret, headers, method="POST", path="/internal/jobs", body=body,
                                  nonce_store=store) == (False, "nonce_replayed")
    tampered = verify_service_request(secret, sign_service_request(secret, method="POST", path="/internal/jobs",
                                                                   body=body, nonce="svc-nonce-000000002"),
                                      method="POST", path="/internal/jobs", body=b'{"job": 2}', nonce_store=store)
    assert tampered == (False, "bad_signature")
    old = sign_service_request(secret, method="POST", path="/p", body=b"", nonce="svc-nonce-000000003",
                               timestamp=time.time() - 301)
    assert verify_service_request(secret, old, method="POST", path="/p", body=b"",
                                  nonce_store=store) == (False, "stale_timestamp")


def test_in_memory_nonce_store_expires():
    clock = {"t": 0.0}
    store = InMemoryNonceStore(clock=lambda: clock["t"])
    assert store.consume("n", ttl_seconds=10) and not store.consume("n", ttl_seconds=10)
    clock["t"] = 11.0
    assert store.consume("n", ttl_seconds=10)
