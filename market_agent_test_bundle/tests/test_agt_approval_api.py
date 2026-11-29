"""AGT-04: approve / reject over the backend API needs the admin scope and a single-use nonce."""

from __future__ import annotations

import pytest

from market_agent.approvals import ApprovalGateway, MarketQuote, SqliteApprovalStore
from market_agent.execution.order_journal import OrderJournal
from market_agent.workflow_graph import CoordinatedWorkflow
from market_agent.workflow_risk_gate import RiskPolicy
from market_agent_test_bundle.tests.test_agt_approval_flow import (
    Clock,
    Recorder,
    _decision,
    _request,
    _services,
    allow_guardian,
    journal_decisions,
)
from market_agent_test_bundle.tests.test_sec_api_hardening import READER_TOKEN, _admin_client, _admin_headers


@pytest.fixture(autouse=True)
def _no_configured_symbols(monkeypatch):
    for name in ("TRADE_SYMBOL", "TRADE_SYMBOLS", "WORKFLOW_APPROVAL_KNOWN_SYMBOLS", "RISK_SYMBOL_ALLOWLIST"):
        monkeypatch.delenv(name, raising=False)


class ServerPrice:
    """The server-side approval price source (the container wires Hyperliquid)."""

    def __init__(self, clock, price=100.1):
        self.clock, self.price, self.calls = clock, price, []

    def __call__(self, symbol):
        self.calls.append(symbol)
        if self.price is None:
            return None
        return MarketQuote(price=self.price, as_of=self.clock() - 1, source="test.server", snapshot_status="ok")


def _pending(tmp_path, price=100.1):
    clock = Clock()
    source = ServerPrice(clock, price)
    gateway = ApprovalGateway(store=SqliteApprovalStore(tmp_path / "approvals.sqlite3"), notifier=Recorder(),
                              clock=clock, price_source=source, guardian=allow_guardian,
                              risk_policy=RiskPolicy(require_technical_confirmation=False),
                              journal=OrderJournal(tmp_path / "orders.jsonl"))
    gateway.test_source = source  # type: ignore[attr-defined]
    request = _request()
    result = CoordinatedWorkflow().invoke(request, _services(request, _decision(0.7), gateway))
    approval_id = next(step.split(":", 1)[1] for step in result.route_history if step.startswith("approval_request:"))
    return gateway, clock, approval_id


def test_approve_requires_admin_scope_capability_and_fresh_market(tmp_path):
    gateway, clock, approval_id = _pending(tmp_path)
    container, client = _admin_client(tmp_path / "api")
    container.approval_gateway = gateway
    try:
        path = f"/v1/approvals/{approval_id}:approve"
        body = {"market_price": 100.1, "market_as_of": clock()}
        # Bearer only, no capability or nonce: refused.
        bearer = {"Authorization": _admin_headers()["Authorization"]}
        assert client.post(path, headers=bearer, json=body).status_code == 403
        # Capability for another action: refused.
        assert client.post(path, headers=_admin_headers(nonce="nonce-approval-00000001",
                                                        actions=("approval.reject",)), json=body).status_code == 403
        # A token without the admin scope: refused.
        scoped = {**_admin_headers(nonce="nonce-approval-00000002", actions=("approval.approve",)),
                  "Authorization": f"Bearer {READER_TOKEN}"}
        assert client.post(path, headers=scoped, json=body).status_code == 403
        assert gateway.store.get(approval_id).status == "pending"
        # Without a server-side price the approval cannot be re-checked: 409,
        # still pending, even though the body carries a price (strict mode).
        gateway.test_source.price = None
        headers = _admin_headers(nonce="nonce-approval-00000003", actions=("approval.approve",))
        refused = client.post(path, headers=headers, json=body)
        assert refused.status_code == 409 and refused.json()["details"]["reason"] == "market_recheck_unavailable"
        assert gateway.store.get(approval_id).status == "pending"
        gateway.test_source.price = 100.1
        headers = _admin_headers(nonce="nonce-approval-00000004", actions=("approval.approve",))
        response = client.post(path, headers=headers, json={})
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["status"] == "approved" and payload["decided_by"] == "ops-console"
        assert payload["playbook"]["terminal_mode"] == "playbook" and payload["approved_until"]
        decisions = journal_decisions(gateway.journal)
        assert [item["outcome"] for item in decisions] == ["refused", "approved"]
        assert decisions[1]["principal"] == "ops-console" and decisions[1]["nonce_id"].startswith("nonce-")
        assert "nonce-approval-00000004" not in decisions[1]["nonce_id"]
        assert decisions[1]["prices"]["market"]["source"] == "test.server"
        # The nonce is single use.
        assert client.post(path, headers=headers, json=body).status_code == 403
        read = client.get(f"/v1/approvals/{approval_id}", headers=bearer)
        assert read.status_code == 200 and read.json()["status"] == "approved"
    finally:
        container.shutdown()


def test_reject_and_expired_approval_over_the_api(tmp_path):
    gateway, clock, approval_id = _pending(tmp_path)
    container, client = _admin_client(tmp_path / "api")
    container.approval_gateway = gateway
    try:
        bearer = {"Authorization": _admin_headers()["Authorization"]}
        listed = client.get("/v1/approvals", headers=bearer)
        assert listed.status_code == 200 and [item["approval_id"] for item in listed.json()["items"]] == [approval_id]
        clock.now += 601
        late = client.post(f"/v1/approvals/{approval_id}:approve", json={"market_price": 100.0, "market_as_of": clock()},
                           headers=_admin_headers(nonce="nonce-approval-00000011", actions=("approval.approve",)))
        assert late.status_code == 409 and late.json()["details"]["reason"] == "approval_expired"
        assert gateway.store.get(approval_id).status == "expired"
        rejected = client.post(f"/v1/approvals/{approval_id}:reject", json={"note": "late"},
                               headers=_admin_headers(nonce="nonce-approval-00000012", actions=("approval.reject",)))
        assert rejected.status_code == 409
        assert client.get("/v1/approvals/apr-missing", headers=bearer).status_code == 404
    finally:
        container.shutdown()


def test_reject_over_the_api(tmp_path):
    gateway, _clock, approval_id = _pending(tmp_path)
    container, client = _admin_client(tmp_path / "api")
    container.approval_gateway = gateway
    try:
        response = client.post(f"/v1/approvals/{approval_id}:reject", json={"note": "conflicting views"},
                               headers=_admin_headers(nonce="nonce-approval-00000021", actions=("approval.reject",)))
        assert response.status_code == 200 and response.json()["status"] == "rejected"
        bad = client.post(f"/v1/approvals/{approval_id}:reject", json={"unexpected": 1},
                          headers=_admin_headers(nonce="nonce-approval-00000022", actions=("approval.reject",)))
        assert bad.status_code == 422
    finally:
        container.shutdown()


def test_approvals_unconfigured_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.delenv("WORKFLOW_APPROVAL_DATABASE_PATH", raising=False)
    container, client = _admin_client(tmp_path / "api")
    try:
        bearer = {"Authorization": _admin_headers()["Authorization"]}
        assert client.get("/v1/approvals", headers=bearer).status_code == 503
    finally:
        container.shutdown()
