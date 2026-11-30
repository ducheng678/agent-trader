"""Phase 5 integration: OBS-05 budget hooks in the governed, shadow, approval and backend paths."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from market_agent.approvals import ApprovalError, MarketQuote
from market_agent.backend.cache import TTLCache
from market_agent.backend.database import JobRepository
from market_agent.backend.message_bus import InMemoryMessageBus
from market_agent.backend.observability import MetricsRegistry
from market_agent.backend.task_queue import BUDGET_TENANT_KEY, BackgroundTaskQueue
from market_agent.convergence.bridge import ShadowBridge
from market_agent.execution.order_journal import OrderJournal
from market_agent.ops import budget_ledger, trader_metrics
from market_agent.ops.metrics import MetricsRegistry as TraderRegistry
from market_agent.workflow_contracts import Action, WorkflowRequest
from market_agent_test_bundle.tests.test_agt_approval_flow import _needs_approval, allow_guardian
from market_agent_test_bundle.tests.test_convergence_bridge import live_context, long_result, settings

_BUDGET_ENV = ("LLM_REQUEST_BUDGET_USD", "LLM_REQUEST_BUDGET_TOKENS", "LLM_DAILY_BUDGET_USD",
               "LLM_TENANT_DAILY_BUDGET_USD", "LLM_TENANT_DAILY_BUDGETS", "LLM_GLOBAL_MONTHLY_BUDGET_USD",
               "LLM_BUDGET_BACKEND", "LLM_BUDGET_DATABASE_PATH", "DECISION_REPLAY_CAPTURE_PATH")
REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean_budget(monkeypatch):
    for name in _BUDGET_ENV:
        monkeypatch.delenv(name, raising=False)
    for name in ("TRADE_SYMBOL", "TRADE_SYMBOLS", "WORKFLOW_APPROVAL_KNOWN_SYMBOLS", "RISK_SYMBOL_ALLOWLIST"):
        monkeypatch.delenv(name, raising=False)
    budget_ledger.set_default_budget()
    trader_metrics.use_registry(TraderRegistry())
    yield
    budget_ledger.set_default_budget()
    trader_metrics.use_registry(TraderRegistry())


def _shared(tmp_path, **limits) -> budget_ledger.SharedBudget:
    budget = budget_ledger.SharedBudget(budget_ledger.SqliteSpendLedger(tmp_path / "llm_budget.sqlite3"),
                                        budget_ledger.BudgetLimits(**limits))
    budget_ledger.set_default_budget(budget)
    return budget


def _spend(budget: budget_ledger.SharedBudget, tenant: str, usd: float) -> None:
    budget.record(budget_ledger.SpendEntry(cost_usd=usd, model="gpt-5.4", tenant=tenant, path="governed"))


# ----------------------------------------------------------------- shadow worker


def test_exhausted_daily_budget_skips_the_shadow_job(tmp_path):
    calls = []

    def runner(request):
        calls.append(request)
        return long_result(request)

    _spend(_shared(tmp_path, daily_usd=1.0), "live", 2.0)
    bridge = ShadowBridge(runner, settings=settings(tmp_path), journal=OrderJournal(tmp_path / "o.jsonl"))
    outcome = bridge.process(live_context())
    assert outcome["status"] == "budget_exhausted:daily"
    assert calls == [] and bridge.stats["budget_skipped"] == 1
    assert outcome["governed"]["action"] == "no_trade"


def test_shadow_records_the_request_and_runs_under_the_shadow_tenant(tmp_path, monkeypatch):
    capture = tmp_path / "capture.jsonl"
    monkeypatch.setenv("DECISION_REPLAY_CAPTURE_PATH", str(capture))
    seen = []

    def runner(request):
        seen.append(budget_ledger.current_tenant(""))
        return long_result(request)

    fetched_at = time.time() - 20.0
    bridge = ShadowBridge(runner, settings=settings(tmp_path), journal=OrderJournal(tmp_path / "o.jsonl"))
    outcome = bridge.process(live_context(context_fetched_at=fetched_at))
    assert outcome["status"] == "completed" and seen == [budget_ledger.SHADOW_TENANT]
    (record,) = [json.loads(line) for line in capture.read_text(encoding="utf-8").splitlines()]
    assert record["kind"] == "request" and record["trace_id"] == "trace-1"
    assert record["as_of_epoch"] == pytest.approx(fetched_at)
    assert record["request"]["workflow_id"] == outcome["workflow_id"]
    # EVAL-10: the decision-time calibration features are stored for future fits.
    (row,) = bridge.store.rows()
    assert row["calibration_features"] == {"trigger_trust": None, "evidence_count": 0,
                                           "snapshot_cross_check": None, "degradation_rung": 0}


def test_shadow_tenant_budget_alone_skips(tmp_path):
    budget = _shared(tmp_path, tenant_overrides={"shadow": 0.5})
    _spend(budget, "shadow", 0.6)
    bridge = ShadowBridge(long_result, settings=settings(tmp_path), journal=OrderJournal(tmp_path / "o.jsonl"))
    assert bridge.process(live_context())["status"] == "budget_exhausted:tenant"


# ----------------------------------------------------------------- approvals


@pytest.fixture()
def gateway(tmp_path):
    from market_agent.approvals import ApprovalGateway, SqliteApprovalStore
    from market_agent.workflow_risk_gate import RiskPolicy
    from market_agent_test_bundle.tests.test_agt_approval_flow import Clock, Recorder

    journal = OrderJournal(tmp_path / "orders.jsonl")
    built = ApprovalGateway(store=SqliteApprovalStore(tmp_path / "approvals.sqlite3"), notifier=Recorder(),
                            clock=Clock(), risk_policy=RiskPolicy(require_technical_confirmation=False),
                            guardian=allow_guardian, journal=journal)
    built.test_clock = built.clock  # type: ignore[attr-defined]
    built.test_journal = journal  # type: ignore[attr-defined]
    return built


def test_approval_is_refused_while_the_approver_tenant_budget_is_exhausted(tmp_path, gateway):
    budget = _shared(tmp_path, tenant_overrides={"alice": 1.0})
    _spend(budget, "alice", 1.5)
    _, approval_id = _needs_approval(gateway)
    quote = MarketQuote(price=100.0, as_of=gateway.clock() - 1)
    with pytest.raises(ApprovalError) as error:
        gateway.approve(approval_id, principal="alice", quote=quote, tenant="alice")
    assert error.value.code == "budget_exhausted"
    assert gateway.store.get(approval_id).status == "pending"
    refused = [entry["payload"] for entry in gateway.test_journal.iter_entries()
               if entry["kind"] == "approval_decision"]
    assert refused[-1]["outcome"] == "refused" and refused[-1]["reasons"] == ["budget_exhausted:tenant"]
    # Another approver's tenant has budget left; the default tenant is ``live``.
    outcome = gateway.approve(approval_id, principal="bob", quote=quote)
    assert outcome.record.status == "approved"


def test_exhausted_global_budget_refuses_every_approval(tmp_path, gateway):
    _spend(_shared(tmp_path, global_monthly_usd=1.0), "live", 1.0)
    _, approval_id = _needs_approval(gateway)
    with pytest.raises(ApprovalError) as error:
        gateway.approve(approval_id, principal="bob", quote=MarketQuote(price=100.0, as_of=gateway.clock() - 1))
    assert error.value.code == "budget_exhausted"


# ----------------------------------------------------------------- governed run


def _staging_request() -> WorkflowRequest:
    from deployment.host.staging_run import default_payload

    payload = dict(default_payload("passive_event"))
    payload.pop("tenant_id")
    return WorkflowRequest(workflow_id="wf-p5int-budget", trace_id="5" * 32, **payload)


def _scripted_run(tmp_path, client_wrapper):
    from deployment.host.staging_run import STAGING_DIR, _CaseProvider, _scripted_application
    from market_agent.evaluation.scripted_provider import ScriptBook, ScriptedModelProvider

    book = ScriptBook.from_file(STAGING_DIR / "passive_event_playbook.json")
    provider = _CaseProvider(ScriptedModelProvider(book), sorted(book.cases)[0])
    application = _scripted_application(tmp_path, client_wrapper(provider))
    return application.run_workflow(_staging_request())


def test_governed_run_ends_no_trade_when_the_daily_budget_is_exhausted(tmp_path):
    from market_agent.workflow_production_application import governed_client_for_tenant

    calls = []

    class Counting:
        def __init__(self, inner):
            self.inner = inner

        def invoke(self, request):
            calls.append(request.output_schema_id)
            return self.inner.invoke(request)

    def wrap(provider):
        return governed_client_for_tenant(budget_ledger.wrap_governed_model_client(Counting(provider)), "alice")

    baseline = _scripted_run(tmp_path / "ok", wrap)
    assert baseline.final_action is Action.LONG and calls
    _spend(_shared(tmp_path, daily_usd=1.0), "live", 1.0)
    calls.clear()
    result = _scripted_run(tmp_path / "exhausted", wrap)
    assert result.final_action is Action.NO_TRADE and calls == []


def test_governed_client_records_spend_for_the_bound_tenant(tmp_path):
    from market_agent.workflow_production_application import governed_client_for_tenant

    budget = _shared(tmp_path, tenant_daily_usd=100.0)
    usage = SimpleNamespace(cost_usd=0.25, model_id="gpt-5.4", input_tokens=10, cached_input_tokens=0,
                            output_tokens=5, web_search_tool_calls=0)

    class Inner:
        def invoke(self, request):
            return SimpleNamespace(content="{}", usage=usage)

    client = governed_client_for_tenant(budget_ledger.wrap_governed_model_client(Inner()), "carol")
    client.invoke(SimpleNamespace(output_schema_id="technical-v1", trace_id="t"))
    assert budget.ledger.total_cost(day=budget_ledger.utc_day(time.time()), tenant="carol") == pytest.approx(0.25)


def test_production_composition_wraps_the_provider_client(tmp_path, monkeypatch):
    from market_agent.backend.settings import BackendSettings
    from market_agent.workflow_openai_client import OpenAIModelClient
    from market_agent.workflow_production_application import _production_dependencies

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    settings_ = BackendSettings(environment="test", prompt_registry_path=tmp_path / "prompts.sqlite3",
                                audit_database_path=tmp_path / "audit.sqlite3")
    dependencies = _production_dependencies(
        settings=settings_, memory_repository=None, semantic_cache=None, historical_answer_cache=None,
        prompt_release_manager=None, completion_hook=lambda *_args: None)
    with budget_ledger.tenant_scope("dave"):
        driver = dependencies.driver_factory("default", lambda _attempt: None)
    client = driver._client
    assert isinstance(client, budget_ledger.BudgetedModelClient) and client._tenant == "dave"
    # The AGT-10 tier -> model ID map stays inside the wrapper.
    assert isinstance(client.inner, OpenAIModelClient)
    # Without a bound principal the workflow tenant is charged.
    assert dependencies.driver_factory("default", lambda _attempt: None)._client._tenant == "default"


# ----------------------------------------------------------------- backend task queue


def _queue(tmp_path) -> BackgroundTaskQueue:
    return BackgroundTaskQueue(JobRepository(tmp_path / "jobs.sqlite3"), TTLCache(32, 60), InMemoryMessageBus(),
                               MetricsRegistry(), 2, 4, 1, 0)


def _wait(queue: BackgroundTaskQueue, job_id: str):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = queue.get_job(job_id)
        if job.status in {"succeeded", "failed"}:
            return job
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_task_queue_carries_the_tenant_to_the_worker_and_honours_per_tenant_budgets(tmp_path):
    budget = _shared(tmp_path, tenant_overrides={"alice": 1.0, "bob": 1.0})
    _spend(budget, "alice", 1.0)
    usage = SimpleNamespace(cost_usd=0.1, model_id="gpt-5.4", input_tokens=1, cached_input_tokens=0,
                            output_tokens=1, web_search_tool_calls=0)

    class Inner:
        def invoke(self, request):
            return SimpleNamespace(content="{}", usage=usage)

    client = budget_ledger.wrap_governed_model_client(Inner())
    seen = []

    def handler(payload):
        seen.append((budget_ledger.current_tenant(""), dict(payload)))
        client.invoke(SimpleNamespace(output_schema_id="x", trace_id=""))
        return {"ok": True}

    queue = _queue(tmp_path)
    queue.register("model_task", handler)
    try:
        # A caller cannot pick its tenant through the payload.
        alice = queue.submit("model_task", {"value": 1, BUDGET_TENANT_KEY: "bob"}, tenant="alice")
        bob = queue.submit("model_task", {"value": 2}, tenant="bob")
        assert _wait(queue, alice.job.job_id).status == "failed"
        assert _wait(queue, bob.job.job_id).status == "succeeded"
    finally:
        queue.shutdown()
    assert sorted(seen, key=lambda item: item[0]) == [("alice", {"value": 1}), ("bob", {"value": 2})]
    day = budget_ledger.utc_day(time.time())
    assert budget.ledger.total_cost(day=day, tenant="bob") == pytest.approx(0.1)
    assert budget.ledger.total_cost(day=day, tenant="alice") == pytest.approx(1.0)


def test_tenant_is_not_part_of_the_idempotency_fingerprint(tmp_path):
    queue = _queue(tmp_path)
    queue.register("echo", lambda payload: payload)
    try:
        first = queue.submit("echo", {"value": 1}, idempotency_key="k-1", tenant="alice")
        again = queue.submit("echo", {"value": 1}, idempotency_key="k-1", tenant="bob")
        assert again.reused and again.job.job_id == first.job.job_id
    finally:
        queue.shutdown()


def test_api_binds_the_principal_as_budget_tenant(tmp_path):
    from fastapi.testclient import TestClient

    from market_agent.backend.api import create_app
    from market_agent_test_bundle.tests.test_sec_api_hardening import WRITER_TOKEN, _container

    container = _container(tmp_path)
    seen = []
    container.task_queue.register("whoami", lambda payload: seen.append(budget_ledger.current_tenant("")) or {})
    client = TestClient(create_app(container))
    try:
        accepted = client.post("/v1/tasks/whoami", headers={"Authorization": f"Bearer {WRITER_TOKEN}"},
                               json={"payload": {}})
        assert accepted.status_code == 202
        assert _wait(container.task_queue, accepted.json()["job_id"]).status == "succeeded"
    finally:
        container.shutdown()
    assert seen == ["scheduler"]


def test_production_env_example_lists_the_budget_and_capture_settings():
    text = (REPO / "config" / "production.env.example").read_text(encoding="utf-8")
    values = dict(line.split("=", 1) for line in text.splitlines() if line and not line.startswith("#"))
    for name in ("LLM_REQUEST_BUDGET_USD", "LLM_REQUEST_BUDGET_TOKENS", "LLM_DAILY_BUDGET_USD",
                 "LLM_TENANT_DAILY_BUDGET_USD", "LLM_TENANT_DAILY_BUDGETS", "LLM_GLOBAL_MONTHLY_BUDGET_USD",
                 "LLM_BUDGET_BACKEND", "LLM_BUDGET_DATABASE_PATH", "DECISION_REPLAY_CAPTURE_PATH"):
        assert name in values
    limits = budget_ledger.BudgetLimits.from_env(values)
    assert limits.shared_limits_set and limits.tenant_limit("live") == 30.0
