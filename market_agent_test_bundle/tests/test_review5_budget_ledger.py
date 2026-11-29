"""Review 5 (OBS-05) budget findings, as regression tests of the fixed behaviour.

M1 ledger write failure, M2 reservations, M3 transient ledger-open failure,
M6 reserved tenant names and live headroom, the decision-loop backoff, the
tokens-only reconciliation row, and embedding spend in the ledger.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

from market_agent.ops import budget_ledger as bl
from market_agent.ops import trader_metrics
from market_agent.ops.metrics import MetricsRegistry

_BUDGET_ENV = ("LLM_REQUEST_BUDGET_USD", "LLM_REQUEST_BUDGET_TOKENS", "LLM_DAILY_BUDGET_USD",
               "LLM_TENANT_DAILY_BUDGET_USD", "LLM_TENANT_DAILY_BUDGETS", "LLM_GLOBAL_MONTHLY_BUDGET_USD",
               "LLM_BUDGET_BACKEND", "LLM_BUDGET_DATABASE_PATH", "LLM_LIVE_RESERVED_USD",
               "LLM_BUDGET_UNFLUSHED_MAX_SECONDS", "LLM_BUDGET_RESERVATION_TTL_SECONDS")


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    for name in _BUDGET_ENV:
        monkeypatch.delenv(name, raising=False)
    bl.set_default_budget()
    registry = MetricsRegistry()
    trader_metrics.use_registry(registry)
    yield registry
    bl.set_default_budget()
    trader_metrics.use_registry(MetricsRegistry())


def _metric(registry: MetricsRegistry, name: str, **labels: str) -> float | None:
    wanted = ",".join(f'{key}="{value}"' for key, value in sorted(labels.items()))
    for line in registry.render().splitlines():
        if line.startswith(f"{name}{{{wanted}}} ") or (not labels and line.startswith(f"{name} ")):
            return float(line.rsplit(" ", 1)[1])
    return None


class _Clock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


def _break_writes(ledger: bl.SpendLedger, monkeypatch) -> None:
    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(ledger, "record", broken)
    monkeypatch.setattr(ledger, "settle", broken)


# --------------------------------------------------------------------------- M1


def test_spend_the_ledger_rejects_still_counts_and_trips_the_hard_stop(tmp_path, monkeypatch, registry):
    ledger = bl.SqliteSpendLedger(tmp_path / "l.sqlite3")
    budget = bl.SharedBudget(ledger, bl.BudgetLimits(daily_usd=1.0), unflushed_max_seconds=30.0)
    bl.set_default_budget(budget)
    clock = _Clock()
    monkeypatch.setattr(bl, "_monotonic", clock)
    _break_writes(ledger, monkeypatch)
    assert bl.check_shared("live").allowed
    bl.record_spend(bl.SpendEntry(cost_usd=10.0, model="gpt-5.4", tenant="live"))
    # The write failed, but the $10 is held in memory and counted: $10 against a $1 cap is refused.
    verdict = bl.check_shared("live")
    assert not verdict.allowed and verdict.scope == "daily"
    assert budget.unflushed_usd == pytest.approx(10.0) and budget.hard_stop_reason == ""
    assert _metric(registry, "llm_budget_unflushed_usd") == pytest.approx(10.0)
    assert _metric(registry, "llm_budget_ledger_errors_total", kind="write") >= 2
    # Under every limit, unflushed spend past the window trips the process hard stop.
    monkeypatch.setattr(budget, "limits", bl.BudgetLimits(daily_usd=1000.0))
    assert bl.check_shared("live").allowed
    clock.now += 31
    verdict = bl.check_shared("live")
    assert not verdict.allowed and verdict.scope == "global" and "hard stop" in verdict.reason
    assert bl.decision_block_reason("live") == "budget_exhausted:global"
    assert _metric(registry, "llm_budget_ledger_degraded") == 1
    with pytest.raises(bl.BudgetExhaustedError):
        bl.admit_call(model="gpt-5.4", input_tokens=10)
    # The ledger comes back: the buffered spend is written once and the stop lifts.
    monkeypatch.undo()
    monkeypatch.setattr(bl, "_monotonic", clock)
    budget.limits = bl.BudgetLimits(daily_usd=1000.0)
    assert bl.check_shared("live").allowed
    assert [row["cost_usd"] for row in ledger.entries()] == [10.0]
    assert budget.unflushed_usd == 0 and _metric(registry, "llm_budget_ledger_degraded") == 0


def test_a_record_that_raises_is_buffered_not_dropped(tmp_path):
    """The review's reproduction: ``budget.record`` itself raising no longer fails open."""
    budget = bl.SharedBudget(bl.SqliteSpendLedger(tmp_path / "l.sqlite3"), bl.BudgetLimits(daily_usd=1.0))

    def broken(entry):
        raise sqlite3.OperationalError("database is locked")

    budget.record = broken  # type: ignore[method-assign]
    bl.set_default_budget(budget)
    assert bl.check_shared("live").allowed
    bl.record_spend(bl.SpendEntry(cost_usd=10.0, model="gpt-5.4", tenant="live"))
    assert not bl.check_shared("live").allowed
    assert budget.ledger.entries()[0]["cost_usd"] == 10.0  # retried by the next check


def test_settle_failure_keeps_the_spend(tmp_path, monkeypatch):
    ledger = bl.SqliteSpendLedger(tmp_path / "l.sqlite3")
    budget = bl.SharedBudget(ledger, bl.BudgetLimits(daily_usd=5.0))
    bl.set_default_budget(budget)
    admission = bl.admit_call(model="gpt-5.4", input_tokens=1000, output_tokens=1000, request=None)
    _break_writes(ledger, monkeypatch)
    admission.settle(usage={"input_tokens": 1000, "output_tokens": 1000})
    assert budget.unflushed_usd == pytest.approx(0.01125)
    monkeypatch.undo()
    assert budget.flush() and ledger.total_cost() == pytest.approx(0.01125)
    assert ledger.reserved_cost() == 0  # the deferred reservation is released after the flush


# --------------------------------------------------------------------------- M2


def test_a_call_whose_projection_exceeds_what_is_left_is_refused(tmp_path, registry):
    ledger = bl.SqliteSpendLedger(tmp_path / "l.sqlite3")
    ledger.record(bl.SpendEntry(cost_usd=0.99, model="gpt-5.4", tenant="live"))
    bl.set_default_budget(bl.SharedBudget(ledger, bl.BudgetLimits(daily_usd=1.0, request_usd=0.0, request_tokens=0)))
    with bl.request_scope(tenant="live", limits=bl.BudgetLimits(request_usd=0.0, request_tokens=0)):
        # ~$10 projected (1M output tokens on gpt-5.4) against $0.01 left.
        with pytest.raises(bl.BudgetExhaustedError) as refused:
            bl.admit_live_call(phase="p", model="gpt-5.4",
                               request_kwargs={"input": "x", "max_output_tokens": 1_000_000})
        assert refused.value.scope == "daily" and "projected" in str(refused.value)
        bl.admit_live_call(phase="p", model="gpt-5.4", request_kwargs={"input": "x", "max_output_tokens": 100})
    assert _metric(registry, "llm_budget_exhausted_total", scope="daily") == 1
    assert ledger.reserved_cost() == 0  # the unsettled admission was released with the scope


def test_concurrent_reservations_never_overshoot_across_processes(tmp_path):
    path = tmp_path / "l.sqlite3"
    limits = bl.BudgetLimits(daily_usd=1.0)
    # Two budgets on one file stand for two processes sharing the ledger.
    budgets = [bl.SharedBudget(bl.SqliteSpendLedger(path), limits) for _ in range(2)]
    admitted: list[str] = []
    refused: list[str] = []
    barrier = threading.Barrier(12)

    def worker(index: int) -> None:
        barrier.wait()
        try:
            admitted.append(budgets[index % 2].reserve("live", cost_usd=0.3, model="gpt-5.4"))
        except bl.BudgetExhaustedError as exc:
            refused.append(exc.scope)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(admitted) == 3 and len(refused) == 9 and set(refused) == {"daily"}
    assert budgets[0].ledger.reserved_cost() == pytest.approx(0.9)
    assert not budgets[1].check("live").allowed or budgets[1].check("live").remaining["daily"] == pytest.approx(0.1)
    # Settling replaces a reservation with the actual cost; releasing frees it.
    budgets[0].settle(admitted[0], bl.SpendEntry(cost_usd=0.05, model="gpt-5.4", tenant="live"))
    budgets[1].release(admitted[1])
    assert budgets[0].ledger.reserved_cost() == pytest.approx(0.3)
    assert budgets[0].ledger.total_cost() == pytest.approx(0.05)
    budgets[0].reserve("live", cost_usd=0.6)


def test_stale_reservations_expire(tmp_path):
    clock = _Clock(1_800_000_000.0)
    budget = bl.SharedBudget(bl.SqliteSpendLedger(tmp_path / "l.sqlite3"), bl.BudgetLimits(daily_usd=1.0),
                             clock=clock, reservation_ttl_seconds=60.0)
    budget.reserve("live", cost_usd=0.9)  # a call that crashed and never settled
    with pytest.raises(bl.BudgetExhaustedError):
        budget.reserve("live", cost_usd=0.5)
    clock.now += 61
    assert budget.reserve("live", cost_usd=0.5)


def test_failed_provider_attempt_releases_its_reservation(tmp_path):
    ledger = bl.SqliteSpendLedger(tmp_path / "l.sqlite3")
    bl.set_default_budget(bl.SharedBudget(ledger, bl.BudgetLimits(daily_usd=1.0)))
    bl.admit_live_call(phase="p", model="gpt-5.4", request_kwargs={"input": "x", "max_output_tokens": 50_000})
    assert ledger.reserved_cost() > 0.4
    # The next attempt on this thread releases the failed one before reserving.
    request = bl.admit_live_call(phase="p", model="gpt-5.4", request_kwargs={"input": "x", "max_output_tokens": 50_000})
    assert ledger.reserved_cost() == pytest.approx(0.500125, rel=1e-3)
    response = SimpleNamespace(usage=SimpleNamespace(input_tokens=100, output_tokens=10, input_tokens_details={},
                                                     output_tokens_details={}, total_tokens=110), output=[])
    bl.charge_live_call(request, phase="p", model="gpt-5.4", response=response)
    assert ledger.reserved_cost() == 0 and ledger.total_cost() == pytest.approx(0.000225)


def test_request_scope_reservations_bound_concurrent_calls():
    request = bl.RequestBudget(usd_cap=1.0, token_cap=0)
    hold = request.reserve(0, 0.6)
    with pytest.raises(bl.BudgetExhaustedError):
        bl.RequestBudget.reserve(request, 0, 0.6)
    request = bl.RequestBudget(usd_cap=1.0, token_cap=0)
    hold = request.reserve(0, 0.6)
    request.charge(tokens=10, cost_usd=0.1, hold=hold)
    request.reserve(0, 0.6)
    assert request.cost_usd == pytest.approx(0.1) and request.reserved_usd == pytest.approx(0.6)


# --------------------------------------------------------------------------- M3


def test_a_transient_open_failure_recovers_with_backoff(tmp_path, monkeypatch, registry):
    calls = {"n": 0}
    real = bl.ledger_from_environment
    clock = _Clock()
    monkeypatch.setattr(bl, "_monotonic", clock)

    def flaky(env=None, *, limits=None):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise OSError("postgres: connection refused")
        return real(env, limits=limits)

    monkeypatch.setattr(bl, "ledger_from_environment", flaky)
    monkeypatch.setenv("LLM_BUDGET_DATABASE_PATH", str(tmp_path / "l.sqlite3"))
    monkeypatch.setenv("LLM_DAILY_BUDGET_USD", "50")
    bl.set_default_budget()
    assert not bl.check_shared("live").allowed  # fail closed for now
    bl.record_spend(bl.SpendEntry(cost_usd=0.25, model="gpt-5.4", tenant="live"))  # buffered meanwhile
    assert not bl.check_shared("live").allowed and calls["n"] == 1  # within the 5 s backoff
    clock.now += 5
    assert not bl.check_shared("live").allowed and calls["n"] == 2  # still down: backoff doubles
    assert bl.default_budget().backoff == 10.0
    clock.now += 9
    assert not bl.check_shared("live").allowed and calls["n"] == 2
    clock.now += 1
    verdict = bl.check_shared("live")
    assert verdict.allowed and calls["n"] == 3
    assert verdict.remaining["daily"] == pytest.approx(49.75)  # the buffered spend reached the ledger
    assert _metric(registry, "llm_budget_ledger_errors_total", kind="open") == 2
    assert _metric(registry, "llm_budget_ledger_degraded") == 0


def test_open_backoff_is_capped_at_60_seconds(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(bl, "_monotonic", clock)
    monkeypatch.setenv("LLM_BUDGET_BACKEND", "carrier-pigeon")
    seen = []
    for _ in range(7):
        budget = bl.default_budget()
        seen.append(budget.backoff)
        clock.now = budget.retry_at
    assert seen == [5.0, 10.0, 20.0, 40.0, 60.0, 60.0, 60.0]


# --------------------------------------------------------------------------- M6


@pytest.mark.parametrize("name", ["live", "Shadow", "system", "_internal", " live "])
def test_reserved_tenant_names_cannot_be_api_principals(tmp_path, name):
    from market_agent.backend.api_security import TokenRegistry, TokenRegistryError, hash_token

    path = tmp_path / "tokens.json"
    path.write_text(json.dumps({"version": 1, "tokens": {hash_token("t" * 40): {"principal": name,
                                                                                "scopes": ["tasks:read"]}}}))
    with pytest.raises(TokenRegistryError, match="reserved"):
        TokenRegistry.from_file(path)
    path.write_text(json.dumps({"version": 1, "tokens": {hash_token("t" * 40): {"principal": "alice",
                                                                                "scopes": ["tasks:read"]}}}))
    assert TokenRegistry.from_file(path).principals() == ["alice"]


def test_live_keeps_reserved_headroom_on_the_shared_scopes(tmp_path):
    ledger = bl.SqliteSpendLedger(tmp_path / "l.sqlite3")
    budget = bl.SharedBudget(ledger, bl.BudgetLimits(daily_usd=10.0, global_monthly_usd=100.0,
                                                     live_reserved_usd=3.0))
    bl.set_default_budget(budget)
    ledger.record(bl.SpendEntry(cost_usd=7.0, model="gpt-5.4", tenant="alice", path="governed"))
    # Backend principals and the shadow worker stop at limit - reserved ...
    for tenant in ("alice", "shadow", "system"):
        verdict = bl.check_shared(tenant)
        assert not verdict.allowed and verdict.scope == "daily" and "held back for the live trader" in verdict.reason
    # ... while live can still use the full limit.
    assert bl.check_shared("live").allowed and bl.decision_block_reason("live") == ""
    bl.admit_call(model="gpt-5.4", tenant="live", request=None, projected_usd=2.9)
    with pytest.raises(bl.BudgetExhaustedError):
        bl.admit_call(model="gpt-5.4", tenant="live", request=None, projected_usd=0.2)
    assert bl.BudgetLimits.from_env({"LLM_LIVE_RESERVED_USD": "15"}).live_reserved_usd == 15.0


# --------------------------------------------------------------------------- decision-loop backoff


def test_exhausted_budget_without_a_playbook_backs_off_and_counts_once(tmp_path, monkeypatch, registry):
    from market_agent.agent_execution_loop import ExecutionLoopMixin
    from market_agent.execution_loop import decision_pipeline

    monkeypatch.setenv("LLM_BUDGET_DATABASE_PATH", str(tmp_path / "l.sqlite3"))
    monkeypatch.setenv("LLM_DAILY_BUDGET_USD", "0.01")
    bl.record_spend(bl.SpendEntry(cost_usd=0.02, model="gpt-5.4", tenant="live"))
    checks = []
    real = bl.decision_block_reason

    def counting(*args, **kwargs):
        checks.append(kwargs.get("record", True))
        return real(*args, **kwargs)

    monkeypatch.setattr(bl, "decision_block_reason", counting)
    now = [1_800_000_000.0]
    monkeypatch.setattr(decision_pipeline.time, "time", lambda: now[0])

    class Agent(ExecutionLoopMixin):
        active_query_interval_seconds = 300.0
        next_active_query_due_at = 0.0

        def query_new_playbook(self, *args, **kwargs):
            raise AssertionError("no decision while the budget is exhausted")

    agent = Agent()
    for _ in range(20):  # the loop asks every ~3 s while there is no playbook
        agent._run_playbook_decision("no_active_playbook", None)
        assert agent._last_playbook_query_outcome == "skipped"
        now[0] += 3
    assert checks == [False]  # one ledger check per minute, never counted by the hook itself
    assert _metric(registry, "llm_budget_exhausted_total", scope="daily") == 1
    now[0] += 60
    agent._run_playbook_decision("no_active_playbook", None)
    assert checks == [False, False]
    assert _metric(registry, "llm_budget_exhausted_total", scope="daily") == 1  # same UTC day: counted once
    # The next UTC day is a new period: counted again (here still exhausted by fresh spend).
    now[0] = bl.budget_period("daily", now[0])[1] + 1
    bl.record_spend(bl.SpendEntry(cost_usd=0.02, model="gpt-5.4", tenant="live", recorded_at=now[0]))
    monkeypatch.setattr(bl.time, "time", lambda: now[0])
    agent._run_playbook_decision("no_active_playbook", None)
    assert _metric(registry, "llm_budget_exhausted_total", scope="daily") == 2


def test_budget_period_boundaries():
    key, boundary = bl.budget_period("daily", 1_795_740_000.0)  # 2026-11-27 00:40 UTC
    assert key == "daily:2026-11-27" and boundary == 1_795_824_000.0
    key, boundary = bl.budget_period("global", 1_795_740_000.0)
    assert key == "global:2026-11" and boundary == 1_796_083_200.0  # 2026-12-01


# --------------------------------------------------------------------------- reconciliation


def test_tokens_only_invoice_rows_are_unverifiable(tmp_path, capsys):
    from market_agent.ops.cost.__main__ import main

    ledger = bl.SqliteSpendLedger(tmp_path / "ledger.sqlite3")
    ledger.record(bl.SpendEntry(cost_usd=5.0, model="gpt-5.4", recorded_at=1795737600 + 60, input_tokens=100,
                                output_tokens=50))
    usage_page = {"object": "page", "data": [{"object": "bucket", "start_time": 1795737600, "end_time": 1795824000,
                                              "results": [{"object": "organization.usage.completions.result",
                                                           "model": "gpt-5.4", "input_tokens": 100,
                                                           "output_tokens": 50, "num_model_requests": 2}]}]}
    invoice = tmp_path / "usage.json"
    invoice.write_text(json.dumps(usage_page), encoding="utf-8")
    args = ["reconcile", "--invoice", str(invoice), "--ledger-db", str(ledger.path), "--format", "json"]
    assert main(args) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False and report["unverifiable"] == 1 and report["rows"][0]["status"] == "unverifiable"
    assert main(args + ["--allow-unverifiable"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True


# --------------------------------------------------------------------------- embeddings


def test_embedding_spend_goes_through_the_ledger(tmp_path, monkeypatch):
    from market_agent.workflow_embedding_client import (
        EmbeddingNotDispatched,
        EmbeddingRequest,
        EmbeddingResponse,
        OpenAIEmbeddingClient,
        embedding_cost,
    )

    ledger = bl.SqliteSpendLedger(tmp_path / "l.sqlite3")
    budget = bl.SharedBudget(ledger, bl.BudgetLimits(daily_usd=1.0))
    bl.set_default_budget(budget)
    client = OpenAIEmbeddingClient(api_key="k")
    sent = []

    def dispatch(request, remaining):
        sent.append(request.text)
        return EmbeddingResponse(vector=(0.1,) * 1536, prompt_tokens=12, total_tokens=12,
                                 model_id="text-embedding-3-small", provider_request_id="req",
                                 estimated_cost_usd=float(embedding_cost(12)))

    monkeypatch.setattr(client, "_dispatch", dispatch)
    request = EmbeddingRequest(text="CPI rose", workflow_id="w", trace_id="t-emb", task_id="k",
                               deadline_epoch=time.time() + 60, cost_limit_usd=0.001)
    client.invoke(request)
    rows = ledger.entries(trace_id="t-emb")
    assert len(rows) == 1 and rows[0]["path"] == "embedding" and rows[0]["input_tokens"] == 12
    assert rows[0]["cost_usd"] == pytest.approx(float(embedding_cost(12)))
    ledger.record(bl.SpendEntry(cost_usd=2.0, model="gpt-5.4", tenant="live"))
    with pytest.raises(EmbeddingNotDispatched, match="model budget"):
        client.invoke(request)
    assert len(sent) == 1
