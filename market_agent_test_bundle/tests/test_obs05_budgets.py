"""OBS-05: per-request, tenant, daily and global model budgets with a hard stop, and invoice reconciliation."""

from __future__ import annotations

import json
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from market_agent.ops import budget_ledger, trader_metrics
from market_agent.ops.metrics import MetricsRegistry

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "market_agent" / "ops" / "cost" / "samples"
_BUDGET_ENV = ("LLM_REQUEST_BUDGET_USD", "LLM_REQUEST_BUDGET_TOKENS", "LLM_DAILY_BUDGET_USD",
               "LLM_TENANT_DAILY_BUDGET_USD", "LLM_TENANT_DAILY_BUDGETS", "LLM_GLOBAL_MONTHLY_BUDGET_USD",
               "LLM_BUDGET_BACKEND", "LLM_BUDGET_DATABASE_PATH")


@pytest.fixture(autouse=True)
def _clean_budget_env(monkeypatch):
    for name in _BUDGET_ENV:
        monkeypatch.delenv(name, raising=False)
    budget_ledger.set_default_budget()
    registry = MetricsRegistry()
    trader_metrics.use_registry(registry)
    yield registry
    budget_ledger.set_default_budget()
    trader_metrics.use_registry(MetricsRegistry())


@pytest.fixture
def ledger_path(tmp_path, monkeypatch):
    path = tmp_path / "llm_budget.sqlite3"
    monkeypatch.setenv("LLM_BUDGET_DATABASE_PATH", str(path))
    return path


def _usage_response(input_tokens: int = 1000, output_tokens: int = 500, model: str = "gpt-5.4"):
    usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens,
                            total_tokens=input_tokens + output_tokens,
                            input_tokens_details={"cached_tokens": 0}, output_tokens_details={"reasoning_tokens": 0})
    return SimpleNamespace(output_text="{}", model=model, id="resp", usage=usage, output=[])


class _Provider:
    def __init__(self, input_tokens: int = 1000, output_tokens: int = 500) -> None:
        self.calls: list[str] = []
        self.tokens = (input_tokens, output_tokens)

    def create(self, *, timeout: float, **kwargs):
        model = str(kwargs.get("model", ""))
        self.calls.append(model)
        return _usage_response(*self.tokens, model=model)


def _engine(provider, **attributes):
    from market_agent.tool_calling import ToolCallingMixin

    class Engine(ToolCallingMixin):
        def _build_prompt_cache_key(self, *, phase, create_kwargs):
            return ""

    engine = Engine()
    engine.client = provider
    engine.llm_workflow = None
    for name, value in attributes.items():
        setattr(engine, name, value)
    return engine


def _metric(registry: MetricsRegistry, name: str, **labels: str) -> float | None:
    wanted = ",".join(f'{key}="{value}"' for key, value in sorted(labels.items()))
    for line in registry.render().splitlines():
        if line.startswith(f"{name}{{{wanted}}} ") or (not labels and line.startswith(f"{name} ")):
            return float(line.rsplit(" ", 1)[1])
    return None


# --------------------------------------------------------------------------- per-request budget (live path)


def test_request_budget_refuses_the_call_that_would_exceed_it():
    budget = budget_ledger.RequestBudget(usd_cap=0.01, token_cap=0)
    budget.admit("gpt-5.4", {"input": "x" * 400})
    budget.charge(tokens=1500, cost_usd=0.009)
    with pytest.raises(budget_ledger.BudgetExhaustedError) as refused:
        budget.admit("gpt-5.4", {"input": "x" * 4000, "max_output_tokens": 1000})
    assert refused.value.scope == "request"
    # Once exhausted the request stays closed, even for a tiny call.
    with pytest.raises(budget_ledger.BudgetExhaustedError):
        budget.admit("gpt-5.4", {"input": "x"})


def test_request_token_cap_and_image_allowance():
    budget = budget_ledger.RequestBudget(usd_cap=0, token_cap=2_000)
    image = {"type": "input_image", "image_url": "data:image/png;base64," + "A" * 100_000}
    # The base64 payload is not counted as text: one image is a fixed allowance.
    assert 1_000 <= budget_ledger.estimate_request_tokens({"input": [{"role": "user", "content": [image]}]})[0] < 1_010
    budget.admit("unknown-model", {"input": [{"role": "user", "content": [image]}]})
    budget.charge(tokens=1_500, cost_usd=0.0)
    with pytest.raises(budget_ledger.BudgetExhaustedError):
        budget.admit("unknown-model", {"input": "y" * 4_000})


def test_live_engine_stops_issuing_calls_when_the_request_budget_is_spent(monkeypatch, _clean_budget_env):
    from market_agent.tool_calling import BUDGET, LLMBudgetExceededError, LLMCallError

    monkeypatch.setenv("LLM_REQUEST_BUDGET_USD", "0.003")
    provider = _Provider(input_tokens=1000, output_tokens=200)  # gpt-5.4: $0.00325 per call
    engine = _engine(provider, openai_fallback_model="gpt-5.4-mini",
                     openai_fallback_phases=frozenset({"market_news_context"}))
    with budget_ledger.request_scope(tenant="live", trace_id="t-req") as request:
        engine._responses_create_with_retry(phase="market_news_context", model="gpt-5.4", input=[])
        with pytest.raises(LLMBudgetExceededError) as refused:
            engine._responses_create_with_retry(phase="market_news_context", model="gpt-5.4", input=[])
        with pytest.raises(LLMCallError):
            engine._responses_create_with_retry(phase="playbook", model="gpt-5.4", input=[])
    # One call reached the provider; the budget refusal was not retried and no fallback model served it.
    assert provider.calls == ["gpt-5.4"]
    assert refused.value.error_class == BUDGET and refused.value.scope == "request"
    assert request.snapshot()["calls"] == 1 and request.cost_usd == pytest.approx(0.00325)
    assert _metric(_clean_budget_env, "llm_budget_exhausted_total", scope="request") == 2
    assert _metric(_clean_budget_env, "llm_budget_remaining_usd", scope="request") == 0
    # A new request starts with a fresh budget.
    with budget_ledger.request_scope(tenant="live"):
        engine._responses_create_with_retry(phase="playbook", model="gpt-5.4", input=[])
    assert len(provider.calls) == 2


def test_refused_decision_in_the_real_live_loop_makes_no_entry_and_exits_still_run(tmp_path, monkeypatch):
    from market_agent.convergence.chaos import FakeExchange, FakeReader, LONG_POSITION, make_executor, run_live_loop

    monkeypatch.setenv("LLM_REQUEST_BUDGET_USD", "0.003")
    provider = _Provider(input_tokens=1000, output_tokens=200)
    engine = _engine(provider)
    executor = make_executor(tmp_path, FakeReader(LONG_POSITION), exchange := FakeExchange())
    entry = SimpleNamespace(entry_plan=SimpleNamespace(action_decision=SimpleNamespace(action="long"), execute_now=True))

    def decide():
        engine._responses_create_with_retry(phase="market_news_context", model="gpt-5.4", input=[])
        engine._responses_create_with_retry(phase="playbook", model="gpt-5.4", input=[])
        return entry

    loop = run_live_loop(decide, executor, ticks=3)
    assert loop.decisions == 3 and loop.entries == [] and exchange.opens() == 0
    assert len(loop.decision_errors) == 3 and all("budget" in error for error in loop.decision_errors)
    assert loop.exits and exchange.closes() == 1 and loop.risk_steps == 3
    # Each decision was its own request: one provider call per decision, the second refused.
    assert len(provider.calls) == 3


# --------------------------------------------------------------------------- shared ledger and hard stop


def test_daily_budget_hard_stop_refuses_live_calls_and_exports_metrics(ledger_path, monkeypatch, _clean_budget_env):
    from market_agent.tool_calling import LLMBudgetExceededError

    monkeypatch.setenv("LLM_DAILY_BUDGET_USD", "0.005")
    provider = _Provider(input_tokens=1000, output_tokens=200)
    engine = _engine(provider)
    with budget_ledger.request_scope(tenant="live", trace_id="t-day-1"):
        engine._responses_create_with_retry(phase="playbook", model="gpt-5.4", input=[])
    with budget_ledger.request_scope(tenant="live", trace_id="t-day-2"):
        engine._responses_create_with_retry(phase="playbook", model="gpt-5.4", input=[])
    with budget_ledger.request_scope(tenant="live", trace_id="t-day-3"):
        with pytest.raises(LLMBudgetExceededError) as refused:
            engine._responses_create_with_retry(phase="playbook", model="gpt-5.4", input=[])
    assert refused.value.scope == "daily" and len(provider.calls) == 2
    ledger = budget_ledger.SqliteSpendLedger(ledger_path)
    entries = ledger.entries()
    assert [entry["trace_id"] for entry in entries] == ["t-day-1", "t-day-2"]
    assert {entry["tenant"] for entry in entries} == {"live"} and {entry["path"] for entry in entries} == {"live"}
    assert ledger.total_cost(day=budget_ledger.utc_day(time.time())) == pytest.approx(0.0065)
    assert _metric(_clean_budget_env, "llm_budget_remaining_usd", scope="daily") == 0
    assert _metric(_clean_budget_env, "llm_budget_limit_usd", scope="daily") == pytest.approx(0.005)
    assert _metric(_clean_budget_env, "llm_budget_exhausted_total", scope="daily") == 1
    # The decision hooks (live loop, shadow worker, approvals) see the hard stop too.
    assert budget_ledger.decision_block_reason("live") == "budget_exhausted:daily"
    assert budget_ledger.decision_block_reason(budget_ledger.SHADOW_TENANT) == "budget_exhausted:daily"
    with pytest.raises(budget_ledger.BudgetExhaustedError):
        budget_ledger.assert_decision_allowed("alice")


def test_tenant_and_global_scopes(ledger_path, monkeypatch):
    monkeypatch.setenv("LLM_TENANT_DAILY_BUDGET_USD", "1.0")
    monkeypatch.setenv("LLM_TENANT_DAILY_BUDGETS", "alice=0.10, bogus")
    monkeypatch.setenv("LLM_GLOBAL_MONTHLY_BUDGET_USD", "5.0")
    budget_ledger.record_spend(budget_ledger.SpendEntry(cost_usd=0.10, model="gpt-5.6-terra", tenant="alice",
                                                         path="governed"))
    assert budget_ledger.decision_block_reason("alice") == "budget_exhausted:tenant"
    assert budget_ledger.decision_block_reason("bob") == ""
    budget_ledger.record_spend(budget_ledger.SpendEntry(cost_usd=4.95, model="gpt-5.4", tenant="live"))
    verdict = budget_ledger.check_shared("bob")
    assert not verdict.allowed and verdict.scope == "global"
    status = budget_ledger.status("bob")
    assert status["spent"]["month"] == pytest.approx(5.05) and status["verdict"]["allowed"] is False


def test_no_ledger_configured_means_only_the_request_scope_applies(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert budget_ledger.default_budget() is None
    assert budget_ledger.decision_block_reason("live") == ""
    budget_ledger.record_spend(budget_ledger.SpendEntry(cost_usd=1.0, model="gpt-5.4"))
    assert not (tmp_path / "runtime").exists()
    # Setting any shared limit turns the ledger on at the default path.
    monkeypatch.setenv("LLM_DAILY_BUDGET_USD", "3")
    budget = budget_ledger.default_budget()
    assert isinstance(budget, budget_ledger.SharedBudget)
    assert (tmp_path / budget_ledger.DEFAULT_LEDGER_PATH).is_file()


def test_unusable_ledger_fails_closed(monkeypatch):
    monkeypatch.setenv("LLM_BUDGET_BACKEND", "carrier-pigeon")
    assert budget_ledger.decision_block_reason("live") == "budget_exhausted:global"


def test_live_loop_hard_stop_skips_the_decision(ledger_path, monkeypatch):
    from market_agent.agent_execution_loop import ExecutionLoopMixin

    monkeypatch.setenv("LLM_DAILY_BUDGET_USD", "0.01")
    budget_ledger.record_spend(budget_ledger.SpendEntry(cost_usd=0.02, model="gpt-5.4", tenant="live"))
    seen = []

    class Agent(ExecutionLoopMixin):
        active_query_interval_seconds = 300.0
        next_active_query_due_at = 0.0

        def query_new_playbook(self, *args, **kwargs):
            seen.append(args)

    agent = Agent()
    before = time.time()
    agent._run_playbook_decision("active_periodic_refresh", None)
    assert seen == [] and agent._last_playbook_query_outcome == "skipped"
    assert agent.next_active_query_due_at >= before + 299
    # Under budget the decision runs inside one request scope.
    monkeypatch.setenv("LLM_DAILY_BUDGET_USD", "10")
    scopes = []

    class Agent2(Agent):
        def query_new_playbook(self, *args, **kwargs):
            scopes.append(budget_ledger.current_request())

    Agent2()._run_playbook_decision("active_periodic_refresh", None)
    assert scopes and scopes[0] is not None and scopes[0].tenant == "live"
    assert budget_ledger.current_request() is None


# --------------------------------------------------------------------------- governed path


def _usage(input_tokens=1_000, output_tokens=100):
    from market_agent.openai_usage import UsageTokens

    return UsageTokens(input_tokens=input_tokens, output_tokens=output_tokens)


def test_workflow_budget_ledger_without_a_shared_ledger_is_unchanged():
    from market_agent.workflow_budget import WorkflowBudgetLedger
    from market_agent.workflow_contracts import WorkflowMode

    ledger = WorkflowBudgetLedger(WorkflowMode.ACTIVE)
    reservation = ledger.reserve(node_name="fundamental", model="gpt-5.6-terra", band="short", usage=_usage())
    ledger.settle(reservation, _usage(output_tokens=50))
    assert ledger.snapshot().exhausted is False


def test_workflow_budget_ledger_records_to_and_obeys_the_shared_ledger(ledger_path, monkeypatch, _clean_budget_env):
    from market_agent.workflow_budget import BudgetExceededError, WorkflowBudgetLedger
    from market_agent.workflow_contracts import WorkflowMode

    monkeypatch.setenv("LLM_TENANT_DAILY_BUDGETS", "alice=0.004")
    ledger = WorkflowBudgetLedger(WorkflowMode.ACTIVE, tenant="alice", trace_id="t-gov")
    reservation = ledger.reserve(node_name="fundamental", model="gpt-5.6-terra", band="short",
                                 usage=_usage(input_tokens=1_000, output_tokens=200))
    settlement = ledger.settle(reservation, _usage(input_tokens=1_000, output_tokens=200))
    assert settlement.charged_cost == Decimal("0.0044")
    rows = budget_ledger.SqliteSpendLedger(ledger_path).entries(trace_id="t-gov")
    assert len(rows) == 1 and rows[0]["path"] == "governed" and rows[0]["tenant"] == "alice"
    assert rows[0]["cost_usd"] == pytest.approx(0.0044) and rows[0]["agent"] == "fundamental"
    assert ledger.snapshot().exhausted is True  # the harness degrades to no-trade
    with pytest.raises(BudgetExceededError, match="tenant budget exhausted"):
        ledger.reserve(node_name="fundamental", model="gpt-5.6-terra", band="short", usage=_usage())
    assert _metric(_clean_budget_env, "llm_budget_exhausted_total", scope="tenant") == 1
    # The tenant bound by the backend request applies when none is passed.
    with budget_ledger.tenant_scope("bob"):
        other = WorkflowBudgetLedger(WorkflowMode.ACTIVE)
        other.reserve(node_name="fundamental", model="gpt-5.6-terra", band="short", usage=_usage())


def test_budgeted_model_client_refuses_and_records(ledger_path, monkeypatch):
    from market_agent.evaluation.node_fakes import usage_for
    from market_agent.workflow_agent_contracts import ModelTier
    from market_agent.workflow_agent_driver import ModelRequest, ModelResponse
    from market_agent.workflow_retry_policy import RetryPolicy

    class Inner:
        calls = 0

        def invoke(self, request):
            Inner.calls += 1
            return ModelResponse(content="{}", usage=usage_for(request))

    request = ModelRequest(trace_id="t-client", model_tier=ModelTier.TERRA, messages=(("system", "s"), ("user", "{}")),
                           temperature=0.0, output_schema_id="workflow.technical.v1", output_schema_digest="d",
                           output_schema_json="{}", deadline_epoch=time.time() + 60, attempt=1, cost_limit_usd=0.05)
    monkeypatch.setenv("LLM_DAILY_BUDGET_USD", "100")
    client = budget_ledger.BudgetedModelClient(Inner(), tenant="alice")
    client.invoke(request)
    rows = budget_ledger.SqliteSpendLedger(ledger_path).entries(trace_id="t-client")
    assert len(rows) == 1 and rows[0]["path"] == "governed" and rows[0]["agent"] == "workflow.technical.v1"
    monkeypatch.setenv("LLM_DAILY_BUDGET_USD", "0.0000001")
    with pytest.raises(budget_ledger.BudgetExhaustedError) as refused:
        client.invoke(request)
    assert Inner.calls == 1 and refused.value.scope == "daily"
    # The agent driver treats the refusal as terminal (no retry): the run ends without a trade.
    assert RetryPolicy.is_retryable(refused.value) is False
    wrapped = budget_ledger.wrap_governed_model_client(Inner())
    assert isinstance(wrapped, budget_ledger.BudgetedModelClient)


def test_single_price_lookup_covers_live_and_governed_models():
    from market_agent.openai_usage import UsageTokens, estimate_workflow_usage_cost
    from market_agent.tool_calling import _response_cost_usd

    assert budget_ledger.estimate_cost_usd("gpt-5.4", {"input_tokens": 1_000_000}) == pytest.approx(1.25)
    governed = budget_ledger.estimate_cost_usd("gpt-5.6-luna", {"input_tokens": 1_000, "output_tokens": 100})
    assert governed == pytest.approx(float(estimate_workflow_usage_cost(
        "gpt-5.6-luna", "short", UsageTokens(input_tokens=1_000, output_tokens=100))))
    assert budget_ledger.estimate_cost_usd("no-such-model", {"input_tokens": 10}) == 0.0
    assert _response_cost_usd("gpt-5.4", _usage_response(1000, 200)) == pytest.approx(0.00325)


# --------------------------------------------------------------------------- reconciliation


def _seed_matching_ledger(path: Path) -> budget_ledger.SqliteSpendLedger:
    ledger = budget_ledger.SqliteSpendLedger(path)
    day1 = 1795737600 + 3600  # 2026-11-27
    day2 = 1795824000 + 3600  # 2026-11-28
    for cost, model, at in ((0.70, "gpt-5.4", day1), (0.50, "gpt-5.4", day1 + 60), (0.12, "gpt-5.4-mini", day1),
                            (2.00, "gpt-5.4", day2)):
        ledger.record(budget_ledger.SpendEntry(cost_usd=cost, model=model, recorded_at=at, input_tokens=10,
                                               output_tokens=5))
    return ledger


@pytest.mark.parametrize("sample", ["openai_costs_sample.json", "openai_costs_sample.csv"])
def test_reconcile_sample_exports_match_the_ledger(tmp_path, sample, capsys):
    from market_agent.ops.cost.__main__ import main
    from market_agent.ops.cost.invoice import parse_invoice

    assert "SAMPLE" in (SAMPLES / sample).read_text(encoding="utf-8")
    lines = parse_invoice(SAMPLES / sample)
    assert {line.model for line in lines} == {"gpt-5.4", "gpt-5.4-mini"}
    _seed_matching_ledger(tmp_path / "ledger.sqlite3")
    code = main(["reconcile", "--invoice", str(SAMPLES / sample), "--ledger-db", str(tmp_path / "ledger.sqlite3"),
                 "--format", "json"])
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["ok"] is True
    assert report["ledger_total_usd"] == pytest.approx(3.32) and report["invoice_total_usd"] == pytest.approx(3.32)
    assert (report["from_day"], report["to_day"]) == ("2026-11-27", "2026-11-28")


def test_reconcile_reports_discrepancies_and_exits_1(tmp_path, capsys):
    from market_agent.ops.cost.__main__ import main

    ledger = _seed_matching_ledger(tmp_path / "ledger.sqlite3")
    ledger.record(budget_ledger.SpendEntry(cost_usd=0.30, model="gpt-5.4", recorded_at=1795824000 + 7200))
    ledger.record(budget_ledger.SpendEntry(cost_usd=0.50, model="gpt-5.6-terra", recorded_at=1795824000 + 7200))
    ledger.record(budget_ledger.SpendEntry(cost_usd=9.0, model="gpt-5.4", recorded_at=1795910400 + 60))  # outside
    code = main(["reconcile", "--invoice", str(SAMPLES / "openai_costs_sample.json"), "--ledger-db",
                 str(tmp_path / "ledger.sqlite3")])
    out = capsys.readouterr().out
    assert code == 1 and "MISMATCH" in out
    code = main(["reconcile", "--invoice", str(SAMPLES / "openai_costs_sample.json"), "--ledger-db",
                 str(tmp_path / "ledger.sqlite3"), "--format", "json"])
    report = json.loads(capsys.readouterr().out)
    statuses = {(row["day"], row["model"]): row["status"] for row in report["rows"]}
    assert statuses[("2026-11-28", "gpt-5.4")] == "mismatch"
    assert statuses[("2026-11-28", "gpt-5.6-terra")] == "missing_in_invoice"
    assert statuses[("2026-11-27", "gpt-5.4")] == "ok" and "2026-11-29" not in {row["day"] for row in report["rows"]}
    # A wide tolerance accepts the 15% mismatch but not the unbilled model.
    code = main(["reconcile", "--invoice", str(SAMPLES / "openai_costs_sample.csv"), "--ledger-db",
                 str(tmp_path / "ledger.sqlite3"), "--tolerance-pct", "20", "--format", "json"])
    report = json.loads(capsys.readouterr().out)
    assert code == 1 and report["discrepancies"] == 1


def test_reconcile_missing_in_ledger_tokens_only_usage_and_bad_input(tmp_path, capsys):
    from market_agent.ops.cost.__main__ import main
    from market_agent.ops.cost.invoice import InvoiceFormatError, parse_invoice
    from market_agent.ops.cost.reconcile import reconcile

    usage_page = {"object": "page", "data": [{"object": "bucket", "start_time": 1795737600, "end_time": 1795824000,
                                              "results": [{"object": "organization.usage.completions.result",
                                                           "model": "gpt-5.4-2026-03-05", "input_tokens": 100,
                                                           "output_tokens": 50, "num_model_requests": 2}]}]}
    lines = parse_invoice(_write(tmp_path / "usage.json", json.dumps(usage_page)))
    ledger_rows = [{"day": "2026-11-27", "model": "gpt-5.4", "cost_usd": 1.0, "input_tokens": 100,
                    "output_tokens": 50, "calls": 2}]
    result = reconcile(ledger_rows, lines)
    # A tokens-only export cannot verify dollars: not ok unless accepted explicitly.
    assert not result.ok and result.rows[0]["status"] == "unverifiable" and not result.discrepancies
    assert result.rows[0]["invoice_input_tokens"] == 100 and result.rows[0]["invoice_usd"] is None
    assert reconcile(ledger_rows, lines, allow_unverifiable=True).ok
    result = reconcile([], parse_invoice(SAMPLES / "openai_costs_sample.csv"))
    assert {row["status"] for row in result.rows} == {"missing_in_ledger"}
    with pytest.raises(InvoiceFormatError):
        parse_invoice(_write(tmp_path / "eur.csv", "date,model,cost,currency\n2026-11-27,gpt-5.4,1,eur\n"))
    budget_ledger.SqliteSpendLedger(tmp_path / "empty.sqlite3")
    assert main(["reconcile", "--invoice", str(_write(tmp_path / "bad.json", "{}")),
                 "--ledger-db", str(tmp_path / "empty.sqlite3")]) == 2
    assert main(["reconcile", "--invoice", str(SAMPLES / "openai_costs_sample.csv")]) == 2  # no ledger configured
    capsys.readouterr()


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_status_cli(ledger_path, monkeypatch, capsys):
    from market_agent.ops.cost.__main__ import main

    monkeypatch.setenv("LLM_DAILY_BUDGET_USD", "2")
    budget_ledger.record_spend(budget_ledger.SpendEntry(cost_usd=0.5, model="gpt-5.4", tenant="live"))
    assert main(["status"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["ledger"] is True and status["spent"]["today"] == pytest.approx(0.5)
    assert status["verdict"]["allowed"] is True and status["verdict"]["remaining"]["daily"] == pytest.approx(1.5)


# --------------------------------------------------------------------------- alert rules


def test_budget_alert_rules_reference_exported_metrics_and_runbooks(_clean_budget_env):
    import re

    yaml = pytest.importorskip("yaml")
    rules = yaml.safe_load((ROOT / "ops/alerts/budget.rules.yml").read_text(encoding="utf-8"))
    tests = yaml.safe_load((ROOT / "ops/alerts/budget.rules.test.yml").read_text(encoding="utf-8"))
    exported = {line.split(" ")[2] for line in _clean_budget_env.render().splitlines() if line.startswith("# TYPE ")}
    alerts = [rule for group in rules["groups"] for rule in group["rules"]]
    assert {rule["alert"] for rule in alerts} == {"ModelBudgetAbove80Percent", "ModelBudgetHardStop",
                                                  "ModelRequestBudgetRefusals", "ModelBudgetLedgerDegraded"}
    for rule in alerts:
        assert rule["labels"]["severity"] in {"warning", "critical"}
        assert (ROOT / rule["annotations"]["runbook_url"]).is_file()
        names = set(re.findall(r"\b(llm_[a-z_]+)\b", rule["expr"]))
        assert names and names <= exported, (rule["alert"], names - exported)
    tested = {case["alertname"] for test in tests["tests"] for case in test["alert_rule_test"]}
    assert tested == {rule["alert"] for rule in alerts}
    assert tests["rule_files"] == ["budget.rules.yml"]
