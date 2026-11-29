"""Convergence bridge (blueprint 3.5): shadow worker, decision-source switch, canary scaling, report."""

from __future__ import annotations

import ast
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from market_agent import convergence
from market_agent.agent_execution_loop import ExecutionLoopMixin
from market_agent.convergence import decisions
from market_agent.convergence.bridge import ShadowBridge
from market_agent.convergence.config import ConvergenceConfigError, ShadowSettings, resolve_decision_source
from market_agent.convergence.governed import GovernedDecisionEngine
from market_agent.convergence.report import build_report, parse_since, render_text
from market_agent.convergence.request_builder import LiveContext, build_workflow_request
from market_agent.convergence.store import ComparisonStore, record_due_outcomes
from market_agent.execution.order_journal import KINDS, OrderJournal
from market_agent.execution.risk_guard import PreTradeGuard, RiskLimits
from market_agent.models import EntryPlan, StrategyDecision
from market_agent.playbook import GenericPlaybook
from market_agent.security import policy as policy_mod
from market_agent.workflow_contracts import Action, DecisionDraft, KnowledgeStatus, TerminalMode, WorkflowResult

REPO = Path(__file__).resolve().parents[2]


def long_result(request, *, entry=100.0, stop=95.0, execute_now=True):
    draft = DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
                          execute_now=execute_now, entry_price=entry, stop_price=stop, decision_confidence=0.75,
                          selected_setup="breakout")
    return WorkflowResult(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None,
                          workflow_id=request.workflow_id, trace_id=request.trace_id,
                          terminal_mode=TerminalMode.PLAYBOOK, final_action=Action.LONG, playbook_payload=draft)


def no_trade_result(request):
    return WorkflowResult(knowledge_status=KnowledgeStatus.INSUFFICIENT, uncertainty_reason="technical evidence missing",
                          workflow_id=request.workflow_id, trace_id=request.trace_id,
                          terminal_mode=TerminalMode.NO_TRADE, final_action=Action.NO_TRADE)


def legacy_long(entry=101.0, stop=96.0):
    return GenericPlaybook(
        display_answer="long", current_bias="long", trigger_confidence=0.7, selected_symbol="BTC",
        entry_plan=EntryPlan(execute_now=True, action_decision=StrategyDecision("long", 0.0, entry, stop, 0.0, 0.0, 0),
                             scenario=None),
    )


class RecordingExecutor:
    """Fails the test on any order method."""

    def __init__(self):
        self.calls = []
        self.risk_guard = None

    def __getattr__(self, name):
        def call(*args, **kwargs):
            self.calls.append(name)
            raise AssertionError(f"shadow placed an order via {name}")
        return call


class Loop(ExecutionLoopMixin):
    def __init__(self):
        self.engine = SimpleNamespace(last_call_debug={"usage_cost": {"estimated_total_cost_usd": 0.02}})
        self.executor = RecordingExecutor()
        self.symbol = "BTC"
        self.max_planned_loss_ratio = 0.01


def settings(tmp_path, **overrides):
    values = dict(queue_size=4, run_timeout_seconds=5.0, daily_budget_usd=10.0, max_runs_per_hour=100,
                  runner_failure_threshold=3, runner_cooldown_seconds=60.0, store_path=str(tmp_path / "shadow.sqlite3"))
    values.update(overrides)
    return ShadowSettings(**values)


def live_context(**overrides):
    values = dict(trace_id="trace-1", reason="active_periodic_refresh", symbol="BTC",
                  trigger_event={"source": "x", "item_id": "1", "title": "CPI hot", "_private": "drop"},
                  recent_events=[{"source": "x", "item_id": str(i)} for i in range(80)],
                  trade_symbol_context={"execution_symbol": "BTC", "display_name": "BTC", "current_price": 100.0},
                  legacy_playbook=legacy_long(), captured_at=time.time())
    values.update(overrides)
    return LiveContext(**values)


# ---- request builder -------------------------------------------------------


def test_request_built_from_live_context_is_valid_and_stamped():
    fetched_at = time.time() - 30.0
    context = live_context(context_fetched_at=fetched_at)
    request = build_workflow_request(context, workflow_id="shadow-abc")
    assert request.trace_id == "trace-1" and request.active_symbol == "BTC"
    assert "_private" not in request.trigger_event
    assert len(request.recent_events) == 50
    # Stamped with the time the data was fetched, not the capture/decision time (review M1).
    assert request.trade_symbol_context["observed_at"] == datetime.fromtimestamp(fetched_at, tz=timezone.utc).isoformat()
    assert request.trade_symbol_context["symbol_position"] == {"side": "flat", "size": 0.0}


def test_request_without_a_fetch_time_stays_untimestamped():
    request = build_workflow_request(live_context(), workflow_id="shadow-abc")
    assert "observed_at" not in request.trade_symbol_context


def test_existing_snapshot_timestamp_is_kept():
    stale = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    request = build_workflow_request(live_context(trade_symbol_context={"current_price": 1.0, "observed_at": stale}),
                                     workflow_id="w")
    assert request.trade_symbol_context["observed_at"] == stale


# ---- shadow never trades ---------------------------------------------------


def test_shadow_never_places_an_order_and_journals_both_sides(tmp_path):
    journal = OrderJournal(tmp_path / "orders.jsonl")
    bridge = ShadowBridge(long_result, settings=settings(tmp_path), journal=journal).start()
    loop = Loop()
    loop._install_decision_source("shadow", shadow_bridge=bridge)
    loop._shadow_trace_id = "trace-shadow"
    loop._shadow_capture(reason="active_periodic_refresh", trigger_event={"source": "s", "item_id": "1"},
                         recent_events=[], event_tape=[], trade_symbol_context={"execution_symbol": "BTC",
                                                                                 "current_price": 100.0},
                         user_query="q", symbol="BTC", has_live_position=False)
    loop._shadow_legacy_playbook = legacy_long()
    loop._submit_shadow_decision("success", 1234.0)
    assert bridge.drain(5.0)
    bridge.stop()
    assert loop.executor.calls == []
    assert loop.engine is not None and not isinstance(loop.engine, GovernedDecisionEngine)
    entries = list(journal.iter_entries())
    assert [entry["kind"] for entry in entries] == ["legacy_decision", "shadow_intent"]
    assert {entry["trace_id"] for entry in entries} == {"trace-shadow"}
    intent = entries[1]["payload"]
    assert intent["executed"] is False and intent["intent"]["action"] == "long" and len(intent["intent_id"]) == 64
    row = bridge.store.rows()[0]
    assert row["action_agreement"] == 1 and row["direction_agreement"] == 1
    assert row["entry_delta"] == pytest.approx((100.0 - 101.0) / 101.0)
    assert row["legacy_latency_ms"] == 1234.0 and row["legacy_cost_usd"] == 0.02
    assert row["mark_at_decision"] == 100.0


def test_bridge_module_has_no_path_to_an_executor():
    for name in ("bridge.py", "request_builder.py", "store.py", "runner.py", "decisions.py", "report.py"):
        tree = ast.parse((REPO / "market_agent" / "convergence" / name).read_text(encoding="utf-8"))
        imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)} | {
            alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        assert not any(module and ("exchange" in module or "risk_guard" in module) for module in imported), name


def test_default_decision_source_is_legacy_and_starts_nothing(monkeypatch):
    monkeypatch.delenv("DECISION_SOURCE", raising=False)
    loop = Loop()
    handle = convergence.start_for_agent(loop)
    assert handle.config.source == "legacy" and handle.bridge is None
    assert getattr(loop, "_shadow_bridge", None) is None
    loop._shadow_capture(reason="r")  # no bridge: nothing captured, nothing submitted
    assert getattr(loop, "_shadow_live_context", None) is None


# ---- the worker cannot block the main loop ----------------------------------


def test_shadow_worker_cannot_block_the_main_loop(tmp_path):
    release = threading.Event()

    def hanging_runner(request):
        release.wait(30)
        return no_trade_result(request)

    bridge = ShadowBridge(hanging_runner, settings=settings(tmp_path, queue_size=2, run_timeout_seconds=0.2),
                          journal=OrderJournal(tmp_path / "orders.jsonl")).start()
    loop = Loop()
    loop._install_decision_source("shadow", shadow_bridge=bridge)
    durations = []
    for index in range(40):
        loop._shadow_capture(reason="active_periodic_refresh", trade_symbol_context={"execution_symbol": "BTC"},
                             symbol="BTC")
        started = time.perf_counter()
        loop._submit_shadow_decision("success", 10.0)
        durations.append(time.perf_counter() - started)
    assert max(durations) < 0.05, "submit must never wait for the governed workflow"
    assert bridge.stats["dropped_queue_full"] > 0
    time.sleep(0.5)  # past the run timeout: the hung run is abandoned, the worker moves on
    release.set()
    assert bridge.drain(10.0)
    bridge.stop()
    statuses = {row["governed_status"] for row in bridge.store.rows()}
    assert statuses <= {"timeout", "completed", "runner_breaker_open"} and "timeout" in statuses


def test_submit_never_raises_even_with_a_broken_bridge():
    loop = Loop()
    loop._shadow_bridge = SimpleNamespace(submit=lambda context: (_ for _ in ()).throw(RuntimeError("boom")))
    loop._shadow_capture(reason="r", symbol="BTC")
    loop._submit_shadow_decision("success", 1.0)  # must not raise


def test_shadow_budget_and_runner_breaker(tmp_path):
    calls = []

    def failing(request):
        calls.append(request.workflow_id)
        raise ConnectionError("redis down")

    bridge = ShadowBridge(failing, settings=settings(tmp_path, runner_failure_threshold=2),
                          journal=OrderJournal(tmp_path / "orders.jsonl"))
    statuses = [bridge.process(live_context(trace_id=f"t{i}"))["status"] for i in range(4)]
    assert statuses == ["error", "error", "runner_breaker_open", "runner_breaker_open"] and len(calls) == 2
    capped = ShadowBridge(long_result, settings=settings(tmp_path, max_runs_per_hour=1,
                                                         store_path=str(tmp_path / "capped.sqlite3")),
                          journal=OrderJournal(tmp_path / "orders2.jsonl"))
    assert [capped.process(live_context())["status"] for _ in range(2)] == ["completed", "hourly_run_limit"]


# ---- decision-source switch ---------------------------------------------------


class FakePolicy:
    def __init__(self, data, preset="live"):
        self.data = data
        self.preset = preset
        self.hash = "f" * 64


STRICT = {"DECISION_SOURCE": "governed", "MARKET_AGENT_ENVIRONMENT": "production"}
RELAXED = {"DECISION_SOURCE": "governed", "MARKET_AGENT_ENVIRONMENT": "test"}


def test_governed_refuses_to_start_in_strict_mode_without_the_policy_section():
    with pytest.raises(ConvergenceConfigError, match="no convergence section"):
        resolve_decision_source(STRICT, policy=FakePolicy({"risk": {}}))


def test_governed_refused_in_strict_mode_with_every_preset_as_shipped():
    for preset in policy_mod.PRESETS:
        data = policy_mod.build_policy_data(preset)
        assert "convergence" not in data, f"{preset} must not ship a convergence section"
        with pytest.raises(ConvergenceConfigError):
            resolve_decision_source(STRICT, policy=FakePolicy(data, preset))


@pytest.mark.parametrize("section", [
    {"decision_source": "shadow", "canary_fraction": 0.1},
    {"decision_source": "governed", "canary_fraction": 0.0},
    {"decision_source": "governed", "canary_fraction": 1.5},
    {"decision_source": "governed"},
])
def test_governed_needs_decision_source_governed_and_a_fraction_in_range(section):
    with pytest.raises(ConvergenceConfigError):
        resolve_decision_source(STRICT, policy=FakePolicy({"convergence": section}))


def test_governed_falls_back_to_shadow_in_relaxed_mode_without_the_section():
    config = resolve_decision_source(RELAXED, policy=FakePolicy({}))
    assert config.source == "shadow" and config.requested == "governed"


def test_governed_allowed_with_a_released_section():
    env = {**STRICT, "MARKET_AGENT_HARNESS_HOST_FACTORY": "deployment.host:create_bindings"}
    config = resolve_decision_source(env, policy=FakePolicy({"convergence": {"decision_source": "governed",
                                                                             "canary_fraction": 0.05}}))
    assert config.source == "governed" and config.canary_fraction == 0.05


def test_governed_refuses_to_start_in_strict_mode_without_harness_bindings():
    section = FakePolicy({"convergence": {"decision_source": "governed", "canary_fraction": 0.05}})
    with pytest.raises(ConvergenceConfigError, match="MARKET_AGENT_HARNESS_HOST_FACTORY"):
        resolve_decision_source(STRICT, policy=section)
    relaxed = resolve_decision_source(RELAXED, policy=section)
    assert relaxed.source == "shadow" and "HARNESS" in relaxed.note


def test_unknown_decision_source_is_refused():
    with pytest.raises(ConvergenceConfigError):
        resolve_decision_source({"DECISION_SOURCE": "both"})


def test_trader_main_exits_before_starting_when_governed_is_refused(uma, monkeypatch):
    monkeypatch.setenv("DECISION_SOURCE", "governed")
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.setattr(uma, "validate_live_runtime_config", lambda: SimpleNamespace(summary=lambda: "ok"))
    monkeypatch.setattr(uma, "SingleInstanceLock", None)  # must not be reached
    monkeypatch.setattr("sys.argv", ["unified_market_agent.py"])
    with pytest.raises(SystemExit) as info:
        uma.main()
    assert info.value.code == 2


def test_convergence_section_is_optional_in_the_schema_and_validates():
    schema = policy_mod.load_schema()
    assert "convergence" in schema["properties"] and "convergence" not in schema["required"]
    data = policy_mod.build_policy_data("shadow")
    with_section = {**data, "convergence": {"decision_source": "governed", "canary_fraction": 0.05}}
    assert policy_mod.validate(with_section, schema) == []
    assert policy_mod.validate({**data, "convergence": {"decision_source": "yes", "canary_fraction": 2}}, schema)
    assert policy_mod.policy_hash("shadow", with_section) != policy_mod.policy_hash("shadow", data)


# ---- canary scaling --------------------------------------------------------


def test_canary_fraction_scales_the_guard_limits():
    limits = RiskLimits(max_leverage=5, max_position_notional_to_equity=3.0, max_order_notional_usd=1000.0,
                        max_position_notional_usd=0.0, daily_loss_limit_ratio=0.03, max_drawdown_ratio=0.10,
                        max_planned_loss_ratio=0.01)
    scaled = limits.scaled_for_canary(0.1)
    assert scaled.max_leverage == 1
    assert scaled.max_position_notional_to_equity == pytest.approx(0.3)
    assert scaled.max_order_notional_usd == pytest.approx(100.0)
    assert scaled.max_position_notional_usd == 0.0  # disabled stays disabled
    # Loss limits are account-wide and measured on account equity: never scaled (review M2).
    assert scaled.daily_loss_limit_ratio == limits.daily_loss_limit_ratio
    assert scaled.max_drawdown_ratio == limits.max_drawdown_ratio
    assert scaled.max_planned_loss_ratio == pytest.approx(0.001)
    assert scaled.max_risk_orders_per_minute == 1  # 6 * 0.1, floored at 1
    for bad in (0.0, -0.1, 1.01):
        with pytest.raises(ValueError):
            limits.scaled_for_canary(bad)


def test_governed_guard_rejects_what_the_full_limits_allow(tmp_path):
    full = RiskLimits(halt_path=str(tmp_path / "h.json"), state_path=str(tmp_path / "s.json"),
                      max_position_notional_to_equity=3.0, max_leverage=5)
    canary = PreTradeGuard(full.scaled_for_canary(0.1))
    order = dict(symbol="BTC", order_notional_usd=5_000.0, resulting_position_notional_usd=5_000.0, leverage=1,
                 account_equity_usd=10_000.0)
    assert PreTradeGuard(full).check_risk_increase(**order).allowed
    assert canary.check_risk_increase(**order).code == "position_to_equity_limit"


def test_install_governed_swaps_engine_and_guard_and_shrinks_sizing():
    loop = Loop()
    guard = PreTradeGuard(RiskLimits(max_planned_loss_ratio=0.01).scaled_for_canary(0.05))
    engine = GovernedDecisionEngine(loop.engine, long_result, canary_fraction=0.05)
    loop._install_decision_source("governed", governed_engine=engine, governed_guard=guard)
    assert loop.engine is engine and loop.executor.risk_guard is guard
    assert loop.max_planned_loss_ratio == pytest.approx(0.0005)
    assert getattr(loop, "_shadow_bridge", None) is None


def test_governed_engine_fails_safe():
    runner_calls = []

    def runner(request):
        runner_calls.append(request)
        return long_result(request)

    engine = GovernedDecisionEngine(SimpleNamespace(), runner, canary_fraction=0.1)
    fresh = {"execution_symbol": "BTC", "display_name": "BTC", "current_price": 100.0,
             "observed_at": datetime.now(timezone.utc).isoformat()}
    playbook, _ = engine.get_playbook("q", [], "active_periodic_refresh", None, [], fresh, "BTC")
    # A direct (non-Harness) run is never executable (review H1): no kernel, gate or receipt.
    assert playbook.entry_plan.execute_now is False and engine.active_intent is None
    assert engine.last_call_debug["governed_outcome"] == "harness_bypassed" and len(runner_calls) == 1
    stale = {**fresh, "observed_at": (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()}
    playbook, _ = engine.get_playbook("q", [], "active_periodic_refresh", None, [], stale, "BTC")
    assert playbook.entry_plan.action_decision.action == "no_trade" and len(runner_calls) == 1
    untimestamped = {"execution_symbol": "BTC", "display_name": "BTC", "current_price": 100.0}
    playbook, _ = engine.get_playbook("q", [], "active_periodic_refresh", None, [], untimestamped, "BTC")
    assert playbook.entry_plan.action_decision.action == "no_trade" and len(runner_calls) == 1
    broken = GovernedDecisionEngine(SimpleNamespace(), lambda request: 1 / 0, canary_fraction=0.1)
    playbook, _ = broken.get_playbook("q", [], "active_periodic_refresh", None, [], fresh, "BTC")
    assert playbook.entry_plan.action_decision.action == "no_trade"
    deferred = GovernedDecisionEngine(SimpleNamespace(), lambda request: no_trade_result(request), canary_fraction=0.1)
    playbook, _ = deferred.get_playbook("q", [], "passive_event_trigger", None, [], fresh, "BTC")
    assert playbook.entry_plan.execute_now is False


def test_journal_accepts_the_new_kinds(tmp_path):
    assert {"shadow_intent", "legacy_decision"} <= KINDS
    journal = OrderJournal(tmp_path / "j.jsonl")
    journal.append("shadow_intent", {"executed": False}, trace_id="t")
    journal.append("legacy_decision", {"decision": {}}, trace_id="t")
    assert journal.verify(require_hmac=False).ok


# ---- outcomes and report -------------------------------------------------------


def test_outcomes_and_report(tmp_path, capsys):
    store = ComparisonStore(tmp_path / "shadow.sqlite3")
    base = 1_800_000_000.0
    legacy = decisions.legacy_decision_from_playbook(legacy_long(entry=100.0, stop=95.0), symbol="BTC")
    governed_long = {"action": "long", "entry_price": 100.0, "stop_price": 98.0, "confidence": 0.8,
                     "execute_now": True, "symbol": "BTC", "no_trade_reason": ""}
    governed_none = decisions.empty_decision("technical evidence missing", symbol="BTC")
    for index, governed in enumerate([governed_long, governed_none]):
        store.record(workflow_id=f"w{index}", trace_id=f"t{index}", reason="active", symbol="BTC",
                     decision_source="shadow", governed_status="completed", legacy=legacy, governed=governed,
                     comparison=decisions.compare(legacy, governed), legacy_latency_ms=1000.0,
                     governed_latency_ms=4000.0, legacy_cost_usd=0.01, governed_cost_usd=0.03,
                     mark_at_decision=100.0, created_at=base)
    assert record_due_outcomes(store, lambda symbol: 105.0, now=base + 3600 + 10)["recorded"] == 2
    record_due_outcomes(store, lambda symbol: 97.0, now=base + 4 * 3600 + 10)
    record_due_outcomes(store, lambda symbol: 110.0, now=base + 24 * 3600 + 10)
    report = build_report(store.rows())
    assert report["agreement_rate"] == 0.5
    assert report["would_have_traded"] == {"legacy": 2, "governed": 1, "both": 1}
    assert report["governed_no_trade_reasons"] == {"technical evidence missing": 1}
    governed_r = report["outcomes_r"]["governed"]
    assert governed_r["1h"]["mean_r"] == pytest.approx(2.5)  # (105-100)/(100-98)
    assert governed_r["4h"]["mean_r"] == -1.0 and governed_r["24h"]["mean_r"] == -1.0  # stopped at 97 <= 98
    legacy_r = report["outcomes_r"]["legacy"]
    assert legacy_r["4h"]["mean_r"] == pytest.approx(-0.6) and legacy_r["24h"]["mean_r"] == pytest.approx(2.0)
    text = render_text(report)
    assert "action agreement rate: 50.0%" in text and "technical evidence missing" in text
    store.close()
    from market_agent.convergence.__main__ import main

    assert main(["report", "--since", "30000d", "--store", str(tmp_path / "shadow.sqlite3")]) == 0
    assert "would have traded: legacy=2 governed=1 both=1" in capsys.readouterr().out
    assert main(["report", "--json", "--store", str(tmp_path / "shadow.sqlite3")]) == 0
    assert json.loads(capsys.readouterr().out)["decisions"] == 2


def test_run_playbook_decision_hands_each_decision_to_the_shadow_under_the_event_trace():
    submitted = []
    loop = Loop()
    loop._install_decision_source("shadow", shadow_bridge=SimpleNamespace(submit=submitted.append))

    def query_new_playbook(reason, event, recent_events=None, prefetched_passive_event_judge=None):
        loop._shadow_capture(reason=reason, trigger_event=event, recent_events=recent_events, event_tape=[],
                             trade_symbol_context={"execution_symbol": "BTC", "current_price": 100.0},
                             user_query="q", symbol="BTC", has_live_position=False)
        loop._shadow_legacy_playbook = legacy_long()
        if reason == "boom":
            raise RuntimeError("model down")

    loop.query_new_playbook = query_new_playbook
    event = {"source": "s", "item_id": "1", "trace_id": "evt-trace-1"}
    loop._run_playbook_decision("passive_event_trigger", event, recent_events=[event])
    with pytest.raises(RuntimeError):
        loop._run_playbook_decision("boom", None)
    assert [context.reason for context in submitted] == ["passive_event_trigger", "boom"]
    assert submitted[0].trace_id == "evt-trace-1" and submitted[0].symbol == "BTC"
    assert submitted[0].legacy_playbook is not None and submitted[1].legacy_outcome == "failure"
    assert loop.executor.calls == []


def test_late_outcome_marks_are_recorded_as_missed(tmp_path):
    store = ComparisonStore(tmp_path / "s.sqlite3")
    legacy = decisions.empty_decision("x")
    store.record(workflow_id="w", trace_id="t", reason="r", symbol="BTC", decision_source="shadow",
                 governed_status="completed", legacy=legacy, governed=legacy, comparison=decisions.compare(legacy, legacy),
                 legacy_latency_ms=None, governed_latency_ms=None, legacy_cost_usd=None, governed_cost_usd=None,
                 mark_at_decision=10.0, created_at=0.0)
    counts = record_due_outcomes(store, lambda symbol: 11.0, now=30 * 3600.0)
    assert counts["missed"] == 3 and store.rows()[0]["mark_1h"] is None


def test_parse_since():
    assert parse_since("2h", now=10_000.0) == 10_000.0 - 7200
    assert parse_since("2026-01-01") == datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp()
    assert parse_since(None) is None
