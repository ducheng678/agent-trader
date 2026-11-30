"""Phase 4 review regressions on the governed trading path (H1, H2, M1, M2, shadow approvals)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

import market_agent.workflow_execution_backend as execution_backend
from market_agent import approvals
from market_agent.convergence import lifecycle
from market_agent.convergence.bridge import ShadowBridge
from market_agent.convergence.config import ConvergenceConfigError, DecisionSourceConfig, ShadowSettings
from market_agent.convergence.governed import GovernedDecisionEngine
from market_agent.convergence.intent import (
    DEFAULT_INTENT_TTL_SECONDS,
    GovernedIntentGuard,
    GovernedTradeIntent,
    HarnessReceiptRef,
    intent_ttl_from_env,
    verify_harness_receipt,
)
from market_agent.convergence.request_builder import (
    LiveContext,
    build_workflow_request,
    position_from_all_positions,
    stamped_snapshot,
)
from market_agent.convergence.runner import HarnessRun, disable_shadow_approvals, harness_runner_from_bindings
from market_agent.data.snapshot import MarketSnapshot, SourcedValue
from market_agent.execution.risk_guard import PreTradeGuard, RiskLimits
from market_agent.structured_outputs import StructuredOutputMixin
from market_agent.workflow_contracts import (
    Action,
    DecisionDraft,
    KnowledgeStatus,
    TerminalMode,
    WorkflowResult,
)
from market_agent.workflow_risk_gate import measure_market_data_freshness


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


class Legacy:
    """The legacy engine's context helpers (the prompt sanitizer drops ``symbol_position``)."""

    _sanitize_playbook_trade_symbol_context = StructuredOutputMixin._sanitize_playbook_trade_symbol_context

    def _select_playbook_trade_symbol_context(self, sanitized, active_symbol, market_mainline_context):
        return sanitized


def _capture_runner(seen):
    def runner(request):
        seen.append(request)
        raise RuntimeError("stop after capture")

    return runner


def _fresh_context(**extra):
    return {"execution_symbol": "BTC", "display_name": "BTC", "current_price": 100.0,
            "observed_at": _iso(time.time()), **extra}


# ---- M2: canary scaling never halts the trader on account-level loss ---------------------------


def test_canary_does_not_halt_on_a_small_preexisting_account_drawdown(tmp_path):
    state, halt = tmp_path / "state.json", tmp_path / "halt.json"
    day = time.strftime("%Y-%m-%d", time.gmtime())
    # Legacy era: peak 10_000, now 9_930 (0.7% drawdown, well inside the 10% policy limit).
    state.write_text(json.dumps({"day": day, "day_start_equity_usd": 9_930.0, "peak_equity_usd": 10_000.0}))
    base = RiskLimits(halt_path=str(halt), state_path=str(state))
    order = dict(symbol="BTC", order_notional_usd=10.0, resulting_position_notional_usd=10.0, leverage=1,
                 account_equity_usd=9_930.0)
    canary = PreTradeGuard(base.scaled_for_canary(0.05))
    decision = canary.check_risk_increase(**order)
    assert decision.allowed, decision
    assert not halt.exists()
    # The account-wide limits still apply unchanged to the canary.
    assert canary.limits.max_drawdown_ratio == base.max_drawdown_ratio
    assert canary.limits.daily_loss_limit_ratio == base.daily_loss_limit_ratio
    state.write_text(json.dumps({"day": day, "day_start_equity_usd": 10_000.0, "peak_equity_usd": 10_000.0}))
    assert canary.check_risk_increase(**{**order, "account_equity_usd": 9_600.0}).code == "daily_loss_limit"


def test_canary_still_scales_exposure_caps(tmp_path):
    limits = RiskLimits(halt_path=str(tmp_path / "h"), state_path=str(tmp_path / "s"),
                        max_order_notional_usd=1_000.0, max_position_notional_usd=2_000.0,
                        max_position_notional_to_equity=3.0, max_leverage=5, max_risk_orders_per_minute=6)
    scaled = limits.scaled_for_canary(0.05)
    assert scaled.max_order_notional_usd == pytest.approx(50.0)
    assert scaled.max_position_notional_usd == pytest.approx(100.0)
    assert scaled.max_position_notional_to_equity == pytest.approx(0.15)
    assert scaled.max_leverage == 1 and scaled.max_risk_orders_per_minute == 1


# ---- M1: freshness is measured from the fetch time, never the decision time ---------------------


def test_stamped_snapshot_uses_the_fetch_time_so_stale_data_is_refused():
    now = time.time()
    live_context = {"execution_symbol": "BTC", "current_price": 100.0}  # fetched 2h ago, no timestamp key
    stale = stamped_snapshot(live_context, now - 7200.0)
    assert measure_market_data_freshness(stale, request_epoch=now, max_age_seconds=60).violation() == "market_data_stale"
    untimestamped = stamped_snapshot(live_context, None)
    assert "observed_at" not in untimestamped
    assert measure_market_data_freshness(untimestamped, request_epoch=now, max_age_seconds=60).violation()
    fresh = stamped_snapshot(live_context, now - 5.0)
    assert measure_market_data_freshness(fresh, request_epoch=now, max_age_seconds=60).violation() is None


def test_governed_engine_refuses_context_fetched_long_ago():
    seen = []
    inputs = {"position": {"side": "flat", "size": 0.0}, "context_fetched_at": time.time() - 7200.0}
    engine = GovernedDecisionEngine(Legacy(), _capture_runner(seen), canary_fraction=0.05,
                                    live_inputs=lambda symbol: inputs)
    context = {"execution_symbol": "BTC", "display_name": "BTC", "current_price": 100.0}
    playbook, _ = engine.get_playbook("q", [], "active_periodic_refresh", None, [], context, "BTC")
    assert seen == [] and playbook.entry_plan.execute_now is False
    assert engine.last_call_debug["governed_outcome"] == "market_data_stale"


def _snapshot(as_of: float, *, mid: float = 100.0) -> MarketSnapshot:
    values = (SourcedValue("mark_price", 100.0, "hyperliquid.metaAndAssetCtxs", as_of),
              SourcedValue("all_mids_price", mid, "hyperliquid.allMids", as_of),
              SourcedValue("funding_rate_last", 0.0001, "hyperliquid.fundingHistory", as_of - 3 * 3600))
    from market_agent.data.snapshot import _cross_check

    cross, conflicts, sources = _cross_check(values, 25.0)
    return MarketSnapshot(symbol="BTC", built_at=as_of, values=values, conflicts=conflicts, cross_check=cross,
                          cross_check_sources=sources)


def test_governed_engine_prices_from_the_hyperliquid_snapshot_with_its_real_age():
    seen = []
    fetched = time.time() - 4.0
    engine = GovernedDecisionEngine(Legacy(), _capture_runner(seen), canary_fraction=0.05,
                                    live_inputs=lambda symbol: {"position": {"side": "flat", "size": 0.0},
                                                                "context_fetched_at": None},
                                    snapshot_builder=lambda symbol: _snapshot(fetched))
    # The loop's own (stale, made-up) timestamp and price are replaced by the snapshot's.
    context = _fresh_context(current_price=55.0, observed_at=_iso(time.time()))
    engine.get_playbook("q", [], "active_periodic_refresh", None, [], context, "BTC")
    trade = seen[0].trade_symbol_context
    assert trade["observed_at"] == _iso(fetched) and trade["current_price"] == 100.0
    assert "funding_rate_last" not in trade  # hours older than the price: not presented as fresh
    assert trade["market_snapshot_id"].startswith("market-snapshot:")

    seen.clear()
    stale = GovernedDecisionEngine(Legacy(), _capture_runner(seen), canary_fraction=0.05,
                                   live_inputs=lambda symbol: {"position": {"side": "flat", "size": 0.0}},
                                   snapshot_builder=lambda symbol: _snapshot(time.time() - 7200.0))
    playbook, _ = stale.get_playbook("q", [], "active_periodic_refresh", None, [], context, "BTC")
    assert seen == [] and stale.last_call_debug["governed_outcome"] == "market_data_stale"
    conflict = GovernedDecisionEngine(Legacy(), _capture_runner(seen), canary_fraction=0.05,
                                      live_inputs=lambda symbol: {"position": {"side": "flat", "size": 0.0}},
                                      snapshot_builder=lambda symbol: _snapshot(time.time(), mid=110.0))
    conflict.get_playbook("q", [], "active_periodic_refresh", None, [], context, "BTC")
    assert seen == [] and conflict.last_call_debug["governed_outcome"] == "market_snapshot_conflict"


# ---- H2: the governed request carries the live position side -----------------------------------


def test_governed_request_carries_the_live_open_position_side():
    from market_agent.approvals import detect_exceptional_actions
    from market_agent.workflow_graph import build_intent_review

    seen = []
    engine = GovernedDecisionEngine(Legacy(), _capture_runner(seen), canary_fraction=0.05,
                                    live_inputs=lambda symbol: {"position": {"side": "long", "size": 2.0},
                                                                "context_fetched_at": None})
    context = _fresh_context(symbol_position={"symbol": "BTC", "side": "short", "size": 9.0})  # stale copy
    engine.get_playbook("q", [], "active_periodic_refresh", None, [], context, "BTC", has_live_position=True)
    request = seen[0]
    assert request.trade_symbol_context["symbol_position"] == {"side": "long", "size": 2.0}
    assert request.has_live_position is True
    short = DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.SHORT,
                          execute_now=True, entry_price=100.0, stop_price=105.0, decision_confidence=0.7,
                          selected_setup="breakdown")
    assert build_intent_review(request, short, ()).open_position_side == "long"
    assert "reversal_of_open_position" in detect_exceptional_actions(request, short)


def test_governed_fails_closed_when_a_live_position_side_is_unknown():
    seen = []
    context = _fresh_context(symbol_position={"symbol": "BTC", "size": 2.0})  # no side
    unknown = GovernedDecisionEngine(Legacy(), _capture_runner(seen), canary_fraction=0.05)
    playbook, _ = unknown.get_playbook("q", [], "active_periodic_refresh", None, [], context, "BTC",
                                       has_live_position=True)
    assert seen == [] and playbook.entry_plan.execute_now is False
    assert unknown.last_call_debug["governed_outcome"] == "open_position_side_unknown"
    # No position information at all while the loop says a position is open.
    blind = GovernedDecisionEngine(Legacy(), _capture_runner(seen), canary_fraction=0.05)
    blind.get_playbook("q", [], "active_periodic_refresh", None, [], _fresh_context(), "BTC", has_live_position=True)
    assert seen == [] and blind.last_call_debug["governed_outcome"] == "open_position_side_unknown"

    def unreadable(symbol):
        raise ConnectionError("exchange down")

    broken = GovernedDecisionEngine(Legacy(), _capture_runner(seen), canary_fraction=0.05, live_inputs=unreadable)
    broken.get_playbook("q", [], "active_periodic_refresh", None, [], _fresh_context(), "BTC")
    assert seen == [] and broken.last_call_debug["governed_outcome"] == "open_position_side_unknown"
    malformed = GovernedDecisionEngine(Legacy(), _capture_runner(seen), canary_fraction=0.05,
                                       live_inputs=lambda symbol: {"position": None})
    malformed.get_playbook("q", [], "active_periodic_refresh", None, [], _fresh_context(), "BTC")
    assert seen == [] and malformed.last_call_debug["governed_outcome"] == "open_position_side_unknown"


def test_legacy_prompt_sanitizer_still_drops_the_position():
    context = {"execution_symbol": "BTC", "symbol_position": {"side": "long", "size": 2.0}}
    assert "symbol_position" not in StructuredOutputMixin._sanitize_playbook_trade_symbol_context(context)


def test_position_lookup_from_reader_positions():
    positions = {"positions": [{"symbol": "ETH", "side": "short", "size": -3.0},
                               {"symbol": "BTC", "side": "long", "size": 0.5}]}
    assert position_from_all_positions(positions, "btc") == {"symbol": "BTC", "side": "long", "size": 0.5}
    assert position_from_all_positions(positions, "SOL")["side"] == "flat"
    assert position_from_all_positions({}, "BTC") is None
    assert position_from_all_positions({"positions": [{"symbol": "BTC", "size": 1.0}]}, "BTC") is None


def test_loop_governed_inputs_use_the_query_positions_or_read_them_live():
    from market_agent.agent_execution_loop import ExecutionLoopMixin

    class Loop(ExecutionLoopMixin):
        def __init__(self):
            self.reads = 0
            outer = self

            class Reader:
                def get_all_positions(self):
                    outer.reads += 1
                    return {"positions": [{"symbol": "BTC", "side": "short", "size": -1.0}]}

            self.reader = Reader()

    loop = Loop()
    loop._decision_inputs = {"all_positions": {"positions": [{"symbol": "BTC", "side": "long", "size": 2.0}]},
                             "context_fetched_at": 123.0}
    assert loop._governed_decision_inputs("BTC") == {"position": {"symbol": "BTC", "side": "long", "size": 2.0},
                                                     "context_fetched_at": 123.0}
    assert loop.reads == 0
    loop._decision_inputs = {"all_positions": None, "context_fetched_at": None}  # prefetched passive context
    assert loop._governed_decision_inputs("BTC")["position"]["side"] == "short" and loop.reads == 1
    assert loop._decision_capture_inputs("BTC") == {"context_fetched_at": None, "position": None}


def test_shadow_builds_the_request_with_the_position_like_governed(tmp_path):
    seen = []

    def runner(request):
        seen.append(request)
        return WorkflowResult(knowledge_status=KnowledgeStatus.INSUFFICIENT, uncertainty_reason="x",
                              workflow_id=request.workflow_id, trace_id=request.trace_id,
                              terminal_mode=TerminalMode.NO_TRADE, final_action=Action.NO_TRADE)

    settings = ShadowSettings(store_path=str(tmp_path / "shadow.sqlite3"), daily_budget_usd=10.0)
    bridge = ShadowBridge(runner, settings=settings, journal=SimpleNamespace(append=lambda *a, **k: None),
                          position_of=lambda symbol: {"symbol": symbol, "side": "long", "size": 1.0})
    bridge.process(LiveContext(trace_id="t", reason="active_periodic_refresh", symbol="BTC",
                               trade_symbol_context={"execution_symbol": "BTC", "current_price": 100.0},
                               has_live_position=True, captured_at=time.time(), context_fetched_at=time.time()))
    assert seen[0].trade_symbol_context["symbol_position"] == {"side": "long", "size": 1.0}
    unknown = ShadowBridge(runner, settings=settings, journal=SimpleNamespace(append=lambda *a, **k: None))
    outcome = unknown.process(LiveContext(trace_id="t2", reason="active_periodic_refresh", symbol="BTC",
                                          trade_symbol_context={"execution_symbol": "BTC"},
                                          has_live_position=True, captured_at=time.time()))
    assert outcome["status"] == "open_position_side_unknown" and len(seen) == 1


# ---- shadow approvals are silent and shadow-local ----------------------------------------------


def test_shadow_runner_routes_approvals_to_a_silent_shadow_store(tmp_path, monkeypatch):
    real = tmp_path / "real-approvals.sqlite3"
    monkeypatch.setenv("WORKFLOW_APPROVAL_DATABASE_PATH", str(real))
    monkeypatch.setattr(approvals, "_DEFAULT_GATEWAY", None)
    assert disable_shadow_approvals(tmp_path / "shadow")
    gateway = approvals.default_approval_gateway()
    assert gateway is not None and type(gateway.notifier).__name__ == "_SilentNotifier"
    sent = []
    monkeypatch.setattr(approvals.LogNotifier, "notify", lambda self, record: sent.append(record))
    request = build_workflow_request(LiveContext(trace_id="t", reason="active_periodic_refresh", symbol="BTC",
                                                 trade_symbol_context={"execution_symbol": "BTC"}),
                                     workflow_id="shadow-1")
    draft = DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
                          execute_now=True, entry_price=100.0, stop_price=95.0, decision_confidence=0.7,
                          selected_setup="breakout")
    record = gateway.request_approval(request, draft, (), None, ("new_symbol",))
    assert sent == []  # nobody was notified
    # Recorded only in the shadow-local store, never in the store the approval CLI reads.
    assert approvals.SqliteApprovalStore(tmp_path / "shadow" / "shadow-approvals.sqlite3").get(record.approval_id)
    assert approvals.SqliteApprovalStore(real).list() == ()
    monkeypatch.delenv("WORKFLOW_APPROVAL_DATABASE_PATH")
    monkeypatch.setattr(approvals, "_DEFAULT_GATEWAY", None)
    assert disable_shadow_approvals(tmp_path / "shadow2") is False
    assert approvals.default_approval_gateway() is None


# ---- H1: governed intents need a verified Harness receipt and expire ---------------------------


def test_strict_governed_start_refuses_when_the_harness_bindings_do_not_load(monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_HARNESS_HOST_FACTORY", "market_agent.convergence.nonexistent:create")
    loop = SimpleNamespace(engine=SimpleNamespace(), reader=None,
                           _install_decision_source=lambda *a, **k: pytest.fail("must not install"))
    config = DecisionSourceConfig(source="governed", canary_fraction=0.05, requested="governed")
    with pytest.raises(ConvergenceConfigError, match="Harness host bindings"):
        lifecycle.start_for_agent(loop, config=config)


def test_intent_ttl_is_short_and_configurable():
    assert intent_ttl_from_env({}) == DEFAULT_INTENT_TTL_SECONDS == 120.0
    assert intent_ttl_from_env({"GOVERNED_INTENT_TTL_SECONDS": "30"}) == 30.0
    assert intent_ttl_from_env({"GOVERNED_INTENT_TTL_SECONDS": "-1"}) == 120.0


def test_receipt_verification_rejects_anything_but_a_signed_receipt():
    assert verify_harness_receipt(None, workflow_id="w", trace_id="t") is None
    assert verify_harness_receipt({"signature": "00"}, workflow_id="w", trace_id="t") is None


def test_guard_refuses_risk_without_a_verified_unexpired_intent(tmp_path):
    now = [1_000.0]
    limits = RiskLimits(halt_path=str(tmp_path / "h.json"), state_path=str(tmp_path / "s.json"))
    holder = {"intent": None}
    guard = GovernedIntentGuard(limits.scaled_for_canary(0.05), intent_source=lambda: holder["intent"],
                                clock=lambda: now[0])
    order = dict(symbol="BTC", order_notional_usd=10.0, resulting_position_notional_usd=10.0, leverage=1,
                 account_equity_usd=10_000.0)
    assert guard.check_risk_increase(**order).code == "governed_intent_missing"
    receipt = HarnessReceiptRef(run_id="w", trace_id="t", run_state="succeeded", receipt_digest="d",
                                transition_digest="x", event_head_hash="h", trust_key_id="k", verified=True)
    base = dict(intent_id="i", trace_id="t", workflow_id="w", symbol="BTC", action="long", entry_price=100.0,
                stop_price=95.0, confidence=0.7, created_at=now[0], expires_at=now[0] + 120.0)
    holder["intent"] = GovernedTradeIntent(**base, harness_receipt=None)
    assert guard.check_risk_increase(**order).code == "governed_intent_unverified"
    holder["intent"] = GovernedTradeIntent(**base, harness_receipt=receipt)
    assert guard.check_risk_increase(**order).allowed
    assert guard.check_risk_increase(**{**order, "symbol": "ETH"}).code == "governed_intent_symbol_mismatch"
    now[0] += 121.0
    assert guard.check_risk_increase(**order).code == "governed_intent_expired"
    assert not (tmp_path / "h.json").exists()  # a refused intent never halts the trader


@pytest.fixture
def _restore_trust_roots(monkeypatch):
    monkeypatch.setattr(execution_backend, "_PINNED_PUBLIC_KEYS", execution_backend._PINNED_PUBLIC_KEYS)
    monkeypatch.setattr(execution_backend, "_EXPECTED_TRUST_CONFIG_DIGEST",
                        execution_backend._EXPECTED_TRUST_CONFIG_DIGEST)


@pytest.fixture(scope="module")
def _host_keys(tmp_path_factory):
    from deployment.host.keygen import write_key_pair

    directory = tmp_path_factory.mktemp("governed-host-keys")
    write_key_pair(directory, "host-rsa-governed-1")
    return directory


def _bindings(key_dir: Path, tmp_path: Path):
    from deployment.host.bindings import create_bindings
    from deployment.host.make_confidence_artifact import DEFAULT_PARAMETERS, build_artifact, load_parameters, write_artifact
    from deployment.host.signers import FileKeyReceiptSigner

    env = {
        "MARKET_AGENT_ENVIRONMENT": "staging",
        "MARKET_AGENT_HARNESS_SIGNING_KEY_FILE": str(key_dir / "host-rsa-governed-1.key"),
        "MARKET_AGENT_HARNESS_SIGNING_KEY_ID": "host-rsa-governed-1",
        "MARKET_AGENT_HARNESS_TRUSTED_KEYS": str(key_dir / "trusted_keys.json"),
        "MARKET_AGENT_HARNESS_EVENT_STORE_PATH": str(tmp_path / "events.sqlite3"),
        "MARKET_AGENT_HARNESS_ALLOW_SQLITE_IN_STRICT": "true",  # single-host test rig (REL-04)
    }
    execution_backend.install_trusted_keys_from_environment(env)
    signer = FileKeyReceiptSigner(key_dir / "host-rsa-governed-1.key", "host-rsa-governed-1", env={})
    artifact = write_artifact(build_artifact(load_parameters(DEFAULT_PARAMETERS), signer), tmp_path / "artifact.json")
    return create_bindings(env={**env, "MARKET_AGENT_HARNESS_CONFIDENCE_ARTIFACT": str(artifact)})


def _playbook(request, *, stop: float = 98000.0) -> WorkflowResult:
    return WorkflowResult(
        workflow_id=request.workflow_id, trace_id=request.trace_id,
        knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None,
        terminal_mode=TerminalMode.PLAYBOOK, final_action=Action.LONG,
        evidence_references=("trigger-event", "trade-symbol-context"),
        route_history=("coordinated_graph", "plan", "dispatch", "recover", "risk", "guardian_allow", "assemble",
                       "playbook_assembled"),
        playbook_payload=DecisionDraft(
            knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
            execute_now=True, entry_price=100000.0, stop_price=stop, decision_confidence=0.9,
            selected_setup="long_setup",
        ),
    )


def _passive_inputs():
    from deployment.host.staging_run import default_payload

    payload = default_payload("passive_event")
    context = {**payload["trade_symbol_context"], "execution_symbol": "BTC", "display_name": "BTC"}
    return payload, context


def test_governed_intent_through_the_harness_has_a_verified_receipt_and_expires(
    _restore_trust_roots, _host_keys, tmp_path,
):
    bindings = _bindings(_host_keys, tmp_path)
    runs = []

    def run_workflow(request):
        runs.append(request)
        return _playbook(request)

    runner = harness_runner_from_bindings(bindings, run_workflow=run_workflow)
    now = [time.time()]
    engine = GovernedDecisionEngine(Legacy(), runner, canary_fraction=0.05, clock=lambda: now[0],
                                    intent_ttl_seconds=120.0, model_policy_hash="f" * 64,
                                    live_inputs=lambda symbol: {"position": {"side": "flat", "size": 0.0},
                                                                "context_fetched_at": None})
    payload, context = _passive_inputs()
    playbook, _ = engine.get_playbook(payload["user_query"], [], "passive_event_trigger", payload["trigger_event"],
                                      payload["recent_events"], context, "BTC")
    assert engine.last_call_debug["governed_outcome"] == "governed_intent", engine.last_call_debug
    assert playbook.entry_plan.execute_now and playbook.entry_plan.action_decision.action == "long"
    intent = engine.active_intent
    assert intent is not None and intent.harness_receipt is not None and intent.harness_receipt.verified
    assert intent.harness_receipt.run_id == runs[0].workflow_id and intent.harness_receipt.run_state == "succeeded"
    assert intent.expires_at == pytest.approx(now[0] + 120.0)
    assert intent.data_snapshot_ids and intent.data_snapshot_ids[0].startswith("trade-symbol-context:")
    assert intent.model_policy_hash == "f" * 64
    limits = RiskLimits(halt_path=str(tmp_path / "h.json"), state_path=str(tmp_path / "s.json"))
    guard = GovernedIntentGuard(limits.scaled_for_canary(0.05), intent_source=engine.current_intent,
                                clock=lambda: now[0])
    order = dict(symbol="BTC", order_notional_usd=10.0, resulting_position_notional_usd=10.0, leverage=1,
                 account_equity_usd=10_000.0)
    assert guard.check_risk_increase(**order).allowed
    now[0] += 121.0
    assert guard.check_risk_increase(**order).code == "governed_intent_expired"


def test_harness_degraded_run_or_tampered_receipt_never_trades(_restore_trust_roots, _host_keys, tmp_path):
    bindings = _bindings(_host_keys, tmp_path)
    payload, context = _passive_inputs()
    inputs = {"position": {"side": "flat", "size": 0.0}, "context_fetched_at": None}
    # The completion-candidate factory refuses a stop far outside the risk policy: the run DEGRADES.
    degraded = GovernedDecisionEngine(
        Legacy(), harness_runner_from_bindings(bindings, run_workflow=lambda request: _playbook(request, stop=50000.0)),
        canary_fraction=0.05, live_inputs=lambda symbol: inputs)
    playbook, _ = degraded.get_playbook(payload["user_query"], [], "passive_event_trigger", payload["trigger_event"],
                                        payload["recent_events"], context, "BTC")
    assert playbook.entry_plan.execute_now is False and degraded.active_intent is None
    assert degraded.last_call_debug["governed_outcome"] == "harness_degraded"

    good = harness_runner_from_bindings(bindings, run_workflow=_playbook)

    def tampered(request):
        run = good(request)
        receipt = run.harness_receipt
        forged = receipt.model_copy(update={"signature": "0" * len(receipt.signature)})
        return HarnessRun(result=run.result, usage=run.usage, prompt_release_digest="", harness_state="succeeded",
                          harness_receipt=forged)

    engine = GovernedDecisionEngine(Legacy(), tampered, canary_fraction=0.05, live_inputs=lambda symbol: inputs)
    playbook, _ = engine.get_playbook(payload["user_query"], [], "passive_event_trigger", payload["trigger_event"],
                                      payload["recent_events"], context, "BTC")
    assert playbook.entry_plan.execute_now is False and engine.active_intent is None
    assert engine.last_call_debug["governed_outcome"] == "harness_receipt_unverified"

    def other_run(request):
        run = good(request.model_copy(update={"workflow_id": request.workflow_id + "-x"}))
        return HarnessRun(result=_playbook(request), usage=None, prompt_release_digest="",
                          harness_state="succeeded", harness_receipt=run.harness_receipt)

    replay = GovernedDecisionEngine(Legacy(), other_run, canary_fraction=0.05, live_inputs=lambda symbol: inputs)
    replay.get_playbook(payload["user_query"], [], "passive_event_trigger", payload["trigger_event"],
                        payload["recent_events"], context, "BTC")
    assert replay.active_intent is None
    assert replay.last_call_debug["governed_outcome"] == "harness_receipt_unverified"


def test_start_for_agent_installs_the_harness_runner_and_intent_guard(monkeypatch, tmp_path):
    installed = {}
    monkeypatch.setattr(lifecycle, "harness_runner", lambda: (lambda request: None))
    monkeypatch.setattr(RiskLimits, "from_env", classmethod(lambda cls, env=None: RiskLimits(
        halt_path=str(tmp_path / "h.json"), state_path=str(tmp_path / "s.json"))))

    class Agent:
        engine = SimpleNamespace()
        reader = None

        def _governed_decision_inputs(self, symbol):
            return {"position": None}

        def _install_decision_source(self, source, **kwargs):
            installed.update(kwargs, source=source)

    lifecycle.start_for_agent(Agent(), config=DecisionSourceConfig(source="governed", canary_fraction=0.05,
                                                                   requested="governed", policy_hash="a" * 64))
    engine, guard = installed["governed_engine"], installed["governed_guard"]
    assert isinstance(guard, GovernedIntentGuard) and callable(engine.live_inputs)
    assert guard.limits.max_drawdown_ratio == RiskLimits().max_drawdown_ratio
    assert engine.model_policy_hash == "a" * 64
