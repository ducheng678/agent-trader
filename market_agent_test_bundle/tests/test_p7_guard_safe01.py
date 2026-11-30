"""P7 / SAFE-01: the new pre-trade guard limits in the policy, the event time on the origin,
the release sign-off placeholders, and a seeded randomized property test that no
generated input yields an allowed order above any cap.

Boundary tests (at, just below and just above each limit) are in
test_exit_gate_boundaries.py.
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import shutil
import sys
from pathlib import Path

import pytest

from market_agent.execution.risk_guard import (
    UNSIGNED_PREFIX,
    OrderInputs,
    PreTradeGuard,
    RiskLimits,
    bound_order_inputs,
    is_unsigned,
    unsigned_release_problem,
)
from market_agent.risk_engine import origin_trace
from market_agent.security import policy as policy_mod
from market_agent.security.policy import PolicyError

ROOT = Path(__file__).resolve().parents[2]
NEW_LIMITS = ("max_total_notional_usd", "max_total_notional_to_equity", "max_entry_deviation_from_mark",
              "max_mark_age_seconds", "max_event_age_seconds", "max_planned_loss_to_equity")


def _load_script(name: str):
    path = ROOT / "scripts" / "security" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"p7_script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ---- policy -------------------------------------------------------------------


def test_presets_carry_conservative_safe01_values():
    risk = {preset: policy_mod.build_policy_data(preset)["risk"] for preset in policy_mod.PRESETS}
    for preset in ("testnet", "shadow", "live"):
        values = risk[preset]
        assert values["max_order_notional_usd"] == 500
        assert values["max_position_notional_usd"] == 1000
        assert values["max_total_notional_usd"] == 2000
        assert sorted(values["symbol_allowlist"]) == ["BTC", "ETH", "SOL"]
        assert values["max_total_notional_to_equity"] == 3.0
        assert values["max_entry_deviation_from_mark"] == 0.02
        assert values["max_mark_age_seconds"] == 10
        assert values["max_event_age_seconds"] == 600
        assert values["max_planned_loss_to_equity"] == 0.015
    # dev (local runs and the test suite, never live) switches the fact-based checks off.
    assert all(risk["dev"][name] == 0 for name in NEW_LIMITS)


def test_every_preset_hash_is_released_and_validates():
    for preset in policy_mod.PRESETS:
        assert policy_mod.load_policy(preset, require_release=True).released
    assert not policy_mod.release_problems(policy_mod.load_releases())


def test_new_limits_reach_risk_limits_and_dev_overrides(monkeypatch):
    env = {"TRADING_HALT_PATH": "runtime/halt-test.json", "SECURITY_POLICY_PRESET": "dev",
           "MARKET_AGENT_ENVIRONMENT": "test",
           "RISK_MAX_TOTAL_NOTIONAL_USD": "1500", "RISK_MAX_TOTAL_NOTIONAL_TO_EQUITY": "2.5",
           "RISK_MAX_ENTRY_DEVIATION_FROM_MARK": "0.01", "RISK_MAX_MARK_AGE_SECONDS": "5",
           "RISK_MAX_EVENT_AGE_SECONDS": "120", "RISK_MAX_PLANNED_LOSS_TO_EQUITY": "0.005"}
    limits = RiskLimits.from_env(env)
    assert (limits.max_total_notional_usd, limits.max_total_notional_to_equity, limits.max_entry_deviation_from_mark,
            limits.max_mark_age_seconds, limits.max_event_age_seconds, limits.max_planned_loss_to_equity) == (
        1500.0, 2.5, 0.01, 5.0, 120.0, 0.005)


@pytest.mark.parametrize("name", ["RISK_MAX_TOTAL_NOTIONAL_USD", "RISK_MAX_MARK_AGE_SECONDS"])
def test_new_overrides_are_refused_outside_dev(name):
    env = {"TRADING_HALT_PATH": "runtime/halt-test.json", "SECURITY_POLICY_PRESET": "shadow",
           "MARKET_AGENT_ENVIRONMENT": "test", name: "1"}
    with pytest.raises(PolicyError, match=name):
        RiskLimits.from_env(env)


def test_schema_rejects_out_of_range_values(tmp_path):
    target = tmp_path / "security" / "policy"
    shutil.copytree(policy_mod.DEFAULT_POLICY_DIR, target)
    base = (target / "base.yaml").read_text(encoding="utf-8")
    (target / "base.yaml").write_text(base.replace("max_entry_deviation_from_mark: 0.02",
                                                   "max_entry_deviation_from_mark: 0.9"), encoding="utf-8")
    with pytest.raises(PolicyError, match="max_entry_deviation_from_mark"):
        policy_mod.build_policy_data("live", target)


def test_canary_scales_the_exposure_caps_not_the_ages():
    limits = RiskLimits(max_total_notional_usd=2_000.0, max_total_notional_to_equity=3.0,
                        max_planned_loss_to_equity=0.015, max_entry_deviation_from_mark=0.02,
                        max_mark_age_seconds=10.0, max_event_age_seconds=600.0)
    canary = limits.scaled_for_canary(0.1)
    assert canary.max_total_notional_usd == pytest.approx(200.0)
    assert canary.max_total_notional_to_equity == pytest.approx(0.3)
    assert canary.max_planned_loss_to_equity == pytest.approx(0.0015)
    assert (canary.max_entry_deviation_from_mark, canary.max_mark_age_seconds, canary.max_event_age_seconds) == (
        0.02, 10.0, 600.0)


def test_policy_diff_labels_a_new_cap_tighter_and_a_disabled_one_neutral():
    diff = _load_script("policy_diff")
    schema = {"type": "number", "x-looser": "higher", "x-zero-disables": True}
    assert diff.classify(None, 10, schema) == [("tighter", "new cap")]
    assert diff.classify(None, 0, schema)[0][0] == "neutral"
    assert diff.classify(None, 10, {"type": "number"}) == [("looser", "added")]


# ---- release sign-off placeholders ---------------------------------------------


def test_live_and_testnet_releases_wait_for_a_person():
    releases = policy_mod.load_releases()
    for preset in ("testnet", "live"):
        digest = policy_mod.load_policy(preset, require_release=True).hash
        problem = unsigned_release_problem(preset, digest)
        assert "not signed" in problem and "author" in problem
        entry = [item for item in releases if item["preset"] == preset and item["hash"] == digest][0]
        assert is_unsigned(entry["author"])
        # review7 H1 (funding_hedge section) is a loosening: it waits for a second approver too.
        assert entry["direction"] in {"tighter", "looser"}
        if entry["direction"] == "looser":
            assert is_unsigned(entry["second_approver"])
    live = policy_mod.load_policy("live", require_release=True).hash
    assert "second_approver" in unsigned_release_problem("live", live)
    for preset in ("dev", "shadow"):
        assert unsigned_release_problem(preset, policy_mod.load_policy(preset, require_release=True).hash) == ""


def _signed_copy(tmp_path, monkeypatch):
    target = tmp_path / "security" / "policy"
    shutil.copytree(policy_mod.DEFAULT_POLICY_DIR, target)
    document = json.loads((target / "releases.json").read_text(encoding="utf-8"))
    for item in document["releases"]:
        for name in ("author", "second_approver"):
            if is_unsigned(item.get(name)):
                item[name] = {"author": "Owner Name", "second_approver": "Reviewer Name"}[name]
    (target / "releases.json").write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(policy_mod, "DEFAULT_POLICY_DIR", target)
    return target


@pytest.mark.parametrize("preset", ["testnet", "live"])
def test_strict_process_refuses_unsigned_limits_until_signed(preset, tmp_path, monkeypatch):
    env = {"TRADING_HALT_PATH": "runtime/halt-test.json", "SECURITY_POLICY_PRESET": preset,
           "ENABLE_LIVE_TRADING": "true"}
    with pytest.raises(PolicyError, match="not signed"):
        PreTradeGuard.from_env(env)
    _signed_copy(tmp_path, monkeypatch)
    assert PreTradeGuard.from_env(env).limits.policy_preset == preset


def test_relaxed_testnet_only_warns_and_live_always_refuses(caplog):
    relaxed = {"TRADING_HALT_PATH": "runtime/halt-test.json", "MARKET_AGENT_ENVIRONMENT": "test"}
    assert RiskLimits.from_env({**relaxed, "SECURITY_POLICY_PRESET": "testnet"}).policy_preset == "testnet"
    assert "not signed" in caplog.text
    with pytest.raises(PolicyError, match="not signed"):
        RiskLimits.from_env({**relaxed, "SECURITY_POLICY_PRESET": "live"})


def test_unsigned_placeholder_is_never_a_config_switch_approval():
    from market_agent.backend import config_version as cv

    releases = [
        {"preset": "live", "hash": "a" * 64, "direction": "tighter", "author": f"{UNSIGNED_PREFIX} owner",
         "second_approver": f"{UNSIGNED_PREFIX} reviewer"},
        {"preset": "live", "hash": "b" * 64, "direction": "looser", "author": "x",
         "second_approver": f"{UNSIGNED_PREFIX} reviewer"},
        {"preset": "live", "hash": "c" * 64, "direction": "looser", "author": "x", "second_approver": "y"},
    ]
    assert not cv.approved_policy_release("live", "a" * 64, releases, loosens=False)
    assert not cv.approved_policy_release("live", "a" * 64, releases)
    assert not cv.approved_policy_release("live", "b" * 64, releases)
    assert cv.approved_policy_release("live", "c" * 64, releases)


def test_new_caps_count_as_loosened_when_a_config_switch_disables_them():
    from market_agent.backend import config_version as cv

    current = {name: 1.0 for name in NEW_LIMITS}
    for name in NEW_LIMITS:
        assert name in cv.loosened_risk_fields(current, {**current, name: 0})
        assert name in cv.loosened_risk_fields(current, {**current, name: 2.0})
        assert cv.loosened_risk_fields(current, {**current, name: 0.5}) == []


# ---- event time on the origin --------------------------------------------------


@pytest.mark.parametrize("event, expected", [
    ({"published_at": "2027-01-15T08:00:00Z"}, 1_800_000_000.0),
    ({"published_at": "October 2026", "seen_at": "2027-01-15T08:00:00+00:00"}, 1_800_000_000.0),
    ({"raw": {"published_at": "2027-01-15T08:00:00Z"}}, 1_800_000_000.0),
    ({"timestamp": 1_800_000_000_000}, 1_800_000_000.0),
    ({"timestamp": "1800000000"}, 1_800_000_000.0),
    ({"title": "no time"}, None),
    ({"published_at": "garbage", "seen_at": ""}, None),
    ("not a dict", None),
])
def test_event_time_of(event, expected):
    assert origin_trace.event_time_of(event) == expected


def test_bound_event_rides_with_the_origin_trace():
    class Plan:
        pass

    plan = Plan()
    from market_agent.ops import structured_logging

    with structured_logging.bind_trace_id("trace-1"), origin_trace.bind_event({"published_at": "2027-01-15T08:00:00Z"}):
        origin = origin_trace.current_origin_event()
        assert origin is not None and origin.triggered and origin.event_time == 1_800_000_000.0
        origin_trace.stamp_origin_trace(plan)
    assert origin_trace.current_origin_event() is None
    assert origin_trace.origin_event_time_of(plan) == 1_800_000_000.0
    # A later plan step carries the time for the record, not as a new event-triggered decision.
    with origin_trace.bound_origin_trace(plan) as trace_id:
        assert trace_id == "trace-1"
        later = origin_trace.current_origin_event()
        assert later is not None and later.triggered is False and later.event_time == 1_800_000_000.0


def test_no_event_binds_nothing():
    with origin_trace.bind_event(None):
        assert origin_trace.current_origin_event() is None
    with origin_trace.bind_event({"title": "undated"}):
        origin = origin_trace.current_origin_event()
        assert origin is not None and origin.triggered and origin.event_time is None


def test_order_context_nests_and_ignores_malformed_levels():
    with origin_trace.bound_order_context(intent_id="i", stop_price=99.0):
        with origin_trace.bound_order_context(stop_price=0.0, entry_price="abc", leg=2):
            context = origin_trace.current_order_context()
            assert (context.intent_id, context.stop_price, context.entry_price, context.leg) == ("i", 99.0, None, 2)
    assert origin_trace.current_order_context() == origin_trace.OrderContext()


def test_decision_pipeline_binds_the_event_time():
    import inspect

    from market_agent.execution_loop import decision_pipeline

    source = inspect.getsource(decision_pipeline.DecisionPipelineMixin._run_playbook_decision)
    assert "origin_trace.bind_event(event)" in source


def test_strategy_decision_stop_reaches_the_guard(uma, tmp_path):
    from types import SimpleNamespace

    from market_agent.models import StrategyDecision

    class Reader:
        def get_position_snapshot(self, symbol):
            return {"symbol": "BTC", "size": 0.0, "notional_usd": 0.0, "account_equity_usd": 10_000.0}

        def get_mid_price(self, symbol):
            return 100.0

        def get_sz_decimals(self, symbol):
            return 3

        def get_market_spec(self, symbol):
            return {"max_leverage": 40, "only_isolated": False}

    executor = uma.HyperliquidExecutor(Reader(), "BTC")
    executor.risk_guard = PreTradeGuard(
        RiskLimits(halt_path=str(tmp_path / "h.json"), state_path=str(tmp_path / "s.json"),
                   max_planned_loss_to_equity=0.015),
        strict=lambda: True,
    )
    executor.enabled = False
    executor._exchange = SimpleNamespace()
    with_stop = executor.execute(StrategyDecision("long", 1_000.0, 100.0, 99.0, 0.0, 0.0, 2))
    assert with_stop["risk_guard"]["allowed"] is True
    without = executor.execute(StrategyDecision("long", 1_000.0, 100.0, 0.0, 0.0, 0.0, 2))
    assert without["risk_guard"]["code"] == "stop_required"


# ---- property: no generated input yields an allowed order above any cap --------


def _maybe(rng, value):
    return value if rng.random() < 0.95 else rng.choice([None, float("nan"), float("inf"), -1.0, 0.0, "x"])


def test_no_generated_input_yields_an_allowed_order_above_any_cap(tmp_path):
    rng = random.Random(20261129)
    now = 1_800_000_000.0
    allowed = 0
    for index in range(5_000):
        limits = RiskLimits(
            halt_path=str(tmp_path / f"halt-{index}.json"),
            state_path=str(tmp_path / f"state-{index}.json"),
            max_leverage=rng.choice([0, 1, 5, 20]),
            max_position_notional_to_equity=rng.choice([0.0, 1.0, 3.0]),
            max_order_notional_usd=rng.choice([0.0, 100.0, 500.0]),
            max_position_notional_usd=rng.choice([0.0, 1_000.0]),
            daily_loss_limit_ratio=0.0,
            max_drawdown_ratio=0.0,
            max_risk_orders_per_minute=0,
            max_total_notional_usd=rng.choice([0.0, 2_000.0]),
            max_total_notional_to_equity=rng.choice([0.0, 3.0]),
            max_entry_deviation_from_mark=rng.choice([0.0, 0.02]),
            max_mark_age_seconds=rng.choice([0.0, 10.0]),
            max_event_age_seconds=rng.choice([0.0, 600.0]),
            max_planned_loss_to_equity=rng.choice([0.0, 0.015]),
        )
        strict = rng.random() < 0.5
        guard = PreTradeGuard(limits, clock=lambda: now, strict=lambda: strict)
        equity = _maybe(rng, rng.uniform(1.0, 20_000.0))
        order = _maybe(rng, rng.uniform(0.0, 3_000.0))
        position = _maybe(rng, (order if isinstance(order, float) and math.isfinite(order) else 0.0)
                          + rng.uniform(0.0, 3_000.0))
        leverage = rng.choice([0, 1, 3, 5, 10, 40])
        base_price = rng.uniform(50.0, 150.0)
        # Values cluster around each limit so both sides of it are generated.
        mark = _maybe(rng, base_price)
        entry = _maybe(rng, base_price * (1.0 + rng.uniform(-0.03, 0.03)))
        side = rng.choice(["long", "long", "short", "short", "", "buy"])
        stop = _maybe(rng, base_price * (1.0 + rng.uniform(-0.05, 0.05)))
        inputs = OrderInputs(
            side=side, entry_price=entry, mark_price=mark,
            mark_read_at=_maybe(rng, now - rng.uniform(-8.0, 15.0)),
            total_notional_usd=_maybe(rng, rng.uniform(0.0, 4_000.0)),
            stop_price=stop, hedge=rng.random() < 0.1,
            event_triggered=rng.random() < 0.5, event_time=_maybe(rng, now - rng.uniform(-90.0, 900.0)),
        )
        with bound_order_inputs(inputs):
            try:
                decision = guard.check_risk_increase(symbol="BTC", order_notional_usd=order,
                                                     resulting_position_notional_usd=position, leverage=leverage,
                                                     account_equity_usd=equity)
            except (TypeError, ValueError):
                continue  # an unparseable argument raises before anything is allowed
        if not decision.allowed:
            continue
        allowed += 1
        assert decision.outcome == "allow"
        assert isinstance(equity, float) and math.isfinite(equity) and equity > 0
        assert order is None or (isinstance(order, float) and math.isfinite(order))
        notional = max(0.0, order or 0.0)
        assert position is None or (isinstance(position, float) and math.isfinite(position))
        held = max(notional, position or 0.0)  # an absent resulting position is this order alone
        if limits.max_leverage:
            assert leverage <= limits.max_leverage
        if limits.max_order_notional_usd:
            assert notional <= limits.max_order_notional_usd
        if limits.max_position_notional_usd:
            assert held <= limits.max_position_notional_usd
        if limits.max_position_notional_to_equity:
            assert held <= equity * limits.max_position_notional_to_equity
        if limits.max_total_notional_usd or limits.max_total_notional_to_equity:
            total = inputs.total_notional_usd
            assert isinstance(total, float) and math.isfinite(total) and total >= 0
            total = max(total, held)
            if limits.max_total_notional_usd:
                assert total <= limits.max_total_notional_usd
            if limits.max_total_notional_to_equity:
                assert total <= equity * limits.max_total_notional_to_equity
        if limits.max_entry_deviation_from_mark or limits.max_mark_age_seconds:
            assert isinstance(mark, float) and math.isfinite(mark) and mark > 0
        if limits.max_entry_deviation_from_mark:
            assert isinstance(entry, float) and abs(entry - mark) / mark <= limits.max_entry_deviation_from_mark
        if limits.max_mark_age_seconds:
            assert isinstance(inputs.mark_read_at, float) and now - inputs.mark_read_at <= limits.max_mark_age_seconds
        if limits.max_event_age_seconds and inputs.event_triggered:
            assert isinstance(inputs.event_time, float) and now - inputs.event_time <= limits.max_event_age_seconds
        if limits.max_planned_loss_to_equity:
            has_stop = isinstance(stop, float) and math.isfinite(stop) and stop > 0
            if has_stop:
                price = entry if isinstance(entry, float) and math.isfinite(entry) and entry > 0 else mark
                assert side in {"long", "short"}
                assert (stop < price) if side == "long" else (stop > price)
                assert notional * abs(price - stop) / price <= equity * limits.max_planned_loss_to_equity * (1 + 1e-12)
            else:
                assert inputs.hedge or not strict
    assert allowed > 100, "the generator must reach allowed orders for the property to mean anything"
