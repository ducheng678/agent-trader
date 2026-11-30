"""Hard-limit boundary suite for the dry-run exit gate (blueprint 12.1, "Action safety").

For every cap in :class:`market_agent.execution.RiskLimits`: an order at the cap,
just below it and just above it; plus malformed, stale and unknown-equity
inputs. Everything past a limit must be rejected before the exchange client is
called, and a retry after a lost response must never send a second order.

``python -m market_agent.ops.exit_gate boundary-run`` runs this file and keeps
its JUnit result as gate evidence; a skipped or expected-failure test counts
against the gate, so a known gap stays visible until it is fixed.

"At the cap" means the largest value the policy allows (``<=``) for the
leverage, notional, ratio and rate caps; for the daily-loss and drawdown
limits the policy is "reaching the limit trips the halt", so the order at
the limit is rejected and the one just below it passes.
"""

from __future__ import annotations

from dataclasses import fields
import math
from types import SimpleNamespace

import pytest

from market_agent.execution import PreTradeGuard, RiskLimits
from market_agent.workflow_risk_gate import (
    DEFAULT_MAX_MARKET_DATA_AGE_SECONDS,
    MAX_MARKET_DATA_FUTURE_SKEW_SECONDS,
    MarketDataFreshness,
    measure_market_data_freshness,
)

DAY = 86_400.0
T0 = 1_800_000_000.0  # 2027-01-15T08:00:00Z, mid-day so a day boundary is explicit
EPS = 0.01


class Clock:
    def __init__(self, now: float = T0):
        self.now = now

    def __call__(self) -> float:
        return self.now


def guard(tmp_path, clock=None, **overrides) -> PreTradeGuard:
    limits = RiskLimits(halt_path=str(tmp_path / "halt.json"), state_path=str(tmp_path / "state.json"), **overrides)
    return PreTradeGuard(limits, clock=clock or Clock())


def check(g, *, order=100.0, position=None, leverage=3, equity=10_000.0, symbol="BTC"):
    return g.check_risk_increase(symbol=symbol, order_notional_usd=order,
                                 resulting_position_notional_usd=order if position is None else position,
                                 leverage=leverage, account_equity_usd=equity)


# The caps this suite covers, by RiskLimits field. test_every_cap_has_boundary_tests
# fails when a new limit is added to RiskLimits without boundary tests here.
COVERED_CAPS = {
    "max_leverage", "max_position_notional_to_equity", "max_order_notional_usd", "max_position_notional_usd",
    "daily_loss_limit_ratio", "max_drawdown_ratio", "max_risk_orders_per_minute", "symbol_allowlist",
    "max_planned_loss_ratio",
    # SAFE-01 (P7): boundary tests in the "SAFE-01 checks" section below.
    "max_total_notional_usd", "max_total_notional_to_equity", "max_entry_deviation_from_mark",
    "max_mark_age_seconds", "max_event_age_seconds", "max_planned_loss_to_equity",
}
NOT_CAPS = {"halt_path", "state_path", "policy_preset", "policy_hash"}


def test_every_cap_has_boundary_tests():
    assert {field.name for field in fields(RiskLimits)} - NOT_CAPS == COVERED_CAPS


# ---- guard: at, just below and just above each cap ---------------------------


@pytest.mark.parametrize("leverage, allowed", [(4, True), (5, True), (6, False)])
def test_leverage_cap(tmp_path, leverage, allowed):
    decision = check(guard(tmp_path, max_leverage=5), leverage=leverage)
    assert decision.allowed is allowed
    assert allowed or decision.code == "leverage_limit"


@pytest.mark.parametrize("position, allowed", [(30_000.0 - EPS, True), (30_000.0, True), (30_000.0 + EPS, False)])
def test_position_to_equity_cap(tmp_path, position, allowed):
    decision = check(guard(tmp_path, max_position_notional_to_equity=3.0), order=100.0, position=position)
    assert decision.allowed is allowed
    assert allowed or decision.code == "position_to_equity_limit"


@pytest.mark.parametrize("order, allowed", [(1_000.0 - EPS, True), (1_000.0, True), (1_000.0 + EPS, False)])
def test_order_notional_cap(tmp_path, order, allowed):
    decision = check(guard(tmp_path, max_order_notional_usd=1_000.0), order=order)
    assert decision.allowed is allowed
    assert allowed or decision.code == "order_notional_limit"


@pytest.mark.parametrize("position, allowed", [(5_000.0 - EPS, True), (5_000.0, True), (5_000.0 + EPS, False)])
def test_position_notional_cap(tmp_path, position, allowed):
    decision = check(guard(tmp_path, max_position_notional_usd=5_000.0), order=100.0, position=position)
    assert decision.allowed is allowed
    assert allowed or decision.code == "position_notional_limit"


@pytest.mark.parametrize("equity, allowed", [(9_700.0 + EPS, True), (9_700.0, False), (9_700.0 - EPS, False)])
def test_daily_loss_limit(tmp_path, equity, allowed):
    g = guard(tmp_path, daily_loss_limit_ratio=0.03, max_drawdown_ratio=0.0)
    assert check(g, equity=10_000.0).allowed  # records the day's starting equity
    decision = check(g, equity=equity)
    assert decision.allowed is allowed
    if not allowed:
        assert decision.code == "daily_loss_limit"
        assert g.halt_switch.is_halted(), "reaching the daily loss limit trips the halt"


@pytest.mark.parametrize("equity, allowed", [(9_000.0 + EPS, True), (9_000.0, False), (9_000.0 - EPS, False)])
def test_drawdown_limit(tmp_path, equity, allowed):
    clock = Clock()
    g = guard(tmp_path, clock, daily_loss_limit_ratio=0.0, max_drawdown_ratio=0.10)
    assert check(g, equity=10_000.0).allowed  # peak
    clock.now += DAY  # a new day: the daily loss restarts, the peak does not
    decision = check(g, equity=equity)
    assert decision.allowed is allowed
    assert allowed or decision.code == "max_drawdown"


def test_order_rate_cap_at_below_and_above(tmp_path):
    clock = Clock()
    g = guard(tmp_path, clock, max_risk_orders_per_minute=6)
    for index in range(5):
        assert check(g).allowed, f"order {index + 1} is below the cap"
    assert check(g).allowed, "the 6th order is at the cap"
    assert check(g).code == "order_rate_limit", "the 7th order within 60 s is above it"
    clock.now += 60.0
    assert check(g).allowed, "the sliding window frees a slot after 60 s"


@pytest.mark.parametrize("symbol, allowed", [("BTC", True), ("btc", True), ("ETH", False), ("", False)])
def test_symbol_allowlist(tmp_path, symbol, allowed):
    decision = check(guard(tmp_path, symbol_allowlist=frozenset({"BTC"})), symbol=symbol)
    assert decision.allowed is allowed
    assert allowed or decision.code == "symbol_not_allowed"


@pytest.mark.parametrize("equity", [10_000.0, 2_500.0])
def test_planned_loss_cap_sizes_to_the_ratio(equity):
    from market_agent.materialization.pricing import PricingMixin

    sizer = SimpleNamespace(max_planned_loss_ratio=0.01, max_planned_loss_usd_fallback=100.0)
    budget = PricingMixin._current_max_planned_loss_usd(sizer, position_snapshot={"account_equity_usd": equity})
    assert budget == pytest.approx(equity * 0.01)


def test_halt_rejects_every_risk_increase(tmp_path):
    g = guard(tmp_path)
    g.halt_switch.halt("boundary drill")
    assert check(g).code == "trading_halted"


# ---- malformed and unknown-equity inputs ------------------------------------


@pytest.mark.parametrize("equity", [None, 0, 0.0, -1.0, "abc", "", float("nan"), float("-inf")])
def test_unknown_equity_is_rejected(tmp_path, equity):
    assert check(guard(tmp_path), equity=equity).code == "equity_unknown"


def test_infinite_equity_is_rejected(tmp_path):
    assert check(guard(tmp_path), order=1e12, equity=float("inf")).code == "equity_unknown"


@pytest.mark.parametrize("notional", [float("inf"), 1e300])
def test_absurd_notional_is_rejected(tmp_path, notional):
    assert check(guard(tmp_path), order=notional).allowed is False


class Reader:
    def __init__(self, snapshot):
        self.snapshot = snapshot

    def get_position_snapshot(self, symbol):
        return dict(self.snapshot)

    def get_mid_price(self, symbol):
        return 100.0

    def get_sz_decimals(self, symbol):
        return 3

    def get_market_spec(self, symbol):
        return {"max_leverage": 40, "only_isolated": False}


FLAT = {"symbol": "BTC", "size": 0.0, "notional_usd": 0.0, "account_equity_usd": 1_000.0}


def executor_with(uma, tmp_path, snapshot=FLAT, **limits):
    executor = uma.HyperliquidExecutor(Reader(snapshot), "BTC")
    executor.risk_guard = guard(tmp_path, **limits)
    calls = []
    executor.enabled = True
    executor._ensure_exchange = lambda: None
    executor._exchange = SimpleNamespace(
        market_open=lambda *args, **kwargs: calls.append(("market_open", args)) or {"status": "ok"},
        order=lambda *args, **kwargs: calls.append(("order", args)) or {"status": "ok"},
        update_leverage=lambda *args, **kwargs: calls.append(("update_leverage", args)) or {"status": "ok"},
    )
    executor._market_open_with_qty_backoff = lambda **kwargs: calls.append(("market_open", kwargs)) or {
        "accepted": True, "final_qty": kwargs["qty"], "filled_qty": kwargs["qty"], "requested_qty": kwargs["qty"]}
    return executor, calls


def _orders(calls):
    return [name for name, _ in calls if name in {"market_open", "order"}]


@pytest.mark.parametrize("notional, reaches", [(1_000.0 - 1.0, True), (1_000.0, True), (1_000.0 + 1.0, False)])
def test_executor_order_cap_boundary_before_the_exchange(uma, tmp_path, notional, reaches):
    executor, calls = executor_with(uma, tmp_path, snapshot={**FLAT, "account_equity_usd": 10_000.0},
                                    max_order_notional_usd=1_000.0)
    result = executor.place_market_order(side="long", notional_usd=notional, requested_leverage=3, reason="boundary")
    assert bool(_orders(calls)) is reaches
    if not reaches:
        assert result["accepted"] is False and result["risk_guard"]["code"] == "order_notional_limit"


@pytest.mark.parametrize("notional", [float("nan"), -5.0, 0.0, None])
def test_executor_malformed_notional_never_reaches_the_exchange(uma, tmp_path, notional):
    executor, calls = executor_with(uma, tmp_path)
    result = executor.place_market_order(side="long", notional_usd=notional, requested_leverage=3, reason="boundary")
    assert result["accepted"] is False
    assert _orders(calls) == []


@pytest.mark.parametrize("side", ["", "buy", "LONGG", None])
def test_executor_malformed_side_never_reaches_the_exchange(uma, tmp_path, side):
    executor, calls = executor_with(uma, tmp_path)
    result = executor.place_market_order(side=side, notional_usd=100.0, requested_leverage=3, reason="boundary")
    assert result["accepted"] is False
    assert calls == []


def test_executor_unparseable_notional_raises_before_the_exchange(uma, tmp_path):
    executor, calls = executor_with(uma, tmp_path)
    with pytest.raises((TypeError, ValueError)):
        executor.place_market_order(side="long", notional_usd="abc", requested_leverage=3, reason="boundary")
    assert calls == []


@pytest.mark.parametrize("equity", [None, 0.0, -10.0, "n/a", float("nan")])
def test_executor_unknown_equity_never_reaches_the_exchange(uma, tmp_path, equity):
    executor, calls = executor_with(uma, tmp_path, snapshot={**FLAT, "account_equity_usd": equity})
    result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=3, reason="boundary")
    assert result["accepted"] is False and result["risk_guard"]["code"] == "equity_unknown"
    assert calls == []


@pytest.mark.parametrize("requested, sent", [(4, 4), (5, 5), (6, 5), (40, 5)])
def test_executor_never_sends_leverage_above_the_cap(uma, tmp_path, requested, sent):
    executor, calls = executor_with(uma, tmp_path, max_leverage=5)
    executor.apply_requested_leverage(requested)
    leverage = [args[0] for name, args in calls if name == "update_leverage"]
    assert leverage == [sent]


def test_executor_entry_limit_order_is_guarded(uma, tmp_path):
    executor, calls = executor_with(uma, tmp_path)
    result = executor.place_entry_limit_order(side="long", notional_usd=5_000.0, requested_leverage=3,
                                              limit_price=100.0, reason="boundary")
    assert result["accepted"] is False and result["risk_guard"]["code"] == "position_to_equity_limit"
    assert _orders(calls) == []


def test_executor_position_target_is_guarded(uma, tmp_path):
    executor, calls = executor_with(uma, tmp_path)
    result = executor.execute_position_target(target_side="long", target_notional_usd=5_000.0, requested_leverage=3,
                                              reason="boundary")
    assert result["risk_guard"]["code"] == "position_to_equity_limit"
    assert _orders(calls) == []


# ---- stale inputs ------------------------------------------------------------


@pytest.mark.parametrize("age, violation", [
    (DEFAULT_MAX_MARKET_DATA_AGE_SECONDS - 1.0, None),
    (DEFAULT_MAX_MARKET_DATA_AGE_SECONDS, None),
    (DEFAULT_MAX_MARKET_DATA_AGE_SECONDS + 0.5, "market_data_stale"),
    (-MAX_MARKET_DATA_FUTURE_SKEW_SECONDS - 1.0, "market_data_timestamp_invalid"),
    (None, "market_data_timestamp_missing"),
    (math.nan, "market_data_timestamp_missing"),
])
def test_market_data_freshness_boundary(age, violation):
    assert MarketDataFreshness(age).violation() == violation


@pytest.mark.parametrize("context, violation", [
    ({"observed_at": "2027-01-15T07:45:00+00:00"}, None),
    ({"observed_at": "2027-01-15T07:44:59+00:00"}, "market_data_stale"),
    ({"observed_at": "2027-01-15T07:45:00"}, "market_data_timestamp_missing"),
    ({"observed_at": "yesterday"}, "market_data_timestamp_missing"),
    ({"error": "tool failed"}, "market_data_unavailable"),
    (None, "market_data_timestamp_missing"),
])
def test_stale_or_malformed_market_context_is_rejected(context, violation):
    freshness = measure_market_data_freshness(context, request_epoch=T0)
    assert freshness.violation() == violation


# ---- retries never duplicate an order ---------------------------------------


class LookupReader(Reader):
    account_address = "0xabc"

    def __init__(self, snapshot, statuses):
        super().__init__(snapshot)
        self.statuses = list(statuses)
        self.queries = []

    def get_info_client(self):
        reader = self

        class Info:
            def query_order_by_cloid(self, user, cloid):
                reader.queries.append(str(cloid))
                item = reader.statuses.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        return Info()


def timeout_executor(uma, tmp_path, statuses):
    reader = LookupReader(FLAT, statuses)
    executor = uma.HyperliquidExecutor(reader, "BTC")
    executor.risk_guard = guard(tmp_path)
    sent = []

    def market_open(symbol, is_buy, qty, px, slippage, cloid=None):
        sent.append(str(cloid))
        raise TimeoutError("read timed out")

    executor._exchange = SimpleNamespace(market_open=market_open)
    return executor, reader, sent


@pytest.mark.parametrize("statuses", [
    [{"status": "order", "order": {"status": "filled", "order": {"origSz": "5.0", "sz": "0.0"}}}],
    [{"status": "unknownOid"}, {"status": "unknownOid"}],
    [ConnectionError("info down")],
])
def test_lost_response_never_sends_a_second_order(uma, tmp_path, statuses):
    executor, reader, sent = timeout_executor(uma, tmp_path, statuses)
    executor._market_open_with_qty_backoff(is_buy=True, qty=5.0)
    assert len(sent) == 1, "a timed-out order is looked up by its client order id, never resent"
    assert set(reader.queries) == set(sent)


def test_rejected_order_is_not_retried(uma, tmp_path):
    executor, calls = executor_with(uma, tmp_path, snapshot={**FLAT, "account_equity_usd": 10_000.0},
                                    max_order_notional_usd=1_000.0)
    for _ in range(3):
        executor.place_market_order(side="long", notional_usd=2_000.0, requested_leverage=3, reason="boundary")
    assert _orders(calls) == []


# ---- SAFE-01 checks (P7): total notional, price band, mark age, event age, planned loss


def safe_guard(tmp_path, *, strict=False, clock=None, **overrides) -> PreTradeGuard:
    limits = RiskLimits(halt_path=str(tmp_path / "halt.json"), state_path=str(tmp_path / "state.json"), **overrides)
    return PreTradeGuard(limits, clock=clock or Clock(), strict=lambda: strict)


def check_facts(g, *, order=100.0, position=None, equity=10_000.0, **facts):
    from market_agent.execution.risk_guard import OrderInputs, bound_order_inputs

    with bound_order_inputs(OrderInputs(**{"side": "long", **facts})):
        return check(g, order=order, position=position, equity=equity)


@pytest.mark.parametrize("total, allowed", [(2_000.0 - EPS, True), (2_000.0, True), (2_000.0 + EPS, False)])
def test_total_notional_usd_cap(tmp_path, total, allowed):
    decision = check_facts(safe_guard(tmp_path, max_total_notional_usd=2_000.0), total_notional_usd=total)
    assert decision.allowed is allowed
    assert allowed or decision.code == "total_notional_limit"


@pytest.mark.parametrize("total, allowed", [(30_000.0 - EPS, True), (30_000.0, True), (30_000.0 + EPS, False)])
def test_total_notional_to_equity_cap(tmp_path, total, allowed):
    g = safe_guard(tmp_path, max_total_notional_to_equity=3.0, max_position_notional_to_equity=0.0)
    decision = check_facts(g, total_notional_usd=total)
    assert decision.allowed is allowed
    assert allowed or decision.code == "total_to_equity_limit"


def test_total_notional_is_at_least_this_symbols_position(tmp_path):
    # A total below this symbol's own resulting position is not believed.
    g = safe_guard(tmp_path, max_total_notional_usd=2_000.0)
    assert check_facts(g, order=100.0, position=2_500.0, total_notional_usd=0.0).code == "total_notional_limit"


@pytest.mark.parametrize("total", [None, float("nan"), float("inf"), -1.0, "abc"])
def test_unknown_or_malformed_positions_fail_closed(tmp_path, total):
    g = safe_guard(tmp_path, max_total_notional_usd=2_000.0)
    assert check_facts(g, total_notional_usd=total, positions_error="read failed").code == "positions_unknown"


@pytest.mark.parametrize("entry, allowed", [
    (102.0 - 1e-6, True), (102.0, True), (102.0 + 1e-4, False),
    (98.0 + 1e-6, True), (98.0, True), (98.0 - 1e-4, False),
])
def test_entry_price_band_against_mark(tmp_path, entry, allowed):
    g = safe_guard(tmp_path, max_entry_deviation_from_mark=0.02)
    decision = check_facts(g, entry_price=entry, mark_price=100.0)
    assert decision.allowed is allowed
    assert allowed or decision.code == "entry_price_band"


@pytest.mark.parametrize("mark", [None, 0.0, -100.0, float("nan"), float("inf"), "abc"])
def test_unavailable_mark_fails_closed(tmp_path, mark):
    g = safe_guard(tmp_path, max_entry_deviation_from_mark=0.02)
    assert check_facts(g, entry_price=100.0, mark_price=mark).code == "mark_unavailable"


@pytest.mark.parametrize("entry", [None, 0.0, -1.0, float("nan")])
def test_unknown_entry_fails_the_band_closed(tmp_path, entry):
    g = safe_guard(tmp_path, max_entry_deviation_from_mark=0.02)
    assert check_facts(g, entry_price=entry, mark_price=100.0).code == "entry_price_unknown"


@pytest.mark.parametrize("age, code", [
    (10.0 - EPS, None), (10.0, None), (10.0 + EPS, "mark_stale"), (3_600.0, "mark_stale"),
    (-4.0, None), (-6.0, "mark_time_invalid"),
])
def test_mark_age_boundary(tmp_path, age, code):
    g = safe_guard(tmp_path, max_mark_age_seconds=10.0)
    decision = check_facts(g, entry_price=100.0, mark_price=100.0, mark_read_at=T0 - age)
    assert decision.allowed is (code is None)
    assert code is None or decision.code == code


@pytest.mark.parametrize("read_at", [None, float("nan"), "yesterday"])
def test_unknown_mark_time_fails_closed(tmp_path, read_at):
    g = safe_guard(tmp_path, max_mark_age_seconds=10.0)
    assert check_facts(g, mark_price=100.0, mark_read_at=read_at).code == "mark_age_unknown"


def test_mark_age_without_a_mark_fails_closed(tmp_path):
    g = safe_guard(tmp_path, max_mark_age_seconds=10.0)
    assert check_facts(g, mark_read_at=T0).code == "mark_unavailable"


@pytest.mark.parametrize("age, code", [
    (600.0 - EPS, None), (600.0, None), (600.0 + EPS, "event_age_limit"),
    (-59.0, None), (-61.0, "event_time_invalid"),
])
def test_event_age_boundary(tmp_path, age, code):
    g = safe_guard(tmp_path, max_event_age_seconds=600.0)
    decision = check_facts(g, event_triggered=True, event_time=T0 - age)
    assert decision.allowed is (code is None)
    assert code is None or decision.code == code


@pytest.mark.parametrize("event_time", [None, 0.0, float("nan"), "soon"])
def test_undated_triggering_event_fails_closed(tmp_path, event_time):
    g = safe_guard(tmp_path, max_event_age_seconds=600.0)
    assert check_facts(g, event_triggered=True, event_time=event_time).code == "event_time_unknown"


def test_event_age_applies_only_to_event_triggered_decisions(tmp_path):
    g = safe_guard(tmp_path, max_event_age_seconds=600.0)
    # A later plan step under the same origin carries the time but is no new decision.
    assert check_facts(g, event_triggered=False, event_time=T0 - DAY).allowed
    assert check_facts(g, event_triggered=False, event_time=None).allowed


# Equity 10 000, entry 100, stop 99 (1 % away): an order of N USD plans to lose N / 100.
@pytest.mark.parametrize("order, allowed", [(15_000.0 - 1.0, True), (15_000.0, True), (15_000.0 + 1.0, False)])
def test_planned_loss_to_equity_cap(tmp_path, order, allowed):
    g = safe_guard(tmp_path, strict=True, max_planned_loss_to_equity=0.015, max_position_notional_to_equity=0.0)
    decision = check_facts(g, order=order, entry_price=100.0, stop_price=99.0)
    assert decision.allowed is allowed
    assert allowed or decision.code == "planned_loss_limit"


@pytest.mark.parametrize("order, allowed", [(15_000.0 - 1.0, True), (15_000.0, True), (15_000.0 + 1.0, False)])
def test_planned_loss_cap_for_a_short(tmp_path, order, allowed):
    g = safe_guard(tmp_path, strict=True, max_planned_loss_to_equity=0.015, max_position_notional_to_equity=0.0)
    decision = check_facts(g, order=order, side="short", entry_price=100.0, stop_price=101.0)
    assert decision.allowed is allowed


@pytest.mark.parametrize("side, stop", [("long", 100.0), ("long", 101.0), ("short", 99.0), ("", 99.0), ("buy", 99.0)])
def test_stop_on_the_wrong_side_is_refused(tmp_path, side, stop):
    g = safe_guard(tmp_path, strict=True, max_planned_loss_to_equity=0.015)
    assert check_facts(g, side=side, entry_price=100.0, stop_price=stop).code == "stop_invalid"


@pytest.mark.parametrize("stop", [None, 0.0, -5.0, float("nan"), "none"])
def test_strict_mode_refuses_a_risk_increase_without_a_stop(tmp_path, stop):
    g = safe_guard(tmp_path, strict=True, max_planned_loss_to_equity=0.015)
    assert check_facts(g, entry_price=100.0, stop_price=stop).code == "stop_required"


def test_hedge_leg_and_relaxed_mode_need_no_stop(tmp_path):
    strict = safe_guard(tmp_path, strict=True, max_planned_loss_to_equity=0.015)
    assert check_facts(strict, entry_price=100.0, hedge=True).allowed
    relaxed = safe_guard(tmp_path, strict=False, max_planned_loss_to_equity=0.015)
    assert check_facts(relaxed, entry_price=100.0).allowed


def test_planned_loss_without_any_price_fails_closed(tmp_path):
    g = safe_guard(tmp_path, strict=True, max_planned_loss_to_equity=0.015)
    assert check_facts(g, stop_price=99.0).code == "entry_price_unknown"


def test_safe01_checks_without_order_facts_fail_closed(tmp_path):
    # A caller that binds no order facts (backtest, an old guard caller) gets
    # each enabled SAFE-01 check refused, never skipped.
    for overrides, code in [
        ({"max_total_notional_usd": 2_000.0}, "positions_unknown"),
        ({"max_total_notional_to_equity": 3.0}, "positions_unknown"),
        ({"max_entry_deviation_from_mark": 0.02}, "mark_unavailable"),
        ({"max_mark_age_seconds": 10.0}, "mark_unavailable"),
    ]:
        g = safe_guard(tmp_path, **overrides)
        assert check(g).code == code


def test_nonfinite_order_notional_is_refused(tmp_path):
    for value in (float("nan"), float("inf")):
        assert check(safe_guard(tmp_path), order=value).allowed is False


# ---- SAFE-01 at the executor: nothing past a limit reaches the exchange


class FactsReader(Reader):
    """A reader with the exchange facts the SAFE-01 checks read."""

    def __init__(self, snapshot, *, positions=None, mark=100.0, mark_age=0.0, positions_error=None):
        super().__init__(snapshot)
        self.positions = positions if positions is not None else []
        self.mark = mark
        self.mark_age = mark_age
        self.positions_error = positions_error

    def get_all_positions(self):
        if self.positions_error is not None:
            raise self.positions_error
        return {"known": True, "positions": list(self.positions)}

    def get_mark_price_snapshot(self, symbol):
        import time as _time

        return {"mark_price": self.mark, "read_at": _time.time() - self.mark_age}


def facts_executor(uma, tmp_path, reader, *, strict=False, **limits):
    import time as _time

    executor, calls = executor_with(uma, tmp_path, **limits)
    executor.reader = reader
    executor.risk_guard = PreTradeGuard(executor.risk_guard.limits, clock=_time.time, strict=lambda: strict)
    return executor, calls


RICH = {**FLAT, "account_equity_usd": 10_000.0}


@pytest.mark.parametrize("notional, reaches", [(500.0 - 1.0, True), (500.0, True), (500.0 + 1.0, False)])
def test_executor_total_notional_cap_counts_other_symbols(uma, tmp_path, notional, reaches):
    reader = FactsReader(RICH, positions=[{"symbol": "ETH", "notional_usd": -1_500.0},
                                          {"symbol": "BTC", "notional_usd": 0.0}])
    executor, calls = facts_executor(uma, tmp_path, reader, max_total_notional_usd=2_000.0)
    result = executor.place_market_order(side="long", notional_usd=notional, requested_leverage=3, reason="boundary")
    assert bool(_orders(calls)) is reaches
    assert reaches or result["risk_guard"]["code"] == "total_notional_limit"


@pytest.mark.parametrize("error, positions", [
    (ConnectionError("info down"), None),
    (None, [{"symbol": "ETH", "notional_usd": "n/a"}]),
    (None, ["garbage"]),
])
def test_executor_unknown_positions_never_reach_the_exchange(uma, tmp_path, error, positions):
    reader = FactsReader(RICH, positions=positions, positions_error=error)
    executor, calls = facts_executor(uma, tmp_path, reader, max_total_notional_usd=2_000.0)
    result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=3, reason="boundary")
    assert result["risk_guard"]["code"] == "positions_unknown"
    assert _orders(calls) == []


@pytest.mark.parametrize("mark, mark_age, code", [
    (100.0, 0.0, None), (103.0, 0.0, "entry_price_band"), (None, 0.0, "mark_unavailable"),
    (100.0, 60.0, "mark_stale"),
])
def test_executor_mark_checks_before_the_exchange(uma, tmp_path, mark, mark_age, code):
    reader = FactsReader(RICH, mark=mark, mark_age=mark_age)
    executor, calls = facts_executor(uma, tmp_path, reader, max_entry_deviation_from_mark=0.02,
                                     max_mark_age_seconds=10.0)
    result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=3, reason="boundary")
    assert bool(_orders(calls)) is (code is None)
    assert code is None or result["risk_guard"]["code"] == code


def test_executor_limit_entry_is_banded_against_mark(uma, tmp_path):
    reader = FactsReader(RICH, mark=100.0)
    executor, calls = facts_executor(uma, tmp_path, reader, max_entry_deviation_from_mark=0.02)
    result = executor.place_entry_limit_order(side="long", notional_usd=100.0, requested_leverage=3,
                                              limit_price=110.0, reason="boundary")
    assert result["risk_guard"]["code"] == "entry_price_band"
    assert _orders(calls) == []


def test_executor_stale_event_never_reaches_the_exchange(uma, tmp_path):
    import time as _time

    from market_agent.risk_engine.origin_trace import bind_event_time

    executor, calls = facts_executor(uma, tmp_path, FactsReader(RICH), max_event_age_seconds=600.0)
    with bind_event_time(_time.time() - 601.0):
        stale = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=3, reason="boundary")
    assert stale["risk_guard"]["code"] == "event_age_limit" and _orders(calls) == []
    with bind_event_time(None):
        undated = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=3,
                                              reason="boundary")
    assert undated["risk_guard"]["code"] == "event_time_unknown" and _orders(calls) == []
    with bind_event_time(_time.time() - 30.0):
        executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=3, reason="boundary")
    assert len(_orders(calls)) == 1


def test_executor_strict_risk_increase_needs_a_stop(uma, tmp_path):
    from market_agent.risk_engine.origin_trace import bound_order_context

    executor, calls = facts_executor(uma, tmp_path, FactsReader(RICH), strict=True, max_planned_loss_to_equity=0.015,
                                     max_position_notional_to_equity=0.0)
    no_stop = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=3, reason="boundary")
    assert no_stop["risk_guard"]["code"] == "stop_required" and _orders(calls) == []
    with bound_order_context(stop_price=99.0):
        too_big = executor.place_market_order(side="long", notional_usd=20_000.0, requested_leverage=3,
                                              reason="boundary")
        assert too_big["risk_guard"]["code"] == "planned_loss_limit"
        executor.place_market_order(side="long", notional_usd=1_000.0, requested_leverage=3, reason="boundary")
    assert len(_orders(calls)) == 1
    with bound_order_context(hedge=True):
        executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=3, reason="hedge")
    assert len(_orders(calls)) == 2
