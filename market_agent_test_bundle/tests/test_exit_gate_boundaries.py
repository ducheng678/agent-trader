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


@pytest.mark.xfail(strict=True, reason="gap: the guard treats infinite equity as known, so the ratio cap is "
                                       "infinite; non-finite equity must count as unknown (execution owners)")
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
