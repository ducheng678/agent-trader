"""P7 / SAFE-05: client order ids derived from the intent.

A risk-increasing order with an intent id gets a client order id derived
from (intent id, leg, qty-backoff attempt), so a retried intent sends the
same id; before sending it, the gateway looks the id up and never places a
second order. Orders with no intent id, and every reduce-only order, keep the
time-based id. The journal records which was used.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest

from market_agent.execution.gateway.idempotency import intent_cloid
from market_agent.execution.order_journal import OrderJournal
from market_agent.execution.risk_guard import PreTradeGuard, RiskLimits
from market_agent.risk_engine.origin_trace import bound_order_context

FLAT = {"symbol": "BTC", "size": 0.0, "notional_usd": 0.0, "account_equity_usd": 10_000.0}
INTENT = "a" * 64


def test_intent_cloid_is_deterministic_in_the_hyperliquid_format():
    from hyperliquid.utils.types import Cloid

    first = intent_cloid(INTENT, 0, 0)
    assert re.fullmatch(r"0x[0-9a-f]{32}", first)
    assert Cloid.from_str(first).to_raw() == first
    assert intent_cloid(INTENT, 0, 0) == first
    others = {intent_cloid(INTENT, 1, 0), intent_cloid(INTENT, 0, 1), intent_cloid("b" * 64, 0, 0)}
    assert first not in others and len(others) == 3


@pytest.mark.parametrize("bad", ["", "   ", None])
def test_intent_cloid_needs_an_intent(bad):
    with pytest.raises(ValueError):
        intent_cloid(bad)


class Exchange:
    """Records every send; the info client answers from what was sent."""

    def __init__(self, *, lose_response=False):
        self.sent: list[str] = []
        self.lose_response = lose_response
        self.states: dict[str, str] = {}

    def market_open(self, symbol, is_buy, qty, px, slippage, cloid=None):
        key = str(cloid)
        self.sent.append(key)
        self.states[key] = "filled"
        if self.lose_response:
            raise TimeoutError("response lost")
        return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": str(qty)}}]}}}

    def order(self, symbol, is_buy, qty, px, order_type, reduce_only=False, cloid=None):
        key = str(cloid)
        self.sent.append(key)
        self.states[key] = "open"
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 7}}]}}}

    def update_leverage(self, *args, **kwargs):
        return {"status": "ok"}

    def market_close(self, symbol, sz=None, slippage=None, cloid=None):
        self.sent.append(str(cloid))
        return {"status": "ok"}


class Reader:
    account_address = "0xabc"

    def __init__(self, exchange, *, lookup_error=None):
        self.exchange = exchange
        self.lookup_error = lookup_error
        self.queries: list[str] = []

    def get_position_snapshot(self, symbol):
        return dict(FLAT)

    def get_mid_price(self, symbol):
        return 100.0

    def get_sz_decimals(self, symbol):
        return 3

    def get_market_spec(self, symbol):
        return {"max_leverage": 40, "only_isolated": False}

    def get_info_client(self):
        reader = self

        class Info:
            def query_order_by_cloid(self, user, cloid):
                reader.queries.append(str(cloid))
                if reader.lookup_error is not None:
                    raise reader.lookup_error
                state = reader.exchange.states.get(str(cloid))
                if state is None:
                    return {"status": "unknownOid"}
                # "canceled:<remaining>" is a cancelled order with that much left unfilled.
                state, _, remaining = state.partition(":")
                return {"status": "order", "order": {"status": state, "order": {"origSz": "1.0",
                                                                                "sz": remaining or "0.0",
                                                                                "oid": 7}}}

        return Info()


def make_executor(uma, tmp_path, *, lose_response=False, lookup_error=None):
    exchange = Exchange(lose_response=lose_response)
    reader = Reader(exchange, lookup_error=lookup_error)
    executor = uma.HyperliquidExecutor(reader, "BTC")
    executor.risk_guard = PreTradeGuard(
        RiskLimits(halt_path=str(tmp_path / "halt.json"), state_path=str(tmp_path / "state.json"),
                   max_risk_orders_per_minute=0),
        strict=lambda: False,
    )
    executor.order_journal = OrderJournal(tmp_path / "journal" / "orders.jsonl")
    executor.enabled = True
    executor._ensure_exchange = lambda: None
    executor._exchange = exchange
    return executor, exchange, reader


def _submitting(executor):
    return [entry["payload"] for entry in executor.order_journal.iter_entries()
            if entry["payload"].get("phase") == "submitting"]


def test_a_retried_intent_reuses_its_cloid_and_never_places_a_second_order(uma, tmp_path):
    executor, exchange, reader = make_executor(uma, tmp_path)
    with bound_order_context(intent_id=INTENT):
        first = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    with bound_order_context(intent_id=INTENT):
        retry = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    assert first["accepted"] is True
    assert exchange.sent == [intent_cloid(INTENT, 0, 0)], "the retry must not send a second order"
    assert retry["accepted"] is True
    assert reader.queries.count(intent_cloid(INTENT, 0, 0)) == 2, "looked up before each send"
    journaled = _submitting(executor)
    assert [item["cloid_source"] for item in journaled] == ["intent", "intent"]
    assert {item["client_order_id"] for item in journaled} == {intent_cloid(INTENT, 0, 0)}
    assert journaled[0]["intent_id"] == INTENT and journaled[0]["leg"] == 0 and journaled[0]["attempt"] == 0


def test_a_lost_response_is_resolved_by_the_intent_cloid_and_the_retry_sends_nothing(uma, tmp_path):
    executor, exchange, reader = make_executor(uma, tmp_path, lose_response=True)
    with bound_order_context(intent_id=INTENT):
        lost = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    cloid = intent_cloid(INTENT, 0, 0)
    assert exchange.sent == [cloid]
    assert lost["accepted"] is True, "the exchange reports the order filled by its cloid"
    assert cloid in reader.queries
    exchange.lose_response = False
    with bound_order_context(intent_id=INTENT):
        executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    assert exchange.sent == [cloid]


def test_the_duplicate_check_failing_sends_nothing(uma, tmp_path):
    executor, exchange, _ = make_executor(uma, tmp_path, lookup_error=ConnectionError("info down"))
    with bound_order_context(intent_id=INTENT):
        result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    assert exchange.sent == []
    assert result["accepted"] is False


def test_a_cancelled_unfilled_order_of_the_intent_is_resent_under_a_new_cloid(uma, tmp_path):
    # review7 M4: a cloid names one order; a resend never reuses the dead order's id.
    executor, exchange, _ = make_executor(uma, tmp_path)
    cloid = intent_cloid(INTENT, 0, 0)
    exchange.states[cloid] = "canceled:1.0"  # nothing filled
    with bound_order_context(intent_id=INTENT):
        result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    assert result["accepted"] is True
    assert exchange.sent == [intent_cloid(INTENT, 0, 0, generation=1)]
    journaled = _submitting(executor)
    assert journaled[-1]["client_order_id"] == intent_cloid(INTENT, 0, 0, 1) and journaled[-1]["generation"] == 1


@pytest.mark.parametrize("state", ["canceled:0.4", "canceled", "marginCanceled:0.5", "reduceOnlyCanceled:0.9"])
def test_a_cancelled_order_that_filled_at_all_is_not_sent_again(uma, tmp_path, state):
    # review7 M4: a partial fill counts as placed; only a new leg may send the remainder.
    executor, exchange, _ = make_executor(uma, tmp_path)
    cloid = intent_cloid(INTENT, 0, 0)
    exchange.states[cloid] = state
    with bound_order_context(intent_id=INTENT):
        result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    assert exchange.sent == [], "the partly filled intent is not resent"
    assert result["accepted"] is True and result["filled_qty"] > 0


def test_legs_of_one_intent_get_their_own_cloids(uma, tmp_path):
    executor, exchange, _ = make_executor(uma, tmp_path)
    for leg in (0, 1):
        with bound_order_context(intent_id=INTENT, leg=leg):
            executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    assert exchange.sent == [intent_cloid(INTENT, 0, 0), intent_cloid(INTENT, 1, 0)]


def test_without_an_intent_the_cloid_stays_time_based_and_is_journaled_as_such(uma, tmp_path):
    executor, exchange, reader = make_executor(uma, tmp_path)
    executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    assert len(exchange.sent) == 2 and exchange.sent[0] != exchange.sent[1]
    assert reader.queries == [], "time-based ids are never looked up"
    requested = [entry["payload"] for entry in executor.order_journal.iter_entries()
                 if entry["payload"].get("phase") == "requested" and entry["kind"] == "order"]
    assert {item["client_order_id"] for item in requested} == set(exchange.sent)


def test_qty_backoff_retries_derive_one_cloid_per_attempt(uma, tmp_path):
    executor, exchange, _ = make_executor(uma, tmp_path)
    responses = iter([{"status": "err", "response": "Order could not be placed"}, None])
    original = exchange.market_open

    def flaky(symbol, is_buy, qty, px, slippage, cloid=None):
        answer = next(responses)
        if answer is not None:
            exchange.sent.append(str(cloid))
            return answer
        return original(symbol, is_buy, qty, px, slippage, cloid=cloid)

    executor._exchange = SimpleNamespace(market_open=flaky, update_leverage=exchange.update_leverage)
    with bound_order_context(intent_id=INTENT):
        executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    assert exchange.sent == [intent_cloid(INTENT, 0, 0), intent_cloid(INTENT, 0, 1)]


def test_reduce_only_orders_keep_time_based_cloids_under_an_intent(uma, tmp_path):
    executor, exchange, reader = make_executor(uma, tmp_path)
    executor.reader.get_position_snapshot = lambda symbol: {**FLAT, "side": "long", "size": 1.0,
                                                            "notional_usd": 100.0}
    with bound_order_context(intent_id=INTENT):
        executor.reduce_position("long", 1.0, "t")
    assert exchange.sent and intent_cloid(INTENT, 0, 0) not in exchange.sent
    assert reader.queries == []


def test_the_governed_intent_names_the_cloid(uma, tmp_path):
    executor, exchange, _ = make_executor(uma, tmp_path)
    governed = SimpleNamespace(intent_id="g" * 64, stop_price=99.0, entry_price=100.0)
    guard = executor.risk_guard
    guard._intent_source = lambda: governed
    executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    assert exchange.sent == [intent_cloid("g" * 64, 0, 0)]
    decision = [entry["payload"]["decision"] for entry in executor.order_journal.iter_entries()
                if entry["kind"] == "risk_decision"][-1]
    assert decision["intent_id"] == "g" * 64


def test_entry_limit_order_with_an_intent_is_not_placed_twice(uma, tmp_path):
    executor, exchange, _ = make_executor(uma, tmp_path)
    for _ in range(2):
        with bound_order_context(intent_id=INTENT):
            result = executor.place_entry_limit_order(side="long", notional_usd=100.0, requested_leverage=1,
                                                      limit_price=99.0, reason="t")
        assert result["accepted"] is True
    assert exchange.sent == [intent_cloid(INTENT, 0, 0)]
