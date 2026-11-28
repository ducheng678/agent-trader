"""Review 3: originating trace on deferred plans; strict mode refuses untraced risk increases."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from market_agent.agent_execution_loop import ExecutionLoopMixin
from market_agent.agent_risk_session import bound_origin_trace, origin_trace_of, stamp_origin_trace
from market_agent.exchange import HyperliquidExecutor
from market_agent.execution.order_journal import OrderJournal
from market_agent.ops import structured_logging
from market_agent.security import drills


class _Reader:
    def get_position_snapshot(self, symbol, **kwargs):
        return {"symbol": symbol, "size": 0.0, "account_equity_usd": 100000.0, "notional_usd": 0.0}

    def get_sz_decimals(self, symbol):
        return 4

    def get_mid_price(self, symbol):
        return 100.0

    def get_market_spec(self, symbol):
        return {"max_leverage": 20, "only_isolated": False}


def _executor(calls):
    executor = HyperliquidExecutor(_Reader(), "BTC")
    executor.enabled = True
    executor._ensure_exchange = lambda: None
    executor._exchange = SimpleNamespace(
        market_open=lambda *a, **k: calls.append("open")
        or {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": "0.5"}}]}}},
        update_leverage=lambda *a, **k: {"status": "ok"},
    )
    return executor


@pytest.fixture
def untraced(no_bound_trace):
    token = structured_logging.set_trace_id("")
    yield
    structured_logging.reset_trace_id(token)


def test_strict_mode_refuses_untraced_risk_increase_and_journals_it(monkeypatch, tmp_path, untraced):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    path = tmp_path / "orders.jsonl"
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(path))
    calls: list = []
    result = _executor(calls).place_market_order(side="long", notional_usd=50.0, requested_leverage=2, reason="x")
    assert result["accepted"] is False and result["untraced_refused"] is True
    assert calls == []
    kinds = [entry["kind"] for entry in OrderJournal(path).iter_entries()]
    assert "untraced_order_refused" in kinds


def test_relaxed_mode_allows_untraced_orders(untraced):
    calls: list = []
    result = _executor(calls).place_market_order(side="long", notional_usd=50.0, requested_leverage=2, reason="x")
    assert not result.get("untraced_refused")
    assert calls == ["open"]


def test_bound_origin_trace_binds_only_an_existing_trace(untraced):
    plan = SimpleNamespace()
    with bound_origin_trace(plan) as value:
        assert value == "" and structured_logging.get_trace_id() == ""
    with structured_logging.bind_trace_id("event-trace"):
        stamp_origin_trace(plan)
    assert origin_trace_of(plan) == "event-trace"
    stamp_origin_trace(plan, "other")  # an existing origin is kept
    with bound_origin_trace(plan):
        assert structured_logging.get_trace_id() == "event-trace"
    assert structured_logging.get_trace_id() == ""


def test_deferred_drill_plan_is_refused_when_it_executes_from_the_main_loop(untraced):
    drill_trace = "drill-" + structured_logging.new_trace_id()
    drills.register(drill_trace)
    calls: list = []
    executor = _executor(calls)
    with structured_logging.bind_trace_id(drill_trace):
        session = SimpleNamespace(plan_name="drill_plan")
        stamp_origin_trace(session)  # the plan was created while handling the drill event

    def deferred_step(snapshot, now):
        return executor.place_market_order(side="long", notional_usd=50.0, requested_leverage=2, reason="scenario")

    loop = SimpleNamespace(position_management_session=session, current_playbook=None,
                           _step_position_management_session=deferred_step)
    result = ExecutionLoopMixin.step_position_management_session(loop, {}, 0.0)
    assert result["drill_blocked"] is True
    assert calls == []
