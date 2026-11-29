"""Phase 4 review regressions on the live path (REL-03 M4, SEC-06 L1, REL-09 L4)."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import httpx
import openai
import pytest
from langchain_openai.chat_models.base import _construct_lc_result_from_responses_api
from openai.types.responses import Response
from openai.types.responses.response_error import ResponseError

from market_agent.convergence import chaos
from market_agent.execution import reconcile
from market_agent.execution.order_journal import OrderJournal
from market_agent.langchain_runtime import LangChainResponsesRuntime, ProviderResponseError
from market_agent.tool_calling import (
    LOGIC,
    PERSISTENT,
    TRANSIENT,
    LLMCallError,
    ToolCallingMixin,
    classify_provider_error,
)

_REQUEST = httpx.Request("POST", "https://api.openai.com/v1/responses")


class _Engine(ToolCallingMixin):
    def _build_prompt_cache_key(self, *, phase, create_kwargs):
        return ""


def _engine(client, **overrides):
    engine = _Engine()
    engine.client = client
    engine.llm_workflow = None
    engine.openai_max_attempts = 3
    engine.openai_fallback_model = ""
    engine.retry_sleep = lambda _seconds: None
    for name, value in overrides.items():
        setattr(engine, name, value)
    return engine


def _failed_response_error(code: str) -> ValueError:
    """The exact exception the installed langchain_openai raises for a failed Responses-API response."""
    failed = Response.model_construct(
        id="r", created_at=0, model="gpt-5.4", object="response", output=[], status="failed",
        parallel_tool_calls=False, tool_choice="auto", tools=[], error=ResponseError(code=code, message="boom"),
    )
    with pytest.raises(ValueError) as info:
        _construct_lc_result_from_responses_api(failed)
    return info.value


# --------------------------------------------------------------------------- M4


def test_langchain_failed_response_value_error_is_retried_and_fed_to_the_breaker():
    calls = []

    class Client:
        def create(self, *, timeout, **kwargs):
            calls.append(1)
            raise ValueError({"code": "server_error", "message": "The server had an error processing your request."})

    engine = _engine(Client())
    with pytest.raises(LLMCallError) as info:
        engine._responses_create_with_retry(phase="playbook", model="gpt-5.4", input=[])
    assert len(calls) == 3  # previously 1: classified as a logic error
    assert info.value.error_class == TRANSIENT and info.value.reason == "server_error"
    assert engine._live_provider_breaker()._failures["gpt-5.4"] == 3


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("server_error", (TRANSIENT, "server_error")),
        ("rate_limit_exceeded", (TRANSIENT, "rate_limit")),
        ("vector_store_timeout", (TRANSIENT, "timeout")),
        ("invalid_prompt", (PERSISTENT, "provider_error")),
        ("image_content_policy_violation", (PERSISTENT, "provider_error")),
    ],
)
def test_installed_langchain_failed_response_is_classified_by_its_code(code, expected):
    error = _failed_response_error(code)
    assert classify_provider_error(error)[:2] == expected


def test_runtime_wraps_the_failed_response_in_a_typed_error(monkeypatch):
    class Model:
        def invoke(self, messages, **kwargs):
            raise _failed_response_error("rate_limit_exceeded")

    runtime = LangChainResponsesRuntime(api_key="sk-test")
    monkeypatch.setattr(runtime, "_init_chat_model", lambda *_args, **_kwargs: Model())
    with pytest.raises(ProviderResponseError) as info:
        runtime.create(timeout=5.0, model="gpt-5.4", input=[])
    assert info.value.provider_error_code == "rate_limit_exceeded"
    assert classify_provider_error(info.value)[:2] == (TRANSIENT, "rate_limit")


def test_runtime_leaves_other_value_errors_alone(monkeypatch):
    class Model:
        def invoke(self, messages, **kwargs):
            raise ValueError("No generations found in stream.")

    runtime = LangChainResponsesRuntime(api_key="sk-test")
    monkeypatch.setattr(runtime, "_init_chat_model", lambda *_args, **_kwargs: Model())
    with pytest.raises(ValueError) as info:
        runtime.create(timeout=5.0, model="gpt-5.4", input=[])
    assert not isinstance(info.value, ProviderResponseError)
    assert classify_provider_error(info.value)[:2] == (LOGIC, "validation")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (openai.APIError("stream error", _REQUEST, body={"code": "server_error", "message": "x"}),
         (TRANSIENT, "server_error")),
        (openai.APIError("stream error", _REQUEST, body=None), (TRANSIENT, "server_error")),
        (openai.APIError("stream error", _REQUEST, body={"code": "invalid_prompt", "message": "x"}),
         (PERSISTENT, "provider_error")),
        (openai.APIConnectionError(request=_REQUEST), (TRANSIENT, "connection")),
        (openai.APITimeoutError(request=_REQUEST), (TRANSIENT, "timeout")),
        (openai.APIResponseValidationError(httpx.Response(200, request=_REQUEST), body=None), (LOGIC, "validation")),
        (openai.RateLimitError("quota", response=httpx.Response(429, request=_REQUEST),
                               body={"code": "insufficient_quota"}), (PERSISTENT, "quota")),
        (openai.RateLimitError("slow down", response=httpx.Response(429, request=_REQUEST), body=None),
         (TRANSIENT, "rate_limit")),
        (openai.InternalServerError("x", response=httpx.Response(500, request=_REQUEST), body=None),
         (TRANSIENT, "server_error")),
    ],
)
def test_installed_openai_errors_are_classified(error, expected):
    assert classify_provider_error(error)[:2] == expected


# --------------------------------------------------------------------------- L1


def test_nested_close_does_not_take_the_outer_calls_client_order_id(tmp_path):
    with chaos.isolated_environment(tmp_path):
        exchange = chaos.FakeExchange()
        executor = chaos.make_executor(tmp_path, chaos.FakeReader(chaos.LONG_POSITION), exchange)
        with chaos.captured_stdout():
            executor.execute_position_target(target_side="flat", target_notional_usd=0.0, requested_leverage=1,
                                             reason="x", position_before=dict(chaos.LONG_POSITION))
        entries = chaos.journal_entries(tmp_path)
    close_cloid = next(call[3] for call in exchange.calls if call[0] == "market_close")
    requested = [e for e in entries if e["payload"].get("phase") == "requested"]
    outer = next(e for e in requested if e["kind"] == "order")
    close = next(e for e in requested if e["kind"] == "close")
    # The composite call places no order itself: its request names none.
    assert outer["client_order_id"] == "" and "client_order_id" not in outer["payload"]
    assert close["client_order_id"] == close_cloid
    assert not [e for e in entries if e["payload"].get("phase") == "submitting"]
    outer_done = next(e for e in entries if e["kind"] == "order" and e["payload"].get("phase") == "completed")
    assert outer_done["payload"]["client_order_ids"] == [close_cloid]
    assert outer_done["payload"]["call_id"] == outer["payload"]["call_id"] != close["payload"]["call_id"]


def test_composite_open_journals_its_order_before_sending_it(tmp_path):
    with chaos.isolated_environment(tmp_path):
        exchange = chaos.FakeExchange()
        executor = chaos.make_executor(tmp_path, chaos.FakeReader(chaos.FLAT), exchange)
        journal = executor.order_journal
        seen_before_send = []
        original = exchange.market_open

        def market_open(*args, **kwargs):
            seen_before_send.extend(e["client_order_id"] for e in journal.iter_entries()
                                    if e["payload"].get("phase") == "submitting")
            return original(*args, **kwargs)

        exchange.market_open = market_open
        with chaos.captured_stdout():
            executor.execute_position_target(target_side="long", target_notional_usd=100.0, requested_leverage=1,
                                             reason="x", position_before=dict(chaos.FLAT))
    sent = [call[4] for call in exchange.calls if call[0] == "market_open"]
    assert sent and seen_before_send == sent


def test_qty_backoff_retries_get_their_own_journaled_ids(tmp_path):
    error = {"status": "ok", "response": {"data": {"statuses": [{"error": "Order could not immediately match"}]}}}
    with chaos.isolated_environment(tmp_path):
        exchange = chaos.FakeExchange([error, {"status": "ok"}])
        executor = chaos.make_executor(tmp_path, chaos.FakeReader(chaos.FLAT), exchange)
        with chaos.captured_stdout():
            executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
        entries = [e for e in chaos.journal_entries(tmp_path) if e["kind"] == "order"]
    sent = [call[4] for call in exchange.calls if call[0] == "market_open"]
    requested = next(e for e in entries if e["payload"]["phase"] == "requested")
    submitting = [e["client_order_id"] for e in entries if e["payload"]["phase"] == "submitting"]
    assert len(sent) >= 2 and len(set(sent)) == len(sent)
    assert [requested["client_order_id"], *submitting] == sent


def test_entry_limit_order_sends_the_id_its_request_named(tmp_path):
    orders = []

    def order(symbol, is_buy, qty, price, order_type, reduce_only=False, cloid=None):
        orders.append(str(cloid.to_raw() if hasattr(cloid, "to_raw") else cloid))
        return {"status": "ok", "response": {"data": {"statuses": [{"resting": {"oid": 5}}]}}}

    with chaos.isolated_environment(tmp_path):
        exchange = chaos.FakeExchange()
        exchange.order = order
        executor = chaos.make_executor(tmp_path, chaos.FakeReader(chaos.FLAT), exchange)
        with chaos.captured_stdout():
            result = executor.place_entry_limit_order(side="long", notional_usd=100.0, requested_leverage=1,
                                                      limit_price=99.0, reason="t")
        entries = [e for e in chaos.journal_entries(tmp_path) if e["kind"] == "order"]
    requested = next(e for e in entries if e["payload"]["phase"] == "requested")
    assert orders == [requested["client_order_id"]] == [result["cloid"]]
    assert not [e for e in entries if e["payload"]["phase"] == "submitting"]


# --------------------------------------------------------------------------- L4: startup reconciliation


def _entry(seq, kind, phase, method="place_market_order", call_id="", cloid="", ts="2026-01-01T00:00:00+00:00",
           **payload):
    body = {"phase": phase, "method": method, **payload}
    if call_id:
        body["call_id"] = call_id
    return {"seq": seq, "kind": kind, "ts": ts, "trace_id": "t", "client_order_id": cloid, "payload": body}


def test_pending_requests_pairs_by_call_id_request_seq_and_legacy_method():
    entries = [
        _entry(1, "order", "requested", call_id="a", cloid="0x1"),
        _entry(2, "order", "submitting", call_id="a", cloid="0x2"),
        _entry(3, "close", "requested", method="reduce_position", call_id="b", cloid="0x3"),
        _entry(4, "close", "completed", method="reduce_position", call_id="b"),
        _entry(5, "order", "requested"),  # legacy entry, no call id
        _entry(6, "order", "completed"),
        _entry(7, "close", "requested", method="reduce_position", cloid="0x7"),
        _entry(8, "intent", "requested", method="execute"),
        _entry(9, "order", "requested", call_id="c", cloid="0x9"),
        _entry(10, "order", "reconciled", call_id="c", request_seq=9),
    ]
    pending = reconcile.pending_requests(entries)
    assert [(item["seq"], item["client_order_ids"]) for item in pending] == [(1, ["0x1", "0x2"]), (7, ["0x7"])]
    cutoff = time.time()
    fresh = [_entry(1, "order", "requested", call_id="z", cloid="0x1",
                    ts=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(cutoff + 60)))]
    assert reconcile.pending_requests(fresh, before_epoch=cutoff) == []


class _LookupExecutor:
    def __init__(self, statuses, tmp_path):
        from market_agent.execution.risk_guard import HaltSwitch

        self.statuses = dict(statuses)
        self.queries = []
        self.halt = HaltSwitch(tmp_path / "halt.json")

    def _query_order_status_by_cloid(self, cloid):
        self.queries.append(cloid)
        status = self.statuses[cloid]
        if isinstance(status, BaseException):
            raise status
        return status

    def _halt_switch(self):
        return self.halt


def _status(state):
    return {"status": "order", "order": {"status": state, "order": {"origSz": "1", "sz": "0", "oid": 1}}}


def test_reconcile_resolves_found_orders_and_journals_each_resolution(tmp_path):
    journal = OrderJournal(tmp_path / "orders.jsonl")
    journal.append("order", {"phase": "requested", "method": "place_market_order", "call_id": "a"},
                   client_order_id="0x1")
    journal.append("order", {"phase": "requested", "method": "execute_position_target", "call_id": "b"})
    journal.append("close", {"phase": "requested", "method": "reduce_position", "call_id": "c"},
                   client_order_id="0x3")
    executor = _LookupExecutor({"0x1": _status("filled"), "0x3": {"status": "unknownOid"}}, tmp_path)
    report = reconcile.reconcile_order_journal(executor, journal=journal, before_epoch=time.time() + 1)
    assert report.ok and report.halt is None and not executor.halt.is_halted()
    assert [r.outcome for r in report.resolutions] == ["filled", "not_sent", "not_found"]
    assert executor.queries == ["0x1", "0x3"]
    assert reconcile.pending_requests(journal.iter_entries()) == []
    assert journal.verify(require_hmac=False).ok


@pytest.mark.parametrize(
    ("method", "status", "halted"),
    [
        ("place_market_order", ConnectionError("down"), True),
        ("place_market_order", {"weird": True}, True),
        ("place_entry_limit_order", _status("open"), True),  # a live risk order nobody tracks
        ("place_reduce_only_tpsl_order", _status("open"), False),  # reduce-only: cannot add risk
        ("place_market_order", _status("canceled"), False),
    ],
)
def test_reconcile_halts_risk_increases_when_an_order_stays_unresolved(tmp_path, method, status, halted):
    journal = OrderJournal(tmp_path / "orders.jsonl")
    journal.append("order", {"phase": "requested", "method": method, "call_id": "a"}, client_order_id="0x1")
    executor = _LookupExecutor({"0x1": status}, tmp_path)
    report = reconcile.reconcile_order_journal(executor, journal=journal, before_epoch=time.time() + 1)
    assert executor.halt.is_halted() is halted
    assert report.ok is (not halted)
    phases = [e["payload"]["phase"] for e in journal.iter_entries()]
    assert phases[-1] == ("reconcile_unresolved" if halted else "reconciled")
    if halted:
        assert executor.halt.status()["actor"] == "reconcile"
        # Unresolved stays pending: the next start looks again.
        assert len(reconcile.pending_requests(journal.iter_entries())) == 1


def test_executor_reconciles_before_its_first_risk_increase(tmp_path):
    with chaos.isolated_environment(tmp_path):
        journal = OrderJournal(tmp_path / "journal" / "orders.jsonl")
        journal.append("order", {"phase": "requested", "method": "place_market_order", "call_id": "old"},
                       client_order_id="0x00000000000000000000000000000001")
        exchange = chaos.FakeExchange()
        reader = chaos.FakeReader(chaos.FLAT, [ConnectionError("info down")])
        executor = chaos.make_executor(tmp_path, reader, exchange)
        import market_agent.exchange as exchange_module

        # The old entry predates "this process"; the order this process is placing does not.
        original = exchange_module._PROCESS_STARTED_EPOCH
        time.sleep(0.01)
        exchange_module._PROCESS_STARTED_EPOCH = time.time()
        try:
            with chaos.captured_stdout():
                result = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1,
                                                     reason="t")
        finally:
            exchange_module._PROCESS_STARTED_EPOCH = original
    assert reader.queries == ["0x00000000000000000000000000000001"]
    assert (result.get("risk_guard") or {}).get("code") == "trading_halted"
    assert exchange.opens() == 0


def test_chaos_kill_scenario_uses_the_production_reconciliation():
    result = chaos.run_scenario("process_kill_mid_order")
    assert result.passed, json.dumps(result.as_dict(), indent=2)
    assert "reconcile_on_startup" in result.checks["breaker"]["detail"]


def test_chaos_loop_drives_the_real_run_forever(tmp_path):
    with chaos.isolated_environment(tmp_path):
        executor = chaos.make_executor(tmp_path, chaos.FakeReader(chaos.LONG_POSITION), chaos.FakeExchange())
        calls = []

        def decide():
            calls.append(1)
            raise TimeoutError("down")

        with chaos.captured_stdout():
            run = chaos.run_live_loop(decide, executor, ticks=3)
    assert run.ticks == 3 and run.decisions == 3 and len(run.decision_errors) == 3 and not run.entries
    assert len(run.exits) == 1 and run.risk_steps == 3
