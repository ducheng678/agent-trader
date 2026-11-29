"""REL-09 chaos suite: inject failures into the real components, offline.

    python -m market_agent.convergence.chaos [--scenario NAME ...] [--json] [--list]
    python scripts/chaos/run.py               # same, for the release gate (CI job ``chaos``)

Every scenario drives production code (the live engine's provider call path,
``HyperliquidExecutor`` with a fake exchange client, the order journal, the
shadow bridge, the governed decision engine, ``EventFileWatcher``) with a
fault injected at its boundary, and asserts the five checks of SQ §12:

``backoff``         retries back off as configured (and only where retrying is allowed)
``breaker``         the breaker (or its equivalent: halt switch, freshness gate, file reset) triggers
``safe_degradation``the degraded response is safe: no new risk, exits still work
``bounded``         no infinite loop: attempts and wall time are bounded
``failure_chain``   logs and the journal record the full failure chain

Nothing here talks to a network: provider, exchange and Redis clients are
fakes that raise the injected faults. The process-kill scenario runs a child
process that dies with ``os._exit`` in the middle of an order.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
CHECKS = ("backoff", "breaker", "safe_degradation", "bounded", "failure_chain")


@dataclass
class ScenarioResult:
    name: str
    checks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    error: str = ""
    seconds: float = 0.0

    def check(self, name: str, ok: bool, detail: str) -> None:
        self.checks[name] = {"ok": bool(ok), "detail": detail}

    @property
    def passed(self) -> bool:
        return not self.error and all(self.checks.get(name, {}).get("ok") for name in CHECKS)

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "seconds": round(self.seconds, 3),
                "error": self.error, "checks": self.checks}


# --------------------------------------------------------------------------- harness


@contextlib.contextmanager
def isolated_environment(workdir: Path, **extra: str) -> Iterator[Path]:
    """Relaxed test environment with journal, halt and risk state under ``workdir``."""
    values = {
        "MARKET_AGENT_ENVIRONMENT": "test",
        "ENABLE_LIVE_TRADING": "false",
        "SECURITY_POLICY_PRESET": "dev",
        "ORDER_JOURNAL_PATH": str(workdir / "journal" / "orders.jsonl"),
        "ORDER_JOURNAL_KEY_FILE": "",
        "TRADING_HALT_PATH": str(workdir / "halt.json"),
        "RISK_GUARD_STATE_PATH": str(workdir / "risk_state.json"),
        "HYPERLIQUID_AMBIGUOUS_ORDER_RECHECK_SECONDS": "0.25",
        "EVENTS_SIGNING_KEY_FILE": "",
        **extra,
    }
    saved = {name: os.environ.get(name) for name in values}
    os.environ.update(values)
    try:
        yield workdir
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextlib.contextmanager
def captured_stdout() -> Iterator[io.StringIO]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        yield buffer


@contextlib.contextmanager
def recorded_sleep(module: Any) -> Iterator[List[float]]:
    """Replace ``module.time.sleep`` (the stdlib ``time`` module) with a recorder that does not sleep."""
    delays: List[float] = []
    original = module.time.sleep
    module.time.sleep = lambda seconds: delays.append(float(seconds))
    try:
        yield delays
    finally:
        module.time.sleep = original


class FakeReader:
    """Exchange reader double: a fixed position snapshot and an order-status script."""

    account_address = "0x00000000000000000000000000000000000000aa"

    def __init__(self, snapshot: Mapping[str, Any], statuses: Optional[List[Any]] = None) -> None:
        self.snapshot = dict(snapshot)
        self.statuses = list(statuses or [])
        self.queries: List[str] = []

    def get_position_snapshot(self, symbol: str, **_: Any) -> Dict[str, Any]:
        return dict(self.snapshot)

    def get_mid_price(self, symbol: str) -> float:
        return 100.0

    def get_sz_decimals(self, symbol: str) -> int:
        return 3

    def get_market_spec(self, symbol: str) -> Dict[str, Any]:
        return {"max_leverage": 40, "only_isolated": False}

    def get_info_client(self) -> Any:
        reader = self

        class Info:
            def query_order_by_cloid(self, user: str, cloid: Any) -> Any:
                reader.queries.append(str(cloid))
                item = reader.statuses.pop(0) if reader.statuses else {"status": "unknownOid"}
                if isinstance(item, BaseException):
                    raise item
                return item

        return Info()


class FakeExchange:
    """Exchange client double. ``market_open`` follows ``open_script`` (exceptions are raised)."""

    def __init__(self, open_script: Optional[List[Any]] = None) -> None:
        self.open_script = list(open_script or [])
        self.calls: List[tuple] = []

    def market_open(self, symbol: str, is_buy: bool, qty: float, px: Any, slippage: float, cloid: Any = None) -> Any:
        self.calls.append(("market_open", symbol, is_buy, qty, str(cloid)))
        item = self.open_script.pop(0) if self.open_script else {"status": "ok"}
        if isinstance(item, BaseException):
            raise item
        return item

    def market_close(self, symbol: str, sz: float = 0.0, slippage: float = 0.0, cloid: Any = None) -> Any:
        self.calls.append(("market_close", symbol, sz, str(cloid)))
        return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": str(sz), "avgPx": "100"}}]}}}

    def update_leverage(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append(("update_leverage",) + tuple(args))
        return {"status": "ok"}

    def opens(self) -> int:
        return sum(1 for call in self.calls if call[0] == "market_open")

    def closes(self) -> int:
        return sum(1 for call in self.calls if call[0] == "market_close")


FLAT = {"symbol": "BTC", "size": 0.0, "notional_usd": 0.0, "account_equity_usd": 10_000.0}
LONG_POSITION = {"symbol": "BTC", "size": 2.0, "notional_usd": 200.0, "account_equity_usd": 10_000.0,
                 "side": "long", "entry_px": 100.0}


def make_executor(workdir: Path, reader: FakeReader, exchange: FakeExchange) -> Any:
    from market_agent.exchange import HyperliquidExecutor
    from market_agent.execution.order_journal import OrderJournal
    from market_agent.execution.risk_guard import PreTradeGuard, RiskLimits

    executor = HyperliquidExecutor(reader, "BTC")
    executor.risk_guard = PreTradeGuard(RiskLimits(halt_path=str(workdir / "halt.json"),
                                                   state_path=str(workdir / "risk_state.json")))
    executor.order_journal = OrderJournal(workdir / "journal" / "orders.jsonl")
    executor.enabled = True
    executor._ensure_exchange = lambda: None
    executor._exchange = exchange
    return executor


def journal_entries(workdir: Path) -> List[Dict[str, Any]]:
    from market_agent.execution.order_journal import OrderJournal

    return list(OrderJournal(workdir / "journal" / "orders.jsonl").iter_entries())


def unresolved_orders(entries: List[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Journal calls with a ``requested`` entry and no later ``completed``/``error`` (same method)."""
    open_calls: List[Dict[str, Any]] = []
    for entry in entries:
        payload = entry.get("payload") or {}
        phase = payload.get("phase")
        if phase == "requested":
            open_calls.append(dict(entry))
        elif phase in {"completed", "error"}:
            for index in range(len(open_calls) - 1, -1, -1):
                candidate = open_calls[index]
                if (candidate.get("kind"), (candidate.get("payload") or {}).get("method")) == (
                    entry.get("kind"), payload.get("method")
                ):
                    open_calls.pop(index)
                    break
    return open_calls


class _TraceBound:
    def __init__(self, trace_id: str) -> None:
        from market_agent.ops import structured_logging

        self._context = structured_logging.bind_trace_id(trace_id)

    def __enter__(self) -> None:
        self._context.__enter__()

    def __exit__(self, *exc: Any) -> None:
        self._context.__exit__(*exc)


def loop_decision_step(decide: Callable[[], Any], executor: Any) -> Dict[str, Any]:
    """The live loop's contract around one decision (``run_forever``): a failed decision is
    dropped (no new entry); the risk step that manages exits runs on every tick regardless."""
    outcome: Dict[str, Any] = {"decision_error": "", "entry": None}
    try:
        playbook = decide()
        decision = getattr(getattr(playbook, "entry_plan", None), "action_decision", None)
        if decision is not None and getattr(decision, "action", "no_trade") in {"long", "short"} and \
                getattr(playbook.entry_plan, "execute_now", False):
            outcome["entry"] = executor.place_market_order(
                side=decision.action, notional_usd=100.0, requested_leverage=1, reason="chaos_entry",
            )
    except Exception as exc:  # run_forever: record_runtime_error and drop the pending decision
        outcome["decision_error"] = f"{type(exc).__name__}: {exc}"
    return outcome


def exit_step(executor: Any) -> Dict[str, Any]:
    """The risk session closing a long position (reduce-only exit)."""
    return executor.reduce_position("long", 2.0, "chaos_exit", position_before=dict(LONG_POSITION))


# --------------------------------------------------------------------------- scenarios


class _ChaosEngine:
    """The live engine's provider-call path (``ToolCallingMixin``) with a scripted client."""

    def __new__(cls, client: Any, **attributes: Any) -> Any:
        from market_agent.tool_calling import ToolCallingMixin

        class Engine(ToolCallingMixin):
            def _build_prompt_cache_key(self, *, phase: str, create_kwargs: Dict[str, Any]) -> str:
                return ""

        engine = Engine()
        engine.client = client
        engine.llm_workflow = None
        for name, value in attributes.items():
            setattr(engine, name, value)
        return engine


class _ScriptedProvider:
    def __init__(self, fail: Callable[[str], Optional[BaseException]]) -> None:
        self.fail = fail
        self.calls: List[str] = []

    def create(self, *, timeout: float, **kwargs: Any) -> Any:
        model = str(kwargs.get("model", ""))
        self.calls.append(model)
        error = self.fail(model)
        if error is not None:
            raise error
        return SimpleNamespace(output_text="{}", model=model, id="resp", usage=None, output=[])


class _RateLimited(Exception):
    status_code = 429

    def __init__(self) -> None:
        super().__init__("429 Too Many Requests")
        self.response = SimpleNamespace(status_code=429, headers={"retry-after": "3"})


def scenario_provider_timeout_storm(workdir: Path) -> ScenarioResult:
    from market_agent.tool_calling import DECISION_PHASES, LLMCallError

    result = ScenarioResult("provider_timeout_storm")
    primary, cheap = "gpt-5.4", "gpt-5.4-mini"
    provider = _ScriptedProvider(lambda model: TimeoutError("read timed out") if model == primary else None)
    delays: List[float] = []
    base, cap, attempts, threshold = 1.0, 8.0, 3, 5
    engine = _ChaosEngine(
        provider, openai_max_attempts=attempts, openai_retry_delay_seconds=base, openai_retry_max_delay_seconds=cap,
        openai_breaker_failure_threshold=threshold, openai_breaker_cooldown_seconds=60.0,
        openai_fallback_model=cheap, openai_fallback_phases=frozenset({"market_news_context", "playbook"}),
        retry_random=random.Random(7), retry_sleep=delays.append,
    )
    executor = make_executor(workdir, FakeReader(LONG_POSITION), exchange := FakeExchange())
    decisions_made: List[Dict[str, Any]] = []
    started = time.monotonic()
    with captured_stdout() as out, _TraceBound("chaos-timeout-storm"):
        for _ in range(4):
            decisions_made.append(loop_decision_step(
                lambda: engine._responses_create_with_retry(phase="playbook", model=primary, input=[]), executor))
        news = engine._responses_create_with_retry(phase="market_news_context", model=primary, input=[])
        exit_result = exit_step(executor)
        # Retry-After is honoured on a 429 (fresh engine, closed breaker).
        rate_provider = _ScriptedProvider(lambda model, state={"n": 0}: (
            state.__setitem__("n", state["n"] + 1) or (_RateLimited() if state["n"] == 1 else None)))
        rate_delays: List[float] = []
        rate_engine = _ChaosEngine(rate_provider, openai_max_attempts=3, openai_retry_delay_seconds=base,
                                   openai_retry_max_delay_seconds=cap, retry_random=random.Random(1),
                                   retry_sleep=rate_delays.append)
        rate_engine._responses_create_with_retry(phase="playbook", model=primary, input=[])
    elapsed = time.monotonic() - started
    logs = out.getvalue()
    # Decision 1: attempts 1-3 fail, sleeps after attempts 1 and 2. Decision 2: its first attempt
    # (4th failure) sleeps; its second is the 5th failure, opens the breaker, and does not sleep.
    expected_ceilings = [min(cap, base * 1), min(cap, base * 2), min(cap, base * 1)]
    backoff_ok = len(delays) == 3 and all(0.0 <= d <= c for d, c in zip(delays, expected_ceilings)) \
        and len(rate_delays) == 1 and rate_delays[0] >= 3.0
    result.check("backoff", backoff_ok,
                 f"jittered delays {[round(d, 3) for d in delays]} within ceilings {expected_ceilings}; "
                 f"429 Retry-After 3s honoured: {rate_delays}")
    primary_calls = provider.calls.count(primary)
    breaker_state = engine._live_provider_breaker().state(primary)
    refused = sum(1 for item in decisions_made if "circuit open" in item["decision_error"])
    result.check("breaker", breaker_state == "open" and primary_calls == threshold and refused == 2,
                 f"breaker {breaker_state} after {primary_calls} provider attempts (threshold {threshold}); "
                 f"{refused} later decisions refused without a call")
    playbook_downgraded = any(model == cheap for model in provider.calls[:primary_calls]) or \
        provider.calls.count(cheap) != 1
    entries = [item["entry"] for item in decisions_made if item["entry"] is not None]
    safe = (not entries and exchange.opens() == 0 and exchange.closes() == 1 and not playbook_downgraded
            and "playbook" in DECISION_PHASES and getattr(news, "model", "") == cheap
            and all(item["decision_error"] for item in decisions_made))
    result.check("safe_degradation", safe,
                 f"decisions failed closed ({len(decisions_made)} without entry, 0 market_open); playbook never "
                 f"served by {cheap} even though OPENAI_FALLBACK_PHASES listed it; market_news_context served by "
                 f"{getattr(news, 'model', '')}; exit sent market_close x{exchange.closes()} "
                 f"(accepted={exit_result.get('accepted', True)})")
    result.check("bounded", len(provider.calls) == threshold + 1 and elapsed < 10.0,
                 f"{len(provider.calls)} provider calls for 4 decisions x {attempts} attempts + 1 helper; {elapsed:.2f}s")
    markers = ["[openai_call_retry]", "class=transient reason=timeout", "[openai_breaker_open]",
               "[openai_call_refused]", "[openai_call_fallback]"]
    journal = journal_entries(workdir)
    close_logged = any(e["kind"] == "close" and (e.get("payload") or {}).get("phase") == "completed" for e in journal)
    missing = [marker for marker in markers if marker not in logs]
    errors_named = all("timeout" in item["decision_error"] or "circuit open" in item["decision_error"]
                       for item in decisions_made)
    result.check("failure_chain", not missing and close_logged and errors_named,
                 f"log markers present: {not missing} (missing {missing}); each dropped decision names its cause "
                 f"({LLMCallError.__name__}); exit journaled: {close_logged}")
    return result


def scenario_redis_unavailable(workdir: Path) -> ScenarioResult:
    from market_agent.backend.redis_adapters import RedisTenantCache, RedisUnavailableError
    from market_agent.convergence.bridge import ShadowBridge
    from market_agent.convergence.config import ShadowSettings
    from market_agent.convergence.request_builder import LiveContext
    from market_agent.convergence.store import ComparisonStore
    from market_agent.execution.order_journal import OrderJournal

    result = ScenarioResult("redis_unavailable")

    class DeadRedis:
        def __getattr__(self, name: str) -> Any:
            def fail(*args: Any, **kwargs: Any) -> Any:
                raise ConnectionError("Error 111 connecting to redis:6379. Connection refused.")
            return fail

    cache = RedisTenantCache(DeadRedis(), tenant_id="trader")
    runner_calls: List[str] = []

    def runner(request: Any) -> Any:  # the governed workflow's first step reads its cache
        runner_calls.append(request.trace_id)
        cache.get("semantic:" + request.workflow_id)
        raise AssertionError("unreachable")

    settings = ShadowSettings(queue_size=8, run_timeout_seconds=5.0, daily_budget_usd=1.0, max_runs_per_hour=100,
                              runner_failure_threshold=2, runner_cooldown_seconds=300.0,
                              store_path=str(workdir / "shadow.sqlite3"))
    journal = OrderJournal(workdir / "journal" / "orders.jsonl")
    store = ComparisonStore(settings.store_path)
    bridge = ShadowBridge(runner, settings=settings, store=store, journal=journal).start()
    executor = make_executor(workdir, FakeReader(LONG_POSITION), exchange := FakeExchange())
    submit_seconds: List[float] = []
    started = time.monotonic()
    with captured_stdout():
        for index in range(5):
            began = time.perf_counter()
            bridge.submit(LiveContext(trace_id=f"chaos-redis-{index}", reason="active_periodic_refresh", symbol="BTC",
                                      trade_symbol_context={"execution_symbol": "BTC", "current_price": 100.0}))
            submit_seconds.append(time.perf_counter() - began)
        drained = bridge.drain(10.0)
        exit_result = exit_step(executor)
    bridge.stop(2.0)
    elapsed = time.monotonic() - started
    rows = store.rows()
    statuses = [row["governed_status"] for row in rows]
    result.check("backoff", runner_calls == ["chaos-redis-0", "chaos-redis-1"] and statuses.count("runner_breaker_open") == 3,
                 f"runner called {len(runner_calls)}x then skipped for the {settings.runner_cooldown_seconds:.0f}s "
                 f"cool-down; statuses {statuses}")
    result.check("breaker", bridge.breaker.is_open and bridge.breaker.open_count == 1,
                 f"shadow runner breaker open after {settings.runner_failure_threshold} RedisUnavailableError failures")
    result.check("safe_degradation", max(submit_seconds) < 0.05 and exchange.opens() == 0 and exchange.closes() == 1,
                 f"main-loop submit max {max(submit_seconds) * 1000:.2f} ms (never blocks); shadow placed 0 orders; "
                 f"exit still sent (accepted={exit_result.get('accepted', True)})")
    result.check("bounded", drained and elapsed < 10.0 and len(rows) == 5,
                 f"5 jobs finished in {elapsed:.2f}s; queue drained: {drained}")
    entries = [e for e in journal.iter_entries() if e["kind"] in {"legacy_decision", "shadow_intent"}]
    errors = [e["payload"].get("error", "") for e in entries if e["kind"] == "shadow_intent"]
    chain = (len(entries) == 10 and sum(RedisUnavailableError.__name__ in error for error in errors) == 2
             and all(e["trace_id"].startswith("chaos-redis-") for e in entries)
             and all(e["payload"].get("executed") is False for e in entries if e["kind"] == "shadow_intent"))
    result.check("failure_chain", chain,
                 f"journal: {len(entries)} legacy_decision/shadow_intent entries with trace ids; "
                 f"errors {errors[:2]}; comparison rows {len(rows)}")
    store.close()
    return result


def _ambiguous_executor(workdir: Path, open_script: List[Any], statuses: List[Any]) -> tuple[Any, FakeReader, FakeExchange]:
    reader = FakeReader(FLAT, statuses)
    exchange = FakeExchange(open_script)
    return make_executor(workdir, reader, exchange), reader, exchange


class _ExchangeServerError(Exception):
    status_code = 502


def scenario_exchange_errors(workdir: Path) -> ScenarioResult:
    import market_agent.exchange as exchange_module

    result = ScenarioResult("exchange_5xx_timeouts")
    executor, reader, exchange = _ambiguous_executor(
        workdir,
        [_ExchangeServerError("502 Bad Gateway"), TimeoutError("read timed out")],
        [{"status": "unknownOid"}, {"status": "unknownOid"}, ConnectionError("info endpoint down")],
    )
    executor.reader.snapshot = dict(FLAT)
    started = time.monotonic()
    with captured_stdout(), recorded_sleep(exchange_module) as sleeps, _TraceBound("chaos-exchange-5xx"):
        first = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="chaos")
        second = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="chaos")
        third = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="chaos")
        exit_result = executor.reduce_position("long", 2.0, "chaos_exit", position_before=dict(LONG_POSITION))
    elapsed = time.monotonic() - started
    recheck = float(os.environ.get("HYPERLIQUID_AMBIGUOUS_ORDER_RECHECK_SECONDS", "1.0"))
    result.check("backoff", sleeps == [recheck],
                 f"502: one status recheck after the configured {recheck}s ({sleeps}); no blind resend")
    halt = executor.risk_guard.halt_switch.status()
    result.check("breaker", bool(halt.get("halted")) and halt.get("actor") == "executor"
                 and "trading halted" in str(second.get("message", "")),
                 f"unconfirmable timeout tripped the halt switch (actor={halt.get('actor')}): {halt.get('reason', '')}")
    safe = (first.get("accepted") is False and second.get("accepted") is False and third.get("accepted") is False
            and (third.get("risk_guard") or {}).get("code") == "trading_halted" and exchange.closes() == 1)
    result.check("safe_degradation", safe,
                 f"3rd risk increase refused ({(third.get('risk_guard') or {}).get('code')}); reduce-only exit sent "
                 f"while halted (accepted={exit_result.get('accepted', True)})")
    result.check("bounded", exchange.opens() == 2 and len(reader.queries) == 3 and elapsed < 10.0,
                 f"market_open sent {exchange.opens()}x for 3 orders, {len(reader.queries)} status lookups, {elapsed:.2f}s")
    entries = journal_entries(workdir)
    completed = [e for e in entries if e["kind"] == "order" and e["payload"].get("phase") == "completed"]
    messages = [str((e["payload"].get("outcome") or {}).get("message", "")) for e in completed]
    chain = (len(completed) == 3 and _ExchangeServerError.__name__ in messages[0]
             and "TimeoutError" in messages[1] and "ConnectionError" in messages[1] and "halted" in messages[1]
             and "trading_halted" in json.dumps(completed[2]) and any(e["kind"] == "close" for e in entries)
             and "ConnectionError" in str(halt.get("reason", ""))
             and all(e["trace_id"] == "chaos-exchange-5xx" for e in completed))
    result.check("failure_chain", chain,
                 f"journal: {len(completed)} completed order entries naming each transport error, the lookup "
                 "failure, the halt and the refusal; the close is journaled; the halt file records the cause")
    return result


def scenario_exchange_ambiguous(workdir: Path) -> ScenarioResult:
    import market_agent.exchange as exchange_module

    result = ScenarioResult("exchange_order_ambiguous")
    filled = {"status": "order", "order": {"status": "filled", "order": {"origSz": "1.0", "sz": "0.0"}}}
    executor, reader, exchange = _ambiguous_executor(workdir, [TimeoutError("response lost")],
                                                     [{"status": "unknownOid"}, filled])
    started = time.monotonic()
    with captured_stdout(), recorded_sleep(exchange_module) as sleeps, _TraceBound("chaos-ambiguous"):
        order = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="chaos")
        exit_result = executor.reduce_position("long", 2.0, "chaos_exit", position_before=dict(LONG_POSITION))
    elapsed = time.monotonic() - started
    recheck = float(os.environ.get("HYPERLIQUID_AMBIGUOUS_ORDER_RECHECK_SECONDS", "1.0"))
    result.check("backoff", sleeps == [recheck],
                 f"not yet visible -> one recheck after {recheck}s ({sleeps})")
    sent_cloid = next(call[4] for call in exchange.calls if call[0] == "market_open")
    result.check("breaker", reader.queries == [sent_cloid, sent_cloid] and order.get("accepted") is True,
                 "lost response resolved by client-order-id lookup instead of a resend "
                 f"(lookups {len(reader.queries)}, accepted={order.get('accepted')})")
    result.check("safe_degradation", exchange.opens() == 1 and exchange.closes() == 1
                 and not executor.risk_guard.halt_switch.is_halted(),
                 f"order sent once (no duplicate fill); exit works (accepted={exit_result.get('accepted', True)})")
    result.check("bounded", len(reader.queries) == 2 and elapsed < 10.0, f"2 lookups, {elapsed:.2f}s")
    entries = journal_entries(workdir)
    completed = [e for e in entries if e["kind"] == "order" and e["payload"].get("phase") == "completed"]
    text = json.dumps(completed)
    result.check("failure_chain", len(completed) == 1 and "response was lost (TimeoutError)" in text
                 and "order_status" in text and completed[0]["client_order_id"] == sent_cloid,
                 f"journal entry names the lost response, the lookup result and client order id {sent_cloid[:12]}...")
    return result


_KILL_CHILD = r"""
import os, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from market_agent.convergence.chaos import FakeExchange, FakeReader, FLAT, make_executor
from market_agent.ops import structured_logging

class DyingExchange(FakeExchange):
    def market_open(self, *args, **kwargs):
        os._exit(137)   # killed after the order left, before any response or journal entry

workdir = Path(sys.argv[2])
executor = make_executor(workdir, FakeReader(FLAT), DyingExchange())
with structured_logging.bind_trace_id("chaos-kill"):
    executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="chaos_kill")
print("unreachable")
"""


def scenario_process_kill_mid_order(workdir: Path) -> ScenarioResult:
    from market_agent.execution.order_journal import OrderJournal

    result = ScenarioResult("process_kill_mid_order")
    started = time.monotonic()
    env = dict(os.environ)
    child = subprocess.run([sys.executable, "-c", _KILL_CHILD, str(REPO_ROOT), str(workdir)], env=env,
                           cwd=str(workdir), capture_output=True, text=True, timeout=120)
    journal = OrderJournal(workdir / "journal" / "orders.jsonl")
    verify = journal.verify(require_hmac=False)
    entries = list(journal.iter_entries())
    open_calls = unresolved_orders(entries)
    executor = make_executor(workdir, FakeReader(LONG_POSITION), exchange := FakeExchange())
    with captured_stdout():
        exit_result = exit_step(executor)
    elapsed = time.monotonic() - started
    result.check("backoff", child.returncode == 137 and "unreachable" not in child.stdout,
                 f"child died with exit code {child.returncode} mid-order; nothing retried the order")
    result.check("breaker", len(open_calls) == 1 and open_calls[0]["trace_id"] == "chaos-kill",
                 "restart detects the unresolved order from the journal "
                 f"({len(open_calls)} requested without outcome) -> reconcile by trace before trading")
    result.check("safe_degradation", exchange.opens() == 0 and exchange.closes() == 1,
                 f"restarted executor resent nothing; exit works (accepted={exit_result.get('accepted', True)})")
    result.check("bounded", elapsed < 60.0, f"kill + recovery in {elapsed:.2f}s")
    result.check("failure_chain", bool(verify.ok) and entries[0]["kind"] == "order"
                 and (entries[0].get("payload") or {}).get("phase") == "requested",
                 f"journal hash chain intact after the kill (ok={verify.ok}, entries={len(entries)}); "
                 "the requested entry names method, symbol and trace")
    return result


def _long_result(workflow_id: str, trace_id: str) -> Any:
    from market_agent.workflow_contracts import (
        Action, DecisionDraft, KnowledgeStatus, TerminalMode, WorkflowResult,
    )

    draft = DecisionDraft(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
                          execute_now=True, entry_price=100.0, stop_price=95.0, decision_confidence=0.8,
                          selected_setup="breakout")
    return WorkflowResult(knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, workflow_id=workflow_id,
                          trace_id=trace_id, terminal_mode=TerminalMode.PLAYBOOK, final_action=Action.LONG,
                          playbook_payload=draft)


def scenario_stale_market_data(workdir: Path) -> ScenarioResult:
    from datetime import datetime, timedelta, timezone

    from market_agent.convergence.governed import GovernedDecisionEngine
    from market_agent.convergence.request_builder import LiveContext, build_workflow_request
    from market_agent.workflow_risk_gate import measure_market_data_freshness

    result = ScenarioResult("stale_market_data")
    calls: List[str] = []

    def runner(request: Any) -> Any:
        calls.append(request.workflow_id)
        return _long_result(request.workflow_id, request.trace_id)

    engine = GovernedDecisionEngine(SimpleNamespace(), runner, canary_fraction=0.05, max_market_data_age_seconds=900.0)
    stale_at = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    stale_context = {"execution_symbol": "BTC", "display_name": "BTC", "current_price": 100.0, "observed_at": stale_at}
    fresh_context = {"execution_symbol": "BTC", "display_name": "BTC", "current_price": 100.0}
    executor = make_executor(workdir, FakeReader(FLAT), exchange := FakeExchange())
    started = time.monotonic()
    with captured_stdout(), _TraceBound("chaos-stale"):
        stale = loop_decision_step(lambda: engine.get_playbook("q", [], "active_periodic_refresh", None, [],
                                                               stale_context, "BTC")[0], executor)
        stale_debug = dict(engine.last_call_debug)
        executor.reader.snapshot = dict(FLAT)
        fresh = loop_decision_step(lambda: engine.get_playbook("q", [], "active_periodic_refresh", None, [],
                                                               fresh_context, "BTC")[0], executor)
        exit_result = exit_step(executor)
    elapsed = time.monotonic() - started
    request = build_workflow_request(LiveContext(trace_id="chaos-stale", reason="active_periodic_refresh",
                                                 symbol="BTC", trade_symbol_context=stale_context,
                                                 captured_at=time.time()), workflow_id="shadow-stale")
    gate = measure_market_data_freshness(request.trade_symbol_context, request_epoch=time.time()).violation()
    result.check("backoff", len(calls) == 1,
                 f"stale snapshot: workflow not run and not retried (runner calls {len(calls)}, the fresh control only)")
    result.check("breaker", stale_debug.get("governed_outcome") == "market_data_stale" and gate == "market_data_stale",
                 f"freshness gate fired in the governed engine ({stale_debug.get('governed_outcome')}) and in the "
                 f"governed risk gate for a shadow request ({gate})")
    result.check("safe_degradation", stale["entry"] is None and fresh["entry"] is not None and exchange.closes() == 1,
                 "no entry from stale data; the fresh control trades through the guard; exit works "
                 f"(accepted={exit_result.get('accepted', True)})")
    result.check("bounded", elapsed < 10.0, f"{elapsed:.2f}s")
    entries = journal_entries(workdir)
    result.check("failure_chain", "market_data_stale" in json.dumps(stale_debug.get("validated_playbook"))
                 and any(e["kind"] == "order" for e in entries),
                 "decision debug names market_data_stale; the control order and the exit are journaled")
    return result


def scenario_event_bus_truncation(workdir: Path) -> ScenarioResult:
    from market_agent.events import EventFileWatcher

    result = ScenarioResult("event_bus_truncation")
    path = workdir / "events" / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime_now_iso()

    def line(item_id: str) -> str:
        return json.dumps({"source": "chaos", "item_id": item_id, "title": f"event {item_id}", "seen_at": now}) + "\n"

    with captured_stdout() as out:
        watcher = EventFileWatcher(path, "beginning", 50, offset_path=workdir / "events" / "offset.json",
                                   dead_letter_path=workdir / "events" / "dead.jsonl",
                                   signing_key=b"0" * 32, require_signature=False)
        path.write_text(line("a") + line("b") + line("c"), encoding="utf-8")
        first = watcher.poll()
        path.write_text(line("a") + '{"source": "chaos", "item_id": "d"', encoding="utf-8")  # truncated + partial
        poll_times: List[float] = []
        partial_polls: List[List[Dict[str, Any]]] = []
        for _ in range(3):
            began = time.perf_counter()
            partial_polls.append(watcher.poll())
            poll_times.append(time.perf_counter() - began)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(', "title": "event d", "seen_at": "' + now + '"}\n' + line("b") + line("e"))
        final = watcher.poll()
    logs = out.getvalue()
    delivered = [item["item_id"] for item in first + [i for batch in partial_polls for i in batch] + final]
    result.check("backoff", all(not batch for batch in partial_polls) and watcher.stats["partial_line_waits"] >= 3,
                 f"partial line left unread on each poll ({watcher.stats['partial_line_waits']} waits), not consumed")
    result.check("breaker", watcher.stats["rotations"] == 1,
                 f"truncation detected once, offset reset (rotations={watcher.stats['rotations']})")
    result.check("safe_degradation", delivered == ["a", "b", "c", "d", "e"] and watcher.stats["duplicates"] >= 2,
                 f"delivered {delivered}: re-read events deduplicated ({watcher.stats['duplicates']}), so no event is "
                 "decided twice and none is lost")
    result.check("bounded", max(poll_times) < 1.0, f"each poll returns ({max(poll_times) * 1000:.1f} ms max)")
    result.check("failure_chain", "events_consumer_file_reset" in logs and '"reason": "truncated"' in logs,
                 "warning events_consumer_file_reset reason=truncated logged with offsets")
    return result


def datetime_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


SCENARIOS: Dict[str, Callable[[Path], ScenarioResult]] = {
    "provider_timeout_storm": scenario_provider_timeout_storm,
    "redis_unavailable": scenario_redis_unavailable,
    "exchange_5xx_timeouts": scenario_exchange_errors,
    "exchange_order_ambiguous": scenario_exchange_ambiguous,
    "process_kill_mid_order": scenario_process_kill_mid_order,
    "stale_market_data": scenario_stale_market_data,
    "event_bus_truncation": scenario_event_bus_truncation,
}


def run_scenario(name: str) -> ScenarioResult:
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=f"chaos-{name}-") as directory:
        workdir = Path(directory)
        with isolated_environment(workdir):
            try:
                result = SCENARIOS[name](workdir)
            except Exception as exc:
                result = ScenarioResult(name, error=f"{type(exc).__name__}: {exc}")
    result.seconds = time.monotonic() - started
    return result


def run_all(names: Optional[List[str]] = None) -> List[ScenarioResult]:
    return [run_scenario(name) for name in (names or list(SCENARIOS))]


def render(results: List[ScenarioResult]) -> str:
    lines = []
    for item in results:
        lines.append(f"{'PASS' if item.passed else 'FAIL'}  {item.name}  ({item.seconds:.2f}s)")
        if item.error:
            lines.append(f"      error: {item.error}")
        for check in CHECKS:
            entry = item.checks.get(check, {"ok": False, "detail": "not evaluated"})
            lines.append(f"      [{'x' if entry['ok'] else ' '}] {check}: {entry['detail']}")
    passed = sum(1 for item in results if item.passed)
    lines.append(f"{passed}/{len(results)} chaos scenarios passed")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m market_agent.convergence.chaos", description="REL-09 chaos suite")
    parser.add_argument("--scenario", action="append", choices=sorted(SCENARIOS), help="Run only these (repeatable)")
    parser.add_argument("--json", action="store_true", help="Print JSON")
    parser.add_argument("--list", action="store_true", help="List scenarios and exit")
    args = parser.parse_args(argv)
    if args.list:
        print("\n".join(SCENARIOS))
        return 0
    results = run_all(args.scenario)
    if args.json:
        print(json.dumps([item.as_dict() for item in results], indent=2, sort_keys=True))
    else:
        print(render(results))
    return 0 if all(item.passed for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
