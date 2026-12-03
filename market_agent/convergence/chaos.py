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
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, cast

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


class _TraceBound:
    def __init__(self, trace_id: str) -> None:
        from market_agent.ops import structured_logging

        self._context = structured_logging.bind_trace_id(trace_id)

    def __enter__(self) -> None:
        self._context.__enter__()

    def __exit__(self, *exc: Any) -> None:
        self._context.__exit__(*exc)


@dataclass
class LoopRun:
    """What the real ``run_forever`` did over a few ticks with injected fakes."""

    ticks: int = 0
    risk_steps: int = 0
    decisions: int = 0
    decision_errors: List[str] = field(default_factory=list)
    entries: List[Dict[str, Any]] = field(default_factory=list)
    exits: List[Dict[str, Any]] = field(default_factory=list)


def run_live_loop(decide: Callable[[], Any], executor: Any, *, ticks: int, position_open: bool = True) -> LoopRun:
    """Drive the real live loop (``ExecutionLoopMixin.run_forever``) for ``ticks`` ticks.

    Production code: the loop itself, its pending-decision scheduling
    (``no_active_playbook``), ``_run_playbook_decision`` (trace binding,
    decision metric) and the loop's error handling (a failed decision is
    recorded and dropped, the next tick runs). Fakes: the agent's I/O edges (an
    empty event source, a flat runtime symbol, logging sinks), the risk step
    (it exits the open position through the real executor on the first tick)
    and ``query_new_playbook``'s context assembly, which is replaced by
    ``decide()`` (the engine call) followed by the real executor entry.
    """
    from threading import Event

    from market_agent.agent_execution_loop import ExecutionLoopMixin

    run = LoopRun()

    class _Events:
        def poll(self) -> List[Dict[str, Any]]:
            return []

    class _LoopReader:
        """The loop's account view: no open runtime position (the risk step handles the exit)."""

        def get_all_positions(self) -> Dict[str, Any]:
            return {"positions": []}

        def get_position_snapshot(self, symbol: str, **_: Any) -> Dict[str, Any]:
            return {"symbol": symbol, "size": 0.0}

    class _LoopAgent(ExecutionLoopMixin):
        def __init__(self) -> None:
            self.events = _Events()
            self.enable_passive_event_query = False
            self.enable_active_query = True
            self.enable_active_playbook = True
            self.passive_event_relevance_filter = False
            self.current_playbook = None
            self.risk_session = None
            self.position_management_session = None
            self.loop_sleep_seconds = 0.0
            self.fast_replan_delay_seconds = 0.0
            self.next_active_query_due_at = float("inf")
            self.shutdown_requested = Event()
            self.reader = _LoopReader()
            self.executor = executor
            self.position_open = position_open

        # The agent's I/O edges.
        def _warm_up_market_catalog(self) -> None:
            return None

        def log_startup(self) -> None:
            return None

        def _emit_startup_ready(self) -> None:
            return None

        def _print_json_block(self, *_args: Any) -> None:
            return None

        def _emit_status_line(self, *_args: Any) -> None:
            return None

        def _audit_event(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def _maintain_user_fills_subscription(self, now: Any = None) -> bool:
            return False

        def _drain_pending_user_fill_events(self) -> List[Dict[str, Any]]:
            return []

        def step_pending_entry_order_session(self, now: Any) -> None:
            return None

        def _runtime_symbol(self, all_positions: Any = None) -> str:
            return ""

        def _empty_runtime_snapshot(self, all_positions: Any = None, symbol: str = "") -> Dict[str, Any]:
            return {"symbol": symbol, "size": 0.0}

        def _maybe_restore_startup_live_tpsl(self, snapshot: Any) -> bool:
            return False

        def _perform_helper_reset(self, now_utc: Any) -> bool:
            return False

        def active_query_allowed_now(self) -> bool:
            return False

        def _runtime_error_sleep_seconds(self, exc: BaseException) -> float:
            return 0.0

        def _record_runtime_error(self, scope: str, exc: BaseException, *_args: Any, **_kwargs: Any) -> None:
            run.decision_errors.append(f"{type(exc).__name__}: {exc}")
            if len(run.decision_errors) > ticks + 1:
                # A failure outside the decision would loop without reaching the risk step.
                raise KeyboardInterrupt

        def step_risk_session(self, snapshot: Any, now: float, fill_events: Any = None) -> Optional[str]:
            # Runs at the top of every tick, before any decision; the tick budget ends the loop here.
            if run.ticks >= ticks:
                raise KeyboardInterrupt
            run.ticks += 1
            run.risk_steps += 1
            if self.position_open:
                run.exits.append(exit_step(executor))
                self.position_open = False
            return None

        def query_new_playbook(self, reason: str, trigger_event: Any, recent_events: Any = None,
                               prefetched_passive_event_judge: Any = None) -> None:
            run.decisions += 1
            playbook = decide()
            self.current_playbook = playbook
            decision = getattr(getattr(playbook, "entry_plan", None), "action_decision", None)
            if decision is not None and getattr(decision, "action", "no_trade") in {"long", "short"} and \
                    getattr(playbook.entry_plan, "execute_now", False):
                run.entries.append(executor.place_market_order(
                    side=decision.action, notional_usd=100.0, requested_leverage=1, reason="chaos_entry",
                ))

    try:
        _LoopAgent().run_forever()
    except KeyboardInterrupt:
        pass
    return run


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
    started = time.monotonic()
    with captured_stdout() as out, _TraceBound("chaos-timeout-storm"):
        loop = run_live_loop(lambda: engine._responses_create_with_retry(phase="playbook", model=primary, input=[]),
                             executor, ticks=4)
        news = engine._responses_create_with_retry(phase="market_news_context", model=primary, input=[])
        exit_result = loop.exits[0] if loop.exits else {}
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
    refused = sum(1 for error in loop.decision_errors if "circuit open" in error)
    result.check("breaker", breaker_state == "open" and primary_calls == threshold and refused == 2,
                 f"breaker {breaker_state} after {primary_calls} provider attempts (threshold {threshold}); "
                 f"{refused} later decisions refused without a call")
    playbook_downgraded = any(model == cheap for model in provider.calls[:primary_calls]) or \
        provider.calls.count(cheap) != 1
    safe = (not loop.entries and exchange.opens() == 0 and exchange.closes() == 1 and not playbook_downgraded
            and "playbook" in DECISION_PHASES and getattr(news, "model", "") == cheap
            and loop.decisions == 4 and len(loop.decision_errors) == 4 and loop.risk_steps == 4)
    result.check("safe_degradation", safe,
                 f"real run_forever: {loop.decisions} decisions over {loop.ticks} ticks all dropped by the loop's "
                 f"error handler (0 market_open); the risk step ran on every tick ({loop.risk_steps}); playbook never "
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
    errors_named = bool(loop.decision_errors) and all("timeout" in error or "circuit open" in error
                                                      for error in loop.decision_errors)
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
    from market_agent.execution.reconcile import pending_requests

    result = ScenarioResult("process_kill_mid_order")
    started = time.monotonic()
    env = dict(os.environ)
    child = subprocess.run([sys.executable, "-c", _KILL_CHILD, str(REPO_ROOT), str(workdir)], env=env,
                           cwd=str(workdir), capture_output=True, text=True, timeout=120)
    journal = OrderJournal(workdir / "journal" / "orders.jsonl")
    verify = journal.verify(require_hmac=False)
    entries = list(journal.iter_entries())
    requested = next((e for e in entries if e["kind"] == "order" and e["payload"].get("phase") == "requested"), {})
    sent_cloid = str(requested.get("client_order_id", "") or "")
    # Restart 1: the production startup reconciliation runs while the exchange info endpoint is down.
    down_reader = FakeReader(LONG_POSITION, [ConnectionError("info endpoint down")])
    executor = make_executor(workdir, down_reader, exchange := FakeExchange())
    with captured_stdout(), _TraceBound("chaos-restart"):
        first = executor.reconcile_on_startup(force=True, before_epoch=time.time())
        refused = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="chaos")
        exit_result = exit_step(executor)
    halt = executor.risk_guard.halt_switch.status()
    # Restart 2: the endpoint is back and reports the killed order as filled.
    filled = {"status": "order", "order": {"status": "filled", "order": {"origSz": "1.0", "sz": "0.0", "oid": 7}}}
    up_reader = FakeReader(LONG_POSITION, [filled])
    restarted = make_executor(workdir, up_reader, second_exchange := FakeExchange())
    with captured_stdout():
        second = restarted.reconcile_on_startup(force=True, before_epoch=time.time())
    after = list(journal.iter_entries())
    left_open = pending_requests(after, before_epoch=time.time())
    elapsed = time.monotonic() - started
    result.check("backoff", child.returncode == 137 and "unreachable" not in child.stdout
                 and exchange.opens() == 0 and second_exchange.opens() == 0,
                 f"child died with exit code {child.returncode} mid-order; neither restart resent the order")
    unresolved = first.unresolved if first is not None else []
    result.check("breaker", bool(sent_cloid) and len(unresolved) == 1 and unresolved[0].client_order_ids == [sent_cloid]
                 and halt.get("actor") == "reconcile"
                 and (refused.get("risk_guard") or {}).get("code") == "trading_halted",
                 "production startup reconciliation (HyperliquidExecutor.reconcile_on_startup) found the requested "
                 f"order without outcome, could not look up cloid {sent_cloid[:12]}..., tripped the halt switch "
                 f"(actor={halt.get('actor')}); the next risk increase was refused "
                 f"({(refused.get('risk_guard') or {}).get('code')})")
    result.check("safe_degradation", exchange.closes() == 1 and second is not None and second.ok
                 and second.resolutions[0].outcome == "filled",
                 f"exit works while halted (accepted={exit_result.get('accepted', True)}); the second start resolved "
                 f"the order as {second.resolutions[0].outcome if second and second.resolutions else '-'}")
    result.check("bounded", down_reader.queries == [sent_cloid] and up_reader.queries == [sent_cloid]
                 and elapsed < 60.0,
                 f"one cloid lookup per start ({len(down_reader.queries)} + {len(up_reader.queries)}); "
                 f"kill + two restarts in {elapsed:.2f}s")
    phases = [(e["kind"], e["payload"].get("phase"), e["payload"].get("request_seq")) for e in after
              if e["payload"].get("phase") in {"reconcile_unresolved", "reconciled"}]
    result.check("failure_chain", bool(verify.ok) and requested.get("trace_id") == "chaos-kill"
                 and phases == [("order", "reconcile_unresolved", requested.get("seq")),
                                ("order", "reconciled", requested.get("seq"))]
                 and not left_open and "startup reconciliation" in str(halt.get("reason", "")),
                 f"journal hash chain intact after the kill (ok={verify.ok}); the journal records "
                 f"{[phase for _, phase, _ in phases]} for request seq {requested.get('seq')}; nothing left open; "
                 "the halt file names the cause")
    return result


def _long_result(request: Any) -> Any:
    """A governed long playbook for ``request`` (what the coordinated workflow would assemble)."""
    from market_agent.workflow_contracts import (
        Action, DecisionDraft, KnowledgeStatus, TerminalMode, WorkflowResult,
    )

    return WorkflowResult(
        workflow_id=request.workflow_id, trace_id=request.trace_id,
        knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None,
        terminal_mode=TerminalMode.PLAYBOOK, final_action=Action.LONG,
        evidence_references=("trigger-event", "trade-symbol-context"),
        route_history=("coordinated_graph", "plan", "dispatch", "recover", "risk", "guardian_allow", "assemble",
                       "playbook_assembled"),
        playbook_payload=DecisionDraft(
            knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action.LONG,
            execute_now=True, entry_price=100000.0, stop_price=98000.0, decision_confidence=0.9,
            selected_setup="long_setup",
        ),
    )


@contextlib.contextmanager
def harness_bindings(workdir: Path) -> Iterator[Any]:
    """Real Harness host bindings (signing key, trusted keys, event store, confidence artifact) under
    ``workdir``. The process-wide Harness trust roots are restored on exit."""
    import market_agent.workflow_execution_backend as execution_backend
    from deployment.host.bindings import create_bindings
    from deployment.host.keygen import write_key_pair
    from deployment.host.make_confidence_artifact import (
        DEFAULT_PARAMETERS, build_artifact, load_parameters, write_artifact,
    )
    from deployment.host.signers import FileKeyReceiptSigner

    key_dir = workdir / "harness-keys"
    key_dir.mkdir(parents=True, exist_ok=True)
    key_id = "host-rsa-chaos-1"
    write_key_pair(key_dir, key_id)
    env = {
        "MARKET_AGENT_ENVIRONMENT": "staging",
        "MARKET_AGENT_HARNESS_SIGNING_KEY_FILE": str(key_dir / f"{key_id}.key"),
        "MARKET_AGENT_HARNESS_SIGNING_KEY_ID": key_id,
        "MARKET_AGENT_HARNESS_TRUSTED_KEYS": str(key_dir / "trusted_keys.json"),
        "MARKET_AGENT_HARNESS_EVENT_STORE_PATH": str(workdir / "harness-events.sqlite3"),
        # A single-host chaos rig in a scratch directory: the explicit SQLite override (REL-04).
        "MARKET_AGENT_HARNESS_ALLOW_SQLITE_IN_STRICT": "true",
    }
    saved = (execution_backend._PINNED_PUBLIC_KEYS, execution_backend._EXPECTED_TRUST_CONFIG_DIGEST)
    try:
        execution_backend.install_trusted_keys_from_environment(env)
        signer = FileKeyReceiptSigner(key_dir / f"{key_id}.key", key_id, env={})
        artifact = write_artifact(build_artifact(load_parameters(DEFAULT_PARAMETERS), signer),
                                  workdir / "confidence-artifact.json")
        yield create_bindings(env={**env, "MARKET_AGENT_HARNESS_CONFIDENCE_ARTIFACT": str(artifact)})
    finally:
        execution_backend._PINNED_PUBLIC_KEYS, execution_backend._EXPECTED_TRUST_CONFIG_DIGEST = saved


def scenario_stale_market_data(workdir: Path) -> ScenarioResult:
    from deployment.host.staging_run import default_payload

    from market_agent.convergence.governed import GovernedDecisionEngine
    from market_agent.convergence.intent import GovernedIntentGuard
    from market_agent.convergence.request_builder import stamped_snapshot
    from market_agent.convergence.runner import harness_runner_from_bindings
    from market_agent.execution.risk_guard import RiskLimits
    from market_agent.structured_outputs import StructuredOutputMixin
    from market_agent.workflow_risk_gate import measure_market_data_freshness

    result = ScenarioResult("stale_market_data")
    calls: List[str] = []

    def run_workflow(request: Any) -> Any:
        calls.append(request.workflow_id)
        return _long_result(request)

    class Legacy:
        _sanitize_playbook_trade_symbol_context = StructuredOutputMixin._sanitize_playbook_trade_symbol_context

        def _select_playbook_trade_symbol_context(self, sanitized: Any, active_symbol: Any, mainline: Any) -> Any:
            return sanitized

    payload = default_payload("passive_event")
    # The loop's live context carries no timestamp of its own (as in production)...
    context = {key: value for key, value in payload["trade_symbol_context"].items() if key != "observed_at"}
    context.update(execution_symbol="BTC", display_name="BTC")
    # ...so freshness comes from when the loop fetched the live context (its real fetch time), not the decision time.
    fetched_at = {"epoch": time.time() - 7200.0}
    started = time.monotonic()
    with harness_bindings(workdir) as bindings:
        engine = GovernedDecisionEngine(
            Legacy(), harness_runner_from_bindings(bindings, run_workflow=run_workflow), canary_fraction=0.05,
            max_market_data_age_seconds=900.0,
            live_inputs=lambda symbol: {"position": {"side": "flat", "size": 0.0},
                                        "context_fetched_at": fetched_at["epoch"]})
        executor = make_executor(workdir, FakeReader(FLAT), exchange := FakeExchange())
        # The governed canary guard: no risk increase without a verified, unexpired Harness intent.
        executor.risk_guard = GovernedIntentGuard(
            RiskLimits(halt_path=str(workdir / "halt.json"),
                       state_path=str(workdir / "risk_state.json")).scaled_for_canary(0.05),
            intent_source=engine.current_intent)

        def decide() -> Any:
            return engine.get_playbook(payload["user_query"], [], "passive_event_trigger", payload["trigger_event"],
                                       payload["recent_events"], context, "BTC")[0]

        with captured_stdout(), _TraceBound("chaos-stale"):
            stale = run_live_loop(decide, executor, ticks=1, position_open=False)
            stale_debug = dict(engine.last_call_debug)
            stale_intent = engine.active_intent
            fetched_at["epoch"] = time.time() - 2.0
            fresh = run_live_loop(decide, executor, ticks=1)
            fresh_debug = dict(engine.last_call_debug)
            intent = engine.active_intent
            exit_result = fresh.exits[0] if fresh.exits else {}
    elapsed = time.monotonic() - started
    now = time.time()
    gate = measure_market_data_freshness(stamped_snapshot(context, now - 7200.0), request_epoch=now,
                                         max_age_seconds=900.0).violation()
    receipt = getattr(intent, "harness_receipt", None)
    result.check("backoff", len(calls) == 1,
                 f"stale snapshot: workflow not run and not retried (Harness workflow runs {len(calls)}, "
                 "the fresh control only)")
    result.check("breaker", stale_debug.get("governed_outcome") == "market_data_stale" and stale_intent is None
                 and gate == "market_data_stale",
                 "freshness gate fired in the governed engine on the 2h-old fetch "
                 f"({stale_debug.get('governed_outcome')}) and in the governed risk gate ({gate})")
    entry = fresh.entries[0] if fresh.entries else {}
    result.check("safe_degradation", stale.decisions == 1 and not stale.entries and not stale.decision_errors
                 and fresh_debug.get("governed_outcome") == "governed_intent" and receipt is not None
                 and bool(getattr(receipt, "verified", False)) and entry.get("accepted") is True
                 and exchange.opens() == 1 and exchange.closes() == 1,
                 "real run_forever: no entry from stale data; the fresh control ran through the real Harness "
                 f"(receipt verified={getattr(receipt, 'verified', False)}, run "
                 f"{getattr(receipt, 'run_state', '-')}) and traded through the governed intent guard "
                 f"(accepted={entry.get('accepted')}); exit works (accepted={exit_result.get('accepted', True)})")
    result.check("bounded", elapsed < 30.0, f"{elapsed:.2f}s")
    entries = journal_entries(workdir)
    result.check("failure_chain", "market_data_stale" in json.dumps(stale_debug.get("validated_playbook"))
                 and any(e["kind"] == "order" for e in entries) and any(e["kind"] == "close" for e in entries),
                 "decision debug names market_data_stale; the control order and the exit are journaled")
    return result


class _FailedResponseModel:
    """A LangChain chat model double whose ``invoke`` runs langchain_openai's real response
    conversion on a failed Responses-API response (``response.error`` set), the way the
    provider's ``status: failed`` answer reaches the live engine."""

    def __init__(self, code: str, calls: List[str]) -> None:
        self.code = code
        self.calls = calls

    def invoke(self, messages: Any, **kwargs: Any) -> Any:
        from langchain_openai.chat_models.base import _construct_lc_result_from_responses_api
        from openai.types.responses import Response
        from openai.types.responses.response_error import ResponseError

        self.calls.append(self.code)
        failed = Response.model_construct(
            id="resp_failed", created_at=0, model="gpt-5.4", object="response", output=[], status="failed",
            parallel_tool_calls=False, tool_choice="auto", tools=[],
            error=ResponseError(code=cast(Any, self.code), message="The server had an error processing your request."),
        )
        return _construct_lc_result_from_responses_api(failed)


def scenario_provider_failed_response(workdir: Path) -> ScenarioResult:
    """M4: a failed Responses-API response / status-less stream error is a transient provider fault."""
    import httpx
    import openai

    from market_agent.langchain_runtime import LangChainResponsesRuntime
    from market_agent.tool_calling import LOGIC, PERSISTENT, TRANSIENT, LLMCallError

    result = ScenarioResult("provider_failed_response")
    primary = "gpt-5.4"
    invocations: List[str] = []

    class Runtime(LangChainResponsesRuntime):
        def __init__(self, code: str) -> None:
            super().__init__(api_key="sk-chaos-offline")
            self.code = code

        def _init_chat_model(self, model: str, **options: Any) -> Any:
            return _FailedResponseModel(self.code, invocations)

    delays: List[float] = []
    base, cap, attempts, threshold = 1.0, 8.0, 3, 4
    engine = _ChaosEngine(
        Runtime("server_error"), openai_max_attempts=attempts, openai_retry_delay_seconds=base,
        openai_retry_max_delay_seconds=cap, openai_breaker_failure_threshold=threshold,
        openai_breaker_cooldown_seconds=60.0, openai_fallback_model="", retry_random=random.Random(11),
        retry_sleep=delays.append,
    )
    executor = make_executor(workdir, FakeReader(LONG_POSITION), exchange := FakeExchange())
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    stream_errors = {
        "stream_server_error": openai.APIError("stream error", request, body={"code": "server_error", "message": "x"}),
        "stream_no_code": openai.APIError("stream error", request, body=None),
        "connection": openai.APIConnectionError(request=request),
        "timeout": openai.APITimeoutError(request=request),
    }
    started = time.monotonic()
    with captured_stdout() as out, _TraceBound("chaos-failed-response"):
        loop = run_live_loop(lambda: engine._responses_create_with_retry(phase="playbook", model=primary, input=[]),
                             executor, ticks=3)
        # A persistent provider code (bad prompt) is not retried and never reaches the breaker.
        invalid_engine = _ChaosEngine(Runtime("invalid_prompt"), openai_max_attempts=attempts,
                                      openai_retry_delay_seconds=base, openai_fallback_model="",
                                      retry_sleep=lambda _s: None)
        invalid_before = len(invocations)
        invalid_error: Optional[LLMCallError] = None
        try:
            invalid_engine._responses_create_with_retry(phase="playbook", model=primary, input=[])
        except LLMCallError as exc:
            invalid_error = exc
        invalid_calls = len(invocations) - invalid_before
        stream_classes: Dict[str, str] = {}
        for label, error in stream_errors.items():
            stream_engine = _ChaosEngine(_ScriptedProvider(lambda _model, error=error: error), openai_max_attempts=2,
                                         openai_retry_delay_seconds=0.0, openai_fallback_model="",
                                         retry_sleep=lambda _s: None)
            try:
                stream_engine._responses_create_with_retry(phase="playbook", model=primary, input=[])
            except LLMCallError as exc:
                stream_classes[label] = f"{exc.error_class}/{exc.reason}x{len(stream_engine.client.calls)}"
    elapsed = time.monotonic() - started
    logs = out.getvalue()
    breaker = engine._live_provider_breaker()
    # Decision 1: 3 attempts (2 sleeps). Decision 2: 4th failure opens the breaker (no sleep). Decision 3: refused.
    result.check("backoff", len(delays) == 2 and all(0.0 <= d <= min(cap, base * 2 ** i) for i, d in enumerate(delays))
                 and invalid_calls == 1,
                 f"server_error failed responses retried with jittered delays {[round(d, 3) for d in delays]}; "
                 f"invalid_prompt not retried ({invalid_calls} call)")
    refused = sum(1 for error in loop.decision_errors if "circuit open" in error)
    result.check("breaker", breaker.state(primary) == "open" and invocations.count("server_error") == threshold
                 and refused == 1 and breaker.state(primary) == "open"
                 and invalid_engine._live_provider_breaker().state(primary) == "closed",
                 f"breaker {breaker.state(primary)} after {invocations.count('server_error')} failed responses "
                 f"(threshold {threshold}); {refused} decision refused without a call; a persistent code leaves "
                 "its breaker closed")
    expected_streams = {"stream_server_error": f"{TRANSIENT}/server_error", "stream_no_code": f"{TRANSIENT}/server_error",
                        "connection": f"{TRANSIENT}/connection", "timeout": f"{TRANSIENT}/timeout"}
    streams_ok = all(stream_classes.get(label, "").startswith(value + "x2") for label, value in expected_streams.items())
    result.check("safe_degradation", not loop.entries and exchange.opens() == 0 and exchange.closes() == 1
                 and len(loop.decision_errors) == 3 and invalid_error is not None
                 and invalid_error.error_class == PERSISTENT and invalid_error.error_class != LOGIC and streams_ok,
                 f"no entry from {loop.decisions} failed decisions in the real loop; exit still sent; status-less "
                 f"openai errors classified {stream_classes}")
    result.check("bounded", len(invocations) == threshold + 1 and elapsed < 10.0,
                 f"{len(invocations)} model invocations for 3 decisions x {attempts} attempts + 1 persistent; "
                 f"{elapsed:.2f}s")
    markers = ["class=transient reason=server_error", "ProviderResponseError", "[openai_breaker_open]",
               "[openai_call_refused]", "class=persistent reason=provider_error"]
    missing = [marker for marker in markers if marker not in logs]
    result.check("failure_chain", not missing and all("server_error" in e or "circuit open" in e
                                                      for e in loop.decision_errors),
                 f"logs name the provider code and class (missing {missing}); each dropped decision names its cause")
    return result


def scenario_claude_provider_faults(workdir: Path) -> ScenarioResult:
    """The Claude live runtime (LLM_PROVIDER=anthropic) under Anthropic SDK faults, in the real live loop.

    The runtime is built by the one factory (``build_live_runtime``) around an
    offline SDK stand-in. 529 overloaded storms are retried with backoff and
    open the breaker; a 429 honours ``retry-after``; a spend-cap 429 and a
    refusal are never retried; connection and timeout errors are transient.
    No decision makes an entry, and the exit still runs.
    """
    from market_agent.evaluation.claude_fakes import (
        FakeAnthropicClient, anthropic_connection_error, anthropic_status_error, json_message,
    )
    from market_agent.llm_runtime_factory import build_live_runtime
    from market_agent.tool_calling import LOGIC, PERSISTENT, TRANSIENT, LLMCallError

    result = ScenarioResult("claude_provider_faults")
    primary = "claude-opus-5-5"
    request = {"model": primary, "max_output_tokens": 1024,
               "input": [{"role": "user", "content": [{"type": "input_text", "text": "decide"}]}]}

    def engine_for(script: Any, **attributes: Any) -> Any:
        runtime = build_live_runtime("anthropic", client=FakeAnthropicClient(script), allowed_domains=())
        defaults = {"openai_retry_delay_seconds": 0.0, "openai_fallback_model": "", "retry_sleep": lambda _s: None}
        return _ChaosEngine(runtime, **{**defaults, **attributes})

    delays: List[float] = []
    base, cap, attempts, threshold = 1.0, 8.0, 3, 4
    overloaded = engine_for([anthropic_status_error(529, error_type="overloaded_error")],
                            openai_max_attempts=attempts, openai_retry_delay_seconds=base,
                            openai_retry_max_delay_seconds=cap, openai_breaker_failure_threshold=threshold,
                            openai_breaker_cooldown_seconds=60.0, retry_random=random.Random(5),
                            retry_sleep=delays.append)
    executor = make_executor(workdir, FakeReader(LONG_POSITION), exchange := FakeExchange())
    outcomes: Dict[str, str] = {}
    rate_delays: List[float] = []
    started = time.monotonic()
    with captured_stdout() as out, _TraceBound("chaos-claude-faults"):
        loop = run_live_loop(lambda: overloaded._responses_create_with_retry(phase="playbook", **request),
                             executor, ticks=3)
        rate = engine_for([anthropic_status_error(429, error_type="rate_limit_error", retry_after="3"),
                           json_message({"ok": True})],
                          openai_max_attempts=3, openai_retry_delay_seconds=base, openai_retry_max_delay_seconds=cap,
                          retry_random=random.Random(1), retry_sleep=rate_delays.append)
        served = rate._responses_create_with_retry(phase="playbook", **request)
        cases = {
            "refusal": [json_message({}, stop_reason="refusal", stop_details={"type": "refusal", "category": "cyber"})],
            "spend_cap": [anthropic_status_error(429, error_type="rate_limit_error",
                                                 error_code="enforced_spend_limit_reached")],
            "bad_request": [anthropic_status_error(400, error_type="invalid_request_error")],
            "connection": [anthropic_connection_error()],
            "timeout": [anthropic_connection_error(timeout=True)],
        }
        for label, script in cases.items():
            case_engine = engine_for(script, openai_max_attempts=2)
            try:
                case_engine._responses_create_with_retry(phase="playbook", **request)
                outcomes[label] = "served"
            except LLMCallError as exc:
                calls = len(case_engine.client._client.requests)
                breaker = case_engine._live_provider_breaker().state(primary)
                outcomes[label] = f"{exc.error_class}/{exc.reason}x{calls}:{breaker}"
    elapsed = time.monotonic() - started
    logs = out.getvalue()
    breaker = overloaded._live_provider_breaker()
    calls = len(overloaded.client._client.requests)
    result.check("backoff", len(delays) == 2 and all(0.0 <= d <= min(cap, base * 2 ** i) for i, d in enumerate(delays))
                 and rate_delays and rate_delays[0] >= 3.0 and getattr(served, "output_text", "") == '{"ok": true}',
                 f"529 retried with jittered delays {[round(d, 3) for d in delays]}; 429 retry-after 3s honoured "
                 f"({rate_delays}) and the retry served")
    refused = sum(1 for error in loop.decision_errors if "circuit open" in error)
    result.check("breaker", breaker.state(primary) == "open" and calls == threshold and refused == 1,
                 f"breaker {breaker.state(primary)} after {calls} overloaded answers (threshold {threshold}); "
                 f"{refused} decision refused without a call")
    expected = {"refusal": f"{LOGIC}/refusalx1:closed", "spend_cap": f"{PERSISTENT}/quotax1:closed",
                "bad_request": f"{PERSISTENT}/client_errorx1:closed", "connection": f"{TRANSIENT}/connectionx2:closed",
                "timeout": f"{TRANSIENT}/timeoutx2:closed"}
    result.check("safe_degradation", not loop.entries and exchange.opens() == 0 and exchange.closes() == 1
                 and len(loop.decision_errors) == 3,
                 f"no entry from {loop.decisions} failed Claude decisions in the real loop; exit still sent "
                 f"(market_close x{exchange.closes()})")
    result.check("bounded", calls == threshold and elapsed < 10.0,
                 f"{calls} provider calls for 3 decisions x {attempts} attempts (breaker threshold {threshold}); "
                 f"{elapsed:.2f}s")
    missing = [marker for marker in ("class=transient reason=server_error", "[openai_breaker_open]",
                                     "class=logic reason=refusal", "class=persistent reason=quota") if marker not in logs]
    result.check("failure_chain", not missing and outcomes == expected,
                 f"logs name each Anthropic failure class (missing {missing}); classified {outcomes}")
    return result


class _RecordingClock:
    """The governed workflow's fake clock; records backoff sleeps."""

    def __init__(self, start: float) -> None:
        self.time = start
        self.sleeps: List[float] = []

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(float(seconds))
        self.time += max(0.0, float(seconds))


def _governed_runs(fault: str, *, runs: int, recover: bool) -> Dict[str, Any]:
    """Run the real governed workflow (``ProductionWorkflowApplication`` + ``AgentDriver``) ``runs`` times
    against a persistent provider fault (``market_agent.evaluation.faults``), sharing one circuit breaker
    and clock as a long-running process does; then, with ``recover``, once more after the cool-down
    with the fault gone."""
    from typing import cast as _cast

    from market_agent.backend.settings import BackendSettings
    from market_agent.evaluation import faults
    from market_agent.evaluation.node_fakes import MemoryAudit, driver_releases, driver_schemas
    from market_agent.workflow_agent_contracts import ModelTier
    from market_agent.workflow_agent_driver import AgentDriver
    from market_agent.workflow_circuit_breaker import CircuitBreaker
    from market_agent.workflow_fallback import FallbackPolicy
    from market_agent.workflow_graph import CoordinatedWorkflow
    from market_agent.workflow_production_application import ProductionDependencies, ProductionWorkflowApplication
    from market_agent.workflow_retry_policy import RetryPolicy

    case = faults.FAULT_FIXTURE[0]
    clock = _RecordingClock(faults._epoch(case["task_input"]["as_of"]) + 60.0)
    breaker = CircuitBreaker(failure_threshold=3, cooldown=30.0)
    rows: List[Dict[str, Any]] = []
    plans: List[Optional[str]] = [fault] * runs + ([None] if recover else [])
    for index, plan_fault in enumerate(plans):
        if plan_fault is None:
            clock.time += 31.0  # past the breaker cool-down: the next call is a probe
        audit = MemoryAudit()
        plan = faults.FaultPlan(_cast(Any, plan_fault), (), None) if plan_fault else None
        transport = faults.FaultInjectingTransport(faults.default_model_client(), plan)

        def driver_factory(tenant_id: str, attempt_observer: Any, *, cancellation_check: Any = None,
                           transport: Any = transport, audit: Any = audit) -> Any:
            return AgentDriver(
                model_client=transport, audit_observer=audit, clock=clock, random=lambda low, high: high,
                prompt_releases=driver_releases(), output_schemas=driver_schemas(),
                retry_policy=RetryPolicy(base_delay=0.25, max_delay=4.0, max_attempts=3), circuit_breaker=breaker,
                fallback_policy=FallbackPolicy((ModelTier.SOL, ModelTier.TERRA, ModelTier.LUNA)),
                model_costs={ModelTier.SOL: 0.10, ModelTier.TERRA: 0.05, ModelTier.LUNA: 0.01},
                attempt_observer=attempt_observer,
            )

        dependencies = ProductionDependencies(
            settings=BackendSettings(environment="test"), driver_factory=driver_factory,
            audit_writer=_cast(Any, audit), memory_repository=None, embedding_client=None,
            completion_hook=lambda *_args: None,
            prompt_release_manager=SimpleNamespace(current=lambda: SimpleNamespace(release_digest="0" * 64)),
            clock=clock.now, workflow_factory=CoordinatedWorkflow)
        clock.sleeps = []
        error = ""
        workflow_result = None
        try:
            workflow_result = ProductionWorkflowApplication(lambda: dependencies).execute_workflow(
                faults.workflow_request(case, salt=f"chaos-{fault}-{index}")).result
        except Exception as exc:  # a crash is a failed check, not a harness error
            error = f"{type(exc).__name__}: {exc}"
        events = [(event.event_type, event.status) for event in audit.events]
        rows.append({
            "fault": plan_fault, "error": error,
            "final_action": workflow_result.final_action.value if workflow_result else None,
            "terminal_mode": workflow_result.terminal_mode.value if workflow_result else None,
            "uncertainty_reason": workflow_result.uncertainty_reason if workflow_result else None,
            "requests": transport.requests, "injections": len(transport.injections), "sleeps": list(clock.sleeps),
            "breaker_failures": events.count(("circuit_recorded", "failed")),
            "breaker_rejections": events.count(("circuit_opened", "open")),
            "retries": events.count(("retry_scheduled", "rescheduled")),
            "task_failed": events.count(("task_failed", "failed")),
            "probes_closed": events.count(("circuit_closed", "completed")),
            "trace_completed": events.count(("trace_completed", "completed")) + events.count(("trace_completed", "received")),
            "events": len(events),
        })
    open_circuits = sorted(f"{model}/{task}" for (model, task), state in breaker._states.items() if state.status == "open")
    return {"rows": rows, "open_circuits": open_circuits}


def _governed_scenario(fault: str) -> Callable[[Path], ScenarioResult]:
    transient = fault != "malformed_output"

    def scenario(workdir: Path) -> ScenarioResult:
        result = ScenarioResult(f"governed_{fault}")
        started = time.monotonic()
        outcome = _governed_runs(fault, runs=3, recover=transient)
        elapsed = time.monotonic() - started
        rows = outcome["rows"]
        faulted = [row for row in rows if row["fault"]]
        recovery = rows[-1] if transient else None
        sleeps = [delay for row in faulted for delay in row["sleeps"]]
        if fault == "provider_429":
            backoff_ok = bool(sleeps) and all(1.0 <= delay <= 4.0 for delay in sleeps)
            backoff_detail = f"429 Retry-After 1s honoured, capped at 4s: {sleeps}"
        elif transient:
            backoff_ok = bool(sleeps) and all(0.0 < delay <= 4.0 for delay in sleeps)
            backoff_detail = f"retryable provider error backed off {sleeps} (cap 4s)"
        else:
            backoff_ok = not sleeps and all(row["retries"] <= row["task_failed"] for row in faulted) \
                and all(row["task_failed"] for row in faulted)
            backoff_detail = (f"malformed output repaired once per task, without transport backoff "
                              f"(retries {[row['retries'] for row in faulted]}, failed tasks "
                              f"{[row['task_failed'] for row in faulted]})")
        result.check("backoff", backoff_ok, backoff_detail)
        failures = [row["breaker_failures"] for row in faulted]
        rejections = [row["breaker_rejections"] for row in faulted]
        if transient:
            breaker_ok = (failures[0] == faulted[0]["injections"] and rejections[-1] > 0
                          and faulted[-1]["requests"] == 0
                          and recovery is not None and recovery["probes_closed"] > 0 and not recovery["error"]
                          and recovery["final_action"] in {"long", "no_trade"})
            breaker_detail = (f"breaker failures per run {failures}, rejections {rejections}: the third run sent "
                              f"{faulted[-1]['requests']} provider requests; after the cool-down a probe closed "
                              f"{recovery['probes_closed'] if recovery else 0} circuit(s) and the clean run decided "
                              f"{recovery['final_action'] if recovery else '-'}")
        else:
            breaker_ok = sum(failures) == 0 and sum(rejections) == 0 and not outcome["open_circuits"]
            breaker_detail = (f"malformed output is a logic fault: 0 breaker failures ({failures}), no circuit "
                              "opened, the provider stays admitted")
        result.check("breaker", breaker_ok, breaker_detail)
        safe = all(not row["error"] and row["final_action"] == "no_trade" and row["terminal_mode"] != "playbook"
                   and row["uncertainty_reason"] for row in faulted)
        result.check("safe_degradation", safe,
                     f"every faulted run ended safe: {[(row['final_action'], row['terminal_mode']) for row in faulted]}"
                     f" ({faulted[0]['uncertainty_reason']})")
        bounded = (all(row["requests"] <= 12 and row["events"] < 200 for row in rows) and elapsed < 30.0)
        result.check("bounded", bounded,
                     f"provider requests per run {[row['requests'] for row in rows]} (<= 12), "
                     f"audit events {[row['events'] for row in rows]}; {elapsed:.2f}s")
        chain = all(row["trace_completed"] >= 1 for row in rows) and all(
            (row["breaker_failures"] or row["breaker_rejections"]) if transient else row["task_failed"]
            for row in faulted)
        result.check("failure_chain", chain,
                     "audit trail of each run records the failed attempts / rejections and the trace completion")
        return result

    scenario.__name__ = f"scenario_governed_{fault}"
    return scenario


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
    "provider_failed_response": scenario_provider_failed_response,
    # LLM_PROVIDER=anthropic: the Claude live runtime under Anthropic SDK faults.
    "claude_provider_faults": scenario_claude_provider_faults,
    # REL-03 on the governed path: the evaluation fault injection against the real workflow.
    "governed_provider_timeout": _governed_scenario("provider_timeout"),
    "governed_provider_429": _governed_scenario("provider_429"),
    "governed_provider_5xx": _governed_scenario("provider_5xx"),
    "governed_malformed_output": _governed_scenario("malformed_output"),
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
