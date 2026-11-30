"""Shadow bridge: run the governed workflow beside the legacy engine, never executing it.

The live loop calls :meth:`ShadowBridge.submit` with a :class:`LiveContext`
after each legacy decision. ``submit`` copies nothing heavy, never blocks
(``put_nowait`` on a bounded queue; a full queue drops the job and counts it)
and never raises, so the main loop and the risk step are never delayed by
the governed workflow.

Background worker(s) then, for each job:

1. check the shadow budget (daily USD, runs per hour) and the runner breaker
   (consecutive runner failures open it for a cool-down);
2. build the governed ``WorkflowRequest`` from the same live context;
3. run the governed workflow with a hard timeout, under the job's trace id;
4. journal the legacy decision (``legacy_decision``) and the governed intent
   (``shadow_intent``, ``executed: false``) for the same trace;
5. write the comparison row (agreement, direction, entry/stop deltas,
   confidence, latency, cost, mark price at decision time).

An outcome thread fills the +1h/+4h/+24h marks with the reader.

There is no code path from here to an executor: the bridge holds no executor,
gateway or key, and the governed output is only ever journaled and stored.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Callable, Dict, List, Optional

from market_agent.convergence import decisions
from market_agent.convergence.config import SHADOW, ShadowSettings
from market_agent.convergence.request_builder import (
    LiveContext,
    build_workflow_request,
    prepare_trade_context,
    workflow_id_for,
)
from market_agent.convergence.runner import GovernedRun, Runner, normalise_run
from market_agent.convergence.store import ComparisonStore, record_due_outcomes
from market_agent.ops import budget_ledger, rate_limit, structured_logging, trader_metrics
from market_agent.ops.replay import capture as replay_capture
from market_agent.utils import safe_float

_logger = logging.getLogger("market_agent.convergence.bridge")
_STOP = object()


class ShadowBudget:
    """Own budget of the shadow workflow, separate from the live engine's."""

    def __init__(self, *, daily_usd: float, max_runs_per_hour: int, clock: Callable[[], float] = time.time) -> None:
        self.daily_usd = max(0.0, float(daily_usd))
        self.max_runs_per_hour = max(0, int(max_runs_per_hour))
        self._clock = clock
        self._lock = threading.Lock()
        self._day = ""
        self._spent = 0.0
        self._runs: List[float] = []

    def _today(self) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(self._clock()))

    def admit(self) -> str:
        """"" when a run may start, else the reason it may not."""
        with self._lock:
            now = self._clock()
            if self._today() != self._day:
                self._day, self._spent = self._today(), 0.0
            self._runs = [stamp for stamp in self._runs if now - stamp < 3600.0]
            if self.daily_usd > 0 and self._spent >= self.daily_usd:
                return "daily_budget_exhausted"
            if self.max_runs_per_hour > 0 and len(self._runs) >= self.max_runs_per_hour:
                return "hourly_run_limit"
            self._runs.append(now)
            return ""

    def charge(self, cost_usd: Optional[float]) -> None:
        if cost_usd is None:
            return
        with self._lock:
            self._spent += max(0.0, float(cost_usd))

    @property
    def spent_today(self) -> float:
        with self._lock:
            return self._spent


class RunnerBreaker:
    """Opens after ``threshold`` consecutive runner failures; one probe after the cool-down."""

    def __init__(self, *, threshold: int, cooldown_seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        self.threshold = max(1, int(threshold))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self._clock = clock
        self._lock = threading.Lock()
        self.failures = 0
        self.opened_at: Optional[float] = None
        self.open_count = 0

    def allow(self) -> bool:
        with self._lock:
            if self.opened_at is None:
                return True
            return self._clock() >= self.opened_at + self.cooldown_seconds

    def record(self, success: bool) -> bool:
        """True when this failure opened the breaker."""
        with self._lock:
            if success:
                self.failures, self.opened_at = 0, None
                return False
            self.failures += 1
            if self.failures >= self.threshold:
                was_open = self.opened_at is not None
                self.opened_at = self._clock()
                if not was_open:
                    self.open_count += 1
                    return True
            return False

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self.opened_at is not None


def _context_mark(context: LiveContext) -> Optional[float]:
    if context.mark_price:
        return safe_float(context.mark_price, None)
    snapshot = context.trade_symbol_context or {}
    for key in ("current_price", "mid_price", "mark_price", "price"):
        value = safe_float(snapshot.get(key), None) if hasattr(snapshot, "get") else None
        if value is not None and value > 0:
            return value
    return None


class ShadowBridge:
    def __init__(
        self,
        runner: Runner,
        *,
        settings: Optional[ShadowSettings] = None,
        store: Optional[ComparisonStore] = None,
        journal: Any = None,
        price_of: Optional[Callable[[str], Optional[float]]] = None,
        clock: Callable[[], float] = time.time,
        decision_source: str = SHADOW,
        snapshot_builder: Optional[Callable[[str], Any]] = None,
        position_of: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    ) -> None:
        self.settings = settings or ShadowSettings()
        self.runner = runner
        # Built in the worker, never on the main loop: the AGT-02 market
        # snapshot and the live position when the loop did not record one.
        self.snapshot_builder = snapshot_builder
        self.position_of = position_of
        self.store = store if store is not None else ComparisonStore(self.settings.store_path)
        self._journal = journal
        self.price_of = price_of
        self.clock = clock
        self.decision_source = decision_source
        self.budget = ShadowBudget(daily_usd=self.settings.daily_budget_usd,
                                   max_runs_per_hour=self.settings.max_runs_per_hour, clock=clock)
        self.breaker = RunnerBreaker(threshold=self.settings.runner_failure_threshold,
                                     cooldown_seconds=self.settings.runner_cooldown_seconds)
        self._queue: "queue.Queue[Any]" = queue.Queue(maxsize=max(1, self.settings.queue_size))
        self._stop = threading.Event()
        self._threads: List[threading.Thread] = []
        self._run_pool = ThreadPoolExecutor(max_workers=max(1, self.settings.workers), thread_name_prefix="shadow-run")
        self._sequence = 0
        self._sequence_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self.stats: Dict[str, int] = {
            "submitted": 0, "dropped_queue_full": 0, "dropped_stopped": 0, "processed": 0, "completed": 0,
            "failed": 0, "timeouts": 0, "budget_skipped": 0, "breaker_skipped": 0, "journal_failures": 0,
            "store_failures": 0, "fanout_dropped": 0,
        }
        self._pending = 0

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> "ShadowBridge":
        if self._threads:
            return self
        for index in range(max(1, self.settings.workers)):
            thread = threading.Thread(target=self._work, name=f"shadow-worker-{index}", daemon=True)
            thread.start()
            self._threads.append(thread)
        if self.price_of is not None:
            outcome = threading.Thread(target=self._outcome_loop, name="shadow-outcomes", daemon=True)
            outcome.start()
            self._threads.append(outcome)
        _logger.info("shadow bridge started (workers=%s queue=%s)", self.settings.workers, self.settings.queue_size)
        return self

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        for _ in self._threads:
            try:
                self._queue.put_nowait(_STOP)
            except queue.Full:
                break
        deadline = time.monotonic() + max(0.0, timeout)
        for thread in self._threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        self._run_pool.shutdown(wait=False, cancel_futures=True)
        self._threads = []

    def drain(self, timeout: float = 10.0) -> bool:
        """Wait until the queue is empty and no job is running (tests and the chaos suite)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self._stats_lock:
                if self._pending <= 0:
                    return True
            time.sleep(0.01)
        return False

    def _count(self, name: str, value: int = 1) -> None:
        with self._stats_lock:
            self.stats[name] = self.stats.get(name, 0) + value

    # ------------------------------------------------------------------ main-loop side

    def submit(self, context: LiveContext) -> bool:
        """Queue one shadow job. Never blocks and never raises; False when dropped."""
        try:
            if self._stop.is_set():
                self._count("dropped_stopped")
                return False
            if not context.captured_at:
                context.captured_at = self.clock()
            with self._stats_lock:
                self._queue.put_nowait(context)
                self._pending += 1
                self.stats["submitted"] += 1
            return True
        except queue.Full:
            self._count("dropped_queue_full")
            trader_metrics.record_error("shadow_queue_full")
            _logger.warning("shadow queue full; dropped job for trace %s", getattr(context, "trace_id", ""))
            return False
        except Exception:  # pragma: no cover - defensive: the main loop must never see an error from here
            return False

    # ------------------------------------------------------------------ worker side

    def _work(self) -> None:
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is _STOP:
                break
            try:
                self.process(item)
            except Exception as exc:  # a broken job must not kill the worker
                self._count("failed")
                _logger.error("shadow job crashed: %s: %s", type(exc).__name__, exc)
            finally:
                with self._stats_lock:
                    self._pending -= 1

    def _next_workflow_id(self, context: LiveContext) -> str:
        with self._sequence_lock:
            self._sequence += 1
            sequence = self._sequence
        return workflow_id_for(context, sequence)

    def process(self, context: LiveContext) -> Dict[str, Any]:
        """Run one shadow job synchronously (the worker calls this; tests may too)."""
        self._count("processed")
        workflow_id = self._next_workflow_id(context)
        symbol = str(context.symbol or "")
        legacy = decisions.legacy_decision_from_playbook(
            context.legacy_playbook, symbol=symbol, outcome=context.legacy_outcome
        )
        status, error, run = "completed", "", None
        prepared_out: Dict[str, Any] = {}
        with structured_logging.bind_trace_id(context.trace_id or None):
            # The shadow worker's own caps first, then the shared OBS-05 scopes
            # (tenant ``shadow``, daily, global): an exhausted budget skips the job.
            skip = self.budget.admit() or budget_ledger.decision_block_reason(budget_ledger.SHADOW_TENANT)
            if skip:
                status = skip
                self._count("budget_skipped")
            elif not self.breaker.allow():
                status = "runner_breaker_open"
                self._count("breaker_skipped")
            elif not rate_limit.enter_fanout("governed_decisions"):
                # REL-07: concurrent governed decisions are capped process-wide;
                # a job that finds no slot in the bounded wait is dropped and counted.
                status = "fanout_dropped"
                self._count("fanout_dropped")
            else:
                try:
                    run, status, error = self._run_governed(context, workflow_id, prepared_out=prepared_out)
                finally:
                    rate_limit.leave_fanout("governed_decisions")
            features: Dict[str, Any] = {}
            if run is not None:
                governed = decisions.governed_decision_from_result(run.result, symbol=symbol)
                features = self._calibration_features(context, run, prepared_out.get("trade_symbol_context"))
            else:
                governed = decisions.empty_decision(f"governed_{status}", symbol=symbol)
            comparison = decisions.compare(legacy, governed)
            mark = _context_mark(context)
            if mark is None and self.price_of is not None and symbol:
                try:
                    mark = safe_float(self.price_of(symbol), None)
                except Exception:
                    mark = None
            self._journal_pair(context, workflow_id, legacy, governed, status, error, run)
            try:
                self.store.record(
                    workflow_id=workflow_id, trace_id=context.trace_id, reason=context.reason, symbol=symbol,
                    decision_source=self.decision_source, governed_status=status, legacy=legacy,
                    governed=governed, comparison=comparison, legacy_latency_ms=context.legacy_latency_ms,
                    governed_latency_ms=None if run is None else run.latency_ms,
                    legacy_cost_usd=context.legacy_cost_usd, governed_cost_usd=None if run is None else run.cost_usd,
                    mark_at_decision=mark, error=error, created_at=context.captured_at or self.clock(),
                    calibration_features=features,
                )
            except Exception as exc:
                self._count("store_failures")
                _logger.error("shadow comparison store write failed: %s", type(exc).__name__)
        _logger.info(
            "shadow decision trace=%s status=%s legacy=%s governed=%s agree=%s",
            context.trace_id, status, legacy["action"], governed["action"], comparison["action_agreement"],
        )
        return {"workflow_id": workflow_id, "status": status, "legacy": legacy, "governed": governed,
                "comparison": comparison, "error": error}

    @staticmethod
    def _calibration_features(context: LiveContext, run: GovernedRun,
                              trade_symbol_context: Any = None) -> Dict[str, Any]:
        """EVAL-10 decision-time features of the governed run (never raises)."""
        try:
            from market_agent.evaluation.calibration import decision_features

            result = getattr(run.result, "result", run.result)
            return decision_features(
                trigger_event=context.trigger_event,
                evidence_references=tuple(getattr(result, "evidence_references", ()) or ()),
                trade_symbol_context=trade_symbol_context or context.trade_symbol_context,
                route_history=tuple(getattr(result, "route_history", ()) or ()),
            )
        except Exception:
            return {}

    def _prepared(self, context: LiveContext) -> tuple[Optional[Dict[str, Any]], str, bool]:
        """The governed trade context, built exactly as the governed engine builds it (worker thread)."""
        symbol = str(context.symbol or "").strip().upper()
        if context.position is None and self.position_of is not None and symbol:
            try:
                position = self.position_of(symbol)
            except Exception:
                return None, "open_position_side_unknown", bool(context.has_live_position)
            if position is None:  # unreadable side: the governed engine refuses too
                return None, "open_position_side_unknown", bool(context.has_live_position)
            context.position = position
        snapshot = None
        if self.snapshot_builder is not None and symbol:
            try:
                snapshot = self.snapshot_builder(symbol)
            except Exception:
                return None, "market_snapshot_failed", bool(context.has_live_position)
        prepared, refusal, live, _ = prepare_trade_context(context, snapshot=snapshot)
        return prepared, refusal, live

    def _run_governed(self, context: LiveContext, workflow_id: str, *,
                      prepared_out: Optional[Dict[str, Any]] = None) -> tuple[Optional[GovernedRun], str, str]:
        try:
            prepared, refusal, live = self._prepared(context)
            if refusal:
                # The governed engine refuses this context before running the workflow.
                return None, refusal, ""
            request = build_workflow_request(context, workflow_id=workflow_id, trade_symbol_context=prepared,
                                             has_live_position=live)
            if prepared_out is not None:
                prepared_out["trade_symbol_context"] = prepared
        except Exception as exc:
            self._count("failed")
            return None, "invalid_request", f"{type(exc).__name__}: {exc}"[:500]
        trace = context.trace_id or None
        # OBS-06: record the exact request before it runs, anchored at the
        # time the live loop fetched its market data.
        replay_capture.record_request(request, as_of_epoch=context.context_fetched_at or context.captured_at or None)

        def call() -> GovernedRun:
            # Runs on the pool thread: contextvars do not cross, so bind the tenant here.
            with structured_logging.bind_trace_id(trace), budget_ledger.tenant_scope(budget_ledger.SHADOW_TENANT):
                started = time.monotonic()
                raw = self.runner(request)
                return normalise_run(raw, (time.monotonic() - started) * 1000.0)

        future = self._run_pool.submit(call)
        try:
            run = future.result(timeout=self.settings.run_timeout_seconds)
        except FutureTimeout:
            future.cancel()
            self._count("timeouts")
            if self.breaker.record(False):
                _logger.error("shadow runner breaker opened after %s failures", self.breaker.threshold)
            return None, "timeout", f"governed run exceeded {self.settings.run_timeout_seconds:.0f}s"
        except Exception as exc:
            self._count("failed")
            if self.breaker.record(False):
                _logger.error("shadow runner breaker opened after %s failures", self.breaker.threshold)
            return None, "error", f"{type(exc).__name__}: {exc}"[:500]
        self.breaker.record(True)
        self.budget.charge(run.cost_usd)
        self._count("completed")
        return run, "completed", ""

    def _resolve_journal(self) -> Any:
        if self._journal is not None:
            return self._journal
        from market_agent.execution import order_journal

        return order_journal.default_journal()

    def _journal_pair(self, context: LiveContext, workflow_id: str, legacy: Dict[str, Any],
                      governed: Dict[str, Any], status: str, error: str, run: Optional[GovernedRun]) -> None:
        try:
            journal = self._resolve_journal()
            if journal is None:
                return
            redact = structured_logging.redact
            journal.append(
                "legacy_decision",
                redact({"workflow_id": workflow_id, "reason": context.reason, "decision": legacy,
                        "outcome": context.legacy_outcome, "latency_ms": context.legacy_latency_ms,
                        "cost_usd": context.legacy_cost_usd, "decision_source": self.decision_source}),
                trace_id=context.trace_id,
            )
            journal.append(
                "shadow_intent",
                redact({
                    "intent_id": decisions.intent_id(context.trace_id, workflow_id, governed),
                    "workflow_id": workflow_id, "reason": context.reason, "status": status, "error": error,
                    "intent": governed, "executed": False, "decision_source": self.decision_source,
                    "latency_ms": None if run is None else run.latency_ms,
                    "cost_usd": None if run is None else run.cost_usd,
                    "prompt_release_digest": "" if run is None else run.prompt_release_digest,
                }),
                trace_id=context.trace_id,
            )
        except Exception as exc:
            self._count("journal_failures")
            _logger.error("shadow journal write failed: %s", type(exc).__name__)

    def _outcome_loop(self) -> None:
        while not self._stop.wait(self.settings.outcome_interval_seconds):
            self.record_outcomes()

    def record_outcomes(self, now: Optional[float] = None) -> Dict[str, int]:
        if self.price_of is None:
            return {"recorded": 0, "missed": 0, "failed": 0}
        try:
            return record_due_outcomes(self.store, self.price_of, now=now if now is not None else self.clock())
        except Exception as exc:
            _logger.error("shadow outcome job failed: %s", type(exc).__name__)
            return {"recorded": 0, "missed": 0, "failed": 1}
