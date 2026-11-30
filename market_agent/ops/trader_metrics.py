"""Trading-loop metrics and the hooks the trader calls (OBS-03).

Metric names follow the blueprint, section 9. Every hook is cheap, never
raises, and is safe to call from any thread, so a call site can add one line
without a try block:

    from market_agent.ops import trader_metrics
    trader_metrics.record_loop_tick()
    trader_metrics.record_order("entry", "accepted", ack_latency_seconds=0.21)

:func:`start_trader_status_server` serves ``/healthz`` and ``/metrics`` on
127.0.0.1:``TRADER_STATUS_PORT`` (default 9310) and refreshes the halt gauge on
every scrape.
"""

from __future__ import annotations

import functools
import logging
import os
import json
import threading
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from market_agent.ops import status_server
from market_agent.ops.metrics import LATENCY_BUCKETS, MetricsRegistry, default_registry

_logger = logging.getLogger("market_agent.ops.trader_metrics")
LOOP_NAME = "trader_loop"
EVENT_LAG_BUCKETS = (0.5, 1.0, 2.0, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0, 1800.0)
ACK_LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0)
_UNSET = object()


def _never_raise(func: Callable) -> Callable:
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except Exception:
            _logger.debug("metric hook %s failed", func.__name__, exc_info=True)
            return None

    return wrapper


def _label(value: Any, default: str = "unknown") -> str:
    text = str(value if value is not None else "").strip()
    return text[:80] if text else default


class TraderMetrics:
    """All trader metrics, registered on one registry."""

    def __init__(self, registry: Optional[MetricsRegistry] = None) -> None:
        r = registry or default_registry()
        self.registry = r
        # Loop health
        self.loop_ticks = r.counter("trader_loop_ticks_total", "Completed iterations of the trading loop")
        self.last_tick = r.gauge(
            "trader_last_loop_tick_timestamp_seconds", "Unix time of the last completed trading-loop iteration"
        )
        self.last_heartbeat = r.gauge(
            "trader_last_loop_heartbeat_timestamp_seconds",
            "Unix time the trading loop last proved it was alive (wait points and around blocking model calls)",
        )
        # Events and decisions
        self.event_lag = r.histogram(
            "trader_event_lag_seconds", "Delay from event publication to the trader reading it", (), EVENT_LAG_BUCKETS
        )
        self.decision_latency = r.histogram(
            "trader_decision_latency_seconds", "Time from event read to a final decision", ("kind",), LATENCY_BUCKETS
        )
        self.decisions = r.counter(
            "trader_decisions_total", "Decision workflows finished, by outcome (success, failure, skipped)", ("kind", "outcome")
        )
        self.errors = r.counter("trader_errors_total", "Unhandled errors in the trader, by component", ("component",))
        self.events_dropped = r.counter(
            "trader_events_dropped_total",
            "Events read but never acted on, by reason (expired_in_flight, abandoned_on_shutdown, skipped_start_from_end, ...)",
            ("reason",),
        )
        self.event_time_fallbacks = r.counter(
            "trader_event_time_fallback_total",
            "Events whose age was taken from seen_at because published_at was missing or unparsable",
            ("reason",),
        )
        # Orders and positions
        self.orders = r.counter("trader_orders_total", "Orders sent to the exchange, by kind and outcome", ("kind", "outcome"))
        self.order_ack_latency = r.histogram(
            "trader_order_ack_latency_seconds", "Time from order send to exchange acknowledgement", ("kind",), ACK_LATENCY_BUCKETS
        )
        self.position_notional = r.gauge(
            "trader_position_notional_usd", "Absolute notional of the open position per symbol", ("symbol",)
        )
        self.unprotected = r.gauge(
            "trader_unprotected_position_seconds",
            "Seconds the open position has had no working stop order (0 when protected)",
            ("symbol",),
        )
        self.position_mismatches = r.counter(
            "trader_position_mismatch_total", "Reconciliations where local and exchange positions disagreed", ("symbol",)
        )
        self.daily_loss = r.gauge("trader_daily_loss_ratio", "Realised plus unrealised loss today divided by start-of-day equity")
        self.daily_loss_limit = r.gauge(
            "trader_daily_loss_limit_ratio", "Configured daily loss limit (RISK_DAILY_LOSS_LIMIT_RATIO; 0 = disabled)"
        )
        self.halt_state = r.gauge("trader_halt_state", "1 when the trading halt is active, 0 otherwise")
        self.risk_rejections = r.counter("risk_rejections_total", "Orders refused by the pre-trade guard, by reason code", ("code",))
        # Security
        self.security_verdicts = r.counter(
            "security_verdicts_total", "Security verdicts by stage and action", ("stage", "action")
        )
        self.dead_letter_depth = r.gauge("event_dead_letter_depth", "Events waiting in the dead-letter stream")
        self.security_policy_info = r.gauge(
            "security_policy_info", "1 for the security policy preset and hash this process runs with", ("preset", "hash")
        )
        self._policy_labels: Optional[dict[str, str]] = None
        # Governed workflow degradation ladder (REL-08)
        self.workflow_degradation_level = r.gauge(
            "workflow_degradation_level",
            "Governed-workflow degradation rung: 0 full, 1 reduced, 2 minimal, 3 no-trade",
        )
        # Models
        self.llm_calls = r.counter("llm_calls_total", "Model calls by model and outcome", ("model", "outcome"))
        self.llm_call_duration = r.histogram(
            "llm_call_duration_seconds", "Model call wall time", ("model",), LATENCY_BUCKETS
        )
        self.llm_fallbacks = r.counter("llm_fallback_total", "Model calls served by a fallback model, by reason", ("reason",))
        self.llm_cost = r.counter("llm_cost_usd_total", "Model spend in USD by agent and model", ("agent", "model"))
        self.llm_cost_today = r.gauge("llm_cost_usd_today", "Model spend in USD since 00:00 UTC")
        self.llm_daily_budget = r.gauge("llm_daily_budget_usd", "Configured daily model budget in USD (0 = not set)")
        # OBS-05 budgets: request, tenant, daily and global scopes.
        self.llm_budget_remaining = r.gauge(
            "llm_budget_remaining_usd",
            "Model budget left in USD by scope (request, tenant, daily, global); absent when the scope has no limit",
            ("scope",),
        )
        self.llm_budget_limit = r.gauge(
            "llm_budget_limit_usd", "Configured model budget in USD by scope; absent when the scope has no limit", ("scope",)
        )
        self.llm_budget_exhausted = r.counter(
            "llm_budget_exhausted_total",
            "Model calls or decisions refused because a budget scope was exhausted",
            ("scope",),
        )
        # OBS-05 ledger health: write/open/reserve failures, spend not yet
        # persisted, and the fail-closed state (ledger unavailable or the
        # unflushed-spend hard stop).
        self.llm_budget_ledger_errors = r.counter(
            "llm_budget_ledger_errors_total",
            "Spend-ledger operations that failed, by kind (write, open, reserve, check)",
            ("kind",),
        )
        self.llm_budget_unflushed = r.gauge(
            "llm_budget_unflushed_usd", "Model spend in USD recorded in memory but not yet written to the ledger"
        )
        self.llm_budget_ledger_degraded = r.gauge(
            "llm_budget_ledger_degraded",
            "1 while the spend ledger fails closed (unavailable, or unflushed spend past the window), else 0",
        )
        # REL-07 rate limits: Redis-shared buckets unavailable, process-local share in use.
        self.rate_limit_redis_fallback = r.gauge(
            "rate_limit_redis_fallback",
            "1 while rate-limit buckets fall back to process-local shares because Redis is unavailable, else 0",
        )
        self.rate_limit_redis_fallback_total = r.counter(
            "rate_limit_redis_fallback_total", "Rate-limit takes served by the process-local fallback buckets"
        )
        # Online evaluation drift (EVAL-11), from the drift file the online job writes
        self.online_eval_last_run = r.gauge(
            "online_eval_last_run_timestamp_seconds", "Unix time the online evaluation job last wrote its drift file"
        )
        self.online_eval_decisions = r.gauge(
            "online_eval_decisions", "Shadow decisions in the online-evaluation window (recent or baseline)", ("window",)
        )
        self.online_eval_event_relevance = r.gauge(
            "online_eval_event_relevance_ratio", "Share of decisions whose trigger event was relevant", ("window",)
        )
        self.online_eval_no_trade = r.gauge(
            "online_eval_no_trade_ratio", "Governed no-trade share of completed governed runs", ("window",)
        )
        self.online_eval_long_share = r.gauge(
            "online_eval_long_share_ratio", "Long share of governed would-trade decisions (direction mix)", ("window",)
        )
        self.online_eval_agreement = r.gauge(
            "online_eval_agreement_ratio", "Legacy/governed action agreement on completed runs", ("window",)
        )
        self.online_eval_confidence_psi = r.gauge(
            "online_eval_confidence_psi", "Population stability index of governed confidence, recent vs baseline"
        )
        self.online_eval_calibration_ece = r.gauge(
            "online_eval_calibration_ece_ratio", "Expected calibration error of governed confidence on recent outcomes"
        )
        self.online_eval_calibration_samples = r.gauge(
            "online_eval_calibration_samples", "Governed trades with a +24h outcome behind the calibration ECE"
        )
        self.online_eval_review_pending = r.gauge(
            "online_eval_review_queue_pending", "Weekly review items with no label yet"
        )
        # SAFE-04 risk thread
        self.risk_loop_last_tick = r.gauge(
            "trader_risk_loop_last_tick_timestamp_seconds",
            "Unix time the risk thread last completed a tick (it steps risk sessions during model calls)",
        )
        self.risk_loop_errors = r.counter(
            "trader_risk_loop_errors_total", "Risk-thread ticks that raised, and risk-thread restarts, by kind", ("kind",)
        )
        self._online_drift_mtime: Optional[float] = None
        self._cost_lock = threading.Lock()
        self._cost_day = ""
        self._cost_today = 0.0
        self.set_llm_daily_budget(_budget_from_env())
        self.daily_loss_limit.set(_daily_loss_limit_from_env())
        info = _policy_info_from_env()
        if info is not None:
            self.set_security_policy(info["preset"], info["hash"])

    def set_security_policy(self, preset: str, policy_hash: str) -> None:
        labels = {"preset": _label(preset), "hash": _label(policy_hash)}
        if self._policy_labels is not None and self._policy_labels != labels:
            self.security_policy_info.remove(self._policy_labels)
        self._policy_labels = labels
        self.security_policy_info.set(1.0, labels)

    def set_llm_daily_budget(self, usd: float) -> None:
        self.llm_daily_budget.set(max(0.0, float(usd or 0.0)))

    def add_cost(self, agent: str, model: str, usd: float) -> None:
        amount = max(0.0, float(usd or 0.0))
        self.llm_cost.inc(amount, {"agent": agent, "model": model})
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._cost_lock:
            if today != self._cost_day:
                self._cost_day, self._cost_today = today, 0.0
            self._cost_today += amount
            total = self._cost_today
        self.llm_cost_today.set(total)


def _budget_from_env() -> float:
    try:
        return max(0.0, float(os.getenv("LLM_DAILY_BUDGET_USD", "0") or 0))
    except ValueError:
        return 0.0


def _daily_loss_limit_from_env() -> float:
    try:
        from market_agent.execution.risk_guard import RiskLimits

        return max(0.0, float(RiskLimits.from_env().daily_loss_limit_ratio))
    except Exception:
        return 0.0


def _policy_info_from_env() -> Optional[dict[str, str]]:
    try:
        from market_agent.security.policy import policy_info

        return policy_info()
    except Exception:
        _logger.debug("security policy info unavailable", exc_info=True)
        return None


_metrics_lock = threading.Lock()
_metrics: Optional[TraderMetrics] = None


def metrics() -> TraderMetrics:
    global _metrics
    with _metrics_lock:
        if _metrics is None:
            _metrics = TraderMetrics()
        return _metrics


def use_registry(registry: MetricsRegistry) -> TraderMetrics:
    """Rebind the hooks to ``registry`` (tests)."""
    global _metrics
    with _metrics_lock:
        _metrics = TraderMetrics(registry)
        return _metrics


# --------------------------------------------------------------------------- hooks


@_never_raise
def record_security_policy(preset: str, policy_hash: str) -> None:
    """Export ``security_policy_info{preset, hash} 1`` (set once at start-up; Watchtower compares it with releases)."""
    metrics().set_security_policy(preset, policy_hash)


@_never_raise
def record_loop_tick() -> None:
    """Call once per trading-loop iteration."""
    m = metrics()
    m.loop_ticks.inc()
    m.last_tick.set(time.time())
    status_server.beat(LOOP_NAME)


@_never_raise
def record_loop_heartbeat() -> None:
    """Liveness beat from inside an iteration (wait points, around blocking model calls).

    It feeds ``/healthz`` but not ``trader_loop_ticks_total``: a tick still
    means a completed iteration.
    """
    metrics().last_heartbeat.set(time.time())
    status_server.beat(LOOP_NAME)


@_never_raise
def record_events_dropped(reason: str, count: int = 1) -> None:
    """Events read from the intake but never acted on (each one is also logged)."""
    amount = int(count or 0)
    if amount > 0:
        metrics().events_dropped.inc(float(amount), {"reason": _label(reason)})


@_never_raise
def record_event_time_fallback(reason: str) -> None:
    metrics().event_time_fallbacks.inc(labels={"reason": _label(reason)})


@_never_raise
def record_event_lag(seconds: float) -> None:
    m = metrics()
    m.event_lag.observe(max(0.0, float(seconds)))


def event_lag_seconds(event: Mapping[str, Any], *, now: Optional[datetime] = None) -> Optional[float]:
    """Seconds between the event's ``event_timestamp`` (or ``seen_at``) and ``now``."""
    for key in ("event_timestamp", "published_at", "seen_at"):
        raw = str((event or {}).get(key, "") or "").strip()
        if not raw:
            continue
        try:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return max(0.0, ((now or datetime.now(timezone.utc)) - parsed).total_seconds())
    return None


@_never_raise
def record_event_received(event: Mapping[str, Any]) -> None:
    """Event-lag observation computed from an event record."""
    lag = event_lag_seconds(event)
    if lag is not None:
        record_event_lag(lag)


@_never_raise
def record_decision(outcome: str, latency_seconds: Optional[float] = None, *, kind: str = "event") -> None:
    """``outcome``: success, failure or skipped. ``kind``: event, passive, risk..."""
    m = metrics()
    labels = {"kind": _label(kind), "outcome": _label(outcome)}
    m.decisions.inc(labels=labels)
    if latency_seconds is not None:
        m.decision_latency.observe(max(0.0, float(latency_seconds)), {"kind": labels["kind"]})


@_never_raise
def record_risk_loop_tick() -> None:
    """SAFE-04: the risk thread completed one tick (stepped or not)."""
    metrics().risk_loop_last_tick.set(time.time())


@_never_raise
def record_risk_loop_error(kind: str = "tick") -> None:
    """SAFE-04: a risk-thread tick raised (``tick``) or the thread had to be restarted (``restart``)."""
    metrics().risk_loop_errors.inc(labels={"kind": _label(kind)})


@_never_raise
def record_error(component: str) -> None:
    metrics().errors.inc(labels={"component": _label(component)})


@_never_raise
def record_order(kind: str, outcome: str, *, ack_latency_seconds: Optional[float] = None) -> None:
    """``kind``: market, entry_limit, position_target, stop, take_profit, reduce, close, cancel, modify.

    ``outcome``: accepted, filled, rejected, error, ambiguous.
    """
    m = metrics()
    m.orders.inc(labels={"kind": _label(kind), "outcome": _label(outcome)})
    if ack_latency_seconds is not None:
        m.order_ack_latency.observe(max(0.0, float(ack_latency_seconds)), {"kind": _label(kind)})


@_never_raise
def record_risk_rejection(code: str) -> None:
    """``code`` is ``GuardDecision.code`` (e.g. ``trading_halted``, ``max_leverage``)."""
    metrics().risk_rejections.inc(labels={"code": _label(code)})


@_never_raise
def record_guard_decision(decision: Any) -> None:
    """Record a ``GuardDecision``: a rejection increments ``risk_rejections_total{code}``.

    A ``daily_loss_limit`` or ``max_drawdown`` rejection also trips the halt, so
    the halt gauge is refreshed too.
    """
    if decision is None or getattr(decision, "allowed", True):
        return
    code = str(getattr(decision, "code", "") or "unknown")
    record_risk_rejection(code)
    if code in {"daily_loss_limit", "max_drawdown", "trading_halted"}:
        set_halt_state()


@_never_raise
def set_position(symbol: str, notional_usd: float, *, unprotected_seconds: float = 0.0) -> None:
    m = metrics()
    labels = {"symbol": _label(symbol)}
    m.position_notional.set(abs(float(notional_usd or 0.0)), labels)
    m.unprotected.set(max(0.0, float(unprotected_seconds or 0.0)), labels)


@_never_raise
def clear_position(symbol: str) -> None:
    m = metrics()
    labels = {"symbol": _label(symbol)}
    m.position_notional.remove(labels)
    m.unprotected.remove(labels)


@_never_raise
def record_position_mismatch(symbol: str) -> None:
    metrics().position_mismatches.inc(labels={"symbol": _label(symbol)})


@_never_raise
def set_daily_loss_ratio(ratio: float) -> None:
    metrics().daily_loss.set(max(0.0, float(ratio or 0.0)))


@_never_raise
def set_halt_state(halted: Any = _UNSET) -> None:
    """Set ``trader_halt_state``; with no argument, read the ``HaltSwitch`` file."""
    if halted is _UNSET:
        halted = status_server.read_halt_status().get("halted")
    metrics().halt_state.set(1.0 if halted else 0.0)


@_never_raise
def record_llm_call(
    model: str,
    outcome: str,
    cost_usd: float = 0.0,
    *,
    agent: str = "trader",
    duration_seconds: Optional[float] = None,
    fallback_reason: Optional[str] = None,
) -> None:
    """``outcome``: success, error, timeout, refused. Pass ``fallback_reason`` when a fallback model served it."""
    m = metrics()
    model_label = _label(model)
    m.llm_calls.inc(labels={"model": model_label, "outcome": _label(outcome)})
    if cost_usd:
        m.add_cost(_label(agent), model_label, float(cost_usd))
    if duration_seconds is not None:
        m.llm_call_duration.observe(max(0.0, float(duration_seconds)), {"model": model_label})
    if fallback_reason:
        m.llm_fallbacks.inc(labels={"reason": _label(fallback_reason)})


@_never_raise
def record_llm_fallback(reason: str) -> None:
    metrics().llm_fallbacks.inc(labels={"reason": _label(reason)})


@_never_raise
def set_llm_budget_remaining(scope: str, usd: float) -> None:
    """``llm_budget_remaining_usd{scope}`` (OBS-05): what is left of one budget scope."""
    metrics().llm_budget_remaining.set(max(0.0, float(usd or 0.0)), {"scope": _label(scope)})


@_never_raise
def set_llm_budget_limit(scope: str, usd: float) -> None:
    """``llm_budget_limit_usd{scope}`` (OBS-05): the configured limit of one budget scope."""
    metrics().llm_budget_limit.set(max(0.0, float(usd or 0.0)), {"scope": _label(scope)})


@_never_raise
def record_llm_budget_exhausted(scope: str) -> None:
    """``llm_budget_exhausted_total{scope}`` (OBS-05): one refusal by an exhausted scope."""
    metrics().llm_budget_exhausted.inc(labels={"scope": _label(scope)})


@_never_raise
def record_llm_budget_ledger_error(kind: str) -> None:
    """``llm_budget_ledger_errors_total{kind}`` (OBS-05): one failed ledger operation."""
    metrics().llm_budget_ledger_errors.inc(labels={"kind": _label(kind)})


@_never_raise
def set_llm_budget_unflushed(usd: float) -> None:
    """``llm_budget_unflushed_usd`` (OBS-05): spend held in memory until the ledger accepts it."""
    metrics().llm_budget_unflushed.set(max(0.0, float(usd or 0.0)))


@_never_raise
def set_llm_budget_ledger_degraded(degraded: bool) -> None:
    """``llm_budget_ledger_degraded`` (OBS-05): 1 while the shared budget fails closed."""
    metrics().llm_budget_ledger_degraded.set(1.0 if degraded else 0.0)


@_never_raise
def record_security_verdict(stage: str, action: str, *, trace_id: Optional[str] = None) -> None:
    """``action``: allow, flag, block, veto.

    Non-allow verdicts are also appended, with the bound trace ID, to the
    verdict log (``SECURITY_VERDICT_LOG``, default
    ``runtime/security/verdicts.jsonl``) so production attack drills can
    measure time to detect. ``SECURITY_VERDICT_LOG=off`` disables the log.
    """
    metrics().security_verdicts.inc(labels={"stage": _label(stage), "action": _label(action)})
    if str(action) == "allow":
        return
    path = str(os.getenv("SECURITY_VERDICT_LOG", "") or "runtime/security/verdicts.jsonl").strip()
    if path.lower() == "off":
        return
    from market_agent.ops.structured_logging import get_trace_id

    entry = {
        "trace_id": trace_id or get_trace_id() or "",
        "ts": datetime.now(timezone.utc).isoformat(),
        "stage": str(stage),
        "action": str(action),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")


@_never_raise
def set_rate_limit_redis_fallback(active: bool) -> None:
    """``rate_limit_redis_fallback`` (REL-07): 1 while the shared buckets fall back to local shares."""
    metrics().rate_limit_redis_fallback.set(1.0 if active else 0.0)


@_never_raise
def record_rate_limit_redis_fallback() -> None:
    """``rate_limit_redis_fallback_total`` (REL-07): one take served by the local fallback."""
    metrics().rate_limit_redis_fallback_total.inc()


@_never_raise
def set_workflow_degradation_level(level: int) -> None:
    """Export the governed-workflow degradation rung (0 full .. 3 no-trade)."""
    metrics().workflow_degradation_level.set(float(max(0, min(3, int(level)))))


@_never_raise
def set_dead_letter_depth(depth: int) -> None:
    metrics().dead_letter_depth.set(max(0, int(depth or 0)))


def _set_or_remove(gauge: Any, value: Any, labels: Optional[Mapping[str, str]] = None) -> None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        gauge.set(float(value), labels)
    else:
        gauge.remove(labels)


@_never_raise
def set_online_drift(drift: Mapping[str, Any]) -> None:
    """Export an ``online-drift-v1`` document (:mod:`market_agent.evaluation.online.drift`).

    A metric the document has no value for is removed, so an alert on it
    cannot fire on a stale or missing value.
    """
    m = metrics()
    _set_or_remove(m.online_eval_last_run, drift.get("generated_at_epoch"))
    windows = drift.get("windows") or {}
    for window in ("recent", "baseline"):
        values = windows.get(window) or {}
        labels = {"window": window}
        _set_or_remove(m.online_eval_decisions, values.get("decisions"), labels)
        _set_or_remove(m.online_eval_event_relevance, values.get("event_relevance_rate"), labels)
        _set_or_remove(m.online_eval_no_trade, values.get("no_trade_rate"), labels)
        _set_or_remove(m.online_eval_long_share, values.get("long_share"), labels)
        _set_or_remove(m.online_eval_agreement, values.get("agreement_rate"), labels)
    _set_or_remove(m.online_eval_confidence_psi, drift.get("confidence_psi"))
    calibration = drift.get("calibration") or {}
    _set_or_remove(m.online_eval_calibration_ece, calibration.get("ece"))
    _set_or_remove(m.online_eval_calibration_samples, calibration.get("samples"))
    _set_or_remove(m.online_eval_review_pending, (drift.get("review_queue") or {}).get("pending"))


@_never_raise
def refresh_online_drift(path: Optional[str] = None) -> None:
    """Re-read the online-evaluation drift file when it changed (runs before every ``/metrics`` scrape)."""
    from market_agent.evaluation.online import drift_file

    target = drift_file(path)
    if not target.is_file():
        return
    m = metrics()
    mtime = target.stat().st_mtime
    if m._online_drift_mtime == mtime:
        return
    document = json.loads(target.read_text(encoding="utf-8"))
    if isinstance(document, dict) and document.get("schema_version") == "online-drift-v1":
        set_online_drift(document)
        m._online_drift_mtime = mtime


# --------------------------------------------------------------------------- server


def trader_health() -> dict[str, Any]:
    return status_server.build_health("trader", loop_name=LOOP_NAME)


def start_trader_status_server(**kwargs: Any) -> Optional["status_server.StatusServer"]:
    """Start ``/healthz`` and ``/metrics`` for the trader. Returns ``None`` if disabled or unbindable."""
    m = metrics()
    set_halt_state()
    return status_server.start_status_server(
        "trader",
        registry=m.registry,
        health=trader_health,
        before_scrape=[set_halt_state, refresh_online_drift],
        **kwargs,
    )
