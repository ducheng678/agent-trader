"""Decision pipeline: playbook decision source, shadow capture and governed decision inputs."""

import time
from typing import Any, Dict, List, Optional

from market_agent.risk_session.locking import holds_risk_state_lock
from market_agent.logging_utils import print_line
from market_agent.ops import budget_ledger, structured_logging, trader_metrics
from market_agent.risk_engine import origin_trace
from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import safe_float


class DecisionPipelineMixin:
    """Decision pipeline: playbook decision source, shadow capture and governed decision inputs."""

    # SAFE-04: the decision path holds the risk-state lock, except while it
    # waits for a model (query_new_playbook releases it around those calls).
    @holds_risk_state_lock
    def _run_playbook_decision(
        self,
        reason: str,
        event: Optional[Dict[str, Any]],
        *,
        recent_events: Optional[List[Dict[str, Any]]] = None,
        prefetched_passive_event_judge: Optional[Dict[str, Any]] = None,
    ) -> None:
        """query_new_playbook under the event's trace ID, with a decision metric."""
        kind = "passive" if reason == "passive_event_trigger" else "active"
        if self._budget_backoff_active():
            # A known hard stop: skip silently until the next re-check, so a
            # loop with no playbook does not spin on the ledger every tick.
            self._last_playbook_query_outcome = "skipped"
            return
        read_at = self._pop_event_read_time(event) if isinstance(event, dict) else None
        started = time.monotonic()
        self._last_playbook_query_outcome = None
        outcome = "failure"
        trace_id = structured_logging.event_trace_id(event) if isinstance(event, dict) else None
        self._shadow_live_context = None
        self._shadow_legacy_playbook = None
        try:
            # SAFE-01: the event's time rides with its trace, so the gateway
            # refuses a risk increase decided on a stale (or undated) event.
            with structured_logging.bind_trace_id(trace_id) as bound_trace_id, origin_trace.bind_event(event):
                self._shadow_trace_id = bound_trace_id
                # OBS-05 hard stop: an exhausted tenant, daily or global budget
                # means no new decision (no model call, no new entry); the risk
                # session keeps managing stops, take-profits and exits.
                blocked = budget_ledger.decision_block_reason(budget_ledger.LIVE_TENANT, record=False)
                if blocked:
                    self._note_budget_block(blocked, reason)
                    self._last_playbook_query_outcome = "skipped"
                    if reason == "active_periodic_refresh":
                        self.next_active_query_due_at = time.time() + max(
                            1.0, float(getattr(self, "active_query_interval_seconds", 180.0) or 180.0)
                        )
                else:
                    self._budget_block_key = None
                    # One request budget for every model call of this decision.
                    with budget_ledger.request_scope(tenant=budget_ledger.LIVE_TENANT, trace_id=bound_trace_id):
                        self.query_new_playbook(
                            reason,
                            event,
                            recent_events=recent_events,
                            prefetched_passive_event_judge=prefetched_passive_event_judge,
                        )
            outcome = str(getattr(self, "_last_playbook_query_outcome", None) or "success")
        finally:
            trader_metrics.record_decision(
                outcome,
                time.monotonic() - (read_at if read_at is not None else started),
                kind=kind,
            )
            self._submit_shadow_decision(outcome, (time.monotonic() - started) * 1000.0)

    # A budget hard stop is re-checked at the next budget-period boundary or
    # after this many seconds, whichever is first.
    BUDGET_RECHECK_SECONDS = 60.0

    def _budget_backoff_active(self) -> bool:
        return time.time() < float(getattr(self, "_budget_recheck_at", 0.0) or 0.0)

    def _note_budget_block(self, blocked: str, reason: str) -> None:
        """Back off after a hard stop; count and log it once per budget period (scope and UTC day/month)."""
        scope = blocked.split(":", 1)[1] if ":" in blocked else blocked
        now = time.time()
        period, boundary = budget_ledger.budget_period(scope, now)
        self._budget_recheck_at = min(boundary, now + float(self.BUDGET_RECHECK_SECONDS))
        if getattr(self, "_budget_block_key", None) != period:
            self._budget_block_key = period
            budget_ledger.record_refusal(scope, f"live decisions stop until {period} ends or the budget is raised")
            print_line(f"[budget_hard_stop] reason={reason} {blocked} decision=no_trade "
                       f"recheck_in={self._budget_recheck_at - now:.0f}s")

    def _install_decision_source(
        self,
        source: str,
        *,
        shadow_bridge: Any = None,
        governed_engine: Any = None,
        governed_guard: Any = None,
    ) -> None:
        """Called once at start-up by :func:`market_agent.convergence.start_for_agent`.

        ``shadow`` attaches the bridge (legacy keeps deciding and trading).
        ``governed`` swaps in the governed engine and the canary-scaled guard,
        and shrinks the stop-derived sizing budget by the same fraction.
        """
        self.decision_source = source
        if source == "shadow":
            self._shadow_bridge = shadow_bridge
            return
        if source == "governed":
            if governed_engine is None or governed_guard is None:
                raise RuntimeError("governed decision source needs an engine and a canary guard")
            self._shadow_bridge = None
            self.engine = governed_engine
            executor = getattr(self, "executor", None)
            if executor is not None:
                executor.risk_guard = governed_guard
            self.max_planned_loss_ratio = max(0.0, float(governed_guard.limits.max_planned_loss_ratio))
            return
        self._shadow_bridge = None

    def _submit_shadow_gate_block(self, prefetched: Optional[Dict[str, Any]], outcome: str) -> None:
        """A passive event the legacy judge considered and blocked before pricing: legacy = no trade."""
        if getattr(self, "_shadow_bridge", None) is None or not isinstance(prefetched, dict):
            return
        event = prefetched.get("trigger_event")
        self._submit_shadow_decision(
            outcome,
            0.0,
            trace_id=structured_logging.event_trace_id(event) if isinstance(event, dict) else "",
            reason="passive_event_trigger",
            trigger_event=event if isinstance(event, dict) else None,
            recent_events=list(prefetched.get("recent_events") or []),
            trade_symbol_context=prefetched.get("trade_symbol_context"),
            symbol=str(prefetched.get("trade_symbol", "") or ""),
            captured_at=time.time(),
            legacy_playbook=None,
            legacy_outcome=outcome,
        )

    def _decision_capture_inputs(self, symbol: str) -> Dict[str, Any]:
        """What the shadow records of this decision's inputs: data fetch time and the symbol's position.

        Never reads the exchange: the position comes from the positions this
        query already read (``None`` when it read none, e.g. a prefetched
        passive context; the shadow worker then looks it up).
        """
        from market_agent.convergence.request_builder import position_from_all_positions

        inputs = getattr(self, "_decision_inputs", None) or {}
        all_positions = inputs.get("all_positions")
        return {
            "context_fetched_at": inputs.get("context_fetched_at"),
            "position": position_from_all_positions(all_positions, symbol) if all_positions is not None else None,
        }

    def _governed_decision_inputs(self, symbol: str) -> Dict[str, Any]:
        """The governed engine's ``live_inputs``: the live position of ``symbol`` and the data fetch time.

        Uses the positions this query read; when it read none (prefetched
        passive context) the positions are read live now. Raises when they
        cannot be read, and returns ``position: None`` when the side is
        unknown, so the governed engine fails closed (no trade).
        """
        from market_agent.convergence.request_builder import position_from_all_positions

        inputs = getattr(self, "_decision_inputs", None) or {}
        all_positions = inputs.get("all_positions")
        if all_positions is None:
            all_positions = self.reader.get_all_positions()
        return {
            "position": position_from_all_positions(all_positions, symbol),
            "context_fetched_at": inputs.get("context_fetched_at"),
        }

    def _shadow_capture(self, **fields: Any) -> None:
        """Remember the live context the legacy engine decided on (cheap; no copies of the tape)."""
        if getattr(self, "_shadow_bridge", None) is None:
            return
        fields["captured_at"] = time.time()
        self._shadow_live_context = fields

    def _submit_shadow_decision(self, outcome: str, latency_ms: float, **override: Any) -> None:
        """Hand the decision to the shadow worker. Never blocks and never raises."""
        bridge = getattr(self, "_shadow_bridge", None)
        if bridge is None:
            return
        try:
            from market_agent.convergence.request_builder import LiveContext

            captured = dict(override or getattr(self, "_shadow_live_context", None) or {})
            if not captured:
                return
            debug = getattr(self.engine, "last_call_debug", None)
            cost = None
            if not override and isinstance(debug, dict):
                cost = safe_float((debug.get("usage_cost") or {}).get("estimated_total_cost_usd"), None)
            # Shallow copies: the worker reads these on another thread while the loop moves on.
            trade_context = captured.get("trade_symbol_context")
            trade_context = dict(trade_context) if isinstance(trade_context, dict) else None
            trigger = captured.get("trigger_event")

            def copies(items: Any) -> List[Dict[str, Any]]:
                return [dict(item) for item in list(items or []) if isinstance(item, dict)]

            bridge.submit(LiveContext(
                trace_id=str(captured.get("trace_id") or getattr(self, "_shadow_trace_id", "") or ""),
                reason=str(captured.get("reason") or ""),
                symbol=canonicalize_execution_symbol((trade_context or {}).get("execution_symbol", ""))
                or str(captured.get("symbol") or ""),
                trigger_event=dict(trigger) if isinstance(trigger, dict) else None,
                recent_events=copies(list(captured.get("recent_events") or [])[-50:]),
                event_tape=copies(list(captured.get("event_tape") or [])[-200:]),
                trade_symbol_context=trade_context,
                user_query=str(captured.get("user_query") or ""),
                has_live_position=bool(captured.get("has_live_position")),
                captured_at=float(captured.get("captured_at") or time.time()),
                context_fetched_at=safe_float(captured.get("context_fetched_at"), None),
                position=dict(captured["position"]) if isinstance(captured.get("position"), dict) else None,
                legacy_playbook=override.get("legacy_playbook") if override else getattr(self, "_shadow_legacy_playbook", None),
                legacy_outcome=str(override.get("legacy_outcome", outcome) if override else outcome),
                legacy_latency_ms=None if override else latency_ms,
                legacy_cost_usd=cost,
            ))
        except Exception as exc:  # the shadow must never disturb the live loop
            print_line(f"[shadow_submit_failed] {type(exc).__name__}")
        finally:
            if not override:
                self._shadow_live_context = None
                self._shadow_legacy_playbook = None

    def _record_loop_position_mismatch(self, reason: str, rs: Any, exchange_size: float) -> None:
        recorder = getattr(self, "_record_position_mismatch", None)
        if callable(recorder):
            recorder(
                reason,
                symbol=str(getattr(self, "symbol", "") or ""),
                local={"side": getattr(rs, "side", None), "expected_size": getattr(rs, "expected_size", None)},
                exchange={"size": exchange_size},
            )

    def _update_daily_loss_metric(self, snapshot: Any) -> None:
        """trader_daily_loss_ratio from the risk guard's day-start equity (never raises)."""
        try:
            guard_getter = getattr(getattr(self, "executor", None), "_get_risk_guard", None)
            if not callable(guard_getter) or not isinstance(snapshot, dict):
                return
            ratio = guard_getter().daily_loss_ratio(snapshot.get("account_equity_usd"))
            if isinstance(ratio, (int, float)) and not isinstance(ratio, bool):
                trader_metrics.set_daily_loss_ratio(ratio)
        except Exception:
            return
