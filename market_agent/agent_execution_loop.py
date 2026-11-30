from concurrent.futures import Future, ThreadPoolExecutor
import contextvars
from market_agent.events import event_intake_key
from market_agent.ops import budget_ledger, structured_logging, trader_metrics
import inspect
import json
from threading import Event
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from market_agent.calibration import extract_raw_confidence_value
from market_agent.conditions import evaluate_condition
from market_agent.logging_utils import print_line
from market_agent.models import (
    SCENARIO_RUNTIME_KEY,
    ManagementDecision,
    PositionManagementPlan,
    StrategyDecision,
    observe_when_all_contains_price,
)
from market_agent.openai_usage import merge_usage_costs, merge_usage_dicts
from market_agent.playbook import GenericPlaybook
from market_agent.positions import snapshot_has_open_position
from market_agent.presentation import (
    _status_decision_brief,
    _status_event_brief,
    _status_execution_result_brief,
    _status_trade_symbol_price_brief,
)
from market_agent.runtime_views import (
    build_decision_execution_view,
    build_empty_position_management_plan,
    build_playbook_execution_view,
    build_scenario_execution_view,
)
from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import format_display_price, safe_float
from market_agent.security import action_guardian
from market_agent.security import policy as security_policy
from market_agent.agent_risk_session import bound_origin_trace, stamp_origin_trace
from market_agent.execution_loop import ExecutionLoopPartsMixin
from market_agent.risk_session.locking import risk_state_lock


class ExecutionLoopMixin(ExecutionLoopPartsMixin):
    def _raise_if_shutdown_requested(self) -> None:
        requested = getattr(self, "shutdown_requested", None)
        if requested is not None and requested.is_set():
            raise KeyboardInterrupt("shutdown requested")

    def _wait_for_loop_wake(self, timeout_seconds: float) -> None:
        self._raise_if_shutdown_requested()
        trader_metrics.record_loop_heartbeat()
        wake_event = self._passive_event_judge_wake_event()
        if wake_event.wait(max(0.0, float(timeout_seconds or 0.0))):
            wake_event.clear()
        trader_metrics.record_loop_heartbeat()
        self._raise_if_shutdown_requested()

    # -- event intake completion (review 1, finding 1) ----------------------
    def _passive_event_judge_held_events(self) -> List[Dict[str, Any]]:
        """Events the passive judge still owns: the running batch and the queued one."""
        held: List[Dict[str, Any]] = []
        request = getattr(self, "_passive_event_judge_request", None)
        if isinstance(request, dict) and isinstance(getattr(self, "_passive_event_judge_future", None), Future):
            if isinstance(request.get("trigger_event"), dict):
                held.append(request["trigger_event"])
            for item in list(request.get("event_requests") or []):
                if isinstance(item, dict) and isinstance(item.get("trigger_event"), dict):
                    held.append(item["trigger_event"])
        held.extend(self._normalize_passive_event_judge_prefetch_events(getattr(self, "_passive_event_judge_queued_event", None)))
        return held

    def _mark_intake_events_done(self, events: Any, outcome: str) -> None:
        mark_done = getattr(getattr(self, "events", None), "mark_done", None)
        if not callable(mark_done):
            return
        try:
            mark_done(events, outcome)
        except Exception as exc:  # never let intake bookkeeping stop the loop
            print_line(f"[warn] events_mark_done_failed outcome={outcome} error={exc!r}")

    def _release_completed_intake_events(self, held: List[Any], outcome: str) -> None:
        """Mark done every in-flight intake event the loop no longer holds anywhere."""
        mark_done_except = getattr(getattr(self, "events", None), "mark_done_except", None)
        if not callable(mark_done_except):
            return
        keep: List[Any] = []
        for item in held:
            if isinstance(item, list):
                keep.extend(item)
            elif item is not None:
                keep.append(item)
        keep.extend(self._passive_event_judge_held_events())
        try:
            mark_done_except(keep, outcome)
        except Exception as exc:
            print_line(f"[warn] events_mark_done_failed outcome={outcome} error={exc!r}")

    def _remember_event_read_times(self, events: List[Dict[str, Any]]) -> None:
        read_at = getattr(self, "_event_read_monotonic", None)
        if not isinstance(read_at, dict):
            read_at = {}
            self._event_read_monotonic = read_at
        now = time.monotonic()
        for event in events or []:
            key = event_intake_key(event)
            if key:
                read_at[key] = now
        while len(read_at) > 2000:
            read_at.pop(next(iter(read_at)))

    def _pop_event_read_time(self, event: Optional[Dict[str, Any]]) -> Optional[float]:
        read_at = getattr(self, "_event_read_monotonic", None)
        key = event_intake_key(event)
        if not isinstance(read_at, dict) or not key:
            return None
        return read_at.pop(key, None)

    # ---- convergence: decision-source switch and shadow hook (blueprint 3.5) ----

    def query_new_playbook(
        self,
        reason: str,
        trigger_event: Optional[Dict[str, Any]],
        recent_events: Optional[List[Dict[str, Any]]] = None,
        prefetched_passive_event_judge: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = time.time()
        if reason != "passive_event_trigger" or getattr(self, "pending_entry_order_session", None) is not None:
            self.step_pending_entry_order_session(now)
        if getattr(self, "pending_entry_order_session", None) is not None:
            self._cancel_pending_entry_order(f"new_playbook_query:{reason}")
        prefetched_context = (
            dict((prefetched_passive_event_judge or {}).get("trade_symbol_context") or {})
            if reason == "passive_event_trigger" and isinstance(prefetched_passive_event_judge, dict)
            else {}
        )
        passive_prefetch_available = bool(
            reason == "passive_event_trigger"
            and isinstance(prefetched_passive_event_judge, dict)
            and not prefetched_passive_event_judge.get("prefetch_failed")
        )
        defer_initial_positions = bool(
            passive_prefetch_available
            and prefetched_context
            and canonicalize_execution_symbol(prefetched_context.get("execution_symbol", ""))
        )
        if defer_initial_positions:
            all_positions: Dict[str, Any] = {}
            query_trade_symbol_context = self._build_prefetched_passive_query_trade_symbol_context(prefetched_context)
            open_positions: List[Dict[str, Any]] = []
            query_symbol = canonicalize_execution_symbol(prefetched_context.get("execution_symbol", "")) or canonicalize_execution_symbol(self.symbol or "")
            trade_symbol_context = dict(prefetched_context) if prefetched_context else self._build_lightweight_passive_trade_symbol_context()
            # The prefetched context carries no fetched market data and no positions.
            self._decision_inputs = {"all_positions": None, "context_fetched_at": None}
        else:
            all_positions = self.reader.get_all_positions()
            query_trade_symbol_context, _ = self._resolve_query_trade_symbol_context(all_positions, reason=reason)
            open_positions = [pos for pos in (all_positions.get("positions", []) or []) if snapshot_has_open_position(pos)]
            query_symbol = self._find_management_symbol(all_positions) or ""
            context_fetched_at = time.time()  # before the price read: the data is at least this old
            trade_symbol_context = self._build_trade_symbol_context(all_positions, query_trade_symbol_context)
            self._decision_inputs = {"all_positions": all_positions, "context_fetched_at": context_fetched_at}
        event_tape = self.events.recent()
        buffer_symbol = self._resolve_recent_passive_event_symbol(
            query_symbol=query_symbol,
            query_trade_symbol_context=query_trade_symbol_context,
            trade_symbol_context=trade_symbol_context,
        )
        if reason == "passive_event_trigger":
            if recent_events is not None:
                passive_recent_events = [
                    dict(item)
                    for item in list(recent_events or [])
                    if isinstance(item, dict)
                ]
                passive_recent_events_source = str(
                    (prefetched_passive_event_judge or {}).get("recent_events_source", "")
                    or getattr(self, "passive_llm_recent_events_source", "")
                    or ""
                )
            else:
                passive_recent_symbol = self._normalize_passive_event_symbol(getattr(self, "passive_llm_recent_events_symbol", ""))
                buffer_symbol_normalized = self._normalize_passive_event_symbol(buffer_symbol)
                if passive_recent_symbol and passive_recent_symbol == buffer_symbol_normalized:
                    passive_recent_events = [
                        dict(item)
                        for item in list(getattr(self, "passive_llm_recent_events", []) or [])
                        if isinstance(item, dict)
                    ]
                    passive_recent_events_source = str(getattr(self, "passive_llm_recent_events_source", "") or "")
                else:
                    passive_recent_events = []
                    passive_recent_events_source = ""
        else:
            passive_recent_events = [
                dict(item)
                for item in list(
                    recent_events
                    or self._recent_relevant_passive_events(
                        symbol=buffer_symbol,
                        max_items=self.event_context_max_items,
                    )
                )
                if isinstance(item, dict)
            ]
            passive_recent_events_source = "passive_relevant_events"
        effective_query = self.render_user_query(all_positions, query_trade_symbol_context)
        had_open_position = bool(open_positions)
        self.current_playbook_reason = reason
        self._remember_security_guardian_context(reason, trigger_event, passive_recent_events)
        if not passive_prefetch_available:
            print(f"[query_reason] {reason}")
        default_search_mode = str(getattr(self.engine, "default_search_mode", "off") or "off")
        helper_search_mode = str(
            getattr(
                self.engine,
                "passive_search_mode" if reason == "passive_event_trigger" else "active_search_mode",
                default_search_mode,
            )
            or default_search_mode
        ).lower()
        if helper_search_mode == "off":
            helper_force_news_context = False
        elif reason == "passive_event_trigger":
            helper_force_news_context = bool(getattr(self.engine, "force_passive_news_context", False))
        else:
            helper_force_news_context = bool(getattr(self.engine, "force_active_news_context", True))
        helper_query_enabled = helper_force_news_context and not had_open_position
        helper_only_refresh = reason == "helper_reset_refresh"
        helper_query_invoked = helper_only_refresh and helper_query_enabled
        if helper_query_enabled and reason != "passive_event_trigger":
            event_tape = self._filter_recent_events_for_active_helper(event_tape)
        trade_symbol_price = _status_trade_symbol_price_brief(trade_symbol_context)
        if trade_symbol_price:
            if reason != "passive_event_trigger":
                if helper_query_invoked:
                    print(f"[helper_trade_symbol] {trade_symbol_price}")
                elif not helper_query_enabled:
                    print(f"[query_trade_symbol] {trade_symbol_price}")
        if trigger_event is not None and not passive_prefetch_available:
            print(f"[trigger_event] {_status_event_brief(trigger_event)}")
        if helper_query_invoked and len(event_tape) > 1:
            print(f"[recent_events] count={len(event_tape)} latest={_status_event_brief(event_tape[-1])}")
        self._print_json_block("effective_query", effective_query)
        self._print_json_block("trade_symbol_context", trade_symbol_context)
        if trigger_event is not None:
            self._print_json_block("trigger_event_payload", trigger_event)
        if passive_recent_events:
            self._print_json_block("recent_events_payload", passive_recent_events)
        display_symbol = query_symbol
        if defer_initial_positions:
            current_price = safe_float(prefetched_context.get("current_price"), None)
            symbol_position = self._empty_runtime_snapshot(all_positions, symbol=display_symbol)
            if current_price is not None:
                symbol_position["mid_price"] = current_price
        else:
            current_price = self.reader.get_mid_price(display_symbol) if display_symbol else None
            symbol_position = self.reader.get_position_snapshot(
                display_symbol,
                all_positions=all_positions,
                current_price=current_price,
            ) if display_symbol else self._empty_runtime_snapshot(all_positions)
        active_playbook_disabled = (
            reason != "passive_event_trigger"
            and not helper_only_refresh
            and not bool(getattr(self, "enable_active_playbook", True))
        )
        if reason != "passive_event_trigger" and (helper_only_refresh or active_playbook_disabled):
            helper_context: Dict[str, Any] = {}
            helper_debug: Dict[str, Any] = {}
            if helper_query_invoked:
                trader_metrics.record_loop_heartbeat()
                with self._model_call_unlocked():
                    helper_context, helper_debug = self.engine._build_market_news_context(
                        user_query=effective_query,
                        recent_events=event_tape,
                        trade_symbol_context=trade_symbol_context,
                        active_symbol=(query_symbol or self.symbol or ""),
                        trigger_reason=reason,
                        trigger_event=trigger_event,
                    )
                helper_selected = str((helper_debug or {}).get("trade_symbol", "") or (helper_debug or {}).get("winner_display_name", "") or "").strip()
                if helper_selected:
                    print(f"[helper_selected] {helper_selected}")
                if helper_context:
                    self._print_json_block("market_mainline_context", helper_context)
                if helper_debug:
                    self._print_json_block("market_mainline_call_debug", helper_debug)
                self._refresh_passive_llm_recent_events_from_helper()
            elif active_playbook_disabled:
                print(f"[active_playbook_disabled] reason={reason} | helper_not_allowed")
            else:
                print(f"[helper_reset] reason={reason} | helper_skipped")
            self._audit_event(
                "active_playbook_skipped",
                {
                    "reason": reason,
                    "helper_query_enabled": helper_query_enabled,
                    "helper_query_invoked": helper_query_invoked,
                    "had_open_position": had_open_position,
                    "trigger_event": trigger_event,
                    "recent_events": passive_recent_events,
                    "recent_events_source": passive_recent_events_source,
                    "trade_symbol_context": trade_symbol_context,
                    "market_mainline_context": helper_context,
                    "market_mainline_call_debug": helper_debug,
                },
            )
            trader_metrics.record_loop_heartbeat()
            self.current_playbook = None
            self.current_mode = None
            self.current_playbook_reason = reason
            self.last_playbook_query_at = time.time()
            self._schedule_next_active_query(symbol_position)
            self._last_playbook_query_outcome = "skipped"
            return
        # Liveness: the model call below can take timeout x attempts; beat on
        # both sides so /healthz measures the loop, not one call (finding 4).
        trader_metrics.record_loop_heartbeat()
        self._shadow_capture(
            reason=reason,
            trigger_event=trigger_event,
            recent_events=passive_recent_events,
            event_tape=event_tape,
            trade_symbol_context=trade_symbol_context,
            user_query=effective_query,
            symbol=(query_symbol or self.symbol or ""),
            has_live_position=had_open_position,
            **self._decision_capture_inputs(
                canonicalize_execution_symbol((trade_symbol_context or {}).get("execution_symbol", ""))
                or (query_symbol or self.symbol or "")
            ),
        )
        # SAFE-04: the risk thread steps the risk session while the model answers.
        with self._model_call_unlocked():
            playbook, mode = self.engine.get_playbook(
                user_query=effective_query,
                event_tape=event_tape,
                trigger_reason=reason,
                trigger_event=trigger_event,
                recent_events=passive_recent_events,
                trade_symbol_context=trade_symbol_context,
                active_symbol=(query_symbol or self.symbol or ""),
                has_live_position=had_open_position,
                prefetched_passive_event_judge=prefetched_passive_event_judge if reason == "passive_event_trigger" else None,
            )
        trader_metrics.record_loop_heartbeat()
        self._shadow_legacy_playbook = playbook
        playbook_trade_context = None
        if isinstance(self.engine.last_call_debug, dict):
            playbook_trade_context = self.engine.last_call_debug.get("trade_symbol_context")
        if isinstance(playbook_trade_context, dict) and playbook_trade_context:
            playbook_query_context = dict(playbook_trade_context)
        else:
            playbook_query_context = dict(trade_symbol_context or {})
        if reason == "passive_event_trigger" or helper_query_enabled:
            narrowed_price = _status_trade_symbol_price_brief(playbook_query_context)
            if narrowed_price:
                print(f"[playbook_trade_symbol] {narrowed_price}")
        self._audit_event(
            "playbook_query_requested",
            {
                "reason": reason,
                "effective_query": effective_query,
                "trigger_event": trigger_event,
                "recent_events": passive_recent_events,
                "recent_events_source": passive_recent_events_source,
                "trade_symbol_context": playbook_query_context,
                "query_symbol": query_symbol,
            },
        )
        if reason == "passive_event_trigger" and str(getattr(playbook, "trigger_event_relevance", "") or "").strip().lower() in {"unrelated", "duplicate"}:
            passive_relevance = str(getattr(playbook, "trigger_event_relevance", "") or "").strip().lower()
            if not passive_prefetch_available:
                print(
                    f"[passive_query_irrelevant] {_status_event_brief(trigger_event)} "
                    f"| relevance={passive_relevance or '<empty>'} | selection={playbook.selected_symbol or '<empty>'}"
                )
            self._audit_event(
                "passive_query_irrelevant",
                {
                    "reason": reason,
                    "trigger_event_relevance": passive_relevance,
                    "trigger_event": trigger_event,
                    "recent_events": passive_recent_events,
                    "trade_symbol_context": playbook_query_context,
                    "playbook": playbook.to_dict(),
                },
            )
            if getattr(self.engine, "last_call_debug", None):
                self.engine.last_call_debug["validated_playbook"] = playbook.to_dict()
                self.engine.last_call_debug["capped_playbook"] = playbook.to_dict()
                self.engine.last_call_debug["execution_view"] = build_playbook_execution_view(playbook, symbol_position)
                self.engine.last_call_debug["flattened_positions"] = []
            engine_debug = self._augment_engine_debug_with_cost_metrics(dict(getattr(self.engine, "last_call_debug", {}) or {}))
            if engine_debug:
                self._audit_event("llm_call_debug", engine_debug)
            self.last_playbook_query_at = time.time()
            self._last_playbook_query_outcome = "skipped"
            return
        selected_symbol = self._normalize_selected_symbol(playbook, query_trade_symbol_context)
        if reason == "passive_event_trigger" and str(getattr(playbook, "trigger_event_relevance", "") or "").strip().lower() == "relevant":
            recent_tape_event = None
            if isinstance(getattr(self.engine, "last_call_debug", None), dict):
                candidate_event = self.engine.last_call_debug.get("passive_event_judge_trigger_event_for_llm")
                if isinstance(candidate_event, dict):
                    recent_tape_event = candidate_event
            self._append_passive_llm_recent_event(recent_tape_event or trigger_event, selected_symbol or buffer_symbol)
            self._remember_llm_relevant_passive_event(trigger_event, selected_symbol or buffer_symbol)
        selected_context = self._find_trade_symbol_by_selected_symbol(selected_symbol, query_trade_symbol_context)
        selected_execution_symbol = canonicalize_execution_symbol((selected_context or {}).get("execution_symbol", ""))
        selected_is_tradable = bool(selected_execution_symbol)
        if selected_context is not None and not selected_is_tradable:
            print(
                f"[nontradable_selected_symbol] selected_symbol={selected_symbol} "
                "cannot be executed on Hyperliquid right now; local execution disabled."
            )
            playbook = self._disable_nontradable_entry(playbook, selected_context)
            self._audit_event(
                "playbook_nontradable_selection",
                {
                    "selected_symbol": selected_symbol,
                    "selection_reason": playbook.selection_reason,
                    "trade_symbol_context": selected_context,
                },
            )
        flattened_positions: List[Dict[str, Any]] = []
        immediate_execution_context: Optional[Dict[str, Any]] = None
        if selected_is_tradable:
            if selected_execution_symbol != self.symbol:
                self._set_active_symbol(selected_execution_symbol, reason="llm_selected_symbol")
            all_positions, symbol_position, current_price = self._fetch_pre_execution_position_context(
                self.symbol,
                reason=reason,
            )
            had_open_position = snapshot_has_open_position(symbol_position)
            playbook = self._materialize_live_position_management_from_entry_plan(playbook, symbol_position, all_positions)
            trade_symbol_context = self._update_trade_symbol_context_price(trade_symbol_context, self.symbol, current_price)
            immediate_execution_context = {
                "all_positions": all_positions,
                "position_before": symbol_position,
                "execution_mid_price": current_price,
            }
        if getattr(self.engine, "last_call_debug", None):
            self.engine.last_call_debug["validated_playbook"] = playbook.to_dict()
            self.engine.last_call_debug["capped_playbook"] = playbook.to_dict()
            self.engine.last_call_debug["execution_view"] = build_playbook_execution_view(playbook, symbol_position)
            self.engine.last_call_debug["flattened_positions"] = flattened_positions
        engine_debug = self._augment_engine_debug_with_cost_metrics(dict(getattr(self.engine, "last_call_debug", {}) or {}))
        if engine_debug.get("raw_output_text"):
            self._print_json_block("llm_raw_output_text", engine_debug["raw_output_text"])
        if engine_debug.get("market_mainline_context") is not None:
            self._print_json_block("market_mainline_context", engine_debug["market_mainline_context"])
        if engine_debug.get("market_mainline_web_search_budget") is not None:
            self._print_json_block("market_mainline_web_search_budget", engine_debug["market_mainline_web_search_budget"])
        if engine_debug.get("market_mainline_web_search_analysis") is not None:
            self._print_json_block("market_mainline_web_search_analysis", engine_debug["market_mainline_web_search_analysis"])
        if engine_debug.get("chart_screenshot_debug"):
            self._print_json_block("llm_chart_screenshot_debug", engine_debug["chart_screenshot_debug"])
        if engine_debug.get("parsed_output") is not None:
            self._print_json_block("llm_parsed_output", engine_debug["parsed_output"])
        if engine_debug.get("validated_playbook") is not None:
            self._print_json_block("llm_validated_playbook", engine_debug["validated_playbook"])
        if engine_debug.get("capped_playbook") is not None:
            self._print_json_block("llm_capped_playbook", engine_debug["capped_playbook"])
        if engine_debug.get("execution_view") is not None:
            self._print_json_block("llm_execution_view", engine_debug["execution_view"])
        if engine_debug.get("usage") is not None:
            self._print_json_block("llm_usage", engine_debug["usage"])
        if engine_debug.get("web_search_calls") is not None:
            self._print_json_block("llm_web_search_calls", engine_debug["web_search_calls"])
        if engine_debug.get("usage_cost") is not None:
            self._print_json_block("llm_usage_cost", engine_debug["usage_cost"])
        if engine_debug.get("cost_rollup") is not None:
            self._print_json_block("llm_cost_rollup", engine_debug["cost_rollup"])
        if engine_debug.get("cost_projection") is not None:
            self._print_json_block("llm_cost_projection", engine_debug["cost_projection"])
        self._audit_event("llm_call_debug", engine_debug)
        self.current_playbook = playbook
        self._shadow_legacy_playbook = playbook
        stamp_origin_trace(playbook)
        self.current_mode = mode
        self.current_playbook_reason = reason
        self.last_playbook_query_at = time.time()
        self.print_playbook(playbook, mode, all_positions, symbol_position)
        self._audit_event(
            "playbook_selected",
            {
                "mode": mode,
                "playbook": playbook.to_dict(),
                "execution_view": build_playbook_execution_view(playbook, symbol_position),
                "had_open_position": had_open_position,
                "trade_symbol_context": trade_symbol_context,
            },
        )

        immediate_execution = self._execute_immediate_playbook_action(
            playbook,
            symbol_position,
            execution_context=immediate_execution_context,
        )
        if immediate_execution is not None:
            return
        self._arm_follow_up_plan_for_current_state(playbook, symbol_position)
        self._schedule_next_active_query(symbol_position)
    def run_forever(self) -> None:
        self._warm_up_market_catalog()
        self.log_startup()
        self._emit_startup_ready()
        # SAFE-04: risk-session steps keep their own tick during model calls.
        self._start_risk_loop()
        pending_reason: Optional[str] = None
        pending_event: Optional[Dict[str, Any]] = None
        pending_recent_events: Optional[List[Dict[str, Any]]] = None
        pending_prefetched_passive_event_judge: Optional[Dict[str, Any]] = None
        queued_passive_event: Optional[Dict[str, Any]] = None
        queued_passive_recent_events: Optional[List[Dict[str, Any]]] = None
        queued_fresh_after_stale_events: Optional[List[Dict[str, Any]]] = None
        while True:
            try:
                trader_metrics.record_loop_heartbeat()
                now = time.time()
                now_utc = datetime.fromtimestamp(now, tz=timezone.utc)
                passive_prefetch_started_this_loop = False
                ready_prefetched_passive_event_judge = self._consume_ready_passive_event_judge_prefetch()
                if ready_prefetched_passive_event_judge is not None:
                    self._append_stale_relevant_passive_tape_events(ready_prefetched_passive_event_judge)
                    if not bool(ready_prefetched_passive_event_judge.get("passive_realtime_allowed", True)):
                        selected_event = ready_prefetched_passive_event_judge.get("trigger_event")
                        judge_output = ready_prefetched_passive_event_judge.get("judge_output") or {}
                        print_line(
                            "[passive_realtime_blocked_after_step1] "
                            f"{_status_event_brief(selected_event)} | "
                            f"relevance={judge_output.get('trigger_event_relevance')} "
                            f"action={judge_output.get('action')} "
                            f"confidence={judge_output.get('trigger_confidence')}"
                        )
                        self._audit_event(
                            "passive_realtime_blocked_after_step1",
                            {
                                "trigger_event": selected_event,
                                "event_key": ready_prefetched_passive_event_judge.get("event_key", ""),
                                "trade_symbol": ready_prefetched_passive_event_judge.get("trade_symbol", ""),
                                "judge_output": judge_output,
                                "passive_realtime_debug": ready_prefetched_passive_event_judge.get("passive_realtime_debug") or {},
                                "batch_event_count": ready_prefetched_passive_event_judge.get("batch_event_count", 1),
                                "batch_candidates": ready_prefetched_passive_event_judge.get("batch_candidates") or [],
                            },
                        )
                        self._submit_shadow_gate_block(ready_prefetched_passive_event_judge, "passive_realtime_blocked_after_step1")
                        ready_prefetched_passive_event_judge = None
                    if ready_prefetched_passive_event_judge is not None:
                        passive_trade_gate = self._passive_prefetched_trade_gate_block(ready_prefetched_passive_event_judge)
                        if passive_trade_gate is not None:
                            selected_event = ready_prefetched_passive_event_judge.get("trigger_event")
                            tape_update = self._append_realtime_relevant_passive_tape_event(ready_prefetched_passive_event_judge)
                            print_line(
                                "[passive_trade_gate_blocked] "
                                f"{_status_event_brief(selected_event)} | "
                                f"relevance={passive_trade_gate.get('trigger_event_relevance')} "
                                f"action={passive_trade_gate.get('action')} "
                                f"confidence={float(passive_trade_gate.get('trigger_confidence') or 0.0):.2f} "
                                f"threshold={float(passive_trade_gate.get('threshold') or 0.0):.2f} "
                                f"reason={passive_trade_gate.get('reason')}"
                            )
                            self._audit_event(
                                "passive_trade_gate_blocked",
                                {
                                    "trigger_event": selected_event,
                                    "event_key": ready_prefetched_passive_event_judge.get("event_key", ""),
                                    "trade_symbol": ready_prefetched_passive_event_judge.get("trade_symbol", ""),
                                    "judge_output": ready_prefetched_passive_event_judge.get("judge_output") or {},
                                    "trade_gate": passive_trade_gate,
                                    "tape_update": tape_update,
                                    "batch_event_count": ready_prefetched_passive_event_judge.get("batch_event_count", 1),
                                    "batch_candidates": ready_prefetched_passive_event_judge.get("batch_candidates") or [],
                                },
                            )
                            self._submit_shadow_gate_block(ready_prefetched_passive_event_judge, "passive_trade_gate_blocked")
                            ready_prefetched_passive_event_judge = None
                    if ready_prefetched_passive_event_judge is None and queued_fresh_after_stale_events:
                        fresh_after_stale_events = [dict(item) for item in queued_fresh_after_stale_events if isinstance(item, dict)]
                        queued_fresh_after_stale_events = None
                        if fresh_after_stale_events:
                            if not self._start_passive_event_judge_prefetch(fresh_after_stale_events):
                                queued_passive_event = fresh_after_stale_events[-1]
                                queued_passive_recent_events = None
                            else:
                                passive_prefetch_started_this_loop = True
                new_events = self.events.poll()
                for _event in new_events or []:
                    trader_metrics.record_event_received(_event)
                self._remember_event_read_times(list(new_events or []))
                if new_events and not self.enable_passive_event_query:
                    # Context only: nothing downstream will act on these.
                    self._mark_intake_events_done(new_events, "context_only")
                if new_events:
                    latest_event = new_events[-1]
                    print(f"[new_events] count={len(new_events)} latest={_status_event_brief(latest_event)}")
                    self._print_json_block("new_events", new_events)
                    if self.enable_passive_event_query:
                        fresh_step1_events: List[Dict[str, Any]] = []
                        stale_step1_events: List[Dict[str, Any]] = []
                        ignored_events: List[Dict[str, Any]] = []
                        stale_events: List[Dict[str, Any]] = []
                        apply_relevance_filter = bool(getattr(self, "passive_event_relevance_filter", False))
                        for event in new_events:
                            with structured_logging.bind_trace_id(structured_logging.event_trace_id(event)):
                                passive_allowed, passive_allow_debug = self._event_allows_passive_query(event)
                                if not passive_allowed:
                                    ignored_events.append({"event": event, "relevance": passive_allow_debug})
                                    continue
                                if apply_relevance_filter:
                                    relevant, relevance_debug = self._event_is_relevant_for_passive_query(event)
                                    if not relevant:
                                        ignored_events.append({"event": event, "relevance": relevance_debug})
                                        continue
                                realtime_allowed, realtime_debug = self._event_allows_passive_realtime_trigger(event)
                                if not realtime_allowed:
                                    stale_events.append({"event": event, "realtime": realtime_debug})
                                event_for_step1 = dict(event)
                                event_for_step1["_passive_realtime_allowed"] = bool(realtime_allowed)
                                event_for_step1["_passive_realtime_debug"] = dict(realtime_debug or {})
                                if realtime_allowed:
                                    fresh_step1_events.append(event_for_step1)
                                else:
                                    stale_step1_events.append(event_for_step1)
                        if ignored_events:
                            ignored_preview = [
                                {
                                    "title": str((item.get("event") or {}).get("title", "") or ""),
                                    "source": str((item.get("event") or {}).get("source", "") or ""),
                                    "relevance": item.get("relevance", {}),
                                }
                                for item in ignored_events[-3:]
                            ]
                            ignored_titles = "; ".join(_status_event_brief(item.get("event")) for item in ignored_events[-3:])
                            print(f"[passive_events_ignored] count={len(ignored_events)} latest={ignored_titles}")
                            self._print_json_block("passive_events_ignored", ignored_preview)
                            self._audit_event("passive_events_ignored", {"count": len(ignored_events), "events": ignored_events})
                            self._mark_intake_events_done([item.get("event") for item in ignored_events], "ignored")
                        if stale_events:
                            stale_preview = [
                                {
                                    "title": str((item.get("event") or {}).get("title", "") or ""),
                                    "source": str((item.get("event") or {}).get("source", "") or ""),
                                    "published_at": str((item.get("event") or {}).get("published_at", "") or ""),
                                    "seen_at": str((item.get("event") or {}).get("seen_at", "") or ""),
                                    "realtime": item.get("realtime", {}),
                                }
                                for item in stale_events[-3:]
                            ]
                            stale_titles = "; ".join(_status_event_brief(item.get("event")) for item in stale_events[-3:])
                            threshold_seconds = max(
                                0.0,
                                float(getattr(self, "passive_max_published_age_on_seen_hours", 0.0) or 0.0) * 3600.0,
                            )
                            print(
                                "[passive_events_realtime_blocked] "
                                f"count={len(stale_events)} threshold_seconds={threshold_seconds:.1f} "
                                f"latest={stale_titles}"
                            )
                            payload = {"count": len(stale_events), "events": stale_events, "threshold_seconds": threshold_seconds}
                            self._print_json_block("passive_events_realtime_blocked", stale_preview)
                            self._audit_event("passive_events_realtime_blocked", payload)
                            self._emit_status_line(
                                "passive_events_realtime_blocked",
                                f"passive realtime blocked {len(stale_events)} stale event(s) | latest {stale_titles}",
                                {"count": len(stale_events), "events": stale_preview, "threshold_seconds": threshold_seconds},
                            )
                        if stale_step1_events and fresh_step1_events:
                            ready_prefetched_passive_event_judge = None
                            queued_fresh_after_stale_events = [dict(item) for item in fresh_step1_events]
                            if not self._start_passive_event_judge_prefetch(stale_step1_events):
                                queued_passive_event = stale_step1_events[-1]
                                queued_passive_recent_events = None
                            else:
                                passive_prefetch_started_this_loop = True
                                queued_passive_event = None
                                queued_passive_recent_events = None
                        elif stale_step1_events or fresh_step1_events:
                            step1_events = stale_step1_events or fresh_step1_events
                            ready_prefetched_passive_event_judge = None
                            if not self._start_passive_event_judge_prefetch(step1_events):
                                queued_passive_event = step1_events[-1]
                                queued_passive_recent_events = None
                            else:
                                passive_prefetch_started_this_loop = True
                                queued_passive_event = None
                                queued_passive_recent_events = None

                if pending_reason is None and ready_prefetched_passive_event_judge is not None and self.enable_passive_event_query:
                    pending_reason = "passive_event_trigger"
                    pending_event = ready_prefetched_passive_event_judge.get("trigger_event")
                    pending_recent_events = list(ready_prefetched_passive_event_judge.get("recent_events") or [])
                    pending_prefetched_passive_event_judge = None if ready_prefetched_passive_event_judge.get("prefetch_failed") else ready_prefetched_passive_event_judge
                    self._audit_event(
                        "passive_event_judge_prefetch_prioritized",
                        {
                            "trigger_event": pending_event,
                            "event_key": ready_prefetched_passive_event_judge.get("event_key", ""),
                            "trade_symbol": ready_prefetched_passive_event_judge.get("trade_symbol", ""),
                            "judge_output": ready_prefetched_passive_event_judge.get("judge_output"),
                            "judge_duplicate_candidate_count": (ready_prefetched_passive_event_judge.get("judge_debug") or {}).get("passive_event_judge_duplicate_candidate_count", 0),
                            "judge_unrelated_candidate_count": (ready_prefetched_passive_event_judge.get("judge_debug") or {}).get("passive_event_judge_unrelated_candidate_count", 0),
                            "judge_relevant_candidate_count": (ready_prefetched_passive_event_judge.get("judge_debug") or {}).get("passive_event_judge_relevant_candidate_count", 0),
                            "judge_duplicate_relevant_conflict": bool((ready_prefetched_passive_event_judge.get("judge_debug") or {}).get("passive_event_judge_duplicate_relevant_conflict", False)),
                            "judge_unrelated_relevant_conflict": bool((ready_prefetched_passive_event_judge.get("judge_debug") or {}).get("passive_event_judge_unrelated_relevant_conflict", False)),
                            "judge_confidence_adjustment": (ready_prefetched_passive_event_judge.get("judge_debug") or {}).get("passive_event_judge_confidence_adjustment") or {},
                            "judge_selected_raw_trigger_confidence": (ready_prefetched_passive_event_judge.get("judge_debug") or {}).get("passive_event_judge_selected_raw_trigger_confidence"),
                            "judge_selected_effective_trigger_confidence": (ready_prefetched_passive_event_judge.get("judge_debug") or {}).get("passive_event_judge_selected_effective_trigger_confidence"),
                            "judge_duplicate_relevant_conflict_multiplier": (ready_prefetched_passive_event_judge.get("judge_debug") or {}).get("passive_event_judge_duplicate_relevant_conflict_multiplier", 1.0),
                            "judge_unrelated_relevant_conflict_multiplier": (ready_prefetched_passive_event_judge.get("judge_debug") or {}).get("passive_event_judge_unrelated_relevant_conflict_multiplier", 1.0),
                            "recent_events_source": ready_prefetched_passive_event_judge.get("recent_events_source", ""),
                            "prefetch_failed": bool(ready_prefetched_passive_event_judge.get("prefetch_failed")),
                            "batch_event_count": ready_prefetched_passive_event_judge.get("batch_event_count", 1),
                            "batch_candidates": ready_prefetched_passive_event_judge.get("batch_candidates") or [],
                            "batch_selection_rule": ready_prefetched_passive_event_judge.get("batch_selection_rule", ""),
                            "batch_selected_index": ready_prefetched_passive_event_judge.get("batch_selected_index"),
                        },
                    )
                    ready_prefetched_passive_event_judge = None

                passive_query_in_flight = (
                    passive_prefetch_started_this_loop
                    or self._passive_event_judge_prefetch_pending()
                    or ready_prefetched_passive_event_judge is not None
                    or pending_reason == "passive_event_trigger"
                )

                pending_user_fill_events: List[Dict[str, Any]] = []
                loop_positions: Dict[str, Any] = {}
                runtime_symbol = ""
                symbol_snapshot: Dict[str, Any] = {}
                price = None
                # SAFE-04: the risk thread shares this state; hold its lock for the
                # snapshot and the risk, pending-entry and position-management steps.
                approvals_executed = False
                with risk_state_lock(self):
                    if pending_reason is None and not passive_query_in_flight:
                        # AGT-04 / review 7 C1: approved exceptional actions run here,
                        # before the snapshot is read, never inside the risk step.
                        approvals_executed = self._poll_live_approvals_before_snapshot(now)
                        self._maintain_user_fills_subscription(now)
                        if not approvals_executed:  # else the fills wait for next tick's risk step
                            pending_user_fill_events = self._drain_pending_user_fill_events()
                        self.step_pending_entry_order_session(now)

                        self._capture_risk_snapshot_token()
                        loop_positions = self.reader.get_all_positions()
                        runtime_symbol = self._runtime_symbol(loop_positions)
                        symbol_snapshot = self.reader.get_position_snapshot(runtime_symbol, all_positions=loop_positions) if runtime_symbol else self._empty_runtime_snapshot(loop_positions)
                        price = safe_float(symbol_snapshot.get("mid_price"), None)
                        self._maybe_restore_startup_live_tpsl(symbol_snapshot)

                    passive_judge_waiting = passive_query_in_flight

                    if pending_reason is None and not passive_judge_waiting and self._perform_helper_reset(now_utc):
                        pending_reason = "helper_reset_refresh"
                        pending_event = None
                        pending_recent_events = None
                        pending_prefetched_passive_event_judge = None

                    if pending_reason is None and not passive_query_in_flight and approvals_executed:
                        # The approved order just changed the position and created its risk
                        # session; the exchange may not show the fill yet. Step it next tick
                        # (its resting stop already protects it).
                        self.__dict__.pop("_risk_snapshot_token", None)
                    elif pending_reason is None and not passive_query_in_flight:
                        risk_status = self.step_risk_session(symbol_snapshot, now, fill_events=pending_user_fill_events)
                        if risk_status is None:
                            # A status the risk thread found while this loop was in a model call.
                            risk_status = self._consume_risk_loop_status()
                        if risk_status in {"take_profit_hit", "stop_loss_hit"}:
                            risk_status = None
                        if risk_status is not None and self.enable_active_query:
                            pending_reason = risk_status
                            pending_event = None
                            pending_recent_events = None
                            pending_prefetched_passive_event_judge = None

                    pm_status = None
                    if pending_reason is None and not passive_query_in_flight and getattr(self, "position_management_session", None) is not None and price is not None:
                        pm_symbol = canonicalize_execution_symbol(runtime_symbol or self.symbol or "")
                        _, symbol_snapshot, _ = self._fetch_selected_symbol_position_context(pm_symbol)
                        pm_status = self.step_position_management_session(symbol_snapshot, now)
                        if pm_status is not None and self.enable_active_query:
                            pending_reason = pm_status
                            pending_event = None
                            pending_recent_events = None
                            pending_prefetched_passive_event_judge = None

                if pending_reason is None and queued_passive_event is not None and self.enable_passive_event_query and not self._passive_event_judge_prefetch_pending():
                    pending_reason = "passive_event_trigger"
                    pending_event = queued_passive_event
                    pending_recent_events = list(queued_passive_recent_events or [])
                    pending_prefetched_passive_event_judge = None
                    queued_passive_event = None
                    queued_passive_recent_events = None

                passive_judge_pending = passive_query_in_flight

                if pending_reason is None and not passive_judge_pending and self.current_playbook is None and (self.enable_active_query or self.enable_passive_event_query):
                    if self.enable_active_query and bool(getattr(self, "enable_active_playbook", True)):
                        pending_reason = "no_active_playbook"
                        pending_recent_events = None
                        pending_prefetched_passive_event_judge = None

                if pending_reason is None and not passive_judge_pending and self.active_query_allowed_now() and now >= self.next_active_query_due_at:
                    pending_reason = "active_periodic_refresh"
                    pending_event = None
                    pending_recent_events = None
                    pending_prefetched_passive_event_judge = None

                if pending_reason is not None:
                    reason = pending_reason
                    event = pending_event
                    event_batch = list(pending_recent_events or [])
                    prefetched_passive_event_judge = pending_prefetched_passive_event_judge
                    pending_reason = None
                    pending_event = None
                    pending_recent_events = None
                    pending_prefetched_passive_event_judge = None
                    self._run_playbook_decision(
                        reason,
                        event,
                        recent_events=event_batch,
                        prefetched_passive_event_judge=prefetched_passive_event_judge,
                    )
                    time.sleep(max(0.0, self.fast_replan_delay_seconds))
                # Every intake event the loop no longer holds has been decided
                # or skipped by now (finding 1).
                self._release_completed_intake_events(
                    [queued_passive_event, queued_fresh_after_stale_events, pending_event],
                    "completed",
                )
                trader_metrics.record_loop_tick()
                self._wait_for_loop_wake(self.loop_sleep_seconds)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                trader_metrics.record_error("main_loop")
                sleep_seconds = self._runtime_error_sleep_seconds(exc)
                self._record_runtime_error(
                    "main_loop",
                    exc,
                    {
                        "pending_reason": pending_reason,
                        "has_current_playbook": self.current_playbook is not None,
                        "has_risk_session": self.risk_session is not None,
                        "has_position_management_session": getattr(self, "position_management_session", None) is not None,
                    },
                    retry_after_seconds=sleep_seconds,
                )
                pending_reason = None
                pending_event = None
                pending_recent_events = None
                pending_prefetched_passive_event_judge = None
                # The pending decision was dropped by the error: log and count it.
                self._release_completed_intake_events(
                    [queued_passive_event, queued_fresh_after_stale_events],
                    "dropped_after_loop_error",
                )
                time.sleep(sleep_seconds)
    def run_once(
        self,
        trigger_reason: str = "manual_once",
        trigger_event: Optional[Dict[str, Any]] = None,
        recent_events: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self._warm_up_market_catalog()
        self.log_startup()
        loop_positions = self.reader.get_all_positions()
        runtime_symbol = self._runtime_symbol(loop_positions)
        symbol_snapshot = self.reader.get_position_snapshot(runtime_symbol, all_positions=loop_positions) if runtime_symbol else self._empty_runtime_snapshot(loop_positions)
        self._maybe_restore_startup_live_tpsl(symbol_snapshot)
        self.query_new_playbook(trigger_reason, trigger_event, recent_events=recent_events)
