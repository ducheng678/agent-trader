"""Passive event judge and chart-context prefetch, and passive tape-event bookkeeping."""

import contextvars
import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Event
from typing import Any, Dict, List, Optional, Tuple

from market_agent.events import event_intake_key
from market_agent.logging_utils import print_line
from market_agent.openai_usage import merge_usage_costs, merge_usage_dicts
from market_agent.ops import structured_logging
from market_agent.presentation import (
    _status_event_brief,
)
from market_agent.symbols import canonicalize_execution_symbol
from market_agent.utils import safe_float


class PassivePrefetchMixin:
    """Passive event judge and chart-context prefetch, and passive tape-event bookkeeping."""

    def _build_prefetched_passive_query_trade_symbol_context(self, prefetched_context: Dict[str, Any]) -> Dict[str, Any]:
        context = dict(prefetched_context or {}) if isinstance(prefetched_context, dict) else {}
        configured_context = dict(getattr(self, "trade_symbol_context", {}) or {})
        if not configured_context:
            raise RuntimeError("TRADE_SYMBOL context is not configured.")
        configured_symbol = canonicalize_execution_symbol(configured_context.get("execution_symbol", ""))
        execution_symbol = canonicalize_execution_symbol(context.get("execution_symbol", ""))
        tokens = [
            context.get("display_name", ""),
            context.get("display_symbol", ""),
            context.get("trade_symbol_key", ""),
            context.get("candidate_key", ""),
            context.get("canonical_symbol_key", ""),
            execution_symbol,
        ]
        for token in tokens:
            selected_context = self._find_trade_symbol_by_selected_symbol(str(token or ""), dict(getattr(self, "trade_symbol_context", {}) or {}))
            if selected_context is not None:
                return dict(selected_context)
        if execution_symbol and configured_symbol and execution_symbol != configured_symbol:
            raise RuntimeError(
                f"Passive prefetch symbol {execution_symbol} does not match configured TRADE_SYMBOL {configured_symbol}."
            )
        return configured_context

    @staticmethod
    def _update_trade_symbol_context_price(
        trade_symbol_context: Dict[str, Any],
        symbol: str,
        current_price: Optional[float],
    ) -> Dict[str, Any]:
        target_symbol = canonicalize_execution_symbol(symbol)
        context = dict(trade_symbol_context or {}) if isinstance(trade_symbol_context, dict) else {}
        if canonicalize_execution_symbol(context.get("execution_symbol", "")) == target_symbol:
            context["current_price"] = current_price
        return context

    def _passive_event_judge_prefetch_event_key(self, event: Optional[Dict[str, Any]]) -> str:
        if hasattr(self, "_passive_event_buffer_key"):
            try:
                return str(self._passive_event_buffer_key(event) or "")
            except Exception:
                pass
        if not isinstance(event, dict):
            return ""
        source = str(event.get("source", "") or "").strip()
        item_id = str(event.get("item_id", "") or "").strip()
        title = str(event.get("title", "") or "").strip()
        event_timestamp = str(event.get("event_timestamp", "") or event.get("published_at", "") or event.get("seen_at", "") or "").strip()
        return f"{source}:{item_id}:{title}:{event_timestamp}"

    def _passive_event_judge_prefetch_executor(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_passive_event_judge_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="passive-step1")
            self._passive_event_judge_executor = executor
        return executor

    def _passive_chart_context_prefetch_executor(self) -> ThreadPoolExecutor:
        executor = getattr(self, "_passive_chart_context_executor", None)
        if executor is None:
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="passive-chart")
            self._passive_chart_context_executor = executor
        return executor

    def _passive_event_judge_wake_event(self) -> Event:
        wake_event = getattr(self, "_passive_event_judge_ready_event", None)
        if not isinstance(wake_event, Event):
            wake_event = Event()
            self._passive_event_judge_ready_event = wake_event
        return wake_event

    def _signal_passive_event_judge_ready(self, _future: Future) -> None:
        self._passive_event_judge_wake_event().set()

    def _shutdown_passive_event_judge_prefetch(self) -> None:
        executor = getattr(self, "_passive_event_judge_executor", None)
        chart_executor = getattr(self, "_passive_chart_context_executor", None)
        try:
            pending_judge = self._passive_event_judge_held_events()
        except Exception:
            pending_judge = []
        pending_keys = list(dict.fromkeys(event_intake_key(item) or "<unkeyed>" for item in pending_judge))
        if pending_keys:
            # Review 1, finding 1: never drop queued or running judge work silently.
            print_line(f"[warn] passive_event_judge_work_abandoned count={len(pending_keys)} keys={pending_keys[:20]}")
        abandon = getattr(getattr(self, "events", None), "abandon_in_flight", None)
        if callable(abandon):
            try:
                abandon("shutdown")
            except Exception as exc:
                print_line(f"[warn] events_abandon_in_flight_failed error={exc!r}")
        self._passive_event_judge_executor = None
        self._passive_chart_context_executor = None
        self._passive_event_judge_future = None
        self._passive_event_judge_request = None
        self._passive_event_judge_queued_event = None
        if executor is not None:
            executor.shutdown(wait=False, cancel_futures=True)
        if chart_executor is not None:
            chart_executor.shutdown(wait=False, cancel_futures=True)

    def _passive_event_judge_prefetch_pending(self) -> bool:
        future = getattr(self, "_passive_event_judge_future", None)
        return isinstance(future, Future) and not future.done()

    @staticmethod
    def _normalize_passive_event_judge_prefetch_events(events: Any) -> List[Dict[str, Any]]:
        if isinstance(events, dict):
            return [dict(events)]
        if isinstance(events, list):
            return [dict(event) for event in events if isinstance(event, dict)]
        return []

    def _build_lightweight_passive_trade_symbol_context(self) -> Dict[str, Any]:
        preferred_symbol = canonicalize_execution_symbol(getattr(self, "symbol", "") or "")
        configured_context = dict(getattr(self, "trade_symbol_context", {}) or {})
        if not configured_context:
            raise RuntimeError("TRADE_SYMBOL context is not configured.")
        configured_symbol = canonicalize_execution_symbol(configured_context.get("execution_symbol", ""))
        if preferred_symbol and configured_symbol and preferred_symbol != configured_symbol:
            raise RuntimeError(
                f"Active symbol {preferred_symbol} does not match configured TRADE_SYMBOL {configured_symbol}."
            )
        item = configured_context
        execution_symbol = canonicalize_execution_symbol(item.get("execution_symbol", ""))
        return {
            "trade_symbol_key": str(item.get("trade_symbol_key", "") or item.get("candidate_key", "") or "").strip().upper(),
            "canonical_symbol_key": str(item.get("canonical_symbol_key", "") or item.get("trade_symbol_key", "") or item.get("candidate_key", "") or "").strip().upper(),
            "market_name": str(item.get("market_name", "") or "").strip(),
            "display_symbol": str(item.get("display_symbol", "") or item.get("display_name", "") or "").strip(),
            "display_name": str(item.get("display_name", "") or "").strip(),
            "configured_execution_symbol": canonicalize_execution_symbol(item.get("configured_execution_symbol", "")),
            "execution_symbol": execution_symbol,
            "tradable_on_hyperliquid": bool(execution_symbol),
            "current_price": None,
            "market_spec": {},
        }

    def _build_passive_event_judge_prefetch_request(self, event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not isinstance(event, dict):
            return None
        event_payload = dict(event)
        passive_realtime_allowed = bool(event_payload.pop("_passive_realtime_allowed", True))
        passive_realtime_debug = event_payload.pop("_passive_realtime_debug", {})
        if not isinstance(passive_realtime_debug, dict):
            passive_realtime_debug = {}
        trade_symbol_context = self._build_lightweight_passive_trade_symbol_context()
        active_symbol = canonicalize_execution_symbol(getattr(self, "symbol", "") or "")
        market_mainline_context, market_mainline_debug = self.engine._get_cached_helper_market_mainline_context(
            trade_symbol_context=trade_symbol_context,
            active_symbol=active_symbol,
        )
        selection_context = self.engine._sanitize_playbook_trade_symbol_context(trade_symbol_context)
        selected_context = self.engine._select_playbook_trade_symbol_context(
            selection_context,
            active_symbol=active_symbol,
            market_mainline_context=market_mainline_context,
        )
        if selected_context is None:
            return None
        trade_symbol = str(
            selected_context.get("display_name", "")
            or selected_context.get("trade_symbol_key", "")
            or selected_context.get("candidate_key", "")
            or ""
        ).strip()
        if not trade_symbol:
            return None
        passive_recent_symbol = self._normalize_passive_event_symbol(getattr(self, "passive_llm_recent_events_symbol", ""))
        trade_symbol_normalized = self._normalize_passive_event_symbol(trade_symbol)
        if passive_recent_symbol and passive_recent_symbol == trade_symbol_normalized:
            recent_events = [
                dict(item)
                for item in list(getattr(self, "passive_llm_recent_events", []) or [])
                if isinstance(item, dict)
            ]
        else:
            recent_events = []
        search_mode = self.engine._resolve_search_mode("passive_event_trigger")
        if search_mode == "context_only":
            phase = "context_only"
        elif search_mode == "always":
            phase = "verified"
        else:
            phase = "fast"
        return {
            "event_key": self._passive_event_judge_prefetch_event_key(event_payload),
            "trigger_event": event_payload,
            "recent_events": recent_events,
            "recent_events_source": str(getattr(self, "passive_llm_recent_events_source", "") or ""),
            "market_mainline_context": market_mainline_context,
            "market_mainline_call_debug": market_mainline_debug,
            "trade_symbol": trade_symbol,
            "trade_symbol_context": dict(selected_context),
            "phase": phase,
            "reasoning_effort": self.engine._resolve_reasoning_effort("passive_event_trigger"),
            "passive_realtime_allowed": passive_realtime_allowed,
            "passive_realtime_debug": passive_realtime_debug,
            "started_at": time.time(),
        }

    def _build_prefetched_passive_chart_context(self, selected_context: Dict[str, Any]) -> Dict[str, Any]:
        started_at = time.time()
        chart_input_context: Dict[str, Any] = {}
        error = ""
        try:
            builder = getattr(self.engine, "chart_context_builder", None)
            if callable(builder):
                chart_candidate = dict(selected_context or {})
                chart_candidate["_chart_mode"] = "passive"
                built_context = builder(chart_candidate)
                if isinstance(built_context, dict):
                    chart_input_context = dict(built_context)
                    if not bool(getattr(self.engine, "include_passive_chart_images", False)):
                        chart_input_context = {
                            **chart_input_context,
                            "input_images": [],
                            "debug_images": [],
                            "image_count": 0,
                        }
        except Exception as exc:
            error = str(exc)
            chart_input_context = {}
        completed_at = time.time()
        return {
            "chart_input_context": chart_input_context,
            "started_at": started_at,
            "completed_at": completed_at,
            "duration_seconds": max(0.0, completed_at - started_at),
            "error": error,
        }

    def _attach_passive_chart_context_prefetch(self, request: Dict[str, Any]) -> None:
        selected_context = request.get("trade_symbol_context")
        if not isinstance(selected_context, dict) or not selected_context:
            return
        builder = getattr(self.engine, "chart_context_builder", None)
        if not callable(builder):
            return
        future = self._passive_chart_context_prefetch_executor().submit(
            self._build_prefetched_passive_chart_context,
            dict(selected_context),
        )
        request["chart_context_future"] = future
        request["chart_context_started_at"] = time.time()

    def _run_passive_event_judge_prefetch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        judge_output, judge_debug = self.engine._call_passive_event_judge(
            phase=str(request.get("phase", "fast") or "fast"),
            trigger_event=request.get("trigger_event"),
            recent_events=list(request.get("recent_events") or []),
            market_mainline_context=request.get("market_mainline_context"),
            reasoning_effort=str(request.get("reasoning_effort", "") or self.engine._resolve_reasoning_effort("passive_event_trigger")),
            trade_symbol=str(request.get("trade_symbol", "") or ""),
        )
        return {
            **dict(request),
            "judge_output": judge_output,
            "judge_debug": judge_debug,
            "completed_at": time.time(),
        }

    @staticmethod
    def _passive_event_judge_result_confidence(result: Dict[str, Any]) -> float:
        judge_output = result.get("judge_output") if isinstance(result, dict) else None
        if not isinstance(judge_output, dict):
            return 0.0
        return min(1.0, max(0.0, float(safe_float(judge_output.get("trigger_confidence"), 0.0) or 0.0)))

    def _run_passive_event_judge_batch_prefetch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        event_requests = [
            dict(item)
            for item in list(request.get("event_requests") or [])
            if isinstance(item, dict)
        ]
        if not event_requests:
            raise RuntimeError("Passive event judge batch has no valid event requests")

        def run_event_request(index_and_request: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
            index, event_request = index_and_request
            try:
                result = self._run_passive_event_judge_prefetch(event_request)
                result["batch_index"] = index
                return result
            except Exception as exc:
                return {
                    **dict(event_request),
                    "batch_index": index,
                    "prefetch_failed": True,
                    "error": f"{type(exc).__name__}: {exc}",
                    "completed_at": time.time(),
                }

        max_workers = max(1, len(event_requests))
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="passive-step1-event") as executor:
            event_results = list(executor.map(run_event_request, enumerate(event_requests)))

        valid_results = [
            result
            for result in event_results
            if isinstance(result, dict)
            and not result.get("prefetch_failed")
            and isinstance(result.get("judge_output"), dict)
        ]
        if valid_results:
            relevant_results = [
                result
                for result in valid_results
                if str((result.get("judge_output") or {}).get("trigger_event_relevance", "") or "").strip().lower() == "relevant"
            ]
            realtime_relevant_results = [
                result
                for result in relevant_results
                if bool(result.get("passive_realtime_allowed", True))
            ]
            duplicate_results = [
                result
                for result in valid_results
                if str((result.get("judge_output") or {}).get("trigger_event_relevance", "") or "").strip().lower() == "duplicate"
            ]
            unrelated_results = [
                result
                for result in valid_results
                if str((result.get("judge_output") or {}).get("trigger_event_relevance", "") or "").strip().lower() == "unrelated"
            ]
            selection_pool = realtime_relevant_results or relevant_results or unrelated_results or duplicate_results or valid_results
            selected_result = max(
                selection_pool,
                key=lambda result: (
                    self._passive_event_judge_result_confidence(result),
                    int(result.get("batch_index", 0) or 0),
                ),
            )
        else:
            selected_result = event_results[-1]

        batch_completed_at = time.time()
        batch_candidates = []
        combined_usage: Optional[Dict[str, Any]] = None
        combined_usage_cost: Optional[Dict[str, Any]] = None
        combined_web_search_tool_calls = 0
        combined_web_search_calls: List[Dict[str, Any]] = []
        response_ids: List[str] = []
        for result in event_results:
            judge_output = result.get("judge_output") if isinstance(result, dict) else {}
            judge_debug = result.get("judge_debug") if isinstance(result, dict) else {}
            if isinstance(judge_debug, dict) and not result.get("prefetch_failed"):
                combined_usage = merge_usage_dicts(combined_usage, judge_debug.get("usage"))
                combined_usage_cost = merge_usage_costs(combined_usage_cost, judge_debug.get("usage_cost"))
                combined_web_search_tool_calls += int(judge_debug.get("web_search_tool_calls", 0) or 0)
                combined_web_search_calls.extend(list(judge_debug.get("web_search_calls") or []))
                response_id = str(judge_debug.get("response_id", "") or "").strip()
                if response_id:
                    response_ids.append(response_id)
            batch_candidates.append(
                {
                    "batch_index": result.get("batch_index"),
                    "event_key": result.get("event_key", ""),
                    "source": str((result.get("trigger_event") or {}).get("source", "") or ""),
                    "title": str((result.get("trigger_event") or {}).get("title", "") or ""),
                    "status": "error" if result.get("prefetch_failed") else "ok",
                    "error": str(result.get("error", "") or ""),
                    "action": (judge_output or {}).get("action") if isinstance(judge_output, dict) else None,
                    "trigger_event_relevance": (judge_output or {}).get("trigger_event_relevance") if isinstance(judge_output, dict) else None,
                    "trigger_confidence": self._passive_event_judge_result_confidence(result),
                    "passive_realtime_allowed": bool(result.get("passive_realtime_allowed", True)),
                    "passive_realtime_debug": result.get("passive_realtime_debug") or {},
                    "duration_seconds": max(
                        0.0,
                        float(result.get("completed_at", batch_completed_at) or batch_completed_at)
                        - float(result.get("started_at", request.get("started_at", batch_completed_at)) or request.get("started_at", batch_completed_at) or batch_completed_at),
                    ),
                }
            )
        stale_relevant_tape_events = []
        for result in event_results:
            judge_output = result.get("judge_output") if isinstance(result, dict) else {}
            if (
                isinstance(judge_output, dict)
                and str(judge_output.get("trigger_event_relevance", "") or "").strip().lower() == "relevant"
                and not bool(result.get("passive_realtime_allowed", True))
                and not result.get("prefetch_failed")
            ):
                judge_debug = result.get("judge_debug") if isinstance(result.get("judge_debug"), dict) else {}
                tape_event = judge_debug.get("trigger_event_for_llm")
                if not isinstance(tape_event, dict):
                    tape_event = result.get("trigger_event") if isinstance(result.get("trigger_event"), dict) else {}
                stale_relevant_tape_events.append(
                    {
                        "event_key": result.get("event_key", ""),
                        "trigger_event": dict(tape_event),
                        "trade_symbol": str(result.get("trade_symbol", "") or ""),
                        "judge_output": dict(judge_output),
                        "passive_realtime_debug": result.get("passive_realtime_debug") or {},
                    }
                )

        selected = dict(selected_result)
        selected["started_at"] = request.get("started_at", selected.get("started_at", time.time()))
        selected["completed_at"] = batch_completed_at
        selected["batch_event_count"] = len(event_requests)
        selected["batch_candidates"] = batch_candidates
        selected["batch_selection_rule"] = "realtime_relevant_max_then_relevant_tape_only_then_unrelated_then_duplicate"
        selected["batch_selected_index"] = selected.get("batch_index")
        selected["batch_selected_event_key"] = selected.get("event_key", "")
        selected["stale_relevant_tape_events"] = stale_relevant_tape_events
        if isinstance(selected.get("judge_debug"), dict):
            selected_judge_debug = dict(selected.get("judge_debug") or {})
            selected_judge_debug.update(
                {
                    "response_id": "+".join(response_ids) or selected_judge_debug.get("response_id", ""),
                    "usage": combined_usage,
                    "usage_cost": combined_usage_cost,
                    "web_search_tool_calls": combined_web_search_tool_calls,
                    "web_search_calls": combined_web_search_calls,
                    "passive_event_judge_batch_event_count": len(event_requests),
                    "passive_event_judge_batch_candidates": batch_candidates,
                    "passive_event_judge_batch_selection_rule": "realtime_relevant_max_then_relevant_tape_only_then_unrelated_then_duplicate",
                    "passive_event_judge_batch_selected_index": selected.get("batch_index"),
                    "passive_event_judge_batch_selected_event_key": selected.get("event_key", ""),
                }
            )
            selected["judge_debug"] = selected_judge_debug
        for key in ("chart_context_future", "chart_context_started_at"):
            if key in request and key not in selected:
                selected[key] = request.get(key)
        return selected

    def _build_passive_event_judge_batch_prefetch_request(self, events: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        event_requests = [
            request
            for request in (self._build_passive_event_judge_prefetch_request(event) for event in events)
            if isinstance(request, dict)
        ]
        if not event_requests:
            return None
        started_at = time.time()
        latest_event = events[-1] if events else {}
        batch_request: Dict[str, Any] = {
            "event_key": "|".join(str(item.get("event_key", "") or "") for item in event_requests),
            "trigger_event": dict(latest_event),
            "event_requests": event_requests,
            "batch_event_count": len(event_requests),
            "started_at": started_at,
            "trade_symbol": str(event_requests[0].get("trade_symbol", "") or ""),
            "trade_symbol_context": dict(event_requests[0].get("trade_symbol_context") or {}),
            "phase": str(event_requests[0].get("phase", "") or ""),
            "reasoning_effort": str(event_requests[0].get("reasoning_effort", "") or ""),
            "passive_realtime_allowed": any(bool(item.get("passive_realtime_allowed", True)) for item in event_requests),
        }
        if any(bool(item.get("passive_realtime_allowed", True)) for item in event_requests):
            self._attach_passive_chart_context_prefetch(batch_request)
        return batch_request

    def _start_passive_event_judge_prefetch(self, event: Any) -> bool:
        events = self._normalize_passive_event_judge_prefetch_events(event)
        if not events:
            return False
        future = getattr(self, "_passive_event_judge_future", None)
        if isinstance(future, Future) and not future.done():
            self._passive_event_judge_queued_event = [dict(item) for item in events]
            self._audit_event(
                "passive_event_judge_prefetch_queued",
                {
                    "trigger_event": events[-1],
                    "event_count": len(events),
                    "event_keys": [self._passive_event_judge_prefetch_event_key(item) for item in events],
                },
            )
            return True
        request = self._build_passive_event_judge_batch_prefetch_request(events)
        if not request:
            return False
        self._passive_event_judge_request = dict(request)
        # Run the judge under the latest event's trace ID (contextvars do not
        # cross into executor threads on their own).
        with structured_logging.bind_trace_id(structured_logging.event_trace_id(events[-1])):
            judge_context = contextvars.copy_context()
        self._passive_event_judge_future = self._passive_event_judge_prefetch_executor().submit(
            judge_context.run,
            self._run_passive_event_judge_batch_prefetch,
            dict(request),
        )
        self._passive_event_judge_future.add_done_callback(self._signal_passive_event_judge_ready)
        print_line(f"[passive_event_judge_prefetch_started] count={len(events)} latest={_status_event_brief(events[-1])}")
        self._audit_event(
            "passive_event_judge_prefetch_started",
            {
                "trigger_event": events[-1],
                "events": events,
                "event_count": len(events),
                "event_key": request.get("event_key", ""),
                "trade_symbol": request.get("trade_symbol", ""),
                "phase": request.get("phase", ""),
                "chart_context_prefetch_started": bool(request.get("chart_context_future")),
            },
        )
        return True

    def _consume_ready_passive_event_judge_prefetch(self) -> Optional[Dict[str, Any]]:
        future = getattr(self, "_passive_event_judge_future", None)
        if not isinstance(future, Future) or not future.done():
            return None
        request = dict(getattr(self, "_passive_event_judge_request", {}) or {})
        self._passive_event_judge_future = None
        self._passive_event_judge_request = None
        try:
            result = future.result()
            duration = max(0.0, float(result.get("completed_at", time.time()) or time.time()) - float(result.get("started_at", time.time()) or time.time()))
            batch_count = max(1, int(result.get("batch_event_count", 1) or 1))
            batch_prefix = f"batch_count={batch_count} selected=" if batch_count > 1 else ""
            print_line(
                "[passive_event_judge_prefetch_done] "
                f"{batch_prefix}{_status_event_brief(result.get('trigger_event'))} | "
                f"relevance={result.get('judge_output', {}).get('trigger_event_relevance')} "
                f"action={result.get('judge_output', {}).get('action')} "
                f"confidence={result.get('judge_output', {}).get('trigger_confidence')} "
                f"{duration:.2f}s"
            )
            self._audit_event(
                "passive_event_judge_prefetch_done",
                {
                    "trigger_event": result.get("trigger_event"),
                    "event_key": result.get("event_key", ""),
                    "trade_symbol": result.get("trade_symbol", ""),
                    "duration_seconds": duration,
                    "recent_events_source": result.get("recent_events_source", ""),
                    "judge_output": result.get("judge_output"),
                    "judge_candidates": (result.get("judge_debug") or {}).get("passive_event_judge_candidates") or [],
                    "judge_selection_rule": (result.get("judge_debug") or {}).get("passive_event_judge_selection_rule", ""),
                    "judge_selected_sample_index": (result.get("judge_debug") or {}).get("passive_event_judge_selected_sample_index"),
                    "judge_duplicate_candidate_count": (result.get("judge_debug") or {}).get("passive_event_judge_duplicate_candidate_count", 0),
                    "judge_unrelated_candidate_count": (result.get("judge_debug") or {}).get("passive_event_judge_unrelated_candidate_count", 0),
                    "judge_relevant_candidate_count": (result.get("judge_debug") or {}).get("passive_event_judge_relevant_candidate_count", 0),
                    "judge_duplicate_relevant_conflict": bool((result.get("judge_debug") or {}).get("passive_event_judge_duplicate_relevant_conflict", False)),
                    "judge_unrelated_relevant_conflict": bool((result.get("judge_debug") or {}).get("passive_event_judge_unrelated_relevant_conflict", False)),
                    "judge_confidence_adjustment": (result.get("judge_debug") or {}).get("passive_event_judge_confidence_adjustment") or {},
                    "judge_selected_raw_trigger_confidence": (result.get("judge_debug") or {}).get("passive_event_judge_selected_raw_trigger_confidence"),
                    "judge_selected_effective_trigger_confidence": (result.get("judge_debug") or {}).get("passive_event_judge_selected_effective_trigger_confidence"),
                    "judge_duplicate_relevant_conflict_multiplier": (result.get("judge_debug") or {}).get("passive_event_judge_duplicate_relevant_conflict_multiplier", 1.0),
                    "judge_unrelated_relevant_conflict_multiplier": (result.get("judge_debug") or {}).get("passive_event_judge_unrelated_relevant_conflict_multiplier", 1.0),
                    "batch_event_count": batch_count,
                    "batch_candidates": result.get("batch_candidates") or [],
                    "batch_selection_rule": result.get("batch_selection_rule", ""),
                    "batch_selected_index": result.get("batch_selected_index"),
                    "batch_selected_event_key": result.get("batch_selected_event_key", ""),
                    "passive_realtime_allowed": bool(result.get("passive_realtime_allowed", True)),
                    "passive_realtime_debug": result.get("passive_realtime_debug") or {},
                    "stale_relevant_tape_events": result.get("stale_relevant_tape_events") or [],
                    "chart_context_prefetch_done": bool(
                        isinstance(result.get("chart_context_future"), Future)
                        and result.get("chart_context_future").done()
                    ),
                },
            )
        except Exception as exc:
            result = {
                **request,
                "prefetch_failed": True,
                "error": str(exc),
                "completed_at": time.time(),
            }
            self._audit_event(
                "passive_event_judge_prefetch_failed",
                {
                    "trigger_event": request.get("trigger_event"),
                    "event_key": request.get("event_key", ""),
                    "trade_symbol": request.get("trade_symbol", ""),
                    "message": str(exc),
                },
            )
        queued_event = getattr(self, "_passive_event_judge_queued_event", None)
        self._passive_event_judge_queued_event = None
        queued_events = self._normalize_passive_event_judge_prefetch_events(queued_event)
        if queued_events:
            self._start_passive_event_judge_prefetch(queued_event)
            if result and not result.get("prefetch_failed"):
                self._audit_event(
                    "passive_event_judge_prefetch_discarded",
                    {
                        "discarded_event": result.get("trigger_event"),
                        "replacement_event": queued_events[-1],
                        "replacement_event_count": len(queued_events),
                    },
                )
            return None
        return result

    def _append_stale_relevant_passive_tape_events(self, result: Optional[Dict[str, Any]]) -> int:
        if not isinstance(result, dict):
            return 0
        appended: List[Dict[str, Any]] = []
        seen_keys: set = set()
        for item in list(result.get("stale_relevant_tape_events") or []):
            if not isinstance(item, dict):
                continue
            event = item.get("trigger_event")
            if not isinstance(event, dict):
                continue
            trade_symbol = str(item.get("trade_symbol", "") or result.get("trade_symbol", "") or "").strip()
            if not trade_symbol:
                continue
            event_key = str(item.get("event_key", "") or "").strip()
            dedupe_key = event_key or json.dumps(event, sort_keys=True, ensure_ascii=False)
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            self._append_passive_llm_recent_event(event, trade_symbol)
            appended.append(
                {
                    "event_key": event_key,
                    "trigger_event": event,
                    "trade_symbol": trade_symbol,
                    "judge_output": item.get("judge_output") if isinstance(item.get("judge_output"), dict) else {},
                    "passive_realtime_debug": item.get("passive_realtime_debug") if isinstance(item.get("passive_realtime_debug"), dict) else {},
                }
            )
        if appended:
            print_line(
                "[passive_stale_relevant_tape_update] "
                f"count={len(appended)} latest={_status_event_brief(appended[-1].get('trigger_event'))}"
            )
            self._audit_event(
                "passive_stale_relevant_tape_update",
                {"count": len(appended), "events": appended},
            )
        return len(appended)

    def _passive_prefetched_trade_gate_block(self, result: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not isinstance(result, dict) or result.get("prefetch_failed"):
            return None
        if not bool(result.get("passive_realtime_allowed", True)):
            return None
        judge_output = result.get("judge_output")
        if not isinstance(judge_output, dict):
            return None
        relevance = str(judge_output.get("trigger_event_relevance", "") or "").strip().lower()
        if relevance != "relevant":
            return None
        action = str(judge_output.get("action", "no_trade") or "no_trade").strip().lower()
        confidence = min(1.0, max(0.0, float(safe_float(judge_output.get("trigger_confidence"), 0.0) or 0.0)))
        trade_symbol = str(result.get("trade_symbol", "") or "").strip()
        threshold_fn = getattr(self.engine, "_passive_trade_confidence_threshold", None)
        threshold = (
            min(1.0, max(0.0, float(safe_float(threshold_fn(trade_symbol), 0.0) or 0.0)))
            if callable(threshold_fn)
            else 0.0
        )
        if action == "no_trade":
            reason = "step1_no_trade"
        elif confidence < threshold:
            reason = "below_trade_confidence_threshold"
        else:
            return None
        return {
            "reason": reason,
            "threshold": threshold,
            "trigger_confidence": confidence,
            "trigger_event_relevance": relevance,
            "action": action,
            "trade_symbol": trade_symbol,
        }

    def _append_realtime_relevant_passive_tape_event(self, result: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if not isinstance(result, dict):
            return None
        judge_output = result.get("judge_output")
        if not isinstance(judge_output, dict):
            return None
        if str(judge_output.get("trigger_event_relevance", "") or "").strip().lower() != "relevant":
            return None
        trade_symbol = str(result.get("trade_symbol", "") or "").strip()
        if not trade_symbol:
            return None
        judge_debug = result.get("judge_debug") if isinstance(result.get("judge_debug"), dict) else {}
        tape_event = judge_debug.get("trigger_event_for_llm")
        if not isinstance(tape_event, dict):
            tape_event = result.get("trigger_event") if isinstance(result.get("trigger_event"), dict) else {}
        if not tape_event:
            return None
        self._append_passive_llm_recent_event(tape_event, trade_symbol)
        trigger_event = result.get("trigger_event") if isinstance(result.get("trigger_event"), dict) else tape_event
        self._remember_llm_relevant_passive_event(trigger_event, trade_symbol)
        return {
            "event_key": str(result.get("event_key", "") or ""),
            "trigger_event": dict(tape_event),
            "trade_symbol": trade_symbol,
            "judge_output": dict(judge_output),
        }
