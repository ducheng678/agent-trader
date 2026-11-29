"""``DECISION_SOURCE=governed``: the governed workflow decides, the normal path executes.

:class:`GovernedDecisionEngine` stands in for the legacy engine's
``get_playbook`` only; every other attribute (helper context, search modes,
chart builders) is delegated to the legacy engine. The governed intent is
turned into an ordinary ``GenericPlaybook`` without size, so the loop's
stop-derived sizing, the execution gateway and the pre-trade guard (with
canary-scaled limits, see ``PreTradeGuard.for_governed_intents``) apply
exactly as for legacy decisions.

Fail-safe rules: any runner error, timeout, stale or untimestamped market
snapshot, deferred (observation) intent or malformed level produces a
no-trade playbook. Exits are never produced here; the risk session keeps
managing open positions. This engine is only installed when
:func:`~market_agent.convergence.config.resolve_decision_source` allowed
``governed`` (a released policy with a ``convergence`` section).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, Optional, Tuple

from market_agent.convergence import decisions
from market_agent.convergence.request_builder import LiveContext, build_workflow_request, stamped_snapshot, workflow_id_for
from market_agent.convergence.runner import Runner, normalise_run
from market_agent.models import EntryPlan, StrategyDecision
from market_agent.ops import structured_logging
from market_agent.playbook import GenericPlaybook
from market_agent.runtime_views import build_empty_strategy_decision, build_playbook_execution_view
from market_agent.workflow_risk_gate import DEFAULT_MAX_MARKET_DATA_AGE_SECONDS, measure_market_data_freshness

_logger = logging.getLogger("market_agent.convergence.governed")


def _no_trade_playbook(reason: str, *, symbol: str = "", passive: bool = False) -> GenericPlaybook:
    return GenericPlaybook(
        display_answer=f"governed workflow: no trade ({reason})",
        current_bias="neutral",
        trigger_event_relevance="not_applicable",
        trigger_confidence=0.0 if passive else None,
        selected_symbol=symbol,
        selection_reason=f"governed_no_trade:{reason}",
        entry_plan=EntryPlan(execute_now=False, action_decision=build_empty_strategy_decision(), scenario=None),
    )


class GovernedDecisionEngine:
    def __init__(
        self,
        legacy_engine: Any,
        runner: Runner,
        *,
        canary_fraction: float,
        max_market_data_age_seconds: float = DEFAULT_MAX_MARKET_DATA_AGE_SECONDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        object.__setattr__(self, "_legacy", legacy_engine)
        self.runner = runner
        self.canary_fraction = float(canary_fraction)
        self.max_market_data_age_seconds = float(max_market_data_age_seconds)
        self.clock = clock
        self.last_call_debug: Dict[str, Any] = {}
        self.decision_source = "governed"

    _OWN = frozenset({"runner", "canary_fraction", "max_market_data_age_seconds", "clock", "last_call_debug",
                      "decision_source"})

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_legacy"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        # The loop sets engine attributes (symbol, callbacks); they belong to the legacy engine.
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_legacy"), name, value)

    def _select_context(self, trade_symbol_context: Dict[str, Any], active_symbol: str) -> Optional[Dict[str, Any]]:
        legacy = object.__getattribute__(self, "_legacy")
        try:
            sanitized = legacy._sanitize_playbook_trade_symbol_context(dict(trade_symbol_context or {}))
            selected = legacy._select_playbook_trade_symbol_context(
                sanitized, active_symbol=active_symbol, market_mainline_context=None
            )
        except Exception:
            selected = dict(trade_symbol_context or {}) or None
        return dict(selected) if isinstance(selected, dict) and selected else None

    def get_playbook(
        self,
        user_query: str,
        event_tape: Any,
        trigger_reason: str,
        trigger_event: Optional[Dict[str, Any]],
        recent_events: Any = None,
        trade_symbol_context: Optional[Dict[str, Any]] = None,
        active_symbol: Optional[str] = None,
        has_live_position: bool = False,
        prefetched_passive_event_judge: Optional[Dict[str, Any]] = None,
    ) -> Tuple[GenericPlaybook, str]:
        del prefetched_passive_event_judge
        passive = trigger_reason == "passive_event_trigger"
        now = self.clock()
        selected = self._select_context(dict(trade_symbol_context or {}), str(active_symbol or ""))
        label = str((selected or {}).get("display_name", "") or (selected or {}).get("trade_symbol_key", "")
                    or (selected or {}).get("candidate_key", "") or active_symbol or "").strip()
        self.last_call_debug = {"mode": "governed", "trade_symbol_context": selected or {}, "usage": {},
                                "usage_cost": {}, "web_search_tool_calls": 0, "web_search_calls": [],
                                "decision_source": "governed", "canary_fraction": self.canary_fraction}
        if selected is None:
            playbook = _no_trade_playbook("no_trade_symbol_context", passive=passive)
            return self._finish(playbook, "no_trade_symbol_context", None)
        snapshot = stamped_snapshot(selected, now) or {}
        freshness = measure_market_data_freshness(snapshot, request_epoch=now,
                                                  max_age_seconds=self.max_market_data_age_seconds)
        violation = freshness.violation()
        if violation:
            return self._finish(_no_trade_playbook(violation, symbol=label, passive=passive), violation, None)
        context = LiveContext(
            trace_id=structured_logging.get_trace_id() or structured_logging.new_trace_id(),
            reason=trigger_reason, symbol=str((selected or {}).get("execution_symbol", "") or active_symbol or ""),
            trigger_event=trigger_event, recent_events=list(recent_events or []), event_tape=list(event_tape or []),
            trade_symbol_context=snapshot, user_query=user_query, has_live_position=bool(has_live_position),
            captured_at=now,
        )
        workflow_id = workflow_id_for(context).replace("shadow-", "governed-")
        try:
            request = build_workflow_request(context, workflow_id=workflow_id)
            started = time.monotonic()
            run = normalise_run(self.runner(request), (time.monotonic() - started) * 1000.0)
        except Exception as exc:
            _logger.error("governed decision failed (%s); no new entry", type(exc).__name__)
            return self._finish(_no_trade_playbook("governed_run_failed", symbol=label, passive=passive),
                                f"governed_run_failed:{type(exc).__name__}", None)
        record = decisions.governed_decision_from_result(run.result, symbol=label)
        self.last_call_debug["governed_run"] = {"workflow_id": workflow_id, "latency_ms": run.latency_ms,
                                                "cost_usd": run.cost_usd,
                                                "prompt_release_digest": run.prompt_release_digest}
        if record["action"] == "no_trade":
            return self._finish(_no_trade_playbook(record["no_trade_reason"] or "no_trade", symbol=label,
                                                   passive=passive), "no_trade", record)
        if not record["execute_now"]:
            # Observation scenarios are not translated into live conditions yet: no entry.
            return self._finish(_no_trade_playbook("deferred_intent_not_executed", symbol=label, passive=passive),
                                "deferred_intent_not_executed", record)
        entry, stop = record["entry_price"], record["stop_price"]
        if entry is None or stop is None or decisions.r_multiple(record, entry) is None:
            return self._finish(_no_trade_playbook("invalid_levels", symbol=label, passive=passive),
                                "invalid_levels", record)
        playbook = GenericPlaybook(
            display_answer=f"governed workflow intent {record['action']} (canary {self.canary_fraction:g})",
            current_bias=record["action"],
            trigger_event_relevance="relevant" if passive else "not_applicable",
            trigger_confidence=record["confidence"],
            selected_symbol=label,
            selection_reason="governed_workflow",
            entry_plan=EntryPlan(
                execute_now=True,
                action_decision=StrategyDecision(
                    action=record["action"], suggested_notional_usd=0.0, entry_price=float(entry),
                    stop_loss_price=float(stop), planned_margin_used_usd=0.0, planned_max_loss_usd=0.0,
                    requested_leverage=0,
                ),
                scenario=None,
            ),
        )
        return self._finish(playbook, "governed_intent", record)

    def _finish(self, playbook: GenericPlaybook, outcome: str, record: Optional[Dict[str, Any]]) -> Tuple[GenericPlaybook, str]:
        self.last_call_debug.update({
            "governed_outcome": outcome,
            "governed_decision": record,
            "validated_playbook": playbook.to_dict(),
            "capped_playbook": playbook.to_dict(),
            "execution_view": build_playbook_execution_view(playbook),
        })
        return playbook, "governed"
