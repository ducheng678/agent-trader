"""``DECISION_SOURCE=governed``: the governed workflow decides, the normal path executes.

:class:`GovernedDecisionEngine` stands in for the legacy engine's
``get_playbook`` only; every other attribute (helper context, search modes,
chart builders) is delegated to the legacy engine. The governed intent is
turned into an ordinary ``GenericPlaybook`` without size, so the loop's
stop-derived sizing, the execution gateway and the pre-trade guard (with
canary-scaled exposure caps) apply exactly as for legacy decisions.

What makes a governed decision executable (review H1):

* the runner must run the workflow through the Harness
  (:func:`~market_agent.convergence.runner.harness_runner`): the run must
  end SUCCEEDED and carry the terminal success receipt, which is verified
  here against the trusted keys (:func:`.intent.verify_harness_receipt`);
* the resulting :class:`~market_agent.convergence.intent.GovernedTradeIntent`
  carries ``harness_receipt``, ``data_snapshot_ids`` and ``expires_at``
  (``GOVERNED_INTENT_TTL_SECONDS``, default 120 s), and is the engine's
  ``active_intent``. :class:`~market_agent.convergence.intent.GovernedIntentGuard`
  (the executor's guard in governed mode) refuses every risk-increasing
  order without a verified, unexpired active intent for the symbol.

The request carries the live position (review H2, ``symbol_position`` with
side and size, from the loop's ``live_inputs``) and market data stamped with
its real fetch time or priced from the AGT-02 Hyperliquid snapshot (review
M1, ``snapshot_builder``).

Fail-safe rules: any runner error, timeout, Harness state other than
SUCCEEDED, missing or unverifiable receipt, stale or untimestamped market
data, unknown live position side, deferred (observation) intent or
malformed level produces a no-trade playbook and no active intent. Exits
are never produced here; the risk session keeps managing open positions.
This engine is only installed when
:func:`~market_agent.convergence.config.resolve_decision_source` allowed
``governed`` (a released policy with a ``convergence`` section and Harness
host bindings).
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from market_agent.convergence import decisions
from market_agent.convergence.intent import (
    DEFAULT_INTENT_TTL_SECONDS,
    GovernedTradeIntent,
    verify_harness_receipt,
)
from market_agent.convergence.request_builder import (
    LiveContext,
    build_workflow_request,
    prepare_trade_context,
    workflow_id_for,
)
from market_agent.convergence.runner import Runner, normalise_run
from market_agent.models import EntryPlan, StrategyDecision
from market_agent.ops import structured_logging
from market_agent.ops.replay import capture as replay_capture
from market_agent.playbook import GenericPlaybook
from market_agent.runtime_views import build_empty_strategy_decision, build_playbook_execution_view
from market_agent.workflow_risk_gate import DEFAULT_MAX_MARKET_DATA_AGE_SECONDS, measure_market_data_freshness

_logger = logging.getLogger("market_agent.convergence.governed")

# ``live_inputs(symbol)`` -> {"position": {"side", "size"} | None, "context_fetched_at": float | None}.
# It reads the loop's live state; it raises when the position cannot be read.
LiveInputs = Callable[[str], Mapping[str, Any]]
SnapshotBuilder = Callable[[str], Any]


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
        intent_ttl_seconds: float = DEFAULT_INTENT_TTL_SECONDS,
        live_inputs: Optional[LiveInputs] = None,
        snapshot_builder: Optional[SnapshotBuilder] = None,
        model_policy_hash: str = "",
    ) -> None:
        object.__setattr__(self, "_legacy", legacy_engine)
        self.runner = runner
        self.canary_fraction = float(canary_fraction)
        self.max_market_data_age_seconds = float(max_market_data_age_seconds)
        self.clock = clock
        self.intent_ttl_seconds = max(1.0, float(intent_ttl_seconds))
        self.live_inputs = live_inputs
        self.snapshot_builder = snapshot_builder
        self.model_policy_hash = str(model_policy_hash or "")
        self.active_intent: Optional[GovernedTradeIntent] = None
        self.last_call_debug: Dict[str, Any] = {}
        self.decision_source = "governed"

    _OWN = frozenset({"runner", "canary_fraction", "max_market_data_age_seconds", "clock", "last_call_debug",
                      "decision_source", "intent_ttl_seconds", "live_inputs", "snapshot_builder",
                      "model_policy_hash", "active_intent"})

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_legacy"), name)

    def __setattr__(self, name: str, value: Any) -> None:
        # The loop sets engine attributes (symbol, callbacks); they belong to the legacy engine.
        if name in self._OWN:
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, "_legacy"), name, value)

    def current_intent(self) -> Optional[GovernedTradeIntent]:
        """The intent of the decision being executed (the governed guard's ``intent_source``)."""
        return self.active_intent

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

    def _live_inputs(self, symbol: str) -> Tuple[Optional[Mapping[str, Any]], Optional[float], str]:
        """(position, context_fetched_at, refusal) from the loop; refusal when the position is unreadable."""
        if self.live_inputs is None:
            return None, None, ""
        try:
            inputs = dict(self.live_inputs(symbol) or {})
        except Exception as exc:
            _logger.error("governed live position unreadable (%s); no new entry", type(exc).__name__)
            return None, None, "open_position_side_unknown"
        position = inputs.get("position")
        fetched = inputs.get("context_fetched_at")
        try:
            fetched_at = float(fetched) if fetched is not None else None
        except (TypeError, ValueError):
            fetched_at = None
        if "position" in inputs and position is None:
            return None, fetched_at, "open_position_side_unknown"
        return (dict(position) if isinstance(position, Mapping) else None), fetched_at, ""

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
        self.active_intent = None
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
        symbol = str(selected.get("execution_symbol", "") or active_symbol or "").strip().upper()
        position, fetched_at, refusal = self._live_inputs(symbol)
        if self.live_inputs is None and isinstance((trade_symbol_context or {}).get("symbol_position"), Mapping):
            # No loop wiring: the caller's own position snapshot (the legacy prompt sanitizer drops it).
            position = dict((trade_symbol_context or {})["symbol_position"])
        if refusal:
            return self._finish(_no_trade_playbook(refusal, symbol=label, passive=passive), refusal, None)
        snapshot = None
        if self.snapshot_builder is not None and symbol:
            try:
                snapshot = self.snapshot_builder(symbol)
            except Exception as exc:
                reason = "market_snapshot_failed"
                _logger.error("governed market snapshot failed (%s); no new entry", type(exc).__name__)
                return self._finish(_no_trade_playbook(reason, symbol=label, passive=passive), reason, None)
        context = LiveContext(
            trace_id=structured_logging.get_trace_id() or structured_logging.new_trace_id(),
            reason=trigger_reason, symbol=symbol, trigger_event=trigger_event,
            recent_events=list(recent_events or []), event_tape=list(event_tape or []),
            trade_symbol_context=selected, user_query=user_query, has_live_position=bool(has_live_position),
            captured_at=now, context_fetched_at=fetched_at, position=position,
        )
        prepared, refusal, live, snapshot_ids = prepare_trade_context(
            context, snapshot=snapshot, max_age_seconds=self.max_market_data_age_seconds,
        )
        if refusal:
            return self._finish(_no_trade_playbook(refusal, symbol=label, passive=passive), refusal, None)
        freshness = measure_market_data_freshness(prepared or {}, request_epoch=now,
                                                  max_age_seconds=self.max_market_data_age_seconds)
        violation = freshness.violation()
        if violation:
            return self._finish(_no_trade_playbook(violation, symbol=label, passive=passive), violation, None)
        workflow_id = workflow_id_for(context).replace("shadow-", "governed-")
        try:
            request = build_workflow_request(context, workflow_id=workflow_id, trade_symbol_context=prepared,
                                             has_live_position=live)
            # OBS-06: record the exact request (anchored at the market-data fetch)
            # and, after the run, the prompt pin it ran with, for offline rerun.
            replay_capture.record_request(request, as_of_epoch=fetched_at or now, source="governed")
            started = time.monotonic()
            run = normalise_run(self.runner(request), (time.monotonic() - started) * 1000.0)
            replay_capture.record_prompt_release(request, run.prompt_release_digest)
        except Exception as exc:
            _logger.error("governed decision failed (%s); no new entry", type(exc).__name__)
            return self._finish(_no_trade_playbook("governed_run_failed", symbol=label, passive=passive),
                                f"governed_run_failed:{type(exc).__name__}", None)
        self.last_call_debug["governed_run"] = {"workflow_id": workflow_id, "latency_ms": run.latency_ms,
                                                "cost_usd": run.cost_usd,
                                                "prompt_release_digest": run.prompt_release_digest,
                                                "harness_state": run.harness_state,
                                                "harness_error": run.harness_error,
                                                "data_snapshot_ids": list(snapshot_ids)}
        if run.harness_state is None:
            # A direct (non-Harness) run never trades: no kernel, no confidence gate, no receipt.
            return self._finish(_no_trade_playbook("harness_bypassed", symbol=label, passive=passive),
                                "harness_bypassed", None)
        if run.harness_state != "succeeded":
            reason = f"harness_{run.harness_state}"
            return self._finish(_no_trade_playbook(reason, symbol=label, passive=passive), reason, None)
        record = decisions.governed_decision_from_result(run.result, symbol=label)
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
        receipt = verify_harness_receipt(run.harness_receipt, workflow_id=request.workflow_id,
                                         trace_id=request.trace_id)
        if receipt is None:
            _logger.error("governed run %s has no verified Harness receipt; no new entry", request.workflow_id)
            return self._finish(_no_trade_playbook("harness_receipt_unverified", symbol=label, passive=passive),
                                "harness_receipt_unverified", record)
        decided_at = self.clock()
        intent = GovernedTradeIntent(
            intent_id=decisions.intent_id(request.trace_id, request.workflow_id, record),
            trace_id=request.trace_id, workflow_id=request.workflow_id, symbol=symbol,
            action=str(record["action"]), entry_price=float(entry), stop_price=float(stop),
            confidence=record["confidence"], created_at=decided_at,
            expires_at=decided_at + self.intent_ttl_seconds, harness_receipt=receipt,
            data_snapshot_ids=tuple(snapshot_ids),
            evidence_refs=tuple(str(item) for item in (getattr(run.result, "evidence_references", ()) or ())),
            prompt_release_digest=run.prompt_release_digest, model_policy_hash=self.model_policy_hash,
        )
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
        self.active_intent = intent
        self.last_call_debug["governed_intent"] = intent.as_dict()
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
