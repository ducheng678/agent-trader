"""Default-path safeguards for live-engine decisions (blueprint 3.4, 6.5, AGT-04).

Two records and one gate sit between a live (legacy) decision and the
Execution Gateway, in :meth:`PlaybookActionsMixin.execute_management_decision`:

**TradeIntent (3.4).** Every decision that reaches the executor is first
recorded as a :class:`~market_agent.convergence.intent.GovernedTradeIntent`
with ``source="legacy"`` and no Harness receipt
(:func:`~market_agent.convergence.intent.legacy_trade_intent`): ``intent_id``,
``expires_at`` (``LEGACY_INTENT_TTL_SECONDS``, default 120 s), the
``data_snapshot_ids`` the decision was made on, the live prompt digest and
the model policy digest. It is journaled as kind ``trade_intent`` and its
``intent_id`` is bound in the gateway's order context
(:func:`~market_agent.risk_engine.origin_trace.bound_order_context`) for the
duration of the order call, so the gateway's intent-derived client order ids
and its ``risk_decision`` entries carry it. The id is deterministic in the
trace, the triggering event, the decision kind, symbol and side (no
timestamp): a decision re-made for a redelivered event reuses its client
order id and the gateway's lookup-before-send sends no second order. A risk-increasing decision whose
intent expired (the Action Guardian review can take a while) or, in strict
mode, could not be journaled is not executed. Exits are recorded but never
blocked.

**Exceptional actions (6.5, AGT-04).** A risk-increasing decision is an
exceptional write when it reverses the open position, trades a new symbol
(outside the configured tradeable symbols, or never traded before according
to the order journal), exceeds the risk envelope, or rests on a single
low-trust source trigger. Detection reuses
:func:`market_agent.approvals.detect_exceptional_actions` on a request and
decision draft built from the live decision, plus the shared helpers
:func:`~market_agent.approvals.symbol_traded_before` and
:func:`~market_agent.approvals.single_low_trust_source_trigger`. Such a
decision is not executed:

* with an approval store (``WORKFLOW_APPROVAL_DATABASE_PATH`` or Postgres),
  an approval request with the intent and an evidence summary is written to
  the same store the governed path uses and the configured notifier is told.
  The request carries the requested size, notional and leverage
  (:func:`~market_agent.approvals.requested_sizing`), shown in the approver's
  summary; execution refuses more than was approved and only ever reduces
  (the notional is cut so the size at the fresh mid is not above the approved
  size). The main loop polls the requests every idle tick, under the
  risk-state lock and *before* it reads the tick's snapshot
  (:meth:`ExceptionalActionsMixin._poll_live_approvals_before_snapshot`);
  on a tick where an approved intent executed it leaves the risk step to the
  next tick, and the risk step itself refuses to act on a session created
  after its snapshot was read, so an approved entry never cancels its own
  stops. The risk thread never executes approvals; a live-engine approved
  intent stays executable for the longest model call
  (:func:`~market_agent.approvals.live_engine_approved_intent_ttl`).
  Rejected, cancelled or expired (timeout
  means cancel) requests are dropped. An approved one is re-checked here
  against the loop's own fresh mid price (the approval's price re-check,
  :meth:`ApprovalGateway.market_recheck`) and the unchanged position, then
  consumed once (:meth:`ApprovalGateway.consume_approved_intent`, before its
  ``approved_until``) and executed through the normal path: a fresh intent,
  the Action Guardian, the passive entry guards and the gateway's pre-trade
  guard and journal all run again;
* without a store, strict mode refuses the decision; relaxed mode
  (explicit development/test) audits it and lets it through.

Exits, reductions, ``no_change`` and stop management are never gated.
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from market_agent.logging_utils import print_line
from market_agent.models import ManagementDecision
from market_agent.ops import structured_logging
from market_agent.positions import snapshot_has_open_position
from market_agent.security import action_guardian
from market_agent.utils import safe_float

EXCEPTIONAL_ACTIONS_KEY = "exceptional_action"


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


def _position_key(snapshot: Any) -> Tuple[str, float]:
    if not isinstance(snapshot, dict) or not snapshot_has_open_position(snapshot):
        return ("flat", 0.0)
    side = str(snapshot.get("side", "") or "").strip().lower()
    size = abs(safe_float(snapshot.get("size"), 0.0) or 0.0)
    return (side, round(size, 12))


def _positive(value: Any) -> Optional[float]:
    number = safe_float(value, None)
    if number is None or not math.isfinite(number) or number <= 0:
        return None
    return float(number)


def _json_value(value: Any, depth: int = 0) -> Any:
    """A strict-JSON copy (finite numbers, string keys) for the approval request contract."""
    if depth > 8:
        return None
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(key): _json_value(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item, depth + 1) for item in value]
    return str(value)


class ExceptionalActionsMixin:
    """TradeIntent records and the approval gate for exceptional live-engine actions."""

    # ------------------------------------------------------------------ TradeIntent (3.4)

    def _legacy_intent_ttl_seconds(self) -> float:
        from market_agent.convergence.intent import legacy_intent_ttl_from_env

        return legacy_intent_ttl_from_env()

    def _decision_snapshot_ids(self, position_before: Any, execution_mid_price: Optional[float],
                               now: float) -> Tuple[str, ...]:
        ids: List[str] = []
        context = dict(getattr(self, "_security_guardian_context", None) or {})
        trigger = context.get("trigger_event")
        if isinstance(trigger, dict) and str(trigger.get("item_id", "") or "").strip():
            ids.append(f"event:{str(trigger.get('item_id'))[:120]}")
        inputs = getattr(self, "_decision_inputs", None) or {}
        fetched = safe_float(inputs.get("context_fetched_at"), None) if isinstance(inputs, dict) else None
        if fetched is not None:
            ids.append(f"decision_context@{_iso(fetched)}")
        side, size = _position_key(position_before)
        ids.append(f"position:{str(getattr(self, 'symbol', '') or '')}:{side}:{size:g}@{_iso(now)}")
        if execution_mid_price is not None:
            ids.append(f"mid:{float(execution_mid_price):g}@{_iso(now)}")
        return tuple(ids)

    def _live_prompt_digest(self) -> str:
        selector = getattr(getattr(self, "engine", None), "live_prompt_selector", None)
        return str(getattr(getattr(selector, "active", None), "bundle_digest", "") or "")

    @staticmethod
    def _model_policy_digest() -> str:
        try:
            from market_agent.providers.policy import model_policy

            return str(model_policy().digest)
        except Exception:
            return ""

    def _trade_intent_journal(self) -> Any:
        getter = getattr(getattr(self, "executor", None), "_get_order_journal", None)
        if callable(getter):
            return getter()
        from market_agent.execution import order_journal

        return order_journal.default_journal()

    def _record_legacy_trade_intent(
        self,
        decision: Any,
        *,
        plan_name: str,
        position_before: Any,
        execution_mid_price: Optional[float],
        approved_exception: Optional[Mapping[str, Any]] = None,
    ) -> Tuple[Any, bool]:
        """Create and journal the decision's TradeIntent. Returns ``(intent, journaled)``."""
        from market_agent.convergence.intent import legacy_trade_intent
        from market_agent.execution import order_journal

        now = time.time()
        ttl = self._legacy_intent_ttl_seconds()
        snapshot_ids = self._decision_snapshot_ids(position_before, execution_mid_price, now)
        if approved_exception:
            snapshot_ids += (f"approval:{str(approved_exception.get('approval_id', ''))[:64]}",)
            remaining = safe_float(approved_exception.get("remaining_seconds"), None)
            if remaining is not None:
                # Never outlives the approved intent (approved_until, on the approval clock).
                ttl = max(0.0, min(ttl, remaining))
        context = dict(getattr(self, "_security_guardian_context", None) or {})
        evidence = []
        for item in [context.get("trigger_event"), *list(context.get("recent_events") or [])[-5:]]:
            if isinstance(item, dict) and str(item.get("item_id", "") or "").strip():
                evidence.append(str(item.get("item_id"))[:120])
        trigger = context.get("trigger_event")
        trigger_ids: Tuple[str, ...] = ()
        if isinstance(trigger, dict) and str(trigger.get("item_id", "") or "").strip():
            trigger_ids = (f"{str(trigger.get('source', '') or '')}:{str(trigger.get('item_id'))}"[:200],)
        action = str(getattr(decision, "action", "") or "")
        direction = action_guardian.entry_direction(action)
        intent = legacy_trade_intent(
            trace_id=structured_logging.get_trace_id(), plan_name=plan_name,
            symbol=str(getattr(self, "symbol", "") or ""), action=action,
            side=direction[0] if direction else "", trigger_event_ids=trigger_ids,
            entry_price=_positive(getattr(decision, "entry_price", None)) or execution_mid_price,
            stop_price=_positive(getattr(decision, "stop_loss_price", None)),
            confidence=None, created_at=now, ttl_seconds=ttl, data_snapshot_ids=snapshot_ids,
            evidence_refs=tuple(dict.fromkeys(evidence)), prompt_release_digest=self._live_prompt_digest(),
            model_policy_hash=self._model_policy_digest(),
        )
        payload = {**intent.as_dict(), "plan_name": plan_name,
                   "decision": decision.to_dict() if hasattr(decision, "to_dict") else {},
                   "approval_id": (approved_exception or {}).get("approval_id")}
        journaled = False
        try:
            journal = self._trade_intent_journal()
            if journal is None:
                journaled = not order_journal.journal_required()
            else:
                journal.append("trade_intent", structured_logging.redact(payload), trace_id=intent.trace_id)
                journaled = True
        except Exception as exc:
            print_line(f"[trade_intent] journal write failed: {type(exc).__name__}")
        self._last_trade_intent = intent
        audit = getattr(self, "_audit_event", None)
        if callable(audit):
            audit("trade_intent", {"intent": intent.as_dict(), "plan_name": plan_name, "journaled": journaled})
        return intent, journaled

    def _legacy_intent_refusal(self, intent: Any, journaled: bool) -> str:
        """Why a risk-increasing order may not use ``intent`` now ("" when it may)."""
        from market_agent.execution import order_journal

        if intent is None:
            return "legacy_intent_missing"
        if not journaled and order_journal.journal_required():
            return "legacy_intent_unjournaled"
        return str(intent.refusal(time.time(), symbol=str(getattr(self, "symbol", "") or "")))

    @contextlib.contextmanager
    def _order_intent_context(self, intent: Any) -> Iterator[None]:
        """Bind the intent's id in the gateway's order context for the order call (review 7 H2).

        The gateway derives the client order id of every risk-increasing leg
        from :func:`~market_agent.risk_engine.origin_trace.current_order_context`
        (``intent_id``), so a re-decided intent sends the same id and its
        lookup-before-send finds the first order instead of placing a second.
        """
        from market_agent.risk_engine.origin_trace import bound_order_context

        intent_id = str(getattr(intent, "intent_id", "") or "").strip() if intent is not None else ""
        if not intent_id:
            yield
            return
        with bound_order_context(intent_id=intent_id):
            yield

    def _blocked_execution_result(self, decision: ManagementDecision, plan_name: str, position_before: Any,
                                  key: str, detail: Dict[str, Any], message: str) -> dict:
        return {
            "mode": "live" if bool(getattr(getattr(self, "executor", None), "enabled", False)) else "dry_run",
            "symbol": getattr(self, "symbol", ""),
            "plan_name": plan_name,
            "position_before": position_before,
            "decision": decision.to_dict(),
            "actions": [],
            "local_blocked": True,
            key: detail,
            "message": message,
        }

    # ------------------------------------------------------------------ detection (6.5)

    def _live_approval_gateway(self) -> Any:
        if hasattr(self, "approval_gateway"):
            return getattr(self, "approval_gateway")
        try:
            from market_agent import approvals

            return approvals.default_approval_gateway()
        except Exception as exc:  # a broken configuration means no store: strict mode refuses
            print_line(f"[exceptional_action] approval store unavailable: {type(exc).__name__}")
            return None

    def _live_approval_request(
        self,
        decision: ManagementDecision,
        *,
        intent: Any,
        plan_name: str,
        position_before: Any,
        execution_mid_price: Optional[float],
        side: str,
        playbook_reason: str,
    ) -> Tuple[Any, Any, Optional[Dict[str, float]]]:
        """The ``WorkflowRequest``, ``DecisionDraft`` (``None`` without levels) and requested sizing an approval stores."""
        from market_agent import approvals
        from market_agent.workflow_contracts import Action, DecisionDraft, KnowledgeStatus, WorkflowRequest

        context = dict(getattr(self, "_security_guardian_context", None) or {})
        trigger = context.get("trigger_event") if isinstance(context.get("trigger_event"), dict) else None
        recent = [dict(item) for item in list(context.get("recent_events") or [])[-20:] if isinstance(item, dict)]
        symbol = str(getattr(self, "symbol", "") or "")
        position = dict(position_before) if isinstance(position_before, dict) else {}
        symbol_context: Dict[str, Any] = {
            "execution_symbol": symbol, "symbol": symbol, "symbol_position": position,
            "observed_at": _iso(time.time()),
        }
        if execution_mid_price is not None:
            symbol_context.update({"current_price": float(execution_mid_price), "mark_price": float(execution_mid_price)})
        equity = _positive(position.get("account_equity_usd"))
        if equity is not None:
            symbol_context["account_equity_usd"] = equity
        request = WorkflowRequest(
            workflow_id=intent.workflow_id, trace_id=str(intent.trace_id or intent.intent_id[:32]),
            user_query=f"live engine {plan_name}", trigger_reason=str(playbook_reason or "live_engine"),
            trigger_event=_json_value(trigger) if trigger else None,
            recent_events=tuple(_json_value(item) for item in recent),
            trade_symbol_context=_json_value(symbol_context), active_symbol=symbol or None,
            has_live_position=snapshot_has_open_position(position),
        )
        entry = _positive(getattr(decision, "entry_price", None)) or execution_mid_price
        stop = _positive(getattr(decision, "stop_loss_price", None))
        draft = None
        if entry is not None and stop is not None:
            try:
                draft = DecisionDraft(
                    knowledge_status=KnowledgeStatus.KNOWN, uncertainty_reason=None, action=Action(side),
                    execute_now=True, entry_price=float(entry), stop_price=float(stop), decision_confidence=0.0,
                    selected_setup=f"live:{str(getattr(decision, 'action', '') or '')}"[:64],
                )
            except ValueError:
                draft = None
        # Review 7 M2: the approver sees, and the executor is held to, the size, notional and leverage.
        sizing = approvals.requested_sizing(
            notional_usd=safe_float(getattr(decision, "new_notional_usd", None), None),
            leverage=safe_float(getattr(decision, "leverage", None), None), entry_price=entry)
        if sizing is not None:
            symbol_context.update({"requested_notional_usd": sizing["notional_usd"],
                                   "requested_leverage": sizing["leverage"], "requested_size": sizing["size"]})
            request = request.model_copy(update={"trade_symbol_context": _json_value(symbol_context)})
        return request, draft, sizing

    def _detect_live_exceptional_actions(self, request: Any, draft: Any, *, side: str, position_before: Any,
                                         policy: Any, playbook_reason: str,
                                         new_notional_usd: Optional[float] = None) -> List[str]:
        from market_agent import approvals

        codes: List[str] = []
        if draft is not None:
            codes.extend(approvals.detect_exceptional_actions(request, draft, policy))
            # The live decision states its own notional: it is held to the same envelope.
            size = approvals.envelope_size(request, draft, policy)
            if (new_notional_usd is not None and size.envelope_notional_usd is not None
                    and new_notional_usd > size.envelope_notional_usd and "above_envelope_size" not in codes):
                codes.append("above_envelope_size")
        else:
            held = _position_key(position_before)[0]
            if held in ("long", "short") and held != side:
                codes.append("reversal_of_open_position")
            known = policy.resolved_known_symbols()
            if known is not None and not (approvals._symbol_keys(getattr(self, "symbol", "")) & known):
                codes.append("new_symbol")
        if "new_symbol" not in codes:
            try:
                journal = self._trade_intent_journal()
            except Exception:
                journal = None
            if approvals.symbol_traded_before(journal, str(getattr(self, "symbol", "") or "")) is False:
                codes.append("new_symbol")
        if playbook_reason == "passive_event_trigger" and request.trigger_event is not None:
            if approvals.single_low_trust_source_trigger(dict(request.trigger_event), [
                    dict(item) for item in request.recent_events]):
                codes.append(approvals.LOW_TRUST_TRIGGER_CODE)
        return list(dict.fromkeys(codes))

    def _exceptional_action_gate(
        self,
        decision: ManagementDecision,
        *,
        intent: Any,
        plan_name: str,
        position_before: Any,
        execution_mid_price: Optional[float],
        management_plan: Any,
        trigger_confidence_raw: Optional[float],
        playbook_reason: str,
    ) -> Optional[dict]:
        """A blocked result when ``decision`` is an exceptional write (see the module docstring), else None."""
        from market_agent import approvals
        from market_agent.security.environment import is_strict

        entry = action_guardian.entry_direction(str(getattr(decision, "action", "") or ""))
        if entry is None:
            return None  # exits, reductions, no_change: never gated
        side = entry[0]
        gateway = self._live_approval_gateway()
        policy = getattr(gateway, "policy", None) or approvals.ApprovalPolicy()
        sizing: Optional[Dict[str, float]] = None
        try:
            request, draft, sizing = self._live_approval_request(
                decision, intent=intent, plan_name=plan_name, position_before=position_before,
                execution_mid_price=execution_mid_price, side=side, playbook_reason=playbook_reason)
            codes = self._detect_live_exceptional_actions(
                request, draft, side=side, position_before=position_before, policy=policy,
                playbook_reason=playbook_reason, new_notional_usd=_positive(getattr(decision, "new_notional_usd", None)))
        except Exception as exc:  # detection that cannot run fails closed
            request, draft, codes = None, None, [f"exceptional_action_check_failed:{type(exc).__name__}"]
        if not codes:
            return None
        detail: Dict[str, Any] = {"reasons": codes, "intent_id": getattr(intent, "intent_id", None)}
        audit = getattr(self, "_audit_event", None)
        if gateway is None:
            if is_strict():
                detail.update(blocked=True, outcome="refused_no_approval_store")
                if callable(audit):
                    audit("exceptional_action_refused", {"plan_name": plan_name, **detail})
                print_line(f"[exceptional_action] refused {plan_name}: {','.join(codes)} (no approval store)")
                return self._blocked_execution_result(
                    decision, plan_name, position_before, EXCEPTIONAL_ACTIONS_KEY, detail,
                    "Exceptional action refused: it needs a person's approval and no approval store is configured "
                    f"({', '.join(codes)}).")
            if callable(audit):
                audit("exceptional_action_unapproved", {"plan_name": plan_name, "mode": "relaxed", **detail})
            print_line(f"[exceptional_action] relaxed mode, no approval store: executing {plan_name} ({','.join(codes)})")
            return None
        if request is None or draft is None or sizing is None:
            detail.update(blocked=True, outcome="refused_without_levels" if draft is None else "refused_without_size")
            if callable(audit):
                audit("exceptional_action_refused", {"plan_name": plan_name, **detail})
            return self._blocked_execution_result(
                decision, plan_name, position_before, EXCEPTIONAL_ACTIONS_KEY, detail,
                f"Exceptional action refused: no entry, stop, size and leverage to approve ({', '.join(codes)}).")
        pending: Dict[str, Dict[str, Any]] = getattr(self, "_live_approval_requests", None) or {}
        self._live_approval_requests = pending
        for approval_id, item in pending.items():
            if (item.get("symbol"), item.get("action"), item.get("plan_name")) == (
                    getattr(self, "symbol", ""), decision.action, plan_name):
                detail.update(blocked=True, outcome="approval_already_pending", approval_id=approval_id)
                return self._blocked_execution_result(
                    decision, plan_name, position_before, EXCEPTIONAL_ACTIONS_KEY, detail,
                    f"Exceptional action waits for approval {approval_id}.")
        try:
            record = gateway.request_approval(request, draft, (), None, (approvals.LIVE_ENGINE_REASON, *codes),
                                              sizing=sizing)
        except Exception as exc:
            detail.update(blocked=True, outcome=f"approval_request_failed:{type(exc).__name__}")
            if callable(audit):
                audit("exceptional_action_refused", {"plan_name": plan_name, **detail})
            return self._blocked_execution_result(
                decision, plan_name, position_before, EXCEPTIONAL_ACTIONS_KEY, detail,
                "Exceptional action refused: the approval request could not be written.")
        template = getattr(getattr(self, "current_playbook", None), "post_fill_risk_template", None)
        pending[record.approval_id] = {
            "symbol": getattr(self, "symbol", ""), "action": decision.action, "plan_name": plan_name,
            "decision": ManagementDecision(**decision.to_dict()), "management_plan": management_plan,
            "post_fill_risk_template": template, "trigger_confidence_raw": trigger_confidence_raw,
            "playbook_reason": playbook_reason, "position_key": _position_key(position_before),
            "guardian_context": dict(getattr(self, "_security_guardian_context", None) or {}),
            "trace_id": structured_logging.get_trace_id(), "expires_at": record.expires_at,
        }
        detail.update(blocked=True, outcome="approval_pending", approval_id=record.approval_id,
                      requested_sizing=dict(sizing),
                      expires_at=_iso(record.expires_at), notification=record.notification)
        if callable(audit):
            audit("exceptional_action_approval_requested", {"plan_name": plan_name, **detail})
        print_line(f"[exceptional_action] {plan_name} waits for approval {record.approval_id}: {','.join(codes)}")
        return self._blocked_execution_result(
            decision, plan_name, position_before, EXCEPTIONAL_ACTIONS_KEY, detail,
            f"Exceptional action waits for approval {record.approval_id} ({', '.join(codes)}).")

    # ------------------------------------------------------------------ approvals (AGT-04)

    def _poll_live_approvals_before_snapshot(self, now: Optional[float] = None) -> bool:
        """Main loop, under the risk-state lock, *before* it reads the tick's snapshot (review 7 C1).

        Returns True when an approved intent was handed to execution this
        tick (the loop then leaves the risk step to the next tick, whose
        snapshot sees the new position). The risk thread never executes
        approvals (L4 is covered by the live-engine approved-intent window,
        :func:`market_agent.approvals.live_engine_approved_intent_ttl`).
        """
        if not getattr(self, "_live_approval_requests", None):
            return False
        if threading.current_thread() is getattr(self, "_risk_loop_thread", None):
            return False
        outcomes = self._step_live_approvals(now)
        return any(str(item.get("outcome", "")) in {"executed", "rejected_by_execution"}
                   or str(item.get("outcome", "")).startswith("execution_failed") for item in outcomes)

    def _step_live_approvals(self, now: Optional[float] = None) -> List[Dict[str, Any]]:
        """Poll this loop's pending approval requests; execute an approved one once. Never raises."""
        pending: Dict[str, Dict[str, Any]] = getattr(self, "_live_approval_requests", None) or {}
        if not pending:
            return []
        from market_agent import approvals

        gateway = self._live_approval_gateway()
        outcomes: List[Dict[str, Any]] = []
        if gateway is None:
            pending.clear()
            return outcomes
        audit = getattr(self, "_audit_event", None)
        for approval_id, item in list(pending.items()):
            try:
                record = gateway.get(approval_id)
            except approvals.ApprovalNotFound:
                pending.pop(approval_id, None)
                continue
            except Exception as exc:  # a store outage: try again next tick (the request still expires)
                print_line(f"[exceptional_action] approval {approval_id} unreadable: {type(exc).__name__}")
                continue
            if record.status == approvals.APPROVAL_PENDING:
                continue
            pending.pop(approval_id, None)
            if record.status != "approved":
                outcome = {"approval_id": approval_id, "outcome": record.status, "note": record.decision_note}
                if callable(audit):
                    audit("exceptional_action_approval_closed", outcome)
                print_line(f"[exceptional_action] approval {approval_id} {record.status}: not executed")
                outcomes.append(outcome)
                continue
            try:
                outcomes.append(self._execute_approved_live_intent(gateway, record, item))
            except Exception as exc:  # never let an approved intent crash the loop
                outcome = {"approval_id": approval_id, "outcome": f"execution_failed:{type(exc).__name__}"}
                if callable(audit):
                    audit("exceptional_action_approval_closed", outcome)
                outcomes.append(outcome)
        return outcomes

    @staticmethod
    def _approved_decision_within_sizing(record: Any, item: Dict[str, Any],
                                         mid: float) -> Tuple[Optional[ManagementDecision], str]:
        """The decision to execute, held to what the person approved (review 7 M2), or ``(None, reason)``.

        The durable record is the authority, not the in-memory decision: the
        side and stop must match it, the notional and leverage may not be
        above the approved ones, and the notional is cut so the size at the
        fresh mid is not above the approved size (only a reduction).
        """
        from market_agent import approvals

        decision = item.get("decision")
        if not isinstance(decision, ManagementDecision):
            return None, "approved_decision_missing"
        approved = record.requested_sizing
        entry = action_guardian.entry_direction(str(decision.action or ""))
        if entry is None or entry[0] != str(record.action or ""):
            return None, "approved_action_mismatch"
        try:
            intent = record.intent
        except Exception:
            return None, "approved_intent_invalid"
        stop = _positive(decision.stop_loss_price)
        if stop is None or intent.stop_price is None or abs(stop - float(intent.stop_price)) > 1e-9 * max(1.0, stop):
            return None, "approved_levels_mismatch"
        refusal = approvals.sizing_refusal(approved, notional_usd=safe_float(decision.new_notional_usd, None),
                                           leverage=safe_float(decision.leverage, None))
        if refusal:
            return None, refusal
        assert approved is not None  # noqa: S101 - sizing_refusal refuses a missing sizing
        notional = min(float(decision.new_notional_usd or 0.0), float(approved["notional_usd"]),
                       float(approved["size"]) * float(mid))
        if not math.isfinite(notional) or notional <= 0:
            return None, "executed_notional_usd_invalid"
        if notional < float(decision.new_notional_usd or 0.0):
            decision = ManagementDecision(**{**decision.to_dict(), "new_notional_usd": notional})
        return decision, ""

    def _execute_approved_live_intent(self, gateway: Any, record: Any, item: Dict[str, Any]) -> Dict[str, Any]:
        from market_agent import approvals

        audit = getattr(self, "_audit_event", None)
        approval_id = record.approval_id
        approval_clock = getattr(gateway, "clock", None) or time.time

        def closed(outcome: str, **extra: Any) -> Dict[str, Any]:
            result = {"approval_id": approval_id, "outcome": outcome, **extra}
            if callable(audit):
                audit("exceptional_action_approval_closed", result)
            print_line(f"[exceptional_action] approved intent {approval_id} not executed: {outcome}")
            return result

        if str(item.get("symbol", "")) != str(getattr(self, "symbol", "") or ""):
            return closed("symbol_changed")
        position_now, mid = self._fetch_execution_position_context()  # type: ignore[attr-defined]
        if _position_key(position_now) != item.get("position_key"):
            return closed("position_changed")
        if mid is None or not math.isfinite(float(mid)) or float(mid) <= 0:
            return closed("market_recheck_unavailable")
        failure = gateway.market_recheck(record, approvals.MarketQuote(
            price=float(mid), as_of=float(approval_clock()), source="live_loop:execution_mid"))
        if failure is not None:
            return closed(failure)
        decision, sizing_failure = self._approved_decision_within_sizing(record, item, float(mid))
        if decision is None:
            return closed(sizing_failure)
        try:
            gateway.consume_approved_intent(approval_id, consumer=f"live-engine:{getattr(self, 'symbol', '')}")
        except approvals.ApprovalError as exc:
            return closed(exc.code)
        plan_name = str(item.get("plan_name") or "position_management_now")
        plan = item.get("management_plan")
        saved_reason: Any = getattr(self, "current_playbook_reason", None)
        saved_context: Any = getattr(self, "_security_guardian_context", None)
        self.current_playbook_reason = str(item.get("playbook_reason") or "")
        self._security_guardian_context = dict(item.get("guardian_context") or {})
        try:
            with structured_logging.bind_trace_id(str(item.get("trace_id") or "") or None):
                result = self.execute_management_decision(  # type: ignore[attr-defined]
                    decision, plan_name, plan, trigger_confidence_raw=item.get("trigger_confidence_raw"),
                    execution_context={"position_before": position_now, "execution_mid_price": float(mid)},
                    approved_exception={"approval_id": approval_id, "remaining_seconds": float(
                        record.approved_until or 0.0) - float(approval_clock())},
                )
        finally:
            self.current_playbook_reason = saved_reason
            self._security_guardian_context = saved_context
        position_after = result.get("position_after")
        if result.get("accepted") and plan is not None:
            if bool(result.get("entry_order_pending")) and not snapshot_has_open_position(position_after or {}):
                setter = getattr(self, "_set_pending_entry_order_session", None)
                if callable(setter):
                    setter(plan_name=plan_name, management_decision=decision, position_management=plan,
                           post_fill_risk_template=item.get("post_fill_risk_template"), execution_result=result)
            else:
                setter = getattr(self, "_set_risk_session_after_management_decision", None)
                extract = getattr(self, "_extract_filled_avg_price_from_execution_result", None)
                if callable(setter):
                    setter(decision, plan, item.get("post_fill_risk_template"), position_after, plan_name,
                           add_fill_entry_price=extract(result) if callable(extract) else 0.0)
        schedule = getattr(self, "_schedule_next_active_query", None)
        if callable(schedule) and isinstance(position_after, dict):
            schedule(position_after)
        outcome = {"approval_id": approval_id, "outcome": "executed" if result.get("accepted") else "rejected_by_execution",
                   "result_message": str(result.get("message", "") or "")[:300]}
        if callable(audit):
            audit("exceptional_action_approved_executed", outcome)
        return outcome
