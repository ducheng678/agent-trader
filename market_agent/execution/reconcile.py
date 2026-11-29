"""Startup reconciliation of the order journal (REL-09, SEC-06).

A trader that dies between sending an order and journaling its outcome
leaves a ``requested`` entry (and possibly ``submitting`` entries) with no
``completed``/``error`` entry. On the next start, before any risk increase,
:func:`reconcile_order_journal`:

1. finds those unterminated order/close calls written before this process
   started (:func:`pending_requests`);
2. looks every client order id they name up on the exchange
   (``query_order_by_cloid``, the same lookup the executor uses for a lost
   response);
3. journals the resolution of each call (phase ``reconciled``, which is
   terminal, or ``reconcile_unresolved``, which is not, so the next start
   checks it again);
4. trips the halt switch (``actor="reconcile"``) when any call stays
   unresolved: the lookup failed, the answer is not understood, or a
   risk-increasing order is still resting on the book. Exits (reduce-only
   orders, closes, cancels) keep working while halted; only a person clears
   the halt.

The executor calls this once per process and journal
(:meth:`market_agent.exchange.HyperliquidExecutor.reconcile_on_startup`):
when it is built with live trading on, and in any case before its first
risk increase.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Mapping, Optional

_logger = logging.getLogger("market_agent.execution.reconcile")

# Journal kinds whose calls place exchange orders with a client order id.
ORDER_KINDS = frozenset({"order", "close"})
TERMINAL_PHASES = frozenset({"completed", "error", "reconciled"})
# Methods that can only reduce exposure: an order of theirs left resting is not a risk.
REDUCE_ONLY_METHODS = frozenset({
    "reduce_position",
    "place_reduce_only_tpsl_order",
    "place_reduce_only_limit_order",
    "modify_reduce_only_tpsl_orders",
})
_NOT_LIVE_STATES = frozenset({"canceled", "cancelled", "rejected", "margincanceled", "expired"})
_FILLED_STATES = frozenset({"filled"})
_OPEN_STATES = frozenset({"open", "triggered", "resting"})


@dataclass
class Resolution:
    """What the exchange says about one unterminated journaled call."""

    seq: int
    kind: str
    method: str
    call_id: str
    trace_id: str
    client_order_ids: List[str]
    outcome: str
    resolved: bool
    orders: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {"request_seq": self.seq, "kind": self.kind, "method": self.method, "call_id": self.call_id,
                "trace_id": self.trace_id, "client_order_ids": list(self.client_order_ids),
                "outcome": self.outcome, "resolved": self.resolved, "orders": list(self.orders)}


@dataclass
class ReconcileReport:
    checked: int = 0
    resolutions: List[Resolution] = field(default_factory=list)
    halt: Optional[Dict[str, Any]] = None

    @property
    def unresolved(self) -> List[Resolution]:
        return [item for item in self.resolutions if not item.resolved]

    @property
    def ok(self) -> bool:
        return not self.unresolved

    def as_dict(self) -> Dict[str, Any]:
        return {"checked": self.checked, "ok": self.ok, "unresolved": len(self.unresolved),
                "resolutions": [item.as_dict() for item in self.resolutions], "halt": self.halt}


def _entry_epoch(entry: Mapping[str, Any]) -> Optional[float]:
    try:
        return datetime.fromisoformat(str(entry.get("ts", "")).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def pending_requests(entries: Iterable[Mapping[str, Any]], *, before_epoch: Optional[float] = None) -> List[Dict[str, Any]]:
    """Order/close calls with a ``requested`` entry and no terminal entry, oldest first.

    Entries of one call share ``payload.call_id``; ``reconciled`` entries name
    the request by ``request_seq``; entries written before ``call_id`` existed
    pair last-in-first-out on ``(kind, method)``. Each returned request carries
    ``client_order_ids``: its own id plus every ``submitting`` id of the call.
    ``before_epoch`` keeps only calls requested before that time (the calls of
    a previous process, not ones still running in this one).
    """
    open_calls: List[Dict[str, Any]] = []
    by_call: Dict[str, Dict[str, Any]] = {}
    for raw in entries:
        entry = dict(raw)
        kind = str(entry.get("kind", "") or "")
        if kind not in ORDER_KINDS:
            continue
        payload = entry.get("payload") or {}
        if not isinstance(payload, Mapping):
            continue
        phase = payload.get("phase")
        call_id = str(payload.get("call_id", "") or "")
        if phase == "requested":
            cloid = str(entry.get("client_order_id") or payload.get("client_order_id") or "")
            entry["client_order_ids"] = [cloid] if cloid else []
            open_calls.append(entry)
            if call_id:
                by_call[call_id] = entry
            continue
        if phase == "submitting":
            target = by_call.get(call_id)
            cloid = str(entry.get("client_order_id") or payload.get("client_order_id") or "")
            if target is not None and cloid and cloid not in target["client_order_ids"]:
                target["client_order_ids"].append(cloid)
            continue
        if phase not in TERMINAL_PHASES:
            continue
        request_seq = payload.get("request_seq")
        match: Optional[Dict[str, Any]] = None
        if request_seq is not None:
            match = next((item for item in open_calls if item.get("seq") == request_seq), None)
        elif call_id:
            match = by_call.get(call_id)
        else:
            method = payload.get("method")
            match = next((item for item in reversed(open_calls)
                          if not (item.get("payload") or {}).get("call_id")
                          and (item.get("kind"), (item.get("payload") or {}).get("method")) == (kind, method)), None)
        if match is not None and match in open_calls:
            open_calls.remove(match)
    if before_epoch is None:
        return open_calls
    kept = []
    for item in open_calls:
        epoch = _entry_epoch(item)
        if epoch is None or epoch < before_epoch:
            kept.append(item)
    return kept


def _order_state(status: Any) -> tuple[str, Dict[str, Any]]:
    """``(state, summary)`` of a ``query_order_by_cloid`` answer: filled, open, not_live, not_found or unknown."""
    if not isinstance(status, Mapping):
        return "unknown", {"status": str(type(status).__name__)}
    top = str(status.get("status", "") or "").strip()
    block = status.get("order")
    if top.lower() == "unknownoid" and not isinstance(block, Mapping):
        return "not_found", {"status": top}
    if not isinstance(block, Mapping):
        return "unknown", {"status": top}
    state = str(block.get("status", "") or "").strip()
    raw_order = block.get("order")
    order: Mapping[str, Any] = raw_order if isinstance(raw_order, Mapping) else {}
    summary = {"status": state, "orig_sz": order.get("origSz"), "sz": order.get("sz"), "oid": order.get("oid")}
    lowered = state.lower()
    if lowered in _FILLED_STATES:
        return "filled", summary
    if lowered in _NOT_LIVE_STATES or lowered.endswith("rejected") or lowered.endswith("canceled"):
        return "not_live", summary
    if lowered in _OPEN_STATES:
        return "open", summary
    return "unknown", summary


def _resolve(executor: Any, request: Mapping[str, Any]) -> Resolution:
    payload = request.get("payload") or {}
    method = str(payload.get("method", "") or "")
    cloids = [str(item) for item in request.get("client_order_ids") or [] if item]
    resolution = Resolution(
        seq=int(request.get("seq", 0) or 0), kind=str(request.get("kind", "") or ""), method=method,
        call_id=str(payload.get("call_id", "") or ""), trace_id=str(request.get("trace_id", "") or ""),
        client_order_ids=cloids, outcome="", resolved=False,
    )
    if not cloids:
        # No client order id was allocated, so no order of this call was sent.
        resolution.outcome, resolution.resolved = "not_sent", True
        return resolution
    states: List[str] = []
    for cloid in cloids:
        try:
            status = executor._query_order_status_by_cloid(cloid)
        except Exception as exc:  # any lookup failure leaves the order unresolved
            resolution.orders.append({"client_order_id": cloid, "state": "lookup_failed",
                                      "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
            states.append("lookup_failed")
            continue
        state, summary = _order_state(status)
        resolution.orders.append({"client_order_id": cloid, "state": state, **summary})
        states.append(state)
    reduce_only = method in REDUCE_ONLY_METHODS or resolution.kind == "close"
    blocking = {"lookup_failed", "unknown"} | (set() if reduce_only else {"open"})
    stuck = [state for state in states if state in blocking]
    if stuck:
        resolution.outcome = "lookup_failed" if "lookup_failed" in stuck else ("open_order" if "open" in stuck else "unknown")
        return resolution
    resolution.resolved = True
    if "filled" in states:
        resolution.outcome = "filled"
    elif "open" in states:
        resolution.outcome = "open_reduce_only"
    elif "not_live" in states:
        resolution.outcome = "not_live"
    else:
        resolution.outcome = "not_found"
    return resolution


def reconcile_order_journal(
    executor: Any,
    *,
    journal: Any = None,
    halt_switch: Any = None,
    before_epoch: Optional[float] = None,
) -> ReconcileReport:
    """Resolve every unterminated order/close call of a previous process; halt if any stays open.

    ``executor`` provides the exchange lookup (``_query_order_status_by_cloid``),
    the journal (``_get_order_journal``/``_journal_write``) and the halt switch
    (``_halt_switch``); ``journal`` and ``halt_switch`` override them.
    """
    journal = journal if journal is not None else executor._get_order_journal()
    report = ReconcileReport()
    if journal is None:
        return report
    pending = pending_requests(journal.iter_entries(), before_epoch=before_epoch)
    report.checked = len(pending)
    for request in pending:
        resolution = _resolve(executor, request)
        report.resolutions.append(resolution)
        payload = {
            "method": resolution.method,
            "symbol": str((request.get("payload") or {}).get("symbol", "") or ""),
            "call_id": resolution.call_id,
            "phase": "reconciled" if resolution.resolved else "reconcile_unresolved",
            "request_seq": resolution.seq,
            "request_trace_id": resolution.trace_id,
            "outcome": resolution.outcome,
            "client_order_ids": list(resolution.client_order_ids),
            "orders": list(resolution.orders),
        }
        try:
            journal.append(resolution.kind, payload, trace_id=resolution.trace_id,
                           client_order_id=resolution.client_order_ids[0] if resolution.client_order_ids else "")
        except Exception as exc:  # an unjournaled resolution must be redone next start
            _logger.error("reconcile journal write failed: %s", type(exc).__name__)
            resolution.resolved = False
            resolution.outcome = resolution.outcome + "+journal_failed"
        log = _logger.warning if resolution.resolved else _logger.error
        log("startup reconcile %s seq=%s method=%s outcome=%s cloids=%s", payload["phase"], resolution.seq,
            resolution.method, resolution.outcome, ",".join(resolution.client_order_ids))
    unresolved = report.unresolved
    if unresolved:
        first = unresolved[0]
        reason = (
            f"startup reconciliation: {len(unresolved)} journaled order call(s) of a previous run could not be "
            f"resolved on the exchange (first: seq {first.seq} {first.method} {first.outcome}, "
            f"cloids {','.join(first.client_order_ids) or '-'}); reconcile before trading"
        )
        switch = halt_switch if halt_switch is not None else executor._halt_switch()
        report.halt = switch.halt(reason, actor="reconcile")
    return report
