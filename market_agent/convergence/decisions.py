"""Normalised decision records for the legacy engine and the governed workflow.

Both sides are reduced to the same small record, so they can be compared,
journaled and scored the same way::

    {"action": "long"|"short"|"no_trade", "entry_price": float|None,
     "stop_price": float|None, "confidence": float|None, "execute_now": bool,
     "symbol": str, "no_trade_reason": str}
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Mapping, Optional

ACTIONS = ("long", "short", "no_trade")


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number <= 0.0:
        return None
    return number


def _unit(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return min(1.0, max(0.0, number))


def _action(value: Any) -> str:
    text = str(getattr(value, "value", value) or "").strip().lower()
    return text if text in ACTIONS else "no_trade"


def empty_decision(reason: str, *, symbol: str = "") -> Dict[str, Any]:
    return {
        "action": "no_trade",
        "entry_price": None,
        "stop_price": None,
        "confidence": None,
        "execute_now": False,
        "symbol": str(symbol or ""),
        "no_trade_reason": str(reason or "no_trade"),
    }


def legacy_decision_from_playbook(playbook: Any, *, symbol: str = "", outcome: str = "") -> Dict[str, Any]:
    """Record of a legacy ``GenericPlaybook`` (or ``None`` when the decision failed)."""
    if playbook is None:
        return empty_decision(outcome or "legacy_decision_failed", symbol=symbol)
    entry_plan = getattr(playbook, "entry_plan", None)
    decision = getattr(entry_plan, "action_decision", None)
    action = _action(getattr(decision, "action", None))
    record = {
        "action": action,
        "entry_price": _number(getattr(decision, "entry_price", None)) if action != "no_trade" else None,
        "stop_price": _number(getattr(decision, "stop_loss_price", None)) if action != "no_trade" else None,
        "confidence": _unit(getattr(playbook, "trigger_confidence", None)),
        "execute_now": bool(getattr(entry_plan, "execute_now", False)) if action != "no_trade" else False,
        "symbol": str(getattr(playbook, "selected_symbol", "") or symbol or ""),
        "no_trade_reason": "",
    }
    if action == "no_trade":
        relevance = str(getattr(playbook, "trigger_event_relevance", "") or "")
        record["no_trade_reason"] = outcome or (
            f"relevance_{relevance}" if relevance in {"unrelated", "duplicate"} else "no_trade"
        )
    return record


def governed_decision_from_result(result: Any, *, symbol: str = "") -> Dict[str, Any]:
    """Record of a governed ``WorkflowResult`` (or ``WorkflowExecution``)."""
    result = getattr(result, "result", result)
    if result is None:
        return empty_decision("governed_no_result", symbol=symbol)
    payload = getattr(result, "playbook_payload", None)
    terminal = str(getattr(getattr(result, "terminal_mode", None), "value", "") or "")
    final_action = _action(getattr(result, "final_action", None))
    action = _action(getattr(payload, "action", None)) if payload is not None else "no_trade"
    if final_action == "no_trade":
        action = "no_trade"
    if action == "no_trade":
        codes = tuple(getattr(payload, "conflict_codes", ()) or ()) if payload is not None else ()
        reason = (
            str(getattr(result, "uncertainty_reason", "") or "")
            or ",".join(str(code) for code in codes)
            or str(getattr(payload, "uncertainty_reason", "") or "" if payload is not None else "")
            or f"terminal_{terminal or 'unknown'}"
        )
        record = empty_decision(reason, symbol=symbol)
        record["confidence"] = _unit(getattr(payload, "decision_confidence", None)) if payload is not None else None
        return record
    return {
        "action": action,
        "entry_price": _number(getattr(payload, "entry_price", None)),
        "stop_price": _number(getattr(payload, "stop_price", None)),
        "confidence": _unit(getattr(payload, "decision_confidence", None)),
        "execute_now": bool(getattr(payload, "execute_now", False)),
        "symbol": str(symbol or ""),
        "no_trade_reason": "",
    }


def would_trade(decision: Mapping[str, Any]) -> bool:
    return str(decision.get("action", "no_trade")) in {"long", "short"}


def compare(legacy: Mapping[str, Any], governed: Mapping[str, Any]) -> Dict[str, Any]:
    """Agreement and level deltas between the two records (deltas relative to the legacy entry)."""
    legacy_action = str(legacy.get("action", "no_trade"))
    governed_action = str(governed.get("action", "no_trade"))
    both_trade = would_trade(legacy) and would_trade(governed)
    entry_delta = stop_delta = None
    if both_trade:
        legacy_entry, governed_entry = _number(legacy.get("entry_price")), _number(governed.get("entry_price"))
        legacy_stop, governed_stop = _number(legacy.get("stop_price")), _number(governed.get("stop_price"))
        if legacy_entry and governed_entry:
            entry_delta = (governed_entry - legacy_entry) / legacy_entry
        if legacy_entry and legacy_stop and governed_stop:
            stop_delta = (governed_stop - legacy_stop) / legacy_entry
    return {
        "action_agreement": legacy_action == governed_action,
        "direction_agreement": both_trade and legacy_action == governed_action,
        "entry_delta": entry_delta,
        "stop_delta": stop_delta,
    }


def intent_id(trace_id: str, workflow_id: str, decision: Mapping[str, Any]) -> str:
    """Hash of the run and the decision (blueprint 3.4 ``TradeIntent.intent_id``)."""
    body = json.dumps({"trace_id": trace_id, "workflow_id": workflow_id, "decision": dict(decision)},
                      sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def r_multiple(decision: Mapping[str, Any], mark: Optional[float], *, stopped: bool = False) -> Optional[float]:
    """R multiple of taking the playbook levels, marked at ``mark`` (-1 once the stop was crossed)."""
    action = str(decision.get("action", "no_trade"))
    entry, stop = _number(decision.get("entry_price")), _number(decision.get("stop_price"))
    price = _number(mark)
    if action not in {"long", "short"} or entry is None or stop is None or price is None:
        return None
    risk = (entry - stop) if action == "long" else (stop - entry)
    if risk <= 0:
        return None
    if stopped:
        return -1.0
    move = (price - entry) if action == "long" else (entry - price)
    return max(-1.0, move / risk)


def stop_crossed(decision: Mapping[str, Any], mark: Optional[float]) -> bool:
    action = str(decision.get("action", "no_trade"))
    stop, price = _number(decision.get("stop_price")), _number(mark)
    if stop is None or price is None:
        return False
    return (action == "long" and price <= stop) or (action == "short" and price >= stop)
