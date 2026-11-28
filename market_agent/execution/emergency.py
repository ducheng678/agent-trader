"""Emergency actions: cancel every open order, or halt and flatten everything.

Both only reduce exposure, so the pre-trade guard never blocks them. They
respect ``ENABLE_LIVE_TRADING``: with it unset they report what they would do.

``flatten`` trips the halt *first*, so a running agent cannot reopen a
position while this closes it, then cancels resting orders (entries and
exits), then closes each open position with a reduce-only market close.
Each step is attempted for every symbol even if another symbol fails; the
result lists every failure so the operator can act on it.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from market_agent.execution.risk_guard import HaltSwitch, RiskLimits
from market_agent.symbols import canonicalize_execution_symbol


def _executor_factory(reader: Any) -> Callable[[str], Any]:
    from market_agent.exchange import HyperliquidExecutor

    cache: Dict[str, Any] = {}

    def build(symbol: str) -> Any:
        if symbol not in cache:
            cache[symbol] = HyperliquidExecutor(reader, symbol)
        return cache[symbol]

    return build


def _accepted(executor: Any, result: Any) -> bool:
    if not isinstance(result, dict) or result.get("accepted") is False:
        return False
    detector = getattr(executor, "_result_has_exchange_error", None)
    if callable(detector):
        return not detector(result.get("actions", []))
    return True


def _file(executor: Any, result: Any, record: Dict[str, Any], *, done: list, failed: list, dry_run: list) -> None:
    entry = {**record, "message": (result or {}).get("message", "") if isinstance(result, dict) else ""}
    if isinstance(result, dict) and result.get("mode") == "dry_run":
        dry_run.append(entry)
    elif _accepted(executor, result):
        done.append(entry)
    else:
        failed.append(entry)


def cancel_all(reader: Any, *, executor_for: Optional[Callable[[str], Any]] = None, reason: str = "emergency_cancel_all") -> Dict[str, Any]:
    executor_for = executor_for or _executor_factory(reader)
    cancelled: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    dry_run: List[Dict[str, Any]] = []
    try:
        orders = list(reader.get_frontend_open_orders() or [])
    except Exception as exc:
        return {"ok": False, "cancelled": [], "dry_run": [], "failed": [{"stage": "list_open_orders", "error": str(exc)}]}
    for order in orders:
        symbol = canonicalize_execution_symbol(order.get("coin") or "")
        oid = order.get("oid")
        record = {"symbol": symbol, "oid": oid, "reduce_only": bool(order.get("reduceOnly", False))}
        if not symbol or oid is None:
            failed.append({**record, "error": "order missing coin or oid"})
            continue
        try:
            executor = executor_for(symbol)
            result = executor.cancel_entry_order(oid=int(oid), reason=reason)
        except Exception as exc:
            failed.append({**record, "error": str(exc)})
            continue
        _file(executor, result, record, done=cancelled, failed=failed, dry_run=dry_run)
    return {"ok": not failed, "cancelled": cancelled, "dry_run": dry_run, "failed": failed}


def flatten(
    reader: Any,
    *,
    reason: str,
    halt_switch: Optional[HaltSwitch] = None,
    executor_for: Optional[Callable[[str], Any]] = None,
) -> Dict[str, Any]:
    halt_switch = halt_switch or HaltSwitch(RiskLimits.from_env().halt_path)
    halt = halt_switch.halt(f"flatten: {reason}", actor="emergency_flatten")
    executor_for = executor_for or _executor_factory(reader)
    cancel_result = cancel_all(reader, executor_for=executor_for, reason="emergency_flatten")
    closed: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    dry_run: List[Dict[str, Any]] = list(cancel_result["dry_run"])
    try:
        positions = list((reader.get_all_positions() or {}).get("positions", []) or [])
    except Exception as exc:
        positions = []
        failed.append({"stage": "list_positions", "error": str(exc)})
    for position in positions:
        size = float(position.get("size", 0.0) or 0.0)
        symbol = canonicalize_execution_symbol(position.get("symbol") or "")
        if not symbol or size == 0.0:
            continue
        side = "long" if size > 0 else "short"
        record = {"symbol": symbol, "side": side, "size": size}
        try:
            executor = executor_for(symbol)
            snapshot = reader.get_position_snapshot(symbol)
            result = executor.close_position(side, "emergency_flatten", position_before=snapshot)
        except Exception as exc:
            failed.append({**record, "error": str(exc)})
            continue
        _file(executor, result, record, done=closed, failed=failed, dry_run=dry_run)
    failed.extend({"stage": "cancel", **item} for item in cancel_result["failed"])
    return {
        "ok": not failed,
        "halt": halt,
        "cancelled": cancel_result["cancelled"],
        "closed": closed,
        "dry_run": dry_run,
        "failed": failed,
    }
