"""Startup reconciliation call (REL-09)."""

import sys
import threading
import time
from typing import Any, Optional, Set

from market_agent.execution import order_journal
from market_agent.execution.gateway.base import ExecutorBase
from market_agent.execution.gateway.journal import (
    _journal_logger,
)

# Startup reconciliation (REL-09) runs once per process and journal file;
# calls journaled after this process started are never treated as a crash's leftovers.
_PROCESS_STARTED_EPOCH = time.time()
_reconciled_journals: Set[str] = set()
_reconcile_lock = threading.Lock()
_takeover_lock = threading.RLock()
_EXPORTED_PROCESS_STARTED_EPOCH = _PROCESS_STARTED_EPOCH
_COMPAT_MODULE = "market_agent.exchange"


def _executor_factory(reader: Any) -> Any:
    """Executors for other symbols (cancelling a previous leader's order on another market)."""
    cache: dict = {}

    def build(symbol: str) -> Any:
        if symbol not in cache:
            from market_agent.exchange import HyperliquidExecutor

            cache[symbol] = HyperliquidExecutor(reader, symbol)
        return cache[symbol]

    return build


def _process_started_epoch() -> float:
    """This process's start epoch.

    ``market_agent.exchange`` re-exports ``_PROCESS_STARTED_EPOCH``; a value
    assigned there (as callers did before the gateway split) still takes
    effect, otherwise this module's value is used.
    """
    compat = sys.modules.get(_COMPAT_MODULE)
    value = getattr(compat, "_PROCESS_STARTED_EPOCH", None) if compat is not None else None
    if isinstance(value, (int, float)) and value != _EXPORTED_PROCESS_STARTED_EPOCH:
        return float(value)
    return _PROCESS_STARTED_EPOCH


class StartupReconcileMixin(ExecutorBase):
    def _takeover_reconcile(self, journal: Any) -> bool:
        """SAFE-07: once per lease token, reconcile the exchange's open orders and positions.

        The previous leader's journal is on its host, so this host's journal
        cannot name its in-flight orders: see
        :func:`market_agent.execution.reconcile.reconcile_exchange_on_takeover`
        for the rule. True when it ran. Never raises: a failure halts risk increases.
        """
        from market_agent.execution import lease as trader_lease
        from market_agent.execution import reconcile

        held = trader_lease.active_lease()
        if held is None or not held.needs_reconcile() or not getattr(self, "enabled", False):
            return False
        with _takeover_lock:
            if not held.needs_reconcile():
                return False
            # Marked first: the per-symbol executors built for the cancels must not run it again.
            held.mark_reconciled()
            try:
                report = reconcile.reconcile_exchange_on_takeover(
                    self, journal=journal, executor_for=_executor_factory(self.reader))
            except Exception as exc:
                reason = f"takeover reconciliation failed ({type(exc).__name__}); reconcile before trading"
                _journal_logger.error(reason)
                self._halt_switch().halt(reason, actor="failover")
                return True
        print(
            f"[takeover_reconcile] open_orders={report.open_orders} cancelled={len(report.cancelled_orders)} "
            f"adopted={len(report.adopted_orders)} positions={len(report.positions)} halted={bool(report.halt)}",
            flush=True,
        )
        return True

    def reconcile_on_startup(self, *, force: bool = False, before_epoch: Optional[float] = None) -> Any:
        """Resolve the journal's unterminated orders of a previous process (once per process and journal).

        Returns the :class:`~market_agent.execution.reconcile.ReconcileReport`,
        or None when it already ran (or there is no journal). Never raises:
        when reconciliation itself fails, risk increases are halted.
        """
        from market_agent.execution import reconcile

        try:
            journal = self._get_order_journal()
        except Exception as exc:
            reason = f"startup reconciliation could not open the order journal ({type(exc).__name__})"
            _journal_logger.error(reason)
            if order_journal.journal_required():
                self._halt_switch().halt(reason, actor="reconcile")
            self._takeover_reconcile(None)
            return None
        self._takeover_reconcile(journal)
        if journal is None:
            return None
        key = str(getattr(journal, "path", id(journal)))
        with _reconcile_lock:
            if key in _reconciled_journals and not force:
                return None
            _reconciled_journals.add(key)
        try:
            report = reconcile.reconcile_order_journal(
                self, journal=journal,
                before_epoch=_process_started_epoch() if before_epoch is None else before_epoch,
            )
        except Exception as exc:
            reason = f"startup reconciliation failed ({type(exc).__name__}); reconcile before trading"
            _journal_logger.error(reason)
            self._halt_switch().halt(reason, actor="reconcile")
            return None
        if report.checked:
            print(
                f"[startup_reconcile] checked={report.checked} unresolved={len(report.unresolved)} "
                f"halted={bool(report.halt)}",
                flush=True,
            )
        return report
