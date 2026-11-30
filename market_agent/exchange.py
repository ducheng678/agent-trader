"""Compatibility module: the Execution Gateway now lives in :mod:`market_agent.execution.gateway`.

Every name callers and tests imported from here is re-exported unchanged.
Assigning ``market_agent.exchange._PROCESS_STARTED_EPOCH`` still sets the
epoch startup reconciliation uses (see ``gateway.reconciliation``).
"""

import os
import time

from market_agent.execution.gateway.guards import _append_drill_gateway_rejection
from market_agent.execution.gateway.journal import (
    _JOURNAL_DROPPED_KEYS,
    _JOURNAL_ERROR_LIMIT,
    _JOURNAL_ORDER_KINDS,
    _carry_order_error,
    _journal_call,
    _journal_cloids,
    _journal_error,
    _journal_logger,
    _journal_value,
    _journaled,
    _JournalCall,
)
from market_agent.execution.gateway.orders import HyperliquidExecutor
from market_agent.execution.gateway.reconciliation import (
    _PROCESS_STARTED_EPOCH,
    _reconcile_lock,
    _reconciled_journals,
)
from market_agent.execution.gateway.rest_reader import (
    HyperliquidRestReader,
    _cumulative_funding_fields,
    active_chart_image_timeframe_specs,
)

__all__ = [
    "_JOURNAL_DROPPED_KEYS",
    "_JOURNAL_ERROR_LIMIT",
    "_JOURNAL_ORDER_KINDS",
    "_PROCESS_STARTED_EPOCH",
    "HyperliquidExecutor",
    "HyperliquidRestReader",
    "_JournalCall",
    "_append_drill_gateway_rejection",
    "_carry_order_error",
    "_cumulative_funding_fields",
    "_journal_call",
    "_journal_cloids",
    "_journal_error",
    "_journal_logger",
    "_journal_value",
    "_journaled",
    "_reconcile_lock",
    "_reconciled_journals",
    "active_chart_image_timeframe_specs",
    "os",
    "time",
]
