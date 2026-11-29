"""Execution Gateway (blueprint section 3, ENG-07): the only code that talks to the exchange.

Layout, one concern per module:

==================  ==========================================================
rest_reader         ``HyperliquidRestReader``: read-only REST/info access
orders              ``HyperliquidExecutor``: place / cancel / modify primitives
idempotency         client order id allocation and lost-response lookup
journal             journal decoration of every executor call (SEC-06)
guards              pre-trade guard, drill and untraced-order refusals
reconciliation      startup reconciliation call (REL-09)
sizing              pure precision, sizing and result-parsing helpers
position_target     exposure targeting built on the primitives
==================  ==========================================================

``market_agent.exchange`` re-exports these names for existing callers.
"""

from market_agent.execution.gateway.orders import HyperliquidExecutor
from market_agent.execution.gateway.rest_reader import HyperliquidRestReader, active_chart_image_timeframe_specs

__all__ = ["HyperliquidExecutor", "HyperliquidRestReader", "active_chart_image_timeframe_specs"]
