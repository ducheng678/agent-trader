"""Materialization parts (ENG-07), split from ``market_agent.agent_materialization`` by responsibility.

================  ============================================================
position_basis    the position basis state (side, confidence, notional)
pricing           price alignment, exit legs, R multiples, margin basis
order_refs        exchange open-order parsing and matching to risk-session legs
startup_restore   rebuilding a risk session at startup from persisted state,
                  fills and resting exchange orders
================  ============================================================

``MaterializationMixin`` (sizing, entry-to-management conversion and live
position-management materialization) inherits :class:`MaterializationPartsMixin`."""

from market_agent.materialization.position_basis import PositionBasisMixin
from market_agent.materialization.pricing import PricingMixin
from market_agent.materialization.order_refs import OrderRefsMixin
from market_agent.materialization.startup_restore import StartupRestoreMixin


class MaterializationPartsMixin(
    PositionBasisMixin,
    PricingMixin,
    OrderRefsMixin,
    StartupRestoreMixin,
):
    """All market_agent.materialization layers, for the orchestration mixin to inherit."""


__all__ = [
    "MaterializationPartsMixin",
    "OrderRefsMixin",
    "PositionBasisMixin",
    "PricingMixin",
    "StartupRestoreMixin",
]
