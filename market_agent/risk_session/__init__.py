"""Risk-session orchestration parts (ENG-07): the I/O side of the risk session.

These layers act on what the Risk Engine (:mod:`market_agent.risk_engine`)
decides: they read the exchange, place and cancel orders through the
Execution Gateway, persist state and audit.

==============  ==============================================================
persistence     the risk-session state file (load, persist, clear, decode)
profit_actions  executing soft stop, basis profit lock, time-decay and
                no-follow-through exits
resting_orders  resting TP/SL order sync, resync, stop-placement failure,
                exchange fill reconciliation and user-fill processing
==============  ==============================================================

``RiskSessionMixin`` (``market_agent.agent_risk_session``) inherits
:class:`RiskSessionPartsMixin` and keeps session construction, pending entry
orders, market context and management hand-off."""

from market_agent.risk_session.persistence import RiskSessionPersistenceMixin
from market_agent.risk_session.profit_actions import RiskProfitActionsMixin
from market_agent.risk_session.resting_orders import RiskRestingOrdersMixin


class RiskSessionPartsMixin(
    RiskSessionPersistenceMixin,
    RiskProfitActionsMixin,
    RiskRestingOrdersMixin,
):
    """All market_agent.risk_session layers, for the orchestration mixin to inherit."""


__all__ = [
    "RiskProfitActionsMixin",
    "RiskRestingOrdersMixin",
    "RiskSessionPartsMixin",
    "RiskSessionPersistenceMixin",
]
