"""Risk Engine (blueprint section 3, ENG-07): risk-session decisions with no I/O.

Every method here computes from its arguments, the risk session and the
agent's configuration only: no exchange or reader call, no order, no
logging, audit or metrics, no persistence. ``market_agent.agent_risk_session``
is the orchestration layer that reads the exchange, places orders through
the Execution Gateway, persists and logs, and asks these layers what to do.
The one outside dependency is tick-size alignment of prices, which goes
through the agent's ``_align_price_for_symbol`` (the reader's market
metadata); a test asserts no layer here calls the executor, the reader,
audit, metrics or persistence directly.

==============  ==============================================================
state_codec     risk-session state <-> JSON payload (pure; persistence stays
                in the orchestration layer)
volatility      completed-candle normalisation, Wilder ATR, basis slope
sizing          exit-size precision, completed-size accounting, fill parsing
stops           stop / target construction and staged exit parameters
trailing        profit-in-R, MFE, time-decay and no-follow-through candidates
                and the cross-asset reference (decide, never act)
transitions     fill-to-order matching and management state checks
==============  ==============================================================

The layers are mixins (the agent's configuration is on ``self``), combined
as :class:`RiskEngineMixin`, which ``RiskSessionMixin`` inherits."""

from market_agent.risk_engine.state_codec import RiskStateCodecMixin
from market_agent.risk_engine.volatility import RiskVolatilityMixin
from market_agent.risk_engine.sizing import RiskSizingMixin
from market_agent.risk_engine.stops import RiskStopsMixin
from market_agent.risk_engine.trailing import RiskTrailingMixin
from market_agent.risk_engine.transitions import RiskTransitionsMixin


class RiskEngineMixin(
    RiskStateCodecMixin,
    RiskVolatilityMixin,
    RiskSizingMixin,
    RiskStopsMixin,
    RiskTrailingMixin,
    RiskTransitionsMixin,
):
    """All market_agent.risk_engine layers, for the orchestration mixin to inherit."""


__all__ = [
    "RiskEngineMixin",
    "RiskSizingMixin",
    "RiskStateCodecMixin",
    "RiskStopsMixin",
    "RiskTrailingMixin",
    "RiskTransitionsMixin",
    "RiskVolatilityMixin",
]
