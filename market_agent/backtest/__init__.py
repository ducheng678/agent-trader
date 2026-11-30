"""Point-in-time event replay backtester (blueprint EVAL-09, sections 5.5 L4 and 5.8).

Pipeline: :class:`~market_agent.backtest.tape.Tape` -> per event a
:class:`~market_agent.backtest.tape.PointInTimeView` -> a decision source -> production
sizing and :class:`~market_agent.execution.risk_guard.PreTradeGuard` -> fill simulation ->
metrics, baselines and knowledge-cutoff labelling -> ``report.json`` / ``report.md``.
"""

from market_agent.backtest.decisions import (
    DecisionSource,
    ModelEngineAdapter,
    MomentumRuleSource,
    NoTradeSource,
    RecordedDecisionSource,
    RecordingDecisionSource,
    TradeIntent,
)
from market_agent.backtest.engine import OPTIMISTIC_LABEL, BacktestConfig, run_backtest, run_source
from market_agent.backtest.events import ReplayEvent, load_events
from market_agent.backtest.execution import FeeModel, SlippageModel
from market_agent.backtest.tape import Candle, FundingRate, LookAheadError, PointInTimeView, Tape

__all__ = [
    "OPTIMISTIC_LABEL",
    "BacktestConfig",
    "Candle",
    "DecisionSource",
    "FeeModel",
    "FundingRate",
    "LookAheadError",
    "ModelEngineAdapter",
    "MomentumRuleSource",
    "NoTradeSource",
    "PointInTimeView",
    "RecordedDecisionSource",
    "RecordingDecisionSource",
    "ReplayEvent",
    "SlippageModel",
    "Tape",
    "TradeIntent",
    "load_events",
    "run_backtest",
    "run_source",
]
