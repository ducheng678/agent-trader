"""Execution loop parts (ENG-07), split from ``market_agent.agent_execution_loop`` by responsibility.

================  ============================================================
position_context  position snapshots read before deciding and executing
entry_guards      passive-entry deviation / basis-chase guards and the
                  security action guardian gate
passive_prefetch  passive event judge and chart-context prefetch, tape events
decision_pipeline decision source, shadow capture and governed inputs
playbook_actions  immediate playbook actions and decision execution
                  (exceptional_actions: legacy TradeIntent records and
                  the approval gate, blueprint 3.4, 6.5, AGT-04)
session_steps     risk-session and position-management steps per loop tick
risk_loop         the risk thread and the risk-state lock (SAFE-04)
================  ============================================================

``ExecutionLoopMixin`` (``query_new_playbook``, ``run_forever``, ``run_once``
and the wake/intake helpers) inherits :class:`ExecutionLoopPartsMixin`."""

from market_agent.execution_loop.position_context import PositionContextMixin
from market_agent.execution_loop.entry_guards import EntryGuardsMixin
from market_agent.execution_loop.passive_prefetch import PassivePrefetchMixin
from market_agent.execution_loop.decision_pipeline import DecisionPipelineMixin
from market_agent.execution_loop.exceptional_actions import ExceptionalActionsMixin
from market_agent.execution_loop.playbook_actions import PlaybookActionsMixin
from market_agent.execution_loop.session_steps import SessionStepsMixin
from market_agent.execution_loop.risk_loop import RiskLoopMixin


class ExecutionLoopPartsMixin(
    PositionContextMixin,
    EntryGuardsMixin,
    PassivePrefetchMixin,
    DecisionPipelineMixin,
    PlaybookActionsMixin,
    SessionStepsMixin,
    RiskLoopMixin,
):
    """All market_agent.execution_loop layers, for the orchestration mixin to inherit."""


__all__ = [
    "DecisionPipelineMixin",
    "EntryGuardsMixin",
    "ExceptionalActionsMixin",
    "ExecutionLoopPartsMixin",
    "PassivePrefetchMixin",
    "PlaybookActionsMixin",
    "PositionContextMixin",
    "RiskLoopMixin",
    "SessionStepsMixin",
]
