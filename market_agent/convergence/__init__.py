"""Convergence bridge between the legacy single-prompt engine and the governed workflow.

Blueprint 3.5 (wrap, shadow, switch) and 11 row 4. See :mod:`.config` for the
``DECISION_SOURCE`` switch, :mod:`.bridge` for the shadow worker, :mod:`.report`
for the comparison report (``python -m market_agent.convergence report``) and
:mod:`.chaos` for the REL-09 chaos suite (``python -m market_agent.convergence.chaos``).

Safety rule: by default (``DECISION_SOURCE`` unset = ``legacy``) nothing here
runs, and in ``shadow`` the governed workflow never reaches an executor.
"""

from market_agent.convergence.config import (
    DECISION_SOURCES,
    GOVERNED,
    LEGACY,
    SHADOW,
    ConvergenceConfigError,
    DecisionSourceConfig,
    ShadowSettings,
    resolve_decision_source,
)
from market_agent.convergence.request_builder import LiveContext, build_workflow_request

__all__ = [
    "DECISION_SOURCES",
    "GOVERNED",
    "LEGACY",
    "SHADOW",
    "ConvergenceConfigError",
    "DecisionSourceConfig",
    "LiveContext",
    "ShadowSettings",
    "build_workflow_request",
    "resolve_decision_source",
    "start_for_agent",
]


def start_for_agent(agent, **kwargs):  # type: ignore[no-untyped-def]
    from market_agent.convergence.lifecycle import start_for_agent as _start

    return _start(agent, **kwargs)
