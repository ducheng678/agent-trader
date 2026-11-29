"""Start and stop the convergence bridge for a live trader process."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

from market_agent.convergence.config import (
    GOVERNED,
    LEGACY,
    SHADOW,
    DecisionSourceConfig,
    ShadowSettings,
    resolve_decision_source,
)
from market_agent.convergence.runner import Runner, production_runner

_logger = logging.getLogger("market_agent.convergence")


@dataclass
class ConvergenceHandle:
    config: DecisionSourceConfig
    bridge: Any = None

    def stop(self, timeout: float = 5.0) -> None:
        if self.bridge is not None:
            try:
                self.bridge.stop(timeout)
            except Exception as exc:  # shutdown must continue
                _logger.error("shadow bridge stop failed: %s", type(exc).__name__)


def start_for_agent(
    agent: Any,
    *,
    config: Optional[DecisionSourceConfig] = None,
    runner: Optional[Runner] = None,
    settings: Optional[ShadowSettings] = None,
) -> ConvergenceHandle:
    """Install the decision source on ``agent`` (an ``ExecutionLoopMixin``) and start the shadow worker.

    ``legacy``: nothing is started. ``shadow``: a :class:`ShadowBridge` runs
    beside the legacy engine. ``governed``: the governed engine and a
    canary-scaled guard are installed; this needs a ``governed`` config that
    :func:`resolve_decision_source` produced from a released policy.
    """
    resolved = config or resolve_decision_source()
    if resolved.source == LEGACY:
        return ConvergenceHandle(resolved)
    if resolved.source == SHADOW:
        from market_agent.convergence.bridge import ShadowBridge

        reader = getattr(agent, "reader", None)
        price_of = getattr(reader, "get_mid_price", None)
        bridge = ShadowBridge(runner or production_runner(), settings=settings or ShadowSettings.from_env(),
                              price_of=price_of, decision_source=SHADOW).start()
        agent._install_decision_source(SHADOW, shadow_bridge=bridge)
        print(f"[decision_source] shadow (legacy decides; governed runs alongside) {resolved.note}".rstrip(), flush=True)
        return ConvergenceHandle(resolved, bridge)
    if resolved.source == GOVERNED:
        if resolved.canary_fraction is None:
            raise RuntimeError("governed decision source requires a canary fraction")
        from market_agent.convergence.governed import GovernedDecisionEngine
        from market_agent.execution.risk_guard import PreTradeGuard

        guard = PreTradeGuard.for_governed_intents(resolved.canary_fraction)
        engine = GovernedDecisionEngine(agent.engine, runner or production_runner(),
                                        canary_fraction=resolved.canary_fraction)
        agent._install_decision_source(GOVERNED, governed_engine=engine, governed_guard=guard)
        print(
            f"[decision_source] governed canary_fraction={resolved.canary_fraction:g} "
            f"policy={resolved.policy_preset}:{resolved.policy_hash[:12]}",
            flush=True,
        )
        return ConvergenceHandle(resolved)
    raise RuntimeError(f"unknown decision source {resolved.source!r}")
