"""Start and stop the convergence bridge for a live trader process."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from market_agent.convergence.config import (
    GOVERNED,
    LEGACY,
    SHADOW,
    ConvergenceConfigError,
    DecisionSourceConfig,
    ShadowSettings,
    resolve_decision_source,
)
from market_agent.convergence.runner import Runner, harness_runner, production_runner

_logger = logging.getLogger("market_agent.convergence")

_SNAPSHOT_READER_METHODS = ("get_mid_price", "get_market_asset_context", "get_candles_snapshot",
                            "get_funding_history", "get_l2_book_snapshot")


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


def market_snapshot_builder_for(reader: Any) -> Optional[Callable[[str], Any]]:
    """The AGT-02 Hyperliquid snapshot over the loop's reader, or ``None`` when the reader cannot serve it."""
    if reader is None or not all(callable(getattr(reader, name, None)) for name in _SNAPSHOT_READER_METHODS):
        return None
    from market_agent.data.snapshot import MarketSnapshotBuilder

    return MarketSnapshotBuilder(reader).build


def live_position_reader(reader: Any) -> Optional[Callable[[str], Optional[Dict[str, Any]]]]:
    """``symbol -> {"side", "size"} | None`` read live from the reader (shadow worker thread)."""
    get_all = getattr(reader, "get_all_positions", None)
    if not callable(get_all):
        return None
    from market_agent.convergence.request_builder import position_from_all_positions

    return lambda symbol: position_from_all_positions(get_all(), symbol)


def start_for_agent(
    agent: Any,
    *,
    config: Optional[DecisionSourceConfig] = None,
    runner: Optional[Runner] = None,
    settings: Optional[ShadowSettings] = None,
    snapshot_builder: Optional[Callable[[str], Any]] = None,
) -> ConvergenceHandle:
    """Install the decision source on ``agent`` (an ``ExecutionLoopMixin``) and start the shadow worker.

    ``legacy``: nothing is started. ``shadow``: a :class:`ShadowBridge` runs
    beside the legacy engine (direct workflow runs, never executed, silent
    shadow-local approvals). ``governed``: the governed engine, running the
    workflow through the Harness (:func:`harness_runner`), and the intent
    guard over canary-scaled exposure caps are installed; this needs a
    ``governed`` config that :func:`resolve_decision_source` produced from a
    released policy. The Harness host bindings are built here, so bad key
    material refuses start-up with :class:`ConvergenceConfigError`.

    ``snapshot_builder`` overrides the AGT-02 market snapshot (tests); by
    default it is built over ``agent.reader`` when the reader can serve it.
    """
    resolved = config or resolve_decision_source()
    if resolved.source == LEGACY:
        return ConvergenceHandle(resolved)
    reader = getattr(agent, "reader", None)
    builder = snapshot_builder if snapshot_builder is not None else market_snapshot_builder_for(reader)
    if resolved.source == SHADOW:
        from market_agent.convergence.bridge import ShadowBridge

        price_of = getattr(reader, "get_mid_price", None)
        bridge = ShadowBridge(runner or production_runner(), settings=settings or ShadowSettings.from_env(),
                              price_of=price_of, decision_source=SHADOW, snapshot_builder=builder,
                              position_of=live_position_reader(reader)).start()
        agent._install_decision_source(SHADOW, shadow_bridge=bridge)
        print(f"[decision_source] shadow (legacy decides; governed runs alongside) {resolved.note}".rstrip(), flush=True)
        return ConvergenceHandle(resolved, bridge)
    if resolved.source == GOVERNED:
        if resolved.canary_fraction is None:
            raise RuntimeError("governed decision source requires a canary fraction")
        from market_agent.convergence.governed import GovernedDecisionEngine
        from market_agent.convergence.intent import GovernedIntentGuard, intent_ttl_from_env
        from market_agent.execution.risk_guard import RiskLimits

        if runner is None:
            try:
                runner = harness_runner()
            except Exception as exc:
                raise ConvergenceConfigError(
                    f"DECISION_SOURCE=governed refused: the Harness host bindings did not load "
                    f"({type(exc).__name__}: {exc})"
                ) from exc
        live_inputs = getattr(agent, "_governed_decision_inputs", None)
        engine = GovernedDecisionEngine(
            agent.engine, runner, canary_fraction=resolved.canary_fraction,
            intent_ttl_seconds=intent_ttl_from_env(), live_inputs=live_inputs if callable(live_inputs) else None,
            snapshot_builder=builder, model_policy_hash=resolved.policy_hash,
        )
        guard = GovernedIntentGuard(RiskLimits.from_env().scaled_for_canary(resolved.canary_fraction),
                                    intent_source=engine.current_intent)
        agent._install_decision_source(GOVERNED, governed_engine=engine, governed_guard=guard)
        print(
            f"[decision_source] governed canary_fraction={resolved.canary_fraction:g} "
            f"policy={resolved.policy_preset}:{resolved.policy_hash[:12]} harness=on "
            f"intent_ttl={engine.intent_ttl_seconds:g}s market_snapshot={'hyperliquid' if builder else 'loop'}",
            flush=True,
        )
        return ConvergenceHandle(resolved)
    raise RuntimeError(f"unknown decision source {resolved.source!r}")
