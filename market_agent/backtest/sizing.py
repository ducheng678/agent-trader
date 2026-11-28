"""Production sizing and the production pre-trade guard, driven from the simulator.

Nothing here re-derives a sizing formula. :class:`ProductionSizer` is a minimal host
for the live agent's own mixins and calls ``MaterializationMixin._derive_local_sizing``
(stop-derived notional, fee-aware, margin and max-leverage bounded) exactly as the
trader does. :func:`build_replay_guard` builds the real :class:`PreTradeGuard` with
a simulated clock and a private state/halt directory so replay never touches the
live ``runtime/`` files.

Ideal refactor (not done here, production modules are out of scope): lift the body
of ``_derive_local_sizing`` and ``_build_stop_profile_from_entry_decision`` into a pure
``size_from_stop(entry, stop, side, equity, available_margin, max_leverage,
taker_fee_rate, max_planned_loss_ratio, fallback_usd)`` function in
``market_agent/execution`` that both the agent mixin and this package call; the host
class below would then disappear.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional

from market_agent.agent_helper_reset import HelperResetMixin
from market_agent.agent_materialization import MaterializationMixin
from market_agent.agent_risk_session import RiskSessionMixin
from market_agent.execution.risk_guard import HaltSwitch, PreTradeGuard, RiskLimits
from market_agent.models import StrategyDecision


class _ReplayReader:
    """The two reader calls sizing makes: user fee rates and the market spec."""

    def __init__(self, taker_fee_rate: float, max_leverage: int):
        self.taker_fee_rate = taker_fee_rate
        self.max_leverage = max_leverage

    def get_user_fee_rates(self) -> dict[str, Any]:
        return {"known": True, "taker_fee_rate": self.taker_fee_rate, "source": "backtest_fee_model"}

    def get_market_spec(self, symbol: str) -> dict[str, Any]:
        return {"max_leverage": self.max_leverage}


class ProductionSizer(HelperResetMixin, MaterializationMixin, RiskSessionMixin):  # type: ignore[misc]
    """Host object for the agent's sizing mixins.

    ``instrument_market_profiles`` is empty, so the profile ATR stop clip reports
    ``no_profile`` and leaves the stop alone (pass profiles to exercise it).
    """

    def __init__(
        self,
        *,
        taker_fee_rate: float,
        exchange_max_leverage: int,
        max_planned_loss_ratio: float,
        max_planned_loss_usd_fallback: float = 0.0,
        instrument_market_profiles: Optional[dict[str, Any]] = None,
    ):
        self.symbol = ""
        self.instrument_market_profiles = dict(instrument_market_profiles or {})
        self.max_planned_loss_ratio = max_planned_loss_ratio
        self.max_planned_loss_usd_fallback = max_planned_loss_usd_fallback
        self.reader = _ReplayReader(taker_fee_rate, exchange_max_leverage)
        self.exchange_max_leverage = exchange_max_leverage
        self.audit: list[tuple[str, Any]] = []

    def _audit_event(self, name: str, payload: Any = None, *args: Any, **kwargs: Any) -> None:
        self.audit.append((name, payload))

    def size(self, *, symbol: str, side: str, entry_price: float, stop_price: float, equity_usd: float) -> dict[str, Any]:
        """Run production sizing for a flat account holding ``equity_usd``."""
        self.symbol = symbol
        decision = StrategyDecision(
            action=side,  # type: ignore[arg-type]
            suggested_notional_usd=0.0,
            entry_price=float(entry_price),
            stop_loss_price=float(stop_price),
            planned_margin_used_usd=0.0,
            planned_max_loss_usd=0.0,
        )
        snapshot = {
            "symbol": symbol,
            "side": "flat",
            "size": 0.0,
            "mid_price": float(entry_price),
            "account_equity_usd": float(equity_usd),
            "perp_account_equity_usd": float(equity_usd),
            "available_margin_usd": float(equity_usd),
            "max_leverage": self.exchange_max_leverage,
        }
        result = self._derive_local_sizing(side=side, decision_context=decision, position_snapshot=snapshot)
        result = dict(result)
        result["final_stop_price"] = float(decision.stop_loss_price)
        return result


def build_replay_guard(limits: RiskLimits, state_dir: str | Path, clock: Callable[[], float]) -> PreTradeGuard:
    """The production guard with replay-private state files and a simulated clock."""
    directory = Path(state_dir)
    directory.mkdir(parents=True, exist_ok=True)
    halt_path = directory / "trading_halt.json"
    state_path = directory / "risk_guard_state.json"
    for path in (halt_path, state_path):
        if path.exists():
            path.unlink()
    replay_limits = RiskLimits(
        max_leverage=limits.max_leverage,
        max_position_notional_to_equity=limits.max_position_notional_to_equity,
        max_order_notional_usd=limits.max_order_notional_usd,
        max_position_notional_usd=limits.max_position_notional_usd,
        daily_loss_limit_ratio=limits.daily_loss_limit_ratio,
        max_drawdown_ratio=limits.max_drawdown_ratio,
        max_risk_orders_per_minute=limits.max_risk_orders_per_minute,
        symbol_allowlist=limits.symbol_allowlist,
        halt_path=str(halt_path),
        state_path=str(state_path),
    )
    return PreTradeGuard(replay_limits, clock=clock, halt_switch=HaltSwitch(halt_path))
