"""Typed, validated start-up configuration for the live trading process.

``unified_market_agent.py`` and the ``market_agent/agent_*`` mixins read their
settings inline with bare ``float()``/``int()`` and silently clamp bad values.
This module validates the safety-critical subset once, at start-up, and fails
with a single error that lists every problem, so an operator fixes them all in
one pass instead of discovering them one crash (or one silent clamp) at a time.

Call it before the trader takes its instance lock or builds the agent::

    from market_agent.runtime_config import validate_live_runtime_config

    runtime_config = validate_live_runtime_config()   # raises RuntimeConfigError

Rules worth knowing:

* An unset variable takes the same default the trading code uses, and the same
  legacy fallbacks (``MAX_PLANNED_LOSS_FRACTION`` and so on). A numeric
  variable that is *set but blank* is an error: ``os.getenv`` returns ``""``
  for it and the trading code's ``float("")``/``int("")`` would crash.
* Integer settings must be written as integers (``5``, not ``5.0``), because
  the trading code parses them with ``int()``.
* Values the code would silently clamp (a negative fraction, a TP2 below TP1)
  are rejected here instead.
* ``ENABLE_LIVE_TRADING`` and the other ``ENABLE_*`` switches that the code
  compares with ``== "true"`` must be ``true`` or ``false``. ``1`` or ``yes``
  would be read as *false* by the executor, so they are rejected as ambiguous.
* The signing key is never read. Only its presence, its source and the key
  file's type, owner and permissions are checked, mirroring
  ``market_agent/execution/key_custody.py``.
* ``RISK_ALLOW_UNSAFE_LIMITS=true`` is the single explicit override for the soft
  bounds (planned loss ratio above 5%, disabled risk-guard caps while live,
  unusually high leverage or loss limits). Hard bounds have no override.
"""

from __future__ import annotations

import os
import re
import stat
from pathlib import Path
from typing import Annotated, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

__all__ = [
    "RuntimeConfig",
    "RuntimeConfigError",
    "ExchangeConfig",
    "SigningKeyConfig",
    "LossLimitConfig",
    "RiskGuardConfig",
    "RiskManagementConfig",
    "ModelConfig",
    "LoopConfig",
    "validate_live_runtime_config",
]

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
VALID_NETWORKS = ("mainnet", "testnet")
VALID_TIMEFRAMES = ("1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h", "8h", "12h", "1d")
ADDRESS_RE = re.compile(r"^0x[0-9a-fA-F]{40}$")
PRIVATE_KEY_RE = re.compile(r"^(0x)?[0-9a-fA-F]{64}$")
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]*$")

# Soft bounds: exceeding them needs RISK_ALLOW_UNSAFE_LIMITS=true.
SOFT_MAX_PLANNED_LOSS_RATIO = 0.05
SOFT_MAX_LEVERAGE = 20
SOFT_MAX_DAILY_LOSS_LIMIT_RATIO = 0.10
SOFT_MAX_DRAWDOWN_RATIO = 0.25

# Variables whose value must never be echoed in an error message.
_DO_NOT_ECHO = {"HL_ACCOUNT_ADDRESS", "HL_USER_FILLS_ADDRESS", "HL_SECRET_KEY", "OPENAI_API_KEY",
                "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"}


class RuntimeConfigError(ValueError):
    """Raised once with every configuration problem found."""

    def __init__(self, problems: Sequence[str]):
        self.problems: Tuple[str, ...] = tuple(problems)
        lines = "\n".join(f"  - {problem}" for problem in self.problems)
        super().__init__(f"Invalid runtime configuration ({len(self.problems)} problem(s)):\n{lines}")


# --------------------------------------------------------------------------- value types


def _parse_flag(value: Any) -> Any:
    """Booleans the code reads with ``in {"1", "true", "yes", "on"}``."""

    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError("must be one of true/false, 1/0, yes/no, on/off")


def _parse_exact_switch(value: Any) -> Any:
    """Booleans the code reads with ``.lower() == "true"`` (no strip)."""

    if isinstance(value, bool):
        return value
    text = str(value)
    if text.lower() == "true":
        return True
    if text.lower() == "false":
        return False
    raise ValueError(
        "must be exactly 'true' or 'false'; the trading code reads anything else (including '1', 'yes' "
        "or surrounding spaces) as false"
    )


def _parse_symbols(value: Any) -> Any:
    if isinstance(value, (tuple, list, frozenset, set)):
        return tuple(value)
    return tuple(item.strip().upper() for item in str(value).split(",") if item.strip())


_INT_RE = re.compile(r"^[+-]?[0-9]+$")


def _parse_strict_int(value: Any) -> Any:
    """Integers exactly as ``int(text.strip())`` in the trading code accepts them."""

    if isinstance(value, bool):
        raise ValueError("must be a whole number")
    if isinstance(value, int):
        return value
    text = str(value).strip()
    if not _INT_RE.fullmatch(text):
        raise ValueError("must be a whole number such as 5 (the trading code parses it with int(), so 5.0 crashes)")
    return int(text)


StrictInt = Annotated[int, BeforeValidator(_parse_strict_int)]
Flag = Annotated[bool, BeforeValidator(_parse_flag)]
Switch = Annotated[bool, BeforeValidator(_parse_exact_switch)]
Symbols = Annotated[Tuple[str, ...], BeforeValidator(_parse_symbols)]


def _num(alias: str, default: Any, **bounds: Any) -> Any:
    return Field(default, alias=alias, allow_inf_nan=False, **bounds)


def _field(alias: str, default: Any, **kwargs: Any) -> Any:
    return Field(default, alias=alias, **kwargs)


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)


# --------------------------------------------------------------------------- sections


class ExchangeConfig(_Section):
    enable_live_trading: Switch = _field("ENABLE_LIVE_TRADING", False)
    # Empty means "not set explicitly"; the exchange reader then defaults to mainnet.
    network: str = _field("HYPERLIQUID_NETWORK", "")
    account_address: str = _field("HL_ACCOUNT_ADDRESS", "")
    user_fills_address: str = _field("HL_USER_FILLS_ADDRESS", "")
    slippage: float = _num("HYPERLIQUID_SLIPPAGE", 0.01, ge=0.0, le=0.1)
    exchange_timeout_seconds: float = _num("HYPERLIQUID_EXCHANGE_TIMEOUT_SECONDS", 10.0, gt=0.0, le=120.0)
    allow_main_wallet_signer: Flag = _field("HL_ALLOW_MAIN_WALLET_SIGNER", False)
    trade_symbol: str = _field("TRADE_SYMBOL", "")

    @property
    def effective_network(self) -> str:
        return self.network or "mainnet"


class SigningKeyConfig(_Section):
    """Where the signing key would come from. The key itself is never loaded."""

    key_file: str = _field("HL_SECRET_KEY_FILE", "")
    require_key_file: Flag = _field("HL_REQUIRE_KEY_FILE", False)
    env_key_present: bool = False

    @property
    def source(self) -> str:
        if self.key_file:
            return "file"
        if self.env_key_present:
            return "env"
        return "none"


class LossLimitConfig(_Section):
    max_planned_loss_ratio: float = _num("MAX_PLANNED_LOSS_RATIO", 0.01, ge=0.0, le=0.5)
    max_planned_loss_usd: float = _num("MAX_PLANNED_LOSS_USD", 100.0, ge=0.0)
    local_risk_tolerance_usd: float = _num("LOCAL_RISK_TOLERANCE_USD", 1.0, ge=0.0)
    allow_unsafe_limits: Flag = _field("RISK_ALLOW_UNSAFE_LIMITS", False)


class RiskGuardConfig(_Section):
    """Mirrors ``market_agent.execution.risk_guard.RiskLimits`` (0 disables a cap)."""

    max_leverage: StrictInt = _num("RISK_MAX_LEVERAGE", 5, ge=0, le=50)
    max_position_notional_to_equity: float = _num("RISK_MAX_POSITION_NOTIONAL_TO_EQUITY", 3.0, ge=0.0, le=50.0)
    max_order_notional_usd: float = _num("RISK_MAX_ORDER_NOTIONAL_USD", 0.0, ge=0.0)
    max_position_notional_usd: float = _num("RISK_MAX_POSITION_NOTIONAL_USD", 0.0, ge=0.0)
    daily_loss_limit_ratio: float = _num("RISK_DAILY_LOSS_LIMIT_RATIO", 0.03, ge=0.0, le=1.0)
    max_drawdown_ratio: float = _num("RISK_MAX_DRAWDOWN_RATIO", 0.10, ge=0.0, le=1.0)
    max_risk_orders_per_minute: StrictInt = _num("RISK_MAX_RISK_ORDERS_PER_MINUTE", 6, ge=0, le=600)
    symbol_allowlist: Symbols = _field("RISK_SYMBOL_ALLOWLIST", ())
    halt_path: str = _field("TRADING_HALT_PATH", "runtime/trading_halt.json", min_length=1)
    state_path: str = _field("RISK_GUARD_STATE_PATH", "runtime/risk_guard_state.json", min_length=1)
    trading_halted: Flag = _field("TRADING_HALTED", False)
    flatten_on_stop_failure: Flag = _field("RISK_FLATTEN_ON_STOP_FAILURE", True)
    stop_placement_retry_delay_seconds: float = _num("RISK_STOP_PLACEMENT_RETRY_DELAY_SECONDS", 1.0, ge=0.0, le=60.0)
    trader_lock_dir: str = _field("TRADER_LOCK_DIR", "runtime/locks", min_length=1)


class RiskManagementConfig(_Section):
    """Take-profit, stop and trailing settings of the risk session."""

    tp1_r_multiple: float = _num("RISK_TP1_R_MULTIPLE", 1.0, ge=0.0, le=50.0)
    tp2_r_multiple: float = _num("RISK_TP2_R_MULTIPLE", 2.0, ge=0.0, le=50.0)
    tp1_close_fraction: float = _num("RISK_TP1_CLOSE_FRACTION", 0.30, ge=0.0, le=1.0)
    tp2_close_fraction: float = _num("RISK_TP2_CLOSE_FRACTION", 0.40, ge=0.0, le=1.0)
    post_tp1_stop_r_multiple: float = _num("RISK_POST_TP1_STOP_R_MULTIPLE", -0.40, ge=-1.0, le=50.0)
    post_tp2_locked_r_multiple: float = _num("RISK_POST_TP2_LOCKED_R_MULTIPLE", 1.0, ge=-1.0, le=50.0)
    trailing_timeframe: str = _field("RISK_TRAILING_TIMEFRAME", "15m")
    trailing_atr_period: StrictInt = _num("RISK_TRAILING_ATR_PERIOD", 14, ge=1, le=500)
    trailing_atr_lookback_bars: StrictInt = _num("RISK_TRAILING_ATR_LOOKBACK_BARS", 200, ge=1, le=5000)
    trailing_soft_atr_multiple: float = _num("RISK_TRAILING_SOFT_ATR_MULTIPLE", 2.5, ge=0.1, le=50.0)
    trailing_hard_atr_multiple: float = _num("RISK_TRAILING_HARD_ATR_MULTIPLE", 3.5, ge=0.1, le=50.0)
    soft_stop_enabled: Flag = _field("RISK_SOFT_STOP_ENABLED", True)
    soft_stop_confirm_timeframe: str = _field("RISK_SOFT_STOP_CONFIRM_TIMEFRAME", "1m")
    soft_stop_min_buffer_usd: float = _num("RISK_SOFT_STOP_MIN_BUFFER_USD", 0.05, ge=0.0)
    soft_stop_atr_multiple: float = _num("RISK_SOFT_STOP_ATR_MULTIPLE", 0.10, ge=0.0, le=50.0)
    soft_stop_r_multiple: float = _num("RISK_SOFT_STOP_R_MULTIPLE", 0.05, ge=0.0, le=50.0)
    cross_asset_soft_stop_enabled: Flag = _field("RISK_CROSS_ASSET_SOFT_STOP_ENABLED", False)
    cross_asset_soft_stop_symbol: str = _field("RISK_CROSS_ASSET_SOFT_STOP_SYMBOL", "SP500", min_length=1)
    cross_asset_soft_stop_poll_seconds: float = _num("RISK_CROSS_ASSET_SOFT_STOP_POLL_SECONDS", 10.0, ge=1.0, le=3600.0)
    cross_asset_soft_stop_cache_max_age_seconds: float = _num(
        "RISK_CROSS_ASSET_SOFT_STOP_CACHE_MAX_AGE_SECONDS", 30.0, ge=1.0, le=86400.0
    )
    cross_asset_soft_stop_start_pct: float = _num("RISK_CROSS_ASSET_SOFT_STOP_START_PCT", 0.04, ge=0.0, le=1.0)
    cross_asset_soft_stop_full_pct: float = _num("RISK_CROSS_ASSET_SOFT_STOP_FULL_PCT", 0.14, ge=0.0, le=1.0)
    cross_asset_soft_stop_max_buffer_r: float = _num("RISK_CROSS_ASSET_SOFT_STOP_MAX_BUFFER_R", 0.20, ge=0.0, le=10.0)
    cross_asset_soft_stop_release_pct: float = _num("RISK_CROSS_ASSET_SOFT_STOP_RELEASE_PCT", 0.05, ge=0.0, le=1.0)
    basis_chase_guard_enabled: Flag = _field("RISK_BASIS_CHASE_GUARD_ENABLED", True)
    basis_chase_first_entry_threshold_usd: float = _num("RISK_BASIS_CHASE_FIRST_ENTRY_THRESHOLD_USD", 1.5, ge=0.0)
    basis_chase_add_reverse_threshold_usd: float = _num("RISK_BASIS_CHASE_ADD_REVERSE_THRESHOLD_USD", 1.0, ge=0.0)
    basis_profit_lock_enabled: Flag = _field("RISK_BASIS_PROFIT_LOCK_ENABLED", True)
    basis_profit_lock_observe_threshold_usd: float = _num("RISK_BASIS_PROFIT_LOCK_OBSERVE_THRESHOLD_USD", 1.5, ge=0.0)
    basis_profit_lock_min_basis_usd: float = _num("RISK_BASIS_PROFIT_LOCK_MIN_BASIS_USD", 1.0, ge=0.0)
    basis_profit_lock_min_observation_seconds: float = _num(
        "RISK_BASIS_PROFIT_LOCK_MIN_OBSERVATION_SECONDS", 300.0, ge=1.0, le=86400.0
    )
    basis_profit_lock_slope_lookback_seconds: float = _num(
        "RISK_BASIS_PROFIT_LOCK_SLOPE_LOOKBACK_SECONDS", 180.0, ge=30.0, le=86400.0
    )
    basis_profit_lock_trigger_slope_usd_per_min: float = _num("RISK_BASIS_PROFIT_LOCK_TRIGGER_SLOPE_USD_PER_MIN", -0.01)
    basis_profit_lock_tail_buffer_r: float = _num("RISK_BASIS_PROFIT_LOCK_TAIL_BUFFER_R", 0.15, ge=0.0, le=10.0)
    time_decay_tp_enabled: Flag = _field("RISK_TIME_DECAY_TP_ENABLED", True)
    time_decay_tp_timeframe_seconds: float = _num("RISK_TIME_DECAY_TP_TIMEFRAME_SECONDS", 300.0, ge=1.0, le=86400.0)
    time_decay_normal_tp1_bars: float = _num("RISK_TIME_DECAY_NORMAL_TP1_BARS", 6.0, ge=1.0)
    time_decay_normal_tp1_mfe_r: float = _num("RISK_TIME_DECAY_NORMAL_TP1_MFE_R", 0.60, ge=0.0)
    time_decay_normal_tp1_current_r: float = _num("RISK_TIME_DECAY_NORMAL_TP1_CURRENT_R", 0.30, ge=0.0)
    time_decay_normal_tp2_bars: float = _num("RISK_TIME_DECAY_NORMAL_TP2_BARS", 6.0, ge=1.0)
    time_decay_normal_tp2_mfe_r: float = _num("RISK_TIME_DECAY_NORMAL_TP2_MFE_R", 1.50, ge=0.0)
    time_decay_normal_tp2_current_r: float = _num("RISK_TIME_DECAY_NORMAL_TP2_CURRENT_R", 1.00, ge=0.0)
    time_decay_low_tp1_bars: float = _num("RISK_TIME_DECAY_LOW_TP1_BARS", 18.0, ge=1.0)
    time_decay_low_tp1_mfe_r: float = _num("RISK_TIME_DECAY_LOW_TP1_MFE_R", 0.30, ge=0.0)
    time_decay_low_tp1_current_r: float = _num("RISK_TIME_DECAY_LOW_TP1_CURRENT_R", 0.15, ge=0.0)
    time_decay_low_tp2_bars: float = _num("RISK_TIME_DECAY_LOW_TP2_BARS", 18.0, ge=1.0)
    time_decay_low_tp2_mfe_r: float = _num("RISK_TIME_DECAY_LOW_TP2_MFE_R", 0.75, ge=0.0)
    time_decay_low_tp2_current_r: float = _num("RISK_TIME_DECAY_LOW_TP2_CURRENT_R", 0.50, ge=0.0)
    time_decay_tp2_tail_lock_buffer_r: float = _num("RISK_TIME_DECAY_TP2_TAIL_LOCK_BUFFER_R", 0.15, ge=0.0)
    tp1_no_follow_through_enabled: Flag = _field("RISK_TP1_NO_FOLLOW_THROUGH_ENABLED", True)
    tp1_no_follow_through_normal_close_fraction: float = _num(
        "RISK_TP1_NO_FOLLOW_THROUGH_NORMAL_CLOSE_FRACTION", 0.50, ge=0.0, le=1.0
    )
    tp1_no_follow_through_normal_soft_stop_r: float = _num("RISK_TP1_NO_FOLLOW_THROUGH_NORMAL_SOFT_STOP_R", 0.40, ge=0.0)
    tp2_no_continuation_enabled: Flag = _field("RISK_TP2_NO_CONTINUATION_ENABLED", True)
    tp2_no_continuation_normal_close_fraction: float = _num(
        "RISK_TP2_NO_CONTINUATION_NORMAL_CLOSE_FRACTION", 0.50, ge=0.0, le=1.0
    )
    tp2_no_continuation_normal_soft_stop_r: float = _num("RISK_TP2_NO_CONTINUATION_NORMAL_SOFT_STOP_R", 0.25, ge=0.0)
    risk_session_state_enabled: Flag = _field("RISK_SESSION_STATE_ENABLED", True)
    risk_session_state_path: str = _field("RISK_SESSION_STATE_PATH", "runtime/risk_session_state.json", min_length=1)
    risk_session_restore_fill_lookback_seconds: float = _num(
        "RISK_SESSION_RESTORE_FILL_LOOKBACK_SECONDS", 21600.0, ge=1.0, le=30 * 86400.0
    )
    risk_session_mark_price_audit_interval_seconds: float = _num(
        "RISK_SESSION_MARK_PRICE_AUDIT_INTERVAL_SECONDS", 3.0, ge=0.0, le=3600.0
    )


class ModelConfig(_Section):
    api_key_present: bool = False
    # LLM_PROVIDER / LIVE_LLM_PROVIDER: openai (default) or anthropic; "" when the value is invalid.
    llm_provider: str = "openai"
    active_model: str = _field("OPENAI_ACTIVE_MODEL", "gpt-5.4")
    passive_model: str = _field("OPENAI_PASSIVE_MODEL", "gpt-5.4")
    active_request_timeout_seconds: float = _num("OPENAI_ACTIVE_REQUEST_TIMEOUT_SECONDS", 180.0, ge=1.0, le=900.0)
    passive_request_timeout_seconds: float = _num("OPENAI_PASSIVE_REQUEST_TIMEOUT_SECONDS", 60.0, ge=1.0, le=900.0)
    max_attempts: StrictInt = _num("OPENAI_MAX_ATTEMPTS", 3, ge=1, le=10)
    retry_delay_seconds: float = _num("OPENAI_RETRY_DELAY_SECONDS", 2.0, ge=0.0, le=120.0)


class LoopConfig(_Section):
    """Loop timing of ``UnifiedMarketAgent.__init__``."""

    main_loop_sleep_seconds: float = _num("MAIN_LOOP_SLEEP_SECONDS", 1.0, gt=0.0, le=60.0)
    main_loop_exception_sleep_seconds: float = _num("MAIN_LOOP_EXCEPTION_SLEEP_SECONDS", 5.0, ge=0.5, le=600.0)
    hyperliquid_transient_error_sleep_seconds: float = _num(
        "HYPERLIQUID_TRANSIENT_ERROR_SLEEP_SECONDS", 30.0, ge=0.0, le=3600.0
    )
    playbook_poll_seconds: float = _num("PLAYBOOK_POLL_SECONDS", 5.0, gt=0.0, le=3600.0)
    risk_poll_seconds: float = _num("RISK_POLL_SECONDS", 2.0, gt=0.0, le=60.0)
    price_history_seconds: StrictInt = _num("PRICE_HISTORY_SECONDS", 1800, ge=60, le=7 * 86400)
    position_size_change_tol: float = _num("POSITION_SIZE_CHANGE_TOL", 1e-8, ge=0.0, le=1.0)
    active_query_interval_seconds: float = _num("ACTIVE_QUERY_INTERVAL_SECONDS", 180.0, ge=1.0, le=86400.0)
    # None means "twice the active interval", as in the trading code.
    active_management_query_interval_seconds: Optional[float] = _num(
        "ACTIVE_MANAGEMENT_QUERY_INTERVAL_SECONDS", None, ge=1.0, le=86400.0
    )
    fast_replan_delay_seconds: float = _num("FAST_REPLAN_DELAY_SECONDS", 2.0, ge=0.0, le=3600.0)
    enable_playbook_monitor: Switch = _field("ENABLE_PLAYBOOK_MONITOR", True)
    enable_active_query: Switch = _field("ENABLE_ACTIVE_QUERY", True)
    enable_active_playbook: Switch = _field("ENABLE_ACTIVE_PLAYBOOK", True)
    enable_active_auto_requery: Switch = _field("ENABLE_ACTIVE_AUTO_REQUERY", True)
    enable_passive_event_query: Switch = _field("ENABLE_PASSIVE_EVENT_QUERY", False)
    requery_on_playbook_end: Switch = _field("REQUERY_ON_PLAYBOOK_END", True)
    recent_event_window_hours: float = _num("RECENT_EVENT_WINDOW_HOURS", 72.0, ge=0.0, le=24.0 * 365)
    recent_event_max_items: StrictInt = _num("RECENT_EVENT_MAX_ITEMS", 20, ge=0, le=10000)
    passive_max_published_age_on_seen_hours: float = _num("PASSIVE_MAX_PUBLISHED_AGE_ON_SEEN_HOURS", 0.05, ge=0.0)
    user_fills_websocket_enabled: Switch = _field("ENABLE_HYPERLIQUID_USER_FILLS_WEBSOCKET", True)
    user_fills_reconcile_grace_seconds: float = _num("HYPERLIQUID_USER_FILLS_RECONCILE_GRACE_SECONDS", 3.0, ge=0.1, le=600.0)
    user_fills_reconnect_retry_seconds: float = _num("HYPERLIQUID_USER_FILLS_RECONNECT_RETRY_SECONDS", 10.0, ge=0.0, le=3600.0)
    user_fills_backfill_poll_seconds: float = _num("HYPERLIQUID_USER_FILLS_BACKFILL_POLL_SECONDS", 5.0, ge=0.0, le=3600.0)
    user_fills_backfill_lookback_seconds: float = _num(
        "HYPERLIQUID_USER_FILLS_BACKFILL_LOOKBACK_SECONDS", 120.0, ge=0.0, le=86400.0
    )
    events_path: str = _field("EVENTS_JSONL_PATH", "data/free_sources_watch/events.jsonl", min_length=1)
    start_from: str = _field("START_FROM", "end")

    @property
    def effective_active_management_query_interval_seconds(self) -> float:
        if self.active_management_query_interval_seconds is not None:
            return self.active_management_query_interval_seconds
        return self.active_query_interval_seconds * 2.0


class RuntimeConfig(_Section):
    exchange: ExchangeConfig
    signing_key: SigningKeyConfig
    loss_limits: LossLimitConfig
    risk_guard: RiskGuardConfig
    risk_management: RiskManagementConfig
    model: ModelConfig
    loop: LoopConfig

    @property
    def live(self) -> bool:
        return self.exchange.enable_live_trading

    def summary(self) -> Dict[str, Any]:
        """A log-safe view: no secrets, no key material, addresses shortened."""

        address = self.exchange.account_address
        return {
            "live_trading": self.live,
            "network": self.exchange.effective_network,
            "network_explicit": bool(self.exchange.network),
            "account": f"{address[:6]}...{address[-4:]}" if len(address) >= 10 else "",
            "signing_key_source": self.signing_key.source,
            "slippage": self.exchange.slippage,
            "max_planned_loss_ratio": self.loss_limits.max_planned_loss_ratio,
            "max_planned_loss_usd": self.loss_limits.max_planned_loss_usd,
            "allow_unsafe_limits": self.loss_limits.allow_unsafe_limits,
            "risk_max_leverage": self.risk_guard.max_leverage,
            "risk_daily_loss_limit_ratio": self.risk_guard.daily_loss_limit_ratio,
            "risk_max_drawdown_ratio": self.risk_guard.max_drawdown_ratio,
            "trading_halted_env": self.risk_guard.trading_halted,
            "halt_path": self.risk_guard.halt_path,
            "active_model": self.model.active_model,
            "passive_model": self.model.passive_model,
        }


# --------------------------------------------------------------------------- reading the environment

# Legacy names the trading code falls back to, in order, when the primary is unset.
FALLBACKS: Dict[str, Tuple[str, ...]] = {
    "MAX_PLANNED_LOSS_RATIO": ("MAX_PLANNED_LOSS_FRACTION",),
    "MAX_PLANNED_LOSS_USD": ("MAX_TRADE_LOSS_USD", "PLANNED_MAX_LOSS_USD"),
    "ACTIVE_QUERY_INTERVAL_SECONDS": ("LLM_QUERY_INTERVAL_SECONDS",),
    "OPENAI_ACTIVE_REQUEST_TIMEOUT_SECONDS": ("OPENAI_REQUEST_TIMEOUT_SECONDS",),
    "OPENAI_PASSIVE_REQUEST_TIMEOUT_SECONDS": ("OPENAI_REQUEST_TIMEOUT_SECONDS",),
    "RISK_SOFT_STOP_MIN_BUFFER_USD": ("RISK_EXCHANGE_HARD_STOP_MIN_BUFFER_USD",),
    "RISK_SOFT_STOP_ATR_MULTIPLE": ("RISK_EXCHANGE_HARD_STOP_ATR_MULTIPLE",),
    "RISK_SOFT_STOP_R_MULTIPLE": ("RISK_EXCHANGE_HARD_STOP_R_MULTIPLE",),
    "EVENTS_JSONL_PATH": ("WATCH_EVENTS_PATH",),
    "TRADE_SYMBOL": ("TRADE_SYMBOLS",),
}

# Read exactly as given: the code compares them with ``.lower() == "true"`` and no strip.
_UNSTRIPPED = {
    "ENABLE_LIVE_TRADING",
    "ENABLE_PLAYBOOK_MONITOR",
    "ENABLE_ACTIVE_QUERY",
    "ENABLE_ACTIVE_PLAYBOOK",
    "ENABLE_ACTIVE_AUTO_REQUERY",
    "ENABLE_PASSIVE_EVENT_QUERY",
    "REQUERY_ON_PLAYBOOK_END",
    "ENABLE_HYPERLIQUID_USER_FILLS_WEBSOCKET",
}


def _lookup(source: Mapping[str, str], name: str) -> Tuple[Optional[str], str]:
    """Return (value, variable it came from); blank counts as unset."""

    for candidate in (name,) + FALLBACKS.get(name, ()):
        raw = source.get(candidate)
        if raw is None or not str(raw).strip():
            continue
        return (str(raw) if candidate in _UNSTRIPPED else str(raw).strip()), candidate
    return None, name


def _blank_numeric(source: Mapping[str, str], name: str) -> Optional[str]:
    """The variable that ``os.getenv`` would return blank for, if any.

    The trading code reads numbers as ``float(os.getenv(NAME, os.getenv(LEGACY, default)))``:
    the first candidate that is *set* wins, even when it is blank.
    """

    for candidate in (name,) + FALLBACKS.get(name, ()):
        raw = source.get(candidate)
        if raw is None:
            continue
        return candidate if not str(raw).strip() else None
    return None


def _is_numeric_field(annotation: Any) -> bool:
    if annotation in (int, float):
        return True
    return annotation == Optional[float]


def _collect(
    model: Type[_Section],
    source: Mapping[str, str],
    problems: List[str],
    extra: Optional[Dict[str, Any]] = None,
) -> Optional[_Section]:
    raw: Dict[str, Any] = {}
    origin: Dict[str, str] = {}
    blank_found = False
    for field_name, info in model.model_fields.items():
        alias = info.alias
        if not alias:
            continue
        if _is_numeric_field(info.annotation):
            blank = _blank_numeric(source, alias)
            if blank is not None:
                label = alias if blank == alias else f"{alias} (from {blank})"
                problems.append(f"{label}: is set but blank; unset it or give a number (the trading code crashes on '')")
                blank_found = True
                continue
        value, came_from = _lookup(source, alias)
        if value is None:
            continue
        raw[alias] = value
        origin[alias] = came_from
    raw.update(extra or {})
    try:
        validated = model.model_validate(raw)
        return None if blank_found else validated
    except ValidationError as exc:
        for error in exc.errors():
            alias = str(error["loc"][0]) if error.get("loc") else model.__name__
            came_from = origin.get(alias, alias)
            label = alias if came_from == alias else f"{alias} (from {came_from})"
            message = str(error.get("msg", "invalid value")).removeprefix("Value error, ")
            if came_from in _DO_NOT_ECHO or alias in _DO_NOT_ECHO:
                problems.append(f"{label}: {message}")
            else:
                shown = str(error.get("input", ""))
                shown = shown if len(shown) <= 60 else shown[:57] + "..."
                problems.append(f"{label}: {message} (got {shown!r})")
        return None


# --------------------------------------------------------------------------- cross-field checks


def _check_address(name: str, value: str, problems: List[str], *, required: bool) -> None:
    if not value:
        if required:
            problems.append(f"{name}: is required (0x followed by 40 hex characters)")
        return
    if PRIVATE_KEY_RE.match(value):
        problems.append(f"{name}: looks like a private key, not an address; remove it from the environment now")
        return
    if not ADDRESS_RE.match(value):
        problems.append(f"{name}: must be 0x followed by 40 hex characters (got {len(value)} characters)")


def _check_exchange(source: Mapping[str, str], live: bool, problems: List[str]) -> None:
    """Runs on the raw strings, so it still reports when another exchange field failed to parse."""

    network = _lookup(source, "HYPERLIQUID_NETWORK")[0] or ""
    if network and network.lower() not in VALID_NETWORKS:
        problems.append(f"HYPERLIQUID_NETWORK: must be mainnet or testnet (got {network!r})")
    elif network and network != network.lower():
        problems.append(f"HYPERLIQUID_NETWORK: use lower case ({network.lower()!r})")
    if live and not network:
        problems.append("HYPERLIQUID_NETWORK: must be set explicitly to mainnet or testnet when ENABLE_LIVE_TRADING=true")
    _check_address("HL_ACCOUNT_ADDRESS", _lookup(source, "HL_ACCOUNT_ADDRESS")[0] or "", problems, required=True)
    _check_address("HL_USER_FILLS_ADDRESS", _lookup(source, "HL_USER_FILLS_ADDRESS")[0] or "", problems, required=False)


def _check_key_file(path_text: str, problems: List[str], env: Optional[Mapping[str, str]] = None) -> None:
    """The checks ``key_custody.load_signing_key`` makes, without reading the file."""

    path = Path(path_text).expanduser()
    try:
        info = path.stat()
    except FileNotFoundError:
        problems.append(f"HL_SECRET_KEY_FILE: {path} does not exist")
        return
    except OSError as exc:
        problems.append(f"HL_SECRET_KEY_FILE: {path} cannot be inspected ({exc.strerror or exc})")
        return
    if not stat.S_ISREG(info.st_mode):
        problems.append(f"HL_SECRET_KEY_FILE: {path} is not a regular file")
        return
    from market_agent.execution.key_custody import key_file_permission_problems

    for problem in key_file_permission_problems(path, info, env):
        problems.append(f"HL_SECRET_KEY_FILE: {problem}")
    if info.st_size == 0:
        problems.append(f"HL_SECRET_KEY_FILE: {path} is empty")
    if not os.access(path, os.R_OK):
        problems.append(f"HL_SECRET_KEY_FILE: {path} is not readable by the trader")


def _check_signing_key(
    cfg: SigningKeyConfig,
    live: bool,
    check_filesystem: bool,
    problems: List[str],
    env: Optional[Mapping[str, str]] = None,
) -> None:
    if cfg.key_file and cfg.env_key_present:
        problems.append("HL_SECRET_KEY / HL_SECRET_KEY_FILE: set only one; remove HL_SECRET_KEY from the environment")
    if not live:
        return
    if str((env or {}).get("HL_SIGNER", "") or "").strip().lower() == "remote":
        # SAFE-03: the signer daemon holds the key; this process must not.
        if cfg.env_key_present:
            problems.append("HL_SECRET_KEY: must not be set when HL_SIGNER=remote (the signer daemon holds the key)")
        return
    if not cfg.key_file and not cfg.env_key_present:
        problems.append("HL_SECRET_KEY_FILE: a signing key file is required when ENABLE_LIVE_TRADING=true")
    elif not cfg.key_file and cfg.require_key_file:
        problems.append("HL_SECRET_KEY_FILE: HL_REQUIRE_KEY_FILE=true forbids HL_SECRET_KEY; point HL_SECRET_KEY_FILE at a key file")
    if cfg.key_file and check_filesystem:
        _check_key_file(cfg.key_file, problems, env)


def _label(source: Mapping[str, str], name: str) -> str:
    came_from = _lookup(source, name)[1]
    return name if came_from == name else f"{name} (from {came_from})"


def _check_loss_limits(
    loss: LossLimitConfig, guard: Optional[RiskGuardConfig], live: bool, source: Mapping[str, str], problems: List[str]
) -> None:
    ratio_label = _label(source, "MAX_PLANNED_LOSS_RATIO")
    unsafe_ok = loss.allow_unsafe_limits
    hint = "; set RISK_ALLOW_UNSAFE_LIMITS=true to accept this explicitly"
    if loss.max_planned_loss_ratio > SOFT_MAX_PLANNED_LOSS_RATIO and not unsafe_ok:
        problems.append(
            f"{ratio_label}: {loss.max_planned_loss_ratio} risks more than "
            f"{SOFT_MAX_PLANNED_LOSS_RATIO:.0%} of equity per trade{hint}"
        )
    if live and loss.max_planned_loss_ratio == 0.0 and loss.max_planned_loss_usd == 0.0:
        problems.append("MAX_PLANNED_LOSS_RATIO / MAX_PLANNED_LOSS_USD: both are 0, so live trades have no planned-loss cap")
    if guard is None:
        return
    if guard.max_leverage > SOFT_MAX_LEVERAGE and not unsafe_ok:
        problems.append(f"RISK_MAX_LEVERAGE: {guard.max_leverage} is above {SOFT_MAX_LEVERAGE}{hint}")
    if guard.daily_loss_limit_ratio > SOFT_MAX_DAILY_LOSS_LIMIT_RATIO and not unsafe_ok:
        problems.append(
            f"RISK_DAILY_LOSS_LIMIT_RATIO: {guard.daily_loss_limit_ratio} is above {SOFT_MAX_DAILY_LOSS_LIMIT_RATIO}{hint}"
        )
    if guard.max_drawdown_ratio > SOFT_MAX_DRAWDOWN_RATIO and not unsafe_ok:
        problems.append(f"RISK_MAX_DRAWDOWN_RATIO: {guard.max_drawdown_ratio} is above {SOFT_MAX_DRAWDOWN_RATIO}{hint}")
    if live and not unsafe_ok:
        for name, value in (
            ("RISK_MAX_LEVERAGE", guard.max_leverage),
            ("RISK_DAILY_LOSS_LIMIT_RATIO", guard.daily_loss_limit_ratio),
            ("RISK_MAX_DRAWDOWN_RATIO", guard.max_drawdown_ratio),
            ("RISK_MAX_RISK_ORDERS_PER_MINUTE", guard.max_risk_orders_per_minute),
        ):
            if value == 0:
                problems.append(f"{name}: 0 disables this cap, which is not allowed while live{hint}")
        if guard.max_position_notional_to_equity == 0 and guard.max_position_notional_usd == 0:
            problems.append(
                "RISK_MAX_POSITION_NOTIONAL_TO_EQUITY / RISK_MAX_POSITION_NOTIONAL_USD: both are 0, so position size "
                f"is uncapped while live{hint}"
            )


def _check_risk_management(cfg: RiskManagementConfig, problems: List[str]) -> None:
    if cfg.tp2_r_multiple < cfg.tp1_r_multiple:
        problems.append(f"RISK_TP2_R_MULTIPLE: {cfg.tp2_r_multiple} is below RISK_TP1_R_MULTIPLE {cfg.tp1_r_multiple}")
    if cfg.tp1_close_fraction + cfg.tp2_close_fraction > 1.0 + 1e-9:
        problems.append(
            f"RISK_TP1_CLOSE_FRACTION + RISK_TP2_CLOSE_FRACTION: {cfg.tp1_close_fraction + cfg.tp2_close_fraction:.2f} "
            "closes more than the whole position"
        )
    if cfg.post_tp1_stop_r_multiple >= cfg.tp1_r_multiple and cfg.tp1_r_multiple > 0:
        problems.append(
            f"RISK_POST_TP1_STOP_R_MULTIPLE: {cfg.post_tp1_stop_r_multiple} is at or above the TP1 level "
            f"{cfg.tp1_r_multiple}, so the stop would sit above the price that triggered it"
        )
    if cfg.trailing_hard_atr_multiple < cfg.trailing_soft_atr_multiple:
        problems.append(
            f"RISK_TRAILING_HARD_ATR_MULTIPLE: {cfg.trailing_hard_atr_multiple} is below "
            f"RISK_TRAILING_SOFT_ATR_MULTIPLE {cfg.trailing_soft_atr_multiple}"
        )
    if cfg.trailing_atr_lookback_bars < cfg.trailing_atr_period + 10:
        problems.append(
            f"RISK_TRAILING_ATR_LOOKBACK_BARS: {cfg.trailing_atr_lookback_bars} must be at least "
            f"RISK_TRAILING_ATR_PERIOD + 10 ({cfg.trailing_atr_period + 10})"
        )
    for name, value in (
        ("RISK_TRAILING_TIMEFRAME", cfg.trailing_timeframe),
        ("RISK_SOFT_STOP_CONFIRM_TIMEFRAME", cfg.soft_stop_confirm_timeframe),
    ):
        if value.lower() not in VALID_TIMEFRAMES:
            problems.append(f"{name}: must be one of {', '.join(VALID_TIMEFRAMES)} (got {value!r})")
    if cfg.cross_asset_soft_stop_full_pct <= cfg.cross_asset_soft_stop_start_pct:
        problems.append(
            f"RISK_CROSS_ASSET_SOFT_STOP_FULL_PCT: {cfg.cross_asset_soft_stop_full_pct} must be above "
            f"RISK_CROSS_ASSET_SOFT_STOP_START_PCT {cfg.cross_asset_soft_stop_start_pct}"
        )
    if cfg.cross_asset_soft_stop_cache_max_age_seconds < cfg.cross_asset_soft_stop_poll_seconds:
        problems.append(
            "RISK_CROSS_ASSET_SOFT_STOP_CACHE_MAX_AGE_SECONDS: must be at least RISK_CROSS_ASSET_SOFT_STOP_POLL_SECONDS"
        )


def _check_model(cfg: ModelConfig, problems: List[str]) -> None:
    if not cfg.llm_provider:
        problems.append("LLM_PROVIDER / LIVE_LLM_PROVIDER: must be openai or anthropic")
    elif cfg.llm_provider == "anthropic":
        if not cfg.api_key_present:
            problems.append("ANTHROPIC_API_KEY: is required with LLM provider anthropic (or ANTHROPIC_AUTH_TOKEN, "
                            "ANTHROPIC_PROFILE, workload identity federation); the trader's model engine refuses to "
                            "start without it in strict mode")
    elif not cfg.api_key_present:
        problems.append("OPENAI_API_KEY: is required (the trader's model engine refuses to start without it)")
    for name, value in (("OPENAI_ACTIVE_MODEL", cfg.active_model), ("OPENAI_PASSIVE_MODEL", cfg.passive_model)):
        if not MODEL_NAME_RE.match(value):
            problems.append(f"{name}: is not a valid model name (got {value!r})")


def _check_loop(cfg: LoopConfig, problems: List[str]) -> None:
    if cfg.start_from.lower() not in {"end", "start", "beginning"}:
        problems.append(f"START_FROM: must be end or start (got {cfg.start_from!r})")
    if cfg.hyperliquid_transient_error_sleep_seconds < cfg.main_loop_exception_sleep_seconds:
        problems.append(
            "HYPERLIQUID_TRANSIENT_ERROR_SLEEP_SECONDS: must be at least MAIN_LOOP_EXCEPTION_SLEEP_SECONDS "
            "(the trader raises it to that value silently)"
        )


def _nearest_existing(path: Path) -> Path:
    current = path
    while not current.exists() and current != current.parent:
        current = current.parent
    return current


def _check_writable_location(name: str, path_text: str, *, is_dir: bool, problems: List[str]) -> None:
    path = Path(path_text).expanduser()
    if path.exists():
        if is_dir and not path.is_dir():
            problems.append(f"{name}: {path} exists and is not a directory")
            return
        if not is_dir and path.is_dir():
            problems.append(f"{name}: {path} is a directory, expected a file path")
            return
        if not os.access(path, os.W_OK):
            problems.append(f"{name}: {path} is not writable by the trader")
        return
    anchor = _nearest_existing(path.parent if not is_dir else path)
    if not anchor.is_dir():
        problems.append(f"{name}: {anchor} is not a directory, so {path} cannot be created")
    elif not os.access(anchor, os.W_OK | os.X_OK):
        problems.append(f"{name}: cannot create {path}; {anchor} is not writable by the trader")


def _check_paths(guard: RiskGuardConfig, mgmt: Optional[RiskManagementConfig], check_filesystem: bool, problems: List[str]) -> None:
    files = {"TRADING_HALT_PATH": guard.halt_path, "RISK_GUARD_STATE_PATH": guard.state_path}
    if mgmt is not None:
        files["RISK_SESSION_STATE_PATH"] = mgmt.risk_session_state_path
    seen: Dict[str, str] = {}
    for name, value in files.items():
        resolved = str(Path(value).expanduser().resolve())
        if resolved in seen:
            problems.append(f"{name}: is the same file as {seen[resolved]} ({value})")
        seen.setdefault(resolved, name)
    if not check_filesystem:
        return
    for name, value in files.items():
        _check_writable_location(name, value, is_dir=False, problems=problems)
    _check_writable_location("TRADER_LOCK_DIR", guard.trader_lock_dir, is_dir=True, problems=problems)


# --------------------------------------------------------------------------- entry point


def validate_live_runtime_config(
    env: Optional[Mapping[str, str]] = None,
    *,
    check_filesystem: bool = True,
) -> RuntimeConfig:
    """Validate the trader's safety-critical settings and return them typed.

    ``env`` defaults to ``os.environ``. ``check_filesystem=False`` skips the
    key-file and state-path checks (for tests and for validating a config file
    on a machine other than the one that will run the trader).

    Raises ``RuntimeConfigError`` listing every problem found.
    """

    source: Mapping[str, str] = os.environ if env is None else env
    problems: List[str] = []

    exchange = _collect(ExchangeConfig, source, problems)
    key = _collect(
        SigningKeyConfig,
        source,
        problems,
        extra={"env_key_present": bool(str(source.get("HL_SECRET_KEY", "") or "").strip())},
    )
    loss = _collect(LossLimitConfig, source, problems)
    guard = _collect(RiskGuardConfig, source, problems)
    mgmt = _collect(RiskManagementConfig, source, problems)
    from market_agent.llm_provider import LLMProviderConfigError, provider_credentials_present, provider_for

    try:
        llm_provider = provider_for("live", source)
    except LLMProviderConfigError:
        llm_provider = ""
    model = _collect(
        ModelConfig,
        source,
        problems,
        extra={"api_key_present": provider_credentials_present(llm_provider or "openai", source),
               "llm_provider": llm_provider},
    )
    loop = _collect(LoopConfig, source, problems)

    # If ENABLE_LIVE_TRADING itself is malformed, assume live so every live-only
    # check still runs: an ambiguous master switch must not hide other problems.
    live = exchange.enable_live_trading if isinstance(exchange, ExchangeConfig) else True

    _check_exchange(source, live, problems)
    if isinstance(key, SigningKeyConfig):
        _check_signing_key(key, live, check_filesystem, problems, source)
    if isinstance(loss, LossLimitConfig):
        _check_loss_limits(loss, guard if isinstance(guard, RiskGuardConfig) else None, live, source, problems)
    if isinstance(guard, RiskGuardConfig):
        _check_paths(guard, mgmt if isinstance(mgmt, RiskManagementConfig) else None, check_filesystem, problems)
    if isinstance(mgmt, RiskManagementConfig):
        _check_risk_management(mgmt, problems)
    if isinstance(model, ModelConfig):
        _check_model(model, problems)
    if isinstance(loop, LoopConfig):
        _check_loop(loop, problems)

    if problems:
        raise RuntimeConfigError(problems)
    return RuntimeConfig(
        exchange=exchange,
        signing_key=key,
        loss_limits=loss,
        risk_guard=guard,
        risk_management=mgmt,
        model=model,
        loop=loop,
    )
