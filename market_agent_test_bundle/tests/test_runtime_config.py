from __future__ import annotations

import builtins
import importlib.util
import math
import os
import stat
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from market_agent.runtime_config import (  # noqa: E402
    RuntimeConfig,
    RuntimeConfigError,
    validate_live_runtime_config,
)

ADDRESS = "0x" + "ab" * 20
PRIVATE_KEY_LIKE = "0x" + "cd" * 32


def base_env(**overrides: str) -> dict:
    env = {"HL_ACCOUNT_ADDRESS": ADDRESS, "OPENAI_API_KEY": "sk-test"}
    env.update(overrides)
    return env


def live_env(tmp_path: Path, **overrides: str) -> dict:
    key_file = tmp_path / "hl.key"
    if not key_file.exists():
        key_file.write_text("0x" + "11" * 32, encoding="utf-8")
        key_file.chmod(0o600)
    env = base_env(
        ENABLE_LIVE_TRADING="true",
        HYPERLIQUID_NETWORK="testnet",
        HL_SECRET_KEY_FILE=str(key_file),
        TRADING_HALT_PATH=str(tmp_path / "runtime" / "halt.json"),
        RISK_GUARD_STATE_PATH=str(tmp_path / "runtime" / "guard.json"),
        RISK_SESSION_STATE_PATH=str(tmp_path / "runtime" / "session.json"),
        TRADER_LOCK_DIR=str(tmp_path / "runtime" / "locks"),
    )
    env.update(overrides)
    return env


def problems_of(env: dict, **kwargs) -> tuple:
    with pytest.raises(RuntimeConfigError) as excinfo:
        validate_live_runtime_config(env, **kwargs)
    return excinfo.value.problems


def has_problem(problems: tuple, *fragments: str) -> bool:
    return any(all(fragment in problem for fragment in fragments) for problem in problems)


# --------------------------------------------------------------------------- defaults and types


def test_defaults_match_trading_code_and_are_typed():
    config = validate_live_runtime_config(base_env(), check_filesystem=False)
    assert isinstance(config, RuntimeConfig)
    assert config.live is False
    assert config.exchange.effective_network == "mainnet"
    assert config.exchange.network == ""
    assert config.exchange.slippage == pytest.approx(0.01)
    assert config.loss_limits.max_planned_loss_ratio == pytest.approx(0.01)
    assert config.loss_limits.max_planned_loss_usd == pytest.approx(100.0)
    assert config.risk_guard.max_leverage == 5
    assert isinstance(config.risk_guard.max_leverage, int)
    assert config.risk_guard.daily_loss_limit_ratio == pytest.approx(0.03)
    assert config.risk_guard.halt_path == "runtime/trading_halt.json"
    assert config.risk_guard.state_path == "runtime/risk_guard_state.json"
    assert config.risk_guard.flatten_on_stop_failure is True
    assert config.risk_management.tp1_close_fraction == pytest.approx(0.30)
    assert config.risk_management.trailing_timeframe == "15m"
    assert config.model.active_model == "gpt-5.4"
    assert config.model.active_request_timeout_seconds == pytest.approx(180.0)
    assert config.model.passive_request_timeout_seconds == pytest.approx(60.0)
    assert config.model.max_attempts == 3
    assert config.loop.main_loop_sleep_seconds == pytest.approx(1.0)
    assert config.loop.risk_poll_seconds == pytest.approx(2.0)
    assert config.loop.effective_active_management_query_interval_seconds == pytest.approx(360.0)


def test_values_are_parsed_from_strings():
    config = validate_live_runtime_config(
        base_env(
            HYPERLIQUID_SLIPPAGE="0.02",
            RISK_MAX_LEVERAGE="3",
            RISK_SYMBOL_ALLOWLIST="btc-usdc, xyz:GOLD ,",
            RISK_SOFT_STOP_ENABLED="off",
            ACTIVE_QUERY_INTERVAL_SECONDS="60",
            ACTIVE_MANAGEMENT_QUERY_INTERVAL_SECONDS="90",
            OPENAI_ACTIVE_MODEL="gpt-5.4-mini",
        ),
        check_filesystem=False,
    )
    assert config.exchange.slippage == pytest.approx(0.02)
    assert config.risk_guard.max_leverage == 3
    assert config.risk_guard.symbol_allowlist == ("BTC-USDC", "XYZ:GOLD")
    assert config.risk_management.soft_stop_enabled is False
    assert config.loop.effective_active_management_query_interval_seconds == pytest.approx(90.0)
    assert config.model.active_model == "gpt-5.4-mini"


def test_blank_numeric_values_are_rejected():
    # Set-but-blank numbers used to take the default here, but the trading code
    # calls float(os.getenv(...)) and crashes on "" (review finding 3).
    with pytest.raises(RuntimeConfigError) as excinfo:
        validate_live_runtime_config(
            base_env(HYPERLIQUID_SLIPPAGE="  ", RISK_MAX_LEVERAGE="", MAIN_LOOP_SLEEP_SECONDS=" "),
            check_filesystem=False,
        )
    message = str(excinfo.value)
    for name in ("HYPERLIQUID_SLIPPAGE", "RISK_MAX_LEVERAGE", "MAIN_LOOP_SLEEP_SECONDS"):
        assert f"{name}: is set but blank" in message


def test_config_is_frozen():
    config = validate_live_runtime_config(base_env(), check_filesystem=False)
    with pytest.raises(Exception):
        config.exchange.slippage = 0.5  # type: ignore[misc]


def test_reads_os_environ_by_default(monkeypatch):
    for name in list(os.environ):
        if name.startswith(("RISK_", "HYPERLIQUID_", "HL_", "OPENAI_", "ENABLE_", "MAX_PLANNED")):
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HL_ACCOUNT_ADDRESS", ADDRESS)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("HYPERLIQUID_SLIPPAGE", "0.03")
    config = validate_live_runtime_config(check_filesystem=False)
    assert config.exchange.slippage == pytest.approx(0.03)


# --------------------------------------------------------------------------- legacy fallbacks


def test_legacy_loss_names_are_honoured_in_order():
    config = validate_live_runtime_config(
        base_env(MAX_PLANNED_LOSS_FRACTION="0.02", MAX_TRADE_LOSS_USD="50", PLANNED_MAX_LOSS_USD="70"),
        check_filesystem=False,
    )
    assert config.loss_limits.max_planned_loss_ratio == pytest.approx(0.02)
    assert config.loss_limits.max_planned_loss_usd == pytest.approx(50.0)

    config = validate_live_runtime_config(base_env(PLANNED_MAX_LOSS_USD="70"), check_filesystem=False)
    assert config.loss_limits.max_planned_loss_usd == pytest.approx(70.0)

    config = validate_live_runtime_config(
        base_env(MAX_PLANNED_LOSS_RATIO="0.005", MAX_PLANNED_LOSS_FRACTION="0.04"), check_filesystem=False
    )
    assert config.loss_limits.max_planned_loss_ratio == pytest.approx(0.005)


def test_problem_names_the_legacy_variable_it_came_from():
    problems = problems_of(base_env(MAX_PLANNED_LOSS_FRACTION="abc"), check_filesystem=False)
    assert has_problem(problems, "MAX_PLANNED_LOSS_RATIO (from MAX_PLANNED_LOSS_FRACTION)")


def test_timeout_and_soft_stop_fallbacks():
    config = validate_live_runtime_config(
        base_env(OPENAI_REQUEST_TIMEOUT_SECONDS="45", RISK_EXCHANGE_HARD_STOP_ATR_MULTIPLE="0.2"),
        check_filesystem=False,
    )
    assert config.model.active_request_timeout_seconds == pytest.approx(45.0)
    assert config.model.passive_request_timeout_seconds == pytest.approx(45.0)
    assert config.risk_management.soft_stop_atr_multiple == pytest.approx(0.2)


# --------------------------------------------------------------------------- master switch and network


@pytest.mark.parametrize("value", ["1", "yes", "on", " true", "true ", "enabled", "TRUE1"])
def test_ambiguous_live_switch_is_rejected(value):
    problems = problems_of(base_env(ENABLE_LIVE_TRADING=value), check_filesystem=False)
    assert has_problem(problems, "ENABLE_LIVE_TRADING", "exactly 'true' or 'false'")


@pytest.mark.parametrize("value,expected", [("true", True), ("True", True), ("FALSE", False), ("false", False)])
def test_live_switch_matches_executor_semantics(tmp_path, value, expected):
    env = live_env(tmp_path, ENABLE_LIVE_TRADING=value)
    assert validate_live_runtime_config(env).live is expected


def test_malformed_switch_still_runs_live_checks():
    problems = problems_of(base_env(ENABLE_LIVE_TRADING="1"), check_filesystem=False)
    assert has_problem(problems, "HYPERLIQUID_NETWORK", "explicitly")
    assert has_problem(problems, "HL_SECRET_KEY_FILE", "required")


def test_live_requires_explicit_network(tmp_path):
    env = live_env(tmp_path)
    del env["HYPERLIQUID_NETWORK"]
    problems = problems_of(env)
    assert has_problem(problems, "HYPERLIQUID_NETWORK", "explicitly")


@pytest.mark.parametrize("network", ["devnet", "main", "test net"])
def test_unknown_network_rejected_even_when_not_live(network):
    problems = problems_of(base_env(HYPERLIQUID_NETWORK=network), check_filesystem=False)
    assert has_problem(problems, "HYPERLIQUID_NETWORK", "mainnet or testnet")


def test_upper_case_network_rejected():
    problems = problems_of(base_env(HYPERLIQUID_NETWORK="Mainnet"), check_filesystem=False)
    assert has_problem(problems, "HYPERLIQUID_NETWORK", "lower case")


def test_mainnet_live_config_is_accepted(tmp_path):
    config = validate_live_runtime_config(live_env(tmp_path, HYPERLIQUID_NETWORK="mainnet"))
    assert config.live is True
    assert config.exchange.effective_network == "mainnet"
    assert config.signing_key.source == "file"


# --------------------------------------------------------------------------- account address


def test_account_address_required():
    env = base_env()
    del env["HL_ACCOUNT_ADDRESS"]
    assert has_problem(problems_of(env, check_filesystem=False), "HL_ACCOUNT_ADDRESS", "required")


@pytest.mark.parametrize("value", ["0x1234", "ab" * 20, "0x" + "zz" * 20])
def test_bad_account_address_rejected(value):
    problems = problems_of(base_env(HL_ACCOUNT_ADDRESS=value), check_filesystem=False)
    assert has_problem(problems, "HL_ACCOUNT_ADDRESS", "40 hex")


def test_private_key_in_address_is_flagged_and_never_echoed():
    problems = problems_of(
        base_env(HL_ACCOUNT_ADDRESS=PRIVATE_KEY_LIKE, HL_USER_FILLS_ADDRESS=PRIVATE_KEY_LIKE),
        check_filesystem=False,
    )
    assert has_problem(problems, "HL_ACCOUNT_ADDRESS", "private key")
    assert has_problem(problems, "HL_USER_FILLS_ADDRESS", "private key")
    assert all(PRIVATE_KEY_LIKE[2:] not in problem for problem in problems)


# --------------------------------------------------------------------------- signing key


def test_signing_key_value_is_never_read(tmp_path, monkeypatch):
    env = live_env(tmp_path)
    key_path = env["HL_SECRET_KEY_FILE"]
    real_open = builtins.open

    def guarded_open(file, *args, **kwargs):
        if str(file) == key_path:
            raise AssertionError("runtime_config must not open the key file")
        return real_open(file, *args, **kwargs)

    def guarded_read_text(self, *args, **kwargs):
        raise AssertionError("runtime_config must not read files")

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(Path, "read_text", guarded_read_text)
    monkeypatch.setattr(Path, "read_bytes", guarded_read_text)
    config = validate_live_runtime_config(env)
    dumped = repr(config.model_dump()) + repr(config.summary())
    assert "11" * 32 not in dumped


def test_env_secret_key_presence_only(tmp_path):
    secret = "0x" + "99" * 32
    env = live_env(tmp_path, HL_SECRET_KEY=secret)
    del env["HL_SECRET_KEY_FILE"]
    config = validate_live_runtime_config(env)
    assert config.signing_key.env_key_present is True
    assert config.signing_key.source == "env"
    assert secret not in repr(config.model_dump()) + repr(config.summary())


def test_both_key_sources_rejected_without_echoing_secret(tmp_path):
    secret = "0x" + "77" * 32
    problems = problems_of(live_env(tmp_path, HL_SECRET_KEY=secret))
    assert has_problem(problems, "set only one")
    assert all(secret not in problem for problem in problems)


def test_live_without_any_key_rejected(tmp_path):
    env = live_env(tmp_path)
    del env["HL_SECRET_KEY_FILE"]
    assert has_problem(problems_of(env), "HL_SECRET_KEY_FILE", "required")


def test_dry_run_without_key_is_fine():
    config = validate_live_runtime_config(base_env(), check_filesystem=False)
    assert config.signing_key.source == "none"


def test_require_key_file_refuses_env_key(tmp_path):
    env = live_env(tmp_path, HL_SECRET_KEY="0xabc", HL_REQUIRE_KEY_FILE="true")
    del env["HL_SECRET_KEY_FILE"]
    assert has_problem(problems_of(env), "HL_REQUIRE_KEY_FILE=true")


def test_key_file_permissions_checked(tmp_path):
    env = live_env(tmp_path)
    Path(env["HL_SECRET_KEY_FILE"]).chmod(0o644)
    assert has_problem(problems_of(env), "HL_SECRET_KEY_FILE", "chmod 600")


def test_key_file_missing(tmp_path):
    env = live_env(tmp_path, HL_SECRET_KEY_FILE=str(tmp_path / "nope.key"))
    assert has_problem(problems_of(env), "HL_SECRET_KEY_FILE", "does not exist")


def test_key_file_must_be_regular_file(tmp_path):
    directory = tmp_path / "keydir"
    directory.mkdir()
    env = live_env(tmp_path, HL_SECRET_KEY_FILE=str(directory))
    assert has_problem(problems_of(env), "not a regular file")


def test_key_file_must_not_be_empty(tmp_path):
    empty = tmp_path / "empty.key"
    empty.write_text("", encoding="utf-8")
    empty.chmod(0o600)
    env = live_env(tmp_path, HL_SECRET_KEY_FILE=str(empty))
    assert has_problem(problems_of(env), "is empty")


def test_key_file_checks_skipped_without_filesystem(tmp_path):
    env = live_env(tmp_path, HL_SECRET_KEY_FILE=str(tmp_path / "elsewhere.key"))
    assert validate_live_runtime_config(env, check_filesystem=False).live is True


def test_key_file_not_checked_in_dry_run(tmp_path):
    env = base_env(HL_SECRET_KEY_FILE=str(tmp_path / "missing.key"))
    assert validate_live_runtime_config(env).signing_key.key_file.endswith("missing.key")


# --------------------------------------------------------------------------- slippage and loss limits


@pytest.mark.parametrize("value", ["0.11", "-0.01", "1", "nan", "inf", "abc"])
def test_slippage_bounds(value):
    assert has_problem(problems_of(base_env(HYPERLIQUID_SLIPPAGE=value), check_filesystem=False), "HYPERLIQUID_SLIPPAGE")


@pytest.mark.parametrize("value", ["0", "0.1", "0.005"])
def test_slippage_accepted(value):
    config = validate_live_runtime_config(base_env(HYPERLIQUID_SLIPPAGE=value), check_filesystem=False)
    assert math.isclose(config.exchange.slippage, float(value))


def test_loss_ratio_above_five_percent_needs_override():
    problems = problems_of(base_env(MAX_PLANNED_LOSS_RATIO="0.06"), check_filesystem=False)
    assert has_problem(problems, "MAX_PLANNED_LOSS_RATIO", "RISK_ALLOW_UNSAFE_LIMITS")
    config = validate_live_runtime_config(
        base_env(MAX_PLANNED_LOSS_RATIO="0.06", RISK_ALLOW_UNSAFE_LIMITS="true"), check_filesystem=False
    )
    assert config.loss_limits.max_planned_loss_ratio == pytest.approx(0.06)


def test_loss_ratio_of_exactly_five_percent_is_allowed():
    config = validate_live_runtime_config(base_env(MAX_PLANNED_LOSS_RATIO="0.05"), check_filesystem=False)
    assert config.loss_limits.max_planned_loss_ratio == pytest.approx(0.05)


def test_loss_ratio_hard_bound_has_no_override():
    config = validate_live_runtime_config(
        base_env(MAX_PLANNED_LOSS_RATIO="0.33", RISK_ALLOW_UNSAFE_LIMITS="true"), check_filesystem=False
    )
    assert config.loss_limits.max_planned_loss_ratio == pytest.approx(0.33)
    problems = problems_of(
        base_env(MAX_PLANNED_LOSS_RATIO="0.6", RISK_ALLOW_UNSAFE_LIMITS="true"), check_filesystem=False
    )
    assert has_problem(problems, "MAX_PLANNED_LOSS_RATIO", "0.5")


def test_negative_loss_values_rejected_instead_of_clamped():
    problems = problems_of(
        base_env(MAX_PLANNED_LOSS_RATIO="-0.01", MAX_PLANNED_LOSS_USD="-5"), check_filesystem=False
    )
    assert has_problem(problems, "MAX_PLANNED_LOSS_RATIO")
    assert has_problem(problems, "MAX_PLANNED_LOSS_USD")


def test_live_requires_some_planned_loss_cap(tmp_path):
    problems = problems_of(live_env(tmp_path, MAX_PLANNED_LOSS_RATIO="0", MAX_PLANNED_LOSS_USD="0"))
    assert has_problem(problems, "no planned-loss cap")


def test_override_flag_must_be_a_boolean():
    problems = problems_of(base_env(RISK_ALLOW_UNSAFE_LIMITS="sure"), check_filesystem=False)
    assert has_problem(problems, "RISK_ALLOW_UNSAFE_LIMITS", "true/false")


# --------------------------------------------------------------------------- risk guard


@pytest.mark.parametrize(
    "name,value",
    [
        ("RISK_MAX_LEVERAGE", "-1"),
        ("RISK_MAX_LEVERAGE", "2.5"),
        ("RISK_MAX_LEVERAGE", "51"),
        ("RISK_DAILY_LOSS_LIMIT_RATIO", "1.5"),
        ("RISK_MAX_DRAWDOWN_RATIO", "-0.1"),
        ("RISK_MAX_RISK_ORDERS_PER_MINUTE", "x"),
        ("RISK_MAX_ORDER_NOTIONAL_USD", "-1"),
        ("RISK_MAX_POSITION_NOTIONAL_TO_EQUITY", "nan"),
        ("TRADING_HALTED", "maybe"),
        ("RISK_FLATTEN_ON_STOP_FAILURE", "flse"),
    ],
)
def test_risk_guard_hard_bounds(name, value):
    assert has_problem(problems_of(base_env(**{name: value}), check_filesystem=False), name)


@pytest.mark.parametrize(
    "name,value",
    [("RISK_MAX_LEVERAGE", "25"), ("RISK_DAILY_LOSS_LIMIT_RATIO", "0.2"), ("RISK_MAX_DRAWDOWN_RATIO", "0.5")],
)
def test_risk_guard_soft_bounds_need_override(name, value):
    assert has_problem(problems_of(base_env(**{name: value}), check_filesystem=False), name, "RISK_ALLOW_UNSAFE_LIMITS")
    validate_live_runtime_config(base_env(**{name: value}, RISK_ALLOW_UNSAFE_LIMITS="1"), check_filesystem=False)


@pytest.mark.parametrize(
    "name", ["RISK_MAX_LEVERAGE", "RISK_DAILY_LOSS_LIMIT_RATIO", "RISK_MAX_DRAWDOWN_RATIO", "RISK_MAX_RISK_ORDERS_PER_MINUTE"]
)
def test_disabled_caps_rejected_while_live(tmp_path, name):
    assert has_problem(problems_of(live_env(tmp_path, **{name: "0"})), name, "disables")
    # allowed in dry run, and allowed live with the explicit override
    validate_live_runtime_config(base_env(**{name: "0"}), check_filesystem=False)
    validate_live_runtime_config(live_env(tmp_path, **{name: "0"}, RISK_ALLOW_UNSAFE_LIMITS="true"))


def test_uncapped_position_rejected_while_live(tmp_path):
    problems = problems_of(live_env(tmp_path, RISK_MAX_POSITION_NOTIONAL_TO_EQUITY="0"))
    assert has_problem(problems, "uncapped")
    validate_live_runtime_config(
        live_env(tmp_path, RISK_MAX_POSITION_NOTIONAL_TO_EQUITY="0", RISK_MAX_POSITION_NOTIONAL_USD="500")
    )


def test_state_paths_must_differ(tmp_path):
    shared = str(tmp_path / "state.json")
    problems = problems_of(base_env(TRADING_HALT_PATH=shared, RISK_GUARD_STATE_PATH=shared), check_filesystem=False)
    assert has_problem(problems, "RISK_GUARD_STATE_PATH", "same file as TRADING_HALT_PATH")


def test_state_path_under_a_regular_file_rejected(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    problems = problems_of(base_env(TRADING_HALT_PATH=str(blocker / "halt.json"), TRADER_LOCK_DIR=str(tmp_path)))
    assert has_problem(problems, "TRADING_HALT_PATH", "not a directory")


def test_state_path_that_is_a_directory_rejected(tmp_path):
    problems = problems_of(base_env(RISK_GUARD_STATE_PATH=str(tmp_path), TRADER_LOCK_DIR=str(tmp_path / "locks")))
    assert has_problem(problems, "RISK_GUARD_STATE_PATH", "is a directory")


def test_lock_dir_that_is_a_file_rejected(tmp_path):
    lock = tmp_path / "locks"
    lock.write_text("x", encoding="utf-8")
    env = base_env(
        TRADER_LOCK_DIR=str(lock),
        TRADING_HALT_PATH=str(tmp_path / "h.json"),
        RISK_GUARD_STATE_PATH=str(tmp_path / "g.json"),
        RISK_SESSION_STATE_PATH=str(tmp_path / "s.json"),
    )
    assert has_problem(problems_of(env), "TRADER_LOCK_DIR", "not a directory")


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root bypasses permission checks")
def test_unwritable_state_dir_rejected(tmp_path):
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(stat.S_IRUSR | stat.S_IXUSR)
    try:
        problems = problems_of(base_env(TRADING_HALT_PATH=str(locked / "halt.json"), TRADER_LOCK_DIR=str(tmp_path)))
        assert has_problem(problems, "TRADING_HALT_PATH", "not writable")
    finally:
        locked.chmod(0o700)


def test_paths_that_do_not_exist_yet_are_fine(tmp_path):
    config = validate_live_runtime_config(live_env(tmp_path))
    assert config.risk_guard.halt_path.endswith("halt.json")
    assert not (tmp_path / "runtime").exists(), "validation must not create directories"


# --------------------------------------------------------------------------- risk management


def test_tp2_below_tp1_rejected():
    problems = problems_of(base_env(RISK_TP1_R_MULTIPLE="2", RISK_TP2_R_MULTIPLE="1"), check_filesystem=False)
    assert has_problem(problems, "RISK_TP2_R_MULTIPLE", "below")


def test_close_fractions_cannot_exceed_whole_position():
    problems = problems_of(base_env(RISK_TP1_CLOSE_FRACTION="0.7", RISK_TP2_CLOSE_FRACTION="0.5"), check_filesystem=False)
    assert has_problem(problems, "closes more than the whole position")


def test_close_fraction_above_one_rejected_instead_of_clamped():
    assert has_problem(problems_of(base_env(RISK_TP1_CLOSE_FRACTION="1.2"), check_filesystem=False), "RISK_TP1_CLOSE_FRACTION")


def test_post_tp1_stop_above_tp1_rejected():
    problems = problems_of(base_env(RISK_POST_TP1_STOP_R_MULTIPLE="1.5"), check_filesystem=False)
    assert has_problem(problems, "RISK_POST_TP1_STOP_R_MULTIPLE")


def test_trailing_settings_cross_checked():
    problems = problems_of(
        base_env(
            RISK_TRAILING_SOFT_ATR_MULTIPLE="4",
            RISK_TRAILING_HARD_ATR_MULTIPLE="3",
            RISK_TRAILING_ATR_PERIOD="50",
            RISK_TRAILING_ATR_LOOKBACK_BARS="55",
            RISK_TRAILING_TIMEFRAME="7m",
            RISK_SOFT_STOP_CONFIRM_TIMEFRAME="2m",
        ),
        check_filesystem=False,
    )
    assert has_problem(problems, "RISK_TRAILING_HARD_ATR_MULTIPLE")
    assert has_problem(problems, "RISK_TRAILING_ATR_LOOKBACK_BARS")
    assert has_problem(problems, "RISK_TRAILING_TIMEFRAME", "7m")
    assert has_problem(problems, "RISK_SOFT_STOP_CONFIRM_TIMEFRAME", "2m")


def test_cross_asset_settings_cross_checked():
    problems = problems_of(
        base_env(
            RISK_CROSS_ASSET_SOFT_STOP_START_PCT="0.2",
            RISK_CROSS_ASSET_SOFT_STOP_FULL_PCT="0.1",
            RISK_CROSS_ASSET_SOFT_STOP_POLL_SECONDS="60",
            RISK_CROSS_ASSET_SOFT_STOP_CACHE_MAX_AGE_SECONDS="30",
        ),
        check_filesystem=False,
    )
    assert has_problem(problems, "RISK_CROSS_ASSET_SOFT_STOP_FULL_PCT")
    assert has_problem(problems, "RISK_CROSS_ASSET_SOFT_STOP_CACHE_MAX_AGE_SECONDS")


# --------------------------------------------------------------------------- model and loop


def test_openai_key_presence_required_and_never_echoed():
    env = base_env()
    del env["OPENAI_API_KEY"]
    assert has_problem(problems_of(env, check_filesystem=False), "OPENAI_API_KEY", "required")
    config = validate_live_runtime_config(base_env(OPENAI_API_KEY="sk-very-secret"), check_filesystem=False)
    assert config.model.api_key_present is True
    assert "sk-very-secret" not in repr(config.model_dump())


@pytest.mark.parametrize(
    "name,value",
    [
        ("OPENAI_ACTIVE_REQUEST_TIMEOUT_SECONDS", "0"),
        ("OPENAI_PASSIVE_REQUEST_TIMEOUT_SECONDS", "10000"),
        ("OPENAI_MAX_ATTEMPTS", "0"),
        ("OPENAI_MAX_ATTEMPTS", "2.5"),
        ("OPENAI_RETRY_DELAY_SECONDS", "-1"),
        ("OPENAI_ACTIVE_MODEL", "gpt 5"),
        ("MAIN_LOOP_SLEEP_SECONDS", "0"),
        ("MAIN_LOOP_EXCEPTION_SLEEP_SECONDS", "0.1"),
        ("RISK_POLL_SECONDS", "120"),
        ("PLAYBOOK_POLL_SECONDS", "-5"),
        ("PRICE_HISTORY_SECONDS", "10"),
        ("ACTIVE_QUERY_INTERVAL_SECONDS", "0"),
        ("FAST_REPLAN_DELAY_SECONDS", "-1"),
        ("RECENT_EVENT_MAX_ITEMS", "1.5"),
        ("START_FROM", "middle"),
    ],
)
def test_model_and_loop_bounds(name, value):
    assert has_problem(problems_of(base_env(**{name: value}), check_filesystem=False), name)


@pytest.mark.parametrize("name", ["ENABLE_ACTIVE_QUERY", "ENABLE_PASSIVE_EVENT_QUERY", "REQUERY_ON_PLAYBOOK_END"])
def test_exact_true_false_switches(name):
    assert has_problem(problems_of(base_env(**{name: "1"}), check_filesystem=False), name, "exactly")


def test_transient_sleep_below_exception_sleep_rejected():
    problems = problems_of(
        base_env(MAIN_LOOP_EXCEPTION_SLEEP_SECONDS="20", HYPERLIQUID_TRANSIENT_ERROR_SLEEP_SECONDS="10"),
        check_filesystem=False,
    )
    assert has_problem(problems, "HYPERLIQUID_TRANSIENT_ERROR_SLEEP_SECONDS")


def test_legacy_llm_query_interval_fallback():
    config = validate_live_runtime_config(base_env(LLM_QUERY_INTERVAL_SECONDS="30"), check_filesystem=False)
    assert config.loop.active_query_interval_seconds == pytest.approx(30.0)
    assert config.loop.effective_active_management_query_interval_seconds == pytest.approx(60.0)


# --------------------------------------------------------------------------- reporting


def test_every_problem_reported_in_one_error(tmp_path):
    env = live_env(
        tmp_path,
        HYPERLIQUID_NETWORK="devnet",
        HYPERLIQUID_SLIPPAGE="0.5",
        MAX_PLANNED_LOSS_RATIO="0.2",
        RISK_MAX_LEVERAGE="abc",
        RISK_TP1_CLOSE_FRACTION="0.9",
        OPENAI_MAX_ATTEMPTS="0",
        MAIN_LOOP_SLEEP_SECONDS="-1",
    )
    with pytest.raises(RuntimeConfigError) as excinfo:
        validate_live_runtime_config(env)
    error = excinfo.value
    for name in (
        "HYPERLIQUID_NETWORK",
        "HYPERLIQUID_SLIPPAGE",
        "MAX_PLANNED_LOSS_RATIO",
        "RISK_MAX_LEVERAGE",
        "RISK_TP1_CLOSE_FRACTION",
        "OPENAI_MAX_ATTEMPTS",
        "MAIN_LOOP_SLEEP_SECONDS",
    ):
        assert has_problem(error.problems, name), name
    assert str(error).startswith(f"Invalid runtime configuration ({len(error.problems)} problem(s))")
    for problem in error.problems:
        assert f"  - {problem}" in str(error)
    assert isinstance(error, ValueError)


def test_summary_is_log_safe(tmp_path):
    summary = validate_live_runtime_config(live_env(tmp_path)).summary()
    assert summary["live_trading"] is True
    assert summary["network"] == "testnet"
    assert summary["signing_key_source"] == "file"
    assert ADDRESS not in repr(summary)
    assert summary["account"].startswith("0xabab") and "..." in summary["account"]


# --------------------------------------------------------------------------- env inventory script


def _load_inventory_module():
    path = REPO_ROOT / "scripts" / "config" / "env_inventory.py"
    spec = importlib.util.spec_from_file_location("env_inventory_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SAMPLE_SOURCE = '''
import os
from os import environ, getenv

A = os.getenv("ALPHA", "1")
B = os.environ.get("BRAVO")
C = os.environ["CHARLIE"]
D = getenv("DELTA", default="x")
E = environ.get("ECHO_TOKEN", "")
if "FOXTROT" in os.environ:
    pass

def from_env(env=None):
    source = os.environ if env is None else env
    return source.get("GOLF", "g"), _env_float(source, "HOTEL", 2.5)

def _env_float(env, name, default):
    return float(env.get(name, default))

def _value(name, default=""):
    return os.getenv(name, default)

def _int_value(name, default):
    return int(_value(name, str(default)))

X = _value("INDIA", "i")
Y = _int_value("JULIET", 3)

for key in ("KILO", "LIMA"):
    os.getenv(key)

name = "dynamic"
os.getenv(name.upper())
os.getenv("HOME")

class Bot:
    def __init__(self, env=None):
        self.env = os.environ if env is None else env

    def secret(self):
        return self.env.get("MIKE_SECRET_KEY", "")
'''


def test_inventory_scanner_finds_every_read_pattern(tmp_path):
    inventory_module = _load_inventory_module()
    source_file = tmp_path / "sample.py"
    source_file.write_text(SAMPLE_SOURCE, encoding="utf-8")
    inventory = inventory_module.scan([source_file], tmp_path)
    names = inventory.names()
    expected = {
        "ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO_TOKEN", "FOXTROT", "GOLF", "HOTEL",
        "INDIA", "JULIET", "KILO", "LIMA", "MIKE_SECRET_KEY",
    }
    assert expected <= names
    assert "HOME" not in names
    grouped = inventory.by_name()
    assert grouped["ALPHA"][0].default == "1"
    assert grouped["ALPHA"][0].location() == "sample.py:5"
    assert grouped["DELTA"][0].default == "x"
    assert grouped["HOTEL"][0].default == "2.5"
    assert grouped["INDIA"][0].default == "i"
    assert grouped["JULIET"][0].default == "3"
    assert any("name.upper()" in item for item in inventory.dynamic)


def test_inventory_secret_detection():
    inventory_module = _load_inventory_module()
    for name in ("HL_SECRET_KEY", "OPENAI_API_KEY", "BLOOMBERG_COOKIE_HEADER", "WEB_ADMIN_TOKEN", "MARKET_AGENT_POSTGRES_DSN"):
        assert inventory_module.is_secret(name), name
    for name in ("HL_SECRET_KEY_FILE", "HL_REQUIRE_KEY_FILE", "NYT_KEYWORDS", "OPENAI_PROMPT_CACHE_KEY_PREFIX", "RISK_MAX_LEVERAGE"):
        assert not inventory_module.is_secret(name), name


def test_inventory_write_and_check_modes(tmp_path, capsys):
    inventory_module = _load_inventory_module()
    (tmp_path / "app.py").write_text(
        'import os\nos.getenv("ENABLE_LIVE_TRADING", "false")\nos.getenv("SOME_API_KEY", "real-looking-default")\n'
        'os.getenv("POLL_SECONDS", "5")\n',
        encoding="utf-8",
    )
    example = tmp_path / ".env.example"
    assert inventory_module.main(["--root", str(tmp_path), "--env-example", str(example), "--check"]) == 1
    assert inventory_module.main(["--root", str(tmp_path), "--env-example", str(example), "--write"]) == 0
    text = example.read_text(encoding="utf-8")
    assert "ENABLE_LIVE_TRADING=false" in text
    assert "# SOME_API_KEY=\n" in text
    assert "real-looking-default" not in text
    assert "# POLL_SECONDS=5" in text
    assert inventory_module.main(["--root", str(tmp_path), "--env-example", str(example), "--check"]) == 0
    (tmp_path / "more.py").write_text('import os\nos.environ.get("NEW_VARIABLE")\n', encoding="utf-8")
    capsys.readouterr()
    assert inventory_module.main(["--root", str(tmp_path), "--env-example", str(example), "--check"]) == 1
    assert "NEW_VARIABLE" in capsys.readouterr().err


def test_committed_env_example_lists_the_runtime_config_variables():
    inventory_module = _load_inventory_module()
    documented = inventory_module.documented_names(REPO_ROOT / ".env.example")
    from market_agent import runtime_config

    for section in (
        runtime_config.ExchangeConfig,
        runtime_config.SigningKeyConfig,
        runtime_config.LossLimitConfig,
        runtime_config.RiskGuardConfig,
        runtime_config.RiskManagementConfig,
        runtime_config.ModelConfig,
        runtime_config.LoopConfig,
    ):
        for info in section.model_fields.values():
            if info.alias:
                assert info.alias in documented, info.alias
