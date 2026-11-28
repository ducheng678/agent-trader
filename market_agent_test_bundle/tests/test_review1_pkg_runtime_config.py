"""Integer settings parse like int() and set-but-blank numbers are errors."""

from __future__ import annotations

import pytest

from market_agent.execution.risk_guard import RiskLimits
from market_agent.runtime_config import RuntimeConfigError, validate_live_runtime_config

ADDRESS = "0x" + "ab" * 20


def _env(**overrides: str) -> dict:
    env = {"HL_ACCOUNT_ADDRESS": ADDRESS, "OPENAI_API_KEY": "sk-test"}
    env.update(overrides)
    return env


def _problems(env: dict) -> str:
    with pytest.raises(RuntimeConfigError) as excinfo:
        validate_live_runtime_config(env, check_filesystem=False)
    return str(excinfo.value)


@pytest.mark.parametrize("value", ["5.0", "5.5", "1e1", "five", "true"])
def test_integer_settings_reject_non_integers(value):
    message = _problems(_env(RISK_MAX_LEVERAGE=value))
    assert "RISK_MAX_LEVERAGE: must be a whole number" in message
    # The code the validator protects would crash on the same value.
    with pytest.raises(ValueError):
        RiskLimits.from_env({"RISK_MAX_LEVERAGE": value})


@pytest.mark.parametrize(
    "name", ["RISK_MAX_RISK_ORDERS_PER_MINUTE", "RISK_TRAILING_ATR_PERIOD", "OPENAI_MAX_ATTEMPTS", "RECENT_EVENT_MAX_ITEMS"]
)
def test_every_integer_setting_is_strict(name):
    assert f"{name}: must be a whole number" in _problems(_env(**{name: "3.0"}))


@pytest.mark.parametrize("value,expected", [("7", 7), (" 7 ", 7), ("+7", 7)])
def test_integer_settings_accept_what_int_accepts(value, expected):
    config = validate_live_runtime_config(_env(RISK_MAX_LEVERAGE=value), check_filesystem=False)
    assert config.risk_guard.max_leverage == expected == int(value)


def test_set_but_blank_planned_loss_ratio_is_an_error():
    message = _problems(_env(MAX_PLANNED_LOSS_RATIO=""))
    assert "MAX_PLANNED_LOSS_RATIO: is set but blank" in message
    with pytest.raises(ValueError):
        float("")  # what unified_market_agent.py would do with os.getenv(...) == ""


def test_set_but_blank_legacy_fallback_is_an_error():
    message = _problems(_env(MAX_PLANNED_LOSS_FRACTION="  "))
    assert "MAX_PLANNED_LOSS_RATIO (from MAX_PLANNED_LOSS_FRACTION): is set but blank" in message


def test_primary_wins_over_blank_legacy_only_when_set():
    # os.getenv("MAX_PLANNED_LOSS_RATIO", os.getenv("MAX_PLANNED_LOSS_FRACTION")) returns the primary.
    config = validate_live_runtime_config(
        _env(MAX_PLANNED_LOSS_RATIO="0.02", MAX_PLANNED_LOSS_FRACTION=""), check_filesystem=False
    )
    assert config.loss_limits.max_planned_loss_ratio == pytest.approx(0.02)


def test_unset_numbers_still_take_the_default():
    config = validate_live_runtime_config(_env(), check_filesystem=False)
    assert config.risk_guard.max_leverage == 5
    assert config.loss_limits.max_planned_loss_ratio == pytest.approx(0.01)


def test_blank_string_settings_are_still_treated_as_unset():
    config = validate_live_runtime_config(_env(HL_USER_FILLS_ADDRESS="", HL_SECRET_KEY=""), check_filesystem=False)
    assert config.exchange.user_fills_address == ""
