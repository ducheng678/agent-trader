from market_agent.security.environment import is_strict


def test_only_explicit_dev_or_test_without_live_trading_is_relaxed():
    assert is_strict({}) is True                                   # unset
    assert is_strict({"MARKET_AGENT_ENVIRONMENT": "qa"}) is True   # unknown
    assert is_strict({"MARKET_AGENT_ENVIRONMENT": "live"}) is True
    assert is_strict({"MARKET_AGENT_ENVIRONMENT": "production"}) is True
    assert is_strict({"MARKET_AGENT_ENVIRONMENT": "development"}) is False
    assert is_strict({"MARKET_AGENT_ENVIRONMENT": "test"}) is False
    assert is_strict({"MARKET_AGENT_ENVIRONMENT": "development", "ENABLE_LIVE_TRADING": "true"}) is True
