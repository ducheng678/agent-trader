"""Review 7 H1: the funding bot can trade under a real preset, and only there.

* A hedge open supplies the hedge account's total notional (every position
  on its dexes) to the pre-trade guard, so the total-notional caps check it
  instead of failing closed with ``positions_unknown``.
* The ``funding_hedge`` policy section gives hedges their own reviewed
  allowlist (the bot's HIP-3 symbols) and caps.
* ``funding_fee_avoidance --execute`` counts as live trading: the process is
  strict and the dev (and shadow) presets are refused, so it never runs on
  dev's environment overrides and disabled SAFE-01 checks.
"""

from __future__ import annotations

import json
import os
import shutil
from decimal import Decimal
from typing import Any, Dict, List

import pytest

from market_agent.execution.risk_guard import is_unsigned
from market_agent.security import environment
from market_agent.security import policy as policy_mod
from test_p7_funding_gateway import (
    DEADLINE,
    HEDGE,
    PRIMARY,
    SYMBOL,
    FakeExchange,
    Reader,
    _policy,
    hedge_journal,
    make,
    open_hedge,
)


class PositionsReader(Reader):
    """The hedge account also holds ``others`` on the main dex (``positionValue`` in USD, or None)."""

    def __init__(self, others: List[Any], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.others = others

    def post_info(self, payload: Dict[str, Any]) -> Any:
        answer = super().post_info(payload)
        if payload["type"] == "clearinghouseState" and not payload.get("dex"):
            positions = []
            for coin, value in self.others:
                item: Dict[str, Any] = {"coin": coin, "szi": "1.5"}
                if value is not None:
                    item["positionValue"] = value
                positions.append({"position": item})
            answer = {**answer, "assetPositions": positions}
        return answer


def _decision() -> Dict[str, Any]:
    return [entry["payload"] for entry in hedge_journal().iter_entries() if entry["kind"] == "risk_decision"][-1]


@pytest.fixture
def signed_testnet(tmp_path, monkeypatch):
    """The testnet preset with its UNSIGNED release placeholders signed (a copy of security/policy)."""
    target = tmp_path / "signed" / "security" / "policy"
    shutil.copytree(policy_mod.DEFAULT_POLICY_DIR, target)
    document = json.loads((target / "releases.json").read_text(encoding="utf-8"))
    for item in document["releases"]:
        for name, person in (("author", "Owner Name"), ("second_approver", "Reviewer Name")):
            if is_unsigned(item.get(name)):
                item[name] = person
    (target / "releases.json").write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(policy_mod, "DEFAULT_POLICY_DIR", target)
    # The suite's RISK_* overrides are dev-only; a real preset refuses them.
    for name in list(os.environ):
        if name.startswith("RISK_") and name != "RISK_GUARD_STATE_PATH":
            monkeypatch.delenv(name)
    monkeypatch.setenv("SECURITY_POLICY_PRESET", "testnet")
    monkeypatch.setenv("HYPERLIQUID_NETWORK", "testnet")
    return target


# --------------------------------------------------------------------------- total notional


def test_the_total_notional_is_supplied_so_the_cap_no_longer_fails_closed(monkeypatch):
    # The confirming case of the review: before the fix every hedge open was positions_unknown.
    _policy(monkeypatch, max_total_notional_usd=2000.0, max_total_notional_to_equity=3.0)
    result = open_hedge(make(FakeExchange()))
    assert result.accepted is True, result.error
    decision = _decision()
    checks = {check["name"]: check for check in decision["decision"]["limits_checked"]}
    assert checks["open_positions_known"]["passed"] is True
    assert decision["total_notional_usd"] == pytest.approx(2 * 100 * 1.002)


def test_other_positions_of_the_hedge_account_count_toward_the_total(monkeypatch):
    _policy(monkeypatch, max_total_notional_usd=1000.0)
    fake = FakeExchange()
    result = open_hedge(make(fake, reader=PositionsReader([("ETH", "900")])))
    assert result.accepted is False
    assert _decision()["decision"]["code"] == "total_notional_limit"
    assert fake.orders() == []
    assert _decision()["total_notional_usd"] == pytest.approx(900 + 2 * 100 * 1.002)


def test_a_position_that_cannot_be_valued_fails_closed(monkeypatch):
    _policy(monkeypatch, max_total_notional_usd=1000.0)
    fake = FakeExchange()
    result = open_hedge(make(fake, reader=PositionsReader([("ETH", None)])))
    assert result.accepted is False and _decision()["decision"]["code"] == "positions_unknown"
    assert "position value of ETH unknown" in result.error
    assert fake.orders() == []


# --------------------------------------------------------------------------- the funding_hedge section


def test_the_shipped_hedge_limits_are_reviewed_and_wait_for_signatures():
    for preset in ("testnet", "live"):
        data = policy_mod.build_policy_data(preset)
        hedge = data["funding_hedge"]
        assert hedge["symbol_allowlist"] == ["xyz:SKHX"]
        assert hedge["max_order_notional_usd"] == hedge["max_position_notional_usd"] == 1000
        assert hedge["max_total_notional_usd"] == 1000 and hedge["max_leverage"] == 2
        digest = policy_mod.policy_hash(preset, data)
        entry = [item for item in policy_mod.load_releases() if item["preset"] == preset and item["hash"] == digest][0]
        assert entry["direction"] == "looser", "hedges outside the trader's allowlist become possible"
        assert is_unsigned(entry["author"]) and is_unsigned(entry["second_approver"])
    # dev and shadow have no hedge section (the funding bot cannot execute under them).
    assert "funding_hedge" not in policy_mod.build_policy_data("dev")
    assert "funding_hedge" not in policy_mod.build_policy_data("shadow")


def test_an_empty_hedge_allowlist_is_invalid(tmp_path):
    target = tmp_path / "security" / "policy"
    shutil.copytree(policy_mod.DEFAULT_POLICY_DIR, target)
    path = target / "testnet.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("    - xyz:SKHX\n", "    []\n").replace(
        "  symbol_allowlist:\n    []\n  max_leverage: 2", "  symbol_allowlist: []\n  max_leverage: 2"), encoding="utf-8")
    with pytest.raises(policy_mod.PolicyError, match="funding_hedge.symbol_allowlist"):
        policy_mod.build_policy_data("testnet", target)


def test_under_the_signed_testnet_preset_a_hedge_within_the_caps_is_sent(signed_testnet):
    fake = FakeExchange()
    result = open_hedge(make(fake))
    assert result.accepted is True, result.error
    assert len(fake.orders()) == 1
    decision = _decision()
    assert decision["policy_preset"] == "testnet"
    checks = {check["name"]: check for check in decision["decision"]["limits_checked"]}
    assert checks["symbol_allowlist"]["passed"] is True and "XYZ:SKHX" in checks["symbol_allowlist"]["limit"]
    assert checks["max_total_notional_usd"]["limit"] == 1000.0 and checks["max_total_notional_usd"]["passed"]


def test_under_the_signed_testnet_preset_a_hedge_above_the_caps_is_refused(signed_testnet):
    # Order cap 1000 USD: 11 x ~100 = ~1102 USD.
    fake = FakeExchange()
    executor = make(fake)
    result = executor.open_hedge(SYMBOL, Decimal("-11"), "0x" + "1" * 32,
                                 submit_deadline=DEADLINE)
    assert result.accepted is False and _decision()["decision"]["code"] == "order_notional_limit"
    # Total cap 1000 USD across the hedge account.
    over_total = open_hedge(make(fake, reader=PositionsReader([("ETH", "850")])), "open:2")
    assert over_total.accepted is False and _decision()["decision"]["code"] == "total_notional_limit"
    assert fake.orders() == []


def test_under_the_signed_testnet_preset_a_symbol_outside_the_hedge_allowlist_is_refused(signed_testnet):
    from market_agent.execution.gateway.funding import hedge_risk_limits
    from market_agent.execution.risk_guard import RiskLimits

    limits = hedge_risk_limits(RiskLimits.from_env())
    assert limits.symbol_allowlist == frozenset({"XYZ:SKHX"})
    assert "BTC" not in limits.symbol_allowlist, "the trader's allowlist does not apply to hedges"
    assert (limits.max_leverage, limits.max_total_notional_usd) == (2, 1000.0)


def test_the_trader_keeps_its_own_limits_under_the_same_preset(signed_testnet):
    from market_agent.execution.risk_guard import RiskLimits

    limits = RiskLimits.from_env()
    assert limits.symbol_allowlist == frozenset({"BTC", "ETH", "SOL"})
    assert limits.max_total_notional_usd == 2000.0


# --------------------------------------------------------------------------- --execute counts as live trading


@pytest.fixture
def declared(monkeypatch):
    monkeypatch.setattr(environment, "_real_order_sources", set())
    yield
    environment._real_order_sources.clear()


def test_a_declared_real_order_process_is_strict_and_refuses_dev_and_shadow(declared):
    relaxed = {"MARKET_AGENT_ENVIRONMENT": "test"}
    assert environment.is_strict(relaxed) is False
    environment.declare_real_orders("funding_fee_avoidance --execute")
    assert environment.is_strict(relaxed) is True
    # The suite turns LIVE_TRADING_REQUIRES_NON_DEV_PRESET off; it never exempts declared real orders.
    with pytest.raises(policy_mod.PolicyError, match="funding_fee_avoidance --execute .* non-dev"):
        policy_mod.preset_from_env(relaxed)
    with pytest.raises(policy_mod.PolicyError, match="shadow"):
        policy_mod.preset_from_env({**relaxed, "SECURITY_POLICY_PRESET": "shadow"})
    with pytest.raises(policy_mod.PolicyError, match="mainnet"):
        policy_mod.preset_from_env({**relaxed, "SECURITY_POLICY_PRESET": "testnet", "HYPERLIQUID_NETWORK": "mainnet"})
    assert policy_mod.preset_from_env({**relaxed, "SECURITY_POLICY_PRESET": "testnet"}) == "testnet"
    environment.clear_real_orders("funding_fee_avoidance --execute")
    assert environment.is_strict(relaxed) is False
    assert policy_mod.preset_from_env(relaxed) == "dev"


def _execute_env(monkeypatch, **extra: str) -> None:
    monkeypatch.setenv("FUNDING_HEDGE_EXECUTE", "true")
    monkeypatch.setenv("HL_ACCOUNT_ADDRESS", PRIMARY)
    monkeypatch.setenv("FUNDING_HEDGE_ACCOUNT_ADDRESS", HEDGE)
    monkeypatch.delenv("SECURITY_POLICY_PRESET", raising=False)
    monkeypatch.delenv("ENABLE_LIVE_TRADING", raising=False)
    monkeypatch.delenv("TRADER_LEASE_BACKEND", raising=False)
    for name, value in extra.items():
        monkeypatch.setenv(name, value)


def test_funding_execute_with_the_dev_preset_in_production_refuses_to_start(monkeypatch, capsys, declared):
    from funding_fee_avoidance import __main__ as cli

    _execute_env(monkeypatch, MARKET_AGENT_ENVIRONMENT="production")
    started: List[str] = []
    monkeypatch.setattr(cli, "acquire_hedge_lease", lambda *a, **k: started.append("lease"))
    monkeypatch.setattr(cli, "FundingHedgeService", lambda *a, **k: started.append("service"))

    assert cli.main(["--watch", "--execute"]) == 2
    error = capsys.readouterr().err
    assert "requires an executing non-dev policy preset" in error and "funding_fee_avoidance --execute" in error
    assert started == [], "no lease taken, no service built, no order possible"
    assert environment.real_orders_declared() == "", "the declaration ends with the process's main()"


def test_funding_execute_with_the_dev_preset_is_refused_even_in_a_test_environment(monkeypatch, capsys, declared):
    from funding_fee_avoidance import __main__ as cli

    _execute_env(monkeypatch, MARKET_AGENT_ENVIRONMENT="development")
    monkeypatch.setattr(cli, "acquire_hedge_lease", lambda *a, **k: pytest.fail("lease taken"))
    assert cli.main(["--watch", "--execute"]) == 2
    assert "non-dev policy preset" in capsys.readouterr().err


def test_funding_execute_with_an_unsigned_testnet_release_refuses_to_start(monkeypatch, capsys, declared):
    from funding_fee_avoidance import __main__ as cli

    _execute_env(monkeypatch, SECURITY_POLICY_PRESET="testnet", HYPERLIQUID_NETWORK="testnet")
    for name in list(os.environ):
        if name.startswith("RISK_") and name != "RISK_GUARD_STATE_PATH":
            monkeypatch.delenv(name)
    monkeypatch.setattr(cli, "acquire_hedge_lease", lambda *a, **k: pytest.fail("lease taken"))
    assert cli.main(["--watch", "--execute"]) == 2
    assert "not signed" in capsys.readouterr().err


def test_funding_execute_with_the_signed_testnet_preset_gets_the_hedge_limits(monkeypatch, signed_testnet, declared):
    from funding_fee_avoidance import __main__ as cli

    environment.declare_real_orders(cli.EXECUTE_SOURCE)
    limits = cli.check_execute_policy()
    assert limits.policy_preset == "testnet" and limits.symbol_allowlist == frozenset({"XYZ:SKHX"})


def test_in_the_strict_execute_process_the_signed_testnet_hedge_limits_hold(signed_testnet, declared):
    # What `--execute` runs under: strict (declared real orders), testnet preset, signed release.
    environment.declare_real_orders("funding_fee_avoidance --execute")
    fake = FakeExchange()
    assert open_hedge(make(fake)).accepted is True
    over = open_hedge(make(fake, reader=PositionsReader([("ETH", "850")])), "open:2")
    assert over.accepted is False and _decision()["decision"]["code"] == "total_notional_limit"
    assert len(fake.orders()) == 1
