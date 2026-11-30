"""Review 3: preset rules, release requirement in strict mode, policy accessors, single tier file."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from market_agent.security import policy as policy_mod
from market_agent.security import source_trust
from market_agent.security.policy import PolicyError

ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = ROOT / "security" / "policy"


@pytest.fixture
def policy_copy(tmp_path):
    target = tmp_path / "security" / "policy"
    shutil.copytree(POLICY_DIR, target)
    return target


def _loosen(policy_copy: Path) -> None:
    path = policy_copy / "base.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["risk"].update(max_leverage=50, daily_loss_limit_ratio=0.9)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@pytest.mark.parametrize("preset", ["dev", "testnet", "shadow", "live"])
def test_strict_mode_refuses_an_unreleased_hash_for_every_preset(policy_copy, preset):
    _loosen(policy_copy)
    strict = {"SECURITY_POLICY_PRESET": preset, "MARKET_AGENT_ENVIRONMENT": "production"}
    with pytest.raises(PolicyError, match="not an approved release"):
        policy_mod.active_policy(strict, policy_dir=policy_copy)
    unset = {"SECURITY_POLICY_PRESET": preset}  # an unset environment is strict too
    with pytest.raises(PolicyError, match="not an approved release"):
        policy_mod.active_policy(unset, policy_dir=policy_copy)


def test_relaxed_mode_loads_unreleased_non_live_presets(policy_copy):
    _loosen(policy_copy)
    loaded = policy_mod.active_policy({"SECURITY_POLICY_PRESET": "testnet", "MARKET_AGENT_ENVIRONMENT": "test"},
                                      policy_dir=policy_copy)
    assert loaded.released is False


def test_reviewer_probe_shadow_and_testnet_on_mainnet_are_refused(policy_copy):
    _loosen(policy_copy)
    env = {"SECURITY_POLICY_PRESET": "shadow", "ENABLE_LIVE_TRADING": "true", "HYPERLIQUID_NETWORK": "mainnet"}
    with pytest.raises(PolicyError, match="shadow"):
        policy_mod.risk_settings(env, policy_dir=policy_copy)
    with pytest.raises(PolicyError, match="mainnet"):
        policy_mod.risk_settings(dict(env, SECURITY_POLICY_PRESET="testnet"), policy_dir=policy_copy)
    with pytest.raises(PolicyError, match="not an approved release"):
        policy_mod.risk_settings(dict(env, SECURITY_POLICY_PRESET="live"), policy_dir=policy_copy)


def test_shadow_and_dev_refused_with_live_trading(monkeypatch):
    monkeypatch.setattr(policy_mod, "LIVE_TRADING_REQUIRES_NON_DEV_PRESET", True)
    for preset in ("dev", "shadow"):
        with pytest.raises(PolicyError):
            policy_mod.preset_from_env({"SECURITY_POLICY_PRESET": preset, "ENABLE_LIVE_TRADING": "true"})
    assert policy_mod.preset_from_env({"SECURITY_POLICY_PRESET": "testnet", "HYPERLIQUID_NETWORK": "testnet"}) == "testnet"


def test_guardian_mode_from_policy_env_only_in_relaxed_mode():
    strict = {"SECURITY_POLICY_PRESET": "live", "MARKET_AGENT_ENVIRONMENT": "production", "SECURITY_GUARDIAN_MODE": "off"}
    assert policy_mod.guardian_mode(strict) == "enforce"
    relaxed = {"MARKET_AGENT_ENVIRONMENT": "test", "SECURITY_GUARDIAN_MODE": "off"}
    assert policy_mod.guardian_mode(relaxed) == "off"
    assert policy_mod.guardian_mode({"MARKET_AGENT_ENVIRONMENT": "test"}) == "shadow"


def test_accessors_fail_closed_in_strict_mode_and_fall_back_in_relaxed(policy_copy):
    (policy_copy / "releases.json").unlink()
    strict = {"SECURITY_POLICY_PRESET": "testnet", "MARKET_AGENT_ENVIRONMENT": "production"}
    for accessor in (policy_mod.guardian_mode, policy_mod.sentinel_thresholds, policy_mod.trust_tiers):
        with pytest.raises(PolicyError):
            accessor(strict, policy_dir=policy_copy)
    relaxed = {"SECURITY_POLICY_PRESET": "testnet", "MARKET_AGENT_ENVIRONMENT": "test"}
    assert policy_mod.sentinel_thresholds(relaxed, policy_dir=policy_copy)["classifier_block_threshold"] == 0.90
    (policy_copy / "base.yaml").write_text("schema_version: [", encoding="utf-8")
    assert policy_mod.guardian_mode(relaxed, policy_dir=policy_copy) == "shadow"
    assert policy_mod.sentinel_thresholds(relaxed, policy_dir=policy_copy)["mode"] == "off"


def test_single_tier_file_is_the_hashed_one():
    assert not (ROOT / "security" / "source-trust.yaml").exists()
    env = {"MARKET_AGENT_ENVIRONMENT": "test"}
    assert source_trust.policy_path(env) == POLICY_DIR / "source-trust.yaml"
    tiers = source_trust.load_policy(env=env)
    assert tiers.tier("truth_social:realDonaldTrump") == "high"
    assert tiers.tier("truth_social:someoneelse") == "low"
    assert tiers.tier("truth_social") == "low"
    for name in ("adp", "census_retail", "bls"):
        assert tiers.tier(name) == "high"


def test_source_trust_override_ignored_in_strict_mode(tmp_path):
    strict = {"MARKET_AGENT_ENVIRONMENT": "production", "SECURITY_SOURCE_TRUST_PATH": str(tmp_path / "x.yaml")}
    assert source_trust.policy_path(strict) == POLICY_DIR / "source-trust.yaml"


def _policy_diff():
    path = ROOT / "scripts" / "security" / "policy_diff.py"
    spec = importlib.util.spec_from_file_location("sec_script_policy_diff_r3", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_policy_diff_fails_on_loosening_without_second_approver():
    diff = _policy_diff()
    digest = "a" * 64
    assert "no release entry" in diff.loosening_release_problem(None, "live", digest)
    tighter = {"preset": "live", "hash": digest, "author": "a", "direction": "tighter"}
    assert "direction: looser" in diff.loosening_release_problem(tighter, "live", digest)
    pending = {**tighter, "direction": "looser"}
    assert "second_approver" in diff.loosening_release_problem(pending, "live", digest)
    assert "author" in diff.loosening_release_problem({**pending, "second_approver": "a"}, "live", digest)
    assert diff.loosening_release_problem({**pending, "second_approver": "b"}, "live", digest) is None


def test_policy_diff_release_requires_direction_and_approver_for_looser(policy_copy):
    diff = _policy_diff()
    _loosen(policy_copy)
    args = ["--policy-dir", str(policy_copy), "release", "--preset", "live", "--author", "a", "--reason", "r"]
    assert diff.main([*args, "--direction", "looser"]) == 2
    assert diff.main([*args, "--direction", "looser", "--second-approver", "a"]) == 2
    assert diff.main([*args, "--direction", "looser", "--second-approver", "b"]) == 0
    entry = json.loads((policy_copy / "releases.json").read_text())["releases"][-1]
    assert entry["direction"] == "looser" and entry["second_approver"] == "b"


def test_codeowners_covers_security_execution_and_ci():
    text = (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8")
    for pattern in ("/security/**", "/market_agent/security/**", "/market_agent/execution/**", "/.github/**"):
        assert pattern in text
