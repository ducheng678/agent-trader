"""SEC-13 / blueprint 6.5: a strict process refuses an unapproved loosened policy release at load time."""

from __future__ import annotations

import json
import shutil

import pytest

from market_agent.security import policy as policy_mod
from market_agent.security.policy import PolicyError, load_policy


@pytest.fixture
def approval_on(monkeypatch):
    monkeypatch.setattr(policy_mod, "REQUIRE_LOOSENING_APPROVAL", True)


@pytest.fixture
def policy_dir(tmp_path):
    target = tmp_path / "security" / "policy"
    shutil.copytree(policy_mod.DEFAULT_POLICY_DIR, target)
    return target


def _digest(preset, directory):
    return policy_mod.policy_hash(preset, policy_mod.build_policy_data(preset, directory))


def _write_releases(directory, releases):
    (directory / "releases.json").write_text(json.dumps({"releases": releases}), encoding="utf-8")


def _release(preset, digest, direction, **extra):
    return {"preset": preset, "hash": digest, "author": "alice", "reason": "r", "approved_at": "2026-11-29",
            "direction": direction, **extra}


STRICT = {"MARKET_AGENT_ENVIRONMENT": "production"}
RELAXED = {"MARKET_AGENT_ENVIRONMENT": "test"}


@pytest.mark.parametrize("preset", ["live", "shadow", "testnet"])
def test_shipped_releases_are_refused_in_strict_mode_until_signed(approval_on, preset):
    with pytest.raises(PolicyError) as caught:
        load_policy(preset, env=STRICT)
    message = str(caught.value)
    assert f"policy preset {preset!r} is refused in strict mode" in message
    assert "has no second_approver" in message and '"second_approver": "<their name>"' in message
    assert "releases.json" in message and "refusing to start" in message


@pytest.mark.parametrize("preset", ["live", "shadow", "testnet", "dev"])
def test_development_and_test_are_not_affected(approval_on, preset):
    assert load_policy(preset, env=RELAXED, require_release=True).released


def test_dev_preset_is_exempt_even_in_strict_mode(approval_on):
    assert load_policy("dev", env=STRICT).released


def test_signed_looser_release_loads(approval_on, policy_dir):
    digest = _digest("live", policy_dir)
    _write_releases(policy_dir, [_release("live", "0" * 64, "initial"),
                                 _release("live", digest, "looser", second_approver="bob")])
    assert load_policy("live", policy_dir=policy_dir, env=STRICT).hash == digest


@pytest.mark.parametrize("approver", ["", "alice", " Alice ", "pending", "TBD"])
def test_looser_release_needs_a_distinct_real_second_approver(approval_on, policy_dir, approver):
    digest = _digest("live", policy_dir)
    _write_releases(policy_dir, [_release("live", digest, "looser", second_approver=approver)])
    with pytest.raises(PolicyError, match=f"releases\\[0\\].*hash {digest}"):
        load_policy("live", policy_dir=policy_dir, env=STRICT)


def test_tighter_release_on_an_unapproved_loosening_is_still_refused(approval_on, policy_dir):
    digest = _digest("live", policy_dir)
    loose = "1" * 64
    _write_releases(policy_dir, [_release("live", "0" * 64, "initial"),
                                 _release("live", loose, "looser"),
                                 _release("live", digest, "tighter")])
    with pytest.raises(PolicyError) as caught:
        load_policy("live", policy_dir=policy_dir, env=STRICT)
    assert f"hash {loose}" in str(caught.value) and f"active release {digest[:12]}" in str(caught.value)


def test_rollback_to_an_approved_earlier_hash_is_allowed(approval_on, policy_dir):
    digest = _digest("live", policy_dir)
    _write_releases(policy_dir, [_release("live", digest, "initial"), _release("live", "1" * 64, "looser")])
    assert load_policy("live", policy_dir=policy_dir, env=STRICT).hash == digest


def test_a_later_initial_release_is_judged_as_a_loosening(approval_on, policy_dir):
    digest = _digest("live", policy_dir)
    _write_releases(policy_dir, [_release("live", "0" * 64, "initial"), _release("live", digest, "initial")])
    with pytest.raises(PolicyError, match="judged as a loosening"):
        load_policy("live", policy_dir=policy_dir, env=STRICT)


def test_tighter_and_neutral_chain_loads(approval_on, policy_dir):
    digest = _digest("live", policy_dir)
    _write_releases(policy_dir, [_release("live", "0" * 64, "initial"), _release("live", "1" * 64, "neutral"),
                                 _release("live", digest, "tighter")])
    assert load_policy("live", policy_dir=policy_dir, env=STRICT).hash == digest


def test_active_policy_refuses_at_startup(approval_on, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.setenv("SECURITY_POLICY_PRESET", "shadow")
    policy_mod._cache.clear()
    with pytest.raises(PolicyError, match="'shadow' is refused in strict mode"):
        policy_mod.active_policy()
