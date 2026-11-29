"""SEC-13: security policy as configuration (presets, hash, releases, env overrides)."""

from __future__ import annotations

import importlib.util
import json
import logging
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from market_agent.execution.risk_guard import PreTradeGuard, RiskLimits, halt_path_from_env
from market_agent.ops.metrics import MetricsRegistry
from market_agent.security import policy as policy_mod
from market_agent.security.policy import PolicyError

ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = ROOT / "security" / "policy"
RISK_ENV_NAMES = [name for names in policy_mod.RISK_ENV_OVERRIDES.values() for name in names]


def _load_script(name: str):
    path = ROOT / "scripts" / "security" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"sec_script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def clean_env():
    """A mapping with no RISK_* overrides (the autouse conftest sets them in os.environ)."""
    return {"TRADING_HALT_PATH": "runtime/halt-test.json"}


@pytest.fixture
def policy_copy(tmp_path):
    target = tmp_path / "security" / "policy"
    shutil.copytree(POLICY_DIR, target)
    return target


def _edit(path: Path, mutate) -> None:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    mutate(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def test_every_preset_loads_and_its_hash_is_released():
    for preset in policy_mod.PRESETS:
        loaded = policy_mod.load_policy(preset)
        assert loaded.released, f"{preset} hash {loaded.hash} is not in releases.json"
        assert len(loaded.hash) == 64
        assert loaded.section("risk")["allow_env_overrides"] is (preset == "dev")
    assert not policy_mod.release_problems(policy_mod.load_releases())


def test_base_limits_match_the_previous_code_defaults(clean_env):
    limits = RiskLimits.from_env(clean_env)
    assert (limits.max_leverage, limits.max_position_notional_to_equity) == (5, 3.0)
    assert (limits.max_order_notional_usd, limits.max_position_notional_usd) == (0.0, 0.0)
    assert (limits.daily_loss_limit_ratio, limits.max_drawdown_ratio) == (0.03, 0.10)
    assert limits.max_risk_orders_per_minute == 6
    assert limits.symbol_allowlist == frozenset()
    assert limits.max_planned_loss_ratio == 0.01
    assert limits.policy_preset == "dev"
    assert limits.policy_hash == policy_mod.load_policy("dev").hash
    assert limits.halt_path == "runtime/halt-test.json"


def test_canonical_hash_ignores_formatting_and_integral_floats():
    assert policy_mod.canonical_json({"b": 3.0, "a": [1, 2]}) == policy_mod.canonical_json({"a": [1, 2], "b": 3})
    assert policy_mod.policy_hash("dev", {"x": 1}) != policy_mod.policy_hash("live", {"x": 1})
    assert policy_mod.policy_hash("dev", {"x": 1}) != policy_mod.policy_hash("dev", {"x": 2})


def test_dev_preset_honours_env_overrides_with_a_warning(clean_env, caplog):
    policy_mod._warned.clear()
    env = {**clean_env, "RISK_MAX_LEVERAGE": "2", "RISK_SYMBOL_ALLOWLIST": "btc,eth", "MAX_PLANNED_LOSS_RATIO": "0.005"}
    with caplog.at_level(logging.WARNING, logger="market_agent.security.policy"):
        limits = RiskLimits.from_env(env)
    assert limits.max_leverage == 2
    assert limits.symbol_allowlist == frozenset({"BTC", "ETH"})
    assert limits.max_planned_loss_ratio == 0.005
    assert any("RISK_MAX_LEVERAGE" in record.getMessage() for record in caplog.records)


def test_legacy_alias_and_malformed_override(clean_env):
    assert RiskLimits.from_env({**clean_env, "MAX_PLANNED_LOSS_FRACTION": "0.02"}).max_planned_loss_ratio == 0.02
    with pytest.raises(ValueError):
        RiskLimits.from_env({**clean_env, "RISK_MAX_DRAWDOWN_RATIO": "-0.1"})


@pytest.mark.parametrize("preset", ["testnet", "shadow", "live"])
@pytest.mark.parametrize("name", RISK_ENV_NAMES)
def test_non_dev_presets_refuse_env_overrides(clean_env, preset, name):
    env = {**clean_env, "SECURITY_POLICY_PRESET": preset, name: "1"}
    with pytest.raises(PolicyError, match=name):
        RiskLimits.from_env(env)
    with pytest.raises(PolicyError):
        PreTradeGuard.from_env(env)


@pytest.mark.parametrize("preset", ["testnet", "live"])  # shadow never executes: see test_review3_exec_policy
def test_non_dev_presets_load_without_overrides(clean_env, preset, tmp_path, monkeypatch):
    env = {**clean_env, "SECURITY_POLICY_PRESET": preset, "ENABLE_LIVE_TRADING": "true"}
    # P7: the released limits still carry UNSIGNED: sign-off placeholders, so
    # a strict process refuses them until a person signs (test_p7_guard_safe01).
    with pytest.raises(PolicyError, match="not signed"):
        RiskLimits.from_env(env)
    signed_dir = tmp_path / "security" / "policy"
    shutil.copytree(policy_mod.DEFAULT_POLICY_DIR, signed_dir)
    releases = json.loads((signed_dir / "releases.json").read_text(encoding="utf-8"))
    for item in releases["releases"]:
        if str(item.get("author", "")).startswith("UNSIGNED:"):
            item["author"] = "owner"
        if str(item.get("second_approver", "")).startswith("UNSIGNED:"):
            item["second_approver"] = "reviewer"
    (signed_dir / "releases.json").write_text(json.dumps(releases), encoding="utf-8")
    monkeypatch.setattr(policy_mod, "DEFAULT_POLICY_DIR", signed_dir)
    limits = RiskLimits.from_env(env)
    assert limits.policy_preset == preset
    assert limits.max_leverage == 5


@pytest.mark.parametrize("preset_value", [None, "", "dev", "DEV"])
def test_live_trading_requires_an_explicit_non_dev_preset(clean_env, preset_value, monkeypatch):
    monkeypatch.setattr(policy_mod, "LIVE_TRADING_REQUIRES_NON_DEV_PRESET", True)
    env = {**clean_env, "ENABLE_LIVE_TRADING": "true"}
    if preset_value is not None:
        env["SECURITY_POLICY_PRESET"] = preset_value
    with pytest.raises(PolicyError, match="non-dev"):
        RiskLimits.from_env(env)


def test_unknown_preset_is_refused(clean_env):
    with pytest.raises(PolicyError, match="not one of"):
        RiskLimits.from_env({**clean_env, "SECURITY_POLICY_PRESET": "prod"})


def test_halt_path_never_needs_the_policy():
    env = {"SECURITY_POLICY_PRESET": "live", "RISK_MAX_LEVERAGE": "50", "TRADING_HALT_PATH": "/tmp/x-halt.json"}
    assert halt_path_from_env(env) == "/tmp/x-halt.json"
    assert halt_path_from_env({}) == "runtime/trading_halt.json"


def test_live_refuses_an_unreleased_hash(policy_copy):
    _edit(policy_copy / "base.yaml", lambda data: data["risk"].update(max_leverage=4))
    with pytest.raises(PolicyError, match="not an approved release"):
        policy_mod.load_policy("live", policy_dir=policy_copy)
    with pytest.raises(PolicyError, match="not an approved release"):
        policy_mod.active_policy({"SECURITY_POLICY_PRESET": "live"}, policy_dir=policy_copy)
    # Presets without the release requirement still load and report the state.
    assert policy_mod.load_policy("testnet", policy_dir=policy_copy).released is False


def test_live_refuses_when_releases_file_is_missing(policy_copy):
    (policy_copy / "releases.json").unlink()
    with pytest.raises(PolicyError):
        policy_mod.load_policy("live", policy_dir=policy_copy)
    assert policy_mod.load_policy("dev", policy_dir=policy_copy).released is False


def test_only_dev_may_allow_env_overrides(policy_copy):
    _edit(policy_copy / "testnet.yaml", lambda data: data.setdefault("risk", {}).update(allow_env_overrides=True))
    with pytest.raises(PolicyError, match="dev only"):
        policy_mod.load_policy("testnet", policy_dir=policy_copy)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda data: data["risk"].update(max_leverage=-1), "below the minimum"),
        (lambda data: data["risk"].update(max_leverage="5"), "expected integer"),
        (lambda data: data["risk"].update(surprise=1), "unknown key"),
        (lambda data: data["risk"].pop("max_drawdown_ratio"), "missing required key"),
        (lambda data: data["sentinel"].update(mode="loud"), "is not one of"),
        (lambda data: data["watcher_fetch"]["media_hosts"].update(x=["Bad Host"]), "does not match"),
    ],
)
def test_schema_violations_fail_closed(policy_copy, mutate, message):
    _edit(policy_copy / "base.yaml", mutate)
    with pytest.raises(PolicyError, match=message):
        policy_mod.load_policy("dev", policy_dir=policy_copy)


def test_extends_cycle_and_missing_parent(policy_copy):
    (policy_copy / "dev.yaml").write_text("extends: dev\n", encoding="utf-8")
    with pytest.raises(PolicyError, match="cycle"):
        policy_mod.load_policy("dev", policy_dir=policy_copy)
    (policy_copy / "dev.yaml").write_text("extends: nowhere\n", encoding="utf-8")
    with pytest.raises(PolicyError, match="does not exist"):
        policy_mod.load_policy("dev", policy_dir=policy_copy)


def test_source_trust_file_is_part_of_the_hash(policy_copy):
    before = policy_mod.load_policy("dev", policy_dir=policy_copy).hash
    with (policy_copy / "source-trust.yaml").open("a", encoding="utf-8") as handle:
        handle.write("  new_source: high\n")
    assert policy_mod.load_policy("dev", policy_dir=policy_copy).hash != before
    (policy_copy / "source-trust.yaml").unlink()
    with pytest.raises(PolicyError, match="tiers file"):
        policy_mod.load_policy("dev", policy_dir=policy_copy)


def test_security_policy_info_metric(clean_env):
    from market_agent.ops import trader_metrics

    registry = MetricsRegistry()
    metrics = trader_metrics.use_registry(registry)
    try:
        expected = policy_mod.policy_info()
        assert metrics.security_policy_info.value(expected) == 1.0
        trader_metrics.record_security_policy("live", "f" * 64)
        assert metrics.security_policy_info.value({"preset": "live", "hash": "f" * 64}) == 1.0
        assert metrics.security_policy_info.value(expected) is None
        assert "security_policy_info" in registry.render()
    finally:
        trader_metrics.use_registry(MetricsRegistry())


# --------------------------------------------------------------------------- policy diff


def test_policy_diff_labels_tighter_and_looser():
    diff = _load_script("policy_diff")
    schema = policy_mod.load_schema()
    old = policy_mod.build_policy_data("live")
    new = json.loads(json.dumps(old))
    new["risk"]["max_leverage"] = 0  # 0 disables the cap: loosest
    new["risk"]["daily_loss_limit_ratio"] = 0.02
    new["risk"]["symbol_allowlist"] = ["BTC"]
    new["sentinel"]["mode"] = "shadow"
    new["watcher_fetch"]["media_hosts"]["truth_social"].append("evil.example")
    new["source_trust"]["min_independent_sources_low_trust"] = 1
    changes = {change.path: change.direction for change in diff.diff_data("live", old, new, schema)}
    assert changes["risk.max_leverage"] == "looser"
    assert changes["risk.daily_loss_limit_ratio"] == "tighter"
    assert changes["risk.symbol_allowlist"] == "tighter"
    assert changes["sentinel.mode"] == "looser"
    assert changes["watcher_fetch.media_hosts.truth_social"] == "looser"
    assert changes["source_trust.min_independent_sources_low_trust"] == "looser"
    report = diff.render_report(diff.diff_data("live", old, new, schema), [], "main")
    assert "LOOSER" in report and "risk.max_leverage" in report.split("### Tighter")[0]


def test_policy_diff_release_and_validate_cli(policy_copy, capsys):
    diff = _load_script("policy_diff")
    assert diff.main(["--policy-dir", str(policy_copy), "validate"]) == 0
    _edit(policy_copy / "base.yaml", lambda data: data["risk"].update(max_leverage=3))
    with pytest.raises(PolicyError):
        policy_mod.load_policy("live", policy_dir=policy_copy)
    assert diff.main(["--policy-dir", str(policy_copy), "release", "--preset", "live", "--author", "a", "--reason", "tighten",
                      "--direction", "tighter"]) == 0
    assert policy_mod.load_policy("live", policy_dir=policy_copy).released
    releases = json.loads((policy_copy / "releases.json").read_text())["releases"]
    assert releases[-1]["author"] == "a" and releases[-1]["reason"] == "tighten"
    (policy_copy / "releases.json").write_text(json.dumps({"releases": [{"preset": "live", "hash": "x"}]}))
    assert diff.main(["--policy-dir", str(policy_copy), "validate"]) == 1
