"""ENG-09: versioned releases, staged promotion, rollback by configuration version."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

from market_agent.backend import config_version as cv
from market_agent.backend import release_manifest as manifests
from market_agent.backend import release_promotion as promotion

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "a" * 40


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"release_{name}", ROOT / "scripts" / "release" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _tree(tmp_path: Path) -> Path:
    """A copy of everything a release describes."""

    root = tmp_path / "repo"
    for directory in ("security/policy", "prompts", "deploy/stages"):
        shutil.copytree(ROOT / directory, root / directory)
    (root / "config").mkdir(parents=True)
    for name in ("config/model_policy.json", "pyproject.toml", "CHANGELOG.md"):
        shutil.copy2(ROOT / name, root / name)
    return root


def _release(root: Path, version: str, **changes) -> dict:
    manifest = manifests.build_manifest(root, version=version, commit=COMMIT, created_at="2026-11-29")
    manifest.update(changes)
    manifests.write_release(manifest, root=root)
    return manifest


def _relaxed_env(preset: str = "testnet") -> dict[str, str]:
    return {"MARKET_AGENT_ENVIRONMENT": "test", "SECURITY_POLICY_PRESET": preset, "ENABLE_LIVE_TRADING": "false",
            "HYPERLIQUID_NETWORK": "testnet"}


# --------------------------------------------------------------------------- manifests


def test_committed_releases_are_valid_and_logged():
    assert manifests.check_releases(ROOT, compare_tree=False) == []
    manifest = manifests.load_manifest(manifests.project_version(ROOT))
    for field in ("version", "git_sha", "image_digest", "policy_hash", "prompt_pins", "model_policy_hash",
                  "migrations", "config_version"):
        assert field in manifest, field
    assert manifest["image_digest"] == manifests.IMAGE_DIGEST_PLACEHOLDER


def test_make_release_check_detects_drift(tmp_path, capsys):
    root = _tree(tmp_path)
    _release(root, manifests.project_version(root))
    make_release = _script("make_release")
    assert make_release.main(["--root", str(root), "--check"]) == 0
    policy = json.loads((root / "config/model_policy.json").read_text(encoding="utf-8"))
    policy["policy_version"] = "drifted"
    (root / "config/model_policy.json").write_text(json.dumps(policy), encoding="utf-8")
    assert make_release.main(["--root", str(root), "--check"]) == 1
    errors = capsys.readouterr().err
    assert "model_policy no longer matches the tree" in errors and "config_version" in errors


def test_make_release_refuses_to_rewrite_a_promoted_release(tmp_path):
    root = _tree(tmp_path)
    version = manifests.project_version(root)
    make_release = _script("make_release")
    assert make_release.main(["--root", str(root), "--git-sha", COMMIT]) == 0
    assert make_release.main(["--root", str(root), "--git-sha", COMMIT]) == 1  # exists: needs --force
    promotion.promote(version, "staging", by="alice", root=root)
    assert make_release.main(["--root", str(root), "--git-sha", COMMIT, "--force"]) == 1  # promoted: immutable


def test_manifest_problems_catch_tampering(tmp_path):
    root = _tree(tmp_path)
    manifest = _release(root, "0.9.0")
    directory = manifests.release_dir("0.9.0", root=root)
    assert manifests.manifest_problems(manifest, directory=directory) == []
    tampered = dict(manifest, policy={"presets": dict(manifest["policy"]["presets"], live="0" * 64)})
    assert "policy_hash does not match policy.presets" in manifests.manifest_problems(tampered)
    (directory / "model_policy.json").write_text("{}", encoding="utf-8")
    assert any("snapshot does not match" in p for p in manifests.manifest_problems(manifest, directory=directory))


def test_changelog_convention():
    versions = manifests.changelog_versions(ROOT)
    assert manifests.project_version(ROOT) in versions
    assert all(manifests.valid_version(version) and date for version, date in versions.items())
    assert "## [Unreleased]" in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- stages and promotion


def test_stage_definitions_point_at_existing_overlays():
    stages = promotion.load_stages(ROOT)
    assert list(stages) == ["development", "staging", "production"]
    assert stages["staging"].network == "testnet" and stages["production"].requires == "staging"
    assert stages["production"].require_scorecard and stages["production"].require_signature
    for stage in stages.values():
        overlay = (ROOT / stage.overlay).read_text(encoding="utf-8")
        assert f"SECURITY_POLICY_PRESET={stage.policy_preset}" in overlay
        assert f"HYPERLIQUID_NETWORK={stage.network}" in overlay
        assert "MARKET_AGENT_CONFIG_VERSION_FILE=" in overlay
        if stage.release is not None:
            assert manifests.manifest_path(stage.release).is_file()
    for unit in ("agent-trader-trader.service", "agent-trader-backend.service"):
        assert "ExecReload=/bin/kill -HUP $MAINPID" in (ROOT / "deploy/systemd" / unit).read_text(encoding="utf-8")


def exit_gate_scorecard(verdict: str = "PASS") -> dict:
    """A well-formed exit-gate-scorecard-v1 with the given verdict."""

    status = "PASS" if verdict == "PASS" else "FAIL"

    def section(name: str) -> dict:
        return {"id": name, "name": name, "question": "?", "status": status,
                "items": [{"id": f"{name}-1", "title": "t", "status": status, "detail": "d",
                           "artifacts": ["a"], "measured": {}}]}

    return {"schema": "exit-gate-scorecard-v1", "generated_at": "2027-03-01T12:00:00+00:00", "since": None,
            "code_revision": COMMIT, "verdict": verdict, "evidence_verdict": verdict, "shadow_window": None,
            "config": {"path": "config/exit_gate.json", "sha256": "c" * 64},
            "dimensions": [section(name) for name in ("reliability", "action_safety", "security", "observability",
                                                      "maintainability", "cost")],
            "minimum_evidence": section("minimum_evidence"), "checklist": section("checklist"), "rule": "r"}


def _key(tmp_path: Path) -> bytes:
    path = tmp_path / "promotion.key"
    path.write_bytes(os.urandom(32).hex().encode("ascii"))
    path.chmod(0o600)
    return promotion.load_key(str(path))


def test_production_needs_a_signed_staging_run_and_a_scorecard(tmp_path):
    root = _tree(tmp_path)
    version = "0.2.0"
    _release(root, version)
    key = _key(tmp_path)
    scorecard = tmp_path / "scorecard.json"
    scorecard.write_text(json.dumps(exit_gate_scorecard()), encoding="utf-8")
    digest = manifests.sha256_file(scorecard)

    with pytest.raises(promotion.PromotionError, match="never promoted to staging"):
        promotion.promote(version, "production", by="alice", root=root, scorecard=scorecard, key=key)
    promotion.promote(version, "staging", by="alice", root=root, key=key)
    with pytest.raises(promotion.PromotionError, match="no staging run"):
        promotion.promote(version, "production", by="alice", root=root, scorecard=scorecard, key=key)
    promotion.record_run(version, "staging", hours=10, by="alice", root=root, key=key)
    with pytest.raises(promotion.PromotionError, match="at least 336"):
        promotion.promote(version, "production", by="alice", root=root, scorecard=scorecard, key=key)
    promotion.record_run(version, "staging", hours=400, by="alice", root=root, key=key)
    with pytest.raises(promotion.PromotionError, match="needs --scorecard"):
        promotion.promote(version, "production", by="alice", root=root, key=key)
    with pytest.raises(promotion.PromotionError, match="signed record"):
        promotion.promote(version, "production", by="alice", root=root, scorecard=scorecard,
                          scorecard_sha256=digest)
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"release": "0.1.0"}), encoding="utf-8")
    with pytest.raises(promotion.PromotionError, match="scorecard is for release 0.1.0"):
        promotion.promote(version, "production", by="alice", root=root, scorecard=wrong, key=key)
    # Review 6 (M4): any JSON is not a scorecard; a FAIL verdict does not promote; it is referenced by hash.
    for body, message in (({}, "not a valid exit-gate scorecard"),
                          ({"schema": "exit-gate-scorecard-v1", "verdict": "PASS"}, "not a valid exit-gate scorecard"),
                          (dict(exit_gate_scorecard(), verdict="FAIL"), "does not follow"),
                          (exit_gate_scorecard("FAIL"), "verdict is 'FAIL'")):
        wrong.write_text(json.dumps(body), encoding="utf-8")
        with pytest.raises(promotion.PromotionError, match=message):
            promotion.promote(version, "production", by="alice", root=root, scorecard=wrong, key=key,
                              scorecard_sha256=manifests.sha256_file(wrong))
    with pytest.raises(promotion.PromotionError, match="--scorecard-sha256"):
        promotion.promote(version, "production", by="alice", root=root, scorecard=scorecard, key=key)
    with pytest.raises(promotion.PromotionError, match="not the referenced"):
        promotion.promote(version, "production", by="alice", root=root, scorecard=scorecard, key=key,
                          scorecard_sha256="0" * 64)

    entry = promotion.promote(version, "production", by="alice", root=root, scorecard=scorecard, key=key,
                              scorecard_sha256=digest)
    assert entry["hmac"] and entry["scorecard"]["sha256"] == digest
    assert entry["scorecard"]["verdict"] == "PASS" and entry["scorecard"]["schema"] == "exit-gate-scorecard-v1"
    assert promotion.load_stages(root)["production"].release == version
    entries = promotion.read_entries(root / promotion.PROMOTIONS_FILE)
    assert [e["action"] for e in entries] == ["promote", "ran", "ran", "promote"]
    assert promotion.verify_chain(entries, key) == []


def test_unsigned_staging_records_do_not_count_for_production(tmp_path):
    root = _tree(tmp_path)
    _release(root, "0.2.0")
    promotion.promote("0.2.0", "staging", by="mallory", root=root)
    promotion.record_run("0.2.0", "staging", hours=500, by="mallory", root=root)
    scorecard = tmp_path / "scorecard.json"
    scorecard.write_text("{}", encoding="utf-8")
    with pytest.raises(promotion.PromotionError, match="never promoted to staging"):
        promotion.promote("0.2.0", "production", by="alice", root=root, scorecard=scorecard, key=_key(tmp_path))


def test_promotion_history_is_append_only(tmp_path):
    root = _tree(tmp_path)
    _release(root, "0.2.0")
    key = _key(tmp_path)
    promotion.promote("0.2.0", "development", by="alice", root=root, key=key)
    promotion.promote("0.2.0", "staging", by="alice", root=root, key=key)
    log = root / promotion.PROMOTIONS_FILE
    lines = log.read_text(encoding="utf-8").splitlines()
    edited = json.loads(lines[0])
    edited["by"] = "mallory"
    log.write_text(json.dumps(edited) + "\n" + lines[1] + "\n", encoding="utf-8")
    assert promotion.verify_chain(promotion.read_entries(log), key)
    with pytest.raises(promotion.PromotionError, match="does not verify"):
        promotion.record_run("0.2.0", "staging", hours=1, by="alice", root=root, key=key)
    log.write_text(lines[1] + "\n", encoding="utf-8")  # truncation breaks the chain too
    assert promotion.verify_chain(promotion.read_entries(log), key)


def test_promotion_key_must_be_owner_only(tmp_path):
    path = tmp_path / "loose.key"
    path.write_bytes(b"x" * 40)
    path.chmod(0o644)
    with pytest.raises(promotion.PromotionError, match="owner-only"):
        promotion.load_key(str(path))


# --------------------------------------------------------------------------- configuration-version rollback


def _store(tmp_path: Path) -> tuple[Path, str, str]:
    drill = _script("rollback_drill")
    store = tmp_path / "releases"
    first, second = drill.build_drill_store(store, ROOT)
    return store, first, second


def _watcher(tmp_path: Path, store: Path, env: dict[str, str], **kwargs) -> cv.ConfigVersionWatcher:
    return cv.ConfigVersionWatcher(tmp_path / "pointer.json", resolver=cv.ReleaseResolver(releases_dir=store),
                                   env=env, process="test", **kwargs)


def test_pointer_switches_preset_prompt_and_model_policy_together(tmp_path):
    store, first, second = _store(tmp_path)
    env = _relaxed_env()
    watcher = _watcher(tmp_path, store, env)
    assert watcher.check() == cv.SwitchResult(False, None, None)  # no pointer yet: nothing to do
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=first))
    applied = watcher.check()
    assert applied.changed and env["MARKET_AGENT_RELEASE"] == first
    a_policy = env["MODEL_POLICY_PATH"]
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=second, set_by="alice", reason="test"))
    result = watcher.check()
    assert result.changed and result.switch_seconds is not None and result.switch_seconds < cv.ROLLBACK_TARGET_SECONDS
    current = watcher.current()
    assert current is not None and current.release == second
    assert {name: env[name] for name in current.environment()} == current.environment()
    assert env["MODEL_POLICY_PATH"] != a_policy and env["LIVE_PROMPT_RELEASE"] == "live-r2"
    status = cv.read_status(watcher.pointer_path, "test")
    assert status["release"] == second and status["config_version"] == current.config_version
    assert watcher.check().changed is False  # idempotent
    from market_agent.providers.policy import load_model_policy

    assert load_model_policy(env["MODEL_POLICY_PATH"]).policy_version.endswith("-drill")


def test_unusable_pointer_is_refused_and_the_current_release_kept(tmp_path):
    store, first, _ = _store(tmp_path)
    env = _relaxed_env()
    watcher = _watcher(tmp_path, store, env)
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=first))
    watcher.check()
    before = dict(env)
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release="9.9.9"))
    result = watcher.check()
    assert not result.changed and result.error and result.release == first
    assert env == before and watcher.readiness() == "degraded"
    watcher.pointer_path.write_text("not json", encoding="utf-8")
    assert watcher.check().error
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=first))
    watcher.check()
    assert watcher.readiness() == "ok"


def _variant(store: Path, source: str, version: str, mutate) -> None:
    manifest = manifests.load_manifest(source, releases_dir=store)
    mutate(manifest)
    manifest["version"] = version
    manifest["policy_hash"] = manifests.sha256_bytes(manifests.canonical(manifest["policy"]["presets"]).encode())
    manifest["config_version"] = manifests.config_version_of(manifest["policy"], manifest["prompt_pins"],
                                                             manifest["model_policy"])
    target = store / version
    target.mkdir()
    shutil.copy2(store / source / "model_policy.json", target / "model_policy.json")
    (target / "release.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_withdrawn_prompt_and_foreign_policy_releases_are_refused(tmp_path):
    from market_agent.prompt_bundles import load_live_bundle

    store, first, _ = _store(tmp_path)
    withdrawn = load_live_bundle("live-r1")
    _variant(store, first, "0.0.0-withdrawn", lambda m: m["prompt_pins"].update(
        live={"release_id": "live-r1", "bundle_digest": withdrawn.bundle_digest}))
    _variant(store, first, "0.0.0-foreign", lambda m: m["policy"]["presets"].update(testnet="1" * 64))
    env = _relaxed_env()
    watcher = _watcher(tmp_path, store, env)
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release="0.0.0-withdrawn"))
    assert "withdrawn" in watcher.check().error
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release="0.0.0-foreign"))
    assert "needs that release's files" in watcher.check().error
    assert "MARKET_AGENT_RELEASE" not in env


def test_rollback_never_loosens_risk_limits_without_an_approved_policy_release(tmp_path):
    store, first, _ = _store(tmp_path)
    env = _relaxed_env("testnet")
    watcher = _watcher(tmp_path, store, env)
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=first))
    watcher.check()
    # dev allows RISK_* environment overrides: looser than testnet, and its
    # policy release has no second approver yet.
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=first, policy_preset="dev"))
    result = watcher.check()
    assert not result.changed and "allow_env_overrides" in result.error
    assert env["SECURITY_POLICY_PRESET"] == "testnet"
    # shadow has the same limits: allowed.
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=first, policy_preset="shadow"))
    assert watcher.check().changed and env["SECURITY_POLICY_PRESET"] == "shadow"


def test_risk_direction_rules():
    current = {"max_leverage": 5, "max_order_notional_usd": 1000, "max_position_notional_usd": 0,
               "daily_loss_limit_ratio": 0.03, "symbol_allowlist": ["BTC", "ETH"], "allow_env_overrides": False}
    tighter = dict(current, max_leverage=3, max_order_notional_usd=500, symbol_allowlist=["BTC"],
                   max_position_notional_usd=10_000)
    assert cv.loosened_risk_fields(current, tighter) == []
    looser = dict(current, max_leverage=10, max_order_notional_usd=0, symbol_allowlist=[], allow_env_overrides=True)
    assert set(cv.loosened_risk_fields(current, looser)) == {
        "max_leverage", "max_order_notional_usd", "symbol_allowlist", "allow_env_overrides"}
    releases = [
        {"preset": "live", "hash": "a" * 64, "direction": "looser", "author": "x"},
        {"preset": "live", "hash": "b" * 64, "direction": "looser", "author": "x", "second_approver": "y"},
        {"preset": "live", "hash": "c" * 64, "direction": "tighter", "author": "x"},
        {"preset": "live", "hash": "d" * 64, "direction": "tighter", "author": "x", "second_approver": "x"},
        {"preset": "live", "hash": "e" * 64, "direction": "tighter", "author": "x", "second_approver": "y"},
    ]
    assert not cv.approved_policy_release("live", "a" * 64, releases)
    assert cv.approved_policy_release("live", "b" * 64, releases)
    # Review 6 (M5): a computed loosening needs a second approver whatever the label says.
    assert not cv.approved_policy_release("live", "c" * 64, releases)
    assert not cv.approved_policy_release("live", "d" * 64, releases)
    assert cv.approved_policy_release("live", "e" * 64, releases)
    assert cv.approved_policy_release("live", "c" * 64, releases, loosens=False)
    assert not cv.approved_policy_release("live", "a" * 64, releases, loosens=False)
    assert not cv.approved_policy_release("testnet", "c" * 64, releases, loosens=False)


def test_rollback_drill_switches_in_under_five_minutes():
    drill = _script("rollback_drill")
    report = drill.run_offline_drill()
    assert report["passed"], report
    assert report["trigger"] == "sighup" and report["measured_to"] == "applied"
    assert all(step["state"] == "applied" for step in report["steps"]), report
    assert report["worst_seconds"] < cv.ROLLBACK_TARGET_SECONDS
    periodic = drill.run_offline_drill(use_signal=False, interval_seconds=1.0)
    assert periodic["passed"] and periodic["trigger"] == "periodic", periodic


def test_rollback_command_checks_writes_pointer_and_records(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    _release(root, "0.2.0")
    pointer = tmp_path / "pointer.json"
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "test")
    monkeypatch.setenv("SECURITY_POLICY_PRESET", "testnet")
    monkeypatch.delenv("ENABLE_LIVE_TRADING", raising=False)
    monkeypatch.delenv("RELEASE_PROMOTION_KEY_FILE", raising=False)
    monkeypatch.delenv("MARKET_AGENT_RELEASES_DIR", raising=False)
    promote = _script("promote")
    code = promote.main(["--root", str(root), "rollback", "0.2.0", "--stage", "staging", "--pointer", str(pointer),
                         "--by", "alice", "--reason", "drill"])
    assert code == 0
    assert cv.read_pointer(pointer).release == "0.2.0"
    [entry] = promotion.read_entries(root / promotion.PROMOTIONS_FILE)
    assert entry["action"] == "rollback" and entry["note"] == "drill"
    # A loosening rollback is refused before the pointer is touched.
    code = promote.main(["--root", str(root), "rollback", "0.2.0", "--stage", "staging", "--pointer", str(pointer),
                         "--by", "alice", "--reason", "x", "--preset", "dev"])
    assert code == 1 and cv.read_pointer(pointer).policy_preset is None


def test_install_reload_hook(tmp_path):
    store, first, _ = _store(tmp_path)
    assert cv.install_config_version_reload(env={}) is None
    pointer = tmp_path / "pointer.json"
    cv.write_pointer(pointer, cv.Pointer(release=first))
    env = dict(_relaxed_env(), MARKET_AGENT_CONFIG_VERSION_FILE=str(pointer), MARKET_AGENT_RELEASES_DIR=str(store),
               MARKET_AGENT_CONFIG_VERSION_CHECK_SECONDS="5")
    watcher = cv.install_config_version_reload(env=env, install_signal=False)
    try:
        assert watcher is not None and watcher.interval == 5.0
        assert env["MARKET_AGENT_RELEASE"] == first
    finally:
        watcher.stop()


def test_backend_container_applies_the_pointer(tmp_path, monkeypatch):
    from market_agent.backend.container import BackendContainer
    from market_agent.backend.settings import BackendSettings

    store, first, _ = _store(tmp_path)
    pointer = tmp_path / "pointer.json"
    cv.write_pointer(pointer, cv.Pointer(release=first))
    for name in cv.SWITCHED_ENV:
        # setenv first so monkeypatch records the original (often absent)
        # value and removes what the watcher sets at teardown.
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    monkeypatch.setenv("SECURITY_POLICY_PRESET", "testnet")
    monkeypatch.setenv("MARKET_AGENT_RELEASES_DIR", str(store))
    settings = BackendSettings(database_path=tmp_path / "jobs.sqlite3", environment="test",
                               config_version_file=str(pointer), config_version_check_seconds=5.0)
    container = BackendContainer.create(settings)
    try:
        assert container.config_version_watcher.current().release == first
        assert os.environ["MARKET_AGENT_RELEASE"] == first
        assert container.readiness()["config_version"] == "ok"
        assert 'market_agent_config_version_info{config_version="' in container.metrics.render_prometheus()
    finally:
        container.shutdown()
