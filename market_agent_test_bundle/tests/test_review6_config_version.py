"""Review 6 (H4, M5): a configuration-version switch is staged by the watcher and applied by the process.

H4: the watcher thread only stages a checked target (no environment writes);
the process applies it at its own boundary under ``config_version_lock``
through ``on_switch``; the status is ``applied`` only after the callback
succeeded, and a failing callback keeps the old configuration, reports
``rejected`` and is counted. M5: in the production stage only a release with
a signed production promotion (or an earlier production rollback) may be
switched to, and a computed loosening needs a second approver.
"""

from __future__ import annotations

import importlib.util
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from market_agent.backend import config_version as cv
from market_agent.backend import release_manifest as manifests
from market_agent.backend import release_promotion as promotion

ROOT = Path(__file__).resolve().parents[2]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"release_{name}_r6", ROOT / "scripts" / "release" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _relaxed_env(preset: str = "testnet") -> dict[str, str]:
    return {"MARKET_AGENT_ENVIRONMENT": "test", "SECURITY_POLICY_PRESET": preset, "ENABLE_LIVE_TRADING": "false",
            "HYPERLIQUID_NETWORK": "testnet"}


@pytest.fixture
def store(tmp_path):
    first, second = _script("rollback_drill").build_drill_store(tmp_path / "releases", ROOT)
    return tmp_path / "releases", first, second


def _watcher(tmp_path, store_dir, env, **kwargs) -> cv.ConfigVersionWatcher:
    promotions = kwargs.pop("promotions", tmp_path / "promotions.jsonl")
    return cv.ConfigVersionWatcher(tmp_path / "pointer.json",
                                   resolver=cv.ReleaseResolver(releases_dir=store_dir, promotions_path=promotions),
                                   env=env, process="trader", **kwargs)


def _status(watcher) -> dict:
    return cv.read_status(watcher.pointer_path, watcher.process) or {}


# --------------------------------------------------------------------------- H4: stage, then apply


def test_watcher_thread_only_stages_and_the_process_applies(tmp_path, store):
    store_dir, first, second = store
    env = _relaxed_env()
    watcher = _watcher(tmp_path, store_dir, env, interval_seconds=0.05)
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=first))
    assert watcher.check().changed
    before = dict(env)
    watcher.start()
    try:
        set_at = time.time()
        cv.write_pointer(watcher.pointer_path, cv.Pointer(release=second, set_at=set_at))
        deadline = time.monotonic() + 5
        while _status(watcher).get("state") != "staged" and time.monotonic() < deadline:
            time.sleep(0.02)
        status = _status(watcher)
        assert status["state"] == "staged" and status["target_release"] == second and status["release"] == first
        assert env == before, "the watcher thread never writes the environment"
        assert watcher.current().release == first and watcher.staged().release == second
        assert cv.applied_seconds(status, second, set_at) is None, "staged is not applied"
    finally:
        watcher.stop()
    result = watcher.apply_pending()  # the process's boundary
    assert result.changed and env["MARKET_AGENT_RELEASE"] == second and watcher.current().release == second
    status = _status(watcher)
    assert status["state"] == "applied" and status["release"] == second
    assert cv.applied_seconds(status, second, set_at) is not None
    assert watcher.apply_pending().changed is False, "nothing left to apply"


def test_on_switch_runs_under_the_lock_and_a_failure_keeps_the_old_release(tmp_path, store):
    store_dir, first, second = store
    env = _relaxed_env()
    seen: list[tuple[str, bool]] = []

    def on_switch(target):
        held = []
        probe = threading.Thread(target=lambda: held.append(not cv.config_version_lock.acquire(timeout=0.01)))
        probe.start()
        probe.join()
        seen.append((env["MARKET_AGENT_RELEASE"], held[0]))
        if target.release == second:
            raise RuntimeError("guard rebuild refused")

    watcher = _watcher(tmp_path, store_dir, env, on_switch=on_switch)
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=first))
    assert watcher.check().changed
    before = dict(env)
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=second, set_by="alice"))
    assert watcher.stage().staged
    result = watcher.apply_pending()
    assert not result.changed and "guard rebuild refused" in result.error
    assert seen == [(first, True), (second, True)], "on_switch sees the new values, under the lock"
    assert env == before and watcher.current().release == first
    status = _status(watcher)
    assert status["state"] == "rejected" and status["release"] == first and status["target_release"] == second
    assert "guard rebuild refused" in status["reason"]
    assert watcher.apply_failures == 1 and watcher.readiness() == "degraded"

    class Metrics:
        def __init__(self):
            self.gauges = {}

        def set_gauge(self, name, value, labels=None):
            self.gauges[name] = value

    metrics = Metrics()
    watcher.export_metrics(metrics)
    assert metrics.gauges["market_agent_config_version_apply_failures"] == 1.0
    # The same pointer is not retried; writing it again is.
    assert watcher.stage().staged is False and watcher.apply_pending().changed is False
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=second, set_by="alice", set_at=time.time() + 1))
    assert watcher.stage().staged


def test_startup_install_applies_synchronously_and_later_switches_wait_for_the_boundary(tmp_path, store):
    store_dir, first, second = store
    pointer = tmp_path / "pointer.json"
    cv.write_pointer(pointer, cv.Pointer(release=first))
    env = dict(_relaxed_env(), MARKET_AGENT_CONFIG_VERSION_FILE=str(pointer), MARKET_AGENT_RELEASES_DIR=str(store_dir),
               MARKET_AGENT_CONFIG_VERSION_CHECK_SECONDS="1")
    watcher = cv.install_config_version_reload(env=env, install_signal=False, process="trader")
    try:
        assert env["MARKET_AGENT_RELEASE"] == first
        woken = threading.Event()
        applied = []
        watcher.set_listeners(on_switch=applied.append, on_staged=woken.set)
        cv.write_pointer(pointer, cv.Pointer(release=second))
        watcher.request_reload()
        assert woken.wait(5), "staging wakes the process"
        assert env["MARKET_AGENT_RELEASE"] == first and not applied
        assert watcher.apply_pending().changed and [t.release for t in applied] == [second]
    finally:
        watcher.stop()


# --------------------------------------------------------------------------- H4: the trader's callback


class _Guard:
    def __init__(self, ratio):
        self.limits = SimpleNamespace(max_planned_loss_ratio=ratio)
        self.halt_switch = object()


def _trader(monkeypatch, *, engine_error=None):
    import unified_market_agent as uma

    calls: list[str] = []
    monkeypatch.setattr("market_agent.runtime_config.validate_live_runtime_config",
                        lambda *a, **k: calls.append("startup_checks"))
    monkeypatch.setattr(cv, "runtime_checks", lambda target, *a, **k: calls.append("runtime_checks"))
    old, new = _Guard(0.01), _Guard(0.02)

    def reload():
        calls.append("engine")
        if engine_error:
            raise engine_error

    agent = SimpleNamespace(
        executor=SimpleNamespace(risk_guard=old, rebuilt_risk_guard=lambda: new),
        engine=SimpleNamespace(reload_live_release=reload), prompt_release_unavailable="",
        max_planned_loss_ratio=0.01, _audit_event=lambda *a: None, _passive_event_judge_wake_event=threading.Event)
    agent._apply_config_version_switch = lambda target: uma.UnifiedMarketAgent._apply_config_version_switch(
        agent, target)
    return uma, agent, calls, old, new


def test_trader_switch_rebuilds_guard_engine_and_policy(monkeypatch, tmp_path, store):
    uma, agent, calls, old, new = _trader(monkeypatch)
    target = SimpleNamespace(release="x", config_version="c", policy_preset="testnet")
    uma.UnifiedMarketAgent._apply_config_version_switch(agent, target)
    assert calls == ["startup_checks", "runtime_checks", "engine"]
    assert agent.executor.risk_guard is new and agent.max_planned_loss_ratio == 0.02


def test_trader_switch_failure_installs_nothing_and_is_rejected(monkeypatch, tmp_path, store):
    uma, agent, calls, old, new = _trader(monkeypatch, engine_error=RuntimeError("prompt pin does not verify"))
    store_dir, first, second = store
    env = _relaxed_env()
    watcher = _watcher(tmp_path, store_dir, env)
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=first))
    watcher.check()
    uma._register_config_version_switch(watcher, agent)
    assert agent.config_version_watcher is watcher
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=second))
    watcher.stage()
    uma.UnifiedMarketAgent._apply_pending_config_version(agent)
    assert agent.executor.risk_guard is old and agent.max_planned_loss_ratio == 0.01
    assert watcher.current().release == first and env["MARKET_AGENT_RELEASE"] == first
    assert _status(watcher)["state"] == "rejected" and "prompt pin" in _status(watcher)["reason"]


def test_trader_applies_at_the_loop_boundary_only():
    import inspect

    import unified_market_agent as uma

    method = uma.UnifiedMarketAgent.__dict__["_wait_for_loop_wake"]
    source = inspect.getsource(method)
    assert "super()._wait_for_loop_wake" in source and "_apply_pending_config_version" in source
    main = inspect.getsource(uma.main)
    assert "_register_config_version_switch(config_watcher, agent)" in main


def test_guard_rebuild_keeps_the_order_window(monkeypatch):
    from market_agent.execution.gateway.guards import PreTradeGuardMixin

    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "test")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    monkeypatch.setenv("SECURITY_POLICY_PRESET", "dev")  # the test environment sets RISK_* overrides
    holder =PreTradeGuardMixin.__new__(PreTradeGuardMixin)
    holder.risk_guard = None
    first = holder.refresh_risk_guard()
    first._order_times.extend([1.0, 2.0])
    rebuilt = holder.rebuilt_risk_guard()
    assert rebuilt is not first and holder.risk_guard is first, "rebuilt, not installed"
    assert rebuilt._order_times == [1.0, 2.0]
    assert holder.refresh_risk_guard() is holder.risk_guard is not first


def test_engine_reload_is_all_or_nothing(monkeypatch):
    from market_agent import agent_runtime

    engine = agent_runtime.DiscretionaryLLMEngine.__new__(agent_runtime.DiscretionaryLLMEngine)
    engine.live_prompt_selector, engine.openai_fallback_model = "old-selector", "old-fallback"
    engine.active_model, engine.passive_model = "old-a", "old-p"

    def broken():
        raise RuntimeError("pin does not verify")

    monkeypatch.setattr(agent_runtime.LivePromptSelector, "from_env", staticmethod(broken))
    with pytest.raises(RuntimeError):
        engine.reload_live_release()
    assert (engine.live_prompt_selector, engine.openai_fallback_model, engine.active_model) == (
        "old-selector", "old-fallback", "old-a")
    selector = SimpleNamespace(active=SimpleNamespace(bundle_digest="d" * 64))
    monkeypatch.setattr(agent_runtime.LivePromptSelector, "from_env", staticmethod(lambda: selector))
    monkeypatch.setattr(agent_runtime, "model_policy", lambda: SimpleNamespace(
        live_fallback_model="", live={"active_model": "new-a", "passive_model": "new-p"}))
    monkeypatch.setattr(agent_runtime, "gate_live_fallback_model", lambda model, digest: "")
    monkeypatch.delenv("OPENAI_ACTIVE_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_PASSIVE_MODEL", raising=False)
    engine.reload_live_release()
    assert engine.live_prompt_selector is selector and (engine.active_model, engine.passive_model) == ("new-a", "new-p")


def test_backend_applies_at_a_request_boundary(tmp_path, monkeypatch, store):
    from fastapi.testclient import TestClient

    from market_agent.backend.api import create_app
    from market_agent.backend.container import BackendContainer
    from market_agent.backend.settings import BackendSettings

    store_dir, first, second = store
    pointer = tmp_path / "pointer.json"
    cv.write_pointer(pointer, cv.Pointer(release=first))
    for name in cv.SWITCHED_ENV:
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    monkeypatch.setenv("SECURITY_POLICY_PRESET", "testnet")
    monkeypatch.setenv("MARKET_AGENT_RELEASES_DIR", str(store_dir))
    settings = BackendSettings(database_path=tmp_path / "jobs.sqlite3", environment="test",
                               config_version_file=str(pointer), config_version_check_seconds=5.0)
    container = BackendContainer.create(settings)
    try:
        watcher = container.config_version_watcher
        assert os.environ["MARKET_AGENT_RELEASE"] == first
        cv.write_pointer(pointer, cv.Pointer(release=second))
        assert watcher.stage().staged and os.environ["MARKET_AGENT_RELEASE"] == first
        client = TestClient(create_app(container))
        client.get("/health/live")
        assert os.environ["MARKET_AGENT_RELEASE"] == second
        assert cv.read_status(pointer, "backend")["state"] == "applied"
    finally:
        container.shutdown()


# --------------------------------------------------------------------------- M5: production admission


def _production_env() -> dict[str, str]:
    return {"MARKET_AGENT_ENVIRONMENT": "production", "SECURITY_POLICY_PRESET": "testnet",
            "ENABLE_LIVE_TRADING": "false", "HYPERLIQUID_NETWORK": "testnet"}


def _record(log: Path, key: bytes | None, *, action: str, stage: str, release: str, config_version: str) -> None:
    promotion.append_entry(log, {"at": time.time(), "action": action, "stage": stage, "release": release,
                                 "config_version": config_version, "by": "alice", "note": "", "hours": None,
                                 "scorecard": None}, key, require_signature=False)


def test_production_stage_switches_only_to_promoted_releases(tmp_path, store, monkeypatch):
    store_dir, first, second = store
    monkeypatch.delenv("RELEASE_PROMOTION_KEY_FILE", raising=False)
    log = tmp_path / "promotions.jsonl"
    key = b"k" * 40
    config = {version: manifests.load_manifest(version, releases_dir=store_dir)["config_version"]
              for version in (first, second)}
    env = _production_env()
    assert cv.production_stage(env) and not cv.production_stage(dict(env, MARKET_AGENT_ENVIRONMENT="staging"))
    watcher = _watcher(tmp_path, store_dir, env, promotions=log)
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=first))
    result = watcher.check()
    assert not result.changed and "never promoted to production" in result.error
    _record(log, None, action="promote", stage="production", release=first, config_version=config[first])
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=first, set_at=time.time() + 1))
    assert "never promoted" in watcher.check().error, "an unsigned line never counts"
    _record(log, key, action="promote", stage="staging", release=first, config_version=config[first])
    assert "never promoted" in watcher.check().error, "a staging promotion is not a production one"
    _record(log, key, action="promote", stage="production", release=first, config_version=config[first])
    assert watcher.check().changed and env["MARKET_AGENT_RELEASE"] == first
    # A release that was active in production before (signed production rollback record) may come back.
    cv.write_pointer(watcher.pointer_path, cv.Pointer(release=second))
    assert "never promoted" in watcher.check().error
    _record(log, key, action="rollback", stage="production", release=second, config_version=config[second])
    assert watcher.check().changed and env["MARKET_AGENT_RELEASE"] == second
    # A history that no longer verifies admits nothing.
    lines = log.read_text(encoding="utf-8").splitlines()
    edited = json.loads(lines[0])
    edited["release"] = second
    log.write_text("\n".join([json.dumps(edited)] + lines[1:]) + "\n", encoding="utf-8")
    assert "does not verify" in str(promotion.production_admission_problem(first, config[first], promotions=log,
                                                                             key=None))
    # Outside production (staging, relaxed) nothing is required.
    other = _watcher(tmp_path / "s", store_dir, dict(env, MARKET_AGENT_ENVIRONMENT="staging"),
                     promotions=tmp_path / "none.jsonl")
    (tmp_path / "s").mkdir()
    cv.write_pointer(other.pointer_path, cv.Pointer(release=first))
    assert other.check().changed


def test_production_rollback_command_refuses_an_unpromoted_release(tmp_path, monkeypatch):
    import shutil

    root = tmp_path / "repo"
    for directory in ("security/policy", "prompts", "deploy/stages"):
        shutil.copytree(ROOT / directory, root / directory)
    (root / "config").mkdir(parents=True)
    for name in ("config/model_policy.json", "pyproject.toml", "CHANGELOG.md"):
        shutil.copy2(ROOT / name, root / name)
    manifest = manifests.build_manifest(root, version="0.2.0", commit="a" * 40, created_at="2026-11-29")
    manifests.write_release(manifest, root=root)
    pointer = tmp_path / "pointer.json"
    key_file = tmp_path / "promotion.key"
    key_file.write_bytes(b"p" * 40)
    key_file.chmod(0o600)
    for name, value in (("MARKET_AGENT_ENVIRONMENT", "test"), ("SECURITY_POLICY_PRESET", "testnet")):
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("ENABLE_LIVE_TRADING", raising=False)
    monkeypatch.delenv("MARKET_AGENT_RELEASES_DIR", raising=False)
    monkeypatch.delenv("RELEASE_PROMOTION_KEY_FILE", raising=False)
    promote = _script("promote")
    argv = ["--root", str(root), "rollback", "0.2.0", "--stage", "production", "--pointer", str(pointer),
            "--by", "alice", "--reason", "x"]
    assert promote.main(argv) == 1 and not pointer.exists(), "a production rollback needs the promotion key"
    monkeypatch.setenv("RELEASE_PROMOTION_KEY_FILE", str(key_file))
    assert promote.main(argv) == 1 and not pointer.exists(), "never promoted to production: pointer untouched"
    key = promotion.load_key(str(key_file))
    _record(root / promotion.PROMOTIONS_FILE, key, action="promote", stage="production", release="0.2.0",
            config_version=manifest["config_version"])
    assert promote.main(argv) == 0 and cv.read_pointer(pointer).release == "0.2.0"
    last = promotion.read_entries(root / promotion.PROMOTIONS_FILE)[-1]
    assert last["action"] == "rollback" and last["hmac"], "the production rollback record is signed"


def test_rollback_wait_measures_applied_not_staged():
    since = 100.0
    assert cv.applied_seconds({"state": "staged", "release": "1.0.0", "applied_at": 110.0}, "1.0.0", since) is None
    assert cv.applied_seconds({"state": "applied", "release": "1.0.0", "applied_at": 110.0}, "1.0.0", since) == 10.0
    assert cv.rejected_reason({"state": "rejected", "target_release": "1.0.0", "at": 105.0, "reason": "no"},
                              "1.0.0", since) == "no"
