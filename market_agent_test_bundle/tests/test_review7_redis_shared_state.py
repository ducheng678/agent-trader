"""Review 7: the shared safety state in Redis is signed, and Redis needs credentials and its own network.

Before: Redis had no password on one flat network, and deleting the shared
halt key made every host drop its halt as "resumed_elsewhere"; the guard state
and the lease could be overwritten the same way.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import pytest
import yaml

from market_agent.execution import risk_guard
from market_agent.execution.halt_control import HaltControl, Operator
from market_agent.execution.key_custody import SecretFileError, redis_url_with_credentials
from market_agent.execution.lease import LeaseConfig, LeaseConfigError
from market_agent.execution.risk_guard import HaltSwitch, SafetyKeyError, SharedSafetyState, safety_state_key

ROOT = Path(__file__).resolve().parents[2]
ACCOUNT = "0x" + "ab" * 20


class FakeRedis:
    def __init__(self) -> None:
        self.data: Dict[str, str] = {}
        self.down = False

    def get(self, key: str) -> Optional[str]:
        if self.down:
            raise ConnectionError("redis down")
        return self.data.get(key)

    def set(self, key: str, value: str, nx: bool = False, **_: Any) -> bool:
        if self.down:
            raise ConnectionError("redis down")
        if nx and key in self.data:
            return False
        self.data[key] = value
        return True

    def delete(self, *keys: str) -> int:
        return sum(1 for key in keys if self.data.pop(key, None) is not None)


class Host:
    def __init__(self, root: Path, redis: FakeRedis, key: Optional[bytes] = None) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.halt_path = root / "trading_halt.json"
        self.state_path = root / "risk_guard_state.json"
        self.store = SharedSafetyState(redis, account_address=ACCOUNT, network="mainnet",
                                       halt_path=self.halt_path, state_path=self.state_path, key=key)

    def switch(self) -> HaltSwitch:
        return HaltSwitch(self.halt_path)


@pytest.fixture(autouse=True)
def _no_installed_store():
    risk_guard.install_shared_safety_state(None)
    yield
    risk_guard.install_shared_safety_state(None)


@pytest.fixture
def redis() -> FakeRedis:
    return FakeRedis()


def _halted_on_both(tmp_path: Path, redis: FakeRedis) -> tuple[Host, Host]:
    a, b = Host(tmp_path / "a", redis), Host(tmp_path / "b", redis)
    risk_guard.install_shared_safety_state(a.store)
    a.switch().halt("daily loss", actor="risk_guard")
    risk_guard.install_shared_safety_state(None)
    assert b.store.sync()["halt"] == "mirrored_shared_halt"
    return a, b


# --------------------------------------------------------------------------- the reviewer's attack


def test_deleting_the_shared_halt_key_is_not_a_resume(tmp_path, redis):
    a, b = _halted_on_both(tmp_path, redis)
    redis.delete(a.store.halt_key)  # anyone on the network, before: every host "resumed_elsewhere"
    assert a.store.sync()["halt"] == "restored_shared_halt"
    assert b.store.sync()["halt"] == "halted"
    assert a.switch().is_halted() and b.switch().is_halted()
    assert json.loads(redis.data[a.store.halt_key])["state"] == "halted"


def test_an_unsigned_resumed_record_keeps_every_halt(tmp_path, redis):
    a, b = _halted_on_both(tmp_path, redis)
    forged = {"state": "resumed", "cleared_causes": risk_guard.halt_cause_digests(a.switch().status()),
              "resumed_at": "2026-11-29T00:00:00+00:00"}
    redis.set(a.store.halt_key, json.dumps(forged))
    assert a.store.read_halt()["unsigned"] is True  # the funding gateway reads this: still halted
    a.store.sync()
    b.store.sync()
    assert a.switch().is_halted() and b.switch().is_halted()
    # A record signed with another key is no better.
    other = SharedSafetyState(redis, account_address=ACCOUNT, network="mainnet", halt_path=tmp_path / "x",
                              state_path=tmp_path / "y", key=b"k" * 40)
    redis.set(a.store.halt_key, other.signed(a.store.halt_key, forged))
    a.store.sync()
    assert a.switch().is_halted()


def test_an_unsigned_resume_halts_a_host_that_was_not_halted(tmp_path, redis):
    host = Host(tmp_path / "a", redis)
    redis.set(host.store.halt_key, json.dumps({"state": "resumed", "cleared_causes": []}))
    assert host.store.sync()["halt"] == "mirrored_shared_halt"
    status = host.switch().status()
    assert status["halted"] and status["actor"] == "failover" and status["unsigned"] is True


def test_an_unsigned_halt_record_still_halts(tmp_path, redis):
    host = Host(tmp_path / "a", redis)
    redis.set(host.store.halt_key, json.dumps({"reason": "someone wrote this", "actor": "operator"}))
    assert host.store.sync()["halt"] == "mirrored_shared_halt"
    assert host.switch().is_halted()
    # The store re-signs it, so the halt now verifies.
    _, ok, state = host.store._read_halt_record()
    assert ok and state == "halted"


def test_only_the_signed_two_person_resume_clears_other_hosts(tmp_path, redis):
    a, b = _halted_on_both(tmp_path, redis)
    control = HaltControl(b.switch())
    risk_guard.install_shared_safety_state(b.store)
    request = control.request_resume("fixed", Operator("alice", "token"))["pending"]
    out = control.approve_resume(request["request_id"], Operator("bob", "token"))
    assert out["ok"] and "shared_resume_error" not in out["status"]
    record = json.loads(redis.data[b.store.halt_key])
    assert record["state"] == "resumed" and record["approval"]["approved_by"] == "bob"
    assert a.store.sync()["halt"] == "resumed_elsewhere"
    assert not a.switch().is_halted()


def test_strict_hosts_need_a_two_person_approval_in_the_resumed_record(tmp_path, redis, monkeypatch):
    key = b"s" * 40
    a, b = Host(tmp_path / "a", redis, key), Host(tmp_path / "b", redis, key)
    a.halt_path.write_text(json.dumps({"reason": "drill", "actor": "operator"}), encoding="utf-8")
    a.store.sync()
    b.store.sync()
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    causes = risk_guard.halt_cause_digests(b.switch().status())
    # Signed, but by the bare primitive (no approval): refused in strict mode.
    b.store.clear_halt(causes)
    a.store.sync()
    assert a.switch().is_halted()
    # That refused resume is now a cause of its own; the real resume must cover it too.
    causes = risk_guard.halt_cause_digests(a.switch().status())
    assert len(causes) == 2
    # Signed with a two-person approval (two operators, two login uids): accepted.
    b.store.clear_halt(causes, approval={"requested_by": "alice", "requested_uid": 1001,
                                         "approved_by": "bob", "approved_uid": 1002})
    assert a.store.sync()["halt"] == "resumed_elsewhere"
    # Same login uid for both: refused (the local halt is restored).
    a.halt_path.write_text(json.dumps({"reason": "drill 2", "actor": "operator"}), encoding="utf-8")
    a.store.sync()
    b.store.clear_halt(risk_guard.halt_cause_digests(a.switch().status()),
                       approval={"requested_by": "alice", "requested_uid": 1001,
                                 "approved_by": "bob", "approved_uid": 1001})
    a.store.sync()
    assert a.switch().is_halted()


def test_a_resume_does_not_clear_a_cause_it_did_not_cover(tmp_path, redis):
    a, b = _halted_on_both(tmp_path, redis)
    approved = risk_guard.halt_cause_digests(b.switch().status())
    risk_guard.install_shared_safety_state(a.store)
    a.switch().halt("stop placement failed", actor="executor")  # a new cause on host a
    risk_guard.install_shared_safety_state(b.store)
    status = b.switch().resume(expected_causes=approved)
    assert "shared halt has 1 cause" in status["shared_resume_error"]
    assert a.store.sync()["halt"] == "halted"
    assert b.store.sync()["halt"] == "mirrored_shared_halt"
    assert [c["reason"] for c in b.switch().status()["causes"]] == ["stop placement failed"]


# --------------------------------------------------------------------------- guard state


def test_an_unsigned_guard_state_is_ignored_and_replaced(tmp_path, redis):
    host = Host(tmp_path / "a", redis)
    host.state_path.write_text(json.dumps({"day": "2026-11-29", "day_start_equity_usd": 1000.0,
                                           "peak_equity_usd": 1200.0}), encoding="utf-8")
    # An attacker lowers the baselines (a smaller measured loss and drawdown) and moves the day.
    redis.set(host.store.state_key, json.dumps({"day": "2026-11-30", "day_start_equity_usd": 10.0,
                                                "peak_equity_usd": 10.0}))
    result = host.store.sync()
    assert result["state_rejected"] is True
    assert result["state"] == {"day": "2026-11-29", "day_start_equity_usd": 1000.0, "peak_equity_usd": 1200.0}
    assert host.store.read_state() == result["state"]  # rewritten, signed


def test_a_signed_guard_state_is_merged_conservatively(tmp_path, redis):
    host = Host(tmp_path / "a", redis)
    host.state_path.write_text(json.dumps({"day": "2026-11-29", "day_start_equity_usd": 1000.0,
                                           "peak_equity_usd": 1000.0}), encoding="utf-8")
    redis.set(host.store.state_key, host.store.signed(host.store.state_key, {
        "day": "2026-11-29", "day_start_equity_usd": 1100.0, "peak_equity_usd": 1300.0}))
    state = host.store.sync()["state"]
    assert state["day_start_equity_usd"] == 1100.0 and state["peak_equity_usd"] == 1300.0


def test_a_signature_binds_the_record_to_its_key(tmp_path, redis):
    host = Host(tmp_path / "a", redis)
    record = host.store.signed(host.store.state_key, {"day": "d", "peak_equity_usd": 1.0})
    redis.set(host.store.halt_key, record)  # copied to another key
    _, ok, _ = host.store._read_halt_record()
    assert not ok


def test_strict_mode_needs_the_safety_key(tmp_path, redis, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.delenv("SAFETY_STATE_KEY_FILE", raising=False)
    monkeypatch.delenv("SAFETY_STATE_KEY", raising=False)
    with pytest.raises(SafetyKeyError, match="SAFETY_STATE_KEY_FILE"):
        safety_state_key()
    host = Host(tmp_path / "a", redis)
    assert host.store.sync_or_halt("takeover")["halt"] == "halted_unreadable"
    assert host.switch().is_halted()
    key = tmp_path / "safety.key"
    key.write_text("q" * 48, encoding="utf-8")
    key.chmod(0o600)
    monkeypatch.setenv("SAFETY_STATE_KEY_FILE", str(key))
    assert safety_state_key() == b"q" * 48
    key.chmod(0o644)
    with pytest.raises(SafetyKeyError):
        safety_state_key()


# --------------------------------------------------------------------------- Redis credentials


def _secret(tmp_path: Path, value: str) -> str:
    path = tmp_path / "redis_password"
    path.write_text(value + "\n", encoding="utf-8")
    path.chmod(0o600)
    return str(path)


def test_redis_url_gets_the_acl_user_and_password_from_a_secret_file(tmp_path):
    env = {"REDIS_USERNAME": "trader", "REDIS_PASSWORD_FILE": _secret(tmp_path, "p@ss/word")}
    assert redis_url_with_credentials("rediss://redis:6380/1?ssl_ca_certs=/run/secrets/ca", env) == \
        "rediss://trader:p%40ss%2Fword@redis:6380/1?ssl_ca_certs=/run/secrets/ca"
    assert redis_url_with_credentials("redis://redis:6379/1", {}) == "redis://redis:6379/1"
    with pytest.raises(SecretFileError, match="already carries credentials"):
        redis_url_with_credentials("redis://u:p@redis:6379/1", env)
    loose = Path(env["REDIS_PASSWORD_FILE"])
    loose.chmod(0o644)
    with pytest.raises(SecretFileError):
        redis_url_with_credentials("redis://redis:6379/1", env)


def test_the_lease_config_carries_the_credentials(tmp_path):
    env = {"TRADER_LEASE_BACKEND": "redis", "TRADER_LEASE_REDIS_URL": "redis://redis:6379/1",
           "REDIS_USERNAME": "trader", "REDIS_PASSWORD_FILE": _secret(tmp_path, "pw")}
    config = LeaseConfig.from_env(env)
    assert config.redis_url == "redis://trader:pw@redis:6379/1"
    assert "pw" not in repr(config)
    with pytest.raises(LeaseConfigError, match="Redis credentials"):
        LeaseConfig.from_env({**env, "REDIS_PASSWORD_FILE": str(tmp_path / "missing")})


# --------------------------------------------------------------------------- configuration


def _yaml(path: Path) -> Dict[str, Any]:
    class Loader(yaml.SafeLoader):
        pass

    for tag in ("!override", "!reset"):
        Loader.add_constructor(tag, lambda loader, node: loader.construct_sequence(node)
                               if isinstance(node, yaml.SequenceNode) else
                               (loader.construct_mapping(node) if isinstance(node, yaml.MappingNode)
                                else loader.construct_scalar(node)))
    return yaml.load(path.read_text(encoding="utf-8"), Loader=Loader)


def test_redis_is_on_an_internal_network_the_edge_cannot_reach():
    base = _yaml(ROOT / "deploy/docker/compose.yaml")
    assert base["networks"]["internal"]["internal"] is True
    assert base["services"]["redis"]["networks"] == ["internal"]
    # Development (file event bus): the watchers stay off the internal network.
    assert "internal" not in base["services"]["watchers"]["networks"]
    for name in ("trader", "backend"):
        assert "internal" in base["services"][name]["networks"], name
    for overlay in ("deploy/docker/compose.production.yaml", "deploy/stages/compose.staging.yaml"):
        services = _yaml(ROOT / overlay)["services"]
        assert services["signer"]["networks"] == ["internal"], overlay
        for name in ("caddy", "oauth2-proxy"):
            assert "internal" not in (services.get(name, {}).get("networks") or []), (overlay, name)
        # REL-01: the watchers publish to the Redis event stream, as the
        # narrow `watchers` ACL user (append to agent-trader:events only).
        watchers = services["watchers"]
        assert "internal" in watchers["networks"], overlay
        assert watchers["environment"]["REDIS_USERNAME"] == "watchers", overlay
        assert "--aclfile" in services["redis"]["command"], overlay


def test_the_watchers_acl_user_can_only_append_events():
    acl = (ROOT / "deploy/docker/redis/users.acl.example").read_text(encoding="utf-8")
    line = next(item for item in acl.splitlines() if item.startswith("user watchers "))
    assert "~agent-trader:events " in line + " " and "~agent-trader:events:published:*" in line
    assert "-@all" in line and "+xadd" in line
    for forbidden in ("~*", "~agent-trader:*", "+del", "+@all", "+xreadgroup", "+eval"):
        assert forbidden not in line.split(), forbidden


def test_production_redis_is_tls_only_with_acl_users():
    production = _yaml(ROOT / "deploy/docker/compose.production.yaml")
    assert production["x-prod-env"]["TRADER_LEASE_REDIS_URL"].startswith("rediss://")
    command = production["services"]["redis"]["command"]
    assert command[command.index("--port") + 1] == "0" and "--tls-port" in command
    trader_env = production["services"]["trader"]["environment"]
    assert trader_env["REDIS_USERNAME"] == "trader" and trader_env["REDIS_PASSWORD_FILE"].startswith("/run/secrets/")
    example = (ROOT / "config/production.env.example").read_text(encoding="utf-8")
    assert "TRADER_LEASE_REDIS_URL=rediss://" in example and "REDIS_PASSWORD_FILE=" in example
    assert "SAFETY_STATE_KEY_FILE=" in example
    acl = (ROOT / "deploy/docker/redis/users.acl.example").read_text(encoding="utf-8")
    assert "user default off" in acl


def test_the_acl_example_is_accepted_by_redis_and_enforced(tmp_path):
    server = shutil.which("redis-server")
    client = shutil.which("redis-cli")
    if not server or not client:
        pytest.skip("redis-server is not installed")
    import hashlib
    import socket
    import time

    digest = hashlib.sha256(b"pw").hexdigest()
    lines = []
    for line in (ROOT / "deploy/docker/redis/users.acl.example").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            import re

            lines.append(re.sub(r"<sha256 of [^>]*>", digest, line))
    acl = tmp_path / "users.acl"
    acl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen([server, "--port", str(port), "--bind", "127.0.0.1", "--aclfile", str(acl),
                                "--dir", str(tmp_path), "--save", "", "--appendonly", "no"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        def cli(*args: str, user: Optional[str] = None) -> str:
            env = {**os.environ, "REDISCLI_AUTH": "pw"} if user else dict(os.environ)
            command = [client, "-p", str(port)] + (["--user", user] if user else []) + list(args)
            return subprocess.run(command, capture_output=True, text=True, env=env, timeout=10).stdout.strip()

        for _ in range(50):
            if cli("ping", user="healthcheck") == "PONG":
                break
            time.sleep(0.1)
        assert cli("ping", user="healthcheck") == "PONG"
        assert "NOAUTH" in cli("get", "agent-trader:safety:x") or cli("get", "agent-trader:safety:x") == ""
        assert cli("-n", "1", "set", "agent-trader:safety:x", "1", user="trader") == "OK"
        assert "NOPERM" in cli("-n", "1", "set", "agent-trader:lease:x", "1", user="signer")
        assert "NOPERM" in cli("-n", "1", "get", "agent-trader:safety:x", user="signer")
        assert "NOPERM" in cli("flushall", user="trader")
    finally:
        process.terminate()
        process.wait(timeout=10)
