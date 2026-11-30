"""Every Redis client reads the ACL user and password file (review 7, H3 follow-up)."""

from __future__ import annotations

import os

import pytest


@pytest.fixture()
def password_file(tmp_path):
    path = tmp_path / "redis.password"
    path.write_text("s3cret-pass\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return path


class _FakeRedisModule:
    def __init__(self):
        self.urls = []

    class _Client:
        def ping(self):
            return True

    class Redis:  # noqa: D106 - mirrors redis.Redis.from_url
        module = None

        @classmethod
        def from_url(cls, url, **kwargs):
            cls.module.urls.append(url)
            return _FakeRedisModule._Client()


def _install(monkeypatch):
    import sys

    fake = _FakeRedisModule()
    _FakeRedisModule.Redis.module = fake
    monkeypatch.setitem(sys.modules, "redis", fake)
    return fake


def test_event_bus_client_uses_the_password_file(monkeypatch, password_file):
    from market_agent.ingest import event_bus

    fake = _install(monkeypatch)
    env = {"EVENT_BUS_REDIS_URL": "redis://redis:6379/2", "REDIS_USERNAME": "trader",
           "REDIS_PASSWORD_FILE": str(password_file)}
    event_bus.redis_client_from_env(env)
    assert fake.urls == ["redis://trader:s3cret-pass@redis:6379/2"]


def test_signer_fence_uses_the_password_file(monkeypatch, password_file):
    from market_agent.execution.signer import fencing

    fake = _install(monkeypatch)
    env = {"TRADER_LEASE_BACKEND": "redis", "TRADER_LEASE_REDIS_URL": "rediss://redis:6380/1",
           "REDIS_USERNAME": "signer", "REDIS_PASSWORD_FILE": str(password_file),
           "HL_ACCOUNT_ADDRESS": "0x" + "1" * 40, "HYPERLIQUID_NETWORK": "testnet"}
    checker = next(getattr(fencing, name) for name in dir(fencing)
                   if hasattr(getattr(fencing, name), "from_env") and isinstance(getattr(fencing, name), type))
    checker.from_env(env)
    assert fake.urls == ["rediss://signer:s3cret-pass@redis:6380/1"]


def test_backend_settings_use_the_password_file(monkeypatch, password_file):
    from market_agent.backend.settings import BackendSettings

    monkeypatch.setenv("MARKET_AGENT_REDIS_URL", "redis://redis:6379/0")
    monkeypatch.setenv("REDIS_USERNAME", "backend")
    monkeypatch.setenv("REDIS_PASSWORD_FILE", str(password_file))
    assert BackendSettings().redis_url == "redis://backend:s3cret-pass@redis:6379/0"
