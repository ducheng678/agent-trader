"""systemd LoadCredential= mode for the signing-key file, and the strict rule elsewhere."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from market_agent.execution import key_custody
from market_agent.execution.key_custody import load_signing_key
from market_agent.runtime_config import RuntimeConfigError, validate_live_runtime_config

KEY = "0x" + "11" * 32


def _write(path: Path, mode: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(KEY + "\n", encoding="utf-8")
    path.chmod(mode)
    return path


@pytest.fixture
def credentials_dir(tmp_path) -> Path:
    directory = tmp_path / "credentials"
    directory.mkdir(mode=0o700)
    return directory


@pytest.fixture
def foreign_owner(monkeypatch):
    """Pretend the trader runs as a different uid than the file's owner (root-owned credential)."""
    real_uid = os.getuid()
    monkeypatch.setattr(key_custody.os, "getuid", lambda: real_uid + 4242)


@pytest.mark.parametrize("mode", [0o400, 0o440])
def test_credentials_directory_accepts_read_only_file_of_any_owner(credentials_dir, foreign_owner, mode):
    key = _write(credentials_dir / "hl_api_wallet_key", mode)
    env = {"HL_SECRET_KEY_FILE": str(key), "CREDENTIALS_DIRECTORY": str(credentials_dir)}
    assert load_signing_key(env) == KEY


@pytest.mark.parametrize(
    "mode,match",
    [(0o640, "writable"), (0o600, "writable"), (0o444, "others"), (0o404, "others")],
)
def test_credentials_directory_still_refuses_writable_or_world_readable(credentials_dir, mode, match):
    key = _write(credentials_dir / "hl_api_wallet_key", mode)
    env = {"HL_SECRET_KEY_FILE": str(key), "CREDENTIALS_DIRECTORY": str(credentials_dir)}
    with pytest.raises(RuntimeError, match=match):
        load_signing_key(env)


def test_outside_credentials_directory_the_strict_rule_applies(tmp_path, credentials_dir, foreign_owner):
    key = _write(tmp_path / "elsewhere" / "hl.key", 0o440)
    env = {"HL_SECRET_KEY_FILE": str(key), "CREDENTIALS_DIRECTORY": str(credentials_dir)}
    with pytest.raises(RuntimeError, match="chmod 600"):
        load_signing_key(env)
    key.chmod(0o600)
    with pytest.raises(RuntimeError, match="not owned"):
        load_signing_key(env)


def test_without_credentials_directory_a_0440_file_is_refused(credentials_dir):
    key = _write(credentials_dir / "hl_api_wallet_key", 0o440)
    with pytest.raises(RuntimeError, match="chmod 600"):
        load_signing_key({"HL_SECRET_KEY_FILE": str(key)})


def test_path_escaping_credentials_directory_is_strict(tmp_path, credentials_dir, foreign_owner):
    outside = _write(tmp_path / "outside.key", 0o400)
    sneaky = credentials_dir / ".." / "outside.key"
    env = {"HL_SECRET_KEY_FILE": str(sneaky), "CREDENTIALS_DIRECTORY": str(credentials_dir)}
    assert outside.exists()
    with pytest.raises(RuntimeError, match="not owned"):
        load_signing_key(env)


def test_symlink_out_of_credentials_directory_is_strict(tmp_path, credentials_dir, foreign_owner):
    outside = _write(tmp_path / "outside.key", 0o400)
    (credentials_dir / "hl_api_wallet_key").symlink_to(outside)
    env = {"HL_SECRET_KEY_FILE": str(credentials_dir / "hl_api_wallet_key"), "CREDENTIALS_DIRECTORY": str(credentials_dir)}
    with pytest.raises(RuntimeError, match="not owned"):
        load_signing_key(env)


def _live_env(key: Path, **extra: str) -> dict:
    env = {
        "HL_ACCOUNT_ADDRESS": "0x" + "ab" * 20,
        "OPENAI_API_KEY": "sk-test",
        "ENABLE_LIVE_TRADING": "true",
        "HYPERLIQUID_NETWORK": "testnet",
        "HL_SECRET_KEY_FILE": str(key),
        "HL_REQUIRE_KEY_FILE": "true",
    }
    env.update(extra)
    return env


def test_startup_config_check_uses_the_same_rule(credentials_dir, foreign_owner):
    key = _write(credentials_dir / "hl_api_wallet_key", 0o440)
    problems: list = []
    from market_agent import runtime_config

    runtime_config._check_key_file(str(key), problems, {"CREDENTIALS_DIRECTORY": str(credentials_dir)})
    assert problems == []
    runtime_config._check_key_file(str(key), problems, {})
    assert any("chmod 600" in problem for problem in problems)
    assert any("not owned" in problem for problem in problems)


def test_startup_config_check_rejects_writable_credential(tmp_path, credentials_dir):
    key = _write(credentials_dir / "hl_api_wallet_key", 0o600)
    with pytest.raises(RuntimeConfigError, match="writable"):
        validate_live_runtime_config(
            _live_env(key, CREDENTIALS_DIRECTORY=str(credentials_dir)), check_filesystem=True
        )
