"""Phase 7: the systemd units run the signer split and the shared halt directory safely."""

from __future__ import annotations

import re
import shlex
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
UNITS = ROOT / "deploy" / "systemd"
SAFETY_DIR = "/opt/agent-trader/safety"


def _unit(name: str) -> str:
    return (UNITS / name).read_text(encoding="utf-8")


def _values(text: str, key: str) -> list[str]:
    return [line.split("=", 1)[1] for line in text.splitlines() if line.startswith(key + "=")]


def _env_file(path: Path) -> dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines()
                if line and not line.startswith("#"))


def test_signer_refuses_to_start_without_allowed_uids():
    unit = _unit("agent-trader-signer.service")
    assert not re.search(r"^Environment=HL_SIGNER_ALLOWED_UIDS=\s*$", unit, re.M)
    assert "systemctl edit agent-trader-signer" in unit
    guard = next(line for line in _values(unit, "ExecStartPre") if "HL_SIGNER_ALLOWED_UIDS" in line)
    # systemd turns $$ into $; the rest is one /bin/sh -c argument.
    argv = shlex.split(guard.replace("$$", "$"))
    assert argv[:2] == ["/bin/sh", "-c"]
    sh = "/bin/sh" if Path("/bin/sh").exists() else None
    if sh is None:
        pytest.skip("no /bin/sh")
    empty = subprocess.run(argv, env={"HL_SIGNER_ALLOWED_UIDS": ""}, capture_output=True, text=True)
    assert empty.returncode != 0 and "HL_SIGNER_ALLOWED_UIDS is empty" in empty.stderr
    unset = subprocess.run(argv, env={}, capture_output=True, text=True)
    assert unset.returncode != 0
    set_uid = subprocess.run(argv, env={"HL_SIGNER_ALLOWED_UIDS": "998"}, capture_output=True, text=True)
    assert set_uid.returncode == 0
    # The guard runs before the daemon's own --check.
    starts = _values(unit, "ExecStartPre")
    assert starts.index(guard) < next(i for i, line in enumerate(starts) if "--check" in line)


def test_signer_keeps_its_own_key_and_journal_whatever_the_environment_file_says():
    unit = _unit("agent-trader-signer.service")
    for line in _values(unit, "ExecStartPre")[1:] + _values(unit, "ExecStart"):
        assert line.startswith("/usr/bin/env ")
        assert "HL_SECRET_KEY_FILE=%d/hl_api_wallet_key" in line
        assert "ORDER_JOURNAL_PATH=/var/lib/agent-trader-signer/" in line
        assert "ORDER_JOURNAL_KEY_FILE=%d/signer_journal_key" in line
    assert "User=agent-trader-signer" in unit and "Group=agent-trader-sign" in unit
    assert SAFETY_DIR in " ".join(_values(unit, "ReadOnlyPaths"))
    assert "HL_SIGNER_SOCKET_GROUP=agent-trader-sign" in unit


def test_trader_holds_no_key_and_shares_the_halt_directory():
    unit = _unit("agent-trader-trader.service")
    assert "LoadCredential=" not in unit
    assert "HL_SIGNER=remote" in unit and "SupplementaryGroups=agent-trader-sign" in unit
    assert "HL_SECRET_KEY_FILE" in " ".join(_values(unit, "UnsetEnvironment"))
    for name in ("agent-trader-trader.service", "agent-trader-backend.service", "agent-trader-watchtower.service"):
        assert SAFETY_DIR in " ".join(_values(_unit(name), "ReadWritePaths")), name


def test_halt_file_and_guard_state_are_in_the_shared_directory():
    env = _env_file(ROOT / "config" / "production.env.example")
    assert env["TRADING_HALT_PATH"].startswith(SAFETY_DIR + "/")
    assert env["RISK_GUARD_STATE_PATH"].startswith(SAFETY_DIR + "/")
    readme = (ROOT / "deploy" / "README.md").read_text(encoding="utf-8")
    assert f"-g agent-trader-sign -m 2750 {SAFETY_DIR}" in readme
    assert "usermod -aG agent-trader-sign agent-trader" in readme


def test_every_unit_loads_the_stage_overlay_after_the_base():
    for path in sorted(UNITS.glob("*.service")):
        files = _values(path.read_text(encoding="utf-8"), "EnvironmentFile")
        if "/etc/agent-trader/agent-trader.env" not in files:
            continue
        assert files.index("-/etc/agent-trader/stage.env") == files.index("/etc/agent-trader/agent-trader.env") + 1, path.name


def test_backend_binds_loopback():
    assert "Environment=MARKET_AGENT_API_HOST=127.0.0.1" in _unit("agent-trader-backend.service")
    assert _env_file(ROOT / "config" / "production.env.example")["MARKET_AGENT_API_HOST"] == "127.0.0.1"
