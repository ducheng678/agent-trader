"""Phase 7 loose ends: secrets from owner-only files, the signer's own strict checks,
group-readable safety files, the funding bot's lease and the hedge journal's shipping."""

from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from market_agent.execution.key_custody import SecretFileError, secret_from_environment

HEDGE = "0x2222222222222222222222222222222222222222"
PRIMARY = "0x1111111111111111111111111111111111111111"


def _secret_file(tmp_path: Path, content: str = "s" * 40, mode: int = 0o600) -> Path:
    path = tmp_path / "secret"
    path.write_text(content + "\n", encoding="utf-8")
    path.chmod(mode)
    return path


# --------------------------------------------------------------------------- *_FILE secrets


def test_secret_comes_from_the_variable_or_an_owner_only_file(tmp_path):
    assert secret_from_environment({}, "X_SECRET", "X_SECRET_FILE") == ""
    assert secret_from_environment({"X_SECRET": " v "}, "X_SECRET", "X_SECRET_FILE") == "v"
    path = _secret_file(tmp_path)
    assert secret_from_environment({"X_SECRET_FILE": str(path)}, "X_SECRET", "X_SECRET_FILE") == "s" * 40


@pytest.mark.parametrize("problem", ["both", "group_readable", "missing", "empty", "directory"])
def test_unusable_secret_files_are_refused(tmp_path, problem):
    path = _secret_file(tmp_path)
    env: Dict[str, str] = {"X_SECRET_FILE": str(path)}
    if problem == "both":
        env["X_SECRET"] = "inline"
    elif problem == "group_readable":
        path.chmod(0o640)
    elif problem == "missing":
        env["X_SECRET_FILE"] = str(tmp_path / "absent")
    elif problem == "empty":
        path.write_text("\n", encoding="utf-8")
    else:
        env["X_SECRET_FILE"] = str(tmp_path)
    with pytest.raises(SecretFileError):
        secret_from_environment(env, "X_SECRET", "X_SECRET_FILE")


def test_every_secret_reader_accepts_the_file_variant(tmp_path, monkeypatch):
    from market_agent import approvals
    from market_agent.backend.settings import BackendSettings
    from market_agent.ops import budget_ledger

    dsn = _secret_file(tmp_path, "postgresql://u@db.internal/x")
    hook = tmp_path / "hook"
    hook.write_text("h" * 32, encoding="utf-8")
    hook.chmod(0o600)
    notifier = approvals.notifier_from_environment({
        "WORKFLOW_APPROVAL_NOTIFIER": "webhook", "WORKFLOW_APPROVAL_WEBHOOK_URL": "https://hooks.example.invalid/a",
        "WORKFLOW_APPROVAL_WEBHOOK_SECRET_FILE": str(hook)})
    assert isinstance(notifier, approvals.WebhookNotifier)
    monkeypatch.setenv("MARKET_AGENT_POSTGRES_DSN_FILE", str(dsn))
    monkeypatch.delenv("MARKET_AGENT_POSTGRES_DSN", raising=False)
    assert BackendSettings().postgres_dsn == "postgresql://u@db.internal/x"
    connected: list = []
    import psycopg

    monkeypatch.setattr(psycopg, "connect", lambda value: connected.append(value))
    monkeypatch.setattr(budget_ledger, "PostgresSpendLedger", lambda factory: factory())
    budget_ledger.ledger_from_environment({"LLM_BUDGET_BACKEND": "postgres", "MARKET_AGENT_POSTGRES_DSN_FILE": str(dsn)})
    assert connected == ["postgresql://u@db.internal/x"]


# --------------------------------------------------------------------------- signer


def test_strict_signer_refuses_to_start_without_allowed_uids(monkeypatch):
    from market_agent.execution.signer import daemon

    # No key is configured: the refusal comes before the key would be loaded.
    env = {"MARKET_AGENT_ENVIRONMENT": "production", "HYPERLIQUID_NETWORK": "testnet", "HL_SIGNER_ALLOWED_UIDS": " "}
    with pytest.raises(daemon.SignerConfigError, match="HL_SIGNER_ALLOWED_UIDS must list the trader's uid"):
        daemon.build_from_env(env)


def test_halt_file_and_shared_state_mirror_are_group_readable_not_world(tmp_path):
    from market_agent.execution.risk_guard import HaltSwitch, SharedSafetyState

    switch = HaltSwitch(tmp_path / "safety" / "trading_halt.json")
    switch.halt("investigating fills", actor="operator")
    assert stat.S_IMODE(os.stat(switch.path).st_mode) == 0o640
    # The signer (group member) reads the reason, not "unreadable, so halted".
    assert HaltSwitch(switch.path).status()["reason"] == "investigating fills"
    # The mirror of the shared halt and guard state written on another host.
    redis = FakeRedis()
    mirror = SharedSafetyState(redis, account_address=PRIMARY, network="testnet",
                               halt_path=tmp_path / "standby" / "trading_halt.json",
                               state_path=tmp_path / "standby" / "risk_guard_state.json")
    redis.set(mirror.halt_key, json.dumps({"reason": "halted on the leader", "actor": "operator"}))
    redis.set(mirror.state_key, mirror.signed(mirror.state_key, {"day": "2026-11-29",
                                                                 "day_start_equity_usd": 1000.0,
                                                                 "peak_equity_usd": 1200.0}))
    (tmp_path / "standby").mkdir()
    (tmp_path / "standby" / "risk_guard_state.json").write_text("{}", encoding="utf-8")
    assert mirror.sync()["halt"] == "mirrored_shared_halt"
    for name in ("trading_halt.json", "risk_guard_state.json"):
        assert stat.S_IMODE(os.stat(tmp_path / "standby" / name).st_mode) == 0o640, name


# --------------------------------------------------------------------------- funding bot lease


class FakeRedis:
    def __init__(self) -> None:
        self.data: Dict[str, str] = {}

    def get(self, key: str) -> Optional[str]:
        return self.data.get(key)

    def set(self, key: str, value: str, nx: bool = False, px: Optional[int] = None, **_: Any) -> bool:
        if nx and key in self.data:
            return False
        self.data[key] = value
        return True

    def incr(self, key: str) -> int:
        self.data[key] = str(int(self.data.get(key, "0")) + 1)
        return int(self.data[key])

    def pexpire(self, key: str, ttl: int) -> bool:
        return key in self.data

    def delete(self, key: str) -> None:
        self.data.pop(key, None)


def _config():
    from funding_fee_avoidance.config import StrategyConfig

    return StrategyConfig(symbols=("xyz:SKHX",), primary_account_address=PRIMARY, hedge_account_address=HEDGE,
                          hedge_account_kind="wallet", hip3_extra_fee_rate_known=True, execution_enabled=True,
                          network="testnet")


LEASE_ENV = {"TRADER_LEASE_BACKEND": "redis", "TRADER_LEASE_REDIS_URL": "redis://lease.internal:6379/1",
             "TRADER_LEASE_WAIT_POLL_SECONDS": "0.05"}


def test_funding_bot_holds_its_own_lease_keyed_by_the_hedge_account(monkeypatch):
    from funding_fee_avoidance.__main__ import (
        HedgeLeaseLost,
        _check_hedge_lease,
        acquire_hedge_lease,
        release_hedge_lease,
    )
    from market_agent.execution import lease

    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.setenv("TRADER_LEASE_BACKEND", "redis")
    # Strict mode with a lease backend and no lease: a hedge open is refused.
    assert lease.fencing_decision(True).code == "lease_not_held"
    redis = FakeRedis()
    held = acquire_hedge_lease(_config(), env=LEASE_ENV, client=redis)
    try:
        assert held.key == lease.lease_key(HEDGE, "testnet") != lease.lease_key(PRIMARY, "testnet")
        assert held.token == 1 and lease.active_lease() is held
        assert lease.fencing_decision(True) is None  # hedge opens may go out
        # A second funding bot waits as a standby and places nothing.
        stop = threading.Event()
        stop.set()
        assert acquire_hedge_lease(_config(), env=LEASE_ENV, client=redis, stop=stop) is None
        assert lease.active_lease() is held
        # A newer fencing token (a takeover) makes the old holder lost: it stops.
        redis.data[held.fence_key] = "2"
        assert held.renew() == lease.LOST
        with pytest.raises(HedgeLeaseLost):
            _check_hedge_lease(held)
        assert lease.fencing_decision(False) is not None  # a lost lease refuses even closes
    finally:
        release_hedge_lease(held)
    assert lease.active_lease() is None


def test_no_lease_backend_means_no_lease():
    from funding_fee_avoidance.__main__ import acquire_hedge_lease

    assert acquire_hedge_lease(_config(), env={}) is None


# --------------------------------------------------------------------------- hedge journal shipping


def test_journal_ship_and_verify_include_the_hedge_journal(tmp_path, monkeypatch, capsys):
    from market_agent.execution import order_journal
    from market_agent.execution.__main__ import main

    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(tmp_path / "journal" / "orders.jsonl"))
    monkeypatch.setenv("FUNDING_HEDGE_ACCOUNT_ADDRESS", HEDGE)
    ship_dir = tmp_path / "ship"
    monkeypatch.setenv("ORDER_JOURNAL_SHIP_DIR", str(ship_dir))
    hedge = order_journal.hedge_journal_from_env()
    assert hedge.path.name == f"orders.{HEDGE.lower()}.jsonl"
    hedge.append("note", {"hedge": "open"})
    hedge.append("note", {"hedge": "close"})

    assert main(["journal", "ship"]) == 0
    shipped = json.loads(capsys.readouterr().out)
    assert shipped["ok"] is True and shipped["hedge"]["shipped"] == 2
    assert (ship_dir / hedge.path.name).exists()

    assert main(["journal", "verify", "--journal", "hedge", "--against", str(ship_dir)]) == 0
    verified = json.loads(capsys.readouterr().out)
    assert verified["journal"] == "hedge" and verified["ok"] is True and verified["entries"] == 2

    # A rewritten hedge entry fails verification against the off-host copy.
    lines = hedge.path.read_text(encoding="utf-8").splitlines()
    lines[0] = lines[0].replace('"open"', '"OPEN"')
    hedge.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert main(["journal", "verify", "--journal", "hedge", "--against", str(ship_dir)]) == 1
