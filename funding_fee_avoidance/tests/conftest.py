from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


_TESTS_DIR = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config, items):
    # Every funding_fee_avoidance test is offline; tag them for `-m unit`.
    for item in items:
        if _TESTS_DIR in Path(item.path).resolve().parents:
            item.add_marker(pytest.mark.unit)


@pytest.fixture(autouse=True)
def _isolated_gateway_state(tmp_path, monkeypatch):
    # The hedge executor goes through the execution gateway, which writes the
    # guard state, the halt and the order journal. Keep them in tmp_path and
    # run relaxed (an unset environment is strict).
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "test")
    monkeypatch.setenv("TRADING_HALT_PATH", str(tmp_path / "trading_halt.json"))
    monkeypatch.setenv("RISK_GUARD_STATE_PATH", str(tmp_path / "risk_guard_state.json"))
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(tmp_path / "journal" / "orders.jsonl"))
    monkeypatch.setenv("HYPERLIQUID_AMBIGUOUS_ORDER_RECHECK_SECONDS", "0")
    for name in (
        "TRADING_HALTED",
        "SECURITY_POLICY_PRESET",
        "TRADER_LEASE_BACKEND",
        "ORDER_JOURNAL_ANCHOR_PATH",
        "ORDER_JOURNAL_SHIP_CURSOR_PATH",
        "ORDER_JOURNAL_KEY_FILE",
        "ORDER_JOURNAL_ENABLED",
        "ENABLE_LIVE_TRADING",
        "HL_SIGNER",
        "FUNDING_HEDGE_SIGNER",
        "FUNDING_HEDGE_SECRET_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in list(os.environ):
        if name.startswith("RISK_") and name != "RISK_GUARD_STATE_PATH":
            monkeypatch.delenv(name, raising=False)
