from __future__ import annotations

import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


_TESTS_DIR = Path(__file__).resolve().parent


def pytest_collection_modifyitems(config, items):
    # Every web_trade backend test is offline; tag them for `-m unit`.
    for item in items:
        if _TESTS_DIR in Path(item.path).resolve().parents:
            item.add_marker(pytest.mark.unit)


@pytest.fixture(autouse=True)
def _isolated_risk_guard(tmp_path, tmp_path_factory, monkeypatch):
    # An unset environment is strict (market_agent.security.environment); the
    # suite runs relaxed unless a test sets production or live trading itself.
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "test")
    key_file = tmp_path_factory.mktemp("journal-key") / "order_journal.key"
    key_file.write_text("k" * 48, encoding="utf-8")
    key_file.chmod(0o600)
    monkeypatch.setenv("ORDER_JOURNAL_KEY_FILE", str(key_file))
    for name in (
        "RISK_MAX_LEVERAGE",
        "RISK_MAX_POSITION_NOTIONAL_TO_EQUITY",
        "RISK_DAILY_LOSS_LIMIT_RATIO",
        "RISK_MAX_DRAWDOWN_RATIO",
        "RISK_MAX_RISK_ORDERS_PER_MINUTE",
    ):
        monkeypatch.setenv(name, "0")
    monkeypatch.setenv("TRADING_HALT_PATH", str(tmp_path / "trading_halt.json"))
    monkeypatch.setenv("RISK_GUARD_STATE_PATH", str(tmp_path / "risk_guard_state.json"))
    monkeypatch.delenv("TRADING_HALTED", raising=False)
    monkeypatch.setenv("RISK_STOP_PLACEMENT_RETRY_DELAY_SECONDS", "0")
    monkeypatch.setenv("HYPERLIQUID_AMBIGUOUS_ORDER_RECHECK_SECONDS", "0")
    # The executor journals every order (SEC-06); keep the journal out of the tree.
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(tmp_path / "journal" / "orders.jsonl"))
    monkeypatch.setenv("SECURITY_DRILL_REGISTRY_PATH", str(tmp_path / "drills.json"))
    monkeypatch.setenv("SECURITY_VERDICT_LOG", str(tmp_path / "verdicts.jsonl"))
    monkeypatch.setenv("SECURITY_DRILL_GATEWAY_LOG", str(tmp_path / "gateway_rejections.jsonl"))
