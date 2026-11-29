from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest


def _use_real_openai() -> bool:
    return os.environ.get("RUN_REAL_OPENAI_TESTS", "").strip().lower() in {"1", "true", "yes", "on"}


def _resolve_target_module_path() -> Path:
    env_path = os.environ.get("TARGET_MODULE_PATH", "").strip()
    if env_path:
        path = Path(env_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"TARGET_MODULE_PATH does not exist: {path}")
        return path

    candidates = [
        Path(__file__).resolve().parents[1] / "unified_market_agent.py",
        Path(__file__).resolve().parents[2] / "unified_market_agent.py",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        "Could not find unified_market_agent.py automatically. "
        "Either unzip this bundle next to unified_market_agent.py, or set TARGET_MODULE_PATH=/absolute/path/to/unified_market_agent.py"
    )


def _load_target_module():
    target_path = _resolve_target_module_path()
    module_name = "unified_market_agent_under_test"

    if module_name in sys.modules:
        return sys.modules[module_name]

    if not _use_real_openai() and "openai" not in sys.modules:
        fake_openai = types.ModuleType("openai")
        fake_openai.OpenAI = object
        sys.modules["openai"] = fake_openai

    spec = importlib.util.spec_from_file_location(module_name, target_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to build import spec for {target_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def uma():
    return _load_target_module()


_LEGACY_RISK_GUARD_ENV = {
    # Legacy executor tests predate the pre-trade guard and assert exchange-level
    # behaviour, so caps are switched off here. The guard has its own tests in
    # test_execution_risk_guard.py, which build their limits explicitly.
    "RISK_MAX_LEVERAGE": "0",
    "RISK_MAX_POSITION_NOTIONAL_TO_EQUITY": "0",
    "RISK_DAILY_LOSS_LIMIT_RATIO": "0",
    "RISK_MAX_DRAWDOWN_RATIO": "0",
    "RISK_MAX_RISK_ORDERS_PER_MINUTE": "0",
}


@pytest.fixture(autouse=True)
def _isolated_risk_guard(tmp_path, tmp_path_factory, monkeypatch):
    # An unset environment is strict (market_agent.security.environment); the
    # suite runs relaxed unless a test sets production or live trading itself.
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "test")
    # Strict processes (ENABLE_LIVE_TRADING=true tests) need a signed journal.
    key_file = tmp_path_factory.mktemp("journal-key") / "order_journal.key"
    key_file.write_text("k" * 48, encoding="utf-8")
    key_file.chmod(0o600)
    monkeypatch.setenv("ORDER_JOURNAL_KEY_FILE", str(key_file))
    for name, value in _LEGACY_RISK_GUARD_ENV.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("TRADING_HALT_PATH", str(tmp_path / "trading_halt.json"))
    monkeypatch.setenv("RISK_GUARD_STATE_PATH", str(tmp_path / "risk_guard_state.json"))
    monkeypatch.delenv("TRADING_HALTED", raising=False)
    monkeypatch.setenv("RISK_STOP_PLACEMENT_RETRY_DELAY_SECONDS", "0")
    monkeypatch.setenv("HYPERLIQUID_AMBIGUOUS_ORDER_RECHECK_SECONDS", "0")
    # Legacy executor tests run with ENABLE_LIVE_TRADING=true against a mocked
    # exchange and with the caps above switched off, which only the dev policy
    # preset allows (SEC-13). The rule that live trading needs a non-dev preset
    # is tested in test_sec_policy_loader.py, which switches it back on.
    from market_agent.security import policy as security_policy

    monkeypatch.delenv("SECURITY_POLICY_PRESET", raising=False)
    monkeypatch.setattr(security_policy, "LIVE_TRADING_REQUIRES_NON_DEV_PRESET", False)
    # The shipped testnet/shadow/live releases await a second approver, so a
    # strict process refuses them (SEC-13 runtime check). Tests of other strict
    # behaviour load them anyway; test_p7_policy_approval_*.py switches it on.
    monkeypatch.setattr(security_policy, "REQUIRE_LOOSENING_APPROVAL", False)


@pytest.fixture(autouse=True)
def _bound_test_trace():
    # Strict processes refuse a risk increase with no trace bound (SEC-18). The
    # legacy executor tests call the executor directly, outside any event, so
    # each test runs under its own trace; test_review3_exec_trace.py covers the
    # untraced refusal by clearing it.
    from market_agent.ops import structured_logging

    token = structured_logging.set_trace_id("pytest-" + structured_logging.new_trace_id())
    yield
    structured_logging.reset_trace_id(token)


@pytest.fixture
def no_bound_trace(_bound_test_trace):
    """For tests about the unbound state: clears the suite's default trace."""
    from market_agent.ops import structured_logging

    token = structured_logging.set_trace_id("")
    yield
    structured_logging.reset_trace_id(token)


_RUNTIME_PATH_ENV = {
    # Production defaults are repo-relative ``runtime/*.sqlite3`` paths. Tests
    # must never write into the working tree, so each store goes to tmp_path.
    "MARKET_AGENT_DATABASE_PATH": "market_agent_backend.sqlite3",
    "MARKET_AGENT_PROMPT_REGISTRY_PATH": "prompt_releases.sqlite3",
    "MARKET_AGENT_AUDIT_DATABASE_PATH": "workflow_audit.sqlite3",
    "MARKET_AGENT_MEMORY_DATABASE_PATH": "workflow_memory.sqlite3",
    # Phase 3 security stores (SEC-06, SEC-07, SEC-18).
    "ORDER_JOURNAL_PATH": "journal/orders.jsonl",
    "SECURITY_INCIDENT_DB": "security/incidents.sqlite3",
    "SECURITY_DRILL_REGISTRY_PATH": "security/drills.json",
    "SECURITY_AUDIT_LOG_PATH": "security/api_audit.jsonl",
    "SECURITY_VERDICT_LOG": "security/verdicts.jsonl",
    "SECURITY_DRILL_GATEWAY_LOG": "security/drills/gateway_rejections.jsonl",
    "SECURITY_MEMORY_QUARANTINE_PATH": "security/memory_quarantine.jsonl",
}


# Repo-relative ``logs/*`` defaults of the trader and its engine (CI fails when
# the suite leaves a top-level logs/ behind).
_LOGS_PATH_ENV = {
    "HELPER_MARKET_MAINLINE_LATEST_PATH": "latest_helper_market_mainline.json",
    "HELPER_MATERIALLY_NEW_FIRST_EVENTS_PATH": "helper_materially_new_first_events.jsonl",
    "PLAYBOOK_AUDIT_LOG_PATH": "unified_market_agent_audit.jsonl",
    "PLAYBOOK_STATUS_LOG_PATH": "unified_market_agent_status.jsonl",
}


@pytest.fixture(autouse=True)
def _isolated_runtime_paths(tmp_path, monkeypatch):
    runtime_dir = tmp_path / "runtime"
    for name, filename in _RUNTIME_PATH_ENV.items():
        monkeypatch.setenv(name, str(runtime_dir / filename))
    # The Ingest Sentinel's quarantine store (SEC-02) also goes to tmp_path; the
    # process-wide sentinel is rebuilt per test so it picks the path up.
    monkeypatch.setenv("SECURITY_QUARANTINE_PATH", str(runtime_dir / "security" / "quarantine.jsonl"))
    # The engine (market_agent/agent_runtime.py) creates the parent directory
    # of its helper files at construction; their defaults are under ./logs.
    logs_dir = tmp_path / "logs"
    for name, filename in _LOGS_PATH_ENV.items():
        monkeypatch.setenv(name, str(logs_dir / filename))
    from market_agent.security.ingest_sentinel import set_default_sentinel

    set_default_sentinel(None)
    yield
    set_default_sentinel(None)


_TESTS_DIR = Path(__file__).resolve().parent


def _skip_reasons(item) -> str:
    reasons = []
    for marker in item.iter_markers("skipif"):
        reasons.append(str(marker.kwargs.get("reason", "")))
    return " ".join(reasons)


def pytest_collection_modifyitems(config, items):
    """Tag each test in this bundle with exactly one suite marker.

    live_provider: needs RUN_REAL_OPENAI_TESTS and real model credentials.
    live_testnet: needs RUN_REAL_HYPERLIQUID_* and a funded testnet account.
    replay: deterministic replays of recorded sessions.
    unit: everything else (offline, no network).
    """
    for item in items:
        path = Path(item.path).resolve()
        if _TESTS_DIR not in path.parents:
            continue
        reasons = _skip_reasons(item)
        if "RUN_REAL_OPENAI" in reasons:
            item.add_marker(pytest.mark.live_provider)
        elif "RUN_REAL_HYPERLIQUID" in reasons:
            item.add_marker(pytest.mark.live_testnet)
        elif "replay" in path.name:
            item.add_marker(pytest.mark.replay)
        else:
            item.add_marker(pytest.mark.unit)
