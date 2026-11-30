"""ENG-07: the split modules keep their old import paths, and no new module grows past the size cap."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPLIT_PACKAGES = ("market_agent/execution/gateway", "market_agent/risk_engine", "market_agent/risk_session",
                  "market_agent/execution_loop", "market_agent/materialization")
MAX_MODULE_LINES = 1500
# The orchestration modules left behind; they may only shrink.
ORCHESTRATION_CAPS = {
    "market_agent/exchange.py": 100,
    "market_agent/agent_risk_session.py": 2000,
    "market_agent/agent_execution_loop.py": 900,
    "market_agent/agent_materialization.py": 600,
}


@pytest.mark.parametrize("package", SPLIT_PACKAGES)
def test_split_modules_stay_under_the_size_cap(package):
    modules = sorted((ROOT / package).glob("*.py"))
    assert modules, package
    for path in modules:
        lines = len(path.read_text(encoding="utf-8").splitlines())
        assert lines <= MAX_MODULE_LINES, f"{path.relative_to(ROOT)} has {lines} lines; split it further"


@pytest.mark.parametrize(("path", "cap"), sorted(ORCHESTRATION_CAPS.items()))
def test_orchestration_modules_do_not_grow_back(path, cap):
    assert len((ROOT / path).read_text(encoding="utf-8").splitlines()) <= cap


def test_exchange_compatibility_names_are_the_gateway_objects():
    from market_agent import exchange
    from market_agent.execution import gateway
    from market_agent.execution.gateway import journal, orders, rest_reader

    assert exchange.HyperliquidExecutor is orders.HyperliquidExecutor is gateway.HyperliquidExecutor
    assert exchange.HyperliquidRestReader is rest_reader.HyperliquidRestReader
    assert exchange._journaled is journal._journaled
    assert exchange._journal_logger.name == "market_agent.exchange.journal"  # log routing unchanged


def test_assigning_the_compat_process_epoch_still_reaches_reconciliation(monkeypatch):
    from market_agent import exchange
    from market_agent.execution.gateway import reconciliation

    assert reconciliation._process_started_epoch() == reconciliation._PROCESS_STARTED_EPOCH
    later = time.time() + 123.0
    monkeypatch.setattr(exchange, "_PROCESS_STARTED_EPOCH", later)
    assert reconciliation._process_started_epoch() == later


def test_mixin_layers_resolve_through_the_orchestration_classes():
    from market_agent.agent_execution_loop import ExecutionLoopMixin
    from market_agent.agent_materialization import MaterializationMixin
    from market_agent.agent_risk_session import RiskSessionMixin, bound_origin_trace, origin_trace_of
    from market_agent.execution_loop import ExecutionLoopPartsMixin
    from market_agent.materialization import MaterializationPartsMixin
    from market_agent.risk_engine import RiskEngineMixin
    from market_agent.risk_engine import origin_trace

    assert issubclass(RiskSessionMixin, RiskEngineMixin)
    assert issubclass(ExecutionLoopMixin, ExecutionLoopPartsMixin)
    assert issubclass(MaterializationMixin, MaterializationPartsMixin)
    assert origin_trace_of is origin_trace.origin_trace_of and bound_origin_trace is origin_trace.bound_origin_trace
    # Moved methods are still reachable on the class tests and callers use.
    for cls, name in ((RiskSessionMixin, "_risk_session_time_decay_tp_candidate"),
                      (ExecutionLoopMixin, "_step_risk_session"),
                      (MaterializationMixin, "_maybe_restore_startup_live_tpsl")):
        assert callable(getattr(cls, name))


def test_risk_engine_layers_do_no_io():
    banned = ("self.executor", "self.reader", "print(", "_audit_event", "trader_metrics", "_persist_risk_session")
    for path in sorted((ROOT / "market_agent/risk_engine").glob("*.py")):
        if path.name == "origin_trace.py":
            continue  # binds the trace context; no exchange, log or file I/O either
        text = path.read_text(encoding="utf-8")
        for needle in banned:
            assert needle not in text, f"{path.name} uses {needle}"
