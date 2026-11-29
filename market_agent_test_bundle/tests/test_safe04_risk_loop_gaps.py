"""SAFE-04 review 6: the risk thread's remaining gaps.

- the guardian review (a model call of up to 20 s) runs with the risk-state
  lock released, and the decision is re-validated after it;
- the risk thread steps the pending entry order too (a resting entry that
  fills while a passive judge runs gets its stop);
- its exchange reads ride the protective rate-limit lane;
- it keeps running after SIGTERM until the main loop has exited;
- heartbeat and error metrics, and a restart when the thread dies.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

import pytest
import yaml
from test_safe04_risk_loop import LoopAgent, _Session


from market_agent.models import ManagementDecision
from market_agent.ops import rate_limit, trader_metrics
from market_agent.ops.metrics import MetricsRegistry
from market_agent.risk_session.locking import risk_state_lock


@pytest.fixture
def registry():
    registry = MetricsRegistry()
    trader_metrics.use_registry(registry)
    yield registry
    trader_metrics.use_registry(MetricsRegistry())


def _wait(predicate: Any, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


# ---------------------------------------------------------------------- pending entry


class PendingEntryAgent(LoopAgent):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(model_call=lambda _agent: None, **kwargs)
        self.risk_session = None
        self.pending_entry_order_session = object()
        self.pending_steps: List[Dict[str, Any]] = []
        self.protective_reads: List[bool] = []
        self.reader.get_all_positions = self._positions  # type: ignore[method-assign]

    def _positions(self) -> Dict[str, Any]:
        self.protective_reads.append(rate_limit.in_protective_scope())
        return {"positions": [{"coin": "BTC", "szi": "1"}]}

    def step_pending_entry_order_session(self, now: Any) -> None:
        assert risk_state_lock(self).held_by_current_thread()
        self.pending_steps.append({"now": now, "protective": rate_limit.in_protective_scope()})
        # The resting entry filled: finalizing it creates the risk session (with its stop).
        self.pending_entry_order_session = None
        self.risk_session = _Session()


def test_risk_thread_steps_a_pending_entry_and_then_its_new_risk_session():
    agent = PendingEntryAgent()
    assert agent._risk_loop_tick_once(lock_timeout=0.1) is True
    assert len(agent.pending_steps) == 1 and agent.pending_steps[0]["protective"]
    assert len(agent.steps) == 1  # the risk session the fill created was stepped in the same tick
    assert agent.protective_reads == [True]


def test_risk_thread_reads_ride_the_protective_lane(monkeypatch):
    agent = LoopAgent(model_call=lambda _agent: None)
    lanes: List[str] = []
    real = rate_limit.acquire_exchange

    def spy(lane: str, **kwargs: Any) -> float:
        lanes.append(rate_limit.PROTECTIVE if lane == rate_limit.INFO and rate_limit.in_protective_scope() else lane)
        return 0.0

    monkeypatch.setattr(rate_limit, "acquire_exchange", spy)
    seen: List[bool] = []
    original = agent.reader.get_all_positions

    def positions() -> Dict[str, Any]:
        rate_limit.acquire_exchange(rate_limit.INFO, weight=2, label="clearinghouseState")
        seen.append(rate_limit.in_protective_scope())
        return original()

    agent.reader.get_all_positions = positions  # type: ignore[method-assign]
    assert agent._risk_loop_tick_once(lock_timeout=0.1)
    assert seen == [True] and lanes == [rate_limit.PROTECTIVE]
    assert real is not spy


# ---------------------------------------------------------------------- lifetime, metrics, restart


def test_risk_thread_keeps_running_after_sigterm_until_the_main_loop_exits(registry):
    agent = LoopAgent(model_call=lambda _agent: None, tick_seconds=0.01)
    agent._risk_last_step_monotonic = None
    assert agent._start_risk_loop()
    try:
        agent.shutdown_requested.set()  # SIGTERM: the main loop may still be in a model call
        ticks = agent._risk_loop_tick_count if hasattr(agent, "_risk_loop_tick_count") else 0
        assert _wait(lambda: getattr(agent, "_risk_loop_tick_count", 0) > ticks + 5)
        assert agent._risk_loop_thread.is_alive()
    finally:
        agent._stop_risk_loop()
    assert getattr(agent, "_risk_loop_thread", None) is None
    assert trader_metrics.metrics().risk_loop_last_tick.value() > 0


def test_heartbeat_and_error_metrics(registry):
    agent = LoopAgent(model_call=lambda _agent: None)

    def broken() -> Dict[str, Any]:
        raise ConnectionError("rest down")

    agent.reader.get_all_positions = broken  # type: ignore[method-assign]
    before = time.time()
    assert agent._risk_loop_tick_once(lock_timeout=0.1) is False
    m = trader_metrics.metrics()
    assert m.risk_loop_last_tick.value() >= before
    assert m.risk_loop_errors.value({"kind": "tick"}) == 1
    text = registry.render()
    assert "trader_risk_loop_errors_total" in text


def test_a_dead_risk_thread_is_restarted_by_the_main_loop(registry):
    agent = LoopAgent(model_call=lambda _agent: None, tick_seconds=0.01)
    assert agent._start_risk_loop()
    original = agent._risk_loop_thread
    # Simulate the thread dying (it ended without _stop_risk_loop).
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    agent._risk_loop_thread = dead
    agent._risk_loop_stop.set()  # the original thread ends too
    original.join(2.0)
    agent._risk_loop_stop = threading.Event()
    try:
        agent.step_risk_session({"size": 1.0}, 1.0)  # the main loop's next risk step notices
        assert agent._risk_loop_thread is not dead and agent._risk_loop_thread.is_alive()
        assert trader_metrics.metrics().risk_loop_errors.value({"kind": "restart"}) == 1
    finally:
        agent._stop_risk_loop()


def test_a_raising_tick_does_not_end_the_thread(registry):
    agent = LoopAgent(model_call=lambda _agent: None, tick_seconds=0.01)
    calls: List[int] = []

    def tick(*_args: Any, **_kwargs: Any) -> bool:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("bug outside the tick's own handler")
        return False

    agent._risk_loop_tick_once = tick  # type: ignore[method-assign]
    assert agent._start_risk_loop()
    try:
        assert _wait(lambda: len(calls) >= 3)
        assert agent._risk_loop_thread.is_alive()
    finally:
        agent._stop_risk_loop()
    assert trader_metrics.metrics().risk_loop_errors.value({"kind": "restart"}) == 1


# ---------------------------------------------------------------------- guardian review unlocked


class GuardianAgent(LoopAgent):
    def __init__(self, position: Dict[str, Any]) -> None:
        LoopAgent.__init__(self, model_call=lambda _agent: None)
        self.symbol = "BTC"
        self.executor = type("Executor", (), {"enabled": False})()
        self.position = dict(position)
        self.audits: List[tuple] = []
        self.during_review: List[bool] = []
        self.on_review: Any = None

    def _audit_event(self, kind: str, payload: Any = None, **_: Any) -> None:
        self.audits.append((kind, payload))

    def _fetch_execution_position_context(self) -> tuple:
        return dict(self.position), 100.0


class Guardian:
    def __init__(self, agent: GuardianAgent) -> None:
        self.agent = agent

    def review(self, intent: Any) -> Any:
        from market_agent.security.verdicts import SecurityVerdict

        lock = risk_state_lock(self.agent)
        self.agent.during_review.append(lock.held_by_current_thread())
        if self.agent.on_review is not None:
            # The risk thread runs while the guardian waits for its model.
            worker = threading.Thread(target=self.agent.on_review)
            worker.start()
            worker.join(2.0)
        return SecurityVerdict(subject_id="t", stage="action", action="allow", risk_score=0.0, reason="ok")


def _decision(action: str) -> ManagementDecision:
    return ManagementDecision(action=action, close_fraction=0.0, new_notional_usd=100.0, entry_price=100.0,  # type: ignore[arg-type]
                              planned_max_loss_usd=1.0, stop_loss_price=95.0)


@pytest.fixture
def shadow_guardian(monkeypatch):
    from market_agent.security import policy as security_policy

    monkeypatch.setattr(security_policy, "guardian_mode", lambda *a, **k: "shadow")


def test_guardian_review_runs_with_the_risk_lock_released(shadow_guardian):
    position = {"symbol": "BTC", "side": "long", "size": 1.0}
    agent = GuardianAgent(position)
    agent._security_guardian = Guardian(agent)
    stepped: List[bool] = []
    agent.on_review = lambda: stepped.append(agent._risk_loop_tick_once(lock_timeout=1.0))
    with risk_state_lock(agent):
        result = agent._security_guardian_gate(_decision("add_to_long"), plan_name="p", position_before=position,
                                               playbook_reason="scheduled")
        assert risk_state_lock(agent).held_by_current_thread()
    assert agent.during_review == [False]
    assert stepped == [True]  # the risk thread stepped during the review
    assert result is None  # it stepped but the position is unchanged: the decision still holds


def test_decision_is_revalidated_when_the_position_changed_during_the_review(shadow_guardian):
    position = {"symbol": "BTC", "side": "long", "size": 1.0}
    agent = GuardianAgent(position)
    agent._security_guardian = Guardian(agent)

    def stop_hit() -> None:
        assert agent._risk_loop_tick_once(lock_timeout=1.0)
        agent.position = {"symbol": "BTC", "side": "", "size": 0.0}  # the stop filled meanwhile

    agent.on_review = stop_hit
    with risk_state_lock(agent):
        result = agent._security_guardian_gate(_decision("add_to_long"), plan_name="p", position_before=position,
                                               playbook_reason="scheduled")
    assert result is not None and result["state_changed"] and result["local_blocked"]
    assert "position changed" in result["message"]
    assert agent.audits[-1][0] == "security_guardian_state_changed"


def test_decision_is_revalidated_when_a_session_was_replaced_during_the_review(shadow_guardian):
    agent = GuardianAgent({"symbol": "BTC", "side": "", "size": 0.0})
    agent._security_guardian = Guardian(agent)
    agent.risk_session = None

    def new_session() -> None:
        with risk_state_lock(agent):
            agent.risk_session = _Session()

    agent.on_review = new_session
    with risk_state_lock(agent):
        result = agent._security_guardian_gate(_decision("long"), plan_name="p", position_before={},
                                               playbook_reason="scheduled")
    assert result is not None and result["state_changed"]


def test_risk_loop_alert_rules_are_tested_and_use_exported_metrics(registry):
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    rules = yaml.safe_load((root / "ops/alerts/risk-loop.rules.yml").read_text(encoding="utf-8"))
    tests = yaml.safe_load((root / "ops/alerts/risk-loop.rules.test.yml").read_text(encoding="utf-8"))
    trader_metrics.record_risk_loop_tick()
    trader_metrics.record_risk_loop_error("tick")
    exported = {line.split(" ")[2] for line in registry.render().splitlines() if line.startswith("# TYPE ")}
    alerts = [rule for group in rules["groups"] for rule in group["rules"]]
    assert {rule["alert"] for rule in alerts} == {"TraderRiskLoopStalled", "TraderRiskLoopErrors",
                                                   "TraderRiskLoopRestarted"}
    import re

    for rule in alerts:
        assert rule["labels"]["severity"] in {"warning", "critical"}
        assert (root / rule["annotations"]["runbook_url"]).is_file()
        names = set(re.findall(r"\b(trader_risk_loop_[a-z_]+)\b", rule["expr"]))
        assert names and names <= exported, (rule["alert"], names - exported)
    tested = {case["alertname"] for test in tests["tests"] for case in test["alert_rule_test"]}
    assert tested == {rule["alert"] for rule in alerts}
    assert tests["rule_files"] == ["risk-loop.rules.yml"]
    main = yaml.safe_load((root / "ops/alerts/agent-trader.rules.yml").read_text(encoding="utf-8"))
    assert not {rule["alert"] for group in main["groups"] for rule in group["rules"]} & tested
