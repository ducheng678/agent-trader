"""AGT-03: specialists run concurrently, bounded, cancellable, merged deterministically."""

from __future__ import annotations

import threading
import time

import pytest

from market_agent.workflow_contracts import (
    AgentReport,
    ContextSummary,
    KnowledgeStatus,
    ReportStatus,
    SummaryCompleteness,
    WorkflowBudgetState,
    WorkflowMode,
    WorkflowRequest,
)
from market_agent.workflow_coordinator_agent import (
    _OrderedObservations,
    dispatch_tasks,
    plan_request,
    specialist_concurrency,
)


def _request() -> WorkflowRequest:
    return WorkflowRequest(workflow_id="wf-parallel", trace_id="7" * 32, user_query="BTC outlook",
                           trigger_reason="manual")


def _plan():
    budget = WorkflowBudgetState(mode=WorkflowMode.ACTIVE, elapsed_seconds=0.0, remaining_cost=0.6,
                                 reserved_cost=0.0, settled_cost=0.0, remaining_attempts=8)
    plan = plan_request(_request(), budget)
    contexts = {task.task_id: ContextSummary(
        summary_id="summary-" + task.task_id[:12], task_id=task.task_id, workflow_id=task.workflow_id,
        trace_id=task.trace_id, user_objective="BTC outlook", token_estimate=10,
        completeness=SummaryCompleteness.COMPLETE, summary_version="v1", source_record_hash="a" * 64,
    ) for task in plan.tasks}
    grants = {task.task_id: object() for task in plan.tasks}
    return plan, contexts, grants


def _report(spec, summary: str = "ok") -> AgentReport:
    return AgentReport(task_id=spec.task.task_id, workflow_id=spec.task.workflow_id, trace_id=spec.task.trace_id,
                       status=ReportStatus.COMPLETED, knowledge_status=KnowledgeStatus.KNOWN,
                       uncertainty_reason=None, summary=summary, evidence_refs=("e1",))


def test_specialists_run_concurrently_and_merge_in_plan_order():
    plan, contexts, grants = _plan()
    active, peak, lock = [0], [0], threading.Lock()
    delays = {task.task_id: delay for task, delay in zip(plan.tasks, (0.30, 0.05, 0.15))}

    def driver(spec):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(delays[spec.task.task_id])
        with lock:
            active[0] -= 1
        return _report(spec, spec.task.task_type.value)

    started = time.monotonic()
    parallel = dispatch_tasks(plan, contexts, driver, grants, max_workers=3)
    parallel_seconds = time.monotonic() - started
    started = time.monotonic()
    sequential = dispatch_tasks(plan, contexts, driver, grants, max_workers=1)
    sequential_seconds = time.monotonic() - started

    assert peak[0] == 3
    assert parallel == sequential  # identical results whatever the finishing order
    assert [report.task_id for report in parallel] == [task.task_id for task in plan.tasks]
    assert parallel_seconds < 0.45 < sequential_seconds


def test_concurrency_is_bounded_by_configuration():
    plan, contexts, grants = _plan()
    active, peak, lock = [0], [0], threading.Lock()

    def driver(spec):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return _report(spec)

    dispatch_tasks(plan, contexts, driver, grants, max_workers=2)
    assert peak[0] == 2
    assert specialist_concurrency({}) == 3
    assert specialist_concurrency({"WORKFLOW_SPECIALIST_CONCURRENCY": "1"}) == 1
    with pytest.raises(ValueError):
        specialist_concurrency({"WORKFLOW_SPECIALIST_CONCURRENCY": "0"})


def test_a_specialist_over_its_node_budget_fails_closed_without_blocking_others():
    plan, contexts, grants = _plan()
    slow = plan.tasks[0].task_id
    release = threading.Event()

    def driver(spec):
        if spec.task.task_id == slow:
            release.wait(2.0)
        return _report(spec)

    started = time.monotonic()
    reports = dispatch_tasks(plan, contexts, driver, grants, max_workers=3, node_budget_seconds=0.2)
    release.set()
    assert time.monotonic() - started < 1.5
    by_id = {report.task_id: report for report in reports}
    assert by_id[slow].status is ReportStatus.FAILED and by_id[slow].error_category == "node_budget_exceeded"
    assert by_id[slow].retryable is False
    assert all(report.status is ReportStatus.COMPLETED for task_id, report in by_id.items() if task_id != slow)


def test_cancellation_stops_every_running_specialist():
    plan, contexts, grants = _plan()
    cancelled = threading.Event()
    seen_checks = []

    def driver(spec):
        cancelled.set()
        time.sleep(0.3)
        return _report(spec)

    reports = dispatch_tasks(plan, contexts, driver, grants, max_workers=3,
                             cancellation_check=lambda: cancelled.is_set() or seen_checks.append(1) or False)
    assert {report.status for report in reports} == {ReportStatus.FAILED}
    assert {report.error_category for report in reports} == {"cancelled"}


def test_crashing_specialist_yields_typed_failure_and_others_complete():
    plan, contexts, grants = _plan()
    broken = plan.tasks[1].task_id

    def driver(spec):
        if spec.task.task_id == broken:
            raise RuntimeError("provider exploded")
        return _report(spec)

    reports = dispatch_tasks(plan, contexts, driver, grants, max_workers=3)
    assert [report.status for report in reports] == [ReportStatus.COMPLETED, ReportStatus.FAILED,
                                                     ReportStatus.COMPLETED]
    assert reports[1].error_category == "invalid_dispatch_result"


def test_buffered_observations_flush_in_order_and_settle_usage_after_audit_failure():
    audit, usage = [], []

    class Audit:
        def record(self, event):
            if event == "bad":
                raise OSError("audit down")
            audit.append(event)

    buffer = _OrderedObservations(Audit(), usage.append)
    buffer.record("start")
    buffer.attempt("attempt-0")
    buffer.record("bad")
    buffer.attempt("attempt-1")
    with pytest.raises(OSError):
        buffer.flush()
    assert audit == ["start"] and usage == ["attempt-0", "attempt-1"]
    with pytest.raises(RuntimeError):
        buffer.attempt("late")  # a stopped specialist cannot write after fan-in
