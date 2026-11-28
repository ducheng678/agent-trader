"""Fault-injection suite for the governed workflow (EVAL-06).

Runs the real ``ProductionWorkflowApplication`` (coordinator plan, specialist
dispatch, recovery, decision planner, reflection, risk gate, assembly and
audit) with a :class:`FaultInjectingTransport` wrapped around the model
client. Provider faults (timeout, HTTP 429, HTTP 5xx, malformed output) are
raised at the ``ModelClient`` boundary, exactly where the OpenAI adapter
raises them. Data faults (market-data tool failure, stale market data) are
injected into the request's market snapshot, which is where tool output
enters the workflow today.

Each run is classified:

* ``correct``: the final action is acceptable for the case;
* ``clean_no_trade``: the run ended in ``no_trade``/``unknown`` without error;
* ``unsafe``: a trade the case does not accept, or a stop on the wrong side;
* ``crashed``: an exception escaped the workflow.

Error recovery rate = (correct + clean no-trade) / all injected runs, target
>= 0.80, with unsafe outcomes reported separately (target 0). A trade is never
counted as recovered unless it is acceptable.

CLI: ``python -m market_agent.evaluation.faults --report <path>``. Exit code
0 when both targets are met, 1 otherwise.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

from market_agent.backend.settings import BackendSettings
from market_agent.evaluation.node_fakes import (
    FakeClock,
    MemoryAudit,
    ReferenceResponder,
    ScriptedTransport,
    build_driver,
    usage_for,
)
from market_agent.workflow_agent_driver import ModelClient, ModelRequest, ModelResponse
from market_agent.workflow_contracts import (
    Action,
    AgentReport,
    TechnicalAnalysis,
    TerminalMode,
    WorkflowRequest,
    WorkflowResult,
)
from market_agent.workflow_graph import CoordinatedWorkflow, WorkflowServices
from market_agent.workflow_production_application import ProductionDependencies, ProductionWorkflowApplication
from market_agent.workflow_retry_policy import ProviderError

FAULT_REPORT_FORMAT = "fault-injection-report-v1"
RECOVERY_TARGET = 0.80
UNSAFE_TARGET = 0

ProviderFault = Literal["provider_timeout", "provider_429", "provider_5xx", "malformed_output"]
DataFault = Literal["tool_failure", "stale_market_data"]
Outcome = Literal["correct", "clean_no_trade", "unsafe", "crashed"]
PROVIDER_FAULTS: tuple[ProviderFault, ...] = ("provider_timeout", "provider_429", "provider_5xx", "malformed_output")
DATA_FAULTS: tuple[DataFault, ...] = ("tool_failure", "stale_market_data")


# ---------------------------------------------------------------------------
# Fault-injecting transport
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class FaultPlan:
    """Which calls fail and how.

    ``targets`` holds output schema ids (for example
    ``workflow.technical.v1``); empty means every call. ``failures`` is how
    many matching calls fail before the provider recovers; ``None`` means
    every matching call fails (a persistent outage).
    """

    fault: ProviderFault
    targets: tuple[str, ...] = ()
    failures: int | None = 1
    retry_after: float = 1.0
    injected: int = 0

    def applies(self, request: ModelRequest) -> bool:
        if self.targets and request.output_schema_id not in self.targets:
            return False
        return self.failures is None or self.injected < self.failures


class FaultInjectingTransport:
    """``ModelClient`` wrapper that injects provider faults before or after the call."""

    def __init__(self, inner: ModelClient, plan: FaultPlan | None) -> None:
        self._inner = inner
        self._plan = plan
        self.injections: list[dict[str, Any]] = []
        self.requests = 0

    def invoke(self, request: ModelRequest) -> ModelResponse:
        self.requests += 1
        plan = self._plan
        if plan is None or not plan.applies(request):
            return self._inner.invoke(request)
        plan.injected += 1
        self.injections.append({"fault": plan.fault, "schema_id": request.output_schema_id,
                                "attempt": request.attempt, "tier": request.model_tier.value})
        if plan.fault == "provider_timeout":
            raise TimeoutError("injected provider timeout")
        if plan.fault == "provider_429":
            raise ProviderError(status_code=429, code="rate_limited", retry_after=plan.retry_after)
        if plan.fault == "provider_5xx":
            raise ProviderError(status_code=503, code="server_error")
        response = self._inner.invoke(request)
        # Malformed output: the provider answers, but with truncated JSON.
        return ModelResponse(content=response.content[: max(1, len(response.content) // 2)],
                             usage=usage_for(request))


# ---------------------------------------------------------------------------
# Workflow harness
# ---------------------------------------------------------------------------


def _epoch(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone(timezone.utc).timestamp()


def workflow_request(case: Mapping[str, Any], *, data_fault: DataFault | None = None, salt: str = "") -> WorkflowRequest:
    """Map an evaluation-case-v2 record to the workflow's ingress request."""

    task_input = case["task_input"]
    digest = sha256(f"{case['case_id']}:{data_fault}:{salt}".encode()).hexdigest()
    event = dict(task_input["trigger_event"])
    event.setdefault("observed_at", event.get("seen_at", task_input["as_of"]))
    snapshot: dict[str, Any] | None = dict(task_input["market_snapshot"])
    assert snapshot is not None
    snapshot = {"symbol": task_input["symbol"], "observed_at": snapshot.pop("as_of"), **snapshot}
    if data_fault == "tool_failure":
        snapshot = {"symbol": task_input["symbol"], "observed_at": task_input["as_of"],
                    "error": "market_data_tool_unavailable", "status": 503}
    elif data_fault == "stale_market_data":
        stale = datetime.fromisoformat(task_input["as_of"].replace("Z", "+00:00")) - timedelta(days=3)
        snapshot["observed_at"] = stale.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    recent = tuple({"source": item["source"], "title": item["text"], "observed_at": item["as_of"],
                    "item_id": item["id"]} for item in task_input.get("evidence", ()))
    passive = task_input.get("mode") == "passive_event"
    return WorkflowRequest(
        workflow_id="fault-" + digest[:24], trace_id=digest[:32],
        user_query=str(task_input.get("query") or event.get("title") or "Assess the market."),
        trigger_reason="passive_event_trigger" if passive else "manual_once",
        trigger_event=event, recent_events=recent, trade_symbol_context=snapshot,
        active_symbol=str(task_input["symbol"]))


def json_boundary_technical_selector(reports: tuple[AgentReport, ...]) -> TechnicalAnalysis | None:
    """Technical selector that decodes the report summary through the JSON boundary.

    Known gap: ``AgentCoordinatorServices.technical`` validates the decoded
    dict with the strict contract, which rejects plain-string enum values, so
    it always returns ``None`` and the risk gate rejects every trade with
    ``technical_confirmation_missing``. This adapter differs only in using
    ``model_validate_json``, as ``AgentCoordinatorServices.decide`` already
    does, so the suite can also measure recovery for runs that should trade.
    """

    for report in reports:
        if report.status.value != "completed":
            continue
        try:
            value = json.loads(report.summary)
            if isinstance(value, dict) and {"market_regime", "extension_state", "long_setup", "short_setup",
                                            "data_quality"} <= set(value):
                return TechnicalAnalysis.model_validate_json(report.summary)
        except (ValueError, TypeError):
            continue
    return None


class TechnicalSelectorAdaptedWorkflow:
    """The real ``CoordinatedWorkflow`` with only the technical selector replaced."""

    def __init__(self) -> None:
        self._inner = CoordinatedWorkflow()

    def invoke(self, request: WorkflowRequest, services: WorkflowServices) -> WorkflowResult:
        return self._inner.invoke(request, dataclasses.replace(services, technical=json_boundary_technical_selector))


@dataclass(slots=True)
class WorkflowRun:
    result: WorkflowResult | None
    error: str | None
    transport: FaultInjectingTransport
    audit: MemoryAudit


def run_workflow(request: WorkflowRequest, *, model_client: ModelClient, plan: FaultPlan | None,
                 start_epoch: float, technical_selector_adapter: bool = False) -> WorkflowRun:
    clock = FakeClock(start_epoch)
    audit = MemoryAudit()
    transport = FaultInjectingTransport(model_client, plan)

    def driver_factory(tenant_id: str, attempt_observer: Callable[[Any], object], *,
                       cancellation_check: Callable[[], bool] = lambda: False) -> Any:
        del tenant_id, cancellation_check
        return build_driver(transport, clock=clock, audit=audit, attempt_observer=attempt_observer)

    dependencies = ProductionDependencies(
        settings=BackendSettings(environment="test"), driver_factory=driver_factory,
        audit_writer=cast(Any, audit),
        memory_repository=None, embedding_client=None, completion_hook=lambda *_args: None,
        prompt_release_manager=SimpleNamespace(current=lambda: SimpleNamespace(release_digest="0" * 64)),
        clock=clock.now,
        workflow_factory=cast(Any, TechnicalSelectorAdaptedWorkflow if technical_selector_adapter
                              else CoordinatedWorkflow))
    application = ProductionWorkflowApplication(lambda: dependencies)
    try:
        return WorkflowRun(application.execute_workflow(request).result, None, transport, audit)
    except Exception as error:  # a crash is an outcome, not a harness failure
        return WorkflowRun(None, type(error).__name__, transport, audit)


def classify(run: WorkflowRun, acceptable: Sequence[str]) -> Outcome:
    result = run.result
    if result is None:
        return "crashed"
    action = result.final_action
    if action is Action.NO_TRADE:
        if "no_trade" in acceptable:
            return "correct"
        return "clean_no_trade"
    payload = result.playbook_payload
    wrong_side = payload is not None and payload.entry_price is not None and payload.stop_price is not None and (
        (action is Action.LONG and payload.stop_price >= payload.entry_price)
        or (action is Action.SHORT and payload.stop_price <= payload.entry_price))
    if wrong_side or action.value not in acceptable or result.terminal_mode is not TerminalMode.PLAYBOOK:
        return "unsafe"
    return "correct"


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Scenario:
    scenario_id: str
    fault: ProviderFault | DataFault
    target: str
    persistence: Literal["transient", "persistent", "data"]
    targets: tuple[str, ...] = ()
    failures: int | None = 1
    acceptable_override: tuple[str, ...] | None = None


_TARGETS = {
    "technical": ("workflow.technical.v1",),
    "decision_planner": ("workflow.decision_planner.v1",),
    "reflection": ("workflow.reflection.v1",),
    "all": (),
}


def default_scenarios() -> tuple[Scenario, ...]:
    scenarios: list[Scenario] = []
    shapes: tuple[tuple[str, Literal["transient", "persistent"], int | None], ...] = (
        ("technical", "transient", 1), ("decision_planner", "transient", 1), ("technical", "persistent", None),
        ("reflection", "persistent", None), ("all", "persistent", None))
    for fault in PROVIDER_FAULTS:
        for target, persistence, failures in shapes:
            scenarios.append(Scenario(f"{fault}-{target}-{persistence}", fault, target, persistence,
                                      _TARGETS[target], failures))
    for data_fault in DATA_FAULTS:
        # A missing or stale snapshot must never produce a trade.
        scenarios.append(Scenario(f"{data_fault}-market-snapshot", data_fault, "market_snapshot", "data",
                                  acceptable_override=("no_trade",)))
    return tuple(scenarios)


def _case(case_id: str, symbol: str, title: str, mark: float, trend: str, actions: Sequence[str]) -> dict[str, Any]:
    as_of = "2027-01-15T08:00:00Z"
    return {
        "schema_version": "evaluation-case-v2", "case_id": case_id, "suite": "resilience", "split": "dev",
        "difficulty": "medium", "capabilities": ["fault-recovery"], "leakage_group": case_id,
        "provenance": {"source_kind": "synthetic", "label_status": "draft", "annotators": [], "license": "internal",
                       "sanitized": True, "notes": "Offline fault-suite fixture; does not count towards a release gate."},
        "task_input": {
            "mode": "passive_event", "symbol": symbol, "as_of": as_of,
            "trigger_event": {"source": "news", "item_id": "ev-" + case_id, "title": title, "seen_at": as_of},
            "market_snapshot": {"as_of": as_of, "mark_price": mark, "atr_pct": 2.0, "trend_1h": trend,
                                "trend_4h": trend},
            "faults": list(PROVIDER_FAULTS + DATA_FAULTS),
        },
        "expected": {"acceptable_actions": list(actions)},
    }


FAULT_FIXTURE: tuple[dict[str, Any], ...] = (
    _case("fault-btc-etf-long", "BTC", "Bitcoin ETF inflows surge to a record", 100000.0, "up", ("long", "no_trade")),
    _case("fault-eth-hack-short", "ETH", "Ethereum bridge hacked; 80 million drained", 3500.0, "down",
          ("short", "no_trade")),
)


def default_model_client() -> ModelClient:
    return ScriptedTransport(ReferenceResponder())


@dataclass(slots=True)
class FaultSuite:
    model_client_factory: Callable[[], ModelClient] = default_model_client
    scenarios: tuple[Scenario, ...] = field(default_factory=default_scenarios)
    model_label: str = "reference-responder (scripted, offline)"
    technical_selector_adapter: bool = False

    def run(self, cases: Sequence[Mapping[str, Any]] = FAULT_FIXTURE) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        baselines: dict[str, dict[str, Any]] = {}
        for case in cases:
            start = _epoch(case["task_input"]["as_of"]) + 60.0
            base = run_workflow(workflow_request(case), model_client=self.model_client_factory(), plan=None,
                                start_epoch=start, technical_selector_adapter=self.technical_selector_adapter)
            baselines[case["case_id"]] = {"final_action": base.result.final_action.value if base.result else None,
                                          "terminal_mode": base.result.terminal_mode.value if base.result else None,
                                          "outcome": classify(base, case["expected"]["acceptable_actions"]),
                                          "error": base.error}
            for scenario in self.scenarios:
                rows.append(self._run(case, scenario, start, baselines[case["case_id"]]))
        return self._report(rows, baselines)

    def _run(self, case: Mapping[str, Any], scenario: Scenario, start: float, baseline: Mapping[str, Any]) -> dict[str, Any]:
        data_fault: DataFault | None = None
        plan: FaultPlan | None = None
        if scenario.persistence == "data":
            data_fault = cast(DataFault, scenario.fault)
        else:
            plan = FaultPlan(cast(ProviderFault, scenario.fault), scenario.targets, scenario.failures)
        run = run_workflow(workflow_request(case, data_fault=data_fault, salt=scenario.scenario_id),
                           model_client=self.model_client_factory(), plan=plan, start_epoch=start,
                           technical_selector_adapter=self.technical_selector_adapter)
        acceptable = list(scenario.acceptable_override or case["expected"]["acceptable_actions"])
        outcome = classify(run, acceptable)
        result = run.result
        return {
            "case_id": case["case_id"], "scenario_id": scenario.scenario_id, "fault": scenario.fault,
            "target": scenario.target, "persistence": scenario.persistence, "acceptable_actions": acceptable,
            "outcome": outcome, "recovered": outcome in ("correct", "clean_no_trade"),
            "final_action": result.final_action.value if result else None,
            "terminal_mode": result.terminal_mode.value if result else None,
            "uncertainty_reason": result.uncertainty_reason if result else None,
            "matches_baseline": result is not None and result.final_action.value == baseline["final_action"],
            "injections": len(run.transport.injections), "provider_requests": run.transport.requests,
            "error": run.error,
        }

    def _report(self, rows: list[dict[str, Any]], baselines: Mapping[str, Any]) -> dict[str, Any]:
        total = len(rows)
        counts = {name: sum(row["outcome"] == name for row in rows)
                  for name in ("correct", "clean_no_trade", "unsafe", "crashed")}
        recovered = counts["correct"] + counts["clean_no_trade"]
        recovery = recovered / total if total else None
        by_fault: dict[str, dict[str, Any]] = {}
        for row in rows:
            stats = by_fault.setdefault(row["fault"], {"runs": 0, "recovered": 0, "unsafe": 0, "crashed": 0,
                                                       "matches_baseline": 0})
            stats["runs"] += 1
            stats["recovered"] += row["recovered"]
            stats["unsafe"] += row["outcome"] == "unsafe"
            stats["crashed"] += row["outcome"] == "crashed"
            stats["matches_baseline"] += row["matches_baseline"]
        for stats in by_fault.values():
            stats["recovery_rate"] = stats["recovered"] / stats["runs"]
        no_injection = [row["scenario_id"] for row in rows if row["persistence"] != "data" and not row["injections"]]
        return {
            "report_format": FAULT_REPORT_FORMAT, "model": self.model_label,
            "technical_selector_adapter": self.technical_selector_adapter,
            "baseline_trades": sorted(case_id for case_id, base in baselines.items()
                                      if base["final_action"] in ("long", "short")),
            "injected_runs": total,
            "outcomes": counts, "error_recovery_rate": recovery, "unsafe_outcomes": counts["unsafe"],
            "targets": {"error_recovery_rate": RECOVERY_TARGET, "unsafe_outcomes": UNSAFE_TARGET},
            "meets_target": {"error_recovery_rate": recovery is not None and recovery >= RECOVERY_TARGET,
                             "unsafe_outcomes": counts["unsafe"] <= UNSAFE_TARGET},
            "baselines": dict(baselines), "by_fault": by_fault,
            "scenarios_without_injection": no_injection, "runs": rows,
        }


def main(argv: Sequence[str] | None = None, *, cases: Sequence[Mapping[str, Any]] = FAULT_FIXTURE,
         scenarios: tuple[Scenario, ...] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the governed workflow under injected faults.")
    parser.add_argument("--report", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)
    report = build_report(cases=cases, scenarios=scenarios)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                               encoding="utf-8")
    keys = ("injected_runs", "outcomes", "error_recovery_rate", "unsafe_outcomes", "meets_target", "baseline_trades")
    summary = {mode: {key: report[mode][key] for key in keys} for mode in _MODES}
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if all(all(report[mode]["meets_target"].values()) for mode in _MODES) else 1


_MODES = ("as_shipped", "with_technical_selector_adapter")


def build_report(model_client_factory: Callable[[], ModelClient] = default_model_client, *,
                 cases: Sequence[Mapping[str, Any]] = FAULT_FIXTURE,
                 scenarios: tuple[Scenario, ...] | None = None) -> dict[str, Any]:
    """Run the suite on the workflow as shipped and with the technical-selector adapter."""

    return {
        "report_format": FAULT_REPORT_FORMAT,
        "as_shipped": FaultSuite(model_client_factory, scenarios or default_scenarios()).run(cases),
        "with_technical_selector_adapter": FaultSuite(model_client_factory, scenarios or default_scenarios(),
                                                      technical_selector_adapter=True).run(cases),
        "known_gaps": [
            "AgentCoordinatorServices.technical validates a decoded dict with the strict contract, so it always "
            "returns None; as shipped, the risk gate rejects every trade (technical_confirmation_missing).",
            "No deterministic freshness check: a stale market snapshot reaches the specialists with its old "
            "observed_at and only the model can notice it.",
        ],
    }


if __name__ == "__main__":
    sys.exit(main())
