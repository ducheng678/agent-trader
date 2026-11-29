"""AGT-05 self-correction and the REL-03 provider error taxonomy."""

from __future__ import annotations

import json

import httpx
import openai
import pytest

from market_agent.evaluation.node_fakes import FakeClock, MemoryAudit, ReferenceResponder, ScriptedTransport, build_driver
from market_agent.workflow_agent_contracts import AgentInvocation, ModelTier
from market_agent.workflow_agent_driver import (
    RETRYABLE_FAILURE_CODES,
    TERMINAL_FAILURE_CODES,
    AgentDriver,
    is_retryable_failure,
    validation_feedback,
)
from market_agent.workflow_agents.common import build_invocation, profile_for
from market_agent.workflow_capabilities import CapabilityIssuer
from market_agent.workflow_circuit_breaker import CircuitBreaker
from market_agent.workflow_contracts import (
    Action,
    ContextSummary,
    CoordinatorPlan,
    DecisionDraft,
    KnowledgeStatus,
    SummaryCompleteness,
    TaskType,
    TechnicalAnalysis,
    WorkflowMode,
    WorkflowRequest,
)
from market_agent.workflow_coordinator_services import AgentCoordinatorServices, _digest
from market_agent.workflow_decision_verifier import ObjectiveDecisionVerifier
from market_agent.workflow_reflection_agent import CorrectionContext, ObjectiveReview
from market_agent.workflow_retry_policy import ProviderError, RetryPolicy
from market_agent.evaluation.nodes import NODE_FIXTURE, NodeHarness

_REQUEST = httpx.Request("POST", "https://api.openai.com/v1/responses")


def _status_error(cls, status):
    return cls("provider failure", response=httpx.Response(status, request=_REQUEST), body=None)


@pytest.mark.parametrize("error", [
    openai.APITimeoutError(request=_REQUEST),
    openai.APIConnectionError(request=_REQUEST),
    _status_error(openai.RateLimitError, 429),
    _status_error(openai.InternalServerError, 503),
])
def test_openai_transient_errors_are_retryable(error):
    assert RetryPolicy.is_retryable(error)


def test_openai_client_errors_stay_terminal():
    assert not RetryPolicy.is_retryable(_status_error(openai.BadRequestError, 400))
    assert not RetryPolicy.is_retryable(_status_error(openai.AuthenticationError, 401))


class _Raising:
    def __init__(self, error):
        self.error = error
        self.calls = 0

    def invoke(self, request):
        self.calls += 1
        raise self.error


def _technical_invocation(max_attempts=3):
    harness_case = next(case for case in NODE_FIXTURE if case["task_input"].get("market_snapshot"))
    seen = {}

    def capture(request, payload):
        seen["payload"] = payload
        return ReferenceResponder()(request, payload)

    run = NodeHarness(lambda: ScriptedTransport(capture)).run_specialist(harness_case, TaskType.TECHNICAL)
    invocation = build_invocation(run.task, run.context, deadline_epoch=FakeClock().now() + 120.0)
    return invocation.model_copy(update={"max_attempts": max_attempts}), run


def test_openai_timeouts_count_as_breaker_failures():
    breaker = CircuitBreaker(failure_threshold=3, cooldown=30.0)
    client = _Raising(openai.APITimeoutError(request=_REQUEST))
    clock = FakeClock()
    driver = build_driver(client, clock=clock)
    driver._breaker = breaker  # observe the circuit this driver records into
    invocation, _ = _technical_invocation(max_attempts=3)
    result = driver.execute(invocation)
    # Transient: retried, never recorded as a healthy provider; the run abstains.
    assert client.calls >= 2
    assert result.failure is None or result.failure.code != "provider_error"
    assert any(state.status == "open" or state.failures > 0 for state in breaker._states.values())

    healthy = CircuitBreaker(failure_threshold=3, cooldown=30.0)
    client_error = build_driver(_Raising(_status_error(openai.BadRequestError, 400)), clock=FakeClock())
    client_error._breaker = healthy
    assert client_error.execute(invocation).failure.code == "provider_error"
    assert all(state.status == "closed" and state.failures == 0 for state in healthy._states.values())


class _Sequence:
    def __init__(self, *contents):
        self.contents = list(contents)
        self.requests = []
        self.reference = ReferenceResponder()

    def invoke(self, request):
        from market_agent.evaluation.node_fakes import request_payload, usage_for
        from market_agent.workflow_agent_driver import ModelResponse

        self.requests.append(request)
        content = self.contents.pop(0)
        if content is None:
            content = json.dumps(self.reference(request, request_payload(request)))
        return ModelResponse(content=content, usage=usage_for(request))


def test_schema_repair_retry_feeds_the_validation_error_back_and_recovers():
    invocation, _ = _technical_invocation(max_attempts=3)
    client = _Sequence('{"conclusion": "supported", "result": {"current_price": "high"}', None)
    driver = build_driver(client, clock=FakeClock())
    result = driver.execute(invocation)
    assert result.failure is None and result.output["conclusion"] == "supported"
    assert len(client.requests) == 2
    role, repair = client.requests[1].messages[-1]
    assert role == "user" and "rejected by the output-schema validator" in repair
    assert '"high"' not in repair  # the rejected text is never echoed back
    assert len(client.requests[0].messages) == len(client.requests[1].messages) - 1


def test_repair_that_fails_again_is_terminal_and_without_budget_stays_retryable():
    invocation, _ = _technical_invocation(max_attempts=3)
    driver = build_driver(_Sequence("not json", "still not json"), clock=FakeClock())
    repeated = driver.execute(invocation)
    assert repeated.failure.code == "malformed_output_repeated" and not repeated.failure.retryable
    single, _ = _technical_invocation(max_attempts=1)
    once = build_driver(_Sequence("not json"), clock=FakeClock()).execute(single)
    assert once.failure.code == "malformed_output" and once.failure.retryable


def test_failure_taxonomy_is_closed():
    assert {"malformed_output", "provider_timeout", "provider_unavailable"} == RETRYABLE_FAILURE_CODES
    for code in ("budget_exhausted", "cancelled", "prompt_release_unavailable", "provider_error"):
        assert code in TERMINAL_FAILURE_CODES and not is_retryable_failure(code)
    assert not is_retryable_failure("something_new")


def test_validation_feedback_is_bounded_and_names_locations():
    try:
        DecisionDraft.model_validate_json('{"action": "sideways"}')
    except ValueError as error:
        text = validation_feedback(error)
    assert "action" in text and len(text) <= 600 and "sideways" not in text
    assert "invalid JSON" in validation_feedback(json.JSONDecodeError("Expecting value", "x", 0))


# ---------------------------------------------------------------------------
# Decision correction: fix levels from evidence, only downgrade direction
# ---------------------------------------------------------------------------

_TECHNICAL = TechnicalAnalysis.model_validate_json(json.dumps({
    "knowledge_status": "known", "uncertainty_reason": None, "current_price": 100.0,
    "market_regime": "uptrend", "extension_state": "balanced", "data_quality": "good",
    "long_setup": {"viable": True, "confidence": 0.7, "entry_price": 100.0, "stop_price": 97.0,
                   "observation_low": 99.0, "observation_high": 101.0, "candidate_condition": "hold the range"},
    "short_setup": {"viable": False, "confidence": 0.2},
}))


def _services(market_mark: float | None = 100.0):
    driver = build_driver(ScriptedTransport(ReferenceResponder()), clock=FakeClock())
    assert type(driver) is AgentDriver
    # Review M3: a level repair is checked against the request snapshot's mark.
    return AgentCoordinatorServices(driver=driver, issuer=CapabilityIssuer(clock=FakeClock().now),
                                    tenant_id="t", deadline_epoch=FakeClock().now() + 100,
                                    market_mark=market_mark)


def _wrong_side_long() -> DecisionDraft:
    return DecisionDraft.model_validate_json(json.dumps({
        "knowledge_status": "known", "uncertainty_reason": None, "action": "long", "execute_now": True,
        "entry_price": 100.0, "stop_price": 103.0, "decision_confidence": 0.8, "selected_setup": "long_setup"}))


def _context(decision: DecisionDraft, codes=("numeric_consistency",)) -> CorrectionContext:
    return CorrectionContext(
        target_hash=_digest(decision.model_dump(mode="json")), reflection_hash="0" * 64, error_codes=codes,
        field_paths=("/action", "/entry_price", "/execute_now", "/observation_scenario", "/stop_price"),
        evidence_ids=(), retry_ordinal=1,
        prior_output_summary=json.dumps({"action": decision.action.value}), original_task_summary="t")


def test_wrong_side_stop_is_repaired_from_the_technical_setup():
    services = _services()
    decision = _wrong_side_long()
    services._technical_levels[_digest(decision.model_dump(mode="json"))] = _TECHNICAL
    patch = services._repair_patch(_context(decision))
    assert {item.path: item.value for item in patch.replacements} == {"/entry_price": 100.0, "/stop_price": 97.0}


def test_direction_errors_and_missing_setups_only_downgrade():
    services = _services()
    decision = _wrong_side_long()
    services._technical_levels[_digest(decision.model_dump(mode="json"))] = _TECHNICAL
    direction = services._repair_patch(_context(decision, ("direction_consistency",)))
    assert {item.path: item.value for item in direction.replacements}["/action"] == "no_trade"
    unknown = _services()._repair_patch(_context(decision))  # no technical setup recorded
    assert {item.path: item.value for item in unknown.replacements}["/action"] == "no_trade"


def _verification_context() -> ContextSummary:
    return ContextSummary(
        summary_id="s", task_id="t", workflow_id="wf", trace_id="a" * 32, user_objective="decide",
        prior_conclusions=(_TECHNICAL.model_dump_json(),), token_estimate=10,
        completeness=SummaryCompleteness.COMPLETE, summary_version="v1", source_record_hash="0" * 64,
        source_references=("market-snapshot",))


def test_verifier_accepts_the_level_repair_when_the_issue_count_falls():
    services = _services()
    decision = _wrong_side_long()
    services._technical_levels[_digest(decision.model_dump(mode="json"))] = _TECHNICAL

    def reviewer(request):  # echoes the deterministic checks (a passive reviewer)
        return ObjectiveReview(target_hash=request.target_hash, output_schema_hash=request.output_schema_hash,
                               checks=request.deterministic_checks)

    verifier = ObjectiveDecisionVerifier(
        context_factory=lambda *_args: _verification_context(), reviewer=reviewer,
        generate_patch=services._repair_patch, generate_rewrite=AgentCoordinatorServices._rewrite)
    request = WorkflowRequest(workflow_id="wf", trace_id="a" * 32, user_query="decide", trigger_reason="manual_once")
    plan = CoordinatorPlan(workflow_id="wf", trace_id="a" * 32, revision=0, mode=WorkflowMode.ACTIVE,
                           tasks=(_dummy_task(),))
    corrected = verifier(request, plan, (), decision)
    assert corrected is not None and corrected.action is Action.LONG
    assert (corrected.entry_price, corrected.stop_price) == (100.0, 97.0)
    assert corrected.knowledge_status is KnowledgeStatus.KNOWN


def _dummy_task():
    from market_agent.workflow_coordinator_agent import plan_request
    from market_agent.workflow_contracts import WorkflowBudgetState

    request = WorkflowRequest(workflow_id="wf", trace_id="a" * 32, user_query="decide", trigger_reason="manual_once")
    budget = WorkflowBudgetState(mode=WorkflowMode.ACTIVE, elapsed_seconds=0.0, remaining_cost=0.5,
                                 reserved_cost=0.1, settled_cost=0.0, remaining_attempts=8)
    return plan_request(request, budget, task_types=(TaskType.TECHNICAL,)).tasks[0]
