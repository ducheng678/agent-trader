"""Concrete Harness plan templates, stage and worker specs for the reference host.

Derived from code, not restated:

* the specialist catalog per mode is the coordinator's default plan
  (``market_agent/workflow_coordinator_agent.py`` ``plan_request``): passive
  runs ``event_filter, fundamental, technical``; active runs
  ``market_context, fundamental, technical``; both then run
  ``decision_planner`` and the reflection checks;
* each worker's turn, attempt, output-token, tool-call, timeout and cost limits
  are that node's :func:`market_agent.workflow_model_routing.policy_for`
  budget;
* schema and prompt hashes are the digests of the real output schemas and
  prompt releases (``market_agent.workflow_agents.common``), so a schema or
  prompt edit changes the pinned versions and therefore every new plan digest.

Admission is fixed by ``market_agent.workflow_plan_registry._admit``:
``passive_event_trigger`` is PASSIVE/INFORMATIONAL/INFORMATIONAL, anything else
is ACTIVE/DECISION_PLANNER/TRADING. Every stage and template sets
``allows_side_effects=False``: the Harness never places orders; the execution
gateway does, after verifying the signed terminal receipt (blueprint 3.5).
"""

from __future__ import annotations

from hashlib import sha256
import json

from market_agent.workflow_agents.common import PROFILES, output_schemas
from market_agent.workflow_contracts import TaskType, WorkflowMode
from market_agent.workflow_harness_contracts import (
    OutcomeKind,
    PinnedVersions,
    RiskClass,
    StageSpec,
    TaskKind,
    WorkerSpec,
)
from market_agent.workflow_model_routing import policy_for
from market_agent.workflow_plan_registry import PlanCompiler, PlanTemplate, PlanTemplateRegistry
from market_agent.workflow_reflection_agent import reflection_output_schema
from market_agent.workflow_worker_registry import WorkerRegistry

PLAN_TEMPLATE_VERSION = "reference-host-templates-v1"
POLICY_VERSION = "reference-host-policy-v1"
WORKER_REGISTRY_VERSION = "reference-host-workers-v1"
SOURCE_REGISTRY_VERSION = "screened-request-context-v1"
FINGERPRINT_SCHEMA_VERSION = "v1"

# The coordinator's default specialist catalog per mode, plus the planner.
PASSIVE_SPECIALISTS = (TaskType.EVENT_FILTER, TaskType.FUNDAMENTAL, TaskType.TECHNICAL)
ACTIVE_SPECIALISTS = (TaskType.MARKET_CONTEXT, TaskType.FUNDAMENTAL, TaskType.TECHNICAL)
DECISION_NODES = (TaskType.DECISION_PLANNER,)

# Context window granted to one worker. The run's token budget is the sum
# over the plan's workers (``HarnessKernel._budget_state``).
CONTEXT_TOKEN_BUDGET = 16000

# Progress targets the completion-candidate factory must satisfy.
EVIDENCE_SLOT = "cited-request-evidence"
EVIDENCE_SOURCE = "screened-request-context"
OUTPUT_FIELD = "result.playbook_payload"
RISK_INVARIANTS = (
    "no-side-effects",
    "risk-gate-accepted",
    "evidence-cited-and-fresh",
    "guardian-allowed",
)


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _schema_digests() -> dict[str, str]:
    schemas = (*output_schemas(), reflection_output_schema())
    return {schema.schema_id: schema.digest for schema in schemas}


def _prompt_digests() -> dict[str, str]:
    return {profile.profile_id: profile.release().digest for profile in PROFILES.values()}


def pinned_versions() -> PinnedVersions:
    return PinnedVersions(
        plan_template_version=PLAN_TEMPLATE_VERSION,
        policy_version=POLICY_VERSION,
        worker_registry_version=WORKER_REGISTRY_VERSION,
        source_registry_version=SOURCE_REGISTRY_VERSION,
        prompt_bundle_hash=_digest(_prompt_digests()),
        # The governed specialists are granted no tools (``AgentTask.allowed_tools=()``).
        tool_registry_hash=_digest({"tools": []}),
        output_schema_bundle_hash=_digest(_schema_digests()),
        fingerprint_schema_version=FINGERPRINT_SCHEMA_VERSION,
    )


def _worker(task_type: TaskType, *, extra_kinds: tuple[TaskKind, ...] = ()) -> WorkerSpec:
    profile = PROFILES[task_type]
    policy = policy_for(task_type.value)
    schemas = _schema_digests()
    input_hash = _digest({"input": "ContextSummary", "allowed_data": list(profile.allowed_data)})
    return WorkerSpec(
        worker_id=f"{task_type.value}-agent",
        version=WORKER_REGISTRY_VERSION,
        supported_task_kinds=(TaskKind(task_type.value), *extra_kinds),
        analysis_phases=tuple(profile.analysis_steps[:5]),
        input_schema_id="workflow.context_summary.v1",
        input_schema_hash=input_hash,
        output_schema_id=profile.profile_id,
        output_schema_hash=schemas[profile.profile_id],
        prompt_release=profile.profile_id,
        prompt_profile=profile.tier.value,
        model_routing_policy_key=f"workflow_model_routing:{policy.node_name}",
        context_selector="production-context-v1",
        context_token_budget=CONTEXT_TOKEN_BUDGET,
        writable_invocation_state_key=f"{task_type.value}_report",
        cacheable=False,
        freshness_class="request",
        maximum_turns=policy.maximum_total_attempts,
        maximum_tool_calls=policy.maximum_tool_calls,
        maximum_input_tokens=CONTEXT_TOKEN_BUDGET,
        maximum_output_tokens=policy.maximum_output_tokens,
        timeout_seconds=float(policy.node_timeout_seconds),
        maximum_attempts=policy.maximum_total_attempts,
        maximum_cost=float(policy.node_cost_cap),
        success_outcome=OutcomeKind.ANSWER,
        failure_outcome=OutcomeKind.NONE,
        degradation_outcome=OutcomeKind.NO_TRADE,
    )


def _reflection_worker() -> WorkerSpec:
    policy = policy_for("reflect_decision")
    schema = reflection_output_schema()
    return WorkerSpec(
        worker_id="reflection-agent",
        version=WORKER_REGISTRY_VERSION,
        # Reflection reviews the planner's draft; it is not a separate task kind.
        supported_task_kinds=(TaskKind.DECISION_PLANNER,),
        analysis_phases=("Read the host checks.", "Compare the draft against them.", "Report each check."),
        input_schema_id="workflow.reflection.input.v1",
        input_schema_hash=_digest({"input": "deterministic_checks"}),
        output_schema_id=schema.schema_id,
        output_schema_hash=schema.digest,
        prompt_release=schema.schema_id,
        prompt_profile="luna",
        model_routing_policy_key=f"workflow_model_routing:{policy.node_name}",
        context_selector="reflection-checks-v1",
        context_token_budget=CONTEXT_TOKEN_BUDGET,
        writable_invocation_state_key="reflection_review",
        cacheable=False,
        freshness_class="request",
        maximum_turns=policy.maximum_total_attempts,
        maximum_tool_calls=policy.maximum_tool_calls,
        maximum_input_tokens=CONTEXT_TOKEN_BUDGET,
        maximum_output_tokens=policy.maximum_output_tokens,
        timeout_seconds=float(policy.node_timeout_seconds),
        maximum_attempts=policy.maximum_total_attempts,
        maximum_cost=float(policy.node_cost_cap),
        success_outcome=OutcomeKind.ANSWER,
        failure_outcome=OutcomeKind.NONE,
        degradation_outcome=OutcomeKind.NO_TRADE,
    )


def _stage(stage_id: str, kinds: tuple[TaskKind, ...], dependencies: tuple[str, ...] = (),
           concurrency: int = 1) -> StageSpec:
    return StageSpec(
        stage_id=stage_id,
        version=PLAN_TEMPLATE_VERSION,
        entry_predicate="dependencies_succeeded",
        completion_predicate="work_item_completed",
        allowed_task_kinds=kinds,
        dependencies=dependencies,
        maximum_concurrency=concurrency,
        budget_policy_key="workflow_model_routing:node_budgets",
        failure_outcome=OutcomeKind.NONE,
        degradation_outcome=OutcomeKind.NO_TRADE,
        allows_side_effects=False,
        allows_reconciliation=False,
    )


def _template(mode: WorkflowMode) -> PlanTemplate:
    passive = mode is WorkflowMode.PASSIVE
    specialists = PASSIVE_SPECIALISTS if passive else ACTIVE_SPECIALISTS
    task_kind = TaskKind.INFORMATIONAL if passive else TaskKind.DECISION_PLANNER
    stages = (
        _stage("specialists", tuple(TaskKind(kind.value) for kind in specialists)
               + ((TaskKind.INFORMATIONAL,) if passive else ()), concurrency=len(specialists)),
        _stage("decision", (TaskKind.DECISION_PLANNER,), ("specialists",)),
    )
    worker_ids = tuple(f"{kind.value}-agent" for kind in (*specialists, *DECISION_NODES)) + ("reflection-agent",)
    return PlanTemplate(
        template_id=f"reference-{mode.value}-v1",
        version=PLAN_TEMPLATE_VERSION,
        mode=mode,
        task_kind=task_kind,
        risk_class=RiskClass.INFORMATIONAL if passive else RiskClass.TRADING,
        stages=stages,
        worker_ids=worker_ids,
        work_item_id=f"{mode.value}-governed-decision",
        # Passive admission is INFORMATIONAL and is owned by the event filter
        # (the kernel binds its budget to the event_filter policy).
        work_item_stage_id="specialists" if passive else "decision",
        work_item_worker_id="event_filter-agent" if passive else "decision_planner-agent",
        objective=(
            "Triage a passive market event and, only when the screened evidence supports it, "
            "draft a risk-checked playbook; otherwise no trade."
            if passive else
            "Refresh the active symbol's view and draft a risk-checked playbook, or no trade."
        ),
        progress_output_fields=(OUTPUT_FIELD,),
        progress_evidence_slots=(EVIDENCE_SLOT,),
        source_coverage_weights=((EVIDENCE_SOURCE, 1.0),),
        risk_invariant_ids=RISK_INVARIANTS,
        allows_side_effects=False,
    )


def workers() -> tuple[WorkerSpec, ...]:
    return (
        _worker(TaskType.EVENT_FILTER, extra_kinds=(TaskKind.INFORMATIONAL,)),
        _worker(TaskType.MARKET_CONTEXT),
        _worker(TaskType.FUNDAMENTAL),
        _worker(TaskType.TECHNICAL),
        _worker(TaskType.DECISION_PLANNER),
        _reflection_worker(),
    )


def templates() -> tuple[PlanTemplate, ...]:
    return (_template(WorkflowMode.PASSIVE), _template(WorkflowMode.ACTIVE))


def plan_compiler() -> PlanCompiler:
    return PlanCompiler(PlanTemplateRegistry(templates()), WorkerRegistry(workers()))
