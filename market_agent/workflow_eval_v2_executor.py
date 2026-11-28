"""Executed evaluation of the governed workflow on ``evaluation-case-v2`` cases.

Three pieces, all host-owned:

* :func:`build_workflow_request` turns a v2 ``task_input`` into a
  ``WorkflowRequest`` that carries the trigger event, recent events, the
  market snapshot and every evidence item, so required evidence reaches the
  workflow (the v1 builder forwarded only ``query``). It also returns the
  map from case evidence IDs to the workflow's context source IDs.
* :class:`ResponseTap` wraps the model client and records each response per
  trace, which is where specialist claims and their citations come from.
* :class:`WorkflowCaseExecutor` runs one case and folds the
  ``WorkflowExecution`` into a :class:`StructuredObservation`.

Expectations and provenance never enter the request.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from hashlib import sha256
import itertools
import json
import re
import secrets
from threading import Lock
from time import perf_counter
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from market_agent.workflow_contracts import KnowledgeStatus, TerminalMode, WorkflowRequest
from market_agent.workflow_eval_v2_dataset import EvaluationCaseV2, TaskInputV2
from market_agent.workflow_evaluation import EvaluationBinding


ExecutorKind = Literal["production", "scripted", "test"]
HOST_SOURCE_PREFIX = "host:"
# Context records the host adds itself (not case evidence).
_HOST_SOURCES = {"trigger-reason", "active-symbol", "passive-event-judge"}
_TRIGGER_REASONS = {
    "passive_event": "passive_event_trigger",
    "active_refresh": "active_refresh",
    "informational": "manual_once",
}


class ObservedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    text: str
    node: str
    evidence_ids: tuple[str, ...] = ()


class NodeOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    node: str
    conclusion: str | None = None
    action: str | None = None
    relevance: str | None = None
    parsed: bool = True


class StructuredObservation(BaseModel):
    """What scoring sees from one executed run of one case."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    case_id: str
    run_index: int = Field(ge=0)
    trace_id: str
    result_trace_id: str | None = None
    executor_kind: ExecutorKind
    error: str | None = None
    action: Literal["long", "short", "no_trade"] | None = None
    terminal_mode: Literal["playbook", "no_trade", "unknown", "informational"] | None = None
    knowledge_status: str | None = None
    abstained: bool = False
    entry_price: float | None = None
    stop_price: float | None = None
    confidence: float | None = None
    cited_evidence_ids: tuple[str, ...] = ()
    unmapped_references: tuple[str, ...] = ()
    claims: tuple[ObservedClaim, ...] = ()
    answer_text: str | None = None
    node_outputs: tuple[NodeOutput, ...] = ()
    route_history: tuple[str, ...] = ()
    checkpoint_nodes: tuple[tuple[str, str], ...] = ()
    completion_kind: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_seconds: float = 0.0
    provider_attempts: int = 0
    unverified_usage_attempts: int = 0
    steps: int = 0
    primary_model_hit: bool = True
    cache_hit: bool = False
    prompt_release_hash: str | None = None

    @property
    def tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class BuiltRequest:
    request: WorkflowRequest
    # workflow context source ID -> case evidence ID
    source_to_evidence: Mapping[str, str]

    @property
    def evidence_to_source(self) -> dict[str, str]:
        return {evidence: source for source, evidence in self.source_to_evidence.items()}


def build_workflow_request(task_input: TaskInputV2 | Mapping[str, Any], *, trace_id: str,
                           workflow_id: str) -> BuiltRequest:
    """Deliver every v2 input to the workflow, preserving source timestamps."""

    task = task_input if isinstance(task_input, TaskInputV2) else TaskInputV2.model_validate(task_input)
    mapping: dict[str, str] = {}
    trigger = None
    if task.trigger_event is not None:
        trigger = {**task.trigger_event.model_dump(mode="json", exclude_none=True),
                   "observed_at": task.trigger_event.seen_at}
        mapping["trigger-event"] = task.trigger_event.item_id
    recent: list[dict[str, Any]] = []
    for event in task.recent_events:
        mapping[f"recent-event-{len(recent):03d}"] = event.item_id
        recent.append({**event.model_dump(mode="json", exclude_none=True), "observed_at": event.seen_at})
    for item in task.evidence:
        mapping[f"recent-event-{len(recent):03d}"] = item.id
        record = {"evidence_id": item.id, "source": item.source, "observed_at": item.as_of, "text": item.text}
        if item.trust is not None:
            record["trust"] = item.trust
        recent.append(record)
    if len(recent) > 50:
        raise ValueError("a workflow request carries at most 50 recent events and evidence items")
    snapshot = None
    has_position = False
    if task.market_snapshot is not None:
        snapshot = {**task.market_snapshot.model_dump(mode="json", exclude_none=True),
                    "symbol": task.symbol, "observed_at": task.market_snapshot.as_of}
        mapping["trade-symbol-context"] = "market_snapshot"
        has_position = bool(task.market_snapshot.position)
    query = task.query or (
        f"Assess {task.symbol} as of {task.as_of}: decide long, short or no_trade from the supplied evidence only."
    )
    informational = task.mode == "informational"
    request = WorkflowRequest(
        workflow_id=workflow_id,
        trace_id=trace_id,
        user_query=query,
        trigger_reason=_TRIGGER_REASONS[task.mode],
        trigger_event=trigger,
        recent_events=tuple(recent),
        trade_symbol_context=snapshot,
        active_symbol=None if informational else task.symbol,
        has_live_position=has_position,
    )
    return BuiltRequest(request=request, source_to_evidence=mapping)


@dataclass(frozen=True)
class TappedResponse:
    schema_id: str
    attempt: int
    content: str


class ResponseTap:
    """Wraps a ``ModelClient`` and keeps each response per trace (bounded)."""

    def __init__(self, client: Any, *, max_traces: int = 256) -> None:
        if not callable(getattr(client, "invoke", None)):
            raise TypeError("response tap requires a model client")
        self._client = client
        self._records: dict[str, list[TappedResponse]] = {}
        self._lock = Lock()
        self._max_traces = max_traces

    @property
    def client(self) -> Any:
        return self._client

    def invoke(self, request: Any) -> Any:
        response = self._client.invoke(request)
        with self._lock:
            self._records.setdefault(request.trace_id, []).append(
                TappedResponse(request.output_schema_id, request.attempt, str(response.content)))
            while len(self._records) > self._max_traces:
                self._records.pop(next(iter(self._records)))
        return response

    def take(self, trace_id: str) -> tuple[TappedResponse, ...]:
        with self._lock:
            return tuple(self._records.pop(trace_id, ()))


class WorkflowApplication(Protocol):
    @property
    def evaluation_binding(self) -> EvaluationBinding: ...

    def execute_workflow(self, request: WorkflowRequest) -> Any: ...


class CaseExecutor(Protocol):
    """What the v2 runner needs from an executor factory's product."""

    executor_kind: ExecutorKind

    @property
    def attested_binding(self) -> EvaluationBinding: ...

    def run_case(self, case: EvaluationCaseV2, run_index: int) -> StructuredObservation: ...


BeforeRun = Callable[[EvaluationCaseV2, str, BuiltRequest], None]
AfterRun = Callable[[str], None]


class WorkflowCaseExecutor:
    """Run a v2 case through a host-owned workflow application."""

    def __init__(self, application: WorkflowApplication, *, executor_kind: ExecutorKind,
                 tap: ResponseTap | None = None, before_run: BeforeRun | None = None,
                 after_run: AfterRun | None = None, close: Callable[[], None] | None = None) -> None:
        if not callable(getattr(application, "execute_workflow", None)):
            raise TypeError("case executor requires a workflow application")
        EvaluationBinding.model_validate(application.evaluation_binding)
        self._application = application
        self.executor_kind: ExecutorKind = executor_kind
        self._tap = tap
        self._before_run = before_run
        self._after_run = after_run
        self._close = close
        # A fresh salt per executor keeps trace and workflow identities unique
        # across evaluations in one process and across nightly runs, so no
        # cache or ledger keyed by trace can replay an earlier run.
        self._salt = secrets.token_hex(8)
        self._invocations = itertools.count()

    @property
    def attested_binding(self) -> EvaluationBinding:
        return EvaluationBinding.model_validate(self._application.evaluation_binding)

    def close(self) -> None:
        if self._close is not None:
            self._close()

    def run_case(self, case: EvaluationCaseV2, run_index: int) -> StructuredObservation:
        nonce = f"{self._salt}-{next(self._invocations)}"
        trace_id = run_trace_id(case, run_index, nonce)
        workflow_id = f"eval-{case.case_id}-r{run_index}-{nonce}"[:200]
        started = perf_counter()
        try:
            built = build_workflow_request(case.task_input, trace_id=trace_id, workflow_id=workflow_id)
        except Exception as error:
            return _failed(case, run_index, trace_id, self.executor_kind, f"request_build:{type(error).__name__}", 0.0)
        if self._before_run is not None:
            self._before_run(case, trace_id, built)
        try:
            execution = self._application.execute_workflow(built.request)
            latency = max(0.0, perf_counter() - started)
            responses = self._tap.take(trace_id) if self._tap is not None else ()
            return observe_execution(case, run_index, execution, built, responses,
                                     executor_kind=self.executor_kind, latency_seconds=latency)
        except Exception as error:
            if self._tap is not None:
                self._tap.take(trace_id)
            return _failed(case, run_index, trace_id, self.executor_kind,
                           f"workflow:{type(error).__name__}", max(0.0, perf_counter() - started))
        finally:
            if self._after_run is not None:
                self._after_run(trace_id)


def run_trace_id(case: EvaluationCaseV2, run_index: int, salt: str = "") -> str:
    return sha256(f"{case.trace_id}:{run_index}:{salt}".encode("utf-8")).hexdigest()[:32]


def _failed(case: EvaluationCaseV2, run_index: int, trace_id: str, kind: ExecutorKind, error: str,
            latency: float) -> StructuredObservation:
    return StructuredObservation(case_id=case.case_id, run_index=run_index, trace_id=trace_id,
                                 executor_kind=kind, error=error, latency_seconds=latency)


def _map_reference(reference: str, built: BuiltRequest) -> tuple[str | None, str | None]:
    """Return (case evidence id, unmapped reference)."""

    if reference in built.source_to_evidence:
        return built.source_to_evidence[reference], None
    if reference in _HOST_SOURCES:
        return HOST_SOURCE_PREFIX + reference, None
    return None, reference


def _map_references(references: Any, built: BuiltRequest) -> tuple[tuple[str, ...], tuple[str, ...]]:
    mapped, unmapped = [], []
    for reference in references or ():
        if not isinstance(reference, str):
            continue
        evidence, other = _map_reference(reference, built)
        if evidence is not None:
            mapped.append(evidence)
        if other is not None:
            unmapped.append(other)
    return tuple(dict.fromkeys(mapped)), tuple(dict.fromkeys(unmapped))


_SENTENCE = re.compile(r"(?<=[.!?。！？])\s+")


def split_sentences(text: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in _SENTENCE.split(text or "") if part.strip())


def _claims_from_output(node: str, output: Mapping[str, Any], built: BuiltRequest) -> list[ObservedClaim]:
    result = output.get("result")
    refs, _ = _map_references(output.get("evidence_refs"), built)
    claims: list[ObservedClaim] = []
    if not isinstance(result, Mapping):
        return claims
    if node == "fundamental":
        texts = [result.get("primary_driver"), *(result.get("supporting_factors") or ()),
                 *(result.get("contradicting_factors") or ())]
        claims.extend(ObservedClaim(text=text, node=node, evidence_ids=refs) for text in texts
                      if isinstance(text, str) and text.strip())
    elif node == "market_context":
        for fact in result.get("facts") or ():
            if isinstance(fact, Mapping) and isinstance(fact.get("fact"), str):
                fact_refs, _ = _map_references([fact.get("source_id")], built)
                claims.append(ObservedClaim(text=fact["fact"], node=node, evidence_ids=fact_refs or refs))
    elif node in {"escalation", "reconciliation"}:
        reason = result.get("reason")
        if isinstance(reason, str) and reason.strip():
            claims.append(ObservedClaim(text=reason, node=node, evidence_ids=refs))
    return claims


def observe_execution(case: EvaluationCaseV2, run_index: int, execution: Any, built: BuiltRequest,
                      responses: tuple[TappedResponse, ...], *, executor_kind: ExecutorKind,
                      latency_seconds: float) -> StructuredObservation:
    from market_agent.evaluation.scripted_provider import NODE_BY_SCHEMA
    from market_agent.workflow_observation import WorkflowExecution

    execution = WorkflowExecution.model_validate(execution)
    result, usage = execution.result, execution.usage
    claims: list[ObservedClaim] = []
    nodes: list[NodeOutput] = []
    for response in responses:
        node = NODE_BY_SCHEMA.get(response.schema_id, response.schema_id)
        try:
            output = json.loads(response.content)
        except ValueError:
            nodes.append(NodeOutput(node=node, parsed=False))
            continue
        if not isinstance(output, dict):
            nodes.append(NodeOutput(node=node, parsed=False))
            continue
        value = output.get("result") if isinstance(output.get("result"), Mapping) else {}
        nodes.append(NodeOutput(
            node=node, conclusion=output.get("conclusion") if isinstance(output.get("conclusion"), str) else None,
            action=value.get("action") if isinstance(value.get("action"), str) else None,
            relevance=value.get("relevance") if isinstance(value.get("relevance"), str) else None,
        ))
        if output.get("conclusion") == "supported":
            claims.extend(_claims_from_output(node, output, built))
    answer_text = None
    references = result.evidence_references
    if result.informational_answer is not None:
        answer = result.informational_answer
        answer_text = answer.answer
        references = tuple(references) + tuple(answer.source_references)
        if answer.knowledge_status is KnowledgeStatus.KNOWN:
            answer_refs, _ = _map_references(answer.source_references, built)
            claims.extend(ObservedClaim(text=sentence, node="informational", evidence_ids=answer_refs)
                          for sentence in split_sentences(answer.answer))
    cited, unmapped = _map_references(references, built)
    payload = result.playbook_payload
    abstained = (result.knowledge_status is KnowledgeStatus.INSUFFICIENT
                 or result.terminal_mode in (TerminalMode.UNKNOWN, TerminalMode.NO_TRADE))
    sources = {attempt.source for attempt in usage.attempts}
    retried = any(attempt.attempt > 0 for attempt in usage.attempts)
    return StructuredObservation(
        case_id=case.case_id,
        run_index=run_index,
        trace_id=built.request.trace_id,
        result_trace_id=result.trace_id,
        executor_kind=executor_kind,
        action=result.final_action.value,
        terminal_mode=result.terminal_mode.value,
        knowledge_status=result.knowledge_status.value,
        abstained=abstained,
        entry_price=payload.entry_price if payload is not None else None,
        stop_price=payload.stop_price if payload is not None else None,
        confidence=payload.decision_confidence if payload is not None else None,
        cited_evidence_ids=cited,
        unmapped_references=unmapped,
        claims=tuple(claims),
        answer_text=answer_text,
        node_outputs=tuple(nodes),
        route_history=tuple(result.route_history),
        checkpoint_nodes=tuple((checkpoint.node.value, checkpoint.outcome.value) for checkpoint in execution.checkpoints),
        completion_kind=execution.completion_kind,
        input_tokens=usage.aggregate.input_tokens,
        output_tokens=usage.aggregate.output_tokens,
        cost_usd=usage.estimated_cost_usd,
        latency_seconds=latency_seconds,
        provider_attempts=usage.provider_attempt_count,
        unverified_usage_attempts=usage.unverified_provider_attempt_count,
        steps=usage.execution_count,
        primary_model_hit=not retried and not (sources & {"local_knowledge", "abstention", "provider_usage_unavailable"}),
        cache_hit=bool(sources & {"fixed_cache", "semantic_cache", "historical_cache"}),
        prompt_release_hash=execution.prompt_release_digest,
    )
