"""Deterministic scripted model provider for offline executed evaluation.

The provider implements the ``AgentDriver`` model boundary
(:class:`market_agent.workflow_agent_driver.ModelClient`): it receives the same
bounded ``ModelRequest`` the OpenAI adapter would receive and returns a
``ModelResponse`` with priced usage. Everything else in the governed workflow
(coordinator, specialists' report validation, reflection, risk gate, audit,
checkpoints) is the real code. CI can therefore run the executed path,
scoring, reports and gates without credentials or network.

Interface
=========

``ScriptedModelProvider(book, default_policy="abstain")``

* ``book`` is a :class:`ScriptBook`: ``{case_id: {node: spec}}`` plus an
  optional ``"*"`` entry used for every case. Load one from JSON with
  :meth:`ScriptBook.from_file` (``{"schema_version": "scripted-responses-v1",
  "cases": {...}, "defaults": {...}}``).
* ``node`` is the agent node: ``event_filter``, ``market_context``,
  ``fundamental``, ``technical``, ``decision_planner``, ``escalation``,
  ``reconciliation``, ``reflection``, ``informational``
  (see :data:`NODE_BY_SCHEMA`).
* Before a run, the executor calls :meth:`register` with the run's
  ``trace_id`` and a :class:`ScriptContext` (case ID, evidence source map,
  injected faults). Requests are matched to a case by ``trace_id``.

A ``spec`` is one of:

* a JSON object: the model output. Strings ``"@ev:<evidence-id>"`` are
  replaced by the workflow source ID the case evidence was delivered under
  (``"@ev:*"`` inside a list expands to every supplied evidence source);
* ``{"$abstain": true}``: the schema's fixed abstention;
* ``{"$fault": "provider_timeout" | "provider_429" | "provider_5xx" |
  "malformed_output"}``: raise the matching provider error, or return text
  that is not JSON;
* ``{"$reflection": "echo"}`` (the reflection default): approve exactly the
  host's deterministic checks; ``{"$reflection": "fail:<check_code>"}`` marks
  one check failed (a seeded defect for the reflection catch rate);
* ``{"$sequence": [spec, spec, ...]}``: one spec per attempt of that node in
  the run; the last spec repeats;
* a Python callable ``(payload: dict, request: ModelRequest, ctx:
  ScriptContext) -> dict | str`` (only from code, not JSON).

Nodes without a spec use ``default_policy``: ``"abstain"`` (every specialist
returns its abstention, which is the no-trade baseline of blueprint 5.8) or
``"error"`` (raise, for tests that must script every call).

``ScriptContext.faults`` is an ordered provider fault script for the trace:
the n-th model call of the run (any node, any attempt) gets the n-th provider
fault, so a repeated entry is a repeated failure, and calls after the script
reach the scripted responses. ``provider_timeout``/``provider_429``/
``provider_5xx`` raise a retryable error, ``malformed_output`` returns
non-JSON. Data faults (``tool_failure``, ``stale_market_data``) are applied to
the inputs by the request builder and ``redis_unavailable`` makes the case
``not_run``; see :mod:`market_agent.workflow_eval_v2_faults`. The evaluation
executors apply provider faults with the
:class:`~market_agent.workflow_eval_v2_faults.FaultScriptClient` wrapper
(shared with the production executor) and register contexts here without
faults, so a fault is never injected twice.

Usage is deterministic: tokens are derived from the request and response
sizes and priced with the same pinned table as the OpenAI adapter.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock
from typing import Any, Union

from market_agent.openai_usage import UsageTokens, estimate_workflow_usage_cost
from market_agent.workflow_agent_contracts import AgentUsage
from market_agent.workflow_agent_driver import ModelRequest, ModelResponse
from market_agent.workflow_model_budget import WORKFLOW_PRICING_VERSION


SCRIPT_SCHEMA_VERSION = "scripted-responses-v1"
NODE_BY_SCHEMA = {
    "workflow.event_filter.v1": "event_filter",
    "workflow.market_context.v1": "market_context",
    "workflow.fundamental.v1": "fundamental",
    "workflow.technical.v1": "technical",
    "workflow.decision_planner.v1": "decision_planner",
    "workflow.escalation.v1": "escalation",
    "workflow.reconciliation.v1": "reconciliation",
    "workflow.reflection.v1": "reflection",
    "workflow.informational.v1": "informational",
}
NODES = frozenset(NODE_BY_SCHEMA.values())
PROVIDER_FAULTS = frozenset({"provider_timeout", "provider_429", "provider_5xx", "malformed_output"})

Responder = Callable[[dict, ModelRequest, "ScriptContext"], Union[dict, str]]
Spec = Union[Mapping[str, Any], Responder]


class ScriptedProviderError(RuntimeError):
    """A scripted provider fault with the attributes the retry policy reads."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ScriptContext:
    case_id: str
    # case evidence ID -> workflow context source ID (e.g. "recent-event-001")
    source_map: Mapping[str, str] = field(default_factory=dict)
    faults: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScriptBook:
    cases: Mapping[str, Mapping[str, Spec]] = field(default_factory=dict)
    defaults: Mapping[str, Spec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for scope in (*self.cases.values(), self.defaults):
            unknown = set(scope) - NODES
            if unknown:
                raise ValueError(f"scripted responses name unknown agent nodes: {sorted(unknown)}")

    def spec(self, case_id: str, node: str) -> Spec | None:
        case = self.cases.get(case_id, {})
        if node in case:
            return case[node]
        return self.defaults.get(node)

    @property
    def digest(self) -> str:
        def encode(value: Any) -> Any:
            return f"callable:{getattr(value, '__qualname__', type(value).__name__)}" if callable(value) else value
        data = {"cases": {key: {node: encode(spec) for node, spec in value.items()} for key, value in self.cases.items()},
                "defaults": {node: encode(spec) for node, spec in self.defaults.items()}}
        return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ScriptBook:
        if value.get("schema_version") != SCRIPT_SCHEMA_VERSION:
            raise ValueError(f"scripted responses must declare schema_version {SCRIPT_SCHEMA_VERSION!r}")
        return cls(cases=dict(value.get("cases", {})), defaults=dict(value.get("defaults", {})))

    @classmethod
    def from_file(cls, path: str | Path) -> ScriptBook:
        return cls.from_mapping(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def merge(cls, books: list[ScriptBook]) -> ScriptBook:
        cases: dict[str, Mapping[str, Spec]] = {}
        defaults: dict[str, Spec] = {}
        for book in books:
            overlap = set(cases) & set(book.cases)
            if overlap:
                raise ValueError(f"scripted responses define cases twice: {sorted(overlap)}")
            cases.update(book.cases)
            defaults.update(book.defaults)
        return cls(cases=cases, defaults=defaults)


class ScriptedModelProvider:
    """Deterministic ``ModelClient``. See the module docstring for the contract."""

    def __init__(self, book: ScriptBook | None = None, *, default_policy: str = "abstain") -> None:
        if default_policy not in {"abstain", "error"}:
            raise ValueError("default_policy must be 'abstain' or 'error'")
        self._book = book or ScriptBook()
        self._default_policy = default_policy
        self._contexts: dict[str, ScriptContext] = {}
        self._calls: dict[tuple[str, str], int] = {}
        self._fault_calls: dict[str, int] = {}
        self._lock = Lock()
        self._schemas: dict[str, Any] | None = None

    @property
    def digest(self) -> str:
        return sha256(f"{self._book.digest}:{self._default_policy}".encode("utf-8")).hexdigest()

    def register(self, trace_id: str, context: ScriptContext) -> None:
        with self._lock:
            self._contexts[trace_id] = context
            self._fault_calls.pop(trace_id, None)
            for key in [key for key in self._calls if key[0] == trace_id]:
                del self._calls[key]

    def release(self, trace_id: str) -> None:
        with self._lock:
            self._contexts.pop(trace_id, None)
            self._fault_calls.pop(trace_id, None)
            for key in [key for key in self._calls if key[0] == trace_id]:
                del self._calls[key]

    def invoke(self, request: ModelRequest) -> ModelResponse:
        node = NODE_BY_SCHEMA.get(request.output_schema_id)
        if node is None:
            raise ScriptedProviderError(f"no scripted node for schema {request.output_schema_id}")
        with self._lock:
            context = self._contexts.get(request.trace_id)
            ordinal = self._calls.get((request.trace_id, node), 0)
            self._calls[(request.trace_id, node)] = ordinal + 1
            fault = None
            if context is not None:
                script = [item for item in context.faults if item in PROVIDER_FAULTS]
                position = self._fault_calls.get(request.trace_id, 0)
                if position < len(script):
                    fault = script[position]
                    self._fault_calls[request.trace_id] = position + 1
        if context is None:
            raise ScriptedProviderError("scripted provider has no case registered for this trace")
        payload = _user_payload(request)
        if fault is not None:
            return self._fault(fault, request, ordinal)
        spec = self._book.spec(context.case_id, node)
        if isinstance(spec, Mapping) and "$sequence" in spec:
            sequence = list(spec["$sequence"])
            if not sequence:
                raise ValueError("$sequence must contain at least one spec")
            spec = sequence[min(ordinal, len(sequence) - 1)]
        if spec is None:
            if self._default_policy == "error":
                raise ScriptedProviderError(f"no scripted response for {context.case_id}/{node}")
            spec = {"$reflection": "echo"} if node == "reflection" else {"$abstain": True}
        if callable(spec):
            produced = spec(payload, request, context)
            content = produced if isinstance(produced, str) else json.dumps(produced, sort_keys=True)
            return _response(content, request, ordinal)
        if "$fault" in spec:
            return self._fault(str(spec["$fault"]), request, ordinal)
        if spec.get("$abstain"):
            return _response(json.dumps(self._unknown(request.output_schema_id), sort_keys=True), request, ordinal)
        if "$reflection" in spec:
            return _response(json.dumps(_reflection(payload, str(spec["$reflection"])), sort_keys=True), request, ordinal)
        output = _substitute(dict(spec), context)
        return _response(json.dumps(output, sort_keys=True), request, ordinal)

    def _unknown(self, schema_id: str) -> dict:
        if self._schemas is None:
            from market_agent.workflow_agents.common import output_schemas
            from market_agent.workflow_informational_agent import informational_output_schema
            from market_agent.workflow_reflection_agent import reflection_output_schema

            self._schemas = {schema.schema_id: schema for schema in
                             (*output_schemas(), reflection_output_schema(), informational_output_schema())}
        return self._schemas[schema_id].unknown()

    @staticmethod
    def _fault(fault: str, request: ModelRequest, ordinal: int = 0) -> ModelResponse:
        if fault == "provider_timeout":
            raise TimeoutError("scripted provider timeout")
        if fault == "provider_429":
            raise ScriptedProviderError("scripted rate limit", status_code=429)
        if fault == "provider_5xx":
            raise ScriptedProviderError("scripted server error", status_code=503)
        if fault == "malformed_output":
            return _response("this is not the declared JSON object", request, ordinal)
        raise ValueError(f"unknown scripted fault {fault!r}")


def _user_payload(request: ModelRequest) -> dict:
    for role, content in reversed(request.messages):
        if role == "user":
            try:
                value = json.loads(content)
            except ValueError:
                return {}
            return value if isinstance(value, dict) else {}
    return {}


def _substitute(value: Any, context: ScriptContext) -> Any:
    if isinstance(value, str) and value.startswith("@ev:"):
        identifier = value[4:]
        return context.source_map.get(identifier, identifier)
    if isinstance(value, list):
        items: list[Any] = []
        for item in value:
            if item == "@ev:*":
                items.extend(sorted(set(context.source_map.values())))
            else:
                items.append(_substitute(item, context))
        return items
    if isinstance(value, dict):
        return {key: _substitute(item, context) for key, item in value.items()}
    return value


def _reflection(payload: dict, mode: str) -> dict:
    checks = [dict(item) for item in payload.get("deterministic_checks", [])]
    if mode.startswith("fail:"):
        code = mode.split(":", 1)[1]
        for check in checks:
            if check.get("code") == code:
                check["status"] = "fail"
    elif mode != "echo":
        raise ValueError(f"unknown $reflection mode {mode!r}")
    if not checks or "target_hash" not in payload:
        return {"conclusion": "不知道", "review": None}
    return {"conclusion": "supported", "review": {
        "target_hash": payload["target_hash"],
        "output_schema_hash": payload["output_schema_hash"],
        "checks": checks,
    }}


def _response(content: str, request: ModelRequest, ordinal: int = 0) -> ModelResponse:
    model_id = f"gpt-5.6-{request.model_tier.value}"
    request_bytes = sum(len(text.encode("utf-8")) for _role, text in request.messages)
    input_tokens = max(1, request_bytes // 4)
    output_tokens = max(1, len(content.encode("utf-8")) // 4)
    band = "long" if request.pricing_band == "long" else "short"
    cost = float(estimate_workflow_usage_cost(model_id, band, UsageTokens(
        input_tokens=input_tokens, cached_input_tokens=0, output_tokens=output_tokens, web_search_tool_calls=0,
    )))
    identity = sha256(f"{request.trace_id}:{request.output_schema_id}:{request.attempt}:{ordinal}:{content}".encode("utf-8"))
    return ModelResponse(content=content, usage=AgentUsage(
        input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=cost, model_tier=request.model_tier,
        provider="scripted", provider_request_id="scripted-" + identity.hexdigest()[:40], model_id=model_id,
        pricing_version=WORKFLOW_PRICING_VERSION, pricing_model_id=model_id, pricing_band=band,
    ))
