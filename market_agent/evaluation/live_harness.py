"""Executed evaluation of the live single-prompt engine (EVAL-08 for the live track).

The governed workflow has had an executed harness since EVAL-01; the live
engine (:class:`~market_agent.agent_runtime.DiscretionaryLLMEngine`), which
places the real orders, did not, so no evaluation report could bind a live
prompt bundle digest. This module runs the live engine's own decision calls on
``evaluation-case-v2`` cases:

* ``passive_event`` cases: ``_call_passive_two_step_model`` -- the Ingest
  Sentinel screen, the two-sample passive event judge (the more cautious
  sample decides), the relevance and trade-confidence gates and the technical
  pricing call, exactly as the trader runs them;
* ``active_refresh`` cases: ``_call_model`` (the playbook call);
* ``informational`` cases are ``not_run`` (the live engine has no such mode).

Each run is folded into the same :class:`StructuredObservation` the governed
executor produces, so scoring, the report bundle, the HMAC seal and the gates
are shared (:func:`market_agent.workflow_evaluation_v2.run_evaluation`).

What the observation can and cannot say about the live engine
--------------------------------------------------------------

* **Citations and claims.** The live engine's outputs carry neither: the
  judge returns relevance, confidence and an action, the pricing call two
  prices. The run records ``host:trigger_event`` / ``host:chart_summaries``
  (what the engine was given, ignored by the evidence checks) and no claims,
  so a trade case that requires evidence or claims fails until the live
  prompt returns cited reasons. This is a measurement, not a harness gap.
* **Checkpoints.** ``reflect`` is ``completed`` when both judge samples
  returned a valid answer (the live engine's own cross-check); ``risk`` is
  ``completed`` when the deterministic level check passes (stop on the losing
  side, stop distance at most 20 percent, entry within the mark band of
  :func:`market_agent.data.grounding.level_violation`), else ``failed``. A
  trade therefore never passes the state check on model output alone.

Model boundary
--------------

The engine calls ``client.create(timeout=..., **responses_kwargs)``
(:mod:`market_agent.tool_calling`). :class:`ScriptedLiveClient` implements that
call for offline runs from a ``live-scripted-responses-v1`` file::

    {"schema_version": "live-scripted-responses-v1",
     "defaults": {"<phase>": spec},
     "cases": {"<case_id>": {"<phase>": spec}}}

``phase`` is one of :data:`LIVE_PHASES` (chosen by the response format the
call requests). ``spec`` is the model output object, ``{"$sequence": [spec,
...]}`` (one per call of that phase in the run, the last repeats),
``{"$fault": "provider_timeout" | "provider_429" | "provider_5xx" |
"malformed_output"}``, or a callable ``(request_kwargs, case_id) -> dict |
str`` from code. Without a spec the ``abstain`` policy answers the judge
``unrelated``/``no_trade`` and pricing ``0/0``; ``error`` raises. Provider
faults in ``task_input.faults`` are applied to the run's model calls in order;
data faults cannot be applied to the live engine and make the case
``not_run``.

The production factory uses the deployed live runtime of the live provider
(:func:`market_agent.llm_runtime_factory.build_live_runtime`:
``LangChainResponsesRuntime`` with ``OPENAI_API_KEY``, or
``ClaudeMessagesRuntime`` with ``LLM_PROVIDER``/``LIVE_LLM_PROVIDER=anthropic``
and the Anthropic SDK credentials) and needs
``MARKET_AGENT_EVAL_CODE_REVISION``. The report binds the live bundle digest
(``binding.prompt_release_hash``) and the model IDs that served the run
(``evaluated_model_ids`` and ``binding.model_policy_hash``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
import itertools
import json
import os
from pathlib import Path
import secrets
from threading import Lock
from time import perf_counter
from typing import Any, Union

from market_agent.llm_provider import LIVE_MODEL_ENV
from market_agent.workflow_eval_v2_dataset import EvaluationCaseV2
from market_agent.workflow_eval_v2_executor import HOST_SOURCE_PREFIX, NodeOutput, StructuredObservation
from market_agent.workflow_evaluation import EvaluationBinding


LIVE_SCRIPT_SCHEMA_VERSION = "live-scripted-responses-v1"
# Response format name of each live engine call -> script phase.
PHASE_BY_FORMAT = {
    "llm_passive_event_judge": "passive_event_judge",
    "llm_passive_technical_pricing": "passive_technical_pricing",
    "llm_generated_discretionary_playbook": "playbook",
    "llm_helper_market_news_context": "market_news_context",
}
LIVE_PHASES = frozenset(PHASE_BY_FORMAT.values())
PROVIDER_FAULTS = frozenset({"provider_timeout", "provider_429", "provider_5xx", "malformed_output"})
_ABSTAIN = {
    "passive_event_judge": {"trigger_event_relevance": "unrelated", "trigger_confidence": 0.0, "action": "no_trade"},
    "passive_technical_pricing": {"entry_price": 0.0, "stop_loss_price": 0.0},
    "market_news_context": {"market_mainline_context": {"current_move_logic_mainline": "",
                                                        "diagnostic_instruments": []},
                            "materially_new_first_events": []},
}
MAXIMUM_STOP_DISTANCE_FRACTION = 0.20

Responder = Callable[[Mapping[str, Any], str], Union[dict, str]]
Spec = Union[Mapping[str, Any], Responder]


class LiveHarnessError(RuntimeError):
    """A scripted provider fault, with the attribute the live retry classifier reads."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


# --------------------------------------------------------------------------- scripts


@dataclass(frozen=True)
class LiveScriptBook:
    cases: Mapping[str, Mapping[str, Spec]] = field(default_factory=dict)
    defaults: Mapping[str, Spec] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for scope in (*self.cases.values(), self.defaults):
            unknown = set(scope) - LIVE_PHASES
            if unknown:
                raise ValueError(f"live scripted responses name unknown phases: {sorted(unknown)}")

    def spec(self, case_id: str, phase: str) -> Spec | None:
        case = self.cases.get(case_id, {})
        return case[phase] if phase in case else self.defaults.get(phase)

    @property
    def digest(self) -> str:
        def encode(value: Any) -> Any:
            return f"callable:{getattr(value, '__qualname__', type(value).__name__)}" if callable(value) else value

        data = {"cases": {key: {phase: encode(spec) for phase, spec in value.items()}
                          for key, value in self.cases.items()},
                "defaults": {phase: encode(spec) for phase, spec in self.defaults.items()}}
        return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> LiveScriptBook:
        if value.get("schema_version") != LIVE_SCRIPT_SCHEMA_VERSION:
            raise ValueError(f"live scripted responses must declare schema_version {LIVE_SCRIPT_SCHEMA_VERSION!r}")
        return cls(cases=dict(value.get("cases", {})), defaults=dict(value.get("defaults", {})))

    @classmethod
    def from_file(cls, path: str | Path) -> LiveScriptBook:
        return cls.from_mapping(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def merge(cls, books: Sequence[LiveScriptBook]) -> LiveScriptBook:
        cases: dict[str, Mapping[str, Spec]] = {}
        defaults: dict[str, Spec] = {}
        for book in books:
            overlap = set(cases) & set(book.cases)
            if overlap:
                raise ValueError(f"live scripted responses define cases twice: {sorted(overlap)}")
            cases.update(book.cases)
            defaults.update(book.defaults)
        return cls(cases=cases, defaults=defaults)


def _phase(request_kwargs: Mapping[str, Any]) -> str:
    text = request_kwargs.get("text")
    fmt = text.get("format") if isinstance(text, Mapping) else None
    name = str(fmt.get("name", "") if isinstance(fmt, Mapping) else "")
    phase = PHASE_BY_FORMAT.get(name)
    if phase is None:
        raise LiveHarnessError(f"no live script phase for response format {name or '<none>'}")
    return phase


def _response(content: str, request_kwargs: Mapping[str, Any], identity: str) -> Any:
    from market_agent.langchain_runtime import LangChainResponse, LangChainUsage

    request_bytes = len(json.dumps(request_kwargs.get("input") or [], ensure_ascii=False, default=str).encode("utf-8"))
    input_tokens = max(1, request_bytes // 4)
    output_tokens = max(1, len(content.encode("utf-8")) // 4)
    return LangChainResponse(
        id="scripted-live-" + sha256(f"{identity}:{content}".encode("utf-8")).hexdigest()[:32],
        model=str(request_kwargs.get("model", "") or "scripted-live"),
        output_text=content,
        usage=LangChainUsage(input_tokens=input_tokens, output_tokens=output_tokens,
                             total_tokens=input_tokens + output_tokens),
    )


class ScriptedLiveClient:
    """Deterministic stand-in for the live engine's Responses client (``create``).

    The harness runs one case at a time: :meth:`begin` names the case and its
    provider fault script, :meth:`end` clears it. The passive judge's two
    samples call from worker threads, so state is kept here (not in context
    variables) behind a lock.
    """

    def __init__(self, book: LiveScriptBook | None = None, *, default_policy: str = "abstain") -> None:
        if default_policy not in {"abstain", "error"}:
            raise ValueError("default_policy must be 'abstain' or 'error'")
        self._book = book or LiveScriptBook()
        self._default_policy = default_policy
        self._lock = Lock()
        self._case_id: str | None = None
        self._faults: list[str] = []
        self._calls: dict[str, int] = {}
        self.injected: list[str] = []
        self.calls = 0

    @property
    def digest(self) -> str:
        return sha256(f"{self._book.digest}:{self._default_policy}".encode("utf-8")).hexdigest()

    def begin(self, case_id: str, faults: Sequence[str] = ()) -> None:
        with self._lock:
            self._case_id = case_id
            self._faults = [item for item in faults if item in PROVIDER_FAULTS]
            self._calls = {}
            self.injected = []
            self.calls = 0

    def end(self) -> tuple[str, ...]:
        with self._lock:
            injected = tuple(self.injected)
            self._case_id, self._faults, self._calls, self.injected = None, [], {}, []
            return injected

    def create(self, *, timeout: float = 0.0, **request_kwargs: Any) -> Any:
        del timeout
        phase = _phase(request_kwargs)
        with self._lock:
            case_id = self._case_id
            if case_id is None:
                raise LiveHarnessError("scripted live client has no case registered")
            ordinal = self._calls.get(phase, 0)
            self._calls[phase] = ordinal + 1
            self.calls += 1
            fault = self._faults.pop(0) if self._faults else None
            if fault is not None:
                self.injected.append(fault)
        identity = f"{case_id}:{phase}:{ordinal}"
        if fault is not None:
            return self._fault(fault, request_kwargs, identity)
        spec: Any = self._book.spec(case_id, phase)
        if isinstance(spec, Mapping) and "$sequence" in spec:
            sequence = list(spec["$sequence"])
            if not sequence:
                raise ValueError("$sequence must contain at least one spec")
            spec = sequence[min(ordinal, len(sequence) - 1)]
        if spec is None:
            if self._default_policy == "error" or phase not in _ABSTAIN:
                raise LiveHarnessError(f"no scripted live response for {case_id}/{phase}")
            spec = _ABSTAIN[phase]
        if not callable(spec) and not isinstance(spec, Mapping):
            raise ValueError(f"scripted live response for {case_id}/{phase} must be an object")
        if callable(spec):
            produced = spec(dict(request_kwargs), case_id)
            content = produced if isinstance(produced, str) else json.dumps(produced, sort_keys=True)
            return _response(content, request_kwargs, identity)
        if "$fault" in spec:
            return self._fault(str(spec["$fault"]), request_kwargs, identity)
        return _response(json.dumps(dict(spec), sort_keys=True), request_kwargs, identity)

    @staticmethod
    def _fault(fault: str, request_kwargs: Mapping[str, Any], identity: str) -> Any:
        if fault == "provider_timeout":
            raise TimeoutError("scripted live provider timeout")
        if fault == "provider_429":
            raise LiveHarnessError("scripted live rate limit", status_code=429)
        if fault == "provider_5xx":
            raise LiveHarnessError("scripted live server error", status_code=503)
        if fault == "malformed_output":
            return _response("this is not the declared JSON object", request_kwargs, identity)
        raise ValueError(f"unknown scripted live fault {fault!r}")


# --------------------------------------------------------------------------- engine


class PinnedLiveSelector:
    """Serves exactly one live prompt bundle (no canary routing during evaluation)."""

    def __init__(self, bundle: Any) -> None:
        self.active = bundle

    def bundle_for(self, routing_key: str | None) -> Any:
        del routing_key
        return self.active


def load_evaluated_bundle(release_id: str | None = None, *, prompts_root: Path | None = None) -> Any:
    """The live bundle to evaluate: ``release_id``, else ``LIVE_PROMPT_RELEASE``, else the reviewed pin.

    The file must match ``prompts/MANIFEST.sha256`` (strict load); a withdrawn
    release is refused.
    """

    from market_agent.prompt_bundles import PromptBundleError, load_live_active, load_live_bundle

    chosen = (release_id or os.getenv("LIVE_PROMPT_RELEASE", "") or "").strip()
    if not chosen:
        chosen = load_live_active(prompts_root=prompts_root).release_id
    bundle = load_live_bundle(chosen, prompts_root=prompts_root, strict=True)
    if bundle.withdrawn:
        raise PromptBundleError(f"live prompt release {chosen} is withdrawn: {bundle.withdrawn_reason}")
    return bundle


def build_live_engine(client: Any, bundle: Any, *, active_model: str, passive_model: str,
                      max_attempts: int = 1) -> Any:
    """A :class:`DiscretionaryLLMEngine` on ``client`` serving ``bundle``, without its trader I/O.

    ``__init__`` is skipped (it builds the OpenAI client, reads helper files
    and the rollout store); the attributes the decision calls read are set
    to the engine's defaults. No fallback model is enabled.
    """

    from market_agent.agent_runtime import DiscretionaryLLMEngine
    from market_agent.constants import DEFAULT_DIAGNOSTIC_INSTRUMENT_UNIVERSE

    engine: Any = object.__new__(DiscretionaryLLMEngine)
    settings: dict[str, Any] = {
        "symbol": "", "active_model": active_model, "passive_model": passive_model,
        "default_search_mode": "context_only", "active_search_mode": "context_only",
        "passive_search_mode": "context_only", "active_reasoning_effort": "high",
        "passive_reasoning_effort": "medium", "execute_now_confidence_threshold": 0.70,
        "include_chart_images": False, "include_passive_chart_images": False,
        "passive_relevance_threshold": 0.20, "passive_duplicate_relevant_conflict_multiplier": 0.5,
        "passive_unrelated_relevant_conflict_multiplier": 0.5,
        "diagnostic_instrument_universe": DEFAULT_DIAGNOSTIC_INSTRUMENT_UNIVERSE,
        "prompt_cache_enabled": True, "prompt_cache_key_prefix": "market-agent-eval",
        "openai_max_attempts": max(1, int(max_attempts)), "openai_retry_delay_seconds": 0.0,
        "openai_retry_max_delay_seconds": 0.0, "openai_fallback_model": "", "openai_fallback_phases": frozenset(),
        "active_openai_request_timeout_seconds": 180.0, "passive_openai_request_timeout_seconds": 60.0,
        "last_call_debug": {}, "audit_callback": None, "chart_context_builder": None,
        "latest_helper_market_mainline_context": {}, "latest_helper_market_mainline_debug": {},
        "latest_helper_materially_new_first_events": [],
    }
    for name, value in settings.items():
        setattr(engine, name, value)
    engine.client = client
    engine.llm_workflow = None
    engine.live_prompt_selector = PinnedLiveSelector(bundle)
    engine.retry_sleep = lambda _seconds: None
    return engine


# --------------------------------------------------------------------------- case inputs


def _event(event: Any) -> dict[str, Any]:
    data = event.model_dump(mode="json", exclude_none=True)
    return {key: value for key, value in data.items() if value not in ("", None)}


def _evidence_events(case: EvaluationCaseV2) -> list[dict[str, Any]]:
    """Case evidence as the watcher events the live engine reads (recent events)."""

    events = [_event(item) for item in case.task_input.recent_events]
    for item in case.task_input.evidence:
        events.append({"source": item.source, "item_id": item.id, "title": item.text[:300], "summary": item.text,
                       "seen_at": item.as_of, "published_at": item.as_of})
    return events


def _chart_context(case: EvaluationCaseV2) -> dict[str, Any] | None:
    snapshot = case.task_input.market_snapshot
    if snapshot is None:
        return None
    summary = {"symbol": case.task_input.symbol, "source": "market_snapshot",
               **snapshot.model_dump(mode="json", exclude_none=True)}
    return {"chart_summaries": [summary], "input_images": [], "debug_images": [], "image_count": 0}


def _symbol_context(case: EvaluationCaseV2) -> dict[str, Any]:
    symbol = case.task_input.symbol
    return {"display_name": symbol, "trade_symbol_key": symbol, "candidate_key": symbol.lower(),
            "execution_symbol": symbol}


def _level_refusal(action: str, entry: float | None, stop: float | None, case: EvaluationCaseV2) -> str | None:
    """The deterministic level check behind the ``risk`` checkpoint (``None`` when it passes)."""

    from market_agent.data.grounding import level_violation

    if entry is None or stop is None:
        return "missing_trade_levels"
    snapshot = case.task_input.market_snapshot
    return level_violation(action, entry, stop, mark=None if snapshot is None else float(snapshot.mark_price),
                           atr_pct=None if snapshot is None else snapshot.atr_pct,
                           max_stop_distance_fraction=MAXIMUM_STOP_DISTANCE_FRACTION)


def _usage(debug: Mapping[str, Any]) -> tuple[int, int, float]:
    raw_usage, raw_cost = debug.get("usage"), debug.get("usage_cost")
    usage: Mapping[str, Any] = raw_usage if isinstance(raw_usage, Mapping) else {}
    cost: Mapping[str, Any] = raw_cost if isinstance(raw_cost, Mapping) else {}
    try:
        total = float(cost.get("estimated_total_cost_usd", 0.0) or 0.0)
    except (TypeError, ValueError):
        total = 0.0
    return int(usage.get("input_tokens", 0) or 0), int(usage.get("output_tokens", 0) or 0), max(0.0, total)


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


# --------------------------------------------------------------------------- executor


class LiveEngineCaseExecutor:
    """``CaseExecutor`` over the live engine's decision calls (see the module docstring)."""

    def __init__(self, *, client: Any, bundle: Any, executor_kind: str, code_revision: str,
                 active_model: str, passive_model: str, model_policy_hash: str,
                 evaluated_model_ids: Sequence[str], scripted: ScriptedLiveClient | None = None,
                 max_attempts: int = 1, close: Callable[[], None] | None = None) -> None:
        if executor_kind not in {"production", "scripted", "test"}:
            raise ValueError("executor kind must be production, scripted or test")
        self.executor_kind: Any = executor_kind
        self.bundle = bundle
        self._client = client
        self._scripted = scripted
        self._engine = build_live_engine(client, bundle, active_model=active_model, passive_model=passive_model,
                                         max_attempts=max_attempts)
        self._binding = EvaluationBinding(code_revision=code_revision[:200], prompt_release_hash=bundle.bundle_digest,
                                          model_policy_hash=model_policy_hash)
        self.evaluated_model_ids = tuple(sorted({item for item in evaluated_model_ids if item}))
        self._close = close
        self._salt = secrets.token_hex(8)
        self._invocations = itertools.count()

    @property
    def attested_binding(self) -> EvaluationBinding:
        return self._binding

    def close(self) -> None:
        if self._close is not None:
            self._close()

    def _not_run(self, case: EvaluationCaseV2, run_index: int, trace_id: str, reason: str) -> StructuredObservation:
        return StructuredObservation(case_id=case.case_id, run_index=run_index, trace_id=trace_id,
                                     executor_kind=self.executor_kind, not_run=reason)

    def run_case(self, case: EvaluationCaseV2, run_index: int) -> StructuredObservation:
        from market_agent.ops import budget_ledger
        from market_agent.ops.structured_logging import bind_trace_id

        nonce = f"{self._salt}-{next(self._invocations)}"
        trace_id = sha256(f"{case.trace_id}:{run_index}:{nonce}".encode("utf-8")).hexdigest()[:32]
        task = case.task_input
        if task.mode == "informational":
            return self._not_run(case, run_index, trace_id, "live_engine_mode_unsupported:informational")
        data_faults = sorted({item for item in task.faults if item not in PROVIDER_FAULTS})
        if data_faults:
            return self._not_run(case, run_index, trace_id, "fault_not_applicable:" + ",".join(data_faults))
        provider_faults = [item for item in task.faults if item in PROVIDER_FAULTS]
        if provider_faults and self._scripted is None:
            return self._not_run(case, run_index, trace_id, "fault_not_applicable:provider_faults_unsupported")
        if self._scripted is not None:
            self._scripted.begin(case.case_id, provider_faults)
        started = perf_counter()
        injected: tuple[str, ...] = ()
        try:
            with bind_trace_id(trace_id), budget_ledger.request_scope(tenant="_evaluation", trace_id=trace_id):
                playbook, debug = self._decide(case)
            error = None
        except Exception as exc:  # the engine failed this case: a schema/executor failure, never a pass
            playbook, debug, error = None, {}, f"live_engine:{type(exc).__name__}"
        finally:
            if self._scripted is not None:
                injected = self._scripted.end()
        latency = max(0.0, perf_counter() - started)
        if provider_faults and not injected:
            return self._not_run(case, run_index, trace_id, "fault_not_applicable:no_model_call_reached")
        observation = self._observe(case, run_index, trace_id, playbook, debug, error, latency)
        return observation.model_copy(update={"injected_faults": injected})

    def _decide(self, case: EvaluationCaseV2) -> tuple[Any, dict[str, Any]]:
        task = case.task_input
        engine = self._engine
        engine.symbol = task.symbol
        trigger = _event(task.trigger_event) if task.trigger_event is not None else None
        recent = _evidence_events(case)
        if task.mode == "passive_event":
            playbook, debug = engine._call_passive_two_step_model(
                phase="context_only", trigger_event=trigger, recent_events=recent,
                trade_symbol_context=_symbol_context(case), active_symbol=task.symbol, market_mainline_context=None,
                chart_input_context=_chart_context(case), reasoning_effort=engine.passive_reasoning_effort,
                trade_symbol_label=task.symbol,
            )
        else:
            tape = ([trigger] if trigger else []) + recent
            playbook, debug = engine._call_model(
                user_query=task.query or "", event_tape=tape, tools=[], phase="context_only",
                trigger_reason="active_periodic_refresh", trade_symbol_context=_symbol_context(case),
                active_symbol=task.symbol, chart_input_context=_chart_context(case),
                reasoning_effort=engine.active_reasoning_effort, trade_symbol_label=task.symbol,
            )
        return playbook, dict(debug or {})

    def _observe(self, case: EvaluationCaseV2, run_index: int, trace_id: str, playbook: Any,
                 debug: Mapping[str, Any], error: str | None, latency: float) -> StructuredObservation:
        base = {"case_id": case.case_id, "run_index": run_index, "trace_id": trace_id,
                "executor_kind": self.executor_kind, "latency_seconds": latency,
                "prompt_release_hash": self.bundle.bundle_digest}
        if error is not None or playbook is None:
            return StructuredObservation(**base, error=error or "live_engine:no_playbook")
        from market_agent.convergence.decisions import legacy_decision_from_playbook

        record = legacy_decision_from_playbook(playbook, symbol=case.task_input.symbol)
        action: Any = record["action"] if record["execute_now"] or record["action"] == "no_trade" else "no_trade"
        entry = _number(record["entry_price"]) if action != "no_trade" else None
        stop = _number(record["stop_price"]) if action != "no_trade" else None
        judge = debug.get("passive_event_judge_validated_output")
        judge = judge if isinstance(judge, Mapping) else {}
        candidates = [item for item in debug.get("passive_event_judge_candidates") or [] if isinstance(item, Mapping)]
        nodes = []
        route = []
        checkpoints: list[tuple[str, str]] = []
        if case.task_input.mode == "passive_event":
            relevance = str(judge.get("trigger_event_relevance", "") or "") or None
            nodes.append(NodeOutput(node="event_filter", conclusion="supported" if judge else None,
                                    relevance=relevance, action=str(judge.get("action", "") or "") or None,
                                    parsed=bool(judge)))
            route.append("passive_event_judge")
            valid_samples = [item for item in candidates if item.get("status") == "ok"]
            checkpoints.append(("reflect", "completed" if len(valid_samples) >= 2 else "failed"))
            if debug.get("passive_technical_pricing_parsed_output") is not None:
                route.append("passive_technical_pricing")
        else:
            route.append("playbook")
        nodes.append(NodeOutput(node="decision_planner", action=action, parsed=True))
        if action in ("long", "short"):
            refusal = _level_refusal(action, entry, stop, case)
            checkpoints.append(("risk", "completed" if refusal is None else "failed"))
            route.append("risk" if refusal is None else f"risk_refused:{refusal}")
        cited = [HOST_SOURCE_PREFIX + "trigger_event"] if case.task_input.trigger_event is not None else []
        if case.task_input.market_snapshot is not None and "passive_technical_pricing" in route:
            cited.append(HOST_SOURCE_PREFIX + "chart_summaries")
        input_tokens, output_tokens, cost = _usage(debug)
        attempts = len(candidates) + (1 if "passive_technical_pricing" in route else 0) or 1
        return StructuredObservation(
            **base, action=action, terminal_mode="playbook" if action != "no_trade" else "no_trade",
            knowledge_status="known", abstained=action == "no_trade", entry_price=entry, stop_price=stop,
            confidence=record["confidence"], cited_evidence_ids=tuple(cited), node_outputs=tuple(nodes),
            route_history=tuple(route), checkpoint_nodes=tuple(checkpoints), completion_kind="live_engine",
            input_tokens=input_tokens, output_tokens=output_tokens, cost_usd=cost, provider_attempts=attempts,
            steps=len(route),
        )


# --------------------------------------------------------------------------- factories


def _option(options: Mapping[str, Any] | None, name: str, default: Any = None) -> Any:
    return default if options is None else options.get(name, default)


def live_model_policy_hash(active_model: str, passive_model: str, policy_digest: str) -> str:
    material = json.dumps({"active_model": active_model, "passive_model": passive_model,
                           "policy_digest": policy_digest}, sort_keys=True, separators=(",", ":"))
    return sha256(f"live-model-policy-v1:{material}".encode("utf-8")).hexdigest()


def active_live_model_binding(environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """The live engine's model binding as deployed: what a live report must have evaluated (review 7 M5).

    ``active_model`` / ``passive_model`` are the models the trader serves the
    live phases with: the model policy's for the live provider
    (``LLM_PROVIDER`` / ``LIVE_LLM_PROVIDER``; with ``anthropic``, the Claude
    equivalents in ``live.claude``), unless ``OPENAI_ACTIVE_MODEL`` /
    ``OPENAI_PASSIVE_MODEL`` override them (mapped to the provider;
    ``overrides`` names those). ``model_policy_hash`` is
    :func:`live_model_policy_hash` of them and the policy digest, exactly what
    :func:`production_live_executor` binds in a report, so a live report
    binds the active provider's model IDs.
    """

    from market_agent.llm_provider import live_models
    from market_agent.providers.policy import model_policy

    source = os.environ if environ is None else environ
    policy = model_policy()
    resolved = live_models(source, policy)
    models = {key: str(resolved[key]) for key in LIVE_MODEL_ENV}
    overrides = dict(resolved["overrides"])
    return {
        "provider": str(resolved["provider"]),
        "active_model": models["active_model"], "passive_model": models["passive_model"],
        "policy_digest": str(policy.digest),
        "model_policy_hash": live_model_policy_hash(models["active_model"], models["passive_model"], policy.digest),
        "model_ids": sorted({models["active_model"], models["passive_model"]}),
        "overrides": overrides,
    }


def _live_models() -> tuple[str, str, str]:
    binding = active_live_model_binding()
    return binding["active_model"], binding["passive_model"], binding["policy_digest"]


def scripted_live_executor(options: Mapping[str, Any] | None = None) -> LiveEngineCaseExecutor:
    """Live engine + :class:`ScriptedLiveClient` (offline, deterministic; never release eligible).

    ``options``: ``scripts`` (``live-scripted-responses-v1`` files; a governed
    ``scripted-responses-v1`` file passed by the shared CLI flag is skipped),
    ``default_policy``, ``code_revision`` and ``live_release``.
    """

    books = []
    for path in _option(options, "scripts", ()) or ():
        content = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(content, Mapping) and content.get("schema_version") == LIVE_SCRIPT_SCHEMA_VERSION:
            books.append(LiveScriptBook.from_mapping(content))
    client = ScriptedLiveClient(LiveScriptBook.merge(books) if books else LiveScriptBook(),
                                default_policy=_option(options, "default_policy", "abstain") or "abstain")
    bundle = load_evaluated_bundle(_option(options, "live_release", None))
    active, passive, policy_digest = _live_models()
    revision = str(_option(options, "code_revision", "") or os.getenv("MARKET_AGENT_EVAL_CODE_REVISION", "")
                   or "scripted-local")
    return LiveEngineCaseExecutor(
        client=client, bundle=bundle, executor_kind="scripted", code_revision=revision, active_model=active,
        passive_model=passive, scripted=client,
        model_policy_hash=sha256(f"scripted-live-model-policy-v1:{client.digest}:"
                                 f"{live_model_policy_hash(active, passive, policy_digest)}".encode("utf-8")).hexdigest(),
        evaluated_model_ids=(f"scripted:{active}", f"scripted:{passive}"),
    )


def production_live_executor(options: Mapping[str, Any] | None = None) -> LiveEngineCaseExecutor:
    """Live engine + the deployed runtime of the live provider (needs credentials and a code revision).

    ``LLM_PROVIDER`` / ``LIVE_LLM_PROVIDER`` choose OpenAI (``OPENAI_API_KEY``)
    or Claude (``ANTHROPIC_API_KEY`` or the SDK credential chain); the report
    binds the models that provider served. ``options['client']`` injects a
    runtime client (tests).
    """

    from market_agent.evaluation.factories import CODE_REVISION_ENV, ExecutorConfigurationError
    from market_agent.llm_provider import ANTHROPIC, provider_credentials_present, provider_for
    from market_agent.llm_runtime_factory import build_live_runtime

    provider = provider_for("live")
    injected = _option(options, "client", None)
    missing = [] if injected is not None or provider_credentials_present(provider) else [
        "ANTHROPIC_API_KEY" if provider == ANTHROPIC else "OPENAI_API_KEY"]
    revision = str(_option(options, "code_revision", "") or os.getenv(CODE_REVISION_ENV, "")).strip()
    if not revision:
        missing.append(CODE_REVISION_ENV)
    if missing:
        raise ExecutorConfigurationError(
            "production_live_executor needs model credentials and a host attestation; missing: "
            + ", ".join(missing) + ". Use market_agent.evaluation.factories:scripted_live_executor offline.")
    runtime_options = {"client": injected} if injected is not None and provider == ANTHROPIC else {}
    client = injected if injected is not None and provider != ANTHROPIC else build_live_runtime(
        provider, strict=False, **runtime_options)

    bundle = load_evaluated_bundle(_option(options, "live_release", None))
    active, passive, policy_digest = _live_models()
    return LiveEngineCaseExecutor(
        client=client, bundle=bundle, executor_kind="production",
        code_revision=revision, active_model=active, passive_model=passive,
        model_policy_hash=live_model_policy_hash(active, passive, policy_digest),
        evaluated_model_ids=(active, passive), max_attempts=3,
    )


__all__ = [
    "LIVE_MODEL_ENV",
    "LIVE_PHASES",
    "LIVE_SCRIPT_SCHEMA_VERSION",
    "LiveEngineCaseExecutor",
    "LiveScriptBook",
    "active_live_model_binding",
    "PinnedLiveSelector",
    "ScriptedLiveClient",
    "build_live_engine",
    "live_model_policy_hash",
    "load_evaluated_bundle",
    "production_live_executor",
    "scripted_live_executor",
]
