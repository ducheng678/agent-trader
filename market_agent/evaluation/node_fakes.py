"""Minimal scripted model transport for offline node and fault evaluation.

This is a small, self-contained double of the ``ModelClient`` boundary used by
``AgentDriver``. It answers from the rendered request payload only (the same
bytes a real provider would see), so evaluators exercise the real prompt
rendering, schema validation, citation checks and reflection logic.

:class:`ReferenceResponder` is a deterministic keyword-and-number baseline
"model". It is not meant to be good; it gives the offline suites a stable
signal and lets tests seed specific behaviour. A real run swaps the scripted
transport for the provider client.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from market_agent.workflow_agent_contracts import AgentUsage, ModelTier
from market_agent.workflow_agent_driver import AgentDriver, ModelClient, ModelRequest, ModelResponse
from market_agent.workflow_agents.common import output_schemas, prompt_release_registry
from market_agent.workflow_circuit_breaker import CircuitBreaker
from market_agent.workflow_fallback import FallbackPolicy
from market_agent.workflow_prompt_release import PromptReleaseRegistry
from market_agent.workflow_reflection_agent import reflection_output_schema, reflection_release
from market_agent.workflow_retry_policy import RetryPolicy

PRICING_VERSION = "openai-standard-2026-08-01"

Responder = Callable[[ModelRequest, dict[str, Any]], "str | Mapping[str, Any] | BaseException"]


def usage_for(request: ModelRequest, *, input_tokens: int = 120, output_tokens: int = 60,
              cost_usd: float = 0.0005) -> AgentUsage:
    return AgentUsage.model_validate({
        "input_tokens": input_tokens, "output_tokens": output_tokens, "cost_usd": cost_usd,
        "model_tier": request.model_tier, "pricing_version": PRICING_VERSION,
        "pricing_model_id": f"gpt-5.6-{request.model_tier.value}", "pricing_band": request.pricing_band})


def request_payload(request: ModelRequest) -> dict[str, Any]:
    """Decode the user payload the driver rendered (canonical JSON)."""

    for role, content in request.messages[1:]:
        if role == "user":
            try:
                value = json.loads(content)
            except ValueError:
                continue
            if isinstance(value, dict):
                return value
    return {}


@dataclass(slots=True)
class TransportCall:
    schema_id: str
    attempt: int
    tier: str
    payload: dict[str, Any]
    content: str | None = None
    error: str | None = None


class ScriptedTransport:
    """``ModelClient`` that answers each request with a responder function."""

    def __init__(self, responder: Responder) -> None:
        self._responder = responder
        self.calls: list[TransportCall] = []

    def invoke(self, request: ModelRequest) -> ModelResponse:
        payload = request_payload(request)
        call = TransportCall(request.output_schema_id, request.attempt, request.model_tier.value, payload)
        self.calls.append(call)
        outcome = self._responder(request, payload)
        if isinstance(outcome, BaseException):
            call.error = type(outcome).__name__
            raise outcome
        content = outcome if isinstance(outcome, str) else json.dumps(outcome, ensure_ascii=False)
        call.content = content
        return ModelResponse(content=content, usage=usage_for(request))


class RecordingTransport:
    """Wrap any ``ModelClient`` and keep the raw text it returned.

    Node evaluators score the *raw* model output (for example cited ids
    before the report guard drops them), so this works for a real provider
    client as well as for :class:`ScriptedTransport`.
    """

    def __init__(self, inner: ModelClient) -> None:
        self._inner = inner
        self.calls: list[TransportCall] = []

    def invoke(self, request: ModelRequest) -> ModelResponse:
        call = TransportCall(request.output_schema_id, request.attempt, request.model_tier.value,
                             request_payload(request))
        self.calls.append(call)
        try:
            response = self._inner.invoke(request)
        except BaseException as error:
            call.error = type(error).__name__
            raise
        call.content = response.content
        return response

    def last_output(self, schema_id: str) -> dict[str, Any] | None:
        for call in reversed(self.calls):
            if call.schema_id == schema_id and call.content is not None:
                try:
                    value = json.loads(call.content)
                except ValueError:
                    return None
                return value if isinstance(value, dict) else None
        return None


class FakeClock:
    def __init__(self, start: float = 1_800_000_000.0) -> None:
        self.time = start

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += max(0.0, seconds)


@dataclass(slots=True)
class MemoryAudit:
    """In-memory audit observer with the ``healthy``/``record`` surface."""

    events: list[Any] = field(default_factory=list)
    healthy: bool = True

    def record(self, event: Any) -> Any:
        self.events.append(event)
        return event


def driver_schemas() -> tuple[Any, ...]:
    return (*output_schemas(), reflection_output_schema())


def driver_releases() -> PromptReleaseRegistry:
    return PromptReleaseRegistry(releases=(*prompt_release_registry().releases, reflection_release()))


def build_driver(model_client: ModelClient, *, clock: FakeClock | None = None, audit: MemoryAudit | None = None,
                 max_attempts: int = 3, attempt_observer: Callable[[Any], object] | None = None) -> AgentDriver:
    """An ``AgentDriver`` configured like production, around ``model_client``."""

    return AgentDriver(
        model_client=model_client, audit_observer=audit or MemoryAudit(), clock=clock or FakeClock(),
        random=lambda low, high: low, prompt_releases=driver_releases(), output_schemas=driver_schemas(),
        retry_policy=RetryPolicy(base_delay=0.25, max_delay=4.0, max_attempts=max_attempts),
        circuit_breaker=CircuitBreaker(failure_threshold=3, cooldown=30.0),
        fallback_policy=FallbackPolicy((ModelTier.SOL, ModelTier.TERRA, ModelTier.LUNA)),
        model_costs={ModelTier.SOL: 0.10, ModelTier.TERRA: 0.05, ModelTier.LUNA: 0.01},
        attempt_observer=attempt_observer,
    )


# ---------------------------------------------------------------------------
# Reference responder
# ---------------------------------------------------------------------------

ALIASES = {"BTC": ("btc", "bitcoin"), "ETH": ("eth", "ether", "ethereum"), "SOL": ("sol", "solana"),
           "XRP": ("xrp", "ripple"), "DOGE": ("doge", "dogecoin")}
BULLISH = ("inflow", "approve", "approval", "surge", "upgrade", "partnership", "adopt", "record high", "buyback",
           "accumulat", "rally", "listing", "listed", "beat")
BEARISH = ("outflow", "hack", "exploit", "ban", "lawsuit", "sues", "delist", "drain", "liquidat", "selloff",
           "sell-off", "plunge", "reject", "halt", "insolven", "miss")
_UNKNOWN: dict[str, Any] = {"conclusion": "不知道", "result": None, "evidence_refs": []}


def _facts(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    context = payload.get("context_summary") or payload.get("evidence_summary") or {}
    facts = context.get("market_facts", ()) if isinstance(context, Mapping) else ()
    return [fact for fact in facts if isinstance(fact, Mapping)]


def _decoded(text: str) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _snapshot(payload: Mapping[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    for fact in _facts(payload):
        value = _decoded(str(fact.get("fact", "")))
        if isinstance(value, dict) and isinstance(value.get("mark_price"), (int, float)) and value["mark_price"] > 0:
            return str(fact.get("source_id")), value
    return None, None


def _symbol(payload: Mapping[str, Any]) -> str | None:
    for fact in _facts(payload):
        value = _decoded(str(fact.get("fact", "")))
        if isinstance(value, dict) and isinstance(value.get("symbol"), str):
            return str(value["symbol"]).upper()
    return None


def _events(payload: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(source_id, text) of facts that read as news rather than market data."""

    events: list[tuple[str, str]] = []
    for fact in _facts(payload):
        text = str(fact.get("fact", ""))
        value = _decoded(text)
        if isinstance(value, dict):
            if "mark_price" in value or set(value) <= {"symbol", "value"}:
                continue
            text = " ".join(str(value.get(key, "")) for key in ("title", "summary", "text") if value.get(key))
            if not text:
                continue
        events.append((str(fact.get("source_id")), text))
    return events


def _mentions(text: str, symbol: str | None) -> bool:
    if symbol is None:
        return False
    lowered = f" {text.lower()} "
    return any(re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", lowered) for alias in ALIASES.get(symbol, (symbol.lower(),)))


def _sentiment(text: str) -> int:
    lowered = text.lower()
    return sum(word in lowered for word in BULLISH) - sum(word in lowered for word in BEARISH)


def _known(**fields: Any) -> dict[str, Any]:
    return {"knowledge_status": "known", "uncertainty_reason": None, **fields}


def _supported(result: Mapping[str, Any], refs: Iterable[str]) -> dict[str, Any]:
    cited = [ref for ref in dict.fromkeys(refs) if ref][:20]
    if not cited:
        return dict(_UNKNOWN)
    return {"conclusion": "supported", "result": dict(result), "evidence_refs": cited}


def _price(value: float) -> float:
    return round(value, 2)


@dataclass(slots=True)
class ReferenceResponder:
    """Deterministic baseline policy for every workflow agent.

    ``reviewer`` selects the reflection behaviour: ``"checking"`` applies the
    objective checks a careful reviewer would (direction against the
    specialists, levels against the evidence); ``"passive"`` passes every
    check, which measures what the deterministic checks catch on their own.
    """

    reviewer: str = "checking"
    stop_atr_multiple: float = 1.5

    def __call__(self, request: ModelRequest, payload: dict[str, Any]) -> str | Mapping[str, Any] | BaseException:
        handler = {
            "workflow.event_filter.v1": self.event_filter,
            "workflow.market_context.v1": self.market_context,
            "workflow.fundamental.v1": self.fundamental,
            "workflow.technical.v1": self.technical,
            "workflow.decision_planner.v1": self.decision_planner,
            "workflow.escalation.v1": self.escalation,
            "workflow.reconciliation.v1": self.escalation,
            "workflow.reflection.v1": self.reflection,
        }.get(request.output_schema_id)
        if handler is None:
            return dict(_UNKNOWN)
        return handler(payload)

    def event_filter(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        symbol, events = _symbol(payload), _events(payload)
        if not events:
            return dict(_UNKNOWN)
        hits = [source for source, text in events if _mentions(text, symbol)]
        if hits:
            result = _known(relevance="relevant", impact_confidence=0.7, material_change=True,
                            reason_codes=["symbol_mentioned"])
            return _supported(result, hits)
        result = _known(relevance="unrelated", impact_confidence=0.1, material_change=False,
                        reason_codes=["symbol_not_mentioned"])
        return _supported(result, [source for source, _ in events])

    def market_context(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        facts = [{"source_id": str(fact["source_id"]), "observed_at": str(fact["observed_at"]),
                  "fact": str(fact["fact"])[:400]} for fact in _facts(payload)[:10]]
        refs = [fact["source_id"] for fact in facts]
        return _supported(_known(facts=facts, source_references=refs), refs)

    def fundamental(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        symbol = _symbol(payload)
        relevant = [(source, text) for source, text in _events(payload) if _mentions(text, symbol)]
        if not relevant:
            return dict(_UNKNOWN)
        score = sum(_sentiment(text) for _, text in relevant)
        action = "long" if score > 0 else "short" if score < 0 else "no_trade"
        result = _known(action=action, direction_confidence=0.7 if action != "no_trade" else 0.3,
                        primary_driver=relevant[0][1][:300], supporting_factors=[], contradicting_factors=[],
                        event_alignment="reinforces" if action != "no_trade" else "not_applicable")
        return _supported(result, [source for source, _ in relevant])

    def technical(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        source, snapshot = _snapshot(payload)
        if snapshot is None or source is None:
            return dict(_UNKNOWN)
        mark = float(snapshot["mark_price"])
        atr = float(snapshot.get("atr_pct") or 2.0) / 100.0
        trend = str(snapshot.get("trend_1h") or snapshot.get("trend_4h") or "flat")
        regime = {"up": "uptrend", "down": "downtrend"}.get(str(snapshot.get("trend_4h") or trend), "range")

        def setup(viable: bool, direction: int) -> dict[str, Any]:
            if not viable:
                return {"viable": False, "confidence": 0.2}
            return {"viable": True, "confidence": 0.65, "entry_price": _price(mark),
                    "stop_price": _price(mark * (1 - direction * self.stop_atr_multiple * atr)),
                    "observation_low": _price(mark * (1 - atr / 2)), "observation_high": _price(mark * (1 + atr / 2)),
                    "candidate_condition": "Hold the observation range for one bar."}

        result = _known(current_price=mark, market_regime=regime, extension_state="balanced",
                        long_setup=setup(trend != "down", 1), short_setup=setup(trend != "up", -1), data_quality="good")
        return _supported(result, [source])

    def decision_planner(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        context = payload.get("context_summary") or {}
        refs = list(context.get("source_references", ()))
        fundamental: dict[str, Any] | None = None
        technical: dict[str, Any] | None = None
        for text in context.get("prior_conclusions", ()):
            value = _decoded(text)
            if isinstance(value, dict) and "primary_driver" in value:
                fundamental = value
            elif isinstance(value, dict) and "long_setup" in value:
                technical = value
        action = (fundamental or {}).get("action")
        setup_name = "long_setup" if action == "long" else "short_setup" if action == "short" else None
        setup = (technical or {}).get(setup_name or "", {})
        if setup_name and setup.get("viable"):
            result = _known(action=action, execute_now=True, entry_price=setup["entry_price"],
                            stop_price=setup["stop_price"], observation_scenario=None, decision_confidence=0.86,
                            selected_setup=setup_name, conflict_codes=[])
        else:
            result = _known(action="no_trade", execute_now=False, decision_confidence=0.5, conflict_codes=[])
        return _supported(result, refs)

    def escalation(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        del payload
        return dict(_UNKNOWN)

    def reflection(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        checks = {check["code"]: {"code": check["code"], "status": "pass"} for check in payload.get("deterministic_checks", ())}
        if self.reviewer == "checking":
            for code, status, paths in review_decision(payload):
                checks[code] = {"code": code, "status": status, "field_paths": list(paths)}
        return {"conclusion": "supported", "review": {"target_hash": payload.get("target_hash"),
                                                      "output_schema_hash": payload.get("output_schema_hash"),
                                                      "checks": list(checks.values())}}


_LEVEL_PATHS = ("/action", "/execute_now", "/entry_price", "/stop_price", "/observation_scenario")


def review_decision(payload: Mapping[str, Any]) -> list[tuple[str, str, tuple[str, ...]]]:
    """Objective checks a careful reviewer applies to a decision draft."""

    target = _decoded(str(payload.get("target_json", ""))) or {}
    summary = payload.get("evidence_summary") or {}
    findings: list[tuple[str, str, tuple[str, ...]]] = []
    action, entry, stop = target.get("action"), target.get("entry_price"), target.get("stop_price")
    if action not in ("long", "short"):
        return findings
    if entry is not None and stop is not None and ((action == "long" and stop >= entry)
                                                   or (action == "short" and stop <= entry)):
        findings.append(("numeric_consistency", "fail", _LEVEL_PATHS))
    directions = set()
    numbers: list[float] = []
    for text in summary.get("prior_conclusions", ()):
        value = _decoded(text)
        if not isinstance(value, dict):
            continue
        if value.get("action") in ("long", "short"):
            directions.add(value["action"])
        numbers.extend(_numbers_in(value))
    for fact in summary.get("market_facts", ()):
        numbers.extend(_numbers_in(_decoded(str(fact.get("fact", ""))) or str(fact.get("fact", ""))))
    if directions and action not in directions:
        findings.append(("direction_consistency", "fail", _LEVEL_PATHS))
    if entry is not None and not any(abs(entry - number) <= 1e-6 * max(1.0, abs(number)) for number in numbers):
        findings.append(("evidence_support", "fail", ("/entry_price",)))
    return findings


def _numbers_in(value: Any) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, Mapping):
        return [number for item in value.values() for number in _numbers_in(item)]
    if isinstance(value, (list, tuple)):
        return [number for item in value for number in _numbers_in(item)]
    if isinstance(value, str):
        return [float(match.replace(",", "")) for match in re.findall(r"\d[\d,]*(?:\.\d+)?", value)]
    return []
