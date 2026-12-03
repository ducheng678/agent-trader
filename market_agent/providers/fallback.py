"""Evaluation gate for fallback models, and a provider router (AGT-10).

A fallback model changes decisions, so it must pass the same gate as a
prompt (blueprint SD section 15). The rule: a model listed as a fallback for
a node may serve only when a signed, release-eligible evaluation report
exists for **(prompt digest, model ID)**. The report is the one EVAL-08
accepts (:func:`market_agent.evaluation.gates.report_refusals` returns
nothing for the prompt digest) and its body lists the model in
``evaluated_model_ids`` (covered by the report hash and HMAC). Without such
a report the fallback is disabled in strict mode; outside strict mode it is
allowed with a log line.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from market_agent.providers.base import (
    MalformedOutputError,
    ModelRequest,
    ModelResponse,
    ProviderAdapter,
    ProviderError,
)
from market_agent.providers.policy import ModelPolicy, model_policy

_logger = logging.getLogger(__name__)
REPORT_DIR_ENV = "MARKET_AGENT_PROMPT_GATE_REPORT_DIR"
EVALUATED_MODELS_FIELD = "evaluated_model_ids"


@dataclass(frozen=True, slots=True)
class FallbackDecision:
    model_id: str
    allowed: bool
    reason: str
    report: str | None = None


def evaluated_model_ids(report: Mapping[str, Any]) -> frozenset[str]:
    value = report.get(EVALUATED_MODELS_FIELD)
    if not isinstance(value, list):
        return frozenset()
    return frozenset(item for item in value if isinstance(item, str) and item)


class FallbackGate:
    def __init__(self, report_dir: Path | str | None = None, *, environment: str | None = None,
                 strict: bool | None = None) -> None:
        from market_agent.security.environment import environment_name, is_strict

        if report_dir is None:
            from market_agent.evaluation.gates import REPOSITORY_ROOT

            configured = os.getenv("MARKET_AGENT_PROMPT_GATE_REPORT_DIR", "").strip()
            report_dir = Path(configured) if configured else REPOSITORY_ROOT / "evals" / "reports"
        self.report_dir = Path(report_dir)
        self.environment = (environment or environment_name() or "production").strip().lower()
        self.strict = is_strict() if strict is None else bool(strict)

    def check(self, prompt_digest: str, model_id: str) -> FallbackDecision:
        report = self._find(prompt_digest, model_id)
        if report is not None:
            return FallbackDecision(model_id, True, "evaluated", str(report))
        if not self.strict:
            return FallbackDecision(model_id, True, "not strict: allowed without an evaluation report")
        return FallbackDecision(model_id, False, f"no signed release-eligible report for prompt "
                                                 f"{prompt_digest[:12]} and model {model_id} in {self.report_dir}")

    def allowed(self, prompt_digest: str, model_ids: Iterable[str]) -> tuple[FallbackDecision, ...]:
        decisions = tuple(self.check(prompt_digest, model_id) for model_id in model_ids)
        for decision in decisions:
            if not decision.allowed:
                _logger.warning("fallback model %s disabled: %s", decision.model_id, decision.reason)
        return decisions

    def _find(self, prompt_digest: str, model_id: str) -> Path | None:
        from market_agent.evaluation.gates import report_refusals

        if not self.report_dir.is_dir():
            return None
        for path in sorted(self.report_dir.glob("*/report.json")):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(report, dict) or model_id not in evaluated_model_ids(report):
                continue
            if not report_refusals(report, prompt_digest, environment=self.environment):
                return path
        return None


REPAIR_INSTRUCTION = (
    "Your previous answer could not be used ({problem}). Answer again with exactly one JSON object that "
    "matches the required schema, with no other text, and keep every string field short."
)


def estimate_text_tokens(*texts: str) -> int:
    """Input tokens for the budget projection: 4 characters per token, as the live path counts."""
    return sum(len(text or "") // 4 + 1 for text in texts)


class ProviderRouter:
    """Pick the adapter for a model from the policy; fall back only to gated models.

    With ``budgeted=True`` every attempt (primary, fallback, repair) is
    admitted by :func:`market_agent.ops.budget_ledger.admit_call` before it is
    sent (the projection is the prompt estimate plus ``max_output_tokens`` at
    the model's policy price) and settled with its actual usage afterwards,
    under ``budget_tenant`` (default: the bound tenant, else ``live``) and
    ``budget_path``. A refusal raises
    :class:`~market_agent.ops.budget_ledger.BudgetExhaustedError`, which is
    not a :class:`ProviderError`: no fallback serves it, the caller fails.

    Every attempt also takes the model's REL-07 request and token buckets
    (``rate_limits``, default the process registry) and opens an OBS-02
    ``model.call`` span. A rate-limit refusal is a retryable
    :class:`ProviderError`, like a provider 429.
    """

    def __init__(self, adapters: Mapping[str, ProviderAdapter], *, policy: ModelPolicy | None = None,
                 budgeted: bool = False, budget_path: str = "provider", budget_tenant: str | None = None,
                 rate_limits: Any = None) -> None:
        self._adapters = dict(adapters)
        # REL-07: a :class:`market_agent.ops.rate_limit.RateLimitRegistry`; default the process one.
        self._rate_limits = rate_limits
        self._policy = policy
        self.budgeted = bool(budgeted)
        self.budget_path = budget_path
        self.budget_tenant = budget_tenant

    @property
    def policy(self) -> ModelPolicy:
        return self._policy or model_policy()

    @property
    def rate_limits(self) -> Any:
        if self._rate_limits is None:
            from market_agent.ops import rate_limit

            return rate_limit.default_registry()
        return self._rate_limits

    def adapter_for(self, model_id: str) -> ProviderAdapter:
        provider = self.policy.model(model_id).provider
        adapter = self._adapters.get(provider)
        if adapter is None:
            raise ProviderError(f"no adapter configured for provider {provider}", provider=provider, retryable=False)
        return adapter

    def _attempt(self, request: ModelRequest, *, agent: str) -> ModelResponse:
        """One attempt: REL-07 rate limits, an OBS-02 ``model.call`` span, then the (budgeted) call."""
        from market_agent.ops import rate_limit, tracing

        adapter = self.adapter_for(request.model)
        provider = str(getattr(adapter, "name", "") or self.policy.model(request.model).provider)
        tokens = estimate_text_tokens(request.system, request.user) + request.max_output_tokens
        with tracing.model_call_span(provider=provider, model=request.model,
                                     phase=agent or str(request.metadata.get("agent", "") or "")) as span:
            try:
                with self.rate_limits.model_call(provider, request.model, tokens=tokens):
                    response = self._budgeted_attempt(adapter, request, agent=agent)
            except rate_limit.RateLimitExceededError as error:
                span.set_outcome("rate_limited")
                # Classified like a provider 429: retryable, so fallbacks and breakers treat it so.
                raise ProviderError(f"{provider} request refused by the client rate limit: {error}",
                                    provider=provider, retryable=True) from error
            span.record_usage(input_tokens=response.input_tokens, output_tokens=response.output_tokens,
                              cached_input_tokens=response.cached_input_tokens)
            span.set_outcome("success", **{"gen_ai.response.model": response.model})
            return response

    def _budgeted_attempt(self, adapter: ProviderAdapter, request: ModelRequest, *, agent: str) -> ModelResponse:
        if not self.budgeted:
            return adapter.complete(request)
        from market_agent.ops import budget_ledger

        admission = budget_ledger.admit_call(
            model=request.model, input_tokens=estimate_text_tokens(request.system, request.user),
            output_tokens=request.max_output_tokens, tenant=self.budget_tenant, path=self.budget_path,
            agent=agent or str(request.metadata.get("agent", "") or ""))
        try:
            response = adapter.complete(request)
        except MalformedOutputError as error:
            # The provider answered: its tokens were spent.
            if error.response is not None:
                admission.settle(usage=error.response.usage(), model=request.model)
            else:
                admission.release()
            raise
        except BaseException:
            admission.release()
            raise
        admission.settle(usage=response.usage(), model=request.model)
        return response

    def complete(self, request: ModelRequest, *, fallbacks: Sequence[str] = (),
                 gate: FallbackGate | None = None, prompt_digest: str = "", agent: str = "") -> ModelResponse:
        """Primary first; on a retryable failure, each fallback the gate allows, in order."""

        try:
            return self._attempt(request, agent=agent)
        except ProviderError as error:
            if not error.retryable or not fallbacks:
                raise
            last = error
        for model_id in fallbacks:
            if gate is not None and not gate.check(prompt_digest, model_id).allowed:
                continue
            candidate = replace(request, model=model_id)
            try:
                return self._attempt(candidate, agent=agent)
            except ProviderError as error:
                last = error
                if not error.retryable:
                    break
        raise last

    def complete_json(self, request: ModelRequest, *, fallbacks: Sequence[str] = (),
                      gate: FallbackGate | None = None, prompt_digest: str = "", agent: str = "",
                      repairs: int = 1) -> tuple[dict[str, Any], ModelResponse]:
        """:meth:`complete` and parse one JSON object, with up to ``repairs`` schema-repair retries.

        Truncated output (``max_tokens``) and text that is not one JSON
        object are both malformed: the request is sent again with the
        problem (never the rejected text) appended. Still malformed after the
        repairs raises :class:`MalformedOutputError`.
        """
        attempt = request
        problem = ""
        provider = ""
        for remaining in range(max(0, int(repairs)), -1, -1):
            try:
                response = self.complete(attempt, fallbacks=fallbacks, gate=gate, prompt_digest=prompt_digest,
                                         agent=agent)
                data = json.loads(response.text)
                if not isinstance(data, dict):
                    raise ValueError("the answer is not a JSON object")
                return data, response
            except MalformedOutputError as error:
                problem = "the output was truncated at the token limit" if error.truncated else str(error)
                provider = error.provider
            except ValueError as error:
                problem = f"the output was not one valid JSON object ({type(error).__name__})"
                provider = self.policy.model(attempt.model).provider
            if remaining <= 0:
                break
            _logger.warning("model %s output malformed (%s); schema repair", attempt.model, problem)
            attempt = replace(request, user=request.user + "\n\n" + REPAIR_INSTRUCTION.format(problem=problem))
        raise MalformedOutputError(f"model output malformed after schema repair: {problem}", provider=provider)


def default_adapters(*, anthropic_client: Any = None, openai_client: Any = None, timeout: float = 60.0,
                     anthropic_api_key: str | None = None,
                     openai_api_key: str | None = None) -> dict[str, ProviderAdapter]:
    """One adapter per policy provider, built the same way; SDKs are imported only on first use.

    Each adapter takes an injected client (tests) or builds its official SDK
    client with ``max_retries=0`` (the key argument, else the SDK's own
    environment lookup: ``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY``).
    """
    from market_agent.providers.anthropic_adapter import AnthropicAdapter
    from market_agent.providers.openai_adapter import OpenAIAdapter

    return {"anthropic": AnthropicAdapter(client=anthropic_client, api_key=anthropic_api_key, timeout=timeout),
            "openai": OpenAIAdapter(client=openai_client, api_key=openai_api_key, timeout=timeout)}
