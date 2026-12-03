"""Claude Messages adapter for the bounded AgentDriver model boundary: the counterpart of ``OpenAIModelClient``.

Selected by ``WORKFLOW_LLM_PROVIDER=anthropic`` (or ``LLM_PROVIDER``) in
:mod:`market_agent.workflow_production_application`, and wrapped exactly like
the OpenAI client: :func:`market_agent.ops.budget_ledger.wrap_governed_model_client`
(shared-scope budget admission, spend recording, replay capture) and the
REL-07 rate limiter, which reads :attr:`ClaudeModelClient.provider_name` and
:meth:`ClaudeModelClient.model_id_for`.

Each governed tier maps to its same-level Claude model
(``workflow.claude_tiers`` of ``config/model_policy.json``: sol ->
``claude-opus-5-5``, terra -> ``claude-sonnet-5-5``, luna ->
``claude-haiku-5-5``). The request is admitted against the Claude model's
policy price before dispatch (``max_tokens`` is what the reservation can pay
for, capped at the policy's ``claude_equivalents.max_tokens``), sent through
:class:`market_agent.claude_runtime.ClaudeMessagesRuntime` (structured output
via ``output_config.format``, the policy effort as ``output_config.effort``,
no sampling parameters, ``pause_turn`` continued, refusal and truncation
raised as permanent errors), and reported as :class:`AgentUsage` with the
priced identity ``pricing_model_id=<Claude model>``,
``pricing_version=workflow.claude_pricing_version``. Usage follows the
workflow convention: ``input_tokens`` counts uncached and cache-read input,
``cache_write_tokens`` the prompt-cache writes, each at its own price.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections.abc import Callable, Mapping
from typing import Any

from market_agent.claude_runtime import ClaudeMessagesRuntime
from market_agent.openai_usage import UsageTokens, estimate_workflow_usage_cost
from market_agent.providers.policy import ModelPolicy, model_policy
from market_agent.workflow_agent_contracts import AgentUsage, ModelTier
from market_agent.workflow_agent_driver import ModelRequest, ModelResponse
from market_agent.workflow_model_budget import admit_model_cost

PROVIDER = "anthropic"


def _nonnegative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Claude response has invalid {field_name}")
    return value


def _text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Claude response has invalid {field_name}")
    return value.strip()


def _matches_priced_identity(provider_model: str, model_id: str) -> bool:
    """The configured Claude model, or a dated snapshot of it (``<id>-YYYYMMDD``)."""
    return provider_model == model_id or re.fullmatch(re.escape(model_id) + r"-\d{8}", provider_model) is not None


def default_claude_tier_models(policy: ModelPolicy | None = None) -> dict[ModelTier, str]:
    policy = policy or model_policy()
    return {tier: policy.workflow_claude_model_id(tier.value) for tier in ModelTier}


class ClaudeModelClient:
    provider_name = PROVIDER

    def __init__(self, *, client: Any = None, client_factory: Callable[..., Any] | None = None,
                 clock: Callable[[], float] = time.time, prompt_cache_prefix: str = "market-agent",
                 model_ids: Mapping[ModelTier, str] | None = None, policy: ModelPolicy | None = None) -> None:
        if not prompt_cache_prefix.strip():
            raise ValueError("Claude adapter requires a cache prefix")
        self._policy = policy or model_policy()
        expected = default_claude_tier_models(self._policy)
        resolved = dict(model_ids or expected)
        if set(resolved) != set(ModelTier) or any(
            type(value) is not str or not value.strip() for value in resolved.values()
        ):
            raise ValueError("Claude adapter requires one model identifier per tier")
        if resolved != expected:
            raise ValueError("Claude adapter model identifiers must match the policy's Claude tiers")
        self._runtime = ClaudeMessagesRuntime(client=client, client_factory=client_factory, policy=self._policy)
        self._clock = clock
        self._cache_prefix = prompt_cache_prefix.strip()
        self._model_ids = resolved
        self._pricing_version = self._policy.workflow_claude_pricing_version
        self._max_tokens = int(self._policy.claude_settings.get("max_tokens", 16000) or 16000)

    @property
    def model_ids(self) -> dict[ModelTier, str]:
        return dict(self._model_ids)

    def model_id_for(self, request: Any) -> str:
        """The Claude model a request's tier is served by (the REL-07 bucket key)."""
        return self._model_ids[ModelTier(getattr(request, "model_tier"))]

    def invoke(self, request: ModelRequest) -> ModelResponse:
        if type(request) is not ModelRequest:
            raise TypeError("Claude adapter requires a bounded ModelRequest")
        remaining = request.deadline_epoch - self._clock()
        if remaining <= 0:
            raise TimeoutError("model request deadline elapsed")
        model_id = self._model_ids[request.model_tier]
        admission = admit_model_cost(
            model_id=model_id,
            pricing_band=request.pricing_band,  # type: ignore[arg-type]
            messages=request.messages,
            output_schema_json=request.output_schema_json,
            cost_limit_usd=request.cost_limit_usd,
        )
        messages = [
            {"role": role, "content": [{"type": "input_text", "text": content}]}
            for role, content in request.messages
        ]
        schema = json.loads(request.output_schema_json)
        stable_system = request.messages[0][1] if request.messages else ""
        prompt_hash = hashlib.sha256(stable_system.encode("utf-8")).hexdigest()[:24]
        response = self._runtime.create(
            timeout=remaining,
            model=model_id,
            input=messages,
            temperature=request.temperature,  # dropped for models that reject sampling parameters
            max_output_tokens=min(admission.max_output_tokens, self._max_tokens),
            prompt_cache_key=f"{self._cache_prefix}-{request.model_tier.value}-{prompt_hash}",
            text={"format": {
                "type": "json_schema",
                "name": request.output_schema_id.replace(".", "_").replace("-", "_")[:64],
                "strict": True,
                "schema": schema,
            }},
        )
        provider_model = _text(response.model, "model id")
        if not _matches_priced_identity(provider_model, model_id):
            raise ValueError("Claude response model does not match the configured priced identity")
        usage = response.usage
        total_input = _nonnegative_int(usage.input_tokens, "input tokens")
        output_tokens = _nonnegative_int(usage.output_tokens, "output tokens")
        details = usage.input_tokens_details if isinstance(usage.input_tokens_details, Mapping) else {}
        cached_input_tokens = _nonnegative_int(details.get("cached_tokens", 0), "cached input tokens")
        cache_write_tokens = _nonnegative_int(details.get("cache_write_tokens", 0), "cache write tokens")
        if cached_input_tokens + cache_write_tokens > total_input:
            raise ValueError("Claude cache tokens exceed input tokens")
        # Workflow convention: cache writes are priced apart from input.
        input_tokens = total_input - cache_write_tokens
        web_search_tool_calls = sum(
            (item.get("type") if isinstance(item, Mapping) else getattr(item, "type", None)) == "web_search_call"
            for item in response.output
        )
        return ModelResponse(
            content=response.output_text,
            usage=AgentUsage(
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                cache_write_tokens=cache_write_tokens,
                output_tokens=output_tokens,
                web_search_tool_calls=web_search_tool_calls,
                cost_usd=float(estimate_workflow_usage_cost(
                    model_id,
                    admission.pricing_band,
                    UsageTokens(
                        input_tokens=input_tokens,
                        cached_input_tokens=cached_input_tokens,
                        cache_write_tokens=cache_write_tokens,
                        output_tokens=output_tokens,
                        web_search_tool_calls=web_search_tool_calls,
                    ),
                )),
                model_tier=request.model_tier,
                provider=PROVIDER,
                provider_request_id=_text(response.id, "response id"),
                model_id=provider_model,
                pricing_version=self._pricing_version,
                pricing_model_id=model_id,  # type: ignore[arg-type]
                pricing_band=admission.pricing_band,
            ),
        )


__all__ = ["ClaudeModelClient", "default_claude_tier_models"]
