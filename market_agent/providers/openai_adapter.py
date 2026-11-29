"""OpenAI Responses API adapter (the existing provider)."""

from __future__ import annotations

from typing import Any, Callable

from market_agent.providers.base import (
    MalformedOutputError,
    ModelRequest,
    ModelResponse,
    ProviderError,
    classify_exception,
)
from market_agent.providers.policy import ModelPolicy, model_policy


class OpenAIAdapter:
    """``responses.create`` with the policy's effort sent as ``reasoning.effort`` when verified.

    The ``openai`` package is imported only when no client is injected.
    """

    name = "openai"

    def __init__(self, *, client: Any = None, api_key: str | None = None, timeout: float = 60.0,
                 policy: ModelPolicy | None = None, client_factory: Callable[..., Any] | None = None) -> None:
        self._client = client
        self._api_key = api_key
        self._timeout = timeout
        self._policy = policy
        self._factory = client_factory

    def _sdk(self) -> Any:
        if self._client is None:
            if self._factory is not None:
                self._client = self._factory(api_key=self._api_key, timeout=self._timeout)
            else:
                from openai import OpenAI

                self._client = OpenAI(api_key=self._api_key, timeout=self._timeout, max_retries=0)
        return self._client

    def complete(self, request: ModelRequest) -> ModelResponse:
        policy = self._policy or model_policy()
        entry = policy.model(request.model)
        if entry.provider != self.name:
            raise ProviderError(f"{request.model} is not an OpenAI model", provider=self.name, retryable=False)
        kwargs: dict[str, Any] = {
            "model": request.model,
            "input": [
                {"role": "system", "content": [{"type": "input_text", "text": request.system}]},
                {"role": "user", "content": [{"type": "input_text", "text": request.user}]},
            ],
            "max_output_tokens": request.max_output_tokens,
        }
        if request.temperature is not None and entry.accepts_temperature:
            kwargs["temperature"] = request.temperature
        if request.effort and request.effort in entry.effort_levels:
            sent_effort: str | None = request.effort
        else:
            sent_effort = entry.effort if entry.sends_effort else None
        if sent_effort is not None:
            kwargs["reasoning"] = {"effort": sent_effort}
        if request.json_schema is not None:
            kwargs["text"] = {"format": dict(request.json_schema)}
        try:
            response = self._sdk().responses.create(**kwargs)
        except Exception as error:  # noqa: BLE001 - classified for the caller
            raise classify_exception(error, provider=self.name) from error
        usage = getattr(response, "usage", None)
        details = getattr(usage, "input_tokens_details", None)
        incomplete = getattr(getattr(response, "incomplete_details", None), "reason", None)
        result = ModelResponse(
            provider=self.name,
            model=str(getattr(response, "model", request.model) or request.model),
            text=str(getattr(response, "output_text", "") or ""),
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            cached_input_tokens=int(getattr(details, "cached_tokens", 0) or 0),
            request_id=str(getattr(response, "id", "") or ""),
            sent_effort=sent_effort,
            stop_reason=str(incomplete or getattr(response, "status", "") or ""),
        )
        if incomplete == "max_output_tokens":
            raise MalformedOutputError(f"openai output truncated at max_output_tokens={request.max_output_tokens}",
                                       provider=self.name, response=result, truncated=True)
        return result
