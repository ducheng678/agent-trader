"""Anthropic Messages API adapter: the second provider for fallback and guarding (AGT-10).

The ``anthropic`` package is optional and imported only when the adapter
first makes a call without an injected client; it is not in
``requirements.lock`` today, so a host that wants this provider installs it
and sets ``ANTHROPIC_API_KEY``. The policy's effort is sent as
``output_config.effort``, the documented Messages API parameter.
"""

from __future__ import annotations

from typing import Any, Callable

from market_agent.providers.base import ModelRequest, ModelResponse, ProviderError, classify_exception
from market_agent.providers.policy import ModelPolicy, model_policy


class AnthropicAdapter:
    name = "anthropic"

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
                try:
                    import anthropic
                except ImportError as error:
                    raise ProviderError("the anthropic package is not installed", provider=self.name,
                                        retryable=False) from error
                self._client = anthropic.Anthropic(api_key=self._api_key, timeout=self._timeout, max_retries=0)
        return self._client

    def complete(self, request: ModelRequest) -> ModelResponse:
        policy = self._policy or model_policy()
        entry = policy.model(request.model)
        if entry.provider != self.name:
            raise ProviderError(f"{request.model} is not an Anthropic model", provider=self.name, retryable=False)
        kwargs: dict[str, Any] = {
            "model": request.model,
            "max_tokens": request.max_output_tokens,
            "system": request.system,
            "messages": [{"role": "user", "content": request.user}],
        }
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        sent_effort = entry.effort if entry.sends_effort else None
        output_config: dict[str, Any] = {}
        if sent_effort is not None:
            output_config["effort"] = sent_effort
        if request.json_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": dict(request.json_schema)}
        if output_config:
            kwargs["output_config"] = output_config
        try:
            response = self._sdk().messages.create(**kwargs)
        except ProviderError:
            raise
        except Exception as error:  # noqa: BLE001 - classified for the caller
            raise classify_exception(error, provider=self.name) from error
        if getattr(response, "stop_reason", None) == "refusal":
            raise ProviderError("anthropic model refused the request", provider=self.name, retryable=False)
        text = "".join(str(getattr(block, "text", "") or "") for block in getattr(response, "content", []) or []
                       if getattr(block, "type", "") == "text")
        usage = getattr(response, "usage", None)
        return ModelResponse(
            provider=self.name,
            model=str(getattr(response, "model", request.model) or request.model),
            text=text,
            input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            cached_input_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
            request_id=str(getattr(response, "id", "") or ""),
            sent_effort=sent_effort,
        )
