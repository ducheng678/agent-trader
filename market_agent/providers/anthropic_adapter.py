"""Anthropic Messages API adapter: the second provider for fallback and guarding (AGT-10).

The adapter calls the official ``anthropic`` SDK (pinned in
``requirements.lock``): without an injected client it builds
``anthropic.Anthropic(api_key=..., timeout=..., max_retries=0)``, which reads
``ANTHROPIC_API_KEY`` (or the SDK credential chain) when no key is given.
``client`` / ``client_factory`` stay injectable for tests;
:class:`HttpMessagesClient` is a stdlib transport kept for injected
``http_post`` seams (tests, hosts without the SDK). The policy's effort is
sent as ``output_config.effort``, the documented Messages API parameter; a
JSON schema goes in ``output_config.format``, adapted by
:mod:`market_agent.claude_schema` (the same adaptation the live and governed
Claude paths use). Thinking is never sent (Claude Opus 5.5 rejects disabling
it) and no server-side refusal fallback is enabled.

Request shape is driven by the policy entry: ``temperature`` is sent only
when the entry's ``capabilities.temperature`` is not false (the 5.5 family
rejects it). A response that stopped at ``max_tokens`` is truncated output:
it raises :class:`MalformedOutputError` (carrying the spent usage), which the
router's schema-repair path handles. Usage counts cache reads
(``cache_read_input_tokens``) and cache writes (``cache_creation_input_tokens``)
as input, so they are priced and charged.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Callable, Mapping

from market_agent.providers.base import (
    MalformedOutputError,
    ModelRequest,
    ModelResponse,
    ProviderError,
    classify_exception,
)
from market_agent.providers.policy import ModelEntry, ModelPolicy, model_policy

ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
HttpPost = Callable[[str, Mapping[str, str], bytes, float], bytes]


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _int(value: Any, name: str) -> int:
    try:
        return max(0, int(_field(value, name, 0) or 0))
    except (TypeError, ValueError):
        return 0


def _urllib_post(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> bytes:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https URL
        data: bytes = response.read()
        return data


class AnthropicHttpError(RuntimeError):
    def __init__(self, message: str, *, error_type: str = "") -> None:
        super().__init__(message)
        self.error_type = error_type
        # Lets classify_exception see overload / rate-limit answers as retryable.
        self.status_code = {"overloaded_error": 529, "rate_limit_error": 429, "api_error": 500}.get(error_type)


class HttpMessagesClient:
    """``client.messages.create(**kwargs)`` over a plain HTTPS POST (no SDK)."""

    def __init__(self, *, api_key: str, timeout: float = 60.0, url: str = ANTHROPIC_API_URL,
                 anthropic_version: str = ANTHROPIC_VERSION, http_post: HttpPost | None = None) -> None:
        self._api_key = api_key
        self._timeout = timeout
        self._url = url
        self._version = anthropic_version
        self._post = http_post or _urllib_post
        self.messages = self

    def create(self, **kwargs: Any) -> Mapping[str, Any]:
        headers = {"x-api-key": self._api_key, "anthropic-version": self._version,
                   "content-type": "application/json"}
        raw = self._post(self._url, headers, json.dumps(kwargs).encode("utf-8"), self._timeout)
        payload = json.loads(raw)
        if not isinstance(payload, Mapping):
            raise AnthropicHttpError("anthropic response is not an object")
        if payload.get("type") == "error":
            error = payload.get("error")
            error_type = str(error.get("type", "")) if isinstance(error, Mapping) else ""
            raise AnthropicHttpError("anthropic API returned an error", error_type=error_type)
        return payload


def response_from_message(message: Any, *, provider: str, request_model: str,
                          sent_effort: str | None) -> ModelResponse:
    usage = _field(message, "usage")
    uncached = _int(usage, "input_tokens")
    cache_read = _int(usage, "cache_read_input_tokens")
    cache_write = _int(usage, "cache_creation_input_tokens")
    text = "".join(str(_field(block, "text", "") or "") for block in (_field(message, "content", []) or [])
                   if _field(block, "type", "") == "text")
    return ModelResponse(
        provider=provider,
        model=str(_field(message, "model", request_model) or request_model),
        text=text,
        input_tokens=uncached + cache_read + cache_write,
        output_tokens=_int(usage, "output_tokens"),
        cached_input_tokens=cache_read,
        cache_write_tokens=cache_write,
        request_id=str(_field(message, "id", "") or ""),
        sent_effort=sent_effort,
        stop_reason=str(_field(message, "stop_reason", "") or ""),
    )


def _effort(entry: ModelEntry, request: ModelRequest) -> str | None:
    if request.effort and request.effort in entry.effort_levels:
        return request.effort
    return entry.effort if entry.sends_effort else None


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

    def request_kwargs(self, request: ModelRequest) -> tuple[dict[str, Any], str | None]:
        """The Messages API arguments for ``request`` and the effort they send."""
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
        if request.temperature is not None and entry.accepts_temperature:
            kwargs["temperature"] = request.temperature
        sent_effort = _effort(entry, request)
        output_config: dict[str, Any] = {}
        if sent_effort is not None:
            output_config["effort"] = sent_effort
        if request.json_schema is not None:
            from market_agent.claude_schema import claude_output_schema, unwrap_format

            schema, _removed = claude_output_schema(unwrap_format(dict(request.json_schema)))
            output_config["format"] = {"type": "json_schema", "schema": schema}
        if output_config:
            kwargs["output_config"] = output_config
        return kwargs, sent_effort

    def complete(self, request: ModelRequest) -> ModelResponse:
        kwargs, sent_effort = self.request_kwargs(request)
        try:
            message = self._sdk().messages.create(**kwargs)
        except ProviderError:
            raise
        except Exception as error:  # noqa: BLE001 - classified for the caller
            raise classify_exception(error, provider=self.name) from error
        response = response_from_message(message, provider=self.name, request_model=request.model,
                                         sent_effort=sent_effort)
        if response.stop_reason == "refusal":
            raise ProviderError("anthropic model refused the request", provider=self.name, retryable=False)
        if response.stop_reason in {"max_tokens", "model_context_window_exceeded"}:
            raise MalformedOutputError(
                f"anthropic output truncated at max_tokens={request.max_output_tokens}",
                provider=self.name, response=response, truncated=True)
        return response
