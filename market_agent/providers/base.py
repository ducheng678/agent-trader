"""Provider adapter interface (AGT-10).

An adapter turns one :class:`ModelRequest` into one :class:`ModelResponse`
for one provider. It owns the provider's request shape, including whether
and how the policy's ``effort`` is sent. Errors are reported as
:class:`ProviderError` with ``retryable`` set, so callers (fallback chains,
breakers) never parse provider exception types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol, runtime_checkable


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, provider: str, retryable: bool) -> None:
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable


class MalformedOutputError(ProviderError):
    """The provider answered, but the output is unusable (truncated at the
    token limit, or not the JSON the request asked for). ``response`` carries
    the usage of the call, which was spent; the router's schema-repair path
    asks once more before giving up."""

    def __init__(self, message: str, *, provider: str, response: "ModelResponse | None" = None,
                 truncated: bool = False) -> None:
        super().__init__(message, provider=provider, retryable=False)
        self.response = response
        self.truncated = truncated


@dataclass(frozen=True, slots=True)
class ModelRequest:
    model: str
    system: str
    user: str
    max_output_tokens: int = 1024
    temperature: float | None = None
    json_schema: Mapping[str, Any] | None = None
    metadata: Mapping[str, str] = field(default_factory=dict)
    # An effort level for this call; sent only when the model's policy entry
    # lists it in ``effort_levels``, otherwise the policy's effort applies.
    effort: str | None = None

    def __post_init__(self) -> None:
        if not self.model or not isinstance(self.model, str):
            raise ValueError("model request needs a model ID")
        if type(self.max_output_tokens) is not int or self.max_output_tokens <= 0:
            raise ValueError("model request max_output_tokens must be a positive integer")


@dataclass(frozen=True, slots=True)
class ModelResponse:
    provider: str
    model: str
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    request_id: str = ""
    sent_effort: str | None = None
    # ``input_tokens`` counts every input token: uncached, cache reads
    # (``cached_input_tokens``) and cache writes (``cache_write_tokens``).
    cache_write_tokens: int = 0
    stop_reason: str = ""

    def usage(self) -> dict[str, int]:
        """The usage mapping :func:`market_agent.ops.budget_ledger.estimate_cost_usd` prices."""
        return {"input_tokens": self.input_tokens, "cached_input_tokens": self.cached_input_tokens,
                "cache_write_tokens": self.cache_write_tokens, "output_tokens": self.output_tokens}


@runtime_checkable
class ProviderAdapter(Protocol):
    name: str

    def complete(self, request: ModelRequest) -> ModelResponse: ...


def classify_exception(error: BaseException, *, provider: str) -> ProviderError:
    """Map a transport or SDK exception to a :class:`ProviderError` by name and status."""

    if isinstance(error, ProviderError):
        return error
    status = getattr(error, "status_code", None) or getattr(getattr(error, "response", None), "status_code", None)
    name = type(error).__name__.lower()
    # A 429 for an exhausted quota or spend cap (OpenAI ``insufficient_quota``,
    # Anthropic ``enforced_spend_limit_reached``) cannot be cleared by a retry.
    quota = {getattr(error, "code", None), getattr(error, "error_code", None)} & {
        "insufficient_quota", "billing_hard_limit_reached", "enforced_spend_limit_reached"}
    if quota:
        return ProviderError(f"{provider} request failed: {type(error).__name__} (quota)", provider=provider,
                             retryable=False)
    retryable = (
        isinstance(error, (TimeoutError, ConnectionError))
        or any(token in name for token in ("timeout", "connection", "ratelimit", "overloaded", "internalserver"))
        or (isinstance(status, int) and (status == 429 or status >= 500))
    )
    return ProviderError(f"{provider} request failed: {type(error).__name__}", provider=provider, retryable=retryable)
