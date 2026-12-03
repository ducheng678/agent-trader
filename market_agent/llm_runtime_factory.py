"""The one place the live engine's model runtime is chosen by provider.

:func:`build_live_runtime` returns the OpenAI Responses runtime
(:class:`~market_agent.langchain_runtime.LangChainResponsesRuntime`) or the
Claude Messages runtime (:class:`~market_agent.claude_runtime.ClaudeMessagesRuntime`)
for the live provider (:func:`market_agent.llm_provider.provider_for`). Both
take the same ``create(timeout=..., **kwargs)`` call and return the same
response shape. The trader (:mod:`market_agent.agent_runtime`), the live
evaluation harness, the chaos suite and the replay re-run build their runtime
here.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from market_agent.llm_provider import ANTHROPIC, OPENAI, provider_for, require_provider_credentials


def live_runtime_class(provider: str) -> type:
    """The runtime class of ``provider`` (``openai`` or ``anthropic``)."""
    if provider == OPENAI:
        from market_agent.langchain_runtime import LangChainResponsesRuntime

        return LangChainResponsesRuntime
    if provider == ANTHROPIC:
        from market_agent.claude_runtime import ClaudeMessagesRuntime

        return ClaudeMessagesRuntime
    raise ValueError(f"unknown LLM provider {provider!r}")


def build_live_runtime(provider: Optional[str] = None, *, env: Optional[Mapping[str, str]] = None,
                       api_key: Optional[str] = None, strict: Optional[bool] = None, **options: Any) -> Any:
    """The live runtime for ``provider`` (default: the live path's configured provider).

    Credentials are checked first (:func:`market_agent.llm_provider.require_provider_credentials`):
    OpenAI needs ``OPENAI_API_KEY`` (or ``api_key``); Anthropic needs the SDK
    credential chain in strict mode. ``options`` go to the runtime (an
    injected ``client`` for the Claude runtime in tests).
    """
    provider = provider or provider_for("live", env)
    if provider == OPENAI:
        key = api_key if api_key is not None else require_provider_credentials(OPENAI, env=env, path="live")
        return live_runtime_class(OPENAI)(api_key=key, **options)
    if "client" not in options:
        require_provider_credentials(ANTHROPIC, env=env, strict=strict, path="live")
    return live_runtime_class(ANTHROPIC)(**options)


def runtime_provider(runtime: Any) -> str:
    """The provider a runtime (or a scripted stand-in) speaks: ``provider_name``, else openai."""
    return str(getattr(runtime, "provider_name", "") or OPENAI)


__all__ = ["build_live_runtime", "live_runtime_class", "runtime_provider"]
