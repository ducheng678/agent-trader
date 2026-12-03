"""Which model provider serves each LLM path: OpenAI (default) or Anthropic Claude.

``LLM_PROVIDER`` (``openai`` | ``anthropic``, default ``openai``) selects the
provider of every path; ``LIVE_LLM_PROVIDER`` (the trader's live engine) and
``WORKFLOW_LLM_PROVIDER`` (the governed workflow) override it for one path.
Any other value fails at startup (:class:`LLMProviderConfigError`).

With ``anthropic`` each path resolves its model through the model policy's
``claude_equivalents`` (``config/model_policy.json``): the same-level Claude
model of the OpenAI model the path would have used. The live engine's
OpenAI-named settings (``OPENAI_ACTIVE_MODEL``, timeouts, retries, effort,
search mode) keep applying; a model override names either provider's model
and is mapped to its Claude counterpart.

Credentials: the OpenAI paths need ``OPENAI_API_KEY`` as before. An Anthropic
path needs ``ANTHROPIC_API_KEY`` or another source of the SDK's credential
chain (``ANTHROPIC_AUTH_TOKEN``, ``ANTHROPIC_PROFILE``, workload identity
federation). In strict mode (live trading, real orders, or any environment
other than development/test) one of those variables must be set at startup;
:func:`require_provider_credentials` says which, never the value.

The security reviewers and the evaluation judge already call Claude through
:mod:`market_agent.providers` whatever this setting is.
"""

from __future__ import annotations

import os
from typing import Any, Literal, Mapping, Optional

from market_agent.providers.policy import ModelPolicy, ModelPolicyError, model_policy

OPENAI = "openai"
ANTHROPIC = "anthropic"
PROVIDERS = (OPENAI, ANTHROPIC)
DEFAULT_PROVIDER = OPENAI
PROVIDER_ENV = "LLM_PROVIDER"
PATH_PROVIDER_ENV = {"live": "LIVE_LLM_PROVIDER", "workflow": "WORKFLOW_LLM_PROVIDER"}
# The SDK's credential chain (anthropic.Anthropic() reads these); a profile on
# disk is also honoured by the SDK but cannot be seen from the environment.
ANTHROPIC_CREDENTIAL_ENV = (
    "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE",
    "ANTHROPIC_IDENTITY_TOKEN", "ANTHROPIC_IDENTITY_TOKEN_FILE",
)
LIVE_MODEL_ENV = {"active_model": "OPENAI_ACTIVE_MODEL", "passive_model": "OPENAI_PASSIVE_MODEL"}
Path = Literal["live", "workflow"]


class LLMProviderConfigError(RuntimeError):
    """The provider selection or its credentials are invalid (raised at startup)."""


def _source(env: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if env is None else env


def _parse(name: str, raw: Any) -> str:
    value = str(raw or "").strip().lower()
    if value not in PROVIDERS:
        raise LLMProviderConfigError(f"{name}={str(raw or '').strip()!r} is not a model provider; "
                                     f"use one of {', '.join(PROVIDERS)}")
    return value


def provider_for(path: Path, env: Optional[Mapping[str, str]] = None) -> str:
    """The provider of ``path`` (``live`` or ``workflow``): its override, else ``LLM_PROVIDER``, else openai."""
    if path not in PATH_PROVIDER_ENV:
        raise ValueError(f"unknown LLM path {path!r}")
    source = os.environ if env is None else env
    override = source.get("LIVE_LLM_PROVIDER") if path == "live" else source.get("WORKFLOW_LLM_PROVIDER")
    if override is not None and str(override).strip():
        return _parse(PATH_PROVIDER_ENV[path], override)
    raw = source.get("LLM_PROVIDER")
    if raw is not None and str(raw).strip():
        return _parse(PROVIDER_ENV, raw)
    return DEFAULT_PROVIDER


def validate_provider_env(env: Optional[Mapping[str, str]] = None) -> dict[str, str]:
    """Both paths' providers; raises :class:`LLMProviderConfigError` on any unknown value."""
    source = os.environ if env is None else env
    for name, raw in (("LLM_PROVIDER", source.get("LLM_PROVIDER")),
                      ("LIVE_LLM_PROVIDER", source.get("LIVE_LLM_PROVIDER")),
                      ("WORKFLOW_LLM_PROVIDER", source.get("WORKFLOW_LLM_PROVIDER"))):
        if raw is not None and str(raw).strip():
            _parse(name, raw)
    return {path: provider_for(path, source) for path in PATH_PROVIDER_ENV}  # type: ignore[arg-type]


def anthropic_credential_source(env: Optional[Mapping[str, str]] = None) -> str:
    """The name of the first Anthropic credential variable that is set, else ""."""
    source = os.environ if env is None else env
    values = {
        "ANTHROPIC_API_KEY": source.get("ANTHROPIC_API_KEY"),
        "ANTHROPIC_AUTH_TOKEN": source.get("ANTHROPIC_AUTH_TOKEN"),
        "ANTHROPIC_PROFILE": source.get("ANTHROPIC_PROFILE"),
        "ANTHROPIC_IDENTITY_TOKEN": source.get("ANTHROPIC_IDENTITY_TOKEN"),
        "ANTHROPIC_IDENTITY_TOKEN_FILE": source.get("ANTHROPIC_IDENTITY_TOKEN_FILE"),
    }
    for name in ANTHROPIC_CREDENTIAL_ENV:
        if str(values.get(name, "") or "").strip():
            return name
    return ""


def require_provider_credentials(provider: str, *, env: Optional[Mapping[str, str]] = None,
                                 strict: Optional[bool] = None, path: str = "") -> str:
    """Check ``provider``'s credentials at startup; returns the OpenAI key ("" for Anthropic).

    OpenAI: ``OPENAI_API_KEY`` is required (unchanged). Anthropic: in strict
    mode one of :data:`ANTHROPIC_CREDENTIAL_ENV` must be set; outside it the
    SDK may still find a profile on disk, so a missing variable is allowed.
    The error names the variables, never a value.
    """
    source = os.environ if env is None else env
    where = f" for the {path} path" if path else ""
    if provider == OPENAI:
        key = str(source.get("OPENAI_API_KEY", "") or "").strip()
        if not key:
            raise LLMProviderConfigError(f"OPENAI_API_KEY is required{where} (LLM provider openai)")
        return key
    if provider != ANTHROPIC:
        raise LLMProviderConfigError(f"unknown LLM provider {provider!r}")
    if strict is None:
        from market_agent.security.environment import is_strict

        strict = is_strict(env)
    if strict and not anthropic_credential_source(source):
        raise LLMProviderConfigError(
            f"LLM provider anthropic{where} needs ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN, ANTHROPIC_PROFILE or "
            "workload identity federation) in strict mode; none is set")
    try:
        import anthropic  # noqa: F401
    except ImportError as error:
        raise LLMProviderConfigError("LLM provider anthropic needs the anthropic package "
                                     "(pip install -r requirements.txt)") from error
    return ""


def provider_credentials_present(provider: str, env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether the environment names a credential for ``provider`` (no strictness, no import)."""
    source = os.environ if env is None else env
    if provider == ANTHROPIC:
        return bool(anthropic_credential_source(source))
    return bool(str(source.get("OPENAI_API_KEY", "") or "").strip())


# --------------------------------------------------------------------------- model resolution


def map_model(model_id: str, provider: str, policy: Optional[ModelPolicy] = None) -> str:
    """``model_id`` as served by ``provider``: unchanged for OpenAI, its Claude equivalent for Anthropic."""
    model_id = str(model_id or "").strip()
    if provider == OPENAI or not model_id:
        return model_id
    try:
        return (policy or model_policy()).claude_equivalent(model_id)
    except ModelPolicyError as error:
        raise LLMProviderConfigError(str(error)) from error


def live_policy_model(name: str, provider: str, policy: Optional[ModelPolicy] = None) -> str:
    """The policy's live ``name`` (``active_model``, ``passive_model``, ``fallback_model``) for ``provider``."""
    policy = policy or model_policy()
    configured = str(policy.live.get(name, "") or "")
    if provider == OPENAI:
        return configured
    claude = str(policy.live_claude.get(name, "") or "")
    return claude or map_model(configured, provider, policy)


def live_models(env: Optional[Mapping[str, str]] = None, policy: Optional[ModelPolicy] = None) -> dict[str, Any]:
    """The live engine's provider and models as deployed.

    ``active_model`` / ``passive_model``: the policy's for the live provider,
    or ``OPENAI_ACTIVE_MODEL`` / ``OPENAI_PASSIVE_MODEL`` mapped to the
    provider (``overrides`` names those that differ from the policy's).
    """
    source = os.environ if env is None else env
    policy = policy or model_policy()
    provider = provider_for("live", source)
    models: dict[str, str] = {}
    overrides: dict[str, str] = {}
    for key, env_name in LIVE_MODEL_ENV.items():
        configured = live_policy_model(key, provider, policy)
        # Literal reads (documented by scripts/config/env_inventory.py).
        raw = source.get("OPENAI_ACTIVE_MODEL") if env_name == "OPENAI_ACTIVE_MODEL" else source.get("OPENAI_PASSIVE_MODEL")
        value = configured if raw is None else map_model(str(raw), provider, policy)
        models[key] = value
        if value != configured:
            overrides[env_name] = value
    return {"provider": provider, **models, "overrides": overrides}


def live_fallback_model(env: Optional[Mapping[str, str]] = None, policy: Optional[ModelPolicy] = None) -> str:
    """``OPENAI_FALLBACK_MODEL`` (or the policy's), mapped to the live provider ("" disables it)."""
    source = os.environ if env is None else env
    policy = policy or model_policy()
    provider = provider_for("live", source)
    raw = source.get("OPENAI_FALLBACK_MODEL")
    if raw is None:
        return live_policy_model("fallback_model", provider, policy)
    return map_model(str(raw).strip(), provider, policy)


def workflow_model_id(tier: str, provider: str, openai_model_id: str,
                      policy: Optional[ModelPolicy] = None) -> str:
    """The governed tier's model ID for ``provider`` (``openai_model_id`` is the settings' pinned ID)."""
    if provider == OPENAI:
        return openai_model_id
    policy = policy or model_policy()
    try:
        return policy.workflow_claude_model_id(tier)
    except ModelPolicyError:
        return map_model(openai_model_id, provider, policy)


def active_workflow_model_ids(env: Optional[Mapping[str, str]] = None,
                              policy: Optional[ModelPolicy] = None) -> dict[str, str]:
    """``{tier: model ID}`` the governed workflow serves with its provider (``WORKFLOW_LLM_PROVIDER``)."""
    policy = policy or model_policy()
    provider = provider_for("workflow", env)
    return {tier: workflow_model_id(tier, provider, policy.workflow_model_id(tier), policy)
            for tier in ("sol", "terra", "luna")}


__all__ = [
    "ANTHROPIC", "ANTHROPIC_CREDENTIAL_ENV", "DEFAULT_PROVIDER", "LIVE_MODEL_ENV", "LLMProviderConfigError",
    "active_workflow_model_ids",
    "OPENAI", "PATH_PROVIDER_ENV", "PROVIDERS", "PROVIDER_ENV", "anthropic_credential_source",
    "live_fallback_model", "live_models", "live_policy_model", "map_model", "provider_credentials_present",
    "provider_for", "require_provider_credentials", "validate_provider_env", "workflow_model_id",
]
