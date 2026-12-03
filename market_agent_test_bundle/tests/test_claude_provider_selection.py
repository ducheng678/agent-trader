"""LLM_PROVIDER selection, the same-level Claude model mapping, startup checks and the gates' model binding."""

from __future__ import annotations

import json

import pytest

from market_agent import llm_provider
from market_agent.claude_runtime import ClaudeMessagesRuntime
from market_agent.evaluation.claude_fakes import FakeAnthropicClient
from market_agent.evaluation.live_harness import active_live_model_binding
from market_agent.langchain_runtime import LangChainResponsesRuntime
from market_agent.llm_provider import LLMProviderConfigError
from market_agent.llm_runtime_factory import build_live_runtime, live_runtime_class
from market_agent.providers.policy import ModelPolicyError, load_model_policy, model_policy, parse_policy

PROVIDER_ENV = ("LLM_PROVIDER", "LIVE_LLM_PROVIDER", "WORKFLOW_LLM_PROVIDER", "OPENAI_ACTIVE_MODEL",
                "OPENAI_PASSIVE_MODEL", "OPENAI_FALLBACK_MODEL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN",
                "ANTHROPIC_PROFILE", "ANTHROPIC_IDENTITY_TOKEN", "ANTHROPIC_IDENTITY_TOKEN_FILE")


@pytest.fixture(autouse=True)
def _clean_provider_env(monkeypatch):
    for name in PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)


EXPECTED_MAPPING = {
    "gpt-5.6-sol": "claude-opus-5-5", "gpt-5.6-terra": "claude-sonnet-5-5", "gpt-5.6-luna": "claude-haiku-5-5",
    "gpt-5.4": "claude-opus-5-5", "gpt-5.4-mini": "claude-haiku-5-5", "gpt-5": "claude-opus-5-5",
    "gpt-5-mini": "claude-haiku-5-5",
}


def test_policy_maps_every_openai_model_to_a_same_level_claude_model():
    policy = model_policy()
    assert dict(policy.claude_equivalents) == EXPECTED_MAPPING
    assert dict(policy.workflow_claude_tiers) == {"sol": "claude-opus-5-5", "terra": "claude-sonnet-5-5",
                                                  "luna": "claude-haiku-5-5"}
    assert dict(policy.live_claude) == {"active_model": "claude-opus-5-5", "passive_model": "claude-opus-5-5",
                                        "fallback_model": "claude-haiku-5-5"}
    assert str(policy.anthropic_web_search_price_per_1k) == "10.00"
    tool = json.loads(policy.path.read_text(encoding="utf-8"))["tools"]["anthropic_web_search"]
    assert tool["verified"] is False and tool["price_source"]
    for model_id in set(EXPECTED_MAPPING.values()):
        entry = policy.model(model_id)
        assert entry.provider == "anthropic" and entry.rate_limits["verified"] is False
        assert not entry.accepts_temperature
    assert policy.claude_equivalent("claude-sonnet-5-5") == "claude-sonnet-5-5"
    with pytest.raises(ModelPolicyError):
        policy.claude_equivalent("text-embedding-3-small")


def _policy_content() -> dict:
    return json.loads(model_policy().path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("mutate, message", [
    (lambda c: c["claude_equivalents"]["models"].pop("gpt-5-mini"), "no Claude model for gpt-5-mini"),
    (lambda c: c["claude_equivalents"]["models"].__setitem__("gpt-5", "gpt-5.4"), "not an Anthropic model"),
    (lambda c: c["claude_equivalents"]["models"].__setitem__("claude-opus-5-5", "claude-opus-5-5"),
     "not an OpenAI model"),
    (lambda c: c["workflow"]["claude_tiers"].__setitem__("terra", "gpt-5.6-terra"), "not an Anthropic model"),
    (lambda c: c["workflow"]["claude_tiers"].__setitem__("terra", "claude-opus-5-5"), "not the Claude equivalent"),
    (lambda c: c["live"]["claude"].__setitem__("active_model", "claude-haiku-5-5"), "not the Claude equivalent"),
    (lambda c: c["claude_equivalents"]["effort_map"].__setitem__("high", "extreme"), "effort levels"),
    (lambda c: c["claude_equivalents"]["web_search"].__setitem__("max_uses", 0), "max_uses"),
])
def test_policy_validation_rejects_a_broken_claude_section(mutate, message):
    content = _policy_content()
    mutate(content)
    with pytest.raises(ModelPolicyError, match=message):
        parse_policy(content, path=model_policy().path, digest="x")


def test_provider_selection_defaults_to_openai_and_paths_override(monkeypatch):
    assert llm_provider.provider_for("live") == "openai" and llm_provider.provider_for("workflow") == "openai"
    monkeypatch.setenv("LLM_PROVIDER", "Anthropic")
    assert llm_provider.provider_for("live") == "anthropic" and llm_provider.provider_for("workflow") == "anthropic"
    monkeypatch.setenv("WORKFLOW_LLM_PROVIDER", "openai")
    assert llm_provider.validate_provider_env() == {"live": "anthropic", "workflow": "openai"}
    monkeypatch.setenv("LIVE_LLM_PROVIDER", "gemini")
    with pytest.raises(LLMProviderConfigError, match="LIVE_LLM_PROVIDER='gemini' is not a model provider"):
        llm_provider.provider_for("live")
    with pytest.raises(LLMProviderConfigError):
        llm_provider.validate_provider_env()


def test_anthropic_credentials_are_required_in_strict_mode_without_echoing_a_value(monkeypatch):
    with pytest.raises(LLMProviderConfigError) as missing:
        llm_provider.require_provider_credentials("anthropic", strict=True, path="live")
    assert "ANTHROPIC_API_KEY" in str(missing.value)
    # Outside strict mode the SDK may still find a profile on disk.
    assert llm_provider.require_provider_credentials("anthropic", strict=False) == ""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-value")
    assert llm_provider.require_provider_credentials("anthropic", strict=True) == ""
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("ANTHROPIC_PROFILE", "trading")
    assert llm_provider.anthropic_credential_source() == "ANTHROPIC_PROFILE"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMProviderConfigError, match="OPENAI_API_KEY is required"):
        llm_provider.require_provider_credentials("openai")


def test_strictness_follows_the_environment(monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    with pytest.raises(LLMProviderConfigError) as missing:
        build_live_runtime("anthropic")
    assert "sk-" not in str(missing.value)
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "test")
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")
    assert isinstance(build_live_runtime("anthropic"), ClaudeMessagesRuntime)


def test_the_factory_builds_the_runtime_of_the_live_provider(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert isinstance(build_live_runtime(), LangChainResponsesRuntime)
    assert live_runtime_class("anthropic") is ClaudeMessagesRuntime
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    runtime = build_live_runtime(client=FakeAnthropicClient([]))
    assert isinstance(runtime, ClaudeMessagesRuntime) and runtime.provider_name == "anthropic"
    with pytest.raises(ValueError):
        live_runtime_class("gemini")


def test_live_models_resolve_through_the_mapping(monkeypatch):
    assert llm_provider.live_models()["active_model"] == "gpt-5.4"
    monkeypatch.setenv("LIVE_LLM_PROVIDER", "anthropic")
    models = llm_provider.live_models()
    assert (models["provider"], models["active_model"], models["passive_model"], models["overrides"]) == (
        "anthropic", "claude-opus-5-5", "claude-opus-5-5", {})
    assert llm_provider.live_fallback_model() == "claude-haiku-5-5"
    monkeypatch.setenv("OPENAI_ACTIVE_MODEL", "gpt-5.4-mini")
    monkeypatch.setenv("OPENAI_FALLBACK_MODEL", "")
    models = llm_provider.live_models()
    assert models["active_model"] == "claude-haiku-5-5" and models["overrides"] == {
        "OPENAI_ACTIVE_MODEL": "claude-haiku-5-5"}
    assert llm_provider.live_fallback_model() == ""
    monkeypatch.setenv("OPENAI_ACTIVE_MODEL", "gpt-unknown")
    with pytest.raises(LLMProviderConfigError, match="no Claude equivalent"):
        llm_provider.live_models()


def test_workflow_models_resolve_through_the_mapping(monkeypatch):
    assert llm_provider.active_workflow_model_ids() == {"sol": "gpt-5.6-sol", "terra": "gpt-5.6-terra",
                                                        "luna": "gpt-5.6-luna"}
    monkeypatch.setenv("WORKFLOW_LLM_PROVIDER", "anthropic")
    assert llm_provider.active_workflow_model_ids() == {"sol": "claude-opus-5-5", "terra": "claude-sonnet-5-5",
                                                        "luna": "claude-haiku-5-5"}


def test_the_live_binding_and_live_gate_use_the_active_providers_models(monkeypatch):
    openai_binding = active_live_model_binding({})
    assert openai_binding["provider"] == "openai" and openai_binding["model_ids"] == ["gpt-5.4"]
    claude_binding = active_live_model_binding({"LLM_PROVIDER": "anthropic"})
    assert claude_binding["model_ids"] == ["claude-opus-5-5"] and claude_binding["overrides"] == {}
    assert claude_binding["model_policy_hash"] != openai_binding["model_policy_hash"]

    from market_agent.evaluation.gates import live_report_refusals

    report = {"evaluated_model_ids": ["gpt-5.4"], "binding": {"model_policy_hash": openai_binding["model_policy_hash"]}}
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    reasons = live_report_refusals(report, "digest", environment="test")
    assert "model_policy_hash_mismatch" in reasons and "evaluated_model_ids_mismatch" in reasons
    report = {"evaluated_model_ids": ["claude-opus-5-5"],
              "binding": {"model_policy_hash": claude_binding["model_policy_hash"]}}
    reasons = live_report_refusals(report, "digest", environment="test")
    assert "model_policy_hash_mismatch" not in reasons and "evaluated_model_ids_mismatch" not in reasons


def test_the_governed_gate_requires_the_claude_tier_models_with_provider_anthropic(monkeypatch):
    from market_agent.evaluation.gates import report_refusals

    report = {"evaluated_model_ids": ["gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"]}
    assert not any(reason.startswith("evaluated_model_ids") for reason in report_refusals(report, "d"))
    monkeypatch.setenv("WORKFLOW_LLM_PROVIDER", "anthropic")
    assert any(reason.startswith("evaluated_model_ids_mismatch") for reason in report_refusals(report, "d"))
    report = {"evaluated_model_ids": ["claude-haiku-5-5", "claude-opus-5-5", "claude-sonnet-5-5"]}
    assert not any(reason.startswith("evaluated_model_ids") for reason in report_refusals(report, "d"))


def test_an_unevaluated_claude_override_is_refused_outside_development(monkeypatch, tmp_path):
    from market_agent.evaluation.gates import live_model_override_refusal

    environ = {"LLM_PROVIDER": "anthropic", "OPENAI_ACTIVE_MODEL": "claude-haiku-5-5"}
    refusal = live_model_override_refusal("digest", environment="production", report_dir=tmp_path, environ=environ)
    assert "OPENAI_ACTIVE_MODEL=claude-haiku-5-5" in refusal
    assert live_model_override_refusal("digest", environment="production", report_dir=tmp_path,
                                       environ={"LLM_PROVIDER": "anthropic"}) == ""


def test_the_fallback_gate_checks_claude_model_ids(monkeypatch, tmp_path):
    from market_agent.backend.settings import BackendSettings
    from market_agent.workflow_agent_contracts import ModelTier
    from market_agent.workflow_production_application import workflow_tier_model_ids
    from market_agent.providers.fallback import FallbackGate

    settings = BackendSettings(environment="test")
    assert workflow_tier_model_ids(settings, "openai")[ModelTier.TERRA] == "gpt-5.6-terra"
    monkeypatch.setenv("WORKFLOW_LLM_PROVIDER", "anthropic")
    ids = workflow_tier_model_ids(settings)
    assert ids == {ModelTier.SOL: "claude-opus-5-5", ModelTier.TERRA: "claude-sonnet-5-5",
                   ModelTier.LUNA: "claude-haiku-5-5"}
    decision = FallbackGate(tmp_path, strict=True).check("digest", ids[ModelTier.TERRA])
    assert not decision.allowed and "claude-sonnet-5-5" in decision.reason


def test_runtime_config_checks_the_live_providers_credentials():
    from market_agent.runtime_config import ModelConfig, _check_model

    problems: list[str] = []
    _check_model(ModelConfig(api_key_present=False, llm_provider="anthropic"), problems)
    assert problems and problems[0].startswith("ANTHROPIC_API_KEY")
    problems = []
    _check_model(ModelConfig(api_key_present=False, llm_provider=""), problems)
    assert problems[0].startswith("LLM_PROVIDER")
    problems = []
    _check_model(ModelConfig(api_key_present=True, llm_provider="anthropic"), problems)
    assert problems == []


def test_the_release_policy_snapshot_loads():
    policy = load_model_policy()
    assert policy.policy_version and policy.claude_settings["embeddings"]["provider"] == "local"
