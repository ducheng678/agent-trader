"""The governed workflow's Claude client (WORKFLOW_LLM_PROVIDER=anthropic), its wiring and the embedding fallback."""

from __future__ import annotations

import json
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import pytest

from market_agent.evaluation.claude_fakes import (
    FakeAnthropicClient,
    anthropic_connection_error,
    anthropic_status_error,
    claude_message,
    json_message,
)
from market_agent.openai_usage import UsageTokens, estimate_workflow_usage_cost, workflow_model_pricing
from market_agent.ops import budget_ledger, rate_limit
from market_agent.workflow_agent_contracts import ModelTier
from market_agent.workflow_agent_driver import ModelRequest
from market_agent.workflow_claude_client import ClaudeModelClient

from market_agent.workflow_observation import AttemptUsage, CoreNodeName, TokenUsage
from market_agent.workflow_retry_policy import RetryPolicy

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}, "score": {"type": "number", "minimum": 0}},
          "required": ["answer", "score"], "additionalProperties": False}


@pytest.fixture(autouse=True)
def _clean_provider_env(monkeypatch):
    for name in ("LLM_PROVIDER", "LIVE_LLM_PROVIDER", "WORKFLOW_LLM_PROVIDER"):
        monkeypatch.delenv(name, raising=False)


def _request(tier: ModelTier = ModelTier.TERRA, *, cost_limit_usd: float = 0.5) -> ModelRequest:
    return ModelRequest(
        trace_id="1" * 32, model_tier=tier, messages=(("system", "stable system"), ("user", '{"q": 1}')),
        temperature=0.0, output_schema_id="answer-v1", output_schema_digest="a" * 64,
        output_schema_json=json.dumps(SCHEMA), deadline_epoch=100.0, attempt=0, cost_limit_usd=cost_limit_usd)


def _client(script) -> tuple[ClaudeModelClient, FakeAnthropicClient]:
    fake = FakeAnthropicClient(script)
    return ClaudeModelClient(client=fake, clock=lambda: 1.0, prompt_cache_prefix="ns"), fake


def test_tiers_map_to_the_same_level_claude_models_and_misconfiguration_is_refused():
    client, _fake = _client([])
    assert client.model_ids == {ModelTier.SOL: "claude-opus-5-5", ModelTier.TERRA: "claude-sonnet-5-5",
                                ModelTier.LUNA: "claude-haiku-5-5"}
    assert client.provider_name == "anthropic" and client.model_id_for(_request(ModelTier.LUNA)) == "claude-haiku-5-5"
    with pytest.raises(ValueError, match="Claude tiers"):
        ClaudeModelClient(client=FakeAnthropicClient([]), model_ids={
            ModelTier.SOL: "claude-opus-5-5", ModelTier.TERRA: "claude-opus-5-5", ModelTier.LUNA: "claude-haiku-5-5"})


def test_invoke_sends_a_structured_request_and_reports_the_priced_identity():
    message = json_message({"answer": "ok", "score": 1.5}, model="claude-sonnet-5-5", input_tokens=200,
                           output_tokens=50, cache_read=1000, cache_write=300, message_id="msg_1")
    client, fake = _client([message])
    response = client.invoke(_request())
    sent = fake.requests[0]
    assert sent["model"] == "claude-sonnet-5-5" and "temperature" not in sent and "thinking" not in sent
    assert sent["output_config"]["effort"] == "high"  # the policy effort of claude-sonnet-5-5, sent explicitly
    assert sent["output_config"]["format"]["schema"]["properties"]["score"] == {"type": "number"}
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert 1 <= sent["max_tokens"] <= 32000
    usage = response.usage
    assert json.loads(response.content) == {"answer": "ok", "score": 1.5}
    assert (usage.input_tokens, usage.cached_input_tokens, usage.cache_write_tokens, usage.output_tokens) == (
        1200, 1000, 300, 50)
    assert usage.provider == "anthropic" and usage.model_id == "claude-sonnet-5-5"
    assert usage.pricing_model_id == "claude-sonnet-5-5" and usage.pricing_version == "anthropic-standard-2026-11-29"
    expected = (Decimal(200) * Decimal("2.00") + Decimal(1000) * Decimal("0.10") + Decimal(300) * Decimal("2.50")
                + Decimal(50) * Decimal("10.00")) / Decimal(1_000_000)
    assert Decimal(str(usage.cost_usd)) == expected
    # The observation contract accepts the Claude priced identity and re-derives the same cost.
    AttemptUsage(workflow_id="w", trace_id="t", task_id="k", attempt=0, node=CoreNodeName("dispatch"), provider="anthropic",
                 provider_request_id="msg_1", model_id="claude-sonnet-5-5", model_tier="terra",
                 pricing_version=usage.pricing_version, pricing_model_id="claude-sonnet-5-5", pricing_band="short",
                 tokens=TokenUsage(input_tokens=1200, cached_input_tokens=1000, cache_write_tokens=300,
                                   output_tokens=50), estimated_cost_usd=usage.cost_usd, latency_ms=1,
                 source="provider_response")
    with pytest.raises(ValueError, match="does not match model tier"):
        AttemptUsage(workflow_id="w", trace_id="t", task_id="k", attempt=0, node=CoreNodeName("dispatch"), provider="anthropic",
                     provider_request_id="msg_1", model_id="claude-opus-5-5", model_tier="terra",
                     pricing_version=usage.pricing_version, pricing_model_id="claude-opus-5-5", pricing_band="short",
                     tokens=TokenUsage(input_tokens=1, output_tokens=1), estimated_cost_usd=0.0, latency_ms=1,
                     source="provider_response")


def test_a_response_from_another_model_or_a_refusal_is_not_accepted():
    client, _fake = _client([json_message({"answer": "x", "score": 1}, model="claude-opus-5-5")])
    with pytest.raises(ValueError, match="priced identity"):
        client.invoke(_request())
    client, _fake = _client([json_message({}, model="claude-sonnet-5-5", stop_reason="refusal")])
    with pytest.raises(ValueError) as refused:
        client.invoke(_request())
    assert getattr(refused.value, "code", "") == "safety" and not RetryPolicy.is_retryable(refused.value)


def test_admission_refuses_an_unaffordable_request_before_dispatch():
    client, fake = _client([json_message({"answer": "x", "score": 1}, model="claude-opus-5-5")])
    with pytest.raises(ValueError, match="reservation"):
        client.invoke(_request(ModelTier.SOL, cost_limit_usd=0.000001))
    assert fake.requests == []


def test_claude_tier_prices_come_from_the_policy():
    opus = workflow_model_pricing("claude-opus-5-5", "long")
    assert (opus.input, opus.cached_input, opus.cache_write, opus.output) == (
        Decimal("4.00"), Decimal("0.20"), Decimal("5.00"), Decimal("20.00"))
    haiku_long = workflow_model_pricing("claude-haiku-5-5", "long")
    assert haiku_long.input == Decimal("0.50")
    cost = estimate_workflow_usage_cost("claude-haiku-5-5", "short", UsageTokens(web_search_tool_calls=1000))
    assert cost == Decimal("10.00")


@pytest.mark.parametrize("error, retryable", [
    (anthropic_status_error(429, error_type="rate_limit_error", retry_after="2"), True),
    (anthropic_status_error(429, error_type="rate_limit_error", error_code="enforced_spend_limit_reached"), False),
    (anthropic_status_error(529, error_type="overloaded_error"), True),
    (anthropic_status_error(503), True),
    (anthropic_connection_error(), True),
    (anthropic_connection_error(timeout=True), True),
    (anthropic_status_error(400, error_type="invalid_request_error"), False),
    (anthropic_status_error(401, error_type="authentication_error"), False),
    (anthropic_status_error(404, error_type="not_found_error"), False),
])
def test_the_governed_retry_policy_classifies_anthropic_errors(error, retryable):
    assert RetryPolicy.is_retryable(error) is retryable


def test_the_governed_retry_policy_honours_anthropic_retry_after():
    decision = RetryPolicy(base_delay=0.0, max_delay=0.0).decide(
        anthropic_status_error(429, error_type="rate_limit_error", retry_after="2"), 0, 100.0, 1.0, 0.0,
        lambda low, high: 0.0)
    assert decision.kind == "retry" and decision.delay == 2.0


def test_budget_wrapper_and_rate_limiter_key_on_the_claude_model(monkeypatch):
    message = json_message({"answer": "ok", "score": 1}, model="claude-haiku-5-5")
    client, _fake = _client([message])
    wrapped = budget_ledger.wrap_governed_model_client(client)
    assert wrapped.provider_name == "anthropic"
    assert rate_limit.client_model_id(wrapped, _request(ModelTier.LUNA)) == "claude-haiku-5-5"
    seen: list[tuple[str, str]] = []
    real = rate_limit.RateLimitRegistry.model_call

    def spy(self, provider, model, **kwargs):
        seen.append((provider, model))
        return real(self, provider, model, **kwargs)

    monkeypatch.setattr(rate_limit.RateLimitRegistry, "model_call", spy)
    admitted: list[str] = []
    real_admit = budget_ledger.admit_call

    def spy_admit(**kwargs):
        admitted.append(kwargs["model"])
        return real_admit(**kwargs)

    monkeypatch.setattr(budget_ledger, "admit_call", spy_admit)
    response = wrapped.invoke(_request(ModelTier.LUNA))
    assert response.usage.pricing_model_id == "claude-haiku-5-5"
    assert admitted == ["claude-haiku-5-5"]
    if rate_limit.default_registry().enabled:
        assert seen == [("anthropic", "claude-haiku-5-5")]


def test_the_openai_client_keeps_the_openai_identity():
    from market_agent.workflow_openai_client import OpenAIModelClient

    client = OpenAIModelClient(api_key="sk-test")
    assert rate_limit.client_provider(budget_ledger.wrap_governed_model_client(client)) == "openai"
    assert rate_limit.client_model_id(client, _request(ModelTier.SOL)) == "gpt-5.6-sol"


def _production_dependencies(tmp_path, monkeypatch, provider: str):
    from market_agent.backend.settings import BackendSettings
    from market_agent.workflow_production_application import _production_dependencies

    monkeypatch.setenv("WORKFLOW_LLM_PROVIDER", provider)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "test")
    settings = BackendSettings(environment="test", prompt_registry_path=tmp_path / "prompts.sqlite3",
                               audit_database_path=tmp_path / "audit.sqlite3")
    semantic_cache = SimpleNamespace()
    return _production_dependencies(
        settings=settings, memory_repository=None, semantic_cache=semantic_cache, historical_answer_cache=None,
        prompt_release_manager=None, completion_hook=lambda *_args: None)


def test_production_wiring_selects_the_claude_client_and_the_local_embedding(tmp_path, monkeypatch):
    from market_agent.workflow_openai_client import OpenAIModelClient

    claude = _production_dependencies(tmp_path / "a", monkeypatch, "anthropic")
    driver = claude.driver_factory("tenant-a", lambda _usage: None)
    wrapped = driver._client
    assert isinstance(wrapped, budget_ledger.BudgetedModelClient)
    inner = wrapped.inner
    while not isinstance(inner, ClaudeModelClient):
        inner = inner.inner
    assert inner.model_ids[ModelTier.SOL] == "claude-opus-5-5"
    # Anthropic has no embeddings endpoint: no provider embedding client, no paid embedding attempt.
    assert claude.embedding_client is None and claude.semantic_embedding_attempt_limit == 0

    openai = _production_dependencies(tmp_path / "b", monkeypatch, "openai")
    inner = openai.driver_factory("tenant-a", lambda _usage: None)._client.inner
    while not isinstance(inner, OpenAIModelClient):
        inner = inner.inner
    assert openai.embedding_client is not None and openai.semantic_embedding_attempt_limit == 1


def test_unknown_provider_and_missing_anthropic_key_fail_at_startup(tmp_path, monkeypatch):
    from market_agent.backend.settings import ConfigurationError

    with pytest.raises(ConfigurationError, match="WORKFLOW_LLM_PROVIDER='bedrock'"):
        _production_dependencies(tmp_path, monkeypatch, "bedrock")
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    from market_agent.backend.settings import BackendSettings
    from market_agent.workflow_production_application import _production_dependencies as build

    monkeypatch.setenv("WORKFLOW_LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ConfigurationError, match="ANTHROPIC_API_KEY"):
        build(settings=BackendSettings(environment="test", prompt_registry_path=tmp_path / "p.sqlite3",
                                       audit_database_path=tmp_path / "a.sqlite3"),
              memory_repository=None, semantic_cache=None, historical_answer_cache=None,
              prompt_release_manager=None, completion_hook=lambda *_args: None)


def test_the_local_embedding_keeps_the_store_dimension_and_its_own_version():
    from market_agent.knowledge.text import cosine as cosine_similarity, local_embedding
    from market_agent.workflow_local_embedding import LocalSemanticEmbedder

    embedder = LocalSemanticEmbedder(1536)
    first, second = embedder.embed("btc etf inflows rise"), embedder.embed("btc etf inflows rising")
    assert first is not None and len(first) == 1536 and embedder.vector_version == "local-hash-384-v1-pad1536"
    assert embedder.model_version == "local-hash-embedding-v1"
    assert cosine_similarity(first, second) == pytest.approx(
        cosine_similarity(local_embedding("btc etf inflows rise"), local_embedding("btc etf inflows rising")))
    assert embedder.embed("") is None
    with pytest.raises(ValueError):
        LocalSemanticEmbedder(128)


def test_the_semantic_cache_context_embeds_locally_with_provider_anthropic(tmp_path, monkeypatch):
    dependencies = _production_dependencies(tmp_path, monkeypatch, "anthropic")
    driver = dependencies.driver_factory("tenant-a", lambda _usage: None)
    invocation = SimpleNamespace(
        output_schema_id="validation-v1", prompt_release_digest="p" * 64, output_schema_digest="s" * 64,
        allowed_model_tier=ModelTier.LUNA, task_kind="validate", execution_node="dispatch",
        user_payload={"claim": "btc etf inflows rose"}, cost_limit_usd=0.0, run_id="r", trace_id="t", task_id="k",
        deadline_epoch=1e12, attempt_timeout_seconds=5.0)
    request = driver._cache_context(invocation)
    assert request.vector is not None and len(request.vector) == dependencies.settings.embedding_dimension
    assert request.metadata.vector_version == "local-hash-384-v1-pad1536"
    assert request.metadata.model_version == "local-hash-embedding-v1" and request.embedding_cost_usd == 0.0


def test_the_evaluation_binding_records_the_claude_composition(tmp_path, monkeypatch):
    from market_agent.workflow_production_application import ProductionWorkflowApplication

    bindings = {}
    for provider in ("openai", "anthropic"):
        dependencies = _production_dependencies(tmp_path / provider, monkeypatch, provider)
        application = ProductionWorkflowApplication(lambda dependencies=dependencies: dependencies,
                                                    evaluation_code_revision="abc")
        bindings[provider] = application.evaluation_binding.model_policy_hash
    assert bindings["openai"] != bindings["anthropic"]


def test_a_claude_message_carries_thinking_tokens_as_reasoning():
    message = claude_message(text=json.dumps({"answer": "x", "score": 0}), model="claude-sonnet-5-5",
                             thinking_tokens=12, output_tokens=30)
    client, _fake = _client([message])
    assert client.invoke(_request()).usage.output_tokens == 30
