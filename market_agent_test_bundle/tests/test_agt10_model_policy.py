"""AGT-10: one versioned model policy, provider adapters, and the fallback-model gate."""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from market_agent.providers.anthropic_adapter import AnthropicAdapter
from market_agent.providers.base import ModelRequest, ProviderError, classify_exception
from market_agent.providers.fallback import FallbackGate, ProviderRouter, evaluated_model_ids
from market_agent.providers.openai_adapter import OpenAIAdapter
from market_agent.providers.policy import ModelPolicyError, load_model_policy, model_policy, parse_policy

ROOT = Path(__file__).resolve().parents[2]
POLICY = ROOT / "config" / "model_policy.json"


def test_policy_entries_carry_dates_sources_and_verification():
    policy = load_model_policy(POLICY)
    raw = json.loads(POLICY.read_text(encoding="utf-8"))
    assert raw["schema_version"] == "model-policy-v1" and raw["policy_version"]
    for model_id, entry in policy.models.items():
        assert entry.price_as_of and entry.price_source, model_id
        if not entry.verified:
            assert entry.raw["verification_note"], model_id
    # What could be checked against the provider's docs on 2026-11-29.
    assert {model_id for model_id, entry in policy.models.items() if entry.verified} == {
        "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"}
    opus = policy.model("claude-opus-5-5")
    assert opus.pinned and opus.price("standard")["input"] == Decimal("4.00")
    assert opus.price("standard")["output"] == Decimal("20.00") and opus.effort == "medium"


def test_routing_pricing_and_live_defaults_read_the_policy():
    from market_agent.openai_usage import WORKFLOW_MODEL_PRICING_USD_PER_1M, get_openai_model_pricing
    from market_agent.tool_calling import DEFAULT_FALLBACK_MODEL
    from market_agent.workflow_model_budget import WORKFLOW_PRICING_VERSION
    from market_agent.workflow_model_routing import policies

    policy = model_policy()
    assert {tier.model for item in policies().values() for tier in item.tiers} == set(policy.workflow_tiers.values())
    assert all(tier.effort is None for item in policies().values() for tier in item.tiers)
    terra = policy.model("gpt-5.6-terra").price("short")
    assert WORKFLOW_MODEL_PRICING_USD_PER_1M["gpt-5.6-terra"]["short"].output == terra["output"]
    assert get_openai_model_pricing("gpt-5.4") == {"input": 1.25, "cached_input": 0.125, "output": 10.0}
    assert get_openai_model_pricing("gpt-5.4-mini-2026-01-01") == {"input": 0.25, "cached_input": 0.025, "output": 2.0}
    assert get_openai_model_pricing("text-embedding-3-small") is None
    assert get_openai_model_pricing("gpt-5.6-terra") is None
    assert DEFAULT_FALLBACK_MODEL == policy.live_fallback_model == "gpt-5.4-mini"
    assert WORKFLOW_PRICING_VERSION == policy.workflow_pricing_version == "openai-standard-2026-08-01"


def test_code_defaults_that_still_name_models_agree_with_the_policy():
    from market_agent.backend.settings import BackendSettings
    from market_agent.evaluation.judge import DEFAULT_JUDGE_MODEL
    from market_agent.runtime_config import RuntimeConfig
    from market_agent.workflow_embedding_client import EMBEDDING_INPUT_PRICE_PER_MILLION, EMBEDDING_MODEL_ID

    policy = model_policy()
    fields = {item.name: item.default_factory() for item in BackendSettings.__dataclass_fields__.values()
              if item.name.startswith("workflow_") and item.name.endswith("_model_id")}
    assert fields == {f"workflow_{tier}_model_id": model for tier, model in policy.workflow_tiers.items()}
    assert DEFAULT_JUDGE_MODEL == policy.security["judge_model"]
    assert EMBEDDING_MODEL_ID == policy.embedding_model
    assert EMBEDDING_INPUT_PRICE_PER_MILLION == policy.model(EMBEDDING_MODEL_ID).price("standard")["input"]
    # runtime_config validates the trader's settings with its own literal defaults.
    source = (ROOT / "market_agent" / "runtime_config.py").read_text(encoding="utf-8")
    assert RuntimeConfig is not None
    assert f'_field("OPENAI_ACTIVE_MODEL", "{policy.live["active_model"]}")' in source
    assert f'_field("OPENAI_PASSIVE_MODEL", "{policy.live["passive_model"]}")' in source


def test_malformed_policies_are_refused():
    content = json.loads(POLICY.read_text(encoding="utf-8"))
    broken = json.loads(json.dumps(content))
    broken["models"]["gpt-5.4"]["pricing_usd_per_1m"]["standard"]["input"] = 1.25
    with pytest.raises(ModelPolicyError, match="decimal string"):
        parse_policy(broken, path=POLICY, digest="x")
    broken = json.loads(json.dumps(content))
    del broken["models"]["gpt-5.4"]["verification_note"]
    with pytest.raises(ModelPolicyError, match="verification_note"):
        parse_policy(broken, path=POLICY, digest="x")
    broken = json.loads(json.dumps(content))
    broken["workflow"]["tiers"]["sol"] = "not-a-model"
    with pytest.raises(ModelPolicyError, match="unknown model"):
        parse_policy(broken, path=POLICY, digest="x")


def test_policy_path_can_be_overridden(tmp_path, monkeypatch):
    content = json.loads(POLICY.read_text(encoding="utf-8"))
    content["policy_version"] = "test"
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    monkeypatch.setenv("MODEL_POLICY_PATH", str(path))
    assert model_policy().policy_version == "test"


# -- adapters -------------------------------------------------------------------


class _AnthropicClient:
    def __init__(self, response=None, error=None):
        self.calls: list[dict] = []
        self.messages = self
        self._response = response
        self._error = error

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error is not None:
            raise self._error
        return self._response


def _anthropic_response(text="{}", stop_reason="end_turn"):
    return SimpleNamespace(
        id="msg_1", model="claude-opus-5-5", stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=11, output_tokens=7, cache_read_input_tokens=3))


def test_anthropic_adapter_sends_the_policy_effort_and_schema():
    client = _AnthropicClient(_anthropic_response('{"ok": true}'))
    response = AnthropicAdapter(client=client).complete(ModelRequest(
        model="claude-opus-5-5", system="sys", user="hello", max_output_tokens=64,
        json_schema={"type": "object"}))
    call = client.calls[0]
    assert call["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": {"type": "object"}}}
    assert call["system"] == "sys" and call["messages"] == [{"role": "user", "content": "hello"}]
    # input_tokens counts every input token: 11 uncached plus 3 cache reads.
    assert (response.text, response.input_tokens, response.cached_input_tokens) == ('{"ok": true}', 14, 3)
    assert response.sent_effort == "medium" and response.provider == "anthropic"


def test_anthropic_adapter_refuses_other_providers_refusals_and_a_missing_sdk(monkeypatch):
    with pytest.raises(ProviderError, match="not an Anthropic model"):
        AnthropicAdapter(client=_AnthropicClient()).complete(ModelRequest(model="gpt-5.4", system="", user=""))
    with pytest.raises(ProviderError, match="refused") as refused:
        AnthropicAdapter(client=_AnthropicClient(_anthropic_response(stop_reason="refusal"))).complete(
            ModelRequest(model="claude-opus-5-5", system="", user="x"))
    assert refused.value.retryable is False
    import builtins

    real_import = builtins.__import__

    def no_anthropic(name, *args, **kwargs):
        if name == "anthropic":
            raise ImportError("no anthropic")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_anthropic)
    with pytest.raises(ProviderError, match="not installed"):
        AnthropicAdapter(api_key="k").complete(ModelRequest(model="claude-opus-5-5", system="", user="x"))


def test_openai_adapter_sends_no_effort_for_unverified_models():
    class Client:
        def __init__(self):
            self.calls = []
            self.responses = self

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(id="r", model="gpt-5.6-terra", output_text="{}",
                                   usage=SimpleNamespace(input_tokens=5, output_tokens=2,
                                                         input_tokens_details=SimpleNamespace(cached_tokens=1)))

    client = Client()
    response = OpenAIAdapter(client=client).complete(ModelRequest(model="gpt-5.6-terra", system="s", user="u"))
    assert "reasoning" not in client.calls[0] and response.sent_effort is None
    assert (response.input_tokens, response.cached_input_tokens) == (5, 1)


def test_errors_are_classified_retryable_or_terminal():
    class RateLimitError(Exception):
        status_code = 429

    assert classify_exception(RateLimitError(), provider="anthropic").retryable
    assert classify_exception(TimeoutError(), provider="openai").retryable
    assert not classify_exception(ValueError("bad"), provider="openai").retryable


# -- fallback gate --------------------------------------------------------------


def _signed_report(directory: Path, digest: str, models: list[str], monkeypatch) -> None:
    from market_agent.evaluation import gates

    report = {"binding": {"prompt_release_hash": digest}, "evaluated_model_ids": models}
    path = directory / "run" / "report.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(report), encoding="utf-8")
    # The EVAL-08 checks are covered in test_review2_gate_trust.py; here a
    # report is passing exactly when it names the digest.
    monkeypatch.setattr(gates, "report_refusals", lambda value, prompt_digest, **_: (
        [] if value["binding"]["prompt_release_hash"] == prompt_digest else ["prompt_digest_mismatch"]))


def test_a_fallback_model_needs_a_report_for_prompt_digest_and_model(tmp_path, monkeypatch):
    digest = "e" * 64
    strict = FallbackGate(tmp_path, environment="production", strict=True)
    assert not strict.check(digest, "gpt-5.4-mini").allowed
    assert FallbackGate(tmp_path, environment="test", strict=False).check(digest, "gpt-5.4-mini").allowed
    _signed_report(tmp_path, digest, ["gpt-5.6-luna"], monkeypatch)
    assert not strict.check(digest, "gpt-5.4-mini").allowed  # another model
    assert strict.check(digest, "gpt-5.6-luna").allowed
    assert not strict.check("f" * 64, "gpt-5.6-luna").allowed  # another prompt
    assert evaluated_model_ids({"evaluated_model_ids": ["a", 3, ""]}) == frozenset({"a"})


def test_strict_mode_disables_the_live_fallback_without_a_report(tmp_path, monkeypatch):
    from market_agent.agent_runtime import gate_live_fallback_model

    monkeypatch.setenv("MARKET_AGENT_PROMPT_GATE_REPORT_DIR", str(tmp_path))
    assert gate_live_fallback_model("gpt-5.4-mini", "e" * 64) == "gpt-5.4-mini"  # tests are relaxed
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    assert gate_live_fallback_model("gpt-5.4-mini", "e" * 64) == ""
    assert gate_live_fallback_model("", "e" * 64) == ""


def test_strict_mode_disables_ungated_workflow_downgrades(tmp_path, monkeypatch):
    from market_agent.backend.settings import BackendSettings
    from market_agent.workflow_agent_contracts import ModelTier
    from market_agent.workflow_fallback import Abstain, Downgrade, FallbackPolicy
    from market_agent.workflow_production_application import _ungated_fallback_tiers
    from market_agent.workflow_prompt_config import default_prompt_manager

    manager = default_prompt_manager(registry_path=tmp_path / "registry.sqlite3", git_root=ROOT)
    settings = BackendSettings()
    assert _ungated_fallback_tiers(settings, manager) == ()
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.setenv("MARKET_AGENT_PROMPT_GATE_REPORT_DIR", str(tmp_path / "reports"))
    disabled = _ungated_fallback_tiers(settings, manager)
    assert set(disabled) == {ModelTier.TERRA, ModelTier.LUNA}
    policy = FallbackPolicy((ModelTier.SOL, ModelTier.TERRA, ModelTier.LUNA), disabled_downgrades=disabled)
    assert isinstance(policy.next(ModelTier.SOL, "unavailable"), Abstain)
    partly = FallbackPolicy((ModelTier.SOL, ModelTier.TERRA, ModelTier.LUNA), disabled_downgrades=(ModelTier.TERRA,))
    assert partly.next(ModelTier.SOL, "unavailable") == Downgrade(ModelTier.LUNA)
    full = FallbackPolicy((ModelTier.SOL, ModelTier.TERRA, ModelTier.LUNA))
    assert full.next(ModelTier.SOL, "unavailable") == Downgrade(ModelTier.TERRA)


def test_router_falls_back_only_to_gated_models(tmp_path, monkeypatch):
    calls: list[str] = []

    class Failing:
        name = "openai"

        def complete(self, request):
            calls.append(request.model)
            raise ProviderError("down", provider="openai", retryable=True)

    client = _AnthropicClient(_anthropic_response("ok"))
    router = ProviderRouter({"openai": Failing(), "anthropic": AnthropicAdapter(client=client)})
    request = ModelRequest(model="gpt-5.6-terra", system="s", user="u")
    strict = FallbackGate(tmp_path, environment="production", strict=True)
    with pytest.raises(ProviderError, match="down"):
        router.complete(request, fallbacks=("claude-sonnet-5-5",), gate=strict, prompt_digest="e" * 64)
    _signed_report(tmp_path, "e" * 64, ["claude-sonnet-5-5"], monkeypatch)
    response = router.complete(request, fallbacks=("claude-sonnet-5-5",), gate=strict, prompt_digest="e" * 64)
    assert response.text == "ok" and client.calls[0]["model"] == "claude-sonnet-5-5"
    assert client.calls[0]["output_config"] == {"effort": "high"}


def test_production_reports_record_the_models_that_served_them():
    source = (ROOT / "market_agent" / "evaluation" / "factories.py").read_text(encoding="utf-8")
    assert "executor.evaluated_model_ids" in source
    runner = (ROOT / "market_agent" / "workflow_evaluation_v2.py").read_text(encoding="utf-8")
    assert 'report["evaluated_model_ids"]' in runner


def test_the_live_runtime_refuses_a_non_openai_model():
    from market_agent.langchain_runtime import LangChainResponsesRuntime

    runtime = LangChainResponsesRuntime(api_key="k")
    with pytest.raises(ValueError, match="OpenAI models only"):
        runtime.create(timeout=1.0, model="claude-opus-5-5", input=[])
