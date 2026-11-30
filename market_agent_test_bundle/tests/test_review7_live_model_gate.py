"""Review 7 M5: the live prompt gate binds the deployed live models.

A live-engine report unlocks a promotion only when it evaluated the models
that will serve the release: its ``binding.model_policy_hash`` must equal the
active live model binding (the model policy plus any ``OPENAI_ACTIVE_MODEL`` /
``OPENAI_PASSIVE_MODEL`` override) and its ``evaluated_model_ids`` must be the
live phases' models. Outside development/test, an override that no passing
report evaluated is refused at engine start.
"""

from __future__ import annotations

import pytest

from test_p7_live_eval_gate import KEY, _passing_live_report, _store

from market_agent.evaluation.gates import live_model_override_refusal, live_report_refusals
from market_agent.evaluation.live_harness import active_live_model_binding, live_model_policy_hash
from market_agent.providers.policy import model_policy

DIGEST = "d" * 64


@pytest.fixture(autouse=True)
def _no_overrides(monkeypatch):
    monkeypatch.delenv("OPENAI_ACTIVE_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_PASSIVE_MODEL", raising=False)


def test_the_binding_is_what_the_production_live_executor_records():
    policy = model_policy()
    binding = active_live_model_binding({})
    assert binding["active_model"] == policy.live["active_model"] and binding["overrides"] == {}
    assert binding["model_policy_hash"] == live_model_policy_hash(
        policy.live["active_model"], policy.live["passive_model"], policy.digest)
    assert binding["model_ids"] == sorted({policy.live["active_model"], policy.live["passive_model"]})
    override = active_live_model_binding({"OPENAI_ACTIVE_MODEL": "gpt-unevaluated"})
    assert override["overrides"] == {"OPENAI_ACTIVE_MODEL": "gpt-unevaluated"}
    assert override["model_policy_hash"] != binding["model_policy_hash"]


def test_a_report_for_other_models_is_refused():
    report = _passing_live_report(DIGEST)
    assert live_report_refusals(report, DIGEST, key=KEY) == []
    other_policy = _passing_live_report(DIGEST, binding={**report["binding"], "model_policy_hash": "a" * 64})
    assert "model_policy_hash_mismatch" in live_report_refusals(other_policy, DIGEST, key=KEY)
    other_models = _passing_live_report(DIGEST, evaluated_model_ids=["gpt-live-active", "gpt-live-passive"])
    assert "evaluated_model_ids_mismatch" in live_report_refusals(other_models, DIGEST, key=KEY)


def test_an_env_override_needs_a_report_that_evaluated_it(monkeypatch):
    policy_report = _passing_live_report(DIGEST)
    monkeypatch.setenv("OPENAI_ACTIVE_MODEL", "gpt-unevaluated")
    # The report evaluated the policy's models, not the override that would serve the release.
    refusals = live_report_refusals(policy_report, DIGEST, key=KEY)
    assert "model_policy_hash_mismatch" in refusals and "evaluated_model_ids_mismatch" in refusals
    # A report produced with the override in place binds it.
    assert live_report_refusals(_passing_live_report(DIGEST), DIGEST, key=KEY) == []


def test_strict_mode_refuses_an_unevaluated_model_override(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.setenv("MARKET_AGENT_EVAL_REPORT_KEY", KEY)
    reports = tmp_path / "reports"
    monkeypatch.setenv("MARKET_AGENT_PROMPT_GATE_REPORT_DIR", str(reports))
    _store(reports, _passing_live_report(DIGEST), "policy-models")
    assert live_model_override_refusal(DIGEST) == "", "no override: the promotion gate bound the policy models"

    monkeypatch.setenv("OPENAI_PASSIVE_MODEL", "gpt-unevaluated")
    refusal = live_model_override_refusal(DIGEST)
    assert "OPENAI_PASSIVE_MODEL=gpt-unevaluated" in refusal and "refused" in refusal

    from market_agent.agent_runtime import gate_live_model_overrides

    with pytest.raises(RuntimeError, match="OPENAI_PASSIVE_MODEL"):
        gate_live_model_overrides(DIGEST)

    # A passing report that evaluated the override (with this bundle) allows it.
    _store(reports, _passing_live_report(DIGEST), "override-models")
    assert live_model_override_refusal(DIGEST) == ""
    assert live_model_override_refusal("e" * 64) != "", "the report binds the bundle digest too"


def test_development_allows_overrides_without_a_report(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "development")
    monkeypatch.delenv("ENABLE_LIVE_TRADING", raising=False)
    monkeypatch.setenv("MARKET_AGENT_PROMPT_GATE_REPORT_DIR", str(tmp_path / "none"))
    monkeypatch.setenv("OPENAI_ACTIVE_MODEL", "gpt-local-experiment")
    assert live_model_override_refusal(DIGEST) == ""
