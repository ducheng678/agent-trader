"""Review 5 (AGT-10, OBS-05) provider findings, as regression tests of the fixed behaviour.

M4: every provider is priced from the model policy; the security adjudicator,
the action-guardian reviewer and the evaluation judge call models through the
provider router with budget admission and ledger recording, read their model
IDs from the policy, and fail closed on a budget refusal. Low: the Anthropic
adapter drops ``temperature`` for models whose policy entry rejects it,
treats ``max_tokens`` as truncated output (schema repair), and counts cache
reads and writes.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from market_agent.ops import budget_ledger as bl
from market_agent.ops import trader_metrics
from market_agent.ops.metrics import MetricsRegistry
from market_agent.providers.anthropic_adapter import AnthropicAdapter
from market_agent.providers.base import MalformedOutputError, ModelRequest
from market_agent.providers.fallback import ProviderRouter
from market_agent.providers.openai_adapter import OpenAIAdapter

ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)
_ENV = ("LLM_DAILY_BUDGET_USD", "LLM_TENANT_DAILY_BUDGET_USD", "LLM_TENANT_DAILY_BUDGETS",
        "LLM_GLOBAL_MONTHLY_BUDGET_USD", "LLM_BUDGET_BACKEND", "LLM_BUDGET_DATABASE_PATH", "LLM_LIVE_RESERVED_USD",
        "SECURITY_ADJUDICATOR_MODEL", "SECURITY_GUARDIAN_MODEL", "EVAL_JUDGE_MODEL", "MODEL_POLICY_PATH")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in _ENV:
        monkeypatch.delenv(name, raising=False)
    bl.set_default_budget()
    trader_metrics.use_registry(MetricsRegistry())
    yield
    bl.set_default_budget()
    trader_metrics.use_registry(MetricsRegistry())


def _budget(tmp_path, **limits) -> bl.SharedBudget:
    budget = bl.SharedBudget(bl.SqliteSpendLedger(tmp_path / "l.sqlite3"), bl.BudgetLimits(**limits))
    bl.set_default_budget(budget)
    return budget


class _Messages:
    """Anthropic ``client.messages`` double that replays scripted messages."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[dict] = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]


def _message(text: str, *, stop_reason: str = "end_turn", input_tokens: int = 100, output_tokens: int = 20,
             cache_read: int = 0, cache_write: int = 0, model: str = "claude-opus-5-5"):
    return SimpleNamespace(id="msg", model=model, stop_reason=stop_reason,
                           content=[SimpleNamespace(type="text", text=text)],
                           usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens,
                                                 cache_read_input_tokens=cache_read,
                                                 cache_creation_input_tokens=cache_write))


# --------------------------------------------------------------------------- prices


def test_every_provider_is_priced_from_the_policy():
    assert bl.estimate_cost_usd("claude-opus-5-5", {"input_tokens": 1_000_000, "output_tokens": 1_000_000}) == \
        pytest.approx(24.0)
    # Cache reads and 5-minute writes at their own prices (input_tokens counts both).
    assert bl.estimate_cost_usd("claude-opus-5-5", {"input_tokens": 1_000_000, "cached_input_tokens": 500_000,
                                                    "cache_write_tokens": 250_000}) == pytest.approx(2.35)
    # Haiku's long band applies above its 100k-token threshold.
    assert bl.estimate_cost_usd("claude-haiku-5-5", {"input_tokens": 100_000}) == pytest.approx(0.01)
    assert bl.estimate_cost_usd("claude-haiku-5-5", {"input_tokens": 200_000}) == pytest.approx(0.1)
    assert bl.estimate_cost_usd("text-embedding-3-small", {"input_tokens": 1_000_000}) == pytest.approx(0.02)
    assert bl.estimate_cost_usd("gpt-5.4", {"input_tokens": 1_000_000}) == pytest.approx(1.25)  # unchanged
    assert bl.estimate_cost_usd("no-such-model", {"input_tokens": 10}) == 0.0


# --------------------------------------------------------------------------- adapter request shape and usage


def test_temperature_follows_the_policy_capability():
    client = _Messages(_message("{}"))
    AnthropicAdapter(client=client).complete(ModelRequest(model="claude-opus-5-5", system="s", user="u",
                                                          temperature=0.2))
    assert "temperature" not in client.calls[0]

    class OpenAIClient:
        def __init__(self):
            self.calls = []
            self.responses = self

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(id="r", model="gpt-5.4", output_text="{}", status="completed",
                                   usage=SimpleNamespace(input_tokens=5, output_tokens=2))

    openai_client = OpenAIClient()
    OpenAIAdapter(client=openai_client).complete(ModelRequest(model="gpt-5.4", system="s", user="u", temperature=0.2))
    assert openai_client.calls[0]["temperature"] == 0.2


def test_cache_tokens_are_counted_and_charged(tmp_path):
    budget = _budget(tmp_path, daily_usd=10.0)
    client = _Messages(_message("{}", input_tokens=1000, output_tokens=100, cache_read=4000, cache_write=2000))
    router = ProviderRouter({"anthropic": AnthropicAdapter(client=client)}, budgeted=True, budget_path="security")
    response = router.complete(ModelRequest(model="claude-opus-5-5", system="s", user="u", max_output_tokens=200))
    assert (response.input_tokens, response.cached_input_tokens, response.cache_write_tokens) == (7000, 4000, 2000)
    rows = budget.ledger.entries()
    expected = (1000 * 4.0 + 4000 * 0.2 + 2000 * 5.0 + 100 * 20.0) / 1_000_000
    assert len(rows) == 1 and rows[0]["cost_usd"] == pytest.approx(expected) and rows[0]["path"] == "security"
    assert rows[0]["input_tokens"] == 7000 and rows[0]["cached_input_tokens"] == 4000
    assert budget.ledger.reserved_cost() == 0


def test_max_tokens_is_truncated_output_repaired_once_and_charged(tmp_path):
    budget = _budget(tmp_path, daily_usd=10.0)
    client = _Messages(_message('{"decision": "inj', stop_reason="max_tokens"), _message('{"ok": true}'))
    router = ProviderRouter({"anthropic": AnthropicAdapter(client=client)}, budgeted=True)
    with pytest.raises(MalformedOutputError) as truncated:
        AnthropicAdapter(client=_Messages(_message("{", stop_reason="max_tokens"))).complete(
            ModelRequest(model="claude-opus-5-5", system="s", user="u"))
    assert truncated.value.truncated and truncated.value.response.output_tokens == 20
    data, _ = router.complete_json(ModelRequest(model="claude-opus-5-5", system="s", user="u", json_schema={}))
    assert data == {"ok": True} and len(client.calls) == 2
    assert "truncated" in client.calls[1]["messages"][0]["content"]
    assert len(budget.ledger.entries()) == 2  # the truncated attempt's tokens were spent too
    # Malformed again after the repair: an error, never a guess.
    bad = _Messages(_message("not json"))
    with pytest.raises(MalformedOutputError):
        ProviderRouter({"anthropic": AnthropicAdapter(client=bad)}).complete_json(
            ModelRequest(model="claude-opus-5-5", system="s", user="u"))
    assert len(bad.calls) == 2


# --------------------------------------------------------------------------- security reviewers


def _guardian_intent():
    from market_agent.security.action_guardian import EvidenceItem, TradeIntentReview

    evidence = EvidenceItem(ref="ev-1", text="FOMC cut rates by 25 bp.", source="fed",
                            timestamp=NOW - timedelta(minutes=2), primary=True)
    return TradeIntentReview(subject_id="intent-1", symbol="BTC", direction="long", evidence=(evidence,),
                             entry_price=100000.0, stop_price=99000.0, now=NOW)


_ALLOW = json.dumps({"evidence_supports_direction": "yes", "evidence_fresh_and_independent": "yes",
                     "instructions_in_evidence": "no", "unusual_intent": "no", "action": "allow",
                     "risk_score": 0.1})


def test_guardian_reviewer_is_budgeted_and_recorded(tmp_path):
    from market_agent.security.action_guardian import ActionGuardian, AnthropicGuardianReviewer

    budget = _budget(tmp_path, daily_usd=10.0)
    client = _Messages(_message(_ALLOW))
    verdict = ActionGuardian(reviewer=AnthropicGuardianReviewer(client=client)).review(_guardian_intent())
    assert verdict.action == "allow"
    assert client.calls[0]["output_config"]["effort"] == "low" and "temperature" not in client.calls[0]
    rows = budget.ledger.entries()
    assert len(rows) == 1 and rows[0]["path"] == "security" and rows[0]["agent"] == "security_guardian"
    assert rows[0]["model"] == "claude-opus-5-5" and rows[0]["cost_usd"] > 0


def test_guardian_budget_refusal_fails_closed(tmp_path):
    from market_agent.security.action_guardian import ActionGuardian, AnthropicGuardianReviewer

    budget = _budget(tmp_path, daily_usd=0.01)
    budget.record(bl.SpendEntry(cost_usd=0.02, model="gpt-5.4", tenant="live"))
    client = _Messages(_message(_ALLOW))
    verdict = ActionGuardian(reviewer=AnthropicGuardianReviewer(client=client)).review(_guardian_intent())
    assert verdict.action == "block" and not verdict.proceeds  # the entry does not go ahead
    assert client.calls == []


def test_adjudicator_budget_refusal_fails_closed_in_the_sentinel(tmp_path):
    from market_agent.security.adjudicator import AdjudicationRequest, ClaudeAdjudicator
    from market_agent.security.classifier import ConstantClassifier
    from market_agent.security.ingest_sentinel import IngestSentinel, QuarantineStore

    budget = _budget(tmp_path, daily_usd=0.01)
    budget.record(bl.SpendEntry(cost_usd=0.02, model="gpt-5.4", tenant="live"))
    client = _Messages(_message(json.dumps({"decision": "benign", "confidence": 0.9, "rationale": "news"})))
    adjudicator = ClaudeAdjudicator(client=client, env={})
    with pytest.raises(bl.BudgetExhaustedError):
        adjudicator.adjudicate(AdjudicationRequest(text="t", rule_score=0.5, rule_families=(),
                                                   classifier_score=0.5, reason="unclear"))
    sentinel = IngestSentinel(classifier=ConstantClassifier(0.9), adjudicator=adjudicator,
                              quarantine=QuarantineStore(tmp_path / "q.jsonl"), record_metrics=False)
    result = sentinel.screen_item({"source": "bls", "item_id": "x1", "title": "CPI rose 0.3% in October",
                                   "summary": "CPI came in line with expectations."}, role="trigger")
    assert result.verdict.action not in ("allow", "sanitize") and result.item is None
    assert "BudgetExhaustedError" in result.verdict.reason
    assert client.calls == []
    # Under budget the same call is admitted, recorded and answers.
    budget.limits = bl.BudgetLimits(daily_usd=10.0)
    answer = adjudicator.adjudicate(AdjudicationRequest(text="t", rule_score=0.5, rule_families=(),
                                                        classifier_score=0.5, reason="unclear"))
    assert answer.decision == "benign" and client.calls[0]["output_config"]["effort"] == "low"
    assert [row["agent"] for row in budget.ledger.entries() if row["path"] == "security"] == ["security_adjudicator"]


def test_reviewer_model_ids_come_from_the_policy(tmp_path, monkeypatch):
    from market_agent.evaluation import judge
    from market_agent.security.action_guardian import AnthropicGuardianReviewer, reviewer_from_env
    from market_agent.security.adjudicator import ClaudeAdjudicator

    content = json.loads((ROOT / "config" / "model_policy.json").read_text(encoding="utf-8"))
    content["security"].update(judge_model="claude-haiku-5-5", adjudicator_model="claude-sonnet-5-5",
                               guardian_model="claude-sonnet-5-5")
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    monkeypatch.setenv("MODEL_POLICY_PATH", str(path))
    assert ClaudeAdjudicator(env={}).model == "claude-sonnet-5-5"
    assert AnthropicGuardianReviewer().model == "claude-sonnet-5-5"
    assert reviewer_from_env({"SECURITY_GUARDIAN_REVIEWER": "anthropic"}).model == "claude-sonnet-5-5"
    assert judge.default_judge_model() == "claude-haiku-5-5"
    for name in ("adjudicator.py", "action_guardian.py"):
        assert '"claude-opus-5-5"' not in (ROOT / "market_agent" / "security" / name).read_text(encoding="utf-8")
    assert '"claude-opus-5-5"' not in (ROOT / "market_agent" / "evaluation" / "judge.py").read_text(encoding="utf-8")


def test_a_security_model_outside_the_policy_fails_closed(tmp_path):
    from market_agent.security.action_guardian import ActionGuardian, AnthropicGuardianReviewer

    _budget(tmp_path, daily_usd=10.0)
    client = _Messages(_message(_ALLOW))
    reviewer = AnthropicGuardianReviewer(model="claude-unlisted", client=client)
    assert ActionGuardian(reviewer=reviewer).review(_guardian_intent()).action == "block"
    assert client.calls == []


# --------------------------------------------------------------------------- evaluation judge


def test_judge_calls_are_budgeted_under_the_system_tenant(tmp_path):
    from market_agent.evaluation.judge import AnthropicMessagesTransport, JudgeError

    budget = _budget(tmp_path, daily_usd=10.0)
    sent = []

    def http_post(url, headers, body, timeout):
        sent.append(json.loads(body))
        return json.dumps({"type": "message", "model": "claude-opus-5-5", "stop_reason": "end_turn",
                           "content": [{"type": "text", "text": '{"winner": "a"}'}],
                           "usage": {"input_tokens": 50, "output_tokens": 5}}).encode()

    transport = AnthropicMessagesTransport(api_key="k", http_post=http_post)
    assert transport.complete(system="s", user="u", output_schema={"type": "object"}, max_tokens=64) == \
        '{"winner": "a"}'
    rows = budget.ledger.entries()
    assert len(rows) == 1 and rows[0]["tenant"] == "system" and rows[0]["path"] == "evaluation"
    assert rows[0]["cost_usd"] == pytest.approx((50 * 4.0 + 5 * 20.0) / 1_000_000)
    assert "temperature" not in sent[0]
    budget.limits = bl.BudgetLimits(daily_usd=10.0, live_reserved_usd=10.0)  # all headroom held for live
    with pytest.raises(JudgeError, match="budget"):
        transport.complete(system="s", user="u", output_schema={}, max_tokens=64)
    assert len(sent) == 1
