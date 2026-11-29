"""REL-03: error taxonomy, full-jitter backoff, breaker and decision-safe fallback on the live path."""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from market_agent.ops import trader_metrics
from market_agent.tool_calling import (
    CIRCUIT_OPEN,
    DECISION_PHASES,
    LOGIC,
    PERSISTENT,
    TRANSIENT,
    LiveProviderBreaker,
    LLMCallError,
    ProviderCircuitOpenError,
    ToolCallingMixin,
    classify_provider_error,
    full_jitter_delay,
)


class Engine(ToolCallingMixin):
    def _build_prompt_cache_key(self, *, phase, create_kwargs):
        return ""


class Provider:
    def __init__(self, fail):
        self.fail = fail
        self.calls = []

    def create(self, *, timeout, **kwargs):
        model = kwargs["model"]
        self.calls.append(model)
        error = self.fail(model, len(self.calls))
        if error is not None:
            raise error
        return SimpleNamespace(output_text="{}", model=model, id="r", usage=None, output=[])


def make_engine(fail, **overrides):
    engine = Engine()
    engine.client = Provider(fail)
    engine.llm_workflow = None
    engine.openai_max_attempts = 3
    engine.openai_retry_delay_seconds = 1.0
    engine.openai_retry_max_delay_seconds = 8.0
    engine.openai_breaker_failure_threshold = 5
    engine.openai_breaker_cooldown_seconds = 60.0
    engine.openai_fallback_model = "gpt-5.4-mini"
    engine.openai_fallback_phases = frozenset({"market_news_context"})
    engine.retry_random = random.Random(3)
    engine.sleeps = []
    engine.retry_sleep = engine.sleeps.append
    for name, value in overrides.items():
        setattr(engine, name, value)
    return engine


class Status(Exception):
    def __init__(self, status, headers=None):
        super().__init__(f"HTTP {status}")
        self.status_code = status
        self.response = SimpleNamespace(status_code=status, headers=headers or {})


class APITimeoutError(Exception):
    pass


class AuthenticationError(Exception):
    pass


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (TimeoutError("slow"), (TRANSIENT, "timeout")),
        (APITimeoutError("slow"), (TRANSIENT, "timeout")),
        (ConnectionError("reset"), (TRANSIENT, "connection")),
        (Status(429), (TRANSIENT, "rate_limit")),
        (Status(503), (TRANSIENT, "server_error")),
        (Status(500), (TRANSIENT, "server_error")),
        (Status(401), (PERSISTENT, "auth")),
        (AuthenticationError("bad key"), (PERSISTENT, "auth")),
        (Status(404), (PERSISTENT, "invalid_model")),
        (Status(400), (PERSISTENT, "client_error")),
        (ValueError("LangChain response has unverified usage"), (LOGIC, "validation")),
        (KeyError("output_text"), (LOGIC, "validation")),
        (RuntimeError("something else"), (PERSISTENT, "unclassified")),
        (ProviderCircuitOpenError("open", error_class=CIRCUIT_OPEN, reason="circuit_open", phase="p", model="m"),
         (CIRCUIT_OPEN, "circuit_open")),
    ],
)
def test_error_taxonomy(error, expected):
    assert classify_provider_error(error)[:2] == expected


def test_retry_after_header_seconds_and_millis():
    assert classify_provider_error(Status(429, {"retry-after": "7"}))[2] == 7.0
    assert classify_provider_error(Status(503, {"retry-after-ms": "1500"}))[2] == 1.5


def test_full_jitter_stays_inside_the_exponential_ceiling_and_honours_retry_after():
    rng = random.Random(0)
    for attempt in range(1, 8):
        for _ in range(50):
            delay = full_jitter_delay(attempt, base=1.0, cap=8.0, retry_after=None, uniform=rng.uniform)
            assert 0.0 <= delay <= min(8.0, 2 ** (attempt - 1))
    assert full_jitter_delay(1, base=1.0, cap=8.0, retry_after=5.0, uniform=rng.uniform) >= 5.0


def test_transient_errors_retry_with_jitter_then_succeed():
    engine = make_engine(lambda model, n: Status(503, {"retry-after": "2"}) if n == 1 else None)
    response = engine._responses_create_with_retry(phase="playbook", model="gpt-5.4", input=[])
    assert response.model == "gpt-5.4"
    assert engine.client.calls == ["gpt-5.4", "gpt-5.4"]
    assert len(engine.sleeps) == 1 and engine.sleeps[0] >= 2.0


@pytest.mark.parametrize("error", [Status(401), Status(404), Status(400), RuntimeError("unknown")])
def test_persistent_errors_are_not_retried(error):
    engine = make_engine(lambda model, n: error)
    engine.openai_fallback_phases = frozenset()
    with pytest.raises(LLMCallError) as info:
        engine._responses_create_with_retry(phase="playbook", model="gpt-5.4", input=[])
    assert info.value.error_class == PERSISTENT
    assert engine.client.calls == ["gpt-5.4"] and engine.sleeps == []


def test_logic_errors_get_no_transport_retry():
    engine = make_engine(lambda model, n: ValueError("schema mismatch"))
    with pytest.raises(LLMCallError) as info:
        engine._responses_create_with_retry(phase="playbook", model="gpt-5.4", input=[])
    assert info.value.error_class == LOGIC
    assert len(engine.client.calls) == 1


def test_breaker_opens_on_a_timeout_storm_and_the_playbook_is_not_downgraded():
    engine = make_engine(lambda model, n: TimeoutError("read timed out") if model == "gpt-5.4" else None)
    # Even a misconfiguration that lists the playbook phase cannot downgrade the decision model.
    engine.openai_fallback_phases = frozenset({"market_news_context", "playbook", "passive_technical_pricing"})
    errors = []
    for _ in range(4):
        with pytest.raises(LLMCallError) as info:
            engine._responses_create_with_retry(phase="playbook", model="gpt-5.4", input=[])
        errors.append(info.value)
    assert engine.client.calls == ["gpt-5.4"] * 5, "threshold 5: the storm costs five attempts, not twelve"
    assert engine._live_provider_breaker().state("gpt-5.4") == "open"
    assert [type(error) for error in errors[2:]] == [ProviderCircuitOpenError, ProviderCircuitOpenError]
    assert "gpt-5.4-mini" not in engine.client.calls
    assert {"playbook", "passive_technical_pricing", "passive_event_judge"} <= DECISION_PHASES


def test_non_decision_phase_falls_back_to_the_cheaper_model_and_counts_it():
    engine = make_engine(lambda model, n: TimeoutError("down") if model == "gpt-5.4" else None)
    before = trader_metrics.metrics().llm_fallbacks.value({"reason": "timeout"})
    response = engine._responses_create_with_retry(phase="market_news_context", model="gpt-5.4", input=[])
    assert response.model == "gpt-5.4-mini"
    assert engine.client.calls == ["gpt-5.4", "gpt-5.4", "gpt-5.4", "gpt-5.4-mini"]
    assert engine.last_fallbacks["market_news_context"]["reason"] == "timeout"
    assert trader_metrics.metrics().llm_fallbacks.value({"reason": "timeout"}) == before + 1


def test_fallback_off_when_no_model_is_configured():
    engine = make_engine(lambda model, n: TimeoutError("down"), openai_fallback_model="")
    with pytest.raises(LLMCallError):
        engine._responses_create_with_retry(phase="market_news_context", model="gpt-5.4", input=[])
    assert set(engine.client.calls) == {"gpt-5.4"}


def test_breaker_half_open_probe_recovers_after_cooldown():
    now = [0.0]
    breaker = LiveProviderBreaker(failure_threshold=2, cooldown_seconds=30.0, clock=lambda: now[0])
    assert breaker.acquire("m") == "allow"
    breaker.record("m", False)
    assert breaker.record("m", False) is True
    assert breaker.state("m") == "open" and breaker.acquire("m") == "reject"
    now[0] = 31.0
    assert breaker.acquire("m") == "probe"
    assert breaker.acquire("m") == "reject", "one probe at a time"
    breaker.record("m", True)
    assert breaker.state("m") == "closed" and breaker.acquire("m") == "allow"


def test_engine_reads_resilience_settings_from_the_environment(monkeypatch, tmp_path):
    from market_agent.agent_runtime import DiscretionaryLLMEngine

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BREAKER_FAILURE_THRESHOLD", "7")
    monkeypatch.setenv("OPENAI_FALLBACK_PHASES", "market_news_context, playbook")
    monkeypatch.setenv("OPENAI_FALLBACK_MODEL", "gpt-5.4-mini")
    monkeypatch.setenv("HELPER_MARKET_MAINLINE_LATEST_PATH", str(tmp_path / "helper.json"))
    monkeypatch.setenv("HELPER_MATERIALLY_NEW_FIRST_EVENTS_PATH", str(tmp_path / "first.jsonl"))
    try:
        engine = DiscretionaryLLMEngine()
    except RuntimeError as exc:  # LangChain missing in a minimal environment
        pytest.skip(str(exc))
    assert engine.openai_breaker_failure_threshold == 7
    assert engine.openai_fallback_phases == frozenset({"market_news_context", "playbook"})
    assert engine._fallback_model_for("playbook", "gpt-5.4") == ""
    assert engine._fallback_model_for("market_news_context", "gpt-5.4") == "gpt-5.4-mini"
