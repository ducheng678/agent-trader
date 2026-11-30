"""Redaction targets credentials, not join keys; the JSON stdout bridge emits on flush."""

from __future__ import annotations

import json
import sys

import pytest

from market_agent.ops import structured_logging as sl


@pytest.fixture(autouse=True)
def _clean_logging(monkeypatch):
    monkeypatch.delenv("LOG_FORMAT", raising=False)
    monkeypatch.delenv("MARKET_AGENT_ENVIRONMENT", raising=False)
    sl.reset_process_logging()
    yield
    sl.reset_process_logging()


@pytest.mark.parametrize(
    "key",
    ["event_key", "trade_symbol_key", "candidate_key", "key", "cache_key", "idempotency_key", "max_tokens",
     "input_tokens", "token_count", "keyword"],
)
def test_join_keys_and_counters_stay_visible(key):
    assert not sl.is_sensitive_key(key)
    assert sl.redact({key: "BTC:abc"}) == {key: "BTC:abc"}


@pytest.mark.parametrize(
    "key",
    ["api_key", "OPENAI_API_KEY", "x-api-key", "apiKey", "secret_key", "private_key", "access_key", "HL_SECRET_KEY",
     "access_token", "refreshToken", "auth_token", "token", "password", "db_passwd", "Cookie", "Authorization",
     "client_secret", "credentials"],
)
def test_credential_names_are_masked(key):
    assert sl.is_sensitive_key(key)
    assert sl.redact({key: "value"}) == {key: sl.REDACTED}


def test_free_text_join_keys_are_not_masked():
    text = "event_key=fed:123 candidate_key=BTC trade_symbol_key=xyz:GOLD"
    assert sl.redact_text(text) == text


def test_json_quoted_secrets_are_masked():
    text = 'request {"api_key": "sk-live-123", "event_key": "fed:1", "password":"hunter2", \'secret\': \'s3\'}'
    masked = sl.redact_text(text)
    for secret in ("sk-live-123", "hunter2", "s3'"):
        assert secret not in masked
    assert '"api_key": "' + sl.REDACTED + '"' in masked
    assert '"event_key": "fed:1"' in masked
    # The masked text is still valid JSON when the input was.
    payload = json.loads(sl.redact_text('{"access_token": "abc\\"def", "n": 1}'))
    assert payload == {"access_token": sl.REDACTED, "n": 1}


@pytest.mark.parametrize(
    "url,secret,kept",
    [
        ("http://user:pass@host/path", "pass", "http://user:"),
        ("postgresql://agent:s3cr3t@db:5432/agent", "s3cr3t", "postgresql://agent:"),
        ("redis://:onlypass@redis:6379/0", "onlypass", "redis://:"),
    ],
)
def test_url_credentials_are_masked(url, secret, kept):
    masked = sl.redact_text(f"connecting to {url}")
    assert secret not in masked
    assert kept + sl.REDACTED + "@" in masked


def test_url_without_password_is_unchanged():
    text = "see https://example.com/a?b=c and ssh://git@example.com/repo"
    assert sl.redact_text(text) == text


def test_stdout_bridge_emits_partial_line_on_flush(capsys):
    sl.configure_process_logging("trader", log_format="json")
    try:
        print("progress 50%", end="")
        sys.stdout.flush()
        print("tail without newline", end="")
    finally:
        sl.reset_process_logging()  # uninstalling flushes the remaining buffer
    lines = capsys.readouterr().out.strip().splitlines()
    assert [json.loads(line)["message"] for line in lines] == ["progress 50%", "tail without newline"]


def test_flush_with_empty_buffer_emits_nothing(capsys):
    sl.configure_process_logging("trader", log_format="json")
    try:
        sys.stdout.flush()
        print("whole line")
        sys.stdout.flush()
    finally:
        sl.reset_process_logging()
    lines = capsys.readouterr().out.strip().splitlines()
    assert [json.loads(line)["message"] for line in lines] == ["whole line"]
