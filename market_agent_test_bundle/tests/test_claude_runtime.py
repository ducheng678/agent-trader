"""The Claude live runtime (LLM_PROVIDER=anthropic): request shape, parsing, pause_turn, errors and cost.

Every call goes to an offline stand-in of the ``anthropic`` SDK client
(:mod:`market_agent.evaluation.claude_fakes`) answering with SDK ``Message``
objects built locally; nothing reaches the network.
"""

from __future__ import annotations

import base64
import json

import pytest

from market_agent.claude_runtime import (
    ClaudeMessagesRuntime,
    ClaudeOutputError,
    ClaudeRefusalError,
    ClaudeTruncatedError,
    build_request,
)
from market_agent.claude_schema import claude_output_schema, schema_violations
from market_agent.evaluation.claude_fakes import (
    FakeAnthropicClient,
    anthropic_connection_error,
    anthropic_status_error,
    claude_message,
    json_message,
)
from market_agent.langchain_runtime import LangChainResponse
from market_agent.openai_usage import (
    analyze_web_search_calls,
    count_web_search_tool_calls,
    estimate_openai_usage_cost,
    extract_response_usage,
    extract_web_search_call_details,
)
from market_agent.ops import budget_ledger
from market_agent.schemas import PASSIVE_EVENT_JUDGE_SCHEMA, PLAYBOOK_SCHEMA
from market_agent.tool_calling import LOGIC, PERSISTENT, TRANSIENT, classify_provider_error

MODEL = "claude-opus-5-5"
PNG = "data:image/png;base64," + base64.b64encode(b"\x89PNG fake chart").decode("ascii")
JUDGE = {"trigger_event_relevance": "relevant", "trigger_confidence": 0.8, "action": "long"}


def _request(**changes):
    request = {
        "model": MODEL,
        "input": [
            {"role": "system", "content": [{"type": "input_text", "text": "You are the desk's judge."}]},
            {"role": "user", "content": [{"type": "input_text", "text": "event"},
                                         {"type": "input_image", "image_url": PNG, "detail": "low"}]},
        ],
        "reasoning": {"effort": "high"},
        "text": {"format": PASSIVE_EVENT_JUDGE_SCHEMA},
        "max_output_tokens": 2048,
    }
    request.update(changes)
    return request


def _runtime(script, **kwargs):
    client = FakeAnthropicClient(script)
    return ClaudeMessagesRuntime(client=client, allowed_domains=("reuters.com", "sec.gov"), **kwargs), client


def test_request_shape_has_no_sampling_or_disabled_thinking_and_carries_format_effort_and_images():
    runtime, client = _runtime([json_message(JUDGE)])
    response = runtime.create(timeout=30.0, temperature=0.3, prompt_cache_key="k", **_request())
    sent = client.requests[0]
    assert sent["_method"] == "create" and sent["timeout"] == 30.0
    assert sent["model"] == MODEL and sent["max_tokens"] == 2048
    # The 5.5 family rejects sampling parameters and disabled thinking: neither is sent.
    assert "temperature" not in sent and "thinking" not in sent and "top_p" not in sent
    assert "tool_choice" not in sent and "fallbacks" not in sent
    assert sent["output_config"]["effort"] == "high"
    fmt = sent["output_config"]["format"]
    assert fmt["type"] == "json_schema" and "name" not in fmt and "strict" not in fmt
    assert "minimum" not in json.dumps(fmt["schema"]) and "maximum" not in json.dumps(fmt["schema"])
    assert sent["system"] == [{"type": "text", "text": "You are the desk's judge.",
                               "cache_control": {"type": "ephemeral"}}]
    image = sent["messages"][0]["content"][1]
    assert image == {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": PNG.split(",", 1)[1]}}
    assert isinstance(response, LangChainResponse) and json.loads(response.output_text) == JUDGE
    assert response.model == MODEL and response.id == "msg_fake"


def test_effort_maps_through_the_policy_and_unknown_levels_fall_back():
    request, _ = build_request(_request(reasoning={"effort": "minimal"}))
    assert request["output_config"]["effort"] == "low"
    request, _ = build_request(_request(reasoning={"effort": "none"}))
    assert request["output_config"]["effort"] == "low"
    request, _ = build_request(_request(reasoning={}))
    assert request["output_config"]["effort"] == "medium"  # claude-opus-5-5's policy effort, sent explicitly


def test_web_search_tool_uses_the_allowlist_and_max_uses_and_large_requests_stream():
    runtime, client = _runtime([json_message(JUDGE)])
    runtime.create(timeout=5.0, **_request(tools=[{"type": "web_search"}], max_output_tokens=32000))
    sent = client.requests[0]
    assert sent["_method"] == "stream"  # max_tokens above 16000 is streamed
    assert sent["tools"] == [{"type": "web_search_20260209", "name": "web_search", "max_uses": 5,
                              "allowed_domains": ["reuters.com", "sec.gov"]}]
    with pytest.raises(ValueError, match="no Claude counterpart"):
        build_request(_request(tools=[{"type": "file_search"}]))


def test_openai_models_and_prefill_are_refused():
    with pytest.raises(ValueError, match="belongs to provider openai"):
        build_request(_request(model="gpt-5.4"))
    with pytest.raises(ValueError, match="user message first"):
        build_request(_request(input=[{"role": "assistant", "content": [{"type": "input_text", "text": "{"}]}]))


def _search_blocks():
    return [
        {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "btc etf inflows"}},
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [
            {"type": "web_search_result", "url": "https://www.reuters.com/a", "title": "ETF flows",
             "encrypted_content": "x"}]},
        {"type": "server_tool_use", "id": "srvtoolu_2", "name": "web_search", "input": {"query": "fed minutes"}},
        # An error result comes back as one object with HTTP 200, not a list.
        {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_2",
         "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"}},
    ]


def test_web_search_results_parse_into_the_accounting_structure_including_errors():
    message = claude_message(text=json.dumps(JUDGE), blocks=_search_blocks(), web_search_requests=2,
                             cache_read=40, cache_write=10)
    runtime, _client = _runtime([message])
    response = runtime.create(timeout=5.0, **_request(tools=[{"type": "web_search"}]))
    assert count_web_search_tool_calls(response) == 2
    details = extract_web_search_call_details(response)
    assert [item["status"] for item in details] == ["completed", "failed"]
    assert details[0]["action"]["query"] == "btc etf inflows"
    assert details[0]["action"]["sources"][0]["url"] == "https://www.reuters.com/a"
    assert details[1]["raw"]["error_code"] == "max_uses_exceeded"
    analysis = analyze_web_search_calls(details, {"display_name": "BTC"}, max_total_calls=5, max_calls_per_topic=5)
    assert analysis["actual_calls"] == 2
    # The accounting also reads a raw Claude message (server_tool_use blocks in ``content``).
    assert count_web_search_tool_calls(message) == 2
    assert extract_web_search_call_details(message)[1]["action"] == {"query": "fed minutes", "type": "search"}


def test_billed_searches_beyond_the_blocks_are_still_counted():
    message = claude_message(text=json.dumps(JUDGE), blocks=_search_blocks()[:2], web_search_requests=3)
    runtime, _client = _runtime([message])
    assert count_web_search_tool_calls(runtime.create(timeout=5.0, **_request(tools=[{"type": "web_search"}]))) == 3


def test_usage_counts_cache_tokens_and_prices_from_the_policy():
    message = claude_message(text=json.dumps(JUDGE), input_tokens=1000, output_tokens=500, cache_read=4000,
                             cache_write=2000, thinking_tokens=300, web_search_requests=0)
    runtime, _client = _runtime([message])
    response = runtime.create(timeout=5.0, **_request())
    usage = extract_response_usage(response)
    assert usage == {"input_tokens": 7000, "cached_input_tokens": 4000, "output_tokens": 500,
                     "reasoning_tokens": 300, "total_tokens": 7500, "cache_write_tokens": 2000}
    # Opus 5.5: $4 input, $0.20 cache read, $5 cache write, $20 output per 1M tokens.
    expected = (1000 * 4.0 + 4000 * 0.20 + 2000 * 5.0 + 500 * 20.0) / 1_000_000
    estimate = estimate_openai_usage_cost(model=MODEL, usage=usage, web_search_tool_calls=2)
    assert estimate["known"] is True and estimate["provider"] == "anthropic"
    assert estimate["estimated_total_cost_usd"] == pytest.approx(expected + 2 * 10.0 / 1000)
    assert budget_ledger.response_cost_usd(MODEL, response) == pytest.approx(expected)


def test_pause_turn_is_continued_with_the_paused_content_and_usage_is_summed():
    paused = claude_message(blocks=_search_blocks()[:2], stop_reason="pause_turn", input_tokens=100,
                            output_tokens=10, web_search_requests=1)
    final = json_message(JUDGE, input_tokens=300, output_tokens=40, web_search_requests=0)
    runtime, client = _runtime([paused, final])
    response = runtime.create(timeout=5.0, **_request(tools=[{"type": "web_search"}]))
    assert len(client.requests) == 2
    continued = client.requests[1]["messages"]
    assert continued[-1]["role"] == "assistant" and len(continued[-1]["content"]) == 2
    assert continued[:-1] == client.requests[0]["messages"]  # no "Continue." message is added
    assert response.usage.input_tokens == 400 and response.usage.output_tokens == 50
    assert count_web_search_tool_calls(response) == 1 and json.loads(response.output_text) == JUDGE


def test_a_turn_that_stays_paused_is_a_truncated_answer():
    paused = claude_message(blocks=_search_blocks()[:2], stop_reason="pause_turn")
    runtime, client = _runtime([paused], max_pause_continuations=2)
    with pytest.raises(ClaudeTruncatedError, match="still paused"):
        runtime.create(timeout=5.0, **_request(tools=[{"type": "web_search"}]))
    assert len(client.requests) == 3


def test_refusal_and_truncation_are_logic_failures_that_are_never_retried():
    refusal = json_message({}, stop_reason="refusal",
                           stop_details={"type": "refusal", "category": "cyber", "explanation": "declined"})
    runtime, _client = _runtime([refusal])
    with pytest.raises(ClaudeRefusalError) as refused:
        runtime.create(timeout=5.0, **_request())
    assert refused.value.category == "cyber" and refused.value.usage.output_tokens == 20
    assert classify_provider_error(refused.value) == (LOGIC, "refusal", None)
    assert refused.value.code == "safety"
    runtime, _client = _runtime([claude_message(text='{"trigger', stop_reason="max_tokens")])
    with pytest.raises(ClaudeTruncatedError) as truncated:
        runtime.create(timeout=5.0, **_request())
    assert classify_provider_error(truncated.value) == (LOGIC, "truncated", None)


def test_answers_violating_the_removed_constraints_are_malformed():
    runtime, _client = _runtime([json_message({**JUDGE, "trigger_confidence": 7.5})])
    with pytest.raises(ClaudeOutputError, match="above maximum"):
        runtime.create(timeout=5.0, **_request())
    runtime, _client = _runtime([claude_message(text="not json")])
    with pytest.raises(ClaudeOutputError, match="not valid JSON"):
        runtime.create(timeout=5.0, **_request())


def test_schema_adaptation_is_documented_in_one_place_and_keeps_supported_keywords():
    schema = PLAYBOOK_SCHEMA["schema"]
    wire, removed = claude_output_schema(schema)
    text = json.dumps(wire)
    assert removed and all(path.rsplit("/", 1)[1] in {"minimum", "maximum"} for path in removed)
    assert "minimum" not in text and "maximum" not in text
    assert '"$ref"' in text and '"enum"' in text and '"anyOf"' in text
    assert claude_output_schema({"type": "object"})[0] == {"type": "object"}
    loose, dropped = claude_output_schema({"type": "object", "properties": {"a": {"type": "string", "maxLength": 3}},
                                           "additionalProperties": True})
    assert loose["additionalProperties"] is False and "#/properties/a/maxLength" in dropped
    assert schema_violations({"type": "object", "properties": {"a": {"type": "string", "maxLength": 3}}},
                             {"a": "abcd"}) == ["$.a longer than 3"]
    nullable = {"anyOf": [{"type": "number", "minimum": 0}, {"type": "null"}]}
    assert schema_violations(nullable, None) == [] and schema_violations(nullable, -1) == ["$ below minimum 0"]


@pytest.mark.parametrize("error, expected", [
    (anthropic_status_error(429, error_type="rate_limit_error", retry_after="7"), (TRANSIENT, "rate_limit", 7.0)),
    (anthropic_status_error(429, error_type="rate_limit_error", error_code="enforced_spend_limit_reached"),
     (PERSISTENT, "quota", None)),
    (anthropic_status_error(529, error_type="overloaded_error"), (TRANSIENT, "server_error", None)),
    (anthropic_status_error(500), (TRANSIENT, "server_error", None)),
    (anthropic_connection_error(), (TRANSIENT, "connection", None)),
    (anthropic_connection_error(timeout=True), (TRANSIENT, "timeout", None)),
    (anthropic_status_error(400, error_type="invalid_request_error"), (PERSISTENT, "client_error", None)),
    (anthropic_status_error(401, error_type="authentication_error"), (PERSISTENT, "auth", None)),
    (anthropic_status_error(403, error_type="permission_error"), (PERSISTENT, "auth", None)),
    (anthropic_status_error(404, error_type="not_found_error"), (PERSISTENT, "invalid_model", None)),
])
def test_anthropic_errors_map_into_the_live_taxonomy(error, expected):
    assert classify_provider_error(error) == expected


def test_a_status_less_anthropic_stream_error_is_classified_by_its_type():
    import anthropic
    import httpx2

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    overloaded = anthropic.APIError("stream error", request, body={"type": "error",
                                                                   "error": {"type": "overloaded_error"}})
    invalid = anthropic.APIError("stream error", request, body={"type": "error",
                                                                "error": {"type": "invalid_request_error"}})
    assert classify_provider_error(overloaded) == (TRANSIENT, "server_error", None)
    assert classify_provider_error(invalid) == (PERSISTENT, "provider_error", None)


def test_sdk_errors_propagate_untouched_for_the_engine_to_classify():
    runtime, _client = _runtime([anthropic_status_error(529, error_type="overloaded_error")])
    import anthropic

    with pytest.raises(anthropic.OverloadedError):
        runtime.create(timeout=5.0, **_request())


def test_the_default_client_is_the_official_sdk_without_its_own_retries(monkeypatch):
    import anthropic

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-a-key")
    built = []

    class Recorder(anthropic.Anthropic):
        def __init__(self, **kwargs):
            built.append(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(anthropic, "Anthropic", Recorder)
    runtime = ClaudeMessagesRuntime()
    client = runtime._sdk(12.0)
    assert isinstance(client, anthropic.Anthropic) and built == [{"timeout": 12.0, "max_retries": 0}]


def test_web_search_requests_carry_the_schema_in_the_prompt_not_output_config():
    # Web search results always carry citations and structured outputs reject
    # citations (400): with web search, the schema goes into the system prompt.
    request, schema = build_request(_request(tools=[{"type": "web_search"}]))
    assert "format" not in request.get("output_config", {})
    assert request["output_config"]["effort"]
    system_text = json.dumps(request["system"])
    assert "JSON Schema" in system_text and "trigger_event_relevance" in system_text
    assert schema  # still validated against the full schema
    # Without web search, structured outputs are used as before.
    plain, _ = build_request(_request())
    assert plain["output_config"]["format"]["type"] == "json_schema"


def test_a_json_answer_after_cited_prose_is_extracted_and_validated():
    prose = "Searches found the ETF flow report [1]. Final answer:\n" + json.dumps(JUDGE)
    runtime, _client = _runtime([claude_message(text=prose, blocks=_search_blocks(), web_search_requests=2)])
    response = runtime.create(timeout=5.0, **_request(tools=[{"type": "web_search"}]))
    assert json.loads(response.output_text) == JUDGE


def test_web_search_answer_without_valid_json_fails_closed():
    runtime, _client = _runtime([claude_message(text="I could not decide.", blocks=_search_blocks(),
                                                web_search_requests=2)])
    with pytest.raises(ClaudeOutputError):
        runtime.create(timeout=5.0, **_request(tools=[{"type": "web_search"}]))
