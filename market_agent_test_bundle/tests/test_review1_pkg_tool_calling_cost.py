"""The per-call cost fed to the daily budget includes web-search tool calls."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from market_agent import tool_calling
from market_agent.openai_usage import (
    count_web_search_tool_calls,
    estimate_openai_usage_cost,
    extract_response_usage,
    get_openai_web_search_tool_price_usd_per_1k,
)


def _response(web_searches: int) -> SimpleNamespace:
    usage = SimpleNamespace(
        input_tokens=10_000,
        output_tokens=2_000,
        total_tokens=12_000,
        input_tokens_details=SimpleNamespace(cached_tokens=4_000),
        output_tokens_details=SimpleNamespace(reasoning_tokens=500),
    )
    output = [SimpleNamespace(type="web_search_call") for _ in range(web_searches)]
    output.append(SimpleNamespace(type="message"))
    return SimpleNamespace(usage=usage, output=output)


@pytest.fixture(autouse=True)
def _default_prices(monkeypatch):
    for name in (
        "OPENAI_PRICE_INPUT_PER_1M_USD",
        "OPENAI_PRICE_CACHED_INPUT_PER_1M_USD",
        "OPENAI_PRICE_OUTPUT_PER_1M_USD",
        "OPENAI_WEB_SEARCH_TOOL_PRICE_PER_1K_USD",
    ):
        monkeypatch.delenv(name, raising=False)


def test_cost_matches_the_shared_estimator_including_web_search():
    response = _response(web_searches=3)
    expected = estimate_openai_usage_cost(
        model="gpt-5.4",
        usage=extract_response_usage(response),
        web_search_tool_calls=count_web_search_tool_calls(response),
    )["estimated_total_cost_usd"]
    assert tool_calling._response_cost_usd("gpt-5.4", response) == pytest.approx(expected)


def test_web_search_calls_add_their_tool_price():
    without = tool_calling._response_cost_usd("gpt-5.4", _response(web_searches=0))
    with_searches = tool_calling._response_cost_usd("gpt-5.4", _response(web_searches=4))
    assert without > 0
    assert with_searches - without == pytest.approx(4 / 1000.0 * get_openai_web_search_tool_price_usd_per_1k())


def test_unknown_model_or_bad_response_costs_zero():
    assert tool_calling._response_cost_usd("", _response(web_searches=2)) == 0.0
    assert tool_calling._response_cost_usd("gpt-5.4", object()) == 0.0
