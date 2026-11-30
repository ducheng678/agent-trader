from __future__ import annotations

import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from market_agent.calibration import extract_raw_confidence_value, get_trigger_confidence_calibration
from market_agent.constants import (
    CONDITION_TYPES,
    DEFAULT_DIAGNOSTIC_INSTRUMENT_UNIVERSE,
    ENTRY_ACTION_VALUES,
    MANAGEMENT_QUERY_OMIT_MARKET_SPEC_FIELDS,
    PM_SCENARIO_REQUERY_LOCK_REASONS,
    SEARCH_MODES,
)
from market_agent.events import _iter_jsonl_lines_reverse, parse_utc_iso, strip_item_id_for_llm
from market_agent.logging_utils import print_line
from market_agent.models import (
    Condition,
    EntryPlan,
    EntryScenario,
    ExecuteWhenAll,
    ManagementDecision,
    ObserveWhenAll,
    StrategyDecision,
    _coerce_observe_when_all,
)
from market_agent.openai_usage import (
    _response_attr,
    analyze_web_search_calls,
    count_web_search_tool_calls,
    estimate_openai_usage_cost,
    extract_response_usage,
    extract_web_search_call_details,
    merge_usage_costs,
    merge_usage_dicts,
    normalize_image_input_context,
    sanitize_response_input_messages,
)
from market_agent.playbook import GenericPlaybook
from market_agent.presentation import normalize_entry_price
from market_agent.runtime_views import (
    build_effective_target_position,
    build_empty_strategy_decision,
    build_playbook_execution_view,
)
from market_agent.ops.structured_logging import get_trace_id
from market_agent.prompt_bundles import LivePromptBundle, live_bundle
from market_agent.security.framing import DATA_ONLY_RULE
from market_agent.schemas import (
    HELPER_MARKET_NEWS_CONTEXT_SCHEMA,
    PASSIVE_EVENT_JUDGE_SCHEMA,
    PASSIVE_TECHNICAL_PRICING_SCHEMA,
    PLAYBOOK_SCHEMA,
)
from market_agent.symbols import (
    build_default_query,
    canonicalize_execution_symbol,
    normalize_candidate_key,
    parse_symbol_universe,
)
from market_agent.utils import safe_float

PROMPT_CACHE_KEY_COMPONENT_RE = re.compile(r"[^A-Za-z0-9_-]+")
PROMPT_CACHE_KEY_MAX_LENGTH = 64

def _system_prompt_text(input_messages: List[Dict[str, Any]]) -> str:
    parts: List[str] = []
    for message in input_messages or []:
        if not isinstance(message, dict):
            continue
        if str(message.get("role", "") or "").strip().lower() not in {"system", "developer"}:
            continue
        content = message.get("content")
        if isinstance(content, str):
            if content:
                parts.append(content)
            continue
        for item in content or []:
            if not isinstance(item, dict):
                continue
            if str(item.get("type", "") or "").strip() not in {"input_text", "text"}:
                continue
            text = str(item.get("text", "") or "")
            if text:
                parts.append(text)
    return "\n".join(parts).strip()

def build_prompt_cache_key(
    *,
    prefix: str,
    phase: str,
    model: str,
    input_messages: List[Dict[str, Any]],
) -> str:
    if not _system_prompt_text(input_messages):
        return ""
    safe_prefix = PROMPT_CACHE_KEY_COMPONENT_RE.sub("-", str(prefix or "").strip()).strip("-_") or "market-agent"
    safe_phase = PROMPT_CACHE_KEY_COMPONENT_RE.sub("-", str(phase or "").strip()).strip("-_") or "request"
    safe_model = PROMPT_CACHE_KEY_COMPONENT_RE.sub("-", str(model or "").strip()).strip("-_") or "model"
    cache_key = f"{safe_prefix}-{safe_phase}-{safe_model}"
    if len(cache_key) <= PROMPT_CACHE_KEY_MAX_LENGTH:
        return cache_key
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
    max_prefix_length = PROMPT_CACHE_KEY_MAX_LENGTH - len(digest) - 1
    return f"{cache_key[:max_prefix_length].rstrip('-_')}-{digest}"


class PromptContextMixin:
    def _build_prompt_cache_key(self, *, phase: str, create_kwargs: Dict[str, Any]) -> str:
        if not bool(getattr(self, "prompt_cache_enabled", True)):
            return ""
        return build_prompt_cache_key(
            prefix=str(getattr(self, "prompt_cache_key_prefix", "market-agent") or "market-agent"),
            phase=phase,
            model=str(create_kwargs.get("model", "") or ""),
            input_messages=list(create_kwargs.get("input") or []),
        )
    # AGT-09: the live engine's prompt text is the versioned release in
    # prompts/live/ (market_agent.prompt_bundles); only the data-only rule, a
    # security control, is filled in from code. ``live_prompt_selector`` (set
    # by the engine at startup) picks the active or canary release per trace.
    def _live_prompts(self) -> LivePromptBundle:
        selector = getattr(self, "live_prompt_selector", None)
        if selector is not None:
            return selector.bundle_for(get_trace_id())
        return live_bundle()

    def _build_passive_event_judge_prompt(self, phase: str) -> str:
        return self._live_prompts().passive_event_judge_prompt(data_only_rule=DATA_ONLY_RULE, phase=phase)

    def _build_passive_technical_pricing_prompt(self, phase: str) -> str:
        return self._live_prompts().passive_technical_pricing_prompt(phase=phase)

    def _phase_verify_guidance(self, phase: str) -> str:
        return self._live_prompts().verify_guidance(phase)

    def _build_system_prompt(self, phase: str, trigger_reason: str = "") -> str:
        execute_now_confidence_pct = max(0, min(100, int(round(self.execute_now_confidence_threshold * 100.0))))
        # Same data-only rule for every variant, so the shared cacheable prefix stays intact.
        return self._live_prompts().system_prompt(
            data_only_rule=DATA_ONLY_RULE, phase=phase, trigger_reason=trigger_reason,
            execute_now_confidence_pct=execute_now_confidence_pct,
        )
