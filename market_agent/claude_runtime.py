"""Claude Messages API runtime for the live engine: the counterpart of ``LangChainResponsesRuntime``.

:class:`ClaudeMessagesRuntime` takes the same ``create(timeout=..., **kwargs)``
call the live engine's provider path (:mod:`market_agent.tool_calling`) sends
to the OpenAI runtime (Responses-API shaped ``model``, ``input``, ``text``,
``reasoning``, ``tools``, ``max_output_tokens``, ``prompt_cache_key``) and
returns the same :class:`~market_agent.langchain_runtime.LangChainResponse`
/ :class:`~market_agent.langchain_runtime.LangChainUsage`, so retries, the
breaker, budgets, rate limits, tracing, replay capture, the passive judge,
technical pricing and the playbook phase work unchanged. It calls the
official ``anthropic`` SDK (``anthropic.Anthropic()``, which reads
``ANTHROPIC_API_KEY`` or the SDK credential chain) with ``max_retries=0``:
retries belong to the engine's taxonomy, not the SDK.

Request mapping:

* ``system`` messages become the top-level ``system`` prompt (cached with
  ``cache_control`` when the engine sends a ``prompt_cache_key``); user text
  and chart images (``input_image`` data URLs) become ``text`` and base64
  ``image`` blocks.
* ``text.format`` (a strict JSON schema) becomes ``output_config.format``,
  adapted once in :mod:`market_agent.claude_schema`; the constraints the wire
  schema cannot carry are re-checked on the answer.
* ``reasoning.effort`` becomes ``output_config.effort`` through the policy's
  ``claude_equivalents.effort_map`` (a level the model does not list falls
  back to its policy effort). ``thinking`` is never sent: Claude Opus 5.5
  thinks adaptively and rejects ``{"type": "disabled"}``. Sampling
  parameters (``temperature``) are sent only to a model whose policy entry
  accepts them (none of the 5.5 family does).
* ``{"type": "web_search"}`` becomes the ``web_search_20260209`` server tool
  with the live web-search allowlist (``allowed_domains``, from
  :func:`market_agent.retrieval_rag.web_search_allowed_domains`) and the
  policy's ``max_uses``. ``tool_choice`` is never forced (a 400 on Opus 5.5).
* ``max_output_tokens`` becomes ``max_tokens`` (default: the policy's
  ``claude_equivalents.max_tokens``); above 16,000 the request is streamed
  and the final message collected.

Response handling: ``stop_reason`` is checked before any content is read.
``pause_turn`` (a long server-tool turn) is continued by sending the paused
assistant content back, up to :data:`MAX_PAUSE_CONTINUATIONS` times, usage
summed. ``refusal`` raises :class:`ClaudeRefusalError` and ``max_tokens`` /
``model_context_window_exceeded`` raise :class:`ClaudeTruncatedError`: both
are :class:`ClaudeOutputError`, which
:func:`market_agent.tool_calling.classify_provider_error` classes as a
non-retryable logic failure, so the decision is dropped and no new entry is
made (the risk session keeps running). Web search calls are exposed as
Responses-API ``web_search_call`` output items (query in ``action``, result
URLs in ``action.sources``, an error result as ``status: failed`` with its
``error_code``), the structure the existing accounting
(``count_web_search_tool_calls``, ``extract_web_search_call_details``,
``analyze_web_search_calls``) and the citation allowlist read.

Server-side refusal fallbacks (the ``fallbacks`` request parameter) are
**never** enabled: a decision must come from the model the evaluation gate
bound, and the repository forbids silently changing the decision model. A
refusal is a failed decision, not a reason to ask another model.
"""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Mapping
from typing import Any, Callable, Dict, List, Optional, Tuple

from market_agent.claude_schema import claude_output_schema, schema_violations, unwrap_format
from market_agent.langchain_runtime import LangChainResponse, LangChainUsage
from market_agent.providers.policy import ModelEntry, ModelPolicy, model_policy

PROVIDER = "anthropic"
WEB_SEARCH_TOOL_NAME = "web_search"
DEFAULT_WEB_SEARCH_TOOL_TYPE = "web_search_20260209"
DEFAULT_MAX_TOKENS = 16000
STREAMING_THRESHOLD_TOKENS = 16000
MAX_PAUSE_CONTINUATIONS = 4
_IMAGE_MEDIA_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})


class ClaudeOutputError(ValueError):
    """The provider answered, but the answer cannot be used (no decision is taken from it).

    A ``ValueError`` with ``logic_reason``: the live taxonomy classes it as a
    logic failure (never retried, never served by a fallback model, never
    counted by the breaker); the governed retry policy sees ``code`` as a
    permanent provider code.
    """

    logic_reason = "malformed_output"
    code = "malformed_output"

    def __init__(self, message: str, *, model: str = "", response_id: str = "",
                 usage: Optional[LangChainUsage] = None) -> None:
        super().__init__(message)
        self.model = model
        self.response_id = response_id
        self.usage = usage


class ClaudeRefusalError(ClaudeOutputError):
    """``stop_reason: refusal``: Claude declined; ``category``/``explanation`` from ``stop_details``."""

    logic_reason = "refusal"
    code = "safety"

    def __init__(self, message: str, *, category: str = "", explanation: str = "", **kwargs: Any) -> None:
        super().__init__(message, **kwargs)
        self.category = category
        self.explanation = explanation


class ClaudeTruncatedError(ClaudeOutputError):
    """The answer stopped at ``max_tokens`` (or the context window): incomplete output."""

    logic_reason = "truncated"


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _count(value: Any, name: str) -> int:
    raw = _field(value, name, 0)
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"Claude response has unverified {name}")
    return raw


# --------------------------------------------------------------------------- request mapping


def image_block(url: str) -> Dict[str, Any]:
    """A Messages API image block for an ``input_image`` URL (base64 data URL or https URL)."""
    if url.startswith("data:"):
        header, separator, data = url.partition(",")
        media_type = header[5:].split(";", 1)[0].strip().lower()
        if not separator or ";base64" not in header or media_type not in _IMAGE_MEDIA_TYPES:
            raise ValueError("chart image is not a base64 png, jpeg, gif or webp data URL")
        try:
            base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError("chart image data URL is not valid base64") from error
        return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
    if url.startswith("https://"):
        return {"type": "image", "source": {"type": "url", "url": url}}
    raise ValueError("chart image must be a data URL or an https URL")


def to_claude_messages(messages: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """``(system prompt, messages)`` from Responses-API ``input`` messages."""
    system_parts: List[str] = []
    converted: List[Dict[str, Any]] = []
    for message in messages or []:
        role = str(message.get("role", "") or "").strip().lower()
        blocks: List[Dict[str, Any]] = []
        for item in message.get("content", []) or []:
            if isinstance(item, str):
                item = {"type": "input_text", "text": item}
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type", "") or "").strip()
            if item_type in {"input_text", "text", "output_text"}:
                text = str(item.get("text", "") or "")
                if role in {"system", "developer"}:
                    system_parts.append(text)
                elif text:
                    blocks.append({"type": "text", "text": text})
            elif item_type == "input_image":
                if role in {"system", "developer"}:
                    raise ValueError("images are not allowed in the system prompt")
                blocks.append(image_block(str(item.get("image_url", "") or "")))
        if role in {"system", "developer"} or not blocks:
            continue
        converted.append({"role": "assistant" if role == "assistant" else "user", "content": blocks})
    if not converted or converted[0]["role"] != "user":
        raise ValueError("a Claude request needs a user message first (no prefill)")
    return "\n\n".join(part for part in system_parts if part), converted


def claude_effort(requested: Any, entry: ModelEntry, policy: ModelPolicy) -> Optional[str]:
    """``output_config.effort`` for an OpenAI ``reasoning.effort`` (policy ``effort_map``), else the policy's."""
    mapping = policy.claude_settings.get("effort_map") or {}
    level = str(requested or "").strip().lower()
    mapped = mapping.get(level, level) if isinstance(mapping, Mapping) else level
    if mapped and mapped in entry.effort_levels:
        return str(mapped)
    return str(entry.effort) if entry.sends_effort else None


def web_search_tool(policy: ModelPolicy, allowed_domains: Optional[Tuple[str, ...]] = None) -> Dict[str, Any]:
    """The Claude web search server tool with the live allowlist and the policy's ``max_uses``."""
    settings = policy.claude_settings.get("web_search") or {}
    if allowed_domains is None:
        from market_agent.retrieval_rag import web_search_allowed_domains

        allowed_domains = web_search_allowed_domains()
    tool: Dict[str, Any] = {
        "type": str(settings.get("tool_type", DEFAULT_WEB_SEARCH_TOOL_TYPE) or DEFAULT_WEB_SEARCH_TOOL_TYPE),
        "name": WEB_SEARCH_TOOL_NAME,
        "max_uses": int(settings.get("max_uses", 5) or 5),
    }
    if allowed_domains:
        tool["allowed_domains"] = list(allowed_domains)
    return tool


def build_request(create_kwargs: Mapping[str, Any], *, policy: Optional[ModelPolicy] = None,
                  allowed_domains: Optional[Tuple[str, ...]] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``(messages.create arguments, the original JSON schema or {})`` for a live-engine request."""
    policy = policy or model_policy()
    model_name = str(create_kwargs["model"])
    entry = policy.models.get(model_name)
    if entry is None or entry.provider != PROVIDER:
        owner = entry.provider if entry is not None else "unknown"
        raise ValueError(f"model {model_name} belongs to provider {owner}; "
                         "the Claude runtime serves Anthropic models only")
    system, messages = to_claude_messages(list(create_kwargs.get("input") or []))
    instructions = str(create_kwargs.get("instructions", "") or "").strip()
    if instructions:
        system = instructions + ("\n\n" + system if system else "")
    max_tokens = create_kwargs.get("max_output_tokens")
    if max_tokens is None:
        max_tokens = int(policy.claude_settings.get("max_tokens", DEFAULT_MAX_TOKENS) or DEFAULT_MAX_TOKENS)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError("max output tokens must be a positive integer")
    request: Dict[str, Any] = {"model": model_name, "max_tokens": max_tokens, "messages": messages}
    if system:
        if str(create_kwargs.get("prompt_cache_key") or "").strip():
            request["system"] = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        else:
            request["system"] = system
    if "temperature" in create_kwargs and create_kwargs["temperature"] is not None and entry.accepts_temperature:
        request["temperature"] = float(create_kwargs["temperature"])
    output_config: Dict[str, Any] = {}
    effort = claude_effort((create_kwargs.get("reasoning") or {}).get("effort"), entry, policy)
    if effort is not None:
        output_config["effort"] = effort
    tools: List[Dict[str, Any]] = []
    for tool in list(create_kwargs.get("tools") or []):
        tool_type = str(_field(tool, "type", "") or "")
        if tool_type in {"web_search", "web_search_preview"} or tool_type.startswith("web_search_"):
            tools.append(web_search_tool(policy, allowed_domains))
        else:
            raise ValueError(f"tool type {tool_type!r} has no Claude counterpart in the live runtime")
    original_schema: Dict[str, Any] = {}
    text_format = (create_kwargs.get("text") or {}).get("format")
    if isinstance(text_format, Mapping) and text_format:
        original_schema = dict(unwrap_format(text_format))
        wire_schema, _removed = claude_output_schema(original_schema)
        if tools:
            # Web search results always carry citations, and structured outputs
            # reject citations (400). With web search the schema goes into the
            # system prompt instead; the answer is parsed from the final text
            # and validated against the full schema (fail closed) as usual.
            instruction = (JSON_ANSWER_INSTRUCTION + json.dumps(wire_schema, sort_keys=True, separators=(",", ":")))
            if isinstance(request.get("system"), list):
                request["system"] = list(request["system"]) + [{"type": "text", "text": instruction}]
            elif request.get("system"):
                request["system"] = str(request["system"]) + "\n\n" + instruction
            else:
                request["system"] = instruction
        else:
            output_config["format"] = {"type": "json_schema", "schema": wire_schema}
    if output_config:
        request["output_config"] = output_config
    if tools:
        request["tools"] = tools
    return request, original_schema


JSON_ANSWER_INSTRUCTION = (
    "After any web searches, end your reply with one JSON object and nothing after it. "
    "The JSON object must validate against this JSON Schema: "
)


def final_json_object(text: str) -> Any:
    """The JSON value of ``text``, or of the last top-level JSON object in it (prose before it is ignored)."""
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    found: Any = None
    index = stripped.find("{")
    while index != -1:
        try:
            value, end = decoder.raw_decode(stripped, index)
        except ValueError:
            index = stripped.find("{", index + 1)
            continue
        found = value
        index = stripped.find("{", end)
    if found is None:
        raise ValueError("no JSON object in the answer")
    return found


# --------------------------------------------------------------------------- response mapping


def _source_list(content: Any) -> Tuple[List[Dict[str, str]], str]:
    """``(result sources, error_code)`` of a ``web_search_tool_result`` block's content."""
    if isinstance(content, (list, tuple)):
        sources = []
        for item in content:
            url = str(_field(item, "url", "") or "")
            if url:
                sources.append({"type": "url", "url": url, "title": str(_field(item, "title", "") or "")})
        return sources, ""
    # An error comes back as one object (HTTP 200), not a list.
    return [], str(_field(content, "error_code", "") or "unknown_error")


def web_search_output(blocks: List[Any], reported_requests: Optional[int] = None) -> List[Dict[str, Any]]:
    """Responses-API ``web_search_call`` items for Claude ``server_tool_use`` web_search blocks.

    Each call carries its query (``action.query``) and the URLs of its result
    (``action.sources``) or its ``error_code``. When the usage reports more
    billed searches than blocks, placeholder items keep the call count (and
    so the cost) right.
    """
    results: Dict[str, Any] = {}
    for block in blocks:
        if str(_field(block, "type", "") or "") == "web_search_tool_result":
            results[str(_field(block, "tool_use_id", "") or "")] = _field(block, "content")
    output: List[Dict[str, Any]] = []
    for block in blocks:
        if str(_field(block, "type", "") or "") != "server_tool_use" or _field(block, "name") != WEB_SEARCH_TOOL_NAME:
            continue
        block_id = str(_field(block, "id", "") or "")
        action: Dict[str, Any] = {"type": "search"}
        raw_input = _field(block, "input", {}) or {}
        if isinstance(raw_input, Mapping):
            action.update({str(key): value for key, value in raw_input.items()})
        item: Dict[str, Any] = {"type": "web_search_call", "id": block_id, "status": "completed", "action": action}
        if block_id in results:
            sources, error_code = _source_list(results[block_id])
            if error_code:
                item["status"] = "failed"
                item["error_code"] = error_code
            else:
                action["sources"] = sources
        else:
            item["status"] = "incomplete"
        output.append(item)
    if reported_requests is not None and reported_requests > len(output):
        for index in range(reported_requests - len(output)):
            output.append({"type": "web_search_call", "id": f"billed-search-{index + 1}", "status": "completed",
                           "action": {"type": "search", "query": ""}, "billing_only": True})
    return output


class _Accumulator:
    def __init__(self) -> None:
        self.input = self.cache_read = self.cache_write = self.output = self.thinking = 0
        self.web_search_requests: Optional[int] = None
        self.blocks: List[Any] = []

    def add(self, message: Any) -> None:
        usage = _field(message, "usage")
        if usage is None:
            raise ValueError("Claude response has no usage")
        self.input += _count(usage, "input_tokens")
        self.cache_read += _count(usage, "cache_read_input_tokens")
        self.cache_write += _count(usage, "cache_creation_input_tokens")
        self.output += _count(usage, "output_tokens")
        details = _field(usage, "output_tokens_details")
        if details is not None:
            self.thinking += _count(details, "thinking_tokens")
        server = _field(usage, "server_tool_use")
        if server is not None:
            self.web_search_requests = (self.web_search_requests or 0) + _count(server, "web_search_requests")
        self.blocks.extend(list(_field(message, "content", []) or []))

    def usage(self) -> LangChainUsage:
        total_input = self.input + self.cache_read + self.cache_write
        return LangChainUsage(
            input_tokens=total_input,
            input_tokens_details={"cached_tokens": self.cache_read, "cache_write_tokens": self.cache_write},
            output_tokens=self.output,
            output_tokens_details={"reasoning_tokens": min(self.thinking, self.output)},
            total_tokens=total_input + self.output,
        )


def _default_client_factory(*, timeout: float) -> Any:
    import anthropic

    # Retries belong to the engine's taxonomy (REL-03), not the SDK.
    return anthropic.Anthropic(timeout=timeout, max_retries=0)


class ClaudeMessagesRuntime:
    """The live engine's Claude runtime (see the module docstring). ``client`` is injectable for tests."""

    provider_name = PROVIDER

    def __init__(self, *, client: Any = None, client_factory: Optional[Callable[..., Any]] = None,
                 policy: Optional[ModelPolicy] = None, allowed_domains: Optional[Tuple[str, ...]] = None,
                 max_pause_continuations: int = MAX_PAUSE_CONTINUATIONS) -> None:
        self._client = client
        self._factory = client_factory or _default_client_factory
        self._policy = policy
        self._allowed_domains = allowed_domains
        self.max_pause_continuations = max(0, int(max_pause_continuations))

    def _sdk(self, timeout: float) -> Any:
        if self._client is None:
            self._client = self._factory(timeout=timeout)
        return self._client

    def _send(self, client: Any, request: Dict[str, Any], timeout: float) -> Any:
        if int(request["max_tokens"]) > STREAMING_THRESHOLD_TOKENS:
            # Large max_tokens: stream and collect the final message (no HTTP timeout on long generations).
            with client.messages.stream(timeout=timeout, **request) as stream:
                return stream.get_final_message()
        return client.messages.create(timeout=timeout, **request)

    def create(self, *, timeout: float, **create_kwargs: Any) -> LangChainResponse:
        policy = self._policy or model_policy()
        request, original_schema = build_request(create_kwargs, policy=policy, allowed_domains=self._allowed_domains)
        client = self._sdk(float(timeout))
        accumulated = _Accumulator()
        paused_content: List[Any] = []
        message: Any = None
        for continuation in range(self.max_pause_continuations + 1):
            attempt = request if not paused_content else {
                **request, "messages": [*request["messages"], {"role": "assistant", "content": list(paused_content)}]}
            message = self._send(client, attempt, float(timeout))
            accumulated.add(message)
            stop_reason = str(_field(message, "stop_reason", "") or "")
            if stop_reason != "pause_turn":
                break
            paused_content.extend(list(_field(message, "content", []) or []))
            if continuation == self.max_pause_continuations:
                raise ClaudeTruncatedError(
                    f"Claude turn still paused after {self.max_pause_continuations} continuations",
                    model=str(_field(message, "model", "") or ""), usage=accumulated.usage())
        return self._normalize(message, accumulated, original_schema)

    def _normalize(self, message: Any, accumulated: _Accumulator, original_schema: Dict[str, Any]) -> LangChainResponse:
        stop_reason = str(_field(message, "stop_reason", "") or "")
        response_model = _field(message, "model")
        if not isinstance(response_model, str) or not response_model.strip():
            raise ValueError("Claude response has unverified provider model")
        response_id = str(_field(message, "id", "") or "")
        usage = accumulated.usage()
        context: Dict[str, Any] = {"model": response_model.strip(), "response_id": response_id, "usage": usage}
        if stop_reason == "refusal":
            details = _field(message, "stop_details")
            category = str(_field(details, "category", "") or "") if details is not None else ""
            explanation = str(_field(details, "explanation", "") or "") if details is not None else ""
            raise ClaudeRefusalError(f"Claude refused the request (category {category or 'unspecified'})",
                                     category=category, explanation=explanation, **context)
        if stop_reason in {"max_tokens", "model_context_window_exceeded"}:
            raise ClaudeTruncatedError(f"Claude output truncated ({stop_reason})", **context)
        text = "".join(str(_field(block, "text", "") or "") for block in accumulated.blocks
                       if _field(block, "type") == "text")
        if original_schema:
            try:
                parsed = final_json_object(text)
            except ValueError as error:
                raise ClaudeOutputError("Claude structured output is not valid JSON", **context) from error
            problems = schema_violations(original_schema, parsed)
            if problems:
                raise ClaudeOutputError("Claude structured output violates the schema: " + "; ".join(problems[:5]),
                                        **context)
            # Callers parse output_text as the JSON answer: drop any prose
            # (and citation text) the model wrote around it.
            text = json.dumps(parsed, ensure_ascii=False)
        return LangChainResponse(
            id=response_id,
            model=response_model.strip(),
            output_text=text,
            usage=usage,
            output=web_search_output(accumulated.blocks, accumulated.web_search_requests),
        )


__all__ = [
    "ClaudeMessagesRuntime", "ClaudeOutputError", "ClaudeRefusalError", "ClaudeTruncatedError",
    "MAX_PAUSE_CONTINUATIONS", "build_request", "claude_effort", "image_block", "to_claude_messages",
    "web_search_output", "web_search_tool", "final_json_object", "JSON_ANSWER_INSTRUCTION",
]
