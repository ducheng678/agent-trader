"""Offline stand-ins for the ``anthropic`` SDK client (tests, the chaos suite): no network, no key.

:class:`FakeAnthropicClient` records every ``messages.create`` / ``messages.stream``
request and answers from a script: an ``anthropic.types.Message`` (built
locally with :func:`claude_message`), a mapping, an exception to raise, or a
callable ``(request) -> one of those``. :func:`anthropic_status_error`
builds the SDK's typed HTTP errors (``RateLimitError``, ``OverloadedError``,
...) around a local ``httpx2`` response, exactly as the SDK raises them.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any, List, Optional

API_URL = "https://api.anthropic.com/v1/messages"


def claude_message(*, text: str = "", model: str = "claude-opus-5-5", stop_reason: str = "end_turn",
                   input_tokens: int = 100, output_tokens: int = 20, cache_read: int = 0, cache_write: int = 0,
                   blocks: Optional[Iterable[Mapping[str, Any]]] = None, web_search_requests: Optional[int] = None,
                   stop_details: Optional[Mapping[str, Any]] = None, message_id: str = "msg_fake",
                   thinking_tokens: Optional[int] = None) -> Any:
    """An ``anthropic.types.Message`` built locally (validated by the SDK's own model)."""
    from anthropic.types import Message

    content: List[Mapping[str, Any]] = list(blocks or [])
    if text:
        content.append({"type": "text", "text": text})
    usage: dict[str, Any] = {"input_tokens": input_tokens, "output_tokens": output_tokens,
                             "cache_read_input_tokens": cache_read, "cache_creation_input_tokens": cache_write}
    if web_search_requests is not None:
        usage["server_tool_use"] = {"web_search_requests": web_search_requests, "web_fetch_requests": 0}
    if thinking_tokens is not None:
        usage["output_tokens_details"] = {"thinking_tokens": thinking_tokens}
    payload: dict[str, Any] = {"id": message_id, "type": "message", "role": "assistant", "model": model,
                               "content": content, "stop_reason": stop_reason, "stop_sequence": None,
                               "usage": usage}
    if stop_details is not None:
        payload["stop_details"] = dict(stop_details)
    return Message.model_validate(payload)


def json_message(value: Any, **kwargs: Any) -> Any:
    return claude_message(text=json.dumps(value), **kwargs)


def anthropic_status_error(status: int, *, error_type: str = "", error_code: str = "",
                           retry_after: Optional[str] = None, message: str = "error") -> Any:
    """The SDK's typed status error for ``status`` (``anthropic.RateLimitError`` for 429, ...)."""
    import anthropic
    import httpx2

    request = httpx2.Request("POST", API_URL)
    headers = {"retry-after": retry_after} if retry_after is not None else {}
    response = httpx2.Response(status, headers=headers, request=request)
    error: dict[str, Any] = {"type": error_type or "api_error", "message": message}
    if error_code:
        error["details"] = {"error_code": error_code}
    classes = {400: anthropic.BadRequestError, 401: anthropic.AuthenticationError,
               403: anthropic.PermissionDeniedError, 404: anthropic.NotFoundError, 429: anthropic.RateLimitError,
               500: anthropic.InternalServerError, 529: anthropic.OverloadedError}
    klass = classes.get(status, anthropic.APIStatusError)
    return klass(message, response=response, body={"type": "error", "error": error})


def anthropic_connection_error(*, timeout: bool = False) -> Any:
    import anthropic
    import httpx2

    request = httpx2.Request("POST", API_URL)
    return anthropic.APITimeoutError(request=request) if timeout else anthropic.APIConnectionError(request=request)


Script = Callable[[dict[str, Any]], Any]


class _Stream:
    def __init__(self, message: Any) -> None:
        self._message = message

    def __enter__(self) -> "_Stream":
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None

    def get_final_message(self) -> Any:
        return self._message


class _Messages:
    def __init__(self, owner: "FakeAnthropicClient") -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> Any:
        return self._owner._answer("create", kwargs)

    def stream(self, **kwargs: Any) -> _Stream:
        return _Stream(self._owner._answer("stream", kwargs))


class FakeAnthropicClient:
    """``client.messages.create`` / ``client.messages.stream`` answered from ``script`` (a list or a callable).

    A list is consumed in order (the last entry repeats). ``requests`` holds
    every request with its ``_method``.
    """

    def __init__(self, script: Any) -> None:
        self._script = script
        self.requests: List[dict[str, Any]] = []
        self.messages = _Messages(self)

    def _answer(self, method: str, kwargs: dict[str, Any]) -> Any:
        request = {"_method": method, **kwargs}
        self.requests.append(request)
        if callable(self._script):
            answer = self._script(request)
        else:
            index = min(len(self.requests) - 1, len(self._script) - 1)
            answer = self._script[index]
        if callable(answer) and not isinstance(answer, type):
            answer = answer(request)
        if isinstance(answer, BaseException):
            raise answer
        return answer


__all__ = ["FakeAnthropicClient", "anthropic_connection_error", "anthropic_status_error", "claude_message",
           "json_message"]
