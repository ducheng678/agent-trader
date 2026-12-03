"""Replay capture: the recorded inputs and model responses of governed decisions (OBS-06).

A governed decision can be re-run offline only from what was recorded when
it ran. This module writes and reads that record, one JSON line per item, in
``DECISION_REPLAY_CAPTURE_PATH`` (off when unset):

* ``{"kind": "request", "trace_id", "workflow_id", "captured_at",
  "as_of_epoch", "request": <WorkflowRequest JSON>}`` from
  :func:`record_request` (the shadow worker or the governed engine calls it
  with the request it is about to run);
* ``{"kind": "model_response", "trace_id", "schema_id", "attempt",
  "model_tier", "content", "usage"}`` from :class:`RecordingModelClient`
  around the governed model client;
* ``{"kind": "prompt_release", "trace_id", "workflow_id",
  "prompt_release_digest"}`` from :func:`record_prompt_release` (the governed
  engine, after its run): the workflow prompt pin the decision ran with, so
  ``--rerun`` uses that bundle and refuses when it is not available;
* ``{"kind": "legacy_request", "trace_id", "inputs", "engine",
  "live_prompt_release"}`` from :func:`record_legacy_request` at the legacy
  engine's decision entry (``DiscretionaryLLMEngine.get_playbook``);
* ``{"kind": "legacy_model_call", "trace_id", "phase", "model", "request",
  "request_sha256", "response"}`` from :func:`record_legacy_model_call` at the
  legacy engine's provider call (``ToolCallingMixin._provider_call_with_retry``).

Large inline payloads (chart image data URLs, very long strings) are replaced
by their SHA-256 so a capture line stays small.

Strings are passed through the structured-logging redaction on write, so a
credential that reached an event or a model answer never lands here.
:class:`RecordedModelProvider` serves the recorded responses back to the
agent driver, in order per output schema, for ``--rerun``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from market_agent.ops.structured_logging import redact

CAPTURE_SCHEMA_VERSION = "decision-replay-capture-v1"
_WRITE_LOCK = threading.Lock()


def capture_path(env: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    source = os.environ if env is None else env
    raw = str(source.get("DECISION_REPLAY_CAPTURE_PATH", "") or "").strip()
    return Path(raw) if raw and raw.lower() != "off" else None


def _append(path: Path, record: Mapping[str, Any]) -> None:
    line = json.dumps(redact(dict(record)), sort_keys=True, ensure_ascii=False, default=str)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _WRITE_LOCK, path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def _model_json(value: Any) -> Any:
    dump = getattr(value, "model_dump", None)
    return dump(mode="json") if callable(dump) else value


def record_request(request: Any, *, as_of_epoch: Optional[float] = None, path: Optional[Path] = None,
                   source: str = "") -> bool:
    """Record the governed ``WorkflowRequest`` a decision runs on. Never raises; False when off."""
    target = path or capture_path()
    if target is None:
        return False
    try:
        record = {
            "schema_version": CAPTURE_SCHEMA_VERSION, "kind": "request",
            "trace_id": str(getattr(request, "trace_id", "") or ""),
            "workflow_id": str(getattr(request, "workflow_id", "") or ""),
            "captured_at": time.time(),
            "as_of_epoch": float(as_of_epoch) if as_of_epoch is not None else time.time(),
            "request": _model_json(request),
        }
        if source:
            record["source"] = str(source)
        _append(target, record)
        return True
    except Exception:
        return False


def record_prompt_release(request: Any, prompt_release_digest: str, *, path: Optional[Path] = None) -> bool:
    """Record the workflow prompt pin digest a governed decision ran with. Never raises; False when off."""
    target = path or capture_path()
    digest = str(prompt_release_digest or "").strip()
    if target is None or not digest:
        return False
    try:
        _append(target, {
            "schema_version": CAPTURE_SCHEMA_VERSION, "kind": "prompt_release",
            "trace_id": str(getattr(request, "trace_id", "") or ""),
            "workflow_id": str(getattr(request, "workflow_id", "") or ""),
            "prompt_release_digest": digest, "captured_at": time.time(),
        })
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------- legacy engine

_MAX_INLINE_CHARS = 20000
_LEGACY_ENGINE_FIELDS = (
    "symbol", "active_model", "passive_model", "default_search_mode", "active_search_mode", "passive_search_mode",
    "active_reasoning_effort", "passive_reasoning_effort", "execute_now_confidence_threshold",
    "include_chart_images", "include_passive_chart_images", "passive_relevance_threshold",
)


def _compact(value: Any, depth: int = 0) -> Any:
    """A JSON-safe copy with image data URLs and huge strings replaced by their digest."""
    if depth > 40:
        return "<depth-limit>"
    if isinstance(value, str):
        if value.startswith("data:") or len(value) > _MAX_INLINE_CHARS:
            return {"omitted_sha256": hashlib.sha256(value.encode("utf-8", "replace")).hexdigest(),
                    "chars": len(value)}
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _compact(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_compact(item, depth + 1) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _compact(dataclasses.asdict(value), depth + 1)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        try:
            return _compact(dump(mode="json"), depth + 1)
        except Exception:
            pass
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        try:
            return _compact(to_dict(), depth + 1)
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        return _compact({key: item for key, item in vars(value).items() if not key.startswith("_")}, depth + 1)
    return str(value)


def request_digest(request_kwargs: Mapping[str, Any]) -> str:
    """Digest of a legacy provider request (model, instructions and input), compacted as recorded."""
    body = {key: request_kwargs.get(key) for key in ("model", "instructions", "input", "text", "tools", "reasoning")
            if key in request_kwargs}
    return hashlib.sha256(json.dumps(_compact(body), sort_keys=True, ensure_ascii=False, default=str)
                          .encode("utf-8")).hexdigest()


def _current_trace_id() -> str:
    from market_agent.ops.structured_logging import get_trace_id

    return str(get_trace_id() or "")


def record_legacy_request(engine: Any, arguments: Mapping[str, Any], *, path: Optional[Path] = None) -> bool:
    """Hook at the legacy engine's decision entry: its prompt inputs and engine settings. Never raises."""
    target = path or capture_path()
    if target is None:
        return False
    try:
        trace_id = _current_trace_id()
        inputs = {key: _compact(value) for key, value in arguments.items() if key not in {"self", "__class__"}}
        settings = {name: getattr(engine, name) for name in _LEGACY_ENGINE_FIELDS
                    if isinstance(getattr(engine, name, None), (str, int, float, bool))}
        release: dict[str, str] = {}
        selector = getattr(engine, "live_prompt_selector", None)
        if selector is not None:
            bundle = selector.bundle_for(trace_id or None)
            release = {"release_id": str(getattr(bundle, "release_id", "") or ""),
                       "bundle_digest": str(getattr(bundle, "bundle_digest", "") or "")}
        _append(target, {
            "schema_version": CAPTURE_SCHEMA_VERSION, "kind": "legacy_request", "trace_id": trace_id,
            "captured_at": time.time(), "inputs": inputs, "engine": settings, "live_prompt_release": release,
        })
        return True
    except Exception:
        return False


def record_legacy_model_call(*, phase: str, request_kwargs: Mapping[str, Any], response: Any,
                             path: Optional[Path] = None, provider: str = "openai") -> bool:
    """Hook at the legacy engine's provider call: the request it sent and the response. Never raises."""
    target = path or capture_path()
    if target is None:
        return False
    try:
        _append(target, {
            "schema_version": CAPTURE_SCHEMA_VERSION, "kind": "legacy_model_call",
            "trace_id": _current_trace_id(), "phase": str(phase or ""),
            "model": str(request_kwargs.get("model", "") or getattr(response, "model", "") or ""),
            # The live runtime's provider (openai, or anthropic for the Claude runtime).
            "provider": str(provider or "openai"),
            "request": _compact(dict(request_kwargs)), "request_sha256": request_digest(request_kwargs),
            "response": _compact(response), "recorded_at": time.time(),
        })
        return True
    except Exception:
        return False


class RecordingModelClient:
    """``ModelClient`` wrapper that records every response for replay."""

    def __init__(self, inner: Any, path: Path) -> None:
        if not callable(getattr(inner, "invoke", None)):
            raise TypeError("recording client requires a model client")
        self._inner = inner
        self._path = Path(path)

    @property
    def inner(self) -> Any:
        return self._inner

    def invoke(self, request: Any) -> Any:
        response = self._inner.invoke(request)
        try:
            _append(self._path, {
                "schema_version": CAPTURE_SCHEMA_VERSION, "kind": "model_response",
                "trace_id": str(getattr(request, "trace_id", "") or ""),
                "schema_id": str(getattr(request, "output_schema_id", "") or ""),
                "attempt": int(getattr(request, "attempt", 0) or 0),
                "model_tier": str(getattr(getattr(request, "model_tier", ""), "value", "") or ""),
                "content": str(getattr(response, "content", "") or ""),
                "usage": _model_json(getattr(response, "usage", None)),
                "recorded_at": time.time(),
            })
        except Exception:
            pass
        return response


def maybe_recording_client(client: Any) -> Any:
    """``client`` wrapped in a :class:`RecordingModelClient` when capture is configured."""
    target = capture_path()
    return RecordingModelClient(client, target) if target is not None else client


@dataclass
class Capture:
    trace_id: str
    requests: list[dict[str, Any]] = field(default_factory=list)
    responses: list[dict[str, Any]] = field(default_factory=list)
    prompt_releases: list[dict[str, Any]] = field(default_factory=list)
    legacy_requests: list[dict[str, Any]] = field(default_factory=list)
    legacy_calls: list[dict[str, Any]] = field(default_factory=list)

    @property
    def request(self) -> Optional[dict[str, Any]]:
        return self.requests[-1] if self.requests else None

    @property
    def legacy_request(self) -> Optional[dict[str, Any]]:
        return self.legacy_requests[-1] if self.legacy_requests else None

    def prompt_release_digest(self, workflow_id: str = "") -> str:
        for record in reversed(self.prompt_releases):
            if not workflow_id or record.get("workflow_id") == workflow_id:
                return str(record.get("prompt_release_digest") or "")
        return ""


def load_capture(trace_id: str, path: Optional[Path]) -> Capture:
    capture = Capture(trace_id=trace_id)
    if path is None or not Path(path).is_file():
        return capture
    with Path(path).open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if not isinstance(record, dict) or record.get("trace_id") != trace_id:
                continue
            kind = record.get("kind")
            if kind == "request":
                capture.requests.append(record)
            elif kind == "model_response":
                capture.responses.append(record)
            elif kind == "prompt_release":
                capture.prompt_releases.append(record)
            elif kind == "legacy_request":
                capture.legacy_requests.append(record)
            elif kind == "legacy_model_call":
                capture.legacy_calls.append(record)
    return capture


class RecordedResponseMissing(RuntimeError):
    """The rerun asked for a model response the trace did not record (not retryable)."""


class RecordedModelProvider:
    """Serves a trace's recorded model responses back, in order per output schema."""

    def __init__(self, responses: Sequence[Mapping[str, Any]]) -> None:
        self._queues: dict[str, list[Mapping[str, Any]]] = {}
        # The model ids the recording used per tier (a tier change serves the
        # recorded model of the new tier, never an assumed name).
        self._models: dict[str, tuple[Any, Any]] = {}
        for item in responses:
            self._queues.setdefault(str(item.get("schema_id", "")), []).append(item)
            usage = item.get("usage") if isinstance(item.get("usage"), Mapping) else {}
            tier = str(usage.get("model_tier") or item.get("model_tier") or "")
            if tier and tier not in self._models and (usage.get("model_id") or usage.get("pricing_model_id")):
                self._models[tier] = (usage.get("model_id"), usage.get("pricing_model_id"))
        self._lock = threading.Lock()
        self.served = 0
        self.missing: list[str] = []
        self.tier_changes: list[str] = []

    def invoke(self, request: Any) -> Any:
        from market_agent.workflow_agent_contracts import AgentUsage
        from market_agent.workflow_agent_driver import ModelResponse

        schema_id = str(getattr(request, "output_schema_id", "") or "")
        with self._lock:
            queue = self._queues.get(schema_id) or []
            if not queue:
                self.missing.append(f"{schema_id}#attempt{getattr(request, 'attempt', '?')}")
                raise RecordedResponseMissing(f"no recorded model response left for {schema_id}")
            item = queue.pop(0)
            self.served += 1
        usage = dict(item.get("usage") or {})
        tier = getattr(request, "model_tier", None)
        tier_value = str(getattr(tier, "value", "") or "")
        if tier_value and usage.get("model_tier") not in (None, tier_value):
            model_id, pricing_model_id = self._models.get(tier_value, (None, None))
            self.tier_changes.append(
                f"{schema_id}: recorded {usage.get('model_tier')} ({usage.get('model_id')}) served as {tier_value}"
                + (f" ({model_id})" if model_id else " (no recorded model for that tier)"))
            usage.update(model_tier=tier_value, model_id=model_id, pricing_model_id=pricing_model_id)
        if not usage:
            usage = {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0, "model_tier": tier_value or "luna",
                     "provider": "recorded"}
        # JSON mode: the strict contract accepts the recorded enum values as strings there.
        return ModelResponse(content=str(item.get("content", "")),
                             usage=AgentUsage.model_validate_json(json.dumps(usage)))
