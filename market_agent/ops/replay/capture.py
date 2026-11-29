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
  around the governed model client.

Strings are passed through the structured-logging redaction on write, so a
credential that reached an event or a model answer never lands here.
:class:`RecordedModelProvider` serves the recorded responses back to the
agent driver, in order per output schema, for ``--rerun``.
"""

from __future__ import annotations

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


def record_request(request: Any, *, as_of_epoch: Optional[float] = None, path: Optional[Path] = None) -> bool:
    """Record the governed ``WorkflowRequest`` a decision runs on. Never raises; False when off."""
    target = path or capture_path()
    if target is None:
        return False
    try:
        _append(target, {
            "schema_version": CAPTURE_SCHEMA_VERSION, "kind": "request",
            "trace_id": str(getattr(request, "trace_id", "") or ""),
            "workflow_id": str(getattr(request, "workflow_id", "") or ""),
            "captured_at": time.time(),
            "as_of_epoch": float(as_of_epoch) if as_of_epoch is not None else time.time(),
            "request": _model_json(request),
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

    @property
    def request(self) -> Optional[dict[str, Any]]:
        return self.requests[-1] if self.requests else None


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
            if record.get("kind") == "request":
                capture.requests.append(record)
            elif record.get("kind") == "model_response":
                capture.responses.append(record)
    return capture


class RecordedResponseMissing(RuntimeError):
    """The rerun asked for a model response the trace did not record (not retryable)."""


class RecordedModelProvider:
    """Serves a trace's recorded model responses back, in order per output schema."""

    def __init__(self, responses: Sequence[Mapping[str, Any]]) -> None:
        self._queues: dict[str, list[Mapping[str, Any]]] = {}
        for item in responses:
            self._queues.setdefault(str(item.get("schema_id", "")), []).append(item)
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
            self.tier_changes.append(f"{schema_id}: recorded {usage.get('model_tier')} served as {tier_value}")
            usage.update(model_tier=tier_value, pricing_model_id=f"gpt-5.6-{tier_value}",
                         model_id=f"gpt-5.6-{tier_value}")
        if not usage:
            usage = {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0, "model_tier": tier_value or "luna",
                     "provider": "recorded"}
        # JSON mode: the strict contract accepts the recorded enum values as strings there.
        return ModelResponse(content=str(item.get("content", "")),
                             usage=AgentUsage.model_validate_json(json.dumps(usage)))
