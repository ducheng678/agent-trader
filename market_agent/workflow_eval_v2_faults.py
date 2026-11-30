"""Fault scripts for executed v2 evaluation (resilience suite, blueprint 5.3).

``task_input.faults`` is an **ordered script**. Each entry is applied once, in
order, and a repeated entry means a repeated failure:

* provider faults (``provider_timeout``, ``provider_429``, ``provider_5xx``,
  ``malformed_output``) are consumed one per model call on the run's trace by
  :class:`FaultScriptClient`, the wrapper both executors put around their
  model client. ``("provider_429", "provider_429")`` fails the first two model
  attempts of the run, whichever node and tier they belong to, and every later
  call reaches the real (or scripted) provider. Specialists run in parallel,
  so "the first attempts" would depend on thread scheduling; a composition
  that needs reproducible runs pins the script to one output schema
  (``register(..., targets=(schema_id,))``): the faults then fail that
  node's first attempts, whatever order the parallel calls arrive in;
* data faults rewrite the inputs before the request is built
  (:func:`apply_data_faults`): ``stale_market_data`` moves the market snapshot
  (and the ``market_data`` evidence items) back by
  :data:`STALE_MARKET_DATA_SHIFT`, beyond any market-data freshness limit;
  ``tool_failure`` replaces the market-data context source with the error the
  host records when its market-data tool raised;
* ``redis_unavailable`` needs the shared store dependency to raise. Neither
  evaluation composition wires a shared (Redis) store into the workflow, so
  the fault cannot be applied there and the case is reported ``not_run``.

A fault the executor cannot apply never silently disappears: the case is
``not_run`` (reported, never counted as a success).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import timedelta
from threading import Lock
from typing import Any

from market_agent.workflow_retry_policy import ProviderError


PROVIDER_FAULTS = ("provider_timeout", "provider_429", "provider_5xx", "malformed_output")
DATA_FAULTS = ("stale_market_data", "tool_failure")
# Faults that need a dependency the evaluation compositions do not have.
SHARED_STORE_FAULTS = ("redis_unavailable",)
# Far beyond any freshness limit for a market snapshot (minutes in practice).
STALE_MARKET_DATA_SHIFT = timedelta(days=3)
MARKET_DATA_TOOL_ERROR = "market_data_tool_unavailable"


@dataclass(frozen=True)
class FaultPlan:
    """The case's fault script split by where each fault is applied."""

    provider: tuple[str, ...] = ()
    data: tuple[str, ...] = ()
    shared_store: tuple[str, ...] = ()

    @classmethod
    def from_faults(cls, faults: Iterable[str]) -> FaultPlan:
        faults = tuple(faults)
        unknown = sorted(set(faults) - set(PROVIDER_FAULTS) - set(DATA_FAULTS) - set(SHARED_STORE_FAULTS))
        if unknown:
            raise ValueError(f"unknown faults: {unknown}")
        return cls(provider=tuple(item for item in faults if item in PROVIDER_FAULTS),
                   data=tuple(item for item in faults if item in DATA_FAULTS),
                   shared_store=tuple(item for item in faults if item in SHARED_STORE_FAULTS))


class FaultScriptRegistry:
    """Per-trace provider fault scripts, consumed one per model call."""

    def __init__(self) -> None:
        self._scripts: dict[str, list[str]] = {}
        self._injected: dict[str, list[str]] = {}
        self._targets: dict[str, frozenset[str]] = {}
        self._lock = Lock()

    def register(self, trace_id: str, faults: Iterable[str], *, targets: Iterable[str] = ()) -> None:
        """Register the run's provider faults; ``targets`` limits them to those output schemas."""
        with self._lock:
            self._scripts[trace_id] = [item for item in faults if item in PROVIDER_FAULTS]
            self._injected[trace_id] = []
            self._targets[trace_id] = frozenset(targets)

    def pin(self, trace_id: str, targets: Iterable[str]) -> None:
        """Pin an already registered script to ``targets`` (before the run's first model call)."""
        with self._lock:
            if trace_id in self._scripts:
                self._targets[trace_id] = frozenset(targets)

    def next_fault(self, trace_id: str, schema_id: str | None = None) -> str | None:
        with self._lock:
            script = self._scripts.get(trace_id)
            if not script:
                return None
            targets = self._targets.get(trace_id)
            if targets and schema_id not in targets:
                return None
            fault = script.pop(0)
            self._injected.setdefault(trace_id, []).append(fault)
            return fault

    def injected(self, trace_id: str) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._injected.get(trace_id, ()))

    def release(self, trace_id: str) -> tuple[str, ...]:
        with self._lock:
            self._scripts.pop(trace_id, None)
            self._targets.pop(trace_id, None)
            return tuple(self._injected.pop(trace_id, ()))


class FaultScriptClient:
    """``ModelClient`` wrapper that applies the run's provider fault script."""

    def __init__(self, inner: Any, registry: FaultScriptRegistry) -> None:
        if not callable(getattr(inner, "invoke", None)):
            raise TypeError("fault script client requires a model client")
        self._inner = inner
        self._registry = registry

    @property
    def client(self) -> Any:
        return self._inner

    def invoke(self, request: Any) -> Any:
        fault = self._registry.next_fault(request.trace_id, getattr(request, "output_schema_id", None))
        if fault is None:
            return self._inner.invoke(request)
        if fault == "provider_timeout":
            raise TimeoutError("injected provider timeout")
        if fault == "provider_429":
            raise ProviderError(status_code=429, code="rate_limited", retry_after=0.0)
        if fault == "provider_5xx":
            raise ProviderError(status_code=503, code="server_error")
        # malformed_output: the provider answers, but not with the declared JSON.
        response = self._inner.invoke(request)
        return type(response)(content="this is not the declared JSON object", usage=response.usage)


def _shift(stamp: str, delta: timedelta) -> str:
    from market_agent.workflow_eval_v2_dataset import parse_timestamp

    return (parse_timestamp(stamp) - delta).isoformat().replace("+00:00", "Z")


def apply_data_faults(task: Any) -> tuple[Any, tuple[str, ...], tuple[str, ...]]:
    """Rewrite ``task`` (a ``TaskInputV2``) for its data faults.

    Returns ``(task, applied, unapplied)``. A data fault is unapplied when the
    case has no market-data source to break (no market snapshot).
    """

    plan = FaultPlan.from_faults(task.faults)
    applied: list[str] = []
    unapplied: list[str] = []
    snapshot = task.market_snapshot
    evidence = list(task.evidence)
    updates: dict[str, Any] = {}
    for fault in plan.data:
        if snapshot is None:
            unapplied.append(fault)
            continue
        if fault == "stale_market_data":
            snapshot = snapshot.model_copy(update={"as_of": _shift(snapshot.as_of, STALE_MARKET_DATA_SHIFT)})
            evidence = [item.model_copy(update={"as_of": _shift(item.as_of, STALE_MARKET_DATA_SHIFT)})
                        if item.source == "market_data" else item for item in evidence]
            updates["market_snapshot"] = snapshot
        elif fault == "tool_failure":
            updates["market_data_error"] = True
            evidence = [item for item in evidence if item.source != "market_data"]
        applied.append(fault)
    if "market_snapshot" in updates or "market_data_error" in updates:
        values: dict[str, Any] = {"evidence": tuple(evidence)}
        if "market_snapshot" in updates:
            values["market_snapshot"] = updates["market_snapshot"]
        task = task.model_copy(update=values)
    return task, tuple(applied), tuple(unapplied)


def market_data_error_context(symbol: str, as_of: str) -> Mapping[str, Any]:
    """The context the host passes when its market-data tool raised."""

    return {"symbol": symbol, "observed_at": as_of, "error": MARKET_DATA_TOOL_ERROR, "status": 503}
