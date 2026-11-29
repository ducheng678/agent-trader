"""How the bridge runs the governed workflow.

A runner is any callable ``runner(request) -> WorkflowExecution | WorkflowResult``.
:func:`production_runner` builds the repository's
``ProductionWorkflowApplication`` without the HTTP backend (same composition
as the evaluation ``production_executor``: no memory writer, no completion
hook, a local audit store). The governed workflow never holds an exchange
key and has no order tool, so running it cannot place an order; the bridge
additionally never passes its output to an executor.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from market_agent.workflow_contracts import WorkflowRequest

Runner = Callable[[WorkflowRequest], Any]


@dataclass(frozen=True)
class GovernedRun:
    result: Any
    cost_usd: Optional[float]
    latency_ms: float
    prompt_release_digest: str = ""


def normalise_run(raw: Any, latency_ms: float) -> GovernedRun:
    """Accept a ``WorkflowExecution`` (result + usage) or a bare ``WorkflowResult``."""
    usage = getattr(raw, "usage", None)
    cost = getattr(usage, "estimated_cost_usd", None) if usage is not None else None
    result = getattr(raw, "result", raw)
    digest = str(getattr(raw, "prompt_release_digest", "") or "")
    return GovernedRun(result=result, cost_usd=None if cost is None else float(cost),
                       latency_ms=float(latency_ms), prompt_release_digest=digest)


class RunnerUnavailableError(RuntimeError):
    """The governed workflow could not be composed (missing credentials or configuration)."""


def production_runner(*, audit_dir: Optional[str] = None) -> Runner:
    """Lazily composed production workflow; raises :class:`RunnerUnavailableError` per call until it composes."""
    lock = threading.Lock()
    holder: dict[str, Any] = {}

    def build() -> Any:
        if not os.getenv("OPENAI_API_KEY", "").strip():
            raise RunnerUnavailableError("OPENAI_API_KEY is not set; the governed workflow cannot run")
        from market_agent.backend.settings import BackendSettings
        from market_agent.workflow_audit import AuditStore, AuditWriter
        from market_agent.workflow_production_application import (
            ProductionWorkflowApplication,
            _production_dependencies,
        )

        directory = Path(audit_dir or os.getenv("SHADOW_AUDIT_DIR", "") or "runtime/convergence")
        directory.mkdir(parents=True, exist_ok=True)
        settings = BackendSettings().validate()
        audit_writer = AuditWriter(AuditStore(directory / "shadow-audit.sqlite3"))

        def dependency_factory() -> Any:
            return _production_dependencies(
                settings=settings, memory_repository=None, semantic_cache=None, historical_answer_cache=None,
                prompt_release_manager=None, completion_hook=lambda *_args: None, audit_writer=audit_writer,
            )

        return ProductionWorkflowApplication(dependency_factory)

    def run(request: WorkflowRequest) -> Any:
        with lock:
            application = holder.get("app")
            if application is None:
                try:
                    application = build()
                except RunnerUnavailableError:
                    raise
                except Exception as exc:
                    raise RunnerUnavailableError(f"governed workflow composition failed: {type(exc).__name__}: {exc}") from exc
                holder["app"] = application
        return application.execute_workflow(request)

    return run


def timed_run(runner: Runner, request: WorkflowRequest) -> GovernedRun:
    started = time.monotonic()
    raw = runner(request)
    return normalise_run(raw, (time.monotonic() - started) * 1000.0)
