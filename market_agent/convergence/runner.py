"""How the bridge runs the governed workflow.

A runner is any callable ``runner(request) -> WorkflowExecution | WorkflowResult``.

:func:`production_runner` (shadow only) builds the repository's
``ProductionWorkflowApplication`` without the HTTP backend (same composition
as the evaluation ``production_executor``: no memory writer, no completion
hook, a local audit store). Its output is never executed. For a shadow
runner, approval requests go to a shadow-local store and nobody is notified
(:func:`disable_shadow_approvals`), so a shadow intent never pages a person.

:func:`harness_runner` (governed: the runs whose intents are executed) runs
the same workflow through ``HarnessWorkflowApplication`` with the deployment
host bindings (``MARKET_AGENT_HARNESS_HOST_FACTORY``, e.g.
``deployment.host:create_bindings``): kernel, completion-candidate factory,
confidence gate and signed receipts. It returns a :class:`HarnessRun` with
the Harness terminal state and, on SUCCEEDED, the kernel's terminal
transition receipt, which the governed engine verifies against the trusted
keys before any intent exists.

The governed workflow never holds an exchange key and has no order tool, so
running it cannot place an order.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional

from market_agent.convergence.config import HARNESS_HOST_FACTORY_ENV, harness_host_factory_configured
from market_agent.workflow_contracts import WorkflowRequest

Runner = Callable[[WorkflowRequest], Any]


@dataclass(frozen=True)
class GovernedRun:
    result: Any
    cost_usd: Optional[float]
    latency_ms: float
    prompt_release_digest: str = ""
    # Set only for a :class:`HarnessRun`: the Harness terminal state
    # ("succeeded", "degraded", ...) and the terminal success receipt.
    harness_state: Optional[str] = None
    harness_receipt: Any = None
    harness_error: Optional[str] = None


@dataclass(frozen=True)
class HarnessRun:
    """One governed workflow run through the Harness."""

    result: Any
    usage: Any
    prompt_release_digest: str
    harness_state: str
    harness_receipt: Any = None
    harness_error: Optional[str] = None


def normalise_run(raw: Any, latency_ms: float) -> GovernedRun:
    """Accept a :class:`HarnessRun`, a ``WorkflowExecution`` (result + usage) or a bare ``WorkflowResult``."""
    usage = getattr(raw, "usage", None)
    cost = getattr(usage, "estimated_cost_usd", None) if usage is not None else None
    result = getattr(raw, "result", raw)
    digest = str(getattr(raw, "prompt_release_digest", "") or "")
    harness = raw if isinstance(raw, HarnessRun) else None
    return GovernedRun(
        result=result, cost_usd=None if cost is None else float(cost), latency_ms=float(latency_ms),
        prompt_release_digest=digest,
        harness_state=None if harness is None else str(harness.harness_state),
        harness_receipt=None if harness is None else harness.harness_receipt,
        harness_error=None if harness is None else harness.harness_error,
    )


class RunnerUnavailableError(RuntimeError):
    """The governed workflow could not be composed (missing credentials or configuration)."""


class _SilentNotifier:
    """Shadow approvals: nobody is notified."""

    def notify(self, record: Any) -> None:
        del record


def disable_shadow_approvals(directory: Path, env: Optional[Mapping[str, str]] = None) -> bool:
    """Route this process's workflow approval requests to a shadow-local store, without notifications.

    The governed graph reads the process-default approval gateway
    (``WORKFLOW_APPROVAL_*``). A shadow process must neither create approval
    requests in the real store nor page a person for an intent that is never
    executed, yet it should take the route a governed run would take. When
    approvals are configured, the process default becomes a gateway over
    ``<directory>/shadow-approvals.sqlite3`` with a silent notifier; when
    they are not, nothing changes (escalations end in no-trade, as in
    governed mode). Only shadow runners call this: a shadow trader process
    runs no executing workflow. True when the override was installed.
    """
    from market_agent import approvals

    source = os.environ if env is None else env
    if approvals.store_from_environment(source) is None:
        return False
    directory.mkdir(parents=True, exist_ok=True)
    gateway = approvals.ApprovalGateway(
        store=approvals.SqliteApprovalStore(directory / "shadow-approvals.sqlite3"),
        notifier=_SilentNotifier(),
        policy=approvals.ApprovalPolicy.from_environment(source),
    )
    with approvals._DEFAULT_LOCK:
        approvals._DEFAULT_GATEWAY = gateway
    return True


def _audit_directory(audit_dir: Optional[str]) -> Path:
    directory = Path(audit_dir or os.getenv("SHADOW_AUDIT_DIR", "") or "runtime/convergence")
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _production_application(directory: Path, audit_name: str) -> Any:
    from market_agent.llm_provider import (
        ANTHROPIC, LLMProviderConfigError, provider_credentials_present, provider_for,
    )

    try:
        provider = provider_for("workflow")
    except LLMProviderConfigError as error:
        raise RunnerUnavailableError(str(error)) from error
    if provider == ANTHROPIC:
        if not provider_credentials_present(provider):
            raise RunnerUnavailableError("ANTHROPIC_API_KEY is not set; the governed workflow (provider anthropic) "
                                         "cannot run")
    elif not os.getenv("OPENAI_API_KEY", "").strip():
        raise RunnerUnavailableError("OPENAI_API_KEY is not set; the governed workflow cannot run")
    from market_agent.backend.settings import BackendSettings
    from market_agent.workflow_audit import AuditStore, AuditWriter
    from market_agent.workflow_production_application import (
        ProductionWorkflowApplication,
        _production_dependencies,
    )

    settings = BackendSettings().validate()
    audit_writer = AuditWriter(AuditStore(directory / audit_name))

    def dependency_factory() -> Any:
        return _production_dependencies(
            settings=settings, memory_repository=None, semantic_cache=None, historical_answer_cache=None,
            prompt_release_manager=None, completion_hook=lambda *_args: None, audit_writer=audit_writer,
        )

    return ProductionWorkflowApplication(dependency_factory)


def _lazy(build: Callable[[], Any]) -> Callable[[], Any]:
    lock = threading.Lock()
    holder: Dict[str, Any] = {}

    def get() -> Any:
        with lock:
            value = holder.get("value")
            if value is None:
                try:
                    value = build()
                except RunnerUnavailableError:
                    raise
                except Exception as exc:
                    raise RunnerUnavailableError(
                        f"governed workflow composition failed: {type(exc).__name__}: {exc}") from exc
                holder["value"] = value
            return value

    return get


def production_runner(*, audit_dir: Optional[str] = None) -> Runner:
    """Shadow runner: the production workflow run directly, never executed.

    Approval requests are kept shadow-local and silent. Raises
    :class:`RunnerUnavailableError` per call until the workflow composes.
    """

    def build() -> Any:
        directory = _audit_directory(audit_dir)
        application = _production_application(directory, "shadow-audit.sqlite3")
        disable_shadow_approvals(directory)
        return application

    application = _lazy(build)

    def run(request: WorkflowRequest) -> Any:
        return application().execute_workflow(request)

    return run


harness_bindings_configured = harness_host_factory_configured


def load_harness_bindings(env: Optional[Mapping[str, str]] = None) -> Any:
    """Build the deployment host bindings named by ``MARKET_AGENT_HARNESS_HOST_FACTORY``.

    Trusted keys are installed first, so the factory's signer and artifact
    are checked against the deployed trust set. Raises on any problem.
    """
    from importlib import import_module

    from market_agent.backend.governed_bootstrap import HarnessHostBindings
    from market_agent.workflow_execution_backend import install_trusted_keys_from_environment
    from market_agent.workflow_harness import HarnessKernel

    source = os.environ if env is None else env
    if not harness_bindings_configured(source):
        raise RunnerUnavailableError(f"{HARNESS_HOST_FACTORY_ENV} must name the Harness host factory (module:callable)")
    install_trusted_keys_from_environment(source)
    module_name, _, attribute = str(source.get("MARKET_AGENT_HARNESS_HOST_FACTORY", "")).strip().rpartition(":")
    factory = getattr(import_module(module_name), attribute, None)
    if not callable(factory):
        raise RunnerUnavailableError("the configured Harness host factory is not callable")
    bindings = factory()
    if type(bindings) is not HarnessHostBindings or type(bindings.kernel) is not HarnessKernel:
        raise RunnerUnavailableError("the Harness host factory returned invalid bindings")
    return bindings


def harness_runner_from_bindings(
    bindings: Any,
    *,
    run_workflow: Callable[[WorkflowRequest], Any],
    run_observed_workflow: Optional[Callable[[WorkflowRequest, Callable[[Any], object]], Any]] = None,
    accepted_result_committer: Optional[Callable[..., object]] = None,
) -> Runner:
    """A runner that executes each request through ``HarnessWorkflowApplication`` with ``bindings``.

    The returned :class:`HarnessRun` carries the Harness terminal state; on
    SUCCEEDED with a result, also the kernel's terminal success receipt.
    The governed engine verifies that receipt; a run without one is no-trade.
    """
    from market_agent.workflow_harness_application import HarnessWorkflowApplication
    from market_agent.workflow_harness_contracts import RunState

    digests: Dict[str, str] = {}
    digest_lock = threading.Lock()
    observed: Optional[Callable[[WorkflowRequest, Callable[[Any], object]], Any]] = None
    if run_observed_workflow is not None:
        inner_observed = run_observed_workflow

        def observed_and_remember(request: WorkflowRequest, sink: Callable[[Any], object]) -> Any:
            execution = inner_observed(request, sink)
            with digest_lock:
                digests[request.workflow_id] = str(getattr(execution, "prompt_release_digest", "") or "")
            return execution

        observed = observed_and_remember

    application = HarnessWorkflowApplication(
        kernel=bindings.kernel,
        run_workflow=run_workflow,
        run_observed_workflow=observed,
        completion_candidate_factory=bindings.completion_candidate_factory,
        accepted_result_committer=accepted_result_committer,
    )

    def run(request: WorkflowRequest) -> HarnessRun:
        execution = application.execute(request)
        with digest_lock:
            digest = digests.pop(request.workflow_id, "")
        state = execution.view.run_state
        receipt = None
        error = execution.workflow_error
        if state is RunState.SUCCEEDED and execution.workflow_result is not None:
            try:
                receipt = application.kernel.terminal_receipt(execution.handle.run_id)
            except Exception as exc:
                error = f"terminal_receipt_unavailable:{type(exc).__name__}"
        return HarnessRun(result=execution.workflow_result, usage=execution.workflow_usage,
                          prompt_release_digest=digest, harness_state=state.value,
                          harness_receipt=receipt, harness_error=error)

    return run


def harness_runner(*, audit_dir: Optional[str] = None, env: Optional[Mapping[str, str]] = None,
                   bindings: Any = None) -> Runner:
    """The governed (executing) runner: the production workflow through the Harness.

    ``bindings`` are built eagerly (from ``MARKET_AGENT_HARNESS_HOST_FACTORY``
    unless given), so bad key material or a bad artifact stops start-up; the
    workflow application is composed lazily on the first run.
    """
    resolved = bindings if bindings is not None else load_harness_bindings(env)
    application = _lazy(lambda: _production_application(_audit_directory(audit_dir), "governed-audit.sqlite3"))
    inner = harness_runner_from_bindings(
        resolved,
        run_workflow=lambda request: application().run_workflow(request),
        run_observed_workflow=lambda request, sink: application().execute_workflow(request, checkpoint_sink=sink),
        accepted_result_committer=lambda request, result, proof: application().commit_accepted_result(
            request, result, proof),
    )

    def run(request: WorkflowRequest) -> HarnessRun:
        application()  # compose (or raise RunnerUnavailableError) before a Harness run is created
        return inner(request)

    return run


def timed_run(runner: Runner, request: WorkflowRequest) -> GovernedRun:
    started = time.monotonic()
    raw = runner(request)
    return normalise_run(raw, (time.monotonic() - started) * 1000.0)
