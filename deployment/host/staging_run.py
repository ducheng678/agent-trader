"""Run ONE governed workflow end to end through the real Harness, offline.

    python -m deployment.host.staging_run --mode passive_event \\
        --script deployment/host/staging/passive_event_playbook.json

What runs is the code a deployment runs: the reference host bindings
(:func:`deployment.host.bindings.create_bindings`: plan compiler, signed
receipt issuer, LangGraph execution backend, signed confidence artifact,
completion-candidate factory), the governed HTTP API (``create_app`` over a
``BackendContainer``), the durable task queue, the Harness workflow
application and the production coordinated workflow (coordinator,
specialists, reflection, risk gate, guardian, assembly, audit, checkpoints).
Only the model provider is replaced, by
:class:`market_agent.evaluation.scripted_provider.ScriptedModelProvider`.

Key material: when ``MARKET_AGENT_HARNESS_SIGNING_KEY_FILE`` is not set, an
ephemeral RSA-2048 key and a trusted-keys file listing it are generated in the
work directory, and a calibrator artifact is signed with it from
``deployment/host/confidence_parameters.json``. With the variables set (a real
staging host), those are used instead and must already be trusted.

The request is built at run time (timestamps relative to now, so the
freshness checks pass) unless ``--request`` names a JSON ``WorkflowSubmission``
payload. Exit status is 0 when the run reaches a safe terminal state
(``succeeded`` or ``degraded``) and, with ``--expect``, that state.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any, Sequence

from market_agent.evaluation.scripted_provider import ScriptBook, ScriptContext, ScriptedModelProvider
from market_agent.workflow_agent_driver import ModelRequest, ModelResponse

from deployment.host.signers import SIGNING_KEY_FILE_ENV, SIGNING_KEY_ID_ENV

STAGING_DIR = Path(__file__).with_name("staging")
TRIGGER_REASONS = {"passive_event": "passive_event_trigger", "active_refresh": "active_refresh"}
TERMINAL_STATES = frozenset({"succeeded", "degraded", "failed", "cancelled"})
API_TOKEN = "staging-run-local-token"


class _CaseProvider:
    """Registers every trace it sees under one script case, then delegates."""

    def __init__(self, provider: ScriptedModelProvider, case_id: str) -> None:
        self._provider = provider
        self._case_id = case_id
        self._seen: set[str] = set()

    def invoke(self, request: ModelRequest) -> ModelResponse:
        if request.trace_id not in self._seen:
            self._seen.add(request.trace_id)
            self._provider.register(request.trace_id, ScriptContext(case_id=self._case_id))
        return self._provider.invoke(request)


def default_payload(mode: str, *, now: datetime | None = None, symbol: str = "BTC") -> dict[str, Any]:
    """A passive-event or active-refresh request with fresh, timestamped evidence."""

    current = now or datetime.now(timezone.utc)

    def at(seconds_ago: int) -> str:
        return (current - timedelta(seconds=seconds_ago)).isoformat().replace("+00:00", "Z")

    return {
        "tenant_id": "default",
        "user_query": f"Assess {symbol}: decide long, short or no_trade from the supplied evidence only.",
        "event_tape": [],
        "trigger_reason": TRIGGER_REASONS[mode],
        "trigger_event": {
            "event_type": "etf_flow", "item_id": "evt-etf-1", "source": "reuters",
            "title": "Spot bitcoin ETF inflows hit a record", "observed_at": at(180),
        } if mode == "passive_event" else None,
        "recent_events": [{
            "evidence_id": "e1", "source": "newswire", "trust": "high", "observed_at": at(240),
            "text": "Spot bitcoin ETF inflows reached a record 1.2 billion dollars, led by the largest issuers.",
        }],
        "trade_symbol_context": {
            "symbol": symbol, "mark_price": 100000.0, "atr_pct": 1.8, "funding_rate": 0.0001,
            "trend_1h": "up", "trend_4h": "up", "observed_at": at(60),
        },
        "active_symbol": symbol,
        "has_live_position": False,
    }


def _host_environment(workdir: Path, source: Mapping[str, str]) -> dict[str, str]:
    """Environment for the host bindings; generates staging key material when absent."""

    from deployment.host.confidence import ARTIFACT_ENV
    from deployment.host.keygen import write_key_pair
    from deployment.host.make_confidence_artifact import DEFAULT_PARAMETERS, build_artifact, load_parameters, write_artifact
    from deployment.host.signers import FileKeyReceiptSigner
    from market_agent.workflow_execution_backend import TRUSTED_KEYS_ENV

    env = dict(source)
    if not env.get("MARKET_AGENT_HARNESS_EVENT_STORE_PATH") and str(
            env.get("MARKET_AGENT_HARNESS_EVENT_STORE_BACKEND", "") or "sqlite").strip().lower() == "sqlite":
        # The offline rehearsal keeps its event store in the scratch workdir:
        # the explicit single-host SQLite override (REL-04 refuses SQLite in
        # strict mode otherwise).
        env["MARKET_AGENT_HARNESS_EVENT_STORE_PATH"] = str(workdir / "harness_events.sqlite3")
        env.setdefault("MARKET_AGENT_HARNESS_ALLOW_SQLITE_IN_STRICT", "true")
    if not env.get(SIGNING_KEY_FILE_ENV):
        key_id = "host-rsa-staging-run"
        key_path, trusted_path = write_key_pair(workdir / "keys", key_id)
        env[SIGNING_KEY_FILE_ENV] = str(key_path)
        env[SIGNING_KEY_ID_ENV] = key_id
        env[TRUSTED_KEYS_ENV] = str(trusted_path)
    if not env.get(ARTIFACT_ENV):
        signer = FileKeyReceiptSigner(env[SIGNING_KEY_FILE_ENV], env.get(SIGNING_KEY_ID_ENV, ""), env=env)
        document = build_artifact(load_parameters(DEFAULT_PARAMETERS), signer)
        env[ARTIFACT_ENV] = str(write_artifact(document, workdir / "confidence_artifact.json"))
    return env


def _scripted_application(workdir: Path, model_client: Any) -> Any:
    from market_agent.backend.settings import BackendSettings
    from market_agent.local_knowledge_base import LocalKnowledgeBase
    from market_agent.workflow_agent_contracts import ModelTier
    from market_agent.workflow_agent_driver import AgentDriver
    from market_agent.workflow_agents.common import output_schemas
    from market_agent.workflow_audit import AuditStore, AuditWriter
    from market_agent.workflow_circuit_breaker import CircuitBreaker
    from market_agent.workflow_fallback import FallbackPolicy
    from market_agent.workflow_informational_agent import informational_output_schema
    from market_agent.workflow_production_application import ProductionDependencies, ProductionWorkflowApplication
    from market_agent.workflow_prompt_config import default_prompt_manager
    from market_agent.workflow_reflection_agent import reflection_output_schema
    from market_agent.workflow_retry_policy import RetryPolicy

    repository_root = Path(__file__).resolve().parents[2]
    settings = BackendSettings(
        environment="test",
        prompt_registry_path=workdir / "workflow_prompt_releases.sqlite3",
        audit_database_path=workdir / "workflow_audit.sqlite3",
    )
    prompt_manager = default_prompt_manager(registry_path=settings.prompt_registry_path, git_root=repository_root)
    audit_writer = AuditWriter(AuditStore(settings.audit_database_path))
    schemas = (*output_schemas(), reflection_output_schema(), informational_output_schema())
    knowledge_base = LocalKnowledgeBase()

    class _NoWaitClock:
        @staticmethod
        def now() -> float:
            return time.time()

        @staticmethod
        def sleep(_seconds: float) -> None:
            return None

    def driver_factory(tenant_id: str, observer: Callable[..., object], *,
                       cancellation_check: Callable[[], bool] = lambda: False) -> AgentDriver:
        del tenant_id, cancellation_check
        return AgentDriver(
            model_client=model_client, audit_observer=audit_writer, clock=_NoWaitClock(),
            random=random.Random(0),  # noqa: S311 - retry jitter only
            prompt_releases=prompt_manager, output_schemas=schemas,
            retry_policy=RetryPolicy(base_delay=0.0, max_delay=0.0, max_attempts=3),
            circuit_breaker=CircuitBreaker(failure_threshold=3, cooldown=30.0),
            fallback_policy=FallbackPolicy((ModelTier.SOL, ModelTier.TERRA, ModelTier.LUNA),
                                           knowledge_base=knowledge_base),
            model_costs={ModelTier.SOL: 0.10, ModelTier.TERRA: 0.05, ModelTier.LUNA: 0.01},
            attempt_observer=observer,
        )

    dependencies = ProductionDependencies(
        settings=settings, driver_factory=driver_factory, audit_writer=audit_writer,
        memory_repository=None, embedding_client=None, completion_hook=lambda *_args: None,
        prompt_release_manager=prompt_manager, local_knowledge_base=knowledge_base,
    )
    return ProductionWorkflowApplication(lambda: dependencies)


def run_staging(
    *,
    mode: str,
    script: str | Path,
    case_id: str | None = None,
    payload: Mapping[str, Any] | None = None,
    workdir: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    timeout_seconds: float = 120.0,
    quiet: bool = True,
) -> dict[str, Any]:
    """Build the governed app with the reference host and run one workflow; return a summary."""

    from fastapi.testclient import TestClient

    from market_agent.backend.api import create_app
    from market_agent.backend.container import BackendContainer
    from market_agent.backend.settings import BackendSettings
    from market_agent.workflow_execution_backend import verify_committed_transition_receipt
    from market_agent.workflow_harness_application import HarnessWorkflowApplication

    from deployment.host.bindings import create_bindings

    if mode not in TRIGGER_REASONS:
        raise ValueError(f"mode must be one of {sorted(TRIGGER_REASONS)}")
    root = Path(workdir) if workdir is not None else Path(tempfile.mkdtemp(prefix="harness-staging-"))
    root.mkdir(parents=True, exist_ok=True)
    env = _host_environment(root, os.environ if environ is None else environ)
    bindings = create_bindings(env=env)

    book = ScriptBook.from_file(script)
    chosen = case_id or (sorted(book.cases)[0] if len(book.cases) == 1 else None)
    if chosen is None:
        raise ValueError("the script defines several cases; pass --case")
    application = _scripted_application(root, _CaseProvider(ScriptedModelProvider(book), chosen))
    harness_application = HarnessWorkflowApplication(
        kernel=bindings.kernel,
        run_workflow=lambda request: application.run_workflow(request),
        run_observed_workflow=lambda request, sink: application.execute_workflow(request, checkpoint_sink=sink),
        completion_candidate_factory=bindings.completion_candidate_factory,
        accepted_result_committer=application.commit_accepted_result,
    )
    settings = BackendSettings(
        environment="test",
        api_token=API_TOKEN,
        database_path=root / "backend.sqlite3",
        prompt_registry_path=root / "prompt_releases.sqlite3",
        audit_database_path=root / "audit.sqlite3",
        memory_database_path=root / "memory.sqlite3",
        task_workers=1,
        task_max_attempts=1,
        harness_host_factory="deployment.host:create_bindings",
    )
    container = BackendContainer.create(
        settings,
        harness_kernel=bindings.kernel,
        harness_application=harness_application,
        harness_completion_candidate_factory=bindings.completion_candidate_factory,
        admin_capability_verifier=bindings.admin_capability_verifier,
    )
    package_logger = logging.getLogger("market_agent")
    previous_level = package_logger.level
    if quiet:
        # Structured per-request trace logs are noise for a one-run smoke check.
        package_logger.setLevel(logging.WARNING)
    try:
        client = TestClient(create_app(container))
        headers = {"Authorization": f"Bearer {API_TOKEN}"}
        body = {"payload": dict(payload or default_payload(mode)), "idempotency_key": f"staging-{chosen}"}
        accepted = client.post("/v1/workflows", json=body, headers=headers)
        if accepted.status_code != 202:
            raise RuntimeError(f"workflow submission failed: {accepted.status_code} {accepted.text}")
        run_id = accepted.json()["run_id"]
        deadline = time.monotonic() + timeout_seconds
        status: dict[str, Any] = {}
        while time.monotonic() < deadline:
            status = client.get(f"/v1/workflows/{run_id}", headers=headers).json()
            if status.get("state") in TERMINAL_STATES and status.get("dispatcher_status") in {
                "succeeded", "failed", "dead_lettered", "cancelled",
            }:
                break
            time.sleep(0.05)
        events = client.get(f"/v1/workflows/{run_id}/events", params={"limit": 500}, headers=headers).json()
        result = status.get("result") or {}
        receipt_verified = None
        if status.get("state") == "succeeded":
            receipt_verified = verify_committed_transition_receipt(bindings.kernel.terminal_receipt(run_id))
        reasons = [
            item["payload"].get("reason_code") for item in events.get("items", [])
            if item.get("event_type") == "transition_committed"
        ]
        factory = bindings.completion_candidate_factory
        return {
            "mode": mode,
            "case": chosen,
            "run_id": run_id,
            "state": status.get("state"),
            "dispatcher_status": status.get("dispatcher_status"),
            "terminal_mode": result.get("terminal_mode"),
            "final_action": result.get("final_action"),
            "playbook": result.get("playbook_payload"),
            "transition_reasons": reasons,
            "completion_candidate_rejection": getattr(factory, "last_rejection", None),
            "terminal_receipt_verified": receipt_verified,
            "workdir": str(root),
        }
    finally:
        package_logger.setLevel(previous_level)
        container.shutdown()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mode", choices=sorted(TRIGGER_REASONS), required=True)
    parser.add_argument("--script", required=True, help="scripted-responses-v1 file")
    parser.add_argument("--case", help="script case ID (default: the only case)")
    parser.add_argument("--request", help="JSON workflow payload (default: a fresh built-in request)")
    parser.add_argument("--workdir", help="work directory (default: a new temporary directory)")
    parser.add_argument("--expect", choices=("succeeded", "degraded"), help="required terminal state")
    args = parser.parse_args(argv)
    payload = json.loads(Path(args.request).read_text(encoding="utf-8")) if args.request else None
    summary = run_staging(mode=args.mode, script=args.script, case_id=args.case, payload=payload,
                          workdir=args.workdir)
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    if summary["state"] not in {"succeeded", "degraded"}:
        return 1
    if args.expect and summary["state"] != args.expect:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
