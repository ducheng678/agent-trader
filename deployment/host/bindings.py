"""Reference Harness host factory: ``MARKET_AGENT_HARNESS_HOST_FACTORY=deployment.host:create_bindings``.

Environment (all optional except where noted):

``MARKET_AGENT_HARNESS_TRUSTED_KEYS``
    ``harness-trusted-keys-v1`` file of public keys trusted besides the
    compiled default (execution receipts and calibrator artifacts).
``MARKET_AGENT_HARNESS_SIGNER``
    ``file`` (default) or ``kms``; ``kms`` requires the production factory to
    pass ``signer=KmsReceiptSigner(...)``.
``MARKET_AGENT_HARNESS_SIGNING_KEY_FILE`` / ``MARKET_AGENT_HARNESS_SIGNING_KEY_ID``
    owner-only RSA private key PEM and its key ID (file signer; required
    unless ``signer=`` is passed).
``MARKET_AGENT_HARNESS_CONFIDENCE_ARTIFACT``
    signed calibrator artifact (``make_confidence_artifact``). Without it no
    completion-candidate factory is bound and every run fails closed to
    no-trade; a configured artifact that does not verify stops startup. A
    signed ``outcomes`` artifact below the host-side calibration floors
    (``deployment.host.confidence``) is refused and the reference artifact is
    used instead.
``MARKET_AGENT_CONFIDENCE_MIN_SAMPLES``
    non-strict environments only: a lower host sample floor for outcome
    calibration (default and strict: 200).
``MARKET_AGENT_HARNESS_EVENT_STORE_PATH``
    SQLite Harness event store (default ``runtime/harness_events.sqlite3``).
"""

from __future__ import annotations

from datetime import datetime, timezone
import logging
import os
import time
from typing import Callable, Mapping
import uuid

from market_agent.backend.governed_bootstrap import HarnessHostBindings
from market_agent.execution.key_custody import secret_from_environment
from market_agent.security.environment import is_strict
from market_agent.workflow_budget import WorkflowBudgetLedger
from market_agent.workflow_confidence_calibration import ConfidenceGate
from market_agent.workflow_contracts import WorkflowMode
from market_agent.workflow_execution_backend import (
    LangGraphExecutionBackend,
    install_trusted_keys_from_environment,
)
from market_agent.workflow_harness import HarnessKernel
from market_agent.workflow_harness_contracts import HarnessPlan
from market_agent.workflow_loop_guard import LoopGuard, SeverityPolicy
from market_agent.workflow_session import HarnessEventStore, harness_event_store_from_environment
from market_agent.workflow_state_machine import GlobalTaskStateMachine

from deployment.host import plans
from deployment.host.completion import CompletionCandidateFactory
from deployment.host.confidence import (
    ARTIFACT_ENV,
    ConfidenceArtifactError,
    ConfidenceGateBinder,
    load_confidence_artifact_or_reference,
)
from deployment.host.receipt_issuer import SignedReceiptIssuer
from deployment.host.signers import ReceiptSigner, check_signer_trusted, signer_from_environment

LOGGER = logging.getLogger(__name__)
EVENT_STORE_ENV = "MARKET_AGENT_HARNESS_EVENT_STORE_PATH"
DEFAULT_EVENT_STORE = "runtime/harness_events.sqlite3"


class SystemClock:
    def utc_now(self) -> datetime:
        return datetime.now(timezone.utc)

    def monotonic(self) -> float:
        return time.monotonic()


class RandomIdentifiers:
    def new(self, purpose: str) -> str:
        return f"{purpose}-{uuid.uuid4().hex}"


def _unbound_gate(_plan: HarnessPlan) -> ConfidenceGate:
    return ConfidenceGate()


def create_bindings(
    *,
    signer: ReceiptSigner | None = None,
    env: Mapping[str, str] | None = None,
    event_store: HarnessEventStore | None = None,
) -> HarnessHostBindings:
    """Build the reference host's kernel, completion factory and admin verifier."""

    source = os.environ if env is None else env
    install_trusted_keys_from_environment(source)
    resolved_signer = signer if signer is not None else signer_from_environment(source)
    check_signer_trusted(resolved_signer, source)

    store = event_store
    if store is None:
        # The configured backend (SQLite file or the shared Postgres store); never a silent fallback.
        store = harness_event_store_from_environment(source, default_path=DEFAULT_EVENT_STORE)

    completion_factory: CompletionCandidateFactory | None = None
    gate_factory: Callable[[HarnessPlan], ConfidenceGate] = _unbound_gate
    artifact_path = str(source.get("MARKET_AGENT_HARNESS_CONFIDENCE_ARTIFACT", "") or "").strip()
    if artifact_path:
        loaded = load_confidence_artifact_or_reference(
            artifact_path, policy_version=plans.POLICY_VERSION, signer=resolved_signer, env=source)
        binder = ConfidenceGateBinder(loaded, policy_version=plans.POLICY_VERSION)
        gate_factory = binder.gate_for
        completion_factory = CompletionCandidateFactory(binder=binder, event_store=store)
    elif is_strict(source):
        LOGGER.warning(
            "%s is not set: the governed workflow can only finish DEGRADED (no trade)", ARTIFACT_ENV
        )

    kernel = HarnessKernel(
        event_store=store,
        state_machine=GlobalTaskStateMachine(),
        plan_compiler=plans.plan_compiler(),
        pinned_versions=plans.pinned_versions(),
        loop_guard_factory=lambda: LoopGuard(
            severity_policy=SeverityPolicy(policy_version=plans.POLICY_VERSION)
        ),
        confidence_gate_factory=gate_factory,
        budget_factory=lambda mode: WorkflowBudgetLedger(WorkflowMode(mode)),
        execution_backend=LangGraphExecutionBackend(),
        receipt_issuer=SignedReceiptIssuer(store, resolved_signer),
        clock=SystemClock(),
        identifiers=RandomIdentifiers(),
    )
    admin_verifier = None
    secret = secret_from_environment(source, "MARKET_AGENT_ADMIN_CAPABILITY_SECRET",
                                     "MARKET_AGENT_ADMIN_CAPABILITY_SECRET_FILE")
    if secret:
        from market_agent.workflow_capabilities import SignedCapabilityVerifier

        admin_verifier = SignedCapabilityVerifier(secret)
    return HarnessHostBindings(
        kernel=kernel,
        completion_candidate_factory=completion_factory,
        admin_capability_verifier=admin_verifier,
    )


__all__ = ["ConfidenceArtifactError", "create_bindings"]
