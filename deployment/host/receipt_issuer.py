"""Event-store-backed receipt issuer that signs with a pluggable signer."""

from __future__ import annotations

from market_agent.workflow_execution_backend import (
    CommittedExecutionSnapshot,
    CommittedTransitionReceipt,
    IssuerTrustDescriptor,
    canonical_authority_signing_bytes,
    canonical_plan_digest,
    canonical_transition_digest,
    canonical_view_digest,
    receipt_verification_public_keys,
    trusted_issuer_descriptor,
)
from market_agent.workflow_harness_contracts import HarnessPlan, HarnessTransition
from market_agent.workflow_session import HarnessEventStore, fold_events

from deployment.host.signers import ReceiptSigner

_UNSIGNED = "0" * 512


class SignedReceiptIssuer:
    """``ExecutionCommitReceiptIssuer`` for the reference host.

    Snapshots are folded from the authoritative event store, never from a
    caller-supplied view, and signed over
    :func:`canonical_authority_signing_bytes`. The issuer owns no other
    authority: it cannot append events or choose transitions.
    """

    def __init__(self, store: HarnessEventStore, signer: ReceiptSigner) -> None:
        self._store = store
        self._signer = signer

    def ready(self) -> bool:
        try:
            return receipt_verification_public_keys().get(self._signer.key_id) == self._signer.public_key()
        except Exception:
            return False

    def trust_descriptor(self) -> IssuerTrustDescriptor:
        return trusted_issuer_descriptor(self._signer.key_id)

    def _signature(self, value: CommittedExecutionSnapshot | CommittedTransitionReceipt) -> str:
        return self._signer.sign(canonical_authority_signing_bytes(value))

    def _snapshot(self, plan: HarnessPlan, sequence: int | None = None) -> CommittedExecutionSnapshot:
        events = self._store.load(plan.run_id)
        if sequence is not None:
            events = events[:sequence]
        view = fold_events(events)
        if view.last_event_hash is None:
            raise ValueError("cannot sign a snapshot of a run with no committed events")
        snapshot = CommittedExecutionSnapshot(
            run_id=plan.run_id,
            trace_id=plan.trace_id,
            plan_id=plan.plan_id,
            plan_digest=canonical_plan_digest(plan),
            plan_revision=plan.revision,
            sequence=view.sequence,
            state_revision=view.state_revision,
            view_digest=canonical_view_digest(view),
            event_head_hash=view.last_event_hash,
            folded_view=view,
            trust_key_id=self._signer.key_id,
            signature=_UNSIGNED,
        )
        return CommittedExecutionSnapshot.model_validate(
            snapshot.model_copy(update={"signature": self._signature(snapshot)}).model_dump(mode="python")
        )

    def issue_snapshot(self, plan: HarnessPlan) -> CommittedExecutionSnapshot:
        return self._snapshot(plan)

    def issue_transition_receipt(
        self, plan: HarnessPlan, transition: HarnessTransition, *, pre_sequence: int
    ) -> CommittedTransitionReceipt:
        receipt = CommittedTransitionReceipt(
            pre=self._snapshot(plan, pre_sequence),
            post=self._snapshot(plan),
            transition_digest=canonical_transition_digest(transition),
            trust_key_id=self._signer.key_id,
            signature=_UNSIGNED,
        )
        return CommittedTransitionReceipt.model_validate(
            receipt.model_copy(update={"signature": self._signature(receipt)}).model_dump(mode="python")
        )
