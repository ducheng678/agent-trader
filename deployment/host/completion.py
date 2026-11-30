"""Completion-candidate factory: independent re-check of a workflow's evidence.

The Harness application calls the factory with the immutable request, the
validated ``WorkflowResult`` and the current Harness view. The factory never
trusts the model's account of itself; it re-derives everything it signs off on
from host-owned inputs:

1. identity: the result, view and stored plan belong to this request, the view
   is RUNNING and its request digest is the request's canonical digest;
2. outcome: the result is a known-knowledge playbook (long/short) whose route
   passed the risk gate and assembly, never ``risk_rejected``/``safe_unknown``,
   with no unresolved conflict codes;
3. guardian: if the route carries an Action Guardian verdict, it allowed (or
   sanitized) the intent;
4. evidence: every cited evidence ID exists in the request's screened context
   (rebuilt with the production context builder, including the Ingest
   Sentinel), none is a withheld item, and each carries its own timestamp that
   is not later than the request time and not older than the freshness limit
   (``WORKFLOW_MAX_MARKET_DATA_AGE_SECONDS``, the risk gate's setting). The
   request time is the Harness run's creation time from the event store.
   Ages are measured at acceptance (the factory's clock), not at request
   time: a run accepted later than the freshness limit after its request
   (for example one resumed long after a crash) supports no playbook, and
   neither does evidence that is stale by the time it would be acted on. The
   AGT-02 market snapshot records (``market_agent.data``) are rebuilt from the
   request with the workflow's rules, so cited snapshot record IDs are checked
   the same way; a ``conflict`` snapshot supports no playbook. AGT-08
   knowledge chunks cited from the same point-in-time retrieval are accepted
   while their document is valid (``as_of`` not after the request,
   ``valid_until`` after acceptance) instead of the market freshness limit;
   the "no supporting document" record is never valid evidence, and a
   playbook citing only knowledge chunks is refused;
5. risk: the deterministic risk gate, re-run on the playbook with the
   market-data freshness at acceptance and the snapshot mark (entry within the
   mark/ATR band; an unknown mark fails closed), accepts it.

Only then does it build the ``ConfidenceObservation`` for the plan's progress
targets, bind its snapshot hashes into the run's trusted confidence policy and
return ``{"confidence_observation", "confidence_artifact"}``. Any failed check
makes :meth:`CompletionCandidateFactory.derive` return ``None``; the callable
then hands the kernel the empty candidate ``{}``, which its confidence gate
fails closed (DEGRADED, no trade).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
from hashlib import sha256
import json
import logging
import math
import time
from typing import Any

from market_agent.workflow_confidence_calibration import (
    AcceptedEvidenceRecord,
    ConfidenceFoldedState,
    ConfidenceObservation,
    ConfidenceTargetSnapshot,
    SourceRegistryRecord,
    confidence_snapshot_hashes,
)
from market_agent.workflow_contracts import (
    Action,
    KnowledgeStatus,
    TerminalMode,
    WorkflowRequest,
    WorkflowResult,
    canonical_workflow_request_digest,
)
from market_agent.workflow_harness_contracts import HarnessPlan, HarnessSessionView, RunState
from market_agent.workflow_production_application import (
    _entry_mark_atr_multiple,
    _entry_mark_min_fraction,
    _market_price_conflict_bps,
    _max_market_data_age_seconds,
    _request_context_records,
    request_context_snapshot,
    snapshot_anchors,
)
from market_agent.knowledge.context import NO_SUPPORT_SOURCE as KNOWLEDGE_NO_SUPPORT_SOURCE
from market_agent.knowledge.context import knowledge_chunks_for
from market_agent.workflow_risk_gate import RiskPolicy, evaluate_risk, measure_market_data_freshness
from market_agent.evaluation.calibration import decision_features
from market_agent.workflow_session import HarnessEventStore

from deployment.host import plans
from deployment.host.confidence import ConfidenceGateBinder

LOGGER = logging.getLogger(__name__)
ALLOWING_GUARDIAN_ACTIONS = frozenset({"allow", "sanitize"})
REQUIRED_ROUTE = ("coordinated_graph", "risk", "assemble")
REJECTING_ROUTE = frozenset({"risk_rejected", "safe_unknown", "no_trade"})
# A request stamped later than acceptance by more than this is invalid.
MAX_REQUEST_FUTURE_SKEW_SECONDS = 60.0


class CandidateRejected(Exception):
    """One independent check failed; the reason is a short code."""


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise CandidateRejected(reason)


def _digest(value: object) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


class CompletionCandidateFactory:
    def __init__(
        self,
        *,
        binder: ConfidenceGateBinder,
        event_store: HarnessEventStore,
        max_age_seconds: float | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._binder = binder
        self._store = event_store
        self._max_age = _max_market_data_age_seconds() if max_age_seconds is None else float(max_age_seconds)
        self._conflict_bps = _market_price_conflict_bps()
        self._entry_min_fraction = _entry_mark_min_fraction()
        self._entry_atr_multiple = _entry_mark_atr_multiple()
        self._clock = clock
        self.last_rejection: str | None = None

    def __call__(
        self, request: WorkflowRequest, result: WorkflowResult, view: HarnessSessionView
    ) -> dict[str, object]:
        return self.derive(request, result, view) or {}

    def derive(
        self, request: WorkflowRequest, result: WorkflowResult, view: HarnessSessionView
    ) -> dict[str, object] | None:
        try:
            candidate = self._derive(request, result, view)
        except CandidateRejected as rejection:
            self.last_rejection = str(rejection)
            LOGGER.info("completion candidate withheld for %s: %s", request.workflow_id, rejection)
            return None
        except Exception as error:  # any unexpected failure is a rejection, never a success
            self.last_rejection = f"error:{type(error).__name__}"
            LOGGER.warning("completion candidate check failed for %s: %s", request.workflow_id, type(error).__name__)
            return None
        self.last_rejection = None
        return candidate

    # -- checks ------------------------------------------------------------

    def _stored_run(self, request: WorkflowRequest) -> tuple[HarnessPlan, datetime]:
        events = self._store.load(request.workflow_id)
        _require(bool(events), "run_unknown")
        created = events[0]
        plan_json = created.payload.get("plan_json")
        _require(isinstance(plan_json, str), "plan_missing")
        plan = HarnessPlan.model_validate_json(str(plan_json))
        _require(plan.run_id == request.workflow_id and plan.trace_id == request.trace_id, "plan_identity")
        _require(not plan.allows_side_effects, "plan_side_effects")
        occurred = created.occurred_at
        _require(occurred.tzinfo is not None, "request_time_naive")
        return plan, occurred.astimezone(timezone.utc)

    def _derive(
        self, request: WorkflowRequest, result: WorkflowResult, view: HarnessSessionView
    ) -> dict[str, object]:
        request = WorkflowRequest.model_validate(request)
        result = WorkflowResult.model_validate(result)
        view = HarnessSessionView.model_validate(view)
        # 1. identity
        _require((result.workflow_id, result.trace_id) == (request.workflow_id, request.trace_id), "result_identity")
        _require((view.run_id, view.trace_id) == (request.workflow_id, request.trace_id), "view_identity")
        _require(view.run_state is RunState.RUNNING, "run_not_running")
        _require(view.request_digest == canonical_workflow_request_digest(request), "request_digest")
        _require(view.last_event_hash is not None, "event_head_missing")
        plan, request_time = self._stored_run(request)

        # 2. outcome
        decision = result.playbook_payload
        _require(result.terminal_mode is TerminalMode.PLAYBOOK and decision is not None, "not_a_playbook")
        assert decision is not None
        _require(result.knowledge_status is KnowledgeStatus.KNOWN, "knowledge_not_known")
        _require(result.final_action in {Action.LONG, Action.SHORT}, "no_trade_result")
        _require(decision.action is result.final_action, "action_mismatch")
        _require(not decision.conflict_codes, "unresolved_conflicts")
        route = tuple(result.route_history)
        _require(all(step in route for step in REQUIRED_ROUTE), "route_incomplete")
        _require(not REJECTING_ROUTE.intersection(route), "route_rejected")

        # 3. guardian
        guardian_actions = [
            step.removeprefix("guardian_") for step in route
            if step.startswith("guardian_") and ":" not in step
        ]
        _require(all(action in ALLOWING_GUARDIAN_ACTIONS for action in guardian_actions), "guardian_blocked")

        # 4. evidence
        cited = tuple(result.evidence_references)
        _require(bool(cited), "no_evidence_cited")
        request_epoch = request_time.timestamp()
        accepted_epoch = float(self._clock())
        _require(math.isfinite(accepted_epoch), "acceptance_clock_invalid")
        run_age = accepted_epoch - request_epoch
        _require(run_age >= -MAX_REQUEST_FUTURE_SKEW_SECONDS, "request_after_acceptance")
        _require(run_age <= self._max_age, "run_too_old_at_acceptance")
        accepted_time = datetime.fromtimestamp(max(accepted_epoch, request_epoch), timezone.utc)
        # The AGT-02 market snapshot is rebuilt from the request with the
        # workflow's own rules, so its records (``trade-symbol-context``,
        # ``-2``..., ``-sources``) are part of the screened context. A
        # conflicted snapshot (two price sources disagree) supports no trade.
        snapshot = request_context_snapshot(
            request, reference_epoch=request_epoch, max_age_seconds=self._max_age,
            conflict_bps=self._conflict_bps,
        )
        _require(snapshot is None or snapshot.status != "conflict", "market_snapshot_conflict")
        records = {record.claim.source_id: record
                   for record in _request_context_records(request, request_epoch, snapshot)}
        # AGT-08: knowledge chunks are reference documents, not market data.
        # They are accepted when the same retrieval cites them for this
        # request and they are valid at acceptance (as_of <= request time,
        # valid_until after acceptance); market freshness does not apply. A
        # playbook still needs at least one cited non-knowledge record.
        knowledge = knowledge_chunks_for(request, datetime.fromtimestamp(request_epoch, timezone.utc))
        cited_records = []
        for evidence_id in cited:
            record = records.get(evidence_id)
            _require(record is not None, "evidence_not_in_context")
            assert record is not None
            _require(not evidence_id.endswith("-withheld"), "evidence_withheld")
            _require(evidence_id != KNOWLEDGE_NO_SUPPORT_SOURCE, "evidence_not_supported")
            _require(record.uncertainty is None, "evidence_timestamp_missing")
            observed = record.claim.observed_at.astimezone(timezone.utc)
            _require(observed <= request_time, "evidence_after_request")
            chunk = knowledge.get(evidence_id)
            if chunk is not None:
                _require(chunk.as_of == observed and chunk.valid_at(accepted_time), "knowledge_not_valid")
            else:
                _require((accepted_time - observed).total_seconds() <= self._max_age, "evidence_stale")
            cited_records.append(record)
        _require(any(record.claim.source_id not in knowledge for record in cited_records),
                 "only_knowledge_cited")

        # 5. risk, re-run deterministically on host-owned inputs
        mark_price, atr_pct = snapshot_anchors(snapshot)
        risk = evaluate_risk(decision, technical=None, policy=RiskPolicy(
            require_technical_confirmation=False,
            market_snapshot_status=snapshot.status if snapshot is not None else None,
            market_data=measure_market_data_freshness(
                request.trade_symbol_context, request_epoch=max(accepted_epoch, request_epoch),
                max_age_seconds=self._max_age,
            ),
            mark_price=mark_price,
            atr_pct=atr_pct,
            require_mark_price=True,
            entry_mark_min_fraction=self._entry_min_fraction,
            entry_mark_atr_multiple=self._entry_atr_multiple,
        ))
        _require(risk.accepted and risk.knowledge_status is KnowledgeStatus.KNOWN, "risk_rejected")

        observation = self._observation(plan, view, request, cited_records)
        accepted_hash, provenance_hash = confidence_snapshot_hashes(observation)
        # EVAL-10: the raw confidence and decision-time features an
        # ``outcomes`` artifact's calibrator scores (the same features the
        # shadow worker records for future fits).
        features = decision_features(
            trigger_event=request.trigger_event, evidence_references=cited,
            trade_symbol_context=request.trade_symbol_context, route_history=route,
            snapshot_status=None if snapshot is None else str(snapshot.status),
        )
        self._binder.bind(plan.run_id, accepted_hash, provenance_hash,
                          raw_confidence=float(decision.decision_confidence), features=features)
        return {"confidence_observation": observation, "confidence_artifact": self._binder.artifact}

    def _observation(self, plan: HarnessPlan, view: HarnessSessionView, request: WorkflowRequest,
                     cited_records: list[Any]) -> ConfidenceObservation:
        targets = plan.work_items[0].progress_targets
        event_head = view.last_event_hash
        _require(event_head is not None, "event_head_missing")
        assert event_head is not None
        evidence_material = sorted(
            (record.record_id, record.claim.source_id, record.claim.observed_at.isoformat(),
             sha256(record.claim.value.encode("utf-8")).hexdigest())
            for record in cited_records
        )
        request_digest = canonical_workflow_request_digest(request)
        provenance = _digest({"request": request_digest, "evidence": evidence_material})
        sources = tuple(source_id for source_id, _weight in targets.required_source_coverage_weights)
        _require(sources == (plans.EVIDENCE_SOURCE,), "source_targets")
        _require(targets.required_evidence_slot_ids == (plans.EVIDENCE_SLOT,), "slot_targets")
        values: dict[str, Any] = {
            "applicability_domain": self._binder.domain_for(plan),
            "targets": ConfidenceTargetSnapshot(
                required_dependency_ids=targets.required_dependency_ids,
                required_output_field_paths=targets.required_output_field_paths,
                required_evidence_slot_ids=targets.required_evidence_slot_ids,
                required_source_ids=sources,
                known_conflict_slot_ids=targets.known_conflict_slot_ids,
                risk_invariant_ids=targets.risk_invariant_ids,
            ),
            "accepted_evidence": (
                AcceptedEvidenceRecord(
                    evidence_id="cited-" + provenance[:40],
                    source_id=plans.EVIDENCE_SOURCE,
                    required_slot_id=plans.EVIDENCE_SLOT,
                    provenance_hash=provenance,
                    accepted_by_host=True,
                ),
            ),
            # The decision carries no conflict codes (checked above) and the
            # templates declare no known conflict slots.
            "conflicts": (),
            "source_registry": (
                SourceRegistryRecord(
                    source_id=plans.EVIDENCE_SOURCE,
                    registry_hash=_digest({"registry": plan.pinned_versions.source_registry_version}),
                    enabled=True,
                ),
            ),
            "folded_state": ConfidenceFoldedState(
                completed_dependency_ids=targets.required_dependency_ids,
                valid_output_field_paths=(plans.OUTPUT_FIELD,),
                satisfied_risk_invariant_ids=plans.RISK_INVARIANTS,
                event_fold_hash=event_head,
            ),
            "accepted_record_snapshot_hash": "0" * 64,
            "provenance_snapshot_hash": "0" * 64,
        }
        raw = ConfidenceObservation.model_construct(**values)
        accepted, provenance_snapshot = confidence_snapshot_hashes(raw)
        values.update(accepted_record_snapshot_hash=accepted, provenance_snapshot_hash=provenance_snapshot)
        return ConfidenceObservation(**values)
