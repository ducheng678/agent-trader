"""Signed confidence-calibrator artifact and per-run confidence gates.

Artifact file (``harness-confidence-artifact-v1``, produced by
``python -m deployment.host.make_confidence_artifact``)::

    {"schema_version": "harness-confidence-artifact-v1",
     "calibration_basis": "uncalibrated-reference",
     "parameters": {... the parameter file, verbatim ...},
     "artifact": {... ConfidenceCalibratorArtifact ...},
     "detached_signature": "<512 hex: RSA-2048 PKCS#1 v1.5/SHA-256 over artifact_payload>"}

Binding rules checked by :func:`load_confidence_artifact`:

* ``artifact.dataset_hash`` is the hash of ``{"calibration_basis", "parameters"}``,
  so the basis and every parameter are covered by the signature;
* ``artifact.signature`` commits to ``detached_signature``, which verifies with
  the trusted key ``artifact.key_id``
  (:class:`market_agent.workflow_confidence_calibration.TrustedKeyArtifactVerifier`,
  same trust roots as execution receipts);
* ``artifact.policy_hash`` is ``sha256(policy_version)`` of the host pins;
* the artifact is not expired.

The reference parameters are explicitly **uncalibrated**
(``calibration_basis: "uncalibrated-reference"``): coefficients that sum to
the existing success threshold, so a run succeeds only when every hard gate
and every required evidence, source and risk target is met, and fails closed
otherwise.

Gate decision: with ``uncalibrated-reference`` the kernel score is compared
with the fixed SUCCESS/RECOVERY thresholds. With ``outcomes`` the gate uses
the calibrated P(outcome positive) of the run (raw decision confidence plus
the decision-time features the completion-candidate factory binds) against
the artifact's signed ``calibration.thresholds``.

Outcome-calibrated artifacts (EVAL-10, ``calibration_basis: "outcomes"``,
built by :mod:`market_agent.evaluation.calibration`) carry the same kernel
coefficients plus a ``calibration`` section in the signed parameters: the
fitted calibrator (raw confidence and decision-time features to
P(outcome positive)), the data window, sample count, holdout Brier and ECE.
:func:`validate_outcome_calibration` applies **host-side floors** and never
trusts the artifact's self-declared minimum or thresholds: at least
:data:`HOST_MIN_SAMPLES` (200) samples, and a declared ``min_samples`` no
lower than that (a lower floor only through ``MARKET_AGENT_CONFIDENCE_MIN_SAMPLES``
in a non-strict environment, never below :data:`HOST_MIN_SAMPLES_ABSOLUTE`); a
success threshold of at least :data:`HOST_MIN_SUCCESS_THRESHOLD` (0.5) with
``recovery <= success``; and a holdout Brier strictly better than the
uncalibrated reference Brier recorded in the artifact. It runs when the
artifact is made and when the host loads it. A signed ``outcomes`` artifact
that fails a floor raises :class:`ConfidenceCalibrationRefused`, and
:func:`load_confidence_artifact_or_reference` then falls back to the
reference artifact built from the committed ``confidence_parameters.json``
(signed by the host's own trusted signer), so the gate keeps the fixed
reference thresholds rather than the artifact's.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
from threading import Lock
import time
from typing import Any, Callable, Mapping

from market_agent.workflow_confidence_calibration import (
    ConfidenceCalibratorArtifact,
    ConfidenceFeatureSpec,
    ConfidenceGate,
    ConfidenceObservation,
    HardGateSnapshot,
    TrustedConfidencePolicy,
    TrustedKeyArtifactVerifier,
    TrustedRequestContext,
    artifact_payload,
)
from market_agent.workflow_harness_contracts import HarnessPlan, RiskClass

ARTIFACT_SCHEMA_VERSION = "harness-confidence-artifact-v1"
PARAMETERS_SCHEMA_VERSION = "harness-confidence-parameters-v1"
UNCALIBRATED_BASIS = "uncalibrated-reference"
OUTCOMES_BASIS = "outcomes"
CALIBRATION_BASES = frozenset({UNCALIBRATED_BASIS, OUTCOMES_BASIS})
OUTCOME_CALIBRATION_SCHEMA = "confidence-calibration-v1"
OUTCOME_CALIBRATION_METHODS = frozenset({"logistic", "isotonic"})
ARTIFACT_ENV = "MARKET_AGENT_HARNESS_CONFIDENCE_ARTIFACT"
DOMAIN_BY_MODE = {"passive": "passive-event", "active": "active-refresh"}
# Host-side floors for an ``outcomes`` artifact (never the artifact's own claims).
HOST_MIN_SAMPLES = 200
HOST_MIN_SAMPLES_ABSOLUTE = 20
HOST_MIN_SUCCESS_THRESHOLD = Decimal("0.5")
MIN_SAMPLES_OVERRIDE_ENV = "MARKET_AGENT_CONFIDENCE_MIN_SAMPLES"
LOGGER = logging.getLogger(__name__)


class ConfidenceArtifactError(ValueError):
    """The calibrator artifact is missing, malformed, untrusted or expired."""


class ConfidenceCalibrationRefused(ConfidenceArtifactError):
    """A signed ``outcomes`` artifact fails a host-side calibration floor."""


def host_min_samples(env: Mapping[str, str] | None = None) -> int:
    """The host's sample floor: 200, or a lower explicit override in a non-strict environment."""

    from market_agent.security.environment import is_strict

    source = os.environ if env is None else env
    raw = str(source.get("MARKET_AGENT_CONFIDENCE_MIN_SAMPLES", "") or "").strip()
    if not raw:
        return HOST_MIN_SAMPLES
    if is_strict(source):
        raise ValueError(f"{MIN_SAMPLES_OVERRIDE_ENV} is not allowed in a strict environment")
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{MIN_SAMPLES_OVERRIDE_ENV} must be an integer") from error
    if value < HOST_MIN_SAMPLES_ABSOLUTE:
        raise ValueError(f"{MIN_SAMPLES_OVERRIDE_ENV} must be at least {HOST_MIN_SAMPLES_ABSOLUTE}")
    return value


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def policy_hash(policy_version: str) -> str:
    return sha256(policy_version.encode("utf-8")).hexdigest()


def observation_schema_hash() -> str:
    return sha256(canonical(ConfidenceObservation.model_json_schema())).hexdigest()


def dataset_hash(calibration_basis: str, parameters: Mapping[str, Any]) -> str:
    return sha256(canonical({"calibration_basis": calibration_basis, "parameters": dict(parameters)})).hexdigest()


def artifact_content_hash(values: Mapping[str, Any]) -> str:
    """Content hash of the artifact fields other than ``artifact_hash`` and ``signature``."""
    body = {key: value for key, value in values.items() if key not in {"artifact_hash", "signature"}}
    return sha256(canonical(body)).hexdigest()


def validate_outcome_calibration(parameters: Mapping[str, Any], *, env: Mapping[str, str] | None = None) -> None:
    """Raise ``ValueError`` unless an ``outcomes`` parameter file carries a sound calibration section.

    The floors are the host's (:func:`host_min_samples`,
    :data:`HOST_MIN_SUCCESS_THRESHOLD`), not the artifact's declared ones.
    """

    block = parameters.get("calibration")
    if not isinstance(block, dict) or block.get("schema_version") != OUTCOME_CALIBRATION_SCHEMA:
        raise ValueError(f"an outcomes artifact needs a {OUTCOME_CALIBRATION_SCHEMA!r} calibration section")
    if block.get("method") not in OUTCOME_CALIBRATION_METHODS or not isinstance(block.get("model"), dict):
        raise ValueError("calibration method or model is missing")
    if block["model"].get("method") != block["method"]:
        raise ValueError("calibration model does not match its method")
    count, minimum = block.get("sample_count"), block.get("min_samples")
    if type(count) is not int or type(minimum) is not int or minimum < 1 or count < minimum:
        raise ValueError("calibration sample count is below its minimum")
    floor = host_min_samples(env)
    if minimum < floor or count < floor:
        raise ValueError(f"calibration sample count {count} (declared minimum {minimum}) is below the host "
                         f"floor of {floor}")
    window = block.get("data_window")
    if not isinstance(window, dict) or not window.get("start") or not window.get("end"):
        raise ValueError("calibration data window is missing")
    holdout = (block.get("metrics") or {}).get("holdout") or {}
    brier, reference = holdout.get("brier"), holdout.get("reference_brier")
    if not all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in
               (brier, reference, holdout.get("ece"))):
        raise ValueError("calibration holdout metrics are missing")
    if not brier < reference:
        raise ValueError("calibration holdout Brier does not beat the uncalibrated reference")
    success, recovery = outcome_thresholds(parameters)
    if success < HOST_MIN_SUCCESS_THRESHOLD:
        raise ValueError(f"calibration success threshold {success} is below the host floor "
                         f"{HOST_MIN_SUCCESS_THRESHOLD}")
    if recovery > success:  # also enforced by outcome_thresholds
        raise ValueError("calibration recovery threshold is above the success threshold")


def outcome_thresholds(parameters: Mapping[str, Any]) -> tuple[Decimal, Decimal]:
    """``(success, recovery)`` on the calibrated probability from an ``outcomes`` parameter file.

    Read from the signed ``calibration.thresholds`` (an artifact made before
    thresholds were signed uses the calibration module's defaults).
    """
    from market_agent.evaluation.calibration import DEFAULT_GATE_THRESHOLDS

    block = parameters.get("calibration") or {}
    raw = block.get("thresholds") if isinstance(block, dict) else None
    raw = DEFAULT_GATE_THRESHOLDS if raw is None else raw
    if not isinstance(raw, dict):
        raise ValueError("calibration thresholds must be an object")
    try:
        success = Decimal(str(raw["success"])).quantize(Decimal("0.0001"))
        recovery = Decimal(str(raw["recovery"])).quantize(Decimal("0.0001"))
    except Exception as error:
        raise ValueError("calibration thresholds must name decimal success and recovery") from error
    if not Decimal(0) <= recovery <= success <= Decimal(1):
        raise ValueError("calibration thresholds must satisfy 0 <= recovery <= success <= 1")
    return success, recovery


def artifact_from_json(value: object) -> ConfidenceCalibratorArtifact:
    """Rebuild the strict artifact model from its JSON form (decimals are strings)."""

    if not isinstance(value, dict) or not isinstance(value.get("feature_specs"), list):
        raise ConfidenceArtifactError("confidence artifact body is malformed")
    fields = dict(value)
    fields["applicability_domains"] = tuple(fields.get("applicability_domains") or ())
    fields["intercept"] = Decimal(str(fields.get("intercept")))
    fields["feature_specs"] = tuple(
        ConfidenceFeatureSpec(**{**spec, "coefficient": Decimal(str(spec.get("coefficient")))})
        for spec in fields["feature_specs"]
    )
    return ConfidenceCalibratorArtifact(**fields)


@dataclass(frozen=True)
class LoadedConfidenceArtifact:
    artifact: ConfidenceCalibratorArtifact
    verifier: TrustedKeyArtifactVerifier
    calibration_basis: str
    parameters: Mapping[str, Any]


def load_confidence_artifact(
    path: str | Path, *, policy_version: str, now: float | None = None, env: Mapping[str, str] | None = None
) -> LoadedConfidenceArtifact:
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ConfidenceArtifactError(f"confidence artifact is unreadable: {path}") from error
    return load_confidence_document(document, policy_version=policy_version, now=now, env=env)


def load_confidence_document(
    document: object, *, policy_version: str, now: float | None = None, env: Mapping[str, str] | None = None
) -> LoadedConfidenceArtifact:
    """Verify an already-parsed artifact document (see :func:`load_confidence_artifact`)."""

    if not isinstance(document, dict) or document.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ConfidenceArtifactError(f"confidence artifact must declare {ARTIFACT_SCHEMA_VERSION!r}")
    basis = document.get("calibration_basis")
    parameters = document.get("parameters")
    if basis not in CALIBRATION_BASES or not isinstance(parameters, dict):
        raise ConfidenceArtifactError("confidence artifact must declare a known calibration_basis and parameters")
    if parameters.get("calibration_basis") != basis:
        raise ConfidenceArtifactError("confidence artifact basis does not match its parameter file")
    try:
        artifact = artifact_from_json(document.get("artifact"))
        verifier = TrustedKeyArtifactVerifier(str(document.get("detached_signature", "")))
    except Exception as error:
        raise ConfidenceArtifactError("confidence artifact is malformed") from error
    values = artifact.model_dump(mode="json")
    if artifact.dataset_hash != dataset_hash(basis, parameters):
        raise ConfidenceArtifactError("confidence artifact dataset hash does not bind its parameters")
    if artifact.artifact_hash != artifact_content_hash(values):
        raise ConfidenceArtifactError("confidence artifact content hash is wrong")
    if artifact.policy_hash != policy_hash(policy_version):
        raise ConfidenceArtifactError("confidence artifact was issued for another policy version")
    if artifact.schema_hash != observation_schema_hash():
        raise ConfidenceArtifactError("confidence artifact was issued for another observation schema")
    if not verifier.verify(artifact.key_id, artifact_payload(artifact), artifact.signature):
        raise ConfidenceArtifactError("confidence artifact signature does not verify with a trusted key")
    current = time.time() if now is None else now
    if not artifact.issued_epoch <= current <= artifact.expires_epoch:
        raise ConfidenceArtifactError("confidence artifact is not yet valid or has expired")
    if basis == OUTCOMES_BASIS:
        # Host-side floors, checked once the artifact is proven authentic (a
        # tampered artifact is an integrity failure, never a fallback).
        try:
            validate_outcome_calibration(parameters, env=env)
        except ValueError as error:
            raise ConfidenceCalibrationRefused(
                f"confidence artifact calibration is not acceptable: {error}") from error
    return LoadedConfidenceArtifact(artifact, verifier, str(basis), parameters)


def load_confidence_artifact_or_reference(
    path: str | Path, *, policy_version: str, signer: Any, now: float | None = None,
    env: Mapping[str, str] | None = None, reference_parameters: str | Path | None = None,
) -> LoadedConfidenceArtifact:
    """Load ``path``; an ``outcomes`` artifact refused by a host floor falls back to the reference artifact.

    The reference is built from the committed reference parameter file
    (``uncalibrated-reference``: fixed thresholds, fails closed unless every
    hard gate and target is met) and signed by the host's own signer, which
    :func:`deployment.host.signers.check_signer_trusted` already accepted.
    Any other refusal (signature, tamper, expiry, policy) still raises.
    """

    try:
        return load_confidence_artifact(path, policy_version=policy_version, now=now, env=env)
    except ConfidenceCalibrationRefused as error:
        from deployment.host.make_confidence_artifact import DEFAULT_PARAMETERS, build_artifact, load_parameters

        parameters = load_parameters(reference_parameters or DEFAULT_PARAMETERS)
        if parameters.get("calibration_basis") != UNCALIBRATED_BASIS:
            raise ConfidenceArtifactError("the reference parameter file is not uncalibrated-reference") from error
        LOGGER.error("refusing confidence artifact %s (%s); falling back to the reference artifact", path, error)
        document = json.loads(json.dumps(build_artifact(parameters, signer, now=now)))
        return load_confidence_document(document, policy_version=policy_version, now=now, env=env)


class ConfidenceGateBinder:
    """Builds the kernel's per-plan ``ConfidenceGate`` from the signed artifact.

    The trusted policy pins the accepted-record and provenance snapshot hashes
    of the evidence the host itself collected. The completion-candidate factory
    calls :meth:`bind` after it independently re-checked a run's evidence; until
    then the gate's evidence and risk hard gates are closed, so any candidate
    fails closed to no-trade.
    """

    _UNBOUND = "unbound"

    def __init__(self, loaded: LoadedConfidenceArtifact, *, policy_version: str,
                 clock: Callable[[], float] = time.time, capacity: int = 4096) -> None:
        self._loaded = loaded
        self._policy_hash = policy_hash(policy_version)
        self._clock = clock
        self._capacity = capacity
        self._lock = Lock()
        self._bindings: OrderedDict[str, tuple[str, str]] = OrderedDict()
        # EVAL-10: per-run (raw confidence, decision-time features) bound with
        # the snapshot hashes, and the calibrator of an ``outcomes`` artifact.
        self._calibration_inputs: dict[str, tuple[float, Mapping[str, Any]]] = {}
        self._calibrator: Any = None
        self._thresholds: tuple[Decimal, Decimal] | None = None
        if loaded.calibration_basis == OUTCOMES_BASIS:
            from market_agent.evaluation.calibration import CalibratedConfidence

            self._calibrator = CalibratedConfidence.from_parameters(loaded.parameters)
            self._thresholds = outcome_thresholds(loaded.parameters)

    @property
    def calibration_basis(self) -> str:
        return self._loaded.calibration_basis

    @property
    def artifact(self) -> ConfidenceCalibratorArtifact:
        return self._loaded.artifact

    @staticmethod
    def domain_for(plan: HarnessPlan) -> str:
        return DOMAIN_BY_MODE[plan.mode.value]

    def bind(self, run_id: str, accepted_hash: str, provenance_hash: str, *,
             raw_confidence: float | None = None, features: Mapping[str, Any] | None = None) -> None:
        with self._lock:
            self._bindings[run_id] = (accepted_hash, provenance_hash)
            self._bindings.move_to_end(run_id)
            if raw_confidence is not None:
                self._calibration_inputs[run_id] = (float(raw_confidence), dict(features or {}))
            else:
                self._calibration_inputs.pop(run_id, None)
            while len(self._bindings) > self._capacity:
                evicted, _ = self._bindings.popitem(last=False)
                self._calibration_inputs.pop(evicted, None)

    def calibrated_probability(self, run_id: str) -> float | None:
        """The calibrated P(outcome positive) bound for ``run_id`` (``None`` without one)."""
        if self._calibrator is None:
            return None
        with self._lock:
            inputs = self._calibration_inputs.get(run_id)
        if inputs is None:
            return None
        raw, features = inputs
        return float(self._calibrator.probability_for(raw, features))

    def _outcome_score(self, run_id: str, _observation: Any) -> tuple[Decimal, Decimal, Decimal] | None:
        probability = self.calibrated_probability(run_id)
        if probability is None or self._thresholds is None or not 0.0 <= probability <= 1.0:
            return None
        success, recovery = self._thresholds
        return Decimal(f"{probability:.12f}"), success, recovery

    def gate_for(self, plan: HarnessPlan) -> ConfidenceGate:
        with self._lock:
            bound = self._bindings.get(plan.run_id)
        unbound = sha256(f"{self._UNBOUND}:{plan.run_id}".encode("utf-8")).hexdigest()
        accepted, provenance = bound or (unbound, unbound)
        artifact = self._loaded.artifact
        policy = TrustedConfidencePolicy(
            artifact_id=artifact.artifact_id,
            artifact_version=artifact.artifact_version,
            artifact_hash=artifact.artifact_hash,
            schema_hash=artifact.schema_hash,
            policy_hash=artifact.policy_hash,
            dataset_hash=artifact.dataset_hash,
            key_id=artifact.key_id,
            applicability_domain=self.domain_for(plan),
            accepted_record_snapshot_hash=accepted,
            provenance_snapshot_hash=provenance,
            issued_epoch=artifact.issued_epoch,
            expires_epoch=artifact.expires_epoch,
        )
        context = TrustedRequestContext(
            request_class="informational" if plan.risk_class is RiskClass.INFORMATIONAL else "trading",
            evaluation_epoch=int(self._clock()),
            recovery_used=False,
            hard_gates=HardGateSnapshot(
                # Permission, budget, loop and audit integrity are enforced by
                # the kernel itself; evidence and risk open only after the
                # host's independent re-check bound this run.
                permission=True,
                risk=bound is not None,
                budget=True,
                loop=True,
                evidence=bound is not None,
                audit_integrity=True,
                run_id=plan.run_id,
                trace_hash=sha256(plan.trace_id.encode("utf-8")).hexdigest(),
                plan_revision=plan.revision,
                policy_hash=self._policy_hash,
            ),
        )
        return ConfidenceGate(
            trusted_policy=policy,
            signature_verifier=self._loaded.verifier,
            request_context=context,
            # EVAL-10: an ``outcomes`` artifact gates on the calibrated
            # probability with its signed thresholds; the reference keeps the
            # kernel score and fixed thresholds.
            outcome_scorer=self._outcome_score if self._calibrator is not None else None,
        )
