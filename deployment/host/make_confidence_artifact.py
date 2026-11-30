"""Produce a signed confidence-calibrator artifact from an explicit parameter file.

    python -m deployment.host.make_confidence_artifact \\
        --parameters deployment/host/confidence_parameters.json \\
        --out /etc/agent-trader/confidence_artifact.json

The signer is the receipt signer configured by the environment
(``MARKET_AGENT_HARNESS_SIGNING_KEY_FILE`` / ``MARKET_AGENT_HARNESS_SIGNING_KEY_ID``)
unless ``--key-file``/``--key-id`` are given. Its public key must be in the
trusted execution key set the host loads, or the host refuses the artifact.

No calibration happens here: the artifact carries the parameter file verbatim
and declares its ``calibration_basis``. ``uncalibrated-reference`` is the
reference file; ``outcomes`` (EVAL-10) comes from a calibration report::

    python -m deployment.host.make_confidence_artifact \\
        --calibration-report runtime/evaluation/calibration/report.json \\
        --out /etc/agent-trader/confidence_artifact.json

which takes the kernel coefficients from ``--parameters`` and adds the
report's fitted calibrator, data window, sample count and metrics as the
signed ``calibration`` section. A refused report (too few samples, or a
holdout Brier worse than the uncalibrated reference) is refused here too.
See ``deployment/host/confidence.py`` for the format.
"""

from __future__ import annotations

import argparse
from decimal import Decimal
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence, cast

from market_agent.workflow_confidence_calibration import (
    FEATURE_ORDER,
    ConfidenceCalibratorArtifact,
    ConfidenceFeatureSpec,
    TrustedKeyArtifactVerifier,
    artifact_payload,
)

from deployment.host.confidence import (
    ARTIFACT_SCHEMA_VERSION,
    CALIBRATION_BASES,
    OUTCOMES_BASIS,
    PARAMETERS_SCHEMA_VERSION,
    artifact_content_hash,
    dataset_hash,
    observation_schema_hash,
    policy_hash,
    validate_outcome_calibration,
)
from deployment.host.signers import FileKeyReceiptSigner, ReceiptSigner, signer_from_environment

DEFAULT_PARAMETERS = Path(__file__).with_name("confidence_parameters.json")


def load_parameters(path: str | Path) -> dict[str, Any]:
    parameters = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(parameters, dict) or parameters.get("schema_version") != PARAMETERS_SCHEMA_VERSION:
        raise ValueError(f"parameter file must declare schema_version {PARAMETERS_SCHEMA_VERSION!r}")
    if parameters.get("calibration_basis") not in CALIBRATION_BASES:
        raise ValueError(f"calibration_basis must be one of {sorted(CALIBRATION_BASES)}")
    coefficients = parameters.get("coefficients")
    if not isinstance(coefficients, dict) or tuple(sorted(coefficients)) != tuple(sorted(FEATURE_ORDER)):
        raise ValueError(f"coefficients must name exactly {list(FEATURE_ORDER)}")
    if not isinstance(parameters.get("validity_days"), int) or not 1 <= parameters["validity_days"] <= 366:
        raise ValueError("validity_days must be an integer between 1 and 366")
    if parameters["calibration_basis"] == OUTCOMES_BASIS:
        validate_outcome_calibration(parameters)
    return parameters


def parameters_from_calibration_report(report: Mapping[str, Any] | str | Path,
                                       base: Mapping[str, Any] | str | Path = DEFAULT_PARAMETERS) -> dict[str, Any]:
    """An ``outcomes`` parameter file: the base file's kernel fields plus the report's calibration."""

    from market_agent.evaluation.calibration import calibration_block

    if not isinstance(report, Mapping):
        report = json.loads(Path(report).read_text(encoding="utf-8"))
    base_parameters = dict(base) if isinstance(base, Mapping) else load_parameters(base)
    block = calibration_block(report)
    parameters = {key: value for key, value in base_parameters.items() if key not in {"documentation", "calibration"}}
    parameters.update({
        "artifact_id": f"outcome-confidence-{block['samples_sha256'][:12]}",
        "calibration_basis": OUTCOMES_BASIS,
        "calibration": block,
        "documentation": [
            "Outcome-calibrated (EVAL-10): calibration.model maps the raw workflow confidence and the decision-time "
            "features to P(trade outcome positive), fitted on calibration.data_window.",
            "The kernel coefficients and thresholds are unchanged from the reference file; the calibrated "
            "probability is read with market_agent.evaluation.calibration.CalibratedConfidence.from_parameters.",
            "Refit and re-issue before validity_days runs out.",
        ],
    })
    validate_outcome_calibration(parameters)
    return parameters


def build_artifact(parameters: Mapping[str, Any], signer: ReceiptSigner, *,
                   now: float | None = None) -> dict[str, Any]:
    """Return the signed artifact document for ``parameters``."""

    issued = int(time.time() if now is None else now)
    values: dict[str, Any] = {
        "artifact_id": parameters["artifact_id"],
        "artifact_version": "v1",
        "schema_hash": observation_schema_hash(),
        "policy_hash": policy_hash(str(parameters["policy_version"])),
        "dataset_hash": dataset_hash(str(parameters["calibration_basis"]), parameters),
        "applicability_domains": tuple(parameters["applicability_domains"]),
        "feature_specs": tuple(
            ConfidenceFeatureSpec(feature_name=cast(Any, name), coefficient=Decimal(str(parameters["coefficients"][name])))
            for name in FEATURE_ORDER
        ),
        "intercept": Decimal(str(parameters["intercept"])),
        "issued_epoch": issued,
        "expires_epoch": issued + 86400 * int(parameters["validity_days"]),
        "key_id": signer.key_id,
        "artifact_hash": "0" * 64,
        "signature": "0" * 64,
    }
    draft = ConfidenceCalibratorArtifact(**values)
    values["artifact_hash"] = artifact_content_hash(draft.model_dump(mode="json"))
    unsigned = ConfidenceCalibratorArtifact(**values)
    detached = signer.sign(artifact_payload(unsigned))
    values["signature"] = TrustedKeyArtifactVerifier.commitment(detached)
    artifact = ConfidenceCalibratorArtifact(**values)
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "calibration_basis": parameters["calibration_basis"],
        "parameters": dict(parameters),
        "artifact": artifact.model_dump(mode="json"),
        "detached_signature": detached,
    }


def write_artifact(document: Mapping[str, Any], out: str | Path) -> Path:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--parameters", default=str(DEFAULT_PARAMETERS))
    parser.add_argument("--calibration-report",
                        help="EVAL-10 calibration report JSON: issue an outcomes artifact from it")
    parser.add_argument("--out", required=True)
    parser.add_argument("--key-file", help="RSA private key PEM (default: MARKET_AGENT_HARNESS_SIGNING_KEY_FILE)")
    parser.add_argument("--key-id", help="key ID (default: MARKET_AGENT_HARNESS_SIGNING_KEY_ID)")
    args = parser.parse_args(argv)
    signer: ReceiptSigner
    if args.key_file:
        signer = FileKeyReceiptSigner(args.key_file, args.key_id or "")
    else:
        signer = signer_from_environment(os.environ)
    if args.calibration_report:
        parameters = parameters_from_calibration_report(args.calibration_report, args.parameters)
    else:
        parameters = load_parameters(args.parameters)
    document = build_artifact(parameters, signer)
    path = write_artifact(document, args.out)
    print(f"wrote {path} (artifact {document['artifact']['artifact_id']}, basis {document['calibration_basis']}, "
          f"key {signer.key_id}, expires_epoch {document['artifact']['expires_epoch']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
