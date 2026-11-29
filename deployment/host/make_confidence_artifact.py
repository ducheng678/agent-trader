"""Produce a signed confidence-calibrator artifact from an explicit parameter file.

    python -m deployment.host.make_confidence_artifact \\
        --parameters deployment/host/confidence_parameters.json \\
        --out /etc/agent-trader/confidence_artifact.json

The signer is the receipt signer configured by the environment
(``MARKET_AGENT_HARNESS_SIGNING_KEY_FILE`` / ``MARKET_AGENT_HARNESS_SIGNING_KEY_ID``)
unless ``--key-file``/``--key-id`` are given. Its public key must be in the
trusted execution key set the host loads, or the host refuses the artifact.

No calibration happens here: the artifact carries the parameter file verbatim
and declares its ``calibration_basis`` (only ``uncalibrated-reference`` is
accepted today). See ``deployment/host/confidence.py`` for the format.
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
    PARAMETERS_SCHEMA_VERSION,
    artifact_content_hash,
    dataset_hash,
    observation_schema_hash,
    policy_hash,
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
    parser.add_argument("--out", required=True)
    parser.add_argument("--key-file", help="RSA private key PEM (default: MARKET_AGENT_HARNESS_SIGNING_KEY_FILE)")
    parser.add_argument("--key-id", help="key ID (default: MARKET_AGENT_HARNESS_SIGNING_KEY_ID)")
    args = parser.parse_args(argv)
    signer: ReceiptSigner
    if args.key_file:
        signer = FileKeyReceiptSigner(args.key_file, args.key_id or "")
    else:
        signer = signer_from_environment(os.environ)
    document = build_artifact(load_parameters(args.parameters), signer)
    path = write_artifact(document, args.out)
    print(f"wrote {path} (artifact {document['artifact']['artifact_id']}, basis {document['calibration_basis']}, "
          f"key {signer.key_id}, expires_epoch {document['artifact']['expires_epoch']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
