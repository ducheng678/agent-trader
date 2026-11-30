"""Pluggable receipt signers for the reference Harness host.

A signer produces RSA-2048 PKCS#1 v1.5 / SHA-256 signatures, the scheme the
execution backend and the confidence-artifact verifier check. Two
implementations:

``FileKeyReceiptSigner`` (development and staging)
    Reads an unencrypted RSA private key PEM from
    ``MARKET_AGENT_HARNESS_SIGNING_KEY_FILE``. The file must be owner-only
    (``chmod 600``, owned by the service user), the same rule as the trading
    key (:mod:`market_agent.execution.key_custody`), including the systemd
    ``LoadCredential=`` exception. The key ID comes from
    ``MARKET_AGENT_HARNESS_SIGNING_KEY_ID``.

``KmsReceiptSigner`` (production)
    Delegates to a key service through the two-method
    :class:`KmsSigningClient` protocol, so private key bytes never enter the
    application process. The repository ships no cloud SDK: production
    implements the client for its key service (for example an asymmetric
    ``RSA_SIGN_PKCS1_2048_SHA256`` key) and passes it to
    :func:`deployment.host.bindings.create_bindings` as ``signer=``.

Startup trust check (:func:`check_signer_trusted`): the signer's public key
must be in the trusted execution key set. In a strict environment
(:func:`market_agent.security.environment.is_strict`) the host refuses to
start otherwise; in an explicitly relaxed development environment the key is
trusted in-process with a warning so a fresh developer key works, for
execution receipts only (never as a confidence-artifact trust root).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Mapping, Protocol, runtime_checkable

from deployment.host.rsa_keys import KeyMaterialError, parse_private_key_pem
from market_agent.execution.key_custody import key_file_permission_problems
from market_agent.security.environment import environment_name, is_strict
from market_agent.workflow_execution_backend import (
    install_development_receipt_key,
    receipt_verification_public_keys,
)

LOGGER = logging.getLogger(__name__)

SIGNER_ENV = "MARKET_AGENT_HARNESS_SIGNER"
SIGNING_KEY_FILE_ENV = "MARKET_AGENT_HARNESS_SIGNING_KEY_FILE"
SIGNING_KEY_ID_ENV = "MARKET_AGENT_HARNESS_SIGNING_KEY_ID"


class SignerConfigurationError(RuntimeError):
    """The receipt signer cannot be built or is not trusted."""


def signing_key_id_problems(key_id: str, env: Mapping[str, str] | None = None) -> list[str]:
    """Why ``key_id`` may not sign receipts here: strict production never signs with a staging key.

    A key id that names staging (``host-rsa-staging-1``) in a strict
    ``MARKET_AGENT_ENVIRONMENT=production`` process means the staging key
    (or its id) was copied into production; production receipts must be
    signed by a production key (``host-rsa-production-1`` or the key
    service's key).
    """

    source = os.environ if env is None else env
    text = str(key_id or "").strip()
    if is_strict(source) and environment_name(source) == "production" and "staging" in text.lower():
        return [f"{SIGNING_KEY_ID_ENV}={text!r} names a staging key; strict production refuses it "
                "(use a production key id such as host-rsa-production-1)"]
    return []


@runtime_checkable
class ReceiptSigner(Protocol):
    """Signs canonical Harness authority bytes; holds no other capability."""

    @property
    def key_id(self) -> str: ...

    def public_key(self) -> tuple[int, int]: ...

    def sign(self, message: bytes) -> str:
        """Lowercase-hex RSA PKCS#1 v1.5 / SHA-256 signature (512 hex chars)."""
        ...


class FileKeyReceiptSigner:
    """Development/staging signer backed by an owner-only private key file."""

    def __init__(self, path: str | os.PathLike[str], key_id: str, *,
                 env: Mapping[str, str] | None = None) -> None:
        resolved = Path(path).expanduser()
        try:
            info = resolved.stat()
        except FileNotFoundError as error:
            raise SignerConfigurationError(f"{SIGNING_KEY_FILE_ENV} points at a missing file: {resolved}") from error
        problems = key_file_permission_problems(resolved, info, env)
        if problems:
            raise SignerConfigurationError("; ".join(problems))
        try:
            self._key = parse_private_key_pem(resolved.read_text(encoding="ascii"))
        except (KeyMaterialError, UnicodeDecodeError) as error:
            raise SignerConfigurationError(f"receipt signing key is unusable: {error}") from error
        if not key_id:
            raise SignerConfigurationError(f"{SIGNING_KEY_ID_ENV} is required with a signing key file")
        self._key_id = key_id

    @property
    def key_id(self) -> str:
        return self._key_id

    def public_key(self) -> tuple[int, int]:
        return self._key.public_key

    def sign(self, message: bytes) -> str:
        return self._key.sign_pkcs1v15_sha256(message)


class KmsSigningClient(Protocol):
    """What a production key-service adapter implements.

    ``sign_digest`` receives the SHA-256 digest of the message and must return
    the raw 256-byte RSA PKCS#1 v1.5 signature made with the key named
    ``key_reference``. ``public_key_pem`` returns that key's public PEM.
    """

    def sign_digest(self, key_reference: str, digest: bytes) -> bytes: ...

    def public_key_pem(self, key_reference: str) -> str: ...


class KmsReceiptSigner:
    """Production signer: the private key stays inside the key service."""

    def __init__(self, client: KmsSigningClient, *, key_reference: str, key_id: str) -> None:
        from market_agent.workflow_execution_backend import parse_rsa_public_key_pem

        self._client = client
        self._reference = key_reference
        self._key_id = key_id
        self._public = parse_rsa_public_key_pem(client.public_key_pem(key_reference))

    @property
    def key_id(self) -> str:
        return self._key_id

    def public_key(self) -> tuple[int, int]:
        return self._public

    def sign(self, message: bytes) -> str:
        import hashlib

        from market_agent.workflow_execution_backend import verify_rsa_pkcs1v15_sha256

        raw = self._client.sign_digest(self._reference, hashlib.sha256(message).digest())
        if type(raw) is not bytes or len(raw) != 256:
            raise SignerConfigurationError("key service returned a malformed RSA-2048 signature")
        signature = raw.hex()
        if not verify_rsa_pkcs1v15_sha256(self._public, message, signature):
            raise SignerConfigurationError("key service signature does not verify with its public key")
        return signature


def signer_from_environment(env: Mapping[str, str] | None = None) -> ReceiptSigner:
    """Build the configured signer (``MARKET_AGENT_HARNESS_SIGNER``, default ``file``)."""

    source = os.environ if env is None else env
    kind = str(source.get("MARKET_AGENT_HARNESS_SIGNER", "file") or "file").strip().lower()
    if kind == "kms":
        raise SignerConfigurationError(
            "MARKET_AGENT_HARNESS_SIGNER=kms needs a host-supplied KmsSigningClient: "
            "call deployment.host.bindings.create_bindings(signer=KmsReceiptSigner(client, ...)) "
            "from the production host factory"
        )
    if kind != "file":
        raise SignerConfigurationError(f"unknown {SIGNER_ENV} {kind!r}; expected 'file' or 'kms'")
    path = str(source.get("MARKET_AGENT_HARNESS_SIGNING_KEY_FILE", "") or "").strip()
    if not path:
        raise SignerConfigurationError(f"{SIGNING_KEY_FILE_ENV} is required for the file-key receipt signer")
    key_id = str(source.get("MARKET_AGENT_HARNESS_SIGNING_KEY_ID", "") or "").strip()
    problems = signing_key_id_problems(key_id, source)
    if problems:
        raise SignerConfigurationError("; ".join(problems))
    return FileKeyReceiptSigner(path, key_id, env=source)


def check_signer_trusted(signer: ReceiptSigner, env: Mapping[str, str] | None = None) -> None:
    """Refuse (strict) or trust with a warning (relaxed) an untrusted signer key.

    The relaxed convenience covers execution receipts only: the self-trusted
    development key is never a confidence-artifact trust root, so an artifact
    it signs does not verify (put the key in ``MARKET_AGENT_HARNESS_TRUSTED_KEYS``
    to sign artifacts, as ``staging_run`` does).
    """

    problems = signing_key_id_problems(signer.key_id, env)
    if problems:
        raise SignerConfigurationError("; ".join(problems))
    trusted = receipt_verification_public_keys().get(signer.key_id)
    public = signer.public_key()
    if trusted == public:
        return
    if trusted is not None:
        raise SignerConfigurationError(
            f"signer key {signer.key_id!r} does not match the trusted key with that ID"
        )
    if is_strict(env):
        raise SignerConfigurationError(
            f"signer key {signer.key_id!r} is not in the trusted execution key set; add its public "
            "key to MARKET_AGENT_HARNESS_TRUSTED_KEYS (strict environments never self-trust a signer)"
        )
    LOGGER.warning(
        "trusting development receipt signer %s in-process for receipts only (never for confidence "
        "artifacts); strict environments refuse this",
        signer.key_id,
    )
    install_development_receipt_key(signer.key_id, public)
