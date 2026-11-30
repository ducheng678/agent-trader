"""Execution projection boundary for durably committed Harness transitions."""

from __future__ import annotations

from collections.abc import Mapping
import hmac
import hashlib
import json
import re
import secrets
from threading import RLock
from types import MappingProxyType
from typing import Annotated, Protocol, TypedDict, cast, final, runtime_checkable

from pydantic import StrictBool, StringConstraints, model_validator

from market_agent.workflow_contracts import ContractModel, Digest, NonNegativeInt, PositiveInt, ShortText
from market_agent.workflow_harness_contracts import (
    AttemptState,
    AttemptWorkItemOwnershipRecord,
    HarnessPlan,
    HarnessSessionView,
    HarnessTransition,
    RunState,
    TransitionAuthorityRecord,
    WorkItemState,
)
from market_agent.workflow_state_machine import (
    AttemptTransitionAuthorization,
    GlobalTaskStateMachine,
    RunTransitionEvidence,
    StateMachineError,
    WorkItemTransitionAuthorization,
)

try:
    from langgraph.graph import END, START, StateGraph
except ImportError as error:  # pragma: no cover
    END = START = StateGraph = None
    _LANGGRAPH_IMPORT_ERROR: ImportError | None = error
else:
    _LANGGRAPH_IMPORT_ERROR = None


class ExecutionBackendError(RuntimeError):
    """Base execution-backend boundary failure."""


class ExecutionBackendUnavailableError(ExecutionBackendError):
    """The optional execution-engine dependency is unavailable."""


class InvalidExecutionInputError(ExecutionBackendError):
    """A public value is not an exact strict Harness contract."""


class ExecutionRegistrationError(ExecutionBackendError):
    """Registration conflicts with executor state."""


class ExecutionIdentityError(ExecutionBackendError):
    """Execution or entity ownership does not match."""


class ExecutionPlanMismatchError(ExecutionBackendError):
    """Committed plan identity, digest, or revision does not match."""


class ExecutionHandleMismatchError(ExecutionBackendError):
    """An execution handle is stale, forged, or unknown."""


class UncommittedTransitionError(ExecutionBackendError):
    """Unvalidated data reached the LangGraph router."""


class UnverifiedExecutionReceiptError(ExecutionBackendError):
    """Commit authority is absent, malformed, or unverified."""


class InvalidCommittedTransitionError(ExecutionBackendError):
    """A claimed commit is inconsistent with authoritative state."""


class StaleExecutionSnapshotError(ExecutionBackendError):
    """Resume would replace authority with stale or divergent state."""


class RegistrationPreparationError(ExecutionBackendError):
    """A provisional execution registration cannot be prepared."""


class RegistrationTokenMismatchError(ExecutionBackendError):
    """A registration token is unknown, forged, or belongs elsewhere."""


class RegistrationTokenConsumedError(ExecutionBackendError):
    """A registration token was already committed or rolled back."""


class StaleExecutionTransitionError(ExecutionBackendError):
    """A transition targets a different authoritative revision."""


class DuplicateExecutionTransitionError(ExecutionBackendError):
    """A committed idempotency key was already projected."""


class CancelledExecutionError(ExecutionBackendError):
    """A cancelled projection cannot be resumed or advanced."""


class ExecutionProjectionError(ExecutionBackendError):
    """LangGraph failed to project a validated route."""


class ExecutionHandle(ContractModel):
    run_id: ShortText
    trace_id: ShortText
    plan_id: ShortText
    plan_revision: NonNegativeInt
    state_revision: NonNegativeInt
    routed_state: ShortText | None = None
    cancelled: StrictBool = False


SignatureHex = Annotated[
    str,
    StringConstraints(pattern=r"^[0-9a-f]{512}$"),
]


class CommittedExecutionSnapshot(ContractModel):
    """Host-verifiable binding of a plan to one folded event-chain head."""

    run_id: ShortText
    trace_id: ShortText
    plan_id: ShortText
    plan_digest: Digest
    plan_revision: NonNegativeInt
    sequence: PositiveInt
    state_revision: NonNegativeInt
    view_digest: Digest
    event_head_hash: Digest
    folded_view: HarnessSessionView | None = None
    trust_key_id: ShortText
    signature: SignatureHex


class CommittedTransitionReceipt(ContractModel):
    """Host-verifiable proof connecting two committed folds."""

    pre: CommittedExecutionSnapshot
    post: CommittedExecutionSnapshot
    transition_digest: Digest
    trust_key_id: ShortText
    signature: SignatureHex

    @model_validator(mode="after")
    def validate_continuity(self) -> CommittedTransitionReceipt:
        fields = ("run_id", "trace_id", "plan_id", "plan_digest", "plan_revision")
        if any(getattr(self.pre, name) != getattr(self.post, name) for name in fields):
            raise ValueError("receipt endpoints have different execution identity")
        if self.post.sequence != self.pre.sequence + 1:
            raise ValueError("receipt sequence must advance exactly once")
        if self.post.state_revision != self.pre.state_revision + 1:
            raise ValueError("receipt state revision must advance exactly once")
        if self.post.event_head_hash == self.pre.event_head_hash:
            raise ValueError("receipt event-chain head must advance")
        return self


class IssuerTrustDescriptor(ContractModel):
    """Public issuer identity expected to sign a registration snapshot."""

    trust_version: ShortText
    trust_config_digest: Digest
    key_id: ShortText


class RegistrationPreparation(ContractModel):
    """Non-secret backend-local token for one pending create registration."""

    token_id: Digest
    run_id: ShortText
    trace_id: ShortText
    plan_id: ShortText
    plan_digest: Digest
    plan_revision: NonNegativeInt
    provisional_view_digest: Digest
    provisional_sequence: NonNegativeInt
    provisional_state_revision: NonNegativeInt
    issuer: IssuerTrustDescriptor


_TRUST_VERSION = "harness-execution-trust-v1"
# The compiled default trust root. Deployments may add keys at startup with a
# trusted-keys file (``install_trusted_keys_from_environment``); this entry is
# always kept, and a file can never replace it with a different key.
_DEFAULT_PINNED_PUBLIC_KEYS: Mapping[str, tuple[int, int]] = MappingProxyType(
    {
        "host-rsa-2026-01": (
            int(
                "92dda69113b634737c9d3ae71ad0a972dbb77cfcfdb5f7fff20084ed1790f3104"
                "f497fe93e648644c6060e932172c2250072d68b988fbd5f21073da3db470cb11c"
                "016e1248d2694933622fe45edd17e7bade074c38dfc6c7702cd1cb18aeeb968f3"
                "7d31c24f5b5b2da3de7b0700bed5e22f39e853c8499e76b6c0577b4c59f7b7"
                "8ba0f8b91a1abb3d7c140cf388eb32e329124fba941e16ccaaa0f536bf7b81d1"
                "a1fb4744b249fda51afea54223b1175b36295ad9829f125cd174a9dfaaded2b3b"
                "bda116621db228c318a032f571110771c0267ea1f1d643b29df636a6ad100a5fd"
                "4f935379c64036744689d6eb89caa7f460aed2e195f9c5584ffd63ca4e015",
                16,
            ),
            65537,
        )
    }
)
_PINNED_PUBLIC_KEYS: Mapping[str, tuple[int, int]] = _DEFAULT_PINNED_PUBLIC_KEYS
_EXPECTED_TRUST_CONFIG_DIGEST = (
    "b2c85efa22de500b345d39fe9b7452395b8f3a54e4972d2bbf3ebabcd0312103"
)
TRUSTED_KEYS_ENV = "MARKET_AGENT_HARNESS_TRUSTED_KEYS"
TRUSTED_KEYS_SCHEMA_VERSION = "harness-trusted-keys-v1"
_VERIFIER_FACTORY_CAPABILITY = object()
_SHA256_DIGEST_INFO_PREFIX = bytes.fromhex("3031300d060960864801650304020105000420")
_CANONICAL_KEY_ID = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")


def _trust_config_digest(keys: Mapping[str, tuple[int, int]]) -> str:
    value = {
        "version": _TRUST_VERSION,
        "keys": {
            key_id: {"n": format(n, "x"), "e": e}
            for key_id, (n, e) in sorted(keys.items())
        },
    }
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _validated_pinned_public_keys(
    keys: Mapping[str, tuple[int, int]],
) -> Mapping[str, tuple[int, int]]:
    if not isinstance(keys, Mapping):
        raise InvalidExecutionInputError("pinned execution keys must be a mapping")
    try:
        entries = tuple(keys.items())
    except Exception as error:
        raise InvalidExecutionInputError("pinned execution keys are unreadable") from error
    if not entries:
        raise InvalidExecutionInputError("pinned execution keys cannot be empty")
    identifiers: list[str] = []
    validated: dict[str, tuple[int, int]] = {}
    for entry in entries:
        if type(entry) is not tuple or len(entry) != 2:
            raise InvalidExecutionInputError("pinned execution key entry is malformed")
        key_id, public_key = entry
        if (
            type(key_id) is not str
            or len(key_id) > 64
            or _CANONICAL_KEY_ID.fullmatch(key_id) is None
        ):
            raise InvalidExecutionInputError("pinned execution key ID is noncanonical")
        if type(public_key) is not tuple or len(public_key) != 2:
            raise InvalidExecutionInputError("pinned RSA public key is malformed")
        modulus, exponent = public_key
        if type(modulus) is not int or type(exponent) is not int:
            raise InvalidExecutionInputError("pinned RSA values must be exact integers")
        if modulus <= 0 or modulus % 2 == 0 or modulus.bit_length() != 2048:
            raise InvalidExecutionInputError(
                "pinned RSA modulus must be an odd positive 2048-bit integer"
            )
        if exponent != 65537 or not 1 < exponent < modulus:
            raise InvalidExecutionInputError("pinned RSA exponent must be 65537")
        identifiers.append(key_id)
        validated[key_id] = (modulus, exponent)
    if len(identifiers) != len(set(identifiers)):
        raise InvalidExecutionInputError("pinned execution key IDs must be unique")
    return MappingProxyType(validated)


# --- Trusted-keys file (deployment-owned public trust roots) -------------
#
# ``MARKET_AGENT_HARNESS_TRUSTED_KEYS`` names a JSON file:
#
#     {"schema_version": "harness-trusted-keys-v1",
#      "keys": {"<key-id>": "-----BEGIN PUBLIC KEY-----\n...\n-----END PUBLIC KEY-----"}}
#
# Only public keys are accepted (SubjectPublicKeyInfo or PKCS#1 RSAPublicKey
# PEM, RSA-2048, e=65537). The compiled default entry is always kept. The set
# is installed once at process startup by the deployment host; the receipt
# verifier and the confidence-artifact verifier both read it.

_RSA_ENCRYPTION_OID = bytes.fromhex("2a864886f70d010101")
_PEM_BLOCK = re.compile(
    r"-----BEGIN ([A-Z ]+)-----\s*([A-Za-z0-9+/=\s]+?)\s*-----END \1-----"
)


def _der_read(data: bytes, offset: int) -> tuple[int, bytes, int]:
    """Read one DER TLV at ``offset``; return (tag, value, next offset)."""

    if offset + 2 > len(data):
        raise InvalidExecutionInputError("truncated DER value")
    tag = data[offset]
    length = data[offset + 1]
    offset += 2
    if length & 0x80:
        count = length & 0x7F
        if count == 0 or count > 4 or offset + count > len(data):
            raise InvalidExecutionInputError("unsupported DER length")
        length = int.from_bytes(data[offset:offset + count], "big")
        offset += count
    end = offset + length
    if end > len(data):
        raise InvalidExecutionInputError("truncated DER value")
    return tag, data[offset:end], end


def der_sequence_items(value: bytes) -> list[tuple[int, bytes]]:
    """Split the body of a DER SEQUENCE into its (tag, value) items."""

    items: list[tuple[int, bytes]] = []
    offset = 0
    while offset < len(value):
        tag, item, offset = _der_read(value, offset)
        items.append((tag, item))
    return items


def der_top_sequence(der: bytes) -> bytes:
    """Return the body of a DER document that is exactly one SEQUENCE."""

    tag, body, end = _der_read(der, 0)
    if tag != 0x30 or end != len(der):
        raise InvalidExecutionInputError("key material is not one DER sequence")
    return body


def der_unsigned(tag: int, value: bytes) -> int:
    if tag != 0x02 or not value or value[0] & 0x80:
        raise InvalidExecutionInputError("expected a non-negative DER integer")
    return int.from_bytes(value, "big")


def pem_block(pem: str) -> tuple[str, bytes]:
    """Return the label and DER bytes of the first PEM block in ``pem``."""

    import base64
    import binascii

    if type(pem) is not str:
        raise InvalidExecutionInputError("PEM key material must be text")
    match = _PEM_BLOCK.search(pem)
    if match is None:
        raise InvalidExecutionInputError("key material is not a PEM block")
    try:
        der = base64.b64decode("".join(match.group(2).split()), validate=True)
    except (binascii.Error, ValueError) as error:
        raise InvalidExecutionInputError("PEM key material is not base64") from error
    return match.group(1), der


def _rsa_public_from_pkcs1(der: bytes) -> tuple[int, int]:
    items = der_sequence_items(der_top_sequence(der))
    if len(items) != 2:
        raise InvalidExecutionInputError("RSA public key must hold modulus and exponent")
    return der_unsigned(*items[0]), der_unsigned(*items[1])


def parse_rsa_public_key_pem(pem: str) -> tuple[int, int]:
    """Return ``(modulus, exponent)`` of one RSA public-key PEM block."""

    label, der = pem_block(pem)
    if label == "RSA PUBLIC KEY":
        return _rsa_public_from_pkcs1(der)
    if label != "PUBLIC KEY":
        raise InvalidExecutionInputError("trusted keys accept only public-key PEM blocks")
    items = der_sequence_items(der_top_sequence(der))
    if len(items) != 2 or items[0][0] != 0x30 or items[1][0] != 0x03:
        raise InvalidExecutionInputError("SubjectPublicKeyInfo is malformed")
    algorithm = der_sequence_items(items[0][1])
    if not algorithm or algorithm[0] != (0x06, _RSA_ENCRYPTION_OID):
        raise InvalidExecutionInputError("trusted keys must be RSA keys")
    bit_string = items[1][1]
    if not bit_string or bit_string[0] != 0:
        raise InvalidExecutionInputError("SubjectPublicKeyInfo key bits are malformed")
    return _rsa_public_from_pkcs1(bit_string[1:])


def load_trusted_keys_file(path: object) -> Mapping[str, tuple[int, int]]:
    """Parse and validate a ``harness-trusted-keys-v1`` file (public keys only)."""

    from pathlib import Path

    try:
        document = json.loads(Path(str(path)).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise InvalidExecutionInputError("trusted keys file is unreadable") from error
    if (
        not isinstance(document, dict)
        or document.get("schema_version") != TRUSTED_KEYS_SCHEMA_VERSION
        or not isinstance(document.get("keys"), dict)
        or not document["keys"]
        or set(document) - {"schema_version", "keys", "comment"}
    ):
        raise InvalidExecutionInputError(
            "trusted keys file must declare schema_version "
            f"{TRUSTED_KEYS_SCHEMA_VERSION!r} and a non-empty keys object"
        )
    keys = {
        str(key_id): parse_rsa_public_key_pem(pem)
        for key_id, pem in document["keys"].items()
    }
    return _validated_pinned_public_keys(keys)


# Review L3. The trust set may be extended once per process: a second install
# with different keys is refused (the same keys again is a no-op, so building
# the host bindings twice is harmless). The latch is bound to the exact key
# mapping it installed, so restoring the compiled pin (as test fixtures do)
# also clears it.
_TRUST_LATCH: tuple[Mapping[str, tuple[int, int]], Mapping[str, tuple[int, int]]] | None = None
# Development-only signer keys trusted for execution receipts but never for
# confidence-calibrator artifacts (``trusted_execution_public_keys`` omits
# them). Bound to the key mapping they were added to, like the latch.
_RECEIPT_ONLY_KEYS: tuple[Mapping[str, tuple[int, int]], frozenset[str]] | None = None


def _receipt_only_key_ids() -> frozenset[str]:
    value = _RECEIPT_ONLY_KEYS
    return value[1] if value is not None and value[0] is _PINNED_PUBLIC_KEYS else frozenset()


def _install_pinned(merged: Mapping[str, tuple[int, int]], receipt_only: frozenset[str]) -> str:
    global _PINNED_PUBLIC_KEYS, _EXPECTED_TRUST_CONFIG_DIGEST, _TRUST_LATCH, _RECEIPT_ONLY_KEYS
    previous = _PINNED_PUBLIC_KEYS
    latch = _TRUST_LATCH
    digest = _trust_config_digest(merged)
    _PINNED_PUBLIC_KEYS = merged
    _EXPECTED_TRUST_CONFIG_DIGEST = digest
    _RECEIPT_ONLY_KEYS = (merged, receipt_only) if receipt_only else None
    if latch is not None and latch[0] is previous:
        _TRUST_LATCH = (merged, latch[1])
    return digest


def install_trusted_execution_keys(additional: Mapping[str, tuple[int, int]]) -> str:
    """Trust ``additional`` keys besides the compiled default; return the config digest.

    A key ID that is already trusted must carry the same key, so a file can
    never replace the compiled default or any other installed root. The
    install is once-only: repeating it with the same keys returns the current
    digest, a different set raises.
    """

    global _TRUST_LATCH
    requested = dict(_validated_pinned_public_keys(additional))
    latch = _TRUST_LATCH
    if latch is not None and latch[0] is _PINNED_PUBLIC_KEYS:
        if dict(latch[1]) != requested:
            raise InvalidExecutionInputError(
                "trusted execution keys are already installed; a different second install is refused"
            )
        return trusted_execution_config_digest()
    current = dict(receipt_verification_public_keys())
    receipt_only = set(_receipt_only_key_ids())
    for key_id, public_key in requested.items():
        if key_id in current and current[key_id] != public_key:
            raise InvalidExecutionInputError(
                f"trusted key {key_id!r} conflicts with an already trusted key"
            )
        current[key_id] = public_key
        receipt_only.discard(key_id)  # now a real trust root
    merged = _validated_pinned_public_keys(current)
    digest = _install_pinned(merged, frozenset(receipt_only))
    _TRUST_LATCH = (merged, MappingProxyType(requested))
    return digest


def install_development_receipt_key(key_id: str, public_key: tuple[int, int]) -> str:
    """Trust one development signer key for execution receipts only.

    Relaxed (non-strict) environments use this so a fresh developer key can
    sign Harness receipts. The key never becomes a confidence-artifact trust
    root: :func:`trusted_execution_public_keys` (what the artifact verifier
    reads) omits it. The caller decides strictness; a key ID that is already
    trusted with another key is refused.
    """

    current = dict(receipt_verification_public_keys())
    validated = dict(_validated_pinned_public_keys({key_id: public_key}))
    if key_id in current:
        if current[key_id] != validated[key_id]:
            raise InvalidExecutionInputError(f"receipt key {key_id!r} conflicts with an already trusted key")
        return trusted_execution_config_digest()
    current.update(validated)
    return _install_pinned(_validated_pinned_public_keys(current), _receipt_only_key_ids() | {key_id})


def install_trusted_keys_from_environment(env: Mapping[str, str] | None = None) -> str:
    """Install ``MARKET_AGENT_HARNESS_TRUSTED_KEYS`` (when set) at startup; return the digest."""

    import os

    source = os.environ if env is None else env
    path = str(source.get("MARKET_AGENT_HARNESS_TRUSTED_KEYS", "") or "").strip()
    if not path:
        return trusted_execution_config_digest()
    return install_trusted_execution_keys(load_trusted_keys_file(path))


def receipt_verification_public_keys() -> Mapping[str, tuple[int, int]]:
    """Every key execution receipts verify with (trust roots plus development receipt keys)."""

    keys = _validated_pinned_public_keys(_PINNED_PUBLIC_KEYS)
    if _trust_config_digest(keys) != _EXPECTED_TRUST_CONFIG_DIGEST:
        raise InvalidExecutionInputError("pinned execution trust config mismatch")
    return keys


def trusted_execution_public_keys() -> Mapping[str, tuple[int, int]]:
    """The trust roots: the compiled default plus any installed file.

    Development receipt keys (:func:`install_development_receipt_key`) are
    not trust roots and are omitted, so they never verify a confidence
    artifact.
    """

    keys = receipt_verification_public_keys()
    receipt_only = _receipt_only_key_ids()
    if not receipt_only:
        return keys
    return MappingProxyType({key_id: key for key_id, key in keys.items() if key_id not in receipt_only})


def trusted_execution_config_digest() -> str:
    """Digest of the receipt-verification key set (what the receipt verifier pins)."""

    return _trust_config_digest(receipt_verification_public_keys())


def trusted_issuer_descriptor(key_id: str) -> IssuerTrustDescriptor:
    """The public descriptor a host receipt issuer presents for one trusted key."""

    if key_id not in receipt_verification_public_keys():
        raise InvalidExecutionInputError("issuer key is not in the trusted execution key set")
    return IssuerTrustDescriptor(
        trust_version=_TRUST_VERSION,
        trust_config_digest=trusted_execution_config_digest(),
        key_id=key_id,
    )


def verify_rsa_pkcs1v15_sha256(
    public_key: tuple[int, int], message: bytes, signature_hex: str
) -> bool:
    """Verify an RSA PKCS#1 v1.5 / SHA-256 signature given as lowercase hex."""

    modulus, exponent = public_key
    size = (modulus.bit_length() + 7) // 8
    if (
        type(signature_hex) is not str
        or len(signature_hex) != size * 2
        or re.fullmatch(r"[0-9a-f]+", signature_hex) is None
    ):
        return False
    signature = int(signature_hex, 16)
    if signature >= modulus:
        return False
    actual = pow(signature, exponent, modulus).to_bytes(size, "big")
    digest_info = _SHA256_DIGEST_INFO_PREFIX + hashlib.sha256(message).digest()
    expected = b"\x00\x01" + b"\xff" * (size - len(digest_info) - 3) + b"\x00" + digest_info
    return hmac.compare_digest(actual, expected)


@final
class ExecutionReceiptVerifier:
    """Pure verifier bound to the module-pinned versioned public-key set."""

    __slots__ = ("_config_digest", "_factory_capability", "_keys", "_version")

    def __init__(self, capability: object = None) -> None:
        if capability is not _VERIFIER_FACTORY_CAPABILITY:
            raise TypeError("receipt verifiers are created only by the pinned factory")
        keys = _validated_pinned_public_keys(_PINNED_PUBLIC_KEYS)
        actual = _trust_config_digest(keys)
        if actual != _EXPECTED_TRUST_CONFIG_DIGEST:
            raise InvalidExecutionInputError("pinned execution trust config mismatch")
        object.__setattr__(self, "_version", _TRUST_VERSION)
        object.__setattr__(self, "_config_digest", actual)
        object.__setattr__(self, "_factory_capability", _VERIFIER_FACTORY_CAPABILITY)
        object.__setattr__(self, "_keys", keys)

    def __setattr__(self, name: str, value: object) -> None:
        raise TypeError("receipt verifier is immutable")

    @property
    def config_digest(self) -> str:
        return self._config_digest

    def verify(
        self, value: CommittedExecutionSnapshot | CommittedTransitionReceipt
    ) -> bool:
        if type(value) not in (
            CommittedExecutionSnapshot,
            CommittedTransitionReceipt,
        ):
            return False
        key = self._keys.get(value.trust_key_id)
        if key is None:
            return False
        modulus, exponent = key
        size = (modulus.bit_length() + 7) // 8
        if exponent != 65537 or len(value.signature) != size * 2:
            return False
        signature = int(value.signature, 16)
        if signature >= modulus:
            return False
        actual = pow(signature, exponent, modulus).to_bytes(size, "big")
        digest_info = _SHA256_DIGEST_INFO_PREFIX + hashlib.sha256(
            canonical_authority_signing_bytes(value)
        ).digest()
        padding = b"\xff" * (size - len(digest_info) - 3)
        expected = b"\x00\x01" + padding + b"\x00" + digest_info
        return hmac.compare_digest(actual, expected)


def _load_pinned_execution_receipt_verifier() -> ExecutionReceiptVerifier:
    """Create a fresh verifier for the compiled module-private trust pin."""

    return ExecutionReceiptVerifier(_VERIFIER_FACTORY_CAPABILITY)


def verify_committed_execution_snapshot(snapshot: object) -> bool:
    """Verify one exact host snapshot against the compiled public trust root.

    This is deliberately a narrow, stateless public boundary: callers cannot
    supply a verifier, a key, or any signing capability.  It is suitable for
    durable evidence checks outside the disposable execution backend.
    """

    try:
        before = _fresh_snapshot(snapshot)
        payload = _canonical_bytes(before)
        verified = _load_pinned_execution_receipt_verifier().verify(before)
        after = _fresh_snapshot(before)
        return (
            type(verified) is bool
            and verified
            and _canonical_bytes(after) == payload
        )
    except Exception:
        return False


def verify_committed_transition_receipt(receipt: object) -> bool:
    """Verify one exact transition receipt against the compiled trust root."""

    try:
        before = _fresh_receipt(receipt)
        payload = _canonical_bytes(before)
        verifier = _load_pinned_execution_receipt_verifier()
        verified = (
            verifier.verify(before)
            and verifier.verify(before.pre)
            and verifier.verify(before.post)
        )
        after = _fresh_receipt(before)
        return (
            type(verified) is bool
            and verified
            and _canonical_bytes(after) == payload
        )
    except Exception:
        return False


_ROUTE_CAPABILITY = object()


class _ValidatedRoute:
    __slots__ = ("_capability", "target")

    def __init__(self, target: str, capability: object) -> None:
        if capability is not _ROUTE_CAPABILITY:
            raise TypeError("validated routes are backend-internal")
        self._capability = capability
        self.target = target


class BackendProjection(TypedDict, total=False):
    validated_route: object
    routed_state: str


@runtime_checkable
class ExecutionBackend(Protocol):
    def prepare_registration(self, plan: HarnessPlan, provisional_view: HarnessSessionView, issuer_trust_descriptor: IssuerTrustDescriptor) -> RegistrationPreparation: ...
    def commit_registration(self, token: RegistrationPreparation, signed_committed_snapshot: CommittedExecutionSnapshot) -> ExecutionHandle: ...
    def rollback_registration(self, token: RegistrationPreparation) -> None: ...
    def register(self, plan: HarnessPlan, view: HarnessSessionView, committed_snapshot: CommittedExecutionSnapshot) -> ExecutionHandle: ...
    def apply_committed_transition(self, handle: ExecutionHandle, transition: HarnessTransition, pre_view: HarnessSessionView, post_view: HarnessSessionView, receipt: CommittedTransitionReceipt) -> ExecutionHandle: ...
    def resume(self, plan: HarnessPlan, folded_view: HarnessSessionView, committed_snapshot: CommittedExecutionSnapshot, *, disposable_checkpoint: object | None = None) -> ExecutionHandle: ...
    def cancel(self, run_id: str) -> None: ...


def _reject_undeclared_model_fields(value: object) -> None:
    if isinstance(value, ContractModel):
        if set(value.__dict__).difference(type(value).model_fields):
            raise ValueError("contract model contains undeclared fields")
        for item in value.__dict__.values():
            _reject_undeclared_model_fields(item)
    elif isinstance(value, Mapping):
        for item in value.values():
            _reject_undeclared_model_fields(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_undeclared_model_fields(item)


def _require_same_contract_tree(original: object, fresh: object) -> None:
    if isinstance(original, ContractModel) or isinstance(fresh, ContractModel):
        if type(original) is not type(fresh):
            raise TypeError("nested contract runtime type changed during validation")
        for field in type(fresh).model_fields:
            _require_same_contract_tree(
                getattr(original, field), getattr(fresh, field)
            )
        return
    if isinstance(original, Mapping) or isinstance(fresh, Mapping):
        if not isinstance(original, Mapping) or not isinstance(fresh, Mapping):
            raise TypeError("nested contract mapping shape changed")
        if original.keys() != fresh.keys():
            raise TypeError("nested contract mapping keys changed")
        for key in original:
            _require_same_contract_tree(original[key], fresh[key])
        return
    if isinstance(original, (list, tuple)) or isinstance(fresh, (list, tuple)):
        if type(original) is not type(fresh) or len(original) != len(fresh):
            raise TypeError("nested contract sequence shape changed")
        for original_item, fresh_item in zip(original, fresh, strict=True):
            _require_same_contract_tree(original_item, fresh_item)
        return
    if type(original) is not type(fresh) or original != fresh:
        raise TypeError("contract scalar type or value changed during validation")


def _serialized_contract_bytes(value: ContractModel) -> bytes:
    return json.dumps(
        value.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _fresh_contract(value: object, expected_type: type[ContractModel], error_type: type[ExecutionBackendError], message: str) -> ContractModel:
    if type(value) is not expected_type:
        raise error_type(message)
    try:
        _reject_undeclared_model_fields(value)
        before = _serialized_contract_bytes(value)
        fresh = expected_type.model_validate(
            value.model_dump(mode="python", exclude_unset=True)
        )
        _require_same_contract_tree(value, fresh)
        if _serialized_contract_bytes(fresh) != before:
            raise TypeError("contract canonical bytes changed during validation")
        return fresh
    except ExecutionBackendError:
        raise
    except Exception as error:
        raise error_type(message) from error


def _fresh_plan(value: object) -> HarnessPlan:
    return cast(HarnessPlan, _fresh_contract(value, HarnessPlan, InvalidExecutionInputError, "execution plan must be an exact valid HarnessPlan"))


def _fresh_view(value: object) -> HarnessSessionView:
    return cast(HarnessSessionView, _fresh_contract(value, HarnessSessionView, InvalidExecutionInputError, "execution view must be an exact valid folded HarnessSessionView"))


def _fresh_handle(value: object) -> ExecutionHandle:
    return cast(ExecutionHandle, _fresh_contract(value, ExecutionHandle, ExecutionHandleMismatchError, "execution handle is stale, forged, or invalid"))


def _fresh_transition(value: object) -> HarnessTransition:
    return cast(HarnessTransition, _fresh_contract(value, HarnessTransition, UncommittedTransitionError, "transition must be an exact valid HarnessTransition"))


def _fresh_snapshot(value: object) -> CommittedExecutionSnapshot:
    return cast(CommittedExecutionSnapshot, _fresh_contract(value, CommittedExecutionSnapshot, UnverifiedExecutionReceiptError, "execution requires an exact committed snapshot"))


def _fresh_receipt(value: object) -> CommittedTransitionReceipt:
    if type(value) is not CommittedTransitionReceipt or (
        type(value.pre) is not CommittedExecutionSnapshot
        or type(value.post) is not CommittedExecutionSnapshot
    ):
        raise UnverifiedExecutionReceiptError(
            "receipt endpoints must be exact committed snapshots"
        )
    return cast(CommittedTransitionReceipt, _fresh_contract(value, CommittedTransitionReceipt, UnverifiedExecutionReceiptError, "transition requires an exact committed receipt"))


def _fresh_issuer_descriptor(value: object) -> IssuerTrustDescriptor:
    return cast(
        IssuerTrustDescriptor,
        _fresh_contract(
            value,
            IssuerTrustDescriptor,
            RegistrationPreparationError,
            "issuer trust descriptor must be exact and valid",
        ),
    )


def _fresh_registration_token(value: object) -> RegistrationPreparation:
    return cast(
        RegistrationPreparation,
        _fresh_contract(
            value,
            RegistrationPreparation,
            RegistrationTokenMismatchError,
            "registration token must be exact and valid",
        ),
    )


def _canonical_bytes(value: ContractModel) -> bytes:
    return _serialized_contract_bytes(value)


def canonical_authority_signing_bytes(
    value: CommittedExecutionSnapshot | CommittedTransitionReceipt,
) -> bytes:
    """Return deterministic bytes signed by the host's pinned RSA key."""

    if type(value) is CommittedExecutionSnapshot:
        fresh = _fresh_snapshot(value)
    elif type(value) is CommittedTransitionReceipt:
        fresh = _fresh_receipt(value)
    else:
        raise UnverifiedExecutionReceiptError(
            "only exact execution authority contracts can be signed"
        )
    return json.dumps(
        fresh.model_dump(mode="json", exclude={"signature"}),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _canonical_digest(value: ContractModel) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def canonical_plan_digest(plan: HarnessPlan) -> str:
    return _canonical_digest(_fresh_plan(plan))


def canonical_view_digest(view: HarnessSessionView) -> str:
    return _canonical_digest(_fresh_view(view))


def canonical_transition_digest(transition: HarnessTransition) -> str:
    return _canonical_digest(_fresh_transition(transition))


def _route_from_projection(state: object) -> _ValidatedRoute:
    if not isinstance(state, Mapping):
        raise UncommittedTransitionError("LangGraph requires a validated route")
    route = state.get("validated_route")
    if type(route) is not _ValidatedRoute or route._capability is not _ROUTE_CAPABILITY:
        raise UncommittedTransitionError("LangGraph accepts only backend-validated routes")
    return route


def route_committed_transition(state: BackendProjection) -> str:
    return _route_from_projection(state).target


def _accept_validated_route(state: BackendProjection) -> BackendProjection:
    return {"validated_route": _route_from_projection(state)}


def _project_route(target: str):
    def project(state: BackendProjection) -> BackendProjection:
        route = _route_from_projection(state)
        if route.target != target:
            raise UncommittedTransitionError("validated route changed during projection")
        return {"routed_state": target}
    return project


_ALL_ROUTES = tuple(
    sorted(
        {
            *(state.value for state in RunState),
            *(state.value for state in WorkItemState),
            *(state.value for state in AttemptState),
        }
    )
)


def _build_projection_graph():
    if StateGraph is None or START is None or END is None:
        raise ExecutionBackendUnavailableError("LangGraph is required") from _LANGGRAPH_IMPORT_ERROR
    builder = StateGraph(BackendProjection)
    router_node = "accept_validated_route"
    builder.add_node(router_node, _accept_validated_route)
    builder.add_edge(START, router_node)
    route_nodes = {}
    for target in _ALL_ROUTES:
        node_name = f"project_{target}"
        route_nodes[target] = node_name
        builder.add_node(node_name, _project_route(target))
        builder.add_edge(node_name, END)
    builder.add_conditional_edges(router_node, route_committed_transition, route_nodes)
    return builder.compile()


def _validate_plan_view(plan: HarnessPlan, view: HarnessSessionView) -> tuple[HarnessPlan, HarnessSessionView]:
    plan = _fresh_plan(plan)
    view = _fresh_view(view)
    if view.run_id is None or view.trace_id is None:
        raise ExecutionIdentityError("folded run and trace identity is required")
    if plan.run_id != view.run_id or plan.trace_id != view.trace_id:
        raise ExecutionIdentityError("plan identity does not match folded view")
    if plan.revision != view.plan_revision:
        raise ExecutionPlanMismatchError("plan revision does not match folded view")
    if view.last_event_hash is None:
        raise UnverifiedExecutionReceiptError("folded view has no committed event head")
    return plan, view


def _handle_from_view(plan: HarnessPlan, view: HarnessSessionView) -> ExecutionHandle:
    return ExecutionHandle(run_id=plan.run_id, trace_id=plan.trace_id, plan_id=plan.plan_id, plan_revision=plan.revision, state_revision=view.state_revision, routed_state=view.run_state.value if view.run_state is not None else None, cancelled=False)


_APPEND_ONLY_AUTHORITY_FIELDS = (
    "transition_authorities",
    "attempt_work_item_owners",
    "reconciliation_resolutions",
)


def _is_same_revision_authority_extension(
    current: HarnessSessionView, incoming: HarnessSessionView
) -> bool:
    if (
        incoming.state_revision != current.state_revision
        or incoming.sequence <= current.sequence
        or incoming.last_event_hash == current.last_event_hash
    ):
        return False
    ignored = {"sequence", "last_event_hash", *_APPEND_ONLY_AUTHORITY_FIELDS}
    if current.model_dump(exclude=ignored) != incoming.model_dump(exclude=ignored):
        return False
    for field in _APPEND_ONLY_AUTHORITY_FIELDS:
        previous = getattr(current, field)
        extended = getattr(incoming, field)
        if extended[: len(previous)] != previous:
            return False
    # The signed snapshot advanced the event chain at the same state revision
    # and every folded field is identical or append-only extended. This
    # includes pure observation events (node checkpoints, rejected
    # candidates), which the Harness appends while a run is RUNNING; refusing
    # them made every observed production run unresumable.
    return True


class LangGraphExecutionBackend:
    """Disposable projection driven only by verified committed Harness state."""

    def __init__(self, **legacy_trust_arguments: object) -> None:
        if legacy_trust_arguments:
            raise InvalidExecutionInputError(
                "execution trust is module-pinned and accepts no constructor arguments"
            )
        pinned_keys = _validated_pinned_public_keys(_PINNED_PUBLIC_KEYS)
        pinned_digest = _trust_config_digest(pinned_keys)
        if pinned_digest != _EXPECTED_TRUST_CONFIG_DIGEST:
            raise InvalidExecutionInputError("pinned execution trust config mismatch")
        verifier = _load_pinned_execution_receipt_verifier()
        if (
            type(verifier) is not ExecutionReceiptVerifier
            or getattr(verifier, "_factory_capability", None)
            is not _VERIFIER_FACTORY_CAPABILITY
            or getattr(verifier, "_config_digest", None) != pinned_digest
            or dict(getattr(verifier, "_keys", {})) != dict(pinned_keys)
        ):
            raise InvalidExecutionInputError(
                "module-pinned execution verifier provenance is invalid"
            )
        self._authority_verifier = verifier
        self._graph = _build_projection_graph()
        self._state_machine = GlobalTaskStateMachine()
        self._lock = RLock()
        self._handles: dict[str, ExecutionHandle] = {}
        self._plans: dict[str, HarnessPlan] = {}
        self._views: dict[str, HarnessSessionView] = {}
        self._snapshots: dict[str, CommittedExecutionSnapshot] = {}
        self._applied_idempotency_keys: dict[str, set[str]] = {}
        self._cancelled_run_ids: set[str] = set()
        self._pending_registrations: dict[
            str,
            tuple[
                RegistrationPreparation,
                HarnessPlan,
                HarnessSessionView,
                IssuerTrustDescriptor,
            ],
        ] = {}
        self._consumed_registrations: dict[
            str, tuple[RegistrationPreparation, str]
        ] = {}

    def _verify_authority(self, value: ContractModel) -> ContractModel:
        fresh_before = _fresh_contract(
            value,
            type(value),
            UnverifiedExecutionReceiptError,
            "commit authority contract is invalid",
        )
        payload = _canonical_bytes(fresh_before)
        try:
            verified = self._authority_verifier.verify(
                cast(
                    CommittedExecutionSnapshot | CommittedTransitionReceipt,
                    fresh_before,
                )
            )
        except Exception as error:
            raise UnverifiedExecutionReceiptError("commit authority verification failed") from error
        if type(verified) is not bool or not verified:
            raise UnverifiedExecutionReceiptError("commit authority was not verified")
        fresh_after = _fresh_contract(
            fresh_before,
            type(fresh_before),
            UnverifiedExecutionReceiptError,
            "commit authority changed during verification",
        )
        if _canonical_bytes(fresh_after) != payload:
            raise UnverifiedExecutionReceiptError(
                "commit authority changed during verification"
            )
        return fresh_after

    def _validated_snapshot(self, plan: HarnessPlan, view: HarnessSessionView, snapshot: CommittedExecutionSnapshot) -> tuple[HarnessPlan, HarnessSessionView, CommittedExecutionSnapshot]:
        plan, view = _validate_plan_view(plan, view)
        snapshot = _fresh_snapshot(snapshot)
        matches = (
            snapshot.run_id == plan.run_id == view.run_id
            and snapshot.trace_id == plan.trace_id == view.trace_id
            and snapshot.plan_id == plan.plan_id
            and snapshot.plan_revision == plan.revision == view.plan_revision
            and snapshot.plan_digest == canonical_plan_digest(plan)
            and snapshot.sequence == view.sequence
            and snapshot.state_revision == view.state_revision
            and snapshot.view_digest == canonical_view_digest(view)
            and snapshot.event_head_hash == view.last_event_hash
            and snapshot.folded_view == view
        )
        if not matches:
            raise UnverifiedExecutionReceiptError("snapshot does not bind the plan and folded view")
        snapshot = cast(CommittedExecutionSnapshot, self._verify_authority(snapshot))
        return plan, view, snapshot

    def prepare_registration(
        self,
        plan: HarnessPlan,
        provisional_view: HarnessSessionView,
        issuer_trust_descriptor: IssuerTrustDescriptor,
    ) -> RegistrationPreparation:
        plan = _fresh_plan(plan)
        provisional_view = _fresh_view(provisional_view)
        issuer = _fresh_issuer_descriptor(issuer_trust_descriptor)
        expected_provisional = HarnessSessionView(
            plan_revision=plan.revision,
            run_id=plan.run_id,
            trace_id=plan.trace_id,
        )
        if provisional_view != expected_provisional:
            raise RegistrationPreparationError(
                "registration preparation requires an exact pre-event folded view"
            )
        pinned_keys = self._authority_verifier._keys
        if (
            issuer.trust_version != _TRUST_VERSION
            or issuer.trust_config_digest
            != self._authority_verifier.config_digest
            or issuer.key_id not in pinned_keys
        ):
            raise RegistrationPreparationError(
                "issuer descriptor is incompatible with pinned execution trust"
            )
        preparation = RegistrationPreparation(
            token_id=secrets.token_hex(32),
            run_id=plan.run_id,
            trace_id=plan.trace_id,
            plan_id=plan.plan_id,
            plan_digest=canonical_plan_digest(plan),
            plan_revision=plan.revision,
            provisional_view_digest=canonical_view_digest(provisional_view),
            provisional_sequence=provisional_view.sequence,
            provisional_state_revision=provisional_view.state_revision,
            issuer=issuer,
        )
        with self._lock:
            if plan.run_id in self._cancelled_run_ids:
                raise CancelledExecutionError(
                    "cancelled execution cannot prepare registration"
                )
            if plan.run_id in self._handles or any(
                pending[0].run_id == plan.run_id
                for pending in self._pending_registrations.values()
            ):
                raise RegistrationPreparationError(
                    "run already has an execution or pending registration"
                )
            self._pending_registrations[preparation.token_id] = (
                preparation,
                plan,
                provisional_view,
                issuer,
            )
            return preparation

    def commit_registration(
        self,
        token: RegistrationPreparation,
        signed_committed_snapshot: CommittedExecutionSnapshot,
    ) -> ExecutionHandle:
        token = _fresh_registration_token(token)
        snapshot = _fresh_snapshot(signed_committed_snapshot)
        with self._lock:
            pending = self._pending_registrations.get(token.token_id)
            if pending is None:
                consumed = self._consumed_registrations.get(token.token_id)
                if consumed is not None and consumed[0] == token:
                    raise RegistrationTokenConsumedError(
                        "registration token was already consumed"
                    )
                raise RegistrationTokenMismatchError(
                    "registration token is not active in this backend"
                )
            if pending[0] != token:
                raise RegistrationTokenMismatchError(
                    "registration token binding does not match active preparation"
                )
            _, plan, provisional_view, issuer = pending
            if token.run_id in self._cancelled_run_ids:
                raise CancelledExecutionError(
                    "cancelled execution cannot commit registration"
                )
            if token.run_id in self._handles:
                raise RegistrationPreparationError(
                    "run already has an execution handle"
                )

        if snapshot.trust_key_id != issuer.key_id:
            raise RegistrationPreparationError(
                "committed snapshot signer differs from prepared issuer"
            )
        committed_view = snapshot.folded_view
        if committed_view is None:
            raise RegistrationPreparationError(
                "registration commit snapshot must embed its committed folded view"
            )
        _, committed_view, snapshot = self._validated_snapshot(
            plan, committed_view, snapshot
        )
        if (
            committed_view.sequence <= provisional_view.sequence
            or committed_view.state_revision < provisional_view.state_revision
        ):
            raise RegistrationPreparationError(
                "committed snapshot does not advance the provisional fold"
            )
        handle = _handle_from_view(plan, committed_view)

        with self._lock:
            current = self._pending_registrations.get(token.token_id)
            if current != pending:
                raise RegistrationTokenMismatchError(
                    "registration preparation changed during commit verification"
                )
            if token.run_id in self._cancelled_run_ids:
                raise CancelledExecutionError(
                    "execution was cancelled during registration commit"
                )
            if token.run_id in self._handles:
                raise RegistrationPreparationError(
                    "run was registered during commit verification"
                )
            self._handles[token.run_id] = handle
            self._plans[token.run_id] = plan
            self._views[token.run_id] = committed_view
            self._snapshots[token.run_id] = snapshot
            self._applied_idempotency_keys[token.run_id] = set(
                committed_view.applied_idempotency_keys
            )
            del self._pending_registrations[token.token_id]
            self._consumed_registrations[token.token_id] = (token, "committed")
            return handle

    def rollback_registration(self, token: RegistrationPreparation) -> None:
        token = _fresh_registration_token(token)
        with self._lock:
            pending = self._pending_registrations.get(token.token_id)
            if pending is not None:
                if pending[0] != token:
                    raise RegistrationTokenMismatchError(
                        "registration token binding does not match active preparation"
                    )
                del self._pending_registrations[token.token_id]
                self._consumed_registrations[token.token_id] = (
                    token,
                    "rolled_back",
                )
                return
            consumed = self._consumed_registrations.get(token.token_id)
            if consumed is None or consumed[0] != token:
                raise RegistrationTokenMismatchError(
                    "registration token is not known to this backend"
                )
            if consumed[1] == "rolled_back":
                return
            raise RegistrationTokenConsumedError(
                "committed registration cannot be rolled back"
            )

    def register(self, plan: HarnessPlan, view: HarnessSessionView, committed_snapshot: CommittedExecutionSnapshot) -> ExecutionHandle:
        plan, view, committed_snapshot = self._validated_snapshot(plan, view, committed_snapshot)
        handle = _handle_from_view(plan, view)
        with self._lock:
            if plan.run_id in self._cancelled_run_ids:
                raise CancelledExecutionError("cancelled execution cannot be registered")
            if any(
                pending[0].run_id == plan.run_id
                for pending in self._pending_registrations.values()
            ):
                raise ExecutionRegistrationError(
                    "pending create registration must commit its active token"
                )
            existing = self._handles.get(plan.run_id)
            if existing is not None:
                if existing == handle and self._plans.get(plan.run_id) == plan and self._views.get(plan.run_id) == view and self._snapshots.get(plan.run_id) == committed_snapshot:
                    return existing
                raise ExecutionRegistrationError("run is already registered differently")
            self._handles[plan.run_id] = handle
            self._plans[plan.run_id] = plan
            self._views[plan.run_id] = view
            self._snapshots[plan.run_id] = committed_snapshot
            self._applied_idempotency_keys[plan.run_id] = set(view.applied_idempotency_keys)
            return handle

    @staticmethod
    def _authorization(transition: HarnessTransition, view: HarnessSessionView) -> RunTransitionEvidence | WorkItemTransitionAuthorization | AttemptTransitionAuthorization:
        matching = [record for record in view.transition_authorities if (
            record.run_id == transition.run_id
            and record.trace_id == transition.trace_id
            and record.entity_kind == transition.entity_kind
            and record.entity_id == transition.entity_id
            and record.from_state == transition.from_state
            and record.to_state == transition.to_state
            and record.expected_state_revision == transition.expected_state_revision
            and record.plan_revision == transition.plan_revision
            and record.reason_code == transition.reason_code
            and record.idempotency_key == transition.idempotency_key
            and record.lease_epoch == transition.lease_epoch
            and record.fencing_token_digest == transition.fencing_token_digest
        )]
        if len(matching) != 1:
            raise InvalidCommittedTransitionError("exactly one committed authority record must identify the transition")
        record: TransitionAuthorityRecord = matching[0]
        common: dict[str, object] = {
            "run_id": record.run_id,
            "trace_id": record.trace_id,
            "entity_id": record.entity_id,
            "expected_state_revision": record.expected_state_revision,
            "plan_revision": record.plan_revision,
            "dependency_versions": record.dependency_versions,
        }
        if transition.entity_kind == "run":
            return RunTransitionEvidence(**common)
        leased = {
            **common,
            "reservation_id": record.reservation_id,
            "grant_id": record.grant_id,
            "lease_epoch": record.lease_epoch,
            "fencing_token_digest": record.fencing_token_digest,
        }
        if transition.entity_kind == "work_item":
            return WorkItemTransitionAuthorization(**leased)
        return AttemptTransitionAuthorization(**leased)

    @staticmethod
    def _validate_entity_ownership(plan: HarnessPlan, view: HarnessSessionView, transition: HarnessTransition) -> None:
        work_item_ids = {item.work_item_id for item in plan.work_items}
        if transition.entity_kind == "run":
            if transition.entity_id != plan.run_id:
                raise ExecutionIdentityError("run transition entity is foreign")
            return
        if transition.entity_kind == "work_item":
            if transition.entity_id not in work_item_ids:
                raise ExecutionIdentityError("work item is not owned by the plan")
            return
        owners = [owner for owner in view.attempt_work_item_owners if owner.attempt_id == transition.entity_id]
        if len(owners) != 1:
            raise ExecutionIdentityError("attempt has no unique committed owner")
        owner: AttemptWorkItemOwnershipRecord = owners[0]
        if owner.run_id != plan.run_id or owner.trace_id != plan.trace_id or owner.plan_revision != plan.revision or owner.work_item_id not in work_item_ids:
            raise ExecutionIdentityError("attempt ownership is foreign to the plan")

    def apply_committed_transition(self, handle: ExecutionHandle, transition: HarnessTransition, pre_view: HarnessSessionView, post_view: HarnessSessionView, receipt: CommittedTransitionReceipt) -> ExecutionHandle:
        handle = _fresh_handle(handle)
        transition = _fresh_transition(transition)
        with self._lock:
            if handle.run_id in self._cancelled_run_ids:
                raise CancelledExecutionError("cancelled execution cannot project transitions")
            current = self._handles.get(handle.run_id)
            if current is None or current != handle:
                raise ExecutionHandleMismatchError("execution handle is stale, forged, or unknown")
            applied = self._applied_idempotency_keys[handle.run_id]
            if transition.idempotency_key in applied:
                raise DuplicateExecutionTransitionError("idempotency key was already projected")
            if transition.run_id != handle.run_id or transition.trace_id != handle.trace_id:
                raise ExecutionIdentityError("transition identity does not match execution")
            if transition.plan_revision != handle.plan_revision:
                raise ExecutionPlanMismatchError("transition plan revision does not match")
            if transition.expected_state_revision != handle.state_revision:
                raise StaleExecutionTransitionError("transition revision is stale")
            plan = self._plans[handle.run_id]
            registered_view = self._views[handle.run_id]
            registered_snapshot = self._snapshots[handle.run_id]
            registered_applied = frozenset(applied)

        # RSA verification, state-machine validation, and disposable projection
        # are pure and deliberately run without the backend lock.
        pre_view = _fresh_view(pre_view)
        post_view = _fresh_view(post_view)
        receipt = _fresh_receipt(receipt)
        _, pre_view, pre_snapshot = self._validated_snapshot(plan, pre_view, receipt.pre)
        _, post_view, post_snapshot = self._validated_snapshot(plan, post_view, receipt.post)
        receipt = cast(CommittedTransitionReceipt, self._verify_authority(receipt))
        if canonical_transition_digest(transition) != receipt.transition_digest:
            raise InvalidCommittedTransitionError("receipt identifies another transition")
        if registered_view != pre_view or registered_snapshot != pre_snapshot or pre_snapshot.state_revision != handle.state_revision:
            raise StaleExecutionTransitionError("receipt pre-state is not registered authority")
        self._validate_entity_ownership(plan, pre_view, transition)
        authorization = self._authorization(transition, pre_view)
        try:
            expected_post = self._state_machine.apply(transition, pre_view, authorization=authorization)
        except StateMachineError as error:
            raise InvalidCommittedTransitionError("transition is illegal for authoritative pre-state") from error
        if expected_post.model_dump(exclude={"last_event_hash"}) != post_view.model_dump(exclude={"last_event_hash"}):
            raise InvalidCommittedTransitionError("post fold differs from state-machine result")

        target = post_view.run_state.value if transition.entity_kind == "run" and post_view.run_state is not None else transition.to_state
        route = _ValidatedRoute(target, _ROUTE_CAPABILITY)
        try:
            projected = self._graph.invoke({"validated_route": route})
        except UncommittedTransitionError:
            raise
        except Exception as error:
            raise ExecutionProjectionError("LangGraph failed to project route") from error
        routed_state = projected.get("routed_state")
        if routed_state != target:
            raise ExecutionProjectionError("LangGraph projected inconsistent target")
        advanced = ExecutionHandle(
            run_id=handle.run_id,
            trace_id=handle.trace_id,
            plan_id=handle.plan_id,
            plan_revision=handle.plan_revision,
            state_revision=post_view.state_revision,
            routed_state=routed_state,
            cancelled=False,
        )

        with self._lock:
            if handle.run_id in self._cancelled_run_ids:
                raise CancelledExecutionError(
                    "execution was cancelled during transition verification"
                )
            applied = self._applied_idempotency_keys[handle.run_id]
            if transition.idempotency_key in applied:
                raise DuplicateExecutionTransitionError(
                    "idempotency key was projected during verification"
                )
            if (
                self._handles.get(handle.run_id) != handle
                or self._plans.get(handle.run_id) != plan
                or self._views.get(handle.run_id) != pre_view
                or self._snapshots.get(handle.run_id) != pre_snapshot
                or frozenset(applied) != registered_applied
            ):
                raise StaleExecutionTransitionError(
                    "execution authority changed during transition verification"
                )
            self._handles[handle.run_id] = advanced
            self._views[handle.run_id] = post_view
            self._snapshots[handle.run_id] = post_snapshot
            applied.add(transition.idempotency_key)
            return advanced

    def resume(self, plan: HarnessPlan, folded_view: HarnessSessionView, committed_snapshot: CommittedExecutionSnapshot, *, disposable_checkpoint: object | None = None) -> ExecutionHandle:
        # Disposable checkpoints are intentionally unread and non-authoritative.
        plan, folded_view, committed_snapshot = self._validated_snapshot(plan, folded_view, committed_snapshot)
        handle = _handle_from_view(plan, folded_view)
        incoming_keys = set(folded_view.applied_idempotency_keys)
        with self._lock:
            if plan.run_id in self._cancelled_run_ids:
                raise CancelledExecutionError("cancelled execution cannot be resumed")
            existing_plan = self._plans.get(plan.run_id)
            if existing_plan is None:
                self._plans[plan.run_id] = plan
                self._views[plan.run_id] = folded_view
                self._snapshots[plan.run_id] = committed_snapshot
                self._handles[plan.run_id] = handle
                self._applied_idempotency_keys[plan.run_id] = incoming_keys
                return handle
            if existing_plan != plan:
                raise ExecutionPlanMismatchError("resume plan differs from registered plan")
            current = self._handles[plan.run_id]
            current_view = self._views[plan.run_id]
            current_snapshot = self._snapshots[plan.run_id]
            current_keys = self._applied_idempotency_keys[plan.run_id]
            if folded_view.state_revision < current_view.state_revision:
                raise StaleExecutionSnapshotError("resume snapshot is older than authority")
            if folded_view.state_revision == current_view.state_revision:
                if (
                    folded_view == current_view
                    and committed_snapshot == current_snapshot
                    and incoming_keys == current_keys
                ):
                    return current
                if not _is_same_revision_authority_extension(
                    current_view, folded_view
                ):
                    raise StaleExecutionSnapshotError(
                        "same-revision snapshot is not an append-only authority extension"
                    )
                self._views[plan.run_id] = folded_view
                self._snapshots[plan.run_id] = committed_snapshot
                return current
            if folded_view.sequence <= current_view.sequence or committed_snapshot.event_head_hash == current_snapshot.event_head_hash or not current_keys.issubset(incoming_keys):
                raise StaleExecutionSnapshotError("new snapshot is not a monotonic extension")
            self._handles[plan.run_id] = handle
            self._views[plan.run_id] = folded_view
            self._snapshots[plan.run_id] = committed_snapshot
            self._applied_idempotency_keys[plan.run_id] = incoming_keys
            return handle

    def cancel(self, run_id: str) -> None:
        if type(run_id) is not str:
            raise InvalidExecutionInputError("run identifier must be a strict string")
        normalized = run_id.strip()
        if not normalized or len(normalized) > 256:
            raise InvalidExecutionInputError("run identifier must be nonblank and at most 256 characters")
        with self._lock:
            current = self._handles.get(normalized)
            if current is None or normalized in self._cancelled_run_ids:
                return
            self._handles[normalized] = ExecutionHandle(
                run_id=current.run_id,
                trace_id=current.trace_id,
                plan_id=current.plan_id,
                plan_revision=current.plan_revision,
                state_revision=current.state_revision,
                routed_state=current.routed_state,
                cancelled=True,
            )
            self._cancelled_run_ids.add(normalized)
