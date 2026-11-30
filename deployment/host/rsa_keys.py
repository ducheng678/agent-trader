"""Minimal RSA-2048 key handling for the reference Harness host.

Pure standard library (the repository does not depend on ``cryptography``):

* read an RSA private key PEM (PKCS#1 ``RSA PRIVATE KEY`` or unencrypted
  PKCS#8 ``PRIVATE KEY``);
* write PKCS#1 private and SubjectPublicKeyInfo public PEM blocks;
* generate a development key pair;
* sign with RSA PKCS#1 v1.5 / SHA-256, the scheme
  :class:`market_agent.workflow_execution_backend.ExecutionReceiptVerifier`
  verifies.

This is development/staging tooling. Production signs through a key service
(:class:`deployment.host.signers.KmsReceiptSigner`) and never holds private key
bytes in the application process.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import math
import secrets

from market_agent.workflow_execution_backend import (
    _SHA256_DIGEST_INFO_PREFIX,
    der_sequence_items,
    der_top_sequence,
    der_unsigned,
    pem_block,
)

PUBLIC_EXPONENT = 65537
MODULUS_BITS = 2048
_RSA_ALGORITHM = bytes.fromhex("300d06092a864886f70d0101010500")


class KeyMaterialError(ValueError):
    """Key material is malformed, encrypted or not RSA-2048 / e=65537."""


@dataclass(frozen=True)
class RsaPrivateKey:
    modulus: int
    public_exponent: int
    private_exponent: int
    prime_p: int
    prime_q: int

    def __post_init__(self) -> None:
        if (
            self.modulus.bit_length() != MODULUS_BITS
            or self.public_exponent != PUBLIC_EXPONENT
            or self.prime_p * self.prime_q != self.modulus
        ):
            raise KeyMaterialError("receipt signing keys must be RSA-2048 with e=65537")

    @property
    def public_key(self) -> tuple[int, int]:
        return self.modulus, self.public_exponent

    def sign_pkcs1v15_sha256(self, message: bytes) -> str:
        """Lowercase-hex RSA PKCS#1 v1.5 signature over SHA-256(``message``)."""

        size = (self.modulus.bit_length() + 7) // 8
        digest_info = _SHA256_DIGEST_INFO_PREFIX + hashlib.sha256(message).digest()
        encoded = b"\x00\x01" + b"\xff" * (size - len(digest_info) - 3) + b"\x00" + digest_info
        value = int.from_bytes(encoded, "big")
        # CRT: two half-size exponentiations instead of one full-size one.
        p, q, d = self.prime_p, self.prime_q, self.private_exponent
        m1 = pow(value, d % (p - 1), p)
        m2 = pow(value, d % (q - 1), q)
        h = (pow(q, -1, p) * (m1 - m2)) % p
        signature = m2 + h * q
        if pow(signature, self.public_exponent, self.modulus) != value:
            raise KeyMaterialError("RSA signature self-check failed")
        return signature.to_bytes(size, "big").hex()


# --- DER encoding -----------------------------------------------------------


def _der_length(length: int) -> bytes:
    if length < 0x80:
        return bytes((length,))
    raw = length.to_bytes((length.bit_length() + 7) // 8, "big")
    return bytes((0x80 | len(raw),)) + raw


def _der(tag: int, value: bytes) -> bytes:
    return bytes((tag,)) + _der_length(len(value)) + value


def _der_integer(value: int) -> bytes:
    raw = value.to_bytes(max(1, (value.bit_length() + 8) // 8), "big")
    return _der(0x02, raw)


def _pem(label: str, der: bytes) -> str:
    body = base64.b64encode(der).decode("ascii")
    lines = [body[index:index + 64] for index in range(0, len(body), 64)]
    return f"-----BEGIN {label}-----\n" + "\n".join(lines) + f"\n-----END {label}-----\n"


def public_key_pem(public_key: tuple[int, int]) -> str:
    """SubjectPublicKeyInfo PEM (``PUBLIC KEY``) for a trusted-keys file."""

    modulus, exponent = public_key
    pkcs1 = _der(0x30, _der_integer(modulus) + _der_integer(exponent))
    spki = _der(0x30, _RSA_ALGORITHM + _der(0x03, b"\x00" + pkcs1))
    return _pem("PUBLIC KEY", spki)


def private_key_pem(key: RsaPrivateKey) -> str:
    """PKCS#1 ``RSA PRIVATE KEY`` PEM."""

    p, q, d = key.prime_p, key.prime_q, key.private_exponent
    fields = (0, key.modulus, key.public_exponent, d, p, q, d % (p - 1), d % (q - 1), pow(q, -1, p))
    return _pem("RSA PRIVATE KEY", _der(0x30, b"".join(_der_integer(value) for value in fields)))


# --- parsing ------------------------------------------------------------------


def _from_pkcs1(der: bytes) -> RsaPrivateKey:
    items = der_sequence_items(der_top_sequence(der))
    if len(items) < 9:
        raise KeyMaterialError("RSA private key is incomplete")
    values = [der_unsigned(tag, value) for tag, value in items[:9]]
    if values[0] != 0:
        raise KeyMaterialError("only two-prime RSA private keys are supported")
    return RsaPrivateKey(
        modulus=values[1], public_exponent=values[2], private_exponent=values[3],
        prime_p=values[4], prime_q=values[5],
    )


def parse_private_key_pem(pem: str) -> RsaPrivateKey:
    """Read an unencrypted RSA private key (PKCS#1 or PKCS#8 PEM)."""

    try:
        label, der = pem_block(pem)
        if label == "RSA PRIVATE KEY":
            return _from_pkcs1(der)
        if label == "PRIVATE KEY":
            items = der_sequence_items(der_top_sequence(der))
            if (
                len(items) < 3
                or der_unsigned(*items[0]) != 0
                or _der(0x30, items[1][1]) != _RSA_ALGORITHM
                or items[2][0] != 0x04
            ):
                raise KeyMaterialError("PKCS#8 key is not an RSA key")
            return _from_pkcs1(items[2][1])
    except KeyMaterialError:
        raise
    except Exception as error:
        raise KeyMaterialError("RSA private key PEM is malformed") from error
    raise KeyMaterialError(
        f"unsupported private key PEM label {label!r} (encrypted keys are not supported)"
    )


# --- generation ---------------------------------------------------------------


def _probable_prime(candidate: int) -> bool:
    for prime in (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47):
        if candidate % prime == 0:
            return candidate == prime
    odd, powers = candidate - 1, 0
    while odd % 2 == 0:
        odd //= 2
        powers += 1
    for _ in range(40):
        witness = secrets.randbelow(candidate - 3) + 2
        value = pow(witness, odd, candidate)
        if value in (1, candidate - 1):
            continue
        for _ in range(powers - 1):
            value = pow(value, 2, candidate)
            if value == candidate - 1:
                break
        else:
            return False
    return True


def _prime(bits: int) -> int:
    while True:
        candidate = secrets.randbits(bits) | (3 << (bits - 2)) | 1
        if _probable_prime(candidate):
            return candidate


def generate_private_key() -> RsaPrivateKey:
    """Generate a fresh RSA-2048 / e=65537 key (development and staging only)."""

    while True:
        p, q = _prime(MODULUS_BITS // 2), _prime(MODULUS_BITS // 2)
        phi = (p - 1) * (q - 1)
        if p == q or (p * q).bit_length() != MODULUS_BITS or math.gcd(PUBLIC_EXPONENT, phi) != 1:
            continue
        if p < q:
            p, q = q, p
        return RsaPrivateKey(
            modulus=p * q, public_exponent=PUBLIC_EXPONENT,
            private_exponent=pow(PUBLIC_EXPONENT, -1, phi), prime_p=p, prime_q=q,
        )
