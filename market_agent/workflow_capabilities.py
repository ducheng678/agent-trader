"""Short-lived, least-privilege authority grants for workflow adapters."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from hashlib import sha256
import hmac
import json
import math
import re
import secrets
import time
from threading import RLock
from typing import Callable, Literal, NoReturn, Protocol

from pydantic import Field, StrictFloat, model_validator

from market_agent.workflow_contracts import ContractModel, ShortText


CapabilityKind = Literal["read", "tool", "state_write", "service"]
CapabilityIds = tuple[ShortText, ...]
_MAX_GRANT_SECONDS = 300.0
_RESERVED_AUTHORITY = frozenset(
    {
        "audit",
        "audit.write",
        "audit.read",
        "durable_memory",
        "durable_memory.read",
        "durable_memory.write",
        "exchange",
        "exchange.read",
        "exchange.trade",
        "queue",
        "queue.read",
        "queue.write",
    }
)
_STATE_WRITE_PREFIXES = ("invocation.", "ephemeral.")
Clock = Callable[[], float]


def _is_reserved_authority(value: str) -> bool:
    if type(value) is not str:
        return True
    segments = tuple(part for part in re.split(r"[-._:/\\\\]+", value.casefold()) if part)
    return any(
        segments[:len(reserved_parts)] == reserved_parts
        for reserved_parts in (
            tuple(part for part in re.split(r"[._]+", reserved) if part)
            for reserved in _RESERVED_AUTHORITY
        )
    )


def _validate_ids(values: CapabilityIds, field_name: str) -> CapabilityIds:
    if len(values) != len(set(values)):
        raise ValueError(f"{field_name} must be unique")
    for value in values:
        if _is_reserved_authority(value):
            raise ValueError(f"{field_name} cannot grant reserved authority")
    return values


class CapabilityScope(ContractModel):
    actor_id: ShortText
    task_id: ShortText
    tenant_id: ShortText
    trace_id: ShortText


class CapabilityGrant(ContractModel):
    grant_id: ShortText
    credential: ShortText
    scope: CapabilityScope
    issued_at: StrictFloat
    expires_at: StrictFloat
    readable_resources: CapabilityIds = Field(default_factory=tuple, max_length=64)
    tool_capabilities: CapabilityIds = Field(default_factory=tuple, max_length=32)
    writable_state_keys: CapabilityIds = Field(default_factory=tuple, max_length=16)
    service_capabilities: CapabilityIds = Field(default_factory=tuple, max_length=16)

    @model_validator(mode="after")
    def validate_grant(self) -> CapabilityGrant:
        if not math.isfinite(self.issued_at) or not math.isfinite(self.expires_at):
            raise ValueError("grant times must be finite")
        duration = self.expires_at - self.issued_at
        if duration <= 0.0 or duration > _MAX_GRANT_SECONDS:
            raise ValueError("grant lifetime is outside the permitted bound")
        _validate_ids(self.readable_resources, "readable resources")
        _validate_ids(self.tool_capabilities, "tool capabilities")
        _validate_ids(self.service_capabilities, "service capabilities")
        _validate_ids(self.writable_state_keys, "writable state keys")
        if any(not value.startswith(_STATE_WRITE_PREFIXES) for value in self.writable_state_keys):
            raise ValueError("state writes are limited to invocation or ephemeral state")
        return self


class CapabilityDenial(ContractModel):
    code: ShortText
    kind: CapabilityKind
    resource: ShortText
    scope: CapabilityScope
    grant_id: ShortText | None = None


class CapabilityDeniedError(PermissionError):
    def __init__(self, denial: CapabilityDenial) -> None:
        self.denial = denial
        super().__init__(f"capability denied: {denial.code}")


@dataclass(frozen=True, slots=True)
class CapabilityAuthorization:
    grant_id: str
    kind: CapabilityKind
    resource: str
    scope: CapabilityScope
    authorized_at: float
    expires_at: float


ADMIN_TASK_ID = "admin-api"
_NONCE_PATTERN = re.compile(r"^[A-Za-z0-9_-]{16,128}$")


class NonceStore(Protocol):
    """Records single-use nonces. ``consume`` is True only the first time a nonce is seen."""

    def consume(self, nonce: str, *, ttl_seconds: float) -> bool:
        ...


class InMemoryNonceStore:
    """Process-local nonce store with expiry; use a shared store (Redis) with several workers."""

    def __init__(self, *, clock: Clock = time.time, max_entries: int = 100000) -> None:
        self._clock = clock
        self._used: dict[str, float] = {}
        self._lock = RLock()
        self._max_entries = max_entries

    def consume(self, nonce: str, *, ttl_seconds: float) -> bool:
        now = float(self._clock())
        with self._lock:
            if len(self._used) >= self._max_entries or len(self._used) % 256 == 0:
                for key in [key for key, expiry in self._used.items() if expiry <= now]:
                    del self._used[key]
            expiry = self._used.get(nonce)
            if expiry is not None and expiry > now:
                return False
            if len(self._used) >= self._max_entries:
                # Full of live nonces: refuse rather than forget one (fail closed).
                return False
            self._used[nonce] = now + max(1.0, float(ttl_seconds))
            return True


def valid_admin_nonce(nonce: object) -> bool:
    return type(nonce) is str and bool(_NONCE_PATTERN.fullmatch(nonce))


def admin_capability_scope(*, principal: str, tenant_id: str, nonce: str) -> CapabilityScope:
    """The scope an admin capability is minted for and checked against.

    The capability is bound to the authenticated API principal, the tenant and
    a caller-chosen nonce (carried in the scope's ``trace_id`` slot). The API
    accepts each nonce once, so a captured capability cannot be replayed.
    Mint one with ``SignedCapabilityVerifier(secret).issue(scope=admin_capability_scope(...),
    actions=("workflow.cancel",), ttl_seconds=120)`` and send it as
    ``X-Admin-Capability`` together with ``X-Admin-Nonce: <nonce>``.
    """
    if not valid_admin_nonce(nonce):
        raise ValueError("admin nonce must be 16-128 characters of [A-Za-z0-9_-]")
    return CapabilityScope(actor_id=principal, task_id=ADMIN_TASK_ID, tenant_id=tenant_id, trace_id=nonce)


class SignedCapabilityVerifier:
    """Small stateless verifier for host-issued administrative capabilities.

    The API never treats the bearer API token as an admin authority.  A host
    explicitly mints a short-lived, tenant/trace-bound token and the verifier
    checks its signature, scope, action and expiry on every request.  This is
    deliberately provider-neutral; a deployment may replace it with a KMS
    backed issuer without changing the API contract.
    """

    _MAX_TOKEN_BYTES = 4096

    def __init__(self, secret: str, *, clock: Clock = time.time) -> None:
        if type(secret) is not str or len(secret.encode("utf-8")) < 32:
            raise ValueError("admin capability secret must be at least 32 bytes")
        self._secret = secret.encode("utf-8")
        self._clock = clock

    def issue(self, *, scope: CapabilityScope, actions: tuple[str, ...], ttl_seconds: float) -> str:
        if type(scope) is not CapabilityScope:
            raise TypeError("capability scope must be an exact CapabilityScope")
        if not actions or len(actions) != len(set(actions)):
            raise ValueError("admin capability actions must be non-empty and unique")
        if any(_is_reserved_authority(action) for action in actions):
            raise ValueError("admin capability actions cannot use reserved authorities")
        if not math.isfinite(ttl_seconds) or not 0.0 < ttl_seconds <= _MAX_GRANT_SECONDS:
            raise ValueError("admin capability lifetime is outside the permitted bound")
        now = float(self._clock())
        if not math.isfinite(now):
            raise ValueError("capability clock returned an invalid time")
        payload = {
            "scope": scope.model_dump(mode="json"),
            "actions": tuple(sorted(actions)),
            "iat": now,
            "exp": now + ttl_seconds,
        }
        body = _b64(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return body + "." + _b64(hmac.new(self._secret, body.encode("ascii"), sha256).digest())

    def authorize(self, token: str, *, scope: CapabilityScope, action: str) -> CapabilityAuthorization:
        if type(scope) is not CapabilityScope or type(action) is not str or not action.strip():
            raise CapabilityDeniedError(CapabilityDenial(
                code="invalid_admin_capability", kind="service", resource=str(action), scope=scope,
            ))
        if type(token) is not str or len(token.encode("utf-8")) > self._MAX_TOKEN_BYTES:
            raise CapabilityDeniedError(CapabilityDenial(
                code="invalid_admin_capability", kind="service", resource=action, scope=scope,
            ))
        try:
            body, signature = token.split(".", 1)
            expected = hmac.new(self._secret, body.encode("ascii"), sha256).digest()
            if not hmac.compare_digest(_unb64(signature), expected):
                raise ValueError
            payload = json.loads(_unb64(body).decode("utf-8"))
            issued_scope = CapabilityScope.model_validate(payload["scope"])
            actions = tuple(payload["actions"])
            issued_at, expires_at = float(payload["iat"]), float(payload["exp"])
        except Exception as error:
            raise CapabilityDeniedError(CapabilityDenial(
                code="invalid_admin_capability", kind="service", resource=action, scope=scope,
            )) from error
        now = float(self._clock())
        if (issued_scope != scope or action not in actions or not math.isfinite(now)
                or now < issued_at or now >= expires_at or expires_at - issued_at > _MAX_GRANT_SECONDS):
            raise CapabilityDeniedError(CapabilityDenial(
                code="admin_capability_scope_or_expiry", kind="service", resource=action,
                scope=scope,
            ))
        return CapabilityAuthorization(
            grant_id=sha256(token.encode("utf-8")).hexdigest(), kind="service", resource=action,
            scope=scope, authorized_at=now, expires_at=expires_at,
        )

    def authorize_admin(self, token: str, *, principal: str, tenant_id: str, nonce: str, action: str,
                        nonce_store: NonceStore) -> CapabilityAuthorization:
        """Verify an admin capability bound to ``principal`` and a single-use ``nonce``.

        The nonce is consumed only after the signature, scope, action and expiry
        checks pass, and is remembered until the capability expires.
        """
        placeholder = CapabilityScope(actor_id=str(principal or "unknown"), task_id=ADMIN_TASK_ID,
                                      tenant_id=str(tenant_id or "unknown"), trace_id="invalid-nonce")
        if not valid_admin_nonce(nonce):
            raise CapabilityDeniedError(CapabilityDenial(
                code="invalid_admin_nonce", kind="service", resource=str(action) or "invalid", scope=placeholder,
            ))
        scope = admin_capability_scope(principal=principal, tenant_id=tenant_id, nonce=nonce)
        authorization = self.authorize(token, scope=scope, action=action)
        ttl = max(1.0, authorization.expires_at - authorization.authorized_at)
        if not nonce_store.consume(f"admin:{tenant_id}:{nonce}", ttl_seconds=ttl):
            raise CapabilityDeniedError(CapabilityDenial(
                code="admin_nonce_replayed", kind="service", resource=action, scope=scope,
            ))
        return authorization


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _unb64(value: str) -> bytes:
    if type(value) is not str or not value or len(value) > 4096:
        raise ValueError("invalid capability encoding")
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


CredentialFactory = Callable[[], str]


class CapabilityIssuer:
    """Host-owned issuer; only grants issued by this instance may authorize work."""

    def __init__(
        self,
        *,
        clock: Clock,
        credential_factory: CredentialFactory | None = None,
        maximum_grant_seconds: float = _MAX_GRANT_SECONDS,
    ) -> None:
        if not math.isfinite(maximum_grant_seconds) or not 0.0 < maximum_grant_seconds <= _MAX_GRANT_SECONDS:
            raise ValueError("maximum grant lifetime is outside the permitted bound")
        self._clock = clock
        self._credential_factory = credential_factory or (lambda: secrets.token_urlsafe(32))
        self._maximum_grant_seconds = maximum_grant_seconds
        self._active: dict[str, tuple[str, CapabilityGrant]] = {}
        self._lock = RLock()

    def issue(
        self,
        *,
        scope: CapabilityScope,
        ttl_seconds: float,
        readable_resources: CapabilityIds = (),
        tool_capabilities: CapabilityIds = (),
        writable_state_keys: CapabilityIds = (),
        service_capabilities: CapabilityIds = (),
    ) -> CapabilityGrant:
        if type(scope) is not CapabilityScope:
            raise TypeError("capability scope must be an exact CapabilityScope")
        if not math.isfinite(ttl_seconds) or not 0.0 < ttl_seconds <= self._maximum_grant_seconds:
            raise ValueError("grant lifetime is outside the issuer policy")
        now = self._now()
        credential = self._credential_factory()
        if type(credential) is not str or not credential.strip():
            raise ValueError("credential factory returned an invalid credential")
        grant = CapabilityGrant(
            grant_id=secrets.token_urlsafe(18),
            credential=credential,
            scope=scope,
            issued_at=now,
            expires_at=now + ttl_seconds,
            readable_resources=readable_resources,
            tool_capabilities=tool_capabilities,
            writable_state_keys=writable_state_keys,
            service_capabilities=service_capabilities,
        )
        frozen = self._copy_grant(grant)
        with self._lock:
            self._active[frozen.grant_id] = (self._credential_digest(frozen.credential), frozen)
        return frozen

    def revoke(self, grant: CapabilityGrant) -> None:
        if type(grant) is not CapabilityGrant:
            raise TypeError("grant must be an exact CapabilityGrant")
        with self._lock:
            self._active.pop(grant.grant_id, None)

    def authorize_read(self, grant: CapabilityGrant, *, scope: CapabilityScope, resource: str) -> CapabilityAuthorization:
        return self._authorize(grant, scope=scope, kind="read", resource=resource)

    def authorize_tool(self, grant: CapabilityGrant, *, scope: CapabilityScope, tool: str) -> CapabilityAuthorization:
        return self._authorize(grant, scope=scope, kind="tool", resource=tool)

    def authorize_state_write(self, grant: CapabilityGrant, *, scope: CapabilityScope, state_key: str) -> CapabilityAuthorization:
        return self._authorize(grant, scope=scope, kind="state_write", resource=state_key)

    def authorize_service_request(self, grant: CapabilityGrant, *, scope: CapabilityScope, service: str) -> CapabilityAuthorization:
        return self._authorize(grant, scope=scope, kind="service", resource=service)

    def _authorize(self, grant: CapabilityGrant, *, scope: CapabilityScope, kind: CapabilityKind, resource: str) -> CapabilityAuthorization:
        if type(scope) is not CapabilityScope:
            raise TypeError("authorization scope must be an exact CapabilityScope")
        if type(resource) is not str or not resource.strip():
            return self._deny("invalid_resource", kind, str(resource), scope, None)
        if _is_reserved_authority(resource):
            return self._deny("reserved_authority", kind, resource, scope, getattr(grant, "grant_id", None))
        if kind == "state_write" and not resource.startswith(_STATE_WRITE_PREFIXES):
            return self._deny("state_write_outside_ephemeral_scope", kind, resource, scope, getattr(grant, "grant_id", None))
        if type(grant) is not CapabilityGrant:
            return self._deny("unissued_grant", kind, resource, scope, None)
        try:
            candidate = self._copy_grant(grant)
        except Exception:
            return self._deny("invalid_grant", kind, resource, scope, grant.grant_id)
        now = self._now()
        with self._lock:
            active = self._active.get(candidate.grant_id)
        if active is None:
            return self._deny("revoked_or_unknown_grant", kind, resource, scope, candidate.grant_id)
        credential_digest, issued = active
        if not secrets.compare_digest(credential_digest, self._credential_digest(candidate.credential)) or candidate != issued:
            return self._deny("grant_integrity_mismatch", kind, resource, scope, candidate.grant_id)
        if candidate.scope != scope:
            return self._deny("scope_mismatch", kind, resource, scope, candidate.grant_id)
        if now >= candidate.expires_at:
            return self._deny("grant_expired", kind, resource, scope, candidate.grant_id)
        allowed = {
            "read": candidate.readable_resources,
            "tool": candidate.tool_capabilities,
            "state_write": candidate.writable_state_keys,
            "service": candidate.service_capabilities,
        }[kind]
        if resource not in allowed:
            return self._deny("resource_not_allowlisted", kind, resource, scope, candidate.grant_id)
        return CapabilityAuthorization(
            grant_id=candidate.grant_id,
            kind=kind,
            resource=resource,
            scope=scope,
            authorized_at=now,
            expires_at=candidate.expires_at,
        )

    @staticmethod
    def _copy_grant(grant: CapabilityGrant) -> CapabilityGrant:
        return CapabilityGrant.model_validate(grant.model_dump(mode="python"))

    @staticmethod
    def _credential_digest(credential: str) -> str:
        return sha256(credential.encode("utf-8")).hexdigest()

    def _now(self) -> float:
        value = self._clock()
        if type(value) not in (int, float) or isinstance(value, bool) or not math.isfinite(value):
            raise ValueError("clock returned an invalid time")
        return float(value)

    @staticmethod
    def _deny(code: str, kind: CapabilityKind, resource: str, scope: CapabilityScope, grant_id: str | None) -> NoReturn:
        raise CapabilityDeniedError(CapabilityDenial(
            code=code, kind=kind, resource=resource or "invalid", scope=scope, grant_id=grant_id,
        ))
