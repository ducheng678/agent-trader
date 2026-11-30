"""Backend API hardening primitives (SEC-08).

- **Principals and scopes.** ``MARKET_AGENT_API_TOKENS_FILE`` maps the SHA-256
  of each bearer token to a principal and its scopes::

      {"version": 1,
       "tokens": {"sha256:<hex digest of the token>": {"principal": "ops-console",
                                                     "scopes": ["workflows:read", "workflows:admin"]}}}

  Tokens are never stored, only their digests; lookups compare every digest in
  constant time. Generate an entry with
  ``python -m market_agent.backend.api_security hash-token`` (reads the token
  from stdin). ``"*"`` grants every scope. The legacy single
  ``MARKET_AGENT_API_TOKEN`` is accepted only in development, as principal
  ``admin`` with ``"*"``.
- **Rate limits** per principal and per client IP: an in-process token bucket,
  or a Redis fixed-window counter when ``MARKET_AGENT_REDIS_URL`` is set (so
  every API worker shares the budget). Exceeding it returns 429 with
  ``Retry-After``.
- **Body size limit** (``MARKET_AGENT_API_MAX_BODY_BYTES``): 413 before the
  route reads the body, for both ``Content-Length`` and chunked uploads.
- **Single-use nonces** for admin capabilities (and signed service calls),
  in memory or in Redis (``SET NX EX``).
- **Signed service-to-service calls**: :func:`sign_service_request` /
  :func:`verify_service_request`, HMAC-SHA256 over method, path, timestamp,
  nonce and body digest, with a 5-minute replay window. The backend has no
  HTTP service-to-service calls today (the queue and workers talk through
  PostgreSQL/Redis in-process); any added later must use these.
- **Security audit stream** (``SECURITY_AUDIT_LOG_PATH``): one redacted JSON line
  per request and per denial, read by the Watchtower.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Tuple

from market_agent.ops.structured_logging import redact
from market_agent.security.environment import is_strict
from market_agent.workflow_capabilities import InMemoryNonceStore, NonceStore

SCOPES = frozenset({
    "prompts:read",
    "prompts:admin",
    "tasks:read",
    "tasks:write",
    "workflows:read",
    "workflows:write",
    "workflows:admin",
    "metrics:read",
    "traces:read",
})
ALL_SCOPES = "*"
SERVICE_REPLAY_WINDOW_SECONDS = 300.0


_PROMPT_RELEASE_ID = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def prompt_capability_action(action: str, release_id: str, fraction: float | None = None) -> str:
    """The action an admin capability must name for a prompt-release route.

    ``prompt.<verb>:<release_id>``, and for a canary
    ``prompt.canary:<release_id>:<fraction>`` with the fraction written as
    ``repr(float(fraction))`` (``0.1``, ``0.25``). Mint the capability with
    exactly this action; one minted for another release or fraction is
    refused. ``prompt.rollback`` has no release in its path and stays unbound
    (its target is the recorded previous release).
    """

    if type(release_id) is not str or not _PROMPT_RELEASE_ID.fullmatch(release_id):
        raise ValueError("prompt release ID is invalid")
    bound = f"{action}:{release_id}"
    if fraction is not None:
        value = float(fraction)
        if not math.isfinite(value):
            raise ValueError("canary fraction is invalid")
        bound += f":{value!r}"
    return bound


def strict_environment(environment: str, env: Optional[Mapping[str, str]] = None) -> bool:
    """Whether the backend runs strict (``is_strict``) for its configured ``environment``.

    The settings default (``development`` while ``MARKET_AGENT_ENVIRONMENT``
    is unset) is not an explicit choice, so it counts as unset: strict.
    """
    source = os.environ if env is None else env
    name = str(environment or "").strip().lower()
    if name == "development" and not str(source.get("MARKET_AGENT_ENVIRONMENT", "") or "").strip():
        name = ""
    return is_strict({"MARKET_AGENT_ENVIRONMENT": name, "ENABLE_LIVE_TRADING": str(source.get("ENABLE_LIVE_TRADING", "") or "")})


def is_development(environment: str) -> bool:
    """Relaxed backend: an explicit dev/test environment with live trading off."""
    return not strict_environment(environment)


def hash_token(token: str) -> str:
    return "sha256:" + hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Principal:
    name: str
    scopes: frozenset[str]
    source: str = "token_file"

    def allows(self, scope: str) -> bool:
        return ALL_SCOPES in self.scopes or scope in self.scopes


class TokenRegistryError(ValueError):
    pass


def validate_principal_name(value: Any) -> str:
    """The stripped principal name, or :class:`TokenRegistryError` for a reserved one.

    A principal name is also its model-budget tenant (OBS-05), so it may not
    take a tenant name the system uses (``live``, ``shadow``, ``system``,
    anything starting with ``_``): a principal named ``live`` would spend
    the live trader's budget.
    """
    from market_agent.ops.budget_ledger import is_reserved_tenant

    name = str(value or "").strip()
    if not name:
        raise TokenRegistryError("each token needs a principal")
    if is_reserved_tenant(name):
        raise TokenRegistryError(f"principal name {name!r} is reserved for the system's own budget tenants")
    return name


class TokenRegistry:
    """Bearer-token digest → principal. Lookup compares every digest in constant time."""

    def __init__(self, entries: Iterable[Tuple[str, Principal]] = ()) -> None:
        self._entries: List[Tuple[bytes, Principal]] = []
        for digest, principal in entries:
            self._entries.append((self._normalize(digest).encode("ascii"), principal))

    @staticmethod
    def _normalize(digest: str) -> str:
        value = str(digest or "").strip().lower()
        if not value.startswith("sha256:"):
            value = "sha256:" + value
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", value):
            raise TokenRegistryError("token digests must be sha256 hex")
        return value

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> "TokenRegistry":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except OSError as exc:
            raise TokenRegistryError(f"API token file is unreadable: {exc.strerror}") from None
        except ValueError:
            raise TokenRegistryError("API token file is not valid JSON") from None
        tokens = data.get("tokens") if isinstance(data, dict) else None
        if not isinstance(tokens, dict) or not tokens:
            raise TokenRegistryError("API token file must hold a non-empty 'tokens' object")
        entries = []
        names = set()
        for digest, raw in tokens.items():
            if not isinstance(raw, dict) or not str(raw.get("principal", "") or "").strip():
                raise TokenRegistryError("each token needs a principal")
            scopes = frozenset(str(item) for item in raw.get("scopes", []) or [])
            unknown = scopes - SCOPES - {ALL_SCOPES}
            if unknown:
                raise TokenRegistryError(f"unknown scopes in API token file: {sorted(unknown)}")
            name = validate_principal_name(raw["principal"])
            names.add(name)
            entries.append((digest, Principal(name=name, scopes=scopes)))
        return cls(entries)

    def __len__(self) -> int:
        return len(self._entries)

    def principals(self) -> List[str]:
        return sorted({principal.name for _, principal in self._entries})

    def authenticate(self, token: str) -> Optional[Principal]:
        supplied = hash_token(token).encode("ascii")
        match: Optional[Principal] = None
        for digest, principal in self._entries:
            if hmac.compare_digest(digest, supplied):
                match = principal
        return match


# ---------------------------------------------------------------------- rate limiting


@dataclass
class RateDecision:
    allowed: bool
    retry_after_seconds: int = 0


class TokenBucketLimiter:
    """In-process token bucket: ``rate_per_minute`` sustained, bursts up to ``capacity``."""

    def __init__(self, rate_per_minute: float, *, capacity: Optional[float] = None,
                 clock: Callable[[], float] = time.monotonic, max_keys: int = 10000) -> None:
        self.rate = max(0.0, float(rate_per_minute)) / 60.0
        self.capacity = float(capacity if capacity is not None else max(1.0, rate_per_minute))
        self._clock = clock
        self._buckets: Dict[str, Tuple[float, float]] = {}
        self._lock = threading.Lock()
        self._max_keys = max_keys

    def hit(self, key: str) -> RateDecision:
        if self.rate <= 0:
            return RateDecision(True)
        now = self._clock()
        with self._lock:
            tokens, updated = self._buckets.get(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - updated) * self.rate)
            if tokens >= 1.0:
                self._buckets[key] = (tokens - 1.0, now)
                if len(self._buckets) > self._max_keys:
                    self._buckets.pop(next(iter(self._buckets)))
                return RateDecision(True)
            self._buckets[key] = (tokens, now)
            return RateDecision(False, max(1, math.ceil((1.0 - tokens) / self.rate)))


class RedisRateLimiter:
    """Fixed one-minute window shared by every API worker; falls back to a local bucket on error."""

    def __init__(self, client: Any, rate_per_minute: float, *, prefix: str, fallback: TokenBucketLimiter,
                 clock: Callable[[], float] = time.time) -> None:
        self._client = client
        self.rate = int(max(0, rate_per_minute))
        self._prefix = prefix
        self._fallback = fallback
        self._clock = clock

    def hit(self, key: str) -> RateDecision:
        if self.rate <= 0:
            return RateDecision(True)
        now = self._clock()
        window = int(now // 60)
        redis_key = f"{self._prefix}:{key}:{window}"
        try:
            count = int(self._client.incr(redis_key))
            if count == 1:
                self._client.expire(redis_key, 120)
        except Exception:  # Redis down: still limit, locally
            return self._fallback.hit(key)
        if count <= self.rate:
            return RateDecision(True)
        return RateDecision(False, max(1, int(60 - (now % 60)) + 1))


class RedisNonceStore:
    """Single-use nonces shared by every API worker. Fails closed when Redis is down."""

    def __init__(self, client: Any, *, prefix: str) -> None:
        self._client = client
        self._prefix = prefix

    def consume(self, nonce: str, *, ttl_seconds: float) -> bool:
        try:
            return bool(self._client.set(f"{self._prefix}:{nonce}", "1", nx=True, ex=max(1, int(math.ceil(ttl_seconds)))))
        except Exception:
            return False


# ---------------------------------------------------------------------- signed service calls


def _service_message(method: str, path: str, timestamp: str, nonce: str, body: bytes) -> bytes:
    return "\n".join([
        method.upper(), path, timestamp, nonce, hashlib.sha256(body).hexdigest(),
    ]).encode("utf-8")


def sign_service_request(secret: bytes, *, method: str, path: str, body: bytes = b"",
                         nonce: str, timestamp: Optional[float] = None) -> Dict[str, str]:
    """Headers for an HMAC-signed service call."""
    ts = str(int(timestamp if timestamp is not None else time.time()))
    signature = hmac.new(secret, _service_message(method, path, ts, nonce, body), hashlib.sha256).hexdigest()
    return {"X-Service-Timestamp": ts, "X-Service-Nonce": nonce, "X-Service-Signature": "sha256=" + signature}


def verify_service_request(secret: bytes, headers: Mapping[str, str], *, method: str, path: str, body: bytes,
                           nonce_store: NonceStore, now: Optional[float] = None,
                           window_seconds: float = SERVICE_REPLAY_WINDOW_SECONDS) -> Tuple[bool, str]:
    """``(ok, reason)``. Refuses stale timestamps, bad signatures and replayed nonces."""
    lowered = {str(k).lower(): str(v) for k, v in headers.items()}
    ts_text = lowered.get("x-service-timestamp", "")
    nonce = lowered.get("x-service-nonce", "")
    supplied = lowered.get("x-service-signature", "")
    if not ts_text.isdigit() or not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", nonce) or not supplied.startswith("sha256="):
        return False, "malformed_signature_headers"
    current = time.time() if now is None else now
    if abs(current - int(ts_text)) > window_seconds:
        return False, "stale_timestamp"
    expected = hmac.new(secret, _service_message(method, path, ts_text, nonce, body), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(supplied[len("sha256="):], expected):
        return False, "bad_signature"
    if not nonce_store.consume("svc:" + nonce, ttl_seconds=2 * window_seconds):
        return False, "nonce_replayed"
    return True, "ok"


# ---------------------------------------------------------------------- audit stream


class SecurityAuditLog:
    """Append-only JSONL stream of API security events (redacted). Never raises."""

    def __init__(self, path: Optional[str]) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()

    def write(self, event: str, **fields: Any) -> None:
        if self.path is None:
            return
        record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "+00:00", "event": event, **fields}
        try:
            line = json.dumps(redact(record), sort_keys=True, default=str) + "\n"
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(str(self.path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                try:
                    os.write(fd, line.encode("utf-8"))
                finally:
                    os.close(fd)
        except Exception:  # auditing must not take the API down
            return


# ---------------------------------------------------------------------- body size limit

ASGIApp = Callable[[MutableMapping[str, Any], Callable[[], Awaitable[Any]], Callable[[Any], Awaitable[None]]], Awaitable[None]]


class BodySizeLimitMiddleware:
    """Return 413 for request bodies above ``max_bytes`` before any route reads them."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = int(max_bytes)

    async def _reject(self, send: Callable[[Any], Awaitable[None]]) -> None:
        body = json.dumps({"error": "payload_too_large", "message": "request body is too large",
                           "request_id": "", "details": {"max_bytes": self.max_bytes}}).encode("utf-8")
        await send({"type": "http.response.start", "status": 413,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: MutableMapping[str, Any], receive: Callable[[], Awaitable[Any]],
                       send: Callable[[Any], Awaitable[None]]) -> None:
        if scope.get("type") != "http" or self.max_bytes <= 0:
            await self.app(scope, receive, send)
            return
        for name, value in scope.get("headers") or []:
            if name.lower() == b"content-length":
                try:
                    declared = int(value)
                except ValueError:
                    declared = -1
                if declared < 0 or declared > self.max_bytes:
                    await self._reject(send)
                    return
        messages: List[Any] = []
        total = 0
        while True:
            message = await receive()
            messages.append(message)
            if message.get("type") != "http.request":
                break
            total += len(message.get("body", b"") or b"")
            if total > self.max_bytes:
                await self._reject(send)
                return
            if not message.get("more_body"):
                break
        replay = iter(messages)

        async def replay_receive() -> Any:
            try:
                return next(replay)
            except StopIteration:
                return await receive()

        await self.app(scope, replay_receive, send)


@dataclass
class ApiSecurity:
    """Everything the API needs to authenticate, authorize and limit a request."""

    environment: str
    registry: TokenRegistry
    legacy_token: str = ""
    principal_limiter: Any = None
    ip_limiter: Any = None
    nonce_store: NonceStore = field(default_factory=InMemoryNonceStore)
    audit: SecurityAuditLog = field(default_factory=lambda: SecurityAuditLog(None))

    @property
    def development(self) -> bool:
        return is_development(self.environment)

    def authenticate(self, token: str) -> Optional[Principal]:
        principal = self.registry.authenticate(token) if len(self.registry) else None
        if principal is not None:
            return principal
        if self.development and self.legacy_token and hmac.compare_digest(
            token.encode("utf-8"), self.legacy_token.encode("utf-8")
        ):
            return Principal(name="admin", scopes=frozenset({ALL_SCOPES}), source="legacy_token")
        return None

    @property
    def anonymous_allowed(self) -> bool:
        """Development without any token configured keeps the old open behaviour."""
        return self.development and not self.legacy_token and not len(self.registry)


def _main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args != ["hash-token"]:
        print("usage: python -m market_agent.backend.api_security hash-token  (token on stdin)", file=sys.stderr)
        return 2
    token = sys.stdin.readline().strip()
    if len(token) < 32:
        print("refusing a token shorter than 32 characters", file=sys.stderr)
        return 2
    print(hash_token(token))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
