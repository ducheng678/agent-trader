"""Cross-host leader lease with a fencing token (blueprint SAFE-07).

The local ``flock`` in :mod:`market_agent.execution.process_guard` stops a
second trader on the same host. This lease stops one on another host: only
the holder of the lease for an account and network may trade, and a standby
trader waits for it and takes over when it expires.

Redis layout (``TRADER_LEASE_BACKEND=redis``)::

    agent-trader:lease:<network>:<account>        holder id, SET NX PX <ttl>
    agent-trader:lease:<network>:<account>:fence  INCR on every acquisition

Acquiring is ``SET key holder NX PX ttl`` and, on success, ``INCR fence``:
the returned value is this holder's fencing token. Tokens only grow, so a
newer holder always has a larger token. The holder renews every ``ttl / 3``
(``GET`` must still name it, then ``PEXPIRE``).

The gateway checks the lease before every action it sends
(:func:`check_action`, wired into the exchange client's ``_post_action``,
and the pre-trade guard for risk increases). The check never calls Redis:
:meth:`RedisLease.status` is served from the renewal thread's last
confirmed result, timed on the monotonic clock, so the order path never
waits on the lease backend:

- ``held``: the last renewal confirmed the key and the fencing token, less
  than one ttl ago;
- ``unknown``: the last renewal attempt failed (backend unreachable), but
  the last confirmation is still less than one ttl old, so no other trader
  can hold the key yet: risk increases are refused, exits and cancels go out;
- ``expired``: no confirmation for a whole ttl. The key may have expired
  and a standby may lead now, so only reduce-only orders go out: no risk
  increases and no cancels or modifies (a cancel could remove the new
  leader's stops);
- ``lost`` (sticky): a renewal saw another holder, a missing key or a newer
  fencing token. Every action is refused, exits included: the new leader
  manages the account now, and the stale holder shuts down.

Renewal is check-then-extend, not one atomic step; the fencing check makes
that safe: a holder whose key was taken over sees a newer token on its next
renewal and is lost. A renewal is timed from when it was sent, not when
the answer arrived, so the local view never outlives the key in Redis.

Environment: ``TRADER_LEASE_BACKEND`` (``redis`` or empty), ``TRADER_LEASE_REDIS_URL``
(falls back to ``MARKET_AGENT_REDIS_URL``), ``TRADER_LEASE_TTL_MS`` (default
15000), ``TRADER_LEASE_WAIT_POLL_SECONDS`` (standby poll, default 2),
``TRADER_REQUIRE_LEASE`` (``true``: strict live mode refuses to start
without a lease backend).
"""

from __future__ import annotations

import logging
import os
import re
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional

_logger = logging.getLogger("market_agent.execution.lease")

KEY_PREFIX = "agent-trader:lease"
DEFAULT_TTL_MS = 15_000
MIN_TTL_MS = 3_000
DEFAULT_WAIT_POLL_SECONDS = 2.0
LEASE_BACKENDS = frozenset({"", "redis"})

HELD = "held"
LOST = "lost"
UNKNOWN = "unknown"
EXPIRED = "expired"


class LeaseConfigError(RuntimeError):
    """The lease settings are invalid, or strict mode needs a lease that is not configured."""


class FencingRefused(RuntimeError):
    """This process may not send the action: it does not hold the trader lease."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def lease_key(account_address: str, network: str) -> str:
    account = re.sub(r"[^0-9a-z]", "", str(account_address or "").strip().lower()) or "unknown"
    net = re.sub(r"[^0-9a-z]", "", str(network or "").strip().lower()) or "unknown"
    return f"{KEY_PREFIX}:{net}:{account}"


@dataclass(frozen=True)
class LeaseConfig:
    backend: str = ""
    redis_url: str = field(default="", repr=False)  # may carry the Redis password
    ttl_ms: int = DEFAULT_TTL_MS
    wait_poll_seconds: float = DEFAULT_WAIT_POLL_SECONDS
    required: bool = False

    @property
    def configured(self) -> bool:
        return bool(self.backend)

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "LeaseConfig":
        source = os.environ if env is None else env
        backend = str(source.get("TRADER_LEASE_BACKEND", "") or "").strip().lower()
        if backend not in LEASE_BACKENDS:
            raise LeaseConfigError(f"TRADER_LEASE_BACKEND must be redis or empty (got {backend!r})")
        url = str(source.get("TRADER_LEASE_REDIS_URL", "") or source.get("MARKET_AGENT_REDIS_URL", "") or "").strip()
        if backend == "redis" and not url:
            raise LeaseConfigError("TRADER_LEASE_BACKEND=redis needs TRADER_LEASE_REDIS_URL (or MARKET_AGENT_REDIS_URL)")
        try:
            ttl_ms = int(str(source.get("TRADER_LEASE_TTL_MS", "") or DEFAULT_TTL_MS))
            poll = float(str(source.get("TRADER_LEASE_WAIT_POLL_SECONDS", "") or DEFAULT_WAIT_POLL_SECONDS))
        except ValueError:
            raise LeaseConfigError("TRADER_LEASE_TTL_MS and TRADER_LEASE_WAIT_POLL_SECONDS must be numbers") from None
        if ttl_ms < MIN_TTL_MS:
            raise LeaseConfigError(f"TRADER_LEASE_TTL_MS must be at least {MIN_TTL_MS}")
        # Review 7: the Redis ACL user and password (owner-only secret file) of this process.
        from market_agent.execution.key_custody import SecretFileError, redis_url_with_credentials

        try:
            url = redis_url_with_credentials(url, source)
        except SecretFileError as exc:
            raise LeaseConfigError(f"Redis credentials: {exc}") from None
        return cls(backend=backend, redis_url=url, ttl_ms=ttl_ms, wait_poll_seconds=max(0.05, poll),
                   required=_truthy(source.get("TRADER_REQUIRE_LEASE")))


def lease_startup_problems(env: Optional[Mapping[str, str]] = None) -> list[str]:
    """Strict live mode: ``TRADER_REQUIRE_LEASE=true`` without a lease backend refuses to start."""
    from market_agent.security.environment import is_strict, live_trading_enabled

    try:
        config = LeaseConfig.from_env(env)
    except LeaseConfigError as exc:
        return [str(exc)]
    if config.required and not config.configured and live_trading_enabled(env) and is_strict(env):
        return ["TRADER_REQUIRE_LEASE=true: set TRADER_LEASE_BACKEND=redis and TRADER_LEASE_REDIS_URL"]
    return []


def default_holder_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}:{uuid.uuid4().hex[:12]}"


class RedisLease:
    """The trader lease in Redis. ``client`` needs get, set(nx, px), incr, pexpire and delete."""

    def __init__(
        self,
        client: Any,
        *,
        account_address: str,
        network: str,
        ttl_ms: int = DEFAULT_TTL_MS,
        holder_id: Optional[str] = None,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._client = client
        self.key = lease_key(account_address, network)
        self.fence_key = f"{self.key}:fence"
        self.ttl_ms = int(ttl_ms)
        self.holder_id = holder_id or default_holder_id()
        self._monotonic = monotonic
        self._wall_clock = wall_clock
        self.token: Optional[int] = None
        self.acquired_at: Optional[float] = None
        self._renewed_at: Optional[float] = None
        self._renew_failed = False
        self._lost = False
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._reconciled_token: Optional[int] = None

    @classmethod
    def from_config(cls, config: LeaseConfig, *, account_address: str, network: str) -> "RedisLease":
        import redis

        client = redis.Redis.from_url(config.redis_url, socket_timeout=2.0, socket_connect_timeout=2.0,
                                      decode_responses=True)
        return cls(client, account_address=account_address, network=network, ttl_ms=config.ttl_ms)

    # ------------------------------------------------------------------ acquisition

    @property
    def lost(self) -> bool:
        return self._lost

    def try_acquire(self) -> bool:
        """One attempt. True when this holder now has the lease (and a new token)."""
        with self._lock:
            if self.token is not None and not self._lost:
                return True
            # Timed from the request: the key's ttl starts no earlier than this.
            sent_at = self._monotonic()
            if not self._client.set(self.key, self.holder_id, nx=True, px=self.ttl_ms):
                return False
            token = int(self._client.incr(self.fence_key))
            self.token = token
            self.acquired_at = self._wall_clock()
            self._renewed_at = sent_at
            self._renew_failed = False
            self._lost = False
            _logger.warning("trader lease %s acquired by %s with fencing token %s", self.key, self.holder_id, token)
            return True

    def wait_acquire(self, stop: Optional[threading.Event] = None, *, poll_seconds: float = DEFAULT_WAIT_POLL_SECONDS,
                     on_wait: Optional[Callable[[str], None]] = None) -> bool:
        """Standby: block until the lease is acquired (True) or ``stop`` is set (False)."""
        while True:
            try:
                if self.try_acquire():
                    return True
                reason = "held by another trader"
            except Exception as exc:
                reason = f"backend error {type(exc).__name__}"
            if on_wait is not None:
                on_wait(reason)
            if stop is not None:
                if stop.wait(poll_seconds):
                    return False
            else:
                time.sleep(poll_seconds)

    # ------------------------------------------------------------------ checks

    def _mark_lost(self, why: str) -> None:
        if not self._lost:
            _logger.error("trader lease %s lost by %s: %s", self.key, self.holder_id, why)
        self._lost = True

    def _expired_locally(self) -> bool:
        renewed = self._renewed_at
        return renewed is None or (self._monotonic() - renewed) * 1000.0 >= self.ttl_ms

    def status(self) -> str:
        """``held``, ``unknown``, ``expired`` or ``lost`` (sticky), from the last renewal; no backend call."""
        if self._lost or self.token is None:
            return LOST
        if self._expired_locally():
            return EXPIRED
        if self._renew_failed:
            return UNKNOWN
        return HELD

    def seconds_since_confirmed(self) -> Optional[float]:
        renewed = self._renewed_at
        return None if renewed is None else max(0.0, self._monotonic() - renewed)

    def renew(self) -> str:
        """Extend the lease if this holder still has it. Returns the resulting status."""
        with self._lock:
            if self._lost or self.token is None:
                return LOST
            sent_at = self._monotonic()
            try:
                holder = _text(self._client.get(self.key))
                if holder != self.holder_id:
                    self._mark_lost(f"lease key names {holder!r} at renewal")
                    return LOST
                fence = _text(self._client.get(self.fence_key))
                if fence is None or int(fence) != self.token:
                    self._mark_lost(f"newer fencing token {fence} at renewal")
                    return LOST
                if not self._client.pexpire(self.key, self.ttl_ms):
                    self._mark_lost("lease key vanished at renewal")
                    return LOST
            except Exception as exc:
                _logger.error("trader lease %s renewal failed: %s", self.key, type(exc).__name__)
                self._renew_failed = True
                return EXPIRED if self._expired_locally() else UNKNOWN
            self._renewed_at = sent_at
            self._renew_failed = False
            return HELD

    def release(self) -> None:
        self.stop_renewal()
        with self._lock:
            if self.token is None or self._lost:
                return
            try:
                if _text(self._client.get(self.key)) == self.holder_id:
                    self._client.delete(self.key)
            except Exception as exc:
                _logger.error("trader lease %s release failed: %s", self.key, type(exc).__name__)
            self._lost = True

    # ------------------------------------------------------------------ renewal thread

    def start_renewal(self, on_lost: Optional[Callable[[], None]] = None) -> None:
        interval = max(0.05, self.ttl_ms / 3000.0)

        def loop() -> None:
            while not self._stop.wait(interval):
                try:
                    state = self.renew()
                except Exception as exc:  # the renewal thread must not die
                    _logger.error("trader lease %s renewal raised %s", self.key, type(exc).__name__)
                    continue
                if state == LOST:
                    if on_lost is not None:
                        try:
                            on_lost()
                        except Exception:  # noqa: S110 - the lease stays lost either way
                            pass
                    return

        self._stop.clear()
        self._thread = threading.Thread(target=loop, name="trader-lease-renewal", daemon=True)
        self._thread.start()

    def stop_renewal(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None

    # ------------------------------------------------------------------ reconciliation after takeover

    def needs_reconcile(self) -> bool:
        return self.token is not None and self._reconciled_token != self.token

    def mark_reconciled(self) -> None:
        self._reconciled_token = self.token


# ---------------------------------------------------------------------- process registry

_active_lease: Optional[RedisLease] = None
_registry_lock = threading.Lock()


def install_lease(lease: Optional[RedisLease]) -> None:
    """Make ``lease`` the one the gateway checks before every action (None clears it)."""
    global _active_lease
    with _registry_lock:
        _active_lease = lease


def active_lease() -> Optional[RedisLease]:
    return _active_lease


def _lease_configured(env: Optional[Mapping[str, str]] = None) -> bool:
    source = os.environ if env is None else env
    return bool(str(source.get("TRADER_LEASE_BACKEND", "") or "").strip())


def fencing_decision(risk_increasing: bool, env: Optional[Mapping[str, str]] = None, *,
                     action_type: str = "") -> Optional[FencingRefused]:
    """None when an action may be sent; otherwise the refusal. Never raises, never calls the backend.

    ``action_type`` is the exchange action's type (``order``, ``cancel``,
    ...). Once the lease is ``expired`` only a non-risk-increasing ``order``
    (every order in it reduce-only) still goes out; an action of any other or
    unnamed type is refused.
    """
    lease = active_lease()
    if lease is None:
        if risk_increasing and _lease_configured(env):
            from market_agent.security.environment import is_strict

            if is_strict(env):
                return FencingRefused("lease_not_held", "a lease backend is configured but this process holds no trader lease")
        return None
    state = lease.status()
    if state == HELD:
        return None
    if state == LOST:
        return FencingRefused("lease_lost", f"the trader lease was lost (token {lease.token}); another trader holds it")
    if risk_increasing:
        return FencingRefused(f"lease_{state}", f"the trader lease cannot be confirmed ({state}); no new exposure")
    if state == EXPIRED and action_type != "order":
        return FencingRefused(
            "lease_expired_reduce_only",
            "the trader lease has not been confirmed for a whole ttl; a standby may lead now, so only "
            f"reduce-only orders go out ({action_type or 'unnamed action'} refused)",
        )
    return None


def check_action(action: Mapping[str, Any]) -> None:
    """The exchange client's pre-send hook: raise :class:`FencingRefused` when the action may not go out."""
    from market_agent.execution.signer.policy import ActionRefused, classify_action

    try:
        classified = classify_action(action)
        risk_increasing, action_type = classified.risk_increasing, classified.action_type
    except ActionRefused:
        risk_increasing, action_type = True, ""  # unknown to the classifier: treat it as the riskiest kind
    refusal = fencing_decision(risk_increasing, action_type=action_type)
    if refusal is not None:
        raise refusal
