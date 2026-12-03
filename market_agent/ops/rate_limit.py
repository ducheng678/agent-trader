"""Shared client-side rate limits and bounded fan-out (REL-07).

Blueprint SD section 7: keep requests **and** tokens per minute under the
provider's limits, and bound what an event burst can fan out into.

**Token buckets.** Each limit is a bucket that holds ``burst_fraction`` of the
per-minute limit and refills the rest evenly over the minute, so no rolling
60-second window ever passes more than the configured limit (bucket capacity
plus one minute of refill equals the limit). A request takes from every bucket
it is charged to at once, or from none.

* **Models**: per provider and model, one requests-per-minute and one
  tokens-per-minute bucket (the projection is the prompt estimate plus the
  output ceiling), plus a process-local cap on concurrent calls. Limits come
  from each model's ``rate_limits`` entry in ``config/model_policy.json``
  (configured defaults, not verified provider limits).
* **Exchange** (Hyperliquid, weight-based): one shared REST weight bucket and a
  separate cap for ``/info`` polling, in three lanes:

  - ``protective`` (reduce-only exits, stop / take-profit placement, cancels,
    modifies of protective orders, and every info read made while one runs) is
    never refused here. It may draw the shared bucket into debt (up to one
    bucket), and the debt then slows the other lanes. When even the debt is used
    up it waits briefly and is still sent.
  - ``order`` (risk-increasing traffic) may not draw the shared bucket below the
    protective reserve.
  - ``info`` (polling) may not draw it below the info reserve, which sits above
    the protective reserve, and has its own per-minute cap; polling therefore
    can starve neither orders nor exits.

**Empty bucket.** The caller waits at most ``max_wait_seconds``; when the
bucket cannot refill in time it fails at once with
:class:`RateLimitExceededError`, which carries ``status_code = 429`` and
``retry_after`` so every retry policy, breaker and fallback treats it exactly
like a provider 429. Nothing queues without bound.

**Shared state.** Buckets live in this process by default. With
``MARKET_AGENT_REDIS_URL`` set (the backend's Redis), they live in Redis and
every process shares them (one atomic Lua script per take). A Redis error falls
back to the local buckets for that call, so a Redis outage still limits. A
local bucket only sees its own process, so during the fallback every bucket is
shrunk to ``1 / RATE_LIMIT_FALLBACK_PROCESSES`` (default 4) of the shared
limit: N processes together then stay under the configured limit instead of
multiplying it by N. ``rate_limit_redis_fallback`` is 1 while the last take
fell back, and ``rate_limit_redis_fallback_total`` counts the takes.

**Protective debt.** The protective lane may borrow at most one bucket (the
floor is minus the capacity, and one charge never exceeds the capacity), so
the debt is bounded. When the debt cap is reached the exit waits at most
``protective_max_wait_seconds`` (hard-capped at
:data:`PROTECTIVE_MAX_WAIT_CAP_SECONDS`, 2 s) and is then sent anyway without
being charged further. Why: an exchange-side rate limit only delays or rejects
the request (it is retried), whereas a reduce-only exit or stop refused here
leaves a position unprotected, which is strictly worse.

**Switch.** ``RATE_LIMITS_ENABLED=true|false`` forces enforcement on or off.
Unset, it is on everywhere except ``MARKET_AGENT_ENVIRONMENT=test|testing``
(the offline unit suite, whose fake providers answer instantly).

**Fan-out.** :func:`enter_fanout` / :func:`leave_fanout` cap concurrent
governed decisions (the shadow worker); a decision that finds no slot within
``rate_limits.fanout.max_wait_seconds`` is dropped and counted. The fan-out cap and the
event watcher's per-poll cap (``EVENTS_MAX_PER_POLL``) apply whatever the switch says.
"""

from __future__ import annotations

import contextvars
import functools
import logging
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, TypeVar

_logger = logging.getLogger("market_agent.ops.rate_limit")

ENABLED_ENV = "RATE_LIMITS_ENABLED"
REDIS_URL_ENV = "MARKET_AGENT_REDIS_URL"
FALLBACK_PROCESSES_ENV = "RATE_LIMIT_FALLBACK_PROCESSES"
DEFAULT_FALLBACK_PROCESSES = 4
# The protective lane never waits longer than this, whatever is configured.
PROTECTIVE_MAX_WAIT_CAP_SECONDS = 2.0
_DISABLED_ENVIRONMENTS = frozenset({"test", "testing"})
REDIS_KEY_PREFIX = "market_agent:rate_limit"

PROTECTIVE = "protective"
ORDER = "order"
INFO = "info"
LANES = (PROTECTIVE, ORDER, INFO)

# Fallbacks when the policy has no ``rate_limits`` block (configured defaults, unverified).
DEFAULT_BURST_FRACTION = 0.2
DEFAULT_MAX_WAIT_SECONDS = 15.0
DEFAULT_MODEL_LIMITS: Mapping[str, float] = {"requests_per_minute": 60, "tokens_per_minute": 100_000,
                                             "max_concurrent": 2}
DEFAULT_EXCHANGE_LIMITS: Mapping[str, Any] = {
    "rest_weight_per_minute": 1000, "info_weight_per_minute": 800, "protective_reserve_weight": 50,
    "info_reserve_weight": 80, "order_max_wait_seconds": 5, "info_max_wait_seconds": 10,
    "protective_max_wait_seconds": 2, "info_weight_default": 20,
    "info_weight_by_type": {"l2Book": 2, "allMids": 2, "clearinghouseState": 2, "orderStatus": 2,
                            "spotClearinghouseState": 2, "exchangeStatus": 2, "userRole": 60},
}
DEFAULT_FANOUT: Mapping[str, float] = {"governed_decisions": 4, "max_wait_seconds": 5}
# A waiter re-checks at least this often (another process may have refilled nothing).
_MAX_SLEEP_SLICE_SECONDS = 1.0
_MAX_WAIT_ROUNDS = 10_000


class RateLimitExceededError(RuntimeError):
    """The bucket could not serve the call within its bounded wait. Retryable, like HTTP 429."""

    status_code = 429
    code = "rate_limit_exceeded"

    def __init__(self, message: str, *, key: str, retry_after: float, lane: str = "") -> None:
        super().__init__(message)
        self.key = key
        self.retry_after = max(0.0, float(retry_after)) if math.isfinite(retry_after) else 60.0
        self.lane = lane


def rate_limits_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    source = os.environ if env is None else env
    explicit = str(source.get("RATE_LIMITS_ENABLED", "") or "").strip().lower()
    if explicit in {"1", "true", "yes", "on"}:
        return True
    if explicit in {"0", "false", "no", "off"}:
        return False
    environment = str(source.get("MARKET_AGENT_ENVIRONMENT", "") or "").strip().lower()
    return environment not in _DISABLED_ENVIRONMENTS


# --------------------------------------------------------------------------- buckets


@dataclass(frozen=True)
class Charge:
    """Take ``cost`` from bucket ``key``, leaving at least ``floor`` tokens (negative: debt allowed)."""

    key: str
    capacity: float
    rate_per_second: float
    cost: float
    floor: float = 0.0


def bucket_charge(key: str, limit_per_minute: float, cost: float, *, burst_fraction: float = DEFAULT_BURST_FRACTION,
                  floor: float = 0.0) -> Charge:
    """A charge against a bucket sized so no rolling minute exceeds ``limit_per_minute``."""
    limit = max(1e-9, float(limit_per_minute))
    fraction = min(1.0, max(0.01, float(burst_fraction)))
    capacity = max(1.0, limit * fraction) if limit >= 1.0 else limit
    rate = max(0.0, limit - capacity) / 60.0
    if rate <= 0.0:
        rate = limit / 60.0
    usable = capacity - max(0.0, floor)
    if usable <= 0.0:
        floor, usable = 0.0, capacity
    # One oversized request can still pass once the bucket is full.
    return Charge(key, capacity, rate, min(max(0.0, float(cost)), usable), floor)


class LocalBucketStore:
    """Thread-safe buckets in this process."""

    def __init__(self, *, max_keys: int = 4096) -> None:
        self._state: Dict[str, Tuple[float, float]] = {}
        self._lock = threading.Lock()
        self._max_keys = max(16, int(max_keys))

    def take(self, charges: Sequence[Charge], now: float) -> float:
        """Take every charge and return 0, or take none and return the seconds until all fit."""
        with self._lock:
            levels: List[float] = []
            wait = 0.0
            for charge in charges:
                tokens, updated = self._state.get(charge.key, (charge.capacity, now))
                tokens = min(charge.capacity, tokens + max(0.0, now - updated) * charge.rate_per_second)
                levels.append(tokens)
                short = charge.floor - (tokens - charge.cost)
                if short > 1e-12:
                    wait = max(wait, short / charge.rate_per_second if charge.rate_per_second > 0 else math.inf)
            if wait > 0.0:
                return wait
            for charge, tokens in zip(charges, levels):
                self._state[charge.key] = (tokens - charge.cost, now)
            while len(self._state) > self._max_keys:
                self._state.pop(next(iter(self._state)))
            return 0.0

    def level(self, key: str) -> Optional[float]:
        with self._lock:
            entry = self._state.get(key)
            return None if entry is None else entry[0]


# KEYS: bucket keys. ARGV: now, then (capacity, rate, cost, floor) per key.
_TAKE_SCRIPT = """
local now = tonumber(ARGV[1])
local wait = 0
local levels = {}
for i = 1, #KEYS do
  local base = 1 + (i - 1) * 4
  local capacity = tonumber(ARGV[base + 1])
  local rate = tonumber(ARGV[base + 2])
  local cost = tonumber(ARGV[base + 3])
  local floor = tonumber(ARGV[base + 4])
  local state = redis.call('HMGET', KEYS[i], 't', 'u')
  local tokens = tonumber(state[1])
  local updated = tonumber(state[2])
  if tokens == nil or updated == nil then
    tokens = capacity
    updated = now
  end
  local elapsed = now - updated
  if elapsed < 0 then elapsed = 0 end
  tokens = math.min(capacity, tokens + elapsed * rate)
  levels[i] = tokens
  local short = floor - (tokens - cost)
  if short > 1e-12 then
    local need = 3600
    if rate > 0 then need = short / rate end
    if need > wait then wait = need end
  end
end
if wait > 0 then return tostring(wait) end
for i = 1, #KEYS do
  local base = 1 + (i - 1) * 4
  redis.call('HSET', KEYS[i], 't', tostring(levels[i] - tonumber(ARGV[base + 3])), 'u', tostring(now))
  redis.call('EXPIRE', KEYS[i], 180)
end
return '0'
"""


def fallback_processes(env: Optional[Mapping[str, str]] = None) -> int:
    """``RATE_LIMIT_FALLBACK_PROCESSES``: processes expected to share one limit (default 4, at least 1)."""
    source = os.environ if env is None else env
    raw = str(source.get("RATE_LIMIT_FALLBACK_PROCESSES", "") or "").strip()
    try:
        value = int(raw) if raw else DEFAULT_FALLBACK_PROCESSES
    except ValueError:
        value = DEFAULT_FALLBACK_PROCESSES
    return max(1, min(1024, value))


def scale_charge(charge: Charge, share: float) -> Charge:
    """``charge`` against a bucket ``share`` (0..1] the size: capacity, refill and floor scale, the cost
    is capped at the smaller usable amount (one oversized request still passes once the bucket is full)."""
    share = min(1.0, max(1e-6, float(share)))
    capacity = charge.capacity * share
    floor = charge.floor * share
    usable = capacity - max(0.0, floor)
    if usable <= 0.0:
        floor, usable = 0.0, capacity
    return Charge(charge.key, capacity, charge.rate_per_second * share, min(charge.cost, usable), floor)


def _record_fallback(active: bool, *, count: bool = False) -> None:
    try:
        from market_agent.ops import trader_metrics

        trader_metrics.set_rate_limit_redis_fallback(active)
        if count:
            trader_metrics.record_rate_limit_redis_fallback()
    except Exception:  # noqa: BLE001 - metrics never break limiting
        _logger.debug("rate limit fallback metric failed", exc_info=True)


class RedisBucketStore:
    """Buckets shared by every process through Redis; a Redis error falls back to local buckets
    holding ``1 / processes`` of each limit (``RATE_LIMIT_FALLBACK_PROCESSES``)."""

    def __init__(self, client: Any, *, prefix: str = REDIS_KEY_PREFIX,
                 fallback: Optional[LocalBucketStore] = None, processes: Optional[int] = None) -> None:
        self._client = client
        self._prefix = prefix
        self._fallback = fallback or LocalBucketStore()
        self._script: Any = None
        self.errors = 0
        self.processes = fallback_processes() if processes is None else max(1, int(processes))
        self.in_fallback = False

    def take(self, charges: Sequence[Charge], now: float) -> float:
        try:
            if self._script is None:
                self._script = self._client.register_script(_TAKE_SCRIPT)
            args: List[Any] = [repr(float(now))]
            for charge in charges:
                args.extend([repr(charge.capacity), repr(charge.rate_per_second), repr(charge.cost),
                             repr(charge.floor)])
            raw = self._script(keys=[f"{self._prefix}:{charge.key}" for charge in charges], args=args)
            value = raw.decode("ascii") if isinstance(raw, bytes) else str(raw)
            result = max(0.0, float(value))
        except Exception as error:  # noqa: BLE001 - Redis down: still limit, locally
            self.errors += 1
            if self.errors == 1 or self.errors % 100 == 0:
                _logger.warning("rate limit Redis unavailable (%s); using process-local buckets at 1/%d of "
                                "each limit", type(error).__name__, self.processes)
            self.in_fallback = True
            _record_fallback(True, count=True)
            share = 1.0 / self.processes
            return self._fallback.take([scale_charge(charge, share) for charge in charges], now)
        if self.in_fallback:
            self.in_fallback = False
            _record_fallback(False)
        return result


def redis_store_from_env(env: Optional[Mapping[str, str]] = None) -> Optional[RedisBucketStore]:
    """A :class:`RedisBucketStore` on ``MARKET_AGENT_REDIS_URL``, or None (unset, or no redis package)."""
    source = os.environ if env is None else env
    url = str(source.get("MARKET_AGENT_REDIS_URL", "") or "").strip()
    if not url:
        return None
    try:
        import redis

        from market_agent.execution.key_custody import redis_url_with_credentials

        url = redis_url_with_credentials(url, source)
        client = redis.Redis.from_url(url, socket_timeout=0.25, socket_connect_timeout=0.25)
    except Exception as error:  # noqa: BLE001
        _logger.warning("rate limit Redis client unavailable (%s); using process-local buckets",
                        type(error).__name__)
        return None
    return RedisBucketStore(client)


# --------------------------------------------------------------------------- limiter


class RateLimiter:
    """Bounded-wait acquisition over a bucket store."""

    def __init__(self, store: Any = None, *, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self.store = store if store is not None else LocalBucketStore()
        self.clock = clock
        self.sleep = sleep

    def acquire(self, charges: Sequence[Charge], *, max_wait_seconds: float, label: str, lane: str = "") -> float:
        """Take all ``charges``, waiting at most ``max_wait_seconds``; return the seconds waited."""
        if not charges:
            return 0.0
        started = self.clock()
        deadline = started + max(0.0, float(max_wait_seconds))
        for _ in range(_MAX_WAIT_ROUNDS):
            now = self.clock()
            wait = self.store.take(charges, now)
            if wait <= 0.0:
                return max(0.0, now - started)
            remaining = deadline - now
            if wait > remaining:
                raise RateLimitExceededError(
                    f"rate limit {label}: bucket empty, refill in {wait:.2f}s exceeds the "
                    f"{max_wait_seconds:g}s wait bound", key=charges[0].key, retry_after=wait, lane=lane)
            self.sleep(max(0.001, min(wait, remaining, _MAX_SLEEP_SLICE_SECONDS)))
        raise RateLimitExceededError(f"rate limit {label}: wait did not converge", key=charges[0].key,
                                     retry_after=1.0, lane=lane)


class ConcurrencyGate:
    """A bounded semaphore with a bounded wait and counters."""

    def __init__(self, name: str, limit: int) -> None:
        self.name = name
        self.limit = max(1, int(limit))
        self._semaphore = threading.BoundedSemaphore(self.limit)
        self._lock = threading.Lock()
        self.active = 0
        self.peak = 0
        self.admitted = 0
        self.dropped = 0

    def enter(self, timeout: float) -> bool:
        if not self._semaphore.acquire(timeout=max(0.0, float(timeout))):
            with self._lock:
                self.dropped += 1
            return False
        with self._lock:
            self.active += 1
            self.admitted += 1
            self.peak = max(self.peak, self.active)
        return True

    def leave(self) -> None:
        with self._lock:
            if self.active <= 0:
                return
            self.active -= 1
        self._semaphore.release()


# --------------------------------------------------------------------------- limits


@dataclass(frozen=True)
class ModelRateLimit:
    provider: str
    model: str
    requests_per_minute: float
    tokens_per_minute: float
    max_concurrent: int
    max_wait_seconds: float
    verified: bool = False


def _number(mapping: Mapping[str, Any], name: str, default: float) -> float:
    value = mapping.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        return float(default)
    return float(value)


def _seconds(mapping: Mapping[str, Any], name: str, default: float) -> float:
    """A wait bound: zero (fail at once) or more."""
    value = mapping.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value >= 0:
        return float(default)
    return float(value)


class RateLimitRegistry:
    """The process's buckets, gates and counters, configured from the model policy."""

    def __init__(self, *, policy: Any = None, limiter: Optional[RateLimiter] = None,
                 enabled: Optional[bool] = None) -> None:
        self._policy = policy
        self.limiter = limiter or RateLimiter(redis_store_from_env())
        self._enabled = enabled
        self._gates: Dict[str, ConcurrencyGate] = {}
        self._lock = threading.Lock()
        self.stats: Dict[str, int] = {}

    # -- configuration -----------------------------------------------------
    @property
    def enabled(self) -> bool:
        return rate_limits_enabled() if self._enabled is None else self._enabled

    def policy(self) -> Any:
        if self._policy is None:
            from market_agent.providers.policy import model_policy

            return model_policy()
        return self._policy

    def _section(self) -> Mapping[str, Any]:
        try:
            section = self.policy().rate_limits
        except Exception:  # noqa: BLE001 - a broken policy still limits with the defaults
            return {}
        return section if isinstance(section, Mapping) else {}

    @property
    def burst_fraction(self) -> float:
        value = self._section().get("burst_fraction", DEFAULT_BURST_FRACTION)
        return float(value) if isinstance(value, (int, float)) and 0 < value <= 1 else DEFAULT_BURST_FRACTION

    def model_limit(self, provider: str, model: str) -> ModelRateLimit:
        section = self._section()
        default = section.get("default_model") if isinstance(section.get("default_model"), Mapping) else None
        base: Mapping[str, Any] = default or DEFAULT_MODEL_LIMITS
        entry: Mapping[str, Any] = {}
        try:
            entry = self.policy().model(model).rate_limits
        except Exception:  # noqa: BLE001 - unknown model: the default limit
            entry = {}
        wait_default = _seconds(section, "max_wait_seconds", DEFAULT_MAX_WAIT_SECONDS)
        return ModelRateLimit(
            provider=provider or "unknown", model=model or "unknown",
            requests_per_minute=_number(entry, "requests_per_minute",
                                        _number(base, "requests_per_minute", DEFAULT_MODEL_LIMITS["requests_per_minute"])),
            tokens_per_minute=_number(entry, "tokens_per_minute",
                                      _number(base, "tokens_per_minute", DEFAULT_MODEL_LIMITS["tokens_per_minute"])),
            max_concurrent=int(_number(entry, "max_concurrent",
                                       _number(base, "max_concurrent", DEFAULT_MODEL_LIMITS["max_concurrent"]))),
            max_wait_seconds=_seconds(entry, "max_wait_seconds", wait_default),
            verified=bool(entry.get("verified", False)),
        )

    def exchange_limits(self) -> Mapping[str, Any]:
        configured = self._section().get("exchange")
        merged: Dict[str, Any] = dict(DEFAULT_EXCHANGE_LIMITS)
        if isinstance(configured, Mapping):
            merged.update(configured)
        return merged

    def fanout_limits(self) -> Mapping[str, Any]:
        configured = self._section().get("fanout")
        merged: Dict[str, Any] = dict(DEFAULT_FANOUT)
        if isinstance(configured, Mapping):
            merged.update(configured)
        return merged

    def gate(self, name: str, limit: int) -> ConcurrencyGate:
        with self._lock:
            gate = self._gates.get(name)
            if gate is None or gate.limit != max(1, int(limit)):
                if gate is not None and gate.active:
                    return gate  # resize only when idle
                gate = ConcurrencyGate(name, limit)
                self._gates[name] = gate
            return gate

    def count(self, name: str, value: int = 1) -> None:
        with self._lock:
            self.stats[name] = self.stats.get(name, 0) + value

    # -- models ------------------------------------------------------------
    def model_call(self, provider: str, model: str, *, tokens: int,
                   max_wait_seconds: Optional[float] = None) -> "ModelCallAdmission":
        """``with registry.model_call(...) as waited:`` -- one concurrent-call slot plus the request
        and token charges, held for the block.

        Entering raises :class:`RateLimitExceededError` (retryable) when either
        does not come within the bounded wait; ``waited`` is the seconds waited.
        Exceptions from the block pass through untouched.
        """
        return ModelCallAdmission(self, provider, model, tokens=tokens, max_wait_seconds=max_wait_seconds)

    def _admit_model_call(self, provider: str, model: str, *, tokens: int,
                          max_wait_seconds: Optional[float]) -> Tuple[Optional[ConcurrencyGate], float]:
        if not self.enabled:
            return None, 0.0
        limit = self.model_limit(provider, model)
        budget = limit.max_wait_seconds if max_wait_seconds is None else max(0.0, float(max_wait_seconds))
        clock = self.limiter.clock
        started = clock()
        gate = self.gate(f"model:{limit.provider}:{limit.model}", limit.max_concurrent)
        if not gate.enter(budget):
            self.count("model_concurrency_rejected")
            raise RateLimitExceededError(
                f"rate limit {limit.provider}/{limit.model}: {limit.max_concurrent} concurrent calls already "
                f"in flight after {budget:g}s", key=f"model:{limit.provider}:{limit.model}:concurrency",
                retry_after=1.0, lane="model")
        try:
            remaining = max(0.0, budget - (clock() - started))
            base = f"model:{limit.provider}:{limit.model}"
            charges = [
                bucket_charge(f"{base}:rpm", limit.requests_per_minute, 1, burst_fraction=self.burst_fraction),
                bucket_charge(f"{base}:tpm", limit.tokens_per_minute, max(1, int(tokens)),
                              burst_fraction=self.burst_fraction),
            ]
            self.limiter.acquire(charges, max_wait_seconds=remaining, label=f"{limit.provider}/{limit.model}",
                                 lane="model")
        except BaseException as error:
            gate.leave()
            if isinstance(error, RateLimitExceededError):
                self.count("model_rate_rejected")
            raise
        waited = clock() - started
        if waited > 0.001:
            self.count("model_waits")
        return gate, waited

    # -- exchange ----------------------------------------------------------
    def info_weight(self, payload_type: str) -> int:
        limits = self.exchange_limits()
        by_type = limits.get("info_weight_by_type")
        if isinstance(by_type, Mapping) and isinstance(by_type.get(payload_type), int):
            return max(1, int(by_type[payload_type]))
        return max(1, int(_number(limits, "info_weight_default", 20)))

    def exchange_charges(self, lane: str, weight: float) -> List[Charge]:
        limits = self.exchange_limits()
        burst = self.burst_fraction
        rest_limit = _number(limits, "rest_weight_per_minute", 1000)
        provider = str(limits.get("provider", "hyperliquid") or "hyperliquid")
        rest_key = f"exchange:{provider}:rest"
        if lane == PROTECTIVE:
            probe = bucket_charge(rest_key, rest_limit, weight, burst_fraction=burst)
            # Debt allowed down to minus one bucket.
            return [Charge(rest_key, probe.capacity, probe.rate_per_second, probe.cost, -probe.capacity)]
        if lane == ORDER:
            reserve = _number(limits, "protective_reserve_weight", 50)
            return [bucket_charge(rest_key, rest_limit, weight, burst_fraction=burst, floor=reserve)]
        reserve = max(_number(limits, "info_reserve_weight", 80), _number(limits, "protective_reserve_weight", 50))
        return [
            bucket_charge(rest_key, rest_limit, weight, burst_fraction=burst, floor=reserve),
            bucket_charge(f"exchange:{provider}:info", _number(limits, "info_weight_per_minute", 800), weight,
                          burst_fraction=burst),
        ]

    def acquire_exchange(self, lane: str, *, weight: float = 1, label: str = "",
                         max_wait_seconds: Optional[float] = None) -> float:
        """Admit one exchange request in ``lane``. Never raises for the protective lane."""
        if lane not in LANES:
            lane = ORDER
        if lane == INFO and in_protective_scope():
            lane = PROTECTIVE
        if not self.enabled:
            return 0.0
        limits = self.exchange_limits()
        wait = (max_wait_seconds if max_wait_seconds is not None
                else _seconds(limits, f"{lane}_max_wait_seconds", 5 if lane != INFO else 10))
        if lane == PROTECTIVE:
            # An exit waits briefly at the debt cap, never longer: a late exit beats a refused one.
            wait = min(max(0.0, float(wait)), PROTECTIVE_MAX_WAIT_CAP_SECONDS)
        charges = self.exchange_charges(lane, max(1.0, float(weight)))
        try:
            return self.limiter.acquire(charges, max_wait_seconds=wait, label=f"exchange {lane} {label}".strip(),
                                        lane=lane)
        except RateLimitExceededError:
            if lane != PROTECTIVE:
                self.count(f"exchange_{lane}_rejected")
                raise
        # Protective traffic is never refused: send it and record the overdraft. It is not charged, so
        # the debt stays bounded at one bucket (the exchange's own limit can only delay it).
        self.count("exchange_protective_overdraft")
        _logger.warning("exchange protective lane over its debt limit; sending %s anyway", label or "request")
        return float(wait)

    # -- fan-out -----------------------------------------------------------
    def enter_fanout(self, name: str, *, timeout: Optional[float] = None) -> bool:
        limits = self.fanout_limits()
        gate = self.gate(f"fanout:{name}", int(_number(limits, name, 4)))
        wait = _seconds(limits, "max_wait_seconds", 5) if timeout is None else max(0.0, float(timeout))
        if gate.enter(wait):
            return True
        self.count(f"fanout_{name}_dropped")
        _logger.warning("fan-out %s full (%s in flight); dropped one", name, gate.limit)
        return False

    def leave_fanout(self, name: str) -> None:
        with self._lock:
            gate = self._gates.get(f"fanout:{name}")
        if gate is not None:
            gate.leave()

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            gates = {name: {"limit": gate.limit, "active": gate.active, "peak": gate.peak,
                            "admitted": gate.admitted, "dropped": gate.dropped}
                     for name, gate in self._gates.items()}
            return {"enabled": self.enabled, "stats": dict(self.stats), "gates": gates,
                    "store": type(self.limiter.store).__name__}


class ModelCallAdmission:
    """Context manager of :meth:`RateLimitRegistry.model_call` (class based: exceptions pass untouched)."""

    __slots__ = ("_registry", "_provider", "_model", "_tokens", "_max_wait", "_gate")

    def __init__(self, registry: RateLimitRegistry, provider: str, model: str, *, tokens: int,
                 max_wait_seconds: Optional[float]) -> None:
        self._registry = registry
        self._provider = provider
        self._model = model
        self._tokens = tokens
        self._max_wait = max_wait_seconds
        self._gate: Optional[ConcurrencyGate] = None

    def __enter__(self) -> float:
        self._gate, waited = self._registry._admit_model_call(
            self._provider, self._model, tokens=self._tokens, max_wait_seconds=self._max_wait)
        return waited

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        gate, self._gate = self._gate, None
        if gate is not None:
            gate.leave()


# --------------------------------------------------------------------------- process default

_default: Optional[RateLimitRegistry] = None
_default_lock = threading.Lock()


def default_registry() -> RateLimitRegistry:
    global _default
    with _default_lock:
        if _default is None:
            _default = RateLimitRegistry()
        return _default


def set_default_registry(registry: Optional[RateLimitRegistry]) -> None:
    """Replace (or with None, reset) the process registry. Tests and composition roots."""
    global _default
    with _default_lock:
        _default = registry


def model_call(provider: str, model: str, *, tokens: int,
               max_wait_seconds: Optional[float] = None) -> "ModelCallAdmission":
    return default_registry().model_call(provider, model, tokens=tokens, max_wait_seconds=max_wait_seconds)


def acquire_exchange(lane: str, *, weight: float = 1, label: str = "",
                     max_wait_seconds: Optional[float] = None) -> float:
    return default_registry().acquire_exchange(lane, weight=weight, label=label, max_wait_seconds=max_wait_seconds)


def info_weight(payload_type: str) -> int:
    return default_registry().info_weight(payload_type)


def enter_fanout(name: str, *, timeout: Optional[float] = None) -> bool:
    return default_registry().enter_fanout(name, timeout=timeout)


def leave_fanout(name: str) -> None:
    default_registry().leave_fanout(name)


# --------------------------------------------------------------------------- protective scope

_protective: contextvars.ContextVar[int] = contextvars.ContextVar("market_agent_rate_limit_protective", default=0)
_F = TypeVar("_F", bound=Callable[..., Any])


def in_protective_scope() -> bool:
    return _protective.get() > 0


class protective_scope:
    """``with protective_scope():`` -- exchange info reads inside ride the protective lane
    (the exit they serve is never starved). Class based: exceptions pass untouched."""

    __slots__ = ("_token",)

    def __init__(self) -> None:
        self._token: Optional[contextvars.Token[int]] = None

    def __enter__(self) -> None:
        self._token = _protective.set(_protective.get() + 1)

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        token, self._token = self._token, None
        if token is not None:
            _protective.reset(token)


def protective(func: _F) -> _F:
    """Decorator: run ``func`` (an exit, stop, cancel or modify) inside :func:`protective_scope`."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        token = _protective.set(_protective.get() + 1)
        try:
            return func(*args, **kwargs)
        finally:
            _protective.reset(token)

    return wrapper  # type: ignore[return-value]


# --------------------------------------------------------------------------- helpers


def estimate_tokens(*texts: Any) -> int:
    """Projected tokens of a request: 4 characters per token, as the budget ledger counts."""
    total = 0
    for text in texts:
        if text is None:
            continue
        total += len(text if isinstance(text, str) else repr(text)) // 4 + 1
    return total


GOVERNED_OUTPUT_TOKEN_CEILING = 4096


def _innermost_with(client: Any, attribute: str) -> Any:
    """The first of ``client`` and its ``.inner`` chain (budget, replay wrappers) that has ``attribute``."""
    current = client
    for _ in range(8):
        if current is None:
            return None
        if getattr(type(current), attribute, None) is not None or attribute in getattr(current, "__dict__", {}):
            return current
        current = getattr(current, "inner", None)
    return None


def client_provider(client: Any, default: str = "openai") -> str:
    """The provider a governed model client speaks (``provider_name`` of it or of what it wraps)."""
    holder = _innermost_with(client, "provider_name")
    return str(getattr(holder, "provider_name", "") or default) if holder is not None else default


def client_model_id(client: Any, request: Any) -> str:
    """The model ID ``client`` sends ``request`` to (``model_id_for``), else the request's own or tier model."""
    holder = _innermost_with(client, "model_id_for")
    if holder is not None:
        try:
            return str(holder.model_id_for(request))
        except Exception:  # noqa: BLE001 - the tier name below still limits the call
            pass
    tier = getattr(getattr(request, "model_tier", None), "value", None) or ""
    return str(getattr(request, "model_id", "") or (f"gpt-5.6-{tier}" if tier else "unknown"))


def limited_invoke(inner: Any, request: Any, *, provider: str = "openai",
                   registry: Optional[RateLimitRegistry] = None,
                   output_tokens: int = GOVERNED_OUTPUT_TOKEN_CEILING) -> Any:
    """``inner.invoke(request)`` for a governed ``ModelRequest`` under one model-call admission.

    :class:`market_agent.ops.budget_ledger.BudgetedModelClient` (what
    ``wrap_governed_model_client`` builds) calls this, so every governed tier
    attempt is limited. The model ID is the request's ``model_id`` or its tier
    model (``gpt-5.6-<tier>``); the token projection is the rendered messages
    plus the output schema and an output ceiling. The wait never runs past the
    request's ``deadline_epoch``. The provider and model are the client's
    (``provider_name``, ``model_id_for``) when it names them (the Claude
    client does). A refusal raises
    :class:`RateLimitExceededError` (status 429), which the driver's retry
    policy retries with backoff and its breaker counts.
    """
    registry = registry or default_registry()
    if not registry.enabled:
        return inner.invoke(request)
    # The Claude client (WORKFLOW_LLM_PROVIDER=anthropic) names its own provider and tier models.
    provider = client_provider(inner, provider)
    model = client_model_id(inner, request)
    messages = getattr(request, "messages", ()) or ()
    contents = [item[1] for item in messages if isinstance(item, (tuple, list)) and len(item) == 2]
    tokens = estimate_tokens(*contents, getattr(request, "output_schema_json", "")) + max(1, int(output_tokens))
    max_wait: Optional[float] = None
    deadline = getattr(request, "deadline_epoch", None)
    if isinstance(deadline, (int, float)) and not isinstance(deadline, bool):
        max_wait = max(0.0, min(registry.model_limit(provider, model).max_wait_seconds, float(deadline) - time.time()))
    with registry.model_call(provider, model, tokens=tokens, max_wait_seconds=max_wait):
        return inner.invoke(request)


class RateLimitedModelClient:
    """A ``ModelClient`` wrapper that applies :func:`limited_invoke` (for compositions without the budget wrapper)."""

    def __init__(self, inner: Any, *, provider: str = "openai", registry: Optional[RateLimitRegistry] = None) -> None:
        if not callable(getattr(inner, "invoke", None)):
            raise TypeError("rate limited model client requires a model client")
        self._inner = inner
        self._provider = provider
        self._registry = registry

    @property
    def inner(self) -> Any:
        return self._inner

    def invoke(self, request: Any) -> Any:
        return limited_invoke(self._inner, request, provider=self._provider, registry=self._registry)
