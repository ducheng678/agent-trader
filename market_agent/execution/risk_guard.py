"""Deterministic pre-trade guard that bounds loss independently of any model.

Every order that can increase exposure passes ``PreTradeGuard.check_risk_increase``
before it reaches the exchange. Orders that only reduce exposure (reduce-only
exits, cancels, closes) are never blocked, including while trading is halted.

The guard fails closed: unknown equity, a malformed state file or an
unreadable halt file all reject the order.

SAFE-01 (P7) adds checks on facts only the gateway knows, bound with
:func:`bound_order_inputs`: the total notional across every symbol, the entry
price against a fresh mark, the age of that mark read, the age of the event
behind an event-triggered decision, and the planned loss to the stop (a strict
process refuses a risk increase with no stop unless it is a hedge leg). Each
fails closed on an unknown input. Every check returns a :class:`RiskDecision`
(blueprint 3.4) that keeps the :class:`GuardDecision` attributes.

Release sign-off: a ``releases.json`` entry whose ``author`` or
``second_approver`` still starts with ``UNSIGNED:`` is listed but not signed;
:meth:`RiskLimits.from_env` refuses its limits in a strict process (and always
for the live preset) until a person replaces the placeholder.

Failover (SAFE-07): the halt file and ``risk_guard_state.json`` are per host.
When a lease backend is configured, :class:`SharedSafetyState` keeps both in
the lease's Redis as well and mirrors them to the local files, so a standby
that takes over sees the halt and the daily-loss and drawdown baselines of
the trader it replaces (see :meth:`SharedSafetyState.sync`).
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import math
import os
import socket
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Sequence

_logger = logging.getLogger("market_agent.execution.risk_guard")

DEFAULT_HALT_PATH = "runtime/trading_halt.json"
DEFAULT_STATE_PATH = "runtime/risk_guard_state.json"


def _canonical_symbol(symbol: str) -> str:
    return str(symbol or "").strip().upper()


@dataclass(frozen=True)
class RiskLimits:
    """Hard limits. A value of 0 disables that particular cap."""

    max_leverage: int = 5
    max_position_notional_to_equity: float = 3.0
    max_order_notional_usd: float = 0.0
    max_position_notional_usd: float = 0.0
    daily_loss_limit_ratio: float = 0.03
    max_drawdown_ratio: float = 0.10
    max_risk_orders_per_minute: int = 6
    symbol_allowlist: frozenset[str] = field(default_factory=frozenset)
    halt_path: str = DEFAULT_HALT_PATH
    state_path: str = DEFAULT_STATE_PATH

    # Planned loss per trade (stop-derived sizing); carried here so every
    # consumer reads the same policy. The sizing target, not a guard check.
    max_planned_loss_ratio: float = 0.01
    policy_preset: str = ""
    policy_hash: str = ""

    # SAFE-01 checks (0 disables each; the code defaults are off so a guard
    # built by hand checks only what it names, the policy presets turn them on).
    # Total notional of every open position after this order, across symbols.
    max_total_notional_usd: float = 0.0
    max_total_notional_to_equity: float = 0.0
    # |entry - mark| / mark, a fraction (0.02 = 2%).
    max_entry_deviation_from_mark: float = 0.0
    # Age of the mark price read the band is checked against.
    max_mark_age_seconds: float = 0.0
    # Age of the event behind an event-triggered decision.
    max_event_age_seconds: float = 0.0
    # Planned loss of this order to its stop, as a fraction of equity (the
    # hard ceiling; ``max_planned_loss_ratio`` is the sizing target). While
    # enabled, a strict process refuses a risk increase with no known stop
    # unless it is an explicit hedge leg.
    max_planned_loss_to_equity: float = 0.0

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "RiskLimits":
        """Limits from the active security policy preset (``SECURITY_POLICY_PRESET``).

        ``RISK_*`` and ``MAX_PLANNED_LOSS_RATIO`` overrides are honoured only in
        the dev preset and refused otherwise (``PolicyError``). Live trading
        needs an explicit non-dev preset; the live preset needs a released
        policy hash. The halt and state paths stay environment settings.
        """
        from market_agent.security.policy import risk_settings

        source = os.environ if env is None else env
        policy, values = risk_settings(source)
        unsigned = unsigned_release_problem(policy.preset, policy.hash)
        if unsigned:
            from market_agent.security.environment import is_strict
            from market_agent.security.policy import RELEASE_REQUIRED_PRESETS, PolicyError

            if is_strict(source) or policy.preset in RELEASE_REQUIRED_PRESETS:
                raise PolicyError(unsigned)
            _logger.warning("%s (accepted only in a relaxed process)", unsigned)
        return cls(
            max_leverage=int(values["max_leverage"]),
            max_position_notional_to_equity=float(values["max_position_notional_to_equity"]),
            max_order_notional_usd=float(values["max_order_notional_usd"]),
            max_position_notional_usd=float(values["max_position_notional_usd"]),
            daily_loss_limit_ratio=float(values["daily_loss_limit_ratio"]),
            max_drawdown_ratio=float(values["max_drawdown_ratio"]),
            max_risk_orders_per_minute=int(values["max_risk_orders_per_minute"]),
            symbol_allowlist=frozenset(_canonical_symbol(item) for item in values["symbol_allowlist"] if str(item).strip()),
            halt_path=halt_path_from_env(source),
            state_path=str(source.get("RISK_GUARD_STATE_PATH", "") or DEFAULT_STATE_PATH),
            max_planned_loss_ratio=float(values["max_planned_loss_ratio"]),
            policy_preset=policy.preset,
            policy_hash=policy.hash,
            max_total_notional_usd=float(values["max_total_notional_usd"]),
            max_total_notional_to_equity=float(values["max_total_notional_to_equity"]),
            max_entry_deviation_from_mark=float(values["max_entry_deviation_from_mark"]),
            max_mark_age_seconds=float(values["max_mark_age_seconds"]),
            max_event_age_seconds=float(values["max_event_age_seconds"]),
            max_planned_loss_to_equity=float(values["max_planned_loss_to_equity"]),
        )

    def scaled_for_canary(self, fraction: float) -> "RiskLimits":
        """These limits shrunk to a canary ``fraction`` in (0, 1] (blueprint 12, stage 3).

        Used only for intents from the governed workflow. Only the exposure
        caps are scaled: leverage (floored at 1), position-to-equity, order,
        position and total notional, total-to-equity, the planned loss per
        trade (sizing target and guard ceiling) and the count of
        risk-increasing orders per minute (floored at 1). The price band and
        the mark and event ages are not exposure caps and stay as they are. A cap that is 0
        (disabled) stays disabled, so the ratio caps still bound the canary.

        The daily-loss and drawdown limits are NOT scaled: the guard measures
        them against the whole account's equity (day start and peak), so a
        canary-scaled ratio would halt the entire trader on account-level
        moves that have nothing to do with the canary. They stay the
        account-wide limits. Halt and allowlist are unchanged.
        """
        value = float(fraction)
        if not 0.0 < value <= 1.0:
            raise ValueError("canary_fraction must be in (0, 1]")
        if value == 1.0:
            return self

        def shrink(cap: float) -> float:
            return float(cap) * value if cap > 0 else 0.0

        return replace(
            self,
            max_leverage=max(1, int(self.max_leverage * value)) if self.max_leverage > 0 else 0,
            max_position_notional_to_equity=shrink(self.max_position_notional_to_equity),
            max_order_notional_usd=shrink(self.max_order_notional_usd),
            max_position_notional_usd=shrink(self.max_position_notional_usd),
            max_planned_loss_ratio=shrink(self.max_planned_loss_ratio),
            max_total_notional_usd=shrink(self.max_total_notional_usd),
            max_total_notional_to_equity=shrink(self.max_total_notional_to_equity),
            max_planned_loss_to_equity=shrink(self.max_planned_loss_to_equity),
            max_risk_orders_per_minute=(
                max(1, int(self.max_risk_orders_per_minute * value)) if self.max_risk_orders_per_minute > 0 else 0
            ),
        )


def halt_path_from_env(env: Optional[Mapping[str, str]] = None) -> str:
    """Halt file path without loading the policy, so halt and flatten work even when the policy refuses to load."""
    source = os.environ if env is None else env
    return str(source.get("TRADING_HALT_PATH", "") or DEFAULT_HALT_PATH)


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    code: str
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {"allowed": self.allowed, "code": self.code, "message": self.message}


_ALLOW = GuardDecision(True, "allowed", "Pre-trade guard passed.")


# ---------------------------------------------------------------------------
# RiskDecision (blueprint 3.4) and the order facts the SAFE-01 checks need

RISK_DECISION_FORMAT = "risk-decision-v1"
OUTCOME_ALLOW = "allow"
OUTCOME_REJECT = "reject"
# Risk increases are refused but reductions (exits, cancels, closes) are
# allowed: a halt, or a daily-loss or drawdown limit that tripped the halt.
OUTCOME_REDUCE_ONLY = "reduce_only_allowed"
RISK_OUTCOMES = (OUTCOME_ALLOW, OUTCOME_REJECT, OUTCOME_REDUCE_ONLY)
_REDUCE_ONLY_CODES = frozenset({"trading_halted", "daily_loss_limit", "max_drawdown"})
# A mark read or event time this far in the future is malformed, not fresh.
MAX_MARK_CLOCK_SKEW_SECONDS = 5.0
MAX_EVENT_CLOCK_SKEW_SECONDS = 60.0


@dataclass(frozen=True)
class LimitCheck:
    """One limit the guard evaluated: its name, the limit, the observed value and the verdict."""

    name: str
    limit: Any
    observed: Any
    passed: bool

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "limit": self.limit, "observed": self.observed, "passed": self.passed}


@dataclass(frozen=True)
class OrderInputs:
    """Facts about one risk-increasing order that only its caller knows.

    The gateway fills these from the exchange snapshot, a fresh mark read and
    the order context (:mod:`market_agent.risk_engine.origin_trace`). ``None``
    means unknown, and an enabled check fails closed on an unknown input.
    """

    intent_id: str = ""
    side: str = ""
    # The price the order is expected to fill at (mid for a market order,
    # the limit price for a limit order).
    entry_price: Optional[float] = None
    mark_price: Optional[float] = None
    # Epoch seconds of the read that returned ``mark_price``.
    mark_read_at: Optional[float] = None
    mark_error: str = ""
    # Total notional of every open position, all symbols, after this order.
    total_notional_usd: Optional[float] = None
    positions_error: str = ""
    stop_price: Optional[float] = None
    hedge: bool = False
    # Event-triggered decision: the event's epoch seconds (None: undated).
    event_triggered: bool = False
    event_time: Optional[float] = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "intent_id": self.intent_id, "side": self.side, "entry_price": self.entry_price,
            "mark_price": self.mark_price, "mark_read_at": self.mark_read_at, "mark_error": self.mark_error,
            "total_notional_usd": self.total_notional_usd, "positions_error": self.positions_error,
            "stop_price": self.stop_price, "hedge": self.hedge,
            "event_triggered": self.event_triggered, "event_time": self.event_time,
        }


_order_inputs: contextvars.ContextVar[Optional[OrderInputs]] = contextvars.ContextVar(
    "market_agent_risk_order_inputs", default=None
)


@contextlib.contextmanager
def bound_order_inputs(inputs: Optional[OrderInputs]) -> Iterator[Optional[OrderInputs]]:
    """Make ``inputs`` the order facts of every ``check_risk_increase`` in the block.

    A context variable rather than an argument, so a guard subclass that
    overrides ``check_risk_increase`` with the original signature (the
    governed-intent guard) still passes them through to the checks.
    """
    token = _order_inputs.set(inputs)
    try:
        yield inputs
    finally:
        _order_inputs.reset(token)


@dataclass(frozen=True)
class RiskDecision(GuardDecision):
    """Blueprint 3.4 ``RiskDecision``, computed only by code.

    ``allowed``, ``code`` and ``message`` keep the :class:`GuardDecision`
    contract. ``outcome`` is ``allow``, ``reject`` or ``reduce_only_allowed``;
    ``size`` is the order size as checked (base units, ``None`` when no entry
    price was known); ``limits_checked`` lists every limit evaluated, in
    order, up to the first that failed.
    """

    intent_id: str = ""
    outcome: str = OUTCOME_ALLOW
    symbol: str = ""
    size: Optional[float] = None
    notional_usd: float = 0.0
    leverage: int = 0
    limits_checked: tuple[LimitCheck, ...] = ()
    reason_codes: tuple[str, ...] = ()
    policy_version: str = ""
    policy_hash: str = ""
    timestamp: float = 0.0
    format: str = RISK_DECISION_FORMAT

    def as_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "code": self.code,
            "message": self.message,
            "format": self.format,
            "intent_id": self.intent_id,
            "outcome": self.outcome,
            "symbol": self.symbol,
            "size": self.size,
            "notional_usd": self.notional_usd,
            "leverage": self.leverage,
            "limits_checked": [item.as_dict() for item in self.limits_checked],
            "reason_codes": list(self.reason_codes),
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_guard_decision(
        cls,
        decision: GuardDecision,
        *,
        limits: Optional["RiskLimits"] = None,
        symbol: str = "",
        notional_usd: float = 0.0,
        leverage: int = 0,
        inputs: Optional[OrderInputs] = None,
        timestamp: Optional[float] = None,
    ) -> "RiskDecision":
        """``decision`` as a RiskDecision (a guard subclass may still return a plain GuardDecision)."""
        if isinstance(decision, RiskDecision):
            return decision
        return _risk_decision(
            decision.allowed, decision.code, decision.message, limits=limits, symbol=symbol,
            notional_usd=notional_usd, leverage=leverage, inputs=inputs, checks=(),
            timestamp=time.time() if timestamp is None else timestamp,
        )


def _policy_version(limits: Optional["RiskLimits"]) -> str:
    if limits is None or not limits.policy_preset:
        return "unversioned"
    return f"{limits.policy_preset}@{limits.policy_hash[:12]}" if limits.policy_hash else limits.policy_preset


def _risk_decision(
    allowed: bool,
    code: str,
    message: str,
    *,
    limits: Optional["RiskLimits"],
    symbol: str,
    notional_usd: float,
    leverage: int,
    inputs: Optional[OrderInputs],
    checks: Sequence[LimitCheck],
    timestamp: float,
) -> RiskDecision:
    entry = inputs.entry_price if inputs is not None else None
    size = notional_usd / entry if entry is not None and entry > 0 else None
    if allowed:
        outcome = OUTCOME_ALLOW
    elif code in _REDUCE_ONLY_CODES:
        outcome = OUTCOME_REDUCE_ONLY
    else:
        outcome = OUTCOME_REJECT
    return RiskDecision(
        allowed, code, message,
        intent_id=inputs.intent_id if inputs is not None else "",
        outcome=outcome,
        symbol=symbol,
        size=size,
        notional_usd=float(notional_usd),
        leverage=int(leverage or 0),
        limits_checked=tuple(checks),
        reason_codes=() if allowed else (code,),
        policy_version=_policy_version(limits),
        policy_hash=limits.policy_hash if limits is not None else "",
        timestamp=float(timestamp),
    )


def _finite(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _positive_or_none(value: Any) -> Optional[float]:
    number = _finite(value)
    return number if number is not None and number > 0 else None


# ---------------------------------------------------------------------------
# Release sign-off placeholders

# A release field a person must still sign holds this prefix. The release is
# listed (so the preset validates and the policy diff sees its direction) but
# the guard refuses to load its limits in a strict process, and always for the
# live preset, until a person replaces the placeholder with their name.
UNSIGNED_PREFIX = "UNSIGNED:"
_SIGNOFF_FIELDS = ("author", "second_approver")


def is_unsigned(value: Any) -> bool:
    return str(value or "").strip().upper().startswith(UNSIGNED_PREFIX)


def unsigned_release_problem(preset: str, digest: str, policy_dir: Optional[Path] = None) -> str:
    """Why the release of ``preset``/``digest`` is not signed yet ("" when it is, or is not listed).

    Every listed release of that hash is considered; one whose sign-off
    fields hold no placeholder is enough.
    """
    from market_agent.security.policy import PolicyError, load_releases

    try:
        releases = [item for item in load_releases(policy_dir)
                    if item.get("preset") == preset and item.get("hash") == digest]
    except PolicyError:
        return ""  # the release check in the policy loader reports an unreadable releases.json
    if not releases:
        return ""
    pending: list[str] = []
    for item in releases:
        unsigned = [name for name in _SIGNOFF_FIELDS if is_unsigned(item.get(name))]
        if not unsigned:
            return ""
        pending.extend(unsigned)
    names = ", ".join(sorted(set(pending)))
    return (
        f"policy preset {preset!r} release {digest[:12]} is not signed: {names} still hold an "
        f"{UNSIGNED_PREFIX} placeholder in security/policy/releases.json; a person must sign it "
        "before this process may increase risk"
    )


# The halt file and the guard state (and their mirrors of the shared ones) are
# group-readable: in production they live in the shared safety directory
# (setgid, group agent-trader-sign, deploy/systemd/agent-trader-signer.service),
# so the signer, a member of that group, reads the halt and its reason. Never
# world-readable, and only the owner writes.
SAFETY_FILE_MODE = 0o640


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        os.fchmod(fd, SAFETY_FILE_MODE)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(payload), handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


class HaltSwitch:
    """File-backed trading halt shared by every process on the host.

    The file is re-read on every check, so ``halt`` from another process takes
    effect on the next order. Only a person clears it (``resume``). With a lease
    backend, ``halt`` and ``resume`` also write the shared halt and the file is
    kept in step with it (:class:`SharedSafetyState`), so a halt on any host
    halts every host.
    """

    def __init__(self, path: str | os.PathLike[str] = DEFAULT_HALT_PATH):
        self.path = Path(path)

    def status(self) -> dict[str, Any]:
        if str(os.getenv("TRADING_HALTED", "") or "").strip().lower() in {"1", "true", "yes", "on"}:
            return {"halted": True, "reason": "TRADING_HALTED environment flag", "source": "env"}
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {"halted": False}
        except OSError as exc:
            return {"halted": True, "reason": f"halt file unreadable: {exc}", "source": "error"}
        try:
            data = json.loads(raw or "{}")
        except json.JSONDecodeError:
            return {"halted": True, "reason": "halt file is not valid JSON", "source": "error"}
        if not isinstance(data, dict):
            return {"halted": True, "reason": "halt file is malformed", "source": "error"}
        return {"halted": True, **data}

    def is_halted(self) -> bool:
        return bool(self.status().get("halted"))

    def halt(self, reason: str, *, actor: str = "operator") -> dict[str, Any]:
        payload = {
            "reason": str(reason or "unspecified"),
            "actor": str(actor or "operator"),
            "halted_at": datetime.now(timezone.utc).isoformat(),
            "host": socket.gethostname(),
        }
        created = False
        with _SAFETY_IO_LOCK:
            if not self.path.exists():
                _atomic_write_json(self.path, payload)
                created = True
            # Halted anywhere means halted everywhere: write through to the
            # shared store (the sync pushes it later when this fails).
            store = _shared_store_for(self.path, build=True)
            if store is not None:
                store.push_local_halt(self.path)
        if created:
            # SAFE-02 / blueprint 6.5: every halt is journaled (kind halt_control).
            # Best effort: a journal failure never stops the halt.
            from market_agent.execution.halt_control import journal_halt_event

            journal_halt_event("halt", {**payload, "halt_path": str(self.path)})
        return self.status()

    def resume(self) -> dict[str, Any]:
        with _SAFETY_IO_LOCK:
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            shared_error = ""
            store = _shared_store_for(self.path, build=True)
            if store is not None:
                try:
                    store.clear_halt()
                except Exception as exc:  # reported; the sync re-halts from the shared halt
                    shared_error = f"shared halt not cleared ({type(exc).__name__})"
            elif _shared_configured() and _same_path(self.path, Path(halt_path_from_env())):
                shared_error = "shared safety state unavailable"
        status = self.status()
        if shared_error:
            # The shared halt still stands: the next sync halts this host again.
            status["shared_resume_error"] = shared_error
        return status


# ---------------------------------------------------------------------------
# Shared halt and guard state (SAFE-07 failover)

SHARED_KEY_PREFIX = "agent-trader:safety"
_SAFETY_IO_LOCK = threading.RLock()
_installed_store: Optional["SharedSafetyState"] = None
_built_store: Optional["SharedSafetyState"] = None
_built_store_failed = False


def _float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def merge_guard_state(first: Optional[Mapping[str, Any]], second: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """The more conservative of two guard states.

    The peak equity is the higher one (a deeper measured drawdown). The day
    is the later one; for the same day the day-start equity is the higher
    one (a larger measured daily loss). Other keys are kept, ``first`` wins.
    """
    a = dict(first or {})
    b = dict(second or {})
    merged = {**b, **a}
    peak = max(_float(a.get("peak_equity_usd")), _float(b.get("peak_equity_usd")))
    if peak > 0:
        merged["peak_equity_usd"] = peak
    day_a, day_b = str(a.get("day") or ""), str(b.get("day") or "")
    if day_a == day_b:
        start = max(_float(a.get("day_start_equity_usd")), _float(b.get("day_start_equity_usd")))
        if start > 0:
            merged["day_start_equity_usd"] = start
    else:
        later = a if day_a > day_b else b
        merged["day"] = later.get("day")
        if "day_start_equity_usd" in later:
            merged["day_start_equity_usd"] = later["day_start_equity_usd"]
        else:
            merged.pop("day_start_equity_usd", None)
    return merged


def _decode(raw: Any) -> Optional[dict[str, Any]]:
    if raw is None:
        return None
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    data = json.loads(text or "{}")
    if not isinstance(data, dict):
        raise ValueError("shared safety record is malformed")
    return data


def _read_local_halt(path: Path) -> tuple[bool, Optional[dict[str, Any]]]:
    """``(exists, record)``; ``record`` is None when the file exists but cannot be parsed."""
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return False, None
    except OSError:
        return True, None
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return True, None
    return True, data if isinstance(data, dict) else None


def _same_path(first: Path, second: Path) -> bool:
    try:
        return first.resolve() == second.resolve()
    except OSError:
        return str(first) == str(second)


class SharedSafetyState:
    """The halt flag and the guard state of one account and network, in the lease's Redis.

    Keys: ``agent-trader:safety:<network>:<account>:halt`` and ``...:risk_guard_state``
    (JSON). ``client`` needs get, set(nx) and delete. Rules (:meth:`sync`):

    - a halt in either place halts both: a shared halt is mirrored to the
      local halt file, a local halt is pushed to the shared key;
    - a local halt that was already in the shared store (``"shared": true``)
      and is gone from it was resumed by a person: the local copy is removed;
    - the guard states are merged with :func:`merge_guard_state` (the more
      conservative baseline wins) and written to both.

    Only a person clears a halt (:meth:`HaltSwitch.resume` clears both).
    """

    def __init__(self, client: Any, *, account_address: str, network: str,
                 halt_path: str | os.PathLike[str], state_path: str | os.PathLike[str],
                 monotonic: Callable[[], float] = time.monotonic) -> None:
        from market_agent.execution.lease import lease_key

        base = lease_key(account_address, network).replace("agent-trader:lease", SHARED_KEY_PREFIX, 1)
        self._client = client
        self.halt_key = f"{base}:halt"
        self.state_key = f"{base}:risk_guard_state"
        self.halt_path = Path(halt_path)
        self.state_path = Path(state_path)
        self._monotonic = monotonic
        self._cached_state: dict[str, Any] = {}
        self.last_sync_ok: Optional[float] = None
        self.last_sync_error = ""
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> Optional["SharedSafetyState"]:
        """The store on this environment's lease backend, or None when none is configured."""
        from market_agent.execution.lease import LeaseConfig

        source = os.environ if env is None else env
        config = LeaseConfig.from_env(source)
        if not config.configured:
            return None
        import redis

        client = redis.Redis.from_url(config.redis_url, socket_timeout=2.0, socket_connect_timeout=2.0,
                                      decode_responses=True)
        return cls(client, account_address=str(source.get("HL_ACCOUNT_ADDRESS", "") or ""),
                   network=str(source.get("HYPERLIQUID_NETWORK", "") or "mainnet"),
                   halt_path=halt_path_from_env(source),
                   state_path=str(source.get("RISK_GUARD_STATE_PATH", "") or DEFAULT_STATE_PATH))

    # ---- shared records ----------------------------------------------------
    def read_halt(self) -> Optional[dict[str, Any]]:
        return _decode(self._client.get(self.halt_key))

    def clear_halt(self) -> None:
        self._client.delete(self.halt_key)

    def read_state(self) -> dict[str, Any]:
        return _decode(self._client.get(self.state_key)) or {}

    def cached_state(self) -> dict[str, Any]:
        return dict(self._cached_state)

    def push_local_halt(self, path: Optional[Path] = None) -> bool:
        """Write the local halt to the shared key (a halt already there stays). Never raises."""
        target = path or self.halt_path
        with _SAFETY_IO_LOCK:
            exists, record = _read_local_halt(target)
            if not exists:
                return False
            payload = dict(record) if record is not None else {
                "reason": f"halt file on {socket.gethostname()} is unreadable", "actor": "failover",
                "halted_at": datetime.now(timezone.utc).isoformat()}
            payload.pop("shared", None)
            payload.pop("mirrored", None)
            payload.setdefault("host", socket.gethostname())
            try:
                self._client.set(self.halt_key, json.dumps(payload, sort_keys=True), nx=True)
            except Exception as exc:  # the next sync pushes it again
                _logger.error("shared halt %s not written: %s", self.halt_key, type(exc).__name__)
                return False
            if record is not None and not record.get("shared"):
                try:
                    _atomic_write_json(target, {**record, "shared": True})
                except OSError:
                    pass
            return True

    # ---- sync ----------------------------------------------------------------
    def sync(self) -> dict[str, Any]:
        """Reconcile the local halt file and guard state with the shared ones. Raises when Redis is unreadable."""
        with _SAFETY_IO_LOCK:
            shared_halt = self.read_halt()
            shared_state = self.read_state()
            exists, local_halt = _read_local_halt(self.halt_path)
            action = "none"
            if shared_halt is not None:
                if not exists:
                    _atomic_write_json(self.halt_path, {**shared_halt, "shared": True, "mirrored": True})
                    action = "mirrored_shared_halt"
                elif local_halt is not None and not local_halt.get("shared"):
                    _atomic_write_json(self.halt_path, {**local_halt, "shared": True})
                    action = "already_halted"
                else:
                    action = "halted"
            elif exists:
                if local_halt is not None and local_halt.get("shared"):
                    # It was in the shared store and a person cleared it there.
                    try:
                        self.halt_path.unlink()
                    except FileNotFoundError:
                        pass
                    action = "resumed_elsewhere"
                elif self.push_local_halt():
                    action = "pushed_local_halt"
                else:
                    raise ConnectionError("the local halt could not be written to the shared store")
            try:
                local_state: Any = json.loads(self.state_path.read_text(encoding="utf-8") or "{}")
            except FileNotFoundError:
                local_state = {}
            except (OSError, ValueError):
                local_state = None  # the guard fails closed on it; a person repairs the file
            merged = merge_guard_state(local_state if isinstance(local_state, dict) else {}, shared_state)
            if isinstance(local_state, dict) and merged != local_state:
                _atomic_write_json(self.state_path, merged)
            if merged != shared_state:
                self._client.set(self.state_key, json.dumps(merged, sort_keys=True))
            self._cached_state = merged
            self.last_sync_ok = self._monotonic()
            self.last_sync_error = ""
            return {"halt": action, "state": merged}

    def sync_or_halt(self, reason: str) -> dict[str, Any]:
        """:meth:`sync`; when the shared state is unreadable, halt locally (exits keep working)."""
        try:
            return self.sync()
        except Exception as exc:  # fail closed for risk increases
            self.last_sync_error = type(exc).__name__
            message = f"{reason}: shared safety state unreadable ({type(exc).__name__}); reconcile before trading"
            _logger.error(message)
            with _SAFETY_IO_LOCK:
                if not self.halt_path.exists():
                    _atomic_write_json(self.halt_path, {
                        "reason": message, "actor": "failover", "host": socket.gethostname(),
                        "halted_at": datetime.now(timezone.utc).isoformat()})
            return {"halt": "halted_unreadable", "error": type(exc).__name__}

    def start_sync(self, interval_seconds: float) -> None:
        interval = max(0.05, float(interval_seconds))

        def loop() -> None:
            while not self._stop.wait(interval):
                try:
                    self.sync()
                except Exception as exc:  # retried next interval; the lease gates trading
                    self.last_sync_error = type(exc).__name__
                    _logger.error("shared safety state sync failed: %s", type(exc).__name__)

        self._stop.clear()
        self._thread = threading.Thread(target=loop, name="shared-safety-sync", daemon=True)
        self._thread.start()

    def stop_sync(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        self._thread = None


def install_shared_safety_state(store: Optional[SharedSafetyState]) -> None:
    """Make ``store`` the one every halt switch and guard of this process uses (None clears it)."""
    global _installed_store
    _installed_store = store


def shared_safety_state() -> Optional[SharedSafetyState]:
    return _installed_store


def _shared_configured() -> bool:
    return bool(str(os.environ.get("TRADER_LEASE_BACKEND", "") or "").strip())


def _shared_store_for(path: Path, *, kind: str = "halt", build: bool = False) -> Optional[SharedSafetyState]:
    """The shared store bound to ``path``: the installed one, or (``build``) one from the environment."""
    global _built_store, _built_store_failed
    store = _installed_store
    if store is None and build and _shared_configured():
        if _built_store is None and not _built_store_failed:
            try:
                _built_store = SharedSafetyState.from_env()
            except Exception as exc:  # the local halt still applies
                _logger.error("shared safety state unavailable: %s", type(exc).__name__)
                _built_store_failed = True
        store = _built_store
    if store is None:
        return None
    bound = store.halt_path if kind == "halt" else store.state_path
    return store if _same_path(bound, path) else None

def start_shared_safety_for_lease(held: Any, env: Optional[Mapping[str, str]] = None) -> SharedSafetyState:
    """At takeover: sync the shared halt and guard state on the lease's Redis, install the store, keep it synced.

    Unreadable shared state halts this host (exits allowed) before anything trades.
    """
    source = os.environ if env is None else env
    store = SharedSafetyState(
        held._client,
        account_address=str(source.get("HL_ACCOUNT_ADDRESS", "") or ""),
        network=str(source.get("HYPERLIQUID_NETWORK", "") or "mainnet"),
        halt_path=halt_path_from_env(source),
        state_path=str(source.get("RISK_GUARD_STATE_PATH", "") or DEFAULT_STATE_PATH),
    )
    result = store.sync_or_halt(f"trader lease takeover (token {getattr(held, 'token', None)})")
    _logger.warning("shared safety state at takeover: halt=%s", result.get("halt"))
    install_shared_safety_state(store)
    store.start_sync(max(0.05, float(getattr(held, "ttl_ms", 15_000)) / 3000.0))
    return store



class PreTradeGuard:
    def __init__(
        self,
        limits: RiskLimits,
        *,
        clock: Callable[[], float] = time.time,
        halt_switch: Optional[HaltSwitch] = None,
        strict: Optional[Callable[[], bool]] = None,
    ):
        self.limits = limits
        self._clock = clock
        # Strict mode (security.environment.is_strict) when None; tests pass a callable.
        self._strict_mode = strict
        self.halt_switch = halt_switch or HaltSwitch(limits.halt_path)
        self._state_path = Path(limits.state_path)
        self._order_times: list[float] = []
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "PreTradeGuard":
        return cls(RiskLimits.from_env(env))

    @classmethod
    def for_governed_intents(cls, canary_fraction: float, env: Optional[Mapping[str, str]] = None) -> "PreTradeGuard":
        """The guard for governed-workflow intents: policy limits scaled by the canary fraction."""
        return cls(RiskLimits.from_env(env).scaled_for_canary(canary_fraction))

    # ---- leverage -------------------------------------------------------
    def cap_leverage(self, requested_leverage: int) -> int:
        requested = max(0, int(requested_leverage or 0))
        if self.limits.max_leverage <= 0:
            return requested
        return min(requested, self.limits.max_leverage)

    # ---- equity tracking -------------------------------------------------
    def _load_state(self) -> dict[str, Any]:
        try:
            data = json.loads(self._state_path.read_text(encoding="utf-8") or "{}")
        except FileNotFoundError:
            return {}
        if not isinstance(data, dict):
            raise ValueError("risk guard state is malformed")
        return data

    def _check_equity(self, equity: float) -> Optional[GuardDecision]:
        day = datetime.fromtimestamp(self._clock(), tz=timezone.utc).date().isoformat()
        with _SAFETY_IO_LOCK:
            try:
                state = self._load_state()
            except (OSError, ValueError) as exc:
                return GuardDecision(False, "risk_state_unavailable", f"Risk guard state unreadable: {exc}")
            store = _shared_store_for(self._state_path, kind="state")
            if store is not None:
                # The shared baselines as of the last sync (no backend call on the order path).
                state = merge_guard_state(state, store.cached_state())
            if state.get("day") != day:
                state["day"] = day
                state["day_start_equity_usd"] = equity
            state["peak_equity_usd"] = max(float(state.get("peak_equity_usd", 0.0) or 0.0), equity)
            try:
                _atomic_write_json(self._state_path, state)
            except OSError as exc:
                return GuardDecision(False, "risk_state_unavailable", f"Risk guard state not writable: {exc}")
        day_start = float(state.get("day_start_equity_usd", equity) or equity)
        peak = float(state["peak_equity_usd"])
        if self.limits.daily_loss_limit_ratio > 0 and day_start > 0:
            daily_loss = (day_start - equity) / day_start
            if daily_loss >= self.limits.daily_loss_limit_ratio:
                reason = f"daily loss {daily_loss:.2%} reached limit {self.limits.daily_loss_limit_ratio:.2%}"
                self.halt_switch.halt(reason, actor="risk_guard")
                return GuardDecision(False, "daily_loss_limit", reason)
        if self.limits.max_drawdown_ratio > 0 and peak > 0:
            drawdown = (peak - equity) / peak
            if drawdown >= self.limits.max_drawdown_ratio:
                reason = f"drawdown {drawdown:.2%} reached limit {self.limits.max_drawdown_ratio:.2%}"
                self.halt_switch.halt(reason, actor="risk_guard")
                return GuardDecision(False, "max_drawdown", reason)
        return None

    def daily_loss_ratio(self, equity: Any) -> Optional[float]:
        """Read-only: today's loss as a fraction of the persisted day-start equity.

        ``None`` when it cannot be known without writing state: equity unknown,
        state unreadable, or no day-start recorded for today yet (the guard
        records it on the first risk-increase check of the day). A gain is 0.
        """
        try:
            value = float(equity)
        except (TypeError, ValueError):
            return None
        if not value > 0.0:
            return None
        try:
            state = self._load_state()
        except (OSError, ValueError):
            return None
        day = datetime.fromtimestamp(self._clock(), tz=timezone.utc).date().isoformat()
        if state.get("day") != day:
            return None
        try:
            day_start = float(state.get("day_start_equity_usd", 0.0) or 0.0)
        except (TypeError, ValueError):
            return None
        if not day_start > 0.0:
            return None
        return max(0.0, (day_start - value) / day_start)

    # ---- main check -----------------------------------------------------
    def check_risk_increase(
        self,
        *,
        symbol: str,
        order_notional_usd: float,
        resulting_position_notional_usd: float,
        leverage: int,
        account_equity_usd: Any,
    ) -> GuardDecision:
        """The :class:`RiskDecision` for one risk-increasing order (typed as its base class,
        so guard subclasses that predate it keep a compatible override).

        The order facts the SAFE-01 checks need are bound with
        :func:`bound_order_inputs`; without them each enabled check of that
        kind fails closed.
        """
        # OBS-02: the risk decision is one span in the event's trace.
        from market_agent.ops import tracing

        facts = _order_inputs.get()
        with tracing.risk_span(symbol=symbol, order_notional_usd=order_notional_usd, leverage=leverage) as span:
            decision = self._check_risk_increase(
                symbol=symbol, order_notional_usd=order_notional_usd,
                resulting_position_notional_usd=resulting_position_notional_usd, leverage=leverage,
                account_equity_usd=account_equity_usd, inputs=facts,
            )
            span.set_outcome("allowed" if decision.allowed else "rejected",
                             **{"market_agent.risk.code": decision.code})
            return decision

    def _check_risk_increase(
        self,
        *,
        symbol: str,
        order_notional_usd: float,
        resulting_position_notional_usd: float,
        leverage: int,
        account_equity_usd: Any,
        inputs: Optional[OrderInputs] = None,
    ) -> RiskDecision:
        facts = inputs if inputs is not None else OrderInputs()
        canonical = _canonical_symbol(symbol)
        checks: list[LimitCheck] = []
        order_notional = max(0.0, _finite(order_notional_usd) or 0.0)
        now = self._clock()

        def decide(allowed: bool, code: str, message: str) -> RiskDecision:
            return _risk_decision(
                allowed, code, message, limits=self.limits, symbol=canonical, notional_usd=order_notional,
                leverage=int(leverage or 0), inputs=facts, checks=checks, timestamp=now,
            )

        def check(name: str, limit: Any, observed: Any, passed: bool) -> bool:
            checks.append(LimitCheck(name, limit, observed, bool(passed)))
            return bool(passed)

        with self._lock:
            halt = self.halt_switch.status()
            if not check("trading_halt", False, bool(halt.get("halted")), not halt.get("halted")):
                return decide(False, "trading_halted", f"Trading halted: {halt.get('reason', 'unspecified')}")
            allowlist = self.limits.symbol_allowlist
            if allowlist and not check("symbol_allowlist", sorted(allowlist), canonical, canonical in allowlist):
                return decide(False, "symbol_not_allowed", f"{canonical or '<empty>'} is not in the risk policy symbol allowlist.")
            equity = _positive_or_none(account_equity_usd)
            if equity is None:
                check("account_equity_known", "> 0", _finite(account_equity_usd), False)
                return decide(False, "equity_unknown", "Account equity is unknown or non-positive.")
            check("account_equity_known", "> 0", equity, True)
            raw_position = _finite(resulting_position_notional_usd) if resulting_position_notional_usd is not None else 0.0
            if (order_notional_usd is not None and _finite(order_notional_usd) is None) or raw_position is None:
                check("order_notional_finite", "finite", repr(order_notional_usd), False)
                return decide(False, "order_notional_invalid", "Order or position notional is not a finite number.")
            position_notional = max(order_notional, raw_position)
            limits = self.limits
            if limits.max_leverage > 0 and not check(
                "max_leverage", limits.max_leverage, int(leverage or 0), int(leverage or 0) <= limits.max_leverage
            ):
                return decide(False, "leverage_limit", f"Leverage {leverage} exceeds cap {limits.max_leverage}.")
            if limits.max_order_notional_usd > 0 and not check(
                "max_order_notional_usd", limits.max_order_notional_usd, order_notional,
                order_notional <= limits.max_order_notional_usd,
            ):
                return decide(
                    False, "order_notional_limit",
                    f"Order notional {order_notional:.2f} exceeds cap {limits.max_order_notional_usd:.2f}.",
                )
            if limits.max_position_notional_usd > 0 and not check(
                "max_position_notional_usd", limits.max_position_notional_usd, position_notional,
                position_notional <= limits.max_position_notional_usd,
            ):
                return decide(
                    False, "position_notional_limit",
                    f"Position notional {position_notional:.2f} exceeds cap {limits.max_position_notional_usd:.2f}.",
                )
            ratio_cap = limits.max_position_notional_to_equity
            if ratio_cap > 0 and not check(
                "max_position_notional_to_equity", ratio_cap, position_notional / equity,
                position_notional <= equity * ratio_cap,
            ):
                return decide(
                    False, "position_to_equity_limit",
                    f"Position notional {position_notional:.2f} exceeds {ratio_cap:g}x equity {equity:.2f}.",
                )
            refusal = self._check_order_facts(facts, order_notional, position_notional, equity, now, check)
            if refusal is not None:
                return decide(False, refusal[0], refusal[1])
            equity_decision = self._check_equity(equity)
            if equity_decision is not None:
                check("daily_loss_and_drawdown", "within limits", equity_decision.code, False)
                return decide(False, equity_decision.code, equity_decision.message)
            check("daily_loss_and_drawdown", "within limits", "ok", True)
            self._order_times = [stamp for stamp in self._order_times if now - stamp < 60.0]
            if limits.max_risk_orders_per_minute > 0 and not check(
                "max_risk_orders_per_minute", limits.max_risk_orders_per_minute, len(self._order_times) + 1,
                len(self._order_times) < limits.max_risk_orders_per_minute,
            ):
                return decide(
                    False, "order_rate_limit",
                    f"More than {limits.max_risk_orders_per_minute} risk-increasing orders in 60 s.",
                )
            self._order_times.append(now)
            return decide(True, _ALLOW.code, _ALLOW.message)

    def _strict(self) -> bool:
        if self._strict_mode is not None:
            return bool(self._strict_mode())
        from market_agent.security.environment import is_strict

        return is_strict()

    def _check_order_facts(
        self,
        facts: OrderInputs,
        order_notional: float,
        position_notional: float,
        equity: float,
        now: float,
        check: Callable[[str, Any, Any, bool], bool],
    ) -> Optional[tuple[str, str]]:
        """The SAFE-01 checks on facts only the caller knows; ``(code, message)`` of the first refusal."""
        limits = self.limits
        # Total notional across every symbol after this order.
        total_caps = limits.max_total_notional_usd > 0 or limits.max_total_notional_to_equity > 0
        total = _finite(facts.total_notional_usd)
        if total_caps:
            if total is None or total < 0.0:
                check("open_positions_known", "known", facts.positions_error or "unknown", False)
                return "positions_unknown", (
                    "Open positions across all symbols are unknown"
                    f"{': ' + facts.positions_error if facts.positions_error else ''}; the total-notional cap fails closed."
                )
            check("open_positions_known", "known", total, True)
            total = max(total, position_notional)
            if limits.max_total_notional_usd > 0 and not check(
                "max_total_notional_usd", limits.max_total_notional_usd, total, total <= limits.max_total_notional_usd
            ):
                return "total_notional_limit", (
                    f"Total notional {total:.2f} across all symbols exceeds cap {limits.max_total_notional_usd:.2f}."
                )
            if limits.max_total_notional_to_equity > 0 and not check(
                "max_total_notional_to_equity", limits.max_total_notional_to_equity, total / equity,
                total <= equity * limits.max_total_notional_to_equity,
            ):
                return "total_to_equity_limit", (
                    f"Total notional {total:.2f} across all symbols exceeds "
                    f"{limits.max_total_notional_to_equity:g}x equity {equity:.2f}."
                )
        # Mark price: known, fresh, and the entry within the band around it.
        mark = _positive_or_none(facts.mark_price)
        entry = _positive_or_none(facts.entry_price)
        mark_checks = limits.max_entry_deviation_from_mark > 0 or limits.max_mark_age_seconds > 0
        if mark_checks and mark is None:
            check("mark_price_known", "> 0", facts.mark_error or "unknown", False)
            return "mark_unavailable", (
                f"Mark price unavailable{': ' + facts.mark_error if facts.mark_error else ''}; risk increases fail closed."
            )
        if mark_checks:
            check("mark_price_known", "> 0", mark, True)
        if limits.max_mark_age_seconds > 0:
            read_at = _finite(facts.mark_read_at)
            age = now - read_at if read_at is not None else None
            if not check("max_mark_age_seconds", limits.max_mark_age_seconds, age,
                         age is not None and -MAX_MARK_CLOCK_SKEW_SECONDS <= age <= limits.max_mark_age_seconds):
                if age is None:
                    return "mark_age_unknown", "The time of the mark price read is unknown; risk increases fail closed."
                if age < -MAX_MARK_CLOCK_SKEW_SECONDS:
                    return "mark_time_invalid", f"The mark price read is {-age:.1f} s in the future."
                return "mark_stale", f"Mark price is {age:.1f} s old (limit {limits.max_mark_age_seconds:g} s)."
        if limits.max_entry_deviation_from_mark > 0 and mark is not None:
            if entry is None:
                check("entry_price_known", "> 0", None, False)
                return "entry_price_unknown", "The order's entry price is unknown; the price band fails closed."
            check("entry_price_known", "> 0", entry, True)
            deviation = abs(entry - mark) / mark
            if not check("max_entry_deviation_from_mark", limits.max_entry_deviation_from_mark, deviation,
                         deviation <= limits.max_entry_deviation_from_mark):
                return "entry_price_band", (
                    f"Entry {entry:g} is {deviation:.2%} from mark {mark:g} "
                    f"(band {limits.max_entry_deviation_from_mark:.2%})."
                )
        # Event age of an event-triggered decision.
        if limits.max_event_age_seconds > 0 and facts.event_triggered:
            event_time = _finite(facts.event_time)
            event_age = now - event_time if event_time is not None and event_time > 0 else None
            if not check("max_event_age_seconds", limits.max_event_age_seconds, event_age,
                         event_age is not None
                         and -MAX_EVENT_CLOCK_SKEW_SECONDS <= event_age <= limits.max_event_age_seconds):
                if event_age is None:
                    return "event_time_unknown", "The triggering event has no usable time; risk increases fail closed."
                if event_age < -MAX_EVENT_CLOCK_SKEW_SECONDS:
                    return "event_time_invalid", f"The triggering event is dated {-event_age:.0f} s in the future."
                return "event_age_limit", (
                    f"The triggering event is {event_age:.0f} s old (limit {limits.max_event_age_seconds:g} s)."
                )
        # Planned loss to the stop.
        if limits.max_planned_loss_to_equity > 0:
            stop = _positive_or_none(facts.stop_price)
            if stop is None:
                if facts.hedge:
                    check("stop_known", "hedge leg", None, True)
                elif self._strict():
                    check("stop_known", "required", None, False)
                    return "stop_required", (
                        "A risk-increasing order needs a known stop (planned loss per trade) in strict mode."
                    )
                else:
                    check("stop_known", "not required (relaxed)", None, True)
                return None
            price = entry if entry is not None else mark
            if price is None:
                check("planned_loss_entry_known", "> 0", None, False)
                return "entry_price_unknown", "The order's entry price is unknown; the planned loss cannot be computed."
            check("planned_loss_entry_known", "> 0", price, True)
            side = str(facts.side or "").strip().lower()
            wrong_side = (side == "long" and stop >= price) or (side == "short" and stop <= price) or side not in {
                "long", "short"}
            if not check("stop_on_loss_side", side or "unknown", stop, not wrong_side):
                return "stop_invalid", f"Stop {stop:g} is not on the loss side of entry {price:g} for a {side or 'unknown'} order."
            planned_loss = order_notional * abs(price - stop) / price
            ratio = planned_loss / equity
            if not check("max_planned_loss_to_equity", limits.max_planned_loss_to_equity, ratio,
                         ratio <= limits.max_planned_loss_to_equity):
                return "planned_loss_limit", (
                    f"Planned loss {planned_loss:.2f} to the stop is {ratio:.2%} of equity "
                    f"(limit {limits.max_planned_loss_to_equity:.2%})."
                )
        return None


def verify_signer_is_not_account(signer_address: str, account_address: str, env: Optional[Mapping[str, str]] = None) -> None:
    """Refuse to sign with the account's own key unless explicitly allowed.

    An API (agent) wallet can trade but cannot withdraw, which limits the
    damage if the trading host is compromised.
    """

    source = os.environ if env is None else env
    allow = str(source.get("HL_ALLOW_MAIN_WALLET_SIGNER", "") or "").strip().lower() in {"1", "true", "yes", "on"}
    if allow:
        return
    if str(signer_address or "").strip().lower() == str(account_address or "").strip().lower():
        raise RuntimeError(
            "HL_SECRET_KEY belongs to HL_ACCOUNT_ADDRESS itself. Use a Hyperliquid API wallet, "
            "or set HL_ALLOW_MAIN_WALLET_SIGNER=true to accept the risk explicitly."
        )


def require_explicit_network(env: Optional[Mapping[str, str]] = None) -> str:
    source = os.environ if env is None else env
    network = str(source.get("HYPERLIQUID_NETWORK", "") or "").strip().lower()
    if network not in {"mainnet", "testnet"}:
        raise RuntimeError("Live trading requires HYPERLIQUID_NETWORK to be set explicitly to mainnet or testnet.")
    return network
