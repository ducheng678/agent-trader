"""Two-person halt resume, journaled (blueprint 6.5 administrative tier, SAFE-02).

Clearing a trading halt is an administrative action: one person asks, a
second person approves, and every step is journaled. The low-level
primitive :meth:`market_agent.execution.risk_guard.HaltSwitch.resume` stays,
but the operator CLI (``python -m market_agent.execution resume``) and any
API route that resumes trading must go through :class:`HaltControl`::

    python -m market_agent.execution resume --request --reason "fixed X" --operator alice
    python -m market_agent.execution resume --approve <request_id> --operator bob
    python -m market_agent.execution resume --list

Rules:

* The requester and the approver are registered operators
  (``ops/operators.json``), authenticated the way the exit-gate recorder
  authenticates them (:func:`market_agent.ops.exit_gate.operators.authenticate_operator`):
  an operator token file (``--operator-token-file``) or ``SUDO_USER`` when the
  command runs through ``sudo -u <service user>``. ``SUDO_USER`` is ignored
  when the process runs as that same person (it would be self-asserted).
* The approver is a different person from the requester.
* A request expires (default 30 minutes) and binds to the halt it was made
  for: when the halt record changes (a new halt with a new reason), the
  request no longer approves anything.
* Strict mode (:func:`market_agent.security.environment.is_strict`) always
  needs two people. Development and test may use ``--single-operator`` (one
  command, a loud warning, still journaled); there an operator who cannot be
  authenticated against the registry is recorded as ``unauthenticated``.
* Automatic actors (the risk guard, reconciliation, failover, the mismatch
  monitor, the watchtower, ...) halt; they never resume. Their names cannot
  be used as an operator id, and nothing in the code clears a halt on its own.
* Every halt (written through :class:`HaltSwitch`), resume request,
  approval and refusal is appended to the order journal with kind
  ``halt_control``. In strict mode a request or an approval whose journal
  entry cannot be written is refused, and the halt stays.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import secrets
import socket
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional

try:  # POSIX only; the trader is a Linux production component.
    import fcntl
except ImportError:  # pragma: no cover - Windows development machines
    fcntl = None  # type: ignore[assignment]

from market_agent.execution.risk_guard import HaltSwitch
from market_agent.security.environment import is_strict

_logger = logging.getLogger("market_agent.execution.halt_control")

HALT_CONTROL_KIND = "halt_control"
DEFAULT_RESUME_TTL_SECONDS = 30 * 60
MAX_RESUME_TTL_SECONDS = 4 * 60 * 60
#: Actors that halt on their own. They never resume and are never an operator.
AUTOMATIC_HALT_ACTORS = frozenset({
    "risk_guard",
    "risk_session",
    "reconcile",
    "reconcile_mismatch",
    "failover",
    "executor",
    "watchtower",
    "incident-pipeline",
    "emergency_flatten",
})
SINGLE_OPERATOR_WARNING = (
    "WARNING: --single-operator clears the trading halt on ONE person's word. This is allowed only in "
    "development and test; production (strict mode) always needs a second operator to approve."
)


class HaltControlError(RuntimeError):
    """A halt-control step was refused; the message says why (the halt is unchanged)."""


@dataclass(frozen=True)
class Operator:
    """A person acting on the halt: the operator id and how it was established."""

    operator_id: str
    auth: str  # token | sudo | unauthenticated

    @property
    def authenticated(self) -> bool:
        return self.auth != "unauthenticated"


def _now_iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat()


def halt_fingerprint(status: Mapping[str, Any]) -> str:
    """A stable digest of the halt record a resume request was made for."""

    keys = ("reason", "actor", "halted_at", "host", "source")
    material = {key: status.get(key) for key in keys if key in status}
    return hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def requests_path_for(halt_path: str | os.PathLike[str]) -> Path:
    path = Path(halt_path)
    return path.with_name(path.name + ".resume_requests.json")


# ---------------------------------------------------------------------------- journal


def journal_halt_event(action: str, payload: Mapping[str, Any], *, required: bool = False) -> Optional[dict[str, Any]]:
    """Append one ``halt_control`` entry to the process's order journal.

    Returns the entry, or ``None`` when the journal is disabled (relaxed mode
    only). With ``required`` a write failure raises :class:`HaltControlError`;
    otherwise it is logged and ``None`` is returned.
    """

    from market_agent.execution import order_journal

    try:
        journal = order_journal.default_journal()
        if journal is None:
            return None
        return journal.append(HALT_CONTROL_KIND, {"action": action, **dict(payload)})
    except Exception as exc:
        message = f"halt_control journal write failed ({action}): {type(exc).__name__}: {exc}"
        if required:
            raise HaltControlError(message + "; refusing (the halt is unchanged)") from None
        _logger.error(message)
        return None


# ---------------------------------------------------------------------------- operators


def authenticate(
    claimed: str,
    *,
    token_file: str | os.PathLike[str] | None = None,
    registry_path: str | os.PathLike[str] | None = None,
    env: Optional[Mapping[str, str]] = None,
    effective_user: Optional[str] = None,
) -> Operator:
    """The operator running this command.

    Strict mode: ``claimed`` must be a registered operator and must be the
    person authenticated by the token file or by ``SUDO_USER``. Relaxed mode:
    the same check, but an operator who cannot be authenticated is accepted
    as ``unauthenticated`` (with a warning) so development needs no registry.
    """

    source = os.environ if env is None else env
    name = str(claimed or "").strip()
    if not name:
        raise HaltControlError("name the operator with --operator (a registered operator id, ops/operators.json)")
    if name in AUTOMATIC_HALT_ACTORS:
        message = f"{name!r} is an automatic halt actor; only a person can request or approve a resume"
        journal_halt_event("resume_refused", {"refusal": message, "operator": name, "host": socket.gethostname()})
        raise HaltControlError(message)
    strict = is_strict(source)
    try:
        from market_agent.ops.exit_gate.operators import OperatorAuthError, authenticate_operator, load_operators

        registry = load_operators(None if registry_path is None else Path(registry_path))
        auth_env: dict[str, str] = dict(source)
        sudo_user = str(auth_env.get("SUDO_USER", "") or "").strip()
        if sudo_user and not token_file:
            # SUDO_USER only proves identity when sudo switched to another account.
            current = effective_user if effective_user is not None else _effective_user()
            if current and current == sudo_user:
                auth_env.pop("SUDO_USER", None)
        operator_id = authenticate_operator(registry, name, token_file=None if token_file is None else Path(token_file),
                                            env=auth_env)
        return Operator(operator_id, "token" if token_file else "sudo")
    except (OperatorAuthError, ValueError, OSError) as exc:
        if strict:
            message = f"operator authentication failed: {exc}"
            journal_halt_event("resume_refused", {"refusal": message, "operator": name,
                                                  "host": socket.gethostname()})
            raise HaltControlError(message) from None
        print(f"WARNING: operator {name!r} is not authenticated ({exc}); accepted only because this is "
              "a development/test environment", file=sys.stderr)
        return Operator(name, "unauthenticated")


def _effective_user() -> str:
    try:
        from market_agent.evaluation.online.reviewers import effective_os_user

        return effective_os_user()
    except Exception:
        return ""


# ---------------------------------------------------------------------------- pending requests


class ResumeRequestStore:
    """Pending resume requests next to the halt file (``<halt>.resume_requests.json``)."""

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self._lock_path = self.path.with_name(self.path.name + ".lock")

    @contextlib.contextmanager
    def locked(self) -> Iterator[dict[str, Any]]:
        """The request document, under an exclusive lock; changes are written back on exit."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(self._lock_path), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            document = self._read()
            before = json.dumps(document, sort_keys=True)
            try:
                yield document
            finally:
                # Written back on a refusal too (an expired or superseded request stays so).
                if json.dumps(document, sort_keys=True) != before:
                    self._write(document)
        finally:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _read(self) -> dict[str, Any]:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {"requests": {}}
        try:
            data = json.loads(raw or "{}")
        except json.JSONDecodeError as exc:
            raise HaltControlError(f"resume request file {self.path} is corrupt; inspect and remove it") from exc
        if not isinstance(data, dict) or not isinstance(data.get("requests"), dict):
            raise HaltControlError(f"resume request file {self.path} is malformed; inspect and remove it")
        return data

    def _write(self, document: Mapping[str, Any]) -> None:
        tmp = self.path.with_name(f".{self.path.name}.{secrets.token_hex(4)}")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(document, handle, sort_keys=True, indent=1)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(tmp)
            raise


# ---------------------------------------------------------------------------- control


class HaltControl:
    """The two-person resume flow around one :class:`HaltSwitch`."""

    def __init__(
        self,
        switch: HaltSwitch,
        *,
        store: Optional[ResumeRequestStore] = None,
        env: Optional[Mapping[str, str]] = None,
        clock: Callable[[], float] = time.time,
        journal: Callable[..., Optional[dict[str, Any]]] = journal_halt_event,
    ) -> None:
        self.switch = switch
        self.store = store if store is not None else ResumeRequestStore(requests_path_for(switch.path))
        self._env = env
        self._clock = clock
        self._journal = journal

    @property
    def strict(self) -> bool:
        return is_strict(self._env)

    # -- halting is one person (it only tightens) and journaled by HaltSwitch.halt.

    def halt(self, reason: str, *, actor: str = "operator") -> dict[str, Any]:
        return self.switch.halt(reason, actor=actor)

    # -- refusals

    def _refuse(self, message: str, **detail: Any) -> HaltControlError:
        self._journal("resume_refused", {"refusal": message, "host": socket.gethostname(), **detail})
        return HaltControlError(message)

    def _current_halt(self) -> dict[str, Any]:
        status = self.switch.status()
        if not status.get("halted"):
            raise self._refuse("trading is not halted; there is nothing to resume")
        if status.get("source") == "env":
            raise self._refuse("the halt comes from the TRADING_HALTED environment flag; unset it in the "
                               "deployment instead (a resume cannot clear it)")
        return status

    # -- request

    def request_resume(self, reason: str, operator: Operator, *,
                       ttl_seconds: float = DEFAULT_RESUME_TTL_SECONDS) -> dict[str, Any]:
        """Record a pending resume for the current halt; a second operator approves it."""

        reason = str(reason or "").strip()
        if not reason:
            raise self._refuse("a resume request needs --reason", requested_by=operator.operator_id)
        if self.strict and not operator.authenticated:
            raise self._refuse("strict mode needs an authenticated operator", requested_by=operator.operator_id)
        if not 60 <= float(ttl_seconds) <= MAX_RESUME_TTL_SECONDS:
            raise self._refuse(f"the request lifetime must be between 60 and {MAX_RESUME_TTL_SECONDS} seconds",
                               requested_by=operator.operator_id)
        status = self._current_halt()
        now = self._clock()
        request = {
            "request_id": "resume-" + secrets.token_hex(6),
            "state": "pending",
            "reason": reason,
            "requested_by": operator.operator_id,
            "requested_auth": operator.auth,
            "requested_at": _now_iso(now),
            "expires_at": _now_iso(now + float(ttl_seconds)),
            "expires_at_epoch": now + float(ttl_seconds),
            "halt": {key: status.get(key) for key in ("reason", "actor", "halted_at", "host") if key in status},
            "halt_fingerprint": halt_fingerprint(status),
            "automatic_halt": str(status.get("actor") or "") in AUTOMATIC_HALT_ACTORS,
            "host": socket.gethostname(),
        }
        with self.store.locked() as document:
            self._expire(document, now)
            self._journal("resume_requested", dict(request), required=self.strict)
            document["requests"][request["request_id"]] = request
        return {"ok": True, "pending": request,
                "next": f"a second operator runs: python -m market_agent.execution resume --approve "
                        f"{request['request_id']} --operator <their id>"}

    # -- approve

    def approve_resume(self, request_id: str, approver: Operator) -> dict[str, Any]:
        """Clear the halt for a pending request made by someone else."""

        request_id = str(request_id or "").strip()
        detail = {"request_id": request_id, "approved_by": approver.operator_id}
        if self.strict and not approver.authenticated:
            raise self._refuse("strict mode needs an authenticated operator", **detail)
        now = self._clock()
        with self.store.locked() as document:
            self._expire(document, now)
            request = document["requests"].get(request_id)
            if not isinstance(request, dict):
                raise self._refuse(f"no resume request {request_id!r}", **detail)
            if request.get("state") != "pending":
                raise self._refuse(f"resume request {request_id} is {request.get('state')}, not pending", **detail)
            if request.get("requested_by") == approver.operator_id:
                raise self._refuse("the approver must be a different person from the requester "
                                   f"({approver.operator_id!r} made request {request_id})", **detail)
            status = self._current_halt()
            if halt_fingerprint(status) != request.get("halt_fingerprint"):
                request["state"] = "superseded"
                raise self._refuse(f"the halt changed since request {request_id} was made (now: "
                                   f"{status.get('actor')}: {status.get('reason')}); make a new request",
                                   **detail)
            approval = {**detail, "requested_by": request.get("requested_by"), "reason": request.get("reason"),
                        "approved_auth": approver.auth, "approved_at": _now_iso(now), "halt": request.get("halt"),
                        "host": socket.gethostname()}
            # Journal first: an unjournaled resume must not happen in strict mode.
            self._journal("resume_approved", approval, required=self.strict)
            request["state"] = "approved"
            request["approved_by"] = approver.operator_id
            request["approved_at"] = approval["approved_at"]
            result = self.switch.resume()
        if result.get("halted") or result.get("shared_resume_error"):
            self._journal("resume_incomplete", {**detail, "status": result})
        return {"ok": not result.get("halted"), "approved": approval, "status": result}

    # -- single operator (development and test only)

    def single_operator_resume(self, reason: str, operator: Operator) -> dict[str, Any]:
        if self.strict:
            raise self._refuse("--single-operator is refused in strict mode: a second operator must approve "
                               "(resume --request, then resume --approve by another person)",
                               requested_by=operator.operator_id)
        print(SINGLE_OPERATOR_WARNING, file=sys.stderr)
        reason = str(reason or "").strip()
        if not reason:
            raise self._refuse("a resume needs --reason", requested_by=operator.operator_id)
        status = self._current_halt()
        self._journal("resume_single_operator", {
            "requested_by": operator.operator_id, "requested_auth": operator.auth, "reason": reason,
            "halt": {key: status.get(key) for key in ("reason", "actor", "halted_at", "host") if key in status},
            "warning": SINGLE_OPERATOR_WARNING, "host": socket.gethostname(),
        })
        result = self.switch.resume()
        return {"ok": not result.get("halted"), "single_operator": True, "warning": SINGLE_OPERATOR_WARNING,
                "status": result}

    # -- listing

    def pending(self) -> list[dict[str, Any]]:
        now = self._clock()
        with self.store.locked() as document:
            self._expire(document, now)
            return [dict(item) for item in document["requests"].values()
                    if isinstance(item, dict) and item.get("state") == "pending"]

    def _expire(self, document: dict[str, Any], now: float) -> None:
        requests: dict[str, Any] = document["requests"]
        for request_id, request in list(requests.items()):
            if not isinstance(request, dict):
                requests.pop(request_id, None)
                continue
            if request.get("state") == "pending" and float(request.get("expires_at_epoch") or 0.0) <= now:
                request["state"] = "expired"
                self._journal("resume_expired", {"request_id": request_id,
                                                 "requested_by": request.get("requested_by"),
                                                 "expires_at": request.get("expires_at")})
            # Keep a day of history for `--list`; the journal keeps everything.
            if request.get("state") != "pending" and float(request.get("expires_at_epoch") or 0.0) < now - 86_400:
                requests.pop(request_id, None)


__all__ = [
    "AUTOMATIC_HALT_ACTORS",
    "DEFAULT_RESUME_TTL_SECONDS",
    "HALT_CONTROL_KIND",
    "SINGLE_OPERATOR_WARNING",
    "HaltControl",
    "HaltControlError",
    "Operator",
    "ResumeRequestStore",
    "authenticate",
    "halt_fingerprint",
    "journal_halt_event",
    "requests_path_for",
]
