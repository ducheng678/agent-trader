"""Who is really running this command: the kernel's record, never an environment variable.

``SUDO_USER``, ``SUDO_UID``, ``USER`` and ``LOGNAME`` are plain environment
variables: anyone who can run a command as the service user can set them
(``sudo -u agent-trader env SUDO_USER=bob ...``). Administrative commands
that need to know *which person* is acting (the two-person halt resume,
:mod:`market_agent.execution.halt_control`; the exit-gate recorder,
:mod:`market_agent.ops.exit_gate.operators`) use :func:`invoking_identity`
instead:

1. **The audit login uid** (``/proc/self/loginuid``, Linux). ``pam_loginuid``
   sets it once when a person logs in (SSH, console); ``sudo`` and ``su`` do
   not change it, and with ``loginuid_immutable`` (systemd's default) a
   process cannot change it either. It therefore names the person who logged
   in, even when the command runs as a service user through sudo.
2. **The real uid** when no login uid is recorded (``4294967295``, e.g.
   macOS, a container, a systemd service): the process's own real uid, which
   only the kernel sets. After ``sudo -u <service user>`` it is the service
   user, which never maps to a person, so authentication then fails closed.

The uid is mapped to its account name with ``getpwuid`` and the name to a
registered person through ``os_users`` in ``ops/operators.json``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

LOGINUID_PATH = Path("/proc/self/loginuid")
#: ``(uid_t)-1``: no login uid recorded for this process.
UNSET_LOGINUID = 4294967295


class InvokerIdentityError(RuntimeError):
    """The invoking person cannot be determined from the kernel's records."""


@dataclass(frozen=True)
class InvokerIdentity:
    """The OS account of the person running the command and how it was established."""

    uid: int
    user: str
    source: str  # loginuid | uid


def read_loginuid(path: str | os.PathLike[str] = LOGINUID_PATH) -> Optional[int]:
    """The audit login uid, or None when it is not recorded (or the file does not exist)."""

    try:
        text = Path(path).read_text(encoding="ascii").strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not text.isdigit():
        return None
    value = int(text)
    if value == UNSET_LOGINUID or value < 0:
        return None
    return value


def user_for_uid(uid: int) -> str:
    """The account name of ``uid`` (``getpwuid``); raises :class:`InvokerIdentityError` when unknown."""

    try:
        import pwd

        return pwd.getpwuid(int(uid)).pw_name
    except (ImportError, KeyError, OverflowError, ValueError) as error:
        raise InvokerIdentityError(f"uid {uid} has no account name on this host") from error


def _real_uid() -> int:
    getuid = getattr(os, "getuid", None)
    if getuid is None:  # pragma: no cover - non-POSIX
        raise InvokerIdentityError("this platform has no uid; operator identity cannot be established")
    return int(getuid())


def invoking_identity(
    *,
    loginuid_path: str | os.PathLike[str] = LOGINUID_PATH,
    real_uid: Callable[[], int] = _real_uid,
    name_for_uid: Callable[[int], str] = user_for_uid,
) -> InvokerIdentity:
    """The person running this process: the login uid when recorded, else the real uid."""

    uid = read_loginuid(loginuid_path)
    source = "loginuid"
    if uid is None:
        uid = real_uid()
        source = "uid"
    return InvokerIdentity(uid=uid, user=name_for_uid(uid), source=source)


def effective_uid() -> Optional[int]:
    geteuid = getattr(os, "geteuid", None)
    return None if geteuid is None else int(geteuid())


__all__ = [
    "InvokerIdentity",
    "InvokerIdentityError",
    "LOGINUID_PATH",
    "UNSET_LOGINUID",
    "effective_uid",
    "invoking_identity",
    "read_loginuid",
    "user_for_uid",
]
