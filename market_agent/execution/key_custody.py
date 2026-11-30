"""Load the Hyperliquid signing key without putting it in any environment.

``.env`` is loaded by every watcher process (``watchers/common.py``), the
proxy renderer and the cross-asset fetcher, so a key kept there is readable
by code that parses untrusted web content. Set ``HL_SECRET_KEY_FILE`` to an
owner-only file instead; it is read only by the executor, only when it first
signs an order.

Rules:
- The file must be a regular file owned by the current user with no group or
  other permissions (``chmod 600``).
- systemd credentials mode: when the key file resolves to a path inside
  ``$CREDENTIALS_DIRECTORY`` (the private directory systemd fills from
  ``LoadCredential=``), systemd may hand the service a root-owned copy with a
  read ACL and mode ``0440``. There, and only there, the owner check is
  replaced by: no write permission for anyone and no permission for others
  (group read is allowed). Everywhere else the strict owner + ``0600`` rule
  applies.
- ``HL_SECRET_KEY`` and ``HL_SECRET_KEY_FILE`` must not both be set.
- ``HL_REQUIRE_KEY_FILE=true`` refuses the environment-variable fallback.

Signer isolation (SAFE-03): with ``HL_SIGNER=remote`` the trading process
never loads the key; the signer daemon (:mod:`market_agent.execution.signer`)
holds it and signs over a Unix socket. :func:`load_signing_key` refuses to
run in the gateway then. Strict live mode (live trading in a production-like
environment) requires ``HL_SIGNER=remote`` and refuses to start when the
trading process could read the key file (:func:`signer_startup_problems`).
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from typing import List, Mapping, Optional

_warned = False


def _truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def in_systemd_credentials_directory(path: Path, env: Optional[Mapping[str, str]] = None) -> bool:
    """True when ``path`` resolves inside ``$CREDENTIALS_DIRECTORY`` (systemd ``LoadCredential=``)."""
    source = os.environ if env is None else env
    directory = str(source.get("CREDENTIALS_DIRECTORY", "") or "").strip()
    if not directory or not os.path.isabs(directory):
        return False
    try:
        root = Path(directory).resolve(strict=True)
        target = path.resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    return root.is_dir() and root in target.parents


def key_file_permission_problems(path: Path, info: os.stat_result, env: Optional[Mapping[str, str]] = None) -> List[str]:
    """Owner and mode problems of a key file; an empty list means it is acceptable."""
    if in_systemd_credentials_directory(path, env):
        problems = []
        if info.st_mode & 0o222:
            problems.append(f"{path} is in the systemd credentials directory but is writable; it must be read-only")
        if info.st_mode & 0o007:
            problems.append(f"{path} is accessible to others; the credential must not be world-readable")
        return problems
    problems = []
    if info.st_mode & 0o077:
        problems.append(f"{path} is readable by group or others; run chmod 600 on it")
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        problems.append(f"{path} is not owned by the user running the trader (uid {os.getuid()})")
    return problems


class SecretFileError(ValueError):
    """A ``*_FILE`` secret that may not be used (missing, empty, readable by others, or set twice)."""


def secret_from_environment(source: Mapping[str, str], name: str, file_name: str) -> str:
    """The secret ``name``, or the contents of the owner-only file ``file_name`` names.

    ``""`` when neither is set. The file follows the key-file rules above
    (regular file, owner-only ``0600``, or the systemd credentials directory)
    and may not be empty; setting both ``name`` and ``file_name`` is refused.
    Used for ``MARKET_AGENT_POSTGRES_DSN(_FILE)``,
    ``MARKET_AGENT_ADMIN_CAPABILITY_SECRET(_FILE)`` and
    ``WORKFLOW_APPROVAL_WEBHOOK_SECRET(_FILE)``.
    """
    value = str(source.get(name, "") or "").strip()
    file_value = str(source.get(file_name, "") or "").strip()
    if not file_value:
        return value
    if value:
        raise SecretFileError(f"Set only one of {name} and {file_name}")
    path = Path(file_value).expanduser()
    try:
        info = path.stat()
    except FileNotFoundError:
        raise SecretFileError(f"{file_name} {path} does not exist") from None
    if not stat.S_ISREG(info.st_mode):
        raise SecretFileError(f"{file_name} {path} is not a regular file")
    problems = key_file_permission_problems(path, info, source)
    if problems:
        raise SecretFileError(f"{file_name} {problems[0]}")
    secret = path.read_text(encoding="utf-8").strip()
    if not secret:
        raise SecretFileError(f"{file_name} {path} is empty")
    return secret


#: Redis credentials of this process (review 7): an ACL user and its password
#: from an owner-only secret file, added to every Redis URL the lease, the
#: shared safety state and the funding gateway use (:func:`redis_url_with_credentials`).
REDIS_USERNAME_ENV = "REDIS_USERNAME"
REDIS_PASSWORD_ENV = "REDIS_PASSWORD"  # noqa: S105 - a variable name, not a password
REDIS_PASSWORD_FILE_ENV = "REDIS_PASSWORD_FILE"  # noqa: S105 - a variable name


def redis_url_with_credentials(url: str, source: Optional[Mapping[str, str]] = None) -> str:
    """``url`` with this process's Redis ACL user and password (``REDIS_USERNAME``, ``REDIS_PASSWORD_FILE``).

    The password follows the secret-file rules of :func:`secret_from_environment`.
    Unchanged when neither is set; a URL that already carries credentials and
    a configured password is refused (one source only). ``rediss://`` (TLS)
    URLs keep their query (for example ``ssl_ca_certs=/run/secrets/redis_ca.crt``).
    """
    from urllib.parse import quote, urlsplit, urlunsplit

    env = os.environ if source is None else source
    text = str(url or "").strip()
    password = secret_from_environment(env, "REDIS_PASSWORD", "REDIS_PASSWORD_FILE")
    username = str(env.get("REDIS_USERNAME", "") or "").strip()
    if not text or not (password or username):
        return text
    parts = urlsplit(text)
    if parts.password or parts.username:
        raise SecretFileError("the Redis URL already carries credentials; set them only through "
                              f"{REDIS_USERNAME_ENV} and {REDIS_PASSWORD_FILE_ENV}")
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    userinfo = quote(username, safe="") + (":" + quote(password, safe="") if password else "")
    return urlunsplit((parts.scheme, f"{userinfo}@{host}", parts.path, parts.query, parts.fragment))


def strict_live_mode(env: Optional[Mapping[str, str]] = None) -> bool:
    """Live trading in an environment that is not explicitly development or test."""
    from market_agent.security.environment import RELAXED_ENVIRONMENTS, environment_name, live_trading_enabled

    return live_trading_enabled(env) and environment_name(env) not in RELAXED_ENVIRONMENTS


def signer_startup_problems(env: Optional[Mapping[str, str]] = None, *, probe: bool = True) -> List[str]:
    """Why the trading process may not start with this signer setup; empty when it may.

    Strict live mode: ``HL_SIGNER`` must be ``remote``, the signer must answer
    on its socket (with ``probe``), it must run as another user, and neither
    ``HL_SECRET_KEY`` nor any key file it or this process names may be
    readable here. Elsewhere only an invalid ``HL_SIGNER`` is a problem.
    """
    from market_agent.execution.signer.client import remote_signer_problems, signer_mode

    try:
        mode = signer_mode(env)
    except RuntimeError as exc:
        return [str(exc)]
    if not strict_live_mode(env):
        return []
    if mode != "remote":
        return ["HL_SIGNER=remote is required for live trading in a production-like environment: "
                "run the signer daemon (deploy/systemd/agent-trader-signer.service) and set HL_SIGNER=remote"]
    return remote_signer_problems(env, probe=probe)


def load_signing_key(env: Optional[Mapping[str, str]] = None, *, for_signer: bool = False) -> str:
    """The signing key. ``for_signer=True`` only in the signer daemon itself."""
    global _warned
    source = os.environ if env is None else env
    if not for_signer and str(source.get("HL_SIGNER", "") or "").strip().lower() == "remote":
        raise RuntimeError("HL_SIGNER=remote: the trading process never loads the signing key; the signer daemon signs")
    key_file = str(source.get("HL_SECRET_KEY_FILE", "") or "").strip()
    env_key = str(source.get("HL_SECRET_KEY", "") or "").strip()
    if key_file and env_key:
        raise RuntimeError("Set only one of HL_SECRET_KEY_FILE and HL_SECRET_KEY; remove HL_SECRET_KEY from .env.")
    if key_file:
        path = Path(key_file).expanduser()
        try:
            info = path.stat()
        except FileNotFoundError:
            raise RuntimeError(f"HL_SECRET_KEY_FILE {path} does not exist") from None
        if not stat.S_ISREG(info.st_mode):
            raise RuntimeError(f"HL_SECRET_KEY_FILE {path} is not a regular file")
        problems = key_file_permission_problems(path, info, source)
        if problems:
            raise RuntimeError(f"HL_SECRET_KEY_FILE {problems[0]}")
        key = path.read_text(encoding="utf-8").strip()
        if not key:
            raise RuntimeError(f"HL_SECRET_KEY_FILE {path} is empty")
        return key
    if _truthy(source.get("HL_REQUIRE_KEY_FILE")):
        raise RuntimeError("HL_REQUIRE_KEY_FILE=true: set HL_SECRET_KEY_FILE instead of HL_SECRET_KEY")
    if not env_key:
        raise RuntimeError("HL_SECRET_KEY_FILE (or HL_SECRET_KEY) is required when ENABLE_LIVE_TRADING=true")
    if not _warned:
        _warned = True
        print(
            "[security] HL_SECRET_KEY is read from the environment, which .env exposes to every watcher "
            "process. Move it to an owner-only file and set HL_SECRET_KEY_FILE.",
            file=sys.stderr,
        )
    return env_key
