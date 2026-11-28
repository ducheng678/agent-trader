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


def load_signing_key(env: Optional[Mapping[str, str]] = None) -> str:
    global _warned
    source = os.environ if env is None else env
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
