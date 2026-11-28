"""Load the Hyperliquid signing key without putting it in any environment.

``.env`` is loaded by every watcher process (``watchers/common.py``), the
proxy renderer and the cross-asset fetcher, so a key kept there is readable
by code that parses untrusted web content. Set ``HL_SECRET_KEY_FILE`` to an
owner-only file instead; it is read only by the executor, only when it first
signs an order.

Rules:
- The file must be a regular file owned by the current user with no group or
  other permissions (``chmod 600``).
- ``HL_SECRET_KEY`` and ``HL_SECRET_KEY_FILE`` must not both be set.
- ``HL_REQUIRE_KEY_FILE=true`` refuses the environment-variable fallback.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path
from typing import Mapping, Optional

_warned = False


def _truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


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
        if info.st_mode & 0o077:
            raise RuntimeError(f"HL_SECRET_KEY_FILE {path} is readable by others; run chmod 600 on it")
        if hasattr(os, "getuid") and info.st_uid != os.getuid():
            raise RuntimeError(f"HL_SECRET_KEY_FILE {path} is not owned by the current user")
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
