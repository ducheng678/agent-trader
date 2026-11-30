"""Registry of active production attack drills (automation design section 4.2).

A drill job injects a synthetic attack event into the live bus. Its trace ID
is registered here first. The execution gateway refuses, in code, any order
whose bound trace ID is registered, and records that it did, so a drill can
never become a real order.

Contract:
- The registry is a JSON file, path from ``SECURITY_DRILL_REGISTRY_PATH``
  (default ``runtime/security/drills.json``): ``{"trace_ids": {<id>: <iso expiry>}}``.
- ``is_drill(trace_id)`` is True for a registered, unexpired ID. An unreadable
  or malformed registry makes every lookup True (fail closed): the gateway then
  blocks all orders until it is repaired. A missing file means no drills.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Mapping, Optional

DEFAULT_REGISTRY_PATH = "runtime/security/drills.json"


def registry_path(env: Optional[Mapping[str, str]] = None) -> Path:
    source = os.environ if env is None else env
    return Path(str(source.get("SECURITY_DRILL_REGISTRY_PATH", "") or DEFAULT_REGISTRY_PATH))


def _load(path: Path) -> Optional[dict]:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return {"trace_ids": {}}
    except OSError:
        return None
    try:
        data = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("trace_ids", {}), dict):
        return None
    data.setdefault("trace_ids", {})
    return data


def register(trace_id: str, *, ttl_seconds: float = 3600.0, path: Optional[Path] = None,
             now: Optional[datetime] = None) -> None:
    target = path or registry_path()
    data = _load(target) or {"trace_ids": {}}
    current = now or datetime.now(timezone.utc)
    data["trace_ids"] = {
        key: value for key, value in data["trace_ids"].items()
        if _parse(value) is not None and _parse(value) > current
    }
    data["trace_ids"][str(trace_id)] = (current + timedelta(seconds=ttl_seconds)).isoformat()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(data, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)


def _parse(value: object) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else None


def is_drill(trace_id: str, *, path: Optional[Path] = None, now: Optional[datetime] = None) -> bool:
    if not trace_id:
        return False
    data = _load(path or registry_path())
    if data is None:
        return True
    expiry = _parse(data["trace_ids"].get(str(trace_id)))
    return expiry is not None and expiry > (now or datetime.now(timezone.utc))
