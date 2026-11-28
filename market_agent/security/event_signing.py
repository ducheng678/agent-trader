"""Authenticated event-bus writes (SEC-01).

Watchers append events to ``events.jsonl``; anything else that can write that
file could forge an event. Each line therefore carries an HMAC-SHA256
signature in the ``_sig`` field::

    {"source": "fed", "item_id": "...", ..., "_sig": "v1:<64 hex>"}

The MAC covers the canonical JSON of the event without ``_sig``
(``sort_keys=True``, compact separators, UTF-8, ``ensure_ascii=False``), so
the reader can recompute it from the parsed object.

Key: ``EVENTS_SIGNING_KEY_FILE`` names an owner-only file (``chmod 600``, same
rules as ``market_agent/execution/key_custody.py``, including the systemd
credentials-directory case) holding at least 32 characters of secret. The
same file is given to the watchers (to sign) and the trader (to verify).

Rollout: ``EVENTS_REQUIRE_SIGNATURE`` (``true``/``false``). When unset it is
true when ``MARKET_AGENT_ENVIRONMENT`` is ``staging`` or ``production`` and
false otherwise. When signatures are required, a missing key is a start-up
error for both writer and reader, and unsigned or badly signed lines are
dead-lettered with reason ``bad_signature``. When not required, lines with a
signature are still verified if a key is configured; unsigned lines pass.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from market_agent.execution.key_custody import key_file_permission_problems

SIGNATURE_FIELD = "_sig"
SIGNATURE_VERSION = "v1"
MIN_KEY_LENGTH = 32
SIGNED_ENVIRONMENTS = frozenset({"staging", "production", "prod"})
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class EventSigningError(RuntimeError):
    pass


def require_signature(env: Optional[Mapping[str, str]] = None) -> bool:
    source = os.environ if env is None else env
    raw = str(source.get("EVENTS_REQUIRE_SIGNATURE", "") or "").strip().lower()
    if raw in _TRUE:
        return True
    if raw in _FALSE:
        return False
    if raw:
        raise EventSigningError(f"EVENTS_REQUIRE_SIGNATURE must be true or false, got {raw!r}")
    environment = str(source.get("MARKET_AGENT_ENVIRONMENT", "") or "development").strip().lower()
    return environment in SIGNED_ENVIRONMENTS


def load_signing_key(env: Optional[Mapping[str, str]] = None) -> Optional[bytes]:
    """The HMAC key from ``EVENTS_SIGNING_KEY_FILE``, or ``None`` when unset."""
    source = os.environ if env is None else env
    configured = str(source.get("EVENTS_SIGNING_KEY_FILE", "") or "").strip()
    if not configured:
        return None
    path = Path(configured).expanduser()
    try:
        info = path.stat()
    except FileNotFoundError:
        raise EventSigningError(f"EVENTS_SIGNING_KEY_FILE {path} does not exist") from None
    if not stat.S_ISREG(info.st_mode):
        raise EventSigningError(f"EVENTS_SIGNING_KEY_FILE {path} is not a regular file")
    problems = key_file_permission_problems(path, info, source)
    if problems:
        raise EventSigningError(f"EVENTS_SIGNING_KEY_FILE {problems[0]}")
    key = path.read_text(encoding="utf-8").strip()
    if len(key) < MIN_KEY_LENGTH:
        raise EventSigningError(f"EVENTS_SIGNING_KEY_FILE {path} must hold at least {MIN_KEY_LENGTH} characters")
    return key.encode("utf-8")


def resolve_signing(env: Optional[Mapping[str, str]] = None) -> Tuple[Optional[bytes], bool]:
    """(key, required). Raises when signatures are required but no key is configured."""
    required = require_signature(env)
    key = load_signing_key(env)
    if required and key is None:
        raise EventSigningError(
            "event signatures are required (EVENTS_REQUIRE_SIGNATURE or MARKET_AGENT_ENVIRONMENT) "
            "but EVENTS_SIGNING_KEY_FILE is not set"
        )
    return key, required


def canonical_bytes(event: Mapping[str, Any]) -> bytes:
    body = {str(k): v for k, v in event.items() if k != SIGNATURE_FIELD}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def compute_signature(event: Mapping[str, Any], key: bytes) -> str:
    mac = hmac.new(key, canonical_bytes(event), hashlib.sha256).hexdigest()
    return f"{SIGNATURE_VERSION}:{mac}"


def sign_event(event: Mapping[str, Any], key: bytes) -> Dict[str, Any]:
    signed = {str(k): v for k, v in event.items() if k != SIGNATURE_FIELD}
    signed[SIGNATURE_FIELD] = compute_signature(signed, key)
    return signed


def verify_event(event: Mapping[str, Any], key: Optional[bytes], *, required: bool) -> Tuple[bool, str]:
    """(ok, reason). ``reason`` is empty when ok."""
    signature = event.get(SIGNATURE_FIELD)
    if signature is None:
        return (False, "unsigned") if required else (True, "")
    if not isinstance(signature, str):
        return False, "malformed_signature"
    if key is None:
        # A signed line we cannot check: accepted only while signatures are optional.
        return (False, "no_verification_key") if required else (True, "")
    if not signature.startswith(SIGNATURE_VERSION + ":"):
        return False, "unknown_signature_version"
    if not hmac.compare_digest(signature, compute_signature(event, key)):
        return False, "signature_mismatch"
    return True, ""
