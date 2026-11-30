"""Wire format between the trading process and the signer (SAFE-03).

One request and one response per connection line: a UTF-8 JSON object
terminated by ``\\n``, at most :data:`MAX_MESSAGE_BYTES` long. Requests:

``{"op": "status"}``
    ``{"ok": true, "address": "0x...", "network": "mainnet", "key_path": "...", "uid": 1001}``
``{"op": "sign_l1_action", "action": {...}, "vault_address": null, "nonce": 1700000000000,
"expires_after": 1700000005000, "is_mainnet": true, "fencing_token": 7, "context": {...}}``
    ``{"ok": true, "signature": {"r": "0x..", "s": "0x..", "v": 27}}`` or
    ``{"ok": false, "code": "trading_halted", "error": "..."}``

``expires_after`` (milliseconds) is required: the signer signs exactly that
value and the exchange rejects the action after it. ``fencing_token`` is the
trader's SAFE-07 lease token (``null`` without a lease). ``context`` is
informational only (journaled, never trusted for a decision).
"""

from __future__ import annotations

import json
import os
import socket
import struct
import time
from typing import Any, Dict, Mapping, Optional

MAX_MESSAGE_BYTES = 256 * 1024
DEFAULT_SOCKET_PATH = "runtime/signer/signer.sock"


class ProtocolError(RuntimeError):
    """A message could not be read or was not a JSON object."""


def socket_path_from_env(env: Optional[Mapping[str, str]] = None) -> str:
    source = os.environ if env is None else env
    return str(source.get("HL_SIGNER_SOCKET", "") or DEFAULT_SOCKET_PATH)


def encode(message: Mapping[str, Any]) -> bytes:
    data = json.dumps(dict(message), separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n"
    if len(data) > MAX_MESSAGE_BYTES:
        raise ProtocolError("message too large")
    return data


def read_message(
    conn: socket.socket,
    *,
    max_bytes: int = MAX_MESSAGE_BYTES,
    deadline: Optional[float] = None,
) -> Dict[str, Any]:
    """Read one message. ``deadline`` (``time.monotonic()``) bounds the whole read, not each ``recv``."""
    limit = max(1, min(int(max_bytes), MAX_MESSAGE_BYTES))
    buffer = bytearray()
    while True:
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ProtocolError("request deadline exceeded")
            conn.settimeout(remaining)
        try:
            chunk = conn.recv(65536)
        except socket.timeout:
            raise ProtocolError("request deadline exceeded") from None
        if not chunk:
            raise ProtocolError("connection closed before a complete message")
        buffer.extend(chunk)
        if len(buffer) > limit:
            raise ProtocolError("message too large")
        newline = buffer.find(b"\n")
        if newline >= 0:
            if newline != len(buffer) - 1:
                raise ProtocolError("one message per line, nothing after it")
            break
    try:
        message = json.loads(bytes(buffer[:-1]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ProtocolError("message is not JSON") from None
    if not isinstance(message, dict):
        raise ProtocolError("message is not a JSON object")
    return message


def peer_uid(conn: socket.socket) -> Optional[int]:
    """The connected peer's uid via ``SO_PEERCRED`` (Linux); None where unavailable."""
    option = getattr(socket, "SO_PEERCRED", None)
    if option is None:
        return None
    try:
        raw = conn.getsockopt(socket.SOL_SOCKET, option, struct.calcsize("3i"))
    except OSError:
        return None
    _pid, uid, _gid = struct.unpack("3i", raw)
    return int(uid)
