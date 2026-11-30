"""The signer daemon: the only process that holds the Hyperliquid signing key (SAFE-03).

Run it as its own user (``agent-trader-signer``), from
``deploy/systemd/agent-trader-signer.service``::

    python -m market_agent.execution.signer

It loads the key once (``HL_SECRET_KEY_FILE``, owner-only, the same rules as
:mod:`market_agent.execution.key_custody`), listens on a Unix-domain socket
and signs only the Hyperliquid L1 actions :mod:`.policy` accepts. Every
request, signed or refused, is journaled (order journal kind ``signature``).

Socket access:

- the socket file is created with mode ``0600`` (``HL_SIGNER_SOCKET_MODE``;
  ``0660`` together with ``HL_SIGNER_SOCKET_GROUP`` when the trader runs as
  another user that is a member of that group; nothing else is accepted);
- every connection's peer uid is read with ``SO_PEERCRED`` and must be the
  signer's own uid or one listed in ``HL_SIGNER_ALLOWED_UIDS``. Where
  ``SO_PEERCRED`` does not exist (not Linux) only the file mode protects it.

Environment (signer process): ``HL_SECRET_KEY_FILE``, ``HYPERLIQUID_NETWORK``,
``HL_ACCOUNT_ADDRESS`` (refuses a key that is the account's own key),
``HL_SIGNER_SOCKET``, ``HL_SIGNER_SOCKET_MODE``, ``HL_SIGNER_SOCKET_GROUP``,
``HL_SIGNER_ALLOWED_UIDS``, ``HL_SIGNER_PERP_DEXS`` (builder dexes whose asset
ids the allowlist check resolves), ``HL_SIGNER_RATE_MULTIPLIER``,
``HL_SIGNER_MAX_NONCE_SKEW_MS``, ``HL_SIGNER_MAX_VALIDITY_SECONDS``,
``HL_SIGNER_EXIT_VALIDITY_SECONDS``, ``HL_SIGNER_ALLOW_DEADMAN_REMOVAL``,
``HL_SIGNER_MAX_CONNECTIONS`` (concurrent connections; more are refused at
once), ``HL_SIGNER_REQUEST_DEADLINE_SECONDS`` (whole-request read deadline),
``HL_SIGNER_MAX_REQUEST_BYTES``, ``TRADER_LEASE_REDIS_URL`` (the lease the
fencing token is checked against, read-only), ``TRADING_HALT_PATH`` (must be
the trader's halt file), the security policy preset
(``SECURITY_POLICY_PRESET``) and the order journal settings
(``ORDER_JOURNAL_PATH``: give the signer its own file).

The signer reads the public info endpoint (no key) for asset names and the
reference (mid) prices the notional caps are computed against.
"""

from __future__ import annotations

import grp
import logging
import os
import socket
import stat
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Set

from market_agent.execution import order_journal
from market_agent.execution.signer import protocol
from market_agent.execution.signer.policy import PolicyDecision, SignerPolicy

_logger = logging.getLogger("market_agent.execution.signer")

ALLOWED_SOCKET_MODES = frozenset({0o600, 0o660})
DEFAULT_MAX_CONNECTIONS = 8
DEFAULT_REQUEST_DEADLINE_SECONDS = 2.0
DEFAULT_MAX_REQUEST_BYTES = 64 * 1024


class SignerConfigError(RuntimeError):
    """The signer refuses to start with this configuration."""


def parse_socket_mode(value: str) -> int:
    text = str(value or "").strip() or "0600"
    try:
        mode = int(text, 8)
    except ValueError:
        raise SignerConfigError(f"HL_SIGNER_SOCKET_MODE {text!r} is not an octal mode") from None
    if mode not in ALLOWED_SOCKET_MODES:
        raise SignerConfigError("HL_SIGNER_SOCKET_MODE must be 0600 (or 0660 with HL_SIGNER_SOCKET_GROUP)")
    return mode


def parse_allowed_uids(value: str) -> Set[int]:
    uids: Set[int] = set()
    for item in str(value or "").replace(";", ",").split(","):
        text = item.strip()
        if not text:
            continue
        try:
            uids.add(int(text))
        except ValueError:
            raise SignerConfigError(f"HL_SIGNER_ALLOWED_UIDS entry {text!r} is not a uid") from None
    return uids


class SignerDaemon:
    def __init__(
        self,
        *,
        wallet: Any,
        policy: SignerPolicy,
        socket_path: str | os.PathLike[str],
        journal: Optional[order_journal.OrderJournal] = None,
        journal_required: bool = False,
        allowed_uids: Optional[Iterable[int]] = None,
        socket_mode: int = 0o600,
        socket_group: str = "",
        key_path: str = "",
        max_connections: int = DEFAULT_MAX_CONNECTIONS,
        request_deadline_seconds: float = DEFAULT_REQUEST_DEADLINE_SECONDS,
        max_request_bytes: int = DEFAULT_MAX_REQUEST_BYTES,
    ) -> None:
        if socket_mode not in ALLOWED_SOCKET_MODES:
            raise SignerConfigError("socket mode must be 0600 or 0660")
        if socket_mode == 0o660 and not socket_group:
            raise SignerConfigError("HL_SIGNER_SOCKET_MODE=0660 needs HL_SIGNER_SOCKET_GROUP")
        self._wallet = wallet
        self.policy = policy
        self.socket_path = Path(socket_path)
        self._journal = journal
        self._journal_required = journal_required
        own_uid = os.getuid() if hasattr(os, "getuid") else -1
        self.allowed_uids: Set[int] = {own_uid, *(allowed_uids or ())}
        self.socket_mode = socket_mode
        self.socket_group = socket_group
        self.key_path = key_path
        self.max_connections = max(1, int(max_connections))
        self.request_deadline_seconds = max(0.05, float(request_deadline_seconds))
        self.max_request_bytes = max(1024, min(int(max_request_bytes), protocol.MAX_MESSAGE_BYTES))
        self._slots = threading.BoundedSemaphore(self.max_connections)
        self._server: Optional[socket.socket] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def address(self) -> str:
        return str(self._wallet.address)

    # ------------------------------------------------------------------ requests

    def _journal_request(self, payload: Dict[str, Any]) -> bool:
        if self._journal is None:
            return not self._journal_required
        try:
            self._journal.append("signature", payload)
        except Exception as exc:
            _logger.error("signer journal write failed: %s", type(exc).__name__)
            return False
        return True

    def _refusal(self, code: str, message: str, *, peer_uid: Optional[int],
                 request: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Journal a refusal made outside the policy (transport, op, signing) and return its response."""
        entry: Dict[str, Any] = {
            "signer": self.address,
            "peer_uid": peer_uid,
            "decision": {"allowed": False, "code": code, "message": message[:300]},
        }
        if request is not None:
            entry["op"] = str(request.get("op"))[:64]
            nonce = request.get("nonce")
            entry["nonce"] = nonce if isinstance(nonce, int) and not isinstance(nonce, bool) else None
        self._journal_request(entry)
        return {"ok": False, "code": code, "error": message[:300]}

    def handle(self, request: Mapping[str, Any], *, peer_uid: Optional[int]) -> Dict[str, Any]:
        """Answer one request. Never raises."""
        op = request.get("op")
        if op == "status":
            return {
                "ok": True,
                "address": self.address,
                "network": "mainnet" if self.policy.is_mainnet else "testnet",
                "key_path": self.key_path,
                "uid": os.getuid() if hasattr(os, "getuid") else None,
                "pid": os.getpid(),
            }
        if op != "sign_l1_action":
            return self._refusal("unknown_op", "unknown op", peer_uid=peer_uid, request=request)
        action = request.get("action")
        decision = self.policy.check(
            action,
            vault_address=request.get("vault_address"),
            nonce=request.get("nonce"),
            expires_after=request.get("expires_after"),
            is_mainnet=request.get("is_mainnet"),
            fencing_token=request.get("fencing_token"),
        )
        context = request.get("context")
        expires_after = request.get("expires_after")
        fencing_token = request.get("fencing_token")
        entry: Dict[str, Any] = {
            "signer": self.address,
            "peer_uid": peer_uid,
            "nonce": request.get("nonce") if isinstance(request.get("nonce"), int) else None,
            "expires_after": expires_after if isinstance(expires_after, int) and not isinstance(expires_after, bool) else None,
            "fencing_token": fencing_token if isinstance(fencing_token, int) and not isinstance(fencing_token, bool) else None,
            "decision": decision.as_dict(),
            "action": action if isinstance(action, dict) else None,
            "context": dict(context) if isinstance(context, dict) else {},
        }
        journaled = self._journal_request(entry)
        if not decision.allowed:
            return {"ok": False, "code": decision.code, "error": decision.message}
        risk_increasing = bool(decision.classification and decision.classification.risk_increasing)
        if risk_increasing and not journaled:
            # Never sign an unjournaled risk increase; exits are still signed.
            return {"ok": False, "code": "journal_unavailable", "error": "the signer journal is unavailable"}
        return self._sign(request, decision)

    def _sign(self, request: Mapping[str, Any], decision: PolicyDecision) -> Dict[str, Any]:
        try:
            from hyperliquid.utils.signing import sign_l1_action
        except ImportError:
            return self._refusal("sdk_missing", "hyperliquid-python-sdk is not installed", peer_uid=None, request=request)
        try:
            # Exactly the expiresAfter the policy checked: the exchange rejects the action after it.
            signature = sign_l1_action(
                self._wallet,
                request["action"],
                None,
                int(request["nonce"]),
                int(request["expires_after"]),
                self.policy.is_mainnet,
            )
        except Exception as exc:
            return self._refusal("sign_failed", type(exc).__name__, peer_uid=None, request=request)
        return {"ok": True, "signature": signature, "decision": decision.code}

    # ------------------------------------------------------------------ socket

    def _peer_allowed(self, uid: Optional[int]) -> bool:
        if uid is None:
            # No SO_PEERCRED on this platform: the socket mode is the only check.
            return not hasattr(socket, "SO_PEERCRED")
        return uid in self.allowed_uids

    @staticmethod
    def _send(conn: socket.socket, message: Mapping[str, Any], *, timeout: float) -> None:
        try:
            conn.settimeout(max(0.05, timeout))
            conn.sendall(protocol.encode(message))
        except (protocol.ProtocolError, OSError):
            pass

    def _serve_connection(self, conn: socket.socket) -> None:
        try:
            self._serve_one(conn)
        finally:
            self._slots.release()

    def _serve_one(self, conn: socket.socket) -> None:
        with conn:
            deadline = time.monotonic() + self.request_deadline_seconds
            uid = protocol.peer_uid(conn)
            if not self._peer_allowed(uid):
                _logger.error("signer refused a connection from uid %s", uid)
                response = self._refusal("peer_not_allowed", "peer not allowed", peer_uid=uid)
                self._send(conn, response, timeout=0.5)
                return
            try:
                request = protocol.read_message(conn, max_bytes=self.max_request_bytes, deadline=deadline)
            except (protocol.ProtocolError, OSError) as exc:
                response = self._refusal("bad_request", str(exc)[:200], peer_uid=uid)
                self._send(conn, response, timeout=0.5)
                return
            response = self.handle(request, peer_uid=uid)
            self._send(conn, response, timeout=2.0)

    def _refuse_busy(self, conn: socket.socket) -> None:
        with conn:
            uid = protocol.peer_uid(conn)
            _logger.error("signer refused a connection: %d connections already open", self.max_connections)
            response = self._refusal("busy", f"the signer already serves {self.max_connections} connections",
                                     peer_uid=uid)
            try:
                conn.setblocking(False)
                conn.send(protocol.encode(response))
            except (protocol.ProtocolError, OSError):
                pass

    def _prepare_socket_path(self) -> None:
        parent = self.socket_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        try:
            info = self.socket_path.lstat()
        except FileNotFoundError:
            return
        if not stat.S_ISSOCK(info.st_mode):
            raise SignerConfigError(f"{self.socket_path} exists and is not a socket; refusing to replace it")
        self.socket_path.unlink()

    def bind(self) -> None:
        self._prepare_socket_path()
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        previous = os.umask(0o177)
        try:
            server.bind(str(self.socket_path))
        finally:
            os.umask(previous)
        if self.socket_group:
            try:
                gid = grp.getgrnam(self.socket_group).gr_gid
            except KeyError:
                server.close()
                raise SignerConfigError(f"HL_SIGNER_SOCKET_GROUP {self.socket_group!r} does not exist") from None
            os.chown(str(self.socket_path), -1, gid)
        os.chmod(str(self.socket_path), self.socket_mode)
        server.listen(16)
        server.settimeout(0.5)
        self._server = server

    def serve_forever(self) -> None:
        if self._server is None:
            self.bind()
        server = self._server
        if server is None:
            raise SignerConfigError("the signer socket is not bound")
        while not self._stop.is_set():
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._stop.is_set():
                    break
                raise
            if not self._slots.acquire(blocking=False):
                self._refuse_busy(conn)
                continue
            try:
                threading.Thread(target=self._serve_connection, args=(conn,), name="signer-conn", daemon=True).start()
            except RuntimeError:
                self._slots.release()
                conn.close()

    def start(self) -> "SignerDaemon":
        """Serve on a background thread (tests and embedding)."""
        self.bind()
        self._thread = threading.Thread(target=self.serve_forever, name="signer", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._server is not None:
            self._server.close()
            self._server = None
        try:
            if stat.S_ISSOCK(self.socket_path.lstat().st_mode):
                self.socket_path.unlink()
        except OSError:
            pass


def _env_number(source: Mapping[str, str], name: str, default: float) -> float:
    text = str(source.get(name, "") or "").strip()
    if not text:
        return default
    try:
        return float(text)
    except ValueError:
        raise SignerConfigError(f"{name} must be a number (got {text!r})") from None


def build_from_env(env: Optional[Mapping[str, str]] = None) -> SignerDaemon:
    """The daemon for the signer process's environment. Raises on any unsafe setting."""
    import eth_account
    from hyperliquid.utils import constants

    from market_agent.execution.key_custody import load_signing_key
    from market_agent.execution.risk_guard import require_explicit_network, verify_signer_is_not_account
    from market_agent.execution.signer.fencing import FenceConfigError, LeaseFenceCheck
    from market_agent.execution.signer.reference import InfoMids, ReferencePrices
    from market_agent.security.environment import is_strict

    source: Mapping[str, str] = os.environ if env is None else env
    network = require_explicit_network(source)
    strict = is_strict(source)
    allowed_uids = parse_allowed_uids(str(source.get("HL_SIGNER_ALLOWED_UIDS", "") or ""))
    if strict and not allowed_uids:
        # The trader runs as another user: without its uid listed every request is
        # refused, so a strict signer refuses to start instead of looking healthy.
        raise SignerConfigError(
            "HL_SIGNER_ALLOWED_UIDS must list the trader's uid in strict mode "
            "(the signer unit's drop-in sets it); refusing to start"
        )
    key = load_signing_key(source, for_signer=True)
    if env is None:
        os.environ.pop("HL_SECRET_KEY", None)
    wallet = eth_account.Account.from_key(key)
    del key
    account = str(source.get("HL_ACCOUNT_ADDRESS", "") or "").strip()
    if account:
        verify_signer_is_not_account(wallet.address, account, source)
    try:
        lease_check = LeaseFenceCheck.from_env(source)
    except FenceConfigError as exc:
        raise SignerConfigError(str(exc)) from None
    base_url = constants.MAINNET_API_URL if network == "mainnet" else constants.TESTNET_API_URL
    dexes = [item.strip() for item in str(source.get("HL_SIGNER_PERP_DEXS", "") or "").split(",") if item.strip()]
    mids = InfoMids(base_url, dexes)
    asset_names: Dict[int, str] = {}
    try:
        asset_names = mids.asset_names()
    except Exception as exc:
        _logger.error("signer could not load asset names (%s); risk increases will be refused", type(exc).__name__)
    policy = SignerPolicy.from_env(source, asset_names=asset_names, reference_price=ReferencePrices(mids).price,
                                   lease_check=lease_check)
    journal: Optional[order_journal.OrderJournal]
    try:
        journal = order_journal.OrderJournal.from_env(source) if order_journal.journal_enabled(source) else None
    except order_journal.JournalError as exc:
        if strict:
            raise SignerConfigError(f"signer journal unavailable: {exc}") from None
        journal = None
    return SignerDaemon(
        wallet=wallet,
        policy=policy,
        socket_path=protocol.socket_path_from_env(source),
        journal=journal,
        journal_required=strict,
        allowed_uids=allowed_uids,
        socket_mode=parse_socket_mode(str(source.get("HL_SIGNER_SOCKET_MODE", "") or "")),
        socket_group=str(source.get("HL_SIGNER_SOCKET_GROUP", "") or "").strip(),
        key_path=_absolute(str(source.get("HL_SECRET_KEY_FILE", "") or "").strip()),
        max_connections=int(_env_number(source, "HL_SIGNER_MAX_CONNECTIONS", DEFAULT_MAX_CONNECTIONS)),
        request_deadline_seconds=_env_number(source, "HL_SIGNER_REQUEST_DEADLINE_SECONDS",
                                             DEFAULT_REQUEST_DEADLINE_SECONDS),
        max_request_bytes=int(_env_number(source, "HL_SIGNER_MAX_REQUEST_BYTES", DEFAULT_MAX_REQUEST_BYTES)),
    )


def _absolute(path_text: str) -> str:
    if not path_text:
        return ""
    try:
        return str(Path(path_text).expanduser().resolve())
    except (OSError, RuntimeError):
        return path_text
