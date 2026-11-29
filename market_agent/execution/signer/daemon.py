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
``HL_SIGNER_MAX_NONCE_SKEW_MS``, ``TRADING_HALT_PATH`` (must be the trader's
halt file), the security policy preset (``SECURITY_POLICY_PRESET``) and the
order journal settings (``ORDER_JOURNAL_PATH``: give the signer its own file).
"""

from __future__ import annotations

import grp
import logging
import os
import socket
import stat
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Set

from market_agent.execution import order_journal
from market_agent.execution.signer import protocol
from market_agent.execution.signer.policy import PolicyDecision, SignerPolicy

_logger = logging.getLogger("market_agent.execution.signer")

ALLOWED_SOCKET_MODES = frozenset({0o600, 0o660})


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
            return {"ok": False, "code": "unknown_op", "error": "unknown op"}
        action = request.get("action")
        decision = self.policy.check(
            action,
            vault_address=request.get("vault_address"),
            nonce=request.get("nonce"),
            expires_after=request.get("expires_after"),
            is_mainnet=request.get("is_mainnet"),
        )
        context = request.get("context")
        entry: Dict[str, Any] = {
            "signer": self.address,
            "peer_uid": peer_uid,
            "nonce": request.get("nonce") if isinstance(request.get("nonce"), int) else None,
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
            return {"ok": False, "code": "sdk_missing", "error": "hyperliquid-python-sdk is not installed"}
        try:
            signature = sign_l1_action(
                self._wallet,
                request["action"],
                None,
                int(request["nonce"]),
                request.get("expires_after"),
                self.policy.is_mainnet,
            )
        except Exception as exc:
            return {"ok": False, "code": "sign_failed", "error": type(exc).__name__}
        return {"ok": True, "signature": signature, "decision": decision.code}

    # ------------------------------------------------------------------ socket

    def _peer_allowed(self, uid: Optional[int]) -> bool:
        if uid is None:
            # No SO_PEERCRED on this platform: the socket mode is the only check.
            return not hasattr(socket, "SO_PEERCRED")
        return uid in self.allowed_uids

    def _serve_connection(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(10.0)
            uid = protocol.peer_uid(conn)
            if not self._peer_allowed(uid):
                _logger.error("signer refused a connection from uid %s", uid)
                try:
                    conn.sendall(protocol.encode({"ok": False, "code": "peer_not_allowed", "error": "peer not allowed"}))
                except OSError:
                    pass
                return
            try:
                request = protocol.read_message(conn)
            except (protocol.ProtocolError, OSError) as exc:
                try:
                    conn.sendall(protocol.encode({"ok": False, "code": "bad_request", "error": str(exc)[:200]}))
                except OSError:
                    pass
                return
            response = self.handle(request, peer_uid=uid)
            try:
                conn.sendall(protocol.encode(response))
            except (protocol.ProtocolError, OSError):
                return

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
            threading.Thread(target=self._serve_connection, args=(conn,), name="signer-conn", daemon=True).start()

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


def _asset_names(base_url: str, env: Mapping[str, str]) -> Dict[int, str]:
    """Asset id -> coin name from the public info endpoint (read-only, no key)."""
    from hyperliquid.info import Info

    dexes = [item.strip() for item in str(env.get("HL_SIGNER_PERP_DEXS", "") or "").split(",") if item.strip()]
    info = Info(base_url, True, perp_dexs=([""] + dexes) if dexes else None)  # noqa: RUF005 (default dex first)
    return {int(asset): str(coin) for coin, asset in dict(info.coin_to_asset).items()}


def build_from_env(env: Optional[Mapping[str, str]] = None) -> SignerDaemon:
    """The daemon for the signer process's environment. Raises on any unsafe setting."""
    import eth_account

    from market_agent.execution.key_custody import load_signing_key
    from market_agent.execution.risk_guard import require_explicit_network, verify_signer_is_not_account
    from market_agent.execution.signer.policy import require_allowlist_assets
    from market_agent.security.environment import is_strict

    source: Mapping[str, str] = os.environ if env is None else env
    network = require_explicit_network(source)
    key = load_signing_key(source, for_signer=True)
    if env is None:
        os.environ.pop("HL_SECRET_KEY", None)
    wallet = eth_account.Account.from_key(key)
    del key
    account = str(source.get("HL_ACCOUNT_ADDRESS", "") or "").strip()
    if account:
        verify_signer_is_not_account(wallet.address, account, source)
    asset_names: Dict[int, str] = {}
    if require_allowlist_assets(source):
        from hyperliquid.utils import constants

        base_url = constants.MAINNET_API_URL if network == "mainnet" else constants.TESTNET_API_URL
        try:
            asset_names = _asset_names(base_url, source)
        except Exception as exc:
            _logger.error("signer could not load asset names (%s); risk increases will be refused", type(exc).__name__)
    policy = SignerPolicy.from_env(source, asset_names=asset_names)
    strict = is_strict(source)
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
        allowed_uids=parse_allowed_uids(str(source.get("HL_SIGNER_ALLOWED_UIDS", "") or "")),
        socket_mode=parse_socket_mode(str(source.get("HL_SIGNER_SOCKET_MODE", "") or "")),
        socket_group=str(source.get("HL_SIGNER_SOCKET_GROUP", "") or "").strip(),
        key_path=_absolute(str(source.get("HL_SECRET_KEY_FILE", "") or "").strip()),
    )


def _absolute(path_text: str) -> str:
    if not path_text:
        return ""
    try:
        return str(Path(path_text).expanduser().resolve())
    except (OSError, RuntimeError):
        return path_text
