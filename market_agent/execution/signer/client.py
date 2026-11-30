"""Trading-process side of the signer (SAFE-03): ``RemoteSigner`` and the gateway's exchange client.

``HL_SIGNER=local`` (default, development): the gateway loads the key itself,
as before. ``HL_SIGNER=remote``: the gateway never reads a key. It connects to
the signer daemon's socket (``HL_SIGNER_SOCKET``) and the daemon signs.

Where the SDK is wrapped: ``hyperliquid.exchange.Exchange`` builds every L1
action, signs it with ``sign_l1_action(self.wallet, ...)`` and hands action,
signature and nonce to ``Exchange._post_action``, the single place that
posts to ``/exchange``. :class:`RemoteSigner` stands in for the
``LocalAccount`` wallet (it has the ``address`` the SDK reads and a
``sign_message`` that returns an inert placeholder, never a signature), and
the gateway's exchange subclass replaces the placeholder in ``_post_action``
with the signature the daemon returns for exactly the action being posted.
The daemon recomputes the action hash itself, so what it policy-checks is
what is sent. Should a future SDK bypass ``_post_action``, the placeholder
is posted and the exchange rejects it: the failure mode is "no order", never
an order signed without the policy check.

The same ``_post_action`` hook runs an optional ``action_check`` first (the
SAFE-07 fencing check), in local and remote mode alike.

Time-bound signatures (remote mode): the SDK signs ``Exchange.expires_after``
into the action hash (``sign_l1_action(wallet, action, vault, nonce,
expires_after, is_mainnet)`` appends it to the msgpack'd action) and posts it
as ``expiresAfter`` in ``_post_action``. The hook sets its own value per
action instead: now + ``HL_SIGNER_MAX_VALIDITY_SECONDS`` (default 5 s) for a
risk increase, now + ``HL_SIGNER_EXIT_VALIDITY_SECONDS`` (default 60 s)
otherwise, sends it to the daemon to be signed, and posts exactly that value,
so the exchange rejects the action once it has passed. The request also
carries the active lease's fencing token, which the daemon checks against
Redis itself.
"""

from __future__ import annotations

import os
import socket
import stat
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from market_agent.execution.signer import protocol

SIGNER_MODES = frozenset({"local", "remote"})
# The placeholder the SDK's sign_inner turns into {"r": "0x0", "s": "0x0", "v": 0}.
_PLACEHOLDER = {"r": 0, "s": 0, "v": 0}
PLACEHOLDER_SIGNATURE = {"r": "0x0", "s": "0x0", "v": 0}
DEFAULT_MAX_VALIDITY_SECONDS = 5.0
DEFAULT_EXIT_VALIDITY_SECONDS = 60.0


class RemoteSignerError(RuntimeError):
    """The signer refused or could not be reached. Nothing was signed."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"signer refused ({code}): {message}")
        self.code = code


def signer_mode(env: Optional[Mapping[str, str]] = None) -> str:
    source = os.environ if env is None else env
    mode = str(source.get("HL_SIGNER", "") or "local").strip().lower()
    if mode not in SIGNER_MODES:
        raise RuntimeError(f"HL_SIGNER must be local or remote (got {mode!r})")
    return mode


class RemoteSigner:
    """A signing wallet whose key lives in the signer daemon."""

    def __init__(
        self,
        socket_path: str | os.PathLike[str],
        *,
        timeout: float = 5.0,
        max_validity_seconds: float = DEFAULT_MAX_VALIDITY_SECONDS,
        exit_validity_seconds: float = DEFAULT_EXIT_VALIDITY_SECONDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.socket_path = str(socket_path)
        self.timeout = max(0.1, float(timeout))
        self.max_validity_ms = max(100, int(float(max_validity_seconds) * 1000))
        self.exit_validity_ms = max(self.max_validity_ms, int(float(exit_validity_seconds) * 1000))
        self._clock = clock
        self._status: Optional[Dict[str, Any]] = None

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "RemoteSigner":
        source = os.environ if env is None else env
        timeout = float(str(source.get("HL_SIGNER_TIMEOUT_SECONDS", "") or "5"))
        validity = float(str(source.get("HL_SIGNER_MAX_VALIDITY_SECONDS", "") or DEFAULT_MAX_VALIDITY_SECONDS))
        exit_validity = float(str(source.get("HL_SIGNER_EXIT_VALIDITY_SECONDS", "") or DEFAULT_EXIT_VALIDITY_SECONDS))
        return cls(protocol.socket_path_from_env(source), timeout=timeout, max_validity_seconds=validity,
                   exit_validity_seconds=exit_validity)

    def expires_after_for(self, action: Mapping[str, Any], *, requested: Optional[int] = None) -> int:
        """The ``expiresAfter`` (ms) to sign for ``action``: short for a risk increase, longer for exits.

        ``requested`` is the caller's own deadline (the SDK client's
        ``expires_after``, e.g. the funding bot's open deadline). It is
        honoured when it is earlier than the signer's window, never to
        extend it; one already passed refuses the action before anything is
        signed or posted.
        """
        from market_agent.execution.signer.policy import ActionRefused, classify_action

        try:
            risk_increasing = classify_action(dict(action)).risk_increasing
        except ActionRefused:
            risk_increasing = True
        window = self.max_validity_ms if risk_increasing else self.exit_validity_ms
        now_ms = int(self._clock() * 1000)
        expires_after = now_ms + window
        if isinstance(requested, int) and not isinstance(requested, bool):
            if requested <= now_ms:
                raise RemoteSignerError("expired", f"the caller's deadline {requested} ms has already passed")
            expires_after = min(expires_after, int(requested))
        return expires_after

    def _request(self, message: Mapping[str, Any]) -> Dict[str, Any]:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.settimeout(self.timeout)
        try:
            try:
                conn.connect(self.socket_path)
                conn.sendall(protocol.encode(message))
                response = protocol.read_message(conn)
            except (OSError, protocol.ProtocolError) as exc:
                raise RemoteSignerError("unreachable", f"{type(exc).__name__}: {exc}"[:300]) from None
        finally:
            conn.close()
        if response.get("ok") is not True:
            raise RemoteSignerError(str(response.get("code") or "refused"), str(response.get("error") or "")[:300])
        return response

    def status(self, *, refresh: bool = False) -> Dict[str, Any]:
        if self._status is None or refresh:
            self._status = self._request({"op": "status"})
        return dict(self._status)

    @property
    def address(self) -> str:
        address = str(self.status().get("address") or "")
        if not (address.startswith("0x") and len(address) == 42):
            raise RemoteSignerError("bad_status", "the signer did not report a signing address")
        return address

    def sign_l1_action(
        self,
        action: Mapping[str, Any],
        vault_address: Optional[str],
        nonce: int,
        expires_after: Optional[int],
        is_mainnet: bool,
        *,
        fencing_token: Optional[int] = None,
        context: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        response = self._request({
            "op": "sign_l1_action",
            "action": dict(action),
            "vault_address": vault_address,
            "nonce": int(nonce),
            "expires_after": expires_after,
            "is_mainnet": bool(is_mainnet),
            "fencing_token": fencing_token,
            "context": dict(context or {}),
        })
        signature = response.get("signature")
        if not (isinstance(signature, dict) and {"r", "s", "v"} <= set(signature)):
            raise RemoteSignerError("bad_signature", "the signer returned no signature")
        return {"r": signature["r"], "s": signature["s"], "v": signature["v"]}

    def sign_message(self, *_args: Any, **_kwargs: Any) -> Dict[str, int]:
        """SDK hook: an inert placeholder. The real signature is fetched in ``_post_action``."""
        return dict(_PLACEHOLDER)


def _request_context() -> Dict[str, Any]:
    context: Dict[str, Any] = {"pid": os.getpid()}
    try:
        from market_agent.ops import structured_logging

        context["trace_id"] = structured_logging.get_trace_id() or ""
    except Exception:  # noqa: S110 - context is informational only
        pass
    return context


def _fencing_token() -> Optional[int]:
    """The active SAFE-07 lease's token (None without a lease)."""
    from market_agent.execution.lease import active_lease

    held = active_lease()
    token = getattr(held, "token", None) if held is not None else None
    return int(token) if isinstance(token, int) and not isinstance(token, bool) else None


_exchange_class: Optional[type] = None


def gateway_exchange_class() -> type:
    """``hyperliquid.exchange.Exchange`` with the gateway's ``_post_action`` hook (built on first use)."""
    global _exchange_class
    if _exchange_class is not None:
        return _exchange_class
    from hyperliquid.exchange import Exchange
    from hyperliquid.utils.constants import MAINNET_API_URL

    class GatewayExchange(Exchange):
        def __init__(
            self,
            wallet: Any,
            base_url: Optional[str] = None,
            *,
            action_check: Optional[Callable[[Mapping[str, Any]], None]] = None,
            **kwargs: Any,
        ) -> None:
            super().__init__(wallet, base_url, **kwargs)
            self._action_check = action_check

        def _post_action(self, action: Any, signature: Any, nonce: Any) -> Any:
            if self._action_check is not None:
                self._action_check(action)
            if isinstance(self.wallet, RemoteSigner):
                if signature != PLACEHOLDER_SIGNATURE:
                    raise RemoteSignerError("unexpected_signature", "a remote-signer action carried a local signature")
                expires_after = self.wallet.expires_after_for(action, requested=self.expires_after)
                # Recorded before the post: a lost response is not judged before this has passed.
                self.last_expires_after_ms = expires_after
                signature = self.wallet.sign_l1_action(
                    action,
                    self.vault_address,
                    int(nonce),
                    expires_after,
                    self.base_url == MAINNET_API_URL,
                    fencing_token=_fencing_token(),
                    context=_request_context(),
                )
                # The SDK's _post_action posts self.expires_after; post the signed value instead
                # (per call, so concurrent actions on one client never mix their expiries).
                payload = {
                    "action": action,
                    "nonce": nonce,
                    "signature": signature,
                    "vaultAddress": self.vault_address if action["type"] not in ["usdClassTransfer", "sendAsset"] else None,
                    "expiresAfter": expires_after,
                }
                return self.post("/exchange", payload)
            # Local signing: the SDK signed and posts its own expires_after (None: no expiry).
            self.last_expires_after_ms = self.expires_after
            return super()._post_action(action, signature, nonce)

    _exchange_class = GatewayExchange
    return GatewayExchange


def key_paths_readable_by_this_process(paths: List[str]) -> List[str]:
    """The key files among ``paths`` this process could open (strict remote mode refuses to start then)."""
    readable = []
    for text in paths:
        if not text:
            continue
        path = Path(text).expanduser()
        try:
            info = path.stat()
        except FileNotFoundError:
            continue
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode) and os.access(path, os.R_OK):
            readable.append(str(path))
    return readable


def remote_signer_problems(env: Optional[Mapping[str, str]] = None, *, probe: bool = True) -> List[str]:
    """Why this trading process may not run with ``HL_SIGNER=remote``; empty when it may.

    The trading process must hold no key: ``HL_SECRET_KEY`` must not be set,
    and neither ``HL_SECRET_KEY_FILE`` nor the key file the signer reports
    may be readable by this process. With ``probe`` the signer is asked for
    its status (address and key path) over the socket.
    """
    source = os.environ if env is None else env
    problems: List[str] = []
    if str(source.get("HL_SECRET_KEY", "") or "").strip():
        problems.append("HL_SIGNER=remote: HL_SECRET_KEY must not be set in the trading process")
    paths = [str(source.get("HL_SECRET_KEY_FILE", "") or "").strip()]
    if not probe:
        problems.extend(
            f"HL_SIGNER=remote: the trading process can read the key file {path}"
            for path in key_paths_readable_by_this_process(paths)
        )
        return problems
    signer = RemoteSigner.from_env(source)
    try:
        status = signer.status()
    except RemoteSignerError as exc:
        problems.append(f"HL_SIGNER=remote: the signer at {signer.socket_path} is unavailable ({exc.code})")
        status = {}
    paths.append(str(status.get("key_path") or ""))
    own_uid = os.getuid() if hasattr(os, "getuid") else None
    if status and own_uid is not None and status.get("uid") == own_uid:
        problems.append("HL_SIGNER=remote: the signer runs as the trading process's own user; run it as its own user")
    problems.extend(
        f"HL_SIGNER=remote: the trading process can read the key file {path}"
        for path in key_paths_readable_by_this_process(paths)
    )
    return problems
