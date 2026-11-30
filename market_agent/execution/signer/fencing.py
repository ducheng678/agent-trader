"""The signer's own, read-only check of the trader's fencing token (SAFE-03 with SAFE-07).

The trader sends its lease token with every signing request. The signer
reads the lease from Redis itself, with the key layout of
:mod:`market_agent.execution.lease` (it never writes it), and decides:

- risk-increasing actions are signed only when the token equals the current
  fence counter and the lease key still exists. A missing token, a stale
  token, an expired lease and an unreadable lease are all refused;
- risk-reducing actions (exits, stops, cancels) are refused only for a token
  known to be stale (a newer token exists). An unreadable lease or a request
  without a token does not stop an exit.

Environment (signer process): ``TRADER_LEASE_REDIS_URL`` (falls back to
``MARKET_AGENT_REDIS_URL`` when ``TRADER_LEASE_BACKEND=redis``),
``HL_ACCOUNT_ADDRESS`` and ``HYPERLIQUID_NETWORK`` (the lease key).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from market_agent.execution.lease import lease_key


class FenceConfigError(RuntimeError):
    """The signer's lease check is misconfigured."""


@dataclass(frozen=True)
class FenceRefusal:
    code: str
    message: str


def _text(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value)


def _truthy(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


class LeaseFenceCheck:
    """Read-only lease check. ``client`` needs only ``get``."""

    def __init__(self, client: Any, *, account_address: str, network: str) -> None:
        self._client = client
        self.key = lease_key(account_address, network)
        self.fence_key = f"{self.key}:fence"

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> Optional["LeaseFenceCheck"]:
        """The check for the signer's environment; None when no lease is configured. Raises on a half-configured one."""
        source = os.environ if env is None else env
        backend = str(source.get("TRADER_LEASE_BACKEND", "") or "").strip().lower()
        url = str(source.get("TRADER_LEASE_REDIS_URL", "") or "").strip()
        if not url and backend == "redis":
            url = str(source.get("MARKET_AGENT_REDIS_URL", "") or "").strip()
        if not url:
            if backend == "redis" or _truthy(source.get("TRADER_REQUIRE_LEASE")):
                raise FenceConfigError("the trader lease is configured: the signer needs TRADER_LEASE_REDIS_URL to check it")
            return None
        account = str(source.get("HL_ACCOUNT_ADDRESS", "") or "").strip()
        network = str(source.get("HYPERLIQUID_NETWORK", "") or "").strip()
        if not account or not network:
            raise FenceConfigError("the signer's lease check needs HL_ACCOUNT_ADDRESS and HYPERLIQUID_NETWORK")
        try:
            import redis
        except ImportError:
            raise FenceConfigError("TRADER_LEASE_REDIS_URL is set but the redis package is not installed") from None
        from market_agent.execution.key_custody import redis_url_with_credentials

        url = redis_url_with_credentials(url, source)
        client = redis.Redis.from_url(url, socket_timeout=1.0, socket_connect_timeout=1.0, decode_responses=True)
        return cls(client, account_address=account, network=network)

    def _read(self) -> tuple[Optional[int], Optional[str]]:
        """``(fence, holder)``. Raises when the lease cannot be read."""
        fence_text = _text(self._client.get(self.fence_key))
        holder = _text(self._client.get(self.key))
        fence = int(fence_text) if fence_text is not None else None
        return fence, holder

    def refusal(self, token: Any, *, risk_increasing: bool) -> Optional[FenceRefusal]:
        """None when the action may be signed as far as the lease is concerned. Never raises."""
        if token is not None and (isinstance(token, bool) or not isinstance(token, int) or token < 1):
            return FenceRefusal("malformed", "fencing_token must be a positive integer or null")
        if token is None and not risk_increasing:
            return None
        try:
            fence, holder = self._read()
        except Exception as exc:
            if risk_increasing:
                return FenceRefusal("lease_unreadable", f"the trader lease cannot be read ({type(exc).__name__})")
            return None
        if not risk_increasing:
            if fence is not None and token is not None and fence > token:
                return FenceRefusal("lease_stale", f"fencing token {token} is stale (current {fence})")
            return None
        if token is None:
            return FenceRefusal("fencing_token_missing", "a risk increase needs the trader's fencing token")
        if fence is None or fence != token:
            return FenceRefusal("lease_stale", f"fencing token {token} is not the current one ({fence})")
        if holder is None:
            return FenceRefusal("lease_not_held", "the trader lease has expired")
        return None


__all__ = ["FenceConfigError", "FenceRefusal", "LeaseFenceCheck"]
