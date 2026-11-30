"""One definition of "strict" for every production-only control.

A process is strict when ``MARKET_AGENT_ENVIRONMENT`` names a production-like
environment, OR live trading is on (``ENABLE_LIVE_TRADING=true``), OR the
process declared that it sends real orders (:func:`declare_real_orders`:
``python -m funding_fee_avoidance --execute``), OR the environment is unset
or unrecognised. Only an explicit development/test environment with live
trading off is relaxed.

Every control that is mandatory in production (order journal, event
signatures, admin capabilities, report signing, policy release checks, gate
bypasses) must call :func:`is_strict` rather than keep its own list.
"""

from __future__ import annotations

import os
import threading
from typing import Mapping, Optional

RELAXED_ENVIRONMENTS = frozenset({"development", "dev", "local", "test", "testing"})

# Real-order entry points other than ENABLE_LIVE_TRADING that declared
# themselves in this process. Process-wide on purpose: no environment file
# can set or clear it, and a child process does not inherit it.
_real_order_sources: set[str] = set()
_real_order_lock = threading.Lock()


def declare_real_orders(source: str) -> None:
    """This process sends real orders through ``source`` (e.g. ``funding_fee_avoidance --execute``).

    From then on the process is strict, and the security policy refuses the
    dev and shadow presets for it (``market_agent.security.policy.preset_from_env``).
    """
    name = str(source or "").strip()
    if not name:
        raise ValueError("declare_real_orders needs the name of the entry point")
    with _real_order_lock:
        _real_order_sources.add(name)


def clear_real_orders(source: str) -> None:
    """Withdraw a declaration (the entry point is done sending orders)."""
    with _real_order_lock:
        _real_order_sources.discard(str(source or "").strip())


def real_orders_declared() -> str:
    """The declared real-order entry points, comma separated ("" when none)."""
    with _real_order_lock:
        return ", ".join(sorted(_real_order_sources))


def _source(env: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if env is None else env


def live_trading_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    return str(_source(env).get("ENABLE_LIVE_TRADING", "") or "").strip().lower() == "true"


def environment_name(env: Optional[Mapping[str, str]] = None) -> str:
    return str(_source(env).get("MARKET_AGENT_ENVIRONMENT", "") or "").strip().lower()


def is_strict(env: Optional[Mapping[str, str]] = None) -> bool:
    if live_trading_enabled(env) or real_orders_declared():
        return True
    return environment_name(env) not in RELAXED_ENVIRONMENTS


def is_relaxed(env: Optional[Mapping[str, str]] = None) -> bool:
    return not is_strict(env)
