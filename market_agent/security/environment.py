"""One definition of "strict" for every production-only control.

A process is strict when ``MARKET_AGENT_ENVIRONMENT`` names a production-like
environment, OR live trading is on (``ENABLE_LIVE_TRADING=true``), OR the
environment is unset or unrecognised. Only an explicit development/test
environment with live trading off is relaxed.

Every control that is mandatory in production (order journal, event
signatures, admin capabilities, report signing, policy release checks, gate
bypasses) must call :func:`is_strict` rather than keep its own list.
"""

from __future__ import annotations

import os
from typing import Mapping, Optional

RELAXED_ENVIRONMENTS = frozenset({"development", "dev", "local", "test", "testing"})


def _source(env: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if env is None else env


def live_trading_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    return str(_source(env).get("ENABLE_LIVE_TRADING", "") or "").strip().lower() == "true"


def environment_name(env: Optional[Mapping[str, str]] = None) -> str:
    return str(_source(env).get("MARKET_AGENT_ENVIRONMENT", "") or "").strip().lower()


def is_strict(env: Optional[Mapping[str, str]] = None) -> bool:
    if live_trading_enabled(env):
        return True
    return environment_name(env) not in RELAXED_ENVIRONMENTS


def is_relaxed(env: Optional[Mapping[str, str]] = None) -> bool:
    return not is_strict(env)
