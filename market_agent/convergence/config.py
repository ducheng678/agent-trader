"""Decision-source switch and shadow settings (blueprint 3.5: wrap, shadow, switch).

``DECISION_SOURCE`` selects who decides on the live path:

``legacy`` (default)
    The single-prompt ``DiscretionaryLLMEngine`` decides and trades. Nothing
    else runs.
``shadow``
    The legacy engine still decides and trades. For every decision it makes,
    the governed workflow runs in a background worker on the same live
    context, with no execution; both decisions are journaled and compared.
``governed``
    The governed workflow's intent is executed through the normal gateway and
    pre-trade guard, with the guard limits scaled down by a canary fraction.
    Allowed ONLY when the active security policy has a ``convergence`` section
    with ``decision_source: governed`` and ``canary_fraction`` in (0, 1].
    That section is in no preset: adding it changes the policy hash and needs
    a person-approved policy release. It also needs the Harness host
    bindings (``MARKET_AGENT_HARNESS_HOST_FACTORY``): governed intents run
    through the Harness and carry a verified signed receipt. In strict mode
    ``governed`` without the section or the bindings refuses to start; in
    relaxed mode it falls back to ``shadow`` with a warning, so the governed
    workflow never trades by accident.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping, Optional

from market_agent.security.environment import is_strict

_logger = logging.getLogger("market_agent.convergence")

LEGACY = "legacy"
SHADOW = "shadow"
GOVERNED = "governed"
DECISION_SOURCES = (LEGACY, SHADOW, GOVERNED)
DECISION_SOURCE_ENV = "DECISION_SOURCE"


class ConvergenceConfigError(RuntimeError):
    """The requested decision source is not allowed; the trader must not start."""


@dataclass(frozen=True)
class DecisionSourceConfig:
    source: str
    canary_fraction: Optional[float] = None
    requested: str = LEGACY
    policy_preset: str = ""
    policy_hash: str = ""
    note: str = ""

    @property
    def runs_shadow(self) -> bool:
        return self.source == SHADOW

    @property
    def governed_executes(self) -> bool:
        return self.source == GOVERNED

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "requested": self.requested,
            "canary_fraction": self.canary_fraction,
            "policy_preset": self.policy_preset,
            "policy_hash": self.policy_hash,
            "note": self.note,
        }


HARNESS_HOST_FACTORY_ENV = "MARKET_AGENT_HARNESS_HOST_FACTORY"


def harness_host_factory_configured(env: Optional[Mapping[str, str]] = None) -> bool:
    """The Harness host factory (``module:callable``) the governed runner needs is configured."""
    source = os.environ if env is None else env
    module, separator, attribute = str(source.get("MARKET_AGENT_HARNESS_HOST_FACTORY", "") or "").strip().rpartition(":")
    return bool(separator and module and attribute)


def requested_decision_source(env: Optional[Mapping[str, str]] = None) -> str:
    source = os.environ if env is None else env
    raw = str(source.get("DECISION_SOURCE", "legacy") or "").strip().lower()
    value = raw or LEGACY
    if value not in DECISION_SOURCES:
        raise ConvergenceConfigError(
            f"{DECISION_SOURCE_ENV}={raw!r} is not one of {', '.join(DECISION_SOURCES)}"
        )
    return value


def policy_convergence_section(policy: Any) -> Optional[Mapping[str, Any]]:
    data = getattr(policy, "data", None)
    if not isinstance(data, Mapping):
        return None
    section = data.get("convergence")
    return section if isinstance(section, Mapping) else None


def _canary_fraction(section: Mapping[str, Any]) -> Optional[float]:
    value = section.get("canary_fraction")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if not math.isfinite(number) or not 0.0 < number <= 1.0:
        return None
    return number


def resolve_decision_source(
    env: Optional[Mapping[str, str]] = None,
    *,
    policy: Any = None,
) -> DecisionSourceConfig:
    """The decision source this process may use. Raises :class:`ConvergenceConfigError`.

    ``policy`` defaults to the active security policy; it is loaded only when
    ``governed`` is requested, so ``legacy`` and ``shadow`` never depend on it.
    """
    requested = requested_decision_source(env)
    if requested != GOVERNED:
        return DecisionSourceConfig(source=requested, requested=requested)
    strict = is_strict(env)
    problem = ""
    section: Optional[Mapping[str, Any]] = None
    preset = digest = ""
    try:
        if policy is None:
            from market_agent.security.policy import active_policy

            policy = active_policy(env)
        preset = str(getattr(policy, "preset", "") or "")
        digest = str(getattr(policy, "hash", "") or "")
        section = policy_convergence_section(policy)
    except Exception as exc:  # the policy itself refused to load
        problem = f"the security policy did not load ({type(exc).__name__}: {exc})"
    fraction: Optional[float] = None
    if not problem:
        if section is None:
            problem = f"policy preset {preset or '?'} has no convergence section"
        elif str(section.get("decision_source", "") or "") != GOVERNED:
            problem = f"policy preset {preset} convergence.decision_source is not 'governed'"
        else:
            fraction = _canary_fraction(section)
            if fraction is None:
                problem = f"policy preset {preset} convergence.canary_fraction must be in (0, 1]"
    if not problem and not harness_host_factory_configured(env):
        problem = (f"{HARNESS_HOST_FACTORY_ENV} is not set; governed intents must run through the Harness "
                   "(kernel, confidence gate, signed receipt)")
    if not problem:
        return DecisionSourceConfig(
            source=GOVERNED, canary_fraction=fraction, requested=requested,
            policy_preset=preset, policy_hash=digest,
        )
    message = (
        f"{DECISION_SOURCE_ENV}=governed refused: {problem}. The governed workflow may trade only under a "
        "person-approved policy release whose convergence section sets decision_source: governed and a "
        "canary_fraction in (0, 1]."
    )
    if strict:
        raise ConvergenceConfigError(message)
    _logger.warning("%s Falling back to shadow (relaxed mode).", message)
    return DecisionSourceConfig(
        source=SHADOW, requested=requested, policy_preset=preset, policy_hash=digest,
        note=f"governed refused in relaxed mode: {problem}",
    )


def _env_float(env: Mapping[str, str], name: str, default: float, minimum: float = 0.0) -> float:
    try:
        value = float(str(env.get(name, "") or default))
    except ValueError:
        return default
    if not math.isfinite(value):
        return default
    return max(minimum, value)


def _env_int(env: Mapping[str, str], name: str, default: int, minimum: int = 0) -> int:
    try:
        return max(minimum, int(str(env.get(name, "") or default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class ShadowSettings:
    """Bounds of the shadow worker: queue, budget, timeouts and storage."""

    queue_size: int = 16
    run_timeout_seconds: float = 300.0
    daily_budget_usd: float = 5.0
    max_runs_per_hour: int = 30
    runner_failure_threshold: int = 3
    runner_cooldown_seconds: float = 300.0
    store_path: str = "runtime/convergence/shadow.sqlite3"
    outcome_interval_seconds: float = 300.0
    workers: int = 1

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "ShadowSettings":
        source = os.environ if env is None else env
        return cls(
            queue_size=_env_int(source, "SHADOW_QUEUE_SIZE", 16, 1),
            run_timeout_seconds=_env_float(source, "SHADOW_RUN_TIMEOUT_SECONDS", 300.0, 1.0),
            daily_budget_usd=_env_float(source, "SHADOW_DAILY_BUDGET_USD", 5.0),
            max_runs_per_hour=_env_int(source, "SHADOW_MAX_RUNS_PER_HOUR", 30),
            runner_failure_threshold=_env_int(source, "SHADOW_RUNNER_FAILURE_THRESHOLD", 3, 1),
            runner_cooldown_seconds=_env_float(source, "SHADOW_RUNNER_COOLDOWN_SECONDS", 300.0),
            store_path=str(source.get("SHADOW_STORE_PATH", "") or "runtime/convergence/shadow.sqlite3"),
            outcome_interval_seconds=_env_float(source, "SHADOW_OUTCOME_INTERVAL_SECONDS", 300.0, 1.0),
            workers=_env_int(source, "SHADOW_WORKERS", 1, 1),
        )
