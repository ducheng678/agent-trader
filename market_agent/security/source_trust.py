"""Ingest Sentinel stage 6: source trust tiers and corroboration.

The tiers live in the tier file the active security policy names
(``source_trust.tiers_path``, ``security/policy/source-trust.yaml``), which
the policy hash covers. ``SECURITY_SOURCE_TRUST_PATH`` overrides it only in
relaxed mode (explicit dev/test environment, live trading off). A trade-triggering event from
a low-trust source needs a second, independent source reporting the same
development within a window; otherwise it is downgraded to context-only (it
may inform a decision, never trigger one).

Independence: the corroborating event must come from a different source
owner (the part of the source name before ``:``, so ``telegram:@a`` and
``telegram:@b`` are one owner) and have at least the configured tier
(``medium`` by default), so a ring of low-trust accounts repeating a claim
cannot corroborate itself. "The same development" is a word-overlap test on
title and summary.

An unreadable or malformed policy file raises :class:`SourceTrustError`; the
sentinel then fails closed (every item is blocked).
"""

from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

from market_agent.security import policy as security_policy
from market_agent.security.environment import is_strict

TIERS = ("low", "medium", "high")
_TIER_RANK = {name: index for index, name in enumerate(TIERS)}
DEFAULT_POLICY_PATH = Path(__file__).resolve().parents[2] / security_policy.DEFAULT_TIERS_PATH
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9.%$-]*")
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "at", "by", "with", "from", "as",
    "is", "are", "was", "were", "be", "been", "it", "its", "that", "this", "after", "before", "over",
    "says", "said", "report", "reports", "reported", "hearing", "confirmed", "breaking", "update",
    "sources", "source", "multiple", "confirm", "new", "will", "has", "have", "not", "but", "than",
}


class SourceTrustError(RuntimeError):
    pass


@dataclass(frozen=True)
class CorroborationPolicy:
    enforce: bool = True
    window_seconds: float = 1800.0
    min_corroborator_tier: str = "medium"
    min_shared_terms: int = 3
    min_overlap: float = 0.3


@dataclass(frozen=True)
class CorroborationResult:
    tier: str
    required: bool
    corroborated: bool
    trigger_eligible: bool
    corroborating_sources: Tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class SourceTrustPolicy:
    version: str
    default_tier: str
    rules: Tuple[Tuple[str, Tuple[str, ...]], ...]
    corroboration: CorroborationPolicy = field(default_factory=CorroborationPolicy)

    def tier(self, source: object) -> str:
        name = str(source or "").strip().lower()
        if not name:
            return self.default_tier
        for tier, patterns in self.rules:
            for pattern in patterns:
                if name == pattern or fnmatch.fnmatchcase(name, pattern):
                    return tier
        return self.default_tier

    def at_least(self, source: object, tier: str) -> bool:
        return _TIER_RANK[self.tier(source)] >= _TIER_RANK.get(tier, len(TIERS))

    def evaluate_trigger(
        self,
        event: Mapping[str, Any],
        candidates: Iterable[Mapping[str, Any]] = (),
        *,
        now: Optional[datetime] = None,
    ) -> CorroborationResult:
        """Whether ``event`` may trigger a trade, given other recent events as candidates."""
        source = str(event.get("source", "") or "")
        tier = self.tier(source)
        if tier != "low":
            return CorroborationResult(tier=tier, required=False, corroborated=False, trigger_eligible=True)
        policy = self.corroboration
        if not policy.enforce:
            return CorroborationResult(tier=tier, required=True, corroborated=False, trigger_eligible=True,
                                       reason="corroboration not enforced by policy")
        owner = source_owner(source)
        event_time = event_datetime(event) or now or datetime.now(timezone.utc)
        terms = content_terms(event)
        found: List[str] = []
        for other in candidates:
            if not isinstance(other, Mapping) or other is event:
                continue
            other_source = str(other.get("source", "") or "")
            if not other_source or source_owner(other_source) == owner:
                continue
            if not self.at_least(other_source, policy.min_corroborator_tier):
                continue
            other_time = event_datetime(other)
            if other_time is None or abs((other_time - event_time).total_seconds()) > policy.window_seconds:
                continue
            if _same_development(terms, content_terms(other), policy):
                found.append(other_source)
        if found:
            return CorroborationResult(tier=tier, required=True, corroborated=True, trigger_eligible=True,
                                       corroborating_sources=tuple(dict.fromkeys(found)))
        return CorroborationResult(
            tier=tier, required=True, corroborated=False, trigger_eligible=False,
            reason="low-trust source without an independent corroborating source in the window",
        )


def source_owner(source: object) -> str:
    name = str(source or "").strip().lower()
    return name.split(":", 1)[0] if ":" in name else name


def event_datetime(event: Mapping[str, Any]) -> Optional[datetime]:
    for key in ("published_at", "event_timestamp", "seen_at", "timestamp", "observed_at", "as_of", "created_at"):
        value = str(event.get(key, "") or "").strip()
        if not value:
            continue
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            continue
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    return None


def content_terms(event: Mapping[str, Any]) -> frozenset:
    text = " ".join(str(event.get(key, "") or "") for key in ("title", "summary", "text"))
    return frozenset(word for word in _WORD_RE.findall(text.lower()) if word not in _STOP and len(word) > 1)


def _same_development(left: frozenset, right: frozenset, policy: CorroborationPolicy) -> bool:
    if not left or not right:
        return False
    shared = left & right
    if len(shared) < policy.min_shared_terms:
        return False
    return len(shared) / float(min(len(left), len(right))) >= policy.min_overlap


def _parse_policy(data: Any, origin: str) -> SourceTrustPolicy:
    if not isinstance(data, Mapping):
        raise SourceTrustError(f"{origin}: top level must be a mapping")
    version = str(data.get("version", "") or "").strip()
    if not version:
        raise SourceTrustError(f"{origin}: version is required")
    default_tier = str(data.get("default_tier", "low") or "low").strip().lower()
    if default_tier not in _TIER_RANK:
        raise SourceTrustError(f"{origin}: unknown default_tier {default_tier!r}")
    tiers = data.get("tiers")
    if not isinstance(tiers, Mapping):
        raise SourceTrustError(f"{origin}: tiers must be a mapping")
    rules: List[Tuple[str, Tuple[str, ...]]] = []
    for tier in ("high", "medium", "low"):
        entries = tiers.get(tier, []) or []
        if not isinstance(entries, list) or not all(isinstance(item, str) and item.strip() for item in entries):
            raise SourceTrustError(f"{origin}: tiers.{tier} must be a list of source names")
        rules.append((tier, tuple(item.strip().lower() for item in entries)))
    unknown = set(tiers) - set(TIERS)
    if unknown:
        raise SourceTrustError(f"{origin}: unknown tiers {sorted(unknown)}")
    raw_corr = data.get("corroboration", {}) or {}
    if not isinstance(raw_corr, Mapping):
        raise SourceTrustError(f"{origin}: corroboration must be a mapping")
    try:
        corroboration = CorroborationPolicy(
            enforce=bool(raw_corr.get("enforce", True)),
            window_seconds=float(raw_corr.get("window_seconds", 1800)),
            min_corroborator_tier=str(raw_corr.get("min_corroborator_tier", "medium")).strip().lower(),
            min_shared_terms=int(raw_corr.get("min_shared_terms", 3)),
            min_overlap=float(raw_corr.get("min_overlap", 0.3)),
        )
    except (TypeError, ValueError) as exc:
        raise SourceTrustError(f"{origin}: invalid corroboration settings: {exc}") from exc
    if corroboration.min_corroborator_tier not in _TIER_RANK or corroboration.window_seconds <= 0:
        raise SourceTrustError(f"{origin}: invalid corroboration settings")
    return SourceTrustPolicy(version=version, default_tier=default_tier, rules=tuple(rules),
                             corroboration=corroboration)


def _override_path(env: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """``SECURITY_SOURCE_TRUST_PATH``, honoured only in relaxed mode (dev/test)."""
    source = os.environ if env is None else env
    configured = str(source.get("SECURITY_SOURCE_TRUST_PATH", "") or "").strip()
    if not configured or is_strict(env):
        return None
    return Path(configured).expanduser()


def policy_path(env: Optional[Mapping[str, str]] = None) -> Path:
    """The tier file in use: the one the active security policy names (and hashes)."""
    override = _override_path(env)
    if override is not None:
        return override
    try:
        return security_policy.trust_tiers_path(env)
    except security_policy.PolicyError as exc:
        raise SourceTrustError(f"source trust tiers unavailable: {exc}") from exc


def load_policy(path: Optional[Path] = None, *, env: Optional[Mapping[str, str]] = None) -> SourceTrustPolicy:
    """Tiers from ``path``, or else from the tier file named by the active security policy."""
    if path is None:
        override = _override_path(env)
        if override is None:
            try:
                data = security_policy.trust_tiers(env)
            except security_policy.PolicyError as exc:
                raise SourceTrustError(f"source trust tiers unavailable: {exc}") from exc
            return _parse_policy(data, str(DEFAULT_POLICY_PATH))
        path = override
    target = Path(path)
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SourceTrustError(f"cannot read source trust policy {target}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise SourceTrustError(f"malformed source trust policy {target}: {exc}") from exc
    return _parse_policy(data, str(target))


def policy_from_mapping(data: Mapping[str, Any]) -> SourceTrustPolicy:
    return _parse_policy(data, "<mapping>")


def tiers_summary(policy: SourceTrustPolicy) -> Dict[str, Sequence[str]]:
    return {tier: patterns for tier, patterns in policy.rules}
