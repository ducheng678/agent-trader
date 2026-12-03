"""The versioned model policy, ``config/model_policy.json`` (AGT-10).

One file holds every model ID the system calls, its per-token prices with
``price_as_of`` and source, whether the entry was verified against the
provider's documentation, and the effort setting the provider adapter sends.
Routing (:mod:`market_agent.workflow_model_routing`), cost accounting
(:mod:`market_agent.openai_usage`) and the live engine's model defaults read
it; nothing else hard-codes a model ID or a price.

``MODEL_POLICY_PATH`` points at another file (tests, a staging host). The
policy digest is part of the governed workflow's evaluation binding, so a
policy change needs a new evaluation report like a prompt change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_PATH = REPOSITORY_ROOT / "config" / "model_policy.json"
POLICY_PATH_ENV = "MODEL_POLICY_PATH"
SCHEMA_VERSION = "model-policy-v1"
PROVIDERS = frozenset({"openai", "anthropic"})
_PRICE_FIELDS = frozenset({"input", "cached_input", "cache_write", "cache_write_1h", "output"})
_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
# The model IDs of the security and evaluation reviewers (``security`` block).
SECURITY_MODEL_KEYS = ("judge_model", "adjudicator_model", "guardian_model")


class ModelPolicyError(RuntimeError):
    """The model policy file is missing or malformed."""


@dataclass(frozen=True, slots=True)
class ModelEntry:
    model_id: str
    provider: str
    pinned: bool
    verified: bool
    price_as_of: str
    price_source: str
    pricing: Mapping[str, Mapping[str, Decimal]]
    effort: str | None
    raw: Mapping[str, Any]

    def price(self, band: str) -> Mapping[str, Decimal]:
        if band not in self.pricing:
            raise ModelPolicyError(f"model {self.model_id} has no {band!r} price band")
        return self.pricing[band]

    @property
    def sends_effort(self) -> bool:
        """True when the adapter sends ``effort`` (a verified level, not the legacy env setting)."""

        return self.effort in _EFFORTS

    @property
    def effort_levels(self) -> frozenset[str]:
        """Effort levels a request may ask for (the policy effort plus ``effort_levels``)."""
        listed = self.raw.get("effort_levels") or ()
        levels = {level for level in listed if level in _EFFORTS}
        if self.effort in _EFFORTS:
            levels.add(str(self.effort))
        return frozenset(levels)

    def capability(self, name: str, default: bool = True) -> bool:
        """A ``capabilities`` flag of the entry (e.g. ``temperature``); absent flags take ``default``."""
        capabilities = self.raw.get("capabilities") or {}
        value = capabilities.get(name, default) if isinstance(capabilities, Mapping) else default
        return bool(value)

    @property
    def rate_limits(self) -> Mapping[str, Any]:
        """The entry's ``rate_limits`` (REL-07: configured defaults, not verified provider limits)."""
        value = self.raw.get("rate_limits") or {}
        return value if isinstance(value, Mapping) else {}

    @property
    def accepts_temperature(self) -> bool:
        """False for models that reject sampling parameters; the adapters then never send them."""
        return self.capability("temperature")


@dataclass(frozen=True, slots=True)
class ModelPolicy:
    path: Path
    digest: str
    policy_version: str
    models: Mapping[str, ModelEntry]
    workflow_tiers: Mapping[str, str]
    workflow_fallback_tiers: tuple[str, ...]
    workflow_pricing_version: str
    embedding_model: str
    live: Mapping[str, Any]
    security: Mapping[str, Any]
    web_search_price_per_1k: Decimal
    # REL-07: the top-level ``rate_limits`` block (burst fraction, default model
    # limits, fan-out caps, exchange weights). Configured defaults, unverified.
    rate_limits: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    # The same-level Claude counterpart of every OpenAI model (``claude_equivalents``)
    # and the Claude settings of each path (LLM_PROVIDER=anthropic).
    claude_equivalents: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    claude_settings: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    workflow_claude_tiers: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    workflow_claude_pricing_version: str = ""
    anthropic_web_search_price_per_1k: Decimal = Decimal("0")

    def model(self, model_id: str) -> ModelEntry:
        try:
            return self.models[model_id]
        except KeyError as error:
            raise ModelPolicyError(f"model {model_id!r} is not in the model policy") from error

    def workflow_model_id(self, tier: str) -> str:
        try:
            return self.workflow_tiers[tier]
        except KeyError as error:
            raise ModelPolicyError(f"workflow tier {tier!r} is not in the model policy") from error

    def security_model(self, name: str) -> str:
        """``security.<name>`` (``judge_model``, ``adjudicator_model``, ``guardian_model``).

        The adjudicator and guardian fall back to ``judge_model`` when the
        policy names none of their own.
        """
        value = str(self.security.get(name, "") or "")
        if not value and name != "judge_model":
            value = str(self.security.get("judge_model", "") or "")
        if not value:
            raise ModelPolicyError(f"the model policy names no security {name}")
        return value

    @property
    def live_fallback_model(self) -> str:
        return str(self.live.get("fallback_model", "") or "")

    def claude_equivalent(self, model_id: str) -> str:
        """The same-level Claude model for ``model_id`` (a Claude model maps to itself).

        Raises :class:`ModelPolicyError` for a model with no counterpart in
        ``claude_equivalents.models``.
        """
        model_id = str(model_id or "").strip()
        entry = self.models.get(model_id)
        if entry is not None and entry.provider == "anthropic":
            return model_id
        try:
            return self.claude_equivalents[model_id]
        except KeyError as error:
            raise ModelPolicyError(f"model {model_id!r} has no Claude equivalent in the model policy") from error

    @property
    def live_claude(self) -> Mapping[str, Any]:
        """``live.claude``: the live engine's Claude models (active, passive, fallback)."""
        value = self.live.get("claude") or {}
        return value if isinstance(value, Mapping) else {}

    def workflow_claude_model_id(self, tier: str) -> str:
        try:
            return self.workflow_claude_tiers[tier]
        except KeyError as error:
            raise ModelPolicyError(f"workflow tier {tier!r} has no Claude model in the model policy") from error

    @property
    def live_fallback_phases(self) -> tuple[str, ...]:
        return tuple(self.live.get("fallback_phases", ()) or ())


def _decimal(value: Any, where: str) -> Decimal:
    if not isinstance(value, str):
        raise ModelPolicyError(f"{where} must be a decimal string")
    try:
        number = Decimal(value)
    except InvalidOperation as error:
        raise ModelPolicyError(f"{where} is not a decimal") from error
    if not number.is_finite() or number < 0:
        raise ModelPolicyError(f"{where} must be a non-negative finite decimal")
    return number


_RATE_LIMIT_FIELDS = frozenset({"requests_per_minute", "tokens_per_minute", "max_concurrent"})


def _check_rate_limits(value: Any, where: str) -> None:
    """A ``rate_limits`` object: positive numbers for the limit fields it sets (REL-07)."""
    if value is None:
        return
    if not isinstance(value, dict):
        raise ModelPolicyError(f"{where} must be an object")
    for name in _RATE_LIMIT_FIELDS & set(value):
        number = value[name]
        if isinstance(number, bool) or not isinstance(number, (int, float)) or not number > 0:
            raise ModelPolicyError(f"{where}.{name} must be a positive number")
    wait = value.get("max_wait_seconds", 0)
    if isinstance(wait, bool) or not isinstance(wait, (int, float)) or wait < 0:
        raise ModelPolicyError(f"{where}.max_wait_seconds must be a non-negative number")


def parse_policy(content: Mapping[str, Any], *, path: Path, digest: str) -> ModelPolicy:
    if content.get("schema_version") != SCHEMA_VERSION:
        raise ModelPolicyError("model policy schema is not supported")
    raw_models = content.get("models")
    if not isinstance(raw_models, dict) or not raw_models:
        raise ModelPolicyError("model policy lists no models")
    models: dict[str, ModelEntry] = {}
    for model_id, entry in raw_models.items():
        if not isinstance(entry, dict):
            raise ModelPolicyError(f"model {model_id} entry must be an object")
        provider = entry.get("provider")
        if provider not in PROVIDERS:
            raise ModelPolicyError(f"model {model_id} names an unknown provider")
        for name in ("pinned", "verified"):
            if type(entry.get(name)) is not bool:
                raise ModelPolicyError(f"model {model_id} needs a boolean {name}")
        for name in ("price_as_of", "price_source"):
            if not isinstance(entry.get(name), str) or not entry[name].strip():
                raise ModelPolicyError(f"model {model_id} needs {name}")
        if not entry["verified"] and not str(entry.get("verification_note", "")).strip():
            raise ModelPolicyError(f"unverified model {model_id} needs a verification_note")
        bands = entry.get("pricing_usd_per_1m")
        if not isinstance(bands, dict) or not bands:
            raise ModelPolicyError(f"model {model_id} has no prices")
        pricing: dict[str, Mapping[str, Decimal]] = {}
        for band, prices in bands.items():
            if not isinstance(prices, dict) or not prices or not set(prices) <= _PRICE_FIELDS:
                raise ModelPolicyError(f"model {model_id} band {band} prices are malformed")
            pricing[band] = MappingProxyType({
                name: _decimal(value, f"{model_id}.{band}.{name}") for name, value in prices.items()})
        effort = entry.get("effort")
        if effort is not None and effort != "env" and effort not in _EFFORTS:
            raise ModelPolicyError(f"model {model_id} effort is invalid")
        _check_rate_limits(entry.get("rate_limits"), f"model {model_id} rate_limits")
        capabilities = entry.get("capabilities", {})
        if not isinstance(capabilities, dict) or any(type(value) is not bool for value in capabilities.values()):
            raise ModelPolicyError(f"model {model_id} capabilities must be boolean flags")
        models[model_id] = ModelEntry(
            model_id=model_id, provider=provider, pinned=entry["pinned"], verified=entry["verified"],
            price_as_of=entry["price_as_of"], price_source=entry["price_source"],
            pricing=MappingProxyType(pricing), effort=effort, raw=MappingProxyType(dict(entry)))
    workflow = content.get("workflow") or {}
    tiers = workflow.get("tiers")
    if not isinstance(tiers, dict) or set(tiers) != {"sol", "terra", "luna"}:
        raise ModelPolicyError("model policy must map the sol, terra and luna workflow tiers")
    for tier, model_id in tiers.items():
        if model_id not in models:
            raise ModelPolicyError(f"workflow tier {tier} names an unknown model")
        if set(models[model_id].pricing) != {"short", "long"}:
            raise ModelPolicyError(f"workflow tier model {model_id} needs short and long price bands")
    fallback_tiers = tuple(workflow.get("fallback_tiers") or ())
    if not set(fallback_tiers) <= set(tiers):
        raise ModelPolicyError("workflow fallback tiers must be workflow tiers")
    live = content.get("live") or {}
    for name in ("active_model", "passive_model", "fallback_model"):
        if live.get(name) and live[name] not in models:
            raise ModelPolicyError(f"live {name} is not in the model policy")
    security = content.get("security") or {}
    for name in SECURITY_MODEL_KEYS:
        if security.get(name) and security[name] not in models:
            raise ModelPolicyError(f"security {name} is not in the model policy")
    rate_limits = content.get("rate_limits") or {}
    if not isinstance(rate_limits, dict):
        raise ModelPolicyError("model policy rate_limits must be an object")
    _check_rate_limits(rate_limits.get("default_model"), "rate_limits.default_model")
    embedding = workflow.get("embedding_model")
    if embedding not in models:
        raise ModelPolicyError("workflow embedding model is not in the model policy")
    tool = ((content.get("tools") or {}).get("openai_web_search") or {})
    anthropic_tool = ((content.get("tools") or {}).get("anthropic_web_search") or {})
    equivalents, claude_settings = _claude_equivalents(content.get("claude_equivalents"), models)
    claude_tiers = _claude_tiers(workflow, models)
    live_claude = live.get("claude")
    if live_claude is not None:
        if not isinstance(live_claude, dict):
            raise ModelPolicyError("live.claude must be an object")
        for name in ("active_model", "passive_model", "fallback_model"):
            value = live_claude.get(name)
            if value and (value not in models or models[value].provider != "anthropic"):
                raise ModelPolicyError(f"live.claude {name} must be an Anthropic model in the model policy")
            if value and live.get(name) and equivalents.get(str(live[name])) not in (None, value):
                raise ModelPolicyError(f"live.claude {name} is not the Claude equivalent of live {name}")
    for tier, model_id in claude_tiers.items():
        if equivalents.get(str(tiers.get(tier, ""))) not in (None, model_id):
            raise ModelPolicyError(f"workflow.claude_tiers {tier} is not the Claude equivalent of its tier model")
    return ModelPolicy(
        path=path, digest=digest, policy_version=str(content.get("policy_version", "")),
        models=MappingProxyType(models), workflow_tiers=MappingProxyType(dict(tiers)),
        workflow_fallback_tiers=fallback_tiers,
        workflow_pricing_version=str(workflow.get("pricing_version", "")),
        embedding_model=str(embedding), live=MappingProxyType(dict(live)),
        security=MappingProxyType(dict(security)),
        web_search_price_per_1k=_decimal(tool.get("price_usd_per_1k_calls", "0"), "web search price"),
        rate_limits=MappingProxyType(dict(rate_limits)),
        claude_equivalents=MappingProxyType(equivalents),
        claude_settings=MappingProxyType(claude_settings),
        workflow_claude_tiers=MappingProxyType(claude_tiers),
        workflow_claude_pricing_version=str(workflow.get("claude_pricing_version", "") or ""),
        anthropic_web_search_price_per_1k=_decimal(anthropic_tool.get("price_usd_per_1k_calls", "0"),
                                                   "anthropic web search price"),
    )


def _claude_equivalents(section: Any, models: Mapping[str, ModelEntry]) -> tuple[dict[str, str], dict[str, Any]]:
    """``claude_equivalents``: every OpenAI chat model maps to an Anthropic model of the policy.

    Absent section: no mapping (LLM_PROVIDER=anthropic then fails at startup).
    """
    if section is None:
        return {}, {}
    if not isinstance(section, dict):
        raise ModelPolicyError("claude_equivalents must be an object")
    mapping = section.get("models")
    if not isinstance(mapping, dict) or not mapping:
        raise ModelPolicyError("claude_equivalents.models must map OpenAI models to Claude models")
    for source, target in mapping.items():
        if source not in models or models[source].provider != "openai":
            raise ModelPolicyError(f"claude_equivalents source {source} is not an OpenAI model of the policy")
        if not isinstance(target, str) or target not in models or models[target].provider != "anthropic":
            raise ModelPolicyError(f"claude_equivalents target for {source} is not an Anthropic model of the policy")
    # Embedding models have no Claude counterpart (Anthropic has no embeddings
    # endpoint): ``claude_equivalents.embeddings`` names the local fallback.
    unmapped = sorted(model_id for model_id, entry in models.items()
                      if entry.provider == "openai" and model_id not in mapping
                      and not model_id.startswith("text-embedding"))
    if unmapped:
        raise ModelPolicyError(f"claude_equivalents has no Claude model for {', '.join(unmapped)}")
    effort_map = section.get("effort_map", {})
    if not isinstance(effort_map, dict) or any(value not in _EFFORTS for value in effort_map.values()):
        raise ModelPolicyError("claude_equivalents.effort_map values must be Claude effort levels")
    max_tokens = section.get("max_tokens", 16000)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= 128000:
        raise ModelPolicyError("claude_equivalents.max_tokens must be an integer between 1 and 128000")
    web_search = section.get("web_search", {})
    if not isinstance(web_search, dict):
        raise ModelPolicyError("claude_equivalents.web_search must be an object")
    max_uses = web_search.get("max_uses", 5)
    if isinstance(max_uses, bool) or not isinstance(max_uses, int) or not 1 <= max_uses <= 50:
        raise ModelPolicyError("claude_equivalents.web_search.max_uses must be an integer between 1 and 50")
    tool_type = web_search.get("tool_type", "web_search_20260209")
    if not isinstance(tool_type, str) or not tool_type.startswith("web_search_"):
        raise ModelPolicyError("claude_equivalents.web_search.tool_type must name a web_search tool version")
    settings = {key: value for key, value in section.items() if key != "models"}
    return dict(mapping), settings


def _claude_tiers(workflow: Mapping[str, Any], models: Mapping[str, ModelEntry]) -> dict[str, str]:
    tiers = workflow.get("claude_tiers")
    if tiers is None:
        return {}
    if not isinstance(tiers, dict) or set(tiers) != {"sol", "terra", "luna"}:
        raise ModelPolicyError("workflow.claude_tiers must map the sol, terra and luna tiers")
    for tier, model_id in tiers.items():
        if model_id not in models or models[model_id].provider != "anthropic":
            raise ModelPolicyError(f"workflow.claude_tiers {tier} is not an Anthropic model of the policy")
    if not str(workflow.get("claude_pricing_version", "") or "").strip():
        raise ModelPolicyError("workflow.claude_tiers needs a claude_pricing_version")
    return dict(tiers)


def load_model_policy(path: Path | str | None = None) -> ModelPolicy:
    chosen = Path(path) if path is not None else Path(os.getenv("MODEL_POLICY_PATH", "") or DEFAULT_POLICY_PATH)
    try:
        data = chosen.read_bytes()
        content = json.loads(data.decode("utf-8"))
    except (OSError, ValueError) as error:
        raise ModelPolicyError(f"model policy {chosen} cannot be read") from error
    if not isinstance(content, dict):
        raise ModelPolicyError("model policy must be a JSON object")
    return parse_policy(content, path=chosen, digest=sha256(data).hexdigest())


@lru_cache(maxsize=4)
def _cached(path: str) -> ModelPolicy:
    return load_model_policy(path)


def model_policy() -> ModelPolicy:
    """The process-wide policy (cached per path)."""

    return _cached(os.getenv("MODEL_POLICY_PATH", "") or str(DEFAULT_POLICY_PATH))
