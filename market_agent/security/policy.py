"""Security and risk policy as versioned configuration (blueprint SEC-13).

The policy lives in ``security/policy/``: ``base.yaml`` plus one preset per
environment (``dev``, ``testnet``, ``shadow``, ``live``) that ``extends`` it.
A process selects its preset with ``SECURITY_POLICY_PRESET`` (default
``dev``). Loading a preset:

1. merges the ``extends`` chain (mappings merge key by key; lists and scalars
   replace),
2. records the SHA-256 of the source-trust tier file in the merged data,
3. validates the result against ``schema.json``,
4. computes a canonical hash over ``{"preset": name, "policy": data}``,
5. for the ``live`` preset, refuses unless that hash is listed in
   ``releases.json`` (an approved release with author and reason).

Rules enforced here rather than by convention:

* only the ``dev`` preset may set ``risk.allow_env_overrides``; the
  ``RISK_*`` and ``MAX_PLANNED_LOSS_RATIO`` variables are honoured (with a
  warning) only there and refused in every other preset;
* live trading (``ENABLE_LIVE_TRADING=true``) needs an explicit non-dev
  preset.

Everything fails closed: an unreadable file, a schema error or an unknown
preset raises :class:`PolicyError`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

_logger = logging.getLogger("market_agent.security.policy")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_DIR = REPO_ROOT / "security" / "policy"
PRESET_ENV = "SECURITY_POLICY_PRESET"
DEFAULT_PRESET = "dev"
PRESETS: Tuple[str, ...] = ("dev", "testnet", "shadow", "live")
ENV_OVERRIDE_PRESETS = frozenset({"dev"})
RELEASE_REQUIRED_PRESETS = frozenset({"live"})
SCHEMA_FILE = "schema.json"
RELEASES_FILE = "releases.json"
_MAX_EXTENDS_DEPTH = 8

# Risk fields that an environment variable may override in the dev preset.
# The first name is canonical; later names are legacy aliases.
RISK_ENV_OVERRIDES: Mapping[str, Tuple[str, ...]] = MappingProxyType(
    {
        "max_leverage": ("RISK_MAX_LEVERAGE",),
        "max_position_notional_to_equity": ("RISK_MAX_POSITION_NOTIONAL_TO_EQUITY",),
        "max_order_notional_usd": ("RISK_MAX_ORDER_NOTIONAL_USD",),
        "max_position_notional_usd": ("RISK_MAX_POSITION_NOTIONAL_USD",),
        "daily_loss_limit_ratio": ("RISK_DAILY_LOSS_LIMIT_RATIO",),
        "max_drawdown_ratio": ("RISK_MAX_DRAWDOWN_RATIO",),
        "max_risk_orders_per_minute": ("RISK_MAX_RISK_ORDERS_PER_MINUTE",),
        "symbol_allowlist": ("RISK_SYMBOL_ALLOWLIST",),
        "max_planned_loss_ratio": ("MAX_PLANNED_LOSS_RATIO", "MAX_PLANNED_LOSS_FRACTION"),
    }
)
_INT_RISK_FIELDS = frozenset({"max_leverage", "max_risk_orders_per_minute"})
_TRUE = {"1", "true", "yes", "on"}
# ENABLE_LIVE_TRADING=true with the dev preset is refused. Only the legacy test
# suite turns this off (its mocked "live" executors need dev-only overrides);
# no environment variable or file can.
LIVE_TRADING_REQUIRES_NON_DEV_PRESET = True


class PolicyError(RuntimeError):
    """The policy cannot be loaded or is not allowed in this context."""


# --------------------------------------------------------------------------- files


def _read_yaml(path: Path) -> Dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise PolicyError(f"policy file {path} does not exist") from exc
    except OSError as exc:
        raise PolicyError(f"policy file {path} is unreadable: {exc}") from exc
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise PolicyError(f"policy file {path} is not valid YAML: {exc}") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise PolicyError(f"policy file {path} must hold a mapping")
    return data


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PolicyError(f"{path} does not exist") from exc
    except (OSError, ValueError) as exc:
        raise PolicyError(f"{path} is unreadable or not JSON: {exc}") from exc


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Mappings merge key by key; lists and scalars in ``override`` replace."""
    merged: Dict[str, Any] = {key: _copy(value) for key, value in base.items()}
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = _copy(value)
    return merged


def _copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy(item) for item in value]
    return value


def resolve_preset(preset: str, policy_dir: Path) -> Dict[str, Any]:
    """The merged mapping of ``preset`` and every file it extends (no hash, no validation)."""
    chain: List[Dict[str, Any]] = []
    seen: List[str] = []
    name: Optional[str] = preset
    while name:
        if name in seen:
            raise PolicyError(f"policy extends cycle: {' -> '.join([*seen, name])}")
        if len(seen) >= _MAX_EXTENDS_DEPTH:
            raise PolicyError("policy extends chain is too deep")
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", name):
            raise PolicyError(f"invalid policy file name {name!r}")
        seen.append(name)
        data = _read_yaml(policy_dir / f"{name}.yaml")
        parent = data.pop("extends", None)
        if parent is not None and not isinstance(parent, str):
            raise PolicyError(f"{name}.yaml: extends must be a file name")
        chain.append(data)
        name = parent
    merged: Dict[str, Any] = {}
    for layer in reversed(chain):
        merged = deep_merge(merged, layer)
    return merged


# --------------------------------------------------------------------------- schema


_TYPES: Mapping[str, Tuple[type, ...]] = {
    "object": (dict,),
    "array": (list,),
    "string": (str,),
    "boolean": (bool,),
    "integer": (int,),
    "number": (int, float),
}


def _type_ok(value: Any, expected: str) -> bool:
    if expected in {"integer", "number"} and isinstance(value, bool):
        return False
    if expected == "number" and isinstance(value, float) and not math.isfinite(value):
        return False
    return isinstance(value, _TYPES.get(expected, (object,)))


def validate(data: Any, schema: Mapping[str, Any], path: str = "$") -> List[str]:
    """Validate ``data`` against the JSON-schema subset ``schema.json`` uses.

    Supported keywords: type, enum, properties, required, additionalProperties
    (bool or schema), items, minItems, uniqueItems, minimum, maximum, pattern.
    Keywords starting with ``x-`` are annotations for the policy diff.
    """
    problems: List[str] = []
    expected = schema.get("type")
    if isinstance(expected, str) and not _type_ok(data, expected):
        return [f"{path}: expected {expected}, got {type(data).__name__}"]
    if "enum" in schema and data not in schema["enum"]:
        problems.append(f"{path}: {data!r} is not one of {schema['enum']}")
    if isinstance(data, dict):
        properties = schema.get("properties", {})
        for name in schema.get("required", []):
            if name not in data:
                problems.append(f"{path}: missing required key {name!r}")
        additional = schema.get("additionalProperties", True)
        for key, value in data.items():
            if key in properties:
                problems.extend(validate(value, properties[key], f"{path}.{key}"))
            elif additional is False:
                problems.append(f"{path}: unknown key {key!r}")
            elif isinstance(additional, Mapping):
                problems.extend(validate(value, additional, f"{path}.{key}"))
    if isinstance(data, list):
        if len(data) < int(schema.get("minItems", 0)):
            problems.append(f"{path}: needs at least {schema['minItems']} item(s)")
        if schema.get("uniqueItems"):
            rendered = [json.dumps(item, sort_keys=True) for item in data]
            if len(set(rendered)) != len(rendered):
                problems.append(f"{path}: items must be unique")
        items = schema.get("items")
        if isinstance(items, Mapping):
            for index, item in enumerate(data):
                problems.extend(validate(item, items, f"{path}[{index}]"))
    if isinstance(data, (int, float)) and not isinstance(data, bool):
        if "minimum" in schema and data < schema["minimum"]:
            problems.append(f"{path}: {data} is below the minimum {schema['minimum']}")
        if "maximum" in schema and data > schema["maximum"]:
            problems.append(f"{path}: {data} is above the maximum {schema['maximum']}")
    if isinstance(data, str) and "pattern" in schema and not re.search(schema["pattern"], data):
        problems.append(f"{path}: {data!r} does not match {schema['pattern']}")
    return problems


def load_schema(policy_dir: Optional[Path] = None) -> Dict[str, Any]:
    schema = _read_json(Path(policy_dir or DEFAULT_POLICY_DIR) / SCHEMA_FILE)
    if not isinstance(schema, dict):
        raise PolicyError("schema.json must hold an object")
    return schema


# --------------------------------------------------------------------------- hashing


def _normalize(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(item) for item in value]
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def canonical_json(value: Any) -> str:
    """Key-sorted, whitespace-free JSON; integral floats are written as ints (3.0 == 3)."""
    return json.dumps(_normalize(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def policy_hash(preset: str, data: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json({"preset": preset, "policy": data}).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- releases


def load_releases(policy_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    data = _read_json(Path(policy_dir or DEFAULT_POLICY_DIR) / RELEASES_FILE)
    releases = data.get("releases") if isinstance(data, dict) else None
    if not isinstance(releases, list):
        raise PolicyError("releases.json must hold {\"releases\": [...]}")
    return [item for item in releases if isinstance(item, dict)]


def release_problems(releases: Sequence[Mapping[str, Any]]) -> List[str]:
    """Every release needs a preset, a 64-hex hash, an author, a reason and a date."""
    problems: List[str] = []
    for index, item in enumerate(releases):
        for key in ("preset", "hash", "author", "reason", "approved_at"):
            if not str(item.get(key, "") or "").strip():
                problems.append(f"releases[{index}]: missing {key}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(item.get("hash", ""))):
            problems.append(f"releases[{index}]: hash must be 64 lowercase hex characters")
        if item.get("preset") not in PRESETS:
            problems.append(f"releases[{index}]: unknown preset {item.get('preset')!r}")
    return problems


def is_released(preset: str, digest: str, policy_dir: Optional[Path] = None) -> bool:
    return any(
        item.get("preset") == preset and item.get("hash") == digest
        for item in load_releases(policy_dir)
    )


# --------------------------------------------------------------------------- policy object


@dataclass(frozen=True)
class SecurityPolicy:
    preset: str
    hash: str
    data: Mapping[str, Any]
    released: bool

    def section(self, name: str) -> Mapping[str, Any]:
        value = self.data.get(name)
        if not isinstance(value, Mapping):
            raise PolicyError(f"policy has no section {name!r}")
        return value

    @property
    def short_hash(self) -> str:
        return self.hash[:12]

    def info(self) -> Dict[str, str]:
        """What every decision record carries: ``{"preset": ..., "hash": ...}``."""
        return {"preset": self.preset, "hash": self.hash}


def _freeze(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def build_policy_data(preset: str, policy_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Merged, trust-file-hashed and validated data of ``preset`` (no release check)."""
    directory = Path(policy_dir or DEFAULT_POLICY_DIR)
    if preset not in PRESETS:
        raise PolicyError(f"unknown policy preset {preset!r}; expected one of {', '.join(PRESETS)}")
    data = resolve_preset(preset, directory)
    trust = data.get("source_trust")
    if isinstance(trust, dict) and isinstance(trust.get("tiers_path"), str):
        tiers_path = directory.parent.parent / trust["tiers_path"]
        try:
            trust["tiers_sha256"] = hashlib.sha256(tiers_path.read_bytes()).hexdigest()
        except OSError as exc:
            raise PolicyError(f"source trust tiers file {trust['tiers_path']} is unreadable: {exc}") from exc
    problems = validate(data, load_schema(directory))
    if problems:
        raise PolicyError(f"policy preset {preset!r} is invalid: " + "; ".join(problems[:10]))
    if data["risk"]["allow_env_overrides"] and preset not in ENV_OVERRIDE_PRESETS:
        raise PolicyError(f"policy preset {preset!r} may not set risk.allow_env_overrides (dev only)")
    return data


def load_policy(
    preset: str,
    *,
    policy_dir: Optional[Path] = None,
    require_release: Optional[bool] = None,
) -> SecurityPolicy:
    directory = Path(policy_dir or DEFAULT_POLICY_DIR)
    data = build_policy_data(preset, directory)
    digest = policy_hash(preset, data)
    needs_release = preset in RELEASE_REQUIRED_PRESETS if require_release is None else require_release
    try:
        released = is_released(preset, digest, directory)
    except PolicyError:
        if needs_release:
            raise
        released = False
    if needs_release and not released:
        raise PolicyError(
            f"policy preset {preset!r} hash {digest} is not an approved release in "
            f"{directory / RELEASES_FILE}; refusing to start"
        )
    return SecurityPolicy(preset=preset, hash=digest, data=_freeze(data), released=released)


# --------------------------------------------------------------------------- environment


def _env(env: Optional[Mapping[str, str]]) -> Mapping[str, str]:
    return os.environ if env is None else env


def live_trading_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    return str(_env(env).get("ENABLE_LIVE_TRADING", "") or "").strip().lower() in _TRUE


def preset_from_env(env: Optional[Mapping[str, str]] = None) -> str:
    source = os.environ if env is None else env
    raw = str(source.get("SECURITY_POLICY_PRESET", "") or "").strip().lower()
    preset = raw or DEFAULT_PRESET
    if preset not in PRESETS:
        raise PolicyError(f"{PRESET_ENV}={raw!r} is not one of {', '.join(PRESETS)}")
    if preset == "dev" and LIVE_TRADING_REQUIRES_NON_DEV_PRESET and live_trading_enabled(source):
        raise PolicyError(
            f"ENABLE_LIVE_TRADING=true requires an explicit non-dev policy preset: set {PRESET_ENV} "
            "to testnet, shadow or live"
        )
    return preset


_cache_lock = threading.Lock()
_cache: Dict[Tuple[str, str, Tuple[Tuple[str, int], ...]], SecurityPolicy] = {}


def _fingerprint(directory: Path) -> Tuple[Tuple[str, int], ...]:
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return ()
    stamps = []
    for path in entries:
        try:
            stamps.append((path.name, path.stat().st_mtime_ns))
        except OSError:
            continue
    return tuple(stamps)


def active_policy(env: Optional[Mapping[str, str]] = None, *, policy_dir: Optional[Path] = None) -> SecurityPolicy:
    """The policy of the preset this process runs with (cached until a policy file changes)."""
    preset = preset_from_env(env)
    directory = Path(policy_dir or DEFAULT_POLICY_DIR)
    key = (preset, str(directory), _fingerprint(directory))
    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached
    policy = load_policy(preset, policy_dir=directory)
    with _cache_lock:
        _cache.clear()
        _cache[key] = policy
    return policy


def env_overrides_present(env: Optional[Mapping[str, str]] = None) -> Dict[str, Tuple[str, str]]:
    """``{risk_field: (env_name, raw_value)}`` for every override that is set and non-empty."""
    source = _env(env)
    present: Dict[str, Tuple[str, str]] = {}
    for field_name, names in RISK_ENV_OVERRIDES.items():
        for name in names:
            raw = str(source.get(name, "") or "").strip()
            if raw:
                present[field_name] = (name, raw)
                break
    return present


def _parse_override(field_name: str, name: str, raw: str) -> Any:
    if field_name == "symbol_allowlist":
        return sorted({item.strip().upper() for item in raw.split(",") if item.strip()})
    if field_name in _INT_RISK_FIELDS:
        value_int = int(raw)
        if value_int < 0:
            raise ValueError(f"{name} must be a non-negative integer")
        return value_int
    value = float(raw)
    if value != value or value < 0.0:
        raise ValueError(f"{name} must be a non-negative number")
    return value


_warned: set[Tuple[str, str, str]] = set()


def risk_settings(
    env: Optional[Mapping[str, str]] = None, *, policy_dir: Optional[Path] = None
) -> Tuple[SecurityPolicy, Dict[str, Any]]:
    """The active policy and its ``risk`` section with any allowed environment overrides applied.

    Raises :class:`PolicyError` when an override is set in a preset that does
    not allow them, and ``ValueError`` when an allowed override is malformed.
    """
    policy = active_policy(env, policy_dir=policy_dir)
    values: Dict[str, Any] = {key: (list(value) if isinstance(value, tuple) else value) for key, value in policy.section("risk").items()}
    present = env_overrides_present(env)
    if not present:
        return policy, values
    if not values.get("allow_env_overrides"):
        names = ", ".join(sorted(name for name, _ in present.values()))
        raise PolicyError(
            f"policy preset {policy.preset!r} refuses environment overrides of risk limits ({names}); "
            f"remove them and change security/policy/{policy.preset}.yaml by pull request instead"
        )
    for field_name, (name, raw) in present.items():
        values[field_name] = _parse_override(field_name, name, raw)
        marker = (policy.preset, name, raw)
        if marker not in _warned:
            _warned.add(marker)
            _logger.warning(
                "risk limit %s overridden by %s=%s (allowed only in the %s preset)", field_name, name, raw, policy.preset
            )
    return policy, values


def policy_info(env: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """``{"preset", "hash"}`` of the active policy, for records and metrics."""
    return active_policy(env).info()
