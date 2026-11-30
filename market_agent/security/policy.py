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
5. refuses unless that hash is listed in ``releases.json`` (an approved
   release with author and reason) whenever the process is strict
   (:func:`market_agent.security.environment.is_strict`: production-like,
   unset/unknown environment, or live trading on) and always for ``live``.
6. in strict mode, refuses a non-dev preset whose release chain up to that
   hash holds a ``looser`` release without a ``second_approver`` other than
   its author (:func:`release_approval_problem`; blueprint 6.5). The error
   names the release entry to sign. The shipped testnet, shadow and live
   releases await that signature, so strict processes refuse to start until
   it is recorded (docs/release-process.md).

Rules enforced here rather than by convention:

* only the ``dev`` preset may set ``risk.allow_env_overrides``; the
  ``RISK_*`` and ``MAX_PLANNED_LOSS_RATIO`` variables are honoured (with a
  warning) only there and refused in every other preset;
* live trading (``ENABLE_LIVE_TRADING=true``) refuses the ``dev`` and
  ``shadow`` presets (shadow means intents are journaled, not executed);
* the ``testnet`` preset refuses ``HYPERLIQUID_NETWORK=mainnet``.

Accessors for policy-driven settings other modules read (one source of truth):
:func:`trust_tiers`, :func:`trust_tiers_path`, :func:`sentinel_thresholds`,
:func:`guardian_mode`. They fall back to code defaults only in relaxed mode;
in strict mode a policy that does not load, or lacks the section, raises
:class:`PolicyError`.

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

from market_agent.security.environment import is_strict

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
        # SAFE-01 guard checks (P7).
        "max_total_notional_usd": ("RISK_MAX_TOTAL_NOTIONAL_USD",),
        "max_total_notional_to_equity": ("RISK_MAX_TOTAL_NOTIONAL_TO_EQUITY",),
        "max_entry_deviation_from_mark": ("RISK_MAX_ENTRY_DEVIATION_FROM_MARK",),
        "max_mark_age_seconds": ("RISK_MAX_MARK_AGE_SECONDS",),
        "max_event_age_seconds": ("RISK_MAX_EVENT_AGE_SECONDS",),
        "max_planned_loss_to_equity": ("RISK_MAX_PLANNED_LOSS_TO_EQUITY",),
    }
)
_INT_RISK_FIELDS = frozenset({"max_leverage", "max_risk_orders_per_minute"})
_TRUE = {"1", "true", "yes", "on"}
# ENABLE_LIVE_TRADING=true with the dev preset is refused. Only the legacy test
# suite turns this off (its mocked "live" executors need dev-only overrides);
# no environment variable or file can. The shadow preset is refused with live
# trading unconditionally.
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


RELEASE_DIRECTIONS: Tuple[str, ...] = ("initial", "tighter", "looser", "neutral")


def release_problems(releases: Sequence[Mapping[str, Any]]) -> List[str]:
    """Every release needs a preset, a 64-hex hash, an author, a reason, a direction and a date.

    A ``second_approver``, when present, must differ from the author. A looser
    release without one is structurally valid (approval pending); the policy
    diff in CI fails on it until the second approver is recorded.

    ``approves``, when present, lists the hashes of earlier releases of the
    same preset that this release's second approver also approves (see
    :func:`release_approval_problem`); each must name such an earlier release.
    """
    problems: List[str] = []
    for index, item in enumerate(releases):
        approves = item.get("approves")
        if approves is not None:
            if not isinstance(approves, list) or not approves:
                problems.append(f"releases[{index}]: approves must be a non-empty list of earlier release hashes")
            else:
                earlier = {str(other.get("hash", "")) for other in releases[:index]
                           if other.get("preset") == item.get("preset")}
                for approved in approves:
                    if str(approved) not in earlier:
                        problems.append(f"releases[{index}]: approves {str(approved)[:12]!r}, which is not an "
                                        f"earlier release of preset {item.get('preset')!r}")
        for key in ("preset", "hash", "author", "reason", "direction", "approved_at"):
            if not str(item.get(key, "") or "").strip():
                problems.append(f"releases[{index}]: missing {key}")
        direction = str(item.get("direction", "") or "").strip()
        if direction and direction not in RELEASE_DIRECTIONS:
            problems.append(f"releases[{index}]: direction must be one of {', '.join(RELEASE_DIRECTIONS)}")
        approver = str(item.get("second_approver", "") or "").strip()
        if approver and approver == str(item.get("author", "") or "").strip():
            problems.append(f"releases[{index}]: second_approver must not be the author")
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


# --------------------------------------------------------------------------- loosening approval (runtime)

#: Strict processes refuse a preset whose release history up to the active
#: hash holds a loosening without a valid second approver (blueprint 6.5,
#: SEC-13). Only the legacy test suite may turn this off; no environment
#: variable or file can.
REQUIRE_LOOSENING_APPROVAL = True
#: The dev preset is exempt: it is refused with live trading, and it is the
#: only preset whose risk limits environment variables may override, so a
#: second approver on its releases would not bind anything.
LOOSENING_APPROVAL_EXEMPT_PRESETS = frozenset({"dev"})
_APPROVER_PLACEHOLDERS = frozenset({"", "-", "pending", "tbd", "todo", "none", "n/a", "na", "null", "unknown"})


def _person(value: Any) -> str:
    return " ".join(str(value or "").split()).lower()


#: A sign-off field that still holds this prefix is a placeholder, not a person
#: (the same prefix as market_agent.execution.risk_guard.UNSIGNED_PREFIX).
_UNSIGNED_PREFIX = "unsigned:"


def _is_placeholder(person: str) -> bool:
    return person in _APPROVER_PLACEHOLDERS or person.startswith(_UNSIGNED_PREFIX)


def _second_approver_problem(item: Mapping[str, Any]) -> Optional[str]:
    approver = _person(item.get("second_approver"))
    if _is_placeholder(approver):
        return "has no second_approver" if not approver.startswith(_UNSIGNED_PREFIX) else \
            "has no second_approver (it still holds an UNSIGNED: placeholder)"
    if approver == _person(item.get("author")):
        return "names its author as the second_approver"
    return None


def _approved_by_later_release(item: Mapping[str, Any], later: Sequence[Mapping[str, Any]]) -> bool:
    """A later release that lists ``item``'s hash in ``approves`` and is signed by a distinct second approver.

    The later release's author and second approver must both be signed
    (no placeholder), and its second approver must be neither its own author
    nor the author of the release it approves.
    """
    digest = str(item.get("hash", ""))
    for other in later:
        approves = other.get("approves")
        if not isinstance(approves, list) or digest not in {str(value) for value in approves}:
            continue
        if _second_approver_problem(other) is not None or _is_placeholder(_person(other.get("author"))):
            continue
        if _person(other.get("second_approver")) == _person(item.get("author")):
            continue
        return True
    return False


def release_approval_problem(
    preset: str, digest: str, releases: Sequence[Mapping[str, Any]], *, releases_path: str = RELEASES_FILE
) -> Optional[str]:
    """Why the active release of ``preset`` is not approved for a strict process (``None`` when it is).

    The loader only has the hashes of earlier releases, not their contents,
    so it judges the chain of declared directions: every release of
    ``preset`` up to and including the active hash that is ``looser`` must
    name a ``second_approver`` who is not the author. A release after the
    first one that claims ``initial`` is a re-baseline of unknown direction
    and is judged as looser. A ``tighter`` release on top of an unapproved
    loosening does not cure it: compared with the last approved release, the
    active policy is still looser. (CI, ``policy_diff.py diff``, also checks
    the declared direction against the leaf-by-leaf diff.)

    A loosening is also approved by a later release in the same chain (up to
    the active hash) that lists its hash in ``approves`` and is signed by a
    second approver distinct from both authors (:func:`_approved_by_later_release`).
    An ``UNSIGNED:`` placeholder is never an approver.
    """
    chain = [(index, item) for index, item in enumerate(releases) if item.get("preset") == preset]
    active = [position for position, (_, item) in enumerate(chain) if item.get("hash") == digest]
    if not active:
        return None
    considered = chain[: active[-1] + 1]
    for position, (index, item) in enumerate(considered):
        direction = str(item.get("direction", "") or "").strip()
        looser = direction == "looser" or (position > 0 and direction in {"initial", ""})
        if not looser:
            continue
        problem = _second_approver_problem(item)
        if problem is None:
            continue
        if _approved_by_later_release(item, [other for _, other in considered[position + 1:]]):
            continue
        hash_text = str(item.get("hash", ""))
        label = "loosens the policy" if direction == "looser" else f"is labelled {direction or 'without a direction'} " \
            "after the first release (judged as a loosening)"
        via = "" if item.get("hash") == digest else f", which the active release {digest[:12]} builds on,"
        return (
            f"policy preset {preset!r} is refused in strict mode: release entry releases[{index}] in {releases_path} "
            f"(preset {preset}, hash {hash_text}, author {item.get('author')!r}, approved_at "
            f"{item.get('approved_at')!r}){via} {label} and {problem}. A second person, not the author, must "
            f"review that loosening and sign it by adding \"second_approver\": \"<their name>\" to that entry "
            f"(hash {hash_text[:12]}), or sign a later release of this chain that lists it in \"approves\", "
            "in a pull request with code-owner review (docs/release-process.md); refusing to start"
        )
    return None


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
    env: Optional[Mapping[str, str]] = None,
) -> SecurityPolicy:
    """Load ``preset``. A released hash is required for ``live`` and, in strict mode, for every preset."""
    directory = Path(policy_dir or DEFAULT_POLICY_DIR)
    data = build_policy_data(preset, directory)
    digest = policy_hash(preset, data)
    if require_release is None:
        needs_release = preset in RELEASE_REQUIRED_PRESETS or is_strict(env)
    else:
        needs_release = require_release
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
    if (needs_release and released and REQUIRE_LOOSENING_APPROVAL and is_strict(env)
            and preset not in LOOSENING_APPROVAL_EXEMPT_PRESETS):
        problem = release_approval_problem(preset, digest, load_releases(directory),
                                           releases_path=str(directory / RELEASES_FILE))
        if problem:
            _logger.critical(problem)
            raise PolicyError(problem)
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
    from market_agent.security.environment import real_orders_declared

    # Real orders from an entry point other than ENABLE_LIVE_TRADING (the
    # funding bot's --execute) count as live trading here; the legacy test
    # switch below never exempts them.
    declared = real_orders_declared()
    live = live_trading_enabled(source) or bool(declared)
    trigger = f"{declared} (real orders)" if declared and not live_trading_enabled(source) else "ENABLE_LIVE_TRADING=true"
    if preset == "dev" and live and (LIVE_TRADING_REQUIRES_NON_DEV_PRESET or declared):
        raise PolicyError(
            f"{trigger} requires an executing non-dev policy preset: set {PRESET_ENV} "
            "to testnet or live"
        )
    if preset == "shadow" and live:
        raise PolicyError(
            f"{trigger} is refused with the shadow policy preset (shadow journals intents, "
            f"it does not execute them); set {PRESET_ENV}=live or turn live trading off"
        )
    network = str(source.get("HYPERLIQUID_NETWORK", "") or "").strip().lower()
    if preset == "testnet" and network == "mainnet":
        raise PolicyError(
            f"the testnet policy preset is refused with HYPERLIQUID_NETWORK=mainnet; set {PRESET_ENV}=live"
        )
    return preset


_cache_lock = threading.Lock()
_cache: Dict[Tuple[str, str, bool, Tuple[Tuple[str, int], ...]], SecurityPolicy] = {}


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
    strict = is_strict(env)
    key = (preset, str(directory), strict, _fingerprint(directory))
    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None:
        return cached
    policy = load_policy(preset, policy_dir=directory, require_release=(preset in RELEASE_REQUIRED_PRESETS or strict),
                         env=env)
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


# --------------------------------------------------------------------------- accessors
#
# Other modules read policy-driven settings only through these, so the policy
# hash covers exactly what runs. Each falls back to a code default only in
# relaxed mode (explicit dev/test environment, live trading off); in strict
# mode a policy that does not load or lacks the section raises PolicyError.

DEFAULT_TIERS_PATH = "security/policy/source-trust.yaml"
GUARDIAN_MODES: Tuple[str, ...] = ("off", "shadow", "enforce")
DEFAULT_GUARDIAN_MODE = "shadow"
GUARDIAN_MODE_ENV = "SECURITY_GUARDIAN_MODE"
DEFAULT_SENTINEL_THRESHOLDS: Mapping[str, Any] = MappingProxyType(
    {
        "mode": "off",
        "max_event_chars": 20000,
        "classifier_block_threshold": 0.90,
        "adjudicate_low": 0.50,
        "adjudicate_high": 0.90,
        "block_on_detector_error": True,
    }
)


def _section_or_default(
    name: str, env: Optional[Mapping[str, str]], policy_dir: Optional[Path]
) -> Tuple[Optional[SecurityPolicy], Optional[Mapping[str, Any]]]:
    """``(policy, section)``; the section is ``None`` only in relaxed mode when unavailable."""
    strict = is_strict(env)
    try:
        policy = active_policy(env, policy_dir=policy_dir)
    except PolicyError:
        if strict:
            raise
        _logger.warning("security policy unavailable; using code defaults for %s (relaxed mode only)", name)
        return None, None
    try:
        return policy, policy.section(name)
    except PolicyError:
        if strict:
            raise
        _logger.warning("policy has no %s section; using code defaults (relaxed mode only)", name)
        return policy, None


def _tiers_relative(section: Optional[Mapping[str, Any]]) -> str:
    return str((section or {}).get("tiers_path") or DEFAULT_TIERS_PATH)


def trust_tiers_path(env: Optional[Mapping[str, str]] = None, *, policy_dir: Optional[Path] = None) -> Path:
    """Path of the source-trust tier file the active policy names (and hashes)."""
    directory = Path(policy_dir or DEFAULT_POLICY_DIR)
    _, section = _section_or_default("source_trust", env, policy_dir)
    return directory.parent.parent / _tiers_relative(section)


def trust_tiers(env: Optional[Mapping[str, str]] = None, *, policy_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Parsed tier file of the active policy (``version``, ``default_tier``, ``corroboration``, ``tiers``).

    The file's SHA-256 must equal the ``tiers_sha256`` recorded in the loaded
    policy (strict mode raises, relaxed mode warns), so the tiers in use are
    the tiers that were hashed and released.
    """
    directory = Path(policy_dir or DEFAULT_POLICY_DIR)
    policy, section = _section_or_default("source_trust", env, policy_dir)
    relative = _tiers_relative(section)
    path = directory.parent.parent / relative
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise PolicyError(f"source trust tiers file {relative} is unreadable: {exc}") from exc
    expected = str((section or {}).get("tiers_sha256") or "")
    if policy is not None and expected and hashlib.sha256(raw).hexdigest() != expected:
        if is_strict(env):
            raise PolicyError(f"source trust tiers file {relative} changed since policy {policy.short_hash} was loaded")
        _logger.warning("source trust tiers file %s changed since the policy was loaded", relative)
    try:
        data = yaml.safe_load(raw.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise PolicyError(f"source trust tiers file {relative} is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise PolicyError(f"source trust tiers file {relative} must hold a mapping")
    return data


def sentinel_thresholds(env: Optional[Mapping[str, str]] = None, *, policy_dir: Optional[Path] = None) -> Dict[str, Any]:
    """The policy ``sentinel`` section as a dict: ``mode``, ``max_event_chars``,
    ``classifier_block_threshold``, ``adjudicate_low``, ``adjudicate_high``,
    ``block_on_detector_error``. Relaxed mode fills gaps from code defaults."""
    strict = is_strict(env)
    _, section = _section_or_default("sentinel", env, policy_dir)
    if strict:
        values = dict(section or {})
        missing = sorted(set(DEFAULT_SENTINEL_THRESHOLDS) - set(values))
        if missing:
            raise PolicyError(f"policy sentinel section lacks {', '.join(missing)}")
        return values
    return {**DEFAULT_SENTINEL_THRESHOLDS, **dict(section or {})}


def guardian_mode(env: Optional[Mapping[str, str]] = None, *, policy_dir: Optional[Path] = None) -> str:
    """Action Guardian mode for the live path: ``off``, ``shadow`` or ``enforce``.

    Strict mode: ``guardian.mode`` of the active policy; ``SECURITY_GUARDIAN_MODE``
    is ignored (with a warning when it disagrees). Relaxed mode:
    ``SECURITY_GUARDIAN_MODE`` when set, else the policy, else ``shadow``. An
    unknown value never disables review: it falls back to ``shadow`` (relaxed)
    or raises (strict).
    """
    source = _env(env)
    strict = is_strict(env)
    override = str(source.get(GUARDIAN_MODE_ENV, "") or "").strip().lower()
    if not strict and override:
        return override if override in GUARDIAN_MODES else DEFAULT_GUARDIAN_MODE
    _, section = _section_or_default("guardian", env, policy_dir)
    if section is None:
        return DEFAULT_GUARDIAN_MODE
    mode = str(section.get("mode", "") or "").strip().lower()
    if mode not in GUARDIAN_MODES:
        if strict:
            raise PolicyError(f"policy guardian.mode {mode!r} is not one of {', '.join(GUARDIAN_MODES)}")
        return DEFAULT_GUARDIAN_MODE
    if strict and override and override != mode:
        _logger.warning("%s=%s ignored in strict mode; policy guardian.mode is %s", GUARDIAN_MODE_ENV, override, mode)
    return mode
