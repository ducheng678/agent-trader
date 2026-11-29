"""Versioned prompt text that lives in ``prompts/`` instead of Python (AGT-09).

Two kinds of bundle sit next to the base release manifests:

``prompts/agents/<base_release_id>.json``
    The per-agent prompt releases (specialists, reflection, informational) of
    the governed workflow, keyed by the base release they ship with. Each entry
    is a full :class:`PromptRelease` whose digest feeds the workflow prompt pin,
    so an edit changes the attested prompt digest and needs a new evaluation
    report before it can be activated.

``prompts/live/<release_id>.json``
    The live engine's prompt templates (playbook system prompt, passive event
    judge, passive technical pricing and the phase guidance). Templates use
    ``{{name}}`` slots filled at render time. The data-only rule
    (:data:`market_agent.security.framing.DATA_ONLY_RULE`) is a security
    control and stays in code: a template must start with the
    ``{{data_only_rule}}`` slot, so no prompt release, including a rollback,
    can drop it.

Every bundle carries ``bundle_digest``, the SHA-256 of its canonical JSON
without that field. A bundle is accepted only when that digest matches and,
in strict mode (:func:`market_agent.security.environment.is_strict`), when
the file also matches ``prompts/MANIFEST.sha256``; otherwise the process
refuses to start. Outside strict mode a mismatch with the digest file is a
warning (a developer editing a prompt), but a wrong ``bundle_digest`` is
always refused.

Shared framing that is not per-agent text stays in code and is covered by
the evaluation binding's code revision: the data-only rule, the driver's
output-format and schema-repair instructions, and the numeric policy.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping

from market_agent.workflow_agent_contracts import ModelTier
from market_agent.workflow_prompt_release import PromptRelease, canonical_json

_logger = logging.getLogger(__name__)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
PROMPTS_ROOT = REPOSITORY_ROOT / "prompts"
AGENT_BUNDLE_DIRECTORY = "agents"
LIVE_BUNDLE_DIRECTORY = "live"
AGENT_BUNDLE_SCHEMA = "agent-prompts-v1"
LIVE_BUNDLE_SCHEMA = "live-prompts-v1"
DEFAULT_BASE_RELEASE_ID = "default-v1"
LIVE_RELEASE_ENV = "LIVE_PROMPT_RELEASE"

_SLOT = re.compile(r"\{\{([a-z_]+)\}\}")
_LIVE_FRAGMENTS = frozenset({
    "system", "system.trigger_guidance.passive_event_trigger", "system.trigger_guidance.default",
    "passive_event_judge", "passive_technical_pricing",
    "verify.verified", "verify.context_only", "verify.default",
})
_LIVE_SLOTS = {
    "system": {"data_only_rule", "trigger_guidance", "verify"},
    "system.trigger_guidance.passive_event_trigger": set(),
    "system.trigger_guidance.default": {"execute_now_confidence_pct"},
    "passive_event_judge": {"data_only_rule", "verify"},
    "passive_technical_pricing": {"verify"},
    "verify.verified": set(),
    "verify.context_only": set(),
    "verify.default": set(),
}
_DATA_ONLY_REQUIRED = ("system", "passive_event_judge")


class PromptBundleError(RuntimeError):
    """A prompt bundle is missing, malformed or does not match its digest."""


def bundle_digest(content: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical bundle JSON without its ``bundle_digest`` field."""

    body = {key: value for key, value in content.items() if key != "bundle_digest"}
    return sha256(canonical_json(body).encode("utf-8")).hexdigest()


def release_from_json(value: Mapping[str, Any]) -> PromptRelease:
    """Validate a JSON-decoded release (lists become the tuples and tiers it needs)."""

    if not isinstance(value, Mapping):
        raise PromptBundleError("prompt release entry must be an object")
    release = dict(value)
    for name in ("supported_task_kinds", "supported_model_tiers", "temperature_profile"):
        if isinstance(release.get(name), list):
            release[name] = tuple(release[name])
    if isinstance(release.get("supported_model_tiers"), tuple):
        release["supported_model_tiers"] = tuple(ModelTier(item) for item in release["supported_model_tiers"])
    if isinstance(release.get("temperature_profile"), tuple):
        release["temperature_profile"] = tuple(
            (ModelTier(item[0]), item[1]) for item in release["temperature_profile"])
    return PromptRelease.model_validate(release)


def _manifest_digests(prompts_root: Path) -> dict[str, str]:
    path = prompts_root / "MANIFEST.sha256"
    entries: dict[str, str] = {}
    if path.is_symlink() or not path.is_file():
        return entries
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, sep, name = line.partition("  ")
        if sep and re.fullmatch(r"[0-9a-f]{64}", digest):
            entries[name] = digest
    return entries


def _strict() -> bool:
    from market_agent.security.environment import is_strict

    return is_strict()


def _read_bundle(path: Path, *, prompts_root: Path, strict: bool | None) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise PromptBundleError(f"prompt bundle is missing: {path.name}")
    data = path.read_bytes()
    try:
        content = json.loads(data.decode("utf-8"))
    except ValueError as error:
        raise PromptBundleError(f"prompt bundle is not JSON: {path.name}") from error
    if not isinstance(content, dict) or content.get("bundle_digest") != bundle_digest(content):
        raise PromptBundleError(f"prompt bundle digest does not match its content: {path.name}")
    relative = f"{prompts_root.name}/{path.relative_to(prompts_root).as_posix()}"
    expected = _manifest_digests(prompts_root).get(relative)
    if expected != sha256(data).hexdigest():
        strict = _strict() if strict is None else strict
        message = (f"prompt bundle {relative} does not match prompts/MANIFEST.sha256; "
                   "run python scripts/prompts/manifest_digest.py")
        if strict:
            raise PromptBundleError(message + " (refused in strict mode)")
        _logger.warning(message)
    return content


# ---------------------------------------------------------------------------
# Governed-workflow agent prompts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AgentPromptBundle:
    base_release_id: str
    revision: int
    releases: tuple[PromptRelease, ...]
    bundle_digest: str

    def release(self, profile_id: str) -> PromptRelease:
        for item in self.releases:
            if item.release_id == profile_id:
                return item
        raise PromptBundleError(f"prompt bundle {self.base_release_id} has no release for {profile_id}")

    def prefix(self, profile_id: str) -> str:
        return self.release(profile_id).stable_system_prefix


def parse_agent_bundle(content: Mapping[str, Any]) -> AgentPromptBundle:
    if content.get("schema_version") != AGENT_BUNDLE_SCHEMA:
        raise PromptBundleError("agent prompt bundle schema is not supported")
    if content.get("bundle_digest") != bundle_digest(content):
        raise PromptBundleError("agent prompt bundle digest does not match its content")
    base = content.get("base_release_id")
    revision = content.get("revision")
    entries = content.get("agents")
    if type(base) is not str or not base or type(revision) is not int or revision < 1:
        raise PromptBundleError("agent prompt bundle identity is invalid")
    if not isinstance(entries, list) or not entries:
        raise PromptBundleError("agent prompt bundle lists no agents")
    try:
        releases = tuple(release_from_json(item) for item in entries)
    except PromptBundleError:
        raise
    except Exception as error:
        raise PromptBundleError("agent prompt bundle has an invalid release") from error
    ids = [item.release_id for item in releases]
    if len(ids) != len(set(ids)):
        raise PromptBundleError("agent prompt bundle repeats a release")
    return AgentPromptBundle(base, revision, releases, str(content["bundle_digest"]))


def load_agent_bundle(base_release_id: str, *, prompts_root: Path | None = None,
                      strict: bool | None = None) -> AgentPromptBundle:
    root = (prompts_root or PROMPTS_ROOT)
    if type(base_release_id) is not str or not re.fullmatch(r"[A-Za-z0-9_.-]+", base_release_id):
        raise PromptBundleError("prompt base release ID is invalid")
    content = _read_bundle(root / AGENT_BUNDLE_DIRECTORY / f"{base_release_id}.json",
                           prompts_root=root, strict=strict)
    bundle = parse_agent_bundle(content)
    if bundle.base_release_id != base_release_id:
        raise PromptBundleError("agent prompt bundle belongs to another base release")
    return bundle


@lru_cache(maxsize=1)
def default_agent_bundle() -> AgentPromptBundle:
    """The bundle of the bootstrap release; used where no run pin is supplied."""

    return load_agent_bundle(DEFAULT_BASE_RELEASE_ID)


# ---------------------------------------------------------------------------
# Live engine prompts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LivePromptBundle:
    release_id: str
    revision: int
    fragments: Mapping[str, str]
    bundle_digest: str
    withdrawn: bool = False
    withdrawn_reason: str = ""
    notes: str = ""

    def verify_guidance(self, phase: str) -> str:
        if phase == "verified":
            return self.fragments["verify.verified"]
        if phase == "context_only":
            return self.fragments["verify.context_only"]
        return self.fragments["verify.default"]

    def render(self, name: str, **values: str) -> str:
        template = self.fragments[name]
        missing = set(_SLOT.findall(template)) - set(values)
        if missing:
            raise PromptBundleError(f"live prompt {name} needs values for {sorted(missing)}")
        return _SLOT.sub(lambda match: values[match.group(1)], template)

    def system_prompt(self, *, data_only_rule: str, phase: str, trigger_reason: str,
                      execute_now_confidence_pct: int) -> str:
        if trigger_reason == "passive_event_trigger":
            guidance = self.render("system.trigger_guidance.passive_event_trigger")
        else:
            guidance = self.render("system.trigger_guidance.default",
                                   execute_now_confidence_pct=str(int(execute_now_confidence_pct)))
        return self.render("system", data_only_rule=data_only_rule, trigger_guidance=guidance,
                           verify=self.verify_guidance(phase))

    def passive_event_judge_prompt(self, *, data_only_rule: str, phase: str) -> str:
        return self.render("passive_event_judge", data_only_rule=data_only_rule,
                           verify=self.verify_guidance(phase))

    def passive_technical_pricing_prompt(self, *, phase: str) -> str:
        return self.render("passive_technical_pricing", verify=self.verify_guidance(phase))


def parse_live_bundle(content: Mapping[str, Any]) -> LivePromptBundle:
    if content.get("schema_version") != LIVE_BUNDLE_SCHEMA:
        raise PromptBundleError("live prompt bundle schema is not supported")
    if content.get("bundle_digest") != bundle_digest(content):
        raise PromptBundleError("live prompt bundle digest does not match its content")
    release_id, revision = content.get("release_id"), content.get("revision")
    fragments = content.get("fragments")
    withdrawn = content.get("withdrawn", False)
    if type(release_id) is not str or not release_id or type(revision) is not int or revision < 1:
        raise PromptBundleError("live prompt bundle identity is invalid")
    if type(withdrawn) is not bool:
        raise PromptBundleError("live prompt bundle withdrawn flag must be a boolean")
    if not isinstance(fragments, dict) or set(fragments) != _LIVE_FRAGMENTS:
        raise PromptBundleError("live prompt bundle must define exactly the known fragments")
    for name, text in fragments.items():
        if type(text) is not str or not text:
            raise PromptBundleError(f"live prompt fragment {name} is empty")
        slots = set(_SLOT.findall(text))
        if not slots <= _LIVE_SLOTS[name] or "{" in _SLOT.sub("", text) or "}" in _SLOT.sub("", text):
            raise PromptBundleError(f"live prompt fragment {name} uses unknown slots")
    if not withdrawn:
        for name in _DATA_ONLY_REQUIRED:
            if not fragments[name].startswith("{{data_only_rule}}"):
                raise PromptBundleError(f"live prompt fragment {name} must start with the data-only rule")
        if fragments["system"].count("{{trigger_guidance}}") != 1:
            raise PromptBundleError("live system prompt needs exactly one trigger guidance slot")
    return LivePromptBundle(
        release_id=release_id, revision=revision,
        fragments=MappingProxyType(dict(fragments)), bundle_digest=str(content["bundle_digest"]),
        withdrawn=withdrawn, withdrawn_reason=str(content.get("withdrawn_reason", "") or ""),
        notes=str(content.get("notes", "") or ""),
    )


def live_bundle_ids(*, prompts_root: Path | None = None) -> tuple[str, ...]:
    root = (prompts_root or PROMPTS_ROOT) / LIVE_BUNDLE_DIRECTORY
    return tuple(sorted(path.stem for path in root.glob("*.json"))) if root.is_dir() else ()


def load_live_bundle(release_id: str, *, prompts_root: Path | None = None,
                     strict: bool | None = None) -> LivePromptBundle:
    root = (prompts_root or PROMPTS_ROOT)
    if type(release_id) is not str or not re.fullmatch(r"[A-Za-z0-9_.-]+", release_id):
        raise PromptBundleError("live prompt release ID is invalid")
    bundle = parse_live_bundle(_read_bundle(root / LIVE_BUNDLE_DIRECTORY / f"{release_id}.json",
                                            prompts_root=root, strict=strict))
    if bundle.release_id != release_id:
        raise PromptBundleError("live prompt bundle file name and release ID differ")
    return bundle


def default_live_release_id(*, prompts_root: Path | None = None) -> str:
    """The newest release that is not withdrawn."""

    candidates = []
    for release_id in live_bundle_ids(prompts_root=prompts_root):
        bundle = load_live_bundle(release_id, prompts_root=prompts_root)
        if not bundle.withdrawn:
            candidates.append((bundle.revision, release_id))
    if not candidates:
        raise PromptBundleError("no live prompt release is available")
    return max(candidates)[1]


@lru_cache(maxsize=8)
def _cached_live_bundle(release_id: str) -> LivePromptBundle:
    return load_live_bundle(release_id)


def live_bundle(release_id: str | None = None) -> LivePromptBundle:
    """The live prompt release to serve; ``LIVE_PROMPT_RELEASE`` picks one explicitly.

    A withdrawn release is refused: it stays in the tree as history only.
    """

    import os

    chosen = release_id or os.getenv("LIVE_PROMPT_RELEASE", "").strip() or default_live_release_id()
    bundle = _cached_live_bundle(chosen)
    if bundle.withdrawn:
        raise PromptBundleError(f"live prompt release {chosen} is withdrawn: {bundle.withdrawn_reason}")
    return bundle
