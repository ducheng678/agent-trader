"""Helper, security and evaluation prompts that live in ``prompts/support/`` (Phase 5).

``prompts/support/<release_id>.json`` (``support-prompts-v1``) holds the
prompt text that used to be inline Python: the live news-context helper
(:mod:`market_agent.retrieval_rag`), the injection adjudicator
(:mod:`market_agent.security.adjudicator`), the Action Guardian reviewer
(:mod:`market_agent.security.action_guardian`) and the evaluation judge
framing (:mod:`market_agent.evaluation.judge`). The text moved verbatim; the
rendered prompts are byte-identical to the former Python strings (pinned by
``test_p5int_support_prompts.py``).

The bundle follows the AGT-09 rules (``docs/prompt-releases.md``): it carries
``bundle_digest`` and is listed in ``prompts/MANIFEST.sha256``; a wrong
digest is always refused, a manifest mismatch is refused in strict mode.
Templates use ``{{name}}`` slots filled in one pass. The data-only rule
(:data:`market_agent.security.framing.DATA_ONLY_RULE`) is a security control
and stays in code: the news-context and adjudicator templates must contain
the ``{{data_only_rule}}`` slot, so no release can drop it.

A released bundle is never edited: a change is a new release file, sealed
with ``scripts/prompts/seal_bundle.py`` and recorded with
``scripts/prompts/manifest_digest.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping

from market_agent.prompt_bundles import PROMPTS_ROOT, PromptBundleError, _read_bundle, bundle_digest

SUPPORT_BUNDLE_DIRECTORY = "support"
SUPPORT_BUNDLE_SCHEMA = "support-prompts-v1"
DEFAULT_SUPPORT_RELEASE_ID = "support-v1"

_SLOT = re.compile(r"\{\{([a-z_]+)\}\}")
# Fragment -> the slots it may (and, for the data-only rule, must) use.
SUPPORT_SLOTS: Mapping[str, frozenset[str]] = MappingProxyType({
    "news_context.system": frozenset({"data_only_rule"}),
    "adjudicator.system": frozenset({"data_only_rule"}),
    "guardian_reviewer.system": frozenset(),
    "judge.header": frozenset({"rubric_id", "rubric_version"}),
    "judge.task": frozenset({"task"}),
    "judge.security_rule": frozenset({"untrusted_input_rule"}),
    "judge.data_rule": frozenset(),
    "judge.verdicts_heading": frozenset(),
    "judge.criteria_heading": frozenset(),
    "judge.examples_heading": frozenset(),
    "judge.output": frozenset({"output_format"}),
})
_DATA_ONLY_REQUIRED = ("news_context.system", "adjudicator.system")


@dataclass(frozen=True, slots=True)
class SupportPromptBundle:
    release_id: str
    revision: int
    digest: str
    fragments: Mapping[str, str]

    def render(self, name: str, **slots: str) -> str:
        """``name`` with its ``{{slot}}`` placeholders filled (one pass; values are not re-scanned)."""
        template = self.fragments[name]
        allowed = SUPPORT_SLOTS[name]
        missing = set(_SLOT.findall(template)) - set(slots)
        if missing or set(slots) - allowed:
            raise PromptBundleError(f"support prompt {name} slots do not match: missing {sorted(missing)}")
        return _SLOT.sub(lambda match: str(slots[match.group(1)]), template)


def parse_support_bundle(content: Mapping[str, Any]) -> SupportPromptBundle:
    if content.get("schema_version") != SUPPORT_BUNDLE_SCHEMA:
        raise PromptBundleError("support prompt bundle schema is not supported")
    if content.get("bundle_digest") != bundle_digest(content):
        raise PromptBundleError("support prompt bundle digest does not match its content")
    release_id, revision = content.get("release_id"), content.get("revision")
    fragments = content.get("fragments")
    if type(release_id) is not str or not release_id or type(revision) is not int or revision < 1:
        raise PromptBundleError("support prompt bundle needs a release_id and a positive revision")
    if content.get("withdrawn", False) is not False:
        raise PromptBundleError(f"support prompt release {release_id} is withdrawn")
    if not isinstance(fragments, dict) or set(fragments) != set(SUPPORT_SLOTS):
        raise PromptBundleError(f"support prompt bundle must define exactly {sorted(SUPPORT_SLOTS)}")
    for name, text in fragments.items():
        if type(text) is not str or not text:
            raise PromptBundleError(f"support prompt {name} must be non-empty text")
        if not set(_SLOT.findall(text)) <= SUPPORT_SLOTS[name]:
            raise PromptBundleError(f"support prompt {name} uses an unknown slot")
    for name in _DATA_ONLY_REQUIRED:
        if "{{data_only_rule}}" not in fragments[name]:
            raise PromptBundleError(f"support prompt {name} must keep the {{{{data_only_rule}}}} slot")
    return SupportPromptBundle(release_id=release_id, revision=revision, digest=str(content["bundle_digest"]),
                               fragments=MappingProxyType(dict(fragments)))


def load_support_bundle(release_id: str = DEFAULT_SUPPORT_RELEASE_ID, *, prompts_root: Path | None = None,
                        strict: bool | None = None) -> SupportPromptBundle:
    root = prompts_root or PROMPTS_ROOT
    path = root / SUPPORT_BUNDLE_DIRECTORY / f"{release_id}.json"
    bundle = parse_support_bundle(_read_bundle(path, prompts_root=root, strict=strict))
    if bundle.release_id != release_id:
        raise PromptBundleError(f"support prompt bundle {path.name} declares release {bundle.release_id}")
    return bundle


@lru_cache(maxsize=4)
def support_bundle(release_id: str = DEFAULT_SUPPORT_RELEASE_ID) -> SupportPromptBundle:
    return load_support_bundle(release_id)


def _data_only_rule() -> str:
    from market_agent.security.framing import DATA_ONLY_RULE

    return DATA_ONLY_RULE


def news_context_prompt() -> str:
    """System prompt of the live market-news helper."""
    return support_bundle().render("news_context.system", data_only_rule=_data_only_rule())


def adjudicator_prompt() -> str:
    """System prompt of the model-backed injection adjudicator."""
    return support_bundle().render("adjudicator.system", data_only_rule=_data_only_rule())


def guardian_reviewer_prompt() -> str:
    """System prompt of the Action Guardian's model reviewer."""
    return support_bundle().render("guardian_reviewer.system")


def judge_fragment(name: str, **slots: str) -> str:
    """One framing line of the evaluation judge's system prompt (``judge.*``)."""
    return support_bundle().render(name, **slots)


__all__ = [
    "DEFAULT_SUPPORT_RELEASE_ID", "SUPPORT_BUNDLE_SCHEMA", "SupportPromptBundle", "adjudicator_prompt",
    "guardian_reviewer_prompt", "judge_fragment", "load_support_bundle", "news_context_prompt",
    "parse_support_bundle", "support_bundle",
]
