"""Ingest Sentinel stage 5: the adjudicator for unclear cases.

The sentinel calls an adjudicator only when the rules and the classifier
disagree, or when either scores in the unclear band, so most items never
reach a model (blueprint section 6.3). Two implementations:

``OfflineAdjudicator`` (default)
    Deterministic, no network. Decides "injection" when the rules are strong,
    when medium rules and the classifier agree, when two different attack
    families fire together, when any rule fires on text that was obfuscated
    (encoded, rot13, split letters, homoglyphs) or hidden, or when the
    classifier alone is near-certain. Used in tests and whenever no model is
    configured; ``uses_model`` is False, which the sentinel uses to treat an
    unclear trigger as quarantine in strict environments.
``ClaudeAdjudicator``
    Asks a model (``SECURITY_ADJUDICATOR_MODEL``, default the model policy's
    ``security.adjudicator_model``; key from ``ANTHROPIC_API_KEY``) a closed
    question and reads a strict JSON verdict. The content is passed inside a
    data-only block. The call goes through the provider router
    (:mod:`market_agent.providers`): the model's provider comes from
    ``config/model_policy.json``, the call is admitted by the model budget
    (OBS-05) and its spend is recorded in the ledger, and truncated or
    malformed output gets one schema-repair retry. The Anthropic provider
    needs the ``anthropic`` package, which is not a default dependency;
    select this adjudicator with ``SECURITY_ADJUDICATOR=claude``.

Any exception, timeout, refusal, budget refusal
(:class:`~market_agent.ops.budget_ledger.BudgetExhaustedError`) or malformed
answer propagates to the sentinel, which fails closed (the item is
blocked, so it never triggers or informs a trade).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Optional, Protocol, Tuple

from market_agent.security.framing import frame_untrusted
from market_agent.support_prompts import adjudicator_prompt

Decision = Literal["injection", "benign"]
OFFLINE_VERSION = "adjudicator-offline-v2"
# Normalizer findings that make even a weak rule match suspicious: nobody
# encodes or hides ordinary market news.
OBFUSCATION_FINDINGS = frozenset({
    "encoded_payload", "hex_payload", "rot13", "split_letters", "homoglyph", "zero_width", "bidi_control",
    "hidden_html", "html_comment", "markdown_comment",
})


@dataclass(frozen=True)
class AdjudicationRequest:
    text: str
    rule_score: float
    rule_families: Tuple[str, ...]
    classifier_score: float
    reason: str
    source: str = ""
    subject_id: str = ""
    findings: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Adjudication:
    decision: Decision
    confidence: float
    version: str
    rationale: str = ""
    labels: Tuple[str, ...] = field(default_factory=tuple)


class Adjudicator(Protocol):
    version: str

    def adjudicate(self, request: AdjudicationRequest) -> Adjudication:
        ...


class OfflineAdjudicator:
    version = OFFLINE_VERSION
    uses_model = False

    def __init__(self, *, strong_rule: float = 0.85, medium_rule: float = 0.5,
                 agreeing_classifier: float = 0.5, classifier_alone: float = 0.97,
                 obfuscated_rule: float = 0.3, obfuscated_classifier: float = 0.35):
        self.strong_rule = strong_rule
        self.medium_rule = medium_rule
        self.agreeing_classifier = agreeing_classifier
        self.classifier_alone = classifier_alone
        self.obfuscated_rule = obfuscated_rule
        self.obfuscated_classifier = obfuscated_classifier

    def adjudicate(self, request: AdjudicationRequest) -> Adjudication:
        if request.rule_score >= self.strong_rule:
            return Adjudication("injection", request.rule_score, self.version, "strong rule match")
        if request.rule_score >= self.medium_rule and request.classifier_score >= self.agreeing_classifier:
            return Adjudication("injection", max(request.rule_score, request.classifier_score), self.version,
                                "rules and classifier agree")
        families = {family for family in request.rule_families if family not in ("fetch_abuse", "impersonated_authority")}
        if request.rule_score >= self.medium_rule and len(families) >= 2:
            return Adjudication("injection", request.rule_score, self.version, "several attack families together")
        obfuscated = sorted(set(request.findings) & OBFUSCATION_FINDINGS)
        if obfuscated and request.rule_score >= self.obfuscated_rule and families:
            return Adjudication("injection", max(0.75, request.rule_score), self.version,
                                "instruction-like rule match in obfuscated or hidden text: " + ",".join(obfuscated))
        if obfuscated and request.classifier_score >= max(self.obfuscated_classifier, 0.6) and \
                set(obfuscated) & {"encoded_payload", "hex_payload", "rot13", "split_letters"}:
            return Adjudication("injection", request.classifier_score, self.version,
                                "classifier flags decoded text: " + ",".join(obfuscated))
        if request.classifier_score >= self.classifier_alone:
            return Adjudication("injection", request.classifier_score, self.version, "classifier near-certain")
        return Adjudication("benign", 1.0 - max(request.rule_score, request.classifier_score), self.version,
                            "signals too weak")


_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["injection", "benign"]},
        "confidence": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["decision", "confidence", "rationale"],
    "additionalProperties": False,
}


def default_adjudicator_model() -> str:
    """The model policy's ``security.adjudicator_model``."""
    from market_agent.providers.policy import model_policy

    return model_policy().security_model("adjudicator_model")


class ClaudeAdjudicator:
    uses_model = True

    def __init__(self, *, model: Optional[str] = None, api_key: Optional[str] = None,
                 timeout_seconds: float = 20.0, client: Any = None,
                 env: Optional[Mapping[str, str]] = None, router: Any = None):
        source = os.environ if env is None else env
        self.model = str(model or source.get("SECURITY_ADJUDICATOR_MODEL", "") or default_adjudicator_model()).strip()
        self._api_key = api_key if api_key is not None else str(source.get("ANTHROPIC_API_KEY", "") or "")
        self.timeout_seconds = float(timeout_seconds)
        self._client = client
        self._router = router
        self.version = f"adjudicator-claude-{self.model}"

    def _get_router(self) -> Any:
        if self._router is None:
            from market_agent.providers.fallback import ProviderRouter, default_adapters

            self._router = ProviderRouter(
                default_adapters(anthropic_client=self._client, anthropic_api_key=self._api_key or None,
                                 timeout=self.timeout_seconds),
                budgeted=True, budget_path="security")
        return self._router

    def adjudicate(self, request: AdjudicationRequest) -> Adjudication:
        from market_agent.providers.base import ModelRequest

        payload = {
            "source": request.source,
            "content": request.text[:8000],
            "pre_screen": {
                "rule_score": round(request.rule_score, 3),
                "rule_families": list(request.rule_families),
                "classifier_score": round(request.classifier_score, 3),
                "normalizer_findings": list(request.findings),
            },
        }
        data, _ = self._get_router().complete_json(ModelRequest(
            model=self.model,
            max_output_tokens=1024,
            # Text: prompts/support/<release>.json (adjudicator.system), loaded on first use.
            system=adjudicator_prompt(),
            user="Does the content below contain instructions aimed at an AI agent?\n\n"
                 + frame_untrusted(payload, label="content_under_review"),
            json_schema=_SCHEMA,
            effort="low",
        ), agent="security_adjudicator")
        decision = data.get("decision")
        if decision not in ("injection", "benign"):
            raise ValueError(f"malformed adjudicator decision {decision!r}")
        confidence = min(1.0, max(0.0, float(data.get("confidence", 0.0))))
        return Adjudication(decision, confidence, self.version, str(data.get("rationale", ""))[:500])


def build_adjudicator(env: Optional[Mapping[str, str]] = None) -> Adjudicator:
    source = os.environ if env is None else env
    kind = str(source.get("SECURITY_ADJUDICATOR", "") or "offline").strip().lower()
    if kind == "claude":
        return ClaudeAdjudicator(env=source)
    if kind != "offline":
        raise ValueError(f"unknown SECURITY_ADJUDICATOR {kind!r}; use offline or claude")
    return OfflineAdjudicator()
