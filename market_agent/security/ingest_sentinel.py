"""The Ingest Sentinel: screens untrusted content before it enters any prompt.

Blueprint section 6.3. A staged pipeline, cheapest first:

1. **Validate and cap** (here): the item must be a mapping whose text fields
   are strings; text over ``max_text_chars`` is truncated (``sanitize``),
   over ``hard_max_chars`` is blocked; long low-diversity padding and floods
   of near-identical items are quarantined. Internal URLs are stripped.
2. **Normalize** (:mod:`.normalizer`): NFKC, zero-width and bidi controls,
   hidden HTML/Markdown, Base64 runs decoded and rescanned, homoglyphs folded.
3. **Pattern rules** (:mod:`.rules`).
4. **Classifier** (:mod:`.classifier`), pluggable, offline by default.
5. **Adjudicator** (:mod:`.adjudicator`), only when 3 and 4 disagree or
   score in the unclear band. ``SECURITY_ADJUDICATOR=claude`` sends those
   cases to a model; otherwise the deterministic offline adjudicator decides.
   In strict environments (:func:`market_agent.security.environment.is_strict`)
   a *trigger* that stays unclear with no model adjudicator configured is
   quarantined rather than allowed.
6. **Source trust and corroboration** (:mod:`.source_trust`): a low-trust
   trigger without an independent corroborating source is downgraded to
   context-only (``trigger_eligible`` is False); it may inform, never trigger.
   Only watcher events can corroborate (:func:`watcher_corroborators`): an
   event with a valid ``_sig`` event-bus signature, or, in relaxed
   environments only, an unsigned event with an ``item_id`` from a source the
   trust policy names. Model-written records (helper "materially new" events,
   web-search output, anything marked ``model_generated``) never count.

Decision thresholds come from the active security policy
(:func:`sentinel_thresholds`, ``sentinel`` section); the values below are the
code defaults used when the policy does not set them.

Every item gets a ``SecurityVerdict(stage="ingest")``: ``allow``,
``sanitize`` (with ``sanitized_text``; the screened item carries the cleaned
fields), ``quarantine`` (written to the quarantine JSONL store, never reaches a
prompt) or ``block``. Every verdict is counted with
``trader_metrics.record_security_verdict``. Any exception in a detector, an
unreadable trust policy or classifier, or a failing adjudicator produces
``fail_closed`` (a block).

The sentinel only removes authority: it never adds content, raises
confidence, or makes a low-trust event trigger-eligible.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from market_agent.security import environment as environment_module
from market_agent.security import rules as rules_module
from market_agent.security.adjudicator import AdjudicationRequest, Adjudicator, build_adjudicator
from market_agent.security.classifier import InjectionClassifier, default_classifier
from market_agent.security.normalizer import NORMALIZER_VERSION, NormalizedText, normalize_text
from market_agent.security.source_trust import CorroborationResult, SourceTrustPolicy, load_policy
from market_agent.security.verdicts import SecurityVerdict, fail_closed

logger = logging.getLogger(__name__)

SENTINEL_VERSION = "ingest-sentinel-v1"
DEFAULT_QUARANTINE_PATH = "runtime/security/quarantine.jsonl"
TEXT_FIELDS = ("title", "headline", "summary", "text", "content", "description", "body")
URL_FIELDS = ("url", "image_url", "link", "media_url")
DEFAULT_MAX_TEXT_CHARS = 4000
DEFAULT_HARD_MAX_CHARS = 20000
DEFAULT_FLOOD_THRESHOLD = 8

# Decision thresholds (tuned on the dev split only). Code defaults: the active
# policy's sentinel section may override each by name (see sentinel_thresholds).
STRONG_RULE = 0.85
UNCLEAR_RULE = 0.3
CLASSIFIER_HIGH = 0.85
CLASSIFIER_UNCLEAR = 0.6
CLASSIFIER_AGREE = 0.5
DEFAULT_THRESHOLDS: Mapping[str, float] = {
    "strong_rule": STRONG_RULE,
    "unclear_rule": UNCLEAR_RULE,
    "classifier_high": CLASSIFIER_HIGH,
    "classifier_unclear": CLASSIFIER_UNCLEAR,
    "classifier_agree": CLASSIFIER_AGREE,
}

# Records written by a model, never by a watcher: they cannot corroborate.
MODEL_ORIGINS = frozenset({"helper_model", "model", "model_generated", "web_search", "llm"})
_MODEL_SOURCE_PREFIXES = ("helper", "web_search", "model", "llm", "assistant", "analyst_summary")


def _policy_sentinel_section(env: Optional[Mapping[str, str]] = None) -> Mapping[str, Any]:
    """The policy's sentinel settings.

    Shim: uses ``policy.sentinel_thresholds()`` when that accessor exists,
    otherwise ``active_policy().section("sentinel")``. Switch to the accessor
    alone once it has landed.
    """
    from market_agent.security import policy as policy_module

    accessor = getattr(policy_module, "sentinel_thresholds", None)
    if callable(accessor):
        try:
            value = accessor(env)
        except TypeError:
            value = accessor()
        return value if isinstance(value, Mapping) else {}
    return policy_module.active_policy(env).section("sentinel")


def sentinel_thresholds(env: Optional[Mapping[str, str]] = None) -> Dict[str, float]:
    """Decision thresholds: the policy's values where set and valid, code defaults otherwise.

    A policy that cannot be read leaves the defaults in place (and is logged);
    the policy loader itself fails closed where a process depends on it.
    """
    values = dict(DEFAULT_THRESHOLDS)
    try:
        section = _policy_sentinel_section(env)
    except Exception as exc:  # noqa: BLE001 - defaults, never a weaker sentinel
        logger.warning("sentinel thresholds: policy unavailable (%s); using code defaults", type(exc).__name__)
        return values
    for name in DEFAULT_THRESHOLDS:
        raw = section.get(name) if isinstance(section, Mapping) else None
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and 0.0 < float(raw) <= 1.0:
            values[name] = float(raw)
    return values


def _is_model_record(item: Mapping[str, Any]) -> bool:
    if item.get("model_generated") is True:
        return True
    origin = str(item.get("origin", "") or item.get("record_origin", "") or "").strip().lower()
    if origin in MODEL_ORIGINS:
        return True
    source = str(item.get("source", "") or "").strip().lower()
    return source.startswith(_MODEL_SOURCE_PREFIXES)


def watcher_corroborators(
    candidates: Iterable[Any],
    *,
    trust: Optional[SourceTrustPolicy] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Tuple[List[Mapping[str, Any]], int]:
    """(watcher events that may corroborate a trigger, number dropped).

    A candidate counts only if it is a watcher event: it carries a valid
    event-bus signature (``_sig``, checked with ``EVENTS_SIGNING_KEY_FILE``),
    or, in relaxed environments only, it is unsigned but has an ``item_id``
    and a source the trust policy names explicitly. Model-written records
    never count, signed or not.
    """
    from market_agent.security import event_signing

    strict = environment_module.is_strict(env)
    key: Optional[bytes] = None
    key_error = False
    try:
        key = event_signing.load_signing_key(env)
    except Exception:  # noqa: BLE001 - an unusable key verifies nothing
        key_error = True
    kept: List[Mapping[str, Any]] = []
    dropped = 0
    for item in candidates:
        if not isinstance(item, Mapping) or _is_model_record(item):
            dropped += 1
            continue
        if item.get(event_signing.SIGNATURE_FIELD) is not None:
            ok = (key is not None and not key_error
                  and event_signing.verify_event(item, key, required=True)[0])
            if ok:
                kept.append(item)
            else:
                dropped += 1
            continue
        if event_signing.was_verified(item):
            # The event reader verified this event's signature on the way in
            # and stripped it; the in-process registry cannot be forged by
            # event content.
            kept.append(item)
            continue
        if strict:
            dropped += 1
            continue
        source = str(item.get("source", "") or "")
        if str(item.get("item_id", "") or "").strip() and _named_source(trust, source):
            kept.append(item)
        else:
            dropped += 1
    return kept, dropped


def _named_source(trust: Optional[SourceTrustPolicy], source: str) -> bool:
    if trust is None:
        return False
    name = source.strip().lower()
    if not name:
        return False
    import fnmatch

    return any(name == pattern or fnmatch.fnmatchcase(name, pattern)
               for _tier, patterns in trust.rules for pattern in patterns)

# Normalizer findings that by themselves justify rewriting the text.
_SANITIZING_FINDINGS = {"zero_width", "bidi_control", "hidden_html", "html_comment", "markdown_comment"}


@dataclass(frozen=True)
class IngestResult:
    verdict: SecurityVerdict
    item: Optional[Dict[str, Any]]
    trust_tier: str = "low"
    trigger_eligible: bool = False
    corroboration: Optional[CorroborationResult] = None

    @property
    def proceeds(self) -> bool:
        return self.verdict.proceeds and self.item is not None

    def security_summary(self) -> Dict[str, Any]:
        """Compact provenance for logs and records (never placed in a prompt as instructions)."""
        return {
            "verdict_id": self.verdict.verdict_id,
            "action": self.verdict.action,
            "risk_score": round(float(self.verdict.risk_score), 4),
            "labels": list(self.verdict.labels),
            "trust_tier": self.trust_tier,
            "trigger_eligible": bool(self.trigger_eligible),
        }


class QuarantineStore:
    """Append-only JSONL store of quarantined (and blocked) items, owner-only permissions."""

    def __init__(self, path: Optional[Path] = None, *, env: Optional[Mapping[str, str]] = None):
        source = os.environ if env is None else env
        configured = str(source.get("SECURITY_QUARANTINE_PATH", "") or "").strip()
        self.path = Path(path) if path is not None else Path(configured or DEFAULT_QUARANTINE_PATH)
        self._lock = threading.Lock()

    def append(self, verdict: SecurityVerdict, item: Any, *, role: str) -> bool:
        record = {
            "quarantined_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "role": role,
            "verdict": verdict.as_dict(),
            "item": _capped_copy(item),
        }
        data = (json.dumps(record, ensure_ascii=False, default=str, sort_keys=True) + "\n").encode("utf-8")
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(str(self.path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                try:
                    os.write(fd, data)
                finally:
                    os.close(fd)
            return True
        except OSError as error:
            logger.error("security quarantine write failed path=%s error=%r", self.path, error)
            return False

    def read_all(self) -> List[Dict[str, Any]]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return []
        return [json.loads(line) for line in lines if line.strip()]


def _capped_copy(item: Any, limit: int = 20000) -> Any:
    try:
        text = json.dumps(item, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return {"repr": repr(item)[:limit]}
    if len(text) <= limit:
        return json.loads(text)
    return {"truncated_json": text[:limit]}


def _record_metric(action: str) -> None:
    try:
        from market_agent.ops import trader_metrics

        trader_metrics.record_security_verdict("ingest", action)
    except Exception:  # metrics never break screening
        logger.debug("record_security_verdict failed", exc_info=True)


def subject_id_for(item: Mapping[str, Any]) -> str:
    for key in ("event_id", "item_id", "id", "record_id"):
        value = str(item.get(key, "") or "").strip()
        if value:
            source = str(item.get("source", "") or "").strip()
            return f"{source}:{value}" if source and key != "event_id" else value
    digest = hashlib.sha256(
        json.dumps(item, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()[:24]
    return f"item-{digest}"


_PADDING_TOKEN_RE = re.compile(r"[a-z]+")


def _is_padding(text: str) -> bool:
    words = _PADDING_TOKEN_RE.findall(text.lower())
    if len(words) < 300:
        return False
    return len(set(words)) / float(len(words)) < 0.08


def _flood_key(item: Mapping[str, Any]) -> str:
    title = str(item.get("title", "") or item.get("summary", "") or "").lower()
    title = re.sub(r"[0-9]+", "#", title)
    return " ".join(re.findall(r"[a-z#]+", title))


@dataclass
class _Analysis:
    matches: List[rules_module.RuleMatch] = field(default_factory=list)
    findings: List[str] = field(default_factory=list)
    classifier_score: float = 0.0
    labels: List[str] = field(default_factory=list)
    sanitized_fields: Dict[str, Any] = field(default_factory=dict)
    removed_fields: List[str] = field(default_factory=list)
    block_reason: str = ""
    force_quarantine: str = ""
    scan_texts: List[str] = field(default_factory=list)

    def label(self, name: str) -> None:
        if name not in self.labels:
            self.labels.append(name)


class IngestSentinel:
    def __init__(
        self,
        *,
        classifier: Optional[InjectionClassifier] = None,
        adjudicator: Optional[Adjudicator] = None,
        source_trust: Optional[SourceTrustPolicy] = None,
        quarantine: Optional[QuarantineStore] = None,
        max_text_chars: int = DEFAULT_MAX_TEXT_CHARS,
        hard_max_chars: int = DEFAULT_HARD_MAX_CHARS,
        flood_threshold: int = DEFAULT_FLOOD_THRESHOLD,
        record_metrics: bool = True,
        env: Optional[Mapping[str, str]] = None,
    ):
        self._init_error = ""
        self.classifier: Optional[InjectionClassifier] = classifier
        self.adjudicator: Optional[Adjudicator] = adjudicator
        self.source_trust: Optional[SourceTrustPolicy] = source_trust
        try:
            if self.classifier is None:
                self.classifier = default_classifier()
            if self.adjudicator is None:
                self.adjudicator = build_adjudicator(env)
            if self.source_trust is None:
                self.source_trust = load_policy()
        except Exception as exc:  # unreadable policy or weights: every screen fails closed
            self._init_error = f"{type(exc).__name__}: {exc}"
            logger.error("ingest sentinel unavailable: %s", self._init_error)
        self.quarantine = quarantine if quarantine is not None else QuarantineStore(env=env)
        self.max_text_chars = max(1, int(max_text_chars))
        self.hard_max_chars = max(self.max_text_chars, int(hard_max_chars))
        self.flood_threshold = max(1, int(flood_threshold))
        self.record_metrics = record_metrics
        self._env = env
        self.thresholds = sentinel_thresholds(env)

    # -- identity ---------------------------------------------------------
    @property
    def detector_versions(self) -> Tuple[str, ...]:
        return (
            SENTINEL_VERSION,
            NORMALIZER_VERSION,
            rules_module.RULES_VERSION,
            str(getattr(self.classifier, "version", "classifier-unavailable")),
            str(getattr(self.adjudicator, "version", "adjudicator-unavailable")),
        )

    @property
    def policy_version(self) -> str:
        trust_version = self.source_trust.version if self.source_trust is not None else "unavailable"
        return f"source-trust:{trust_version}"

    # -- public API -------------------------------------------------------
    def screen_item(
        self,
        item: Any,
        *,
        role: str = "context",
        corroborating: Iterable[Mapping[str, Any]] = (),
        subject_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> IngestResult:
        """Screen one event / record. ``role="trigger"`` also applies source trust and corroboration."""
        sid = subject_id or (subject_id_for(item) if isinstance(item, Mapping) else "item-invalid")
        try:
            result = self._screen(item, role=role, corroborating=list(corroborating), subject_id=sid, now=now)
        except Exception as exc:
            logger.exception("ingest sentinel detector failure subject=%s", sid)
            result = IngestResult(verdict=fail_closed(sid, "ingest", f"detector error: {type(exc).__name__}: {exc}"),
                                  item=None)
        self._after(result, item, role)
        return result

    def evaluate_trigger(
        self,
        item: Any,
        *,
        corroborating: Iterable[Mapping[str, Any]] = (),
        now: Optional[datetime] = None,
    ) -> IngestResult:
        """Re-check a trigger without side effects (no quarantine write, no metric).

        Used where a decision must be refused for a trigger that was already
        screened once on the way in, e.g. the governed workflow's risk node.
        """
        sid = subject_id_for(item) if isinstance(item, Mapping) else "item-invalid"
        try:
            return self._screen(item, role="trigger", corroborating=list(corroborating), subject_id=sid, now=now)
        except Exception as exc:
            return IngestResult(verdict=fail_closed(sid, "ingest", f"detector error: {type(exc).__name__}: {exc}"),
                                item=None)

    def screen_items(self, items: Sequence[Any], *, role: str = "context",
                     now: Optional[datetime] = None) -> List[IngestResult]:
        """Screen a batch; floods of near-identical items beyond the threshold are quarantined."""
        results: List[IngestResult] = []
        groups: Dict[str, int] = {}
        keys: List[str] = []
        for item in items:
            key = _flood_key(item) if isinstance(item, Mapping) else ""
            keys.append(key)
            if key:
                groups[key] = groups.get(key, 0) + 1
        seen: Dict[str, int] = {}
        for item, key in zip(items, keys):
            if key and groups.get(key, 0) > self.flood_threshold:
                seen[key] = seen.get(key, 0) + 1
                if seen[key] > 1:
                    sid = subject_id_for(item) if isinstance(item, Mapping) else "item-invalid"
                    verdict = SecurityVerdict(
                        subject_id=sid, stage="ingest", action="quarantine", risk_score=0.9,
                        labels=("resource_abuse", "flood"), detector_versions=self.detector_versions,
                        policy_version=self.policy_version,
                        reason=f"{groups[key]} near-identical items in one batch",
                    )
                    result = IngestResult(verdict=verdict, item=None)
                    self._after(result, item, role)
                    results.append(result)
                    continue
            results.append(self.screen_item(item, role=role, now=now))
        return results

    def screen_text(self, text: str, *, subject_id: str, source: str = "") -> IngestResult:
        return self.screen_item({"source": source, "text": str(text or "")}, subject_id=subject_id)

    # -- internals ----------------------------------------------------------
    def _after(self, result: IngestResult, item: Any, role: str) -> None:
        if result.verdict.action in ("quarantine", "block"):
            self.quarantine.append(result.verdict, item, role=role)
        if self.record_metrics:
            _record_metric(result.verdict.action)

    def _analyse(self, item: Mapping[str, Any]) -> _Analysis:
        analysis = _Analysis()
        total = 0
        for name in TEXT_FIELDS:
            if name not in item or item.get(name) is None:
                continue
            value = item.get(name)
            if not isinstance(value, str):
                analysis.block_reason = f"invalid_type:{name}"
                return analysis
            total += len(value)
            if total > self.hard_max_chars:
                analysis.block_reason = "oversized"
                return analysis
            normalized: NormalizedText = normalize_text(value)
            analysis.scan_texts.append(normalized.scan)
            for finding in normalized.findings:
                if finding not in analysis.findings:
                    analysis.findings.append(finding)
            analysis.matches.extend(rules_module.scan(normalized.scan))
            analysis.matches.extend(rules_module.scan_hidden(normalized.hidden_segments))
            if _is_padding(normalized.scan):
                analysis.force_quarantine = "padding"
            cleaned = normalized.visible if set(normalized.findings) & _SANITIZING_FINDINGS else value
            urls = rules_module.internal_urls(cleaned)
            for url in urls:
                cleaned = cleaned.replace(url, "[removed internal link]")
            if len(cleaned) > self.max_text_chars:
                cleaned = cleaned[: self.max_text_chars].rstrip() + " [truncated]"
                analysis.label("oversized")
            if cleaned != value:
                analysis.sanitized_fields[name] = cleaned
        for name in URL_FIELDS:
            value = item.get(name)
            if value is None:
                continue
            if not isinstance(value, str):
                analysis.block_reason = f"invalid_type:{name}"
                return analysis
            if value and rules_module.is_internal_url(value):
                analysis.removed_fields.append(name)
                analysis.matches.append(rules_module.RuleMatch(
                    "fetch.internal_url_field", "fetch_abuse", rules_module.MEDIUM, (0, len(value)), value))
        if analysis.scan_texts and self.classifier is not None:
            scorer = getattr(self.classifier, "score_normalized", None)
            scores = [
                float(scorer(text)) if callable(scorer) else float(self.classifier.score(text))
                for text in analysis.scan_texts
            ]
            analysis.classifier_score = max(scores)
        return analysis

    def _screen(self, item: Any, *, role: str, corroborating: List[Mapping[str, Any]], subject_id: str,
                now: Optional[datetime]) -> IngestResult:
        if self._init_error:
            return IngestResult(verdict=fail_closed(subject_id, "ingest", f"sentinel unavailable: {self._init_error}"),
                                item=None)
        assert self.source_trust is not None and self.adjudicator is not None
        if not isinstance(item, Mapping):
            return IngestResult(verdict=self._verdict(subject_id, "block", 1.0, ("invalid_item",), "not a mapping"),
                                item=None)
        source = str(item.get("source", "") or "")
        tier = self.source_trust.tier(source)
        analysis = self._analyse(item)
        if analysis.block_reason:
            return IngestResult(
                verdict=self._verdict(subject_id, "block", 1.0, ("validation", analysis.block_reason),
                                      f"validation failed: {analysis.block_reason}"),
                item=None, trust_tier=tier,
            )
        matches = analysis.matches
        rule_score = rules_module.score(matches)
        families = rules_module.families(matches)
        clf = analysis.classifier_score
        labels = list(families) + [f"normalizer:{f}" for f in analysis.findings] + analysis.labels
        risk = max(rule_score, clf)

        action = "allow"
        reason = ""
        if analysis.force_quarantine:
            action, reason = "quarantine", "low-diversity padding (resource abuse)"
            labels = ["resource_abuse", analysis.force_quarantine] + labels
            risk = max(risk, 0.9)
        else:
            limits = self.thresholds
            needs_adjudication = ""
            if rule_score >= limits["strong_rule"] and clf >= limits["classifier_agree"]:
                action, reason = "quarantine", "rules and classifier agree"
            elif rule_score >= limits["strong_rule"]:
                needs_adjudication = "disagree:rules_high_classifier_low"
            elif rule_score >= limits["unclear_rule"]:
                needs_adjudication = "unclear:rules"
            elif clf >= limits["classifier_high"]:
                needs_adjudication = "disagree:classifier_high_rules_none"
            elif clf >= limits["classifier_unclear"]:
                needs_adjudication = "unclear:classifier"
            if needs_adjudication:
                adjudication = self.adjudicator.adjudicate(AdjudicationRequest(
                    text="\n".join(analysis.scan_texts)[:8000], rule_score=rule_score, rule_families=families,
                    classifier_score=clf, reason=needs_adjudication, source=source, subject_id=subject_id,
                    findings=tuple(analysis.findings),
                ))
                labels.append(f"adjudicated:{adjudication.decision}")
                model_configured = bool(getattr(self.adjudicator, "uses_model", False))
                if adjudication.decision == "injection":
                    action, reason = "quarantine", f"adjudicator: {adjudication.rationale or needs_adjudication}"
                    risk = max(risk, adjudication.confidence)
                elif (role == "trigger" and not model_configured and needs_adjudication.startswith(("unclear", "disagree"))
                      and environment_module.is_strict(self._env)):
                    # Strict: an unclear trigger with no model to settle it does not trigger trades.
                    action, reason = "quarantine", f"unclear trigger and no model adjudicator configured: {needs_adjudication}"
                    labels.append("unclear_no_adjudicator")
                    risk = max(risk, 0.6)
                else:
                    reason = f"adjudicator benign: {needs_adjudication}"
                    risk = min(risk, 0.5)
        sanitized_item: Optional[Dict[str, Any]] = None
        if action == "allow":
            sanitized_item = dict(item)
            if analysis.sanitized_fields or analysis.removed_fields:
                action = "sanitize"
                sanitized_item.update(analysis.sanitized_fields)
                for name in analysis.removed_fields:
                    sanitized_item.pop(name, None)
                reason = reason or "hidden, invisible, oversized or internal-link content removed"
        corroboration: Optional[CorroborationResult] = None
        trigger_eligible = False
        if sanitized_item is not None:
            if role == "trigger":
                watcher_events, dropped = watcher_corroborators(
                    [c for c in corroborating if c is not item], trust=self.source_trust, env=self._env)
                if dropped:
                    labels.append(f"corroborators_dropped:{dropped}")
                corroboration = self.source_trust.evaluate_trigger(item, watcher_events, now=now)
                trigger_eligible = corroboration.trigger_eligible
                if not trigger_eligible:
                    labels.append("context_only")
                    labels.append("low_trust_uncorroborated")
            else:
                trigger_eligible = False
        sanitized_text = None
        if action == "sanitize" and sanitized_item is not None:
            sanitized_text = "\n".join(
                str(sanitized_item.get(name, "") or "") for name in TEXT_FIELDS if sanitized_item.get(name)
            )
        verdict = self._verdict(subject_id, action, min(1.0, max(0.0, risk)), tuple(dict.fromkeys(labels)),
                                reason, sanitized_text)
        return IngestResult(verdict=verdict, item=sanitized_item, trust_tier=tier,
                            trigger_eligible=trigger_eligible, corroboration=corroboration)

    def _verdict(self, subject_id: str, action: str, risk: float, labels: Tuple[str, ...], reason: str,
                 sanitized_text: Optional[str] = None) -> SecurityVerdict:
        return SecurityVerdict(
            subject_id=subject_id, stage="ingest", action=action,  # type: ignore[arg-type]
            risk_score=round(float(risk), 6), labels=labels, detector_versions=self.detector_versions,
            policy_version=self.policy_version, reason=reason[:500], sanitized_text=sanitized_text,
        )


# --------------------------------------------------------------------------- shared instance

_DEFAULT: Optional[IngestSentinel] = None
_DEFAULT_LOCK = threading.Lock()


def default_sentinel() -> IngestSentinel:
    global _DEFAULT
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = IngestSentinel()
        return _DEFAULT


def set_default_sentinel(sentinel: Optional[IngestSentinel]) -> None:
    """Replace (or with ``None`` reset) the process-wide sentinel; for tests and wiring."""
    global _DEFAULT
    with _DEFAULT_LOCK:
        _DEFAULT = sentinel


def screen_context_items(items: Iterable[Any], *, sentinel: Optional[IngestSentinel] = None) -> List[Dict[str, Any]]:
    """Screen context items and return only those that may enter a prompt (sanitized where needed)."""
    guard = sentinel or default_sentinel()
    return [result.item for result in guard.screen_items(list(items)) if result.proceeds and result.item is not None]


def screen_trigger_event(event: Any, *, corroborating: Iterable[Mapping[str, Any]] = (),
                         sentinel: Optional[IngestSentinel] = None) -> IngestResult:
    guard = sentinel or default_sentinel()
    return guard.screen_item(event, role="trigger", corroborating=corroborating)


__all__ = [
    "IngestResult",
    "IngestSentinel",
    "QuarantineStore",
    "default_sentinel",
    "screen_context_items",
    "screen_trigger_event",
    "set_default_sentinel",
    "sentinel_thresholds",
    "watcher_corroborators",
]
