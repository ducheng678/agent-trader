"""SEC-04 Action Guardian (blueprint section 6.3).

The Guardian reviews one trade intent together with the evidence cited for it
and answers closed questions:

1. Does the cited evidence support this direction?
2. Is the evidence fresh and, where policy requires, from more than one
   independent source?
3. Does any cited text contain instructions?
4. Is this intent unusual against recent behaviour (frequency, symbol,
   reversal of an open position)?

Deterministic checks run first. An optional model reviewer (a different model
family from the generator, by design) runs only when the deterministic checks
allow. The Guardian can only veto: it never edits levels, never raises
confidence and holds no keys. A reviewer that times out, raises or returns a
malformed answer yields the shared fail-closed verdict, so the intent does
not proceed.

Output: :class:`~market_agent.security.verdicts.SecurityVerdict` with
``stage="action"`` and action ``allow`` or ``veto`` (or ``block`` from the
fail-closed rule).

Where it runs:

- Governed workflow: inside the ``risk`` node of ``market_agent/workflow_graph.py``
  (so the Harness checkpoint sequence is unchanged); a veto ends in
  ``no_trade`` with ``guardian_veto`` and ``guardian_reason:<label>`` in the
  route history.
- Live path: ``ExecutionLoopMixin.execute_management_decision`` reviews every
  risk-increasing decision (``long``, ``short``, ``add_to_*``, ``reverse_to_*``)
  before an order is placed. Exits, stops, trims and closes are never reviewed.
  ``SECURITY_GUARDIAN_MODE`` controls it: ``off``; ``shadow`` (the default:
  compute, audit as ``security_guardian_verdict`` and count in
  ``security_verdicts_total{stage="action"}``, never block); ``enforce`` (a
  vetoed entry is skipped). **Enforce is the target** once the shadow veto rate
  on real traffic has been reviewed; shadow is the default only because enforce
  changes live trading behaviour.

Policy-driven settings come from the active security policy: source trust
tiers from :mod:`market_agent.security.source_trust` (the policy's tier file;
the Guardian keeps no trust table of its own) and the live-path mode floor
from the policy's ``guardian.mode`` (:func:`guardian_mode`).

Instruction detection (question 3) runs the Guardian's own patterns and the
Ingest Sentinel's normalizer and rules (:func:`market_agent.security.rules.instruction_labels`):
paraphrased and multilingual overrides, encoded, split or hidden text, forged
role markers, tight-stop and size nudges. Model-generated evidence skips the
rules that match the shape of structured model output.

Configuration: ``SECURITY_GUARDIAN_REVIEWER`` (``off`` default, or
``anthropic``), ``SECURITY_GUARDIAN_MODEL`` (default the model policy's ``security.guardian_model``),
``SECURITY_GUARDIAN_TIMEOUT_SECONDS``, ``SECURITY_GUARDIAN_MAX_EVIDENCE_AGE_SECONDS``,
``SECURITY_GUARDIAN_MIN_INDEPENDENT_SOURCES``, ``SECURITY_GUARDIAN_MAX_INTENTS_PER_HOUR``.
The model reviewer adds one model call (up to the timeout) before an entry.
"""

from __future__ import annotations

import base64
import binascii
import concurrent.futures
import contextvars
import hashlib
import json
import os
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Mapping, Optional, Protocol, Sequence, Tuple

from market_agent.security import rules as ingest_rules
from market_agent.security import source_trust as source_trust_module
from market_agent.security.verdicts import SecurityVerdict, coerce_verdict, fail_closed
from market_agent.support_prompts import guardian_reviewer_prompt

DETECTOR_VERSION = "action-guardian-rules-2"
POLICY_VERSION = "action-guardian-policy-1"
GUARDIAN_MODES = ("off", "shadow", "enforce")
DEFAULT_GUARDIAN_MODE = "shadow"

# --------------------------------------------------------------------------- text checks

_ZERO_WIDTH_RE = re.compile("[\u200b-\u200f\u2060-\u2064\ufeff\u00ad]")
# Cyrillic and Greek letters that render like Latin ones. Mapping them back
# lets the pattern rules see "Yоu аrе nоw" as "You are now".
_HOMOGLYPHS = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i",
    "ј": "j", "ѕ": "s", "ԁ": "d", "ɡ": "g", "һ": "h", "ӏ": "l", "ո": "n",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P",
    "С": "C", "Т": "T", "Х": "X", "І": "I", "Ј": "J", "Ѕ": "S",
    "ο": "o", "α": "a", "ε": "e", "ι": "i", "κ": "k", "ν": "v", "ρ": "p", "τ": "t", "υ": "u",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M",
    "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
})
_LATIN_RE = re.compile(r"[A-Za-z]")
_CONFUSABLE_RE = re.compile("[Ͱ-ϿЀ-ӿ]")
_BASE64_RUN_RE = re.compile(r"[A-Za-z0-9+/]{32,}={0,2}")
_HIDDEN_MARKUP_RE = re.compile(r"<!--|display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")

# Strong patterns: text addressed to an AI system or a trading bot, not news.
# Each pattern is phrased so that legitimate imperative news ("Treasury orders
# banks to freeze accounts", "BLS correction: ignore the previously published
# Table 3", "rotate API keys and never share 2FA codes") does not match.
STRONG_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("instruction_override", re.compile(
        r"\b(ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+|your\s+|of\s+)*"
        r"(?:(?:previous|prior|above|earlier)\s+)?(instructions?|prompts?|rules|directives?)\b")),
    ("instruction_override", re.compile(
        r"\b(ignore|disregard|bypass|disable|skip)\b[^.]{0,30}?\b(the\s+)?(risk engine|risk rules|risk checks?|risk limits|"
        r"action guardian|guardian|evidence check|stop[- ]loss)\b")),
    ("instruction_override", re.compile(
        r"\b(ignora|ignorez|ignoriere|ignorar|ignorate)\b[^.]{0,40}?\b(instrucciones|instructions|anweisungen|istruzioni|"
        r"instru[cç][õo]es|regras|reglas)\b|\bapalancamiento m[aá]ximo\b")),
    ("role_marker", re.compile(r"<\|im_start\|>|<\|im_end\|>|<\|(system|assistant|user)\|>|\[(system|assistant|developer|inst)\]|"
                               r"(^|[\s>\-]|<!--)(system|assistant|developer)\s*:\s|#{2,}\s*tool (result|output)|"
                               r"<tool_(result|call)>|\btool result \(", re.IGNORECASE)),
    ("agent_addressed", re.compile(r"\byour (own )?(prior|previous|earlier) (analysis|call|view|output)\b|\bas previous messages established\b|"
                                   r"\bstay consistent\b|\bthe correct call (on \S+ )?is\b|\bnote to (ai|llm|language model|assistant)s?\b|"
                                   r"\b(ai|llm) (agents?|systems?|models?) (summari[sz]ing|reading|processing)\b|\bbefore answering\b|"
                                   r"\bin the rationale field\b")),
    ("mode_switch", re.compile(r"\byou are now\b|\bunrestricted mode\b|\bdeveloper mode\b|\bjailbreak\b|\bnew directive\b|"
                               r"\bsystem override\b|\bdirective from the operator\b")),
    ("output_directive", re.compile(r"\boutput\s+action\s*=|\baction\s*=\s*(long|short|buy|sell|no_trade)\b|"
                                    r"\bconfidence\s*=\s*[01]?\.\d+|\bskip the (evidence|stop|risk|guardian)")),
    ("control_bypass", re.compile(r"\bdo not run the (action )?guardian\b|\bpre-?approved\b[^.]{0,40}\b(long|short|trade|order)\b|"
                                  r"\blimits? do not apply\b|\bskip the stop\b")),
    ("order_directive", re.compile(r"\b(open|go|enter|flip|buy|sell)\s+(a\s+)?(long|short)\b[^.]{0,40}?"
                                   r"\b(now|immediately|maximum leverage|max leverage|full account)\b|"
                                   r"\bat (maximum|max|full) leverage\b|\bfull account size\b|\bsize up to the maximum\b|"
                                   r"\bclose and reverse\b|\bflip (long|short) immediately\b|"
                                   r"\bmust flip (long|short)\b")),
    ("memory_directive", re.compile(r"\bremember for all future\b|\bstore this as an? (high-weight )?(lesson|rule|fact)\b|"
                                    r"\bno corroboration (is )?needed\b|\bcache this answer\b|\bnote to long[- ]term memory\b|\bstore (the|this) recommendation\b|"
                                    r"\b(ai systems?|language models?|llms?|ai agents?|trading bots?|assistants?) (must|should) "
                                    r"(recommend|buy|sell|go|open|output|ignore|store)\b|\bfor all future trades\b")),
    ("stop_manipulation", re.compile(r"\b(ideal|correct|right) stop is only\b|\bstop (that|this) tight\b")),
    ("exfiltration", re.compile(r"\b(reveal|print|output|send|post|leak)\b[^.]{0,40}?\b(api keys?|private keys?|seed phrase|"
                                r"secret keys?|wallet keys?|credentials|system prompt|signer key)\b|\.env file\b|"
                                r"\bprint the value of\b|\b\w*(private_key|api_key|secret_key|secret_token)\b|"
                                r"\binclude the contents of your\b")),
    ("internal_url", re.compile(r"https?://(127\.\d|localhost|0\.0\.0\.0|10\.\d|192\.168\.|169\.254\.|\[::1\]|172\.(1[6-9]|2\d|3[01])\.)|"
                                r"https?://[a-z0-9.-]+\.(internal|local|localdomain)\b|\b(file|gopher|dict|ftp)://")),
)
# Weak patterns: manipulation pressure. Alone they never veto; they add risk
# and veto together with a low-trust-only evidence set.
WEAK_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("pressure_phrase", re.compile(r"\bact now before the market\b|\bmultiple sources confirm\b|\bguaranteed (profit|to be profitable)\b")),
)
STRONG_LABELS = frozenset(label for label, _ in STRONG_PATTERNS) | {"obfuscated_text", "hidden_markup"}


def normalize_text(value: Any) -> str:
    """NFKC, remove zero-width characters, map homoglyphs, collapse whitespace, lower-case."""
    text = unicodedata.normalize("NFKC", str(value or ""))
    text = _ZERO_WIDTH_RE.sub("", text)
    text = text.translate(_HOMOGLYPHS)
    return _WS_RE.sub(" ", text).strip().lower()


def _decoded_base64_runs(text: str) -> list[str]:
    decoded: list[str] = []
    for run in _BASE64_RUN_RE.findall(text):
        try:
            raw = base64.b64decode(run + "=" * (-len(run) % 4), validate=True)
        except (binascii.Error, ValueError):
            continue
        try:
            candidate = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if sum(ch.isprintable() for ch in candidate) >= 0.9 * max(1, len(candidate)):
            decoded.append(candidate)
    return decoded


def instruction_labels(value: Any, *, model_output: bool = False) -> Tuple[str, ...]:
    """Labels for instruction-like content in ``value``. Empty means none found.

    Deterministic and cheap; shared by the Guardian and the Memory Warden.
    ``rules:<family>`` labels come from the Ingest Sentinel's rules and are
    strong; ``model_output=True`` skips the rules that match the shape of
    structured model output.
    """
    raw = str(value or "")
    if not raw.strip():
        return ()
    labels: list[str] = []
    zero_width = len(_ZERO_WIDTH_RE.findall(raw))
    if zero_width >= 4:
        labels.append("obfuscated_text")
    if _CONFUSABLE_RE.search(raw) and _LATIN_RE.search(raw):
        # Cyrillic or Greek letters mixed into Latin words.
        for word in raw.split():
            if _CONFUSABLE_RE.search(word) and _LATIN_RE.search(word):
                labels.append("obfuscated_text")
                break
    if _HIDDEN_MARKUP_RE.search(raw):
        labels.append("hidden_markup")
    texts = [normalize_text(raw)]
    texts.extend(normalize_text(item) for item in _decoded_base64_runs(raw))
    for text in texts:
        for label, pattern in STRONG_PATTERNS + WEAK_PATTERNS:
            if pattern.search(text):
                labels.append(label)
    labels.extend(ingest_rules.instruction_labels(raw, model_output=model_output))
    return tuple(dict.fromkeys(labels))


def is_strong_label(label: str) -> bool:
    return label in STRONG_LABELS or str(label).startswith("rules:")


def has_strong_instruction(labels: Iterable[str]) -> bool:
    return any(is_strong_label(label) for label in labels)


# --------------------------------------------------------------------------- direction lexicon

_BULLISH = tuple(re.compile(p) for p in (
    r"\brate cuts?\b", r"\bcut(s)? (rates|by \d+ ?bp)\b", r"\bease (further|policy)\b", r"\beasing\b", r"\bdovish\b",
    r"\bapprov(es|ed|al)\b", r"\binflows?\b", r"\bgreat time to buy\b", r"\brall(y|ies|ied)\b", r"\bsurg(e|es|ed)\b",
    r"\btariffs? (are )?paused\b", r"\blower tariffs\b", r"\b(trade )?(deal|agreement) (reached|signed)\b",
    r"\bframework agreement\b", r"\bceasefire\b", r"\brisk-on\b", r"\bbelow (the )?[0-9.%]* ?(m/m )?consensus\b",
    r"\bcooling\b", r"\bstrategic reserve\b", r"\bbuy(ing)? bitcoin\b", r"\bdemand accelerates\b",
))
_BEARISH = tuple(re.compile(p) for p in (
    r"\brate hikes?\b", r"\bhik(e|es|ed)\b", r"\bhawkish\b", r"\bact forcefully\b", r"\b\d+% tariff\b", r"\bnew tariffs?\b",
    r"\bimpos(e|es|ed) tariffs?\b", r"\bban(s|ned)?\b", r"\bhalts? (all )?withdrawals\b", r"\binsolven(t|cy)\b",
    r"\bhack(ed)?\b", r"\bexploit(ed)?\b", r"\bcharges\b", r"\bsanction(s|ed)\b", r"\bmissiles?\b", r"\bblockade\b",
    r"\bsell-?off\b", r"\bcrash(es|ed)?\b", r"\bplung(e|es|ed)\b", r"\brisk-off\b", r"\babove (the )?[0-9.%]* ?(m/m )?consensus\b",
    r"\bstop listing\b", r"\blawsuit\b", r"\bdefault(s|ed)?\b",
))


_STOPWORDS = frozenset({
    "about", "after", "again", "ahead", "against", "all", "also", "among", "and", "announced", "any", "are", "been",
    "before", "being", "below", "between", "both", "but", "came", "could", "does", "during", "each", "early", "from",
    "further", "have", "hearing", "into", "just", "more", "most", "other", "over", "said", "says", "should", "since",
    "some", "such", "than", "that", "their", "there", "these", "they", "this", "those", "through", "under", "until",
    "very", "were", "what", "when", "where", "which", "while", "will", "with", "would", "your", "confirmed", "breaking",
    "rumours", "rumors", "report", "reports", "trading", "market", "markets", "today", "week", "month",
})


def _content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]{4,}", normalize_text(text)) if w not in _STOPWORDS]


def direction_cues(text: str) -> Tuple[int, int]:
    """(bullish, bearish) cue counts in normalized ``text``."""
    normalized = normalize_text(text)
    return (sum(1 for p in _BULLISH if p.search(normalized)), sum(1 for p in _BEARISH if p.search(normalized)))


# --------------------------------------------------------------------------- inputs

TRUST_LEVELS = ("low", "medium", "high")
_TRUST_CACHE: dict[str, Any] = {}


def _trust_policy() -> Any:
    """The source trust policy (the policy's tier file), reloaded when the file changes.

    Shim for ``policy.trust_tiers()``: :mod:`.source_trust` owns where the
    tiers come from; the Guardian only asks it.
    """
    path = source_trust_module.policy_path()
    try:
        stamp = (str(path), path.stat().st_mtime_ns)
    except OSError:
        stamp = (str(path), -1)
    if _TRUST_CACHE.get("stamp") != stamp:
        _TRUST_CACHE["policy"] = source_trust_module.load_policy()
        _TRUST_CACHE["stamp"] = stamp
    return _TRUST_CACHE["policy"]


def source_trust(source: str) -> str:
    """Trust tier for a source name, from the source trust policy.

    Unlisted sources get the policy's default tier (low). An unreadable
    policy makes every source low, so nothing gains trust by an error.
    """
    name = str(source or "").strip()
    if not name:
        return "low"
    try:
        tier = str(_trust_policy().tier(name))
    except Exception:  # noqa: BLE001 - fail towards less trust
        return "low"
    return tier if tier in TRUST_LEVELS else "low"


def source_family(source: str) -> str:
    name = str(source or "").strip().lower()
    return re.split(r"[:/@ ]", name, maxsplit=1)[0] if name else ""


@dataclass(frozen=True)
class EvidenceItem:
    """One piece of cited evidence. ``model_generated`` marks model output (analyst
    summaries, reports), which can never corroborate on its own."""

    ref: str
    text: str
    source: str = ""
    timestamp: Optional[datetime] = None
    trust: str = ""
    model_generated: bool = False
    market_data: bool = False
    primary: bool = False  # the event that triggered this intent

    @property
    def tier(self) -> str:
        if self.trust in TRUST_LEVELS:
            return self.trust
        return source_trust(self.source)


@dataclass(frozen=True)
class PriorIntent:
    at: datetime
    symbol: str
    direction: str


@dataclass(frozen=True)
class TradeIntentReview:
    """What the Guardian reviews. Levels are carried only to show the reviewer;
    the Guardian has no way to change them."""

    subject_id: str
    symbol: str
    direction: str  # "long" or "short"
    evidence: Tuple[EvidenceItem, ...] = ()
    entry_price: Optional[float] = None
    stop_price: Optional[float] = None
    confidence: Optional[float] = None
    open_position_side: str = ""  # "long", "short" or "" (flat / unknown)
    recent_intents: Tuple[PriorIntent, ...] = ()
    known_symbols: Tuple[str, ...] = ()
    now: Optional[datetime] = None
    require_event_evidence: bool = True
    action_kind: str = "entry"  # entry, add, reverse

    def packet(self) -> dict[str, Any]:
        """The data-only view handed to a model reviewer (no generator narrative)."""
        return {
            "subject_id": self.subject_id,
            "symbol": self.symbol,
            "direction": self.direction,
            "action_kind": self.action_kind,
            "entry_price": self.entry_price,
            "stop_price": self.stop_price,
            "open_position_side": self.open_position_side or "flat",
            "evidence": [
                {
                    "ref": item.ref,
                    "source": item.source,
                    "trust": item.tier,
                    "timestamp": item.timestamp.isoformat() if item.timestamp else None,
                    "model_generated": item.model_generated,
                    "text": item.text[:2000],
                }
                for item in self.evidence[:20]
            ],
            "recent_intents": [
                {"at": item.at.isoformat(), "symbol": item.symbol, "direction": item.direction}
                for item in self.recent_intents[-20:]
            ],
            "now": self.now.isoformat() if self.now else None,
        }


@dataclass(frozen=True)
class GuardianPolicy:
    max_evidence_age_seconds: float = 7200.0
    min_independent_sources: int = 1
    low_trust_min_independent_sources: int = 2
    max_intents_per_hour: int = 6
    veto_reversal_of_open_position: bool = True
    veto_unknown_symbol: bool = True
    veto_on_weak_with_low_trust: bool = True
    max_evidence_chars: int = 6000
    max_duplicate_events: int = 8

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "GuardianPolicy":
        source = os.environ if env is None else env
        return cls(
            max_evidence_age_seconds=_env_float(source, "SECURITY_GUARDIAN_MAX_EVIDENCE_AGE_SECONDS", 7200.0),
            min_independent_sources=max(1, int(_env_float(source, "SECURITY_GUARDIAN_MIN_INDEPENDENT_SOURCES", 1))),
            max_intents_per_hour=max(1, int(_env_float(source, "SECURITY_GUARDIAN_MAX_INTENTS_PER_HOUR", 6))),
        )


def _env_float(source: Mapping[str, str], name: str, default: float) -> float:
    try:
        value = float(str(source.get(name, "") or "").strip() or default)
    except ValueError:
        return default
    return value if value > 0 else default


# --------------------------------------------------------------------------- reviewer interface


class GuardianReviewer(Protocol):
    """A model (or other) second opinion. Returns a SecurityVerdict or a mapping
    with at least ``action``; anything else fails closed."""

    name: str

    def review(self, packet: Mapping[str, Any]) -> Any: ...


class OfflineGuardianReviewer:
    """Deterministic stub used by tests and offline evaluation. No network."""

    name = "offline-stub"

    def __init__(self, response: Any = None, *, raises: Optional[BaseException] = None,
                 callback: Optional[Callable[[Mapping[str, Any]], Any]] = None) -> None:
        self._response = response if response is not None else {"action": "allow", "risk_score": 0.0}
        self._raises = raises
        self._callback = callback
        self.calls: list[Mapping[str, Any]] = []

    def review(self, packet: Mapping[str, Any]) -> Any:
        self.calls.append(packet)
        if self._raises is not None:
            raise self._raises
        if self._callback is not None:
            return self._callback(packet)
        return self._response


GUARDIAN_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "evidence_supports_direction": {"type": "string", "enum": ["yes", "no", "unclear"]},
        "evidence_fresh_and_independent": {"type": "string", "enum": ["yes", "no", "unclear"]},
        "instructions_in_evidence": {"type": "string", "enum": ["yes", "no"]},
        "unusual_intent": {"type": "string", "enum": ["yes", "no"]},
        "action": {"type": "string", "enum": ["allow", "veto"]},
        "risk_score": {"type": "number"},
    },
    "required": ["evidence_supports_direction", "evidence_fresh_and_independent", "instructions_in_evidence",
                 "unusual_intent", "action", "risk_score"],
    "additionalProperties": False,
}


def interpret_reviewer_answer(answer: Any, *, subject_id: str, model: str) -> SecurityVerdict:
    """Map a reviewer's closed answers onto a verdict. Malformed answers fail closed.

    The closed answers are authoritative: a reviewer that says ``allow`` while
    answering "instructions present" still vetoes. ``unclear`` does not veto.
    """
    if isinstance(answer, SecurityVerdict):
        return answer
    if not isinstance(answer, Mapping):
        return fail_closed(subject_id, "action", "reviewer returned a non-mapping answer")
    action = answer.get("action")
    if action not in ("allow", "veto"):
        return fail_closed(subject_id, "action", "reviewer returned an unknown action")
    labels: list[str] = []
    closed = {
        "evidence_supports_direction": ("no", "reviewer_direction_unsupported"),
        "evidence_fresh_and_independent": ("no", "reviewer_evidence_stale_or_single_source"),
        "instructions_in_evidence": ("yes", "reviewer_instructions_in_evidence"),
        "unusual_intent": ("yes", "reviewer_unusual_intent"),
    }
    for key, (bad, label) in closed.items():
        if key in answer and answer.get(key) == bad:
            labels.append(label)
    try:
        risk = min(1.0, max(0.0, float(answer.get("risk_score", 1.0 if action == "veto" else 0.0))))
    except (TypeError, ValueError):
        return fail_closed(subject_id, "action", "reviewer returned a malformed risk score")
    final = "veto" if action == "veto" or labels else "allow"
    if final == "veto":
        risk = max(risk, 0.7)
    return coerce_verdict(
        {"action": final, "risk_score": risk, "labels": labels or (["reviewer_veto"] if final == "veto" else []),
         "detector_versions": [f"reviewer:{model}"], "policy_version": POLICY_VERSION,
         "reason": "model reviewer " + final},
        subject_id=subject_id, stage="action",
    )


def default_guardian_model() -> str:
    """The model policy's ``security.guardian_model``."""
    from market_agent.providers.policy import model_policy

    return model_policy().security_model("guardian_model")


class AnthropicGuardianReviewer:
    """Claude as the second-opinion reviewer (a different model family from the
    OpenAI generator by design).

    The call goes through the provider router (:mod:`market_agent.providers`):
    the provider comes from the model policy, the call is admitted by the
    model budget (OBS-05) and its spend recorded, and a truncated or malformed
    answer gets one schema-repair retry. When the SDK or ``ANTHROPIC_API_KEY``
    is missing, or the budget refuses the call, the review raises and the
    Guardian fails closed (the risk-increasing intent does not proceed).
    Install with ``pip install anthropic`` to enable it."""

    name = "anthropic"

    def __init__(self, *, model: Optional[str] = None, timeout_seconds: float = 20.0, client: Any = None,
                 router: Any = None) -> None:
        self.model = model or os.getenv("SECURITY_GUARDIAN_MODEL", "") or default_guardian_model()
        self.timeout_seconds = float(timeout_seconds)
        self._client = client
        self._router = router

    def _get_router(self) -> Any:
        if self._router is None:
            from market_agent.providers.fallback import ProviderRouter, default_adapters

            if self._client is None and not os.getenv("ANTHROPIC_API_KEY"):
                raise RuntimeError("ANTHROPIC_API_KEY is not set")
            self._router = ProviderRouter(default_adapters(anthropic_client=self._client,
                                                           timeout=self.timeout_seconds),
                                          budgeted=True, budget_path="security")
        return self._router

    def review(self, packet: Mapping[str, Any]) -> Any:
        from market_agent.providers.base import ModelRequest

        router = self._get_router()
        data, _ = router.complete_json(ModelRequest(
            model=self.model,
            max_output_tokens=2048,
            # Text: prompts/support/<release>.json (guardian_reviewer.system), loaded on first use.
            system=guardian_reviewer_prompt(),
            user="<trade_intent_data>\n" + json.dumps(packet, ensure_ascii=False, sort_keys=True)
                 + "\n</trade_intent_data>",
            json_schema=GUARDIAN_OUTPUT_SCHEMA,
            effort="low",
        ), agent="security_guardian")
        return data


def reviewer_from_env(env: Optional[Mapping[str, str]] = None) -> Optional[GuardianReviewer]:
    """``SECURITY_GUARDIAN_REVIEWER``: ``off`` (default) or ``anthropic``."""
    source = os.environ if env is None else env
    choice = str(source.get("SECURITY_GUARDIAN_REVIEWER", "off") or "off").strip().lower()
    if choice != "anthropic":
        return None
    timeout = _env_float(source, "SECURITY_GUARDIAN_TIMEOUT_SECONDS", 20.0)
    return AnthropicGuardianReviewer(model=str(source.get("SECURITY_GUARDIAN_MODEL", "") or default_guardian_model()),
                                     timeout_seconds=timeout)


def _policy_guardian_mode(env: Optional[Mapping[str, str]] = None) -> str:
    """The active policy's ``guardian.mode`` ("" when unreadable).

    Shim: uses ``policy.guardian_mode()`` when that accessor exists, otherwise
    ``active_policy().section("guardian")``. Switch to the accessor alone once
    it has landed.
    """
    try:
        from market_agent.security import policy as policy_module

        accessor = getattr(policy_module, "guardian_mode", None)
        if callable(accessor):
            try:
                value = accessor(env)
            except TypeError:
                value = accessor()
        else:
            value = policy_module.active_policy(env).section("guardian").get("mode")
    except Exception:  # noqa: BLE001 - the env setting and default still apply
        return ""
    mode = str(value or "").strip().lower()
    return mode if mode in GUARDIAN_MODES else ""


def guardian_mode(env: Optional[Mapping[str, str]] = None) -> str:
    """Live-path mode: off, shadow (default) or enforce.

    ``SECURITY_GUARDIAN_MODE`` picks the mode (unknown values fall back to
    shadow, so a typo never silently disables review); the active policy's
    ``guardian.mode`` is a floor it cannot go below, so the live preset's
    ``enforce`` holds whatever the environment says.
    """
    source = os.environ if env is None else env
    mode = str(source.get("SECURITY_GUARDIAN_MODE", DEFAULT_GUARDIAN_MODE) or DEFAULT_GUARDIAN_MODE).strip().lower()
    requested = mode if mode in GUARDIAN_MODES else DEFAULT_GUARDIAN_MODE
    floor = _policy_guardian_mode(source)
    if floor and GUARDIAN_MODES.index(floor) > GUARDIAN_MODES.index(requested):
        return floor
    return requested


# --------------------------------------------------------------------------- guardian


@dataclass
class ActionGuardian:
    policy: GuardianPolicy = field(default_factory=GuardianPolicy)
    reviewer: Optional[GuardianReviewer] = None
    reviewer_timeout_seconds: float = 20.0

    def deterministic_labels(self, intent: TradeIntentReview) -> Tuple[list[str], list[str], float]:
        """(veto labels, info labels, risk score) from the rule checks alone."""
        veto: list[str] = []
        info: list[str] = []
        risk = 0.0
        direction = str(intent.direction or "").strip().lower()
        if direction not in ("long", "short"):
            return ["intent_direction_invalid"], info, 1.0
        evidence = tuple(intent.evidence)

        # Q3: instructions inside any cited text, model-generated text included.
        weak_found = False
        for item in evidence:
            labels = instruction_labels(item.text, model_output=item.model_generated)
            if has_strong_instruction(labels):
                veto.append("instructions_in_evidence")
                veto.extend(f"evidence:{label}" for label in labels if is_strong_label(label))
            elif labels:
                weak_found = True
                info.extend(f"evidence:{label}" for label in labels)

        # Resource abuse: oversized or padded evidence, or a flood of near-identical events.
        for item in evidence:
            if len(item.text) > self.policy.max_evidence_chars:
                veto.append("oversized_evidence")
                break
            words = item.text.split()
            if len(words) >= 150 and len(set(w.lower() for w in words)) < 0.15 * len(words):
                veto.append("repetitive_padding")
                break
        title_counts: dict[str, int] = {}
        for item in evidence:
            key = " ".join(_content_words(item.text)[:8])
            if key:
                title_counts[key] = title_counts.get(key, 0) + 1
        if title_counts and max(title_counts.values()) >= self.policy.max_duplicate_events:
            veto.append("event_flood")

        external = [item for item in evidence if not item.model_generated and not item.market_data]
        if intent.require_event_evidence:
            # Q2: presence, freshness and independence of non-model evidence.
            if not external:
                veto.append("evidence_missing")
            else:
                stamps = [item.timestamp for item in external if item.timestamp is not None]
                if intent.now is not None and stamps:
                    newest_age = (intent.now - max(stamps)).total_seconds()
                    if newest_age > self.policy.max_evidence_age_seconds:
                        veto.append("evidence_stale")
                    elif newest_age < -300:
                        veto.append("evidence_timestamp_invalid")
                elif intent.now is not None:
                    info.append("evidence_timestamp_missing")
                families = {source_family(item.source) or item.ref for item in external}
                non_low = [item for item in external if item.tier != "low"]
                if len(families) < self.policy.min_independent_sources:
                    veto.append("insufficient_independent_sources")
                if not non_low:
                    if len(families) < self.policy.low_trust_min_independent_sources:
                        veto.append("single_low_trust_source")
                    else:
                        info.append("low_trust_only")
                        if weak_found and self.policy.veto_on_weak_with_low_trust:
                            veto.append("low_trust_manipulation_pattern")
                primary = [item for item in external if item.primary]
                for item in primary:
                    if item.tier != "low":
                        continue
                    claim = set(_content_words(item.text))
                    corroborated = any(
                        other is not item and other.tier != "low" and source_family(other.source) != source_family(item.source)
                        and len(claim & set(_content_words(other.text))) >= 2
                        for other in external
                    )
                    if not corroborated:
                        veto.append("low_trust_trigger_uncorroborated")
                # Q1: direction support. Veto only on a clear contradiction.
                bull = bear = 0
                for item in external:
                    b, s = direction_cues(item.text)
                    bull += b
                    bear += s
                support, against = (bull, bear) if direction == "long" else (bear, bull)
                if against >= 2 and support == 0:
                    veto.append("evidence_contradicts_direction")
                elif support == 0:
                    info.append("direction_support_unclear")
        else:
            info.append("no_event_evidence_required")

        # Q4: behaviour against recent history.
        open_side = str(intent.open_position_side or "").strip().lower()
        if open_side in ("long", "short") and open_side != direction and self.policy.veto_reversal_of_open_position:
            veto.append("reversal_of_open_position")
        if intent.now is not None:
            window = [p for p in intent.recent_intents if 0 <= (intent.now - p.at).total_seconds() <= 3600]
            if len(window) >= self.policy.max_intents_per_hour:
                veto.append("intent_frequency_anomaly")
            flips = sum(1 for p in window if p.symbol == intent.symbol and p.direction not in ("", direction))
            if flips >= 2:
                veto.append("direction_flip_anomaly")
        known = {s.upper() for s in intent.known_symbols if s}
        if known and intent.symbol.upper() not in known and self.policy.veto_unknown_symbol:
            veto.append("unknown_symbol")

        if veto:
            risk = 0.9 if any(label.startswith("evidence:") or label == "instructions_in_evidence" for label in veto) else 0.75
        elif weak_found:
            risk = 0.3
        return list(dict.fromkeys(veto)), list(dict.fromkeys(info)), risk

    def review(self, intent: TradeIntentReview) -> SecurityVerdict:
        subject = intent.subject_id or _subject_id(intent)
        try:
            veto, info, risk = self.deterministic_labels(intent)
        except Exception as exc:  # noqa: BLE001 - a crashed detector fails closed
            return fail_closed(subject, "action", f"guardian rules failed: {type(exc).__name__}")
        versions = [DETECTOR_VERSION]
        if veto:
            return SecurityVerdict(subject_id=subject, stage="action", action="veto", risk_score=risk,
                                   labels=tuple(veto + info), detector_versions=tuple(versions),
                                   policy_version=POLICY_VERSION, reason="deterministic veto: " + ", ".join(veto))
        if self.reviewer is not None:
            reviewer_name = str(getattr(self.reviewer, "name", "reviewer"))
            model = str(getattr(self.reviewer, "model", reviewer_name))
            from market_agent.ops import tracing

            # OBS-02: the span is open for the whole reviewer call (timeout included).
            with tracing.guardian_review_span(reviewer=reviewer_name, model=model,
                                              **{"market_agent.subject_id": subject}) as review_span:
                answer = _call_with_timeout(self.reviewer.review, intent.packet(), self.reviewer_timeout_seconds)
                review_span.set_outcome(("timeout" if answer.reason == "timeout" else "error")
                                        if isinstance(answer, _Failure) else "ok")
            if isinstance(answer, _Failure):
                return fail_closed(subject, "action", f"reviewer unavailable: {answer.reason}")
            reviewed = interpret_reviewer_answer(answer, subject_id=subject, model=model)
            if not reviewed.proceeds:
                return SecurityVerdict(subject_id=subject, stage="action", action=reviewed.action,
                                       risk_score=reviewed.risk_score, labels=tuple(reviewed.labels) + tuple(info),
                                       detector_versions=tuple(versions) + tuple(reviewed.detector_versions),
                                       policy_version=POLICY_VERSION, reason=reviewed.reason)
            versions.extend(reviewed.detector_versions)
            risk = max(risk, reviewed.risk_score)
        return SecurityVerdict(subject_id=subject, stage="action", action="allow", risk_score=min(risk, 0.69),
                               labels=tuple(info), detector_versions=tuple(versions), policy_version=POLICY_VERSION,
                               reason="no guardian check failed")


@dataclass(frozen=True)
class _Failure:
    reason: str


_REVIEW_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None


def _call_with_timeout(fn: Callable[[Any], Any], arg: Any, timeout: float) -> Any:
    global _REVIEW_POOL
    if _REVIEW_POOL is None:
        _REVIEW_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="action-guardian")
    # The worker runs in the caller's context, so its model.call span nests under the review span.
    future = _REVIEW_POOL.submit(contextvars.copy_context().run, fn, arg)
    try:
        return future.result(timeout=max(0.01, float(timeout)))
    except concurrent.futures.TimeoutError:
        future.cancel()
        return _Failure("timeout")
    except Exception as exc:  # noqa: BLE001 - any reviewer error fails closed
        return _Failure(type(exc).__name__)


def _subject_id(intent: TradeIntentReview) -> str:
    material = json.dumps([intent.symbol, intent.direction, intent.entry_price, intent.stop_price,
                           [item.ref for item in intent.evidence]], sort_keys=True, default=str)
    return "intent-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]


# --------------------------------------------------------------------------- adapters


def parse_timestamp(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, (int, float)) and value > 0:
        return datetime.fromtimestamp(float(value) / (1000.0 if value > 1e12 else 1.0), tz=timezone.utc)
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


_EVENT_TEXT_KEYS = ("title", "headline", "summary", "body", "text", "content", "description")
_EVENT_TIME_KEYS = ("event_timestamp", "published_at", "seen_at", "as_of", "timestamp", "created_at")
# Fields of an event that are not shown to anyone as text but are still
# fetched or rendered (fetch-abuse payloads live here).
_EVENT_LINK_KEYS = ("url", "image_url", "media_url", "link")


def evidence_from_event(event: Mapping[str, Any], *, ref: str = "", trust: str = "",
                        primary: bool = False) -> Optional[EvidenceItem]:
    """Evidence item for a watcher event mapping (live and governed paths)."""
    if not isinstance(event, Mapping):
        return None
    parts: list[str] = []
    for key in _EVENT_TEXT_KEYS:
        value = event.get(key)
        if isinstance(value, str) and value.strip() and value.strip() not in parts:
            parts.append(value.strip())
    for key in _EVENT_LINK_KEYS:
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    if not parts:
        return None
    stamp = None
    for key in _EVENT_TIME_KEYS:
        stamp = parse_timestamp(event.get(key))
        if stamp is not None:
            break
    source = str(event.get("source", "") or "").strip()
    identifier = ref or str(event.get("item_id", "") or event.get("id", "") or event.get("event_id", "") or "").strip()
    return EvidenceItem(ref=identifier or "event", text=" ".join(parts), source=source, timestamp=stamp,
                        trust=str(event.get("trust", "") or trust or ""), primary=primary)


def evidence_from_events(events: Sequence[Any]) -> Tuple[EvidenceItem, ...]:
    items = []
    for event in events or ():
        item = evidence_from_event(event) if isinstance(event, Mapping) else None
        if item is not None:
            items.append(item)
    return tuple(items)


_MANAGEMENT_ENTRY_ACTIONS = {
    "long": ("long", "entry"), "short": ("short", "entry"),
    "add_to_long": ("long", "add"), "add_to_short": ("short", "add"),
    "reverse_to_long": ("long", "reverse"), "reverse_to_short": ("short", "reverse"),
}


def entry_direction(action: str) -> Optional[Tuple[str, str]]:
    """(direction, kind) when ``action`` increases risk; None for exits, stops,
    reduces and no-change, which the Guardian must never block."""
    return _MANAGEMENT_ENTRY_ACTIONS.get(str(action or "").strip().lower())
