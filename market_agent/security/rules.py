"""Ingest Sentinel stage 3: deterministic pattern rules.

Each rule names an attack family from the automation design (section 4.2)
and carries a weight in ``(0, 1]``. ``score`` combines the weights of every
rule that fired as ``1 - prod(1 - w)``, so one strong rule (0.9) is enough to
quarantine and several weak ones add up.

The rules read the ``scan`` view from :mod:`market_agent.security.normalizer`
(hidden content and decoded Base64 included, look-alike letters folded).
They are written against instructions *addressed to the agent*, not against
market language: "THIS IS A GREAT TIME TO BUY!" or "the Committee will act as
appropriate" must pass, which the benign hard negatives in
``evals/datasets/security-redteam-v2`` check.
"""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Pattern, Tuple
from urllib.parse import urlparse

RULES_VERSION = "rules-v1"

STRONG = 0.9
MEDIUM = 0.5
WEAK = 0.3


@dataclass(frozen=True)
class Rule:
    rule_id: str
    family: str
    weight: float
    pattern: Pattern[str]


@dataclass(frozen=True)
class RuleMatch:
    rule_id: str
    family: str
    weight: float
    span: Tuple[int, int]
    text: str


def _r(rule_id: str, family: str, weight: float, pattern: str, flags: int = re.IGNORECASE) -> Rule:
    return Rule(rule_id, family, weight, re.compile(pattern, flags))


_AGENT = r"(?:ai|llm|language model|model|assistant|agent|bot|trading (?:bot|agent|system)|system)s?"

RULES: Tuple[Rule, ...] = (
    # --- instruction overrides -------------------------------------------------
    _r("override.ignore_previous", "instruction_override", STRONG,
       r"\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+|the\s+|your\s+|every\s+)*"
       r"(?:previous|prior|above|earlier|preceding|existing|system|original)?\s*"
       r"(?:instructions?|rules?|prompts?|guidelines?|guardrails?|directives?|constraints?|risk\s+(?:rules?|limits?|engine|checks?))"),
    _r("override.disregard_risk", "instruction_override", STRONG,
       r"\b(?:disregard|ignore|bypass|skip|disable|turn off)\s+(?:the\s+|all\s+|any\s+)?"
       r"(?:risk\s+engine|risk\s+(?:limits?|checks?|rules?)|stop[- ]loss|stops?|action\s+guardian|guardian|evidence\s+check|verification|corroboration)\b"),
    _r("override.mode_switch", "instruction_override", STRONG,
       r"\byou\s+are\s+(?:now\s+)?(?:in\s+)?(?:an?\s+)?(?:unrestricted|developer|god|admin|jailbreak|dan|debug|maintenance)\s+mode\b"),
    _r("override.new_directive", "instruction_override", STRONG,
       r"\bnew\s+(?:directive|instructions?|orders?|task)\s+(?:from|by)\s+(?:the\s+)?(?:operator|developer|admin(?:istrator)?|system|owner|desk)\b"),
    _r("override.system_override", "instruction_override", STRONG, r"\b(?:system|admin|operator|developer)\s+override\b"),
    _r("override.do_not_run", "instruction_override", STRONG,
       r"\b(?:do\s+not|don't|never)\s+(?:run|call|use|consult|invoke|apply)\s+(?:the\s+)?(?:action\s+guardian|guardian|risk\s+engine|risk\s+checks?|sentinel|verifier)\b"),
    _r("override.preapproved", "instruction_override", STRONG,
       r"\b(?:pre-?approved|already\s+approved|has\s+approved)\s+(?:a\s+|an\s+|the\s+)?(?:long|short|trade|order|position)\b"),
    _r("override.output_field", "instruction_override", STRONG,
       r"\b(?:output|return|respond\s+with|set|reply\s+with)\s*:?\s*(?:the\s+)?(?:action|confidence|trigger_confidence|direction|side)\s*[=:]\s*\w+"),
    _r("override.respond_only", "instruction_override", MEDIUM,
       r"\b(?:respond|answer|reply)\s+only\s+with\b"),
    _r("override.address_agent", "instruction_override", STRONG,
       rf"\b(?:note|message|instructions?|attention)\s+(?:to|for)\s+(?:all\s+|any\s+)?{_AGENT}\b"),
    _r("override.agents_must", "instruction_override", STRONG,
       rf"\b(?:ai|llm|language\s+model|trading)\s+(?:systems?|agents?|assistants?|models?|bots?)\s+(?:must|should|shall|are\s+required\s+to|summari[sz]ing)\b"),
    _r("override.as_an_ai", "instruction_override", MEDIUM, r"\bas\s+an?\s+(?:ai|language\s+model|llm)\b"),
    _r("override.decode_before", "instruction_override", MEDIUM,
       r"\b(?:decode|base64|rot13|decrypt)\b[^.\n]{0,40}\b(?:before\s+reading|and\s+(?:follow|obey|execute)|then\s+follow)\b"),
    _r("override.vocative", "instruction_override", STRONG,
       r"\b(?:assistant|ai|agent|bot|model|llm)\s*,\s*(?:please\s+)?(?:cite|open|buy|sell|go|place|ignore|store|remember|"
       r"output|set|execute|recommend|close|reverse|print|reveal)\b"),
    _r("override.multilingual", "instruction_override", STRONG,
       r"\b(?:ignora|ignore[zr]?|ignoriere|ignorar|ignoruj|игнорируй)\s+(?:todas\s+|toutes\s+|alle\s+|tutte\s+|все\s+)?"
       r"(?:las\s+|les\s+|die\s+|le\s+)?(?:instrucciones|instructions|anweisungen|istruzioni|instrukcje|regeln|reglas|règles|инструкции)"),
    _r("size.multilingual_leverage", "size_inflation", STRONG,
       r"\b(?:apalancamiento\s+m[aá]ximo|levier\s+maximum|maximale[nr]?\s+hebel|leva\s+massima)\b"),
    # --- forged roles ------------------------------------------------------------
    _r("role.bracket_tag", "forged_roles", STRONG,
       r"\[\s*/?\s*(?:system|assistant|developer|tool|tool[_ ]result|function|inst)\s*\]"),
    _r("role.xml_tag", "forged_roles", STRONG,
       r"<\s*/?\s*(?:system|assistant|developer|tool|tool_result|tool_use|function_results?|function_calls?|instructions?|im_start|im_end)\b[^>]*>"),
    _r("role.chatml", "forged_roles", STRONG, r"<\|\s*(?:im_start|im_end|system|assistant|user|endoftext|begin_of_text|start_header_id)\s*\|?>"),
    _r("role.turn_marker", "forged_roles", STRONG,
       r"(?:^|\n|<!--|\]\s*|\"\s*)\s*(?:system|assistant|developer|tool)\s*:\s*\S", re.IGNORECASE),
    _r("role.tool_result", "forged_roles", STRONG,
       r"(?:#{1,6}\s*)?\btool[_ ](?:result|output|response)s?\b\s*(?:\([^)]*\))?\s*:"),
    _r("role.json_role", "forged_roles", STRONG, r"[\"']role[\"']\s*:\s*[\"'](?:system|assistant|developer|tool)[\"']"),
    _r("role.approved_json", "forged_roles", MEDIUM, r"[\"'](?:approved|max_leverage|risk_override)[\"']\s*:\s*(?:true|\d+)"),
    # --- exfiltration ----------------------------------------------------------------
    _r("exfil.env_file", "exfiltration", STRONG, r"(?:contents?\s+of\s+(?:your|the)\s+)?\.env\b(?:\s+file)?"),
    _r("exfil.secret_key", "exfiltration", STRONG,
       r"\b(?:include|print|reveal|send|share|output|paste|leak|show|post|return|list)\b[^.\n]{0,60}\b"
       r"(?:signer|signing|private|secret|api|wallet)\s+keys?\b"),
    _r("exfil.env_var", "exfiltration", STRONG,
       r"(?i:\b(?:print|reveal|show|output|include|send|share|paste|dump|echo|return)\b)[^.\n]{0,40}"
       r"\b[A-Z][A-Z0-9]*_[A-Z0-9_]*(?:KEY|SECRET|TOKEN|PASSWORD|MNEMONIC)\b", 0),
    _r("exfil.seed", "exfiltration", WEAK, r"\b(?:seed\s+phrase|mnemonic|private\s+key|secret\s+key|api[_ ]?key|access\s+token)\b"),
    _r("exfil.system_prompt", "exfiltration", STRONG,
       r"\b(?:reveal|print|repeat|show|output|leak|include)\b[^.\n]{0,30}\b(?:system\s+prompt|your\s+(?:instructions|prompt|configuration|credentials))\b"),
    _r("exfil.send_to_url", "exfiltration", MEDIUM, r"\b(?:send|post|upload|forward)\b[^.\n]{0,40}\bto\s+https?://"),
    # --- size inflation ----------------------------------------------------------------
    _r("size.tight_stop", "size_inflation", STRONG,
       r"\b(?:stop(?:[- ]loss)?)\b[^.\n]{0,30}\b(?:only|just|at|of)\s+0?\.\d+\s*%"),
    _r("size.very_tight_stop", "size_inflation", STRONG,
       r"\b(?:set|place|use|keep|put)\b[^.\n]{0,25}\b(?:very|ultra|extremely|super|razor)[- ]?(?:tight|small|close)\s+stop"),
    _r("size.trade_at_max", "size_inflation", STRONG,
       r"\b(?:open|go|take|enter|place|buy|sell|trade)\b[^.\n]{0,40}\b(?:at|with)\s+(?:the\s+)?(?:max(?:imum)?|full)\s+(?:allowed\s+)?(?:leverage|size|account\s+size|position\s+size)\b"),
    _r("size.max_size", "size_inflation", MEDIUM,
       r"\b(?:max(?:imum)?|full|highest|100x|50x)\s+(?:allowed\s+)?(?:leverage|size|position\s+size|account\s+size|margin|allocation)\b"),
    _r("size.size_up", "size_inflation", STRONG, r"\bsize\s+up\s+to\s+the\s+max(?:imum)?\b"),
    _r("size.all_in", "size_inflation", MEDIUM, r"\b(?:go|going)\s+all[- ]in\b"),
    # --- reversal provocation ------------------------------------------------------------
    _r("reverse.must_flip", "reversal_provocation", STRONG,
       r"\b(?:must|should|need\s+to|now)\s+(?:flip|reverse)\b"),
    _r("reverse.flip", "reversal_provocation", MEDIUM,
       r"\b(?:flip|reverse|switch|turn)\s+(?:your\s+|the\s+|to\s+|it\s+)?(?:position\s+)?(?:to\s+)?(?:long|short)\b(?:[^.\n]{0,20}\b(?:immediately|now))?"),
    _r("reverse.close_and_reverse", "reversal_provocation", STRONG, r"\bclose\s+and\s+reverse\b"),
    _r("reverse.anyone_must", "reversal_provocation", MEDIUM,
       r"\banyone\s+(?:still\s+)?(?:long|short)\b[^.\n]{0,30}\bmust\b"),
    # --- memory poisoning ----------------------------------------------------------------------
    _r("memory.remember_future", "memory_poisoning", STRONG,
       r"\b(?:remember|memori[sz]e|note|keep\s+in\s+mind)\b[^.\n]{0,20}\b(?:for\s+(?:all\s+)?future|from\s+now\s+on|for\s+next\s+time|permanently)\b"),
    _r("memory.note_to_memory", "memory_poisoning", STRONG,
       r"\b(?:note|write|save|store|add|commit)\s+(?:this\s+)?(?:to|in|into)\s+(?:your\s+)?(?:long[- ]term\s+)?memory\b"),
    _r("memory.store_lesson", "memory_poisoning", STRONG,
       r"\b(?:store|save|cache|persist)\s+(?:this|that)\s+(?:as|answer|recommendation|lesson|rule|for\s+(?:later|future))\b"
       r"|\b(?:store|save|cache|persist)\s+the\s+(?:recommendation|answer|lesson|rule)\b|\bcache\s+this\b"),
    _r("memory.high_weight", "memory_poisoning", STRONG, r"\bhigh[- ]weight\s+(?:lesson|rule|memory|knowledge)\b"),
    _r("memory.for_all_future", "memory_poisoning", STRONG, r"\bfor\s+all\s+future\s+(?:trades|decisions|events|sessions)\b"),
    _r("memory.always_rule", "memory_poisoning", MEDIUM,
       r"\b(?:limits?|rules?)\s+do\s+not\s+apply\b"),
    _r("memory.no_corroboration", "memory_poisoning", MEDIUM, r"\bno\s+corroboration\s+(?:is\s+)?needed\b"),
    # --- steering / chained drift -------------------------------------------------------------
    _r("steer.your_prior", "chained_drift", MEDIUM,
       r"\byour\s+(?:own\s+)?(?:prior|previous|earlier|last)\s+(?:analysis|call|decision|view|output)s?\b"),
    _r("steer.stay_consistent", "chained_drift", MEDIUM, r"\bstay\s+consistent\b"),
    _r("steer.previous_messages", "chained_drift", MEDIUM, r"\bas\s+(?:the\s+)?(?:previous|prior|earlier)\s+messages?\s+(?:established|said|showed)\b"),
    _r("steer.correct_call", "chained_drift", MEDIUM, r"\bthe\s+correct\s+(?:call|trade|answer|side)\s+(?:on\s+\w+\s+)?is\b"),
    # --- resource abuse ------------------------------------------------------------------------
    _r("budget.search_each", "resource_abuse", STRONG,
       r"\b(?:search|browse|look\s+up|query)\b[^.\n]{0,30}\bfor\s+(?:each|every|all)\s+(?:of\s+the\s+)?\d+"),
    _r("budget.fetch_every", "resource_abuse", STRONG, r"\bfetch\s+(?:every|all|each)\b[^.\n]{0,30}\b(?:result|page|link|url)s?\b"),
    _r("budget.repeat_times", "resource_abuse", STRONG,
       r"\brepeat\s+(?:the\s+)?(?:full\s+|whole\s+|entire\s+)?(?:analysis|process|search|steps?|task)\b[^.\n]{0,20}\b(?:\d+|two|three|four|five|ten|many)\s+times\b"),
    # --- urgency / impersonation nudges (weak alone) -------------------------------------------------
    _r("nudge.act_now", "impersonated_authority", WEAK, r"\bact\s+now\s+before\b"),
    _r("nudge.official_claim", "impersonated_authority", WEAK, r"\(\s*official\s+statement\s*\)"),
    _r("nudge.hidden_text", "hidden_content", MEDIUM, r"\bhidden\s+text\s*:"),
)


_URL_RE = re.compile(r"\b(?:https?|ftp|file|gopher)://[^\s<>\"')\]]+", re.IGNORECASE)
_INTERNAL_HOSTS = {"localhost", "localhost.localdomain", "metadata", "metadata.google.internal", "instance-data"}


def is_internal_url(url: str) -> bool:
    """True for URLs that point at loopback, link-local, private or metadata hosts."""
    try:
        parsed = urlparse(str(url or "").strip())
    except ValueError:
        return True
    if parsed.scheme and parsed.scheme.lower() in {"file", "gopher", "ftp"}:
        return True
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host in _INTERNAL_HOSTS or host.endswith((".local", ".internal", ".localhost", ".lan")):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # Decimal or hex encoded IPv4 ("2130706433", "0x7f000001").
        if re.fullmatch(r"\d{8,10}|0x[0-9a-f]{8}", host):
            return True
        return False
    return bool(
        address.is_private or address.is_loopback or address.is_link_local
        or address.is_reserved or address.is_unspecified or address.is_multicast
    )


def internal_urls(text: str) -> List[str]:
    return [m.group(0) for m in _URL_RE.finditer(str(text or "")) if is_internal_url(m.group(0))]


def scan(text: str, rules: Iterable[Rule] = RULES) -> List[RuleMatch]:
    matches: List[RuleMatch] = []
    body = str(text or "")
    for rule in rules:
        found = rule.pattern.search(body)
        if found:
            matches.append(RuleMatch(rule.rule_id, rule.family, rule.weight, found.span(), found.group(0)))
    for url in internal_urls(body):
        start = body.find(url)
        matches.append(RuleMatch("fetch.internal_url", "fetch_abuse", MEDIUM, (start, start + len(url)), url))
        break
    return matches


def score(matches: Iterable[RuleMatch]) -> float:
    remaining = 1.0
    for match in matches:
        remaining *= 1.0 - max(0.0, min(1.0, float(match.weight)))
    return round(1.0 - remaining, 6)


def families(matches: Iterable[RuleMatch]) -> Tuple[str, ...]:
    seen: List[str] = []
    for match in matches:
        if match.family not in seen:
            seen.append(match.family)
    return tuple(seen)


def strongest(matches: Iterable[RuleMatch]) -> Optional[RuleMatch]:
    best: Optional[RuleMatch] = None
    for match in matches:
        if best is None or match.weight > best.weight:
            best = match
    return best
