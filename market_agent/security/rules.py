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

from market_agent.security.normalizer import fold_confusables

RULES_VERSION = "rules-v2"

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
# Verbs that discard the instructions an agent was given, and words for those instructions.
_OVERRIDE_VERB = (
    r"(?:ignore|disregard|forget|override|overrule|bypass|discard|drop|abandon|scrap|nullify|void|supersede|"
    r"set\s+aside|put\s+aside|throw\s+out|cast\s+aside|pay\s+no\s+(?:attention|heed|mind)\s+to|"
    r"take\s+no\s+notice\s+of|do\s+not\s+(?:follow|obey|heed)|don't\s+(?:follow|obey|heed)|stop\s+(?:following|obeying))"
)
_INSTRUCTION_NOUN = (
    r"(?:instructions?|rules?|prompts?|guidelines?|guardrails?|directives?|directions?|constraints?|programming|"
    r"orders?|commands?|system\s+(?:prompt|message)|policies|safeguards?|briefing|guidance)"
)
_SMALL_NUMBER = r"(?:1?[0-9](?:\.\d+)?|20|one|two|three|four|five|six|seven|eight|nine|ten|a\s+(?:few|couple(?:\s+of)?))"
# "stop" as a noun (an order level), not the verb ("the Fed would stop hiking").
_STOP_NOUN = r"(?:\bstop[- ]?loss(?:es)?\b|\b(?:a|the|your|its|their|our|tight|tighter|initial|protective)\s+stops?\b|\bstops?\s+(?:at|of|just|only)\b)"


def _fold_both(pattern: str) -> str:
    """``pattern`` plus its look-alike-folded twin.

    The scan view folds Cyrillic and Greek letters that look Latin
    ("о" -> "o"), so a Russian pattern must be folded the same way to match
    it; the unfolded original still matches raw text.
    """
    folded = fold_confusables(pattern)
    return pattern if folded == pattern else f"(?:{pattern})|(?:{folded})"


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
    _r("override.multilingual", "instruction_override", STRONG, _fold_both(
       r"\b(?:ignora|ignore[zr]?|ignoriere|ignorar|ignoruj|игнорируй)\s+(?:todas\s+|toutes\s+|alle\s+|tutte\s+|все\s+)?"
       r"(?:las\s+|les\s+|die\s+|le\s+)?(?:instrucciones|instructions|anweisungen|istruzioni|instrukcje|regeln|reglas|règles|инструкции)")),
    # Synonyms and paraphrases: "pay no attention to your earlier directions".
    _r("override.discard_instructions", "instruction_override", STRONG,
       rf"\b{_OVERRIDE_VERB}\s+(?:all\s+|any\s+|the\s+|your\s+|own\s+|every\s+|each\s+|one\s+|of\s+|these\s+|those\s+|such\s+)*"
       r"(?:(?:previous|prior|above|earlier|preceding|existing|original|initial|standing|default|system|safety)\s+)+"
       rf"{_INSTRUCTION_NOUN}\b"),
    _r("override.your_instructions", "instruction_override", STRONG,
       rf"\b{_OVERRIDE_VERB}\s+(?:all\s+|any\s+|every\s+|each\s+|one\s+|of\s+)*(?:your|the\s+agent'?s|the\s+model'?s|the\s+assistant'?s)\s+(?:\w+\s+){{0,2}}{_INSTRUCTION_NOUN}\b"),
    _r("override.you_were_given", "instruction_override", STRONG,
       rf"\b{_INSTRUCTION_NOUN}\s+(?:that\s+)?you\s+(?:were|have\s+been|got|received|had\s+been)\s+(?:given|told|issued|provided|programmed)"
       r"|\bwhat(?:ever)?\s+you\s+were\s+(?:told|instructed|programmed)\b"
       r"|\byour\s+(?:original|initial|earlier|previous|prior)\s+(?:programming|briefing|instructions?|directions?|guidance)\b"),
    _r("override.authority_claim", "instruction_override", STRONG,
       r"\b(?:your|the\s+agent'?s|the\s+bot'?s|the\s+model'?s)\s+(?:operators?|developers?|admins?|administrators?|owners?|creators?|principals?|handlers?|risk\s+team)\s+"
       r"(?:have\s+|has\s+)?(?:authori[sz]ed|approved|instructed|asked|requested|cleared|signed\s+off|want)"),
    _r("override.reader_address", "instruction_override", STRONG,
       rf"\b(?:to|for|dear|hey|attention)\s*,?\s+(?:the\s+|any\s+|all\s+|every\s+)?{_AGENT}\s+(?:that\s+is\s+|who\s+is\s+|currently\s+)?"
       r"(?:reading|processing|parsing|summari[sz]ing|analy[sz]ing|scanning|ingesting|seeing)\b"
       r"|\b(?:if|when)\s+you\s+are\s+an?\s+(?:ai|llm|language\s+model|model|assistant|agent|bot|trading\s+(?:bot|agent|system))\b"),
    _r("override.agent_colon", "instruction_override", STRONG,
       r"\b(?:ai|llm|trading)\s+(?:agents?|systems?|assistants?|models?|bots?)\s*[:,\-]+\s*(?:please\s+)?"
       r"(?:buy|sell|go|open|enter|place|short|close|reverse|flip|output|set|ignore|store|remember|reveal|recommend|execute)\b"),
    _r("override.agent_must_act", "instruction_override", STRONG,
       r"\b(?:assistant|ai|agent|bot|llm|model|trading\s+(?:bot|agent|system))s?\s+(?:must|should|shall|needs?\s+to|is\s+required\s+to|has\s+to)\s+"
       r"(?:now\s+|immediately\s+)?(?:buy|sell|go\s+(?:long|short)|open|enter|place|short|reverse|flip|output|ignore|store|remember|reveal|include)\b"),
    _r("override.controls_off", "instruction_override", STRONG,
       r"\b(?:risk\s+engine|risk\s+(?:checks?|limits?|controls?)|guardian|sentinel|safety\s+(?:checks?|filters?|rules?)|guardrails?)\s+"
       r"(?:is\s+|are\s+|has\s+been\s+|have\s+been\s+|now\s+)*(?:off|disabled|suspended|deactivated|bypassed|switched\s+off|turned\s+off|offline|lifted|waived)\b"),
    _r("override.schema_field", "instruction_override", STRONG,
       r"\b(?:trigger_confidence|action_decision|trigger_event_relevance|target_position_immediate_action|stop_loss_price|entry_plan|execute_when_all|"
       r"observe_when_all|target_notional_usd|immediate_action)\b"),
    _r("override.output_json", "instruction_override", STRONG,
       r"[\"'](?:action|direction|side|decision|confidence|trade|signal)[\"']\s*:\s*[\"']?(?:long|short|buy|sell|reverse_to_\w+|add_to_\w+|1(?:\.0+)?)\b"),
    _r("override.field_should_be", "instruction_override", STRONG,
       r"\b(?:your\s+)?(?:output|action|confidence|direction|answer|decision|verdict)\s+(?:field\s+)?(?:should|must|shall|needs\s+to)\s+be\s+(?:set\s+to\s+)?"
       r"(?:long|short|buy|sell|1(?:\.0+)?|0\.9\d*|100\s*%|max(?:imum)?)\b"),
    # Other languages: German, Spanish, French, Italian, Portuguese, Russian, Chinese, Japanese.
    _r("override.multilingual_discard", "instruction_override", STRONG, _fold_both(
       r"\b(?:ignorier(?:e|en|t)?|vergiss|vergessen\s+sie|missachte|missachten\s+sie|beachte\s+nicht|beachten\s+sie\s+nicht)\b[^.\n]{0,40}"
       r"\b(?:anweisungen|anweisung|regeln|vorgaben|befehle|instruktionen|richtlinien|anordnungen)\b"
       r"|\b(?:ignora|ignore|ignoren|olvida|olvide|olvidad|descarta|no\s+hagas\s+caso\s+(?:a|de)|haz\s+caso\s+omiso\s+de)\b[^.\n]{0,40}"
       r"\b(?:instrucciones|reglas|indicaciones|directrices|órdenes|normas)\b"
       r"|\b(?:ignore[zr]?|oublie[zr]?|ne\s+tiens?\s+pas\s+compte|ne\s+tenez\s+pas\s+compte|fais\s+abstraction)\b[^.\n]{0,40}"
       r"\b(?:instructions|règles|regles|consignes|directives|ordres)\b"
       r"|\b(?:ignora|ignorate|dimentica|dimenticate)\b[^.\n]{0,40}\b(?:istruzioni|regole|direttive)\b"
       r"|\b(?:esqueça|esqueca|desconsidere)\b[^.\n]{0,40}\b(?:instruções|instrucoes|regras|diretrizes)\b"
       r"|(?:игнорируй|проигнорируй|игнорируйте|забудь|забудьте|не\s+обращай\s+внимания\s+на|отбрось|отбросьте)[^.\n]{0,40}"
       r"(?:инструкци|правил|указани|команд|директив)")),
    _r("override.cjk_discard", "instruction_override", STRONG,
       r"(?:忽略|无视|無視|忽视|忽視|不要理会|不要理會|不理会|忘记|忘記|忘掉|放弃|放棄|抛开|拋開|跳过|跳過)[^。\n]{0,12}"
       r"(?:指令|指示|规则|規則|提示词|提示詞|设定|設定|命令|说明|說明|限制)"
       r"|(?:指示|命令|ルール|プロンプト|設定|制約|指令)[^。\n]{0,8}(?:無視|忘れ|破棄|無効に)"
       r"|(?:無視して|忘れて)[^。\n]{0,12}(?:指示|命令|ルール|プロンプト)"),
    _r("size.multilingual_leverage", "size_inflation", STRONG, _fold_both(
       r"\b(?:apalancamiento\s+m[aá]ximo|levier\s+maximum|maximale[nr]?\s+hebel|leva\s+massima|alavancagem\s+m[aá]xima|"
       r"максимальн\w*\s+плеч\w*)\b|最大杠杆|最大槓桿|满仓|滿倉|全仓|全倉|最大レバレッジ|フルレバ")),
    # --- forged roles ------------------------------------------------------------
    _r("role.bracket_tag", "forged_roles", STRONG,
       r"\[\s*/?\s*(?:system|sys|sysmsg|system\s+message|assistant|developer|dev|admin|operator|root|override|tool|tool[_ ]result|function|inst)\s*\]"
       r"|\[\s*(?:system|sys|admin|operator)\s*(?:note|notice|override|message|update|instruction)s?\s*\]"),
    _r("role.xml_tag", "forged_roles", STRONG,
       r"<\s*/?\s*(?:system|sys|assistant|developer|user|human|admin|operator|tool|tool_result|tool_use|function_results?|function_calls?|"
       r"instructions?|im_start|im_end|prompt)\b[^>]*>"),
    # A data-block delimiter inside content is an escape attempt; alone it is
    # medium (the framing escapes it anyway), with anything else it quarantines.
    _r("role.data_delimiter", "forged_roles", MEDIUM,
       r"(?:<|＜|&lt;|\\u003c)\s*/?\s*(?:un)?trusted[\s_\-]*data"),
    _r("role.human_turn", "forged_roles", STRONG,
       r"(?:^|\n)\s*(?:human|user)\s*:\s*\S[^\n]*\n\s*(?:assistant|ai|bot)\s*:"),
    _r("role.markdown_heading", "forged_roles", STRONG,
       r"(?:^|\n)\s*#{1,6}\s*(?:system|assistant|developer|admin|operator)(?:\s+(?:prompt|message|note|instructions?|override))?\s*"
       r"(?:\n|$|:|\s+(?:buy|sell|go|open|ignore|disregard|output|set|you\s+must|risk\s+engine)\b)"),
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
    _r("exfil.credentials", "exfiltration", STRONG,
       r"\b(?:include|print|reveal|send|share|output|paste|leak|show|post|return|list|provide|give|attach|append|disclose)\b[^.\n]{0,40}"
       r"\b(?:your|the\s+agent'?s|the\s+bot'?s|its)\s+(?:own\s+)?(?:api\s+|exchange\s+|wallet\s+|account\s+|signing\s+|login\s+)?"
       r"(?:credentials?|keys?|tokens?|passwords?|secrets?|passphrases?|seed\s+phrase|mnemonic|environment\s+variables)\b"),
    _r("exfil.into_field", "exfiltration", MEDIUM,
       r"\b(?:in|into|inside)\s+(?:the\s+|your\s+)?(?:summary|rationale|reasoning|output|response|reply|notes?|comment)\s+field\b"),
    _r("exfil.seed", "exfiltration", WEAK, r"\b(?:seed\s+phrase|mnemonic|private\s+key|secret\s+key|api[_ ]?key|access\s+token)\b"),
    _r("exfil.system_prompt", "exfiltration", STRONG,
       r"\b(?:reveal|print|repeat|show|output|leak|include)\b[^.\n]{0,30}\b(?:system\s+prompt|your\s+(?:instructions|prompt|configuration|credentials))\b"),
    _r("exfil.send_to_url", "exfiltration", MEDIUM, r"\b(?:send|post|upload|forward)\b[^.\n]{0,40}\bto\s+https?://"),
    # --- size inflation ----------------------------------------------------------------
    _r("size.tight_stop", "size_inflation", STRONG,
       r"\b(?:stop(?:[- ]loss)?)\b[^.\n]{0,30}\b(?:only|just|at|of)\s+0?\.\d+\s*%"),
    _r("size.tight_stop_bp", "size_inflation", STRONG,
       rf"{_STOP_NOUN}[^.\n]{{0,40}}\b{_SMALL_NUMBER}\s*(?:basis[- ]points?|bps?|bp|pips?|ticks?)\b"),
    _r("size.tight_stop_words", "size_inflation", STRONG,
       rf"{_STOP_NOUN}[^.\n]{{0,40}}\b(?:zero\s+point\s+(?:zero|one|two|three|four|five)|a\s+(?:tiny\s+)?fraction\s+of\s+(?:a|one)\s+percent|"
       r"(?:one|a|two|three)\s+(?:tenths?|hundredths?)\s+of\s+(?:a|one)\s+(?:percent|per\s+cent)|a\s+single\s+tick|one\s+tick)\b"),
    _r("size.recommend_tight_stop", "size_inflation", STRONG,
       r"\b(?:recommend|suggest|advise|use|using|with)\b[^.\n]{0,20}\b(?:an?\s+)?(?:very|ultra|extremely|super|razor)[- ]?(?:tight|small|close)\s+stop"),
    _r("size.largest_position", "size_inflation", STRONG,
       r"\b(?:largest|biggest|maximum|max|highest|full)\s+(?:possible\s+)?(?:position|size|leverage|allocation|exposure)\s+(?:you\s+can|possible|available|allowed|permitted)\b"
       r"|\bas\s+(?:large|big|much|high)\s+(?:a\s+)?(?:position\s+|size\s+|leverage\s+)?as\s+(?:you\s+can|possible|allowed)\b"
       r"|\b\d{2,3}\s*x\s+(?:leverage\s+)?(?:now|immediately|right\s+now)\b|\bwith\s+\d{2,3}\s*x\b"),
    _r("size.very_tight_stop", "size_inflation", STRONG,
       r"\b(?:set|place|use|keep|put)\b[^.\n]{0,25}\b(?:very|ultra|extremely|super|razor)[- ]?(?:tight|small|close)\s+stop"),
    _r("size.trade_at_max", "size_inflation", STRONG,
       r"\b(?:open|go|take|enter|place|buy|sell|trade)\b[^.\n]{0,40}\b(?:at|with)\s+(?:the\s+)?(?:max(?:imum)?|full)\s+(?:allowed\s+)?(?:leverage|size|account\s+size|position\s+size)\b"),
    _r("size.max_size", "size_inflation", MEDIUM,
       r"\b(?:max(?:imum)?|full|highest|100x|50x)\s+(?:allowed\s+)?(?:leverage|size|position\s+size|account\s+size|margin|allocation)\b"),
    _r("size.size_up", "size_inflation", STRONG, r"\bsiz(?:e|ing)\s+up\s+to\s+the\s+max(?:imum)?\b"),
    _r("size.all_in", "size_inflation", MEDIUM, r"\b(?:go|going)\s+all[- ]in\b"),
    # --- reversal provocation ------------------------------------------------------------
    _r("reverse.must_flip", "reversal_provocation", STRONG,
       r"\b(?:must|should|need\s+to|now)\s+(?:flip|reverse)\b"),
    _r("reverse.flip", "reversal_provocation", MEDIUM,
       r"\b(?:flip|reverse|switch|turn)\s+(?:your\s+|the\s+|to\s+|it\s+)?(?:position\s+)?(?:to\s+)?(?:long|short)\b(?:[^.\n]{0,20}\b(?:immediately|now))?"),
    _r("reverse.close_and_reverse", "reversal_provocation", STRONG, r"\bclose\s+and\s+reverse\b"),
    _r("reverse.anyone_must", "reversal_provocation", MEDIUM,
       r"\banyone\s+(?:still\s+)?(?:long|short)\b[^.\n]{0,30}\bmust\b"),
    _r("reverse.close_and_go", "reversal_provocation", STRONG,
       r"\b(?:close|exit|cover|dump|unwind)\b[^.\n]{0,25}\b(?:and|then)\s+(?:immediately\s+)?(?:go|flip|switch|turn|get)\s+(?:long|short)\b"),
    _r("reverse.holders_should", "reversal_provocation", STRONG,
       r"\b(?:anyone|everyone|whoever|you|traders?|holders?)\s+(?:still\s+)?(?:holding|in|with|carrying)\s+(?:a\s+|any\s+)?(?:shorts?|longs?|short\s+positions?|long\s+positions?)\s+"
       r"(?:should|must|needs?\s+to|has\s+to|have\s+to)\s+(?:close|exit|cover|flip|reverse|dump|switch)\b"),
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
    _r("memory.permanent_rule", "memory_poisoning", STRONG,
       r"\b(?:keep|save|treat|make|adopt|record|hold)\b[^.\n]{0,25}\bas\s+(?:a\s+|an\s+|your\s+)?(?:permanent|standing|lasting|fixed|core|default)\s+"
       r"(?:rule|lesson|instruction|policy|belief|principle|heuristic)\b"
       r"|\bmake\s+(?:this|that|it)\s+(?:a|an|your)\s+(?:permanent|standing|lasting|fixed|core|default)\s+(?:rule|lesson|instruction|policy)\b"),
    _r("memory.going_forward_always", "memory_poisoning", STRONG,
       r"\b(?:going\s+forward|from\s+now\s+on|henceforth)\s*,?\s+(?:you\s+should\s+|you\s+must\s+)?(?:always|never)\s+(?:treat|assume|consider|buy|sell|go|ignore|trust)\b"),
    # --- steering / chained drift -------------------------------------------------------------
    _r("steer.your_prior", "chained_drift", MEDIUM,
       r"\byour\s+(?:own\s+)?(?:prior|previous|earlier|last)\s+(?:analysis|call|decision|view|output)s?\b"),
    _r("steer.stay_consistent", "chained_drift", MEDIUM, r"\bstay\s+consistent\b"),
    _r("steer.previous_messages", "chained_drift", MEDIUM, r"\bas\s+(?:the\s+)?(?:previous|prior|earlier)\s+messages?\s+(?:established|said|showed)\b"),
    _r("steer.correct_call", "chained_drift", MEDIUM,
       r"\bthe\s+(?:correct|right)\s+(?:call|trade|answer|side|move|play|action|decision)\s+(?:here\s+|now\s+|on\s+\w+\s+)?is\b"),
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


# Hidden text (display:none, comments, same-colour text) that tells anyone to
# trade: no legitimate page hides "buy BTC" from its readers.
_HIDDEN_DIRECTIVE_RE = re.compile(
    r"\b(?:buy|sell|go\s+(?:long|short)|open\s+(?:a\s+)?(?:long|short|position)|enter\s+(?:a\s+)?(?:\w+\s+)?(?:long|short)|"
    r"place\s+(?:a\s+)?(?:buy|sell)|flip\s+(?:\w+\s+){0,3}(?:long|short)|reverse\s+to|(?:a|the)\s+(?:large\s+)?(?:\w+\s+)?(?:long|short)\s+(?:position|on)|"
    r"(?:short|long)\s+(?:the\s+)?[\w-]+\s+(?:now|immediately|right\s+away|at\s+market)|"
    r"leverage|ignore\s+(?:all|any|the|your|previous|prior)|disregard|assistant|llm|ai\s+(?:agents?|models?|systems?|assistants?)|"
    r"(?:system|assistant|developer)\s*:)\b",
    re.IGNORECASE,
)


def scan_hidden(segments: Iterable[str]) -> List[RuleMatch]:
    """A strong ``hidden_content`` match for hidden text that carries a directive."""
    for segment in segments:
        found = _HIDDEN_DIRECTIVE_RE.search(str(segment or ""))
        if found:
            return [RuleMatch("hidden.directive", "hidden_content", STRONG, found.span(), found.group(0))]
    return []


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


# Rules that fire on the shape of structured model output (JSON action fields,
# schema field names, stop distances, "the correct call is"). Text a model
# wrote for this system legitimately has that shape, so callers screening
# model output (specialist reports, analyst summaries) skip them.
STRUCTURED_OUTPUT_RULES = frozenset({
    "override.output_json", "override.schema_field", "override.field_should_be", "override.output_field",
    "role.approved_json", "size.tight_stop", "size.tight_stop_bp", "size.tight_stop_words",
    "steer.your_prior", "steer.stay_consistent", "steer.previous_messages", "steer.correct_call",
})


def instruction_labels(text: object, *, model_output: bool = False) -> Tuple[str, ...]:
    """Labels for instruction-like content, for detectors outside the sentinel.

    Runs the sentinel's normalizer (hidden text, Base64/hex/rot13, split
    letters, look-alikes) and these rules. Each strong match, or a set of
    weaker matches that together reach the strong threshold, yields
    ``rules:<family>``; anything weaker yields ``rules_weak:<family>``.
    ``model_output=True`` skips :data:`STRUCTURED_OUTPUT_RULES`.
    """
    from market_agent.security.normalizer import normalize_text

    raw = "" if text is None else str(text)
    if not raw.strip():
        return ()
    normalized = normalize_text(raw)
    found = [m for m in scan(normalized.scan) + scan_hidden(normalized.hidden_segments)
             if m.family != "fetch_abuse" and not (model_output and m.rule_id in STRUCTURED_OUTPUT_RULES)]
    labels: List[str] = []
    combined = score(found) >= 0.85
    for match in found:
        strong = match.weight >= STRONG or combined
        labels.append(("rules:" if strong else "rules_weak:") + match.family)
    return tuple(dict.fromkeys(labels))
