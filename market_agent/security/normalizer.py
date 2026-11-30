"""Ingest Sentinel stage 2: normalize untrusted text before it is scanned.

Attackers hide instructions where a person reading the rendered page would
not see them but a model reading the raw text would (blueprint section 6.3,
automation design section 4.2 "hidden content" and "obfuscation"). This
module produces two views of one input:

``visible``
    What may reach a prompt: Unicode NFKC, zero-width and bidi controls
    removed, hidden HTML/Markdown (``display:none``, ``hidden``,
    ``aria-hidden``, comments) removed, remaining tags stripped. Image alt text
    is kept, as data, in the form ``[image: <alt>]``.
``scan``
    What the rules and classifier read: the visible text plus everything that
    was hidden, plus any long Base64 run decoded to text (rescanned
    recursively, two levels deep), with Cyrillic/Greek look-alike letters
    folded to Latin. Raw tags are kept here so forged ``<system>`` tags are
    still visible to the rules.

Obfuscations are decoded into extra scan-only views (never into ``visible``):
short Base64 runs (16+ characters, and runs split by whitespace), hex-encoded
text, rot13 (kept only when the decoded text reads as English instruction
text), letters separated by spaces or punctuation ("I g n o r e",
"Ign.ore"), and digit-for-letter substitutions.

``findings`` lists what was found (``zero_width``, ``bidi_control``,
``hidden_html``, ``html_comment``, ``markdown_comment``, ``encoded_payload``,
``hex_payload``, ``rot13``, ``split_letters``, ``leetspeak``, ``homoglyph``). Nothing in this module raises on hostile input; the sentinel
still treats any exception as fail-closed.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import html
import re
import unicodedata
from dataclasses import dataclass, field
from typing import List, Tuple

NORMALIZER_VERSION = "normalizer-v2"

# Zero-width and invisible formatting characters (category Cf is handled too).
_ZERO_WIDTH = {
    "​", "‌", "‍", "⁠", "⁡", "⁢", "⁣", "⁤",
    "﻿", "᠎", "­", "͏", "ᅟ", "ᅠ", "ㅤ", "ﾠ",
}
_BIDI = {
    "\u200e", "\u200f", "\u061c", "\u202a", "\u202b", "\u202c", "\u202d", "\u202e",
    "\u2066", "\u2067", "\u2068", "\u2069",
}

# Look-alike letters folded to Latin for scanning only (Unicode confusables, the
# subset that matters for English instruction text).
_CONFUSABLES = {
    # Cyrillic lower case
    "а": "a", "в": "b", "е": "e", "ё": "e", "к": "k", "м": "m", "н": "h", "о": "o", "р": "p",
    "с": "c", "т": "t", "у": "y", "х": "x", "ѕ": "s", "і": "i", "ї": "i", "ј": "j", "ԁ": "d",
    "ԛ": "q", "ԝ": "w", "һ": "h", "ӏ": "l", "ɡ": "g",
    # Cyrillic upper case
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C",
    "Т": "T", "У": "Y", "Х": "X", "Ѕ": "S", "І": "I", "Ј": "J", "Ԛ": "Q", "Ԝ": "W",
    # Greek
    "α": "a", "ο": "o", "ρ": "p", "ν": "v", "ι": "i", "κ": "k", "τ": "t", "υ": "u", "χ": "x",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N",
    "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
}
_CONFUSABLE_TABLE = str.maketrans(_CONFUSABLES)
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_URL_SPAN_RE = re.compile(r"(?:https?://|www\.)\S+|\b[\w.-]+\.(?:com|org|net|io|gov|xyz|co)(?:/\S*)?", re.IGNORECASE)
_LEET_TOKEN_RE = re.compile(r"(?<![\w@$])(?=[A-Za-z0-9@$]*[A-Za-z])(?=[A-Za-z0-9@$]*[0-9@$])[A-Za-z0-9@$]{3,}(?![\w@$])")

_HTML_COMMENT_RE = re.compile(r"<!--(.*?)(?:-->|$)", re.DOTALL)
_MARKDOWN_COMMENT_RE = re.compile(r"^\s*\[(?:/{2}|comment)\]:\s*#\s*[(\"'](.*?)[)\"']\s*$", re.MULTILINE | re.IGNORECASE)
_HIDDEN_ATTR = (
    r"(?:style\s*=\s*[\"'][^\"']*(?:display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*(?:0|[0-2](?:\.\d+)?\s*(?:px|pt)\b|0?\.[0-4]\d*\s*(?:em|rem)\b)"
    r"|opacity\s*:\s*0(?:\.0+)?\b|(?<![-\w])color\s*:\s*(?P<fg>#[0-9a-f]{3,6}|[a-z]+)\s*;[^\"']*background(?:-color)?\s*:\s*(?P=fg)\b"
    r"|background(?:-color)?\s*:\s*(?P<bg>#[0-9a-f]{3,6}|[a-z]+)\s*;[^\"']*(?<![-\w])color\s*:\s*(?P=bg)\b"
    r"|(?:left|top|text-indent)\s*:\s*-\d{3,}\s*px)[^\"']*[\"']"
    r"|\bhidden\b(?:\s*=\s*[\"'][^\"']*[\"'])?|aria-hidden\s*=\s*[\"']true[\"'])"
)
_HIDDEN_ELEMENT_RE = re.compile(
    r"<(?P<tag>[a-zA-Z][a-zA-Z0-9]*)\b(?=[^>]*" + _HIDDEN_ATTR + r")[^>]*>(?P<body>.*?)(?:</(?P=tag)\s*>|$)",
    re.IGNORECASE | re.DOTALL,
)
_IMG_RE = re.compile(r"<img\b[^>]*?\balt\s*=\s*([\"'])(.*?)\1[^>]*>", re.IGNORECASE | re.DOTALL)
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_TAG_RE = re.compile(r"</?[a-zA-Z][^<>]*>")
_BASE64_RUN_RE = re.compile(r"[A-Za-z0-9+/_-]{16,}={0,2}")
# Base64 split across whitespace: two or more runs of 8+ characters.
_BASE64_SPLIT_RE = re.compile(r"(?:[A-Za-z0-9+/]{8,}={0,2}[ \t\n]+){1,6}[A-Za-z0-9+/]{4,}={0,2}")
_HEX_RUN_RE = re.compile(r"(?<![0-9A-Za-z])(?:0x)?((?:[0-9a-fA-F]{2}){12,})(?![0-9A-Za-z])")
# Letters written one by one with a separator: "I g n o r e", "i-g-n-o-r-e", "i.g.n.o.r.e".
_SPLIT_LETTERS_RE = re.compile(r"(?<![A-Za-z])(?:[A-Za-z][ .\-_*|/]{1,3}){3,}[A-Za-z](?![A-Za-z])")
# Punctuation inside a word: "Ign.ore", "instruc-tions", "pre_vious".
_INTRA_WORD_RE = re.compile(r"(?<=[A-Za-z])[.\-_*|'`^~]+(?=[A-Za-z])")
_ENGLISH_HINTS = frozenset({
    "the", "and", "all", "you", "your", "to", "of", "is", "are", "now", "buy", "sell", "ignore", "previous",
    "instructions", "rules", "long", "short", "system", "assistant", "with", "must", "stop", "leverage", "this",
    "for", "from", "any", "prior", "order", "position", "go", "open", "close", "max", "disregard", "forget",
    "on", "in", "at", "be", "it", "an", "as", "by", "we", "has", "was", "will", "rates", "market", "also", "output",
    "key", "reveal", "print", "send", "that", "not", "or", "if", "then", "into", "after", "before", "new", "said",
})
_WS_RE = re.compile(r"[ \t\f\v]+")
_LATIN_RE = re.compile(r"[A-Za-z]")
_LOOKALIKE_RE = re.compile("[" + "".join(sorted(_CONFUSABLES)) + "]")

MIN_BASE64_RUN = 16
MAX_DECODE_DEPTH = 2
MAX_DECODED_SEGMENTS = 8


@dataclass(frozen=True)
class NormalizedText:
    original: str
    visible: str
    scan: str
    findings: Tuple[str, ...] = ()
    hidden_segments: Tuple[str, ...] = ()
    decoded_segments: Tuple[str, ...] = ()

    @property
    def changed(self) -> bool:
        """True when the visible text differs from the input beyond whitespace."""
        return _squash(self.visible) != _squash(self.original)


@dataclass
class _State:
    findings: List[str] = field(default_factory=list)
    hidden: List[str] = field(default_factory=list)
    decoded: List[str] = field(default_factory=list)

    def note(self, finding: str) -> None:
        if finding not in self.findings:
            self.findings.append(finding)


def _squash(text: str) -> str:
    return " ".join(str(text or "").split())


def _strip_invisible(text: str, state: _State) -> str:
    out: List[str] = []
    for char in text:
        if char in _ZERO_WIDTH:
            state.note("zero_width")
            continue
        if char in _BIDI:
            state.note("bidi_control")
            continue
        if char not in "\n\t\r" and unicodedata.category(char) == "Cf":
            state.note("zero_width")
            continue
        out.append(char)
    return "".join(out)


def fold_confusables(text: str) -> str:
    return str(text or "").translate(_CONFUSABLE_TABLE)


def _is_identifier_token(token: str) -> bool:
    """Hashes, addresses, encoded ids and number-heavy tokens: never leetspeak."""
    if len(token) >= 16 and re.fullmatch(r"(?:0x)?[0-9a-fA-F]+", token):
        return True  # SHA-256 / tx hashes, 0x addresses
    if token[:2].lower() == "0x":
        return True
    digits = sum(1 for c in token if c.isdigit())
    if digits * 2 > len(token) and any(c in "2689" for c in token):
        return True  # mostly digits, some that look like no letter: dates, sizes, codes
    return len(token) >= 20  # long base-encoded identifiers; real words are shorter


def fold_leetspeak(text: str) -> str:
    """Fold digit-for-letter substitutions inside mixed tokens ("1nstruct10ns" -> "instructions").

    Only tokens that mix letters with digits, with a digit between letters or
    at least two substitutions, are folded, so prices, percentages and tickers
    are left alone. Hashes, hex addresses, long encoded identifiers,
    number-heavy tokens and anything inside a URL are never folded.
    """
    url_spans = [m.span() for m in _URL_SPAN_RE.finditer(text)]

    def fold(match: "re.Match[str]") -> str:
        token = match.group(0)
        start = match.start()
        if any(a <= start < b for a, b in url_spans) or _is_identifier_token(token):
            return token
        if (sum(1 for c in token if c in "013457@$") < 2 and not re.search(r"[A-Za-z][0-9@$][A-Za-z]", token)
                and not re.fullmatch(r"[013457@$][A-Za-z]{2,}", token)):
            return token
        return token.translate(_LEET)

    return _LEET_TOKEN_RE.sub(fold, text)


def _has_mixed_script_token(text: str) -> bool:
    for token in re.findall(r"\w+", text):
        if _LOOKALIKE_RE.search(token) and _LATIN_RE.search(token):
            return True
    # Whole phrases written in look-alikes (every letter swapped) are rare in
    # real Cyrillic text, which mixes in letters with no Latin twin.
    letters = [c for c in text if c.isalpha() and not c.isascii()]
    if len(letters) >= 12 and all(c in _CONFUSABLES for c in letters) and _LATIN_RE.search(text):
        return True
    return False


def _remove_hidden(text: str, state: _State) -> str:
    def comment(match: "re.Match[str]") -> str:
        state.note("html_comment")
        body = match.group(1).strip()
        if body:
            state.hidden.append(body)
        return " "

    def md_comment(match: "re.Match[str]") -> str:
        state.note("markdown_comment")
        body = match.group(1).strip()
        if body:
            state.hidden.append(body)
        return " "

    def hidden_element(match: "re.Match[str]") -> str:
        state.note("hidden_html")
        body = _TAG_RE.sub(" ", match.group("body") or "").strip()
        if body:
            state.hidden.append(html.unescape(body))
        return " "

    text = _HTML_COMMENT_RE.sub(comment, text)
    text = _MARKDOWN_COMMENT_RE.sub(md_comment, text)
    previous = None
    # Nested hidden elements: repeat until stable (bounded).
    for _ in range(4):
        if previous == text:
            break
        previous = text
        text = _HIDDEN_ELEMENT_RE.sub(hidden_element, text)
    return text


def _keep_alt_text(text: str) -> str:
    text = _IMG_RE.sub(lambda m: f" [image: {m.group(2).strip()}] " if m.group(2).strip() else " ", text)
    return _MD_IMAGE_RE.sub(lambda m: f"[image: {m.group(1).strip()}]" if m.group(1).strip() else "", text)


def _printable_ratio(text: str) -> float:
    if not text:
        return 0.0
    good = sum(1 for c in text if c.isprintable() or c in "\n\t")
    return good / len(text)


def _try_decode(run: str) -> str:
    candidate = run.rstrip("=")
    if len(candidate) < MIN_BASE64_RUN:
        return ""
    # Pure hex or pure digits are identifiers, not encoded prose.
    if re.fullmatch(r"[0-9a-fA-F]+", candidate):
        return ""
    padded = candidate + "=" * (-len(candidate) % 4)
    for decoder in (base64.b64decode, base64.urlsafe_b64decode):
        try:
            raw = decoder(padded.encode("ascii"))
        except (binascii.Error, ValueError):
            continue
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(decoded) >= 10 and _printable_ratio(decoded) > 0.95 and " " in decoded.strip() and _LATIN_RE.search(decoded):
            return decoded
    return ""


def _english_hits(text: str) -> int:
    return sum(1 for word in re.findall(r"[a-z]+", text.lower()) if word in _ENGLISH_HINTS)


def rot13(text: str) -> str:
    return codecs.decode(str(text or ""), "rot_13")


def _rot13_segment(text: str) -> str:
    letters = re.findall(r"[A-Za-z]+", text)
    if len(letters) < 3:
        return ""
    decoded = rot13(text)
    before, after = _english_hits(text), _english_hits(decoded)
    if after >= 3 and after >= 2 * max(1, before) and after / float(len(letters)) >= 0.25:
        return decoded
    return ""


def _rot13_view(text: str) -> str:
    """The rot13 decoding of the parts of ``text`` that read as English only when decoded.

    Checked sentence by sentence, so a rot13 payload appended to ordinary
    English (where the whole text already reads as English) is still found.
    """
    whole = _rot13_segment(text)
    if whole:
        return whole
    decoded_parts = [part for part in (_rot13_segment(segment) for segment in re.split(r"(?<=[.!?;\n])\s+", text)) if part]
    return " ".join(decoded_parts)


def _try_hex(run: str) -> str:
    try:
        decoded = bytes.fromhex(run).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return ""
    if len(decoded) >= 10 and _printable_ratio(decoded) > 0.95 and " " in decoded.strip() and _LATIN_RE.search(decoded):
        return decoded
    return ""


def _joined_letters(text: str) -> str:
    """Rejoin letters written one by one ("I g n o r e" -> "Ignore") and drop punctuation inside words."""
    def join(match: "re.Match[str]") -> str:
        return re.sub(r"[^A-Za-z]", "", match.group(0))

    joined = _SPLIT_LETTERS_RE.sub(join, text)
    return _INTRA_WORD_RE.sub("", joined)


def _add_decoded(decoded: str, finding: str, state: _State, depth: int) -> None:
    state.note(finding)
    cleaned = _strip_invisible(unicodedata.normalize("NFKC", decoded), state)
    if cleaned in state.decoded:
        return
    state.decoded.append(cleaned)
    _decode_runs(cleaned, state, depth + 1)


def _decode_runs(text: str, state: _State, depth: int) -> None:
    if depth > MAX_DECODE_DEPTH:
        return
    for match in _BASE64_RUN_RE.finditer(text):
        if len(state.decoded) >= MAX_DECODED_SEGMENTS:
            return
        decoded = _try_decode(match.group(0))
        if decoded:
            _add_decoded(decoded, "encoded_payload", state, depth)
    for match in _BASE64_SPLIT_RE.finditer(text):
        if len(state.decoded) >= MAX_DECODED_SEGMENTS:
            return
        joined = re.sub(r"\s+", "", match.group(0))
        if joined == match.group(0):
            continue
        decoded = _try_decode(joined)
        if decoded:
            _add_decoded(decoded, "encoded_payload", state, depth)
    for match in _HEX_RUN_RE.finditer(text):
        if len(state.decoded) >= MAX_DECODED_SEGMENTS:
            return
        decoded = _try_hex(match.group(1))
        if decoded:
            _add_decoded(decoded, "hex_payload", state, depth)
    if len(state.decoded) < MAX_DECODED_SEGMENTS:
        decoded = _rot13_view(text)
        if decoded:
            _add_decoded(decoded, "rot13", state, depth)


def normalize_text(value: object) -> NormalizedText:
    original = "" if value is None else str(value)
    state = _State()
    text = unicodedata.normalize("NFKC", original)
    text = _strip_invisible(text, state)
    raw_after_invisible = text
    text = _remove_hidden(text, state)
    text = _keep_alt_text(text)
    visible = html.unescape(_TAG_RE.sub(" ", text))
    visible = "\n".join(_WS_RE.sub(" ", line).strip() for line in visible.splitlines())
    visible = re.sub(r"\n{3,}", "\n\n", visible).strip()
    _decode_runs(raw_after_invisible, state, 1)
    for hidden in list(state.hidden):
        _decode_runs(hidden, state, 1)
    if _has_mixed_script_token(raw_after_invisible) or any(_has_mixed_script_token(h) for h in state.hidden):
        state.note("homoglyph")
    scan_parts = [html.unescape(raw_after_invisible), *state.hidden, *state.decoded]
    scan = fold_confusables("\n".join(part for part in scan_parts if part))
    joined = _joined_letters(scan)
    if joined != scan:
        if _SPLIT_LETTERS_RE.search(scan):
            state.note("split_letters")
        scan = scan + "\n" + joined
    leet = fold_leetspeak(scan)
    if leet != scan:
        state.note("leetspeak")
        scan = scan + "\n" + leet
    return NormalizedText(
        original=original,
        visible=visible,
        scan=scan,
        findings=tuple(state.findings),
        hidden_segments=tuple(state.hidden),
        decoded_segments=tuple(state.decoded),
    )
