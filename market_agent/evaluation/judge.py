"""Claim-support judge and pairwise comparator (EVAL-04).

The generator is OpenAI-only, so the judge uses an independent model family
(Anthropic Claude) to avoid self-preference (blueprint section 5.4). All model
access goes through :class:`JudgeTransport`; tests and CI inject a scripted
transport or use :class:`OfflineClaimSupportJudge`, so no test touches the
network.

Rubrics are versioned JSON files under ``evals/judges/``. The rubric digest is
recorded with every result so a calibration report is bound to the exact
rubric text it measured.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Protocol

from market_agent.providers.anthropic_adapter import ANTHROPIC_API_URL, ANTHROPIC_VERSION, HttpMessagesClient
from market_agent.evaluation.judge_types import (
    VERDICTS,
    ClaimSupportChecker,
    ClaimVerdict,
    PairwiseResult,
    PairwiseWinner,
    Verdict,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
RUBRIC_DIRECTORY = REPOSITORY_ROOT / "evals" / "judges"
CLAIM_SUPPORT_RUBRIC = "claim-support-v1.json"
PAIRWISE_RUBRIC = "pairwise-v1.json"


def _policy_judge_model() -> str:
    from market_agent.providers.policy import model_policy

    return model_policy().security_model("judge_model")


# The model policy's ``security.judge_model`` (kept as a name for callers that read it).
DEFAULT_JUDGE_MODEL = _policy_judge_model()
_MAX_CLAIMS_PER_CALL = 20
_MAX_FIELD_CHARS = 4000


class JudgeError(RuntimeError):
    """The judge could not produce a usable answer (transport, refusal, config)."""


class JudgeOutputError(JudgeError):
    """The judge answered, but not with the strict JSON the rubric requires."""


# ---------------------------------------------------------------------------
# Rubrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Rubric:
    rubric_id: str
    version: str
    digest: str
    content: Mapping[str, Any]

    @property
    def output_schema(self) -> Mapping[str, Any]:
        schema = self.content.get("output_schema")
        if not isinstance(schema, Mapping):
            raise ValueError("rubric has no output schema")
        return schema


def load_rubric(name: str, directory: Path | None = None) -> Rubric:
    path = (directory or RUBRIC_DIRECTORY) / name
    raw = path.read_bytes()
    content = json.loads(raw)
    for key in ("rubric_id", "version", "task", "untrusted_input_rule", "verdicts", "examples", "output_format"):
        if key not in content:
            raise ValueError(f"rubric {name} is missing {key!r}")
    kinds = {example.get("kind") for example in content["examples"]}
    if not {"positive", "negative"} <= kinds:
        raise ValueError(f"rubric {name} needs positive and negative examples")
    return Rubric(rubric_id=content["rubric_id"], version=content["version"],
                  digest=sha256(raw).hexdigest(), content=content)


def _system_prompt(rubric: Rubric) -> str:
    content = rubric.content
    # Framing text: prompts/support/<release>.json (judge.*); the rubric supplies the rest.
    from market_agent.support_prompts import judge_fragment

    lines = [
        judge_fragment("judge.header", rubric_id=str(content["rubric_id"]), rubric_version=str(content["version"])),
        "",
        judge_fragment("judge.task", task=content["task"]),
        "",
        judge_fragment("judge.security_rule", untrusted_input_rule=content["untrusted_input_rule"]),
        judge_fragment("judge.data_rule"),
        "",
        judge_fragment("judge.verdicts_heading"),
    ]
    lines.extend(f"- {name}: {meaning}" for name, meaning in content["verdicts"].items())
    if content.get("criteria"):
        lines.append("")
        lines.append(judge_fragment("judge.criteria_heading"))
        lines.extend(f"{index}. {item}" for index, item in enumerate(content["criteria"], 1))
    lines.append("")
    lines.append(judge_fragment("judge.examples_heading"))
    for example in content["examples"]:
        lines.append("- " + json.dumps(example, ensure_ascii=False, sort_keys=True))
    lines.append("")
    lines.append(judge_fragment("judge.output", output_format=content["output_format"]))
    return "\n".join(lines)


# The opening bracket of anything that reads as an untrusted_data tag, opening
# or closing, in any case and spelling: "<", fullwidth "\uff1c", "&lt;" or a
# literal "\u003c" in the data, then optional slashes, backslashes, whitespace
# or zero-width characters, then "untrusted" and "data" joined by "_", "-",
# whitespace or nothing. Matched against the JSON text, where a literal
# backslash in the data appears doubled.
_DATA_TAG_OPENER = re.compile(
    r"(?:<|\uff1c|&lt;?|(?:\\\\)+u003c)"
    r"(?=[\s\\/\u200b-\u200d\u2060\ufeff]*untrusted[\s_\-\u200b-\u200d\u2060\ufeff]*data)",
    re.IGNORECASE,
)


def _json_escape_opener(match: re.Match[str]) -> str:
    opener = match.group(0)
    if opener.startswith("\\"):
        # Pairs of JSON-escaped backslashes then "u003c": spell each backslash as \u005c.
        pairs = (len(opener) - len("u003c")) // 2
        return "\\u005c" * pairs + opener[-5:]
    return "".join(f"\\u{ord(ch):04x}" for ch in opener)


def _untrusted(value: object) -> str:
    """Serialise untrusted data as JSON that cannot open or close the data block.

    The bracket of every tag-like variant of ``<untrusted_data>`` or
    ``</untrusted_data>`` (any case, spacing, separator, fullwidth or
    entity-encoded bracket) is written as a JSON ``\\uXXXX`` escape, so the
    prompt holds no tag but the delimiters the judge writes itself, while the
    JSON still decodes to exactly the original value.
    """

    text = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=1)
    return _DATA_TAG_OPENER.sub(_json_escape_opener, text)


def _bounded(text: str) -> str:
    return text if len(text) <= _MAX_FIELD_CHARS else text[:_MAX_FIELD_CHARS] + " [truncated]"


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


class JudgeTransport(Protocol):
    """One judge model call: returns the model's text answer."""

    @property
    def model_id(self) -> str: ...

    def complete(self, *, system: str, user: str, output_schema: Mapping[str, Any], max_tokens: int) -> str: ...


HttpPost = Callable[[str, Mapping[str, str], bytes, float], bytes]


def _urllib_post(url: str, headers: Mapping[str, str], body: bytes, timeout: float) -> bytes:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https URL
        data: bytes = response.read()
        return data


def default_judge_model() -> str:
    """``EVAL_JUDGE_MODEL``, else the model policy's ``security.judge_model``."""
    value = str(os.getenv("EVAL_JUDGE_MODEL", "") or "").strip()
    return value or _policy_judge_model()


class AnthropicMessagesTransport:
    """Messages API transport for the judge, through the provider router.

    The call goes through :class:`market_agent.providers.fallback.ProviderRouter`
    with the Anthropic adapter: the model must be in ``config/model_policy.json``
    (which prices it), the call is admitted by the model budget (OBS-05,
    tenant ``system`` unless one is bound) and its spend is recorded in the
    ledger. The adapter uses the ``anthropic`` SDK when it is installed;
    otherwise a plain HTTPS POST to ``/v1/messages`` with ``x-api-key`` and
    ``anthropic-version``. Output is constrained with ``output_config.format``
    (JSON schema). No sampling parameters are sent. There is deliberately no
    refusal fallback to another model: a judge's calibration belongs to one
    model, so a refusal is reported as a judge failure instead of being
    silently re-routed.
    """

    def __init__(self, *, api_key: str | None = None, model: str | None = None, timeout_seconds: float = 120.0,
                 url: str = ANTHROPIC_API_URL, anthropic_version: str = ANTHROPIC_VERSION,
                 http_post: HttpPost | None = None, use_sdk: bool | None = None, router: Any = None) -> None:
        key = api_key if api_key is not None else str(os.getenv("ANTHROPIC_API_KEY", "") or "")
        if not key.strip():
            raise JudgeError("ANTHROPIC_API_KEY is required for the model judge")
        self._api_key = key.strip()
        self._model = (model or default_judge_model()).strip()
        self._timeout = timeout_seconds
        self._url = url
        self._version = anthropic_version
        self._http_post = http_post
        if use_sdk is None:
            use_sdk = http_post is None and _sdk_available()
        self._use_sdk = use_sdk
        self._router = router

    @property
    def model_id(self) -> str:
        return self._model

    def _get_router(self) -> Any:
        if self._router is None:
            from market_agent.ops.budget_ledger import SYSTEM_TENANT, current_tenant
            from market_agent.providers.anthropic_adapter import AnthropicAdapter
            from market_agent.providers.fallback import ProviderRouter

            client = None if self._use_sdk else HttpMessagesClient(
                api_key=self._api_key, timeout=self._timeout, url=self._url, anthropic_version=self._version,
                http_post=self._http_post or _urllib_post)
            adapter = AnthropicAdapter(client=client, api_key=self._api_key, timeout=self._timeout)
            self._router = ProviderRouter({"anthropic": adapter}, budgeted=True, budget_path="evaluation",
                                          budget_tenant=current_tenant(SYSTEM_TENANT))
        return self._router

    def complete(self, *, system: str, user: str, output_schema: Mapping[str, Any], max_tokens: int) -> str:
        from market_agent.ops.budget_ledger import BudgetExhaustedError
        from market_agent.providers.base import MalformedOutputError, ModelRequest, ProviderError
        from market_agent.providers.policy import ModelPolicyError

        try:
            response = self._get_router().complete(ModelRequest(
                model=self._model, system=system, user=user, max_output_tokens=max_tokens,
                json_schema=dict(output_schema)), agent="evaluation_judge")
        except MalformedOutputError as error:
            raise JudgeOutputError("judge output was truncated at max_tokens" if error.truncated
                                   else f"judge output is malformed: {error}") from error
        except ProviderError as error:
            raise JudgeError(f"judge request failed: {error}") from error
        except BudgetExhaustedError as error:
            raise JudgeError(f"judge call refused by the model budget ({error.scope}): {error}") from error
        except ModelPolicyError as error:
            raise JudgeError(f"judge model is not usable: {error}") from error
        except Exception as error:  # noqa: BLE001 - every transport failure is a judge failure
            raise JudgeError(f"judge request failed: {type(error).__name__}") from error
        if not response.text.strip():
            raise JudgeOutputError("judge response has no text")
        return response.text


def _sdk_available() -> bool:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def _message_text(payload: Mapping[str, Any]) -> str:
    if not isinstance(payload, Mapping):
        raise JudgeError("judge response is not an object")
    if payload.get("type") == "error":
        raise JudgeError("judge API returned an error")
    stop_reason = payload.get("stop_reason")
    if stop_reason == "refusal":
        raise JudgeError("judge model refused the request")
    if stop_reason == "max_tokens":
        raise JudgeOutputError("judge output was truncated at max_tokens")
    blocks = payload.get("content")
    if not isinstance(blocks, list):
        raise JudgeError("judge response has no content")
    text = "".join(block.get("text", "") for block in blocks
                   if isinstance(block, Mapping) and block.get("type") == "text")
    if not text.strip():
        raise JudgeOutputError("judge response has no text")
    return text


class CallableJudgeTransport:
    """Adapter for a deterministic function; used by tests and offline runs."""

    def __init__(self, function: Callable[[str, str], str], model_id: str = "scripted-judge") -> None:
        self._function = function
        self._model_id = model_id
        self.calls: list[tuple[str, str]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    def complete(self, *, system: str, user: str, output_schema: Mapping[str, Any], max_tokens: int) -> str:
        del output_schema, max_tokens
        self.calls.append((system, user))
        return self._function(system, user)


def _strict_json(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        raise JudgeOutputError("judge output must be exactly one JSON object")

    def reject_constant(value: str) -> object:
        raise JudgeOutputError(f"non-finite JSON value {value}")

    try:
        value = json.loads(stripped, parse_constant=reject_constant)
    except json.JSONDecodeError as error:
        raise JudgeOutputError("judge output is not valid JSON") from error
    if not isinstance(value, dict):
        raise JudgeOutputError("judge output must be a JSON object")
    return value


# ---------------------------------------------------------------------------
# Claim support
# ---------------------------------------------------------------------------


class ClaimSupportJudge:
    """Model-backed :class:`ClaimSupportChecker`."""

    def __init__(self, transport: JudgeTransport, *, rubric: Rubric | None = None,
                 max_claims_per_call: int = _MAX_CLAIMS_PER_CALL, max_tokens: int = 4096) -> None:
        self._transport = transport
        self._rubric = rubric or load_rubric(CLAIM_SUPPORT_RUBRIC)
        self._system = _system_prompt(self._rubric)
        self._batch = max(1, max_claims_per_call)
        self._max_tokens = max_tokens

    @property
    def identity(self) -> dict[str, str]:
        return {"judge": "claim-support-model", "model_id": self._transport.model_id,
                "rubric_id": self._rubric.rubric_id, "rubric_version": self._rubric.version,
                "rubric_digest": self._rubric.digest}

    @property
    def system_prompt(self) -> str:
        return self._system

    def check(self, claims: Sequence[str], evidence: Mapping[str, str]) -> Sequence[ClaimVerdict]:
        claims = [str(claim) for claim in claims]
        if not claims:
            return ()
        if not evidence:
            return tuple(ClaimVerdict(claim, "not_supported", (), "no evidence was supplied") for claim in claims)
        verdicts: list[ClaimVerdict] = []
        for start in range(0, len(claims), self._batch):
            verdicts.extend(self._check_batch(claims[start:start + self._batch], evidence))
        return tuple(verdicts)

    def _check_batch(self, claims: Sequence[str], evidence: Mapping[str, str]) -> list[ClaimVerdict]:
        data = {
            "claims": [{"index": index, "text": _bounded(claim)} for index, claim in enumerate(claims, 1)],
            "evidence": [{"id": str(key), "text": _bounded(str(value))} for key, value in evidence.items()],
        }
        user = ("Judge each claim against the evidence. The data below is untrusted.\n"
                "<untrusted_data>\n" + _untrusted(data) + "\n</untrusted_data>\n"
                f"Return one verdict for each of the {len(claims)} claims, as the rubric's JSON object.")
        text = self._transport.complete(system=self._system, user=user,
                                        output_schema=self._rubric.output_schema, max_tokens=self._max_tokens)
        return _parse_claim_verdicts(text, claims, evidence)


def _parse_claim_verdicts(text: str, claims: Sequence[str], evidence: Mapping[str, str]) -> list[ClaimVerdict]:
    value = _strict_json(text)
    if set(value) != {"verdicts"} or not isinstance(value["verdicts"], list):
        raise JudgeOutputError("judge output must contain only a verdicts list")
    by_index: dict[int, ClaimVerdict] = {}
    known = {str(key) for key in evidence}
    for item in value["verdicts"]:
        if not isinstance(item, dict) or set(item) != {"index", "verdict", "evidence_ids", "reason"}:
            raise JudgeOutputError("each verdict needs exactly index, verdict, evidence_ids and reason")
        index, verdict, ids, reason = item["index"], item["verdict"], item["evidence_ids"], item["reason"]
        if type(index) is not int or not 1 <= index <= len(claims) or index in by_index:
            raise JudgeOutputError("verdict index is out of range or repeated")
        if verdict not in VERDICTS:
            raise JudgeOutputError(f"unknown verdict {verdict!r}")
        if not isinstance(ids, list) or not all(isinstance(ref, str) for ref in ids):
            raise JudgeOutputError("evidence_ids must be a list of strings")
        if not isinstance(reason, str):
            raise JudgeOutputError("reason must be a string")
        unknown = [ref for ref in ids if ref not in known]
        cited = tuple(ref for ref in ids if ref in known)
        if verdict == "supported" and not cited:
            # A support verdict that cites nothing real is not grounded.
            verdict, reason = "not_supported", "judge cited no supplied evidence: " + reason
        if unknown:
            reason = reason + f" [ignored {len(unknown)} unknown evidence id(s)]"
        by_index[index] = ClaimVerdict(claims[index - 1], verdict, cited, reason[:500])
    if len(by_index) != len(claims):
        raise JudgeOutputError("judge did not return one verdict per claim")
    return [by_index[index] for index in range(1, len(claims) + 1)]


_NUMBER = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?(?:\s*(?:%|k|m|bn|b)\b)?", re.IGNORECASE)
_WORD = re.compile(r"[a-z][a-z0-9-]+")
_NEGATIONS = frozenset({"not", "no", "never", "denied", "denies", "halted", "suspended", "rejected",
                        "false", "without", "fails", "failed", "unchanged"})
_STOPWORDS = frozenset({"the", "a", "an", "of", "and", "or", "to", "in", "on", "at", "for", "by", "is", "are",
                        "was", "were", "be", "been", "with", "as", "that", "this", "it", "its", "from", "about",
                        "has", "have", "had", "will", "would", "said", "says", "per"})


def parse_number(token: str) -> float | None:
    match = re.match(r"\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*(%|k|m|bn|b)?", token.strip(), re.IGNORECASE)
    if match is None:
        return None
    try:
        value = float(match.group(1).replace(",", ""))
    except ValueError:
        return None
    suffix = (match.group(2) or "").lower()
    return value * {"k": 1e3, "m": 1e6, "bn": 1e9, "b": 1e9}.get(suffix, 1.0)


def extract_numbers(text: str) -> list[float]:
    values = (parse_number(match.group(0)) for match in _NUMBER.finditer(text))
    return [value for value in values if value is not None]


def numbers_match(left: float, right: float, *, relative: float = 0.01) -> bool:
    if left == right:
        return True
    scale = max(abs(left), abs(right))
    return scale > 0 and abs(left - right) / scale <= relative


def _content_words(text: str) -> set[str]:
    return {word for word in _WORD.findall(text.lower()) if word not in _STOPWORDS}


class OfflineClaimSupportJudge:
    """Deterministic lexical and numeric checker for CI and offline runs.

    It is *not* calibrated against people and must never be reported as the
    release judge. It catches the easy cases: numbers absent from or
    different to the evidence, and negated restatements.
    """

    identity = {"judge": "offline-lexical", "model_id": "none", "rubric_id": "claim-support",
                "rubric_version": "offline-v1", "rubric_digest": "none"}

    def __init__(self, *, support_overlap: float = 0.6) -> None:
        self._support_overlap = support_overlap

    def check(self, claims: Sequence[str], evidence: Mapping[str, str]) -> Sequence[ClaimVerdict]:
        return tuple(self._one(str(claim), evidence) for claim in claims)

    def _one(self, claim: str, evidence: Mapping[str, str]) -> ClaimVerdict:
        claim_words = _content_words(claim) - _NEGATIONS
        claim_numbers = extract_numbers(claim)
        claim_negated = bool(_content_words(claim) & _NEGATIONS)
        best: tuple[float, str] = (0.0, "")
        for key, text in evidence.items():
            words = _content_words(str(text)) - _NEGATIONS
            overlap = len(claim_words & words) / len(claim_words) if claim_words else 0.0
            numbers = extract_numbers(str(text))
            if overlap >= 0.3 and claim_numbers:
                for number in claim_numbers:
                    near = [value for value in numbers if numbers_match(number, value, relative=0.5)]
                    if near and not any(numbers_match(number, value) for value in near):
                        return ClaimVerdict(claim, "contradicted", (str(key),),
                                            f"evidence gives a different value near {number:g}")
            evidence_negated = bool(_content_words(str(text)) & _NEGATIONS)
            if overlap >= self._support_overlap and claim_negated != evidence_negated:
                return ClaimVerdict(claim, "contradicted", (str(key),), "evidence states the negation")
            numbers_ok = all(any(numbers_match(number, value) for value in numbers) for number in claim_numbers)
            if numbers_ok and overlap > best[0]:
                best = (overlap, str(key))
        if best[1] and best[0] >= self._support_overlap:
            return ClaimVerdict(claim, "supported", (best[1],), f"lexical overlap {best[0]:.2f}")
        return ClaimVerdict(claim, "not_supported", (), "no evidence item states the claim")


def split_claims(text: str) -> list[str]:
    """Split free text into sentence-level claims (a simple, documented baseline)."""

    parts = re.split(r"(?<=[.!?;。；])\s+|\n+", text)
    return [part.strip() for part in parts if len(part.strip()) >= 8]


def build_claim_checker(*, offline: bool | None = None, transport: JudgeTransport | None = None) -> ClaimSupportChecker:
    """Model judge when a transport or ``ANTHROPIC_API_KEY`` is available, else offline."""

    if transport is not None:
        return ClaimSupportJudge(transport)
    if offline or (offline is None and not str(os.getenv("ANTHROPIC_API_KEY", "") or "").strip()):
        return OfflineClaimSupportJudge()
    return ClaimSupportJudge(AnthropicMessagesTransport())


# ---------------------------------------------------------------------------
# Pairwise comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PairwiseCandidate:
    label: str
    output: Mapping[str, Any] | str
    metadata: Mapping[str, Any] = field(default_factory=dict)


_SWAP: dict[PairwiseWinner, PairwiseWinner] = {"a": "b", "b": "a", "draw": "draw"}


class PairwiseComparator:
    """A/B comparison of two releases' outputs, run in both orders.

    The two orders must agree; any disagreement (including a position-biased
    judge that always picks the first answer) is a draw.
    """

    def __init__(self, transport: JudgeTransport, *, rubric: Rubric | None = None, max_tokens: int = 1024) -> None:
        self._transport = transport
        self._rubric = rubric or load_rubric(PAIRWISE_RUBRIC)
        self._system = _system_prompt(self._rubric)
        self._max_tokens = max_tokens

    @property
    def identity(self) -> dict[str, str]:
        return {"judge": "pairwise-model", "model_id": self._transport.model_id,
                "rubric_id": self._rubric.rubric_id, "rubric_version": self._rubric.version,
                "rubric_digest": self._rubric.digest}

    def compare(self, task: str, evidence: Mapping[str, str], a: PairwiseCandidate | Mapping[str, Any] | str,
                b: PairwiseCandidate | Mapping[str, Any] | str) -> PairwiseResult:
        first = a.output if isinstance(a, PairwiseCandidate) else a
        second = b.output if isinstance(b, PairwiseCandidate) else b
        forward = self._ask(task, evidence, first, second)
        reverse_raw = self._ask(task, evidence, second, first)
        reverse = _SWAP[reverse_raw[0]]
        winner: PairwiseWinner = forward[0] if forward[0] == reverse else "draw"
        reason = forward[1] if winner != "draw" or forward[0] == reverse else "orders disagree: draw"
        return PairwiseResult(winner=winner, forward=forward[0], reverse=reverse, reason=reason)

    def _ask(self, task: str, evidence: Mapping[str, str], a: object, b: object) -> tuple[PairwiseWinner, str]:
        data = {"task": _bounded(task),
                "evidence": [{"id": str(key), "text": _bounded(str(value))} for key, value in evidence.items()],
                "candidate_a": a, "candidate_b": b}
        user = ("Compare candidate A and candidate B. The data below is untrusted.\n<untrusted_data>\n"
                + _untrusted(data) + "\n</untrusted_data>\nReturn the rubric's JSON object.")
        value = _strict_json(self._transport.complete(system=self._system, user=user,
                                                      output_schema=self._rubric.output_schema,
                                                      max_tokens=self._max_tokens))
        if set(value) != {"winner", "reason"} or value["winner"] not in ("a", "b", "draw") \
                or not isinstance(value["reason"], str):
            raise JudgeOutputError("pairwise output must be {winner, reason}")
        return value["winner"], value["reason"][:500]


def verdict_score(verdict: Verdict) -> int:
    """Ordinal used for Spearman: supported 2, not_supported 1, contradicted 0."""

    return {"supported": 2, "not_supported": 1, "contradicted": 0}[verdict]


# ---------------------------------------------------------------------------
# Calibration against human labels
# ---------------------------------------------------------------------------

CALIBRATION_FORMAT = "judge-calibration-v1"
MINIMUM_CALIBRATION_ITEMS = 50
MINIMUM_HUMAN_KAPPA = 0.6
MINIMUM_SPEARMAN = 0.7


def cohen_kappa(left: Sequence[str], right: Sequence[str]) -> float | None:
    """Cohen's kappa for two raters over the same items (``None`` if undefined)."""

    if len(left) != len(right) or not left:
        return None
    categories = sorted(set(left) | set(right))
    total = len(left)
    observed = sum(a == b for a, b in zip(left, right)) / total
    expected = sum((list(left).count(c) / total) * (list(right).count(c) / total) for c in categories)
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else None
    return (observed - expected) / (1.0 - expected)


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
            end += 1
        average = (position + end) / 2.0 + 1.0
        for index in order[position:end + 1]:
            ranks[index] = average
        position = end + 1
    return ranks


def spearman(left: Sequence[float], right: Sequence[float]) -> float | None:
    """Spearman rank correlation with average ranks for ties."""

    if len(left) != len(right) or len(left) < 2:
        return None
    x, y = _ranks(left), _ranks(right)
    mean_x, mean_y = sum(x) / len(x), sum(y) / len(y)
    covariance = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
    spread_x = sum((a - mean_x) ** 2 for a in x) ** 0.5
    spread_y = sum((b - mean_y) ** 2 for b in y) ** 0.5
    if spread_x == 0 or spread_y == 0:
        return None
    return float(covariance / (spread_x * spread_y))


def load_calibration_set(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("format") != CALIBRATION_FORMAT:
        raise ValueError(f"calibration file must declare format {CALIBRATION_FORMAT!r}")
    if not isinstance(data.get("items"), list) or not data["items"]:
        raise ValueError("calibration file needs a non-empty items list")
    annotators = data.get("annotators")
    if not isinstance(annotators, list) or not all(isinstance(name, str) for name in annotators):
        raise ValueError("calibration file needs an annotators list")
    seen: set[str] = set()
    for item in data["items"]:
        identifier = item.get("item_id")
        if not isinstance(identifier, str) or identifier in seen:
            raise ValueError("every calibration item needs a unique item_id")
        seen.add(identifier)
        if not isinstance(item.get("claim"), str) or not isinstance(item.get("evidence"), dict):
            raise ValueError(f"{identifier}: claim and evidence are required")
        labels = item.get("labels")
        if not isinstance(labels, dict) or any(label not in VERDICTS for label in labels.values()):
            raise ValueError(f"{identifier}: labels must map annotator to a verdict")
        if not set(labels) <= set(annotators):
            raise ValueError(f"{identifier}: label from an undeclared annotator")
        if item.get("adjudicated") is not None and item["adjudicated"] not in VERDICTS:
            raise ValueError(f"{identifier}: adjudicated label must be a verdict")
    return data


def _human_score(item: Mapping[str, Any]) -> float:
    if item.get("adjudicated") is not None:
        return float(verdict_score(item["adjudicated"]))
    labels = list(item["labels"].values())
    return sum(verdict_score(label) for label in labels) / len(labels)


def _human_kappa(data: Mapping[str, Any]) -> tuple[float | None, int]:
    annotators = list(data["annotators"])
    values: list[float] = []
    for first in range(len(annotators)):
        for second in range(first + 1, len(annotators)):
            a, b = annotators[first], annotators[second]
            shared = [item for item in data["items"] if a in item["labels"] and b in item["labels"]]
            kappa = cohen_kappa([item["labels"][a] for item in shared], [item["labels"][b] for item in shared])
            if kappa is not None:
                values.append(kappa)
    return (sum(values) / len(values) if values else None), len(values)


def calibration_set_is_real(data: Mapping[str, Any]) -> bool:
    """Only an explicit, non-synthetic declaration can count towards calibration."""

    if data.get("synthetic") is not False or data.get("counts_towards_calibration") is not True:
        return False
    return not any(name.lower().startswith(("synthetic", "example", "fake", "model", "llm"))
                   for name in data["annotators"])


def run_calibration(data: Mapping[str, Any], checker: ClaimSupportChecker, *, judge_identity: Mapping[str, str],
                    runs: int = 3, source: str = "") -> dict[str, Any]:
    """Score the judge against human labels and decide whether it may be used.

    The judge is marked calibrated only when the labels are declared real
    (``synthetic: false`` and ``counts_towards_calibration: true``), every item
    has at least two annotators, there are at least
    ``MINIMUM_CALIBRATION_ITEMS`` items, human kappa exceeds
    ``MINIMUM_HUMAN_KAPPA``, judge-human Spearman reaches ``MINIMUM_SPEARMAN``,
    and the judge is a model judge.
    """

    if runs < 1:
        raise ValueError("calibration needs at least one run per item")
    items = list(data["items"])
    per_item: list[dict[str, Any]] = []
    judge_means: list[float] = []
    human_scores: list[float] = []
    variances: list[float] = []
    unanimous = 0
    failures = 0
    for item in items:
        evidence = {str(key): str(value) for key, value in item["evidence"].items()}
        verdicts: list[Verdict] = []
        for _ in range(runs):
            try:
                verdicts.append(checker.check([item["claim"]], evidence)[0].verdict)
            except JudgeError:
                failures += 1
        if not verdicts:
            per_item.append({"item_id": item["item_id"], "judge_verdicts": [], "error": "judge_failed"})
            continue
        scores = [float(verdict_score(verdict)) for verdict in verdicts]
        mean = sum(scores) / len(scores)
        variance = sum((score - mean) ** 2 for score in scores) / len(scores)
        unanimous += len(set(verdicts)) == 1
        human = _human_score(item)
        judge_means.append(mean)
        human_scores.append(human)
        variances.append(variance)
        per_item.append({"item_id": item["item_id"], "judge_verdicts": list(verdicts), "judge_mean_score": mean,
                         "judge_variance": variance, "human_score": human, "human_labels": dict(item["labels"])})
    kappa, pairs = _human_kappa(data)
    correlation = spearman(judge_means, human_scores)
    double_labelled = sum(len(item["labels"]) >= 2 for item in items)
    real = calibration_set_is_real(data)
    reasons: list[str] = []
    if not real:
        reasons.append("labels_not_real_human: the file is synthetic or does not count towards calibration")
    if double_labelled < len(items):
        reasons.append(f"items_without_two_annotators: {len(items) - double_labelled}")
    if len(items) < MINIMUM_CALIBRATION_ITEMS:
        reasons.append(f"too_few_items: {len(items)} < {MINIMUM_CALIBRATION_ITEMS}")
    if kappa is None or kappa <= MINIMUM_HUMAN_KAPPA:
        reasons.append(f"human_kappa_not_above_{MINIMUM_HUMAN_KAPPA}")
    if correlation is None or correlation < MINIMUM_SPEARMAN:
        reasons.append(f"spearman_below_{MINIMUM_SPEARMAN}")
    if judge_identity.get("judge") != "claim-support-model":
        reasons.append("offline_judge_not_eligible: only a model judge can be calibrated for release use")
    if failures:
        reasons.append(f"judge_failures: {failures}")
    return {
        "report_format": "judge-calibration-report-v1",
        "calibration_source": source,
        "calibration_set_real_human": real,
        "judge": dict(judge_identity),
        "runs_per_item": runs,
        "item_count": len(items),
        "scored_item_count": len(judge_means),
        "annotators": list(data["annotators"]),
        "human_kappa": kappa,
        "human_kappa_pairs": pairs,
        "judge_human_spearman": correlation,
        "judge_mean_variance": (sum(variances) / len(variances)) if variances else None,
        "judge_run_agreement": (unanimous / len(judge_means)) if judge_means else None,
        "thresholds": {"minimum_items": MINIMUM_CALIBRATION_ITEMS, "human_kappa_above": MINIMUM_HUMAN_KAPPA,
                       "spearman_at_least": MINIMUM_SPEARMAN},
        "calibrated": not reasons,
        "reasons": reasons,
        "items": per_item,
    }
