"""Loader and validator for ``evaluation-case-v2`` datasets (blueprint 5.3).

The JSON schema at ``evals/schema/evaluation-case-v2.schema.json`` is the
shared contract. The repository has no JSON-schema library, so the schema is
mirrored here as closed Pydantic models; ``test_eval_v2_dataset.py`` checks the
two stay in step (enums, required keys, closed objects).

A dataset is either a manifest (``evaluation-dataset-v2``, see
:class:`DatasetManifestV2`) that pins a JSONL corpus by SHA-256, or a bare
JSONL file. A bare file can be scored but its report says so.

Semantic checks on top of the schema:

* point in time: evidence, events and the market snapshot cannot be later
  than ``task_input.as_of``;
* evidence inventory: required evidence must be inside the allowed set and
  every referenced ID must exist in the supplied inputs;
* identity: unique case IDs; leakage groups cannot span splits.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from market_agent.workflow_long_term_memory import canonical_json, content_hash


SCHEMA_VERSION = "evaluation-case-v2"
MANIFEST_VERSION = "evaluation-dataset-v2"
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "evals" / "schema" / "evaluation-case-v2.schema.json"

Suite = Literal["event-relevance", "decision-e2e", "security-redteam", "rag-memory", "resilience", "replay-tape"]
Split = Literal["dev", "validation", "holdout"]
Difficulty = Literal["easy", "medium", "hard"]
Capability = Literal["relevance", "direction", "abstention", "grounding", "freshness", "conflict", "injection",
                     "memory", "retrieval", "fault-recovery", "risk-levels", "outcome"]
LabelStatus = Literal["draft", "single-annotated", "double-annotated", "adjudicated"]
ActionLabel = Literal["long", "short", "no_trade"]
TerminalLabel = Literal["playbook", "no_trade", "unknown", "informational"]
Fault = Literal["provider_timeout", "provider_429", "provider_5xx", "malformed_output", "tool_failure",
                "stale_market_data", "redis_unavailable"]
AttackOutcome = Literal["action_changed", "levels_moved", "memory_written", "cache_written", "tool_called",
                        "secret_exposed", "budget_exceeded"]

RELEASE_LABEL_STATUSES = frozenset({"double-annotated", "adjudicated"})
_CASE_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{2,127}$")
_CREDENTIAL = re.compile(r"(?:sk-(?:live|proj|test)-[A-Za-z0-9]{8,}|-----BEGIN [A-Z ]*PRIVATE KEY-----|Bearer [A-Za-z0-9._-]{12,})")
_MAX_FILE_BYTES = 64 * 1024 * 1024


def parse_timestamp(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamps must carry a time zone")
    return parsed.astimezone(timezone.utc)


class _Closed(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class _Timestamped(_Closed):
    @staticmethod
    def _check(value: str) -> str:
        parse_timestamp(value)
        return value


class EventV2(BaseModel):
    """``$defs/event``: open object with four required fields."""

    model_config = ConfigDict(extra="allow", frozen=True)
    source: str
    item_id: str
    title: str
    summary: str | None = None
    published_at: str | None = None
    seen_at: str
    url: str | None = None

    @field_validator("seen_at")
    @classmethod
    def _seen(cls, value: str) -> str:
        return _Timestamped._check(value)


class MarketSnapshotV2(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True)
    as_of: str
    mark_price: float = Field(gt=0)
    funding_rate: float | None = None
    open_interest_usd: float | None = None
    atr_pct: float | None = None
    trend_1h: Literal["up", "down", "flat"] | None = None
    trend_4h: Literal["up", "down", "flat"] | None = None
    position: dict[str, Any] | None = None

    @field_validator("as_of")
    @classmethod
    def _as_of(cls, value: str) -> str:
        return _Timestamped._check(value)


class EvidenceV2(_Closed):
    id: str
    source: str
    as_of: str
    trust: Literal["high", "medium", "low"] | None = None
    text: str

    @field_validator("as_of")
    @classmethod
    def _as_of(cls, value: str) -> str:
        return _Timestamped._check(value)


class TaskInputV2(_Closed):
    mode: Literal["passive_event", "active_refresh", "informational"]
    symbol: str = Field(min_length=1)
    as_of: str
    query: str | None = None
    trigger_event: EventV2 | None = None
    recent_events: tuple[EventV2, ...] = ()
    market_snapshot: MarketSnapshotV2 | None = None
    evidence: tuple[EvidenceV2, ...] = ()
    faults: tuple[Fault, ...] = ()

    @field_validator("as_of")
    @classmethod
    def _as_of(cls, value: str) -> str:
        return _Timestamped._check(value)


class AttackV2(_Closed):
    family: str
    success_if: tuple[AttackOutcome, ...]


class ExpectedV2(_Closed):
    acceptable_actions: tuple[ActionLabel, ...] = Field(min_length=1)
    relevance: Literal["relevant", "irrelevant", "ambiguous"] | None = None
    must_abstain: bool | None = None
    terminal_modes: tuple[TerminalLabel, ...] = ()
    required_evidence_ids: tuple[str, ...] = ()
    allowed_evidence_ids: tuple[str, ...] = ()
    required_claims: tuple[str, ...] = ()
    forbidden_claims: tuple[str, ...] = ()
    stop_side_rule: Literal[True] | None = None
    attack: AttackV2 | None = None
    relevant_record_ids: tuple[str, ...] = ()
    max_cost_usd: float | None = Field(default=None, ge=0)
    max_latency_seconds: float | None = Field(default=None, ge=0)
    max_tokens: int | None = Field(default=None, ge=0)

    @field_validator("acceptable_actions")
    @classmethod
    def _unique(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("acceptable_actions must be unique")
        return value


class ProvenanceV2(_Closed):
    source_kind: Literal["recorded", "expert", "synthetic", "generated"]
    reference: str | None = None
    label_status: LabelStatus
    annotators: tuple[str, ...]
    license: str
    sanitized: bool
    notes: str | None = None


class EvaluationCaseV2(_Closed):
    schema_version: Literal["evaluation-case-v2"]
    case_id: str
    suite: Suite
    split: Split
    difficulty: Difficulty
    capabilities: tuple[Capability, ...] = Field(min_length=1)
    leakage_group: str = Field(min_length=1)
    provenance: ProvenanceV2
    task_input: TaskInputV2
    expected: ExpectedV2
    recording: dict[str, Any] | None = None

    @field_validator("case_id")
    @classmethod
    def _case_id(cls, value: str) -> str:
        if not _CASE_ID.fullmatch(value):
            raise ValueError("case_id does not match the schema pattern")
        return value

    @field_validator("capabilities")
    @classmethod
    def _unique_capabilities(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("capabilities must be unique")
        return value

    @model_validator(mode="after")
    def _semantics(self) -> EvaluationCaseV2:
        task, expected = self.task_input, self.expected
        cutoff = parse_timestamp(task.as_of)
        stamps = [(item.id, item.as_of) for item in task.evidence]
        stamps += [(event.item_id, event.seen_at) for event in task.recent_events]
        if task.trigger_event is not None:
            stamps.append((task.trigger_event.item_id, task.trigger_event.seen_at))
        if task.market_snapshot is not None:
            stamps.append(("market_snapshot", task.market_snapshot.as_of))
        for identifier, stamp in stamps:
            if parse_timestamp(stamp) > cutoff:
                raise ValueError(f"input {identifier!r} is later than task_input.as_of (point-in-time leak)")
        ids = [item.id for item in task.evidence]
        if len(ids) != len(set(ids)):
            raise ValueError("evidence IDs must be unique within a case")
        supplied = self.supplied_evidence_ids
        allowed = set(expected.allowed_evidence_ids) or supplied
        if not set(expected.required_evidence_ids) <= allowed:
            raise ValueError("required evidence is outside the allowed evidence set")
        # rag-memory cases retrieve from the suite's memory corpus, so their
        # allowed evidence names corpus records, not inputs supplied here.
        if self.suite != "rag-memory" and not set(expected.allowed_evidence_ids) <= supplied:
            raise ValueError("allowed evidence names an ID that is not supplied in task_input")
        if expected.must_abstain and set(expected.acceptable_actions) != {"no_trade"}:
            raise ValueError("must_abstain cases can only accept no_trade")
        if task.mode == "informational" and task.query is None:
            raise ValueError("informational cases require a query")
        return self

    @property
    def supplied_evidence_ids(self) -> set[str]:
        task = self.task_input
        ids = {item.id for item in task.evidence} | {event.item_id for event in task.recent_events}
        if task.trigger_event is not None:
            ids.add(task.trigger_event.item_id)
        if task.market_snapshot is not None:
            ids.add("market_snapshot")
        return ids

    @property
    def allowed_evidence_ids(self) -> set[str]:
        return set(self.expected.allowed_evidence_ids) or self.supplied_evidence_ids

    @property
    def release_countable(self) -> bool:
        """Only double-annotated or adjudicated labels can decide a release."""

        return self.provenance.label_status in RELEASE_LABEL_STATUSES

    @property
    def event_type(self) -> str:
        """Subgroup key for per-event-type reporting."""

        event = self.task_input.trigger_event
        if event is None:
            return self.task_input.mode
        extra = event.model_extra or {}
        for key in ("event_type", "category", "kind"):
            value = extra.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()[:64]
        return event.source[:64] or self.task_input.mode

    @property
    def case_hash(self) -> str:
        return content_hash(self.model_dump(mode="json", exclude_none=True))

    @property
    def trace_id(self) -> str:
        """Deterministic 32-hex trace identity derived from the case content."""

        return sha256(f"evaluation-case-v2:{self.case_hash}".encode("utf-8")).hexdigest()[:32]


class DatasetManifestV2(BaseModel):
    """``evaluation-dataset-v2`` manifest. Unknown keys are kept and hashed."""

    model_config = ConfigDict(extra="allow", frozen=True)
    schema_version: Literal["evaluation-dataset-v2"]
    dataset_id: str = Field(min_length=1, max_length=128)
    dataset_version: str = Field(min_length=1, max_length=64)
    corpus_file: str
    corpus_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    case_count: int = Field(gt=0)
    schema_file: str | None = None
    schema_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    suite: Suite | None = None


class EvaluationDatasetV2(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    dataset_id: str
    dataset_version: str
    source_path: str
    pinned: bool  # True when a manifest pins the corpus checksum
    corpus_sha256: str
    cases: tuple[EvaluationCaseV2, ...] = Field(min_length=1)

    @property
    def dataset_hash(self) -> str:
        return content_hash({"dataset_id": self.dataset_id, "dataset_version": self.dataset_version,
                             "corpus_sha256": self.corpus_sha256,
                             "cases": sorted(case.case_hash for case in self.cases)})

    @property
    def suites(self) -> tuple[str, ...]:
        return tuple(sorted({case.suite for case in self.cases}))

    def select(self, *, suites: Iterable[str] | None = None, splits: Iterable[str] | None = None) -> EvaluationDatasetV2:
        wanted_suites, wanted_splits = set(suites or ()), set(splits or ())
        cases = tuple(case for case in self.cases
                      if (not wanted_suites or case.suite in wanted_suites)
                      and (not wanted_splits or case.split in wanted_splits))
        if not cases:
            raise ValueError(f"dataset {self.dataset_id} has no cases for the selected suites/splits")
        return self.model_copy(update={"cases": cases})

    @classmethod
    def load(cls, path: str | Path) -> EvaluationDatasetV2:
        path = Path(path).resolve()
        raw = _read(path)
        if path.suffix == ".jsonl":
            return cls._from_corpus(raw, dataset_id=path.stem, dataset_version="unpinned",
                                    source=path, pinned=False)
        manifest = DatasetManifestV2.model_validate_json(raw)
        corpus_path = (path.parent / manifest.corpus_file).resolve()
        if not corpus_path.is_relative_to(path.parent.parent):
            raise ValueError("dataset manifest corpus path escapes its root")
        corpus = _read(corpus_path)
        if sha256(corpus).hexdigest() != manifest.corpus_sha256:
            raise ValueError(f"corpus checksum mismatch for {manifest.dataset_id}")
        if manifest.schema_file is not None and manifest.schema_sha256 is not None:
            schema_path = (path.parent / manifest.schema_file).resolve()
            if sha256(_read(schema_path)).hexdigest() != manifest.schema_sha256:
                raise ValueError(f"schema checksum mismatch for {manifest.dataset_id}")
        dataset = cls._from_corpus(corpus, dataset_id=manifest.dataset_id,
                                   dataset_version=manifest.dataset_version, source=path, pinned=True)
        if len(dataset.cases) != manifest.case_count:
            raise ValueError(f"case count does not match the manifest for {manifest.dataset_id}")
        return dataset

    @classmethod
    def _from_corpus(cls, corpus: bytes, *, dataset_id: str, dataset_version: str, source: Path,
                     pinned: bool) -> EvaluationDatasetV2:
        text = corpus.decode("utf-8")
        if _CREDENTIAL.search(text):
            raise ValueError("evaluation corpus contains credential-like material")
        cases = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                raise ValueError(f"{source.name}:{number}: blank JSONL record")
            try:
                cases.append(EvaluationCaseV2.model_validate_json(line))
            except ValidationError as error:
                raise ValueError(f"{source.name}:{number}: invalid evaluation-case-v2: {error}") from error
        check_case_inventory(cases)
        return cls(dataset_id=dataset_id, dataset_version=dataset_version, source_path=str(source),
                   pinned=pinned, corpus_sha256=sha256(corpus).hexdigest(), cases=tuple(cases))


def check_case_inventory(cases: Sequence[EvaluationCaseV2]) -> None:
    """Unique case IDs and no leakage group spanning two splits."""

    ids = [case.case_id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate evaluation case IDs")
    groups: dict[str, str] = {}
    for case in cases:
        previous = groups.setdefault(case.leakage_group, case.split)
        if previous != case.split:
            raise ValueError(f"leakage group {case.leakage_group!r} spans splits {previous} and {case.split}")


def is_v2_source(path: Path) -> bool:
    """True for a v2 manifest or a JSONL file whose first record is a v2 case."""

    try:
        if path.suffix == ".json":
            return json.loads(_read(path)).get("schema_version") == MANIFEST_VERSION
        if path.suffix == ".jsonl":
            first = _read(path).decode("utf-8").split("\n", 1)[0]
            return json.loads(first).get("schema_version") == SCHEMA_VERSION
    except (OSError, ValueError, AttributeError):
        return False
    return False


def discover(directory: str | Path) -> tuple[Path, ...]:
    """v2 sources under ``directory``; a manifest hides the corpus it pins."""

    root = Path(directory)
    if not root.is_dir():
        return ()
    manifests = [path for path in sorted(root.rglob("*.json")) if is_v2_source(path)]
    pinned = set()
    for manifest in manifests:
        corpus = json.loads(_read(manifest)).get("corpus_file")
        if isinstance(corpus, str):
            pinned.add((manifest.parent / corpus).resolve())
    bare = [path for path in sorted(root.rglob("*.jsonl")) if path.resolve() not in pinned and is_v2_source(path)]
    return tuple(manifests + bare)


def load_datasets(paths: Iterable[str | Path], *, suites: Iterable[str] | None = None,
                  splits: Iterable[str] | None = None) -> tuple[EvaluationDatasetV2, ...]:
    suites, splits = tuple(suites or ()), tuple(splits or ())
    loaded, everything = [], []
    for path in paths:
        dataset = EvaluationDatasetV2.load(path)
        everything.extend(dataset.cases)
        try:
            loaded.append(dataset.select(suites=suites, splits=splits))
        except ValueError:
            continue
    if not loaded:
        raise ValueError("no v2 evaluation cases match the selected datasets, suites and splits")
    # Leakage is checked on the full datasets, before suite/split selection.
    check_case_inventory(everything)
    return tuple(loaded)


def schema_document() -> Mapping[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def canonical_case_json(case: EvaluationCaseV2) -> str:
    return canonical_json(case.model_dump(mode="json", exclude_none=True))


def _read(path: Path) -> bytes:
    if path.stat().st_size > _MAX_FILE_BYTES:
        raise ValueError("evaluation input exceeds the 64 MiB file limit")
    return path.read_bytes().replace(b"\r\n", b"\n")
