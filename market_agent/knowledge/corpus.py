"""Knowledge corpus loading (AGT-08).

The corpus lives under ``knowledge/`` at the repository root (override with
``MARKET_AGENT_KNOWLEDGE_DIR``). Three kinds of input are read:

* Markdown documents (``*.md``) that start with a front-matter block::

      ---
      id: playbook-cpi-release
      title: CPI release playbook
      as_of: 2026-11-29T00:00:00Z
      valid_until: 2027-05-31T00:00:00Z
      source: internal desk playbook
      owner: trading-desk
      kind: playbook
      instruments: [BTC, ETH]
      tags: [cpi, macro, event]
      ---

  ``id``, ``title``, ``as_of``, ``valid_until``, ``source`` and ``owner`` are
  required; a document without them is refused, never loaded half-described.
* ``imported.json``: front-matter for repository documents that live
  elsewhere (runbooks, incident docs). Each entry carries the same fields plus
  ``path`` relative to the repository root, so a runbook is indexed in place
  instead of being copied and going stale.
* ``calendar/*.jsonl``: event-calendar rows (``calendar/schema.json``). Each
  row becomes one small document. Rows with ``status: example`` are
  illustrative and are skipped unless ``include_examples`` is set (tests and
  the offline evaluation only), so an invented date is never served as real.

Point in time: a document is visible at time ``t`` only when
``available_at <= t < valid_until``, where ``available_at`` is
``max(as_of, first git commit)`` from the build-time index
``knowledge/index.json`` (:mod:`market_agent.knowledge.availability`), or
``as_of`` for a document the index does not list. ``as_of`` is self-declared;
the commit time is not, so a backdated document is never visible before it
entered the repository. ``historical: true`` with a ``historical_source``
exempts a document from the CI ``as_of`` check, not from this rule.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Optional

REQUIRED_FIELDS = ("id", "title", "as_of", "valid_until", "source", "owner")
DOCUMENT_KINDS = frozenset({"playbook", "instrument_profile", "post_mortem", "template", "runbook",
                            "event", "policy", "reference"})
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,95}$")
MAX_DOCUMENT_BYTES = 256 * 1024
MAX_DOCUMENTS = 2000


class KnowledgeCorpusError(ValueError):
    """A corpus file is malformed or misses required front-matter."""


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_corpus_dir(env: Optional[Mapping[str, str]] = None) -> Path:
    source = os.environ if env is None else env
    raw = str(source.get("MARKET_AGENT_KNOWLEDGE_DIR", "") or "").strip()
    return Path(raw) if raw else repository_root() / "knowledge"


def parse_time(value: object, *, field_name: str, document: str) -> datetime:
    text = str(value or "").strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            text += "T00:00:00+00:00"
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise KnowledgeCorpusError(f"{document}: {field_name} is not an ISO timestamp") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise KnowledgeCorpusError(f"{document}: {field_name} must carry a timezone")
    return parsed.astimezone(timezone.utc)


@dataclass(frozen=True)
class KnowledgeDocument:
    doc_id: str
    title: str
    as_of: datetime
    valid_until: datetime
    source: str
    owner: str
    body: str
    kind: str = "reference"
    instruments: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    path: str = ""
    example: bool = False
    metadata: Mapping[str, str] = field(default_factory=dict)
    # Effective availability from the build-time index (None: as_of).
    available_at: Optional[datetime] = None

    def __post_init__(self) -> None:
        if not _ID_RE.fullmatch(self.doc_id):
            raise KnowledgeCorpusError(f"document id {self.doc_id!r} is invalid")
        if self.valid_until <= self.as_of:
            raise KnowledgeCorpusError(f"{self.doc_id}: valid_until must follow as_of")
        if self.kind not in DOCUMENT_KINDS:
            raise KnowledgeCorpusError(f"{self.doc_id}: unknown kind {self.kind!r}")
        for name in ("title", "source", "owner", "body"):
            if not str(getattr(self, name) or "").strip():
                raise KnowledgeCorpusError(f"{self.doc_id}: {name} is empty")

    @property
    def effective_available_at(self) -> datetime:
        """``max(as_of, available_at)``: the earliest time the document may be served."""
        return max(self.as_of, self.available_at) if self.available_at is not None else self.as_of

    def valid_at(self, at: datetime) -> bool:
        """Point-in-time visibility: available by ``at`` and not yet expired."""
        return self.effective_available_at <= at < self.valid_until


def _parse_list(value: str) -> tuple[str, ...]:
    text = value.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return tuple(item.strip().strip("'\"") for item in text.split(",") if item.strip().strip("'\""))


def parse_front_matter(text: str, *, document: str) -> tuple[dict[str, str], str]:
    """Split ``---`` front-matter (flat ``key: value`` lines) from the body."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise KnowledgeCorpusError(f"{document}: missing front-matter")
    fields: dict[str, str] = {}
    for index, line in enumerate(lines[1:], start=1):
        if line.strip() == "---":
            body = "\n".join(lines[index + 1:]).strip()
            return fields, body
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, sep, value = line.partition(":")
        if not sep or not re.fullmatch(r"[a-z_]+", key.strip()):
            raise KnowledgeCorpusError(f"{document}: bad front-matter line {index}")
        fields[key.strip()] = value.strip().strip("'\"") if not value.strip().startswith("[") else value.strip()
    raise KnowledgeCorpusError(f"{document}: unterminated front-matter")


def document_from_fields(fields: Mapping[str, object], body: str, *, document: str, path: str = "") -> KnowledgeDocument:
    missing = [name for name in REQUIRED_FIELDS if not str(fields.get(name, "") or "").strip()]
    if missing:
        raise KnowledgeCorpusError(f"{document}: front-matter misses {', '.join(missing)}")

    def as_tuple(name: str) -> tuple[str, ...]:
        value = fields.get(name, ())
        if isinstance(value, str):
            return _parse_list(value)
        return tuple(str(item) for item in value or ())  # type: ignore[union-attr]

    known = set(REQUIRED_FIELDS) | {"kind", "instruments", "tags", "path", "status"}
    return KnowledgeDocument(
        doc_id=str(fields["id"]).strip(),
        title=str(fields["title"]).strip(),
        as_of=parse_time(fields["as_of"], field_name="as_of", document=document),
        valid_until=parse_time(fields["valid_until"], field_name="valid_until", document=document),
        source=str(fields["source"]).strip(),
        owner=str(fields["owner"]).strip(),
        body=body,
        kind=str(fields.get("kind", "reference") or "reference").strip(),
        instruments=tuple(item.upper() for item in as_tuple("instruments")),
        tags=tuple(item.casefold() for item in as_tuple("tags")),
        path=path,
        example=str(fields.get("status", "") or "").strip().casefold() == "example",
        metadata={str(key): str(value) for key, value in fields.items() if key not in known},
    )


def _read_text(path: Path) -> str:
    if path.stat().st_size > MAX_DOCUMENT_BYTES:
        raise KnowledgeCorpusError(f"{path.name}: document exceeds {MAX_DOCUMENT_BYTES} bytes")
    return path.read_text(encoding="utf-8")


def _markdown_documents(root: Path) -> Iterable[KnowledgeDocument]:
    for path in sorted(root.rglob("*.md")):
        relative = path.relative_to(root).as_posix()
        if path.name.casefold() == "readme.md":
            continue
        fields, body = parse_front_matter(_read_text(path), document=relative)
        yield document_from_fields(fields, body, document=relative, path="knowledge/" + relative)


def _imported_documents(root: Path, repo_root: Path) -> Iterable[KnowledgeDocument]:
    manifest = root / "imported.json"
    if not manifest.exists():
        return
    entries = json.loads(_read_text(manifest))
    if not isinstance(entries, dict) or not isinstance(entries.get("documents"), list):
        raise KnowledgeCorpusError("imported.json: expected {\"documents\": [...]}")
    for entry in entries["documents"]:
        if not isinstance(entry, dict) or not str(entry.get("path", "")).strip():
            raise KnowledgeCorpusError("imported.json: every entry needs a path")
        relative = str(entry["path"]).strip()
        target = (repo_root / relative).resolve()
        if repo_root.resolve() not in target.parents:
            raise KnowledgeCorpusError(f"imported.json: {relative} is outside the repository")
        text = _read_text(target)
        if text.lstrip().startswith("---"):
            _, text = parse_front_matter(text, document=relative)
        yield document_from_fields(entry, text.strip(), document=relative, path=relative)


def _calendar_documents(root: Path) -> Iterable[KnowledgeDocument]:
    folder = root / "calendar"
    if not folder.is_dir():
        return
    for path in sorted(folder.glob("*.jsonl")):
        for number, line in enumerate(_read_text(path).splitlines(), start=1):
            if not line.strip():
                continue
            where = f"calendar/{path.name}:{number}"
            try:
                row = json.loads(line)
            except ValueError as error:
                raise KnowledgeCorpusError(f"{where}: invalid JSON") from error
            yield calendar_row_document(row, where=where)


def calendar_row_document(row: Mapping[str, object], *, where: str) -> KnowledgeDocument:
    required = ("id", "event", "scheduled_at", "as_of", "valid_until", "source", "owner", "status")
    missing = [name for name in required if not str(row.get(name, "") or "").strip()]
    if missing:
        raise KnowledgeCorpusError(f"{where}: calendar row misses {', '.join(missing)}")
    status = str(row["status"]).strip().casefold()
    if status not in {"confirmed", "tentative", "example"}:
        raise KnowledgeCorpusError(f"{where}: status must be confirmed, tentative or example")
    scheduled = parse_time(row["scheduled_at"], field_name="scheduled_at", document=where)
    label = "ILLUSTRATIVE EXAMPLE, not a real schedule. " if status == "example" else ""
    body = (f"{label}{row['event']} scheduled at {scheduled.isoformat()} "
            f"(status {status}). Impact: {row.get('impact', 'unknown')}. "
            f"Instruments: {', '.join(str(item) for item in row.get('instruments', []) or [])}. "  # type: ignore[union-attr]
            f"{row.get('notes', '')}").strip()
    fields: dict[str, object] = {
        "id": row["id"], "title": f"Event calendar: {row['event']}", "as_of": row["as_of"],
        "valid_until": row["valid_until"], "source": row["source"], "owner": row["owner"],
        "kind": "event", "instruments": row.get("instruments", []) or [],
        "tags": ["calendar", *(row.get("tags", []) or [])],  # type: ignore[misc]
        "status": status, "scheduled_at": scheduled.isoformat(),
    }
    return document_from_fields(fields, body, document=where, path="knowledge/" + where)


@dataclass(frozen=True)
class KnowledgeCorpus:
    documents: tuple[KnowledgeDocument, ...]
    root: str = ""

    def __post_init__(self) -> None:
        ids = [document.doc_id for document in self.documents]
        if len(set(ids)) != len(ids):
            duplicates = sorted({item for item in ids if ids.count(item) > 1})
            raise KnowledgeCorpusError(f"duplicate document ids: {', '.join(duplicates)}")
        if len(ids) > MAX_DOCUMENTS:
            raise KnowledgeCorpusError("knowledge corpus exceeds its document bound")

    def get(self, doc_id: str) -> Optional[KnowledgeDocument]:
        return next((document for document in self.documents if document.doc_id == doc_id), None)


def load_corpus(root: Optional[Path] = None, *, include_examples: bool = False,
                repo_root: Optional[Path] = None) -> KnowledgeCorpus:
    """Load and validate every document. Any malformed file fails the whole load."""
    folder = Path(root) if root is not None else default_corpus_dir()
    base = Path(repo_root) if repo_root is not None else repository_root()
    if not folder.is_dir():
        return KnowledgeCorpus(documents=(), root=str(folder))
    loaded = [*_markdown_documents(folder), *_imported_documents(folder, base),
              *_calendar_documents(folder)]
    # ``status: example`` documents are illustrative; they never reach a
    # production prompt.
    documents = [item for item in loaded if include_examples or not item.example]
    from market_agent.knowledge.availability import load_index

    availability = load_index(folder)
    documents = [replace(item, available_at=availability[item.doc_id]) if item.doc_id in availability else item
                 for item in documents]
    return KnowledgeCorpus(documents=tuple(documents), root=str(folder))
