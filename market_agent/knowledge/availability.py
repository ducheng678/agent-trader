"""Knowledge availability: ``as_of`` checked against git history, and the build-time index (AGT-08).

A document's ``as_of`` is self-declared front matter, so on its own it could
backdate a document into a point-in-time replay or backtest that never had
it. Two controls close that:

* **Check** (``scripts/knowledge/check_as_of.py --check``, run in CI and by
  the test suite): a document's ``as_of`` may not be earlier than the git
  commit time it was first added minus :data:`DEFAULT_TOLERANCE_SECONDS`
  (24 h), unless it is marked ``historical: true`` with a
  ``historical_source`` reference. "First added" is the first commit of the
  Markdown file, of the referenced file for an ``imported.json`` entry, and
  the first commit that contains the row id for a calendar row.
* **Index** (``knowledge/index.json``, written by ``--write`` at build time):
  per document its ``as_of``, first-commit time and effective availability
  ``available_at = max(as_of, first commit)``, plus the hash of the corpus
  files. :func:`market_agent.knowledge.corpus.load_corpus` reads it, and
  point-in-time visibility uses ``available_at``, so a document is never
  visible before it entered the repository. The index needs no git at run
  time (the Docker image has none); ``--check`` fails when it is stale.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Iterable, Mapping, Optional

INDEX_FILE = "index.json"
INDEX_SCHEMA = "knowledge-index-v1"
DEFAULT_TOLERANCE_SECONDS = 24 * 3600


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), timezone.utc).isoformat().replace("+00:00", "Z")


def corpus_files(root: Path) -> list[Path]:
    """Every corpus source file under ``root`` (the index itself excluded)."""
    return sorted(path for path in Path(root).rglob("*")
                  if path.is_file() and path.name != INDEX_FILE and "__pycache__" not in path.parts)


def corpus_sha256(root: Path) -> str:
    digest = sha256()
    for path in corpus_files(root):
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(sha256(path.read_bytes()).hexdigest().encode("ascii") + b"\n")
    return digest.hexdigest()


# --------------------------------------------------------------------------- git history


class GitHistory:
    """First-commit times from ``git log`` (``None`` for a path not committed yet)."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = Path(repo_root)
        self._cache: dict[tuple[str, str], Optional[float]] = {}
        shallow = subprocess.run(("git", "-C", str(self.repo_root), "rev-parse", "--is-shallow-repository"),
                                 check=False, capture_output=True, text=True)
        if shallow.stdout.strip() == "true":
            # A shallow clone reports every file as added at its graft commit.
            raise RuntimeError("knowledge as_of check needs the full git history (fetch-depth: 0)")

    def _log(self, *args: str) -> list[str]:
        completed = subprocess.run(("git", "-C", str(self.repo_root), "log", *args), check=False,
                                   capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError(f"git log failed: {completed.stderr.strip()[:200]}")
        return [line.strip() for line in completed.stdout.splitlines() if line.strip()]

    def first_added(self, relative: str) -> Optional[float]:
        key = ("file", relative)
        if key not in self._cache:
            stamps = self._log("--diff-filter=A", "--follow", "--format=%ct", "--", relative)
            self._cache[key] = float(stamps[-1]) if stamps else None
        return self._cache[key]

    def first_containing(self, relative: str, needle: str) -> Optional[float]:
        key = (relative, needle)
        if key not in self._cache:
            stamps = self._log("--format=%ct", f"-S{needle}", "--", relative)
            self._cache[key] = float(stamps[-1]) if stamps else None
        return self._cache[key]


@dataclass(frozen=True)
class Availability:
    doc_id: str
    source: str
    as_of: float
    first_commit_at: Optional[float]
    historical: bool
    historical_source: str

    @property
    def available_at(self) -> float:
        return max(self.as_of, self.first_commit_at if self.first_commit_at is not None else self.as_of)


def _entries(root: Path, repo_root: Path) -> Iterable[tuple[str, str, Mapping[str, str], str]]:
    """``(doc_id, source path relative to the repo, fields, git needle or "")`` for every document."""
    from market_agent.knowledge.corpus import parse_front_matter

    prefix = Path(root).resolve().relative_to(Path(repo_root).resolve()).as_posix()
    for path in sorted(Path(root).rglob("*.md")):
        if path.name.casefold() == "readme.md":
            continue
        fields, _ = parse_front_matter(path.read_text(encoding="utf-8"), document=path.name)
        yield str(fields.get("id", "")), f"{prefix}/{path.relative_to(root).as_posix()}", fields, ""
    manifest = Path(root) / "imported.json"
    if manifest.is_file():
        for entry in json.loads(manifest.read_text(encoding="utf-8")).get("documents", []):
            yield (str(entry.get("id", "")), str(entry.get("path", "")),
                   {key: str(value) for key, value in entry.items()}, "")
    calendar = Path(root) / "calendar"
    if calendar.is_dir():
        for path in sorted(calendar.glob("*.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    yield (str(row.get("id", "")), f"{prefix}/calendar/{path.name}",
                           {key: str(value) for key, value in row.items()}, str(row.get("id", "")))


def collect(root: Path, repo_root: Path, history: GitHistory) -> list[Availability]:
    from market_agent.knowledge.corpus import parse_time

    result = []
    for doc_id, source, fields, needle in _entries(root, repo_root):
        as_of = parse_time(fields.get("as_of"), field_name="as_of", document=source).timestamp()
        first = history.first_containing(source, needle) if needle else history.first_added(source)
        historical = str(fields.get("historical", "")).strip().casefold() == "true"
        result.append(Availability(doc_id, source, as_of, first, historical,
                                   str(fields.get("historical_source", "") or "").strip()))
    return result


def problems(entries: Iterable[Availability], *, tolerance_seconds: float = DEFAULT_TOLERANCE_SECONDS,
             now: Optional[float] = None) -> list[str]:
    """Documents whose ``as_of`` predates their first commit by more than the tolerance."""
    current = time.time() if now is None else now
    found = []
    for entry in entries:
        added = entry.first_commit_at if entry.first_commit_at is not None else current
        if entry.as_of >= added - tolerance_seconds:
            continue
        if entry.historical:
            if not entry.historical_source:
                found.append(f"{entry.doc_id} ({entry.source}): historical: true needs a historical_source reference")
            continue
        found.append(f"{entry.doc_id} ({entry.source}): as_of {_iso(entry.as_of)} is earlier than its first "
                     f"commit {_iso(added)} minus {tolerance_seconds / 3600:g}h; fix as_of or mark it "
                     "historical: true with a historical_source")
    return found


def build_index(root: Path, repo_root: Path, *, history: Optional[GitHistory] = None,
                now: Optional[float] = None) -> dict[str, Any]:
    """The ``knowledge-index-v1`` document (an uncommitted document counts as added ``now``)."""
    history = history or GitHistory(repo_root)
    current = time.time() if now is None else now
    documents = {}
    for entry in collect(root, repo_root, history):
        first = entry.first_commit_at if entry.first_commit_at is not None else current
        documents[entry.doc_id] = {
            "source": entry.source, "as_of": _iso(entry.as_of), "first_commit_at": _iso(first),
            "available_at": _iso(max(entry.as_of, first)), "historical": entry.historical,
        }
    return {"schema_version": INDEX_SCHEMA, "corpus_sha256": corpus_sha256(root),
            "rule": "available_at = max(as_of, first git commit of the document)",
            "documents": dict(sorted(documents.items()))}


def check_index(root: Path, repo_root: Path, *, history: Optional[GitHistory] = None,
                tolerance_seconds: float = DEFAULT_TOLERANCE_SECONDS) -> list[str]:
    """Problems with ``index.json``: missing, stale corpus hash, or entries that disagree with git."""
    path = Path(root) / INDEX_FILE
    if not path.is_file():
        return [f"{path} is missing; run scripts/knowledge/check_as_of.py --write"]
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return [f"{path} is not valid JSON"]
    if index.get("schema_version") != INDEX_SCHEMA:
        return [f"{path} must declare {INDEX_SCHEMA}"]
    found = []
    if index.get("corpus_sha256") != corpus_sha256(root):
        found.append(f"{path} is stale (corpus hash changed); run scripts/knowledge/check_as_of.py --write")
    history = history or GitHistory(repo_root)
    recorded = index.get("documents") or {}
    from market_agent.knowledge.corpus import parse_time

    for entry in collect(root, repo_root, history):
        item = recorded.get(entry.doc_id)
        if not isinstance(item, dict):
            found.append(f"{entry.doc_id}: not in {path}")
            continue
        available = parse_time(item.get("available_at"), field_name="available_at", document=entry.doc_id)
        if entry.first_commit_at is not None and available.timestamp() < entry.available_at - tolerance_seconds:
            found.append(f"{entry.doc_id}: index available_at {item.get('available_at')} is earlier than "
                         f"max(as_of, first commit) {_iso(entry.available_at)}")
    return found


def load_index(root: Path) -> dict[str, datetime]:
    """``doc_id -> available_at`` from ``index.json`` (empty when absent or unreadable)."""
    from market_agent.knowledge.corpus import KnowledgeCorpusError, parse_time

    path = Path(root) / INDEX_FILE
    try:
        index = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(index, dict) or index.get("schema_version") != INDEX_SCHEMA:
        return {}
    result = {}
    for doc_id, item in (index.get("documents") or {}).items():
        try:
            result[str(doc_id)] = parse_time(item.get("available_at"), field_name="available_at",
                                             document=str(doc_id))
        except (KnowledgeCorpusError, AttributeError):
            continue
    return result


__all__ = ["DEFAULT_TOLERANCE_SECONDS", "GitHistory", "INDEX_FILE", "build_index", "check_index", "collect",
           "corpus_sha256", "load_index", "problems"]
