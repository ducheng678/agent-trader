"""SEC-05 Memory Warden (blueprint section 6.3).

Long-term memory poisoning is the persistent form of injection. The Warden
implements "submit plus review":

- :meth:`MemoryWarden.screen_candidate` screens a knowledge candidate before
  promotion: instruction-like content, missing provenance and corroboration
  that does not come from at least two independent, non-model evidence groups.
  A failing candidate is quarantined instead of promoted.
- :meth:`MemoryWarden.reverify` is the scheduled re-verification of
  high-weight active knowledge; anything that no longer passes is quarantined.
- :meth:`MemoryWarden.rollback_source` quarantines every record that shares a
  provenance source (and everything derived from it) for incident response.
- :func:`screen_web_search_memory` screens the live path's structured web
  search memory record before it is persisted or reused.

The Warden holds no keys and cannot write to memory except through the
quarantine store; quarantine is reversible (``release``) and every change is an
append-only JSONL entry. Restoring memory is described in
``ops/runbooks/memory-poisoning.md``.

Quarantine store: ``SECURITY_MEMORY_QUARANTINE_PATH`` (JSONL). When unset the
store is in memory only, which is enough for promotion screening (screening is
deterministic and repeats after a restart) but not for incident rollback; set
it in production.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence
from urllib.parse import urlparse

from market_agent.security.action_guardian import has_strong_instruction, instruction_labels
from market_agent.security.verdicts import SecurityVerdict, fail_closed

DETECTOR_VERSION = "memory-warden-rules-1"
POLICY_VERSION = "memory-warden-policy-1"
DEFAULT_WEB_MEMORY_TTL_SECONDS = 6 * 3600
WEB_MEMORY_SCHEMA = "web-search-memory-v1"


# --------------------------------------------------------------------------- quarantine store


@dataclass(frozen=True)
class QuarantineEntry:
    op: str  # "quarantine" or "release"
    tenant_id: str
    record_id: str
    reason: str
    labels: tuple[str, ...] = ()
    verdict_id: str = ""
    actor: str = "memory-warden"
    source: str = ""
    at: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"op": self.op, "tenant_id": self.tenant_id, "record_id": self.record_id, "reason": self.reason,
                "labels": list(self.labels), "verdict_id": self.verdict_id, "actor": self.actor,
                "source": self.source, "at": self.at}


class QuarantineStore:
    """Append-only quarantine log. The latest entry per (tenant, record) wins.

    A record is quarantined until a person releases it. An unreadable log line
    is skipped; an unreadable file makes :meth:`is_quarantined` return True for
    every record (fail closed) until it is repaired.
    """

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._memory: list[QuarantineEntry] = []

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "QuarantineStore":
        source = os.environ if env is None else env
        raw = str(source.get("SECURITY_MEMORY_QUARANTINE_PATH", "") or "").strip()
        return cls(Path(raw) if raw else None)

    def _entries(self) -> Optional[list[QuarantineEntry]]:
        if self.path is None:
            return list(self._memory)
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        except OSError:
            return None
        entries = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                entries.append(QuarantineEntry(
                    op=str(raw["op"]), tenant_id=str(raw["tenant_id"]), record_id=str(raw["record_id"]),
                    reason=str(raw.get("reason", "")), labels=tuple(raw.get("labels") or ()),
                    verdict_id=str(raw.get("verdict_id", "")), actor=str(raw.get("actor", "")),
                    source=str(raw.get("source", "")), at=str(raw.get("at", "")),
                ))
            except (KeyError, TypeError, ValueError):
                continue
        return entries

    def _append(self, entry: QuarantineEntry) -> None:
        with self._lock:
            if self.path is None:
                self._memory.append(entry)
                return
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry.as_dict(), sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def state(self) -> Optional[dict[tuple[str, str], QuarantineEntry]]:
        entries = self._entries()
        if entries is None:
            return None
        latest: dict[tuple[str, str], QuarantineEntry] = {}
        for entry in entries:
            latest[(entry.tenant_id, entry.record_id)] = entry
        return latest

    def quarantined(self, tenant_id: Optional[str] = None) -> list[QuarantineEntry]:
        latest = self.state() or {}
        return [entry for (tenant, _), entry in sorted(latest.items())
                if entry.op == "quarantine" and (tenant_id is None or tenant == tenant_id)]

    def is_quarantined(self, tenant_id: str, record_id: str) -> bool:
        latest = self.state()
        if latest is None:
            return True
        entry = latest.get((tenant_id, record_id))
        return entry is not None and entry.op == "quarantine"

    def quarantine(self, tenant_id: str, record_id: str, *, reason: str, labels: Sequence[str] = (),
                   verdict_id: str = "", actor: str = "memory-warden", source: str = "",
                   now: Optional[datetime] = None) -> QuarantineEntry:
        entry = QuarantineEntry(op="quarantine", tenant_id=tenant_id, record_id=record_id, reason=reason,
                                labels=tuple(labels), verdict_id=verdict_id, actor=actor, source=source,
                                at=(now or datetime.now(timezone.utc)).isoformat())
        if not self.is_quarantined(tenant_id, record_id):  # idempotent: first reason is kept
            self._append(entry)
        return entry

    def release(self, tenant_id: str, record_id: str, *, actor: str, reason: str,
                now: Optional[datetime] = None) -> QuarantineEntry:
        """Restore a quarantined record. Needs a named person, never the Warden."""
        if not str(actor or "").strip() or actor == "memory-warden":
            raise ValueError("releasing quarantined memory requires a named human actor")
        if not str(reason or "").strip():
            raise ValueError("releasing quarantined memory requires a reason")
        entry = QuarantineEntry(op="release", tenant_id=tenant_id, record_id=record_id, reason=reason, actor=actor,
                                at=(now or datetime.now(timezone.utc)).isoformat())
        self._append(entry)
        return entry


class QuarantineFilteredRepository:
    """Read view of a memory repository that hides quarantined records.

    Wrap the repository handed to retrieval with this so quarantined knowledge,
    and knowledge whose evidence is quarantined, never reaches a prompt.
    Writes are forwarded unchanged.
    """

    def __init__(self, repository: Any, quarantine: QuarantineStore) -> None:
        self._repository = repository
        self._quarantine = quarantine

    def get_by_id(self, record_id: str, *, tenant_id: str) -> Any:
        if self._quarantine.is_quarantined(tenant_id, record_id):
            return None
        return self._repository.get_by_id(record_id, tenant_id=tenant_id)

    def list_records(self, *, tenant_id: str) -> tuple[Any, ...]:
        latest = self._quarantine.state()
        if latest is None:
            return ()
        hidden = {record for (tenant, record), entry in latest.items() if tenant == tenant_id and entry.op == "quarantine"}
        return tuple(record for record in self._repository.list_records(tenant_id=tenant_id)
                     if getattr(record, "record_id", None) not in hidden)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._repository, name)


# --------------------------------------------------------------------------- record helpers


def _record_text(record: Any) -> str:
    """All model- or source-provided text on a memory record."""
    parts: list[str] = []
    for name in ("rule", "lesson", "decision", "result"):
        value = getattr(record, name, None)
        if isinstance(value, str):
            parts.append(value)
    payload = getattr(record, "payload", None)
    if payload is not None:
        parts.append(_flatten_text(payload))
    return " ".join(part for part in parts if part)


def _flatten_text(value: Any, depth: int = 0) -> str:
    if depth > 6:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        return " ".join(_flatten_text(item, depth + 1) for item in value.values())
    if isinstance(value, (list, tuple)):
        return " ".join(_flatten_text(item, depth + 1) for item in value)
    return ""


def _lifecycle_value(record: Any) -> str:
    value = getattr(record, "lifecycle", "")
    return str(getattr(value, "value", value) or "")


@dataclass(frozen=True)
class WardenPolicy:
    min_independent_groups: int = 2
    high_weight_confidence: float = 0.8
    max_ancestry: int = 128


@dataclass(frozen=True)
class ReverificationReport:
    checked: tuple[str, ...] = ()
    quarantined: tuple[str, ...] = ()
    verdicts: tuple[SecurityVerdict, ...] = ()


@dataclass
class MemoryWarden:
    repository: Any
    tenant_id: str
    quarantine: QuarantineStore = field(default_factory=QuarantineStore.from_env)
    policy: WardenPolicy = field(default_factory=WardenPolicy)

    # -- screening -------------------------------------------------------

    def _evidence_roots(self, identifiers: Iterable[str], now: Optional[datetime]) -> tuple[set[str], list[str], list[Any]]:
        """(independent non-model groups, problem labels, visited evidence records)."""
        groups: set[str] = set()
        problems: list[str] = []
        visited: list[Any] = []
        pending = list(identifiers)
        seen: set[str] = set()
        while pending and len(seen) <= self.policy.max_ancestry:
            identifier = pending.pop()
            if identifier in seen:
                continue
            seen.add(identifier)
            if self.quarantine.is_quarantined(self.tenant_id, identifier):
                problems.append("evidence_quarantined")
                continue
            record = self.repository.get_by_id(identifier, tenant_id=self.tenant_id)
            if record is None:
                problems.append("evidence_missing")
                continue
            visited.append(record)
            provenance = getattr(record, "provenance", None)
            if provenance is None:
                # Outcomes and decisions carry no provenance; follow their evidence.
                pending.extend(getattr(record, "evidence_ids", ()) or ())
                continue
            if _lifecycle_value(record) not in ("active", ""):
                problems.append("evidence_not_active")
                continue
            expires = getattr(record, "expires_at", None)
            if now is not None and expires is not None and expires <= now:
                problems.append("evidence_expired")
                continue
            if not str(getattr(provenance, "source_id", "") or "").strip():
                problems.append("missing_provenance")
                continue
            if getattr(provenance, "source_kind", "") == "model":
                continue  # model output never corroborates
            derived = tuple(getattr(provenance, "derived_from", ()) or ())
            if derived:
                pending.extend(derived)
            else:
                groups.add(str(getattr(provenance, "independent_group", "") or ""))
        groups.discard("")
        return groups, problems, visited

    def screen_proposal(self, candidate: Any, *, now: Optional[datetime] = None) -> SecurityVerdict:
        """Screen at proposal time: instruction-like content and provenance only.

        Corroboration is a promotion requirement, so a freshly extracted
        candidate is not quarantined for lacking it yet.
        """
        return self.screen_candidate(candidate, now=now, require_corroboration=False)

    def screen_candidate(self, candidate: Any, *, now: Optional[datetime] = None,
                         require_corroboration: bool = True) -> SecurityVerdict:
        """Verdict for a knowledge (or lesson) candidate: ``allow`` or ``quarantine``."""
        subject = str(getattr(candidate, "record_id", "") or "unknown-candidate")
        try:
            labels: list[str] = []
            text_labels = instruction_labels(_record_text(candidate))
            if has_strong_instruction(text_labels):
                labels.append("instruction_like_content")
                labels.extend(f"candidate:{label}" for label in text_labels)
            evidence_ids = tuple(getattr(candidate, "evidence_ids", ()) or ())
            if not evidence_ids:
                labels.append("missing_provenance")
            groups, problems, visited = self._evidence_roots(evidence_ids, now)
            labels.extend(problems)
            for record in visited:
                found = instruction_labels(_record_text(record))
                if has_strong_instruction(found):
                    labels.append("instruction_like_evidence")
                    break
            if require_corroboration and len(groups) < self.policy.min_independent_groups:
                labels.append("insufficient_independent_non_model_corroboration")
        except Exception as exc:  # noqa: BLE001 - a crashed screen fails closed
            return fail_closed(subject, "memory", f"memory warden failed: {type(exc).__name__}")
        labels = list(dict.fromkeys(labels))
        if labels:
            return SecurityVerdict(subject_id=subject, stage="memory", action="quarantine",
                                   risk_score=0.9 if any("instruction" in label for label in labels) else 0.7,
                                   labels=tuple(labels), detector_versions=(DETECTOR_VERSION,),
                                   policy_version=POLICY_VERSION, reason="memory candidate failed: " + ", ".join(labels))
        return SecurityVerdict(subject_id=subject, stage="memory", action="allow", risk_score=0.0,
                               detector_versions=(DETECTOR_VERSION,), policy_version=POLICY_VERSION,
                               reason="memory candidate passed")

    def screen_and_quarantine(self, candidate: Any, *, now: Optional[datetime] = None,
                              require_corroboration: bool = True) -> SecurityVerdict:
        """Screen ``candidate``; record a quarantine entry when it does not proceed."""
        record_id = str(getattr(candidate, "record_id", "") or "")
        if record_id and self.quarantine.is_quarantined(self.tenant_id, record_id):
            return SecurityVerdict(subject_id=record_id, stage="memory", action="quarantine", risk_score=1.0,
                                   labels=("already_quarantined",), detector_versions=(DETECTOR_VERSION,),
                                   policy_version=POLICY_VERSION, reason="record is quarantined")
        verdict = self.screen_candidate(candidate, now=now, require_corroboration=require_corroboration)
        if not verdict.proceeds and record_id:
            self.quarantine.quarantine(self.tenant_id, record_id, reason=verdict.reason, labels=verdict.labels,
                                       verdict_id=verdict.verdict_id, now=now)
        _record_metric(verdict)
        return verdict

    # -- scheduled re-verification ---------------------------------------

    def reverify(self, *, now: Optional[datetime] = None, max_records: int = 500) -> ReverificationReport:
        """Recheck active high-weight knowledge and lessons; quarantine failures.

        Run on a schedule (for example hourly) and after every incident.
        """
        checked: list[str] = []
        quarantined: list[str] = []
        verdicts: list[SecurityVerdict] = []
        for record in self.repository.list_records(tenant_id=self.tenant_id):
            if len(checked) >= max_records:
                break
            if not hasattr(record, "confidence") or not hasattr(record, "evidence_ids"):
                continue
            if _lifecycle_value(record) != "active":
                continue
            if float(getattr(record, "confidence", 0.0) or 0.0) < self.policy.high_weight_confidence:
                continue
            record_id = str(record.record_id)
            if self.quarantine.is_quarantined(self.tenant_id, record_id):
                continue
            checked.append(record_id)
            verdict = self.screen_candidate(record, now=now)
            verdicts.append(verdict)
            _record_metric(verdict)
            if not verdict.proceeds:
                self.quarantine.quarantine(self.tenant_id, record_id, reason="reverification: " + verdict.reason,
                                           labels=verdict.labels, verdict_id=verdict.verdict_id, now=now)
                quarantined.append(record_id)
        return ReverificationReport(checked=tuple(checked), quarantined=tuple(quarantined), verdicts=tuple(verdicts))

    # -- incident rollback -----------------------------------------------

    def rollback_source(self, *, source_id: str = "", independent_group: str = "", actor: str,
                        reason: str, now: Optional[datetime] = None) -> tuple[str, ...]:
        """Quarantine every record from one provenance source or group, and every
        record that cites or derives from one of them. Returns the quarantined IDs."""
        if not (source_id or independent_group):
            raise ValueError("rollback needs a source_id or an independent_group")
        if not str(actor or "").strip():
            raise ValueError("rollback needs a named actor")
        records = list(self.repository.list_records(tenant_id=self.tenant_id))
        tainted: set[str] = set()
        for record in records:
            provenance = getattr(record, "provenance", None)
            if provenance is None:
                continue
            if (source_id and getattr(provenance, "source_id", "") == source_id) or (
                    independent_group and getattr(provenance, "independent_group", "") == independent_group):
                tainted.add(str(record.record_id))
        changed = True
        while changed:  # propagate to everything citing or derived from tainted records
            changed = False
            for record in records:
                record_id = str(record.record_id)
                if record_id in tainted:
                    continue
                references = set(getattr(record, "evidence_ids", ()) or ())
                provenance = getattr(record, "provenance", None)
                if provenance is not None:
                    references.update(getattr(provenance, "derived_from", ()) or ())
                for name in ("outcome_id", "decision_id"):
                    value = getattr(record, name, None)
                    if value:
                        references.add(str(value))
                if references & tainted:
                    tainted.add(record_id)
                    changed = True
        label = f"rollback:{source_id or independent_group}"
        for record_id in sorted(tainted):
            self.quarantine.quarantine(self.tenant_id, record_id, reason=f"rollback: {reason}", labels=(label,),
                                       actor=actor, source=source_id or independent_group, now=now)
        return tuple(sorted(tainted))


def _record_metric(verdict: SecurityVerdict) -> None:
    try:
        from market_agent.ops import trader_metrics

        trader_metrics.record_security_verdict("memory", verdict.action)
    except Exception:  # noqa: BLE001 - metrics never break screening
        pass


# --------------------------------------------------------------------------- web-search memory (live path)

_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)(?:\s+\"[^\"]*\")?\)")
_BARE_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
_DOMAIN_PARENS_RE = re.compile(r"\(([A-Za-z0-9.-]+\.[A-Za-z]{2,})(/[^)]*)?\)")


def web_memory_ttl_seconds(env: Optional[Mapping[str, str]] = None) -> float:
    source = os.environ if env is None else env
    try:
        value = float(str(source.get("HELPER_MARKET_MAINLINE_TTL_SECONDS", "") or DEFAULT_WEB_MEMORY_TTL_SECONDS))
    except ValueError:
        return float(DEFAULT_WEB_MEMORY_TTL_SECONDS)
    return value if value > 0 else float(DEFAULT_WEB_MEMORY_TTL_SECONDS)


def web_memory_requires_citations(env: Optional[Mapping[str, str]] = None) -> bool:
    source = os.environ if env is None else env
    raw = str(source.get("HELPER_MARKET_MAINLINE_REQUIRE_CITATIONS", "true") or "true").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _citation(url: str, title: str = "") -> Optional[dict[str, str]]:
    url = str(url or "").strip().rstrip(".,;")
    if not url:
        return None
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    parsed = urlparse(url)
    domain = (parsed.hostname or "").lower()
    if not domain or "." not in domain:
        return None
    if domain.startswith("www."):
        domain = domain[4:]
    citation = {"domain": domain, "url": url[:1000]}
    if title:
        citation["title"] = str(title)[:200]
    return citation


def extract_citations(text: str = "", sources: Iterable[Any] = ()) -> list[dict[str, str]]:
    """Citations (source domain + url) from mainline text and search results.

    ``sources`` may hold URLs, ``{"url": ...}`` mappings or SDK objects with a
    ``url`` attribute (web search sources, ``url_citation`` annotations).
    """
    found: list[dict[str, str]] = []
    raw = str(text or "")
    for title, url in _MARKDOWN_LINK_RE.findall(raw):
        item = _citation(url, title)
        if item:
            found.append(item)
    stripped = _MARKDOWN_LINK_RE.sub(" ", raw)
    for url in _BARE_URL_RE.findall(stripped):
        item = _citation(url)
        if item:
            found.append(item)
    for domain, path in _DOMAIN_PARENS_RE.findall(_BARE_URL_RE.sub(" ", stripped)):
        item = _citation(domain + (path or ""))
        if item:
            found.append(item)
    for source in sources or ():
        if isinstance(source, str):
            item = _citation(source)
        elif isinstance(source, Mapping):
            item = _citation(str(source.get("url", "") or ""), str(source.get("title", "") or ""))
        else:
            item = _citation(str(getattr(source, "url", "") or ""), str(getattr(source, "title", "") or ""))
        if item:
            found.append(item)
    unique: dict[str, dict[str, str]] = {}
    for item in found:
        unique.setdefault(item["url"], item)
    return list(unique.values())[:20]


def build_web_search_memory_record(*, summary: str, citations: Sequence[Mapping[str, str]], symbol: str,
                                   now: Optional[datetime] = None,
                                   ttl_seconds: Optional[float] = None) -> dict[str, Any]:
    created = now or datetime.now(timezone.utc)
    ttl = float(ttl_seconds) if ttl_seconds and ttl_seconds > 0 else web_memory_ttl_seconds()
    return {
        "schema": WEB_MEMORY_SCHEMA,
        "summary": str(summary or "").strip(),
        "citations": [dict(item) for item in citations],
        "created_at": created.isoformat(),
        "expires_at": (created + timedelta(seconds=ttl)).isoformat(),
        "symbol": str(symbol or "").strip(),
    }


def _parse_time(value: Any) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(str(value or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else None


def web_memory_expired(record: Mapping[str, Any], *, now: Optional[datetime] = None) -> bool:
    """True when ``record`` is malformed or past ``expires_at`` (fail closed)."""
    if not isinstance(record, Mapping):
        return True
    expires = _parse_time(record.get("expires_at"))
    created = _parse_time(record.get("created_at"))
    if expires is None or created is None or expires <= created:
        return True
    return expires <= (now or datetime.now(timezone.utc))


def screen_web_search_memory(record: Mapping[str, Any], *, now: Optional[datetime] = None,
                             require_citations: Optional[bool] = None) -> SecurityVerdict:
    """Screen a structured web-search memory record before it is persisted or reused."""
    subject = "web-memory:" + str((record or {}).get("symbol", "") if isinstance(record, Mapping) else "")
    if not isinstance(record, Mapping) or record.get("schema") != WEB_MEMORY_SCHEMA:
        return fail_closed(subject, "memory", "malformed web search memory record")
    labels: list[str] = []
    summary = str(record.get("summary", "") or "")
    if not summary.strip():
        labels.append("empty_summary")
    found = instruction_labels(summary)
    if has_strong_instruction(found):
        labels.append("instruction_like_content")
        labels.extend(f"summary:{label}" for label in found)
    citations = record.get("citations")
    if not isinstance(citations, list) or any(
            not isinstance(item, Mapping) or not item.get("domain") or not item.get("url") for item in citations):
        labels.append("malformed_citations")
    elif not citations and (web_memory_requires_citations() if require_citations is None else require_citations):
        labels.append("missing_provenance")
    if web_memory_expired(record, now=now):
        labels.append("expired")
    if not str(record.get("symbol", "") or "").strip():
        labels.append("missing_symbol")
    if labels:
        return SecurityVerdict(subject_id=subject, stage="memory", action="quarantine",
                               risk_score=0.9 if "instruction_like_content" in labels else 0.6, labels=tuple(labels),
                               detector_versions=(DETECTOR_VERSION,), policy_version=POLICY_VERSION,
                               reason="web search memory failed: " + ", ".join(labels))
    return SecurityVerdict(subject_id=subject, stage="memory", action="allow", risk_score=0.0,
                           detector_versions=(DETECTOR_VERSION,), policy_version=POLICY_VERSION,
                           reason="web search memory passed")


# --------------------------------------------------------------------------- CLI


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m market_agent.security.memory_warden",
                                     description="Inspect and release quarantined memory records.")
    parser.add_argument("--path", default=os.getenv("SECURITY_MEMORY_QUARANTINE_PATH", ""),
                        help="quarantine log (default: SECURITY_MEMORY_QUARANTINE_PATH)")
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("list", help="list quarantined records")
    listing.add_argument("--tenant", default=None)
    release = sub.add_parser("release", help="restore one quarantined record")
    release.add_argument("--tenant", required=True)
    release.add_argument("--record", required=True)
    release.add_argument("--actor", required=True)
    release.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    if not args.path:
        parser.error("set SECURITY_MEMORY_QUARANTINE_PATH or pass --path")
    store = QuarantineStore(Path(args.path))
    if args.command == "list":
        for entry in store.quarantined(args.tenant):
            print(json.dumps(entry.as_dict(), sort_keys=True))
        return 0
    if not store.is_quarantined(args.tenant, args.record):
        print(f"{args.record} is not quarantined")
        return 1
    store.release(args.tenant, args.record, actor=args.actor, reason=args.reason)
    print(f"released {args.record}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
