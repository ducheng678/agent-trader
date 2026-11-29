"""Weekly human review queue (EVAL-11; blueprint 5.9 "Human review").

Selection, per ISO week of comparison-store rows (one item per decision; an
item carries every reason it was picked for):

==========================  =================================================
``disagreement``            completed governed run whose action differs from legacy
``large_loss``              a would-trade side at or below ``large_loss_r`` (default -0.9R)
``no_trade_big_move``       governed no-trade while the mark moved >= ``big_move`` (3%)
``low_confidence_trade``    governed would-trade with confidence < ``low_confidence`` (0.6)
``guardian_veto``           a ``veto`` security verdict, or a guardian/veto no-trade reason
``security_verdict``        any other non-allow verdict in ``runtime/security/verdicts.jsonl``
``sample``                  a deterministic 15% sample of the remaining decisions
==========================  =================================================

Reviewers label an item ``correct``, ``incorrect`` or ``ambiguous`` with a
note (and optionally the acceptable actions and the event relevance). Labelled
items export to offline ``evaluation-case-v2`` cases: suite
``event-relevance`` when relevance is at stake, else ``decision-e2e``;
provenance ``source_kind: recorded``; ``single-annotated``, or
``double-annotated`` when two reviewers agree. Every exported field passes
through :func:`market_agent.ops.structured_logging.redact` and the case is
validated by :class:`market_agent.workflow_eval_v2_dataset.EvaluationCaseV2`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any

from market_agent.convergence import decisions
from market_agent.convergence.store import HORIZONS
from market_agent.evaluation.calibration import shadow_r_multiples
from market_agent.evaluation.online.shadow import iso_week, week_bounds
from market_agent.ops.structured_logging import event_trace_id, redact, redact_text

LABELS = ("correct", "incorrect", "ambiguous")
CATEGORIES = ("disagreement", "large_loss", "no_trade_big_move", "low_confidence_trade", "guardian_veto",
              "security_verdict", "sample")
ACTIONS = ("long", "short", "no_trade")
RELEVANCE = ("relevant", "irrelevant", "ambiguous")
EXPORT_LICENSE = "internal-recorded"
_EVENT_FIELDS = ("source", "item_id", "title", "summary", "published_at", "seen_at", "url", "event_type", "category")


@dataclass(frozen=True)
class ReviewConfig:
    large_loss_r: float = -0.9
    big_move: float = 0.03
    low_confidence: float = 0.6
    sample_rate: float = 0.15


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _epoch(value: Any) -> float | None:
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


# --------------------------------------------------------------------- inputs


def load_verdicts(path: str | Path | None) -> list[dict[str, Any]]:
    """Non-allow security verdicts (``record_security_verdict`` log lines); missing file = none."""

    if not path:
        return []
    target = Path(path)
    if not target.is_file():
        return []
    verdicts = []
    for line in target.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and str(record.get("action", "allow")) != "allow":
            verdicts.append({"trace_id": str(record.get("trace_id") or ""), "ts": str(record.get("ts") or ""),
                             "stage": str(record.get("stage") or ""), "action": str(record.get("action") or "")})
    return verdicts


def load_events(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Trigger events by trace ID (``events.jsonl``), to give exported cases their real trigger."""

    if not path or not Path(path).is_file():
        return {}
    events: dict[str, dict[str, Any]] = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict) and (record.get("source") or record.get("item_id") or record.get("trace_id")):
            events[event_trace_id(record)] = {key: record[key] for key in _EVENT_FIELDS if record.get(key) is not None}
    return events


# --------------------------------------------------------------------- selection


def _move(row: Mapping[str, Any]) -> dict[str, float | None]:
    base = row.get("mark_at_decision")
    moves: dict[str, float | None] = {}
    for horizon in HORIZONS:
        mark = row.get(f"mark_{horizon}")
        moves[horizon] = (float(mark) / float(base) - 1.0) if base and mark else None
    return moves


def _r(row: Mapping[str, Any]) -> dict[str, dict[str, float | None]]:
    return {side: shadow_r_multiples(row.get(side) or {}, row) for side in ("legacy", "governed")}


def classify(row: Mapping[str, Any], verdicts: Sequence[Mapping[str, Any]], config: ReviewConfig) -> list[str]:
    reasons: list[str] = []
    legacy, governed = row.get("legacy") or {}, row.get("governed") or {}
    completed = row.get("governed_status") == "completed"
    if completed and not row.get("action_agreement"):
        reasons.append("disagreement")
    r_values = _r(row)
    for side, decision in (("legacy", legacy), ("governed", governed)):
        known = [value for value in r_values[side].values() if value is not None]
        if decisions.would_trade(decision) and known and min(known) <= config.large_loss_r:
            reasons.append("large_loss")
            break
    moves = [abs(value) for value in _move(row).values() if value is not None]
    if completed and not decisions.would_trade(governed) and moves and max(moves) >= config.big_move:
        reasons.append("no_trade_big_move")
    confidence = governed.get("confidence")
    if decisions.would_trade(governed) and confidence is not None and float(confidence) < config.low_confidence:
        reasons.append("low_confidence_trade")
    no_trade_reason = str(governed.get("no_trade_reason") or "").lower()
    if any(item.get("action") == "veto" for item in verdicts) or "guardian" in no_trade_reason or "veto" in no_trade_reason:
        reasons.append("guardian_veto")
    if any(item.get("action") != "veto" for item in verdicts):
        reasons.append("security_verdict")
    return reasons


def _sampled(key: str, rate: float) -> bool:
    return int(sha256(f"review-sample:{key}".encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF < rate


def _decision_payload(row: Mapping[str, Any], verdicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return redact({
        "workflow_id": row.get("workflow_id"), "trace_id": row.get("trace_id"), "created_at": row.get("created_at"),
        "reason": row.get("reason"), "symbol": row.get("symbol"), "governed_status": row.get("governed_status"),
        "legacy": row.get("legacy"), "governed": row.get("governed"),
        "action_agreement": bool(row.get("action_agreement")),
        "mark_at_decision": row.get("mark_at_decision"),
        "marks": {horizon: row.get(f"mark_{horizon}") for horizon in HORIZONS},
        "r_multiples": _r(row), "moves": _move(row), "verdicts": list(verdicts),
    })


def select_items(rows: Iterable[Mapping[str, Any]], verdicts: Sequence[Mapping[str, Any]], *, week: str,
                 config: ReviewConfig | None = None) -> list[dict[str, Any]]:
    """Review items for ``week`` from comparison rows and security verdicts."""

    config = config or ReviewConfig()
    start, end = week_bounds(week)
    by_trace: dict[str, list[Mapping[str, Any]]] = {}
    for verdict in verdicts:
        stamp = _epoch(verdict.get("ts"))
        if stamp is not None and start <= stamp < end:
            by_trace.setdefault(str(verdict.get("trace_id") or ""), []).append(verdict)
    items: list[dict[str, Any]] = []
    matched: set[str] = set()
    for row in rows:
        created = float(row["created_at"])
        if not start <= created < end:
            continue
        trace = str(row.get("trace_id") or "")
        row_verdicts = by_trace.get(trace, []) if trace else []
        if row_verdicts:
            matched.add(trace)
        reasons = classify(row, row_verdicts, config)
        if not reasons and _sampled(str(row.get("workflow_id")), config.sample_rate):
            reasons = ["sample"]
        if not reasons:
            continue
        items.append({
            "item_id": sha256(f"decision:{row.get('workflow_id')}".encode("utf-8")).hexdigest()[:16],
            "week": week, "categories": reasons, "workflow_id": str(row.get("workflow_id") or ""),
            "trace_id": trace, "symbol": str(row.get("symbol") or ""), "created_at": created,
            "payload": _decision_payload(row, row_verdicts),
        })
    for trace, trace_verdicts in sorted(by_trace.items()):
        if trace in matched:
            continue
        categories = []
        if any(item.get("action") == "veto" for item in trace_verdicts):
            categories.append("guardian_veto")
        if any(item.get("action") != "veto" for item in trace_verdicts):
            categories.append("security_verdict")
        first = min(_epoch(item.get("ts")) or start for item in trace_verdicts)
        items.append({
            "item_id": sha256(f"verdict:{trace}:{week}".encode("utf-8")).hexdigest()[:16],
            "week": week, "categories": categories, "workflow_id": "", "trace_id": trace, "symbol": "",
            "created_at": first, "payload": redact({"trace_id": trace, "verdicts": trace_verdicts}),
        })
    return items


# --------------------------------------------------------------------- queue


_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS review_items (item_id TEXT PRIMARY KEY, week TEXT NOT NULL, "
    "categories TEXT NOT NULL, workflow_id TEXT NOT NULL, trace_id TEXT NOT NULL, symbol TEXT NOT NULL, "
    "created_at REAL NOT NULL, selected_at REAL NOT NULL, payload_json TEXT NOT NULL, "
    "exported_case_id TEXT NOT NULL DEFAULT '', exported_at REAL)",
    "CREATE TABLE IF NOT EXISTS review_labels (item_id TEXT NOT NULL, reviewer TEXT NOT NULL, label TEXT NOT NULL, "
    "note TEXT NOT NULL, expected_actions TEXT NOT NULL, relevance TEXT NOT NULL, labelled_at REAL NOT NULL, "
    "PRIMARY KEY (item_id, reviewer))",
    "CREATE INDEX IF NOT EXISTS review_items_week ON review_items(week)",
)


class ReviewQueue:
    """SQLite review queue: ``review_items`` plus one ``review_labels`` row per item and reviewer."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10.0)
        self._connection.row_factory = sqlite3.Row
        with self._lock, self._connection:
            for statement in _SCHEMA:
                self._connection.execute(statement)

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def add(self, items: Iterable[Mapping[str, Any]], *, now: float | None = None) -> int:
        """Insert new items; an existing item gains any new categories. Returns the number inserted."""

        added = 0
        stamp = float(now if now is not None else time.time())
        with self._lock, self._connection:
            for item in items:
                existing = self._connection.execute(
                    "SELECT categories FROM review_items WHERE item_id = ?", (item["item_id"],)).fetchone()
                if existing is not None:
                    merged = list(dict.fromkeys([*json.loads(existing["categories"]), *item["categories"]]))
                    self._connection.execute(
                        "UPDATE review_items SET categories = ?, payload_json = ? WHERE item_id = ?",
                        (json.dumps(merged), json.dumps(item["payload"], sort_keys=True, default=str), item["item_id"]))
                    continue
                self._connection.execute(
                    "INSERT INTO review_items (item_id, week, categories, workflow_id, trace_id, symbol, created_at, "
                    "selected_at, payload_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (item["item_id"], item["week"], json.dumps(list(item["categories"])), item["workflow_id"],
                     item["trace_id"], item["symbol"], float(item["created_at"]), stamp,
                     json.dumps(item["payload"], sort_keys=True, default=str)))
                added += 1
        return added

    def _labels(self, item_id: str) -> list[dict[str, Any]]:
        rows = self._connection.execute(
            "SELECT * FROM review_labels WHERE item_id = ? ORDER BY reviewer", (item_id,)).fetchall()
        return [{**dict(row), "expected_actions": json.loads(row["expected_actions"])} for row in rows]

    def items(self, *, status: str | None = None, week: str | None = None) -> list[dict[str, Any]]:
        """Items with their labels; ``status`` is pending, labelled or exported."""

        query, args = "SELECT * FROM review_items", []
        if week:
            query += " WHERE week = ?"
            args.append(week)
        with self._lock:
            rows = self._connection.execute(query + " ORDER BY created_at, item_id", args).fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["categories"] = json.loads(item["categories"])
                item["payload"] = json.loads(item.pop("payload_json"))
                item["labels"] = self._labels(item["item_id"])
                item["status"] = ("exported" if item["exported_case_id"] else
                                  "labelled" if item["labels"] else "pending")
                result.append(item)
        return [item for item in result if status is None or item["status"] == status]

    def get(self, item_id: str) -> dict[str, Any] | None:
        return next((item for item in self.items() if item["item_id"] == item_id), None)

    def pending_count(self) -> int:
        with self._lock:
            return int(self._connection.execute(
                "SELECT COUNT(*) FROM review_items WHERE item_id NOT IN (SELECT item_id FROM review_labels)"
            ).fetchone()[0])

    def label(self, item_id: str, *, reviewer: str, label: str, note: str = "",
              expected_actions: Sequence[str] = (), relevance: str = "", now: float | None = None) -> None:
        reviewer = str(reviewer or "").strip()
        if not reviewer or len(reviewer) > 64:
            raise ValueError("reviewer is required (at most 64 characters)")
        if label not in LABELS:
            raise ValueError(f"label must be one of {LABELS}")
        actions = list(dict.fromkeys(str(action) for action in expected_actions))
        if any(action not in ACTIONS for action in actions):
            raise ValueError(f"expected actions must be among {ACTIONS}")
        if relevance and relevance not in RELEVANCE:
            raise ValueError(f"relevance must be one of {RELEVANCE}")
        with self._lock, self._connection:
            if self._connection.execute("SELECT 1 FROM review_items WHERE item_id = ?", (item_id,)).fetchone() is None:
                raise KeyError(f"unknown review item {item_id!r}")
            self._connection.execute(
                "INSERT OR REPLACE INTO review_labels (item_id, reviewer, label, note, expected_actions, relevance, "
                "labelled_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (item_id, reviewer, label, redact_text(str(note or ""))[:2000], json.dumps(actions), relevance,
                 float(now if now is not None else time.time())))

    def mark_exported(self, item_id: str, case_id: str, *, now: float | None = None) -> None:
        with self._lock, self._connection:
            self._connection.execute("UPDATE review_items SET exported_case_id = ?, exported_at = ? WHERE item_id = ?",
                                     (case_id, float(now if now is not None else time.time()), item_id))


# --------------------------------------------------------------------- export


def _acceptable(item: Mapping[str, Any], label: Mapping[str, Any]) -> tuple[str, ...] | None:
    """Acceptable actions implied by one reviewer's label (``None`` when it implies none)."""

    if label["expected_actions"]:
        return tuple(sorted(label["expected_actions"]))
    payload = item["payload"]
    governed = payload.get("governed") or {}
    action = str(governed.get("action") or "no_trade")
    if label["label"] == "correct":
        return (action,)
    if label["label"] != "incorrect":
        return None
    if action in {"long", "short"}:
        return ("no_trade",)
    moves = [value for value in (payload.get("moves") or {}).values() if value is not None]
    if moves:
        biggest = max(moves, key=abs)
        return ("long",) if biggest > 0 else ("short",)
    legacy = str((payload.get("legacy") or {}).get("action") or "no_trade")
    return (legacy,) if legacy != "no_trade" else None


def _relevance_at_stake(item: Mapping[str, Any], labels: Sequence[Mapping[str, Any]]) -> bool:
    payload = item["payload"]
    reasons = [str((payload.get(side) or {}).get("no_trade_reason") or "") for side in ("legacy", "governed")]
    return any(label.get("relevance") for label in labels) or any(reason.startswith("relevance_") for reason in reasons)


def _trigger_event(item: Mapping[str, Any], events: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    payload = item["payload"]
    found = events.get(item["trace_id"]) if item["trace_id"] else None
    if found and found.get("source") and found.get("item_id") and found.get("title"):
        event = {key: str(value) for key, value in found.items()}
        seen = _epoch(event.get("seen_at"))
        if seen is None or seen > float(item["created_at"]):
            event["seen_at"] = _iso(float(item["created_at"]))
        return redact(event)
    return redact({"source": "shadow-review", "item_id": item["workflow_id"] or item["item_id"],
                   "title": str(payload.get("reason") or "recorded shadow decision")[:300],
                   "seen_at": _iso(float(item["created_at"]))})


def case_from_item(item: Mapping[str, Any], *, split: str = "dev",
                   events: Mapping[str, Mapping[str, Any]] | None = None) -> tuple[dict[str, Any] | None, str]:
    """``(case, "")`` or ``(None, skip_reason)`` for one labelled item."""

    from market_agent.workflow_eval_v2_dataset import EvaluationCaseV2

    labels = list(item.get("labels") or ())
    if not labels:
        return None, "unlabelled"
    if not item.get("workflow_id") or not item.get("symbol"):
        return None, "no_decision_record"
    implied = {label["reviewer"]: _acceptable(item, label) for label in labels}
    if any(value is None for value in implied.values()):
        return None, "ambiguous_without_expected_actions"
    distinct = set(implied.values())
    relevances = {label["relevance"] for label in labels if label.get("relevance")}
    if len(distinct) != 1 or len(relevances) > 1:
        return None, "reviewers_disagree"
    acceptable = sorted(next(iter(distinct)) or (), key=ACTIONS.index)
    reviewers = sorted(implied)
    status = "double-annotated" if len(reviewers) >= 2 else "single-annotated"
    payload = item["payload"]
    as_of = _iso(float(item["created_at"]))
    relevance_case = _relevance_at_stake(item, labels)
    suite = "event-relevance" if relevance_case else "decision-e2e"
    capabilities = ["relevance"] if relevance_case else ["direction"]
    if acceptable == ["no_trade"] and not relevance_case:
        capabilities.append("abstention")
    capabilities.append("outcome")
    expected: dict[str, Any] = {"acceptable_actions": acceptable}
    if relevance_case:
        relevance = next(iter(relevances)) if relevances else (
            "irrelevant" if acceptable == ["no_trade"] else "relevant")
        expected["relevance"] = relevance
    else:
        expected["stop_side_rule"] = True
    task_input: dict[str, Any] = {"mode": "passive_event", "symbol": str(item["symbol"]), "as_of": as_of,
                                  "trigger_event": _trigger_event(item, events or {})}
    mark = payload.get("mark_at_decision")
    if mark:
        task_input["market_snapshot"] = {"as_of": as_of, "mark_price": float(mark)}
    notes = "; ".join(f"{label['reviewer']}: {label['label']}" + (f" - {label['note']}" if label["note"] else "")
                      for label in labels)
    case_id = f"rec-{item['week'].lower()}-{item['item_id']}"
    case = {
        "schema_version": "evaluation-case-v2", "case_id": case_id, "suite": suite, "split": split,
        "difficulty": "hard" if {"disagreement", "large_loss", "no_trade_big_move"} & set(item["categories"]) else "medium",
        "capabilities": capabilities, "leakage_group": f"rec-{item['trace_id'] or item['workflow_id']}",
        "provenance": {
            "source_kind": "recorded", "reference": f"convergence:{item['workflow_id']}",
            "label_status": status, "annotators": reviewers, "license": EXPORT_LICENSE, "sanitized": True,
            "notes": redact_text(f"weekly review {item['week']}; categories={','.join(item['categories'])}; {notes}")[:1500],
        },
        "task_input": task_input,
        "expected": expected,
        "recording": redact({"legacy": payload.get("legacy"), "governed": payload.get("governed"),
                             "r_multiples": payload.get("r_multiples"), "moves": payload.get("moves"),
                             "note": "recorded shadow observation; never a release decision"}),
    }
    EvaluationCaseV2.model_validate(case)
    return case, ""


def export_cases(queue: ReviewQueue, out_dir: str | Path, *, split: str = "dev",
                 events: Mapping[str, Mapping[str, Any]] | None = None,
                 now: float | None = None) -> dict[str, Any]:
    """Write every exportable labelled item as a pinned v2 dataset per suite (rewritten each time)."""

    from market_agent.workflow_eval_v2_dataset import check_case_inventory, EvaluationCaseV2

    target = Path(out_dir)
    by_suite: dict[str, list[dict[str, Any]]] = {}
    skipped: dict[str, int] = {}
    exported: list[tuple[str, str]] = []
    for item in queue.items():
        if not item["labels"]:
            continue
        case, reason = case_from_item(item, split=split, events=events)
        if case is None:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        by_suite.setdefault(case["suite"], []).append(case)
        exported.append((item["item_id"], case["case_id"]))
    written = {}
    for suite, cases in sorted(by_suite.items()):
        cases.sort(key=lambda case: case["case_id"])
        check_case_inventory([EvaluationCaseV2.model_validate(case) for case in cases])
        directory = target / f"{suite}-recorded"
        directory.mkdir(parents=True, exist_ok=True)
        corpus = "".join(json.dumps(case, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
                         for case in cases).encode("utf-8")
        (directory / "cases.jsonl").write_bytes(corpus)
        manifest = {
            "schema_version": "evaluation-dataset-v2", "dataset_id": f"{suite}-recorded",
            "dataset_version": datetime.fromtimestamp(float(now if now is not None else time.time()),
                                                      tz=timezone.utc).strftime("%Y.%m.%d"),
            "corpus_file": "cases.jsonl", "corpus_sha256": sha256(corpus).hexdigest(), "case_count": len(cases),
            "suite": suite, "source": "weekly review queue (EVAL-11)",
            "label_status_counts": {status: sum(1 for case in cases if case["provenance"]["label_status"] == status)
                                    for status in ("single-annotated", "double-annotated")},
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                                 encoding="utf-8")
        written[suite] = {"path": str(directory / "manifest.json"), "cases": len(cases)}
    for item_id, case_id in exported:
        queue.mark_exported(item_id, case_id, now=now)
    return {"datasets": written, "exported": len(exported), "skipped": skipped}


def weekly_selection(queue: ReviewQueue, rows: Sequence[Mapping[str, Any]], verdicts: Sequence[Mapping[str, Any]], *,
                     now: float, weeks: int = 1, config: ReviewConfig | None = None) -> dict[str, Any]:
    """Select the current week (and ``weeks - 1`` before it) into the queue."""

    current_start, _ = week_bounds(iso_week(now))
    summary: dict[str, Any] = {"weeks": {}, "pending": 0}
    for offset in range(max(1, weeks) - 1, -1, -1):
        week = iso_week(current_start - 7 * 86400 * offset)
        items = select_items(rows, verdicts, week=week, config=config)
        counts: dict[str, int] = {}
        for item in items:
            for category in item["categories"]:
                counts[category] = counts.get(category, 0) + 1
        summary["weeks"][week] = {"selected": len(items), "added": queue.add(items, now=now), "categories": counts}
    summary["pending"] = queue.pending_count()
    return summary
