"""SQLite comparison store for shadow decisions (one row per trace and run).

Each row holds both normalised decisions (see :mod:`.decisions`), their
agreement, entry/stop deltas, confidence, latency and cost, the mark price at
decision time and, filled in later by the outcome job, the mark at +1h, +4h
and +24h. The store is written only by the shadow worker and the outcome job,
never by the main loop.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

HORIZONS: Dict[str, float] = {"1h": 3600.0, "4h": 4 * 3600.0, "24h": 24 * 3600.0}
# A mark taken later than horizon + tolerance is recorded as missed, not as the horizon's price.
HORIZON_TOLERANCE_SECONDS = 1800.0

_COLUMNS = (
    "workflow_id TEXT PRIMARY KEY",
    "trace_id TEXT NOT NULL",
    "created_at REAL NOT NULL",
    "reason TEXT NOT NULL",
    "symbol TEXT NOT NULL",
    "decision_source TEXT NOT NULL",
    "governed_status TEXT NOT NULL",
    "legacy_json TEXT NOT NULL",
    "governed_json TEXT NOT NULL",
    "legacy_action TEXT NOT NULL",
    "governed_action TEXT NOT NULL",
    "action_agreement INTEGER NOT NULL",
    "direction_agreement INTEGER NOT NULL",
    "entry_delta REAL",
    "stop_delta REAL",
    "legacy_confidence REAL",
    "governed_confidence REAL",
    "legacy_latency_ms REAL",
    "governed_latency_ms REAL",
    "legacy_cost_usd REAL",
    "governed_cost_usd REAL",
    "governed_no_trade_reason TEXT NOT NULL DEFAULT ''",
    "error TEXT NOT NULL DEFAULT ''",
    "mark_at_decision REAL",
    "mark_1h REAL", "mark_1h_at REAL",
    "mark_4h REAL", "mark_4h_at REAL",
    "mark_24h REAL", "mark_24h_at REAL",
    "outcome_status TEXT NOT NULL DEFAULT 'pending'",
    # EVAL-10: the governed decision's calibration-only features (trigger
    # trust, evidence count, snapshot cross-check status, degradation rung),
    # JSON, for future calibration fits. Added after the first release.
    "calibration_features_json TEXT NOT NULL DEFAULT '{}'",
)
# Columns added after the table first shipped: ``ALTER TABLE ... ADD COLUMN``
# on an existing store (additive; old rows read back the default).
_ADDED_COLUMNS = ("calibration_features_json TEXT NOT NULL DEFAULT '{}'",)


class ComparisonStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(str(self.path), check_same_thread=False, timeout=10.0)
        self._connection.row_factory = sqlite3.Row
        with self._lock, self._connection:
            if str(self.path) != ":memory:":
                self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute(f"CREATE TABLE IF NOT EXISTS shadow_decisions ({', '.join(_COLUMNS)})")
            self._connection.execute(
                "CREATE INDEX IF NOT EXISTS shadow_decisions_created ON shadow_decisions(created_at)"
            )
            existing = {row[1] for row in self._connection.execute("PRAGMA table_info(shadow_decisions)")}
            for column in _ADDED_COLUMNS:
                if column.split()[0] not in existing:
                    self._connection.execute(f"ALTER TABLE shadow_decisions ADD COLUMN {column}")

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def record(
        self,
        *,
        workflow_id: str,
        trace_id: str,
        reason: str,
        symbol: str,
        decision_source: str,
        governed_status: str,
        legacy: Mapping[str, Any],
        governed: Mapping[str, Any],
        comparison: Mapping[str, Any],
        legacy_latency_ms: Optional[float],
        governed_latency_ms: Optional[float],
        legacy_cost_usd: Optional[float],
        governed_cost_usd: Optional[float],
        mark_at_decision: Optional[float],
        error: str = "",
        created_at: Optional[float] = None,
        calibration_features: Optional[Mapping[str, Any]] = None,
    ) -> None:
        row = {
            "workflow_id": workflow_id,
            "trace_id": trace_id,
            "created_at": float(created_at if created_at is not None else time.time()),
            "reason": reason,
            "symbol": symbol,
            "decision_source": decision_source,
            "governed_status": governed_status,
            "legacy_json": json.dumps(dict(legacy), sort_keys=True, default=str),
            "governed_json": json.dumps(dict(governed), sort_keys=True, default=str),
            "legacy_action": str(legacy.get("action", "no_trade")),
            "governed_action": str(governed.get("action", "no_trade")),
            "action_agreement": int(bool(comparison.get("action_agreement"))),
            "direction_agreement": int(bool(comparison.get("direction_agreement"))),
            "entry_delta": comparison.get("entry_delta"),
            "stop_delta": comparison.get("stop_delta"),
            "legacy_confidence": legacy.get("confidence"),
            "governed_confidence": governed.get("confidence"),
            "legacy_latency_ms": legacy_latency_ms,
            "governed_latency_ms": governed_latency_ms,
            "legacy_cost_usd": legacy_cost_usd,
            "governed_cost_usd": governed_cost_usd,
            "governed_no_trade_reason": str(governed.get("no_trade_reason", "") or ""),
            "error": str(error or "")[:500],
            "mark_at_decision": mark_at_decision,
            "outcome_status": "pending" if mark_at_decision else "no_mark",
            "calibration_features_json": json.dumps(dict(calibration_features or {}), sort_keys=True, default=str),
        }
        names = ", ".join(row)
        marks = ", ".join(f":{name}" for name in row)
        with self._lock, self._connection:
            self._connection.execute(f"INSERT OR REPLACE INTO shadow_decisions ({names}) VALUES ({marks})", row)

    def rows(self, *, since: Optional[float] = None) -> List[Dict[str, Any]]:
        query = "SELECT * FROM shadow_decisions"
        args: tuple = ()
        if since is not None:
            query += " WHERE created_at >= ?"
            args = (float(since),)
        with self._lock:
            cursor = self._connection.execute(query + " ORDER BY created_at", args)
            result = [dict(row) for row in cursor.fetchall()]
        for row in result:
            row["legacy"] = json.loads(row.pop("legacy_json") or "{}")
            row["governed"] = json.loads(row.pop("governed_json") or "{}")
            row["calibration_features"] = json.loads(row.pop("calibration_features_json", None) or "{}")
        return result

    def due_outcomes(self, now: float) -> List[Dict[str, Any]]:
        """``[{workflow_id, symbol, horizon, created_at}]`` whose horizon has passed and is not filled."""
        due: List[Dict[str, Any]] = []
        with self._lock:
            cursor = self._connection.execute(
                "SELECT workflow_id, symbol, created_at, mark_1h_at, mark_4h_at, mark_24h_at "
                "FROM shadow_decisions WHERE outcome_status = 'pending'"
            )
            rows = cursor.fetchall()
        for row in rows:
            for horizon, seconds in HORIZONS.items():
                if row[f"mark_{horizon}_at"] is None and now >= float(row["created_at"]) + seconds:
                    due.append({"workflow_id": row["workflow_id"], "symbol": row["symbol"],
                                "horizon": horizon, "created_at": float(row["created_at"])})
        return due

    def set_mark(self, workflow_id: str, horizon: str, price: Optional[float], observed_at: float) -> None:
        if horizon not in HORIZONS:
            raise ValueError(f"unknown horizon {horizon!r}")
        with self._lock, self._connection:
            self._connection.execute(
                f"UPDATE shadow_decisions SET mark_{horizon} = ?, mark_{horizon}_at = ? WHERE workflow_id = ?",
                (price, float(observed_at), workflow_id),
            )
            self._connection.execute(
                "UPDATE shadow_decisions SET outcome_status = 'complete' WHERE workflow_id = ? "
                "AND mark_1h_at IS NOT NULL AND mark_4h_at IS NOT NULL AND mark_24h_at IS NOT NULL",
                (workflow_id,),
            )

    def count(self) -> int:
        with self._lock:
            return int(self._connection.execute("SELECT COUNT(*) FROM shadow_decisions").fetchone()[0])


def record_due_outcomes(
    store: ComparisonStore,
    price_of: Any,
    *,
    now: Optional[float] = None,
    limit: int = 200,
) -> Dict[str, int]:
    """Fill every due +1h/+4h/+24h mark with ``price_of(symbol)``; late marks are recorded as missed (NULL)."""
    current = float(now if now is not None else time.time())
    counts = {"recorded": 0, "missed": 0, "failed": 0}
    prices: Dict[str, Optional[float]] = {}
    for item in store.due_outcomes(current)[: max(0, int(limit))]:
        horizon_at = item["created_at"] + HORIZONS[item["horizon"]]
        if current - horizon_at > HORIZON_TOLERANCE_SECONDS:
            store.set_mark(item["workflow_id"], item["horizon"], None, current)
            counts["missed"] += 1
            continue
        symbol = str(item["symbol"] or "")
        if symbol not in prices:
            try:
                value = price_of(symbol) if symbol else None
                prices[symbol] = float(value) if value is not None and float(value) > 0 else None
            except Exception:
                prices[symbol] = None
        price = prices[symbol]
        if price is None:
            counts["failed"] += 1
            continue
        store.set_mark(item["workflow_id"], item["horizon"], price, current)
        counts["recorded"] += 1
    return counts


def iter_symbols(rows: Iterable[Mapping[str, Any]]) -> List[str]:
    return sorted({str(row.get("symbol", "") or "") for row in rows if row.get("symbol")})
