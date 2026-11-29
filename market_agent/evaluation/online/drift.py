"""Drift metrics for online evaluation (EVAL-11; blueprint 5.9 "alert on drift against a 7-day baseline").

Two windows of comparison-store rows: ``recent`` (default the last 24 hours)
and ``baseline`` (default the 7 days before it). Per window:

* ``event_relevance_rate`` - share of decisions whose trigger the legacy
  engine did not classify as unrelated or duplicate (``relevance_*``
  no-trade reasons);
* ``no_trade_rate`` - governed no-trade share of completed governed runs;
* ``long_share`` - long share of governed would-trade decisions (direction mix);
* ``agreement_rate`` - legacy/governed action agreement on completed runs;
* the governed confidence distribution (10 equal-width bins).

Across windows: ``confidence_psi``, the population stability index of the
recent confidence distribution against the baseline; and over the
calibration window (default 7 days, rows with a +24h outcome)
``calibration.ece`` of the governed confidence (or of a fitted calibrator)
against realised positive R.

:func:`write_drift` writes ``drift.json``; the trader's ``/metrics`` exports it
as ``online_eval_*`` gauges (:func:`market_agent.ops.trader_metrics.refresh_online_drift`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any

from market_agent.convergence import decisions
from market_agent.evaluation.calibration import (
    CalibratedConfidence,
    brier_score,
    expected_calibration_error,
    shadow_r_multiples,
)

DRIFT_SCHEMA_VERSION = "online-drift-v1"
DEFAULT_RECENT_SECONDS = 86400.0
DEFAULT_BASELINE_SECONDS = 7 * 86400.0
DEFAULT_CALIBRATION_SECONDS = 7 * 86400.0
PSI_BINS = 10
_PSI_FLOOR = 1e-4


def _share(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _completed(rows: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [row for row in rows if row.get("governed_status") == "completed"]


def histogram(values: Sequence[float], bins: int = PSI_BINS) -> list[int]:
    counts = [0] * bins
    for value in values:
        counts[min(bins - 1, max(0, int(float(value) * bins)))] += 1
    return counts


def population_stability_index(recent: Sequence[float], baseline: Sequence[float],
                               bins: int = PSI_BINS) -> float | None:
    """PSI = sum((r - b) * ln(r / b)) over bins of shares (floored at 1e-4); ``None`` if either side is empty."""

    if not recent or not baseline:
        return None
    r_counts, b_counts = histogram(recent, bins), histogram(baseline, bins)
    total = 0.0
    for r_count, b_count in zip(r_counts, b_counts):
        r_share = max(r_count / len(recent), _PSI_FLOOR)
        b_share = max(b_count / len(baseline), _PSI_FLOOR)
        total += (r_share - b_share) * math.log(r_share / b_share)
    return total


def window_metrics(rows: Sequence[Mapping[str, Any]], *, start: float, end: float) -> dict[str, Any]:
    selected = [row for row in rows if start <= float(row["created_at"]) < end]
    completed = _completed(selected)
    irrelevant = sum(1 for row in selected
                     if str((row.get("legacy") or {}).get("no_trade_reason") or "").startswith("relevance_"))
    trades = [row for row in completed if decisions.would_trade(row.get("governed") or {})]
    longs = sum(1 for row in trades if (row.get("governed") or {}).get("action") == "long")
    confidences = [float(row["governed_confidence"]) for row in completed
                   if row.get("governed_confidence") is not None]
    return {
        "start": datetime.fromtimestamp(start, tz=timezone.utc).isoformat(timespec="seconds"),
        "end": datetime.fromtimestamp(end, tz=timezone.utc).isoformat(timespec="seconds"),
        "decisions": len(selected),
        "governed_completed": len(completed),
        "governed_trades": len(trades),
        "event_relevance_rate": _share(len(selected) - irrelevant, len(selected)),
        "no_trade_rate": _share(len(completed) - len(trades), len(completed)),
        "long_share": _share(longs, len(trades)),
        "agreement_rate": _share(sum(1 for row in completed if row.get("action_agreement")), len(completed)),
        "confidence_samples": len(confidences),
        "confidence_mean": (sum(confidences) / len(confidences)) if confidences else None,
        "confidence_histogram": histogram(confidences),
        "_confidences": confidences,
    }


def calibration_metrics(rows: Sequence[Mapping[str, Any]], *, start: float, end: float,
                        calibrator: CalibratedConfidence | None = None, horizon: str = "24h") -> dict[str, Any]:
    predictions: list[float] = []
    outcomes: list[int] = []
    for row in rows:
        if not start <= float(row["created_at"]) < end:
            continue
        governed = row.get("governed") or {}
        confidence = governed.get("confidence")
        if not decisions.would_trade(governed) or confidence is None:
            continue
        r_value = shadow_r_multiples(governed, row)[horizon]
        if r_value is None:
            continue
        raw = min(1.0, max(0.0, float(confidence)))
        predictions.append(calibrator.probability(raw) if calibrator else raw)
        outcomes.append(int(r_value > 0))
    return {
        "start": datetime.fromtimestamp(start, tz=timezone.utc).isoformat(timespec="seconds"),
        "end": datetime.fromtimestamp(end, tz=timezone.utc).isoformat(timespec="seconds"),
        "horizon": horizon, "calibrated": calibrator is not None, "samples": len(predictions),
        "ece": expected_calibration_error(predictions, outcomes), "brier": brier_score(predictions, outcomes),
    }


def compute_drift(rows: Sequence[Mapping[str, Any]], *, now: float,
                  recent_seconds: float = DEFAULT_RECENT_SECONDS,
                  baseline_seconds: float = DEFAULT_BASELINE_SECONDS,
                  calibration_seconds: float = DEFAULT_CALIBRATION_SECONDS,
                  calibrator: CalibratedConfidence | None = None,
                  review_pending: int | None = None) -> dict[str, Any]:
    recent = window_metrics(rows, start=now - recent_seconds, end=now)
    baseline = window_metrics(rows, start=now - recent_seconds - baseline_seconds, end=now - recent_seconds)
    psi = population_stability_index(recent.pop("_confidences"), baseline.pop("_confidences"))
    deltas = {key: (None if recent[key] is None or baseline[key] is None else recent[key] - baseline[key])
              for key in ("event_relevance_rate", "no_trade_rate", "long_share", "agreement_rate")}
    return {
        "schema_version": DRIFT_SCHEMA_VERSION,
        "generated_at": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(timespec="seconds"),
        "generated_at_epoch": float(now),
        "windows": {"recent": recent, "baseline": baseline},
        "deltas": deltas,
        "confidence_psi": psi,
        "calibration": calibration_metrics(rows, start=now - calibration_seconds, end=now, calibrator=calibrator),
        "review_queue": {"pending": review_pending},
    }


def write_drift(drift: Mapping[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(drift, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, target)
    return target
