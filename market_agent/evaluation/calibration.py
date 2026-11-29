"""Outcome-based confidence calibration (blueprint EVAL-10).

The governed workflow reports a raw ``decision_confidence``. Until now the
signed confidence artifact was ``uncalibrated-reference``: constant features,
no outcome data. This module fits a calibrator that maps the raw confidence,
plus a small fixed feature set known at decision time, to
``P(trade outcome positive)``:

==========================  ==================================================
``raw_confidence``          the workflow's confidence in [0, 1] (logit-scaled)
``trigger_trust``           high 1.0, medium 0.5, low 0.0 (unknown 0.5)
``evidence_count``          accepted evidence items, capped at 10, / 10
``snapshot_cross_check``    1.0 cross-check ok, 0.0 conflict (unknown 0.5)
``degradation_rung``        REL-08 rung 0..3, / 3
==========================  ==================================================

Outcome data (each sample is one would-have-traded decision):

* shadow outcomes from the convergence comparison store
  (:class:`market_agent.convergence.store.ComparisonStore`): the R multiple of
  taking the playbook levels at +1h/+4h/+24h, -1R once the stop was crossed
  (the same rule as the convergence report);
* backtest trades from an EVAL-09 ``report.json``
  (``sources[<candidate>].trades[].confidence`` and ``r_multiple``);
* realised outcomes as JSON lines ``{"confidence", "r_multiple",
  "decided_at", ...features}``.

The sample is split chronologically (the newest ``holdout_fraction`` is the
holdout). The calibrator is fitted on the older part and judged on the holdout
against the uncalibrated reference (the raw confidence read as a probability).
It **refuses** to emit an artifact when there are fewer than ``min_samples``
samples (default 200) or when its holdout Brier score is worse than the
reference's. The report always carries the Brier score, the expected
calibration error (10 equal-width bins), the reliability table and the counts.

    python -m market_agent.evaluation.calibration fit \\
        --shadow-store runtime/convergence/comparison.sqlite3 \\
        --backtest-report evals/reports/backtest/report.json \\
        --report-out runtime/evaluation/calibration/report.json \\
        [--artifact-out /etc/agent-trader/confidence_artifact.json --key-file ... --key-id ...]

The artifact is signed by :mod:`deployment.host.make_confidence_artifact`
with the same trusted-keys signer as the reference artifact, and declares
``calibration_basis: "outcomes"`` with the data window, sample count and
metrics inside the signed parameters. Pure standard library (no numpy or
scikit-learn).
"""

from __future__ import annotations

import argparse
import bisect
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
from typing import Any

CALIBRATION_SCHEMA_VERSION = "confidence-calibration-v1"
REPORT_SCHEMA_VERSION = "confidence-calibration-report-v1"
FEATURES = ("raw_confidence", "trigger_trust", "evidence_count", "snapshot_cross_check", "degradation_rung")
METHODS = ("logistic", "isotonic")
HORIZONS = ("1h", "4h", "24h")
DEFAULT_MIN_SAMPLES = 200
DEFAULT_HOLDOUT_FRACTION = 0.3
DEFAULT_BINS = 10
_EPS = 1e-4
_TRUST = {"high": 1.0, "medium": 0.5, "low": 0.0}


# Gate thresholds on the calibrated P(outcome positive), signed into an
# ``outcomes`` artifact (``calibration.thresholds``): a run may succeed at or
# above ``success``; between ``recovery`` and ``success`` it gets one recovery
# round; below ``recovery`` it ends without a trade.
DEFAULT_GATE_THRESHOLDS = {"success": "0.60", "recovery": "0.50"}
CALIBRATION_FEATURE_FIELDS = ("trigger_trust", "evidence_count", "snapshot_cross_check", "degradation_rung")
_DEGRADATION_RUNGS = {"full": 0, "reduced": 1, "minimal": 2, "no_trade": 3}


class CalibrationRefused(ValueError):
    """The calibrator may not be emitted (too few samples, or worse than the reference)."""


# --------------------------------------------------------------------- samples


def _unit(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return min(1.0, max(0.0, number))


def _trust(value: Any) -> float:
    if isinstance(value, str):
        return _TRUST.get(value.strip().lower(), 0.5)
    number = _unit(value)
    return 0.5 if number is None else number


def _cross_check(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"ok", "pass", "passed", "agree", "consistent"}:
            return 1.0
        if text in {"conflict", "fail", "failed", "mismatch", "stale"}:
            return 0.0
    return 0.5


def _count(value: Any) -> float:
    try:
        return min(10, max(0, int(value))) / 10.0
    except (TypeError, ValueError):
        return 0.0


def _rung(value: Any) -> float:
    try:
        return min(3, max(0, int(value))) / 3.0
    except (TypeError, ValueError):
        return 0.0


@dataclass(frozen=True)
class OutcomeSample:
    """One would-have-traded decision with its outcome (``outcome`` 1 when R > 0)."""

    raw_confidence: float
    outcome: int
    decided_at: float
    source: str
    trigger_trust: float = 0.5
    evidence_count: float = 0.0
    snapshot_cross_check: float = 0.5
    degradation_rung: float = 0.0
    r_multiple: float | None = None

    def features(self) -> tuple[float, ...]:
        return (self.raw_confidence, self.trigger_trust, self.evidence_count, self.snapshot_cross_check,
                self.degradation_rung)


def _get(value: Any, key: str) -> Any:
    getter = getattr(value, "get", None)
    return getter(key) if callable(getter) else None


def decision_features(*, trigger_event: Any = None, evidence_references: Sequence[str] = (),
                      trade_symbol_context: Any = None, route_history: Sequence[str] = (),
                      snapshot_status: str | None = None) -> dict[str, Any]:
    """The calibration-only features of one decision, as recorded (raw, not yet scaled).

    The same function feeds the comparison store (future fits) and the
    confidence gate (scoring), so a fitted calibrator sees at decision time
    exactly what it was fitted on. ``snapshot_status`` overrides the status
    the trade context carries (the host's own re-built snapshot).
    """

    trust = _get(trigger_event, "trust")
    status = snapshot_status
    if status is None:
        status = _get(trade_symbol_context, "market_snapshot_status") or _get(trade_symbol_context, "cross_check")
    rung = 0
    for step in route_history or ():
        text = str(step)
        if text.startswith("degradation:"):
            rung = max(rung, _DEGRADATION_RUNGS.get(text.split(":", 1)[1], 0))
    return {
        "trigger_trust": str(trust) if isinstance(trust, str) else _unit(trust),
        "evidence_count": len({str(item) for item in evidence_references or ()}),
        "snapshot_cross_check": None if status is None else str(status),
        "degradation_rung": rung,
    }


def sample_from_mapping(record: Mapping[str, Any], *, source: str, decided_at: float,
                        r_multiple: float | None) -> OutcomeSample | None:
    """Build a sample from a decision record; ``None`` without a confidence or outcome."""

    confidence = _unit(record.get("confidence", record.get("raw_confidence")))
    if confidence is None or r_multiple is None or not math.isfinite(float(r_multiple)):
        return None
    return OutcomeSample(
        raw_confidence=confidence, outcome=int(float(r_multiple) > 0.0), decided_at=float(decided_at),
        source=source, trigger_trust=_trust(record.get("trigger_trust")),
        evidence_count=_count(record.get("evidence_count")),
        snapshot_cross_check=_cross_check(record.get("snapshot_cross_check", record.get("cross_check_status"))),
        degradation_rung=_rung(record.get("degradation_rung", record.get("degradation_level"))),
        r_multiple=float(r_multiple),
    )


def shadow_r_multiples(decision: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, float | None]:
    """R at +1h/+4h/+24h for one side of a comparison row (-1R from the first stop crossing on)."""

    from market_agent.convergence import decisions

    results: dict[str, float | None] = {}
    stopped = False
    for horizon in HORIZONS:
        mark = row.get(f"mark_{horizon}")
        if mark is None:
            results[horizon] = None
            continue
        stopped = stopped or decisions.stop_crossed(decision, mark)
        results[horizon] = decisions.r_multiple(decision, mark, stopped=stopped)
    return results


def samples_from_shadow_rows(rows: Iterable[Mapping[str, Any]], *, horizon: str = "24h",
                             side: str = "governed") -> list[OutcomeSample]:
    """Samples from comparison-store rows (``ComparisonStore.rows()``)."""

    from market_agent.convergence import decisions

    if horizon not in HORIZONS:
        raise ValueError(f"horizon must be one of {HORIZONS}")
    sides = ("legacy", "governed") if side == "both" else (side,)
    samples: list[OutcomeSample] = []
    for row in rows:
        for name in sides:
            decision = row.get(name) or {}
            if not decisions.would_trade(decision):
                continue
            r_value = shadow_r_multiples(decision, row)[horizon]
            # EVAL-10: the governed side's decision-time features (recorded by the shadow worker).
            features = row.get("calibration_features") if name == "governed" else None
            record = {**(features if isinstance(features, Mapping) else {}), **decision}
            sample = sample_from_mapping(record, source=f"shadow:{name}", decided_at=float(row["created_at"]),
                                         r_multiple=r_value)
            if sample is not None:
                samples.append(sample)
    return samples


def load_shadow_samples(store_path: str | Path, *, horizon: str = "24h", side: str = "governed",
                        since: float | None = None) -> list[OutcomeSample]:
    from market_agent.convergence.store import ComparisonStore

    path = Path(store_path)
    if not path.is_file():
        raise FileNotFoundError(f"comparison store not found: {path}")
    store = ComparisonStore(path)
    try:
        return samples_from_shadow_rows(store.rows(since=since), horizon=horizon, side=side)
    finally:
        store.close()


def _iso_seconds(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) / (1000.0 if float(value) > 1e11 else 1.0)
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def samples_from_backtest_report(report: Mapping[str, Any], *, source_name: str | None = None) -> list[OutcomeSample]:
    """Samples from an EVAL-09 backtest ``report.json`` (the candidate source by default)."""

    sources = report.get("sources") or {}
    name = source_name or str(report.get("candidate") or "")
    run = sources.get(name) or {}
    samples: list[OutcomeSample] = []
    for trade in run.get("trades") or ():
        decided = _iso_seconds(trade.get("decision_time")) or _iso_seconds(trade.get("entry_time")) or 0.0
        sample = sample_from_mapping(trade, source=f"backtest:{name}", decided_at=decided,
                                     r_multiple=trade.get("r_multiple"))
        if sample is not None:
            samples.append(sample)
    return samples


def load_backtest_samples(path: str | Path, *, source_name: str | None = None) -> list[OutcomeSample]:
    return samples_from_backtest_report(json.loads(Path(path).read_text(encoding="utf-8")), source_name=source_name)


def load_outcome_jsonl(path: str | Path) -> list[OutcomeSample]:
    """Realised outcomes, one JSON object per line (``confidence``, ``r_multiple``, ``decided_at``)."""

    samples: list[OutcomeSample] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            continue
        sample = sample_from_mapping(record, source=str(record.get("source") or "realised"),
                                     decided_at=_iso_seconds(record.get("decided_at")) or 0.0,
                                     r_multiple=record.get("r_multiple"))
        if sample is not None:
            samples.append(sample)
    return samples


# --------------------------------------------------------------------- metrics


def brier_score(predictions: Sequence[float], outcomes: Sequence[int]) -> float | None:
    if len(predictions) != len(outcomes):
        raise ValueError("predictions and outcomes differ in length")
    if not predictions:
        return None
    return sum((p - o) ** 2 for p, o in zip(predictions, outcomes)) / len(predictions)


def reliability_table(predictions: Sequence[float], outcomes: Sequence[int],
                      bins: int = DEFAULT_BINS) -> list[dict[str, Any]]:
    """Equal-width bins ``[i/bins, (i+1)/bins)`` (1.0 in the last bin)."""

    if len(predictions) != len(outcomes):
        raise ValueError("predictions and outcomes differ in length")
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for p, o in zip(predictions, outcomes):
        buckets[min(bins - 1, max(0, int(p * bins)))].append((p, o))
    table = []
    for index, bucket in enumerate(buckets):
        table.append({
            "bin": index, "lower": index / bins, "upper": (index + 1) / bins, "count": len(bucket),
            "mean_predicted": (sum(p for p, _ in bucket) / len(bucket)) if bucket else None,
            "observed_rate": (sum(o for _, o in bucket) / len(bucket)) if bucket else None,
        })
    return table


def expected_calibration_error(predictions: Sequence[float], outcomes: Sequence[int],
                               bins: int = DEFAULT_BINS) -> float | None:
    if not predictions:
        return None
    total = len(predictions)
    return sum(row["count"] / total * abs(row["observed_rate"] - row["mean_predicted"])
               for row in reliability_table(predictions, outcomes, bins) if row["count"])


def metric_block(predictions: Sequence[float], outcomes: Sequence[int], bins: int = DEFAULT_BINS) -> dict[str, Any]:
    return {"count": len(predictions), "brier": _round(brier_score(predictions, outcomes)),
            "ece": _round(expected_calibration_error(predictions, outcomes, bins)),
            "positive_rate": _round(sum(outcomes) / len(outcomes)) if outcomes else None}


def _round(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(float(value), digits)


# --------------------------------------------------------------------- models


def _logit(p: float) -> float:
    p = min(1.0 - _EPS, max(_EPS, p))
    return math.log(p / (1.0 - p))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _design(features: Sequence[float]) -> list[float]:
    return [1.0, _logit(features[0]), *features[1:]]


def _solve(matrix: list[list[float]], vector: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (small dense systems)."""

    n = len(vector)
    a = [row[:] + [vector[i]] for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise ValueError("singular system")
        a[col], a[pivot] = a[pivot], a[col]
        for r in range(col + 1, n):
            factor = a[r][col] / a[col][col]
            if factor:
                for c in range(col, n + 1):
                    a[r][c] -= factor * a[col][c]
    solution = [0.0] * n
    for r in range(n - 1, -1, -1):
        solution[r] = (a[r][n] - sum(a[r][c] * solution[c] for c in range(r + 1, n))) / a[r][r]
    return solution


def fit_logistic(samples: Sequence[OutcomeSample], *, l2: float = 1.0, iterations: int = 50) -> dict[str, Any]:
    """Platt-style logistic regression on ``logit(raw)`` plus the features (IRLS, L2 on non-intercept terms)."""

    rows = [_design(sample.features()) for sample in samples]
    labels = [sample.outcome for sample in samples]
    k = len(rows[0])
    weights = [0.0, 1.0] + [0.0] * (k - 2)
    for _ in range(iterations):
        gradient = [0.0] * k
        hessian = [[0.0] * k for _ in range(k)]
        for x, y in zip(rows, labels):
            p = _sigmoid(sum(w * v for w, v in zip(weights, x)))
            s = max(p * (1.0 - p), 1e-9)
            for i in range(k):
                gradient[i] += (p - y) * x[i]
                for j in range(i, k):
                    hessian[i][j] += s * x[i] * x[j]
        for i in range(k):
            for j in range(i):
                hessian[i][j] = hessian[j][i]
            if i > 0:
                gradient[i] += l2 * weights[i]
                hessian[i][i] += l2
            else:
                hessian[i][i] += 1e-9
        step = _solve(hessian, gradient)
        weights = [w - d for w, d in zip(weights, step)]
        if max(abs(d) for d in step) < 1e-9:
            break
    return {"method": "logistic", "intercept": round(weights[0], 10),
            "coefficients": {name: round(value, 10) for name, value in zip(FEATURES, weights[1:])}, "l2": l2}


def fit_isotonic(samples: Sequence[OutcomeSample]) -> dict[str, Any]:
    """Pool-adjacent-violators on the raw confidence (the other features are not used)."""

    ordered = sorted((sample.raw_confidence, sample.outcome) for sample in samples)
    blocks: list[list[float]] = []  # [sum_y, count, min_x, max_x]
    for x, y in ordered:
        blocks.append([float(y), 1.0, x, x])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] >= blocks[-1][0] / blocks[-1][1]:
            last = blocks.pop()
            blocks[-1][0] += last[0]
            blocks[-1][1] += last[1]
            blocks[-1][3] = last[3]
    thresholds = [round((block[2] + block[3]) / 2.0, 10) for block in blocks]
    values = [round(block[0] / block[1], 10) for block in blocks]
    return {"method": "isotonic", "thresholds": thresholds, "values": values}


@dataclass(frozen=True)
class CalibratedConfidence:
    """Applies a fitted calibrator (``model`` from a report or a verified artifact)."""

    model: Mapping[str, Any]

    def probability(self, raw_confidence: float, *, trigger_trust: Any = None, evidence_count: Any = 0,
                    snapshot_cross_check: Any = None, degradation_rung: Any = 0) -> float:
        raw = _unit(raw_confidence)
        if raw is None:
            raise ValueError("raw confidence must be a finite number")
        features = (raw, _trust(trigger_trust), _count(evidence_count), _cross_check(snapshot_cross_check),
                    _rung(degradation_rung))
        return self.predict_features(features)

    def predict_features(self, features: Sequence[float]) -> float:
        method = self.model.get("method")
        if method == "logistic":
            coefficients = self.model["coefficients"]
            z = float(self.model["intercept"]) + sum(
                float(coefficients[name]) * value for name, value in zip(FEATURES, _design(features)[1:]))
            return _sigmoid(z)
        if method == "isotonic":
            thresholds = [float(v) for v in self.model["thresholds"]]
            values = [float(v) for v in self.model["values"]]
            x = features[0]
            if x <= thresholds[0]:
                return values[0]
            if x >= thresholds[-1]:
                return values[-1]
            index = bisect.bisect_right(thresholds, x)
            lo, hi = thresholds[index - 1], thresholds[index]
            weight = (x - lo) / (hi - lo) if hi > lo else 0.0
            return values[index - 1] + weight * (values[index] - values[index - 1])
        raise ValueError(f"unknown calibration method {method!r}")

    def probability_for(self, raw_confidence: float, features: Mapping[str, Any]) -> float:
        """P(outcome positive) from a :func:`decision_features` record."""
        return self.probability(raw_confidence, **{name: features.get(name) for name in CALIBRATION_FEATURE_FIELDS
                                                   if features.get(name) is not None})

    @classmethod
    def from_parameters(cls, parameters: Mapping[str, Any]) -> CalibratedConfidence:
        """From the ``parameters`` of an artifact already verified by ``load_confidence_artifact``."""

        if parameters.get("calibration_basis") != "outcomes":
            raise ValueError("the confidence artifact is not outcome-calibrated")
        return cls(dict(parameters["calibration"]["model"]))


def fit_model(samples: Sequence[OutcomeSample], method: str) -> dict[str, Any]:
    if method == "logistic":
        return fit_logistic(samples)
    if method == "isotonic":
        return fit_isotonic(samples)
    raise ValueError(f"method must be one of {METHODS}")


# --------------------------------------------------------------------- fitting


@dataclass
class CalibrationConfig:
    method: str = "logistic"
    min_samples: int = DEFAULT_MIN_SAMPLES
    holdout_fraction: float = DEFAULT_HOLDOUT_FRACTION
    bins: int = DEFAULT_BINS
    horizon: str = "24h"
    inputs: list[str] = field(default_factory=list)
    success_threshold: float = float(DEFAULT_GATE_THRESHOLDS["success"])
    recovery_threshold: float = float(DEFAULT_GATE_THRESHOLDS["recovery"])


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat(timespec="seconds")


def samples_hash(samples: Sequence[OutcomeSample]) -> str:
    body = json.dumps([[s.source, s.decided_at, s.raw_confidence, s.outcome, *s.features()[1:]] for s in samples],
                      separators=(",", ":"))
    return sha256(body.encode("utf-8")).hexdigest()


def calibrate(samples: Sequence[OutcomeSample], config: CalibrationConfig | None = None) -> dict[str, Any]:
    """Fit, judge on the chronological holdout and return the calibration report.

    ``report["emitted"]`` is true only when every refusal check passed; the
    refusal reasons are listed otherwise. The report is complete either way.
    """

    config = config or CalibrationConfig()
    if config.method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if not 0.05 <= config.holdout_fraction <= 0.5:
        raise ValueError("holdout_fraction must be between 0.05 and 0.5")
    if not 0.0 <= config.recovery_threshold <= config.success_threshold <= 1.0:
        raise ValueError("gate thresholds must satisfy 0 <= recovery <= success <= 1")
    ordered = sorted(samples, key=lambda s: (s.decided_at, s.source, s.raw_confidence, s.outcome))
    n = len(ordered)
    refusals: list[str] = []
    if n < config.min_samples:
        refusals.append(f"insufficient_samples:{n}<{config.min_samples}")
    holdout_count = int(round(n * config.holdout_fraction))
    train, holdout = ordered[: n - holdout_count], ordered[n - holdout_count:]
    report: dict[str, Any] = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": config.method, "features": list(FEATURES), "horizon": config.horizon,
        "outcome_definition": f"R multiple at +{config.horizon} (backtest: realised trade R) > 0",
        "inputs": list(config.inputs),
        "sources": _source_counts(ordered),
        "sample_count": n, "train_count": len(train), "holdout_count": len(holdout),
        "min_samples": config.min_samples, "holdout_fraction": config.holdout_fraction, "bins": config.bins,
        "data_window": {"start": _iso(ordered[0].decided_at), "end": _iso(ordered[-1].decided_at)} if ordered else None,
        "samples_sha256": samples_hash(ordered),
        "thresholds": {"success": f"{config.success_threshold:.4f}", "recovery": f"{config.recovery_threshold:.4f}"},
        "model": None, "metrics": None, "reliability": None, "reference_reliability": None,
    }
    if len(train) < 2 or not holdout or len({s.outcome for s in train}) < 2:
        refusals.append("not_enough_data_to_fit")
        report.update({"emitted": False, "refusal_reasons": refusals})
        return report
    model = fit_model(train, config.method)
    calibrator = CalibratedConfidence(model)
    outcomes = [s.outcome for s in holdout]
    predicted = [calibrator.predict_features(s.features()) for s in holdout]
    reference = [s.raw_confidence for s in holdout]
    train_predicted = [calibrator.predict_features(s.features()) for s in train]
    metrics = {
        "holdout": {**metric_block(predicted, outcomes, config.bins),
                    "reference_brier": _round(brier_score(reference, outcomes)),
                    "reference_ece": _round(expected_calibration_error(reference, outcomes, config.bins))},
        "train": metric_block(train_predicted, [s.outcome for s in train], config.bins),
    }
    if metrics["holdout"]["brier"] > metrics["holdout"]["reference_brier"]:
        refusals.append("holdout_brier_worse_than_uncalibrated_reference")
    report.update({
        "model": model, "metrics": metrics,
        "reliability": _rounded_table(reliability_table(predicted, outcomes, config.bins)),
        "reference_reliability": _rounded_table(reliability_table(reference, outcomes, config.bins)),
        "emitted": not refusals, "refusal_reasons": refusals,
    })
    return report


def _rounded_table(table: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**row, "mean_predicted": _round(row["mean_predicted"]), "observed_rate": _round(row["observed_rate"])}
            for row in table]


def _source_counts(samples: Sequence[OutcomeSample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sample in samples:
        counts[sample.source] = counts.get(sample.source, 0) + 1
    return dict(sorted(counts.items()))


def calibration_block(report: Mapping[str, Any]) -> dict[str, Any]:
    """The ``calibration`` section signed into an ``outcomes`` artifact's parameters."""

    if not report.get("emitted"):
        raise CalibrationRefused("calibration was refused: " + ", ".join(report.get("refusal_reasons") or ["unknown"]))
    return {
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "method": report["method"], "features": list(report["features"]), "horizon": report["horizon"],
        "outcome_definition": report["outcome_definition"], "model": report["model"],
        "data_window": report["data_window"], "sample_count": report["sample_count"],
        "train_count": report["train_count"], "holdout_count": report["holdout_count"],
        "min_samples": report["min_samples"], "samples_sha256": report["samples_sha256"],
        "sources": report["sources"], "metrics": report["metrics"], "reliability": report["reliability"],
        "thresholds": dict(report.get("thresholds") or DEFAULT_GATE_THRESHOLDS),
    }


def emit_artifact(report: Mapping[str, Any], signer: Any, out: str | Path, *,
                  base_parameters: str | Path | None = None, now: float | None = None) -> dict[str, Any]:
    """Sign and write an ``outcomes`` artifact (refuses when the report was refused)."""

    from deployment.host.make_confidence_artifact import (
        DEFAULT_PARAMETERS,
        build_artifact,
        parameters_from_calibration_report,
        write_artifact,
    )

    parameters = parameters_from_calibration_report(report, base_parameters or DEFAULT_PARAMETERS)
    document = build_artifact(parameters, signer, now=now)
    write_artifact(document, out)
    return document


# --------------------------------------------------------------------- report rendering


def _fmt(value: Any, pattern: str = "{:.4f}") -> str:
    return "n/a" if value is None else pattern.format(value) if isinstance(value, float) else str(value)


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Confidence calibration report", "",
             f"- Method: {report['method']}; horizon +{report['horizon']}; features: {', '.join(report['features'])}",
             f"- Samples: {report['sample_count']} (train {report['train_count']}, holdout {report['holdout_count']}, "
             f"minimum {report['min_samples']}); sources: {report['sources']}",
             f"- Data window: {report['data_window']['start'] + ' to ' + report['data_window']['end'] if report['data_window'] else 'n/a'}",
             f"- Emitted: **{'yes' if report['emitted'] else 'no'}**"
             + (f" (refused: {', '.join(report['refusal_reasons'])})" if report["refusal_reasons"] else ""), ""]
    metrics = report.get("metrics")
    if metrics:
        holdout = metrics["holdout"]
        lines += ["| Holdout | Brier | ECE (10 bins) |", "|---|---|---|",
                  f"| calibrated | {_fmt(holdout['brier'])} | {_fmt(holdout['ece'])} |",
                  f"| uncalibrated reference | {_fmt(holdout['reference_brier'])} | {_fmt(holdout['reference_ece'])} |",
                  "", "## Reliability (holdout, calibrated)", "",
                  "| Bin | Count | Mean predicted | Observed |", "|---|---|---|---|"]
        for row in report["reliability"]:
            lines.append(f"| [{row['lower']:.1f}, {row['upper']:.1f}) | {row['count']} | "
                         f"{_fmt(row['mean_predicted'], '{:.3f}')} | {_fmt(row['observed_rate'], '{:.3f}')} |")
    return "\n".join(lines) + "\n"


def write_report(report: Mapping[str, Any], out: str | Path) -> tuple[Path, Path]:
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    markdown = path.with_suffix(".md")
    markdown.write_text(render_markdown(report), encoding="utf-8")
    return path, markdown


# --------------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m market_agent.evaluation.calibration",
                                     description="Outcome-based confidence calibration (EVAL-10)")
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("fit", help="Fit a calibrator, write its report and optionally a signed artifact")
    fit.add_argument("--shadow-store", action="append", default=[], help="Convergence comparison store (SQLite)")
    fit.add_argument("--backtest-report", action="append", default=[], help="EVAL-09 backtest report.json")
    fit.add_argument("--outcomes", action="append", default=[], help="Realised outcomes JSONL")
    fit.add_argument("--horizon", choices=HORIZONS, default="24h", help="Shadow outcome horizon")
    fit.add_argument("--side", choices=("governed", "legacy", "both"), default="governed")
    fit.add_argument("--since", default=None, help="Shadow rows since (7d, ISO date or epoch)")
    fit.add_argument("--method", choices=METHODS, default="logistic")
    fit.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES)
    fit.add_argument("--holdout-fraction", type=float, default=DEFAULT_HOLDOUT_FRACTION)
    fit.add_argument("--success-threshold", type=float, default=float(DEFAULT_GATE_THRESHOLDS["success"]),
                     help="Gate: calibrated P(outcome positive) at or above which a run may succeed")
    fit.add_argument("--recovery-threshold", type=float, default=float(DEFAULT_GATE_THRESHOLDS["recovery"]),
                     help="Gate: P at or above which (below success) one recovery round is allowed")
    fit.add_argument("--report-out", required=True, help="Report JSON path (a .md is written beside it)")
    fit.add_argument("--artifact-out", help="Write a signed outcomes artifact here when not refused")
    fit.add_argument("--base-parameters", help="Reference parameter file (default deployment/host/confidence_parameters.json)")
    fit.add_argument("--key-file", help="RSA private key PEM (default: MARKET_AGENT_HARNESS_SIGNING_KEY_FILE)")
    fit.add_argument("--key-id", help="key ID (default: MARKET_AGENT_HARNESS_SIGNING_KEY_ID)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    from market_agent.convergence.report import parse_since

    since = parse_since(args.since)
    samples: list[OutcomeSample] = []
    for path in args.shadow_store:
        samples += load_shadow_samples(path, horizon=args.horizon, side=args.side, since=since)
    for path in args.backtest_report:
        samples += load_backtest_samples(path)
    for path in args.outcomes:
        samples += load_outcome_jsonl(path)
    config = CalibrationConfig(method=args.method, min_samples=args.min_samples,
                               holdout_fraction=args.holdout_fraction, horizon=args.horizon,
                               success_threshold=args.success_threshold,
                               recovery_threshold=args.recovery_threshold,
                               inputs=[*args.shadow_store, *args.backtest_report, *args.outcomes])
    report = calibrate(samples, config)
    json_path, md_path = write_report(report, args.report_out)
    print(render_markdown(report))
    print(f"wrote {json_path} and {md_path}")
    if not report["emitted"]:
        print("calibration refused: " + ", ".join(report["refusal_reasons"]), file=sys.stderr)
        return 1
    if args.artifact_out:
        import os

        from deployment.host.signers import FileKeyReceiptSigner, signer_from_environment

        signer = (FileKeyReceiptSigner(args.key_file, args.key_id or "") if args.key_file
                  else signer_from_environment(os.environ))
        document = emit_artifact(report, signer, args.artifact_out, base_parameters=args.base_parameters)
        print(f"wrote {args.artifact_out} (artifact {document['artifact']['artifact_id']}, basis outcomes, "
              f"key {signer.key_id})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
