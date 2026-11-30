"""Outcome metrics: per trade, aggregate, calibration and paired bootstrap comparison."""

from __future__ import annotations

import math
import random
from typing import Any, Iterable, Optional, Sequence


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def max_drawdown(equity_curve: Sequence[float]) -> dict[str, float]:
    """Largest peak-to-trough fall of the equity curve, in USD and as a fraction of the peak."""
    peak = -math.inf
    worst_usd = 0.0
    worst_ratio = 0.0
    for value in equity_curve:
        peak = max(peak, value)
        if peak > 0:
            worst_usd = max(worst_usd, peak - value)
            worst_ratio = max(worst_ratio, (peak - value) / peak)
    return {"max_drawdown_usd": worst_usd, "max_drawdown_ratio": worst_ratio}


def brier_score(confidences: Sequence[float], outcomes: Sequence[int]) -> Optional[float]:
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes differ in length")
    if not confidences:
        return None
    return sum((c - o) ** 2 for c, o in zip(confidences, outcomes)) / len(confidences)


def expected_calibration_error(confidences: Sequence[float], outcomes: Sequence[int], bins: int = 10) -> Optional[float]:
    """Equal-width ECE: sum over bins of |bin share| * |win rate - mean confidence|.

    Bin ``i`` holds confidences in ``[i/bins, (i+1)/bins)``; a confidence of 1.0 goes in the last bin.
    """
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes differ in length")
    n = len(confidences)
    if n == 0:
        return None
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for c, o in zip(confidences, outcomes):
        buckets[min(bins - 1, int(c * bins))].append((c, o))
    total = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        conf = sum(c for c, _ in bucket) / len(bucket)
        acc = sum(o for _, o in bucket) / len(bucket)
        total += len(bucket) / n * abs(acc - conf)
    return total


def trade_metrics(trades: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate over trade rows (each has ``net_pnl_usd``, ``r_multiple`` and friends)."""
    n = len(trades)
    pnl = [float(t["net_pnl_usd"]) for t in trades]
    rs = [float(t["r_multiple"]) for t in trades]
    wins = [t for t in trades if float(t["net_pnl_usd"]) > 0]
    gross_profit = sum(p for p in pnl if p > 0)
    gross_loss = -sum(p for p in pnl if p < 0)
    hit_rate = len(wins) / n if n else None
    avg_win_r = _mean([r for r in rs if r > 0])
    avg_loss_r = _mean([-r for r in rs if r <= 0])
    conf_rows = [(float(t["confidence"]), 1 if float(t["net_pnl_usd"]) > 0 else 0) for t in trades if t.get("confidence") is not None]
    confs = [c for c, _ in conf_rows]
    outs = [o for _, o in conf_rows]
    entry_slip_bps = [float(t["entry_slippage_bps"]) for t in trades]
    exit_slip_bps = [float(t["exit_slippage_bps"]) for t in trades]
    return {
        "trades": n,
        "wins": len(wins),
        "hit_rate": hit_rate,
        "average_r": _mean(rs),
        "average_win_r": avg_win_r,
        "average_loss_r": avg_loss_r,
        # Expectancy in R per trade: p * avg_win - (1 - p) * avg_loss, which equals the mean R.
        "expectancy_r": _mean(rs),
        "expectancy_usd": _mean(pnl),
        "net_pnl_usd": sum(pnl),
        "gross_profit_usd": gross_profit,
        "gross_loss_usd": gross_loss,
        "profit_factor": (gross_profit / gross_loss) if gross_loss > 0 else (math.inf if gross_profit > 0 else None),
        "fees_usd": sum(float(t["entry_fee_usd"]) + float(t["exit_fee_usd"]) for t in trades),
        "funding_usd": sum(float(t["funding_usd"]) for t in trades),
        "slippage_usd": sum(float(t["entry_slippage_usd"]) + float(t["exit_slippage_usd"]) for t in trades),
        "mean_entry_slippage_bps": _mean(entry_slip_bps),
        "mean_exit_slippage_bps": _mean(exit_slip_bps),
        "mean_mae_r": _mean([float(t["mae_r"]) for t in trades]),
        "mean_mfe_r": _mean([float(t["mfe_r"]) for t in trades]),
        "calibration": {
            "count": len(confs),
            "brier": brier_score(confs, outs),
            "ece": expected_calibration_error(confs, outs),
            "mean_confidence": _mean(confs),
            "realised_win_rate": _mean([float(o) for o in outs]),
        },
    }


def paired_bootstrap_diff(
    candidate: Sequence[float],
    baseline: Sequence[float],
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 7,
) -> dict[str, Any]:
    """Bootstrap CI on mean(candidate - baseline) over paired per-event outcomes."""
    if len(candidate) != len(baseline):
        raise ValueError("paired samples must have equal length")
    n = len(candidate)
    if n == 0:
        return {"n": 0, "mean_diff": None, "ci_low": None, "ci_high": None, "confidence": confidence}
    diffs = [a - b for a, b in zip(candidate, baseline)]
    rng = random.Random(seed)  # noqa: S311 - statistics, not security
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    alpha = (1.0 - confidence) / 2.0
    low = means[max(0, int(math.floor(alpha * resamples)))]
    high = means[min(resamples - 1, int(math.ceil((1.0 - alpha) * resamples)) - 1)]
    mean_diff = sum(diffs) / n
    return {
        "n": n,
        "mean_diff": mean_diff,
        "ci_low": low,
        "ci_high": high,
        "confidence": confidence,
        "resamples": resamples,
        "seed": seed,
        "verdict": "better" if low > 0 else ("worse" if high < 0 else "not distinguishable"),
    }


def finite_or_none(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    return finite_or_none(obj)


def per_event_r(event_ids: Iterable[str], trades: Sequence[dict[str, Any]]) -> list[float]:
    by_event = {t["event_id"]: float(t["r_multiple"]) for t in trades}
    return [by_event.get(eid, 0.0) for eid in event_ids]
