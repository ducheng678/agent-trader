"""Shadow comparison report: does the governed workflow match or beat the legacy engine?

Computed from the comparison store only. R multiples assume the playbook
levels were taken (entry filled at the entry price, stop at the stop price)
and are marked at +1h/+4h/+24h; once a mark crosses the stop the trade
counts as -1R for that and every later horizon.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, Optional

from market_agent.convergence import decisions
from market_agent.convergence.store import HORIZONS

_DURATION = re.compile(r"^(\d+(?:\.\d+)?)([smhdw])$")
_UNIT_SECONDS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "w": 7 * 86400.0}


def parse_since(value: Optional[str], *, now: Optional[float] = None) -> Optional[float]:
    """``7d``/``12h``/``30m`` (relative), an ISO date/time, or epoch seconds."""
    if value is None or not str(value).strip():
        return None
    text = str(value).strip()
    current = float(now if now is not None else time.time())
    match = _DURATION.match(text.lower())
    if match:
        return current - float(match.group(1)) * _UNIT_SECONDS[match.group(2)]
    try:
        return float(text)
    except ValueError:
        pass
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def _mean(values: Iterable[Optional[float]]) -> Optional[float]:
    numbers = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return sum(numbers) / len(numbers) if numbers else None


def _percentile(values: Iterable[Optional[float]], q: float) -> Optional[float]:
    numbers = sorted(float(v) for v in values if v is not None)
    if not numbers:
        return None
    index = min(len(numbers) - 1, max(0, int(math.ceil(q * len(numbers))) - 1))
    return numbers[index]


def _r_by_horizon(decision: Mapping[str, Any], row: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    results: Dict[str, Optional[float]] = {}
    stopped = False
    for horizon in HORIZONS:
        mark = row.get(f"mark_{horizon}")
        if mark is None:
            results[horizon] = None
            continue
        stopped = stopped or decisions.stop_crossed(decision, mark)
        results[horizon] = decisions.r_multiple(decision, mark, stopped=stopped)
    return results


def _side_outcomes(rows: List[Mapping[str, Any]], side: str) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for horizon in HORIZONS:
        values = [_r_by_horizon(row[side], row)[horizon] for row in rows if decisions.would_trade(row[side])]
        scored = [value for value in values if value is not None]
        summary[horizon] = {
            "scored": len(scored),
            "mean_r": _mean(scored),
            "total_r": sum(scored) if scored else None,
            "win_rate": (sum(1 for value in scored if value > 0) / len(scored)) if scored else None,
        }
    return summary


def build_report(rows: List[Mapping[str, Any]]) -> Dict[str, Any]:
    total = len(rows)
    completed = [row for row in rows if row.get("governed_status") == "completed"]
    statuses = Counter(str(row.get("governed_status", "")) for row in rows)
    agreement = [row for row in completed if row.get("action_agreement")]
    both_trade = [row for row in completed
                  if decisions.would_trade(row["legacy"]) and decisions.would_trade(row["governed"])]
    no_trade_reasons = Counter(
        str(row["governed"].get("no_trade_reason") or "unspecified")
        for row in completed if not decisions.would_trade(row["governed"])
    )
    confusion = Counter(f"{row['legacy'].get('action')}->{row['governed'].get('action')}" for row in completed)
    return {
        "decisions": total,
        "governed_completed": len(completed),
        "governed_status": dict(statuses),
        "agreement_rate": (len(agreement) / len(completed)) if completed else None,
        "direction_agreement_rate": (
            sum(1 for row in both_trade if row.get("direction_agreement")) / len(both_trade) if both_trade else None
        ),
        "confusion": dict(confusion),
        "would_have_traded": {
            "legacy": sum(1 for row in completed if decisions.would_trade(row["legacy"])),
            "governed": sum(1 for row in completed if decisions.would_trade(row["governed"])),
            "both": len(both_trade),
        },
        "mean_abs_entry_delta": _mean(abs(row["entry_delta"]) for row in both_trade if row.get("entry_delta") is not None),
        "mean_abs_stop_delta": _mean(abs(row["stop_delta"]) for row in both_trade if row.get("stop_delta") is not None),
        "confidence": {
            "legacy_mean": _mean(row.get("legacy_confidence") for row in completed),
            "governed_mean": _mean(row.get("governed_confidence") for row in completed),
        },
        "latency_ms": {
            "legacy_p50": _percentile((row.get("legacy_latency_ms") for row in completed), 0.5),
            "governed_p50": _percentile((row.get("governed_latency_ms") for row in completed), 0.5),
            "governed_p95": _percentile((row.get("governed_latency_ms") for row in completed), 0.95),
        },
        "cost_usd": {
            "legacy_total": sum(float(row.get("legacy_cost_usd") or 0.0) for row in rows),
            "governed_total": sum(float(row.get("governed_cost_usd") or 0.0) for row in rows),
        },
        "outcomes_r": {
            "legacy": _side_outcomes(completed, "legacy"),
            "governed": _side_outcomes(completed, "governed"),
        },
        "governed_no_trade_reasons": dict(no_trade_reasons.most_common(20)),
    }


def _fmt(value: Any, pattern: str = "{:.3f}") -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return pattern.format(value)
    return str(value)


def render_text(report: Mapping[str, Any], *, since: Optional[float] = None) -> str:
    lines: List[str] = []
    window = datetime.fromtimestamp(since, tz=timezone.utc).isoformat() if since else "all time"
    lines.append(f"Shadow convergence report (since {window})")
    lines.append(f"  decisions: {report['decisions']}  governed completed: {report['governed_completed']}  "
                 f"status: {report['governed_status']}")
    lines.append(f"  action agreement rate: {_fmt(report['agreement_rate'], '{:.1%}')}  "
                 f"direction agreement (both trade): {_fmt(report['direction_agreement_rate'], '{:.1%}')}")
    trades = report["would_have_traded"]
    lines.append(f"  would have traded: legacy={trades['legacy']} governed={trades['governed']} both={trades['both']}")
    lines.append(f"  mean |entry delta|: {_fmt(report['mean_abs_entry_delta'], '{:.3%}')}  "
                 f"mean |stop delta|: {_fmt(report['mean_abs_stop_delta'], '{:.3%}')}")
    confidence, latency, cost = report["confidence"], report["latency_ms"], report["cost_usd"]
    lines.append(f"  confidence mean: legacy={_fmt(confidence['legacy_mean'])} governed={_fmt(confidence['governed_mean'])}")
    lines.append(f"  latency ms: legacy p50={_fmt(latency['legacy_p50'], '{:.0f}')} "
                 f"governed p50={_fmt(latency['governed_p50'], '{:.0f}')} p95={_fmt(latency['governed_p95'], '{:.0f}')}")
    lines.append(f"  cost usd: legacy={cost['legacy_total']:.4f} governed={cost['governed_total']:.4f}")
    lines.append("  outcome (R multiple if the playbook levels were taken):")
    for horizon in HORIZONS:
        legacy = report["outcomes_r"]["legacy"][horizon]
        governed = report["outcomes_r"]["governed"][horizon]
        lines.append(
            f"    +{horizon}: legacy n={legacy['scored']} mean={_fmt(legacy['mean_r'])} total={_fmt(legacy['total_r'])} "
            f"win={_fmt(legacy['win_rate'], '{:.0%}')} | governed n={governed['scored']} mean={_fmt(governed['mean_r'])} "
            f"total={_fmt(governed['total_r'])} win={_fmt(governed['win_rate'], '{:.0%}')}"
        )
    lines.append(f"  legacy->governed actions: {report['confusion']}")
    lines.append("  governed no-trade reasons:")
    reasons = report["governed_no_trade_reasons"]
    if not reasons:
        lines.append("    (none)")
    for reason, count in reasons.items():
        lines.append(f"    {count:5d}  {reason}")
    return "\n".join(lines)
