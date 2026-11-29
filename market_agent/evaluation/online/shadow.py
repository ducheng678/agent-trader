"""Weekly shadow comparison report (EVAL-11): legacy engine vs governed workflow, per ISO week."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

from market_agent.convergence.report import build_report
from market_agent.convergence.store import HORIZONS

REPORT_SCHEMA_VERSION = "online-shadow-report-v1"


def iso_week(epoch: float) -> str:
    year, week, _ = datetime.fromtimestamp(float(epoch), tz=timezone.utc).isocalendar()
    return f"{year}-W{week:02d}"


def week_bounds(week: str) -> tuple[float, float]:
    """``[start, end)`` epoch seconds of an ISO week ``YYYY-Www`` (Monday 00:00 UTC)."""

    start = datetime.strptime(week + "-1", "%G-W%V-%u").replace(tzinfo=timezone.utc)
    return start.timestamp(), (start + timedelta(days=7)).timestamp()


def group_by_week(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    weeks: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        weeks.setdefault(iso_week(float(row["created_at"])), []).append(row)
    return dict(sorted(weeks.items()))


def _week_entry(week: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    start, end = week_bounds(week)
    comparison = build_report(list(rows))
    outcomes = comparison["outcomes_r"]
    verdict = {}
    for horizon in HORIZONS:
        legacy, governed = outcomes["legacy"][horizon], outcomes["governed"][horizon]
        if legacy["total_r"] is None and governed["total_r"] is None:
            verdict[horizon] = "no_outcomes"
            continue
        delta = float(governed["total_r"] or 0.0) - float(legacy["total_r"] or 0.0)
        verdict[horizon] = "governed_better" if delta > 0 else "legacy_better" if delta < 0 else "equal"
    return {
        "week": week,
        "start": datetime.fromtimestamp(start, tz=timezone.utc).isoformat(timespec="seconds"),
        "end": datetime.fromtimestamp(end, tz=timezone.utc).isoformat(timespec="seconds"),
        "decisions": comparison["decisions"],
        "governed_completed": comparison["governed_completed"],
        "agreement_rate": comparison["agreement_rate"],
        "direction_agreement_rate": comparison["direction_agreement_rate"],
        "would_have_traded": comparison["would_have_traded"],
        "outcomes_r": outcomes,
        "total_r_verdict": verdict,
        "confusion": comparison["confusion"],
        "governed_no_trade_reasons": comparison["governed_no_trade_reasons"],
        "cost_usd": comparison["cost_usd"],
    }


def build_weekly_report(rows: Sequence[Mapping[str, Any]], *, now: float, weeks: int = 4) -> dict[str, Any]:
    """The last ``weeks`` ISO weeks up to the one containing ``now`` (empty weeks included)."""

    current = iso_week(now)
    start, _ = week_bounds(current)
    wanted = [iso_week(start - 7 * 86400 * offset) for offset in range(max(1, weeks) - 1, -1, -1)]
    grouped = group_by_week(rows)
    combined = _week_entry(current, [row for week in wanted for row in grouped.get(week, [])])
    combined["week"] = f"{wanted[0]}..{wanted[-1]}"
    combined["start"] = datetime.fromtimestamp(week_bounds(wanted[0])[0], tz=timezone.utc).isoformat(timespec="seconds")
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "generated_at": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(timespec="seconds"),
        "current_week": current,
        "weeks": [_week_entry(week, grouped.get(week, [])) for week in wanted],
        "all_weeks": combined,
    }


def _fmt(value: Any, pattern: str = "{:.3f}") -> str:
    if value is None:
        return "n/a"
    return pattern.format(value) if isinstance(value, float) else str(value)


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [f"# Shadow comparison, week {report['current_week']}", "",
             f"Generated {report['generated_at']}. R multiples assume the playbook levels were taken; "
             "a stop crossing counts as -1R from then on.", "",
             "| Week | Decisions | Governed completed | Action agreement | Direction agreement | "
             "Would trade (legacy / governed / both) | +24h total R legacy | +24h total R governed | Verdict +24h |",
             "|---|---|---|---|---|---|---|---|---|"]
    for entry in [*report["weeks"], report["all_weeks"]]:
        trades = entry["would_have_traded"]
        legacy, governed = entry["outcomes_r"]["legacy"]["24h"], entry["outcomes_r"]["governed"]["24h"]
        lines.append(
            f"| {entry['week']} | {entry['decisions']} | {entry['governed_completed']} | "
            f"{_fmt(entry['agreement_rate'], '{:.1%}')} | {_fmt(entry['direction_agreement_rate'], '{:.1%}')} | "
            f"{trades['legacy']} / {trades['governed']} / {trades['both']} | {_fmt(legacy['total_r'])} | "
            f"{_fmt(governed['total_r'])} | {entry['total_r_verdict']['24h']} |")
    current = report["weeks"][-1]
    lines += ["", f"## Outcomes, week {current['week']}", "",
              "| Horizon | Legacy n | Legacy mean R | Legacy win | Governed n | Governed mean R | Governed win |",
              "|---|---|---|---|---|---|---|"]
    for horizon in HORIZONS:
        legacy, governed = current["outcomes_r"]["legacy"][horizon], current["outcomes_r"]["governed"][horizon]
        lines.append(f"| +{horizon} | {legacy['scored']} | {_fmt(legacy['mean_r'])} | "
                     f"{_fmt(legacy['win_rate'], '{:.0%}')} | {governed['scored']} | {_fmt(governed['mean_r'])} | "
                     f"{_fmt(governed['win_rate'], '{:.0%}')} |")
    reasons = current["governed_no_trade_reasons"]
    lines += ["", "## Governed no-trade reasons", ""]
    lines += [f"- `{reason}`: {count}" for reason, count in reasons.items()] or ["- none"]
    return "\n".join(lines) + "\n"


def write_weekly_report(report: Mapping[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    directory = Path(out_dir) / "weekly"
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"shadow-{report['current_week']}"
    json_path, md_path = directory / f"{stem}.json", directory / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
