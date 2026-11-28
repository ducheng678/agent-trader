"""Write ``report.json`` and ``report.md`` for a backtest run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: Any) -> str:
    return "n/a" if value is None else f"{float(value) * 100:.1f}%"


METRIC_ROWS = [
    ("Trades", "trades", _fmt),
    ("Hit rate", "hit_rate", _pct),
    ("Average R", "average_r", _fmt),
    ("Expectancy (R/trade)", "expectancy_r", _fmt),
    ("Expectancy (USD/trade)", "expectancy_usd", lambda v: _fmt(v, 2)),
    ("Profit factor", "profit_factor", _fmt),
    ("Net PnL (USD)", "net_pnl_usd", lambda v: _fmt(v, 2)),
    ("Max drawdown", "max_drawdown_ratio", _pct),
    ("Fees (USD)", "fees_usd", lambda v: _fmt(v, 2)),
    ("Funding (USD)", "funding_usd", lambda v: _fmt(v, 2)),
    ("Slippage (USD)", "slippage_usd", lambda v: _fmt(v, 2)),
    ("Mean entry slippage (bps)", "mean_entry_slippage_bps", lambda v: _fmt(v, 2)),
    ("Mean MAE (R)", "mean_mae_r", _fmt),
    ("Mean MFE (R)", "mean_mfe_r", _fmt),
    ("Guard rejections", "guard_rejections", _fmt),
    ("Sizing rejections", "sizing_rejections", _fmt),
    ("Planned-loss breaches", "planned_loss_breaches", _fmt),
]


def render_markdown(report: Mapping[str, Any]) -> str:
    sources = report["sources"]
    names = list(sources)
    contamination = report["contamination"]
    lines = [
        f"# Backtest report: {report['candidate']}",
        "",
        f"- Window: {report['window']['start']} to {report['window']['end']} ({report['window']['events']} events)",
        f"- Tape: {report['tape']['interval']} {', '.join(report['tape']['symbols'])} from {report['tape']['source'] or 'in-memory'}",
        f"- Decision model: {report.get('model') or 'n/a'}; knowledge cutoff: {report.get('model_cutoff') or 'not set'}",
        f"- Headline scope: **{contamination['headline_scope']}**"
        f" (post-cutoff {contamination['post_cutoff_events']}, pre-cutoff {contamination['pre_cutoff_events']},"
        f" deterministic {contamination['no_model_events']})",
        "",
    ]
    if contamination["pre_cutoff_events"]:
        lines += [
            f"> Pre-cutoff windows are **{contamination['pre_cutoff_label']}**. They are reported separately"
            " and excluded from the headline numbers.",
            "",
        ]
    lines += ["## Headline metrics", "", "| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, key, fmt in METRIC_ROWS:
        lines.append(f"| {label} | " + " | ".join(fmt(sources[n]["headline"].get(key)) for n in names) + " |")
    cal = [sources[n]["headline"]["calibration"] for n in names]
    lines.append("| Brier score | " + " | ".join(_fmt(c["brier"]) for c in cal) + " |")
    lines.append("| Calibration error (ECE) | " + " | ".join(_fmt(c["ece"]) for c in cal) + " |")
    lines += ["", "## Comparison with baselines", "", "Paired bootstrap of mean R per event (flat = 0), 95% interval.", ""]
    lines += ["| Baseline | Scope | n | Mean diff (R) | CI low | CI high | Verdict |", "|---|---|---|---|---|---|---|"]
    for base, comp in report["comparisons"].items():
        for scope in ("headline", "all"):
            c = comp[scope]
            lines.append(
                f"| {base} | {scope} | {c['n']} | {_fmt(c['mean_diff'])} | {_fmt(c['ci_low'])} | {_fmt(c['ci_high'])} | {c.get('verdict', 'n/a')} |"
            )
    if contamination["pre_cutoff_events"]:
        lines += ["", f"## Pre-cutoff windows ({contamination['pre_cutoff_label']})", ""]
        lines += ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for label, key, fmt in METRIC_ROWS[:8]:
            lines.append(f"| {label} | " + " | ".join(fmt(sources[n]["pre_cutoff"].get(key)) for n in names) + " |")
    lines += ["", "## Limits and rejections", ""]
    for name in names:
        src = sources[name]
        lines.append(
            f"- **{name}**: guard rejections {src['guard_rejections'] or 'none'}; sizing rejections"
            f" {src['sizing_rejections'] or 'none'}; skipped {src['skipped'] or 'none'};"
            f" planned-loss breaches {src['planned_loss_breaches']}; drawdown limit breached"
            f" {_fmt(src['drawdown_limit_breached'])}; final equity {_fmt(src['final_equity_usd'], 2)} USD"
        )
    cand = sources[report["candidate"]]
    if cand["trades"]:
        lines += ["", f"## Trades ({report['candidate']})", ""]
        lines += ["| Event | Side | Entry | Exit | Reason | Net USD | R | MAE R | MFE R | Window |", "|---|---|---|---|---|---|---|---|---|---|"]
        label_by_event = {w["event_id"]: w["label"] for w in contamination["windows"]}
        for t in cand["trades"]:
            lines.append(
                f"| {t['event_id']} | {t['side']} | {_fmt(t['entry_fill'], 2)} | {_fmt(t['exit_price'], 2)} | {t['exit_reason']}"
                f" | {_fmt(t['net_pnl_usd'], 2)} | {_fmt(t['r_multiple'], 2)} | {_fmt(t['mae_r'], 2)} | {_fmt(t['mfe_r'], 2)}"
                f" | {label_by_event.get(t['event_id'], '')} |"
            )
    lines += ["", "## Simulation assumptions", ""] + [f"- {a}" for a in report["assumptions"]]
    return "\n".join(lines) + "\n"


def write_report(report: Mapping[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    json_path = target / "report.json"
    md_path = target / "report.md"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=False, allow_nan=False) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
