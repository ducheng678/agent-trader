"""Timeline report of one decision (markdown or JSON), secrets redacted."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from market_agent.ops.replay.capture import load_capture
from market_agent.ops.replay.rerun import RerunResult, rerun_decision, rerun_legacy_decision
from market_agent.ops.replay.sources import Gathered, ReplaySources, gather
from market_agent.ops.structured_logging import redact

REPORT_FORMAT = "decision-replay-report-v1"


def _decision_summary(gathered: Gathered) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for row in gathered.shadow_rows[-1:]:
        summary["legacy"] = row.get("legacy")
        summary["governed"] = row.get("governed")
        summary["governed_status"] = row.get("governed_status")
        summary["agreement"] = bool(row.get("action_agreement"))
    orders = [entry for entry in gathered.journal_entries if entry.get("kind") in {"order", "close", "cancel"}]
    summary["orders"] = len(orders)
    summary["risk_decisions"] = [
        (entry.get("payload") or {}).get("decision") or (entry.get("payload") or {}).get("code")
        for entry in gathered.journal_entries if entry.get("kind") == "risk_decision"
    ]
    summary["approvals"] = [{"approval_id": row.get("approval_id"), "status": row.get("status")}
                            for row in gathered.approvals]
    summary["model_cost_usd"] = round(sum(float(row.get("cost_usd") or 0.0) for row in gathered.spend), 6)
    summary["model_calls"] = len(gathered.spend)
    return summary


def build_report(trace_id: str, sources: ReplaySources, *, rerun: bool = False,
                 script: Optional[Path] = None, script_case: str = "") -> dict[str, Any]:
    gathered = gather(trace_id, sources)
    missing_sources = [status.name for status in gathered.sources if status.status in {"missing", "not_configured"}]
    report: dict[str, Any] = {
        "report_format": REPORT_FORMAT,
        "trace_id": trace_id,
        "found": gathered.found,
        "workflow_ids": sorted(item for item in gathered.workflow_ids if item),
        "sources": [status.as_dict() for status in gathered.sources],
        "missing_sources": missing_sources,
        "summary": _decision_summary(gathered),
        "timeline": [item.as_dict() for item in gathered.items],
    }
    if rerun:
        capture = load_capture(trace_id, sources.capture)
        result: RerunResult = rerun_decision(capture, shadow_rows=gathered.shadow_rows,
                                             journal_entries=gathered.journal_entries, script=script,
                                             script_case=script_case)
        report["rerun"] = result.as_dict()
        if capture.request is not None and capture.legacy_request is not None:
            # Shadow traces carry both decisions: re-run the legacy one too.
            report["legacy_rerun"] = rerun_legacy_decision(
                capture, shadow_rows=gathered.shadow_rows, journal_entries=gathered.journal_entries).as_dict()
    redacted: dict[str, Any] = redact(report)
    return redacted


def _cell(value: Any) -> str:
    return str(value if value is not None else "").replace("|", "\\|").replace("\n", " ")


def render_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Decision replay: trace `{report['trace_id']}`", ""]
    if not report.get("found"):
        lines += ["No record of this trace was found in any configured source.", ""]
    if report.get("workflow_ids"):
        lines += ["Workflows: " + ", ".join(f"`{item}`" for item in report["workflow_ids"]), ""]
    summary = report.get("summary") or {}
    lines += ["## Summary", ""]
    if "legacy" in summary:
        legacy, governed = summary.get("legacy") or {}, summary.get("governed") or {}
        lines.append(f"- Legacy decision: **{legacy.get('action')}** entry={legacy.get('entry_price')} "
                     f"stop={legacy.get('stop_price')} {legacy.get('no_trade_reason') or ''}".rstrip())
        lines.append(f"- Governed decision: **{governed.get('action')}** entry={governed.get('entry_price')} "
                     f"stop={governed.get('stop_price')} status={summary.get('governed_status')} "
                     f"{governed.get('no_trade_reason') or ''}".rstrip())
        lines.append(f"- Agreement: {summary.get('agreement')}")
    lines.append(f"- Orders journaled: {summary.get('orders', 0)}")
    if summary.get("approvals"):
        lines.append("- Approvals: " + ", ".join(f"{item['approval_id']} ({item['status']})"
                                                 for item in summary["approvals"]))
    lines.append(f"- Model calls in the spend ledger: {summary.get('model_calls', 0)} "
                 f"(${summary.get('model_cost_usd', 0.0)})")
    lines += ["", "## Sources", "", "| Source | Status | Records | Location | Note |", "|---|---|---|---|---|"]
    for status in report.get("sources", []):
        lines.append(f"| {_cell(status['name'])} | {_cell(status['status'])} | {status['count']} | "
                     f"{_cell(status['location'])} | {_cell(status['note'])} |")
    lines += ["", "## Timeline", "", "| Time (UTC) | Source | Kind | What |", "|---|---|---|---|"]
    for item in report.get("timeline", []):
        lines.append(f"| {_cell(item['time'])} | {_cell(item['source'])} | {_cell(item['kind'])} | "
                     f"{_cell(item['summary'])} |")
    rerun = report.get("rerun")
    if rerun is not None:
        lines += ["", "## Rerun", ""]
        if not rerun.get("ran"):
            lines.append("The decision was not re-executed.")
        else:
            lines.append(f"Provider: {rerun.get('provider')}")
            outcome = rerun.get("outcome") or {}
            lines.append(f"- Rerun outcome: **{outcome.get('action')}** entry={outcome.get('entry_price')} "
                         f"stop={outcome.get('stop_price')} {outcome.get('no_trade_reason') or ''}".rstrip())
            if rerun.get("recorded") is not None:
                lines.append(f"- Recorded outcome ({rerun.get('recorded_source')}): "
                             f"**{(rerun.get('recorded') or {}).get('action')}**")
                if rerun.get("diff"):
                    lines += ["", "| Field | Recorded | Rerun |", "|---|---|---|"]
                    for change in rerun["diff"]:
                        lines.append(f"| {_cell(change['field'])} | {_cell(change['recorded'])} | "
                                     f"{_cell(change['rerun'])} |")
                else:
                    lines.append("- The rerun matches the recorded decision.")
        if rerun.get("error"):
            lines.append(f"- Error: {rerun['error']}")
        for item in rerun.get("missing") or []:
            lines.append(f"- Missing: {item}")
        for note in rerun.get("notes") or []:
            lines.append(f"- Note: {note}")
    return "\n".join(lines) + "\n"
