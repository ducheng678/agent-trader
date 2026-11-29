"""Re-execute one governed decision offline from its recorded inputs (OBS-06 ``--rerun``).

The real governed workflow (:class:`ProductionWorkflowApplication` with the
coordinated graph, risk gate and assembly, as in the fault suite) runs on the
recorded ``WorkflowRequest`` with the clock set to the recorded ``as_of``.
The model provider is, in order of preference:

1. ``--script <scripted-responses-v1 file>``: the evaluation's
   :class:`~market_agent.evaluation.scripted_provider.ScriptedModelProvider`;
2. the model responses the trace recorded
   (:class:`~market_agent.ops.replay.capture.RecordedModelProvider`).

Without a recorded request, or with neither a script nor recorded responses,
nothing runs and the result names what is missing. The outcome is normalised
with the convergence read API and diffed field by field against the recorded
governed decision (comparison row, else the ``shadow_intent`` journal entry).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from market_agent.ops.replay.capture import Capture, RecordedModelProvider

COMPARED_FIELDS = ("action", "entry_price", "stop_price", "confidence", "execute_now", "no_trade_reason")
PRICE_TOLERANCE = 1e-9


@dataclass
class RerunResult:
    ran: bool
    provider: str = ""
    missing: list[str] = field(default_factory=list)
    error: str = ""
    outcome: Optional[dict[str, Any]] = None
    recorded: Optional[dict[str, Any]] = None
    recorded_source: str = ""
    diff: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def matches(self) -> Optional[bool]:
        if not self.ran or self.outcome is None or self.recorded is None:
            return None
        return not self.diff

    def as_dict(self) -> dict[str, Any]:
        return {"ran": self.ran, "provider": self.provider, "missing": self.missing, "error": self.error,
                "outcome": self.outcome, "recorded": self.recorded, "recorded_source": self.recorded_source,
                "diff": self.diff, "matches": self.matches, "notes": self.notes}


def recorded_governed_decision(shadow_rows: list[dict[str, Any]],
                               journal_entries: list[dict[str, Any]],
                               workflow_id: str = "") -> tuple[Optional[dict[str, Any]], str]:
    for row in reversed(shadow_rows):
        if not workflow_id or row.get("workflow_id") == workflow_id:
            governed = row.get("governed")
            if isinstance(governed, dict):
                return governed, f"convergence row {row.get('workflow_id')}"
    for entry in reversed(journal_entries):
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
        if entry.get("kind") == "shadow_intent" and (not workflow_id or payload.get("workflow_id") == workflow_id):
            intent = payload.get("intent")
            if isinstance(intent, dict):
                return intent, f"order journal shadow_intent seq {entry.get('seq')}"
    return None, ""


def diff_decisions(recorded: dict[str, Any], outcome: dict[str, Any]) -> list[dict[str, Any]]:
    differences = []
    for name in COMPARED_FIELDS:
        before, after = recorded.get(name), outcome.get(name)
        if isinstance(before, (int, float)) and isinstance(after, (int, float)) \
                and not isinstance(before, bool) and not isinstance(after, bool):
            if abs(float(before) - float(after)) <= PRICE_TOLERANCE * max(1.0, abs(float(before))):
                continue
        elif before == after:
            continue
        differences.append({"field": name, "recorded": before, "rerun": after})
    return differences


def rerun_decision(capture: Capture, *, shadow_rows: list[dict[str, Any]], journal_entries: list[dict[str, Any]],
                   script: Optional[Path] = None, script_case: str = "") -> RerunResult:
    record = capture.request
    if record is None or not isinstance(record.get("request"), dict):
        return RerunResult(False, missing=[
            "the governed WorkflowRequest for this trace (replay capture 'request' record; set "
            "DECISION_REPLAY_CAPTURE_PATH where the decision runs and call capture.record_request)"])
    from market_agent.convergence import decisions
    from market_agent.evaluation import faults
    from market_agent.workflow_contracts import WorkflowRequest

    try:
        request = WorkflowRequest.model_validate(record["request"])
    except Exception as exc:
        return RerunResult(False, error=f"recorded request does not validate: {type(exc).__name__}: {exc}"[:500])
    recorded, recorded_source = recorded_governed_decision(shadow_rows, journal_entries, request.workflow_id)
    result = RerunResult(False, recorded=recorded, recorded_source=recorded_source)
    if recorded is None:
        result.notes.append("no recorded governed decision (convergence row or shadow_intent) to diff against")
    client: Any
    if script is not None:
        from market_agent.evaluation.scripted_provider import ScriptBook, ScriptContext, ScriptedModelProvider

        provider = ScriptedModelProvider(ScriptBook.from_file(script))
        provider.register(request.trace_id, ScriptContext(case_id=script_case or request.trace_id))
        client, result.provider = provider, f"scripted ({script})"
        recorded_provider = None
    elif capture.responses:
        recorded_provider = RecordedModelProvider(capture.responses)
        client, result.provider = recorded_provider, f"recorded ({len(capture.responses)} responses)"
    else:
        result.missing.append("recorded model responses for this trace (wrap the governed model client with "
                              "budget_ledger.wrap_governed_model_client and set DECISION_REPLAY_CAPTURE_PATH), "
                              "or pass --script <scripted-responses-v1 file>")
        return result
    start_epoch = float(record.get("as_of_epoch") or record.get("captured_at") or 0.0)
    run = faults.run_workflow(request, model_client=client, plan=None, start_epoch=start_epoch)
    result.ran = True
    if recorded_provider is not None:
        if recorded_provider.missing:
            result.missing.extend(f"recorded response for {item}" for item in recorded_provider.missing)
        result.notes.extend(recorded_provider.tier_changes)
        unused = len(capture.responses) - recorded_provider.served
        if unused:
            result.notes.append(f"{unused} recorded responses were not requested by the rerun")
    if run.error is not None:
        result.error = f"workflow raised {run.error}"
    result.outcome = decisions.governed_decision_from_result(run.result, symbol=request.active_symbol or "")
    if recorded is not None and result.outcome is not None:
        result.diff = diff_decisions(recorded, result.outcome)
    return result
