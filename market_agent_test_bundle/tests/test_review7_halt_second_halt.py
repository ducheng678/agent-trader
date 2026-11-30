"""Review 7 M1: a second halt while halted is recorded, journaled and voids pending resumes.

Before: ``HaltSwitch.halt`` wrote and journaled only when no halt file existed,
so a stop-placement failure during an operator's investigation left no trace
and the operator's older resume request still cleared it.
"""

from __future__ import annotations

import json

import pytest

from market_agent.execution import order_journal
from market_agent.execution.halt_control import HaltControl, HaltControlError, Operator, requests_path_for
from market_agent.execution.risk_guard import HaltSwitch, halt_cause_digests


def _halt_entries() -> list[dict]:
    journal = order_journal.default_journal()
    return [entry["payload"] for entry in journal.iter_entries()
            if entry["kind"] == "halt_control" and entry["payload"]["action"] == "halt"]


def _actions() -> list[str]:
    journal = order_journal.default_journal()
    return [entry["payload"]["action"] for entry in journal.iter_entries() if entry["kind"] == "halt_control"]


def test_second_halt_is_journaled_and_supersedes_the_old_request(tmp_path):
    """test_r7_second_halt, inverted: the old request no longer resumes."""
    switch = HaltSwitch(tmp_path / "halt.json")
    switch.halt("operator investigating fills", actor="operator")
    control = HaltControl(switch)
    request = control.request_resume("fills explained", Operator("alice", "token"))["pending"]
    # While the request is pending, the stop placement fails and the executor halts:
    switch.halt("stop placement failed; position flattened", actor="executor")

    status = switch.status()
    assert status["halted"] and status["reason"] == "operator investigating fills"
    assert [cause["reason"] for cause in status["causes"]] == [
        "operator investigating fills", "stop placement failed; position flattened"]
    assert [item["reason"] for item in _halt_entries()] == [
        "operator investigating fills", "stop placement failed; position flattened"]
    assert _halt_entries()[1]["already_halted"] is True and _halt_entries()[1]["actor"] == "executor"

    with pytest.raises(HaltControlError, match="not pending|halt changed"):
        control.approve_resume(request["request_id"], Operator("bob", "token"))
    assert switch.is_halted()
    assert "resume_superseded" in _actions()
    assert control.pending() == []


def test_a_new_request_covers_every_cause(tmp_path):
    switch = HaltSwitch(tmp_path / "halt.json")
    switch.halt("first", actor="operator")
    switch.halt("second", actor="risk_guard")
    control = HaltControl(switch)
    request = control.request_resume("both understood", Operator("alice", "token"))["pending"]
    assert request["halt_causes"] == halt_cause_digests(switch.status())
    assert len(request["halt_causes"]) == 2
    out = control.approve_resume(request["request_id"], Operator("bob", "token"))
    assert out["ok"] and not switch.is_halted()


def test_resume_refuses_a_halt_that_gained_a_cause_after_the_approval(tmp_path):
    """The race inside the approval: the halt grows between the check and the unlink."""
    switch = HaltSwitch(tmp_path / "halt.json")
    switch.halt("first", actor="operator")
    approved = halt_cause_digests(switch.status())
    switch.halt("late", actor="executor")
    status = switch.resume(expected_causes=approved)
    assert status["halted"] and "resume_refused" in status
    assert [cause["reason"] for cause in status["causes"]] == ["first", "late"]


def test_superseding_needs_no_request_file(tmp_path):
    switch = HaltSwitch(tmp_path / "halt.json")
    switch.halt("a")
    switch.halt("b")
    assert not requests_path_for(switch.path).exists()


def test_the_same_cause_is_recorded_once(tmp_path):
    switch = HaltSwitch(tmp_path / "halt.json")
    switch.halt("a", actor="operator")
    record = switch.status()
    switch.path.write_text(json.dumps({**{k: v for k, v in record.items() if k != "halted"},
                                      "causes": record["causes"] * 2}), encoding="utf-8")
    assert len(halt_cause_digests(switch.status())) == 1
