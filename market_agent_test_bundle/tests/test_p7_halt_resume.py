"""Two-person, journaled halt resume (blueprint 6.5 administrative tier, SAFE-02)."""

from __future__ import annotations

import json
from hashlib import sha256

import pytest

from market_agent.execution import halt_control
from market_agent.execution.__main__ import main as cli
from market_agent.execution.halt_control import HaltControl, HaltControlError, Operator, authenticate
from market_agent.execution.order_journal import OrderJournal
from market_agent.execution.risk_guard import HaltSwitch

TOKENS = {"alice": "a" * 40, "bob": "b" * 40}


@pytest.fixture
def env(tmp_path, monkeypatch):
    registry = tmp_path / "operators.json"
    registry.write_text(json.dumps({
        "schema_version": "ops-operator-registry-v1",
        "operators": [{"operator_id": name, "name": name.title(), "github": name, "os_users": [name],
                       "token_sha256": [sha256(token.encode()).hexdigest()]} for name, token in TOKENS.items()],
    }), encoding="utf-8")
    tokens = {}
    for name, token in TOKENS.items():
        path = tmp_path / f"{name}.token"
        path.write_text(token, encoding="utf-8")
        tokens[name] = str(path)
    halt_path = tmp_path / "halt.json"
    journal_path = tmp_path / "journal" / "orders.jsonl"
    monkeypatch.setenv("TRADING_HALT_PATH", str(halt_path))
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(journal_path))
    monkeypatch.delenv("SUDO_USER", raising=False)
    return {"registry": str(registry), "tokens": tokens, "halt": halt_path, "journal": journal_path}


def _strict(monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")


def _actions(env):
    if not env["journal"].exists():
        return []
    return [entry["payload"]["action"] for entry in OrderJournal(env["journal"]).iter_entries()
            if entry["kind"] == "halt_control"]


def _run(capsys, *argv):
    code = cli(list(argv))
    out = capsys.readouterr().out.strip().splitlines()
    return code, json.loads(out[-1]) if out else {}


def _op(env, name):
    return ["--operator", name, "--operator-token-file", env["tokens"][name], "--operators", env["registry"]]


def test_strict_two_person_resume_round_trip_is_journaled(env, monkeypatch, capsys):
    _strict(monkeypatch)
    assert _run(capsys, "halt", "--reason", "drill")[0] == 0
    code, out = _run(capsys, "resume", "--request", "--reason", "cause fixed", *_op(env, "alice"))
    assert code == 0, out
    request_id = out["pending"]["request_id"]
    assert HaltSwitch(env["halt"]).is_halted()  # a request alone clears nothing
    code, out = _run(capsys, "resume", "--approve", request_id, *_op(env, "bob"))
    assert code == 0, out
    assert out["status"] == {"halted": False}
    assert out["approved"]["requested_by"] == "alice" and out["approved"]["approved_by"] == "bob"
    assert _actions(env) == ["halt", "resume_requested", "resume_approved"]
    assert OrderJournal.from_env().verify(require_hmac=True).ok


def test_requester_cannot_approve_their_own_request(env, monkeypatch, capsys):
    _strict(monkeypatch)
    HaltSwitch(env["halt"]).halt("drill")
    request_id = _run(capsys, "resume", "--request", "--reason", "x", *_op(env, "alice"))[1]["pending"]["request_id"]
    code, out = _run(capsys, "resume", "--approve", request_id, *_op(env, "alice"))
    assert code == 1 and "different person" in out["refused"]
    assert HaltSwitch(env["halt"]).is_halted()
    assert _actions(env)[-1] == "resume_refused"


def test_operator_must_authenticate_as_the_claimed_id(env, monkeypatch, capsys):
    _strict(monkeypatch)
    HaltSwitch(env["halt"]).halt("drill")
    request_id = _run(capsys, "resume", "--request", "--reason", "x", *_op(env, "alice"))[1]["pending"]["request_id"]
    # bob's token, claiming to be someone unregistered / someone else.
    code, out = _run(capsys, "resume", "--approve", request_id, "--operator", "alice",
                     "--operator-token-file", env["tokens"]["bob"], "--operators", env["registry"])
    assert code == 1 and "authenticated as 'bob'" in out["refused"]
    code, out = _run(capsys, "resume", "--approve", request_id, "--operator", "mallory",
                     "--operators", env["registry"])
    assert code == 1 and "not a registered operator" in out["refused"]
    assert HaltSwitch(env["halt"]).is_halted()
    assert _actions(env).count("resume_refused") == 2


def test_sudo_user_authenticates_only_when_sudo_switched_accounts(env, monkeypatch):
    _strict(monkeypatch)
    monkeypatch.setenv("SUDO_USER", "alice")
    assert authenticate("alice", registry_path=env["registry"], effective_user="agent-trader-ops") == \
        Operator("alice", "sudo")
    with pytest.raises(HaltControlError, match="authentication failed"):
        authenticate("alice", registry_path=env["registry"], effective_user="alice")


def test_pending_resume_expires(env, monkeypatch, capsys):
    _strict(monkeypatch)
    switch = HaltSwitch(env["halt"])
    switch.halt("drill")
    clock = {"now": 1_000_000.0}
    control = HaltControl(switch, clock=lambda: clock["now"])
    request = control.request_resume("x", Operator("alice", "token"))["pending"]
    assert request["expires_at_epoch"] == 1_000_000.0 + 30 * 60
    clock["now"] += 30 * 60 + 1
    with pytest.raises(HaltControlError, match="expired"):
        control.approve_resume(request["request_id"], Operator("bob", "token"))
    assert switch.is_halted()
    assert "resume_expired" in _actions(env)


def test_a_new_halt_supersedes_an_older_request(env, monkeypatch):
    _strict(monkeypatch)
    switch = HaltSwitch(env["halt"])
    switch.halt("first")
    control = HaltControl(switch)
    request = control.request_resume("x", Operator("alice", "token"))["pending"]
    switch.resume()  # low-level primitive (another path), then a different halt
    switch.halt("second, unrelated", actor="risk_guard")
    with pytest.raises(HaltControlError, match="halt changed"):
        control.approve_resume(request["request_id"], Operator("bob", "token"))
    assert switch.status()["reason"] == "second, unrelated"


def test_strict_mode_refuses_single_operator_and_bare_resume(env, monkeypatch, capsys):
    _strict(monkeypatch)
    HaltSwitch(env["halt"]).halt("drill")
    code, out = _run(capsys, "resume", "--single-operator", "--reason", "x", *_op(env, "alice"))
    assert code == 1 and "refused in strict mode" in out["refused"]
    assert cli(["resume"]) == 2
    assert HaltSwitch(env["halt"]).is_halted()


def test_strict_mode_refuses_unauthenticated_operators(env, monkeypatch):
    _strict(monkeypatch)
    HaltSwitch(env["halt"]).halt("drill")
    with pytest.raises(HaltControlError, match="authenticated"):
        HaltControl(HaltSwitch(env["halt"])).request_resume("x", Operator("alice", "unauthenticated"))


def test_strict_resume_is_refused_when_the_journal_cannot_be_written(env, monkeypatch):
    _strict(monkeypatch)
    switch = HaltSwitch(env["halt"])
    switch.halt("drill")
    control = HaltControl(switch)
    request = control.request_resume("x", Operator("alice", "token"))["pending"]
    monkeypatch.setenv("ORDER_JOURNAL_KEY_FILE", str(env["halt"].parent / "missing.key"))
    with pytest.raises(HaltControlError, match="journal write failed"):
        control.approve_resume(request["request_id"], Operator("bob", "token"))
    assert switch.is_halted()


@pytest.mark.parametrize("actor", sorted(halt_control.AUTOMATIC_HALT_ACTORS))
def test_automatic_actors_never_resume(env, actor):
    with pytest.raises(HaltControlError, match="automatic halt actor"):
        authenticate(actor, registry_path=env["registry"])


def test_development_single_operator_warns_and_is_journaled(env, capsys):
    HaltSwitch(env["halt"]).halt("drill", actor="risk_guard")
    code = cli(["resume", "--single-operator", "--reason", "local test", "--operator", "dev-person"])
    captured = capsys.readouterr()
    assert code == 0
    assert "WARNING: --single-operator" in captured.err and "not authenticated" in captured.err
    assert json.loads(captured.out)["status"] == {"halted": False}
    assert _actions(env) == ["halt", "resume_single_operator"]


def test_automatic_halts_are_journaled_once(env):
    switch = HaltSwitch(env["halt"])
    switch.halt("daily loss", actor="risk_guard")
    switch.halt("again", actor="risk_guard")  # already halted: no new halt, no new entry
    entries = [e for e in OrderJournal(env["journal"]).iter_entries() if e["kind"] == "halt_control"]
    assert len(entries) == 1
    assert entries[0]["payload"]["actor"] == "risk_guard" and entries[0]["payload"]["reason"] == "daily loss"


def test_list_shows_pending_requests(env, capsys):
    HaltSwitch(env["halt"]).halt("drill")
    HaltControl(HaltSwitch(env["halt"])).request_resume("x", Operator("alice", "token"))
    code, out = _run(capsys, "resume", "--list")
    assert code == 0 and [item["requested_by"] for item in out["pending"]] == ["alice"]
