"""Review 7 H3: the two-person resume needs two real people, identified by the kernel.

Before: ``SUDO_USER`` (a plain environment variable) authenticated the
operator, so ``sudo -u agent-trader env SUDO_USER=bob ...`` let one person
request and approve. Now the invoking person is the audit login uid (or the
real uid), requests and approvals are HMAC-signed with a key only the halt
helper can read, and the requester and approver need two different login uids.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from market_agent.execution import halt_control, halt_helper
from market_agent.execution.halt_control import HaltControl, HaltControlError, Operator, authenticate
from market_agent.execution.risk_guard import HaltSwitch
from market_agent.ops.exit_gate import operators as exit_gate_operators
from market_agent.ops.exit_gate.operators import OperatorAuthError, authenticate_operator, load_operators
from market_agent.ops.invoker_identity import (
    UNSET_LOGINUID,
    InvokerIdentity,
    InvokerIdentityError,
    invoking_identity,
    read_loginuid,
)

ALICE = InvokerIdentity(1001, "alice", "loginuid")
BOB = InvokerIdentity(1002, "bob", "loginuid")


@pytest.fixture
def registry(tmp_path: Path) -> Path:
    path = tmp_path / "operators.json"
    path.write_text(json.dumps({"schema_version": "ops-operator-registry-v1", "operators": [
        {"operator_id": "alice", "name": "Alice A", "github": "alice", "os_users": ["alice"]},
        {"operator_id": "bob", "name": "Bob B", "github": "bob", "os_users": ["bob"]},
    ]}), encoding="utf-8")
    return path


@pytest.fixture
def strict(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    key = tmp_path / "halt_control.key"
    key.write_text("h" * 48, encoding="utf-8")
    key.chmod(0o600)
    monkeypatch.setenv("HALT_CONTROL_KEY_FILE", str(key))
    monkeypatch.delenv("SUDO_USER", raising=False)
    switch = HaltSwitch(tmp_path / "halt.json")
    switch.halt("daily loss", actor="risk_guard")
    return switch


def _auth(name: str, registry: Path, who: InvokerIdentity, **extra):
    return authenticate(name, registry_path=registry, effective_user="agent-trader", identity=who, **extra)


# --------------------------------------------------------------------------- the reviewer's reproduction


def test_spoofed_sudo_user_does_not_authenticate_anyone(strict, registry, monkeypatch):
    """test_r7_sudo_spoof: alice sets SUDO_USER=alice, then SUDO_USER=bob; the kernel still says alice."""
    control = HaltControl(strict)
    alice = _auth("alice", registry, ALICE, env={**os.environ, "SUDO_USER": "alice"})
    request = control.request_resume("fixed", alice)
    # `sudo -u agent-trader env SUDO_USER=bob ...` by alice: the login uid is still alice's.
    with pytest.raises(HaltControlError, match="authenticated as 'alice', not 'bob'"):
        _auth("bob", registry, ALICE, env={**os.environ, "SUDO_USER": "bob"})
    # Even an Operator object claiming bob but carrying alice's login uid is refused.
    with pytest.raises(HaltControlError, match="login uid"):
        control.approve_resume(request["pending"]["request_id"], Operator("bob", "loginuid", ALICE.uid))
    assert strict.is_halted()


def test_this_test_process_cannot_authenticate_without_a_login_uid(strict, registry):
    """No injected identity: this process (no login uid recorded, or root) is nobody's account."""
    with pytest.raises(HaltControlError, match="operator authentication failed"):
        authenticate("alice", registry_path=registry, env={**os.environ, "SUDO_USER": "alice"},
                     effective_user="agent-trader")


def test_two_people_with_two_login_uids_resume(strict, registry):
    control = HaltControl(strict)
    request = control.request_resume("fixed", _auth("alice", registry, ALICE))["pending"]
    assert request["requested_uid"] == ALICE.uid and request["signature"].startswith("hmac-sha256-v1:")
    out = control.approve_resume(request["request_id"], _auth("bob", registry, BOB))
    assert out["ok"] and not strict.is_halted()
    assert out["approved"]["requested_uid"] == ALICE.uid and out["approved"]["approved_uid"] == BOB.uid


def test_strict_mode_refuses_token_files_and_the_operators_own_account(strict, registry, tmp_path):
    token = tmp_path / "alice.token"
    token.write_text("a" * 40, encoding="utf-8")
    with pytest.raises(HaltControlError, match="development and test"):
        authenticate("alice", token_file=token, registry_path=registry, effective_user="agent-trader")
    with pytest.raises(HaltControlError, match="own account"):
        authenticate("alice", registry_path=registry, effective_user="alice", identity=ALICE)
    with pytest.raises(HaltControlError, match="login uid"):
        HaltControl(strict).request_resume("x", Operator("alice", "token"))


def test_strict_mode_without_the_halt_control_key_is_refused(strict, registry, monkeypatch):
    monkeypatch.delenv("HALT_CONTROL_KEY_FILE")
    with pytest.raises(HaltControlError, match="halt helper"):
        HaltControl(strict).request_resume("x", _auth("alice", registry, ALICE))


def test_a_hand_written_or_edited_request_is_refused(strict, registry):
    control = HaltControl(strict)
    request = control.request_resume("fixed", _auth("alice", registry, ALICE))["pending"]
    document = json.loads(control.store.path.read_text(encoding="utf-8"))
    # An operator who can write the file (they cannot, in production) changes the requester.
    document["requests"][request["request_id"]]["requested_by"] = "mallory"
    document["requests"][request["request_id"]]["requested_uid"] = 4242
    control.store.path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(HaltControlError, match="no valid halt-control signature"):
        control.approve_resume(request["request_id"], _auth("bob", registry, BOB))
    assert strict.is_halted()


# --------------------------------------------------------------------------- the privileged helper


def test_halt_helper_round_trip(strict, registry, monkeypatch, capsys):
    monkeypatch.setattr(halt_control, "_effective_user", lambda: "agent-trader")
    monkeypatch.setattr(exit_gate_operators, "DEFAULT_OPERATORS", registry)
    monkeypatch.setenv("TRADING_HALT_PATH", str(strict.path))
    assert halt_helper.main(["request", "--reason", "fixed", "--operator", "alice"], identity=ALICE,
                            env_files=()) == 0
    request_id = json.loads(capsys.readouterr().out)["pending"]["request_id"]
    # alice cannot approve her own request, whatever she claims.
    assert halt_helper.main(["approve", request_id, "--operator", "bob"], identity=ALICE, env_files=()) == 1
    assert "authenticated as 'alice'" in json.loads(capsys.readouterr().out)["refused"]
    assert halt_helper.main(["approve", request_id, "--operator", "bob"], identity=BOB, env_files=()) == 0
    assert json.loads(capsys.readouterr().out)["status"] == {"halted": False}


def test_halt_helper_has_no_token_or_registry_option():
    help_text = halt_helper.build_parser().format_help()
    for sub in ("request", "approve"):
        with pytest.raises(SystemExit):
            halt_helper.build_parser().parse_args([sub, "x", "--operator", "a", "--operator-token-file", "t"])
        with pytest.raises(SystemExit):
            halt_helper.build_parser().parse_args([sub, "x", "--operator", "a", "--operators", "o.json"])
    assert "token" not in help_text


def test_halt_helper_loads_only_root_owned_unwritable_env_files(tmp_path):
    env_file = tmp_path / "agent-trader.env"
    env_file.write_text("# comment\nTRADING_HALT_PATH=/opt/x/halt.json\nexport A_B='quoted'\n", encoding="utf-8")
    env_file.chmod(0o640)
    target: dict[str, str] = {}
    if os.getuid() == 0:
        assert halt_helper.load_root_env_files([env_file], target) == [str(env_file)]
        assert target == {"TRADING_HALT_PATH": "/opt/x/halt.json", "A_B": "quoted"}
    else:
        with pytest.raises(halt_helper.HelperConfigError, match="owned by root"):
            halt_helper.load_root_env_files([env_file], target)
    env_file.chmod(0o662)
    with pytest.raises(halt_helper.HelperConfigError, match="writable"):
        halt_helper.load_root_env_files([env_file], {}, require_root=False)
    assert halt_helper.load_root_env_files([tmp_path / "missing.env"], {}) == []


# --------------------------------------------------------------------------- the kernel identity


def test_invoking_identity_prefers_the_login_uid(tmp_path):
    loginuid = tmp_path / "loginuid"
    loginuid.write_text("1001", encoding="ascii")
    who = invoking_identity(loginuid_path=loginuid, real_uid=lambda: 998, name_for_uid=lambda uid: f"user{uid}")
    assert who == InvokerIdentity(1001, "user1001", "loginuid")
    loginuid.write_text(str(UNSET_LOGINUID), encoding="ascii")
    who = invoking_identity(loginuid_path=loginuid, real_uid=lambda: 998, name_for_uid=lambda uid: f"user{uid}")
    assert who == InvokerIdentity(998, "user998", "uid")
    assert read_loginuid(tmp_path / "missing") is None


def test_invoking_identity_ignores_sudo_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("SUDO_USER", "bob")
    monkeypatch.setenv("SUDO_UID", "1002")
    monkeypatch.setenv("USER", "bob")
    who = invoking_identity(loginuid_path=tmp_path / "none", real_uid=lambda: os.getuid())
    assert who.uid == os.getuid() and who.user != "bob"


def test_unknown_uid_has_no_identity(tmp_path):
    def unknown(uid: int) -> str:
        raise InvokerIdentityError("no such uid")

    with pytest.raises(InvokerIdentityError):
        invoking_identity(loginuid_path=tmp_path / "none", real_uid=lambda: 77777, name_for_uid=unknown)


# --------------------------------------------------------------------------- the exit-gate recorder


def test_exit_gate_operator_auth_uses_the_same_kernel_identity(registry, tmp_path, monkeypatch):
    operators = load_operators(registry)
    production = {"MARKET_AGENT_ENVIRONMENT": "production"}
    assert authenticate_operator(operators, "bob", env=production, identity=BOB) == "bob"
    with pytest.raises(OperatorAuthError, match="authenticated as 'alice'"):
        authenticate_operator(operators, "bob", env={**production, "SUDO_USER": "bob"}, identity=ALICE)
    token = tmp_path / "bob.token"
    token.write_text("b" * 40, encoding="utf-8")
    with pytest.raises(OperatorAuthError, match="development and test"):
        authenticate_operator(operators, "bob", env=production, token_file=token)
    # Without an injected identity the recorder asks the kernel (this process is not bob).
    monkeypatch.setenv("SUDO_USER", "bob")
    with pytest.raises(OperatorAuthError):
        authenticate_operator(operators, "bob", env=production)
