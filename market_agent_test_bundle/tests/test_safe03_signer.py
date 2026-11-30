"""SAFE-03: the separate signer process.

Signing round trip over the Unix socket with a throwaway key, refusals,
halt behaviour, journaling, and a trading process with HL_SIGNER=remote
that never loads the key.
"""

from __future__ import annotations

import os
import shutil
import socket
import stat
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator

import eth_account
import pytest
from hyperliquid.utils.constants import TESTNET_API_URL
from hyperliquid.utils.signing import (
    recover_agent_or_user_from_l1_action,
    sign_l1_action,
)

from market_agent.execution import key_custody, lease
from market_agent.execution.order_journal import OrderJournal
from market_agent.execution.risk_guard import HaltSwitch, RiskLimits
from market_agent.execution.signer import client as signer_client
from market_agent.execution.signer import protocol
from market_agent.execution.signer.client import RemoteSigner, RemoteSignerError, gateway_exchange_class
from market_agent.execution.signer.daemon import SignerConfigError, SignerDaemon, parse_socket_mode
from market_agent.execution.signer.policy import SignerPolicy, classify_action

ACCOUNT = "0x" + "ab" * 20


def _order(*, reduce_only: bool, price: str = "100", size: str = "1", tif: str = "Ioc", asset: int = 0) -> Dict[str, Any]:
    return {"a": asset, "b": True, "p": price, "s": size, "r": reduce_only, "t": {"limit": {"tif": tif}},
            "c": "0x" + "00" * 15 + "01"}


def _order_action(**kwargs: Any) -> Dict[str, Any]:
    return {"type": "order", "orders": [_order(**kwargs)], "grouping": "na"}


@pytest.fixture
def short_dir() -> Iterator[Path]:
    # AF_UNIX paths are limited to ~108 bytes; pytest's tmp_path can be longer.
    directory = Path(tempfile.mkdtemp(prefix="sg"))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


@pytest.fixture
def signer(short_dir: Path) -> Iterator[Dict[str, Any]]:
    wallet = eth_account.Account.create()
    halt = HaltSwitch(short_dir / "halt.json")
    journal = OrderJournal(short_dir / "signer.jsonl")
    policy = SignerPolicy(
        limits=RiskLimits(max_leverage=5, max_order_notional_usd=1_000.0, max_position_notional_usd=2_000.0,
                          max_risk_orders_per_minute=2, symbol_allowlist=frozenset({"BTC"})),
        halt_switch=halt,
        is_mainnet=False,
        asset_names={0: "BTC", 1: "ETH"},
        rate_multiplier=5,
        reference_price=REFERENCE.get,
    )
    daemon = SignerDaemon(wallet=wallet, policy=policy, socket_path=short_dir / "s.sock", journal=journal,
                          journal_required=True, key_path=str(short_dir / "key"))
    daemon.start()
    try:
        yield {"wallet": wallet, "daemon": daemon, "halt": halt, "journal": journal,
               "client": RemoteSigner(short_dir / "s.sock", timeout=5.0)}
    finally:
        daemon.stop()


def _now_ms() -> int:
    return int(time.time() * 1000)


def _exp(seconds: float = 3.0) -> int:
    """A signature expiry inside the signer's window (5 s for risk increases)."""
    return _now_ms() + int(seconds * 1000)


REFERENCE = {0: 100.0, 1: 100.0}


def test_round_trip_signature_matches_local_signing_and_recovers_the_signer(signer):
    action = _order_action(reduce_only=False)
    nonce = _now_ms()
    expires = _exp()
    remote = signer["client"].sign_l1_action(action, None, nonce, expires, False)
    local = sign_l1_action(signer["wallet"], action, None, nonce, expires, False)
    assert remote == local
    recovered = recover_agent_or_user_from_l1_action(action, remote, None, nonce, expires, False)
    assert recovered.lower() == signer["wallet"].address.lower()
    assert signer["client"].address == signer["wallet"].address


def test_socket_is_owner_only_and_status_names_the_key_path(signer):
    mode = stat.S_IMODE(os.stat(signer["daemon"].socket_path).st_mode)
    assert mode == 0o600
    status = signer["client"].status()
    assert status["network"] == "testnet" and status["uid"] == os.getuid()
    assert status["key_path"].endswith("key")


def test_only_owner_only_socket_modes_are_accepted():
    assert parse_socket_mode("0600") == 0o600
    assert parse_socket_mode("0660") == 0o660
    for bad in ("0666", "0644", "0700", "x"):
        with pytest.raises(SignerConfigError):
            parse_socket_mode(bad)


def test_peer_uid_outside_the_allowlist_is_refused(signer):
    daemon = signer["daemon"]
    assert daemon._peer_allowed(os.getuid())
    if hasattr(socket, "SO_PEERCRED"):
        assert not daemon._peer_allowed(os.getuid() + 4242)
        assert not daemon._peer_allowed(None)


@pytest.mark.parametrize(
    "action,code",
    [
        ({"type": "usdSend", "destination": ACCOUNT, "amount": "1", "time": 1}, "action_type_not_allowed"),
        ({"type": "withdraw3", "destination": ACCOUNT, "amount": "1", "time": 1}, "action_type_not_allowed"),
        ({"type": "approveAgent", "agentAddress": ACCOUNT}, "action_type_not_allowed"),
        ({"type": "order", "orders": [_order(reduce_only=False)], "grouping": "na",
          "builder": {"b": ACCOUNT, "f": 10}}, "malformed"),
        ({"type": "order", "orders": [{**_order(reduce_only=False), "x": 1}], "grouping": "na"}, "malformed"),
        ({"type": "order", "orders": [_order(reduce_only=False, price="nan")], "grouping": "na"}, "malformed"),
        ({"type": "order", "orders": [], "grouping": "na"}, "malformed"),
        ({"type": "updateLeverage", "asset": 0, "isCross": True, "leverage": 20}, "leverage_limit"),
        (_order_action(reduce_only=False, size="20"), "order_notional_limit"),
        (_order_action(reduce_only=False, asset=1), "symbol_not_allowed"),
        (_order_action(reduce_only=False, asset=7), "symbol_unknown"),
    ],
)
def test_signer_refuses_unknown_malformed_and_over_cap_actions(signer, action, code):
    with pytest.raises(RemoteSignerError) as raised:
        signer["client"].sign_l1_action(action, None, _now_ms(), _exp(), False)
    assert raised.value.code == code


def test_a_non_object_action_is_refused(signer):
    response = signer["daemon"].handle({"op": "sign_l1_action", "action": "not an object", "vault_address": None,
                                        "nonce": _now_ms(), "expires_after": _exp(), "is_mainnet": False}, peer_uid=None)
    assert response == {"ok": False, "code": "malformed", "error": "action must be an object"}
    assert signer["daemon"].handle({"op": "export_key"}, peer_uid=None)["code"] == "unknown_op"


def test_signer_refuses_vaults_other_networks_and_stale_nonces(signer):
    action = _order_action(reduce_only=True)
    client = signer["client"]
    with pytest.raises(RemoteSignerError, match="vault_not_allowed"):
        client.sign_l1_action(action, ACCOUNT, _now_ms(), _exp(), False)
    with pytest.raises(RemoteSignerError, match="network_mismatch"):
        client.sign_l1_action(action, None, _now_ms(), _exp(), True)
    with pytest.raises(RemoteSignerError, match="nonce_out_of_window"):
        client.sign_l1_action(action, None, _now_ms() - 10 * 60_000, _exp(), False)


def test_halt_refuses_risk_increases_but_signs_exits_and_cancels(signer):
    signer["halt"].halt("test halt", actor="test")
    client = signer["client"]
    with pytest.raises(RemoteSignerError, match="trading_halted"):
        client.sign_l1_action(_order_action(reduce_only=False), None, _now_ms(), _exp(), False)
    with pytest.raises(RemoteSignerError, match="trading_halted"):
        client.sign_l1_action({"type": "updateLeverage", "asset": 0, "isCross": True, "leverage": 2}, None, _now_ms(), _exp(), False)
    # Exits, stops, cancels and margin top-ups still go out while halted.
    assert client.sign_l1_action(_order_action(reduce_only=True), None, _now_ms(), _exp(), False)
    stop = {"type": "order", "grouping": "na", "orders": [{
        "a": 0, "b": False, "p": "90", "s": "1", "r": True,
        "t": {"trigger": {"isMarket": True, "triggerPx": "91", "tpsl": "sl"}}}]}
    assert client.sign_l1_action(stop, None, _now_ms(), _exp(), False)
    assert client.sign_l1_action({"type": "cancel", "cancels": [{"a": 0, "o": 12}]}, None, _now_ms(), _exp(), False)
    assert client.sign_l1_action({"type": "cancelByCloid", "cancels": [{"asset": 0, "cloid": "0x" + "00" * 16}]},
                                 None, _now_ms(), _exp(), False)
    assert client.sign_l1_action({"type": "updateIsolatedMargin", "asset": 0, "isBuy": True, "ntli": 1_000_000},
                                 None, _now_ms(), _exp(), False)
    signer["halt"].resume()
    assert client.sign_l1_action(_order_action(reduce_only=False), None, _now_ms(), _exp(), False)


def test_unloadable_limits_refuse_risk_increases_only(short_dir):
    policy = SignerPolicy(limits=None, limits_error="PolicyError: no released hash",
                          halt_switch=HaltSwitch(short_dir / "halt.json"), is_mainnet=False)
    common = {"vault_address": None, "nonce": _now_ms(), "expires_after": _exp(), "is_mainnet": False}
    assert policy.check(_order_action(reduce_only=False), **common).code == "policy_unavailable"
    assert policy.check(_order_action(reduce_only=True), **common).allowed


def test_signature_rate_backstop(short_dir):
    policy = SignerPolicy(limits=RiskLimits(max_risk_orders_per_minute=1), halt_switch=HaltSwitch(short_dir / "h.json"),
                          is_mainnet=False, rate_multiplier=2, reference_price=REFERENCE.get,
                          asset_names={0: "BTC", 1: "ETH"})
    common = {"vault_address": None, "expires_after": _exp(), "is_mainnet": False}
    decisions = [policy.check(_order_action(reduce_only=False), nonce=_now_ms(), **common).code for _ in range(3)]
    assert decisions == ["allowed", "allowed", "signature_rate_limit"]
    assert policy.check(_order_action(reduce_only=True), nonce=_now_ms(), **common).allowed


def test_every_request_is_journaled_with_its_decision(signer):
    client = signer["client"]
    client.sign_l1_action(_order_action(reduce_only=True), None, _now_ms(), _exp(), False)
    with pytest.raises(RemoteSignerError):
        client.sign_l1_action({"type": "usdSend"}, None, _now_ms(), _exp(), False)
    entries = list(signer["journal"].iter_entries())
    assert [entry["kind"] for entry in entries] == ["signature", "signature"]
    assert entries[0]["payload"]["decision"]["allowed"] is True
    assert entries[1]["payload"]["decision"]["code"] == "action_type_not_allowed"
    assert entries[0]["payload"]["peer_uid"] in {os.getuid(), None}
    assert signer["journal"].verify().ok


def test_unjournaled_risk_increase_is_not_signed_but_exits_are(short_dir):
    class BrokenJournal:
        def append(self, *_a: Any, **_k: Any) -> None:
            raise OSError("disk full")

    daemon = SignerDaemon(
        wallet=eth_account.Account.create(),
        policy=SignerPolicy(limits=RiskLimits(), halt_switch=HaltSwitch(short_dir / "h.json"), is_mainnet=False,
                            reference_price=REFERENCE.get, asset_names={0: "BTC", 1: "ETH"}),
        socket_path=short_dir / "x.sock", journal=BrokenJournal(), journal_required=True,  # type: ignore[arg-type]
    )
    request = {"op": "sign_l1_action", "vault_address": None, "nonce": _now_ms(), "expires_after": _exp(), "is_mainnet": False}
    assert daemon.handle({**request, "action": _order_action(reduce_only=False)}, peer_uid=None)["code"] == "journal_unavailable"
    assert daemon.handle({**request, "action": _order_action(reduce_only=True)}, peer_uid=None)["ok"] is True


def test_malformed_wire_messages_are_refused(signer):
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.settimeout(5)
    conn.connect(str(signer["daemon"].socket_path))
    conn.sendall(b"[1, 2]\n")
    response = protocol.read_message(conn)
    conn.close()
    assert response["ok"] is False and response["code"] == "bad_request"


def test_classifier_agrees_with_sdk_action_shapes():
    assert classify_action({"type": "scheduleCancel", "time": 1}).risk_increasing is False
    assert classify_action({"type": "updateIsolatedMargin", "asset": 0, "isBuy": True, "ntli": -5}).risk_increasing
    modify = {"type": "batchModify", "modifies": [{"oid": 5, "order": _order(reduce_only=True)}]}
    assert classify_action(modify).risk_increasing is False


# ---------------------------------------------------------------------- the trading process


def _fake_post(captured: Dict[str, Any]):
    def post(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        captured["path"] = path
        captured["payload"] = payload
        return {"status": "ok", "response": {"type": "order", "data": {"statuses": [{"resting": {"oid": 1}}]}}}

    return post


def _exchange_kwargs() -> Dict[str, Any]:
    return {"meta": {"universe": [{"name": "BTC", "szDecimals": 5}]}, "spot_meta": {"universe": [], "tokens": []},
            "account_address": ACCOUNT}


def test_gateway_exchange_with_remote_signer_posts_the_daemons_signature(signer, monkeypatch):
    checked = []
    exchange = gateway_exchange_class()(signer["client"], TESTNET_API_URL, action_check=checked.append, **_exchange_kwargs())
    captured: Dict[str, Any] = {}
    monkeypatch.setattr(exchange, "post", _fake_post(captured))
    exchange.order("BTC", True, 0.5, 100.0, {"limit": {"tif": "Gtc"}}, reduce_only=False)
    payload = captured["payload"]
    assert checked and checked[0]["type"] == "order"
    assert payload["signature"] != signer_client.PLACEHOLDER_SIGNATURE
    # The signed expiry is the one posted, and it is short for a risk increase.
    assert isinstance(payload["expiresAfter"], int)
    assert 0 < payload["expiresAfter"] - payload["nonce"] <= 5_000 + 1_000
    recovered = recover_agent_or_user_from_l1_action(payload["action"], payload["signature"], None, payload["nonce"],
                                                     payload["expiresAfter"], False)
    assert recovered.lower() == signer["wallet"].address.lower()
    # Signed without the expiry, the signature recovers to another address: the expiry is bound.
    unbound = recover_agent_or_user_from_l1_action(payload["action"], payload["signature"], None, payload["nonce"],
                                                   None, False)
    assert unbound.lower() != signer["wallet"].address.lower()


def test_gateway_exchange_posts_nothing_when_the_signer_refuses(signer, monkeypatch):
    signer["halt"].halt("test", actor="test")
    exchange = gateway_exchange_class()(signer["client"], TESTNET_API_URL, **_exchange_kwargs())
    captured: Dict[str, Any] = {}
    monkeypatch.setattr(exchange, "post", _fake_post(captured))
    with pytest.raises(RemoteSignerError, match="trading_halted"):
        exchange.order("BTC", True, 0.5, 100.0, {"limit": {"tif": "Gtc"}}, reduce_only=False)
    assert captured == {}
    exchange.order("BTC", False, 0.5, 100.0, {"limit": {"tif": "Gtc"}}, reduce_only=True)
    assert captured["payload"]["action"]["orders"][0]["r"] is True


def test_unreachable_signer_signs_nothing(short_dir, monkeypatch):
    client = RemoteSigner(short_dir / "missing.sock", timeout=0.5)
    with pytest.raises(RemoteSignerError) as raised:
        client.sign_l1_action(_order_action(reduce_only=True), None, _now_ms(), _exp(), False)
    assert raised.value.code == "unreachable"


class _Reader:
    base = TESTNET_API_URL
    account_address = ACCOUNT

    def get_meta(self) -> Dict[str, Any]:
        return {"universe": [{"name": "BTC", "szDecimals": 5}]}

    def get_safe_spot_meta(self) -> Dict[str, Any]:
        return {"universe": [], "tokens": []}


def test_trading_process_with_remote_signer_never_loads_the_key(signer, monkeypatch, short_dir):
    from market_agent.execution.gateway import orders

    monkeypatch.setenv("HL_SIGNER", "remote")
    monkeypatch.setenv("HL_SIGNER_SOCKET", str(signer["daemon"].socket_path))
    monkeypatch.setenv("HYPERLIQUID_NETWORK", "testnet")
    monkeypatch.setenv("HL_SECRET_KEY", "0x" + "22" * 32)  # must never be read
    monkeypatch.setenv("ENABLE_LIVE_TRADING", "false")

    def forbidden(*_a: Any, **_k: Any) -> str:
        raise AssertionError("the trading process loaded the signing key")

    monkeypatch.setattr(orders, "load_signing_key", forbidden)
    executor = orders.HyperliquidExecutor(_Reader(), "BTC")
    executor._ensure_exchange()
    assert isinstance(executor._wallet, RemoteSigner)
    assert executor._wallet.address == signer["wallet"].address
    # The key loader itself refuses in remote mode.
    with pytest.raises(RuntimeError, match="never loads"):
        key_custody.load_signing_key({"HL_SIGNER": "remote", "HL_SECRET_KEY": "0x" + "22" * 32})
    assert key_custody.load_signing_key({"HL_SIGNER": "remote", "HL_SECRET_KEY": "0x" + "22" * 32}, for_signer=True)
    lease.install_lease(None)


def test_strict_live_mode_requires_the_remote_signer(short_dir):
    base = {"ENABLE_LIVE_TRADING": "true", "MARKET_AGENT_ENVIRONMENT": "production"}
    problems = key_custody.signer_startup_problems({**base, "HL_SIGNER": "local"})
    assert problems and "HL_SIGNER=remote is required" in problems[0]
    assert key_custody.signer_startup_problems({**base, "MARKET_AGENT_ENVIRONMENT": "test"}) == []
    assert key_custody.signer_startup_problems({"HL_SIGNER": "bogus"})


def test_strict_live_remote_mode_refuses_a_readable_key_or_a_same_user_signer(signer, short_dir):
    key = short_dir / "key"
    key.write_text("0x" + "33" * 32, encoding="utf-8")
    key.chmod(0o600)
    env = {"ENABLE_LIVE_TRADING": "true", "MARKET_AGENT_ENVIRONMENT": "production", "HL_SIGNER": "remote",
           "HL_SIGNER_SOCKET": str(signer["daemon"].socket_path)}
    problems = key_custody.signer_startup_problems(env)
    assert any("can read the key file" in problem for problem in problems)
    assert any("own user" in problem for problem in problems)
    key.chmod(0o000)
    if os.access(key, os.R_OK):  # running as root: permissions do not stop us
        return
    problems = key_custody.signer_startup_problems({**env, "HL_SECRET_KEY": "0x" + "33" * 32})
    assert any("HL_SECRET_KEY must not be set" in problem for problem in problems)


def test_strict_live_remote_mode_refuses_an_unreachable_signer(short_dir):
    env = {"ENABLE_LIVE_TRADING": "true", "MARKET_AGENT_ENVIRONMENT": "production", "HL_SIGNER": "remote",
           "HL_SIGNER_SOCKET": str(short_dir / "none.sock")}
    problems = key_custody.signer_startup_problems(env)
    assert any("unavailable" in problem for problem in problems)


def test_runtime_config_accepts_remote_mode_without_a_key_file():
    from market_agent.runtime_config import RuntimeConfigError, validate_live_runtime_config

    env = {"ENABLE_LIVE_TRADING": "true", "HYPERLIQUID_NETWORK": "testnet", "HL_ACCOUNT_ADDRESS": ACCOUNT,
           "HL_SIGNER": "remote", "MARKET_AGENT_ENVIRONMENT": "test"}
    try:
        validate_live_runtime_config(env, check_filesystem=False)
    except RuntimeConfigError as exc:
        assert "HL_SECRET_KEY_FILE" not in str(exc)
    with pytest.raises(RuntimeConfigError, match="must not be set when HL_SIGNER=remote"):
        validate_live_runtime_config({**env, "HL_SECRET_KEY": "0x" + "44" * 32}, check_filesystem=False)


def test_systemd_unit_runs_the_signer_as_its_own_user():
    unit = (Path(__file__).resolve().parents[2] / "deploy" / "systemd" / "agent-trader-signer.service").read_text()
    assert "User=agent-trader-signer" in unit
    assert "python -m market_agent.execution.signer" in unit
    assert "LoadCredential=" in unit
