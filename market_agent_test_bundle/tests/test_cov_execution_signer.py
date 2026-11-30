"""Signer daemon (SAFE-03): configuration refusals, connection limits, request size and deadline
limits, refusals over the socket, reference prices and the ``python -m ... signer`` CLI.

No network: the public info endpoint is replaced by fakes.
"""

from __future__ import annotations

import grp
import os
import shutil
import signal
import socket
import stat
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List

import eth_account
import pytest

from market_agent.execution.order_journal import OrderJournal
from market_agent.execution.risk_guard import HaltSwitch, RiskLimits
from market_agent.execution.signer import __main__ as signer_cli
from market_agent.execution.signer import daemon as signer_daemon
from market_agent.execution.signer import protocol, reference
from market_agent.execution.signer.daemon import (
    SignerConfigError,
    SignerDaemon,
    build_from_env,
    parse_allowed_uids,
    parse_socket_mode,
)
from market_agent.execution.signer.policy import SignerPolicy
from market_agent.execution.signer.reference import InfoMids, ReferencePrices


@pytest.fixture
def short_dir() -> Iterator[Path]:
    # AF_UNIX paths are limited to ~108 bytes; pytest's tmp_path can be longer.
    directory = Path(tempfile.mkdtemp(prefix="sc"))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _order_action(*, reduce_only: bool) -> Dict[str, Any]:
    order = {"a": 0, "b": True, "p": "100", "s": "1", "r": reduce_only, "t": {"limit": {"tif": "Ioc"}},
             "c": "0x" + "00" * 15 + "01"}
    return {"type": "order", "orders": [order], "grouping": "na"}


def _request(action: Dict[str, Any]) -> Dict[str, Any]:
    return {"op": "sign_l1_action", "action": action, "vault_address": None, "nonce": _now_ms(),
            "expires_after": _now_ms() + 3000, "is_mainnet": False}


def _policy(directory: Path) -> SignerPolicy:
    return SignerPolicy(limits=RiskLimits(max_order_notional_usd=1_000.0), halt_switch=HaltSwitch(directory / "h.json"),
                        is_mainnet=False, asset_names={0: "BTC"}, reference_price={0: 100.0}.get)


def _daemon(directory: Path, **kwargs: Any) -> SignerDaemon:
    options: Dict[str, Any] = {"wallet": eth_account.Account.create(), "policy": _policy(directory),
                               "socket_path": directory / "s.sock", "journal": OrderJournal(directory / "j.jsonl")}
    options.update(kwargs)
    return SignerDaemon(**options)


def _signature_entries(journal: OrderJournal) -> List[Dict[str, Any]]:
    return [entry["payload"] for entry in journal.iter_entries() if entry["kind"] == "signature"]


def _connect(path: Path) -> socket.socket:
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.settimeout(5)
    conn.connect(str(path))
    return conn


# --------------------------------------------------------------------------- configuration


def test_socket_mode_parsing():
    assert parse_socket_mode("") == 0o600
    assert parse_socket_mode("0660") == 0o660
    with pytest.raises(SignerConfigError, match="not an octal mode"):
        parse_socket_mode("rw-")
    with pytest.raises(SignerConfigError):
        parse_socket_mode("0666")


def test_allowed_uid_parsing():
    assert parse_allowed_uids(" 1001; 1002,,") == {1001, 1002}
    assert parse_allowed_uids("") == set()
    with pytest.raises(SignerConfigError, match="not a uid"):
        parse_allowed_uids("trader")


def test_daemon_constructor_refuses_unsafe_socket_settings_and_clamps_limits(short_dir):
    with pytest.raises(SignerConfigError):
        _daemon(short_dir, socket_mode=0o666)
    with pytest.raises(SignerConfigError, match="SOCKET_GROUP"):
        _daemon(short_dir, socket_mode=0o660)
    daemon = _daemon(short_dir, max_connections=0, request_deadline_seconds=0, max_request_bytes=10)
    assert daemon.max_connections == 1
    assert daemon.request_deadline_seconds == 0.05
    assert daemon.max_request_bytes == 1024
    assert _daemon(short_dir, max_request_bytes=10**9).max_request_bytes == protocol.MAX_MESSAGE_BYTES
    assert os.getuid() in daemon.allowed_uids


def test_status_names_network_and_key_path(short_dir):
    daemon = _daemon(short_dir, key_path="/run/credentials/key")
    status = daemon.handle({"op": "status"}, peer_uid=None)
    assert status["ok"] is True and status["network"] == "testnet" and status["key_path"] == "/run/credentials/key"
    assert status["address"] == daemon.address and status["pid"] == os.getpid()


def test_unknown_op_refusal_is_journaled_with_a_sanitized_nonce(short_dir):
    daemon = _daemon(short_dir)
    response = daemon.handle({"op": "export_key", "nonce": True}, peer_uid=1234)
    assert response == {"ok": False, "code": "unknown_op", "error": "unknown op"}
    entry = _signature_entries(daemon._journal)[-1]
    assert entry["op"] == "export_key" and entry["nonce"] is None and entry["peer_uid"] == 1234
    assert entry["decision"]["code"] == "unknown_op"


def test_a_missing_required_journal_refuses_risk_increases_only(short_dir):
    daemon = _daemon(short_dir, journal=None, journal_required=True)
    assert daemon.handle(_request(_order_action(reduce_only=False)), peer_uid=None)["code"] == "journal_unavailable"
    assert daemon.handle(_request(_order_action(reduce_only=True)), peer_uid=None)["ok"] is True
    optional = _daemon(short_dir, journal=None, journal_required=False)
    assert optional.handle(_request(_order_action(reduce_only=False)), peer_uid=None)["ok"] is True


def test_a_signing_failure_is_refused_and_journaled(short_dir):
    class BrokenWallet:
        address = "0x" + "99" * 20

        def sign_message(self, *_a: Any, **_k: Any) -> Any:
            raise ValueError("hsm offline")

    daemon = _daemon(short_dir, wallet=BrokenWallet())
    response = daemon.handle(_request(_order_action(reduce_only=True)), peer_uid=None)
    assert response["ok"] is False and response["code"] == "sign_failed"
    assert "signature" not in response
    assert _signature_entries(daemon._journal)[-1]["decision"]["code"] == "sign_failed"


def test_a_policy_refusal_is_never_signed(short_dir):
    daemon = _daemon(short_dir)
    response = daemon.handle(_request({"type": "withdraw3", "destination": "0x" + "1" * 40, "amount": "1",
                                       "time": 1}), peer_uid=None)
    assert response["ok"] is False and response["code"] == "action_type_not_allowed" and "signature" not in response


# --------------------------------------------------------------------------- socket handling


def test_socket_path_that_is_not_a_socket_is_never_replaced(short_dir):
    path = short_dir / "s.sock"
    path.write_text("precious", encoding="utf-8")
    daemon = _daemon(short_dir)
    with pytest.raises(SignerConfigError, match="not a socket"):
        daemon.bind()
    assert path.read_text(encoding="utf-8") == "precious"


def test_a_stale_socket_is_replaced_and_removed_on_stop(short_dir):
    path = short_dir / "sub" / "s.sock"
    path.parent.mkdir()
    stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    stale.bind(str(path))
    stale.close()
    daemon = _daemon(short_dir, socket_path=path).start()
    try:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        conn = _connect(path)
        conn.sendall(protocol.encode({"op": "status"}))
        assert protocol.read_message(conn)["ok"] is True
        conn.close()
    finally:
        daemon.stop()
    assert not path.exists()
    daemon.stop()  # idempotent


def test_bind_refuses_an_unknown_group(short_dir):
    daemon = _daemon(short_dir, socket_mode=0o660, socket_group="no-such-group-xyz")
    with pytest.raises(SignerConfigError, match="does not exist"):
        daemon.bind()


def test_bind_with_a_group_sets_mode_0660(short_dir):
    group = grp.getgrgid(os.getgid()).gr_name
    daemon = _daemon(short_dir, socket_mode=0o660, socket_group=group)
    daemon.bind()
    try:
        info = daemon.socket_path.stat()
        assert stat.S_IMODE(info.st_mode) == 0o660 and info.st_gid == os.getgid()
    finally:
        daemon.stop()


def test_a_peer_outside_the_allowlist_is_refused_over_the_socket(short_dir, monkeypatch):
    daemon = _daemon(short_dir).start()
    try:
        monkeypatch.setattr(protocol, "peer_uid", lambda conn: os.getuid() + 4242)
        conn = _connect(daemon.socket_path)
        response = protocol.read_message(conn)
        conn.close()
    finally:
        daemon.stop()
    assert response == {"ok": False, "code": "peer_not_allowed", "error": "peer not allowed"}
    assert _signature_entries(daemon._journal)[-1]["peer_uid"] == os.getuid() + 4242


def test_a_slow_request_is_cut_off_at_the_deadline(short_dir):
    daemon = _daemon(short_dir, request_deadline_seconds=0.3).start()
    try:
        conn = _connect(daemon.socket_path)
        conn.sendall(b'{"op": "sta')  # never finishes the line
        started = time.monotonic()
        response = protocol.read_message(conn)
        conn.close()
    finally:
        daemon.stop()
    assert response["code"] == "bad_request" and "deadline" in response["error"]
    assert time.monotonic() - started < 3.0


def test_an_oversized_request_is_refused(short_dir):
    daemon = _daemon(short_dir, max_request_bytes=1024).start()
    try:
        conn = _connect(daemon.socket_path)
        conn.sendall(b"{" + b" " * 2048)
        response = protocol.read_message(conn)
        conn.close()
    finally:
        daemon.stop()
    assert response["code"] == "bad_request" and "too large" in response["error"]


def test_connections_beyond_the_limit_are_refused_at_once(short_dir):
    daemon = _daemon(short_dir, max_connections=1, request_deadline_seconds=3.0).start()
    try:
        holder = _connect(daemon.socket_path)  # holds the only slot, sends nothing
        deadline = time.monotonic() + 5
        while daemon._slots._value != 0 and time.monotonic() < deadline:  # type: ignore[attr-defined]
            time.sleep(0.01)
        assert daemon._slots._value == 0  # type: ignore[attr-defined]
        second = _connect(daemon.socket_path)
        response = protocol.read_message(second)
        second.close()
        holder.sendall(protocol.encode({"op": "status"}))
        assert protocol.read_message(holder)["ok"] is True
        holder.close()
    finally:
        daemon.stop()
    assert response["code"] == "busy" and "1 connections" in response["error"]
    assert any(entry["decision"]["code"] == "busy" for entry in _signature_entries(daemon._journal))


def test_serve_forever_needs_a_bound_socket(short_dir, monkeypatch):
    daemon = _daemon(short_dir)
    monkeypatch.setattr(daemon, "bind", lambda: None)
    with pytest.raises(SignerConfigError, match="not bound"):
        daemon.serve_forever()


def test_serve_forever_raises_accept_errors_unless_stopping(short_dir):
    class FailingServer:
        def accept(self) -> Any:
            raise OSError("bad fd")

        def close(self) -> None:
            pass

    daemon = _daemon(short_dir)
    daemon._server = FailingServer()  # type: ignore[assignment]
    with pytest.raises(OSError):
        daemon.serve_forever()


# --------------------------------------------------------------------------- build_from_env


def _key_file(directory: Path, wallet: Any) -> Path:
    path = directory / "key"
    path.write_text(wallet.key.hex(), encoding="utf-8")
    path.chmod(0o600)
    return path


def _signer_env(directory: Path, **extra: str) -> Dict[str, str]:
    wallet = eth_account.Account.create()
    env = {
        "HYPERLIQUID_NETWORK": "testnet",
        "MARKET_AGENT_ENVIRONMENT": "test",
        "HL_SECRET_KEY_FILE": str(_key_file(directory, wallet)),
        "HL_SIGNER_SOCKET": str(directory / "s.sock"),
        "TRADING_HALT_PATH": str(directory / "halt.json"),
        "ORDER_JOURNAL_PATH": str(directory / "signer.jsonl"),
        "HL_ACCOUNT_ADDRESS": "0x" + "56" * 20,
    }
    env.update(extra)
    return env


@pytest.fixture
def offline_mids(monkeypatch):
    monkeypatch.setattr(reference.InfoMids, "asset_names", lambda self: {0: "BTC"})


def test_build_from_env_reads_every_limit(short_dir, offline_mids):
    env = _signer_env(short_dir, HL_SIGNER_ALLOWED_UIDS="1001", HL_SIGNER_MAX_CONNECTIONS="3",
                      HL_SIGNER_REQUEST_DEADLINE_SECONDS="1.5", HL_SIGNER_MAX_REQUEST_BYTES="4096")
    daemon = build_from_env(env)
    assert daemon.max_connections == 3 and daemon.request_deadline_seconds == 1.5 and daemon.max_request_bytes == 4096
    assert 1001 in daemon.allowed_uids and daemon.socket_mode == 0o600
    assert daemon.key_path == str(Path(env["HL_SECRET_KEY_FILE"]).resolve())
    assert daemon.socket_path == Path(env["HL_SIGNER_SOCKET"])
    assert daemon._journal is not None and daemon._journal_required is False
    assert daemon.policy.is_mainnet is False


def test_build_from_env_survives_unreachable_asset_names(short_dir, monkeypatch):
    def offline(self: Any) -> Any:
        raise ConnectionError("no network")

    monkeypatch.setattr(reference.InfoMids, "asset_names", offline)
    # Fully offline: even a reachable price source must not let an unnamed asset through.
    monkeypatch.setattr(reference.ReferencePrices, "price", lambda self, asset: 100.0)
    daemon = build_from_env(_signer_env(short_dir, ORDER_JOURNAL_ENABLED="false"))
    assert daemon._journal is None
    # No asset names: a risk increase cannot be resolved and is refused,
    # with or without a symbol allowlist.
    reply = daemon.handle(_request(_order_action(reduce_only=False)), peer_uid=None)
    assert reply["ok"] is False and "not known to the signer" in str(reply)
    # Exits still sign without asset names.
    assert daemon.handle(_request(_order_action(reduce_only=True)), peer_uid=None)["ok"] is True


@pytest.mark.parametrize("name", ["HL_SIGNER_MAX_CONNECTIONS", "HL_SIGNER_REQUEST_DEADLINE_SECONDS",
                                  "HL_SIGNER_MAX_REQUEST_BYTES"])
def test_build_from_env_refuses_non_numeric_limits(short_dir, offline_mids, name):
    with pytest.raises(SignerConfigError, match=name):
        build_from_env(_signer_env(short_dir, **{name: "many"}))


def test_build_from_env_refusals(short_dir, offline_mids):
    with pytest.raises(RuntimeError, match="HYPERLIQUID_NETWORK"):
        build_from_env(_signer_env(short_dir, HYPERLIQUID_NETWORK=""))
    with pytest.raises(SignerConfigError, match="HL_SIGNER_ALLOWED_UIDS"):
        build_from_env(_signer_env(short_dir, MARKET_AGENT_ENVIRONMENT="production"))
    with pytest.raises(SignerConfigError, match="TRADER_LEASE_REDIS_URL"):
        build_from_env(_signer_env(short_dir, TRADER_REQUIRE_LEASE="true"))
    with pytest.raises(SignerConfigError, match="SOCKET_MODE"):
        build_from_env(_signer_env(short_dir, HL_SIGNER_SOCKET_MODE="0644"))
    env = _signer_env(short_dir)
    own = eth_account.Account.from_key(Path(env["HL_SECRET_KEY_FILE"]).read_text(encoding="utf-8"))
    with pytest.raises(RuntimeError, match="API wallet"):
        build_from_env({**env, "HL_ACCOUNT_ADDRESS": own.address})


def test_strict_signer_refuses_an_unusable_journal(short_dir, offline_mids):
    env = _signer_env(short_dir, MARKET_AGENT_ENVIRONMENT="production", HL_SIGNER_ALLOWED_UIDS="1001",
                      ORDER_JOURNAL_KEY_FILE="")
    with pytest.raises(SignerConfigError, match="journal unavailable"):
        build_from_env(env)


def test_absolute_path_helper():
    assert signer_daemon._absolute("") == ""
    assert signer_daemon._absolute("~/k") == str(Path("~/k").expanduser().resolve())


# --------------------------------------------------------------------------- CLI


def test_cli_check_prints_the_address_and_exits_zero(short_dir, offline_mids, monkeypatch, capsys):
    env = _signer_env(short_dir)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("HL_SECRET_KEY", raising=False)
    assert signer_cli.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("[signer] ok address=0x") and env["HL_SIGNER_SOCKET"] in out
    assert not Path(env["HL_SIGNER_SOCKET"]).exists()  # --check never binds


def test_cli_refuses_to_start_with_a_bad_configuration(monkeypatch, capsys):
    monkeypatch.setenv("HYPERLIQUID_NETWORK", "")
    assert signer_cli.main(["--check"]) == 2
    assert "refusing to start" in capsys.readouterr().err


def test_cli_serves_until_stopped(monkeypatch, capsys):
    calls: List[str] = []

    class FakeDaemon:
        address = "0xabc"
        socket_path = "/run/s.sock"

        def bind(self) -> None:
            calls.append("bind")

        def serve_forever(self) -> None:
            calls.append("serve")
            handlers[signal.SIGTERM](signal.SIGTERM, None)

        def stop(self) -> None:
            calls.append("stop")

    handlers: Dict[int, Any] = {}
    monkeypatch.setattr(signer_daemon, "build_from_env", lambda: FakeDaemon())
    monkeypatch.setattr(signer_cli.signal, "signal", lambda signum, handler: handlers.__setitem__(signum, handler))
    assert signer_cli.main([]) == 0
    assert set(handlers) == {signal.SIGTERM, signal.SIGINT}
    # SIGTERM stops the daemon, and stop runs again on the way out.
    assert calls == ["bind", "serve", "stop", "stop"]
    assert "serving address=0xabc" in capsys.readouterr().out


# --------------------------------------------------------------------------- reference prices


def test_reference_prices_cache_and_expire():
    clock = [0.0]
    fetches: List[int] = []

    def fetch() -> Dict[int, Any]:
        fetches.append(1)
        return {0: "100.5", 1: "nan", 2: -3, 3: "junk", 4: None, 5: float("inf")}

    prices = ReferencePrices(fetch, max_age_seconds=2.0, monotonic=lambda: clock[0])
    assert prices.price(0) == 100.5
    # Non-finite, negative and unparseable prices are never used.
    assert [prices.price(asset) for asset in (1, 2, 3, 4, 5)] == [None] * 5
    assert len(fetches) == 1
    clock[0] = 2.5
    assert prices.price(0) == 100.5 and len(fetches) == 2


def test_reference_prices_fail_closed_when_the_fetch_fails():
    clock = [0.0]
    answers: List[Any] = [{0: 100.0}, ConnectionError("down")]

    def fetch() -> Any:
        answer = answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    prices = ReferencePrices(fetch, max_age_seconds=1.0, monotonic=lambda: clock[0])
    assert prices.price(0) == 100.0
    clock[0] = 5.0
    # The stale price is dropped, never served.
    assert prices.price(0) is None


class _Info:
    def __init__(self, base_url: str, skip_ws: bool, *, perp_dexs: Any = None, timeout: float = 0.0) -> None:
        self.args = (base_url, skip_ws, perp_dexs, timeout)
        self.coin_to_asset = {"BTC": 0, "ETH": 1, "xyz:FOO": 110000}
        self.name_to_coin = {"BTC": "BTC", "ETH": "ETH", "xyz:FOO": "xyz:FOO"}

    def all_mids(self, dex: str = "") -> Dict[str, str]:
        if dex == "xyz":
            return {"xyz:FOO": "2.5", "xyz:BAR": "1"}
        return {"BTC": "100000", "ETH": "junk", "DOGE": "0.1"}


def test_info_mids_map_names_to_asset_ids(monkeypatch):
    import hyperliquid.info

    built: List[_Info] = []

    def make(*args: Any, **kwargs: Any) -> _Info:
        built.append(_Info(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(hyperliquid.info, "Info", make)
    mids = InfoMids("https://example.invalid", ["xyz", ""], timeout=1.5)
    assert mids.dexes == ["", "xyz"]
    assert mids() == {0: 100000.0, 110000: 2.5}
    assert mids.asset_names() == {0: "BTC", 1: "ETH", 110000: "xyz:FOO"}
    assert len(built) == 1 and built[0].args == ("https://example.invalid", True, ["", "xyz"], 1.5)
    single = InfoMids("https://example.invalid", [])
    single.info()
    assert built[-1].args[2] is None


def test_concurrent_reference_reads_fetch_once():
    gate = threading.Event()
    fetches: List[int] = []

    def fetch() -> Dict[int, float]:
        fetches.append(1)
        gate.wait(1.0)
        return {0: 1.0}

    prices = ReferencePrices(fetch, max_age_seconds=60.0)
    results: List[Any] = []
    threads = [threading.Thread(target=lambda: results.append(prices.price(0))) for _ in range(4)]
    for thread in threads:
        thread.start()
    gate.set()
    for thread in threads:
        thread.join(2.0)
    assert results == [1.0] * 4 and len(fetches) == 1
