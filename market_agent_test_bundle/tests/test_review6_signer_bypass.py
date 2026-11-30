"""Review 6 (SAFE-03) regressions: the separate signer's caps, expiry, fencing and socket bounds.

H1: caps were per order, not per action, and sells understated notional.
H2: signatures were not time-bound and the signer never checked the fencing token.
Low: unbounded connection threads, dead man's switch removal while halted,
refusals outside the policy were not journaled.
"""

from __future__ import annotations

import shutil
import socket
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

import eth_account
import pytest
from hyperliquid.utils.constants import TESTNET_API_URL
from hyperliquid.utils.signing import recover_agent_or_user_from_l1_action

from market_agent.execution import lease
from market_agent.execution.order_journal import OrderJournal
from market_agent.execution.risk_guard import HaltSwitch, RiskLimits
from market_agent.execution.signer import protocol
from market_agent.execution.signer.client import RemoteSigner, RemoteSignerError, gateway_exchange_class
from market_agent.execution.signer.daemon import SignerDaemon
from market_agent.execution.signer.fencing import FenceConfigError, LeaseFenceCheck
from market_agent.execution.signer.policy import SignerPolicy
from market_agent.execution.signer.reference import ReferencePrices

ACCOUNT = "0x" + "ab" * 20
BTC_MID = 100_000.0


def _now_ms() -> int:
    return int(time.time() * 1000)


def _exp(seconds: float = 3.0) -> int:
    return _now_ms() + int(seconds * 1000)


def _o(price: str, size: str, *, buy: bool = True, r: bool = False, tif: str = "Gtc") -> Dict[str, Any]:
    return {"a": 0, "b": buy, "p": price, "s": size, "r": r, "t": {"limit": {"tif": tif}}}


def _trigger(price: str, size: str, tpsl: str, *, buy: bool = False) -> Dict[str, Any]:
    return {"a": 0, "b": buy, "p": price, "s": size, "r": True,
            "t": {"trigger": {"isMarket": True, "triggerPx": price, "tpsl": tpsl}}}


class FakeRedis:
    def __init__(self, data: Optional[Dict[str, str]] = None, *, broken: bool = False) -> None:
        self.data = dict(data or {})
        self.broken = broken

    def get(self, key: str) -> Optional[str]:
        if self.broken:
            raise ConnectionError("redis down")
        return self.data.get(key)


def _lease_redis(token: int, *, holder: Optional[str] = "host-a:1") -> FakeRedis:
    key = lease.lease_key(ACCOUNT, "testnet")
    data = {f"{key}:fence": str(token)}
    if holder is not None:
        data[key] = holder
    return FakeRedis(data)


@pytest.fixture
def short_dir() -> Iterator[Path]:
    directory = Path(tempfile.mkdtemp(prefix="r6"))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _policy(directory: Path, *, reference: Optional[Dict[int, float]] = None, lease_check: Any = None,
            per_minute: int = 1, multiplier: int = 1, **kwargs: Any) -> SignerPolicy:
    prices = {0: BTC_MID} if reference is None else reference
    return SignerPolicy(
        limits=RiskLimits(max_leverage=5, max_order_notional_usd=1000.0, max_position_notional_usd=2000.0,
                          max_risk_orders_per_minute=per_minute, symbol_allowlist=frozenset({"BTC"})),
        halt_switch=HaltSwitch(directory / "h.json"), is_mainnet=False, asset_names={0: "BTC"},
        rate_multiplier=multiplier, reference_price=prices.get, lease_check=lease_check, **kwargs)


def _check(policy: SignerPolicy, action: Dict[str, Any], *, expires_after: Any = "default",
           token: Any = None) -> Any:
    return policy.check(action, vault_address=None, nonce=_now_ms(),
                        expires_after=_exp() if expires_after == "default" else expires_after,
                        is_mainnet=False, fencing_token=token)


# ---------------------------------------------------------------------- H1: caps per action, reference notional


def test_one_action_with_fifty_in_cap_orders_is_refused(short_dir):
    policy = _policy(short_dir, per_minute=100)
    action = {"type": "order", "orders": [_o("100000", "0.0099") for _ in range(50)], "grouping": "na"}
    decision = _check(policy, action)
    assert not decision.allowed and decision.code == "multiple_risk_orders"
    # Same for a batch modify that turns several resting orders into risk increases.
    modify = {"type": "batchModify", "modifies": [{"oid": i, "order": _o("100000", "0.0099")} for i in range(2)]}
    assert _check(policy, modify).code == "multiple_risk_orders"


def test_entry_with_reduce_only_tpsl_legs_is_still_signed(short_dir):
    policy = _policy(short_dir, per_minute=3)
    action = {"type": "order", "grouping": "normalTpsl",
              "orders": [_o("100000", "0.009"), _trigger("110000", "0.009", "tp"), _trigger("95000", "0.009", "sl")]}
    decision = _check(policy, action)
    assert decision.allowed, decision.message
    # Notional counts the one risk order only, at max(limit, reference).
    assert decision.risk_notional == pytest.approx(900.0)


def test_rate_backstop_counts_every_order_in_the_action(short_dir):
    policy = _policy(short_dir, per_minute=1, multiplier=3)
    grouped = {"type": "order", "grouping": "normalTpsl",
               "orders": [_o("100000", "0.001"), _trigger("110000", "0.001", "tp"), _trigger("95000", "0.001", "sl")]}
    assert _check(policy, grouped).allowed
    single = {"type": "order", "grouping": "na", "orders": [_o("100000", "0.001")]}
    assert _check(policy, single).code == "signature_rate_limit"


def test_sell_priced_far_below_the_market_is_capped_at_the_reference(short_dir):
    policy = _policy(short_dir)
    # 0.05 BTC at a limit of 19,999 looks like 1,000 USD but fills at ~5,000 USD.
    action = {"type": "order", "orders": [_o("19999", "0.05", buy=False)], "grouping": "na"}
    decision = _check(policy, action)
    assert not decision.allowed and decision.code == "order_notional_limit"
    assert decision.risk_notional == pytest.approx(5000.0)


def test_buy_notional_uses_the_higher_of_limit_and_reference(short_dir):
    policy = _policy(short_dir, per_minute=100)
    below = {"type": "order", "orders": [_o("50000", "0.009")], "grouping": "na"}  # rests or fills at <= 50k
    assert _check(policy, below).risk_notional == pytest.approx(900.0)  # counted at the 100k reference
    above = {"type": "order", "orders": [_o("150000", "0.009")], "grouping": "na"}
    decision = _check(policy, above)
    assert decision.code == "order_notional_limit" and decision.risk_notional == pytest.approx(1350.0)


def test_missing_reference_price_refuses_risk_increases_only(short_dir):
    policy = _policy(short_dir, reference={})
    assert _check(policy, {"type": "order", "orders": [_o("100000", "0.001")], "grouping": "na"}).code == \
        "reference_price_unavailable"
    assert _check(policy, {"type": "order", "orders": [_o("100000", "0.001", r=True)], "grouping": "na"}).allowed
    stop = {"type": "order", "grouping": "na", "orders": [_trigger("95000", "0.001", "sl")]}
    assert _check(policy, stop).allowed
    assert _check(policy, {"type": "cancel", "cancels": [{"a": 0, "o": 1}]}).allowed

    def raising(_asset: int) -> float:
        raise TimeoutError

    policy.reference_price = raising
    assert _check(policy, {"type": "order", "orders": [_o("100000", "0.001")], "grouping": "na"}).code == \
        "reference_price_unavailable"


def test_reference_prices_are_cached_briefly_and_never_served_stale():
    now = [0.0]
    calls = []

    def fetch() -> Dict[int, float]:
        calls.append(now[0])
        if len(calls) == 3:
            raise ConnectionError("info down")
        return {0: 100.0 + len(calls)}

    prices = ReferencePrices(fetch, max_age_seconds=2.0, monotonic=lambda: now[0])
    assert prices.price(0) == 101.0
    now[0] = 1.0
    assert prices.price(0) == 101.0 and len(calls) == 1
    now[0] = 3.5
    assert prices.price(0) == 102.0
    now[0] = 6.0
    assert prices.price(0) is None  # the fetch failed: no stale fallback
    now[0] = 6.1
    assert prices.price(0) == 104.0


# ---------------------------------------------------------------------- H2: expiry and fencing


def test_expiry_is_required_and_bounded(short_dir):
    policy = _policy(short_dir, per_minute=100)
    entry = {"type": "order", "orders": [_o("100000", "0.001")], "grouping": "na"}
    exit_order = {"type": "order", "orders": [_o("100000", "0.001", r=True)], "grouping": "na"}
    assert _check(policy, entry, expires_after=None).code == "expiry_required"
    assert _check(policy, exit_order, expires_after=None).code == "expiry_required"
    assert _check(policy, entry, expires_after=_exp(4)).allowed
    assert _check(policy, entry, expires_after=_exp(6)).code == "expiry_out_of_window"
    assert _check(policy, entry, expires_after=_now_ms() - 1000).code == "expiry_out_of_window"
    # Exits, stops and cancels may use the longer window, but still need one.
    assert _check(policy, exit_order, expires_after=_exp(50)).allowed
    assert _check(policy, exit_order, expires_after=_exp(70)).code == "expiry_out_of_window"
    assert _check(policy, entry, expires_after=True).code == "malformed"


def test_validity_windows_come_from_the_environment(short_dir):
    env = {"HYPERLIQUID_NETWORK": "testnet", "HL_SIGNER_MAX_VALIDITY_SECONDS": "2",
           "HL_SIGNER_EXIT_VALIDITY_SECONDS": "30", "TRADING_HALT_PATH": str(short_dir / "h.json")}
    policy = SignerPolicy.from_env(env)
    assert policy.max_validity_ms == 2000 and policy.exit_validity_ms == 30_000
    with pytest.raises(RuntimeError):
        SignerPolicy.from_env({**env, "HL_SIGNER_MAX_VALIDITY_SECONDS": "3600"})


def test_fencing_token_is_checked_against_the_lease(short_dir):
    entry = {"type": "order", "orders": [_o("100000", "0.001")], "grouping": "na"}
    exit_order = {"type": "order", "orders": [_o("100000", "0.001", r=True)], "grouping": "na"}
    check = LeaseFenceCheck(_lease_redis(7), account_address=ACCOUNT, network="testnet")
    policy = _policy(short_dir, per_minute=100, lease_check=check)
    assert _check(policy, entry, token=7).allowed
    assert _check(policy, entry, token=None).code == "fencing_token_missing"
    assert _check(policy, exit_order, token=None).allowed
    # A newer holder took over: the old token is refused for exits too.
    assert _check(policy, entry, token=6).code == "lease_stale"
    assert _check(policy, exit_order, token=6).code == "lease_stale"
    assert _check(policy, entry, token="7").code == "malformed"
    # Lease expired (key gone, fence unchanged): no new exposure, exits still sign.
    policy.lease_check = LeaseFenceCheck(_lease_redis(7, holder=None), account_address=ACCOUNT, network="testnet")
    assert _check(policy, entry, token=7).code == "lease_not_held"
    assert _check(policy, exit_order, token=7).allowed
    # Redis unreachable: risk increases refused, exits not.
    policy.lease_check = LeaseFenceCheck(FakeRedis(broken=True), account_address=ACCOUNT, network="testnet")
    assert _check(policy, entry, token=7).code == "lease_unreadable"
    assert _check(policy, exit_order, token=7).allowed
    assert _check(policy, {"type": "cancel", "cancels": [{"a": 0, "o": 1}]}, token=7).allowed


def test_lease_check_configuration_uses_the_traders_key():
    assert LeaseFenceCheck.from_env({}) is None
    with pytest.raises(FenceConfigError):
        LeaseFenceCheck.from_env({"TRADER_LEASE_BACKEND": "redis"})
    with pytest.raises(FenceConfigError):
        LeaseFenceCheck.from_env({"TRADER_REQUIRE_LEASE": "true"})
    with pytest.raises(FenceConfigError):
        LeaseFenceCheck.from_env({"TRADER_LEASE_REDIS_URL": "redis://127.0.0.1:1/0"})
    check = LeaseFenceCheck.from_env({"TRADER_LEASE_REDIS_URL": "redis://127.0.0.1:1/0", "HL_ACCOUNT_ADDRESS": ACCOUNT,
                                      "HYPERLIQUID_NETWORK": "testnet"})
    assert check is not None
    assert check.key == lease.lease_key(ACCOUNT, "testnet") and check.fence_key == f"{check.key}:fence"
    # Nothing listens there: unreadable, so a risk increase is refused and an exit is not.
    assert check.refusal(1, risk_increasing=True).code == "lease_unreadable"  # type: ignore[union-attr]
    assert check.refusal(1, risk_increasing=False) is None


# ---------------------------------------------------------------------- dead man's switch


def test_dead_mans_switch_removal_is_refused_while_halted_and_in_strict_mode(short_dir):
    policy = _policy(short_dir)
    remove = {"type": "scheduleCancel"}
    arm = {"type": "scheduleCancel", "time": _now_ms() + 60_000}
    assert _check(policy, remove).allowed
    policy.halt_switch.halt("test", actor="test")
    assert _check(policy, remove).code == "deadman_removal_halted"
    assert _check(policy, arm).allowed
    policy.halt_switch.resume()
    policy.strict = True
    assert _check(policy, remove).code == "deadman_removal_not_allowed"
    policy.allow_dead_mans_switch_removal = True
    assert _check(policy, remove).allowed


# ---------------------------------------------------------------------- daemon: end to end and socket bounds


@pytest.fixture
def daemon(short_dir: Path) -> Iterator[Dict[str, Any]]:
    wallet = eth_account.Account.create()
    journal = OrderJournal(short_dir / "j.jsonl")
    check = LeaseFenceCheck(_lease_redis(7), account_address=ACCOUNT, network="testnet")
    policy = _policy(short_dir, per_minute=100, lease_check=check)
    instance = SignerDaemon(wallet=wallet, policy=policy, socket_path=short_dir / "s.sock", journal=journal,
                            journal_required=True, max_connections=1, request_deadline_seconds=0.5,
                            max_request_bytes=1024)
    instance.start()
    try:
        yield {"wallet": wallet, "daemon": instance, "journal": journal,
               "client": RemoteSigner(short_dir / "s.sock", timeout=5.0)}
    finally:
        instance.stop()
        lease.install_lease(None)


def _connect(path: Path) -> socket.socket:
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.settimeout(5)
    conn.connect(str(path))
    return conn


def _codes(journal: OrderJournal) -> list:
    return [entry["payload"]["decision"]["code"] for entry in journal.iter_entries()]


def test_gateway_posts_the_signed_expiry_and_sends_the_fencing_token(daemon, monkeypatch):
    class _Held:
        token = 7

    lease.install_lease(_Held())  # type: ignore[arg-type]
    exchange = gateway_exchange_class()(
        daemon["client"], TESTNET_API_URL, meta={"universe": [{"name": "BTC", "szDecimals": 5}]},
        spot_meta={"universe": [], "tokens": []}, account_address=ACCOUNT)
    posted: list = []
    monkeypatch.setattr(exchange, "post", lambda path, payload: posted.append(payload) or {"status": "ok"})
    exchange.order("BTC", True, 0.005, 100000.0, {"limit": {"tif": "Gtc"}})
    payload = posted[0]
    assert exchange.expires_after is None  # the client's own setting is untouched
    assert 0 < payload["expiresAfter"] - payload["nonce"] <= 6_000
    recovered = recover_agent_or_user_from_l1_action(payload["action"], payload["signature"], None,
                                                     payload["nonce"], payload["expiresAfter"], False)
    assert recovered.lower() == daemon["wallet"].address.lower()
    entry = list(daemon["journal"].iter_entries())[-1]["payload"]
    assert entry["fencing_token"] == 7 and entry["expires_after"] == payload["expiresAfter"]
    # An exit gets the longer window.
    exchange.order("BTC", False, 0.005, 100000.0, {"limit": {"tif": "Gtc"}}, reduce_only=True)
    assert posted[1]["expiresAfter"] - posted[1]["nonce"] > 30_000
    # A stale token is refused before anything is posted.
    _Held.token = 6
    with pytest.raises(RemoteSignerError, match="lease_stale"):
        exchange.order("BTC", True, 0.005, 100000.0, {"limit": {"tif": "Gtc"}})
    assert len(posted) == 2


def test_extra_connections_are_refused_at_once_and_journaled(daemon):
    holder = _connect(daemon["daemon"].socket_path)  # holds the only slot, sends nothing
    try:
        time.sleep(0.05)
        started = time.monotonic()
        extra = _connect(daemon["daemon"].socket_path)
        response = protocol.read_message(extra)
        extra.close()
        assert response["code"] == "busy" and time.monotonic() - started < 0.4
        # The held connection hits the whole-request deadline and frees the slot.
        assert protocol.read_message(holder)["code"] == "bad_request"
    finally:
        holder.close()
    time.sleep(0.05)
    assert daemon["client"].status()["ok"] is True
    assert {"busy", "bad_request"} <= set(_codes(daemon["journal"]))


def test_slow_drip_request_hits_the_total_deadline(daemon):
    conn = _connect(daemon["daemon"].socket_path)
    started = time.monotonic()
    try:
        for _ in range(20):
            conn.sendall(b" ")
            time.sleep(0.05)
            if time.monotonic() - started > 0.7:
                break
        response = protocol.read_message(conn)
    except OSError:
        response = {"code": "closed"}
    finally:
        conn.close()
    assert response.get("code") in {"bad_request", "closed"}
    assert time.monotonic() - started < 2.0


def test_oversized_request_is_refused(daemon):
    conn = _connect(daemon["daemon"].socket_path)
    try:
        conn.sendall(b"{" + b" " * 2048)
        response = protocol.read_message(conn)
    finally:
        conn.close()
    assert response["code"] == "bad_request" and "too large" in response["error"]


def test_refusals_outside_the_policy_are_journaled(daemon):
    response = daemon["daemon"].handle({"op": "export_key"}, peer_uid=None)
    assert response["code"] == "unknown_op"
    with pytest.raises(RemoteSignerError, match="expiry_required"):
        daemon["client"].sign_l1_action({"type": "cancel", "cancels": [{"a": 0, "o": 1}]}, None, _now_ms(), None, False)
    entries = [entry["payload"] for entry in daemon["journal"].iter_entries()]
    assert [entry["decision"]["code"] for entry in entries] == ["unknown_op", "expiry_required"]
    assert all(entry["decision"]["message"] for entry in entries)
    assert daemon["journal"].verify().ok
