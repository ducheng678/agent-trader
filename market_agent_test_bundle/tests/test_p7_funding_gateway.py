"""Phase 7: the funding bot's hedge orders go through the execution gateway (blueprint 3.1 #2).

Each hedge order passes the pre-trade guard with policy limits, the local and
the Redis-shared halt, and is journaled (per account); hedge closes are
reduce-only and are never blocked by the guard or a halt.
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from funding_fee_avoidance.config import StrategyConfig
from funding_fee_avoidance.executor import HyperliquidHedgeExecutor
from funding_fee_avoidance.state_machine import stable_cloid
from market_agent.execution.gateway.exchange_lanes import LaneLimitedExchange
from market_agent.execution.gateway.funding import account_scoped_path
from market_agent.execution.order_journal import OrderJournal, load_hmac_key
from market_agent.execution.risk_guard import HaltSwitch, SharedSafetyState

PRIMARY = "0x1111111111111111111111111111111111111111"
HEDGE = "0x2222222222222222222222222222222222222222"
SIGNER = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
DEADLINE = datetime(2099, 1, 1, tzinfo=timezone.utc)
SYMBOL = "xyz:SKHX"


class Reader:
    account_address = PRIMARY
    base = "https://example.test"

    def __init__(self, equity: str = "1000", mark: str = "100") -> None:
        self.equity = equity
        self.mark = mark
        self.order_status: Any = {"status": "unknownOid"}
        self.info: List[Dict[str, Any]] = []

    def post_info(self, payload: Dict[str, Any]) -> Any:
        self.info.append(dict(payload))
        if payload["type"] == "clearinghouseState":
            assert payload["user"] == HEDGE
            return {"marginSummary": {"accountValue": self.equity}, "assetPositions": []}
        if payload["type"] == "metaAndAssetCtxs":
            return [{"universe": [{"name": SYMBOL}]}, [{"markPx": self.mark}]]
        if payload["type"] == "orderStatus":
            assert payload["user"] == HEDGE, "lost-response lookup must query the hedge account"
            if isinstance(self.order_status, Exception):
                raise self.order_status
            return self.order_status
        raise AssertionError(payload)


class Wallet:
    address = SIGNER


class FakeExchange:
    def __init__(self, order_error: Optional[Exception] = None) -> None:
        self.calls: List[tuple] = []
        self.order_error = order_error

    def set_expires_after(self, value: int) -> None:
        self.calls.append(("expires", value))

    def update_leverage(self, leverage: int, symbol: str, is_cross: bool = True) -> Dict[str, Any]:
        self.calls.append(("leverage", leverage, symbol, is_cross))
        return {"status": "ok"}

    def _slippage_price(self, symbol: str, is_buy: bool, slippage: float, price: Any) -> float:
        return 100.0

    def order(self, symbol, is_buy, size, limit_price, order_type, reduce_only=False, cloid=None):
        self.calls.append(("order", symbol, is_buy, size, reduce_only, str(cloid)))
        if self.order_error is not None:
            raise self.order_error
        return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": str(size)}}]}}}

    def orders(self) -> List[tuple]:
        return [call for call in self.calls if call[0] == "order"]


class FakeRedis:
    def __init__(self) -> None:
        self.data: Dict[str, str] = {}
        self.fail = False

    def get(self, key: str) -> Optional[str]:
        if self.fail:
            raise ConnectionError("redis down")
        return self.data.get(key)

    def set(self, key: str, value: str, nx: bool = False, **_: Any) -> bool:
        if nx and key in self.data:
            return False
        self.data[key] = value
        return True

    def delete(self, key: str) -> None:
        self.data.pop(key, None)


def config(kind: str = "subaccount") -> StrategyConfig:
    return StrategyConfig(
        symbols=(SYMBOL,),
        primary_account_address=PRIMARY,
        hedge_account_address=HEDGE,
        hedge_account_kind=kind,
        hip3_extra_fee_rate_known=True,
        execution_enabled=True,
    )


def make(fake: FakeExchange, *, reader: Optional[Reader] = None, redis: Any = None, cfg: Optional[StrategyConfig] = None,
         **env_extra: str) -> HyperliquidHedgeExecutor:
    return HyperliquidHedgeExecutor(
        cfg or config(),
        reader or Reader(),
        exchange_factory=lambda *args, **kwargs: fake,
        wallet_factory=lambda secret: Wallet(),
        env={**os.environ, "FUNDING_HEDGE_SECRET_KEY": "secret", **env_extra},
        shared_halt_client=redis,
    )


def hedge_journal() -> OrderJournal:
    return OrderJournal(account_scoped_path(os.environ["ORDER_JOURNAL_PATH"], HEDGE),
                        hmac_key=load_hmac_key(os.environ["ORDER_JOURNAL_KEY_FILE"]))


def shared_halt(redis: FakeRedis, account: str, tmp_path: Path) -> None:
    """What a halt on the trader's host leaves in the lease's Redis."""
    store = SharedSafetyState(redis, account_address=account, network="mainnet",
                              halt_path=tmp_path / "other-host-halt.json", state_path=tmp_path / "other-state.json")
    redis.set(store.halt_key, json.dumps({"reason": "operator halt on the trader host", "actor": "operator"}))


def open_hedge(executor: HyperliquidHedgeExecutor, phase: str = "open:1") -> Any:
    return executor.open_hedge(SYMBOL, Decimal("-2"), stable_cloid("cycle", phase), submit_deadline=DEADLINE)


def close_hedge(executor: HyperliquidHedgeExecutor, phase: str = "close:1") -> Any:
    return executor.close_hedge(SYMBOL, Decimal("-2"), Decimal("2"), stable_cloid("cycle", phase))


# --------------------------------------------------------------------------- shared halt


def test_a_halt_set_in_redis_blocks_a_hedge_open_but_not_a_close(tmp_path):
    redis = FakeRedis()
    shared_halt(redis, PRIMARY, tmp_path)
    fake = FakeExchange()
    executor = make(fake, redis=redis)

    result = open_hedge(executor)

    assert result.accepted is False
    assert "operator halt on the trader host" in result.error
    assert fake.orders() == [], "no hedge open while the shared halt stands"
    closed = close_hedge(executor)
    assert closed.accepted is True
    assert fake.orders()[-1][4] is True, "the close is reduce-only and goes out during the halt"


def test_a_shared_halt_of_the_hedge_account_also_blocks_opens(tmp_path):
    redis = FakeRedis()
    shared_halt(redis, HEDGE, tmp_path)
    fake = FakeExchange()
    assert open_hedge(make(fake, redis=redis)).accepted is False
    assert fake.orders() == []


def test_unreadable_shared_halt_fails_closed_for_opens_only(tmp_path):
    redis = FakeRedis()
    redis.fail = True
    fake = FakeExchange()
    executor = make(fake, redis=redis)
    result = open_hedge(executor)
    assert result.accepted is False
    assert "shared halt unreadable" in result.error
    assert close_hedge(executor).accepted is True


def test_no_shared_halt_lets_the_open_through(tmp_path):
    fake = FakeExchange()
    result = open_hedge(make(fake, redis=FakeRedis()))
    assert result.accepted is True
    assert fake.orders()[0][4] is False


def test_the_traders_local_halt_blocks_opens():
    HaltSwitch(os.environ["TRADING_HALT_PATH"]).halt("drill")
    fake = FakeExchange()
    result = open_hedge(make(fake))
    assert result.accepted is False and "halted" in result.error.lower()
    assert fake.calls == []


# --------------------------------------------------------------------------- journal


def test_every_hedge_order_is_journaled_in_the_hedge_accounts_journal():
    fake = FakeExchange()
    executor = make(fake)
    open_cloid = stable_cloid("cycle", "open:1")
    close_cloid = stable_cloid("cycle", "close:1")
    assert open_hedge(executor).accepted is True
    assert close_hedge(executor).accepted is True

    journal = hedge_journal()
    assert journal.verify().ok
    entries = list(journal.iter_entries())
    phases = [(entry["kind"], entry["payload"].get("phase")) for entry in entries]
    assert ("order", "requested") in phases and ("order", "submitting") in phases and ("order", "completed") in phases
    assert ("close", "requested") in phases and ("close", "submitting") in phases and ("close", "completed") in phases
    assert any(entry["kind"] == "risk_decision" for entry in entries)
    submitted = [entry["client_order_id"] for entry in entries if entry["payload"].get("phase") == "submitting"]
    assert submitted == [open_cloid, close_cloid], "the bot's own client order ids are journaled before sending"
    sent = [call[5] for call in fake.orders()]
    assert sent == [open_cloid, close_cloid]
    assert all(entry["trace_id"] for entry in entries), "every hedge order carries a trace id"
    # The trader's journal is untouched: per-account journals.
    assert not Path(os.environ["ORDER_JOURNAL_PATH"]).exists()


def test_guard_rejections_are_journaled_too():
    HaltSwitch(os.environ["TRADING_HALT_PATH"]).halt("drill")
    open_hedge(make(FakeExchange()))
    entries = list(hedge_journal().iter_entries())
    decisions = [entry["payload"]["decision"] for entry in entries if entry["kind"] == "risk_decision"]
    assert decisions and decisions[0]["allowed"] is False and decisions[0]["code"] == "trading_halted"
    completed = [entry for entry in entries if entry["payload"].get("phase") == "completed"]
    assert completed and completed[0]["payload"]["outcome"]["sent"] is False


# --------------------------------------------------------------------------- policy limits


def _policy(monkeypatch, **overrides: Any) -> None:
    from market_agent.security import policy as security_policy

    real = security_policy.risk_settings

    def risk_settings(env=None, **kwargs):
        _, values = real({key: value for key, value in (env or os.environ).items() if not key.startswith("RISK_")
                          or key == "RISK_GUARD_STATE_PATH"})
        values = {**values, **overrides}
        return SimpleNamespace(preset="p7-test", hash="sha256:p7"), values

    monkeypatch.setattr(security_policy, "risk_settings", risk_settings)


def test_limits_come_from_the_security_policy(monkeypatch):
    _policy(monkeypatch, max_order_notional_usd=50.0)
    fake = FakeExchange()
    result = open_hedge(make(fake))  # 2 x ~100 mark = ~200 USD notional
    assert result.accepted is False
    assert "exceeds cap 50.00" in result.error
    assert fake.calls == []
    decision = [entry["payload"] for entry in hedge_journal().iter_entries() if entry["kind"] == "risk_decision"][0]
    assert decision["policy_preset"] == "p7-test" and decision["policy_hash"] == "sha256:p7"
    assert decision["decision"]["code"] == "order_notional_limit"


def test_policy_symbol_allowlist_and_leverage_apply_to_hedges(monkeypatch):
    _policy(monkeypatch, symbol_allowlist=["BTC"])
    fake = FakeExchange()
    result = open_hedge(make(fake))
    assert result.accepted is False and "allowlist" in result.error


def test_policy_leverage_cap_refuses_a_hedge_needing_more(monkeypatch):
    _policy(monkeypatch, max_leverage=2)
    fake = FakeExchange()
    result = open_hedge(make(fake, cfg=replace(config(), assumed_hedge_leverage=Decimal("3"))))
    assert result.accepted is False and "exceeds cap 2" in result.error
    assert fake.calls == []


def test_strict_planned_loss_limit_lets_a_hedge_open_through_as_a_hedge_leg(monkeypatch):
    """SAFE-01: strict mode refuses a stopless risk increase unless it is a hedge leg; hedge opens are one."""
    from market_agent.execution.risk_guard import PreTradeGuard

    _policy(monkeypatch, max_planned_loss_to_equity=0.01)
    monkeypatch.setattr(PreTradeGuard, "_strict", lambda self: True)
    fake = FakeExchange()
    executor = make(fake)
    result = open_hedge(executor)
    assert result.accepted is True, result.error
    decision = [entry["payload"] for entry in hedge_journal().iter_entries() if entry["kind"] == "risk_decision"][0]
    checks = {check["name"]: check for check in decision["decision"]["limits_checked"]}
    assert checks["stop_known"]["limit"] == "hedge leg" and checks["stop_known"]["passed"] is True
    assert close_hedge(executor).accepted is True


def test_strict_planned_loss_limit_refuses_an_open_not_marked_as_a_hedge(monkeypatch):
    from market_agent.execution.risk_guard import PreTradeGuard

    _policy(monkeypatch, max_planned_loss_to_equity=0.01)
    monkeypatch.setattr(PreTradeGuard, "_strict", lambda self: True)
    fake = FakeExchange()
    gateway = make(fake).gateway
    result = gateway._open_hedge(symbol=SYMBOL, signed_size=Decimal("-2"), cloid=stable_cloid("cycle", "open:1"),
                                 leverage=1, deadline_ms=int(DEADLINE.timestamp() * 1000))
    assert result["accepted"] is False and result["risk_guard"]["code"] == "stop_required"
    assert fake.orders() == []


def test_a_policy_that_does_not_load_blocks_opens_not_closes(monkeypatch):
    from market_agent.security import policy as security_policy

    def broken(*_args, **_kwargs):
        raise security_policy.PolicyError("no released policy")

    monkeypatch.setattr(security_policy, "risk_settings", broken)
    fake = FakeExchange()
    executor = make(fake)
    result = open_hedge(executor)
    assert result.accepted is False and "policy unavailable" in result.error
    assert close_hedge(executor).accepted is True


def test_unknown_hedge_equity_fails_closed():
    fake = FakeExchange()
    result = open_hedge(make(fake, reader=Reader(equity="0")))
    assert result.accepted is False and "equity" in result.error.lower()
    assert fake.calls == []


# --------------------------------------------------------------------------- per-account state


def test_hedge_guard_state_and_halt_are_per_account(monkeypatch):
    _policy(monkeypatch, max_drawdown_ratio=0.10, daily_loss_limit_ratio=0.0)
    reader = Reader(equity="1000")
    fake = FakeExchange()
    executor = make(fake, reader=reader)
    assert open_hedge(executor).accepted is True
    hedge_state = Path(account_scoped_path(os.environ["RISK_GUARD_STATE_PATH"], HEDGE))
    # Equity is summed over the hedge account's clearinghouses (default dex and xyz).
    assert json.loads(hedge_state.read_text())["peak_equity_usd"] == 2000.0
    assert not Path(os.environ["RISK_GUARD_STATE_PATH"]).exists(), "the trader's guard state is untouched"

    reader.equity = "800"  # a 20% drawdown on the hedge account trips its guard
    result = open_hedge(executor, "open:2")
    assert result.accepted is False and "drawdown" in result.error
    assert Path(account_scoped_path(os.environ["TRADING_HALT_PATH"], HEDGE)).exists()
    assert not HaltSwitch(os.environ["TRADING_HALT_PATH"]).is_halted(), "the trader is not halted"
    assert close_hedge(executor).accepted is True


# --------------------------------------------------------------------------- lost responses


def test_lost_open_response_is_resolved_by_client_order_id():
    reader = Reader()
    reader.order_status = {"status": "order", "order": {"status": "filled", "order": {"origSz": "2", "sz": "0"}}}
    fake = FakeExchange(order_error=TimeoutError("read timed out"))
    result = open_hedge(make(fake, reader=reader))
    assert result.accepted is True
    assert result.reported_filled_size == Decimal("2")
    assert len(fake.orders()) == 1, "never resent blindly"


def test_lost_open_response_with_no_order_on_the_exchange_is_not_accepted():
    fake = FakeExchange(order_error=TimeoutError("read timed out"))
    result = open_hedge(make(fake))
    assert result.accepted is False


def test_lost_response_whose_lookup_fails_halts_the_hedge_account_and_stays_ambiguous():
    reader = Reader()
    reader.order_status = ConnectionError("info down")
    fake = FakeExchange(order_error=TimeoutError("read timed out"))
    with pytest.raises(RuntimeError, match="outcome unknown"):
        open_hedge(make(fake, reader=reader))
    assert HaltSwitch(account_scoped_path(os.environ["TRADING_HALT_PATH"], HEDGE)).is_halted()
    assert not HaltSwitch(os.environ["TRADING_HALT_PATH"]).is_halted()
    entries = list(hedge_journal().iter_entries())
    assert entries[-1]["payload"]["phase"] == "error"


# --------------------------------------------------------------------------- signing


def test_independent_wallet_signer_check_is_kept():
    fake = FakeExchange()
    with pytest.raises(RuntimeError, match="signer does not match"):
        open_hedge(make(fake, cfg=config("wallet")))
    assert fake.orders() == []


def test_subaccount_signer_may_not_be_the_primary_account_key():
    class MasterWallet:
        address = PRIMARY

    executor = HyperliquidHedgeExecutor(
        config(), Reader(), exchange_factory=lambda *a, **k: FakeExchange(), wallet_factory=lambda secret: MasterWallet(),
        env={**os.environ, "FUNDING_HEDGE_SECRET_KEY": "secret"},
    )
    with pytest.raises(RuntimeError, match="API wallet"):
        open_hedge(executor)


def test_remote_signer_is_used_when_configured(monkeypatch, tmp_path):
    from market_agent.execution.signer import client as signer_client

    built: Dict[str, Any] = {}

    class FakeRemote:
        address = HEDGE

        @classmethod
        def from_env(cls, env):
            built["socket"] = env.get("HL_SIGNER_SOCKET")
            return cls()

    monkeypatch.setattr(signer_client, "RemoteSigner", FakeRemote)
    captured: Dict[str, Any] = {}
    fake = FakeExchange()

    def factory(wallet, base, **kwargs):
        captured.update({"wallet": wallet, **kwargs})
        return fake

    def no_local_key(secret):
        raise AssertionError("remote mode must never load a local key")

    executor = HyperliquidHedgeExecutor(
        config("wallet"), Reader(), exchange_factory=factory, wallet_factory=no_local_key,
        env={**os.environ, "FUNDING_HEDGE_SIGNER": "remote", "FUNDING_HEDGE_SIGNER_SOCKET": str(tmp_path / "h.sock")},
    )
    assert open_hedge(executor).accepted is True
    assert isinstance(captured["wallet"], FakeRemote)
    assert built["socket"] == str(tmp_path / "h.sock")
    assert captured["vault_address"] is None


def test_remote_signer_follows_hl_signer_and_refuses_a_local_hedge_key(monkeypatch):
    fake = FakeExchange()
    executor = make(fake, cfg=config("wallet"), HL_SIGNER="remote")
    with pytest.raises(RuntimeError, match="must not be set"):
        open_hedge(executor)
    assert fake.orders() == []


def test_remote_signer_refuses_subaccounts_it_cannot_sign_for():
    env = {**os.environ, "FUNDING_HEDGE_SIGNER": "remote"}
    executor = HyperliquidHedgeExecutor(config(), Reader(), exchange_factory=lambda *a, **k: FakeExchange(), env=env)
    with pytest.raises(RuntimeError, match="sub-accounts"):
        open_hedge(executor)


# --------------------------------------------------------------------------- lanes, spans, fencing


def test_the_exchange_client_is_lane_limited_and_fenced():
    from market_agent.execution import lease

    captured: Dict[str, Any] = {}
    fake = FakeExchange()

    def factory(wallet, base, **kwargs):
        captured.update(kwargs)
        return fake

    executor = HyperliquidHedgeExecutor(
        config(), Reader(), exchange_factory=factory, wallet_factory=lambda secret: Wallet(),
        env={**os.environ, "FUNDING_HEDGE_SECRET_KEY": "secret"},
    )
    assert open_hedge(executor).accepted is True
    assert isinstance(executor.gateway._exchange, LaneLimitedExchange)
    assert captured["action_check"] is lease.check_action
    assert captured["account_address"] == HEDGE and captured["vault_address"] == HEDGE


def test_a_lost_lease_refuses_hedge_opens(monkeypatch):
    from market_agent.execution import lease

    class LostLease:
        token = 7

        def status(self):
            return lease.LOST

        def needs_reconcile(self):
            return False

    monkeypatch.setattr(lease, "active_lease", lambda: LostLease())
    fake = FakeExchange()
    result = open_hedge(make(fake))
    assert result.accepted is False and "lease" in result.error.lower()
    assert fake.calls == []
