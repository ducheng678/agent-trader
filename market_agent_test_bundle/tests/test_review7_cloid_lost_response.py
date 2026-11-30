"""Review 7 M4 and L2: a client order id names one order, and a lost order is not given up too early.

M4: the lookup before a retry treats a cancelled order that filled at all
as placed (no resend), and a resend after an order that ended with no fill
uses a new id (the next generation of the intent's id), never the dead one.

L2: a lost response whose order the exchange does not show is "not
accepted" only after the signed action's ``expiresAfter`` plus a margin.
Until then the order is ambiguous and risk increases of the intent are
refused. The remote signer honours a caller's shorter deadline.
"""

from __future__ import annotations

import time
from decimal import Decimal
from typing import Any, Dict, List

import pytest

from market_agent.execution.gateway.idempotency import SIGNATURE_EXPIRY_MARGIN_MS, intent_cloid
from market_agent.risk_engine.origin_trace import bound_order_context
from test_p7_cloid_intent import INTENT, _submitting, make_executor
from test_p7_funding_gateway import FakeExchange as HedgeExchange
from test_p7_funding_gateway import Reader as HedgeReader
from test_p7_funding_gateway import make as make_hedge
from test_p7_funding_gateway import open_hedge


def _now_ms() -> int:
    return int(time.time() * 1000)


def _place(executor: Any) -> Dict[str, Any]:
    with bound_order_context(intent_id=INTENT):
        return executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")


class LostExchange:
    """Posts are lost and never land; records the signature expiry the gateway client would."""

    def __init__(self, expires_in_ms: int) -> None:
        self.sent: List[str] = []
        self.states: Dict[str, str] = {}
        self.expires_in_ms = expires_in_ms
        self.lose = True

    def market_open(self, symbol, is_buy, qty, px, slippage, cloid=None):
        self.sent.append(str(cloid))
        self.last_expires_after_ms = _now_ms() + self.expires_in_ms
        if self.lose:
            raise TimeoutError("response lost")
        self.states[str(cloid)] = "filled"
        return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": str(qty)}}]}}}

    def update_leverage(self, *args, **kwargs):
        return {"status": "ok"}


def _lost_executor(uma, tmp_path, expires_in_ms: int):
    executor, _, reader = make_executor(uma, tmp_path)
    exchange = LostExchange(expires_in_ms)
    reader.exchange = exchange
    executor._exchange = exchange
    return executor, exchange, reader


# --------------------------------------------------------------------------- L2


def test_a_lost_order_stays_ambiguous_while_its_signature_is_valid(uma, tmp_path):
    executor, exchange, _ = _lost_executor(uma, tmp_path, expires_in_ms=5_000)
    first = _place(executor)
    assert first["accepted"] is False
    completed = [entry["payload"] for entry in executor.order_journal.iter_entries()
                 if entry["payload"].get("phase") == "completed"][-1]
    assert "stays ambiguous" in completed["outcome"]["message"]
    assert exchange.sent == [intent_cloid(INTENT, 0, 0)]
    # The retry of the same intent sends nothing while the first could still land.
    retry = _place(executor)
    assert retry["accepted"] is False
    assert exchange.sent == [intent_cloid(INTENT, 0, 0)], "no second order inside the signature window"
    assert "could still land" in retry["message"]
    assert not executor.risk_guard.halt_switch.is_halted(), "only this intent is blocked"


def test_a_lost_order_is_not_accepted_once_its_signature_has_expired(uma, tmp_path):
    executor, exchange, _ = _lost_executor(uma, tmp_path, expires_in_ms=-(SIGNATURE_EXPIRY_MARGIN_MS + 1_000))
    first = _place(executor)
    assert first["accepted"] is False
    assert "no live or filled order" in first["message"]
    # It can no longer land, so the retry may send (the same id: it never named an order).
    exchange.lose = False
    assert _place(executor)["accepted"] is True
    assert exchange.sent == [intent_cloid(INTENT, 0, 0)] * 2


def test_the_block_lifts_when_the_window_has_passed(uma, tmp_path):
    executor, exchange, _ = _lost_executor(uma, tmp_path, expires_in_ms=5_000)
    _place(executor)
    for item in executor._pending_ambiguous.values():
        item["settle_ms"] = _now_ms() - 1  # the window has passed
    exchange.lose = False
    assert _place(executor)["accepted"] is True
    assert len(exchange.sent) == 2


def test_another_intent_is_not_blocked(uma, tmp_path):
    executor, exchange, _ = _lost_executor(uma, tmp_path, expires_in_ms=5_000)
    _place(executor)
    exchange.lose = False
    with bound_order_context(intent_id="b" * 64):
        other = executor.place_market_order(side="long", notional_usd=100.0, requested_leverage=1, reason="t")
    assert other["accepted"] is True and exchange.sent[-1] == intent_cloid("b" * 64, 0, 0)


def test_a_signature_without_expiry_never_concludes_and_halts(uma, tmp_path):
    executor, exchange, _ = _lost_executor(uma, tmp_path, expires_in_ms=0)
    exchange.market_open_orig = exchange.market_open

    def no_expiry(*args, **kwargs):
        exchange.sent.append(str(kwargs.get("cloid")))
        exchange.last_expires_after_ms = None
        raise TimeoutError("response lost")

    exchange.market_open = no_expiry
    result = _place(executor)
    assert result["accepted"] is False
    assert executor.risk_guard.halt_switch.is_halted()


def test_a_lost_hedge_open_stays_ambiguous_until_its_deadline(monkeypatch):
    class Expiring(HedgeExchange):
        expires_after = None

        def set_expires_after(self, value: int) -> None:
            super().set_expires_after(value)
            self.expires_after = value

    fake = Expiring(order_error=TimeoutError("read timed out"))
    with pytest.raises(RuntimeError, match="stays ambiguous"):
        open_hedge(make_hedge(fake, reader=HedgeReader()))
    assert len(fake.orders()) == 1

    class Expired(Expiring):
        def order(self, *args, **kwargs):
            self.expires_after = _now_ms() - SIGNATURE_EXPIRY_MARGIN_MS - 1
            return super().order(*args, **kwargs)

    expired = Expired(order_error=TimeoutError("read timed out"))
    result = open_hedge(make_hedge(expired, reader=HedgeReader()), "open:2")
    assert result.accepted is False


def test_a_lost_hedge_open_that_partly_filled_then_cancelled_reports_the_fill():
    reader = HedgeReader()
    reader.order_status = {"status": "order", "order": {"status": "canceled", "order": {"origSz": "2", "sz": "1.5"}}}
    fake = HedgeExchange(order_error=TimeoutError("read timed out"))
    result = open_hedge(make_hedge(fake, reader=reader))
    assert result.accepted is True
    assert result.reported_filled_size == Decimal("0.5")


# --------------------------------------------------------------------------- remote signer deadline


def test_the_remote_signer_honours_a_shorter_caller_deadline():
    from market_agent.execution.signer.client import RemoteSigner, RemoteSignerError

    signer = RemoteSigner("/nonexistent.sock", max_validity_seconds=5, clock=lambda: 1_000.0)
    entry = {"type": "order", "orders": [{"a": 0, "b": True, "p": "1", "s": "1", "r": False,
                                          "t": {"limit": {"tif": "Ioc"}}}], "grouping": "na"}
    assert signer.expires_after_for(entry) == 1_005_000
    assert signer.expires_after_for(entry, requested=1_002_000) == 1_002_000
    assert signer.expires_after_for(entry, requested=1_009_000) == 1_005_000, "never extended"
    with pytest.raises(RemoteSignerError, match="expired"):
        signer.expires_after_for(entry, requested=999_000)


def test_the_gateway_client_signs_and_posts_the_callers_deadline(monkeypatch):
    from hyperliquid.utils.constants import TESTNET_API_URL

    from market_agent.execution.signer.client import RemoteSigner, gateway_exchange_class

    signed: List[Any] = []

    class Daemon(RemoteSigner):
        def status(self, *, refresh: bool = False) -> Dict[str, Any]:
            return {"address": "0x" + "a" * 40}

        def sign_l1_action(self, action, vault_address, nonce, expires_after, is_mainnet, **kwargs):
            signed.append(expires_after)
            return {"r": "0x1", "s": "0x1", "v": 27}

    exchange = gateway_exchange_class()(
        Daemon("/nonexistent.sock"), TESTNET_API_URL, meta={"universe": [{"name": "BTC", "szDecimals": 5}]},
        spot_meta={"universe": [], "tokens": []}, account_address="0x" + "b" * 40)
    posted: List[Dict[str, Any]] = []
    monkeypatch.setattr(exchange, "post", lambda path, payload: posted.append(payload) or {"status": "ok"})
    deadline = _now_ms() + 1_500
    exchange.set_expires_after(deadline)
    exchange.order("BTC", True, 0.005, 100000.0, {"limit": {"tif": "Ioc"}})
    assert signed == [deadline] and posted[0]["expiresAfter"] == deadline
    assert exchange.last_expires_after_ms == deadline, "the lost-response check reads what was signed"
    exchange.set_expires_after(None)
    exchange.order("BTC", True, 0.005, 100000.0, {"limit": {"tif": "Ioc"}})
    assert 0 < posted[1]["expiresAfter"] - posted[1]["nonce"] <= 6_000


# --------------------------------------------------------------------------- M4 generations


def test_every_generation_is_a_distinct_id_and_generation_zero_is_unchanged():
    ids = {intent_cloid(INTENT, 0, 0, generation) for generation in range(4)}
    assert len(ids) == 4 and intent_cloid(INTENT, 0, 0, 0) == intent_cloid(INTENT, 0, 0)


def test_a_dead_id_is_skipped_and_the_journal_names_the_generation(uma, tmp_path):
    executor, exchange, reader = make_executor(uma, tmp_path)
    exchange.states[intent_cloid(INTENT, 0, 0)] = "rejected:1.0"
    exchange.states[intent_cloid(INTENT, 0, 0, 1)] = "canceled:1.0"
    result = _place(executor)
    assert result["accepted"] is True
    assert exchange.sent == [intent_cloid(INTENT, 0, 0, 2)]
    assert _submitting(executor)[-1]["generation"] == 2
    assert reader.queries.count(intent_cloid(INTENT, 0, 0, 2)) == 1, "the chosen id is looked up once"
