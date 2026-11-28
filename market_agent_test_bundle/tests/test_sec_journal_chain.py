"""SEC-06: hash-chained order journal, executor journaling, verify and shipping."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from market_agent.exchange import HyperliquidExecutor
from market_agent.execution import __main__ as execution_cli
from market_agent.execution import order_journal
from market_agent.execution.order_journal import (
    HttpSink,
    JournalError,
    LocalDirectorySink,
    OrderJournal,
    ship_pending,
)
from market_agent.models import StrategyDecision
from market_agent.ops import structured_logging


def _journal(tmp_path, **kwargs) -> OrderJournal:
    return OrderJournal(tmp_path / "orders.jsonl", **kwargs)


def _fill(journal: OrderJournal, count: int = 5) -> None:
    for index in range(count):
        journal.append("order", {"index": index, "side": "long"}, trace_id=f"t-{index}",
                       client_order_id=f"0x{index:032x}", exchange_response={"status": "ok"})


def _rewrite_line(path, number, mutate):
    lines = path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[number - 1])
    mutate(entry)
    lines[number - 1] = json.dumps(entry, sort_keys=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_entries_are_chained_and_verify(tmp_path):
    journal = _journal(tmp_path)
    _fill(journal)
    entries = list(journal.iter_entries())
    assert [e["seq"] for e in entries] == [1, 2, 3, 4, 5]
    assert entries[0]["prev_hash"] == order_journal.GENESIS_HASH
    assert all(b["prev_hash"] == a["entry_hash"] for a, b in zip(entries, entries[1:]))
    assert {"seq", "prev_hash", "entry_hash", "trace_id", "kind", "payload", "client_order_id",
            "exchange_response", "ts"} <= set(entries[0])
    result = journal.verify()
    assert result.ok and result.entries == 5 and result.last_seq == 5
    assert oct(os.stat(journal.path).st_mode & 0o777) == "0o600"


def test_tampering_with_one_entry_is_detected(tmp_path):
    journal = _journal(tmp_path)
    _fill(journal)
    _rewrite_line(journal.path, 3, lambda e: e["payload"].update(side="short"))
    result = journal.verify()
    assert not result.ok
    assert any(err["seq"] == 3 and "entry_hash" in err["reason"] for err in result.errors)


def test_recomputed_hash_still_breaks_the_next_link(tmp_path):
    journal = _journal(tmp_path)
    _fill(journal)

    def forge(entry):
        entry["payload"]["side"] = "short"
        entry["entry_hash"] = order_journal.compute_entry_hash(entry)

    _rewrite_line(journal.path, 2, forge)
    result = journal.verify()
    assert not result.ok
    assert any(err["seq"] == 3 and "prev_hash" in err["reason"] for err in result.errors)


def test_deleted_line_is_detected(tmp_path):
    journal = _journal(tmp_path)
    _fill(journal)
    lines = journal.path.read_text(encoding="utf-8").splitlines()
    del lines[1]
    journal.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = journal.verify()
    assert not result.ok
    assert any("seq" in err["reason"] for err in result.errors)


def test_hmac_detects_a_fully_rebuilt_chain(tmp_path):
    key = b"k" * 40
    journal = _journal(tmp_path, hmac_key=key)
    _fill(journal, 3)
    assert journal.verify().ok
    # An attacker without the key rebuilds every hash after editing entry 2.
    lines = [json.loads(line) for line in journal.path.read_text(encoding="utf-8").splitlines()]
    lines[1]["payload"]["side"] = "short"
    prev = order_journal.GENESIS_HASH
    for entry in lines:
        entry["prev_hash"] = prev
        entry["entry_hash"] = order_journal.compute_entry_hash(entry)
        prev = entry["entry_hash"]
    journal.path.write_text("".join(json.dumps(e) + "\n" for e in lines), encoding="utf-8")
    # Without the anchor, the unkeyed chain check is fooled...
    assert OrderJournal(journal.path, anchor_path=tmp_path / "no-anchor").verify().ok
    # ...the high-water anchor sees the last entry's hash changed...
    assert not OrderJournal(journal.path).verify().ok
    result = journal.verify()  # ...and so does the keyed check
    assert not result.ok and any("hmac" in err["reason"] for err in result.errors)


def test_key_file_must_be_owner_only(tmp_path):
    key_file = tmp_path / "journal.key"
    key_file.write_bytes(b"x" * 40)
    key_file.chmod(0o644)
    with pytest.raises(JournalError):
        OrderJournal.from_env({"ORDER_JOURNAL_PATH": str(tmp_path / "j.jsonl"), "ORDER_JOURNAL_KEY_FILE": str(key_file)})
    key_file.chmod(0o600)
    journal = OrderJournal.from_env({"ORDER_JOURNAL_PATH": str(tmp_path / "j.jsonl"), "ORDER_JOURNAL_KEY_FILE": str(key_file)})
    assert journal.signed


def test_journal_cannot_be_disabled_in_staging_or_production():
    assert order_journal.journal_enabled({"ORDER_JOURNAL_ENABLED": "false", "MARKET_AGENT_ENVIRONMENT": "test"}) is False
    # Unset environment is strict: the journal stays on.
    assert order_journal.journal_enabled({"ORDER_JOURNAL_ENABLED": "false"}) is True
    for environment in ("production", "staging"):
        env = {"ORDER_JOURNAL_ENABLED": "false", "MARKET_AGENT_ENVIRONMENT": environment}
        assert order_journal.journal_enabled(env) is True


def test_cli_verify_and_tail(tmp_path, monkeypatch, capsys):
    journal = _journal(tmp_path)
    _fill(journal, 3)
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(journal.path))
    monkeypatch.delenv("ORDER_JOURNAL_KEY_FILE", raising=False)  # an unsigned journal
    assert execution_cli.main(["journal", "verify"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert execution_cli.main(["journal", "tail", "-n", "2"]) == 0
    assert [json.loads(line)["seq"] for line in capsys.readouterr().out.splitlines()] == [2, 3]
    _rewrite_line(journal.path, 1, lambda e: e.update(kind="cancel"))
    assert execution_cli.main(["journal", "verify"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_shipping_copies_only_new_entries(tmp_path, monkeypatch, capsys):
    journal = _journal(tmp_path)
    _fill(journal, 3)
    sink = LocalDirectorySink(tmp_path / "offhost")
    cursor = tmp_path / "cursor.json"
    assert ship_pending(journal, [sink], cursor_path=cursor)["shipped"] == 3
    _fill(journal, 2)
    assert ship_pending(journal, [sink], cursor_path=cursor)["shipped"] == 2
    copy = OrderJournal(tmp_path / "offhost" / "orders.jsonl")
    assert copy.verify().ok and copy.verify().last_hash == journal.verify().last_hash

    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(journal.path))
    monkeypatch.setenv("ORDER_JOURNAL_SHIP_DIR", str(tmp_path / "offhost2"))
    assert execution_cli.main(["journal", "ship"]) == 0
    assert json.loads(capsys.readouterr().out)["shipped"] == 5


def test_http_sink_signs_batches_and_failures_keep_the_cursor(tmp_path):
    journal = _journal(tmp_path)
    _fill(journal, 2)
    posts = []

    class Session:
        def __init__(self, fail):
            self.fail = fail

        def post(self, url, data, headers, timeout):
            posts.append((url, data, headers))
            if self.fail:
                raise ConnectionError("collector down")
            return SimpleNamespace(raise_for_status=lambda: None)

    cursor = tmp_path / "cursor.json"
    failed = ship_pending(journal, [HttpSink("https://collector.invalid/j", key=b"s" * 32, session=Session(True))],
                          cursor_path=cursor)
    assert failed["ok"] is False and not cursor.exists()
    ok = ship_pending(journal, [HttpSink("https://collector.invalid/j", key=b"s" * 32, session=Session(False))],
                      cursor_path=cursor)
    assert ok["shipped"] == 2
    assert posts[-1][2]["X-Journal-Signature"].startswith("sha256=")


# ---------------------------------------------------------------------- executor integration


class _Reader:
    def __init__(self, size=0.0, notional=0.0):
        self.size = size
        self.notional = notional

    def get_position_snapshot(self, symbol):
        return {"symbol": symbol, "size": self.size, "account_equity_usd": 100000.0, "notional_usd": self.notional}

    def get_sz_decimals(self, symbol):
        return 4

    def get_mid_price(self, symbol):
        return 100.0

    def get_market_spec(self, symbol):
        return {"max_leverage": 20, "only_isolated": False}


def _entries(monkeypatch_env_path):
    return list(OrderJournal(monkeypatch_env_path).iter_entries())


def test_dry_run_intent_risk_decision_and_order_are_journaled_with_trace(tmp_path, monkeypatch):
    path = tmp_path / "orders.jsonl"
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(path))
    executor = HyperliquidExecutor(_Reader(), "BTC")
    decision = StrategyDecision("long", 50.0, 100.0, 95.0, 25.0, 2.5, requested_leverage=2)
    with structured_logging.bind_trace_id("trace-dry-run"):
        executor.execute(decision, plan_name="p")
    entries = _entries(path)
    kinds = [(e["kind"], e["payload"].get("phase")) for e in entries]
    assert kinds[0] == ("intent", "requested") and kinds[-1] == ("intent", "completed")
    assert entries[0]["payload"]["request"]["args"][0]["action"] == "long"
    assert ("risk_decision", None) in kinds
    assert ("order", "requested") in kinds and ("order", "completed") in kinds
    assert all(e["trace_id"] == "trace-dry-run" for e in entries)
    completed = [e for e in entries if e["kind"] == "order" and e["payload"].get("phase") == "completed"][-1]
    assert completed["payload"]["mode"] == "dry_run"
    assert OrderJournal(path).verify().ok


def test_live_order_records_client_order_id_and_exchange_response(tmp_path, monkeypatch):
    path = tmp_path / "orders.jsonl"
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(path))
    executor = HyperliquidExecutor(_Reader(), "BTC")
    executor.enabled = True
    seen_cloids = []

    def market_open(symbol, is_buy, qty, price, slippage, cloid=None):
        seen_cloids.append(str(cloid))
        return {"status": "ok", "response": {"data": {"statuses": [{"filled": {"totalSz": str(qty)}}]}}}

    executor._exchange = SimpleNamespace(market_open=market_open, update_leverage=lambda *a, **k: {"status": "ok"})
    with structured_logging.bind_trace_id("trace-live"):
        result = executor.place_market_order(side="long", notional_usd=50.0, requested_leverage=2, reason="test")
    assert result["accepted"] is True
    completed = [e for e in _entries(path) if e["kind"] == "order" and e["payload"].get("phase") == "completed"][-1]
    assert completed["client_order_id"] == seen_cloids[-1]
    assert completed["exchange_response"][0]["market_open"]["status"] == "ok"
    assert completed["trace_id"] == "trace-live"


def test_guard_rejection_and_close_are_journaled(tmp_path, monkeypatch):
    path = tmp_path / "orders.jsonl"
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(path))
    monkeypatch.setenv("TRADING_HALTED", "true")
    executor = HyperliquidExecutor(_Reader(), "BTC")
    result = executor.place_market_order(side="long", notional_usd=50.0, requested_leverage=2, reason="test")
    assert result["accepted"] is False
    risk = [e for e in _entries(path) if e["kind"] == "risk_decision"]
    assert risk and risk[-1]["payload"]["decision"]["allowed"] is False

    executor = HyperliquidExecutor(_Reader(size=0.5, notional=50.0), "BTC")
    executor.close_position("long", "test_close")
    closes = [e for e in _entries(path) if e["kind"] == "close"]
    assert [e["payload"]["phase"] for e in closes] == ["requested", "completed"]


def test_production_refuses_risk_increase_when_journal_is_unwritable(tmp_path, monkeypatch):
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(blocker / "orders.jsonl"))
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.setenv("ORDER_JOURNAL_ENABLED", "false")  # ignored in production
    executor = HyperliquidExecutor(_Reader(), "BTC")
    result = executor.place_market_order(side="long", notional_usd=50.0, requested_leverage=2, reason="test")
    assert result["accepted"] is False and result.get("journal_unavailable") is True
    # Exits are never blocked by the journal.
    executor = HyperliquidExecutor(_Reader(size=0.5, notional=50.0), "BTC")
    closed = executor.close_position("long", "test_close")
    assert "journal_unavailable" not in closed
