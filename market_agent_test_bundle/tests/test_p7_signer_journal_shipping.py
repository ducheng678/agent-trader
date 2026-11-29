"""SEC-06: the signer daemon's own journal is shipped off-host and verified with the order journal."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from market_agent.execution import order_journal
from market_agent.execution.__main__ import main
from market_agent.execution.order_journal import OrderJournal


def _key(path: Path, fill: str) -> Path:
    path.write_text(fill * 48, encoding="utf-8")
    path.chmod(0o600)
    return path


@pytest.fixture
def journals(tmp_path, monkeypatch):
    orders_key = _key(tmp_path / "orders.key", "o")
    signer_key = _key(tmp_path / "signer.key", "s")
    offsite = tmp_path / "offsite"
    monkeypatch.setenv("ORDER_JOURNAL_PATH", str(tmp_path / "trader" / "orders.jsonl"))
    monkeypatch.setenv("ORDER_JOURNAL_KEY_FILE", str(orders_key))
    monkeypatch.setenv("ORDER_JOURNAL_SHIP_DIR", str(offsite))
    monkeypatch.setenv("SIGNER_JOURNAL_PATH", str(tmp_path / "signer" / "signer-journal.jsonl"))
    monkeypatch.setenv("SIGNER_JOURNAL_KEY_FILE", str(signer_key))
    monkeypatch.setenv("SIGNER_JOURNAL_SHIP_CURSOR_PATH", str(tmp_path / "cursors" / "signer.shipped"))
    orders = OrderJournal.from_env()
    signer = order_journal.signer_journal_from_env()
    orders.append("order", {"symbol": "BTC"}, trace_id="t1")
    for index in range(3):
        signer.append("signature", {"action": "order", "decision": "signed", "n": index}, trace_id="t1")
    return orders, signer, offsite


def _run(capsys, *argv: str) -> tuple[int, dict]:
    code = main(["journal", *argv])
    out = capsys.readouterr().out.strip().splitlines()
    return code, (json.loads(out[-1]) if out else {})


def test_ship_copies_both_journals_and_verify_covers_both(journals, capsys):
    orders, signer, offsite = journals
    code, shipped = _run(capsys, "ship")
    assert code == 0, shipped
    assert shipped["shipped"] == 1 and shipped["signer"]["shipped"] == 3
    copy = offsite / order_journal.SIGNER_SHIP_FILENAME
    assert [json.loads(line)["kind"] for line in copy.read_text().splitlines()] == ["signature"] * 3
    code, verified = _run(capsys, "verify", "--require-anchor", "--against", str(offsite))
    assert code == 0, verified
    assert verified["ok"] is True and verified["signer"]["entries"] == 3
    assert verified["signer"]["hmac_checked"] is True
    # Nothing new: a second ship is a no-op for both.
    code, again = _run(capsys, "ship")
    assert code == 0 and again["shipped"] == 0 and again["signer"]["shipped"] == 0


def test_tampering_with_one_signer_entry_is_detected(journals, capsys):
    _orders, signer, offsite = journals
    assert _run(capsys, "ship")[0] == 0
    lines = signer.path.read_text(encoding="utf-8").splitlines()
    entry = json.loads(lines[1])
    entry["payload"]["decision"] = "refused"
    lines[1] = json.dumps(entry, sort_keys=True, separators=(",", ":"))
    signer.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    code, verified = _run(capsys, "verify")
    assert code == 1
    assert verified["ok"] is False and verified["signer"]["ok"] is False
    reasons = " ".join(error["reason"] for error in verified["signer"]["errors"])
    assert "entry_hash" in reasons
    code, only_signer = _run(capsys, "verify", "--journal", "signer", "--against", str(offsite))
    assert code == 1 and only_signer["journal"] == "signer"
    assert any("entry_hash" in error["reason"] for error in only_signer["errors"])


def test_truncated_signer_journal_fails_against_the_offhost_copy(journals, capsys):
    _orders, signer, offsite = journals
    assert _run(capsys, "ship")[0] == 0
    lines = signer.path.read_text(encoding="utf-8").splitlines()
    signer.path.write_text("\n".join(lines[:1]) + "\n", encoding="utf-8")
    signer.anchor_path.unlink()
    code, verified = _run(capsys, "verify", "--journal", "signer", "--against", str(offsite))
    assert code == 1
    assert any("below" in error["reason"] for error in verified["errors"])


def test_orders_only_output_is_unchanged_without_a_signer_journal(journals, capsys, monkeypatch):
    monkeypatch.delenv("SIGNER_JOURNAL_PATH")
    code, verified = _run(capsys, "verify")
    assert code == 0 and "signer" not in verified and verified["entries"] == 1
    code, _ = _run(capsys, "verify", "--journal", "signer")
    assert code == 2


def test_strict_mode_requires_the_signer_key(journals, capsys, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.delenv("SIGNER_JOURNAL_KEY_FILE")
    assert main(["journal", "verify"]) == 2
    assert "SIGNER_JOURNAL_KEY_FILE" in capsys.readouterr().err


def test_tail_selects_the_signer_journal(journals, capsys):
    assert main(["journal", "tail", "--journal", "signer", "-n", "2"]) == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["seq"] for line in lines] == [2, 3] and {line["kind"] for line in lines} == {"signature"}


def test_http_sink_names_the_signer_journal(journals, monkeypatch):
    _orders, signer, _offsite = journals
    posted: list = []

    class Session:
        def post(self, url, data, headers, timeout):
            posted.append(headers)
            return type("R", (), {"raise_for_status": lambda self: None})()

    monkeypatch.delenv("ORDER_JOURNAL_SHIP_DIR")
    monkeypatch.setenv("SIGNER_JOURNAL_SHIP_URL", "https://collector.invalid/journal")
    sinks = order_journal.signer_sinks_from_env(key=signer.hmac_key)
    assert [sink.name for sink in sinks] == ["http"]
    sinks[0]._session = Session()
    result = order_journal.ship_pending(signer, sinks, cursor_path=signer.cursor_path)
    assert result["ok"] and posted[0]["X-Journal-Name"] == "signer"
    assert posted[0]["X-Journal-Signature"].startswith("sha256=")
