"""SEC-01: HMAC-signed event-bus writes, verified by the trader's event reader."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from market_agent.events import EventFileWatcher
from market_agent.security import event_signing
from watchers.common import Event, JsonlWriter

KEY = b"k" * 40


def _key_file(tmp_path: Path, content: str = "s" * 40, mode: int = 0o600) -> Path:
    path = tmp_path / "events.key"
    path.write_text(content, encoding="utf-8")
    os.chmod(path, mode)
    return path


def _watcher(tmp_path: Path, path: Path, **kwargs) -> EventFileWatcher:
    return EventFileWatcher(
        path, "beginning", 50,
        offset_path=tmp_path / "offset.json",
        dead_letter_path=tmp_path / "dead.jsonl",
        resume_max_age_seconds=0,
        **kwargs,
    )


def _dead_letters(tmp_path: Path) -> list:
    path = tmp_path / "dead.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_sign_and_verify_round_trip_and_tamper_detection():
    signed = event_signing.sign_event({"source": "fed", "item_id": "1", "title": "Rates held"}, KEY)
    assert signed["_sig"].startswith("v1:")
    assert event_signing.verify_event(signed, KEY, required=True) == (True, "")
    tampered = dict(signed, title="Emergency cut")
    assert event_signing.verify_event(tampered, KEY, required=True) == (False, "signature_mismatch")
    assert event_signing.verify_event({"source": "fed"}, KEY, required=True) == (False, "unsigned")
    assert event_signing.verify_event({"source": "fed"}, KEY, required=False) == (True, "")


def test_writer_signs_and_reader_verifies_and_strips_signature(tmp_path):
    events_path = tmp_path / "events.jsonl"
    writer = JsonlWriter(events_path, signing_key=KEY)
    assert writer.append(Event(source="fed", item_id="a1", title="FOMC holds", url="https://www.federalreserve.gov/"))
    line = json.loads(events_path.read_text().splitlines()[0])
    assert "_sig" in line

    watcher = _watcher(tmp_path, events_path, signing_key=KEY, require_signature=True)
    delivered = watcher.poll() or [e for e in watcher.recent_events]
    assert delivered and delivered[0]["title"] == "FOMC holds"
    assert all("_sig" not in event for event in watcher.recent_events)
    assert _dead_letters(tmp_path) == []


@pytest.mark.parametrize("line", [
    {"source": "fed", "item_id": "forged", "title": "Emergency cut"},
    {"source": "fed", "item_id": "forged", "title": "Emergency cut", "_sig": "v1:" + "0" * 64},
])
def test_unsigned_or_bad_signature_lines_are_dead_lettered(tmp_path, line):
    events_path = tmp_path / "events.jsonl"
    watcher = _watcher(tmp_path, events_path, signing_key=KEY, require_signature=True)
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(line) + "\n")
    assert watcher.poll() == []
    dead = _dead_letters(tmp_path)
    assert [record["reason"] for record in dead] == ["bad_signature"]
    assert watcher.stats["bad_signature"] == 1


def test_signature_optional_in_development_accepts_unsigned_but_rejects_bad(tmp_path):
    events_path = tmp_path / "events.jsonl"
    watcher = _watcher(tmp_path, events_path, signing_key=KEY, require_signature=False)
    good = {"source": "fed", "item_id": "u1", "title": "Unsigned but allowed"}
    bad = {"source": "fed", "item_id": "b1", "title": "Bad", "_sig": "v1:" + "f" * 64}
    with events_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
    delivered = watcher.poll()
    assert [event["item_id"] for event in delivered] == ["u1"]
    assert [record["reason"] for record in _dead_letters(tmp_path)] == ["bad_signature"]


@pytest.mark.parametrize("environment,explicit,expected", [
    ("development", "", False),
    ("", "", True),  # unset is strict (security.environment.is_strict)
    ("staging", "", True),
    ("production", "", True),
    ("production", "false", False),
    ("development", "true", True),
])
def test_require_signature_defaults_per_environment(environment, explicit, expected):
    env = {"MARKET_AGENT_ENVIRONMENT": environment, "EVENTS_REQUIRE_SIGNATURE": explicit}
    assert event_signing.require_signature(env) is expected


def test_require_signature_rejects_ambiguous_value():
    with pytest.raises(event_signing.EventSigningError):
        event_signing.require_signature({"EVENTS_REQUIRE_SIGNATURE": "maybe"})


def test_key_file_must_be_owner_only_and_long_enough(tmp_path):
    good = _key_file(tmp_path)
    assert event_signing.load_signing_key({"EVENTS_SIGNING_KEY_FILE": str(good)}) == b"s" * 40
    os.chmod(good, 0o640)
    with pytest.raises(event_signing.EventSigningError, match="group or others"):
        event_signing.load_signing_key({"EVENTS_SIGNING_KEY_FILE": str(good)})
    short = tmp_path / "short.key"
    short.write_text("abc", encoding="utf-8")
    os.chmod(short, 0o600)
    with pytest.raises(event_signing.EventSigningError, match="at least"):
        event_signing.load_signing_key({"EVENTS_SIGNING_KEY_FILE": str(short)})
    with pytest.raises(event_signing.EventSigningError, match="does not exist"):
        event_signing.load_signing_key({"EVENTS_SIGNING_KEY_FILE": str(tmp_path / "missing")})
    assert event_signing.load_signing_key({}) is None


def test_required_signature_without_key_fails_start_up(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    monkeypatch.delenv("EVENTS_REQUIRE_SIGNATURE", raising=False)
    monkeypatch.delenv("EVENTS_SIGNING_KEY_FILE", raising=False)
    with pytest.raises(RuntimeError, match="EVENTS_SIGNING_KEY_FILE"):
        _watcher(tmp_path, tmp_path / "events.jsonl")
    with pytest.raises(RuntimeError, match="EVENTS_SIGNING_KEY_FILE"):
        JsonlWriter(tmp_path / "events.jsonl")


def test_writer_and_reader_pick_up_key_file_from_environment(tmp_path, monkeypatch):
    key_path = _key_file(tmp_path)
    monkeypatch.setenv("EVENTS_SIGNING_KEY_FILE", str(key_path))
    monkeypatch.setenv("EVENTS_REQUIRE_SIGNATURE", "true")
    events_path = tmp_path / "events.jsonl"
    watcher = _watcher(tmp_path, events_path)
    JsonlWriter(events_path).append(Event(source="bls", item_id="cpi", title="CPI 0.3%", url=""))
    assert [event["item_id"] for event in watcher.poll()] == ["cpi"]
