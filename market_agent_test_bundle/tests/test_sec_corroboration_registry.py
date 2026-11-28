from __future__ import annotations

import json
from datetime import datetime, timezone

from market_agent.events import EventFileWatcher
from market_agent.security import event_signing
from market_agent.security.ingest_sentinel import watcher_corroborators


def test_reader_verified_events_corroborate_in_strict_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    event_signing.clear_verified()
    key = b"k" * 32
    signed = event_signing.sign_event({"source": "reuters", "item_id": "r1", "title": "Fed cuts rates",
                                       "seen_at": datetime.now(timezone.utc).isoformat()}, key)
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps(signed) + "\n")
    watcher = EventFileWatcher(path, "beginning", 50, signing_key=key, require_signature=True,
                               offset_path=tmp_path / "offset.json")
    events = watcher.poll()
    assert events and "_sig" not in events[0]
    kept, dropped = watcher_corroborators(events)
    assert len(kept) == 1 and dropped == 0


def test_unverified_unsigned_events_do_not_corroborate_in_strict_mode(monkeypatch):
    monkeypatch.setenv("MARKET_AGENT_ENVIRONMENT", "production")
    event_signing.clear_verified()
    forged = {"source": "reuters", "item_id": "never-read", "title": "x", "_sig_verified": True}
    kept, dropped = watcher_corroborators([forged])
    assert kept == [] and dropped == 1
