"""REL-01: durable event intake (persisted offsets, expiry, dead letters, fail-closed staleness)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from market_agent.agent_passive_events import PassiveEventsMixin
from market_agent.events import EventFileWatcher


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _event(item_id: str, *, seen_at: datetime | None = None, **extra) -> dict:
    payload = {
        "source": "unit",
        "item_id": item_id,
        "title": f"headline {item_id}",
        "url": "",
        "seen_at": _iso(seen_at or datetime.now(timezone.utc)),
    }
    payload.update(extra)
    return payload


def _append(path: Path, *events: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


def _watcher(path: Path, start_from: str = "end", **kwargs) -> EventFileWatcher:
    return EventFileWatcher(path, start_from, 100, **kwargs)


def _ids(events) -> list:
    return [event["item_id"] for event in events]


def test_restart_resumes_from_persisted_offset(tmp_path):
    path = tmp_path / "events.jsonl"
    _append(path, _event("before-first-start"))
    first = _watcher(path)
    assert first.poll() == []  # START_FROM=end on the very first start
    _append(path, _event("a"))
    assert _ids(first.poll()) == ["a"]
    offset_state = json.loads(first.offset_path.read_text(encoding="utf-8"))
    assert offset_state["offset"] == path.stat().st_size
    assert offset_state["inode"] == path.stat().st_ino

    # Trader is down while the watcher keeps writing.
    _append(path, _event("written-while-down"))
    second = _watcher(path)  # START_FROM=end must not skip the backlog
    assert second.resume_mode == "resume"
    assert _ids(second.poll()) == ["written-while-down"]
    assert second.poll() == []
    # Recent context includes everything once, without duplicates.
    assert sorted(_ids(second.recent_events)) == ["a", "before-first-start", "written-while-down"]


def test_downtime_events_older_than_max_age_are_expired_not_processed(tmp_path, capsys):
    path = tmp_path / "events.jsonl"
    first = _watcher(path, resume_max_age_seconds=900)
    _append(path, _event("seen"))
    assert _ids(first.poll()) == ["seen"]

    now = datetime.now(timezone.utc)
    _append(
        path,
        _event("old", seen_at=now - timedelta(hours=2)),
        {"source": "unit", "item_id": "no-time", "title": "x", "seen_at": "garbage"},
        _event("fresh", seen_at=now - timedelta(seconds=30)),
    )
    second = _watcher(path, resume_max_age_seconds=900)
    assert _ids(second.poll()) == ["fresh"]
    assert second.stats["expired"] == 2
    assert "events_expired_on_resume" in capsys.readouterr().out
    # Expired events are recorded as handled: a later restart does not resurrect them.
    third = _watcher(path, resume_max_age_seconds=10**9)
    assert third.poll() == []


def test_partial_last_line_is_not_dropped(tmp_path):
    path = tmp_path / "events.jsonl"
    watcher = _watcher(path)
    line = json.dumps(_event("split")) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line[:20])
    assert watcher.poll() == []
    assert watcher.offset == 0
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line[20:])
    assert _ids(watcher.poll()) == ["split"]
    assert watcher.stats["dead_lettered"] == 0


def test_start_from_end_does_not_skip_partial_last_line(tmp_path):
    path = tmp_path / "events.jsonl"
    _append(path, _event("complete"))
    line = json.dumps(_event("in-flight")) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line[:15])
    watcher = _watcher(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line[15:])
    assert _ids(watcher.poll()) == ["in-flight"]


def test_truncation_and_rotation_do_not_double_process(tmp_path):
    path = tmp_path / "events.jsonl"
    watcher = _watcher(path)
    _append(path, _event("e1"), _event("e2"))
    assert _ids(watcher.poll()) == ["e1", "e2"]

    # Truncate and rewrite (file shorter than offset) with old + new content.
    path.write_text(json.dumps(_event("e1")) + "\n" + json.dumps(_event("e3")) + "\n", encoding="utf-8")
    assert _ids(watcher.poll()) == ["e3"]

    # Rewrite in place to a *longer* file: detected by the head fingerprint.
    path.write_text(
        "".join(json.dumps(_event(item, title=f"rewritten {item} " + "x" * 50)) + "\n" for item in ("e2", "e3", "e4")),
        encoding="utf-8",
    )
    assert _ids(watcher.poll()) == ["e4"]

    # Rotation: rename and start a fresh file.
    path.rename(tmp_path / "events.jsonl.1")
    _append(path, _event("e4"), _event("e5"))
    assert _ids(watcher.poll()) == ["e5"]
    assert watcher.stats["rotations"] == 3
    assert watcher.stats["duplicates"] == 4


def test_rotation_while_down_resumes_from_zero_with_dedup(tmp_path):
    path = tmp_path / "events.jsonl"
    watcher = _watcher(path)
    _append(path, _event("e1"))
    assert _ids(watcher.poll()) == ["e1"]
    path.rename(tmp_path / "events.jsonl.1")
    _append(path, _event("e1"), _event("e2"))
    restarted = _watcher(path)
    assert restarted.resume_mode == "resume_after_rotation"
    assert _ids(restarted.poll()) == ["e2"]


def test_malformed_and_oversized_lines_go_to_dead_letter(tmp_path):
    path = tmp_path / "events.jsonl"
    watcher = _watcher(path, max_line_bytes=2048, max_text_chars=100)
    with path.open("ab") as handle:
        handle.write(b"not-json\n")
        handle.write(b"[1, 2]\n")
        handle.write(json.dumps({"title": "no source"}).encode() + b"\n")
        handle.write(json.dumps(_event("long-title", title="t" * 101)).encode() + b"\n")
        handle.write(json.dumps(_event("huge", summary="s" * 5000)).encode() + b"\n")
        handle.write(b"\xff\xfe\n")
        handle.write(json.dumps(_event("good")).encode() + b"\n")
    assert _ids(watcher.poll()) == ["good"]
    records = [json.loads(line) for line in watcher.dead_letter_path.read_text(encoding="utf-8").splitlines()]
    assert [record["reason"] for record in records] == [
        "malformed_json",
        "not_a_json_object",
        "missing_or_invalid_field:source",
        "text_too_long:title",
        "line_too_large",
        "invalid_utf8",
    ]
    assert records[0]["line"] == "not-json"
    assert len(records[4]["line_preview"]) <= 4096
    assert watcher.stats["dead_lettered"] == 6
    assert all(event["item_id"] != "huge" for event in watcher.recent_events)


def test_corrupt_offset_file_is_kept_and_reported(tmp_path, capsys):
    path = tmp_path / "events.jsonl"
    _append(path, _event("old"))
    offset_path = tmp_path / "events.jsonl.consumer-offset.json"
    offset_path.write_text("{not json", encoding="utf-8")
    watcher = _watcher(path)
    assert watcher.resume_mode == "start_from_end"
    assert list(tmp_path.glob("events.jsonl.consumer-offset.json.corrupt-*"))
    assert "events_consumer_offset_corrupt" in capsys.readouterr().out
    # A fresh, valid offset file replaces the corrupt one.
    assert json.loads(offset_path.read_text(encoding="utf-8"))["offset"] == path.stat().st_size


def test_offset_file_write_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "events.jsonl"
    watcher = _watcher(path)
    _append(path, _event("a"))
    watcher.poll()
    before = watcher.offset_path.read_text(encoding="utf-8")

    def broken_replace(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken_replace)
    _append(path, _event("b"))
    assert _ids(watcher.poll()) == ["b"]
    assert watcher.offset_path.read_text(encoding="utf-8") == before
    assert not [p for p in tmp_path.iterdir() if ".tmp-" in p.name]


# -- staleness gate ----------------------------------------------------------

class _Gate(PassiveEventsMixin):
    passive_max_published_age_on_seen_hours = 0.05  # 180 s, the production default

    def __init__(self, now: datetime):
        self._now = now

    def _passive_event_wall_clock_now(self) -> datetime:
        return self._now


NOW = datetime(2026, 11, 28, 12, 0, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "event, allowed, reason",
    [
        ({"published_at": _iso(NOW - timedelta(seconds=60)), "seen_at": _iso(NOW)}, True, "fresh"),
        # Old relative to now even though the watcher saw it right after publication.
        ({"published_at": _iso(NOW - timedelta(minutes=30)), "seen_at": _iso(NOW - timedelta(minutes=29, seconds=59))},
         False, "published_age_exceeds_threshold"),
        ({"title": "no timestamp at all"}, False, "missing_published_at_and_seen_at"),
        # Unparsable publish time with no seen_at is still rejected (review 1, finding 2).
        ({"published_at": "yesterday-ish"}, False, "unparsable_published_at_and_missing_seen_at"),
        ({"published_at": _iso(NOW + timedelta(minutes=10)), "seen_at": _iso(NOW)}, False, "published_at_in_future"),
        ({"published_at": _iso(NOW + timedelta(seconds=5)), "seen_at": _iso(NOW)}, True, "fresh"),
        ({"raw": {"published_at": _iso(NOW - timedelta(seconds=10))}}, True, "fresh"),
    ],
)
def test_staleness_gate_uses_wall_clock_and_fails_closed(event, allowed, reason):
    ok, debug = _Gate(NOW)._event_allows_passive_realtime_trigger(event)
    assert ok is allowed
    assert debug["allowed"] is allowed
    assert debug["reason"] == reason
    assert debug["age_reference"] == "wall_clock"


def test_staleness_gate_falls_back_to_seen_at_when_source_has_no_publish_time():
    gate = _Gate(NOW)
    ok, debug = gate._event_allows_passive_realtime_trigger({"seen_at": _iso(NOW - timedelta(seconds=30))})
    assert ok is True and debug["age_reference"] == "seen_at_wall_clock"
    ok, debug = gate._event_allows_passive_realtime_trigger({"seen_at": _iso(NOW - timedelta(hours=2))})
    assert ok is False and debug["reason"] == "published_age_exceeds_threshold"


@pytest.mark.parametrize(
    "published_at",
    ["October 2026", "Tuesday, November 17, 2026, 8:30 A.M. EST", "yesterday-ish"],
)
def test_staleness_gate_treats_unparsable_published_at_like_missing(published_at):
    # Review 1, finding 2: ADP and Census Retail publish human-readable dates;
    # failing closed on them meant those sources could never trigger.
    gate = _Gate(NOW)
    ok, debug = gate._event_allows_passive_realtime_trigger(
        {"published_at": published_at, "seen_at": _iso(NOW - timedelta(seconds=30))}
    )
    assert ok is True
    assert debug["age_reference"] == "seen_at_wall_clock"
    assert debug["age_fallback_reason"] == "age_from_seen_at_unparsable_published_at"
    ok, debug = gate._event_allows_passive_realtime_trigger(
        {"published_at": published_at, "seen_at": _iso(NOW - timedelta(hours=2))}
    )
    assert ok is False and debug["reason"] == "published_age_exceeds_threshold"


def test_staleness_gate_keeps_disable_knob_and_skew_knob():
    gate = _Gate(NOW)
    gate.passive_max_published_age_on_seen_hours = 0.0
    assert gate._event_allows_passive_realtime_trigger({})[1]["reason"] == "age_gate_disabled"
    gate.passive_max_published_age_on_seen_hours = 0.05
    gate.passive_event_max_future_skew_seconds = 0
    future = {"published_at": _iso(NOW + timedelta(seconds=5))}
    assert gate._event_allows_passive_realtime_trigger(future)[0] is False


# -- watcher side --------------------------------------------------------------

def test_state_store_save_is_atomic_and_corrupt_state_is_quarantined(tmp_path, monkeypatch, capsys):
    from watchers.common import StateStore

    state_path = tmp_path / "state.json"
    store = StateStore(state_path)
    store.mark_seen("src", "1")
    store.save()
    saved = state_path.read_text(encoding="utf-8")
    assert json.loads(saved)["seen"] == {"src": ["1"]}

    def broken_replace(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", broken_replace)
    store.mark_seen("src", "2")
    with pytest.raises(OSError):
        store.save()
    assert state_path.read_text(encoding="utf-8") == saved  # never half-written
    assert not [p for p in tmp_path.iterdir() if ".tmp-" in p.name]
    monkeypatch.undo()

    state_path.write_text('{"seen": {"src": ["1"]', encoding="utf-8")
    reloaded = StateStore(state_path)
    assert reloaded.data == {"seen": {}, "cursors": {}}
    copies = list(tmp_path.glob("state.json.corrupt-*"))
    assert copies and copies[0].read_text(encoding="utf-8") == '{"seen": {"src": ["1"]'
    assert "watcher_state_corrupt" in capsys.readouterr().err


def test_jsonl_writer_writes_whole_lines_with_stable_event_id(tmp_path, monkeypatch):
    from watchers import common
    from watchers.common import Event, JsonlWriter

    path = tmp_path / "events.jsonl"
    writer = JsonlWriter(path)
    writes = []
    real_write = os.write

    def counting_write(fd, data):
        writes.append(bytes(data))
        return real_write(fd, data)

    monkeypatch.setattr(common.os, "write", counting_write)
    assert writer.append(Event(source="src", item_id="42", title="t", url="u"))
    assert not writer.append(Event(source="src", item_id="42", title="t", url="u"))
    assert len(writes) == 1 and writes[0].endswith(b"\n") and writes[0].count(b"\n") == 1
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["event_id"] == common.stable_event_id("src", "42")
    assert len(record["event_id"]) == 32

    consumer = _watcher(path, start_from="beginning")
    events = consumer.poll()
    assert _ids(events) == ["42"]
    from market_agent.events import strip_item_id_for_llm
    assert "event_id" not in strip_item_id_for_llm(events[0])
