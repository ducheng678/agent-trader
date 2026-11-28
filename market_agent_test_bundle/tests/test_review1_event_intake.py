"""Review 1 fixes for the event intake (findings 1, 5, 7).

Finding 1: an event handed out by poll() but not yet acted on must never
disappear silently on a restart. It is tracked "in flight" in the offset
state until the agent marks it done; leftovers are expired (logged and
counted, never reprocessed) on the next start, and a clean shutdown logs and
counts every event it abandons.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from market_agent.events import EventFileWatcher, consumer_offset_path, event_intake_key
from market_agent.execution.process_guard import trader_lock_name
from market_agent.ops import trader_metrics
from market_agent.ops.metrics import MetricsRegistry


def _iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def _event(item_id: str) -> dict:
    return {
        "source": "unit",
        "item_id": item_id,
        "title": f"title {item_id}",
        "seen_at": _iso(datetime.now(timezone.utc)),
    }


def _append(path: Path, *events: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event) + "\n")


def _watcher(path: Path, **kwargs) -> EventFileWatcher:
    kwargs.setdefault("start_from", "beginning")
    return EventFileWatcher(path, max_recent=50, **kwargs)


@pytest.fixture
def registry():
    reg = MetricsRegistry()
    trader_metrics.use_registry(reg)
    yield reg
    trader_metrics.use_registry(MetricsRegistry())


def _dropped(registry: MetricsRegistry, reason: str) -> float:
    metric = registry.get("trader_events_dropped_total")
    return 0.0 if metric is None else metric.value({"reason": reason})


@pytest.fixture(autouse=True)
def _no_offset_env(monkeypatch):
    monkeypatch.delenv("EVENTS_CONSUMER_OFFSET_PATH", raising=False)
    monkeypatch.delenv("EVENTS_DEAD_LETTER_PATH", raising=False)


# -- kill test ----------------------------------------------------------------


def test_kill_before_completion_expires_in_flight_events_on_restart(tmp_path, registry, capsys):
    path = tmp_path / "events.jsonl"
    watcher = _watcher(path)
    _append(path, _event("a"), _event("b"), _event("c"))
    delivered = watcher.poll()
    assert [e["item_id"] for e in delivered] == ["a", "b", "c"]
    # The agent finished "a" (decided), then the process was killed while "b"
    # and "c" were still with the passive judge / decision path.
    assert watcher.mark_done(delivered[0], "decided") == 1
    state = json.loads(watcher.offset_path.read_text(encoding="utf-8"))
    assert [entry["item_id"] for entry in state["in_flight"]] == ["b", "c"]
    del watcher  # simulated crash: no shutdown hook runs
    capsys.readouterr()

    restarted = _watcher(path)
    out = capsys.readouterr().out
    # Counted and logged ...
    assert restarted.stats["expired_in_flight"] == 2
    assert out.count("events_in_flight_expired_on_restart ") == 2
    assert '"item_id": "b"' in out and '"item_id": "c"' in out
    assert _dropped(registry, "expired_in_flight") == 2
    assert [entry["item_id"] for entry in restarted.expired_in_flight_on_start] == ["b", "c"]
    # ... never reprocessed: at-most-once.
    assert restarted.poll() == []
    _append(path, _event("b"), _event("d"))
    assert [e["item_id"] for e in restarted.poll()] == ["d"]
    # ... and expired exactly once.
    state = json.loads(restarted.offset_path.read_text(encoding="utf-8"))
    assert [entry["item_id"] for entry in state["in_flight"]] == ["d"]
    restarted.mark_done(["unit\x1fd"])
    again = _watcher(path)
    assert again.stats["expired_in_flight"] == 0


def test_kill_test_in_a_child_process(tmp_path, registry, capsys):
    """Same as above, but the first consumer really dies (os._exit) mid-flight."""
    import subprocess
    import sys
    import textwrap

    path = tmp_path / "events.jsonl"
    _append(path, _event("x1"), _event("x2"))
    script = textwrap.dedent(
        f"""
        import os, sys
        sys.path.insert(0, {str(Path(__file__).resolve().parents[2])!r})
        from pathlib import Path
        from market_agent.events import EventFileWatcher
        watcher = EventFileWatcher(Path({str(path)!r}), "beginning", 50)
        events = watcher.poll()
        assert len(events) == 2, events
        watcher.mark_done(events[0])
        os._exit(9)  # killed before x2 was decided
        """
    )
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60)
    assert completed.returncode == 9, completed.stderr
    capsys.readouterr()
    restarted = _watcher(path)
    out = capsys.readouterr().out
    assert restarted.stats["expired_in_flight"] == 1
    assert '"item_id": "x2"' in out
    assert _dropped(registry, "expired_in_flight") == 1
    assert restarted.poll() == []


def test_clean_shutdown_logs_and_counts_abandoned_events_once(tmp_path, registry, capsys):
    path = tmp_path / "events.jsonl"
    watcher = _watcher(path)
    _append(path, _event("a"), _event("b"))
    watcher.poll()
    capsys.readouterr()
    abandoned = watcher.abandon_in_flight("shutdown")
    out = capsys.readouterr().out
    assert [entry["item_id"] for entry in abandoned] == ["a", "b"]
    assert out.count("events_in_flight_abandoned ") == 2
    assert watcher.stats["abandoned_on_shutdown"] == 2
    assert _dropped(registry, "abandoned_on_shutdown") == 2
    restarted = _watcher(path)
    assert restarted.stats["expired_in_flight"] == 0  # not double counted
    assert restarted.poll() == []  # and not reprocessed


def test_mark_done_except_keeps_held_events_in_flight(tmp_path, registry):
    path = tmp_path / "events.jsonl"
    watcher = _watcher(path)
    _append(path, _event("a"), _event("b"), _event("c"))
    events = watcher.poll()
    assert watcher.mark_done_except([events[1]], "completed") == 2
    assert watcher.in_flight_keys() == [event_intake_key(events[1])]
    assert watcher.mark_done("not-a-key") == 0


def test_dropped_outcome_is_logged_and_counted(tmp_path, registry, capsys):
    path = tmp_path / "events.jsonl"
    watcher = _watcher(path)
    _append(path, _event("a"))
    watcher.poll()
    capsys.readouterr()
    assert watcher.mark_done_except([], "dropped_after_loop_error") == 1
    assert "events_in_flight_dropped" in capsys.readouterr().out
    assert _dropped(registry, "dropped_after_loop_error") == 1
    assert watcher.stats["dropped"] == 1


def test_in_flight_is_bounded(tmp_path, registry, monkeypatch, capsys):
    import market_agent.events as events_module

    monkeypatch.setattr(events_module, "DEFAULT_MAX_IN_FLIGHT", 2)
    path = tmp_path / "events.jsonl"
    watcher = _watcher(path)
    _append(path, _event("a"), _event("b"), _event("c"))
    watcher.poll()
    assert len(watcher.in_flight_keys()) == 2
    assert watcher.stats["abandoned_in_flight_overflow"] == 1
    assert "events_in_flight_overflow" in capsys.readouterr().out


# -- finding 5: START_FROM=end ------------------------------------------------


def test_start_from_end_counts_and_logs_skipped_lines(tmp_path, registry, capsys):
    path = tmp_path / "events.jsonl"
    _append(path, _event("old1"), _event("old2"))
    size = path.stat().st_size
    capsys.readouterr()
    watcher = _watcher(path, start_from="end")
    out = capsys.readouterr().out
    assert watcher.stats["skipped_start_from_end"] == 2
    assert watcher.stats["skipped_start_from_end_bytes"] == size
    assert f"skipped_lines=2 skipped_bytes={size}" in out
    assert "events_consumer_start_from_end_skipped" in out
    assert _dropped(registry, "skipped_start_from_end") == 2
    assert watcher.poll() == []


def test_start_from_end_on_empty_file_logs_nothing(tmp_path, registry, capsys):
    path = tmp_path / "events.jsonl"
    capsys.readouterr()
    _watcher(path, start_from="end")
    assert "events_consumer_start_from_end_skipped" not in capsys.readouterr().out


# -- finding 7: offset keyed by account and network ---------------------------


def test_default_offset_path_is_keyed_by_account_and_network(tmp_path):
    path = tmp_path / "events.jsonl"
    main_name = trader_lock_name("0xAbC", "mainnet")
    test_name = trader_lock_name("0xdef", "testnet")
    main = _watcher(path, consumer_name=main_name)
    test = _watcher(path, consumer_name=test_name)
    assert main.offset_path == tmp_path / "events.jsonl.consumer-offset.trader-mainnet-0xabc.json"
    assert test.offset_path == tmp_path / "events.jsonl.consumer-offset.trader-testnet-0xdef.json"
    _append(path, _event("a"))
    # Each trader consumes the stream independently.
    assert [e["item_id"] for e in main.poll()] == ["a"]
    assert [e["item_id"] for e in test.poll()] == ["a"]
    assert consumer_offset_path(path, "") == tmp_path / "events.jsonl.consumer-offset.json"


def test_env_override_still_wins(tmp_path, monkeypatch):
    override = tmp_path / "custom-offset.json"
    monkeypatch.setenv("EVENTS_CONSUMER_OFFSET_PATH", str(override))
    watcher = _watcher(tmp_path / "events.jsonl", consumer_name="trader-mainnet-0xabc.lock")
    assert watcher.offset_path == override


def test_legacy_shared_offset_is_migrated_once(tmp_path, capsys):
    path = tmp_path / "events.jsonl"
    legacy = _watcher(path)  # old default path, no consumer name
    _append(path, _event("a"))
    legacy.mark_done(legacy.poll())
    capsys.readouterr()
    keyed = _watcher(path, consumer_name="trader-mainnet-0xabc")
    assert "events_consumer_offset_migrated" in capsys.readouterr().out
    assert keyed.resume_mode == "resume"
    assert keyed.poll() == []  # "a" is not replayed
    assert keyed.offset_path.exists() and legacy.offset_path.exists()


# -- dead-letter depth (finding 3) ---------------------------------------------


def test_dead_letter_depth_gauge_follows_watcher_stats(tmp_path, registry):
    path = tmp_path / "events.jsonl"
    watcher = _watcher(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
    watcher.poll()
    gauge = registry.get("event_dead_letter_depth")
    assert watcher.stats["dead_lettered"] == 1 and gauge.value() == 1
    restarted = _watcher(path)  # cumulative across restarts
    assert restarted.stats["dead_lettered"] == 1 and gauge.value() == 1
