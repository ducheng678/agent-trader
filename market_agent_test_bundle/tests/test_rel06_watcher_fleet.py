"""REL-06: watcher heartbeat, staleness alert, hung-poll recovery, atomic state, bounded dedup, log rotation."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_agent.ops import watcher_metrics  # noqa: E402
from market_agent.ops.metrics import MetricsRegistry  # noqa: E402
from watchers import heartbeat, poll_isolation  # noqa: E402
from watchers.common import Event, JsonlWriter, StateStore  # noqa: E402
from watchers.dedup import BoundedKeyIndex  # noqa: E402
from watchers.free_sources import process_poll_cycle, warmup_watchers  # noqa: E402
from watchers.poll_isolation import ProcessPollExecutor  # noqa: E402

pytestmark = pytest.mark.skipif(
    "fork" not in __import__("multiprocessing").get_all_start_methods(), reason="process isolation needs fork"
)


@pytest.fixture
def fleet(monkeypatch):
    """Fresh metrics registry and heartbeat tracker; fast backoff."""
    monkeypatch.setenv("WATCH_RESTART_BACKOFF_BASE_SECONDS", "0.05")
    monkeypatch.setenv("WATCH_RESTART_BACKOFF_MAX_SECONDS", "0.2")
    registry = MetricsRegistry()
    watcher_metrics.use_registry(registry)
    tracker = heartbeat.use_tracker(heartbeat.HeartbeatTracker())
    yield registry, tracker
    watcher_metrics.use_registry(MetricsRegistry())
    heartbeat.use_tracker()


def _event(source: str, item_id: str) -> Event:
    return Event(source=source, item_id=item_id, title=f"t-{item_id}", url=f"https://example.test/{item_id}")


class ScriptedWatcher:
    """Behaviour per poll is read from a control file, so it works the same in a child process."""

    def __init__(self, source_name: str, control: Path, interval: float = 0.0):
        self.source_name = source_name
        self.interval_seconds = interval
        self.last_poll_at = 0.0
        self.control = control
        self.polls = 0
        self.cursor = None

    def should_poll(self, ts: float) -> bool:
        return (ts - self.last_poll_at) >= self.interval_seconds

    def warmup(self, state):
        return []

    def poll(self, state):
        self.polls += 1
        mode = self.control.read_text(encoding="utf-8").strip() if self.control.exists() else "ok:a"
        if mode == "hang":
            time.sleep(60)
        if mode == "crash":
            os._exit(3)
        if mode == "error":
            raise RuntimeError("source answered 503")
        ids = [part for part in mode.split(":", 1)[1].split(",") if part] if ":" in mode else []
        self.cursor = ids[-1] if ids else self.cursor
        return [_event(self.source_name, item_id) for item_id in ids]


def _drive(watchers, state, writer, executor, inflight, *, seconds: float, step: float = 0.02):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        process_poll_cycle(watchers, state, writer, executor, inflight)
        time.sleep(step)


def _wait(predicate, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def _events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _samples(registry: MetricsRegistry, name: str) -> dict[str, float]:
    out = {}
    for line in registry.render().splitlines():
        match = re.match(rf'^{name}\{{source="([^"]+)"\}} (\S+)$', line)
        if match:
            out[match.group(1)] = float(match.group(2))
    return out


# --------------------------------------------------------------------------- hung poll recovery


def test_hung_poll_is_killed_restarted_with_backoff_and_does_not_block_others(fleet, tmp_path, monkeypatch):
    registry, tracker = fleet
    monkeypatch.setenv("WATCH_POLL_TIMEOUT_SECONDS", "0.3")
    (tmp_path / "hung.ctl").write_text("hang", encoding="utf-8")
    (tmp_path / "ok.ctl").write_text("ok:", encoding="utf-8")
    hung = ScriptedWatcher("hung_src", tmp_path / "hung.ctl")
    ok = ScriptedWatcher("ok_src", tmp_path / "ok.ctl", interval=0.05)
    state = StateStore(tmp_path / "state.json")
    writer = JsonlWriter(tmp_path / "events.jsonl")
    inflight: dict = {}

    with ProcessPollExecutor() as executor:
        process_poll_cycle([hung, ok], state, writer, executor, inflight)
        first_pid = inflight["hung_src"].future.pid
        _drive([hung, ok], state, writer, executor, inflight, seconds=1.2)
        assert tracker.get("hung_src").restarts >= 2, "a hung poll is killed and replaced, repeatedly"
        assert tracker.get("hung_src").consecutive_failures >= 2
        assert tracker.get("ok_src").last_success_ts is not None
        assert tracker.get("ok_src").consecutive_failures == 0
        # The first hung child is really gone (not just abandoned).
        assert not Path(f"/proc/{first_pid}").exists() or "zombie" in Path(f"/proc/{first_pid}/status").read_text()

        # The source recovers once it answers again, and the failure count resets.
        (tmp_path / "hung.ctl").write_text("ok:x", encoding="utf-8")
        assert _wait(lambda: (process_poll_cycle([hung, ok], state, writer, executor, inflight)
                              or tracker.get("hung_src").consecutive_failures == 0), seconds=3)

    restarts = _samples(registry, "watcher_poll_restarts_total")
    assert restarts["hung_src"] >= 2
    assert "ok_src" not in restarts
    timeouts = registry.render()
    assert 'watcher_poll_failures_total{reason="timeout",source="hung_src"}' in timeouts or \
        'watcher_poll_failures_total{source="hung_src",reason="timeout"}' in timeouts
    assert [e["item_id"] for e in _events(tmp_path / "events.jsonl")] == ["x"]


def test_backoff_doubles_and_caps(fleet, monkeypatch):
    _registry, tracker = fleet
    monkeypatch.setenv("WATCH_RESTART_BACKOFF_BASE_SECONDS", "5")
    monkeypatch.setenv("WATCH_RESTART_BACKOFF_MAX_SECONDS", "30")
    delays = [tracker.record_failure("s", reason="timeout", now=1000.0) - 1000.0 for _ in range(5)]
    assert delays == [5.0, 10.0, 20.0, 30.0, 30.0]
    assert not tracker.may_poll("s", now=1029.0)
    assert tracker.may_poll("s", now=1030.0)
    tracker.record_success("s", now=1031.0)
    assert tracker.get("s").consecutive_failures == 0 and tracker.may_poll("s", now=1031.0)


def test_no_duplicate_events_across_worker_restarts_and_process_restart(fleet, tmp_path, monkeypatch):
    monkeypatch.setenv("WATCH_POLL_TIMEOUT_SECONDS", "0.3")
    control = tmp_path / "src.ctl"
    watcher = ScriptedWatcher("src", control)
    state = StateStore(tmp_path / "state.json")
    writer = JsonlWriter(tmp_path / "events.jsonl")
    inflight: dict = {}
    with ProcessPollExecutor() as executor:
        control.write_text("ok:a", encoding="utf-8")
        assert _wait(lambda: process_poll_cycle([watcher], state, writer, executor, inflight)
                     or [e["item_id"] for e in _events(tmp_path / "events.jsonl")] == ["a"])
        control.write_text("hang", encoding="utf-8")
        _drive([watcher], state, writer, executor, inflight, seconds=0.6)
        assert heartbeat.tracker().get("src").restarts >= 1
        control.write_text("ok:a,b", encoding="utf-8")  # the source re-serves "a" after the restart
        assert _wait(lambda: process_poll_cycle([watcher], state, writer, executor, inflight)
                     or len(_events(tmp_path / "events.jsonl")) >= 2)
        _drive([watcher], state, writer, executor, inflight, seconds=0.2)
    assert [e["item_id"] for e in _events(tmp_path / "events.jsonl")] == ["a", "b"]
    # Attributes the poll changed in the child were applied in the parent.
    assert watcher.cursor == "b" and watcher.polls >= 2

    # A restarted watcher process rebuilds its dedup index from the log.
    restarted = JsonlWriter(tmp_path / "events.jsonl")
    assert restarted.append(_event("src", "a")) is False
    assert restarted.append(_event("src", "c")) is True


def test_crashed_poll_worker_counts_as_failure(fleet, tmp_path, monkeypatch):
    _registry, tracker = fleet
    monkeypatch.setenv("WATCH_POLL_TIMEOUT_SECONDS", "5")
    (tmp_path / "c.ctl").write_text("crash", encoding="utf-8")
    watcher = ScriptedWatcher("crashy", tmp_path / "c.ctl")
    state = StateStore(tmp_path / "state.json")
    writer = JsonlWriter(tmp_path / "events.jsonl")
    inflight: dict = {}
    with ProcessPollExecutor() as executor:
        process_poll_cycle([watcher], state, writer, executor, inflight)
        assert _wait(lambda: process_poll_cycle([watcher], state, writer, executor, inflight)
                     or (tracker.get("crashy") is not None and tracker.get("crashy").consecutive_failures >= 1))
    entry = tracker.get("crashy")
    assert entry.last_failure_reason == "error" and "exited with code 3" in (entry.last_error or "")


def test_warmup_runs_isolated_and_a_hung_warmup_is_killed(fleet, tmp_path, monkeypatch):
    monkeypatch.setenv("WATCH_POLL_TIMEOUT_SECONDS", "0.3")

    class HangingWarmup(ScriptedWatcher):
        def warmup(self, state):
            time.sleep(60)

    class GoodWarmup(ScriptedWatcher):
        def warmup(self, state):
            state.mark_seen(self.source_name, "w1")
            self.cursor = "w1"
            return [_event(self.source_name, "w1")]

    state = StateStore(tmp_path / "state.json")
    writer = JsonlWriter(tmp_path / "events.jsonl")
    good = GoodWarmup("good", tmp_path / "none.ctl")
    started = time.monotonic()
    with ProcessPollExecutor() as executor:
        warmup_watchers([HangingWarmup("stuck", tmp_path / "none.ctl"), good], state, writer, executor)
    assert time.monotonic() - started < 5
    assert [e["item_id"] for e in _events(tmp_path / "events.jsonl")] == ["w1"]
    assert state.is_seen("good", "w1") and good.cursor == "w1"


def test_isolation_mode_is_configurable():
    assert poll_isolation.isolation_mode({"WATCH_POLL_ISOLATION": "thread"}) == "thread"
    assert poll_isolation.isolation_mode({}) == "process"
    with pytest.raises(ValueError):
        poll_isolation.isolation_mode({"WATCH_POLL_ISOLATION": "bogus"})


# --------------------------------------------------------------------------- heartbeat and staleness


def test_heartbeat_metrics_and_file(fleet, tmp_path):
    registry, _ = fleet
    tracker = heartbeat.use_tracker(heartbeat.HeartbeatTracker(tmp_path / "hb" / "heartbeat.json", write_every_seconds=0))

    class W:
        source_name = "fed"
        interval_seconds = 60

    tracker.register([W()])
    tracker.record_success("fed", events=[_event("fed", "i1")], now=1000.0)
    tracker.record_failure("fed", reason="error", error="boom", now=1060.0)
    assert tracker.maybe_write(now=1061.0, force=True)
    document = json.loads((tmp_path / "hb" / "heartbeat.json").read_text(encoding="utf-8"))
    row = document["sources"]["fed"]
    assert row["last_success_ts"] == 1000.0 and row["last_item_id"] == "i1"
    assert row["consecutive_failures"] == 1 and row["last_error"] == "boom"
    assert _samples(registry, "watcher_consecutive_failures") == {"fed": 1.0}
    assert _samples(registry, "watcher_last_item_timestamp_seconds") == {"fed": 1000.0}
    assert tracker.stale_sources(now=1000.0 + 180) == []
    assert tracker.stale_sources(now=1000.0 + 181) == ["fed"]
    assert not list((tmp_path / "hb").glob(".*tmp*")), "atomic write leaves no temp file"


def test_heartbeat_cli_flags_stale_sources(tmp_path, capsys):
    now = time.time()
    path = tmp_path / "heartbeat.json"
    path.write_text(json.dumps({"generated_at": now, "started_at": now - 1000, "sources": {
        "fresh": {"interval_seconds": 60, "last_success_ts": now - 10},
        "dead": {"interval_seconds": 60, "last_success_ts": now - 200},
    }}), encoding="utf-8")
    assert heartbeat.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert re.search(r"dead\s+stale=true", out) and re.search(r"fresh\s+stale=false", out)


def _load_rules():
    yaml = pytest.importorskip("yaml")
    rules = yaml.safe_load((ROOT / "ops/alerts/watchers.rules.yml").read_text(encoding="utf-8"))
    tests = yaml.safe_load((ROOT / "ops/alerts/watchers.rules.test.yml").read_text(encoding="utf-8"))
    return rules, tests


def test_watcher_rules_reference_exported_metrics_runbooks_and_are_all_tested(fleet):
    registry, _ = fleet
    rules, tests = _load_rules()
    # Export every metric the watcher process serves.
    watcher_metrics.register_sources([type("W", (), {"source_name": "x", "interval_seconds": 60})()])
    heartbeat.tracker().record_restart("x")
    heartbeat.tracker().record_success("x", events=[_event("x", "1")])
    heartbeat.tracker().path = None
    heartbeat._gauges()["heartbeat"].set(1.0)
    exported = {line.split(" ")[2] for line in registry.render().splitlines() if line.startswith("# TYPE ")}
    exported |= {"process_start_time_seconds"}
    alerts = [rule for group in rules["groups"] for rule in group["rules"]]
    assert {rule["alert"] for rule in alerts} == {
        "WatcherSourceStale", "WatcherTopTierSourceStale", "WatcherSourceNeverSucceeded",
        "WatcherSourceFailing", "WatcherPollWorkerRestarts",
    }
    for rule in alerts:
        assert rule["labels"]["severity"] in {"warning", "critical"}
        assert (ROOT / rule["annotations"]["runbook_url"]).is_file()
        names = set(re.findall(r"\b((?:watcher|process)_[a-z_]+)\b", rule["expr"]))
        assert names and names <= exported, (rule["alert"], names - exported)
    tested = {case["alertname"] for test in tests["tests"] for case in test["alert_rule_test"]}
    assert tested == {rule["alert"] for rule in alerts}
    assert tests["rule_files"] == ["watchers.rules.yml"]

    # The watcher rules moved here; the main file must not define them twice.
    yaml = pytest.importorskip("yaml")
    main = yaml.safe_load((ROOT / "ops/alerts/agent-trader.rules.yml").read_text(encoding="utf-8"))
    main_alerts = {rule["alert"] for group in main["groups"] for rule in group["rules"]}
    assert not main_alerts & tested


def test_staleness_rules_fire_within_three_intervals():
    """The rule has no `for:` delay and compares against exactly three intervals."""
    rules, tests = _load_rules()
    by_name = {rule["alert"]: rule for group in rules["groups"] for rule in group["rules"]}
    for name in ("WatcherSourceStale", "WatcherTopTierSourceStale", "WatcherSourceNeverSucceeded"):
        assert "for" not in by_name[name], name
        assert re.search(r"3 \* max by \(instance, source\) \(watcher_poll_interval_seconds\)", by_name[name]["expr"])
    evaluation_interval = rules["groups"][0].get("interval", "1m")
    assert evaluation_interval == "15s"
    # The promtool test pins both sides of the boundary for a 60s source.
    cases = [(case["eval_time"], case["alertname"], bool(case["exp_alerts"]))
             for case in tests["tests"][0]["alert_rule_test"]]
    assert ("3m", "WatcherTopTierSourceStale", False) in cases
    assert ("3m15s", "WatcherTopTierSourceStale", True) in cases


def _stale_now(registry: MetricsRegistry, now: float) -> set[str]:
    """Evaluate the WatcherSourceStale / WatcherTopTierSourceStale condition on scraped values."""
    last = _samples(registry, "watcher_last_success_timestamp_seconds")
    interval = _samples(registry, "watcher_poll_interval_seconds")
    return {source for source, ts in last.items() if source in interval and now - ts > 3 * interval[source]}


def test_dead_source_raises_alert_within_three_poll_intervals(fleet, tmp_path, monkeypatch):
    """End to end: a source that dies after one success is flagged once three intervals pass, a live one never."""
    registry, tracker = fleet
    interval = 0.4
    monkeypatch.setenv("WATCH_POLL_TIMEOUT_SECONDS", "0.15")
    dead_ctl, live_ctl = tmp_path / "dead.ctl", tmp_path / "live.ctl"
    dead_ctl.write_text("ok:", encoding="utf-8")
    live_ctl.write_text("ok:", encoding="utf-8")
    dead = ScriptedWatcher("dead_src", dead_ctl, interval=interval)
    live = ScriptedWatcher("live_src", live_ctl, interval=interval)
    watcher_metrics.register_sources([dead, live])
    tracker.register([dead, live])
    state = StateStore(tmp_path / "state.json")
    writer = JsonlWriter(tmp_path / "events.jsonl")
    inflight: dict = {}
    with ProcessPollExecutor() as executor:
        assert _wait(lambda: process_poll_cycle([dead, live], state, writer, executor, inflight)
                     or tracker.get("dead_src").last_success_ts is not None)
        died_at = tracker.get("dead_src").last_success_ts
        dead_ctl.write_text("hang", encoding="utf-8")  # the source hangs from now on
        alert_at = None
        deadline = died_at + 6 * interval
        while time.time() < deadline:
            process_poll_cycle([dead, live], state, writer, executor, inflight)
            now = time.time()
            stale = _stale_now(registry, now)
            assert "live_src" not in stale
            if "dead_src" in stale and alert_at is None:
                alert_at = now
            if alert_at is None:
                assert now - died_at <= 3 * interval + 0.05 or "dead_src" in stale
            time.sleep(0.02)
    assert alert_at is not None, "dead source never reached the alert condition"
    # Fires once three intervals have passed, and not earlier.
    assert 3 * interval < alert_at - died_at <= 3 * interval + 0.2
    assert tracker.stale_sources(now=alert_at) == ["dead_src"]
    assert tracker.get("dead_src").restarts >= 1


# --------------------------------------------------------------------------- atomic state, bounded dedup


def test_state_save_is_atomic_when_replace_fails(tmp_path, monkeypatch):
    path = tmp_path / "state.json"
    store = StateStore(path)
    store.mark_seen("s", "1")
    store.save()
    before = path.read_bytes()
    store.mark_seen("s", "2")

    def broken_replace(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("watchers.common.os.replace", broken_replace)
    with pytest.raises(OSError):
        store.save()
    assert path.read_bytes() == before
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".state.json.tmp")]


def test_watchers_write_state_only_through_atomic_helpers():
    """No watcher module writes a file with a plain write_text / open('w') / json.dump.

    ``safe_fetch`` writes media through ``os.fdopen`` on a ``mkstemp`` file it then fsyncs and renames.
    """
    offenders = []
    for path in sorted((ROOT / "watchers").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for pattern in (r"\.write_text\(", r"\.write_bytes\(", r"json\.dump\(", r"(?<!fd)open\([^)]*['\"]w"):
            if re.search(pattern, text):
                offenders.append((path.name, pattern))
    assert offenders == []


def test_safe_fetch_fsyncs_media_before_rename():
    text = (ROOT / "watchers/safe_fetch.py").read_text(encoding="utf-8")
    save = text[text.index("def _save"):]
    assert save.index("os.fsync(") < save.index("os.replace(")


def test_bounded_key_index_caps_size_and_window():
    index = BoundedKeyIndex(max_keys=3, window_seconds=0)
    for key in "abcd":
        index.add(key)
    assert len(index) == 3 and "a" not in index and "d" in index
    index.add("b")  # touch moves it to the newest end
    index.add("e")
    assert "c" not in index and "b" in index
    windowed = BoundedKeyIndex(max_keys=10, window_seconds=60)
    windowed.add("old", seen_at=time.time() - 120)
    windowed.add("new")
    assert "old" not in windowed and "new" in windowed


def test_jsonl_writer_dedup_is_bounded_and_rebuilt_from_log(tmp_path, monkeypatch):
    monkeypatch.setenv("WATCH_DEDUP_MAX_KEYS", "3")
    path = tmp_path / "events.jsonl"
    writer = JsonlWriter(path)
    for item_id in ("1", "2", "3", "4"):
        assert writer.append(_event("s", item_id))
    assert len(writer._written_keys) == 3
    reloaded = JsonlWriter(path)
    assert len(reloaded._written_keys) == 3
    assert reloaded.append(_event("s", "4")) is False
    assert ("s", "1") not in reloaded._written_keys


# --------------------------------------------------------------------------- log rotation


def test_log_rotation_text_mode_tees_stdout_into_rotating_file(tmp_path, monkeypatch):
    from market_agent.ops import structured_logging
    from watchers.log_rotation import configure_log_rotation

    monkeypatch.setattr(structured_logging, "current_log_format", lambda: "text")
    original = sys.stdout
    log_path = tmp_path / "logs" / "watcher.log"
    handler = configure_log_rotation(env={"WATCH_LOG_FILE": str(log_path), "WATCH_LOG_MAX_BYTES": "400",
                                          "WATCH_LOG_BACKUP_COUNT": "2"})
    try:
        assert handler is not None
        for index in range(60):
            print(f"[poll] line {index:03d} " + "x" * 20)
    finally:
        sys.stdout = original
        handler.close()
    files = sorted(p.name for p in (tmp_path / "logs").iterdir())
    assert files == ["watcher.log", "watcher.log.1", "watcher.log.2"]
    assert all(p.stat().st_size <= 400 for p in (tmp_path / "logs").iterdir())
    assert "line 059" in log_path.read_text(encoding="utf-8")


def test_log_rotation_json_mode_uses_root_handler_and_is_off_by_default(tmp_path, monkeypatch):
    from market_agent.ops import structured_logging
    from watchers.log_rotation import configure_log_rotation

    assert configure_log_rotation(env={}) is None
    monkeypatch.setattr(structured_logging, "current_log_format", lambda: "json")
    handler = configure_log_rotation(env={"WATCH_LOG_FILE": str(tmp_path / "w.log")})
    try:
        assert handler in logging.getLogger().handlers
        logging.getLogger("watcher.test").warning("hello rotation")
        handler.flush()
        line = json.loads((tmp_path / "w.log").read_text(encoding="utf-8").splitlines()[-1])
        assert line["message"] == "hello rotation"
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
