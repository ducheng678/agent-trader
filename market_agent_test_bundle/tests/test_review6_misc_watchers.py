"""Review 6: forked poll children survive locks held at the fork, die with their parent, and hand back
datetimes and Decimals (anything they cannot hand back is logged and counted)."""

from __future__ import annotations

import datetime as dt
import logging
import os
import subprocess
import sys
import textwrap
import threading
import time
from decimal import Decimal
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_agent import logging_utils  # noqa: E402
from market_agent.ops import structured_logging, watcher_metrics  # noqa: E402
from market_agent.ops.metrics import MetricsRegistry  # noqa: E402
from watchers import poll_isolation  # noqa: E402
from watchers.common import StateStore  # noqa: E402
from watchers.poll_isolation import ProcessPollExecutor, changed_attributes, simple_attributes  # noqa: E402

pytestmark = pytest.mark.skipif(
    "fork" not in __import__("multiprocessing").get_all_start_methods(), reason="process isolation needs fork"
)


def _hold(lock, held: threading.Event, release: threading.Event) -> threading.Thread:
    def run() -> None:
        with lock:
            held.set()
            release.wait(30)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    assert held.wait(5)
    return thread


def _poll_that_prints_and_uses_state(state: StateStore) -> str:
    logging_utils.print_line("[child] polling")
    logging_utils.log_event("child_event", value=1)
    local = state.fork()  # takes the state store's lock
    local.mark_seen("src", "item-1")
    logging.getLogger("watchers.test").warning("child warning")
    return "done"


def test_locks_held_by_parent_threads_at_the_fork_do_not_deadlock_the_child(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("LOG_FORMAT", "text")  # print_line takes _PRINT_LINE_LOCK
    assert structured_logging.current_log_format() == "text"
    state = StateStore(tmp_path / "state.json")
    release = threading.Event()
    holders = []
    try:
        for lock in (logging_utils._PRINT_LINE_LOCK, state._lock, structured_logging._emit_lock):
            holders.append(_hold(lock, threading.Event(), release))
        with ProcessPollExecutor() as executor:
            future = executor.submit(_poll_that_prints_and_uses_state, state)
            # The child finishes although every lock it needs was held at the fork.
            future.process.join(timeout=10)
            assert future.process.exitcode == 0, "poll child deadlocked on a lock held at the fork"
            release.set()
            assert future.result(timeout=5) == "done"
        # The child printed nothing itself; the parent replayed its captured output.
        assert "[child] polling" in future.output
        assert "[child] polling" in capsys.readouterr().out
    finally:
        release.set()
        for thread in holders:
            thread.join(5)


def test_registered_locks_are_reinitialised_in_the_child():
    lock = poll_isolation.register_fork_lock(threading.Lock())
    lock.acquire()
    try:
        read, write = os.pipe()
        pid = os.fork()
        if pid == 0:  # child: the at-fork hook already ran
            ok = lock.acquire(timeout=1)
            os.write(write, b"1" if ok else b"0")
            os._exit(0)
        os.close(write)
        assert os.read(read, 1) == b"1"
        os.waitpid(pid, 0)
        os.close(read)
    finally:
        lock.release()


_ORPHAN_SCRIPT = textwrap.dedent("""
    import sys, threading, time
    sys.path.insert(0, {root!r})
    from watchers.poll_isolation import ProcessPollExecutor

    def hang():
        time.sleep(120)

    executor = ProcessPollExecutor()
    holder = {{}}
    def submit():
        holder["future"] = executor.submit(hang)
    if {from_thread!r}:
        thread = threading.Thread(target=submit)
        thread.start()
        thread.join()
    else:
        submit()
    print(holder["future"].pid, flush=True)
    time.sleep(120)
""")


def _alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("State:"):
                    return "Z" not in line.split(":", 1)[1]
    except FileNotFoundError:
        return False
    return True


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="checks /proc")
@pytest.mark.parametrize("from_thread", [False, True], ids=["pdeathsig", "parent_pid_watch"])
def test_a_hung_child_dies_when_its_parent_is_sigkilled(from_thread):
    parent = subprocess.Popen([sys.executable, "-c", _ORPHAN_SCRIPT.format(root=str(ROOT), from_thread=from_thread)],
                              stdout=subprocess.PIPE, text=True)
    try:
        child_pid = int(parent.stdout.readline().strip())
        assert _alive(child_pid)
        parent.kill()
        parent.wait(10)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and _alive(child_pid):
            time.sleep(0.05)
        assert not _alive(child_pid), "the poll child outlived its SIGKILLed parent"
    finally:
        if parent.poll() is None:
            parent.kill()
        parent.stdout.close()


def test_set_parent_death_signal_is_a_noop_off_linux(monkeypatch):
    monkeypatch.setattr(poll_isolation.sys, "platform", "darwin")
    assert poll_isolation.set_parent_death_signal() is False


class Cached:
    def __init__(self) -> None:
        self.when = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        self.day = dt.date(2026, 1, 1)
        self.price = Decimal("1.25")
        self.by_time = {"a": dt.datetime(2026, 1, 1)}
        self.small = list(range(10))
        self.big = list(range(poll_isolation._MAX_SIMPLE_ITEMS + 1))
        self.odd = [object()]
        self.session = object()  # not data: skipped quietly


def test_simple_attributes_copies_dates_and_decimals_and_reports_what_it_drops(caplog):
    registry = MetricsRegistry()
    watcher_metrics.use_registry(registry)
    poll_isolation._warned_not_copied.clear()
    try:
        watcher = Cached()
        with caplog.at_level(logging.WARNING, logger="watchers.poll_isolation"):
            snapshot = simple_attributes(watcher)
            simple_attributes(watcher)  # warned once per attribute, counted every time
        assert snapshot["when"] == watcher.when and snapshot["day"] == watcher.day
        assert snapshot["price"] == Decimal("1.25") and snapshot["by_time"] == watcher.by_time
        assert "big" not in snapshot and "odd" not in snapshot and "session" not in snapshot
        warnings = [record.getMessage() for record in caplog.records]
        assert sum("Cached.big" in text and "too_large" in text for text in warnings) == 1
        assert sum("Cached.odd" in text and "unsupported_type" in text for text in warnings) == 1
        assert not any("session" in text for text in warnings)
        rendered = registry.render()
        assert 'watcher_attributes_not_copied_total{reason="too_large"} 2' in rendered
        assert 'watcher_attributes_not_copied_total{reason="unsupported_type"} 2' in rendered
    finally:
        watcher_metrics.use_registry(MetricsRegistry())


def _poll_that_updates_a_datetime(watcher: Cached):
    before = simple_attributes(watcher)
    watcher.when = dt.datetime(2026, 6, 1, tzinfo=dt.timezone.utc)
    watcher.big.append(1)
    return changed_attributes(before, simple_attributes(watcher))


def test_child_hands_back_datetimes_and_the_parent_counts_what_it_could_not():
    registry = MetricsRegistry()
    watcher_metrics.use_registry(registry)
    poll_isolation._warned_not_copied.clear()
    try:
        with ProcessPollExecutor() as executor:
            updates = executor.submit(_poll_that_updates_a_datetime, Cached()).result(timeout=10)
        assert updates == {"when": dt.datetime(2026, 6, 1, tzinfo=dt.timezone.utc)}
        # Counted in the parent (the child's own metrics die with it).
        assert 'watcher_attributes_not_copied_total{reason="too_large"}' in registry.render()
    finally:
        watcher_metrics.use_registry(MetricsRegistry())
