import os
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from market_agent.logging_utils import log_event, print_line
from market_agent.ops import structured_logging, watcher_metrics

from .aaa_watcher import build_aaa_watchers
from .adp_watcher import build_adp_watchers
from .axios_watcher import build_axios_watchers
from .bls_watcher import build_bls_watchers
from .bloomberg_watcher import build_bloomberg_watchers
from .census_retail_watcher import build_census_retail_watchers
from .coindesk_watcher import build_coindesk_watchers
from .common import EVENTS_PATH, OUTPUT_ROOT, REQUEST_TIMEOUT, STATE_PATH, JsonlWriter, StateStore, now_iso, poll_deadline, print_event
from .conference_board_watcher import build_conference_board_watchers
from .dol_watcher import build_dol_watchers
from .factbase_watcher import build_factbase_watchers
from .fars_watcher import build_fars_watchers
from .fed_watcher import build_fed_watchers
from . import heartbeat as _heartbeat
from .log_rotation import configure_log_rotation
from .poll_isolation import ProcessPollExecutor, changed_attributes, isolation_mode, simple_attributes
from .irna_watcher import build_irna_watchers
from .mni_watcher import build_mni_watchers
from .nyt_watcher import build_nyt_watchers
from .reuters_watcher import build_reuters_watchers
from .sec_watcher import build_sec_watchers
from .spglobal_pmi_watcher import build_spglobal_pmi_watchers
from .schwab_watcher import build_schwab_watchers
from .treasury_watcher import build_treasury_watchers
from .truth_social_watcher import build_truth_social_watchers
from .white_house_watcher import build_white_house_watchers
from .wsj_watcher import build_wsj_watchers

def _build_watchers_safe(label: str, builder):
    try:
        return builder()
    except Exception as e:
        print_line(f"[ERROR] watcher factory failed for {label}: {e}")
        return []


def build_watchers():
    return [
        *_build_watchers_safe("truth_social", build_truth_social_watchers),
        *_build_watchers_safe("white_house", build_white_house_watchers),
        *_build_watchers_safe("aaa", build_aaa_watchers),
        *_build_watchers_safe("adp", build_adp_watchers),
        *_build_watchers_safe("fed", build_fed_watchers),
        *_build_watchers_safe("sec", build_sec_watchers),
        *_build_watchers_safe("dol", build_dol_watchers),
        *_build_watchers_safe("bls", build_bls_watchers),
        *_build_watchers_safe("census_retail", build_census_retail_watchers),
        *_build_watchers_safe("treasury", build_treasury_watchers),
        *_build_watchers_safe("conference_board", build_conference_board_watchers),
        *_build_watchers_safe("spglobal_pmi", build_spglobal_pmi_watchers),
        *_build_watchers_safe("schwab", build_schwab_watchers),
        *_build_watchers_safe("coindesk", build_coindesk_watchers),
        *_build_watchers_safe("axios", build_axios_watchers),
        *_build_watchers_safe("factbase", build_factbase_watchers),
        *_build_watchers_safe("mni", build_mni_watchers),
        *_build_watchers_safe("fars", build_fars_watchers),
        *_build_watchers_safe("irna", build_irna_watchers),
        *_build_watchers_safe("bloomberg", build_bloomberg_watchers),
        *_build_watchers_safe("reuters", build_reuters_watchers),
        *_build_watchers_safe("nyt", build_nyt_watchers),
        *_build_watchers_safe("wsj", build_wsj_watchers),
    ]


@dataclass
class PollOutcome:
    events: list[Any]
    source_state: dict[str, Any]
    # Plain-data watcher attributes the poll changed (cursors, timestamps). A
    # poll that ran in a child process hands them back for the parent to apply.
    watcher_updates: dict[str, Any] = field(default_factory=dict)


@dataclass
class PollTask:
    watcher: Any
    future: Future
    started_monotonic: float
    timeout_seconds: float
    timed_out: bool = False


def _source_timeout_env_key(source_name: str) -> str:
    base = source_name.split(":", 1)[0]
    return f"{re.sub(r'[^A-Za-z0-9]+', '_', base).upper()}_POLL_TIMEOUT_SECONDS"


def get_poll_timeout_seconds(watcher: Any) -> float:
    source_key = _source_timeout_env_key(watcher.source_name)
    raw_value = os.getenv(source_key, os.getenv("WATCH_POLL_TIMEOUT_SECONDS", str(REQUEST_TIMEOUT)))
    timeout_seconds = float(raw_value)
    if timeout_seconds <= 0:
        raise ValueError(f"Poll timeout for {watcher.source_name} must be > 0 seconds")
    return timeout_seconds


def get_max_poll_workers(watcher_count: int) -> int:
    configured = int(os.getenv("WATCH_MAX_POLL_WORKERS", "0") or "0")
    if configured > 0:
        return max(1, configured)
    return max(1, watcher_count)


def _run_warmup_once(watcher: Any, state: StateStore, timeout_seconds: float) -> PollOutcome:
    local_state = state.fork()
    before = simple_attributes(watcher)
    with poll_deadline(timeout_seconds):
        events = watcher.warmup(local_state) or []
    return PollOutcome(
        events=list(events),
        source_state=local_state.export_source_state(watcher.source_name),
        watcher_updates=changed_attributes(before, simple_attributes(watcher)),
    )


def _apply_warmup_outcome(watcher: Any, outcome: PollOutcome, state: StateStore, writer: JsonlWriter) -> None:
    _apply_watcher_updates(watcher, outcome.watcher_updates)
    state.apply_source_state(watcher.source_name, outcome.source_state)
    for event in outcome.events:
        if writer.append(event):
            announce_event(event)
    state.save()


def warmup_watchers(watch_list, state: StateStore, writer: JsonlWriter, executor: Any = None) -> None:
    """Warm every source up. With a process executor each warmup runs in a child that is killed at its deadline."""
    if not isinstance(executor, ProcessPollExecutor):
        for watcher in watch_list:
            try:
                warmup_events = watcher.warmup(state) or []
                for event in warmup_events:
                    if writer.append(event):
                        announce_event(event)
                state.save()
            except Exception as e:
                print_line(f"[ERROR] warmup failed for {watcher.source_name}: {e}")
        return

    pending = []
    for watcher in watch_list:
        timeout_seconds = get_poll_timeout_seconds(watcher)
        future = executor.submit(_run_warmup_once, watcher, state, timeout_seconds)
        pending.append((watcher, future, time.monotonic() + timeout_seconds))
    for watcher, future, deadline in pending:
        try:
            outcome = future.result(timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError as e:
            future.kill("warmup deadline passed")
            print_line(f"[ERROR] warmup timed out for {watcher.source_name}: {e}; worker killed")
            continue
        except Exception as e:
            print_line(f"[ERROR] warmup failed for {watcher.source_name}: {e}")
            continue
        _apply_warmup_outcome(watcher, outcome, state, writer)


def announce_event(event: Any) -> None:
    """Report a newly appended event: the legacy block in text mode, one JSON line in json mode.

    The trace ID is derived from source and item ID, so the trader computes the
    same one when it reads the event (``structured_logging.ensure_event_trace_id``).
    """
    if structured_logging.current_log_format() != "json":
        print_event(event)
        return
    trace_id = structured_logging.event_trace_id(event)
    with structured_logging.bind_trace_id(trace_id):
        log_event(
            "watcher_event_emitted",
            message=f"[{getattr(event, 'source', '')}] {getattr(event, 'title', '')}",
            source=getattr(event, "source", ""),
            item_id=getattr(event, "item_id", ""),
            title=getattr(event, "title", ""),
            url=getattr(event, "url", ""),
            published_at=getattr(event, "published_at", None),
            category=getattr(event, "category", None),
            attachments=len(getattr(event, "attachments", None) or []),
        )


def _run_poll_once(watcher: Any, state: StateStore, timeout_seconds: float) -> PollOutcome:
    local_state = state.fork()
    before = simple_attributes(watcher)
    with poll_deadline(timeout_seconds):
        events = watcher.poll(local_state)
    return PollOutcome(
        events=list(events or []),
        source_state=local_state.export_source_state(watcher.source_name),
        watcher_updates=changed_attributes(before, simple_attributes(watcher)),
    )


def _submit_ready_poll_tasks(watch_list, state: StateStore, executor: Any, inflight: dict[str, PollTask], *, now_ts: float, now_monotonic: float) -> None:
    beats = _heartbeat.tracker()
    capacity = getattr(executor, "max_workers", None)
    for watcher in watch_list:
        if watcher.source_name in inflight:
            continue
        if not watcher.should_poll(now_ts):
            continue
        if not beats.may_poll(watcher.source_name, now_ts):
            continue  # restart backoff after a failed or hung poll
        if capacity and len(inflight) >= capacity:
            break
        timeout_seconds = get_poll_timeout_seconds(watcher)
        future = executor.submit(_run_poll_once, watcher, state, timeout_seconds)
        inflight[watcher.source_name] = PollTask(
            watcher=watcher,
            future=future,
            started_monotonic=now_monotonic,
            timeout_seconds=timeout_seconds,
        )


def _finalize_poll_task(task: PollTask, state: StateStore, writer: JsonlWriter) -> None:
    source_name = task.watcher.source_name
    duration = max(0.0, time.monotonic() - task.started_monotonic)
    if task.timed_out:
        # The failure was counted when the deadline passed; only drain the result.
        try:
            task.future.result()
        except Exception:
            pass
        return

    try:
        outcome = task.future.result()
    except Exception as e:
        task.watcher.last_poll_at = time.time()
        watcher_metrics.record_poll_failure(source_name, duration, reason="error")
        until = _heartbeat.tracker().record_failure(source_name, reason="error", error=f"{type(e).__name__}: {e}")
        print_line(f"[ERROR] polling failed for {source_name}: {e} (next attempt not before {until:.0f})")
        return

    _apply_watcher_updates(task.watcher, outcome.watcher_updates)
    task.watcher.last_poll_at = max(float(getattr(task.watcher, "last_poll_at", 0.0) or 0.0), time.time())
    state.apply_source_state(source_name, outcome.source_state)
    emitted: list[Any] = []
    for event in outcome.events:
        if writer.append(event):
            emitted.append(event)
            announce_event(event)
    state.save()
    watcher_metrics.record_poll_success(source_name, duration, len(emitted))
    _heartbeat.tracker().record_success(source_name, events=emitted)


def _apply_watcher_updates(watcher: Any, updates: dict[str, Any]) -> None:
    for name, value in (updates or {}).items():
        try:
            setattr(watcher, name, value)
        except Exception:
            continue


def _reap_completed_poll_tasks(inflight: dict[str, PollTask], state: StateStore, writer: JsonlWriter) -> None:
    completed_sources = [source_name for source_name, task in inflight.items() if task.future.done()]
    for source_name in completed_sources:
        task = inflight.pop(source_name)
        _finalize_poll_task(task, state, writer)


def _mark_timed_out_poll_tasks(inflight: dict[str, PollTask], *, now_monotonic: float) -> None:
    for task in inflight.values():
        if task.timed_out or task.future.done():
            continue
        if (now_monotonic - task.started_monotonic) < task.timeout_seconds:
            continue
        task.timed_out = True
        source_name = task.watcher.source_name
        task.watcher.last_poll_at = time.time()
        watcher_metrics.record_poll_failure(source_name, now_monotonic - task.started_monotonic, reason="timeout")
        beats = _heartbeat.tracker()
        until = beats.record_failure(source_name, reason="timeout", error=f"no result after {task.timeout_seconds:.1f}s")
        kill = getattr(task.future, "kill", None)
        if callable(kill) and kill(f"{source_name} poll exceeded {task.timeout_seconds:.1f}s"):
            # The hung worker is gone; the next poll forks a fresh one after the backoff.
            beats.record_restart(source_name)
            print_line(
                f"[ERROR] polling timed out for {source_name} after {task.timeout_seconds:.1f}s; "
                f"worker killed, restart not before {until:.0f}"
            )
        else:
            print_line(f"[ERROR] polling timed out for {source_name} after {task.timeout_seconds:.1f}s")


def process_poll_cycle(
    watch_list,
    state: StateStore,
    writer: JsonlWriter,
    executor: Any,
    inflight: dict[str, PollTask],
    *,
    now_ts: float | None = None,
    now_monotonic: float | None = None,
) -> None:
    now_ts = time.time() if now_ts is None else now_ts
    now_monotonic = time.monotonic() if now_monotonic is None else now_monotonic
    _reap_completed_poll_tasks(inflight, state, writer)
    _mark_timed_out_poll_tasks(inflight, now_monotonic=now_monotonic)
    _reap_completed_poll_tasks(inflight, state, writer)  # a killed worker frees its slot at once
    _submit_ready_poll_tasks(watch_list, state, executor, inflight, now_ts=now_ts, now_monotonic=now_monotonic)
    watcher_metrics.record_cycle(len(inflight))
    _heartbeat.tracker().maybe_write(now_ts)


def make_poll_executor(watcher_count: int) -> Any:
    """Process isolation by default (a hung poll can be killed); ``WATCH_POLL_ISOLATION=thread`` restores threads."""
    max_workers = get_max_poll_workers(watcher_count)
    if isolation_mode() == "process":
        return ProcessPollExecutor(max_workers=max_workers)
    return ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="watch-free-sources")


def main() -> None:
    structured_logging.configure_process_logging("watcher")
    log_file = configure_log_rotation("watcher")
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    state = StateStore(STATE_PATH)
    writer = JsonlWriter(EVENTS_PATH)
    watch_list = build_watchers()
    watcher_metrics.register_sources(watch_list)
    beats = _heartbeat.use_tracker(_heartbeat.HeartbeatTracker(_heartbeat.default_heartbeat_path()))
    beats.register(watch_list)
    status = watcher_metrics.start_watcher_status_server()

    print_line(f"[{now_iso()}] starting modular free-source watcher stack")
    print_line(f"[startup] output_dir   : {OUTPUT_ROOT.resolve()}")
    print_line(f"[startup] events_jsonl : {EVENTS_PATH.resolve()}")
    print_line(f"[startup] state_json   : {STATE_PATH.resolve()}")
    print_line(f"[startup] watcher_count: {len(watch_list)}")
    print_line(f"[startup] status_url   : {status.url if status else 'disabled'}")
    print_line(f"[startup] heartbeat    : {beats.path}")
    print_line(f"[startup] isolation    : {isolation_mode()}")
    print_line(f"[startup] log_file     : {log_file.baseFilename if log_file else 'stdout only'}")
    for watcher in watch_list:
        print_line(f"  - {watcher.source_name}  (interval={watcher.interval_seconds}s)")

    inflight: dict[str, PollTask] = {}
    with make_poll_executor(len(watch_list)) as executor:
        warmup_watchers(watch_list, state, writer, executor)
        print_line("[startup] warmup complete; entering polling loop")
        while True:
            process_poll_cycle(watch_list, state, writer, executor, inflight)
            time.sleep(1)


if __name__ == "__main__":
    main()
