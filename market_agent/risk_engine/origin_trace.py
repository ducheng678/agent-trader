"""Originating trace of a plan or session (SEC-18): stamped once, bound for every later step."""

import contextlib
from typing import Any, Iterator, Optional

from market_agent.ops import structured_logging

# Originating trace (SEC-18): a playbook, position-management, pending-entry or
# risk session remembers the trace of the event (or decision) that created it,
# and every later step of that plan runs under it. A drill-triggered plan
# therefore stays bound to the drill trace when it executes from the main
# loop, and the executor refuses it; a plan with no trace has none to bind, so
# strict mode refuses its risk increases as untraced.
ORIGIN_TRACE_ATTR = "origin_trace_id"


def origin_trace_of(obj: Any) -> str:
    try:
        return str(getattr(obj, ORIGIN_TRACE_ATTR, "") or "")
    except Exception:
        return ""


def stamp_origin_trace(obj: Any, trace_id: Optional[str] = None) -> None:
    """Record the trace bound now (or ``trace_id``) on ``obj``, keeping an existing one."""
    if obj is None or origin_trace_of(obj):
        return
    value = str(trace_id if trace_id is not None else structured_logging.get_trace_id() or "")
    if not value:
        return
    try:
        setattr(obj, ORIGIN_TRACE_ATTR, value)
    except Exception:
        return


@contextlib.contextmanager
def bound_origin_trace(*objs: Any) -> Iterator[str]:
    """Bind the first originating trace found on ``objs``; bind nothing (never a new ID) when none has one."""
    for obj in objs:
        trace_id = origin_trace_of(obj)
        if trace_id:
            with structured_logging.bind_trace_id(trace_id) as value:
                yield value
            return
    yield structured_logging.get_trace_id()
