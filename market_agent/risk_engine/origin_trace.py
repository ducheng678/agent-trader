"""Originating trace of a plan or session (SEC-18): stamped once, bound for every later step.

The origin also carries the time of the event that caused it (SAFE-01 event
age): :func:`bind_event_time` binds it while an event-triggered decision runs,
and the gateway's pre-trade guard refuses a risk increase whose event is older
than ``max_event_age_seconds`` (or whose event time is unknown).

The order context (:func:`bound_order_context`) carries what the gateway needs
to check and identify one risk-increasing order: the intent id (from which the
client order id is derived), the leg index, the planned stop and entry, and
whether the order is an explicit hedge.
"""

import contextlib
import contextvars
import math
from dataclasses import dataclass, replace
from typing import Any, Iterator, Mapping, Optional

from market_agent.ops import structured_logging

# Originating trace (SEC-18): a playbook, position-management, pending-entry or
# risk session remembers the trace of the event (or decision) that created it,
# and every later step of that plan runs under it. A drill-triggered plan
# therefore stays bound to the drill trace when it executes from the main
# loop, and the executor refuses it; a plan with no trace has none to bind, so
# strict mode refuses its risk increases as untraced.
ORIGIN_TRACE_ATTR = "origin_trace_id"
# Epoch seconds of the originating event (None when the origin had no event).
ORIGIN_EVENT_TIME_ATTR = "origin_event_time"

# Event-time fields in order of preference: when the event happened, then
# when a watcher first saw it (some sources publish no usable timestamp).
_EVENT_TIME_FIELDS = ("published_at", "event_timestamp", "timestamp", "seen_at")


@dataclass(frozen=True)
class OriginEvent:
    """The event behind the decision now running.

    ``triggered`` is True only while the decision that the event triggered is
    being made and executed (the decision pipeline binds it); a later plan
    step that runs under the same origin carries the time for the record but
    is not an event-triggered decision, so its event age is not checked.
    ``event_time`` is None when the event carried no parseable time.
    """

    event_time: Optional[float]
    triggered: bool = True


_origin_event: contextvars.ContextVar[Optional[OriginEvent]] = contextvars.ContextVar(
    "market_agent_origin_event", default=None
)


def _epoch_seconds(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        if not math.isfinite(number) or number <= 0:
            return None
        # Millisecond epochs are common in watcher payloads.
        return number / 1000.0 if number > 1e11 else number
    text = str(value or "").strip()
    if not text:
        return None
    try:
        return _epoch_seconds(float(text))
    except ValueError:
        pass
    from market_agent.events import parse_utc_iso

    parsed = parse_utc_iso(text)
    return parsed.timestamp() if parsed is not None else None


def event_time_of(event: Any) -> Optional[float]:
    """Epoch seconds of ``event`` (published time, else watcher seen time); None when unknown."""
    if not isinstance(event, Mapping):
        return None
    raw = event.get("raw")
    sources = [event, raw] if isinstance(raw, Mapping) else [event]
    for name in _EVENT_TIME_FIELDS:
        for source in sources:
            value = _epoch_seconds(source.get(name))
            if value is not None:
                return value
    return None


def current_origin_event() -> Optional[OriginEvent]:
    return _origin_event.get()


def current_event_time() -> Optional[float]:
    origin = _origin_event.get()
    return origin.event_time if origin is not None else None


@contextlib.contextmanager
def bind_event_time(event_time: Optional[float], *, triggered: bool = True) -> Iterator[OriginEvent]:
    """Bind the originating event's time for the block (``None``: the event has no usable time)."""
    value = _epoch_seconds(event_time)
    origin = OriginEvent(event_time=value, triggered=bool(triggered))
    token = _origin_event.set(origin)
    try:
        yield origin
    finally:
        _origin_event.reset(token)


def bind_event(event: Any) -> "contextlib.AbstractContextManager[Any]":
    """Bind the time of ``event`` for an event-triggered decision; nothing when there is no event."""
    if not isinstance(event, Mapping):
        return contextlib.nullcontext()
    return bind_event_time(event_time_of(event), triggered=True)


def origin_trace_of(obj: Any) -> str:
    try:
        return str(getattr(obj, ORIGIN_TRACE_ATTR, "") or "")
    except Exception:
        return ""


def origin_event_time_of(obj: Any) -> Optional[float]:
    try:
        return _epoch_seconds(getattr(obj, ORIGIN_EVENT_TIME_ATTR, None))
    except Exception:
        return None


def stamp_origin_trace(obj: Any, trace_id: Optional[str] = None, event_time: Optional[float] = None) -> None:
    """Record the trace bound now (or ``trace_id``) on ``obj``, keeping an existing one.

    The event time bound now (or ``event_time``) is recorded with it.
    """
    if obj is None or origin_trace_of(obj):
        return
    value = str(trace_id if trace_id is not None else structured_logging.get_trace_id() or "")
    if not value:
        return
    try:
        setattr(obj, ORIGIN_TRACE_ATTR, value)
    except Exception:
        return
    stamped_time = _epoch_seconds(event_time) if event_time is not None else (
        current_event_time() if trace_id is None else None
    )
    if stamped_time is not None:
        try:
            setattr(obj, ORIGIN_EVENT_TIME_ATTR, stamped_time)
        except Exception:
            return


@contextlib.contextmanager
def bound_origin_trace(*objs: Any) -> Iterator[str]:
    """Bind the first originating trace found on ``objs``; bind nothing (never a new ID) when none has one.

    Its event time, when stamped, is bound for the record (not as an
    event-triggered decision, see :class:`OriginEvent`).
    """
    for obj in objs:
        trace_id = origin_trace_of(obj)
        if trace_id:
            event_time = origin_event_time_of(obj)
            with structured_logging.bind_trace_id(trace_id) as value:
                if event_time is None or current_origin_event() is not None:
                    yield value
                else:
                    with bind_event_time(event_time, triggered=False):
                        yield value
            return
    yield structured_logging.get_trace_id()


# --------------------------------------------------------------------------- order context


@dataclass(frozen=True)
class OrderContext:
    """What the gateway knows about the risk-increasing order it is asked to place.

    ``intent_id`` names the decision (blueprint 3.4 ``TradeIntent.intent_id``);
    the client order id of each leg is derived from it, so a retried intent
    reuses its client order ids. ``stop_price`` and ``entry_price`` are the
    planned levels (the guard checks the planned loss from them). ``hedge``
    marks an explicit hedge leg (the funding bot), which may increase risk
    without a stop of its own.
    """

    intent_id: str = ""
    leg: int = 0
    stop_price: Optional[float] = None
    entry_price: Optional[float] = None
    hedge: bool = False


_order_context: contextvars.ContextVar[OrderContext] = contextvars.ContextVar(
    "market_agent_order_context", default=OrderContext()
)


def current_order_context() -> OrderContext:
    return _order_context.get()


def _positive(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


@contextlib.contextmanager
def bound_order_context(
    *,
    intent_id: Optional[str] = None,
    leg: Optional[int] = None,
    stop_price: Any = None,
    entry_price: Any = None,
    hedge: Optional[bool] = None,
) -> Iterator[OrderContext]:
    """Bind order context for the block; unset arguments keep the enclosing context's values.

    A non-positive or malformed stop or entry counts as not given (the
    enclosing value, if any, stays).
    """
    current = _order_context.get()
    updated = replace(
        current,
        intent_id=str(intent_id).strip() if intent_id is not None else current.intent_id,
        leg=max(0, int(leg)) if leg is not None else current.leg,
        stop_price=_positive(stop_price) or current.stop_price,
        entry_price=_positive(entry_price) or current.entry_price,
        hedge=bool(hedge) if hedge is not None else current.hedge,
    )
    token = _order_context.set(updated)
    try:
        yield updated
    finally:
        _order_context.reset(token)
