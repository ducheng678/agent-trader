"""The clock market-data freshness is measured against.

Live runs measure a snapshot's age on the workflow clock at admission
(:class:`WorkflowMarketClock`). An evaluation case is a recorded moment: its
``task_input.as_of`` is when its data was current, so the evaluation executor
injects a :class:`FixedMarketClock` at that instant. The governed workflow has
no evaluation special case; it reads whichever clock it is given.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
import math
from typing import Protocol


class MarketClock(Protocol):
    """The clock market-data freshness is measured against."""

    def now(self) -> float: ...


@dataclass(frozen=True, slots=True)
class WorkflowMarketClock:
    """Live runs: freshness is measured on the workflow clock at admission."""

    clock: Callable[[], float]

    def now(self) -> float:
        return float(self.clock())


@dataclass(frozen=True, slots=True)
class FixedMarketClock:
    """A clock that reads one instant, e.g. an evaluation case's ``as_of``.

    Replaying a recorded case on the wall clock would make every snapshot look
    stale; the case's own ``as_of`` is the time its data was current. Nothing
    else about the run changes: deadlines, capabilities and audit still use
    the workflow clock.
    """

    epoch: float

    def __post_init__(self) -> None:
        if type(self.epoch) not in (int, float) or not math.isfinite(self.epoch):
            raise ValueError("market clock epoch must be finite")

    @classmethod
    def at(cls, as_of: str) -> FixedMarketClock:
        parsed = datetime.fromisoformat(str(as_of).replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("market clock as_of must carry a timezone")
        return cls(parsed.timestamp())

    def now(self) -> float:
        return float(self.epoch)


__all__ = ["FixedMarketClock", "MarketClock", "WorkflowMarketClock"]
