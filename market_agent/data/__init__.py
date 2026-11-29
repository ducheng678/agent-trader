"""Deterministic market-data tools for the governed workflow (AGT-02).

Every number a specialist may use comes from :class:`MarketSnapshot`, with a
``data_source`` and an ``as_of`` on each value. Indicator maths runs in code
(the same functions ``market_agent.charting`` uses), a second price source
cross-checks the mark, and staleness is enforced here, at the tool, rather
than by the prompt.
"""

from market_agent.data.grounding import evidence_number_pool, unsupported_numbers
from market_agent.data.snapshot import (
    MarketDataReader,
    MarketSnapshot,
    MarketSnapshotBuilder,
    SnapshotPolicy,
    SourcedValue,
    snapshot_from_context,
)

__all__ = [
    "MarketDataReader",
    "MarketSnapshot",
    "MarketSnapshotBuilder",
    "SnapshotPolicy",
    "SourcedValue",
    "evidence_number_pool",
    "snapshot_from_context",
    "unsupported_numbers",
]
