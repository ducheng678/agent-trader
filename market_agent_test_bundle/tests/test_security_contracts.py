from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from market_agent.security import drills
from market_agent.security.verdicts import SecurityVerdict, coerce_verdict, fail_closed


def test_verdict_validates_and_ids_are_stable():
    a = SecurityVerdict(subject_id="ev1", stage="ingest", action="allow", risk_score=0.1)
    b = SecurityVerdict(subject_id="ev1", stage="ingest", action="allow", risk_score=0.1)
    assert a.verdict_id == b.verdict_id and a.proceeds
    with pytest.raises(ValueError):
        SecurityVerdict(subject_id="ev1", stage="ingest", action="grant", risk_score=0.1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SecurityVerdict(subject_id="ev1", stage="ingest", action="sanitize", risk_score=0.5)


def test_missing_or_malformed_verdicts_block():
    assert coerce_verdict(None, subject_id="x", stage="action").action == "block"
    assert coerce_verdict({"action": "escalate"}, subject_id="x", stage="action").action == "block"
    assert fail_closed("x", "memory", "timeout").proceeds is False


def test_drill_registry_round_trip_expiry_and_fail_closed(tmp_path):
    path = tmp_path / "drills.json"
    now = datetime(2026, 11, 28, tzinfo=timezone.utc)
    assert drills.is_drill("t1", path=path, now=now) is False
    drills.register("t1", ttl_seconds=60, path=path, now=now)
    assert drills.is_drill("t1", path=path, now=now) is True
    assert drills.is_drill("t1", path=path, now=now + timedelta(seconds=61)) is False
    path.write_text("{broken")
    assert drills.is_drill("anything", path=path, now=now) is True
