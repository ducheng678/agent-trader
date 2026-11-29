"""AGT-02: sourced market snapshot, cross-check, staleness and numeric grounding."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

from market_agent.backend.settings import BackendSettings
from market_agent.charting import _build_chart_summary_record
from market_agent.data import MarketSnapshot, MarketSnapshotBuilder, SnapshotPolicy, SourcedValue, snapshot_from_context
from market_agent.data.grounding import unsupported_numbers
from market_agent.data.snapshot import CLAIM_LIMIT
from market_agent.evaluation import faults
from market_agent.evaluation.node_fakes import FakeClock, MemoryAudit, ReferenceResponder, ScriptedTransport, build_driver
from market_agent.evaluation.nodes import NODE_FIXTURE, NodeHarness
from market_agent.workflow_contracts import Action, ReportStatus, TaskType
from market_agent.workflow_graph import CoordinatedWorkflow
from market_agent.workflow_production_application import ProductionDependencies, ProductionWorkflowApplication

NOW = 1_800_000_000.0
HOUR = 3600.0


def _candles(count: int, interval: float, start_price: float, step: float, *, end: float = NOW) -> list[dict]:
    rows = []
    for index in range(count):
        opened = end - (count - index) * interval
        price = start_price + index * step
        rows.append({"t": int(opened * 1000), "o": price, "h": price * 1.01, "l": price * 0.99, "c": price + step})
    return rows


class FakeReader:
    def __init__(self, *, mark: float = 100.0, book_mid: float = 100.02, book_time: float | None = None,
                 candle_end: float = NOW, fail: set[str] = frozenset()) -> None:
        self.mark, self.book_mid, self.book_time, self.candle_end, self.fail = mark, book_mid, book_time, candle_end, fail

    def _check(self, name: str) -> None:
        if name in self.fail:
            raise RuntimeError(name + " unavailable")

    def get_market_asset_context(self, symbol: str) -> dict[str, Any]:
        self._check("ctx")
        return {"markPx": str(self.mark), "midPx": str(self.mark), "oraclePx": str(self.mark),
                "funding": "0.0000125", "openInterest": "1000"}

    def get_mid_price(self, symbol: str) -> float | None:
        self._check("mids")
        return self.mark

    def get_l2_book_snapshot(self, symbol: str) -> dict:
        self._check("book")
        spread = 0.01
        return {"levels": [[{"px": str(self.book_mid - spread)}], [{"px": str(self.book_mid + spread)}]],
                "time": int((self.book_time if self.book_time is not None else NOW) * 1000)}

    def get_candles_snapshot(self, symbol: str, interval: str, start_ms: int, end_ms: int) -> list[dict]:
        self._check("candles")
        seconds = HOUR if interval == "1h" else 4 * HOUR
        return _candles(24 if interval == "1h" else 30, seconds, 90.0, 0.4, end=self.candle_end)

    def get_funding_history(self, symbol: str, start_ms: int, end_ms: int) -> list[dict]:
        self._check("funding")
        return [{"time": int((NOW - 2 * HOUR) * 1000), "fundingRate": "0.00001"},
                {"time": int((NOW - HOUR) * 1000), "fundingRate": "0.000012"}]


def _build(reader: FakeReader, **policy: Any) -> MarketSnapshot:
    return MarketSnapshotBuilder(reader, clock=lambda: NOW, policy=SnapshotPolicy(**policy)).build("BTC")


def test_every_value_carries_source_and_as_of_and_indicators_match_charting():
    snapshot = _build(FakeReader())
    assert snapshot.status == "ok" and snapshot.cross_check == "agreed" and snapshot.usable_for_decision
    for item in snapshot.values:
        assert item.data_source and item.as_of <= NOW
    mark = snapshot.value("mark_price")
    assert mark is not None and mark.value == 100.0 and mark.data_source == "hyperliquid.metaAndAssetCtxs"
    candles = _candles(24, HOUR, 90.0, 0.4)
    expected = _build_chart_summary_record(candles=candles, timeframe="1h", window_hours=24.0, current_price=100.0)
    atr = snapshot.value("atr_pct")
    assert atr is not None and atr.value == round(expected["avg_candle_range_pct"], 4)
    assert snapshot.value("trend_1h").value == "up"
    assert snapshot.value("open_interest_usd").value == 100000.0
    assert snapshot.value("funding_rate_last").value == 0.000012
    assert snapshot.value("book_mid_price").data_source == "hyperliquid.l2Book"


def test_second_source_disagreement_marks_conflict_and_hides_price_levels():
    snapshot = _build(FakeReader(book_mid=101.5), conflict_threshold_bps=50.0)
    assert snapshot.status == "conflict" and not snapshot.usable_for_decision
    assert snapshot.conflicts and "book_mid_price" in snapshot.conflicts[0]
    exposed = {key for _, record in snapshot.context_records() for key in record}
    assert not exposed & {"mark_price", "mid_price", "book_mid_price", "all_mids_price", "oracle_price"}
    core = snapshot.context_records()[0][1]
    assert core["status"] == "conflict" and core["cross_check"] == "conflict"


def test_stale_values_are_dropped_and_flagged_at_the_tool():
    snapshot = _build(FakeReader(book_time=NOW - 600, candle_end=NOW - 10 * HOUR))
    names = {item.name for item in snapshot.values}
    assert "book_mid_price" not in names and "book_mid_price" in snapshot.stale_fields
    assert "trend_1h" not in names and "atr_pct" in snapshot.stale_fields
    assert snapshot.status == "degraded"
    assert "mark_price" in names  # the fresh mark survives


def test_reader_failures_are_missing_not_zero():
    snapshot = _build(FakeReader(fail={"ctx", "mids", "book", "candles", "funding"}))
    assert snapshot.values == () and snapshot.status == "unavailable"
    assert {"mark_price", "book_mid_price", "trend_1h", "funding_rate_last"} <= set(snapshot.missing_fields)
    assert "error" in snapshot.freshness_context()


def test_context_records_are_bounded_and_keep_the_mark_in_the_first_record():
    records = _build(FakeReader()).context_records()
    assert records[0][0] == "market-snapshot" and records[0][1]["mark_price"] == 100.0
    for _, value in records:
        assert len(json.dumps(value, sort_keys=True, separators=(",", ":"))) <= CLAIM_LIMIT
    provenance = [value for source, value in records if source.startswith("market-snapshot-sources")]
    assert provenance and all("data_source" in group and "as_of" in group
                              for value in provenance for key, group in value.items() if key.startswith("source_"))


def test_request_context_snapshot_applies_freshness_and_cross_check():
    fresh = snapshot_from_context({"observed_at": "2027-01-15T08:00:00Z", "mark_price": 100.0, "trend_1h": "up"},
                                  symbol="BTC", now=faults._epoch("2027-01-15T08:05:00Z"), max_age_seconds=900)
    assert fresh.status == "ok" and fresh.value("mark_price").data_source == "request.trade_symbol_context"
    stale = snapshot_from_context({"observed_at": "2027-01-15T08:00:00Z", "mark_price": 100.0},
                                  symbol="BTC", now=faults._epoch("2027-01-16T08:00:00Z"), max_age_seconds=900)
    assert stale.values == () and stale.stale_fields == ("mark_price",) and stale.status == "unavailable"
    undated = snapshot_from_context({"mark_price": 100.0}, symbol="BTC", now=NOW, max_age_seconds=900)
    assert undated.error == "market_data_timestamp_missing" and undated.values == ()
    failed = snapshot_from_context({"error": "tool_down"}, symbol="BTC", now=NOW, max_age_seconds=900)
    assert failed.status == "unavailable"
    conflict = snapshot_from_context({"observed_at": "2027-01-15T08:00:00Z", "mark_price": 100.0, "mid_price": 102.0},
                                     symbol="BTC", now=faults._epoch("2027-01-15T08:01:00Z"), max_age_seconds=900)
    assert conflict.status == "conflict"


def test_sourced_value_rejects_free_text_and_non_finite_numbers():
    with pytest.raises(ValueError):
        SourcedValue("trend_1h", "moon", "x", NOW)
    with pytest.raises(ValueError):
        SourcedValue("mark_price", float("nan"), "x", NOW)


def test_grounding_flags_numbers_absent_from_evidence():
    pool = (100.0, 97.0)
    assert unsupported_numbers({"current_price": 100.2}, pool, check_levels=False) == []
    assert unsupported_numbers({"current_price": 123.0}, pool, check_levels=False)
    assert unsupported_numbers({"primary_driver": "price fell 42 percent"}, pool, check_levels=False)
    # Setup levels are model-chosen parameters, not factual claims.
    assert unsupported_numbers({"long_setup": {"stop_price": 55.0}}, pool, check_levels=True) == []
    assert unsupported_numbers({"entry_price": 55.0}, pool, check_levels=True)


def test_specialist_with_an_unsupported_number_is_reported_uncertain():
    reference = ReferenceResponder()

    def responder(request, payload):
        value = reference(request, payload)
        if request.output_schema_id == "workflow.technical.v1" and isinstance(value, dict) and value.get("result"):
            value = json.loads(json.dumps(value))
            value["result"]["current_price"] = 123456.0
        return value

    harness = NodeHarness(lambda: ScriptedTransport(responder))
    case = next(item for item in NODE_FIXTURE if item["task_input"].get("market_snapshot"))
    run = harness.run_specialist(case, TaskType.TECHNICAL)
    assert run.report.status is ReportStatus.UNCERTAIN
    assert "current_price" in (run.report.uncertainty_reason or "")
    clean = NodeHarness(lambda: ScriptedTransport(reference)).run_specialist(case, TaskType.TECHNICAL)
    assert clean.report.status is ReportStatus.COMPLETED


def _run_production(request, *, responder=None, builder=None):
    clock = FakeClock(faults._epoch("2027-01-15T08:00:30Z"))
    audit = MemoryAudit()
    transport = ScriptedTransport(responder or ReferenceResponder())

    def driver_factory(tenant_id, attempt_observer, *, cancellation_check=lambda: False):
        return build_driver(transport, clock=clock, audit=audit, attempt_observer=attempt_observer)

    dependencies = ProductionDependencies(
        settings=BackendSettings(environment="test"), driver_factory=driver_factory,
        audit_writer=cast(Any, audit), memory_repository=None, embedding_client=None,
        completion_hook=lambda *_args: None,
        prompt_release_manager=SimpleNamespace(current=lambda: SimpleNamespace(release_digest="0" * 64)),
        clock=clock.now, workflow_factory=CoordinatedWorkflow, market_snapshot_builder=builder)
    result = ProductionWorkflowApplication(lambda: dependencies).execute_workflow(request).result
    return result, transport


def _snapshot_facts(transport, schema_id):
    call = next(call for call in transport.calls if call.schema_id == schema_id)
    facts = call.payload["context_summary"]["market_facts"]
    return [json.loads(fact["fact"]) for fact in facts if fact["source_id"].startswith("trade-symbol-context")]


def test_governed_specialists_receive_the_sourced_snapshot():
    request = faults.workflow_request(faults.FAULT_FIXTURE[0])
    result, transport = _run_production(request)
    assert result.final_action is Action.LONG
    for schema_id in ("workflow.technical.v1", "workflow.fundamental.v1"):
        records = _snapshot_facts(transport, schema_id)
        core = next(record for record in records if record.get("data_kind") == "market_snapshot")
        assert core["mark_price"] == 100000.0 and core["status"] == "ok"
        assert any(record.get("data_kind") == "market_snapshot_sources" for record in records)
    technical = next(call for call in transport.calls if call.schema_id == "workflow.technical.v1")
    assert "numeric_policy" in technical.payload


def test_conflicted_live_snapshot_never_trades():
    def builder(symbol: str) -> MarketSnapshot:
        epoch = faults._epoch("2027-01-15T08:00:30Z")
        return MarketSnapshot(symbol, epoch, (
            SourcedValue("mark_price", 100000.0, "hyperliquid.metaAndAssetCtxs", epoch),
            SourcedValue("book_mid_price", 102000.0, "hyperliquid.l2Book", epoch),
        ), conflicts=("book_mid_price 102000 vs mark_price 100000: 200.0 bps > 50 bps",), cross_check="conflict")

    request = faults.workflow_request(faults.FAULT_FIXTURE[0])
    result, transport = _run_production(request, builder=builder)
    assert result.final_action is Action.NO_TRADE
    core = next(r for r in _snapshot_facts(transport, "workflow.technical.v1") if r.get("data_kind") == "market_snapshot")
    assert core["status"] == "conflict" and "mark_price" not in core


def test_snapshot_tool_crash_is_data_not_a_workflow_crash():
    def builder(symbol: str) -> MarketSnapshot:
        raise ConnectionError("exchange down")

    result, _ = _run_production(faults.workflow_request(faults.FAULT_FIXTURE[0]), builder=builder)
    assert result.final_action is Action.NO_TRADE
