from __future__ import annotations

import json
from pathlib import Path

import pytest

from market_agent.agent_materialization import MaterializationMixin
from market_agent.backtest import (
    OPTIMISTIC_LABEL,
    BacktestConfig,
    Candle,
    FeeModel,
    FundingRate,
    LookAheadError,
    ModelEngineAdapter,
    MomentumRuleSource,
    NoTradeSource,
    RecordedDecisionSource,
    RecordingDecisionSource,
    ReplayEvent,
    SlippageModel,
    Tape,
    TradeIntent,
    load_events,
    run_backtest,
    run_source,
)
from market_agent.backtest.__main__ import main as cli_main
from market_agent.backtest.events import iso
from market_agent.backtest.execution import simulate_trade
from market_agent.backtest.metrics import brier_score, expected_calibration_error, max_drawdown, paired_bootstrap_diff
from market_agent.backtest.sizing import ProductionSizer
from market_agent.execution.risk_guard import RiskLimits

FIXTURES = Path(__file__).resolve().parents[2] / "market_agent" / "backtest" / "fixtures"
TAPE_PATH = FIXTURES / "synthetic_btc_5m.json"
EVENTS_PATH = FIXTURES / "synthetic_events.json"
M = 60_000
T0 = 1_767_571_200_000  # 2026-01-05T00:00:00Z


def bars(rows: list[tuple[float, float, float, float]], *, start: int = T0, step: int = 5 * M) -> list[Candle]:
    return [Candle(start + i * step, start + (i + 1) * step, o, h, low, c) for i, (o, h, low, c) in enumerate(rows)]


def flat_tape(n: int = 40, price: float = 100.0, funding: list[FundingRate] | None = None) -> Tape:
    rows = [(price, price + 0.2, price - 0.2, price)] * n
    return Tape("5m", {"BTC": bars(rows)}, {"BTC": funding or []})


class FixedSource:
    name = "fixed"
    uses_model = False
    model_cutoff = None

    def __init__(self, intent: TradeIntent):
        self.intent = intent

    def decide(self, event, view):
        return self.intent


# ---------------------------------------------------------------------------
# Point-in-time view
# ---------------------------------------------------------------------------

def test_view_hides_bars_not_closed_and_raises_on_look_ahead():
    tape = flat_tape(10)
    decision = T0 + 12 * M  # mid third bar: bars 0 and 1 closed, bar 2 still forming
    view = tape.view(decision)
    visible = view.candles("BTC")
    assert [c.open_time for c in visible] == [T0, T0 + 5 * M]
    assert all(c.close_time <= decision for c in visible)
    with pytest.raises(LookAheadError):
        view.candles("BTC", end_ms=decision + 1)
    with pytest.raises(LookAheadError):
        view.last_close("BTC", at_ms=T0 + 60 * M)
    with pytest.raises(LookAheadError):
        view.funding("BTC", end_ms=decision + 3_600_000)
    with pytest.raises(AttributeError):
        view._tape  # noqa: B018 - the view must not carry the full tape


def test_peeking_source_fails_the_run(tmp_path):
    tape = flat_tape(30)

    class Peeker:
        name = "peeker"

        def decide(self, event, view):
            view.candles(event.symbol, end_ms=event.decision_time_ms + 5 * M)
            return TradeIntent("no_trade")

    event = ReplayEvent("e1", "BTC", T0 + 50 * M, T0 + 50 * M)
    with pytest.raises(LookAheadError):
        run_source(tape, [event], Peeker(), BacktestConfig(), state_dir=tmp_path)


def test_funding_visibility_is_point_in_time():
    tape = flat_tape(30, funding=[FundingRate(T0 + 60 * M, 0.0001), FundingRate(T0 + 120 * M, 0.0002)])
    view = tape.view(T0 + 90 * M)
    assert [f.rate for f in view.funding("BTC")] == [0.0001]


# ---------------------------------------------------------------------------
# Fill simulation
# ---------------------------------------------------------------------------

def test_stop_first_when_stop_and_target_inside_one_bar():
    rows = [(100.0, 100.1, 99.9, 100.0)] * 3 + [(100.0, 100.2, 99.8, 100.0), (100.0, 105.0, 95.0, 100.0)]
    tape = Tape("5m", {"BTC": bars(rows)})
    trade = simulate_trade(
        tape=tape, event_id="e", symbol="BTC", side="long", size=1.0, entry_bar_index=3,
        entry_reference=100.0, stop=98.0, take_profit=102.0,
        fees=FeeModel(0.0, 0.0), slippage=SlippageModel(0.0, 0.0), max_holding_ms=0,
    )
    assert trade.exit_reason == "stop_and_target_same_bar_stop_first"
    assert trade.exit_price == pytest.approx(98.0)
    assert trade.net_pnl_usd == pytest.approx(-2.0)


def test_short_stop_first_and_gap_fills_at_open():
    rows = [(100.0, 100.1, 99.9, 100.0), (100.0, 100.1, 99.9, 100.0), (103.0, 104.0, 102.5, 103.5)]
    tape = Tape("5m", {"BTC": bars(rows)})
    trade = simulate_trade(
        tape=tape, event_id="e", symbol="BTC", side="short", size=2.0, entry_bar_index=1,
        entry_reference=100.0, stop=101.0, take_profit=98.0,
        fees=FeeModel(0.0, 0.0), slippage=SlippageModel(0.0, 0.0), max_holding_ms=0,
    )
    assert trade.exit_reason == "stop_gap"
    assert trade.exit_price == pytest.approx(103.0)
    assert trade.net_pnl_usd == pytest.approx(-6.0)


def test_fee_slippage_and_funding_arithmetic():
    rows = [(100.0, 100.5, 99.5, 100.0)] * 12 + [(100.0, 110.5, 100.0, 110.0)]
    funding = [FundingRate(T0 + 30 * M, 0.0001), FundingRate(T0 + 59 * M, -0.0002), FundingRate(T0 + 120 * M, 0.5)]
    tape = Tape("5m", {"BTC": bars(rows)}, {"BTC": funding})
    fees = FeeModel(taker_fee_rate=0.00045, maker_fee_rate=0.00015)
    slip = SlippageModel(slippage_bps=10.0, range_fraction=0.1)
    trade = simulate_trade(
        tape=tape, event_id="e", symbol="BTC", side="long", size=2.0, entry_bar_index=1,
        entry_reference=100.0, stop=90.0, take_profit=110.0, fees=fees, slippage=slip, max_holding_ms=0,
    )
    # entry: open 100 + 10 bps (0.1) + 0.1 x range 1.0 (0.1) = 100.2
    assert trade.entry_fill == pytest.approx(100.2)
    assert trade.entry_slippage_usd == pytest.approx(0.4)
    assert trade.exit_reason == "take_profit"
    assert trade.exit_price == pytest.approx(110.0)
    assert trade.entry_fee_usd == pytest.approx(2.0 * 100.2 * 0.00045)
    assert trade.exit_fee_usd == pytest.approx(2.0 * 110.0 * 0.00015)  # maker on the target
    # funding prints after entry (T0+5m) and at or before exit (bar 12 close, T0+65m); the 0.5 print is after exit
    expected_funding = -2.0 * 100.0 * 0.0001 + -2.0 * 100.0 * -0.0002
    assert trade.funding_usd == pytest.approx(expected_funding)
    gross = (110.0 - 100.2) * 2.0
    assert trade.gross_pnl_usd == pytest.approx(gross)
    assert trade.net_pnl_usd == pytest.approx(gross - trade.entry_fee_usd - trade.exit_fee_usd + expected_funding)


def test_short_pays_negative_funding_and_max_holding_exit():
    tape = flat_tape(30, funding=[FundingRate(T0 + 10 * M, -0.001)])
    trade = simulate_trade(
        tape=tape, event_id="e", symbol="BTC", side="short", size=1.0, entry_bar_index=0,
        entry_reference=100.0, stop=105.0, take_profit=None,
        fees=FeeModel(0.0, 0.0), slippage=SlippageModel(0.0, 0.0), max_holding_ms=30 * M,
    )
    assert trade.exit_reason == "max_holding"
    assert trade.exit_time_ms == T0 + 30 * M
    assert trade.funding_usd == pytest.approx(-0.1)  # shorts pay when the rate is negative


# ---------------------------------------------------------------------------
# Production sizing and guard
# ---------------------------------------------------------------------------

def test_sizing_is_the_production_function_and_matches_known_case():
    assert ProductionSizer._derive_local_sizing is MaterializationMixin._derive_local_sizing
    sizer = ProductionSizer(taker_fee_rate=0.00045, exchange_max_leverage=40, max_planned_loss_ratio=0.01)
    result = sizer.size(symbol="BTC", side="long", entry_price=100.0, stop_price=98.0, equity_usd=10_000.0)
    assert result["allowed"] is True
    assert result["source"] == "system_risk_bounded_from_entry_and_stop"
    assert result["max_planned_loss_usd"] == pytest.approx(100.0)
    assert result["weighted_total_loss_fraction"] == pytest.approx(0.02 + 2 * 0.00045)
    assert result["suggested_notional_usd"] == pytest.approx(100.0 / 0.0209)
    assert result["requested_leverage"] == 1
    bad = sizer.size(symbol="BTC", side="long", entry_price=100.0, stop_price=101.0, equity_usd=10_000.0)
    assert bad["allowed"] is False and bad["code"] == "invalid_long_stop"


def test_engine_uses_production_sizing_for_notional(tmp_path):
    tape = flat_tape(40)
    event = ReplayEvent("e1", "BTC", T0 + 50 * M, T0 + 50 * M)
    intent = TradeIntent("long", entry=100.0, stop=98.0, take_profit=104.0, confidence=0.6)
    run = run_source(tape, [event], FixedSource(intent), BacktestConfig(), state_dir=tmp_path)
    assert len(run.trades) == 1
    trade = run.trades[0]
    assert trade["notional_usd"] == pytest.approx(100.0 / 0.0209)
    assert trade["size"] == pytest.approx(100.0 / 0.0209 / 100.0)
    assert trade["planned_risk_usd"] == pytest.approx(100.0)


def test_guard_rejection_is_counted(tmp_path):
    tape = flat_tape(60)
    events = [ReplayEvent(f"e{i}", "BTC", T0 + (40 + 30 * i) * M, T0 + (40 + 30 * i) * M) for i in range(3)]
    intent = TradeIntent("long", entry=100.0, stop=98.0, take_profit=100.1)
    config = BacktestConfig(limits=RiskLimits(max_position_notional_usd=1_000.0))
    run = run_source(tape, events, FixedSource(intent), config, state_dir=tmp_path)
    assert run.trades == []
    assert run.guard_rejections == {"position_notional_limit": 3}
    report = run_backtest(tape, events, FixedSource(intent), config, baselines=[NoTradeSource()])
    assert report["sources"]["fixed"]["headline"]["guard_rejections"] == 3
    assert report["sources"]["fixed"]["guard_rejections"] == {"position_notional_limit": 3}


def test_missing_stop_is_a_sizing_rejection(tmp_path):
    tape = flat_tape(40)
    event = ReplayEvent("e1", "BTC", T0 + 50 * M, T0 + 50 * M)
    run = run_source(tape, [event], FixedSource(TradeIntent("short", entry=100.0)), BacktestConfig(), state_dir=tmp_path)
    assert run.sizing_rejections == {"missing_stop_loss": 1}


def test_guard_state_stays_out_of_runtime(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tape = Tape.load(TAPE_PATH)
    run_backtest(tape, load_events(EVENTS_PATH), MomentumRuleSource())
    assert not (tmp_path / "runtime").exists()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_brier_and_ece_known_example():
    confidences = [0.9, 0.9, 0.6, 0.6, 0.6, 0.2]
    outcomes = [1, 0, 1, 1, 0, 0]
    # Brier: (0.01 + 0.81 + 0.16 + 0.16 + 0.36 + 0.04) / 6
    assert brier_score(confidences, outcomes) == pytest.approx(1.54 / 6)
    # Bins: 0.9 -> acc 0.5 (gap 0.4, weight 2/6); 0.6 -> acc 2/3 (gap 1/15, 3/6); 0.2 -> acc 0 (gap 0.2, 1/6)
    expected = 2 / 6 * 0.4 + 3 / 6 * (2 / 3 - 0.6) + 1 / 6 * 0.2
    assert expected_calibration_error(confidences, outcomes) == pytest.approx(expected)
    assert expected_calibration_error([1.0], [1]) == pytest.approx(0.0)


def test_max_drawdown_and_bootstrap():
    assert max_drawdown([100, 120, 90, 130, 117]) == pytest.approx({"max_drawdown_usd": 30.0, "max_drawdown_ratio": 0.25})
    same = paired_bootstrap_diff([1.0, -1.0, 0.5], [1.0, -1.0, 0.5])
    assert same["mean_diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    better = paired_bootstrap_diff([1.0] * 20, [0.0] * 20)
    assert better["verdict"] == "better" and better["ci_low"] == pytest.approx(1.0)


def test_fixture_run_reports_all_metric_families():
    report = run_backtest(Tape.load(TAPE_PATH), load_events(EVENTS_PATH), MomentumRuleSource())
    head = report["headline"]
    for key in ("hit_rate", "average_r", "expectancy_r", "profit_factor", "max_drawdown_ratio", "mean_mae_r",
                "mean_mfe_r", "slippage_usd", "fees_usd", "funding_usd", "guard_rejections", "planned_loss_breaches"):
        assert key in head
    assert head["trades"] > 0
    assert head["calibration"]["brier"] is not None
    assert "none" in report["comparisons"]
    assert report["contamination"]["headline_scope"] == "all (deterministic source)"
    json.dumps(report, allow_nan=False)
    again = run_backtest(Tape.load(TAPE_PATH), load_events(EVENTS_PATH), MomentumRuleSource())
    assert again["sources"]["rule"]["trades"] == report["sources"]["rule"]["trades"]


# ---------------------------------------------------------------------------
# Recorded decisions and knowledge-cutoff labelling
# ---------------------------------------------------------------------------

def _record_fake_model(tmp_path: Path, cutoff: str) -> Path:
    calls: list[dict] = []

    def fake_model(payload):
        calls.append(payload)
        assert payload["tools"]["web_search"] is False
        last = payload["market"]["candles"][-1]["c"]
        assert all(c["T"] <= payload["market"]["candles"][-1]["T"] for c in payload["market"]["candles"])
        return {"action": "long", "entry_price": last, "stop_loss_price": last * 0.99, "take_profit": last * 1.02, "confidence": 0.7}

    path = tmp_path / "decisions.jsonl"
    source = RecordingDecisionSource(ModelEngineAdapter(fake_model, model="fake-model", model_cutoff=cutoff), path,
                                     model="fake-model", model_cutoff=cutoff)
    tape = Tape.load(TAPE_PATH)
    events = load_events(EVENTS_PATH)
    run_backtest(tape, events, source, baselines=[])
    assert len(calls) == len(events)
    return path


def test_recorded_decisions_replay_without_model_and_label_cutoff(tmp_path):
    cutoff = "2026-01-06"
    path = _record_fake_model(tmp_path, cutoff)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert {r["model_cutoff"] for r in rows} == {cutoff}
    recorded = RecordedDecisionSource(path)
    assert recorded.model_cutoff == cutoff and recorded.uses_model is True
    events = load_events(EVENTS_PATH)
    report = run_backtest(Tape.load(TAPE_PATH), events, recorded)
    assert report["model_cutoff"] == cutoff
    windows = {w["event_id"]: w for w in report["contamination"]["windows"]}
    cutoff_ms = 1_767_657_600_000  # 2026-01-06T00:00Z
    for event in events:
        w = windows[event.event_id]
        if event.event_time_ms < cutoff_ms:
            assert w["label"] == "pre_cutoff" and w["note"] == OPTIMISTIC_LABEL
        else:
            assert w["label"] == "post_cutoff" and w["note"] == ""
    post = {e.event_id for e in events if e.event_time_ms >= cutoff_ms}
    assert report["contamination"]["headline_scope"] == "post_cutoff"
    assert report["headline"]["events"] == len(post)
    cand = report["sources"][recorded.name]
    assert report["headline"]["trades"] == sum(1 for t in cand["trades"] if t["event_id"] in post)
    assert report["comparisons"]["none"]["headline"]["n"] == len(post)
    md_dir = tmp_path / "out"
    from market_agent.backtest.report import write_report
    _, md = write_report(report, md_dir)
    assert OPTIMISTIC_LABEL in md.read_text()


def test_unknown_cutoff_for_model_source_has_no_headline(tmp_path):
    path = tmp_path / "rec.jsonl"
    event = ReplayEvent("e1", "BTC", T0 + 50 * M, T0 + 50 * M)
    path.write_text(json.dumps({"event_id": "e1", "decision_time": iso(event.decision_time_ms), "action": "no_trade"}) + "\n")
    report = run_backtest(flat_tape(40), [event], RecordedDecisionSource(path), baselines=[NoTradeSource()])
    assert report["contamination"]["headline_scope"] == "none: model cutoff unknown"
    assert report["contamination"]["windows"][0]["note"] == OPTIMISTIC_LABEL
    assert report["headline"]["events"] == 0
    override = run_backtest(flat_tape(40), [event], RecordedDecisionSource(path), BacktestConfig(model_cutoff="2025-01-01"))
    assert override["contamination"]["post_cutoff_events"] == 1


def test_recorded_decision_time_mismatch_raises(tmp_path):
    path = tmp_path / "rec.jsonl"
    path.write_text(json.dumps({"event_id": "e1", "decision_time": iso(T0), "action": "long"}) + "\n")
    event = ReplayEvent("e1", "BTC", T0 + 50 * M, T0 + 50 * M)
    with pytest.raises(ValueError, match="decides at"):
        RecordedDecisionSource(path).decide(event, flat_tape(40).view(event.decision_time_ms))


def test_model_adapter_without_callable_refuses():
    adapter = ModelEngineAdapter(None, model="m", model_cutoff=None)
    event = ReplayEvent("e1", "BTC", T0 + 50 * M, T0 + 50 * M)
    with pytest.raises(NotImplementedError):
        adapter.decide(event, flat_tape(40).view(event.decision_time_ms))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_writes_reports(tmp_path, capsys):
    out = tmp_path / "out"
    code = cli_main(["run", "--tape", str(TAPE_PATH), "--events", str(EVENTS_PATH), "--source", "rule", "--out", str(out)])
    assert code == 0
    report = json.loads((out / "report.json").read_text())
    assert report["candidate"] == "rule"
    text = (out / "report.md").read_text()
    assert "Headline metrics" in text and "Simulation assumptions" in text
    code = cli_main(["run", "--tape", str(TAPE_PATH), "--events", str(EVENTS_PATH), "--source", "none", "--out", str(out)])
    assert code == 0
    assert json.loads((out / "report.json").read_text())["comparisons"]["rule"]["all"]["n"] == 10
