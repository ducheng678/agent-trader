"""Point-in-time event replay: decide, size, guard, fill, score."""

from __future__ import annotations

import tempfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from market_agent.backtest.decisions import DecisionSource, MomentumRuleSource, NoTradeSource
from market_agent.backtest.events import ReplayEvent, iso
from market_agent.backtest.execution import (
    FeeModel,
    SimulatedTrade,
    SlippageModel,
    simulate_trade,
)
from market_agent.backtest.metrics import max_drawdown, paired_bootstrap_diff, per_event_r, sanitize, trade_metrics
from market_agent.backtest.sizing import ProductionSizer, build_replay_guard
from market_agent.backtest.tape import Tape
from market_agent.execution.risk_guard import RiskLimits

PRE_CUTOFF = "pre_cutoff"
POST_CUTOFF = "post_cutoff"
NO_MODEL = "no_model"
OPTIMISTIC_LABEL = "optimistic: model may know the outcome"


@dataclass
class BacktestConfig:
    initial_equity_usd: float = 10_000.0
    fees: FeeModel = field(default_factory=FeeModel)
    slippage: SlippageModel = field(default_factory=SlippageModel)
    limits: RiskLimits = field(default_factory=RiskLimits)
    max_planned_loss_ratio: float = 0.01
    """Production ``MAX_PLANNED_LOSS_RATIO`` default: 1% of equity at risk per trade."""
    exchange_max_leverage: int = 40
    max_holding_minutes: int = 24 * 60
    model_cutoff: Optional[str] = None
    """Decision model's knowledge cutoff (YYYY-MM-DD). Combined with the cutoff a source reports:
    the later of the two wins, so a supplied date can only move events out of the headline."""
    loss_breach_tolerance: float = 0.10
    """A losing trade breaches its plan when it loses more than (1 + tolerance) x planned risk."""
    bootstrap_resamples: int = 2000
    bootstrap_seed: int = 7
    state_dir: Optional[str] = None

    def as_dict(self) -> dict[str, Any]:
        limits = self.limits
        return {
            "initial_equity_usd": self.initial_equity_usd,
            "taker_fee_rate": self.fees.taker_fee_rate,
            "maker_fee_rate": self.fees.maker_fee_rate,
            "slippage_bps": self.slippage.slippage_bps,
            "slippage_range_fraction": self.slippage.range_fraction,
            "max_planned_loss_ratio": self.max_planned_loss_ratio,
            "exchange_max_leverage": self.exchange_max_leverage,
            "max_holding_minutes": self.max_holding_minutes,
            "model_cutoff": self.model_cutoff,
            "loss_breach_tolerance": self.loss_breach_tolerance,
            "bootstrap_resamples": self.bootstrap_resamples,
            "bootstrap_seed": self.bootstrap_seed,
            "risk_limits": {
                "max_leverage": limits.max_leverage,
                "max_position_notional_to_equity": limits.max_position_notional_to_equity,
                "max_order_notional_usd": limits.max_order_notional_usd,
                "max_position_notional_usd": limits.max_position_notional_usd,
                "daily_loss_limit_ratio": limits.daily_loss_limit_ratio,
                "max_drawdown_ratio": limits.max_drawdown_ratio,
                "max_risk_orders_per_minute": limits.max_risk_orders_per_minute,
                "symbol_allowlist": sorted(limits.symbol_allowlist),
            },
        }


ASSUMPTIONS = [
    "Decision sources see only candles closed at or before the decision time and funding printed at or before it.",
    "Entry: market order at the open of the first bar opening at or after the decision time, plus adverse slippage.",
    "Slippage: slippage_bps of price plus range_fraction of the fill bar's high-low range, on market entries, stops and timed exits.",
    "Take-profit exits fill at the target as maker orders without slippage; a bar opening beyond the target fills at the open.",
    "Stop and target inside the same bar: the stop is assumed to fill first. A bar gapping through the stop fills at its open.",
    "Fees default to Hyperliquid base tier perps (taker 0.045%, maker 0.015%).",
    "Funding accrues at each print after entry and up to exit: -side * size * last close * rate (longs pay positive rates).",
    "No partial fills: every order fills in full.",
    "One open position at a time; an event arriving while a position is open is skipped (position_open).",
    "Sizing calls the production stop-derived sizing (MaterializationMixin._derive_local_sizing) and every entry passes the production PreTradeGuard with a simulated clock; a halt set by the guard stays set for the rest of the run, as in production.",
    "R is net PnL over planned risk = notional x (stop distance fraction + round-trip taker fee fraction).",
    "The equity curve is marked at trade exits.",
]


def _cutoff_ms(cutoff: Optional[str]) -> Optional[int]:
    if not cutoff:
        return None
    parsed = date.fromisoformat(str(cutoff)[:10])
    return int(datetime(parsed.year, parsed.month, parsed.day, tzinfo=timezone.utc).timestamp() * 1000)


def effective_cutoff(recorded: Optional[str], supplied: Optional[str]) -> Optional[str]:
    """The later of the recorded and supplied cutoffs.

    An earlier supplied date must not relabel events the model may have seen
    in training as post-cutoff (out-of-sample) and move them into the headline.
    """
    known = [c for c in (recorded, supplied) if c]
    if not known:
        return None
    return max(known, key=lambda c: date.fromisoformat(str(c)[:10]))


def label_event(event: ReplayEvent, cutoff: Optional[str], uses_model: bool) -> str:
    """``pre_cutoff`` (optimistic), ``post_cutoff`` or ``no_model`` (deterministic source, no cutoff)."""
    cutoff_ms = _cutoff_ms(cutoff)
    if cutoff_ms is None:
        # A model with an unknown cutoff may know everything: treat it all as optimistic.
        return PRE_CUTOFF if uses_model else NO_MODEL
    return PRE_CUTOFF if event.event_time_ms < cutoff_ms else POST_CUTOFF


@dataclass
class SourceRun:
    name: str
    decisions: list[dict[str, Any]]
    trades: list[dict[str, Any]]
    sizing_rejections: Counter[str]
    guard_rejections: Counter[str]
    skipped: Counter[str]
    planned_loss_breaches: int
    equity_curve: list[tuple[int, float]]


def run_source(
    tape: Tape,
    events: Sequence[ReplayEvent],
    source: DecisionSource,
    config: BacktestConfig,
    *,
    state_dir: Path,
) -> SourceRun:
    sizer = ProductionSizer(
        taker_fee_rate=config.fees.taker_fee_rate,
        exchange_max_leverage=config.exchange_max_leverage,
        max_planned_loss_ratio=config.max_planned_loss_ratio,
    )
    sim_now = [0.0]
    guard = build_replay_guard(config.limits, state_dir, clock=lambda: sim_now[0])
    equity = float(config.initial_equity_usd)
    busy_until = -1
    decisions: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    sizing_rejections: Counter[str] = Counter()
    guard_rejections: Counter[str] = Counter()
    skipped: Counter[str] = Counter()
    breaches = 0
    first_time = events[0].decision_time_ms if events else 0
    curve: list[tuple[int, float]] = [(first_time, equity)]
    max_holding_ms = int(config.max_holding_minutes) * 60_000

    for event in events:
        view = tape.view(event.decision_time_ms)
        intent = source.decide(event, view)
        row: dict[str, Any] = {
            "event_id": event.event_id,
            "symbol": event.symbol,
            "decision_time": iso(event.decision_time_ms),
            **intent.as_dict(),
            "outcome": "no_trade",
        }
        decisions.append(row)
        if not intent.is_trade:
            continue
        if event.decision_time_ms < busy_until:
            skipped["position_open"] += 1
            row["outcome"] = "skipped:position_open"
            continue
        entry_idx = tape.first_bar_opening_at_or_after(event.symbol, event.decision_time_ms)
        reference = intent.entry if intent.entry else view.last_close(event.symbol)
        if entry_idx is None or reference is None:
            skipped["no_market_data"] += 1
            row["outcome"] = "skipped:no_market_data"
            continue
        sizing = sizer.size(
            symbol=event.symbol,
            side=intent.action,
            entry_price=float(reference),
            stop_price=float(intent.stop or 0.0),
            equity_usd=equity,
        )
        if not sizing.get("allowed"):
            code = str(sizing.get("code") or "sizing_rejected")
            sizing_rejections[code] += 1
            row["outcome"] = f"sizing_rejected:{code}"
            continue
        notional = float(sizing["suggested_notional_usd"])
        leverage = int(sizing["requested_leverage"])
        sim_now[0] = event.decision_time_ms / 1000.0
        verdict = guard.check_risk_increase(
            symbol=event.symbol,
            order_notional_usd=notional,
            resulting_position_notional_usd=notional,
            leverage=guard.cap_leverage(leverage),
            account_equity_usd=equity,
        )
        row["guard"] = verdict.as_dict()
        if not verdict.allowed:
            guard_rejections[verdict.code] += 1
            row["outcome"] = f"guard_rejected:{verdict.code}"
            continue
        size = notional / float(reference)
        stop = float(sizing["final_stop_price"])
        trade: SimulatedTrade = simulate_trade(
            tape=tape,
            event_id=event.event_id,
            symbol=event.symbol,
            side=intent.action,
            size=size,
            entry_bar_index=entry_idx,
            entry_reference=float(reference),
            stop=stop,
            take_profit=intent.take_profit,
            fees=config.fees,
            slippage=config.slippage,
            max_holding_ms=max_holding_ms,
        )
        risk_usd = notional * float(sizing["weighted_total_loss_fraction"])
        record = trade.as_dict()
        r_multiple = trade.net_pnl_usd / risk_usd if risk_usd > 0 else 0.0
        breached = trade.net_pnl_usd < 0 and -trade.net_pnl_usd > risk_usd * (1.0 + config.loss_breach_tolerance)
        breaches += int(breached)
        record.update(
            {
                "decision_time": iso(event.decision_time_ms),
                "entry_time": iso(trade.entry_time_ms),
                "exit_time": iso(trade.exit_time_ms),
                "confidence": intent.confidence,
                "trace_id": intent.trace_id,
                "notional_usd": notional,
                "leverage": guard.cap_leverage(leverage),
                "planned_risk_usd": risk_usd,
                "r_multiple": r_multiple,
                "mae_r": trade.mae_price * size / risk_usd if risk_usd > 0 else 0.0,
                "mfe_r": trade.mfe_price * size / risk_usd if risk_usd > 0 else 0.0,
                "entry_slippage_bps": (trade.entry_slippage_usd / (size * trade.entry_fill) * 1e4) if size > 0 else 0.0,
                "exit_slippage_bps": (trade.exit_slippage_usd / (size * trade.exit_price) * 1e4) if size > 0 else 0.0,
                "equity_before_usd": equity,
                "planned_loss_breach": breached,
                "sizing_source": sizing.get("source"),
            }
        )
        equity += trade.net_pnl_usd
        record["equity_after_usd"] = equity
        trades.append(record)
        curve.append((trade.exit_time_ms, equity))
        busy_until = trade.exit_time_ms
        row["outcome"] = f"filled:{trade.exit_reason}"
        row["r_multiple"] = r_multiple

    return SourceRun(
        name=getattr(source, "name", type(source).__name__),
        decisions=decisions,
        trades=trades,
        sizing_rejections=sizing_rejections,
        guard_rejections=guard_rejections,
        skipped=skipped,
        planned_loss_breaches=breaches,
        equity_curve=curve,
    )


def _segment(run: SourceRun, event_ids: set[str], config: BacktestConfig) -> dict[str, Any]:
    trades = [t for t in run.trades if t["event_id"] in event_ids]
    metrics = trade_metrics(trades)
    equity = float(config.initial_equity_usd)
    curve = [equity]
    for trade in trades:
        equity += float(trade["net_pnl_usd"])
        curve.append(equity)
    metrics.update(max_drawdown(curve))
    metrics["events"] = len(event_ids)
    metrics["planned_loss_breaches"] = sum(1 for t in trades if t["planned_loss_breach"])
    outcomes = Counter(d["outcome"].split(":")[0] for d in run.decisions if d["event_id"] in event_ids)
    metrics["decision_outcomes"] = dict(outcomes)
    metrics["guard_rejections"] = sum(1 for d in run.decisions if d["event_id"] in event_ids and d["outcome"].startswith("guard_rejected"))
    metrics["sizing_rejections"] = sum(1 for d in run.decisions if d["event_id"] in event_ids and d["outcome"].startswith("sizing_rejected"))
    return metrics


def run_backtest(
    tape: Tape,
    events: Sequence[ReplayEvent],
    candidate: DecisionSource,
    config: Optional[BacktestConfig] = None,
    *,
    baselines: Optional[Sequence[DecisionSource]] = None,
) -> dict[str, Any]:
    """Replay ``events`` through the candidate and the baselines and build the report dict."""
    config = config or BacktestConfig()
    events = sorted(events, key=lambda e: (e.decision_time_ms, e.event_id))
    if baselines is None:
        baselines = [NoTradeSource(), MomentumRuleSource()]
    candidate_name = getattr(candidate, "name", "candidate")
    others = [b for b in baselines if getattr(b, "name", "") != candidate_name]
    uses_model = bool(getattr(candidate, "uses_model", False))
    cutoff = effective_cutoff(getattr(candidate, "model_cutoff", None), config.model_cutoff)
    labels = {e.event_id: label_event(e, cutoff, uses_model) for e in events}

    temp: Optional[tempfile.TemporaryDirectory[str]] = None
    if config.state_dir:
        root = Path(config.state_dir)
    else:
        temp = tempfile.TemporaryDirectory(prefix="backtest-guard-")
        root = Path(temp.name)
    try:
        runs = [run_source(tape, events, src, config, state_dir=root / f"source{i}") for i, src in enumerate([candidate, *others])]
    finally:
        if temp is not None:
            temp.cleanup()

    all_ids = {e.event_id for e in events}
    pre_ids = {eid for eid, lab in labels.items() if lab == PRE_CUTOFF}
    post_ids = {eid for eid, lab in labels.items() if lab == POST_CUTOFF}
    no_model_ids = {eid for eid, lab in labels.items() if lab == NO_MODEL}
    headline_ids = post_ids | no_model_ids
    headline_scope = "post_cutoff" if cutoff else ("all (deterministic source)" if not uses_model else "none: model cutoff unknown")
    ordered_ids = [e.event_id for e in events]
    headline_order = [eid for eid in ordered_ids if eid in headline_ids]

    sources: dict[str, Any] = {}
    for run in runs:
        sources[run.name] = {
            "all": _segment(run, all_ids, config),
            "pre_cutoff": _segment(run, pre_ids, config),
            "headline": _segment(run, headline_ids, config),
            "sizing_rejections": dict(run.sizing_rejections),
            "guard_rejections": dict(run.guard_rejections),
            "skipped": dict(run.skipped),
            "planned_loss_breaches": run.planned_loss_breaches,
            "final_equity_usd": run.equity_curve[-1][1],
            "equity_curve": [{"time": iso(t), "equity_usd": v} for t, v in run.equity_curve],
            "trades": run.trades,
            "decisions": run.decisions,
        }
        all_dd = sources[run.name]["all"]["max_drawdown_ratio"]
        sources[run.name]["drawdown_limit_breached"] = bool(
            config.limits.max_drawdown_ratio > 0 and all_dd > config.limits.max_drawdown_ratio
        )

    cand = runs[0]
    comparisons: dict[str, Any] = {}
    for other in runs[1:]:
        comparisons[other.name] = {
            "headline": paired_bootstrap_diff(
                per_event_r(headline_order, cand.trades),
                per_event_r(headline_order, other.trades),
                resamples=config.bootstrap_resamples,
                seed=config.bootstrap_seed,
            ),
            "all": paired_bootstrap_diff(
                per_event_r(ordered_ids, cand.trades),
                per_event_r(ordered_ids, other.trades),
                resamples=config.bootstrap_resamples,
                seed=config.bootstrap_seed,
            ),
            "unit": "R per event (0 when flat), paired by event",
        }

    start, end = (events[0].event_time_ms, events[-1].decision_time_ms) if events else (0, 0)
    tape_start, tape_end = tape.span()
    windows = []
    for event in events:
        lab = labels[event.event_id]
        windows.append(
            {
                "event_id": event.event_id,
                "event_time": iso(event.event_time_ms),
                "label": lab,
                "note": OPTIMISTIC_LABEL if lab == PRE_CUTOFF else "",
            }
        )
    report = {
        "schema": "agent-trader.backtest.report.v1",
        "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "candidate": candidate_name,
        "model": getattr(candidate, "model", None),
        "model_cutoff": cutoff,
        "uses_model": uses_model,
        "window": {"start": iso(start), "end": iso(end), "events": len(events)},
        "tape": {"source": tape.source, "interval": tape.interval, "symbols": tape.symbols(), "start": iso(tape_start), "end": iso(tape_end)},
        "contamination": {
            "pre_cutoff_events": len(pre_ids),
            "post_cutoff_events": len(post_ids),
            "no_model_events": len(no_model_ids),
            "pre_cutoff_label": OPTIMISTIC_LABEL,
            "headline_scope": headline_scope,
            "windows": windows,
        },
        "headline": sources[candidate_name]["headline"],
        "config": config.as_dict(),
        "assumptions": ASSUMPTIONS,
        "sources": sources,
        "comparisons": comparisons,
    }
    sanitized: dict[str, Any] = sanitize(report)
    return sanitized
