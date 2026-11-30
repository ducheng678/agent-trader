"""CLI: ``python -m market_agent.backtest run --tape T --events E --source rule|none|recorded:<path> --out DIR``."""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from market_agent.backtest.decisions import DecisionSource, MomentumRuleSource, NoTradeSource, RecordedDecisionSource
from market_agent.backtest.engine import BacktestConfig, run_backtest
from market_agent.backtest.events import load_events
from market_agent.backtest.execution import HYPERLIQUID_BASE_MAKER_FEE, HYPERLIQUID_BASE_TAKER_FEE, FeeModel, SlippageModel
from market_agent.backtest.report import write_report
from market_agent.backtest.tape import Tape
from market_agent.execution.risk_guard import RiskLimits


def _source(spec: str) -> DecisionSource:
    if spec == "none":
        return NoTradeSource()
    if spec == "rule":
        return MomentumRuleSource()
    if spec.startswith("recorded:"):
        return RecordedDecisionSource(spec.split(":", 1)[1])
    raise SystemExit(f"Unknown --source {spec!r}; use rule, none or recorded:<path>")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m market_agent.backtest", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Replay events against a tape and write report.json and report.md")
    run.add_argument("--tape", action="append", required=True, help="Tape JSON file (repeatable)")
    run.add_argument("--events", required=True, help="Events JSONL or JSON list")
    run.add_argument("--source", default="rule", help="rule | none | recorded:<decisions.jsonl>")
    run.add_argument("--out", required=True, help="Output directory")
    run.add_argument("--model-cutoff", default=None,
                     help="Decision model knowledge cutoff, YYYY-MM-DD; the later of this and the recorded cutoff is used")
    run.add_argument("--equity", type=float, default=10_000.0, help="Starting equity in USD")
    run.add_argument("--taker-fee", type=float, default=HYPERLIQUID_BASE_TAKER_FEE)
    run.add_argument("--maker-fee", type=float, default=HYPERLIQUID_BASE_MAKER_FEE)
    run.add_argument("--slippage-bps", type=float, default=2.0)
    run.add_argument("--slippage-range-fraction", type=float, default=0.0)
    run.add_argument("--max-planned-loss-ratio", type=float, default=0.01)
    run.add_argument("--max-holding-minutes", type=int, default=24 * 60)
    run.add_argument("--decision-delay-minutes", type=int, default=5, help="Default decision delay after the event time")
    run.add_argument(
        "--limits-from-env",
        action="store_true",
        help="Read RiskLimits from the RISK_* environment, as production does (default: RiskLimits defaults)",
    )
    run.add_argument("--seed", type=int, default=7)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    tape = Tape.load_many(args.tape)
    events = load_events(args.events, default_decision_delay_ms=args.decision_delay_minutes * 60_000)
    config = BacktestConfig(
        initial_equity_usd=args.equity,
        fees=FeeModel(taker_fee_rate=args.taker_fee, maker_fee_rate=args.maker_fee),
        slippage=SlippageModel(slippage_bps=args.slippage_bps, range_fraction=args.slippage_range_fraction),
        limits=RiskLimits.from_env() if args.limits_from_env else RiskLimits(),
        max_planned_loss_ratio=args.max_planned_loss_ratio,
        max_holding_minutes=args.max_holding_minutes,
        model_cutoff=args.model_cutoff,
        bootstrap_seed=args.seed,
    )
    report = run_backtest(tape, events, _source(args.source), config)
    json_path, md_path = write_report(report, args.out)
    head = report["headline"]
    print(
        f"{report['candidate']}: {head['trades']} trades, expectancy {head['expectancy_r']} R, "
        f"scope {report['contamination']['headline_scope']}"
    )
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
