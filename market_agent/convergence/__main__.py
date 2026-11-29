"""Convergence CLI.

    python -m market_agent.convergence report [--since 7d] [--store PATH] [--json]
    python -m market_agent.convergence outcomes [--store PATH]     # run from a timer, e.g. every 5 min
    python -m market_agent.convergence source                     # which decision source would start

``report`` prints the agreement rate, would-have-traded counts, the outcome
comparison in R multiples and the governed workflow's no-trade reasons.
``outcomes`` fills the +1h/+4h/+24h mark prices with the Hyperliquid reader.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from market_agent.convergence.config import ConvergenceConfigError, ShadowSettings, resolve_decision_source
from market_agent.convergence.report import build_report, parse_since, render_text
from market_agent.convergence.store import ComparisonStore, record_due_outcomes


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m market_agent.convergence", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("report", help="Print the shadow comparison report")
    report.add_argument("--since", default=None, help="7d, 12h, an ISO date/time or epoch seconds")
    report.add_argument("--store", default=None, help="Comparison store (default SHADOW_STORE_PATH)")
    report.add_argument("--json", action="store_true", help="Print JSON instead of text")
    outcomes = commands.add_parser("outcomes", help="Record due +1h/+4h/+24h mark prices")
    outcomes.add_argument("--store", default=None)
    commands.add_parser("source", help="Resolve DECISION_SOURCE against the active policy")
    args = parser.parse_args(argv)

    if args.command == "source":
        try:
            print(json.dumps(resolve_decision_source().as_dict(), sort_keys=True))
        except ConvergenceConfigError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0
    store = ComparisonStore(args.store or ShadowSettings.from_env().store_path)
    try:
        if args.command == "report":
            since = parse_since(args.since)
            result = build_report(store.rows(since=since))
            print(json.dumps(result, indent=2, sort_keys=True, default=str) if args.json else render_text(result, since=since))
            return 0
        from market_agent.exchange import HyperliquidRestReader

        reader = HyperliquidRestReader()
        print(json.dumps(record_due_outcomes(store, reader.get_mid_price), sort_keys=True))
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
