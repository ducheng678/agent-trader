"""``python -m market_agent.ops.cost``: budget status and invoice reconciliation (OBS-05).

Exit codes for ``reconcile``: 0 within tolerance, 1 a discrepancy (or a row
the export reports without a cost, unless ``--allow-unverifiable``), 2 the
export or the ledger could not be read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from market_agent.ops import budget_ledger
from market_agent.ops.cost.invoice import InvoiceFormatError, parse_invoice
from market_agent.ops.cost.reconcile import (
    DEFAULT_TOLERANCE_PCT,
    DEFAULT_TOLERANCE_USD,
    reconcile,
    render_markdown,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m market_agent.ops.cost", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    rec = commands.add_parser("reconcile", help="compare the spend ledger with a provider usage/cost export")
    rec.add_argument("--invoice", type=Path, required=True, help="OpenAI usage/costs export (CSV or JSON)")
    rec.add_argument("--ledger-db", type=Path,
                     help="SQLite spend ledger (default: the configured ledger, LLM_BUDGET_DATABASE_PATH)")
    rec.add_argument("--tolerance-usd", type=float, default=DEFAULT_TOLERANCE_USD)
    rec.add_argument("--tolerance-pct", type=float, default=DEFAULT_TOLERANCE_PCT)
    rec.add_argument("--from", dest="from_day", help="first UTC day (default: the export's first day)")
    rec.add_argument("--to", dest="to_day", help="last UTC day (default: the export's last day)")
    rec.add_argument("--format", choices=("markdown", "json"), default="markdown")
    rec.add_argument("--allow-unverifiable", action="store_true",
                     help="accept day/model rows the export reports without a cost (tokens-only usage export)")
    status = commands.add_parser("status", help="budget limits, spend so far and the hard-stop verdict")
    status.add_argument("--tenant", default=budget_ledger.LIVE_TENANT)
    return parser


def _ledger(path: Optional[Path]) -> budget_ledger.SpendLedger:
    if path is not None:
        if not path.is_file():
            raise FileNotFoundError(f"spend ledger {path} does not exist")
        return budget_ledger.SqliteSpendLedger(path)
    ledger = budget_ledger.ledger_from_environment()
    if ledger is None:
        raise FileNotFoundError("no spend ledger is configured: pass --ledger-db or set LLM_BUDGET_DATABASE_PATH")
    return ledger


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "status":
        sys.stdout.write(json.dumps(budget_ledger.status(args.tenant), indent=2, sort_keys=True) + "\n")
        return 0
    try:
        lines = parse_invoice(args.invoice)
        ledger = _ledger(args.ledger_db)
        result = reconcile(ledger.daily_totals(start_day=args.from_day, end_day=args.to_day), lines,
                           tolerance_usd=args.tolerance_usd, tolerance_pct=args.tolerance_pct,
                           from_day=args.from_day, to_day=args.to_day,
                           allow_unverifiable=args.allow_unverifiable)
    except (InvoiceFormatError, OSError, ValueError) as exc:
        sys.stderr.write(f"reconcile: {exc}\n")
        return 2
    if args.format == "json":
        sys.stdout.write(json.dumps(result.as_dict(), indent=2, sort_keys=True) + "\n")
    else:
        sys.stdout.write(render_markdown(result))
    return 0 if result.ok else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
