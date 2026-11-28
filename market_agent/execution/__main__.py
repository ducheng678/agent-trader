"""Operator commands for trading halts and emergencies.

    python -m market_agent.execution status
    python -m market_agent.execution halt --reason "investigating fills"
    python -m market_agent.execution resume
    python -m market_agent.execution cancel-all --yes
    python -m market_agent.execution flatten --reason "runaway agent" --yes

A halt blocks every risk-increasing order in every process that reads the same
halt file. Reduce-only exits and cancels keep working, so existing stops still
protect open positions.

``cancel-all`` cancels every resting order on the account, including stop and
take-profit orders. ``flatten`` halts first, cancels every resting order, then
closes every position at market. Both need ``ENABLE_LIVE_TRADING=true`` to act;
otherwise they print what they would do. Exit code 1 means at least one step
failed; read the ``failed`` list.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import TYPE_CHECKING

from market_agent.execution.risk_guard import HaltSwitch, RiskLimits

if TYPE_CHECKING:
    from market_agent.exchange import HyperliquidRestReader


def _reader() -> HyperliquidRestReader:
    from market_agent.exchange import HyperliquidRestReader

    return HyperliquidRestReader()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m market_agent.execution")
    sub = parser.add_subparsers(dest="command", required=True)
    halt = sub.add_parser("halt", help="Block all risk-increasing orders")
    halt.add_argument("--reason", required=True)
    halt.add_argument("--actor", default="operator")
    sub.add_parser("resume", help="Clear the halt")
    sub.add_parser("status", help="Show halt status")
    cancel = sub.add_parser("cancel-all", help="Cancel every resting order, including stops")
    cancel.add_argument("--yes", action="store_true", help="Confirm")
    flat = sub.add_parser("flatten", help="Halt, cancel every order and close every position")
    flat.add_argument("--reason", required=True)
    flat.add_argument("--yes", action="store_true", help="Confirm")
    args = parser.parse_args(argv)
    switch = HaltSwitch(RiskLimits.from_env().halt_path)
    if args.command in {"cancel-all", "flatten"} and not args.yes:
        print(f"Refusing to run {args.command} without --yes.", file=sys.stderr)
        return 2
    if args.command == "halt":
        result = switch.halt(args.reason, actor=args.actor)
    elif args.command == "resume":
        result = switch.resume()
    elif args.command == "status":
        result = switch.status()
    elif args.command == "cancel-all":
        from market_agent.execution.emergency import cancel_all

        result = cancel_all(_reader())
    else:
        from market_agent.execution.emergency import flatten

        result = flatten(_reader(), reason=args.reason, halt_switch=switch)
    print(json.dumps(result, sort_keys=True, default=str))
    return 1 if result.get("ok") is False else 0


if __name__ == "__main__":
    sys.exit(main())
