"""Operator commands for the trading halt.

    python -m market_agent.execution status
    python -m market_agent.execution halt --reason "investigating fills"
    python -m market_agent.execution resume

A halt blocks every risk-increasing order in every process that reads the same
halt file. Reduce-only exits and cancels keep working, so existing stops still
protect open positions.
"""

from __future__ import annotations

import argparse
import json
import sys

from market_agent.execution.risk_guard import HaltSwitch, RiskLimits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m market_agent.execution")
    sub = parser.add_subparsers(dest="command", required=True)
    halt = sub.add_parser("halt", help="Block all risk-increasing orders")
    halt.add_argument("--reason", required=True)
    halt.add_argument("--actor", default="operator")
    sub.add_parser("resume", help="Clear the halt")
    sub.add_parser("status", help="Show halt status")
    args = parser.parse_args(argv)
    switch = HaltSwitch(RiskLimits.from_env().halt_path)
    if args.command == "halt":
        result = switch.halt(args.reason, actor=args.actor)
    elif args.command == "resume":
        result = switch.resume()
    else:
        result = switch.status()
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
