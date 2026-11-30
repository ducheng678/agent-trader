"""Operator commands for trading halts and emergencies.

    python -m market_agent.execution status
    python -m market_agent.execution halt --reason "investigating fills"
    python -m market_agent.execution resume --request --reason "cause fixed" --operator alice
    python -m market_agent.execution resume --approve resume-1a2b3c4d5e6f --operator bob
    python -m market_agent.execution resume --list
    python -m market_agent.execution cancel-all --yes
    python -m market_agent.execution flatten --reason "runaway agent" --yes

A halt blocks every risk-increasing order in every process that reads the same
halt file. Reduce-only exits and cancels keep working, so existing stops still
protect open positions.

Clearing a halt takes two people (blueprint 6.5, :mod:`market_agent.execution.halt_control`):
one registered operator requests the resume, a different one approves it
within 30 minutes (``--ttl-minutes``). Operators are identified by the
kernel's login uid (never ``SUDO_USER``); in production every step runs
through the privileged halt helper (:mod:`market_agent.execution.halt_helper`),
and ``--operator-token-file`` is development and test only. Development and
test may use ``resume --single-operator
--reason ... --operator NAME`` (loud warning); strict mode refuses it. Every
halt, request, approval and refusal is journaled (kind ``halt_control``).

``cancel-all`` cancels every resting order on the account, including stop and
take-profit orders. ``flatten`` halts first, cancels every resting order, then
closes every position at market. Both need ``ENABLE_LIVE_TRADING=true`` to act;
otherwise they print what they would do. Exit code 1 means at least one step
failed; read the ``failed`` list.

Order journal (SEC-06)::

    python -m market_agent.execution journal verify    # exit 1 on any chain break
    python -m market_agent.execution journal verify --against /mnt/offhost/journal
    python -m market_agent.execution journal tail -n 20
    python -m market_agent.execution journal ship      # copy new entries off-host

``verify`` checks every entry's sequence, hash link and (with
``ORDER_JOURNAL_KEY_FILE``) HMAC. ``ship`` copies entries newer than the ship
cursor to ``ORDER_JOURNAL_SHIP_DIR`` and/or ``ORDER_JOURNAL_SHIP_URL``.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import TYPE_CHECKING

from market_agent.execution.risk_guard import HaltSwitch, halt_path_from_env

if TYPE_CHECKING:
    from market_agent.exchange import HyperliquidRestReader


def _reader() -> HyperliquidRestReader:
    from market_agent.exchange import HyperliquidRestReader

    return HyperliquidRestReader()


def _journal_command(args: argparse.Namespace) -> int:
    from market_agent.execution import order_journal

    # SEC-06: the signer daemon's own journal ("signature" entries) is shipped
    # and verified with the order journal whenever SIGNER_JOURNAL_PATH is set
    # (--journal orders|signer|all; tail defaults to orders).
    # The funding bot's hedge journal (per hedge account) likewise whenever
    # FUNDING_HEDGE_ACCOUNT_ADDRESS is set (--journal hedge).
    selection = str(getattr(args, "journal", None) or ("orders" if args.journal_command == "tail" else "all"))
    want_orders = selection in {"orders", "all"}
    want_signer = selection == "signer" or (selection == "all" and order_journal.signer_journal_configured())
    want_hedge = selection == "hedge" or (selection == "all" and order_journal.hedge_journal_configured())
    try:
        journal = order_journal.OrderJournal.from_env() if want_orders else None
        signer = order_journal.signer_journal_from_env() if want_signer else None
        hedge = order_journal.hedge_journal_from_env() if want_hedge else None
    except order_journal.JournalError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}), file=sys.stderr)
        return 2

    def verify_one(target: order_journal.OrderJournal, against: str, filename: str = "") -> dict[str, object]:
        # Strict mode always requires signed entries.
        require = True if (args.require_hmac or order_journal.journal_required()) else None
        if against:
            verified = target.verify_against(against, filename=filename, require_hmac=require)
        else:
            verified = target.verify(require_hmac=require)
        if args.require_anchor and verified.entries and target.anchor() is None:
            verified.errors.append({"line": 0, "reason": f"high-water anchor {target.anchor_path} is missing"})
            verified.ok = False
        return {"path": str(target.path), **verified.as_dict()}

    def combine(results: dict[str, dict[str, object]]) -> tuple[dict[str, object], bool]:
        # One JSON object: the order journal's fields at the top level (as
        # before), the signer journal's under "signer"; "ok" covers both.
        ok = all(bool(item.get("ok")) for item in results.values())
        if "orders" not in results:
            if len(results) == 1:
                name, only = next(iter(results.items()))
                return {"journal": name, **only}, ok
            return {"ok": ok, **results}, ok
        output = dict(results["orders"])
        for name in ("signer", "hedge"):
            if name in results:
                output[name] = results[name]
                output["ok"] = ok
        return output, ok

    if args.journal_command == "verify":
        verified_all: dict[str, dict[str, object]] = {}
        if journal is not None:
            verified_all["orders"] = verify_one(journal, args.against)
        if signer is not None:
            against = order_journal.signer_offsite_dir(fallback=args.against) if args.against else ""
            verified_all["signer"] = verify_one(signer, against, order_journal.SIGNER_SHIP_FILENAME)
        if hedge is not None:
            verified_all["hedge"] = verify_one(hedge, args.against, hedge.path.name)
        output, ok = combine(verified_all)
        print(json.dumps(output, sort_keys=True))
        return 0 if ok else 1
    if args.journal_command == "tail":
        target = journal if journal is not None else signer if signer is not None else hedge
        if target is None:
            return 2
        for entry in target.tail(max(1, int(args.count))):
            print(json.dumps(entry, sort_keys=True))
        return 0
    shipped_all: dict[str, dict[str, object]] = {}
    if journal is not None:
        shipped_all["orders"] = order_journal.ship_pending(journal, order_journal.sinks_from_env(key=journal.hmac_key))
    if signer is not None:
        shipped_all["signer"] = order_journal.ship_signer_journal()
    if hedge is not None:
        shipped_all["hedge"] = order_journal.ship_hedge_journal()
    shipped, ok = combine(shipped_all)
    print(json.dumps(shipped, sort_keys=True))
    return 0 if ok else 1


def _resume_command(args: argparse.Namespace, switch: HaltSwitch) -> int:
    from market_agent.execution.halt_control import (
        DEFAULT_RESUME_TTL_SECONDS,
        HaltControl,
        HaltControlError,
        authenticate,
    )

    control = HaltControl(switch)
    if not (args.request or args.approve or args.single_operator or args.list):
        print("resume needs two people: `resume --request --reason ... --operator A`, then "
              "`resume --approve <request_id> --operator B` (B is not A). `resume --list` shows pending "
              "requests; development and test may use `--single-operator`.", file=sys.stderr)
        return 2
    try:
        if args.list:
            result: dict[str, object] = {"ok": True, "pending": control.pending(), "status": switch.status()}
        else:
            operator = authenticate(args.operator, token_file=args.operator_token_file,
                                    registry_path=args.operators)
            if args.request:
                ttl = float(args.ttl_minutes) * 60.0 if args.ttl_minutes else DEFAULT_RESUME_TTL_SECONDS
                result = control.request_resume(args.reason, operator, ttl_seconds=ttl)
            elif args.approve:
                result = control.approve_resume(args.approve, operator)
            else:
                result = control.single_operator_resume(args.reason, operator)
    except HaltControlError as exc:
        print(json.dumps({"ok": False, "refused": str(exc), "status": switch.status()}, sort_keys=True, default=str))
        return 1
    print(json.dumps(result, sort_keys=True, default=str))
    return 0 if result.get("ok") is not False else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m market_agent.execution")
    sub = parser.add_subparsers(dest="command", required=True)
    halt = sub.add_parser("halt", help="Block all risk-increasing orders")
    halt.add_argument("--reason", required=True)
    halt.add_argument("--actor", default="operator")
    resume = sub.add_parser("resume", help="Request, approve or list a two-person halt resume")
    mode = resume.add_mutually_exclusive_group()
    mode.add_argument("--request", action="store_true", help="Ask for the halt to be cleared (step 1 of 2)")
    mode.add_argument("--approve", default="", metavar="REQUEST_ID",
                      help="Approve another operator's pending request and clear the halt (step 2 of 2)")
    mode.add_argument("--single-operator", action="store_true",
                      help="Development and test only: request and approve in one step (refused in strict mode)")
    mode.add_argument("--list", action="store_true", help="Show pending resume requests")
    resume.add_argument("--reason", default="", help="Why trading may resume (with --request/--single-operator)")
    resume.add_argument("--operator", default="", help="Your registered operator id (ops/operators.json)")
    resume.add_argument("--operator-token-file", default=None,
                        help="Your operator token (development and test only; production uses your login uid)")
    resume.add_argument("--operators", default=None, help="Operator registry (default ops/operators.json)")
    resume.add_argument("--ttl-minutes", type=float, default=30.0, help="Request lifetime (default 30)")
    sub.add_parser("status", help="Show halt status")
    cancel = sub.add_parser("cancel-all", help="Cancel every resting order, including stops")
    cancel.add_argument("--yes", action="store_true", help="Confirm")
    flat = sub.add_parser("flatten", help="Halt, cancel every order and close every position")
    flat.add_argument("--reason", required=True)
    flat.add_argument("--yes", action="store_true", help="Confirm")
    journal = sub.add_parser("journal", help="Verify, tail or ship the order journal")
    journal_sub = journal.add_subparsers(dest="journal_command", required=True)
    verify = journal_sub.add_parser("verify", help="Check the whole hash chain")
    verify.add_argument("--journal", choices=("orders", "signer", "hedge", "all"), default=None,
                        help="default all: orders, plus the signer journal when SIGNER_JOURNAL_PATH is set "
                             "and the hedge journal when FUNDING_HEDGE_ACCOUNT_ADDRESS is set")
    verify.add_argument("--require-hmac", action="store_true", help="Fail when entries are not signed")
    verify.add_argument("--against", default="", metavar="OFFSITE_DIR",
                        help="Also compare with the off-host copy shipped to this directory")
    verify.add_argument("--require-anchor", action="store_true",
                        help="Fail when the high-water anchor is missing for a non-empty journal")
    tail = journal_sub.add_parser("tail", help="Print the last entries")
    tail.add_argument("-n", "--count", type=int, default=20)
    tail.add_argument("--journal", choices=("orders", "signer", "hedge"), default=None, help="default orders")
    ship = journal_sub.add_parser("ship", help="Copy new entries to the configured off-host sinks")
    ship.add_argument("--journal", choices=("orders", "signer", "hedge", "all"), default=None,
                      help="default all: orders, plus the signer journal when SIGNER_JOURNAL_PATH is set "
                           "and the hedge journal when FUNDING_HEDGE_ACCOUNT_ADDRESS is set")
    args = parser.parse_args(argv)
    if args.command == "journal":
        return _journal_command(args)
    switch = HaltSwitch(halt_path_from_env())
    if args.command in {"cancel-all", "flatten"} and not args.yes:
        print(f"Refusing to run {args.command} without --yes.", file=sys.stderr)
        return 2
    if args.command == "halt":
        result = switch.halt(args.reason, actor=args.actor)
    elif args.command == "resume":
        return _resume_command(args, switch)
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
