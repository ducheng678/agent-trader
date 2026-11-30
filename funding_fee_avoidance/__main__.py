from __future__ import annotations

import argparse
import json
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from market_agent.security.environment import clear_real_orders, declare_real_orders

from .config import StrategyConfig
from .models import HedgeSnapshot, parse_utc_datetime
from .service import FundingHedgeService


UTC = timezone.utc


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Temporarily hedge a paying Hyperliquid position in an independent "
            "subaccount/wallet without modifying the primary position."
        )
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        help="Evaluate offline JSON instead of reading Hyperliquid.",
    )
    parser.add_argument(
        "--now",
        help="Override evaluation time with an ISO-8601 timestamp (offline only).",
    )
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Keep polling; default is one evaluation.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help=(
            "Allow hedge-account orders. Also requires "
            "FUNDING_HEDGE_EXECUTE=true; never routes an order to the primary."
        ),
    )
    return parser


def _read_snapshot(path: Path) -> List[HedgeSnapshot]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    raw_snapshots = payload.get("snapshots") if isinstance(payload, dict) else payload
    if not isinstance(raw_snapshots, list):
        raise ValueError("snapshot must be a list or an object containing snapshots")
    return [HedgeSnapshot.from_mapping(item) for item in raw_snapshots]


def _render(report: Dict[str, Any]) -> None:
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


class HedgeLeaseLost(RuntimeError):
    """Another funding bot holds the hedge account's lease now."""


def acquire_hedge_lease(
    config: StrategyConfig,
    *,
    env: Optional[Mapping[str, str]] = None,
    client: Any = None,
    stop: Optional[threading.Event] = None,
) -> Any:
    """SAFE-07: block (standby) until this process holds the hedge account's lease.

    The lease is keyed by the hedge account and network
    (:func:`market_agent.execution.lease.lease_key`), so it never competes
    with the trader's lease on the primary account. Returns the installed
    :class:`~market_agent.execution.lease.RedisLease` (the gateway's fencing
    checks and the signer request carry its token), or None when no lease
    backend is configured. A standby places no order while it waits, and it
    can only take over once the previous holder's key has expired (the
    previous holder, on seeing a newer token, is refused every action and
    stops). After a takeover the bot's cycles are reconciled by client order
    id as on any start, and the policy refuses new exposure next to a hedge
    position this process's cycle store does not track
    (``untracked_hedge_position``).
    """
    from market_agent.execution import lease as trader_lease

    lease_config = trader_lease.LeaseConfig.from_env(env)
    if not lease_config.configured:
        return None
    if client is None:
        held = trader_lease.RedisLease.from_config(
            lease_config, account_address=config.hedge_account_address, network=config.network)
    else:
        held = trader_lease.RedisLease(client, account_address=config.hedge_account_address,
                                       network=config.network, ttl_ms=lease_config.ttl_ms)
    reported: Dict[str, str] = {}

    def on_wait(reason: str) -> None:
        if reported.get("reason") != reason:
            reported["reason"] = reason
            print(f"[funding_lease] standby: {held.key} {reason}; waiting", file=sys.stderr, flush=True)

    if not held.wait_acquire(stop, poll_seconds=lease_config.wait_poll_seconds, on_wait=on_wait):
        return None
    if held.token is None or held.status() != trader_lease.HELD:
        raise HedgeLeaseLost(f"hedge lease {held.key} acquired without a usable fencing token")
    trader_lease.install_lease(held)
    print(f"[funding_lease] holding {held.key} with fencing token {held.token}", file=sys.stderr, flush=True)
    return held


def release_hedge_lease(held: Any) -> None:
    from market_agent.execution import lease as trader_lease

    if held is None:
        return
    held.release()
    if trader_lease.active_lease() is held:
        trader_lease.install_lease(None)


def _check_hedge_lease(held: Any) -> None:
    """Like the trader: a lost lease (another holder or a newer fencing token) stops this process."""
    from market_agent.execution import lease as trader_lease

    if held is not None and held.status() == trader_lease.LOST:
        raise HedgeLeaseLost(f"hedge lease {held.key} lost (token {held.token}); another funding bot holds it")


EXECUTE_SOURCE = "funding_fee_avoidance --execute"


def check_execute_policy(env: Optional[Mapping[str, str]] = None) -> Any:
    """Refuse to start ``--execute`` unless the hedge guard's policy loads for real orders.

    Called after :func:`~market_agent.security.environment.declare_real_orders`,
    so the preset is chosen as for live trading: dev and shadow are refused,
    the testnet preset refuses mainnet, the release must be listed and (in
    the strict process this now is) signed. Returns the hedge limits.
    """
    from market_agent.execution.gateway.funding import hedge_risk_limits
    from market_agent.execution.risk_guard import RiskLimits

    return hedge_risk_limits(RiskLimits.from_env(env), env)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.now and args.snapshot is None:
        parser.error("--now requires --snapshot")
    if args.now and args.watch:
        parser.error("--now cannot be combined with --watch")
    if args.execute and args.snapshot is not None:
        parser.error("--execute cannot be combined with --snapshot")
    if args.execute and not args.watch:
        parser.error("--execute requires --watch so an opened hedge is managed to flat")
    held_lease: Any = None
    lost = threading.Event()
    if args.execute:
        # Real hedge orders count as live trading for the security policy:
        # strict mode, and the dev and shadow presets are refused (review7 H1).
        declare_real_orders(EXECUTE_SOURCE)
    try:
        config = StrategyConfig.from_env()
        if args.execute:
            check_execute_policy()
            # Only hedge orders need the lease; a dry run never sends one.
            held_lease = acquire_hedge_lease(config)
            if held_lease is not None:
                held_lease.start_renewal(on_lost=lost.set)
        service = FundingHedgeService(config) if args.snapshot is None else None
        fixed_now = parse_utc_datetime(args.now, "now") if args.now else None
        while True:
            _check_hedge_lease(held_lease)
            now = fixed_now or datetime.now(tz=UTC)
            if args.snapshot is not None:
                snapshots = _read_snapshot(args.snapshot)
                output = FundingHedgeService.evaluate_snapshots(
                    config, snapshots, now
                )
            else:
                assert service is not None
                output = service.run_once(now, execute=args.execute)
            _render(output)
            if not args.watch:
                return 0
            lost.wait(config.poll_seconds)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"funding_fee_avoidance: {exc}", file=sys.stderr)
        return 2
    finally:
        release_hedge_lease(held_lease)
        if args.execute:
            clear_real_orders(EXECUTE_SOURCE)


if __name__ == "__main__":
    raise SystemExit(main())
