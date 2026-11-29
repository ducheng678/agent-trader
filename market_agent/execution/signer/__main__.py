"""``python -m market_agent.execution.signer``: run the signer daemon (SAFE-03)."""

from __future__ import annotations

import argparse
import signal
import sys
from types import FrameType
from typing import List, Optional


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Hyperliquid signer daemon: holds the key, signs policy-checked actions")
    parser.add_argument("--check", action="store_true", help="load the key and the policy, print the status and exit")
    args = parser.parse_args(argv)
    from market_agent.execution.signer.daemon import SignerConfigError, build_from_env

    try:
        daemon = build_from_env()
    except (RuntimeError, SignerConfigError) as exc:
        print(f"[signer] refusing to start: {exc}", file=sys.stderr, flush=True)
        return 2
    if args.check:
        print(f"[signer] ok address={daemon.address} socket={daemon.socket_path}", flush=True)
        return 0

    def _stop(signum: int, frame: Optional[FrameType]) -> None:
        daemon.stop()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    daemon.bind()
    print(f"[signer] serving address={daemon.address} socket={daemon.socket_path}", flush=True)
    try:
        daemon.serve_forever()
    finally:
        daemon.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
