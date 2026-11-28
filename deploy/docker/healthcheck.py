"""Container health probe: exit 0 when GET http://127.0.0.1:<port><path> returns 2xx.

    python deploy/docker/healthcheck.py --port-env TRADER_STATUS_PORT --default-port 9310
    python deploy/docker/healthcheck.py --port-env MARKET_AGENT_API_PORT --default-port 8080 --path /health/live

The slim image has no curl; this uses only the standard library.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.error
import urllib.request


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port-env", required=True, help="variable holding the port")
    parser.add_argument("--default-port", required=True, type=int)
    parser.add_argument("--path", default="/healthz")
    parser.add_argument("--timeout", type=float, default=3.0)
    args = parser.parse_args(argv)
    port = int(os.environ.get(args.port_env, "") or args.default_port)
    url = f"http://127.0.0.1:{port}{args.path}"
    try:
        with urllib.request.urlopen(url, timeout=args.timeout) as response:  # noqa: S310 - loopback only
            ok = 200 <= response.status < 300
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"unhealthy: {url}: {exc}", file=sys.stderr)
        return 1
    if not ok:
        print(f"unhealthy: {url}: HTTP {response.status}", file=sys.stderr)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
