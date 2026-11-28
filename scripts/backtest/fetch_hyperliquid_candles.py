#!/usr/bin/env python3
"""Download Hyperliquid candles and funding history into a backtest tape.

Uses the public info endpoint (no key): ``candleSnapshot`` and ``fundingHistory``.
Writes ``data/backtest/<COIN>_<interval>_<start>_<end>.json`` in the format
``market_agent.backtest.tape.Tape`` loads. ``data/`` is gitignored.

Paging and rate limits:

* ``candleSnapshot`` returns at most 5000 bars per call (and only the most recent
  5000 bars of any interval are served at all); pages advance from the last bar.
* ``fundingHistory`` returns at most 500 prints per call; pages advance past the last print.
* Requests are spaced by ``--pause`` seconds (default 1.0; the info API allows about
  1200 weight per minute per IP and these calls weigh 20 plus extra per returned item),
  and HTTP 429 or 5xx responses are retried with exponential backoff.

Example::

    python scripts/backtest/fetch_hyperliquid_candles.py --coin BTC --interval 5m \\
        --start 2026-11-01 --end 2026-11-02
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

MAINNET_INFO_URL = "https://api.hyperliquid.xyz/info"
TESTNET_INFO_URL = "https://api.hyperliquid-testnet.xyz/info"
INTERVAL_MS = {"1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000, "30m": 1_800_000, "1h": 3_600_000}
CANDLE_PAGE = 5000
FUNDING_PAGE = 500
REPO_ROOT = Path(__file__).resolve().parents[2]

Poster = Callable[[dict[str, Any]], Any]


def parse_day(text: str) -> int:
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return int(parsed.timestamp() * 1000)


def make_poster(url: str, *, timeout: float = 20.0, retries: int = 5, pause: float = 1.0) -> Poster:
    last_call = [0.0]

    def post(body: dict[str, Any]) -> Any:
        delay = pause
        for attempt in range(retries + 1):
            wait = last_call[0] + pause - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            last_call[0] = time.monotonic()
            request = urllib.request.Request(  # noqa: S310 - fixed https URL
                url,
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "backtest-fetch/1.0"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                    return json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == retries:
                    raise
            except (urllib.error.URLError, TimeoutError):
                if attempt == retries:
                    raise
            time.sleep(delay)
            delay = min(delay * 2, 30.0)
        raise RuntimeError("unreachable")

    return post


def fetch_candles(post: Poster, coin: str, interval: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
    step = INTERVAL_MS[interval]
    rows: dict[int, dict[str, Any]] = {}
    cursor = start_ms
    while cursor < end_ms:
        page = post({"type": "candleSnapshot", "req": {"coin": coin, "interval": interval, "startTime": cursor, "endTime": end_ms}})
        if not page:
            break
        for bar in page:
            t = int(bar["t"])
            if start_ms <= t < end_ms:
                rows[t] = {"t": t, "T": int(bar.get("T", t + step - 1)), "o": float(bar["o"]), "h": float(bar["h"]),
                           "l": float(bar["l"]), "c": float(bar["c"]), "v": float(bar.get("v", 0.0))}
        last = max(int(bar["t"]) for bar in page)
        if last + step <= cursor or len(page) < CANDLE_PAGE:
            break
        cursor = last + step
    return [rows[t] for t in sorted(rows)]


def fetch_funding(post: Poster, coin: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
    rows: dict[int, dict[str, Any]] = {}
    cursor = start_ms
    while cursor < end_ms:
        page = post({"type": "fundingHistory", "coin": coin, "startTime": cursor, "endTime": end_ms})
        if not page:
            break
        for item in page:
            t = int(item["time"])
            if start_ms <= t <= end_ms:
                rows[t] = {"time": t, "rate": float(item["fundingRate"]), "premium": float(item.get("premium", 0.0) or 0.0)}
        last = max(int(item["time"]) for item in page)
        if last < cursor or len(page) < FUNDING_PAGE:
            break
        cursor = last + 1
    return [rows[t] for t in sorted(rows)]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--coin", required=True, help="Hyperliquid coin, e.g. BTC")
    parser.add_argument("--interval", default="5m", choices=sorted(INTERVAL_MS))
    parser.add_argument("--start", required=True, help="UTC start, ISO date or datetime")
    parser.add_argument("--end", required=True, help="UTC end (exclusive), ISO date or datetime")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "data" / "backtest"))
    parser.add_argument("--network", choices=("mainnet", "testnet"), default="mainnet")
    parser.add_argument("--pause", type=float, default=1.0, help="Seconds between requests")
    parser.add_argument("--no-funding", action="store_true")
    args = parser.parse_args(argv)

    start_ms, end_ms = parse_day(args.start), parse_day(args.end)
    if end_ms <= start_ms:
        parser.error("--end must be after --start")
    url = MAINNET_INFO_URL if args.network == "mainnet" else TESTNET_INFO_URL
    post = make_poster(url, pause=args.pause)
    coin = args.coin.upper()
    try:
        candles = fetch_candles(post, coin, args.interval, start_ms, end_ms)
        funding = [] if args.no_funding else fetch_funding(post, coin, start_ms, end_ms)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"fetch failed: {exc}", file=sys.stderr)
        return 2
    if not candles:
        print("no candles returned (Hyperliquid serves only the most recent 5000 bars per interval)", file=sys.stderr)
        return 1
    tape = {
        "interval": args.interval,
        "source": f"hyperliquid:{args.network}:info",
        "fetched_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "candles": {coin: candles},
        "funding": {coin: funding},
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = lambda ms: datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y%m%dT%H%M")  # noqa: E731
    path = out_dir / f"{coin}_{args.interval}_{stamp(start_ms)}_{stamp(end_ms)}.json"
    path.write_text(json.dumps(tape, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"wrote {len(candles)} candles and {len(funding)} funding prints to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
