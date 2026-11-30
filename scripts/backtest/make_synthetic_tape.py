#!/usr/bin/env python3
"""Regenerate the synthetic test tape and events under market_agent/backtest/fixtures/.

Deterministic (seeded) 5m BTC random walk over two days with hourly funding, plus
macro events at which the walk takes a directed jump so the momentum rule has
something to trade. Synthetic data only: it says nothing about real markets.
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[2] / "market_agent" / "backtest" / "fixtures"
START = datetime(2026, 1, 5, tzinfo=timezone.utc)
INTERVAL_MS = 300_000
BARS = 2 * 24 * 12

# (event_id, bar index of the print, impact, jump in bps applied over the next 3 bars, then drift bps per bar)
EVENTS = [
    ("cpi-up", 30, "high", 60.0, 4.0),
    ("pmi-flat", 70, "medium", 5.0, 0.0),
    ("nfp-down", 110, "high", -70.0, -5.0),
    ("fomc-up-fade", 160, "high", 45.0, -12.0),
    ("claims-small", 200, "high", 4.0, 0.0),
    ("ppi-up", 300, "high", 55.0, 3.0),
    ("retail-down", 360, "high", -65.0, -4.0),
    ("gdp-medium", 420, "medium", 30.0, 0.0),
    ("ism-down-fade", 470, "high", -50.0, 10.0),
    ("sentiment-up", 520, "high", 50.0, 3.0),
]


def build(seed: int) -> tuple[dict, list[dict]]:
    rng = random.Random(seed)  # noqa: S311 - synthetic data
    start_ms = int(START.timestamp() * 1000)
    shocks = {idx: (jump, drift) for _, idx, _, jump, drift in EVENTS}
    price = 95_000.0
    candles = []
    drift_left = 0
    drift_bps = 0.0
    jump_left = 0
    jump_step = 0.0
    for i in range(BARS):
        if i in shocks:
            jump, drift = shocks[i]
            jump_left, jump_step = 3, jump / 3.0
            drift_left, drift_bps = 24, drift
        move_bps = rng.gauss(0.0, 6.0)
        if jump_left > 0:
            move_bps += jump_step
            jump_left -= 1
        elif drift_left > 0:
            move_bps += drift_bps
            drift_left -= 1
        open_ = price
        close = open_ * (1.0 + move_bps / 1e4)
        wick_hi = abs(rng.gauss(0.0, 4.0)) / 1e4
        wick_lo = abs(rng.gauss(0.0, 4.0)) / 1e4
        high = max(open_, close) * (1.0 + wick_hi)
        low = min(open_, close) * (1.0 - wick_lo)
        t = start_ms + i * INTERVAL_MS
        candles.append({"t": t, "T": t + INTERVAL_MS - 1, "o": round(open_, 2), "h": round(high, 2), "l": round(low, 2), "c": round(close, 2), "v": round(rng.uniform(5, 50), 3)})
        price = close
    funding = [{"time": start_ms + h * 3_600_000, "rate": round(0.0000125 + rng.gauss(0.0, 0.00001), 8)} for h in range(1, 48)]
    tape = {"interval": "5m", "source": "synthetic", "candles": {"BTC": candles}, "funding": {"BTC": funding}}
    events = []
    for event_id, idx, impact, _, _ in EVENTS:
        t = start_ms + idx * INTERVAL_MS
        events.append(
            {
                "event_id": event_id,
                "symbol": "BTC",
                "event_time": datetime.fromtimestamp(t / 1000, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
                "decision_time": datetime.fromtimestamp((t + 3 * INTERVAL_MS) / 1000, tz=timezone.utc).isoformat().replace("+00:00", "Z"),
                "kind": "macro",
                "impact": impact,
                "title": f"Synthetic {event_id}",
            }
        )
    return tape, events


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(FIXTURES))
    parser.add_argument("--seed", type=int, default=20260105)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tape, events = build(args.seed)
    (out / "synthetic_btc_5m.json").write_text(json.dumps(tape, separators=(",", ":")) + "\n", encoding="utf-8")
    (out / "synthetic_events.json").write_text(json.dumps(events, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
