#!/usr/bin/env python3
"""Run the REL-09 chaos suite (release gate).

    python scripts/chaos/run.py [--scenario NAME ...] [--json] [--list]

Exit code 0 only when every scenario passes all five checks (backoff,
breaker, safe degradation, bounded, failure chain). The scenarios live in
``market_agent/convergence/chaos.py``; they are offline (fake provider,
exchange and Redis clients) and safe to run anywhere.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from market_agent.convergence.chaos import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
