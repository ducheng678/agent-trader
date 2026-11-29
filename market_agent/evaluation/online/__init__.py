"""Online evaluation (blueprint 5.9, EVAL-11).

* :mod:`.shadow` - weekly shadow comparison report (legacy vs governed) from
  the convergence comparison store: agreement rate, would-have-traded counts
  and the R-multiple outcome comparison, per ISO week (markdown + JSON).
* :mod:`.review` - the weekly human review queue (SQLite): disagreements,
  large losses, no-trade on big moves, low-confidence trades, guardian vetoes,
  security verdicts and a 15% random sample; reviewers label items, and
  labelled items export to offline ``evaluation-case-v2`` cases.
* :mod:`.drift` - drift metrics against a 7-day baseline (event relevance
  rate, no-trade rate, direction mix, confidence PSI, agreement rate,
  calibration ECE on recent outcomes) written to ``drift.json``, which the
  trader exports as Prometheus gauges (``online_eval_*``; alert rules in
  ``ops/alerts/online-evaluation.rules.yml``).

CLI: ``python -m market_agent.evaluation.online run`` (scheduled daily by
``deploy/systemd/agent-trader-online-eval.timer``), ``... review list``,
``... review label``, ``... review export``.

The store is read only through :class:`market_agent.convergence.store.ComparisonStore`;
nothing here writes to it or places an order.
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_OUTPUT_DIR = Path("runtime") / "evaluation" / "online"
OUTPUT_DIR_ENV = "MARKET_AGENT_ONLINE_EVAL_DIR"
DRIFT_FILE_ENV = "MARKET_AGENT_ONLINE_EVAL_DRIFT_FILE"
DRIFT_FILE_NAME = "drift.json"


def output_dir(configured: str | Path | None = None) -> Path:
    if configured:
        return Path(configured)
    value = os.getenv("MARKET_AGENT_ONLINE_EVAL_DIR", "").strip()
    return Path(value) if value else DEFAULT_OUTPUT_DIR


def drift_file(configured: str | Path | None = None) -> Path:
    """Where ``run`` writes, and the trader reads, the drift metrics."""

    if configured:
        return Path(configured)
    value = os.getenv("MARKET_AGENT_ONLINE_EVAL_DRIFT_FILE", "").strip()
    return Path(value) if value else output_dir() / DRIFT_FILE_NAME
