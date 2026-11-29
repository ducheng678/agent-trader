"""Decision replay (blueprint OBS-06): rebuild one decision from its trace.

    python -m market_agent.ops.replay <trace_id> [--format markdown|json] [--rerun]

:mod:`.sources` reads every store a decision leaves behind (structured logs,
events, security verdicts, the order journal, convergence comparison rows,
workflow audit, Harness events and receipts, graph checkpoints, approvals,
the model spend ledger and the replay capture); :mod:`.report` orders them
into one timeline and renders it with secrets redacted; :mod:`.rerun`
re-executes the governed decision offline from the recorded inputs and diffs
the outcome; :mod:`.capture` records what a rerun needs.
"""

from market_agent.ops.replay.report import build_report, render_markdown
from market_agent.ops.replay.sources import ReplaySources, gather

__all__ = ["ReplaySources", "build_report", "gather", "render_markdown"]
