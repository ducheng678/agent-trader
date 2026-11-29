"""Dry-run exit gate (blueprint 12.1): one command that checks every row together.

    python -m market_agent.ops.exit_gate check [--since ...] [--out DIR]

evaluates the six dimensions (reliability, action safety, security,
observability, maintainability, cost), the minimum-evidence rules and the
acceptance checklist, and writes a scorecard (``scorecard.json`` schema
``exit-gate-scorecard-v1`` and ``scorecard.md``) in which every evidence item
is ``PASS``, ``FAIL`` or ``NO-EVIDENCE`` and links the artifact it relied on.
``NO-EVIDENCE`` counts as a failure: the gate passes only on evidence.

The checker never reimplements a producer. It reads the signed release report
bundle (``market_agent.evaluation``), the online evaluation outputs
(``market_agent.evaluation.online``), the convergence comparison store, the
approval store, the spend ledger (``market_agent.ops.budget_ledger``), saved
decision replays (``market_agent.ops.replay``), the SEC-19 convergence gate
(``market_agent.security.maintenance``), the prompt bundles, the model policy
and the security policy releases, plus drill records operators write with
``drill-record`` (schema in :mod:`.drills`).

Modules: :mod:`.model` (statuses), :mod:`.context` (where evidence lives),
:mod:`.dimensions`, :mod:`.acceptance` (minimum evidence, checklist,
go/no-go), :mod:`.report`, :mod:`.drills`, :mod:`.alerts`
(``fire-test-alert``), :mod:`.boundary` (``boundary-run``). Runbook:
``ops/runbooks/exit-gate.md``.
"""

from market_agent.ops.exit_gate.drills import DRILL_KINDS, DRILL_SCHEMA, build_record, write_drill_record
from market_agent.ops.exit_gate.model import FAIL, NO_EVIDENCE, PASS

__all__ = ["DRILL_KINDS", "DRILL_SCHEMA", "FAIL", "NO_EVIDENCE", "PASS", "build_record", "write_drill_record"]
