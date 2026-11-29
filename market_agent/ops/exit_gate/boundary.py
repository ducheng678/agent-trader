"""Run the hard-limit boundary suite and keep its JUnit result as exit-gate evidence.

    python -m market_agent.ops.exit_gate boundary-run [--out runtime/exit_gate/evidence/boundary]

Writes ``<out>/junit.xml`` (pytest's own JUnit output) and ``<out>/latest.json``::

    {"schema": "exit-gate-boundary-run-v1", "ran_at": ISO, "tests": <suite path>,
     "tests_sha256": <sha256 of the suite file>, "code_revision": <git HEAD>,
     "exit_code": <pytest exit code>, "junit": "junit.xml",
     "summary": {"tests": n, "failures": n, "errors": n, "skipped": n}}

The checker re-reads the JUnit file instead of trusting ``summary`` and
refuses a run whose ``tests_sha256`` differs from the suite as it is now.
"""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess  # nosec B404 - runs pytest on a repository test file
import sys
from typing import Any, Optional

from market_agent.ops.exit_gate.context import DEFAULT_EVIDENCE_DIR, REPOSITORY_ROOT
from market_agent.ops.exit_gate.dimensions import BOUNDARY_RUN_SCHEMA, parse_junit
from market_agent.ops.exit_gate.report import code_revision

DEFAULT_SUITE = REPOSITORY_ROOT / "market_agent_test_bundle" / "tests" / "test_exit_gate_boundaries.py"
DEFAULT_OUT = DEFAULT_EVIDENCE_DIR / "boundary"


def run_boundary_suite(*, tests: Path = DEFAULT_SUITE, out_dir: Path = DEFAULT_OUT,
                       now: Optional[datetime] = None, timeout: float = 900.0) -> tuple[int, dict[str, Any], Path]:
    """Run the suite with pytest; returns (pytest exit code, the run record, the record path)."""

    if not tests.is_file():
        raise FileNotFoundError(f"boundary suite not found: {tests}")
    out_dir.mkdir(parents=True, exist_ok=True)
    junit = out_dir / "junit.xml"
    started = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tests), f"--junitxml={junit}"]
    completed = subprocess.run(command, cwd=str(REPOSITORY_ROOT), timeout=timeout, check=False)  # nosec B603
    record = {
        "schema": BOUNDARY_RUN_SCHEMA, "ran_at": started.isoformat(timespec="seconds"), "tests": str(tests),
        "tests_sha256": sha256(tests.read_bytes()).hexdigest(), "code_revision": code_revision(),
        "exit_code": completed.returncode, "junit": junit.name,
        "summary": parse_junit(junit) or {"tests": 0, "failures": 0, "errors": 0, "skipped": 0},
    }
    path = out_dir / "latest.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return completed.returncode, record, path
