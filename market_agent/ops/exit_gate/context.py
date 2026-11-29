"""Where the exit gate looks for evidence, and the shared readers over those places.

Every reader is read-only on the evidence it inspects (SQLite stores are
opened ``mode=ro`` or only when the file already exists) and returns
``None`` when the evidence is not there, so a missing store becomes
``NO-EVIDENCE`` rather than an empty-but-passing measurement. The one
exception is the SEC-19 convergence gate, which records the attack-surface
snapshot it compares against under its own runtime directory, exactly as
``python -m market_agent.security.maintenance gate`` does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
import json
import math
import os
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Optional, Sequence

from market_agent.ops.exit_gate.drills import (
    DEFAULT_DRILLS_DIR,
    RECORDER_KEY_ENV,
    DrillSet,
    RecorderKeyError,
    load_drills,
    load_recorder_key,
    parse_time,
    recorder_key_path,
)
from market_agent.ops.exit_gate.operators import DEFAULT_OPERATORS, load_operators

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = REPOSITORY_ROOT / "config" / "exit_gate.json"
CONFIG_SCHEMA = "exit-gate-config-v1"
DEFAULT_EVIDENCE_DIR = Path("runtime") / "exit_gate" / "evidence"
DEFAULT_SCORECARD_DIR = Path("runtime") / "exit_gate" / "scorecards"


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != CONFIG_SCHEMA:
        raise ValueError(f"{path} is not an {CONFIG_SCHEMA} file")
    return data


def epoch_to_dt(value: Any) -> Optional[datetime]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return datetime.fromtimestamp(number, tz=timezone.utc)


def iso(moment: Optional[datetime]) -> Optional[str]:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds") if moment else None


def _ro(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=10.0)
    connection.row_factory = sqlite3.Row
    return connection


def read_shadow_rows(path: Path) -> Optional[list[dict[str, Any]]]:
    """Rows of the convergence comparison store (``None`` when the store is missing or unreadable)."""

    if not path.is_file():
        return None
    try:
        with _ro(path) as connection:
            rows = [dict(row) for row in connection.execute("SELECT * FROM shadow_decisions ORDER BY created_at")]
    except sqlite3.Error:
        return None
    for row in rows:
        for column, key in (("legacy_json", "legacy"), ("governed_json", "governed")):
            try:
                value = json.loads(row.pop(column, None) or "{}")
            except ValueError:
                value = {}
            row[key] = value if isinstance(value, dict) else {}
    return rows


def unbroken_window(rows: Sequence[Mapping[str, Any]], max_gap_seconds: float) -> list[Mapping[str, Any]]:
    """The latest stretch of rows with no gap longer than ``max_gap_seconds`` (rows sorted by time)."""

    if not rows:
        return []
    start = len(rows) - 1
    while start > 0 and float(rows[start]["created_at"]) - float(rows[start - 1]["created_at"]) <= max_gap_seconds:
        start -= 1
    return list(rows[start:])


@dataclass
class GateContext:
    """Paths and settings of one ``check`` run; the readers cache what they load."""

    now: datetime
    since: Optional[datetime] = None
    config_path: Path = DEFAULT_CONFIG_PATH
    report_dir: Path = REPOSITORY_ROOT / "evals" / "reports"
    prompt_digest: str = ""
    environment: str = "production"
    online_dir: Path = Path("runtime") / "evaluation" / "online"
    shadow_store: Path = Path("runtime") / "convergence" / "shadow.sqlite3"
    review_queue: Optional[Path] = None
    drills_dir: Path = DEFAULT_DRILLS_DIR
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR
    approvals_db: Optional[Path] = None
    policy_dir: Path = REPOSITORY_ROOT / "security" / "policy"
    prompts_root: Path = REPOSITORY_ROOT / "prompts"
    model_policy_path: Path = REPOSITORY_ROOT / "config" / "model_policy.json"
    calendar_dir: Path = REPOSITORY_ROOT / "knowledge" / "calendar"
    alert_rules_root: Path = REPOSITORY_ROOT
    runbooks_dir: Path = REPOSITORY_ROOT / "ops" / "runbooks"
    boundary_tests: Path = REPOSITORY_ROOT / "market_agent_test_bundle" / "tests" / "test_exit_gate_boundaries.py"
    security_runtime_dir: Path = Path("runtime") / "security"
    security_incidents: Optional[Path] = None
    security_coverage: list[Path] = field(default_factory=list)
    security_changes: Optional[Path] = None
    security_surface_inventory: Optional[Path] = None
    operators_path: Path = DEFAULT_OPERATORS
    recorder_key_file: Optional[Path] = None
    env: Mapping[str, str] = field(default_factory=lambda: dict(os.environ))

    @classmethod
    def from_environment(cls, *, now: Optional[datetime] = None, **overrides: Any) -> "GateContext":
        """Defaults from the variables the producers themselves read; ``overrides`` win when not ``None``."""

        env = dict(os.environ)
        from market_agent.convergence.config import ShadowSettings
        from market_agent.evaluation.online import output_dir

        defaults: dict[str, Any] = {
            "report_dir": Path(env.get("MARKET_AGENT_PROMPT_GATE_REPORT_DIR", "") or REPOSITORY_ROOT / "evals" / "reports"),
            "online_dir": output_dir(),
            "shadow_store": Path(ShadowSettings.from_env(env).store_path),
            "approvals_db": Path(env["WORKFLOW_APPROVAL_DATABASE_PATH"]) if env.get("WORKFLOW_APPROVAL_DATABASE_PATH")
            else None,
            "model_policy_path": Path(env.get("MODEL_POLICY_PATH", "") or REPOSITORY_ROOT / "config" / "model_policy.json"),
        }
        defaults.update({key: value for key, value in overrides.items() if value is not None})
        return cls(now=now or datetime.now(timezone.utc), env=env, **defaults)

    # ------------------------------------------------------------------ config

    @cached_property
    def config(self) -> dict[str, Any]:
        return load_config(self.config_path)

    def min_samples(self, name: str) -> int:
        entry = (self.config.get("min_samples") or {}).get(name) or {}
        return int(entry.get("min", 0))

    def target(self, name: str) -> float:
        return float((self.config.get("shadow_targets") or {})[name])

    # ------------------------------------------------------------------ shadow store

    @cached_property
    def shadow_rows_all(self) -> Optional[list[dict[str, Any]]]:
        rows = read_shadow_rows(self.shadow_store)
        if rows is None:
            return None
        if self.since is not None:
            floor = self.since.timestamp()
            rows = [row for row in rows if float(row.get("created_at") or 0.0) >= floor]
        return rows

    @cached_property
    def window_rows(self) -> Optional[list[Mapping[str, Any]]]:
        """The shadow window: the latest unbroken stretch of shadow decisions."""

        rows = self.shadow_rows_all
        if rows is None:
            return None
        gap = float((self.config.get("shadow_window") or {}).get("max_gap_days", 3)) * 86400.0
        return unbroken_window(rows, gap)

    @property
    def window_bounds(self) -> Optional[tuple[datetime, datetime]]:
        rows = self.window_rows
        if not rows:
            return None
        start, end = epoch_to_dt(rows[0]["created_at"]), epoch_to_dt(rows[-1]["created_at"])
        if start is None or end is None:
            return None
        return start, end

    # ------------------------------------------------------------------ review queue

    @property
    def review_queue_path(self) -> Path:
        return self.review_queue or self.online_dir / "review_queue.sqlite3"

    @cached_property
    def review_items(self) -> Optional[list[dict[str, Any]]]:
        path = self.review_queue_path
        if not path.is_file():
            return None
        from market_agent.evaluation.online.review import ReviewQueue

        try:
            queue = ReviewQueue(path)
        except sqlite3.Error:
            return None
        try:
            items = queue.items()
        finally:
            queue.close()
        if self.since is not None:
            floor = self.since.timestamp()
            items = [item for item in items if float(item.get("created_at") or 0.0) >= floor]
        return items

    # ------------------------------------------------------------------ drills and evidence files

    @cached_property
    def recorder(self) -> tuple[Optional[bytes], str]:
        """(recorder key, problem): records and boundary runs verify only with the recorder key."""

        path = self.recorder_key_file or recorder_key_path(self.env)
        if path is None:
            return None, f"{RECORDER_KEY_ENV} is not set (run the check as the recorder service user)"
        try:
            return load_recorder_key(path), ""
        except RecorderKeyError as error:
            return None, str(error)

    @property
    def recorder_key(self) -> Optional[bytes]:
        return self.recorder[0]

    @cached_property
    def operators(self) -> tuple[Any, str]:
        """(operator registry, problem)."""

        try:
            return load_operators(self.operators_path), ""
        except ValueError as error:
            return None, str(error)

    @cached_property
    def drills(self) -> DrillSet:
        registry, problem = self.operators
        return load_drills(self.drills_dir, since=self.since, key=self.recorder_key, operators=registry,
                           operators_problem=problem)

    def json_files(self, directory: Path) -> list[tuple[Path, dict[str, Any]]]:
        out: list[tuple[Path, dict[str, Any]]] = []
        if not directory.is_dir():
            return out
        for path in sorted(directory.glob("*.json")):
            if path.is_symlink():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(data, dict):
                out.append((path, data))
        return out

    def after_since(self, value: Any) -> bool:
        if self.since is None:
            return True
        moment = parse_time(value) if not isinstance(value, (int, float)) else epoch_to_dt(value)
        return moment is not None and moment >= self.since

    # ------------------------------------------------------------------ release report

    @cached_property
    def release_report(self) -> Optional[tuple[Path, dict[str, Any]]]:
        """Newest executed production-executor report in the report bundle directory."""

        root = self.report_dir
        if not root.is_dir():
            return None
        candidates: list[tuple[str, Path, dict[str, Any]]] = []
        for path in root.glob("*/report.json"):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(report, dict) or report.get("execution_mode") != "executed":
                continue
            if report.get("executor_kind") != "production" or not self.after_since(report.get("generated_at")):
                continue
            candidates.append((str(report.get("generated_at", "")), path, report))
        if not candidates:
            return None
        _, path, report = max(candidates, key=lambda item: (item[0], str(item[1])))
        return path, report

    # ------------------------------------------------------------------ budgets

    def ledger_location(self) -> Optional[str]:
        """Where the spend ledger lives, or ``None`` when none is configured or the file does not exist yet."""

        from market_agent.ops.budget_ledger import DEFAULT_LEDGER_PATH, BudgetLimits

        backend = str(self.env.get("LLM_BUDGET_BACKEND", "") or "").strip().lower()
        if backend == "postgres":
            return "postgres (MARKET_AGENT_POSTGRES_DSN)"
        path = str(self.env.get("LLM_BUDGET_DATABASE_PATH", "") or "").strip()
        if not path and BudgetLimits.from_env(self.env).shared_limits_set:
            path = DEFAULT_LEDGER_PATH
        return path if path and Path(path).is_file() else None
