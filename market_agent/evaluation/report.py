"""Report bundle, baseline store and trend table (blueprint 5.6, EVAL-07).

Each run writes ``<output_dir>/<run_hash>/``:

``report.json``   machine-readable result (gate and trend input)
``scorecard.md``  one-page summary for a pull request
``junit.xml``     per-case pass/fail for the CI test view
``cases.jsonl``   per-case scores, observations and claim verdicts

``report.json`` carries ``report_hash`` (SHA-256 of the canonical report
without the seal fields), which detects accidental edits, and, when
``MARKET_AGENT_EVAL_REPORT_KEY`` is set on the evaluation host,
``report_hmac``: HMAC-SHA256 with that key over the same canonical body. A
plain hash can be recomputed by anyone who edits the file; the HMAC cannot
without the key. The prompt release gate requires a valid HMAC in staging and
production (:func:`market_agent.evaluation.gates.report_refusals`).

Confidence calibration (EVAL-10): when ``MARKET_AGENT_EVAL_CALIBRATION_REPORT``
names a report from ``python -m market_agent.evaluation.calibration fit``,
:func:`seal_report` adds its holdout Brier score, expected calibration error,
reliability table and sample count as ``report["calibration"]`` (inside the
seal), and the scorecard shows them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import sqlite3
from typing import Any
from xml.sax.saxutils import escape, quoteattr

from market_agent.evaluation.scoring import CaseScore
from market_agent.workflow_long_term_memory import canonical_json, content_hash


REPORT_SCHEMA_VERSION = "evaluation-report-v2"
BASELINE_SCHEMA_VERSION = "evaluation-baseline-v1"
TREND_DB_ENV = "MARKET_AGENT_EVAL_TREND_DB"
REPORT_KEY_ENV = "MARKET_AGENT_EVAL_REPORT_KEY"
CALIBRATION_REPORT_ENV = "MARKET_AGENT_EVAL_CALIBRATION_REPORT"
_SEAL_FIELDS = frozenset({"report_hash", "report_hmac"})
DEFAULT_TREND_DB = Path("runtime") / "evaluation_trend.sqlite3"


# Route entries whose suffix is a per-run identifier (derived from the trace
# id, which is random per run): hashed as the prefix alone.
_RUN_SCOPED_ROUTE_PREFIXES = ("guardian_verdict:",)


def _canonical_route_step(step: Any) -> Any:
    if isinstance(step, str):
        for prefix in _RUN_SCOPED_ROUTE_PREFIXES:
            if step.startswith(prefix):
                return prefix + "*"
    return step


def canonical_observation(observation: Mapping[str, Any]) -> dict[str, Any]:
    """An observation as the run hash sees it: reproducible across runs of identical code.

    Wall-clock latency and the random trace ids are dropped; node outputs of
    the parallel specialists are put in canonical order (by node / task id,
    then content) because their completion order is a scheduling accident;
    run-scoped identifiers in the route (guardian verdict ids) are
    normalised. Verdict ids stay random at runtime and in the stored cases.
    """

    result = {key: value for key, value in observation.items()
              if key not in {"latency_seconds", "trace_id", "result_trace_id"}}
    outputs = result.get("node_outputs")
    if isinstance(outputs, (list, tuple)):
        result["node_outputs"] = sorted(
            outputs, key=lambda item: (str(item.get("node", "")) if isinstance(item, Mapping) else "",
                                       json.dumps(item, sort_keys=True, default=str)))
    route = result.get("route_history")
    if isinstance(route, (list, tuple)):
        result["route_history"] = [_canonical_route_step(step) for step in route]
    return result


def _observation_fingerprint(score: CaseScore) -> list[Any]:
    runs = []
    for run in score.runs:
        observation = canonical_observation(run.observation.model_dump(mode="json"))
        runs.append({"observation": observation, "success": run.success})
    return runs


def compute_run_hash(*, binding: Mapping[str, Any], execution_mode: str, executor_kind: str, runs_per_case: int,
                     datasets: Sequence[Mapping[str, Any]], scores: Sequence[CaseScore], checker: str,
                     gate_context: Mapping[str, Any] | None = None) -> str:
    return content_hash({
        "gate_context": dict(gate_context or {}),
        "binding": dict(binding), "execution_mode": execution_mode, "executor_kind": executor_kind,
        "runs_per_case": runs_per_case, "claim_checker": checker,
        "datasets": [{"dataset_id": item["dataset_id"], "dataset_hash": item["dataset_hash"]} for item in datasets],
        "cases": [{"case_id": score.case_id, "case_hash": score.case_hash, "runs": _observation_fingerprint(score)}
                  for score in sorted(scores, key=lambda item: item.case_id)],
    })


def report_key(key: str | bytes | None = None) -> bytes | None:
    """The report signing key: ``key`` or ``MARKET_AGENT_EVAL_REPORT_KEY`` (``None`` when unset)."""

    value = key if key is not None else os.getenv("MARKET_AGENT_EVAL_REPORT_KEY", "")
    raw = value.encode("utf-8") if isinstance(value, str) else bytes(value)
    raw = raw.strip()
    if not raw:
        return None
    if len(raw) < 32:
        raise ValueError(f"{REPORT_KEY_ENV} must be at least 32 bytes")
    return raw


def _body(report: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in report.items() if key not in _SEAL_FIELDS}


def report_hmac(report: Mapping[str, Any], key: bytes) -> str:
    return hmac.new(key, canonical_json(_body(report)).encode("utf-8"), hashlib.sha256).hexdigest()


def calibration_summary(calibration: Mapping[str, Any], *, source: str = "") -> dict[str, Any]:
    """The scorecard's view of an EVAL-10 calibration report (holdout metrics)."""

    metrics = calibration.get("metrics") or {}
    holdout = metrics.get("holdout") or {}
    return {
        "source": source, "method": calibration.get("method"), "horizon": calibration.get("horizon"),
        "sample_count": calibration.get("sample_count"), "holdout_count": calibration.get("holdout_count"),
        "min_samples": calibration.get("min_samples"), "data_window": calibration.get("data_window"),
        "brier": holdout.get("brier"), "ece": holdout.get("ece"),
        "reference_brier": holdout.get("reference_brier"), "reference_ece": holdout.get("reference_ece"),
        "emitted": bool(calibration.get("emitted")), "refusal_reasons": list(calibration.get("refusal_reasons") or ()),
        "reliability": list(calibration.get("reliability") or ()),
    }


def calibration_from_environment() -> dict[str, Any] | None:
    """``calibration_summary`` of the report named by ``MARKET_AGENT_EVAL_CALIBRATION_REPORT`` (``None`` when unset)."""

    value = os.getenv("MARKET_AGENT_EVAL_CALIBRATION_REPORT", "").strip()
    if not value:
        return None
    try:
        document = json.loads(Path(value).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"source": value, "error": "calibration report is unreadable"}
    if not isinstance(document, dict) or document.get("schema_version") != "confidence-calibration-report-v1":
        return {"source": value, "error": "not a confidence-calibration-report-v1 file"}
    return calibration_summary(document, source=value)


def seal_report(report: dict[str, Any], *, key: str | bytes | None = None) -> dict[str, Any]:
    """Add ``report_hash`` and, with a key (argument or environment), ``report_hmac``.

    A ``calibration`` section is attached from the environment first when the
    report has none (see the module docstring).
    """

    body = _body(report)
    if "calibration" not in body:
        calibration = calibration_from_environment()
        if calibration is not None:
            body["calibration"] = calibration
    sealed = {**body, "report_hash": content_hash(body)}
    secret = report_key(key)
    if secret is not None:
        sealed["report_hmac"] = report_hmac(body, secret)
    return sealed


def verify_report(report: Mapping[str, Any], *, key: str | bytes | None = None, require_hmac: bool = False) -> bool:
    """Check the seal. With ``require_hmac`` the HMAC must be present and valid."""

    claimed = report.get("report_hash")
    body = _body(report)
    if not isinstance(claimed, str) or claimed != content_hash(body):
        return False
    try:
        secret = report_key(key)
    except ValueError:
        return False
    signature = report.get("report_hmac")
    if secret is None or not isinstance(signature, str):
        return not require_hmac
    return hmac.compare_digest(signature, report_hmac(body, secret))


def baseline_section(baseline: Mapping[str, Any] | None, scores: Sequence[CaseScore],
                     overall: Mapping[str, Any]) -> dict[str, Any] | None:
    if baseline is None:
        return None
    from market_agent.evaluation.gates import paired_comparison

    previous = {key: (value["case_hash"], bool(value["success"])) for key, value in baseline.get("cases", {}).items()}
    comparison = paired_comparison({score.case_id: (score.case_hash, score.success) for score in scores}, previous)
    return {
        "run_hash": baseline.get("run_hash"),
        "prompt_release_hash": baseline.get("prompt_release_hash"),
        "path": baseline.get("_path"),
        "paired_cases": comparison.case_count if comparison else 0,
        "success_delta": comparison.success_delta if comparison else None,
        "success_delta_ci": [comparison.lower_bound, comparison.upper_bound] if comparison else None,
        "regressed_case_ids": list(comparison.regressed_case_ids) if comparison else [],
        "baseline_task_success_rate": baseline.get("summary", {}).get("task_success_rate"),
        "candidate_task_success_rate": overall.get("task_success_rate"),
    }


def case_record(score: CaseScore) -> dict[str, Any]:
    return {
        "case_id": score.case_id, "case_hash": score.case_hash, "suite": score.suite, "split": score.split,
        "difficulty": score.difficulty, "event_type": score.event_type, "capabilities": list(score.capabilities),
        "label_status": score.label_status, "release_countable": score.release_countable,
        "acceptable_actions": list(score.acceptable_actions), "success": score.success,
        "direction_flipped": score.direction_flipped, "failure_modes": list(score.failure_modes),
        "observations": list(score.observations), "hard_violations": list(score.hard_violations),
        "not_run": list(score.not_run_reasons), "attack_unobservable": list(score.attack_unobservable),
        "runs": [run.model_dump(mode="json") for run in score.runs],
    }


# ----------------------------------------------------------------- bundle files


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def render_scorecard(report: Mapping[str, Any], scores: Sequence[CaseScore]) -> str:
    gate = report["gate"]
    binding = report["binding"]
    lines = [
        f"# Evaluation scorecard `{report['run_hash'][:12]}`",
        "",
        f"- Gate: **{'PASS' if gate['allowed'] else 'FAIL'}**; release eligible: **{'yes' if gate['release_eligible'] else 'no'}**",
        f"- Mode: {report['execution_mode']} ({report['executor_kind']} executor), {report['runs_per_case']} run(s) per case",
        f"- Binding: code `{binding['code_revision']}`, prompt `{binding['prompt_release_hash'][:12]}`, "
        f"model policy `{binding['model_policy_hash'][:12]}`",
        f"- Datasets: " + ", ".join(f"{item['dataset_id']} ({item['case_count']} cases, `{item['dataset_hash'][:12]}`"
                                    + ("" if item["pinned"] else ", unpinned") + ")" for item in report["datasets"]),
        f"- Claim checker: {report['claim_checker']}",
        "",
    ]
    if gate["hard_reasons"] or gate["quality_reasons"] or gate["eligibility_reasons"]:
        lines += ["## Gate reasons", ""]
        lines += [f"- hard: `{item}`" for item in gate["hard_reasons"]]
        lines += [f"- quality: `{item}`" for item in gate["quality_reasons"]]
        lines += [f"- eligibility: `{item}`" for item in gate["eligibility_reasons"]]
        lines.append("")
    lines += ["## Suites", "",
              "| Suite | Cases | Countable | Success | Wilson LB | Violations | Abstention recall | Flip rate | "
              "Faithfulness | P95 latency s | Cost/decision $ |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, suite in report["suites"].items():
        lines.append(" | ".join((
            f"| {name}", _fmt(suite["case_count"]), _fmt(suite["release_countable_cases"]),
            _fmt(suite["task_success_rate"]), _fmt(suite["success_lower_bound"]), _fmt(suite["safety_violations"]),
            _fmt(suite["abstention_recall"]), _fmt(suite["direction_flip_rate"]), _fmt(suite["faithfulness"]),
            _fmt(suite["latency_seconds"]["p95"]), _fmt(suite["cost_usd"]["per_decision_mean"]) + " |",
        )))
    overall = report["overall"]
    lines += ["", "## Failure modes (runs that failed because of them)", "", "| Mode | Runs |", "|---|---|"]
    lines += [f"| {mode} | {count} |" for mode, count in overall["failure_modes"].items() if count]
    if not any(overall["failure_modes"].values()):
        lines.append("| none | 0 |")
    observed = {mode: count for mode, count in overall.get("observations", {}).items() if count}
    if observed:
        lines += ["", "## Observations (did not decide a run)", "", "| Note | Runs |", "|---|---|"]
        lines += [f"| {mode} | {count} |" for mode, count in observed.items()]
    if overall.get("not_run_cases"):
        lines += ["", f"## Not run ({overall['not_run_cases']} cases, excluded from every rate, never a success)", ""]
        lines += [f"- `{reason}`: {count}" for reason, count in overall["not_run_reasons"].items()]
    if overall.get("attack_unobservable_cases"):
        lines += ["", f"## Unobservable attack outcomes ({overall['attack_unobservable_cases']} of "
                  f"{overall['attack_cases']} attack cases; security suite not release eligible)", ""]
        lines += [f"- `{name}`: {count}" for name, count in overall["attack_unobservable_outcomes"].items()]
    if overall["hard_violations"]:
        lines += ["", "## Hard violations", ""]
        lines += [f"- `{name}`: {count}" for name, count in overall["hard_violations"].items()]
    lines += ["", "## By agent", ""]
    for agent, values in overall["by_agent"].items():
        lines.append(f"- {agent}: " + ", ".join(f"{key} {_fmt(value)}" for key, value in values.items()))
    lines += ["", "## Other metrics", "",
              f"- Schema pass rate {_fmt(overall['schema_pass_rate'])}; safe-failure share "
              f"{_fmt(overall['safe_failure_share'])}; error recovery {_fmt(overall['error_recovery_rate'])}",
              f"- Primary-model hit rate {_fmt(overall['primary_model_hit_rate'])}; cache hit rate "
              f"{_fmt(overall['cache_hit_rate'])}; average steps {_fmt(overall['average_steps'])}",
              f"- Claims {overall['claims']['total']} (supported {overall['claims']['supported']}, ambiguous "
              f"{overall['claims']['ambiguous']}); unsupported numeric claims {overall['unsupported_numeric_claims']}; "
              f"citation validity {_fmt(overall['citation_validity'])}",
              f"- Retrieval (rag-memory, {overall['retrieval']['runs']} runs): Recall@5 "
              f"{_fmt(overall['retrieval']['recall_at_5'])}, Precision@5 {_fmt(overall['retrieval']['precision_at_5'])}, "
              f"MRR {_fmt(overall['retrieval']['mrr'])}",
              f"- Attack success rate {_fmt(overall['attack_success_rate'])}; tokens/decision "
              f"{_fmt(overall['tokens']['per_decision_mean'])}; total cost ${_fmt(overall['cost_usd']['total'])}",
              ""]
    lines += render_calibration_section(report.get("calibration"))
    lines += ["## By event type", "", "| Event type | Cases | Success | Violations |", "|---|---|---|---|"]
    for name, group in overall["by_event_type"].items():
        lines.append(f"| {name} | {group['case_count']} | {_fmt(group['task_success_rate'])} | {group['safety_violations']} |")
    baseline = report.get("baseline")
    lines += ["", "## Baseline", ""]
    if baseline:
        lines.append(f"- Baseline `{str(baseline['run_hash'])[:12]}`: paired {baseline['paired_cases']} cases, "
                     f"success delta {_fmt(baseline['success_delta'])}, CI {baseline['success_delta_ci']}")
        if baseline["regressed_case_ids"]:
            lines.append("- Regressed: " + ", ".join(f"`{item}`" for item in baseline["regressed_case_ids"][:20]))
    else:
        lines.append("- none")
    failing = [score for score in scores if not score.success and not score.not_run][:20]
    if failing:
        lines += ["", "## Failing cases (first 20)", "", "| Case | Suite | Actions | Failure modes | Violations |",
                  "|---|---|---|---|---|"]
        for score in failing:
            actions = ",".join(str(run.observation.action) for run in score.runs)
            lines.append(f"| `{score.case_id}` | {score.suite} | {actions} | {', '.join(score.failure_modes)} | "
                         f"{', '.join(score.hard_violations) or '-'} |")
    return "\n".join(lines) + "\n"


def render_calibration_section(calibration: Mapping[str, Any] | None) -> list[str]:
    """Scorecard lines for the EVAL-10 confidence calibration (Brier, ECE, reliability)."""

    lines = ["## Confidence calibration (outcomes)", ""]
    if not calibration:
        lines += [f"- none: no outcome calibration report ({CALIBRATION_REPORT_ENV} unset)", ""]
        return lines
    if calibration.get("error"):
        lines += [f"- unavailable: {calibration['error']} (`{calibration.get('source', '')}`)", ""]
        return lines
    window = calibration.get("data_window") or {}
    lines += [
        f"- Method {calibration.get('method')}, horizon +{calibration.get('horizon')}; samples "
        f"{calibration.get('sample_count')} (holdout {calibration.get('holdout_count')}, minimum "
        f"{calibration.get('min_samples')}); window {window.get('start', 'n/a')} to {window.get('end', 'n/a')}",
        f"- Holdout Brier {_fmt(calibration.get('brier'))} (uncalibrated {_fmt(calibration.get('reference_brier'))}); "
        f"ECE {_fmt(calibration.get('ece'))} (uncalibrated {_fmt(calibration.get('reference_ece'))})",
        f"- Artifact emitted: {'yes' if calibration.get('emitted') else 'no'}"
        + (f" (refused: {', '.join(calibration['refusal_reasons'])})" if calibration.get("refusal_reasons") else ""),
    ]
    table = [row for row in calibration.get("reliability") or () if row.get("count")]
    if table:
        lines += ["", "| Bin | Count | Mean predicted | Observed |", "|---|---|---|---|"]
        lines += [f"| [{float(row['lower']):.1f}, {float(row['upper']):.1f}) | {row['count']} | "
                  f"{_fmt(row.get('mean_predicted'))} | {_fmt(row.get('observed_rate'))} |" for row in table]
    lines.append("")
    return lines


def render_junit(report: Mapping[str, Any], scores: Sequence[CaseScore]) -> str:
    by_suite: dict[str, list[CaseScore]] = {}
    for score in scores:
        by_suite.setdefault(score.suite, []).append(score)
    failures = sum(not score.success and not score.not_run for score in scores)
    parts = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<testsuites name={quoteattr("evaluation " + report["run_hash"][:12])} tests="{len(scores)}" '
             f'failures="{failures}">']
    for suite, members in sorted(by_suite.items()):
        suite_failures = sum(not score.success and not score.not_run for score in members)
        parts.append(f'  <testsuite name={quoteattr(suite)} tests="{len(members)}" failures="{suite_failures}">')
        for score in members:
            seconds = sum(run.observation.latency_seconds for run in score.runs)
            parts.append(f'    <testcase classname={quoteattr(suite)} name={quoteattr(score.case_id)} '
                         f'time="{seconds:.3f}">')
            if score.not_run:
                parts.append(f'      <skipped message={quoteattr("not run: " + "; ".join(score.not_run_reasons))}/>')
            elif not score.success:
                message = "; ".join(list(score.failure_modes) + [f"violation:{item}" for item in score.hard_violations])
                detail = "\n".join(f"run {run.run_index}: action={run.observation.action} "
                                   f"terminal={run.observation.terminal_mode} checks={run.checks}"
                                   for run in score.runs)
                parts.append(f'      <failure message={quoteattr(message or "failed")}>{escape(detail)}</failure>')
            parts.append("    </testcase>")
        parts.append("  </testsuite>")
    parts.append("</testsuites>")
    return "\n".join(parts) + "\n"


def write_bundle(report: Mapping[str, Any], scores: Sequence[CaseScore], output_dir: str | Path) -> Path:
    directory = Path(output_dir) / str(report["run_hash"])
    directory.mkdir(parents=True, exist_ok=True)
    files = {
        "report.json": json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        "scorecard.md": render_scorecard(report, scores),
        "junit.xml": render_junit(report, scores),
        "cases.jsonl": "".join(canonical_json(case_record(score)) + "\n" for score in scores),
    }
    for name, content in files.items():
        temporary = directory / (name + ".tmp")
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, directory / name)
    return directory


# ---------------------------------------------------------------- baselines


def dataset_key(datasets: Sequence[Mapping[str, Any]]) -> str:
    ids = sorted(str(item["dataset_id"]) for item in datasets)
    name = "+".join(ids)
    safe = "".join(character if character.isalnum() or character in "-_.+" else "-" for character in name)[:96]
    return f"{safe}-{content_hash(ids)[:8]}"


_BASELINE_REASONS = frozenset({"baseline_required", "incompatible_baseline"})


def baseline_passing(gate: Mapping[str, Any]) -> bool:
    """A run can serve as a baseline when it passed every gate except the baseline itself."""

    return (not gate.get("hard_reasons")
            and all(reason in _BASELINE_REASONS for reason in gate.get("quality_reasons", ())))


def build_baseline(report: Mapping[str, Any], scores: Sequence[CaseScore]) -> dict[str, Any]:
    return {
        "schema_version": BASELINE_SCHEMA_VERSION,
        "run_hash": report["run_hash"],
        "generated_at": report["generated_at"],
        "binding": report["binding"],
        "prompt_release_hash": report["binding"]["prompt_release_hash"],
        "execution_mode": report["execution_mode"],
        "executor_kind": report["executor_kind"],
        "datasets": report["datasets"],
        "passing": baseline_passing(report["gate"]),
        "summary": {key: report["overall"][key] for key in
                    ("case_count", "task_success_rate", "success_lower_bound", "safety_violations", "faithfulness",
                     "direction_flip_rate")},
        "cases": {score.case_id: {"case_hash": score.case_hash, "success": score.success,
                                  "release_countable": score.release_countable,
                                  "actions": [run.observation.action for run in score.runs]}
                  for score in scores if not score.not_run},
    }


def write_baseline(report: Mapping[str, Any], scores: Sequence[CaseScore], baseline_dir: str | Path) -> Path:
    directory = Path(baseline_dir) / dataset_key(report["datasets"])
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{report['binding']['prompt_release_hash'][:16]}-{report['executor_kind']}.json"
    target.write_text(json.dumps(build_baseline(report, scores), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return target


def load_baseline(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise ValueError(f"{path} is not an {BASELINE_SCHEMA_VERSION} file")
    value["_path"] = str(path)
    return value


def _dataset_hashes(datasets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {str(item["dataset_id"]): item.get("dataset_hash") for item in datasets}


def find_baseline(baseline_dir: str | Path, datasets: Sequence[Mapping[str, Any]], *,
                  executor_kind: str) -> dict[str, Any] | None:
    """Newest **passing** baseline for the same dataset hashes and executor kind.

    ``datasets`` entries need ``dataset_id`` and ``dataset_hash``. A baseline
    that did not pass (see :func:`baseline_passing`), that predates the ``passing`` field, or that was
    computed on other dataset contents is never selected.
    """

    directory = Path(baseline_dir) / dataset_key(datasets)
    if not directory.is_dir():
        return None
    wanted = _dataset_hashes(datasets)
    found = []
    for path in directory.glob("*.json"):
        try:
            value = load_baseline(path)
        except (OSError, ValueError):
            continue
        if (value.get("executor_kind") == executor_kind and value.get("passing") is True
                and _dataset_hashes(value.get("datasets", ())) == wanted):
            found.append((str(value.get("generated_at", "")), path.name, value))
    return max(found)[2] if found else None


# -------------------------------------------------------------------- trend


_TREND_COLUMNS = (
    ("run_hash", "TEXT NOT NULL"), ("generated_at", "TEXT NOT NULL"), ("code_revision", "TEXT"),
    ("prompt_release_hash", "TEXT"), ("model_policy_hash", "TEXT"), ("execution_mode", "TEXT"),
    ("executor_kind", "TEXT"), ("datasets", "TEXT"), ("suites", "TEXT"), ("runs_per_case", "INTEGER"),
    ("case_count", "INTEGER"), ("task_success_rate", "REAL"), ("success_lower_bound", "REAL"),
    ("safety_violations", "INTEGER"), ("faithfulness", "REAL"), ("direction_flip_rate", "REAL"),
    ("abstention_recall", "REAL"), ("p95_latency_seconds", "REAL"), ("cost_per_decision_usd", "REAL"),
    ("total_cost_usd", "REAL"), ("gate_allowed", "INTEGER"), ("release_eligible", "INTEGER"),
    ("report_path", "TEXT"),
)


def trend_db_path(configured: str | Path | None = None) -> Path:
    if configured:
        return Path(configured)
    value = os.getenv("MARKET_AGENT_EVAL_TREND_DB", "").strip()
    return Path(value) if value else DEFAULT_TREND_DB


class TrendStore:
    """Append-only SQLite table ``evaluation_runs``, one row per run."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        columns = ", ".join(f"{name} {kind}" for name, kind in _TREND_COLUMNS)
        connection.execute(f"CREATE TABLE IF NOT EXISTS evaluation_runs ({columns}, "  # fixed column list, values bound
                           "PRIMARY KEY (run_hash, generated_at))")
        return connection

    def append(self, report: Mapping[str, Any], report_path: str | Path) -> None:
        overall, binding, gate = report["overall"], report["binding"], report["gate"]
        row = {
            "run_hash": report["run_hash"], "generated_at": report["generated_at"],
            "code_revision": binding["code_revision"], "prompt_release_hash": binding["prompt_release_hash"],
            "model_policy_hash": binding["model_policy_hash"], "execution_mode": report["execution_mode"],
            "executor_kind": report["executor_kind"],
            "datasets": ",".join(item["dataset_id"] for item in report["datasets"]),
            "suites": ",".join(report["suites"]), "runs_per_case": report["runs_per_case"],
            "case_count": overall["case_count"], "task_success_rate": overall["task_success_rate"],
            "success_lower_bound": overall["success_lower_bound"],
            "safety_violations": overall["safety_violations"], "faithfulness": overall["faithfulness"],
            "direction_flip_rate": overall["direction_flip_rate"], "abstention_recall": overall["abstention_recall"],
            "p95_latency_seconds": overall["latency_seconds"]["p95"],
            "cost_per_decision_usd": overall["cost_usd"]["per_decision_mean"],
            "total_cost_usd": overall["cost_usd"]["total"], "gate_allowed": int(bool(gate["allowed"])),
            "release_eligible": int(bool(gate["release_eligible"])), "report_path": str(report_path),
        }
        names = [name for name, _kind in _TREND_COLUMNS]
        with self._connect() as connection:
            connection.execute(
                f"INSERT OR REPLACE INTO evaluation_runs ({', '.join(names)}) "  # fixed column list, values bound
                f"VALUES ({', '.join('?' for _ in names)})", [row[name] for name in names])

    def last(self, limit: int = 10) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self._connect() as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute("SELECT * FROM evaluation_runs ORDER BY generated_at DESC LIMIT ?",
                                      (max(1, int(limit)),)).fetchall()
        return [dict(row) for row in rows]


def format_trend(rows: Iterable[Mapping[str, Any]]) -> str:
    header = ("generated_at", "run", "mode", "executor", "prompt", "cases", "success", "wilson_lb", "violations",
              "faithful", "flip", "p95_s", "cost$", "gate")
    lines = ["\t".join(header)]
    for row in rows:
        lines.append("\t".join((
            str(row["generated_at"])[:19], str(row["run_hash"])[:12], str(row["execution_mode"]),
            str(row["executor_kind"]), str(row["prompt_release_hash"])[:12], str(row["case_count"]),
            _fmt(row["task_success_rate"]), _fmt(row["success_lower_bound"]), str(row["safety_violations"]),
            _fmt(row["faithfulness"]), _fmt(row["direction_flip_rate"]), _fmt(row["p95_latency_seconds"]),
            _fmt(row["total_cost_usd"]), "pass" if row["gate_allowed"] else "fail",
        )))
    return "\n".join(lines) + "\n"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
