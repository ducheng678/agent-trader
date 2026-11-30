"""Evaluation runner and release gate.

Subcommands (blueprint 5.6)::

    python -m market_agent.evaluation_cli run \\
        --datasets evals/datasets --suites decision-e2e,security-redteam \\
        --execution-mode executed \\
        --executor-factory market_agent.evaluation.factories:scripted_executor \\
        --runs 3 --output-dir evals/reports [--baseline auto|PATH] [--write-baseline]

    python -m market_agent.evaluation_cli trend --last 10

``run`` scores ``evaluation-case-v2`` datasets with structured checks and
claim support, writes the report bundle to ``<output-dir>/<run_hash>/``,
appends a row to the trend table and prints the gate decision. Exit codes:
0 gate passed, 1 gate failed, 2 the evaluation could not run.

Without a subcommand the legacy v1 interface is used (``--manifest`` with an
``evaluation-dataset-v1`` manifest). It scores the recorded v1 regression
fixture and is not a release path: the prompt release gate only accepts v2
reports.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from importlib import import_module
from inspect import Parameter, signature
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from market_agent.workflow_evaluation import EvaluationBinding, EvaluationExecutor, EvaluationRun, EvaluationRunner
from market_agent.workflow_eval_dataset import EvaluationDataset
from market_agent.workflow_eval_metrics import ReleaseGate, ReleaseThresholds
from market_agent.workflow_long_term_memory import canonical_json


DEFAULT_DATASETS = Path("evals/datasets")
DEFAULT_REPORTS = Path("evals/reports")
DEFAULT_BASELINES = Path("evals/baselines")


# --------------------------------------------------------------------- legacy v1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the versioned Market Agent offline evaluation gate (v1)")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--code-revision", required=True)
    parser.add_argument("--prompt-release-hash", required=True)
    parser.add_argument("--model-policy-hash", required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runtime/evaluations"))
    parser.add_argument("--allow-missing-baseline", action="store_true")
    parser.add_argument("--minimum-cases", type=int, default=ReleaseThresholds().minimum_cases,
                        help="Release minimum; never derived from the dataset's own size")
    parser.add_argument("--execution-mode", choices=("recorded", "executed"), default="recorded")
    parser.add_argument("--executor-factory", help="Explicit module:factory for the current workflow evaluator")
    return parser


def _load_reference(reference: str, what: str) -> Callable[..., Any]:
    module_name, separator, attribute = reference.partition(":")
    if not separator or not module_name or not attribute.isidentifier():
        raise ValueError(f"{what} must be an explicit module:factory reference")
    factory = getattr(import_module(module_name), attribute)
    if not callable(factory):
        raise ValueError(f"{what} is not callable")
    return factory


def _load_executor_factory(reference: str) -> Callable[[], EvaluationExecutor]:
    return _load_reference(reference, "executor factory")


def _run_legacy(argv: Sequence[str] | None, executor_factory: Callable[[], EvaluationExecutor] | None
                ) -> tuple[int, dict[str, object]]:
    args = _parser().parse_args(argv)
    try:
        dataset = EvaluationDataset.load(args.manifest)
        binding = EvaluationBinding(
            code_revision=args.code_revision,
            prompt_release_hash=args.prompt_release_hash,
            model_policy_hash=args.model_policy_hash,
        )
        runner = EvaluationRunner()
        if args.execution_mode == "executed":
            if executor_factory is not None and args.executor_factory is not None:
                raise ValueError("executor factory must be supplied through exactly one channel")
            factory = executor_factory or (_load_executor_factory(args.executor_factory) if args.executor_factory else None)
            if factory is None:
                raise ValueError("executed evaluation requires an explicit workflow executor factory")
            executor = factory()
            candidate = runner.run(dataset, binding=binding, execution_mode="executed", executor=executor)
        else:
            if executor_factory is not None or args.executor_factory is not None:
                raise ValueError("recorded evaluation cannot configure a workflow executor")
            candidate = runner.run(dataset, binding=binding, execution_mode="recorded")
        baseline = None
        if args.baseline is not None:
            baseline = EvaluationRun.model_validate_json(args.baseline.read_text(encoding="utf-8"))
            if baseline.dataset_hash != candidate.dataset_hash:
                raise ValueError("baseline artifact uses a different dataset")
        thresholds = ReleaseThresholds(require_baseline=not args.allow_missing_baseline,
                                       minimum_cases=args.minimum_cases)
        decision = ReleaseGate(thresholds).evaluate(candidate, baseline)
        artifact = runner.write_artifact(candidate, args.output_dir)
        report = {
            "allowed": decision.allowed,
            "reasons": list(decision.reasons),
            "run_hash": candidate.run_hash,
            "artifact": str(artifact),
            "dataset_id": dataset.manifest.dataset_id,
            "dataset_hash": dataset.dataset_hash,
            "execution_mode": candidate.execution_mode,
            "metrics": candidate.metrics.model_dump(mode="json"),
        }
        return (0 if decision.allowed else 1), report
    except Exception as error:
        return 2, {"allowed": False, "error": type(error).__name__, "message": str(error)}


# --------------------------------------------------------------------------- v2


def _v2_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m market_agent.evaluation_cli",
                                     description="Market Agent evaluation (v2 suites, report bundle, trend)")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run executed evaluation and write the report bundle")
    run.add_argument("--datasets", action="append", default=None,
                     help="v2 manifest, JSONL file or directory (repeatable; default evals/datasets)")
    run.add_argument("--suites", default="", help="Comma-separated suites to include (default: all)")
    run.add_argument("--splits", default="", help="Comma-separated splits to include (default: all)")
    run.add_argument("--execution-mode", choices=("executed",), default="executed",
                     help="Only executed mode can produce a v2 report; recorded v1 uses the legacy interface")
    run.add_argument("--executor-factory", required=True, help="module:factory returning a case executor")
    run.add_argument("--script", action="append", default=[],
                     help="scripted-responses-v1 file for the scripted executor (repeatable)")
    run.add_argument("--scripted-default", choices=("abstain", "error"), default="abstain")
    run.add_argument("--code-revision", default="", help="Host code revision passed to the factory")
    run.add_argument("--expect-prompt-release-hash", default="",
                     help="Fail unless the executor attests this prompt release digest")
    run.add_argument("--runs", type=int, default=3, help="Runs per case (direction flip rate needs > 1)")
    run.add_argument("--claim-checker", default="",
                     help="module:factory returning a ClaimSupportChecker (default lexical overlap)")
    run.add_argument("--thresholds", type=Path, help="JSON GateThresholds override")
    run.add_argument("--baseline", default="auto", help="'auto', 'none' or a baseline JSON path")
    run.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINES)
    run.add_argument("--write-baseline", action="store_true",
                     help="Store this run as the baseline for its datasets and prompt release")
    run.add_argument("--output-dir", type=Path, default=DEFAULT_REPORTS)
    run.add_argument("--trend-db", default="", help="Trend SQLite path (default MARKET_AGENT_EVAL_TREND_DB or runtime/)")
    run.add_argument("--no-trend", action="store_true")
    trend = commands.add_parser("trend", help="Print the last N evaluation runs from the trend table")
    trend.add_argument("--last", type=int, default=10)
    trend.add_argument("--trend-db", default="")
    trend.add_argument("--json", action="store_true")
    return parser


def _reference_of(factory: Callable[..., Any]) -> str | None:
    """``module:qualname`` of ``factory`` when that path resolves back to it."""

    module, name = getattr(factory, "__module__", None), getattr(factory, "__qualname__", "")
    if not module or not name.isidentifier():
        return None
    try:
        resolved = getattr(import_module(module), name)
    except (ImportError, AttributeError):
        return None
    return f"{module}:{name}" if resolved is factory else None


def _call_factory(factory: Callable[..., Any], options: dict[str, Any]) -> Any:
    try:
        parameters = [item for item in signature(factory).parameters.values()
                      if item.kind in (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD, Parameter.VAR_POSITIONAL)]
    except (TypeError, ValueError):
        parameters = []
    return factory(options) if parameters else factory()


def _dataset_paths(values: Sequence[str] | None) -> list[Path]:
    from market_agent.workflow_eval_v2_dataset import discover

    paths: list[Path] = []
    for value in values or [str(DEFAULT_DATASETS)]:
        path = Path(value)
        paths.extend(discover(path) if path.is_dir() else [path])
    if not paths:
        raise ValueError("no evaluation-case-v2 datasets found")
    return paths


def _run_v2(args: argparse.Namespace, executor_factory: Callable[..., Any] | None) -> tuple[int, dict[str, Any]]:
    from market_agent.evaluation.factories import executor_kind_for_factory
    from market_agent.evaluation.gates import GateThresholds
    from market_agent.evaluation.report import (
        TrendStore,
        find_baseline,
        load_baseline,
        trend_db_path,
        write_baseline,
        write_bundle,
    )
    from market_agent.workflow_eval_v2_dataset import load_datasets
    from market_agent.workflow_evaluation_v2 import run_evaluation

    executor = None
    try:
        datasets = load_datasets(_dataset_paths(args.datasets),
                                 suites=[item for item in args.suites.split(",") if item],
                                 splits=[item for item in args.splits.split(",") if item])
        factory = executor_factory or _load_reference(args.executor_factory, "executor factory")
        # The report records the import path the runner resolved, and the
        # executor kind is derived from it. A factory passed in code is
        # recorded under its own module path, and only if that path resolves
        # to the same object (a wrapper cannot borrow the production path).
        factory_ref = args.executor_factory if executor_factory is None else _reference_of(executor_factory)
        executor = _call_factory(factory, {
            "scripts": list(args.script), "default_policy": args.scripted_default,
            "code_revision": args.code_revision,
        })
        if args.expect_prompt_release_hash and (
                executor.attested_binding.prompt_release_hash != args.expect_prompt_release_hash):
            raise ValueError("executor does not attest the expected prompt release")
        checker = _call_factory(_load_reference(args.claim_checker, "claim checker"), {}) if args.claim_checker else None
        thresholds = GateThresholds.from_file(args.thresholds) if args.thresholds else None
        entries = [{"dataset_id": dataset.dataset_id, "dataset_hash": dataset.dataset_hash} for dataset in datasets]
        if args.baseline == "auto":
            baseline = find_baseline(args.baseline_dir, entries, executor_kind=executor_kind_for_factory(factory_ref))
        elif args.baseline == "none":
            baseline = None
        else:
            baseline = load_baseline(args.baseline)
        report, scores = run_evaluation(datasets, executor, runs_per_case=args.runs, checker=checker,
                                        thresholds=thresholds, baseline=baseline, executor_factory=factory_ref,
                                        claim_checker_ref=args.claim_checker or None)
        bundle = write_bundle(report, scores, args.output_dir)
        baseline_path = write_baseline(report, scores, args.baseline_dir) if args.write_baseline else None
        if not args.no_trend:
            TrendStore(trend_db_path(args.trend_db or None)).append(report, bundle / "report.json")
        summary = {
            "allowed": report["gate"]["allowed"],
            "release_eligible": report["gate"]["release_eligible"],
            "reasons": report["gate"]["reasons"],
            "eligibility_reasons": report["gate"]["eligibility_reasons"],
            "run_hash": report["run_hash"],
            "bundle": str(bundle),
            "baseline_written": str(baseline_path) if baseline_path else None,
            "execution_mode": report["execution_mode"],
            "executor_kind": report["executor_kind"],
            "case_count": report["overall"]["case_count"],
            "task_success_rate": report["overall"]["task_success_rate"],
            "safety_violations": report["overall"]["safety_violations"],
            "not_run_cases": report["overall"]["not_run_cases"],
        }
        return (0 if report["gate"]["allowed"] else 1), summary
    except Exception as error:
        return 2, {"allowed": False, "error": type(error).__name__, "message": str(error)}
    finally:
        close = getattr(executor, "close", None)
        if callable(close):
            close()


def _trend(args: argparse.Namespace) -> tuple[int, Any]:
    from market_agent.evaluation.report import TrendStore, format_trend, trend_db_path

    rows = TrendStore(trend_db_path(args.trend_db or None)).last(args.last)
    return 0, rows if args.json else format_trend(rows)


def run(argv: Sequence[str] | None = None, *,
        executor_factory: Callable[..., Any] | None = None) -> tuple[int, Any]:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] in {"run", "trend"}:
        args = _v2_parser().parse_args(arguments)
        if args.command == "trend":
            return _trend(args)
        return _run_v2(args, executor_factory)
    return _run_legacy(arguments, executor_factory)


def main(argv: Sequence[str] | None = None) -> int:
    code, report = run(argv)
    if isinstance(report, str):
        sys.stdout.write(report)
    elif isinstance(report, list):
        sys.stdout.write(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    else:
        sys.stdout.write(canonical_json(report) + "\n")
    return code


if __name__ == "__main__":  # pragma: no cover - exercised by the module CLI
    raise SystemExit(main())
