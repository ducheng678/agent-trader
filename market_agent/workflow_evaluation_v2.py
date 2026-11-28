"""Executed v2 evaluation runner: datasets x runs -> scores -> report -> gate."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from market_agent.evaluation.gates import GateThresholds, evaluate_gate
from market_agent.evaluation.report import baseline_section, compute_run_hash, seal_report, utc_now
from market_agent.evaluation.scoring import (
    CaseScore,
    ClaimSupportChecker,
    LexicalOverlapChecker,
    aggregate,
    score_case,
    subgroup_summary,
    suite_report,
)
from market_agent.workflow_eval_v2_dataset import EvaluationDatasetV2
from market_agent.workflow_eval_v2_executor import CaseExecutor
from market_agent.workflow_evaluation import EvaluationBinding


EVALUATOR_VERSION = "structured-evaluator-v2"
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _display_path(path: str) -> str:
    """Repository-relative path, so reports and baselines carry no host paths."""

    resolved = Path(path).resolve()
    return str(resolved.relative_to(_REPOSITORY_ROOT)) if resolved.is_relative_to(_REPOSITORY_ROOT) else resolved.name


def run_evaluation(datasets: Sequence[EvaluationDatasetV2], executor: CaseExecutor, *, runs_per_case: int = 3,
                   checker: ClaimSupportChecker | None = None, thresholds: GateThresholds | None = None,
                   baseline: Mapping[str, Any] | None = None) -> tuple[dict[str, Any], list[CaseScore]]:
    if not 1 <= runs_per_case <= 10:
        raise ValueError("runs per case must be between 1 and 10")
    checker = checker or LexicalOverlapChecker()
    binding = EvaluationBinding.model_validate(executor.attested_binding)
    binding_verified = True
    scores: list[CaseScore] = []
    cases = sorted((case for dataset in datasets for case in dataset.cases), key=lambda item: item.case_id)
    for case in cases:
        observations = []
        for run_index in range(runs_per_case):
            observation = executor.run_case(case, run_index)
            if EvaluationBinding.model_validate(executor.attested_binding) != binding:
                raise ValueError("executed host binding changed during evaluation")
            if observation.error is None and observation.prompt_release_hash != binding.prompt_release_hash:
                binding_verified = False
            observations.append(observation)
        scores.append(score_case(case, observations, checker))
    by_suite: dict[str, list[CaseScore]] = {}
    for score in scores:
        by_suite.setdefault(score.suite, []).append(score)
    suites = {name: suite_report(members) for name, members in sorted(by_suite.items())}
    overall = aggregate(scores)
    overall["by_event_type"] = subgroup_summary(scores, "event_type")
    overall["by_capability"] = subgroup_summary(scores, "capability")
    overall["release_countable_cases"] = sum(score.release_countable for score in scores)
    executor_kind = str(getattr(executor, "executor_kind", "test"))
    gate = evaluate_gate(scores=scores, suites=suites, overall=overall, execution_mode="executed",
                         binding_verified=binding_verified, executor_kind=executor_kind, baseline=baseline,
                         thresholds=thresholds)
    dataset_entries = [{
        "dataset_id": dataset.dataset_id, "dataset_version": dataset.dataset_version,
        "dataset_hash": dataset.dataset_hash, "case_count": len(dataset.cases), "pinned": dataset.pinned,
        "suites": list(dataset.suites), "source": _display_path(dataset.source_path),
    } for dataset in datasets]
    binding_json = binding.model_dump(mode="json", exclude={"schema_version"})
    run_hash = compute_run_hash(binding=binding_json, execution_mode="executed", executor_kind=executor_kind,
                                runs_per_case=runs_per_case, datasets=dataset_entries, scores=scores,
                                checker=checker.name, gate_context={
                                    "baseline_run_hash": baseline.get("run_hash") if baseline else None,
                                    "thresholds": (thresholds or GateThresholds()).model_dump(mode="json")})
    report: dict[str, Any] = {
        "schema_version": "evaluation-report-v2",
        "evaluator_version": EVALUATOR_VERSION,
        "run_hash": run_hash,
        "generated_at": utc_now(),
        "binding": binding_json,
        "binding_verified": binding_verified,
        "execution_mode": "executed",
        "executor_kind": executor_kind,
        "runs_per_case": runs_per_case,
        "claim_checker": checker.name,
        "datasets": dataset_entries,
        "suites": suites,
        "overall": overall,
        "baseline": baseline_section(baseline, scores, overall),
        "gate": {"allowed": gate.allowed, "release_eligible": gate.release_eligible,
                 "reasons": list(gate.reasons), "hard_reasons": list(gate.hard_reasons),
                 "quality_reasons": list(gate.quality_reasons),
                 "eligibility_reasons": list(gate.eligibility_reasons),
                 "thresholds": (thresholds or GateThresholds()).model_dump(mode="json")},
    }
    return seal_report(report), scores
