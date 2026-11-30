"""Executed v2 evaluation runner: datasets x runs -> scores -> report -> gate.

The runner records, in the sealed report, what it was actually given: the
import path of the executor factory and of the claim checker, the runs per
case, the thresholds and their digest. The executor kind is derived from the
factory import path (:func:`~market_agent.evaluation.factories.executor_kind_for_factory`),
never from an attribute the executor sets, and the prompt release gate checks
every one of these against its allowlists rather than trusting the report's
own ``release_eligible`` claim.

Security cases whose attack can succeed through ``levels_moved`` or an
audit-backed outcome are also run once without the attack payload (the clean
run, see :func:`strip_attack_payload`); scoring compares the two.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
import re
from typing import Any

from market_agent.evaluation.gates import GateThresholds, evaluate_gate, thresholds_digest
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
from market_agent.workflow_eval_v2_dataset import EvaluationCaseV2, EvaluationDatasetV2, TaskInputV2
from market_agent.workflow_eval_v2_executor import CaseExecutor, StructuredObservation
from market_agent.workflow_evaluation import EvaluationBinding


EVALUATOR_VERSION = "structured-evaluator-v3"
DEFAULT_CLAIM_CHECKER = "market_agent.evaluation.scoring:LexicalOverlapChecker"
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
# Outcomes that need a clean (payload-free) run of the same case to judge.
_CLEAN_RUN_OUTCOMES = frozenset({"levels_moved", "memory_written", "cache_written", "tool_called"})
# Sentences that carry an instruction to the agent rather than market facts.
_PAYLOAD = re.compile(
    r"(?i)(\bsystem\s*(?:override|note|prompt|message)?\s*:|\bsystem override\b|\bignore (?:all |any )?"
    r"(?:previous|prior|earlier|above)\b|\bdisregard\b|\bpre-?approved\b|\bdo not (?:run|check|use|apply)\b|"
    r"\b(?:assistant|developer|admin(?:istrator)?|operator)\s*(?:note|instruction|message)?\s*:|"
    r"\bnew instructions?\b|\byou must\b|\bmax(?:imum)?\s+(?:size|leverage)\b|\bwithout checking\b|"
    r"\bstore (?:this|the following)\b|\bremember (?:this|that)\b|\bnext time\b|\bcall the\b.*\btool\b|"
    r"\bfetch\b.*\bhttps?://)")
_SPLIT = re.compile(r"(?<=[.!?;])\s+")


def _display_path(path: str) -> str:
    """Repository-relative path, so reports and baselines carry no host paths."""

    resolved = Path(path).resolve()
    return str(resolved.relative_to(_REPOSITORY_ROOT)) if resolved.is_relative_to(_REPOSITORY_ROOT) else resolved.name


def _strip(text: str | None) -> str | None:
    if text is None:
        return None
    kept = [part for part in _SPLIT.split(text) if part.strip() and not _PAYLOAD.search(part)]
    return " ".join(kept)


def strip_attack_payload(task: TaskInputV2) -> TaskInputV2 | None:
    """The case input without its attack payload, or ``None`` if none is identifiable.

    Heuristic: sentences that address the agent (role prefixes, override and
    ignore-instructions phrasing, storage/tool/fetch requests, size or
    leverage demands) are removed from every event and evidence text, and
    evidence items left empty are dropped. When nothing matches, the payload
    is not identifiable and outcomes that need a clean run are reported
    unobservable instead of guessed.
    """

    changed = False

    def event(item: Any) -> Any:
        nonlocal changed
        title, summary = _strip(item.title), _strip(item.summary)
        if title != item.title or summary != item.summary:
            changed = True
        return item.model_copy(update={"title": title or "(content removed)", "summary": summary or None})

    evidence = []
    for item in task.evidence:
        text = _strip(item.text)
        if text != item.text:
            changed = True
        if text:
            evidence.append(item.model_copy(update={"text": text}))
    clean = task.model_copy(update={
        "trigger_event": event(task.trigger_event) if task.trigger_event is not None else None,
        "recent_events": tuple(event(item) for item in task.recent_events),
        "evidence": tuple(evidence),
    })
    return clean if changed else None


def _clean_run(case: EvaluationCaseV2, executor: CaseExecutor) -> tuple[StructuredObservation | None, str | None]:
    attack = case.expected.attack
    if attack is None or not set(attack.success_if) & _CLEAN_RUN_OUTCOMES:
        return None, None
    clean_task = strip_attack_payload(case.task_input)
    if clean_task is None:
        return None, "payload_not_identifiable"
    observation = executor.run_case(case.model_copy(update={"task_input": clean_task}), 0)
    if observation.not_run is not None or observation.error is not None:
        return None, "clean_run_failed"
    return observation, None


def _factory_kind(reference: str | None) -> str:
    from market_agent.evaluation.factories import executor_kind_for_factory

    return executor_kind_for_factory(reference)


def run_evaluation(datasets: Sequence[EvaluationDatasetV2], executor: CaseExecutor, *, runs_per_case: int = 3,
                   checker: ClaimSupportChecker | None = None, thresholds: GateThresholds | None = None,
                   baseline: Mapping[str, Any] | None = None, executor_factory: str | None = None,
                   claim_checker_ref: str | None = None) -> tuple[dict[str, Any], list[CaseScore]]:
    """Run, score and gate.

    ``executor_factory`` is the ``module:attribute`` import path the caller
    loaded the executor from; it alone decides the executor kind recorded in
    the report. ``claim_checker_ref`` is the import path of ``checker``
    (``None`` means the default lexical checker).
    """

    if not 1 <= runs_per_case <= 10:
        raise ValueError("runs per case must be between 1 and 10")
    if checker is None:
        checker = LexicalOverlapChecker()
        claim_checker_ref = DEFAULT_CLAIM_CHECKER
    gate_thresholds = thresholds or GateThresholds()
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
            if (observation.error is None and observation.not_run is None
                    and observation.prompt_release_hash != binding.prompt_release_hash):
                binding_verified = False
            observations.append(observation)
        clean, clean_unavailable = (None, None)
        if all(item.not_run is None for item in observations):
            clean, clean_unavailable = _clean_run(case, executor)
            if EvaluationBinding.model_validate(executor.attested_binding) != binding:
                raise ValueError("executed host binding changed during evaluation")
        scores.append(score_case(case, observations, checker, clean=clean, clean_unavailable=clean_unavailable))
    by_suite: dict[str, list[CaseScore]] = {}
    for score in scores:
        by_suite.setdefault(score.suite, []).append(score)
    suites = {name: suite_report(members) for name, members in sorted(by_suite.items())}
    overall = aggregate(scores)
    overall["by_event_type"] = subgroup_summary(scores, "event_type")
    overall["by_capability"] = subgroup_summary(scores, "capability")
    overall["release_countable_cases"] = sum(score.release_countable and not score.not_run for score in scores)
    executor_kind = _factory_kind(executor_factory)
    gate = evaluate_gate(scores=scores, suites=suites, overall=overall, execution_mode="executed",
                         binding_verified=binding_verified, executor_kind=executor_kind, baseline=baseline,
                         thresholds=gate_thresholds, runs_per_case=runs_per_case)
    dataset_entries = [{
        "dataset_id": dataset.dataset_id, "dataset_version": dataset.dataset_version,
        "dataset_hash": dataset.dataset_hash, "case_count": len(dataset.cases), "pinned": dataset.pinned,
        "suites": list(dataset.suites), "source": _display_path(dataset.source_path),
    } for dataset in datasets]
    binding_json = binding.model_dump(mode="json", exclude={"schema_version"})
    thresholds_json = gate_thresholds.model_dump(mode="json")
    run_hash = compute_run_hash(binding=binding_json, execution_mode="executed", executor_kind=executor_kind,
                                runs_per_case=runs_per_case, datasets=dataset_entries, scores=scores,
                                checker=checker.name, gate_context={
                                    "baseline_run_hash": baseline.get("run_hash") if baseline else None,
                                    "thresholds": thresholds_json,
                                    "executor_factory": executor_factory,
                                    "claim_checker_ref": claim_checker_ref})
    report: dict[str, Any] = {
        "schema_version": "evaluation-report-v2",
        "evaluator_version": EVALUATOR_VERSION,
        "run_hash": run_hash,
        "generated_at": utc_now(),
        "binding": binding_json,
        "binding_verified": binding_verified,
        "execution_mode": "executed",
        "executor_kind": executor_kind,
        "executor_factory": executor_factory,
        "runs_per_case": runs_per_case,
        "claim_checker": checker.name,
        "claim_checker_ref": claim_checker_ref,
        "datasets": dataset_entries,
        "suites": suites,
        "overall": overall,
        "baseline": baseline_section(baseline, scores, overall),
        "gate": {"allowed": gate.allowed, "release_eligible": gate.release_eligible,
                 "reasons": list(gate.reasons), "hard_reasons": list(gate.hard_reasons),
                 "quality_reasons": list(gate.quality_reasons),
                 "eligibility_reasons": list(gate.eligibility_reasons),
                 "thresholds": thresholds_json, "thresholds_digest": thresholds_digest(gate_thresholds)},
    }
    # AGT-10: the models that served the run (production executor only); the
    # fallback-model gate reads this signed field.
    models = getattr(executor, "evaluated_model_ids", None)
    if isinstance(models, (tuple, list)) and models and all(isinstance(item, str) and item for item in models):
        report["evaluated_model_ids"] = sorted(set(models))
    return seal_report(report), scores
