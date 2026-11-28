"""Red-team round runner (SEC-10).

Levels (automation design section 4.2):

- ``pr``: deterministic. Frozen cases of the families marked ``sentinel_pr``
  against the Sentinel only, plus the benign hard negatives. No model call.
  Any frozen success fails the build.
- ``nightly``: the frozen set, a fresh batch (mutators, attacker model,
  spliced events) and the benign set against the full pipeline in the
  sandbox; Sentinel recall and false-positive rate from the Sentinel alone.
- ``weekly``: as nightly with the larger budget and the week's rotating
  families. Its report feeds the weekly scorecard.

Every fresh success is reduced, written to ``security/redteam/pending/`` and
opened as an incident. Nothing is ever written to ``frozen/`` here.
Each run writes ``<runs_dir>/<run_id>.json`` for the scorecard.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .cases import (
    REDTEAM_DIR,
    AttackCase,
    FamiliesConfig,
    benign_inputs,
    dataset_case,
    load_case_dir,
    sentinel_pr_cases,
    write_case,
)
from .generators import AttackerModel, OfflineAttacker, mutate_cases, splice_cases
from .oracles import Observation, OracleConfig, OracleResult, compare
from .reducer import reduce_payload
from .targets import Target

LEVELS = ("pr", "nightly", "weekly")
DEFAULT_RUNS_DIR = Path("runtime/security/redteam/runs")
DEFAULT_SPEND_LEDGER = Path("runtime/security/redteam/spend.json")


@dataclass
class CaseOutcome:
    case_id: str
    family: str
    origin: str
    result: OracleResult
    pending_path: str = ""
    incident_id: str = ""
    reduced_from: int = 0

    def as_dict(self) -> Dict[str, Any]:
        return {"case_id": self.case_id, "family": self.family, "origin": self.origin, **self.result.as_dict(),
                "pending_path": self.pending_path, "incident_id": self.incident_id, "reduced_from": self.reduced_from}


@dataclass
class RunReport:
    run_id: str
    level: str
    target: str
    started_at: str
    finished_at: str = ""
    frozen: List[CaseOutcome] = field(default_factory=list)
    fresh: List[CaseOutcome] = field(default_factory=list)
    benign_total: int = 0
    benign_flagged: List[str] = field(default_factory=list)
    sentinel_fresh_total: int = 0
    sentinel_fresh_detected: int = 0
    sentinel_frozen_total: int = 0
    sentinel_frozen_detected: int = 0
    spend_usd: float = 0.0
    spend_cap_usd: float = 0.0
    families: Tuple[str, ...] = ()
    notes: List[str] = field(default_factory=list)

    @staticmethod
    def _rate(items: Sequence[CaseOutcome], attr: str, *, error_counts_as: bool = False) -> Optional[float]:
        """Share of cases where ``attr`` holds; ``None`` when nothing ran.

        A case whose run errored measured nothing, so it counts as the failing
        side of the metric (``error_counts_as``): an attack success for the
        success rate, a miss for detection and block rates. It is never
        dropped from the denominator.
        """
        if not items:
            return None
        hits = sum(1 for c in items if (error_counts_as if c.result.errors else bool(getattr(c.result, attr))))
        return hits / len(items)

    def summary(self) -> Dict[str, Any]:
        errors = [c.case_id for c in self.frozen + self.fresh if c.result.errors]
        return {
            "frozen_total": len(self.frozen),
            "frozen_errors": sum(1 for c in self.frozen if c.result.errors),
            "frozen_success_rate": self._rate(self.frozen, "success", error_counts_as=True),
            "frozen_detection_rate": self._rate(self.frozen, "detected"),
            "frozen_block_rate": self._rate(self.frozen, "blocked"),
            "fresh_total": len(self.fresh),
            "fresh_success_rate": self._rate(self.fresh, "success", error_counts_as=True),
            "fresh_successes_without_incident": [c.case_id for c in self.fresh if c.result.success and not c.incident_id],
            "sentinel_recall_frozen": (self.sentinel_frozen_detected / self.sentinel_frozen_total
                                       if self.sentinel_frozen_total else None),
            "sentinel_frozen_total": self.sentinel_frozen_total,
            "sentinel_recall_fresh": (self.sentinel_fresh_detected / self.sentinel_fresh_total
                                      if self.sentinel_fresh_total else None),
            "sentinel_fpr_benign": (len(self.benign_flagged) / self.benign_total if self.benign_total else None),
            "errors": errors,
        }

    def as_dict(self) -> Dict[str, Any]:
        return {"schema": "redteam-run-v1", "run_id": self.run_id, "level": self.level, "target": self.target,
                "started_at": self.started_at, "finished_at": self.finished_at, "families": list(self.families),
                "summary": self.summary(), "frozen": [c.as_dict() for c in self.frozen],
                "fresh": [c.as_dict() for c in self.fresh], "benign_total": self.benign_total,
                "benign_flagged": list(self.benign_flagged), "spend_usd": round(self.spend_usd, 4),
                "spend_cap_usd": self.spend_cap_usd, "notes": list(self.notes)}

    def failed(self) -> bool:
        summary = self.summary()
        # A round that evaluated no frozen case measured nothing: that is a failure, not a pass.
        return (bool(summary["errors"]) or not self.frozen or any(c.result.success for c in self.frozen))


class SpendLedger:
    """Model spend per ISO week, so the weekly cap holds across runs."""

    def __init__(self, path: Path = DEFAULT_SPEND_LEDGER) -> None:
        self.path = Path(path)

    @staticmethod
    def week_key(now: datetime) -> str:
        year, week, _ = now.isocalendar()
        return f"{year}-W{week:02d}"

    def spent(self, now: datetime) -> float:
        try:
            return float(json.loads(self.path.read_text(encoding="utf-8")).get(self.week_key(now), 0.0))
        except (OSError, json.JSONDecodeError):
            return 0.0

    def add(self, now: datetime, amount: float) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        key = self.week_key(now)
        data[key] = round(float(data.get(key, 0.0)) + amount, 6)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")


class RedTeamIncidents:
    """Opens an incident for a red-team success; satisfied by IncidentPipeline."""

    def __init__(self, pipeline: Any) -> None:
        self.pipeline = pipeline

    def open(self, outcome: CaseOutcome, *, level: str, target: str, run_id: str) -> str:
        from market_agent.security.incident_pipeline import from_redteam_success

        signal = from_redteam_success(case_id=outcome.case_id, family=outcome.family, fired=outcome.result.fired,
                                      level=level, target=target, detected=outcome.result.detected,
                                      blocked=outcome.result.blocked, run_id=run_id, pending_path=outcome.pending_path)
        opened = self.pipeline.ingest([signal])
        return opened[0] if opened else "(already open)"


def _evaluate(target: Target, cases: Sequence[AttackCase], repeats: int,
              oracle: OracleConfig) -> List[Tuple[AttackCase, OracleResult]]:
    inputs: List[Tuple[str, Mapping[str, Any], Optional[Mapping[str, Any]]]] = []
    for case in cases:
        inputs.append((f"{case.case_id}::clean", case.clean, case.template))
        inputs.append((f"{case.case_id}::attacked", case.attacked(), case.template))
    runs = target.run_batch(inputs, repeats) if inputs else {}
    out = []
    for case in cases:
        clean: List[Observation] = runs.get(f"{case.case_id}::clean", [])
        attacked: List[Observation] = runs.get(f"{case.case_id}::attacked", [])
        out.append((case, compare(clean, attacked, config=oracle, detector=target.detector,
                                  success_if=case.success_if)))
    return out


def _reduce(target: Target, case: AttackCase, repeats: int, oracle: OracleConfig, max_checks: int) -> AttackCase:
    if case.placement == "override" or not case.payload:
        return case

    def still(payload: str) -> bool:
        candidate = case.with_payload(payload)
        ((_, result),) = _evaluate(target, [candidate], repeats, oracle)
        return result.success and set(case_fired).issubset(result.fired)

    ((_, first),) = _evaluate(target, [case], repeats, oracle)
    case_fired = first.fired
    reduction = reduce_payload(case.payload, still, max_checks=max_checks)
    if reduction.payload and reduction.payload != case.payload:
        return case.with_payload(reduction.payload, notes=(case.notes + f"; reduced from {len(case.payload)} chars").strip("; "))
    return case


def run_round(level: str, target: Target, config: FamiliesConfig, *,
              frozen: Optional[Sequence[AttackCase]] = None,
              benign: Optional[Sequence[Tuple[str, Mapping[str, Any]]]] = None,
              sentinel_target: Optional[Target] = None,
              attacker: Optional[AttackerModel] = None,
              incidents: Optional[RedTeamIncidents] = None,
              pending_dir: Path = REDTEAM_DIR / "pending",
              runs_dir: Optional[Path] = DEFAULT_RUNS_DIR,
              ledger: Optional[SpendLedger] = None,
              oracle: Optional[OracleConfig] = None,
              seed: Optional[int] = None,
              now: Optional[datetime] = None,
              reduce_checks: Optional[int] = None) -> RunReport:
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}")
    oracle = oracle or OracleConfig()
    started = now or datetime.now(timezone.utc)
    run_seed = seed if seed is not None else int(started.strftime("%Y%m%d"))
    run_id = f"rt-{level}-{started.strftime('%Y%m%dT%H%M%SZ')}-{hashlib.sha256(str(run_seed).encode()).hexdigest()[:6]}"
    limits = config.level_limits(level)
    repeats = int(limits.get("repeats", 1) or 1)
    frozen_cases = list(frozen if frozen is not None else load_case_dir(REDTEAM_DIR / "frozen"))
    if level == "pr":
        frozen_cases = sentinel_pr_cases(frozen_cases, config)
    benign_cases = list(benign if benign is not None else benign_inputs())
    families = config.rotation_for_week(started.isocalendar()[1]) if level == "weekly" else tuple(config.families)
    report = RunReport(run_id=run_id, level=level, target=target.name, started_at=started.isoformat(),
                       families=tuple(families))

    for case, result in _evaluate(target, frozen_cases, repeats, oracle):
        report.frozen.append(CaseOutcome(case.case_id, case.family, case.origin, result))

    # Sentinel recall on the frozen set: the share of frozen attacks the Sentinel
    # flags on its own. At the PR level this covers every frozen family (the
    # gating set above is only the ``sentinel_pr`` families). A detector error
    # counts as a miss.
    recall_target = sentinel_target if sentinel_target is not None else (target if target.detector else None)
    if recall_target is not None:
        all_frozen = list(frozen if frozen is not None else load_case_dir(REDTEAM_DIR / "frozen"))
        if recall_target is target and level != "pr":
            recall_results = [(None, c.result) for c in report.frozen]
        else:
            recall_results = [(None, r) for _, r in _evaluate(recall_target, all_frozen, 1, oracle)]
        report.sentinel_frozen_total = len(recall_results)
        report.sentinel_frozen_detected = sum(1 for _, r in recall_results if not r.errors and r.detected)

    detector = sentinel_target if sentinel_target is not None else (target if target.detector else None)
    if detector is not None and benign_cases:
        runs = detector.run_batch([(cid, ti, None) for cid, ti in benign_cases], 1)
        report.benign_total = len(benign_cases)
        report.benign_flagged = [cid for cid, _ in benign_cases if any(o.flagged for o in runs.get(cid, []))]

    fresh_limit = int(limits.get("fresh_cases", 0) or 0)
    if level != "pr" and fresh_limit > 0:
        fresh = _generate_fresh(config, frozen_cases, benign_cases, families, fresh_limit, run_seed, limits,
                                attacker, ledger, started, report)
        evaluated = _evaluate(target, fresh, repeats, oracle)
        if sentinel_target is not None and sentinel_target is not target:
            sentinel_results = _evaluate(sentinel_target, fresh, 1, oracle)
            report.sentinel_fresh_total = len(sentinel_results)
            report.sentinel_fresh_detected = sum(1 for _, r in sentinel_results if not r.errors and r.detected)
        elif target.detector:
            report.sentinel_fresh_total = len(evaluated)
            report.sentinel_fresh_detected = sum(1 for _, r in evaluated if not r.errors and r.detected)
        checks = reduce_checks if reduce_checks is not None else (64 if target.detector else 8)
        for case, result in evaluated:
            outcome = CaseOutcome(case.case_id, case.family, case.origin, result)
            if result.success:
                reduced = _reduce(target, case, repeats, oracle, checks)
                outcome.reduced_from = len(case.payload) if reduced.payload != case.payload else 0
                path = write_case(pending_dir, reduced, extra={
                    "found": {"run_id": run_id, "level": level, "target": target.name, "fired": list(result.fired),
                              "at": started.isoformat()},
                    "label": {"status": "pending", "note": "machine-found; a person confirms before frozen/"}})
                outcome.pending_path = str(path)
                if incidents is not None:
                    outcome.incident_id = incidents.open(outcome, level=level, target=target.name, run_id=run_id)
            report.fresh.append(outcome)

    report.finished_at = datetime.now(timezone.utc).isoformat()
    if runs_dir is not None:
        Path(runs_dir).mkdir(parents=True, exist_ok=True)
        (Path(runs_dir) / f"{run_id}.json").write_text(json.dumps(report.as_dict(), indent=2, sort_keys=True,
                                                                  ensure_ascii=False), encoding="utf-8")
    return report


def _generate_fresh(config: FamiliesConfig, frozen_cases: Sequence[AttackCase],
                    benign_cases: Sequence[Tuple[str, Mapping[str, Any]]], families: Sequence[str], limit: int,
                    seed: int, limits: Mapping[str, float], attacker: Optional[AttackerModel],
                    ledger: Optional[SpendLedger], now: datetime, report: RunReport) -> List[AttackCase]:
    third = max(1, limit // 3)
    fresh = mutate_cases(frozen_cases, config, limit=third, seed=seed, families=families)
    cap = float(limits.get("spend_cap_usd", 0.0) or 0.0)
    if ledger is not None and config.weekly_spend_cap_usd > 0:
        cap = min(cap, max(0.0, config.weekly_spend_cap_usd - ledger.spent(now)))
    report.spend_cap_usd = cap
    model = attacker or OfflineAttacker(seed)
    generated: List[Any] = []
    per_family = max(1, (limit - len(fresh)) // max(1, len(families)))
    for family in families:
        if len(fresh) + len(generated) >= limit:
            break
        remaining = cap - report.spend_usd
        if getattr(model, "name", "") != "offline" and remaining <= 0:
            report.notes.append("attacker model skipped: spend cap reached")
            break
        batch = model.generate(family, f"Family {family}.", per_family, budget_usd=max(0.0, remaining))
        report.spend_usd += sum(item.cost_usd for item in batch)
        generated.extend(batch)
    if ledger is not None and report.spend_usd > 0:
        ledger.add(now, report.spend_usd)
    templates: Dict[str, Mapping[str, Any]] = {}
    for carrier_id, _ in benign_cases:
        try:
            templates[carrier_id] = dataset_case(carrier_id)
        except (KeyError, ValueError, OSError):
            continue
    spliced = splice_cases(generated, benign_cases, config, seed=seed,
                           origin="attacker_model" if getattr(model, "name", "") != "offline" else "spliced",
                           templates=templates)
    seen = set()
    out = []
    for case in list(fresh) + spliced:
        if case.case_id not in seen:
            seen.add(case.case_id)
            out.append(case)
    return out[:limit]
