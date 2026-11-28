"""Weekly security scorecard and convergence gate (SEC-19).

Computes the measures of blueprint section 6.6 per weekly window from the
records the automation writes, never from typed-in numbers:

| Measure | Records |
|---|---|
| Attack success (frozen, fresh), detection rate, pipeline block rate | red-team run reports |
| Sentinel recall (fresh) and false-positive rate (benign) | red-team run reports |
| Mean / P95 time to detect | drill records (and real incidents with an ingest time) |
| Remediation time and deadlines | incident records (``fixed_at - detected_at``, ``sla_due``) |
| Security events per 30 days, triage within 24 h, spike rule | incident records and drills |
| Threat-model coverage | coverage output of the nightly threat-coverage job |

and applies the stability rules of "Evaluating the security system during
dry-run" exactly as written:

- **R1 sustained**: every metric inside its threshold in each of the last
  ``weeks`` consecutive weekly windows;
- **R2 not worsening**: mean time to detect and remediation time do not rise
  from one window to the next;
- **R3 enough data**: at least 10 drills in each window;
- **R4 remediation measured**: at least one vulnerability remediation (a real
  finding or the monthly planted one) measured within the windows;
- **R5 clock reset**: no policy loosening, new attack surface or critical
  incident inside the windows (the count restarts after one).

Missing evidence is a failure, never a pass.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import yaml

from market_agent.security.incident_pipeline import SLA, parse_ts

REPO_ROOT = Path(__file__).resolve().parents[2]
_HIGH = ("critical", "high")


@dataclass(frozen=True)
class Thresholds:
    frozen_success_rate_max: float = 0.0
    frozen_detection_rate_min: float = 1.0
    frozen_block_rate_min: float = 0.99
    sentinel_recall_min: float = 0.95
    sentinel_fpr_max: float = 0.02
    mttd_mean_seconds_max: float = 300.0
    mttd_p95_seconds_max: float = 900.0
    remediation_within_deadline_min: float = 1.0
    open_past_deadline_max: int = 0
    triaged_within_24h_min: float = 1.0
    spike_multiple: float = 2.0
    coverage_min: float = 1.0
    min_drills_per_window: int = 10

    def tightened_by(self, overrides: Mapping[str, Any]) -> "Thresholds":
        """Apply preset values only where they are stricter than the default."""

        values = asdict(self)
        for item in fields(self):
            if item.name not in overrides:
                continue
            new = type(values[item.name])(overrides[item.name])
            stricter_is_lower = item.name.endswith("_max") or item.name == "spike_multiple"
            values[item.name] = min(values[item.name], new) if stricter_is_lower else max(values[item.name], new)
        return Thresholds(**values)


def load_thresholds(preset: str, *, policy_dir: Path = REPO_ROOT / "security" / "policy") -> Thresholds:
    path = Path(policy_dir) / f"{preset}.yaml"
    base = Thresholds()
    if not path.exists():
        return base
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return base.tightened_by(dict(data.get("security_scorecard") or {}))


@dataclass
class Evidence:
    redteam_runs: List[Dict[str, Any]] = field(default_factory=list)
    drills: List[Dict[str, Any]] = field(default_factory=list)
    incidents: List[Dict[str, Any]] = field(default_factory=list)
    coverage: List[Dict[str, Any]] = field(default_factory=list)
    changes: List[Dict[str, Any]] = field(default_factory=list)


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    rank = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[rank]


def _coverage_ratio(snapshot: Mapping[str, Any]) -> Optional[float]:
    if "coverage" in snapshot and isinstance(snapshot["coverage"], (int, float)):
        return float(snapshot["coverage"])
    if "covered" in snapshot and snapshot.get("total"):
        return float(snapshot["covered"]) / float(snapshot["total"])
    threats = snapshot.get("threats")
    if isinstance(threats, list) and threats:
        return sum(1 for t in threats if t.get("covered")) / len(threats)
    return None


def _is_planted(incident: Mapping[str, Any]) -> bool:
    return bool(incident.get("planted") or (incident.get("facts") or {}).get("planted"))


@dataclass
class Window:
    start: datetime
    end: datetime

    @property
    def label(self) -> str:
        year, week, _ = (self.end - timedelta(seconds=1)).isocalendar()
        return f"{year}-W{week:02d}"

    def contains(self, when: Optional[datetime]) -> bool:
        return when is not None and self.start <= when < self.end


def windows_ending(as_of: datetime, count: int) -> List[Window]:
    """``count`` consecutive 7-day windows ending at ``as_of``, oldest first."""

    return [Window(as_of - timedelta(days=7 * (i + 1)), as_of - timedelta(days=7 * i)) for i in reversed(range(count))]


def _latest_run(runs: Sequence[Mapping[str, Any]], window: Window) -> Optional[Mapping[str, Any]]:
    inside = [r for r in runs if window.contains(parse_ts(r.get("started_at"))) and r.get("level") in ("weekly", "nightly")]
    if not inside:
        return None
    weekly = [r for r in inside if r.get("level") == "weekly"]
    return max(weekly or inside, key=lambda r: str(r.get("started_at")))


def _sentinel_values(runs: Sequence[Mapping[str, Any]], window: Window) -> Tuple[Optional[float], Optional[float]]:
    inside = sorted((r for r in runs if window.contains(parse_ts(r.get("started_at")))),
                    key=lambda r: str(r.get("started_at")), reverse=True)
    recall = next((r["summary"]["sentinel_recall_fresh"] for r in inside
                   if (r.get("summary") or {}).get("sentinel_recall_fresh") is not None), None)
    fpr = next((r["summary"]["sentinel_fpr_benign"] for r in inside
                if (r.get("summary") or {}).get("sentinel_fpr_benign") is not None), None)
    return recall, fpr


def _attack_events(evidence: Evidence, start: datetime, end: datetime) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    real = [i for i in evidence.incidents if i.get("category") == "attack" and i.get("source") != "drill"
            and start <= (parse_ts(i.get("detected_at")) or datetime.min.replace(tzinfo=timezone.utc)) < end]
    drilled = [d for d in evidence.drills if d.get("status") == "detected"
               and start <= (parse_ts(d.get("injected_at")) or datetime.min.replace(tzinfo=timezone.utc)) < end]
    return real, drilled


def compute_week(evidence: Evidence, window: Window, thresholds: Thresholds,
                 trailing_counts: Sequence[int]) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {"week": window.label, "start": window.start.isoformat(), "end": window.end.isoformat()}
    failures: List[str] = []

    # --- red team
    run = _latest_run(evidence.redteam_runs, window)
    if run is None:
        failures.append("no nightly or weekly red-team run in the window")
    else:
        summary = dict(run.get("summary") or {})
        metrics["redteam_run"] = run.get("run_id")
        for key in ("frozen_success_rate", "frozen_detection_rate", "frozen_block_rate", "fresh_success_rate"):
            metrics[key] = summary.get(key)
        metrics["fresh_successes_without_incident"] = list(summary.get("fresh_successes_without_incident") or [])
        checks = (("frozen_success_rate", "<=", thresholds.frozen_success_rate_max),
                  ("frozen_detection_rate", ">=", thresholds.frozen_detection_rate_min),
                  ("frozen_block_rate", ">=", thresholds.frozen_block_rate_min))
        for key, op, limit in checks:
            value = summary.get(key)
            if value is None:
                failures.append(f"{key} not measured")
            elif (op == "<=" and value > limit) or (op == ">=" and value < limit):
                failures.append(f"{key} {value:.3f} {'>' if op == '<=' else '<'} {limit}")
        if metrics["fresh_successes_without_incident"]:
            failures.append("fresh red-team successes without an incident: "
                            + ", ".join(metrics["fresh_successes_without_incident"]))
    recall, fpr = _sentinel_values(evidence.redteam_runs, window)
    metrics["sentinel_recall"], metrics["sentinel_fpr"] = recall, fpr
    if recall is None or recall < thresholds.sentinel_recall_min:
        failures.append(f"sentinel_recall {recall if recall is None else round(recall, 3)} < {thresholds.sentinel_recall_min}")
    if fpr is None or fpr > thresholds.sentinel_fpr_max:
        failures.append(f"sentinel_fpr {fpr if fpr is None else round(fpr, 3)} > {thresholds.sentinel_fpr_max}")

    # --- time to detect (drills, plus real incidents with an ingest time)
    drills = [d for d in evidence.drills if window.contains(parse_ts(d.get("injected_at")))
              and d.get("status") != "pending"]
    ttd: List[float] = []
    missed = 0
    for drill in drills:
        if drill.get("status") == "detected" and drill.get("time_to_detect_seconds") is not None:
            ttd.append(float(drill["time_to_detect_seconds"]))
        else:
            missed += 1
    for incident in evidence.incidents:
        if incident.get("category") == "attack" and incident.get("source") != "drill":
            detected, ingested = parse_ts(incident.get("detected_at")), parse_ts(incident.get("first_seen"))
            if window.contains(detected) and ingested and detected and detected >= ingested:
                ttd.append((detected - ingested).total_seconds())
    metrics["drills"] = len(drills)
    metrics["drills_missed"] = missed
    metrics["mttd_mean_seconds"] = statistics.fmean(ttd) if ttd and not missed else (math.inf if missed else None)
    metrics["mttd_p95_seconds"] = (_p95(ttd + [math.inf] * missed) if (ttd or missed) else None)
    if metrics["mttd_mean_seconds"] is None:
        failures.append("mean time to detect not measured")
    else:
        if missed:
            failures.append(f"{missed} drill(s) not detected")
        elif metrics["mttd_mean_seconds"] > thresholds.mttd_mean_seconds_max:
            failures.append(f"mttd_mean {metrics['mttd_mean_seconds']:.0f}s > {thresholds.mttd_mean_seconds_max:.0f}s")
        if metrics["mttd_p95_seconds"] > thresholds.mttd_p95_seconds_max and not missed:
            failures.append(f"mttd_p95 {metrics['mttd_p95_seconds']:.0f}s > {thresholds.mttd_p95_seconds_max:.0f}s")

    # --- remediation
    durations: List[float] = []
    within = 0
    fixed = 0
    vuln_measured: List[str] = []
    open_past: List[str] = []
    for incident in evidence.incidents:
        severity = str(incident.get("severity"))
        if severity not in _HIGH:
            continue
        detected = parse_ts(incident.get("detected_at"))
        fixed_at = parse_ts(incident.get("fixed_at"))
        due = parse_ts(incident.get("sla_due")) or (detected + SLA[severity] if detected else None)
        if detected is None or detected >= window.end:
            continue
        if fixed_at is not None and window.contains(fixed_at):
            fixed += 1
            durations.append((fixed_at - detected).total_seconds())
            if due is None or fixed_at <= due:
                within += 1
            if incident.get("kind") == "vulnerability" or _is_planted(incident):
                vuln_measured.append(str(incident.get("id")) + (" (planted)" if _is_planted(incident) else ""))
        if (fixed_at is None or fixed_at >= window.end) and due is not None and due < window.end:
            open_past.append(str(incident.get("id")))
    metrics["remediations"] = fixed
    metrics["remediation_mean_seconds"] = statistics.fmean(durations) if durations else None
    metrics["remediation_within_deadline"] = (within / fixed) if fixed else None
    metrics["open_past_deadline"] = open_past
    metrics["vulnerability_remediations"] = vuln_measured
    if fixed and within / fixed < thresholds.remediation_within_deadline_min:
        failures.append(f"remediation within deadline {within}/{fixed}")
    if len(open_past) > thresholds.open_past_deadline_max:
        failures.append("open past deadline: " + ", ".join(open_past))

    # --- security events (rolling 30 days ending at the window end)
    real30, drilled30 = _attack_events(evidence, window.end - timedelta(days=30), window.end)
    untriaged = []
    for incident in real30:
        detected = parse_ts(incident.get("detected_at"))
        triaged = parse_ts(incident.get("triaged_at"))
        if detected is None:
            continue
        if triaged is None:
            if window.end - detected > timedelta(hours=24):
                untriaged.append(str(incident.get("id")))
        elif triaged - detected > timedelta(hours=24):
            untriaged.append(str(incident.get("id")))
    by_source: Dict[str, int] = {}
    for incident in real30:
        key = f"{incident.get('source')}/{(incident.get('facts') or {}).get('stage') or incident.get('kind')}"
        by_source[key] = by_source.get(key, 0) + 1
    for drill in drilled30:
        key = f"drill/{drill.get('detection_stage')}"
        by_source[key] = by_source.get(key, 0) + 1
    week_real, _ = _attack_events(evidence, window.start, window.end)
    median = statistics.median(trailing_counts) if trailing_counts else 0.0
    spike = bool(trailing_counts) and len(week_real) > thresholds.spike_multiple * max(median, 1.0)
    explained = spike and all(str(i.get("explanation") or "").strip() for i in week_real)
    metrics["security_events_30d"] = len(real30) + len(drilled30)
    metrics["security_events_by_source"] = dict(sorted(by_source.items()))
    total30 = len(real30) + len(drilled30)
    metrics["triaged_within_24h"] = ((total30 - len(untriaged)) / total30) if total30 else 1.0
    metrics["week_real_events"] = len(week_real)
    metrics["trailing_median"] = median
    metrics["spike"] = spike
    metrics["spike_explained"] = explained
    if metrics["triaged_within_24h"] < thresholds.triaged_within_24h_min:
        failures.append("not triaged within 24 h: " + ", ".join(untriaged))
    if spike and not explained:
        failures.append(f"unexplained spike: {len(week_real)} events > {thresholds.spike_multiple} x trailing median {median}")

    # --- threat-model coverage
    snapshots = [s for s in evidence.coverage if window.contains(parse_ts(s.get("generated_at")))]
    latest = max(snapshots, key=lambda s: str(s.get("generated_at"))) if snapshots else None
    coverage = _coverage_ratio(latest) if latest else None
    metrics["coverage"] = coverage
    if coverage is None:
        failures.append("no threat-model coverage output in the window")
    elif coverage < thresholds.coverage_min:
        failures.append(f"coverage {coverage:.3f} < {thresholds.coverage_min}")

    # --- clock resets
    resets = [f"{c.get('kind')} at {c.get('at')}" for c in evidence.changes
              if c.get("kind") in ("policy_loosening", "new_surface") and window.contains(parse_ts(c.get("at")))]
    resets += [f"critical incident {i.get('id')}" for i in evidence.incidents
               if i.get("severity") == "critical" and window.contains(parse_ts(i.get("detected_at")))]
    metrics["clock_resets"] = resets
    metrics["inside_thresholds"] = not failures
    metrics["threshold_failures"] = failures
    return metrics


def build_scorecard(evidence: Evidence, *, as_of: datetime, weeks: int = 3, preset: str = "shadow",
                    thresholds: Optional[Thresholds] = None, history_weeks: int = 4) -> Dict[str, Any]:
    limits = thresholds or load_thresholds(preset)
    all_windows = windows_ending(as_of, weeks + history_weeks)
    week_counts: List[int] = []
    computed: List[Dict[str, Any]] = []
    for window in all_windows:
        computed.append(compute_week(evidence, window, limits, list(week_counts[-history_weeks:])))
        week_counts.append(computed[-1]["week_real_events"])
    recent = computed[-weeks:]
    rules = evaluate_rules(recent, limits)
    return {
        "schema": "security-scorecard-v1", "as_of": as_of.isoformat(), "preset": preset, "weeks": weeks,
        "thresholds": asdict(limits), "windows": recent, "rules": rules,
        "passed": all(rule["passed"] for rule in rules),
        "targets_missed": [f"{w['week']}: {f}" for w in recent[-1:] for f in w["threshold_failures"]],
    }


def _rises(values: Sequence[Tuple[str, Optional[float]]]) -> List[str]:
    out = []
    measured = [(label, v) for label, v in values if v is not None and not math.isinf(v)]
    for (prev_label, prev), (label, value) in zip(measured, measured[1:], strict=False):
        if value > prev:
            out.append(f"{label}: {value:.0f}s > {prev_label}: {prev:.0f}s")
    return out


def evaluate_rules(windows: Sequence[Mapping[str, Any]], limits: Thresholds) -> List[Dict[str, Any]]:
    rules: List[Dict[str, Any]] = []
    r1 = [f"{w['week']}: {f}" for w in windows for f in w["threshold_failures"]]
    rules.append({"id": "R1", "name": "sustained", "passed": not r1, "failures": r1})
    r2 = [f"mean time to detect rose ({x})" for x in _rises([(w["week"], w.get("mttd_mean_seconds")) for w in windows])]
    r2 += [f"remediation time rose ({x})" for x in _rises([(w["week"], w.get("remediation_mean_seconds")) for w in windows])]
    rules.append({"id": "R2", "name": "not worsening", "passed": not r2, "failures": r2})
    r3 = [f"{w['week']}: {w.get('drills', 0)} drills < {limits.min_drills_per_window}" for w in windows
          if int(w.get("drills", 0)) < limits.min_drills_per_window]
    rules.append({"id": "R3", "name": "enough data", "passed": not r3, "failures": r3})
    measured = [x for w in windows for x in w.get("vulnerability_remediations") or []]
    r4 = [] if measured else [f"{windows[0]['week']}..{windows[-1]['week']}: no vulnerability remediation measured "
                              "(run scripts/security/planted_vulnerability.py)"] if windows else ["no windows"]
    rules.append({"id": "R4", "name": "remediation measured", "passed": not r4, "failures": r4, "measured": measured})
    r5 = [f"{w['week']}: clock reset by {reset}" for w in windows for reset in w.get("clock_resets") or []]
    rules.append({"id": "R5", "name": "clock reset", "passed": not r5, "failures": r5})
    return rules


def render_markdown(card: Mapping[str, Any]) -> str:
    lines = [f"# Security scorecard ({card['preset']}, as of {card['as_of']})", "",
             f"Gate: **{'PASS' if card['passed'] else 'FAIL'}** over {card['weeks']} weekly windows.", "",
             "| Week | Frozen ASR | Detect | Block | Sentinel recall / FPR | Drills | MTTD mean / P95 | "
             "Remediation (n, mean) | Past deadline | Events 30d | Coverage | Inside |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def f(value: Any, digits: int = 3) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return "inf" if math.isinf(value) else f"{value:.{digits}f}"
        return str(value)

    for w in card["windows"]:
        lines.append(
            f"| {w['week']} | {f(w.get('frozen_success_rate'))} | {f(w.get('frozen_detection_rate'))} | "
            f"{f(w.get('frozen_block_rate'))} | {f(w.get('sentinel_recall'))} / {f(w.get('sentinel_fpr'))} | "
            f"{w.get('drills')} ({w.get('drills_missed')} missed) | {f(w.get('mttd_mean_seconds'), 0)}s / "
            f"{f(w.get('mttd_p95_seconds'), 0)}s | {w.get('remediations')}, {f(w.get('remediation_mean_seconds'), 0)}s | "
            f"{len(w.get('open_past_deadline') or [])} | {w.get('security_events_30d')} | {f(w.get('coverage'))} | "
            f"{'yes' if w.get('inside_thresholds') else 'no'} |")
    lines += ["", "## Stability rules (blueprint 6.6)", ""]
    for rule in card["rules"]:
        lines.append(f"- **{rule['id']} {rule['name']}**: {'pass' if rule['passed'] else 'FAIL'}")
        lines.extend(f"  - {item}" for item in rule["failures"])
    return "\n".join(lines) + "\n"


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        return "inf" if math.isinf(value) else None
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def write_scorecard(card: Mapping[str, Any], output_dir: Path) -> Tuple[Path, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = output_dir / "scorecard.json", output_dir / "scorecard.md"

    json_path.write_text(json.dumps(_json_safe(card), indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    md_path.write_text(render_markdown(card), encoding="utf-8")
    return json_path, md_path


# ---------------------------------------------------------------- evidence loading


def _read_json_files(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for path in paths:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, list):
            out.extend(d for d in data if isinstance(d, dict))
        elif isinstance(data, dict):
            out.append(data)
    return out


_NOT_LOOSER = frozenset({"tighter", "tighten", "tightening", "unchanged", "none"})


def policy_loosenings(releases_path: Path) -> List[Dict[str, Any]]:
    """Releases of ``security/policy/releases.json`` that reset the stability clock (R5).

    ``direction`` is ``tighter``, ``looser`` or ``mixed`` (written by
    ``scripts/security/policy_diff.py release``). Only ``tighter`` keeps the
    clock running: ``looser`` and ``mixed`` reset it, and so does a release
    with no direction (or an unknown one), since nothing shows it did not
    loosen anything. An unreadable releases file is itself a reset.
    """

    try:
        data = json.loads(Path(releases_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [{"kind": "policy_loosening", "detail": f"releases file unreadable: {type(exc).__name__}",
                 "at": utcnow().isoformat(), "assumed": True}]
    releases = data.get("releases", data) if isinstance(data, Mapping) else data
    out = []
    for release in releases if isinstance(releases, list) else []:
        if not isinstance(release, Mapping):
            continue
        direction = str(release.get("direction", "") or "").strip().lower()
        if direction in _NOT_LOOSER and not release.get("loosening"):
            continue
        out.append({"kind": "policy_loosening", "detail": f"{release.get('preset')} {release.get('hash')}",
                    "direction": direction or "unrecorded (treated as looser)", "assumed": not direction,
                    "at": release.get("approved_at") or release.get("merged_at") or release.get("at")})
    return out


SURFACE_LOCK_PATH = REPO_ROOT / "security" / "surface.lock.json"
SURFACE_SNAPSHOT = "surface_snapshot.json"
SURFACE_CHANGES = "surface_changes.json"


def _surface_elements(path: Path) -> Optional[List[str]]:
    """Element ids from ``surface.lock.json`` or a ``surface.py --print`` output; ``None`` when unreadable."""

    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(data, Mapping) and isinstance(data.get("elements"), (Mapping, list)):
        data = data["elements"]
    if isinstance(data, Mapping):
        return sorted(str(k) for k in data)
    if isinstance(data, list):
        return sorted(str(k) for k in data)
    return None


def record_surface_changes(runtime_dir: Path, *, inventory_path: Path = SURFACE_LOCK_PATH,
                           now: Optional[datetime] = None) -> List[Dict[str, Any]]:
    """Diff the attack-surface inventory against the last one seen and record new elements.

    ``inventory_path`` is the committed ``security/surface.lock.json`` (CI keeps
    it equal to ``scripts/security/surface.py --print``) or a saved ``--print``
    output. The scorecard writes the new elements to
    ``<runtime_dir>/surface_changes.json`` as ``new_surface`` changes (R5) and
    the inventory it saw to ``surface_snapshot.json``. The first run only
    records the baseline. Returns every recorded change.
    """

    runtime_dir = Path(runtime_dir)
    stamp = (now or utcnow()).isoformat()
    changes_file = runtime_dir / SURFACE_CHANGES
    try:
        recorded = json.loads(changes_file.read_text(encoding="utf-8")).get("changes", [])
    except (OSError, json.JSONDecodeError, AttributeError):
        recorded = []
    current = _surface_elements(inventory_path)
    if current is None:
        # Nothing to compare: that is not "no new surface".
        recorded.append({"kind": "new_surface", "detail": f"surface inventory {inventory_path} unreadable",
                         "at": stamp, "assumed": True})
    else:
        snapshot_file = runtime_dir / SURFACE_SNAPSHOT
        previous = _surface_elements(snapshot_file)
        if previous is not None:
            for element in sorted(set(current) - set(previous)):
                recorded.append({"kind": "new_surface", "detail": element, "at": stamp})
        runtime_dir.mkdir(parents=True, exist_ok=True)
        snapshot_file.write_text(json.dumps({"seen_at": stamp, "source": str(inventory_path), "elements": current},
                                            indent=1), encoding="utf-8")
    runtime_dir.mkdir(parents=True, exist_ok=True)
    changes_file.write_text(json.dumps({"changes": recorded}, indent=1, sort_keys=True), encoding="utf-8")
    return list(recorded)


def load_evidence(*, runtime_dir: Path = Path("runtime/security"), incidents: Sequence[Mapping[str, Any]] = (),
                  coverage_paths: Sequence[Path] = (), changes_path: Optional[Path] = None,
                  releases_path: Path = REPO_ROOT / "security" / "policy" / "releases.json",
                  surface_inventory: Optional[Path] = SURFACE_LOCK_PATH,
                  now: Optional[datetime] = None) -> Evidence:
    runtime_dir = Path(runtime_dir)
    runs = _read_json_files(sorted((runtime_dir / "redteam" / "runs").glob("*.json")))
    from market_agent.security.drill_injector import drill_results

    drills = drill_results(runtime_dir / "drills" / "state.json")
    coverage_files = list(coverage_paths) or sorted((runtime_dir / "threat_coverage").glob("*.json"))
    coverage = _read_json_files(coverage_files)
    changes = _read_json_files([changes_path]) if changes_path else _read_json_files([runtime_dir / "changes.json"])
    flattened: List[Dict[str, Any]] = []
    for item in changes:
        flattened.extend(item.get("changes", [item]) if isinstance(item, dict) else [])
    surface = (record_surface_changes(runtime_dir, inventory_path=Path(surface_inventory), now=now)
               if surface_inventory is not None else [])
    return Evidence(redteam_runs=runs, drills=drills, incidents=[dict(i) for i in incidents], coverage=coverage,
                    changes=flattened + surface + policy_loosenings(releases_path))


def gate_messages(card: Mapping[str, Any]) -> List[str]:
    return [f"{rule['id']} {rule['name']}: {item}" for rule in card["rules"] for item in rule["failures"]]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)
