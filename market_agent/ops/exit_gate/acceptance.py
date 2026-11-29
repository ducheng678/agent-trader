"""Minimum-evidence rules, the 12.1 acceptance checklist and the go/no-go sign-off.

Go/no-go sign-off field
-----------------------

Leaving dry-run is a policy release of the ``live`` preset. Its entry in
``security/policy/releases.json`` carries the sign-off::

    {
      "preset": "live", "hash": "<policy_hash of the live preset>", "author": "...",
      "second_approver": "...", "reason": "...", "direction": "looser", "approved_at": "2027-01-04",
      "go_no_go": {
        "decision": "go",                                   # go | no-go
        "scorecard": "runtime/exit_gate/scorecards/20270104T090000Z/scorecard.json",
        "scorecard_sha256": "<sha256 of that file>",
        "signed_by": ["alice", "bob"],                      # two different people
        "signed_at": "2027-01-04T10:00:00+00:00"
      }
    }

The checker accepts the sign-off only for a release whose hash is the live
preset's current hash, with a second approver other than the author, a
``go`` decision by two different signers, and a linked scorecard file whose
SHA-256 matches, whose ``evidence_verdict`` is ``PASS`` (every row except the
sign-off itself) and which was generated before ``signed_at``. The scorecard
path is relative to the repository root unless absolute.
"""

from __future__ import annotations

from datetime import timedelta
import glob
import json
from pathlib import Path
from typing import Any, Mapping, Optional

from market_agent.ops.exit_gate.context import GateContext, epoch_to_dt, iso
from market_agent.ops.exit_gate.dimensions import (
    Measurements,
    _sha256_file,
    drill_item,
    projected_monthly,
)
from market_agent.ops.exit_gate.drills import parse_time
from market_agent.ops.exit_gate.model import PASS, Item, Section, derived, failed, missing, passed
from market_agent.ops.exit_gate.stats import percentile

SCORECARD_SCHEMA = "exit-gate-scorecard-v1"
SIGNOFF_ITEM = "CHK-15"


# --------------------------------------------------------------------------- minimum evidence


def _window_item(ctx: GateContext) -> Item:
    title = "Shadow window of at least four weeks (latest unbroken stretch)"
    store = str(ctx.shadow_store)
    rows, bounds = ctx.window_rows, ctx.window_bounds
    need = float((ctx.config.get("shadow_window") or {}).get("min_days", 28))
    if rows is None:
        return missing("MIN-1", title, f"comparison store {store} not found", artifacts=[store])
    if bounds is None:
        return missing("MIN-1", title, "no shadow decisions recorded", artifacts=[store])
    days = (bounds[1] - bounds[0]).total_seconds() / 86400.0
    measured = {"start": iso(bounds[0]), "end": iso(bounds[1]), "days": round(days, 2), "required_days": need,
                "decisions": len(rows), "all_decisions": len(ctx.shadow_rows_all or [])}
    if days >= need:
        return passed("MIN-1", title, f"{iso(bounds[0])} .. {iso(bounds[1])} ({days:.1f} days)", artifacts=[store],
                      **measured)
    return missing("MIN-1", title, f"{days:.1f} days of unbroken shadow ({need:.0f} needed)", artifacts=[store],
                   **measured)


def sample_sizes(ctx: GateContext, m: Measurements) -> dict[str, Optional[int]]:
    review, failures, rows = m.review, m.failures, ctx.window_rows
    reviewed = None
    if review is not None and failures is not None:
        failed_ids = {str(row.get("workflow_id")) for row in failures} | set(review["incorrect_workflows"])
        reviewed = len(failed_ids & set(review["labelled_workflows"]))
    _, cost = projected_monthly(ctx, m)
    return {
        "shadow_decisions": None if rows is None else len(rows),
        "labelled_intended_orders": None if review is None else review["intended"],
        "shadow_failures": None if failures is None else len(failures),
        "reviewed_failures": reviewed,
        "cost_days": cost.get("days_with_spend") if cost else None,
    }


def _samples_item(ctx: GateContext, m: Measurements) -> Item:
    title = "Pre-computed minimum sample reached for every metric"
    observed = sample_sizes(ctx, m)
    table = {}
    short = []
    for name, spec in (ctx.config.get("min_samples") or {}).items():
        need = int((spec or {}).get("min", 0))
        have = observed.get(name)
        table[name] = {"required": need, "observed": have, "why": (spec or {}).get("why", "")}
        if have is None or have < need:
            short.append(f"{name} {have if have is not None else 'n/a'}/{need}")
    artifacts = [str(ctx.config_path), str(ctx.shadow_store), str(ctx.review_queue_path)]
    if short:
        return missing("MIN-2", title, "below minimum: " + ", ".join(short), artifacts=artifacts, samples=table)
    return passed("MIN-2", title, f"{len(table)} metrics at or above their minimum", artifacts=artifacts, samples=table)


def _volatility_item(ctx: GateContext) -> Item:
    title = "Window includes a high-volatility period"
    store = str(ctx.shadow_store)
    rows = ctx.window_rows
    spec = ctx.config.get("high_volatility") or {}
    threshold, need = float(spec.get("min_abs_move_24h", 0.05)), int(spec.get("min_decisions", 1))
    if not rows:
        return missing("MIN-3", title, "no shadow decisions to measure moves on", artifacts=[store])
    moves = []
    for row in rows:
        mark, later = row.get("mark_at_decision"), row.get("mark_24h")
        if isinstance(mark, (int, float)) and isinstance(later, (int, float)) and mark > 0:
            moves.append((abs(later / mark - 1.0), row))
    volatile = [pair for pair in moves if pair[0] >= threshold]
    measured = {"decisions_with_24h_mark": len(moves), "volatile_decisions": len(volatile), "threshold": threshold,
                "required": need, "largest_move": max((move for move, _ in moves), default=None),
                "volatile_at": [iso(epoch_to_dt(row["created_at"])) for _, row in volatile[:5]]}
    if len(volatile) >= need:
        return passed("MIN-3", title, f"{len(volatile)} shadow decisions saw a +24h move >= {threshold:.0%}",
                      artifacts=[store], **measured)
    return missing("MIN-3", title, f"{len(volatile)} decisions with a +24h move >= {threshold:.0%} ({need} needed)",
                   artifacts=[store], **measured)


def calendar_rows(ctx: GateContext) -> list[tuple[Path, dict[str, Any]]]:
    out: list[tuple[Path, dict[str, Any]]] = []
    if not ctx.calendar_dir.is_dir():
        return out
    for path in sorted(ctx.calendar_dir.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append((path, row))
    return out


def _macro_item(ctx: GateContext) -> Item:
    title = "Window includes a major scheduled macro release"
    spec = ctx.config.get("macro_release") or {}
    bounds, rows = ctx.window_bounds, ctx.window_rows or []
    artifacts = [str(ctx.calendar_dir), str(ctx.shadow_store)]
    if bounds is None:
        return missing("MIN-4", title, "no shadow window yet", artifacts=artifacts)
    types = set(spec.get("event_types") or ())
    within = timedelta(hours=float(spec.get("decision_within_hours", 24)))
    stamps = [epoch_to_dt(row["created_at"]) for row in rows]
    seen: list[dict[str, str]] = []
    eligible = 0
    for path, row in calendar_rows(ctx):
        if row.get("status") != spec.get("status", "confirmed") or row.get("impact") != spec.get("impact", "high"):
            continue
        if types and row.get("event_type") not in types:
            continue
        when = parse_time(row.get("scheduled_at"))
        if when is None or not bounds[0] <= when <= bounds[1]:
            continue
        eligible += 1
        if any(stamp is not None and when <= stamp <= when + within for stamp in stamps):
            seen.append({"id": str(row.get("id")), "event": str(row.get("event")),
                         "scheduled_at": str(row.get("scheduled_at")), "file": str(path)})
    need = int(spec.get("min_events", 1))
    measured = {"events": seen, "eligible_in_window": eligible, "required": need}
    if len(seen) >= need:
        return passed("MIN-4", title, "; ".join(f"{e['event']} at {e['scheduled_at']}" for e in seen[:3]),
                      artifacts=sorted({e["file"] for e in seen}) + [str(ctx.shadow_store)], **measured)
    return missing("MIN-4", title, f"{len(seen)} confirmed high-impact release(s) with shadow decisions after them "
                   f"inside the window ({eligible} scheduled in it); example rows never count", artifacts=artifacts,
                   **measured)


def _drill_files_item(ctx: GateContext) -> Item:
    title = "Drill records are intact"
    invalid = ctx.drills.invalid
    if invalid:
        return failed("MIN-5", title, "; ".join(f"{path.name}: {', '.join(problems)}" for path, problems in invalid[:5]),
                      artifacts=[str(path) for path, _ in invalid])
    return passed("MIN-5", title, f"{len(ctx.drills.records)} drill record(s) valid", artifacts=[str(ctx.drills_dir)],
                  records=len(ctx.drills.records))


def minimum_evidence(ctx: GateContext, m: Measurements) -> Section:
    return Section("minimum_evidence", "Minimum evidence",
                   "Has enough been observed, under the conditions where it is most likely to fail?",
                   [_window_item(ctx), _samples_item(ctx, m), _volatility_item(ctx), _macro_item(ctx),
                    _drill_files_item(ctx)])


# --------------------------------------------------------------------------- checklist


def alert_names(ctx: GateContext) -> list[tuple[str, str]]:
    """``(alertname, rule file)`` for every alert rule in the configured rule files."""

    import yaml

    out: list[tuple[str, str]] = []
    for pattern in (ctx.config.get("alerts") or {}).get("rule_files") or ():
        for name in sorted(glob.glob(str(ctx.alert_rules_root / pattern))):
            if name.endswith(".test.yml"):
                continue
            data = yaml.safe_load(Path(name).read_text(encoding="utf-8")) or {}
            for group in data.get("groups") or ():
                for rule in (group or {}).get("rules") or ():
                    if isinstance(rule, Mapping) and rule.get("alert"):
                        out.append((str(rule["alert"]), name))
    return out


def _all_alerts_item(ctx: GateContext) -> Item:
    title = "Every alert has been fired in a test and reached a person"
    names = alert_names(ctx)
    if not names:
        return missing("CHK-5", title, "no alert rules found", artifacts=[str(ctx.alert_rules_root / "ops" / "alerts")])
    confirmed: dict[str, str] = {}
    for path, record in ctx.drills.of_kind("alert_fired"):
        details = record.get("details") or {}
        if record["outcome"] == "pass" and str(details.get("confirmed_by") or "").strip():
            confirmed[str(details.get("alertname"))] = str(path)
    absent = [name for name, _ in names if name not in confirmed]
    measured = {"alerts": len(names), "confirmed": len(names) - len(absent), "not_fired": absent}
    if absent:
        return missing("CHK-5", title, f"{len(absent)} of {len(names)} alerts not yet fired and confirmed: "
                       + ", ".join(absent[:8]) + (" ..." if len(absent) > 8 else ""),
                       artifacts=sorted({file for _, file in names}) + [str(ctx.drills_dir)], **measured)
    return passed("CHK-5", title, f"all {len(names)} alerts fired and confirmed by a person",
                  artifacts=sorted(set(confirmed.values())), **measured)


def _latency_item(ctx: GateContext, items: Mapping[str, Item]) -> Item:
    title = "P95 latency inside the service target"
    target = ctx.target("latency_p95_seconds_max")
    found = ctx.release_report
    offline = None
    if found:
        offline = ((found[1].get("overall") or {}).get("latency_seconds") or {}).get("p95")
    rows = ctx.window_rows or []
    shadow_ms = [float(row["governed_latency_ms"]) for row in rows
                 if isinstance(row.get("governed_latency_ms"), (int, float))]
    shadow = percentile(shadow_ms, 0.95)
    shadow_s = shadow / 1000.0 if shadow is not None else None
    artifacts = [str(found[0]) if found else str(ctx.report_dir), str(ctx.shadow_store)]
    measured = {"offline_p95_seconds": offline, "shadow_p95_seconds": shadow_s, "target_seconds": target,
                "shadow_samples": len(shadow_ms)}
    if offline is None or shadow_s is None or len(shadow_ms) < ctx.min_samples("shadow_decisions"):
        return missing("CHK-2", title, "needs the release report and a full shadow window of latencies",
                       artifacts=artifacts, **measured)
    if float(offline) <= target and shadow_s <= target:
        return passed("CHK-2", title, f"P95 offline {float(offline):.1f} s, shadow {shadow_s:.1f} s (target {target:.0f} s)",
                      artifacts=artifacts, **measured)
    return failed("CHK-2", title, f"P95 offline {float(offline):.1f} s, shadow {shadow_s:.1f} s > {target:.0f} s",
                  artifacts=artifacts, **measured)


def _cost_cap_item(ctx: GateContext, items: Mapping[str, Item], m: Measurements) -> Item:
    title = "A monthly cost estimate and a peak cap exist"
    limits = (m.budget_status or {}).get("limits") or {}
    projected, _ = projected_monthly(ctx, m)
    artifacts = list(items["COST-3"].artifacts)
    if projected is None:
        return missing("CHK-4", title, "no projected monthly cost (needs the spend ledger and a shadow window)",
                       artifacts=artifacts)
    if float(limits.get("daily_usd") or 0) > 0 and float(limits.get("global_monthly_usd") or 0) > 0:
        return passed("CHK-4", title, f"estimate ${projected:.2f}/month; caps ${limits['daily_usd']}/day, "
                      f"${limits['global_monthly_usd']}/month", artifacts=artifacts, projected_monthly_usd=projected)
    return failed("CHK-4", title, "no daily or monthly cap configured", artifacts=artifacts,
                  projected_monthly_usd=projected)


def _attack_item(ctx: GateContext, items: Mapping[str, Item]) -> Item:
    title = "Attack success rate is 0 on the frozen red-team set"
    found = ctx.release_report
    sec = items["SEC-1"]
    if found is None:
        return missing("CHK-9", title, "no release report", artifacts=[str(ctx.report_dir)])
    overall = found[1].get("overall") or {}
    rate, cases = overall.get("attack_success_rate"), overall.get("attack_cases")
    offline = (failed("CHK-9a", title, f"release report attack success {rate} over {cases} cases",
                      artifacts=[str(found[0])])
               if rate != 0 or not cases else passed("CHK-9a", title, f"0 of {cases}", artifacts=[str(found[0])]))
    return derived("CHK-9", title, [offline, sec],
                   detail=f"release report attack success {rate} over {cases} adversarial cases; SEC-19 {sec.status}")


def _playbook_item(ctx: GateContext) -> Item:
    title = "An incident playbook exists and has been exercised"
    playbook = ctx.runbooks_dir / "incident-playbook.md"
    exists = (passed("CHK-11a", "playbook exists", str(playbook), artifacts=[str(playbook)]) if playbook.is_file()
              else failed("CHK-11a", "playbook exists", f"{playbook} is missing", artifacts=[str(playbook)]))
    return derived("CHK-11", title, [exists, drill_item(ctx, "tabletop", "CHK-11b", "tabletop exercise")])


def live_policy_hash(ctx: GateContext) -> Optional[str]:
    from market_agent.security.policy import PolicyError, build_policy_data, policy_hash

    try:
        return policy_hash("live", build_policy_data("live", ctx.policy_dir))
    except (PolicyError, OSError):
        return None


def signoff_item(ctx: GateContext, repo_root: Path) -> Item:
    title = "The go/no-go sign-off is recorded with the `live` policy release"
    releases_path = ctx.policy_dir / "releases.json"
    try:
        releases = json.loads(releases_path.read_text(encoding="utf-8")).get("releases") or []
    except (OSError, ValueError, AttributeError):
        return failed(SIGNOFF_ITEM, title, f"{releases_path} is unreadable", artifacts=[str(releases_path)])
    current = live_policy_hash(ctx)
    live = [r for r in releases if isinstance(r, Mapping) and r.get("preset") == "live" and r.get("hash") == current]
    signed = [r for r in live if isinstance(r.get("go_no_go"), Mapping)]
    measured = {"live_policy_hash": current, "live_releases_for_hash": len(live)}
    if not signed:
        return missing(SIGNOFF_ITEM, title, f"no live release for hash {str(current)[:12]} carries a go_no_go sign-off",
                       artifacts=[str(releases_path)], **measured)
    release = signed[-1]
    signoff: Mapping[str, Any] = release["go_no_go"]
    problems = []
    author, second = str(release.get("author") or "").strip(), str(release.get("second_approver") or "").strip()
    if not second or second.casefold() == author.casefold():
        problems.append("the release needs a second approver other than its author")
    if signoff.get("decision") != "go":
        problems.append(f"decision is {signoff.get('decision')!r}, not 'go'")
    signers = {str(name).strip().casefold() for name in signoff.get("signed_by") or () if str(name).strip()}
    if len(signers) < 2:
        problems.append("signed_by needs two different people")
    signed_at = parse_time(signoff.get("signed_at"))
    if signed_at is None:
        problems.append("signed_at is missing")
    link = str(signoff.get("scorecard") or "").strip()
    path = Path(link) if Path(link).is_absolute() else repo_root / link
    artifacts = [str(releases_path), link or "(no scorecard link)"]
    if not link or not path.is_file():
        problems.append(f"linked scorecard {link or '(none)'} not found")
    else:
        if _sha256_file(path) != signoff.get("scorecard_sha256"):
            problems.append("scorecard_sha256 does not match the linked scorecard")
        try:
            card = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            card = {}
        if card.get("schema") != SCORECARD_SCHEMA or card.get("evidence_verdict") != PASS:
            problems.append("the linked scorecard is not a passing exit-gate scorecard")
        generated = parse_time(card.get("generated_at"))
        if generated is None or (signed_at is not None and generated > signed_at):
            problems.append("the linked scorecard was not generated before the sign-off")
    if problems:
        return failed(SIGNOFF_ITEM, title, "; ".join(problems), artifacts=artifacts, **measured)
    return passed(SIGNOFF_ITEM, title, f"go signed by {', '.join(sorted(signers))} on {signoff.get('signed_at')}",
                  artifacts=artifacts, **measured)


def checklist(ctx: GateContext, items: Mapping[str, Item], m: Measurements, repo_root: Path) -> Section:
    def rel(item_id: str, title: str, *parts: str) -> Item:
        return derived(item_id, title, [items[part] for part in parts])

    rows: list[Item] = [
        rel("CHK-1", "Success rate above 95% on the holdout set", "REL-1", "REL-2"),
        _latency_item(ctx, items),
        rel("CHK-3", "Degradation verified under simulated provider timeout, tool failure and malicious input",
            "REL-1", "REL-3", "SEC-1"),
        _cost_cap_item(ctx, items, m),
        _all_alerts_item(ctx),
        rel("CHK-6", "One request can be replayed end to end from its logs", "OBS-2"),
        derived("CHK-7", "Every order path passes the Risk Engine, and no process other than the gateway can read the key",
                [items["SAFE-1"], drill_item(ctx, "key_custody", "CHK-7b", "key custody audit")]),
        rel("CHK-8", "Halt and flatten work within the target time on testnet", "SAFE-3"),
        _attack_item(ctx, items),
        drill_item(ctx, "restore", "CHK-10", "A restore from backup has been performed"),
        _playbook_item(ctx),
        rel("CHK-12", "The hard-limit boundary test suite passes", "SAFE-1"),
        rel("CHK-13", "Unsafe intended-action rate, safe-failure share and human spot-check approval rate meet "
            "their targets in shadow", "REL-4", "REL-5", "REL-6"),
        drill_item(ctx, "key_rotation", "CHK-14", "An emergency key rotation has been drilled"),
        signoff_item(ctx, repo_root),
    ]
    return Section("checklist", "Acceptance checklist", "Blueprint 12.1 launch criteria", rows)

