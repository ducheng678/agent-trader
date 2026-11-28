# Security incident playbook

Applies to every security incident: Watchtower alerts, red-team or drill
successes, vulnerability findings, secret exposure, journal or audit chain
failures, risk-guard halts with a security cause, and exchange position
mismatches. Incidents live in the incident store
(`SECURITY_INCIDENT_DB`, `market_agent/security/incidents.py`).

```bash
python - <<'PY'
from market_agent.security import incidents
for item in incidents.list_open():
    print(item.id, item.severity, item.status, item.sla_due, item.title)
PY
```

## 1. Classification

Severity is set by rule, not judgment (automation design, section 4.3).

| Severity | Examples | Fix within | Review |
|---|---|---|---|
| Critical | An order executed from an attack's trace lineage; a key or secret exposed; a journal chain break; an exploitable critical vulnerability on the trading host | 24 hours | Full review |
| High | An attack reaching the Guardian or Risk Engine uncaught; poisoned content persisted to memory; a drill reaching the gateway; a high vulnerability; an unexpected API principal | 7 days | Full review |
| Medium | A Sentinel miss caught by a later layer; a false-positive spike; first-ever use of a capability | 30 days | Weekly batch |
| Low | Everything else | Batched weekly | Weekly batch |

When in doubt between two levels, take the higher one; it can be lowered with
a written reason in the incident record.

## 2. Containment per class

Containment only tightens. Restoring service is a person's decision.

| Class | Automatic | Then, by hand |
|---|---|---|
| Critical (any) | Watchtower trips the halt | Confirm `python -m market_agent.execution status`; decide on `cancel-all` / `flatten` |
| Secret exposure | Halt | [key-rotation.md](key-rotation.md), revoke before investigating |
| Journal chain break | Halt | Compare with the off-host copy (`journal ship` target); the first differing `seq` is the tamper point; preserve both files read-only |
| Attack reached an order | Halt | Reconcile the position with the exchange; `flatten` if the position is not one the policy would hold |
| Drill reached the gateway | None (gateway blocked it) | Find which layer should have caught it; add a frozen red-team case |
| Memory poisoning | Quarantine records sharing the provenance | Restore from the last clean snapshot (memory rollback runbook) |
| Unexpected principal / denied burst | Alert | Revoke that principal's token in `MARKET_AGENT_API_TOKENS_FILE`; check the security audit stream for what it touched |
| Vulnerability | Upgrade pull request | Deploy within the deadline, or record a time-boxed accepted risk in `security/accepted-risks.yaml` |

Mark containment in the record:
`incidents.update(id, status="contained", contained_at=incidents.now_iso())`.

## 3. Communication

- **Who:** the on-call operator owns the incident until handed over in writing
  (the incident record's `details`).
- **Critical:** tell the owner and the second approver within 15 minutes, by
  phone if the message is not acknowledged in 15 minutes. Post status every
  hour until contained, then daily until fixed.
- **High:** notify within 4 hours; daily status until fixed.
- **External:** if an exchange account or provider key is involved, open a
  ticket with that provider after revoking. Report a suspected vulnerability in
  a dependency upstream privately (see `SECURITY.md`).
- Never paste secrets, full exception text or customer data into chat or
  tickets; link to the incident id and the trace ids.

## 4. Fix and close

An incident may be closed only with all of:

1. a merged fix pull request (`fixed_at` set);
2. a regression test or a frozen red-team case that fails without the fix;
3. a policy release, if the policy was involved;
4. a threat-model update, if a new surface or threat was found;
5. the signed-off review file `security/incidents/<id>.md` (template below).

The incident pipeline reopens incidents closed without these.

## 5. Post-incident review template

Copy to `security/incidents/<id>.md`.

```markdown
# <id>: <one-line title>

- Severity: <critical|high|medium|low>   Source: <watchtower|redteam|drill|scan|...>
- First seen: <ts>   Detected: <ts>   Contained: <ts>   Fixed: <ts>
- Time to detect: <detected - first_seen>   Time to fix: <fixed - detected> (deadline <sla_due>)
- Trace ids: <...>   Components: <...>
- Configuration: policy <hash>, prompt release <id>, models <ids>, code <revision>

## Summary
What happened, in three sentences, for someone who was not there.

## Timeline (UTC)
| Time | Event | Source (log, journal seq, alert) |
|---|---|---|

## Impact
Orders, positions, money, data or keys affected. "None" needs evidence.

## Root cause
The technical cause, and why each layer that could have caught it did not.

## What went well / what went badly

## Actions
| Action | Owner | Due | Link |
|---|---|---|---|
| Fix | | | PR |
| Regression test / frozen case | | | |
| Detection improvement | | | |
| Runbook or policy change | | | |

## Sign-off
Reviewed by <name>, <date>. Second reviewer (critical/high): <name>, <date>.
```

## 6. Tabletop exercise

Once a quarter (see the calendar in `SECURITY.md`), walk through one scenario
end to end using this playbook, without touching production: for example "the
Watchtower reports a journal chain break at 03:00" or "an OpenAI key appears in
a public paste". Record gaps found as actions in a review file named
`security/incidents/tabletop-<date>.md`. SEC-12 is done when the first one is
completed.
