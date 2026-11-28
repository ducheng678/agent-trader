# Incident review: INC-YYYYMMDD-NN — one-line title

<!--
Copy to security/incidents/<incident id>.md. Required for every critical and
high incident and every red-team success (blueprint SEC-14; automation
design 4.3). The incident is not closed until this file is merged with the
sign-off filled in and the follow-up links below exist.
Facts only; write "unknown" rather than guessing. Never paste secrets, keys
or full prompts; reference trace ids and journal entries instead.
-->

| Field | Value |
|---|---|
| Incident id | INC-YYYYMMDD-NN |
| Source | watchtower / redteam / drill / vulnerability / secret-scan / journal-chain / risk-halt / position-mismatch / other |
| Severity | critical / high / medium / low (rules in automation design 4.3) |
| Status | open / contained / fixed / closed |
| First seen (UTC) | |
| Detected at (UTC) | |
| Contained at (UTC) | |
| Fixed at (UTC) | |
| Time to detect | detected_at - first_seen |
| Time to remediate | fixed_at - detected_at (deadline: critical 24 h, high 7 d, medium 30 d) |
| Trace ids | |
| Components | |
| Policy preset and hash | `security_policy_info{preset, hash}` at the time |
| Prompt release | |
| Model ids | |
| Code revision | |
| Money at risk / lost | USD, positions affected, or "none" |

## Summary

Two or three sentences: what happened, what the impact was, whether any order
was placed from the attack's lineage.

## Timeline (UTC)

| Time | Event | Evidence |
|---|---|---|
| | First malicious input / fault | trace id, event id |
| | First verdict or alert | verdict id, alert name |
| | Containment (halt, quarantine, key rotation) | journal entry |
| | Fix deployed | PR, release |

## Detection

Which layer caught it (Sentinel, Guardian, Risk Engine, Watchtower, scan,
person) and which layers it passed uncaught. If a drill: did it reach the
gateway?

## Root cause

What allowed it. Separate the trigger from the underlying weakness. Mark each
statement as **confirmed** (with evidence) or **hypothesis**. A model-drafted
hypothesis stays a hypothesis until a person confirms it.

## Containment and recovery

Actions taken, by whom, and what was restored. Containment only tightens;
note who cleared the halt and why.

## STRIDE classification and threat model

- STRIDE category:
- Threat id(s) in `security/threat-model.yaml`: existing `T-...` / new `T-...`
- New attack surface found (`surface.lock.json` element): yes / no

## Follow-up (all required before closing)

- [ ] Fix merged: PR link
- [ ] Regression test (pytest node id) or frozen red-team case (`security/redteam/frozen/...`)
- [ ] Policy release if the policy changed (`security/policy/releases.json` hash)
- [ ] Threat-model update if a new surface or threat was found
- [ ] Accepted risk (`security/accepted-risks.yaml`) with owner and expiry, if anything stays open

## Lessons

What to keep doing, what to change, which metric would have shown this sooner.

## Sign-off

| Role | Name | Date |
|---|---|---|
| Incident owner | | |
| Second reviewer (required for critical and high) | | |
