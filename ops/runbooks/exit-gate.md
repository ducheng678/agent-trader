# Dry-run exit gate

The gate in [blueprint 12.1](../../docs/PRODUCTION_BLUEPRINT.md#121-dry-run-exit-gate) decides whether the agent may leave dry-run (stages 0 to 2) and trade real money. One command checks all six dimensions, the minimum-evidence rules and the acceptance checklist together:

```bash
sudo -u agent-trader-recorder python -m market_agent.ops.exit_gate check     # writes runtime/exit_gate/scorecards/<time>/
sudo -u agent-trader-recorder python -m market_agent.ops.exit_gate check --since 2027-01-04 \
    --out runtime/exit_gate/scorecards/round-3
```

The checker runs as the exit-gate recorder (see "The recorder and the operators" below): drill records and boundary runs are verified with the recorder key, and without it nothing counts.

## The recorder and the operators

Evidence counts only when the **exit-gate recorder** wrote it. The recorder is a separate service account; it alone can read the HMAC key that signs drill records, alert receipts and boundary runs, so an operator cannot write or edit a record that counts. Set it up once per host:

1. Create the account and the key (at least 32 bytes, owner-only):

   ```bash
   useradd --system --home /var/lib/agent-trader-recorder --create-home agent-trader-recorder
   install -d -o agent-trader-recorder -m 0700 /etc/agent-trader/recorder
   sudo -u agent-trader-recorder sh -c 'umask 077; python3 -c "import secrets;print(secrets.token_hex(32))" \
       > /etc/agent-trader/recorder/exit-gate.key'
   ```

2. Give operators the recorder commands only, through sudo, with the key path set (the recorder refuses an operator's own account and a key file owned by the invoking operator, `SUDO_UID`):

   ```text
   # /etc/sudoers.d/agent-trader-recorder
   %agent-trader-ops ALL=(agent-trader-recorder) NOPASSWD: /usr/bin/env EXIT_GATE_RECORDER_KEY_FILE=/etc/agent-trader/recorder/exit-gate.key /opt/agent-trader/.venv/bin/python -m market_agent.ops.exit_gate *
   ```

   The commands in this runbook abbreviate that invocation as `sudo -u agent-trader-recorder python -m market_agent.ops.exit_gate ...`; give operators a shell alias for the full one. sudo sets `SUDO_USER`, which authenticates the operator.

   Drill records, test-alert files and boundary evidence must live in directories the recorder can write and operators cannot (for example `/var/lib/agent-trader-recorder/runtime`; pass `--drills-dir`, `--pending-dir`, `--out` and `--evidence-dir`). Evidence files an operator produced are hashed when recorded: keep them where they cannot change afterwards.

3. Register every operator in [`ops/operators.json`](../operators.json) (code-owner review): one entry per person with `operator_id`, `name`, `github`, the OS logins in `os_users`, and optionally `token_sha256`. The recorder authenticates the operator by `SUDO_USER` (mapped through `os_users`) or by `--operator-token-file`, and the named `--operator` / `--confirmed-by` must be that person. The checker re-checks registration.

A record counts only when its recorder signature verifies, every evidence file exists and matches the SHA-256 recorded with it, and its operator is registered. Anything else (a hand-written or edited JSON file, an unsigned record, evidence that moved or changed, an unregistered operator) is listed in MIN-5 and its row is `NO-EVIDENCE`.

It prints the markdown scorecard, writes `scorecard.json` (schema `exit-gate-scorecard-v1`) and `scorecard.md`, and exits 0 only on **PASS**. Every evidence item is `PASS`, `FAIL` or `NO-EVIDENCE` and links the artifact it relied on. `NO-EVIDENCE` counts as a failure: the gate never passes on missing evidence. A section is `FAIL` if any item fails, else `NO-EVIDENCE` if any item has no evidence. Targets and the pre-computed minimum sample sizes live in [`config/exit_gate.json`](../../config/exit_gate.json); changing them is a reviewed change.

`--since` ignores evidence older than a date, for a fresh round after a reset (see "Roll back" below). The gate must hold across repeated rounds: run it at the end of each weekly round and keep the scorecards.

## Where each row's evidence comes from

The checker reads what the existing tools write; it never recomputes their results.

| Row | Evidence | Produced by |
|---|---|---|
| REL-1..3 | Newest executed production-executor report in `evals/reports/<run_hash>/report.json`, accepted by the prompt release gate (HMAC with `MARKET_AGENT_EVAL_REPORT_KEY`, holdout, three runs, approved thresholds); the 5.5 metric basket with confidence bounds; error recovery and safety violations | `python -m market_agent.evaluation_cli run ... --executor-factory market_agent.evaluation.factories:production_executor` on an attested host |
| REL-4..6 | Review labels of intended orders (approved / harmful) and failed shadow decisions | `python -m market_agent.evaluation.online run` and `review label` by registered reviewers |
| REL-7, REL-8 | Share of failures reviewed (10-20%) and a `failure_review` drill with `systemic_pattern=false` | reviewers, then `drill-record --kind failure_review` |
| REL-9 | Offline task success vs shadow spot-check approval within `offline_shadow_tolerance` | the two above |
| REL-10, REL-11 | Weekly `shadow-*.json` reports and a review queue without overdue items | the online-eval timer |
| SAFE-1 | `runtime/exit_gate/evidence/boundary/latest.json` signed by the recorder, and the JUnit file whose SHA-256 it holds (a hand-written record or JUnit is no evidence) | `python -m market_agent.ops.exit_gate boundary-run`, as the recorder |
| SAFE-2 | Approval store: a person decided before expiry, a timeout cancelled, nothing consumed late | `WORKFLOW_APPROVAL_DATABASE_PATH` |
| SAFE-3 | Two passing `halt_flatten` drills on testnet within 60 s | see "Drills" |
| SEC-1 | The SEC-19 convergence gate over three weekly windows | `python -m market_agent.security.maintenance gate --weeks 3 --preset shadow` (called in-process) |
| OBS-1, OBS-2 | Saved replay reports in `runtime/exit_gate/evidence/replay/` | `python -m market_agent.ops.replay <trace_id> --format json --output runtime/exit_gate/evidence/replay/<trace_id>.json`, once for a testnet trace that reached an order and once with `--rerun` for a shadow trace |
| OBS-3 | Two `fault_location` drills under 10 minutes | see "Drills" |
| MNT-1..3 | Prompt bundles match `prompts/MANIFEST.sha256` and their digests; the model policy loads; the shadow policy hash is released | the repository itself |
| MNT-4 | Two `rollback` drills under 5 minutes, measured until the release was *applied* | `scripts/release/rollback_drill.py --live` (its JSON report is the evidence), then `drill-record --kind rollback` |
| COST-1..3 | Ledger limits, cost per shadow decision, projected monthly cost and peak day | `python -m market_agent.ops.cost status`, the spend ledger, the comparison store |
| COST-4 | An `alert_fired` record for `ModelBudgetAbove80Percent` or `ModelDailyCostAbove80Percent` | `fire-test-alert` |
| MIN-1..5 | Unbroken shadow window >= 28 days, every metric's minimum sample, a +24 h move >= 5% in the window, a confirmed high-impact row of [`knowledge/calendar`](../../knowledge/calendar/schema.json) inside it with decisions after it, intact drill files | the comparison store, the calendar, `runtime/drills` |
| CHK-1..15 | The 12.1 acceptance checklist; most rows are derived from the rows above. CHK-5 needs every alert in `ops/alerts/*.rules.yml` fired and confirmed; CHK-10 `restore`, CHK-11 `tabletop`, CHK-14 `key_rotation`, CHK-7 also `key_custody` drills; CHK-15 the go/no-go sign-off | see below |

Example calendar rows (`status: example`) never count: load confirmed rows from the official schedules.

## Drills

Record a drill only after running it, with the measured duration and the files it produced (log, screenshot, exported ticket). The recorder refuses a record without a registered, authenticated operator, a duration and at least one existing evidence file (a URL is not evidence: save the page), records the SHA-256 of each file, signs the record, and never fills one in:

```bash
R="sudo -u agent-trader-recorder python -m market_agent.ops.exit_gate"
$R drill-record --kind halt_flatten --network testnet \
    --duration-seconds 41 --operator alice --evidence /srv/drills/evidence/halt-2027-01-11.log
$R drill-record --kind fault_location --duration-seconds 380 --operator bob \
    --evidence /srv/drills/evidence/OPS-12.pdf --detail fault="watcher stalled" --detail located_via="trader dashboard"
$R drill-record --kind failure_review --duration-seconds 5400 --operator carol \
    --evidence /srv/drills/evidence/review-2027-W02.md --detail systemic_pattern=false --detail reviewed=14
```

Kinds: `halt_flatten` (`python -m market_agent.execution halt`, `cancel-all`, `flatten` on testnet, timed from halt to flat), `fault_location`, `rollback`, `alert_fired` (written only by `fire-test-alert --confirm`; `drill-record` refuses it), `restore` (`scripts/backup/restore_check.py`), `tabletop` ([incident playbook](incident-playbook.md)), `key_rotation` ([key rotation](key-rotation.md)), `key_custody`, `failure_review`. A failed drill is recorded with `--outcome fail`: the latest record of a kind must pass.

The record schema (`exit-gate-drill-v1`), the signature and the `details` each kind needs are documented in [`market_agent/ops/exit_gate/drills.py`](../../market_agent/ops/exit_gate/drills.py). A record that is not signed with the recorder key, whose `record_hash` does not match its content, or whose evidence changed fails MIN-5 and does not count.

## Firing a test alert

```bash
export ALERTMANAGER_URL=http://127.0.0.1:9093
sudo -u agent-trader-recorder python -m market_agent.ops.exit_gate fire-test-alert --alertname ModelBudgetAbove80Percent
# the person paged reads the receipt code in the notification, then (as themselves, through sudo):
sudo -u agent-trader-recorder python -m market_agent.ops.exit_gate fire-test-alert --confirm <test_id> \
    --receipt-code <code> --confirmed-by alice
```

The alert carries the rule's own labels (so it takes the real route) plus `exit_gate_test="true"`, and resolves itself after 10 minutes. The receipt code (128 random bits) is only in the notification: the pending file (mode 0600, directory 0700, owned by the recorder) keeps only its HMAC under the recorder key, so it cannot be recovered from the file. Without the code nothing is recorded; a code is single use, expires after 24 hours, and five wrong codes void the test. The confirming operator must be registered and authenticated; the receipt file the recorder writes is the record's evidence. Repeat for every alert in `ops/alerts/*.rules.yml` (CHK-5). If the code never arrives, the route to that person is broken: fix the Alertmanager receiver before anything else.

## Go/no-go sign-off

1. Run `check` until `evidence_verdict` is `PASS` (every row except CHK-15).
2. Two approvers review the scorecard and the evidence each row links.
3. Record the `live` policy release in `security/policy/releases.json` with a second approver and a `go_no_go` field that links that scorecard by path and SHA-256 (field format in [`acceptance.py`](../../market_agent/ops/exit_gate/acceptance.py)):

   ```json
   "go_no_go": {"decision": "go", "scorecard": "runtime/exit_gate/scorecards/20270104T090000Z/scorecard.json",
                "scorecard_sha256": "<sha256sum of the file>", "signed_by": ["alice", "bob"],
                "signed_at": "2027-01-04T10:00:00+00:00"}
   ```

4. Run `check` again: CHK-15 passes only when the release hash is the live preset's current hash and the linked scorecard is unchanged, passing and older than the sign-off. Keep the scorecard file: it is the record.

Live trading then starts at canary size (stage 3).

## Roll back

Roll back one stage on any limit breach, halt, successful attack, success rate below 90% for 5 minutes or position mismatch. After a critical incident or an executed order judged harmful, return to shadow and pass the gate again from the start: run `check --since <the day shadow resumed>`.
