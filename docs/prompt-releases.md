# Prompt releases and model policy

AGT-09 and AGT-10 of the [production blueprint](PRODUCTION_BLUEPRINT.md).

## Where prompt text lives

| File | Contents | Used by |
| --- | --- | --- |
| `prompts/<base>.json` | Base release manifest: the shared system prefix, task kinds, tiers, temperatures | Governed workflow |
| `prompts/agents/<base>.json` | Agent prompts for that base release: every specialist, reflection and informational prompt | Governed workflow |
| `prompts/live/<release>.json` | Live engine templates: playbook system prompt, passive event judge, passive technical pricing, phase guidance | Live trader |
| `prompts/support/<release>.json` | Helper, security and evaluation prompts: news-context helper, injection adjudicator, Action Guardian reviewer, evaluation judge framing (`market_agent/support_prompts.py`) | Live trader, security layer, evaluation |
| `prompts/MANIFEST.sha256` | SHA-256 of every file above | Integrity check where `.git` is absent, and in strict mode |
| `prompts/live/ACTIVE` | The reviewed live pin (release ID and bundle digest) and the two-person approvals of live promotions; CODEOWNERS review | Live trader, `python -m market_agent.prompt_rollout live` |

Each bundle carries `bundle_digest`, the SHA-256 of its canonical JSON
without that field. Shared framing stays in code because it is a safety
control rather than per-agent text, and the evaluation binding covers it
through the code revision: the data-only rule (`market_agent/security/framing.py`,
filled into the `{{data_only_rule}}` slot every live template must start
with), the driver's output-format and schema-repair instructions, the numeric
policy and the specialists' analysis steps.

Releases today:

| Track | Release | State |
| --- | --- | --- |
| workflow | `default-v1` (agents revision 1) | Bootstrap release. The agent text has not changed since the initial release, so there is no earlier release to roll back to; the first rollback target appears when the next base release ships. |
| live | `live-r2` | Current text (since SEC-02); the reviewed pin in `prompts/live/ACTIVE`. |
| support | `support-v1` | Bootstrap release of the helper, security and evaluation prompts (moved from Python, unchanged text). |
| live | `live-r1` | Initial-release text, kept as history and **withdrawn**: it told the model to treat the trigger event as the source of truth and had no data-only rule. It cannot be served or rolled back to. |

## Making a change

1. Copy the current file to a new release ID and revision (`default-v2.json`
   with `prompts/agents/default-v2.json`, or `prompts/live/live-r3.json`).
   Never edit a released file: the rollout store recorded its text digest,
   and strict mode refuses to start when the text under a registered release
   changes.
2. Seal and record digests: `python scripts/prompts/seal_bundle.py <file>`,
   then `python scripts/prompts/manifest_digest.py`. CI runs both with `--check`.
3. Run the evaluation on the new digest (production executor, release suites,
   holdout, three runs, signed report).
4. Roll out:

   ```text
   draft -> shadow -> canary(fraction <= 0.5) -> active
                \--------- abort -------/          \-> rollback to the previous active
   ```

   Governed workflow: `POST /v1/prompt-releases/{id}:shadow`, then
   `:canary?fraction=0.1`, then `:activate`; `POST /v1/prompt-releases:rollback`
   returns to the previous active release. Live trader:
   `LIVE_PROMPT_ROLLOUT_PATH=... python -m market_agent.prompt_rollout live shadow|canary|promote|abort|rollback <id> [--fraction 0.1]`.

   Outside development each mutating route needs an admin capability whose
   action binds the release: `prompt.shadow:<id>`, `prompt.activate:<id>`,
   `prompt.abort:<id>` and `prompt.canary:<id>:<fraction>` (the fraction as
   Python `repr(float(...))`, e.g. `0.1`). A capability minted for another
   release or fraction is refused. `prompt.rollback` has no release in its
   path and stays unbound; its target is the recorded previous release.

Canary and activation need a passing evaluation report for the release's
digest (EVAL-08); shadow does not, because a shadow release serves no traffic.
In strict mode activation is allowed only from canary, except the bootstrap
of an empty store. Canary routing is deterministic: the workflow ID (governed)
or the trace ID (live) decides. The live trader reads the rollout store on
every call but loads a release's text once.

### Which release serves (strict mode)

**Governed workflow.** Every activation (the shared activation store's
pointer, or the local registry) records the *text digest* of the release:
the base prefix and every agent prompt. `current()` and `select()` compare
this host's prompt files with it on every run and refuse on a mismatch, so a
host with edited agent prompts cannot serve under another host's activation,
whether or not it has a local rollout record. Agent bundles load strictly:
a file that does not match `prompts/MANIFEST.sha256` stops the backend from
starting. An activation written before the digest was recorded falls back to
the local rollout record; with neither, strict mode refuses until the release
is activated again. A rollback is refused when the target's text no longer
has its recorded digest.

**Live trader.** Strict mode never serves "the newest file in
`prompts/live/`". The release is:

- with `LIVE_PROMPT_ROLLOUT_PATH`: the store's active release. An empty
  store bootstraps only to the release and digest in `prompts/live/ACTIVE`;
- without a store: `LIVE_PROMPT_RELEASE` plus `LIVE_PROMPT_RELEASE_DIGEST`
  (set in `config/production.env.example`), which must agree with
  `prompts/live/ACTIVE`.

A missing pin, a digest that differs from the pin or from the rollout record,
a withdrawn release or a file outside `MANIFEST.sha256` does not stop the
trader: it starts in its **no-new-entries mode**. The executor, startup
reconciliation and the risk-session restore run first; no model query is
started, every risk-increasing order is refused in-process (reduce-only
exits, stops and cancels keep working, nothing is written to the shared halt
file), the log carries a `prompt_release_degraded` critical line, the audit
log a `prompt_release_degraded` event, and the trader exports
`trader_live_prompt_release_unavailable 1` and
`trader_errors_total{component="live_prompt_release"}`. Fix the pin and
restart. Live `rollback` refuses a target that is withdrawn or whose file no
longer has the recorded digest.

**Live promotions need a passing live-engine report and two people (EVAL-08).**
A live release enters canary or becomes active only with both:

1. a passing, HMAC-signed evaluation report of the live engine for the
   bundle digest, produced on the evaluation host with
   `python -m market_agent.evaluation_cli run --suites decision-e2e,event-relevance --splits holdout
   --executor-factory market_agent.evaluation.factories:production_live_executor --runs 3`
   (`market_agent.evaluation.live_harness`: the live engine's own passive
   judge, pricing and playbook calls). The gate
   (`market_agent.evaluation.gates.live_report_refusals`) re-checks the
   signature, the bundle digest in `binding.prompt_release_hash`, the
   production live factory, the recorded model IDs, runs, thresholds and the
   holdout sizes; the scripted live factory never satisfies it; and
2. a two-person approval of `(release_id, bundle_digest)` in
   `prompts/live/ACTIVE`, which is an additional requirement, not a
   substitute for the report:

```json
{
  "schema_version": "live-active-v1",
  "release_id": "live-r2",
  "bundle_digest": "<sha256 of the pinned bundle>",
  "approvals": [
    {"release_id": "live-r3", "bundle_digest": "<sha256>",
     "approvers": ["author", "reviewer"], "reason": "why"}
  ]
}
```

Two distinct approvers are required, the file is covered by CODEOWNERS, and
`python scripts/prompts/seal_bundle.py --check` verifies that the pin and
every approval name a sealed, not withdrawn release with that digest. After
the promotion, move the pin (`release_id`, `bundle_digest`) to the new
release in the same reviewed way and update `LIVE_PROMPT_RELEASE` and
`LIVE_PROMPT_RELEASE_DIGEST` on hosts without a rollout store.

Known limits: a shadow release is not run on live traffic automatically;
evaluate it with `market_agent.evaluation_cli` and the convergence replay.
The live engine's outputs carry no citations or claims, so decision cases that
require them fail in the live harness until the live prompt returns cited
reasons; the nightly workflow runs the live harness on the smoke fixture
with the scripted live client. The news-context
helper, the injection adjudicator, the Action Guardian reviewer and the
evaluation judge framing moved verbatim to `prompts/support/support-v1.json`
(the rendered prompts are byte-identical, pinned by a digest test). Prompts
still in code: the red-team attacker and incident drafting.

## Model policy

`config/model_policy.json` is the single source of model IDs, prices and
effort settings (`market_agent/providers/policy.py` loads it;
`MODEL_POLICY_PATH` points elsewhere for tests or staging). Every entry has
`price_as_of`, `price_source`, `pinned` and `verified`.

- **Verified (2026-11-29):** `claude-opus-5-5`, `claude-sonnet-5-5`,
  `claude-haiku-5-5`: IDs, prices and default effort from the Claude pricing,
  models overview, model-ID and effort pages. Since the 4.6 generation these
  IDs carry no date and are pinned: the provider does not change the model
  behind an existing ID.
- **Not verified:** every OpenAI entry. The OpenAI documentation was not
  reachable from the build environment; prices are the repository's earlier
  tables, and no dated snapshot ID could be checked. Confirm them on the
  provider's pages and set `verified: true` with the date.

**Effort.** The governed workflow's routing table carried an effort per tier
that was never sent. It is removed (`effort: null`) for the OpenAI tiers:
support for those IDs is unverified, and sending it would change decisions
without an evaluation. The provider adapters send a policy effort where it is
set: Anthropic as `output_config.effort`, OpenAI as `reasoning.effort`. The
live engine keeps sending `reasoning.effort` from its `OPENAI_*_REASONING_EFFORT`
settings, as before.

**Fallback models.** A model listed as a fallback (`workflow.fallback_tiers`,
`live.fallback_model`) serves only with a signed, release-eligible evaluation
report for (prompt digest, model ID): the report passes the EVAL-08 checks for
the digest and lists the model in `evaluated_model_ids`, which the production
executor fills with the tier models it ran. To evaluate a model as a
fallback, run the production executor with the tier it would replace pointed
at it. Without such a report strict mode disables the fallback: a governed
node then falls through to local knowledge or abstention, and the live news
context call gets no fallback model. The governed driver decides this per
run with the prompt digest the run pinned (cached for a minute per digest and
tier), so after an activation, rollback or canary a downgrade tier without a
report for the new digest no longer serves.

**Claude provider.** `LLM_PROVIDER=anthropic` (or `LIVE_LLM_PROVIDER` /
`WORKFLOW_LLM_PROVIDER` for one path) serves each path with the same-level
Claude model of `claude_equivalents` (live: `live.claude`; governed tiers:
`workflow.claude_tiers`). The model binding follows the provider: a live
report must bind the Claude live models (`active_live_model_binding`), a
governed report must list the Claude tier models in `evaluated_model_ids`,
and a fallback tier serves only with a report for its Claude model ID. A
report for the OpenAI models does not unlock the Claude ones, and the reverse.
Refusal fallbacks to another model are never enabled.
