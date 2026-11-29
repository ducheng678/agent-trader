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
| live | `live-r2` | Current text (since SEC-02). |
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

Canary and activation need a passing evaluation report for the release's
digest (EVAL-08); shadow does not, because a shadow release serves no traffic.
In strict mode activation is allowed only from canary, except the bootstrap
of an empty store. Canary routing is deterministic: the workflow ID (governed)
or the trace ID (live) decides. The live trader reads the rollout store on
every call but loads a release's text once.

Known limits: a shadow release is not run on live traffic automatically;
evaluate it with `market_agent.evaluation_cli` and the convergence replay.
The live engine has no executed evaluation harness yet, so in strict mode
`live` releases cannot move past shadow until one exists. The news-context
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
context call gets no fallback model.
