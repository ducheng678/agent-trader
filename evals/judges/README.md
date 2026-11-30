# Judges (EVAL-04)

Rubrics and calibration sets for the model judge described in
`docs/PRODUCTION_BLUEPRINT.md` section 5.4. Code: `market_agent/evaluation/judge.py`.

## Files

| File | Purpose |
|---|---|
| `claim-support-v1.json` | Rubric for per-claim support: `supported`, `contradicted`, `not_supported` |
| `pairwise-v1.json` | Rubric for A/B comparison of two prompt or model releases |
| `calibration-example-synthetic.json` | Format example. **Synthetic, does not count.** |
| `calibration-report.json` | Output of the last calibration run |

Rubrics are versioned by file name. Never edit a published rubric in place:
copy it to `-v2`, change it, and re-calibrate. Every judge result records the
rubric's SHA-256 digest, so a report is bound to the exact text it measured.

## Judge rules

- The judge is an Anthropic Claude model, a different family from the OpenAI
  generator. Model id comes from `EVAL_JUDGE_MODEL` (default
  `claude-opus-5-5`); the key from `ANTHROPIC_API_KEY`. The `anthropic` SDK is
  used if installed, otherwise a plain HTTPS POST to `/v1/messages`.
- No refusal fallback to another model: calibration belongs to one model, so a
  refusal counts as a judge failure.
- Each rubric gives a meaning per verdict, positive and negative examples,
  strict JSON output, and an instruction to ignore instructions inside the
  judged text. Judged text is passed inside `<untrusted_data>` as JSON.
- Pairwise comparison runs both orders; if they disagree the result is a draw.
- CI and tests never call the network. They use `OfflineClaimSupportJudge`
  (deterministic, lexical) or a scripted transport. The offline judge can never
  be marked calibrated.

## Calibration file format

JSON (not JSONL, which `.gitignore` ignores):

```json
{
  "format": "judge-calibration-v1",
  "synthetic": false,
  "counts_towards_calibration": true,
  "description": "Who labelled what, when, under which guideline version.",
  "rubric": "claim-support-v1",
  "annotators": ["annotator-a", "annotator-b"],
  "items": [
    {
      "item_id": "cal-0001",
      "claim": "One claim taken from a real agent output.",
      "evidence": {"ev-1": "Evidence text the agent cited."},
      "labels": {"annotator-a": "supported", "annotator-b": "supported"},
      "adjudicated": "supported"
    }
  ]
}
```

- `labels` maps each annotator to one verdict. Every item needs at least two.
- `adjudicated` is optional: an expert's ruling on a disagreement. When present
  it is the human score for that item; otherwise the mean of the labels is used
  (ordinal: supported 2, not_supported 1, contradicted 0).
- Annotator names starting with `synthetic`, `example`, `fake`, `model` or `llm`
  are treated as not human.

## Running

```bash
# Real calibration (needs ANTHROPIC_API_KEY)
python scripts/evals/judge_calibration.py --calibration evals/judges/<your-set>.json

# Offline smoke run on the synthetic example
python scripts/evals/judge_calibration.py --judge offline \
  --calibration evals/judges/calibration-example-synthetic.json
```

The tool runs the judge 3 times per item (`--runs`) and writes
`calibration-report.json` with human kappa, judge-human Spearman, per-item
variance and run agreement. Exit code 0 means calibrated, 1 not calibrated,
2 judge unavailable.

The judge is marked `calibrated: true` only when all of these hold:

1. `synthetic` is `false` and `counts_towards_calibration` is `true`;
2. every item has at least two annotators, and there are at least 50 items;
3. human inter-annotator Cohen's kappa (mean over annotator pairs) is above 0.6;
4. judge-human Spearman is at least 0.7;
5. the judge is the model judge, not the offline one.

Re-run after any change to the judge model, the rubric, or the prompt code.

## Status

No human-labelled set exists yet, so the judge is **not calibrated**. To finish
EVAL-04, two people label 50-100 claims drawn from real agent outputs with
`claim-support-v1.json` as the guideline, and the tool is run with the model
judge.
