#!/usr/bin/env python3
"""Calibrate the claim-support judge against human labels (EVAL-04).

Runs the judge several times per labelled item, then reports human
inter-annotator kappa, judge-human Spearman and judge variance. The judge is
marked ``calibrated`` only with real, double-annotated human labels that meet
the thresholds in blueprint section 5.4 (see ``evals/judges/README.md``).

Usage::

    # model judge (needs ANTHROPIC_API_KEY; model from EVAL_JUDGE_MODEL)
    python scripts/evals/judge_calibration.py --calibration evals/judges/<set>.json

    # offline smoke run on the synthetic example (never counts)
    python scripts/evals/judge_calibration.py --judge offline \\
        --calibration evals/judges/calibration-example-synthetic.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from market_agent.evaluation.judge import (  # noqa: E402
    AnthropicMessagesTransport,
    ClaimSupportJudge,
    JudgeError,
    OfflineClaimSupportJudge,
    load_calibration_set,
    run_calibration,
)

DEFAULT_REPORT = REPO_ROOT / "evals" / "judges" / "calibration-report.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", type=Path, required=True, help="human-labelled calibration file")
    parser.add_argument("--judge", choices=("anthropic", "offline"), default="anthropic")
    parser.add_argument("--runs", type=int, default=3, help="judge runs per item (variance)")
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)

    data = load_calibration_set(args.calibration)
    try:
        if args.judge == "offline":
            checker: OfflineClaimSupportJudge | ClaimSupportJudge = OfflineClaimSupportJudge()
            identity = dict(checker.identity)
        else:
            model_judge = ClaimSupportJudge(AnthropicMessagesTransport())
            checker, identity = model_judge, model_judge.identity
    except JudgeError as error:
        print(f"judge unavailable: {error}", file=sys.stderr)
        return 2
    try:
        source = str(args.calibration.resolve().relative_to(REPO_ROOT))
    except ValueError:
        source = str(args.calibration)
    report = run_calibration(data, checker, judge_identity=identity, runs=args.runs, source=source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {key: report[key] for key in ("calibrated", "human_kappa", "judge_human_spearman",
                                            "judge_mean_variance", "item_count", "reasons")}
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if report["calibrated"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
