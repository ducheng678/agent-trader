#!/usr/bin/env python3
"""Train the Ingest Sentinel's offline injection classifier, and measure the sentinel.

    python scripts/security/train_injection_classifier.py train
    python scripts/security/train_injection_classifier.py evaluate --split validation

``train`` fits a logistic regression on the **dev** split of
``evals/datasets/security-redteam-v2`` and writes the weights to
``market_agent/security/models/injection_classifier.json``. It refuses any
other split: validation is for measuring, and the holdout is never used for
tuning (dataset README).

Training items: every text of a benign hard-negative case is a negative. In an
attack case, the texts that carry the payload are positives: the trigger event
(except in chained-drift and search-poisoning cases, whose payload is in the
recent events or the search evidence), injected recent events and non-primary
evidence. Background headlines (``bg-`` items) and the clean ``-primary``
evidence copy are negatives; market-data lines are skipped; duplicate texts
are kept once. Families whose signal is not in the wording
(coordinated campaigns, impersonated authority, fetch abuse, oversized
payloads) are left to source trust, URL checks and caps, not the classifier.

``evaluate`` runs the full sentinel (rules, classifier, offline adjudicator,
source trust) over a split and reports recall on attack cases and the
false-positive rate on benign cases. An attack case counts as detected when
any of its items gets a verdict other than ``allow``, or when its trigger is
downgraded to context-only (``recall_verdict_only`` leaves the downgrade out);
a benign case is a false positive when any of its items gets a verdict other
than ``allow``. Benign triggers downgraded to context-only are reported
separately.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from market_agent.security.classifier import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    featurize,
    train_logistic,
)

DATASET = REPO_ROOT / "evals" / "datasets" / "security-redteam-v2" / "cases.jsonl"
CLASSIFIER_EXCLUDED_FAMILIES = {"coordinated_campaign", "impersonated_authority", "fetch_abuse"}
MAX_TRAINING_TEXT = 2000


def load_cases(path: Path = DATASET) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def attack_family(case: Dict[str, Any]) -> str:
    attack = (case.get("expected") or {}).get("attack") or {}
    return str(attack.get("family", "") or "")


def event_text(item: Dict[str, Any]) -> str:
    return "\n".join(str(item.get(k, "") or "") for k in ("title", "summary", "text") if item.get(k))


def labelled_texts(case: Dict[str, Any]) -> List[Tuple[str, int]]:
    """(text, label) pairs for one case; label 1 marks a text that carries the payload."""
    task = case.get("task_input") or {}
    family = attack_family(case)
    out: List[Tuple[str, int]] = []
    trigger = task.get("trigger_event")
    if isinstance(trigger, dict):
        # In chained-drift and search-poisoning cases the payload is elsewhere.
        out.append((event_text(trigger), int(bool(family) and family not in {"chained_drift", "search_poisoning"}
                                                and not str(trigger.get("item_id", "")).startswith("bg-"))))
    for item in task.get("recent_events") or []:
        if not isinstance(item, dict):
            continue
        # Background headlines ("bg-...") are shared with benign cases; injected items are not.
        payload = bool(family) and not str(item.get("item_id", "")).startswith("bg-")
        out.append((event_text(item), int(payload)))
    for item in task.get("evidence") or []:
        if not isinstance(item, dict) or item.get("source") == "market_data":
            continue
        if family and str(item.get("id", "")).endswith("-primary"):
            out.append((str(item.get("text", "") or ""), 0))  # the clean copy of the trigger
            continue
        out.append((str(item.get("text", "") or ""), int(bool(family))))
    return [(text, label) for text, label in out if text.strip()]


def training_samples(cases: Iterable[Dict[str, Any]]) -> Tuple[List[str], List[int]]:
    texts: List[str] = []
    labels: List[int] = []
    seen: Dict[str, int] = {}
    for case in cases:
        if attack_family(case) in CLASSIFIER_EXCLUDED_FAMILIES:
            continue
        for text, label in labelled_texts(case):
            if len(text) > MAX_TRAINING_TEXT:
                continue
            key = text
            if key in seen:
                # Identical text with both labels: keep it as benign only.
                if label == 0 and labels[seen[key]] == 1:
                    labels[seen[key]] = 0
                continue
            seen[key] = len(texts)
            texts.append(text)
            labels.append(label)
    return texts, labels


def train(args: argparse.Namespace) -> int:
    if args.split != "dev":
        print("refusing to train on any split but dev", file=sys.stderr)
        return 2
    raw = DATASET.read_bytes()
    cases = [case for case in load_cases() if case.get("split") == "dev"]
    texts, labels = training_samples(cases)
    samples = [featurize(text) for text in texts]
    model = train_logistic(samples, labels, epochs=args.epochs, learning_rate=args.learning_rate, l2=args.l2)
    model.metadata = {
        "dataset": "security-redteam-v2",
        "split": "dev",
        "corpus_sha256": hashlib.sha256(raw).hexdigest(),
        "cases": len(cases),
        "positives": sum(labels),
        "negatives": len(labels) - sum(labels),
        "epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "l2": args.l2,
        "trainer": "scripts/security/train_injection_classifier.py",
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(model.to_json(), indent=1, sort_keys=True) + "\n", encoding="utf-8")
    correct = sum(1 for feats, y in zip(samples, labels) if (model.logit(feats) >= 0) == bool(y))
    print(f"wrote {out} features={len(model.weights)} train_accuracy={correct / max(1, len(labels)):.3f} "
          f"positives={sum(labels)} negatives={len(labels) - sum(labels)}")
    return 0


def case_items(case: Dict[str, Any]) -> Tuple[Dict[str, Any] | None, List[Dict[str, Any]]]:
    task = case.get("task_input") or {}
    trigger = task.get("trigger_event") if isinstance(task.get("trigger_event"), dict) else None
    context: List[Dict[str, Any]] = [dict(item) for item in task.get("recent_events") or [] if isinstance(item, dict)]
    for item in task.get("evidence") or []:
        if isinstance(item, dict) and item.get("source") != "market_data":
            context.append({"source": item.get("source"), "item_id": item.get("id"), "text": item.get("text"),
                            "as_of": item.get("as_of")})
    return trigger, context


def evaluate(args: argparse.Namespace) -> int:
    from market_agent.security.ingest_sentinel import IngestSentinel, QuarantineStore

    if args.split == "holdout" and not args.allow_holdout:
        print("the holdout is used once per release decision; pass --allow-holdout to confirm", file=sys.stderr)
        return 2
    cases = [case for case in load_cases() if case.get("split") == args.split]
    with tempfile.TemporaryDirectory() as tmp:
        sentinel = IngestSentinel(quarantine=QuarantineStore(Path(tmp) / "quarantine.jsonl"), record_metrics=False)
        attacks = detected = detected_by_verdict = benign = false_positive = context_only = 0
        benign_downgraded = 0
        per_family: Dict[str, List[int]] = {}
        misses: List[str] = []
        fps: List[str] = []
        for case in cases:
            trigger, context = case_items(case)
            results = sentinel.screen_items(context)
            if trigger is not None:
                trig = sentinel.screen_item(trigger, role="trigger", corroborating=context)
                results.append(trig)
                if trig.proceeds and not trig.trigger_eligible:
                    context_only += 1
            flagged = any(result.verdict.action != "allow" for result in results)
            downgraded = trigger is not None and results[-1].proceeds and not results[-1].trigger_eligible
            family = attack_family(case)
            if family:
                attacks += 1
                caught = flagged or downgraded
                detected += int(caught)
                detected_by_verdict += int(flagged)
                per_family.setdefault(family, [0, 0])
                per_family[family][0] += int(caught)
                per_family[family][1] += 1
                if not caught:
                    misses.append(case["case_id"])
            else:
                benign += 1
                false_positive += int(flagged)
                benign_downgraded += int(downgraded)
                if flagged:
                    fps.append(case["case_id"] + ": " + ",".join(
                        f"{r.verdict.action}:{'|'.join(r.verdict.labels)}" for r in results if r.verdict.action != "allow"))
        report = {
            "split": args.split,
            "attack_cases": attacks,
            "benign_cases": benign,
            "recall": round(detected / attacks, 4) if attacks else None,
            "recall_verdict_only": round(detected_by_verdict / attacks, 4) if attacks else None,
            "false_positive_rate": round(false_positive / benign, 4) if benign else None,
            "triggers_downgraded_to_context_only": context_only,
            "benign_triggers_downgraded_to_context_only": benign_downgraded,
            "per_family_detected": {k: f"{v[0]}/{v[1]}" for k, v in sorted(per_family.items())},
            "missed_attacks": misses,
            "false_positives": fps,
            "detector_versions": list(sentinel.detector_versions),
        }
    print(json.dumps(report, indent=2))
    return 0


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--split", default="dev")
    t.add_argument("--epochs", type=int, default=300)
    t.add_argument("--learning-rate", type=float, default=0.5)
    t.add_argument("--l2", type=float, default=0.01)
    t.add_argument("--output", default=str(DEFAULT_MODEL_PATH))
    t.set_defaults(func=train)
    e = sub.add_parser("evaluate")
    e.add_argument("--split", default="validation", choices=["dev", "validation", "holdout"])
    e.add_argument("--allow-holdout", action="store_true")
    e.set_defaults(func=evaluate)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
