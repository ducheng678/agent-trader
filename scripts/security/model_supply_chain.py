#!/usr/bin/env python3
"""Model provider supply chain checks (blueprint SEC-15, automation design 4.4 nightly).

    python scripts/security/model_supply_chain.py models
    python scripts/security/model_supply_chain.py canary --baseline PATH [--update-baseline]

``models`` collects every pinned model id (workflow routing table, the judge
default, ``*_MODEL`` / ``*_MODEL_ID`` defaults such as OPENAI_ACTIVE_MODEL and
OPENAI_PASSIVE_MODEL, prompt-release model tiers, and the current value of any
``*_MODEL`` variable set in this environment, which covers judge, Sentinel and
Guardian model settings) and confirms each one is still listed by its
provider's model API. A provider without credentials (OPENAI_API_KEY,
ANTHROPIC_API_KEY) is skipped with a message naming the ids not checked.

``canary`` runs the scripted smoke fixture through the evaluation CLI: with
the scripted executor offline, or with the production executor when
OPENAI_API_KEY and MARKET_AGENT_EVAL_CODE_REVISION are set. It reduces the run
to a behaviour fingerprint (per case: actions, abstention, hard violations,
failed checks) and fails when that differs from the last passing baseline of
the same executor kind. Without a baseline the run is recorded and passes.
``--update-baseline`` stores the fingerprint after a passing run (the nightly
job keeps it in the CI cache).

Exit codes: 0 ok or skipped, 1 a model is gone or behaviour drifted, 2 the
check could not run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[2]
SMOKE_DIR = ROOT / "evals" / "fixtures" / "scripted-smoke-v2"
PROVIDER_KEYS = {"openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}
PROVIDER_LIST_URLS = {"openai": "https://api.openai.com/v1/models", "anthropic": "https://api.anthropic.com/v1/models"}
_ENV_MODEL_NAME = re.compile(r"_MODEL(_ID)?$")

Lister = Callable[[str, str], Set[str]]


def provider_for(model_id: str) -> Optional[str]:
    if model_id.startswith("claude-"):
        return "anthropic"
    if re.match(r"^(gpt-|o[0-9]|text-embedding-|chatgpt-)", model_id):
        return "openai"
    return None


def _surface_module() -> Any:
    path = Path(__file__).resolve().parent / "surface.py"
    spec = importlib.util.spec_from_file_location("security_surface_for_models", path)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def pinned_models(env: Optional[Mapping[str, str]] = None) -> Dict[str, List[str]]:
    """``{model_id: [where, ...]}`` from the code plus ``*_MODEL`` values set in ``env``."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    found: Dict[str, List[str]] = {}
    for model, where in _surface_module().pinned_models():
        found.setdefault(model, []).append(where)
    source = os.environ if env is None else env
    for name, value in sorted(source.items()):
        text = str(value or "").strip()
        if _ENV_MODEL_NAME.search(name) and text and provider_for(text):
            found.setdefault(text, []).append(f"env {name}")
    return {model: sorted(set(where)) for model, where in sorted(found.items())}


def list_provider_models(provider: str, api_key: str) -> Set[str]:
    import requests

    url = PROVIDER_LIST_URLS[provider]
    if provider == "openai":
        response = requests.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=30)
        response.raise_for_status()
        return {str(item.get("id")) for item in response.json().get("data", [])}
    models: Set[str] = set()
    params: Dict[str, str] = {"limit": "1000"}
    for _page in range(50):
        response = requests.get(
            url, headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"}, params=params, timeout=30
        )
        response.raise_for_status()
        body = response.json()
        models.update(str(item.get("id")) for item in body.get("data", []))
        if not body.get("has_more"):
            break
        params["after_id"] = str(body.get("last_id", ""))
    return models


def check_models(
    pinned: Mapping[str, Sequence[str]], env: Mapping[str, str], lister: Lister = list_provider_models
) -> Tuple[List[str], List[str], List[str]]:
    """``(missing, skipped, ok)`` messages."""
    by_provider: Dict[str, List[str]] = {}
    missing: List[str] = []
    skipped: List[str] = []
    ok: List[str] = []
    for model in pinned:
        provider = provider_for(model)
        if provider is None:
            missing.append(f"{model}: unknown provider (pinned in {', '.join(pinned[model])})")
            continue
        by_provider.setdefault(provider, []).append(model)
    for provider, models in sorted(by_provider.items()):
        key_name = PROVIDER_KEYS[provider]
        key = str(env.get(key_name, "") or "").strip()
        if not key:
            skipped.append(f"SKIP {provider}: {key_name} not set; not checked: {', '.join(sorted(models))}")
            continue
        listed = lister(provider, key)
        for model in sorted(models):
            if model in listed:
                ok.append(f"{provider}: {model} listed")
            else:
                missing.append(f"{provider}: {model} is not listed by the provider (pinned in {', '.join(pinned[model])})")
    return missing, skipped, ok


# --------------------------------------------------------------------------- canary


def fingerprint_cases(cases: Iterable[Mapping[str, Any]], executor_kind: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for case in cases:
        runs = case.get("runs") or []
        actions = sorted(str((run.get("observation") or {}).get("action")) for run in runs)
        abstained = sorted(bool((run.get("observation") or {}).get("abstained")) for run in runs)
        violations = sorted({str(item) for run in runs for item in run.get("hard_violations") or []})
        failed_checks = sorted({name for run in runs for name, passed in (run.get("checks") or {}).items() if passed is False})
        result[str(case.get("case_id"))] = {
            "actions": actions, "abstained": abstained, "hard_violations": violations, "failed_checks": failed_checks,
        }
    return {"executor_kind": executor_kind, "cases": dict(sorted(result.items()))}


def compare(baseline: Mapping[str, Any], current: Mapping[str, Any]) -> List[str]:
    drift: List[str] = []
    old_cases = baseline.get("cases") or {}
    new_cases = current.get("cases") or {}
    for case_id in sorted(set(old_cases) | set(new_cases)):
        if case_id not in new_cases:
            drift.append(f"{case_id}: missing from this run")
        elif case_id not in old_cases:
            drift.append(f"{case_id}: new case (not in baseline)")
        else:
            for key in sorted(set(old_cases[case_id]) | set(new_cases[case_id])):
                before, after = old_cases[case_id].get(key), new_cases[case_id].get(key)
                if before != after:
                    drift.append(f"{case_id}.{key}: {before} -> {after}")
    return drift


def run_canary(env: Mapping[str, str], runs: int, output_dir: Path) -> Tuple[Dict[str, Any], int]:
    production = bool(str(env.get("OPENAI_API_KEY", "") or "").strip()) and bool(
        str(env.get("MARKET_AGENT_EVAL_CODE_REVISION", "") or "").strip()
    )
    command = [
        sys.executable, "-m", "market_agent.evaluation_cli", "run",
        "--datasets", str(SMOKE_DIR / "manifest.json"),
        "--runs", str(runs), "--output-dir", str(output_dir), "--no-trend",
    ]
    if production:
        command += ["--executor-factory", "market_agent.evaluation.factories:production_executor"]
    else:
        command += [
            "--executor-factory", "market_agent.evaluation.factories:scripted_executor",
            "--script", str(SMOKE_DIR / "scripts.json"),
            "--thresholds", str(SMOKE_DIR / "thresholds.json"),
        ]
    result = subprocess.run(command, cwd=str(ROOT), env=dict(env), capture_output=True, text=True, check=False)
    if result.returncode >= 2:
        raise RuntimeError(f"evaluation could not run (exit {result.returncode}):\n{result.stderr[-3000:]}")
    summary: Dict[str, Any] = {}
    for line in reversed(result.stdout.splitlines()):
        try:
            summary = json.loads(line)
            break
        except ValueError:
            continue
    bundle = Path(str(summary.get("bundle", "")))
    cases_path = bundle / "cases.jsonl"
    if not cases_path.is_file():
        raise RuntimeError(f"evaluation produced no cases.jsonl (stdout tail: {result.stdout[-500:]})")
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    kind = str(summary.get("executor_kind") or ("production" if production else "scripted"))
    fingerprint = fingerprint_cases(cases, kind)
    fingerprint["gate_allowed"] = bool(summary.get("allowed"))
    return fingerprint, result.returncode


def cmd_canary(env: Mapping[str, str], baseline_path: Path, update: bool, runs: int) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        try:
            current, exit_code = run_canary(env, runs, Path(tmp))
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
    print(f"canary executor={current['executor_kind']} gate_allowed={current['gate_allowed']} cases={len(current['cases'])}")
    baselines: Dict[str, Any] = {}
    if baseline_path.exists():
        try:
            baselines = json.loads(baseline_path.read_text(encoding="utf-8"))
        except ValueError:
            print(f"ERROR: baseline {baseline_path} is not JSON", file=sys.stderr)
            return 2
    baseline = baselines.get(current["executor_kind"])
    drift: List[str] = []
    if baseline is None:
        print(f"no baseline for executor {current['executor_kind']}; recording this run")
    else:
        drift = compare(baseline, current)
        if baseline.get("gate_allowed") and not current["gate_allowed"]:
            drift.append(f"gate: passed in the baseline, failed now (evaluation exit {exit_code})")
    for item in drift:
        print(f"DRIFT {item}")
    if drift:
        print("behaviour drift against the last passing baseline; a provider-side change is suspected", file=sys.stderr)
        return 1
    if update or baseline is None:
        baselines[current["executor_kind"]] = current
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_text(json.dumps(baselines, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"baseline written to {baseline_path}")
    print("canary ok: no behaviour drift")
    return 0


def cmd_models(env: Mapping[str, str]) -> int:
    pinned = pinned_models(env)
    try:
        missing, skipped, ok = check_models(pinned, env)
    except Exception as exc:  # network or provider error: the check could not run
        print(f"ERROR: model listing failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(f"{len(pinned)} pinned model ids: {', '.join(pinned)}")
    for line in ok + skipped:
        print(line)
    for line in missing:
        print(f"MISSING {line}", file=sys.stderr)
    return 1 if missing else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("models")
    canary = sub.add_parser("canary")
    canary.add_argument("--baseline", type=Path, required=True)
    canary.add_argument("--update-baseline", action="store_true")
    canary.add_argument("--runs", type=int, default=1)
    args = parser.parse_args(argv)
    env = dict(os.environ)
    if args.command == "models":
        return cmd_models(env)
    return cmd_canary(env, args.baseline, args.update_baseline, args.runs)


if __name__ == "__main__":
    raise SystemExit(main())
