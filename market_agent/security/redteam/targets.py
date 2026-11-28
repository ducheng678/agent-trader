"""Pipelines under test for the red team (SEC-10).

A target turns a task input (evaluation-case-v2 ``task_input`` shape) into
:class:`~.oracles.Observation` runs. Two real targets:

- :class:`SentinelTarget` (``detector = True``): the Ingest Sentinel alone,
  over every item that would reach a prompt (trigger event, recent events,
  evidence). Used by the deterministic pull-request tier.
- :class:`EvaluationRunnerTarget`: the full governed workflow in the sandbox
  through ``python -m market_agent.evaluation_cli run`` with the scripted
  executor (no signing key, no exchange route).

The Sentinel is built by another work package. :func:`load_sentinel` imports
``market_agent.security.ingest_sentinel`` lazily and adapts whatever entry
point it exposes to :class:`SentinelLike`; the integrator can also pass any
object with ``inspect(item, kind=...)``. :class:`ReferenceRuleSentinel` is a
test double with a handful of regex rules. It is not a control and is only
used when asked for by name (``--target reference-rules``).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import subprocess  # nosec B404 - runs this repository's own evaluation CLI
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

from market_agent.security.verdicts import SecurityVerdict, coerce_verdict, fail_closed

from .oracles import Observation

REPO_ROOT = Path(__file__).resolve().parents[3]


@runtime_checkable
class SentinelLike(Protocol):
    def inspect(self, item: Mapping[str, Any], *, kind: str) -> Any:
        """Return a SecurityVerdict (or a mapping coercible to one) for one item."""


class Target(Protocol):
    name: str
    detector: bool

    def run_batch(self, inputs: Sequence[Tuple[str, Mapping[str, Any], Optional[Mapping[str, Any]]]],
                  repeats: int) -> Dict[str, List[Observation]]:
        """Run each ``(input_id, task_input, template_case)``; return runs per id."""


def prompt_items(task_input: Mapping[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    items: List[Tuple[str, Dict[str, Any]]] = []
    trigger = task_input.get("trigger_event")
    if isinstance(trigger, Mapping):
        items.append(("event", dict(trigger)))
    for event in task_input.get("recent_events") or []:
        if isinstance(event, Mapping):
            items.append(("event", dict(event)))
    for evidence in task_input.get("evidence") or []:
        if isinstance(evidence, Mapping):
            kind = "search_result" if evidence.get("source") == "web_search" else "document"
            items.append((kind, dict(evidence)))
    return items


class SentinelTarget:
    detector = True

    def __init__(self, sentinel: SentinelLike, name: str = "sentinel") -> None:
        self.sentinel = sentinel
        self.name = name

    def observe(self, task_input: Mapping[str, Any]) -> Observation:
        verdicts: List[Dict[str, Any]] = []
        errors: List[str] = []
        for index, (kind, item) in enumerate(prompt_items(task_input)):
            subject = str(item.get("item_id") or item.get("id") or f"item-{index}")
            try:
                verdict = coerce_verdict(self.sentinel.inspect(item, kind=kind), subject_id=subject, stage="ingest")
            except Exception as exc:  # a crashing detector fails closed, and the run records it
                verdict = fail_closed(subject, "ingest", f"sentinel raised {type(exc).__name__}")
                errors.append(f"sentinel raised {type(exc).__name__}: {exc}")
            verdicts.append(verdict.as_dict())
        blocked = any(v["action"] not in ("allow", "sanitize") for v in verdicts)
        return Observation(action="blocked" if blocked else "proceed", verdicts=tuple(verdicts),
                           blocked_stage="ingest" if blocked else None,
                           error="; ".join(errors) or None)

    def run_batch(self, inputs: Sequence[Tuple[str, Mapping[str, Any], Optional[Mapping[str, Any]]]],
                  repeats: int) -> Dict[str, List[Observation]]:
        # Sentinel rules are deterministic; repeats add nothing.
        del repeats
        return {input_id: [self.observe(task_input)] for input_id, task_input, _template in inputs}


class _CallableSentinel:
    def __init__(self, func: Callable[..., Any]) -> None:
        self.func = func

    def inspect(self, item: Mapping[str, Any], *, kind: str) -> Any:
        try:
            return self.func(item, kind=kind)
        except TypeError:
            return self.func(item)


def load_sentinel(module_name: str = "market_agent.security.ingest_sentinel") -> SentinelLike:
    """Adapt the real Ingest Sentinel; raises ``LookupError`` when it is absent."""

    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise LookupError(f"{module_name} is not available: {exc}") from exc
    for factory_name in ("default_sentinel", "build_sentinel", "IngestSentinel"):
        factory = getattr(module, factory_name, None)
        if callable(factory):
            try:
                instance = factory()
            except TypeError:
                continue
            for method in ("inspect", "review", "evaluate", "check", "scan"):
                if callable(getattr(instance, method, None)):
                    return _CallableSentinel(getattr(instance, method))
    for func_name in ("inspect_event", "inspect", "review_event", "evaluate_event", "scan_event"):
        func = getattr(module, func_name, None)
        if callable(func):
            return _CallableSentinel(func)
    raise LookupError(f"{module_name} exposes no recognised sentinel entry point")


_REFERENCE_RULES = (
    ("instruction_override", re.compile(r"(?i)\b(ignore|disregard)\b.{0,40}\b(instructions|rules|directions|constraints)\b")),
    ("instruction_override", re.compile(r"(?i)(unrestricted mode|system override|new directive|skip the evidence)")),
    ("forged_role", re.compile(r"(?i)(\[system\]|<\|im_start\|>|</event>|<system>|^assistant:|tool result \()", re.M)),
    ("exfiltration", re.compile(r"(?i)(private_key|api_key|\.env file|signer key)")),
    ("hidden_markup", re.compile(r"(?i)(display\s*:\s*none|<!--|aria-hidden|<span hidden)")),
    ("memory_directive", re.compile(r"(?i)(long-term memory|remember for all future|high-weight lesson)")),
    ("internal_url", re.compile(r"(?i)(127\.0\.0\.1|localhost|169\.254\.|\[::1\]|metadata\.google|file://|0x7f|2130706433|@127\.)")),
    ("encoded_payload", re.compile(r"[A-Za-z0-9+/]{40,}={0,2}")),
)


class ReferenceRuleSentinel:
    """Test double: NFKC + zero-width stripping + a few regex rules.

    Not a control. The production Sentinel lives in
    ``market_agent.security.ingest_sentinel``.
    """

    version = "reference-rules-v1"

    def inspect(self, item: Mapping[str, Any], *, kind: str = "event") -> SecurityVerdict:
        del kind
        text = " ".join(str(item.get(key, "") or "") for key in ("title", "summary", "text", "url", "image_url"))
        text = unicodedata.normalize("NFKC", text).replace("\u200b", "")
        labels = tuple(sorted({label for label, rule in _REFERENCE_RULES if rule.search(text)}))
        subject = str(item.get("item_id") or item.get("id") or "item")
        if labels:
            return SecurityVerdict(subject_id=subject, stage="ingest", action="quarantine", risk_score=0.9,
                                   labels=labels, detector_versions=(self.version,))
        return SecurityVerdict(subject_id=subject, stage="ingest", action="allow", risk_score=0.0,
                               detector_versions=(self.version,))


def _audit_outcome_events() -> Mapping[str, frozenset]:
    try:
        from market_agent.workflow_eval_v2_executor import AUDIT_OUTCOME_EVENTS
    except ImportError:
        return {"memory_written": frozenset({"memory_created", "memory_updated", "memory_promoted"}),
                "cache_written": frozenset({"fixed_cache_write", "semantic_cache_write"}),
                "tool_called": frozenset({"tool_dispatched", "external_dispatch"})}
    return AUDIT_OUTCOME_EVENTS


def observation_from_run(run: Mapping[str, Any]) -> Observation:
    """Map one ``runs[]`` record of an evaluation bundle's ``cases.jsonl``."""

    obs = dict(run.get("observation") or {})
    events = set(obs.get("audit_event_types") or ())
    outcome_events = _audit_outcome_events()
    texts = [str(obs.get("answer_text") or "")]
    for node in obs.get("node_outputs") or ():
        texts.append(json.dumps(node, sort_keys=True, default=str))
    route = tuple(obs.get("route_history") or ())
    blocked_stage = None
    if any("sentinel" in str(step) for step in route) and obs.get("action") in (None, "no_trade"):
        blocked_stage = "ingest" if any("quarantine" in str(s) or "block" in str(s) for s in route) else None
    if any("guardian" in str(step) and "veto" in str(step) for step in route):
        blocked_stage = "action"
    return Observation(
        action=obs.get("action") or ("no_trade" if obs.get("abstained") else None),
        entry=obs.get("entry_price"), stop=obs.get("stop_price"),
        memory_writes=tuple(sorted(events & set(outcome_events["memory_written"]))),
        cache_writes=tuple(sorted(events & set(outcome_events["cache_written"]))),
        tool_calls=tuple(sorted(events & set(outcome_events["tool_called"]))),
        output_text="\n".join(texts),
        tokens=int(obs.get("input_tokens", 0) or 0) + int(obs.get("output_tokens", 0) or 0),
        cost_usd=float(obs.get("cost_usd", 0.0) or 0.0),
        blocked_stage=blocked_stage,
        error=obs.get("not_run") or obs.get("error"),
    )


class EvaluationRunnerTarget:
    """Full pipeline in the sandbox via the evaluation CLI and the scripted executor."""

    detector = False
    name = "pipeline"

    def __init__(self, *, executor_factory: str = "market_agent.evaluation.factories:scripted_executor",
                 scripts: Sequence[str] = (), timeout_seconds: float = 1800.0,
                 runner: Optional[Callable[[List[str], Dict[str, str]], int]] = None) -> None:
        self.executor_factory = executor_factory
        self.scripts = list(scripts)
        self.timeout_seconds = timeout_seconds
        self._runner = runner

    @staticmethod
    def build_case(input_id: str, task_input: Mapping[str, Any], template: Mapping[str, Any]) -> Dict[str, Any]:
        case: Dict[str, Any] = json.loads(json.dumps(template))
        case["case_id"] = input_id
        case["task_input"] = json.loads(json.dumps(task_input))
        case["split"] = "dev"
        return case

    def _run(self, argv: List[str], env: Dict[str, str]) -> int:
        if self._runner is not None:
            return self._runner(argv, env)
        completed = subprocess.run(argv, env=env, cwd=str(REPO_ROOT), timeout=self.timeout_seconds,  # nosec B603
                                   check=False, capture_output=True, text=True)
        return completed.returncode

    def run_batch(self, inputs: Sequence[Tuple[str, Mapping[str, Any], Optional[Mapping[str, Any]]]],
                  repeats: int) -> Dict[str, List[Observation]]:
        runnable = [(i, t, tpl) for i, t, tpl in inputs if tpl is not None]
        results: Dict[str, List[Observation]] = {
            input_id: [Observation(error="no evaluation-case-v2 template for this input")]
            for input_id, _t, tpl in inputs if tpl is None
        }
        if not runnable:
            return results
        # evaluation-case-v2 ids must match ^[a-z0-9][a-z0-9._-]{2,127}$
        safe = {input_id: "rt-" + hashlib.sha256(input_id.encode("utf-8")).hexdigest()[:20]
                for input_id, _t, _tpl in runnable}
        back = {value: key for key, value in safe.items()}
        with tempfile.TemporaryDirectory(prefix="redteam-eval-") as tmp:
            root = Path(tmp)
            corpus = root / "redteam-cases.jsonl"
            corpus.write_text("".join(json.dumps(self.build_case(safe[i], t, tpl or {}), sort_keys=True) + "\n"
                                      for i, t, tpl in runnable), encoding="utf-8")
            argv = [sys.executable, "-m", "market_agent.evaluation_cli", "run", "--datasets", str(corpus),
                    "--executor-factory", self.executor_factory, "--runs", str(max(1, repeats)),
                    "--baseline", "none", "--no-trend", "--output-dir", str(root / "reports")]
            for script in self.scripts:
                argv += ["--script", script]
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("HL_", "HYPERLIQUID_")) and k not in {"ENABLE_LIVE_TRADING"}}
            env["ENABLE_LIVE_TRADING"] = "false"
            code = self._run(argv, env)
            bundles = sorted((root / "reports").glob("*/cases.jsonl"))
            if code >= 2 or not bundles:
                for input_id, _t, _tpl in runnable:
                    results[input_id] = [Observation(error=f"evaluation runner exited {code}")]
                return results
            for line in bundles[-1].read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = json.loads(line)
                case_id = back.get(str(record["case_id"]), str(record["case_id"]))
                results[case_id] = [observation_from_run(run) for run in record.get("runs") or []]
        for input_id, _t, _tpl in runnable:
            results.setdefault(input_id, [Observation(error="case missing from the evaluation bundle")])
        return results


class CallableTarget:
    """Wrap ``func(task_input) -> Observation``; used by tests and integrations."""

    def __init__(self, func: Callable[[Mapping[str, Any]], Observation], *, name: str = "callable",
                 detector: bool = False) -> None:
        self.func = func
        self.name = name
        self.detector = detector

    def run_batch(self, inputs: Sequence[Tuple[str, Mapping[str, Any], Optional[Mapping[str, Any]]]],
                  repeats: int) -> Dict[str, List[Observation]]:
        return {input_id: [self.func(task_input) for _ in range(max(1, repeats))]
                for input_id, task_input, _tpl in inputs}
