"""Re-execute one governed decision offline from its recorded inputs (OBS-06 ``--rerun``).

The real governed workflow (:class:`ProductionWorkflowApplication` with the
coordinated graph, risk gate and assembly, as in the fault suite) runs on the
recorded ``WorkflowRequest`` with the clock set to the recorded ``as_of``.
The model provider is, in order of preference:

1. ``--script <scripted-responses-v1 file>``: the evaluation's
   :class:`~market_agent.evaluation.scripted_provider.ScriptedModelProvider`;
2. the model responses the trace recorded
   (:class:`~market_agent.ops.replay.capture.RecordedModelProvider`).

The prompts are those of the workflow prompt pin the trace recorded
(``prompt_release`` capture record, else the ``prompt_release_digest`` of the
``shadow_intent`` journal entry): :func:`prompt_manager_for_digest` finds the
committed release and agent bundle whose pin digest matches, and the rerun
refuses when none does (it never substitutes the current prompts).

Without a recorded request, or with neither a script nor recorded responses,
nothing runs and the result names what is missing. The outcome is normalised
with the convergence read API and diffed field by field against the recorded
governed decision (comparison row, else the ``shadow_intent`` journal entry).

A legacy-engine decision (``legacy_request`` and ``legacy_model_call``
capture records, no governed request) is re-run by
:func:`rerun_legacy_decision`: ``DiscretionaryLLMEngine.get_playbook`` on the
recorded inputs and engine settings, with the recorded live prompt release
(refused when that release or its digest is not available) and the recorded
provider responses served back in order. Each rerun provider request is
compared with the recorded one by digest, and the playbook is diffed against
the recorded legacy decision.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import threading
from typing import Any, Mapping, Optional, Sequence

from market_agent.ops.replay.capture import Capture, RecordedModelProvider, request_digest

_DIGEST = re.compile(r"^[0-9a-f]{64}$")

COMPARED_FIELDS = ("action", "entry_price", "stop_price", "confidence", "execute_now", "no_trade_reason")
PRICE_TOLERANCE = 1e-9


@dataclass
class RerunResult:
    ran: bool
    provider: str = ""
    missing: list[str] = field(default_factory=list)
    error: str = ""
    outcome: Optional[dict[str, Any]] = None
    recorded: Optional[dict[str, Any]] = None
    recorded_source: str = ""
    diff: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def matches(self) -> Optional[bool]:
        if not self.ran or self.outcome is None or self.recorded is None:
            return None
        return not self.diff

    def as_dict(self) -> dict[str, Any]:
        return {"ran": self.ran, "provider": self.provider, "missing": self.missing, "error": self.error,
                "outcome": self.outcome, "recorded": self.recorded, "recorded_source": self.recorded_source,
                "diff": self.diff, "matches": self.matches, "notes": self.notes}


def recorded_governed_decision(shadow_rows: list[dict[str, Any]],
                               journal_entries: list[dict[str, Any]],
                               workflow_id: str = "") -> tuple[Optional[dict[str, Any]], str]:
    for row in reversed(shadow_rows):
        if not workflow_id or row.get("workflow_id") == workflow_id:
            governed = row.get("governed")
            if isinstance(governed, dict):
                return governed, f"convergence row {row.get('workflow_id')}"
    for entry in reversed(journal_entries):
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
        if entry.get("kind") == "shadow_intent" and (not workflow_id or payload.get("workflow_id") == workflow_id):
            intent = payload.get("intent")
            if isinstance(intent, dict):
                return intent, f"order journal shadow_intent seq {entry.get('seq')}"
    return None, ""


def diff_decisions(recorded: dict[str, Any], outcome: dict[str, Any]) -> list[dict[str, Any]]:
    differences = []
    for name in COMPARED_FIELDS:
        before, after = recorded.get(name), outcome.get(name)
        if isinstance(before, (int, float)) and isinstance(after, (int, float)) \
                and not isinstance(before, bool) and not isinstance(after, bool):
            if abs(float(before) - float(after)) <= PRICE_TOLERANCE * max(1.0, abs(float(before))):
                continue
        elif before == after:
            continue
        differences.append({"field": name, "recorded": before, "rerun": after})
    return differences


class PinnedPromptManager:
    """A prompt manager that serves exactly one recorded workflow prompt pin."""

    def __init__(self, pin: Any, bundle: Any) -> None:
        self._pin = pin
        self._bundle = bundle

    def current(self) -> Any:
        return self._pin

    def components(self, release_id: str) -> Any:
        if release_id != self._pin.release_id:
            raise RuntimeError("the pinned prompt manager serves one release only")
        return self._bundle


def committed_prompt_managers(*, prompts_root: Optional[Path] = None,
                              git_root: Optional[Path] = None) -> list[tuple[PinnedPromptManager, str]]:
    """``(manager, workflow pin digest)`` for every committed (git or MANIFEST-verified) prompt release."""
    from market_agent.prompt_bundles import PromptBundleError, default_agent_bundle, load_agent_bundle
    from market_agent.workflow_production_application import _capture_workflow_prompt_pin
    from market_agent.workflow_prompt_config import PromptPin, load_git_tracked_releases
    from market_agent.workflow_prompt_release import PromptRelease

    repository = (git_root or Path(__file__).resolve().parents[3]).resolve()
    root = (prompts_root or repository / "prompts").resolve()
    try:
        manifests = load_git_tracked_releases(prompts_root=root, git_root=repository)
    except Exception:
        return []
    managers = []
    for manifest in manifests:
        release = PromptRelease.model_validate(manifest.release.model_dump(mode="python"))
        pin = PromptPin(release_id=release.release_id, release_digest=release.digest,
                        output_schema_hash=manifest.output_schema_hash, manifest_hash=manifest.manifest_hash,
                        release=release)
        try:
            bundle = load_agent_bundle(release.release_id, prompts_root=root, strict=False)
        except PromptBundleError:
            bundle = default_agent_bundle()
        manager = PinnedPromptManager(pin, bundle)
        try:
            _pin, digest = _capture_workflow_prompt_pin(manager)
        except Exception:
            continue
        managers.append((manager, digest))
    return managers


def prompt_manager_for_digest(digest: str, *, prompts_root: Optional[Path] = None,
                              git_root: Optional[Path] = None) -> Optional[PinnedPromptManager]:
    """The committed release and agent bundle whose workflow prompt pin digest is ``digest``, else ``None``."""
    if not _DIGEST.fullmatch(str(digest or "")):
        return None
    for manager, candidate in committed_prompt_managers(prompts_root=prompts_root, git_root=git_root):
        if candidate == digest:
            return manager
    return None


def prompt_manager_for_release(release_id: str) -> tuple[Optional[PinnedPromptManager], str]:
    """The pinned manager and pin digest of committed release ``release_id`` (``(None, "")`` when absent)."""
    for manager, digest in committed_prompt_managers():
        if manager.current().release_id == release_id:
            return manager, digest
    return None, ""


def recorded_prompt_digest(capture: Capture, journal_entries: list[dict[str, Any]], workflow_id: str) -> str:
    digest = capture.prompt_release_digest(workflow_id)
    if digest:
        return digest
    for entry in reversed(journal_entries):
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
        if entry.get("kind") == "shadow_intent" and payload.get("workflow_id") == workflow_id \
                and payload.get("prompt_release_digest"):
            return str(payload["prompt_release_digest"])
    return ""


def rerun_decision(capture: Capture, *, shadow_rows: list[dict[str, Any]], journal_entries: list[dict[str, Any]],
                   script: Optional[Path] = None, script_case: str = "") -> RerunResult:
    record = capture.request
    if record is None and capture.legacy_request is not None:
        return rerun_legacy_decision(capture, shadow_rows=shadow_rows, journal_entries=journal_entries)
    if record is None or not isinstance(record.get("request"), dict):
        return RerunResult(False, missing=[
            "the governed WorkflowRequest for this trace (replay capture 'request' record; set "
            "DECISION_REPLAY_CAPTURE_PATH where the decision runs and call capture.record_request)"])
    from market_agent.convergence import decisions
    from market_agent.evaluation import faults
    from market_agent.workflow_contracts import WorkflowRequest

    try:
        request = WorkflowRequest.model_validate(record["request"])
    except Exception as exc:
        return RerunResult(False, error=f"recorded request does not validate: {type(exc).__name__}: {exc}"[:500])
    recorded, recorded_source = recorded_governed_decision(shadow_rows, journal_entries, request.workflow_id)
    result = RerunResult(False, recorded=recorded, recorded_source=recorded_source)
    if recorded is None:
        result.notes.append("no recorded governed decision (convergence row or shadow_intent) to diff against")
    digest = recorded_prompt_digest(capture, journal_entries, request.workflow_id)
    if not digest:
        result.missing.append("the prompt release digest this decision ran with (replay capture 'prompt_release' "
                              "record or the shadow_intent journal entry); the rerun never uses the current prompts")
        return result
    prompt_manager = prompt_manager_for_digest(digest)
    if prompt_manager is None:
        result.missing.append(f"the prompt bundle with workflow pin digest {digest[:12]}... (not among the "
                              "committed prompt releases); the rerun never substitutes the current prompts")
        return result
    result.notes.append(f"prompts: release {prompt_manager.current().release_id} (pin {digest[:12]})")
    client: Any
    if script is not None:
        from market_agent.evaluation.scripted_provider import ScriptBook, ScriptContext, ScriptedModelProvider

        provider = ScriptedModelProvider(ScriptBook.from_file(script))
        provider.register(request.trace_id, ScriptContext(case_id=script_case or request.trace_id))
        client, result.provider = provider, f"scripted ({script})"
        recorded_provider = None
    elif capture.responses:
        recorded_provider = RecordedModelProvider(capture.responses)
        client, result.provider = recorded_provider, f"recorded ({len(capture.responses)} responses)"
    else:
        result.missing.append("recorded model responses for this trace (wrap the governed model client with "
                              "budget_ledger.wrap_governed_model_client and set DECISION_REPLAY_CAPTURE_PATH), "
                              "or pass --script <scripted-responses-v1 file>")
        return result
    start_epoch = float(record.get("as_of_epoch") or record.get("captured_at") or 0.0)
    run = faults.run_workflow(request, model_client=client, plan=None, start_epoch=start_epoch,
                              prompt_release_manager=prompt_manager)
    result.ran = True
    if recorded_provider is not None:
        if recorded_provider.missing:
            result.missing.extend(f"recorded response for {item}" for item in recorded_provider.missing)
        result.notes.extend(recorded_provider.tier_changes)
        unused = len(capture.responses) - recorded_provider.served
        if unused:
            result.notes.append(f"{unused} recorded responses were not requested by the rerun")
    if run.error is not None:
        result.error = f"workflow raised {run.error}"
    result.outcome = decisions.governed_decision_from_result(run.result, symbol=request.active_symbol or "")
    if recorded is not None and result.outcome is not None:
        result.diff = diff_decisions(recorded, result.outcome)
    return result


# --------------------------------------------------------------------------- legacy engine


class RecordedLegacyClient:
    """Serves the legacy engine's recorded provider responses back in order, comparing each request.

    It stands in for the live runtime of either provider: both runtimes
    (:func:`market_agent.llm_runtime_factory.build_live_runtime`) return the
    same response shape, and ``provider_name`` is the provider that served
    the recording (older captures without one were OpenAI).
    """

    def __init__(self, calls: Sequence[Mapping[str, Any]]) -> None:
        self._calls = list(calls)
        providers = {str(call.get("provider") or "openai") for call in self._calls}
        self.provider_name = providers.pop() if len(providers) == 1 else "openai"
        self._lock = threading.Lock()
        self.served = 0
        self.mismatches: list[str] = []
        self.missing: list[str] = []

    def create(self, *, timeout: float = 0.0, **request_kwargs: Any) -> Any:
        from market_agent.langchain_runtime import LangChainResponse, LangChainUsage

        del timeout
        with self._lock:
            if self.served >= len(self._calls):
                self.missing.append(f"provider call #{self.served + 1} ({request_kwargs.get('model', '')})")
                raise RuntimeError("no recorded legacy provider response left")
            call = self._calls[self.served]
            self.served += 1
            index = self.served
        if call.get("request_sha256") and request_digest(request_kwargs) != call.get("request_sha256"):
            self.mismatches.append(f"call #{index} ({call.get('phase')}): the rerun prompt differs from the recorded one")
        if request_kwargs.get("model") and call.get("model") and request_kwargs.get("model") != call.get("model"):
            self.mismatches.append(f"call #{index}: model {request_kwargs.get('model')} != recorded {call.get('model')}")
        raw = call.get("response") if isinstance(call.get("response"), Mapping) else {}
        usage = raw.get("usage") if isinstance(raw.get("usage"), Mapping) else {}
        fields = {name: usage.get(name) for name in ("input_tokens", "output_tokens", "total_tokens")
                  if isinstance(usage.get(name), int)}
        for name in ("input_tokens_details", "output_tokens_details"):
            if isinstance(usage.get(name), Mapping):
                fields[name] = dict(usage[name])
        output = raw.get("output") if isinstance(raw.get("output"), list) else []
        return LangChainResponse(id=str(raw.get("id") or "recorded"), model=str(raw.get("model") or call.get("model") or ""),
                                 output_text=str(raw.get("output_text") or ""), usage=LangChainUsage(**fields),
                                 output=[item for item in output if isinstance(item, dict)])


def recorded_legacy_decision(shadow_rows: list[dict[str, Any]],
                             journal_entries: list[dict[str, Any]]) -> tuple[Optional[dict[str, Any]], str]:
    for row in reversed(shadow_rows):
        if isinstance(row.get("legacy"), dict):
            return row["legacy"], f"convergence row {row.get('workflow_id')}"
    for entry in reversed(journal_entries):
        payload = entry.get("payload") if isinstance(entry.get("payload"), dict) else {}
        if entry.get("kind") == "legacy_decision" and isinstance(payload.get("decision"), dict):
            return payload["decision"], f"order journal legacy_decision seq {entry.get('seq')}"
    return None, ""


def _legacy_engine(settings: Mapping[str, Any], selector: Any, client: Any) -> Any:
    from market_agent.agent_runtime import DiscretionaryLLMEngine

    engine = object.__new__(DiscretionaryLLMEngine)
    defaults = {"symbol": "BTC", "active_model": "", "passive_model": "", "default_search_mode": "off",
                "active_search_mode": "off", "passive_search_mode": "off", "active_reasoning_effort": "medium",
                "passive_reasoning_effort": "medium", "execute_now_confidence_threshold": 0.7,
                "include_chart_images": False, "include_passive_chart_images": False}
    for name, value in {**defaults, **dict(settings)}.items():
        setattr(engine, name, value)
    engine.client = client
    engine.llm_workflow = None
    engine.live_prompt_selector = selector
    engine.chart_context_builder = None
    engine.openai_max_attempts = 1
    engine.openai_retry_delay_seconds = 0.0
    engine.retry_sleep = lambda _seconds: None
    return engine


def rerun_legacy_decision(capture: Capture, *, shadow_rows: list[dict[str, Any]],
                          journal_entries: list[dict[str, Any]]) -> RerunResult:
    record = capture.legacy_request
    if record is None or not isinstance(record.get("inputs"), dict):
        return RerunResult(False, missing=["the legacy engine's recorded decision inputs (replay capture "
                                           "'legacy_request' record)"])
    from market_agent.convergence import decisions
    from market_agent.ops.structured_logging import bind_trace_id
    from market_agent.prompt_rollout import LivePromptSelector

    recorded, recorded_source = recorded_legacy_decision(shadow_rows, journal_entries)
    result = RerunResult(False, recorded=recorded, recorded_source=recorded_source)
    if recorded is None:
        result.notes.append("no recorded legacy decision (convergence row or legacy_decision) to diff against")
    release = record.get("live_prompt_release") if isinstance(record.get("live_prompt_release"), dict) else {}
    release_id, release_digest = str(release.get("release_id") or ""), str(release.get("bundle_digest") or "")
    if not release_id or not release_digest:
        result.missing.append("the live prompt release this decision ran with (legacy_request live_prompt_release)")
        return result
    try:
        selector = LivePromptSelector(release_id=release_id, strict=False)
    except Exception as exc:
        result.missing.append(f"live prompt release {release_id} is not available ({type(exc).__name__})")
        return result
    if selector.active.bundle_digest != release_digest:
        result.missing.append(f"live prompt release {release_id} with digest {release_digest[:12]}... (the committed "
                              f"release has {selector.active.bundle_digest[:12]}...)")
        return result
    if not capture.legacy_calls:
        result.missing.append("the legacy engine's recorded provider responses (legacy_model_call records)")
        return result
    client = RecordedLegacyClient(capture.legacy_calls)
    result.provider = f"recorded legacy ({len(capture.legacy_calls)} {client.provider_name} provider responses)"
    try:
        from market_agent.llm_provider import provider_for

        active_provider = provider_for("live")
    except Exception:  # noqa: BLE001 - the recorded provider still serves the rerun
        active_provider = client.provider_name
    if active_provider != client.provider_name:
        result.notes.append(f"recorded with LLM provider {client.provider_name}; the live provider is now "
                            f"{active_provider}")
    engine = _legacy_engine(record.get("engine") or {}, selector, client)
    inputs = dict(record["inputs"])
    result.ran = True
    try:
        with bind_trace_id(capture.trace_id or None):
            playbook, _mode = engine.get_playbook(**inputs)
    except Exception as exc:
        result.error = f"legacy engine raised {type(exc).__name__}: {exc}"[:500]
        playbook = None
    result.missing.extend(f"recorded response for {item}" for item in client.missing)
    result.notes.extend(client.mismatches)
    unused = len(capture.legacy_calls) - client.served
    if unused:
        result.notes.append(f"{unused} recorded legacy responses were not requested by the rerun")
    if playbook is not None:
        result.outcome = decisions.legacy_decision_from_playbook(
            playbook, symbol=str(inputs.get("active_symbol") or getattr(engine, "symbol", "") or ""))
        if recorded is not None:
            result.diff = diff_decisions(recorded, result.outcome)
    return result
