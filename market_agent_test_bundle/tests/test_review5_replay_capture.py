"""Review 5 (OBS-06): governed and legacy decisions are captured and re-run with their recorded prompts."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from market_agent.convergence.governed import GovernedDecisionEngine
from market_agent.convergence.runner import HarnessRun
from market_agent.ops.replay import capture as replay_capture
from market_agent.ops.replay import rerun as replay_rerun
from market_agent.ops.replay.sources import _read_shadow
from market_agent.workflow_contracts import Action, KnowledgeStatus, TerminalMode, WorkflowResult

PIN = "a" * 64


def _no_trade(request):
    return WorkflowResult(knowledge_status=KnowledgeStatus.INSUFFICIENT, uncertainty_reason="no evidence",
                          workflow_id=request.workflow_id, trace_id=request.trace_id,
                          terminal_mode=TerminalMode.NO_TRADE, final_action=Action.NO_TRADE)


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_governed_engine_captures_the_request_and_its_prompt_pin(tmp_path, monkeypatch):
    path = tmp_path / "capture.jsonl"
    monkeypatch.setenv("DECISION_REPLAY_CAPTURE_PATH", str(path))

    def runner(request):
        return HarnessRun(result=_no_trade(request), usage=None, prompt_release_digest=PIN, harness_state="succeeded")

    engine = GovernedDecisionEngine(SimpleNamespace(), runner, canary_fraction=0.1)
    fresh = {"execution_symbol": "BTC", "display_name": "BTC", "current_price": 100.0,
             "observed_at": datetime.now(timezone.utc).isoformat()}
    engine.get_playbook("q", [], "active_periodic_refresh", None, [], fresh, "BTC")
    records = _records(path)
    kinds = [record["kind"] for record in records]
    assert kinds == ["request", "prompt_release"]
    assert records[0]["source"] == "governed" and records[0]["request"]["workflow_id"].startswith("governed-")
    assert records[1]["prompt_release_digest"] == PIN
    capture = replay_capture.load_capture(records[0]["trace_id"], path)
    assert capture.prompt_release_digest(records[0]["workflow_id"]) == PIN


def test_rerun_refuses_without_the_recorded_prompt_bundle(tmp_path):
    from market_agent.evaluation import faults

    case = faults.FAULT_FIXTURE[0]
    request = faults.workflow_request(case, salt="review5")
    path = tmp_path / "capture.jsonl"
    start = faults._epoch(case["task_input"]["as_of"]) + 60.0
    replay_capture.record_request(request, as_of_epoch=start, path=path)
    client = replay_capture.RecordingModelClient(faults.default_model_client(), path)
    manager, digest = replay_rerun.prompt_manager_for_release("default-v1")
    assert manager is not None and len(digest) == 64
    faults.run_workflow(request, model_client=client, plan=None, start_epoch=start, prompt_release_manager=manager)

    # No digest recorded: refused, never run with the current prompts.
    result = replay_rerun.rerun_decision(replay_capture.load_capture(request.trace_id, path),
                                         shadow_rows=[], journal_entries=[])
    assert result.ran is False and "prompt release digest" in result.missing[0]
    # The fault suite's placeholder digest names no bundle: refused.
    replay_capture.record_prompt_release(request, faults.PLACEHOLDER_PROMPT_DIGEST, path=path)
    result = replay_rerun.rerun_decision(replay_capture.load_capture(request.trace_id, path),
                                         shadow_rows=[], journal_entries=[])
    assert result.ran is False and "prompt bundle" in result.missing[0]
    # The recorded pin of a committed release: the rerun uses exactly that bundle.
    replay_capture.record_prompt_release(request, digest, path=path)
    result = replay_rerun.rerun_decision(replay_capture.load_capture(request.trace_id, path),
                                         shadow_rows=[], journal_entries=[])
    assert result.ran is True and not result.missing
    assert any("release default-v1" in note for note in result.notes)
    assert result.outcome["action"] == "long"


def test_recorded_provider_uses_the_recorded_model_ids_on_a_tier_change():
    from market_agent.workflow_agent_contracts import ModelTier

    responses = [
        {"schema_id": "a", "content": "{}", "usage": {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0,
                                                       "model_tier": "luna", "model_id": "claude-haiku-x"}},
        {"schema_id": "b", "content": "{}", "usage": {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.0,
                                                       "model_tier": "terra", "model_id": "claude-sonnet-x"}},
    ]
    provider = replay_capture.RecordedModelProvider(responses)
    served = provider.invoke(SimpleNamespace(output_schema_id="a", attempt=1, model_tier=ModelTier.TERRA))
    assert served.usage.model_id == "claude-sonnet-x" and served.usage.pricing_model_id is None
    assert "gpt-5.6" not in " ".join(provider.tier_changes)


def test_shadow_store_is_read_without_writing(tmp_path):
    from market_agent.convergence.store import ComparisonStore
    from market_agent.ops.replay.sources import Gathered

    path = tmp_path / "shadow.sqlite3"
    store = ComparisonStore(path)
    store.record(workflow_id="wf", trace_id="t" * 32, reason="r", symbol="BTC", decision_source="shadow",
                 governed_status="completed", legacy={"action": "long"}, governed={"action": "no_trade"},
                 comparison={}, legacy_latency_ms=1.0, governed_latency_ms=1.0, legacy_cost_usd=0.0,
                 governed_cost_usd=0.0, mark_at_decision=1.0, created_at=1.0)
    store.close()
    path.chmod(0o444)
    try:
        gathered = Gathered(trace_id="t" * 32)
        assert _read_shadow(gathered, path) == 1
        assert gathered.shadow_rows[0]["governed"] == {"action": "no_trade"}
    finally:
        path.chmod(0o644)
    # A path that does not exist is not created (read-only open fails instead).
    missing = tmp_path / "missing.sqlite3"
    try:
        _read_shadow(Gathered(trace_id="x"), missing)
    except sqlite3.OperationalError:
        pass
    assert not missing.exists()


# --------------------------------------------------------------------------- legacy engine


def _playbook_payload() -> dict:
    return {"trigger_event_relevance": "not_applicable", "trigger_confidence": None,
            "playbook": {"entry_plan": {"execute_now": False, "action_decision": {
                "action": "no_trade", "entry_price": 0.0, "stop_loss_price": 0.0}, "scenario": None}}}


class _Responses:
    def __init__(self, text: str) -> None:
        self.text = text

    def create(self, **kwargs):
        return SimpleNamespace(id="resp-1", model=kwargs.get("model", "gpt-5.4-mini"), output_text=self.text,
                               usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15,
                                                     input_tokens_details={"cached_tokens": 0},
                                                     output_tokens_details={"reasoning_tokens": 1}),
                               output=[])


def _legacy_engine(text: str):
    from market_agent.agent_runtime import DiscretionaryLLMEngine
    from market_agent.prompt_rollout import LivePromptSelector

    engine = object.__new__(DiscretionaryLLMEngine)
    engine.client = SimpleNamespace(responses=_Responses(text))
    engine.llm_workflow = None
    engine.live_prompt_selector = LivePromptSelector(strict=False)
    for name, value in {"active_model": "gpt-5.4-mini", "passive_model": "gpt-5.4-mini", "symbol": "BTC",
                        "default_search_mode": "off", "active_search_mode": "off", "passive_search_mode": "off",
                        "active_reasoning_effort": "high", "passive_reasoning_effort": "medium",
                        "execute_now_confidence_threshold": 0.7, "include_chart_images": False,
                        "chart_context_builder": None}.items():
        setattr(engine, name, value)
    return engine


CONTEXT = {"trade_symbol_key": "BTC_USDC", "display_name": "BTC-USDC", "execution_symbol": "BTC",
           "tradable_on_hyperliquid": True, "current_price": 100000.0,
           "symbol_position": {"symbol": "BTC", "side": "flat", "max_leverage": 40},
           "market_spec": {"symbol": "BTC", "max_leverage": 40}}


def _run_legacy(tmp_path, monkeypatch, trace: str):
    from market_agent.ops.structured_logging import bind_trace_id

    path = tmp_path / "capture.jsonl"
    monkeypatch.setenv("DECISION_REPLAY_CAPTURE_PATH", str(path))
    engine = _legacy_engine(json.dumps(_playbook_payload()))
    with bind_trace_id(trace):
        playbook, _mode = engine.get_playbook(user_query="test query", event_tape=[], recent_events=[],
                                              trigger_reason="startup", trigger_event=None,
                                              has_live_position=False, trade_symbol_context=CONTEXT,
                                              active_symbol="BTC")
    monkeypatch.delenv("DECISION_REPLAY_CAPTURE_PATH")
    return path, playbook


def test_legacy_engine_captures_inputs_and_model_calls(tmp_path, monkeypatch):
    trace = "c" * 32
    path, _playbook = _run_legacy(tmp_path, monkeypatch, trace)
    capture = replay_capture.load_capture(trace, path)
    assert capture.legacy_request is not None and capture.request is None
    assert capture.legacy_request["inputs"]["trigger_reason"] == "startup"
    assert "self" not in capture.legacy_request["inputs"]
    assert capture.legacy_request["live_prompt_release"]["release_id"]
    assert capture.legacy_request["engine"]["active_model"] == "gpt-5.4-mini"
    assert len(capture.legacy_calls) >= 1
    call = capture.legacy_calls[-1]
    assert call["model"] == "gpt-5.4-mini" and len(call["request_sha256"]) == 64
    assert json.loads(call["response"]["output_text"])["playbook"]["entry_plan"]["execute_now"] is False


def test_legacy_decision_reruns_from_its_recording(tmp_path, monkeypatch):
    from market_agent.convergence import decisions

    trace = "d" * 32
    path, playbook = _run_legacy(tmp_path, monkeypatch, trace)
    recorded = decisions.legacy_decision_from_playbook(playbook, symbol="BTC")
    journal = [{"kind": "legacy_decision", "seq": 1, "payload": {"decision": recorded}}]
    capture = replay_capture.load_capture(trace, path)
    result = replay_rerun.rerun_decision(capture, shadow_rows=[], journal_entries=journal)
    assert result.ran is True, result.as_dict()
    assert result.provider.startswith("recorded legacy") and not result.missing
    assert result.diff == [] and result.matches is True
    assert not any("differs" in note for note in result.notes)

    # A recording whose live prompt release digest is not the committed one is refused.
    lines = path.read_text(encoding="utf-8").splitlines()
    tampered = tmp_path / "tampered.jsonl"
    rewritten = []
    for line in lines:
        record = json.loads(line)
        if record.get("kind") == "legacy_request":
            record["live_prompt_release"]["bundle_digest"] = "f" * 64
        rewritten.append(json.dumps(record))
    tampered.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    refused = replay_rerun.rerun_decision(replay_capture.load_capture(trace, tampered),
                                          shadow_rows=[], journal_entries=journal)
    assert refused.ran is False and "live prompt release" in refused.missing[0]
