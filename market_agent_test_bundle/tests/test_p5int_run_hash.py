"""Phase 5 integration: the evaluation run hash is reproducible across runs of identical code."""

from __future__ import annotations

import json
from pathlib import Path

from market_agent.evaluation.report import canonical_observation
from market_agent.evaluation_cli import main

REPO = Path(__file__).resolve().parents[2]
SMOKE = REPO / "evals" / "fixtures" / "scripted-smoke-v2"


def _run(tmp_path: Path, name: str, capsys) -> dict:
    code = main([
        "run", "--datasets", str(SMOKE / "manifest.json"),
        "--executor-factory", "market_agent.evaluation.factories:scripted_executor",
        "--script", str(SMOKE / "scripts.json"), "--thresholds", str(SMOKE / "thresholds.json"),
        "--runs", "2", "--output-dir", str(tmp_path / name), "--trend-db", str(tmp_path / f"{name}.sqlite3"),
    ])
    output = capsys.readouterr().out
    assert code == 0, output
    return json.loads(output[output.index("{"):])


def test_two_scripted_smoke_runs_have_the_same_run_hash(tmp_path, capsys):
    first = _run(tmp_path, "one", capsys)
    second = _run(tmp_path, "two", capsys)
    assert first["allowed"] is True and second["allowed"] is True
    assert first["run_hash"] == second["run_hash"]


def test_canonical_observation_orders_parallel_outputs_and_normalises_verdict_ids():
    base = {"trace_id": "a" * 32, "result_trace_id": "a" * 32, "latency_seconds": 0.2, "action": "long",
            "node_outputs": [{"node": "technical", "parsed": True}, {"node": "event_filter", "parsed": True}],
            "route_history": ["coordinated_graph", "guardian_allow", "guardian_verdict:sv-0123456789abcdef01234567"]}
    other = {**base, "trace_id": "b" * 32, "result_trace_id": "b" * 32, "latency_seconds": 0.3,
             "node_outputs": list(reversed(base["node_outputs"])),
             "route_history": ["coordinated_graph", "guardian_allow", "guardian_verdict:sv-fedcba9876543210fedcba98"]}
    assert canonical_observation(base) == canonical_observation(other)
    assert [item["node"] for item in canonical_observation(base)["node_outputs"]] == ["event_filter", "technical"]
    # A different decision still changes the hashed content.
    assert canonical_observation(base) != canonical_observation({**base, "action": "short"})
    # Runtime values are untouched.
    assert base["route_history"][-1].startswith("guardian_verdict:sv-")


def test_pinned_fault_script_ignores_parallel_arrival_order():
    from market_agent.workflow_eval_v2_faults import FaultScriptRegistry

    for order in (("workflow.technical.v1", "workflow.event_filter.v1"),
                  ("workflow.event_filter.v1", "workflow.technical.v1")):
        registry = FaultScriptRegistry()
        registry.register("t", ("provider_timeout",))
        registry.pin("t", ("workflow.event_filter.v1",))
        taken = {schema: registry.next_fault("t", schema) for schema in order}
        assert taken == {"workflow.event_filter.v1": "provider_timeout", "workflow.technical.v1": None}
        assert registry.injected("t") == ("provider_timeout",)


def test_scripted_fault_target_is_the_first_scripted_specialist():
    from market_agent.evaluation.factories import _fault_target
    from market_agent.evaluation.scripted_provider import ScriptBook

    book = ScriptBook.from_file(SMOKE / "scripts.json")
    assert _fault_target(book, "smoke-resilience-timeout") == "workflow.event_filter.v1"
