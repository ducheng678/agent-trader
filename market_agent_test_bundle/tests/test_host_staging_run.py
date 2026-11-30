"""Phase 4 exit criterion: the governed workflow completes a run using only repo code.

Runs ``deployment.host.staging_run`` offline: the reference host bindings, the
governed HTTP API and task queue, the real Harness kernel with the LangGraph
execution backend and signed receipts, and the production coordinated
workflow with the scripted model provider.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import market_agent.workflow_execution_backend as execution_backend
from deployment.host.staging_run import STAGING_DIR, default_payload, run_staging


@pytest.fixture(autouse=True)
def _restore_trust_roots(monkeypatch):
    # The run installs its ephemeral staging key; keep it out of other tests.
    monkeypatch.setattr(execution_backend, "_PINNED_PUBLIC_KEYS", execution_backend._PINNED_PUBLIC_KEYS)
    monkeypatch.setattr(
        execution_backend, "_EXPECTED_TRUST_CONFIG_DIGEST", execution_backend._EXPECTED_TRUST_CONFIG_DIGEST
    )


def _environ() -> dict[str, str]:
    # A strict environment: the ephemeral key must be trusted through the
    # trusted-keys file, never self-trusted.
    return {"MARKET_AGENT_ENVIRONMENT": "staging"}


def test_passive_event_run_reaches_succeeded_with_a_signed_playbook(tmp_path: Path) -> None:
    summary = run_staging(
        mode="passive_event",
        script=STAGING_DIR / "passive_event_playbook.json",
        workdir=tmp_path,
        environ=_environ(),
    )

    assert summary["state"] == "succeeded"
    assert summary["dispatcher_status"] == "succeeded"
    assert summary["terminal_mode"] == "playbook"
    assert summary["final_action"] == "long"
    assert summary["playbook"]["entry_price"] == 100000.0
    assert summary["playbook"]["stop_price"] == 98000.0
    assert summary["completion_candidate_rejection"] is None
    assert summary["terminal_receipt_verified"] is True
    assert summary["transition_reasons"][-2:] == ["confidence_sufficient", "completed"]


def test_passive_event_no_trade_decision_fails_closed_to_degraded(tmp_path: Path) -> None:
    summary = run_staging(
        mode="passive_event",
        script=STAGING_DIR / "passive_event_no_trade.json",
        workdir=tmp_path,
        environ=_environ(),
    )

    assert summary["state"] == "degraded"
    assert summary["completion_candidate_rejection"] == "not_a_playbook"
    assert "confidence_fail_closed" in summary["transition_reasons"]
    assert summary["transition_reasons"][-1] == "safe_no_trade_due_to_degradation"
    assert summary["terminal_receipt_verified"] is None


def test_playbook_citing_market_snapshot_records_succeeds(tmp_path: Path) -> None:
    # The staging playbook script cites the AGT-02 snapshot provenance record
    # (``trade-symbol-context-sources``); the completion factory accepts it.
    script = STAGING_DIR / "passive_event_playbook.json"
    assert "trade-symbol-context-sources" in script.read_text(encoding="utf-8")
    summary = run_staging(mode="passive_event", script=script, workdir=tmp_path, environ=_environ())
    assert summary["state"] == "succeeded"
    assert summary["completion_candidate_rejection"] is None


def test_conflicted_market_snapshot_cannot_support_a_playbook(tmp_path: Path) -> None:
    payload = default_payload("passive_event")
    payload["trade_symbol_context"] = {**payload["trade_symbol_context"], "mid_price": 101000.0}
    summary = run_staging(
        mode="passive_event",
        script=STAGING_DIR / "passive_event_playbook.json",
        payload=payload,
        workdir=tmp_path,
        environ=_environ(),
    )
    assert summary["state"] == "degraded"
    assert summary["final_action"] != "long"
    assert summary["terminal_receipt_verified"] is None
