"""Regression: the technical selector must accept a valid serialized analysis.

It used to validate the json.loads() dict, which the strict contract rejects
(plain-string enums), so it always returned None and the risk gate rejected
every governed trade with technical_confirmation_missing. Found by the
Phase 2 fault-injection suite.
"""

from __future__ import annotations

from types import SimpleNamespace

from market_agent.workflow_contracts import (
    DataQuality,
    ExtensionState,
    KnowledgeStatus,
    MarketRegime,
    TechnicalAnalysis,
)
from market_agent.workflow_coordinator_services import AgentCoordinatorServices
from test_workflow_contracts import nonviable_setup, viable_setup


def _report(summary: str, status: str = "completed"):
    return SimpleNamespace(status=SimpleNamespace(value=status), summary=summary)


def test_technical_selector_round_trips_a_valid_analysis():
    analysis = TechnicalAnalysis(
        knowledge_status=KnowledgeStatus.KNOWN,
        uncertainty_reason=None,
        current_price=100.0,
        market_regime=MarketRegime.UPTREND,
        extension_state=ExtensionState.BALANCED,
        long_setup=viable_setup(),
        short_setup=nonviable_setup(),
        data_quality=DataQuality.GOOD,
    )
    selected = AgentCoordinatorServices.technical((_report(analysis.model_dump_json()),))
    assert selected == analysis
    assert selected.long_setup.viable is True


def test_technical_selector_skips_incomplete_and_unrelated_reports():
    assert AgentCoordinatorServices.technical((_report("{}"), _report("not json"))) is None
    assert AgentCoordinatorServices.technical((_report('{"market_regime": 1}', status="failed"),)) is None
