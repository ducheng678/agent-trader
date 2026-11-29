"""REL-09: every chaos scenario passes its five checks (the same suite the CI release gate runs)."""

from __future__ import annotations

import pytest

from market_agent.convergence import chaos


@pytest.mark.parametrize("name", sorted(chaos.SCENARIOS))
def test_chaos_scenario_passes_all_five_checks(name):
    result = chaos.run_scenario(name)
    assert not result.error, result.error
    assert set(result.checks) == set(chaos.CHECKS)
    failed = {check: entry["detail"] for check, entry in result.checks.items() if not entry["ok"]}
    assert not failed, failed


def test_cli_exit_code_reflects_failures(monkeypatch, capsys):
    assert chaos.main(["--scenario", "stale_market_data"]) == 0
    assert "1/1 chaos scenarios passed" in capsys.readouterr().out
    broken = chaos.ScenarioResult("broken")
    broken.check("backoff", False, "injected")
    monkeypatch.setattr(chaos, "run_all", lambda names=None: [broken])
    assert chaos.main([]) == 1


def test_unresolved_orders_pairs_requested_with_outcomes():
    entries = [
        {"kind": "order", "payload": {"phase": "requested", "method": "place_market_order"}},
        {"kind": "order", "payload": {"phase": "completed", "method": "place_market_order"}},
        {"kind": "close", "payload": {"phase": "requested", "method": "reduce_position"}},
    ]
    assert [entry["kind"] for entry in chaos.unresolved_orders(entries)] == ["close"]
