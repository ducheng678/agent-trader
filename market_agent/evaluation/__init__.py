"""Phase 2 evaluation system: executors, scoring, reports and gates.

* :mod:`market_agent.evaluation.factories` - ``production_executor`` and
  ``scripted_executor`` for ``evaluation_cli run --executor-factory``.
* :mod:`market_agent.evaluation.scripted_provider` - deterministic model
  provider (responses keyed by case and agent node).
* :mod:`market_agent.evaluation.scoring` - structured checks, state checks,
  ``ClaimSupportChecker`` and metric aggregation.
* :mod:`market_agent.evaluation.report` - report bundle, baselines, trend.
* :mod:`market_agent.evaluation.gates` - hard/quality gates and the prompt
  activation ``release_gate``.

Submodules are imported lazily so importing the package has no side effects.
"""
