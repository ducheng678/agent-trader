"""Security agent system (blueprint workstream C, section 6).

Shared contracts live here so the security components can be built and
tested independently:

- :mod:`market_agent.security.verdicts`: the ``SecurityVerdict`` every
  security agent returns, and the fail-closed rule for missing verdicts.
- :mod:`market_agent.security.drills`: the registry of active attack drills
  that the execution gateway must refuse to act on.
"""
