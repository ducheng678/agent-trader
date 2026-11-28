"""Automated red team (SEC-10, docs/security-maintenance-automation.md section 4.2).

- :mod:`.cases`: attack cases, ``security/redteam/families.yaml``, seeding
  from the ``security-redteam-v2`` dev split by case id;
- :mod:`.mutators`: mutation operators;
- :mod:`.generators`: mutated, attacker-model and spliced fresh cases;
- :mod:`.oracles`: the differential oracle;
- :mod:`.targets`: Sentinel-only and full-pipeline targets;
- :mod:`.reducer`: payload shrinking;
- :mod:`.corpus`: promotion and the frozen-set only-grows check;
- :mod:`.runner`: the PR, nightly and weekly rounds.

CLI: ``python -m market_agent.security.maintenance redteam --help``.
Attacks run in the sandbox only: no signing key, no exchange route, and
generated payloads are stored as data, never executed.
"""
