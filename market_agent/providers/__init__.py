"""Model policy and provider adapters (AGT-10).

* :mod:`market_agent.providers.policy` loads ``config/model_policy.json``.
* :mod:`market_agent.providers.base` is the adapter interface;
  :mod:`~market_agent.providers.openai_adapter` and
  :mod:`~market_agent.providers.anthropic_adapter` implement it (each SDK is
  imported lazily).
* :mod:`market_agent.providers.fallback` holds the evaluation gate for
  fallback models and a router that falls back only to gated models.
"""
