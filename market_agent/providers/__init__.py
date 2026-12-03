"""Model policy and provider adapters (AGT-10).

* :mod:`market_agent.providers.policy` loads ``config/model_policy.json``.
* :mod:`market_agent.providers.base` is the adapter interface;
  :mod:`~market_agent.providers.openai_adapter` and
  :mod:`~market_agent.providers.anthropic_adapter` implement it (each SDK is
  imported lazily).
* :mod:`market_agent.providers.fallback` holds the evaluation gate for
  fallback models and a router that falls back only to gated models. With
  ``budgeted=True`` the router admits every attempt through
  :mod:`market_agent.ops.budget_ledger` and records its spend; the security
  adjudicator, the action-guardian reviewer and the evaluation judge call
  models only this way.

The decision paths choose their provider with ``LLM_PROVIDER``
(:mod:`market_agent.llm_provider`): the live engine through
:mod:`market_agent.llm_runtime_factory` (``LangChainResponsesRuntime`` or
``ClaudeMessagesRuntime``), the governed workflow through
``OpenAIModelClient`` or ``ClaudeModelClient``.
"""
