"""Evaluation gate for fallback models, and a provider router (AGT-10).

A fallback model changes decisions, so it must pass the same gate as a
prompt (blueprint SD section 15). The rule: a model listed as a fallback for
a node may serve only when a signed, release-eligible evaluation report
exists for **(prompt digest, model ID)**. The report is the one EVAL-08
accepts (:func:`market_agent.evaluation.gates.report_refusals` returns
nothing for the prompt digest) and its body lists the model in
``evaluated_model_ids`` (covered by the report hash and HMAC). Without such
a report the fallback is disabled in strict mode; outside strict mode it is
allowed with a log line.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from market_agent.providers.base import ModelRequest, ModelResponse, ProviderAdapter, ProviderError
from market_agent.providers.policy import ModelPolicy, model_policy

_logger = logging.getLogger(__name__)
REPORT_DIR_ENV = "MARKET_AGENT_PROMPT_GATE_REPORT_DIR"
EVALUATED_MODELS_FIELD = "evaluated_model_ids"


@dataclass(frozen=True, slots=True)
class FallbackDecision:
    model_id: str
    allowed: bool
    reason: str
    report: str | None = None


def evaluated_model_ids(report: Mapping[str, Any]) -> frozenset[str]:
    value = report.get(EVALUATED_MODELS_FIELD)
    if not isinstance(value, list):
        return frozenset()
    return frozenset(item for item in value if isinstance(item, str) and item)


class FallbackGate:
    def __init__(self, report_dir: Path | str | None = None, *, environment: str | None = None,
                 strict: bool | None = None) -> None:
        from market_agent.security.environment import environment_name, is_strict

        if report_dir is None:
            from market_agent.evaluation.gates import REPOSITORY_ROOT

            configured = os.getenv("MARKET_AGENT_PROMPT_GATE_REPORT_DIR", "").strip()
            report_dir = Path(configured) if configured else REPOSITORY_ROOT / "evals" / "reports"
        self.report_dir = Path(report_dir)
        self.environment = (environment or environment_name() or "production").strip().lower()
        self.strict = is_strict() if strict is None else bool(strict)

    def check(self, prompt_digest: str, model_id: str) -> FallbackDecision:
        report = self._find(prompt_digest, model_id)
        if report is not None:
            return FallbackDecision(model_id, True, "evaluated", str(report))
        if not self.strict:
            return FallbackDecision(model_id, True, "not strict: allowed without an evaluation report")
        return FallbackDecision(model_id, False, f"no signed release-eligible report for prompt "
                                                 f"{prompt_digest[:12]} and model {model_id} in {self.report_dir}")

    def allowed(self, prompt_digest: str, model_ids: Iterable[str]) -> tuple[FallbackDecision, ...]:
        decisions = tuple(self.check(prompt_digest, model_id) for model_id in model_ids)
        for decision in decisions:
            if not decision.allowed:
                _logger.warning("fallback model %s disabled: %s", decision.model_id, decision.reason)
        return decisions

    def _find(self, prompt_digest: str, model_id: str) -> Path | None:
        from market_agent.evaluation.gates import report_refusals

        if not self.report_dir.is_dir():
            return None
        for path in sorted(self.report_dir.glob("*/report.json")):
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(report, dict) or model_id not in evaluated_model_ids(report):
                continue
            if not report_refusals(report, prompt_digest, environment=self.environment):
                return path
        return None


class ProviderRouter:
    """Pick the adapter for a model from the policy; fall back only to gated models."""

    def __init__(self, adapters: Mapping[str, ProviderAdapter], *, policy: ModelPolicy | None = None) -> None:
        self._adapters = dict(adapters)
        self._policy = policy

    @property
    def policy(self) -> ModelPolicy:
        return self._policy or model_policy()

    def adapter_for(self, model_id: str) -> ProviderAdapter:
        provider = self.policy.model(model_id).provider
        adapter = self._adapters.get(provider)
        if adapter is None:
            raise ProviderError(f"no adapter configured for provider {provider}", provider=provider, retryable=False)
        return adapter

    def complete(self, request: ModelRequest, *, fallbacks: Sequence[str] = (),
                 gate: FallbackGate | None = None, prompt_digest: str = "") -> ModelResponse:
        """Primary first; on a retryable failure, each fallback the gate allows, in order."""

        try:
            return self.adapter_for(request.model).complete(request)
        except ProviderError as error:
            if not error.retryable or not fallbacks:
                raise
            last = error
        for model_id in fallbacks:
            if gate is not None and not gate.check(prompt_digest, model_id).allowed:
                continue
            candidate = ModelRequest(model=model_id, system=request.system, user=request.user,
                                     max_output_tokens=request.max_output_tokens,
                                     temperature=request.temperature, json_schema=request.json_schema,
                                     metadata=request.metadata)
            try:
                return self.adapter_for(model_id).complete(candidate)
            except ProviderError as error:
                last = error
                if not error.retryable:
                    break
        raise last
