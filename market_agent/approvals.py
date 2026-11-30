"""Human approval for exceptional governed-workflow actions (blueprint AGT-04, 6.5).

A risk-accepted intent that needs a person (``requires_escalation`` from the
risk gate: conflicts, near ties, confidence 0.60-0.80; or an exceptional
action detected here) does not become a playbook. The workflow ends in the
terminal-safe ``needs_approval`` outcome (no trade) and this module:

1. writes a durable approval request (SQLite or Postgres) with the intent, a
   deterministic evidence summary for the approver and an expiry (default 10
   minutes, ``WORKFLOW_APPROVAL_TTL_SECONDS``);
2. sends a notification through a pluggable notifier (log by default; an
   HMAC-signed webhook; Telegram and Slack adapter stubs);
3. lets a person approve or reject it (backend API
   ``POST /v1/approvals/{id}:approve|reject`` with the admin scope and a
   single-use admin nonce, or ``python -m market_agent.approvals``).

An approval never executes anything by itself. ``approve`` re-verifies the
stored intent against a fresh, **server-side** market price (the configured
``price_source``, normally the Hyperliquid market snapshot wired by the
backend container; a price typed by the approver is ignored in strict mode
and used only in development/test when no source is configured; with no
price the approval is refused) and re-runs the deterministic checks on it:
price tolerance and stop side, the risk gate (``workflow_risk_gate``) with
fresh freshness / snapshot status / trigger eligibility, and the Action
Guardian. Any failure rejects or cancels the request with the reason. A
passing approval is recorded as an **approved intent** with a short expiry
(``WORKFLOW_APPROVAL_INTENT_TTL_SECONDS``, default 60 seconds; a live-engine
intent gets the longest live model call plus a margin,
:func:`live_engine_approved_intent_ttl`, because the live loop polls
approvals only between model calls) that the
governed executor consumes once (:meth:`ApprovalGateway.consume_approved_intent`)
and executes through its own gateway (Harness receipt checks, pre-trade risk
guard, order journal). There is deliberately no callback that hands an
approved intent straight to an executor. A timeout cancels: an expired
request can never be approved, and nothing executes unless a person acts in
time. Every decision is written to the order journal (kind
``approval_decision``) with the approver, the admin nonce id and the prices
used.

The unused model-backed escalation agent was removed rather than wired here:
its output contract (approve / revise / reject) would let a model pre-decide
an exceptional action, and the approver needs facts, not a persuasive model
narrative. :func:`summarize_for_approver` builds the summary from typed
reports, risk reason codes and the detected exceptions.

The live single-prompt engine's default path uses the same store, notifier,
:func:`detect_exceptional_actions`, :meth:`ApprovalGateway.approve` and
:meth:`ApprovalGateway.consume_approved_intent`
(``market_agent.execution_loop.exceptional_actions``). Its requests carry
:data:`LIVE_ENGINE_REASON` and a ``live-engine:`` workflow ID; having no
specialist reports, they are re-checked on the hard risk constraints with the
fresh price (:meth:`ApprovalGateway._recheck_live_engine_intent`). Governed
requests are re-checked exactly as before. A live-engine request also stores
the requested size, notional and leverage (``requested_sizing``, shown in the
summary); the live loop may execute at most that (:func:`sizing_refusal`).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from hashlib import sha256
import hmac
import json
import logging
import math
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence
import urllib.request

from market_agent.security.environment import is_strict, live_trading_enabled
from market_agent.workflow_contracts import (
    Action,
    AgentReport,
    DecisionDraft,
    KnowledgeStatus,
    ReportStatus,
    RiskAssessment,
    TerminalMode,
    WorkflowRequest,
    WorkflowResult,
)
from market_agent.workflow_state_machine import APPROVAL_PENDING, approval_transition_allowed

_logger = logging.getLogger("market_agent.approvals")

DEFAULT_TTL_SECONDS = 600.0
DEFAULT_PRICE_TOLERANCE_FRACTION = 0.005
DEFAULT_PRICE_MAX_AGE_SECONDS = 60.0
DEFAULT_APPROVED_INTENT_TTL_SECONDS = 60.0
# Review 7 L4: the live loop polls approvals only between model calls, which
# can block it for timeout x attempts (180 s x 3 by default). A live-engine
# approved intent stays executable that long (plus a margin), capped at 900 s;
# the loop re-checks the fresh price and the unchanged position before it
# consumes it, so a longer window never executes a stale intent.
DEFAULT_LIVE_ENGINE_APPROVED_INTENT_TTL_SECONDS = 600.0
LIVE_ENGINE_APPROVED_INTENT_MARGIN_SECONDS = 60.0
DEFAULT_MAX_PLANNED_LOSS_USD = 100.0


class ApprovalError(RuntimeError):
    """An approval action was refused; ``code`` is stable and safe to show."""

    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(message or code)
        self.code = code


class ApprovalNotFound(ApprovalError):
    def __init__(self) -> None:
        super().__init__("approval_not_found", "approval request was not found")


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat().replace("+00:00", "Z")


def _env_float(source: Mapping[str, str], name: str, default: float, *, positive: bool = True) -> float:
    raw = str(source.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number") from error
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be a positive finite number")
    return value


# Sentinel: resolve the value from the process environment when it is used.
class _FromEnvironment:
    def __repr__(self) -> str:
        return "FROM_ENVIRONMENT"


FROM_ENVIRONMENT: Any = _FromEnvironment()


def _symbol_keys(raw: object) -> frozenset[str]:
    """Comparable spellings of one symbol: execution symbol, asset name and candidate key."""

    from market_agent.symbols import canonicalize_execution_symbol, normalize_candidate_key, split_execution_symbol

    text = str(raw or "").strip()
    if not text:
        return frozenset()
    canonical = canonicalize_execution_symbol(text).upper()
    _, asset = split_execution_symbol(text)
    keys = {canonical, asset.upper(), normalize_candidate_key(text)}
    for suffix in ("-USDC", "-USD", "_USDC", "_USD", "/USDC", "/USD"):
        if asset.upper().endswith(suffix):
            keys.add(asset.upper()[: -len(suffix)])
    return frozenset(key for key in keys if key)


def configured_tradeable_symbols(environ: Mapping[str, str] | None = None) -> frozenset[str]:
    """The symbols this deployment is configured to trade (normalized keys).

    ``WORKFLOW_APPROVAL_KNOWN_SYMBOLS`` when set; otherwise the runtime's
    ``TRADE_SYMBOL`` mapping (legacy ``TRADE_SYMBOLS``) plus the risk guard's
    symbol allowlist (``RiskLimits.from_env``, policy-resolved). Empty when nothing is configured or the
    configuration does not parse.
    """

    from market_agent.symbols import parse_trade_symbol_context

    source = os.environ if environ is None else environ
    explicit = str(source.get("WORKFLOW_APPROVAL_KNOWN_SYMBOLS", "") or "").strip()
    keys: set[str] = set()
    if explicit:
        for item in explicit.split(","):
            keys |= _symbol_keys(item)
        return frozenset(keys)
    configured = str(source.get("TRADE_SYMBOL", "") or source.get("TRADE_SYMBOLS", "") or "").strip()
    if configured:
        try:
            context = parse_trade_symbol_context(configured)
        except ValueError:
            context = {}
        for key in ("trade_symbol_key", "display_name", "configured_execution_symbol"):
            keys |= _symbol_keys(context.get(key, ""))
    limits = _risk_limits_from_environment(source)
    for item in getattr(limits, "symbol_allowlist", ()) or ():
        keys |= _symbol_keys(item)
    return frozenset(keys)


def _known_symbols_from_environment(environ: Mapping[str, str] | None = None) -> frozenset[str] | None:
    """Known set for the new-symbol check.

    With nothing configured: in a process that can trade (strict mode with
    ``ENABLE_LIVE_TRADING=true``) the set is empty, so every symbol is new
    and needs approval (fail closed). A strict process that cannot place
    orders (the backend API, offline evaluation) logs the gap and leaves the
    check off; any intent it records still meets this check again in the
    trading process, whose ``TRADE_SYMBOL`` is mandatory.
    """

    known = configured_tradeable_symbols(environ)
    if known:
        return known
    if _trading_process(environ):
        return frozenset()
    if is_strict(environ):
        _logger.warning("no tradeable symbols are configured (TRADE_SYMBOL); the approval new-symbol check is off "
                        "in this non-trading process")
    return None


def _trading_process(environ: Mapping[str, str] | None = None) -> bool:
    return is_strict(environ) and live_trading_enabled(environ)


def _risk_limits_from_environment(environ: Mapping[str, str] | None = None) -> Any:
    """``RiskLimits.from_env`` (read only), or ``None`` when the policy cannot be loaded."""

    try:
        from market_agent.execution.risk_guard import RiskLimits

        return RiskLimits.from_env(environ)
    except Exception:
        _logger.error("risk limits are unavailable for the approval envelope check", exc_info=True)
        return None


def live_engine_approved_intent_ttl(environ: Mapping[str, str] | None = None) -> float:
    """The longest the live loop can be inside a model call, plus a margin, at least the governed TTL (<= 900 s)."""

    source = os.environ if environ is None else environ
    shared = _env_float(source, "OPENAI_REQUEST_TIMEOUT_SECONDS", 180.0)
    active = _env_float(source, "OPENAI_ACTIVE_REQUEST_TIMEOUT_SECONDS", shared)
    passive = _env_float(source, "OPENAI_PASSIVE_REQUEST_TIMEOUT_SECONDS", min(shared, 60.0))
    try:
        attempts = max(1, int(str(source.get("OPENAI_MAX_ATTEMPTS", "3") or "3").strip()))
    except ValueError:
        attempts = 3
    governed = _env_float(source, "WORKFLOW_APPROVAL_INTENT_TTL_SECONDS", DEFAULT_APPROVED_INTENT_TTL_SECONDS)
    window = max(active, passive) * attempts + LIVE_ENGINE_APPROVED_INTENT_MARGIN_SECONDS
    return float(min(900.0, max(governed, window)))


@dataclass(frozen=True, slots=True)
class ApprovalPolicy:
    ttl_seconds: float = DEFAULT_TTL_SECONDS
    price_tolerance_fraction: float = DEFAULT_PRICE_TOLERANCE_FRACTION
    price_max_age_seconds: float = DEFAULT_PRICE_MAX_AGE_SECONDS
    # How long an approved intent may wait for the governed executor.
    approved_intent_ttl_seconds: float = DEFAULT_APPROVED_INTENT_TTL_SECONDS
    # How long a live-engine approved intent may wait for the live loop (L4).
    live_engine_approved_intent_ttl_seconds: float = DEFAULT_LIVE_ENGINE_APPROVED_INTENT_TTL_SECONDS
    # Symbols inside the approved envelope; a trade on any other symbol is an
    # exceptional "new symbol" action. ``FROM_ENVIRONMENT`` (the default)
    # resolves the configured tradeable symbols when checked; an empty set
    # (a live trading process with nothing configured) makes every symbol new, ``None``
    # disables the check (development/test only; the request context can
    # still flag ``symbol_is_new``).
    known_symbols: Any = FROM_ENVIRONMENT
    # ``execution.risk_guard.RiskLimits`` for the above-envelope check;
    # ``FROM_ENVIRONMENT`` loads ``RiskLimits.from_env()`` when checked.
    risk_limits: Any = FROM_ENVIRONMENT
    # Planned-loss fallback (``MAX_PLANNED_LOSS_USD``) when equity is unknown.
    max_planned_loss_usd: float = DEFAULT_MAX_PLANNED_LOSS_USD

    def __post_init__(self) -> None:
        if not (math.isfinite(self.ttl_seconds) and 0 < self.ttl_seconds <= 86400):
            raise ValueError("approval TTL must be between 0 and 86400 seconds")
        if not (math.isfinite(self.price_tolerance_fraction) and 0 <= self.price_tolerance_fraction < 1):
            raise ValueError("approval price tolerance must be a fraction in [0, 1)")
        if not (math.isfinite(self.price_max_age_seconds) and self.price_max_age_seconds > 0):
            raise ValueError("approval price age must be positive")
        if not (math.isfinite(self.approved_intent_ttl_seconds) and 0 < self.approved_intent_ttl_seconds <= 900):
            raise ValueError("approved intent TTL must be between 0 and 900 seconds")
        if not (math.isfinite(self.live_engine_approved_intent_ttl_seconds)
                and 0 < self.live_engine_approved_intent_ttl_seconds <= 900):
            raise ValueError("live-engine approved intent TTL must be between 0 and 900 seconds")
        if not (math.isfinite(self.max_planned_loss_usd) and self.max_planned_loss_usd >= 0):
            raise ValueError("max planned loss must be a non-negative number")
        if isinstance(self.known_symbols, (set, frozenset, list, tuple)):
            keys: set[str] = set()
            for item in self.known_symbols:
                keys |= _symbol_keys(item)
            object.__setattr__(self, "known_symbols", frozenset(keys))

    def resolved_known_symbols(self) -> frozenset[str] | None:
        if self.known_symbols is FROM_ENVIRONMENT:
            return _known_symbols_from_environment()
        return self.known_symbols  # type: ignore[no-any-return]

    def resolved_risk_limits(self) -> Any:
        if self.risk_limits is FROM_ENVIRONMENT:
            return _risk_limits_from_environment()
        return self.risk_limits

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> ApprovalPolicy:
        source = os.environ if environ is None else environ
        return cls(
            ttl_seconds=_env_float(source, "WORKFLOW_APPROVAL_TTL_SECONDS", DEFAULT_TTL_SECONDS),
            price_tolerance_fraction=_env_float(
                source, "WORKFLOW_APPROVAL_PRICE_TOLERANCE_FRACTION", DEFAULT_PRICE_TOLERANCE_FRACTION, positive=False,
            ),
            price_max_age_seconds=_env_float(
                source, "WORKFLOW_APPROVAL_PRICE_MAX_AGE_SECONDS", DEFAULT_PRICE_MAX_AGE_SECONDS,
            ),
            approved_intent_ttl_seconds=_env_float(
                source, "WORKFLOW_APPROVAL_INTENT_TTL_SECONDS", DEFAULT_APPROVED_INTENT_TTL_SECONDS,
            ),
            live_engine_approved_intent_ttl_seconds=live_engine_approved_intent_ttl(source),
            # Resolved per check so a configuration change is seen; an explicit
            # mapping is resolved now (it is not the process environment).
            known_symbols=FROM_ENVIRONMENT if environ is None else _known_symbols_from_environment(source),
            risk_limits=FROM_ENVIRONMENT if environ is None else _risk_limits_from_environment(source),
            max_planned_loss_usd=_env_float(
                source, "MAX_PLANNED_LOSS_USD", DEFAULT_MAX_PLANNED_LOSS_USD, positive=False,
            ),
        )


# ---------------------------------------------------------------------------
# Exceptional actions (blueprint 6.5) the governed path can detect.
# ---------------------------------------------------------------------------

def request_symbol(request: WorkflowRequest) -> str:
    context = dict(request.trade_symbol_context or {})
    return str(request.active_symbol or context.get("execution_symbol", "") or context.get("symbol", "") or "").strip()


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


@dataclass(frozen=True, slots=True)
class EnvelopeSize:
    """Deterministic size of an intent against the risk envelope (USD notionals)."""

    requested_notional_usd: float | None
    envelope_notional_usd: float | None
    source: str

    @property
    def above(self) -> bool:
        return (self.requested_notional_usd is not None and self.envelope_notional_usd is not None
                and self.requested_notional_usd > self.envelope_notional_usd)


def envelope_size(request: WorkflowRequest, decision: DecisionDraft,
                  policy: ApprovalPolicy | None = None) -> EnvelopeSize:
    """Requested vs envelope notional for ``decision``, computed in code.

    Values the request context already reports (``requested_notional_usd``
    and ``envelope_notional_usd``, both present) win. Otherwise the requested
    notional is the stop-derived size of the executor's local sizing: the
    planned-loss budget (equity x ``RiskLimits.max_planned_loss_ratio``, else
    ``MAX_PLANNED_LOSS_USD``) divided by the entry-to-stop distance. The
    envelope is the tightest enabled cap of ``RiskLimits`` (order cap;
    position cap and equity-ratio cap, both less the open same-side
    notional). A cap of 0 is disabled; with no enabled cap the envelope is
    unknown and the pre-trade risk guard remains the bound.
    """

    policy = policy or ApprovalPolicy()
    context = dict(request.trade_symbol_context or {})
    requested, envelope = _number(context.get("requested_notional_usd")), _number(context.get("envelope_notional_usd"))
    if requested is not None and envelope is not None:
        return EnvelopeSize(requested, envelope, "request_context")
    entry, stop = decision.entry_price, decision.stop_price
    if entry is None or stop is None or entry <= 0 or entry == stop:
        return EnvelopeSize(None, None, "intent_has_no_levels")
    limits = policy.resolved_risk_limits()
    if limits is None:
        return EnvelopeSize(None, None, "risk_limits_unavailable")
    raw_position = context.get("symbol_position")
    position = dict(raw_position) if isinstance(raw_position, Mapping) else {}
    equity = _number(context.get("account_equity_usd"))
    if equity is None:
        equity = _number(position.get("account_equity_usd"))
    equity = equity if equity is not None and equity > 0 else None
    loss_ratio = float(getattr(limits, "max_planned_loss_ratio", 0.0) or 0.0)
    budget = equity * loss_ratio if equity is not None and loss_ratio > 0 else policy.max_planned_loss_usd
    stop_fraction = abs(entry - stop) / entry
    requested_usd = budget / stop_fraction if budget > 0 else 0.0
    side = str(position.get("side", "") or "").strip().lower()
    held = abs(_number(position.get("notional_usd")) or 0.0) if side == decision.action.value else 0.0
    caps: list[float] = []
    order_cap = float(getattr(limits, "max_order_notional_usd", 0.0) or 0.0)
    if order_cap > 0:
        caps.append(order_cap)
    position_cap = float(getattr(limits, "max_position_notional_usd", 0.0) or 0.0)
    if position_cap > 0:
        caps.append(max(0.0, position_cap - held))
    ratio = float(getattr(limits, "max_position_notional_to_equity", 0.0) or 0.0)
    if ratio > 0 and equity is not None:
        caps.append(max(0.0, equity * ratio - held))
    return EnvelopeSize(round(requested_usd, 6), round(min(caps), 6) if caps else None, "risk_limits")


def detect_exceptional_actions(
    request: WorkflowRequest, decision: DecisionDraft, policy: ApprovalPolicy | None = None,
) -> tuple[str, ...]:
    """Reason codes for exceptional writes in ``decision``; empty for a bounded write.

    * ``reversal_of_open_position``: the intent opposes the open position. The
      Action Guardian vetoes reversals by default (a stricter control); this
      code routes one to approval only where the Guardian policy allows it.
    * ``new_symbol``: the symbol is outside the known (configured tradeable)
      symbols, or the context flags ``symbol_is_new``. In a live trading process an
      unknown configuration makes every symbol new (fail closed).
    * ``above_envelope_size``: the requested notional exceeds the envelope
      notional (:func:`envelope_size`). ``envelope_limits_unavailable``
      (live trading process only): the risk limits could not be loaded, so the size
      could not be bounded.

    A trade on a single low-trust source never reaches this point: the
    trigger check in the risk node refuses an uncorroborated low-trust
    trigger outright, which is stricter than waiting for approval.
    """

    if decision.action not in (Action.LONG, Action.SHORT):
        return ()
    policy = policy or ApprovalPolicy()
    context = dict(request.trade_symbol_context or {})
    codes: list[str] = []
    position = context.get("symbol_position")
    side = str(position.get("side", "") or "").strip().lower() if isinstance(position, Mapping) else ""
    if side in ("long", "short") and side != decision.action.value:
        codes.append("reversal_of_open_position")
    known = policy.resolved_known_symbols()
    if context.get("symbol_is_new") is True or (
        known is not None and not (_symbol_keys(request_symbol(request)) & known)
    ):
        codes.append("new_symbol")
    size = envelope_size(request, decision, policy)
    if size.above:
        codes.append("above_envelope_size")
    elif size.source == "risk_limits_unavailable" and _trading_process():
        codes.append("envelope_limits_unavailable")
    return tuple(codes)


# ---------------------------------------------------------------------------
# Shared helpers for the live single-prompt engine (AGT-04 on the default path).
# The governed path above is unchanged; the live execution loop
# (``market_agent.execution_loop.exceptional_actions``) builds a request and a
# decision draft from its own decision and reuses detect_exceptional_actions,
# the store, the notifier, approve() and consume_approved_intent().
# ---------------------------------------------------------------------------

# Workflow-ID prefix of approval requests written for live-engine decisions
# (``market_agent.convergence.intent.legacy_trade_intent``).
LIVE_ENGINE_WORKFLOW_PREFIX = "live-engine:"
LOW_TRUST_TRIGGER_CODE = "single_low_trust_source_trigger"
# Reason every live-engine approval request carries (never produced by the governed path).
LIVE_ENGINE_REASON = "live_engine_intent"


def is_live_engine_request(request: WorkflowRequest) -> bool:
    return str(request.workflow_id).startswith(LIVE_ENGINE_WORKFLOW_PREFIX)


def single_low_trust_source_trigger(trigger: Mapping[str, Any] | None,
                                    corroborating: Iterable[Mapping[str, Any]] = ()) -> bool:
    """True when ``trigger`` comes from a low-trust source with no independent corroboration.

    Uses the source trust policy (``security.source_trust``) the Ingest
    Sentinel enforces. Where that policy enforces corroboration such a trigger
    is already context-only; where it does not (``corroboration.enforce:
    false``) the trade would rest on one low-trust source, which blueprint 6.5
    makes an exceptional write. An unreadable policy counts as low trust (fail
    closed); no trigger is not a trigger trade.
    """

    if not isinstance(trigger, Mapping):
        return False
    try:
        from market_agent.security.source_trust import load_policy

        result = load_policy().evaluate_trigger(
            trigger, [item for item in corroborating if isinstance(item, Mapping) and item is not trigger])
    except Exception:
        _logger.error("source trust policy unavailable for the low-trust trigger check", exc_info=True)
        return True
    return result.tier == "low" and not result.corroborated


def symbol_traded_before(journal: Any, symbol: str) -> bool | None:
    """Whether the order journal shows a completed order on ``symbol``; ``None`` without a journal.

    An order counts when its ``completed`` entry carries an exchange response
    or an accepted outcome (dry-run orders included, so a rehearsal counts).
    """

    if journal is None:
        return None
    keys = _symbol_keys(symbol)
    if not keys:
        return False
    try:
        for entry in journal.iter_entries():
            if entry.get("kind") not in ("order", "close"):
                continue
            raw_payload = entry.get("payload")
            payload: Mapping[str, Any] = raw_payload if isinstance(raw_payload, Mapping) else {}
            if payload.get("phase") != "completed" or not (_symbol_keys(payload.get("symbol", "")) & keys):
                continue
            raw_outcome = payload.get("outcome")
            outcome: Mapping[str, Any] = raw_outcome if isinstance(raw_outcome, Mapping) else {}
            if entry.get("exchange_response") or outcome.get("accepted") is True:
                return True
    except Exception:
        _logger.error("order journal could not be read for the new-symbol check", exc_info=True)
        return None
    return False


def requested_sizing(*, notional_usd: Any, leverage: Any, size: Any = None,
                     entry_price: Any = None) -> dict[str, float] | None:
    """The size, notional and leverage a person approves (review 7 M2); ``None`` when not stated.

    ``size`` (base units) is derived from the notional and the entry price
    when it is not given. Every value must be finite and positive.
    """

    notional = _number(notional_usd)
    lev = _number(leverage)
    qty = _number(size)
    entry = _number(entry_price)
    if qty is None and notional is not None and entry is not None and entry > 0:
        qty = notional / entry
    values = {"notional_usd": notional, "leverage": lev, "size": qty}
    if any(value is None or value <= 0 for value in values.values()):
        return None
    return {key: float(value) for key, value in values.items() if value is not None}


def sizing_line(sizing: Mapping[str, Any] | None) -> str:
    if not sizing:
        return "Size: not stated"
    return (f"Size: {float(sizing['size']):.8g} units notional={float(sizing['notional_usd']):.2f} USD "
            f"leverage={float(sizing['leverage']):g}x")


def sizing_refusal(approved: Mapping[str, Any] | None, *, notional_usd: Any, leverage: Any,
                   size: Any = None) -> str:
    """"" when the executed size, notional and leverage are each at most what was approved, else why not.

    Only a reduction is allowed: any value above the approved one (beyond a
    rounding tolerance), a missing approved sizing, or a missing or invalid
    executed value refuses.
    """

    if not approved:
        return "approved_sizing_missing"
    checks = (("notional_usd", notional_usd), ("leverage", leverage), ("size", size))
    for key, raw in checks:
        if key == "size" and raw is None:
            continue
        value = _number(raw)
        limit = _number(approved.get(key))
        if limit is None:
            return "approved_sizing_missing"
        if value is None or value <= 0:
            return f"executed_{key}_invalid"
        if value > limit * (1.0 + 1e-9) + 1e-12:
            return f"executed_{key}_above_approved"
    return ""


def summarize_for_approver(
    request: WorkflowRequest,
    decision: DecisionDraft,
    reports: Sequence[AgentReport],
    risk: RiskAssessment | None,
    reasons: Sequence[str],
    sizing: Mapping[str, Any] | None = None,
) -> str:
    """Deterministic, bounded summary of the conflict for the person approving."""

    lines = [
        f"Intent: {decision.action.value} {request_symbol(request) or '?'} entry={decision.entry_price} "
        f"stop={decision.stop_price} confidence={decision.decision_confidence:.2f} "
        f"setup={decision.selected_setup or '-'} execute_now={decision.execute_now}",
    ]
    if sizing is not None or is_live_engine_request(request):
        lines.append(sizing_line(sizing))
    lines.append("Why approval is needed: " + (", ".join(reasons) or "risk gate escalation"))
    if risk is not None:
        lines.append("Risk gate: " + ", ".join(risk.reason_codes))
    if decision.conflict_codes:
        lines.append("Decision conflicts: " + ", ".join(decision.conflict_codes))
    for report in sorted(reports, key=lambda item: item.task_id):
        view = report.summary
        if report.status is ReportStatus.COMPLETED:
            try:
                parsed = json.loads(report.summary)
                if isinstance(parsed, dict):
                    view = ", ".join(f"{key}={parsed[key]}" for key in sorted(parsed)[:6])
            except ValueError:
                pass
        disputed = f" disputed={list(report.disputed_claims)[:2]}" if report.disputed_claims else ""
        lines.append(f"- {report.task_id[:12]} {report.status.value}: {view[:240]}{disputed}"[:400])
    return "\n".join(lines)[:4000]


# ---------------------------------------------------------------------------
# Records and the durable store.
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class ApprovalRecord:
    approval_id: str
    workflow_id: str
    trace_id: str
    symbol: str
    action: str
    intent_json: str
    reasons: tuple[str, ...]
    evidence_summary: str
    created_at: float
    expires_at: float
    status: str = APPROVAL_PENDING
    decided_by: str | None = None
    decided_at: float | None = None
    decision_note: str | None = None
    playbook_json: str | None = None
    notification: str = "pending"
    # What the approval re-check needs: the original request and the
    # specialist reports (JSON). Never shown in ``public()``.
    recheck_json: str | None = None
    # An approved intent is executable only until ``approved_until`` and only
    # once (``consumed_at`` is set by the governed executor's consume).
    approved_until: float | None = None
    consumed_at: float | None = None
    consumed_by: str | None = None
    # Review 7 M2: what the person approved besides the levels (size, notional,
    # leverage; JSON). The executor may only execute at most this.
    requested_sizing_json: str | None = None

    @property
    def intent(self) -> DecisionDraft:
        return DecisionDraft.model_validate_json(self.intent_json)

    @property
    def requested_sizing(self) -> dict[str, float] | None:
        if not self.requested_sizing_json:
            return None
        try:
            value = json.loads(self.requested_sizing_json)
        except ValueError:
            return None
        return dict(value) if isinstance(value, dict) else None

    def expired(self, now: float) -> bool:
        return now >= self.expires_at

    def public(self) -> dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "workflow_id": self.workflow_id,
            "trace_id": self.trace_id,
            "symbol": self.symbol,
            "action": self.action,
            "intent": json.loads(self.intent_json),
            "reasons": list(self.reasons),
            "evidence_summary": self.evidence_summary,
            "created_at": _iso(self.created_at),
            "expires_at": _iso(self.expires_at),
            "status": self.status,
            "decided_by": self.decided_by,
            "decided_at": _iso(self.decided_at) if self.decided_at is not None else None,
            "decision_note": self.decision_note,
            "playbook": json.loads(self.playbook_json) if self.playbook_json else None,
            "approved_until": _iso(self.approved_until) if self.approved_until is not None else None,
            "consumed_at": _iso(self.consumed_at) if self.consumed_at is not None else None,
            "notification": self.notification,
            "requested_sizing": self.requested_sizing,
        }


def approval_id_for(request: WorkflowRequest, decision: DecisionDraft,
                    sizing: Mapping[str, Any] | None = None) -> str:
    body: list[Any] = [request.workflow_id, request.trace_id, decision.model_dump(mode="json")]
    if sizing:
        body.append(dict(sizing))  # another size is another request
    material = json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)
    return "apr-" + sha256(material.encode("utf-8")).hexdigest()[:28]


_COLUMNS = ("approval_id", "workflow_id", "trace_id", "symbol", "action", "intent_json", "reasons_json",
            "evidence_summary", "created_at", "expires_at", "status", "decided_by", "decided_at",
            "decision_note", "playbook_json", "notification", "recheck_json", "approved_until",
            "consumed_at", "consumed_by", "requested_sizing_json")
# Columns added after the first schema; existing tables gain them on start.
_ADDED_COLUMNS = (("recheck_json", "TEXT"), ("approved_until", "DOUBLE PRECISION"),
                  ("consumed_at", "DOUBLE PRECISION"), ("consumed_by", "TEXT"),
                  ("requested_sizing_json", "TEXT"))


class _SqlApprovalStore:
    """Shared SQL behaviour; subclasses supply the connection and dialect."""

    def __init__(self, factory: Callable[[], Any], *, namespace: str, postgres: bool) -> None:
        if not namespace.strip():
            raise ValueError("approval store namespace is required")
        self._factory = factory
        self._namespace = namespace
        self._postgres = postgres
        with self._transaction() as cursor:
            cursor.execute("""CREATE TABLE IF NOT EXISTS market_agent_workflow_approvals (
                namespace TEXT NOT NULL, approval_id TEXT NOT NULL, workflow_id TEXT NOT NULL,
                trace_id TEXT NOT NULL, symbol TEXT NOT NULL, action TEXT NOT NULL,
                intent_json TEXT NOT NULL, reasons_json TEXT NOT NULL, evidence_summary TEXT NOT NULL,
                created_at DOUBLE PRECISION NOT NULL, expires_at DOUBLE PRECISION NOT NULL,
                status TEXT NOT NULL, decided_by TEXT, decided_at DOUBLE PRECISION,
                decision_note TEXT, playbook_json TEXT, notification TEXT NOT NULL,
                PRIMARY KEY(namespace, approval_id))""")
            if self._postgres:
                for name, kind in _ADDED_COLUMNS:
                    cursor.execute(f"ALTER TABLE market_agent_workflow_approvals ADD COLUMN IF NOT EXISTS {name} {kind}")
            else:
                cursor.execute("PRAGMA table_info(market_agent_workflow_approvals)")
                present = {str(row[1]) for row in cursor.fetchall()}
                for name, kind in _ADDED_COLUMNS:
                    if name not in present:
                        cursor.execute(f"ALTER TABLE market_agent_workflow_approvals ADD COLUMN {name} {kind}")

    @contextmanager
    def _transaction(self):
        connection = self._factory()
        cursor = connection.cursor()
        try:
            if not self._postgres:
                cursor.execute("BEGIN IMMEDIATE")
            yield cursor
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            cursor.close()
            connection.close()

    def _execute(self, cursor: Any, sql: str, values: tuple) -> None:
        cursor.execute(sql.replace("?", "%s") if self._postgres else sql, values)

    @staticmethod
    def _record(row: Sequence[Any]) -> ApprovalRecord:
        values = dict(zip(_COLUMNS, row))
        reasons = tuple(str(item) for item in json.loads(values.pop("reasons_json")))
        return ApprovalRecord(reasons=reasons, **values)

    def _select(self, cursor: Any, approval_id: str, *, lock: bool = False) -> ApprovalRecord | None:
        self._execute(cursor, "SELECT " + ",".join(_COLUMNS) + " FROM market_agent_workflow_approvals "
                      "WHERE namespace=? AND approval_id=?" + (" FOR UPDATE" if lock and self._postgres else ""),
                      (self._namespace, approval_id))
        row = cursor.fetchone()
        return None if row is None else self._record(row)

    def create(self, record: ApprovalRecord) -> ApprovalRecord:
        """Insert a pending request; an identical re-delivery returns the saved one."""

        if record.status != APPROVAL_PENDING or not approval_transition_allowed(None, record.status):
            raise ValueError("new approval requests must be pending")
        with self._transaction() as cursor:
            self._execute(cursor,
                "INSERT INTO market_agent_workflow_approvals (namespace," + ",".join(_COLUMNS) + ") VALUES ("
                + ",".join("?" for _ in range(len(_COLUMNS) + 1)) + ") ON CONFLICT(namespace, approval_id) DO NOTHING",
                (self._namespace, record.approval_id, record.workflow_id, record.trace_id, record.symbol,
                 record.action, record.intent_json, json.dumps(list(record.reasons)), record.evidence_summary,
                 record.created_at, record.expires_at, record.status, record.decided_by, record.decided_at,
                 record.decision_note, record.playbook_json, record.notification, record.recheck_json,
                 record.approved_until, record.consumed_at, record.consumed_by, record.requested_sizing_json))
            saved = self._select(cursor, record.approval_id)
        if saved is None or (saved.workflow_id, saved.trace_id, saved.intent_json, saved.requested_sizing_json) != (
            record.workflow_id, record.trace_id, record.intent_json, record.requested_sizing_json,
        ):
            raise ValueError("approval request identity conflicts with a saved request")
        return saved

    def get(self, approval_id: str) -> ApprovalRecord | None:
        with self._transaction() as cursor:
            return self._select(cursor, str(approval_id))

    def list(self, *, status: str | None = None, limit: int = 100) -> tuple[ApprovalRecord, ...]:
        limit = max(1, min(500, int(limit)))
        with self._transaction() as cursor:
            if status is None:
                self._execute(cursor, "SELECT " + ",".join(_COLUMNS) + " FROM market_agent_workflow_approvals "
                              "WHERE namespace=? ORDER BY created_at DESC, approval_id LIMIT ?",
                              (self._namespace, limit))
            else:
                self._execute(cursor, "SELECT " + ",".join(_COLUMNS) + " FROM market_agent_workflow_approvals "
                              "WHERE namespace=? AND status=? ORDER BY created_at DESC, approval_id LIMIT ?",
                              (self._namespace, status, limit))
            return tuple(self._record(row) for row in cursor.fetchall())

    def transition(self, approval_id: str, target: str, **updates: Any) -> ApprovalRecord:
        """Compare-and-set a pending request to ``target``; refuses any other edge."""

        allowed = {"decided_by", "decided_at", "decision_note", "playbook_json", "approved_until"}
        if set(updates) - allowed:
            raise ValueError("unsupported approval update")
        with self._transaction() as cursor:
            saved = self._select(cursor, approval_id, lock=True)
            if saved is None:
                raise ApprovalNotFound()
            if not approval_transition_allowed(saved.status, target):
                raise ApprovalError("approval_not_pending", f"approval request is {saved.status}")
            assignments = ["status=?"] + [f"{name}=?" for name in sorted(updates)]
            self._execute(cursor, "UPDATE market_agent_workflow_approvals SET " + ",".join(assignments)
                          + " WHERE namespace=? AND approval_id=? AND status=?",
                          (target, *(updates[name] for name in sorted(updates)), self._namespace,
                           approval_id, APPROVAL_PENDING))
            if cursor.rowcount != 1:
                raise ApprovalError("approval_not_pending", "approval request changed concurrently")
            updated = self._select(cursor, approval_id)
        assert updated is not None
        return updated

    def set_notification(self, approval_id: str, state: str) -> None:
        with self._transaction() as cursor:
            self._execute(cursor, "UPDATE market_agent_workflow_approvals SET notification=? "
                          "WHERE namespace=? AND approval_id=?", (state[:64], self._namespace, approval_id))

    def consume(self, approval_id: str, *, consumer: str, now: float) -> ApprovalRecord:
        """Mark an approved, unexpired, unconsumed intent consumed (compare-and-set, once)."""

        with self._transaction() as cursor:
            saved = self._select(cursor, approval_id, lock=True)
            if saved is None:
                raise ApprovalNotFound()
            if saved.status != "approved":
                raise ApprovalError("approval_not_approved", f"approval request is {saved.status}")
            if saved.consumed_at is not None:
                raise ApprovalError("approved_intent_consumed", "approved intent was already consumed")
            if saved.approved_until is None or now >= saved.approved_until:
                raise ApprovalError("approved_intent_expired", "approved intent expired before execution")
            self._execute(cursor, "UPDATE market_agent_workflow_approvals SET consumed_at=?, consumed_by=? "
                          "WHERE namespace=? AND approval_id=? AND status=? AND consumed_at IS NULL",
                          (now, consumer[:128], self._namespace, approval_id, "approved"))
            if cursor.rowcount != 1:
                raise ApprovalError("approved_intent_consumed", "approved intent was consumed concurrently")
            updated = self._select(cursor, approval_id)
        assert updated is not None  # noqa: S101 - the row was just updated in this transaction
        return updated

    def pending_expired(self, now: float) -> tuple[str, ...]:
        with self._transaction() as cursor:
            self._execute(cursor, "SELECT approval_id FROM market_agent_workflow_approvals "
                          "WHERE namespace=? AND status=? AND expires_at<=?", (self._namespace, APPROVAL_PENDING, now))
            return tuple(row[0] for row in cursor.fetchall())

    def healthcheck(self) -> bool:
        with self._transaction() as cursor:
            cursor.execute("SELECT 1 FROM market_agent_workflow_approvals LIMIT 1")
        return True


class SqliteApprovalStore(_SqlApprovalStore):
    def __init__(self, path: str | Path, *, namespace: str = "default") -> None:
        path = Path(path)
        if str(path) == ":memory:":
            raise ValueError("approval requests require a durable SQLite file")
        path.parent.mkdir(parents=True, exist_ok=True)
        super().__init__(lambda: sqlite3.connect(path, timeout=30), namespace=namespace, postgres=False)


class PostgresApprovalStore(_SqlApprovalStore):
    def __init__(self, connection_factory: Callable[[], Any], *, namespace: str) -> None:
        super().__init__(connection_factory, namespace=namespace, postgres=True)


ApprovalStore = _SqlApprovalStore


# ---------------------------------------------------------------------------
# Notifiers.
# ---------------------------------------------------------------------------

class ApprovalNotifier(Protocol):
    def notify(self, record: ApprovalRecord) -> None: ...


def notification_payload(record: ApprovalRecord) -> dict[str, Any]:
    public = record.public()
    return {key: public[key] for key in (
        "approval_id", "workflow_id", "trace_id", "symbol", "action", "reasons", "evidence_summary",
        "created_at", "expires_at", "status",
    )}


class LogNotifier:
    """Default notifier: one structured warning line per request."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or _logger

    def notify(self, record: ApprovalRecord) -> None:
        self._logger.warning("approval needed: %s", json.dumps(notification_payload(record), sort_keys=True))


def sign_webhook(secret: bytes, timestamp: str, body: bytes) -> str:
    return "sha256=" + hmac.new(secret, timestamp.encode("ascii") + b"." + body, sha256).hexdigest()


def verify_webhook(secret: bytes, timestamp: str, body: bytes, signature: str) -> bool:
    return hmac.compare_digest(sign_webhook(secret, timestamp, body), signature)


Transport = Callable[[str, bytes, Mapping[str, str], float], int]


def _urllib_transport(url: str, body: bytes, headers: Mapping[str, str], timeout: float) -> int:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - https enforced below
        return int(response.status)


class WebhookNotifier:
    """POST the request to a webhook, signed with HMAC-SHA256 over ``timestamp.body``.

    Headers: ``X-Approval-Timestamp`` (unix seconds) and
    ``X-Approval-Signature: sha256=<hex>``; the receiver verifies with
    :func:`verify_webhook` and rejects stale timestamps.
    """

    def __init__(self, url: str, secret: str | bytes, *, timeout_seconds: float = 5.0,
                 transport: Transport | None = None, clock: Callable[[], float] = time.time,
                 allow_insecure_http: bool = False) -> None:
        if not url.startswith("https://") and not (allow_insecure_http and url.startswith("http://")):
            raise ValueError("approval webhook must use https")
        key = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
        if len(key) < 16:
            raise ValueError("approval webhook secret must be at least 16 bytes")
        self._url, self._secret, self._timeout = url, key, float(timeout_seconds)
        self._transport = transport or _urllib_transport
        self._clock = clock

    def notify(self, record: ApprovalRecord) -> None:
        body = json.dumps(notification_payload(record), sort_keys=True, separators=(",", ":")).encode("utf-8")
        timestamp = str(int(self._clock()))
        headers = {
            "Content-Type": "application/json",
            "X-Approval-Timestamp": timestamp,
            "X-Approval-Signature": sign_webhook(self._secret, timestamp, body),
        }
        status = self._transport(self._url, body, headers, self._timeout)
        if not 200 <= int(status) < 300:
            raise RuntimeError(f"approval webhook returned HTTP {status}")


class _ChatNotifierStub:
    """Adapter stub: formats the message; delivery needs an injected ``send``."""

    channel = "chat"

    def __init__(self, send: Callable[[dict[str, Any]], None] | None = None) -> None:
        self._send = send

    def message(self, record: ApprovalRecord) -> dict[str, Any]:
        raise NotImplementedError

    def notify(self, record: ApprovalRecord) -> None:
        if self._send is None:
            raise NotImplementedError(f"{self.channel} approval notifier is a stub; inject a send callable")
        self._send(self.message(record))


class TelegramNotifier(_ChatNotifierStub):
    channel = "telegram"

    def __init__(self, chat_id: str, send: Callable[[dict[str, Any]], None] | None = None) -> None:
        super().__init__(send)
        self._chat_id = chat_id

    def message(self, record: ApprovalRecord) -> dict[str, Any]:
        text = (f"Approval needed {record.approval_id}: {record.action} {record.symbol}; "
                f"expires {_iso(record.expires_at)}\n{record.evidence_summary}")
        return {"chat_id": self._chat_id, "text": text[:4000], "disable_web_page_preview": True}


class SlackNotifier(_ChatNotifierStub):
    channel = "slack"

    def message(self, record: ApprovalRecord) -> dict[str, Any]:
        return {"text": f"Approval needed {record.approval_id}: {record.action} {record.symbol}",
                "blocks": [{"type": "section", "text": {"type": "mrkdwn",
                            "text": record.evidence_summary[:2900]}}]}


def notifier_from_environment(environ: Mapping[str, str] | None = None) -> ApprovalNotifier:
    source = os.environ if environ is None else environ
    kind = str(source.get("WORKFLOW_APPROVAL_NOTIFIER", "log") or "log").strip().lower()
    if kind == "webhook":
        from market_agent.execution.key_custody import secret_from_environment

        return WebhookNotifier(str(source.get("WORKFLOW_APPROVAL_WEBHOOK_URL", "")),
                               secret_from_environment(source, "WORKFLOW_APPROVAL_WEBHOOK_SECRET",
                                                       "WORKFLOW_APPROVAL_WEBHOOK_SECRET_FILE"))
    if kind == "telegram":
        return TelegramNotifier(str(source.get("WORKFLOW_APPROVAL_TELEGRAM_CHAT_ID", "")))
    if kind == "slack":
        return SlackNotifier()
    if kind != "log":
        raise ValueError("WORKFLOW_APPROVAL_NOTIFIER must be log, webhook, telegram or slack")
    return LogNotifier()


# ---------------------------------------------------------------------------
# Request and decision services.
# ---------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class MarketQuote:
    price: float
    as_of: float  # unix seconds
    # Where the price came from: the server-side source (e.g.
    # ``hyperliquid.market_snapshot:mark_price``); the gateway relabels a
    # price typed by the approver ``client``.
    source: str = "unspecified"
    # AGT-02 status of the server-side snapshot behind the price, if any.
    snapshot_status: str | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.price) and self.price > 0 and math.isfinite(self.as_of)):
            raise ValueError("market quote needs a positive price and a timestamp")

    def as_dict(self) -> dict[str, Any]:
        return {"price": self.price, "as_of": _iso(self.as_of), "source": self.source[:64],
                "snapshot_status": self.snapshot_status}


PriceSource = Callable[[str], MarketQuote | None]


def quote_from_snapshot(snapshot: Any, *, source: str = "hyperliquid.market_snapshot") -> MarketQuote | None:
    """A quote from an AGT-02 ``MarketSnapshot``: its first price field (the mark first)."""

    from market_agent.data.snapshot import PRICE_FIELDS

    if snapshot is None or getattr(snapshot, "error", None) is not None:
        return None
    for name in PRICE_FIELDS:
        item = snapshot.value(name)
        if item is not None:
            return MarketQuote(price=float(item.value), as_of=float(item.as_of), source=f"{source}:{name}"[:64],
                               snapshot_status=str(snapshot.status))
    return None


def snapshot_price_source(builder_factory: Callable[[], Any]) -> PriceSource:
    """Server-side approval price source over a ``MarketSnapshotBuilder``.

    ``builder_factory`` builds the snapshot builder (normally over
    ``exchange.HyperliquidRestReader``) on first use and is retried until it
    succeeds; any failure yields ``None``, which refuses the approval.
    """

    lock = threading.Lock()
    holder: list[Any] = []

    def source(symbol: str) -> MarketQuote | None:
        with lock:
            if not holder:
                try:
                    holder.append(builder_factory())
                except Exception:
                    _logger.error("approval price source is unavailable", exc_info=True)
                    return None
            builder = holder[0]
        try:
            return quote_from_snapshot(builder.build(symbol))
        except Exception:
            _logger.error("approval market snapshot failed for %s", symbol, exc_info=True)
            return None

    return source


def hyperliquid_price_source() -> PriceSource:
    """The production approval price source: the Hyperliquid AGT-02 market snapshot."""

    def factory() -> Any:
        from market_agent.data.snapshot import MarketSnapshotBuilder
        from market_agent.exchange import HyperliquidRestReader

        return MarketSnapshotBuilder(HyperliquidRestReader())

    return snapshot_price_source(factory)


@dataclass(frozen=True, slots=True)
class ApprovalOutcome:
    record: ApprovalRecord
    # The approved intent (a PLAYBOOK result). It is NOT executed here: the
    # governed executor consumes it with ``consume_approved_intent`` before
    # ``record.approved_until`` and executes it through its own gateway.
    playbook: WorkflowResult | None


class ApprovalRecheckFailed(ApprovalError):
    """The deterministic re-check rejected the intent; ``reasons`` lists why."""

    def __init__(self, reasons: Sequence[str]) -> None:
        super().__init__("approval_recheck_failed", "approval rejected by re-check: " + ", ".join(reasons))
        self.reasons = tuple(reasons)


_DEFAULT: Any = object()
_CHECK_CODES_REFUSED = ("market_recheck_unavailable", "market_price_stale", "intent_has_no_levels")


def _recheck_payload(request: WorkflowRequest, reports: Sequence[AgentReport]) -> str:
    return json.dumps({"request": request.model_dump_json(), "reports": [item.model_dump_json() for item in reports]},
                      sort_keys=True, separators=(",", ":"))


def _load_recheck(raw: str) -> tuple[WorkflowRequest, tuple[AgentReport, ...]]:
    value = json.loads(raw)
    request = WorkflowRequest.model_validate_json(value["request"])
    reports = tuple(AgentReport.model_validate_json(item) for item in value.get("reports", ()))
    return request, reports


def fresh_request(request: WorkflowRequest, quote: MarketQuote) -> WorkflowRequest:
    """``request`` with its price context replaced by the fresh server-side ``quote``."""

    from market_agent.workflow_risk_gate import MARKET_DATA_TIMESTAMP_KEYS

    context = {key: value for key, value in dict(request.trade_symbol_context or {}).items()
               if key not in MARKET_DATA_TIMESTAMP_KEYS and key != "error"}
    context.update({"observed_at": _iso(quote.as_of), "current_price": quote.price, "mark_price": quote.price,
                    "approval_price_source": quote.source[:64]})
    payload = request.model_dump(mode="json")
    payload["trade_symbol_context"] = context
    return WorkflowRequest.model_validate_json(json.dumps(payload))


@dataclass
class ApprovalGateway:
    """Write approval requests and decide them. Thread-safe; state is in the store.

    ``price_source`` is the server-side market price used to re-check an
    approval (the backend container wires :func:`hyperliquid_price_source`).
    ``risk_policy`` is the base of the risk-gate re-run (freshness, snapshot
    status and trigger eligibility are recomputed per approval).
    ``guardian`` re-reviews the intent (default: the governed workflow's
    Action Guardian; ``None`` disables it in development/test only, strict
    mode refuses). ``journal`` receives ``approval_decision`` entries
    (default: the process order journal; ``None`` disables it in
    development/test only).

    There is no execution callback: an approved intent is recorded with a
    short expiry and the governed executor consumes it
    (:meth:`consume_approved_intent`), so every order still passes the
    executor's Harness receipt checks, risk guard and journal.
    """

    store: _SqlApprovalStore
    notifier: ApprovalNotifier = field(default_factory=LogNotifier)
    policy: ApprovalPolicy = field(default_factory=ApprovalPolicy)
    clock: Callable[[], float] = time.time
    price_source: PriceSource | None = None
    risk_policy: Any = None
    guardian: Any = _DEFAULT
    journal: Any = _DEFAULT

    # -- request ------------------------------------------------------------
    def request_approval(
        self,
        request: WorkflowRequest,
        decision: DecisionDraft,
        reports: Sequence[AgentReport],
        risk: RiskAssessment | None,
        reasons: Sequence[str],
        sizing: Mapping[str, Any] | None = None,
    ) -> ApprovalRecord:
        """Write a pending request. ``sizing`` (:func:`requested_sizing`) is the size, notional and
        leverage being approved; the summary shows it and the executor may only reduce it."""
        now = self.clock()
        sizing_json = (json.dumps({key: float(sizing[key]) for key in ("notional_usd", "leverage", "size")},
                                  sort_keys=True, separators=(",", ":")) if sizing else None)
        record = ApprovalRecord(
            approval_id=approval_id_for(request, decision, sizing),
            workflow_id=request.workflow_id,
            trace_id=request.trace_id,
            symbol=request_symbol(request) or "unknown",
            action=decision.action.value,
            intent_json=decision.model_dump_json(),
            reasons=tuple(dict.fromkeys(str(item)[:120] for item in reasons))[:10],
            evidence_summary=summarize_for_approver(request, decision, reports, risk, reasons, sizing),
            created_at=now,
            expires_at=now + self.policy.ttl_seconds,
            recheck_json=_recheck_payload(request, reports),
            requested_sizing_json=sizing_json,
        )
        saved = self.store.create(record)
        if saved.notification == "pending":
            try:
                self.notifier.notify(saved)
                self.store.set_notification(saved.approval_id, "sent")
            except Exception as error:  # a failed notification leaves the request to expire
                _logger.error("approval notification failed for %s: %s", saved.approval_id, type(error).__name__)
                self.store.set_notification(saved.approval_id, f"failed:{type(error).__name__}")
        return self.store.get(saved.approval_id) or saved

    # -- decisions ------------------------------------------------------------
    def get(self, approval_id: str) -> ApprovalRecord:
        record = self.store.get(approval_id)
        if record is None:
            raise ApprovalNotFound()
        if record.status == APPROVAL_PENDING and record.expired(self.clock()):
            record = self._expire(record)
        return record

    def _expire(self, record: ApprovalRecord) -> ApprovalRecord:
        try:
            return self.store.transition(record.approval_id, "expired", decided_by="system:timeout",
                                         decided_at=self.clock(), decision_note="approval_timeout_cancelled")
        except ApprovalError:
            return self.store.get(record.approval_id) or record

    def expire_due(self) -> tuple[str, ...]:
        """Cancel every pending request whose expiry passed (timeout means cancel)."""
        expired = []
        for approval_id in self.store.pending_expired(self.clock()):
            record = self.store.get(approval_id)
            if record is not None and self._expire(record).status == "expired":
                expired.append(approval_id)
        return tuple(expired)

    def reject(self, approval_id: str, *, principal: str, note: str = "",
               nonce_id: str | None = None) -> ApprovalRecord:
        record = self.get(approval_id)
        if record.status != APPROVAL_PENDING:
            raise ApprovalError("approval_not_pending", f"approval request is {record.status}")
        rejected = self.store.transition(approval_id, "rejected", decided_by=str(principal)[:128],
                                         decided_at=self.clock(), decision_note=(note or "rejected")[:500])
        self._journal_safe(record, outcome="rejected", principal=principal, nonce_id=nonce_id,
                           reasons=("rejected_by_approver",))
        return rejected

    def approve(self, approval_id: str, *, principal: str, quote: MarketQuote | None = None,
                note: str = "", nonce_id: str | None = None, strict: bool | None = None,
                tenant: str | None = None) -> ApprovalOutcome:
        """Approve after a fresh server-side re-check; record an approved intent (never execute).

        ``tenant`` is the approver principal's budget tenant (default ``live``):
        while its shared model budget (OBS-05) is exhausted the approval is
        refused and the request stays pending until expiry.

        ``quote`` is a price typed by the approver. It is ignored whenever a
        server-side ``price_source`` is configured and always in strict mode;
        it is used only in development/test without a source (tests).
        """

        strict = is_strict() if strict is None else (bool(strict) or is_strict())
        record = self.get(approval_id)  # expires a late request first
        journal = {"principal": principal, "nonce_id": nonce_id, "client_quote": quote}
        if record.status == "expired":
            self._journal_safe(record, outcome="refused", reasons=("approval_expired",), **journal)
            raise ApprovalError("approval_expired", "approval arrived after expiry; the intent was cancelled")
        if record.status != APPROVAL_PENDING:
            raise ApprovalError("approval_not_pending", f"approval request is {record.status}")
        from market_agent.ops import budget_ledger

        blocked = budget_ledger.decision_block_reason(str(tenant or budget_ledger.LIVE_TENANT))
        if blocked:
            self._journal_safe(record, outcome="refused", reasons=(blocked,), **journal)
            raise ApprovalError("budget_exhausted", f"approval refused: {blocked}")
        decision = record.intent
        market_quote = self._market_quote(record, quote, strict)
        journal["market_quote"] = market_quote
        market = self._recheck_market(record, decision, market_quote)
        if market in _CHECK_CODES_REFUSED:
            # Not verifiable now: refuse (fail closed), keep the request pending until expiry.
            self._journal_safe(record, outcome="refused", reasons=(market,), **journal)
            raise ApprovalError(market, f"approval refused: {market}")
        if market is not None:
            # The intent no longer matches the market it was approved for:
            # cancel it (never execute a stale intent) and tell the approver.
            self.store.transition(approval_id, "cancelled", decided_by=str(principal)[:128],
                                  decided_at=self.clock(), decision_note=market)
            self._journal_safe(record, outcome="cancelled", reasons=(market,), **journal)
            raise ApprovalError(market, f"approval cancelled: {market}")
        assert market_quote is not None  # noqa: S101 - _recheck_market refuses a missing quote
        failures = self._recheck_intent(record, decision, market_quote, strict)
        if failures:
            self.store.transition(approval_id, "rejected", decided_by=str(principal)[:128], decided_at=self.clock(),
                                  decision_note=("recheck_failed:" + ",".join(failures))[:500])
            self._journal_safe(record, outcome="rejected", reasons=failures, **journal)
            raise ApprovalRecheckFailed(failures)
        now = self.clock()
        if record.expired(now):  # the re-check itself must not let a request outlive its expiry
            self._expire(record)
            self._journal_safe(record, outcome="refused", reasons=("approval_expired",), **journal)
            raise ApprovalError("approval_expired", "approval arrived after expiry; the intent was cancelled")
        live_engine = LIVE_ENGINE_REASON in record.reasons and record.workflow_id.startswith(
            LIVE_ENGINE_WORKFLOW_PREFIX)
        approved_until = now + (self.policy.live_engine_approved_intent_ttl_seconds if live_engine
                                else self.policy.approved_intent_ttl_seconds)
        playbook = WorkflowResult(
            workflow_id=record.workflow_id,
            trace_id=record.trace_id,
            knowledge_status=KnowledgeStatus.KNOWN,
            uncertainty_reason=None,
            terminal_mode=TerminalMode.PLAYBOOK,
            final_action=decision.action,
            playbook_payload=decision,
            route_history=("approval", "approval_recheck_passed", "approved",
                           f"approval_request:{record.approval_id}"[:256], "awaiting_governed_execution"),
        )
        # Journal first: an approved intent that is not journaled must not exist.
        try:
            self._journal(record, outcome="approved", reasons=("approval_recheck_passed",),
                          approved_until=approved_until, **journal)
        except Exception as error:
            raise ApprovalError("approval_journal_unavailable",
                                f"approval refused: journal unavailable ({type(error).__name__})") from None
        approved = self.store.transition(approval_id, "approved", decided_by=str(principal)[:128],
                                         decided_at=now, decision_note=(note or "approved")[:500],
                                         playbook_json=playbook.model_dump_json(), approved_until=approved_until)
        return ApprovalOutcome(record=approved, playbook=playbook)

    def consume_approved_intent(self, approval_id: str, *, consumer: str) -> WorkflowResult:
        """Hand an approved intent to the governed executor once, before it expires.

        The executor must still run the intent through its own gateway
        (Harness receipt checks, pre-trade risk guard, order journal); this
        only proves a person approved it and that the re-check passed.
        """

        record = self.store.consume(approval_id, consumer=str(consumer), now=self.clock())
        if not record.playbook_json:
            raise ApprovalError("approval_not_approved", "approved intent is missing")
        self._journal_safe(record, outcome="consumed", principal=str(consumer), nonce_id=None,
                           reasons=("approved_intent_consumed",))
        return WorkflowResult.model_validate_json(record.playbook_json)

    # -- checks ----------------------------------------------------------------
    def _market_quote(self, record: ApprovalRecord, client_quote: MarketQuote | None,
                      strict: bool) -> MarketQuote | None:
        """The server-side price; a client price only in development/test with no source."""

        if self.price_source is not None:
            try:
                return self.price_source(record.symbol)
            except Exception:
                _logger.error("approval price source failed for %s", record.symbol, exc_info=True)
                return None
        if strict or client_quote is None:
            return None
        return replace(client_quote, source="client")

    def _recheck_market(self, record: ApprovalRecord, decision: DecisionDraft,
                        quote: MarketQuote | None) -> str | None:
        """Return a cancellation code when the market cannot be re-verified or moved too far."""

        if quote is None:
            return "market_recheck_unavailable"
        if self.clock() - quote.as_of > self.policy.price_max_age_seconds or quote.as_of > self.clock() + 5:
            return "market_price_stale"
        entry, stop = decision.entry_price, decision.stop_price
        if entry is None or stop is None:
            return "intent_has_no_levels"
        if abs(quote.price - entry) / entry > self.policy.price_tolerance_fraction:
            return "market_moved_beyond_tolerance"
        if (decision.action is Action.LONG and quote.price <= stop) or (
            decision.action is Action.SHORT and quote.price >= stop
        ):
            return "market_crossed_stop"
        return None

    def market_recheck(self, record: ApprovalRecord, quote: MarketQuote | None) -> str | None:
        """The approval's price re-check (freshness, tolerance, stop) of ``record`` against ``quote``.

        The live execution loop runs it again with its own fresh mid price
        just before it consumes an approved intent.
        """

        return self._recheck_market(record, record.intent, quote)

    def _recheck_live_engine_intent(self, record: ApprovalRecord, request: WorkflowRequest,
                                    decision: DecisionDraft, quote: MarketQuote) -> tuple[str, ...]:
        """Re-check a live-engine intent with the fresh price (no specialist reports exist for it).

        Hard constraints of the risk gate on the fresh quote: price-context
        freshness, snapshot status, missing levels, stop side and distance,
        entry within the mark band. The trigger screen must not block or
        quarantine; a context-only (low-trust) trigger passes only when that is
        the exception the person is approving. Confidence and technical
        confirmation are not re-scored (the live engine has no technical
        report); the live loop re-runs its Action Guardian and pre-trade guard
        when it executes the consumed intent.
        """

        from market_agent.workflow_graph import _trigger_refusal
        from market_agent.workflow_risk_gate import RiskPolicy, evaluate_risk, measure_market_data_freshness

        current = fresh_request(request, quote)
        freshness = measure_market_data_freshness(current.trade_symbol_context, request_epoch=self.clock(),
                                                  max_age_seconds=self.policy.price_max_age_seconds)
        policy = RiskPolicy(min_confidence=0.0, require_technical_confirmation=False, market_data=freshness,
                            market_snapshot_status=quote.snapshot_status, mark_price=quote.price,
                            require_mark_price=True)
        risk = evaluate_risk(decision, technical=None, policy=policy)
        if not risk.accepted:
            return ("risk_gate_rejected", *risk.reason_codes)[:10]
        trigger = _trigger_refusal(request)
        if trigger is not None and not (trigger == "trigger_context_only" and LOW_TRUST_TRIGGER_CODE in record.reasons):
            return ("security_trigger_not_eligible", trigger[:120])
        return ()

    def _recheck_intent(self, record: ApprovalRecord, decision: DecisionDraft, quote: MarketQuote,
                        strict: bool) -> tuple[str, ...]:
        """Re-run the deterministic checks on the stored intent with the fresh price.

        Risk gate (hard constraints including stop side and distance,
        confidence, technical confirmation) with freshness measured on the
        fresh quote, the snapshot status and the trigger eligibility; then the
        Action Guardian on the request carrying the fresh price context.
        Returns failure codes (empty when every check passes).
        """

        from market_agent.workflow_coordinator_services import AgentCoordinatorServices
        from market_agent.workflow_graph import _trigger_refusal
        from market_agent.workflow_risk_gate import RiskPolicy, evaluate_risk, measure_market_data_freshness

        if not record.recheck_json:
            return ("recheck_context_missing",)
        try:
            request, reports = _load_recheck(record.recheck_json)
        except (KeyError, TypeError, ValueError):
            return ("recheck_context_invalid",)
        if request.workflow_id != record.workflow_id or request.trace_id != record.trace_id:
            return ("recheck_context_mismatch",)
        if is_live_engine_request(request) and LIVE_ENGINE_REASON in record.reasons:
            return self._recheck_live_engine_intent(record, request, decision, quote)
        current = fresh_request(request, quote)
        freshness = measure_market_data_freshness(current.trade_symbol_context, request_epoch=self.clock(),
                                                  max_age_seconds=self.policy.price_max_age_seconds)
        trigger = _trigger_refusal(request)
        policy = replace(self.risk_policy if self.risk_policy is not None else RiskPolicy(),
                         market_data=freshness, market_snapshot_status=quote.snapshot_status,
                         trigger_refusal=trigger)
        risk = evaluate_risk(decision, technical=AgentCoordinatorServices.technical(reports), policy=policy)
        if not risk.accepted:
            return ("risk_gate_rejected", *risk.reason_codes)[:10]
        if trigger is not None:
            return ("security_trigger_not_eligible", trigger[:120])
        return self._guardian_failures(current, decision, reports, strict)

    def _guardian_failures(self, request: WorkflowRequest, decision: DecisionDraft,
                           reports: tuple[AgentReport, ...], strict: bool) -> tuple[str, ...]:
        from market_agent.security.verdicts import coerce_verdict
        from market_agent.workflow_graph import default_intent_guardian

        guardian = default_intent_guardian() if self.guardian is _DEFAULT else self.guardian
        if guardian is None:
            return ("guardian_unavailable",) if strict else ()
        subject = approval_id_for(request, decision)
        try:
            verdict = coerce_verdict(guardian(request, decision, reports), subject_id=subject, stage="action")
        except Exception as error:  # a crashed guardian fails closed
            return ("guardian_unavailable", type(error).__name__)
        if verdict.stage != "action":
            return ("guardian_unavailable", "wrong_stage")
        if not verdict.proceeds:
            return ("security_guardian_veto", *verdict.labels)[:10]
        return ()

    # -- journal -----------------------------------------------------------------
    def _resolved_journal(self) -> Any:
        if self.journal is _DEFAULT:
            from market_agent.execution.order_journal import default_journal

            return default_journal()
        return self.journal

    def _journal(self, record: ApprovalRecord, *, outcome: str, principal: str, nonce_id: str | None,
                 reasons: Sequence[str], client_quote: MarketQuote | None = None,
                 market_quote: MarketQuote | None = None, approved_until: float | None = None) -> None:
        journal = self._resolved_journal()
        if journal is None:
            if is_strict():
                raise RuntimeError("order journal is required in strict mode")
            return
        intent = record.intent
        payload = {
            "approval_id": record.approval_id,
            "workflow_id": record.workflow_id,
            "symbol": record.symbol,
            "action": record.action,
            "outcome": outcome,
            "principal": str(principal)[:128],
            "nonce_id": nonce_id,
            "reasons": [str(item)[:120] for item in reasons][:10],
            "prices": {
                "entry_price": intent.entry_price,
                "stop_price": intent.stop_price,
                "market": market_quote.as_dict() if market_quote is not None else None,
                "client": client_quote.as_dict() if client_quote is not None else None,
                "client_quote_used": bool(market_quote is not None and market_quote.source == "client"),
            },
            "approved_until": _iso(approved_until) if approved_until is not None else None,
        }
        journal.append("approval_decision", payload, trace_id=record.trace_id)

    def _journal_safe(self, record: ApprovalRecord, **values: Any) -> None:
        try:
            self._journal(record, **values)
        except Exception:
            _logger.error("approval decision for %s could not be journaled", record.approval_id, exc_info=True)


# ---------------------------------------------------------------------------
# Process defaults (configuration-driven, off when unset).
# ---------------------------------------------------------------------------

_DEFAULT_GATEWAY: ApprovalGateway | None = None
_DEFAULT_LOCK = threading.Lock()


def store_from_environment(environ: Mapping[str, str] | None = None) -> _SqlApprovalStore | None:
    """The approval store named by configuration, or ``None`` when approvals are off.

    ``WORKFLOW_APPROVAL_BACKEND=postgres`` uses ``MARKET_AGENT_POSTGRES_DSN``;
    otherwise ``WORKFLOW_APPROVAL_DATABASE_PATH`` names a SQLite file.
    """

    source = os.environ if environ is None else environ
    namespace = str(source.get("MARKET_AGENT_TENANT_ID", "default") or "default").strip() or "default"
    backend = str(source.get("WORKFLOW_APPROVAL_BACKEND", "") or "").strip().lower()
    if backend == "postgres":
        from market_agent.execution.key_custody import secret_from_environment

        dsn = secret_from_environment(source, "MARKET_AGENT_POSTGRES_DSN", "MARKET_AGENT_POSTGRES_DSN_FILE")
        if not dsn:
            raise ValueError("WORKFLOW_APPROVAL_BACKEND=postgres requires MARKET_AGENT_POSTGRES_DSN(_FILE)")
        import psycopg

        return PostgresApprovalStore(lambda: psycopg.connect(dsn), namespace=namespace)
    path = str(source.get("WORKFLOW_APPROVAL_DATABASE_PATH", "") or "").strip()
    if backend not in ("", "sqlite"):
        raise ValueError("WORKFLOW_APPROVAL_BACKEND must be sqlite or postgres")
    return SqliteApprovalStore(path, namespace=namespace) if path else None


def default_approval_gateway(environ: Mapping[str, str] | None = None) -> ApprovalGateway | None:
    """The configured gateway, with the server-side Hyperliquid price source for approvals."""

    global _DEFAULT_GATEWAY
    if environ is not None:
        store = store_from_environment(environ)
        return None if store is None else ApprovalGateway(
            store=store, notifier=notifier_from_environment(environ), policy=ApprovalPolicy.from_environment(environ),
            price_source=hyperliquid_price_source(),
        )
    with _DEFAULT_LOCK:
        if _DEFAULT_GATEWAY is None:
            store = store_from_environment()
            if store is None:
                return None
            _DEFAULT_GATEWAY = ApprovalGateway(store=store, notifier=notifier_from_environment(),
                                               policy=ApprovalPolicy.from_environment(),
                                               price_source=hyperliquid_price_source())
        return _DEFAULT_GATEWAY


def with_price_source(gateway: ApprovalGateway, source: PriceSource | None) -> ApprovalGateway:
    """``gateway`` with ``source`` unless it already has its own server-side source."""

    if source is None or gateway.price_source is not None:
        return gateway
    return replace(gateway, price_source=source)


# ---------------------------------------------------------------------------
# CLI: python -m market_agent.approvals list|show|approve|reject|expire
# ---------------------------------------------------------------------------

def _parse_as_of(value: str) -> float:
    try:
        return float(value)
    except ValueError:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()


def main(argv: Iterable[str] | None = None, *, gateway: ApprovalGateway | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m market_agent.approvals",
                                     description="Decide pending governed-workflow approval requests.")
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list")
    listing.add_argument("--status", default="pending")
    show = commands.add_parser("show")
    show.add_argument("approval_id")
    approve = commands.add_parser("approve")
    approve.add_argument("approval_id")
    approve.add_argument("--by", required=True, help="name of the person approving")
    approve.add_argument("--price", type=float, default=None,
                         help="development/test only: a market price used when no server-side source is "
                              "configured; ignored in strict mode")
    approve.add_argument("--as-of", default=None, help="time of --price: unix seconds or ISO-8601")
    approve.add_argument("--note", default="")
    reject = commands.add_parser("reject")
    reject.add_argument("approval_id")
    reject.add_argument("--by", required=True)
    reject.add_argument("--note", default="")
    commands.add_parser("expire")
    args = parser.parse_args(list(argv) if argv is not None else None)
    gateway = gateway or default_approval_gateway()
    if gateway is None:
        print("approvals are not configured (set WORKFLOW_APPROVAL_DATABASE_PATH)", file=sys.stderr)
        return 2
    try:
        if args.command == "list":
            gateway.expire_due()
            items = gateway.store.list(status=None if args.status == "all" else args.status)
            print(json.dumps([item.public() for item in items], indent=2, sort_keys=True))
        elif args.command == "show":
            print(json.dumps(gateway.get(args.approval_id).public(), indent=2, sort_keys=True))
        elif args.command == "approve":
            quote = None
            if args.price is not None and args.as_of is not None:
                quote = MarketQuote(price=args.price, as_of=_parse_as_of(args.as_of))
            outcome = gateway.approve(args.approval_id, principal="cli:" + args.by, note=args.note, quote=quote)
            print(json.dumps(outcome.record.public(), indent=2, sort_keys=True))
        elif args.command == "reject":
            print(json.dumps(gateway.reject(args.approval_id, principal="cli:" + args.by, note=args.note).public(),
                             indent=2, sort_keys=True))
        else:
            print(json.dumps({"expired": list(gateway.expire_due())}))
    except ApprovalError as error:
        print(json.dumps({"error": error.code, "message": str(error)}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
