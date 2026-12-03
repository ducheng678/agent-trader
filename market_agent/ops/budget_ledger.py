"""Model budgets shared by the live and governed paths (blueprint OBS-05).

Four scopes, checked before every model call:

==========  ==================================================================
request     one decision (the live engine's news, judge, pricing and playbook
            calls for one trigger; a governed run has its own per-run caps in
            :mod:`market_agent.workflow_budget`). In memory, per request.
tenant      one tenant per UTC day: the API principal for the backend,
            ``live`` for the trader, ``shadow`` for the shadow worker.
daily       every tenant together per UTC day.
global      every tenant together per calendar month (UTC).
==========  ==================================================================

The tenant, daily and global scopes read one durable spend ledger (SQLite by
default, PostgreSQL optional, the same pattern as the approval store), so the
trader, the shadow worker and the backend share one view of what was spent.
A scope with limit 0 is off. When any of them is exhausted the live engine
issues no model call and makes no new entry (exits and the risk session are
unaffected), the governed adapter refuses the call and the run ends without a
trade, and :func:`decision_block_reason` answers "no" for the hooks of the
shadow worker and approvals.

Configuration
=============

``LLM_REQUEST_BUDGET_USD``        per-request cost cap (default 2.00, 0 = off)
``LLM_REQUEST_BUDGET_TOKENS``     per-request token cap (default 2,000,000, 0 = off)
``LLM_DAILY_BUDGET_USD``          every tenant, per UTC day (0 = off; also the
                                  ``llm_daily_budget_usd`` gauge)
``LLM_TENANT_DAILY_BUDGET_USD``   per tenant per UTC day (0 = off)
``LLM_TENANT_DAILY_BUDGETS``      per-tenant overrides, ``live=5,alice=0.5``
``LLM_GLOBAL_MONTHLY_BUDGET_USD`` every tenant, per calendar month (0 = off)
``LLM_BUDGET_BACKEND``            ``sqlite`` (default) or ``postgres``
                                  (``MARKET_AGENT_POSTGRES_DSN``)
``LLM_BUDGET_DATABASE_PATH``      SQLite ledger (default
                                  ``runtime/llm_budget.sqlite3`` once any shared
                                  limit is set)
``LLM_LIVE_RESERVED_USD``         headroom of the daily and global scopes only
                                  the ``live`` tenant may use: every other
                                  tenant stops at limit minus this (default 0)
``LLM_BUDGET_UNFLUSHED_MAX_SECONDS`` how long spend the ledger did not accept
                                  may stay in memory before the process trips
                                  its hard stop (default 30)
``LLM_BUDGET_RESERVATION_TTL_SECONDS`` lifetime of a reservation that was never
                                  settled or released (default 600)

Admission reserves each call's projected cost (input estimate plus the
call's maximum output tokens at the policy price) atomically against the
tenant, daily and global scopes, so concurrent callers cannot together
overshoot a limit; the actual cost replaces the reservation when the call
returns. ``live``, ``shadow``, ``system`` and names starting with ``_`` are
reserved tenant names (:func:`is_reserved_tenant`).

Failure handling, all fail closed: spend the ledger does not accept is kept
in memory, counted in every check and retried; past
``LLM_BUDGET_UNFLUSHED_MAX_SECONDS`` the process stops new entries until it
is written. A configured ledger that cannot be opened refuses every call and
is retried with backoff (5 s doubling to 60 s). Metrics:
``llm_budget_ledger_errors_total{kind}``, ``llm_budget_unflushed_usd``,
``llm_budget_ledger_degraded``.

The ledger records spend whenever it is configured (a path, the Postgres
backend, or any shared limit); without one only the per-request cap applies.
Reconcile the ledger with the provider's invoice with
``python -m market_agent.ops.cost reconcile --invoice <export>``.

Prices: :func:`estimate_cost_usd` is the single place this package turns
usage into dollars; it prices every provider's models from
``config/model_policy.json`` through :mod:`market_agent.openai_usage`.
"""

from __future__ import annotations

import contextvars
import json
import logging
import os
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from market_agent.ops import rate_limit, trader_metrics

_logger = logging.getLogger("market_agent.ops.budget_ledger")

SCOPE_REQUEST = "request"
SCOPE_TENANT = "tenant"
SCOPE_DAILY = "daily"
SCOPE_GLOBAL = "global"
SCOPES = (SCOPE_REQUEST, SCOPE_TENANT, SCOPE_DAILY, SCOPE_GLOBAL)

LIVE_TENANT = "live"
SHADOW_TENANT = "shadow"
SYSTEM_TENANT = "system"
DEFAULT_TENANT = "default"
# Tenant names the system itself uses: no API principal may take one (M6).
RESERVED_TENANTS = frozenset({LIVE_TENANT, SHADOW_TENANT, SYSTEM_TENANT})
DEFAULT_UNFLUSHED_MAX_SECONDS = 30.0
DEFAULT_RESERVATION_TTL_SECONDS = 600.0
DEFAULT_LEDGER_PATH = "runtime/llm_budget.sqlite3"
DEFAULT_REQUEST_BUDGET_USD = 2.0
DEFAULT_REQUEST_BUDGET_TOKENS = 2_000_000
# Tokens charged to the projection for one image input (the live engine sends
# low-detail chart screenshots); text is counted at 4 characters per token.
IMAGE_INPUT_TOKEN_ESTIMATE = 1_000
_CHECK_CACHE_SECONDS = 1.0


class BudgetExhaustedError(RuntimeError):
    """A budget scope refused a model call or a decision."""

    def __init__(self, scope: str, message: str, *, limit_usd: float | None = None,
                 spent_usd: float | None = None) -> None:
        super().__init__(message)
        self.scope = scope
        self.limit_usd = limit_usd
        self.spent_usd = spent_usd


# --------------------------------------------------------------------------- prices


def estimate_cost_usd(model: str, usage: Mapping[str, Any], web_search_tool_calls: int = 0) -> float:
    """USD for one call's usage. The one price lookup of this package.

    Governed models (``gpt-5.6-*``) use the workflow table at the short band;
    other OpenAI models use the live estimator; every other model in the
    policy (Anthropic) is priced from its policy entry, cache reads and writes
    included. An unknown model costs 0 (the token cap still applies).
    """
    from market_agent.openai_usage import (
        WORKFLOW_MODEL_PRICING_USD_PER_1M,
        UsageTokens,
        estimate_openai_usage_cost,
        estimate_policy_usage_cost,
        estimate_workflow_usage_cost,
    )

    model = str(model or "")
    try:
        if model in WORKFLOW_MODEL_PRICING_USD_PER_1M:
            input_tokens = max(0, int(usage.get("input_tokens", 0) or 0))
            cached = min(input_tokens, max(0, int(usage.get("cached_input_tokens", 0) or 0)))
            return float(estimate_workflow_usage_cost(model, "short", UsageTokens(
                input_tokens=input_tokens, cached_input_tokens=cached,
                output_tokens=max(0, int(usage.get("output_tokens", 0) or 0)),
                web_search_tool_calls=max(0, int(web_search_tool_calls or 0)),
            )))
        estimate = estimate_openai_usage_cost(model=model, usage=dict(usage),
                                              web_search_tool_calls=web_search_tool_calls)
        if estimate.get("known"):
            return float(estimate.get("estimated_total_cost_usd", 0.0) or 0.0)
        return float(estimate_policy_usage_cost(model, usage) or 0.0)
    except Exception:
        return 0.0


def response_usage(response: Any) -> tuple[dict[str, Any], int]:
    """``(usage, web_search_tool_calls)`` of a Responses-API response (never raises)."""
    from market_agent.openai_usage import count_web_search_tool_calls, extract_response_usage

    try:
        return extract_response_usage(response), count_web_search_tool_calls(response)
    except Exception:
        return {}, 0


def response_cost_usd(model: str, response: Any) -> float:
    usage, searches = response_usage(response)
    return estimate_cost_usd(model, usage, searches)


def _text_tokens(value: Any, depth: int = 0) -> int:
    if depth > 12:
        return 0
    if isinstance(value, str):
        return len(value) // 4 + 1
    if isinstance(value, Mapping):
        if value.get("type") == "input_image":
            return IMAGE_INPUT_TOKEN_ESTIMATE
        total = 0
        for key, item in value.items():
            if key in {"image_url", "file_data"}:
                continue
            total += _text_tokens(item, depth + 1)
        return total
    if isinstance(value, (list, tuple)):
        return sum(_text_tokens(item, depth + 1) for item in value)
    return 0


def estimate_request_tokens(request_kwargs: Mapping[str, Any]) -> tuple[int, int]:
    """``(input_tokens, output_tokens)`` a request may use, for the pre-call projection.

    Text at 4 characters per token plus a fixed allowance per image; the
    output side is ``max_output_tokens`` when the request sets one, else 0.
    """
    input_tokens = _text_tokens(request_kwargs.get("input")) + _text_tokens(request_kwargs.get("instructions"))
    raw_output = request_kwargs.get("max_output_tokens")
    output_tokens = raw_output if isinstance(raw_output, int) and not isinstance(raw_output, bool) and raw_output > 0 else 0
    return input_tokens, output_tokens


# --------------------------------------------------------------------------- limits


def _env_float(source: Mapping[str, str], name: str, default: float) -> float:
    raw = str(source.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        _logger.warning("%s=%r is not a number; using %s", name, raw, default)
        return default
    return max(0.0, value) if value == value else default


def _parse_overrides(raw: str) -> dict[str, float]:
    result: dict[str, float] = {}
    for part in str(raw or "").split(","):
        name, sep, value = part.partition("=")
        if not sep or not name.strip():
            continue
        try:
            result[name.strip()] = max(0.0, float(value.strip()))
        except ValueError:
            _logger.warning("LLM_TENANT_DAILY_BUDGETS entry %r is not name=usd", part)
    return result


def is_reserved_tenant(name: str) -> bool:
    """True for the tenant names the system itself uses (``live``, ``shadow``,
    ``system``, anything starting with ``_``); no API principal may take one."""
    value = str(name or "").strip().lower()
    return value in RESERVED_TENANTS or value.startswith("_")


@dataclass(frozen=True)
class BudgetLimits:
    request_usd: float = DEFAULT_REQUEST_BUDGET_USD
    request_tokens: int = DEFAULT_REQUEST_BUDGET_TOKENS
    daily_usd: float = 0.0
    tenant_daily_usd: float = 0.0
    tenant_overrides: Mapping[str, float] = field(default_factory=dict)
    global_monthly_usd: float = 0.0
    # Headroom of the daily and global scopes only the live trader may use:
    # every other tenant stops at (limit - live_reserved_usd).
    live_reserved_usd: float = 0.0

    def tenant_limit(self, tenant: str) -> float:
        return float(self.tenant_overrides.get(tenant, self.tenant_daily_usd))

    def shared_limit(self, scope: str, tenant: str) -> tuple[float, float]:
        """``(configured, effective)`` limit of a shared scope for ``tenant`` (configured 0 = off)."""
        if scope == SCOPE_TENANT:
            limit = self.tenant_limit(tenant)
            return limit, limit
        limit = float(self.daily_usd if scope == SCOPE_DAILY else self.global_monthly_usd)
        if limit > 0 and tenant != LIVE_TENANT and self.live_reserved_usd > 0:
            return limit, max(0.0, limit - self.live_reserved_usd)
        return limit, limit

    @property
    def shared_limits_set(self) -> bool:
        return bool(self.daily_usd > 0 or self.tenant_daily_usd > 0 or self.global_monthly_usd > 0
                    or any(value > 0 for value in self.tenant_overrides.values()))

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "BudgetLimits":
        source = os.environ if env is None else env
        return cls(
            request_usd=_env_float(source, "LLM_REQUEST_BUDGET_USD", 2.0),
            request_tokens=int(_env_float(source, "LLM_REQUEST_BUDGET_TOKENS", 2_000_000)),
            daily_usd=_env_float(source, "LLM_DAILY_BUDGET_USD", 0.0),
            tenant_daily_usd=_env_float(source, "LLM_TENANT_DAILY_BUDGET_USD", 0.0),
            tenant_overrides=_parse_overrides(str(source.get("LLM_TENANT_DAILY_BUDGETS", "") or "")),
            global_monthly_usd=_env_float(source, "LLM_GLOBAL_MONTHLY_BUDGET_USD", 0.0),
            live_reserved_usd=_env_float(source, "LLM_LIVE_RESERVED_USD", 0.0),
        )


# --------------------------------------------------------------------------- request scope


class RequestBudget:
    """Per-request token and cost cap (thread-safe: the passive prefetch runs on worker threads).

    Admission reserves the call's projected tokens and cost, so concurrent
    calls of one request cannot together overshoot the cap; the charge after
    the call replaces the reservation with what was actually used.
    """

    def __init__(self, *, tenant: str = LIVE_TENANT, trace_id: str = "", usd_cap: float = DEFAULT_REQUEST_BUDGET_USD,
                 token_cap: int = DEFAULT_REQUEST_BUDGET_TOKENS, implicit: bool = False) -> None:
        self.tenant = str(tenant or DEFAULT_TENANT)
        self.trace_id = str(trace_id or "")
        self.request_id = uuid.uuid4().hex
        self.usd_cap = max(0.0, float(usd_cap or 0.0))
        self.token_cap = max(0, int(token_cap or 0))
        self.implicit = implicit
        self._lock = threading.Lock()
        self.cost_usd = 0.0
        self.tokens = 0
        self.reserved_usd = 0.0
        self.reserved_tokens = 0
        self.calls = 0
        self.refused = 0
        self.exhausted = False

    @classmethod
    def from_limits(cls, limits: BudgetLimits, **kwargs: Any) -> "RequestBudget":
        return cls(usd_cap=limits.request_usd, token_cap=limits.request_tokens, **kwargs)

    def admit(self, model: str, request_kwargs: Mapping[str, Any]) -> tuple[int, float]:
        """Reserve this call's projection; raise :class:`BudgetExhaustedError` when it would exceed the cap."""
        input_tokens, output_tokens = estimate_request_tokens(request_kwargs)
        projected_cost = estimate_cost_usd(model, {"input_tokens": input_tokens, "output_tokens": output_tokens})
        return self.reserve(input_tokens + output_tokens, projected_cost)

    def reserve(self, tokens: int, cost_usd: float) -> tuple[int, float]:
        tokens = max(0, int(tokens or 0))
        cost_usd = max(0.0, float(cost_usd or 0.0))
        with self._lock:
            tokens_after = self.tokens + self.reserved_tokens + tokens
            cost_after = self.cost_usd + self.reserved_usd + cost_usd
            reason = ""
            if self.exhausted:
                reason = "request budget already exhausted"
            elif self.token_cap and tokens_after > self.token_cap:
                reason = f"request would use {tokens_after} tokens, cap {self.token_cap}"
            elif self.usd_cap and cost_after > self.usd_cap:
                reason = f"request would cost ${cost_after:.4f}, cap ${self.usd_cap:.4f}"
            if reason:
                self.exhausted = True
                self.refused += 1
                raise BudgetExhaustedError(SCOPE_REQUEST, reason, limit_usd=self.usd_cap or None,
                                           spent_usd=self.cost_usd)
            self.reserved_tokens += tokens
            self.reserved_usd += cost_usd
        return tokens, cost_usd

    def _drop_hold(self, hold: Optional[tuple[int, float]]) -> None:
        if hold:
            self.reserved_tokens = max(0, self.reserved_tokens - int(hold[0]))
            self.reserved_usd = max(0.0, self.reserved_usd - float(hold[1]))

    def release(self, hold: Optional[tuple[int, float]]) -> None:
        with self._lock:
            self._drop_hold(hold)

    def charge(self, *, tokens: int, cost_usd: float, hold: Optional[tuple[int, float]] = None) -> None:
        with self._lock:
            self._drop_hold(hold)
            self.calls += 1
            self.tokens += max(0, int(tokens or 0))
            self.cost_usd += max(0.0, float(cost_usd or 0.0))
            remaining = max(0.0, self.usd_cap - self.cost_usd) if self.usd_cap else None
        if remaining is not None:
            trader_metrics.set_llm_budget_limit(SCOPE_REQUEST, self.usd_cap)
            trader_metrics.set_llm_budget_remaining(SCOPE_REQUEST, remaining)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {"request_id": self.request_id, "tenant": self.tenant, "trace_id": self.trace_id,
                    "cost_usd": self.cost_usd, "tokens": self.tokens, "calls": self.calls,
                    "refused": self.refused, "exhausted": self.exhausted,
                    "reserved_usd": self.reserved_usd, "reserved_tokens": self.reserved_tokens,
                    "usd_cap": self.usd_cap, "token_cap": self.token_cap}


_CURRENT_REQUEST: contextvars.ContextVar[Optional[RequestBudget]] = contextvars.ContextVar(
    "market_agent_llm_request_budget", default=None)
_CURRENT_TENANT: contextvars.ContextVar[str] = contextvars.ContextVar("market_agent_llm_tenant", default="")


def current_request() -> Optional[RequestBudget]:
    return _CURRENT_REQUEST.get()


def current_tenant(default: str = DEFAULT_TENANT) -> str:
    return _CURRENT_TENANT.get() or default


@contextmanager
def tenant_scope(tenant: str) -> Iterator[str]:
    """Bind the budget tenant (an API principal, ``live``, ``shadow``) for this context."""
    token = _CURRENT_TENANT.set(str(tenant or DEFAULT_TENANT))
    try:
        yield str(tenant or DEFAULT_TENANT)
    finally:
        _CURRENT_TENANT.reset(token)


@contextmanager
def request_scope(*, tenant: str = LIVE_TENANT, trace_id: str = "",
                  limits: Optional[BudgetLimits] = None) -> Iterator[RequestBudget]:
    """One request (decision): every model call inside shares one :class:`RequestBudget`."""
    budget = RequestBudget.from_limits(limits or BudgetLimits.from_env(), tenant=tenant, trace_id=trace_id)
    request_token = _CURRENT_REQUEST.set(budget)
    tenant_token = _CURRENT_TENANT.set(budget.tenant)
    try:
        yield budget
    finally:
        _CURRENT_TENANT.reset(tenant_token)
        _CURRENT_REQUEST.reset(request_token)
        _release_pending(budget)


# --------------------------------------------------------------------------- durable ledger


def utc_day(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).strftime("%Y-%m-%d")


def utc_month(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).strftime("%Y-%m")


def budget_period(scope: str, epoch: float) -> tuple[str, float]:
    """``(period key, epoch of the next boundary)`` of the UTC day, or month for the global scope."""
    moment = datetime.fromtimestamp(float(epoch), tz=timezone.utc)
    if scope == SCOPE_GLOBAL:
        year, month = (moment.year + 1, 1) if moment.month == 12 else (moment.year, moment.month + 1)
        boundary = datetime(year, month, 1, tzinfo=timezone.utc)
        return f"{scope}:{moment:%Y-%m}", boundary.timestamp()
    start = datetime(moment.year, moment.month, moment.day, tzinfo=timezone.utc)
    return f"{scope}:{moment:%Y-%m-%d}", start.timestamp() + 86_400.0


@dataclass(frozen=True)
class SpendEntry:
    cost_usd: float
    model: str
    tenant: str = DEFAULT_TENANT
    path: str = "live"
    agent: str = ""
    trace_id: str = ""
    request_id: str = ""
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    web_search_calls: int = 0
    recorded_at: float = field(default_factory=time.time)
    entry_id: str = field(default_factory=lambda: uuid.uuid4().hex)


_SPEND_COLUMNS = ("entry_id", "recorded_at", "day", "month", "tenant", "path", "agent", "model", "trace_id",
                  "request_id", "input_tokens", "cached_input_tokens", "output_tokens", "web_search_calls",
                  "cost_usd")
_SHARED_SCOPES = ((SCOPE_GLOBAL, "month=?"), (SCOPE_DAILY, "day=?"), (SCOPE_TENANT, "day=? AND tenant=?"))
ScopeTotals = dict[str, tuple[float, float]]  # scope -> (spent, reserved)


class SpendLedger:
    """Shared SQL behaviour; subclasses supply the connection and dialect.

    Besides the spend rows the ledger holds open reservations (the projected
    cost of calls in flight). :meth:`reserve` checks the limits and inserts a
    reservation in one transaction that holds the ledger's write lock
    (``BEGIN IMMEDIATE`` on SQLite, a ``FOR UPDATE`` row lock on PostgreSQL),
    so concurrent callers in any process cannot together overshoot a limit.
    Reservations past their expiry are deleted by the next transaction.
    """

    def __init__(self, factory: Callable[[], Any], *, postgres: bool) -> None:
        self._factory = factory
        self._postgres = postgres
        with self._transaction() as cursor:
            cursor.execute("""CREATE TABLE IF NOT EXISTS market_agent_llm_spend (
                entry_id TEXT PRIMARY KEY, recorded_at DOUBLE PRECISION NOT NULL, day TEXT NOT NULL,
                month TEXT NOT NULL, tenant TEXT NOT NULL, path TEXT NOT NULL, agent TEXT NOT NULL,
                model TEXT NOT NULL, trace_id TEXT NOT NULL, request_id TEXT NOT NULL,
                input_tokens BIGINT NOT NULL, cached_input_tokens BIGINT NOT NULL, output_tokens BIGINT NOT NULL,
                web_search_calls BIGINT NOT NULL, cost_usd DOUBLE PRECISION NOT NULL)""")
            cursor.execute("CREATE INDEX IF NOT EXISTS market_agent_llm_spend_day ON market_agent_llm_spend(day, tenant)")
            cursor.execute("CREATE INDEX IF NOT EXISTS market_agent_llm_spend_month ON market_agent_llm_spend(month)")
            cursor.execute("CREATE INDEX IF NOT EXISTS market_agent_llm_spend_trace ON market_agent_llm_spend(trace_id)")
            cursor.execute("""CREATE TABLE IF NOT EXISTS market_agent_llm_reservation (
                reservation_id TEXT PRIMARY KEY, created_at DOUBLE PRECISION NOT NULL,
                expires_at DOUBLE PRECISION NOT NULL, day TEXT NOT NULL, month TEXT NOT NULL, tenant TEXT NOT NULL,
                model TEXT NOT NULL, cost_usd DOUBLE PRECISION NOT NULL)""")
            cursor.execute("CREATE INDEX IF NOT EXISTS market_agent_llm_reservation_expiry "
                           "ON market_agent_llm_reservation(expires_at)")
            cursor.execute("CREATE TABLE IF NOT EXISTS market_agent_llm_budget_lock (name TEXT PRIMARY KEY)")
            cursor.execute("INSERT INTO market_agent_llm_budget_lock (name) VALUES ('shared') "
                           "ON CONFLICT(name) DO NOTHING")

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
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

    def _execute(self, cursor: Any, sql: str, values: tuple = ()) -> None:
        cursor.execute(sql.replace("?", "%s") if self._postgres else sql, values)

    def _lock_shared(self, cursor: Any) -> None:
        """Serialize reservations (SQLite's ``BEGIN IMMEDIATE`` already holds the write lock)."""
        if self._postgres:
            self._execute(cursor, "SELECT name FROM market_agent_llm_budget_lock WHERE name=? FOR UPDATE", ("shared",))
            cursor.fetchall()

    def _insert(self, cursor: Any, entry: SpendEntry) -> None:
        values = (entry.entry_id, float(entry.recorded_at), utc_day(entry.recorded_at), utc_month(entry.recorded_at),
                  str(entry.tenant or DEFAULT_TENANT)[:128], str(entry.path or "")[:32], str(entry.agent or "")[:80],
                  str(entry.model or "unknown")[:120], str(entry.trace_id or "")[:128],
                  str(entry.request_id or "")[:64], max(0, int(entry.input_tokens)),
                  max(0, int(entry.cached_input_tokens)), max(0, int(entry.output_tokens)),
                  max(0, int(entry.web_search_calls)), max(0.0, float(entry.cost_usd)))
        self._execute(cursor, "INSERT INTO market_agent_llm_spend (" + ",".join(_SPEND_COLUMNS) + ") VALUES ("
                      + ",".join("?" for _ in _SPEND_COLUMNS) + ") ON CONFLICT(entry_id) DO NOTHING", values)

    def record(self, entry: SpendEntry) -> SpendEntry:
        """Write one spend row (idempotent by ``entry_id``, so a retried flush never double counts)."""
        with self._transaction() as cursor:
            self._insert(cursor, entry)
        return entry

    def _scope_totals(self, cursor: Any, *, day: str, month: str, tenant: str, now: float) -> ScopeTotals:
        self._execute(cursor, "DELETE FROM market_agent_llm_reservation WHERE expires_at<?", (float(now),))
        totals: ScopeTotals = {}
        for scope, clause in _SHARED_SCOPES:
            values: tuple = (month,) if scope == SCOPE_GLOBAL else (day,) if scope == SCOPE_DAILY else (day, tenant)
            self._execute(cursor, "SELECT COALESCE(SUM(cost_usd), 0) FROM market_agent_llm_spend WHERE " + clause,
                          values)
            row = cursor.fetchone()
            spent = float(row[0] or 0.0) if row else 0.0
            self._execute(cursor, "SELECT COALESCE(SUM(cost_usd), 0) FROM market_agent_llm_reservation WHERE "
                          + clause, values)
            row = cursor.fetchone()
            totals[scope] = (spent, float(row[0] or 0.0) if row else 0.0)
        return totals

    def shared_totals(self, *, day: str, month: str, tenant: str, now: float) -> ScopeTotals:
        """``{scope: (spent, reserved)}`` for the global, daily and tenant scopes."""
        with self._transaction() as cursor:
            return self._scope_totals(cursor, day=day, month=month, tenant=tenant, now=now)

    def reserve(self, *, tenant: str, model: str, cost_usd: float, now: float, ttl_seconds: float,
                decide: Callable[[ScopeTotals], str]) -> tuple[str, str]:
        """Atomically: ``decide(totals)``; when it returns ``""`` insert a reservation.

        Returns ``(reservation_id, "")`` or ``("", refusal reason)``. A zero
        cost is checked but not stored (the id is then ``""`` too).
        """
        with self._transaction() as cursor:
            self._lock_shared(cursor)
            totals = self._scope_totals(cursor, day=utc_day(now), month=utc_month(now), tenant=tenant, now=now)
            reason = decide(totals)
            if reason:
                return "", reason
            if cost_usd <= 0:
                return "", ""
            reservation_id = uuid.uuid4().hex
            self._execute(cursor, "INSERT INTO market_agent_llm_reservation (reservation_id, created_at, expires_at, "
                          "day, month, tenant, model, cost_usd) VALUES (?,?,?,?,?,?,?,?)",
                          (reservation_id, float(now), float(now) + max(1.0, float(ttl_seconds)), utc_day(now),
                           utc_month(now), str(tenant)[:128], str(model or "unknown")[:120], float(cost_usd)))
            return reservation_id, ""

    def settle(self, reservation_id: str, entry: SpendEntry) -> None:
        """Replace a reservation with the call's actual spend, in one transaction."""
        with self._transaction() as cursor:
            if reservation_id:
                self._execute(cursor, "DELETE FROM market_agent_llm_reservation WHERE reservation_id=?",
                              (reservation_id,))
            self._insert(cursor, entry)

    def release(self, reservation_id: str) -> None:
        if not reservation_id:
            return
        with self._transaction() as cursor:
            self._execute(cursor, "DELETE FROM market_agent_llm_reservation WHERE reservation_id=?", (reservation_id,))

    def reserved_cost(self, *, now: Optional[float] = None) -> float:
        with self._transaction() as cursor:
            self._execute(cursor, "SELECT COALESCE(SUM(cost_usd), 0) FROM market_agent_llm_reservation "
                          "WHERE expires_at>=?", (float(time.time() if now is None else now),))
            row = cursor.fetchone()
        return float(row[0] or 0.0) if row else 0.0

    def total_cost(self, *, day: str | None = None, month: str | None = None, tenant: str | None = None) -> float:
        clauses, values = [], []
        for column, value in (("day", day), ("month", month), ("tenant", tenant)):
            if value is not None:
                clauses.append(f"{column}=?")
                values.append(value)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._transaction() as cursor:
            self._execute(cursor, "SELECT COALESCE(SUM(cost_usd), 0) FROM market_agent_llm_spend" + where,
                          tuple(values))
            row = cursor.fetchone()
        return float(row[0] or 0.0) if row else 0.0

    def daily_totals(self, *, start_day: str | None = None, end_day: str | None = None) -> list[dict[str, Any]]:
        """Spend per UTC day and model: ``{day, model, cost_usd, input_tokens, output_tokens, calls}``."""
        clauses, values = [], []
        if start_day:
            clauses.append("day>=?")
            values.append(start_day)
        if end_day:
            clauses.append("day<=?")
            values.append(end_day)
        where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._transaction() as cursor:
            self._execute(cursor, "SELECT day, model, SUM(cost_usd), SUM(input_tokens), SUM(output_tokens), COUNT(*) "
                          "FROM market_agent_llm_spend" + where + " GROUP BY day, model ORDER BY day, model",
                          tuple(values))
            rows = cursor.fetchall()
        return [{"day": str(row[0]), "model": str(row[1]), "cost_usd": float(row[2] or 0.0),
                 "input_tokens": int(row[3] or 0), "output_tokens": int(row[4] or 0), "calls": int(row[5] or 0)}
                for row in rows]

    def entries(self, *, trace_id: str | None = None, limit: int = 10_000) -> list[dict[str, Any]]:
        where, values = ("", ()) if trace_id is None else (" WHERE trace_id=?", (trace_id,))
        with self._transaction() as cursor:
            self._execute(cursor, "SELECT " + ",".join(_SPEND_COLUMNS) + " FROM market_agent_llm_spend" + where
                          + " ORDER BY recorded_at LIMIT " + str(max(1, int(limit))), values)
            rows = cursor.fetchall()
        return [dict(zip(_SPEND_COLUMNS, row)) for row in rows]


class SqliteSpendLedger(SpendLedger):
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(self.path) == ":memory:":
            raise ValueError("the spend ledger needs a durable SQLite file")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
        finally:
            connection.close()
        super().__init__(lambda: sqlite3.connect(self.path, timeout=30), postgres=False)


class PostgresSpendLedger(SpendLedger):
    def __init__(self, connection_factory: Callable[[], Any]) -> None:
        super().__init__(connection_factory, postgres=True)


def ledger_from_environment(env: Optional[Mapping[str, str]] = None, *,
                            limits: Optional[BudgetLimits] = None) -> Optional[SpendLedger]:
    """The configured spend ledger, or ``None`` when neither a ledger nor a shared limit is configured."""
    source = os.environ if env is None else env
    backend = str(source.get("LLM_BUDGET_BACKEND", "") or "").strip().lower()
    if backend == "postgres":
        from market_agent.execution.key_custody import secret_from_environment

        dsn = secret_from_environment(source, "MARKET_AGENT_POSTGRES_DSN", "MARKET_AGENT_POSTGRES_DSN_FILE")
        if not dsn:
            raise ValueError("LLM_BUDGET_BACKEND=postgres requires MARKET_AGENT_POSTGRES_DSN(_FILE)")
        import psycopg

        return PostgresSpendLedger(lambda: psycopg.connect(dsn))
    if backend not in ("", "sqlite"):
        raise ValueError("LLM_BUDGET_BACKEND must be sqlite or postgres")
    path = str(source.get("LLM_BUDGET_DATABASE_PATH", "") or "").strip()
    resolved = limits or BudgetLimits.from_env(source)
    if not path and resolved.shared_limits_set:
        path = DEFAULT_LEDGER_PATH
    return SqliteSpendLedger(path) if path else None


# --------------------------------------------------------------------------- shared budget


@dataclass(frozen=True)
class BudgetVerdict:
    allowed: bool
    scope: str = ""
    reason: str = ""
    remaining: Mapping[str, float] = field(default_factory=dict)


class SharedBudget:
    """Tenant, daily and global scopes over one :class:`SpendLedger`.

    Spend that the ledger does not accept is kept in memory: it counts in
    every check and reservation of this process and is written again on each
    later operation (writes are idempotent). When it stays unwritten for
    longer than ``LLM_BUDGET_UNFLUSHED_MAX_SECONDS`` the process trips a hard
    stop (every check refuses: no model call, no new entry; exits and the
    risk session are unaffected) that lifts once the spend is written.
    """

    def __init__(self, ledger: SpendLedger, limits: Optional[BudgetLimits] = None, *,
                 clock: Callable[[], float] = time.time, env: Optional[Mapping[str, str]] = None,
                 unflushed_max_seconds: Optional[float] = None,
                 reservation_ttl_seconds: Optional[float] = None) -> None:
        source = os.environ if env is None else env
        self.ledger: Any = ledger
        self.limits = limits or BudgetLimits.from_env(source)
        self._clock = clock
        self.unflushed_max_seconds = float(
            _env_float(source, "LLM_BUDGET_UNFLUSHED_MAX_SECONDS", DEFAULT_UNFLUSHED_MAX_SECONDS)
            if unflushed_max_seconds is None else max(0.0, unflushed_max_seconds))
        self.reservation_ttl_seconds = float(
            _env_float(source, "LLM_BUDGET_RESERVATION_TTL_SECONDS", DEFAULT_RESERVATION_TTL_SECONDS)
            if reservation_ttl_seconds is None else max(1.0, reservation_ttl_seconds))
        self._init_buffer()

    def _init_buffer(self) -> None:
        self._buffer_lock = threading.RLock()
        self._unflushed: list[SpendEntry] = []
        self._stale_reservations: list[str] = []
        self._unflushed_since: Optional[float] = None
        self.hard_stop_reason = ""

    # ------------------------------------------------------------ unflushed spend

    @property
    def unflushed_usd(self) -> float:
        with self._buffer_lock:
            return float(sum(max(0.0, float(entry.cost_usd)) for entry in self._unflushed))

    def unflushed_entries(self) -> list[SpendEntry]:
        with self._buffer_lock:
            return list(self._unflushed)

    def buffer(self, entry: SpendEntry, error: Optional[BaseException] = None) -> None:
        """Keep ``entry`` in memory until the ledger accepts it (counted in every check meanwhile)."""
        with self._buffer_lock:
            if all(item.entry_id != entry.entry_id for item in self._unflushed):
                self._unflushed.append(entry)
        if error is not None:
            self._note_write_failure(error)
        trader_metrics.set_llm_budget_unflushed(self.unflushed_usd)

    def _note_write_failure(self, error: BaseException) -> None:
        trader_metrics.record_llm_budget_ledger_error("write")
        now = _monotonic()
        tripped = ""
        with self._buffer_lock:
            if not self._unflushed:
                return
            if self._unflushed_since is None:
                self._unflushed_since = now
            held = now - self._unflushed_since
            if not self.hard_stop_reason and held >= self.unflushed_max_seconds:
                self.hard_stop_reason = (f"model spend not persisted for {held:.0f}s "
                                         f"(${self.unflushed_usd:.4f} unflushed): ledger hard stop")
                tripped = self.hard_stop_reason
        _logger.error("model spend not recorded (kept in memory, $%.4f unflushed): %s: %s",
                      self.unflushed_usd, type(error).__name__, error)
        if tripped:
            _logger.critical("budget hard stop: %s; no new entries until the ledger accepts the spend", tripped)
            trader_metrics.set_llm_budget_ledger_degraded(True)

    def flush(self) -> bool:
        """Write buffered spend to the ledger; True when nothing is left unflushed."""
        with self._buffer_lock:
            pending = list(self._unflushed)
        if not pending:
            return True
        written: set[str] = set()
        error: Optional[BaseException] = None
        for entry in pending:
            try:
                self.ledger.record(entry)
            except Exception as exc:  # noqa: BLE001 - kept and retried
                error = exc
                break
            written.add(entry.entry_id)
        with self._buffer_lock:
            self._unflushed = [entry for entry in self._unflushed if entry.entry_id not in written]
            remaining = bool(self._unflushed)
            recovered = not remaining and bool(self.hard_stop_reason)
            stale = [] if remaining else list(self._stale_reservations)
            if not remaining:
                self._unflushed_since = None
                self.hard_stop_reason = ""
                self._stale_reservations.clear()
        if error is not None:
            self._note_write_failure(error)
        for reservation_id in stale:
            self.release(reservation_id)
        if recovered:
            _logger.warning("model spend ledger accepted the buffered spend; budget hard stop lifted")
            trader_metrics.set_llm_budget_ledger_degraded(False)
        trader_metrics.set_llm_budget_unflushed(self.unflushed_usd)
        return not remaining

    def _pending(self, *, day: str, month: str, tenant: str) -> dict[str, float]:
        entries = self.unflushed_entries()
        return {
            SCOPE_GLOBAL: sum(e.cost_usd for e in entries if utc_month(e.recorded_at) == month),
            SCOPE_DAILY: sum(e.cost_usd for e in entries if utc_day(e.recorded_at) == day),
            SCOPE_TENANT: sum(e.cost_usd for e in entries if utc_day(e.recorded_at) == day and e.tenant == tenant),
        }

    # ------------------------------------------------------------ checks

    def _verdict(self, tenant: str, totals: ScopeTotals, pending: Mapping[str, float], *, day: str, month: str,
                 projected_usd: float = 0.0) -> BudgetVerdict:
        remaining: dict[str, float] = {}
        exhausted: list[tuple[str, str]] = []
        labels = {SCOPE_GLOBAL: f"global monthly budget ({month})", SCOPE_DAILY: f"daily budget ({day})",
                  SCOPE_TENANT: f"tenant {tenant!r} daily budget ({day})"}
        for scope in (SCOPE_GLOBAL, SCOPE_DAILY, SCOPE_TENANT):
            limit, effective = self.limits.shared_limit(scope, tenant)
            if limit <= 0:
                continue
            spent, reserved = totals.get(scope, (0.0, 0.0))
            spent += float(pending.get(scope, 0.0))
            used = spent + reserved
            left = max(0.0, limit - used)
            remaining[scope] = left
            trader_metrics.set_llm_budget_limit(scope, limit)
            trader_metrics.set_llm_budget_remaining(scope, left)
            held_back = "" if effective >= limit else f" (${limit - effective:.4f} held back for the live trader)"
            if used >= effective:
                exhausted.append((scope, f"{labels[scope]} exhausted: spent ${spent:.4f} + reserved "
                                         f"${reserved:.4f} of ${effective:.4f}{held_back}"))
            elif projected_usd > 0 and used + projected_usd > effective:
                exhausted.append((scope, f"{labels[scope]} would be exceeded: spent ${spent:.4f} + reserved "
                                         f"${reserved:.4f} + projected ${projected_usd:.4f} > "
                                         f"${effective:.4f}{held_back}"))
        if exhausted:
            scope, reason = exhausted[0]
            return BudgetVerdict(False, scope, reason, remaining)
        return BudgetVerdict(True, "", "", remaining)

    def check(self, tenant: str) -> BudgetVerdict:
        """Whether a new call or decision for ``tenant`` may start. Exports the remaining gauges."""
        now = self._clock()
        day, month = utc_day(now), utc_month(now)
        tenant = str(tenant or DEFAULT_TENANT)
        self.flush()
        if self.hard_stop_reason:
            return BudgetVerdict(False, SCOPE_GLOBAL, self.hard_stop_reason)
        totals = self.ledger.shared_totals(day=day, month=month, tenant=tenant, now=now)
        return self._verdict(tenant, totals, self._pending(day=day, month=month, tenant=tenant), day=day, month=month)

    def reserve(self, tenant: str, *, cost_usd: float, model: str = "") -> str:
        """Reserve ``cost_usd`` (a call's projected cost) against every shared scope, atomically.

        Returns the reservation id (``""`` when nothing needed storing) or
        raises :class:`BudgetExhaustedError`; a ledger that cannot answer
        refuses (fail closed). Settle with :meth:`settle`, or :meth:`release`.
        """
        tenant = str(tenant or DEFAULT_TENANT)
        self.flush()
        if self.hard_stop_reason:
            raise BudgetExhaustedError(SCOPE_GLOBAL, self.hard_stop_reason)
        if not self.limits.shared_limits_set:
            return ""
        now = self._clock()
        day, month = utc_day(now), utc_month(now)
        pending = self._pending(day=day, month=month, tenant=tenant)
        projected = max(0.0, float(cost_usd or 0.0))
        verdicts: list[BudgetVerdict] = []

        def decide(totals: ScopeTotals) -> str:
            verdict = self._verdict(tenant, totals, pending, day=day, month=month, projected_usd=projected)
            verdicts.append(verdict)
            return "" if verdict.allowed else (verdict.reason or "budget exhausted")

        try:
            reservation_id, reason = self.ledger.reserve(tenant=tenant, model=model, cost_usd=projected, now=now,
                                                         ttl_seconds=self.reservation_ttl_seconds, decide=decide)
        except Exception as exc:  # noqa: BLE001 - fail closed
            trader_metrics.record_llm_budget_ledger_error("reserve")
            _logger.error("model budget reservation failed: %s: %s", type(exc).__name__, exc)
            raise BudgetExhaustedError(SCOPE_GLOBAL, f"budget ledger unavailable: {type(exc).__name__}") from exc
        if reason:
            raise BudgetExhaustedError(verdicts[-1].scope if verdicts else SCOPE_GLOBAL, reason)
        return str(reservation_id or "")

    def settle(self, reservation_id: str, entry: SpendEntry) -> None:
        """Replace the reservation with the call's actual spend (never raises; buffered on failure)."""
        if not self.flush():
            self._defer_release(reservation_id)
            self.buffer(entry)
            return
        try:
            self.ledger.settle(reservation_id, entry)
        except Exception as exc:  # noqa: BLE001 - kept in memory and retried
            self._defer_release(reservation_id)
            self.buffer(entry, exc)

    def _defer_release(self, reservation_id: str) -> None:
        if reservation_id:
            with self._buffer_lock:
                self._stale_reservations.append(reservation_id)

    def release(self, reservation_id: str) -> None:
        """Drop a reservation of a call that failed (never raises; an unreleased one expires)."""
        if not reservation_id:
            return
        try:
            self.ledger.release(reservation_id)
        except Exception as exc:  # noqa: BLE001 - expires after the TTL
            trader_metrics.record_llm_budget_ledger_error("release")
            _logger.warning("model budget reservation not released (expires): %s: %s", type(exc).__name__, exc)

    def record(self, entry: SpendEntry) -> None:
        """Record spend without a reservation (never raises; buffered on failure)."""
        self.buffer(entry)
        self.flush()


class _UnavailableBudget(SharedBudget):
    """Configured ledger that cannot be opened: fail closed for every scope until it opens.

    :func:`default_budget` retries opening it with backoff; spend recorded
    meanwhile is buffered and handed to the ledger once it opens.
    """

    def __init__(self, error: str, *, backoff: float = 0.0, retry_at: float = 0.0) -> None:  # noqa: D107
        self.ledger = None
        self.limits = BudgetLimits()
        self._clock = time.time
        self.unflushed_max_seconds = DEFAULT_UNFLUSHED_MAX_SECONDS
        self.reservation_ttl_seconds = DEFAULT_RESERVATION_TTL_SECONDS
        self._init_buffer()
        self.error = error
        self.backoff = backoff
        self.retry_at = retry_at

    def flush(self) -> bool:
        return not self.unflushed_entries()

    def check(self, tenant: str) -> BudgetVerdict:
        return BudgetVerdict(False, SCOPE_GLOBAL, f"budget ledger unavailable: {self.error}")

    def reserve(self, tenant: str, *, cost_usd: float, model: str = "") -> str:
        raise BudgetExhaustedError(SCOPE_GLOBAL, f"budget ledger unavailable: {self.error}")

    def settle(self, reservation_id: str, entry: SpendEntry) -> None:
        self.buffer(entry)

    def release(self, reservation_id: str) -> None:
        return None

    def record(self, entry: SpendEntry) -> None:
        self.buffer(entry)


_DEFAULT_LOCK = threading.Lock()
_DEFAULT: dict[str, Any] = {}
_UNSET = object()
_OVERRIDE: list[Any] = [_UNSET]
_ENV_KEYS = ("LLM_BUDGET_BACKEND", "LLM_BUDGET_DATABASE_PATH", "MARKET_AGENT_POSTGRES_DSN", "LLM_DAILY_BUDGET_USD",
             "LLM_TENANT_DAILY_BUDGET_USD", "LLM_TENANT_DAILY_BUDGETS", "LLM_GLOBAL_MONTHLY_BUDGET_USD",
             "LLM_LIVE_RESERVED_USD", "LLM_BUDGET_UNFLUSHED_MAX_SECONDS", "LLM_BUDGET_RESERVATION_TTL_SECONDS")
# Opening a configured ledger that failed is retried after 5 s, doubling to 60 s.
LEDGER_RETRY_INITIAL_SECONDS = 5.0
LEDGER_RETRY_MAX_SECONDS = 60.0
_monotonic = time.monotonic


def _open_default(previous: Any) -> Optional[SharedBudget]:
    """Open the environment's budget; on failure an :class:`_UnavailableBudget` that retries with backoff."""
    carried = previous.unflushed_entries() if isinstance(previous, SharedBudget) else []
    try:
        limits = BudgetLimits.from_env()
        ledger = ledger_from_environment(limits=limits)
        budget = SharedBudget(ledger, limits) if ledger is not None else None
    except Exception as exc:
        # A configured but unusable ledger must not let spend through unmetered.
        if isinstance(previous, _UnavailableBudget) and previous.backoff > 0:
            backoff = min(LEDGER_RETRY_MAX_SECONDS, previous.backoff * 2)
        else:
            backoff = LEDGER_RETRY_INITIAL_SECONDS
        _logger.error("model budget ledger unavailable (retry in %.0fs): %s: %s", backoff, type(exc).__name__, exc)
        trader_metrics.record_llm_budget_ledger_error("open")
        trader_metrics.set_llm_budget_ledger_degraded(True)
        unavailable = _UnavailableBudget(f"{type(exc).__name__}: {exc}", backoff=backoff,
                                         retry_at=_monotonic() + backoff)
        for entry in carried:
            unavailable.buffer(entry)
        return unavailable
    if isinstance(previous, _UnavailableBudget):
        _logger.warning("model budget ledger is available again")
    trader_metrics.set_llm_budget_ledger_degraded(False)
    if budget is not None:
        for entry in carried:
            budget.buffer(entry)
        budget.flush()
    elif carried:
        _logger.warning("no model budget ledger is configured any more; $%.4f of buffered spend dropped",
                        sum(entry.cost_usd for entry in carried))
    return budget


def default_budget() -> Optional[SharedBudget]:
    """The process's shared budget from the environment (``None`` when no ledger is configured).

    Rebuilt when the relevant variables change; a ledger that failed to open
    fails closed and is retried with backoff (5 s doubling to 60 s), so a
    transient outage recovers on its own. :func:`set_default_budget`
    overrides it (hosts, tests).
    """
    if _OVERRIDE[0] is not _UNSET:
        override: Optional[SharedBudget] = _OVERRIDE[0]
        return override
    signature = tuple(str(os.environ.get(name, "") or "") for name in _ENV_KEYS)
    with _DEFAULT_LOCK:
        cached = _DEFAULT.get("budget")
        if _DEFAULT.get("signature") != signature or (
                isinstance(cached, _UnavailableBudget) and _monotonic() >= cached.retry_at):
            _DEFAULT.update(signature=signature, budget=_open_default(cached))
        current: Optional[SharedBudget] = _DEFAULT.get("budget")
        return current


def set_default_budget(budget: Any = _UNSET) -> None:
    """Install ``budget`` (a :class:`SharedBudget` or ``None`` for off) as the process default; no argument restores the environment."""
    with _DEFAULT_LOCK:
        _OVERRIDE[0] = budget
        _DEFAULT.clear()


def _refuse(scope: str) -> None:
    trader_metrics.record_llm_budget_exhausted(scope)


def check_shared(tenant: str) -> BudgetVerdict:
    """The shared scopes' verdict for ``tenant`` (always allowed when no ledger is configured)."""
    budget = default_budget()
    if budget is None:
        return BudgetVerdict(True)
    try:
        return budget.check(tenant)
    except Exception as exc:
        trader_metrics.record_llm_budget_ledger_error("check")
        _logger.error("model budget check failed: %s: %s", type(exc).__name__, exc)
        return BudgetVerdict(False, SCOPE_GLOBAL, f"budget check failed: {type(exc).__name__}")


def record_spend(entry: SpendEntry) -> None:
    """Write one call's spend to the shared ledger when one is configured (never raises).

    Spend the ledger does not accept stays in memory, counts in every check
    and is written again later (see :class:`SharedBudget`).
    """
    budget = default_budget()
    if budget is None:
        return
    try:
        budget.record(entry)
    except Exception as exc:
        try:
            budget.buffer(entry, exc)
        except Exception:  # noqa: BLE001 - never raise from accounting
            _logger.error("model spend not recorded: %s: %s", type(exc).__name__, exc)


# --------------------------------------------------------------------------- hooks


def decision_block_reason(tenant: Optional[str] = None, *, record: bool = True) -> str:
    """``""`` when a new decision for ``tenant`` may start, else ``budget_exhausted:<scope>``.

    The hard stop for callers that start decisions: the live loop, the shadow
    worker (``tenant="shadow"``) and approvals. Counts and logs the refusal
    unless ``record`` is False (a caller that counts once per budget period).
    """
    verdict = check_shared(tenant or current_tenant())
    if verdict.allowed:
        return ""
    if record:
        _refuse(verdict.scope)
        _logger.warning("budget hard stop (%s): %s", verdict.scope, verdict.reason)
    return f"budget_exhausted:{verdict.scope}"


def record_refusal(scope: str, reason: str = "") -> None:
    """Count and log one refusal by ``scope`` (for callers that check with ``record=False``)."""
    _refuse(scope)
    _logger.warning("budget hard stop (%s)%s", scope, f": {reason}" if reason else "")


def assert_decision_allowed(tenant: Optional[str] = None) -> None:
    reason = decision_block_reason(tenant)
    if reason:
        raise BudgetExhaustedError(reason.split(":", 1)[1], reason)


_USE_CURRENT_REQUEST: Any = object()


@dataclass
class CallAdmission:
    """One admitted model call: its request-scope hold and its shared-scope reservation.

    Exactly one of :meth:`settle` (the call returned usage) or
    :meth:`release` (it failed before using anything) ends it.
    """

    model: str
    tenant: str
    path: str = "live"
    agent: str = ""
    trace_id: str = ""
    request: Optional[RequestBudget] = None
    request_hold: tuple[int, float] = (0, 0.0)
    shared: Optional[SharedBudget] = None
    reservation_id: str = ""
    projected_usd: float = 0.0
    closed: bool = False

    def release(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.request is not None:
            self.request.release(self.request_hold)
        if self.shared is not None:
            self.shared.release(self.reservation_id)

    def settle(self, *, usage: Mapping[str, Any], web_search_calls: int = 0,
               cost_usd: Optional[float] = None, model: Optional[str] = None) -> float:
        """Charge what the call used; returns its USD cost."""
        if self.closed:
            return 0.0
        self.closed = True
        priced_model = str(model or self.model)
        cost = estimate_cost_usd(priced_model, usage, web_search_calls) if cost_usd is None else max(0.0, cost_usd)
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        if self.request is not None:
            self.request.charge(tokens=input_tokens + output_tokens, cost_usd=cost, hold=self.request_hold)
        from market_agent.ops import structured_logging

        entry = SpendEntry(
            cost_usd=cost, model=priced_model, tenant=self.tenant, path=self.path, agent=self.agent,
            trace_id=self.trace_id or structured_logging.get_trace_id(),
            request_id=self.request.request_id if self.request is not None else "",
            input_tokens=input_tokens, cached_input_tokens=int(usage.get("cached_input_tokens", 0) or 0),
            output_tokens=output_tokens, web_search_calls=max(0, int(web_search_calls or 0)),
        )
        if self.shared is not None:
            self.shared.settle(self.reservation_id, entry)
        else:
            record_spend(entry)
        return cost


def admit_call(*, model: str, input_tokens: int = 0, output_tokens: int = 0, tenant: Optional[str] = None,
               path: str = "live", agent: str = "", trace_id: str = "", request: Any = _USE_CURRENT_REQUEST,
               projected_usd: Optional[float] = None) -> CallAdmission:
    """Admit one model call of any provider. Raises :class:`BudgetExhaustedError` (counted).

    The projected cost (``input_tokens`` plus the call's maximum output
    tokens, at the model's policy price, or ``projected_usd``) is reserved
    atomically against the tenant, daily and global scopes and held against
    the request scope (``request``: default the current :func:`request_scope`;
    ``None`` for none) until the call settles or is released.
    """
    if request is _USE_CURRENT_REQUEST:
        request = current_request()
    tenant_name = str(tenant or (request.tenant if request is not None else current_tenant(LIVE_TENANT)))
    tokens = max(0, int(input_tokens or 0)) + max(0, int(output_tokens or 0))
    projected = (estimate_cost_usd(model, {"input_tokens": input_tokens, "output_tokens": output_tokens})
                 if projected_usd is None else max(0.0, float(projected_usd or 0.0)))
    shared = default_budget()
    reservation_id = ""
    if shared is not None:
        try:
            reservation_id = shared.reserve(tenant_name, cost_usd=projected, model=model)
        except BudgetExhaustedError as exc:
            _refuse(exc.scope)
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            _refuse(SCOPE_GLOBAL)
            raise BudgetExhaustedError(SCOPE_GLOBAL, f"budget check failed: {type(exc).__name__}") from exc
    hold: tuple[int, float] = (0, 0.0)
    if request is not None:
        try:
            hold = request.reserve(tokens, projected)
        except BudgetExhaustedError:
            if shared is not None:
                shared.release(reservation_id)
            _refuse(SCOPE_REQUEST)
            raise
    return CallAdmission(model=model, tenant=tenant_name, path=path, agent=agent,
                         trace_id=trace_id or (request.trace_id if request is not None else ""), request=request,
                         request_hold=hold, shared=shared, reservation_id=reservation_id, projected_usd=projected)


_PENDING = threading.local()


def _pending_admissions() -> list[CallAdmission]:
    pending: Optional[list[CallAdmission]] = getattr(_PENDING, "admissions", None)
    if pending is None:
        pending = []
        _PENDING.admissions = pending
    return pending


def _release_pending(request: Optional[RequestBudget] = None) -> None:
    """Release this thread's unsettled live admissions (of ``request``, or all)."""
    pending = _pending_admissions()
    keep = []
    for admission in pending:
        if request is None or admission.request is request:
            admission.release()
        else:
            keep.append(admission)
    pending[:] = keep


def admit_live_call(*, phase: str, model: str, request_kwargs: Mapping[str, Any]) -> RequestBudget:
    """Admission for one live-path provider attempt. Raises :class:`BudgetExhaustedError`.

    Outside a :func:`request_scope` the call is a request of its own. The
    reservation is settled by :func:`charge_live_call`; an attempt that never
    reaches it (a provider error, an open circuit) is released by the next
    admission on this thread or when the request scope ends, and in any case
    expires.
    """
    # Provider calls on one thread are sequential: anything still pending
    # here belongs to an earlier attempt that failed.
    _release_pending()
    request = current_request()
    if request is None:
        request = RequestBudget.from_limits(BudgetLimits.from_env(), tenant=current_tenant(LIVE_TENANT),
                                            implicit=True)
    input_tokens, output_tokens = estimate_request_tokens(request_kwargs)
    admission = admit_call(model=model, input_tokens=input_tokens, output_tokens=output_tokens,
                           tenant=request.tenant, path="live", agent=phase, trace_id=request.trace_id,
                           request=request)
    _pending_admissions().append(admission)
    return request


def charge_live_call(request: RequestBudget, *, phase: str, model: str, response: Any) -> float:
    """Charge one successful live call to its request and the shared ledger; returns its USD cost."""
    usage, searches = response_usage(response)
    pending = _pending_admissions()
    admission: Optional[CallAdmission] = None
    for index in range(len(pending) - 1, -1, -1):
        if pending[index].request is request:
            admission = pending.pop(index)
            break
    if admission is None:
        admission = CallAdmission(model=model, tenant=request.tenant, path="live", trace_id=request.trace_id,
                                  request=request, shared=default_budget())
    admission.agent = phase
    return admission.settle(usage=usage, web_search_calls=searches, model=model)


class BudgetedModelClient:
    """Governed ``ModelClient`` wrapper: shared-scope reservation before, ledger record after.

    The reservation is the request's ``cost_limit_usd`` (the most the call
    may cost). A refusal raises :class:`BudgetExhaustedError`, which the
    agent driver's retry policy treats as terminal, so the run ends without
    a trade.
    """

    def __init__(self, inner: Any, *, tenant: Optional[str] = None, path: str = "governed") -> None:
        if not callable(getattr(inner, "invoke", None)):
            raise TypeError("budgeted model client requires a model client")
        self._inner = inner
        self._tenant = tenant
        self._path = path

    @property
    def inner(self) -> Any:
        return self._inner

    @property
    def provider_name(self) -> str:
        """The wrapped client's provider (``openai``, or ``anthropic`` for the Claude client)."""
        return rate_limit.client_provider(self._inner)

    def invoke(self, request: Any) -> Any:
        tenant = self._tenant or current_tenant()
        # The Claude client names the model a tier is served by; the OpenAI path keeps its label.
        model = (rate_limit.client_model_id(self._inner, request) if self.provider_name != "openai"
                 else str(getattr(request, "model_id", "") or getattr(request, "model_tier", "") or "unknown"))
        admission = admit_call(
            model=model,
            tenant=tenant, path=self._path, agent=str(getattr(request, "output_schema_id", "") or ""),
            trace_id=str(getattr(request, "trace_id", "") or ""), request=None,
            projected_usd=float(getattr(request, "cost_limit_usd", 0.0) or 0.0))
        try:
            # REL-07: requests/tokens-per-minute buckets and the concurrency cap per model.
            response = rate_limit.limited_invoke(self._inner, request)
        except BaseException:
            admission.release()
            raise
        usage = getattr(response, "usage", None)
        if usage is None:
            admission.release()
            return response
        admission.settle(
            usage={"input_tokens": int(getattr(usage, "input_tokens", 0) or 0),
                   "cached_input_tokens": int(getattr(usage, "cached_input_tokens", 0) or 0),
                   "output_tokens": int(getattr(usage, "output_tokens", 0) or 0)},
            web_search_calls=int(getattr(usage, "web_search_tool_calls", 0) or 0),
            cost_usd=float(getattr(usage, "cost_usd", 0.0) or 0.0),
            model=str(getattr(usage, "model_id", "") or getattr(usage, "pricing_model_id", "") or "unknown"),
        )
        return response


def wrap_governed_model_client(client: Any, *, tenant: Optional[str] = None) -> Any:
    """The one wiring line for a governed composition: budget admission plus replay recording.

    ``model_client = wrap_governed_model_client(OpenAIModelClient(...))`` (or
    ``ClaudeModelClient(...)`` with ``WORKFLOW_LLM_PROVIDER=anthropic``: the same
    admission, recording and rate limits, keyed by the Claude model). Recording
    is on when ``DECISION_REPLAY_CAPTURE_PATH`` is set (see :mod:`market_agent.ops.replay`).
    """
    from market_agent.ops.replay import capture

    return BudgetedModelClient(capture.maybe_recording_client(client), tenant=tenant)


def status(tenant: Optional[str] = None) -> dict[str, Any]:
    """Limits, today's and this month's spend, and the verdict (``python -m market_agent.ops.cost status``)."""
    budget = default_budget()
    limits = BudgetLimits.from_env()
    result: dict[str, Any] = {"ledger": budget is not None, "limits": {
        "request_usd": limits.request_usd, "request_tokens": limits.request_tokens, "daily_usd": limits.daily_usd,
        "tenant_daily_usd": limits.tenant_daily_usd, "tenant_overrides": dict(limits.tenant_overrides),
        "global_monthly_usd": limits.global_monthly_usd, "live_reserved_usd": limits.live_reserved_usd}}
    if budget is None or isinstance(budget, _UnavailableBudget):
        if isinstance(budget, _UnavailableBudget):
            result["error"] = budget.error
            result["unflushed_usd"] = budget.unflushed_usd
        return result
    now = time.time()
    result["spent"] = {"today": budget.ledger.total_cost(day=utc_day(now)),
                       "month": budget.ledger.total_cost(month=utc_month(now))}
    result["reserved_usd"] = budget.ledger.reserved_cost(now=now)
    result["unflushed_usd"] = budget.unflushed_usd
    result["hard_stop"] = budget.hard_stop_reason
    verdict = budget.check(tenant or LIVE_TENANT)
    result["verdict"] = {"allowed": verdict.allowed, "scope": verdict.scope, "reason": verdict.reason,
                         "remaining": dict(verdict.remaining)}
    normalised: dict[str, Any] = json.loads(json.dumps(result, default=str))
    return normalised
