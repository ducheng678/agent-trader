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

The ledger records spend whenever it is configured (a path, the Postgres
backend, or any shared limit); without one only the per-request cap applies.
Reconcile the ledger with the provider's invoice with
``python -m market_agent.ops.cost reconcile --invoice <export>``.

Prices: :func:`estimate_cost_usd` is the single place this package turns
usage into dollars; it calls the existing price lookups in
:mod:`market_agent.openai_usage`, so a central price table can replace them
there.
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

from market_agent.ops import trader_metrics

_logger = logging.getLogger("market_agent.ops.budget_ledger")

SCOPE_REQUEST = "request"
SCOPE_TENANT = "tenant"
SCOPE_DAILY = "daily"
SCOPE_GLOBAL = "global"
SCOPES = (SCOPE_REQUEST, SCOPE_TENANT, SCOPE_DAILY, SCOPE_GLOBAL)

LIVE_TENANT = "live"
SHADOW_TENANT = "shadow"
DEFAULT_TENANT = "default"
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
    every other model uses the live estimator. An unknown model costs 0 (the
    token cap still applies).
    """
    from market_agent.openai_usage import (
        WORKFLOW_MODEL_PRICING_USD_PER_1M,
        UsageTokens,
        estimate_openai_usage_cost,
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
        if not estimate.get("known"):
            return 0.0
        return float(estimate.get("estimated_total_cost_usd", 0.0) or 0.0)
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


@dataclass(frozen=True)
class BudgetLimits:
    request_usd: float = DEFAULT_REQUEST_BUDGET_USD
    request_tokens: int = DEFAULT_REQUEST_BUDGET_TOKENS
    daily_usd: float = 0.0
    tenant_daily_usd: float = 0.0
    tenant_overrides: Mapping[str, float] = field(default_factory=dict)
    global_monthly_usd: float = 0.0

    def tenant_limit(self, tenant: str) -> float:
        return float(self.tenant_overrides.get(tenant, self.tenant_daily_usd))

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
        )


# --------------------------------------------------------------------------- request scope


class RequestBudget:
    """Per-request token and cost cap (thread-safe: the passive prefetch runs on worker threads)."""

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
        self.calls = 0
        self.refused = 0
        self.exhausted = False

    @classmethod
    def from_limits(cls, limits: BudgetLimits, **kwargs: Any) -> "RequestBudget":
        return cls(usd_cap=limits.request_usd, token_cap=limits.request_tokens, **kwargs)

    def admit(self, model: str, request_kwargs: Mapping[str, Any]) -> None:
        """Raise :class:`BudgetExhaustedError` when this call would exceed the request's budget."""
        input_tokens, output_tokens = estimate_request_tokens(request_kwargs)
        projected_cost = estimate_cost_usd(model, {"input_tokens": input_tokens, "output_tokens": output_tokens})
        with self._lock:
            tokens_after = self.tokens + input_tokens + output_tokens
            cost_after = self.cost_usd + projected_cost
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

    def charge(self, *, tokens: int, cost_usd: float) -> None:
        with self._lock:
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


# --------------------------------------------------------------------------- durable ledger


def utc_day(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).strftime("%Y-%m-%d")


def utc_month(epoch: float) -> str:
    return datetime.fromtimestamp(float(epoch), tz=timezone.utc).strftime("%Y-%m")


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


class SpendLedger:
    """Shared SQL behaviour; subclasses supply the connection and dialect."""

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

    def record(self, entry: SpendEntry) -> SpendEntry:
        values = (entry.entry_id, float(entry.recorded_at), utc_day(entry.recorded_at), utc_month(entry.recorded_at),
                  str(entry.tenant or DEFAULT_TENANT)[:128], str(entry.path or "")[:32], str(entry.agent or "")[:80],
                  str(entry.model or "unknown")[:120], str(entry.trace_id or "")[:128],
                  str(entry.request_id or "")[:64], max(0, int(entry.input_tokens)),
                  max(0, int(entry.cached_input_tokens)), max(0, int(entry.output_tokens)),
                  max(0, int(entry.web_search_calls)), max(0.0, float(entry.cost_usd)))
        with self._transaction() as cursor:
            self._execute(cursor, "INSERT INTO market_agent_llm_spend (" + ",".join(_SPEND_COLUMNS) + ") VALUES ("
                          + ",".join("?" for _ in _SPEND_COLUMNS) + ") ON CONFLICT(entry_id) DO NOTHING", values)
        return entry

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
        dsn = str(source.get("MARKET_AGENT_POSTGRES_DSN", "") or "")
        if not dsn:
            raise ValueError("LLM_BUDGET_BACKEND=postgres requires MARKET_AGENT_POSTGRES_DSN")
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
    """Tenant, daily and global scopes over one :class:`SpendLedger`."""

    def __init__(self, ledger: SpendLedger, limits: Optional[BudgetLimits] = None, *,
                 clock: Callable[[], float] = time.time) -> None:
        self.ledger = ledger
        self.limits = limits or BudgetLimits.from_env()
        self._clock = clock

    def check(self, tenant: str) -> BudgetVerdict:
        """Whether a new call or decision for ``tenant`` may start. Exports the remaining gauges."""
        now = self._clock()
        day, month = utc_day(now), utc_month(now)
        tenant = str(tenant or DEFAULT_TENANT)
        remaining: dict[str, float] = {}
        exhausted: list[tuple[str, str]] = []
        checks = (
            (SCOPE_GLOBAL, self.limits.global_monthly_usd, lambda: self.ledger.total_cost(month=month),
             f"global monthly budget ({month})"),
            (SCOPE_DAILY, self.limits.daily_usd, lambda: self.ledger.total_cost(day=day), f"daily budget ({day})"),
            (SCOPE_TENANT, self.limits.tenant_limit(tenant), lambda: self.ledger.total_cost(day=day, tenant=tenant),
             f"tenant {tenant!r} daily budget ({day})"),
        )
        for scope, limit, spent_of, label in checks:
            if limit <= 0:
                continue
            spent = spent_of()
            left = max(0.0, limit - spent)
            remaining[scope] = left
            trader_metrics.set_llm_budget_limit(scope, limit)
            trader_metrics.set_llm_budget_remaining(scope, left)
            if spent >= limit:
                exhausted.append((scope, f"{label} exhausted: spent ${spent:.4f} of ${limit:.4f}"))
        if exhausted:
            scope, reason = exhausted[0]
            return BudgetVerdict(False, scope, reason, remaining)
        return BudgetVerdict(True, "", "", remaining)

    def record(self, entry: SpendEntry) -> None:
        self.ledger.record(entry)


_DEFAULT_LOCK = threading.Lock()
_DEFAULT: dict[str, Any] = {}
_UNSET = object()
_OVERRIDE: list[Any] = [_UNSET]
_ENV_KEYS = ("LLM_BUDGET_BACKEND", "LLM_BUDGET_DATABASE_PATH", "MARKET_AGENT_POSTGRES_DSN", "LLM_DAILY_BUDGET_USD",
             "LLM_TENANT_DAILY_BUDGET_USD", "LLM_TENANT_DAILY_BUDGETS", "LLM_GLOBAL_MONTHLY_BUDGET_USD")


def default_budget() -> Optional[SharedBudget]:
    """The process's shared budget from the environment (``None`` when no ledger is configured).

    Rebuilt when the relevant variables change; :func:`set_default_budget` overrides it (hosts, tests).
    """
    if _OVERRIDE[0] is not _UNSET:
        override: Optional[SharedBudget] = _OVERRIDE[0]
        return override
    signature = tuple(str(os.environ.get(name, "") or "") for name in _ENV_KEYS)
    with _DEFAULT_LOCK:
        if _DEFAULT.get("signature") != signature:
            try:
                limits = BudgetLimits.from_env()
                ledger = ledger_from_environment(limits=limits)
                budget = SharedBudget(ledger, limits) if ledger is not None else None
            except Exception as exc:
                # A configured but unusable ledger must not let spend through unmetered.
                _logger.error("model budget ledger unavailable: %s: %s", type(exc).__name__, exc)
                budget = _UnavailableBudget(f"{type(exc).__name__}: {exc}")
            _DEFAULT.update(signature=signature, budget=budget)
        current: Optional[SharedBudget] = _DEFAULT.get("budget")
        return current


def set_default_budget(budget: Any = _UNSET) -> None:
    """Install ``budget`` (a :class:`SharedBudget` or ``None`` for off) as the process default; no argument restores the environment."""
    with _DEFAULT_LOCK:
        _OVERRIDE[0] = budget
        _DEFAULT.clear()


class _UnavailableBudget(SharedBudget):
    """Configured ledger that cannot be opened: fail closed for every scope."""

    def __init__(self, error: str) -> None:  # noqa: D107 - no ledger
        self.error = error
        self.limits = BudgetLimits()

    def check(self, tenant: str) -> BudgetVerdict:
        return BudgetVerdict(False, SCOPE_GLOBAL, f"budget ledger unavailable: {self.error}")

    def record(self, entry: SpendEntry) -> None:
        return None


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
        _logger.error("model budget check failed: %s: %s", type(exc).__name__, exc)
        return BudgetVerdict(False, SCOPE_GLOBAL, f"budget check failed: {type(exc).__name__}")


def record_spend(entry: SpendEntry) -> None:
    """Write one call's spend to the shared ledger when one is configured (never raises)."""
    budget = default_budget()
    if budget is None:
        return
    try:
        budget.record(entry)
    except Exception as exc:
        _logger.error("model spend not recorded: %s: %s", type(exc).__name__, exc)


# --------------------------------------------------------------------------- hooks


def decision_block_reason(tenant: Optional[str] = None) -> str:
    """``""`` when a new decision for ``tenant`` may start, else ``budget_exhausted:<scope>``.

    The hard stop for callers that start decisions: the live loop, the shadow
    worker (``tenant="shadow"``) and approvals. Counts the refusal.
    """
    verdict = check_shared(tenant or current_tenant())
    if verdict.allowed:
        return ""
    _refuse(verdict.scope)
    _logger.warning("budget hard stop (%s): %s", verdict.scope, verdict.reason)
    return f"budget_exhausted:{verdict.scope}"


def assert_decision_allowed(tenant: Optional[str] = None) -> None:
    reason = decision_block_reason(tenant)
    if reason:
        raise BudgetExhaustedError(reason.split(":", 1)[1], reason)


def admit_live_call(*, phase: str, model: str, request_kwargs: Mapping[str, Any]) -> RequestBudget:
    """Admission for one live-path provider attempt. Raises :class:`BudgetExhaustedError`.

    Outside a :func:`request_scope` the call is a request of its own.
    """
    request = current_request()
    if request is None:
        request = RequestBudget.from_limits(BudgetLimits.from_env(), tenant=current_tenant(LIVE_TENANT),
                                            implicit=True)
    verdict = check_shared(request.tenant)
    if not verdict.allowed:
        _refuse(verdict.scope)
        raise BudgetExhaustedError(verdict.scope, verdict.reason)
    try:
        request.admit(model, request_kwargs)
    except BudgetExhaustedError:
        _refuse(SCOPE_REQUEST)
        raise
    return request


def charge_live_call(request: RequestBudget, *, phase: str, model: str, response: Any) -> float:
    """Charge one successful live call to its request and the shared ledger; returns its USD cost."""
    usage, searches = response_usage(response)
    cost = estimate_cost_usd(model, usage, searches)
    tokens = int(usage.get("input_tokens", 0) or 0) + int(usage.get("output_tokens", 0) or 0)
    request.charge(tokens=tokens, cost_usd=cost)
    from market_agent.ops import structured_logging

    record_spend(SpendEntry(
        cost_usd=cost, model=model, tenant=request.tenant, path="live", agent=phase,
        trace_id=request.trace_id or structured_logging.get_trace_id(), request_id=request.request_id,
        input_tokens=int(usage.get("input_tokens", 0) or 0),
        cached_input_tokens=int(usage.get("cached_input_tokens", 0) or 0),
        output_tokens=int(usage.get("output_tokens", 0) or 0), web_search_calls=searches,
    ))
    return cost


class BudgetedModelClient:
    """Governed ``ModelClient`` wrapper: shared-scope admission before, ledger record after.

    A refusal raises :class:`BudgetExhaustedError`, which the agent driver's
    retry policy treats as terminal, so the run ends without a trade.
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

    def invoke(self, request: Any) -> Any:
        tenant = self._tenant or current_tenant()
        verdict = check_shared(tenant)
        if not verdict.allowed:
            _refuse(verdict.scope)
            raise BudgetExhaustedError(verdict.scope, verdict.reason)
        response = self._inner.invoke(request)
        usage = getattr(response, "usage", None)
        if usage is not None:
            record_spend(SpendEntry(
                cost_usd=float(getattr(usage, "cost_usd", 0.0) or 0.0),
                model=str(getattr(usage, "model_id", "") or getattr(usage, "pricing_model_id", "") or "unknown"),
                tenant=tenant, path=self._path, agent=str(getattr(request, "output_schema_id", "") or ""),
                trace_id=str(getattr(request, "trace_id", "") or ""),
                input_tokens=int(getattr(usage, "input_tokens", 0) or 0),
                cached_input_tokens=int(getattr(usage, "cached_input_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "output_tokens", 0) or 0),
                web_search_calls=int(getattr(usage, "web_search_tool_calls", 0) or 0),
            ))
        return response


def wrap_governed_model_client(client: Any, *, tenant: Optional[str] = None) -> Any:
    """The one wiring line for a governed composition: budget admission plus replay recording.

    ``model_client = wrap_governed_model_client(OpenAIModelClient(...))``. Recording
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
        "global_monthly_usd": limits.global_monthly_usd}}
    if budget is None or isinstance(budget, _UnavailableBudget):
        if isinstance(budget, _UnavailableBudget):
            result["error"] = budget.error
        return result
    now = time.time()
    result["spent"] = {"today": budget.ledger.total_cost(day=utc_day(now)),
                       "month": budget.ledger.total_cost(month=utc_month(now))}
    verdict = budget.check(tenant or LIVE_TENANT)
    result["verdict"] = {"allowed": verdict.allowed, "scope": verdict.scope, "reason": verdict.reason,
                         "remaining": dict(verdict.remaining)}
    normalised: dict[str, Any] = json.loads(json.dumps(result, default=str))
    return normalised
