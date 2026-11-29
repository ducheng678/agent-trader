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

An approval yields an executable playbook only when it arrives before expiry
**and** a fresh market price is within tolerance of the approved entry (and
has not crossed the stop). A timeout cancels: an expired request can never be
approved, and nothing executes unless a person acts in time.

The unused model-backed escalation agent was removed rather than wired here:
its output contract (approve / revise / reject) would let a model pre-decide
an exceptional action, and the approver needs facts, not a persuasive model
narrative. :func:`summarize_for_approver` builds the summary from typed
reports, risk reason codes and the detected exceptions.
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


@dataclass(frozen=True, slots=True)
class ApprovalPolicy:
    ttl_seconds: float = DEFAULT_TTL_SECONDS
    price_tolerance_fraction: float = DEFAULT_PRICE_TOLERANCE_FRACTION
    price_max_age_seconds: float = DEFAULT_PRICE_MAX_AGE_SECONDS
    # Symbols inside the approved envelope; a trade on any other symbol is an
    # exceptional "new symbol" action. ``None`` disables the check (the
    # request context can still flag ``symbol_is_new``).
    known_symbols: frozenset[str] | None = None

    def __post_init__(self) -> None:
        if not (math.isfinite(self.ttl_seconds) and 0 < self.ttl_seconds <= 86400):
            raise ValueError("approval TTL must be between 0 and 86400 seconds")
        if not (math.isfinite(self.price_tolerance_fraction) and 0 <= self.price_tolerance_fraction < 1):
            raise ValueError("approval price tolerance must be a fraction in [0, 1)")
        if not (math.isfinite(self.price_max_age_seconds) and self.price_max_age_seconds > 0):
            raise ValueError("approval price age must be positive")

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> ApprovalPolicy:
        source = os.environ if environ is None else environ
        symbols = str(source.get("WORKFLOW_APPROVAL_KNOWN_SYMBOLS", "") or "").strip()
        return cls(
            ttl_seconds=_env_float(source, "WORKFLOW_APPROVAL_TTL_SECONDS", DEFAULT_TTL_SECONDS),
            price_tolerance_fraction=_env_float(
                source, "WORKFLOW_APPROVAL_PRICE_TOLERANCE_FRACTION", DEFAULT_PRICE_TOLERANCE_FRACTION, positive=False,
            ),
            price_max_age_seconds=_env_float(
                source, "WORKFLOW_APPROVAL_PRICE_MAX_AGE_SECONDS", DEFAULT_PRICE_MAX_AGE_SECONDS,
            ),
            known_symbols=frozenset(item.strip().upper() for item in symbols.split(",") if item.strip()) or None,
        )


# ---------------------------------------------------------------------------
# Exceptional actions (blueprint 6.5) the governed path can detect.
# ---------------------------------------------------------------------------

def request_symbol(request: WorkflowRequest) -> str:
    context = dict(request.trade_symbol_context or {})
    return str(request.active_symbol or context.get("execution_symbol", "") or context.get("symbol", "") or "").strip()


def detect_exceptional_actions(
    request: WorkflowRequest, decision: DecisionDraft, policy: ApprovalPolicy | None = None,
) -> tuple[str, ...]:
    """Reason codes for exceptional writes in ``decision``; empty for a bounded write.

    * ``reversal_of_open_position``: the intent opposes the open position. The
      Action Guardian vetoes reversals by default (a stricter control); this
      code routes one to approval only where the Guardian policy allows it.
    * ``new_symbol``: the symbol is outside ``known_symbols`` or the context
      flags ``symbol_is_new``.
    * ``above_envelope_size``: the context reports a requested notional above
      the envelope notional (both keys present). Order sizing otherwise
      happens after the workflow, in the risk engine, which rejects
      above-envelope orders on its own.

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
    symbol = request_symbol(request).upper()
    if context.get("symbol_is_new") is True or (
        policy.known_symbols is not None and symbol and symbol not in policy.known_symbols
    ):
        codes.append("new_symbol")
    requested, envelope = context.get("requested_notional_usd"), context.get("envelope_notional_usd")
    if (isinstance(requested, (int, float)) and isinstance(envelope, (int, float))
            and not isinstance(requested, bool) and not isinstance(envelope, bool)
            and math.isfinite(requested) and math.isfinite(envelope) and requested > envelope):
        codes.append("above_envelope_size")
    return tuple(codes)


def summarize_for_approver(
    request: WorkflowRequest,
    decision: DecisionDraft,
    reports: Sequence[AgentReport],
    risk: RiskAssessment | None,
    reasons: Sequence[str],
) -> str:
    """Deterministic, bounded summary of the conflict for the person approving."""

    lines = [
        f"Intent: {decision.action.value} {request_symbol(request) or '?'} entry={decision.entry_price} "
        f"stop={decision.stop_price} confidence={decision.decision_confidence:.2f} "
        f"setup={decision.selected_setup or '-'} execute_now={decision.execute_now}",
        "Why approval is needed: " + (", ".join(reasons) or "risk gate escalation"),
    ]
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

    @property
    def intent(self) -> DecisionDraft:
        return DecisionDraft.model_validate_json(self.intent_json)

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
            "notification": self.notification,
        }


def approval_id_for(request: WorkflowRequest, decision: DecisionDraft) -> str:
    material = json.dumps([request.workflow_id, request.trace_id, decision.model_dump(mode="json")],
                          sort_keys=True, separators=(",", ":"), default=str)
    return "apr-" + sha256(material.encode("utf-8")).hexdigest()[:28]


_COLUMNS = ("approval_id", "workflow_id", "trace_id", "symbol", "action", "intent_json", "reasons_json",
            "evidence_summary", "created_at", "expires_at", "status", "decided_by", "decided_at",
            "decision_note", "playbook_json", "notification")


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
                 record.decision_note, record.playbook_json, record.notification))
            saved = self._select(cursor, record.approval_id)
        if saved is None or (saved.workflow_id, saved.trace_id, saved.intent_json) != (
            record.workflow_id, record.trace_id, record.intent_json,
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

        allowed = {"decided_by", "decided_at", "decision_note", "playbook_json"}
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
        return WebhookNotifier(str(source.get("WORKFLOW_APPROVAL_WEBHOOK_URL", "")),
                               str(source.get("WORKFLOW_APPROVAL_WEBHOOK_SECRET", "")))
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

    def __post_init__(self) -> None:
        if not (math.isfinite(self.price) and self.price > 0 and math.isfinite(self.as_of)):
            raise ValueError("market quote needs a positive price and a timestamp")


PriceSource = Callable[[str], MarketQuote | None]
PlaybookSink = Callable[[ApprovalRecord, WorkflowResult], None]


@dataclass(frozen=True, slots=True)
class ApprovalOutcome:
    record: ApprovalRecord
    playbook: WorkflowResult | None


@dataclass
class ApprovalGateway:
    """Write approval requests and decide them. Thread-safe; state is in the store."""

    store: _SqlApprovalStore
    notifier: ApprovalNotifier = field(default_factory=LogNotifier)
    policy: ApprovalPolicy = field(default_factory=ApprovalPolicy)
    clock: Callable[[], float] = time.time
    price_source: PriceSource | None = None
    playbook_sink: PlaybookSink | None = None

    # -- request ------------------------------------------------------------
    def request_approval(
        self,
        request: WorkflowRequest,
        decision: DecisionDraft,
        reports: Sequence[AgentReport],
        risk: RiskAssessment | None,
        reasons: Sequence[str],
    ) -> ApprovalRecord:
        now = self.clock()
        record = ApprovalRecord(
            approval_id=approval_id_for(request, decision),
            workflow_id=request.workflow_id,
            trace_id=request.trace_id,
            symbol=request_symbol(request) or "unknown",
            action=decision.action.value,
            intent_json=decision.model_dump_json(),
            reasons=tuple(dict.fromkeys(str(item)[:120] for item in reasons))[:10],
            evidence_summary=summarize_for_approver(request, decision, reports, risk, reasons),
            created_at=now,
            expires_at=now + self.policy.ttl_seconds,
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

    def reject(self, approval_id: str, *, principal: str, note: str = "") -> ApprovalRecord:
        record = self.get(approval_id)
        if record.status != APPROVAL_PENDING:
            raise ApprovalError("approval_not_pending", f"approval request is {record.status}")
        return self.store.transition(approval_id, "rejected", decided_by=str(principal)[:128],
                                     decided_at=self.clock(), decision_note=(note or "rejected")[:500])

    def approve(self, approval_id: str, *, principal: str, quote: MarketQuote | None = None,
                note: str = "") -> ApprovalOutcome:
        record = self.get(approval_id)  # expires a late request first
        if record.status == "expired":
            raise ApprovalError("approval_expired", "approval arrived after expiry; the intent was cancelled")
        if record.status != APPROVAL_PENDING:
            raise ApprovalError("approval_not_pending", f"approval request is {record.status}")
        decision = record.intent
        market = self._recheck_market(record, decision, quote)
        if market in ("market_recheck_unavailable", "market_price_stale", "intent_has_no_levels"):
            # Not verifiable now: refuse, keep the request pending until expiry.
            raise ApprovalError(market, f"approval refused: {market}")
        if market is not None:
            # The intent no longer matches the market it was approved for:
            # cancel it (never execute a stale intent) and tell the approver.
            self.store.transition(approval_id, "cancelled", decided_by=str(principal)[:128],
                                  decided_at=self.clock(), decision_note=market)
            raise ApprovalError(market, f"approval cancelled: {market}")
        now = self.clock()
        if record.expired(now):  # the re-check itself must not let a request outlive its expiry
            self._expire(record)
            raise ApprovalError("approval_expired", "approval arrived after expiry; the intent was cancelled")
        playbook = WorkflowResult(
            workflow_id=record.workflow_id,
            trace_id=record.trace_id,
            knowledge_status=KnowledgeStatus.KNOWN,
            uncertainty_reason=None,
            terminal_mode=TerminalMode.PLAYBOOK,
            final_action=decision.action,
            playbook_payload=decision,
            route_history=("approval", "approved", f"approval_request:{record.approval_id}"[:256]),
        )
        approved = self.store.transition(approval_id, "approved", decided_by=str(principal)[:128],
                                         decided_at=now, decision_note=(note or "approved")[:500],
                                         playbook_json=playbook.model_dump_json())
        if self.playbook_sink is not None:
            self.playbook_sink(approved, playbook)
        return ApprovalOutcome(record=approved, playbook=playbook)

    def _recheck_market(self, record: ApprovalRecord, decision: DecisionDraft,
                        quote: MarketQuote | None) -> str | None:
        """Return a cancellation code when the market cannot be re-verified or moved too far."""

        if quote is None and self.price_source is not None:
            try:
                quote = self.price_source(record.symbol)
            except Exception:
                quote = None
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
        dsn = str(source.get("MARKET_AGENT_POSTGRES_DSN", "") or "")
        if not dsn:
            raise ValueError("WORKFLOW_APPROVAL_BACKEND=postgres requires MARKET_AGENT_POSTGRES_DSN")
        import psycopg

        return PostgresApprovalStore(lambda: psycopg.connect(dsn), namespace=namespace)
    path = str(source.get("WORKFLOW_APPROVAL_DATABASE_PATH", "") or "").strip()
    if backend not in ("", "sqlite"):
        raise ValueError("WORKFLOW_APPROVAL_BACKEND must be sqlite or postgres")
    return SqliteApprovalStore(path, namespace=namespace) if path else None


def default_approval_gateway(environ: Mapping[str, str] | None = None) -> ApprovalGateway | None:
    global _DEFAULT_GATEWAY
    if environ is not None:
        store = store_from_environment(environ)
        return None if store is None else ApprovalGateway(
            store=store, notifier=notifier_from_environment(environ), policy=ApprovalPolicy.from_environment(environ),
        )
    with _DEFAULT_LOCK:
        if _DEFAULT_GATEWAY is None:
            store = store_from_environment()
            if store is None:
                return None
            _DEFAULT_GATEWAY = ApprovalGateway(store=store, notifier=notifier_from_environment(),
                                               policy=ApprovalPolicy.from_environment())
        return _DEFAULT_GATEWAY


def with_price_source(gateway: ApprovalGateway, source: PriceSource | None) -> ApprovalGateway:
    return gateway if source is None else replace(gateway, price_source=source)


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
    approve.add_argument("--price", type=float, required=True, help="current market price (re-checked)")
    approve.add_argument("--as-of", required=True, help="quote time: unix seconds or ISO-8601")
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
            outcome = gateway.approve(args.approval_id, principal="cli:" + args.by, note=args.note,
                                      quote=MarketQuote(price=args.price, as_of=_parse_as_of(args.as_of)))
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
