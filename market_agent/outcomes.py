"""AGT-07: deterministic trade-outcome recorder and the market-verified memory loop.

Two feeds produce :class:`TradeOutcome` records keyed by trace id and
decision id:

* **realised**: the live loop calls :func:`notify_risk_session_ended` when a
  risk session ends (``agent_execution_loop.step_risk_session``) with every
  fill that tick processed, including fills recovered by the user-fills
  backfill, so a close the websocket missed records its real fill price
  rather than the last price. When the
  position is flat, the outcome (R multiple, PnL, holding time, maximum
  adverse/favourable excursion from the session's price history, exit reason)
  is appended to the JSONL log at ``OUTCOME_RECORDER_PATH``. With the
  variable unset nothing is recorded. The hook only reads session state; it
  never changes trading behaviour and swallows its own errors.
* **shadow**: :func:`shadow_outcomes` scores governed shadow intents from the
  convergence comparison store (``market_agent.convergence.store``) at their
  +1h/+4h/+24h marks, with the same stop-crossing rule as the convergence
  report.

:class:`MarketOutcomeMemoryWriter` turns an outcome into governed memory:
two external market observations (entry and exit, or decision mark and
horizon mark), a final decision, a verified outcome and one lesson candidate
with an embedding and ``symbol:`` applicability tag. Every record passes the
Memory Warden first; a failing record is quarantined and nothing derived from
it is written. Promotion stays with ``PromotionScheduler``, which now requires
this kind of market-verified outcome.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, Optional, Sequence

OutcomeSource = Literal["realised", "shadow"]
SHADOW_HORIZONS = (("1h", 3600.0), ("4h", 4 * 3600.0), ("24h", 24 * 3600.0))


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _positive(value: Any) -> Optional[float]:
    number = _finite(value)
    return number if number is not None and number > 0 else None


def _digest(*parts: object) -> str:
    return hashlib.sha256(json.dumps([str(part) for part in parts], separators=(",", ":")).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TradeOutcome:
    outcome_id: str
    trace_id: str
    decision_id: str
    source: OutcomeSource
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    stop_price: Optional[float]
    size: Optional[float]
    opened_at: float
    closed_at: float
    holding_seconds: float
    r_multiple: Optional[float]
    pnl_usd: Optional[float]
    max_adverse_excursion_r: Optional[float]
    max_favourable_excursion_r: Optional[float]
    excursion_basis: str
    exit_reason: str
    fees_usd: float = 0.0
    setup: str = ""
    venue: str = "hyperliquid"

    @property
    def won(self) -> bool:
        return (self.r_multiple if self.r_multiple is not None else (self.pnl_usd or 0.0)) > 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "TradeOutcome":
        names = {item for item in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in raw.items() if key in names})


def compute_trade_outcome(
    *, trace_id: str, source: OutcomeSource, symbol: str, side: str, entry_price: Any, exit_price: Any,
    stop_price: Any = None, size: Any = None, opened_at: Any, closed_at: Any, exit_reason: str,
    decision_id: str = "", price_path: Iterable[Any] = (), fees_usd: Any = 0.0, setup: str = "",
    venue: str = "hyperliquid", favourable_r_hint: Any = None,
) -> TradeOutcome:
    """Deterministic outcome arithmetic. Raises ``ValueError`` on unusable inputs.

    R multiple is the signed move over the planned risk ``|entry - stop|``;
    excursions are the worst and best move on the recorded price path (entry
    and exit included), in R. Without a stop R and excursions are ``None``.
    """
    direction = str(side or "").strip().casefold()
    if direction not in {"long", "short"}:
        raise ValueError("outcome side must be long or short")
    entry, exit_ = _positive(entry_price), _positive(exit_price)
    opened, closed = _finite(opened_at), _finite(closed_at)
    if entry is None or exit_ is None or opened is None or closed is None or closed < opened:
        raise ValueError("outcome prices or times are unusable")
    if not str(trace_id or "").strip():
        raise ValueError("outcome needs a trace id")
    stop = _positive(stop_price)
    quantity = _positive(abs(_finite(size) or 0.0))
    fees = abs(_finite(fees_usd) or 0.0)
    sign = 1.0 if direction == "long" else -1.0
    move = sign * (exit_ - entry)
    risk = abs(entry - stop) if stop is not None else None
    if risk is not None and (risk <= 0 or (direction == "long" and stop >= entry)  # type: ignore[operator]
                             or (direction == "short" and stop <= entry)):  # type: ignore[operator]
        risk = None
    path = [entry, exit_]
    for point in price_path or ():
        price = _positive(point[1] if isinstance(point, (tuple, list)) and len(point) == 2 else point)
        if price is not None:
            path.append(price)
    r_multiple = mae = mfe = None
    basis = "none"
    if risk:
        r_multiple = round(move / risk, 6)
        moves = [sign * (price - entry) / risk for price in path]
        mae, mfe = round(min(0.0, min(moves)), 6), round(max(0.0, max(moves)), 6)
        hint = _finite(favourable_r_hint)
        if hint is not None and hint > mfe:
            mfe = round(hint, 6)
        basis = "price_path" if len(path) > 2 else "entry_exit"
    pnl = round(move * quantity - fees, 6) if quantity is not None else None
    decision = str(decision_id or "").strip() or "decision-" + _digest(trace_id, symbol, direction, opened)[:24]
    outcome_id = "outcome-" + _digest(source, trace_id, decision, opened, closed)[:32]
    return TradeOutcome(
        outcome_id=outcome_id, trace_id=str(trace_id), decision_id=decision, source=source,
        symbol=str(symbol or "").strip().upper(), side=direction, entry_price=entry, exit_price=exit_,
        stop_price=stop, size=quantity, opened_at=opened, closed_at=closed,
        holding_seconds=round(closed - opened, 3), r_multiple=r_multiple, pnl_usd=pnl,
        max_adverse_excursion_r=mae, max_favourable_excursion_r=mfe, excursion_basis=basis,
        exit_reason=str(exit_reason or "closed").strip()[:80] or "closed", fees_usd=round(fees, 6),
        setup=" ".join(str(setup or "").split())[:400], venue=venue,
    )


# --------------------------------------------------------------------------- recorder


class OutcomeRecorder:
    """Append-only JSONL outcome log, idempotent per ``outcome_id``."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> Optional["OutcomeRecorder"]:
        source = os.environ if env is None else env
        raw = str(source.get("OUTCOME_RECORDER_PATH", "") or "").strip()
        return cls(Path(raw)) if raw else None

    def read(self) -> list[TradeOutcome]:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []
        outcomes = []
        for line in text.splitlines():
            if not line.strip():
                continue
            try:
                outcomes.append(TradeOutcome.from_dict(json.loads(line)))
            except (TypeError, ValueError):
                continue
        return outcomes

    def record(self, outcome: TradeOutcome) -> bool:
        """Append ``outcome``; ``False`` when its id is already recorded."""
        with self._lock:
            if any(item.outcome_id == outcome.outcome_id for item in self.read()):
                return False
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(outcome.to_dict(), sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            return True


# --------------------------------------------------------------------------- realised (live path)

def _closing_fills(fill_events: Iterable[Any], symbol: str) -> list[Mapping[str, Any]]:
    fills = []
    for item in fill_events or ():
        if not isinstance(item, Mapping):
            continue
        coin = str(item.get("coin", "") or "").strip().upper()
        direction = str(item.get("dir", "") or "").casefold()
        if symbol and coin and coin != symbol.upper():
            continue
        if "close" in direction and _positive(item.get("px")) and _positive(item.get("sz")):
            fills.append(item)
    return fills


def outcome_from_risk_session(session: Any, *, snapshot: Mapping[str, Any] | None, now: float,
                              status: Optional[str], fill_events: Iterable[Any] = (), symbol: str = "",
                              trace_id: str = "") -> Optional[TradeOutcome]:
    """The realised outcome of an ended risk session, or ``None`` when the position is not flat."""
    snapshot = snapshot if isinstance(snapshot, Mapping) else {}
    size_now = _finite(snapshot.get("size"))
    fills = _closing_fills(fill_events, symbol)
    flat = size_now == 0.0 or bool(fills) or bool(status)
    if not flat:
        return None  # ended for a size mismatch with the position still open: not an outcome
    decision = getattr(session, "decision", None)
    side = str(getattr(session, "side", "") or getattr(decision, "action", "") or "")
    entry = (_positive(getattr(session, "initial_entry_price", None))
             or _positive(getattr(decision, "entry_price", None)))
    stop = (_positive(getattr(session, "initial_stop_price", None))
            or _positive(getattr(session, "stop_loss_price", None))
            or _positive(getattr(decision, "stop_loss_price", None)))
    size = _positive(getattr(session, "initial_size_abs", None)) or _positive(abs(_finite(
        getattr(session, "baseline_size", None)) or 0.0))
    if fills:
        quantity = sum(float(item["sz"]) for item in fills)
        exit_price = sum(float(item["px"]) * float(item["sz"]) for item in fills) / quantity
        fees = sum(abs(_finite(item.get("fee")) or 0.0) for item in fills)
        closed_at = max((_finite(item.get("time")) or now * 1000.0) for item in fills) / 1000.0
    else:
        exit_price = (_positive(getattr(session, "prev_price", None)) or _positive(snapshot.get("mid_price"))
                      or _positive(snapshot.get("mark_price")))
        fees, closed_at = 0.0, float(now)
    history = list(getattr(session, "history", None) or ())
    opened_at = _finite(getattr(session, "start_time", None)) or (history[0][0] if history else float(now))
    from market_agent.agent_risk_session import origin_trace_of

    trace = str(trace_id or origin_trace_of(session) or "").strip()
    if not trace:
        trace = "untraced-" + _digest(symbol, side, opened_at)[:24]
    try:
        return compute_trade_outcome(
            trace_id=trace, source="realised", symbol=symbol or str(snapshot.get("symbol", "") or ""),
            side=side, entry_price=entry, exit_price=exit_price, stop_price=stop, size=size,
            opened_at=opened_at, closed_at=max(closed_at, opened_at), exit_reason=status or "position_flat",
            price_path=[point for point in history if isinstance(point, (tuple, list))],
            fees_usd=fees, setup=str(getattr(session, "plan_name", "") or ""),
            favourable_r_hint=getattr(session, "max_favorable_excursion_r", None),
        )
    except ValueError:
        return None


_ENV_RECORDER: dict[str, OutcomeRecorder] = {}


def _recorder_for(agent: Any) -> Optional[OutcomeRecorder]:
    explicit = getattr(agent, "outcome_recorder", None)
    if explicit is not None:
        return explicit
    configured = OutcomeRecorder.from_env()
    if configured is None:
        return None
    return _ENV_RECORDER.setdefault(str(configured.path), configured)


def notify_risk_session_ended(agent: Any, session: Any, *, snapshot: Any, now: float, status: Optional[str],
                              fill_events: Iterable[Any] = ()) -> Optional[TradeOutcome]:
    """Live-loop callback: record the closed position's outcome. Never raises."""
    try:
        recorder = _recorder_for(agent)
        if recorder is None or session is None:
            return None
        outcome = outcome_from_risk_session(session, snapshot=snapshot, now=now, status=status,
                                            fill_events=fill_events, symbol=str(getattr(agent, "symbol", "") or ""))
        if outcome is None:
            return None
        recorder.record(outcome)
        return outcome
    except Exception:  # noqa: BLE001 - recording must never affect trading
        return None


# --------------------------------------------------------------------------- shadow (convergence)


def shadow_outcomes(rows: Iterable[Mapping[str, Any]], *, horizon: str = "24h") -> list[TradeOutcome]:
    """Outcomes of governed shadow intents from ``ComparisonStore.rows()``.

    The intent is scored at the first horizon whose mark crosses the stop
    (exit at the stop, ``stop_crossed_<h>``) or else at ``horizon``
    (``horizon_<h>``). Rows without a tradeable governed intent, a decision
    mark or the needed horizon marks are skipped.
    """
    order = [name for name, _ in SHADOW_HORIZONS]
    if horizon not in order:
        raise ValueError(f"unknown horizon {horizon!r}")
    seconds = dict(SHADOW_HORIZONS)
    outcomes = []
    for row in rows:
        governed = row.get("governed") if isinstance(row.get("governed"), Mapping) else {}
        side = str(governed.get("action", "") or "")
        entry, stop = _positive(governed.get("entry_price")), _positive(governed.get("stop_price"))
        created = _finite(row.get("created_at"))
        if side not in {"long", "short"} or entry is None or stop is None or created is None:
            continue
        path, exit_price, reason, closed = [], None, "", None
        for name in order[: order.index(horizon) + 1]:
            mark = _positive(row.get(f"mark_{name}"))
            if mark is None:
                exit_price = None
                break
            path.append(mark)
            crossed = (side == "long" and mark <= stop) or (side == "short" and mark >= stop)
            if crossed:
                exit_price, reason, closed = stop, f"stop_crossed_{name}", created + seconds[name]
                break
            exit_price, reason, closed = mark, f"horizon_{name}", created + seconds[name]
        if exit_price is None or closed is None:
            continue
        try:
            outcomes.append(compute_trade_outcome(
                trace_id=str(row.get("trace_id", "") or ""), decision_id=str(row.get("workflow_id", "") or ""),
                source="shadow", symbol=str(row.get("symbol", "") or governed.get("symbol", "") or ""),
                side=side, entry_price=entry, exit_price=exit_price, stop_price=stop, size=None,
                opened_at=created, closed_at=closed, exit_reason=reason, price_path=path,
                setup=str(row.get("reason", "") or ""), venue="convergence-shadow",
            ))
        except ValueError:
            continue
    return outcomes


# --------------------------------------------------------------------------- governed memory


def lesson_text(outcome: TradeOutcome) -> str:
    """Deterministic lesson rule for a closed trade (whitespace-normalized)."""
    result = "won" if outcome.won else "lost"
    r = f"{outcome.r_multiple:+.2f}R" if outcome.r_multiple is not None else "R unknown"
    hours = outcome.holding_seconds / 3600.0
    excursion = ""
    if outcome.max_adverse_excursion_r is not None and outcome.max_favourable_excursion_r is not None:
        excursion = (f" Max adverse excursion {outcome.max_adverse_excursion_r:+.2f}R, max favourable "
                     f"{outcome.max_favourable_excursion_r:+.2f}R.")
    kind = "Shadow intent" if outcome.source == "shadow" else "Closed trade"
    setup = f" Setup: {outcome.setup}." if outcome.setup else ""
    text = (f"{kind} lesson: {outcome.symbol} {outcome.side} {result} {r} exit {outcome.exit_reason} "
            f"after {hours:.1f}h, entry {outcome.entry_price:g} stop {outcome.stop_price or 0:g} "
            f"exit {outcome.exit_price:g}.{excursion}{setup}")
    return " ".join(text.split())


@dataclass(frozen=True)
class MemoryWriteReport:
    outcome_id: str
    status: Literal["written", "quarantined", "skipped"]
    record_ids: tuple[str, ...] = ()
    candidate_id: str = ""
    reason: str = ""


@dataclass
class MarketOutcomeMemoryWriter:
    """Write market-verified outcomes and lesson candidates through the Memory Warden."""

    repository: Any
    authority: object
    tenant_id: str
    warden: Any = None
    embedder: Optional[Callable[[str], Sequence[float]]] = None
    model_version: str = ""
    vector_version: str = ""
    lesson_confidence: float = 0.7

    def __post_init__(self) -> None:
        if self.repository is None or self.authority is None or not str(self.tenant_id or "").strip():
            raise ValueError("market outcome writer requires host-owned dependencies")
        if self.warden is None:
            from market_agent.security.memory_warden import MemoryWarden, QuarantineStore

            self.warden = MemoryWarden(repository=self.repository, tenant_id=self.tenant_id,
                                       quarantine=QuarantineStore.from_env())
        if self.embedder is None:
            from market_agent.knowledge.text import (
                LOCAL_EMBEDDING_MODEL_VERSION,
                LOCAL_EMBEDDING_VECTOR_VERSION,
                local_embedding,
            )

            self.embedder = local_embedding
            self.model_version = self.model_version or LOCAL_EMBEDDING_MODEL_VERSION
            self.vector_version = self.vector_version or LOCAL_EMBEDDING_VECTOR_VERSION
        if not self.model_version or not self.vector_version:
            raise ValueError("a custom embedder needs explicit model and vector versions")

    def _context(self, key: str, trace_id: str) -> dict[str, Any]:
        return dict(tenant_id=self.tenant_id, trace_id=trace_id[:256] or "market-outcome",
                    idempotency_key=key, authority=self.authority)

    def record_ids(self, outcome: TradeOutcome) -> dict[str, str]:
        base = _digest("market_outcome_v1", outcome.outcome_id)[:32]
        return {name: f"market-{name}-{base}" for name in ("entry", "exit", "decision", "outcome", "lesson")}

    def write(self, outcome: TradeOutcome) -> MemoryWriteReport:
        from market_agent.workflow_long_term_memory import (
            DecisionRecord, EventRecord, KnowledgeRevision, OutcomeRecord, Provenance,
        )

        ids = self.record_ids(outcome)
        quarantine = self.warden.quarantine
        if any(quarantine.is_quarantined(self.tenant_id, identifier) for identifier in ids.values()):
            return MemoryWriteReport(outcome.outcome_id, "quarantined", reason="already_quarantined")
        opened = datetime.fromtimestamp(outcome.opened_at, timezone.utc)
        closed = datetime.fromtimestamp(outcome.closed_at, timezone.utc)
        if closed <= opened:
            closed = opened + timedelta(seconds=1)
        symbol = outcome.symbol.casefold()
        venue = outcome.venue
        observation = "mark" if outcome.source == "shadow" else "fill"
        entry = EventRecord(
            record_id=ids["entry"], tenant_id=self.tenant_id, observed_at=opened,
            source=f"market_{observation}_entry",
            payload={"outcome_id": outcome.outcome_id, "trace_id": outcome.trace_id,
                     "decision_id": outcome.decision_id, "symbol": outcome.symbol, "side": outcome.side,
                     "price": outcome.entry_price, "stop_price": outcome.stop_price, "size": outcome.size,
                     "observed_at": opened.isoformat()},
            provenance=Provenance(source_id=f"{venue}:{observation}:entry:{outcome.decision_id}"[:256],
                                  source_kind="external",
                                  independent_group=f"{venue}:{symbol}:entry:{outcome.opened_at:.3f}"[:256]),
        )
        exit_ = EventRecord(
            record_id=ids["exit"], tenant_id=self.tenant_id, observed_at=closed,
            source=f"market_{observation}_exit",
            payload={"outcome_id": outcome.outcome_id, "trace_id": outcome.trace_id,
                     "symbol": outcome.symbol, "price": outcome.exit_price, "exit_reason": outcome.exit_reason,
                     "r_multiple": outcome.r_multiple, "pnl_usd": outcome.pnl_usd,
                     "holding_seconds": outcome.holding_seconds,
                     "max_adverse_excursion_r": outcome.max_adverse_excursion_r,
                     "max_favourable_excursion_r": outcome.max_favourable_excursion_r,
                     "outcome_source": outcome.source, "observed_at": closed.isoformat()},
            provenance=Provenance(source_id=f"{venue}:{observation}:exit:{outcome.decision_id}"[:256],
                                  source_kind="external",
                                  independent_group=f"{venue}:{symbol}:exit:{outcome.closed_at:.3f}"[:256]),
        )
        written: list[str] = []
        for record in (entry, exit_):
            reason = _screen_event(self.warden, record, now=closed)
            if reason:
                return MemoryWriteReport(outcome.outcome_id, "quarantined", tuple(written), reason=reason)
            self.repository.append_event(record, **self._context(record.record_id, outcome.trace_id))
            written.append(record.record_id)
        decision = DecisionRecord(
            record_id=ids["decision"], tenant_id=self.tenant_id, observed_at=opened,
            decision=f"{outcome.side} {outcome.symbol}", status="final", evidence_ids=(entry.record_id,),
        )
        self.repository.append_decision(decision, **self._context(decision.record_id, outcome.trace_id))
        written.append(decision.record_id)
        record = OutcomeRecord(
            record_id=ids["outcome"], tenant_id=self.tenant_id, observed_at=closed,
            decision_id=decision.record_id,
            result=(f"market-verified {outcome.source} outcome: r={outcome.r_multiple} pnl={outcome.pnl_usd} "
                    f"exit={outcome.exit_reason}"),
            verified=True, evidence_ids=(entry.record_id, exit_.record_id),
        )
        verdict = self.warden.screen_and_quarantine(record, now=closed, require_corroboration=False)
        if not verdict.proceeds:
            return MemoryWriteReport(outcome.outcome_id, "quarantined", tuple(written), reason=verdict.reason)
        self.repository.append_outcome(record, **self._context(record.record_id, outcome.trace_id))
        written.append(record.record_id)
        rule = lesson_text(outcome)
        vector = tuple(float(value) for value in self.embedder(rule))  # type: ignore[misc]
        candidate = KnowledgeRevision(
            record_id=ids["lesson"], knowledge_id=ids["lesson"], tenant_id=self.tenant_id, revision=1,
            observed_at=closed, effective_at=closed, confidence=float(self.lesson_confidence), rule=rule,
            memory_kind="lesson", applicability=(f"symbol:{symbol}",) if symbol else (),
            evidence_ids=(entry.record_id, exit_.record_id), outcome_id=record.record_id,
            model_version=self.model_version, vector_version=self.vector_version, embedding=vector,
        )
        verdict = self.warden.screen_and_quarantine(candidate, now=closed, require_corroboration=False)
        if not verdict.proceeds:
            return MemoryWriteReport(outcome.outcome_id, "quarantined", tuple(written), candidate.record_id,
                                     reason=verdict.reason)
        self.repository.propose_knowledge(candidate, **self._context(candidate.record_id, outcome.trace_id))
        return MemoryWriteReport(outcome.outcome_id, "written", tuple(written), candidate.record_id)

    def write_all(self, outcomes: Iterable[TradeOutcome]) -> list[MemoryWriteReport]:
        reports = []
        for outcome in outcomes:
            try:
                reports.append(self.write(outcome))
            except Exception as error:  # noqa: BLE001 - one bad outcome must not stop the batch
                reports.append(MemoryWriteReport(outcome.outcome_id, "skipped", reason=type(error).__name__))
        return reports


def _screen_event(warden: Any, record: Any, *, now: datetime) -> str:
    """Warden rules for an observation event; quarantines and returns a reason on failure.

    Events are roots (they carry their own provenance), so the candidate
    screen's evidence walk does not apply; the instruction-content and
    provenance rules do, and a failure is recorded in the same quarantine.
    """
    from market_agent.security.action_guardian import has_strong_instruction, instruction_labels

    labels: list[str] = []
    payload = record.model_dump(mode="json").get("payload", {}) or {}
    # Same flattening as the warden's record text: values only, no JSON syntax.
    text = " ".join(f"{key} {value}" for key, value in sorted(payload.items()) if value is not None)
    found = instruction_labels(text)
    if has_strong_instruction(found):
        labels.extend(["instruction_like_content", *(f"event:{label}" for label in found)])
    if not str(record.provenance.source_id or "").strip() or record.provenance.source_kind == "model":
        labels.append("missing_provenance")
    if not labels:
        return ""
    reason = "market observation failed: " + ", ".join(dict.fromkeys(labels))
    warden.quarantine.quarantine(warden.tenant_id, record.record_id, reason=reason, labels=tuple(labels), now=now)
    return reason


# --------------------------------------------------------------------------- CLI


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m market_agent.outcomes",
                                     description="Show recorded trade outcomes or score shadow intents.")
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("show", help="print outcomes from the JSONL log")
    show.add_argument("--path", default=os.getenv("OUTCOME_RECORDER_PATH", ""))
    shadow = sub.add_parser("shadow", help="score shadow intents from the convergence store")
    shadow.add_argument("--store", required=True)
    shadow.add_argument("--horizon", default="24h", choices=[name for name, _ in SHADOW_HORIZONS])
    args = parser.parse_args(argv)
    if args.command == "show":
        if not args.path:
            parser.error("set OUTCOME_RECORDER_PATH or pass --path")
        outcomes = OutcomeRecorder(args.path).read()
    else:
        from market_agent.convergence.store import ComparisonStore

        store = ComparisonStore(args.store)
        try:
            outcomes = shadow_outcomes(store.rows(), horizon=args.horizon)
        finally:
            store.close()
    for outcome in outcomes:
        print(json.dumps(outcome.to_dict(), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
