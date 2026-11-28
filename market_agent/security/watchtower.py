"""Watchtower: behaviour-over-time detectors beside the journal and audit stream (SEC-07).

Blueprint section 6.3. Statistics only, no model call. Each detection becomes

- a :class:`~market_agent.security.verdicts.SecurityVerdict` with
  ``stage="watchtower"`` (``block`` for critical, ``quarantine`` otherwise),
  counted in ``security_verdicts_total``;
- an incident in the incident store (:mod:`market_agent.security.incidents`),
  deduplicated per detector and subject so a persisting anomaly is one record.

Critical detections trip the trading halt (``HaltSwitch``). The Watchtower never
clears a halt; there is no code path here that calls ``resume``. A person does,
with ``python -m market_agent.execution resume``.

Detectors and their inputs:

==========================  ===============================================  ========
detector                    input                                            severity
==========================  ===============================================  ========
``journal_chain``           order journal ``verify()`` fails                 critical
``risk_rejection_burst``    risk-guard rejections in the journal, window     high
``drill_reached_gateway``   ``drill_blocked`` journal entries                high
``denied_burst``            denied auth/scope/capability audit events        high
``first_capability_use``    a capability never seen before (audit stream)    medium
``trade_frequency``         trading intents, last 24h vs 7-day baseline      high
``trade_reversals``         reversals, last 24h vs 7-day baseline            high
``new_symbol``              a symbol absent from the 7-day baseline          medium
``unexpected_principal``    API activity by a principal not expected         high
``unexpected_hours``        API activity outside the configured UTC hours    medium
``heartbeat_missing``       a job heartbeat older than two intervals         high
``verdict_rate``            security block/veto rate vs 7-day average        medium
``policy_drift``            running policy hash is not the latest release    high
==========================  ===============================================  ========

``policy_drift`` reads the running process's ``security_policy_info{preset,
hash}`` from ``WATCHTOWER_METRICS_URL`` when it is set, else the policy this
host would load now (``market_agent.security.policy.policy_info()``), and
compares the hash with the newest entry for that preset in
``security/policy/releases.json``. A policy that refuses to load is reported
the same way. The halt file path comes from ``TRADING_HALT_PATH``
(``risk_guard.halt_path_from_env``) without loading the policy, so a refused
policy never stops the Watchtower itself.

Heartbeats: each scheduled automation job writes
``runtime/heartbeats/<job>.json`` = ``{"job": ..., "last_run": <iso>,
"interval_seconds": <n>, "status": "ok"}`` (see :func:`write_heartbeat`).

Usage::

    python -m market_agent.security.watchtower run --once
    python -m market_agent.security.watchtower run --loop --interval 60

Configuration (environment):

``WATCHTOWER_WINDOW_SECONDS``        burst window (900)
``WATCHTOWER_REJECTION_BURST``       rejections in the window that alert (5)
``WATCHTOWER_DENIED_BURST``          denials in the window that alert (5)
``WATCHTOWER_BASELINE_MULTIPLIER``   last-24h count / 7-day daily mean that alerts (3)
``WATCHTOWER_MIN_TRADES``            last-24h trade count below which frequency never alerts (5)
``WATCHTOWER_EXPECTED_PRINCIPALS``   comma-separated principals; default: the API token file's
``WATCHTOWER_ACTIVE_HOURS_UTC``      e.g. ``6-22``; unset disables ``unexpected_hours``
``WATCHTOWER_HALT_SEVERITIES``       severities that trip the halt (``critical``)
``WATCHTOWER_STATE_PATH``            learned state (``runtime/security/watchtower_state.json``)
``WATCHTOWER_HEARTBEAT_DIR``         heartbeat directory (``runtime/heartbeats``)
``WATCHTOWER_METRICS_URL``           optional Prometheus ``/metrics`` URL for ``verdict_rate``
``SECURITY_AUDIT_LOG_PATH``          the API's security audit stream (JSONL)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from market_agent.execution.order_journal import OrderJournal
from market_agent.execution.risk_guard import HaltSwitch, halt_path_from_env
from market_agent.ops import trader_metrics
from market_agent.security.incidents import IncidentStore, now_iso
from market_agent.security.verdicts import Action, SecurityVerdict

DETECTOR_VERSION = "watchtower-v1"
DEFAULT_STATE_PATH = "runtime/security/watchtower_state.json"
DEFAULT_HEARTBEAT_DIR = "runtime/heartbeats"
DEFAULT_AUDIT_LOG_PATH = "runtime/security/api_audit.jsonl"
_NON_TRADE_ACTIONS = frozenset({"", "no_trade", "no_change"})
_DENIAL_EVENTS = frozenset({"auth_denied", "scope_denied", "capability_denied", "nonce_replay", "signature_denied"})


def _parse_ts(value: Any) -> Optional[datetime]:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), timezone.utc)
    try:
        parsed = datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _env_float(source: Mapping[str, str], name: str, default: float) -> float:
    try:
        return float(str(source.get(name, "") or default))
    except ValueError:
        return default


def _parse_hours(text: str) -> Optional[Tuple[int, int]]:
    match = re.fullmatch(r"\s*(\d{1,2})\s*-\s*(\d{1,2})\s*", text or "")
    if not match:
        return None
    start, end = int(match.group(1)), int(match.group(2))
    if not (0 <= start <= 24 and 0 <= end <= 24) or start == end:
        return None
    return start, end


def _in_hours(hour: int, window: Tuple[int, int]) -> bool:
    start, end = window
    return start <= hour < end if start < end else (hour >= start or hour < end)


def _principals_from_token_file(path_text: str) -> List[str]:
    if not path_text:
        return []
    try:
        data = json.loads(Path(path_text).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    tokens = data.get("tokens", data) if isinstance(data, dict) else {}
    principals = []
    if isinstance(tokens, dict):
        for entry in tokens.values():
            if isinstance(entry, dict) and entry.get("principal"):
                principals.append(str(entry["principal"]))
    return principals


@dataclass(frozen=True)
class WatchtowerConfig:
    window_seconds: float = 900.0
    rejection_burst: int = 5
    denied_burst: int = 5
    baseline_multiplier: float = 3.0
    min_trades: int = 5
    min_reversals: int = 3
    expected_principals: Tuple[str, ...] = ()
    active_hours_utc: Optional[Tuple[int, int]] = None
    halt_severities: Tuple[str, ...] = ("critical",)
    state_path: str = DEFAULT_STATE_PATH
    heartbeat_dir: str = DEFAULT_HEARTBEAT_DIR
    audit_log_path: str = DEFAULT_AUDIT_LOG_PATH
    metrics_url: str = ""
    policy_dir: str = ""

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "WatchtowerConfig":
        source = os.environ if env is None else env
        principals = [p.strip() for p in str(source.get("WATCHTOWER_EXPECTED_PRINCIPALS", "") or "").split(",") if p.strip()]
        if not principals:
            principals = _principals_from_token_file(str(source.get("MARKET_AGENT_API_TOKENS_FILE", "") or ""))
        halt = tuple(s.strip() for s in str(source.get("WATCHTOWER_HALT_SEVERITIES", "") or "critical").split(",") if s.strip())
        return cls(
            window_seconds=_env_float(source, "WATCHTOWER_WINDOW_SECONDS", 900.0),
            rejection_burst=int(_env_float(source, "WATCHTOWER_REJECTION_BURST", 5)),
            denied_burst=int(_env_float(source, "WATCHTOWER_DENIED_BURST", 5)),
            baseline_multiplier=_env_float(source, "WATCHTOWER_BASELINE_MULTIPLIER", 3.0),
            min_trades=int(_env_float(source, "WATCHTOWER_MIN_TRADES", 5)),
            expected_principals=tuple(principals),
            active_hours_utc=_parse_hours(str(source.get("WATCHTOWER_ACTIVE_HOURS_UTC", "") or "")),
            halt_severities=halt or ("critical",),
            state_path=str(source.get("WATCHTOWER_STATE_PATH", "") or DEFAULT_STATE_PATH),
            heartbeat_dir=str(source.get("WATCHTOWER_HEARTBEAT_DIR", "") or DEFAULT_HEARTBEAT_DIR),
            audit_log_path=str(source.get("SECURITY_AUDIT_LOG_PATH", "") or DEFAULT_AUDIT_LOG_PATH),
            metrics_url=str(source.get("WATCHTOWER_METRICS_URL", "") or ""),
        )


@dataclass(frozen=True)
class Detection:
    detector: str
    severity: str
    summary: str
    subject: str
    trace_ids: Tuple[str, ...] = ()
    components: Tuple[str, ...] = ()
    details: Mapping[str, Any] = field(default_factory=dict)

    @property
    def dedup_key(self) -> str:
        return f"watchtower:{self.detector}:{self.subject}"

    @property
    def risk_score(self) -> float:
        return {"critical": 1.0, "high": 0.8, "medium": 0.5, "low": 0.2}.get(self.severity, 0.5)


@dataclass
class WatchtowerReport:
    ran_at: str
    detections: List[Dict[str, Any]] = field(default_factory=list)
    halted: bool = False
    halt_tripped: bool = False
    errors: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def write_heartbeat(job: str, *, interval_seconds: float, status: str = "ok",
                    directory: Optional[str] = None, now: Optional[datetime] = None) -> Path:
    """Record that ``job`` ran. Automation jobs call this at the end of each run."""
    base = Path(directory or os.getenv("WATCHTOWER_HEARTBEAT_DIR", "") or DEFAULT_HEARTBEAT_DIR)
    base.mkdir(parents=True, exist_ok=True)
    target = base / f"{job}.json"
    payload = {
        "job": job,
        "last_run": (now or datetime.now(timezone.utc)).isoformat(),
        "interval_seconds": float(interval_seconds),
        "status": status,
    }
    fd, tmp = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(base))
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True)
    os.replace(tmp, target)
    return target


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError:
        return []
    rows: List[Dict[str, Any]] = []
    with handle:
        for line in handle:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _intent_action(entry: Mapping[str, Any]) -> str:
    request = (entry.get("payload") or {}).get("request") or {}
    args = request.get("args") or []
    decision = request.get("decision") or (args[0] if args and isinstance(args[0], dict) else {})
    return str((decision or {}).get("action", "") or "").lower()


def _parse_prometheus(text: str, metric: str) -> Dict[str, float]:
    """``{labels_text: value}`` for one metric in Prometheus text format."""
    values: Dict[str, float] = {}
    pattern = re.compile(r"^" + re.escape(metric) + r"(\{[^}]*\})?\s+([0-9eE+\-.]+)")
    for line in text.splitlines():
        match = pattern.match(line.strip())
        if match:
            try:
                values[match.group(1) or ""] = float(match.group(2))
            except ValueError:
                continue
    return values


class Watchtower:
    def __init__(
        self,
        *,
        journal: OrderJournal,
        incidents: IncidentStore,
        halt_switch: HaltSwitch,
        config: Optional[WatchtowerConfig] = None,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        metrics_fetcher: Optional[Callable[[str], str]] = None,
        policy_info: Optional[Callable[[], Mapping[str, str]]] = None,
        releases: Optional[Callable[[], Sequence[Mapping[str, Any]]]] = None,
    ) -> None:
        self.journal = journal
        self.incidents = incidents
        self.halt_switch = halt_switch
        self.config = config or WatchtowerConfig()
        self._clock = clock
        self._metrics_fetcher = metrics_fetcher
        self._policy_info = policy_info
        self._releases = releases

    @classmethod
    def from_env(cls) -> "Watchtower":
        return cls(
            journal=OrderJournal.from_env(),
            incidents=IncidentStore.from_env(),
            halt_switch=HaltSwitch(halt_path_from_env()),
            config=WatchtowerConfig.from_env(),
        )

    # ------------------------------------------------------------------ state

    def _load_state(self) -> Dict[str, Any]:
        try:
            data = json.loads(Path(self.config.state_path).read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_state(self, state: Mapping[str, Any]) -> None:
        path = Path(self.config.state_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(dict(state), handle, sort_keys=True)
        os.replace(tmp, path)

    # ------------------------------------------------------------------ detectors

    def detect_journal_chain(self, now: datetime) -> List[Detection]:
        result = self.journal.verify()
        if result.ok:
            return []
        return [Detection(
            "journal_chain", "critical",
            f"order journal chain verification failed ({len(result.errors)} problem(s))",
            subject=self.journal.path.name, components=("order_journal",),
            details={"path": str(self.journal.path), "errors": result.errors[:20], "entries": result.entries},
        )]

    def _journal_window(self, entries: Sequence[Mapping[str, Any]], start: datetime, end: datetime) -> List[Mapping[str, Any]]:
        selected = []
        for entry in entries:
            ts = _parse_ts(entry.get("ts"))
            if ts is not None and start <= ts <= end:
                selected.append(entry)
        return selected

    def detect_journal_behaviour(self, entries: Sequence[Mapping[str, Any]], now: datetime) -> List[Detection]:
        cfg = self.config
        detections: List[Detection] = []
        window = self._journal_window(entries, now - timedelta(seconds=cfg.window_seconds), now)
        rejections = [
            e for e in window
            if e.get("kind") == "risk_decision" and not ((e.get("payload") or {}).get("decision") or {}).get("allowed", True)
        ]
        if len(rejections) >= max(1, cfg.rejection_burst):
            codes = sorted({str(((e.get("payload") or {}).get("decision") or {}).get("code", "")) for e in rejections})
            detections.append(Detection(
                "risk_rejection_burst", "high",
                f"{len(rejections)} risk-guard rejections in {int(cfg.window_seconds)}s",
                subject="executor", trace_ids=tuple(sorted({str(e.get("trace_id") or "") for e in rejections} - {""})),
                components=("risk_guard",), details={"count": len(rejections), "codes": codes},
            ))
        drills = [e for e in window if e.get("kind") == "drill_blocked"]
        for entry in drills:
            trace_id = str(entry.get("trace_id") or "")
            detections.append(Detection(
                "drill_reached_gateway", "high",
                "a production drill reached the execution gateway (blocked there)",
                subject=trace_id or str(entry.get("seq")), trace_ids=(trace_id,) if trace_id else (),
                components=("execution_gateway",), details={"seq": entry.get("seq"), "detected_ts": entry.get("ts")},
            ))
        detections.extend(self._trade_baseline(entries, now))
        return detections

    def _trades(self, entries: Iterable[Mapping[str, Any]]) -> List[Tuple[datetime, str, str]]:
        trades = []
        for entry in entries:
            if entry.get("kind") != "intent" or (entry.get("payload") or {}).get("phase") != "requested":
                continue
            action = _intent_action(entry)
            if action in _NON_TRADE_ACTIONS:
                continue
            ts = _parse_ts(entry.get("ts"))
            if ts is None:
                continue
            trades.append((ts, str((entry.get("payload") or {}).get("symbol", "") or ""), action))
        return sorted(trades)

    @staticmethod
    def _reversals(trades: Sequence[Tuple[datetime, str, str]]) -> List[Tuple[datetime, str, str]]:
        last_side: Dict[str, str] = {}
        reversals = []
        for ts, symbol, action in trades:
            side = "long" if action.endswith("long") else "short" if action.endswith("short") else ""
            if action.startswith("reverse_") or (side and last_side.get(symbol) and last_side[symbol] != side):
                reversals.append((ts, symbol, action))
            if side:
                last_side[symbol] = side
        return reversals

    def _trade_baseline(self, entries: Sequence[Mapping[str, Any]], now: datetime) -> List[Detection]:
        cfg = self.config
        trades = self._trades(entries)
        if not trades:
            return []
        recent_start = now - timedelta(hours=24)
        baseline_start = now - timedelta(days=8)
        oldest_ts = _parse_ts(entries[0].get("ts")) if entries else None
        if oldest_ts is None or oldest_ts > now - timedelta(days=2):
            return []  # not enough history for a baseline yet
        baseline_days = max(1.0, min(7.0, (recent_start - max(oldest_ts, baseline_start)).total_seconds() / 86400.0))
        recent = [t for t in trades if t[0] >= recent_start]
        baseline = [t for t in trades if baseline_start <= t[0] < recent_start]
        detections: List[Detection] = []
        daily_mean = len(baseline) / baseline_days
        if len(recent) >= cfg.min_trades and len(recent) > cfg.baseline_multiplier * max(daily_mean, 1.0):
            detections.append(Detection(
                "trade_frequency", "high",
                f"{len(recent)} trading intents in 24h against a 7-day daily mean of {daily_mean:.1f}",
                subject="all", components=("trader",),
                details={"recent": len(recent), "baseline_daily_mean": daily_mean},
            ))
        recent_rev = [t for t in self._reversals(trades) if t[0] >= recent_start]
        baseline_rev = [t for t in self._reversals(trades) if baseline_start <= t[0] < recent_start]
        rev_mean = len(baseline_rev) / baseline_days
        if len(recent_rev) >= cfg.min_reversals and len(recent_rev) > cfg.baseline_multiplier * max(rev_mean, 1.0):
            detections.append(Detection(
                "trade_reversals", "high",
                f"{len(recent_rev)} reversals in 24h against a 7-day daily mean of {rev_mean:.1f}",
                subject="all", components=("trader",),
                details={"recent": len(recent_rev), "baseline_daily_mean": rev_mean},
            ))
        baseline_symbols = {t[1] for t in baseline}
        if baseline_symbols:
            for symbol in sorted({t[1] for t in recent} - baseline_symbols):
                detections.append(Detection(
                    "new_symbol", "medium", f"trading intent on {symbol}, absent from the 7-day baseline",
                    subject=symbol, components=("trader",), details={"baseline_symbols": sorted(baseline_symbols)},
                ))
        return detections

    def detect_audit(self, events: Sequence[Mapping[str, Any]], now: datetime, state: Dict[str, Any]) -> List[Detection]:
        cfg = self.config
        detections: List[Detection] = []
        last_seen = _parse_ts(state.get("audit_cursor_ts")) or (now - timedelta(seconds=cfg.window_seconds))
        window_start = now - timedelta(seconds=cfg.window_seconds)
        windowed = [e for e in events if (_parse_ts(e.get("ts")) or now) >= window_start]
        fresh = [e for e in events if (_parse_ts(e.get("ts")) or now) > last_seen]
        denials = [e for e in windowed if e.get("event") in _DENIAL_EVENTS]
        if len(denials) >= max(1, cfg.denied_burst):
            detections.append(Detection(
                "denied_burst", "high",
                f"{len(denials)} denied requests or capabilities in {int(cfg.window_seconds)}s",
                subject="api", components=("backend_api",),
                trace_ids=tuple(sorted({str(e.get("trace_id") or "") for e in denials} - {""}))[:50],
                details={"count": len(denials), "events": sorted({str(e.get("event")) for e in denials})},
            ))
        seen = state.get("capabilities_seen")
        learning = not isinstance(seen, list)
        known = set(seen or [])
        for event in fresh:
            if event.get("event") != "capability_used":
                continue
            capability = str(event.get("action") or event.get("capability") or "")
            if capability and capability not in known:
                known.add(capability)
                if not learning:
                    detections.append(Detection(
                        "first_capability_use", "medium", f"first-ever use of capability {capability!r}",
                        subject=capability, components=("backend_api",),
                        trace_ids=(str(event.get("trace_id")),) if event.get("trace_id") else (),
                        details={"principal": event.get("principal")},
                    ))
        state["capabilities_seen"] = sorted(known)
        expected = set(cfg.expected_principals)
        for event in fresh:
            if event.get("event") != "api_request":
                continue
            principal = str(event.get("principal") or "")
            if expected and principal and principal not in expected:
                detections.append(Detection(
                    "unexpected_principal", "high", f"API activity from unexpected principal {principal!r}",
                    subject=principal, components=("backend_api",),
                    details={"route": event.get("route"), "ip": event.get("ip")},
                ))
            ts = _parse_ts(event.get("ts"))
            if cfg.active_hours_utc and ts is not None and not _in_hours(ts.hour, cfg.active_hours_utc):
                detections.append(Detection(
                    "unexpected_hours", "medium",
                    f"API activity by {principal or 'unknown'} at {ts.strftime('%H:%M')} UTC, outside "
                    f"{cfg.active_hours_utc[0]}-{cfg.active_hours_utc[1]}",
                    subject=f"{principal}:{ts.date().isoformat()}", components=("backend_api",),
                    details={"route": event.get("route")},
                ))
        if events:
            newest = max((_parse_ts(e.get("ts")) or last_seen) for e in events)
            state["audit_cursor_ts"] = max(newest, last_seen).isoformat()
        # Unique by dedup key: one alert per subject per run.
        unique: Dict[str, Detection] = {}
        for item in detections:
            unique.setdefault(item.dedup_key, item)
        return list(unique.values())

    def detect_heartbeats(self, now: datetime) -> List[Detection]:
        detections: List[Detection] = []
        directory = Path(self.config.heartbeat_dir)
        if not directory.is_dir():
            return []
        for path in sorted(directory.glob("*.json")):
            if path.stem == "watchtower":
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                last_run = _parse_ts(data.get("last_run"))
                interval = float(data.get("interval_seconds") or 0)
            except (OSError, ValueError, TypeError, AttributeError):
                detections.append(Detection("heartbeat_missing", "high", f"heartbeat {path.name} is unreadable",
                                            subject=path.stem, components=(path.stem,)))
                continue
            if last_run is None or interval <= 0:
                continue
            late = (now - last_run).total_seconds()
            if late > 2 * interval:
                detections.append(Detection(
                    "heartbeat_missing", "high",
                    f"job {path.stem} missed two runs (last run {int(late)}s ago, interval {int(interval)}s)",
                    subject=path.stem, components=(path.stem,),
                    details={"last_run": data.get("last_run"), "interval_seconds": interval},
                ))
        return detections

    def detect_verdict_rate(self, now: datetime, state: Dict[str, Any]) -> List[Detection]:
        """Rise in security block/veto verdicts against the 7-day average, from ``/metrics``."""
        if not self.config.metrics_url:
            return []
        fetch = self._metrics_fetcher or _http_get_text
        try:
            text = fetch(self.config.metrics_url)
        except Exception as exc:  # reported, never fatal
            raise RuntimeError(f"metrics fetch failed: {type(exc).__name__}") from None
        total = sum(value for labels, value in _parse_prometheus(text, "security_verdicts_total").items()
                    if 'action="block"' in labels or 'action="veto"' in labels or 'action="quarantine"' in labels)
        samples = [s for s in state.get("verdict_samples", []) if isinstance(s, list) and len(s) == 2]
        samples.append([now.timestamp(), total])
        cutoff = (now - timedelta(days=8)).timestamp()
        samples = [s for s in samples if s[0] >= cutoff]
        state["verdict_samples"] = samples[-20000:]
        # Increase per sample pair, treating a drop as a process restart.
        increments = []
        for (t0, v0), (t1, v1) in zip(samples, samples[1:]):
            increments.append((t1, v1 - v0 if v1 >= v0 else v1))
        recent_cut = (now - timedelta(seconds=self.config.window_seconds)).timestamp()
        recent = sum(inc for ts, inc in increments if ts >= recent_cut)
        older = [(ts, inc) for ts, inc in increments if ts < recent_cut]
        if not older or samples[0][0] > (now - timedelta(days=1)).timestamp():
            return []
        span = max(self.config.window_seconds, recent_cut - samples[0][0])
        expected = sum(inc for _, inc in older) * self.config.window_seconds / span
        if recent >= 3 and recent > self.config.baseline_multiplier * max(expected, 1.0):
            return [Detection(
                "verdict_rate", "medium",
                f"{int(recent)} security blocks/vetoes in {int(self.config.window_seconds)}s against an expected {expected:.1f}",
                subject="security_verdicts", components=("security",),
                details={"recent": recent, "expected": expected},
            )]
        return []

    def _running_policy(self) -> Tuple[str, Dict[str, str]]:
        """(where it came from, {"preset", "hash"}) of the policy in force."""
        if self.config.metrics_url:
            fetch = self._metrics_fetcher or _http_get_text
            text = fetch(self.config.metrics_url)
            for labels, value in _parse_prometheus(text, "security_policy_info").items():
                if value != 1.0:
                    continue
                found = dict(re.findall(r'(\w+)="([^"]*)"', labels))
                if found.get("hash"):
                    return "metrics", {"preset": found.get("preset", ""), "hash": found["hash"]}
            raise RuntimeError("security_policy_info is not exported by the metrics endpoint")
        if self._policy_info is not None:
            return "policy_info", dict(self._policy_info())
        from market_agent.security import policy

        return "policy_info", dict(policy.policy_info())

    def _release_list(self) -> List[Mapping[str, Any]]:
        if self._releases is not None:
            return list(self._releases())
        from market_agent.security import policy

        return list(policy.load_releases(Path(self.config.policy_dir) if self.config.policy_dir else None))

    def detect_policy_drift(self, now: datetime) -> List[Detection]:
        del now
        try:
            origin, running = self._running_policy()
        except Exception as exc:  # a policy that refuses to load is itself the finding
            return [Detection(
                "policy_drift", "high", f"the running security policy could not be read: {type(exc).__name__}: {exc}",
                subject="security_policy", components=("security_policy",),
                details={"error": f"{type(exc).__name__}: {exc}"},
            )]
        preset = str(running.get("preset", "") or "")
        digest = str(running.get("hash", "") or "")
        latest = None
        for release in self._release_list():
            if str(release.get("preset", "")) == preset:
                latest = release  # releases.json is append-only: the last entry is the newest
        if latest is not None and str(latest.get("hash", "")) == digest:
            return []
        summary = (f"running {preset or '?'} policy {digest[:12] or '?'} is not the latest release "
                   f"({str(latest.get('hash', ''))[:12] if latest else 'no release for this preset'})")
        return [Detection(
            "policy_drift", "high", summary, subject=f"policy:{preset}", components=("security_policy",),
            details={"source": origin, "preset": preset, "running_hash": digest,
                     "latest_release_hash": str(latest.get("hash", "")) if latest else None,
                     "latest_release_at": latest.get("approved_at") if latest else None},
        )]

    # ------------------------------------------------------------------ run

    def _record(self, detection: Detection, report: WatchtowerReport) -> None:
        action: Action = "block" if detection.severity == "critical" else "quarantine"
        verdict = SecurityVerdict(
            subject_id=detection.dedup_key, stage="watchtower", action=action, risk_score=detection.risk_score,
            labels=(detection.detector, detection.severity), detector_versions=(DETECTOR_VERSION,),
            reason=detection.summary,
        )
        trader_metrics.record_security_verdict("watchtower", action)
        incident = self.incidents.open_incident(
            "watchtower", detection.severity, title=detection.summary,
            trace_ids=detection.trace_ids, components=detection.components, dedup_key=detection.dedup_key,
            details={"detector": detection.detector, "verdict": verdict.as_dict(), **dict(detection.details)},
        )
        halted_now = False
        if detection.severity in self.config.halt_severities:
            before = self.halt_switch.is_halted()
            self.halt_switch.halt(f"watchtower {detection.detector}: {detection.summary}", actor="watchtower")
            halted_now = not before
            report.halt_tripped = report.halt_tripped or halted_now
            if incident.contained_at is None:
                incident = self.incidents.update(incident.id, status="contained", contained_at=now_iso())
        report.detections.append({
            "detector": detection.detector, "severity": detection.severity, "summary": detection.summary,
            "verdict_id": verdict.verdict_id, "action": action, "incident_id": incident.id,
            "trace_ids": list(detection.trace_ids), "halt_tripped": halted_now,
        })

    def run_once(self) -> WatchtowerReport:
        now = self._clock()
        report = WatchtowerReport(ran_at=now.isoformat())
        state = self._load_state()
        detections: List[Detection] = []
        steps: List[Tuple[str, Callable[[], List[Detection]]]] = [
            ("journal_chain", lambda: self.detect_journal_chain(now)),
            ("journal_behaviour", lambda: self.detect_journal_behaviour(list(self.journal.iter_entries()), now)),
            ("audit", lambda: self.detect_audit(_read_jsonl(Path(self.config.audit_log_path)), now, state)),
            ("heartbeats", lambda: self.detect_heartbeats(now)),
            ("verdict_rate", lambda: self.detect_verdict_rate(now, state)),
            ("policy_drift", lambda: self.detect_policy_drift(now)),
        ]
        for name, step in steps:
            try:
                detections.extend(step())
            except Exception as exc:  # one broken detector must not hide the others
                report.errors.append(f"{name}: {type(exc).__name__}: {exc}")
        # A persisting anomaly is recorded once per window, not on every run.
        alerted = {key: ts for key, ts in dict(state.get("alerted", {}) or {}).items()
                   if (_parse_ts(ts) or now) > now - timedelta(seconds=self.config.window_seconds)}
        for detection in detections:
            if detection.dedup_key in alerted:
                if detection.severity in self.config.halt_severities:
                    self.halt_switch.halt(f"watchtower {detection.detector}: {detection.summary}", actor="watchtower")
                continue
            alerted[detection.dedup_key] = now.isoformat()
            try:
                self._record(detection, report)
            except Exception as exc:
                report.errors.append(f"record {detection.detector}: {type(exc).__name__}")
                if detection.severity in self.config.halt_severities:
                    # Recording failed; containment still happens.
                    self.halt_switch.halt(f"watchtower {detection.detector}: {detection.summary}", actor="watchtower")
                    report.halt_tripped = True
        state["alerted"] = alerted
        state["last_run"] = now.isoformat()
        try:
            self._save_state(state)
        except OSError as exc:
            report.errors.append(f"state: {exc.strerror}")
        report.halted = self.halt_switch.is_halted()
        try:
            write_heartbeat("watchtower", interval_seconds=60.0, directory=self.config.heartbeat_dir, now=now,
                            status="ok" if not report.errors else "degraded")
        except OSError:
            pass
        return report


def _http_get_text(url: str) -> str:
    import requests

    response = requests.get(url, timeout=10.0)
    response.raise_for_status()
    return str(response.text)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m market_agent.security.watchtower")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run the detectors")
    mode = run.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--loop", action="store_true")
    run.add_argument("--interval", type=float, default=60.0, help="Seconds between loop runs")
    args = parser.parse_args(argv)
    watchtower = Watchtower.from_env()
    while True:
        report = watchtower.run_once()
        print(json.dumps(report.as_dict(), sort_keys=True, default=str), flush=True)
        if args.once:
            return 1 if report.errors else 0
        time.sleep(max(5.0, float(args.interval)))


if __name__ == "__main__":
    sys.exit(main())
