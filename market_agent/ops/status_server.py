"""Loopback status endpoint for the trader and watcher processes (OBS-03).

``GET /healthz``  JSON liveness: loop tick age and the trading-halt state.
                  200 when the loop is ticking, 503 when it is stale.
``GET /metrics``  Prometheus text exposition of the process registry.

Health and metrics are separate endpoints, so a scrape never doubles as a
probe. The server binds 127.0.0.1 only; a sidecar or the node exporter's
textfile collector forwards it. Ports come from ``TRADER_STATUS_PORT`` (9310)
and ``WATCHER_STATUS_PORT`` (9311); set the variable to ``off`` to disable.

A halted trader is still healthy: the halt is reported, not treated as a
failure, so a supervisor does not restart the process and clear its state.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from market_agent.ops.metrics import CONTENT_TYPE, MetricsRegistry, default_registry

_logger = logging.getLogger("market_agent.ops.status_server")

DEFAULT_HOST = "127.0.0.1"
SERVICE_PORTS: dict[str, tuple[str, int]] = {
    "trader": ("TRADER_STATUS_PORT", 9310),
    "watcher": ("WATCHER_STATUS_PORT", 9311),
}
SERVICE_MAX_TICK_AGE: dict[str, tuple[str, float]] = {
    # The trader default is raised at runtime above the model-call budget;
    # see trader_model_call_budget_seconds().
    "trader": ("TRADER_MAX_LOOP_TICK_AGE_SECONDS", 120.0),
    "watcher": ("WATCHER_MAX_LOOP_TICK_AGE_SECONDS", 60.0),
}
# Slack on top of the model-call budget for the rest of one iteration.
TRADER_TICK_AGE_SLACK_SECONDS = 60.0
_DISABLED = {"off", "false", "no", "disabled", "none", "-1"}
_PROCESS_STARTED = time.time()
_PROCESS_STARTED_MONOTONIC = time.monotonic()

# --------------------------------------------------------------------------- heartbeats

_heartbeat_lock = threading.Lock()
_heartbeats: dict[str, float] = {}


def beat(name: str) -> None:
    """Record that loop ``name`` just completed an iteration."""
    with _heartbeat_lock:
        _heartbeats[str(name)] = time.monotonic()


def heartbeat_age(name: str) -> Optional[float]:
    """Seconds since the last :func:`beat` for ``name``; ``None`` before the first."""
    with _heartbeat_lock:
        last = _heartbeats.get(str(name))
    return None if last is None else max(0.0, time.monotonic() - last)


def reset_heartbeats() -> None:
    with _heartbeat_lock:
        _heartbeats.clear()


# --------------------------------------------------------------------------- halt state


def read_halt_status(env: Optional[Mapping[str, str]] = None) -> dict[str, Any]:
    """Halt state from ``HaltSwitch(RiskLimits.from_env().halt_path)``; fails closed to halted."""
    try:
        from market_agent.execution.risk_guard import HaltSwitch, RiskLimits

        return dict(HaltSwitch(RiskLimits.from_env(env).halt_path).status())
    except Exception as exc:  # pragma: no cover - defensive
        return {"halted": True, "reason": f"halt state unavailable: {type(exc).__name__}", "source": "error"}


# --------------------------------------------------------------------------- health


def _env_float(env: Mapping[str, str], name: str, default: float) -> float:
    try:
        value = float(str(env.get(name, "") or "").strip() or default)
    except ValueError:
        return default
    return value if value > 0 else default


def trader_model_call_budget_seconds(env: Optional[Mapping[str, str]] = None) -> float:
    """Worst-case wall time of the blocking model calls in one trader iteration.

    The playbook call (``OPENAI_ACTIVE_REQUEST_TIMEOUT_SECONDS``, default 180)
    and a synchronous passive judge (``OPENAI_PASSIVE_REQUEST_TIMEOUT_SECONDS``,
    default 60), each retried ``OPENAI_MAX_ATTEMPTS`` times (default 3).
    """
    source = os.environ if env is None else env
    active = _env_float(
        source, "OPENAI_ACTIVE_REQUEST_TIMEOUT_SECONDS", _env_float(source, "OPENAI_REQUEST_TIMEOUT_SECONDS", 180.0)
    )
    passive = _env_float(
        source, "OPENAI_PASSIVE_REQUEST_TIMEOUT_SECONDS", _env_float(source, "OPENAI_REQUEST_TIMEOUT_SECONDS", 60.0)
    )
    attempts = max(1, int(_env_float(source, "OPENAI_MAX_ATTEMPTS", 3.0)))
    return (active + passive) * attempts


def default_max_tick_age_seconds(service: str, env: Optional[Mapping[str, str]] = None) -> float:
    """Stale limit for ``service``: its env override, else the built-in default.

    For the trader the default is never below the model-call budget plus
    slack, so a slow but live model call is not reported as a dead loop.
    """
    source = os.environ if env is None else env
    age_env, age_default = SERVICE_MAX_TICK_AGE.get(service, (f"{service.upper()}_MAX_LOOP_TICK_AGE_SECONDS", 120.0))
    if str(source.get(age_env, "") or "").strip():
        return _env_float(source, age_env, age_default)
    if service == "trader":
        return max(age_default, trader_model_call_budget_seconds(source) + TRADER_TICK_AGE_SLACK_SECONDS)
    return age_default


def build_health(
    service: str,
    *,
    loop_name: Optional[str] = None,
    max_tick_age_seconds: Optional[float] = None,
    halt_reader: Callable[[], Mapping[str, Any]] = read_halt_status,
    env: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Health document for ``service``.

    ``ok`` is false when the loop has not ticked within ``max_tick_age_seconds``.
    Before the first tick the service reports ``starting`` (ok) for a start-up
    grace of ``<SERVICE>_STARTUP_GRACE_SECONDS`` (default: twice the stale
    limit), then fails closed with ``loop has never ticked``.
    """
    source = os.environ if env is None else env
    limit = float(max_tick_age_seconds) if max_tick_age_seconds else default_max_tick_age_seconds(service, source)
    grace = _env_float(source, f"{service.upper()}_STARTUP_GRACE_SECONDS", 2.0 * limit)
    uptime = time.monotonic() - _PROCESS_STARTED_MONOTONIC
    age = heartbeat_age(loop_name or f"{service}_loop")
    if age is None:
        ok = uptime <= grace
        reason = "starting" if ok else "loop has never ticked"
    else:
        ok = age <= limit
        reason = "" if ok else f"loop tick is {age:.1f}s old (limit {limit:.0f}s)"
    try:
        halt = dict(halt_reader() or {})
    except Exception as exc:
        halt = {"halted": True, "reason": f"halt state unavailable: {type(exc).__name__}", "source": "error"}
    document: dict[str, Any] = {
        "ok": bool(ok),
        "service": service,
        "pid": os.getpid(),
        "uptime_seconds": round(uptime, 3),
        "last_loop_tick_age_seconds": None if age is None else round(age, 3),
        "max_loop_tick_age_seconds": limit,
        "startup_grace_seconds": grace,
        "halted": bool(halt.get("halted")),
        "halt": halt,
    }
    if reason:
        document["reason"] = reason
    return document


# --------------------------------------------------------------------------- server


class StatusServer:
    """A daemon-thread HTTP server; :meth:`stop` shuts it down."""

    def __init__(
        self,
        service: str,
        *,
        host: str = DEFAULT_HOST,
        port: int = 0,
        registry: Optional[MetricsRegistry] = None,
        health: Optional[Callable[[], Mapping[str, Any]]] = None,
        before_scrape: Optional[list[Callable[[], None]]] = None,
    ) -> None:
        self.service = service
        self.registry = registry or default_registry()
        self.health = health or (lambda: build_health(service))
        self.before_scrape = list(before_scrape or [])
        server = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "agent-trader-status/1"

            def do_GET(self) -> None:  # noqa: N802 - http.server API
                path = self.path.split("?", 1)[0].rstrip("/") or "/"
                try:
                    if path == "/healthz":
                        server._run_hooks()
                        document = dict(server.health())
                        body = json.dumps(document, sort_keys=True, default=str).encode("utf-8")
                        self._send(200 if document.get("ok") else 503, "application/json", body)
                    elif path == "/metrics":
                        server._run_hooks()
                        self._send(200, CONTENT_TYPE, server.registry.render().encode("utf-8"))
                    else:
                        self._send(404, "application/json", b'{"error":"not_found"}')
                except Exception as exc:  # pragma: no cover - defensive
                    _logger.exception("status endpoint failed")
                    body = json.dumps({"ok": False, "error": type(exc).__name__}).encode("utf-8")
                    self._send(500, "application/json", body)

            def _send(self, status: int, content_type: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args: Any) -> None:
                return

        self._httpd = ThreadingHTTPServer((host, int(port)), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, name=f"{service}-status-server", daemon=True
        )

    @property
    def host(self) -> str:
        return str(self._httpd.server_address[0])

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def _run_hooks(self) -> None:
        for hook in self.before_scrape:
            try:
                hook()
            except Exception:
                _logger.warning("status scrape hook failed", exc_info=True)

    def start(self) -> "StatusServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def resolve_port(service: str, env: Optional[Mapping[str, str]] = None) -> Optional[int]:
    """Port for ``service`` from its env variable, ``None`` when disabled."""
    source = os.environ if env is None else env
    env_name, default = SERVICE_PORTS.get(service, (f"{service.upper()}_STATUS_PORT", 0))
    raw = str(source.get(env_name, "") or "").strip().lower()
    if raw in _DISABLED:
        return None
    if not raw:
        return default
    port = int(raw)
    if not 0 <= port <= 65535:
        raise ValueError(f"{env_name} must be 0-65535 or 'off', got {raw!r}")
    return port


def start_status_server(
    service: str,
    *,
    port: Optional[int] = None,
    host: Optional[str] = None,
    registry: Optional[MetricsRegistry] = None,
    health: Optional[Callable[[], Mapping[str, Any]]] = None,
    before_scrape: Optional[list[Callable[[], None]]] = None,
    env: Optional[Mapping[str, str]] = None,
) -> Optional[StatusServer]:
    """Start the status server for ``service`` (``trader`` or ``watcher``).

    Returns ``None`` when the port variable is ``off`` or the port cannot be
    bound; the process keeps running either way, and the failure is logged.
    """
    try:
        chosen = resolve_port(service, env) if port is None else int(port)
    except ValueError as exc:
        _logger.error("status server disabled: %s", exc)
        return None
    if chosen is None:
        return None
    if host is None:
        # Loopback unless explicitly widened, e.g. inside a container whose
        # published port is itself bound to the host's loopback.
        host = str((env if env is not None else os.environ).get("STATUS_BIND_HOST", "") or DEFAULT_HOST).strip()
    try:
        server = StatusServer(
            service, host=host, port=chosen, registry=registry, health=health, before_scrape=before_scrape
        ).start()
    except OSError as exc:
        _logger.error("status server for %s could not bind %s:%s: %s", service, host, chosen, exc)
        return None
    process_start = (registry or default_registry()).gauge(
        "process_start_time_seconds", "Start time of the process since the Unix epoch", ()
    )
    process_start.set(_PROCESS_STARTED)
    _logger.info("status server for %s listening on %s", service, server.url)
    return server
