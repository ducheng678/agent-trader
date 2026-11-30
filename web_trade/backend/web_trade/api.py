from __future__ import annotations

import hmac
import ipaddress
import logging
import os
import re
import socket
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from threading import RLock
from typing import Any, Dict, Iterator, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from market_agent.execution import order_journal
from market_agent.ops import structured_logging
from market_agent.security.environment import is_strict
from web_trade.backend.web_trade.service import WebTradeService

_logger = logging.getLogger("web_trade.api")


class LeverageRequest(BaseModel):
    leverage: int
    # The reopen after the close is a risk increase: strict mode needs its stop.
    stop_price: float = 0.0


class MarginRequest(BaseModel):
    direction: str
    amount_usd: float
    safety_buffer_usd: Optional[float] = None


class OrderRequest(BaseModel):
    symbol: str
    order_type: str
    side: str
    margin_usd: float = 0.0
    leverage: int = 0
    limit_price: float = 0.0
    reduce_only: bool = False
    close_all: bool = False
    position_action: str = "open"
    # SAFE-01: the planned stop of a risk-increasing order. Required in strict
    # mode unless the order is reduce_only.
    stop_price: float = 0.0


class TpslRequest(BaseModel):
    take_profit_price: float = 0.0
    stop_loss_price: float = 0.0


class FavoritesRequest(BaseModel):
    symbols: list[str]


MIN_ADMIN_TOKEN_LENGTH = 24
_WEAK_TOKENS = {"change-this-token", "replace-with-api-token"}
# The one admin token belongs to one named operator (SAFE-06): manual orders
# are journaled with this identity. Default when WEB_TRADE_OPERATOR is unset.
DEFAULT_OPERATOR = "web_trade_admin"
_OPERATOR_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@-]{0,63}$")
TRACE_HEADER = "X-Trace-Id"


def configured_operator() -> str:
    """The operator the admin token authenticates (``WEB_TRADE_OPERATOR``) when no proxy identity is present."""
    value = str(os.getenv("WEB_TRADE_OPERATOR", "") or "").strip() or DEFAULT_OPERATOR
    if not _OPERATOR_PATTERN.fullmatch(value):
        raise HTTPException(status_code=500, detail="WEB_TRADE_OPERATOR must be a short operator id")
    return value


# --------------------------------------------------------------------------- the trusted access proxy (SAFE-06)
#
# web_trade runs behind Caddy + oauth2-proxy (deploy/edge/). The signed-in
# identity and the client address reach it as request headers, which anyone
# can also send. They are believed only when the TCP peer is one of
# WEB_TRADE_TRUSTED_PROXIES (comma-separated IPs, CIDRs or host names such as
# the Compose service "caddy"); from any other peer they are ignored.
#
#   identity   X-Forwarded-Email, X-Auth-Request-Email or X-Auth-Request-User
#              (oauth2-proxy; Caddy's forward_auth copies them), journaled as
#              the manual order's operator instead of WEB_TRADE_OPERATOR
#   client IP  the right-most X-Forwarded-For entry that is not itself a
#              trusted proxy
#
# In strict mode with WEB_TRADE_TRUSTED_PROXIES set, every authenticated
# request must come through the proxy with an identity (401 otherwise): no
# manual order is journaled under the static operator.

TRUSTED_PROXIES_ENV = "WEB_TRADE_TRUSTED_PROXIES"
IDENTITY_HEADERS = ("x-forwarded-email", "x-auth-request-email", "x-auth-request-user")
_IDENTITY_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@+-]{0,253}$")
_RESOLVE_TTL_SECONDS = 60.0
_resolved: dict[str, tuple[float, list[Any]]] = {}
_resolved_lock = RLock()

Network = ipaddress.IPv4Network | ipaddress.IPv6Network


def _resolve(name: str) -> list[Network]:
    now = time.monotonic()
    with _resolved_lock:
        cached = _resolved.get(name)
        if cached and now - cached[0] < _RESOLVE_TTL_SECONDS:
            return list(cached[1])
    networks: list[Network] = []
    try:
        for info in socket.getaddrinfo(name, None, proto=socket.IPPROTO_TCP):
            networks.append(ipaddress.ip_network(str(info[4][0]).split("%", 1)[0]))
    except (OSError, ValueError):
        networks = []
    with _resolved_lock:
        _resolved[name] = (now, networks)
    return networks


def trusted_proxy_networks(env: Optional[Dict[str, str]] = None) -> list[Network]:
    """The configured trusted proxies (``WEB_TRADE_TRUSTED_PROXIES``) as networks; empty: none."""
    raw = str((os.environ if env is None else env).get("WEB_TRADE_TRUSTED_PROXIES", "") or "")
    networks: list[Network] = []
    for item in (part.strip() for part in raw.split(",")):
        if not item:
            continue
        try:
            networks.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            networks.extend(_resolve(item))
    return networks


def _parse_ip(value: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    text = str(value or "").strip().strip('"')
    if text.startswith("[") and "]" in text:  # [v6]:port
        text = text[1:text.index("]")]
    elif text.count(":") == 1 and "." in text:  # v4:port
        text = text.split(":", 1)[0]
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return None
    mapped = getattr(address, "ipv4_mapped", None)
    return mapped or address


def _is_trusted(address: Any, networks: list[Network]) -> bool:
    return address is not None and any(address.version == net.version and address in net for net in networks)


def peer_address(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def from_trusted_proxy(request: Request) -> bool:
    return _is_trusted(_parse_ip(peer_address(request)), trusted_proxy_networks())


def forwarded_client_ip(request: Request) -> str:
    """The client address: from ``X-Forwarded-For`` only when the peer is a trusted proxy, else the peer."""
    peer = peer_address(request)
    networks = trusted_proxy_networks()
    if not _is_trusted(_parse_ip(peer), networks):
        return peer
    hops = [hop for header in request.headers.getlist("x-forwarded-for") for hop in header.split(",")]
    for hop in reversed(hops):
        address = _parse_ip(hop)
        if address is None:
            break  # a malformed entry: nothing left of it is trustworthy
        if not _is_trusted(address, networks):
            return str(address)
    return peer


def proxy_identity(request: Request) -> str:
    """The signed-in identity oauth2-proxy forwarded, only from a trusted proxy ("" otherwise)."""
    if not from_trusted_proxy(request):
        return ""
    for name in IDENTITY_HEADERS:
        value = str(request.headers.get(name, "") or "").strip()
        if value:
            if not _IDENTITY_PATTERN.fullmatch(value):
                raise HTTPException(status_code=401, detail="Unauthorized")
            return value.lower()
    return ""


class TokenAuth:
    """Bearer-token check with constant-time comparison and failure lockout.

    This app can place real orders, so it is treated as an admin surface:
    the token must be long, a burst of failures from one client locks that
    client out, and nothing about the expected token leaks through timing.
    """

    def __init__(
        self,
        *,
        max_failures: int = 10,
        window_seconds: float = 300.0,
        lockout_seconds: float = 900.0,
        clock=time.monotonic,
    ):
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self.lockout_seconds = lockout_seconds
        self._clock = clock
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._locked_until: dict[str, float] = {}
        self._lock = RLock()

    @staticmethod
    def client_key(request: Request) -> str:
        """Lockout key: the client address the trusted proxy forwarded, plus the proxy identity.

        Never a header a client can set for itself: ``X-Forwarded-For`` and
        the identity count only when the TCP peer is a trusted proxy
        (``WEB_TRADE_TRUSTED_PROXIES``), and ``cf-connecting-ip`` is ignored.
        Behind one Caddy every request has Caddy's address, so the forwarded
        client address (and identity) keeps one client's failures from
        locking everyone out.
        """
        identity = proxy_identity(request)
        client = forwarded_client_ip(request)
        return f"{client}|{identity}" if identity else client

    def verify(self, request: Request, authorization: str) -> str:
        """Check the bearer token; returns the authenticated operator (the principal)."""
        expected = str(os.getenv("WEB_ADMIN_TOKEN", "") or "").strip()
        if not expected:
            raise HTTPException(status_code=500, detail="WEB_ADMIN_TOKEN is required")
        if len(expected) < MIN_ADMIN_TOKEN_LENGTH or expected in _WEAK_TOKENS:
            raise HTTPException(
                status_code=500,
                detail=f"WEB_ADMIN_TOKEN must be at least {MIN_ADMIN_TOKEN_LENGTH} random characters",
            )
        key = self.client_key(request)
        identity = proxy_identity(request)
        now = self._clock()
        with self._lock:
            locked_until = self._locked_until.get(key, 0.0)
            if locked_until > now:
                raise HTTPException(
                    status_code=429,
                    detail="Too many failed attempts",
                    headers={"Retry-After": str(int(locked_until - now) + 1)},
                )
        prefix = "Bearer "
        supplied = authorization[len(prefix):].strip() if authorization.startswith(prefix) else ""
        token_ok = bool(supplied) and hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8"))
        if token_ok and identity:
            with self._lock:
                self._failures.pop(key, None)
            return identity
        if token_ok and not (is_strict() and trusted_proxy_networks()):
            with self._lock:
                self._failures.pop(key, None)
            return configured_operator()
        if token_ok:
            # Strict mode behind the access proxy: a request without the
            # signed-in identity did not come through it.
            _logger.warning("web_trade: authenticated request without a proxy identity refused (peer %s)",
                            peer_address(request))
        with self._lock:
            failures = self._failures[key]
            failures.append(now)
            while failures and now - failures[0] > self.window_seconds:
                failures.popleft()
            if len(failures) >= self.max_failures:
                self._locked_until[key] = now + self.lockout_seconds
                failures.clear()
        raise HTTPException(status_code=401, detail="Unauthorized")


def _require_token(request: Request, authorization: str = Header(default="")) -> None:
    principal = request.app.state.token_auth.verify(request, authorization)
    request.state.web_trade_operator = str(principal or "") or configured_operator()


def _journal_manual(kind: str, payload: Dict[str, Any], trace_id: str) -> bool:
    try:
        journal = order_journal.default_journal()
        if journal is None:
            return not order_journal.journal_required()
        journal.append(kind, payload, trace_id=trace_id)
        return True
    except Exception as exc:  # the journal error type, or an unusable key file
        _logger.error("web_trade manual-order journal write failed: %s", type(exc).__name__)
        return False


@contextmanager
def manual_order_context(request: Request, response: Response, action: str, details: Dict[str, Any]) -> Iterator[str]:
    """One trace id per web_trade request, with an origin record for the manual order (SAFE-06).

    The gateway refuses an untraced risk increase in strict mode; a manual
    order's trace is this request. Before the order the journal gets an
    ``intent`` entry with ``origin: manual`` and the authenticated operator,
    and after it a ``note`` with the outcome, both on the same trace id as
    the gateway's own entries for the order. In strict mode a request whose
    origin record cannot be journaled is refused before it reaches the exchange.
    """
    operator = str(getattr(request.state, "web_trade_operator", "") or "") or configured_operator()
    with structured_logging.bind_trace_id() as trace_id:
        response.headers[TRACE_HEADER] = trace_id
        origin = {"origin": "manual", "operator": operator, "surface": "web_trade", "action": action,
                  "request": structured_logging.redact(dict(details))}
        if not _journal_manual("intent", origin, trace_id) and order_journal.journal_required():
            raise HTTPException(status_code=503, detail="The order journal is unavailable; manual order refused.")
        outcome: Dict[str, Any] = {"origin": "manual", "operator": operator, "surface": "web_trade", "action": action}
        try:
            yield trace_id
        except HTTPException as exc:
            outcome["status"] = "rejected"
            outcome["http_status"] = exc.status_code
            raise
        except Exception as exc:
            outcome["status"] = "error"
            outcome["error"] = type(exc).__name__
            raise
        else:
            outcome["status"] = "completed"
        finally:
            _journal_manual("note", outcome, trace_id)


def signer_problems(env: Optional[Dict[str, str]] = None) -> list[str]:
    """Why web_trade may not start with this signer setup (SAFE-03), as for the trader.

    Orders are signed by the gateway executor: with ``HL_SIGNER=remote`` it
    signs through the signer daemon and never loads a key, so this process
    must hold none (no ``HL_SECRET_KEY``, no readable key file). Strict live
    mode requires ``HL_SIGNER=remote``.
    """
    from market_agent.execution.key_custody import signer_startup_problems
    from market_agent.execution.signer.client import remote_signer_problems, signer_mode

    problems = signer_startup_problems(env, probe=False)
    if not problems:
        try:
            remote = signer_mode(env) == "remote"
        except RuntimeError as exc:
            return [str(exc)]
        if remote:
            problems = remote_signer_problems(env, probe=False)
    return problems


def _public_session(payload: Dict[str, Any]) -> Dict[str, Any]:
    result = dict(payload)
    result["account_address"] = None
    return result


def _bad_request(exc: ValueError) -> HTTPException:
    return HTTPException(status_code=400, detail=str(exc))


def _docs_enabled() -> bool:
    return str(os.getenv("WEB_TRADE_ENABLE_DOCS", "") or "").strip().lower() in {"1", "true", "yes", "on"}


def create_app(service: WebTradeService | Any | None = None, *, token_auth: TokenAuth | None = None) -> FastAPI:
    trade_service = service
    service_lock = RLock()

    def get_trade_service() -> Any:
        nonlocal trade_service
        with service_lock:
            if trade_service is None:
                trade_service = WebTradeService()
            return trade_service

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        problems = signer_problems()
        if problems:
            raise RuntimeError("web_trade refuses to start: " + "; ".join(problems))
        get_trade_service()
        yield

    docs = _docs_enabled()
    app = FastAPI(
        title="Private Hyperliquid Trade Web",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )
    app.state.token_auth = token_auth or TokenAuth()

    @app.get("/api/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/session", dependencies=[Depends(_require_token)])
    def session() -> Dict[str, Any]:
        return _public_session(get_trade_service().session())

    @app.get("/api/markets", dependencies=[Depends(_require_token)])
    def markets() -> Any:
        return get_trade_service().markets()

    @app.get("/api/account", dependencies=[Depends(_require_token)])
    def account() -> Any:
        payload = get_trade_service().account()
        if isinstance(payload, dict):
            payload = dict(payload)
            payload["account_address"] = None
        return payload

    @app.get("/api/account/history", dependencies=[Depends(_require_token)])
    def account_history(window_days: int = 90) -> Any:
        payload = get_trade_service().account_history(window_days=window_days)
        if isinstance(payload, dict):
            payload = dict(payload)
            payload.pop("account_address", None)
        return payload

    @app.get("/api/market/{symbol}/snapshot", dependencies=[Depends(_require_token)])
    def market_snapshot(symbol: str, interval: str = "1m", window_seconds: int = 3600) -> Any:
        return get_trade_service().market_snapshot(symbol, interval=interval, window_seconds=window_seconds)

    @app.get("/api/market/{symbol}/book", dependencies=[Depends(_require_token)])
    def market_book(symbol: str) -> Any:
        return get_trade_service().market_book(symbol)

    @app.get("/api/market/{symbol}/bars", dependencies=[Depends(_require_token)])
    def market_bars(
        symbol: str,
        resolution: str = "1",
        from_s: Optional[int] = Query(default=None, alias="from"),
        to_s: Optional[int] = Query(default=None, alias="to"),
        count_back: Optional[int] = None,
    ) -> Any:
        try:
            return get_trade_service().market_bars(
                symbol,
                resolution=resolution,
                from_s=from_s,
                to_s=to_s,
                count_back=count_back,
            )
        except ValueError as exc:
            raise _bad_request(exc) from exc

    @app.get("/api/favorites/markets", dependencies=[Depends(_require_token)])
    def favorite_markets() -> Any:
        return get_trade_service().favorite_markets()

    @app.put("/api/favorites/markets", dependencies=[Depends(_require_token)])
    def update_favorite_markets(request: FavoritesRequest) -> Any:
        return get_trade_service().update_favorite_markets(request.symbols)

    @app.get("/api/positions/{symbol}/margin-limits", dependencies=[Depends(_require_token)])
    def margin_limits(symbol: str, safety_buffer_usd: Optional[float] = None) -> Any:
        try:
            return get_trade_service().margin_limits(symbol, safety_buffer_usd=safety_buffer_usd)
        except ValueError as exc:
            raise _bad_request(exc) from exc

    @app.post("/api/positions/{symbol}/leverage", dependencies=[Depends(_require_token)])
    def rebalance_leverage(symbol: str, request: LeverageRequest, http: Request, response: Response) -> Any:
        with manual_order_context(http, response, "rebalance_leverage", {"symbol": symbol, **request.model_dump()}):
            try:
                return get_trade_service().rebalance_leverage(symbol, request.leverage, stop_price=request.stop_price)
            except ValueError as exc:
                raise _bad_request(exc) from exc

    @app.post("/api/positions/{symbol}/margin", dependencies=[Depends(_require_token)])
    def update_margin(symbol: str, request: MarginRequest, http: Request, response: Response) -> Any:
        with manual_order_context(http, response, "update_margin", {"symbol": symbol, **request.model_dump()}):
            try:
                return get_trade_service().update_isolated_margin(
                    symbol,
                    request.direction,
                    request.amount_usd,
                    safety_buffer_usd=request.safety_buffer_usd,
                )
            except ValueError as exc:
                raise _bad_request(exc) from exc

    @app.post("/api/positions/{symbol}/tpsl", dependencies=[Depends(_require_token)])
    def set_position_tpsl(symbol: str, request: TpslRequest, http: Request, response: Response) -> Any:
        with manual_order_context(http, response, "set_position_tpsl", {"symbol": symbol, **request.model_dump()}):
            try:
                return get_trade_service().set_position_tpsl(
                    symbol=symbol,
                    take_profit_price=request.take_profit_price,
                    stop_loss_price=request.stop_loss_price,
                )
            except ValueError as exc:
                raise _bad_request(exc) from exc

    @app.post("/api/orders", dependencies=[Depends(_require_token)])
    def place_order(request: OrderRequest, http: Request, response: Response) -> Any:
        with manual_order_context(http, response, "place_order", request.model_dump()):
            try:
                return get_trade_service().place_order(
                    symbol=request.symbol,
                    order_type=request.order_type,
                    side=request.side,
                    margin_usd=request.margin_usd,
                    leverage=request.leverage,
                    limit_price=request.limit_price,
                    reduce_only=request.reduce_only,
                    close_all=request.close_all,
                    position_action=request.position_action,
                    stop_price=request.stop_price,
                )
            except ValueError as exc:
                raise _bad_request(exc) from exc

    frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    index_html = frontend_dist / "index.html"
    assets_dir = frontend_dist / "assets"
    if index_html.exists():
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

        @app.get("/", include_in_schema=False)
        def frontend_index() -> FileResponse:
            return FileResponse(index_html)

        @app.get("/{full_path:path}", include_in_schema=False)
        def frontend_fallback(full_path: str) -> FileResponse:
            if full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not Found")
            requested = (frontend_dist / full_path).resolve()
            if frontend_dist.resolve() in requested.parents and requested.is_file():
                return FileResponse(requested)
            return FileResponse(index_html)

    return app


app = create_app()
