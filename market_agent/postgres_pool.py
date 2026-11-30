"""Connection pooling for the PostgreSQL stores (REL-04).

Every PostgreSQL store in the repo takes a *connection factory*: a callable
that returns a DB-API connection, which the store closes when it is done
(``lambda: psycopg.connect(dsn)`` today, one TCP and TLS handshake per
operation). :func:`pooled_connection_factory` returns a drop-in replacement:
calling it checks a connection out of a bounded pool, and ``close()`` on that
connection returns it to the pool instead of closing it. No store has to
change to use it.

Backends:

* ``psycopg_pool.ConnectionPool`` when the ``psycopg_pool`` package is
  installed;
* otherwise :class:`BoundedConnectionPool`, a small pool with a hard upper
  bound, a checkout timeout, idle expiry and a rollback on return.

A connection is given back only in a clean state: any open transaction is
rolled back on return, and one that fails the rollback or reports itself
closed is discarded. After ``fork()`` the child gets a new pool (connections
are never shared across processes).

Environment::

    MARKET_AGENT_POSTGRES_POOL_MAX_SIZE         connections per process (default 10)
    MARKET_AGENT_POSTGRES_POOL_TIMEOUT_SECONDS  checkout wait before PoolTimeout (default 30)
    MARKET_AGENT_POSTGRES_POOL_MAX_IDLE_SECONDS idle connection lifetime (default 300)
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, Mapping, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_MAX_SIZE = 10
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_IDLE_SECONDS = 300.0


class PoolTimeout(RuntimeError):
    """No connection became free within the checkout timeout."""


class PoolClosed(RuntimeError):
    """The pool was closed."""


class PooledConnection:
    """A checked-out connection; ``close()`` hands it back to its pool. Everything else is delegated."""

    def __init__(self, connection: Any, release: Callable[[Any, bool], None]) -> None:
        self._connection = connection
        self._release: Optional[Callable[[Any, bool], None]] = release

    @property
    def raw(self) -> Any:
        return self._connection

    def close(self) -> None:
        release, self._release = self._release, None
        if release is not None:
            release(self._connection, False)

    def discard(self) -> None:
        """Close the underlying connection instead of returning it (it is known to be broken)."""
        release, self._release = self._release, None
        if release is not None:
            release(self._connection, True)

    def __enter__(self) -> "PooledConnection":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if exc_type is None:
            try:
                self._connection.commit()
            except Exception:
                self.discard()
                raise
        self.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)

    def __del__(self) -> None:  # a store that forgot close() must not leak a pool slot
        try:
            self.close()
        except Exception:  # noqa: S110 - finaliser
            pass


def _is_closed(connection: Any) -> bool:
    closed = getattr(connection, "closed", False)
    return bool(closed)


def _reset(connection: Any) -> bool:
    """Roll back whatever the borrower left open; ``False`` when the connection is unusable."""
    if _is_closed(connection):
        return False
    try:
        connection.rollback()
    except Exception:
        return False
    return not _is_closed(connection)


def _close_quietly(connection: Any) -> None:
    try:
        connection.close()
    except Exception:  # noqa: S110 - discarding a broken connection
        pass


class BoundedConnectionPool:
    """At most ``max_size`` connections from ``connect``; idle ones are reused (LIFO) and expire."""

    def __init__(self, connect: Callable[[], Any], *, max_size: int = DEFAULT_MAX_SIZE,
                 timeout: float = DEFAULT_TIMEOUT_SECONDS, max_idle_seconds: float = DEFAULT_MAX_IDLE_SECONDS,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if not callable(connect):
            raise TypeError("a connection factory is required")
        if int(max_size) < 1:
            raise ValueError("max_size must be at least 1")
        self._connect = connect
        self.max_size = int(max_size)
        self.timeout = float(timeout)
        self.max_idle_seconds = float(max_idle_seconds)
        self._clock = clock
        self._idle: Deque[Tuple[Any, float]] = deque()
        self._in_use = 0
        self._condition = threading.Condition()
        self._closed = False
        self.stats: Dict[str, int] = {"opened": 0, "reused": 0, "discarded": 0, "timeouts": 0}

    @property
    def size(self) -> int:
        with self._condition:
            return self._in_use + len(self._idle)

    @property
    def in_use(self) -> int:
        with self._condition:
            return self._in_use

    def getconn(self) -> Any:
        deadline = self._clock() + self.timeout
        with self._condition:
            while True:
                if self._closed:
                    raise PoolClosed("connection pool is closed")
                now = self._clock()
                while self._idle:
                    connection, idle_since = self._idle.pop()
                    if now - idle_since > self.max_idle_seconds or _is_closed(connection):
                        self.stats["discarded"] += 1
                        _close_quietly(connection)
                        continue
                    self._in_use += 1
                    self.stats["reused"] += 1
                    return connection
                if self._in_use < self.max_size:
                    self._in_use += 1
                    break
                remaining = deadline - now
                if remaining <= 0:
                    self.stats["timeouts"] += 1
                    raise PoolTimeout(f"no PostgreSQL connection free within {self.timeout:.1f}s "
                                      f"(pool size {self.max_size})")
                self._condition.wait(remaining)
        try:
            connection = self._connect()
        except BaseException:
            with self._condition:
                self._in_use -= 1
                self._condition.notify()
            raise
        with self._condition:
            self.stats["opened"] += 1
        return connection

    def putconn(self, connection: Any, discard: bool = False) -> None:
        usable = not discard and _reset(connection)
        with self._condition:
            self._in_use = max(0, self._in_use - 1)
            if usable and not self._closed:
                self._idle.append((connection, self._clock()))
            else:
                self.stats["discarded"] += 1
            self._condition.notify()
        if not usable or self._closed:
            _close_quietly(connection)

    def connection(self) -> PooledConnection:
        return PooledConnection(self.getconn(), self.putconn)

    def close(self) -> None:
        with self._condition:
            self._closed = True
            idle, self._idle = list(self._idle), deque()
            self._condition.notify_all()
        for connection, _ in idle:
            _close_quietly(connection)


class _PsycopgPoolAdapter:
    """``psycopg_pool.ConnectionPool`` behind the same ``connection()`` interface."""

    def __init__(self, pool: Any) -> None:
        self._pool = pool

    def connection(self) -> PooledConnection:
        connection = self._pool.getconn()
        return PooledConnection(connection, self._put)

    def _put(self, connection: Any, discard: bool) -> None:
        if discard:
            _close_quietly(connection)
        self._pool.putconn(connection)

    def close(self) -> None:
        self._pool.close()


def _env_number(env: Mapping[str, str], name: str, default: float) -> float:
    raw = str(env.get(name, "") or "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a number") from None
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def create_pool(dsn: str, *, env: Optional[Mapping[str, str]] = None, connect: Optional[Callable[[], Any]] = None) -> Any:
    """A pool for ``dsn``: psycopg_pool when installed (and no custom ``connect``), else the bounded pool."""
    source = os.environ if env is None else env
    max_size = int(_env_number(source, "MARKET_AGENT_POSTGRES_POOL_MAX_SIZE", DEFAULT_MAX_SIZE))
    timeout = _env_number(source, "MARKET_AGENT_POSTGRES_POOL_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)
    max_idle = _env_number(source, "MARKET_AGENT_POSTGRES_POOL_MAX_IDLE_SECONDS", DEFAULT_MAX_IDLE_SECONDS)
    if connect is None:
        try:
            from psycopg_pool import ConnectionPool
        except ImportError:
            ConnectionPool = None
        if ConnectionPool is not None:
            pool = ConnectionPool(dsn, min_size=0, max_size=max_size, timeout=timeout, max_idle=max_idle,
                                  open=True)
            return _PsycopgPoolAdapter(pool)
        import psycopg

        def connect() -> Any:
            return psycopg.connect(dsn)

    return BoundedConnectionPool(connect, max_size=max_size, timeout=timeout, max_idle_seconds=max_idle)


_pools_lock = threading.Lock()
_pools: Dict[Tuple[int, str], Any] = {}


def pooled_connection_factory(dsn: str, *, env: Optional[Mapping[str, str]] = None) -> Callable[[], PooledConnection]:
    """A connection factory backed by this process's pool for ``dsn`` (one pool per DSN and process)."""
    text = str(dsn or "").strip()
    if not text:
        raise ValueError("a PostgreSQL DSN is required")
    key = (os.getpid(), text)
    with _pools_lock:
        pool = _pools.get(key)
        if pool is None:
            for stale in [item for item in _pools if item[0] != key[0]]:
                _pools.pop(stale, None)  # inherited across fork(): never reuse a parent's sockets
            pool = create_pool(text, env=env)
            _pools[key] = pool
    return pool.connection


def close_pools() -> None:
    with _pools_lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        try:
            pool.close()
        except Exception:
            logger.debug("closing a PostgreSQL pool failed", exc_info=True)
