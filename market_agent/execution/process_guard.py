"""Process-level safety for the trading agent.

``SingleInstanceLock`` stops two traders from running against the same
account and network on one host, which would place every decision twice.
It uses an advisory ``flock``, so the kernel releases it if the process dies.
A cross-host leader lock belongs with the shared Redis deployment (blueprint
REL-02 / SAFE-07); this covers the common single-machine case today.

``GracefulShutdown`` turns SIGTERM and SIGHUP into a shutdown *request*.
The main loop honours it at its next wait, never in the middle of sending an
order, so ``agent.shutdown()`` runs and no entry order is left half-sent. A
second signal forces an immediate exit.
"""

from __future__ import annotations

import fcntl
import os
import re
import signal
import threading
from pathlib import Path
from types import FrameType
from typing import Any, Callable, Iterable, Optional

DEFAULT_LOCK_DIR = "runtime/locks"


class InstanceAlreadyRunning(RuntimeError):
    pass


def trader_lock_name(account_address: str, network: str) -> str:
    account = re.sub(r"[^0-9a-z]", "", str(account_address or "").strip().lower()) or "unknown"
    net = re.sub(r"[^0-9a-z]", "", str(network or "").strip().lower()) or "unknown"
    return f"trader-{net}-{account}.lock"


class SingleInstanceLock:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        self._fd: Optional[int] = None

    @classmethod
    def for_trader(cls, env: Optional[dict] = None) -> "SingleInstanceLock":
        source = os.environ if env is None else env
        lock_dir = str(source.get("TRADER_LOCK_DIR", "") or DEFAULT_LOCK_DIR)
        name = trader_lock_name(source.get("HL_ACCOUNT_ADDRESS", ""), source.get("HYPERLIQUID_NETWORK", "mainnet"))
        return cls(Path(lock_dir) / name)

    def acquire(self) -> "SingleInstanceLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                holder = os.pread(fd, 64, 0).decode("utf-8", "replace").strip() or "unknown"
            finally:
                os.close(fd)
            raise InstanceAlreadyRunning(
                f"Another trader already holds {self.path} (pid {holder}); refusing to start a second one."
            ) from None
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"{os.getpid()}\n".encode("utf-8"), 0)
        self._fd = fd
        return self

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "SingleInstanceLock":
        return self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


class GracefulShutdown:
    def __init__(self, on_request: Optional[Callable[[], None]] = None):
        self.requested = threading.Event()
        self._on_request = on_request
        self._previous: dict[int, Any] = {}

    def _handle(self, signum: int, frame: Optional[FrameType]) -> None:
        if self.requested.is_set():
            raise KeyboardInterrupt(f"second signal {signum}: forcing exit")
        self.requested.set()
        print(f"[shutdown] signal {signum} received; stopping at the next loop boundary", flush=True)
        if self._on_request is not None:
            self._on_request()

    def install(self, signals: Iterable[int] = (signal.SIGTERM, signal.SIGHUP)) -> "GracefulShutdown":
        for signum in signals:
            self._previous[signum] = signal.signal(signum, self._handle)
        return self

    def restore(self) -> None:
        for signum, handler in self._previous.items():
            signal.signal(signum, handler)
        self._previous.clear()
