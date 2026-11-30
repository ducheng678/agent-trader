"""ENG-09 wiring: SIGHUP (systemd ExecReload) never kills the trader."""

from __future__ import annotations

import os
import signal

import pytest

import unified_market_agent


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform")
def test_sighup_is_harmless_without_a_config_pointer(monkeypatch):
    monkeypatch.delenv("MARKET_AGENT_CONFIG_VERSION_FILE", raising=False)
    previous = signal.getsignal(signal.SIGHUP)
    try:
        assert unified_market_agent._install_config_version_reload() is None
        handler = signal.getsignal(signal.SIGHUP)
        assert callable(handler) and handler not in (signal.SIG_DFL, signal.SIG_IGN)
        os.kill(os.getpid(), signal.SIGHUP)  # would terminate the process with the default action
    finally:
        signal.signal(signal.SIGHUP, previous)


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform")
def test_main_installs_graceful_shutdown_on_sigterm_only():
    import inspect

    source = inspect.getsource(unified_market_agent.main)
    reload_at = source.index("_install_config_version_reload()")
    shutdown_at = source.index("shutdown.install(")
    assert reload_at < shutdown_at
    assert "shutdown.install((signal.SIGTERM,))" in source


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on this platform")
def test_sighup_after_shutdown_install_does_not_request_shutdown(monkeypatch):
    from market_agent.execution.process_guard import GracefulShutdown

    monkeypatch.delenv("MARKET_AGENT_CONFIG_VERSION_FILE", raising=False)
    previous = {s: signal.getsignal(s) for s in (signal.SIGHUP, signal.SIGTERM)}
    try:
        unified_market_agent._install_config_version_reload()
        shutdown = GracefulShutdown().install((signal.SIGTERM,))
        os.kill(os.getpid(), signal.SIGHUP)
        assert not shutdown.requested.is_set()
        shutdown.restore()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
