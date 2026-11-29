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
