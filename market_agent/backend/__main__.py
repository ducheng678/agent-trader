from __future__ import annotations

import logging
import signal

import uvicorn

from market_agent.backend.api import create_app
from market_agent.backend.governed_bootstrap import create_governed_app_from_environment
from market_agent.backend.settings import BackendSettings


if __name__ == "__main__":
    bootstrap_settings = BackendSettings.from_env().validate()
    if bootstrap_settings.environment in {"production", "prod", "staging"}:
        app = create_governed_app_from_environment(bootstrap_settings)
    else:
        app = create_app()
    container = app.state.container
    settings = container.settings
    watcher = getattr(container, "config_version_watcher", None)
    if watcher is not None:
        # ENG-09: SIGHUP (systemctl reload) re-reads the configuration-version pointer.
        watcher.install_sighup()
    elif hasattr(signal, "SIGHUP"):
        # No pointer configured: a reload must not terminate the process.
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    # REL-05 drain on SIGTERM: uvicorn stops accepting connections and lets
    # open requests finish (bounded by the drain deadline); then the task
    # queue stops taking work and finishes or requeues in-flight tasks.
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        log_config=None,
        timeout_graceful_shutdown=max(1, int(settings.drain_deadline_seconds // 2) or 1),
    )
    if getattr(container, "drain_report", None) is None:
        report = container.drain_and_shutdown()
        logging.getLogger("market_agent.backend").info("backend stopped: %s", report.as_dict())
