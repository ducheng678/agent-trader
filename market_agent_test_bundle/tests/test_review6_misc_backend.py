"""Review 6: timed-out synchronous handlers cannot starve health checks or pile up without bound."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from market_agent.backend.api import create_app
from market_agent.backend.container import BackendContainer
from market_agent.backend.errors import ConfigurationError
from market_agent.backend.settings import BackendSettings


def _settings(tmp_path: Path, **overrides) -> BackendSettings:
    values = dict(database_path=tmp_path / "jobs.sqlite3", environment="test", api_token="test-token",
                  task_workers=1)
    values.update(overrides)
    return BackendSettings(**values)


def _eventually(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_settings_validate_the_new_bounds(tmp_path):
    with pytest.raises(ConfigurationError):
        _settings(tmp_path, api_max_timed_out_handlers=0).validate()
    with pytest.raises(ConfigurationError):
        _settings(tmp_path, api_readiness_timeout_seconds=0.0).validate()


def test_cap_on_timed_out_handlers_and_health_stays_up_while_they_run(tmp_path):
    container = BackendContainer.create(_settings(
        tmp_path, api_route_timeouts="GET /stuck=0.1", api_timeout_seconds=30.0, api_max_timed_out_handlers=2))
    app = create_app(container)
    release = threading.Event()
    running = []

    @app.get("/stuck")
    def stuck():
        running.append(1)
        release.wait(10)
        return {"late": True}

    @app.get("/fast")
    def fast():
        return {"ok": True}

    client = TestClient(app)
    try:
        with client:
            assert client.get("/stuck").status_code == 504
            assert client.get("/stuck").status_code == 504
            assert _eventually(lambda: len(running) == 2)
            # Cap reached: new non-health requests are refused at once, not queued.
            started = time.monotonic()
            response = client.get("/fast")
            assert response.status_code == 503
            assert response.json()["error"] == "handler_capacity_exhausted"
            assert time.monotonic() - started < 1.0
            # Liveness and readiness still answer (async, no shared worker pool).
            started = time.monotonic()
            assert client.get("/health/live").status_code == 200
            ready = client.get("/health/ready")
            assert ready.status_code == 200, ready.text
            assert time.monotonic() - started < 2.0
            text = container.metrics.render_prometheus()
            assert "market_agent_http_timed_out_handler_rejections_total" in text
            assert "market_agent_http_timed_out_handlers_running" in text
            # The handlers finish: the slots free and requests flow again.
            release.set()
            assert _eventually(lambda: client.get("/fast").status_code == 200)
    finally:
        release.set()
        container.shutdown()


def test_hung_readiness_probe_answers_503_within_its_deadline(tmp_path):
    container = BackendContainer.create(_settings(tmp_path, api_readiness_timeout_seconds=0.2))
    app = create_app(container)
    hang = threading.Event()
    calls = []

    def hung_readiness():
        calls.append(1)
        hang.wait(10)
        return {"database": "ok"}

    container.readiness = hung_readiness
    client = TestClient(app)
    try:
        started = time.monotonic()
        response = client.get("/health/ready")
        assert response.status_code == 503
        assert response.json()["components"] == {"readiness_probe": "timeout"}
        assert time.monotonic() - started < 1.5
        # A second request joins the probe in flight instead of starting another thread.
        assert client.get("/health/ready").status_code == 503
        assert len(calls) == 1
        assert client.get("/health/live").status_code == 200
        hang.set()
        assert _eventually(lambda: client.get("/health/ready").status_code == 200)
        assert "market_agent_readiness_probe_timeouts_total" in container.metrics.render_prometheus()
    finally:
        hang.set()
        container.shutdown()
