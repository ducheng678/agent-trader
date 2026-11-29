"""Phase 7: Compose staging/production run the signer split; monitoring and edge config is committed."""

from __future__ import annotations

import glob
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "deploy" / "docker" / "compose.yaml"
STAGING = ROOT / "deploy" / "stages" / "compose.staging.yaml"
PRODUCTION = ROOT / "deploy" / "docker" / "compose.production.yaml"
SIGNER = ROOT / "deploy" / "docker" / "signer.compose.yaml"


class _ComposeLoader(yaml.SafeLoader):
    """safe_load plus Compose's merge tags (!reset, !override)."""


def _tagged(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node, deep=True)
    return loader.construct_scalar(node) or None


for _tag in ("!reset", "!override"):
    _ComposeLoader.add_constructor(_tag, _tagged)


def _load(path: Path) -> Any:
    return yaml.load(path.read_text(encoding="utf-8"), Loader=_ComposeLoader)  # noqa: S506 - SafeLoader subclass


def _env_file(path: Path) -> Dict[str, str]:
    return dict(line.split("=", 1) for line in path.read_text(encoding="utf-8").splitlines()
                if line and not line.startswith("#"))


def test_every_new_config_file_is_valid_yaml():
    for path in (BASE, SIGNER, ROOT / "ops/prometheus/prometheus.yml", ROOT / "ops/prometheus/prometheus.host.yml",
                 ROOT / "ops/alertmanager/alertmanager.yml", ROOT / "ops/otel/collector.yaml"):
        assert isinstance(yaml.safe_load(path.read_text(encoding="utf-8")), dict), path
    for path in (STAGING, PRODUCTION):
        assert isinstance(_load(path), dict), path


def test_staging_overlay_mirrors_the_staging_stage_file():
    overlay = _load(STAGING)
    stage = _env_file(ROOT / "config" / "stages" / "staging.env")
    trader_env = {**overlay["x-staging-env"], **overlay["services"]["trader"]["environment"]}
    trader_env.pop("<<", None)
    for name, value in stage.items():
        assert str(trader_env.get(name)) == value, name
    assert trader_env["HL_SIGNER"] == "remote" and trader_env["HL_SECRET_KEY_FILE"] == ""


def test_production_overlay_mirrors_the_production_files():
    overlay = _load(PRODUCTION)["x-prod-env"]
    files = {**_env_file(ROOT / "config/production.env.example"), **_env_file(ROOT / "config/stages/production.env")}
    for name in ("MARKET_AGENT_ENVIRONMENT", "HYPERLIQUID_NETWORK", "HL_SIGNER", "TRADER_LEASE_BACKEND",
                 "TRADER_REQUIRE_LEASE", "WORKFLOW_DEGRADATION_ENABLED", "OTEL_TRACES_EXPORTER",
                 "WORKFLOW_APPROVAL_BACKEND", "WORKFLOW_APPROVAL_NOTIFIER", "LLM_BUDGET_BACKEND",
                 "LLM_DAILY_BUDGET_USD", "LLM_TENANT_DAILY_BUDGETS", "LIVE_PROMPT_RELEASE",
                 "LIVE_PROMPT_RELEASE_DIGEST", "MARKET_AGENT_HARNESS_HOST_FACTORY"):
        assert str(overlay[name]) == files[name], name
    assert overlay["SECURITY_POLICY_PRESET"] == "${SECURITY_POLICY_PRESET:-shadow}"
    assert overlay["ENABLE_LIVE_TRADING"] == "${ENABLE_LIVE_TRADING:-false}"
    for name in ("ORDER_JOURNAL_KEY_FILE", "EVENTS_SIGNING_KEY_FILE", "SECURITY_DRILL_KEY_FILE",
                 "MARKET_AGENT_API_TOKENS_FILE", "ORDER_JOURNAL_SHIP_DIR", "TRADER_LEASE_REDIS_URL",
                 "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "TRADING_HALT_PATH"):
        assert overlay[name], name


def _compose_config(tmp_path: Path, *files: Path) -> Dict[str, Any]:
    if shutil.which("docker") is None:
        pytest.skip("docker is not installed")
    probe = subprocess.run(["docker", "compose", "version"], capture_output=True, text=True)
    if probe.returncode != 0:
        pytest.skip("docker compose is not available")
    # A copy, so the required secret env files can exist without touching the checkout.
    for part in ("deploy", "ops"):
        shutil.copytree(ROOT / part, tmp_path / part)
    secrets = tmp_path / "deploy" / "docker" / "secrets"
    secrets.mkdir()
    (secrets / "backend.secrets.env").write_text("", encoding="utf-8")
    (tmp_path / "deploy" / "docker" / ".env.edge").write_text(
        (ROOT / "deploy/docker/.env.edge.example").read_text(encoding="utf-8"), encoding="utf-8")
    args = ["docker", "compose"]
    for path in files:
        args += ["-f", str(tmp_path / path.relative_to(ROOT))]
    result = subprocess.run(args + ["config", "--format", "json"], capture_output=True, text=True,
                            cwd=tmp_path, env={"PATH": "/usr/bin:/bin:/usr/local/bin", "HOME": str(tmp_path)})
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def _secret_sources(service: Dict[str, Any]) -> set[str]:
    return {item["source"] for item in service.get("secrets", [])}


def _volume_targets(service: Dict[str, Any]) -> Dict[str, Any]:
    return {item["target"]: item for item in service.get("volumes", [])}


@pytest.mark.parametrize("overlay", [STAGING, PRODUCTION], ids=["staging", "production"])
def test_compose_signer_split(tmp_path, overlay):
    services = _compose_config(tmp_path, BASE, overlay)["services"]
    signer, trader = services["signer"], services["trader"]
    assert signer["user"] == "signer"
    assert "hl_api_wallet_key" in _secret_sources(signer)
    for name, service in services.items():
        if name != "signer":
            assert "hl_api_wallet_key" not in _secret_sources(service), name
    assert trader["environment"]["HL_SIGNER"] == "remote"
    assert trader["environment"]["HL_SECRET_KEY_FILE"] == ""
    assert signer["environment"]["HL_SIGNER_ALLOWED_UIDS"].strip()
    assert signer["environment"]["ORDER_JOURNAL_PATH"] != trader["environment"]["ORDER_JOURNAL_PATH"]
    socket_dir = "/run/agent-trader-signer"
    assert _volume_targets(signer)[socket_dir]["source"] == _volume_targets(trader)[socket_dir]["source"]
    assert _volume_targets(signer)["/app/safety"].get("read_only") is True
    assert trader["environment"]["TRADING_HALT_PATH"] == signer["environment"]["TRADING_HALT_PATH"]
    assert trader["depends_on"]["signer"]["condition"] == "service_healthy"


def test_production_compose_publishes_only_the_edge(tmp_path):
    services = _compose_config(tmp_path, BASE, PRODUCTION)["services"]
    published = {name for name, service in services.items() if service.get("ports")}
    assert published == {"caddy"}
    assert "MARKET_AGENT_POSTGRES_DSN" not in services["backend"]["environment"]
    assert "POSTGRES_PASSWORD" not in services["postgres"]["environment"]
    for name in ("prometheus", "alertmanager", "otel-collector", "oauth2-proxy", "web_trade"):
        assert name in services
    assert "otel-collector" in services["trader"]["environment"]["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"]


def test_prometheus_loads_every_alert_rule_file():
    for name in ("prometheus.yml", "prometheus.host.yml"):
        config = yaml.safe_load((ROOT / "ops/prometheus" / name).read_text(encoding="utf-8"))
        patterns = [str((ROOT / "ops/prometheus" / item).resolve()) for item in config["rule_files"]]
        loaded = {Path(path).name for pattern in patterns for path in glob.glob(pattern)}
        expected = {path.name for path in (ROOT / "ops/alerts").glob("*.rules.yml")}
        assert loaded == expected and not any(item.endswith(".test.yml") for item in loaded)
        jobs = {job["job_name"] for job in config["scrape_configs"]}
        assert {"agent-trader-trader", "agent-trader-watcher", "agent-trader-backend"} <= jobs
        backend = next(job for job in config["scrape_configs"] if job["job_name"] == "agent-trader-backend")
        assert backend["authorization"]["credentials_file"]  # metrics:read token, never inline
        assert config["alerting"]["alertmanagers"]


def test_alertmanager_receivers_are_file_placeholders():
    config = yaml.safe_load((ROOT / "ops/alertmanager/alertmanager.yml").read_text(encoding="utf-8"))
    names = {receiver["name"] for receiver in config["receivers"]}

    def routed(route: Dict[str, Any]) -> set[str]:
        return {route["receiver"]} | {name for child in route.get("routes", []) for name in routed(child)}

    assert routed(config["route"]) <= names
    for receiver in config["receivers"]:
        for kind, entries in receiver.items():
            if kind == "name":
                continue
            for entry in entries:
                assert not {"url", "api_url", "routing_key", "service_key"} & set(entry), receiver["name"]
                assert any(key.endswith("_file") for key in entry), receiver["name"]


def test_otel_collector_receives_what_the_processes_send():
    config = yaml.safe_load((ROOT / "ops/otel/collector.yaml").read_text(encoding="utf-8"))
    assert config["receivers"]["otlp"]["protocols"]["http"]["endpoint"].endswith(":4318")
    pipeline = config["service"]["pipelines"]["traces"]
    assert pipeline["receivers"] == ["otlp"] and "memory_limiter" in pipeline["processors"]
    env = _env_file(ROOT / "config/production.env.example")
    assert env["OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"] == "http://127.0.0.1:4318/v1/traces"


def test_edge_puts_web_trade_behind_identity_aware_access():
    caddy = (ROOT / "deploy/edge/Caddyfile").read_text(encoding="utf-8")
    web = caddy[caddy.index("{$AGENT_TRADER_WEB_DOMAIN"):]
    assert web.index("forward_auth") < web.index("reverse_proxy {$WEB_TRADE_UPSTREAM")
    assert "uri /oauth2/auth" in web
    api = caddy[caddy.index("{$AGENT_TRADER_API_DOMAIN"):caddy.index("{$AGENT_TRADER_WEB_DOMAIN")]
    assert "reverse_proxy {$BACKEND_UPSTREAM" in api and "respond @metrics 404" in api
    proxy = (ROOT / "deploy/edge/oauth2-proxy.cfg").read_text(encoding="utf-8")
    assert 'client_secret_file = "' in proxy and 'cookie_secret_file = "' in proxy
    assert "\nclient_secret =" not in proxy and "\ncookie_secret =" not in proxy
    assert "cookie_secure = true" in proxy and "authenticated_emails_file" in proxy
