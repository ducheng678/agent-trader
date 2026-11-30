from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path

from market_agent.backend.errors import ConfigurationError


def _environment_value(name: str, default: str = "") -> str:
    return str(os.getenv(name, default) or default).strip()


def _redis_url_value(name: str) -> str:
    """The Redis URL with this process's ACL user and password file applied (REDIS_USERNAME, REDIS_PASSWORD_FILE)."""
    from market_agent.execution.key_custody import redis_url_with_credentials

    return redis_url_with_credentials(_environment_value(name))

def _secret_value(name: str, file_name: str) -> str:
    """``name``, or the owner-only file ``file_name`` names (market_agent.execution.key_custody)."""
    from market_agent.execution.key_custody import SecretFileError, secret_from_environment

    try:
        return secret_from_environment(os.environ, name, file_name)
    except SecretFileError as exc:
        raise ConfigurationError(str(exc)) from exc


def _integer_value(name: str, default: int) -> int:
    value = _environment_value(name, str(default))
    try:
        return int(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be an integer") from exc


def _float_value(name: str, default: float) -> float:
    value = _environment_value(name, str(default))
    try:
        return float(value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number") from exc


def _boolean_value(name: str, default: bool) -> bool:
    value = _environment_value(name, "true" if default else "false").casefold()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(f"{name} must be a boolean")


def _legacy_playbook_default() -> bool:
    environment = _environment_value("MARKET_AGENT_ENVIRONMENT", "development").casefold()
    return environment not in {"production", "prod", "staging"}


@dataclass(frozen=True, slots=True)
class RouteTimeout:
    method: str | None
    pattern: str
    seconds: float


def parse_route_timeouts(text: str) -> tuple[RouteTimeout, ...]:
    """``"POST /v1/workflows=15; /v1/traces/*=5"`` -> route timeouts, in order (first match wins)."""

    entries: list[RouteTimeout] = []
    for raw in str(text or "").replace(",", ";").split(";"):
        item = raw.strip()
        if not item:
            continue
        target, separator, value = item.rpartition("=")
        if not separator or not target.strip():
            raise ConfigurationError(f"MARKET_AGENT_API_ROUTE_TIMEOUTS entry {item!r} must be [METHOD] /path=seconds")
        try:
            seconds = float(value)
        except ValueError as exc:
            raise ConfigurationError(f"MARKET_AGENT_API_ROUTE_TIMEOUTS entry {item!r} has a non-numeric timeout") from exc
        if not math.isfinite(seconds) or not 0.05 <= seconds <= 3600:
            raise ConfigurationError(f"MARKET_AGENT_API_ROUTE_TIMEOUTS entry {item!r} must be between 0.05 and 3600 seconds")
        parts = target.split()
        if len(parts) == 1:
            method, pattern = None, parts[0]
        elif len(parts) == 2:
            method, pattern = parts[0].upper(), parts[1]
        else:
            raise ConfigurationError(f"MARKET_AGENT_API_ROUTE_TIMEOUTS entry {item!r} must be [METHOD] /path=seconds")
        if not pattern.startswith("/"):
            raise ConfigurationError(f"MARKET_AGENT_API_ROUTE_TIMEOUTS path {pattern!r} must start with /")
        entries.append(RouteTimeout(method, pattern, seconds))
    return tuple(entries)


@dataclass(frozen=True)
class BackendSettings:
    database_path: Path = field(default_factory=lambda: Path(_environment_value("MARKET_AGENT_DATABASE_PATH", "runtime/market_agent_backend.sqlite3")))
    cache_max_entries: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_CACHE_MAX_ENTRIES", 1024))
    cache_default_ttl_seconds: float = field(default_factory=lambda: _float_value("MARKET_AGENT_CACHE_TTL_SECONDS", 60.0))
    task_workers: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_TASK_WORKERS", 4))
    task_queue_capacity: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_TASK_QUEUE_CAPACITY", 128))
    task_max_attempts: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_TASK_MAX_ATTEMPTS", 3))
    task_retry_delay_seconds: float = field(default_factory=lambda: _float_value("MARKET_AGENT_TASK_RETRY_DELAY_SECONDS", 1.0))
    api_token: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_API_TOKEN"))
    api_host: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_API_HOST", "127.0.0.1"))
    api_port: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_API_PORT", 8080))
    environment: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_ENVIRONMENT", "development").lower())
    legacy_playbook_api_enabled: bool = field(
        default_factory=lambda: _boolean_value(
            "MARKET_AGENT_LEGACY_PLAYBOOK_API_ENABLED", _legacy_playbook_default()
        )
    )
    harness_host_factory: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_HARNESS_HOST_FACTORY"))
    trace_event_capacity: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_TRACE_EVENT_CAPACITY", 10000))
    trace_query_limit: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_TRACE_QUERY_LIMIT", 100))
    workflow_metric_series_limit: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_METRIC_SERIES_LIMIT", 2048))
    tenant_id: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_TENANT_ID", "default"))
    redis_url: str = field(default_factory=lambda: _redis_url_value("MARKET_AGENT_REDIS_URL"))
    postgres_dsn: str = field(default_factory=lambda: _secret_value("MARKET_AGENT_POSTGRES_DSN", "MARKET_AGENT_POSTGRES_DSN_FILE"))
    embedding_dimension: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_EMBEDDING_DIMENSION", 1536))
    prompt_registry_path: Path = field(default_factory=lambda: Path(_environment_value("MARKET_AGENT_PROMPT_REGISTRY_PATH", "runtime/prompt_releases.sqlite3")))
    audit_database_path: Path = field(default_factory=lambda: Path(_environment_value("MARKET_AGENT_AUDIT_DATABASE_PATH", "runtime/workflow_audit.sqlite3")))
    memory_database_path: Path = field(default_factory=lambda: Path(_environment_value("MARKET_AGENT_MEMORY_DATABASE_PATH", "runtime/workflow_memory.sqlite3")))
    memory_maintenance_interval_seconds: float = field(default_factory=lambda: _float_value("MARKET_AGENT_MEMORY_MAINTENANCE_SECONDS", 3600.0))
    workflow_sol_model_id: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_WORKFLOW_SOL_MODEL_ID", "gpt-5.6-sol"))
    workflow_terra_model_id: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_WORKFLOW_TERRA_MODEL_ID", "gpt-5.6-terra"))
    workflow_luna_model_id: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_WORKFLOW_LUNA_MODEL_ID", "gpt-5.6-luna"))
    workflow_sol_model_version: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_WORKFLOW_SOL_MODEL_VERSION", "gpt-5.6-sol-v1"))
    workflow_terra_model_version: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_WORKFLOW_TERRA_MODEL_VERSION", "gpt-5.6-terra-v1"))
    workflow_luna_model_version: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_WORKFLOW_LUNA_MODEL_VERSION", "gpt-5.6-luna-v1"))
    embedding_model_id: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_EMBEDDING_MODEL_ID", "text-embedding-3-small"))
    embedding_model_version: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_EMBEDDING_MODEL_VERSION", "text-embedding-3-small-v1"))
    embedding_vector_version: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_EMBEDDING_VECTOR_VERSION", "embedding-1536-v1"))
    prompt_cache_namespace: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_PROMPT_CACHE_NAMESPACE", "market-agent-workflow-v1"))
    workflow_request_deadline_seconds: float = field(default_factory=lambda: _float_value("MARKET_AGENT_WORKFLOW_DEADLINE_SECONDS", 120.0))
    workflow_response_cache_ttl_seconds: float = field(default_factory=lambda: _float_value("MARKET_AGENT_WORKFLOW_CACHE_TTL_SECONDS", 300.0))
    local_knowledge_path: Path = field(default_factory=lambda: Path(_environment_value("MARKET_AGENT_LOCAL_KNOWLEDGE_PATH", "config/local_knowledge.jsonl")))
    admin_capability_secret: str = field(default_factory=lambda: _secret_value(
        "MARKET_AGENT_ADMIN_CAPABILITY_SECRET", "MARKET_AGENT_ADMIN_CAPABILITY_SECRET_FILE"))
    # SEC-08: per-principal scoped tokens, rate limits and body limits.
    api_tokens_file: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_API_TOKENS_FILE"))
    api_rate_limit_per_minute: float = field(default_factory=lambda: _float_value("MARKET_AGENT_API_RATE_LIMIT_PER_MINUTE", 120.0))
    api_ip_rate_limit_per_minute: float = field(default_factory=lambda: _float_value("MARKET_AGENT_API_IP_RATE_LIMIT_PER_MINUTE", 240.0))
    api_max_body_bytes: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_API_MAX_BODY_BYTES", 1048576))
    security_audit_log_path: str = field(default_factory=lambda: _environment_value("SECURITY_AUDIT_LOG_PATH"))
    # REL-05: trace writes off the request path, handler timeouts, bounded
    # Redis streams with a dead-letter stream, drain on shutdown.
    trace_buffer_capacity: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_TRACE_BUFFER_CAPACITY", 4096))
    api_timeout_seconds: float = field(default_factory=lambda: _float_value("MARKET_AGENT_API_TIMEOUT_SECONDS", 30.0))
    # "METHOD /path/pattern=seconds" entries separated by ";" or ","; the
    # method is optional and the pattern is an fnmatch glob on the URL path.
    api_route_timeouts: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_API_ROUTE_TIMEOUTS"))
    # Timed-out synchronous handlers still hold a worker thread; past this many
    # still running, new non-health requests get 503 instead of queueing.
    api_max_timed_out_handlers: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_API_MAX_TIMED_OUT_HANDLERS", 16))
    # Readiness runs its probes on its own thread, bounded by this deadline.
    api_readiness_timeout_seconds: float = field(default_factory=lambda: _float_value("MARKET_AGENT_API_READINESS_TIMEOUT_SECONDS", 5.0))
    redis_stream_maxlen: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_REDIS_STREAM_MAXLEN", 100000))
    redis_dead_letter_maxlen: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_REDIS_DEAD_LETTER_MAXLEN", 10000))
    redis_max_delivery_attempts: int = field(default_factory=lambda: _integer_value("MARKET_AGENT_REDIS_MAX_DELIVERY_ATTEMPTS", 5))
    drain_deadline_seconds: float = field(default_factory=lambda: _float_value("MARKET_AGENT_DRAIN_DEADLINE_SECONDS", 20.0))
    # ENG-09: the configuration-version pointer (rollback without redeploy).
    config_version_file: str = field(default_factory=lambda: _environment_value("MARKET_AGENT_CONFIG_VERSION_FILE"))
    config_version_check_seconds: float = field(default_factory=lambda: _float_value("MARKET_AGENT_CONFIG_VERSION_CHECK_SECONDS", 30.0))

    @classmethod
    def from_env(cls) -> "BackendSettings":
        return cls()

    def route_timeouts(self) -> tuple[RouteTimeout, ...]:
        return parse_route_timeouts(self.api_route_timeouts)

    def validate(self) -> "BackendSettings":
        if type(self.trace_event_capacity) is not int or not 1 <= self.trace_event_capacity <= 100000:
            raise ConfigurationError("trace_event_capacity must be between 1 and 100000")
        if type(self.trace_query_limit) is not int or not 1 <= self.trace_query_limit <= min(500, self.trace_event_capacity):
            raise ConfigurationError("trace_query_limit must be within event capacity and at most 500")
        if type(self.workflow_metric_series_limit) is not int or not 16 <= self.workflow_metric_series_limit <= 4096:
            raise ConfigurationError("workflow_metric_series_limit must be between 16 and 4096")
        if self.cache_max_entries < 1:
            raise ConfigurationError("cache_max_entries must be at least 1")
        if not math.isfinite(self.cache_default_ttl_seconds) or self.cache_default_ttl_seconds <= 0:
            raise ConfigurationError("cache_default_ttl_seconds must be finite and positive")
        if self.task_workers < 1:
            raise ConfigurationError("task_workers must be at least 1")
        if self.task_queue_capacity < 0:
            raise ConfigurationError("task_queue_capacity cannot be negative")
        if self.task_workers + self.task_queue_capacity > 9999:
            raise ConfigurationError("combined task worker and queue capacity cannot exceed 9999")
        if self.task_max_attempts < 1:
            raise ConfigurationError("task_max_attempts must be at least 1")
        if not math.isfinite(self.task_retry_delay_seconds) or self.task_retry_delay_seconds < 0:
            raise ConfigurationError("task_retry_delay_seconds must be finite and non-negative")
        if not 1 <= self.api_port <= 65535:
            raise ConfigurationError("api_port must be between 1 and 65535")
        normalized_host = str(self.api_host).strip().lower()
        if not normalized_host or normalized_host != str(self.api_host).lower():
            raise ConfigurationError("api_host must be non-empty and cannot contain surrounding whitespace")
        local_hosts = {"127.0.0.1", "localhost", "::1"}
        environment = str(self.environment).strip().lower()
        if type(self.legacy_playbook_api_enabled) is not bool:
            raise ConfigurationError("legacy_playbook_api_enabled must be a boolean")
        if ((environment in {"production", "prod", "staging"} or normalized_host not in local_hosts)
                and not str(self.api_token).strip() and not str(self.api_tokens_file).strip()):
            raise ConfigurationError(
                "MARKET_AGENT_API_TOKENS_FILE (or, in development only, MARKET_AGENT_API_TOKEN) "
                "is required outside local-only development"
            )
        for name in ("api_rate_limit_per_minute", "api_ip_rate_limit_per_minute"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ConfigurationError(f"{name} must be finite and non-negative (0 disables it)")
        if type(self.api_max_body_bytes) is not int or not 1024 <= self.api_max_body_bytes <= 64 * 1024 * 1024:
            raise ConfigurationError("api_max_body_bytes must be between 1024 and 67108864")
        if not self.tenant_id or any(character.isspace() for character in self.tenant_id):
            raise ConfigurationError("MARKET_AGENT_TENANT_ID must be a non-empty compact identifier")
        if not 1 <= self.embedding_dimension <= 2000:
            raise ConfigurationError("MARKET_AGENT_EMBEDDING_DIMENSION must be between 1 and 2000")
        if environment in {"production", "prod", "staging"} and (not self.redis_url or not self.postgres_dsn):
            raise ConfigurationError("Redis and PostgreSQL are required in staging and production")
        if environment in {"production", "prod", "staging"}:
            module_name, separator, attribute = self.harness_host_factory.rpartition(":")
            if not separator or not module_name or not attribute:
                raise ConfigurationError("MARKET_AGENT_HARNESS_HOST_FACTORY must be module:callable in staging and production")
        if not math.isfinite(self.memory_maintenance_interval_seconds) or self.memory_maintenance_interval_seconds <= 0:
            raise ConfigurationError("memory maintenance interval must be finite and positive")
        expected_models = {
            "workflow_sol_model_id": "gpt-5.6-sol",
            "workflow_terra_model_id": "gpt-5.6-terra",
            "workflow_luna_model_id": "gpt-5.6-luna",
        }
        for field_name, expected in expected_models.items():
            if getattr(self, field_name) != expected:
                raise ConfigurationError(f"{field_name} must remain pinned to {expected}")
        version_fields = (
            self.workflow_sol_model_version,
            self.workflow_terra_model_version,
            self.workflow_luna_model_version,
            self.embedding_model_id,
            self.embedding_model_version,
            self.embedding_vector_version,
            self.prompt_cache_namespace,
        )
        if any(not value or len(value) > 128 or any(character.isspace() for character in value)
               for value in version_fields):
            raise ConfigurationError("workflow model, embedding, and cache versions must be compact identifiers")
        if not math.isfinite(self.workflow_request_deadline_seconds) or not 1.0 <= self.workflow_request_deadline_seconds <= 300.0:
            raise ConfigurationError("workflow request deadline must be finite and between 1 and 300 seconds")
        if not math.isfinite(self.workflow_response_cache_ttl_seconds) or self.workflow_response_cache_ttl_seconds <= 0:
            raise ConfigurationError("workflow response cache TTL must be finite and positive")
        if type(self.trace_buffer_capacity) is not int or not 16 <= self.trace_buffer_capacity <= 1_000_000:
            raise ConfigurationError("MARKET_AGENT_TRACE_BUFFER_CAPACITY must be between 16 and 1000000")
        if not math.isfinite(self.api_timeout_seconds) or not 0.05 <= self.api_timeout_seconds <= 3600:
            raise ConfigurationError("MARKET_AGENT_API_TIMEOUT_SECONDS must be between 0.05 and 3600")
        self.route_timeouts()
        if type(self.api_max_timed_out_handlers) is not int or not 1 <= self.api_max_timed_out_handlers <= 10000:
            raise ConfigurationError("MARKET_AGENT_API_MAX_TIMED_OUT_HANDLERS must be between 1 and 10000")
        if not math.isfinite(self.api_readiness_timeout_seconds) or not 0.05 <= self.api_readiness_timeout_seconds <= 300:
            raise ConfigurationError("MARKET_AGENT_API_READINESS_TIMEOUT_SECONDS must be between 0.05 and 300")
        if type(self.redis_stream_maxlen) is not int or not 100 <= self.redis_stream_maxlen <= 100_000_000:
            raise ConfigurationError("MARKET_AGENT_REDIS_STREAM_MAXLEN must be between 100 and 100000000")
        if type(self.redis_dead_letter_maxlen) is not int or not 100 <= self.redis_dead_letter_maxlen <= 100_000_000:
            raise ConfigurationError("MARKET_AGENT_REDIS_DEAD_LETTER_MAXLEN must be between 100 and 100000000")
        if type(self.redis_max_delivery_attempts) is not int or not 1 <= self.redis_max_delivery_attempts <= 1000:
            raise ConfigurationError("MARKET_AGENT_REDIS_MAX_DELIVERY_ATTEMPTS must be between 1 and 1000")
        if not math.isfinite(self.drain_deadline_seconds) or not 0 <= self.drain_deadline_seconds <= 3600:
            raise ConfigurationError("MARKET_AGENT_DRAIN_DEADLINE_SECONDS must be between 0 and 3600")
        if not math.isfinite(self.config_version_check_seconds) or not 1 <= self.config_version_check_seconds <= 300:
            # 300 s is the ENG-09 rollback target: a slower poll could miss it.
            raise ConfigurationError("MARKET_AGENT_CONFIG_VERSION_CHECK_SECONDS must be between 1 and 300")
        return self
