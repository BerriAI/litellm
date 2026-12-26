"""Auditable allowlist schema for LiteLLM OSS telemetry events.

This file is the single source of truth for every event name, field, type, and
enum value that LiteLLM's open-source telemetry is permitted to export. Every
model sets ``extra="forbid"`` so undeclared fields are rejected before
serialization. Changes to this file are gated by ``.github/CODEOWNERS``.
"""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, TypeAlias, get_args

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

OSS_TELEMETRY_SCHEMA_VERSION: Final = 1

OssEventName: TypeAlias = Literal[
    "deployment_heartbeat",
    "cli_command",
    "feature_milestone",
    "setting_toggled",
]
OssSurface: TypeAlias = Literal["gateway", "cli"]
VolumeBucket: TypeAlias = Literal["0", "1-100", "100-10k", "10k-1M", "1M+"]
FeatureMilestone: TypeAlias = Literal["first_request_served"]

GuardrailType: TypeAlias = Literal[
    "aim",
    "aporia",
    "azure_content_safety",
    "bedrock",
    "crowdstrike_aidr",
    "custom",
    "enkryptai",
    "generic_guardrail_api",
    "guardrails_ai",
    "javelin",
    "lakera",
    "lakera_v2",
    "lasso",
    "litellm_content_filter",
    "model_armor",
    "noma",
    "openai_moderation",
    "pangea",
    "panw_prisma_airs",
    "pillar",
    "presidio",
    "prompt_injection_detection",
    "prompt_security",
    "qualifire",
    "tool_permission",
    "tool_policy",
    "unified_guardrail",
    "zscaler_ai_guard",
]

CallbackType: TypeAlias = Literal[
    "arize",
    "arize_phoenix",
    "braintrust",
    "clickhouse",
    "custom",
    "datadog",
    "datadog_llm_observability",
    "gcs_bucket",
    "helicone",
    "langfuse",
    "langfuse_otel",
    "langsmith",
    "lens",
    "loki",
    "mlflow",
    "newrelic",
    "openmeter",
    "otel",
    "otel_v1",
    "otel_v2",
    "posthog",
    "prometheus",
    "s3",
    "s3_v2",
    "sentry",
    "signoz",
    "weave",
]

KNOWN_GUARDRAIL_TYPES: Final[frozenset[str]] = frozenset(get_args(GuardrailType)) - {"custom"}
KNOWN_CALLBACK_TYPES: Final[frozenset[str]] = frozenset(get_args(CallbackType)) - {"custom"}

_STRICT_CONFIG: Final = ConfigDict(extra="forbid", frozen=True)


class UsedInLast24h(BaseModel):
    model_config = _STRICT_CONFIG

    requests: bool = False
    rust: bool = False
    cache: bool = False
    mcp: bool = False
    endpoints: tuple[str, ...] = ()
    providers: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    guardrails: tuple[GuardrailType, ...] = ()
    callbacks: tuple[CallbackType, ...] = ()


class DeploymentHeartbeatProperties(BaseModel):
    model_config = _STRICT_CONFIG

    litellm_version: str = Field(min_length=1, max_length=64)
    python_version: str = Field(min_length=1, max_length=32)
    os: str = Field(max_length=32)
    arch: str = Field(max_length=32)
    is_ci: bool = False
    is_docker: bool = False
    is_k8s: bool = False
    ephemeral: bool = False
    has_db: bool = False
    has_redis: bool = False
    rust_router_enabled: bool = False
    store_model_in_db: bool = False
    routing_strategy: str | None = Field(default=None, max_length=64)
    cache_backend: str | None = Field(default=None, max_length=64)
    configured_providers: tuple[str, ...] = ()
    configured_models: tuple[str, ...] = ()
    guardrail_types: tuple[GuardrailType, ...] = ()
    callback_types: tuple[CallbackType, ...] = ()
    mcp_server_count: int = Field(default=0, ge=0)
    mcp_transports: tuple[str, ...] = ()
    has_a2a_agents: bool = False
    has_virtual_keys: bool = False
    has_teams: bool = False
    has_budgets: bool = False
    has_jwt_auth: bool = False
    has_sso: bool = False
    window_seconds: int = Field(default=0, ge=0)
    volume_bucket: VolumeBucket
    endpoint_volume_buckets: Mapping[Annotated[str, Field(min_length=1, max_length=64)], VolumeBucket] = Field(
        default_factory=dict,
        max_length=64,
    )
    used_in_last_24h: UsedInLast24h


class FeatureMilestoneProperties(BaseModel):
    model_config = _STRICT_CONFIG

    milestone: FeatureMilestone


class SettingToggledProperties(BaseModel):
    model_config = _STRICT_CONFIG

    setting: str = Field(min_length=1, max_length=64)
    enabled: bool


class CliCommandProperties(BaseModel):
    model_config = _STRICT_CONFIG

    command: str = Field(min_length=1, max_length=64)
    subcommand: str = Field(min_length=1, max_length=64)
    litellm_version: str = Field(min_length=1, max_length=64)
    python_version: str = Field(min_length=1, max_length=32)
    os: str = Field(max_length=32)
    arch: str = Field(max_length=32)
    is_ci: bool = False
    ephemeral: bool = False


class DeploymentHeartbeatEvent(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal[1] = OSS_TELEMETRY_SCHEMA_VERSION
    event: Literal["deployment_heartbeat"] = "deployment_heartbeat"
    surface: Literal["gateway"] = "gateway"
    distinct_id: str = Field(min_length=1, max_length=64)
    properties: DeploymentHeartbeatProperties


class FeatureMilestoneEvent(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal[1] = OSS_TELEMETRY_SCHEMA_VERSION
    event: Literal["feature_milestone"] = "feature_milestone"
    surface: Literal["gateway"] = "gateway"
    distinct_id: str = Field(min_length=1, max_length=64)
    properties: FeatureMilestoneProperties


class SettingToggledEvent(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal[1] = OSS_TELEMETRY_SCHEMA_VERSION
    event: Literal["setting_toggled"] = "setting_toggled"
    surface: Literal["gateway"] = "gateway"
    distinct_id: str = Field(min_length=1, max_length=64)
    properties: SettingToggledProperties


class CliCommandEvent(BaseModel):
    model_config = _STRICT_CONFIG

    schema_version: Literal[1] = OSS_TELEMETRY_SCHEMA_VERSION
    event: Literal["cli_command"] = "cli_command"
    surface: Literal["cli"] = "cli"
    distinct_id: str = Field(min_length=1, max_length=64)
    properties: CliCommandProperties


OssTelemetryEvent: TypeAlias = Annotated[
    DeploymentHeartbeatEvent | FeatureMilestoneEvent | SettingToggledEvent | CliCommandEvent,
    Field(discriminator="event"),
]

OSS_TELEMETRY_EVENT_ADAPTER: Final[TypeAdapter[OssTelemetryEvent]] = TypeAdapter(OssTelemetryEvent)


def validate_oss_event(payload: Mapping[str, object]) -> OssTelemetryEvent:
    """Validate an OSS telemetry event against the strict allowlist schema."""
    return OSS_TELEMETRY_EVENT_ADAPTER.validate_python(payload)
