import enum
import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from types import MappingProxyType as MappingProxyType  # noqa: PLC0414  # public re-export
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, NamedTuple, TypeAlias

import httpx
from pydantic import (
    AfterValidator,
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    Json,
    JsonValue,
    ModelWrapValidatorHandler,
    NonNegativeInt,
    PositiveInt,
    PrivateAttr,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    field_validator,
    model_validator,
)
from typing_extensions import (
    NotRequired,
    ReadOnly,
    Required,
    Self,
    TypedDict,
)

from litellm._uuid import uuid
from litellm.constants import DEFAULT_STAGGER_WINDOW_SECONDS, KEY_EXPIRY_ALERT_MAX_DAYS, MCP_STDIO_ALLOWED_COMMANDS
from litellm.exceptions import CONTEXT_LENGTH_EXCEEDED_CODE
from litellm.litellm_core_utils.initialize_dynamic_callback_params import (
    OTEL_DESTINATION_VALIDATORS,
    validate_arize_otlp_protocol_value,
    validate_langfuse_environment_value,
    validate_langfuse_span_scope_value,
    validate_no_callback_env_reference,
)
from litellm.litellm_core_utils.routing_common_utils import extract_fallback_failure_detail
from litellm.models.budget import BudgetLimitList, BudgetLimits, BudgetRolloverCap
from litellm.proxy.auth.access_group_rules import AccessGroupRule, _validate_rules
from litellm.proxy.common_utils.budget_alerts import OrganizationBudgetMetadata
from litellm.proxy.mcp_server.stdio_gate import MCP_STDIO_DISABLED_MESSAGE, is_mcp_stdio_enabled
from litellm.types.agents import (
    AgentCaller as AgentCaller,  # noqa: PLC0414  # public re-export
)
from litellm.types.agents import (
    AgentResponse as AgentResponse,  # noqa: PLC0414  # public re-export
)
from litellm.types.decisions import OpenAIDecisionResponse
from litellm.types.integrations.compression_interception import (
    CompressionSavingsMetadata,
)
from litellm.types.integrations.otel_span_attributes import (
    SpanAttributes as SpanAttributes,  # noqa: PLC0414  # public re-export
)
from litellm.types.integrations.slack_alerting import AlertType as AlertType  # noqa: PLC0414  # re-exported
from litellm.types.integrations.slack_alerting import ConfigurableAlertType
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import (
    AllMessageValues,
    ResponsesAPIResponse,
)
from litellm.types.mcp import (
    MCPAdvertisedVersions,
    MCPAllowedClient,
    MCPAuth,
    MCPAuthType,
    MCPCredentials,
    MCPDisabledCapabilities,
    MCPTransport,
    MCPTransportType,
    MCPUpstreamProtocol,
    validate_mcp_protocol_transport,
)
from litellm.types.mcp_server.mcp_server_manager import (
    MCPEventCallbackBase,
    MCPInfo,
    MCPOAuthIdentityBinding,
    MCPServerEventsConfig,
)
from litellm.types.proxy.agent_identity import OKTA_ISSUER_PATTERN, ManagedAgentContext
from litellm.types.proxy.auth.special_headers import (
    SpecialHeaders as SpecialHeaders,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.auth.user_api_key_auth import (
    is_jwt as is_jwt,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.carried_budget_state import (
    OrgBudgetSnapshot as OrgBudgetSnapshot,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.carried_budget_state import (
    TeamBudgetSnapshot as TeamBudgetSnapshot,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.carried_budget_state import (
    UserBudgetSnapshot as UserBudgetSnapshot,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.control_plane_endpoints import WorkerRegistryEntry
from litellm.types.proxy.ldap_sync import LDAPSyncSettings
from litellm.types.proxy.request_tag_mappings import RequestTagMapping
from litellm.types.proxy.skill_scanning import SkillScannerConfig
from litellm.types.proxy.spend_capture_rate import SpendCaptureRateCheckSettings
from litellm.types.router import AllowedModelRegion, RouterErrors, UpdateRouterConfig
from litellm.types.router_weights import validate_router_settings_dict
from litellm.types.secret_managers.main import KeyManagementSystem
from litellm.types.utils import (
    OTEL_DESTINATION_VARS,
    AzureSpillover,
    CallTypes,
    ClaudeSubscriptionUsage,
    CostBreakdown,
    EmbeddingResponse,
    GenericBudgetConfigType,
    ImageResponse,
    InternalCallOrigin,
    LiteLLMPydanticObjectBase,
    ModelResponse,
    ProviderField,
    StandardCallbackDynamicParams,
    StandardLoggingGuardrailInformation,
    StandardLoggingKubernetesPodRouting,
    StandardLoggingMCPToolCall,
    StandardLoggingModelInformation,
    StandardLoggingPayloadErrorInformation,
    StandardLoggingPayloadStatus,
    StandardLoggingRoutingDecision,
    StandardLoggingVectorStoreRequest,
    StandardPassThroughResponseObject,
    TextCompletionResponse,
    TranscriptionResponse,
)
from litellm.types.videos.main import VideoObject

from .types_utils.utils import get_instance_fn, validate_custom_validate_return_type

if TYPE_CHECKING:
    from opentelemetry.trace import Span as _Span

    from litellm.integrations.lens import TraceReceiver
    from litellm.repositories.database import Database

    Span = _Span
else:
    Span = Any


class ProxyLifespanState(TypedDict):
    tracing_receiver: ReadOnly["TraceReceiver | None"]
    database: ReadOnly["Database | None"]


class ReconcileOutcome(NamedTuple):
    """What a model reconcile observed, captured while it still held the reconcile
    lock.

    Both fields have to be read under that lock to be worth anything. ``live_after``
    in particular is the router's serving state the instant this reconcile finished,
    which is NOT the same as what a later snapshot would see: any other model write
    admitted in between briefly un-serves every db model (see ``clear_cache``), so a
    caller that re-snapshots at verdict time can observe that hole and blame its own
    reload for it.

    - ``still_desired``: the db + config ids the reconcile reconciled against, or None
      when no reconcile ran and the desired set is therefore unknown.
    - ``live_after``: the ids the router served immediately after the reconcile, or
      None when no reconcile ran.
    """

    still_desired: frozenset[str] | None
    live_after: frozenset[str] | None


class SupportedDBObjectType(str, enum.Enum):
    """
    Supported database object types for fine-grained DB storage control.
    Use in general_settings.supported_db_objects to specify which objects to load from DB.
    """

    MODELS = "models"
    MCP = "mcp"
    GUARDRAILS = "guardrails"
    POLICIES = "policies"
    VECTOR_STORES = "vector_stores"
    PASS_THROUGH_ENDPOINTS = "pass_through_endpoints"
    PROMPTS = "prompts"
    MODEL_COST_MAP = "model_cost_map"
    TOOLS = "tools"
    CONFIG_OVERRIDES = "config_overrides"
    WEBSEARCH_INTERCEPTION_SETTINGS = "websearch_interception_settings"

    def __str__(self):
        return str(self.value)


class LiteLLMTeamRoles(enum.Enum):
    # team admin
    TEAM_ADMIN = "admin"
    # team member
    TEAM_MEMBER = "user"


from litellm.types.proxy.auth.user_roles import (  # noqa: E402  # re-export after the definitions above
    LitellmUserRoles as LitellmUserRoles,  # noqa: PLC0414  # public re-export
)


class LitellmTableNames(str, enum.Enum):
    """
    Enum for Table Names used by LiteLLM
    """

    TEAM_TABLE_NAME = "LiteLLM_TeamTable"
    USER_TABLE_NAME = "LiteLLM_UserTable"
    KEY_TABLE_NAME = "LiteLLM_VerificationToken"
    PROXY_MODEL_TABLE_NAME = "LiteLLM_ProxyModelTable"
    MANAGED_FILE_TABLE_NAME = "LiteLLM_ManagedFileTable"
    TOOL_TABLE_NAME = "LiteLLM_ToolTable"
    CACHE_CONFIG_TABLE_NAME = "LiteLLM_CacheConfig"
    CONFIG_OVERRIDES_TABLE_NAME = "LiteLLM_ConfigOverrides"
    CONFIG_TABLE_NAME = "LiteLLM_Config"
    SSO_CONFIG_TABLE_NAME = "LiteLLM_SSOConfig"
    UI_SETTINGS_TABLE_NAME = "LiteLLM_UISettings"
    AGENT_TABLE_NAME = "LiteLLM_AgentsTable"
    GUARDRAILS_TABLE_NAME = "LiteLLM_GuardrailsTable"
    MCP_SERVER_TABLE_NAME = "LiteLLM_MCPServerTable"
    MCP_TOOLSET_TABLE_NAME = "LiteLLM_MCPToolsetTable"


from litellm.types.integrations.slack_alerting import (
    Litellm_EntityType as Litellm_EntityType,  # noqa: E402, PLC0414  # public re-export
)
from litellm.types.proxy.auth.user_api_key_auth import (  # noqa: E402  # re-export after the definitions above
    hash_token as hash_token,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.auth.user_roles import (  # noqa: E402  # re-export after the definitions above
    KeyManagementRoutes as KeyManagementRoutes,  # noqa: PLC0414  # public re-export
)

CLAUDE_CODE_GATEWAY_PREFIX: Final = "/claude_code_gateway"
MODEL_LIST_ROUTES: Final = ("/models", "/v1/models", "/claude_code_gateway/v1/models")


class LiteLLMRoutes(enum.Enum):
    openai_route_names = [
        "chat_completion",
        "completion",
        "embeddings",
        "image_generation",
        "video_generation",
        "audio_transcriptions",
        "moderations",
        "model_list",  # OpenAI /v1/models route
    ]
    openai_routes = [
        # chat completions
        "/engines/{model}/chat/completions",
        "/openai/deployments/{model}/chat/completions",
        "/chat/completions",
        "/v1/chat/completions",
        "/v1/litellm-chat/conversations",
        "/v1/litellm-chat/conversations/{chat_id}",
        "/v1/litellm-chat/vercel-ai/chat",
        "/v1/litellm-chat/a2a-agents",
        "/v1/litellm-chat/mcp-servers",
        "/cursor/chat/completions",
        "/cursor/models",
        "/cursor/v1/models",
        # completions
        "/engines/{model}/completions",
        "/openai/deployments/{model}/completions",
        "/completions",
        "/v1/completions",
        # embeddings
        "/engines/{model}/embeddings",
        "/openai/deployments/{model}/embeddings",
        "/embeddings",
        "/v1/embeddings",
        # image generation
        "/images/generations",
        "/v1/images/generations",
        # image edit
        "/images/edits",
        "/v1/images/edits",
        # video generation
        "/videos",
        "/v1/videos",
        "/videos/{video_id}",
        "/v1/videos/{video_id}",
        "/videos/{video_id}/content",
        "/v1/videos/{video_id}/content",
        "/videos/{video_id}/remix",
        "/v1/videos/{video_id}/remix",
        # audio transcription
        "/audio/transcriptions",
        "/v1/audio/transcriptions",
        # audio Speech
        "/audio/speech",
        "/v1/audio/speech",
        # moderations
        "/moderations",
        "/v1/moderations",
        # batches
        "/v1/batches",
        "/batches",
        "/v1/batches/{batch_id}",
        "/batches/{batch_id}",
        "/v1/batches/{batch_id}/cancel",
        "/batches/{batch_id}/cancel",
        # files
        "/v1/files",
        "/files",
        "/v1/files/{file_id}",
        "/files/{file_id}",
        "/v1/files/{file_id}/content",
        "/files/{file_id}/content",
        # fine_tuning
        "/fine_tuning/jobs",
        "/v1/fine_tuning/jobs",
        "/fine_tuning/jobs/{fine_tuning_job_id}",
        "/v1/fine_tuning/jobs/{fine_tuning_job_id}",
        "/fine_tuning/jobs/{fine_tuning_job_id}/cancel",
        "/v1/fine_tuning/jobs/{fine_tuning_job_id}/cancel",
        # models
        *MODEL_LIST_ROUTES,
        # token counter
        "/utils/token_counter",
        "/utils/model_info",
        "/utils/transform_request",
        # rerank
        "/rerank",
        "/v1/rerank",
        "/v2/rerank",
        # realtime
        "/realtime",
        "/v1/realtime",
        "/openai/v1/realtime",
        "/live/sessions",
        "/v1/live/sessions",
        "/openai/v1/live/sessions",
        "/live/sessions/{session_id}/attach",
        "/v1/live/sessions/{session_id}/attach",
        "/openai/v1/live/sessions/{session_id}/attach",
        "/realtime?{model}",
        "/v1/realtime?{model}",
        "/openai/v1/realtime?{model}",
        "/realtime/translations",
        "/v1/realtime/translations",
        # realtime (GA WebRTC HTTP routes)
        "/realtime/client_secrets",
        "/v1/realtime/client_secrets",
        "/openai/v1/realtime/client_secrets",
        "/realtime/calls",
        "/v1/realtime/calls",
        "/openai/v1/realtime/calls",
        "/realtime/transcription_sessions",
        "/v1/realtime/transcription_sessions",
        "/openai/v1/realtime/transcription_sessions",
        "/realtime/translations/client_secrets",
        "/v1/realtime/translations/client_secrets",
        "/realtime/translations/calls",
        "/v1/realtime/translations/calls",
        # responses API
        "/responses",
        "/v1/responses",
        "/openai/v1/responses",
        "/responses/{response_id}",
        "/v1/responses/{response_id}",
        "/openai/v1/responses/{response_id}",
        "/responses/{response_id}/input_items",
        "/v1/responses/{response_id}/input_items",
        "/openai/v1/responses/{response_id}/input_items",
        "/responses/{response_id}/cancel",
        "/v1/responses/{response_id}/cancel",
        "/openai/v1/responses/{response_id}/cancel",
        "/responses/input_tokens",
        "/v1/responses/input_tokens",
        "/openai/v1/responses/input_tokens",
        # vector stores
        "/vector_stores",
        "/v1/vector_stores",
        "/vector_stores/{vector_store_id}",
        "/v1/vector_stores/{vector_store_id}",
        "/vector_stores/{vector_store_id}/search",
        "/v1/vector_stores/{vector_store_id}/search",
        "/vector_stores/{vector_store_id}/files",
        "/v1/vector_stores/{vector_store_id}/files",
        "/vector_stores/{vector_store_id}/files/{file_id}",
        "/v1/vector_stores/{vector_store_id}/files/{file_id}",
        "/vector_stores/{vector_store_id}/files/{file_id}/content",
        "/v1/vector_stores/{vector_store_id}/files/{file_id}/content",
        "/vector_store/list",
        "/v1/vector_store/list",
        # search
        "/search",
        "/v1/search",
        "/search/{search_tool_name}",
        "/v1/search/{search_tool_name}",
        "/decisions",
        "/v1/decisions",
        "/systemone",
        "/v1/systemone",
        "/extraction",
        "/v1/extraction",
        # OCR
        "/ocr",
        "/v1/ocr",
        # containers API
        "/containers",
        "/v1/containers",
        "/containers/*",
        "/v1/containers/*",
    ]

    mapped_pass_through_routes = [
        "/backend-api/codex",
        "/bedrock",
        "/comprehendmedical",
        "/azure_speech",
        "/transcribe",
        "/vertex-ai",
        "/vertex_ai",
        "/cohere",
        "/cursor",
        "/cursor-cli",
        "/gemini",
        "/anthropic",
        "/langfuse",
        "/azure",
        "/azure_ai",
        "/openai",
        "/openai_passthrough",
        "/assemblyai",
        "/eu.assemblyai",
        "/tinyfish",
        "/vllm",
        "/mistral",
        "/laya",
        "/bespoke",
        "/openrouter",
        "/milvus",
        "/opensearch",
        "/gigachat",
        "/watsonx",
        "/nvidia_nim",
        "/deepgram",
        "/fal_ai",
    ]

    #########################################################
    # e.g /vllm/*, anthropic/*, etc.
    # allows using /anthropic/v1/messages, /vllm/v1/chat/completions, etc.
    #########################################################
    passthrough_routes_wildcard = [f"{route}/*" for route in mapped_pass_through_routes]

    trace_telemetry_routes = (
        "/v1/traces",
        "/v1/logs",
        "/v1/traces/query",
        "/v1/traces/query/help",
        "/v1/traces/{trace_id}",
        "/v1/traces/{trace_id}/conversation",
        "/v1/traces/{trace_id}/spans/{span_id}",
        "/v1/traces/{trace_id}/spans/{span_id}/error",
    )

    skill_hub_routes = (
        "/skill-hub/skills",
        "/skill-hub/skills/upload",
        "/skill-hub/skills/import",
        "/skill-hub/skills/scan",
        "/skill-hub/skills/{name}",
        "/skill-hub/skills/{name}/archive",
        "/skill-hub/skills/{name}/content",
        "/skill-hub/skills/{plugin_name}/downloads",
        "/skill-hub/skills/{name}/downloads/export",
        "/skill-hub/skills/{name}/versions",
        "/skill-hub/skills/{name}/versions/{version_id}",
        "/skill-hub/skills/{name}/versions/{version_id}/archive",
        "/skill-hub/skills/{name}/versions/{version_id}/restore",
        "/skill-hub/skills/{name}/publish",
        "/skill-hub/skills/{name}/unpublish",
        "/skill-hub/skills/{name}/upload",
        "/skill-hub/skills/{name}/refresh",
        "/skill-hub/refresh-schedule",
        "/skill-hub/submissions",
        "/skill-hub/submissions/{submission_id}",
        "/skill-hub/submissions/{submission_id}/archive",
        "/skill-hub/submissions/{submission_id}/upload",
        "/skill-hub/submissions/{submission_id}/withdraw",
        "/skill-hub/submissions/{submission_id}/approve",
        "/skill-hub/submissions/{submission_id}/reject",
        "/skill-hub/submissions/{submission_id}/scan",
    )

    litellm_native_routes = [
        "/rag/ingest",
        "/v1/rag/ingest",
        "/rag/query",
        "/v1/rag/query",
        *trace_telemetry_routes,
    ]

    anthropic_routes = [
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/claude_code_gateway/v1/messages",
        "/claude_code_gateway/v1/messages/count_tokens",
        "/v1/skills",
        "/v1/skills/{skill_id}",
        "/claude-code/marketplace.json",
        "/claude-code/plugins",
        "/claude-code/plugins/upload",
        "/claude-code/plugins/{plugin_name}/archive/{digest}.zip",
        "/claude-code/plugins/{plugin_name}/downloads",
        "/claude-code/plugins/{plugin_name}",
    ]

    # MCP tool-call / passthrough routes — data-plane. Gated by DISABLE_LLM_API_ENDPOINTS.
    mcp_inference_routes = [
        "/mcp",
        "/mcp/",
        "/mcp/sse/",
        "/mcp/sse/messages",
        "/mcp/sse/messages/",
        "/mcp/proxy",
        "/mcp/{subpath}",
        "/mcp/tools",
        "/mcp/tools/list",
        "/mcp/tools/call",
        "/mcp-rest/tools/list",
        "/mcp-rest/tools/call",
        "/v1/mcp/tools",
        "/introspect",
        "/token",
    ]

    # MCP server CRUD routes — control-plane. Gated by DISABLE_ADMIN_ENDPOINTS.
    mcp_management_routes = [
        "/v1/mcp/server",
        "/v1/mcp/server/{path:path}",
        "/v1/mcp/sessions",
        "/v1/mcp/logs",
    ]

    # Backwards-compat union — virtual keys may be configured with
    # allowed_routes=["mcp_routes"], which should cover both halves.
    mcp_routes = mcp_inference_routes + mcp_management_routes

    # A2A agent invocation / discovery routes — data-plane. Gated by DISABLE_LLM_API_ENDPOINTS.
    agent_inference_routes = (
        "/agents",
        "/a2a/{agent_id}",
        "/a2a/{agent_id}/message/send",
        "/v1/a2a/{agent_id}/message/send",
        "/a2a/{agent_id}/message/stream",
        "/v1/a2a/{agent_id}/message/stream",
        "/a2a/{agent_id}/.well-known/agent-card.json",
    )

    # Agent registry CRUD routes — control-plane. Gated by DISABLE_ADMIN_ENDPOINTS.
    # The handlers in agent_endpoints/endpoints.py enforce proxy-admin on writes and
    # scope reads by role, so these also appear in self_managed_routes.
    agent_management_routes = (
        "/v1/agents",
        "/v1/agents/{agent_id}",
        "/v1/agents/make_public",
        "/v1/agents/{agent_id}/make_public",
        "/v1/agents/{agent_id}/kill_switch",
        "/v1/agents/identity/providers/okta",
    )

    agent_change_routes = (
        "/v1/change_requests",
        "/v1/change_requests/agents",
        "/v1/change_requests/{change_id}",
        "/v1/change_requests/{change_id}/withdraw",
        "/v1/change_requests/{change_id}/decide",
        "/v1/agents/{agent_id}/rollback",
    )

    # Backwards-compat union — virtual keys may be configured with
    # allowed_routes=["agent_routes"], which should cover both halves.
    agent_routes = agent_inference_routes + agent_management_routes + agent_change_routes

    google_routes = [
        "/antigravity/code-assist/v1internal:{method}",
        "/antigravity/code-assist/v1internal/operations/{operation}",
        "/v1beta/models/{model_name:path}:countTokens",
        "/v1beta/models/{model_name:path}:generateContent",
        "/v1beta/models/{model_name:path}:streamGenerateContent",
        "/v1/models/{model_name:path}:countTokens",
        "/v1/models/{model_name:path}:generateContent",
        "/v1/models/{model_name:path}:streamGenerateContent",
        "/models/{model_name:path}:countTokens",
        "/models/{model_name:path}:generateContent",
        "/models/{model_name:path}:streamGenerateContent",
        # Google Interactions API
        "/interactions",
        "/v1beta/interactions",
        "/v1/interactions",
        "/interactions/{interaction_id}",
        "/v1beta/interactions/{interaction_id}",
        "/v1/interactions/{interaction_id}",
        "/interactions/{interaction_id}/cancel",
        "/v1beta/interactions/{interaction_id}/cancel",
        "/v1/interactions/{interaction_id}/cancel",
        # Google Managed Agents API
        "/v1beta/agents",
        "/v1beta/agents/{name}",
        "/v1beta/agents/{name}/versions",
    ]

    apply_guardrail_routes = [
        "/guardrails/apply_guardrail",
    ]

    model_info_routes = [
        "/model/info",
        "/v1/model/info",
        "/model_group/info",
    ]

    llm_api_routes = (
        openai_routes
        + anthropic_routes
        + google_routes
        + mapped_pass_through_routes
        + passthrough_routes_wildcard
        + apply_guardrail_routes
        + mcp_inference_routes
        + litellm_native_routes
        + list(agent_inference_routes)
        + model_info_routes
    )
    llm_api_routes_without_mcp = sorted(set(llm_api_routes) - set(mcp_inference_routes))
    info_routes = [
        "/key/info",
        "/key/health",
        "/team/info",
        "/management/v1/teams/{team_id}/members",
        "/team/list",
        "/v2/team/list",
        "/organization/list",
        "/team/available",
        "/team/metadata_schema",
        "/user/info",
        "/v2/user/info",
        "/management/v1/users/me",
        "/management/v1/users/me/permissions",
        "/model/info",
        "/v1/model/info",
        "/v2/model/info",
        "/v2/key/info",
        "/model_group/info",
        "/health",
        "/health/services",
        "/key/list",
        "/user/filter/ui",
        *MODEL_LIST_ROUTES,
        "/sso/get/ui_settings",
        "/get/user_banner",
        "/get/latest_release_info",
        "/get/reference_exchange_rates",
    ]

    # NOTE: ROUTES ONLY FOR MASTER KEY - only the Master Key should be able to Reset Spend
    master_key_only_routes = [
        "/global/spend/reset",
        "/memory-usage-in-mem-cache",
        "/memory-usage-in-mem-cache-items",
    ]

    key_management_routes = [
        KeyManagementRoutes.KEY_GENERATE.value,
        KeyManagementRoutes.KEY_UPDATE.value,
        KeyManagementRoutes.KEY_DELETE.value,
        KeyManagementRoutes.KEY_INFO.value,
        KeyManagementRoutes.KEY_REGENERATE.value,
        KeyManagementRoutes.KEY_GENERATE_SERVICE_ACCOUNT.value,
        KeyManagementRoutes.KEY_REGENERATE_WITH_PATH_PARAM.value,
        KeyManagementRoutes.KEY_LIST.value,
        KeyManagementRoutes.KEY_BLOCK.value,
        KeyManagementRoutes.KEY_UNBLOCK.value,
        KeyManagementRoutes.KEY_BULK_UPDATE.value,
        KeyManagementRoutes.TEAM_KEY_BULK_UPDATE.value,
        KeyManagementRoutes.TEAM_KEY_BULK_GENERATE.value,
        KeyManagementRoutes.TEAM_DAILY_ACTIVITY.value,
        KeyManagementRoutes.TEAM_DAILY_ACTIVITY_AGGREGATED.value,
        KeyManagementRoutes.TEAM_DAILY_ACTIVITY_AGGREGATED_KEYS.value,
        KeyManagementRoutes.TEAM_DAILY_ACTIVITY_AGGREGATED_SEARCH.value,
        KeyManagementRoutes.TEAM_DAILY_ACTIVITY_AGGREGATED_MODEL_TOP_KEYS.value,
        KeyManagementRoutes.TEAM_DAILY_ACTIVITY_EXPORT.value,
        KeyManagementRoutes.SPEND_LOGS.value,
        KeyManagementRoutes.SPEND_LOGS_V2.value,
        KeyManagementRoutes.KEY_RESET_SPEND.value,
        KeyManagementRoutes.KEY_ALIASES.value,
        KeyManagementRoutes.KEY_ACCESS_GROUP_ASSIGNMENT.value,
        KeyManagementRoutes.AUTO_ROUTER_MANAGE.value,
    ]

    team_service_account_key_routes = (
        KeyManagementRoutes.KEY_GENERATE.value,
        KeyManagementRoutes.KEY_UPDATE.value,
        KeyManagementRoutes.KEY_DELETE.value,
    )

    management_routes = (
        [
            # user
            "/user/new",
            "/management/v1/users/bulk",
            "/user/update",
            "/user/bulk_update",
            "/user/delete",
            "/management/v1/users/bulk_delete",
            "/user/info",
            "/user/list",
            "/user/daily/activity",
            "/user/daily/activity/aggregated",
            "/user/daily/activity/aggregated/keys",
            "/user/daily/activity/aggregated/search",
            "/user/daily/activity/aggregated/model_top_keys",
            "/user/daily/activity/export",
            "/user/daily/activity/aggregated/cache_leakage_keys",
            "/user/daily/activity/aggregated/users",
            # team
            "/team/new",
            "/team/update",
            "/team/{team_id}",
            "/team/delete",
            "/team/list",
            "/v2/team/list",
            "/team/info",
            "/management/v1/teams/{team_id}/members",
            "/team/block",
            "/team/unblock",
            "/team/available",
            "/team/metadata_schema",
            "/team/permissions_list",
            "/team/permissions_update",
            "/team/permissions_bulk_update",
            "/team/daily/activity",
            "/team/daily/activity/aggregated",
            "/team/daily/activity/aggregated/keys",
            "/team/daily/activity/aggregated/search",
            "/team/daily/activity/aggregated/model_top_keys",
            "/team/daily/activity/export",
            "/team/spend/by_user",
            # gateway request counts (SGR); deployment-wide, admin-only
            "/gateway/daily/activity",
            "/subscription_accounts/usage",
            "/subscription_accounts/new",
            "/subscription_accounts/update",
            "/subscription_accounts/delete",
            # model
            "/model/new",
            "/model/update",
            "/model/{model_id}/update",
            "/model/delete",
            "/model/info",
            "/model/{model_id}/kubernetes_pods",
            "/jwt/key/mapping/new",
            "/jwt/key/mapping/update",
            "/jwt/key/mapping/delete",
            "/jwt/key/mapping/list",
            "/jwt/key/mapping/info",
            "/management/v1/customer_organizations",
            "/management/v1/apps",
            "/management/v1/apps/{app_id}",
            "/management/v1/apps/{app_id}/customer_organizations/{customer_org_id}",
            "/management/v1/apps/{app_id}/customer_members/{customer_member_id}",
            "/management/v1/customer_organizations/daily/activity/aggregated",
            "/management/v1/customer_organizations/{customer_org_id}",
            "/management/v1/customer_organizations/daily/activity",
            "/management/v1/customer_organizations/{customer_org_id}/default_budgets",
            "/management/v1/customer_organizations/{customer_org_id}/default_budgets/{budget_id}",
            "/management/v1/customer_teams",
            "/management/v1/customer_teams/{customer_team_id}",
            "/management/v1/customer_teams/daily/activity",
            "/management/v1/customer_members",
            "/management/v1/customer_members/{customer_member_id}",
            "/management/v1/customer_members/daily/activity",
        ]
        + key_management_routes
        + mcp_management_routes
        + list(agent_management_routes)
        + list(agent_change_routes)
        + list(skill_hub_routes)
    )

    spend_tracking_routes = [
        # spend
        "/spend/keys",
        "/spend/users",
        "/spend/tags",
        "/spend/calculate",
        "/spend/logs",
        "/spend/logs/v2",
        "/spend/logs/ui",
        "/spend/logs/ui/{request_id}",
        "/spend/logs/session/ui",
        "/key/spend/report",
        "/user/spend/report",
        "/team/spend/report",
        "/organization/spend/report",
        # Reads end users out of spend logs, scoped to the caller's own rows and
        # permitted teams exactly like /spend/logs/ui — it belongs to the same
        # access tier, not to customer management.
        "/management/v1/spend_logs/end_users",
        "/management/v1/spend_logs/users",
        "/cost/estimate",
    ]

    global_spend_tracking_routes = [
        # global spend
        "/global/spend/logs",
        "/global/spend",
        "/global/spend/keys",
        "/global/spend/teams",
        "/global/spend/end_users",
        "/global/spend/models",
        "/global/predict/spend/logs",
        "/global/spend/report",
        "/global/spend/provider",
        "/global/spend/tags",
        "/global/spend/all_tag_names",
        "/spend/capture_rate",
    ]

    public_routes = frozenset(
        (
            "/routes",
            "/",
            "/health/liveliness",
            "/health/liveness",
            "/test",
            "/config/yaml",
            "/litellm/.well-known/litellm-ui-config",
            "/.well-known/litellm-ui-config",
            "/public/model_hub",
            "/public/v1/model_hub",
            "/public/v1/model_hub/providers",
            "/public/v1/model_hub/modes",
            "/public/v1/model_hub/features",
            "/public/model_hub/info",
            "/public/agent_hub",
            "/public/mcp_hub",
            "/public/skill_hub",
            "/public/artifact",
            "/public/artifact/upload",
            "/public/litellm_model_cost_map",
            "/moyai/connect/exchange",
        )
    )

    # Retained for backwards compatibility with JWT auth configs that reference
    # "ui_routes" in admin_allowed_routes. Not used by the proxy's own route
    # authorization — UI tokens now go through the same RBAC path as API tokens.
    ui_routes = [
        "/sso",
        "/sso/get/ui_settings",
        "/get/ui_settings",
        "/login",
        "/key/info",
        "/config",
        "/spend",
        "/model/info",
        "/v2/model/info",
        "/v2/key/info",
        *MODEL_LIST_ROUTES,
        "/global/spend",
        "/global/spend/logs",
        "/global/spend/keys",
        "/global/spend/models",
        "/global/spend/tags",
        "/global/predict/spend/logs",
        "/global/activity",
        "/gateway/daily/activity",
        "/health/services",
    ] + info_routes

    # Stateless validators on caller-supplied log data; source logs are
    # already accessible via spend_tracking_routes, so no scope expansion.
    compliance_check_routes = [
        "/compliance/eu-ai-act",
        "/compliance/gdpr",
    ]

    # Routes in `global_spend_tracking_routes` return proxy-wide spend across
    # every team, customer, and api_key. They are intentionally NOT included
    # here — non-admin roles must not see other tenants' spend. Admin roles go
    # through their own branches in `route_checks.py`, and a key minted with
    # the `get_spend_routes` permission retains explicit opt-in access.
    internal_user_routes = (
        [
            "/global/activity",
            "/global/activity/model",
            "/global/activity/cache_hits",
            # Tag usage endpoints scope internal users to tags produced by
            # their own keys in tag_management_endpoints.py.
            "/tag/daily/activity",
            "/tag/daily/activity/aggregated",
            "/tag/daily/activity/aggregated/keys",
            "/tag/daily/activity/aggregated/search",
            "/tag/daily/activity/aggregated/model_top_keys",
            "/tag/daily/activity/export",
            "/tag/list",
            "/v1/models/{model_id}",
            "/models/{model_id}",
            "/guardrails/list",
            "/v2/guardrails/list",
            "/project/list",
            "/project/info",
            # Read-only search tool routes power the Search Tools UI page.
            # Create/update/delete and test_connection stay admin-only.
            "/search_tools/list",
            "/search_tools/ui/available_providers",
            "/model/provider_plugins",
        ]
        + spend_tracking_routes
        + key_management_routes
        + compliance_check_routes
    )

    internal_user_view_only_routes = (
        spend_tracking_routes
        + compliance_check_routes
        + [
            # Tag usage endpoints scope internal viewers to tags produced by
            # their own keys in tag_management_endpoints.py.
            "/tag/daily/activity",
            "/tag/daily/activity/aggregated",
            "/tag/daily/activity/aggregated/keys",
            "/tag/daily/activity/aggregated/search",
            "/tag/daily/activity/aggregated/model_top_keys",
            "/tag/daily/activity/export",
            "/tag/list",
        ]
    )

    own_spend_log_routes = ("/spend/logs", "/spend/logs/v2")

    self_managed_routes = [
        "/management/v1/customer_budget_increase_requests",
        "/management/v1/apps",
        "/management/v1/apps/definition",
        "/management/v1/apps/{app_id}",
        "/management/v1/apps/{app_id}/customer_organizations/{customer_org_id}",
        "/management/v1/apps/{app_id}/customer_members/{customer_member_id}",
        "/management/v1/customer_organizations/daily/activity/aggregated",
        "/management/v1/customer_organizations/daily/activity",
        "/management/v1/customer_teams/daily/activity",
        "/management/v1/customer_members/daily/activity",
        *own_spend_log_routes,
        # Every handler scopes artifacts to the caller: listing and opening return only what they may view, and
        # sharing or deleting needs the owner or a proxy admin.
        "/artifact/list",
        "/artifact/{artifact_id}",
        "/artifact/{artifact_id}/comments",
        "/artifact/{artifact_id}/comments/{comment_id}",
        "/lens",
        "/lens/{path:path}",
        "/telemetry/ui_events",
        "/telemetry/ui_events/enabled",
        # update_team resolves proxy/org/team admin itself and filters team admins
        # through the team_admin_editable_team_fields setting
        "/team/update",
        "/team/member_add",
        "/team/member_delete",
        "/management/v1/teams/{team_id}/members",
        "/management/v1/teams/{team_id}/members/bulk_delete",
        "/management/v1/teams/{team_id}/members/bulk_update",
        "/team/member_update",
        "/team/{team_id}/member/{user_id}/reset_spend",
        "/team/{team_id}/member/{user_id}/reset_budget",
        "/team/permissions_list",
        "/team/permissions_update",
        "/team/daily/activity",
        "/team/daily/activity/aggregated",
        "/team/daily/activity/aggregated/keys",
        "/team/daily/activity/aggregated/search",
        "/team/daily/activity/aggregated/model_top_keys",
        "/team/daily/activity/export",
        "/team/spend/by_user",
        "/team/{team_id}/members/me",
        # POST/GET the team's logging callbacks, and DELETE one of them. Every
        # handler asks TeamAccess.allows for TEAM_OR_ORG_ADMIN: a proxy admin, an
        # org admin for the team, or an admin of this team.
        #
        # team_id is a free-form string, so it spells these with the same path
        # converter the router uses; the gate matches that converter.
        "/team/{team_id:path}/callback",
        "/team/{team_id:path}/callback/{callback_name}",
        "/model/new",
        "/model/update",
        "/model/delete",
        "/user/daily/activity",
        "/user/daily/activity/aggregated",
        "/user/daily/activity/aggregated/keys",
        "/user/daily/activity/aggregated/search",
        "/user/daily/activity/aggregated/model_top_keys",
        "/user/daily/activity/export",
        "/user/daily/activity/aggregated/cache_leakage_keys",
        "/user/daily/activity/aggregated/users",
        # Endpoint restricts results to organizations the caller is ORG_ADMIN
        # of; a caller who administers none gets an empty result set.
        "/organization/daily/activity",
        "/organization/daily/activity/aggregated",
        "/organization/daily/activity/aggregated/keys",
        "/organization/daily/activity/aggregated/search",
        "/organization/daily/activity/aggregated/model_top_keys",
        "/organization/daily/activity/export",
        "/user/available_roles",  # read-only role metadata; any authenticated user may read
        # Claude Code gateway: the signed-in CLI fetches its managed settings and posts its own telemetry
        "/claude_code_gateway/managed/settings",
        "/claude_code_gateway/v1/metrics",
        "/claude_code_gateway/v1/logs",
        "/claude_code_gateway/v1/traces",
        "/user/list",  # org admins checked in endpoint; non-admins get 403
        "/management/v1/users/bulk_delete",  # proxy admins delete anyone, org admins only their orgs' users; others 403
        "/user/password/change",  # endpoint only ever writes the caller's own row
        "/session/logout",  # endpoint only ever revokes the caller's own session key
        "/model/{model_id}/update",
        "/prompt/list",
        "/prompt/info",
        "/vector_store/info",
        # Project read routes - endpoint scopes results to caller's teams (non-admin)
        "/project/list",
        "/project/info",
        # Project write routes - endpoint checks team admin + team_admin_editable_team_fields "projects"
        "/project/new",
        "/project/update",
        # Endpoint enforces proxy-admin vs team-admin model access itself.
        "/health/test_connection",
        # Invitation routes - org/team admins checked in endpoint via _user_has_admin_privileges
        "/invitation/new",
        "/invitation/delete",
        # Team guardrail submission - requires team-scoped key; endpoint enforces team_id
        "/guardrails/register",
        # Team guardrail submissions - endpoint scopes results to caller's teams (non-admin)
        "/guardrails/submissions",
        "/guardrails/submissions/{guardrail_id}",
        # Auto-router dry runs - both gate like the /model/new write they rehearse:
        # proxy admin, or team admin naming their own team via team_id
        "/auto_router/test_routing",
        "/auto_router/validate_complexity_router_config",
        "/auto_router/availability",
        # Per-session auto-router read - the endpoint scopes the row to the caller's own key hash
        "/auto_router/session",
        "/cost/predict-cache",
        # Agent registry - reads are role-scoped and writes are proxy-admin-gated
        # inside agent_endpoints/endpoints.py
        *agent_management_routes,
        *agent_change_routes,
        *skill_hub_routes,
    ]  # routes that manage their own allowed/disallowed logic

    ## Org Admin Routes ##

    # Routes only an Org Admin Can Access
    org_admin_only_routes = [
        "/organization/info",
        "/organization/delete",
        "/organization/member_add",
        "/organization/member_update",
        # member_delete is equally destructive as member_add / member_update
        # and must be scoped the same way — otherwise it falls through to
        # the management_routes / self_managed_routes path and lets any
        # non-PROXY_ADMIN caller that reaches the route delete arbitrary
        # org memberships without the organization_role_based_access_check
        # that member_add / member_update trigger.
        "/organization/member_delete",
    ]

    # Routes accessible by Admin Viewer (read-only admin access).
    #
    # Admin Viewer follows a read-parity-with-Proxy-Admin rule: anything Proxy
    # Admin can read/list/get, Admin Viewer can too (no writes, no cost-incurring
    # actions).
    #
    # NOTE: This list is no longer the primary mechanism for granting access —
    # `_check_proxy_admin_viewer_access()` in route_checks.py default-allows
    # any safe HTTP method (GET/HEAD/OPTIONS) on non-inference routes. This
    # list now matters only for non-GET routes that are semantically reads
    # (e.g. POST /spend/calculate). Adding a new GET endpoint does not require
    # updating this list — the default-allow behavior covers it automatically.
    admin_viewer_routes = (
        [
            "/telemetry/ui_events",
            "/lens/traces/findings",
            "/lens/traces/signals",
            "/lens/feedback/summary",
            "/user/list",
            "/user/available_users",
            "/user/available_roles",
            "/user/daily/activity",
            "/user/daily/activity/aggregated",
            "/user/daily/activity/aggregated/keys",
            "/user/daily/activity/aggregated/search",
            "/user/daily/activity/aggregated/model_top_keys",
            "/user/daily/activity/export",
            "/user/daily/activity/aggregated/cache_leakage_keys",
            "/user/daily/activity/aggregated/users",
            "/team/daily/activity",
            "/team/daily/activity/aggregated",
            "/team/daily/activity/aggregated/keys",
            "/team/daily/activity/aggregated/search",
            "/team/daily/activity/aggregated/model_top_keys",
            "/team/daily/activity/export",
            "/tag/daily/activity",
            "/tag/daily/activity/aggregated",
            "/tag/daily/activity/aggregated/keys",
            "/tag/daily/activity/aggregated/search",
            "/tag/daily/activity/aggregated/model_top_keys",
            "/tag/daily/activity/export",
            "/tag/list",
            "/audit",
            "/audit/{id}",
            "/global/activity",
            "/global/activity/model",
            "/global/activity/cache_hits",
            # Customer / end-user listing (handlers already gate on
            # PROXY_ADMIN_VIEW_ONLY — the route gate must match).
            "/customer/list",
            "/customer/info",
            # UI Logs page session detail drawer and the end-user filter facet.
            # The list endpoint `/spend/logs/ui` and the single-log detail route
            # `/spend/logs/ui/{request_id}` are covered via spend_tracking_routes
            # below.
            "/spend/logs/session/ui",
            "/management/v1/spend_logs/end_users",
            "/management/v1/spend_logs/users",
            # Settings / observability read endpoints exposed in admin-only
            # sidebar groups (Logging & Alerts, Admin Settings, Budgets,
            # Invitations).
            "/callbacks/list",
            "/callbacks/configs",
            "/get/config/callbacks",
            "/alerting/settings",
            "/config/list",
            "/config/field/info",
            "/budget/list",
            "/management/v1/budgets",
            "/budget/settings",
            # Invitation viewing (admin viewer cannot create/delete; can read).
            "/invitation/info",
            # Guardrails / Policies pages (read-only views).
            "/guardrails/list",
            "/v2/guardrails/list",
            "/guardrails/submissions",
            "/guardrails/submissions/{guardrail_id}",
            "/guardrails/usage/overview",
            "/policies/attachments/list",
            # MCP semantic filter settings (read).
            "/get/mcp_semantic_filter_settings",
            # Model cost map maintenance views (read-only status / source).
            "/schedule/model_cost_map_reload/status",
            "/model/cost_map/source",
            # A pure read; POST only so the prompt does not ride in a URL.
            "/auto_router/classifier/default_prompt",
        ]
        # Spend tracking reads (/spend/logs, /spend/logs/ui, /spend/keys,
        # /spend/users, /spend/tags, /spend/calculate, /cost/estimate). Admin
        # Viewer can already read /global/spend/* via global_spend_tracking_routes;
        # the per-tenant /spend/* views were the missing peer.
        + spend_tracking_routes
        + info_routes
    )

    # All routes accesible by an Org Admin
    org_admin_allowed_routes = org_admin_only_routes + management_routes + self_managed_routes + admin_viewer_routes


class LiteLLMPromptInjectionParams(LiteLLMPydanticObjectBase):
    heuristics_check: bool = False
    vector_db_check: bool = False
    llm_api_check: bool = False
    llm_api_name: str | None = None
    llm_api_system_prompt: str | None = None
    llm_api_fail_call_string: str | None = None
    reject_as_response: bool | None = Field(
        default=False,
        description="Return rejected request error message as a string to the user. Default behaviour is to raise an exception.",
    )
    fail_closed: bool = Field(
        default=False,
        description="Raise an HTTP 500 error if an unexpected error occurs during prompt injection detection instead of allowing the request through.",
    )

    @model_validator(mode="before")
    @classmethod
    def check_llm_api_params(cls, values):
        llm_api_check: Final = values.get("llm_api_check")
        if llm_api_check is True:
            if "llm_api_name" not in values or not values["llm_api_name"]:
                raise ValueError("If llm_api_check is set to True, llm_api_name must be provided")
            if "llm_api_system_prompt" not in values or not values["llm_api_system_prompt"]:
                raise ValueError("If llm_api_check is set to True, llm_api_system_prompt must be provided")
            if "llm_api_fail_call_string" not in values or not values["llm_api_fail_call_string"]:
                raise ValueError("If llm_api_check is set to True, llm_api_fail_call_string must be provided")
        return values


######### Request Class Definition ######
class ProxyChatCompletionRequest(LiteLLMPydanticObjectBase):
    """
    Pydantic model for chat completion requests that includes both OpenAI standard fields
    and LiteLLM-specific parameters. This replaces the previous TypedDict version.
    """

    # Required fields (from ChatCompletionRequest)
    model: str
    messages: list[AllMessageValues]

    # Standard OpenAI completion parameters (all optional)
    frequency_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None
    max_tokens: int | None = None
    n: int | None = None
    presence_penalty: float | None = None
    response_format: dict[str, Any] | None = None
    seed: int | None = None
    service_tier: str | None = None
    stop: str | list[str] | None = None
    stream_options: dict[str, Any] | None = None
    temperature: float | None = None
    top_p: float | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    function_call: str | dict[str, Any] | None = None
    functions: list[dict[str, Any]] | None = None
    user: str | None = None
    stream: bool | None = None

    # LiteLLM-specific metadata param (from original ChatCompletionRequest)
    metadata: dict[str, Any] | None = None

    # Optional LiteLLM params
    guardrails: list[str] | None = None
    caching: bool | None = None
    num_retries: int | None = None
    context_window_fallback_dict: dict[str, str] | None = None
    fallbacks: list[str] | None = None


class ModelInfoDelete(LiteLLMPydanticObjectBase):
    id: str


class ModelInfo(LiteLLMPydanticObjectBase):
    id: str | None
    mode: Literal["embedding", "chat", "completion"] | None
    input_cost_per_token: float | None = 0.0
    output_cost_per_token: float | None = 0.0
    max_tokens: int | None = 2048  # assume 2048 if not set

    # for azure models we need users to specify the base model, one azure you can call deployments - azure/my-random-model
    # we look up the base model in model_prices_and_context_window.json
    base_model: (
        Literal[
            "gpt-4-1106-preview", "gpt-4-32k", "gpt-4", "gpt-3.5-turbo-16k", "gpt-3.5-turbo", "text-embedding-ada-002"
        ]
        | None
    )
    discoverable: bool | None = None

    model_config = ConfigDict(protected_namespaces=(), extra="allow")

    @model_validator(mode="before")
    @classmethod
    def set_model_info(cls, values):
        if values.get("id") is None:
            values.update({"id": str(uuid.uuid4())})
        if values.get("mode") is None:
            values.update({"mode": None})
        if values.get("input_cost_per_token") is None:
            values.update({"input_cost_per_token": None})
        if values.get("output_cost_per_token") is None:
            values.update({"output_cost_per_token": None})
        if values.get("max_tokens") is None:
            values.update({"max_tokens": None})
        if values.get("base_model") is None:
            values.update({"base_model": None})
        return values


class ProviderInfo(LiteLLMPydanticObjectBase):
    name: str
    fields: list[ProviderField]


class BlockUsers(LiteLLMPydanticObjectBase):
    user_ids: list[str]  # required


class ModelParams(LiteLLMPydanticObjectBase):
    model_name: str
    litellm_params: dict
    model_info: ModelInfo

    model_config = ConfigDict(protected_namespaces=())

    @model_validator(mode="before")
    @classmethod
    def set_model_info(cls, values):
        if values.get("model_info") is None:
            values.update({"model_info": ModelInfo(id=None, mode="chat", base_model=None)})
        return values


from litellm.models.team import BudgetLimitEntry as BudgetLimitEntry  # noqa: E402
from litellm.types.object_permission import (  # noqa: E402
    ObjectPermissionDict as ObjectPermissionDict,
)
from litellm.types.proxy.management_endpoints.key_requests import (  # noqa: E402  # re-export after the definitions above
    AllowedVectorStoreIndexItem as AllowedVectorStoreIndexItem,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.management_endpoints.key_requests import (  # noqa: E402  # re-export after the definitions above
    GenerateKeyRequest as GenerateKeyRequest,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.management_endpoints.key_requests import (  # noqa: E402  # re-export after the definitions above
    KeyRequestBase as KeyRequestBase,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.management_endpoints.key_requests import (  # noqa: E402  # re-export after the definitions above
    LiteLLMKeyType as LiteLLMKeyType,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.management_endpoints.request_base import (  # noqa: E402  # re-export after the definitions above
    GenerateRequestBase as GenerateRequestBase,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.management_endpoints.request_base import (  # noqa: E402  # re-export after the definitions above
    LiteLLM_ObjectPermissionBase as LiteLLM_ObjectPermissionBase,  # noqa: PLC0414  # public re-export
)


class GenerateKeyResponse(KeyRequestBase):
    key: str
    key_name: str | None = None
    key_type: str | None = None
    expires: datetime | None = None
    user_id: str | None = None
    token_id: str | None = None
    organization_id: str | None = None
    project_id: str | None = None
    litellm_budget_table: Any | None = None
    token: str | None = None
    created_by: str | None = None
    updated_by: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None

    @model_validator(mode="before")
    @classmethod
    def set_model_info(cls, values):
        if values.get("token") is not None:
            values.update({"key": values.get("token")})
        dict_fields: Final = [
            "metadata",
            "aliases",
            "config",
            "permissions",
            "model_max_budget",
            "budget_fallbacks",
            "router_settings",
            "budget_limits",
        ]
        for field in dict_fields:
            value = values.get(field)
            if value is not None and isinstance(value, str):
                try:
                    values[field] = json.loads(value)
                except json.JSONDecodeError:
                    raise ValueError(f"Field {field} should be a valid dictionary")

        return values


from litellm.types.proxy.management_endpoints.key_requests import (  # noqa: E402  # re-export after the definitions above
    RegenerateKeyRequest as RegenerateKeyRequest,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.management_endpoints.key_requests import (  # noqa: E402  # re-export after the definitions above
    UpdateKeyRequest as UpdateKeyRequest,  # noqa: PLC0414  # public re-export
)


class ResetSpendRequest(LiteLLMPydanticObjectBase):
    reset_to: float

    @field_validator("reset_to", mode="before")
    @classmethod
    def reject_bool_reset_to(cls, v):
        # bool is a subclass of int, so pydantic silently coerces True/False into
        # 1.0/0.0 for a `float` field: a caller who accidentally sends a boolean
        # would otherwise get an unintended spend reset instead of a 422.
        if isinstance(v, bool):
            raise ValueError("reset_to must be a number, not a boolean")  # noqa: TRY004  # pydantic needs ValueError
        return v


class KeyRequest(LiteLLMPydanticObjectBase):
    keys: list[str] | None = None
    key_aliases: list[str] | None = None

    @model_validator(mode="before")
    @classmethod
    def validate_at_least_one(cls, values):
        if isinstance(values, bytes):
            return values
        if not values.get("keys") and not values.get("key_aliases"):
            raise ValueError("At least one of 'keys' or 'key_aliases' must be provided.")
        return values


from litellm.models.model import (  # noqa: E402
    LiteLLM_ProxyModelTable as LiteLLM_ProxyModelTable,
)
from litellm.models.team import LiteLLM_ModelTable as LiteLLM_ModelTable  # noqa: E402


# MCP Types
class SpecialMCPServerName(str, enum.Enum):
    all_team_servers = "all-team-mcpservers"
    all_proxy_servers = "all-proxy-mcpservers"


class MCPApprovalStatus(str, enum.Enum):
    pending_review = "pending_review"
    active = "active"
    rejected = "rejected"
    # Short-lived row backing the admin OAuth "Authorize & Fetch Token" flow. Never served: the
    # registry loader and every listing exclude it, so it is reachable only by its own server_id.
    draft = "draft"


from litellm.models.mcp_server import (  # noqa: E402
    MCPEnvVar as MCPEnvVar,
)
from litellm.models.mcp_server import (  # noqa: E402
    MCPEnvVarScope as MCPEnvVarScope,
)


# MCP Proxy Request Types
def _dcr_bridge_auth_type_error(auth_type: object) -> ValueError:
    return ValueError(
        f"dcr_bridge is only supported for auth_type true_passthrough or oauth_delegate (got {auth_type!r}). "
        "The DCR bridge serves gateway-hosted OAuth discovery for the client-forwarded token modes; "
        "interactive oauth2 servers already run the gateway authorization-code flow."
    )


def _per_server_oauth_discovery_error() -> ValueError:
    return ValueError(
        "per_server_oauth_discovery is only supported for auth_type oauth2 with oauth2_flow "
        "authorization_code and without delegate_auth_to_upstream."
    )


def is_per_server_oauth_discovery_eligible(
    auth_type: object, oauth2_flow: object, delegate_auth_to_upstream: object
) -> bool:
    return auth_type == MCPAuth.oauth2 and oauth2_flow == "authorization_code" and not delegate_auth_to_upstream


def _reject_unsupported_per_server_oauth_discovery(values: object, require_auth_type: bool) -> None:
    """Partial updates may omit eligibility fields; those are checked against the stored row by the
    update endpoint. Every field the payload does carry must be eligible on its own."""
    if not isinstance(values, dict) or not values.get("per_server_oauth_discovery"):
        return
    auth_type_ok: Final = values.get("auth_type") == MCPAuth.oauth2 or (
        not require_auth_type and "auth_type" not in values
    )
    oauth2_flow_ok: Final = values.get("oauth2_flow") == "authorization_code" or (
        not require_auth_type and "oauth2_flow" not in values
    )
    if auth_type_ok and oauth2_flow_ok and not values.get("delegate_auth_to_upstream"):
        return
    raise _per_server_oauth_discovery_error()


def _validate_mcp_transport_fields(values: object) -> None:
    if not isinstance(values, dict):
        return
    transport: Final = values.get("transport")
    if transport in (MCPTransport.http, MCPTransport.sse):
        if not values.get("url") and not values.get("spec_path"):
            raise ValueError("url or spec_path is required for HTTP/SSE transport")
        return
    if transport != MCPTransport.stdio:
        return
    if not is_mcp_stdio_enabled():
        raise ValueError(MCP_STDIO_DISABLED_MESSAGE)
    command: Final = values.get("command")
    if not command:
        raise ValueError("command is required for stdio transport")
    if not values.get("args"):
        raise ValueError("args is required for stdio transport")
    if os.path.basename(str(command)) not in MCP_STDIO_ALLOWED_COMMANDS:
        raise ValueError(
            f"Command '{command}' is not in the allowed commands list "
            f"for stdio transport. Allowed commands: {sorted(MCP_STDIO_ALLOWED_COMMANDS)}"
        )


class NewMCPServerRequest(LiteLLMPydanticObjectBase):
    server_id: str | None = None
    server_name: str | None = None
    alias: str | None = None
    description: str | None = None
    transport: MCPTransportType = MCPTransport.sse
    auth_type: MCPAuthType | None = None
    credentials: MCPCredentials | None = None
    url: str | None = None
    spec_path: str | None = None
    mcp_info: MCPInfo | None = None
    mcp_access_groups: list[str] = Field(default_factory=list)
    allowed_tools: list[str] | None = None
    tool_name_to_display_name: dict[str, str] | None = None
    tool_name_to_description: dict[str, str] | None = None
    extra_headers: list[str] | None = None
    static_headers: dict[str, str] | None = None
    env_vars: list[MCPEnvVar] | None = None
    instructions: str | None = None
    # Stdio-specific fields
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    issuer: str | None = None
    authorization_url: str | None = None
    token_url: str | None = None
    registration_url: str | None = None
    oauth2_flow: Literal["client_credentials", "authorization_code"] | None = None
    # Token Exchange (OBO) fields — RFC 8693. These top-level fields are the
    # canonical shape; the same keys inside ``credentials`` are the legacy
    # pre-column REST shape and are lifted into these columns on write (an
    # explicit top-level value wins) and stripped from the stored blob.
    token_exchange_endpoint: str | None = None
    audience: str | None = None
    subject_token_type: str | None = None
    token_exchange_profile: str | None = None
    allow_all_keys: bool = False
    available_on_public_internet: bool = True
    delegate_auth_to_upstream: bool = False
    oauth_passthrough: bool = False
    dcr_bridge: bool | None = None
    per_server_oauth_discovery: bool = False
    forward_client_meta: bool = False
    is_byok: bool = False
    byok_description: list[str] = Field(default_factory=list)
    byok_api_key_help_url: str | None = None
    source_url: str | None = None
    timeout: float | None = None
    max_concurrent_requests: int | None = None
    rpm: int | None = Field(default=None, ge=0)
    events: MCPServerEventsConfig | None = None
    # BYOM submission fields — set by the endpoint, not by the caller.
    # Any caller-provided values are silently overridden before persistence.
    approval_status: str | None = Field(
        default=None,
        description="Server-managed: set by the endpoint; caller values are overridden.",
    )
    submitted_by: str | None = Field(
        default=None,
        description="Server-managed: set by the endpoint; caller values are overridden.",
    )
    submitted_at: datetime | None = Field(
        default=None,
        description="Server-managed: set by the endpoint; caller values are overridden.",
    )

    @model_validator(mode="after")
    def validate_protocol_transport(self) -> "NewMCPServerRequest":
        validate_mcp_protocol_transport(
            TypeAdapter[MCPUpstreamProtocol](MCPUpstreamProtocol).validate_python(
                (self.mcp_info or {}).get("protocol_version", "auto")
            ),
            self.transport,
        )
        return self

    @model_validator(mode="before")
    @classmethod
    def validate_transport_fields(cls, values):
        _validate_mcp_transport_fields(values)
        return values

    @model_validator(mode="before")
    @classmethod
    def validate_credentials_requirements(cls, values):
        """Validate credentials when provided.

        auth_value is optional — users may configure it dynamically
        (e.g. via per-request headers or OAuth2 flows) instead of
        storing a static value at server creation time.
        """
        return values

    @model_validator(mode="before")
    @classmethod
    def validate_dcr_bridge_auth_type(cls, values):
        if not isinstance(values, dict) or not values.get("dcr_bridge"):
            return values
        auth_type: Final = values.get("auth_type")
        if auth_type in (MCPAuth.true_passthrough, MCPAuth.oauth_delegate):
            return values
        raise _dcr_bridge_auth_type_error(auth_type)

    @model_validator(mode="before")
    @classmethod
    def validate_per_server_oauth_discovery_auth_type(cls, values: object) -> object:
        _reject_unsupported_per_server_oauth_discovery(values, require_auth_type=True)
        return values


class AdminNewMCPServerRequest(NewMCPServerRequest):  # frozen-ok: the create handler normalizes the payload in place
    oauth_identity_binding: MCPOAuthIdentityBinding | None = None


class UpdateMCPServerRequest(LiteLLMPydanticObjectBase):
    server_id: str
    preserve_explicit_oauth_settings: bool = Field(
        default=False,
        exclude=True,
        description=(
            "Keep explicitly supplied OAuth settings on upstream or auth changes, "
            "even when their values match the saved settings."
        ),
    )
    server_name: str | None = None
    alias: str | None = None
    description: str | None = None
    transport: MCPTransportType = MCPTransport.sse
    auth_type: MCPAuthType | None = None
    credentials: MCPCredentials | None = None
    url: str | None = None
    spec_path: str | None = None
    mcp_info: MCPInfo | None = None
    mcp_access_groups: list[str] = Field(default_factory=list)
    allowed_tools: list[str] | None = None
    tool_name_to_display_name: dict[str, str] | None = None
    tool_name_to_description: dict[str, str] | None = None
    extra_headers: list[str] | None = None
    static_headers: dict[str, str] | None = None
    env_vars: list[MCPEnvVar] | None = None
    instructions: str | None = None
    # Stdio-specific fields
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    issuer: str | None = None
    authorization_url: str | None = None
    token_url: str | None = None
    registration_url: str | None = None
    oauth2_flow: Literal["client_credentials", "authorization_code"] | None = None
    # Token Exchange (OBO) fields — RFC 8693. These top-level fields are the
    # canonical shape; the same keys inside ``credentials`` are the legacy
    # pre-column REST shape and are lifted into these columns on write (an
    # explicit top-level value wins) and stripped from the stored blob.
    token_exchange_endpoint: str | None = None
    audience: str | None = None
    subject_token_type: str | None = None
    token_exchange_profile: str | None = None
    allow_all_keys: bool = False
    available_on_public_internet: bool = True
    delegate_auth_to_upstream: bool = False
    oauth_passthrough: bool = False
    dcr_bridge: bool | None = None
    per_server_oauth_discovery: bool = False
    oauth_identity_binding: MCPOAuthIdentityBinding | None = None
    forward_client_meta: bool = False
    is_byok: bool = False
    byok_description: list[str] = Field(default_factory=list)
    byok_api_key_help_url: str | None = None
    source_url: str | None = None
    timeout: float | None = None
    max_concurrent_requests: int | None = None
    rpm: int | None = Field(default=None, ge=0)
    events: MCPServerEventsConfig | None = None

    @model_validator(mode="after")
    def validate_protocol_transport(self) -> "UpdateMCPServerRequest":
        if not {"transport", "mcp_info"}.issubset(self.model_fields_set):
            return self
        validate_mcp_protocol_transport(
            TypeAdapter[MCPUpstreamProtocol](MCPUpstreamProtocol).validate_python(
                (self.mcp_info or {}).get("protocol_version", "auto")
            ),
            self.transport,
        )
        return self

    @model_validator(mode="before")
    @classmethod
    def validate_transport_fields(cls, values):
        _validate_mcp_transport_fields(values)
        return values

    @model_validator(mode="before")
    @classmethod
    def validate_dcr_bridge_auth_type(cls, values):
        """Partial updates omit auth_type; that case is validated against the stored row by the
        update endpoint, which can read the database. This validator covers payloads that carry
        both fields."""
        if not isinstance(values, dict) or not values.get("dcr_bridge"):
            return values
        if "auth_type" not in values:
            return values
        auth_type: Final = values.get("auth_type")
        if auth_type in (MCPAuth.true_passthrough, MCPAuth.oauth_delegate):
            return values
        raise _dcr_bridge_auth_type_error(auth_type)

    @model_validator(mode="before")
    @classmethod
    def validate_per_server_oauth_discovery_auth_type(cls, values: object) -> object:
        _reject_unsupported_per_server_oauth_discovery(values, require_auth_type=False)
        return values


from litellm.models.mcp_server import (  # noqa: E402
    LiteLLM_MCPServerTable as LiteLLM_MCPServerTable,
)


class MakeMCPServersPublicRequest(LiteLLMPydanticObjectBase):
    mcp_server_ids: list[str]


class MCPUserCredentialRequest(LiteLLMPydanticObjectBase):
    credential: str
    save: bool = True


class MCPUserCredentialResponse(LiteLLMPydanticObjectBase):
    server_id: str
    has_credential: bool


class MCPOAuthUserCredentialRequest(LiteLLMPydanticObjectBase):
    """Stores a user's OAuth2 token for an OpenAPI MCP server."""

    access_token: str
    refresh_token: str | None = None
    expires_in: int | None = None  # seconds until expiry
    scopes: list[str] | None = None


class MCPOAuthUserCredentialStatus(LiteLLMPydanticObjectBase):
    """Describes whether the calling user has a stored OAuth credential."""

    server_id: str
    has_credential: bool
    expires_at: str | None = None  # ISO-8601
    is_expired: bool = False
    connected_at: str | None = None  # ISO-8601


class MCPUserCredentialListItem(LiteLLMPydanticObjectBase):
    """One entry in the /user-credentials list."""

    server_id: str
    server_name: str | None = None
    alias: str | None = None
    credential_type: str  # "oauth2" or "byok"
    has_credential: bool
    expires_at: str | None = None  # ISO-8601; None means non-expiring
    connected_at: str | None = None  # ISO-8601


class MCPServerUserCredentialListItem(LiteLLMPydanticObjectBase):
    """One user's stored credential for an MCP server, as an admin sees it. Never carries the secret."""

    user_id: str
    credential_type: Literal["oauth2", "byok"]
    expires_at: str | None = None
    connected_at: str | None = None
    updated_at: str


class MCPUserEnvVarsRequest(LiteLLMPydanticObjectBase):
    """Payload for storing the calling user's per-user env var values."""

    values: dict[str, str]


class MCPUserEnvVarSpec(LiteLLMPydanticObjectBase):
    """Describes one per-user env var slot for the calling user.

    Stored values are write-only: the status only reports whether a value
    ``is_set`` and never echoes the decrypted secret back to the client.
    """

    name: str
    description: str | None = None
    is_set: bool = False


class MCPUserEnvVarsStatus(LiteLLMPydanticObjectBase):
    """Per-user env var status for a single MCP server."""

    server_id: str
    server_name: str | None = None
    alias: str | None = None
    required: list[MCPUserEnvVarSpec] = Field(default_factory=list)
    missing_count: int = 0
    setup_url: str | None = None  # frontend URL where the user can fill these in


class RejectMCPServerRequest(LiteLLMPydanticObjectBase):
    review_notes: str | None = None


class MCPSubmissionsSummary(LiteLLMPydanticObjectBase):
    total: int
    pending_review: int
    active: int
    rejected: int
    items: list["LiteLLM_MCPServerTable"]


######## Skills API Types ########


from litellm.models.skills import (  # noqa: E402  # public re-export
    NewSkillRequest as NewSkillRequest,  # noqa: PLC0414  # public re-export
)


class UpdateSkillRequest(LiteLLMPydanticObjectBase):
    """Request to update an existing skill"""

    skill_id: str
    display_title: str | None = None
    description: str | None = None
    instructions: str | None = None
    file_content: bytes | None = None  # Binary content of skill files (zip)
    file_name: str | None = None  # Original filename
    file_type: str | None = None  # MIME type
    metadata: dict[str, Any] | None = None


from litellm.models.skills import (  # noqa: E402
    LiteLLM_SkillsTable as LiteLLM_SkillsTable,
)


class ListSkillsRequest(LiteLLMPydanticObjectBase):
    """Request to list skills from LiteLLM database"""

    limit: int | None = 20
    offset: int | None = 0


from litellm.types.proxy.management_endpoints.user_requests import (  # noqa: E402  # re-export after the definitions above
    NewUserRequest as NewUserRequest,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.management_endpoints.user_requests import (  # noqa: E402  # re-export after the definitions above
    NewUserRequestTeam as NewUserRequestTeam,  # noqa: PLC0414  # public re-export
)


class NewUserResponse(GenerateKeyResponse):
    max_budget: float | None = None
    rollover_max_budget: float | None = Field(default=None, exclude_if=lambda value: value is None)
    user_email: str | None = None
    user_role: (
        Literal[
            LitellmUserRoles.PROXY_ADMIN,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            LitellmUserRoles.INTERNAL_USER,
            LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        ]
        | None
    ) = None
    teams: list | None = None
    user_alias: str | None = None
    model_max_budget: dict | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


from litellm.types.proxy.management_endpoints.user_requests import (  # noqa: E402  # re-export after the definitions above
    UpdateUserRequest as UpdateUserRequest,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.management_endpoints.user_requests import (  # noqa: E402  # re-export after the definitions above
    UpdateUserRequestNoUserIDorEmail as UpdateUserRequestNoUserIDorEmail,  # noqa: PLC0414  # public re-export
)


class ChangePasswordRequest(LiteLLMPydanticObjectBase):
    current_password: str = Field(repr=False)
    new_password: str = Field(repr=False)


class ChangePasswordResponse(LiteLLMPydanticObjectBase):
    user_id: str
    message: str


class SessionLogoutResponse(LiteLLMPydanticObjectBase):
    message: str


class DeleteUserRequest(LiteLLMPydanticObjectBase):
    user_ids: list[str]  # required


class BudgetNewRequest(LiteLLMPydanticObjectBase):
    budget_id: str | None = Field(default=None, description="The unique budget id.")
    max_budget: float | None = Field(
        default=None,
        description="Requests will fail if this budget (in USD) is exceeded.",
    )
    soft_budget: float | None = Field(
        default=None,
        description="Requests will NOT fail if this is exceeded. Will fire alerting though.",
    )
    max_parallel_requests: int | None = Field(
        default=None, description="Max concurrent requests allowed for this budget id."
    )
    tpm_limit: int | None = Field(default=None, ge=0, description="Max tokens per minute, allowed for this budget id.")
    rpm_limit: int | None = Field(
        default=None, ge=0, description="Max requests per minute, allowed for this budget id."
    )
    tpd_limit: int | None = Field(
        default=None, description="Max tokens per day, charged by batch submissions, allowed for this budget id."
    )
    budget_duration: str | None = Field(
        default=None,
        description="Max duration budget should be set for (e.g. '1hr', '1d', '28d')",
    )
    model_max_budget: GenericBudgetConfigType | None = Field(
        default=None,
        description="Max budget for each model (e.g. {'gpt-4o': {'max_budget': '0.0000001', 'budget_duration': '1d', 'tpm_limit': 1000, 'rpm_limit': 1000}})",
    )
    model_tpm_limit: Mapping[str, NonNegativeInt] | None = Field(
        default=None,
        description="Max tokens per minute per model for this budget id, shared by every key, team and customer on it (e.g. {'gpt-4o': 400000})",
    )
    model_rpm_limit: Mapping[str, NonNegativeInt] | None = Field(
        default=None,
        description="Max requests per minute per model for this budget id, shared by every key, team and customer on it (e.g. {'gpt-4o': 200})",
    )
    budget_reset_at: datetime | None = Field(
        default=None,
        description="Datetime when the budget is reset",
    )


class TeamMemberBudgetWrite(BudgetNewRequest):
    model_config = ConfigDict(frozen=True)

    tpm_limit: int | None = None
    rpm_limit: int | None = None
    rollover_max_budget: BudgetRolloverCap | None = None


class BudgetWriteRequest(BudgetNewRequest):
    model_config = ConfigDict(frozen=True)

    budget_limits: BudgetLimits | None = Field(
        default=None,
        description="Independent budget windows. Omit to preserve, or pass null or an empty list to clear.",
    )


class BudgetRequest(LiteLLMPydanticObjectBase):
    budgets: list[str]


class BudgetDeleteRequest(LiteLLMPydanticObjectBase):
    id: str


class CustomerBase(LiteLLMPydanticObjectBase):
    user_id: str
    alias: str | None = None
    spend: float = 0.0
    allowed_model_region: AllowedModelRegion | None = None
    default_model: str | None = None
    budget_id: str | None = None
    litellm_budget_table: BudgetNewRequest | None = None
    blocked: bool = False


def reject_unknown_customer_fields(request: type[BaseModel], values: object) -> object:
    if not isinstance(values, dict):
        return values
    unknown: Final = tuple(sorted(str(key) for key in values if key not in request.model_fields))  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]  # raw request body
    if not unknown:
        return values
    on_budget: Final = tuple(field for field in unknown if field in BudgetNewRequest.model_fields)
    hint: Final = (
        f" {', '.join(on_budget)}: these live on the customer's budget object, update it with /budget/update."
        if on_budget
        else ""
    )
    raise ValueError(f"Unknown fields: {', '.join(unknown)}.{hint}")


class NewCustomerRequest(BudgetNewRequest):
    """
    Create a new customer, allocate a budget to them
    """

    user_id: str
    alias: str | None = None  # human-friendly alias
    blocked: bool = False  # allow/disallow requests for this end-user
    budget_id: str | None = None  # give either a budget_id or max_budget
    spend: float | None = None
    allowed_model_region: AllowedModelRegion | None = (
        None  # require all user requests to use models in this specific region
    )
    default_model: str | None = None  # if no equivalent model in allowed region - default all requests to this model
    models: list[str] | None = None
    object_permission: LiteLLM_ObjectPermissionBase | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_unknown_fields(cls, values: object) -> object:
        return reject_unknown_customer_fields(cls, values)

    @model_validator(mode="before")
    @classmethod
    def check_user_info(cls, values):
        if isinstance(values, bytes):
            return values
        if values.get("max_budget") is not None and values.get("budget_id") is not None:
            raise ValueError("Set either 'max_budget' or 'budget_id', not both.")

        return values


class UpdateCustomerRequest(LiteLLMPydanticObjectBase):
    """
    Update a Customer, use this to update customer budgets etc

    """

    user_id: str
    alias: str | None = None  # human-friendly alias
    blocked: bool = False  # allow/disallow requests for this end-user
    max_budget: float | None = None
    budget_id: str | None = None  # give either a budget_id or max_budget
    allowed_model_region: AllowedModelRegion | None = (
        None  # require all user requests to use models in this specific region
    )
    default_model: str | None = None  # if no equivalent model in allowed region - default all requests to this model
    models: list[str] | None = None
    object_permission: LiteLLM_ObjectPermissionBase | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_unknown_fields(cls, values: object) -> object:
        return reject_unknown_customer_fields(cls, values)


class DeleteCustomerRequest(LiteLLMPydanticObjectBase):
    """
    Delete multiple Customers
    """

    user_ids: list[str]


from litellm.models.team import Member as Member  # noqa: E402
from litellm.models.team import MemberBase as MemberBase  # noqa: E402


class OrgMember(MemberBase):
    role: Literal[
        LitellmUserRoles.ORG_ADMIN,
        LitellmUserRoles.INTERNAL_USER,
        LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
    ]


from litellm.models.team import TeamBase as TeamBase  # noqa: E402

RouterSettingsDict = Annotated[
    dict[str, object],
    BeforeValidator(validate_router_settings_dict, json_schema_input_type=UpdateRouterConfig),
]


class NewTeamRequest(TeamBase):
    budget_limits: BudgetLimitList | None = None
    tpm_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)
    router_settings: RouterSettingsDict | None = None
    model_aliases: dict | None = None
    model_max_budget: GenericBudgetConfigType | None = Field(
        default=None,
        description=(
            "Max budget per model for every key on the team, overridable per key "
            "(e.g. {'gpt-4o': {'max_budget': 10, 'budget_duration': '1d'}})"
        ),
    )
    tags: list | None = None
    guardrails: list[str] | None = None
    policies: list[str] | None = None
    prompts: list[str] | None = None
    object_permission: LiteLLM_ObjectPermissionBase | None = None
    allowed_passthrough_routes: list | None = None
    denied_passthrough_routes: list[str] | None = None
    disable_global_guardrails: bool | None = None
    require_trace_id: bool | None = None
    secret_manager_settings: dict | None = None
    model_rpm_limit: dict[str, int] | None = None
    rpm_limit_type: Literal["guaranteed_throughput", "best_effort_throughput"] | None = (
        None  # raise an error if 'guaranteed_throughput' is set and we're overallocating rpm
    )
    tpm_limit_type: Literal["guaranteed_throughput", "best_effort_throughput"] | None = (
        None  # raise an error if 'guaranteed_throughput' is set and we're overallocating tpm
    )

    model_tpm_limit: dict[str, int] | None = None
    model_tpm_limit_counts_cached_tokens: Mapping[str, bool] | None = None
    default_estimated_output_tokens: PositiveInt | None = None
    default_estimated_output_tokens_per_model: Mapping[str, PositiveInt] | None = None
    mcp_rpm_limit: dict[str, int] | None = None
    team_member_budget: float | None = None  # allow user to set a budget for all team members
    team_member_rpm_limit: int | None = None  # allow user to set RPM limit for all team members
    team_member_tpm_limit: int | None = None  # allow user to set TPM limit for all team members
    team_member_key_duration: str | None = None  # e.g. "1d", "1w", "1m"
    team_member_budget_duration: str | None = None  # e.g. "30d", "1mo"
    team_member_rollover_max_budget: BudgetRolloverCap | None = None
    team_member_model_max_budget: GenericBudgetConfigType | None = None
    allowed_vector_store_indexes: list[AllowedVectorStoreIndexItem] | None = None
    enforced_batch_output_expires_after: dict | None = None
    enforced_file_expires_after: dict | None = None

    model_config = ConfigDict(protected_namespaces=())

    @field_validator("team_id", mode="before")
    @classmethod
    def treat_blank_team_id_as_unset(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None
        return v


class GlobalEndUsersSpend(LiteLLMPydanticObjectBase):
    api_key: str | None = None
    startTime: datetime | None = None
    endTime: datetime | None = None


class UpdateTeamRequest(LiteLLMPydanticObjectBase):
    """
    UpdateTeamRequest, used by /team/update when you need to update a team

    team_id: str
    team_alias: Optional[str] = None
    organization_id: Optional[str] = None
    metadata: Optional[dict] = None
    tpm_limit: Optional[int] = None
    rpm_limit: Optional[int] = None
    max_budget: Optional[float] = None
    models: Optional[list] = None
    blocked: Optional[bool] = None
    budget_duration: Optional[str] = None
    guardrails: Optional[List[str]] = None
    policies: Optional[List[str]] = None
    """

    team_id: str  # required
    team_alias: str | None = None
    organization_id: str | None = None
    metadata: dict | None = None
    tpm_limit: int | None = Field(default=None, ge=0)
    rpm_limit: int | None = Field(default=None, ge=0)
    tpd_limit: int | None = None
    max_budget: float | None = None
    soft_budget: float | None = None
    models: list | None = None
    blocked: bool | None = None
    budget_duration: str | None = None
    tags: list | None = None
    model_aliases: dict | None = None
    guardrails: list[str] | None = None
    policies: list[str] | None = None
    object_permission: LiteLLM_ObjectPermissionBase | None = None
    disable_global_guardrails: bool | None = None
    require_trace_id: bool | None = None
    team_member_budget: float | None = None
    team_member_budget_duration: str | None = None
    team_member_rollover_max_budget: BudgetRolloverCap | None = None
    team_member_model_max_budget: GenericBudgetConfigType | None = None
    team_member_rpm_limit: int | None = None
    team_member_tpm_limit: int | None = None
    team_member_key_duration: str | None = None
    allowed_passthrough_routes: list | None = None
    denied_passthrough_routes: list[str] | None = None
    secret_manager_settings: dict | None = None
    prompts: list[str] | None = None
    model_rpm_limit: dict[str, int] | None = None
    model_tpm_limit: dict[str, int] | None = None
    model_tpm_limit_counts_cached_tokens: Mapping[str, bool] | None = None
    default_estimated_output_tokens: PositiveInt | None = None
    default_estimated_output_tokens_per_model: Mapping[str, PositiveInt] | None = None
    mcp_rpm_limit: dict[str, int] | None = None
    allowed_vector_store_indexes: list[AllowedVectorStoreIndexItem] | None = None
    enforced_batch_output_expires_after: dict | None = None
    enforced_file_expires_after: dict | None = None
    router_settings: RouterSettingsDict | None = None
    access_group_ids: list[str] | None = None
    budget_limits: BudgetLimitList | None = None
    default_team_member_models: list[str] | None = None  # default allowed_models seeded onto new team members
    model_max_budget: GenericBudgetConfigType | None = Field(
        default=None,
        description=(
            "Max budget per model for every key on the team, overridable per key "
            "(e.g. {'gpt-4o': {'max_budget': 10, 'budget_duration': '1d'}})"
        ),
    )


class PatchTeamRequest(UpdateTeamRequest):
    """
    Body of PATCH /team/{team_id}.

    Identical to UpdateTeamRequest except team_id is optional, because PATCH takes it
    from the path. A team_id in the body is still accepted when it matches the path.
    """

    team_id: str | None = None


class ResetTeamBudgetRequest(LiteLLMPydanticObjectBase):
    """
    internal type used to reset the budget on a team
    used by reset_budget()

    team_id: str
    spend: float
    budget_reset_at: datetime
    """

    team_id: str
    spend: float
    budget_reset_at: datetime
    updated_at: datetime


class DeleteTeamRequest(LiteLLMPydanticObjectBase):
    team_ids: list[str]  # required

    @field_validator("team_ids")
    @classmethod
    def distinct_team_ids(cls, team_ids: Sequence[str]) -> list[str]:
        """One delete per team: a repeated id would otherwise write its tombstone and audit row twice."""
        return list(dict.fromkeys(team_ids))


class BlockTeamRequest(LiteLLMPydanticObjectBase):
    team_id: str  # required


class BlockKeyRequest(LiteLLMPydanticObjectBase):
    key: str  # required


class BlockModelRequest(LiteLLMPydanticObjectBase):
    model_id: str  # required


CALLBACK_VAR_NAMES: Final = frozenset({*StandardCallbackDynamicParams.__annotations__, *OTEL_DESTINATION_VARS})


STORED_CALLBACK_ENTRY: Final = "stored_callback_entry"
"""Validation context key for entries read back from key or team metadata.

A new entry with a null variable is rejected. An entry stored before that check keeps resolving the way it always
has, so a callback that works today is not dropped at request time.
"""


class AddTeamCallback(LiteLLMPydanticObjectBase):
    callback_name: str
    callback_type: Literal["success", "failure", "success_and_failure"] | None = "success_and_failure"
    callback_vars: dict[str, str]

    @model_validator(mode="before")
    @classmethod
    def validate_callback_vars(cls, values, info: ValidationInfo):
        if isinstance(values, bytes):
            return values
        is_stored_entry: Final = bool(info.context and info.context.get(STORED_CALLBACK_ENTRY))
        callback_vars: Final = values.get("callback_vars", {})
        for key, value in callback_vars.items():
            if key not in CALLBACK_VAR_NAMES:
                raise ValueError(f"Invalid callback variable: {key}. Must be one of {set(CALLBACK_VAR_NAMES)}")
            if key in OTEL_DESTINATION_VARS and not isinstance(value, str):
                raise ValueError(f"{key} must be a string, got {type(value).__name__}")
            if key == "arize_project_name" and value is not None and not isinstance(value, str):
                raise ValueError(f"{key} must be a string, got {type(value).__name__}")
            if value is None and not is_stored_entry:
                continue
            callback_vars[key] = str(value)
            validate_no_callback_env_reference(key, callback_vars[key], source="key/team callback metadata")
            if key == "langfuse_environment":
                validate_langfuse_environment_value(callback_vars[key])
            if key == "langfuse_span_scope":
                validate_langfuse_span_scope_value(callback_vars[key])
            if key == "arize_otlp_protocol":
                validate_arize_otlp_protocol_value(callback_vars[key])
            if (destination_validator := OTEL_DESTINATION_VALIDATORS.get(key)) is not None:
                destination_validator(callback_vars[key])
        return values


class TeamCallbackDeleteResponseData(LiteLLMPydanticObjectBase):
    team_id: str
    success_callbacks: tuple[str, ...]
    failure_callbacks: tuple[str, ...]


class TeamCallbackDeleteResponse(LiteLLMPydanticObjectBase):
    status: Literal["success"]
    message: str
    data: TeamCallbackDeleteResponseData


class TeamCallbackMetadata(LiteLLMPydanticObjectBase):
    success_callback: list[str] | None = []
    failure_callback: list[str] | None = []
    callbacks: list[str] | None = []
    # for now - only supported for langfuse
    callback_vars: dict[str, str] | None = {}

    @model_validator(mode="before")
    @classmethod
    def validate_callback_vars(cls, values):
        success_callback: Final = values.get("success_callback", [])
        if success_callback is None:
            values.pop("success_callback", None)
        failure_callback: Final = values.get("failure_callback", [])
        if failure_callback is None:
            values.pop("failure_callback", None)
        callbacks: Final = values.get("callbacks", [])
        if callbacks is None:
            values.pop("callbacks", None)

        callback_vars: Final = values.get("callback_vars", {})
        if callback_vars is None:
            values.pop("callback_vars", None)
        if all(val is None for val in values.values()):
            return {
                "success_callback": [],
                "failure_callback": [],
                "callbacks": [],
                "callback_vars": {},
            }
        valid_keys: Final = set(StandardCallbackDynamicParams.__annotations__.keys())
        if callback_vars is not None:
            for key in callback_vars:
                if key not in valid_keys:
                    raise ValueError(f"Invalid callback variable: {key}. Must be one of {valid_keys}")
        return values


from litellm.models.object_permission import (  # noqa: E402
    LiteLLM_ObjectPermissionTable as LiteLLM_ObjectPermissionTable,
)
from litellm.models.team import (  # noqa: E402
    LiteLLM_DeletedTeamTable as LiteLLM_DeletedTeamTable,
)
from litellm.models.team import LiteLLM_TeamTable as LiteLLM_TeamTable  # noqa: E402
from litellm.models.team import (  # noqa: E402
    LiteLLM_TeamTableCachedObj as LiteLLM_TeamTableCachedObj,
)


class TeamRequest(LiteLLMPydanticObjectBase):
    teams: list[str]


from litellm.models.budget import (  # noqa: E402
    LiteLLM_BudgetTable as LiteLLM_BudgetTable,
)
from litellm.models.budget import (  # noqa: E402
    LiteLLM_BudgetTableFull as LiteLLM_BudgetTableFull,
)
from litellm.models.budget import (  # noqa: E402
    LiteLLM_TeamMemberTable as LiteLLM_TeamMemberTable,
)


class NewOrganizationRequest(LiteLLM_BudgetTable):
    organization_id: str | None = None
    organization_alias: str
    models: list = []
    budget_id: str | None = None
    metadata: OrganizationBudgetMetadata | None = None
    model_rpm_limit: dict[str, int] | None = None
    model_tpm_limit: dict[str, int] | None = None

    #########################################################
    # Object Permission - MCP, Vector Stores etc.
    #########################################################
    object_permission: LiteLLM_ObjectPermissionBase | None = None


class OrganizationRequest(LiteLLMPydanticObjectBase):
    organizations: list[str]


class DeleteOrganizationRequest(LiteLLMPydanticObjectBase):
    organization_ids: list[str]  # required


class TeamDefaultSettings(LiteLLMPydanticObjectBase):
    team_id: str

    model_config = ConfigDict(
        extra="allow"
    )  # allow params not defined here, these fall in litellm.completion(**kwargs)


class DynamoDBArgs(LiteLLMPydanticObjectBase):
    billing_mode: Literal["PROVISIONED_THROUGHPUT", "PAY_PER_REQUEST"]
    read_capacity_units: int | None = None
    write_capacity_units: int | None = None
    ssl_verify: bool | None = None
    region_name: str
    user_table_name: str = "LiteLLM_UserTable"
    key_table_name: str = "LiteLLM_VerificationToken"
    config_table_name: str = "LiteLLM_Config"
    spend_table_name: str = "LiteLLM_SpendLogs"
    aws_role_name: str | None = None
    aws_session_name: str | None = None
    aws_web_identity_token: str | None = None
    aws_provider_id: str | None = None
    aws_policy_arns: list[str] | None = None
    aws_policy: str | None = None
    aws_duration_seconds: int | None = None
    assume_role_aws_role_name: str | None = None
    assume_role_aws_session_name: str | None = None


from litellm.types.passthrough_endpoints.pass_through_endpoints import (  # noqa: E402  # public re-export
    PassThroughGuardrailSettings as PassThroughGuardrailSettings,  # noqa: PLC0414  # public re-export
)

# Type alias for the guardrails dict: guardrail_name -> settings (or None for defaults)
PassThroughGuardrailsConfig = dict[str, PassThroughGuardrailSettings | None]


class PassThroughGenericEndpoint(LiteLLMPydanticObjectBase):
    id: str | None = Field(
        default=None,
        description="Optional unique identifier for the pass-through endpoint. If not provided, endpoints will be identified by path for backwards compatibility.",
    )
    path: str = Field(description="The route to be added to the LiteLLM Proxy Server.")
    target: str = Field(description="The URL to which requests for this path should be forwarded.")
    headers: dict = Field(
        default={},
        description="Key-value pairs of headers to be forwarded with the request. You can set any key value pair here and it will be forwarded to your target endpoint",
    )
    default_query_params: dict = Field(
        default={},
        description="Key-value pairs of default query parameters to be sent with every request to this endpoint. These can be overridden by client-provided query parameters. For example: {'key': 'default_value', 'api_version': '2023-01'}",
    )
    include_subpath: bool = Field(
        default=False,
        description="If True, requests to subpaths of the path will be forwarded to the target endpoint. For example, if the path is /bria and include_subpath is True, requests to /bria/v1/text-to-image/base/2.3 will be forwarded to the target endpoint.",
    )
    cost_per_request: float = Field(
        default=0.0,
        description="The USD cost per request to the target endpoint. This is used to calculate the cost of the request to the target endpoint.",
    )
    timeout: float | None = Field(
        default=None,
        description="Upstream request timeout in seconds for this pass-through endpoint. If unset, uses general_settings.pass_through_request_timeout (default 600).",
    )
    preserve_trace_context: bool = Field(
        default=False,
        description="Forward caller traceparent and tracestate even when forward_headers is disabled, "
        "without injecting LiteLLM trace context on this HTTP endpoint.",
    )
    strip_litellm_params: bool = Field(
        default=True,
        description="Remove top-level request body keys that share a name with a LiteLLM parameter "
        "(litellm.types.utils.all_litellm_params, e.g. metadata, tags, order, id) before forwarding. "
        "Set to False to send the target those keys as the client sent them. "
        "LiteLLM reads them for its own use either way.",
    )
    auth: bool = Field(
        default=True,
        description="Whether authentication is required for the pass-through endpoint. Defaults to True so a pass-through silently created without an explicit value still requires a valid LiteLLM API key — set to False only if the endpoint is meant to be a public forwarder (e.g. an unauthenticated webhook target).",
    )
    guardrails: PassThroughGuardrailsConfig | None = Field(
        default=None,
        description="Guardrails configuration for this passthrough endpoint. Dict keys are guardrail names, values are optional settings for field targeting. When set, all org/team/key level guardrails will also execute. Defaults to None (no guardrails execute).",
    )
    is_from_config: bool = Field(
        default=False,
        description="True if this endpoint is defined in the config file, False if from DB. Config-defined endpoints cannot be edited via the UI.",
    )
    methods: list[str] | None = Field(
        default=None,
        description="List of HTTP methods this endpoint handles (e.g., ['GET', 'POST']). If None or empty, all methods (GET, POST, PUT, DELETE, PATCH) are supported for backward compatibility. This allows the same path to have different targets for different HTTP methods.",
    )
    display_name: str | None = Field(
        default=None,
        description="Human-readable name for this endpoint. The Model Hub lists the endpoint under this name, falling back to the path when unset.",
    )
    show_in_model_hub: bool = Field(
        default=False,
        description="If True, this endpoint is published on the public Model Hub as a row in mode 'passthrough'.",
    )


class PassThroughEndpointResponse(LiteLLMPydanticObjectBase):
    endpoints: list[PassThroughGenericEndpoint]


class ConfigFieldUpdate(LiteLLMPydanticObjectBase):
    field_name: str
    field_value: Any
    config_type: Literal["general_settings"]


class ConfigFieldDelete(LiteLLMPydanticObjectBase):
    config_type: Literal["general_settings"]
    field_name: str


class CallbackDelete(LiteLLMPydanticObjectBase):
    callback_name: str


class FieldDetail(LiteLLMBaseModel):
    field_name: str
    field_type: str
    field_description: str
    field_default_value: Any = None
    stored_in_db: bool | None


class ConfigList(LiteLLMPydanticObjectBase):
    field_name: str
    field_type: str
    field_description: str
    field_value: Any
    stored_in_db: bool | None
    field_default_value: Any
    premium_field: bool = False
    nested_fields: list[FieldDetail] | None = None  # For nested dictionary or Pydantic fields
    field_options: list[str] | None = None  # Allowed values, for field_type == "Select"
    field_tab: str | None = None  # Admin UI sub-tab this field renders under; None groups it with the rest
    source: Literal["config", "db", "env", "default", "unset"] = "unset"
    editable: bool = True


class UserHeaderMapping(LiteLLMPydanticObjectBase):
    """
    Map an incoming HTTP header to a LiteLLM user role.
    """

    header_name: str
    litellm_user_role: Literal[
        LitellmUserRoles.INTERNAL_USER,
        LitellmUserRoles.CUSTOMER,
    ]

    model_config = {
        "extra": "forbid",
    }


def _written_out_affix(affix: str) -> str:
    if affix.startswith("os.environ/"):
        raise ValueError("write each strip_user_id_affixes prefix or suffix out, an os.environ/ reference is not read")
    return affix


UserIdAffixText: TypeAlias = Annotated[str, Field(min_length=1), AfterValidator(_written_out_affix)]


class UserIdPrefixRule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    prefix: UserIdAffixText


class UserIdSuffixRule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    suffix: UserIdAffixText


UserMCPManagementMode = Literal["restricted", "view_all"]


class PluginConfig(LiteLLMPydanticObjectBase):
    """A single external service registered as an embeddable UI plugin."""

    name: str = Field(description="unique plugin identifier (kebab-case)")
    display_name: str | None = Field(None, description="human-readable label shown in the UI view switcher")
    url: str = Field(description="base URL of the plugin service")
    plugin_key: str | None = Field(
        None,
        description="plugin's own credential, injected as Bearer auth only on /plugin-proxy/<name>/* reverse-proxy calls",
    )


class CoordinationRedisNode(LiteLLMPydanticObjectBase):
    """A single startup node of a cluster-mode Redis used for proxy coordination."""

    host: str = Field(description="hostname of the cluster node")
    port: int = Field(description="port of the cluster node")


class CoordinationRedisParams(LiteLLMPydanticObjectBase):
    """
    Connection params for the proxy's coordination Redis (cross-pod tpm/rpm rate
    limits, spend tracking, pod lock manager, shared health checks), configured
    independently of the response-cache backend in `litellm_settings.cache_params`.
    """

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    host: str | None = Field(None, description="Redis hostname")
    port: int | None = Field(None, description="Redis port")
    password: str | None = Field(None, description="Redis password")
    username: str | None = Field(None, description="Redis username")
    url: str | None = Field(None, description="full Redis connection url, e.g. redis://:pass@host:6379")
    ssl: bool | None = Field(None, description="connect over TLS")
    startup_nodes: list[CoordinationRedisNode] | None = Field(
        None, description="cluster-mode startup nodes; when set a cluster client is used"
    )
    sentinel_nodes: list[list[str | int]] | None = Field(
        None, description="sentinel [host, port] pairs; when set a sentinel-managed client is used"
    )
    sentinel_password: str | None = Field(None, description="password for the sentinel nodes")
    service_name: str | None = Field(None, description="sentinel service name")
    aws_iam_auth: bool | str | None = Field(None, description="enable AWS ElastiCache IAM authentication")
    aws_iam_user_name: str | None = Field(None, description="AWS ElastiCache IAM user name")
    aws_iam_cache_name: str | None = Field(None, description="AWS ElastiCache cache name")
    aws_iam_region: str | None = Field(None, description="AWS region for ElastiCache IAM authentication")
    aws_iam_serverless: bool | str | None = Field(
        None, description="the ElastiCache cache is serverless rather than a self-designed cluster"
    )

    def has_connection_target(self) -> bool:
        return any(value is not None for value in (self.host, self.url, self.startup_nodes, self.sentinel_nodes))


class ScheduledJobStaggerSettings(LiteLLMPydanticObjectBase):
    """
    Spreads the proxy's scheduled background jobs across a window instead of firing them
    all on one instant, on every replica, forever.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", protected_namespaces=())

    enabled: bool = Field(default=True, description="apply deterministic phase offsets to scheduled background jobs")
    window_seconds: int = Field(
        default=DEFAULT_STAGGER_WINDOW_SECONDS,
        ge=0,
        description=(
            "width of the window jobs are spread over. An interval job is never offset by "
            "more than one of its own periods, so it is not delayed past the wait it already has"
        ),
    )
    identity: str | None = Field(
        default=None,
        description=(
            "replaces the POD_NAME/HOSTNAME-derived component of the offset hash. Set this "
            "when replicas share a hostname and would otherwise land on the same offset"
        ),
    )
    offsets: Mapping[str, int] = Field(
        default_factory=dict,
        description=(
            "explicit offset in seconds per scheduler job id, overriding the derived value. "
            "0 pins a job to its unshifted schedule"
        ),
    )


SPEND_LOGS_METADATA_ALWAYS_KEPT_FIELDS: Final = frozenset(
    {"status", "cold_storage_object_key", "litellm_previous_response_ids"}
)


def _known_spend_logs_metadata_field(name: str) -> str:
    if name not in SpendLogsMetadata.__annotations__:
        raise ValueError(f"{name!r} is not a LiteLLM_SpendLogs.metadata field")
    return name


SpendLogsMetadataFieldName: TypeAlias = Annotated[str, AfterValidator(_known_spend_logs_metadata_field)]


class SpendLogsMetadataFields(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    include: tuple[SpendLogsMetadataFieldName, ...] | None = None
    exclude: tuple[SpendLogsMetadataFieldName, ...] | None = None

    @model_validator(mode="after")
    def _exactly_one_list(self) -> "SpendLogsMetadataFields":
        if (self.include is None) == (self.exclude is None):
            raise ValueError("set exactly one of 'include' or 'exclude'")
        always_kept_excluded: Final = sorted(SPEND_LOGS_METADATA_ALWAYS_KEPT_FIELDS.intersection(self.exclude or ()))
        if always_kept_excluded:
            raise ValueError(f"{always_kept_excluded} are always kept and cannot be excluded")
        return self

    def keeps(self, name: str) -> bool:
        if name in SPEND_LOGS_METADATA_ALWAYS_KEPT_FIELDS:
            return True
        if self.include is not None:
            return name in self.include
        return name not in (self.exclude or ())


DEFAULT_RESPONSES_WEBSOCKET_SESSION_LIMIT_SECONDS: Final[float] = 3600.0

RequiredCustomerHeaders: TypeAlias = tuple[Annotated[str, Field(pattern=r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")], ...]
REQUIRED_CUSTOMER_HEADERS_SETTING: Final = "required_customer_headers"
REQUIRED_CUSTOMER_HEADERS_ADAPTER: Final = TypeAdapter[RequiredCustomerHeaders](RequiredCustomerHeaders)
CLAUDE_CODE_GATEWAY_SETTING: Final = "claude_code_gateway"
CLI_SSO_DEFAULT_TEAM_ID: Final = "default_team_id"
CLI_SSO_AUTO_ENROLL: Final = "auto_enroll"


class ClaudeCodeGatewaySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    default_team_id: Annotated[str, Field(pattern=r"\S")] | None = None
    auto_enroll: bool = False

    @model_validator(mode="after")
    def _require_team_for_auto_enrollment(self) -> Self:
        if self.auto_enroll and self.default_team_id is None:
            raise ValueError("auto_enroll requires default_team_id")
        return self


class ConfigGeneralSettings(LiteLLMPydanticObjectBase):
    """
    Documents all the fields supported by `general_settings` in config.yaml
    """

    return_raw_model_name: bool = Field(
        False,
        description=(
            "Preserve the upstream response model instead of replacing it with the requested model alias. "
            "Applies to streaming and non-streaming responses. The per-request raw-model opt-out remains supported."
        ),
    )

    team_guardrails_resolve_os_environ: bool = Field(
        False,
        strict=True,
        description="Resolve os.environ/ references in the api_key and api_base of team-submitted guardrails, as config guardrails do. When false, those values stay as submitted.",
    )
    team_guardrails_apply_to_all_teams: bool = Field(
        False,
        strict=True,
        description="Run a team-submitted guardrail on every team's requests. When false, it runs only on requests whose key belongs to the submitting team. A change applies to loaded guardrails at their next sync from the database.",
    )
    ldap_sync: LDAPSyncSettings | None = Field(
        None,
        description="Periodically synchronize LDAP groups to teams and existing users' memberships. Requires Redis.",
    )

    access_group_rules: tuple[AccessGroupRule, ...] | None = None

    @field_validator("access_group_rules", mode="before")
    @classmethod
    def validate_access_group_rules(cls, value: object) -> tuple[AccessGroupRule, ...] | None:
        return _validate_rules(value) if value is not None else None

    use_spend_logs_ledger: bool | None = Field(
        None,
        description="Apply request accounting from stored SpendLogs deliveries for every request. Unset or false, only the Rust gateway and customer usage requests do, and every other request uses the in-memory and Redis spend queues.",
    )
    disable_spend_logs: bool = Field(
        False,
        description="Do not persist request details to SpendLogs. Spend accounting remains enabled.",
    )
    disable_error_logs: bool = Field(
        False,
        description="Do not persist request details for failed requests. Spend accounting remains enabled.",
    )

    meter_webrtc_calls: bool = Field(
        True,
        description="Bill Realtime and GPT-Live WebRTC calls by joining each call from the proxy over a WebSocket to the provider, and answer 503 when the proxy cannot join. Set to false when the proxy cannot open that WebSocket. Calls then start without it and are not billed or counted against budgets.",
    )

    reject_unregistered_guardrails: bool = Field(
        False,
        description="Return 400 for a request whose merged guardrails (request, key, team, project, policy and model level) name a guardrail that is not registered on the proxy, instead of serving it without that guardrail.",
    )
    fail_startup_on_invalid_guardrail: bool = Field(
        False,
        description="Refuse to start the proxy when a guardrail in the config file fails to initialize, for example because its mode or `stream_scope` is not supported or, for a guardrail that checks its API key at startup, the key is missing, instead of logging the error and serving traffic without that guardrail. A guardrail still loads when it reads its API key only on the first request, ignores an unknown setting, or replaces an invalid value of one of its own settings with the default. Guardrails stored in the database are not checked, so a guardrail saved from the Admin UI never stops a restart or a rollback.",
    )

    request_tag_mappings: Sequence[RequestTagMapping] | None = Field(
        None,
        description="Map W3C baggage values to request tags. Exact value/tag rules take precedence over tag_prefix fallbacks.",
    )

    @field_validator("request_tag_mappings")
    @classmethod
    def validate_request_tag_mapping_duplicates(
        cls, rules: Sequence[RequestTagMapping] | None
    ) -> Sequence[RequestTagMapping] | None:
        if rules is not None and len({(rule.key, rule.value) for rule in rules}) != len(rules):
            raise ValueError("Only one mapping is allowed for each baggage key/value, including its any-value fallback")
        return rules

    parse_request_body_like_route: bool = Field(
        True, strict=True, description="Parse request bodies consistently during authorization and routing."
    )
    completion_model: str | None = Field(None, description="proxy level default model for all chat completion calls")
    bill_all_guardrail_entries_on_failure: bool = Field(
        False,
        strict=True,
        description="Include custom guardrail charges added after the proxy cleans request metadata on failed calls",
    )
    max_in_flight_requests_per_worker: int | None = Field(
        None, gt=0, description="maximum concurrent requests handled by each worker"
    )
    max_queued_requests_per_worker: int | None = Field(
        None, ge=0, description="maximum requests waiting for a worker slot"
    )
    admission_queue_timeout_seconds: float = Field(
        1.0, gt=0, description="maximum time a request waits for a worker slot"
    )
    plugins: list[PluginConfig] | None = Field(
        None, description="external services registered as embeddable UI plugins"
    )
    key_management_system: KeyManagementSystem | None = Field(
        None, description="key manager to load keys from / decrypt keys with"
    )
    use_google_kms: bool | None = Field(None, description="decrypt keys with google kms")
    use_azure_key_vault: bool | None = Field(None, description="load keys from azure key vault")
    master_key: str | None = Field(None, description="require a key for all calls to proxy")
    dangerously_permit_weak_or_unset_master_key: bool | None = Field(
        None,
        description="local development only: start even when master_key is unset, empty, or a publicly known default",
    )
    coordination_redis: CoordinationRedisParams | None = Field(
        None,
        description=(
            "standalone Redis for cross-pod coordination (tpm/rpm rate limits, "
            "spend tracking, pod lock manager, shared health checks), configured "
            "independently of the response-cache backend; takes precedence over "
            "borrowing the `cache_params` Redis and over the REDIS_* env fallback"
        ),
    )
    fail_closed_rate_limit_enforcement: bool | None = Field(
        None,
        description=(
            "reject requests with a 503 while the rate limit counters in Redis are unreachable, instead of "
            "enforcing tpm/rpm/max_parallel_requests limits per pod from memory (which admits up to N times "
            "the limit across N pods)"
        ),
    )
    control_plane_url: str | None = Field(
        None,
        description=(
            "Global Control Plane: URL of the control plane whose admin UI manages this instance. "
            "Enables /v3/login and /v3/login/exchange on this instance so that UI can authenticate "
            "against it cross-origin, and restricts the SSO return_to origin to that URL. "
            "No state is shared with the control plane"
        ),
    )
    allow_cli_sso_verification_uri_complete: bool | None = Field(
        None,
        description="opt-in to RFC 8628 verification_uri_complete for the CLI SSO device flow, pre-filling the user_code in the browser. Off by default; intended for same-host clients where the device that starts the flow and the browser run on the same machine",
    )
    include_call_id_in_error_body: bool | None = Field(
        None,
        description="opt-in to copy the x-litellm-call-id response header's value into JSON error bodies, as error.litellm_call_id on the OpenAI-shaped and /v1/messages routes and as a top-level litellm_call_id on pass-through routes, so an error a client prints names the request to look up. Off by default",
    )
    enable_claude_code_gateway: bool | None = Field(
        None,
        description="serve the Claude Code gateway protocol (https://code.claude.com/docs/en/claude-apps-gateway) under /claude_code_gateway: OAuth device-flow sign-in reusing proxy SSO, plus managed settings and OTLP telemetry ingestion. Off by default",
    )
    claude_code_gateway_managed_settings: dict[str, Any] | None = Field(
        None,
        description="Claude Code managed-settings.json served verbatim at the gateway's /claude_code_gateway/managed/settings endpoint. When unset the endpoint returns 404 (no managed policy)",
    )
    database_url: str | None = Field(
        None,
        description="connect to a postgres db - needed for generating temporary keys + tracking spend / key",
    )
    database_connection_pool_limit: int | None = Field(
        10,
        description="default connection pool for prisma client connecting to postgres db",
    )
    database_connection_timeout: float | None = Field(
        60, description="default timeout for a connection to the database"
    )
    database_connect_timeout: float | None = Field(
        None,
        description=(
            "Prisma `connect_timeout` URL param (seconds). Bounds how long the "
            "engine waits to establish a new connection before failing. Defaults "
            "to Prisma's built-in value when unset."
        ),
    )
    database_socket_timeout: float | None = Field(
        None,
        description=(
            "Prisma `socket_timeout` URL param (seconds). When set, an in-flight "
            "operation that has not produced data within this window is aborted. "
            "For capping how long idle pooled connections are kept, see "
            "`database_max_idle_connection_lifetime`."
        ),
    )
    database_max_idle_connection_lifetime: float | None = Field(
        60,
        description=(
            "Prisma `max_idle_connection_lifetime` URL param (seconds). A pooled "
            "connection idle longer than this is closed and replaced instead of "
            "being handed to the next request. Defaults to 60 so connections are "
            "recycled before common infra idle timeouts (AWS NLB / RDS Proxy "
            "~350s, many LBs 60-350s) silently drop them and requests fail with "
            "`Error { kind: Closed }`. A value pinned on the DATABASE_URL or set "
            "via `database_extra_connection_params` takes precedence."
        ),
    )
    database_extra_connection_params: dict[str, Any] | None = Field(
        None,
        description=(
            "Escape hatch: extra key/value pairs appended verbatim to the Prisma "
            "DATABASE_URL / DIRECT_URL query string (e.g. `sslmode`, `pgbouncer`, "
            "`statement_cache_size`). Keys here override any default LiteLLM sets."
        ),
    )
    database_disable_prepared_statements: bool | None = Field(
        None,
        description=(
            "Disable server-side prepared statements by setting Prisma's "
            "`pgbouncer=true` URL param. Use this for pgbouncer transaction-pooling "
            "deployments, or to prevent the 'cached plan must not change result "
            "type' error that pooled connections hit during rolling schema "
            "migrations. An explicit `pgbouncer` in `database_extra_connection_params` "
            "takes precedence."
        ),
    )
    database_type: Literal["dynamo_db"] | None = Field(None, description="to use dynamodb instead of postgres db")
    database_args: DynamoDBArgs | None = Field(
        None,
        description="custom args for instantiating dynamodb client - e.g. billing provision",
    )
    otel: bool | None = Field(
        None,
        description="[BETA] OpenTelemetry support - this might change, use with caution.",
    )
    custom_auth: str | None = Field(
        None,
        description="override user_api_key_auth with your own auth script - https://docs.litellm.ai/docs/proxy/virtual_keys#custom-auth",
    )
    max_parallel_requests: int | None = Field(
        None,
        description="maximum parallel requests for each api key",
    )
    global_max_parallel_requests: int | None = Field(
        None, description="global max parallel requests to allow for a proxy instance."
    )
    user_api_key_cache_max_size: int | None = Field(
        None,
        gt=0,
        description=(
            "max number of entries (virtual keys, teams, users, end users, memberships, ...) each worker keeps in "
            "its in-memory auth cache. Defaults to 200. Raise this if you have more active keys than that or auth "
            "lookups keep hitting the DB"
        ),
    )
    max_request_size_mb: int | None = Field(
        None,
        description="max request size in MB, if a request is larger than this size it will be rejected",
    )
    max_batch_file_size_mb: int | None = Field(
        None,
        description="max batch input file size in MB for /v1/files uploads with purpose=batch, if a file is larger than this size it will be rejected before being forwarded to the provider",
    )
    max_batch_file_records: int | None = Field(
        None,
        gt=0,
        description="max records (non-blank lines) per batch input file for /v1/files uploads with purpose=batch, applied per key. A key's metadata can override it and a team's metadata adds a team cap on top, both set by a proxy admin; the lower of the key's value and the team's value wins. Unset means no limit",
    )
    max_batch_file_uploads_per_day: int | None = Field(
        None,
        gt=0,
        description="max /v1/files uploads with purpose=batch per key (per user for JWT callers) per UTC day. A key's metadata can override it and a team's metadata adds a shared team cap, both set by a proxy admin. Unset means no limit",
    )
    max_file_downloads_per_minute: int | None = Field(
        None,
        gt=0,
        description="max GET /v1/files/{file_id}/content calls per key (per user for JWT callers) per file per minute. A key's metadata can override it and a team's metadata adds a shared team cap, both set by a proxy admin. Unset means no limit",
    )
    max_file_size_mb: int | None = Field(
        None,
        description="max file size in MB for /v1/files uploads, for any purpose, if a file is larger than this size it will be rejected before being forwarded to the provider",
    )
    allowed_file_extensions: tuple[str, ...] | None = Field(
        None,
        description="the only file extensions (e.g. ['.jsonl', '.pdf', '.txt']) accepted on /v1/files uploads, for any purpose, matched case-insensitively against the uploaded filename. Files with any other extension, or none, are rejected. An empty list rejects every upload. Unset means no allowlist is applied",
    )
    blocked_file_extensions: tuple[str, ...] | None = Field(
        None,
        description="file extensions (e.g. ['.exe', '.sh']) rejected on /v1/files uploads, for any purpose, matched case-insensitively against the uploaded filename. Deprecated in favour of allowed_file_extensions; still enforced, after the allowlist, when set",
    )
    max_response_size_mb: int | None = Field(
        None,
        description="max response size in MB, if a response is larger than this size it will be rejected",
    )
    proxy_config_reload_interval_seconds: int = Field(
        30,
        gt=0,
        description="how often (in seconds) each pod reloads config-in-DB objects (models, credentials, guardrails, etc.) when store_model_in_db is enabled; lower values speed up multi-pod convergence at the cost of more DB load. Applied on proxy startup",
    )
    cancel_on_disconnect: bool | None = Field(
        None,
        description="cancel the in-flight upstream LLM request (non-streaming) when the client disconnects, freeing backend capacity (e.g. a vLLM GPU slot); the request is logged as a 499 failure. A streamed chat completion whose client disconnects while the proxy is still waiting for the upstream call is cancelled whatever this setting says",
    )
    infer_model_from_keys: bool | None = Field(
        None,
        description="for `/models` endpoint, infers available model based on environment keys (e.g. OPENAI_API_KEY)",
    )
    background_health_checks: bool | None = Field(None, description="run health checks in background")
    health_check_interval: int = Field(300, description="background health check interval in seconds")
    health_check_concurrency: int | None = Field(
        None,
        description=(
            "limit concurrent health checks per cycle; when unset, health checks run without a concurrency cap"
        ),
    )
    health_check_skip_disabled_background_models: bool = Field(
        False,
        description=(
            "When true, deployments with model_info.disable_background_health_check "
            "are skipped for on-demand GET /health as well as the background health loop."
        ),
    )
    health_check_skip_blocked_background_models: bool = Field(
        False,
        description=(
            "When true, deployments with model_info.blocked set to true are skipped by background health checks. "
            "With background checks enabled, GET /health reads cached results and can return 503 for a skipped "
            "deployment because there is no healthy result. On-demand checks and Test Connection are unaffected."
        ),
    )
    background_health_check_model_groups: tuple[str, ...] | None = Field(
        None,
        description=(
            "Opt-in allowlist of model group names for background health checks and "
            "health-check routing. When set, the background loop probes only deployments "
            "whose model_name is listed, and enable_health_check_routing filters unhealthy "
            "deployments only within the listed groups; every other group, including newly "
            "added deployments, is skipped and keeps its configured routing strategy. "
            "When unset, all deployments participate (opt out per deployment via "
            "model_info.disable_background_health_check)."
        ),
    )
    model_list_healthy_only: bool | None = Field(
        None,
        description=(
            "When true, `/models`, `/v1/models/{id}` and `/model/info` hide models whose backing "
            "deployments are all unhealthy, for every caller, without needing `healthy_only=true` "
            "per request. Requires `background_health_checks: true`, and keeps deployment health "
            "state cached without turning on `enable_health_check_routing`, so routing is "
            "unaffected. With no health state nothing is hidden. Hiding is presentation-only, a "
            "hidden model can still be called."
        ),
    )
    return_wildcard_routes: bool | None = Field(
        None,
        description=(
            "When true, `/v1/models` lists wildcard routes like `openai/*` unless the request passes "
            "`return_wildcard_routes=false`."
        ),
    )
    alerting: list | None = Field(
        None,
        description="List of alerting integrations - e.g. `alerting: ['slack', 'webhook', 'email']`. 'slack' posts Slack-format messages to any Slack-compatible webhook (Slack, Rocket.Chat, Mattermost); 'webhook' posts structured JSON budget alerts to WEBHOOK_URL",
    )
    alert_types: list[ConfigurableAlertType] | None = Field(
        None,
        description="List of alerting types. By default it is all alerts",
    )
    alert_to_webhook_url: dict | None = Field(
        None,
        description="Mapping of alert type to webhook url. e.g. `alert_to_webhook_url: {'budget_alerts': 'https://nothooks.slack.com/services/T00000000/B00000000/XXXXXXXXXXXXXXXXXXXXXXXX'}`",
    )
    alerting_args: dict | None = Field(None, description="Controllable params for slack alerting - e.g. ttl in cache.")
    alerting_threshold: int | None = Field(
        None,
        description="sends alerts if requests hang for 5min+",
    )
    ui_access_mode: Literal["admin_only", "all"] | None = Field("all", description="Control access to the Proxy UI")
    max_failed_login_attempts_per_source: int | None = Field(
        None,
        ge=1,
        description="Failed Admin UI sign-in attempts allowed from one source address, across every username, within `failed_login_window_seconds`. One more blocks that address for `failed_login_block_seconds`. Half this value, rounded down but at least 1, is the allowance for one username from that address; one more blocks that address for that username only, and its further failures stop counting toward the address limit, so a script stuck on one account does not block everyone behind a shared address. The per-address limit is only enforced when `trusted_proxy_ranges` is set: to the proxies in front of LiteLLM, or to an empty list when clients connect directly. Left unset, the peer address may be a shared ingress and only the per-username half runs. IPv6 addresses are grouped by /64. Set under `general_settings` in config.yaml. Defaults to 10",
    )
    max_failed_login_attempts_per_source_overrides: dict[str, int] | None = Field(
        None,
        description="Per-address overrides of `max_failed_login_attempts_per_source`, keyed by IP address or CIDR range, e.g. {'1.2.3.4': 200, '5.6.0.0/24': 500}. The most specific matching range wins (between equivalent keys such as '1.2.3.4' and '1.2.3.4/32', an exemption wins, then the higher limit), and the per-username allowance for that address follows as half the override. A value of 0 exempts the address from both limits. Set under `general_settings` in config.yaml",
    )
    failed_login_window_seconds: int | None = Field(
        None,
        ge=1,
        description="Fixed window in seconds over which failed Admin UI sign-in attempts are counted. The window starts at the first failure and is not extended by later ones. Set under `general_settings` in config.yaml. Defaults to 60",
    )
    failed_login_block_seconds: int | None = Field(
        None,
        ge=1,
        description="How long a blocked source address, or source address and username, stays blocked. Every attempt from a blocked key, right or wrong, is refused with 429 before the password is checked; the block is not extended by refused attempts. Set under `general_settings` in config.yaml. Defaults to 300",
    )
    allowed_routes: list | None = Field(None, description="Proxy API Endpoints you want users to be able to access")
    allowed_client_side_s3_buckets: tuple[str, ...] | None = Field(
        None,
        description="S3 bucket names a client may send as `s3_bucket_name` or `s3_output_bucket_name` in a request body, e.g. on /v1/batches, and the buckets of the s3:// image and file URLs a non-admin key sends. Any other bucket is rejected unless client-side credentials are allowed",
    )
    allowed_client_side_s3_endpoint_urls: tuple[str, ...] | None = Field(
        None,
        description="Exact `s3_endpoint_url` values a client may send in a request body. Any other value is rejected unless client-side credentials are allowed",
    )
    reject_clientside_metadata_tags: bool | None = Field(
        None,
        description="When set to True, rejects requests that contain client-side 'metadata.tags' to prevent users from influencing budgets by sending different tags. Tags can only be inherited from the API key metadata.",
    )
    vector_store_deny_by_default: bool = Field(
        default=False,
        description="When True, a vector store must be explicitly listed in object_permission.vector_stores: a virtual key needs its own grant plus its team's, a keyless team member needs the team's, and a user with neither needs their own. A missing permission record, an empty list, or an unresolved team grants nothing. Dashboard session keys are not yet covered",
    )
    search_tool_deny_by_default: bool = Field(
        default=False,
        description="When True, a search tool must be explicitly listed in object_permission.search_tools: a virtual key needs its own grant plus its team's, a keyless team member needs the team's, and a user with neither needs their own. A missing permission record, an empty list, or an unresolved team grants nothing, and the unregistered search fallback is denied. The master key and dashboard sessions are exempt",
    )
    missing_session_id: Literal["generate", "reject", "omit"] | None = Field(
        None,
        description="What to do with LLM API requests that carry no session id (x-litellm-session-id header, metadata.session_id, etc.). 'generate' stamps one id into litellm_session_id, litellm_trace_id and metadata.session_id so SpendLogs and logging callbacks agree; 'reject' returns 400; 'omit' leaves SpendLogs.session_id null, matching callbacks such as Langfuse that only record a client-established metadata.session_id. Unset keeps the legacy behavior where SpendLogs falls back to the trace id while callbacks get no session id.",
    )
    enable_public_model_hub: bool = Field(
        default=False,
        description="Public model hub for users to see what models they have access to, supported openai params, etc.",
    )
    pass_through_request_timeout: float | None = Field(
        default=None,
        description="Default upstream request timeout in seconds for native and custom pass-through endpoints that use pass_through_request. Defaults to 600 when unset.",
    )
    responses_websocket_session_limit_seconds: float = Field(
        default=DEFAULT_RESPONSES_WEBSOCKET_SESSION_LIMIT_SECONDS,
        ge=60,
        le=7200,
        description="Maximum lifetime in seconds of a Responses API WebSocket session, measured from connection accept and covering the idle wait for the first response.create frame. Defaults to 3600, matching OpenAI's documented 60-minute WebSocket connection limit. Must be between 60 and 7200 seconds.",
    )
    pass_through_endpoints: list[PassThroughGenericEndpoint] | None = Field(
        default=None,
        description="Set-up pass-through endpoints for provider-specific endpoints. Docs - https://docs.litellm.ai/docs/proxy/pass_through",
    )
    enable_openai_websocket_passthrough: bool | None = Field(
        default=None,
        description="Serve the OpenAI pass-through WebSocket route, which relays frames to OpenAI under the proxy's own provider credential without reading them. Off by default.",
    )
    vertex_ai_pass_through_drop_anthropic_betas: tuple[str, ...] | None = Field(
        default=None,
        description="anthropic-beta header values the Vertex AI pass-through routes (/vertex_ai/* and /vertex-ai/*) remove before calling Vertex, for a beta a Vertex Claude model rejects, whether the client sent them as anthropic-beta or x-pass-anthropic-beta. Every other value the client sent is forwarded unchanged, and the header is left out when no value remains. Unset forwards the header as sent.",
    )
    transcribe_media_buckets: list[str] | None = Field(
        default=None,
        description="S3 bucket names that keys other than proxy admins may read media from and write transcripts to through the Amazon Transcribe pass-through. Unset means only proxy admins can start transcription jobs.",
    )
    user_header_name: str | None = Field(
        None,
        description="[DEPRECATED] Use 'user_header_mappings' instead. When set, the header value is treated as the end user id unless overridden by user_header_mappings.",
    )
    user_header_mappings: list[UserHeaderMapping] | None = None
    strip_user_id_affixes: tuple[UserIdPrefixRule | UserIdSuffixRule, ...] | None = Field(
        default=None,
        description=(
            "Ordered prefix or suffix rules that map a caller's user id to its LiteLLM user id, so "
            "[{suffix: _example}] maps a1_example to a1. The first rule that matches strips its text once, matching "
            "is case-sensitive, and an id that is only the affix is kept. It applies to the JWT user id claim, an "
            "internal_user RBAC object id, the OAuth2 introspection and OAuth2 proxy user ids, an internal_user "
            "header in user_header_mappings, an ID-JAG subject and a virtual key's owner, never to an email fallback "
            "or an end-user id. Set it only when every source of those ids is trusted, the users and keys already "
            "stored included, since ids that differ only by an affix then share one user, budget and spend. A mapped "
            "id gets every right of the user it maps to, a proxy admin's included, so list only affixes your "
            "identity provider adds to the same person's id. Only a proxy admin can create a user or key for an id a "
            "rule changes, so such an id also gets no UI login, SSO or invite session of its own, while a dashboard "
            "sign-in behind an identity-aware proxy reads the JWT user id claim and signs in as the mapped user. A "
            "stored key keeps the owner it was created for but acts as the mapped user on every route, so it manages "
            "the mapped user's keys and no longer the ones stored under its own owner. When a rule changes the "
            "caller's id, the spend log metadata keeps the id as sent under user_api_key_original_user_id. A user row "
            "stored under an affixed id is no longer read, so its budget and past spend stay on it, a JWT whose email "
            "or SSO id matches only such a row is refused, a JWT whose "
            "mapped id has no user row is handled like any JWT for an unknown user, and a key whose owner maps to an "
            "id with no user row is still served with its spend charged to that id. A key created for, or a JWT or "
            "assertion sent with, an id SCIM deactivated is still refused, and so is a token exchanged or refreshed "
            "from one, while a key or MCP connection it created as the mapped user keeps working. "
            "Each prefix or suffix is written out, and an os.environ/ reference in one stops the config from loading. "
            "YAML only, and a value stored in the database is ignored."
        ),
    )
    customer_org_alias_header: str | None = Field(
        default=None,
        pattern=r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$",
        description=(
            "Request header for the customer organization alias. Replaces x-litellm-customer-org-alias when set. "
            "Use only with trusted callers or an ingress that sets the header. JWT customer claim mappings take precedence."
        ),
    )
    customer_member_id_header: str | None = Field(
        default=None,
        pattern=r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$",
        description=(
            "Request header for the customer member ID. Replaces x-litellm-customer-member-id when set. "
            "Use only with trusted callers or an ingress that sets the header. JWT customer claim mappings take precedence."
        ),
    )
    supported_db_objects: list[SupportedDBObjectType] | None = Field(
        None,
        description="Fine-grained control over which object types to load from the database when store_model_in_db is True. Available types: 'models', 'mcp', 'guardrails', 'vector_stores', 'pass_through_endpoints', 'prompts', 'model_cost_map', 'tools', 'config_overrides'. If not set, all objects are loaded (default behavior).",
    )
    self_serve_budget_policy: Literal["disabled", "lower_only", "ceiling"] | None = Field(
        None,
        description="Lets a non-admin change max_budget or budget_limits on a key they created and still own via /key/update. 'disabled' (default) requires an admin for any budget change. 'lower_only' lets the owner add or lower limits. 'ceiling' also lets the owner raise or remove limits when they could create that key with the new budget via /key/generate.",
    )
    user_mcp_management_mode: UserMCPManagementMode | None = Field(
        None,
        description="Controls how non-admin users interact with MCP servers in the dashboard. 'restricted' shows only accessible servers, 'view_all' lists every server in read-only mode.",
    )
    store_prompts_in_spend_logs: bool | None = Field(
        None,
        description="If True, stores request messages and responses in spend logs. Default is False.",
    )
    redact_tokens_in_spend_logs: bool = Field(
        False,
        description="Set True to mask token-shaped secrets in stored spend log request and response content. Default is False.",
    )
    spend_logs_prompt_storage: Literal["latest_turn"] | None = Field(
        None,
        description="With store_prompts_in_spend_logs on, 'latest_turn' stores only the current turn of a stateless request (/chat/completions, /v1/messages, and /v1/responses without previous_response_id): the model and the latest user message, with the system prompt, tool definitions and earlier turns dropped. Requests that continue a stored conversation and the response are stored as they are today. Unset stores the full request.",
    )
    claude_code_marketplace_auth_required: bool = Field(
        False,
        description="If True, GET /claude-code/marketplace.json requires a LiteLLM key in the Authorization or x-litellm-api-key header (?key= is not accepted) and answers 401 with WWW-Authenticate: Bearer without one, and GET /public/skill_hub returns an empty list. Default is False, which serves the enabled plugins to anyone.",
    )
    disable_requester_ip_address_logging: bool | None = Field(
        None,
        description="If True, new spend log rows store requester_ip_address as null in the column, the metadata and the stored request. The stored request also drops client-IP forwarding headers such as x-forwarded-for, and IP addresses in its other header values and in stored error messages are masked. Guardrails, metrics and callbacks that read the standard logging payload still receive the IP. Default is False.",
    )
    spend_logs_metadata_fields: SpendLogsMetadataFields | None = Field(
        None,
        description="Which keys of LiteLLM_SpendLogs.metadata are written to the database. Set exactly one of 'include' (write only these keys) or 'exclude' (drop these keys). 'status' and 'cold_storage_object_key' are always written. Daily spend tables, budgets and logging callbacks still see every key. Unset writes every key",
    )
    disable_auto_add_proxy_admin_to_teams: bool | None = Field(
        None,
        description="By default, the user calling /team/new is automatically added to the new team as a team admin. If True, proxy admins are no longer auto-added; members explicitly listed in members_with_roles are unaffected. Default is False.",
    )
    enforce_fallback_model_access: bool | None = Field(
        None,
        description="If True, router fallbacks configured in router_settings are only attempted when the calling key (and its team and project) is allowed to call the fallback model; unauthorized fallback targets are skipped and the primary model's error is returned. Default is True. Set False to disable fallback model access enforcement.",
    )
    disable_fallbacks_on_per_model_rate_limits: bool | None = Field(
        None,
        description=(
            "If true, a request rejected by a key/team/org/project per-model rate limit "
            "(model_rpm_limit / model_tpm_limit) returns 429 instead of retrying on the "
            "configured fallbacks"
        ),
    )
    scheduled_job_stagger: ScheduledJobStaggerSettings | None = Field(
        None,
        description=(
            "Spreads the proxy's scheduled background jobs (spend flushes, budget resets, "
            "config reloads, exports) across a window instead of firing them together on "
            "every replica. On by default; set to tune the window, pin a job, or turn it off."
        ),
    )
    performance_alerts_enabled: bool = Field(
        True,
        description=(
            "Check yesterday's usage for the gateway, models, teams, users and keys against the week before, "
            "and save unusual spend, traffic, response time and failure rate changes as alerts. On by default. "
            "Set false to disable monitoring. Free gateways stop after five saved performance alerts."
        ),
    )
    spend_capture_rate_check: SpendCaptureRateCheckSettings | None = Field(
        None,
        description=(
            "Daily check of the spend LiteLLM captured against the provider's own bill (OpenAI via OPENAI_ADMIN_KEY, Anthropic via ANTHROPIC_ADMIN_KEY). "
            "Publishes litellm_spend_capture_rate per provider and alerts when the ratio over the lookback window "
            "falls under the threshold (default 0.9). Off unless set."
        ),
    )
    key_expiry_alert_days: int | None = Field(
        None,
        ge=1,
        le=KEY_EXPIRY_ALERT_MAX_DAYS,
        description=(
            "Email a key's owner once when the key has this many days or fewer left before it expires. "
            "Applies to every key with an expiry date and an owner email, including existing keys. "
            "A key's metadata.key_expiry_alert_days overrides it. Off unless set."
        ),
    )
    maximum_spend_logs_retention_period: str | None = Field(
        None,
        description="Maximum retention period for spend logs (e.g., '7d' for 7 days). Logs older than this will be deleted.",
    )
    maximum_autorouter_session_retention_period: str | None = Field(
        None,
        description="Maximum retention period for auto-router benchmark session rollup rows (e.g., '365d'). Rows whose last turn is older than this are deleted by the spend log cleanup job, on that job's schedule. Unset means rollup rows are never deleted.",
    )
    maximum_health_check_retention_period: str | None = Field(
        None,
        description=(
            "Maximum retention period for health-check rows (e.g., '30d'). Rows whose checked_at is older than this "
            "are deleted by the spend log cleanup job, on that job's schedule. Unset means rows are never deleted. "
            "Set this well above health_check_interval because /health and the UI read the latest row per model."
        ),
    )
    maximum_daily_tag_spend_retention_period: str | None = Field(
        None,
        description=(
            "Maximum retention period for per-day tag spend aggregate rows (e.g., '90d'). Rows whose day is older "
            "than this are deleted by the spend log cleanup job, on that job's schedule. Unset means rows are never "
            "deleted. Only historical tag usage analytics are affected; tag budgets read the lifetime counter."
        ),
    )
    maximum_spend_logs_size: str | None = Field(
        None,
        description=(
            "Size rule for spend logs (e.g. '180GB'): when LiteLLM_SpendLogs plus LiteLLM_SpendLogToolIndex "
            "(heap, indexes and TOAST, measured with pg_total_relation_size) hold more live data than this, the "
            "cleanup job deletes the oldest spend logs first until they are under "
            "maximum_spend_logs_cleanup_target_size. Independent of maximum_spend_logs_retention_period: a row is "
            "deleted when either rule says so. Unset means no size rule."
        ),
    )
    maximum_spend_logs_cleanup_target_size: str | None = Field(
        None,
        description=(
            "Level a size-triggered cleanup run deletes down to (e.g. '20GB'). Must be below maximum_spend_logs_size. "
            "Unset means the run stops as soon as the tables are back under maximum_spend_logs_size."
        ),
    )
    maximum_spend_logs_size_check_interval: str | None = Field(
        None,
        description=(
            "How often the size rule is checked (e.g. '10m'). Defaults to '1d'. Ignored when "
            "maximum_spend_logs_cleanup_cron is set, which then drives both the age and the size cleanup."
        ),
    )
    use_spend_logs_partitioning: bool | None = Field(
        None,
        description="If True and LiteLLM_SpendLogs has been converted to a range-partitioned table (litellm/scripts/db/partition_spend_logs.sql), retention cleanup drops expired partitions instead of deleting rows, and pre-creates upcoming partitions. Default is False.",
    )
    maximum_spend_logs_cleanup_batch_size: int | None = Field(
        None,
        description="Rows deleted per DELETE statement by the spend log cleanup job. Defaults to 1000.",
    )
    maximum_spend_logs_cleanup_max_batches: int | None = Field(
        None,
        description="Maximum DELETE statements the spend log cleanup job issues per table per run. Defaults to 500.",
    )
    maximum_spend_logs_cleanup_run_budget: str | None = Field(
        None,
        description="Wall-clock budget for one spend log cleanup run (e.g. '5m'), shared across every table it prunes. A run that hits the budget stops and the next run resumes from where it left off. Defaults to '5m'.",
    )
    maximum_spend_logs_cleanup_batch_timeout: str | None = Field(
        None,
        description="Postgres statement_timeout and lock_timeout applied to each spend log cleanup delete batch (e.g. '30s'), so cleanup cannot hold row locks or a connection indefinitely. Defaults to '30s'.",
    )
    mcp_internal_ip_ranges: list[str] | None = Field(
        None,
        description="Custom CIDR ranges that define internal/private networks for MCP access control. When set, only these ranges are treated as internal. Defaults to RFC 1918 private ranges (10.0.0.0/8, 172.16.0.0/12, 192.168.0.0/16, 127.0.0.0/8).",
    )
    mcp_advertised_versions: MCPAdvertisedVersions | None = Field(
        None,
        description="MCP revisions enabled by the gateway. Defaults to all completed legacy revisions. "
        "Modern protocol serving requires explicit opt-in. Apps/Tasks remain disabled.",
    )
    mcp_disabled_capabilities: MCPDisabledCapabilities | None = Field(
        None,
        description="MCP capabilities the gateway stops serving on every route, any of 'prompts' and 'resources'. "
        "A disabled capability is left out of the initialize and server/discover responses, its list operations "
        "return an empty list without contacting any upstream MCP server, and its get/read operations answer "
        "METHOD_NOT_FOUND. Unset means prompts and resources stay advertised.",
    )
    mcp_allowed_clients: list[MCPAllowedClient] | None = Field(
        None,
        description="MCP client applications admitted by the gateway, each an {alias, value} pair where alias is the name shown in the dashboard and logs and value is the identity that must match exactly. When set, every MCP request must carry a client identity equal to one of the values: a JWT caller is identified by the claim named in litellm_jwtauth.mcp_client_id_jwt_field, any other caller by the header named in mcp_client_id_header. A request with no resolvable identity, or an unlisted one, is rejected with 403. Unset means every client is admitted.",
    )
    mcp_events_enabled: bool = Field(
        default=False,
        description="Serve the MCP Events extension (io.modelcontextprotocol/events) on /mcp for 2026-07-28 clients. "
        "Each upstream server also needs events.enabled. Off by default.",
    )
    mcp_events_public_base_url: MCPEventCallbackBase | None = Field(
        None,
        description="Public https base URL of this proxy that upstream MCP servers can reach, used to build the "
        "callback URL for webhook event subscriptions. Webhook delivery is unavailable while unset.",
    )
    mcp_event_max_subscriptions_per_key: int | None = Field(
        None, ge=1, description="Webhook event subscriptions one caller may hold. Defaults to 50."
    )
    mcp_event_max_streams_per_caller: int | None = Field(
        None, ge=1, description="Concurrent events/stream requests one caller may hold on a replica. Defaults to 50."
    )
    mcp_event_max_streams: int | None = Field(
        None, ge=1, description="Concurrent events/stream requests one replica serves. Defaults to 512."
    )
    mcp_event_max_events_per_minute: int | None = Field(
        None, ge=1, description="Events delivered to one caller per minute before events are dropped. Defaults to 600."
    )
    mcp_require_explicit_server_scope: bool = Field(
        default=False,
        description="Require aggregate MCP requests to include x-mcp-servers unless a toolset or gateway OAuth session already scopes the server. Off by default.",
    )
    mcp_remove_single_server_prefix: bool = Field(
        default=False,
        description="When true, single-server MCP gateway endpoints (/mcp/{server} and /{server}/mcp) omit the LiteLLM server prefix from listed tool, prompt, resource, and resource-template names. Aggregate /mcp, x-mcp-servers header-scoped requests, multi-server selections, access-group endpoints, and /mcp/proxy keep prefixes. Off by default.",
    )
    require_key_mcp_access_defined: bool | None = Field(
        None,
        description="When true, a virtual key that grants no MCP servers of its own inherits none from its team, so the team acts as a ceiling rather than a default and the key reaches no MCP servers until it grants some explicitly or through an access group. Keyless subjects admitted through a gateway or the dashboard are unaffected, since team membership is their only access path. Default false: such a key inherits every MCP server its team holds.",
    )
    safeguards_classifier_model: str | None = Field(
        None,
        description="Model from your model list that reviews each tool call for Claude Code's auto mode when the model behind /v1/messages cannot. Takes a chat model, or a decision model such as Jev. A self-hosted decision model behind a provider that also serves chat needs model_info.mode set to decisions. Unset means no review.",
    )
    safeguards_classifier_threshold: float | None = Field(
        None,
        gt=0,
        le=1,
        description="Probability, above 0 and up to 1, from which a decision model set as safeguards_classifier_model flags a tool call. Lower catches more and raises more false alarms. Chat models ignore it. Unset means 0.7.",
    )
    mcp_client_id_header: str | None = Field(
        None,
        description="Request header whose value names the calling MCP client application (for example 'x-mcp-client') for callers that did not authenticate with a JWT, used only while mcp_allowed_clients is set. The client picks this value itself, so it is a policy control rather than a security boundary; prefer litellm_jwtauth.mcp_client_id_jwt_field where callers use JWTs.",
    )
    mcp_trusted_proxy_ranges: list[str] | None = Field(
        None,
        description="CIDR ranges of trusted reverse proxies. When set, X-Forwarded-For and X-Forwarded-* origin headers are only trusted from these IPs.",
    )
    mcp_xff_num_trusted_hops: int | None = Field(
        None,
        ge=1,
        description="Number of trusted reverse proxies/load balancers in front of the gateway that append to X-Forwarded-For. When set (and mcp_trusted_proxy_ranges validates the direct peer), the client IP for MCP access control is read this many entries from the right of the chain instead of the spoofable leftmost value, defeating append-style X-Forwarded-For forgery.",
    )
    mcp_prefer_client_id_metadata_document: bool | None = Field(
        None,
        description="When true, a gateway-managed OAuth2 MCP server whose authorization server advertises Client ID Metadata Document support identifies itself with the gateway's public metadata document URL even when that authorization server also offers dynamic client registration. Requires a public HTTPS PROXY_BASE_URL the authorization server can fetch. Default false: dynamic client registration is used whenever the authorization server offers it, and the metadata document only when it does not.",
    )
    trusted_proxy_ranges: list[str] | None = Field(
        None,
        description="CIDR ranges of trusted reverse proxies allowed to provide identity headers for header-based auth paths such as enable_oauth2_proxy_auth and custom_ui_sso_sign_in_handler, and whose X-Forwarded-For is used to attribute Admin UI sign-in attempts to a source address. Set it to an empty list when clients connect directly, so the peer address is the source. Left unset, or containing an entry that is not an address or CIDR range, the per-source sign-in limit is off.",
    )
    store_model_in_db: bool | None = Field(
        None,
        description="If True, models and config are stored in and loaded from the database. Default is False.",
    )
    customer_budget_response_headers: bool | None = Field(
        None,
        description="If True, responses carry x-litellm-app-customer-org-* and x-litellm-app-customer-member-* headers with the spend, max budget, remaining budget and reset time the calling app holds for the request's customer organization and member, one set per budget window. A key not pinned to one customer organization reads the budget of whichever organization it names.",
    )
    forward_client_headers_to_llm_api: bool | None = Field(
        None,
        description="If True, forwards client headers (e.g. Authorization) to the LLM API. Required for Claude Code with Max subscription.",
    )
    skill_scanner: SkillScannerConfig | None = Field(
        None, description="Opt-in external scanner for manual admin review of skill submissions"
    )
    skill_hub_refresh_tokens: Mapping[str, str] | None = Field(
        None,
        description="Read-only access tokens the scheduled Skills Hub refresh uses, one per Git host, e.g. {'gitlab.example.com': 'os.environ/GITLAB_SKILLS_TOKEN'}. A host on a port other than 443 is written as 'host:port'. A token is sent only to its own host. Can only be set in the YAML config file.",
    )
    mcp_required_fields: list[str] | None = Field(
        None,
        description="List of MCP server fields that must be filled in for a submission to pass standards checks (e.g. ['description', 'source_url', 'alias']).",
    )
    password_policy_min_length: int | None = Field(
        None,
        description=(
            "Minimum length required for a locally-managed user's password. Default is 12; "
            "a value below 8 is floored to 8 rather than weakening the requirement further."
        ),
    )
    password_policy_require_uppercase: bool | None = Field(
        None,
        description="If True (default), a locally-managed user's password must contain an uppercase letter.",
    )
    password_policy_require_lowercase: bool | None = Field(
        None,
        description="If True (default), a locally-managed user's password must contain a lowercase letter.",
    )
    password_policy_require_numbers: bool | None = Field(
        None,
        description="If True (default), a locally-managed user's password must contain a number.",
    )
    password_policy_require_special_characters: bool | None = Field(
        None,
        description="If True (default), a locally-managed user's password must contain a special (non-alphanumeric) character.",
    )
    disable_password_login_when_sso_enabled: bool | None = Field(
        None,
        description=(
            "If True and SSO is configured (MICROSOFT_CLIENT_ID, GOOGLE_CLIENT_ID, "
            "GENERIC_CLIENT_ID, or SAML_IDP_METADATA_URL/XML), disables username/password "
            "login on /login, /v2/login, and /v3/login so SSO is the only way to reach the "
            "Admin UI. An admin locked out of the UI can still administer the proxy over the "
            "API with the master key; unset this setting and restart the proxy to restore "
            "UI username/password login. Default is False."
        ),
    )
    disable_responses_id_security: bool | None = Field(
        None,
        description=(
            "If True, disables ownership enforcement on Responses API ids. "
            "Keys may then retrieve, cancel, delete, and chain from any response id, "
            "including ids belonging to another user or team and ids this proxy never issued. "
            "WARNING: this removes tenant isolation on /v1/responses"
        ),
    )
    allow_unmanaged_response_ids: bool | None = Field(
        None,
        description=(
            "If True, lets keys address Responses API ids that this proxy did not issue "
            "(raw provider ids, or ids issued before response-id encryption was configured). "
            "Such an id carries no owner, so no ownership check can run on it; ids this proxy "
            "did issue keep full ownership enforcement. Off by default, in which case an "
            "unrecognized response id is rejected with 403"
        ),
    )
    disable_env_credential_login: bool | None = Field(
        None,
        description=(
            "If True, disables signing in to the Admin UI with the environment credentials: "
            "UI_USERNAME/UI_PASSWORD, or the master key when UI_PASSWORD is unset (that fallback "
            "means env-credential login is always live by default). Database users with passwords "
            "are unaffected. LOCKOUT RISK: create at least one proxy admin user with a password "
            "before enabling, or nobody can sign in to the UI. A locked-out admin can still "
            "administer the proxy over the API with the master key, and can unset this setting "
            "and restart the proxy to restore env-credential login. Default is False."
        ),
    )
    disable_budget_reservation: bool | None = Field(
        None,
        description=(
            "If True, disables the optimistic per-request budget reservation "
            "introduced in v1.84.0. "
            "WARNING: This weakens hard budget enforcement. Without the reservation, "
            "a burst of concurrent requests from a single key can each pass the "
            "read-time spend check before any of them is charged, allowing a "
            "configured budget to be exceeded under high concurrency. "
            "Budgets are still evaluated on every request at read time, so "
            "an already-exhausted budget is still rejected. "
            "Enable only if your deployment is experiencing phantom "
            "BudgetExceededError responses caused by leaked reservations "
            "(see GitHub issue #27639). "
            "An INFO notice is logged once per worker at config load while this flag "
            "is active as a reminder that hard enforcement is relaxed."
        ),
    )
    apply_user_budget_to_team_keys: bool | None = Field(
        None,
        description=(
            "If True, a user's personal max_budget is enforced on every request they "
            "make, including requests made with a team-scoped key. Defaults to False, "
            "where a team-scoped key is governed only by the team and team-member "
            "budgets and the key owner's personal max_budget does not apply "
            "(see GitHub issue #12905)."
        ),
    )
    enable_change_requests: bool = Field(
        default=False,
        description="Let team members propose changes to their team's agents, for a proxy admin to approve or reject. Admins can also restore an earlier version of an agent. Turn it on only after every server runs a version that has it.",
    )
    agent_access_default_deny: bool = Field(
        False,
        description=(
            "When true, a key with no agent grants on itself or its team can reach no agents instead of all agents. "
            "Proxy admins are exempt."
        ),
    )
    user_url_validation: bool | None = Field(
        None,
        description=(
            "Master switch for the SSRF guard applied to user-supplied URLs "
            "(image_url, file_url, MCP/OpenAPI spec URLs, etc). Defaults to True. "
            "Set to False to disable DNS/IP validation entirely (not recommended)."
        ),
    )
    user_url_allowed_hosts: list[str] | None = Field(
        None,
        description=(
            "SSRF allowlist for user-supplied URLs. Entries are `hostname` or "
            "`hostname:port` (bracketed for IPv6, e.g. `[::1]:8080`). Allowlisted "
            "hosts skip the blocked-network check in validate_url() but still "
            "resolve DNS. Use this to permit legitimate internal targets, e.g. "
            "an internal OpenAPI/MCP server."
        ),
    )
    provider_url_destination_allowed_hosts: list[str] | None = Field(
        None,
        description="Allowlist of hosts a request may redirect a provider call's destination URL to.",
    )


class ConfigYAML(LiteLLMPydanticObjectBase):
    """
    Documents all the fields supported by the config.yaml
    """

    environment_variables: dict | None = Field(
        None,
        description="Object to pass in additional environment variables via POST request",
    )
    model_list: list[ModelParams] | None = Field(
        None,
        description="List of supported models on the server, with model-specific configs",
    )
    litellm_settings: dict | None = Field(
        None,
        description="litellm Module settings. See __init__.py for all, example litellm.drop_params=True, litellm.set_verbose=True, litellm.api_base, litellm.cache",
    )
    general_settings: ConfigGeneralSettings | None = None
    worker_registry: list[WorkerRegistryEntry] | None = Field(
        None,
        description=(
            "Global Control Plane: the independent proxy instances this instance's admin UI manages. "
            "Setting it makes this a control plane, which serves the UI and does not route LLM requests. "
            "Enterprise-only"
        ),
    )
    router_settings: UpdateRouterConfig | None = Field(
        None,
        description="litellm router object settings. See router.py __init__ for all, example router.num_retries=5, router.timeout=5, router.max_retries=5, router.retry_after=5",
    )

    model_config = ConfigDict(protected_namespaces=())


from litellm.models.verification_token import (  # noqa: E402
    LiteLLM_DeletedVerificationToken as LiteLLM_DeletedVerificationToken,
)
from litellm.models.verification_token import (  # noqa: E402
    LiteLLM_VerificationToken as LiteLLM_VerificationToken,
)
from litellm.types.proxy.auth.user_api_key_auth import (  # noqa: E402  # re-export after the definitions above
    LiteLLM_VerificationTokenView as LiteLLM_VerificationTokenView,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.auth.user_api_key_auth import (
    UserAPIKeyAuth as UserAPIKeyAuth,  # noqa: PLC0414  # public re-export
)
from litellm.types.proxy.auth.user_api_key_auth import (
    user_api_key_has_admin_view as user_api_key_has_admin_view,  # noqa: PLC0414  # public re-export
)


class AdminMCPPermissions(LiteLLMPydanticObjectBase):
    model_config = ConfigDict(frozen=True)
    tools: tuple[str, ...]
    action_allowed: bool | None = None


class UserInfoResponse(LiteLLMPydanticObjectBase):
    user_id: str | None
    user_info: dict | BaseModel | None
    keys: list
    teams: list
    admin_mcp_permissions: AdminMCPPermissions | None = None


class UserInfoV2Response(LiteLLMPydanticObjectBase):
    """
    Response model for GET /v2/user/info

    Returns ONLY the user object - no keys, no teams objects.
    This is a lightweight alternative to UserInfoResponse.
    """

    user_id: str
    user_email: str | None = None
    user_alias: str | None = None
    user_role: str | None = None
    spend: float = 0.0
    max_budget: float | None = None
    rollover_max_budget: float | None = Field(default=None, exclude_if=lambda value: value is None)
    rollover_credit: float | None = Field(default=None, exclude_if=lambda value: value is None)
    effective_max_budget: float | None = Field(default=None, exclude_if=lambda value: value is None)
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    max_parallel_requests: int | None = None
    models: list[str] = []
    budget_duration: str | None = None
    budget_reset_at: datetime | None = None
    budget_limits: tuple[BudgetLimitEntry, ...] | None = None
    metadata: dict | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    sso_user_id: str | None = None
    teams: list[str] = []  # Just team IDs, not full team objects
    object_permission: LiteLLM_ObjectPermissionTable | None = None
    model_max_budget: Mapping[str, object] | None = None
    model_max_budget_usage: Mapping[str, Mapping[str, object]] | None = None
    budget_limits_usage: Mapping[str, Mapping[str, object]] | None = None


from litellm.models.config import LiteLLM_Config as LiteLLM_Config  # noqa: E402
from litellm.models.organization_membership import (  # noqa: E402
    LiteLLM_OrganizationMembershipTable as LiteLLM_OrganizationMembershipTable,
)


class LiteLLM_OrganizationTableUpdate(LiteLLM_BudgetTable):
    """Represents user-controllable params for a LiteLLM_OrganizationTable record"""

    organization_id: str | None = None
    organization_alias: str | None = None
    budget_id: str | None = None
    spend: float | None = None
    metadata: OrganizationBudgetMetadata | None = None
    models: list[str] | None = None
    updated_by: str | None = None
    object_permission: LiteLLM_ObjectPermissionBase | None = None
    model_tpm_limit: dict[str, int] | None = None
    model_rpm_limit: dict[str, int] | None = None

    @model_validator(mode="before")
    @classmethod
    def set_model_info(cls, values):
        for field in LiteLLM_ManagementEndpoint_MetadataFields:
            if values.get(field) is not None:
                # add to metadata
                if values.get("metadata") is None:
                    values.update({"metadata": {}})
                values["metadata"][field] = values.get(field)
                values.pop(field)
        return values


class OrganizationUpdateRequestV2(LiteLLMPydanticObjectBase):
    """
    Typed PATCH body for ``/v2/organization/{organization_id}`` (RFC 7396 merge-patch).

    Presence is read from ``model_fields_set``, so a sent field is written and an omitted one is
    left untouched. ``extra="forbid"`` makes an unknown key a 422 rather than a silent no-op, since
    the contract hinges on which keys are present. See the endpoint for the per-field clear tokens.
    """

    model_config = ConfigDict(extra="forbid")

    organization_alias: str | None = None
    models: list[str] | None = None
    metadata: OrganizationBudgetMetadata | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    max_budget: float | None = None
    soft_budget: float | None = None
    max_parallel_requests: int | None = None
    model_max_budget: dict | None = None
    budget_duration: str | None = None
    object_permission: LiteLLM_ObjectPermissionBase | None = None


from litellm.models.organization import (  # noqa: E402
    LiteLLM_OrganizationTable as LiteLLM_OrganizationTable,
)
from litellm.models.user import LiteLLM_UserTable as LiteLLM_UserTable  # noqa: E402


class LiteLLM_OrganizationTableWithMembers(LiteLLM_OrganizationTable):
    """Returned by the /organization/info endpoint and /organization/list endpoint"""

    members: list[LiteLLM_OrganizationMembershipTable] = []
    teams: list[LiteLLM_TeamTable] = []
    litellm_budget_table: LiteLLM_BudgetTableFull | None = None
    created_at: datetime
    updated_at: datetime


class NewOrganizationResponse(LiteLLM_OrganizationTable):
    organization_id: str
    created_at: datetime
    updated_at: datetime


### PROJECT MANAGEMENT TYPES ###


class ProjectBase(LiteLLMPydanticObjectBase):
    """Base fields shared by project create/update requests"""

    project_id: str | None = None
    project_alias: str | None = None
    team_id: str | None = None
    metadata: dict | None = None
    models: list[str] | None = None
    blocked: bool = False


class NewProjectRequest(LiteLLM_BudgetTable):
    """Request model for POST /project/new"""

    project_id: str | None = None
    project_alias: str | None = None
    description: str | None = None
    team_id: str
    budget_id: str | None = None
    metadata: dict | None = None
    tags: list[str] | None = None
    guardrails: list[str] | None = None
    policies: list[str] | None = None
    models: list[str] = []
    model_rpm_limit: dict | None = None
    model_tpm_limit: dict | None = None
    model_itpm_limit: Mapping[str, int] | None = None
    model_otpm_limit: Mapping[str, int] | None = None
    blocked: bool = False
    object_permission: LiteLLM_ObjectPermissionBase | None = None

    @model_validator(mode="before")
    @classmethod
    def set_model_info(cls, values):
        if isinstance(values, bytes):
            return values
        if "tags" in values and values["tags"] is not None:
            if not isinstance(values["tags"], list):
                raise ValueError(f"tags must be a list of strings, got {type(values['tags']).__name__}")
        for field in LiteLLM_ManagementEndpoint_MetadataFields:
            if values.get(field) is not None:
                if values.get("metadata") is None:
                    values.update({"metadata": {}})
                values["metadata"][field] = values.get(field)
                values.pop(field)
        return values


class UpdateProjectRequest(LiteLLM_BudgetTable):
    """Request model for POST /project/update"""

    project_id: str
    project_alias: str | None = None
    description: str | None = None
    team_id: str | None = None
    metadata: dict | None = None
    tags: list[str] | None = None
    guardrails: list[str] | None = None
    policies: list[str] | None = None
    models: list[str] | None = None
    model_rpm_limit: dict | None = None
    model_tpm_limit: dict | None = None
    model_itpm_limit: Mapping[str, int] | None = None
    model_otpm_limit: Mapping[str, int] | None = None
    blocked: bool | None = None
    budget_id: str | None = None
    object_permission: LiteLLM_ObjectPermissionBase | None = None
    _sent_metadata: bool = PrivateAttr(default=True)

    @model_validator(mode="before")
    @classmethod
    def set_model_info(cls, values):
        if isinstance(values, bytes):
            return values
        if "tags" in values and values["tags"] is not None:
            if not isinstance(values["tags"], list):
                raise ValueError(f"tags must be a list of strings, got {type(values['tags']).__name__}")
        for field in LiteLLM_ManagementEndpoint_MetadataFields:
            if values.get(field) is not None:
                if values.get("metadata") is None:
                    values.update({"metadata": {}})
                values["metadata"][field] = values.get(field)
                values.pop(field)
        return values

    @model_validator(mode="wrap")
    @classmethod
    def remember_whether_metadata_was_sent(cls, values: object, handler: ModelWrapValidatorHandler[Self]) -> Self:
        sent_metadata: Final = not isinstance(values, Mapping) or "metadata" in values
        request: Final = handler(values)
        request._sent_metadata = sent_metadata
        return request

    @property
    def sent_metadata(self) -> bool:
        return self._sent_metadata


class DeleteProjectRequest(LiteLLMPydanticObjectBase):
    """Request model for DELETE /project/delete"""

    project_ids: list[str]


from litellm.models.project import (  # noqa: E402
    LiteLLM_ProjectTable as LiteLLM_ProjectTable,
)


class NewProjectResponse(LiteLLM_ProjectTable):
    """Response model for POST /project/new"""

    project_id: str
    created_at: datetime
    updated_at: datetime


class LiteLLM_ProjectTableCachedObj(LiteLLM_ProjectTable):
    """Cached version for auth checks. Mirrors LiteLLM_TeamTableCachedObj pattern."""

    last_refreshed_at: float | None = None


class LiteLLM_UserTableFiltered(LiteLLMBaseModel):  # done to avoid exposing sensitive data
    user_id: str
    user_email: str | None = None
    user_alias: str | None = None


from litellm.models.access_group import (  # noqa: E402
    LiteLLM_AccessGroupTable as LiteLLM_AccessGroupTable,
)
from litellm.models.end_user import (  # noqa: E402
    LiteLLM_EndUserTable as LiteLLM_EndUserTable,
)
from litellm.models.spend_logs import (  # noqa: E402
    LiteLLM_ErrorLogs as LiteLLM_ErrorLogs,
)
from litellm.models.spend_logs import (  # noqa: E402
    LiteLLM_SpendLogs as LiteLLM_SpendLogs,
)
from litellm.models.tag import LiteLLM_TagTable as LiteLLM_TagTable  # noqa: E402
from litellm.types.proxy.management_endpoints.user_requests import (  # noqa: E402  # re-export after the definitions above
    LiteLLM_UserTableWithKeyCount as LiteLLM_UserTableWithKeyCount,  # noqa: PLC0414  # public re-export
)

AUDIT_ACTIONS = Literal["created", "updated", "deleted", "blocked", "unblocked", "rotated", "kill_switch_fired"]


def masked_audit_log_value(value: object) -> object:
    from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker, mask_credentials_in_payload

    def decoded() -> object:
        if not isinstance(value, str):
            return value
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

    return mask_credentials_in_payload(decoded(), SensitiveDataMasker(sensitive_patterns={"key"}))


class LiteLLM_AuditLogs(LiteLLMPydanticObjectBase):
    id: str
    updated_at: datetime
    changed_by: Any | None = None
    changed_by_api_key: str | None = None
    action: AUDIT_ACTIONS
    table_name: LitellmTableNames
    object_id: str
    before_value: Json | None = None
    updated_values: Json | None = None

    @model_validator(mode="before")
    @classmethod
    def cast_changed_by_to_str(cls, values):
        if values.get("changed_by") is not None:
            values["changed_by"] = str(values["changed_by"])
        return values

    @model_validator(mode="after")
    def mask_api_keys(self):
        if self.before_value is not None:
            self.before_value = json.dumps(masked_audit_log_value(self.before_value), default=str)
        if self.updated_values is not None:
            self.updated_values = json.dumps(masked_audit_log_value(self.updated_values), default=str)

        return self


class LiteLLM_SpendLogs_ResponseObject(LiteLLMPydanticObjectBase):
    response: list[LiteLLM_SpendLogs | Any] | None = None


def _none_when_invalid(value: object, handler: ValidatorFunctionWrapHandler) -> object:
    try:
        return handler(value)
    except ValidationError:
        return None


class TokenCountRequest(LiteLLMPydanticObjectBase):
    model: str
    prompt: str | None = None
    messages: list[dict[Any, Any]] | None = None
    """
    Anthropic token counting endpoint uses /messages
    """

    contents: list[dict[Any, Any]] | None = None
    """
    Google /countTokens endpoint expects contents to be a list of dicts with the following structure:
    """

    tools: list[dict] | None = None
    tool_choice: Annotated[JsonValue, WrapValidator(_none_when_invalid)] = None
    drop_params: bool | None = Field(default=None, validation_alias=AliasChoices("drop_params", "best_effort"))
    additional_drop_params: Annotated[JsonValue, WrapValidator(_none_when_invalid)] = None
    system: Any | None = None
    thinking: JsonValue = None
    reasoning_effort: JsonValue = None
    parallel_tool_calls: JsonValue = None
    response_format: JsonValue = None
    web_search_options: JsonValue = None
    instructions: JsonValue = None
    extra_body: JsonValue = None
    system_instruction: JsonValue = Field(
        default=None,
        validation_alias=AliasChoices("systemInstruction", "system_instruction"),
        description="Google systemInstruction, counted with contents",
    )


from litellm.types.integrations.slack_alerting import CallInfo as CallInfo  # noqa: E402, PLC0414  # public re-export
from litellm.types.integrations.slack_alerting import (
    WebhookEvent as WebhookEvent,  # noqa: E402, PLC0414  # public re-export
)


class SpecialModelNames(enum.Enum):
    all_team_models = "all-team-models"
    all_proxy_models = "all-proxy-models"
    no_default_models = "no-default-models"


class SpecialMCPServerNames(enum.Enum):
    no_mcp_servers = "no-mcp-servers"


class SpecialProxyStrings(enum.Enum):
    default_user_id = "default_user_id"  # global proxy admin


from litellm.types.integrations.slack_alerting import (
    InvitationNew as InvitationNew,  # noqa: E402, PLC0414  # public re-export
)


class InvitationUpdate(LiteLLMPydanticObjectBase):
    invitation_id: str
    is_accepted: bool


class InvitationDelete(LiteLLMPydanticObjectBase):
    invitation_id: str


from litellm.types.integrations.slack_alerting import (
    InvitationModel as InvitationModel,  # noqa: E402, PLC0414  # public re-export
)


class InvitationClaim(LiteLLMPydanticObjectBase):
    invitation_link: str
    user_id: str
    password: str


class ConfigFieldInfo(LiteLLMPydanticObjectBase):
    field_name: str
    field_value: object
    source: Literal["config", "db", "env", "default", "unset"] = "unset"
    editable: bool = True


class CallbackOnUI(LiteLLMPydanticObjectBase):
    litellm_callback_name: str
    litellm_callback_params: list | None
    ui_callback_name: str


class AllCallbacks(LiteLLMPydanticObjectBase):
    langfuse: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="langfuse",
        ui_callback_name="Langfuse",
        litellm_callback_params=[
            "LANGFUSE_PUBLIC_KEY",
            "LANGFUSE_SECRET_KEY",
            "LANGFUSE_HOST",
        ],
    )

    otel: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="otel",
        ui_callback_name="OpenTelemetry",
        litellm_callback_params=[
            "OTEL_EXPORTER",
            "OTEL_EXPORTER_OTLP_PROTOCOL",
            "OTEL_ENDPOINT",
            "OTEL_TRACES_ENDPOINT",
            "OTEL_HEADERS",
            "LITELLM_OTEL_EMIT_BACKGROUND_SERVICE_SPANS",
        ],
    )

    s3: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="s3",
        ui_callback_name="s3 Bucket (AWS)",
        litellm_callback_params=[
            "AWS_ACCESS_KEY_ID",
            "AWS_SECRET_ACCESS_KEY",
            "AWS_REGION_NAME",
            "S3_LOG_PROMPTS_ONLY",
            "S3_PARTITION_GRANULARITY",
        ],
    )

    azure_sentinel: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="azure_sentinel",
        ui_callback_name="Azure Sentinel",
        litellm_callback_params=[
            "AZURE_SENTINEL_DCR_IMMUTABLE_ID",
            "AZURE_SENTINEL_ENDPOINT",
            "AZURE_SENTINEL_TENANT_ID",
            "AZURE_SENTINEL_CLIENT_ID",
            "AZURE_SENTINEL_CLIENT_SECRET",
            "AZURE_SENTINEL_STREAM_NAME",
        ],
    )

    openmeter: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="openmeter",
        ui_callback_name="OpenMeter",
        litellm_callback_params=[
            "OPENMETER_API_ENDPOINT",
            "OPENMETER_API_KEY",
        ],
    )

    custom_callback_api: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="custom_callback_api",
        litellm_callback_params=["GENERIC_LOGGER_ENDPOINT", "GENERIC_LOGGER_HEADERS"],
        ui_callback_name="Custom Callback API",
    )

    generic_api: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="generic_api",
        litellm_callback_params=["GENERIC_LOGGER_ENDPOINT", "GENERIC_LOGGER_HEADERS"],
        ui_callback_name="Custom Callback API",
    )

    datadog: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="datadog",
        litellm_callback_params=["DD_API_KEY", "DD_SITE"],
        ui_callback_name="Datadog",
    )

    braintrust: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="braintrust",
        litellm_callback_params=["BRAINTRUST_API_KEY", "BRAINTRUST_API_BASE"],
        ui_callback_name="Braintrust",
    )

    langsmith: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="langsmith",
        litellm_callback_params=[
            "LANGSMITH_API_KEY",
            "LANGSMITH_PROJECT",
            "LANGSMITH_DEFAULT_RUN_NAME",
        ],
        ui_callback_name="Langsmith",
    )

    lago: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="lago",
        litellm_callback_params=[
            "LAGO_API_BASE",
            "LAGO_API_KEY",
            "LAGO_API_EVENT_CODE",
            "LAGO_API_CHARGE_BY",
        ],
        ui_callback_name="Lago Billing",
    )

    traceloop: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="traceloop",
        litellm_callback_params=[
            "TRACELOOP_API_KEY",
        ],
        ui_callback_name="Traceloop",
    )

    galileo: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="galileo",
        litellm_callback_params=[
            "GALILEO_API_KEY",
            "GALILEO_PROJECT_ID",
            "GALILEO_LOG_STREAM_ID",
            "GALILEO_BASE_URL",
            "GALILEO_USERNAME",
            "GALILEO_PASSWORD",
        ],
        ui_callback_name="Galileo",
    )

    newrelic: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="newrelic",
        ui_callback_name="New Relic",
        litellm_callback_params=[
            "NEW_RELIC_AI_MONITORING_RECORD_CONTENT_ENABLED",
        ],
    )

    pointfive: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="pointfive",
        ui_callback_name="PointFive",
        litellm_callback_params=[
            "POINTFIVE_API_KEY",
            "POINTFIVE_API_URL",
        ],
    )

    mixpanel: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="mixpanel",
        ui_callback_name="Mixpanel",
        litellm_callback_params=("MIXPANEL_PROJECT_TOKEN", "MIXPANEL_REGION", "MIXPANEL_ENDPOINT"),
    )

    signoz: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="signoz",
        ui_callback_name="SigNoz",
        litellm_callback_params=("SIGNOZ_INGESTION_ENDPOINT", "SIGNOZ_INGESTION_KEY"),
    )

    zerobus: CallbackOnUI = CallbackOnUI(
        litellm_callback_name="zerobus",
        ui_callback_name="Databricks Zerobus",
        litellm_callback_params=[
            "ZEROBUS_WORKSPACE_URL",
            "ZEROBUS_SERVER_ENDPOINT",
            "ZEROBUS_CLIENT_ID",
            "ZEROBUS_CLIENT_SECRET",
            "ZEROBUS_TABLE_NAME",
        ],
    )


class HTTPExceptionErrorDetail(TypedDict):
    """The `{"error": <message>}` shape most proxy endpoints raise as `HTTPException.detail`."""

    error: ReadOnly[str]


class SpendLogsRouterMetadata(TypedDict):
    """
    Router provenance stamped on spend logs for deployments flagged with
    model_info.internal_router_model, correlating the requested model group
    with the provider deployment that served the call
    """

    requested_model: ReadOnly[str | None]
    selected_model: ReadOnly[str | None]
    selected_provider: ReadOnly[str | None]
    router_correlation_id: ReadOnly[str | None]


class SpendLogsMetadata(TypedDict):
    user_api_key_customer_org_id: ReadOnly[NotRequired[str | None]]
    user_api_key_app_id: ReadOnly[NotRequired[str | None]]
    user_api_key_app_group_id: ReadOnly[NotRequired[str | None]]
    user_api_key_app_alias: ReadOnly[NotRequired[str | None]]
    user_api_key_customer_org_alias: ReadOnly[NotRequired[str | None]]
    user_api_key_customer_team_id: ReadOnly[NotRequired[str | None]]
    user_api_key_customer_team_alias: ReadOnly[NotRequired[str | None]]
    user_api_key_customer_member_id: ReadOnly[NotRequired[str | None]]
    user_api_key_customer_member_alias: ReadOnly[NotRequired[str | None]]
    user_api_key_original_user_id: ReadOnly[NotRequired[str | None]]
    user_api_key_customer_usage: ReadOnly[NotRequired[str | None]]
    actor_agent_id: ReadOnly[NotRequired[str | None]]
    target_agent_id: ReadOnly[NotRequired[str | None]]
    billing_agent_id: ReadOnly[NotRequired[str | None]]
    agent_execution_mode: ReadOnly[NotRequired[str | None]]
    verified_human_user_id: ReadOnly[NotRequired[str | None]]
    agent_actor_chain: ReadOnly[NotRequired[str | None]]
    autorouter_baseline_observation: ReadOnly[str | None]
    """
    Specific metadata k,v pairs logged to spendlogs for easier cost tracking
    """

    additional_usage_values: dict | None  # covers provider-specific usage information - e.g. prompt caching
    user_api_key: str | None
    user_api_key_alias: str | None
    user_api_key_team_id: str | None
    user_api_key_project_id: str | None
    user_api_key_project_alias: str | None
    user_api_key_org_id: str | None
    user_api_key_user_id: str | None
    user_api_key_user_email: ReadOnly[str | None]
    user_api_key_team_alias: str | None
    spend_logs_metadata: dict | None  # special param to log k,v pairs to spendlogs for a call
    requester_ip_address: str | None
    user_agent: ReadOnly[str | None]
    litellm_call_id: str | None
    litellm_previous_response_ids: ReadOnly[NotRequired[Sequence[str] | None]]
    """Spend log request ids of the bridged /v1/responses turns this turn continues, root first."""
    applied_guardrails: list[str] | None
    mcp_tool_call_metadata: StandardLoggingMCPToolCall | None
    vector_store_request_metadata: list[StandardLoggingVectorStoreRequest] | None
    routing_decision: StandardLoggingRoutingDecision | None
    kubernetes_pod_routing: ReadOnly[StandardLoggingKubernetesPodRouting | None]
    internal_call_origin: InternalCallOrigin | None
    billed_retry_attempt: ReadOnly[NotRequired[bool | None]]
    route_call_type: ReadOnly[NotRequired[str | None]]
    upstream_provider: ReadOnly[NotRequired[str | None]]
    litellm_roi_estimator: ReadOnly[NotRequired[bool | None]]
    is_silent_experiment: ReadOnly[NotRequired[bool | None]]
    guardrail_information: list[StandardLoggingGuardrailInformation] | None
    eval_information: Any | None
    status: StandardLoggingPayloadStatus
    proxy_server_request: str | None
    batch_models: list[str] | None
    batch_successful_requests: int | None  # writable-ok: built by assignment like every sibling key in this TypedDict
    batch_failed_requests: int | None  # writable-ok: built by assignment like every sibling key in this TypedDict
    error_information: StandardLoggingPayloadErrorInformation | None
    usage_object: dict | None
    model_map_information: StandardLoggingModelInformation | None
    cold_storage_object_key: str | None  # S3/GCS object key for cold storage retrieval
    litellm_overhead_time_ms: float | None  # LiteLLM overhead time in milliseconds
    attempted_retries: int | None  # Number of retries attempted (0 = first attempt succeeded)
    max_retries: int | None  # Max retries configured for this request
    attempted_fallbacks: ReadOnly[int | None]  # Number of fallbacks attempted (0 = primary model group served)
    original_model_group: ReadOnly[str | None]  # Model group requested before any fallbacks
    cost_breakdown: CostBreakdown | None  # Detailed cost breakdown (input_cost, output_cost, margin, discount, etc.)
    compression_savings: CompressionSavingsMetadata | None
    autorouter_savings: ReadOnly[float | None]
    autorouter_savings_estimate: ReadOnly[Mapping[str, JsonValue] | None]
    litellm_gateway_injected_cache: ReadOnly[str | None]
    router_metadata: ReadOnly[SpendLogsRouterMetadata | None]  # None = deployment not flagged internal_router_model
    azure_spillover: ReadOnly[AzureSpillover | None]  # None = Azure did not report spillover
    used_client_oauth_token: ReadOnly[bool | None]  # None = row written before the flag existed
    claude_subscription_usage: NotRequired[ReadOnly[ClaudeSubscriptionUsage | None]]


class SpendLogsPayload(TypedDict):
    accounting_payload: NotRequired[Mapping[str, object]]  # writable-ok: capture before buffering
    accounting_log_disabled: NotRequired[bool]  # writable-ok: capture logging mode before buffering
    accounting_delivery_id: NotRequired[str]  # writable-ok: assigned once before buffering
    request_id: str
    call_type: str
    api_key: str
    spend: float
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    startTime: datetime | str
    endTime: datetime | str
    completionStartTime: datetime | str | None
    model: str
    model_id: str | None
    model_group: str | None
    mcp_namespaced_tool_name: str | None
    billing_agent_id: ReadOnly[NotRequired[str | None]]
    agent_id: str | None
    api_base: str
    user: str
    metadata: str  # json str
    cache_hit: str
    cache_key: str
    request_tags: str  # json str
    team_id: str | None
    organization_id: str | None
    end_user: str | None
    requester_ip_address: str | None
    custom_llm_provider: str | None
    messages: str | list | dict | None
    response: str | list | dict | None
    proxy_server_request: str | None
    session_id: str | None
    request_duration_ms: int | None
    status: Literal["success", "failure"]
    litellm_call_id: ReadOnly[str | None]


class ManagementEndpointLoggingPayload(LiteLLMPydanticObjectBase):
    route: str
    request_data: dict
    response: dict | None = None
    exception: Any | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None


# Litellm router.py returns "No healthy deployment available" when there are no deployments available
# Should map to 429 errors https://github.com/BerriAI/litellm/issues/2487
_NO_DEPLOYMENT_MESSAGES: Final = ("No healthy deployment available", "No deployments available")
_RATE_LIMIT_ERROR_PREFIX: Final = "litellm.RateLimitError: "


def _is_router_no_deployment_error(detail: str) -> bool:
    return detail.removeprefix(_RATE_LIMIT_ERROR_PREFIX).startswith(_NO_DEPLOYMENT_MESSAGES)


def proxy_exception_status_code(message: str, code: str) -> str:
    fallback_failure: Final = extract_fallback_failure_detail(message)
    if fallback_failure is not None:
        return "429" if _is_router_no_deployment_error(fallback_failure) else code
    if any(no_deployment in message for no_deployment in _NO_DEPLOYMENT_MESSAGES):
        return "429"
    if RouterErrors.no_deployments_with_tag_routing.value in message:
        return "401"
    return code


def openai_error_body_code(carried_code: object, status_code: str) -> str:
    return CONTEXT_LENGTH_EXCEEDED_CODE if carried_code == CONTEXT_LENGTH_EXCEEDED_CODE else status_code


class ProxyException(Exception):
    # NOTE: DO NOT MODIFY THIS
    # This is used to map exactly to OPENAI Exceptions
    def __init__(
        self,
        message: str,
        type: str,
        param: str | None,
        code: int | str | None = None,  # maps to status code
        headers: dict[str, str] | None = None,
        openai_code: str | None = None,  # maps to 'code'  in openai
        provider_specific_fields: dict[str, object] | None = None,
        keep_status: bool = False,
    ):
        self.message = str(message)
        super().__init__(self.message)
        self.type = type
        self.param = param
        self.openai_code = openai_code or code
        # If we look on official python OpenAI lib, the code should be a string:
        # https://github.com/openai/openai-python/blob/195c05a64d39c87b2dfdf1eca2d339597f1fce03/src/openai/types/shared/error_object.py#L11
        # Related LiteLLM issue: https://github.com/BerriAI/litellm/discussions/4834
        self.code = str(code)
        if headers is not None:
            for k, v in headers.items():
                if not isinstance(v, str):
                    headers[k] = str(v)
        self.headers = headers or {}
        self.provider_specific_fields = provider_specific_fields
        self.code = self.code if keep_status else proxy_exception_status_code(self.message, self.code)

    def to_dict(self) -> dict:
        """Converts the ProxyException instance to a dictionary."""
        error_dict: Final[dict[str, str | dict | None]] = {
            "message": self.message,
            "type": self.type,
            "param": self.param,
            "code": openai_error_body_code(self.openai_code, self.code),
        }
        if self.provider_specific_fields:
            error_dict["provider_specific_fields"] = self.provider_specific_fields
        return error_dict


class ModelAccessDeniedProxyException(ProxyException):
    def __init__(
        self,
        message: str,
        internal_message: str,
        type: str,
        param: str | None,
        code: int | str | None,
    ) -> None:
        super().__init__(message=message, type=type, param=param, code=code)
        self.internal_message: Final = internal_message

    def sanitized_internal_message(self) -> str:
        return self.internal_message.replace("\r", "").replace("\n", "")


class AwsErrorTypeProxyException(Exception):
    """A ProxyException answered to an AWS SDK, which reads the error code from the ``x-amzn-errortype`` header and
    the message from a top-level ``message`` field."""

    def __init__(self, error: ProxyException, aws_error_type: str) -> None:
        super().__init__(error.message)
        self.error: Final = error
        self.aws_error_type: Final = aws_error_type


from litellm.types.proxy.common_proxy_errors import (  # noqa: E402  # public re-export
    CommonProxyErrors as CommonProxyErrors,  # noqa: PLC0414  # public re-export
)


class SpendCalculateRequest(LiteLLMPydanticObjectBase):
    model: str | None = None
    messages: list | None = None
    completion_response: dict | None = None


class ProxyErrorTypes(str, enum.Enum):
    budget_exceeded = "budget_exceeded"
    """
    Object was over budget
    """
    no_db_connection = "no_db_connection"
    """
    No database connection
    """

    token_not_found_in_db = "token_not_found_in_db"
    """
    Requested token was not found in the database
    """

    key_model_access_denied = "key_model_access_denied"
    """
    Key does not have access to the model
    """

    team_model_access_denied = "team_model_access_denied"
    """
    Team does not have access to the model
    """

    user_model_access_denied = "user_model_access_denied"
    """
    User does not have access to the model
    """

    customer_model_access_denied = "customer_model_access_denied"
    """
    Customer does not have access to the model
    """

    org_model_access_denied = "org_model_access_denied"
    """
    Organization does not have access to the model
    """

    project_model_access_denied = "project_model_access_denied"
    """
    Project does not have access to the model
    """

    agent_model_access_denied = "agent_model_access_denied"
    """
    The agent behind the key does not have access to the model
    """

    model_cost_map_missing = "model_cost_map_missing"

    expired_key = "expired_key"
    """
    Key has expired
    """

    auth_error = "auth_error"
    """
    General authentication error
    """

    auth_provider_unavailable = "auth_provider_unavailable"
    """
    The identity provider needed to authenticate the request (e.g. its JWKS endpoint) is unreachable
    """

    internal_server_error = "internal_server_error"
    """
    Internal server error
    """

    bad_request_error = "bad_request_error"
    """
    Bad request error
    """

    not_found_error = "not_found_error"
    """
    Not found error
    """

    validation_error = "validation_error"
    """
    Validation error
    """

    cache_ping_error = "cache_ping_error"
    """
    Cache ping error
    """

    team_member_permission_error = "team_member_permission_error"
    """
    Team member permission error
    """

    key_vector_store_access_denied = "key_vector_store_access_denied"
    """
    Key does not have access to the vector store
    """

    team_vector_store_access_denied = "team_vector_store_access_denied"
    """
    Team does not have access to the vector store
    """

    org_vector_store_access_denied = "org_vector_store_access_denied"
    """
    Organization does not have access to the vector store
    """

    project_vector_store_access_denied = "project_vector_store_access_denied"
    """
    Project does not have access to the vector store
    """

    user_vector_store_access_denied = "user_vector_store_access_denied"
    """
    User does not have access to the vector store
    """

    key_search_tool_access_denied = "key_search_tool_access_denied"
    """
    Key does not have access to the search tool
    """

    team_search_tool_access_denied = "team_search_tool_access_denied"
    """
    Team does not have access to the search tool
    """

    user_search_tool_access_denied = "user_search_tool_access_denied"
    """
    User does not have access to the search tool
    """

    team_member_already_in_team = "team_member_already_in_team"
    """
    Team member is already in team
    """

    tool_access_denied = "tool_access_denied"
    """
    Tool is not in the allowed tools list for this key/team
    """

    @classmethod
    def get_model_access_error_type_for_object(
        cls, object_type: Literal["key", "user", "customer", "team", "org", "project", "agent"]
    ) -> "ProxyErrorTypes":
        """
        Get the model access error type for object_type
        """
        if object_type == "key":
            return cls.key_model_access_denied
        elif object_type == "team":
            return cls.team_model_access_denied
        elif object_type == "user":
            return cls.user_model_access_denied
        elif object_type == "customer":
            return cls.customer_model_access_denied
        elif object_type == "org":
            return cls.org_model_access_denied
        elif object_type == "project":
            return cls.project_model_access_denied
        elif object_type == "agent":
            return cls.agent_model_access_denied

    @classmethod
    def get_vector_store_access_error_type_for_object(
        cls, object_type: Literal["key", "team", "org", "project", "user"]
    ) -> "ProxyErrorTypes":
        """
        Get the vector store access error type for object_type
        """
        if object_type == "key":
            return cls.key_vector_store_access_denied
        elif object_type == "team":
            return cls.team_vector_store_access_denied
        elif object_type == "org":
            return cls.org_vector_store_access_denied
        elif object_type == "project":
            return cls.project_vector_store_access_denied
        elif object_type == "user":
            return cls.user_vector_store_access_denied

    @classmethod
    def get_search_tool_access_error_type_for_object(
        cls, object_type: Literal["key", "team", "user"]
    ) -> "ProxyErrorTypes":
        return {
            "key": cls.key_search_tool_access_denied,
            "team": cls.team_search_tool_access_denied,
            "user": cls.user_search_tool_access_denied,
        }[object_type]


DB_CONNECTION_ERROR_TYPES: Final = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.ReadTimeout,
)

# What a NON-IDEMPOTENT write (increment upsert) may retry: only ConnectError
# proves the statements never reached the database. Post-send errors are
# ambiguous; a stalled statement can leave its transaction open on the pooled
# connection, where a retry stacks a second increment set into the same commit.
# Idempotent writes (create_many with skip_duplicates) may retry the full tuple.
DB_RETRY_SAFE_ERROR_TYPES: Final = (httpx.ConnectError,)


class SSOUserDefinedValues(TypedDict):
    models: list[str]
    user_id: str
    user_email: str | None
    user_role: str | None
    max_budget: float | None
    budget_duration: str | None


from litellm.types.integrations.slack_alerting import (
    VirtualKeyEvent as VirtualKeyEvent,  # noqa: E402, PLC0414  # public re-export
)


class CreatePassThroughEndpoint(LiteLLMPydanticObjectBase):
    path: str
    target: str
    headers: dict


from litellm.models.team_membership import (  # noqa: E402
    LiteLLM_TeamMembership as LiteLLM_TeamMembership,
)

#### Organization / Team Member Requests ####


class MemberAddRequest(LiteLLMPydanticObjectBase):
    member: list[Member] | Member = Field(
        description="Member object or list of member objects to add. Each member must include either user_id or user_email, and a role"
    )

    def __init__(self, **data: object):
        member_data: Final = data.get("member")
        if isinstance(member_data, list):
            # If member is a list of dictionaries, convert each dictionary to a Member object
            members: Final = [Member(**item) if isinstance(item, dict) else item for item in member_data]
            # Replace member_data with the list of Member objects
            data["member"] = members
        elif isinstance(member_data, dict):
            # If member is a dictionary, convert it to a single Member object
            member: Final = Member(**member_data)
            # Replace member_data with the single Member object
            data["member"] = member
        # Call the superclass __init__ method to initialize the object
        super().__init__(**data)


class OrgMemberAddRequest(LiteLLMPydanticObjectBase):
    member: list[OrgMember] | OrgMember

    def __init__(self, **data: object):
        member_data: Final = data.get("member")
        if isinstance(member_data, list):
            # If member is a list of dictionaries, convert each dictionary to a Member object
            if all(isinstance(item, dict) for item in member_data):
                members = [OrgMember(**item) for item in member_data]
            else:
                members = [item for item in member_data]
            # Replace member_data with the list of Member objects
            data["member"] = members
        elif isinstance(member_data, dict):
            # If member is a dictionary, convert it to a single Member object
            member: Final = OrgMember(**member_data)
            # Replace member_data with the single Member object
            data["member"] = member
        # Call the superclass __init__ method to initialize the object
        super().__init__(**data)


class TeamAddMemberResponse(LiteLLM_TeamTable):
    updated_users: list[LiteLLM_UserTable]
    updated_team_memberships: list[LiteLLM_TeamMembership]


class OrganizationAddMemberResponse(LiteLLMPydanticObjectBase):
    organization_id: str
    updated_users: list[LiteLLM_UserTable]
    updated_organization_memberships: list[LiteLLM_OrganizationMembershipTable]


from litellm.types.proxy.management_endpoints.team_endpoints import (  # noqa: E402  # re-export after the definitions above
    MemberDeleteRequest as MemberDeleteRequest,  # noqa: PLC0414  # public re-export
)


class MemberUpdateResponse(LiteLLMPydanticObjectBase):
    user_id: str
    user_email: str | None = None


# Team Member Requests
class TeamMemberAddRequest(MemberAddRequest):
    """
    Request body for adding members to a team.

    Example:
    ```json
    {
        "team_id": "45e3e396-ee08-4a61-a88e-16b3ce7e0849",
        "member": {
            "role": "user",
            "user_id": "user123"
        },
        "max_budget_in_team": 100.0
    }
    ```
    """

    team_id: str = Field(description="The ID of the team to add the member to")
    max_budget_in_team: float | None = Field(
        default=None,
        description="Maximum budget allocated to this user within the team. If not set, user has unlimited budget within team limits",
    )
    budget_duration: str | None = Field(
        default=None,
        description="Duration after which this team member's budget resets (e.g. '1h', '24h', '7d', '30d'). If not set, the budget never resets.",
    )
    allowed_models: list[str] | None = Field(
        default=None,
        description="List of models this team member can access. If not set, inherits the team's default_team_member_models or all team models.",
    )


class TeamMemberDeleteRequest(MemberDeleteRequest):
    team_id: str


class TeamMemberUpdateRequest(TeamMemberDeleteRequest):
    max_budget_in_team: float | None = None
    role: Literal["admin", "user"] | None = None
    tpm_limit: int | None = Field(default=None, description="Tokens per minute limit for this team member")
    rpm_limit: int | None = Field(default=None, description="Requests per minute limit for this team member")
    budget_duration: str | None = Field(
        default=None,
        description="Duration after which this team member's budget resets (e.g. '1h', '24h', '7d', '30d'). If not set, the budget never resets.",
    )
    allowed_models: list[str] | None = Field(
        default=None,
        description="List of models this team member can access. Pass an empty list to remove per-member model restrictions.",
    )
    temp_budget_increase: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Temporary additive budget increase for this team member, active until temp_budget_expiry",
    )
    temp_budget_expiry: datetime | None = Field(
        default=None,
        description="UTC expiry for temp_budget_increase",
    )
    model_max_budget: GenericBudgetConfigType | None = Field(
        default=None,
        description=(
            "Per-model spend caps for this team member, each with its own budget_duration. "
            "Overrides the team's default per-model member budget. Pass an empty dict to fall back to the team default."
        ),
    )

    @model_validator(mode="after")
    def validate_temp_budget(self) -> "TeamMemberUpdateRequest":
        if self.temp_budget_increase is not None or self.temp_budget_expiry is not None:
            if self.temp_budget_increase is None or self.temp_budget_expiry is None:
                raise ValueError("temp_budget_increase and temp_budget_expiry must be set together")
        return self


class TeamMemberUpdateResponse(MemberUpdateResponse):
    team_id: str
    max_budget_in_team: float | None = None
    tpm_limit: int | None = None
    rpm_limit: int | None = None
    budget_duration: str | None = None
    allowed_models: list[str] | None = None
    temp_budget_increase: float | None = None
    temp_budget_expiry: datetime | None = None
    model_max_budget: GenericBudgetConfigType | None = None


class TeamModelAddRequest(LiteLLMBaseModel):
    """Request to add models to a team"""

    team_id: str
    models: list[str]


class TeamModelDeleteRequest(LiteLLMBaseModel):
    """Request to delete models from a team"""

    team_id: str
    models: list[str]


# Organization Member Requests
class OrganizationMemberAddRequest(OrgMemberAddRequest):
    organization_id: str
    max_budget_in_organization: float | None = None  # Users max budget within the organization


class OrganizationMemberDeleteRequest(MemberDeleteRequest):
    organization_id: str


ROLES_WITHIN_ORG: Final = [
    LitellmUserRoles.ORG_ADMIN,
    LitellmUserRoles.INTERNAL_USER,
    LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
]


class OrganizationMemberUpdateRequest(OrganizationMemberDeleteRequest):
    max_budget_in_organization: float | None = None
    role: LitellmUserRoles | None = None

    @field_validator("role")
    def validate_role(cls, value: LitellmUserRoles | None) -> LitellmUserRoles | None:
        if value is not None and value not in ROLES_WITHIN_ORG:
            raise ValueError(f"Invalid role. Must be one of: {[role.value for role in ROLES_WITHIN_ORG]}")
        return value


class OrganizationMemberUpdateResponse(MemberUpdateResponse):
    organization_id: str
    max_budget_in_organization: float


##########################################


class TeamAccessGroupModelGrant(LiteLLMPydanticObjectBase):
    access_group_id: str
    access_group_name: str
    models: tuple[str, ...]
    mcp_server_ids: tuple[str, ...] = ()
    agent_ids: tuple[str, ...] = ()
    skill_names: tuple[str, ...] = ()
    vector_store_ids: tuple[str, ...] = ()


class TeamInfoMember(Member):
    user_alias: str | None = None


class TeamEditUnrestricted(LiteLLMBaseModel):
    kind: Literal["unrestricted"] = "unrestricted"


class TeamEditAsTeamAdmin(LiteLLMBaseModel):
    kind: Literal["team_admin"] = "team_admin"
    editable_fields: tuple[str, ...]
    may_raise_max_budget: bool = False
    proxy_controlled_metadata_keys: tuple[str, ...] = ()


class TeamEditAsTeamAdminDisabled(LiteLLMBaseModel):
    kind: Literal["team_admin_disabled"] = "team_admin_disabled"


class TeamEditNone(LiteLLMBaseModel):
    kind: Literal["none"] = "none"


TeamEditAccess = Annotated[
    TeamEditUnrestricted | TeamEditAsTeamAdmin | TeamEditAsTeamAdminDisabled | TeamEditNone,
    Field(discriminator="kind"),
]


class TeamInfoResponseObjectTeamTable(LiteLLM_TeamTable):
    members_with_roles: tuple[TeamInfoMember, ...] = ()
    team_member_budget_table: LiteLLM_BudgetTableFull | None = None
    # Resources inherited from access groups (separate from direct assignments)
    access_group_models: list[str] | None = None
    access_group_mcp_server_ids: list[str] | None = None
    access_group_agent_ids: list[str] | None = None
    access_group_skill_names: tuple[str, ...] | None = None
    access_group_vector_store_ids: tuple[str, ...] | None = None
    # Listed group ids with no row; skill grants are suspended while this is non-empty.
    unresolved_access_group_ids: tuple[str, ...] | None = None
    access_group_details: tuple[TeamAccessGroupModelGrant, ...] | None = None
    # Parent org's model ceiling, reported only to callers who can manage the team.
    # None = no org or not a manager; [] or ["all-proxy-models"] = no ceiling.
    organization_models: list[str] | None = None
    model_max_budget_usage: Mapping[str, Mapping[str, object]] | None = None
    budget_limits_usage: Mapping[str, Mapping[str, object]] | None = None
    caller_edit_access: TeamEditAccess = Field(default_factory=TeamEditNone)


TeamMemberBudgetSource: TypeAlias = Literal["team_default", "custom", "none"]


class TeamInfoMembership(LiteLLM_TeamMembership):
    budget_source: TeamMemberBudgetSource
    effective_max_budget: float | None = Field(default=None, exclude_if=lambda value: value is None)


class TeamInfoResponseObject(TypedDict):
    team_id: str
    team_info: TeamInfoResponseObjectTeamTable
    keys: list
    team_memberships: ReadOnly[tuple[TeamInfoMembership, ...]]


class TeamMemberResetBudgetResponse(LiteLLMBaseModel):
    team_id: str
    user_id: str
    budget_id: str | None
    previous_budget_id: str | None
    budget_source: TeamMemberBudgetSource


class TeamListResponseObject(LiteLLM_TeamTable):
    team_memberships: list[LiteLLM_TeamMembership]
    keys: list  # list of keys that belong to the team


class KeyListResponseObject(TypedDict, total=False):
    keys: list[str | UserAPIKeyAuth | LiteLLM_DeletedVerificationToken]
    total_count: int | None
    current_page: int | None
    total_pages: int | None


class CurrentItemRateLimit(TypedDict):
    current_requests: int
    current_tpm: int
    current_rpm: int


class LoggingCallbackStatus(TypedDict, total=False):
    callbacks: list[str]
    status: Literal["healthy", "unhealthy"]
    details: str | None


class KeyHealthResponse(TypedDict, total=False):
    key: Literal["healthy", "unhealthy"]
    logging_callbacks: LoggingCallbackStatus | None


class CreateJWTKeyMappingRequest(LiteLLMPydanticObjectBase):
    jwt_claim_name: str
    jwt_claim_value: str
    key: str | None = None
    token: str | None = None
    jwt_issuer: str | None = None
    description: str | None = None


class UpdateJWTKeyMappingRequest(LiteLLMPydanticObjectBase):
    id: str
    key: str | None = None
    token: str | None = None
    jwt_issuer: str | None = None
    description: str | None = None
    is_active: bool | None = None


class DeleteJWTKeyMappingRequest(LiteLLMPydanticObjectBase):
    id: str


class JWTKeyMappingResponse(LiteLLMPydanticObjectBase):
    id: str
    jwt_issuer: str | None = None
    jwt_claim_name: str
    jwt_claim_value: str
    description: str | None = None
    is_active: bool
    created_at: datetime
    updated_at: datetime
    created_by: str | None = None
    updated_by: str | None = None


class LitellmDataForBackendLLMCall(TypedDict, total=False):
    headers: dict
    organization: str
    timeout: float | None
    stream_timeout: float | None
    user: str | None
    num_retries: int | None
    # True when the effective timeout came from a caller-controlled source (the
    # `x-litellm-timeout`/`x-litellm-stream-timeout` headers, or a `timeout`/`request_timeout`/
    # `stream_timeout` field in the request body) rather than deployment config, so a
    # deliberately tiny value isn't treated as a deployment health signal (see
    # router_rust.surface.health.RustHealthCallbacks.blocked_failure_exempt).
    client_side_timeout: bool
    # True when the request body supplied the separate first-output deadline.
    client_side_stream_ttft_timeout: bool  # writable-ok: proxy setup assembles this trusted marker in place
    keepalive_seconds: float | None


class LitellmMetadataFromRequestHeaders(TypedDict, total=False):
    """
    Headers a user can pass that will get added to litellm metadata for the request
    """

    spend_logs_metadata: ReadOnly[object]
    agent_id: str | None
    trace_id: str | None
    session_id: str | None


class JWTKeyItem(TypedDict, total=False):
    kid: str


JWKKeyValue = list[JWTKeyItem] | JWTKeyItem


class JWKUrlResponse(TypedDict, total=False):
    keys: JWKKeyValue


class UserManagementEndpointParamDocStringEnums(str, enum.Enum):
    user_id_doc_str = "Optional[str] - Specify a user id. If not set, a unique id will be generated."
    user_alias_doc_str = "Optional[str] - A descriptive name for you to know who this user id refers to."
    teams_doc_str = "Optional[list] - specify a list of team id's a user belongs to."
    user_email_doc_str = "Optional[str] - Specify a user email."
    send_invite_email_doc_str = "Optional[bool] - Specify if an invite email should be sent."
    user_role_doc_str = """Optional[str] - Specify a user role - "proxy_admin", "proxy_admin_viewer", "internal_user", "internal_user_viewer", "team", "customer". Info about each role here: `https://github.com/BerriAI/litellm/litellm/proxy/_types.py#L20`"""
    max_budget_doc_str = """Optional[float] - Specify max budget for a given user."""
    budget_duration_doc_str = """Optional[str] - Budget is reset at the end of specified duration. If not set, budget is never reset. You can set duration as seconds ("30s"), minutes ("30m"), hours ("30h"), days ("30d"), months ("1mo")."""
    models_doc_str = (
        """Optional[list] - Model_name's a user is allowed to call. (if empty, key is allowed to call all models)"""
    )
    tpm_limit_doc_str = """Optional[int] - Specify tpm limit for a given user (Tokens per minute)"""
    rpm_limit_doc_str = """Optional[int] - Specify rpm limit for a given user (Requests per minute)"""
    auto_create_key_doc_str = """bool - Default=True. Flag used for returning a key as part of the /user/new response"""
    aliases_doc_str = """Optional[dict] - Model aliases for the user - [Docs](https://litellm.vercel.app/docs/proxy/virtual_keys#model-aliases)"""
    config_doc_str = """Optional[dict] - [DEPRECATED PARAM] User-specific config."""
    allowed_cache_controls_doc_str = """Optional[list] - List of allowed cache control values. Example - ["no-cache", "no-store"]. See all values - https://docs.litellm.ai/docs/proxy/caching#turn-on--off-caching-per-request-"""
    blocked_doc_str = """Optional[bool] - [Not Implemented Yet] Whether the user is blocked."""
    guardrails_doc_str = """Optional[List[str]] - [Not Implemented Yet] List of active guardrails for the user"""
    permissions_doc_str = (
        """Optional[dict] - [Not Implemented Yet] User-specific permissions, eg. turning off pii masking."""
    )
    metadata_doc_str = """Optional[dict] - Metadata for user, store information for user. Example metadata = {"team": "core-infra", "app": "app2", "email": "bob@example.com" }"""
    max_parallel_requests_doc_str = """Optional[int] - Rate limit a user based on the number of parallel requests. Raises 429 error, if user's parallel requests > x."""
    model_max_budget_doc_str = """Optional[dict] - Model-specific max budget for user. [Docs](https://docs.litellm.ai/docs/proxy/users#add-model-specific-budgets-to-keys)"""
    model_rpm_limit_doc_str = """Optional[float] - Model-specific rpm limit for user. [Docs](https://docs.litellm.ai/docs/proxy/users#add-model-specific-limits-to-keys)"""
    model_tpm_limit_doc_str = """Optional[float] - Model-specific tpm limit for user. [Docs](https://docs.litellm.ai/docs/proxy/users#add-model-specific-limits-to-keys)"""
    spend_doc_str = (
        """Optional[float] - Amount spent by user. Default is 0. Will be updated by proxy whenever user is used."""
    )
    team_id_doc_str = """Optional[str] - [DEPRECATED PARAM] The team id of the user. Default is None."""
    duration_doc_str = """Optional[str] - Duration for the key auto-created on `/user/new`. Default is None."""


PassThroughEndpointLoggingResultValues = (
    ModelResponse
    | TextCompletionResponse
    | ImageResponse
    | EmbeddingResponse
    | VideoObject
    | StandardPassThroughResponseObject
    | ResponsesAPIResponse
    | TranscriptionResponse
    | OpenAIDecisionResponse
)


class PassThroughEndpointLoggingTypedDict(TypedDict):
    result: PassThroughEndpointLoggingResultValues | None
    kwargs: dict


LiteLLM_ManagementEndpoint_MetadataFields: Final = [
    "model_rpm_limit",
    "model_tpm_limit",
    "model_tpm_limit_counts_cached_tokens",
    "model_itpm_limit",
    "model_otpm_limit",
    "default_estimated_output_tokens",
    "default_estimated_output_tokens_per_model",
    "mcp_rpm_limit",
    "tag_rpm_limit",
    "rpm_limit_type",
    "tpm_limit_type",
    "enforced_params",
    "temp_budget_increase",
    "temp_budget_expiry",
    "allowed_vector_store_indexes",
    "enforced_batch_output_expires_after",
    "enforced_file_expires_after",
    "throttle_on_budget_exceeded",
    "enable_prompt_caching",
    "end_user_budget_id",
    "require_trace_id",
]

LiteLLM_ManagementEndpoint_MetadataFields_Premium: Final = [
    "disable_global_guardrails",
    "guardrails",
    "policies",
    "tags",
    "team_member_key_duration",
    "prompts",
    "logging",
    "secret_manager_settings",
    "allowed_passthrough_routes",
    "denied_passthrough_routes",
]

# Metadata keys that are immutable once set: preserved when an update omits them,
# and rejected (400) when an update tries to change them.
LiteLLM_Reserved_Metadata_Fields: Final = [
    "service_account_id",
]


class ProviderBudgetResponseObject(LiteLLMPydanticObjectBase):
    """
    Configuration for a single provider's budget settings
    """

    budget_limit: float | None  # Budget limit in USD for the time period
    time_period: str | None  # Time period for budget (e.g., '1d', '30d', '1mo')
    spend: float | None = 0.0  # Current spend for this provider
    budget_reset_at: str | None = None  # When the current budget period resets


class ProviderBudgetResponse(LiteLLMPydanticObjectBase):
    """
    Complete provider budget configuration and status.
    Maps provider names to their budget configs.
    """

    providers: dict[
        str, ProviderBudgetResponseObject
    ] = {}  # Dictionary mapping provider names to their budget configurations


class ProxyStateVariables(TypedDict):
    """
    TypedDict for Proxy state variables.
    """

    spend_logs_row_count: int


UI_TEAM_ID = "litellm-dashboard"


class JWTAuthBuilderResult(TypedDict):
    is_proxy_admin: bool
    team_object: LiteLLM_TeamTable | None
    user_object: LiteLLM_UserTable | None
    end_user_object: LiteLLM_EndUserTable | None
    org_object: LiteLLM_OrganizationTable | None
    token: str
    team_id: str | None
    user_id: str | None
    user_email: str | None
    end_user_id: str | None
    org_id: str | None
    team_membership: LiteLLM_TeamMembership | None
    jwt_claims: dict  # Decoded JWT token claims (avoids re-decoding)
    managed_agent_context: ReadOnly[NotRequired[ManagedAgentContext | None]]
    agent_id: ReadOnly[str | None]
    original_user_id: ReadOnly[str | None]


class ClientSideFallbackModel(TypedDict, total=False):
    """
    Dictionary passed when client configuring input
    """

    model: Required[str]
    messages: list[AllMessageValues]


ALL_FALLBACK_MODEL_VALUES = str | ClientSideFallbackModel


RBAC_ROLES = Literal[
    LitellmUserRoles.PROXY_ADMIN,
    LitellmUserRoles.TEAM,
    LitellmUserRoles.INTERNAL_USER,
]


class OIDCPermissions(LiteLLMPydanticObjectBase):
    models: list[str] | None = None
    routes: list[str] | None = None


class RoleBasedPermissions(OIDCPermissions):
    role: RBAC_ROLES

    model_config = {
        "extra": "forbid",
    }


class RoleMapping(LiteLLMBaseModel):
    role: str
    internal_role: RBAC_ROLES


class JWTLiteLLMRoleMap(LiteLLMBaseModel):
    jwt_role: str
    litellm_role: LitellmUserRoles


class ScopeMapping(OIDCPermissions):
    scope: str

    model_config = {
        "extra": "forbid",
    }


class JWTRoutingOverride(LiteLLMBaseModel):
    """
    Override default auth routing for JWT-shaped bearer tokens.

    A rule matches when all provided selectors match token claims.
    If matched, request is routed to the configured auth path.

    Wildcard selectors use shell-style patterns (* and ?) and are matched with
    case-sensitive semantics; use the same casing your IdP emits in JWT claims.
    Space-delimited tokenization applies only to the ``scope`` claim (OAuth/OIDC
    scope strings), not to ``iss``, ``aud``, or ``client_id``.
    """

    iss: str | list[str]
    client_id: str | list[str] | None = None
    scope: str | list[str] | None = None
    aud: str | list[str] | None = None
    path: Literal["oauth2"] = "oauth2"

    model_config = ConfigDict(extra="forbid")


class UnregisteredJWTClientBehavior(str, enum.Enum):
    """
    Controls what happens when `virtual_key_claim_field` is configured but the
    JWT claim value has no registered mapping in `litellm_jwtkeymapping`.

    - fallback_team_mapping: Fall through to standard team-based JWT auth (default,
      backward-compatible).
    - reject: Immediately return HTTP 403. Use this when every valid JWT client
      must have a pre-registered virtual key — unknown callers are denied.
    - auto_register: Automatically create a new virtual key and mapping on first
      encounter. The new key has no budget/model restrictions; admins can tighten
      it later via /jwt_client/update.
    - link_only: Map an eligible existing user key or return HTTP 403, without
      creating a key. Proxy admins authenticate without a mapped key.
    """

    FALLBACK_TEAM_MAPPING = "fallback_team_mapping"
    REJECT = "reject"
    AUTO_REGISTER = "auto_register"
    LINK_ONLY = "link_only"


def _refuse_null(value: object) -> object:
    if value is None:
        raise ValueError(
            "must not be null. An os.environ/ reference to an unset variable resolves to null, "
            "so set that variable or remove the key"
        )
    return value


class JWTIssuerConfig(LiteLLMBaseModel):
    """
    Issuer-bound JWT validation configuration.

    When a token's unverified `iss` claim matches an entry in
    ``LiteLLM_JWTAuth.issuers``, LiteLLM validates it only against that
    issuer's JWKS and audience. Tokens whose `iss` does not match any
    configured issuer fall back to the global validation path (`audience` and
    `public_key_url`, else JWT_AUDIENCE and JWT_PUBLIC_KEY_URL, plus JWT_ISSUER);
    `issuers` is additive routing, not an allow-list.
    """

    issuer: str = Field(description="Exact expected JWT issuer (`iss`) value.")
    jwks_url: str | None = Field(
        default=None,
        description="Issuer JWKS URL. If omitted, LiteLLM uses the issuer's OIDC discovery document.",
    )
    audience: str | list[str] | None = Field(
        default=None,
        description="Expected token audience for this issuer.",
    )
    disable_audience_validation: bool = Field(
        default=False,
        description="Explicitly disable audience validation for this issuer. Use only when the issuer cannot provide an audience suitable for LiteLLM.",
    )
    user_id_jwt_field: str | None = Field(
        default=None,
        description="Issuer-specific claim path to normalize into LiteLLM's user id.",
    )
    user_email_jwt_field: str | None = Field(
        default=None,
        description="Issuer-specific claim path to normalize into LiteLLM's user email.",
    )
    team_id_jwt_field: str | None = Field(
        default=None,
        description="Issuer-specific claim path to normalize into LiteLLM's team id.",
    )
    team_ids_jwt_field: str | None = Field(
        default=None,
        description="Issuer-specific claim path to normalize into LiteLLM's team ids.",
    )
    org_id_jwt_field: str | None = Field(
        default=None,
        description="Issuer-specific claim path to normalize into LiteLLM's organization id.",
    )
    end_user_id_jwt_field: str | None = Field(
        default=None,
        description="Issuer-specific claim path to normalize into LiteLLM's end-user id.",
    )
    customer_org_alias_jwt_field: str | None = None
    customer_member_id_jwt_field: str | None = None
    customer_team_id_jwt_field: str | None = None
    virtual_key_claim_field: str | None = Field(
        default=None,
        description="Issuer-specific claim path used for the virtual key mapping lookup. Falls back to the global field, or to sub when spiffe_trust_domain is set.",
    )
    unregistered_jwt_client_behavior: UnregisteredJWTClientBehavior | None = Field(
        default=None,
        description="Issuer-specific policy when the virtual key claim has no mapping. Falls back to the global policy, or to reject when spiffe_trust_domain is set.",
    )
    agent_identity_provider: Literal["okta"] | None = Field(
        default=None,
        description="Set to okta to let this issuer's tokens authenticate Okta-bound agents.",
    )
    okta_org: str | None = Field(
        default=None,
        description="The Okta org this issuer belongs to. Required with agent_identity_provider: okta.",
    )
    spiffe_trust_domain: str | None = Field(
        default=None,
        description=(
            "The SPIFFE trust domain this issuer signs for, such as example.org. When set, every token from the issuer "
            "must be a JWT-SVID whose sub is a SPIFFE ID in this trust domain."
        ),
    )

    model_config = ConfigDict(extra="forbid")

    @field_validator("spiffe_trust_domain", mode="before")
    @classmethod
    def refuse_a_null_spiffe_trust_domain(cls, value: object) -> object:
        return _refuse_null(value)

    @model_validator(mode="after")
    def validate_spiffe_issuer(self) -> "JWTIssuerConfig":
        if self.spiffe_trust_domain is None:
            return self
        if not re.fullmatch(r"[a-z0-9._-]{1,255}", self.spiffe_trust_domain):
            raise ValueError(
                f"spiffe_trust_domain must be a lowercase SPIFFE trust domain name, got {self.spiffe_trust_domain!r}"
            )
        if self.disable_audience_validation:
            raise ValueError("spiffe_trust_domain needs audience validation")
        return self

    @model_validator(mode="after")
    def validate_okta_agent_issuer(self) -> "JWTIssuerConfig":
        if self.agent_identity_provider != "okta":
            if self.okta_org is not None:
                raise ValueError("okta_org needs agent_identity_provider: okta")
            return self
        if not re.fullmatch(OKTA_ISSUER_PATTERN, self.issuer):
            raise ValueError(
                f"agent_identity_provider: okta needs an Okta issuer (https://{{domain}} or "
                f"https://{{domain}}/oauth2/{{id}}), got {self.issuer}"
            )
        audiences: Final = [self.audience] if isinstance(self.audience, str) else list(self.audience or ())
        if self.disable_audience_validation or not any(a.strip() for a in audiences):
            raise ValueError("agent_identity_provider: okta needs audience validation")
        if not self.okta_org or not re.fullmatch(r"[^\s/?#]+", self.okta_org):
            raise ValueError("agent_identity_provider: okta needs okta_org without whitespace or URL separators")
        return self

    @model_validator(mode="after")
    def validate_audience_configured(self) -> "JWTIssuerConfig":
        if self.audience is None and not self.disable_audience_validation:
            raise ValueError(
                f"JWT issuer {self.issuer} must configure audience or set disable_audience_validation=True"
            )
        if self.audience is not None and self.disable_audience_validation:
            raise ValueError(
                f"JWT issuer {self.issuer} cannot set audience and disable_audience_validation=True together"
            )
        return self

    @property
    def own_virtual_key_claim_field(self) -> str | None:
        """A SPIFFE issuer never inherits the global field or policy, whose defaults admit every workload."""
        if self.virtual_key_claim_field is None and self.spiffe_trust_domain is not None:
            return "sub"
        return self.virtual_key_claim_field

    @property
    def own_unregistered_jwt_client_behavior(self) -> UnregisteredJWTClientBehavior | None:
        if self.unregistered_jwt_client_behavior is None and self.spiffe_trust_domain is not None:
            return UnregisteredJWTClientBehavior.REJECT
        return self.unregistered_jwt_client_behavior


DEFAULT_JWKS_STALE_TTL: Final = 3600


class IdJagRequestingApp(LiteLLMBaseModel):
    """A requesting application the operator lets redeem an ID-JAG (Identity Assertion
    Authorization Grant) at the MCP gateway's ``POST /token``. ``client_id`` is the value
    the identity provider puts in the assertion's ``client_id`` claim and the app sends as
    the ``client_id`` form field. A ``client_secret`` makes the app a confidential client
    that must authenticate with it (HTTP Basic or the ``client_secret`` form field); without
    one the app is a public client."""

    model_config = ConfigDict(frozen=True)

    client_id: str = Field(
        min_length=1, description="The requesting app's client_id as the identity provider asserts it."
    )
    client_secret: str | None = Field(
        default=None,
        min_length=1,
        description="Shared secret the app must present at the gateway's token endpoint. Omit for a public client.",
    )


class LiteLLM_JWTAuth(LiteLLMPydanticObjectBase):
    """
    A class to define the roles and permissions for a LiteLLM Proxy w/ JWT Auth.

    Attributes:
    - admin_jwt_scope: The JWT scope required for proxy admin roles.
    - admin_allowed_routes: list of allowed routes for proxy admin roles.
    - team_jwt_scope: The JWT scope required for proxy team roles.
    - team_id_jwt_field: The field in the JWT token that stores the team ID. Default - `client_id`.
    - team_allowed_routes: list of allowed routes for proxy team roles.
    - user_id_jwt_field: The field in the JWT token that stores the user id (maps to `LiteLLMUserTable`). Use this for internal employees.
    - user_email_jwt_field: The field in the JWT token that stores the user email (maps to `LiteLLMUserTable`). Use this for internal employees.
    - user_allowed_email_subdomain: If specified, only emails from specified subdomain will be allowed to access proxy.
    - end_user_id_jwt_field: The field in the JWT token that stores the end-user ID (maps to `LiteLLMEndUserTable`). Turn this off by setting to `None`. Enables end-user cost tracking. Use this for external customers.
    - public_key_ttl: Default - 600s. TTL for caching public JWT keys.
    - public_key_stale_ttl: Default - 3600s. Extra time past `public_key_ttl` that the last-known-good JWKS response
        stays usable while the identity provider is unreachable. Set to 0 to fail closed instead.
    - public_allowed_routes: list of allowed routes for authenticated but unknown litellm role jwt tokens.
    - enforce_rbac: If true, enforce RBAC for all routes.
    - custom_validate: A custom function to validates the JWT token.
    - oidc_userinfo_endpoint: OIDC UserInfo endpoint URL. When set along with oidc_userinfo_enabled, LiteLLM will call this endpoint with the access token to retrieve user identity information.
    - oidc_userinfo_enabled: Enable fetching user info from OIDC UserInfo endpoint instead of just decoding JWT token. Default: False.
    - oidc_userinfo_cache_ttl: TTL (in seconds) for caching UserInfo responses. Default: 300s (5 minutes).

    See `auth_checks.py` for the specific routes
    """

    admin_jwt_scope: str = "litellm_proxy_admin"
    admin_allowed_routes: list[str] = [
        "management_routes",
        "spend_tracking_routes",
        "global_spend_tracking_routes",
        "info_routes",
    ]
    team_id_jwt_field: str | None = None
    team_id_upsert: bool = False
    team_ids_jwt_field: str | None = None
    upsert_sso_user_to_team: bool = False
    team_allowed_routes: list[str] = [
        "openai_routes",
        "info_routes",
        "mcp_routes",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/rag/ingest",
        "/v1/rag/ingest",
        "/rag/query",
        "/v1/rag/query",
    ]
    team_id_default: str | None = Field(
        default=None,
        description="If no team_id given, default permissions/spend-tracking to this team.s",
    )
    team_alias_jwt_field: str | None = Field(
        default=None,
        description="The field in the JWT token that stores the team name/alias. Will be resolved to team_id via database lookup.",
    )

    org_id_jwt_field: str | None = None
    org_alias_jwt_field: str | None = Field(
        default=None,
        description="The field in the JWT token that stores the organization name/alias. Will be resolved to org_id via database lookup.",
    )
    user_id_jwt_field: str | None = None
    user_email_jwt_field: str | None = None
    user_allowed_email_domain: str | None = None
    user_roles_jwt_field: str | None = None
    user_allowed_roles: list[str] | None = None
    user_id_upsert: bool = Field(default=False, description="If user doesn't exist, upsert them into the db.")
    end_user_id_jwt_field: str | None = None
    customer_org_alias_jwt_field: str | None = None
    customer_member_id_jwt_field: str | None = None
    customer_team_id_jwt_field: str | None = None
    agent_id_jwt_field: str | None = Field(
        default=None,
        description=(
            "The field in the JWT token that identifies the calling agent (e.g. 'azp' for a Microsoft Entra ID "
            "app token). Supports dot notation. The value is matched against a registered agent's agent_id, "
            "then agent_name, and the request is rejected when it matches neither."
        ),
    )
    mcp_client_id_jwt_field: str | None = Field(
        default=None,
        description=(
            "The field in the JWT token that identifies the MCP client application (harness) making the request, "
            "e.g. 'azp' or 'client_id'. Supports dot notation. Only consulted while general_settings.mcp_allowed_clients "
            "is set: the claim value must be listed there or the MCP request is rejected with 403. Distinct from "
            "agent_id_jwt_field, which identifies an AI agent rather than the client software."
        ),
    )
    public_key_url: str | None = Field(
        default=None,
        min_length=1,
        pattern=r"[^,\s]",
        description=(
            "JWKS URL for tokens whose `iss` matches no `issuers` entry. Separate several URLs with commas. "
            "Takes precedence over the JWT_PUBLIC_KEY_URL environment variable."
        ),
    )
    audience: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Expected `aud` claim for tokens whose `iss` matches no `issuers` entry. "
            "Takes precedence over the JWT_AUDIENCE environment variable."
        ),
    )
    public_key_ttl: float = 600
    public_key_stale_ttl: float = Field(
        default=DEFAULT_JWKS_STALE_TTL,
        ge=0,
        description=(
            "Seconds beyond `public_key_ttl` that the last-known-good JWKS response stays usable while the identity "
            "provider is unreachable. Bounds how long a signing key the provider has since removed can still be "
            "trusted. Set to 0 to fail closed and reject requests as soon as the cached keys expire."
        ),
    )
    public_allowed_routes: list[str] = ["public_routes"]
    enforce_rbac: bool = False
    roles_jwt_field: str | None = None  # v2 on role mappings
    role_mappings: list[RoleMapping] | None = None
    object_id_jwt_field: str | None = None  # can be either user / team, inferred from the role mapping
    scope_mappings: list[ScopeMapping] | None = None
    enforce_scope_based_access: bool = False
    enforce_team_based_model_access: bool = False
    custom_validate: Callable[..., Literal[True]] | None = None
    #########################################################
    # Fields for syncing user team membership and roles with IDP provider
    jwt_litellm_role_map: list[JWTLiteLLMRoleMap] | None = None
    sync_user_role_and_teams: bool = False
    #########################################################
    #########################################################
    # OIDC UserInfo Endpoint Configuration
    oidc_userinfo_endpoint: str | None = Field(
        default=None,
        description="OIDC UserInfo endpoint URL. If set, LiteLLM will call this endpoint with the access token to retrieve user identity information.",
    )
    oidc_userinfo_enabled: bool = Field(
        default=False,
        description="Enable fetching user info from OIDC UserInfo endpoint instead of just decoding JWT token.",
    )
    oidc_userinfo_cache_ttl: float = Field(
        default=300,
        description="TTL (in seconds) for caching UserInfo responses. Default: 300s (5 minutes).",
    )
    # JWT-to-Virtual-Key Mapping
    virtual_key_claim_field: str | None = Field(
        default=None,
        description="JWT claim field for virtual key mapping lookup (e.g. 'sub', 'email'). Supports dot notation.",
    )
    virtual_key_mapping_cache_ttl: float = Field(
        default=300,
        description="TTL (seconds) for caching JWT-to-virtual-key mapping lookups.",
    )
    unregistered_jwt_client_behavior: UnregisteredJWTClientBehavior = Field(
        default=UnregisteredJWTClientBehavior.FALLBACK_TEAM_MAPPING,
        description=(
            "What to do when virtual_key_claim_field is set but the JWT claim value "
            "has no registered mapping. 'fallback_team_mapping' (default): fall through "
            "to team-based JWT auth. 'reject': return HTTP 403. "
            "'auto_register': auto-create a virtual key and mapping on first encounter. "
            "'link_only': map an eligible existing user key or return HTTP 403, without creating a key. "
            "link_only ignores auto_register_map_existing_key; user provisioning still follows user_id_upsert. "
            "Existing-key selection ignores allowed_routes; JWTs inherit the selected key's permissions, "
            "including management routes, with request-time key restrictions still enforced. "
            "Unmapped proxy admins authenticate directly in auto_register and link_only modes."
        ),
    )
    auto_register_map_existing_key: bool = Field(
        default=False,
        description=(
            "Only used with unregistered_jwt_client_behavior='auto_register'. When True and the virtual key claim "
            "field is the user_id_jwt_field or user_email_jwt_field, the JWT claim is mapped to a virtual key the "
            "JWT-resolved user already owns instead of minting a new one. If the user owns several, the most recently created key in the "
            "JWT-resolved team (or with no team when the JWT resolves none) is chosen among keys that never "
            "expire, are not blocked, are not Admin UI session keys, and were not minted by auto_register. "
            "allowed_routes does not affect key selection. JWTs inherit the selected key's permissions, "
            "including management routes; request-time key restrictions still apply. "
            "Otherwise a new key is minted as usual."
        ),
    )
    routing_overrides: list[JWTRoutingOverride] | None = Field(
        default=None,
        description="Optional claim-based routing overrides for JWT-shaped tokens. Matching rules route requests to oauth2 before default JWT flow.",
    )
    team_claim_fallback: bool = Field(
        default=False,
        description=(
            "If True, when a configured team_id_jwt_field / team_ids_jwt_field "
            "claim is present but does not resolve to any known team, defer to "
            "the single-team DB fallback (caller's only team membership) "
            "instead of raising. With team_id_upsert on, a caller without exactly "
            "one team membership gets a 401 when the claimed team, or the "
            "team_id_default team when the token has no claim, cannot be created. "
            "Default False preserves strict claim-based authorization."
        ),
    )
    fallback_to_db_teams: bool = Field(
        default=False,
        description=(
            "When True, users whose JWT contains no team claims are authenticated "
            "using their database team memberships instead of receiving HTTP 403, "
            "with usage attributed to the user's first resolvable DB team. Whether or "
            "not the JWT carries team claims, the x-litellm-team-id request header may "
            "select any team the user is a member of in the database (validated against "
            "DB membership); without the header the JWT team stays the default. Requires "
            "user_id_upsert=True so that user records exist before the fallback runs."
        ),
    )
    issuers: list[JWTIssuerConfig] | None = Field(
        default=None,
        description="Optional issuer-bound JWT validation rules. When a token's `iss` matches a configured issuer, validation uses that issuer's JWKS, audience, and claim mappings. Tokens with an unlisted `iss` fall back to the global validation path, which reads `audience` and `public_key_url` before JWT_AUDIENCE and JWT_PUBLIC_KEY_URL, plus JWT_ISSUER. This is additive routing, not an allow-list.",
    )
    id_jag_requesting_apps: tuple[IdJagRequestingApp, ...] | None = Field(
        default=None,
        description="Requesting apps allowed to redeem an ID-JAG at the MCP gateway's POST /token with the RFC 7523 jwt-bearer grant. Unset or empty turns that grant off.",
    )
    #########################################################

    def __init__(self, **kwargs: Any) -> None:
        # ``config_file_path`` is a non-field kwarg threaded by the
        # startup-load path so an operator-configured
        # ``custom_validate: s3://bucket/module.fn`` resolves through
        # the documented config-file flow. Pop before the invalid-keys
        # check; the runtime gate in ``get_instance_fn`` refuses
        # ``s3://`` / ``gcs://`` when this is None.
        config_file_path: Final = kwargs.pop("config_file_path", None)

        # Backward-compat: jwt_client_id_field was renamed to virtual_key_claim_field
        if "jwt_client_id_field" in kwargs:
            if "virtual_key_claim_field" not in kwargs:
                kwargs["virtual_key_claim_field"] = kwargs.pop("jwt_client_id_field")
            else:
                kwargs.pop("jwt_client_id_field")

        # get the attribute names for this Pydantic model
        allowed_keys: Final = LiteLLM_JWTAuth.__annotations__.keys()

        invalid_keys: Final = set(kwargs.keys()) - allowed_keys
        user_roles_jwt_field: Final = kwargs.get("user_roles_jwt_field")
        user_allowed_roles: Final = kwargs.get("user_allowed_roles")
        object_id_jwt_field: Final = kwargs.get("object_id_jwt_field")
        role_mappings: Final = kwargs.get("role_mappings")
        scope_mappings: Final = kwargs.get("scope_mappings")
        enforce_scope_based_access: Final = kwargs.get("enforce_scope_based_access")
        custom_validate: Final = kwargs.get("custom_validate")

        if custom_validate is not None:
            fn: Final = get_instance_fn(custom_validate, config_file_path=config_file_path)
            validate_custom_validate_return_type(fn)
            kwargs["custom_validate"] = fn

        if invalid_keys:
            raise ValueError(
                f"Invalid arguments provided: {', '.join(invalid_keys)}. Allowed arguments are: {', '.join(allowed_keys)}."
            )
        if (user_roles_jwt_field is not None and user_allowed_roles is None) or (
            user_roles_jwt_field is None and user_allowed_roles is not None
        ):
            raise ValueError("user_allowed_roles must be provided if user_roles_jwt_field is set.")

        if object_id_jwt_field is not None and role_mappings is None:
            raise ValueError(
                "if object_id_jwt_field is set, role_mappings must also be set. Needed to infer if the caller is a user or team."
            )

        if scope_mappings is not None and not enforce_scope_based_access:
            raise ValueError("scope_mappings must be set if enforce_scope_based_access is true.")

        super().__init__(**kwargs)

    @field_validator("public_key_url", "audience", mode="before")
    @classmethod
    def refuse_a_null_global_jwks_url_or_audience(cls, value: object) -> object:
        return _refuse_null(value)

    @field_validator("issuers", mode="after")
    @classmethod
    def refuse_a_spiffe_issuer_listed_twice(
        cls, value: Sequence[JWTIssuerConfig] | None
    ) -> Sequence[JWTIssuerConfig] | None:
        issuers: Final = tuple(config.issuer for config in value or ())
        repeated: Final = next(
            (
                config.issuer
                for config in value or ()
                if config.spiffe_trust_domain is not None and issuers.count(config.issuer) > 1
            ),
            None,
        )
        if repeated is not None:
            raise ValueError(f"JWT issuer {repeated} sets spiffe_trust_domain and is listed more than once")
        return value

    def get_issuer_config(self, issuer: str | None) -> JWTIssuerConfig | None:
        if issuer is None or self.issuers is None:
            return None
        return next((config for config in self.issuers if config.issuer == issuer), None)

    def is_virtual_key_mapping_configured(self) -> bool:
        if self.virtual_key_claim_field is not None:
            return True
        return any(config.own_virtual_key_claim_field is not None for config in self.issuers or ())

    def get_virtual_key_claim_field(self, issuer: str | None) -> str | None:
        issuer_config: Final = self.get_issuer_config(issuer)
        if issuer_config is not None and issuer_config.own_virtual_key_claim_field is not None:
            return issuer_config.own_virtual_key_claim_field
        return self.virtual_key_claim_field

    def is_user_identity_claim(self, claim_field: str, issuer: str | None) -> bool:
        issuer_config: Final = self.get_issuer_config(issuer)
        if issuer_config is None:
            return claim_field in (self.user_id_jwt_field, self.user_email_jwt_field)
        return claim_field in (
            issuer_config.user_id_jwt_field or self.user_id_jwt_field,
            issuer_config.user_email_jwt_field or self.user_email_jwt_field,
        )

    def get_unregistered_jwt_client_behavior(self, issuer: str | None) -> UnregisteredJWTClientBehavior:
        issuer_config: Final = self.get_issuer_config(issuer)
        if issuer_config is not None and issuer_config.own_unregistered_jwt_client_behavior is not None:
            return issuer_config.own_unregistered_jwt_client_behavior
        return self.unregistered_jwt_client_behavior


class PrismaCompatibleUpdateDBModel(TypedDict, total=False):
    model_name: str
    litellm_params: str
    model_info: str
    blocked: bool
    updated_at: str
    updated_by: str


class SpecialManagementEndpointEnums(enum.Enum):
    DEFAULT_ORGANIZATION = "default_organization"


class TransformRequestBody(LiteLLMBaseModel):
    call_type: CallTypes
    request_body: dict


class DefaultInternalUserParams(LiteLLMPydanticObjectBase):
    """
    Default parameters to apply when a new user signs in via SSO or is created on the /user/new API endpoint
    """

    user_role: (
        Literal[
            LitellmUserRoles.PROXY_ADMIN,
            LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
            LitellmUserRoles.INTERNAL_USER,
            LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        ]
        | None
    ) = Field(
        default=LitellmUserRoles.INTERNAL_USER_VIEW_ONLY,
        description="Default role assigned to new users created",
    )
    max_budget: float | None = Field(
        default=None,
        description="Default maximum budget (in USD) for new users created",
    )
    budget_duration: str | None = Field(
        default=None,
        description="Default budget duration for new users (e.g. 'daily', 'weekly', 'monthly')",
    )
    max_parallel_requests: int | None = Field(
        default=None, ge=0, le=2_147_483_647, description="Default maximum parallel requests for new users"
    )
    tpm_limit: int | None = Field(
        default=None, ge=0, le=2**53 - 1, description="Default tokens per minute limit for new users"
    )
    rpm_limit: int | None = Field(
        default=None, ge=0, le=2**53 - 1, description="Default requests per minute limit for new users"
    )
    models: list[str] | None = Field(default=None, description="Default list of models that new users can access")

    teams: list[str] | list[NewUserRequestTeam] | None = Field(
        default=None,
        description="Default teams for new users created",
    )


class StoredDefaultInternalUserParams(DefaultInternalUserParams):
    __doc__ = DefaultInternalUserParams.__doc__
    model_config = ConfigDict(frozen=True)

    _read_limits = field_validator("max_parallel_requests", "tpm_limit", "rpm_limit", mode="wrap")(_none_when_invalid)


class BaseDailySpendTransaction(TypedDict):
    date: str
    api_key: str
    model: str | None
    model_group: str | None
    mcp_namespaced_tool_name: str | None
    custom_llm_provider: str | None
    endpoint: str | None

    # token count metrics
    prompt_tokens: int
    completion_tokens: int
    cache_read_input_tokens: int
    cache_creation_input_tokens: int
    compression_saved_tokens: int

    # cost-savings metrics (dollars, priced per request before aggregation)
    compression_savings_spend: float
    prompt_caching_savings_spend: float
    gateway_injected_caching_savings_spend: float  # writable-ok: the rollup queue accumulates into this key in place, as it does for every sibling spend field
    # Not required: rows queued by a pod running the previous release, or replayed from
    # the Redis buffer across an upgrade, carry no such key. Every reader coalesces a
    # missing value to zero, so requiring it here would describe a shape the aggregation
    # is explicitly tested against.
    autorouter_savings_spend: NotRequired[float]
    guardrail_spend: NotRequired[float]  # writable-ok: the rollup queue accumulates into this key in place
    customer_margin_spend: NotRequired[float]  # writable-ok: the rollup queue accumulates into this key in place
    cache_cost: NotRequired[float]  # writable-ok: the rollup queue accumulates into this key in place
    priced_cache_tokens: NotRequired[int]  # writable-ok: the rollup queue accumulates into this key in place

    # request level metrics
    spend: float
    api_requests: int
    successful_requests: int
    failed_requests: int
    total_response_time_ms: NotRequired[int]  # writable-ok: the rollup queue accumulates into this key in place
    timed_requests: NotRequired[int]  # writable-ok: the rollup queue accumulates into this key in place


class DailyTeamSpendTransaction(BaseDailySpendTransaction):
    team_id: str


class DailyOrganizationSpendTransaction(BaseDailySpendTransaction):
    organization_id: str


class DailyUserSpendTransaction(BaseDailySpendTransaction):
    user_id: str


class DailyEndUserSpendTransaction(BaseDailySpendTransaction):
    end_user_id: str


class DailyTagSpendTransaction(BaseDailySpendTransaction):
    request_id: str | None
    tag: str


class DailyAgentSpendTransaction(BaseDailySpendTransaction):
    agent_id: str


class DailyCustomerMemberSpendTransaction(BaseDailySpendTransaction):
    app_group_id: ReadOnly[NotRequired[str]]
    app_id: ReadOnly[NotRequired[str]]
    customer_member_id: ReadOnly[str]
    customer_team_id: ReadOnly[str]
    customer_org_id: ReadOnly[str]


class DBSpendUpdateTransactions(TypedDict):
    """
    Internal Data Structure for buffering spend updates in Redis or in memory before committing them to the database
    """

    user_list_transactions: dict[str, float] | None
    end_user_list_transactions: dict[str, float] | None
    key_list_transactions: dict[str, float] | None
    team_list_transactions: dict[str, float] | None
    team_member_list_transactions: dict[str, float] | None
    org_list_transactions: dict[str, float] | None
    org_member_list_transactions: ReadOnly[dict[str, float] | None]
    project_list_transactions: ReadOnly[dict[str, float] | None]
    tag_list_transactions: dict[str, float] | None
    agent_list_transactions: dict[str, float] | None
    model_access_group_list_transactions: ReadOnly[dict[str, float] | None]
    customer_org_list_transactions: ReadOnly[dict[str, float] | None]  # mutable-ok: aggregated like siblings
    customer_team_list_transactions: ReadOnly[dict[str, float] | None]  # mutable-ok: aggregated like siblings
    customer_member_list_transactions: ReadOnly[dict[str, float] | None]  # mutable-ok: aggregated like siblings
    app_group_list_transactions: ReadOnly[NotRequired[dict[str, float] | None]]  # mutable-ok: rollups
    app_group_customer_org_list_transactions: ReadOnly[NotRequired[dict[str, float] | None]]  # mutable-ok: rollups
    app_list_transactions: ReadOnly[NotRequired[dict[str, float] | None]]  # mutable-ok: rollups
    app_customer_org_list_transactions: ReadOnly[NotRequired[dict[str, float] | None]]  # mutable-ok: rollups
    app_customer_member_list_transactions: ReadOnly[NotRequired[dict[str, float] | None]]  # mutable-ok: rollups


class SpendUpdateQueueItem(TypedDict, total=False):
    entity_type: Litellm_EntityType
    entity_id: str
    response_cost: float | None


class ToolDiscoveryQueueItem(TypedDict, total=False):
    tool_name: str
    origin: str | None  # MCP server name or "user_defined"
    created_by: str | None
    key_hash: str | None  # hash of virtual key that triggered discovery
    team_id: str | None  # team that triggered discovery
    key_alias: str | None  # human-readable key alias
    user_agent: str | None  # HTTP User-Agent of the caller
    call_count: ReadOnly[int]  # invocations folded into this row since the previous flush


from litellm.models.managed_files import (  # noqa: E402
    LiteLLM_ManagedFileTable as LiteLLM_ManagedFileTable,
)
from litellm.models.managed_files import (  # noqa: E402
    LiteLLM_ManagedObjectTable as LiteLLM_ManagedObjectTable,
)
from litellm.models.managed_files import (  # noqa: E402
    LiteLLM_ManagedVectorStoresTable as LiteLLM_ManagedVectorStoresTable,
)
from litellm.models.managed_files import (  # noqa: E402
    LiteLLM_ManagedVectorStoreTable as LiteLLM_ManagedVectorStoreTable,
)


class EnterpriseLicenseData(TypedDict, total=False):
    expiration_date: str
    user_id: str
    allowed_features: list[str]
    max_users: int
    max_teams: int


class ResponseLiteLLM_ManagedVectorStore(TypedDict, total=False):
    vector_store: LiteLLM_ManagedVectorStoresTable


class CostEstimateRequest(LiteLLMPydanticObjectBase):
    """Request body for /cost/estimate endpoint."""

    model: str = Field(description="Model name (from /model_group/info)")
    input_tokens: int = Field(description="Expected input tokens per request", ge=0)
    output_tokens: int = Field(description="Expected output tokens per request", ge=0)
    cache_read_input_tokens: int = Field(
        default=0, description="Input tokens read from the prompt cache; counted within input_tokens", ge=0
    )
    cache_creation_input_tokens: int = Field(
        default=0, description="Input tokens written to the prompt cache; counted within input_tokens", ge=0
    )
    reasoning_tokens: int = Field(
        default=0, description="Reasoning tokens the model emits; counted within output_tokens", ge=0
    )
    num_requests_per_day: int | None = Field(default=None, description="Number of requests per day", ge=0)
    num_requests_per_month: int | None = Field(default=None, description="Number of requests per month", ge=0)

    @model_validator(mode="after")
    def validate_token_subsets(self) -> "CostEstimateRequest":
        if self.cache_read_input_tokens + self.cache_creation_input_tokens > self.input_tokens:
            raise ValueError("cache_read_input_tokens plus cache_creation_input_tokens cannot exceed input_tokens")
        if self.reasoning_tokens > self.output_tokens:
            raise ValueError("reasoning_tokens cannot exceed output_tokens")
        return self


class CostEstimateResponse(LiteLLMPydanticObjectBase):
    """Response body for /cost/estimate endpoint."""

    model: str
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int = 0
    cache_creation_input_tokens: int = 0
    reasoning_tokens: int = 0
    num_requests_per_day: int | None = None
    num_requests_per_month: int | None = None
    # Per-request costs
    cost_per_request: float = Field(description="Total cost per request (includes margin)")
    input_cost_per_request: float = Field(description="Input token cost per request (before margin)")
    output_cost_per_request: float = Field(description="Output token cost per request (before margin)")
    margin_cost_per_request: float = Field(default=0.0, description="Margin/fee added per request")
    cache_read_cost_per_request: float = Field(default=0.0, description="Cache-read share of input_cost_per_request")
    cache_creation_cost_per_request: float = Field(
        default=0.0, description="Cache-write share of input_cost_per_request"
    )
    reasoning_cost_per_request: float = Field(default=0.0, description="Reasoning share of output_cost_per_request")
    # Daily costs (if num_requests_per_day provided)
    daily_cost: float | None = Field(default=None, description="Total daily cost (includes margin)")
    daily_input_cost: float | None = Field(default=None, description="Daily input token cost")
    daily_output_cost: float | None = Field(default=None, description="Daily output token cost")
    daily_margin_cost: float | None = Field(default=None, description="Daily margin/fee")
    daily_cache_read_cost: float | None = Field(default=None, description="Cache-read share of daily_input_cost")
    daily_cache_creation_cost: float | None = Field(default=None, description="Cache-write share of daily_input_cost")
    daily_reasoning_cost: float | None = Field(default=None, description="Reasoning share of daily_output_cost")
    # Monthly costs (if num_requests_per_month provided)
    monthly_cost: float | None = Field(default=None, description="Total monthly cost (includes margin)")
    monthly_input_cost: float | None = Field(default=None, description="Monthly input token cost")
    monthly_output_cost: float | None = Field(default=None, description="Monthly output token cost")
    monthly_margin_cost: float | None = Field(default=None, description="Monthly margin/fee")
    monthly_cache_read_cost: float | None = Field(default=None, description="Cache-read share of monthly_input_cost")
    monthly_cache_creation_cost: float | None = Field(
        default=None, description="Cache-write share of monthly_input_cost"
    )
    monthly_reasoning_cost: float | None = Field(default=None, description="Reasoning share of monthly_output_cost")
    # Pricing info: the rates this request's usage bills at, after token tiers and regional multipliers
    input_cost_per_token: float | None = Field(default=None, description="Rate billed per input token")
    output_cost_per_token: float | None = Field(default=None, description="Rate billed per output token")
    cache_read_input_token_cost: float | None = Field(default=None, description="Rate billed per cache-read token")
    cache_creation_input_token_cost: float | None = Field(default=None, description="Rate billed per cache-write token")
    output_cost_per_reasoning_token: float | None = Field(default=None, description="Rate billed per reasoning token")
    provider: str | None = None
