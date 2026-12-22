"""LiteLLM-owned request kwargs declared as typed fields; types/utils.py splices these with the callback and pricing
models and KWARG_ARTIFACTS into all_litellm_params."""

from collections.abc import Callable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from pydantic import BeforeValidator, Field
from pydantic.dataclasses import dataclass as pydantic_dataclass

if TYPE_CHECKING:
    import httpx
    from aiohttp import ClientSession
    from openai import AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, OpenAI
    from opentelemetry.trace import Span

    from litellm.litellm_core_utils.litellm_logging import Logging
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
    from litellm.router_api import AttemptedFallbackTargets
    from litellm.router_strategy.complexity_router.context_compaction import CompactionState
    from litellm.types.caching import DynamicCacheControl
    from litellm.types.llms.openai import ChatCompletionAssistantMessage, ChatCompletionUserMessage
    from litellm.types.proxy.guardrails.guardrail_hooks.headroom import HeadroomRequestContext
    from litellm.types.proxy.litellm_pre_call_utils import SecretFields
    from litellm.types.router import ConfigurableClientsideParamsCustomAuth, DeploymentTypedDict, RetryPolicy
    from litellm.types.router_weights import RouterWeights
    from litellm.types.utils import ModelResponse, ModelResponseStream, ProviderSpecificHeader

    ProviderClient: TypeAlias = (
        OpenAI
        | AsyncOpenAI
        | AzureOpenAI
        | AsyncAzureOpenAI
        | HTTPHandler
        | AsyncHTTPHandler
        | httpx.Client
        | httpx.AsyncClient
    )
    MockResponse: TypeAlias = (
        str | Exception | Mapping[str, object] | Sequence[float] | ModelResponse | ModelResponseStream
    )

RetryStrategy: TypeAlias = Literal["constant_retry", "exponential_backoff_retry"]
AgenticSurface: TypeAlias = Literal["chat_completions", "responses"]
RoutingStrategyName: TypeAlias = Literal[
    "simple-shuffle",
    "least-busy",
    "usage-based-routing",
    "latency-based-routing",
    "cost-based-routing",
    "usage-based-routing-v2",
    "lar1",
]

TRUSTED_CALLBACK_VARS_FIELD: Final = "litellm_trusted_callback_vars"
ADDRESSED_RESPONSE_ID_FIELD: Final = "_litellm_addressed_response_id"
ADDRESSED_COMPARISON_RESPONSE_ID_FIELD: Final = "_litellm_addressed_comparison_response_id"
STREAM_USAGE_INJECTED_FIELD: Final = "_litellm_stream_usage_injected"
STREAM_USAGE_STRIPPED_FIELD: Final = "_litellm_strip_stream_usage"
PROMPT_MANAGEMENT_APPLIED_FIELD: Final = "_litellm_prompt_management_applied"
PROMPT_TEMPLATE_RESPONSES_SETTINGS_FIELD: Final = "_litellm_prompt_template_responses_settings"


class PromptManagement(Enum):
    APPLIED = "applied"
    TEMPLATE_APPLIED = "template_applied"


PROMPT_MANAGEMENT_APPLIED: Final[Mapping[str, PromptManagement]] = MappingProxyType(
    {PROMPT_MANAGEMENT_APPLIED_FIELD: PromptManagement.APPLIED}
)
PROMPT_TEMPLATE_APPLIED: Final[Mapping[str, PromptManagement]] = MappingProxyType(
    {PROMPT_MANAGEMENT_APPLIED_FIELD: PromptManagement.TEMPLATE_APPLIED}
)


@dataclass(frozen=True, slots=True)
class PromptTemplateResponsesSettings:
    settings: Mapping[str, object]


def prompt_management_applied_with(responses_settings: Mapping[str, object]) -> Mapping[str, object]:
    if not responses_settings:
        return PROMPT_MANAGEMENT_APPLIED
    return MappingProxyType(
        {
            **PROMPT_MANAGEMENT_APPLIED,
            PROMPT_TEMPLATE_RESPONSES_SETTINGS_FIELD: PromptTemplateResponsesSettings(responses_settings),
        }
    )


def prompt_template_responses_settings(request_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    carried: Final = request_kwargs.get(PROMPT_TEMPLATE_RESPONSES_SETTINGS_FIELD)
    if not prompt_management_applied(request_kwargs) or not isinstance(carried, PromptTemplateResponsesSettings):
        return MappingProxyType({})
    return carried.settings


def prompt_management_applied(request_kwargs: Mapping[str, object]) -> bool:
    return request_kwargs.get(PROMPT_MANAGEMENT_APPLIED_FIELD) is PromptManagement.APPLIED


def prompt_template_applied(request_kwargs: Mapping[str, object]) -> bool:
    return request_kwargs.get(PROMPT_MANAGEMENT_APPLIED_FIELD) is PromptManagement.TEMPLATE_APPLIED


def params_the_prompt_hook_changed(
    params_the_hook_saw: Mapping[str, object], params_it_returned: Mapping[str, object]
) -> Mapping[str, object]:
    return {
        key: value
        for key, value in params_it_returned.items()
        if key not in params_the_hook_saw or params_the_hook_saw[key] is not value
    }


WIRE_NAME: Final = "wire_name"


def wire(name: str) -> Mapping[str, str]:
    return MappingProxyType({WIRE_NAME: name})


@dataclass(frozen=True, slots=True, kw_only=True)
class ProviderConnection:
    api_key: str | None = None
    api_base: str | None = None
    api_version: str | None = None
    responses_api_version: str | None = None
    region_name: str | None = None
    headers: Mapping[str, str] | None = None
    provider_specific_header: "ProviderSpecificHeader | Sequence[ProviderSpecificHeader] | None" = None
    client: "ProviderClient | None" = None
    shared_session: "ClientSession | None" = None
    ssl_verify: bool | str | None = None
    request_timeout: float | None = None
    force_timeout: float | None = None
    stream_timeout: float | str | None = None
    stream_ttft_timeout: float | str | None = None
    keepalive_timeout: float | None = None
    timeout_by_service_tier: Mapping[str, float] | None = None
    stream_timeout_by_service_tier: Mapping[str, float] | None = None
    max_retries: int | None = None
    tenant_id: str | None = None
    client_id: str | None = None
    client_secret: str | None = None
    azure_username: str | None = None
    azure_password: str | None = None
    azure_scope: str | None = None
    azure_ad_token_provider: Callable[[], str] | None = None
    litellm_credential_name: str | None = None
    configurable_clientside_auth_params: "Sequence[str | ConfigurableClientsideParamsCustomAuth] | None" = None
    use_xai_oauth: bool | None = None
    chatgpt_auth_file: str | None = None
    anthropic_auth_type: str | None = None
    github_copilot_auth_type: str | None = None
    github_copilot_host: str | None = None
    github_copilot_app_id: str | int | None = None
    github_copilot_app_installation_id: str | int | None = None
    github_copilot_app_private_key_ref: str | None = None
    github_copilot_app_private_key: str | None = None
    github_copilot_user_session: object | None = None
    token_exchange_endpoint: str | None = None
    token_exchange_profile: str | None = None
    token_exchange_scope: str | None = None
    token_exchange_audience: str | None = None
    oauth_client_credentials: bool | None = None
    oauth_token_url: str | None = None
    oauth_client_id: str | None = None
    oauth_client_secret: str | None = None
    oauth_scope: str | None = None
    fireworks_forward_user_id: bool | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class BedrockBatchConnection:
    # Bedrock rejects these names in request bodies, so register them as LiteLLM-owned
    aws_batch_role_arn: str | None = None
    aws_bedrock_control_plane_endpoint: str | None = None
    s3_bucket_name: str | None = None
    s3_region_name: str | None = None
    s3_endpoint_url: str | None = None
    s3_output_bucket_name: str | None = None
    s3_bucket_owner: str | None = None
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    s3_encryption_key_id: str | None = None
    bedrock_tags: Sequence[Mapping[str, str]] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AnthropicFederationConnection:
    anthropic_federation_rule_id: str | None = None
    anthropic_organization_id: str | None = None
    anthropic_service_account_id: str | None = None
    anthropic_federation_workspace_id: str | None = None
    anthropic_identity_token_file: str | None = None
    anthropic_identity_token: str | None = None
    anthropic_identity_source: str | None = None
    anthropic_issuer_url: str | None = None
    anthropic_issuer_subject: str | None = None
    anthropic_issuer_audience: str | None = None
    anthropic_issuer_ttl_seconds: int | None = None
    anthropic_issuer_signing_key_ref: str | None = None
    anthropic_keycloak_token_url: str | None = None
    anthropic_keycloak_client_id: str | None = None
    anthropic_keycloak_auth_method: str | None = None
    anthropic_keycloak_client_secret_ref: str | None = None
    anthropic_keycloak_scope: str | None = None
    anthropic_disable_workload_identity_federation: bool | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class OpenAIFederationConnection:
    openai_identity_provider_id: str | None = None
    openai_service_account_id: str | None = None
    openai_identity_token_file: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ConnectionSettings:
    provider: ProviderConnection
    bedrock_batch: BedrockBatchConnection
    anthropic_federation: AnthropicFederationConnection
    openai_federation: OpenAIFederationConnection


@dataclass(frozen=True, slots=True, kw_only=True)
class DispatchOptions:
    custom_llm_provider: str | None = None
    azure: bool | None = None
    use_litellm_proxy: bool | None = None
    use_chat_completions_api: bool | None = None
    use_in_pass_through: bool | None = None
    allowed_openai_params: Sequence[str] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class RoutingOptions:
    fallbacks: Sequence[str | Mapping[str, object]] | None = None
    context_window_fallback_dict: Mapping[str, str] | None = None
    num_retries: int | None = None
    retry_policy: "RetryPolicy | Mapping[str, object] | None" = None
    retry_strategy: RetryStrategy | None = None
    routing_strategy: RoutingStrategyName | None = None
    cooldown_time: float | None = None
    allowed_model_region: str | None = None
    enable_tag_filtering: bool | None = None
    fastest_response: bool | None = None
    provider_affinity_header: str | None = None
    search_tool_name: str | None = None
    model_list: "Sequence[DeploymentTypedDict] | None" = None


@dataclass(frozen=True, slots=True, kw_only=True)
class DeploymentOptions:
    model_info: Mapping[str, object] | None = None
    rpm: int | None = None
    tpm: int | None = None
    itpm: int | None = None
    otpm: int | None = None
    rpd: int | None = None
    tpd: int | None = None
    daily_reset_time: str | None = None
    tpm_counts_cached_tokens: bool | None = None
    kubernetes_pod_discovery: bool | None = None
    check_provider_endpoint: bool | None = None
    default_api_key_rpm_limit: int | None = None
    default_api_key_tpm_limit: int | None = None
    max_parallel_requests: int | None = None
    weight: int | None = None
    order: int | None = None
    tag_regex: Sequence[str] | None = None
    max_file_size_mb: float | None = None
    silent_model: str | Sequence[str] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class SpecializedRouterOptions:
    switchyard_router_config: Mapping[str, object] | None = None
    auto_router_config_path: str | None = None
    auto_router_config: str | None = None
    auto_router_default_model: str | None = None
    auto_router_embedding_model: str | None = None
    auto_router_max_input_chars: int | None = None
    auto_router_routing_compression: str | None = None
    auto_router_model_compression: str | None = None
    complexity_router_config: Mapping[str, object] | None = None
    complexity_router_default_model: str | None = None
    adaptive_router_config: Mapping[str, object] | None = None
    adaptive_router_default_model: str | None = None
    quality_router_config: Mapping[str, object] | None = None
    quality_router_default_model: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CachingOptions:
    caching: bool | None = None
    cache: "DynamicCacheControl | None" = None
    allowed_response_cache_overrides: Sequence[str] | None = None
    ttl: float | None = None
    enable_prompt_caching: bool | None = None
    caching_groups: Sequence[Sequence[str]] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CostOptions:
    cost_per_query: float | None = None
    base_model: str | None = None
    max_budget: float | None = None
    budget_duration: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ObservabilityOptions:
    id: str | None = None
    metadata: MutableMapping[str, object] | None = None  # mutable-ok: the router and logging write keys into it
    litellm_metadata: MutableMapping[str, object] | None = None  # mutable-ok: the proxy writes keys into it
    tags: Sequence[str] | None = None
    litellm_trace_id: str | None = None
    litellm_session_id: str | None = None
    litellm_request_debug: bool | None = None
    logger_fn: Callable[[Mapping[str, object]], None] | None = None
    verbose: bool | None = None
    no_log: bool | None = field(default=None, metadata=wire("no-log"))
    log_client_error_tracebacks: bool | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AgenticLoopOptions:
    max_agentic_loops: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class GuardrailOptions:
    guardrails: Sequence[str] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class PromptOptions:
    prompt_id: str | None = None
    prompt_variables: Mapping[str, object] | None = None
    prompt_version: str | None = None
    prompt_environment: str | None = None
    prompt_label: str | None = None
    litellm_system_prompt: str | None = None
    custom_prompt_dict: Mapping[str, object] | None = None
    initial_prompt_value: str | None = None
    roles: Mapping[str, object] | None = None
    final_prompt_value: str | None = None
    bos_token: str | None = None
    eos_token: str | None = None
    hf_model_name: str | None = None
    supports_system_message: bool | None = None
    ensure_alternating_roles: bool | None = None
    user_continue_message: "ChatCompletionUserMessage | None" = None
    assistant_continue_message: "ChatCompletionAssistantMessage | None" = None
    disable_add_transform_inline_image_block: bool | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ResponseOptions:
    merge_reasoning_content_in_choices: bool | None = None
    thought_signature_in_tool_call_id: bool | None = None
    enable_json_schema_validation: bool | None = None
    complete_response: bool | None = None
    keepalive_seconds: float | None = None
    allow_client_keepalive_override: bool | None = None


MAX_CONTROL_INT_DIGITS: Final = 18


def _int_from_decimal_string(value: object) -> object:
    if isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= MAX_CONTROL_INT_DIGITS:
        return int(value)
    return value


def _bool_from_true_false_string(value: object) -> object:
    return value == "true" if value in ("true", "false") else value


@pydantic_dataclass(frozen=True, slots=True, kw_only=True)
class ControlOptions:
    stream_chunk_size: (
        Annotated[
            int,
            BeforeValidator(_int_from_decimal_string),
            Field(strict=True, gt=0, lt=10**MAX_CONTROL_INT_DIGITS),
        ]
        | None
    ) = None
    fake_stream: Annotated[bool, BeforeValidator(_bool_from_true_false_string), Field(strict=True)] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class MockOptions:
    mock_response: "MockResponse | None" = None
    mock_timeout: bool | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class LiteLLMOptions:
    dispatch: DispatchOptions
    routing: RoutingOptions
    deployment: DeploymentOptions
    specialized_routers: SpecializedRouterOptions
    caching: CachingOptions
    cost: CostOptions
    observability: ObservabilityOptions
    agentic_loop: AgenticLoopOptions
    guardrails: GuardrailOptions
    prompt: PromptOptions
    response: ResponseOptions
    control: ControlOptions
    mock: MockOptions


@dataclass(frozen=True, slots=True, kw_only=True)
class CallState:
    litellm_call_id: str | None = None
    completion_call_id: str | None = None
    model_alias_map: Mapping[str, str] | None = None
    data_residency: str | None = None
    litellm_logging_obj: "Logging | None" = None
    preset_cache_key: str | None = None
    cache_key: str | None = None
    stream_response: "Mapping[str, ModelResponse] | None" = None
    parent_otel_span: "Span | None" = None
    context_compaction_state: "CompactionState | None" = field(default=None, metadata=wire("_context_compaction_state"))
    prompt_management_applied: PromptManagement | None = field(
        default=None, metadata=wire(PROMPT_MANAGEMENT_APPLIED_FIELD)
    )
    prompt_template_responses_settings: PromptTemplateResponsesSettings | None = field(
        default=None, metadata=wire(PROMPT_TEMPLATE_RESPONSES_SETTINGS_FIELD)
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class McpHandlerState:
    recursion_guard: bool | None = field(default=None, metadata=wire("_skip_mcp_handler"))
    skip_mcp_handler: bool | None = None
    mcp_handler_context: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class AgenticLoopState:
    headroom_context: "HeadroomRequestContext | None" = field(default=None, metadata=wire("_headroom_request_context"))
    depth: int | None = field(default=None, metadata=wire("_agentic_loop_depth"))
    fingerprints: Sequence[str] | None = field(default=None, metadata=wire("_agentic_loop_fingerprints"))
    api_surface: Literal["chat_completions", "responses"] | None = field(
        default=None, metadata=wire("_agentic_loop_api_surface")
    )
    tool_choice: Mapping[str, object] | None = field(default=None, metadata=wire("_agentic_loop_tool_choice"))
    code_interpreter_active: bool | None = field(default=None, metadata=wire("_code_interpreter_interception_active"))
    code_interpreter_sandbox_key: str | None = field(
        default=None, metadata=wire("_code_interpreter_interception_sandbox_key")
    )
    code_interpreter_session_scoped: bool | None = field(
        default=None, metadata=wire("_code_interpreter_interception_session_scoped")
    )
    code_interpreter_converted_stream: bool | None = field(
        default=None, metadata=wire("_code_interpreter_interception_converted_stream")
    )
    code_interpreter_stream_options: Mapping[str, object] | None = field(
        default=None, metadata=wire("_code_interpreter_interception_stream_options")
    )
    websearch_emit_native_blocks: bool | None = field(
        default=None, metadata=wire("_websearch_interception_emit_native_blocks")
    )
    websearch_converted_stream: bool | None = field(
        default=None, metadata=wire("_websearch_interception_converted_stream")
    )
    websearch_stream_options: Mapping[str, object] | None = field(
        default=None, metadata=wire("_websearch_interception_stream_options")
    )
    headroom_converted_stream: bool | None = field(
        default=None, metadata=wire("_headroom_interception_converted_stream")
    )
    headroom_stream_options: Mapping[str, object] | None = field(
        default=None, metadata=wire("_headroom_interception_stream_options")
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class RouterState:
    weights: "RouterWeights | None" = field(default=None, metadata=wire("_router_weights"))
    encrypted_content_affinity_pinned: bool | None = field(
        default=None, metadata=wire("_encrypted_content_affinity_pinned")
    )
    fallback_depth: int | None = None
    max_fallbacks: int | None = None
    attempted_targets: "AttemptedFallbackTargets | None" = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ProxyRequestState:
    proxy_server_request: Mapping[str, object] | None = None
    secret_fields: "SecretFields | None" = None
    trusted_callback_vars: Mapping[str, str] | None = field(default=None, metadata=wire(TRUSTED_CALLBACK_VARS_FIELD))
    addressed_response_id: str | None = field(default=None, metadata=wire(ADDRESSED_RESPONSE_ID_FIELD))
    addressed_comparison_response_id: str | None = field(
        default=None, metadata=wire(ADDRESSED_COMPARISON_RESPONSE_ID_FIELD)
    )
    strip_stream_usage: bool | None = field(default=None, metadata=wire(STREAM_USAGE_STRIPPED_FIELD))
    stream_usage_injected: bool | None = field(default=None, metadata=wire(STREAM_USAGE_INJECTED_FIELD))
    client_side_timeout: bool | None = None
    client_side_stream_ttft_timeout: bool | None = None
    model_file_id_mapping: Mapping[str, Mapping[str, str]] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class EntrypointState:
    acompletion: bool | None = None
    aembedding: bool | None = None
    aimg_generation: bool | None = None
    atext_completion: bool | None = None
    text_completion: bool | None = None
    allm_passthrough_route: bool | None = None
    async_call: bool | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class InternalState:
    call: CallState
    agentic_loop: AgenticLoopState
    mcp_handler: McpHandlerState
    router: RouterState
    proxy: ProxyRequestState
    entrypoint: EntrypointState


KWARG_ARTIFACTS: Final[tuple[str, ...]] = ("self", "use_client", "model_config", "rust")

LITELLM_OWNED_ROOTS: Final = (ConnectionSettings, LiteLLMOptions, InternalState)


def wire_names(owner: type) -> tuple[str, ...]:
    return tuple(owned.metadata.get(WIRE_NAME, owned.name) for owned in fields(owner))


def owned_wire_names(root: type) -> tuple[str, ...]:
    def names() -> Iterator[str]:
        for leaf in fields(root):
            if not is_dataclass(leaf.type):
                raise TypeError(f"{root.__name__}.{leaf.name} is not a dataclass leaf")
            yield from wire_names(leaf.type)  # pyright: ignore[reportArgumentType]  # Field.type admits str

    return tuple(names())


OWNED_KWARG_NAMES: Final = tuple(chain.from_iterable(owned_wire_names(root) for root in LITELLM_OWNED_ROOTS))
AGENTIC_LOOP_KWARG_NAMES: Final = (*wire_names(AgenticLoopState), *wire_names(AgenticLoopOptions))
BEDROCK_BATCH_KWARG_NAMES: Final = wire_names(BedrockBatchConnection)
MCP_HANDLER_KWARG_NAMES: Final = frozenset(wire_names(McpHandlerState))
