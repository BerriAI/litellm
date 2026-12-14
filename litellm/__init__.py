from __future__ import annotations

import gc as _gc
import sys as _sys
import threading as _threading
from typing import Final as _Final

_gc_paused: _Final = _gc.isenabled() and _threading.active_count() == 1
_gc_thresholds: _Final = _gc.get_threshold()
if _gc_paused:
    _gc.set_threshold(1_000_000, *_gc_thresholds[1:])

from litellm._process_defaults import apply_process_defaults as _apply_process_defaults

_apply_process_defaults()

### INIT VARIABLES #########################
import os

if os.getenv("LITELLM_LAZY_LOADING", "").lower() in ("1", "true", "yes", "on") and os.getenv(
    "LITELLM_DISABLE_LAZY_LOADING", ""
).lower() not in ("1", "true", "yes", "on"):
    from litellm._deferred_packages import defer as _defer_packages

    _defer_packages(frozenset({"openai"}), ("openai.types",))

import threading
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from itertools import groupby
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Final,
    List,
    Literal,
    NamedTuple,
    Optional,
    Tuple,
    Type,
    Union,
    get_args,
    overload,
)

if TYPE_CHECKING:
    from litellm._lazy_imports_typing import *
    from litellm.types.integrations.datadog import DatadogInitParams
    from litellm.types.integrations.newrelic import NewRelicInitParams
from litellm.litellm_core_utils.env_flags import drop_params_env_flag, env_flag

if TYPE_CHECKING:
    from litellm.types.integrations.pointfive import PointFiveInitParams
    from litellm.types.integrations.zerobus import ZerobusInitParams
from litellm._logging import (
    json_logs,
    log_level,
    set_verbose,
    turn_on_debug,
    turn_on_json,
    verbose_logger,
)
from litellm._logging import suppress_startup_output as suppress_startup_output

if TYPE_CHECKING:
    from litellm.integrations.agent_tracing import trace_agent as trace_agent
import re

from litellm.constants import (
    BEDROCK_CONVERSE_MODELS,
    BEDROCK_EMBEDDING_PROVIDERS_LITERAL,
    BEDROCK_INVOKE_PROVIDERS_LITERAL,
    DEFAULT_ALLOWED_FAILS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_FLUSH_INTERVAL_SECONDS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_TOKENS,
    DEFAULT_REPLICATE_POLLING_DELAY_SECONDS,
    DEFAULT_REPLICATE_POLLING_RETRIES,
    DEFAULT_SOFT_BUDGET,
    HUMANLOOP_PROMPT_CACHE_TTL_SECONDS,
    LITELLM_CHAT_PROVIDERS,
    OPENAI_CHAT_COMPLETION_PARAMS,
    OPENAI_FINISH_REASONS,
    REPEATED_STREAMING_CHUNK_LIMIT,
    ROUTER_MAX_FALLBACKS,
    WANDB_MODELS,
    _openai_like_providers,
    bedrock_embedding_models,
    clarifai_models,
    cohere_embedding_models,
    empower_models,
    huggingface_models,
    known_tokenizer_config,
    modelscope_models,
    open_ai_embedding_models,
    openai_compatible_endpoints,
    openai_compatible_providers,
    openai_text_completion_compatible_providers,
    replicate_models,
    request_timeout,
    together_ai_models,
)
from litellm.constants import (
    OPENAI_CHAT_COMPLETION_PARAMS as _openai_completion_params,  # backwards compatibility
)
from litellm.constants import (
    OPENAI_FINISH_REASONS as _openai_finish_reasons,  # backwards compatibility
)
from litellm.constants import (
    request_timeout_explicitly_set as request_timeout_explicitly_set,
)

if TYPE_CHECKING:
    import httpx
    from openai import DefaultAsyncHttpxClient, DefaultHttpxClient


litellm_mode = os.getenv("LITELLM_MODE", "DEV")  # "PRODUCTION", "DEV"


####################################################
if set_verbose:
    turn_on_debug()
####################################################
### Callbacks /Logging / Success / Failure Handlers #####
CALLBACK_TYPES = Union[str, Callable[..., object], "CustomLogger"]  # CustomLogger is lazy-loaded
input_callback: List[CALLBACK_TYPES] = []
success_callback: List[CALLBACK_TYPES] = []
failure_callback: List[CALLBACK_TYPES] = []
service_callback: List[CALLBACK_TYPES] = []
audit_log_callbacks: list[object] = []
batch_line_item_callbacks: Sequence[CALLBACK_TYPES] = ()
_custom_logger_compatible_callbacks_literal = Literal[
    "lago",
    "openmeter",
    "logfire",
    "literalai",
    "litellm_agent",
    "dynamic_rate_limiter",
    "dynamic_rate_limiter_v3",
    "langsmith",
    "prometheus",
    "otel",
    "lens",
    "datadog",
    "datadog_metrics",
    "datadog_llm_observability",
    "galileo",
    "braintrust",
    "arize",
    "arize_phoenix",
    "langtrace",
    "gcs_bucket",
    "azure_storage",
    "opik",
    "argilla",
    "mlflow",
    "langfuse",
    "langfuse_otel",
    "weave_otel",
    "pagerduty",
    "humanloop",
    "azure_sentinel",
    "gcs_pubsub",
    "agentops",
    "anthropic_cache_control_hook",
    "prefix_block_hashes",
    "generic_api",
    "resend_email",
    "sendgrid_email",
    "smtp_email",
    "deepeval",
    "s3_v2",
    "clickhouse",
    "pointfive",
    "zerobus",
    "aws_sqs",
    "vector_store_pre_call_hook",
    "dotprompt",
    "bitbucket",
    "gitlab",
    "cloudzero",
    "focus",
    "mavvrik",
    "vantage",
    "ternary",
    "posthog",
    "levo",
    "compression_interception",
    "newrelic",
    "signoz",
    "mixpanel",
]
cold_storage_custom_logger: Optional[_custom_logger_compatible_callbacks_literal] = None
logged_real_time_event_types: Optional[Union[List[str], Literal["*"]]] = None
_known_custom_logger_compatible_callbacks: List[str] = list(get_args(_custom_logger_compatible_callbacks_literal))
callbacks: List[
    Union[Callable[..., object], str, "CustomLogger"]  # CustomLogger is lazy-loaded
] = []
callback_settings: Dict[str, Dict[str, Any]] = {}
initialized_langfuse_clients: int = 0
langfuse_default_tags: Optional[List[str]] = None
langfuse_enable_update_trace_keys: bool = False
langsmith_batch_size: Optional[int] = None
prometheus_initialize_budget_metrics: Optional[bool] = False
prometheus_latency_buckets: Optional[List[float]] = None
require_auth_for_metrics_endpoint: Optional[bool] = True
argilla_batch_size: Optional[int] = None
datadog_use_v1: Optional[bool] = False  # if you want to use v1 datadog logged payload.
gcs_pub_sub_use_v1: Optional[bool] = False  # if you want to use v1 gcs pubsub logged payload
generic_api_use_v1: Optional[bool] = False  # if you want to use v1 generic api logged payload
argilla_transformation_object: Mapping[str, str] | None = None
_async_input_callback: List[Union[str, Callable[..., object], "CustomLogger"]] = (  # CustomLogger is lazy-loaded
    []
)  # internal variable - async custom callbacks are routed here.
_async_success_callback: List[Union[str, Callable[..., object], "CustomLogger"]] = (  # CustomLogger is lazy-loaded
    []
)  # internal variable - async custom callbacks are routed here.
_async_failure_callback: List[Union[str, Callable[..., object], "CustomLogger"]] = (  # CustomLogger is lazy-loaded
    []
)  # internal variable - async custom callbacks are routed here.
pre_call_rules: List[Callable[..., object]] = []
post_call_rules: List[Callable[..., object]] = []
turn_off_message_logging: Optional[bool] = False
standard_logging_payload_excluded_fields: Optional[List[str]] = (
    None  # Fields to exclude from StandardLoggingPayload before callbacks receive it
)
log_raw_request_response: bool = False
log_client_error_tracebacks: bool = False
log_auth_failure_key_identity: bool = False
request_correlation_in_logs: bool = False
redact_messages_in_exceptions: Optional[bool] = False
redact_user_api_key_info: Optional[bool] = False
# When True (default — preserves historical behavior), the Router appends
# internal config names (model_group, fallback model groups, deployment
# timeouts, fallback failure details) onto exception messages and surfaces
# them to clients via ProxyException.message. Set to False if you do NOT
# want the proxy's internal model_name / fallback wiring visible to clients.
# Deprecation: planned to flip to False (redact by default) in a future
# major release; opt in early with `litellm.expose_router_debug_in_errors
# = False`.
expose_router_debug_in_errors: bool = True
filter_invalid_headers: Optional[bool] = False
add_user_information_to_llm_headers: Optional[bool] = (
    None  # adds user_id, team_id, token hash (params from StandardLoggingMetadata) to request headers
)
overwrite_user_with_key_hash: bool = (
    False  # force the outgoing `user` param to the hashed api key, so providers see a stable, tamper-proof id
)
bedrock_request_metadata_fields: Optional[Sequence[str]] = (
    None  # allow-list of `user_api_key_*` fields (+ `spend_logs_metadata`) sent as Bedrock `requestMetadata`
)
vertex_request_label_fields: Optional[Sequence[str]] = None
bedrock_session_tag_fields: Optional[Sequence[str]] = None
bedrock_session_name_fields: Optional[Sequence[str]] = None
store_audit_logs: bool | None = None
skip_system_message_in_guardrail: bool = False
skip_tool_message_in_guardrail: bool = False
### end of callbacks #############

email: Optional[str] = (
    None  # Not used anymore, will be removed in next MAJOR release - https://github.com/BerriAI/litellm/discussions/648
)
token: Optional[str] = (
    None  # Not used anymore, will be removed in next MAJOR release - https://github.com/BerriAI/litellm/discussions/648
)
max_tokens: int = DEFAULT_MAX_TOKENS  # OpenAI Defaults
drop_params = drop_params_env_flag(os.environ, verbose_logger)
modify_params = env_flag(os.environ, "LITELLM_MODIFY_PARAMS", verbose_logger)
bedrock_neutralize_orphaned_tool_blocks: bool = True
use_chat_completions_url_for_anthropic_messages: bool = bool(
    os.getenv("LITELLM_USE_CHAT_COMPLETIONS_URL_FOR_ANTHROPIC_MESSAGES", False)
)  # When True, routes OpenAI /v1/messages requests to chat/completions instead of the Responses API
anthropic_messages_estimate_initial_input_tokens: bool = False
# When True, strip the OpenAI-flavored `usage.total_tokens` field that
# LiteLLM injects into non-streaming /v1/messages responses, bringing the
# wire response into line with the Anthropic spec (matches the streaming
# SSE path, which already omits total_tokens). Default False to preserve
# backward compatibility for clients that read the LiteLLM-shaped
# `usage.total_tokens` today. Planned to flip to True in a future major
# release; opt in early via Python:
#   `litellm.strip_anthropic_total_tokens = True`
# Or via `litellm_settings.strip_anthropic_total_tokens: true` in
# config.yaml.
strip_anthropic_total_tokens: bool = False
anthropic_sse_ping_interval_seconds: float = 15.0
sse_keepalive_ping_interval_seconds: float | None = None
route_all_chat_openai_to_responses: bool = (
    os.getenv("LITELLM_ROUTE_ALL_CHAT_OPENAI_TO_RESPONSES", "false").lower() == "true"
)  # When True, routes all OpenAI /chat/completions requests through the Responses API bridge
# When True, Gemini/Vertex Live setup is deferred until client `session.update`.
# Default False preserves historical behavior (auto-send setup on connect).
gemini_live_defer_setup: bool = os.getenv("LITELLM_GEMINI_LIVE_DEFER_SETUP", "false").lower() == "true"
retry = True
### AUTH ###
api_key: Optional[str] = None
openai_key: Optional[str] = None
groq_key: Optional[str] = None
gigachat_key: Optional[str] = None
xai_key: Optional[str] = None
databricks_key: Optional[str] = None
openai_like_key: Optional[str] = None
azure_key: Optional[str] = None
anthropic_key: Optional[str] = None
replicate_key: Optional[str] = None
bytez_key: Optional[str] = None
gdc_key: Optional[str] = None
gdc_api_base: Optional[str] = None
cohere_key: Optional[str] = None
infinity_key: Optional[str] = None
clarifai_key: Optional[str] = None
maritalk_key: Optional[str] = None
ai21_key: Optional[str] = None
ollama_key: Optional[str] = None
openrouter_key: Optional[str] = None
datarobot_key: Optional[str] = None
predibase_key: Optional[str] = None
huggingface_key: Optional[str] = None
vertex_project: Optional[str] = None
vertex_location: Optional[str] = None
predibase_tenant_id: Optional[str] = None
togetherai_api_key: Optional[str] = None
cloudflare_api_key: Optional[str] = None
vercel_ai_gateway_key: Optional[str] = None
baseten_key: Optional[str] = None
llama_api_key: Optional[str] = None
aleph_alpha_key: Optional[str] = None
nlp_cloud_key: Optional[str] = None
novita_api_key: Optional[str] = None
snowflake_key: Optional[str] = None
gradient_ai_api_key: Optional[str] = None
nebius_key: Optional[str] = None
wandb_key: Optional[str] = None
heroku_key: Optional[str] = None
cometapi_key: Optional[str] = None
ovhcloud_key: Optional[str] = None
lemonade_key: Optional[str] = None
sap_service_key: Optional[str] = None
amazon_nova_api_key: Optional[str] = None
inception_key: Optional[str] = None
common_cloud_provider_auth_params: dict[str, list[str]] = {
    "params": ["project", "region_name", "token"],
    "providers": ["vertex_ai", "bedrock", "watsonx", "azure", "vertex_ai_beta"],
}
use_litellm_proxy: bool = False  # when True, requests will be sent to the specified litellm proxy endpoint
use_client: bool = False
ssl_verify: Union[str, bool] = True
ssl_security_level: Optional[str] = None
ssl_certificate: Optional[str] = None
user_url_validation: bool = True
user_url_allowed_hosts: List[str] = []
provider_url_destination_allowed_hosts: List[str] = []
#: "override" (default) or "additive": whether a key or team destination replaces
#: the operator's exporter for that backend or exports alongside it.
otel_tenant_destination_mode: str | None = None
ssl_ecdh_curve: Optional[str] = None  # Set to 'X25519' to disable PQC and improve performance
disable_streaming_logging: bool = False
disable_token_counter: bool = False
disable_add_transform_inline_image_block: bool = False
disable_add_user_agent_to_request_tags: bool = False
disable_anthropic_gemini_context_caching_transform: bool = False
enable_anthropic_prompt_caching: bool = os.getenv("LITELLM_ENABLE_ANTHROPIC_PROMPT_CACHING", "false").lower() == "true"
_anthropic_prompt_caching_ttl_env: Optional[str] = os.getenv("LITELLM_ANTHROPIC_PROMPT_CACHING_TTL")
anthropic_prompt_caching_ttl: Optional[Literal["5m", "1h"]] = (
    "1h" if _anthropic_prompt_caching_ttl_env == "1h" else "5m" if _anthropic_prompt_caching_ttl_env == "5m" else None
)
openai_system_messages_first: bool = False
disable_vertex_batch_output_transformation: bool = False
extra_spend_tag_headers: Optional[List[str]] = None
in_memory_llm_clients_cache: "LLMClientCache"
safe_memory_mode: bool = False
enable_azure_ad_token_refresh: Optional[bool] = False
# Proxy Authentication - auto-obtain/refresh OAuth2/JWT tokens for LiteLLM Proxy
proxy_auth: _ProxyAuthHandlerType | None = None
### DEFAULT AZURE API VERSION ###
AZURE_DEFAULT_API_VERSION = "2025-02-01-preview"  # this is updated to the latest
### DEFAULT WATSONX API VERSION ###
WATSONX_DEFAULT_API_VERSION = "2024-03-13"
### COHERE EMBEDDINGS DEFAULT TYPE ###
COHERE_DEFAULT_EMBEDDING_INPUT_TYPE: "COHERE_EMBEDDING_INPUT_TYPES" = "search_document"
### CREDENTIALS ###
credential_list: List["CredentialItem"] = []
### GUARDRAILS ###
llamaguard_model_name: Optional[str] = None
openai_moderations_model_name: Optional[str] = None
presidio_ad_hoc_recognizers: Optional[str] = None
google_moderation_confidence_threshold: Optional[float] = None
llamaguard_unsafe_content_categories: Optional[str] = None
blocked_user_list: Optional[Union[str, List]] = None
banned_keywords_list: Optional[Union[str, List]] = None
llm_guard_mode: Literal["all", "key-specific", "request-specific"] = "all"
guardrail_name_config_map: Dict[str, GuardrailItem] = {}
include_cost_in_streaming_usage: bool = False
reasoning_auto_summary: bool = False
reasoning_effort_rounding: Literal["up", "down"] = "up"
### PROMPTS ####
if TYPE_CHECKING:
    from litellm.types.prompts.init_prompts import PromptSpec

prompt_name_config_map: Dict[str, PromptSpec] = {}

##################
### PREVIEW FEATURES ###
enable_preview_features: bool = False
return_response_headers: bool = False  # get response headers from LLM Api providers - example x-remaining-requests,
enable_json_schema_validation: bool = False
enable_model_config_credential_overrides: bool = False
enable_key_alias_format_validation: bool = (
    False  # opt-in validation of key_alias format on /key/generate and /key/update
)
key_alias_pattern: str | None = None
enable_gemini_default_thinking_level_low: bool = (
    False  # opt-in: force thinkingLevel low/minimal for Gemini 3 thinking param mapping
)
gemini_include_thoughts_default: bool = True
####################
logging: bool = True
enable_loadbalancing_on_batch_endpoints: Optional[bool] = None
require_managed_files: bool = False  # proxy only - require target_model_names on POST /v1/files
enable_caching_on_provider_specific_optional_params: bool = (
    False  # feature-flag for caching on optional params - e.g. 'top_k'
)
caching_with_models: bool = False  # # Not used anymore, will be removed in next MAJOR release - https://github.com/BerriAI/litellm/discussions/648
cache: Optional["Cache"] = None  # cache object <- use this - https://docs.litellm.ai/docs/caching
default_in_memory_ttl: Optional[float] = None
default_redis_ttl: Optional[float] = None
default_redis_batch_cache_expiry: Optional[float] = None
model_alias_map: Dict[str, str] = {}
model_group_settings: Optional["ModelGroupSettings"] = None
max_budget: float = 0.0  # set the max budget across all providers
budget_exceeded_status_code: int = 422  # set to 429 to restore the pre-422 budget_exceeded response code
budget_duration: Optional[str] = (
    None  # proxy only - resets budget after fixed duration. You can set duration as seconds ("30s"), minutes ("30m"), hours ("30h"), days ("30d").
)
default_soft_budget: float = DEFAULT_SOFT_BUDGET  # by default all litellm proxy keys have a soft budget of 50.0
budget_exceeded_throttle_percentage: Optional[float] = None
forward_traceparent_to_llm_provider: bool = False


_current_cost = 0.0  # private variable, used if max budget is set
error_logs: Dict = {}
add_function_to_prompt: bool = (
    False  # if function calling not supported by api, append function call details to system prompt
)
client_session: Optional[Union[httpx.Client, DefaultHttpxClient]] = None
aclient_session: Optional[Union[httpx.AsyncClient, DefaultAsyncHttpxClient]] = None
model_fallbacks: Optional[List] = None  # Deprecated for 'litellm.fallbacks'
model_cost_map_url: str = os.getenv(
    "LITELLM_MODEL_COST_MAP_URL",
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json",
)
blog_posts_url: str = os.getenv(
    "LITELLM_BLOG_POSTS_URL",
    "https://docs.litellm.ai/blog/rss.xml",
)
anthropic_beta_headers_url: str = os.getenv(
    "LITELLM_ANTHROPIC_BETA_HEADERS_URL",
    "https://raw.githubusercontent.com/BerriAI/litellm/main/litellm/anthropic_beta_headers_config.json",
)
autorouter_presets_url: str = os.getenv(
    "LITELLM_AUTOROUTER_PRESETS_URL",
    "https://raw.githubusercontent.com/BerriAI/litellm/main/litellm/proxy/public_endpoints/autorouter_presets.json",
)
suppress_debug_info: bool = False
include_litellm_headers: bool = True
dynamodb_table_name: Optional[str] = None
s3_callback_params: Optional[Dict] = None
s3_audit_callback_params: Optional[Dict] = None
datadog_llm_observability_params: Optional[Union[DatadogLLMObsInitParams, Dict]] = None
datadog_params: Optional[Union[DatadogInitParams, Dict]] = None
newrelic_params: Optional[Union[NewRelicInitParams, Dict]] = None
pointfive_params: Optional[Union[PointFiveInitParams, Mapping[str, object]]] = None
zerobus_params: Optional[Union[ZerobusInitParams, Mapping[str, object]]] = None
aws_sqs_callback_params: Optional[Dict] = None
generic_logger_headers: Optional[Dict] = None
default_key_generate_params: Optional[Dict] = None
default_key_max_budget_alert_emails: Optional[Dict[str, list]] = None
upperbound_key_generate_params: Optional[LiteLLM_UpperboundKeyGenerateParams] = None
key_generation_settings: Optional["StandardKeyGenerationConfig"] = None
default_internal_user_params: Optional[Dict] = None
default_team_params: Optional[Union[DefaultTeamSSOParams, Dict]] = None
default_team_settings: Optional[List] = None
max_user_budget: Optional[float] = None
default_max_internal_user_budget: Optional[float] = None
max_internal_user_budget: Optional[float] = None
max_ui_session_budget: Optional[float] = (
    1.0  # USD budget for each dashboard login session (playground, test connection)
)
internal_user_budget_duration: Optional[str] = None
budget_rollover: bool = False  # carry spend beyond max_budget into the next window instead of zeroing it
tag_budget_config: Optional[Dict[str, "BudgetConfig"]] = None
max_end_user_budget: Optional[float] = None
max_end_user_budget_id: Optional[str] = None
# When True, end-user IDs extracted from requests are validated against
# LiteLLM_EndUserTable / LiteLLM_UserTable. Values that do not resolve to a
# known row are dropped before reaching spend logs. Defaults to False for
# backwards compatibility — arbitrary client-supplied identifiers still
# pass through unchanged.
validate_end_user_id_in_db: bool = False
block_requests_for_models_without_pricing: bool = False
price_subscriptions_at_api_rates: bool = False
personal_key_model_access_from_teams: bool = False
disable_end_user_cost_tracking: Optional[bool] = None
disable_end_user_cost_tracking_prometheus_only: Optional[bool] = None
enable_end_user_cost_tracking_prometheus_only: Optional[bool] = None
custom_prometheus_metadata_labels: List[str] = []
custom_prometheus_tags: List[str] = []
prometheus_metrics_config: Optional[List] = None
prometheus_exclude_metrics: Optional[List[str]] = None
prometheus_exclude_labels: Optional[List[str]] = None
prometheus_guardrail_action_include_labels: Optional[Sequence[str]] = None
prometheus_emit_stream_label: bool = False
prometheus_emit_input_sequence_length_label: bool = False
prometheus_deployment_and_latency_caller_identity: Literal[
    "api_key_alias",
    "user_email",
    "both",
] = "api_key_alias"
# Opt-in: emit `rate_limit_category` and `rate_limit_type` labels on
# `litellm_proxy_failed_requests_metric`. Off by default to preserve the
# pre-unification label set so existing dashboards / recording rules keyed on
# that metric keep matching after upgrade. Enable when downstream consumers
# are ready to split 429s by source (vendor vs. litellm) and dimension
# (RPM/TPM/concurrent/budget).
prometheus_emit_rate_limit_labels: bool = False
prometheus_user_budget_label_include_email_alias: bool = False
prometheus_end_user_metrics_max_series_per_metric: Optional[int] = 10000
prometheus_end_user_metrics_ttl_seconds: Optional[float] = 3600.0
prometheus_end_user_metrics_cleanup_interval_seconds: Optional[float] = 60.0
prometheus_metrics_max_series_per_metric: Optional[int] = None
prometheus_metrics_ttl_seconds: Optional[float] = None
prometheus_metrics_cleanup_interval_seconds: Optional[float] = 60.0
disable_add_prefix_to_prompt: bool = False  # used by anthropic, to disable adding prefix to prompt
disable_copilot_system_to_assistant: bool = False  # If false (default), converts all 'system' role messages to 'assistant' for GitHub Copilot compatibility. Set to true to disable this behavior.
force_redis_hash_tag_grouping: bool = False
public_mcp_servers: Optional[List[str]] = None
public_mcp_hub_strict_whitelist: bool = True
public_model_groups: Optional[List[str]] = None
public_skills_index: bool = False
public_agent_groups: Optional[List[str]] = None
agent_search_embedding_model: Optional[str] = None
mcp_tool_search: Optional[Mapping[str, object]] = None
skill_search_embedding_model: Optional[str] = None
# Supports both old format (Dict[str, str]) and new format (Dict[str, Dict[str, Any]])
# New format: { "displayName": { "url": "...", "index": 0 } }
# Old format: { "displayName": "url" } (for backward compatibility)
public_model_groups_links: dict[str, str | dict[str, object]] = {}
#### REQUEST PRIORITIZATION #######
priority_reservation: Optional[Dict[str, Union[float, "PriorityReservationDict"]]] = None
if TYPE_CHECKING:
    from .harness.evaluation import (
        AgentInput as AgentInput,
    )
    from .harness.evaluation import (
        AgentOutput as AgentOutput,
    )
    from .harness.evaluation import (
        CheckResult as CheckResult,
    )
    from .harness.evaluation import (
        CommandCheck as CommandCheck,
    )
    from .harness.evaluation import (
        EvalAgent as EvalAgent,
    )
    from .harness.evaluation import (
        EvalCheck as EvalCheck,
    )
    from .harness.evaluation import (
        EvalOutput as EvalOutput,
    )
    from .harness.evaluation import (
        EvalRun as EvalRun,
    )
    from .harness.evaluation import (
        EvalScorecard as EvalScorecard,
    )
    from .harness.evaluation import (
        EvalStatus as EvalStatus,
    )
    from .harness.evaluation import (
        EvalSummary as EvalSummary,
    )
    from .harness.evaluation import (
        EvalTarget as EvalTarget,
    )
    from .harness.evaluation import (
        EvalTask as EvalTask,
    )
    from .harness.evaluation import (
        JudgeCheck as JudgeCheck,
    )
    from .harness.evaluation import (
        PredicateCheck as PredicateCheck,
    )
    from .harness.evaluation import (
        aagent_eval as aagent_eval,
    )
    from .harness.evaluation import (
        aagent_eval_attempt as aagent_eval_attempt,
    )
    from .harness.evaluation import (
        agent_eval as agent_eval,
    )

    priority_reservation_settings: Optional["PriorityReservationSettings"] = None
    global_prompt_directory: str | None = None


######## Networking Settings ########
use_aiohttp_transport: bool = True  # Older variable, aiohttp is now the default. use disable_aiohttp_transport instead.
aiohttp_trust_env: bool = False  # set to true to use HTTP_ Proxy settings
disable_aiohttp_transport: bool = False  # Set this to true to use httpx instead
disable_aiohttp_trust_env: bool = False  # When False, aiohttp will respect HTTP(S)_PROXY env vars
force_ipv4: bool = False  # when True, litellm will force ipv4 for all LLM requests. Some users have seen httpx ConnectionError when using ipv6.
http2: bool | None = None
network_mock: bool = False  # When True, use mock transport — no real network calls

####### STOP SEQUENCE LIMIT #######
disable_stop_sequence_limit: bool = False  # when True, stop sequence limit is disabled

#### RETRIES ####
num_retries: Optional[int] = None  # per model endpoint
max_fallbacks: Optional[int] = None
default_fallbacks: Optional[List] = None
fallbacks: Optional[List] = None
context_window_fallbacks: Optional[List] = None
content_policy_fallbacks: Optional[List] = None
allowed_fails: int = 3
allow_dynamic_callback_disabling: bool = True
num_retries_per_request: Optional[int] = None  # for the request overall (incl. fallbacks + model retries)
####### SECRET MANAGERS #####################
secret_manager_client: object | None = (
    None  # list of instantiated key management clients - e.g. azure kv, infisical, etc.
)
_google_kms_resource_name: Optional[str] = None
_key_management_system: Optional["KeyManagementSystem"] = None
#### PII MASKING ####
output_parse_pii: bool = False
#############################################
from litellm.litellm_core_utils.get_model_cost_map import (
    get_model_cost_map as get_model_cost_map,
)
from litellm.litellm_core_utils.get_model_cost_map import (
    load_model_cost_map_for_import,
    mark_litellm_import_complete,
)
from litellm.litellm_core_utils.model_retirement import is_hidden_as_retired

model_cost = load_model_cost_map_for_import(model_cost_map_url)
cost_discount_config: Dict[str, float] = {}  # Provider-specific cost discounts {"vertex_ai": 0.05} = 5% discount
apply_search_free_tier: bool = False
cost_margin_config: Dict[
    str, Union[float, Dict[str, float]]
] = {}  # Provider-specific or global cost margins. Examples:
# Percentage: {"openai": 0.10} = 10% margin
# Fixed: {"openai": {"fixed_amount": 0.001}} = $0.001 per request
# Global: {"global": 0.05} = 5% global margin on all providers
# Combined: {"vertex_ai": {"percentage": 0.08, "fixed_amount": 0.0005}}
custom_prompt_dict: Dict[str, dict] = {}
check_provider_endpoint = False


####### THREAD-SPECIFIC DATA ####################
class MyLocal(threading.local):
    def __init__(self):
        self.user = "Hello World"


_thread_context = MyLocal()


def identify(event_details):
    # Store user in thread local data
    if "user" in event_details:
        _thread_context.user = event_details["user"]


####### ADDITIONAL PARAMS ################### configurable params if you use proxy models like Helicone, map spend to org id, etc.
api_base: Optional[str] = None
headers = None
api_version: Optional[str] = None
organization = None
project = None
config_path = None
vertex_ai_safety_settings: Optional[dict] = None

####### COMPLETION MODELS ###################
from typing import Set

open_ai_chat_completion_models: Set[str] = set()
open_ai_text_completion_models: Set[str] = set()
cohere_models: Set[str] = set()
cohere_chat_models: Set[str] = set()
mistral_chat_models: Set[str] = set()
text_completion_codestral_models: Set[str] = set()
text_completion_inception_models: Set[str] = set()
anthropic_models: Set[str] = set()
openrouter_models: Set[str] = set()
datarobot_models: Set[str] = set()
vertex_language_models: Set[str] = set()
vertex_vision_models: Set[str] = set()
vertex_chat_models: Set[str] = set()
vertex_code_chat_models: Set[str] = set()
vertex_ai_image_models: Set[str] = set()
vertex_ai_video_models: Set[str] = set()
vertex_text_models: Set[str] = set()
vertex_code_text_models: Set[str] = set()
vertex_embedding_models: Set[str] = set()
vertex_anthropic_models: Set[str] = set()
vertex_llama3_models: Set[str] = set()
vertex_deepseek_models: Set[str] = set()
vertex_ai_ai21_models: Set[str] = set()
vertex_mistral_models: Set[str] = set()
vertex_openai_models: Set[str] = set()
vertex_minimax_models: Set[str] = set()
vertex_moonshot_models: Set[str] = set()
vertex_zai_models: Set[str] = set()
vertex_qwen_models: Final[Set[str]] = set()
vertex_ai_models: Final[Set[str]] = set()
ai21_models: Set[str] = set()
ai21_chat_models: Set[str] = set()
nlp_cloud_models: Set[str] = set()
aleph_alpha_models: Set[str] = set()
bedrock_models: Set[str] = set()
bedrock_converse_models: Set[str] = set(BEDROCK_CONVERSE_MODELS)
fal_ai_models: Set[str] = set()
fireworks_ai_models: Set[str] = set()
baseten_models: Set[str] = set()
fireworks_ai_embedding_models: Set[str] = set()
deepinfra_models: Set[str] = set()
clf_ai_gateway_models: set[str] = set()  # mutable-ok: filled at import like sibling sets
perplexity_models: Set[str] = set()
watsonx_models: Set[str] = set()
gemini_models: Set[str] = set()
xai_models: Set[str] = set()
zai_models: Set[str] = set()
bigmodel_models: Final[set[str]] = set()  # mutable-ok: provider registry is populated and extended at runtime
deepseek_models: Set[str] = set()
tencent_models: Set[str] = set()
runwayml_models: Set[str] = set()
azure_ai_models: Set[str] = set()
jina_ai_models: Set[str] = set()
voyage_models: Set[str] = set()
infinity_models: Set[str] = set()
heroku_models: Set[str] = set()
databricks_models: Set[str] = set()
cloudflare_models: Set[str] = set()
codestral_models: Set[str] = set()
friendliai_models: Set[str] = set()
featherless_ai_models: Set[str] = set()
palm_models: Set[str] = set()
groq_models: Set[str] = set()
azure_models: Set[str] = set()
azure_anthropic_models: Set[str] = set()
azure_text_models: Set[str] = set()
anyscale_models: Set[str] = set()
cerebras_models: Set[str] = set()
nadir_models: Set[str] = set()
galadriel_models: Set[str] = set()
nvidia_nim_models: Set[str] = set()
nvidia_riva_models: Set[str] = set()
gnani_models: Final[set[str]] = set()  # mutable-ok: price reloads add keys to this registry in place
soniox_models: Set[str] = set()
zoom_ai_models: Final[set[str]] = set()  # mutable-ok: price reloads add keys to this registry in place
sambanova_models: Set[str] = set()
scaledown_models: Final[Set[str]] = set()  # Price reloads update this registry through existing references.
sambanova_embedding_models: Set[str] = set()
novita_models: Set[str] = set()
assemblyai_models: Set[str] = set()
snowflake_models: Set[str] = set()
gradient_ai_models: Set[str] = set()
llama_models: Set[str] = set()
nscale_models: Set[str] = set()
nebius_models: Set[str] = set()
nebius_embedding_models: Set[str] = set()
aiml_models: Set[str] = set()
deepgram_models: Set[str] = set()
elevenlabs_models: Set[str] = set()
gradium_models: Final[set[str]] = set()  # mutable-ok: filled from the cost map at import time
dashscope_models: Set[str] = set()
qwencloud_models: Set[str] = set()
qwen_ai_platform_models: Set[str] = set()
moonshot_models: Set[str] = set()
publicai_models: Set[str] = set()
darkbloom_models: Set[str] = set()
openinfer_models: Final[Set[str]] = set()
kyma_models: Final[set[str]] = set()  # mutable-ok: populated when the shared model catalog loads
streamlake_models: Final[Set[str]] = set()
resetdata_models: Final[set[str]] = set()  # mutable-ok: populated when the shared model catalog loads
wally_models: Final[Set[str]] = set()
huawei_maas_models: Final[Set[str]] = set()
lyceum_models: Final[set[str]] = set()  # mutable-ok: populated when the shared model catalog loads
zerogpu_models: Final[Set[str]] = set()
v0_models: Set[str] = set()
vispark_models: Final[Set[str]] = set()
morph_models: Set[str] = set()
opencode_go_models: Final[set[str]] = set()  # mutable-ok: populated when the shared model catalog loads
lambda_ai_models: Set[str] = set()
inception_models: Set[str] = set()
hyperbolic_models: Set[str] = set()
black_forest_labs_models: Set[str] = set()
recraft_models: Set[str] = set()
cometapi_models: Set[str] = set()
oci_models: Set[str] = set()
vercel_ai_gateway_models: Set[str] = set()
edenai_models: Set[str] = set()
volcengine_models: Set[str] = set()
wandb_models: Set[str] = set(WANDB_MODELS)
ovhcloud_models: Set[str] = set()
ovhcloud_embedding_models: Set[str] = set()
lemonade_models: Set[str] = set()
docker_model_runner_models: Set[str] = set()
amazon_nova_models: Set[str] = set()
stability_models: Set[str] = set()
github_copilot_models: Set[str] = set()
microsoft_365_copilot_models: Set[str] = set()
chatgpt_models: Set[str] = set()
minimax_models: Set[str] = set()
aws_polly_models: Set[str] = set()
transcribe_models: Set[str] = set()
gigachat_models: Set[str] = set()
llamagate_models: Set[str] = set()
coralbricks_models: Set[str] = set()
perplexity_orchestrator_models: Final[set[str]] = set()  # mutable-ok: populated when the shared model catalog loads
aiand_models: Set[str] = set()
reducto_models: Set[str] = set()
nace_models: Final[set[str]] = set()  # mutable-ok: populated when the shared model catalog loads
bedrock_mantle_models: Set[str] = set()


def is_bedrock_pricing_only_model(key: str) -> bool:
    """
    Excludes keys with the pattern 'bedrock/<region>/<model>'. These are in the model_prices_and_context_window.json file for pricing purposes only.

    Args:
        key (str): A key to filter.

    Returns:
        bool: True if the key matches the Bedrock pattern, False otherwise.
    """
    # Regex to match 'bedrock/<region>/<model>'
    bedrock_pattern: Final = re.compile(r"^bedrock/[a-zA-Z0-9_-]+/.+$")

    if "month-commitment" in key:
        return True

    is_match: Final = bedrock_pattern.match(key)
    return is_match is not None


def is_openai_finetune_model(key: str) -> bool:
    """
    Excludes model cost keys with the pattern 'ft:<model>'. These are in the model_prices_and_context_window.json file for pricing purposes only.

    Args:
        key (str): A key to filter.

    Returns:
        bool: True if the key matches the OpenAI finetune pattern, False otherwise.
    """
    return key.startswith("ft:") and not key.count(":") > 1


_AI21_CHAT_MODELS: Final = "ai21/chat"


def _provider_model_sets() -> Mapping[str, set[str]]:  # mutable-ok: live provider sets, edited in place
    return MappingProxyType(
        {
            "openai": open_ai_chat_completion_models,
            "text-completion-openai": open_ai_text_completion_models,
            "azure_text": azure_text_models,
            "cohere": cohere_models,
            "cohere_chat": cohere_chat_models,
            "mistral": mistral_chat_models,
            "anthropic": anthropic_models,
            "empower": empower_models,
            "openrouter": openrouter_models,
            "vercel_ai_gateway": vercel_ai_gateway_models,
            "edenai": edenai_models,
            "datarobot": datarobot_models,
            "vertex_ai-text-models": vertex_text_models,
            "vertex_ai-code-text-models": vertex_code_text_models,
            "vertex_ai-language-models": vertex_language_models,
            "vertex_ai-vision-models": vertex_vision_models,
            "vertex_ai-chat-models": vertex_chat_models,
            "vertex_ai-code-chat-models": vertex_code_chat_models,
            "vertex_ai-embedding-models": vertex_embedding_models,
            "vertex_ai-anthropic_models": vertex_anthropic_models,
            "vertex_ai-llama_models": vertex_llama3_models,
            "vertex_ai-deepseek_models": vertex_deepseek_models,
            "vertex_ai-mistral_models": vertex_mistral_models,
            "vertex_ai-ai21_models": vertex_ai_ai21_models,
            "vertex_ai-image-models": vertex_ai_image_models,
            "vertex_ai-video-models": vertex_ai_video_models,
            "vertex_ai-openai_models": vertex_openai_models,
            "vertex_ai-minimax_models": vertex_minimax_models,
            "vertex_ai-moonshot_models": vertex_moonshot_models,
            "vertex_ai-zai_models": vertex_zai_models,
            "vertex_ai-qwen_models": vertex_qwen_models,
            "vertex_ai": vertex_ai_models,
            "ai21": ai21_models,
            _AI21_CHAT_MODELS: ai21_chat_models,
            "nlp_cloud": nlp_cloud_models,
            "aleph_alpha": aleph_alpha_models,
            "bedrock": bedrock_models,
            "bedrock_converse": bedrock_converse_models,
            "deepinfra": deepinfra_models,
            "clf_ai_gateway": clf_ai_gateway_models,
            "perplexity": perplexity_models,
            "watsonx": watsonx_models,
            "gemini": gemini_models,
            "fireworks_ai": fireworks_ai_models,
            "together_ai": together_ai_models,
            "baseten": baseten_models,
            "fireworks_ai-embedding-models": fireworks_ai_embedding_models,
            "text-completion-codestral": text_completion_codestral_models,
            "text-completion-inception": text_completion_inception_models,
            "xai": xai_models,
            "zai": zai_models,
            "bigmodel": bigmodel_models,
            "fal_ai": fal_ai_models,
            "deepseek": deepseek_models,
            "tencent": tencent_models,
            "runwayml": runwayml_models,
            "meta_llama": llama_models,
            "nscale": nscale_models,
            "azure_ai": azure_ai_models,
            "voyage": voyage_models,
            "infinity": infinity_models,
            "databricks": databricks_models,
            "cloudflare": cloudflare_models,
            "codestral": codestral_models,
            "friendliai": friendliai_models,
            "palm": palm_models,
            "groq": groq_models,
            "azure": azure_models,
            "azure_anthropic": azure_anthropic_models,
            "anyscale": anyscale_models,
            "cerebras": cerebras_models,
            "nadir": nadir_models,
            "galadriel": galadriel_models,
            "nvidia_nim": nvidia_nim_models,
            "nvidia_riva": nvidia_riva_models,
            "gnani": gnani_models,
            "soniox": soniox_models,
            "zoom_ai": zoom_ai_models,
            "sambanova": sambanova_models,
            "scaledown": scaledown_models,
            "sambanova-embedding-models": sambanova_embedding_models,
            "novita": novita_models,
            "nebius-chat-models": nebius_models,
            "nebius-embedding-models": nebius_embedding_models,
            "aiml": aiml_models,
            "assemblyai": assemblyai_models,
            "jina_ai": jina_ai_models,
            "snowflake": snowflake_models,
            "gradient_ai": gradient_ai_models,
            "featherless_ai": featherless_ai_models,
            "deepgram": deepgram_models,
            "elevenlabs": elevenlabs_models,
            "gradium": gradium_models,
            "heroku": heroku_models,
            "dashscope": dashscope_models,
            "qwencloud": qwencloud_models,
            "qwen_ai_platform": qwen_ai_platform_models,
            "modelscope": modelscope_models,
            "moonshot": moonshot_models,
            "publicai": publicai_models,
            "darkbloom": darkbloom_models,
            "openinfer": openinfer_models,
            "kyma": kyma_models,
            "streamlake": streamlake_models,
            "resetdata": resetdata_models,
            "wally": wally_models,
            "huawei_maas": huawei_maas_models,
            "lyceum": lyceum_models,
            "zerogpu": zerogpu_models,
            "v0": v0_models,
            "vispark": vispark_models,
            "morph": morph_models,
            "opencode_go": opencode_go_models,
            "lambda_ai": lambda_ai_models,
            "inception": inception_models,
            "hyperbolic": hyperbolic_models,
            "black_forest_labs": black_forest_labs_models,
            "recraft": recraft_models,
            "cometapi": cometapi_models,
            "oci": oci_models,
            "volcengine": volcengine_models,
            "wandb": wandb_models,
            "ovhcloud": ovhcloud_models,
            "ovhcloud-embedding-models": ovhcloud_embedding_models,
            "lemonade": lemonade_models,
            "docker_model_runner": docker_model_runner_models,
            "amazon_nova": amazon_nova_models,
            "stability": stability_models,
            "github_copilot": github_copilot_models,
            "microsoft_365_copilot": microsoft_365_copilot_models,
            "chatgpt": chatgpt_models,
            "minimax": minimax_models,
            "aws_polly": aws_polly_models,
            "transcribe": transcribe_models,
            "gigachat": gigachat_models,
            "llamagate": llamagate_models,
            "coralbricks": coralbricks_models,
            "perplexity_orchestrator": perplexity_orchestrator_models,
            "aiand": aiand_models,
            "reducto": reducto_models,
            "nace": nace_models,
            "bedrock_mantle": bedrock_mantle_models,
        }
    )


_PROVIDER_MODEL_LISTINGS: Final = frozenset(_provider_model_sets())

_PROVIDERS_KEYED_UNDER_VERTEX_AI: Final = frozenset(
    {
        "vertex_ai",
        "vertex_ai-ai21_models",
        "vertex_ai-anthropic_models",
        "vertex_ai-deepseek_models",
        "vertex_ai-image-models",
        "vertex_ai-llama_models",
        "vertex_ai-minimax_models",
        "vertex_ai-mistral_models",
        "vertex_ai-moonshot_models",
        "vertex_ai-openai_models",
        "vertex_ai-qwen_models",
        "vertex_ai-video-models",
        "vertex_ai-zai_models",
    }
)


class _ProviderModel(NamedTuple):
    """Where one cost map row puts its model in the provider model sets, `retired` when it takes the name out"""

    listing: str
    name: str
    retired: bool


def _is_a_model_of(listing: str, key: str, value: Mapping[str, object]) -> bool:
    match listing:
        case "openai":
            return not is_openai_finetune_model(key)
        case "bedrock":
            return value.get("mode") != "guardrail" and not is_bedrock_pricing_only_model(key)
        case "bedrock_converse":
            return not is_bedrock_pricing_only_model(key)
        # the "-to-" and default keys price requests by model size, they name no model
        case "fireworks_ai":
            return "-to-" not in key and "fireworks-ai-default" not in key
        case "fireworks_ai-embedding-models":
            return "-to-" not in key
        case "together_ai":
            return not key.startswith("together-ai-")
        case "nace":
            return value.get("mode") == "ocr"
        case _:
            return True


def _provider_model(key: str, value: Mapping[str, object]) -> _ProviderModel | None:
    provider: Final = value.get("litellm_provider")
    listing: Final = _AI21_CHAT_MODELS if provider == "ai21" and value.get("mode") == "chat" else provider
    if not isinstance(listing, str) or listing not in _PROVIDER_MODEL_LISTINGS:
        return None
    retired: Final = is_hidden_as_retired(value)
    if not retired and not _is_a_model_of(listing, key, value):
        return None
    name: Final = key.removeprefix("vertex_ai/") if listing in _PROVIDERS_KEYED_UNDER_VERTEX_AI else key
    return _ProviderModel(listing, name, retired)


def _names_by_listing(models: Iterable[_ProviderModel]) -> Mapping[str, frozenset[str]]:
    by_listing: Final = groupby(sorted(models), key=lambda model: model.listing)
    return MappingProxyType({listing: frozenset(model.name for model in group) for listing, group in by_listing})


class _ProviderModelLists(NamedTuple):
    listed: Mapping[str, frozenset[str]]
    retired: Mapping[str, frozenset[str]]


def _provider_model_lists(model_cost_map: Mapping[str, Mapping[str, object]]) -> _ProviderModelLists:
    rows: Final = (_provider_model(key, value) for key, value in tuple(model_cost_map.items()))
    models: Final = tuple(model for model in rows if model is not None)
    return _ProviderModelLists(
        listed=_names_by_listing(model for model in models if not model.retired),
        retired=_names_by_listing(model for model in models if model.retired),
    )


_NO_MODELS: Final[frozenset[str]] = frozenset()


def _write_provider_model_sets(lists: _ProviderModelLists) -> None:
    for listing, models in _provider_model_sets().items():
        models.difference_update(lists.retired.get(listing, _NO_MODELS))
        models.update(lists.listed.get(listing, _NO_MODELS))


class _ProviderModelSources:
    """What put the names in the provider model sets. An install takes out only names an earlier install alone listed"""

    installed: Mapping[str, frozenset[str]] = MappingProxyType({})
    sizes_at_refresh: tuple[int, ...] = ()
    added: Final[Mapping[str, set[str]]] = MappingProxyType(  # mutable-ok: grown in place, so no registration is lost
        {listing: set(models) for listing, models in _provider_model_sets().items()}
    )


def _install_provider_model_sets(model_cost_map: Mapping[str, Mapping[str, object]]) -> None:
    lists: Final = _provider_model_lists(model_cost_map)
    sets: Final = _provider_model_sets()
    added: Final = _ProviderModelSources.added
    taken_out: Final = MappingProxyType(
        {
            listing: names - lists.listed.get(listing, _NO_MODELS) - added[listing]
            for listing, names in _ProviderModelSources.installed.items()
        }
    )
    _ProviderModelSources.installed = lists.listed
    for listing, names in taken_out.items():
        sets[listing].difference_update(names)
    _write_provider_model_sets(lists)
    # a name added on another thread after the read above was still taken out, and its record is visible by now
    for listing, names in taken_out.items():
        sets[listing].update(names & added[listing])


def _changes_provider_model_sets(lists: _ProviderModelLists) -> bool:
    sets: Final = _provider_model_sets()
    return any(not names <= sets[listing] for listing, names in lists.listed.items()) or any(
        not names.isdisjoint(sets[listing]) for listing, names in lists.retired.items()
    )


def _record_added_provider_models(lists: _ProviderModelLists) -> None:
    for listing, names in lists.listed.items():
        _ProviderModelSources.added[listing].update(names)


def _provider_model_set_sizes() -> tuple[int, ...]:
    return tuple(len(models) for models in _provider_model_sets().values())


def _refresh_known_model_lists(known_before: frozenset[str], embeddings_before: frozenset[str]) -> None:
    _ProviderModelSources.sizes_at_refresh = _provider_model_set_sizes()
    models_by_provider.update(_build_models_by_provider())
    known: Final = _known_models()
    retired: Final = known_before - known
    added: Final = known - model_list_set
    model_list[:] = [*(name for name in model_list if name not in retired), *added]
    model_list_set.difference_update(retired)
    model_list_set.update(added)
    embeddings: Final = _known_embedding_models()
    all_embedding_models.difference_update(embeddings_before - embeddings)
    all_embedding_models.update(embeddings)


def _fold_into_known_models(lists: _ProviderModelLists) -> None:
    known_before: Final = _known_models()
    embeddings_before: Final = _known_embedding_models()
    _record_added_provider_models(lists)
    _write_provider_model_sets(lists)
    _refresh_known_model_lists(known_before, embeddings_before)


def add_known_models(model_cost_map: Mapping[str, Mapping[str, object]] | None = None):
    """Fold `model_cost_map` (defaults to `litellm.model_cost`) into the per-provider model sets,
    then refresh `models_by_provider`, `model_list`, `model_list_set` and `all_embedding_models` from those
    sets so the additions and retirements reach wildcard expansion and provider inference. Each is updated in
    place, so references captured before a reload stay live. A later cost map install never retires what this adds.
    """
    _fold_into_known_models(_provider_model_lists(model_cost_map if model_cost_map is not None else model_cost))


def add_registered_models(model_cost_map: Mapping[str, Mapping[str, object]], *, refresh_lists: bool = False) -> None:
    """`add_known_models` for a registration, which leaves the lists alone when every name is already in them
    and no provider set has grown or shrunk since the lists were last refreshed."""
    lists: Final = _provider_model_lists(model_cost_map)
    # recorded before the sets are read, so an install on another thread that takes a name out puts it back
    _record_added_provider_models(lists)
    lists_lag_sets: Final = _ProviderModelSources.sizes_at_refresh != _provider_model_set_sizes()
    if refresh_lists or lists_lag_sets or _changes_provider_model_sets(lists):
        _fold_into_known_models(lists)


def install_known_models(model_cost_map: Mapping[str, Mapping[str, object]]) -> None:
    """Make the per-provider model sets and the lists built from them follow a newly installed cost map: a name
    only the previous install listed is taken out, and everything `add_known_models` added stays."""
    known_before: Final = _known_models()
    embeddings_before: Final = _known_embedding_models()
    _install_provider_model_sets(model_cost_map)
    _refresh_known_model_lists(known_before, embeddings_before)


_install_provider_model_sets(model_cost)
# known openai compatible endpoints - we'll eventually move this list to the model_prices_and_context_window.json dictionary

# this is maintained for Exception Mapping


# used for Cost Tracking & Token counting
# https://azure.microsoft.com/en-in/pricing/details/cognitive-services/openai-service/
# Azure returns gpt-35-turbo in their responses, we need to map this to azure/gpt-3.5-turbo for token counting
azure_llms = {
    "gpt-35-turbo": "azure/gpt-35-turbo",
    "gpt-35-turbo-instruct": "azure/gpt-35-turbo-instruct",
    "azure/gpt-41": "gpt-4.1",
    "azure/gpt-41-mini": "gpt-4.1-mini",
    "azure/gpt-41-nano": "gpt-4.1-nano",
}

azure_embedding_models = {
    "ada": "azure/ada",
}

petals_models = [
    "petals-team/StableBeluga2",
]

ollama_models = ["llama2"]

maritalk_models = ["maritalk"]


def _known_models() -> frozenset[str]:
    return frozenset(
        open_ai_chat_completion_models
        | open_ai_text_completion_models
        | cohere_models
        | cohere_chat_models
        | anthropic_models
        | set(replicate_models)
        | openrouter_models
        | datarobot_models
        | set(huggingface_models)
        | vertex_chat_models
        | vertex_text_models
        | ai21_models
        | ai21_chat_models
        | set(together_ai_models)
        | set(baseten_models)
        | aleph_alpha_models
        | nlp_cloud_models
        | set(ollama_models)
        | bedrock_models
        | deepinfra_models
        | clf_ai_gateway_models
        | perplexity_models
        | set(maritalk_models)
        | runwayml_models
        | vertex_language_models
        | watsonx_models
        | gemini_models
        | text_completion_codestral_models
        | text_completion_inception_models
        | xai_models
        | zai_models
        | bigmodel_models
        | fal_ai_models
        | deepseek_models
        | modelscope_models
        | azure_ai_models
        | voyage_models
        | infinity_models
        | databricks_models
        | cloudflare_models
        | codestral_models
        | friendliai_models
        | palm_models
        | groq_models
        | azure_models
        | azure_anthropic_models
        | anyscale_models
        | cerebras_models
        | nadir_models
        | galadriel_models
        | nvidia_nim_models
        | nvidia_riva_models
        | gnani_models
        | soniox_models
        | zoom_ai_models
        | sambanova_models
        | scaledown_models
        | azure_text_models
        | novita_models
        | assemblyai_models
        | jina_ai_models
        | snowflake_models
        | gradient_ai_models
        | llama_models
        | featherless_ai_models
        | nscale_models
        | deepgram_models
        | elevenlabs_models
        | gradium_models
        | dashscope_models
        | qwencloud_models
        | qwen_ai_platform_models
        | moonshot_models
        | publicai_models
        | darkbloom_models
        | openinfer_models
        | kyma_models
        | streamlake_models
        | resetdata_models
        | wally_models
        | huawei_maas_models
        | lyceum_models
        | zerogpu_models
        | v0_models
        | vispark_models
        | morph_models
        | opencode_go_models
        | lambda_ai_models
        | inception_models
        | black_forest_labs_models
        | recraft_models
        | cometapi_models
        | oci_models
        | heroku_models
        | vercel_ai_gateway_models
        | edenai_models
        | volcengine_models
        | wandb_models
        | ovhcloud_models
        | lemonade_models
        | docker_model_runner_models
        | reducto_models
        | nace_models
        | bedrock_mantle_models
        | coralbricks_models
        | perplexity_orchestrator_models
        | aiand_models
        | set(clarifai_models)
    )


model_list = list(_known_models())
model_list_set = set(model_list)


def _build_models_by_provider() -> dict[str, Collection[str]]:
    return {
        "openai": open_ai_chat_completion_models | open_ai_text_completion_models,
        "text-completion-openai": open_ai_text_completion_models,
        "cohere": cohere_models | cohere_chat_models,
        "cohere_chat": cohere_chat_models,
        "anthropic": anthropic_models,
        "replicate": replicate_models,
        "huggingface": huggingface_models,
        "together_ai": together_ai_models,
        "baseten": baseten_models,
        "openrouter": openrouter_models,
        "vercel_ai_gateway": vercel_ai_gateway_models,
        "edenai": edenai_models,
        "datarobot": datarobot_models,
        "vertex_ai": vertex_chat_models
        | vertex_code_chat_models
        | vertex_text_models
        | vertex_code_text_models
        | vertex_anthropic_models
        | vertex_vision_models
        | vertex_language_models
        | vertex_deepseek_models
        | vertex_minimax_models
        | vertex_moonshot_models
        | vertex_zai_models
        | vertex_qwen_models
        | vertex_mistral_models
        | vertex_llama3_models
        | vertex_ai_ai21_models
        | vertex_openai_models
        | vertex_ai_image_models
        | vertex_ai_video_models
        | vertex_embedding_models
        | vertex_ai_models,
        "ai21": ai21_models | ai21_chat_models,
        "bedrock": bedrock_models | bedrock_converse_models,
        "petals": petals_models,
        "ollama": ollama_models,
        "ollama_chat": ollama_models,
        "deepinfra": deepinfra_models,
        "clf_ai_gateway": clf_ai_gateway_models,
        "perplexity": perplexity_models,
        "maritalk": maritalk_models,
        "watsonx": watsonx_models,
        "gemini": gemini_models,
        "fireworks_ai": fireworks_ai_models | fireworks_ai_embedding_models,
        "aleph_alpha": aleph_alpha_models,
        "text-completion-codestral": text_completion_codestral_models,
        "text-completion-inception": text_completion_inception_models,
        "xai": xai_models,
        "zai": zai_models,
        "bigmodel": bigmodel_models,
        "fal_ai": fal_ai_models,
        "deepseek": deepseek_models,
        "tencent": tencent_models,
        "runwayml": runwayml_models,
        "mistral": mistral_chat_models,
        "azure_ai": azure_ai_models,
        "voyage": voyage_models,
        "infinity": infinity_models,
        "databricks": databricks_models,
        "cloudflare": cloudflare_models,
        "codestral": codestral_models,
        "nlp_cloud": nlp_cloud_models,
        "friendliai": friendliai_models,
        "palm": palm_models,
        "groq": groq_models,
        "azure": azure_models | azure_text_models,
        "azure_anthropic": azure_anthropic_models,
        "azure_text": azure_text_models,
        "anyscale": anyscale_models,
        "cerebras": cerebras_models,
        "nadir": nadir_models,
        "galadriel": galadriel_models,
        "nvidia_nim": nvidia_nim_models,
        "nvidia_riva": nvidia_riva_models,
        "gnani": gnani_models,
        "soniox": soniox_models,
        "zoom_ai": zoom_ai_models,
        "sambanova": sambanova_models | sambanova_embedding_models,
        "scaledown": scaledown_models,
        "novita": novita_models,
        "nebius": nebius_models | nebius_embedding_models,
        "aiml": aiml_models,
        "assemblyai": assemblyai_models,
        "jina_ai": jina_ai_models,
        "snowflake": snowflake_models,
        "gradient_ai": gradient_ai_models,
        "meta_llama": llama_models,
        "nscale": nscale_models,
        "featherless_ai": featherless_ai_models,
        "deepgram": deepgram_models,
        "elevenlabs": elevenlabs_models,
        "gradium": gradium_models,
        "heroku": heroku_models,
        "dashscope": dashscope_models,
        "qwencloud": qwencloud_models,
        "qwen_ai_platform": qwen_ai_platform_models,
        "modelscope": modelscope_models,
        "moonshot": moonshot_models,
        "publicai": publicai_models,
        "darkbloom": darkbloom_models,
        "openinfer": openinfer_models,
        "kyma": kyma_models,
        "streamlake": streamlake_models,
        "resetdata": resetdata_models,
        "wally": wally_models,
        "huawei_maas": huawei_maas_models,
        "lyceum": lyceum_models,
        "zerogpu": zerogpu_models,
        "v0": v0_models,
        "vispark": vispark_models,
        "morph": morph_models,
        "opencode_go": opencode_go_models,
        "lambda_ai": lambda_ai_models,
        "inception": inception_models,
        "hyperbolic": hyperbolic_models,
        "black_forest_labs": black_forest_labs_models,
        "recraft": recraft_models,
        "cometapi": cometapi_models,
        "oci": oci_models,
        "volcengine": volcengine_models,
        "wandb": wandb_models,
        "ovhcloud": ovhcloud_models | ovhcloud_embedding_models,
        "lemonade": lemonade_models,
        "clarifai": clarifai_models,
        "amazon_nova": amazon_nova_models,
        "stability": stability_models,
        "github_copilot": github_copilot_models,
        "microsoft_365_copilot": microsoft_365_copilot_models,
        "chatgpt": chatgpt_models,
        "minimax": minimax_models,
        "aws_polly": aws_polly_models,
        "transcribe": transcribe_models,
        "gigachat": gigachat_models,
        "llamagate": llamagate_models,
        "coralbricks": coralbricks_models,
        "perplexity_orchestrator": perplexity_orchestrator_models,
        "aiand": aiand_models,
        "reducto": reducto_models,
        "nace": nace_models,
        "bedrock_mantle": bedrock_mantle_models,
    }


models_by_provider: dict[str, Collection[str]] = _build_models_by_provider()

# mapping for those models which have larger equivalents
longer_context_model_fallback_dict: dict[str, str] = {
    # openai chat completion models
    "gpt-3.5-turbo": "gpt-3.5-turbo-16k",
    "gpt-3.5-turbo-0301": "gpt-3.5-turbo-16k-0301",
    "gpt-3.5-turbo-0613": "gpt-3.5-turbo-16k-0613",
    "gpt-4": "gpt-4-32k",
    "gpt-4-0314": "gpt-4-32k-0314",
    "gpt-4-0613": "gpt-4-32k-0613",
    # anthropic
    "claude-instant-1": "claude-2",
    "claude-instant-1.2": "claude-2",
    # vertexai
    "chat-bison": "chat-bison-32k",
    "chat-bison@001": "chat-bison-32k",
    "codechat-bison": "codechat-bison-32k",
    "codechat-bison@001": "codechat-bison-32k",
    # openrouter
    "openrouter/openai/gpt-3.5-turbo": "openrouter/openai/gpt-3.5-turbo-16k",
    "openrouter/anthropic/claude-instant-v1": "openrouter/anthropic/claude-2",
}

####### EMBEDDING MODELS ###################


def _known_embedding_models() -> frozenset[str]:
    return frozenset(
        open_ai_embedding_models
        | set(cohere_embedding_models)
        | set(bedrock_embedding_models)
        | vertex_embedding_models
        | fireworks_ai_embedding_models
        | nebius_embedding_models
        | sambanova_embedding_models
        | ovhcloud_embedding_models
    )


all_embedding_models = set(_known_embedding_models())

####### IMAGE GENERATION MODELS ###################

####### VIDEO GENERATION MODELS ###################
openai_video_generation_models = ["sora-2"]

if TYPE_CHECKING:
    from litellm.types.secret_managers.main import KeyManagementSettings

    _key_management_settings: KeyManagementSettings

    from .llms.ai21.chat.transformation import AI21ChatConfig
    from .llms.ai21.chat.transformation import AI21ChatConfig as AI21Config
    from .llms.anthropic.common_utils import AnthropicModelInfo
    from .llms.custom_llm import CustomLLM
    from .llms.deprecated_providers.aleph_alpha import AlephAlphaConfig
    from .llms.deprecated_providers.palm import (
        PalmConfig,
    )  # here to prevent breaking changes
    from .llms.gemini.common_utils import GeminiModelInfo
    from .llms.vertex_ai.vertex_embeddings.transformation import (
        VertexAITextEmbeddingConfig,
    )
    from .utils import client

    vertexAITextEmbeddingConfig: VertexAITextEmbeddingConfig


if TYPE_CHECKING:
    # PublicAI now uses JSON-based configuration (see litellm/llms/openai_like/providers.json)
    # Import LlmProviders here (before main import) because it's imported during import time
    # in multiple places including openai.py (via main import)
    from litellm.types.utils import LlmProviders

    # Interactions API is available as litellm.interactions module
    # Usage: litellm.interactions.create(), litellm.interactions.get(), etc.
    from . import interactions
    from .budget_manager import BudgetManager
    from .compression import compress
    from .evals.main import (
        acancel_eval,
        acancel_run,
        acreate_eval,
        acreate_run,
        adelete_eval,
        adelete_run,
        aget_eval,
        aget_run,
        alist_evals,
        alist_runs,
        cancel_eval,
        cancel_run,
        create_eval,
        create_run,
        delete_eval,
        delete_run,
        get_eval,
        get_run,
        list_evals,
        list_runs,
    )
    from .exceptions import (
        LITELLM_EXCEPTION_TYPES,
        APIConnectionError,
        APIError,
        APIResponseValidationError,
        AuthenticationError,
        BadGatewayError,
        BadRequestError,
        BudgetExceededError,
        ContentPolicyViolationError,
        ContextWindowExceededError,
        ImageFetchError,
        InternalServerError,
        InvalidRequestError,
        JSONSchemaValidationError,
        MockException,
        NotFoundError,
        OpenAIError,
        PermissionDeniedError,
        RateLimitError,
        RateLimitErrorCategory,
        RateLimitType,
        ServiceUnavailableError,
        Timeout,
        UnprocessableEntityError,
        UnsupportedParamsError,
        VectorStoreSearchError,
    )
    from .exceptions import (
        CallerCredentialAuthenticationError as CallerCredentialAuthenticationError,
    )
    from .exceptions import (
        CallerCredentialRateLimitError as CallerCredentialRateLimitError,
    )
    from .exceptions import (
        DocumentFetchError as DocumentFetchError,
    )
    from .exceptions import (
        MalformedRequestFieldError as MalformedRequestFieldError,
    )
    from .exceptions import (
        MissingMessageRoleError as MissingMessageRoleError,
    )
    from .exceptions import (
        ModelNotMappedError as ModelNotMappedError,
    )
    from .exceptions import (
        PaymentRequiredError as PaymentRequiredError,
    )
    from .exceptions import (
        RequestOverDeploymentTpmError as RequestOverDeploymentTpmError,
    )
    from .exceptions import (
        UnsupportedEndpointError as UnsupportedEndpointError,
    )
    from .interactions.agents.main import (
        acreate as acreate_agent,
    )
    from .interactions.agents.main import (
        adelete as adelete_agent,
    )
    from .interactions.agents.main import (
        aget as aget_agent,
    )
    from .interactions.agents.main import (
        alist as alist_agents,
    )
    from .interactions.agents.main import (
        alist_versions as alist_agent_versions,
    )
    from .interactions.agents.main import (
        create as create_agent,
    )
    from .interactions.agents.main import (
        delete as delete_agent,
    )
    from .interactions.agents.main import (
        get as get_agent,
    )
    from .interactions.agents.main import (
        list as list_agents,
    )
    from .interactions.agents.main import (
        list_versions as list_agent_versions,
    )
    from .llms.bedrock.embed.amazon_titan_v2_transformation import (
        AmazonTitanV2Config,
    )
    from .llms.custom_httpx.async_client_cleanup import close_litellm_async_clients
    from .llms.topaz.common_utils import TopazModelInfo
    from .llms.xai.common_utils import XAIModelInfo

    ## Lazy loading this is not straightforward, will leave it here for now.
    from .responses.main import (
        _aresponses_websocket,
        acancel_responses,
        acompact_responses,
        adelete_responses,
        aget_responses,
        alist_input_items,
        aresponses_api_with_mcp,
        cancel_responses,
        compact_responses,
        delete_responses,
        get_responses,
        list_input_items,
        mock_responses_api_response,
    )
    from .rust_bridge import rust

    # Skills API
    from .skills.main import (
        acreate_skill,
        adelete_skill,
        aget_skill,
        alist_skills,
        create_skill,
        delete_skill,
        get_skill,
        list_skills,
    )
    from .tool_loop import ToolLoopMaxRoundsExceeded, arun_tool_loop, run_tool_loop

    ### ADAPTERS ###
    from .types.adapter import AdapterItem
    from .vector_store_files.main import (
        acreate as avector_store_file_create,
    )
    from .vector_store_files.main import (
        adelete as avector_store_file_delete,
    )
    from .vector_store_files.main import (
        alist as avector_store_file_list,
    )
    from .vector_store_files.main import (
        aretrieve as avector_store_file_retrieve,
    )
    from .vector_store_files.main import (
        aretrieve_content as avector_store_file_content,
    )
    from .vector_store_files.main import (
        aupdate as avector_store_file_update,
    )
    from .vector_store_files.main import (
        create as vector_store_file_create,
    )
    from .vector_store_files.main import (
        delete as vector_store_file_delete,
    )
    from .vector_store_files.main import (
        list as vector_store_file_list,
    )
    from .vector_store_files.main import (
        retrieve as vector_store_file_retrieve,
    )
    from .vector_store_files.main import (
        retrieve_content as vector_store_file_content,
    )
    from .vector_store_files.main import (
        update as vector_store_file_update,
    )

adapters: List[AdapterItem] = []

### Vector Store Registry ###
if TYPE_CHECKING:
    from .types.vector_stores import VectorStoreSearchFailureMode
    from .vector_stores.vector_store_registry import (
        VectorStoreIndexRegistry,
        VectorStoreRegistry,
    )

vector_store_registry: Optional[VectorStoreRegistry] = None
vector_store_index_registry: Optional[VectorStoreIndexRegistry] = None
vector_store_search_failure_mode: VectorStoreSearchFailureMode = "annotate"

### RAG ###
if TYPE_CHECKING:
    from . import rag

    ### CUSTOM LLMs ###
    from .types.llms.custom_llm import CustomLLMItem

_turn_on_debug = turn_on_debug
_turn_on_json = turn_on_json

custom_provider_map: List[CustomLLMItem] = []
_custom_providers: List[str] = []  # internal helper util, used to track names of custom providers
disable_hf_tokenizer_download: Optional[bool] = (
    None  # disable huggingface tokenizer download. Defaults to openai clk100
)
global_disable_no_log_param: bool = False

### CLI UTILITIES ###
if TYPE_CHECKING:
    from litellm.litellm_core_utils.cli_token_utils import get_litellm_gateway_api_key

    from .google_genai import agenerate_content
    from .google_genai import (
        generate_content as generate_content,  # pyright: ignore[reportUnknownVariableType]  # native request types require the optional google-genai SDK
    )

    ### PASSTHROUGH ###
    from .passthrough import allm_passthrough_route, llm_passthrough_route

### GLOBAL CONFIG ###
global_bitbucket_config: Optional[Mapping[str, object]] = None


def set_global_bitbucket_config(config: Mapping[str, object]) -> None:
    """Set global BitBucket configuration for prompt management."""
    global global_bitbucket_config
    global_bitbucket_config = config


### GLOBAL CONFIG ###
global_gitlab_config: Optional[Mapping[str, object]] = None


def set_global_gitlab_config(config: Mapping[str, object]) -> None:
    """Set global BitBucket configuration for prompt management."""
    global global_gitlab_config
    global_gitlab_config = config


if TYPE_CHECKING:
    from litellm.caching.caching import Cache
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
    from litellm.llms.openai.completion.transformation import (
        OpenAITextCompletionConfig as OpenAITextCompletionConfig,
    )
    from litellm.types.utils import ModelInfo as _ModelInfoType
    from litellm.types.utils import PriorityReservationSettings

    from . import anthropic_interface as anthropic
    from . import anthropic_interface as anthropic_interface
    from . import fine_tuning as fine_tuning
    from . import guardrails as guardrails
    from . import messages as messages
    from .files.main import (
        FILE_CONTENT_STREAMING_PROVIDERS as FILE_CONTENT_STREAMING_PROVIDERS,
    )
    from .files.main import (
        AzureOpenAIFilesAPI as AzureOpenAIFilesAPI,
    )
    from .files.main import (
        BedrockFilesHandler as BedrockFilesHandler,
    )
    from .files.main import (
        FileContentProvider as FileContentProvider,
    )
    from .files.main import (
        FileContentStreamingResponse as FileContentStreamingResponse,
    )
    from .files.main import (
        FileContentStreamingResult as FileContentStreamingResult,
    )
    from .files.main import (
        FileCreateProvider as FileCreateProvider,
    )
    from .files.main import (
        FileDeleted as FileDeleted,
    )
    from .files.main import (
        FileDeleteProvider as FileDeleteProvider,
    )
    from .files.main import (
        FileListProvider as FileListProvider,
    )
    from .files.main import (
        FileRetrieveProvider as FileRetrieveProvider,
    )
    from .files.main import (
        OpenAIFilesAPI as OpenAIFilesAPI,
    )
    from .files.main import (
        acreate_file as acreate_file,
    )
    from .files.main import (
        afile_content as afile_content,
    )
    from .files.main import (
        afile_delete as afile_delete,
    )
    from .files.main import (
        afile_list as afile_list,
    )
    from .files.main import (
        afile_retrieve as afile_retrieve,
    )
    from .files.main import (
        azure_files_instance as azure_files_instance,
    )
    from .files.main import (
        bedrock_files_instance as bedrock_files_instance,
    )
    from .files.main import (
        create_file as create_file,
    )
    from .files.main import (
        file_content as file_content,
    )
    from .files.main import (
        file_content_streaming as file_content_streaming,
    )
    from .files.main import (
        file_delete as file_delete,
    )
    from .files.main import (
        file_list as file_list,
    )
    from .files.main import (
        file_retrieve as file_retrieve,
    )
    from .files.main import (
        get_azure_credentials as get_azure_credentials,
    )
    from .files.main import (
        is_xai_batch_results_id as is_xai_batch_results_id,
    )
    from .files.main import (
        openai_files_instance as openai_files_instance,
    )
    from .files.main import (
        uuid_module as uuid_module,
    )
    from .files.main import (
        xai_batch_results_instance as xai_batch_results_instance,
    )
    from .fine_tuning.main import (
        AzureOpenAIFineTuningAPI as AzureOpenAIFineTuningAPI,
    )
    from .fine_tuning.main import (
        LiteLLMFineTuningJob as LiteLLMFineTuningJob,
    )
    from .fine_tuning.main import (
        OpenAIFineTuningAPI as OpenAIFineTuningAPI,
    )
    from .fine_tuning.main import (
        VertexFineTuningAPI as VertexFineTuningAPI,
    )
    from .fine_tuning.main import (
        acancel_fine_tuning_job as acancel_fine_tuning_job,
    )
    from .fine_tuning.main import (
        acreate_fine_tuning_job as acreate_fine_tuning_job,
    )
    from .fine_tuning.main import (
        alist_fine_tuning_jobs as alist_fine_tuning_jobs,
    )
    from .fine_tuning.main import (
        aretrieve_fine_tuning_job as aretrieve_fine_tuning_job,
    )
    from .fine_tuning.main import (
        azure_fine_tuning_apis_instance as azure_fine_tuning_apis_instance,
    )
    from .fine_tuning.main import (
        cancel_fine_tuning_job as cancel_fine_tuning_job,
    )
    from .fine_tuning.main import (
        create_fine_tuning_job as create_fine_tuning_job,
    )
    from .fine_tuning.main import (
        list_fine_tuning_jobs as list_fine_tuning_jobs,
    )
    from .fine_tuning.main import (
        openai_fine_tuning_apis_instance as openai_fine_tuning_apis_instance,
    )
    from .fine_tuning.main import (
        retrieve_fine_tuning_job as retrieve_fine_tuning_job,
    )
    from .fine_tuning.main import (
        vertex_fine_tuning_apis_instance as vertex_fine_tuning_apis_instance,
    )
    from .llms.a2a.chat.transformation import A2AConfig as A2AConfig
    from .llms.ai21.chat.transformation import AI21ChatConfig as AI21ChatConfig
    from .llms.aiohttp_openai.chat.transformation import (
        AiohttpOpenAIChatConfig as AiohttpOpenAIChatConfig,
    )
    from .llms.anthropic.chat.transformation import AnthropicConfig as AnthropicConfig
    from .llms.anthropic.completion.transformation import (
        AnthropicTextConfig as AnthropicTextConfig,
    )
    from .llms.anthropic.messages.native.transformation import (
        AnthropicMessagesConfig as AnthropicMessagesConfig,
    )
    from .llms.anthropic.skills.transformation import (
        AnthropicSkillsConfig as AnthropicSkillsConfig,
    )
    from .llms.azure.decisions.transformation import (
        AzureDecisionsConfig as AzureDecisionsConfig,
    )
    from .llms.azure.responses.o_series_transformation import (
        AzureOpenAIOSeriesResponsesAPIConfig as AzureOpenAIOSeriesResponsesAPIConfig,
    )
    from .llms.azure.responses.transformation import (
        AzureOpenAIResponsesAPIConfig as AzureOpenAIResponsesAPIConfig,
    )
    from .llms.azure_ai.anthropic.transformation import (
        AzureAnthropicConfig as AzureAnthropicConfig,
    )
    from .llms.azure_ai.chat.transformation import (
        AzureAIStudioConfig as AzureAIStudioConfig,
    )
    from .llms.azure_ai.decisions.transformation import (
        AzureAIDecisionsConfig as AzureAIDecisionsConfig,
    )
    from .llms.azure_ai.rerank.transformation import (
        AzureAIRerankConfig as AzureAIRerankConfig,
    )
    from .llms.azure_ai.responses.transformation import (
        AzureAIResponsesAPIConfig as AzureAIResponsesAPIConfig,
    )
    from .llms.base_llm.skills.transformation import (
        BaseSkillsAPIConfig as BaseSkillsAPIConfig,
    )
    from .llms.bedrock.chat.chat_completions.transformation import (
        AmazonBedrockRuntimeChatCompletionsConfig as AmazonBedrockRuntimeChatCompletionsConfig,
    )
    from .llms.bedrock.chat.converse_transformation import (
        AmazonConverseConfig as AmazonConverseConfig,
    )
    from .llms.bedrock.chat.invoke_handler import (
        AmazonCohereChatConfig as AmazonCohereChatConfig,
    )
    from .llms.bedrock.chat.invoke_transformations.amazon_ai21_transformation import (
        AmazonAI21Config as AmazonAI21Config,
    )
    from .llms.bedrock.chat.invoke_transformations.amazon_cohere_transformation import (
        AmazonCohereConfig as AmazonCohereConfig,
    )
    from .llms.bedrock.chat.invoke_transformations.amazon_deepseek_transformation import (
        AmazonDeepSeekR1Config as AmazonDeepSeekR1Config,
    )
    from .llms.bedrock.chat.invoke_transformations.amazon_llama_transformation import (
        AmazonLlamaConfig as AmazonLlamaConfig,
    )
    from .llms.bedrock.chat.invoke_transformations.amazon_mistral_transformation import (
        AmazonMistralConfig as AmazonMistralConfig,
    )
    from .llms.bedrock.chat.invoke_transformations.amazon_moonshot_transformation import (
        AmazonMoonshotConfig as AmazonMoonshotConfig,
    )
    from .llms.bedrock.chat.invoke_transformations.amazon_nova_transformation import (
        AmazonInvokeNovaConfig as AmazonInvokeNovaConfig,
    )
    from .llms.bedrock.chat.invoke_transformations.amazon_openai_transformation import (
        AmazonBedrockOpenAIConfig as AmazonBedrockOpenAIConfig,
    )
    from .llms.bedrock.chat.invoke_transformations.amazon_qwen2_transformation import (
        AmazonQwen2Config as AmazonQwen2Config,
    )
    from .llms.bedrock.chat.invoke_transformations.amazon_qwen3_transformation import (
        AmazonQwen3Config as AmazonQwen3Config,
    )
    from .llms.bedrock.chat.invoke_transformations.amazon_titan_transformation import (
        AmazonTitanConfig as AmazonTitanConfig,
    )
    from .llms.bedrock.chat.invoke_transformations.amazon_twelvelabs_pegasus_transformation import (
        AmazonTwelveLabsPegasusConfig as AmazonTwelveLabsPegasusConfig,
    )
    from .llms.bedrock.chat.invoke_transformations.anthropic_claude_transformation import (
        AmazonAnthropicClaudeConfig as AmazonAnthropicClaudeConfig,
    )
    from .llms.bedrock.chat.invoke_transformations.anthropic_legacy_text_completions_transformation import (
        AmazonAnthropicConfig as AmazonAnthropicConfig,
    )
    from .llms.bedrock.chat.invoke_transformations.base_invoke_transformation import (
        AmazonInvokeConfig as AmazonInvokeConfig,
    )
    from .llms.bedrock.claude_platform.messages_transformation import (
        BedrockClaudePlatformMessagesConfig as BedrockClaudePlatformMessagesConfig,
    )
    from .llms.bedrock.claude_platform.transformation import (
        BedrockClaudePlatformConfig as BedrockClaudePlatformConfig,
    )
    from .llms.bedrock.common_utils import (
        AmazonBedrockGlobalConfig as AmazonBedrockGlobalConfig,
    )
    from .llms.bedrock.embed.amazon_nova_transformation import (
        AmazonNovaEmbeddingConfig as AmazonNovaEmbeddingConfig,
    )
    from .llms.bedrock.embed.amazon_titan_g1_transformation import (
        AmazonTitanG1Config as AmazonTitanG1Config,
    )
    from .llms.bedrock.embed.amazon_titan_multimodal_transformation import (
        AmazonTitanMultimodalEmbeddingG1Config as AmazonTitanMultimodalEmbeddingG1Config,
    )
    from .llms.bedrock.embed.cohere_transformation import (
        BedrockCohereEmbeddingConfig as BedrockCohereEmbeddingConfig,
    )
    from .llms.bedrock.embed.twelvelabs_marengo_transformation import (
        TwelveLabsMarengoEmbeddingConfig as TwelveLabsMarengoEmbeddingConfig,
    )
    from .llms.bedrock.image_generation.amazon_stability1_transformation import (
        AmazonStabilityConfig as AmazonStabilityConfig,
    )
    from .llms.bedrock.image_generation.amazon_stability3_transformation import (
        AmazonStability3Config as AmazonStability3Config,
    )
    from .llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
        AmazonAnthropicClaudeMessagesConfig as AmazonAnthropicClaudeMessagesConfig,
    )
    from .llms.bedrock.messages.mantle_transformation import (
        AmazonMantleMessagesConfig as AmazonMantleMessagesConfig,
    )
    from .llms.bedrock.responses.transformation import (
        BedrockOpenAIResponsesConfig as BedrockOpenAIResponsesConfig,
    )
    from .llms.bedrock_mantle.chat.transformation import (
        BedrockMantleChatConfig as BedrockMantleChatConfig,
    )
    from .llms.bedrock_mantle.messages.transformation import (
        BedrockMantleAnthropicMessagesConfig as BedrockMantleAnthropicMessagesConfig,
    )
    from .llms.bedrock_mantle.responses.transformation import (
        BedrockMantleResponsesAPIConfig as BedrockMantleResponsesAPIConfig,
    )
    from .llms.bespoke.decisions.transformation import (
        BespokeDecisionsConfig as BespokeDecisionsConfig,
    )
    from .llms.bytez.chat.transformation import BytezChatConfig as BytezChatConfig
    from .llms.clarifai.chat.transformation import ClarifaiConfig as ClarifaiConfig
    from .llms.cloudflare.chat.transformation import (
        CloudflareChatConfig as CloudflareChatConfig,
    )
    from .llms.cloudflare.decisions.transformation import (
        CloudflareDecisionsConfig as CloudflareDecisionsConfig,
    )
    from .llms.cloudflare.extraction.transformation import (
        CloudflareExtractionConfig as CloudflareExtractionConfig,
    )
    from .llms.cohere.chat.transformation import CohereChatConfig as CohereChatConfig
    from .llms.cohere.chat.v2_transformation import (
        CohereV2ChatConfig as CohereV2ChatConfig,
    )
    from .llms.cohere.rerank.transformation import (
        CohereRerankConfig as CohereRerankConfig,
    )
    from .llms.cohere.rerank_v2.transformation import (
        CohereRerankV2Config as CohereRerankV2Config,
    )
    from .llms.compactifai.chat.transformation import (
        CompactifAIChatConfig as CompactifAIChatConfig,
    )
    from .llms.databricks.chat.transformation import (
        DatabricksConfig as DatabricksConfig,
    )
    from .llms.databricks.decisions.transformation import (
        DatabricksDecisionsConfig as DatabricksDecisionsConfig,
    )
    from .llms.databricks.embed.transformation import (
        DatabricksEmbeddingConfig as DatabricksEmbeddingConfig,
    )
    from .llms.databricks.responses.transformation import (
        DatabricksResponsesAPIConfig as DatabricksResponsesAPIConfig,
    )
    from .llms.datarobot.chat.transformation import DataRobotConfig as DataRobotConfig
    from .llms.deepgram.audio_transcription.transformation import (
        DeepgramAudioTranscriptionConfig as DeepgramAudioTranscriptionConfig,
    )
    from .llms.deepinfra.rerank.transformation import (
        DeepinfraRerankConfig as DeepinfraRerankConfig,
    )
    from .llms.empiriolabs.decisions.transformation import (
        EmpirioLabsDecisionsConfig as EmpirioLabsDecisionsConfig,
    )
    from .llms.empower.chat.transformation import EmpowerChatConfig as EmpowerChatConfig
    from .llms.eu_jev.decisions.transformation import (
        EuJevDecisionsConfig as EuJevDecisionsConfig,
    )
    from .llms.fireworks_ai.decisions.transformation import (
        FireworksAIDecisionsConfig as FireworksAIDecisionsConfig,
    )
    from .llms.fireworks_ai.rerank.transformation import (
        FireworksAIRerankConfig as FireworksAIRerankConfig,
    )
    from .llms.galadriel.chat.transformation import (
        GaladrielChatConfig as GaladrielChatConfig,
    )
    from .llms.gdc.chat.transformation import GDCGeminiConfig as GDCGeminiConfig
    from .llms.gemini.chat.transformation import (
        GoogleAIStudioGeminiConfig as GoogleAIStudioGeminiConfig,
    )
    from .llms.gemini.decisions.transformation import (
        GeminiDecisionsConfig as GeminiDecisionsConfig,
    )
    from .llms.gemini.interactions.transformation import (
        GoogleAIStudioInteractionsConfig as GoogleAIStudioInteractionsConfig,
    )
    from .llms.github.chat.transformation import GithubChatConfig as GithubChatConfig
    from .llms.gradient_ai.chat.transformation import (
        GradientAIConfig as GradientAIConfig,
    )
    from .llms.groq.chat.transformation import GroqChatConfig as GroqChatConfig
    from .llms.groq.stt.transformation import GroqSTTConfig as GroqSTTConfig
    from .llms.hosted_vllm.decisions.transformation import (
        HostedVLLMDecisionsConfig as HostedVLLMDecisionsConfig,
    )
    from .llms.hosted_vllm.rerank.transformation import (
        HostedVLLMRerankConfig as HostedVLLMRerankConfig,
    )
    from .llms.huggingface.chat.transformation import (
        HuggingFaceChatConfig as HuggingFaceChatConfig,
    )
    from .llms.huggingface.embedding.transformation import (
        HuggingFaceEmbeddingConfig as HuggingFaceEmbeddingConfig,
    )
    from .llms.huggingface.rerank.transformation import (
        HuggingFaceRerankConfig as HuggingFaceRerankConfig,
    )
    from .llms.infinity.embedding.transformation import (
        InfinityEmbeddingConfig as InfinityEmbeddingConfig,
    )
    from .llms.infinity.rerank.transformation import (
        InfinityRerankConfig as InfinityRerankConfig,
    )
    from .llms.jina_ai.rerank.transformation import (
        JinaAIRerankConfig as JinaAIRerankConfig,
    )
    from .llms.laya.decisions.transformation import (
        LayaDecisionsConfig as LayaDecisionsConfig,
    )
    from .llms.litellm_proxy.decisions.transformation import (
        LiteLLMProxyDecisionsConfig as LiteLLMProxyDecisionsConfig,
    )
    from .llms.litellm_proxy.responses.transformation import (
        LiteLLMProxyResponsesAPIConfig as LiteLLMProxyResponsesAPIConfig,
    )
    from .llms.lm_studio.decisions.transformation import (
        LMStudioDecisionsConfig as LMStudioDecisionsConfig,
    )
    from .llms.manus.responses.transformation import (
        ManusResponsesAPIConfig as ManusResponsesAPIConfig,
    )
    from .llms.maritalk import MaritalkConfig as MaritalkConfig
    from .llms.meta_llama.chat.transformation import LlamaAPIConfig as LlamaAPIConfig
    from .llms.minimax.chat.transformation import MinimaxChatConfig as MinimaxChatConfig
    from .llms.mistral.chat.transformation import MistralConfig as MistralConfig
    from .llms.nace.decisions.transformation import (
        NaceDecisionsConfig as NaceDecisionsConfig,
    )
    from .llms.nlp_cloud.chat.handler import NLPCloudConfig as NLPCloudConfig
    from .llms.novita.chat.transformation import NovitaConfig as NovitaConfig
    from .llms.nvidia_nim.chat.transformation import NvidiaNimConfig as NvidiaNimConfig
    from .llms.nvidia_nim.embed import (
        NvidiaNimEmbeddingConfig as NvidiaNimEmbeddingConfig,
    )
    from .llms.nvidia_nim.rerank.ranking_transformation import (
        NvidiaNimRankingConfig as NvidiaNimRankingConfig,
    )
    from .llms.nvidia_nim.rerank.transformation import (
        NvidiaNimRerankConfig as NvidiaNimRerankConfig,
    )
    from .llms.nvidia_riva.audio_transcription.transformation import (
        NvidiaRivaAudioTranscriptionConfig as NvidiaRivaAudioTranscriptionConfig,
    )
    from .llms.ollama.chat.transformation import OllamaChatConfig as OllamaChatConfig
    from .llms.ollama.completion.transformation import OllamaConfig as OllamaConfig
    from .llms.ollama.decisions.transformation import (
        OllamaDecisionsConfig as OllamaDecisionsConfig,
    )
    from .llms.oobabooga.chat.transformation import OobaboogaConfig as OobaboogaConfig
    from .llms.openai.chat.gpt_audio_transformation import (
        OpenAIGPTAudioConfig as OpenAIGPTAudioConfig,
    )
    from .llms.openai.chat.gpt_reasoning_transformation import (
        OpenAIGPT5Config as OpenAIGPT5Config,
    )
    from .llms.openai.chat.gpt_transformation import OpenAIGPTConfig as OpenAIGPTConfig
    from .llms.openai.chat.o_series_transformation import (
        OpenAIOSeriesConfig as OpenAIO1Config,
    )
    from .llms.openai.chat.o_series_transformation import (
        OpenAIOSeriesConfig as OpenAIOSeriesConfig,
    )
    from .llms.openai.decisions.transformation import (
        OpenAIDecisionsConfig as OpenAIDecisionsConfig,
    )
    from .llms.openai.image_variations.transformation import (
        OpenAIImageVariationConfig as OpenAIImageVariationConfig,
    )
    from .llms.openai.openai import (
        MistralEmbeddingConfig as MistralEmbeddingConfig,
    )
    from .llms.openai.openai import (
        OpenAIConfig as OpenAIConfig,
    )
    from .llms.openai.responses.transformation import (
        OpenAIResponsesAPIConfig as OpenAIResponsesAPIConfig,
    )
    from .llms.openai.transcriptions.gpt_transformation import (
        OpenAIGPTAudioTranscriptionConfig as OpenAIGPTAudioTranscriptionConfig,
    )
    from .llms.openai.transcriptions.whisper_transformation import (
        OpenAIWhisperAudioTranscriptionConfig as OpenAIWhisperAudioTranscriptionConfig,
    )
    from .llms.openai_like.chat.handler import (
        OpenAILikeChatConfig as OpenAILikeChatConfig,
    )
    from .llms.openrouter.chat.transformation import (
        OpenrouterConfig as OpenrouterConfig,
    )
    from .llms.openrouter.decisions.transformation import (
        OpenRouterDecisionsConfig as OpenRouterDecisionsConfig,
    )
    from .llms.openrouter.responses.transformation import (
        OpenRouterResponsesAPIConfig as OpenRouterResponsesAPIConfig,
    )
    from .llms.parallel_ai.decisions.transformation import (
        ParallelAIDecisionsConfig as ParallelAIDecisionsConfig,
    )
    from .llms.perplexity.decisions.transformation import (
        PerplexityDecisionsConfig as PerplexityDecisionsConfig,
    )
    from .llms.perplexity.embedding.transformation import (
        PerplexityEmbeddingConfig as PerplexityEmbeddingConfig,
    )
    from .llms.perplexity.responses.transformation import (
        PerplexityResponsesConfig as PerplexityResponsesConfig,
    )
    from .llms.petals.completion.transformation import PetalsConfig as PetalsConfig
    from .llms.predibase.chat.transformation import PredibaseConfig as PredibaseConfig
    from .llms.replicate.chat.transformation import ReplicateConfig as ReplicateConfig
    from .llms.sagemaker.chat.transformation import (
        SagemakerChatConfig as SagemakerChatConfig,
    )
    from .llms.sagemaker.completion.transformation import (
        SagemakerConfig as SagemakerConfig,
    )
    from .llms.sagemaker.nova.transformation import (
        SagemakerNovaConfig as SagemakerNovaConfig,
    )
    from .llms.scaleway.rerank.transformation import (
        ScalewayRerankConfig as ScalewayRerankConfig,
    )
    from .llms.snowflake.chat.transformation import SnowflakeConfig as SnowflakeConfig
    from .llms.strands_decider.decisions.transformation import (
        StrandsDeciderDecisionsConfig as StrandsDeciderDecisionsConfig,
    )
    from .llms.together_ai.chat import TogetherAIConfig as TogetherAIConfig
    from .llms.together_ai.chat.transformation import (
        TogetherAIChatConfig as TogetherAIChatConfig,
    )
    from .llms.together_ai.completion.transformation import (
        TogetherAITextCompletionConfig as TogetherAITextCompletionConfig,
    )
    from .llms.topaz.image_variations.transformation import (
        TopazImageVariationConfig as TopazImageVariationConfig,
    )
    from .llms.triton.completion.transformation import TritonConfig as TritonConfig
    from .llms.triton.completion.transformation import (
        TritonGenerateConfig as TritonGenerateConfig,
    )
    from .llms.triton.completion.transformation import (
        TritonInferConfig as TritonInferConfig,
    )
    from .llms.triton.embedding.transformation import (
        TritonEmbeddingConfig as TritonEmbeddingConfig,
    )
    from .llms.typesafe.decisions.transformation import (
        TypeSafeDecisionsConfig as TypeSafeDecisionsConfig,
    )
    from .llms.vercel_ai_gateway.decisions.transformation import (
        VercelAIGatewayDecisionsConfig as VercelAIGatewayDecisionsConfig,
    )
    from .llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig as VertexGeminiConfig,
    )
    from .llms.vertex_ai.interactions.transformation import (
        VertexAIInteractionsConfig as VertexAIInteractionsConfig,
    )
    from .llms.vertex_ai.rerank.transformation import (
        VertexAIRerankConfig as VertexAIRerankConfig,
    )
    from .llms.vertex_ai.vertex_ai_partner_models.ai21.transformation import (
        VertexAIAi21Config as VertexAIAi21Config,
    )
    from .llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import (
        VertexAIAnthropicConfig as VertexAIAnthropicConfig,
    )
    from .llms.vertex_ai.vertex_ai_partner_models.llama.transformation import (
        VertexAILlama3Config as VertexAILlama3Config,
    )
    from .llms.vertex_ai.vertex_ai_partner_models.mistral.transformation import (
        VertexAIMistralConfig as VertexAIMistralConfig,
    )
    from .llms.volcengine.responses.transformation import (
        VolcEngineResponsesAPIConfig as VolcEngineResponsesAPIConfig,
    )
    from .llms.voyage.embedding.transformation import (
        VoyageEmbeddingConfig as VoyageEmbeddingConfig,
    )
    from .llms.voyage.embedding.transformation_contextual import (
        VoyageContextualEmbeddingConfig as VoyageContextualEmbeddingConfig,
    )
    from .llms.voyage.embedding.transformation_multimodal import (
        VoyageMultimodalEmbeddingConfig as VoyageMultimodalEmbeddingConfig,
    )
    from .llms.voyage.rerank.transformation import (
        VoyageRerankConfig as VoyageRerankConfig,
    )
    from .llms.watsonx.rerank.transformation import (
        IBMWatsonXRerankConfig as IBMWatsonXRerankConfig,
    )
    from .llms.xai.responses.transformation import (
        XAIResponsesAPIConfig as XAIResponsesAPIConfig,
    )
    from .messages.dispatch import (
        anthropic_messages as anthropic_messages,
    )
    from .messages.dispatch import (
        anthropic_messages_handler as anthropic_messages_handler,
    )
    from .realtime_api.main import (
        _arealtime as _arealtime,
    )
    from .realtime_api.main import (
        acreate_realtime_client_secret as acreate_realtime_client_secret,
    )
    from .realtime_api.main import (
        acreate_realtime_transcription_session as acreate_realtime_transcription_session,
    )
    from .realtime_api.main import (
        acreate_realtime_translation_client_secret as acreate_realtime_translation_client_secret,
    )
    from .realtime_api.main import (
        arealtime_calls as arealtime_calls,
    )
    from .realtime_api.main import (
        arealtime_translation_calls as arealtime_translation_calls,
    )
    from .router import Router as Router

    openaiOSeriesConfig: OpenAIOSeriesConfig
    openAIGPTConfig: OpenAIGPTConfig
    openAIGPTAudioConfig: OpenAIGPTAudioConfig
    openAIGPT5Config: OpenAIGPT5Config
    nvidiaNimConfig: NvidiaNimConfig
    nvidiaNimEmbeddingConfig: NvidiaNimEmbeddingConfig

    # Import config classes that need type stubs (for mypy) - import with _ prefix to avoid circular reference
    from .llms.azure.chat.o_series_transformation import (
        AzureOpenAIO1Config as _AzureOpenAIO1Config,
    )
    from .llms.clf_ai_gateway.chat.transformation import (
        ClfAiGatewayConfig as _ClfAiGatewayConfig,
    )
    from .llms.deepinfra.chat.transformation import DeepInfraConfig as _DeepInfraConfig
    from .llms.deepseek.chat.transformation import (
        DeepSeekChatConfig as _DeepSeekChatConfig,
    )
    from .llms.litellm_proxy.chat.transformation import (
        LiteLLMProxyChatConfig as _LiteLLMProxyChatConfig,
    )
    from .llms.llamafile.chat.transformation import (
        LlamafileChatConfig as _LlamafileChatConfig,
    )
    from .llms.lm_studio.chat.transformation import (
        LMStudioChatConfig as _LMStudioChatConfig,
    )
    from .llms.lm_studio.embed.transformation import (
        LmStudioEmbeddingConfig as _LmStudioEmbeddingConfig,
    )
    from .llms.nscale.chat.transformation import NscaleConfig as _NscaleConfig
    from .llms.perplexity.chat.transformation import (
        PerplexityChatConfig as _PerplexityChatConfig,
    )
    from .llms.sap.chat.transformation import (
        GenAIHubOrchestrationConfig as _GenAIHubOrchestrationConfig,
    )
    from .llms.sap.embed.transformation import (
        GenAIHubEmbeddingConfig as _GenAIHubEmbeddingConfig,
    )
    from .llms.tencent.chat.transformation import (
        TencentChatConfig as _TencentChatConfig,
    )
    from .llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig as _VertexGeminiConfig,
    )
    from .llms.vllm.completion.transformation import VLLMConfig as _VLLMConfig
    from .llms.watsonx.chat.transformation import (
        IBMWatsonXChatConfig as _IBMWatsonXChatConfig,
    )
    from .llms.watsonx.completion.transformation import (
        IBMWatsonXAIConfig as _IBMWatsonXAIConfig,
    )
    from .llms.watsonx.embed.transformation import (
        IBMWatsonXEmbeddingConfig as _IBMWatsonXEmbeddingConfig,
    )

    VLLMConfig: Type[_VLLMConfig]
    DeepSeekChatConfig: Type[_DeepSeekChatConfig]
    TencentChatConfig: Type[_TencentChatConfig]
    GenAIHubOrchestrationConfig: Type[_GenAIHubOrchestrationConfig]
    GenAIHubEmbeddingConfig: Type[_GenAIHubEmbeddingConfig]
    AzureOpenAIO1Config: Type[_AzureOpenAIO1Config]
    PerplexityChatConfig: Type[_PerplexityChatConfig]
    NscaleConfig: Type[_NscaleConfig]
    IBMWatsonXChatConfig: Type[_IBMWatsonXChatConfig]
    IBMWatsonXAIConfig: Type[_IBMWatsonXAIConfig]
    LiteLLMProxyChatConfig: Type[_LiteLLMProxyChatConfig]
    DeepInfraConfig: Type[_DeepInfraConfig]
    ClfAiGatewayConfig: type[_ClfAiGatewayConfig]
    LlamafileChatConfig: Type[_LlamafileChatConfig]
    LMStudioChatConfig: Type[_LMStudioChatConfig]
    LmStudioEmbeddingConfig: Type[_LmStudioEmbeddingConfig]
    IBMWatsonXEmbeddingConfig: Type[_IBMWatsonXEmbeddingConfig]
    VertexAIConfig: Type[_VertexGeminiConfig]  # Alias for VertexGeminiConfig

    from collections.abc import Awaitable

    from litellm.caching.llm_caching_handler import LLMClientCache
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper as _CustomStreamWrapperType
    from litellm.litellm_core_utils.tokenizer import Encoding as _Tokenizer
    from litellm.proxy_auth import ProxyAuthHandler as _ProxyAuthHandlerType
    from litellm.types.guardrails import GuardrailItem
    from litellm.types.llms.bedrock import COHERE_EMBEDDING_INPUT_TYPES
    from litellm.types.proxy.management_endpoints.ui_sso import (
        DefaultTeamSSOParams,
        LiteLLM_UpperboundKeyGenerateParams,
    )
    from litellm.types.utils import (
        BudgetConfig,
        CredentialItem,
        PriorityReservationDict,
        StandardKeyGenerationConfig,
    )
    from litellm.types.utils import ModelResponse as _ModelResponseType
    from litellm.utils import ModelResponseListIterator as _ModelResponseListIterator

    from .llms.aiml.chat.transformation import AIMLChatConfig as AIMLChatConfig
    from .llms.amazon_nova.chat.transformation import (
        AmazonNovaChatConfig as AmazonNovaChatConfig,
    )
    from .llms.azure.audio_transcription.transformation import (
        AzureSpeechAudioTranscriptionConfig as AzureSpeechAudioTranscriptionConfig,
    )
    from .llms.azure.azure import (
        AzureOpenAIAssistantsAPIConfig as AzureOpenAIAssistantsAPIConfig,
    )
    from .llms.azure.chat.gpt_reasoning_transformation import (
        AzureOpenAIGPT5Config as AzureOpenAIGPT5Config,
    )
    from .llms.azure.chat.gpt_transformation import (
        AzureOpenAIConfig as AzureOpenAIConfig,
    )
    from .llms.azure.completion.transformation import (
        AzureOpenAITextConfig as AzureOpenAITextConfig,
    )
    from .llms.baseten.chat import BasetenConfig as BasetenConfig
    from .llms.cerebras.chat import CerebrasConfig as CerebrasConfig
    from .llms.chatgpt.chat.transformation import ChatGPTConfig as ChatGPTConfig
    from .llms.chatgpt.responses.transformation import (
        ChatGPTResponsesAPIConfig as ChatGPTResponsesAPIConfig,
    )
    from .llms.codestral.completion.transformation import (
        CodestralTextCompletionConfig as CodestralTextCompletionConfig,
    )
    from .llms.cometapi.chat.transformation import CometAPIConfig as CometAPIConfig
    from .llms.cometapi.embed.transformation import (
        CometAPIEmbeddingConfig as CometAPIEmbeddingConfig,
    )
    from .llms.dashscope.chat.transformation import (
        DashScopeChatConfig as DashScopeChatConfig,
    )
    from .llms.dashscope.embed.transformation import (
        DashScopeEmbeddingConfig as DashScopeEmbeddingConfig,
    )
    from .llms.dashscope.qwen_ai_platform import (
        QwenAIPlatformChatConfig as QwenAIPlatformChatConfig,
    )
    from .llms.dashscope.qwen_ai_platform import (
        QwenAIPlatformEmbeddingConfig as QwenAIPlatformEmbeddingConfig,
    )
    from .llms.dashscope.qwen_ai_platform import (
        QwenAIPlatformRerankConfig as QwenAIPlatformRerankConfig,
    )
    from .llms.dashscope.qwencloud import (
        QwenCloudChatConfig as QwenCloudChatConfig,
    )
    from .llms.dashscope.qwencloud import (
        QwenCloudEmbeddingConfig as QwenCloudEmbeddingConfig,
    )
    from .llms.dashscope.qwencloud import (
        QwenCloudRerankConfig as QwenCloudRerankConfig,
    )
    from .llms.dashscope.rerank.transformation import (
        DashScopeRerankConfig as DashScopeRerankConfig,
    )
    from .llms.docker_model_runner.chat.transformation import (
        DockerModelRunnerChatConfig as DockerModelRunnerChatConfig,
    )
    from .llms.edenai.audio_transcription.transformation import (
        EdenAIAudioTranscriptionConfig as EdenAIAudioTranscriptionConfig,
    )
    from .llms.edenai.chat.transformation import (
        EdenAIChatConfig as EdenAIChatConfig,
    )
    from .llms.edenai.embedding.transformation import (
        EdenAIEmbeddingConfig as EdenAIEmbeddingConfig,
    )
    from .llms.edenai.image_generation.transformation import (
        EdenAIImageGenerationConfig as EdenAIImageGenerationConfig,
    )
    from .llms.edenai.messages.transformation import (
        EdenAIAnthropicMessagesConfig as EdenAIAnthropicMessagesConfig,
    )
    from .llms.edenai.responses.transformation import (
        EdenAIResponsesAPIConfig as EdenAIResponsesAPIConfig,
    )
    from .llms.edenai.text_to_speech.transformation import (
        EdenAITextToSpeechConfig as EdenAITextToSpeechConfig,
    )
    from .llms.edenai.videos.transformation import (
        EdenAIVideoConfig as EdenAIVideoConfig,
    )
    from .llms.fal_ai.chat.transformation import (
        FalAIChatConfig as FalAIChatConfig,
    )
    from .llms.fal_ai.chat.transformation import (
        FalAIError as FalAIError,
    )
    from .llms.featherless_ai.chat.transformation import (
        FeatherlessAIConfig as FeatherlessAIConfig,
    )
    from .llms.fireworks_ai.chat.transformation import (
        FireworksAIConfig as FireworksAIConfig,
    )
    from .llms.fireworks_ai.completion.transformation import (
        FireworksAITextCompletionConfig as FireworksAITextCompletionConfig,
    )
    from .llms.fireworks_ai.embed.fireworks_ai_transformation import (
        FireworksAIEmbeddingConfig as FireworksAIEmbeddingConfig,
    )
    from .llms.fireworks_ai.responses.transformation import (
        FireworksAIResponsesAPIConfig as FireworksAIResponsesAPIConfig,
    )
    from .llms.friendliai.chat.transformation import (
        FriendliaiChatConfig as FriendliaiChatConfig,
    )
    from .llms.gigachat.chat.transformation import GigaChatConfig as GigaChatConfig
    from .llms.gigachat.embedding.transformation import (
        GigaChatEmbeddingConfig as GigaChatEmbeddingConfig,
    )
    from .llms.github_copilot.chat.transformation import (
        GithubCopilotConfig as GithubCopilotConfig,
    )
    from .llms.github_copilot.embedding.transformation import (
        GithubCopilotEmbeddingConfig as GithubCopilotEmbeddingConfig,
    )
    from .llms.github_copilot.responses.transformation import (
        GithubCopilotResponsesAPIConfig as GithubCopilotResponsesAPIConfig,
    )
    from .llms.heroku.chat.transformation import HerokuChatConfig as HerokuChatConfig
    from .llms.hosted_vllm.chat.transformation import (
        HostedVLLMChatConfig as HostedVLLMChatConfig,
    )
    from .llms.hosted_vllm.embedding.transformation import (
        HostedVLLMEmbeddingConfig as HostedVLLMEmbeddingConfig,
    )
    from .llms.hosted_vllm.responses.transformation import (
        HostedVLLMResponsesAPIConfig as HostedVLLMResponsesAPIConfig,
    )
    from .llms.hyperbolic.chat.transformation import (
        HyperbolicChatConfig as HyperbolicChatConfig,
    )
    from .llms.inception.chat.transformation import (
        InceptionChatConfig as InceptionChatConfig,
    )
    from .llms.inception.completion.transformation import (
        InceptionTextCompletionConfig as InceptionTextCompletionConfig,
    )
    from .llms.jina_ai.embedding.transformation import (
        JinaAIEmbeddingConfig as JinaAIEmbeddingConfig,
    )
    from .llms.lambda_ai.chat.transformation import (
        LambdaAIChatConfig as LambdaAIChatConfig,
    )
    from .llms.lemonade.chat.transformation import (
        LemonadeChatConfig as LemonadeChatConfig,
    )
    from .llms.modelscope.chat.transformation import (
        ModelScopeChatConfig as ModelScopeChatConfig,
    )
    from .llms.moonshot.chat.transformation import (
        MoonshotChatConfig as MoonshotChatConfig,
    )
    from .llms.morph.chat.transformation import MorphChatConfig as MorphChatConfig
    from .llms.nadir.chat.transformation import NadirConfig as NadirConfig
    from .llms.nebius.chat.transformation import NebiusConfig as NebiusConfig
    from .llms.oci.chat.transformation import OCIChatConfig as OCIChatConfig
    from .llms.oci.embed.transformation import OCIEmbeddingConfig as OCIEmbeddingConfig
    from .llms.ovhcloud.chat.transformation import (
        OVHCloudChatConfig as OVHCloudChatConfig,
    )
    from .llms.ovhcloud.embedding.transformation import (
        OVHCloudEmbeddingConfig as OVHCloudEmbeddingConfig,
    )
    from .llms.ragflow.chat.transformation import RAGFlowConfig as RAGFlowConfig
    from .llms.sambanova.chat import SambanovaConfig as SambanovaConfig
    from .llms.sambanova.embedding.transformation import (
        SambaNovaEmbeddingConfig as SambaNovaEmbeddingConfig,
    )
    from .llms.scaledown.chat.transformation import (
        ScaleDownChatConfig as ScaleDownChatConfig,
    )
    from .llms.snowflake.embedding.transformation import (
        SnowflakeEmbeddingConfig as SnowflakeEmbeddingConfig,
    )
    from .llms.v0.chat.transformation import V0ChatConfig as V0ChatConfig
    from .llms.vercel_ai_gateway.chat.transformation import (
        VercelAIGatewayConfig as VercelAIGatewayConfig,
    )
    from .llms.volcengine.chat.transformation import (
        VolcEngineChatConfig as VolcEngineChatConfig,
    )
    from .llms.volcengine.chat.transformation import (
        VolcEngineChatConfig as VolcEngineConfig,
    )
    from .llms.wandb.chat.transformation import WandbConfig as WandbConfig
    from .llms.xai.chat.transformation import XAIChatConfig as XAIChatConfig
    from .llms.zai.chat.transformation import ZAIChatConfig as ZAIChatConfig

    encoding: _Tokenizer

    # Cost calculator functions
    cost_per_token: Callable[..., Tuple[float, float]]
    completion_cost: Callable[..., float]
    response_cost_calculator: Callable[..., float]
    modify_integration: Callable[..., None]

    # Utils functions - type stubs for truly lazy loaded functions only
    # (functions NOT imported via "from .main import *")
    get_response_string: Callable[..., str]
    supports_function_calling: Callable[..., bool]
    supports_web_search: Callable[..., bool]
    supports_tool_search: Callable[..., bool]
    supports_url_context: Callable[..., bool]
    supports_continuation: Callable[..., bool]
    supports_response_schema: Callable[..., bool]
    supports_parallel_function_calling: Callable[..., bool]
    supports_vision: Callable[..., bool]
    supports_audio_input: Callable[..., bool]
    supports_video_input: Callable[..., bool]
    supports_box_questions: Callable[..., bool]
    supports_audio_output: Callable[..., bool]
    supports_system_messages: Callable[..., bool]
    supports_reasoning: Callable[..., bool]
    acreate: Callable[..., Awaitable[_ModelResponseType | _CustomStreamWrapperType]]
    get_max_tokens: Callable[..., int]
    get_model_info: Callable[..., _ModelInfoType]
    register_prompt_template: Callable[..., None]
    validate_environment: Callable[..., dict]
    check_valid_key: Callable[..., bool]
    register_model: Callable[..., None]
    encode: Callable[..., list]
    decode: Callable[..., str]
    calculate_retry_after: Callable[..., float]
    _calculate_retry_after: Callable[..., float]
    should_retry: Callable[..., bool]
    _should_retry: Callable[..., bool]
    get_supported_openai_params: Callable[..., Optional[list]]
    get_api_base: Callable[..., Optional[str]]
    get_first_chars_messages: Callable[..., str]
    get_provider_fields: Callable[..., List]
    get_valid_models: Callable[..., list]
    remove_index_from_tool_calls: Callable[..., None]

    # Response types - truly lazy loaded only (not in main.py or elsewhere)
    ModelResponseListIterator: Type[_ModelResponseListIterator]

    # HTTP handler singletons (created lazily via __getattr__ at runtime)
    module_level_aclient: AsyncHTTPHandler
    module_level_client: HTTPHandler

    from litellm.caching.caching import InMemoryCache

    bedrock_tool_name_mappings: InMemoryCache

    from litellm.integrations.custom_logger import CustomLogger
    from litellm.litellm_core_utils.logging_callback_manager import (
        LoggingCallbackManager,
    )
    from litellm.llms.azure.common_utils import AzureOpenAIError
    from litellm.types.integrations.datadog_llm_obs import DatadogLLMObsInitParams
    from litellm.types.secret_managers.main import (
        KeyManagementSettings,
        KeyManagementSystem,
    )

    logging_callback_manager: LoggingCallbackManager

    from litellm.types.utils import LlmProviders

    provider_list: List[Union[LlmProviders, str]]


_async_client_cleanup_registered = False


def _register_async_client_cleanup_once() -> None:
    global _async_client_cleanup_registered
    if not _async_client_cleanup_registered:
        from litellm.llms.custom_httpx.async_client_cleanup import (
            register_async_client_cleanup,
        )

        register_async_client_cleanup()
        _async_client_cleanup_registered = True


from ._lazy_imports import (
    LitellmModule as _LitellmModule,
)
from ._lazy_imports import (
    lazy_names as _lazy_names,
)
from ._lazy_imports import (
    resolve_lazy_attribute as _resolve_lazy_attribute,
)

_sys.modules[__name__].__class__ = _LitellmModule
__all__ = sorted({name for name in globals() if not name.startswith("_")} | _lazy_names(__name__))  # pyright: ignore[reportUnsupportedDunderAll]  # the lazy names come from the registry


def __getattr__(name: str) -> Any:
    _register_async_client_cleanup_once()
    try:
        return _resolve_lazy_attribute(__name__, name)
    except AttributeError:
        package: Final = _sys.modules[__name__]
        assert isinstance(package, _LitellmModule)
        return _LitellmModule.__getattr__(package, name)


def __dir__() -> Sequence[str]:
    return sorted(set(globals()) | _lazy_names(__name__))


# LITELLM_DISABLE_LAZY_LOADING resolves every lazy attribute of `litellm` and `litellm.utils` at `import litellm`, so
# HTTP recorders such as VCR start after the tokenizer and clients are ready (#18659), and a process that forks workers
# after import shares those modules with them. Provider cost modules still load on the first cost calculation that
# needs them
if os.getenv("LITELLM_DISABLE_LAZY_LOADING", "").lower() in ("1", "true", "yes", "on"):
    _register_async_client_cleanup_once()

    from ._lazy_imports import load_all

    load_all()
elif os.getenv("LITELLM_LAZY_LOADING", "").lower() not in ("1", "true", "yes", "on"):
    _register_async_client_cleanup_once()

    from ._lazy_imports import load_names_that_were_eager

    load_names_that_were_eager()


mark_litellm_import_complete()

if _gc_paused:
    _gc.set_threshold(*_gc_thresholds)
