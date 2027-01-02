# What is this?
## Common Utility file for Logging handler
# Logging function -> log the exact model details + what's being sent | Non-Blocking
import asyncio
import copy
import datetime
import functools
import itertools
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback
import weakref
from collections.abc import Awaitable, Callable, Coroutine, Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, replace
from datetime import datetime as dt_object
from enum import Enum
from functools import lru_cache
from types import CoroutineType, FunctionType, MappingProxyType, MethodType, TracebackType
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, NamedTuple, Protocol, TypeAlias, TypeVar, cast

from httpx import Response, Timeout
from openai import AsyncStream as OpenAIAsyncStream
from openai import Stream as OpenAIStream
from pydantic import AllowInfNan, BaseModel, JsonValue, NonNegativeFloat, TypeAdapter, ValidationError
from typing_extensions import TypedDict

import litellm
from litellm._internal_context import (
    in_mirrored_call,
    outside_mirrored_call,
    post_response_phase,
    request_parent_otel_span,
)
from litellm._lazy_imports import get_token_counter_new
from litellm._logging import (
    is_debugging_on,
    redact_string,
    session_id_var,
    set_session_id,
    set_trace_id,
    trace_id_var,
    verbose_logger,
)
from litellm._uuid import uuid
from litellm._version import version as litellm_version
from litellm.batches.batch_utils import RecordedBatchCost, handle_completed_batch
from litellm.caching.caching import DualCache
from litellm.caching.caching_handler import LLMCachingHandler
from litellm.caching.redis_batch import flush_post_call_redis_batches
from litellm.constants import (
    DEFAULT_MOCK_RESPONSE_COMPLETION_TOKEN_COUNT,
    DEFAULT_MOCK_RESPONSE_PROMPT_TOKEN_COUNT,
    EMPTY_MAPPING,
    FAILED_PROMPT_TOKEN_ESTIMATE_KEY,
    INTERNAL_CALLBACK_NAMES,
    KUBERNETES_POD_ROUTING_KEY,
    LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED,
    LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL,
    LOGGING_WORKER_MAX_TIME_PER_COROUTINE,
    PROVIDER_REQUEST_ID_HEADERS,
    REALTIME_METERED_USAGE_KEY,
    REDACTED_BY_LITELLM,
    REDACTED_HEADER_VALUE,
)
from litellm.cost.entry import get_response_cost_from_hidden_params
from litellm.cost.realtime.calculator import (
    BaseTokenUsageProcessor,
    RealtimeAPITokenUsageProcessor,
    ResponsesWebSocketTokenUsageProcessor,
)
from litellm.cost.shared.batch_rates import own_batch_rates
from litellm.cost.shared.finalization import FinalizedCost, PreparedCost
from litellm.cost.shared.guardrail_cost import (
    bedrock_guardrail_trace,
    cost_breakdown_with_guardrail,
    guardrail_information_cost,
    is_str_keyed_dict,
    native_bedrock_guardrail_information,
    object_items,
    object_mapping,
    with_guardrail_entry,
)
from litellm.cost.shared.model_resolution import (
    base_model_for_pricing,
    base_model_pricing_provider,
    bedrock_arn_without_rates,
    declared_cost_map_pricing,
    foreign_deployment_model_info,
    pricing_entry_for_cost_calc,
    select_model_name_for_cost_calc,
)
from litellm.cost.shared.ptu import additional_headers_of, call_is_covered_by_ptu, deployment_model_info
from litellm.cost.shared.response_costs import billed_flat_cost, provider_stated_cost_is_overridden
from litellm.cost.shared.response_usage import decisions_usage, get_usage_object, served_service_tier
from litellm.cost.shared.tool_call_cost_tracking import (
    StandardBuiltInToolCostTracking,
)
from litellm.cost.shared.usage import (
    InteractionsUsageObjectTransformation,
)
from litellm.cost.shared.zero_cost_diagnostic import (
    diagnose_unpriced_bedrock_arn,
    diagnose_zero_cost,
    is_explicitly_free_usage,
    is_priced_zero_token_usage,
    zero_cost_warning,
)
from litellm.exceptions import (
    CONTEXT_LENGTH_EXCEEDED_CODE,
    BudgetExceededError,
    logged_class_name,
    validate_rate_limit_category,
    validate_rate_limit_type,
)
from litellm.integrations.agentops import AgentOps
from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook
from litellm.integrations.arize.arize import ArizeLogger
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import LITELLM_PACKAGES, CustomLogger, subclass_overrides_hook
from litellm.integrations.custom_logger_v2 import derivations as v2_derive
from litellm.integrations.custom_logger_v2.call import CallFacts, CallIds, CallKind, CallTarget, CallTiming
from litellm.integrations.custom_logger_v2.dispatcher import RequestScope
from litellm.integrations.custom_logger_v2.enums import Field, Hook
from litellm.integrations.custom_logger_v2.field_sources import NO_SOURCES, FieldSource, HookArgs, with_sources
from litellm.integrations.custom_logger_v2.host import get_dispatcher
from litellm.integrations.custom_logger_v2.legacy import (
    Admit,
    KwargsFields,
    SyncLegacyBinding,
    hook_subscribers,
    kwargs_after,
    kwargs_patch,
    run_subscribers,
    run_subscribers_sync,
)
from litellm.integrations.custom_logger_v2.logger import CustomLoggerV2
from litellm.integrations.custom_logger_v2.manifest import LegacyBinding
from litellm.integrations.custom_logger_v2.outcomes import Patch
from litellm.integrations.custom_logger_v2.rust import RustLogger
from litellm.integrations.custom_logger_v2.selection import RequestSelection
from litellm.integrations.deepeval.deepeval import DeepEvalLogger
from litellm.integrations.langtrace import langtrace_trace_endpoint
from litellm.integrations.mlflow import MlflowLogger
from litellm.integrations.sqs import SQSLogger
from litellm.litellm_core_utils import model_cost_table
from litellm.litellm_core_utils.add_retry_fallback_headers import get_hidden_params_dict
from litellm.litellm_core_utils.agentic_followup_failure import ServedRound
from litellm.litellm_core_utils.aws_partition import strip_to_bedrock_arn
from litellm.litellm_core_utils.batch_utils import (
    POLLED_BATCH_COST_IS_FINAL_KWARG,
    POLLED_BATCH_ID_KWARG,
    batch_cost_is_final,
)
from litellm.litellm_core_utils.classifier_logging import (
    ClassifierAudit,
    classifier_audit_fields,
    classifier_input_snapshot,
    is_classifier_call,
)
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    claude_subscription_covers_cost,
    claude_subscription_usage,
    decoded_json_object,
    finite_cost,
    get_metadata_variable_name_from_kwargs,
    get_or_create_metadata_bucket,  # pyright: ignore[reportUnknownVariableType]  # only creates the shared metadata bucket here
    get_parent_otel_span_from_kwargs,
    get_provider_response_headers_from_hidden_params,
    has_attributes,
    is_expected_client_error,
    native_messages_reported_cost,
    prompt_management_callback_names,
    provider_reported_usage_cost,
    proxy_stamped_kubernetes_pod_routing,
    proxy_stamped_used_client_oauth_token,
    reconstruct_model_name,
    reports_native_messages_cost,
    require_attributes,
    set_response_cost_in_hidden_params,
    single_log_line,
    subscript,
    with_own_nested_containers,
)
from litellm.litellm_core_utils.error_normalization import normalize_error
from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
from litellm.litellm_core_utils.guardrail_token_map import GuardrailTokenMaps
from litellm.litellm_core_utils.hidden_params import (
    HIDDEN_PARAMS_ATTR,
    get_hidden_params,
    served_from_cache,
    set_hidden_param,
    set_hidden_params,
)
from litellm.litellm_core_utils.internal_call_metadata import (
    MODEL_ACCESS_GROUP_METADATA_KEY,
    is_unbilled_non_inference_call,
)
from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import LiteLLMResponseObjectHandler
from litellm.litellm_core_utils.logging_utils import (
    content_leaves,
    logged_call_details,
    logged_call_input,
    logged_request_body,
    logged_request_messages,
    logs_provider_request,
    truncate_base64_in_messages,
    truncate_base64_in_messages_async,
)
from litellm.litellm_core_utils.model_param_helper import ModelParamHelper
from litellm.litellm_core_utils.per_call_pricing import without_request_price_mark
from litellm.litellm_core_utils.provider_error_fields import relayed_provider_specific_fields
from litellm.litellm_core_utils.ptu_pricing import is_spilled_over_ptu_request
from litellm.litellm_core_utils.redact_messages import (
    DEEPCOPY_REFUSALS,
    call_details_for_callbacks,
    fully_redacted_response_obj_for_custom_logger,
    is_redacted_no_log_call,
    keeps_mcp_tool_arguments,
    logged_content_fingerprint,
    logs_without_prompt_fields_once_masked,
    opted_out_of_message_logging,
    recovered_provider_errors_for_logging,
    redact_message_input_output_from_logging,
    redacted_model_call_details_for_custom_logger,
    redacted_standard_logging_payload,
    should_redact_message_logging,
    with_own_containers,
)
from litellm.litellm_core_utils.served_output_texts import (
    SERVED_OUTPUT_TEXTS_KEY,
    overlay_served_output_texts,
    served_output_texts,
    with_served_output_texts,
)
from litellm.litellm_core_utils.service_tier_utils import get_served_service_tier, usage_with_service_tier
from litellm.litellm_core_utils.socket_logging import settles_socket_turn, socket_turn_settled
from litellm.litellm_core_utils.thread_pool_executor import executor
from litellm.litellm_core_utils.tool_fields import (
    BRIDGED_TOOL_NAMES_KWARG,
    BridgedTool,
    BridgedToolNames,
    full_names_by_sent_name,
    with_renamed_tool_calls,
)
from litellm.llms.anthropic.messages.native.fake_stream_iterator import FakeAnthropicMessagesStreamIterator
from litellm.llms.base_llm.ocr.transformation import OCRResponse
from litellm.llms.base_llm.search.transformation import SearchResponse
from litellm.llms.custom_httpx.first_output_deadline import outside_first_output_deadline
from litellm.llms.vertex_ai.request_labels import is_vertex_labels_header
from litellm.responses.utils import ResponseAPILoggingUtils, ResponsesAPIRequestUtils
from litellm.types.agents import LiteLLMSendMessageResponse
from litellm.types.containers.main import ContainerObject
from litellm.types.decisions import DecisionsResponse, OpenAIDecisionResponse
from litellm.types.extraction import ExtractionResponse
from litellm.types.integrations.custom_logger_v2 import Outcome
from litellm.types.integrations.s3_v2 import S3PartitionGranularity
from litellm.types.interactions import (
    InteractionsAPIResponse,
    InteractionsAPIStreamingResponse,
)
from litellm.types.litellm_params import STREAM_USAGE_INJECTED_FIELD, STREAM_USAGE_STRIPPED_FIELD
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionSystemMessage,
    FineTuningJob,
    HttpxBinaryResponseContent,
    OpenAIFileObject,
    OpenAIModerationResponse,
    ResponseAPIUsage,
    ResponseCompletedEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponsesAPIResponse,
)
from litellm.types.llms.vertex_ai import GenerateContentResponseBody, UsageMetadata
from litellm.types.mcp import MCPPostCallResponseObject
from litellm.types.prompts.init_prompts import PromptSpec
from litellm.types.rerank import RerankResponse, get_rerank_usage
from litellm.types.responses.streaming_websocket import ResponsesWsTurnTokenReserver
from litellm.types.router import RouterRateLimitError, SilentExperimentFlag
from litellm.types.utils import (
    DEPLOYMENT_SCOPED_PRICING_FIELDS,
    AgenticLoopParams,
    CachingDetails,
    CallTypes,
    CostBreakdown,
    CostPerToken,
    CustomPricingLiteLLMParams,
    DynamicPromptManagementParamLiteral,
    EmbeddingResponse,
    FailureLoggedCost,
    GuardrailStatus,
    ImageResponse,
    LiteLLMBatch,
    LiteLLMLoggingBaseClass,
    LiteLLMRealtimeStreamLoggingObject,
    ModelInfo,
    ModelResponse,
    ModelResponseStream,
    RawRequestTypedDict,
    RebuiltStreamLogprobs,
    StandardBuiltInToolsParams,
    StandardCallbackDynamicParams,
    StandardLoggingAdditionalHeaders,
    StandardLoggingHiddenParams,
    StandardLoggingMCPToolCall,
    StandardLoggingMetadata,
    StandardLoggingModelCostFailureDebugInformation,
    StandardLoggingModelInformation,
    StandardLoggingPayload,
    StandardLoggingPayloadErrorInformation,
    StandardLoggingPayloadStatus,
    StandardLoggingPayloadStatusFields,
    StandardLoggingPromptManagementMetadata,
    StandardLoggingRecoveredProviderError,
    StandardLoggingVectorStoreRequest,
    StandardLoggingZeroCostDiagnostic,
    TextCompletionResponse,
    TranscriptionResponse,
    Usage,
    batch_chat_usage,
)
from litellm.types.videos.main import VideoObject
from litellm.types.videos.utils import POLLED_VIDEO_STATUS_KWARG
from litellm.utils import (
    get_base_model_from_metadata,
    get_base_model_info_for_call,
    get_model_info_for_call,
    model_info_lookup_api_key,
    print_verbose,
    sent_bearer_credential,
)

from ..integrations.argilla import ArgillaLogger
from ..integrations.arize.arize_phoenix import ArizePhoenixLogger
from ..integrations.athina import AthinaLogger
from ..integrations.azure_sentinel.azure_sentinel import AzureSentinelLogger
from ..integrations.azure_storage.azure_storage import AzureBlobStorageLogger
from ..integrations.clickhouse.clickhouse_spend_logger import ClickHouseSpendLogger
from ..integrations.custom_prompt_management import CustomPromptManagement
from ..integrations.datadog.datadog import DataDogLogger
from ..integrations.datadog.datadog_llm_obs import DataDogLLMObsLogger
from ..integrations.datadog.datadog_metrics import DatadogMetricsLogger
from ..integrations.dotprompt import DotpromptManager
from ..integrations.dynamodb import DyanmoDBLogger
from ..integrations.galileo import GalileoObserve
from ..integrations.gcs_bucket.gcs_bucket import GCSBucketLogger
from ..integrations.gcs_pubsub.pub_sub import GcsPubSubLogger
from ..integrations.greenscale import GreenscaleLogger
from ..integrations.helicone import HeliconeLogger
from ..integrations.humanloop import HumanloopLogger
from ..integrations.lago import LagoLogger
from ..integrations.langfuse.langfuse import LangFuseLogger
from ..integrations.langfuse.langfuse_handler import LangFuseHandler
from ..integrations.langfuse.langfuse_prompt_management import LangfusePromptManagement
from ..integrations.langsmith import LangsmithLogger
from ..integrations.litellm_agent import LiteLLMAgentModelResolver
from ..integrations.literal_ai import LiteralAILogger
from ..integrations.logfire_logger import LogfireLevel, LogfireLogger
from ..integrations.lunary import LunaryLogger
from ..integrations.newrelic import NewRelicLogger
from ..integrations.openmeter import OpenMeterLogger
from ..integrations.opik.opik import OpikLogger
from ..integrations.pointfive import PointFiveLogger
from ..integrations.posthog import PostHogLogger
from ..integrations.prompt_layer import PromptLayerLogger
from ..integrations.s3 import S3Logger
from ..integrations.traceloop import TraceloopLogger
from ..integrations.zerobus import ZerobusLogger
from .exception_mapping_utils import _get_response_headers
from .initialize_dynamic_callback_params import (
    get_trusted_callback_params,
)
from .initialize_dynamic_callback_params import (
    initialize_standard_callback_dynamic_params as _initialize_standard_callback_dynamic_params,
)
from .specialty_caches.dynamic_logging_cache import DynamicLoggingCache
from .specialty_caches.service_trace_id_cache import in_memory_trace_id_cache

if TYPE_CHECKING:
    from mcp.types import CallToolResult, EmbeddedResource, ImageContent, TextContent

    from litellm.cost.shared.token_cost import BilledTokenRates
    from litellm.integrations.otel.logger import OpenTelemetryV2
    from litellm.integrations.otel.model.config import ExporterSpec, OpenTelemetryV2Config
    from litellm.integrations.shadow_eval_logger import GuardrailRequestSnapshot
    from litellm.litellm_core_utils.logging_worker import LoggingWorker
    from litellm.llms.anthropic.chat.transformation import AnthropicConfig
    from litellm.llms.base_llm.passthrough.transformation import PassthroughStreamCollector
    from litellm.proxy.hooks.autorouter_baseline_cache import BaselineCacheContext, CapturedBaselineObservation
    from litellm.proxy.hooks.search_free_tier import SearchAllowanceAllocation
    from litellm.types.llms.base import HiddenParams
try:
    from litellm_enterprise.enterprise_callbacks.callback_controls import (
        EnterpriseCallbackControls,
    )
    from litellm_enterprise.litellm_core_utils.litellm_logging import (
        StandardLoggingPayloadSetup as EnterpriseStandardLoggingPayloadSetup,
    )

    from litellm.integrations.generic_api.generic_api_callback import GenericAPILogger

    EnterpriseStandardLoggingPayloadSetupVAR: type[EnterpriseStandardLoggingPayloadSetup] | None = (
        EnterpriseStandardLoggingPayloadSetup
    )
except Exception as e:
    verbose_logger.debug("[Non-Blocking] Unable to import GenericAPILogger - LiteLLM Enterprise Feature - %s", e)
    GenericAPILogger = CustomLogger
    EnterpriseCallbackControls = None
    EnterpriseStandardLoggingPayloadSetupVAR = None


class _EnterpriseAlertingLoggers(NamedTuple):
    pagerduty: type[CustomLogger]
    resend_email: type[CustomLogger]
    sendgrid_email: type[CustomLogger]
    smtp_email: type[CustomLogger]


class BridgedChatRequest(NamedTuple):
    optional_params: Mapping[str, object]
    litellm_params: Mapping[str, object]


@functools.cache
def _enterprise_alerting_loggers() -> _EnterpriseAlertingLoggers:
    try:
        from litellm_enterprise.enterprise_callbacks.pagerduty.pagerduty import PagerDutyAlerting
        from litellm_enterprise.enterprise_callbacks.send_emails.resend_email import ResendEmailLogger
        from litellm_enterprise.enterprise_callbacks.send_emails.sendgrid_email import SendGridEmailLogger
        from litellm_enterprise.enterprise_callbacks.send_emails.smtp_email import SMTPEmailLogger
    except Exception as e:
        verbose_logger.debug(
            "[Non-Blocking] Unable to import enterprise alerting loggers - LiteLLM Enterprise Feature - %s",
            e,
        )
        return _EnterpriseAlertingLoggers(CustomLogger, CustomLogger, CustomLogger, CustomLogger)
    return _EnterpriseAlertingLoggers(PagerDutyAlerting, ResendEmailLogger, SendGridEmailLogger, SMTPEmailLogger)


if TYPE_CHECKING:
    from litellm.integrations.generic_api.generic_api_callback import (
        GenericAPILogger as _GenericAPILoggerCls,
    )

    _GENERIC_API_LOGGER_CLS: Final = _GenericAPILoggerCls
else:
    _GENERIC_API_LOGGER_CLS: Final = GenericAPILogger
_in_memory_loggers: Final[list[CustomLogger]] = []

_STANDARD_LOGGING_METADATA_RESOLVED_KEYS: Final[frozenset[str]] = frozenset(
    (
        "used_client_oauth_token",
        "claude_subscription_usage",
        "usage_object",
        KUBERNETES_POD_ROUTING_KEY,
        "is_silent_experiment",
    )
)
_STANDARD_LOGGING_METADATA_KEYS: Final[frozenset[str]] = (
    frozenset(StandardLoggingMetadata.__annotations__.keys()) - _STANDARD_LOGGING_METADATA_RESOLVED_KEYS
)


def _get_provider_request_id(original_exception: Exception) -> str | None:
    try:
        error_response: Final = getattr(original_exception, "response", None)
        header_sources: Final = (
            _get_response_headers(original_exception),
            getattr(error_response, "headers", None),
            getattr(original_exception, "litellm_response_headers", None),
        )
        return next(
            (
                str(value)
                for expected_header_name in PROVIDER_REQUEST_ID_HEADERS
                for headers in header_sources
                if isinstance(headers, Mapping)
                for header_name, value in headers.items()
                if isinstance(header_name, str) and header_name.lower() == expected_header_name and value
            ),
            None,
        )
    except Exception:
        return None


### GLOBAL VARIABLES ###

# Cache custom pricing keys as frozenset for O(1) lookups instead of looping through 49 keys
_CUSTOM_PRICING_KEYS: Final[frozenset[str]] = frozenset(CustomPricingLiteLLMParams.model_fields.keys())
_CLIENT_DISCONNECTED_ERROR_INFORMATION: Final[StandardLoggingPayloadErrorInformation] = {
    "error_code": str(LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED),
    "error_message": "Client disconnected the request",
    "error_class": "ClientDisconnected",
}
_METADATA_MAPPING: Final = TypeAdapter(Mapping[str, object])
_REQUEST_MAPPING: Final = TypeAdapter(Mapping[str, object])
_RESPONSE_MAPPING: Final = TypeAdapter(Mapping[str, object])
_MODEL_INFO_CUSTOM_PRICING_KEYS: Final[frozenset[str]] = _CUSTOM_PRICING_KEYS | DEPLOYMENT_SCOPED_PRICING_FIELDS
_LOGGING_OWNED_BILLING_FIELDS: Final = frozenset(
    {"failed_attempts_billed_on_success", "failed_attempt_deployments_billed_on_success", "cache_hit"}
)
COMBINED_USAGE_BILLING_KWARGS: Final = frozenset({"failed_attempts_billed_on_success", "continued_partial_usage"})
COMPLETED_INTERACTION_EVENT_TYPES: Final = frozenset({"interaction.completed", "interaction.complete"})


def _without_logging_owned_billing_fields(request_fields: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in request_fields.items() if key not in _LOGGING_OWNED_BILLING_FIELDS}


_UNSERIALIZABLE_METADATA_KEYS: Final[frozenset[str]] = frozenset(
    ("user_api_key_auth", "user_api_key_budget_reservation")
)

sentry_sdk_instance = None
capture_exception = None
add_breadcrumb = None
slack_app = None
alerts_channel = None
heliconeLogger = None
athinaLogger = None
promptLayerLogger = None
logfireLogger = None
weightsBiasesLogger = None
customLogger = None
langFuseLogger = None
openMeterLogger = None
lagoLogger: Final = None
dataDogLogger = None
prometheusLogger = None
dynamoLogger = None
s3Logger = None
greenscaleLogger = None
lunaryLogger = None
deepevalLogger = None
callback_list: Final[list[str] | None] = []
user_logger_fn: Final = None
additional_details: Final[dict[str, str] | None] = {}
local_cache: Final[dict[str, str] | None] = {}
last_fetched_at: Final = None
last_fetched_at_keys: Final = None


####
in_memory_dynamic_logger_cache: Final = DynamicLoggingCache()

_ORIGINAL_RESPONSE_NOT_RETAINED: Final = '{"litellm_note":"raw response not retained"}'
_ORIGINAL_RESPONSE_READER_CALLBACK_NAMES: Final = frozenset({"athina", "sentry", "wandb"})


def _attribute_defined_on(owner: object, name: str) -> object:
    return getattr(owner, "__dict__", {}).get(name)


def _is_first_party_module_name(module_name: str) -> bool:
    return module_name.partition(".")[0] in LITELLM_PACKAGES


def _is_defined_by_litellm(definition: object) -> bool:
    module_name: Final = getattr(definition, "__module__", None)
    qualname: Final = getattr(definition, "__qualname__", None)
    if not isinstance(module_name, str) or not isinstance(qualname, str):
        return False
    if not _is_first_party_module_name(module_name):
        return False
    return functools.reduce(_attribute_defined_on, qualname.split("."), sys.modules.get(module_name)) is definition


def _callback_definition(owner: object) -> object:
    if isinstance(owner, RustLogger) and _is_first_party_module_name(type(owner).__module__):
        return RustLogger
    return owner if isinstance(owner, FunctionType | type) else type(owner)


def _callback_may_read_original_response(callback: object) -> bool:
    if isinstance(callback, str):
        return callback in _ORIGINAL_RESPONSE_READER_CALLBACK_NAMES
    owner: Final = callback.__self__ if isinstance(callback, MethodType) else callback
    if type(owner) is CustomLogger or not _is_defined_by_litellm(_callback_definition(owner)):
        return True
    return getattr(owner, "reads_original_response", False) is True


# Cached lazy import for PrometheusLogger
# Module-level cache to avoid repeated imports while preserving memory benefits
_PrometheusLogger = None


def _get_cached_prometheus_logger():
    """
    Get cached PrometheusLogger class.
    Lazy imports on first call to avoid loading prometheus.py and utils.py at import time (60MB saved).
    Subsequent calls use cached class for better performance.
    """
    global _PrometheusLogger
    if _PrometheusLogger is None:
        from litellm.integrations.prometheus import PrometheusLogger

        _PrometheusLogger = PrometheusLogger
    return _PrometheusLogger


class RawRequestCaptured(Exception):
    pass


_DEPLOYMENT_PRICING_KEYS: Final = (
    "input_cost_per_token",
    "output_cost_per_token",
    "input_cost_per_token_batches",
    "output_cost_per_token_batches",
    "input_cost_per_token_above_200k_tokens_batches",
    "input_cost_per_token_above_272k_tokens_batches",
    "output_cost_per_token_above_200k_tokens_batches",
    "output_cost_per_token_above_272k_tokens_batches",
    "cache_read_input_token_cost_batches",
    "cache_read_input_token_cost_above_200k_tokens_batches",
    "cache_read_input_token_cost_above_272k_tokens_batches",
    "cache_creation_input_token_cost_batches",
    "cache_creation_input_token_cost_above_200k_tokens_batches",
    "cache_creation_input_token_cost_above_272k_tokens_batches",
    "ocr_cost_per_page",
    "ocr_cost_per_page_batches",
    "annotation_cost_per_page",
    "annotation_cost_per_page_batches",
    "ocr_add_on_cost_per_page",
    "ocr_query_fields_cost_per_page",
)
_INPUT_PRICING_KEY_PREFIXES: Final = (
    "input_cost_per_token",
    "cache_read_input_token_cost",
    "cache_creation_input_token_cost",
)
_OUTPUT_PRICING_KEY_PREFIXES: Final = ("output_cost_per_token",)
_BATCH_PRICING_KEY_SUFFIX: Final = "_batches"


_NO_CARRIED_RATES: Final[Mapping[str, object]] = MappingProxyType({})


def _published_direction(
    published: ModelInfo, registered: Mapping[str, object], flat_key: str, prefixes: tuple[str, ...]
) -> Mapping[str, object]:
    return MappingProxyType(
        {
            key: value
            for key, value in published.items()
            if registered.get(key) is None
            and (key == flat_key or (key.startswith(prefixes) and key.endswith(_BATCH_PRICING_KEY_SUFFIX)))
        }
    )


def registered_model_info(model_id: str) -> ModelInfo:
    """``get_model_info`` for a cost-map key, under the provider its own cost-map row names. A deployment id can also
    read as another provider's model name, and the lookup would otherwise infer that provider and miss the row."""
    registered: Final = as_str_mapping(model_cost_table.published().get(model_id))
    provider: Final = registered.get("litellm_provider") if registered is not None else None
    return litellm.utils.get_model_info_for_call(model_id, provider if isinstance(provider, str) else None, None, None)


def deployment_pricing_model_info(model_id: str | None, deployment_model: str | None) -> ModelInfo | None:
    """Pricing the router registered under this deployment's model_info.id.

    Returns None when the deployment declares no pricing of its own, so the
    caller falls back to the global cost map. The raw registration is what
    decides that: the router registers an entry for every deployment, and
    get_model_info fills absent costs with 0, so asking it directly cannot
    tell "configured as free" apart from "no pricing configured". A deployment
    may declare only one side of its pricing, so the side it leaves out keeps
    the model's published standard rate and every published batch rate for
    that direction (flat, long-context tier, cached, cache write) instead of
    billing as zero. Ownership is per token direction: declaring the flat
    standard or flat batch rate for a direction takes that whole direction, so
    a published batch rate can never displace a standard rate the deployment
    configured itself. A tier-only override keeps every published rate it left
    out. OCR per-page rates count as declared pricing too; they pass through as
    registered and ``ocr_batch_cost`` layers the published rate under each
    per-page family the deployment leaves out.
    """
    if model_id is None:
        return None
    registered: Final = litellm.model_cost.get(model_id)
    if not isinstance(registered, dict) or not any(registered.get(key) is not None for key in _DEPLOYMENT_PRICING_KEYS):
        return None
    try:
        merged: Final = registered_model_info(model_id).copy()
    except Exception:  # noqa: BLE001  # get_model_info raises for ids it cannot resolve a provider for
        return None
    published: Final = _published_pricing(deployment_model)
    own_prices: Final = as_str_mapping(model_cost_table.published().get(model_id)) or {}
    own_batch: Final = {field: rate.rate for field, rate in own_batch_rates(own_prices, published).items()}
    if published is None:
        return {**merged, **own_batch}  # pyright: ignore[reportReturnType]  # batch rate fields of ModelInfo
    declares_input: Final = (
        registered.get("input_cost_per_token") is not None or registered.get("input_cost_per_token_batches") is not None
    )
    declares_output: Final = (
        registered.get("output_cost_per_token") is not None
        or registered.get("output_cost_per_token_batches") is not None
    )
    carried_input: Final = (
        _NO_CARRIED_RATES
        if declares_input
        else _published_direction(published, registered, "input_cost_per_token", _INPUT_PRICING_KEY_PREFIXES)
    )
    carried_output: Final = (
        _NO_CARRIED_RATES
        if declares_output
        else _published_direction(published, registered, "output_cost_per_token", _OUTPUT_PRICING_KEY_PREFIXES)
    )
    priced: Final[ModelInfo] = {  # pyright: ignore[reportAssignmentType]  # carried keys are ModelInfo rates
        **merged,
        **carried_input,
        **carried_output,
        **own_batch,
    }
    return priced


def batch_pricing_model_info(
    model_id: str | None,
    deployment_model: str | None,
    base_model: object = None,
    custom_llm_provider: str | None = None,
) -> ModelInfo | None:
    """``deployment_pricing_model_info``, or the cost map row of the ``base_model`` a deployment with no price of its
    own names, so a batch bills the same model its other calls do. ``base_model`` is the one set in the deployment's
    ``litellm_params``, which wins over the ``model_info`` one the router registered"""
    declared: Final = deployment_pricing_model_info(model_id=model_id, deployment_model=deployment_model)
    if declared is not None or model_id is None:
        return declared
    registered: Final = as_str_mapping(model_cost_table.published().get(model_id)) or {}
    priced_base_model: Final = base_model_for_pricing(base_model) or base_model_for_pricing(
        registered.get("base_model")
    )
    if priced_base_model is None:
        return None
    published: Final = _batch_base_model_pricing(priced_base_model, deployment_model, custom_llm_provider)
    if published is None:
        return None
    return {**published, "batch_pricing_from_base_model": True}


def _batch_base_model_pricing(
    priced_base_model: str, deployment_model: str | None, custom_llm_provider: str | None
) -> ModelInfo | None:
    try:
        provider: Final = (
            litellm.get_llm_provider(model=deployment_model, custom_llm_provider=custom_llm_provider)[1]
            if deployment_model
            else custom_llm_provider
        )
        return litellm.utils.get_model_info_for_call(
            priced_base_model, base_model_pricing_provider(priced_base_model, provider) or provider, None, None
        )
    except Exception:  # noqa: BLE001  # no row for the base model under the deployment's provider
        return _published_pricing(priced_base_model)


def _published_pricing(deployment_model: str | None) -> ModelInfo | None:
    """The cost map's own entry for the deployment's model, when it resolves."""
    if deployment_model is None:
        return None
    try:
        return litellm.utils.get_model_info_for_call(deployment_model, None, None, None)
    except Exception:  # noqa: BLE001  # no published entry to layer the declared rates over
        return None


def resolve_vertex_location_for_cost(
    custom_llm_provider: str | None,
    litellm_params: Mapping[str, object] | None,
    optional_params: Mapping[str, object] | None,
    model: str | None,
) -> str | None:
    """
    The Vertex AI location a request was served from, resolved the same way
    dispatch resolves it, so regional deployments price with the
    regional-endpoint uplift. None for non-Vertex providers.

    Chat dispatch reads the location from request kwargs, which reach this
    logging object through optional_params: on the proxy the logging object is
    created before the router picks a deployment, so the deployment's location
    never lands in litellm_params.
    """
    if custom_llm_provider is None or not custom_llm_provider.startswith("vertex_ai"):
        return None
    from litellm.llms.vertex_ai.vertex_llm_base import VertexBase

    empty: Final[Mapping[str, object]] = MappingProxyType({})
    configured_location: Final = (
        VertexBase.explicit_vertex_ai_location(optional_params or empty)
        or VertexBase.explicit_vertex_ai_location(litellm_params or empty)
        or VertexBase.safe_get_vertex_ai_location(empty)
    )
    return VertexBase.get_vertex_region(configured_location, model)


def resolve_mantle_region_for_cost(
    custom_llm_provider: str | None,
    litellm_params: Mapping[str, object] | None,
    model: str | None = None,
) -> str | None:
    if custom_llm_provider == "bedrock" and model is not None and model.removeprefix("bedrock/").startswith("mantle/"):
        from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM

        return BaseAWSLLM().get_aws_region_name(dict(litellm_params or MappingProxyType({})), model=model)
    if custom_llm_provider != "bedrock_mantle":
        return None
    from litellm.llms.bedrock_mantle.common_utils import resolve_mantle_region

    return resolve_mantle_region(litellm_params or MappingProxyType({}))


_PER_CALL_LITELLM_PARAM_DICTS: Final = frozenset({"metadata", "litellm_metadata"})
_LITELLM_PARAMS: Final = TypeAdapter(dict[str, object])
_SERVED_ANTHROPIC_BODY: Final = TypeAdapter(dict[str, object])
_GOOGLE_USAGE_FIELDS: Final = frozenset(UsageMetadata.__annotations__)
_REDACTED_RESULT: Final = TypeAdapter(object)
_LoggableMessages: TypeAlias = str | list[object] | dict[str, object] | None
_LOGGABLE_MESSAGES: Final = TypeAdapter[_LoggableMessages](_LoggableMessages)
_AGENT_PRICE: Final[TypeAdapter[float]] = TypeAdapter(Annotated[NonNegativeFloat, AllowInfNan(False)])
_DECODED_BODY: Final = TypeAdapter(object)
_LoggedResponse = TypeVar("_LoggedResponse")
_LoggedMessages = TypeVar("_LoggedMessages")
_Isolated = TypeVar("_Isolated")
_NO_REQUEST_SNAPSHOT: Final[Mapping[str, object]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class A2AAgentBilling:
    agent_id: str | None
    cost_per_query: object


_GUARDRAIL_INFORMATION_KEY: Final = "standard_logging_guardrail_information"


def _without_guardrail_information(metadata: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in metadata.items() if key != _GUARDRAIL_INFORMATION_KEY}


def _provider_response_id(source: object) -> str | None:
    mapping: Final = as_str_mapping(source)
    candidate: Final = mapping.get("id") if mapping is not None else getattr(source, "id", None)
    return candidate if isinstance(candidate, str) and candidate else None


def prompt_management_hooks_will_run(
    non_default_params: Mapping[str, object],
    prompt_id: str | None = None,
    tools: Sequence[Mapping[str, object]] | None = None,
) -> bool:
    if prompt_id:
        return True

    model: Final = non_default_params.get("model", "")
    if isinstance(model, str) and model.startswith("litellm_agent/"):
        return True

    return _prompt_management_hooks_run_without_prompt_id(non_default_params, tools)


def _prompt_management_hooks_run_without_prompt_id(
    non_default_params: Mapping[str, object],
    tools: Sequence[Mapping[str, object]] | None,
) -> bool:
    """
    Certain prompt management hooks don't need a `prompt_id` to be passed in, they are triggered by dynamic params

    eg. AnthropicCacheControlHook and BedrockKnowledgeBaseHook both don't require a `prompt_id` to be passed in, they are triggered by dynamic params
    """
    if any(non_default_params.get(param) for param in DynamicPromptManagementParamLiteral.list_all_params()):
        return True
    return litellm.vector_store_registry is not None and bool(
        litellm.vector_store_registry.get_vector_store_to_run(non_default_params=non_default_params, tools=tools)
    )


def mask_api_base_credentials(api_base: str) -> str:
    if "key=" not in api_base:
        return api_base
    key_end: Final = api_base.find("key=") + 4
    return api_base[:key_end] + "*" * 5 + api_base[-4:]


@dataclass(frozen=True, slots=True)
class UncachedPrice:
    cost: float | None
    cost_breakdown: CostBreakdown | None


@dataclass(frozen=True, slots=True)
class BilledRoundsSpend:
    usage: Usage
    cost: float
    cost_breakdown: CostBreakdown | None


@dataclass(frozen=True, slots=True)
class AssembledStreamSuccess:
    result: object
    cache_hit: bool | None
    logged_on: "Logging | None" = None


@dataclass(frozen=True, slots=True)
class StreamedBytesSuccess:
    parse: "Callable[[Logging], object]"


StreamSuccessSource: TypeAlias = AssembledStreamSuccess | StreamedBytesSuccess | BilledRoundsSpend


def _detached_from_its_success_log(source: StreamSuccessSource) -> StreamSuccessSource:
    match source:
        case AssembledStreamSuccess(
            result=ResponseCompletedEvent() | ResponseIncompleteEvent() | ResponseFailedEvent() as event
        ):
            response: Final = event.response.model_copy()
            response.hidden_params = dict(event.response.hidden_params)
            return replace(source, result=event.model_copy(update={"response": response}))
        case _:
            return source


def _logger_of_its_success_log(source: StreamSuccessSource, request_logger: "Logging") -> "Logging":
    match source:
        case AssembledStreamSuccess(logged_on=Logging() as logged_on):
            return logged_on
        case _:
            return request_logger


async def _settle_when_logged(success_log: Coroutine[object, None, None], logged: "asyncio.Future[object]") -> None:
    try:
        await success_log
    finally:
        logged.set_result(None)


@dataclass(frozen=True, slots=True)
class TrackedStreamSuccessLog:
    coroutine: Coroutine[object, object, None]
    success_log: Coroutine[object, None, None]
    logged: "asyncio.Future[object]"

    def on_discard(self) -> None:
        self.success_log.close()
        self.logged.set_result(None)


def tracked_stream_success_log(
    logging_obj: "Logging", success_log: Coroutine[object, None, None]
) -> TrackedStreamSuccessLog:
    logged: Final[asyncio.Future[object]] = asyncio.get_running_loop().create_future()
    logging_obj.track_stream_success_log(logged)
    settled: Final = _settle_when_logged(success_log, logged)
    if isinstance(success_log, CoroutineType):
        settled.__qualname__ = success_log.__qualname__
    return TrackedStreamSuccessLog(coroutine=settled, success_log=success_log, logged=logged)


def enqueue_tracked_stream_success_log(
    worker: "LoggingWorker", logging_obj: "Logging", success_log: Coroutine[object, None, None]
) -> None:
    tracked: Final = tracked_stream_success_log(logging_obj, success_log)
    worker.ensure_initialized_and_enqueue(async_coroutine=tracked.coroutine, on_discard=tracked.on_discard)


@dataclass(frozen=True, slots=True)
class BilledRoundsDispatch:
    """A parked success log for a stream bridged through chat completions that billed several rounds, and the spend
    its failure log bills when a post-call hook rejects the response, as it does for a rejected one-round bridged
    stream."""

    dispatch: Coroutine[object, object, None]
    spend: BilledRoundsSpend
    earlier_rounds_only: bool = False


def _fixed_margin(cost_breakdown: CostBreakdown | None) -> float:
    return 0.0 if cost_breakdown is None else cost_breakdown.get("margin_fixed_amount", 0.0)


def _timestamp_seconds(moment: object) -> float | None:
    if isinstance(moment, datetime.datetime):
        return moment.timestamp()
    if isinstance(moment, (int, float)):
        return float(moment)
    return None


def same_attempt_marker(first: object, second: object) -> bool:
    return first is second or first == second


class UsageObservation(Enum):
    KNOWN = "known"
    UNKNOWN = "unknown"
    ESTIMATED = "estimated"


_CHAT_CALL_TYPES: Final = frozenset({CallTypes.completion.value, CallTypes.acompletion.value})


class _UsageFields(TypedDict, total=False, extra_items=object):
    pass


class _A2AUsageSlot(Protocol):
    usage: Mapping[str, object] | None


class _A2AResponseCopier(Protocol):
    model_copy: Callable[..., _A2AUsageSlot]


class _MetadataLookup(Protocol):
    get: Callable[[str], object]


class _ParamsLookup(Protocol):
    def get(self, key: str, default: object, /) -> object: ...


class _DisabledCallbacksLookup(Protocol):
    get_disabled_callbacks: Callable[[Mapping[str, object], StandardCallbackDynamicParams], Sequence[object] | None]


class _HiddenParamsSlot(Protocol):
    get: Callable[[str], object]
    __setitem__: Callable[[str, object], None]


class _HiddenParamsCopier(Protocol):
    copy: Callable[[], object]


class _MetadataDefaults(Protocol):
    setdefault: Callable[[str, Mapping[str, object]], object]


class _MetadataSlot(Protocol):
    __setitem__: Callable[[str, object], None]


class _MetadataUpdate(Protocol):
    update: Callable[[Mapping[str, object]], None]


class _ExceptionHeaders(Protocol):
    headers: object


class _McpStructuredResult(Protocol):
    structured_content: object
    is_error: bool


class _ColdStorageS3Logger(Protocol):
    s3_path: str | None


def _failure_callback_mapping(value: object) -> Mapping[str, object]:
    try:
        return _LITELLM_PARAMS.validate_python(value or {})
    except ValidationError:
        return {}


def _callback_control_params(litellm_params: object) -> dict[str, object]:
    mapping: Final = as_str_mapping(litellm_params)
    if isinstance(mapping, dict):
        return mapping
    if mapping is not None:
        return dict(mapping)
    return litellm_params.model_dump() if isinstance(litellm_params, BaseModel) else {}


def callback_disabled_dynamically(
    callback: object, litellm_params: object, standard_callback_dynamic_params: StandardCallbackDynamicParams
) -> bool:
    return EnterpriseCallbackControls is not None and EnterpriseCallbackControls.is_callback_disabled_dynamically(
        callback=callback,
        litellm_params=_callback_control_params(litellm_params),
        standard_callback_dynamic_params=standard_callback_dynamic_params,
    )


LOGGING_KEYS: Final[Mapping[Field, str]] = MappingProxyType(
    {
        Field.model: "model",
        Field.messages: "messages",
        Field.input: "input",
        Field.optional_params: "optional_params",
        Field.standard_logging_payload: "standard_logging_object",
    }
)


def _holds_v2(callbacks: Iterable[object]) -> bool:
    return any(isinstance(callback, CustomLoggerV2) for callback in callbacks)


V2_ASYNC_LOGGING_LINE: Final[ContextVar[bool]] = ContextVar("v2_async_logging_line", default=False)


_HOOK_DERIVED_FIELDS: Final[Mapping[Hook, Mapping[Field, FieldSource]]] = MappingProxyType(
    {Hook.log_prepare: v2_derive.DERIVED_LOGGING_FIELDS, Hook.attempt_ended: v2_derive.DERIVED_ATTEMPT_FIELDS}
)


def _logging_fields(
    hook: Hook, kwargs: object, args: HookArgs | None, owner: "Logging | None"
) -> Mapping[Field, object]:
    return with_sources(
        KwargsFields(kwargs, LOGGING_KEYS),
        _HOOK_DERIVED_FIELDS.get(hook, NO_SOURCES),
        args or HookArgs(request=kwargs, logging_obj=owner),
    )


def _v2_call(owner: "Logging | None", args: HookArgs | None) -> CallFacts | None:
    return None if owner is None else owner.v2_call_facts(None if args is None else args.end_time)


def _reads_messages_before_masking(callback: object, call_type: str) -> bool:
    return isinstance(callback, CustomLogger) and callback.reads_messages_before_masking(call_type) is True


def _isolated_copy(value: _Isolated) -> _Isolated:
    try:
        return copy.deepcopy(value)
    except Exception:  # noqa: BLE001  # SDK metadata can hold values deepcopy rejects, such as a lock
        return copy.copy(value)


def try_deepcopy_for_retry(value: _Isolated) -> _Isolated | None:
    try:
        return copy.deepcopy(value)
    except DEEPCOPY_REFUSALS as exc:
        verbose_logger.debug("Skipping deep copy before retry for uncopyable request value: %s", exc)
        return None


def _copy_mapping_for_retry(request_data: Mapping[str, _Isolated]) -> Mapping[str, _Isolated]:
    copied: Final = try_deepcopy_for_retry(request_data)
    if copied is not None:
        return copied
    return dict(request_data)


def _copy_value_for_retry(value: object) -> object:
    if value is None:
        return None
    copied: Final = try_deepcopy_for_retry(value)
    if copied is not None:
        return copied
    mapping: Final = object_mapping(value)
    if mapping is not None:
        return dict(mapping)
    return value


def _runs_own_logging_hook(callback: object) -> bool:
    return (
        isinstance(callback, CustomLogger)
        and not isinstance(callback, (CustomGuardrail, CustomLoggerV2))
        and opted_out_of_message_logging(callback)
    )


def _log_prepare_callbacks(callbacks: Iterable[object], call_type: str) -> tuple[object, ...]:
    shared: Final = (callback for callback in dict.fromkeys(callbacks) if not _runs_own_logging_hook(callback))
    return tuple(sorted(shared, key=lambda callback: not _reads_messages_before_masking(callback, call_type)))


# include_v2=False runs only the legacy callbacks in the list. Sync handlers pass it when they also run for an async
# request (the async handler delivers the same event) or for one chunk of a stream (the complete response is
# delivered once at the end), so a V2 callback isn't sent the same event twice or once per chunk. Legacy callbacks
# keep their old behaviour there.
def _run_callbacks_sync(
    hook: Hook,
    callbacks: Sequence[object],
    kwargs: object,
    binding: SyncLegacyBinding,
    include_v2: bool = True,
    owner: "Logging | None" = None,
    args: HookArgs | None = None,
) -> None:
    if include_v2 and _holds_v2(callbacks):
        _ = run_subscribers_sync(
            hook_subscribers(hook, callbacks, admit=Admit.every_entry),
            _logging_fields(hook, kwargs, args, owner),
            binding,
            call=_v2_call(owner, args),
            scope=None if owner is None else owner.v2_logging_scope(),
        )
        return
    for callback in callbacks:
        if not isinstance(callback, CustomLoggerV2):
            _ = binding(callback, kwargs)


async def _run_callbacks(
    hook: Hook,
    callbacks: Sequence[object],
    kwargs: object,
    binding: LegacyBinding,
    include_v2: bool = True,
    owner: "Logging | None" = None,
    args: HookArgs | None = None,
) -> None:
    if include_v2 and _holds_v2(callbacks):
        line: Final = V2_ASYNC_LOGGING_LINE.set(True)
        try:
            _ = kwargs_after(
                await run_subscribers(
                    hook_subscribers(hook, callbacks, admit=Admit.every_entry),
                    _logging_fields(hook, kwargs, args, owner),
                    binding,
                    call=_v2_call(owner, args),
                    scope=None if owner is None else owner.v2_logging_scope(),
                )
            )
        finally:
            V2_ASYNC_LOGGING_LINE.reset(line)
        return
    for callback in callbacks:
        if isinstance(callback, CustomLoggerV2):
            continue
        started = binding(callback, kwargs)
        if started is not None:
            _ = await started


async def _deliver_attempt_ended(
    callbacks: Sequence[object],
    kwargs: object,
    binding: LegacyBinding,
    include_v2: bool,
    owner: "Logging",
    args: HookArgs,
) -> None:
    if not settles_socket_turn():
        await _run_callbacks(
            Hook.attempt_ended, callbacks, kwargs, binding, include_v2=include_v2, owner=owner, args=args
        )
        return
    reservers: Final = tuple(callback for callback in callbacks if isinstance(callback, ResponsesWsTurnTokenReserver))
    try:
        await _run_callbacks(
            Hook.attempt_ended, reservers, kwargs, binding, include_v2=include_v2, owner=owner, args=args
        )
        await flush_post_call_redis_batches()
    finally:
        socket_turn_settled()
    await _run_callbacks(
        Hook.attempt_ended,
        tuple(callback for callback in callbacks if not isinstance(callback, ResponsesWsTurnTokenReserver)),
        kwargs,
        binding,
        include_v2=include_v2,
        owner=owner,
        args=args,
    )


@dataclass(frozen=True, slots=True, eq=False)
class _OwnHookOutcome:
    details: dict[str, object]  # mutable-ok: legacy loggers take the call details as a dict
    result: object


@dataclass(slots=True, eq=False)
class _LogHookRun:
    details: dict[str, object]  # mutable-ok: legacy logging hooks take and return the live call details
    result: object


_SYNC_STREAMED_REPLY_KEYS: Final = ("complete_streaming_response", "complete_response")
_ASYNC_STREAMED_REPLY_KEYS: Final = ("async_complete_streaming_response",)


@dataclass(frozen=True, slots=True)
class _LoggedContent:
    messages: tuple[object, ...]
    reply: tuple[object, ...]


def _logged_content(details: Mapping[str, object], reply: object) -> _LoggedContent:
    return _LoggedContent(content_leaves(details.get("messages")), content_leaves(reply))


@dataclass(frozen=True, slots=True)
class _GuardrailHookInput:
    unhooked_result: object
    served_text_differs: bool
    prompt_fields_fingerprint: bytes | None
    content: _LoggedContent | None


@dataclass(slots=True, eq=False)
class _GuardrailHookRun:
    details: dict[str, object]  # mutable-ok: legacy logging hooks take and return the live call details
    result: object
    hook_input: _GuardrailHookInput


def _guardrail_masked_logged_messages(run: _GuardrailHookRun) -> bool:
    content: Final = run.hook_input.content
    return (
        content is not None
        and as_str_mapping(run.details.get("standard_logging_object")) is not None
        and content_leaves(run.details.get("messages")) != content.messages
    )


def _guardrail_masked_reply(run: _GuardrailHookRun) -> bool:
    content: Final = run.hook_input.content
    return content is not None and (run.hook_input.served_text_differs or content_leaves(run.result) != content.reply)


def _masked_reply_without_stream_logprobs(run: _GuardrailHookRun) -> object:
    """A stream's rebuilt logprobs spell the reply as the model sent it, so they leave the log with the text a
    guardrail masked."""
    unmasked: Final = run.hook_input.unhooked_result
    masked: Final = run.result
    if not (
        isinstance(masked, ModelResponse)
        and isinstance(unmasked, ModelResponse)
        and any(isinstance(getattr(choice, "logprobs", None), RebuiltStreamLogprobs) for choice in unmasked.choices)
    ):
        return masked
    return masked.model_copy(
        update={"choices": [choice.model_copy(update={"logprobs": None}) for choice in masked.choices]}
    )


def _loggable_messages(messages: object) -> _LoggableMessages | ValidationError:
    try:
        return _LOGGABLE_MESSAGES.validate_python(messages)
    except ValidationError as error:
        return error


@dataclass(frozen=True, slots=True)
class _LoggedReply:
    reply: object


def _with_logged_reply(
    details: Mapping[str, object], logged: _LoggedReply
) -> dict[str, object]:  # mutable-ok: legacy logging hooks take and return the live call details
    # Handlers that log this call later rebuild the reply from the provider's chunks, so they still need the text
    # the caller was served, as the guardrail left it
    masked_served_texts: Final = (
        served_output_texts(logged.reply) if details.get(SERVED_OUTPUT_TEXTS_KEY) is not None else None
    )
    return {
        **{key: value for key, value in details.items() if key != SERVED_OUTPUT_TEXTS_KEY},
        **({} if masked_served_texts is None else {SERVED_OUTPUT_TEXTS_KEY: masked_served_texts}),
        **{
            key: logged.reply
            for key in (*_SYNC_STREAMED_REPLY_KEYS, *_ASYNC_STREAMED_REPLY_KEYS)
            if details.get(key) is not None
        },
    }


def _with_built_usage(built: object, rebuilt: object) -> object:
    built_response: Final = as_str_mapping(built)
    rebuilt_response: Final = as_str_mapping(rebuilt)
    if built_response is None or rebuilt_response is None or "usage" not in built_response:
        return rebuilt
    return {**rebuilt_response, "usage": built_response["usage"]}


def _logged_response_field(
    payload: Mapping[str, object],
    logged: _LoggedReply,
    details: dict[str, object],  # mutable-ok: get_final_response_obj takes the call details as a plain dict
) -> Mapping[str, object]:
    rebuilt: Final = _REDACTED_RESULT.validate_python(
        StandardLoggingPayloadSetup.get_final_response_obj(
            _extract_response_obj_and_hidden_params(logged.reply, None)[0], logged.reply, details
        )
    )
    return {"response": _with_built_usage(payload.get("response"), rebuilt)}


def _own_hook_outcome_from(
    details: Mapping[str, object], result: object, streamed_reply_keys: tuple[str, ...]
) -> _OwnHookOutcome:
    return _OwnHookOutcome({**details, **dict.fromkeys(streamed_reply_keys, result)}, result)


def _own_hook_kwargs(
    callback: CustomLogger, redacted: Mapping[str, object], hook_name: Literal["logging_hook", "async_logging_hook"]
) -> Mapping[str, object]:
    """Only a logger with its own hook can write into the call details' dicts and lists, so only it pays to copy
    them."""
    defines_hook: Final = next(klass for klass in type(callback).__mro__ if hook_name in vars(klass))
    return redacted if defines_hook is CustomLogger else with_own_containers(redacted)


def _own_hook_input(
    callback: CustomLogger,
    details: dict[str, object],  # mutable-ok: legacy loggers take the call details as a dict
    result: object,
    streamed_reply_keys: tuple[str, ...],
    hook_name: Literal["logging_hook", "async_logging_hook"],
) -> _OwnHookOutcome:
    hook_kwargs: Final = _own_hook_kwargs(
        callback, redacted_model_call_details_for_custom_logger(details, callback), hook_name
    )
    return _own_hook_outcome_from(
        hook_kwargs,
        fully_redacted_response_obj_for_custom_logger(
            hook_kwargs.get(streamed_reply_keys[0]) if streamed_reply_keys else result, callback
        ),
        streamed_reply_keys,
    )


@dataclass(frozen=True, slots=True)
class SuccessLogRow:
    start_time: datetime.datetime
    request_id: str | None


@dataclass(frozen=True, slots=True)
class _HeldSyncSuccess:
    result: object
    start_time: datetime.datetime
    end_time: datetime.datetime
    cache_hit: bool | None
    request_snapshot: Mapping[str, object]
    logging_payload: StandardLoggingPayload | None = None


def _held_logging_payload(
    before_hooks: StandardLoggingPayload | None, after_hooks: StandardLoggingPayload | None
) -> StandardLoggingPayload | None:
    if before_hooks is None or after_hooks is None:
        return _isolated_copy(after_hooks)
    after_payload: Final[Mapping[str, object]] = after_hooks
    after_metadata: Final = as_str_mapping(after_payload.get("metadata")) or {}
    spend_logs_metadata: Final = as_str_mapping(after_metadata.get("spend_logs_metadata"))
    if spend_logs_metadata is None:
        return before_hooks
    return {
        **before_hooks,
        "metadata": {**before_hooks["metadata"], "spend_logs_metadata": dict(_isolated_copy(spend_logs_metadata))},
    }


@dataclass(slots=True, eq=False)
class _SyncSuccessRun:
    call_details: dict[str, object]  # mutable-ok: legacy loggers take the live call details
    result: object
    kwargs: Mapping[str, object]
    litellm_params: object
    start_time: datetime.datetime
    end_time: datetime.datetime
    complete_streaming_response: object
    logs_mid_stream_chunk: bool
    is_sync_request: bool
    for_async_request: bool
    call_details_view: Mapping[str, object]


@dataclass(slots=True, eq=False)
class _McpToolCallRun:
    kwargs: dict[str, object]  # mutable-ok: forwarded unchanged to legacy hooks that take a dict
    response_obj: "CallToolResult"
    structured_result: _McpStructuredResult
    start_time: datetime.datetime
    end_time: datetime.datetime
    hidden_params: "HiddenParams"


def _standard_logging_guardrail_entries(request_data: object) -> tuple[object, ...]:
    mapping: Final = as_str_mapping(request_data)
    if mapping is None:
        return ()
    slo: Final = as_str_mapping(mapping.get("standard_logging_object"))
    recorded: Final = slo.get("guardrail_information") if slo is not None else None
    return object_items(recorded)


def _guardrail_action_metrics_enabled() -> bool:
    if "litellm.integrations.prometheus" not in sys.modules:
        return False
    from litellm.integrations.prometheus import PrometheusLogger

    logger: Final = PrometheusLogger.get_instance()
    return logger is not None and logger.guardrail_action_metrics_enabled


@dataclass(frozen=True, slots=True)
class _FailureRun:
    exception: Exception
    traceback_exception: str
    result: object
    start_time: datetime.datetime
    end_time: datetime.datetime | None
    litellm_params: object
    is_sync_request: bool
    for_async_request: bool


class _Copyable(Protocol):
    def copy(self) -> object: ...


def _is_dict(value: object) -> bool:
    return isinstance(value, dict)


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _epoch(value: object) -> float | None:
    if isinstance(value, datetime.datetime):
        return value.timestamp()
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _cache_hit(value: object) -> bool | None:
    return None if value is None else value is True


_SYNC_CALL_TYPES: Final = frozenset(
    call_type.value for call_type in CallTypes if f"a{call_type.value}" in CallTypes._value2member_map_
)


def _router_model_infos(litellm_params: object) -> Iterator[Mapping[str, object]]:
    params: Final = as_str_mapping(litellm_params) or {}
    for key in ("litellm_metadata", "metadata"):
        yield as_str_mapping((as_str_mapping(params.get(key)) or {}).get("model_info")) or {}


def router_model_id(litellm_params: object) -> str | None:
    return next((str(info["id"]) for info in _router_model_infos(litellm_params) if info.get("id") is not None), None)


def priced_router_model_id(litellm_params: object) -> str | None:
    info: Final = next((info for info in _router_model_infos(litellm_params) if info.get("id") is not None), None)
    if info is None:
        return None
    model_id: Final = str(info["id"])
    original_model_id: Final = info.get("original_model_id")
    if model_id in litellm.model_cost or not isinstance(original_model_id, str):
        return model_id
    return original_model_id if original_model_id in litellm.model_cost else model_id


def router_pricing_provider(litellm_params: object) -> str | None:
    """The deployment's ``model_info.pricing_provider``, the provider its cost-map lookups run under."""
    providers: Final = (info.get("pricing_provider") for info in _router_model_infos(litellm_params))
    return next((provider for provider in providers if isinstance(provider, str) and provider), None)


class _PreservingOriginalRequestForReplay:
    __slots__ = ("_logging_obj", "_previous")

    def __init__(self, logging_obj: "Logging") -> None:
        self._logging_obj: Final = logging_obj
        self._previous: bool = False

    def __enter__(self) -> None:
        self._previous = self._logging_obj.replaying_recovered_request
        self._logging_obj.replaying_recovered_request = True

    def __exit__(self, _exc_type: object, _exc: object, _tb: object) -> None:
        self._logging_obj.replaying_recovered_request = self._previous


def _parse_retry_request_body(body: object) -> Mapping[str, object] | None:
    if isinstance(body, Mapping):
        try:
            return _REQUEST_MAPPING.validate_python(body)
        except ValidationError:
            return None
    if isinstance(body, str):
        try:
            return _REQUEST_MAPPING.validate_json(body)
        except ValidationError:
            return None
    return None


class _RetryRequestContext(AbstractContextManager[None]):
    __slots__ = ("_on_enter", "_on_exit", "_previous")

    def __init__(self, on_enter: Callable[[], bool], on_exit: Callable[[bool], None]) -> None:
        self._on_enter = on_enter
        self._on_exit = on_exit
        self._previous = False

    def __enter__(self) -> None:
        self._previous = self._on_enter()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._on_exit(self._previous)


class Logging(LiteLLMLoggingBaseClass):
    global \
        promptLayerLogger, \
        weightsBiasesLogger, \
        logfireLogger, \
        capture_exception, \
        add_breadcrumb, \
        lunaryLogger, \
        logfireLogger, \
        prometheusLogger, \
        slack_app
    custom_pricing: bool = False
    custom_cost_per_token: CostPerToken | None = None
    custom_cost_per_second: float | None = None
    custom_model_info: ModelInfo | None = None
    prices_set_by_request: bool = False
    per_call_pricing_beats_provider_total: bool = True
    price_region: str | None = None
    a2a_agent_billing: A2AAgentBilling | None = None
    a2a_agent_cost_per_query: object = None
    a2a_agent_id: str | None = None
    replaced_global_callback_keys: frozenset[str] = frozenset()
    stream_options = None
    litellm_request_debug: bool = False
    streamed_anthropic_message_id: str | None = None
    served_agentic_follow_up: bool = False
    bridged_model_response: ModelResponse | None = None
    bridged_provider_headers: Mapping[str, object] | None = None
    success_logged_by_inner_completion: bool = False
    failed_call_response: object = None
    cached_model_prefix: str | None = None
    _native_messages_logging_override: "tuple[Response, AnthropicConfig] | None" = None
    classifier_input: Mapping[str, JsonValue] | None = None
    baseline_cache_context: "BaselineCacheContext | None" = None
    baseline_observation: "CapturedBaselineObservation | None" = None
    _on_failure_payload_built: "Callable[[], None] | None" = None
    _telemetry_failure_logged_attempt: object = None
    _active_failure_handlers: int = 0
    _failure_exception_ref: weakref.ref[Exception] | None = None
    v2_scope: RequestScope | None = None
    v2_auth: object = None
    v2_failure_delivered: bool = False

    @property
    def _defer_async_logging(self) -> bool:
        return self.defer_async_logging

    @_defer_async_logging.setter
    def _defer_async_logging(self, value: bool) -> None:
        self.defer_async_logging = value

    @property
    def _enqueue_deferred_logging(self) -> Callable[[], None] | None:
        return self.enqueue_deferred_logging

    @_enqueue_deferred_logging.setter
    def _enqueue_deferred_logging(self, value: Callable[[], None] | None) -> None:
        self.enqueue_deferred_logging = value

    @property
    def _llm_caching_handler(self) -> LLMCachingHandler | None:
        return self.llm_caching_handler

    @_llm_caching_handler.setter
    def _llm_caching_handler(self, value: LLMCachingHandler | None) -> None:
        self.llm_caching_handler = value

    @property
    def _on_detached_stream_failure(self) -> Callable[["Logging", Exception], Awaitable[None]] | None:
        return self.on_detached_stream_failure

    @_on_detached_stream_failure.setter
    def _on_detached_stream_failure(self, value: Callable[["Logging", Exception], Awaitable[None]] | None) -> None:
        self.on_detached_stream_failure = value

    @property
    def _model_call_details_view(self) -> Mapping[str, object]:
        return self.model_call_details

    @property
    def _litellm_params_view(self) -> Mapping[str, object]:
        params: Final[object] = self.litellm_params
        return params if is_str_keyed_dict(params) else {}

    def __init__(
        self,
        model: str,
        messages,
        stream: bool | None,
        call_type: str,
        start_time: datetime.datetime,
        litellm_call_id: str,
        function_id: str,
        litellm_trace_id: str | None = None,
        dynamic_input_callbacks: list[str | Callable[..., object] | CustomLogger] | None = None,
        dynamic_success_callbacks: list[str | Callable[..., object] | CustomLogger] | None = None,
        dynamic_async_success_callbacks: list[str | Callable[..., object] | CustomLogger] | None = None,
        dynamic_failure_callbacks: list[str | Callable[..., object] | CustomLogger] | None = None,
        dynamic_async_failure_callbacks: list[str | Callable[..., object] | CustomLogger] | None = None,
        applied_guardrails: list[str] | None = None,
        kwargs: dict | None = None,
        log_raw_request_response: bool = False,
        supports_correlation_logging: bool = True,
        raw_request_only: bool = False,
    ):
        _input: Final[str | None] = messages  # save original value of messages
        if messages is not None:
            if isinstance(messages, str):
                messages = [
                    {"role": "user", "content": messages}
                ]  # convert text completion input to the chat completion format
            elif isinstance(messages, list) and len(messages) > 0 and isinstance(messages[0], str):
                new_messages: Final = []
                for m in messages:
                    new_messages.append({"role": "user", "content": m})
                messages = new_messages

        self.model = model
        # Shallow copy of the outer list only (inner message dicts are shared).
        # Safe because the logging layer does not mutate individual message dicts.
        _copy_start: Final = time.time()
        self.messages: Sequence[object] | None = copy.copy(messages) if messages is not None else None
        self.message_copy_duration_ms: float = (time.time() - _copy_start) * 1000
        self.callback_duration_ms: float = 0.0
        self.stream = stream
        self.passthrough_model_parameters: Mapping[str, object] | None = None
        self.recovered_provider_errors: Sequence[StandardLoggingRecoveredProviderError] | None = None
        self.replaying_recovered_request: bool = False
        self._in_retry_request: bool = False
        self._retry_original_complete_input_dict: object = None
        self._has_retry_original_complete_input_dict: bool = False
        self._pending_retried_request_body: Mapping[str, object] | None = None
        self.passthrough_stream: bool | None = None
        self.applied_timeout: float | Timeout | None = None
        self.service_tier_dropped_before_sending: bool = False
        self.start_time = start_time  # log the call start time
        self.call_type = call_type
        self.recorded_batch_cost: RecordedBatchCost | None = None
        self.relays_llm_passthrough: Final = call_type in (
            CallTypes.llm_passthrough_route.value,
            CallTypes.allm_passthrough_route.value,
        )
        self.litellm_call_id = litellm_call_id
        self.litellm_trace_id: str = litellm_trace_id if litellm_trace_id else str(uuid.uuid4())

        # Capture the pre-call *value* (not a contextvars.Token) so restoration works
        # even if this attempt's own logging ends up dispatched onto a different
        # asyncio Task/context (e.g. via asyncio.create_task or the logging worker) -
        # a Token can only be reset in the exact Context where it was created.
        self._pre_call_trace_id: str = trace_id_var.get()
        self._pre_call_session_id: str = session_id_var.get()
        _sid: Final = kwargs.get("litellm_session_id") if kwargs else None
        self.litellm_session_id: str = str(_sid) if _sid else ""
        stream_usage_flags: Final = frozenset(
            flag
            for flag in (STREAM_USAGE_INJECTED_FIELD, STREAM_USAGE_STRIPPED_FIELD)
            if kwargs is not None and kwargs.get(flag) is True
        )
        self.stream_usage_injected: Final = STREAM_USAGE_INJECTED_FIELD in stream_usage_flags
        self.stream_usage_stripped: Final = STREAM_USAGE_STRIPPED_FIELD in stream_usage_flags
        # supports_correlation_logging is False for calls originating from the
        # sync client entry point (wrapper() in utils.py): a plain OS thread
        # has no per-call context isolation the way an asyncio Task does, and
        # a thread pool's worker threads are recycled across unrelated
        # requests, so stamping trace_id/session_id there risks one request's
        # ids leaking into a different, later request on the same thread. Sync
        # support is deferred to a follow-up PR with its own safe-restore
        # mechanism; async calls (the proxy's only call path) are unaffected.
        if supports_correlation_logging and litellm.request_correlation_in_logs:
            set_trace_id(self.litellm_trace_id)
            set_session_id(self.litellm_session_id)
        # set_trace_id()/set_session_id() sanitize (strip control chars, bound
        # length) before storing, so the contextvar's actual value can differ
        # from self.litellm_trace_id/litellm_session_id. Capture what was
        # really stored - _restore_correlation_context_if_unclaimed() must
        # compare against this, not the raw ids, or a caller-supplied id
        # containing control characters/oversized input would never match
        # and cleanup would be skipped forever.
        self._own_trace_id: str = trace_id_var.get()
        self._own_session_id: str = session_id_var.get()

        self.function_id = function_id
        self.streaming_chunks: list[object] = []
        self.sync_streaming_chunks: list[object] = []
        self.log_raw_request_response = log_raw_request_response
        self.raw_request_only = raw_request_only

        # Initialize dynamic callbacks
        self.dynamic_input_callbacks: list[str | Callable[..., object] | CustomLogger] | None = dynamic_input_callbacks
        self.dynamic_success_callbacks: list[str | Callable[..., object] | CustomLogger] | None = (
            dynamic_success_callbacks
        )
        self.dynamic_async_success_callbacks: list[str | Callable[..., object] | CustomLogger] | None = (
            dynamic_async_success_callbacks
        )
        self.dynamic_failure_callbacks: list[str | Callable[..., object] | CustomLogger] | None = (
            dynamic_failure_callbacks
        )
        self.dynamic_async_failure_callbacks: list[str | Callable[..., object] | CustomLogger] | None = (
            dynamic_async_failure_callbacks
        )

        ## DYNAMIC LANGFUSE / GCS / logging callback KEYS ##
        self.standard_callback_dynamic_params: StandardCallbackDynamicParams = (
            self.initialize_standard_callback_dynamic_params(kwargs)
        )
        self._trusted_callback_vars: tuple[tuple[str, str], ...] = get_trusted_callback_params(kwargs)

        # Process dynamic callbacks (after standard_callback_dynamic_params is initialized,
        # so team-scoped credentials are available for callback initialization)
        self.process_dynamic_callbacks()
        self.standard_built_in_tools_params: StandardBuiltInToolsParams = (
            self.initialize_standard_built_in_tools_params(kwargs)
        )
        self.truncated_messages_for_logging: str | list | dict | None = None  # mutable-ok: logged messages shape
        ## TIME TO FIRST TOKEN LOGGING ##
        self.completion_start_time: datetime.datetime | None = None
        self._first_streamed_token_recorded: bool = False
        # The model the proxy shows the client on streamed chunks. The logged streamed response carries it
        # once that response is priced, the same way a non-streamed response is logged
        self.client_facing_stream_model: str | None = None
        self.client_facing_response_id: str | None = None
        self.bridged_chat_request: BridgedChatRequest | None = None
        self.bridged_tools: Mapping[str, BridgedTool] = {}
        self.zero_cost_warned: bool = False
        self.llm_caching_handler: LLMCachingHandler | None = None

        # INITIAL LITELLM_PARAMS
        litellm_params = {}
        if kwargs is not None:
            litellm_params = get_litellm_params(**kwargs)
            litellm_params = scrub_sensitive_keys_in_metadata(litellm_params)

        self.litellm_params = litellm_params
        self.is_silent_experiment: Final = in_mirrored_call()

        # Initialize cost breakdown field
        self.cost_breakdown: CostBreakdown | None = None
        self.finalized_cost: FinalizedCost | None = None
        self.prepared_cost: PreparedCost | None = None
        self.cost_allowance_discount: float | None = None
        self.cost_allowance_allocation: SearchAllowanceAllocation | None = None
        self.cost_finalization_lock = asyncio.Lock()
        self.deferred_success_result: tuple[object, datetime.datetime, datetime.datetime] | None = None
        self.billed_token_rates: BilledTokenRates | None = None
        self._provider_reported_cost: float | None = None
        self._route_priced_cost: float | None = None
        self._route_prices: bool = False

        # Init Caching related details
        self.caching_details: CachingDetails | None = None
        self.vertex_ai_cache_creation_input_tokens: int = 0
        # Timing for results that cannot carry ``_hidden_params`` (plain-dict /v1/messages
        # responses and the bridge stream wrappers); see ``update_response_metadata``.
        self.response_timing_metrics: Mapping[str, float] = {}
        self.first_chunk_overhead_ms: float | None = None

        # Passthrough endpoint guardrails config for field targeting
        self.passthrough_guardrails_config: dict[str, object] | None = None
        self.passthrough_forwarded_client_params: Mapping[str, object] = {}
        self.passthrough_client_params_before_hooks: Mapping[str, object] = {}

        self.model_info_api_key: str | None = None

        self.model_call_details: dict[str, Any] = {
            "litellm_trace_id": self.litellm_trace_id,
            "litellm_call_id": litellm_call_id,
            "input": _input,
            "litellm_params": litellm_params,
            "applied_guardrails": applied_guardrails,
            "model": model,
        }

        # Set by proxy request handlers to defer spend-log fire until after
        # post_call guardrails have run; the @client decorator then stores the
        # enqueue closure here instead of firing it immediately.
        self.defer_async_logging: bool = False
        self.drops_stream_token_ids: bool = False
        self.enqueue_deferred_logging: Callable[[], None] | None = None
        self._async_success_scheduled: bool = False
        self._async_success_enqueued: bool = False
        self._async_success_queued: tuple[object, datetime.datetime] | None = None
        self._sync_success_scheduled: bool = False
        self._held_sync_success: _HeldSyncSuccess | None = None
        self.on_detached_stream_failure: Callable[[Logging, Exception], Awaitable[None]] | None = None
        self.settle_unfinished_background_response: Callable[[object], Awaitable[bool]] | None = None
        self._stream_failure_claimed: bool = False
        self._stream_success_refused: bool = False
        self._stream_success_claimed: bool = False
        self._stream_success_logs: tuple[asyncio.Future[object], ...] = ()
        self._stream_success_source: StreamSuccessSource | None = None
        self._stream_success_bills_the_failure: bool = False
        self._holding_stream_failure: bool = False
        self._held_stream_failure: Exception | None = None
        self._stream_refused_in_band: Exception | None = None
        self._stash_owed_on_success: bool = False
        self._stash_failure_logged: bool = False
        self._stash_billed_by_continuation: bool = False
        self._failed_attempts_owed_on_success: tuple[ServedRound, ...] = ()
        self._failed_attempt_deployments_owed_on_success: tuple[str | None, ...] = ()
        self._owes_discarded_success: bool = False
        self._failure_logged_cost_owed_on_success: float = 0.0
        self.failed_attempts_billed_on_success: tuple[ServedRound, ...] = ()
        self.shadow_eval_request_snapshot: GuardrailRequestSnapshot | None = None
        self.logging_only_guardrail_masked: bool = False
        self.guardrail_token_maps: GuardrailTokenMaps = GuardrailTokenMaps()

    def copy_for_new_call(self, litellm_call_id: str, start_time: datetime.datetime) -> "Logging":
        """One turn of a long-lived connection: the connection's deployment, key and metadata under its own call id,
        start time and chunk buffers, so the turn logs and bills as a request of its own."""
        connection_params: Final = _LITELLM_PARAMS.validate_python(
            self.litellm_params  # pyright: ignore[reportUnknownMemberType]  # Logging.litellm_params is untyped
        )
        litellm_params: Final[dict[str, object]] = {
            **connection_params,
            **{
                key: _LITELLM_PARAMS.validate_python(value)
                for key, value in connection_params.items()
                if key in _PER_CALL_LITELLM_PARAM_DICTS and isinstance(value, dict)
            },
            "litellm_call_id": litellm_call_id,
        }
        new_call: Final = copy.copy(self)
        new_call.litellm_call_id = litellm_call_id
        new_call.start_time = start_time
        new_call.litellm_params = litellm_params
        new_call.model_call_details = {
            **{
                key: value for key, value in self._model_call_details_view.items() if not key.startswith("_accounting_")
            },
            "litellm_call_id": litellm_call_id,
            "start_time": start_time,
            "first_api_call_start_time": None,
            "current_attempt_api_call_start_time": None,
            "litellm_params": litellm_params,
        }
        new_call._first_streamed_token_recorded = False
        new_call.finalized_cost = None
        new_call.prepared_cost = None
        new_call.cost_allowance_discount = None
        new_call.cost_allowance_allocation = None
        new_call.cost_finalization_lock = asyncio.Lock()
        new_call.deferred_success_result = None
        new_call.streaming_chunks = []
        new_call.sync_streaming_chunks = []
        return new_call

    def reset_caching_details(self) -> None:
        """Forget an earlier cache lookup's result, so a call that looks up again reports only its latest."""
        self.caching_details = None

    def set_response_timing_metrics(self, timing_metrics: Mapping[str, float]) -> None:
        """Keep ``_response_ms`` / ``litellm_overhead_time_ms`` for a result that has no ``_hidden_params``."""
        self.response_timing_metrics = dict(timing_metrics)

    def set_first_chunk_overhead(self, seconds: float) -> None:
        """The proxy's own work on the first chunk of a stream, the delay every later chunk inherits."""
        if self.first_chunk_overhead_ms is None:
            self.first_chunk_overhead_ms = seconds * 1000

    def add_dynamic_callback(self, callback: CustomLogger) -> None:
        self.dynamic_input_callbacks = self._with_dynamic_callback(self.dynamic_input_callbacks, callback)
        self.dynamic_success_callbacks = self._with_dynamic_callback(self.dynamic_success_callbacks, callback)
        self.dynamic_async_success_callbacks = self._with_dynamic_callback(
            self.dynamic_async_success_callbacks, callback
        )
        self.dynamic_failure_callbacks = self._with_dynamic_callback(self.dynamic_failure_callbacks, callback)
        self.dynamic_async_failure_callbacks = self._with_dynamic_callback(
            self.dynamic_async_failure_callbacks, callback
        )

    def replace_global_callback(self, callback: CustomLogger) -> None:
        self.add_dynamic_callback(callback)
        self.replaced_global_callback_keys = self.replaced_global_callback_keys | {
            litellm.logging_callback_manager.get_custom_logger_key(callback)
        }

    def add_dynamic_function_callbacks(
        self,
        *,
        async_success: Callable[..., object],
        failure: Callable[..., object],
        async_failure: Callable[..., object],
    ) -> None:
        self.dynamic_async_success_callbacks = self._with_dynamic_callback(
            self.dynamic_async_success_callbacks, async_success
        )
        self.dynamic_failure_callbacks = self._with_dynamic_callback(self.dynamic_failure_callbacks, failure)
        self.dynamic_async_failure_callbacks = self._with_dynamic_callback(
            self.dynamic_async_failure_callbacks, async_failure
        )

    @staticmethod
    def _with_dynamic_callback(
        callbacks: Sequence[str | Callable[..., object] | CustomLogger] | None,
        callback: Callable[..., object] | CustomLogger,
    ) -> list[str | Callable[..., object] | CustomLogger]:
        existing: Final = tuple(callbacks or ())
        return [*existing, *(() if callback in existing else (callback,))]

    def process_dynamic_callbacks(self):
        """
        Initializes CustomLogger compatible callbacks in self.dynamic_* callbacks

        If a callback is in litellm._known_custom_logger_compatible_callbacks, it needs to be intialized and added to the respective dynamic_* callback list.
        """
        # Process input callbacks
        self.dynamic_input_callbacks = self._process_dynamic_callback_list(
            self.dynamic_input_callbacks, dynamic_callbacks_type="input"
        )

        # Process failure callbacks
        self.dynamic_failure_callbacks = self._process_dynamic_callback_list(
            self.dynamic_failure_callbacks, dynamic_callbacks_type="failure"
        )

        # Process async failure callbacks
        self.dynamic_async_failure_callbacks = self._process_dynamic_callback_list(
            self.dynamic_async_failure_callbacks, dynamic_callbacks_type="async_failure"
        )

        # Process success callbacks
        self.dynamic_success_callbacks = self._process_dynamic_callback_list(
            self.dynamic_success_callbacks, dynamic_callbacks_type="success"
        )

        # Process async success callbacks
        self.dynamic_async_success_callbacks = self._process_dynamic_callback_list(
            self.dynamic_async_success_callbacks, dynamic_callbacks_type="async_success"
        )

    def _process_dynamic_callback_list(
        self,
        callback_list: list[str | Callable[..., object] | CustomLogger] | None,
        dynamic_callbacks_type: Literal["input", "success", "failure", "async_success", "async_failure"],
    ) -> list[str | Callable[..., object] | CustomLogger] | None:
        """
        Helper function to initialize CustomLogger compatible callbacks in self.dynamic_* callbacks

        - If a callback is in litellm._known_custom_logger_compatible_callbacks,
        replace the string with the initialized callback class.
        - If dynamic callback is a "success" callback that is a known_custom_logger_compatible_callbacks then add it to dynamic_async_success_callbacks
        - If dynamic callback is a "failure" callback that is a known_custom_logger_compatible_callbacks then add it to dynamic_failure_callbacks
        """
        if callback_list is None:
            return None

        processed_list: Final[list[str | Callable[..., object] | CustomLogger]] = []
        for callback in callback_list:
            if isinstance(callback, str) and callback in litellm._known_custom_logger_compatible_callbacks:
                for callback_instance in self._resolve_dynamic_callback_string(callback):
                    processed_list.append(callback_instance)

                    # If processing dynamic_success_callbacks, add to dynamic_async_success_callbacks
                    if dynamic_callbacks_type == "success":
                        if self.dynamic_async_success_callbacks is None:
                            self.dynamic_async_success_callbacks = []
                        self.dynamic_async_success_callbacks.append(callback_instance)
                    elif dynamic_callbacks_type == "failure":
                        if self.dynamic_async_failure_callbacks is None:
                            self.dynamic_async_failure_callbacks = []
                        self.dynamic_async_failure_callbacks.append(callback_instance)
            else:
                processed_list.append(callback)
        return processed_list

    def _resolve_dynamic_callback_string(self, callback: str) -> "tuple[CustomLogger, ...]":
        """
        Resolve a known callback name to the logger instance(s) it dispatches to.

        For callbacks that support team-scoped credentials (datadog, newrelic),
        only the proxy-stamped team/key callback vars are passed as
        custom_logger_init_args: dd_*/newrelic_* params are blocked from
        standard_callback_dynamic_params (request-level security), so the
        trusted-vars channel is the only way credentials reach a per-team logger.
        """
        _trusted_var_prefix: Final = "dd_" if callback == "datadog" else "newrelic_" if callback == "newrelic" else None
        _custom_logger_init_args: Final[dict[str, object] | None] = (
            {k: v for k, v in self._trusted_callback_vars if k.startswith(_trusted_var_prefix)}
            if _trusted_var_prefix is not None
            else None
        )

        callback_class: Final = _init_custom_logger_compatible_class(
            callback,
            internal_usage_cache=None,
            llm_router=None,
            custom_logger_init_args=_custom_logger_init_args,
        )
        if callback_class is None:
            return ()

        # With team creds, "newrelic" resolves to the per-team METRICS logger;
        # resolve the name again without creds so the trace logger (OTel v2 /
        # legacy agent) keeps receiving this request.
        _newrelic_trace_class: Final = (
            _init_custom_logger_compatible_class(callback, internal_usage_cache=None, llm_router=None)
            if callback == "newrelic" and _custom_logger_init_args and _custom_logger_init_args.get("newrelic_api_key")
            else None
        )
        if _newrelic_trace_class is not None and _newrelic_trace_class is not callback_class:
            return (callback_class, _newrelic_trace_class)
        return (callback_class,)

    def initialize_standard_callback_dynamic_params(
        self, kwargs: dict[str, object] | None = None
    ) -> StandardCallbackDynamicParams:
        """
        Initialize the standard callback dynamic params from the kwargs

        checks if langfuse_secret_key, gcs_bucket_name in kwargs and sets the corresponding attributes in StandardCallbackDynamicParams
        """

        return _initialize_standard_callback_dynamic_params(kwargs)

    def initialize_standard_built_in_tools_params(
        self, kwargs: Mapping[str, object] | None = None
    ) -> StandardBuiltInToolsParams:
        """
        Initialize the standard built-in tools params from the kwargs

        checks if web_search_options in kwargs or tools and sets the corresponding attribute in StandardBuiltInToolsParams
        """
        return StandardBuiltInToolsParams(
            web_search_options=StandardBuiltInToolCostTracking.get_web_search_options(kwargs or {}),
            file_search=StandardBuiltInToolCostTracking.get_file_search_tool_call(kwargs or {}),
        )

    def get_router_model_id(self) -> str | None:
        """Extract the router deployment model_id from litellm_params.

        Checks both litellm_metadata and metadata for model_info.id.
        Used by cost calculators to look up custom pricing registered
        under the deployment's model_info.id in litellm.model_cost.

        A request-scoped deployment created for forwarded client credentials
        keeps the configured deployment's id in ``original_model_id`` and gets
        a new ``id`` that the router never registers. When the new id has no
        cost-map entry, return the original id so the configured pricing is
        still found.
        """
        if not hasattr(self, "litellm_params"):
            return None
        return priced_router_model_id(
            self.litellm_params  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # Logging.litellm_params is untyped
        )

    def get_preset_cache_key(self) -> str | None:
        preset_cache_key: Final = self._litellm_params_view.get("preset_cache_key")
        return preset_cache_key if isinstance(preset_cache_key, str) else None

    def get_router_pricing_provider(self) -> str | None:
        """The deployment's ``model_info.pricing_provider``, the provider its cost-map lookups run under."""
        return router_pricing_provider(getattr(self, "litellm_params", None))

    def routed_deployment_model(self) -> str | None:
        litellm_params: Final = self._model_call_details_view.get("litellm_params")
        metadata: Final = (
            StandardLoggingPayloadSetup.merge_litellm_metadata(_LITELLM_PARAMS.validate_python(litellm_params))
            if isinstance(litellm_params, dict)
            else {}
        )
        deployment: Final = metadata.get("deployment")
        return deployment if isinstance(deployment, str) else None

    def get_deployment_model_for_cost(self) -> str | None:
        """The provider-qualified model to price against.

        On a batch retrieve both self.model and litellm_params["model"] can be
        unset, and self.model can otherwise carry the router's model_group alias,
        which no cost map resolves. model_call_details holds the deployment's own
        provider-qualified model, so it is preferred.
        """
        candidates: Final = (
            (self.model_call_details or {}).get("model") if hasattr(self, "model_call_details") else None,
            self._litellm_params_view.get("model") if hasattr(self, "litellm_params") else None,
            self.model,
        )
        return next((candidate for candidate in candidates if isinstance(candidate, str) and candidate), None)

    def get_router_deployment_model_info(self) -> ModelInfo | None:
        """See batch_pricing_model_info; None means fall back to the global cost map."""
        return batch_pricing_model_info(
            model_id=self.get_router_model_id(),
            deployment_model=self.get_deployment_model_for_cost(),
            base_model=get_base_model_from_metadata(self.model_call_details),
            custom_llm_provider=_text(self.model_call_details.get("custom_llm_provider")),
        )

    def record_recovered_provider_errors(
        self,
        errors: Sequence[StandardLoggingRecoveredProviderError],
        retried_request_body: Mapping[str, object] | None = None,
    ) -> None:
        recorded: Final = list(errors)
        effective_retried_body: Final = (
            self._pending_retried_request_body if retried_request_body is None else retried_request_body
        )
        self._pending_retried_request_body = None
        self.recovered_provider_errors = recorded
        self.model_call_details.update(
            {"recovered_provider_errors": recorded}
            if effective_retried_body is None
            else {
                "recovered_provider_errors": recorded,
                "retried_request_body": _copy_mapping_for_retry(effective_retried_body),
            }
        )

    def preserving_original_request_for_replay(self) -> _PreservingOriginalRequestForReplay:
        return _PreservingOriginalRequestForReplay(self)

    def _stamp_api_call_start_time(self) -> None:
        if LITELLM_LOGGING_NO_UPSTREAM_LLM_CALL not in self.model_call_details:
            api_call_start_time: Final = datetime.datetime.now()
            self.model_call_details["api_call_start_time"] = api_call_start_time
            self.model_call_details["current_attempt_api_call_start_time"] = api_call_start_time
            if self.model_call_details.get("first_api_call_start_time") is None:
                self.model_call_details["first_api_call_start_time"] = api_call_start_time

    def _record_retry_pre_call(self, additional_args: Mapping[str, object], api_key: object = None) -> None:
        parsed_body: Final = _parse_retry_request_body(additional_args.get("complete_input_dict"))
        if parsed_body is not None:
            self._pending_retried_request_body = _copy_mapping_for_retry(parsed_body)
        api_base: Final = additional_args.get("api_base")
        self.record_call_target(
            str(api_base) if api_base else None,
            api_key if isinstance(api_key, str) else None,
            additional_args.get("headers"),
        )
        self._stamp_api_call_start_time()

    def _enter_retry_request(self) -> bool:
        if not self._has_retry_original_complete_input_dict:
            existing: Final[object] = self.model_call_details.get("additional_args")
            if isinstance(existing, Mapping):
                try:
                    existing_map: Final = _REQUEST_MAPPING.validate_python(existing)
                except ValidationError:
                    pass
                else:
                    if "complete_input_dict" in existing_map:
                        self._retry_original_complete_input_dict = _copy_value_for_retry(
                            existing_map["complete_input_dict"]
                        )
                        self._has_retry_original_complete_input_dict = True
        previous: Final = self._in_retry_request
        self._in_retry_request = True
        return previous

    def _exit_retry_request(self, previous: bool) -> None:
        self._in_retry_request = previous

    def preserving_original_request_for_retry(self) -> AbstractContextManager[None]:
        return _RetryRequestContext(self._enter_retry_request, self._exit_retry_request)

    def update_environment_variables(
        self,
        litellm_params: dict,
        optional_params: dict,
        model: str | None = None,
        user: object = None,
        **additional_params: object,
    ):
        if self.replaying_recovered_request and "optional_params" in self.model_call_details:
            return
        logged_provider: Final = _text(self.model_call_details.get("custom_llm_provider"))
        params_provider: Final = _text(self._litellm_params_view.get("custom_llm_provider"))
        self.optional_params = optional_params
        self.service_tier_dropped_before_sending = False
        if model is not None:
            self.model = model
        self.user = user
        self.litellm_params = {
            **self.litellm_params,
            **scrub_sensitive_keys_in_metadata(litellm_params),
        }
        if params_provider is not None and _text(self._litellm_params_view.get("custom_llm_provider")) is None:
            self.litellm_params["custom_llm_provider"] = params_provider
        self.litellm_request_debug = litellm_params.get("litellm_request_debug", False)
        self.logger_fn = litellm_params.get("logger_fn", None)
        self.model_call_details.update(
            {
                "model": self.model,
                "messages": self.messages,
                "optional_params": self.optional_params,
                "litellm_params": self.litellm_params,
                "start_time": self.start_time,
                "stream": self.stream,
                "user": user,
                "litellm_call_id": self.litellm_call_id,
                "completion_start_time": self.completion_start_time,
                "standard_callback_dynamic_params": self.standard_callback_dynamic_params,
                **_without_logging_owned_billing_fields(_LITELLM_PARAMS.validate_python(optional_params)),
                "call_type": str(self.call_type),
                **_without_logging_owned_billing_fields(additional_params),
            }
        )
        self._copy_logged_provider_to_litellm_params(logged_provider)
        self._log_bridged_tool_names()

        ## check if stream options is set ##  - used by CustomStreamWrapper for easy instrumentation
        if "stream_options" in additional_params:
            self.stream_options = additional_params["stream_options"]
        ## check if custom pricing set ##
        if any(litellm_params.get(key) is not None for key in _CUSTOM_PRICING_KEYS & litellm_params.keys()):
            self.custom_pricing = True

        if "custom_llm_provider" in self.model_call_details:
            self.custom_llm_provider = self.model_call_details["custom_llm_provider"]

    def _copy_logged_provider_to_litellm_params(self, previous_provider: str | None = None) -> None:
        provider: Final = _text(self.model_call_details.get("custom_llm_provider")) or previous_provider
        if provider is None:
            return
        self.model_call_details["custom_llm_provider"] = provider
        logged_params: Final[object] = self.model_call_details.get("litellm_params")
        if not is_str_keyed_dict(logged_params):
            return
        self.litellm_params["custom_llm_provider"] = provider
        if logged_params is not self.litellm_params:
            self.model_call_details["litellm_params"] = {**logged_params, "custom_llm_provider": provider}

    def bill_as_a2a_agent(self, agent_id: str | None, cost_per_query: object) -> None:
        self.a2a_agent_billing = A2AAgentBilling(agent_id=agent_id, cost_per_query=cost_per_query)
        self.resume_billing_as_a2a_agent()

    def resume_billing_as_a2a_agent(self) -> None:
        billing: Final = self.a2a_agent_billing
        if billing is None:
            return
        self.a2a_agent_cost_per_query = billing.cost_per_query
        self.a2a_agent_id = billing.agent_id
        if billing.agent_id is not None:
            self.model_call_details["agent_id"] = billing.agent_id

    def stop_billing_as_a2a_agent(self) -> None:
        if self.a2a_agent_id is not None:
            self.model_call_details.pop("agent_id", None)
        self.a2a_agent_cost_per_query = None

    def stop_attributing_to_a2a_agent(self) -> None:
        self.a2a_agent_id = None

    def record_agentic_loop_params(self, params: AgenticLoopParams) -> None:
        self.model_call_details["agentic_loop_params"] = params

    def record_applied_timeout(self, timeout: float | Timeout) -> None:
        self.applied_timeout = timeout
        self.litellm_params["timeout"] = timeout
        self.model_call_details["litellm_params"] = self.litellm_params

    def record_dropped_service_tier(self) -> None:
        params: Final[object] = getattr(self, "optional_params", None)
        if is_str_keyed_dict(params):
            params.pop("service_tier", None)
            params.pop("serviceTier", None)

    def record_service_tier_dropped_before_sending(self) -> None:
        self.service_tier_dropped_before_sending = True

    def record_client_disconnect(self) -> None:
        litellm_params: Final[object] = self.model_call_details.get("litellm_params")
        if not is_str_keyed_dict(litellm_params):
            return
        request_metadata: Final = tuple(
            (key, metadata)
            for key in ("metadata", "litellm_metadata")
            if is_str_keyed_dict(metadata := litellm_params.get(key))
        )
        for key, existing in request_metadata or (("metadata", {}),):
            litellm_params[key] = {
                **existing,
                "client_disconnected": True,
                "error_information": dict(_CLIENT_DISCONNECTED_ERROR_INFORMATION),
            }

    def update_from_kwargs(
        self,
        kwargs: Mapping[str, object],
        litellm_params: dict[str, object] | None = None,  # mutable-ok: "metadata" is popped from it below
        optional_params: dict[str, object] | None = None,  # mutable-ok: kept as the logging object's own dict
        model: str | None = None,
        user: object = None,
        **additional_params: object,
    ):
        """
        Convenience wrapper around update_environment_variables that
        automatically extracts metadata/litellm_metadata from kwargs,
        so callers don't need to manually plumb them into litellm_params.
        """
        base_litellm_params: Final[dict[str, object]] = {}
        self.model_call_details.pop("model_id", None)

        # The proxy creates the logger before routing. Use this attempt's resolved
        # credential type, clearing any subscription marker on an API-key retry.
        if additional_params.get("custom_llm_provider") == "anthropic" and (
            "anthropic_auth_type" in kwargs or "anthropic_auth_type" in self.litellm_params
        ):
            base_litellm_params["anthropic_auth_type"] = kwargs.get("anthropic_auth_type")

        metadata: Final = kwargs.get("metadata")
        if _is_dict(metadata):
            base_litellm_params["metadata"] = require_attributes(metadata, _Copyable, "copy").copy()
        litellm_metadata: Final = kwargs.get("litellm_metadata")
        if _is_dict(litellm_metadata):
            base_litellm_params["litellm_metadata"] = litellm_metadata
            if "metadata" not in base_litellm_params:
                base_litellm_params["metadata"] = require_attributes(litellm_metadata, _Copyable, "copy").copy()

        if litellm_params:
            # Merge metadata carefully — don't overwrite the merged metadata
            # from kwargs/litellm_metadata with the caller's litellm_params metadata.
            # e.g. anthropic_messages passes Anthropic's native metadata ({user_id: ...})
            # in litellm_params, which would overwrite proxy key-auth fields.
            lp_metadata: Final = litellm_params.pop("metadata", None)
            base_litellm_params.update(litellm_params)
            if lp_metadata and isinstance(lp_metadata, dict):
                merged_metadata: Final = base_litellm_params.setdefault("metadata", {})
                if isinstance(merged_metadata, dict):
                    for k, v in lp_metadata.items():
                        if k not in merged_metadata:
                            merged_metadata[k] = v

        self.update_environment_variables(
            litellm_params=base_litellm_params,
            optional_params=optional_params or {},
            model=model,
            user=user,
            **additional_params,
        )

    def update_messages(self, messages: str | Sequence[object]):
        """
        Update the logged value of the messages in the model_call_details

        Allows pre-call hooks to update the messages before the call is made
        """
        if self.replaying_recovered_request and self.messages is not None:
            return
        logged: Final = [{"role": "user", "content": messages}] if isinstance(messages, str) else messages
        self.messages = logged
        self.model_call_details["messages"] = logged

    def should_run_prompt_management_hooks(
        self,
        non_default_params: Mapping[str, object],
        prompt_id: str | None = None,
        tools: Sequence[Mapping[str, object]] | None = None,
    ) -> bool:
        """
        Return True if prompt management hooks should be run
        """
        return prompt_management_hooks_will_run(non_default_params, prompt_id, tools)

    def get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_variables: dict[str, object] | None,
        prompt_id: str | None = None,
        prompt_spec: PromptSpec | None = None,
        prompt_management_logger: CustomLogger | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        request_kwargs: dict[str, object] | None = None,  # mutable-ok: marker stamped into live request kwargs
        injected_for_every_deployment: bool = False,
        template_applied: bool = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook

        custom_logger: Final = prompt_management_logger or self.get_custom_logger_for_prompt_management(
            model=model,
            non_default_params=non_default_params,
            prompt_id=prompt_id,
            prompt_spec=prompt_spec,
            dynamic_callback_params=self.standard_callback_dynamic_params,
            template_applied=template_applied,
        )

        if custom_logger:
            breakpoints_before: Final = AnthropicCacheControlHook.count_request_cache_breakpoints(messages)
            (
                model,
                messages,
                non_default_params,
            ) = custom_logger.get_chat_completion_prompt(
                model=model,
                messages=messages,
                non_default_params=non_default_params or {},
                prompt_id=prompt_id,
                prompt_spec=prompt_spec,
                prompt_variables=prompt_variables,
                dynamic_callback_params=self.standard_callback_dynamic_params,
                prompt_label=prompt_label,
                prompt_version=prompt_version,
            )
            if request_kwargs is not None:
                AnthropicCacheControlHook.record_gateway_injection(
                    request_kwargs,
                    AnthropicCacheControlHook.count_request_cache_breakpoints(messages) - breakpoints_before,
                    injected_for_every_deployment=injected_for_every_deployment,
                )
        self.messages = messages
        return model, messages, non_default_params

    async def async_get_chat_completion_prompt(
        self,
        model: str,
        messages: list[AllMessageValues],
        non_default_params: dict[str, object],
        prompt_variables: dict[str, object] | None,
        prompt_id: str | None = None,
        prompt_spec: PromptSpec | None = None,
        prompt_management_logger: CustomLogger | None = None,
        tools: list[dict[str, object]] | None = None,
        prompt_label: str | None = None,
        prompt_version: int | None = None,
        request_kwargs: dict[str, object] | None = None,  # mutable-ok: marker stamped into live request kwargs
        injected_for_every_deployment: bool = False,
    ) -> tuple[str, list[AllMessageValues], dict[str, object]]:
        from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook

        custom_logger: Final = prompt_management_logger or self.get_custom_logger_for_prompt_management(
            model=model,
            tools=tools,
            non_default_params=non_default_params,
            prompt_id=prompt_id,
            prompt_spec=prompt_spec,
            dynamic_callback_params=self.standard_callback_dynamic_params,
        )

        if custom_logger:
            breakpoints_before: Final = AnthropicCacheControlHook.count_request_cache_breakpoints(messages)
            (
                model,
                messages,
                non_default_params,
            ) = await custom_logger.async_get_chat_completion_prompt(
                model=model,
                messages=messages,
                non_default_params=non_default_params or {},
                prompt_id=prompt_id,
                prompt_spec=prompt_spec,
                prompt_variables=prompt_variables,
                dynamic_callback_params=self.standard_callback_dynamic_params,
                litellm_logging_obj=self,
                tools=tools,
                prompt_label=prompt_label,
                prompt_version=prompt_version,
            )
            if request_kwargs is not None:
                AnthropicCacheControlHook.record_gateway_injection(
                    request_kwargs,
                    AnthropicCacheControlHook.count_request_cache_breakpoints(messages) - breakpoints_before,
                    injected_for_every_deployment=injected_for_every_deployment,
                )
        self.messages = messages
        return model, messages, non_default_params

    def _auto_detect_prompt_management_logger(
        self,
        prompt_id: str,
        prompt_spec: PromptSpec | None,
        dynamic_callback_params: StandardCallbackDynamicParams,
    ) -> CustomLogger | None:
        """
        Auto-detect which prompt management system owns the given prompt_id.

        This allows  a user to just pass prompt_id in the completion call and it will be auto-detected which system owns this prompt.

        Args:
            prompt_id: The prompt ID to check
            dynamic_callback_params: Dynamic callback parameters for should_run_prompt_management checks

        Returns:
            A CustomLogger instance if a matching prompt management system is found, None otherwise
        """
        prompt_management_loggers: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(
            callback_type=CustomPromptManagement
        )

        for logger in prompt_management_loggers:
            if isinstance(logger, CustomPromptManagement):
                try:
                    if logger.should_run_prompt_management(
                        prompt_id=prompt_id,
                        prompt_spec=prompt_spec,
                        dynamic_callback_params=dynamic_callback_params,
                    ):
                        self.model_call_details["prompt_integration"] = logger.__class__.__name__
                        return logger
                except Exception:
                    # If check fails, continue to next logger
                    continue

        return None

    @staticmethod
    def _prompt_manager_runs_without_prompt_id(
        logger: CustomLogger,
        prompt_spec: PromptSpec | None,
        dynamic_callback_params: StandardCallbackDynamicParams | None,
    ) -> bool:
        if not isinstance(logger, CustomPromptManagement):
            return False
        try:
            return logger.should_run_prompt_management(
                prompt_id=None,
                prompt_spec=prompt_spec,
                dynamic_callback_params=dynamic_callback_params or StandardCallbackDynamicParams(),
            )
        except Exception:
            return False

    def get_custom_logger_for_prompt_management(
        self,
        model: str,
        non_default_params: Mapping[str, object],
        tools: Sequence[Mapping[str, object]] | None = None,
        prompt_id: str | None = None,
        prompt_spec: PromptSpec | None = None,
        dynamic_callback_params: StandardCallbackDynamicParams | None = None,
        template_applied: bool = False,
    ) -> CustomLogger | None:
        """
        Get a custom logger for prompt management based on model name or available callbacks.

        Args:
            model: The model name to check for prompt management integration
            non_default_params: Non-default parameters passed to the completion call
            tools: Optional tools passed to the completion call
            prompt_id: Optional prompt ID to auto-detect which system owns this prompt
            dynamic_callback_params: Dynamic callback parameters for should_run_prompt_management checks
            template_applied: An earlier layer of this request already applied its prompt template, so only the
                cache control and vector store passes may still run

        Returns:
            A CustomLogger instance if one is found, None otherwise
        """
        if (
            not template_applied
            and (
                template_logger := self._get_custom_logger_for_prompt_template(
                    model=model,
                    prompt_id=prompt_id,
                    prompt_spec=prompt_spec,
                    dynamic_callback_params=dynamic_callback_params,
                )
            )
            is not None
        ):
            return template_logger

        if (
            anthropic_cache_control_logger
            := AnthropicCacheControlHook.get_custom_logger_for_anthropic_cache_control_hook(non_default_params)
        ):
            self.model_call_details["prompt_integration"] = anthropic_cache_control_logger.__class__.__name__
            return anthropic_cache_control_logger

        #########################################################
        # Vector Store / Knowledge Base hooks
        #########################################################
        if litellm.vector_store_registry is not None:
            vector_store_custom_logger: Final = _init_custom_logger_compatible_class(
                logging_integration="vector_store_pre_call_hook",
                internal_usage_cache=None,
                llm_router=None,
            )
            self.model_call_details["prompt_integration"] = vector_store_custom_logger.__class__.__name__
            # Add to global callbacks so post-call hooks are invoked
            if vector_store_custom_logger and vector_store_custom_logger not in litellm.callbacks:
                litellm.logging_callback_manager.add_litellm_callback(vector_store_custom_logger)
            return vector_store_custom_logger

        return None

    def _get_custom_logger_for_prompt_template(
        self,
        model: str,
        prompt_id: str | None,
        prompt_spec: PromptSpec | None,
        dynamic_callback_params: StandardCallbackDynamicParams | None,
    ) -> CustomLogger | None:
        # First check if model starts with a known custom logger compatible callback
        # This takes precedence for backward compatibility
        for callback_name in prompt_management_callback_names(litellm._known_custom_logger_compatible_callbacks):
            if model.startswith(callback_name):
                custom_logger = _init_custom_logger_compatible_class(
                    logging_integration=callback_name,
                    internal_usage_cache=None,
                    llm_router=None,
                )
                if custom_logger is not None:
                    self.model_call_details["prompt_integration"] = model.split("/")[0]
                    return custom_logger

        # If prompt_id is provided, try to auto-detect which system has this prompt
        if prompt_id and dynamic_callback_params is not None:
            auto_detected_logger: Final = self._auto_detect_prompt_management_logger(
                prompt_id=prompt_id,
                prompt_spec=prompt_spec,
                dynamic_callback_params=dynamic_callback_params,
            )
            if auto_detected_logger is not None:
                return auto_detected_logger

        # Then check for any registered CustomPromptManagement loggers (fallback)
        prompt_management_loggers: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(
            callback_type=CustomPromptManagement
        )

        for logger in prompt_management_loggers:
            if prompt_id is None and not self._prompt_manager_runs_without_prompt_id(
                logger=logger,
                prompt_spec=prompt_spec,
                dynamic_callback_params=dynamic_callback_params,
            ):
                continue
            self.model_call_details["prompt_integration"] = logger.__class__.__name__
            return logger

        return None

    def get_custom_logger_for_anthropic_cache_control_hook(
        self, non_default_params: Mapping[str, object]
    ) -> CustomLogger | None:
        if non_default_params.get("cache_control_injection_points", None):
            custom_logger: Final = _init_custom_logger_compatible_class(
                logging_integration="anthropic_cache_control_hook",
                internal_usage_cache=None,
                llm_router=None,
            )
            return custom_logger
        return None

    def _get_raw_request_body(self, data: dict[str, object] | str | None) -> dict[str, object]:
        if data is None:
            return {"error": "Received empty dictionary for raw request body"}
        if isinstance(data, str):
            try:
                return json.loads(data)
            except Exception:
                return {"error": f"Unable to parse raw request body. Got - {data}"}
        return data

    def _get_masked_api_base(self, api_base: str | None) -> str:
        return str(mask_api_base_credentials(api_base or ""))

    def record_call_credential(self, api_key: object, headers: object) -> None:
        provider: Final = self.model_call_details.get("custom_llm_provider")
        self.model_info_api_key = model_info_lookup_api_key(
            self.model, provider if isinstance(provider, str) else None, sent_bearer_credential(headers, api_key)
        )

    def record_call_target(self, api_base: str | None, api_key: object, headers: object) -> None:
        self.record_call_credential(api_key, headers)
        self.model_call_details["litellm_params"]["api_base"] = self._get_masked_api_base(api_base)

    def _pre_call(
        self,
        input: object,
        api_key: object,
        model: object = None,
        additional_args: Mapping[str, object] = EMPTY_MAPPING,
    ):
        """
        Common helper function across the sync + async pre-call function
        """
        if self.replaying_recovered_request:
            request_args: Final = as_str_mapping(additional_args)
            complete_input_dict: Final = (
                as_str_mapping(request_args.get("complete_input_dict")) if request_args is not None else None
            )
            if complete_input_dict is not None:
                self.model_call_details["retried_request_body"] = _copy_mapping_for_retry(complete_input_dict)
            if "input" in self.model_call_details and "additional_args" in self.model_call_details:
                return

        self._has_retry_original_complete_input_dict = False
        self._retry_original_complete_input_dict = None
        self._pending_retried_request_body = None
        self.model_call_details["input"] = input
        self.model_call_details["api_key"] = api_key
        self.model_call_details["additional_args"] = additional_args
        self.model_call_details["log_event_type"] = "pre_api_call"
        if is_classifier_call(self.call_type, self.model_call_details.get("litellm_params") or EMPTY_MAPPING):
            self.classifier_input = (
                None
                if should_redact_message_logging(self.model_call_details)
                else classifier_input_snapshot(
                    additional_args.get("complete_input_dict"), openai_sdk=additional_args.get("openai_sdk") is True
                )
            )
        if model:  # if model name was changes pre-call, overwrite the initial model call name with the new one
            self.model_call_details["model"] = model
        request: Final = _REQUEST_MAPPING.validate_python(additional_args)
        api_base: Final = request.get("api_base")
        self.record_call_target(
            str(api_base) if api_base else None,
            api_key if isinstance(api_key, str) else None,
            request.get("headers"),
        )

    def pre_call(self, input, api_key: object, model: object = None, additional_args={}):
        # Log the exact input to the LLM API
        try:
            if self._in_retry_request:
                self._record_retry_pre_call(_REQUEST_MAPPING.validate_python(additional_args), api_key=api_key)
                return
            self._pre_call(
                input=input,
                api_key=api_key,
                model=model,
                additional_args=additional_args,
            )

            # User Logging -> if you pass in a custom logging function
            self._print_llm_call_debugging_log(
                api_base=additional_args.get("api_base", ""),
                headers=additional_args.get("headers", {}),
                additional_args=additional_args,
            )
            # log raw request to provider (like LangFuse) -- if opted in.
            if (self.log_raw_request_response is True or litellm.log_raw_request_response is True) and not (
                self.replaying_recovered_request and "raw_request_typed_dict" in self.model_call_details
            ):
                _litellm_params: Final = require_attributes(
                    self._model_call_details_view.get("litellm_params", dict[str, object]()), _ParamsLookup, "get"
                )
                _metadata: Final = _litellm_params.get("metadata", dict[str, object]()) or dict[str, object]()
                try:
                    self.model_call_details["raw_request_typed_dict"] = RawRequestTypedDict(
                        raw_request_api_base=self._get_masked_api_base(str(additional_args.get("api_base") or "")),
                        raw_request_body=self._get_raw_request_body(additional_args.get("complete_input_dict", {})),
                        # NOTE: setting ignore_sensitive_headers to True will cause
                        # the Authorization header to be leaked when calls to the health
                        # endpoint are made and fail.
                        raw_request_headers=self._get_masked_headers(
                            additional_args.get("headers", {}) or {},
                        ),
                        error=None,
                    )
                    if should_redact_message_logging(self.model_call_details) or not logs_provider_request():
                        if not has_attributes(_metadata, _MetadataSlot, "__setitem__"):
                            raise TypeError(f"'{type(_metadata).__name__}' object does not support item assignment")
                        _metadata["raw_request"] = REDACTED_BY_LITELLM
                    else:
                        curl_command: Final = self._get_request_curl_command(
                            api_base=additional_args.get("api_base", ""),
                            headers=additional_args.get("headers", {}),
                            additional_args=additional_args,
                            data=additional_args.get("complete_input_dict", {}),
                        )
                        redacted_curl_command: Final = redact_string(str(curl_command))
                        if not has_attributes(_metadata, _MetadataSlot, "__setitem__"):
                            raise TypeError(f"'{type(_metadata).__name__}' object does not support item assignment")
                        _metadata["raw_request"] = redacted_curl_command
                except Exception as e:
                    self.model_call_details["raw_request_typed_dict"] = RawRequestTypedDict(
                        error=str(e),
                    )
                    unlogged_raw_request: Final = redact_string(
                        f"Unable to Log \
                        raw request: {e}"
                    )
                    if not has_attributes(_metadata, _MetadataSlot, "__setitem__"):
                        raise TypeError(f"'{type(_metadata).__name__}' object does not support item assignment")
                    _metadata["raw_request"] = unlogged_raw_request
            if getattr(self, "logger_fn", None) and callable(self.logger_fn):
                try:
                    self.logger_fn(
                        self.model_call_details
                    )  # Expectation: any logger function passed in by the user should accept a dict object
                except Exception as e:
                    verbose_logger.exception(
                        "LiteLLM.LoggingError: [Non-Blocking] Exception occurred while logging %s", e
                    )

            # A proxy-gate failure (auth, rate limit, client disconnect) fires pre_call for its callbacks
            # without any provider handoff, so it must not stamp the handoff instants.
            self._stamp_api_call_start_time()
            # Input Integration Logging -> If you want to log the fact that an attempt to call the model was made
            _run_callbacks_sync(
                Hook.provider_request_sent,
                self._input_callbacks(),
                self.model_call_details,
                self._log_provider_request_sent,
            )
        except Exception as e:
            verbose_logger.exception("LiteLLM.LoggingError: [Non-Blocking] Exception occurred while logging %s", e)
            verbose_logger.error("LiteLLM.Logging: is sentry capture exception initialized %s", capture_exception)
            if capture_exception:  # log this error to sentry for debugging
                capture_exception(e)

        if self.raw_request_only:
            raise RawRequestCaptured()

    def _input_callbacks(self) -> tuple[str | Callable[..., object] | CustomLogger, ...]:
        return (
            *self._without_replaced_global_callbacks(litellm.input_callback),
            *(self.dynamic_input_callbacks or ()),
        )

    def _breadcrumb_details(self) -> dict[str, object]:  # mutable-ok: the breadcrumb pops message keys from it
        details: Final = call_details_for_callbacks(self.model_call_details)
        try:
            return logged_call_details(copy.deepcopy(details))
        except Exception:
            return logged_call_details(details)

    def _log_provider_request_sent(self, callback: object, _kwargs: object) -> None:
        try:
            if callback == "sentry" and add_breadcrumb:
                details_to_log: Final = self._breadcrumb_details()
                if litellm.turn_off_message_logging:
                    # make a copy of the _model_Call_details and log it
                    details_to_log.pop("messages", None)
                    details_to_log.pop("input", None)
                    details_to_log.pop("prompt", None)

                add_breadcrumb(
                    category="litellm.llm_call",
                    message=f"Model Call Details pre-call: {details_to_log}",
                    level="info",
                )

            elif isinstance(callback, CustomLogger):  # custom logger class
                callback.log_pre_api_call(
                    model=self.model,
                    messages=self.messages,
                    kwargs=self.model_call_details,
                )
            elif callable(callback) and customLogger is not None:  # custom logger functions
                customLogger.log_input_event(
                    model=self.model,
                    messages=self.messages,
                    kwargs=self.model_call_details,
                    print_verbose=print_verbose,
                    callback_func=callback,
                )
        except Exception as e:
            verbose_logger.exception("litellm.Logging.pre_call(): Exception occured - %s", e)
            verbose_logger.debug("LiteLLM.Logging: is sentry capture exception initialized %s", capture_exception)
            if capture_exception:  # log this error to sentry for debugging
                capture_exception(e)

    def _print_llm_call_debugging_log(
        self,
        api_base: str,
        headers: dict[str, object] | None,
        additional_args: dict,
    ):
        """
        Internal debugging helper function

        Prints the RAW curl command sent from LiteLLM
        """
        if is_debugging_on() or self.litellm_request_debug:
            if litellm.json_logs:
                masked_headers: Final = self._get_masked_headers(headers or {})
                masked_api_base: Final = self._get_masked_api_base(str(api_base or ""))
                if self.litellm_request_debug:
                    verbose_logger.warning(  # .warning ensures this shows up in all environments
                        "POST Request Sent from LiteLLM",
                        extra={"api_base": {masked_api_base}, **masked_headers},
                    )
                else:
                    verbose_logger.debug(
                        "POST Request Sent from LiteLLM",
                        extra={"api_base": {masked_api_base}, **masked_headers},
                    )
            else:
                headers = additional_args.get("headers", {})
                if headers is None:
                    headers = {}
                data: Final = additional_args.get("complete_input_dict", {})
                api_base = str(additional_args.get("api_base", ""))
                curl_command: Final = self._get_request_curl_command(
                    api_base=api_base,
                    headers=headers,
                    additional_args=additional_args,
                    data=data,
                )
                if self.litellm_request_debug:
                    verbose_logger.warning(
                        "\x1b[92m%s\x1b[0m\n", curl_command
                    )  # .warning ensures this shows up in all environments
                else:
                    verbose_logger.debug("\x1b[92m%s\x1b[0m\n", curl_command)

    def _get_request_body(self, data: Mapping[str, object]) -> str:
        return str(data)

    def _get_request_curl_command(
        self, api_base: str, headers: dict[str, object] | None, additional_args: dict, data: Mapping[str, object]
    ) -> str:
        masked_api_base: Final = self._get_masked_api_base(api_base)
        if headers is None:
            headers = {}
        curl_command = "\n\nPOST Request Sent from LiteLLM:\n"
        curl_command += "curl -X POST \\\n"
        curl_command += f"{masked_api_base} \\\n"
        masked_headers: Final = self._get_masked_headers(headers)
        formatted_headers: Final = " ".join([f"-H '{k}: {v}'" for k, v in masked_headers.items()])
        curl_command += f"{formatted_headers} \\\n" if formatted_headers.strip() != "" else ""
        curl_command += f"-d '{self._get_request_body(data)}'\n"
        if additional_args.get("request_str", None) is not None:
            # print the sagemaker / bedrock client request
            curl_command = "\nRequest Sent from LiteLLM:\n"
            request_str: Final = additional_args.get("request_str", "")
            curl_command += request_str
        return curl_command

    def _get_masked_headers(
        self, headers: Mapping[str, object], ignore_sensitive_headers: bool = False
    ) -> dict[str, object]:
        """
        Internal debugging helper function

        Masks the headers of the request sent from LiteLLM
        """
        masked: Final = get_masked_values(headers, ignore_sensitive_values=ignore_sensitive_headers)
        return {
            name: REDACTED_HEADER_VALUE if is_vertex_labels_header(name) else value for name, value in masked.items()
        }

    def post_call(self, original_response, input=None, api_key=None, additional_args={}) -> None:
        # Log the exact result from the LLM API, for streaming - log the type of response received
        if isinstance(original_response, dict):
            original_response = (
                json.dumps(original_response, default=str)
                if self._original_response_may_be_read()
                else _ORIGINAL_RESPONSE_NOT_RETAINED
            )
        try:
            preserve_original: Final = (
                self.replaying_recovered_request
                and "input" in self.model_call_details
                and "additional_args" in self.model_call_details
            )
            self.model_call_details["api_key"] = api_key
            if not preserve_original:
                self.model_call_details["input"] = input
                if self._has_retry_original_complete_input_dict:
                    preserved_input: Final = _copy_value_for_retry(self._retry_original_complete_input_dict)
                    self.model_call_details["additional_args"] = (
                        {**additional_args, "complete_input_dict": preserved_input}
                        if isinstance(additional_args, Mapping)
                        else {"complete_input_dict": preserved_input}
                    )
                else:
                    self.model_call_details["additional_args"] = additional_args
            else:
                existing_additional_args: Final = as_str_mapping(self.model_call_details.get("additional_args"))
                incoming_additional_args: Final = as_str_mapping(additional_args)
                has_incoming_body: Final = incoming_additional_args is not None and bool(
                    incoming_additional_args.get("complete_input_dict")
                )
                has_existing_body: Final = (
                    existing_additional_args is not None and "complete_input_dict" in existing_additional_args
                )
                if (
                    has_incoming_body
                    and has_existing_body
                    and not should_redact_message_logging(self.model_call_details)
                ):
                    assert incoming_additional_args is not None and existing_additional_args is not None
                    preserved_replay_input: Final = _copy_value_for_retry(
                        existing_additional_args["complete_input_dict"]
                    )
                    self.model_call_details["additional_args"] = {
                        **incoming_additional_args,
                        "complete_input_dict": preserved_replay_input,
                    }
                else:
                    self.model_call_details["additional_args"] = additional_args
            self.model_call_details["original_response"] = original_response
            self.model_call_details["log_event_type"] = "post_api_call"

            attr: Literal["warning", "debug"]
            if self.litellm_request_debug:
                attr = "warning"
            else:
                attr = "debug"

            callattr: Final = verbose_logger.warning if attr == "warning" else verbose_logger.debug
            callattr(
                "RAW RESPONSE:\n%s\n\n",
                self._model_call_details_view.get("original_response", self._model_call_details_view),
            )
            if getattr(self, "logger_fn", None) and callable(self.logger_fn):
                try:
                    self.logger_fn(
                        self.model_call_details
                    )  # Expectation: any logger function passed in by the user should accept a dict object
                except Exception as e:
                    verbose_logger.exception(
                        "LiteLLM.LoggingError: [Non-Blocking] Exception occurred while logging %s", e
                    )
            redact_message_input_output_from_logging(
                model_call_details=(self.model_call_details if hasattr(self, "model_call_details") else {}),
                result=original_response,
            )
            # Input Integration Logging -> If you want to log the fact that an attempt to call the model was made

            _run_callbacks_sync(
                Hook.provider_response_received,
                self._input_callbacks(),
                call_details_for_callbacks(self.model_call_details),
                self._log_provider_response_received,
            )
        except Exception as e:
            verbose_logger.exception("LiteLLM.LoggingError: [Non-Blocking] Exception occurred while logging %s", e)

    def _original_response_may_be_read(self) -> bool:
        return (
            callable(getattr(self, "logger_fn", None))
            or self.litellm_request_debug
            or is_debugging_on()
            or litellm.set_verbose is True
            or self._callbacks_may_read_original_response()
        )

    def _callbacks_may_read_original_response(self) -> bool:
        try:
            return any(
                _callback_may_read_original_response(callback)
                for callback in itertools.chain(
                    litellm.logging_callback_manager.get_all_callbacks(),
                    litellm.input_callback,
                    litellm._async_input_callback,  # pyright: ignore[reportPrivateUsage]  # no public accessor
                    self.dynamic_input_callbacks or (),
                    self.dynamic_success_callbacks or (),
                    self.dynamic_async_success_callbacks or (),
                    self.dynamic_failure_callbacks or (),
                    self.dynamic_async_failure_callbacks or (),
                )
            )
        except (AttributeError, RuntimeError, TypeError, ValueError):
            return True

    def _log_provider_response_received(self, callback: object, _kwargs: object) -> None:
        try:
            if callback == "sentry" and add_breadcrumb:
                verbose_logger.debug("reaches sentry breadcrumbing")
                details_to_log: Final = self._breadcrumb_details()
                if litellm.turn_off_message_logging:
                    # make a copy of the _model_Call_details and log it
                    details_to_log.pop("messages", None)
                    details_to_log.pop("input", None)
                    details_to_log.pop("prompt", None)

                add_breadcrumb(
                    category="litellm.llm_call",
                    message=f"Model Call Details post-call: {details_to_log}",
                    level="info",
                )
            elif isinstance(callback, CustomLogger):  # custom logger class
                callback.log_post_api_call(
                    kwargs=call_details_for_callbacks(self.model_call_details),
                    response_obj=None,
                    start_time=self.start_time,
                    end_time=None,
                )
        except Exception as e:
            verbose_logger.exception(
                "LiteLLM.LoggingError: [Non-Blocking] Exception occurred while post-call logging with integrations %s",
                e,
            )
            verbose_logger.debug("LiteLLM.Logging: is sentry capture exception initialized %s", capture_exception)
            if capture_exception:  # log this error to sentry for debugging
                capture_exception(e)

    async def async_post_mcp_tool_call_hook(
        self,
        kwargs: dict[str, object],
        response_obj: "CallToolResult",
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> "CallToolResult":
        """Apply ordered MCP content callbacks to the result returned to the caller."""
        from litellm.types.llms.base import HiddenParams

        run: Final = _McpToolCallRun(
            kwargs=kwargs,  # pyright: ignore[reportUnknownArgumentType]  # kwargs arrives as a bare dict
            response_obj=response_obj,
            structured_result=response_obj,
            start_time=start_time,
            end_time=end_time,
            hidden_params=HiddenParams(),
        )
        callbacks: Final = self.get_combined_callback_list(
            dynamic_success_callbacks=self.dynamic_success_callbacks,
            global_callbacks=litellm.success_callback,
        )
        await _run_callbacks(
            Hook.mcp_tool_result, callbacks, run.kwargs, functools.partial(self._post_mcp_tool_call_start, run)
        )
        return response_obj

    def _post_mcp_tool_call_start(
        self, run: "_McpToolCallRun", callback: object, _kwargs: object
    ) -> Awaitable[None] | None:
        return self._post_mcp_tool_call_one(run, callback) if isinstance(callback, CustomLogger) else None

    @contextmanager
    def _logging_guardrail_run(
        self,
        callback: CustomGuardrail,
        details: dict[str, object],  # mutable-ok: legacy logging hooks take and return the live call details
        result: object,
        hook_name: str,
    ) -> Generator[_GuardrailHookRun, None, None]:
        self.shadow_eval_request_snapshot = None
        rewrites_content: Final = subclass_overrides_hook(type(callback), hook_name, CustomGuardrail)
        hook_input: Final = (
            with_served_output_texts(result, details.get(SERVED_OUTPUT_TEXTS_KEY)) if rewrites_content else result
        )
        run: Final = _GuardrailHookRun(
            details=details,
            result=hook_input,
            hook_input=_GuardrailHookInput(
                unhooked_result=result,
                served_text_differs=hook_input is not result,
                prompt_fields_fingerprint=logged_content_fingerprint(details, hook_input),
                content=_logged_content(details, hook_input) if rewrites_content else None,
            ),
        )
        if _guardrail_action_metrics_enabled():
            recorded_before: Final = self._recorded_guardrail_count(details)
            slo_before: Final = len(_standard_logging_guardrail_entries(details))
            snapshot: Final = (
                self._guardrail_logging_content_snapshot(details, hook_input) if rewrites_content else None
            )

            def content_changed() -> bool:
                if snapshot is None:
                    return False
                after: Final = self._guardrail_logging_content_snapshot(run.details, run.result)
                return after is not None and after != snapshot

            def record(exc: Exception | None) -> None:
                self._emit_guardrail_action_metrics(
                    callback=callback,
                    hook_type="logging_only",
                    request_data=run.details,
                    recorded_before=recorded_before,
                    status="success" if exc is None else "error",
                    exc=exc,
                    content_modified=content_changed,
                    extra_new_entries=_standard_logging_guardrail_entries(run.details)[slo_before:],
                )

            try:
                yield run
            except Exception as exc:
                record(exc)
                raise
            else:
                record(None)
        else:
            yield run

    def _logged_guardrail_run(self, run: _GuardrailHookRun) -> _LogHookRun:
        return self._logged_hook_run(
            run, self._logged_messages(run.details) if _guardrail_masked_logged_messages(run) else {}
        )

    async def _async_logged_guardrail_run(self, run: _GuardrailHookRun) -> _LogHookRun:
        logged_messages: Final[Mapping[str, object]] = (
            await self._async_logged_messages(run.details) if _guardrail_masked_logged_messages(run) else {}
        )
        return self._logged_hook_run(run, logged_messages)

    def _logged_hook_run(self, run: _GuardrailHookRun, logged_messages: Mapping[str, object]) -> _LogHookRun:
        details, result = self._logged_as_the_guardrail_left_it(run, logged_messages)
        self.logging_only_guardrail_masked, logged_details, logged_result = logs_without_prompt_fields_once_masked(
            self.logging_only_guardrail_masked, run.hook_input.prompt_fields_fingerprint, details, result
        )
        return _LogHookRun(details=logged_details, result=logged_result)

    def _logged_as_the_guardrail_left_it(
        self, run: _GuardrailHookRun, logged_messages: Mapping[str, object]
    ) -> tuple[dict[str, object], object]:  # mutable-ok: legacy logging hooks take and return the live call details
        if run.hook_input.content is None:
            return run.details, run.result
        masked_reply: Final = _guardrail_masked_reply(run)
        hooked_result: Final = (
            _masked_reply_without_stream_logprobs(run) if masked_reply else run.hook_input.unhooked_result
        )
        logged_reply: Final = self._loggable_reply(hooked_result) if masked_reply else None
        logged_details: Final = run.details if logged_reply is None else _with_logged_reply(run.details, logged_reply)
        payload: Final = as_str_mapping(logged_details.get("standard_logging_object"))
        if payload is None or (not logged_messages and logged_reply is None):
            return logged_details, hooked_result
        payload_fields: Final = {
            **logged_messages,
            **({} if logged_reply is None else _logged_response_field(payload, logged_reply, logged_details)),
        }
        return {**logged_details, "standard_logging_object": {**payload, **payload_fields}}, hooked_result

    def _logged_messages(self, details: Mapping[str, object]) -> Mapping[str, object]:
        with_system_prompt: Final = StandardLoggingPayloadSetup.append_system_prompt_messages(
            kwargs=details, messages=details.get("messages")
        )
        loggable: Final = _loggable_messages(with_system_prompt)
        if isinstance(loggable, ValidationError):
            return {"messages": with_system_prompt}
        return self._logged_truncated_messages(logged_request_messages(truncate_base64_in_messages(loggable)))

    async def _async_logged_messages(self, details: Mapping[str, object]) -> Mapping[str, object]:
        with_system_prompt: Final = StandardLoggingPayloadSetup.append_system_prompt_messages(
            kwargs=details, messages=details.get("messages")
        )
        loggable: Final = _loggable_messages(with_system_prompt)
        if isinstance(loggable, ValidationError):
            return {"messages": with_system_prompt}
        return self._logged_truncated_messages(
            logged_request_messages(await truncate_base64_in_messages_async(loggable))
        )

    def _logged_truncated_messages(self, logged: _LoggableMessages) -> Mapping[str, object]:
        self.truncated_messages_for_logging = logged
        return {"messages": logged}

    def _loggable_reply(self, reply: object) -> _LoggedReply | None:
        if self.stream is not True:
            return _LoggedReply(reply)
        streamed: Final = (
            self._as_served_chat_response(reply.response)
            if isinstance(reply, ResponseCompletedEvent | ResponseIncompleteEvent | ResponseFailedEvent)
            else reply
        )
        if isinstance(
            streamed, ModelResponse | TextCompletionResponse | ResponsesAPIResponse | InteractionsAPIResponse
        ):
            return _LoggedReply(self._client_facing_streaming_response(streamed))
        return None

    @staticmethod
    def _guardrail_logging_content_snapshot(details: Mapping[str, object], result: object) -> str | None:
        try:
            return repr((details.get("messages"), result))
        except Exception:  # noqa: BLE001  # a custom payload's repr must not prevent a logging guardrail from running
            return None

    @staticmethod
    def _emit_guardrail_action_metrics(
        callback: CustomGuardrail,
        hook_type: str,
        request_data: object,
        recorded_before: int,
        status: str,
        exc: BaseException | None,
        content_modified: Callable[[], bool] | bool = False,
        extra_new_entries: Sequence[object] = (),
    ) -> None:
        if not _guardrail_action_metrics_enabled():
            return
        try:
            from litellm.proxy.utils import ProxyLogging
        except ImportError:
            return

        ProxyLogging.emit_guardrail_action_metrics(
            guardrail_name=callback.guardrail_name or type(callback).__name__,
            hook_type=hook_type,
            request_data=request_data,
            recorded_before=recorded_before,
            status=status,
            exc=exc,
            content_modified=content_modified,
            extra_new_entries=extra_new_entries,
        )

    @staticmethod
    def _recorded_guardrail_entries(request_data: object) -> Sequence[object]:
        mapping: Final = as_str_mapping(request_data)
        if mapping is None:
            return ()
        metadata_key: Final = get_metadata_variable_name_from_kwargs(mapping)
        bucket: Final = as_str_mapping(mapping.get(metadata_key))
        recorded: Final = bucket.get("standard_logging_guardrail_information") if bucket is not None else None
        entries: Final = as_object_list(recorded)
        return entries if entries is not None else object_items(recorded)

    @staticmethod
    def _recorded_guardrail_count(request_data: object) -> int:
        return len(Logging._recorded_guardrail_entries(request_data))

    def _post_mcp_guardrail_ran(
        self, callback: CustomGuardrail, request_data: Mapping[str, object], recorded_before: int
    ) -> bool:
        from litellm.types.guardrails import GuardrailEventHooks

        name: Final = callback.guardrail_name or type(callback).__name__
        new_entries: Final = self._recorded_guardrail_entries(request_data)[recorded_before:]
        if any(
            entry.get("guardrail_name") in (None, name)
            for entry in map(as_str_mapping, new_entries)
            if entry is not None
        ):
            return True
        return callback.should_run_guardrail(data=request_data, event_type=GuardrailEventHooks.post_mcp_call) is True  # pyright: ignore[reportUnknownMemberType]  # should_run_guardrail accepts bare dict

    async def _post_mcp_tool_call_one(self, run: "_McpToolCallRun", callback: CustomLogger) -> None:
        response_obj: Final = run.response_obj
        structured_result: Final = run.structured_result

        guardrail: Final = (
            callback
            if isinstance(callback, CustomGuardrail)
            and _guardrail_action_metrics_enabled()
            and subclass_overrides_hook(type(callback), "async_post_mcp_tool_call_hook")
            else None
        )
        if guardrail is not None:
            # Some native hooks copy kwargs before recording their verdict in the shared metadata.
            get_or_create_metadata_bucket(run.kwargs)
        recorded_before: Final = self._recorded_guardrail_count(run.kwargs) if guardrail is not None else 0
        caught_exc: BaseException | None = None  # rebind-ok: captured across try/except for action metrics
        content_modified = False  # rebind-ok: tracks whether hook modified MCP tool call output
        completed = False  # rebind-ok: distinguishes normal completion from BaseException unwind
        try:
            original_content: Final = copy.deepcopy(response_obj.content)
            original_structured_content: Final = copy.deepcopy(structured_result.structured_content)
            callback_response: Final = MCPPostCallResponseObject(
                mcp_tool_call_response=copy.deepcopy(original_content), hidden_params=run.hidden_params
            )
            hook_content, hook_exc = await self._post_mcp_tool_call_content(run, callback, callback_response)
            caught_exc = hook_exc  # rebind-ok: captured from _post_mcp_tool_call_content for action metrics
            structured_replacement_matches: Final = (
                structured_result.structured_content != original_structured_content
                and (hook_content is None or hook_content == original_content or response_obj.content == hook_content)
            )
            if hook_content is not None and hook_content != original_content:
                response_obj.content[:] = hook_content
                content_modified = True  # rebind-ok: tracks whether hook modified MCP tool call output
            if (
                response_obj.content != original_content
                and structured_result.structured_content is not None
                and not structured_replacement_matches
            ):
                structured_result.structured_content = None
                structured_result.is_error = True
        except Exception as e:
            caught_exc = e  # rebind-ok: captured across try/except for action metrics
            verbose_logger.exception("LiteLLM.LoggingError: [Non-Blocking] Exception occurred while logging %s", e)
        else:
            completed = True  # rebind-ok: distinguishes normal completion from BaseException unwind
        finally:
            finished: Final = completed or caught_exc is not None
            if (
                finished
                and guardrail is not None
                and self._post_mcp_guardrail_ran(guardrail, run.kwargs, recorded_before)
            ):
                self._emit_guardrail_action_metrics(
                    callback=guardrail,
                    hook_type="post_mcp_call",
                    request_data=run.kwargs,
                    recorded_before=recorded_before,
                    status="error" if caught_exc is not None else "success",
                    exc=caught_exc,
                    content_modified=content_modified,
                )

    async def _post_mcp_tool_call_content(
        self, run: "_McpToolCallRun", callback: CustomLogger, callback_response: MCPPostCallResponseObject
    ) -> "tuple[Sequence[TextContent | ImageContent | EmbeddedResource] | None, BaseException | None]":
        try:
            response: Final = await callback.async_post_mcp_tool_call_hook(
                kwargs=run.kwargs,
                response_obj=callback_response,
                start_time=run.start_time,
                end_time=run.end_time,
            )
            hook_content: Final = (
                self._parse_post_mcp_call_hook_response(response=response)
                if response is not None
                else callback_response.mcp_tool_call_response
            )
            if response is not None:
                run.hidden_params = response.hidden_params
        except Exception as e:
            verbose_logger.exception("LiteLLM.LoggingError: [Non-Blocking] Exception occurred while logging %s", e)
            return None, e
        else:
            return hook_content, None

    def _parse_post_mcp_call_hook_response(
        self, response: MCPPostCallResponseObject | None
    ) -> "Sequence[TextContent | ImageContent | EmbeddedResource] | None":
        """
        Parse the response from the post_mcp_tool_call_hook

        1. Unpack the mcp_tool_call_response
        2. save the updated response_cost to the model_call_details
        """
        if response is None:
            return None
        self.model_call_details["response_cost"] = response.hidden_params.response_cost
        return response.mcp_tool_call_response

    def get_response_ms(self) -> float:
        now: Final = datetime.datetime.now()
        start_seconds: Final = _timestamp_seconds(self._model_call_details_view.get("start_time", now))
        end_seconds: Final = _timestamp_seconds(self._model_call_details_view.get("end_time", now))
        if start_seconds is None or end_seconds is None:
            return 0.0
        return (end_seconds - start_seconds) * 1000

    def set_cost_breakdown(
        self,
        input_cost: float | None,
        output_cost: float | None,
        total_cost: float,
        cost_for_built_in_tools_cost_usd_dollar: float | None,
        additional_costs: Mapping[str, float] | None = None,
        original_cost: float | None = None,
        discount_percent: float | None = None,
        discount_amount: float | None = None,
        margin_percent: float | None = None,
        margin_fixed_amount: float | None = None,
        margin_total_amount: float | None = None,
        cache_read_cost: float | None = None,
        cache_creation_cost: float | None = None,
        reasoning_cost: float | None = None,
        service_tier: str | None = None,
        data_residency: str | None = None,
        vertex_location: str | None = None,
        billed_token_rates: "BilledTokenRates | None" = None,
    ) -> None:
        """
        Helper method to store cost breakdown in the logging object.

        Args:
            input_cost: Cost of input/prompt tokens
            output_cost: Cost of output/completion tokens
            cost_for_built_in_tools_cost_usd_dollar: Cost of built-in tools
            total_cost: Total cost of request
            additional_costs: Free-form additional costs dict (e.g., {"azure_model_router_flat_cost": 0.00014})
            original_cost: Cost before discount
            discount_percent: Discount percentage (0.05 = 5%)
            discount_amount: Discount amount in USD
            margin_percent: Margin percentage applied (0.10 = 10%)
            margin_fixed_amount: Fixed margin amount in USD
            margin_total_amount: Total margin added in USD
            service_tier: Tier the costs above were priced on, already resolved
            data_residency: Region uplift the costs above were priced on, already resolved
            vertex_location: Vertex AI location the costs above were priced on, already resolved
            billed_token_rates: Per-token rates the costs above were billed at, already resolved
        """

        self.billed_token_rates = billed_token_rates
        self.cost_breakdown = CostBreakdown(
            total_cost=total_cost,
            service_tier=service_tier,
            data_residency=data_residency,
            vertex_location=vertex_location,
        )
        if input_cost is not None:
            self.cost_breakdown["input_cost"] = input_cost
        if output_cost is not None:
            self.cost_breakdown["output_cost"] = output_cost
        if cost_for_built_in_tools_cost_usd_dollar is not None:
            self.cost_breakdown["tool_usage_cost"] = cost_for_built_in_tools_cost_usd_dollar
        if cache_read_cost is not None and cache_read_cost > 0:
            self.cost_breakdown["cache_read_cost"] = cache_read_cost
        if cache_creation_cost is not None and cache_creation_cost > 0:
            self.cost_breakdown["cache_creation_cost"] = cache_creation_cost
        if reasoning_cost is not None and reasoning_cost > 0:
            self.cost_breakdown["reasoning_cost"] = reasoning_cost

        # Store additional costs if provided (free-form dict for extensibility)
        if additional_costs and isinstance(additional_costs, dict) and len(additional_costs) > 0:
            self.cost_breakdown["additional_costs"] = additional_costs

        # Store discount information if provided
        if original_cost is not None:
            self.cost_breakdown["original_cost"] = original_cost
        if discount_percent is not None:
            self.cost_breakdown["discount_percent"] = discount_percent
        if discount_amount is not None:
            self.cost_breakdown["discount_amount"] = discount_amount

        # Store margin information if provided
        if margin_percent is not None:
            self.cost_breakdown["margin_percent"] = margin_percent
        if margin_fixed_amount is not None:
            self.cost_breakdown["margin_fixed_amount"] = margin_fixed_amount
        if margin_total_amount is not None:
            self.cost_breakdown["margin_total_amount"] = margin_total_amount

    def record_route_cost(self, cost: float) -> None:
        """The cost the Rust route priced the call at, which every later pricing of this call reads instead."""
        self._route_prices = True
        self._route_priced_cost = cost
        self.model_call_details["response_cost"] = cost

    def record_route_metering(self) -> None:
        """The Rust route prices this stream once its usage is final and injects the cost of each event it prices."""
        self._route_prices = True

    @property
    def route_priced_cost(self) -> float | None:
        return self._route_priced_cost

    @property
    def route_prices_call(self) -> bool:
        return self._route_prices

    def _only_additional_response_cost(self) -> float:
        self.cost_breakdown = None
        additional_cost: Final[object] = self.model_call_details.get("additional_response_cost")
        return additional_cost if isinstance(additional_cost, (int, float)) and additional_cost > 0 else 0.0

    def response_cost_calculator(
        self,
        result: object,
        cache_hit: bool | None = None,
        litellm_model_name: str | None = None,
        router_model_id: str | None = None,
        ignore_stamped_cost: bool = False,
    ) -> float | None:
        """
        Calculate response cost using result + logging object variables.

        used for consistent cost calculation across response headers + logging integrations.
        """

        self.model_call_details.pop("response_cost_failure_debug_information", None)

        resolved_cache_hit: Final = self.model_call_details.get("cache_hit", False) if cache_hit is None else cache_hit

        if resolved_cache_hit is True:
            return 0.0

        subscription_usage: Final = claude_subscription_usage(self.model_call_details, result)
        if claude_subscription_covers_cost(subscription_usage) and not self.custom_pricing_for(result):
            return self._only_additional_response_cost()

        if isinstance(result, (OpenAIStream, OpenAIAsyncStream)):
            return None

        if is_unbilled_non_inference_call(
            self.call_type, StandardLoggingPayloadSetup.merge_litellm_metadata(self.litellm_params), result
        ):
            return 0.0

        if call_is_covered_by_ptu(self, result):
            return self._only_additional_response_cost()

        transformed_result: Final = self._generate_content_result_as_model_response(result)
        response_result: Final[object] = (
            transformed_result if transformed_result is not None else self.billable_result(result)
        )

        priced_result: Final = (
            response_result.response
            if isinstance(response_result, (ResponseCompletedEvent, ResponseIncompleteEvent, ResponseFailedEvent))
            else response_result
        )

        if self.a2a_agent_cost_per_query is not None:
            return self._a2a_agent_response_cost(self.a2a_agent_cost_per_query)

        result_hidden_params: Final = getattr(priced_result, HIDDEN_PARAMS_ATTR, None) or MappingProxyType({})
        if isinstance(priced_result, (BaseModel, HttpxBinaryResponseContent, litellm.CustomStreamWrapper)) and hasattr(
            priced_result, "_hidden_params"
        ):
            hidden_params: Final = result_hidden_params
            if (
                not ignore_stamped_cost
                and "response_cost" in hidden_params
                and hidden_params["response_cost"] is not None
            ):  # use cost if already calculated
                self._record_zero_cost_diagnostic(
                    priced_result,
                    hidden_params["response_cost"],
                    litellm_model_name=litellm_model_name,
                    router_model_id=router_model_id or hidden_params.get("model_id"),
                )
                return self._recorded_response_cost(hidden_params["response_cost"])
            elif router_model_id is None and "model_id" in hidden_params:  # use model_id if not already set
                router_model_id = hidden_params["model_id"]

        if isinstance(priced_result, LiteLLMBatch) and not self._batch_is_priced_by_this_call(priced_result):
            return 0.0

        # Fallback: extract router_model_id from litellm_params when not available
        # from the result object. ResponsesAPIResponse objects (used by /v1/responses
        # streaming) don't carry _hidden_params["model_id"] like ModelResponse does.
        if router_model_id is None:
            router_model_id = self.get_router_model_id()

        ## RESPONSE COST ##
        custom_pricing: Final = self.custom_pricing_for(priced_result)

        prompt: Final = self._prompt_for_cost_calculation()

        model_value: Final = litellm_model_name or self.model
        cost_cache_hit_value: Final = (
            self.model_call_details.get("cache_hit", False) if resolved_cache_hit is None else resolved_cache_hit
        )
        cost_cache_hit: Final[bool | None] = cast(  # cast-ok: callback metadata is caller-provided
            bool | None, cost_cache_hit_value
        )
        provider_value: Final = self.model_call_details.get("custom_llm_provider", None)
        cost_custom_llm_provider: Final[str | None] = cast(  # cast-ok: callback metadata is caller-provided
            str | None, provider_value
        )
        base_model: Final = get_base_model_from_metadata(model_call_details=self.model_call_details)

        try:
            response_cost_calculator_kwargs: Final = {
                "response_object": priced_result,
                "model": model_value,
                "cache_hit": cost_cache_hit,
                "custom_llm_provider": cost_custom_llm_provider,
                "base_model": base_model,
                "call_type": self.call_type,
                "optional_params": self.optional_params,
                "custom_pricing": custom_pricing,
                "custom_cost_per_token": self.custom_cost_per_token if custom_pricing else None,
                "custom_cost_per_second": self.custom_cost_per_second if custom_pricing else None,
                "requested_model_info_override": self.custom_model_info if custom_pricing else None,
                "prompt": prompt,
                "standard_built_in_tools_params": self.standard_built_in_tools_params,
                "router_model_id": router_model_id,
                "pricing_provider": self.get_router_pricing_provider(),
                "litellm_logging_obj": self,
                "data_residency": (
                    self._litellm_params_view.get("data_residency")
                    if hasattr(self, "litellm_params") and self.litellm_params
                    else None
                ),
                "vertex_location": resolve_vertex_location_for_cost(
                    custom_llm_provider=cost_custom_llm_provider,
                    litellm_params=(self.litellm_params if hasattr(self, "litellm_params") else None),
                    optional_params=self.optional_params,
                    model=model_value,
                ),
                "region_name": self.region_for_cost(cost_custom_llm_provider, model_value),
            }
        except Exception as e:  # error creating kwargs for cost calculation
            debug_info = StandardLoggingModelCostFailureDebugInformation(
                error_str=str(e),
                traceback_str=_get_traceback_str_for_error(str(e)),
            )
            verbose_logger.debug("response_cost_failure_debug_information: %s", debug_info)
            self.model_call_details["response_cost_failure_debug_information"] = debug_info
            return None

        try:
            reported_cost: Final = self._provider_reported_cost
            route_cost: Final = self._route_priced_cost
            response_cost: Final = (
                route_cost
                if route_cost is not None
                else reported_cost
                if isinstance(reported_cost, float)
                and math.isfinite(reported_cost)
                and reported_cost >= 0
                and not provider_stated_cost_is_overridden(
                    custom_pricing=custom_pricing,
                    custom_cost_per_token=self.custom_cost_per_token if custom_pricing else None,
                    custom_cost_per_second=self.custom_cost_per_second if custom_pricing else None,
                    requested_model_info_override=self.custom_model_info
                    if custom_pricing and self.per_call_pricing_beats_provider_total
                    else None,
                    request_set_prices=self.prices_set_by_request,
                    router_model_id=router_model_id if isinstance(router_model_id, str) else None,
                    call_type=str(self.call_type),
                )
                and base_model is None
                else litellm.response_cost_calculator(**response_cost_calculator_kwargs)
            )

            verbose_logger.debug("response_cost: %s", response_cost)
            additional_response_cost: Final[object] = self.model_call_details.get("additional_response_cost")
            total_response_cost: Final = (
                (response_cost or 0.0) + additional_response_cost
                if isinstance(additional_response_cost, (int, float)) and additional_response_cost > 0
                else response_cost
            )
            self._record_zero_cost_diagnostic(
                priced_result,
                total_response_cost,
                litellm_model_name=litellm_model_name,
                router_model_id=router_model_id,
            )
            return self._recorded_response_cost(total_response_cost)
        except Exception as e:  # error calculating cost
            debug_info = StandardLoggingModelCostFailureDebugInformation(
                error_str=str(e),
                traceback_str=_get_traceback_str_for_error(str(e)),
                model=model_value,
                cache_hit=cost_cache_hit,
                custom_llm_provider=cost_custom_llm_provider,
                base_model=base_model,
                call_type=self.call_type,
                custom_pricing=custom_pricing,
            )
            verbose_logger.debug("response_cost_failure_debug_information: %s", debug_info)
            self.model_call_details["response_cost_failure_debug_information"] = debug_info
            self._record_zero_cost_diagnostic(
                priced_result,
                None,
                calculation_failed=True,
                litellm_model_name=litellm_model_name,
                router_model_id=router_model_id,
            )

        return None

    _response_cost_calculator = response_cost_calculator

    def _a2a_agent_response_cost(self, cost_per_query: object) -> float | None:
        provider: Final[object] = self.model_call_details.get("custom_llm_provider")
        try:
            billed_cost: Final = billed_flat_cost(
                base_cost=_AGENT_PRICE.validate_python(cost_per_query),
                custom_llm_provider=provider if isinstance(provider, str) else None,
                model=self.model,
                litellm_logging_obj=self,
            )
        except Exception as e:  # noqa: BLE001  # any pricing error leaves the cost unset instead of failing logging
            self.model_call_details["response_cost_failure_debug_information"] = (
                StandardLoggingModelCostFailureDebugInformation(
                    error_str=str(e),
                    traceback_str=_get_traceback_str_for_error(str(e)),
                    model=self.model,
                )
            )
            return None
        additional_response_cost: Final[object] = self.model_call_details.get("additional_response_cost")
        return self._recorded_response_cost(
            billed_cost + additional_response_cost
            if isinstance(additional_response_cost, (int, float)) and additional_response_cost > 0
            else billed_cost
        )

    def _recorded_response_cost(self, cost: float | None) -> float | None:
        if cost is None or finite_cost(cost) is not None:
            return cost
        verbose_logger.warning(
            "Recording a non-finite response_cost as 0 for litellm_call_id=%s", single_log_line(self.litellm_call_id)
        )
        self.cost_breakdown = None
        return 0.0

    def uncached_price(self, result: object) -> UncachedPrice:
        return self._price_without_recording(result, cache_hit=False, ignore_stamped_cost=True)

    def _price_without_recording(
        self, result: object, *, cache_hit: bool | None, ignore_stamped_cost: bool
    ) -> UncachedPrice:
        with self.pricing_left_unrecorded():
            cost: Final = self.response_cost_calculator(
                result=result, cache_hit=cache_hit, ignore_stamped_cost=ignore_stamped_cost
            )
            return UncachedPrice(cost=cost, cost_breakdown=self.cost_breakdown)

    @contextmanager
    def pricing_left_unrecorded(self) -> Generator[None]:
        previous_cost_breakdown: Final = self.cost_breakdown
        previous_billed_token_rates: Final = self.billed_token_rates
        debug_key: Final = "response_cost_failure_debug_information"
        previous_failure_debug_info: Final = self.model_call_details.get(debug_key)
        try:
            yield
        finally:
            self.cost_breakdown = previous_cost_breakdown
            self.billed_token_rates = previous_billed_token_rates
            if previous_failure_debug_info is None:
                self.model_call_details.pop(debug_key, None)
            else:
                self.model_call_details[debug_key] = previous_failure_debug_info

    def _record_zero_cost_diagnostic(
        self,
        result: object,
        response_cost: object,
        *,
        calculation_failed: bool = False,
        litellm_model_name: str | None = None,
        router_model_id: str | None = None,
    ) -> None:
        if response_cost is None and not calculation_failed:
            return
        if self.model_call_details.get("cache_hit") is True or _served_from_cache_at_no_charge(result):
            self.model_call_details["zero_cost_diagnostic"] = None
            return
        try:
            finding: Final = self._zero_cost_finding(
                result,
                response_cost,
                calculation_failed=calculation_failed,
                litellm_model_name=litellm_model_name,
                router_model_id=router_model_id,
            )
        except Exception as e:  # noqa: BLE001  # the pricing helpers raise plain Exception and a diagnostic must never break cost tracking
            verbose_logger.debug("zero_cost_diagnostic skipped: %s", e)
            return
        self.model_call_details["zero_cost_diagnostic"] = finding[0] if finding is not None else None
        if finding is None or self.zero_cost_warned:
            return
        self.zero_cost_warned = True
        verbose_logger.warning(finding[1])

    def _zero_cost_finding(
        self,
        result: object,
        response_cost: object,
        *,
        calculation_failed: bool,
        litellm_model_name: str | None,
        router_model_id: str | None,
    ) -> tuple[StandardLoggingZeroCostDiagnostic, str] | None:
        metadata: Final = StandardLoggingPayloadSetup.merge_litellm_metadata(self.litellm_params)
        if response_cost or is_unbilled_non_inference_call(self.call_type, metadata, result):
            return None
        if claude_subscription_covers_cost(claude_subscription_usage(self.model_call_details, result)):
            return None
        usage: Final = get_usage_object(completion_response=result)
        if usage is None:
            return None
        model: Final = litellm_model_name or self.model
        custom_llm_provider: Final = self.model_call_details.get("custom_llm_provider")
        pricing: Final = pricing_entry_for_cost_calc(
            model=model,
            completion_response=result,
            custom_llm_provider=self.get_router_pricing_provider() or custom_llm_provider,
            custom_pricing=self.custom_pricing_for(result),
            base_model=get_base_model_from_metadata(model_call_details=self.model_call_details),
            router_model_id=router_model_id or self.get_router_model_id(),
            region_name=self.region_for_cost(custom_llm_provider, model),
            litellm_logging_obj=self,
        )
        diagnostic: Final = (
            None
            if pricing is None
            else diagnose_zero_cost(
                usage=usage, pricing_model=pricing[0], pricing_entry=pricing[1], calculation_failed=calculation_failed
            )
        ) or diagnose_unpriced_bedrock_arn(
            usage,
            self._per_call_pricing(self.custom_pricing_for(result)) or ({} if pricing is None else pricing[1]),
            self._unpriced_bedrock_arn(model),
        )
        if diagnostic is None:
            return None
        model_group: Final = metadata.get("model_group")
        return diagnostic, zero_cost_warning(
            diagnostic,
            model_group=model_group if isinstance(model_group, str) else None,
            model=model,
            custom_llm_provider=custom_llm_provider,
            usage=usage,
        )

    def _unpriced_bedrock_arn(self, model: str) -> str | None:
        optional_params: Final = object_mapping(getattr(self, "optional_params", None)) or {}
        arn_source: Final = next(
            (
                candidate
                for candidate in (model, optional_params.get("model_id"))
                if isinstance(candidate, str) and bedrock_arn_without_rates(candidate)
            ),
            None,
        )
        return None if arn_source is None else strip_to_bedrock_arn(arn_source)

    def is_usage_explicitly_free(self, result: object) -> bool:
        if call_is_covered_by_ptu(self, result):
            return True
        return self._usage_matches_pricing(result, is_explicitly_free_usage, self.model)

    def prices_zero_token_usage(self, result: object) -> bool:
        model: Final = self.routed_deployment_model() or self.model
        return self._usage_matches_pricing(result, is_priced_zero_token_usage, model)

    def _usage_matches_pricing(
        self, result: object, matches: Callable[[Usage, Mapping[str, object]], bool], model: str | None
    ) -> bool:
        usage: Final = get_usage_object(completion_response=result)
        if usage is None or self.model_call_details.get("response_cost_failure_debug_information") is not None:
            return False
        custom_pricing: Final = self.custom_pricing_for(result)
        per_call_pricing: Final = self._per_call_pricing(custom_pricing)
        if per_call_pricing is not None:
            return matches(usage, per_call_pricing)
        custom_llm_provider: Final = self.model_call_details.get("custom_llm_provider")
        pricing: Final = pricing_entry_for_cost_calc(
            model=model,
            completion_response=result,
            custom_llm_provider=self.get_router_pricing_provider() or custom_llm_provider,
            custom_pricing=custom_pricing,
            base_model=get_base_model_from_metadata(model_call_details=self.model_call_details),
            router_model_id=self.get_router_model_id(),
            region_name=self.region_for_cost(custom_llm_provider, model),
            litellm_logging_obj=self,
        )
        if pricing is None:
            return False
        return matches(usage, pricing[1])

    def spilled_over_ptu_for(self, result: object) -> bool:
        return is_spilled_over_ptu_request(
            model_info=deployment_model_info(getattr(self, "litellm_params", None)),
            response_headers=self.model_call_details.get("response_headers"),
            additional_headers=additional_headers_of(result),
        )

    def set_per_call_pricing(
        self,
        custom_model_info: ModelInfo | None,
        prices_set_by_request: bool,
        *,
        beats_provider_total: bool = True,
    ) -> None:
        """Price this call from its own full price entry instead of ``litellm.model_cost``. A route that applies request
        prices also says whether the request sent any, since that price beats the provider's total. An entry that only
        carries a request's uplift or vector size is passed with ``beats_provider_total`` off."""
        self.custom_model_info = custom_model_info
        self.prices_set_by_request = prices_set_by_request
        self.per_call_pricing_beats_provider_total = beats_provider_total

    def set_price_region(self, region: str | None) -> None:
        self.price_region = region

    def region_for_cost(self, custom_llm_provider: str | None, model: str | None) -> str | None:
        mantle_region: Final = resolve_mantle_region_for_cost(
            custom_llm_provider=custom_llm_provider,
            litellm_params=self.model_call_details.get("litellm_params"),
            model=model,
        )
        return mantle_region or (self.price_region if custom_llm_provider == "bedrock" else None)

    def _per_call_pricing(self, custom_pricing: bool) -> Mapping[str, object] | None:
        if not custom_pricing:
            return None
        return self.custom_model_info if self.custom_model_info is not None else self.custom_cost_per_token

    def custom_pricing_for(self, result: object) -> bool:
        if self.spilled_over_ptu_for(result):
            return False
        return use_custom_pricing_for_model(litellm_params=getattr(self, "litellm_params", None))

    def _prompt_for_cost_calculation(self) -> str:
        """
        The raw input string is only priced directly for text-to-speech, which bills per character.
        Every other call type gets its billable units from the response usage object, and call types
        that carry no usage at all (file content retrieval, and anything else `function_setup` cannot
        build messages for) only have the ``"default-message-value"`` placeholder here, so passing the
        input along would token-price that placeholder.
        """
        if self.call_type not in (CallTypes.speech.value, CallTypes.aspeech.value):
            return ""
        _input = self.model_call_details.get("input", None)
        return _input if isinstance(_input, str) else ""

    def _generate_content_result_as_model_response(self, result: object) -> ModelResponse | None:
        """
        Native Google :generateContent bodies report token usage under
        ``usageMetadata``, which the cost calculator does not read, so a raw body
        always costs 0. The async success path already transforms it into a
        ``ModelResponse`` before costing; do the same transformation here so the
        synchronously-built ``x-litellm-response-cost`` header carries the real
        cost. Returns ``None`` (leaving the original result untouched) for other
        call types, for already-transformed ``ModelResponse`` results, and on any
        transformation failure.
        """
        if self.call_type not in (
            CallTypes.generate_content.value,
            CallTypes.agenerate_content.value,
        ):
            return None
        if isinstance(result, ModelResponse) or not isinstance(result, (BaseModel, dict)):
            return None
        try:
            completion_response = result.model_dump(by_alias=True) if isinstance(result, BaseModel) else dict(result)
            return self._generate_content_model_response(completion_response)
        except Exception as e:  # noqa: BLE001 - cost normalization must never break the response path
            verbose_logger.debug("generate_content response cost normalization failed: %s", e)
            return None

    @staticmethod
    def is_sync_litellm_request(litellm_params: _ParamsLookup) -> bool:
        """True for sync SDK entrypoints (``completion``), false for async (``acompletion``, etc.)."""
        return (
            litellm_params.get(CallTypes.acompletion.value, False) is not True
            and litellm_params.get(CallTypes.aresponses.value, False) is not True
            and litellm_params.get(CallTypes.aembedding.value, False) is not True
            and litellm_params.get(CallTypes.aimage_generation.value, False) is not True
            and litellm_params.get(CallTypes.atranscription.value, False) is not True
            and litellm_params.get(CallTypes.allm_passthrough_route.value, False) is not True
            and litellm_params.get(CallTypes.aanthropic_messages.value, False) is not True
            and litellm_params.get(CallTypes.agenerate_content.value, False) is not True
            and litellm_params.get(CallTypes.agenerate_content_stream.value, False) is not True
            and litellm_params.get(CallTypes.arealtime.value, False) is not True
            and litellm_params.get(CallTypes.aresponses_websocket.value, False) is not True
        )

    _is_sync_litellm_request = is_sync_litellm_request

    def _is_assembled_stream_success(self, result: object = None) -> bool:
        """Final assembled stream export (not a per-chunk success call).

        Per-chunk callers pass a ``ModelResponseStream`` (or ``None``); the
        final assembled response is any other non-``None`` value (typically a
        ``ModelResponse``). Treating a chunk as the assembled response would
        prematurely set the ``has_dispatched_final_stream_success`` dedup
        guard and silently suppress the real final stream log.
        """
        if self.stream is not True:
            return False
        if result is not None and not isinstance(result, ModelResponseStream):
            return True
        return (
            "async_complete_streaming_response" in self.model_call_details
            or self.model_call_details.get("complete_streaming_response") is not None
        )

    async def dispatch_success_handlers(
        self,
        result: object = None,
        start_time=None,
        end_time=None,
        cache_hit=None,
        prefer_async_handlers: bool = False,
        **kwargs,
    ) -> None:
        """Route success logging to async and/or sync handlers for this request.

        ``prefer_async_handlers`` only bypasses the sync-SDK-only shortcut (e.g.
        ``async for`` on a stream from ``completion()``). Legacy string callbacks
        still run via ``executor.submit(success_handler)`` when configured.
        """
        from litellm.litellm_core_utils.thread_pool_executor import executor

        if self._is_assembled_stream_success(TypeAdapter(object).validate_python(result)):
            if self.model_call_details.get("has_dispatched_final_stream_success"):
                return
            self.model_call_details["has_dispatched_final_stream_success"] = True

        litellm_params: Final = self.model_call_details.get("litellm_params", {}) or {}
        sync_sdk: Final = self.is_sync_litellm_request(litellm_params)
        passthrough: Final = self.call_type == CallTypes.pass_through.value
        if sync_sdk and not prefer_async_handlers and not passthrough:
            self.success_handler(
                result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
                ends_stream=True,
                **kwargs,
            )
            return

        await self.async_success_handler(
            result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=cache_hit,
            **kwargs,
        )

        if not self.stream or not self._should_run_sync_callbacks_for_async_calls():
            return

        executor.submit(
            self.success_handler,
            result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=cache_hit,
            for_async_request=True,
            ends_stream=True,
            **kwargs,
        )

    def _response_price_is_known(self, result: object, cost: float, payload: StandardLoggingPayload) -> bool:
        if (
            cost != 0
            or self._provider_reported_cost == 0
            or get_response_cost_from_hidden_params(get_hidden_params_dict(result)) == 0
        ):
            return True
        if self.model_call_details.get("cache_hit") is True or _served_from_cache_at_no_charge(result):
            return True
        if is_unbilled_non_inference_call(
            payload["call_type"], StandardLoggingPayloadSetup.merge_litellm_metadata(self._litellm_params_view), result
        ):
            return True
        if (
            self.custom_cost_per_token is not None
            or self.custom_cost_per_second is not None
            or self.custom_pricing_for(result)
        ):
            return True
        passthrough: Final = _LITELLM_PARAMS.validate_python(
            self._model_call_details_view.get("passthrough_logging_payload") or {}
        )
        if passthrough.get("cost_per_request") is not None:
            return True
        model_info: Final = payload["model_map_information"]["model_map_value"]
        if model_info is None:
            return False
        prices: Final = declared_cost_map_pricing(model_info["key"], model_info["key"], payload["custom_llm_provider"])
        return any(value is not None and ("cost" in key or "pricing" in key) for key, value in prices.items())

    def prepare_response_cost(self, response: object, now: datetime.datetime) -> PreparedCost | None:
        if self.prepared_cost is not None:
            return self.prepared_cost
        if self.success_logged_by_inner_completion:
            return None
        recorded_cache_hit: Final[object] = self.model_call_details.get("cache_hit")
        deferred: Final = self.deferred_success_result
        observed_response: Final = _LITELLM_PARAMS.validate_python(
            _response_obj_for_usage(deferred[0] if deferred else response)
        )
        self.model_call_details["_accounting_usage_observed"] = (
            UsageObservation.KNOWN
            if (
                self.model_call_details.get("combined_usage_object")
                or StandardLoggingPayloadSetup.get_usage_as_dict(observed_response)
            )
            else UsageObservation.UNKNOWN
        )
        prepared: Final = self.prepare_success_logging(
            result=deferred[0] if deferred is not None else response,
            start_time=deferred[1] if deferred is not None else self.start_time,
            end_time=deferred[2] if deferred is not None else now.replace(tzinfo=None),
            cache_hit=recorded_cache_hit if isinstance(recorded_cache_hit, bool) else None,
            standard_logging_object=None,
            build_logging_payload=True,
            publish_logging_payload=False,
        )
        payload: Final = prepared[3]
        raw_cost: Final[object] = self.model_call_details.get("response_cost")
        if payload is None or not isinstance(raw_cost, (int, float)):
            return None
        recorded_usage: Final[object] = self.model_call_details.get("combined_usage_object")
        response_usage: Final[object] = getattr(prepared[2], "usage", None)
        normalized_usage: Final = (
            recorded_usage
            if isinstance(recorded_usage, Usage)
            else response_usage
            if isinstance(response_usage, Usage)
            else _systemone_usage(prepared[2])
        )
        usage: Final = StandardLoggingPayloadSetup.get_usage_from_response_obj(
            _response_obj_for_usage(prepared[2]),
            combined_usage_object=normalized_usage,
        ).model_copy(deep=True)
        self.prepared_cost = PreparedCost(
            raw_cost,
            {
                **payload,
                "response": None,
                "messages": None,
                "model_map_information": copy.deepcopy(payload["model_map_information"]),
                "cost_breakdown": copy.deepcopy(payload["cost_breakdown"]),
            },
            usage,
            price_known=self._response_price_is_known(prepared[2], raw_cost, payload),
            served_service_tier=get_served_service_tier(payload),
        )
        self.record_partial_usage_for_failure(
            usage, raw_cost, observation=self.model_call_details["_accounting_usage_observed"]
        )
        return self.prepared_cost

    def record_finalized_cost(self, finalized: FinalizedCost) -> None:
        self.finalized_cost = finalized
        self.model_call_details["response_cost"] = finalized.amount

    def record_partial_usage_for_failure(
        self, usage: Usage, response_cost: float, *, observation: UsageObservation = UsageObservation.KNOWN
    ) -> None:
        """Stash what an interrupted stream already consumed so the failure log bills it instead of zero."""
        self.model_call_details["combined_usage_object"] = usage
        self.model_call_details["response_cost"] = response_cost

    def record_failure_after_earlier_rounds(
        self, earlier: BilledRoundsSpend, failed_usage: Usage, failed_cost: float
    ) -> None:
        """Bill a failed round on the failure log after the rounds of its request before it were billed on the success
        log.

        The fixed margin is a per-request fee, so it is charged once: the failed round's margin is dropped when the
        earlier rounds already paid one."""
        from litellm.responses.mcp.round_billing import breakdown_less_repeated_fixed_margin

        failed_breakdown: Final = None if self.cost_breakdown is earlier.cost_breakdown else self.cost_breakdown
        repeated_fixed_margin: Final = (
            0.0
            if failed_breakdown is None
            else min(_fixed_margin(earlier.cost_breakdown), _fixed_margin(failed_breakdown), earlier.cost, failed_cost)
        )
        self.model_call_details["combined_usage_object"] = failed_usage
        self.model_call_details["response_cost"] = failed_cost - repeated_fixed_margin
        self.cost_breakdown = breakdown_less_repeated_fixed_margin(failed_breakdown, repeated_fixed_margin)

    def record_billed_rounds_for_failure(self, spend: BilledRoundsSpend, served_tier: str | None = None) -> None:
        """Bill every round of a fully streamed request on the failure log when a post-call hook rejects it."""
        self.record_partial_usage_for_failure(usage_with_service_tier(spend.usage, served_tier), spend.cost)
        self.cost_breakdown = spend.cost_breakdown

    def record_every_round_breakdown(self, cost_breakdown: CostBreakdown | None) -> None:
        self.cost_breakdown = cost_breakdown

    def attempt_scoped_copy(self) -> "Logging":
        """A copy with its own model_call_details, so logging one attempt of a request through it leaves
        the state the request's other attempts share untouched."""
        attempt: Final = copy.copy(self)
        attempt._active_failure_handlers = 0
        attempt.model_call_details = dict(self.model_call_details)
        return attempt

    def isolated_copy(self) -> "Logging":
        """A copy sharing no dict or list with this object, so a failure log built on it while this object's
        success log still runs leaves everything that log reads untouched."""
        isolated: Final = self.attempt_scoped_copy()
        vars(isolated).update(with_own_nested_containers(vars(isolated), shared=self.span_dedupe_state()))
        isolated._on_failure_payload_built = None
        return isolated

    def span_dedupe_state(self) -> tuple[object, ...]:
        """The markers OTel dedupes a request's spans by, which every copy of this object keeps sharing so a span
        one lifecycle point already emitted is not emitted again from a copy."""
        params: Final = self._model_call_details_view.get("litellm_params")
        metadata: Final = params.get("metadata") if is_str_keyed_dict(params) else None
        if not is_str_keyed_dict(metadata):
            return ()
        state: Final = (
            metadata.setdefault("_otel_internal", {}) if self._emits_otel_spans() else metadata.get("_otel_internal")
        )
        return (state,) if is_str_keyed_dict(state) else ()

    def _emits_otel_spans(self) -> bool:
        from litellm.integrations.opentelemetry import OpenTelemetry

        dynamic_callbacks: Final = (
            *(self.dynamic_success_callbacks or ()),
            *(self.dynamic_async_success_callbacks or ()),
            *(self.dynamic_failure_callbacks or ()),
            *(self.dynamic_async_failure_callbacks or ()),
        )
        return litellm.logging_callback_manager.callback_is_active(OpenTelemetry) or any(
            isinstance(callback, OpenTelemetry) for callback in dynamic_callbacks
        )

    def failure_callbacks_blocked_for_attempt(self) -> bool:
        current_marker: Final = self._model_call_details_view.get("current_attempt_api_call_start_time")
        logged_marker: Final = self._model_call_details_view.get("async_failure_logged_attempt")
        return self._model_call_details_view.get("has_logged_async_failure", False) is True and not same_attempt_marker(
            current_marker, logged_marker
        )

    async def _log_failed_attempt(
        self,
        exception: Exception,
        traceback_exception: str,
        start_time: datetime.datetime | None,
        end_time: datetime.datetime | None,
    ) -> None:
        marker: Final = self._model_call_details_view.get("current_attempt_api_call_start_time")
        if not self.failure_callbacks_blocked_for_attempt() or same_attempt_marker(
            marker, self._telemetry_failure_logged_attempt
        ):
            return
        self._telemetry_failure_logged_attempt = marker
        callbacks: Final = tuple(
            callback
            for callback in self._async_failure_callbacks()
            if isinstance(callback, CustomLogger) and callback.logs_failed_attempt(exception)
        )
        if not callbacks:
            return
        if any(not callback.logs_every_failed_attempt for callback in callbacks):
            self._stash_failure_logged = True
        attempt: Final = self.attempt_scoped_copy()
        attempt.model_call_details.pop("standard_logging_object", None)
        attempt.model_call_details.pop(FAILED_PROMPT_TOKEN_ESTIMATE_KEY, None)
        params: Final = _failure_callback_mapping(self._model_call_details_view.get("litellm_params"))
        metadata: Final = _failure_callback_mapping(params.get("metadata"))
        internal: Final = _failure_callback_mapping(metadata.get("_otel_internal"))
        spans_logged: Final[object] = internal.get("spans_logged") or {}
        attempt.model_call_details["litellm_params"] = {
            **params,
            "metadata": {
                **metadata,
                "_otel_internal": {**internal, "spans_logged": copy.copy(spans_logged)},
            },
        }
        attempt.litellm_params = attempt.model_call_details["litellm_params"]
        attempt_start_time: Final = (
            marker if start_time is None and isinstance(marker, datetime.datetime) else start_time
        )
        with attempt._failure_logging_context():
            attempt_start, attempt_end = attempt._failure_handler_helper_fn(
                exception, traceback_exception, attempt_start_time, end_time, estimate_prompt_tokens=False
            )
            if attempt._should_estimate_failed_prompt():
                attempt.model_call_details[
                    FAILED_PROMPT_TOKEN_ESTIMATE_KEY
                ] = await attempt._offloaded_prompt_token_estimate()
            for callback in callbacks:
                try:
                    if not attempt.should_run_callback(callback, params, "async_failure_handler"):
                        continue
                    await callback.async_log_failed_attempt(
                        kwargs=attempt.model_call_details,
                        start_time=attempt_start,
                        end_time=attempt_end,
                    )
                except Exception:  # noqa: BLE001  # Third-party callbacks must not fail the request
                    verbose_logger.exception("LiteLLM.LoggingError: failed attempt callback %s", callback)
                    attempt._handle_callback_failure(callback=callback)

    def guardrail_scoped_copy(self) -> "Logging":
        request_params: Final = _LITELLM_PARAMS.validate_python(
            self.litellm_params or {}  # pyright: ignore[reportUnknownMemberType]  # Logging.litellm_params is untyped
        )
        litellm_params: Final = {
            **request_params,
            **{
                key: _without_guardrail_information(_METADATA_MAPPING.validate_python(value))
                for key, value in request_params.items()
                if key in _PER_CALL_LITELLM_PARAM_DICTS and isinstance(value, dict)
            },
        }
        scoped: Final = copy.copy(self)
        scoped._active_failure_handlers = 0
        scoped.litellm_params = litellm_params
        scoped.model_call_details = {**self.model_call_details, "litellm_params": litellm_params}
        return scoped

    def dispatch_attempt_failure_handlers(
        self, exception: Exception, traceback_exception: str
    ) -> Coroutine[None, None, None]:
        shared_payload: Final = self.model_call_details.get("standard_logging_object")
        attempt_marker: Final = self.model_call_details.get("current_attempt_api_call_start_time")
        attempt: Final = self.attempt_scoped_copy()

        def publish() -> None:
            attempt_payload: Final = attempt.model_call_details.get("standard_logging_object")
            current_marker: Final = self.model_call_details.get("current_attempt_api_call_start_time")
            if (
                attempt_payload is not None
                and self.model_call_details.get("standard_logging_object") is shared_payload
                and same_attempt_marker(current_marker, attempt_marker)
            ):
                self.model_call_details["standard_logging_object"] = attempt_payload

        attempt._on_failure_payload_built = publish

        async def dispatch() -> None:
            await attempt.dispatch_failure_handlers(exception, traceback_exception, prefer_async_handlers=True)

        return dispatch()

    def carry_failed_attempt_usage(self, *, content_policy_fallback: bool = False) -> None:
        """Move what a failed earlier attempt stashed off the retry sharing this logging object, so the retry logs its
        own usage while the request's failure log still bills every attempt."""
        failure_logged: Final = self._stash_failure_logged
        self._stash_failure_logged = False
        if self._carry_parked_success(content_policy_fallback):
            return
        usage: Final = self._model_call_details_view.get("combined_usage_object")
        response_cost: Final = self._model_call_details_view.get("response_cost")
        billed_by_continuation: Final = self._stash_billed_by_continuation
        owed_on_success: Final = self._stash_owed_on_success
        self._stash_billed_by_continuation = False
        self._stash_owed_on_success = False
        self.model_call_details.pop("_accounting_pricing_snapshot", None)
        self.model_call_details.pop("_accounting_usage_observed", None)
        self.model_call_details.pop("combined_usage_object", None)
        self.model_call_details.pop("response_cost", None)
        if not isinstance(usage, Usage):
            return
        attempt: Final = (usage, float(response_cost) if isinstance(response_cost, (int, float)) else 0.0)
        self.model_call_details["current_attempt_api_call_start_time"] = None
        self.model_call_details["failed_attempts_usage"] = (
            *self.model_call_details.get("failed_attempts_usage", ()),
            attempt,
        )
        if not owed_on_success or billed_by_continuation:
            return
        self._owe_failed_attempt_on_success(attempt)
        if failure_logged:
            self._failure_logged_cost_owed_on_success = self._failure_logged_cost_owed_on_success + attempt[1]

    def _carry_parked_success(self, content_policy_fallback: bool) -> bool:
        """A billed response the router discards after its success log was parked (a safeguard refusal it falls
        back from) is owed by whichever attempt ends the request, instead of being logged in its place."""
        parked: Final = self.deferred_success_result
        if parked is None or not self.unpark_success_log():
            return False
        served: Final = self.served_round(parked[0])
        if content_policy_fallback:
            self.bridged_model_response = None
            self._route_priced_cost = None
            self._owes_discarded_success = True
        if served is None:
            return True
        self.model_call_details["failed_attempts_usage"] = (
            *self.model_call_details.get("failed_attempts_usage", ()),
            served,
        )
        self._owe_failed_attempt_on_success(served)
        return True

    def _owe_failed_attempt_on_success(self, attempt: ServedRound) -> None:
        self._failed_attempts_owed_on_success = (*self._failed_attempts_owed_on_success, attempt)
        self._failed_attempt_deployments_owed_on_success = (
            *self._failed_attempt_deployments_owed_on_success,
            router_model_id(self._model_call_details_view.get("litellm_params")),
        )

    def unpark_success_log(self) -> bool:
        if self.deferred_success_result is None or self.enqueue_deferred_logging is None:
            return False
        self.deferred_success_result = None
        self.enqueue_deferred_logging = None
        self._async_success_scheduled = False
        return True

    def mark_stash_billed_by_continuation(self) -> None:
        self._stash_billed_by_continuation = True

    def record_continued_partial(self, usage: Usage, response_cost: float, response_id: str) -> None:
        """Bill what a cut stream already consumed on this continuation's success log, under the id the caller saw."""
        self.model_call_details["continued_partial_usage"] = usage
        self.model_call_details["continued_partial_cost"] = response_cost
        self.model_call_details["continued_response_id"] = response_id

    def _add_continued_partial_spend(self, response: object) -> Usage | None:
        partial_usage: Final = self.model_call_details.get("continued_partial_usage")
        partial_cost: Final = self.model_call_details.get("continued_partial_cost")
        own_usage: Final = (
            _image_usage(response.usage) if isinstance(response, ImageResponse) else getattr(response, "usage", None)
        )
        own_cost: Final = self.model_call_details.get("response_cost")
        if not (isinstance(partial_usage, Usage) and isinstance(partial_cost, float) and isinstance(own_usage, Usage)):
            return own_usage if isinstance(own_usage, Usage) else None
        combined_usage: Final = BaseTokenUsageProcessor.combine_usage_objects(usage_objects=[own_usage, partial_usage])
        self.model_call_details["combined_usage_object"] = combined_usage
        if not isinstance(own_cost, (int, float)):
            return combined_usage
        self.model_call_details["response_cost"] = own_cost + partial_cost
        self.model_call_details["failure_logged_cost_billed_on_success"] = FailureLoggedCost(partial_cost)
        if self.cost_breakdown is not None:
            self.cost_breakdown = self.cost_breakdown | CostBreakdown(
                total_cost=own_cost + partial_cost,
                additional_costs={
                    **self.cost_breakdown.get("additional_costs", {}),
                    "mid_stream_partial_cost": partial_cost,
                },
            )
        return combined_usage

    def _add_failed_attempts_spend(self, own_usage: Usage | None) -> None:
        if own_usage is None:
            return
        failed_attempts: Final = self._failed_attempts_owed_on_success
        if not failed_attempts:
            return
        stored_cost: Final = self.model_call_details.get("response_cost")
        own_cost: Final = stored_cost if isinstance(stored_cost, (int, float)) else 0.0
        failed_attempts_cost: Final = sum(cost for _, cost in failed_attempts)
        self.model_call_details.pop("failed_attempts_usage", None)
        self.failed_attempts_billed_on_success = failed_attempts
        self.model_call_details["failed_attempts_billed_on_success"] = failed_attempts
        self.model_call_details["failed_attempt_deployments_billed_on_success"] = (
            self._failed_attempt_deployments_owed_on_success
        )
        self.model_call_details["combined_usage_object"] = BaseTokenUsageProcessor.combine_usage_objects(
            usage_objects=[own_usage, *(usage for usage, _ in failed_attempts)]
        )
        self.model_call_details["response_cost"] = own_cost + failed_attempts_cost
        continued_partial_logged: Final = self.model_call_details.get("failure_logged_cost_billed_on_success")
        self.model_call_details["failure_logged_cost_billed_on_success"] = FailureLoggedCost(
            self._failure_logged_cost_owed_on_success
            + (continued_partial_logged.cost if isinstance(continued_partial_logged, FailureLoggedCost) else 0.0)
        )
        if self.cost_breakdown is not None:
            self.cost_breakdown = _with_failed_attempts_cost(self.cost_breakdown, own_cost, failed_attempts_cost)

    async def report_detached_stream_failure(self, exc: Exception) -> None:
        """Fires the proxy's detached-stream failure hook, if one is armed, with this logging object.
        While the proxy's client stream holds failures, the first one is kept for it instead."""
        hook: Final = self.on_detached_stream_failure
        if hook is None:
            return
        if self._holding_stream_failure:
            if self._held_stream_failure is None:
                self._held_stream_failure = exc
            return
        await hook(self, exc)

    def hold_stream_failures(self) -> None:
        """Defer detached-stream failure reports until the client stream ends, so a failure the
        client stream reports itself claims the report first."""
        self._holding_stream_failure = True

    def release_held_stream_failure(self) -> Exception | None:
        """Stop holding, and return the failure held meanwhile for the caller to report."""
        self._holding_stream_failure = False
        held: Final = self._held_stream_failure
        self._held_stream_failure = None
        return held

    def claim_stream_failure_report(self) -> bool:
        if self._stream_failure_claimed:
            return False
        self._stream_failure_claimed = True
        return True

    def refuse_stream_success(self) -> None:
        """A post-call hook refused this stream, so its failure log is its only spend row and a success log the
        stream bills later, at teardown, is dropped."""
        self._stream_success_refused = True

    @property
    def stream_success_refused(self) -> bool:
        return self._stream_success_refused

    def refuse_stream_in_band(self, refusal: Exception) -> None:
        """A guardrail ended this stream with an error frame the client reads in the stream itself, so no error
        reaches the proxy, which logs the refusal once the stream ends."""
        self._stream_refused_in_band = refusal

    @property
    def stream_refused_in_band(self) -> Exception | None:
        return self._stream_refused_in_band

    async def mask_refused_stream_failure_log(self) -> None:
        if should_redact_message_logging(self.model_call_details):
            return
        prepared: Final = _LogHookRun(details=self.model_call_details, result=None)
        for callback in self._async_failure_callbacks():
            if isinstance(callback, CustomGuardrail):
                await self._async_logging_hook(prepared, callback)

    def claim_stream_success(self) -> bool:
        """The stream's success log is about to run, so a later refusal keeps it instead of billing a second row.
        Returns False when a post-call hook already refused the stream."""
        if self._stream_success_refused:
            return False
        self._stream_success_claimed = True
        return True

    @property
    def stream_success_claimed(self) -> bool:
        return self._stream_success_claimed

    def bill_failure_on_stream_success(self) -> None:
        """An error raised after the stream parked its success log still delivers that log, whose spend row bills
        the request, so the failure writes no spend row of its own."""
        self._stream_success_bills_the_failure = True

    @property
    def stream_success_bills_the_failure(self) -> bool:
        return self._stream_success_bills_the_failure

    def hand_off_stream_success(self, source: StreamSuccessSource) -> None:
        self._stream_success_source = source

    def track_stream_success_log(self, success_log: "asyncio.Future[object]") -> None:
        self._stream_success_logs = (*self._pending_stream_success_logs(), success_log)

    def _pending_stream_success_logs(self) -> tuple["asyncio.Future[object]", ...]:
        return tuple(success_log for success_log in self._stream_success_logs if not success_log.done())

    @property
    def stream_success_log_in_flight(self) -> bool:
        return bool(self._pending_stream_success_logs())

    async def stream_success_logged(self) -> None:
        """A failure log rewrites the payload an in-flight success log is still delivering, so it waits for that
        log first, and for any log it hands off to, bounded like any logging coroutine."""
        loop: Final = asyncio.get_running_loop()
        deadline: Final = loop.time() + LOGGING_WORKER_MAX_TIME_PER_COROUTINE
        while self.stream_success_log_in_flight and loop.time() < deadline:
            _ = await asyncio.wait(self._pending_stream_success_logs(), timeout=deadline - loop.time())

    def served_round(self, response: object) -> ServedRound | None:
        usage: Final = _billed_usage(response)
        if usage is None:
            return None
        price: Final = self._price_without_recording(response, cache_hit=None, ignore_stamped_cost=False)
        return usage_with_service_tier(usage, served_service_tier(response, None)), price.cost or 0.0

    def with_failed_attempts_owed(self, own_cost: float) -> float:
        return own_cost + sum(cost for _, cost in self._failed_attempts_owed_on_success)

    @property
    def failed_attempts_owed_on_success(self) -> tuple[ServedRound, ...]:
        return self._failed_attempts_owed_on_success

    def round_recorded_for_failure(self) -> ServedRound | None:
        usage: Final = self._model_call_details_view.get("combined_usage_object")
        response_cost: Final = self._model_call_details_view.get("response_cost")
        if not isinstance(usage, Usage):
            return None
        return usage, float(response_cost) if isinstance(response_cost, (int, float)) else 0.0

    def record_served_rounds_for_failure(self, served_rounds: tuple[ServedRound, ...]) -> None:
        if not served_rounds:
            return
        self._stash_owed_on_success = True
        self.record_partial_usage_for_failure(
            served_rounds[0][0]
            if len(served_rounds) == 1
            else usage_with_service_tier(
                BaseTokenUsageProcessor.combine_usage_objects(usage_objects=[usage for usage, _ in served_rounds]),
                served_service_tier(None, served_rounds[-1][0]),
            ),
            sum(cost for _, cost in served_rounds),
        )

    def record_assembled_response_for_failure(self, assembled: ModelResponse, *, bill: float | None = None) -> None:
        """Bill a streamed response on the failure log when a post-call hook rejects it, at bill when litellm already
        priced it, since pricing it again would add the configured margin and discount a second time."""
        usage: Final = getattr(assembled, "usage", None)
        if isinstance(usage, Usage):
            self.record_partial_usage_for_failure(
                usage_with_service_tier(usage, served_service_tier(assembled, None)),
                self._failure_bill(assembled, bill),
            )

    def _failure_bill(self, assembled: ModelResponse, bill: float | None) -> float:
        if self._served_from_cache():
            return 0.0
        return bill if bill is not None else self.response_cost_calculator(result=assembled) or 0.0

    def _served_from_cache(self) -> bool:
        return self.caching_details is not None and self.caching_details.get("cache_hit") is True

    async def dispatch_failure_handlers(
        self,
        exception: Exception,
        traceback_exception: str,
        prefer_async_handlers: bool = False,
    ) -> None:
        """Route failure logging to async and/or sync handlers for this request.

        Mirrors ``dispatch_success_handlers``: the sync ``failure_handler`` never runs
        concurrently with ``async_failure_handler`` on the shared logging object, so the
        two paths cannot mutate it at the same time. ``prefer_async_handlers`` only
        bypasses the sync-SDK-only shortcut (e.g. ``async for`` on a stream from
        ``completion()``); legacy string callbacks still run via
        ``executor.submit(failure_handler)`` when configured, and still get submitted
        when the awaiting task is cancelled (e.g. the event loop shuts down right after
        the request failed).
        """
        litellm_params: Final = self.model_call_details.get("litellm_params", {}) or {}
        sync_sdk: Final = self.is_sync_litellm_request(litellm_params)
        passthrough: Final = self.call_type == CallTypes.pass_through.value
        if sync_sdk and not prefer_async_handlers and not passthrough:
            self.failure_handler(exception, traceback_exception)
            return

        try:
            await self.async_failure_handler(exception, traceback_exception)
        finally:
            if self._should_run_sync_failure_callbacks_for_async_calls():
                executor.submit(self.failure_handler, exception, traceback_exception, for_async_request=True)

    def should_run_logging(
        self,
        event_type: Literal["async_success", "sync_success", "async_failure", "sync_failure"],
        stream: bool = False,
    ) -> bool:
        try:
            if self.model_call_details.get(f"has_logged_{event_type}", False) is True:
                return False

            return True
        except Exception:
            return True

    @property
    def async_success_log_enqueued(self) -> bool:
        """True once the success log task was actually created, not merely claimed, so a later failure raised
        around it (a disconnect cancelling a still-pending guardrail task) must not bill the prompt a second
        time. A claimed log parked in the deferred slot never runs once a 499 interrupts, so it stays False."""
        return self._async_success_enqueued

    def mark_async_success_log_enqueued(
        self, result: object = None, start_time: datetime.datetime | None = None
    ) -> None:
        self._async_success_enqueued = True
        self._async_success_queued = None if start_time is None else (result, start_time)

    @property
    def queued_success_log_row(self) -> SuccessLogRow | None:
        if self._async_success_queued is None:
            return None
        result, start_time = self._async_success_queued
        served_from_the_cache: Final = self.model_call_details.get("cache_hit") is True or served_from_cache(result)
        return SuccessLogRow(
            start_time=start_time,
            request_id=None if served_from_the_cache else _provider_response_id(result) or self.litellm_call_id,
        )

    def claim_async_success_log(self) -> bool:
        """One async success log per request. The innermost @client wrapper always exits first,
        since the outer one is awaiting it, so it claims the log here and the outer wrapper gets
        False and schedules nothing."""
        if self._async_success_scheduled:
            return False
        self._async_success_scheduled = True
        return True

    def claim_sync_success_log(self) -> bool:
        if self.stream:
            return True
        if self._sync_success_scheduled:
            return False
        self._sync_success_scheduled = True
        return True

    def mark_logging_complete(
        self,
        event_type: Literal["async_success", "sync_success", "async_failure", "sync_failure"],
    ) -> None:
        if self.stream is True and event_type in ["async_success", "sync_success"]:
            """
            Ignore check on stream, as there can be multiple chunks
            """
            return
        self.model_call_details[f"has_logged_{event_type}"] = True
        if event_type == "async_failure":
            self.model_call_details["async_failure_logged_attempt"] = self.model_call_details.get(
                "current_attempt_api_call_start_time"
            )
        return

    def should_run_callback(self, callback: object, litellm_params: object, event_hook: str) -> bool:
        if litellm.global_disable_no_log_param:
            return True

        request_params: Final = require_attributes(litellm_params, _ParamsLookup, "get")
        if request_params.get("no-log", False) is True:
            # proxy cost tracking cal backs should run

            if not (
                isinstance(callback, CustomLogger)
                and (callback.runs_on_no_log_requests or "_PROXY_" in callback.__class__.__name__)
            ):
                verbose_logger.debug("no-log request, skipping logging for %s event", event_hook)
                return False

        # Check for dynamically disabled callbacks via headers
        if callback_disabled_dynamically(
            callback=callback,
            litellm_params=litellm_params,
            standard_callback_dynamic_params=self.standard_callback_dynamic_params,
        ):
            verbose_logger.debug(
                "Callback %s disabled via x-litellm-disable-callbacks header for %s event", callback, event_hook
            )
            return False

        return True

    def v2_logging_scope(self) -> RequestScope | None:
        if self.v2_scope is not None or litellm.global_disable_no_log_param:
            return self.v2_scope
        litellm_params: Final[object] = self._model_call_details_view.get("litellm_params", {})
        no_log: Final = require_attributes(litellm_params, _ParamsLookup, "get").get(
            "no-log", False
        ) is True or is_redacted_no_log_call(litellm_params)
        opt_outs: Final = self._v2_caller_opt_outs(litellm_params)
        if not (no_log or opt_outs):
            return None
        return get_dispatcher().open_scope(RequestSelection(caller_opt_outs=opt_outs, no_log=no_log))

    def _v2_caller_opt_outs(self, litellm_params: object) -> frozenset[str]:
        if EnterpriseCallbackControls is None:
            return frozenset()
        try:
            disabled: Final = require_attributes(
                EnterpriseCallbackControls, _DisabledCallbacksLookup, "get_disabled_callbacks"
            ).get_disabled_callbacks(_callback_control_params(litellm_params), self.standard_callback_dynamic_params)
            if not disabled or not EnterpriseCallbackControls._should_allow_dynamic_callback_disabling():  # pyright: ignore[reportPrivateUsage]  # the gate should_run_callback applies
                return frozenset()
        except Exception as e:  # noqa: BLE001  # should_run_callback treats a failed check as not disabled
            verbose_logger.debug("Error checking disabled callbacks header: %s", e)
            return frozenset()
        return frozenset(name for name in disabled if isinstance(name, str))

    def update_completion_start_time(self, completion_start_time: datetime.datetime) -> None:
        self.completion_start_time = completion_start_time
        self.model_call_details["completion_start_time"] = self.completion_start_time

    _update_completion_start_time = update_completion_start_time

    def record_first_streamed_token(self, arrived_at: datetime.datetime) -> None:
        """Stamp when the request's chat stream produced its first token. A later stream of the same request,
        such as the round after a tool call or a fallback that continues a cut stream, leaves it in place."""
        if self._first_streamed_token_recorded:
            return
        self.update_completion_start_time(completion_start_time=arrived_at)
        self._first_streamed_token_recorded = True

    def clear_completion_start_time(self) -> None:
        self.completion_start_time = None
        self.model_call_details["completion_start_time"] = None
        self._first_streamed_token_recorded = False

    def normalize_endpoint_logging_result(self, result: object) -> object:
        call_type: Final[object] = self.call_type
        if call_type == CallTypes.anthropic_messages.value:
            return self._anthropic_messages_logged_response(result=result)
        if call_type in (CallTypes.generate_content.value, CallTypes.agenerate_content.value):
            if isinstance(result, ModelResponse):
                return result
            return self._handle_non_streaming_google_genai_generate_content_response_logging(result=result)
        if call_type in (CallTypes.asend_message.value, CallTypes.send_message.value):
            return self._handle_a2a_response_logging(result=result)
        return result

    def normalize_logging_result(self, result: object) -> object:
        """
        Some endpoints return a different type of result than what is expected by the logging system.
        This function is used to normalize the result to the expected type.
        """
        logging_result = result
        if self.call_type == CallTypes.arealtime.value and isinstance(result, list):
            combined_usage_object: Final = (
                RealtimeAPITokenUsageProcessor.collect_and_combine_usage_from_realtime_stream_results(results=result)
            )
            metered: Final[object] = self.model_call_details.get(REALTIME_METERED_USAGE_KEY)
            captured_usage: Final = (
                combined_usage_object.model_copy(
                    update={
                        "metered_usage": TypeAdapter(dict[str, JsonValue]).validate_python(
                            TypeAdapter(object).dump_python(metered, mode="json")
                        )
                    }
                )
                if metered is not None
                else combined_usage_object
            )
            logging_result = RealtimeAPITokenUsageProcessor.create_logging_realtime_object(
                usage=captured_usage,
                results=result,
            )

        elif self.call_type == CallTypes.aresponses_websocket.value and isinstance(result, list):  # pyright: ignore[reportUnknownMemberType]  # Logging.call_type is untyped
            logging_result = ResponsesWebSocketTokenUsageProcessor.create_logging_object(
                results=result,  # pyright: ignore[reportUnknownArgumentType]  # raw event dicts from the WS stream
                litellm_model_name=self.routed_deployment_model(),
            )

        elif self.relays_llm_passthrough and isinstance(result, Response):
            from litellm.utils import ProviderConfigManager

            passthrough_provider: Final = self._model_call_details_view.get("custom_llm_provider", "")
            if isinstance(passthrough_provider, str):
                provider_config: Final = ProviderConfigManager.get_provider_passthrough_config(
                    provider=passthrough_provider,
                    model=self.model,
                )
                if provider_config is not None:
                    logging_result = provider_config.logging_non_streaming_response(
                        model=self.model,
                        custom_llm_provider=passthrough_provider,
                        httpx_response=result,
                        request_data=self.model_call_details.get("request_data", {}),
                        logging_obj=self,
                        endpoint=self.model_call_details.get("endpoint", ""),
                    )
        return logging_result

    def _surface_response_headers_from_result(self, logging_result: object) -> None:
        existing: Final[object] = self.model_call_details.get("response_headers")
        if existing is not None:
            return
        headers: Final = get_provider_response_headers_from_hidden_params(logging_result)
        if headers is None:
            return
        self.model_call_details["response_headers"] = headers

    def record_native_bedrock_guardrail(self, result: object) -> None:
        """Bill the guardrail trace a Bedrock response carries when the deployment's ``guardrailConfig`` ran it, by
        recording it as guardrail information on this call, the same entry the proxy-side Bedrock guardrail writes.
        A cache hit carries the original response's trace but made no Bedrock call, so it bills nothing."""
        trace: Final = bedrock_guardrail_trace(result)
        if trace is None or served_from_cache(result) or self.model_call_details.get("cache_hit") is True:
            return
        optional_params: Final = object_mapping(getattr(self, "optional_params", None)) or {}
        guardrail_config: Final = object_mapping(optional_params.get("guardrailConfig")) or {}
        identifier: Final = guardrail_config.get("guardrailIdentifier")
        litellm_params_in: Final = object_mapping(getattr(self, "litellm_params", None)) or {}
        region: Final = optional_params.get("aws_region_name") or litellm_params_in.get("aws_region_name")
        entry: Final = native_bedrock_guardrail_information(
            trace,
            aws_region_name=region if isinstance(region, str) else None,
            guardrail_identifier=identifier if isinstance(identifier, str) else None,
        )
        litellm_params: Final[object] = self.model_call_details.get("litellm_params")
        if entry is None or not is_str_keyed_dict(litellm_params):
            return
        metadata: Final[object] = litellm_params.get("metadata")
        bucket: Final = {**metadata} if is_str_keyed_dict(metadata) else {}
        litellm_params["metadata"] = bucket
        with_guardrail_entry(bucket, entry)

    def _merge_hidden_params_from_response_into_metadata(self, logging_result: object) -> None:
        """
        Copy response._hidden_params into litellm_params.metadata['hidden_params'].

        Non-streaming success uses _process_hidden_params_and_response_cost (skipped when
        stream=True). Streaming assembles the full response later; without this merge,
        OTEL/callbacks that read metadata.hidden_params miss cost-related fields.
        """
        if logging_result is None:
            return
        hidden_params: Final = attribute_or_none(logging_result, HIDDEN_PARAMS_ATTR)
        if not hidden_params:
            return
        if self.model_call_details.get("litellm_params") is None:
            return
        metadata_hidden_params: Final = require_attributes(
            require_attributes(hidden_params, _HiddenParamsCopier, "copy").copy(), _HiddenParamsSlot, "get"
        )
        response_cost: Final[object] = self.model_call_details.get("response_cost")
        if metadata_hidden_params.get("response_cost") is None and response_cost is not None:
            metadata_hidden_params["response_cost"] = response_cost

        litellm_params: Final = require_attributes(
            self._model_call_details_view["litellm_params"], _HiddenParamsSlot, "get"
        )
        metadata: Final = litellm_params.get("metadata") or dict[str, object]()
        litellm_params["metadata"] = metadata
        if not has_attributes(metadata, _MetadataSlot, "__setitem__"):
            raise TypeError(f"'{type(metadata).__name__}' object does not support item assignment")
        metadata["hidden_params"] = metadata_hidden_params

    def _process_hidden_params_and_response_cost(
        self,
        logging_result: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
        build_logging_payload: bool = True,
        publish_logging_payload: bool = True,
    ) -> StandardLoggingPayload | None:
        """Resolve hidden params, compute response cost, and emit the standard logging payload."""
        self._surface_response_headers_from_result(logging_result)
        hidden_params: Final = getattr(logging_result, HIDDEN_PARAMS_ATTR, {})
        if hidden_params:
            if self.model_call_details.get("litellm_params") is not None:
                require_attributes(
                    self._model_call_details_view["litellm_params"], _MetadataDefaults, "setdefault"
                ).setdefault("metadata", {})
                if self.model_call_details["litellm_params"]["metadata"] is None:
                    self.model_call_details["litellm_params"]["metadata"] = {}
                self.model_call_details["litellm_params"]["metadata"]["hidden_params"] = getattr(
                    logging_result, "_hidden_params", {}
                )

        if self.finalized_cost is not None:
            self.model_call_details["response_cost"] = self.finalized_cost.amount
        elif self.model_call_details.get("cache_hit") is True:
            self.model_call_details["response_cost"] = 0.0
            self._add_failed_attempts_spend(_billed_usage(logging_result))
        elif "response_cost" in hidden_params:
            hidden_response_cost: Final = subscript(hidden_params, "response_cost")
            self.model_call_details["response_cost"] = hidden_response_cost
            self._record_zero_cost_diagnostic(logging_result, hidden_response_cost)
            self._add_failed_attempts_spend(_billed_usage(logging_result))
        elif (
            existing_cost := None
            if self._route_priced_cost is not None
            else self.model_call_details.get("response_cost")
        ) is not None and (
            existing_cost != 0 or self.call_type == CallTypes.pass_through.value  # pyright: ignore[reportUnknownMemberType]  # Logging.call_type is untyped
        ):
            # Preserve response_cost if already calculated (e.g., by pass-through
            # handlers like Gemini/Vertex which call completion_cost directly).
            # Do not preserve 0 from failure_handler on intermediate router retries.
            if self._owes_discarded_success and not self.failed_attempts_billed_on_success:
                self._add_failed_attempts_spend(_billed_usage(logging_result))
        else:
            self.model_call_details["response_cost"] = self.response_cost_calculator(result=logging_result)
            self._add_failed_attempts_spend(_billed_usage(logging_result))

        if not build_logging_payload:
            return None

        standard_logging_payload: Final = self._build_standard_logging_payload(
            logging_result, start_time, end_time, isolate_call_details=not publish_logging_payload
        )
        if not publish_logging_payload:
            return standard_logging_payload
        self.model_call_details["standard_logging_object"] = standard_logging_payload
        if standard_logging_payload is not None:
            emit_standard_logging_payload(standard_logging_payload)
        return standard_logging_payload

    async def _prepare_baseline_cache_estimate(self, response_obj: object) -> None:
        if self.baseline_cache_context is None:
            return
        from litellm.proxy.hooks.autorouter_baseline_cache import finalize_baseline_cache

        await finalize_baseline_cache(self, response_obj)

    async def invalidate_baseline_cache_estimate(self, reason: str, *, completed: bool = False) -> None:
        """Invalidate uncertain attempts; retire the reservation at logical completion."""
        from litellm.proxy.hooks.autorouter_baseline_cache import invalidate_baseline_cache

        await invalidate_baseline_cache(self, reason, completed=completed)

    def v2_call_facts(self, end_time: object = None) -> CallFacts:
        call_type: Final = str(self.call_type)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # Logging.call_type is untyped
        details: Final = self._model_call_details_view
        args: Final = HookArgs(request=details, logging_obj=self)
        payload: Final = v2_derive.payload_of(args) or {}
        params: Final = v2_derive.litellm_params(args)
        ended: Final = end_time if end_time is not None else details.get("end_time")
        route: Final = getattr(self.v2_auth, "request_route", None)
        model_info: Final = v2_derive.mapping(v2_derive.litellm_metadata(args).get("model_info")) or {}
        group: Final = v2_derive.model_group(args)
        return CallFacts(
            ids=CallIds(
                call_id=str(self.litellm_call_id),
                trace_id=self.litellm_trace_id,
                session_id=self.litellm_session_id or None,
                connection_id=v2_derive.call_connection_id(args),
            ),
            kind=CallKind(
                call_type=call_type,
                route=route if isinstance(route, str) else None,
                stream=self.stream is True,
                synchronous=self.v2_scope is None
                and call_type in _SYNC_CALL_TYPES
                and self.is_sync_litellm_request(require_attributes(params, _ParamsLookup, "get")),
                internal_origin=v2_derive.call_internal_origin(args),
            ),
            target=CallTarget(
                model=str(self.model),
                model_group=group if isinstance(group, str) else None,
                provider=_text(payload.get("custom_llm_provider")) or _text(params.get("custom_llm_provider")),
                api_base=_text(payload.get("api_base")) or _text(params.get("api_base")),
                deployment_id=_text(payload.get("model_id")) or _text(model_info.get("id")),
            ),
            timing=CallTiming(start=_epoch(self.start_time) or 0.0, end=_epoch(ended)),
            cache_hit=_cache_hit(payload.get("cache_hit", details.get("cache_hit"))),
        )

    def _build_standard_logging_payload(
        self,
        init_response_obj: object,
        start_time: dt_object,
        end_time: dt_object,
        isolate_call_details: bool = False,
    ) -> StandardLoggingPayload | None:
        """Build StandardLoggingPayload and accumulate its construction time."""
        _start: Final = time.time()
        payload: Final = get_standard_logging_object_payload(
            kwargs=dict(self.model_call_details) if isolate_call_details else self.model_call_details,
            init_response_obj=init_response_obj,
            start_time=start_time,
            end_time=end_time,
            logging_obj=self,
            status="success",
            standard_built_in_tools_params=self.standard_built_in_tools_params,
        )
        if payload is not None:
            self.model_call_details["response_price_is_known"] = self._response_price_is_known(
                init_response_obj, payload["response_cost"], payload
            )
        self.callback_duration_ms += (time.time() - _start) * 1000
        return payload

    async def success_payload_so_far(self) -> Mapping[str, object] | None:
        """The payload of the stream's queued success log, priced like that log prices it, on a copy in a worker
        thread so nothing waits on the log and the response is not parsed again on the event loop. Its messages and
        response text are redacted when a logging-only guardrail would mask that log, since it has not run yet."""
        from litellm.litellm_core_utils.token_counter import offload_token_count

        source: Final = self._stream_success_source
        if source is None:
            return self._payload_so_far(None)
        scratch: Final = _logger_of_its_success_log(source, self).isolated_copy()
        return await offload_token_count(scratch._payload_priced_like_its_stream_success)(
            _detached_from_its_success_log(source), self.a_logging_only_guardrail_runs()
        )

    def a_logging_only_guardrail_runs(self) -> bool:
        from litellm.types.guardrails import GuardrailEventHooks

        return any(
            callback.should_run_guardrail(data=self.model_call_details, event_type=GuardrailEventHooks.logging_only)
            is True
            for callback in self._async_success_callbacks()
            if isinstance(callback, CustomGuardrail)
        )

    def _payload_priced_like_its_stream_success(
        self, source: StreamSuccessSource, logs_get_masked: bool
    ) -> Mapping[str, object] | None:
        payload: Final = self._payload_so_far(self._logged_stream_success(source))
        if payload is None or not logs_get_masked:
            return payload
        return redacted_standard_logging_payload(payload)

    def _logged_stream_success(self, source: StreamSuccessSource) -> object:
        try:
            return self._record_stream_success_spend(source)
        except Exception:  # noqa: BLE001  # a failure hook still gets the payload when the stream cannot be priced
            verbose_logger.exception("LiteLLM.LoggingError: [Non-Blocking] could not price a stream's success log")
            return None

    def _record_stream_success_spend(self, source: StreamSuccessSource) -> object:
        match source:
            case BilledRoundsSpend():
                self.record_billed_rounds_for_failure(source)
                return None
            case AssembledStreamSuccess():
                return self._record_assembled_stream_spend(source.result, source.cache_hit)
            case StreamedBytesSuccess():
                parsed: Final = source.parse(self)
                return self._record_assembled_stream_spend(parsed, self.model_call_details.get("cache_hit") is True)

    def _record_assembled_stream_spend(self, result: object, cache_hit: bool | None) -> object:
        start_time, end_time, logged_result, _ = self.prepare_success_logging(
            result=result,
            start_time=None,
            end_time=None,
            cache_hit=cache_hit,
            standard_logging_object=None,
            build_logging_payload=False,
            publish_logging_payload=False,
        )
        complete: Final = self._get_assembled_streaming_response(
            result=logged_result,
            start_time=start_time,
            end_time=end_time,
            is_async=True,
            streaming_chunks=self.streaming_chunks,
        )
        if complete is None:
            self._record_own_usage(logged_result)
            return logged_result
        self._price_complete_streaming_response(complete, provider_transcription=None)
        self._record_own_usage(complete)
        return self._served_streaming_response(complete)

    def _record_own_usage(self, response: object) -> None:
        if isinstance(self.model_call_details.get("combined_usage_object"), Usage):
            return
        own_usage: Final = _billed_usage(response)
        if own_usage is not None:
            self.model_call_details["combined_usage_object"] = own_usage

    def _payload_so_far(self, response: object) -> StandardLoggingPayload | None:
        return self._build_standard_logging_payload(
            init_response_obj=response,
            start_time=self.start_time,
            end_time=datetime.datetime.now(self.start_time.tzinfo),
        )

    def _price_complete_streaming_response(
        self, complete_streaming_response: object, provider_transcription: TranscriptionResponse | None
    ) -> None:
        try:
            if self.model_call_details.get("cache_hit", False) is True:
                self.model_call_details["response_cost"] = 0.0
            else:
                get_base_model_from_metadata(model_call_details=self.model_call_details)
                self.model_call_details["response_cost"] = self.response_cost_calculator(
                    result=complete_streaming_response if provider_transcription is None else provider_transcription
                )

            verbose_logger.debug("Model=%s; cost=%s", self.model, self.model_call_details["response_cost"])
        except litellm.NotFoundError:
            verbose_logger.warning(
                "Model=%s not found in completion cost map. Setting 'response_cost' to None", self.model
            )
            self.model_call_details["response_cost"] = None
        except Exception:  # noqa: BLE001  # cost calculation must never block later callbacks (slot release)
            verbose_logger.exception(
                "Error calculating streaming response cost for model=%s. Setting 'response_cost' to None",
                self.model,
            )
            self.model_call_details["response_cost"] = None
        self._add_failed_attempts_spend(self._add_continued_partial_spend(complete_streaming_response))

    def _emit_stored_standard_logging_payload(self) -> None:
        stored_payload: Final[StandardLoggingPayload | None] = self.model_call_details.get("standard_logging_object")
        if stored_payload is not None:
            emit_standard_logging_payload(stored_payload)

    def _transform_usage_objects(self, result: object) -> object:
        return self._transform_usage_objects_for_payload(result, self.model_call_details.get("standard_logging_object"))

    def _transform_usage_objects_for_payload(
        self, result: object, standard_logging_payload: StandardLoggingPayload | None
    ) -> object:
        if isinstance(result, ResponsesAPIResponse):
            result = result.model_copy()
            transformed_usage = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(result.usage)
            setattr(result, "usage", transformed_usage)
            if standard_logging_payload is not None:
                response_dict: Final = result.model_dump() if hasattr(result, "model_dump") else dict(result)
                # Ensure usage is properly included with transformed chat format
                if transformed_usage is not None:
                    response_dict["usage"] = (
                        transformed_usage.model_dump()
                        if hasattr(transformed_usage, "model_dump")
                        else dict(transformed_usage)
                    )
                standard_logging_payload["response"] = response_dict  # rebind-ok: mirrors the transformed usage
        elif isinstance(result, TranscriptionResponse):
            from litellm.cost.shared.usage import (
                TranscriptionUsageObjectTransformation,
            )

            result = result.model_copy()
            transformed_usage = TranscriptionUsageObjectTransformation.transform_transcription_usage_object(
                result.usage
            )
            setattr(result, "usage", transformed_usage)
        return result

    def _with_client_facing_stream_model(
        self,
        response: ModelResponse | TextCompletionResponse | ResponsesAPIResponse | InteractionsAPIResponse,
    ) -> ModelResponse | TextCompletionResponse | ResponsesAPIResponse | InteractionsAPIResponse:
        model: Final = self.client_facing_stream_model
        if model is None or response.model in (None, model):
            return response
        return response.model_copy(update={"model": model})

    def _with_full_tool_names(self, response: _LoggedResponse) -> _LoggedResponse | ModelResponse | ModelResponseStream:
        if not isinstance(response, ModelResponse | ModelResponseStream):
            return response
        return with_renamed_tool_calls(response, full_names_by_sent_name(self.bridged_tools))

    def _as_served_chat_response(
        self, response: _LoggedResponse
    ) -> _LoggedResponse | ModelResponse | ModelResponseStream:
        request: Final = self.bridged_chat_request
        if request is None or not isinstance(response, ResponsesAPIResponse):
            return self._with_full_tool_names(response)
        return self._bridged_chat_response(response, request)

    def _as_served_response(
        self, response: _LoggedResponse
    ) -> _LoggedResponse | ModelResponse | ModelResponseStream | TextCompletionResponse:
        request: Final = self.bridged_chat_request
        if request is None or not isinstance(response, ResponsesAPIResponse):
            return self._with_full_tool_names(response)
        served: Final = self._bridged_chat_response(response, request)
        if self.call_type not in (CallTypes.text_completion.value, CallTypes.atext_completion.value):  # pyright: ignore[reportUnknownMemberType]  # Logging.call_type is untyped
            return served
        return self._as_text_completion_priced_as_chat(served)

    def _as_text_completion_priced_as_chat(self, served: ModelResponse) -> TextCompletionResponse:
        text_completion: Final = LiteLLMResponseObjectHandler.convert_chat_to_text_completion(
            served, TextCompletionResponse()
        )
        set_hidden_params(text_completion, dict(get_hidden_params(served) or {}))
        return text_completion

    def _bridged_chat_response(self, response: ResponsesAPIResponse, request: BridgedChatRequest) -> ModelResponse:
        translated: Final = self._translate_responses_api_response_to_model_response(response, request)
        served: Final = translated.model_copy(
            update={
                "id": ResponsesAPIRequestUtils.decode_previous_response_id_to_original_previous_response_id(response.id)
            }
        )
        set_hidden_params(served, {**(get_hidden_params(translated) or {}), **(get_hidden_params(response) or {})})
        return served

    def _with_response_id(
        self,
        response: ModelResponse | TextCompletionResponse | ResponsesAPIResponse | InteractionsAPIResponse,
        response_id: str | None,
    ) -> ModelResponse | TextCompletionResponse | ResponsesAPIResponse | InteractionsAPIResponse:
        if response_id is None or response.id == response_id:
            return response
        return response.model_copy(update={"id": response_id})

    def _served_streaming_response(
        self,
        complete: ModelResponse
        | TextCompletionResponse
        | ResponsesAPIResponse
        | InteractionsAPIResponse
        | TranscriptionResponse
        | ImageResponse,
    ) -> ModelResponse | TextCompletionResponse | ResponsesAPIResponse | InteractionsAPIResponse:
        return self._client_facing_streaming_response(self._as_served_chat_response(complete))

    def _client_facing_streaming_response(
        self,
        response: ModelResponse | TextCompletionResponse | ResponsesAPIResponse | InteractionsAPIResponse,
    ) -> ModelResponse | TextCompletionResponse | ResponsesAPIResponse | InteractionsAPIResponse:
        continued_response_id: Final = self.model_call_details.get("continued_response_id")
        return self._with_response_id(
            self._with_response_id(
                self._with_client_facing_stream_model(response),
                continued_response_id if isinstance(continued_response_id, str) else None,
            ),
            self.client_facing_response_id,
        )

    def _success_handler_helper_fn(
        self,
        result: object = None,
        start_time: datetime.datetime | None = None,
        end_time: datetime.datetime | None = None,
        cache_hit: bool | None = None,
        standard_logging_object: StandardLoggingPayload | None = None,
        build_logging_payload: bool = True,
    ) -> tuple[datetime.datetime, datetime.datetime, object]:
        prepared: Final = self.prepare_success_logging(
            result=result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=cache_hit,
            standard_logging_object=standard_logging_object,
            build_logging_payload=build_logging_payload,
            publish_logging_payload=True,
        )
        return prepared[0], prepared[1], prepared[2]

    def prepare_success_logging(
        self,
        result: object,
        start_time: datetime.datetime | None,
        end_time: datetime.datetime | None,
        cache_hit: bool | None,
        standard_logging_object: StandardLoggingPayload | None,
        build_logging_payload: bool,
        publish_logging_payload: bool,
    ) -> tuple[datetime.datetime, datetime.datetime, object, StandardLoggingPayload | None]:
        try:
            self._copy_logged_provider_to_litellm_params()
            if start_time is None:
                start_time = self.start_time
            if end_time is None:
                end_time = datetime.datetime.now()
            # A request re-dispatched to a fallback reuses this logging object but runs in
            # its own window, so a first-token time from the previous attempt cannot belong
            # to it. Keeping it makes the attempt report a negative TTFT.
            first_token_seconds: Final = _timestamp_seconds(self.completion_start_time)
            attempt_start_seconds: Final = _timestamp_seconds(start_time)
            if first_token_seconds is None or (
                attempt_start_seconds is not None and first_token_seconds < attempt_start_seconds
            ):
                self.completion_start_time = end_time
                self.model_call_details["completion_start_time"] = self.completion_start_time

            self.model_call_details["log_event_type"] = "successful_api_call"
            self.model_call_details["end_time"] = end_time
            self.model_call_details["cache_hit"] = (
                self.prepared_cost.payload["cache_hit"]
                if cache_hit is None and self.prepared_cost is not None
                else cache_hit
            )

            result = self.normalize_endpoint_logging_result(result)
            if self.stream is not True:
                result = self._as_served_response(result)  # rebind-ok: bridged chat calls log the served response
            if isinstance(result, VideoObject):
                self.model_call_details[POLLED_VIDEO_STATUS_KWARG] = result.status
            if isinstance(result, LiteLLMBatch):
                self.model_call_details[POLLED_BATCH_ID_KWARG] = result.id
                self.model_call_details[POLLED_BATCH_COST_IS_FINAL_KWARG] = batch_cost_is_final(result)

            logging_result: Final = self.normalize_logging_result(result=result)
            if cache_hit is None and _served_from_cache_at_no_charge(logging_result):
                self.model_call_details["cache_hit"] = True

            if isinstance(result, Response) and isinstance(
                logging_result, (ModelResponse, EmbeddingResponse, TextCompletionResponse)
            ):
                result = logging_result

            standard_logging_payload: Final = self._resolve_success_logging_payload(
                result=result,
                logging_result=logging_result,
                start_time=start_time,
                end_time=end_time,
                standard_logging_object=standard_logging_object,
                build_logging_payload=build_logging_payload,
                publish_logging_payload=publish_logging_payload,
            )

            result = (
                self._transform_usage_objects(result=result)
                if publish_logging_payload
                else self._transform_usage_objects_for_payload(result, standard_logging_payload)
            )

            if (
                litellm.max_budget
                and publish_logging_payload
                and self.stream is False
                and result is not None
                and isinstance(result, dict)
                and "content" in result
            ):
                time_diff: Final = (end_time - start_time).total_seconds()
                float_diff: Final = float(time_diff)
                litellm._current_cost += litellm.completion_cost(
                    model=self.model,
                    prompt="",
                    completion=getattr(result, "content", ""),
                    total_time=float_diff,
                    standard_built_in_tools_params=self.standard_built_in_tools_params,
                )

            return start_time, end_time, result, standard_logging_payload
        except Exception as e:
            raise Exception(f"[Non-Blocking] LiteLLM.Success_Call Error: {e}")

    def _resolve_success_logging_payload(
        self,
        result: object,
        logging_result: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
        standard_logging_object: StandardLoggingPayload | None,
        build_logging_payload: bool,
        publish_logging_payload: bool,
    ) -> StandardLoggingPayload | None:
        if standard_logging_object is not None:
            effective_payload: Final = (
                self.finalized_cost.logging_payload(standard_logging_object)
                if self.finalized_cost is not None
                else standard_logging_object
            )
            if self.finalized_cost is not None:
                self.model_call_details["response_cost"] = self.finalized_cost.amount
            if not publish_logging_payload:
                return effective_payload.copy()
            self.model_call_details["standard_logging_object"] = effective_payload
            return effective_payload
        if result is None or self.stream is True:
            # Streaming reaches here before its cost is known, so the cost
            # is seeded to None, but only when nothing has already
            # established one. A stream that assembles into a response
            # object recomputes the cost right after this; a pass-through
            # stream cannot (its body is opaque) and carries the cost its
            # upstream reported in the response headers, which an
            # unconditional reset would discard.
            self.model_call_details.setdefault("response_cost", None)
            return None
        if not self._is_recognized_call_type_for_logging(logging_result=logging_result) and not isinstance(
            logging_result, (dict, list)
        ):
            return None
        return self._process_hidden_params_and_response_cost(
            logging_result=logging_result,
            start_time=start_time,
            end_time=end_time,
            build_logging_payload=build_logging_payload,
            publish_logging_payload=publish_logging_payload,
        )

    def _is_recognized_call_type_for_logging(
        self,
        logging_result: object,
    ):
        """
        Returns True if the call type is recognized for logging (eg. ModelResponse, ModelResponseStream, etc.)
        """
        if (
            isinstance(logging_result, ModelResponse)
            or isinstance(logging_result, ModelResponseStream)
            or isinstance(logging_result, EmbeddingResponse)
            or isinstance(logging_result, ImageResponse)
            or isinstance(logging_result, TranscriptionResponse)
            or isinstance(logging_result, TextCompletionResponse)
            or isinstance(logging_result, HttpxBinaryResponseContent)  # tts
            or isinstance(logging_result, RerankResponse)
            or isinstance(logging_result, FineTuningJob)
            or isinstance(logging_result, LiteLLMBatch)
            or isinstance(logging_result, ResponsesAPIResponse)
            or isinstance(logging_result, OpenAIFileObject)
            or isinstance(logging_result, LiteLLMRealtimeStreamLoggingObject)
            or isinstance(logging_result, OpenAIModerationResponse)
            or isinstance(logging_result, OCRResponse)  # OCR
            or isinstance(logging_result, SearchResponse)  # Search API
            or isinstance(logging_result, DecisionsResponse)
            or isinstance(logging_result, OpenAIDecisionResponse)
            or isinstance(logging_result, ExtractionResponse)
            or (
                isinstance(logging_result, InteractionsAPIResponse)
                and (logging_result.usage is not None or logging_result.status == "completed")
                and self._is_interactions_create_call_type()
            )
            or isinstance(logging_result, dict)
            and logging_result.get("object") == "vector_store.search_results.page"
            or isinstance(logging_result, dict)
            and logging_result.get("object") == "search"  # Search API (dict format)
            or isinstance(logging_result, VideoObject)
            or isinstance(logging_result, ContainerObject)
            or isinstance(logging_result, LiteLLMSendMessageResponse)  # A2A
            or (self.call_type == CallTypes.call_mcp_tool.value)
        ):
            return True
        return False

    def _is_interactions_create_call_type(self) -> bool:
        """
        Only interaction creation is billable. GET polls, deletes, and cancels
        also return an ``InteractionsAPIResponse`` (with usage once completed),
        so recognizing those would write spend on every poll of a background
        interaction. The proxy sets ``call_type`` from its route_type
        (``create_interaction``/``acreate_interaction``); the SDK sets it from
        the decorated function name (``create``/``acreate``).

        Recognition additionally requires a usage block or a ``completed``
        status (checked at the call site): a song is billed per output and
        Vertex returns it without usage, while a ``background=true`` create
        returns ``in_progress`` without usage, and billing it would write a $0 spend log under the interaction
        id that collides with the row the background poll task writes once the
        interaction completes (see
        ``litellm.interactions.background_cost_polling``).
        """
        return self.call_type in (
            CallTypes.create_interaction.value,
            CallTypes.acreate_interaction.value,
            "create",
            "acreate",
        )

    async def async_log_background_interaction_completion(
        self,
        result: InteractionsAPIResponse,
    ) -> None:
        """
        Log the terminal result of a background interaction as a fresh success
        event. The create request already ran success logging for its
        ``in_progress`` response (no usage, so no cost was tracked); clearing
        the dedup flags lets the completed result flow through cost calculation
        and spend tracking exactly once, spanning create to completion.

        The poll fetched this body through its own client call, which priced it
        against a throwaway logging object holding none of this request's
        deployment context: no ``model_info``, no router ``model_id``, no
        deployment ``litellm_params``. Keeping that price would bill a
        custom-priced deployment at the wrong rate, and it would also satisfy
        the "already calculated" shortcut and skip repricing here, leaving the
        cost breakdown at the zeros the usage-less create stamped and writing
        those zeros to the spend log. Dropping it makes this event price the
        settled body itself, against the deployment that served the create.

        The same throwaway call stamped the deployment identity that travels
        with the price, so ``model_id`` and ``litellm_model_name`` go with it.
        Left in place they overwrite the create's real deployment with the
        poll's empty one in the payload every logging integration reads.
        """
        settled_hidden_params: Final = getattr(result, HIDDEN_PARAMS_ATTR, None)
        if isinstance(settled_hidden_params, dict):
            for poll_scoped_key in ("response_cost", "model_id", "litellm_model_name"):
                settled_hidden_params.pop(poll_scoped_key, None)
        self._reset_success_emission_dedupe()
        await self.async_success_handler(result=result)

    def _reset_success_emission_dedupe(self) -> None:
        """
        Success callbacks dedupe per request, because the sync and async
        handlers both fire on some paths and would otherwise report one call
        twice. A settled background interaction is a genuinely second success
        event on the same request, so every such marker has to be cleared or
        the completion, the only event that carries usage and cost, is
        discarded as a duplicate of the in-progress create.
        """
        self.model_call_details.pop("has_logged_async_success", None)
        self.model_call_details.pop("has_logged_sync_success", None)
        self._sync_success_scheduled = False
        litellm_params = self.model_call_details.get("litellm_params")
        if not isinstance(litellm_params, dict):
            return
        metadata = litellm_params.get("metadata")
        if not isinstance(metadata, dict):
            return
        otel_internal = metadata.get("_otel_internal")
        if not isinstance(otel_internal, dict):
            return
        spans_logged = otel_internal.get("spans_logged")
        if not isinstance(spans_logged, dict):
            return
        for scope in [key for key in spans_logged if isinstance(key, tuple) and key[-1:] == ("success",)]:
            del spans_logged[scope]

    def flush_passthrough_collected_chunks(self, collector: "PassthroughStreamCollector"):
        """
        Log the response a passthrough stream collector assembled once streaming is done (trigger success handler)
        """
        complete_streaming_response: Final = collector.build_logged_response(litellm_logging_obj=self)

        if complete_streaming_response is not None:
            self.success_handler(result=complete_streaming_response)

    async def async_flush_passthrough_collected_chunks(self, collector: "PassthroughStreamCollector") -> bool:
        """Log the response the collector built from the stream, and say whether there was one to log."""
        complete_streaming_response: Final = collector.build_logged_response(litellm_logging_obj=self)

        if complete_streaming_response is None:
            return False
        await self.async_success_handler(result=complete_streaming_response)
        return True

    def _restore_correlation_context(self) -> None:
        """Restore trace_id/session_id contextvars to their pre-call value.

        Without this, a nested LiteLLM call sharing the same asyncio Task as an
        outer request (e.g. a guardrail's own LLM-as-judge call, an MCP sampling
        call) would leave the outer request's subsequent log lines stamped with
        the nested call's trace_id/session_id instead of its own.

        Uses a plain contextvar set() of the captured pre-call value rather than
        contextvars.Token-based reset(), since this can end up called from a
        different asyncio Task/context than __init__ ran in (e.g. the request
        task's own wrapper() finally block, plus async_success_handler
        dispatched separately via asyncio.create_task/the logging worker) -
        reset() only works in the exact Context a Token was created in and
        raises otherwise. Deliberately NOT idempotent/guarded: each distinct
        Task that calls this needs its own restore to actually take effect in
        that Task's view of the contextvars, so calling it multiple times
        (once per Task involved in this attempt) is required, not just safe.
        """
        trace_id_var.set(self._pre_call_trace_id)
        session_id_var.set(self._pre_call_session_id)

    def _restore_correlation_context_if_unclaimed(self) -> None:
        """Guarded variant for __del__-triggered cleanup only.

        __del__ can fire arbitrarily late (delayed by cyclic GC, possibly
        after the consuming Task/thread has already moved on to a different,
        still-active call). Unconditionally restoring in that case would
        stomp the active call's trace_id/session_id with this abandoned
        stream's stale pre-call snapshot. Only restore if the contextvars
        still hold the ids *this* call set - i.e. nothing has claimed them
        since - so an unrelated active call is never overwritten.
        """
        if trace_id_var.get() == self._own_trace_id and session_id_var.get() == self._own_session_id:
            self._restore_correlation_context()

    def _parent_otel_span_anchored(self) -> AbstractContextManager[None]:
        """Every callback runs in one of the four handlers, streamed or not, so anchoring here gives each
        callback's datastore spans the caller's span without the callback knowing."""
        return request_parent_otel_span(get_parent_otel_span_from_kwargs(self.model_call_details))

    def success_handler(
        self,
        result: object = None,  # heterogeneous response object; varies by call type (ANN401 ignored, see ruff-strict.toml)
        start_time: datetime.datetime | None = None,
        end_time: datetime.datetime | None = None,
        cache_hit: bool | None = None,
        *,
        for_async_request: bool = False,
        ends_stream: bool = False,
        **kwargs: object,  # kwargs-ok: forwarded to _success_handler_body
    ) -> None:
        """Restores trace_id/session_id contextvars once this attempt's own success
        logging (including any nested calls its callbacks trigger) is fully done.

        ``ends_stream`` marks a stream's one end-of-stream log, which still reaches callbacks that skip chunk logs
        when the response builder failed and the result is a chunk carrying best-effort usage."""
        try:
            with post_response_phase(), outside_mirrored_call(), self._parent_otel_span_anchored():
                return self._success_handler_body(
                    result=result,
                    start_time=start_time,
                    end_time=end_time,
                    cache_hit=cache_hit,
                    for_async_request=for_async_request,
                    ends_stream=ends_stream,
                    request_snapshot=_NO_REQUEST_SNAPSHOT,
                    **kwargs,
                )
        finally:
            self._restore_correlation_context()

    def _held_success_handler(
        self, held: _HeldSyncSuccess, standard_logging_object: StandardLoggingPayload | None
    ) -> None:
        try:
            with post_response_phase(), outside_mirrored_call(), self._parent_otel_span_anchored():
                self._success_handler_body(
                    result=held.result,
                    start_time=held.start_time,
                    end_time=held.end_time,
                    cache_hit=held.cache_hit,
                    for_async_request=True,
                    request_snapshot=held.request_snapshot,
                    standard_logging_object=standard_logging_object,
                )
        finally:
            self._restore_correlation_context()

    def stream_end_success_handler(self, result: object, cache_hit: bool | None) -> None:
        self.success_handler(result, cache_hit=cache_hit, ends_stream=True)

    def _litellm_metadata_flag_is_set(self, key: str) -> bool:
        litellm_metadata: Final = (self.litellm_params or {}).get("litellm_metadata")
        return isinstance(litellm_metadata, Mapping) and litellm_metadata.get(key, False) is True

    def _attribute_batch_without_a_model(self, batch_models: Sequence[str]) -> None:
        if self.get_deployment_model_for_cost() or not batch_models:
            return
        self.model = batch_models[0]
        self.model_call_details["model"] = batch_models[0]

    def _batch_apart_from_the_response_sent_to_the_client(self, result: object) -> object:
        if (
            self.call_type != CallTypes.aretrieve_batch.value
            or not isinstance(result, LiteLLMBatch)
            or self.recorded_batch_cost is None
        ):
            return result
        return result.model_copy(deep=True)

    def _is_batch_poll_without_logging(self, result: object) -> bool:
        return isinstance(result, LiteLLMBatch) and self._litellm_metadata_flag_is_set("batch_ignore_default_logging")

    def _batch_is_priced_by_this_call(self, batch: LiteLLMBatch) -> bool:
        return (
            batch_cost_is_final(batch)
            and not self._is_batch_poll_without_logging(batch)
            and self.recorded_batch_cost is None
        )

    def _success_handler_body(
        self,
        result: object = None,
        start_time: datetime.datetime | None = None,
        end_time: datetime.datetime | None = None,
        cache_hit: bool | None = None,
        for_async_request: bool = False,
        ends_stream: bool = False,
        request_snapshot: Mapping[str, object] = _NO_REQUEST_SNAPSHOT,
        **kwargs: Any,  # kwargs-ok: forwarded from success_handler
    ) -> None:
        verbose_logger.debug("Logging Details LiteLLM-Success Call: Cache_hit=%s", cache_hit)
        if not self.should_run_logging(event_type="sync_success"):  # prevent double logging
            return
        provider_transcription: Final = result if isinstance(result, TranscriptionResponse) else None
        start_time, end_time, result, request_logging_payload = self.prepare_success_logging(
            start_time=start_time,
            end_time=end_time,
            result=result,
            cache_hit=cache_hit,
            standard_logging_object=kwargs.get("standard_logging_object", None),
            build_logging_payload=True,
            publish_logging_payload=not for_async_request,
        )
        litellm_params = self._model_call_details_view.get("litellm_params", {})
        is_sync_request: Final = self.is_sync_litellm_request(require_attributes(litellm_params, _ParamsLookup, "get"))
        try:
            ## BUILD COMPLETE STREAMED RESPONSE
            complete_streaming_response: (
                ModelResponse
                | TextCompletionResponse
                | ResponsesAPIResponse
                | InteractionsAPIResponse
                | TranscriptionResponse
                | ImageResponse
                | None
            ) = None
            if "complete_streaming_response" in self.model_call_details and not for_async_request:
                return  # break out of this.
            complete_streaming_response = self._get_assembled_streaming_response(
                result=result,
                start_time=start_time,
                end_time=end_time,
                is_async=False,
                streaming_chunks=self.sync_streaming_chunks,
            )
            if complete_streaming_response is not None:
                verbose_logger.debug("Logging Details LiteLLM-Success Call streaming complete")
                self.model_call_details["complete_streaming_response"] = complete_streaming_response
                self._surface_response_headers_from_result(complete_streaming_response)
                self.model_call_details["response_cost"] = self.response_cost_calculator(
                    result=complete_streaming_response if provider_transcription is None else provider_transcription
                )
                self._add_failed_attempts_spend(self._add_continued_partial_spend(complete_streaming_response))
                self._merge_hidden_params_from_response_into_metadata(complete_streaming_response)
                logged_streaming_response: Final = self._served_streaming_response(complete_streaming_response)
                self.model_call_details["complete_streaming_response"] = logged_streaming_response
                ## STANDARDIZED LOGGING PAYLOAD
                if not for_async_request:
                    self.model_call_details["standard_logging_object"] = self._build_standard_logging_payload(
                        logged_streaming_response if provider_transcription is None else provider_transcription,
                        start_time,
                        end_time,
                    )
                    standard_logging_payload: Final[StandardLoggingPayload | None] = self.model_call_details.get(
                        "standard_logging_object"
                    )
                    if standard_logging_payload is not None:
                        # Only emit for sync requests (async_success_handler handles async)
                        if is_sync_request:
                            emit_standard_logging_payload(standard_logging_payload)
            callback_logging_payload: Final = (
                self._build_standard_logging_payload(
                    self.model_call_details["complete_streaming_response"],
                    start_time,
                    end_time,
                    isolate_call_details=True,
                )
                if for_async_request and complete_streaming_response is not None
                else request_logging_payload
            )
            shared_logging_payload: Final[StandardLoggingPayload | None] = self.model_call_details.get(
                "standard_logging_object"
            )
            isolated_logging_payload: Final = (
                callback_logging_payload
                if callback_logging_payload is not None or shared_logging_payload is None
                else shared_logging_payload.copy()
            )
            call_details: Final[dict[str, object]] = (  # mutable-ok: legacy loggers take a plain dict
                self.model_call_details
                if not for_async_request
                else (
                    {**self.model_call_details, **request_snapshot}
                    if isolated_logging_payload is None
                    else {
                        **self.model_call_details,
                        **request_snapshot,
                        "standard_logging_object": isolated_logging_payload,
                    }
                )
            )
            callbacks: Final = self.get_combined_callback_list(
                dynamic_success_callbacks=self.dynamic_success_callbacks,
                global_callbacks=litellm.success_callback,
            )
            delivery_callbacks: Final = (
                self._get_completed_success_callbacks(asynchronous=False)
                if for_async_request and not self.stream
                else callbacks
            )

            logs_mid_stream_chunk: Final = isinstance(result, ModelResponseStream) and not ends_stream
            ## REDACT MESSAGES ##
            result = _REDACTED_RESULT.validate_python(
                redact_message_input_output_from_logging(
                    model_call_details=call_details,
                    result=result,
                )
            )
            ## LOGGING HOOK ##
            hook_callbacks: Final = _log_prepare_callbacks((*callbacks, *delivery_callbacks), self.call_type)
            include_v2: Final = not for_async_request and not (
                bool(self.stream) and complete_streaming_response is None
            )
            prepared: Final = _LogHookRun(details=call_details, result=self._with_full_tool_names(result))
            _run_callbacks_sync(
                Hook.log_prepare,
                hook_callbacks,
                call_details,
                functools.partial(self._sync_logging_hook, prepared, for_async_request),
                include_v2=include_v2,
                owner=self,
                args=HookArgs(
                    request=call_details, result=result, start_time=start_time, end_time=end_time, logging_obj=self
                ),
            )

            self.mark_logging_complete(event_type="sync_success")
            run: Final = _SyncSuccessRun(
                call_details=prepared.details,
                result=prepared.result,
                kwargs=kwargs,
                litellm_params=litellm_params,
                start_time=start_time,
                end_time=end_time,
                complete_streaming_response=complete_streaming_response,
                logs_mid_stream_chunk=logs_mid_stream_chunk,
                is_sync_request=is_sync_request,
                for_async_request=for_async_request,
                call_details_view=MappingProxyType(prepared.details),
            )
            _run_callbacks_sync(
                Hook.attempt_ended,
                delivery_callbacks,
                prepared.details,
                functools.partial(self._deliver_sync_success, run),
                include_v2=include_v2,
                owner=self,
                args=HookArgs(
                    request=prepared.details,
                    result=prepared.result,
                    start_time=start_time,
                    end_time=end_time,
                    outcome=Outcome.success,
                    logging_obj=self,
                ),
            )
        except Exception as e:
            verbose_logger.exception(
                "LiteLLM.LoggingError: [Non-Blocking] Exception occurred while success logging %s",
                e,
            )

    def _sync_logging_hook(
        self, prepared: _LogHookRun, for_async_request: bool, callback: object, _kwargs: object
    ) -> Patch | None:
        before: Final = prepared.details
        hooked: Final = self._sync_logging_hook_run(prepared, callback)
        if hooked is None:
            return None
        prepared.details, prepared.result = hooked.details, hooked.result
        if not for_async_request:
            self.model_call_details = prepared.details
        return kwargs_patch(before, prepared.details)

    def _sync_logging_hook_run(self, prepared: _LogHookRun, callback: object) -> _LogHookRun | None:
        if isinstance(callback, CustomGuardrail):
            from litellm.types.guardrails import GuardrailEventHooks

            if (
                callback.should_run_guardrail(
                    data=prepared.details,
                    event_type=GuardrailEventHooks.logging_only,
                )
                is not True
            ):
                return None

            with self._logging_guardrail_run(callback, prepared.details, prepared.result, "logging_hook") as run:
                run.details, run.result = callback.logging_hook(
                    kwargs=run.details, result=run.result, call_type=self.call_type
                )
            return self._logged_guardrail_run(run)
        if not isinstance(callback, CustomLogger):
            return prepared
        details, result = callback.logging_hook(
            kwargs=prepared.details, result=prepared.result, call_type=self.call_type
        )
        return _LogHookRun(details=details, result=result)

    def _own_sync_logging_hook_outcome(
        self,
        callback: CustomLogger,
        details: dict[str, object],  # mutable-ok: legacy loggers take the call details as a dict
        result: object,
        streamed_reply_keys: tuple[str, ...],
    ) -> _OwnHookOutcome | None:
        if not _runs_own_logging_hook(callback):
            return None
        hook_input: Final = _own_hook_input(callback, details, result, streamed_reply_keys, "logging_hook")
        try:
            own_details, own_result = callback.logging_hook(
                kwargs=hook_input.details, result=hook_input.result, call_type=self.call_type
            )
        except Exception:  # noqa: BLE001  # a failing hook falls back to the logger's plain redacted event
            verbose_logger.error(
                "LiteLLM.LoggingError: [Non-Blocking] Exception occurred in logging_hook %s", traceback.format_exc()
            )
            self._handle_callback_failure(callback=callback)
            return None
        return _own_hook_outcome_from(own_details, own_result, streamed_reply_keys)

    def _deliver_sync_success(self, run: _SyncSuccessRun, callback: object, _kwargs: object) -> None:
        call_details: Final = run.call_details
        start_time: Final = run.start_time
        end_time: Final = run.end_time
        complete_streaming_response: Final = run.complete_streaming_response
        is_sync_request: Final = run.is_sync_request
        for_async_request: Final = run.for_async_request
        call_details_view: Final = run.call_details_view
        delivers_final_stream_log: Final = complete_streaming_response is not None or self._is_pass_through_call()
        sends_success_log: Final = delivers_final_stream_log or not run.logs_mid_stream_chunk
        result = run.result  # rebind-ok: integrations swap in the assembled stream for later callbacks
        kwargs: Mapping[str, object] = run.kwargs  # rebind-ok: integrations leave their kwargs to later callbacks
        litellm_params: Final = run.litellm_params
        try:
            should_run: Final = self.should_run_callback(
                callback=callback,
                litellm_params=litellm_params,
                event_hook="success_handler",
            )
            if not should_run:
                return
            if callback == "promptlayer" and promptLayerLogger is not None and sends_success_log:
                print_verbose("reaches promptlayer for logging!")
                promptLayerLogger.log_event(
                    kwargs=call_details,
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                    print_verbose=print_verbose,
                )
            if callback == "wandb" and weightsBiasesLogger is not None and sends_success_log:
                print_verbose("reaches wandb for logging!")
                weightsBiasesLogger.log_event(
                    kwargs=call_details,
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                    print_verbose=print_verbose,
                )
            if callback == "logfire" and logfireLogger is not None:
                verbose_logger.debug("reaches logfire for success logging!")
                kwargs = {}  # rebind-ok: later callbacks see these kwargs
                for k, v in call_details_view.items():
                    if k != "original_response":  # copy.deepcopy raises errors as this could be a coroutine
                        kwargs[k] = v

                # this only logs streaming once, complete_streaming_response exists i.e when stream ends
                if self.stream:
                    if not delivers_final_stream_log or "complete_streaming_response" not in kwargs:
                        return
                    else:
                        print_verbose("reaches logfire for streaming logging!")
                        result = call_details_view["complete_streaming_response"]  # rebind-ok: seen by later callbacks

                logfireLogger.log_event(
                    kwargs=call_details,
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                    print_verbose=print_verbose,
                    level=LogfireLevel.INFO,
                )

            if callback == "lunary" and lunaryLogger is not None:
                print_verbose("reaches lunary for logging!")
                model = self.model  # rebind-ok: each integration branch binds its own
                kwargs = call_details  # rebind-ok: later callbacks see these kwargs

                input: Final = kwargs.get("messages", kwargs.get("input", None))

                type: Final = "embed" if self.call_type == CallTypes.embedding.value else "llm"

                # this only logs streaming once, complete_streaming_response exists i.e when stream ends
                if self.stream:
                    if not delivers_final_stream_log or "complete_streaming_response" not in kwargs:
                        return
                    else:
                        result = call_details_view["complete_streaming_response"]  # rebind-ok: seen by later callbacks

                lunaryLogger.log_event(
                    type=type,
                    kwargs=kwargs,
                    event="end",
                    model=model,
                    input=input,
                    user_id=kwargs.get("user", None),
                    # user_props=self.model_call_details.get("user_props", None),
                    extra=call_details_view.get("optional_params", {}),
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                    run_id=self.litellm_call_id,
                    print_verbose=print_verbose,
                )
            if callback == "helicone" and heliconeLogger is not None:
                print_verbose("reaches helicone for logging!")
                model = self.model  # rebind-ok: each integration branch binds its own
                messages = logged_call_input(call_details)  # rebind-ok: each integration branch binds its own
                kwargs = call_details  # rebind-ok: later callbacks see these kwargs

                # this only logs streaming once, complete_streaming_response exists i.e when stream ends
                if self.stream:
                    if not delivers_final_stream_log or "complete_streaming_response" not in kwargs:
                        return
                    else:
                        print_verbose("reaches helicone for streaming logging!")
                        result = call_details_view["complete_streaming_response"]  # rebind-ok: seen by later callbacks

                heliconeLogger.log_success(
                    model=model,
                    messages=messages,
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                    print_verbose=print_verbose,
                    kwargs=kwargs,
                )
            if callback == "langfuse":
                global langFuseLogger
                print_verbose("reaches langfuse for success logging!")
                kwargs = {}  # rebind-ok: later callbacks see these kwargs
                for k, v in call_details_view.items():
                    if k != "original_response":  # copy.deepcopy raises errors as this could be a coroutine
                        kwargs[k] = v
                # this only logs streaming once, complete_streaming_response exists i.e when stream ends
                if self.stream:
                    verbose_logger.debug(
                        "is complete_streaming_response in kwargs: %s",
                        kwargs.get("complete_streaming_response", None),
                    )
                    if complete_streaming_response is None:
                        return
                    else:
                        print_verbose("reaches langfuse for streaming logging!")
                        result = call_details_view["complete_streaming_response"]  # rebind-ok: seen by later callbacks

                langfuse_logger_to_use: Final = LangFuseHandler.get_langfuse_logger_for_request(
                    globalLangfuseLogger=langFuseLogger,
                    standard_callback_dynamic_params=self.standard_callback_dynamic_params,
                    in_memory_dynamic_logger_cache=in_memory_dynamic_logger_cache,
                )
                if langfuse_logger_to_use is not None:
                    _response: Final = langfuse_logger_to_use.log_event_on_langfuse(
                        kwargs=kwargs,
                        response_obj=result,
                        start_time=start_time,
                        end_time=end_time,
                        user_id=kwargs.get("user", None),  # pyright: ignore[reportArgumentType]  # logger takes the user id as given
                    )
                    if _response is not None and isinstance(_response, dict):
                        _trace_id: Final = _response.get("trace_id", None)
                        if _trace_id is not None:
                            in_memory_trace_id_cache.set_cache(
                                litellm_call_id=self.litellm_call_id,
                                service_name="langfuse",
                                trace_id=_trace_id,
                            )
            if callback == "greenscale" and greenscaleLogger is not None:
                kwargs = {}  # rebind-ok: later callbacks see these kwargs
                for k, v in call_details_view.items():
                    if k != "original_response":  # copy.deepcopy raises errors as this could be a coroutine
                        kwargs[k] = v
                # this only logs streaming once, complete_streaming_response exists i.e when stream ends
                if self.stream:
                    verbose_logger.debug(
                        "is complete_streaming_response in kwargs: %s",
                        kwargs.get("complete_streaming_response", None),
                    )
                    if complete_streaming_response is None:
                        return
                    else:
                        print_verbose("reaches greenscale for streaming logging!")
                        result = call_details_view["complete_streaming_response"]  # rebind-ok: seen by later callbacks

                greenscaleLogger.log_event(
                    kwargs=kwargs,
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                    print_verbose=print_verbose,
                )
            if callback == "athina" and athinaLogger is not None and sends_success_log:
                deep_copy = {}  # rebind-ok: each integration branch binds its own
                for k, v in call_details_view.items():
                    deep_copy[k] = v
                athinaLogger.log_event(
                    kwargs=deep_copy,
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                    print_verbose=print_verbose,
                )
            if callback == "traceloop" and sends_success_log:
                deep_copy = {}  # rebind-ok: each integration branch binds its own
                for k, v in call_details_view.items():
                    if k != "original_response":
                        deep_copy[k] = v
                traceloopLogger.log_event(
                    kwargs=deep_copy,
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                    user_id=kwargs.get("user", None),
                    print_verbose=print_verbose,
                )
            if callback == "s3":
                global s3Logger
                if s3Logger is None:
                    s3Logger = S3Logger()  # rebind-ok: lazily built module logger
                if self.stream:
                    if delivers_final_stream_log and "complete_streaming_response" in call_details:
                        print_verbose("S3Logger Logger: Got Stream Event - Completed Stream Response")
                        s3Logger.log_event(
                            kwargs=call_details,
                            response_obj=call_details_view["complete_streaming_response"],
                            start_time=start_time,
                            end_time=end_time,
                            print_verbose=print_verbose,
                        )
                    else:
                        print_verbose("S3Logger Logger: Got Stream Event - No complete stream response as yet")
                else:
                    s3Logger.log_event(
                        kwargs=call_details,
                        response_obj=result,
                        start_time=start_time,
                        end_time=end_time,
                        print_verbose=print_verbose,
                    )

            if callback == "openmeter" and is_sync_request:
                global openMeterLogger
                if openMeterLogger is None:
                    print_verbose("Instantiates openmeter client")
                    openMeterLogger = OpenMeterLogger()  # rebind-ok: lazily built module logger
                if self.stream and complete_streaming_response is None:
                    openMeterLogger.log_stream_event(
                        kwargs=call_details,
                        response_obj=result,
                        start_time=start_time,
                        end_time=end_time,
                    )
                else:
                    if self.stream and complete_streaming_response:
                        call_details["complete_response"] = call_details.get("complete_streaming_response", {})
                        result = call_details_view["complete_response"]  # rebind-ok: seen by later callbacks
                    openMeterLogger.log_success_event(
                        kwargs=call_details,
                        response_obj=result,
                        start_time=start_time,
                        end_time=end_time,
                    )
            if (
                isinstance(callback, CustomLogger)
                and (is_sync_request or (for_async_request and not self.stream))
                and not (for_async_request and self.stream and callback in (self.dynamic_async_success_callbacks or ()))
                and self.call_type
                != CallTypes.pass_through.value  # pass-through endpoints call async_log_success_event
            ):  # custom logger class
                own_outcome: Final = self._own_sync_logging_hook_outcome(
                    callback,
                    call_details,
                    result,
                    _SYNC_STREAMED_REPLY_KEYS if self.stream and complete_streaming_response is not None else (),
                )
                if self.stream and complete_streaming_response is None:
                    callback.log_stream_event(
                        kwargs=redacted_model_call_details_for_custom_logger(
                            model_call_details=call_details, custom_logger=callback
                        )
                        if own_outcome is None
                        else own_outcome.details,
                        response_obj=fully_redacted_response_obj_for_custom_logger(result, callback)
                        if own_outcome is None
                        else own_outcome.result,
                        start_time=start_time,
                        end_time=end_time,
                    )
                else:
                    if own_outcome is None and self.stream and complete_streaming_response:
                        call_details["complete_response"] = call_details.get("complete_streaming_response", {})
                        result = call_details_view["complete_response"]  # rebind-ok: seen by later callbacks

                    success_details: Final = callback.redact_standard_logging_payload_from_model_call_details(
                        call_details if own_outcome is None else own_outcome.details
                    )
                    callback.log_success_event(
                        kwargs=redacted_model_call_details_for_custom_logger(
                            model_call_details=success_details, custom_logger=callback
                        )
                        if own_outcome is None
                        else success_details,
                        response_obj=fully_redacted_response_obj_for_custom_logger(result, callback)
                        if own_outcome is None
                        else own_outcome.result,
                        start_time=start_time,
                        end_time=end_time,
                    )
            if callable(callback) is True and is_sync_request and sends_success_log:  # custom logger functions
                function_logger: Final = customLogger if customLogger is not None else CustomLogger()
                print_verbose(f"success callbacks: Running Custom Callback Function - {callback}")

                function_logger.log_event(
                    kwargs=call_details,
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                    print_verbose=print_verbose,
                    callback_func=callback,
                )

        except Exception as e:
            print_verbose(
                f"LiteLLM.LoggingError: [Non-Blocking] Exception occurred while success logging with integrations {traceback.format_exc()}"
            )
            print_verbose(f"LiteLLM.Logging: is sentry capture exception initialized {capture_exception}")
            if capture_exception:  # log this error to sentry for debugging
                capture_exception(e)
            # Track callback logging failures in Prometheus
            try:
                self._handle_callback_failure(callback=callback)
            except Exception:
                pass
        finally:
            run.result, run.kwargs, run.litellm_params = result, kwargs, litellm_params

    async def async_success_handler(
        self,
        result: object = None,  # heterogeneous response object; varies by call type (ANN401 ignored, see ruff-strict.toml)
        start_time: datetime.datetime | None = None,
        end_time: datetime.datetime | None = None,
        cache_hit: bool | None = None,
        **kwargs: object,  # kwargs-ok: forwarded to _async_success_handler_body
    ) -> None:
        """Restores trace_id/session_id contextvars once this attempt's own success
        logging (including any nested calls its callbacks trigger) is fully done."""
        try:
            with post_response_phase(), outside_mirrored_call(), self._parent_otel_span_anchored():
                return await self._async_success_handler_body(
                    result=self._batch_apart_from_the_response_sent_to_the_client(result),
                    start_time=start_time,
                    end_time=end_time,
                    cache_hit=cache_hit,
                    **kwargs,
                )
        finally:
            self.release_held_sync_success()
            self._restore_correlation_context()

    async def _async_success_handler_body(
        self,
        result: object = None,  # heterogeneous response object; varies by call type (ANN401 ignored, see ruff-strict.toml)
        start_time: datetime.datetime | None = None,
        end_time: datetime.datetime | None = None,
        cache_hit: bool | None = None,
        **kwargs: Any,  # kwargs-ok: forwarded from async_success_handler
    ) -> None:
        """
        Implementing async callbacks, to handle asyncio event loop issues when custom integrations need to use async functions.
        """
        print_verbose(f"Logging Details LiteLLM-Async Success Call, cache_hit={cache_hit}")
        if not self._is_assembled_stream_success(result) and not self.should_run_logging(
            event_type="async_success"
        ):  # prevent double logging (non-streaming)
            return

        ## CALCULATE COST FOR BATCH JOBS
        if self.call_type == CallTypes.aretrieve_batch.value and isinstance(result, LiteLLMBatch):
            if self._is_batch_poll_without_logging(result):
                return

            recorded_cost: Final = self.recorded_batch_cost
            batch_cost: Final = recorded_cost.cost if recorded_cost else kwargs.get("batch_cost", None)
            batch_usage = recorded_cost.usage if recorded_cost else kwargs.get("batch_usage", None)
            batch_models = list(recorded_cost.models) if recorded_cost else kwargs.get("batch_models", None)
            batch_successful_requests: Final = (
                recorded_cost.successful_requests if recorded_cost else kwargs.get("batch_successful_requests", None)
            )
            batch_failed_requests: Final = (
                recorded_cost.failed_requests if recorded_cost else kwargs.get("batch_failed_requests", None)
            )
            has_explicit_batch_data: Final = all(x is not None for x in (batch_cost, batch_usage, batch_models))
            should_compute_batch_data: Final = not has_explicit_batch_data and batch_cost_is_final(result)
            if has_explicit_batch_data:
                set_hidden_param(result, "response_cost", batch_cost)
                set_hidden_param(result, "batch_models", batch_models)
                set_hidden_param(result, "batch_successful_requests", batch_successful_requests)
                set_hidden_param(result, "batch_failed_requests", batch_failed_requests)
                result.usage = batch_usage
                self._attribute_batch_without_a_model(recorded_cost.models if recorded_cost else ())
                batch_prompt_cost: Final = (
                    recorded_cost.prompt_cost if recorded_cost else kwargs.get("batch_prompt_cost", None)
                )
                batch_completion_cost: Final = (
                    recorded_cost.completion_cost if recorded_cost else kwargs.get("batch_completion_cost", None)
                )
                if (
                    isinstance(batch_prompt_cost, float)
                    and isinstance(batch_completion_cost, float)
                    and isinstance(batch_cost, float)
                ):
                    self.set_cost_breakdown(
                        input_cost=batch_prompt_cost,
                        output_cost=batch_completion_cost,
                        total_cost=batch_cost,
                        cost_for_built_in_tools_cost_usd_dollar=0.0,
                    )

            elif should_compute_batch_data:
                batch_result: Final = await handle_completed_batch(
                    batch=result,
                    custom_llm_provider=self.custom_llm_provider,
                    model_name=self.get_deployment_model_for_cost(),
                    litellm_params=self.litellm_params,
                    model_info=self.get_router_deployment_model_info(),
                    vertex_location=resolve_vertex_location_for_cost(
                        custom_llm_provider=self.custom_llm_provider,
                        litellm_params=_LITELLM_PARAMS.validate_python(
                            self.litellm_params  # pyright: ignore[reportUnknownMemberType]  # Logging.litellm_params is untyped
                        ),
                        optional_params=None,
                        model=self.get_deployment_model_for_cost() or self.model,
                    ),
                )

                set_hidden_param(result, "response_cost", batch_result.cost)
                set_hidden_param(result, "batch_models", batch_result.models)
                set_hidden_param(result, "batch_successful_requests", batch_result.successful_requests)
                set_hidden_param(result, "batch_failed_requests", batch_result.failed_requests)
                result.usage = batch_result.usage
                self._attribute_batch_without_a_model(batch_result.models)
                self.set_cost_breakdown(
                    input_cost=batch_result.prompt_cost,
                    output_cost=batch_result.completion_cost,
                    total_cost=batch_result.cost,
                    cost_for_built_in_tools_cost_usd_dollar=0.0,
                )

        self.truncated_messages_for_logging = logged_request_messages(
            await truncate_base64_in_messages_async(
                StandardLoggingPayloadSetup.append_system_prompt_messages(
                    kwargs=self.model_call_details, messages=self.model_call_details.get("messages")
                )
            )
        )
        provider_transcription: Final = result if isinstance(result, TranscriptionResponse) else None
        start_time, end_time, result = self._success_handler_helper_fn(
            start_time=start_time,
            end_time=end_time,
            result=result,
            cache_hit=cache_hit,
            standard_logging_object=kwargs.get("standard_logging_object", None),
            build_logging_payload=self.baseline_cache_context is None,
        )

        if self.stream is not True and self.baseline_cache_context is not None:
            await self._prepare_baseline_cache_estimate(result)
            self.model_call_details["standard_logging_object"] = self._build_standard_logging_payload(
                result, start_time, end_time
            )
            self._emit_stored_standard_logging_payload()

        ## BUILD COMPLETE STREAMED RESPONSE
        if "async_complete_streaming_response" in self.model_call_details:
            return  # break out of this.
        complete_streaming_response: Final = self._get_assembled_streaming_response(
            result=result,
            start_time=start_time,
            end_time=end_time,
            is_async=True,
            streaming_chunks=self.streaming_chunks,
        )
        is_pass_through_call: Final = self._is_pass_through_call()

        if complete_streaming_response is not None:
            print_verbose("Async success callbacks: Got a complete streaming response")

            self.model_call_details["async_complete_streaming_response"] = complete_streaming_response
            self._surface_response_headers_from_result(complete_streaming_response)
            self._price_complete_streaming_response(complete_streaming_response, provider_transcription)

            self._merge_hidden_params_from_response_into_metadata(complete_streaming_response)

            await self._prepare_baseline_cache_estimate(complete_streaming_response)

            logged_streaming_response: Final = self._served_streaming_response(complete_streaming_response)
            self.model_call_details["async_complete_streaming_response"] = logged_streaming_response

            ## STANDARDIZED LOGGING PAYLOAD
            try:
                self.model_call_details["standard_logging_object"] = self._build_standard_logging_payload(
                    logged_streaming_response if provider_transcription is None else provider_transcription,
                    start_time,
                    end_time,
                )
            except Exception:  # noqa: BLE001  # payload build must never block later callbacks (slot release)
                verbose_logger.exception(
                    "LiteLLM.LoggingError: [Non-Blocking] Exception building the standard logging payload "
                    "for a streaming response; callbacks still run without it"
                )

            # print standard logging payload
            self._emit_stored_standard_logging_payload()
        elif is_pass_through_call:
            print_verbose("Async success callbacks: Got a pass-through endpoint response")

            self.model_call_details["async_complete_streaming_response"] = result

            # Only set response_cost to None if not already calculated by
            # pass-through handlers (e.g. Gemini/Vertex handlers already
            # compute cost via completion_cost)
            if self.model_call_details.get("response_cost") is None:
                self.model_call_details["response_cost"] = None

            # Only build standard_logging_object if not already built by
            # _success_handler_helper_fn
            if self.model_call_details.get("standard_logging_object") is None:
                await self._prepare_baseline_cache_estimate(result)
                ## STANDARDIZED LOGGING PAYLOAD
                self.model_call_details["standard_logging_object"] = self._build_standard_logging_payload(
                    result, start_time, end_time
                )

                # print standard logging payload
                self._emit_stored_standard_logging_payload()
        delivers_final_stream_log: Final[bool] = complete_streaming_response is not None or is_pass_through_call
        callbacks: Final = self._async_success_callbacks()
        delivery_callbacks: Final = (
            self._get_completed_success_callbacks(asynchronous=True) if not self.stream else callbacks
        )

        self._snapshot_held_sync_success()
        result = _REDACTED_RESULT.validate_python(
            redact_message_input_output_from_logging(
                model_call_details=(self.model_call_details if hasattr(self, "model_call_details") else {}),
                result=result,
            )
        )

        ## LOGGING HOOK ##

        hook_callbacks: Final = _log_prepare_callbacks((*callbacks, *delivery_callbacks), self.call_type)
        include_v2: Final = self.stream is not True or delivers_final_stream_log
        prepared: Final = _LogHookRun(details=self.model_call_details, result=self._with_full_tool_names(result))
        await _run_callbacks(
            Hook.log_prepare,
            hook_callbacks,
            self.model_call_details,
            functools.partial(self._async_logging_hook_start, prepared),
            include_v2=include_v2,
            owner=self,
            args=HookArgs(
                request=self.model_call_details,
                result=result,
                start_time=start_time,
                end_time=end_time,
                logging_obj=self,
            ),
        )
        result = prepared.result  # rebind-ok: logging hooks may replace the result
        self.model_call_details = call_details_for_callbacks(self.model_call_details)

        self.mark_logging_complete(event_type="async_success")
        self.release_held_sync_success()

        await _deliver_attempt_ended(
            delivery_callbacks,
            self.model_call_details,
            functools.partial(self._deliver_async_success, result, start_time, end_time, delivers_final_stream_log),
            include_v2,
            self,
            HookArgs(
                request=self.model_call_details,
                result=result,
                start_time=start_time,
                end_time=end_time,
                outcome=Outcome.success,
                logging_obj=self,
            ),
        )
        if not self.stream:
            try:
                self.handle_sync_success_callbacks_for_async_calls(
                    result=result, start_time=start_time, end_time=end_time, cache_hit=cache_hit
                )
            except RuntimeError:
                verbose_logger.exception("Could not schedule synchronous success callbacks")
        await flush_post_call_redis_batches()

    def _async_logging_hook_start(
        self, prepared: _LogHookRun, callback: object, _kwargs: object
    ) -> Awaitable[Patch | None] | None:
        return self._async_logging_hook(prepared, callback) if isinstance(callback, CustomLogger) else None

    async def _async_logging_hook(self, prepared: _LogHookRun, callback: CustomLogger) -> Patch | None:
        before: Final = self.model_call_details
        try:
            hooked: Final = await self._async_logging_hook_run(prepared, callback)
            if hooked is None:
                return None
            self.model_call_details, prepared.result = hooked.details, hooked.result
        except Exception:  # noqa: BLE001  # one failing hook must not skip later callbacks (slot release)
            verbose_logger.error(
                "LiteLLM.LoggingError: [Non-Blocking] Exception occurred in async_logging_hook %s",
                traceback.format_exc(),
            )
            self._handle_callback_failure(callback=callback)
        prepared.details = self.model_call_details
        return kwargs_patch(before, self.model_call_details)

    async def _async_logging_hook_run(self, prepared: _LogHookRun, callback: CustomLogger) -> _LogHookRun | None:
        if not isinstance(callback, CustomGuardrail):
            details, result = await callback.async_logging_hook(
                kwargs=self.model_call_details, result=prepared.result, call_type=self.call_type
            )
            return _LogHookRun(details=details, result=result)
        from litellm.types.guardrails import GuardrailEventHooks

        if (
            callback.should_run_guardrail(
                data=self.model_call_details,
                event_type=GuardrailEventHooks.logging_only,
            )
            is not True
        ):
            return None

        before: Final = self.model_call_details
        with self._logging_guardrail_run(callback, before, prepared.result, "async_logging_hook") as run:
            run.details, run.result = await callback.async_logging_hook(  # pyright: ignore[reportUnknownMemberType]  # async_logging_hook accepts legacy kwargs
                kwargs=run.details, result=run.result, call_type=self.call_type
            )
        return await self._async_logged_guardrail_run(run)

    async def _own_async_logging_hook_outcome(self, callback: CustomLogger, result: object) -> _OwnHookOutcome | None:
        """A logger that opted out of message logging runs its hook at its own delivery, after every shared hook and
        every earlier delivery, on a redacted copy of the call details as they are then, with an ended stream's
        complete reply in place of its last event. What it returns reaches only its own event, so the other
        callbacks still get the request and the reply unredacted."""
        if not _runs_own_logging_hook(callback):
            return None
        streamed_reply_keys: Final = (
            _ASYNC_STREAMED_REPLY_KEYS
            if self.stream is True and "async_complete_streaming_response" in self.model_call_details
            else ()
        )
        hook_input: Final = _own_hook_input(
            callback, self.model_call_details, result, streamed_reply_keys, "async_logging_hook"
        )
        try:
            own_details, own_result = await callback.async_logging_hook(
                kwargs=hook_input.details, result=hook_input.result, call_type=self.call_type
            )
        except Exception:  # noqa: BLE001  # a failing hook falls back to the logger's plain redacted event
            verbose_logger.error(
                "LiteLLM.LoggingError: [Non-Blocking] Exception occurred in async_logging_hook %s",
                traceback.format_exc(),
            )
            self._handle_callback_failure(callback=callback)
            return None
        return _own_hook_outcome_from(own_details, own_result, streamed_reply_keys)

    def _deliver_async_success(
        self,
        result: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
        delivers_final_stream_log: bool,
        callback: object,
        _kwargs: object,
    ) -> Awaitable[None] | None:
        litellm_params: Final = self._model_call_details_view.get("litellm_params", {})
        should_run: Final = self.should_run_callback(
            callback=callback,
            litellm_params=litellm_params,
            event_hook="async_success_handler",
        )
        return (
            self._deliver_async_success_to(callback, result, start_time, end_time, delivers_final_stream_log)
            if should_run
            else None
        )

    async def _deliver_async_success_to(
        self,
        callback: object,
        result: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
        delivers_final_stream_log: bool,
    ) -> None:
        try:
            if callback == "openmeter" and openMeterLogger is not None:
                if self.stream is True:
                    if delivers_final_stream_log:
                        await openMeterLogger.async_log_success_event(
                            kwargs=self.model_call_details,
                            response_obj=self._model_call_details_view["async_complete_streaming_response"],
                            start_time=start_time,
                            end_time=end_time,
                        )
                    else:
                        await openMeterLogger.async_log_stream_event(  # [TODO]: move this to being an async log stream event function
                            kwargs=self.model_call_details,
                            response_obj=result,
                            start_time=start_time,
                            end_time=end_time,
                        )
                else:
                    await openMeterLogger.async_log_success_event(
                        kwargs=self.model_call_details,
                        response_obj=result,
                        start_time=start_time,
                        end_time=end_time,
                    )

            if isinstance(callback, CustomLogger):  # custom logger class
                from litellm.integrations.shadow_eval_logger import ShadowEvalLogger

                own_outcome: Final = await self._own_async_logging_hook_outcome(callback, result)
                payload_redacted: Final = callback.redact_standard_logging_payload_from_model_call_details(
                    model_call_details=self._custom_logger_success_details(callback, own_outcome)
                )
                model_call_details: Final[dict] = (
                    redacted_model_call_details_for_custom_logger(
                        model_call_details=payload_redacted, custom_logger=callback
                    )
                    if own_outcome is None
                    else payload_redacted
                )
                delivered_result: Final = (
                    fully_redacted_response_obj_for_custom_logger(result, callback)
                    if own_outcome is None
                    else own_outcome.result
                )
                if isinstance(callback, ShadowEvalLogger) and (not self.stream or delivers_final_stream_log):
                    await callback.async_log_success_event(
                        kwargs=model_call_details,
                        response_obj=model_call_details["async_complete_streaming_response"]
                        if self.stream
                        else delivered_result,
                        start_time=start_time,
                        end_time=end_time,
                        guardrail_snapshot=self.shadow_eval_request_snapshot,
                    )
                elif self.stream is True:
                    if delivers_final_stream_log:
                        await callback.async_log_success_event(
                            kwargs=model_call_details,
                            response_obj=model_call_details["async_complete_streaming_response"],
                            start_time=start_time,
                            end_time=end_time,
                        )
                    else:
                        await callback.async_log_stream_event(  # [TODO]: move this to being an async log stream event function
                            kwargs=model_call_details,
                            response_obj=delivered_result,
                            start_time=start_time,
                            end_time=end_time,
                        )
                else:
                    await callback.async_log_success_event(
                        kwargs=model_call_details,
                        response_obj=delivered_result,
                        start_time=start_time,
                        end_time=end_time,
                    )
            if callable(callback):  # custom logger functions
                global customLogger
                if customLogger is None:
                    customLogger = CustomLogger()  # rebind-ok: lazily built module logger
                if self.stream:
                    if delivers_final_stream_log:
                        await customLogger.async_log_event(
                            kwargs=self.model_call_details,
                            response_obj=self._model_call_details_view["async_complete_streaming_response"],
                            start_time=start_time,
                            end_time=end_time,
                            print_verbose=print_verbose,
                            callback_func=callback,
                        )
                else:
                    await customLogger.async_log_event(
                        kwargs=self.model_call_details,
                        response_obj=result,
                        start_time=start_time,
                        end_time=end_time,
                        print_verbose=print_verbose,
                        callback_func=callback,
                    )
            if callback == "dynamodb":
                global dynamoLogger
                if dynamoLogger is None:
                    dynamoLogger = DyanmoDBLogger()  # rebind-ok: lazily built module logger
                if self.stream:
                    if delivers_final_stream_log:
                        print_verbose("DynamoDB Logger: Got Stream Event - Completed Stream Response")
                        await dynamoLogger.async_log_event(
                            kwargs=self.model_call_details,
                            response_obj=self._model_call_details_view["async_complete_streaming_response"],
                            start_time=start_time,
                            end_time=end_time,
                            print_verbose=print_verbose,
                        )
                    else:
                        print_verbose("DynamoDB Logger: Got Stream Event - No complete stream response as yet")
                else:
                    await dynamoLogger.async_log_event(
                        kwargs=self.model_call_details,
                        response_obj=result,
                        start_time=start_time,
                        end_time=end_time,
                        print_verbose=print_verbose,
                    )
        except Exception:
            verbose_logger.error(
                "LiteLLM.LoggingError: [Non-Blocking] Exception occurred while success logging %s",
                traceback.format_exc(),
            )
            self._handle_callback_failure(callback=callback)

    def _handle_callback_failure(self, callback: object):
        """
        Handle callback logging failures by incrementing Prometheus metrics.

        Works for both sync and async contexts since Prometheus counter increment is synchronous.

        Args:
            callback: The callback that failed
        """
        try:
            callback_name: Final = self._get_callback_name(callback)

            all_callbacks: Final = litellm.logging_callback_manager.get_all_callbacks()

            for callback_obj in all_callbacks:
                if hasattr(callback_obj, "increment_callback_logging_failure"):
                    callback_obj.increment_callback_logging_failure(callback_name=callback_name)
                    break  # Only increment once

        except Exception as e:
            verbose_logger.debug("Error in _handle_callback_failure: %s", e)

    def build_failure_payload(self, exception: Exception, traceback_exception: str) -> None:
        self._failure_handler_helper_fn(exception, traceback_exception, estimate_prompt_tokens=False)

    def _failure_handler_helper_fn(
        self,
        exception: Exception,
        traceback_exception: str | None,
        start_time: datetime.datetime | None = None,
        end_time: datetime.datetime | None = None,
        *,
        estimate_prompt_tokens: bool = True,
    ) -> tuple[datetime.datetime, datetime.datetime]:
        if start_time is None:
            start_time = self.start_time
        if end_time is None:
            end_time = datetime.datetime.now()

        # on some exceptions, model_call_details is not always initialized, this ensures that we still log those exceptions
        if not hasattr(self, "model_call_details"):
            self.model_call_details = {}
        self._copy_logged_provider_to_litellm_params()
        self._label_prepared_failure_usage_with_served_tier()

        previous_exception: Final[object] = (
            self._failure_exception_ref()
            if self._failure_exception_ref is not None
            else self.model_call_details.get("exception")
        )
        if previous_exception is exception and self.model_call_details.get("standard_logging_object") is not None:
            self.model_call_details["exception"] = exception
            return start_time, self.model_call_details["end_time"]

        self.model_call_details["log_event_type"] = "failed_api_call"
        self.model_call_details["exception"] = exception
        try:
            self._failure_exception_ref = weakref.ref(exception)
        except TypeError:
            self._failure_exception_ref = None
        self.model_call_details["traceback_exception"] = (
            redact_string(traceback_exception) if isinstance(traceback_exception, str) else traceback_exception
        )
        self.model_call_details["end_time"] = end_time
        self.model_call_details.setdefault("original_response", None)
        # A failed call that keeps its result also has it as the original response, which redaction never replaces
        if self.failed_call_response is not None and should_redact_message_logging(self.model_call_details):
            self.model_call_details["original_response"] = REDACTED_BY_LITELLM
        # A stream interrupted mid-flight still billed the provider for the
        # chunks already delivered; the router stashes that recovered usage as
        # ``combined_usage_object`` and pre-computes its cost, so preserve it
        # here instead of zeroing the spend on an otherwise-failed request.
        if self.finalized_cost is not None:
            self.model_call_details["response_cost"] = self.finalized_cost.amount
        elif self.model_call_details.get("combined_usage_object") is None:
            self.model_call_details["response_cost"] = 0
        if estimate_prompt_tokens and self._should_estimate_failed_prompt():
            self.model_call_details[FAILED_PROMPT_TOKEN_ESTIMATE_KEY] = self._prompt_token_estimate()

        raised_exception: Final[object] = exception
        exception_headers: Final = (
            as_str_mapping(raised_exception.headers)
            if has_attributes(raised_exception, _ExceptionHeaders, "headers")
            else None
        )
        if isinstance(exception_headers, dict):
            self.model_call_details.setdefault("litellm_params", {})
            metadata: Final = require_attributes(
                require_attributes(self._model_call_details_view["litellm_params"], _ParamsLookup, "get").get(
                    "metadata", dict[str, object]()
                )
                or dict[str, object](),
                _MetadataUpdate,
                "update",
            )
            metadata.update(exception_headers)

        ## STANDARDIZED LOGGING PAYLOAD

        failure_payload: Final = get_standard_logging_object_payload(
            kwargs=self.model_call_details,
            init_response_obj={} if self.failed_call_response is None else self.failed_call_response,
            start_time=start_time,
            end_time=end_time,
            logging_obj=self,
            status="failure",
            error_str=redact_string(str(exception)),
            original_exception=exception,
            standard_built_in_tools_params=self.standard_built_in_tools_params,
        )
        self.model_call_details["standard_logging_object"] = (
            redacted_standard_logging_payload(
                failure_payload, keep_mcp_tool_call=keeps_mcp_tool_arguments(self.standard_callback_dynamic_params)
            )
            if failure_payload is not None and should_redact_message_logging(self.model_call_details)
            else failure_payload
        )
        self.model_call_details = call_details_for_callbacks(self.model_call_details)
        return start_time, end_time

    def _failure_details_for_custom_logger(
        self, custom_logger: CustomLogger
    ) -> dict[str, object]:  # mutable-ok: legacy loggers take the call details as a dict
        details: Final = redacted_model_call_details_for_custom_logger(
            custom_logger.redact_standard_logging_payload_from_model_call_details(self.model_call_details),
            custom_logger,
        )
        opted_out: Final = getattr(custom_logger, "turn_off_message_logging", False) or opted_out_of_message_logging(
            custom_logger
        )
        if self.failed_call_response is None or not opted_out:
            return details
        return {**details, "original_response": REDACTED_BY_LITELLM}

    def _label_prepared_failure_usage_with_served_tier(self) -> None:
        prepared: Final = self.prepared_cost
        if prepared is None or self.model_call_details.get("combined_usage_object") is not prepared.usage:
            return
        self.model_call_details["combined_usage_object"] = usage_with_service_tier(
            prepared.usage, prepared.served_service_tier
        )

    def _should_estimate_failed_prompt(self) -> bool:
        return (
            self._model_call_details_view.get("call_type") in _CHAT_CALL_TYPES
            and not isinstance(self.model_call_details.get("combined_usage_object"), Usage)
            and self._failure_callbacks_want_prompt_token_estimate()
        )

    def _failure_callbacks_want_prompt_token_estimate(self) -> bool:
        callbacks: Final = (
            *(self.dynamic_failure_callbacks or ()),
            *(self.dynamic_async_failure_callbacks or ()),
            *litellm.callbacks,
            *litellm.logging_callback_manager.get_failure_callbacks(),
        )
        return any(isinstance(cb, CustomLogger) and cb.wants_failed_prompt_token_estimate for cb in callbacks)

    def _prompt_token_estimate(self) -> int | None:
        from litellm.litellm_core_utils.token_counter import has_only_text_content

        messages: Final = self.messages
        if litellm.disable_token_counter or not messages:
            return None
        try:
            if not has_only_text_content(messages):
                return None
            return get_token_counter_new()(model=self.model, messages=messages, use_default_image_token_count=True)
        except (ValueError, TypeError, LookupError, AttributeError, RuntimeError, OSError):
            return None

    async def _offloaded_prompt_token_estimate(self) -> int | None:
        from litellm.litellm_core_utils.token_counter import offload_token_count

        try:
            return await offload_token_count(self._prompt_token_estimate)()
        except (RuntimeError, OSError):
            return None

    async def special_failure_handlers(self, exception: Exception):
        """
        Custom events, emitted for specific failures.

        Currently just for router model group rate limit error
        """
        from litellm.types.router import RouterErrors

        litellm_params: Final[dict] = self.model_call_details.get("litellm_params") or {}
        metadata: Final = litellm_params.get("metadata") or {}

        ## BASE CASE ## check if rate limit error for model group size 1
        is_base_case = False
        if metadata.get("model_group_size") is not None:
            model_group_size: Final = metadata.get("model_group_size")
            if isinstance(model_group_size, int) and model_group_size == 1:
                is_base_case = True
        ## check if special error ##
        if RouterErrors.no_deployments_available.value not in str(exception) and is_base_case is False:
            return

        ## get original model group ##

        model_group: Final = metadata.get("model_group") or None
        callback_kwargs: Final = {**self._model_call_details_view, "exception": exception}
        for callback in litellm._async_failure_callback:
            if isinstance(callback, CustomLogger):  # custom logger class
                await callback.log_model_group_rate_limit_error(
                    exception=exception,
                    original_model_group=model_group,
                    kwargs=callback_kwargs,
                )

    def _is_pass_through_call(self) -> bool:
        return self.call_type in (CallTypes.pass_through.value,)

    def claim_v2_failure(self, eligible: bool) -> bool:
        if not eligible or self.v2_failure_delivered:
            return False
        self.v2_failure_delivered = True
        return True

    @contextmanager
    def _failure_logging_context(self) -> Generator[None]:
        self._active_failure_handlers += 1
        try:
            yield
        finally:
            self._active_failure_handlers -= 1
            failure: Final[object] = self.model_call_details.get("exception")
            if (
                self._active_failure_handlers == 0
                and isinstance(failure, BaseException)
                and failure.__traceback__ is not None
            ):
                self.model_call_details = {
                    key: value for key, value in self._model_call_details_view.items() if key != "exception"
                }

    def failure_handler(
        self,
        exception: Exception,
        traceback_exception: str,
        start_time: datetime.datetime | None = None,
        end_time: datetime.datetime | None = None,
        *,
        for_async_request: bool = False,
        async_handler_follows: bool = False,
    ) -> None:
        """Restores trace_id/session_id contextvars once this attempt's own failure
        logging (including any nested calls its callbacks trigger) is fully done.

        ``for_async_request`` marks the sync run of a failure whose async run also logs it, so a
        CustomLogger that gets ``async_log_failure_event`` from that async run skips its sync hook."""
        try:
            with (
                outside_first_output_deadline(),
                outside_mirrored_call(),
                self._parent_otel_span_anchored(),
                self._failure_logging_context(),
            ):
                return self._failure_handler_body(
                    exception=exception,
                    traceback_exception=traceback_exception,
                    start_time=start_time,
                    end_time=end_time,
                    for_async_request=for_async_request,
                    async_handler_follows=async_handler_follows,
                )
        finally:
            self._restore_correlation_context()

    def _failure_handler_body(
        self,
        exception: Exception,
        traceback_exception: str,
        start_time: datetime.datetime | None = None,
        end_time: datetime.datetime | None = None,
        for_async_request: bool = False,
        async_handler_follows: bool = False,
    ) -> None:
        verbose_logger.debug("Logging Details LiteLLM-Failure Call: %s", litellm.failure_callback)
        if not self.should_run_logging(event_type="sync_failure"):  # prevent double logging
            return
        litellm_params: Final = self._model_call_details_view.get("litellm_params", {})
        is_sync_request: Final = self.is_sync_litellm_request(require_attributes(litellm_params, _ParamsLookup, "get"))

        try:
            start_time, end_time = self._failure_handler_helper_fn(
                exception=exception,
                traceback_exception=traceback_exception,
                start_time=start_time,
                end_time=end_time,
                estimate_prompt_tokens=not for_async_request,
            )
            callbacks: Final = self.get_combined_callback_list(
                dynamic_success_callbacks=self.dynamic_failure_callbacks,
                global_callbacks=litellm.failure_callback,
            )

            result: object = None  # result sent to all loggers, init this to None incase it's not created

            result = _REDACTED_RESULT.validate_python(
                redact_message_input_output_from_logging(
                    model_call_details=(self.model_call_details if hasattr(self, "model_call_details") else {}),
                    result=result,
                )
            )
            self.mark_logging_complete(event_type="sync_failure")
            run: Final = _FailureRun(
                exception=exception,
                traceback_exception=traceback_exception,
                result=result,
                start_time=start_time,  # pyright: ignore[reportUnknownArgumentType]  # untyped failure helper
                end_time=end_time,  # pyright: ignore[reportUnknownArgumentType]  # untyped failure helper
                litellm_params=litellm_params,
                is_sync_request=is_sync_request,
                for_async_request=for_async_request,
            )
            _run_callbacks_sync(
                Hook.attempt_ended,
                callbacks,
                self.model_call_details,
                functools.partial(self._deliver_sync_failure, run),
                include_v2=self.claim_v2_failure(not (for_async_request or async_handler_follows)),
                owner=self,
                args=HookArgs(
                    request=self.model_call_details,
                    start_time=start_time,  # pyright: ignore[reportUnknownArgumentType]  # untyped failure helper
                    end_time=end_time,  # pyright: ignore[reportUnknownArgumentType]  # untyped failure helper
                    outcome=Outcome.failure,
                    logging_obj=self,
                ),
            )
        except Exception as e:
            verbose_logger.exception(
                "LiteLLM.LoggingError: [Non-Blocking] Exception occurred while failure logging %s", e
            )

    def _deliver_sync_failure(self, run: _FailureRun, callback: object, _kwargs: object) -> None:
        exception: Final = run.exception
        traceback_exception: Final = run.traceback_exception
        result: Final = run.result
        start_time: Final = run.start_time
        end_time: Final = run.end_time
        litellm_params: Final = run.litellm_params
        is_sync_request: Final = run.is_sync_request
        for_async_request: Final = run.for_async_request
        try:
            should_run: Final = self.should_run_callback(
                callback=callback,
                litellm_params=litellm_params,
                event_hook="failure_handler",
            )
            if not should_run:
                return
            if callback == "lunary" and lunaryLogger is not None:
                print_verbose("reaches lunary for logging error!")

                model: Final = self.model

                input: Final = logged_call_input(self.model_call_details)

                _type: Final = "embed" if self.call_type == CallTypes.embedding.value else "llm"

                lunaryLogger.log_event(
                    kwargs=self.model_call_details,
                    type=_type,
                    event="error",
                    user_id=self._model_call_details_view.get("user", "default"),
                    model=model,
                    input=input,
                    error=traceback_exception,
                    run_id=self.litellm_call_id,
                    start_time=start_time,
                    end_time=end_time,
                    print_verbose=print_verbose,
                )
            if callback == "sentry":
                print_verbose("sending exception to sentry")
                if capture_exception:
                    capture_exception(exception)
                else:
                    print_verbose(f"capture exception not initialized: {capture_exception}")
            if callable(callback):  # custom logger functions
                global customLogger
                if customLogger is None:
                    customLogger = CustomLogger()  # rebind-ok: lazily built module logger
                customLogger.log_event(
                    kwargs=self.model_call_details,
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                    print_verbose=print_verbose,
                    callback_func=callback,
                )
            if (
                isinstance(callback, CustomLogger)
                and is_sync_request
                and self.call_type != CallTypes.pass_through.value
                and not (for_async_request and self._async_handler_logs_to(callback))
            ):  # custom logger class
                callback.log_failure_event(
                    start_time=start_time,
                    end_time=end_time,
                    response_obj=result,
                    # An MCP tool's arguments and response are redacted for this logger, as in the async run
                    kwargs=self._failure_details_for_custom_logger(callback)
                    if self.call_type == CallTypes.call_mcp_tool.value
                    else self.model_call_details,
                )
            if callback == "langfuse":
                global langFuseLogger
                verbose_logger.debug("reaches langfuse for logging failure")
                kwargs = {}  # rebind-ok: each integration branch binds its own
                for k, v in self._model_call_details_view.items():
                    if k != "original_response":  # copy.deepcopy raises errors as this could be a coroutine
                        kwargs[k] = v
                # this only logs streaming once, complete_streaming_response exists i.e when stream ends
                langfuse_logger_to_use: Final = LangFuseHandler.get_langfuse_logger_for_request(
                    globalLangfuseLogger=langFuseLogger,
                    standard_callback_dynamic_params=self.standard_callback_dynamic_params,
                    in_memory_dynamic_logger_cache=in_memory_dynamic_logger_cache,
                )
                _response: Final = langfuse_logger_to_use.log_event_on_langfuse(
                    start_time=start_time,
                    end_time=end_time,
                    response_obj=None,
                    user_id=kwargs.get("user", None),
                    status_message=str(exception),
                    level="ERROR",
                    kwargs=kwargs,
                )
                if _response is not None and isinstance(_response, dict):
                    _trace_id: Final = _response.get("trace_id", None)
                    if _trace_id is not None:
                        in_memory_trace_id_cache.set_cache(
                            litellm_call_id=self.litellm_call_id,
                            service_name="langfuse",
                            trace_id=_trace_id,
                        )
            if callback == "traceloop":
                traceloopLogger.log_event(
                    start_time=start_time,
                    end_time=end_time,
                    response_obj=None,
                    user_id=self.model_call_details.get("user", None),
                    print_verbose=print_verbose,
                    status_message=str(exception),
                    level="ERROR",
                    kwargs=self.model_call_details,
                )
            if callback == "logfire" and logfireLogger is not None:
                verbose_logger.debug("reaches logfire for failure logging!")
                logfire_kwargs: Final[Mapping[str, object]] = {
                    # copy.deepcopy raises errors on original_response as this could be a coroutine
                    **{k: v for k, v in self._model_call_details_view.items() if k != "original_response"},
                    "exception": exception,
                }

                logfireLogger.log_event(
                    kwargs=logfire_kwargs,
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                    level=LogfireLevel.ERROR,
                    print_verbose=print_verbose,
                )

        except Exception as e:
            print_verbose(
                f"LiteLLM.LoggingError: [Non-Blocking] Exception occurred while failure logging with integrations {e}"
            )
            print_verbose(f"LiteLLM.Logging: is sentry capture exception initialized {capture_exception}")
            if capture_exception:  # log this error to sentry for debugging
                capture_exception(e)

    async def async_failure_handler(
        self,
        exception: Exception,
        traceback_exception: str,
        start_time: datetime.datetime | None = None,
        end_time: datetime.datetime | None = None,
    ) -> None:
        """Restores trace_id/session_id contextvars once this attempt's own failure
        logging (including any nested calls its callbacks trigger) is fully done."""
        try:
            with outside_mirrored_call(), self._parent_otel_span_anchored(), self._failure_logging_context():
                return await self._async_failure_handler_body(
                    exception=exception,
                    traceback_exception=traceback_exception,
                    start_time=start_time,
                    end_time=end_time,
                )
        finally:
            self._restore_correlation_context()

    async def _async_failure_handler_body(
        self,
        exception: Exception,
        traceback_exception: str,
        start_time: datetime.datetime | None = None,
        end_time: datetime.datetime | None = None,
    ) -> None:
        """
        Implementing async callbacks, to handle asyncio event loop issues when custom integrations need to use async functions.
        """
        if self.baseline_cache_context is not None:
            await self.invalidate_baseline_cache_estimate("failed_request")
        await self.special_failure_handlers(exception=exception)
        if not self.should_run_logging(event_type="async_failure"):  # prevent double logging
            await self._log_failed_attempt(exception, traceback_exception, start_time, end_time)
            return
        start_time, end_time = self._failure_handler_helper_fn(
            exception=exception,
            traceback_exception=traceback_exception,
            start_time=start_time,
            end_time=end_time,
            estimate_prompt_tokens=False,
        )
        if self._should_estimate_failed_prompt():
            self.model_call_details[FAILED_PROMPT_TOKEN_ESTIMATE_KEY] = await self._offloaded_prompt_token_estimate()
        if self._on_failure_payload_built is not None:
            self._on_failure_payload_built()
        callbacks: Final = self._async_failure_callbacks()

        self._stash_failure_logged = True
        self.mark_logging_complete(event_type="async_failure")
        await _deliver_attempt_ended(
            callbacks,
            self.model_call_details,
            functools.partial(
                self._deliver_async_failure,
                start_time,  # pyright: ignore[reportUnknownArgumentType]  # untyped failure helper
                end_time,  # pyright: ignore[reportUnknownArgumentType]  # untyped failure helper
            ),
            self.claim_v2_failure(True),
            self,
            HookArgs(
                request=self.model_call_details,
                start_time=start_time,  # pyright: ignore[reportUnknownArgumentType]  # untyped failure helper
                end_time=end_time,  # pyright: ignore[reportUnknownArgumentType]  # untyped failure helper
                outcome=Outcome.failure,
                logging_obj=self,
            ),
        )
        await flush_post_call_redis_batches()

    async def _deliver_async_failure(
        self,
        start_time: datetime.datetime,
        end_time: datetime.datetime | None,
        callback: object,
        _kwargs: object,
    ) -> None:
        result: Final = None  # result sent to all loggers, init this to None incase it's not created
        try:
            litellm_params: Final = self._model_call_details_view.get("litellm_params", {})
            should_run: Final = self.should_run_callback(
                callback=callback,
                litellm_params=litellm_params,
                event_hook="async_failure_handler",
            )
            if not should_run:
                return
            if isinstance(callback, CustomLogger):  # custom logger class
                await callback.async_log_failure_event(
                    kwargs=self._failure_details_for_custom_logger(callback),
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                )
            if callable(callback):  # custom logger functions
                global customLogger
                if customLogger is None:
                    customLogger = CustomLogger()  # rebind-ok: lazily built module logger
                await customLogger.async_log_event(
                    kwargs=self.model_call_details,
                    response_obj=result,
                    start_time=start_time,
                    end_time=end_time,
                    print_verbose=print_verbose,
                    callback_func=callback,
                )
        except Exception as e:
            verbose_logger.exception(
                "LiteLLM.LoggingError: [Non-Blocking] Exception occurred while failure                         logging %s\nCallback=%s",
                e,
                callback,
            )
            # Track callback logging failures in Prometheus
            self._handle_callback_failure(callback=callback)

    def get_trace_id(self, service_name: Literal["langfuse"]) -> str | None:
        """
        For the given service (e.g. langfuse), return the trace_id actually logged.

        Used for constructing the url in slack alerting.

        Returns:
            - str: The logged trace id
            - None: If trace id not yet emitted.
        """
        trace_id: str | None = None
        if service_name == "langfuse":
            trace_id = in_memory_trace_id_cache.get_cache(
                litellm_call_id=self.litellm_call_id, service_name=service_name
            )

        return trace_id

    _get_trace_id = get_trace_id

    def handle_sync_success_callbacks_for_async_calls(
        self,
        result: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
        cache_hit: bool | None = None,
    ) -> None:
        """
        Handles calling success callbacks for Async calls.

        Why: Some callbacks - `langfuse`, `s3` are sync callbacks. We need to call them in the executor.
        """
        if self._should_run_sync_callbacks_for_async_calls() is False or self._held_sync_success is not None:
            return
        if self._sync_success_waits_for_async_log_prepare():
            self._held_sync_success = _HeldSyncSuccess(result, start_time, end_time, cache_hit, _NO_REQUEST_SNAPSHOT)
            return
        if not self.claim_sync_success_log():
            return
        executor.submit(
            self.success_handler,
            result,
            start_time,
            end_time,
            cache_hit,
            for_async_request=True,
        )

    def _sync_success_waits_for_async_log_prepare(self) -> bool:
        async_callbacks: Final = self.get_combined_callback_list(
            self.dynamic_async_success_callbacks,
            litellm._async_success_callback,  # pyright: ignore[reportPrivateUsage]  # shared logging registry
        )
        return (
            not self.stream
            and self.model_call_details.get("has_logged_async_success") is not True
            and any(_reads_messages_before_masking(callback, self.call_type) for callback in async_callbacks)
        )

    def _snapshot_held_sync_success(self) -> None:
        held: Final = self._held_sync_success
        if held is None:
            return
        payload: Final[StandardLoggingPayload | None] = self.model_call_details.get("standard_logging_object")
        self._held_sync_success = _HeldSyncSuccess(
            result=_isolated_copy(held.result),
            start_time=held.start_time,
            end_time=held.end_time,
            cache_hit=held.cache_hit,
            request_snapshot=(
                MappingProxyType({"messages": _isolated_copy(self._model_call_details_view["messages"])})
                if "messages" in self._model_call_details_view
                else _NO_REQUEST_SNAPSHOT
            ),
            logging_payload=_isolated_copy(payload),
        )

    def release_held_sync_success(self) -> None:
        held: Final = self._held_sync_success
        self._held_sync_success = None
        if held is None or not self.claim_sync_success_log():
            return
        payload: Final[StandardLoggingPayload | None] = self.model_call_details.get("standard_logging_object")
        self._submit_held_sync_success(held, _held_logging_payload(held.logging_payload, payload))

    def _submit_held_sync_success(
        self, held: _HeldSyncSuccess, standard_logging_object: StandardLoggingPayload | None
    ) -> None:
        try:
            executor.submit(self._held_success_handler, held, standard_logging_object)
        except RuntimeError:
            copy_context().run(self._held_success_handler, held, standard_logging_object)

    def handle_sync_cache_hit_success_callbacks(
        self,
        result: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
        cache_hit: bool | None = None,
    ) -> None:
        if not self.claim_sync_success_log():
            return
        executor.submit(self.success_handler, result, start_time, end_time, cache_hit)

    def _custom_logger_success_details(
        self, callback: CustomLogger, own_outcome: _OwnHookOutcome | None
    ) -> dict[str, object]:  # mutable-ok: loggers take a dict
        if own_outcome is not None:
            return own_outcome.details
        if callback.exempt_from_message_redaction():
            return self._model_call_details_with_request_messages()
        return self.model_call_details

    def _model_call_details_with_request_messages(self) -> dict[str, object]:  # mutable-ok: loggers take a dict
        """The success-event payload with the request messages put back where `turn_off_message_logging`
        redacted them in place, for a callback that routes on the request and never logs it."""
        request_messages: Final = cast(object, self.messages)  # cast-ok: the request messages are only put back as-is
        standard_logging_object: Final = self.model_call_details.get("standard_logging_object")
        return {
            **self.model_call_details,
            "messages": request_messages,
            **(
                {"standard_logging_object": {**standard_logging_object, "messages": request_messages}}
                if isinstance(standard_logging_object, dict)
                else {}
            ),
        }

    def _get_completed_success_callbacks(
        self, *, asynchronous: bool
    ) -> tuple[str | Callable[..., object] | CustomLogger, ...]:
        sync_callbacks: Final = self.get_combined_callback_list(
            self.dynamic_success_callbacks, litellm.success_callback
        )
        async_callbacks: Final = self.get_combined_callback_list(
            self.dynamic_async_success_callbacks,
            litellm._async_success_callback,  # pyright: ignore[reportPrivateUsage]  # shared logging registry
        )
        legacy_sync_callbacks: Final = self._remove_internal_litellm_callbacks(
            self._remove_internal_custom_logger_callbacks(sync_callbacks)
        )
        selected: Final = async_callbacks if asynchronous else sync_callbacks
        other: Final = sync_callbacks if asynchronous else async_callbacks
        return tuple(
            callback
            for callback in self.get_combined_callback_list(selected, other)
            if (
                (
                    (
                        getattr(callback.async_log_success_event, "__func__", callback.async_log_success_event)
                        is not CustomLogger.async_log_success_event
                    )
                    == asynchronous
                    and (
                        asynchronous
                        or getattr(callback.log_success_event, "__func__", callback.log_success_event)
                        is not CustomLogger.log_success_event
                    )
                )
                if isinstance(callback, CustomLogger)
                else callback in selected
                and (
                    asynchronous
                    or (
                        callback not in async_callbacks
                        and callback in legacy_sync_callbacks
                        and not (isinstance(callback, str) and callback in INTERNAL_CALLBACK_NAMES)
                    )
                )
            )
        )

    def _should_run_sync_callbacks_for_async_calls(self) -> bool:
        """
        Returns:
            - bool: True if sync callbacks should be run for async calls. eg. `langfuse`, `s3`
        """
        if not self.stream:
            return bool(self._get_completed_success_callbacks(asynchronous=False))
        _combined_sync_callbacks: Final = self.get_combined_callback_list(
            dynamic_success_callbacks=self.dynamic_success_callbacks,
            global_callbacks=litellm.success_callback,
        )
        _filtered_success_callbacks = self._remove_internal_custom_logger_callbacks(_combined_sync_callbacks)
        _filtered_success_callbacks = self._remove_internal_litellm_callbacks(_filtered_success_callbacks)
        return any(
            not (isinstance(callback, str) and callback in INTERNAL_CALLBACK_NAMES)
            for callback in _filtered_success_callbacks  # pyright: ignore[reportUnknownVariableType]  # callback lists are untyped
        )

    def _should_run_sync_failure_callbacks_for_async_calls(self) -> bool:
        """
        Returns:
            - bool: True if sync failure callbacks should be run for async calls. eg. `langfuse`, `s3`

        Mirrors ``_should_run_sync_callbacks_for_async_calls`` but reads the failure
        callback lists. Gating the legacy sync ``failure_handler`` on the success lists
        would drop sync failure callbacks for any caller that configures only failure
        callbacks, so streaming errors would be logged nowhere.
        """
        _combined_sync_callbacks: Final = self.get_combined_callback_list(
            dynamic_success_callbacks=self.dynamic_failure_callbacks,
            global_callbacks=litellm.failure_callback,
        )
        _filtered_failure_callbacks = self._remove_internal_custom_logger_callbacks(_combined_sync_callbacks)
        _filtered_failure_callbacks = self._remove_internal_litellm_callbacks(_filtered_failure_callbacks)
        return len(_filtered_failure_callbacks) > 0

    def _without_replaced_global_callbacks(
        self, global_callbacks: Iterable[str | Callable[..., object] | CustomLogger]
    ) -> tuple[str | Callable[..., object] | CustomLogger, ...]:
        if not self.replaced_global_callback_keys:
            return tuple(global_callbacks)
        return tuple(
            litellm.logging_callback_manager.without_custom_logger_keys(
                global_callbacks, self.replaced_global_callback_keys
            )
        )

    def _async_success_callbacks(self) -> tuple[str | Callable[..., object] | CustomLogger, ...]:
        return tuple(
            self.get_combined_callback_list(
                dynamic_success_callbacks=self.dynamic_async_success_callbacks,
                global_callbacks=litellm._async_success_callback,
            )
        )

    def _async_failure_callbacks(self) -> tuple[str | Callable[..., object] | CustomLogger, ...]:
        return tuple(
            self.get_combined_callback_list(
                dynamic_success_callbacks=self.dynamic_async_failure_callbacks,
                global_callbacks=litellm._async_failure_callback,
            )
        )

    def get_combined_callback_list(
        self,
        dynamic_success_callbacks: list[str | Callable[..., object] | CustomLogger] | None,
        global_callbacks: list[str | Callable[..., object] | CustomLogger],
    ) -> list[str | Callable[..., object] | CustomLogger]:
        kept_global_callbacks: Final = self._without_replaced_global_callbacks(global_callbacks)
        if dynamic_success_callbacks is None:
            return list(kept_global_callbacks)
        return list(dict.fromkeys((*dynamic_success_callbacks, *kept_global_callbacks)))

    def _remove_internal_litellm_callbacks(self, callbacks: Sequence[object]) -> list[object]:
        """
        Creates a filtered list of callbacks, excluding internal LiteLLM callbacks.

        Args:
            callbacks: List of callback functions/strings to filter

        Returns:
            List of filtered callbacks with internal ones removed
        """
        filtered: Final = [cb for cb in callbacks if not self._is_internal_litellm_proxy_callback(cb)]

        verbose_logger.debug("Filtered callbacks: %s", filtered)
        return filtered

    def _get_callback_name(self, cb) -> str:
        """
        Helper to get the name of a callback function

        Args:
            cb: The callback object/function/string to get the name of

        Returns:
            The name of the callback
        """
        if isinstance(cb, str):
            return cb
        if hasattr(cb, "__name__"):
            return cb.__name__
        if hasattr(cb, "__func__"):
            return cb.__func__.__name__
        if hasattr(cb, "__class__"):
            return cb.__class__.__name__
        return str(cb)

    def _is_internal_litellm_proxy_callback(self, cb: object) -> bool:
        """Helper to check if a callback is internal"""
        INTERNAL_PREFIXES: Final = [
            "_PROXY",
            "_service_logger.ServiceLogging",
            "sync_deployment_callback_on_success",
        ]
        if isinstance(cb, str):
            return False

        if not callable(cb):
            return True

        cb_name: Final = self._get_callback_name(cb)
        return any(prefix in cb_name for prefix in INTERNAL_PREFIXES)

    def _async_handler_logs_to(self, logger: CustomLogger) -> bool:
        """True when the async failure run of this call hands ``logger`` its own ``async_log_failure_event``."""
        if type(logger).async_log_failure_event is CustomLogger.async_log_failure_event:  # pyright: ignore[reportUnknownMemberType]  # CustomLogger's hook signatures are untyped
            return False
        return logger in (self.dynamic_async_failure_callbacks or []) or logger in litellm._async_failure_callback  # pyright: ignore[reportUnknownMemberType, reportPrivateUsage]  # callback lists are untyped and have no public accessor

    def _remove_internal_custom_logger_callbacks(self, callbacks: Sequence[object]) -> list[object]:
        """
        Removes internal custom logger callbacks from the list.
        """
        _new_callbacks: Final[list[object]] = []
        for _c in callbacks:
            if (
                isinstance(_c, CustomLogger)
                or isinstance(_c, str)
                and _c in litellm._known_custom_logger_compatible_callbacks
            ):
                continue
            _new_callbacks.append(_c)
        return _new_callbacks

    def _get_assembled_streaming_response(
        self,
        result: ModelResponse | TextCompletionResponse | ModelResponseStream | ResponseCompletedEvent | object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
        is_async: bool,
        streaming_chunks: list[object],
    ) -> (
        ModelResponse
        | TextCompletionResponse
        | ResponsesAPIResponse
        | InteractionsAPIResponse
        | TranscriptionResponse
        | ImageResponse
        | None
    ):
        if self.stream is not True:
            return None
        if isinstance(result, (ModelResponse, TextCompletionResponse, TranscriptionResponse, ImageResponse)):
            return result
        elif isinstance(
            result,
            (ResponseCompletedEvent, ResponseIncompleteEvent, ResponseFailedEvent),
        ):
            ## return unified Usage object
            if isinstance(result.response.usage, ResponseAPIUsage):
                set_response_cost_in_hidden_params(
                    result.response,
                    provider_reported_usage_cost(
                        result.response.usage, self.model_call_details.get("custom_llm_provider")
                    ),
                )
                transformed_usage: Final = ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(
                    result.response.usage
                )
                # Set as dict instead of Usage object so model_dump() serializes it correctly
                setattr(
                    result.response,
                    "usage",
                    (
                        transformed_usage.model_dump()
                        if hasattr(transformed_usage, "model_dump")
                        else dict(transformed_usage)
                    ),
                )
            return result.response
        elif isinstance(result, InteractionsAPIStreamingResponse):
            return self.assemble_completed_interaction_response(result)
        else:
            return None

    @staticmethod
    def assemble_completed_interaction_response(
        result: InteractionsAPIStreamingResponse,
    ) -> InteractionsAPIResponse | None:
        """
        The Interactions API streaming iterator hands the terminal event to the
        success handlers: ``interaction.completed`` may carry the full
        interaction object, or the final chunk may carry ``status="completed"``
        and usage on the chunk itself. Build the equivalent non-streaming
        response so cost calculation and spend tracking see one shape.
        """
        completed: Final = (
            InteractionsAPIResponse.model_validate(result.interaction)
            if result.event_type in COMPLETED_INTERACTION_EVENT_TYPES and result.interaction is not None
            else InteractionsAPIResponse.model_validate(
                result.model_dump(
                    exclude={
                        "event_type",
                        "delta",
                        "index",
                        "step",
                        "interaction_id",
                        "interaction",
                    }
                )
            )
            if result.status == "completed"
            else None
        )
        if completed is not None and "generated_audio_outputs" in result.hidden_params:
            completed.hidden_params = {
                **completed.hidden_params,
                "generated_audio_outputs": result.hidden_params["generated_audio_outputs"],
            }
        return completed

    def record_streamed_anthropic_message_id(self, message_id: str) -> None:
        self.streamed_anthropic_message_id = message_id

    def record_served_agentic_follow_up(self) -> None:
        """This call served an agentic follow-up's reply, so its own spend row is keyed by its upstream reply."""
        self.served_agentic_follow_up = True

    def record_bridged_model_response(self, response: ModelResponse) -> None:
        """The chat completion a /v1/messages response was translated from.

        The Anthropic shape served to the caller has no field for reasoning tokens, so the spend
        row is built from this response rather than re-parsed from the served body."""
        self.bridged_model_response = response

    def record_bridged_provider_headers(self, headers: Mapping[str, object]) -> None:
        self.bridged_provider_headers = headers

    def record_success_logged_by_inner_completion(self, response_cost: object) -> None:
        self.success_logged_by_inner_completion = True
        self.mark_logging_complete(event_type="sync_success")
        self.mark_logging_complete(event_type="async_success")
        if isinstance(response_cost, (int, float)):
            self.model_call_details["response_cost"] = response_cost

    def record_cached_model_prefix(self, model_prefix: str) -> None:
        self.cached_model_prefix = model_prefix

    def record_bridged_chat_request(
        self, optional_params: Mapping[str, object], litellm_params: Mapping[str, object]
    ) -> None:
        self.bridged_chat_request = BridgedChatRequest(
            MappingProxyType(dict(optional_params)), MappingProxyType(dict(litellm_params))
        )

    def record_bridged_tool_names(self, tools_by_sent_name: Mapping[str, BridgedTool]) -> None:
        self.bridged_tools = dict(tools_by_sent_name)
        self._log_bridged_tool_names()

    def _log_bridged_tool_names(self) -> None:
        if not self.bridged_tools:
            self.model_call_details.pop(BRIDGED_TOOL_NAMES_KWARG, None)
            return
        self.model_call_details[BRIDGED_TOOL_NAMES_KWARG] = BridgedToolNames(tuple(self.bridged_tools.items()))

    def record_bridged_responses_api_response(self, response: ResponsesAPIResponse) -> None:
        self.record_bridged_model_response(self._translate_responses_api_response_to_model_response(response))

    def billable_result(self, result: object) -> object:
        """The response the cost calculator prices: a /v1/messages body served through the chat
        bridge is replaced by the ModelResponse its spend row is built from, a native one is only
        converted when its provider reports the cost the bill is read from, anything else is
        priced as is."""
        served: Final[object] = result
        call_type: Final[object] = getattr(self, "call_type", None)
        if not isinstance(result, dict):
            return served
        if self.bridged_model_response is not None:
            return self._anthropic_messages_logged_response(result=served)
        if call_type != CallTypes.anthropic_messages.value:
            return served
        if not reports_native_messages_cost(self.model_call_details.get("custom_llm_provider")):
            return self._served_with_requested_speed(result=served)
        return self._anthropic_messages_logged_response(result=served)

    def _served_with_requested_speed(self, result: object) -> object:
        """A native /v1/messages body priced as served bills the speed the client asked for when its
        usage block reports none, the same speed its spend row is priced at."""
        body: Final = _SERVED_ANTHROPIC_BODY.validate_python(result)
        usage: Final = body.get("usage")
        requested: Final = _LITELLM_PARAMS.validate_python(getattr(self, "optional_params", None) or {}).get("speed")
        if not isinstance(requested, str) or not isinstance(usage, dict):
            return result
        reported: Final = _SERVED_ANTHROPIC_BODY.validate_python(usage)
        if isinstance(reported.get("speed"), str):
            return result
        return {**body, "usage": {**reported, "speed": requested}}

    def _anthropic_messages_logged_response(self, result: object) -> ModelResponse:
        """
        The ModelResponse a /v1/messages spend_logs row is built from.

        A streaming call bridged onto the Responses API is the one case where the `msg_` id the
        caller was served is minted locally rather than issued upstream, so it is absent from the
        response the row would otherwise be keyed on and has to be carried over here.
        """
        logged: Final = self._handle_anthropic_messages_response_logging(result=result)
        streamed_message_id: Final = self.streamed_anthropic_message_id
        if streamed_message_id is None:
            return logged
        keyed: Final = logged.model_copy(update={"id": streamed_message_id})
        if logged.id != streamed_message_id:
            set_hidden_params(keyed, {**(get_hidden_params(logged) or {}), "provider_response_id": logged.id})
        return keyed

    def record_native_messages_logging_override(self, response: Response, config: "AnthropicConfig | None") -> None:
        self._native_messages_logging_override = None if config is None else (response, config)

    def _handle_anthropic_messages_response_logging(self, result: object) -> ModelResponse:
        """
        Handles logging for Anthropic messages responses.

        Args:
            result: The response object from the model call

        Returns:
            The the response object from the model call

        - For Non-streaming responses, we need to transform the response to a ModelResponse object.
        - For streaming responses, anthropic_messages handler calls success_handler with a assembled ModelResponse.
        """
        import httpx

        if self.stream and isinstance(result, ModelResponse) or isinstance(result, ModelResponse):
            return result

        if isinstance(
            result,
            (
                FakeAnthropicMessagesStreamIterator,
                ResponseCompletedEvent,
                ResponseIncompleteEvent,
                ResponseFailedEvent,
            ),
        ):
            result = result.response
        if isinstance(result, ResponsesAPIResponse):
            bridged_request: Final = self.bridged_chat_request
            if bridged_request is not None:
                return self._bridged_chat_response(result, bridged_request)
            return self._translate_responses_api_response_to_model_response(result)

        raw_body: Final[object] = result
        served_body: Final = _LITELLM_PARAMS.validate_python(raw_body) if isinstance(result, dict) else None
        reported_cost: Final = native_messages_reported_cost(
            served_body.get("usage") if served_body is not None else None,
            self.model_call_details.get("custom_llm_provider"),
        )
        provider_response_id: Final = _provider_response_id(raw_body)
        bridged: Final = self.bridged_model_response
        if bridged is not None and isinstance(result, dict):
            return bridged if provider_response_id is None else bridged.model_copy(update={"id": provider_response_id})
        httpx_response: Final = self.model_call_details.get("httpx_response", None)
        if httpx_response and isinstance(httpx_response, httpx.Response):
            override: Final = self._native_messages_logging_override
            config: Final = (
                override[1] if override is not None and override[0] is httpx_response else litellm.AnthropicConfig()
            )
            result = config.transform_response(
                raw_response=httpx_response,
                model_response=litellm.ModelResponse(id=provider_response_id),
                model=self.model,
                messages=[],
                logging_obj=self,
                optional_params=self.optional_params or {},
                api_key="",
                request_data={},
                encoding=litellm.encoding,
                json_mode=False,
                litellm_params={},
            )
            if self.served_agentic_follow_up:
                return self._first_round_row(result, httpx_response)
        elif result is None:
            verbose_logger.warning("LiteLLM: the anthropic_messages stream assembled no response, logging an empty one")
            return litellm.ModelResponse(model=self.model)
        else:
            anthropic_body: Final = (
                served_body
                if served_body is not None
                else _SERVED_ANTHROPIC_BODY.validate_python(
                    result.model_dump() if isinstance(result, BaseModel) else result
                )
            )
            result = litellm.AnthropicConfig().transform_parsed_response(
                completion_response={"stop_sequence": None, **anthropic_body},
                raw_response=httpx.Response(
                    status_code=200,
                    headers={},
                ),
                model_response=litellm.ModelResponse(id=provider_response_id),
                json_mode=None,
                speed=self.optional_params.get("speed") if self.optional_params else None,
            )
        set_response_cost_in_hidden_params(result, reported_cost)
        return result

    def _first_round_row(self, reparsed: ModelResponse, upstream: Response) -> ModelResponse:
        body: Final = _LITELLM_PARAMS.validate_python(upstream.json())
        upstream_id: Final = _provider_response_id(body)
        row: Final = reparsed if upstream_id is None else reparsed.model_copy(update={"id": upstream_id})
        set_response_cost_in_hidden_params(
            row, native_messages_reported_cost(body.get("usage"), self.model_call_details.get("custom_llm_provider"))
        )
        return row

    def _translate_responses_api_response_to_model_response(
        self, result: ResponsesAPIResponse, request: BridgedChatRequest | None = None
    ) -> ModelResponse:
        """
        Convert a Responses API response into a ModelResponse for spend_logs.

        The proxy UI parses spend_log rows expecting chat-completion shape
        (response.choices[0].message); a raw ResponsesAPIResponse dump (output[...])
        would render as empty in the Logs tab. Translation also yields full
        choices/message detail downstream consumers can rely on.
        """
        from litellm.completion_extras.litellm_responses_transformation.transformation import (
            LiteLLMResponsesTransformationHandler,
            responses_provider_metadata,
        )

        served_id: Final = _provider_response_id(result)
        try:
            translated: Final = LiteLLMResponsesTransformationHandler().transform_response(
                model=self.model,
                raw_response=result,
                model_response=litellm.ModelResponse(id=served_id),
                logging_obj=self,
                request_data={},
                messages=[],
                optional_params={} if request is None else dict(request.optional_params),
                litellm_params={} if request is None else dict(request.litellm_params),
                encoding=litellm.encoding,
            )
            translated.id = served_id or translated.id
            return translated
        except Exception as e:
            verbose_logger.debug(
                "Responses API -> ModelResponse translation failed for "
                "anthropic_messages logging (%s); falling back to minimal "
                "usage-only ModelResponse to keep the spend_logs row.",
                str(e),
            )
            model_response: Final = litellm.ModelResponse(
                id=served_id, **responses_provider_metadata(result.model_extra)
            )
            model_response.model = self.model
            usage: Final = result.usage
            if usage is not None and ResponseAPILoggingUtils.is_response_api_usage(usage):
                setattr(
                    model_response,
                    "usage",
                    ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(usage),
                )
            return model_response

    def _handle_non_streaming_google_genai_generate_content_response_logging(self, result: object) -> ModelResponse:
        """
        Handles logging for Google GenAI generate content responses.
        """
        httpx_response: Final[Response | None] = self.model_call_details.get("httpx_response", None)
        if httpx_response is None:
            raise ValueError("Google GenAI Generate Content: httpx_response is None")
        return self._generate_content_model_response(
            require_attributes(_DECODED_BODY.validate_python(httpx_response.json()), dict[str, object], "get")
        )

    def _generate_content_model_response(
        self,
        body: dict[str, object],  # mutable-ok: the Gemini transformation takes a dict
    ) -> ModelResponse:
        import httpx

        model_response: Final = litellm.VertexGeminiConfig().transform_google_generate_content_to_openai_model_response(
            completion_response=body,
            model_response=ModelResponse(),
            model=self.model or "",
            logging_obj=self,
            raw_response=httpx.Response(status_code=200, headers={}),
            keeps_requested_audio_format=True,
        )
        set_response_cost_in_hidden_params(
            model_response,
            native_messages_reported_cost(
                body.get("usageMetadata"), self.model_call_details.get("custom_llm_provider")
            ),
        )
        return model_response

    def _handle_a2a_response_logging(self, result: object) -> object:
        """
        Handles logging for A2A (Agent-to-Agent) responses.

        Adds usage from model_call_details to the result if available.
        Uses Pydantic's model_copy to avoid modifying the original response.

        Args:
            result: The LiteLLMSendMessageResponse from the A2A call

        Returns:
            The response object with usage added if available
        """
        # Get usage from model_call_details (set by asend_message)
        usage: Final[Usage | None] = self.model_call_details.get("usage")
        if usage is None:
            return result

        # Deep copy result and add usage
        result_copy: Final = require_attributes(result, _A2AResponseCopier, "model_copy").model_copy(deep=True)
        result_copy.usage = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
        return result_copy


_SENSITIVE_KEYWORDS: Final = (
    "authorization",
    "token",
    "key",
    "secret",
    "vertex_credentials",
    "credentials",
    "password",
    "passwd",
)


def has_sensitive_keyword(key: str) -> bool:
    lowered: Final = key.lower()
    return any(keyword in lowered for keyword in _SENSITIVE_KEYWORDS)


def is_masked_value(value: object, unmasked_length: int = 4, number_of_asterisks: int = 4) -> bool:
    if not isinstance(value, str):
        return False
    shown: Final = unmasked_length // 2
    return value == "*****" or (
        len(value) == unmasked_length + number_of_asterisks and value[shown:-shown] == "*" * number_of_asterisks
    )


def get_masked_values(
    sensitive_object: Mapping[str, object],
    ignore_sensitive_values: bool = False,
    mask_all_values: bool = False,
    unmasked_length: int = 4,
    number_of_asterisks: int | None = 4,
    _depth: int = 0,
    _max_depth: int = 20,
) -> dict[str, object]:
    """
    Internal debugging helper function

    Masks the headers of the request sent from LiteLLM

    Args:
        masked_length: Optional length for the masked portion (number of *). If set, will use exactly this many *
                     regardless of original string length. The total length will be unmasked_length + masked_length.
    """

    def _mask_value(v: object) -> object:
        if isinstance(v, dict):
            typed_value: Final = cast(  # cast-ok: request values can contain arbitrary header keys
                dict[object, object], v
            )
            if _depth >= _max_depth:
                return v
            return get_masked_values(
                cast(dict[str, object], typed_value),  # cast-ok: preserve dynamic key behavior
                ignore_sensitive_values=ignore_sensitive_values,
                mask_all_values=mask_all_values,
                unmasked_length=unmasked_length,
                number_of_asterisks=number_of_asterisks,
                _depth=_depth + 1,
                _max_depth=_max_depth,
            )
        if not isinstance(v, str):
            return v
        if len(v) <= unmasked_length:
            return "*****"
        if number_of_asterisks is not None:
            return v[: unmasked_length // 2] + "*" * number_of_asterisks + v[-unmasked_length // 2 :]
        return v[: unmasked_length // 2] + "*" * (len(v) - unmasked_length) + v[-unmasked_length // 2 :]

    return {
        k: (v if ignore_sensitive_values or not has_sensitive_keyword(k) else _mask_value(v))
        for k, v in sensitive_object.items()
    }


_get_masked_values = get_masked_values


@lru_cache(maxsize=1)
def start_sentry(dsn: str) -> None:
    try:
        import sentry_sdk
    except ImportError:
        print_verbose("Package 'sentry_sdk' is missing. Installing it...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "sentry-sdk==2.21.0"])
        import sentry_sdk
    from litellm.litellm_core_utils.sentry_scrubbing import build_sentry_init_options

    sentry_sdk.init(**build_sentry_init_options({**os.environ, "SENTRY_DSN": dsn}))


def initialize_sentry() -> None:
    global sentry_sdk_instance, capture_exception, add_breadcrumb
    dsn: Final = os.environ.get("SENTRY_DSN")
    if not dsn:
        return
    start_sentry(dsn)
    import sentry_sdk

    sentry_sdk_instance = sentry_sdk  # rebind-ok: process-wide Sentry SDK handle read by every logging path
    capture_exception = sentry_sdk.capture_exception  # rebind-ok: process-wide Sentry SDK handle
    add_breadcrumb = sentry_sdk.add_breadcrumb  # rebind-ok: process-wide Sentry SDK handle


def set_callbacks(
    callback_list: Iterable[str | Callable[..., object] | CustomLogger],
    function_id: str | None = None,
) -> None:
    """
    Globally sets the callback client
    """
    global \
        slack_app, \
        alerts_channel, \
        traceloopLogger, \
        athinaLogger, \
        heliconeLogger, \
        lunaryLogger, \
        promptLayerLogger, \
        langFuseLogger, \
        customLogger, \
        weightsBiasesLogger, \
        logfireLogger, \
        dynamoLogger, \
        s3Logger, \
        dataDogLogger, \
        prometheusLogger, \
        greenscaleLogger, \
        openMeterLogger, \
        deepevalLogger

    try:
        for callback in callback_list:
            if callback == "sentry":
                initialize_sentry()
            elif callback == "slack":
                try:
                    from slack_bolt import App
                except ImportError:
                    print_verbose("Package 'slack_bolt' is missing. Installing it...")
                    subprocess.check_call([sys.executable, "-m", "pip", "install", "slack-bolt==1.30.0"])
                    from slack_bolt import App
                slack_app = App(
                    token=os.environ.get("SLACK_API_TOKEN"),
                    signing_secret=os.environ.get("SLACK_API_SECRET"),
                )
                alerts_channel = os.environ["SLACK_API_CHANNEL"]
                print_verbose(f"Initialized Slack App: {slack_app}")
            elif callback == "traceloop":
                traceloopLogger = TraceloopLogger()
            elif callback == "athina":
                athinaLogger = AthinaLogger()
                print_verbose("Initialized Athina Logger")
            elif callback == "helicone":
                heliconeLogger = HeliconeLogger()
            elif callback == "lunary":
                lunaryLogger = LunaryLogger()
            elif callback == "promptlayer":
                promptLayerLogger = PromptLayerLogger()
            elif callback == "langfuse":
                langFuseLogger = LangFuseLogger(langfuse_public_key=None, langfuse_secret=None, langfuse_host=None)
            elif callback == "openmeter":
                openMeterLogger = OpenMeterLogger()
            elif callback == "datadog":
                dataDogLogger = DataDogLogger()
            elif callback == "dynamodb":
                dynamoLogger = DyanmoDBLogger()
            elif callback == "s3":
                s3Logger = S3Logger()
            elif callback == "wandb":
                from litellm.integrations.weights_biases import WeightsBiasesLogger

                weightsBiasesLogger = WeightsBiasesLogger()
            elif callback == "logfire":
                logfireLogger = LogfireLogger()
            elif callback == "greenscale":
                greenscaleLogger = GreenscaleLogger()
                print_verbose("Initialized Greenscale Logger")
            elif callable(callback):
                customLogger = CustomLogger()
    except Exception as e:
        raise e


def build_custom_logger_compatible_class(
    logging_integration: str,
    internal_usage_cache: DualCache | None,
    llm_router: object,
    custom_logger_init_args: dict[str, object] | None = None,
) -> CustomLogger | None:
    custom_logger_init_args_value: Final[dict[str, object]] = custom_logger_init_args or {}
    if logging_integration == "agentops":  # Add AgentOps initialization
        _v2 = _maybe_construct_otel_v2("agentops", _in_memory_loggers)
        if _v2 is not None:
            return _v2
        for callback in _in_memory_loggers:
            if isinstance(callback, AgentOps):
                return callback

        agentops_logger: Final = AgentOps()
        _in_memory_loggers.append(agentops_logger)
        return agentops_logger
    elif logging_integration == "lago":
        for callback in _in_memory_loggers:
            if isinstance(callback, LagoLogger):
                return callback

        lago_logger: Final = LagoLogger()
        _in_memory_loggers.append(lago_logger)
        return lago_logger
    elif logging_integration == "openmeter":
        for callback in _in_memory_loggers:
            if isinstance(callback, OpenMeterLogger):
                return callback

        _openmeter_logger: Final = OpenMeterLogger()
        _in_memory_loggers.append(_openmeter_logger)
        return _openmeter_logger
    elif logging_integration == "posthog":
        for callback in _in_memory_loggers:
            if isinstance(callback, PostHogLogger):
                return callback

        _posthog_logger: Final = PostHogLogger()
        _in_memory_loggers.append(_posthog_logger)
        return _posthog_logger
    elif logging_integration == "braintrust":
        from litellm.integrations.braintrust_logging import BraintrustLogger

        for callback in _in_memory_loggers:
            if isinstance(callback, BraintrustLogger):
                return callback

        braintrust_logger: Final = BraintrustLogger()
        _in_memory_loggers.append(braintrust_logger)
        return braintrust_logger
    elif logging_integration == "langsmith":
        for callback in _in_memory_loggers:
            if isinstance(callback, LangsmithLogger):
                return callback

        _langsmith_logger: Final = LangsmithLogger()
        _in_memory_loggers.append(_langsmith_logger)
        return _langsmith_logger
    elif logging_integration == "argilla":
        for callback in _in_memory_loggers:
            if isinstance(callback, ArgillaLogger):
                return callback

        _argilla_logger: Final = ArgillaLogger()
        _in_memory_loggers.append(_argilla_logger)
        return _argilla_logger
    elif logging_integration == "literalai":
        for callback in _in_memory_loggers:
            if isinstance(callback, LiteralAILogger):
                return callback

        _literalai_logger: Final = LiteralAILogger()
        _in_memory_loggers.append(_literalai_logger)
        return _literalai_logger
    elif logging_integration == "litellm_agent":
        for callback in _in_memory_loggers:
            if isinstance(callback, LiteLLMAgentModelResolver):
                return callback

        _litellm_agent_resolver: Final = LiteLLMAgentModelResolver()
        _in_memory_loggers.append(_litellm_agent_resolver)
        return _litellm_agent_resolver
    elif logging_integration == "prometheus":
        PrometheusLogger: Final = _get_cached_prometheus_logger()

        for callback in _in_memory_loggers:
            if isinstance(callback, PrometheusLogger):
                return callback

        _prometheus_logger: Final = PrometheusLogger()
        _in_memory_loggers.append(_prometheus_logger)
        return _prometheus_logger
    elif logging_integration == "datadog":
        # Check if team-scoped credentials are provided
        _dd_api_key: Final = custom_logger_init_args_value.get("dd_api_key")
        _dd_site: Final = custom_logger_init_args_value.get("dd_site")
        _dd_agent_host: Final = custom_logger_init_args_value.get("dd_agent_host")
        _dd_agent_port: Final = custom_logger_init_args_value.get("dd_agent_port")

        if _dd_api_key or _dd_site or _dd_agent_host:
            # Team-scoped credentials: use DynamicLoggingCache for per-credential isolation
            from litellm.integrations.datadog.datadog_team_handler import (
                DataDogHandler,
            )

            return DataDogHandler.get_datadog_logger_for_request(
                standard_callback_dynamic_params=cast(  # cast-ok: callback options come from dynamic config
                    StandardCallbackDynamicParams, custom_logger_init_args_value
                ),
                in_memory_dynamic_logger_cache=in_memory_dynamic_logger_cache,
            )

        # Global (env-var based): reuse cached instance
        for callback in _in_memory_loggers:
            if isinstance(callback, DataDogLogger):
                return callback

        _datadog_logger: Final = DataDogLogger()
        _in_memory_loggers.append(_datadog_logger)
        return _datadog_logger
    elif logging_integration == "datadog_metrics":
        for callback in _in_memory_loggers:
            if isinstance(callback, DatadogMetricsLogger):
                return callback

        _datadog_metrics_logger: Final = DatadogMetricsLogger()
        _in_memory_loggers.append(_datadog_metrics_logger)
        return _datadog_metrics_logger
    elif logging_integration == "datadog_llm_observability":
        _datadog_llm_obs_logger: Final = DataDogLLMObsLogger()
        _in_memory_loggers.append(_datadog_llm_obs_logger)
        return _datadog_llm_obs_logger
    elif logging_integration == "azure_sentinel":
        for callback in _in_memory_loggers:
            if isinstance(callback, AzureSentinelLogger):
                return callback

        _azure_sentinel_logger: Final = AzureSentinelLogger()
        _in_memory_loggers.append(_azure_sentinel_logger)
        return _azure_sentinel_logger
    elif logging_integration == "gcs_bucket":
        for callback in _in_memory_loggers:
            if isinstance(callback, GCSBucketLogger):
                return callback

        _gcs_bucket_logger: Final = GCSBucketLogger()
        _in_memory_loggers.append(_gcs_bucket_logger)
        return _gcs_bucket_logger
    elif logging_integration == "s3_v2":
        from litellm.integrations.s3_v2 import S3Logger as S3V2Logger

        for callback in _in_memory_loggers:
            if isinstance(callback, S3V2Logger):
                return callback

        _s3_v2_logger: Final = S3V2Logger()
        _in_memory_loggers.append(_s3_v2_logger)
        return _s3_v2_logger
    elif logging_integration == "clickhouse":
        for callback in _in_memory_loggers:
            if isinstance(callback, ClickHouseSpendLogger):
                return callback

        _clickhouse_spend_logger: Final = ClickHouseSpendLogger()
        _in_memory_loggers.append(_clickhouse_spend_logger)
        return _clickhouse_spend_logger
    elif logging_integration == "pointfive":
        for callback in _in_memory_loggers:
            if isinstance(callback, PointFiveLogger):
                return callback

        _pointfive_logger: Final = PointFiveLogger()
        _in_memory_loggers.append(_pointfive_logger)
        return _pointfive_logger
    elif logging_integration == "zerobus":
        for callback in _in_memory_loggers:
            if isinstance(callback, ZerobusLogger):
                return callback

        _zerobus_logger: Final = ZerobusLogger()
        _in_memory_loggers.append(_zerobus_logger)
        return _zerobus_logger
    elif logging_integration == "aws_sqs":
        for callback in _in_memory_loggers:
            if isinstance(callback, SQSLogger):
                return callback

        _aws_sqs_logger: Final = SQSLogger()
        _in_memory_loggers.append(_aws_sqs_logger)
        return _aws_sqs_logger
    elif logging_integration == "azure_storage":
        for callback in _in_memory_loggers:
            if isinstance(callback, AzureBlobStorageLogger):
                return callback

        _azure_storage_logger: Final = AzureBlobStorageLogger()
        _in_memory_loggers.append(_azure_storage_logger)
        return _azure_storage_logger
    elif logging_integration == "opik":
        for callback in _in_memory_loggers:
            if isinstance(callback, OpikLogger):
                return callback

        _opik_logger: Final = OpikLogger()
        _in_memory_loggers.append(_opik_logger)
        return _opik_logger
    elif logging_integration == "arize":
        _v2 = _maybe_construct_otel_v2("arize", _in_memory_loggers)
        if _v2 is not None:
            return _v2
        from litellm.integrations.opentelemetry import (
            OpenTelemetry,
            OpenTelemetryConfig,
        )

        arize_config: Final = ArizeLogger.get_arize_config()
        if arize_config.endpoint is None:
            raise ValueError(
                "No valid endpoint found for Arize, please set 'ARIZE_ENDPOINT' to your GRPC endpoint or 'ARIZE_HTTP_ENDPOINT' to your HTTP endpoint"
            )
        otel_config = OpenTelemetryConfig(
            exporter=arize_config.protocol,
            endpoint=arize_config.endpoint,
            service_name=arize_config.project_name,
        )

        os.environ["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] = (
            f"space_id={arize_config.space_key or arize_config.space_id},api_key={arize_config.api_key}"
        )
        for callback in _in_memory_loggers:
            if isinstance(callback, ArizeLogger) and callback.callback_name == "arize":
                return callback
        _arize_otel_logger: Final = ArizeLogger(config=otel_config, callback_name="arize")
        _in_memory_loggers.append(_arize_otel_logger)
        return _arize_otel_logger
    elif logging_integration == "arize_phoenix":
        _v2 = _maybe_construct_otel_v2("arize_phoenix", _in_memory_loggers)
        if _v2 is not None:
            return _v2
        from litellm.integrations.opentelemetry import (
            OpenTelemetry,
            OpenTelemetryConfig,
        )

        arize_phoenix_config: Final = ArizePhoenixLogger.get_arize_phoenix_config()
        otel_config = OpenTelemetryConfig(
            exporter=arize_phoenix_config.protocol,
            endpoint=arize_phoenix_config.endpoint,
            headers=arize_phoenix_config.otlp_auth_headers,
        )

        # auth can be disabled on local deployments of arize phoenix
        if arize_phoenix_config.otlp_auth_headers is not None:
            os.environ["OTEL_EXPORTER_OTLP_TRACES_HEADERS"] = arize_phoenix_config.otlp_auth_headers

        for callback in _in_memory_loggers:
            if isinstance(callback, ArizePhoenixLogger) and callback.callback_name == "arize_phoenix":
                return callback
        _arize_phoenix_otel_logger: Final = ArizePhoenixLogger(config=otel_config, callback_name="arize_phoenix")
        _in_memory_loggers.append(_arize_phoenix_otel_logger)
        return _arize_phoenix_otel_logger
    elif logging_integration == "levo":
        _v2 = _maybe_construct_otel_v2("levo", _in_memory_loggers)
        if _v2 is not None:
            return _v2
        from litellm.integrations.levo.levo import LevoLogger
        from litellm.integrations.opentelemetry import (
            OpenTelemetry,
            OpenTelemetryConfig,
        )

        levo_config: Final = LevoLogger.get_levo_config()
        otel_config = OpenTelemetryConfig(
            exporter=levo_config.protocol,
            endpoint=levo_config.endpoint,
            headers=levo_config.otlp_auth_headers,
        )

        # Check if LevoLogger instance already exists
        for callback in _in_memory_loggers:
            if isinstance(callback, LevoLogger) and callback.callback_name == "levo":
                return callback

        _levo_otel_logger: Final = LevoLogger(config=otel_config, callback_name="levo")
        _in_memory_loggers.append(_levo_otel_logger)
        return _levo_otel_logger
    elif logging_integration == "lens":
        from litellm.integrations.lens.sdk_callback import LensLogger, build_lens_logger

        for callback in _in_memory_loggers:
            if isinstance(callback, LensLogger):
                return callback
        lens_logger: Final = build_lens_logger(
            _get_custom_logger_settings_from_proxy_server(callback_name=logging_integration),  # pyright: ignore[reportUnknownArgumentType]  # legacy config reader leaves dict parameters untyped
        )
        if lens_logger is not None:
            _in_memory_loggers.append(lens_logger)
        return lens_logger
    elif logging_integration == "otel":
        # Gate the new typed V2 adapter behind LITELLM_OTEL_V2. When off,
        # the legacy 3,227-line god-class is used unchanged. The two are
        # never registered simultaneously — the dedup loop below treats
        # any module under ``litellm.integrations.otel`` or
        # ``litellm.integrations.opentelemetry`` as "the OTel callback".
        from litellm.integrations.otel.model.config import is_otel_v2_enabled

        if is_otel_v2_enabled():
            from litellm.integrations.otel.logger import OpenTelemetryV2, build_otel_v2_logger
            from litellm.integrations.otel.model.config import (
                OpenTelemetryV2Config,
                background_service_spans_from_yaml,
                otel_v2_yaml_settings,
                provider_model_as_request_model_from_yaml,
                server_span_metadata_keys_from_yaml,
            )

            yaml_setting: Final = background_service_spans_from_yaml((litellm.callback_settings or {}).get("otel"))
            yaml_server_span_keys: Final = server_span_metadata_keys_from_yaml(
                (litellm.callback_settings or {}).get("otel")
            )
            yaml_provider_model: Final = provider_model_as_request_model_from_yaml(
                (litellm.callback_settings or {}).get("otel")
            )
            for callback in _in_memory_loggers:
                if isinstance(callback, OpenTelemetryV2):
                    if yaml_provider_model is not None:
                        callback.config.provider_model_as_request_model = yaml_provider_model
                    if yaml_setting is not None:
                        callback.config.emit_background_service_spans = yaml_setting
                        callback.background_service_spans_db_override = None
                    if yaml_server_span_keys is not None:
                        callback.config.server_span_metadata_keys = yaml_server_span_keys
                    return callback
            otel_settings: Final = otel_v2_yaml_settings((litellm.callback_settings or {}).get("otel"))
            otel_logger_v2: Final = build_otel_v2_logger(
                config=OpenTelemetryV2Config.model_validate(dict(otel_settings)),
                settings=otel_settings,
                console_default=True,
            )
            _in_memory_loggers.append(otel_logger_v2)
            _maybe_auto_initialize_arize_phoenix(_in_memory_loggers)
            return otel_logger_v2

        from litellm.integrations.opentelemetry import OpenTelemetry

        for callback in _in_memory_loggers:
            if type(callback) is OpenTelemetry:
                return callback
        otel_logger: Final = OpenTelemetry(
            **_get_custom_logger_settings_from_proxy_server(callback_name=logging_integration)
        )
        _in_memory_loggers.append(otel_logger)

        # Auto-initialize Arize Phoenix if Phoenix env vars are configured
        # This allows users to get nested traces in both OTEL and Phoenix
        # by only specifying "otel" in callbacks
        _maybe_auto_initialize_arize_phoenix(_in_memory_loggers)

        return otel_logger

    elif logging_integration == "galileo":
        for callback in _in_memory_loggers:
            if isinstance(callback, GalileoObserve):
                return callback

        galileo_logger: Final = GalileoObserve()
        _in_memory_loggers.append(galileo_logger)
        return galileo_logger
    elif logging_integration == "cloudzero":
        from litellm.integrations.cloudzero.cloudzero import CloudZeroLogger

        for callback in _in_memory_loggers:
            if isinstance(callback, CloudZeroLogger):
                return callback
        cloudzero_logger: Final = CloudZeroLogger()
        _in_memory_loggers.append(cloudzero_logger)
        return cloudzero_logger
    elif logging_integration == "focus":
        from litellm.integrations.focus.focus_logger import FocusLogger

        for callback in _in_memory_loggers:
            if type(callback) is FocusLogger:  # exact match; exclude subclasses like VantageLogger
                return callback
        focus_logger: Final = FocusLogger()
        _in_memory_loggers.append(focus_logger)
        return focus_logger
    elif logging_integration == "mavvrik":
        from litellm.integrations.mavvrik_focus.mavvrik_focus_logger import (
            MavvrikFocusLogger,
        )

        for callback in _in_memory_loggers:
            if type(callback) is MavvrikFocusLogger:
                return callback
        mavvrik_focus_logger: Final = MavvrikFocusLogger()
        _in_memory_loggers.append(mavvrik_focus_logger)
        return mavvrik_focus_logger
    elif logging_integration == "vantage":
        from litellm.integrations.vantage.vantage_logger import VantageLogger

        for callback in _in_memory_loggers:
            if isinstance(callback, VantageLogger):
                return callback
        vantage_logger: Final = VantageLogger()
        _in_memory_loggers.append(vantage_logger)
        return vantage_logger
    elif logging_integration == "ternary":
        from litellm.integrations.ternary.ternary_logger import TernaryLogger

        for callback in _in_memory_loggers:
            if isinstance(callback, TernaryLogger):
                return callback
        ternary_logger: Final = TernaryLogger()
        _in_memory_loggers.append(ternary_logger)
        return ternary_logger
    elif logging_integration == "deepeval":
        for callback in _in_memory_loggers:
            if isinstance(callback, DeepEvalLogger):
                return callback
        deepeval_logger: Final = DeepEvalLogger()
        _in_memory_loggers.append(deepeval_logger)
        return deepeval_logger

    elif logging_integration == "logfire":
        if "LOGFIRE_TOKEN" not in os.environ:
            raise ValueError("LOGFIRE_TOKEN not found in environment variables")
        from litellm.integrations.opentelemetry import (
            OpenTelemetry,
            OpenTelemetryConfig,
        )

        logfire_base_url: Final = os.getenv("LOGFIRE_BASE_URL", "https://logfire-api.pydantic.dev")
        otel_config = OpenTelemetryConfig(
            exporter="otlp_http",
            endpoint=f"{logfire_base_url.rstrip('/')}/v1/traces",
            headers=f"Authorization={os.getenv('LOGFIRE_TOKEN')}",
        )
        for callback in _in_memory_loggers:
            # Use exact type check to avoid matching ArizePhoenixLogger (subclass)
            if type(callback) is OpenTelemetry:
                return callback
        _otel_logger = OpenTelemetry(config=otel_config)
        _in_memory_loggers.append(_otel_logger)
        return _otel_logger
    elif logging_integration == "dynamic_rate_limiter":
        from litellm.proxy.hooks.dynamic_rate_limiter import (
            PROXY_DynamicRateLimitHandler,
        )

        for callback in _in_memory_loggers:
            if isinstance(callback, PROXY_DynamicRateLimitHandler):
                return callback

        if internal_usage_cache is None:
            raise Exception(f"Internal Error: Cache cannot be empty - internal_usage_cache={internal_usage_cache}")

        dynamic_rate_limiter_obj: Final = PROXY_DynamicRateLimitHandler(internal_usage_cache=internal_usage_cache)

        if llm_router is not None and isinstance(llm_router, litellm.Router):
            dynamic_rate_limiter_obj.update_variables(llm_router=llm_router)
        _in_memory_loggers.append(dynamic_rate_limiter_obj)
        return dynamic_rate_limiter_obj
    elif logging_integration == "dynamic_rate_limiter_v3":
        from litellm.proxy.hooks.model_capacity_native import (
            native_dynamic_rate_limiter,
            registered_native_dynamic_rate_limiter,
        )

        if internal_usage_cache is not None:
            return native_dynamic_rate_limiter(internal_usage_cache, llm_router)  # pyright: ignore[reportReturnType]  # a native V2 callback takes the legacy entry's place

        registered_native: Final = registered_native_dynamic_rate_limiter()
        if registered_native is None:
            raise Exception(f"Internal Error: Cache cannot be empty - internal_usage_cache={internal_usage_cache}")
        return registered_native  # pyright: ignore[reportReturnType]  # a native V2 callback takes the legacy entry's place
    elif logging_integration == "langtrace":
        if "LANGTRACE_API_KEY" not in os.environ:
            raise ValueError("LANGTRACE_API_KEY not found in environment variables")
        _v2 = _maybe_construct_otel_v2("langtrace", _in_memory_loggers)
        if _v2 is not None:
            return _v2

        from litellm.integrations.opentelemetry import (
            OpenTelemetry,
            OpenTelemetryConfig,
        )

        otel_config = OpenTelemetryConfig(
            exporter="otlp_http",
            endpoint=langtrace_trace_endpoint(os.getenv("LANGTRACE_API_HOST")),
            headers=f"x-api-key={os.environ['LANGTRACE_API_KEY']}",
        )
        for callback in _in_memory_loggers:
            if isinstance(callback, OpenTelemetry) and callback.callback_name == "langtrace":
                return callback
        _otel_logger = OpenTelemetry(config=otel_config, callback_name="langtrace")
        _in_memory_loggers.append(_otel_logger)
        return _otel_logger

    elif logging_integration == "signoz":
        from litellm.integrations.otel.presets.signoz import (
            SIGNOZ_INGESTION_ENDPOINT_ENV,
        )

        _signoz_endpoint: Final = os.getenv(SIGNOZ_INGESTION_ENDPOINT_ENV)
        if not _signoz_endpoint:
            raise ValueError(f"{SIGNOZ_INGESTION_ENDPOINT_ENV} not found in environment variables")

        _signoz_v2: Final = _maybe_construct_otel_v2("signoz", _in_memory_loggers)
        if _signoz_v2 is not None:
            return _signoz_v2

        from litellm.integrations.opentelemetry import (
            OpenTelemetry,
            OpenTelemetryConfig,
        )

        _signoz_base: Final = _signoz_endpoint.rstrip("/")
        _signoz_key: Final = os.getenv("SIGNOZ_INGESTION_KEY")
        _signoz_config: Final = OpenTelemetryConfig(
            exporter="otlp_http",
            endpoint=(_signoz_base if _signoz_base.endswith("/v1/traces") else f"{_signoz_base}/v1/traces"),
            headers=(f"signoz-ingestion-key={_signoz_key}" if _signoz_key else None),
        )
        for callback in _in_memory_loggers:
            if isinstance(callback, OpenTelemetry) and callback.callback_name == "signoz":
                return callback
        _signoz_logger: Final = OpenTelemetry(config=_signoz_config, callback_name="signoz")
        _in_memory_loggers.append(_signoz_logger)
        return _signoz_logger

    elif logging_integration == "mixpanel":
        from litellm.integrations.otel.model.config import is_otel_v2_enabled

        if not is_otel_v2_enabled():
            raise ValueError("The 'mixpanel' callback requires OpenTelemetry v2 (set LITELLM_OTEL_V2=true)")

        return _maybe_construct_otel_v2("mixpanel", _in_memory_loggers)

    elif logging_integration == "mlflow":
        for callback in _in_memory_loggers:
            if isinstance(callback, MlflowLogger):
                return callback

        _mlflow_logger: Final = MlflowLogger()
        _in_memory_loggers.append(_mlflow_logger)
        return _mlflow_logger
    elif logging_integration == "langfuse":
        for callback in _in_memory_loggers:
            if isinstance(callback, LangfusePromptManagement):
                return callback

        langfuse_logger: Final = LangfusePromptManagement()
        _in_memory_loggers.append(langfuse_logger)
        return langfuse_logger
    elif logging_integration == "langfuse_otel":
        _v2 = _maybe_construct_otel_v2("langfuse_otel", _in_memory_loggers)
        if _v2 is not None:
            return _v2
        from litellm.integrations.langfuse.langfuse_otel import LangfuseOtelLogger

        for callback in _in_memory_loggers:
            if isinstance(callback, LangfuseOtelLogger) and callback.callback_name == "langfuse_otel":
                return callback
        # Allow LangfuseOtelLogger to initialize its own config safely
        # This prevents startup crashes if LANGFUSE keys are not in env (e.g. for dynamic usage)
        _otel_logger = LangfuseOtelLogger(config=None, callback_name="langfuse_otel")
        _in_memory_loggers.append(_otel_logger)
        return _otel_logger
    elif logging_integration == "weave_otel":
        _v2 = _maybe_construct_otel_v2("weave_otel", _in_memory_loggers)
        if _v2 is not None:
            return _v2
        from litellm.integrations.opentelemetry import OpenTelemetryConfig
        from litellm.integrations.weave.weave_otel import (
            WeaveOtelLogger,
            get_weave_otel_config,
        )

        weave_otel_config: Final = get_weave_otel_config()

        otel_config = OpenTelemetryConfig(
            exporter=weave_otel_config.protocol,
            endpoint=weave_otel_config.endpoint,
            headers=weave_otel_config.otlp_auth_headers,
        )

        for callback in _in_memory_loggers:
            if isinstance(callback, WeaveOtelLogger) and callback.callback_name == "weave_otel":
                return callback
        _otel_logger = WeaveOtelLogger(config=otel_config, callback_name="weave_otel")
        _in_memory_loggers.append(_otel_logger)
        return _otel_logger
    elif logging_integration == "pagerduty":
        pagerduty_loggers: Final = _enterprise_alerting_loggers()
        for callback in _in_memory_loggers:
            if isinstance(callback, pagerduty_loggers.pagerduty):
                return callback
        pagerduty_logger: Final = pagerduty_loggers.pagerduty(**custom_logger_init_args_value)
        _in_memory_loggers.append(pagerduty_logger)
        return pagerduty_logger
    elif logging_integration == "anthropic_cache_control_hook":
        for callback in _in_memory_loggers:
            if isinstance(callback, AnthropicCacheControlHook):
                return callback
        anthropic_cache_control_hook: Final = AnthropicCacheControlHook()
        _in_memory_loggers.append(anthropic_cache_control_hook)
        return anthropic_cache_control_hook
    elif logging_integration == "prefix_block_hashes":
        from litellm.integrations.prefix_block_hashes import PrefixBlockHashes

        for callback in _in_memory_loggers:
            if isinstance(callback, PrefixBlockHashes):
                return callback
        prefix_block_hashes: Final = PrefixBlockHashes()
        _in_memory_loggers.append(prefix_block_hashes)
        return prefix_block_hashes
    elif logging_integration == "vector_store_pre_call_hook":
        from litellm.integrations.vector_store_integrations.vector_store_pre_call_hook import (
            VectorStorePreCallHook,
        )

        for callback in _in_memory_loggers:
            if isinstance(callback, VectorStorePreCallHook):
                return callback
        vector_store_pre_call_hook: Final = VectorStorePreCallHook()
        _in_memory_loggers.append(vector_store_pre_call_hook)
        return vector_store_pre_call_hook
    elif logging_integration == "gcs_pubsub":
        for callback in _in_memory_loggers:
            if isinstance(callback, GcsPubSubLogger):
                return callback
        _gcs_pubsub_logger: Final = GcsPubSubLogger()
        _in_memory_loggers.append(_gcs_pubsub_logger)
        return _gcs_pubsub_logger
    elif logging_integration == "generic_api":
        for callback in _in_memory_loggers:
            if isinstance(callback, _GENERIC_API_LOGGER_CLS):
                return callback
        generic_api_logger: Final = GenericAPILogger()
        _in_memory_loggers.append(generic_api_logger)
        return generic_api_logger
    elif logging_integration == "resend_email":
        resend_email_loggers: Final = _enterprise_alerting_loggers()
        for callback in _in_memory_loggers:
            if isinstance(callback, resend_email_loggers.resend_email):
                return callback
        resend_email_logger: Final = resend_email_loggers.resend_email()
        _in_memory_loggers.append(resend_email_logger)
        return resend_email_logger
    elif logging_integration == "sendgrid_email":
        sendgrid_email_loggers: Final = _enterprise_alerting_loggers()
        for callback in _in_memory_loggers:
            if isinstance(callback, sendgrid_email_loggers.sendgrid_email):
                return callback
        sendgrid_email_logger: Final = sendgrid_email_loggers.sendgrid_email()
        _in_memory_loggers.append(sendgrid_email_logger)
        return sendgrid_email_logger
    elif logging_integration == "smtp_email":
        smtp_email_loggers: Final = _enterprise_alerting_loggers()
        for callback in _in_memory_loggers:
            if isinstance(callback, smtp_email_loggers.smtp_email):
                return callback
        smtp_email_logger: Final = smtp_email_loggers.smtp_email()
        _in_memory_loggers.append(smtp_email_logger)
        return smtp_email_logger
    elif logging_integration == "humanloop":
        for callback in _in_memory_loggers:
            if isinstance(callback, HumanloopLogger):
                return callback

        humanloop_logger: Final = HumanloopLogger()
        _in_memory_loggers.append(humanloop_logger)
        return humanloop_logger
    elif logging_integration == "dotprompt":
        for callback in _in_memory_loggers:
            if isinstance(callback, DotpromptManager):
                return callback

        dotprompt_logger: Final = DotpromptManager()
        _in_memory_loggers.append(dotprompt_logger)
        return dotprompt_logger
    elif logging_integration == "bitbucket":
        from litellm.integrations.bitbucket.bitbucket_prompt_manager import (
            BitBucketPromptManager,
        )

        for callback in _in_memory_loggers:
            if isinstance(callback, BitBucketPromptManager):
                return callback

        # Get global BitBucket config
        bitbucket_config: Final = (
            litellm.global_bitbucket_config if hasattr(litellm, "global_bitbucket_config") else None
        )
        if bitbucket_config is None:
            raise ValueError("BitBucket configuration not found. Please set litellm.global_bitbucket_config first.")

        bitbucket_logger: Final = BitBucketPromptManager(bitbucket_config=bitbucket_config)
        _in_memory_loggers.append(bitbucket_logger)
        return bitbucket_logger
    elif logging_integration == "gitlab":
        from litellm.integrations.gitlab.gitlab_prompt_manager import (
            GitLabPromptManager,
        )

        for callback in _in_memory_loggers:
            if isinstance(callback, GitLabPromptManager):
                return callback

        # Get global BitBucket config
        gitlab_config: Final = litellm.global_gitlab_config if hasattr(litellm, "global_gitlab_config") else None
        if gitlab_config is None:
            raise ValueError("Gitlab configuration not found. Please set litellm.global_gitlab_config first.")

        gitlab_logger: Final = GitLabPromptManager(gitlab_config=gitlab_config)
        _in_memory_loggers.append(gitlab_logger)
        return gitlab_logger
    elif logging_integration == "newrelic":
        if custom_logger_init_args_value.get("newrelic_api_key"):
            # Team-scoped credentials: per-team METRICS logger, isolated per
            # credential set via DynamicLoggingCache. The trace logger for
            # this name stays on the global path below.
            from litellm.integrations.newrelic.newrelic_team_handler import (
                NewRelicHandler,
            )

            return NewRelicHandler.get_newrelic_logger_for_request(
                standard_callback_dynamic_params=cast(  # cast-ok: callback options come from dynamic config
                    StandardCallbackDynamicParams, custom_logger_init_args_value
                ),
                in_memory_dynamic_logger_cache=in_memory_dynamic_logger_cache,
            )

        _v2 = _maybe_construct_otel_v2("newrelic", _in_memory_loggers)
        if _v2 is not None:
            return _v2
        for callback in _in_memory_loggers:
            if isinstance(callback, NewRelicLogger):
                return callback
        newrelic_logger: Final = NewRelicLogger()
        _in_memory_loggers.append(newrelic_logger)
        return newrelic_logger
    return None


def _init_custom_logger_compatible_class(
    logging_integration: str,
    internal_usage_cache: DualCache | None,
    llm_router: object,
    custom_logger_init_args: dict[str, object] | None = None,
    raise_import_errors: bool = False,
) -> CustomLogger | None:
    """
    Initialize a custom logger compatible class
    """
    try:
        return build_custom_logger_compatible_class(
            logging_integration,
            internal_usage_cache=internal_usage_cache,
            llm_router=llm_router,
            custom_logger_init_args=custom_logger_init_args,
        )
    except Exception as e:
        if raise_import_errors and isinstance(e, ImportError):
            raise ImportError(
                f"Could not build the '{logging_integration}' callback configured in litellm_settings: {e}"
            ) from e
        verbose_logger.exception("[Non-Blocking Error] Error initializing custom logger: %s", e)
        return None


def init_custom_logger_compatible_class_at_startup(
    callback: str,
    internal_usage_cache: DualCache | None,
    llm_router: object,
) -> CustomLogger | None:
    return _init_custom_logger_compatible_class(
        callback, internal_usage_cache=internal_usage_cache, llm_router=llm_router, raise_import_errors=True
    )


init_custom_logger_compatible_class: Final = _init_custom_logger_compatible_class


def _maybe_construct_otel_v2(callback_name: str, _in_memory_loggers: list[CustomLogger]) -> "OpenTelemetryV2 | None":
    """If ``LITELLM_OTEL_V2`` is on, build (or reuse) a single ``OpenTelemetryV2``
    instance configured via the preset for ``callback_name``.

    Returns ``None`` when V2 is off OR when there's no preset registered for
    ``callback_name`` — callers should then fall through to the legacy path.

    A logger built while another V2 logger is already registered keeps only the
    exporters its own preset contributed, whether or not the operator holds
    credentials for that backend and whether or not a destination is anchored: the
    registered logger owns operator delivery, so a copy of the operator's base OTLP
    exporters here would emit every LLM call a second time into the operator's sink.
    A preset that contributes no exporter of its own (a mapper over the operator's
    collector) keeps the base exporters, since it has nothing else to deliver through.
    A preset that needs operator credentials it cannot find is allowed to build only
    when it serves a key/team destination in that situation. Otherwise a preset that
    raises, or whose only ungated exporter is the default console placeholder, returns
    ``None``, so the caller falls through to the legacy path exactly as before V2
    landed. One that dropped its exporters instead stays on V2 and exports nowhere
    until a key/team destination appears: the proxy builds the operator's callback at
    startup, before any request has resolved a destination, and the legacy path there
    would post every non-team request to the backend keyless. That logger is reused by
    later calls as long as the preset would again build exporting nowhere; one that
    was degraded for a destination while the preset raises without one is not, since
    the degrade was justified by that destination alone.
    """
    from litellm.integrations.otel.model.config import is_otel_v2_enabled

    if not is_otel_v2_enabled():
        return None
    from litellm.integrations.otel.logger import OpenTelemetryV2, build_otel_v2_logger
    from litellm.integrations.otel.plumbing.context import destination_backends
    from litellm.integrations.otel.presets import PRESET_BY_CALLBACK

    preset_fn: Final = PRESET_BY_CALLBACK.get(callback_name)
    if preset_fn is None:
        return None
    serves_a_destination: Final = callback_name in destination_backends()
    has_v2_logger: Final = any(isinstance(callback, OpenTelemetryV2) for callback in _in_memory_loggers)
    carried: Final = serves_a_destination and has_v2_logger
    existing: Final = next(
        (
            callback
            for callback in _in_memory_loggers
            if isinstance(callback, OpenTelemetryV2) and callback.callback_name == callback_name
        ),
        None,
    )
    if existing is not None and (serves_a_destination or not _exports_nowhere(existing.config)):
        return existing
    try:
        built: Final = preset_fn(allow_missing_credentials=carried)
    except Exception:
        # If env vars are missing or the preset raises, defer to the legacy path
        # so customers get the same error story they had before V2 landed.
        return None
    if _is_credential_gated(built) and not carried and _only_the_placeholder_would_export(built):
        return None
    if existing is not None and _exports_nowhere(built):
        return existing
    config: Final = _only_the_presets_own_exporters(built, callback_name) if has_v2_logger else built
    if _exports_nowhere(config):
        verbose_logger.warning(
            "OTel V2: no operator credentials for '%s'; only key/team destinations will receive its traces",
            callback_name,
        )
    v2_logger: Final = build_otel_v2_logger(config=config, callback_name=callback_name)
    _in_memory_loggers.append(v2_logger)
    return v2_logger


def _exports_nowhere(config: "OpenTelemetryV2Config") -> bool:
    """Whether every exporter in ``config`` is waiting on credentials it never got."""
    return all(_is_gated(spec) for spec in config.exporters)


def _is_credential_gated(config: "OpenTelemetryV2Config") -> bool:
    """Whether the preset built without the operator's own credentials for its backend."""
    return any(_is_gated(spec) for spec in config.exporters)


def _only_the_placeholder_would_export(config: "OpenTelemetryV2Config") -> bool:
    """Whether every ungated exporter is the console placeholder ``_normalize`` folds in for an empty list."""
    from litellm.integrations.otel.presets.utils import is_unconfigured_placeholder

    ungated: Final = tuple(spec for spec in config.exporters if not _is_gated(spec))
    return bool(ungated) and all(is_unconfigured_placeholder(spec) for spec in ungated)


def _only_the_presets_own_exporters(config: "OpenTelemetryV2Config", callback_name: str) -> "OpenTelemetryV2Config":
    """A preset with no exporter of its own (Langtrace: a mapper over the operator's collector) keeps the base."""
    own: Final = [spec for spec in config.exporters if spec.owner == callback_name]
    return config.model_copy(update={"exporters": own}) if own else config


def _is_gated(spec: "ExporterSpec") -> bool:
    return spec.requires_headers and not spec.headers


def _maybe_auto_initialize_arize_phoenix(_in_memory_loggers: list[CustomLogger]) -> None:
    """
    Auto-initialize ArizePhoenixLogger when Phoenix env vars are detected.

    Called during ``otel`` callback setup so that users get nested traces in
    both their OTEL collector *and* Arize Phoenix by only listing ``"otel"``
    in ``callbacks``.  If no Phoenix env vars are set, this is a no-op.
    """
    phoenix_env_vars: Final = (
        "PHOENIX_API_KEY",
        "PHOENIX_COLLECTOR_HTTP_ENDPOINT",
        "PHOENIX_COLLECTOR_ENDPOINT",
    )
    if not any(os.environ.get(v) for v in phoenix_env_vars):
        return

    # Already registered — nothing to do
    if any(isinstance(cb, ArizePhoenixLogger) and cb.callback_name == "arize_phoenix" for cb in _in_memory_loggers):
        return

    try:
        from litellm.integrations.opentelemetry import OpenTelemetryConfig

        arize_phoenix_config: Final = ArizePhoenixLogger.get_arize_phoenix_config()
        otel_config: Final = OpenTelemetryConfig(
            exporter=arize_phoenix_config.protocol,
            endpoint=arize_phoenix_config.endpoint,
            headers=arize_phoenix_config.otlp_auth_headers,
        )
        phoenix_logger: Final = ArizePhoenixLogger(config=otel_config, callback_name="arize_phoenix")
        _in_memory_loggers.append(phoenix_logger)

        # Register as a litellm callback so it receives success/failure events
        litellm.logging_callback_manager.add_litellm_callback(phoenix_logger)

        verbose_logger.info(
            "Auto-initialized Arize Phoenix logger alongside otel (endpoint=%s)",
            arize_phoenix_config.endpoint,
        )
    except Exception as e:
        verbose_logger.warning("Failed to auto-initialize Arize Phoenix logger: %s", str(e))


def get_custom_logger_compatible_class(
    logging_integration: str,
) -> CustomLogger | None:
    try:
        if logging_integration == "lago":
            for callback in _in_memory_loggers:
                if isinstance(callback, LagoLogger):
                    return callback
        elif logging_integration == "openmeter":
            for callback in _in_memory_loggers:
                if isinstance(callback, OpenMeterLogger):
                    return callback
        elif logging_integration == "braintrust":
            from litellm.integrations.braintrust_logging import BraintrustLogger

            for callback in _in_memory_loggers:
                if isinstance(callback, BraintrustLogger):
                    return callback
        elif logging_integration == "galileo":
            for callback in _in_memory_loggers:
                if isinstance(callback, GalileoObserve):
                    return callback
        elif logging_integration == "cloudzero":
            from litellm.integrations.cloudzero.cloudzero import CloudZeroLogger

            for callback in _in_memory_loggers:
                if isinstance(callback, CloudZeroLogger):
                    return callback
        elif logging_integration == "focus":
            from litellm.integrations.focus.focus_logger import FocusLogger

            for callback in _in_memory_loggers:
                if type(callback) is FocusLogger:  # exact match; exclude subclasses like VantageLogger
                    return callback
        elif logging_integration == "vantage":
            from litellm.integrations.vantage.vantage_logger import VantageLogger

            for callback in _in_memory_loggers:
                if isinstance(callback, VantageLogger):
                    return callback
        elif logging_integration == "ternary":
            from litellm.integrations.ternary.ternary_logger import TernaryLogger

            for callback in _in_memory_loggers:
                if isinstance(callback, TernaryLogger):
                    return callback
        elif logging_integration == "deepeval":
            for callback in _in_memory_loggers:
                if isinstance(callback, DeepEvalLogger):
                    return callback
        elif logging_integration == "langsmith":
            for callback in _in_memory_loggers:
                if isinstance(callback, LangsmithLogger):
                    return callback
        elif logging_integration == "argilla":
            for callback in _in_memory_loggers:
                if isinstance(callback, ArgillaLogger):
                    return callback
        elif logging_integration == "literalai":
            for callback in _in_memory_loggers:
                if isinstance(callback, LiteralAILogger):
                    return callback
        elif logging_integration == "litellm_agent":
            for callback in _in_memory_loggers:
                if isinstance(callback, LiteLLMAgentModelResolver):
                    return callback
        elif logging_integration == "prometheus":
            PrometheusLogger: Final = _get_cached_prometheus_logger()
            for callback in _in_memory_loggers:
                if isinstance(callback, PrometheusLogger):
                    return callback
        elif logging_integration == "datadog":
            for callback in _in_memory_loggers:
                if isinstance(callback, DataDogLogger):
                    return callback
        elif logging_integration == "datadog_metrics":
            for callback in _in_memory_loggers:
                if isinstance(callback, DatadogMetricsLogger):
                    return callback
        elif logging_integration == "datadog_llm_observability":
            for callback in _in_memory_loggers:
                if isinstance(callback, DataDogLLMObsLogger):
                    return callback
        elif logging_integration == "azure_sentinel":
            for callback in _in_memory_loggers:
                if isinstance(callback, AzureSentinelLogger):
                    return callback
        elif logging_integration == "gcs_bucket":
            for callback in _in_memory_loggers:
                if isinstance(callback, GCSBucketLogger):
                    return callback
        elif logging_integration == "s3_v2":
            from litellm.integrations.s3_v2 import S3Logger as S3V2Logger

            for callback in _in_memory_loggers:
                if isinstance(callback, S3V2Logger):
                    return callback
        elif logging_integration == "clickhouse":
            for callback in _in_memory_loggers:
                if isinstance(callback, ClickHouseSpendLogger):
                    return callback
        elif logging_integration == "pointfive":
            for callback in _in_memory_loggers:
                if isinstance(callback, PointFiveLogger):
                    return callback
        elif logging_integration == "zerobus":
            for callback in _in_memory_loggers:
                if isinstance(callback, ZerobusLogger):
                    return callback
        elif logging_integration == "aws_sqs":
            for callback in _in_memory_loggers:
                if isinstance(callback, SQSLogger):
                    return callback
            _aws_sqs_logger: Final = SQSLogger()
            _in_memory_loggers.append(_aws_sqs_logger)
            return _aws_sqs_logger
        elif logging_integration == "azure_storage":
            for callback in _in_memory_loggers:
                if isinstance(callback, AzureBlobStorageLogger):
                    return callback
        elif logging_integration == "opik":
            for callback in _in_memory_loggers:
                if isinstance(callback, OpikLogger):
                    return callback
        elif logging_integration == "langfuse":
            for callback in _in_memory_loggers:
                if isinstance(callback, LangfusePromptManagement):
                    return callback
        elif logging_integration == "lens":
            from litellm.integrations.lens.sdk_callback import LensLogger

            for callback in _in_memory_loggers:
                if isinstance(callback, LensLogger):
                    return callback
        elif logging_integration == "otel":
            from litellm.integrations.opentelemetry import OpenTelemetry

            for callback in _in_memory_loggers:
                # Use exact type check to avoid matching ArizePhoenixLogger (subclass)
                if type(callback) is OpenTelemetry:
                    return callback
        elif logging_integration == "arize":
            if "ARIZE_API_KEY" not in os.environ:
                raise ValueError("ARIZE_API_KEY not found in environment variables")
            for callback in _in_memory_loggers:
                if isinstance(callback, ArizeLogger) and callback.callback_name == "arize":
                    return callback
        elif logging_integration == "logfire":
            if "LOGFIRE_TOKEN" not in os.environ:
                raise ValueError("LOGFIRE_TOKEN not found in environment variables")
            from litellm.integrations.opentelemetry import OpenTelemetry

            for callback in _in_memory_loggers:
                # Use exact type check to avoid matching ArizePhoenixLogger (subclass)
                if type(callback) is OpenTelemetry:
                    return callback

        elif logging_integration == "dynamic_rate_limiter":
            from litellm.proxy.hooks.dynamic_rate_limiter import (
                PROXY_DynamicRateLimitHandler,
            )

            for callback in _in_memory_loggers:
                if isinstance(callback, PROXY_DynamicRateLimitHandler):
                    return callback
        elif logging_integration == "dynamic_rate_limiter_v3":
            from litellm.proxy.hooks.model_capacity_native import registered_native_dynamic_rate_limiter

            if (native := registered_native_dynamic_rate_limiter()) is not None:
                return native  # pyright: ignore[reportReturnType]  # a native V2 callback takes the legacy entry's place

        elif logging_integration == "langtrace":
            from litellm.integrations.opentelemetry import OpenTelemetry

            if "LANGTRACE_API_KEY" not in os.environ:
                raise ValueError("LANGTRACE_API_KEY not found in environment variables")

            for callback in _in_memory_loggers:
                if isinstance(callback, OpenTelemetry) and callback.callback_name == "langtrace":
                    return callback

        elif logging_integration == "mlflow":
            for callback in _in_memory_loggers:
                if isinstance(callback, MlflowLogger):
                    return callback
        elif logging_integration == "pagerduty":
            pagerduty_loggers: Final = _enterprise_alerting_loggers()
            for callback in _in_memory_loggers:
                if isinstance(callback, pagerduty_loggers.pagerduty):
                    return callback
        elif logging_integration == "anthropic_cache_control_hook":
            for callback in _in_memory_loggers:
                if isinstance(callback, AnthropicCacheControlHook):
                    return callback
        elif logging_integration == "prefix_block_hashes":
            from litellm.integrations.prefix_block_hashes import PrefixBlockHashes

            for callback in _in_memory_loggers:
                if isinstance(callback, PrefixBlockHashes):
                    return callback
        elif logging_integration == "vector_store_pre_call_hook":
            from litellm.integrations.vector_store_integrations.vector_store_pre_call_hook import (
                VectorStorePreCallHook,
            )

            for callback in _in_memory_loggers:
                if isinstance(callback, VectorStorePreCallHook):
                    return callback
        elif logging_integration == "gcs_pubsub":
            for callback in _in_memory_loggers:
                if isinstance(callback, GcsPubSubLogger):
                    return callback
        elif logging_integration == "generic_api":
            for callback in _in_memory_loggers:
                if isinstance(callback, _GENERIC_API_LOGGER_CLS):
                    return callback
        elif logging_integration == "resend_email":
            resend_email_loggers: Final = _enterprise_alerting_loggers()
            for callback in _in_memory_loggers:
                if isinstance(callback, resend_email_loggers.resend_email):
                    return callback
        elif logging_integration == "sendgrid_email":
            sendgrid_email_loggers: Final = _enterprise_alerting_loggers()
            for callback in _in_memory_loggers:
                if isinstance(callback, sendgrid_email_loggers.sendgrid_email):
                    return callback
        elif logging_integration == "smtp_email":
            smtp_email_loggers: Final = _enterprise_alerting_loggers()
            for callback in _in_memory_loggers:
                if isinstance(callback, smtp_email_loggers.smtp_email):
                    return callback
        elif logging_integration == "newrelic":
            from litellm.integrations.otel.logger import OpenTelemetryV2

            for callback in _in_memory_loggers:
                if isinstance(callback, OpenTelemetryV2) and callback.callback_name == "newrelic":
                    return callback
                if isinstance(callback, NewRelicLogger):
                    return callback
        elif logging_integration == "mixpanel":
            from litellm.integrations.otel.logger import OpenTelemetryV2

            for callback in _in_memory_loggers:
                if isinstance(callback, OpenTelemetryV2) and callback.callback_name == "mixpanel":
                    return callback
        return None

    except Exception as e:
        verbose_logger.exception("[Non-Blocking Error] Error getting custom logger: %s", e)
        return None


def _get_custom_logger_settings_from_proxy_server(callback_name: str) -> dict:
    """
    Get the settings for a custom logger from the proxy server config.yaml

    Proxy server config.yaml defines callback_settings as:

    callback_settings:
        otel:
            message_logging: False
    """
    if litellm.callback_settings:
        return dict(litellm.callback_settings.get(callback_name, {}))
    return {}


def use_custom_pricing_for_model(litellm_params: object) -> bool:
    """
    Check if the model uses custom pricing

    Returns True if any custom pricing field is present in `litellm_params`, or if
    any custom pricing or deployment-scoped pricing field (such as
    ``off_peak_pricing``) is present in the metadata ``model_info``
    """
    params: Final = as_str_mapping(litellm_params) or {}
    if any(params[key] is not None for key in _CUSTOM_PRICING_KEYS.intersection(params)):
        return True
    return any(
        any(model_info[key] is not None for key in _MODEL_INFO_CUSTOM_PRICING_KEYS.intersection(model_info))
        for model_info in _router_model_infos(params)
    )


def is_valid_sha256_hash(value: str) -> bool:
    # Check if the value is a valid SHA-256 hash (64 hexadecimal characters)
    return bool(re.fullmatch(r"[a-fA-F0-9]{64}", value))


def coerce_model_access_groups(value: object) -> tuple[str, ...]:
    """Model access group names out of untrusted request metadata, deduped and order preserving."""
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(dict.fromkeys(group for group in value if isinstance(group, str) and group))


def _model_access_groups_on_auth_object(user_api_key_auth: object) -> object:
    if isinstance(user_api_key_auth, Mapping):
        return user_api_key_auth.get("matched_model_access_groups")
    return getattr(user_api_key_auth, "matched_model_access_groups", None)


def _model_access_groups_from_metadata(metadata: Mapping[str, object]) -> tuple[str, ...]:
    stamped: Final = coerce_model_access_groups(metadata.get(MODEL_ACCESS_GROUP_METADATA_KEY))
    if stamped:
        return stamped
    return coerce_model_access_groups(_model_access_groups_on_auth_object(metadata.get("user_api_key_auth")))


def request_model_access_groups_from_litellm_params(litellm_params: Mapping[str, object]) -> tuple[str, ...]:
    """Access groups the auth layer stamped onto this request, from whichever metadata field carries them.

    Detached internal sub-calls only inherit the identity keys, so the auth object is the
    fallback there, exactly as budget_reservation_from_metadata does for reservations.
    """
    for metadata_variable_name in ("metadata", "litellm_metadata"):
        metadata = litellm_params.get(metadata_variable_name)
        if not isinstance(metadata, Mapping):
            continue
        model_access_groups = _model_access_groups_from_metadata(metadata)
        if model_access_groups:
            return model_access_groups
    return ()


class StandardLoggingPayloadSetup:
    @staticmethod
    def cleanup_timestamps(
        start_time: dt_object | float,
        end_time: dt_object | float,
        completion_start_time: dt_object | float,
    ) -> tuple[float, float, float]:
        """
        Convert datetime objects to floats

        Args:
            start_time: Union[dt_object, float]
            end_time: Union[dt_object, float]
            completion_start_time: Union[dt_object, float]

        Returns:
            Tuple[float, float, float]: A tuple containing the start time, end time, and completion start time as floats.
        """

        if isinstance(start_time, datetime.datetime):
            start_time_float = start_time.timestamp()
        elif isinstance(start_time, float):
            start_time_float = start_time
        else:
            raise ValueError(f"start_time is required, got={start_time} of type {type(start_time)}")

        if isinstance(end_time, datetime.datetime):
            end_time_float = end_time.timestamp()
        elif isinstance(end_time, float):
            end_time_float = end_time
        else:
            raise ValueError(f"end_time is required, got={end_time} of type {type(end_time)}")

        if isinstance(completion_start_time, datetime.datetime):
            completion_start_time_float = completion_start_time.timestamp()
        elif isinstance(completion_start_time, float):
            completion_start_time_float = completion_start_time
        else:
            completion_start_time_float = end_time_float

        return start_time_float, end_time_float, completion_start_time_float

    @staticmethod
    def append_system_prompt_messages(
        kwargs: Mapping[str, object] | None = None, messages: _LoggedMessages | None = None
    ) -> _LoggedMessages | list[object] | None:
        """
        Prepend the request's top-level `system` prompt, text or content blocks, to the logged messages
        """
        system: Final = kwargs.get("system") if kwargs is not None else None
        if not isinstance(system, str) and not (isinstance(system, list) and system):
            return messages
        system_message: Final = ChatCompletionSystemMessage(role="system", content=system)
        if messages is None:
            return [system_message]
        if isinstance(messages, str):
            return [system_message, {"role": "user", "content": messages}]
        if not isinstance(messages, list):
            return messages
        if messages and messages[0].get("role") == "system" and messages[0].get("content") == system:
            return messages
        return [system_message, *messages]

    @staticmethod
    def merge_litellm_metadata(litellm_params: Mapping[str, object]) -> dict[str, object]:
        """
        Merge both litellm_metadata and metadata from litellm_params.

        litellm_metadata contains model-related fields, metadata contains user API key fields.
        We need both for complete standard logging payload.

        Args:
            litellm_params: Dictionary containing metadata and litellm_metadata

        Returns:
            dict: Merged metadata with user API key fields taking precedence
        """
        metadata: Final = litellm_params.get("metadata")
        litellm_metadata: Final = litellm_params.get("litellm_metadata")
        user_metadata: Final = MappingProxyType(
            {
                key: value
                for key, value in (metadata.copy().items() if isinstance(metadata, dict) else ())
                if key not in _UNSERIALIZABLE_METADATA_KEYS
            }
        )
        model_metadata: Final = MappingProxyType(
            {
                key: value
                for key, value in (litellm_metadata.copy().items() if isinstance(litellm_metadata, dict) else ())
                if key not in user_metadata
            }
        )
        return {**user_metadata, **model_metadata}

    @staticmethod
    def get_standard_logging_metadata(
        metadata: Mapping[str, object] | None,
        litellm_params: dict[str, object] | None = None,
        prompt_integration: str | None = None,
        applied_guardrails: list[str] | None = None,
        mcp_tool_call_metadata: StandardLoggingMCPToolCall | None = None,
        vector_store_request_metadata: list[StandardLoggingVectorStoreRequest] | None = None,
        usage_object: dict | None = None,
        proxy_server_request: Mapping[str, object] | None = None,
        start_time: dt_object | None = None,
        response_id: str | None = None,
        custom_llm_provider: str | None = None,
        is_silent_experiment: bool = False,
    ) -> StandardLoggingMetadata:
        """
        Clean and filter the metadata dictionary to include only the specified keys in StandardLoggingMetadata.

        Args:
            metadata (Optional[Dict[str, Any]]): The original metadata dictionary.

        Returns:
            StandardLoggingMetadata: A StandardLoggingMetadata object containing the cleaned metadata.

        Note:
            - If the input metadata is None or not a dictionary, an empty StandardLoggingMetadata object is returned.
            - If 'user_api_key' is present in metadata and is a valid SHA256 hash, it's stored as 'user_api_key_hash'.
        """
        from litellm.llms.anthropic.common_utils import (  # noqa: PLC0415  # that module imports this one transitively
            resolve_used_client_oauth_token,
        )

        prompt_management_metadata: StandardLoggingPromptManagementMetadata | None = None
        if litellm_params is not None:
            prompt_id: Final = cast(str | None, litellm_params.get("prompt_id", None))
            prompt_variables: Final = cast(dict | None, litellm_params.get("prompt_variables", None))

            if prompt_id is not None and prompt_integration is not None:
                prompt_management_metadata = StandardLoggingPromptManagementMetadata(
                    prompt_id=prompt_id,
                    prompt_variables=prompt_variables,
                    prompt_integration=prompt_integration,
                )

        kubernetes_pod_routing: Final = proxy_stamped_kubernetes_pod_routing(metadata, litellm_params)

        # Initialize with default values
        clean_metadata = StandardLoggingMetadata(
            user_api_key_hash=None,
            user_api_key_alias=None,
            user_api_key_spend=None,
            user_api_key_max_budget=None,
            user_api_key_budget_reset_at=None,
            user_api_key_user_spend=None,
            user_api_key_user_max_budget=None,
            user_api_key_team_spend=None,
            user_api_key_team_max_budget=None,
            user_api_key_team_id=None,
            user_api_key_org_id=None,
            user_api_key_org_alias=None,
            user_api_key_project_id=None,
            user_api_key_project_alias=None,
            user_api_key_user_id=None,
            user_api_key_team_alias=None,
            user_api_key_user_email=None,
            user_api_key_end_user_id=None,
            user_api_key_customer_member_id=None,
            user_api_key_customer_team_id=None,
            user_api_key_customer_org_id=None,
            user_api_key_request_route=None,
            spend_logs_metadata=None,
            requester_ip_address=None,
            user_agent=None,
            requester_metadata=None,
            prompt_management_metadata=prompt_management_metadata,
            applied_guardrails=applied_guardrails,
            mcp_tool_call_metadata=mcp_tool_call_metadata,
            vector_store_request_metadata=vector_store_request_metadata,
            routing_decision=None,
            usage_object=usage_object,
            requester_custom_headers=None,
            cold_storage_object_key=None,
            user_api_key_auth_metadata=None,
            team_alias=None,
            team_id=None,
            kubernetes_pod_routing=kubernetes_pod_routing,
            used_client_oauth_token=resolve_used_client_oauth_token(
                proxy_stamped_used_client_oauth_token(metadata, litellm_params),
                custom_llm_provider,
            ),
            **(SilentExperimentFlag(is_silent_experiment=True) if is_silent_experiment else SilentExperimentFlag()),
        )
        if isinstance(metadata, dict):
            for key in metadata.keys() & _STANDARD_LOGGING_METADATA_KEYS:
                clean_metadata[key] = metadata[key]

            recorded_guardrails: Final = metadata.get("applied_guardrails")
            if applied_guardrails and isinstance(recorded_guardrails, list):
                clean_metadata["applied_guardrails"] = list(dict.fromkeys([*applied_guardrails, *recorded_guardrails]))

            user_api_key: Final = metadata.get("user_api_key")
            if user_api_key and isinstance(user_api_key, str) and is_valid_sha256_hash(user_api_key):
                clean_metadata["user_api_key_hash"] = user_api_key
            _potential_requester_metadata: Final = metadata.get(
                "metadata", None
            )  # check if user passed metadata in the sdk request - e.g. metadata for langsmith logging - https://docs.litellm.ai/docs/observability/langsmith_integration#set-langsmith-fields
            if (
                clean_metadata["requester_metadata"] is None
                and _potential_requester_metadata is not None
                and isinstance(_potential_requester_metadata, dict)
            ):
                clean_metadata["requester_metadata"] = _potential_requester_metadata

        if EnterpriseStandardLoggingPayloadSetupVAR and proxy_server_request is not None:
            clean_metadata = EnterpriseStandardLoggingPayloadSetupVAR.apply_enterprise_specific_metadata(
                standard_logging_metadata=clean_metadata,
                proxy_server_request=proxy_server_request,
            )

        # Generate cold storage object key if cold storage is configured
        if start_time is not None and response_id is not None:
            aliases: Final = as_str_mapping(clean_metadata) or {}
            cold_storage_object_key: Final = StandardLoggingPayloadSetup._generate_cold_storage_object_key(
                start_time=start_time,
                response_id=response_id,
                team_alias=aliases.get("user_api_key_team_alias"),
                key_alias=aliases.get("user_api_key_alias"),
            )
            if cold_storage_object_key:
                clean_metadata["cold_storage_object_key"] = cold_storage_object_key

        return clean_metadata

    @staticmethod
    def get_usage_from_response_obj(
        response_obj: Mapping[str, object] | None, combined_usage_object: Usage | None = None
    ) -> Usage:
        if combined_usage_object is not None:
            return combined_usage_object
        reported: Final = response_obj.get("usage") if response_obj else None
        if isinstance(reported, Usage):
            return reported
        normalized: Final = StandardLoggingPayloadSetup.get_usage_as_dict(response_obj)
        return (
            Usage(**_UsageFields(**decoded_json_object(normalized)))
            if normalized
            else Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
        )

    @staticmethod
    def get_usage_as_dict(
        response_obj: Mapping[str, object] | None,
        combined_usage_object: Usage | None = None,
    ) -> dict[str, Any]:
        """
        Like get_usage_from_response_obj but returns a plain dict, skipping
        the Pydantic Usage construction on the hot path.
        """
        _empty: Final[dict[str, object]] = {}
        if combined_usage_object is not None:
            return combined_usage_object.model_dump()
        if not response_obj:
            return _empty
        _raw: Final = response_obj.get("usage", None)
        if _raw is None:
            google_usage: Final[object] = response_obj.get("usageMetadata")
            if isinstance(google_usage, dict) and _GOOGLE_USAGE_FIELDS.intersection(google_usage):
                return litellm.VertexGeminiConfig.calculate_usage(
                    cast(  # cast-ok: retain converter-supported modalities and token_count aliases
                        GenerateContentResponseBody, response_obj
                    )
                ).model_dump()
            reported: Final = response_obj.get("usage_info")
            if isinstance(reported, BaseModel):
                return reported.model_dump(exclude_none=True)
            reported_fields: Final = as_str_mapping(reported)
            return (
                {key: value for key, value in reported_fields.items() if value is not None}
                if isinstance(reported_fields, dict)
                else dict(get_rerank_usage(_RESPONSE_MAPPING.validate_python(response_obj)) or _empty)
            )
        if isinstance(_raw, ResponseAPIUsage):
            return ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(_raw).model_dump()
        raw_fields: Final = as_str_mapping(_raw)
        if isinstance(raw_fields, dict):
            if ResponseAPILoggingUtils.is_response_api_usage(raw_fields):
                return ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(raw_fields).model_dump()
            if InteractionsUsageObjectTransformation.is_interactions_usage_object(raw_fields):
                return InteractionsUsageObjectTransformation.transform_interactions_usage_object(
                    raw_fields
                ).model_dump()
            return raw_fields
        if isinstance(_raw, Usage):
            return _raw.model_dump()
        return _empty

    @staticmethod
    def get_model_cost_information(
        base_model: str | None,
        custom_pricing: bool | None,
        custom_llm_provider: str | None,
        init_response_obj: object,
        api_base: str | None = None,
        router_model_id: str | None = None,
        api_key: str | None = None,
        custom_model_info: ModelInfo | None = None,
    ) -> StandardLoggingModelInformation:
        model_cost_name: Final = select_model_name_for_cost_calc(
            model=base_model if custom_pricing else None,
            completion_response=init_response_obj,
            base_model=base_model,
            custom_pricing=custom_pricing,
        )
        pricing_model_name: Final = (
            select_model_name_for_cost_calc(
                model=base_model if custom_pricing else None,
                completion_response=init_response_obj,
                base_model=base_model,
                custom_pricing=custom_pricing,
                router_model_id=router_model_id,
            )
            if router_model_id is not None
            else model_cost_name
        )
        priced_model_info: Final = custom_model_info or foreign_deployment_model_info(
            router_model_id, custom_pricing, custom_llm_provider
        )
        if model_cost_name is not None and priced_model_info is not None:
            return StandardLoggingModelInformation(model_map_key=model_cost_name, model_map_value=priced_model_info)
        if model_cost_name is None:
            model_cost_information = StandardLoggingModelInformation(model_map_key="", model_map_value=None)
        else:
            try:
                lookup_model: Final = pricing_model_name or model_cost_name
                look_up: Final = get_base_model_info_for_call if lookup_model == base_model else get_model_info_for_call
                _model_cost_information: Final = look_up(
                    model=lookup_model,
                    custom_llm_provider=custom_llm_provider,
                    api_base=api_base,
                    api_key=api_key,
                )
                model_cost_information = StandardLoggingModelInformation(
                    model_map_key=model_cost_name,
                    model_map_value=_model_cost_information,
                )
            except Exception:
                verbose_logger.debug(  # keep in debug otherwise it will trigger on every call
                    "Model=%s is not mapped in model cost map. Defaulting to None model_cost_information for standard_logging_payload",
                    model_cost_name,
                )
                model_cost_information = StandardLoggingModelInformation(
                    model_map_key=model_cost_name, model_map_value=None
                )
        return model_cost_information

    @staticmethod
    def get_final_response_obj(response_obj: dict, init_response_obj: object, kwargs: dict) -> dict | str | list | None:
        """
        Get final response object after redacting the message input/output from logging
        """
        if response_obj:
            final_response_obj: dict | str | list | None = response_obj
        elif isinstance(init_response_obj, list) or isinstance(init_response_obj, str):
            final_response_obj = init_response_obj
        else:
            final_response_obj = {}

        modified_final_response_obj: Final = _REDACTED_RESULT.validate_python(
            redact_message_input_output_from_logging(
                model_call_details=kwargs,
                result=overlay_served_output_texts(final_response_obj, kwargs.get(SERVED_OUTPUT_TEXTS_KEY)),
            )
        )

        if isinstance(modified_final_response_obj, BaseModel):
            return modified_final_response_obj.model_dump()
        return modified_final_response_obj  # pyright: ignore[reportReturnType]  # main returns the redacted value as is

    @staticmethod
    def get_additional_headers(
        additiona_headers: dict | None,
    ) -> StandardLoggingAdditionalHeaders | None:
        if additiona_headers is None:
            return None

        additional_logging_headers: Final[StandardLoggingAdditionalHeaders] = {}

        # Populate well-known typed fields with int/str coercion where needed
        typed_keys: Final[dict[str, object]] = {}
        for key in StandardLoggingAdditionalHeaders.__annotations__:
            _key = key.lower().replace("_", "-")
            typed_keys[_key] = key
            if _key in additiona_headers:
                try:
                    additional_logging_headers[key] = int(additiona_headers[_key])
                except (ValueError, TypeError):
                    additional_logging_headers[key] = additiona_headers[_key]

        # Preserve all remaining headers verbatim (e.g. llm_provider-x-request-id)
        for k, v in additiona_headers.copy().items():
            if k.lower() not in typed_keys:
                additional_logging_headers[k] = v

        return additional_logging_headers

    @staticmethod
    def get_hidden_params(
        hidden_params: dict | None,
    ) -> StandardLoggingHiddenParams:
        clean_hidden_params: Final = StandardLoggingHiddenParams(
            model_id=None,
            cache_key=None,
            api_base=None,
            response_cost=None,
            additional_headers=None,
            litellm_overhead_time_ms=None,
            batch_models=None,
            batch_successful_requests=None,
            batch_failed_requests=None,
            litellm_model_name=None,
            usage_object=None,
        )
        if hidden_params is not None:
            for key in StandardLoggingHiddenParams.__annotations__:
                if key in hidden_params:
                    if key == "additional_headers":
                        clean_hidden_params["additional_headers"] = StandardLoggingPayloadSetup.get_additional_headers(
                            hidden_params[key]
                        )
                    else:
                        clean_hidden_params[key] = hidden_params[key]
        return clean_hidden_params

    @staticmethod
    def strip_trailing_slash(api_base: str | None) -> str | None:
        if api_base:
            if api_base.endswith("//"):
                return api_base.rstrip("/")
            if api_base[-1] == "/":
                return api_base[:-1]
        return api_base

    @staticmethod
    def _generate_cold_storage_object_key(
        start_time: dt_object,
        response_id: str,
        team_alias: object = None,
        key_alias: object = None,
    ) -> str | None:
        """
        Generate cold storage object key in the same format as S3Logger.

        Args:
            start_time: The start time of the request
            response_id: The response ID
            team_alias: The key's team alias, a folder in the key when the Azure Data Lake logger has team folders on
            key_alias: The key's alias, a folder in the key when the Azure Data Lake logger has key folders on

        Returns:
            Optional[str]: The generated object key or None if cold storage not configured
        """
        # Generate object key in same format as S3Logger
        from litellm.integrations.s3 import get_s3_object_key

        # Only generate object key if cold storage is configured
        cold_storage_custom_logger: Final = litellm.cold_storage_custom_logger
        if cold_storage_custom_logger is None:
            return None

        try:
            # Generate file name in same format as litellm.utils.get_logging_id
            s3_file_name: Final = f"time-{start_time.strftime('%H-%M-%S-%f')}_{response_id}"

            # Get the actual s3_path from the configured cold storage logger instance
            s3_path = ""  # default value
            partition_granularity: S3PartitionGranularity = "day"
            folder_prefix = ""  # rebind-ok: set from the Azure Data Lake logger when it is the cold storage logger

            # Try to get the actual logger instance from the logger name
            try:
                custom_logger: Final = litellm.logging_callback_manager.get_active_custom_logger_for_callback_name(
                    cold_storage_custom_logger
                )
                if (
                    custom_logger
                    and has_attributes(custom_logger, _ColdStorageS3Logger, "s3_path")
                    and custom_logger.s3_path
                ):
                    s3_path = custom_logger.s3_path
                from litellm.integrations.s3_v2 import S3Logger as S3V2Logger

                if isinstance(custom_logger, S3V2Logger):
                    partition_granularity = custom_logger.resolve_partition_granularity()
                if isinstance(custom_logger, AzureBlobStorageLogger):
                    folder_prefix = custom_logger.log_folder_prefix(  # rebind-ok: the file the logger writes
                        team_alias=team_alias, key_alias=key_alias
                    )
            except Exception:
                # If any error occurs in getting the logger instance, use default empty s3_path
                pass

            s3_object_key: Final = get_s3_object_key(
                s3_path=s3_path,  # Use actual s3_path from logger configuration
                prefix=folder_prefix,
                start_time=start_time,
                s3_file_name=s3_file_name,
                partition_granularity=partition_granularity,
            )

            return s3_object_key
        except Exception:
            # If any error occurs in generating the key, return None
            return None

    @staticmethod
    def get_error_information(
        original_exception: Exception | None,
        traceback_str: str | None = None,
    ) -> StandardLoggingPayloadErrorInformation:
        from litellm.constants import MAXIMUM_TRACEBACK_LINES_TO_LOG

        # ProxyException uses .code, LiteLLM exceptions use .status_code,
        # httpx.HTTPStatusError exposes status only as .response.status_code.
        # ContextWindowExceededError's .code is the "context_length_exceeded" clients
        # read, not a status, so it logs its HTTP status like it did before it had one.
        # An overflow with no status, like a mid-stream error after HTTP 200, keeps the code.
        # Stringified for Prisma JSON compatibility.
        error_code_attr: Final[object] = getattr(original_exception, "code", None)
        carried_code: Final[str] = (
            "" if error_code_attr is None or str(error_code_attr) == "None" else str(error_code_attr)
        )
        if carried_code not in ("", CONTEXT_LENGTH_EXCEEDED_CODE):
            error_status: str = carried_code
        else:
            status_code_attr: object = getattr(original_exception, "status_code", None)
            if status_code_attr is None:
                response_attr: Final[object] = getattr(original_exception, "response", None)
                status_code_attr = getattr(response_attr, "status_code", None)
            error_status = str(status_code_attr) if status_code_attr is not None else carried_code
        error_class: Final[str] = logged_class_name(original_exception) if original_exception else ""
        _llm_provider_in_exception: Final = getattr(original_exception, "llm_provider", "")

        traceback_info = traceback_str or ""
        if original_exception and (
            litellm.log_client_error_tracebacks or not is_expected_client_error(original_exception)
        ):
            tb: Final[TracebackType | None] = getattr(original_exception, "__traceback__", None)
            if tb:
                tb_lines: Final = traceback.format_tb(tb)
                traceback_info += "".join(tb_lines[:MAXIMUM_TRACEBACK_LINES_TO_LOG])  # Limit to first 100 lines

        # Prefer the `.message` attribute (set by ProxyException and every
        # litellm.exceptions.* class) over str(exc); ProxyException does not
        # call super().__init__() nor define __str__, so str() on it returns
        # an empty string, which used to silently strip the human-readable
        # message from spend_logs.metadata.error_information.
        # Use isinstance, not truthiness: an explicit empty string on
        # `.message` is a deliberate value and must not be replaced by
        # `str(exc)`.
        explicit_message: Final = getattr(original_exception, "message", None)
        if isinstance(explicit_message, str):
            error_message = explicit_message
        else:
            error_message = str(original_exception) if original_exception else ""

        rate_limit_category: Final = validate_rate_limit_category(getattr(original_exception, "category", None))
        rate_limit_type: Final = validate_rate_limit_type(getattr(original_exception, "rate_limit_type", None))
        budget_error: Final = original_exception if isinstance(original_exception, BudgetExceededError) else None
        router_error: Final = original_exception if isinstance(original_exception, RouterRateLimitError) else None
        provider_request_id: Final = _get_provider_request_id(original_exception) if original_exception else None
        provider_specific_fields: Final = (
            relayed_provider_specific_fields(original_exception) if original_exception else None
        )

        error_information: Final = StandardLoggingPayloadErrorInformation(
            error_code=error_status,
            error_class=error_class,
            llm_provider=_llm_provider_in_exception,
            traceback=redact_string(traceback_info),
            error_message=redact_string(error_message),
            error_provider_request_id=provider_request_id,
            error_rate_limit_category=rate_limit_category,
            error_rate_limit_type=rate_limit_type,
            error_budget_entity_type=budget_error.entity_type if budget_error else None,
            error_budget_entity_id=budget_error.entity_id if budget_error else None,
            error_budget_limit=budget_error.max_budget if budget_error else None,
            error_budget_spend=budget_error.current_cost if budget_error else None,
            error_cooldown_deployments=router_error.cooldown_deployments if router_error else None,
            normalized_error=normalize_error(original_exception, error_status, error_message),
        )
        if provider_specific_fields:
            return {**error_information, "provider_specific_fields": provider_specific_fields}
        return error_information

    @staticmethod
    def get_error_information_for_logging_payload(
        metadata: Mapping[str, object],
        original_exception: Exception | None,
        error_str: str | None,
    ) -> tuple[StandardLoggingPayloadErrorInformation, str | None]:
        error_information = StandardLoggingPayloadSetup.get_error_information(
            original_exception=original_exception,
        )
        if not metadata.get("client_disconnected"):
            return error_information, error_str

        client_disconnect_error: Final = metadata.get("error_information")
        if isinstance(client_disconnect_error, dict):
            error_information = cast(
                StandardLoggingPayloadErrorInformation,
                client_disconnect_error,
            )
        else:
            error_information = cast(
                StandardLoggingPayloadErrorInformation,
                {
                    "error_code": "499",
                    "error_message": "Client disconnected the request",
                    "error_class": "ClientDisconnected",
                },
            )
        if not error_str:
            error_str = "Client disconnected the request"
        return error_information, error_str

    @staticmethod
    def get_response_time(
        start_time_float: float,
        end_time_float: float,
        completion_start_time_float: float,
        stream: bool,
    ) -> float:
        """
        Get the response time for the LLM response

        Args:
            start_time_float: float - start time of the LLM call
            end_time_float: float - end time of the LLM call
            completion_start_time_float: float - time to first token of the LLM response (for streaming responses)
            stream: bool - True when a stream response is returned

        Returns:
            float: The response time for the LLM response
        """
        if stream is True:
            return completion_start_time_float - start_time_float
        else:
            return end_time_float - start_time_float

    @staticmethod
    def get_standard_logging_payload_trace_id(
        logging_obj: Logging,
        litellm_params: Mapping[str, object],
    ) -> str:
        """
        Returns the `litellm_trace_id` for this request

        This helps link sessions when multiple requests are made in a single session

        Gated behind `litellm.request_correlation_in_logs`:
        - Off (default): legacy behavior, preserved for backward compatibility -
          `litellm_session_id` takes priority over `litellm_trace_id` since historically
          this field doubled as the session-grouping field.
        - On: `litellm_trace_id` takes priority - trace_id and session_id are independent,
          see `get_standard_logging_payload_session_id` for session tracking.
        """
        dynamic_litellm_session_id: Final = litellm_params.get("litellm_session_id")
        dynamic_litellm_trace_id: Final = litellm_params.get("litellm_trace_id")
        metadata: Final = litellm_params.get("metadata")
        metadata_session_id: Final = (
            require_attributes(metadata, _MetadataLookup, "get").get("session_id") if metadata else None
        )
        metadata_trace_id: Final = (
            require_attributes(metadata, _MetadataLookup, "get").get("trace_id") if metadata else None
        )

        ordered_candidates: Final[tuple[object, object, object, object]] = (
            (dynamic_litellm_trace_id, dynamic_litellm_session_id, metadata_trace_id, metadata_session_id)
            if litellm.request_correlation_in_logs
            else (dynamic_litellm_session_id, dynamic_litellm_trace_id, metadata_session_id, metadata_trace_id)
        )
        for candidate in ordered_candidates:
            if candidate:
                return str(candidate)
        return logging_obj.litellm_trace_id

    @staticmethod
    def get_standard_logging_payload_session_id(
        logging_obj: Logging,
        litellm_params: Mapping[str, object],
    ) -> str:
        """
        Returns the end-user/conversation `litellm_session_id` for this request, independent of trace_id.

        Only populated when `litellm.request_correlation_in_logs` is enabled - off by default
        to avoid changing existing StandardLoggingPayload shape for callers who haven't opted in.
        Unlike `get_standard_logging_payload_trace_id`, this never falls back to a generated
        per-call trace id: it's empty when the caller never supplied a session id.
        """
        if not litellm.request_correlation_in_logs:
            return ""
        dynamic_litellm_session_id: Final[object] = litellm_params.get("litellm_session_id")
        if dynamic_litellm_session_id:
            return str(dynamic_litellm_session_id)
        metadata: Final = litellm_params.get("metadata")
        metadata_session_id: Final = (
            require_attributes(metadata, _MetadataLookup, "get").get("session_id") if metadata else None
        )
        if metadata_session_id:
            return str(metadata_session_id)
        return logging_obj.litellm_session_id

    @staticmethod
    def _get_user_agent_tags(proxy_server_request: Mapping[str, object]) -> list[str] | None:
        """
        Return the user agent tags from the proxy server request for spend tracking
        """
        if litellm.disable_add_user_agent_to_request_tags is True:
            return None
        user_agent_tags: list[str] | None = None
        headers: Final = proxy_server_request.get("headers", {})
        if headers is not None and isinstance(headers, dict):
            request_headers: Final = cast(  # cast-ok: request headers are untyped framework data
                dict[str, str | None], headers
            )
            if "user-agent" in request_headers:
                user_agent: Final = request_headers["user-agent"]
                if user_agent is not None:
                    if user_agent_tags is None:
                        user_agent_tags = []
                    user_agent_part: str | None = None
                    if "/" in user_agent:
                        user_agent_part = user_agent.split("/")[0]
                    if user_agent_part is not None:
                        user_agent_tags.append("User-Agent: " + user_agent_part)
                    user_agent_tags.append("User-Agent: " + user_agent)
        return user_agent_tags

    @staticmethod
    def _get_extra_header_tags(proxy_server_request: Mapping[str, object]) -> list[str] | None:
        """
        Extract additional header tags for spend tracking based on config.
        """
        extra_headers: Final[list[str]] = getattr(litellm, "extra_spend_tag_headers", None) or []
        if not extra_headers:
            return None

        headers: Final = proxy_server_request.get("headers", {})
        if not isinstance(headers, dict):
            return None
        request_headers: Final = cast(  # cast-ok: request headers are untyped framework data
            dict[str, str], headers
        )
        lowercase_request_headers: Final = {str(name).lower(): value for name, value in request_headers.items()}
        header_tags: Final = [
            f"{header_name}: {header_value}"
            for header_name in extra_headers
            if (header_value := lowercase_request_headers.get(header_name.lower()))
        ]

        return header_tags if header_tags else None

    @staticmethod
    def get_request_tags(
        litellm_params: dict[str, object],
        proxy_server_request: Mapping[str, object],
    ) -> list[str]:
        metadata: Final = cast(  # cast-ok: request metadata is caller-provided
            Mapping[str, object], litellm_params.get("metadata") or {}
        )
        litellm_metadata: Final = cast(  # cast-ok: request metadata is caller-provided
            Mapping[str, object], litellm_params.get("litellm_metadata") or {}
        )
        request_tags: Final = next(
            (
                cast(list[str], tags)  # cast-ok: tags are caller-provided
                for tags in (metadata.get("tags"), litellm_metadata.get("tags"))
                if isinstance(tags, list) and tags
            ),
            (),
        )
        user_agent_tags: Final = StandardLoggingPayloadSetup._get_user_agent_tags(proxy_server_request)
        additional_header_tags: Final = StandardLoggingPayloadSetup._get_extra_header_tags(proxy_server_request)
        return [*request_tags, *(user_agent_tags or ()), *(additional_header_tags or ())]

    _get_request_tags = get_request_tags


def _get_status_fields(
    status: StandardLoggingPayloadStatus,
    guardrail_information: Sequence[Mapping[str, object]] | None,
    error_str: str | None,
) -> "StandardLoggingPayloadStatusFields":
    """
    Determine status fields based on request status and guardrail information.

    Args:
        status: Overall request status ("success" or "failure")
        guardrail_information: Guardrail information from metadata
        error_str: Error string if any

    Returns:
        StandardLoggingPayloadStatusFields with llm_api_status and guardrail_status
    """
    # Mapping for legacy guardrail status values to new GuardrailStatus values
    GUARDRAIL_STATUS_MAP: Final[dict[str, GuardrailStatus]] = {
        "success": "success",
        "guardrail_flagged": "guardrail_flagged",
        "blocked": "guardrail_intervened",  # legacy
        "guardrail_intervened": "guardrail_intervened",  # direct
        "failure": "guardrail_failed_to_respond",  # legacy
        "guardrail_failed_to_respond": "guardrail_failed_to_respond",  # direct
        "not_run": "not_run",
    }

    # Set LLM API status
    llm_api_status: Final[StandardLoggingPayloadStatus] = status

    #########################################################
    # Map - guardrail_information.guardrail_status to guardrail_status
    #########################################################
    # Severity order, least severe first. The status aggregates across ALL
    # guardrail entries rather than taking the first non-"not_run" one: a
    # pre_call guardrail that passed (e.g. a mask) records its entry before a
    # later guardrail's block, and first-wins would report a blocked request
    # as "success".
    GUARDRAIL_STATUS_SEVERITY: Final[tuple[GuardrailStatus, ...]] = (
        "not_run",
        "success",
        "guardrail_flagged",
        "guardrail_failed_to_respond",
        "guardrail_intervened",
    )
    entries: Final[Sequence[object]] = guardrail_information if isinstance(guardrail_information, list) else ()
    raw_statuses: Final[Iterator[object]] = (
        entry.get("guardrail_status", "not_run") for entry in entries if isinstance(entry, dict)
    )
    # A guardrail is free to write any value here, and an unhashable one would
    # raise TypeError on the mapping lookup and drop the whole payload.
    guardrail_status: Final[GuardrailStatus] = max(
        (GUARDRAIL_STATUS_MAP.get(raw_status, "not_run") for raw_status in raw_statuses if isinstance(raw_status, str)),
        key=GUARDRAIL_STATUS_SEVERITY.index,
        default="not_run",
    )

    return StandardLoggingPayloadStatusFields(llm_api_status=llm_api_status, guardrail_status=guardrail_status)


def _served_from_cache_at_no_charge(result: object) -> bool:
    hidden_params: Final = get_hidden_params(result)
    return served_from_cache(result) and hidden_params is not None and hidden_params.get("response_cost") == 0


def _response_obj_for_usage(response: object) -> Mapping[str, object]:
    if isinstance(response, EmbeddingResponse):
        return response.model_dump(exclude={"data"})
    return _LITELLM_PARAMS.validate_python(_extract_response_obj_and_hidden_params(response, None)[0])


def _extract_response_obj_and_hidden_params(
    init_response_obj: object,
    original_exception: Exception | None,
) -> tuple[dict, dict[str, object] | None]:
    """Extract response_obj and hidden_params from init_response_obj."""
    hidden_params: dict[str, object] | None = (
        getattr(init_response_obj, HIDDEN_PARAMS_ATTR, None)
        if isinstance(init_response_obj, BaseModel | HttpxBinaryResponseContent)
        else None
    )
    if init_response_obj is None:
        response_obj = {}
    elif isinstance(init_response_obj, BaseModel):
        response_obj = init_response_obj.model_dump()
    elif isinstance(init_response_obj, dict):
        response_obj = init_response_obj
    elif isinstance(init_response_obj, HttpxBinaryResponseContent):
        response_obj = dict(init_response_obj.logging_summary())
    else:
        response_obj = {}

    if original_exception is not None and hidden_params is None:
        response_headers: Final = _get_response_headers(original_exception)
        if response_headers is not None:
            hidden_params = dict(
                StandardLoggingHiddenParams(
                    additional_headers=StandardLoggingPayloadSetup.get_additional_headers(dict(response_headers)),
                    model_id=None,
                    cache_key=None,
                    api_base=None,
                    response_cost=None,
                    litellm_overhead_time_ms=None,
                    batch_models=None,
                    batch_successful_requests=None,
                    batch_failed_requests=None,
                    litellm_model_name=None,
                    usage_object=None,
                )
            )

    return response_obj, hidden_params


def _autorouter_savings_for_payload(
    request_metadata: Mapping[str, object],
    model: str | None,
    custom_llm_provider: str | None,
    model_id: str | None,
    usage_object: Mapping[str, object] | None,
    cost_breakdown: Mapping[str, object] | None,
    baseline_usage: Usage | None = None,
    baseline_provenance: Literal["observed_initial", "modeled"] | None = None,
) -> float | None:
    """The auto-router savings figure for the payload, or ``None`` when there is none.

    Lazy proxy import: the savings module lives with the spend trackers that own the
    math, and SDK-only installs have no proxy package to import.
    """
    try:
        from litellm.proxy.spend_tracking.savings import autorouter_savings_for_logging_payload
    except Exception:  # noqa: BLE001  # SDK-only install: no savings driver to run
        return None
    try:
        return autorouter_savings_for_logging_payload(
            request_metadata=request_metadata,
            model=model,
            custom_llm_provider=custom_llm_provider,
            model_id=model_id,
            usage_object=usage_object,
            cost_breakdown=cost_breakdown,
            baseline_usage=baseline_usage,
            baseline_provenance=baseline_provenance,
        )
    except Exception as e:  # noqa: BLE001  # a savings figure must never fail request logging
        verbose_logger.debug("autorouter savings skipped on logging payload: %s", e)
        return None


_CACHE_HIT_ZEROED_AMOUNTS: Final = MappingProxyType(
    {
        "cache_read_cost": CostBreakdown(cache_read_cost=0.0),
        "cache_creation_cost": CostBreakdown(cache_creation_cost=0.0),
        "reasoning_cost": CostBreakdown(reasoning_cost=0.0),
        "original_cost": CostBreakdown(original_cost=0.0),
        "discount_amount": CostBreakdown(discount_amount=0.0),
        "margin_fixed_amount": CostBreakdown(margin_fixed_amount=0.0),
        "margin_total_amount": CostBreakdown(margin_total_amount=0.0),
    }
)


def _cache_hit_cost_breakdown(served: CostBreakdown | None) -> CostBreakdown:
    """Every amount at 0, keeping the pricing basis and rates a fresh call would have had, which savings reports read."""
    zero_costs: Final = CostBreakdown(input_cost=0.0, output_cost=0.0, total_cost=0.0, tool_usage_cost=0.0)
    if served is None:
        return zero_costs
    zeroed_additional_costs: Final = (
        CostBreakdown(additional_costs=dict.fromkeys(served["additional_costs"], 0.0))
        if "additional_costs" in served
        else CostBreakdown()
    )
    return functools.reduce(
        lambda breakdown, zeroed: breakdown | zeroed,
        (_CACHE_HIT_ZEROED_AMOUNTS[key] for key in served if key in _CACHE_HIT_ZEROED_AMOUNTS),
        served | zero_costs | zeroed_additional_costs,
    )


def _image_usage(usage: object) -> Usage | None:
    if not isinstance(usage, BaseModel):
        return None
    fields: Final = usage.model_dump()
    if not ResponseAPILoggingUtils.is_response_api_usage(fields):
        return None
    return ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(fields)


def _systemone_usage(result: object) -> Usage | None:
    if not isinstance(result, DecisionsResponse) or result.usage is None:
        return None
    return decisions_usage(result.usage).model_copy(update=result.usage.model_extra)


def _billed_usage(result: object) -> Usage | None:
    image_usage: Final = _image_usage(result.usage) if isinstance(result, ImageResponse) else None
    return image_usage or get_usage_object(completion_response=result)


def _with_failed_attempts_cost(breakdown: CostBreakdown, own_cost: float, failed_attempts_cost: float) -> CostBreakdown:
    return breakdown | CostBreakdown(
        total_cost=own_cost + failed_attempts_cost,
        additional_costs={**breakdown.get("additional_costs", {}), "failed_attempts_cost": failed_attempts_cost},
    )


def _cached_cost_breakdown(served: CostBreakdown | None, failed_attempts: tuple[ServedRound, ...]) -> CostBreakdown:
    cached: Final = _cache_hit_cost_breakdown(served)
    if not failed_attempts:
        return cached
    return _with_failed_attempts_cost(cached, 0.0, sum(cost for _, cost in failed_attempts))


def _finalized_cost_of(logging_obj: object) -> FinalizedCost | None:
    """Duck-typed logging objects (and test doubles) carry no finalized cost."""
    finalized: Final = getattr(logging_obj, "finalized_cost", None)
    return finalized if isinstance(finalized, FinalizedCost) else None


def get_standard_logging_object_payload(
    kwargs: dict | None,
    init_response_obj: object,
    start_time: dt_object,
    end_time: dt_object,
    logging_obj: Logging,
    status: StandardLoggingPayloadStatus,
    error_str: str | None = None,
    original_exception: Exception | None = None,
    standard_built_in_tools_params: StandardBuiltInToolsParams | None = None,
) -> StandardLoggingPayload | None:
    try:
        kwargs = kwargs or {}

        response_obj, hidden_params = _extract_response_obj_and_hidden_params(init_response_obj, original_exception)

        # standardize this function to be used across, s3, dynamoDB, langfuse logging
        litellm_params: Final = kwargs.get("litellm_params", {}) or {}
        proxy_server_request: Final = litellm_params.get("proxy_server_request") or {}

        # Merge both litellm_metadata and metadata to get complete metadata
        metadata: Final[dict] = StandardLoggingPayloadSetup.merge_litellm_metadata(litellm_params)

        completion_start_time: Final = kwargs.get("completion_start_time", end_time)
        call_type: Final = kwargs.get("call_type")
        cache_hit: Final = kwargs.get("cache_hit", False)
        # Extract usage as a plain dict, avoiding Pydantic round-trip
        raw_usage_dict: Final = StandardLoggingPayloadSetup.get_usage_as_dict(
            response_obj=None if is_unbilled_non_inference_call(call_type, metadata, response_obj) else response_obj,
            combined_usage_object=cast(Usage | None, kwargs.get("combined_usage_object"))
            or (batch_chat_usage(init_response_obj) if isinstance(init_response_obj, LiteLLMBatch) else None)
            or _systemone_usage(init_response_obj),
        )
        usage_dict: Final = (
            {**raw_usage_dict, "output_image_count": len(init_response_obj.data)}
            if isinstance(init_response_obj, ImageResponse) and init_response_obj.data
            else raw_usage_dict
        )

        id = response_obj.get("id") or kwargs.get("litellm_call_id")

        _model_id: Final = metadata.get("model_info", {}).get("id", "")
        _model_group: Final = metadata.get("model_group", "")

        request_tags: Final = StandardLoggingPayloadSetup.get_request_tags(
            litellm_params=litellm_params, proxy_server_request=proxy_server_request
        )
        request_model_access_groups: Final = request_model_access_groups_from_litellm_params(litellm_params)

        # cleanup timestamps
        (
            start_time_float,
            end_time_float,
            completion_start_time_float,
        ) = StandardLoggingPayloadSetup.cleanup_timestamps(
            start_time=start_time,
            end_time=end_time,
            completion_start_time=completion_start_time,
        )
        response_time: Final = StandardLoggingPayloadSetup.get_response_time(
            start_time_float=start_time_float,
            end_time_float=end_time_float,
            completion_start_time_float=completion_start_time_float,
            stream=kwargs.get("stream", False),
        )
        # clean up litellm metadata
        selected_provider: Final = kwargs.get("custom_llm_provider")
        base_metadata: Final = StandardLoggingPayloadSetup.get_standard_logging_metadata(
            metadata=metadata,
            litellm_params=litellm_params,
            prompt_integration=kwargs.get("prompt_integration", None),
            applied_guardrails=kwargs.get("applied_guardrails", None),
            mcp_tool_call_metadata=kwargs.get("mcp_tool_call_metadata", None),
            vector_store_request_metadata=kwargs.get("vector_store_request_metadata", None),
            usage_object=usage_dict,
            proxy_server_request=proxy_server_request,
            start_time=start_time,
            response_id=id,
            custom_llm_provider=selected_provider if isinstance(selected_provider, str) else None,
            is_silent_experiment=logging_obj.is_silent_experiment is True,
        )
        subscription_details: Final = {**logging_obj.model_call_details, **_METADATA_MAPPING.validate_python(kwargs)}
        clean_metadata: Final[StandardLoggingMetadata] = {
            **base_metadata,
            "claude_subscription_usage": claude_subscription_usage(subscription_details, init_response_obj),
        }
        _request_body: Final = proxy_server_request.get("body", {})
        end_user_id: Final = clean_metadata["user_api_key_end_user_id"] or _request_body.get(
            "user", None
        )  # maintain backwards compatibility with old request body check

        if cache_hit is True or served_from_cache(init_response_obj):
            id = f"{id}_cache_hit{time.time()}"  # do not duplicate the request id
        uncached_price: Final = logging_obj.uncached_price(result=init_response_obj) if cache_hit is True else None
        saved_cache_cost: Final = (uncached_price.cost if uncached_price is not None else None) or 0.0

        ## Get model cost information ##
        configured_base_model: Final = get_base_model_from_metadata(model_call_details=kwargs)
        spilled_over: Final = logging_obj.spilled_over_ptu_for(init_response_obj)
        # The router overrides completion_response.model to the model-group alias before this payload is
        # built, so cost-map lookup via that alias misses and the deployment model stands in for base_model.
        # A PTU request Azure spilled onto pay-as-you-go capacity is billed at the served model's rates,
        # not the deployment's own entry, so that fallback is skipped there.
        base_model: Final = (
            metadata.get("deployment") if configured_base_model is None and not spilled_over else configured_base_model
        )
        custom_pricing: Final = False if spilled_over else logging_obj.custom_pricing_for(init_response_obj)
        raw_response_cost: Final = kwargs.get("response_cost")
        numeric_response_cost: Final = raw_response_cost if isinstance(raw_response_cost, int | float) else None
        priced_response_cost: Final = finite_cost(numeric_response_cost)
        if numeric_response_cost is not None and priced_response_cost is None:
            verbose_logger.warning(
                "Logging a non-finite response_cost=%s as 0 for litellm_call_id=%s",
                numeric_response_cost,
                single_log_line(logging_obj.litellm_call_id),
            )
        llm_response_cost: Final[float] = priced_response_cost or 0.0
        guardrail_cost: Final = guardrail_information_cost(metadata.get("standard_logging_guardrail_information"))
        finalized_cost: Final = _finalized_cost_of(logging_obj)
        response_cost: Final[float] = (
            finalized_cost.amount if finalized_cost is not None else llm_response_cost + guardrail_cost
        )

        # clean up litellm hidden params
        clean_hidden_params: Final = StandardLoggingPayloadSetup.get_hidden_params(hidden_params)
        if cache_hit is True or (clean_hidden_params["response_cost"] is None and raw_response_cost is not None):
            clean_hidden_params["response_cost"] = llm_response_cost
        if clean_hidden_params["litellm_model_name"] is None:
            clean_hidden_params["litellm_model_name"] = logging_obj.routed_deployment_model()
        if clean_hidden_params["litellm_overhead_time_ms"] is None and status == "success":
            # /v1/messages dict results and the bridge stream wrappers keep it on the logging object;
            # failure payloads stay None like every response type that carries its own _hidden_params
            timing_metrics: Final[Mapping[str, float]] = getattr(logging_obj, "response_timing_metrics", None) or {}
            clean_hidden_params["litellm_overhead_time_ms"] = timing_metrics.get("litellm_overhead_time_ms")
        # the overhead above was stamped when the stream object came back, before any chunk was
        # read; the proxy's work on the first chunk (hook, cost injection, serialization) is the
        # delay the client sees on every chunk, so only that one is added, never a sum over chunks
        first_chunk_overhead_ms: Final = getattr(logging_obj, "first_chunk_overhead_ms", None)
        stamped_overhead_ms: Final = clean_hidden_params["litellm_overhead_time_ms"]
        if status == "success" and stamped_overhead_ms is not None and isinstance(first_chunk_overhead_ms, float):
            clean_hidden_params["litellm_overhead_time_ms"] = round(stamped_overhead_ms + first_chunk_overhead_ms, 4)

        model_cost_information: Final = StandardLoggingPayloadSetup.get_model_cost_information(
            base_model=base_model,
            custom_pricing=custom_pricing,
            custom_llm_provider=kwargs.get("custom_llm_provider"),
            init_response_obj=init_response_obj,
            api_base=litellm_params.get("api_base"),
            router_model_id=logging_obj.get_router_model_id(),
            api_key=logging_obj.model_info_api_key,
            custom_model_info=logging_obj.custom_model_info if custom_pricing else None,
        )

        error_information, error_str = StandardLoggingPayloadSetup.get_error_information_for_logging_payload(
            metadata=metadata,
            original_exception=original_exception,
            error_str=error_str,
        )

        ## get final response object ##
        final_response_obj: Final = StandardLoggingPayloadSetup.get_final_response_obj(
            response_obj=response_obj,
            init_response_obj=init_response_obj,
            kwargs=kwargs,
        )

        stream: bool | None = logging_obj.passthrough_stream
        if (
            kwargs.get("complete_streaming_response") is not None
            or kwargs.get("async_complete_streaming_response") is not None
        ) and kwargs.get("stream") is True:
            stream = True

        # Reconstruct full model name with provider prefix for logging
        # This ensures Bedrock models like "us.anthropic.claude-3-5-sonnet-20240620-v1:0"
        # are logged as "bedrock/us.anthropic.claude-3-5-sonnet-20240620-v1:0"
        custom_llm_provider: Final = cast(  # cast-ok: provider name is caller-provided
            str | None, kwargs.get("custom_llm_provider")
        )
        model_name = reconstruct_model_name(kwargs.get("model", "") or "", custom_llm_provider, metadata)
        response_model_name: str | None = None
        if isinstance(final_response_obj, dict):
            response_model_name = final_response_obj.get("model")

        from litellm.llms.azure_ai.common_utils import AzureFoundryModelInfo
        from litellm.llms.fireworks_ai.common_utils import get_fireworks_served_model

        requested_model: Final = kwargs.get("model")
        router_served_model: Final = AzureFoundryModelInfo.get_model_router_selected_model(hidden_params) or (
            get_fireworks_served_model(hidden_params) if custom_llm_provider == "fireworks_ai" else None
        )
        if router_served_model is not None:
            model_name = router_served_model
        elif (
            AzureFoundryModelInfo.is_model_router_call(model=requested_model, hidden_params=hidden_params)
            and isinstance(response_model_name, str)
            and response_model_name
        ):
            model_name = response_model_name

        request_cost_breakdown: Final = (
            finalized_cost.logging_breakdown()
            if finalized_cost is not None
            else cost_breakdown_with_guardrail(
                (
                    _cached_cost_breakdown(uncached_price.cost_breakdown, logging_obj.failed_attempts_billed_on_success)
                    if uncached_price is not None
                    else logging_obj.cost_breakdown
                ),
                guardrail_cost,
            )
        )
        captured_baseline: Final = logging_obj.baseline_observation
        autorouter_savings: Final = (
            None
            if status != "success" or cache_hit or logging_obj.baseline_cache_context is not None
            else _autorouter_savings_for_payload(
                request_metadata=metadata,
                model=model_name,
                custom_llm_provider=custom_llm_provider,
                model_id=_model_id,
                usage_object=usage_dict,
                cost_breakdown=request_cost_breakdown,
            )
        )

        payload: Final[StandardLoggingPayload] = StandardLoggingPayload(
            **(
                classifier_audit_fields(
                    MappingProxyType(
                        {
                            "classifier_input": logging_obj.classifier_input if logs_provider_request() else None,
                            "originating_request_masked": logged_request_body(
                                proxy_server_request.get("originating_request_masked")
                            ),
                        }
                    )
                )
                if is_classifier_call(call_type or "", litellm_params) and not should_redact_message_logging(kwargs)
                else ClassifierAudit()
            ),
            id=str(id),
            litellm_call_id=kwargs.get("litellm_call_id") or litellm_params.get("litellm_call_id"),
            trace_id=StandardLoggingPayloadSetup.get_standard_logging_payload_trace_id(
                logging_obj=logging_obj,
                litellm_params=litellm_params,
            ),
            session_id=StandardLoggingPayloadSetup.get_standard_logging_payload_session_id(
                logging_obj=logging_obj,
                litellm_params=litellm_params,
            ),
            litellm_version=litellm_version,
            call_type=call_type or "",
            cache_hit=cache_hit,
            stream=stream,
            status=status,
            status_fields=_get_status_fields(
                status=status,
                guardrail_information=metadata.get("standard_logging_guardrail_information", None),
                error_str=error_str,
            ),
            custom_llm_provider=custom_llm_provider,
            saved_cache_cost=saved_cache_cost,
            startTime=start_time_float,
            endTime=end_time_float,
            completionStartTime=completion_start_time_float,
            response_time=response_time,
            model=model_name,
            metadata=clean_metadata,
            cache_key=clean_hidden_params["cache_key"],
            cost_finalized=finalized_cost is not None,
            response_cost=response_cost,
            cost_breakdown=request_cost_breakdown,
            autorouter_savings=autorouter_savings,
            autorouter_savings_estimate=(
                {
                    "version": 3,
                    "status": "unknown",
                    "reason": "pending_projection",
                }
                if captured_baseline is not None
                else (
                    {
                        "version": 1,
                        "status": "estimated" if autorouter_savings is not None else "unknown",
                        "reason": "uncached_usage" if autorouter_savings is not None else "baseline_unavailable",
                    }
                    if metadata.get("routing_decision")
                    else None
                )
            ),
            autorouter_baseline_observation=(
                captured_baseline.model_dump_json() if captured_baseline is not None else None
            ),
            total_tokens=usage_dict.get("total_tokens", 0),
            prompt_tokens=usage_dict.get("prompt_tokens", 0),
            completion_tokens=usage_dict.get("completion_tokens", 0),
            request_tags=request_tags,
            request_model_access_groups=request_model_access_groups,
            end_user=end_user_id,
            api_base=StandardLoggingPayloadSetup.strip_trailing_slash(litellm_params.get("api_base", "")) or "",
            model_group=_model_group,
            model_id=_model_id,
            requester_ip_address=clean_metadata.get("requester_ip_address", None),
            user_agent=clean_metadata.get("user_agent", None),
            messages=(
                logging_obj.truncated_messages_for_logging
                if logging_obj.truncated_messages_for_logging is not None
                else logged_request_messages(
                    truncate_base64_in_messages(
                        StandardLoggingPayloadSetup.append_system_prompt_messages(
                            kwargs=kwargs, messages=kwargs.get("messages")
                        )
                    )
                )
            ),
            response=final_response_obj,
            model_parameters={
                **ModelParamHelper.get_standard_logging_model_parameters(kwargs.get("optional_params", None) or {}),
                **(logging_obj.passthrough_model_parameters or {}),
            },
            hidden_params=clean_hidden_params,
            model_map_information=model_cost_information,
            error_str=error_str,
            error_information=error_information,
            response_cost_failure_debug_info=kwargs.get("response_cost_failure_debug_information"),
            zero_cost_diagnostic=kwargs.get("zero_cost_diagnostic"),
            guardrail_information=metadata.get("standard_logging_guardrail_information", None),
            standard_built_in_tools_params=standard_built_in_tools_params,
        )
        # emit_standard_logging_payload(payload) - Moved to success_handler to prevent double emitting

        if logging_obj.recovered_provider_errors:
            with_recovered: Final[StandardLoggingPayload] = {
                **payload,
                "recovered_provider_errors": recovered_provider_errors_for_logging(
                    logging_obj.recovered_provider_errors, redact=should_redact_message_logging(kwargs)
                ),
            }
            return with_recovered
        return payload
    except Exception as e:
        verbose_logger.exception("Error creating standard logging object - %s", e)
        return None


def emit_standard_logging_payload(payload: StandardLoggingPayload):
    if os.getenv("LITELLM_PRINT_STANDARD_LOGGING_PAYLOAD"):
        try:
            print(json.dumps(payload, indent=4, default=str), flush=True)  # noqa: T201
        except Exception as e:  # noqa: BLE001 # Safe catch-all for verbose logging
            verbose_logger.exception("Error serializing standard logging payload for debug output: %s", e)


def get_standard_logging_metadata(
    metadata: dict[str, Any] | None,
) -> StandardLoggingMetadata:
    """
    Clean and filter the metadata dictionary to include only the specified keys in StandardLoggingMetadata.

    Args:
        metadata (Optional[Dict[str, Any]]): The original metadata dictionary.

    Returns:
        StandardLoggingMetadata: A StandardLoggingMetadata object containing the cleaned metadata.

    Note:
        - If the input metadata is None or not a dictionary, an empty StandardLoggingMetadata object is returned.
        - If 'user_api_key' is present in metadata and is a valid SHA256 hash, it's stored as 'user_api_key_hash'.
    """
    # Initialize with default values
    clean_metadata: Final = StandardLoggingMetadata(
        user_api_key_hash=None,
        user_api_key_alias=None,
        user_api_key_spend=None,
        user_api_key_max_budget=None,
        user_api_key_budget_reset_at=None,
        user_api_key_user_spend=None,
        user_api_key_user_max_budget=None,
        user_api_key_team_spend=None,
        user_api_key_team_max_budget=None,
        user_api_key_team_id=None,
        user_api_key_org_id=None,
        user_api_key_org_alias=None,
        user_api_key_project_id=None,
        user_api_key_project_alias=None,
        user_api_key_user_id=None,
        user_api_key_user_email=None,
        user_api_key_team_alias=None,
        spend_logs_metadata=None,
        requester_ip_address=None,
        user_agent=None,
        requester_metadata=None,
        user_api_key_end_user_id=None,
        user_api_key_customer_member_id=None,
        user_api_key_customer_team_id=None,
        user_api_key_customer_org_id=None,
        prompt_management_metadata=None,
        applied_guardrails=None,
        mcp_tool_call_metadata=None,
        vector_store_request_metadata=None,
        routing_decision=None,
        usage_object=None,
        requester_custom_headers=None,
        user_api_key_request_route=None,
        cold_storage_object_key=None,
        user_api_key_auth_metadata=None,
        team_alias=None,
        team_id=None,
        kubernetes_pod_routing=None,
        used_client_oauth_token=None,
    )
    if isinstance(metadata, dict):
        # Update the clean_metadata with values from input metadata that match StandardLoggingMetadata fields
        for key in (metadata.keys() & StandardLoggingMetadata.__annotations__.keys()) - {"is_silent_experiment"}:
            clean_metadata[key] = metadata[key]

        if metadata.get("user_api_key") is not None:
            if is_valid_sha256_hash(str(metadata.get("user_api_key"))):
                clean_metadata["user_api_key_hash"] = metadata.get("user_api_key")  # this is the hash
    return clean_metadata


def scrub_sensitive_keys_in_metadata(litellm_params: dict | None):
    if litellm_params is None:
        litellm_params = {}

    metadata: Final = litellm_params.get("metadata", {}) or {}

    ## Extract provider-specific callable values (like langfuse_masking_function)
    ## Store them separately so only the intended logger can access them
    ## This prevents callables from leaking to other logging integrations
    if "langfuse_masking_function" in metadata:
        masking_fn: Final = metadata.pop("langfuse_masking_function", None)
        if callable(masking_fn):
            litellm_params["_langfuse_masking_function"] = masking_fn
        litellm_params["metadata"] = metadata

    return dict(without_request_price_mark(litellm_params))


@lru_cache(maxsize=16)
def _get_traceback_str_for_error(error_str: str) -> str:
    """
    function wrapped with lru_cache to limit the number of times `traceback.format_exc()` is called
    """
    return traceback.format_exc()


from decimal import Decimal

# used for unit testing
from typing import Any


def create_dummy_standard_logging_payload() -> StandardLoggingPayload:
    # First create the nested objects with proper typing
    model_info: Final = StandardLoggingModelInformation(model_map_key="gpt-3.5-turbo", model_map_value=None)

    metadata: Final = StandardLoggingMetadata(
        user_api_key_hash="test_hash",
        user_api_key_alias="test_alias",
        user_api_key_team_id="test_team",
        user_api_key_user_id="test_user",
        user_api_key_team_alias="test_team_alias",
        user_api_key_user_spend=None,
        user_api_key_user_max_budget=None,
        user_api_key_team_spend=None,
        user_api_key_team_max_budget=None,
        user_api_key_org_id=None,
        spend_logs_metadata=None,
        requester_ip_address="127.0.0.1",
        requester_metadata=None,
        user_api_key_end_user_id="test_end_user",
        kubernetes_pod_routing=None,
    )

    hidden_params: Final = StandardLoggingHiddenParams(
        model_id=None,
        cache_key=None,
        api_base=None,
        response_cost=None,
        additional_headers=None,
        litellm_overhead_time_ms=None,
        batch_models=None,
        batch_successful_requests=None,
        batch_failed_requests=None,
        litellm_model_name=None,
        usage_object=None,
    )

    # Convert numeric values to appropriate types
    response_cost: Final = Decimal("0.1")
    start_time: Final = Decimal("1234567890.0")
    end_time: Final = Decimal("1234567891.0")
    completion_start_time: Final = Decimal("1234567890.5")
    saved_cache_cost: Final = Decimal("0.0")

    # Create messages and response with proper typing
    messages: Final[list[dict[str, str]]] = [{"role": "user", "content": "Hello, world!"}]
    response: Final[dict[str, list[dict[str, dict[str, str]]]]] = {"choices": [{"message": {"content": "Hi there!"}}]}

    # Main payload initialization
    return StandardLoggingPayload(
        id="test_id",
        call_type="completion",
        stream=False,
        response_cost=response_cost,
        autorouter_savings=None,
        response_cost_failure_debug_info=None,
        zero_cost_diagnostic=None,
        status="success",
        total_tokens=int(DEFAULT_MOCK_RESPONSE_PROMPT_TOKEN_COUNT + DEFAULT_MOCK_RESPONSE_COMPLETION_TOKEN_COUNT),
        prompt_tokens=int(DEFAULT_MOCK_RESPONSE_PROMPT_TOKEN_COUNT),
        completion_tokens=int(DEFAULT_MOCK_RESPONSE_COMPLETION_TOKEN_COUNT),
        startTime=start_time,
        endTime=end_time,
        completionStartTime=completion_start_time,
        model_map_information=model_info,
        model="gpt-3.5-turbo",
        model_id="model-123",
        model_group="openai-gpt",
        custom_llm_provider="openai",
        api_base="https://api.openai.com",
        metadata=metadata,
        cache_hit=False,
        cache_key=None,
        saved_cache_cost=saved_cache_cost,
        request_tags=[],
        request_model_access_groups=(),
        end_user=None,
        requester_ip_address="127.0.0.1",
        messages=messages,
        response=response,
        error_str=None,
        model_parameters={"stream": True},
        hidden_params=hidden_params,
    )
