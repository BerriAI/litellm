import asyncio
import contextlib
import copy
import itertools
import json
import logging
import math
import time
from collections.abc import (
    AsyncGenerator,
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Coroutine,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
    Sequence,
    Sized,
)
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache, partial, reduce
from http import HTTPStatus
from itertools import chain
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    Literal,
    NamedTuple,
    Protocol,
    TypeAlias,
    TypeVar,
    cast,  # noqa: TID251  # _pre_call_with_fallbacks receives general_settings as a legacy bare dict
    runtime_checkable,
)
from urllib.parse import urlparse

import anyio
import httpx
import meteorjson
from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Receive, Scope, Send
from typing_extensions import Never

import litellm
from litellm._logging import (
    client_message_status_text,
    redact_aws_sigv4_echoes,
    redact_aws_sigv4_echoes_in_fields,
    redact_internal_details_from_client_message,
    verbose_proxy_logger,
)
from litellm._uuid import uuid
from litellm.anthropic_interface.exceptions import AnthropicErrorSseFrame, anthropic_error_sse_frame
from litellm.constants import (
    CHAT_COMPLETIONS_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS,
    CHAT_COMPLETIONS_DISCONNECT_DRAIN_PROVIDERS,
    CHAT_COMPLETIONS_MAX_DETACHED_STREAM_DRAINS,
    DD_TRACER_STREAMING_CHUNK_YIELD_RESOURCE,
    DEFAULT_MAX_RECURSE_DEPTH,
    IMAGE_CALL_TYPES,
    LITELLM_CLIENT_DISCONNECT_DETAIL,
    LITELLM_DETAILED_TIMING,
    LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED,
    LITELLM_MODEL_PREFIX_HIDDEN_PARAM,
    MAX_LITELLM_CALL_ID_LENGTH,
    MAX_MODEL_NAME_HEADER_LENGTH,
    MAX_PAYLOAD_SIZE_FOR_DEBUG_LOG,
    NON_INFERENCE_CALL_TYPES,
    PROVIDER_REQUEST_ID_HEADERS,
    RETURN_RAW_MODEL_NAME_METADATA_KEY,
    SEMANTIC_CACHE_SCOPE_HEADER,
    STREAM_SSE_DATA_PREFIX,
    STREAM_SSE_KEEPALIVE_PING_BYTES,
    UNSAFE_PROXY_RESPONSE_HEADERS,
)
from litellm.cost.shared.guardrail_cost import (
    distinct_guardrail_entries,
    guardrail_entries,
    guardrail_information_cost,
    is_str_keyed_dict,
    new_guardrail_entries,
    object_items,
    object_mapping,
    proxy_recorded_entries,
)
from litellm.google_genai.streaming_iterator import (
    AsyncCustomGenerateContentStreamingIterator,
    BaseGoogleGenAIGenerateContentStreamingIterator,
)
from litellm.integrations.custom_guardrail import GUARDRAIL_REFUSAL_ERRORS, CustomGuardrail, ModifyResponseException
from litellm.integrations.custom_logger import subclass_overrides_hook
from litellm.integrations.custom_logger_v2.enums import Field, Hook
from litellm.integrations.custom_logger_v2.legacy import hook_subscribers
from litellm.integrations.otel.runtime import phase_event, stamp_server_span_metadata
from litellm.litellm_core_utils.add_retry_fallback_headers import (
    HiddenParamsAsyncIteratorWrapper,
    get_hidden_params_dict,
)
from litellm.litellm_core_utils.agentic_followup_failure import is_agentic_followup_failure
from litellm.litellm_core_utils.bug_report import (
    allowlisted,
    bug_report_notice,
    should_report_bug,
    strip_bug_report_notice,
)
from litellm.litellm_core_utils.clientside_credential_handler import with_fallback_entry_holdings
from litellm.litellm_core_utils.cloud_storage_security import (
    file_id_embeds_s3_uri_matching,
    is_managed_s3_uri,
    media_file_ids,
    names_an_unlisted_s3_bucket,
    s3_media_uris,
)
from litellm.litellm_core_utils.core_helpers import (
    FinishEvidence,
    attribute_or_none,
    finish_evidence_of,
    finite_cost,
    get_or_create_metadata_bucket,
    has_attributes,
    http_error_status,
    independent_snapshot,
    is_expected_client_error,
    lax_bool,
    map_finish_reason,
    process_response_headers,
    proxy_request_headers,
    redact_nested_match_and_regex_keys,
    require_attributes,
    stream_cost_injection_requested,
    without,
)
from litellm.litellm_core_utils.dd_tracing import NullTracer, tracer
from litellm.litellm_core_utils.get_supported_openai_params import (
    get_supported_openai_params,
)
from litellm.litellm_core_utils.hidden_params import fireworks_provider_headers
from litellm.litellm_core_utils.internal_call_metadata import is_unbilled_non_inference_call_from_params
from litellm.litellm_core_utils.litellm_logging import AgenticSubCallCost, BilledRoundsDispatch
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.llm_response_utils.get_headers import (
    get_response_headers,
)
from litellm.litellm_core_utils.prompt_templates.file_id_utils import configuration_update_tool_definitions
from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.litellm_core_utils.served_output_texts import (
    record_served_output_texts,
    served_output_texts,
)
from litellm.litellm_core_utils.stream_cost_injection import (
    completion_cost_or_none,
    inject_cost_into_sse_frame_str,
    inject_cost_into_usage_dict,
    logging_obj_cost_or_none,
    openai_stream_usage,
    process_chunk_with_cost_injection,
    stream_usage_for_event,
    streamed_usage_cost,
)
from litellm.litellm_core_utils.streaming_chunk_builder_utils import ChunkProcessor
from litellm.litellm_core_utils.streaming_handler import (
    CustomStreamWrapper,
    backfill_missing_cache_usage_fields,
)
from litellm.litellm_core_utils.tool_fields import DropPolicy, MalformedField, drop_policy, resolve_tool_fields
from litellm.llms.a2a.common_utils import extract_text_from_a2a_response
from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler
from litellm.llms.anthropic.messages.utils import MessagesKeyHashStamp, messages_key_hash_stamp
from litellm.llms.custom_httpx.http_handler import decode_error_body
from litellm.llms.custom_httpx.stream_close import SupportsAclose, SupportsClose, aclose_if_supported
from litellm.llms.openai.common_utils import NON_IDEMPOTENT_CREATES, CreatedResource, create_may_already_exist
from litellm.llms.openai.responses.guardrail_translation.handler import OpenAIResponsesHandler
from litellm.proxy._types import (
    LiteLLMRoutes,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
    openai_error_body_code,
    proxy_exception_status_code,
)
from litellm.proxy.anthropic_endpoints.answered_status import is_provider_overload, with_openai_overload_status
from litellm.proxy.auth.auth_checks import (
    can_key_call_resolved_model,
    is_model_cost_zero,
    names_vector_stores,
    request_skips_budget_checks,
    tag_max_budget_check_for_tags,
    vector_store_access_check_for_request,
)
from litellm.proxy.auth.auth_utils import (
    check_response_size_is_safe,
    client_side_s3_bucket_check,
    get_request_route,
    is_request_body_safe,
)
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.bug_report_config import build_proxy_bug_report
from litellm.proxy.common_utils.callback_utils import (
    get_logging_caching_headers,
    get_remaining_tokens_and_requests_from_request_data,
)
from litellm.proxy.common_utils.customer_budget_headers import customer_budget_headers
from litellm.proxy.common_utils.error_body_call_id import JSON_OBJECT, error_body_call_id, with_call_id
from litellm.proxy.common_utils.google_error_payload import (
    google_error_body,
    google_late_body_chunk,
    google_late_error_chunk,
)
from litellm.proxy.common_utils.http_parsing_utils import (
    get_client_requested_model,
    get_tags_from_request_body,
    resolve_inference_model,
)
from litellm.proxy.common_utils.openai_error_payload import (
    LITELLM_CALL_ID_HEADER,
    SHOULD_RETRY_HEADER,
    OverloadedProxyException,
    ProxyHeadersHTTPException,
    attribute_of,
    detail_error_param,
    error_status_code,
    is_error_kind,
    openai_error_param,
    openai_error_type,
    redacted_provider_specific_fields,
    relayable_headers,
    relayed_provider_specific_fields,
    sendable_headers,
    under_caller_headers,
    with_notice_when_the_create_may_exist,
)
from litellm.proxy.common_utils.proxy_rate_limit_error import (
    ATTEMPTED_FALLBACKS_HEADER,
    rate_limit_fallback_from_request_data,
    rate_limit_fallback_headers,
)
from litellm.proxy.common_utils.responses_stream_errors import (
    SSE_LINE_BREAK,
    ResponsesStreamErrorState,
    sse_error_object,
)
from litellm.proxy.common_utils.sse_keepalive import (
    SSE_COMMENT_PING_BYTES,
    SSE_STREAM_START_TAIL,
    advance_sse_tail,
    coerce_keepalive_interval,
    resolve_ttft_keepalive_interval,
    seal_open_sse_frame,
    wrap_sse_stream_with_keepalive_pings,
)
from litellm.proxy.dd_span_tagger import DDSpanTagger
from litellm.proxy.guardrails.auto_router_compression import arm_pre_call as _arm_auto_router_compression
from litellm.proxy.guardrails.latency_added import CallBeside
from litellm.proxy.hooks.model_capacity_native import NativeDynamicRateLimiter
from litellm.proxy.hooks.parallel_request_limiter_v3 import (
    ParallelRequestLimiterHook,
    get_or_create_request_stash,
)
from litellm.proxy.hooks.proxy_track_cost_callback import failure_row_response_cost
from litellm.proxy.native_compaction import with_proxy_compaction_executor
from litellm.proxy.openai_files_endpoints.common_utils import (
    ManagedResourceAccessChecker,
    is_base64_encoded_unified_file_id,
)
from litellm.proxy.route_llm_request import (
    endpoint_unsupported_by_model,
    raise_if_body_param_mistyped,
    route_request,
)
from litellm.proxy.spend_tracking.budget_reservation import release_budget_reservation_on_cancel
from litellm.proxy.spend_tracking.cost_finalization import finalize_proxy_response_cost, prepare_response_cost
from litellm.proxy.telemetry.request_context import bind_call_id as bind_telemetry_call_id
from litellm.proxy.utils import (  # noqa: F401  # legacy module exports
    HookRun,
    LateStreamChunkHookWatch,
    ProxyLogging,
    _check_and_merge_model_level_guardrails,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    check_and_merge_model_level_guardrails,
    hook_fields,
    routes_through_apply_guardrail,
    run_hook_subscribers,
    unified_guardrail,
)
from litellm.responses.mcp.parked_stream_dispatch import ParkedSuccess, in_flight_round_biller, parked_success
from litellm.responses.streaming_iterator import (
    OutlivesItsConsumer,
    partial_responses_incomplete_event_on_disconnect,
    provider_request_id_headers_of_responses_stream,
    settle_responses_stream_after_consumer_left,
    spawn_logging_task,
)
from litellm.router import Router
from litellm.router_api import RoutingContext, fallback_target_name
from litellm.router_strategy.auto_router.auto_router_model_naming import AUTO_ROUTER_MODEL_PREFIX
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.interactions import InteractionsAPIResponse
from litellm.types.llms.openai import ResponseIncompleteEvent
from litellm.types.router import RouterRateLimitError
from litellm.types.router_weights import RouterWeights, validate_router_weights
from litellm.types.semantic_cache import semantic_cache_policy

_LateResponseT = TypeVar("_LateResponseT")
_LlmCallT = TypeVar("_LlmCallT")
_ResponseT = TypeVar("_ResponseT")
_ChunkT = TypeVar("_ChunkT")
_ProcessedT = TypeVar("_ProcessedT")

KNOWN_PROXY_ROUTES: Final = frozenset(
    route for member in LiteLLMRoutes for route in member.value if route.startswith("/")
)
_OPENAI_OVERLOAD_ROUTE_TYPES: Final = frozenset({"acompletion", "atext_completion", "aresponses"})

ProxyRouteType: TypeAlias = Literal[
    "acompletion",
    "aembedding",
    "aresponses",
    "_arealtime",
    "_aresponses_websocket",
    "acreate_realtime_client_secret",
    "acreate_realtime_translation_client_secret",
    "arealtime_calls",
    "arealtime_translation_calls",
    "aget_responses",
    "adelete_responses",
    "acancel_responses",
    "acompact_responses",
    "acreate_batch",
    "aretrieve_batch",
    "alist_batches",
    "acancel_batch",
    "afile_content",
    "afile_retrieve",
    "afile_delete",
    "atext_completion",
    "acreate_fine_tuning_job",
    "acancel_fine_tuning_job",
    "alist_fine_tuning_jobs",
    "aretrieve_fine_tuning_job",
    "alist_input_items",
    "aimage_edit",
    "agenerate_content",
    "agenerate_content_stream",
    "allm_passthrough_route",
    "avector_store_search",
    "avector_store_create",
    "avector_store_retrieve",
    "avector_store_list",
    "avector_store_update",
    "avector_store_delete",
    "avector_store_file_create",
    "avector_store_file_list",
    "avector_store_file_retrieve",
    "avector_store_file_content",
    "avector_store_file_update",
    "avector_store_file_delete",
    "aocr",
    "asearch",
    "adecisions",
    "asystemone",
    "aextraction",
    "avideo_generation",
    "avideo_list",
    "avideo_status",
    "avideo_content",
    "avideo_remix",
    "avideo_create_character",
    "avideo_get_character",
    "avideo_edit",
    "avideo_extension",
    "acreate_container",
    "alist_containers",
    "aingest",
    "aretrieve_container",
    "adelete_container",
    "aupload_container_file",
    "alist_container_files",
    "aretrieve_container_file",
    "adelete_container_file",
    "aretrieve_container_file_content",
    "acreate_skill",
    "alist_skills",
    "aget_skill",
    "adelete_skill",
    "anthropic_messages",
    "acreate_interaction",
    "aget_interaction",
    "adelete_interaction",
    "acancel_interaction",
    "acreate_agent",
    "alist_agents",
    "aget_agent",
    "adelete_agent",
    "alist_agent_versions",
    "asend_message",
    "call_mcp_tool",
    "acreate_eval",
    "alist_evals",
    "aget_eval",
    "aupdate_eval",
    "adelete_eval",
    "acancel_eval",
    "acreate_run",
    "alist_runs",
    "aget_run",
    "acancel_run",
    "adelete_run",
]

# Type alias for streaming chunk serializer (chunk after hooks + cost injection -> wire format)
StreamChunkSerializer = Callable[[object], str]
# Type alias for streaming error serializer (ProxyException -> wire format)
StreamErrorSerializer = Callable[[ProxyException], str]

if TYPE_CHECKING:
    from litellm.proxy.proxy_server import ProxyConfig as _ProxyConfig

    ProxyConfig = _ProxyConfig
else:
    ProxyConfig = Any
from litellm.litellm_core_utils.total_deadline import (
    TOTAL_TIMEOUT_FIELD,
    TOTAL_TIMEOUT_HEADER,
    InvalidTotalTimeout,
    TotalTimeout,
    TotalTimeoutExpired,
    TotalTimeoutNotApplicable,
    bounded_by_total_timeout,
    current_total_deadline,
    total_deadline,
    total_timeout_from_request,
)
from litellm.proxy.anthropic_endpoints.answered_status import with_answered_status
from litellm.proxy.anthropic_endpoints.streaming_model_restamp import (
    AnthropicStreamModelRestamper,
)
from litellm.proxy.litellm_pre_call_utils import (
    ROUTER_SCHEDULED_ROUTE_TYPES,
    SCHEDULER_PRIORITY_HEADER,
    LiteLLMProxyRequestSetup,
    add_litellm_data_to_request,
    bind_v2_request_scope,
    check_customer_request_model_access,
    customer_request_auth,
    get_metadata_variable_name,
    global_then_key_alias_target,
    is_custom_guardrail_billing_prepared,
    pre_call_served_model,
    refresh_proxy_server_request_body_snapshot,
    reject_url_valued_destination,
    sanitize_for_log,
)
from litellm.proxy.policy_engine.response_retrieval import attach_post_call_pipelines_to_retrieval
from litellm.types.litellm_params import STREAM_USAGE_INJECTED_FIELD
from litellm.types.utils import (
    CallTypes,
    Choices,
    CostBreakdown,
    ImageResponse,
    LLMResponseTypes,
    ModelResponse,
    ModelResponseStream,
    StandardLoggingPayloadErrorInformation,
    Usage,
)

# Datadog streaming spans are a no-op when ddtrace is not enabled, but the
# ``with tracer.trace(...)`` context manager still allocates a NullSpan and
# runs __enter__/__exit__ for every streamed chunk. Resolve once at import so
# the per-chunk hot path can skip the context manager entirely when tracing
# is off (the default).
_DD_STREAMING_TRACE_ENABLED: Final = not isinstance(tracer, NullTracer)


_CLIENT_DISCONNECTED_ERROR_INFORMATION: Final[StandardLoggingPayloadErrorInformation] = {
    "error_code": str(LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED),
    "error_message": "Client disconnected the request",
    "error_class": "ClientDisconnected",
}


def withheld_provider_output(response: object) -> bool:
    return getattr(response, "has_buffered_provider_output", False) is True


def _recorded_no_provider_chunk(response: object) -> bool:
    """A stream translated to another API opens with frames litellm writes itself, so a frame reaching the
    caller does not show the provider answered. The translated stream's own record of provider output does."""
    chunks: Final[object] = getattr(response, "chunks", None)
    return (isinstance(chunks, list) and not chunks) or getattr(response, "relayed_no_provider_output", False) is True


_DELEGATED_ATTRIBUTE: Final = TypeAdapter(object)


class _ProviderChunkTap:
    """Records whether the provider stream produced a chunk, which a guardrail holding the stream hides from the
    caller."""

    __slots__ = ("_source", "_upstream", "read_provider_chunk")

    def __init__(self, source: AsyncIterable[object]) -> None:
        self._source: Final = source
        self._upstream: AsyncIterator[object] | None = None
        self.read_provider_chunk = False

    def __getattr__(self, name: str) -> object:
        return _DELEGATED_ATTRIBUTE.validate_python(getattr(self._source, name))

    def __aiter__(self) -> "_ProviderChunkTap":
        return self

    async def __anext__(self) -> object:
        if self._upstream is None:
            self._upstream = self._source.__aiter__()
        chunk: Final = await self._upstream.__anext__()
        self.read_provider_chunk = self.read_provider_chunk or chunk != STREAM_SSE_KEEPALIVE_PING_BYTES
        return chunk

    async def aclose(self) -> None:
        await aclose_if_supported(self._source)

    def partial_response_on_disconnect(self) -> ResponseIncompleteEvent | None:
        return partial_responses_incomplete_event_on_disconnect(self._source)


async def close_guarded_stream(stream: object) -> None:
    if not isinstance(stream, AsyncGenerator):
        return
    with anyio.CancelScope(shield=True):
        try:
            await stream.aclose()
        except Exception as e:  # noqa: BLE001  # a failing callback cleanup must not skip the refund and finalizer
            verbose_proxy_logger.warning(
                "Closing the guarded stream after a client disconnect raised %s", type(e).__name__
            )


def _guardrail_entries_for_headers(
    request_metadata_bucket: object, logging_obj: LiteLLMLoggingObj
) -> tuple[object, ...]:
    """Guardrail entries the proxy hooks wrote on the request plus the ones the call recorded on its own logging
    object (a Bedrock deployment's native guardrail trace), each once: the hooks copy theirs into the logging object."""
    litellm_params: Final = object_mapping(logging_obj.model_call_details.get("litellm_params")) or {}
    buckets: Final = (
        object_mapping(request_metadata_bucket),
        object_mapping(litellm_params.get("metadata")),
        object_mapping(litellm_params.get("litellm_metadata")),
    )
    entries: Final = tuple(
        chain.from_iterable(
            guardrail_entries(metadata.get("standard_logging_guardrail_information"))
            for metadata in buckets
            if metadata is not None
        )
    )
    return distinct_guardrail_entries(entries)


def _failed_finalization_guardrail_cost(
    data: Mapping[str, object],
    metadata_bucket: object,
    logging_obj: LiteLLMLoggingObj,
    general_settings: Mapping[str, object],
) -> float:
    include_custom: Final = general_settings.get("bill_all_guardrail_entries_on_failure") is True and (
        is_custom_guardrail_billing_prepared(data)
    )
    params: Final = object_mapping(logging_obj.model_call_details.get("litellm_params")) or {}
    buckets: Final = (metadata_bucket, params.get("metadata"), params.get("litellm_metadata"))

    def append_bucket(billed: tuple[object, ...], bucket: object) -> tuple[object, ...]:
        raw: Final = (object_mapping(bucket) or {}).get("standard_logging_guardrail_information")
        entries: Final = guardrail_entries(raw) if include_custom else proxy_recorded_entries(raw)
        # Logging can mirror an entire bucket. Equal charges within one bucket are separate calls.
        return billed + new_guardrail_entries(billed, entries)

    billed: Final = reduce(append_bucket, buckets, ())
    return guardrail_information_cost(billed)


def resolve_litellm_call_id(client_call_id: str | None) -> str:
    if client_call_id is not None and 0 < len(client_call_id) <= MAX_LITELLM_CALL_ID_LENGTH:
        return client_call_id
    return str(uuid.uuid4())


def should_return_raw_model_name(
    request_data: Mapping[str, object], general_settings: Mapping[str, object] | None = None
) -> bool:
    return (general_settings is not None and general_settings.get("return_raw_model_name") is True) or any(
        isinstance(metadata, dict) and metadata.get(RETURN_RAW_MODEL_NAME_METADATA_KEY) is True
        for metadata in (request_data.get("metadata"), request_data.get("litellm_metadata"))
    )


_should_return_raw_model_name: Final = should_return_raw_model_name


def _client_disconnected_error_information(
    provider_request_ids: Mapping[str, str] | None,
) -> StandardLoggingPayloadErrorInformation:
    ids: Final = provider_request_ids or {}
    provider_request_id: Final = next((ids[name] for name in PROVIDER_REQUEST_ID_HEADERS if ids.get(name)), None)
    if provider_request_id is None:
        return _CLIENT_DISCONNECTED_ERROR_INFORMATION
    return {**_CLIENT_DISCONNECTED_ERROR_INFORMATION, "error_provider_request_id": provider_request_id}


def _apply_client_disconnect_metadata(
    target_metadata: object,
    error_information: StandardLoggingPayloadErrorInformation = _CLIENT_DISCONNECTED_ERROR_INFORMATION,
) -> None:
    if not is_str_keyed_dict(target_metadata):
        return
    target_metadata["client_disconnected"] = True
    target_metadata["error_information"] = dict(error_information)


def _apply_client_disconnect_to_logged_metadata(
    params: dict[str, object], error_information: StandardLoggingPayloadErrorInformation
) -> None:
    if params.get("metadata") is None:
        params["metadata"] = {}  # rebind-ok: the spend logger reads the marker from this shared request dict
    metadata: Final = params["metadata"]
    if is_str_keyed_dict(metadata):
        _apply_client_disconnect_metadata(metadata, error_information)
    litellm_metadata: Final = params.get("litellm_metadata")
    if is_str_keyed_dict(litellm_metadata) and litellm_metadata:
        _apply_client_disconnect_metadata(litellm_metadata, error_information)


async def _record_streaming_client_disconnect_if_needed(
    request: Request | None,
    request_data: dict,
    client_disconnected: bool = False,
    provider_request_ids: Mapping[str, str] | None = None,
) -> bool:
    if not client_disconnected:
        if request is None:
            return False
        try:
            disconnected: Final = await request.is_disconnected()
        except Exception:  # noqa: BLE001
            return False
        if not disconnected:
            return False

    logging_obj: Final = request_data.get("litellm_logging_obj")
    # A guardrail refused the stream before the client left, so its failure row keeps the refusal's error.
    if isinstance(logging_obj, LiteLLMLoggingObj) and logging_obj.stream_success_refused:
        return True
    error_information: Final = _client_disconnected_error_information(provider_request_ids)
    if logging_obj is not None:
        _apply_client_disconnect_to_logged_metadata(
            logging_obj.model_call_details.setdefault("litellm_params", {}), error_information
        )
        _apply_client_disconnect_to_logged_metadata(logging_obj.model_call_details, error_information)

    _apply_client_disconnect_to_logged_metadata(request_data, error_information)
    if request_data.get("litellm_params") is None:
        request_data["litellm_params"] = {}
    _apply_client_disconnect_to_logged_metadata(request_data["litellm_params"], error_information)

    verbose_proxy_logger.debug(
        "Recorded streaming client disconnect with error_code=499 for litellm_call_id=%s",
        request_data.get("litellm_call_id"),
    )
    return True


_LOGGED_MESSAGES: Final[TypeAdapter[str | Sequence[object]]] = TypeAdapter(
    str | Sequence[object], config=ConfigDict(strict=True)
)


def _is_responses_body_with_input(data: Mapping[str, object], route_type: str) -> bool:
    return route_type == "aresponses" and bool(data.get("input"))


def _messages_beside_responses_input(data: Mapping[str, object], route_type: str) -> object:
    return copy.deepcopy(data.get("messages")) if _is_responses_body_with_input(data, route_type) else None


def _logged_input_after_hooks(
    data: Mapping[str, object], route_type: str, messages_before_hooks: object
) -> Sequence[object] | None:
    """What the logged input should show once the pre-call hooks have run.

    The Responses API reads ``input``, so that is what gets logged, with every item and whatever a hook
    rewrote in it. A ``messages`` field sent beside it is logged instead only when a hook rewrote it
    (a guardrail that masks ``messages`` alone), which keeps the masked copy in the logs.
    """
    logs_input: Final = (
        _is_responses_body_with_input(data, route_type) and data.get("messages") == messages_before_hooks
    )
    try:
        return _LOGGED_MESSAGES.validate_python(data.get("input" if logs_input else "messages")) or None
    except ValidationError:
        return None


def _deferred_stream_logging_is_armed(request_data: Mapping[str, object]) -> bool:
    logging_obj: Final = request_data.get("litellm_logging_obj")
    if logging_obj is None:
        return False
    return (
        getattr(logging_obj, "_on_deferred_stream_complete", None) is not None
        and getattr(logging_obj, "_deferred_stream_complete_args", None) is not None
    )


async def _release_parked_dispatch(
    parked: tuple[object, ...], log_success: Callable[[ParkedSuccess], Awaitable[None]]
) -> None:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    match parked:
        case (BilledRoundsDispatch(dispatch=logging_coroutine),):
            GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(async_coroutine=logging_coroutine)
        case (logging_coroutine,) if asyncio.iscoroutine(logging_coroutine):
            GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(async_coroutine=logging_coroutine)
        case _ if (success := parked_success(parked)) is not None:
            await log_success(success)
        case _:
            verbose_proxy_logger.error(
                "Deferred stream logging dropped: unexpected stored args shape %s",
                tuple(type(arg).__name__ for arg in parked),
            )


def _assembled_model_came_from_a_later_chunk(chunks: Sequence[object], assembled_model: object) -> bool:
    """Report whether stream_chunk_builder picked a model the first chunk did not carry.

    Azure Model Router puts the routed model on the chunks after the first one, and the
    proxy deliberately leaves those chunks unrestamped so the builder can recover it.

    A stored chunk that carries usage is a pre-restamp copy of the one the proxy saw, so
    an alias-restamped stream reaches the builder with the same shape: a first chunk that
    disagrees with the rest. Those two are only told apart by what the client asked for.
    """
    first_chunk: Final = chunks[0]
    first_chunk_model: Final = (
        first_chunk.get("model") if isinstance(first_chunk, dict) else getattr(first_chunk, "model", None)
    )
    return (
        isinstance(first_chunk_model, str)
        and isinstance(assembled_model, str)
        and bool(assembled_model)
        and assembled_model != first_chunk_model
    )


def _assembled_model_is_the_name_the_client_asked_for(
    request_data: Mapping[str, object],
    assembled_model: object,
) -> bool:
    """Report whether the assembled model is the public name the proxy stamps onto chunks.

    That stamp is what leaves an unpriced alias on the partial response, so the deployment's
    own model has to go back on before the row is costed. Pre-call processing rewrites
    `request_data["model"]` for aliasing and routing, so the client's own name wins when it
    is there, in the same order the proxy picks the name it stamps.
    """
    client_requested_model: Final = request_data.get("_litellm_client_requested_model")
    stamped_model: Final = (
        client_requested_model if isinstance(client_requested_model, str) else request_data.get("model")
    )
    return isinstance(stamped_model, str) and assembled_model == stamped_model


async def _bill_partial_streamed_spend_on_disconnect(request_data: Mapping[str, object], response: object) -> bool:
    """
    A client disconnect throws GeneratorExit/CancelledError into the streaming
    generator, so neither the success nor the failure logging callback fires
    and the chunks already streamed (plus any sub-call cost folded into the
    logging object) would never reach spend tracking. Assemble the partial
    response from the wrapper's collected chunks and dispatch success logging
    for it; dispatch_success_handlers dedups against a natural end-of-stream
    dispatch via has_dispatched_final_stream_success.

    Awaited directly by the shielded cleanup rather than scheduled with
    create_task: the client is already gone so the extra latency is harmless,
    and an unrooted task could be garbage-collected before it bills.

    Returns True when a disconnect-time success event owns the request's
    max_parallel_requests slot release (one was dispatched here, or one had
    already been dispatched for this stream), so the caller can skip the
    explicit slot release and avoid a double release. Returns False when no
    success event fired (logging disabled, nothing streamed, assembly failed,
    or a guardrail refused the stream, whose failure log is its only spend row)
    and the caller must release the slot itself.
    """
    if litellm.disable_streaming_logging is True:
        return False
    logging_obj: Final = request_data.get("litellm_logging_obj")
    if not isinstance(logging_obj, LiteLLMLoggingObj) or logging_obj.stream_success_refused:
        return False
    if logging_obj.model_call_details.get("has_dispatched_final_stream_success"):
        # A natural end-of-stream success event already fired and released the
        # slot; do not bill again, and let the caller skip the slot release.
        return True
    partial_responses_event: Final = await asyncio.to_thread(partial_responses_incomplete_event_on_disconnect, response)
    if partial_responses_event is not None:
        verbose_proxy_logger.debug(
            "Billing partial streamed Responses API spend after client disconnect, litellm_call_id=%s",
            sanitize_for_log(logging_obj.litellm_call_id),
        )
        return await _dispatch_disconnect_billing_event(logging_obj, partial_responses_event)
    if isinstance(
        response, (BaseGoogleGenAIGenerateContentStreamingIterator, AsyncCustomGenerateContentStreamingIterator)
    ):
        return await _log_google_genai_stream_on_disconnect(logging_obj, response)
    chunks: Final[object] = getattr(response, "chunks", None)
    chunk_source: Final[object] = chunks
    if not isinstance(chunks, list) or not chunks:
        return False
    verbose_proxy_logger.debug(
        "Billing partial streamed spend for %s chunks after client disconnect, litellm_call_id=%s",
        len(chunks),
        request_data.get("litellm_call_id"),
    )
    messages: Final[object] = getattr(response, "messages", None)
    try:
        partial_response: Final = await asyncio.to_thread(
            litellm.stream_chunk_builder,
            chunks=chunks,
            messages=messages if isinstance(messages, list) else None,
            logging_obj=logging_obj,
        )
    except Exception as e:  # noqa: BLE001  # partial billing is best-effort; never break stream teardown
        verbose_proxy_logger.debug("Failed to assemble partial streamed response for disconnect billing: %s", e)
        return False
    if partial_response is None:
        return False
    wrapper_model: Final = getattr(response, "model", None)
    builder_recovered_the_routed_model: Final = _assembled_model_came_from_a_later_chunk(
        chunks, partial_response.model
    ) and not _assembled_model_is_the_name_the_client_asked_for(request_data, partial_response.model)
    if isinstance(wrapper_model, str) and wrapper_model and not builder_recovered_the_routed_model:
        partial_response.model = wrapper_model
    partial_usage: Final = getattr(partial_response, "usage", None)
    if isinstance(partial_usage, Usage):
        backfill_missing_cache_usage_fields(partial_usage)
    if isinstance(partial_response, ModelResponse):
        partial_response.choices = list(
            _choices_without_unobserved_finish_reasons(
                partial_response.choices,
                ChunkProcessor.choice_indices_with_observed_finish_reason(object_items(chunk_source)),
                finish_evidence_of(response),
            )
        )
    return await _dispatch_disconnect_billing_event(logging_obj, partial_response)


async def _log_disconnect_before_provider_output(
    logging_obj: LiteLLMLoggingObj,
    request_data: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLogging,
    provider_request_ids: Mapping[str, str] | None,
) -> None:
    """The provider bills the prompt of a stream the caller left before its first chunk, so the request gets a
    failure spend row with the estimated prompt tokens instead of no row at all."""
    if not logging_obj.claim_stream_failure_report():
        return
    try:
        await proxy_logging_obj.post_call_failure_hook(  # pyright: ignore[reportUnknownMemberType]  # takes the untyped request dict
            user_api_key_dict=user_api_key_dict,
            original_exception=HTTPException(
                status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED,
                detail=LITELLM_CLIENT_DISCONNECT_DETAIL,
                headers=provider_request_ids,
            ),
            request_data={**request_data},
        )
    except Exception as e:  # noqa: BLE001  # the failure row is best-effort; never break stream teardown
        verbose_proxy_logger.debug("Failed to log the disconnect before the first streamed chunk: %s", e)


_DETACHED_STREAM_DRAINS: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: strong refs keep drains from GC


def _unwrapped_stream(response: object) -> object:
    return response.inner if isinstance(response, HiddenParamsAsyncIteratorWrapper) else response


def arm_disconnect_drain(response: object) -> None:
    """Let a chat stream outlive a client disconnect when its provider generates on regardless, so its spend is
    the provider's terminal usage."""
    stream: Final = _unwrapped_stream(response)
    if (
        CHAT_COMPLETIONS_MAX_DETACHED_STREAM_DRAINS > 0
        and isinstance(stream, CustomStreamWrapper)
        and stream.custom_llm_provider in CHAT_COMPLETIONS_DISCONNECT_DRAIN_PROVIDERS
    ):
        stream.arm_disconnect_drain()


def _disconnect_drain_target(response: object) -> CustomStreamWrapper | None:
    stream: Final = _unwrapped_stream(response)
    return stream.disconnect_drain_target() if isinstance(stream, CustomStreamWrapper) else None


def _spawn_detached_stream_drain(drain: Coroutine[object, object, None]) -> bool:
    """Run ``drain`` detached from the torn-down response, unless the concurrent drain cap is reached."""
    if len(_DETACHED_STREAM_DRAINS) >= CHAT_COMPLETIONS_MAX_DETACHED_STREAM_DRAINS:
        drain.close()
        verbose_proxy_logger.warning(
            "Detached stream drain cap (%d) reached; billing the disconnected stream on the chunks already sent",
            CHAT_COMPLETIONS_MAX_DETACHED_STREAM_DRAINS,
        )
        return False
    task: Final = asyncio.create_task(drain)
    _DETACHED_STREAM_DRAINS.add(task)
    task.add_done_callback(_DETACHED_STREAM_DRAINS.discard)
    return True


async def _read_stream_to_end(stream: CustomStreamWrapper, owner: CustomStreamWrapper) -> bool:
    """Read ``stream`` to its end and tell ``owner``, the wrapper the request was served through, how it ended."""
    last: object = None  # rebind-ok: the newest item
    try:
        while True:
            last = await stream.__anext__()
    except StopAsyncIteration:
        owner.report_disconnect_drain(last)
        return True
    except Exception as e:  # noqa: BLE001  # the stream already logged its own failure; the drain must still clean up
        verbose_proxy_logger.debug("Draining a stream after client disconnect failed: %s", e)
        owner.report_disconnect_drain(last, e)
        return False


@dataclass(frozen=True, slots=True)
class _DisconnectedStream:
    response: object
    logging_obj: LiteLLMLoggingObj | None
    fire_deferred_logging: Callable[[], None]
    bill_partial_spend: Callable[[], Awaitable[bool]]
    user_api_key_dict: UserAPIKeyAuth | None
    proxy_logging_obj: "ProxyLogging | None"


async def _bill_drained_stream_after_disconnect(stream: CustomStreamWrapper, disconnected: _DisconnectedStream) -> None:
    """Read the rest of a stream whose client left, so it bills what the provider generated.

    The provider keeps generating (and charging for) the response after the
    client disconnects, and its usage only arrives on the final chunk. Reading
    the stream to its end runs its normal end-of-stream logging with that usage,
    or its failure logging (with the partial usage) when the provider errors.
    A drain still running at the time limit bills the chunks it has read and
    closes the provider stream instead.
    """
    unwrapped: Final = _unwrapped_stream(disconnected.response)
    owner: Final = unwrapped if isinstance(unwrapped, CustomStreamWrapper) else stream
    try:
        drained: Final = await asyncio.wait_for(
            _read_stream_to_end(stream, owner), timeout=CHAT_COMPLETIONS_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        verbose_proxy_logger.warning(
            "Detached stream drain hit its %ss limit; billing the %d chunks read so far",
            CHAT_COMPLETIONS_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS,
            len(stream.chunks),
        )
        with anyio.CancelScope(shield=True):
            await _settle_detached_stream(disconnected, drained=False, partially_read=owner)
        return
    except BaseException:
        with anyio.CancelScope(shield=True):
            await _settle_detached_stream(disconnected, drained=False, partially_read=owner)
        raise
    with anyio.CancelScope(shield=True):
        await _settle_detached_stream(disconnected, drained=drained)


async def bill_detached_stream_drains_on_shutdown(timeout: float) -> None:
    """Stop the drains still running at shutdown, so each bills the chunks it has read before the spend flush."""
    drains: Final = tuple(_DETACHED_STREAM_DRAINS)
    if not drains:
        return
    await asyncio.sleep(0)  # a drain cancelled before its first step would never bill
    for drain in drains:
        drain.cancel()
    unfinished: Final = (await asyncio.wait(drains, timeout=timeout))[1]
    if unfinished:
        verbose_proxy_logger.warning(
            "%d detached stream drains did not bill within %.3fs of shutdown; their spend may be lost",
            len(unfinished),
            timeout,
        )


async def _settle_detached_stream(
    disconnected: _DisconnectedStream, drained: bool, *, partially_read: CustomStreamWrapper | None = None
) -> None:
    try:
        if partially_read is not None:
            await disconnected.bill_partial_spend()
            partially_read.report_disconnect_drain(None)
        if drained:
            disconnected.fire_deferred_logging()
        if disconnected.proxy_logging_obj is not None and disconnected.user_api_key_dict is not None:
            await disconnected.proxy_logging_obj.arelease_max_parallel_requests(disconnected.user_api_key_dict)
    finally:
        await _close_stream_and_settle_cache_estimate(disconnected.response, disconnected.logging_obj, drained)


async def _close_stream_and_settle_cache_estimate(
    response: object, logging_obj: LiteLLMLoggingObj | None, completed: bool
) -> None:
    if has_attributes(response, _ClosesAsync, "aclose"):
        try:
            await response.aclose()
        except BaseException as e:  # noqa: BLE001
            verbose_proxy_logger.debug("async_streaming_data_generator: error closing response stream: %s", e)
    if (
        not completed
        and logging_obj is not None
        and logging_obj.baseline_cache_context is not None
        and logging_obj.model_call_details.get("prompt_cache_response_complete") is not True
    ):
        await logging_obj.invalidate_baseline_cache_estimate("incomplete_response", completed=True)


def _choices_without_unobserved_finish_reasons(
    choices: Sequence[Choices], observed_indices: frozenset[int], evidence: FinishEvidence
) -> tuple[Choices, ...]:
    """Finish reasons the stream recorded per choice off the provider's frames decide every choice: the
    terminal chunk the stream emits can carry another choice's index, so the assembled chunks cannot."""
    if evidence.by_choice:
        return tuple(
            _with_received_finish_reason(choice, _indexed_finish_reason(choice.index, len(choices), evidence.by_choice))
            for choice in choices
        )
    single_choice_reason: Final = evidence.unindexed if len(choices) == 1 else None
    return tuple(
        choice if choice.index in observed_indices else _with_received_finish_reason(choice, single_choice_reason)
        for choice in choices
    )


def _indexed_finish_reason(choice_index: int, choice_count: int, by_choice: Mapping[int, str]) -> str | None:
    if choice_count == 1 and len(by_choice) == 1:
        return next(iter(by_choice.values()))
    return by_choice.get(choice_index)


def _with_received_finish_reason(choice: Choices, received_finish_reason: str | None) -> Choices:
    if received_finish_reason is None:
        return choice.model_copy(update={"finish_reason": "finish_reason_unspecified"})
    finish_reason: Final = map_finish_reason(received_finish_reason)
    ends_a_tool_call_turn: Final = finish_reason == "stop" and bool(choice.message.tool_calls)
    return choice.model_copy(update={"finish_reason": "tool_calls" if ends_a_tool_call_turn else finish_reason})


async def _bill_in_flight_round_on_disconnect(request_data: Mapping[str, object]) -> None:
    bill_in_flight_round: Final = in_flight_round_biller(request_data.get("litellm_logging_obj"))
    if bill_in_flight_round is None:
        return
    try:
        await bill_in_flight_round()
    except Exception as e:  # noqa: BLE001  # disconnect billing is best-effort; never break stream teardown
        verbose_proxy_logger.debug("Failed to bill the in-flight round after client disconnect: %s", e)


async def _log_google_genai_stream_on_disconnect(
    logging_obj: LiteLLMLoggingObj,
    stream: BaseGoogleGenAIGenerateContentStreamingIterator | AsyncCustomGenerateContentStreamingIterator,
) -> bool:
    try:
        return await stream.log_collected_stream()
    except Exception as e:  # noqa: BLE001  # partial billing is best-effort; never break stream teardown
        verbose_proxy_logger.debug(
            "Failed to log the streamed generateContent response after client disconnect, litellm_call_id=%s: %s",
            sanitize_for_log(logging_obj.litellm_call_id),
            e,
        )
        return False


async def _dispatch_disconnect_billing_event(logging_obj: LiteLLMLoggingObj, partial_response: object) -> bool:
    try:
        await logging_obj.dispatch_success_handlers(
            partial_response,
            cache_hit=_is_cache_hit(logging_obj),
            start_time=None,
            end_time=None,
            prefer_async_handlers=True,
        )
    except Exception as e:  # noqa: BLE001  # partial billing is best-effort; never break stream teardown
        verbose_proxy_logger.debug("Failed to dispatch disconnect billing event: %s", e)
        return False
    return True


_TOTAL_TIMEOUT_ROUTE_TYPES: Final = frozenset({"acompletion", "aresponses", "anthropic_messages"})


def _total_timeout_refused(message: str) -> ProxyException:
    return ProxyException(message=message, type="invalid_request_error", param=TOTAL_TIMEOUT_FIELD, code=400)


def _total_timeout_expired() -> bool:
    deadline: Final = current_total_deadline()
    return deadline is not None and deadline.expired()


async def _cost_a_call_answered_past_its_total_timeout(
    llm_call: "asyncio.Task[object]", logging_obj: LiteLLMLoggingObj
) -> None:
    """The provider answered but the request ran out of time after it (a slower moderation check): the
    failure it is logged as still carries what the provider charged."""
    if not llm_call.done() or llm_call.cancelled() or llm_call.exception() is not None:
        return
    response: Final = llm_call.result()
    prepare_response_cost(logging_obj, response, datetime.now(timezone.utc))
    with anyio.CancelScope(shield=True):
        await finalize_proxy_response_cost(logging_obj, response)


async def _cancel_pending_gather_tasks(tasks: Sequence["asyncio.Task[object]"]) -> None:
    pending_tasks: Final = [task for task in tasks if not task.done()]
    for task in pending_tasks:
        task.cancel()
    for task in pending_tasks:
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001
            pass


_UNCLAIMED_STREAM_CLOSES: Final[set[asyncio.Task[None]]] = set()  # mutable-ok: strong refs until cleanup finishes


def _close_completed_llm_stream_in_background(task: "asyncio.Task[object]") -> None:
    if not task.done() or task.cancelled() or task.exception() is not None:
        return
    stream: Final = _unwrapped_stream(task.result())
    if not isinstance(stream, (AsyncIterator, Iterator)):
        return

    async def close_stream() -> None:
        with anyio.CancelScope(shield=True):
            try:
                if isinstance(stream, SupportsAclose):
                    await stream.aclose()
                elif isinstance(stream, SupportsClose):
                    await asyncio.to_thread(stream.close)
            except (asyncio.CancelledError, Exception) as error:  # noqa: BLE001  # best-effort stream cleanup
                verbose_proxy_logger.debug("Closing an unclaimed LLM stream failed: %s", type(error).__name__)

    closing: Final = asyncio.create_task(close_stream())
    _UNCLAIMED_STREAM_CLOSES.add(closing)
    closing.add_done_callback(_UNCLAIMED_STREAM_CLOSES.discard)


_UNSENDABLE_HEADER_CHARACTERS: Final = frozenset("\x00\n\v\f\r")


def _sendable_header_value(value: str) -> str | None:
    field_value: Final = value.strip(" \t")
    if any(ord(character) > 0xFF or character in _UNSENDABLE_HEADER_CHARACTERS for character in field_value):
        return None
    return field_value


@lru_cache(maxsize=512)
def _litellm_model_supports_stream_options(litellm_model: str) -> bool:
    try:
        supported_params: Final = get_supported_openai_params(model=litellm_model)
    except Exception:  # noqa: BLE001  # unmapped or malformed model strings must disable injection, not fail the request
        return False
    return supported_params is not None and "stream_options" in supported_params


def model_deployments_support_stream_options(
    model: object,
    llm_router: Router | None,
    team_id: str | None,
) -> bool:
    if not isinstance(model, str):
        return False
    deployment_models: Final = (
        llm_router.registry().names(model, kind="litellm_models", team_id=team_id) if llm_router is not None else ()
    )
    candidate_models: Final = deployment_models if deployment_models else (model,)
    return all(_litellm_model_supports_stream_options(m) for m in candidate_models)


_STREAM_USAGE_FLAGS: Final = ("_litellm_strip_stream_usage", STREAM_USAGE_INJECTED_FIELD)
_STREAM_USAGE_TRACKED_ROUTES: Final = frozenset({"acompletion", "atext_completion"})


def stream_usage_tracking_updates(
    data: Mapping[str, object],
    general_settings: Mapping[str, object],
    route_type: str,
    supports_stream_options: Callable[[], bool],
) -> Mapping[str, object]:
    scrub: Final = {flag: False for flag in _STREAM_USAGE_FLAGS if flag in data}
    if data.get("stream", False) is not True:
        return scrub
    always_include: Final = general_settings.get("always_include_stream_usage")
    stream_options: Final = data.get("stream_options")
    if always_include is True:
        if "stream_options" not in data:
            return {**scrub, "stream_options": {"include_usage": True}, STREAM_USAGE_INJECTED_FIELD: True}
        if isinstance(stream_options, dict) and "include_usage" not in stream_options:
            return {
                **scrub,
                "stream_options": {**stream_options, "include_usage": True},
                STREAM_USAGE_INJECTED_FIELD: True,
            }
        return scrub
    if always_include is False and route_type == "agenerate_content_stream" and "stream_options" not in data:
        return {**scrub, "stream_options": {"include_usage": False}}
    if always_include is False or route_type not in _STREAM_USAGE_TRACKED_ROUTES:
        return scrub
    if isinstance(stream_options, dict) and stream_options.get("include_usage") is True:
        return scrub
    if not supports_stream_options():
        return scrub
    merged_stream_options: Final = {**stream_options} if isinstance(stream_options, dict) else {}
    return {
        "stream_options": {**merged_stream_options, "include_usage": True},
        "_litellm_strip_stream_usage": True,
        STREAM_USAGE_INJECTED_FIELD: True,
    }


@runtime_checkable
class _UpstreamHttpResponse(Protocol):
    @property
    def status_code(self) -> int: ...

    @property
    def headers(self) -> httpx.Headers: ...

    async def aread(self) -> bytes: ...


def _as_upstream_response(response: _UpstreamHttpResponse) -> _UpstreamHttpResponse:
    return response


_UPSTREAM_RESPONSE: Final = TypeAdapter(
    _UpstreamHttpResponse, config=ConfigDict(arbitrary_types_allowed=True, hide_input_in_errors=True)
)


class _ReadsHeaderValues(Protocol):
    def get(self, key: str, default: str = "") -> str: ...


def _as_header_reader(headers: _ReadsHeaderValues) -> _ReadsHeaderValues:
    return headers


class _DispatchesSuccessHandlers(Protocol):
    async def dispatch_success_handlers(
        self,
        result: object = None,
        start_time: object = None,
        end_time: object = None,
        cache_hit: object = None,
        prefer_async_handlers: bool = False,
    ) -> None: ...


def _as_success_dispatcher(logging_obj: _DispatchesSuccessHandlers) -> _DispatchesSuccessHandlers:
    return logging_obj


class _ClosesAsync(Protocol):
    def aclose(self) -> Awaitable[object]: ...


class _DumpsStreamChunk(Protocol):
    def model_dump(self, *, mode: str, exclude_none: bool) -> object: ...


class _DeferredLoggingSlot(Protocol):
    enqueue_deferred_logging: Callable[[], None] | None


class _SupportsGet(Protocol):
    def get(self, key: str, default: object = None, /) -> object: ...


def _truthy_get(container: object, key: str) -> object:
    return require_attributes(container, _SupportsGet, "get").get(key) if container else None


def _model_info_id(model_info: object) -> object:
    return require_attributes(model_info, _SupportsGet, "get").get("id", None) if model_info else None


def _params_model_id(litellm_params: object) -> object:
    params: Final = require_attributes(litellm_params, _SupportsGet, "get")
    direct_model_id: Final = _model_info_id(params.get("model_info"))
    if direct_model_id:
        return direct_model_id
    return _model_info_id(_truthy_get(params.get("metadata"), "model_info"))


def _logging_obj_model_id(logging_obj: object) -> object:
    litellm_params: Final = attribute_or_none(logging_obj, "litellm_params")
    params_model_id: Final = _params_model_id(litellm_params) if litellm_params else None
    if params_model_id:
        return params_model_id
    call_kwargs: Final = attribute_or_none(logging_obj, "kwargs")
    if not call_kwargs:
        return params_model_id
    return _params_model_id(require_attributes(call_kwargs, _SupportsGet, "get").get("litellm_params", {}))


def serialize_http_exception_detail(
    detail: object,
) -> tuple[str, dict[str, object] | None]:
    """
    Convert an HTTPException.detail value into (message, structured_fields)
    for ProxyException / SSE error frames.

    Dict-detail HTTPExceptions raised by guardrails were previously str()-mangled
    into a Python repr blob, producing unparseable error responses on both the
    streaming and non-streaming proxy surfaces. This helper extracts a clean
    human-readable message while preserving the full payload as structured
    fields, so the dominant guardrail shapes (`{"error": "..."}` flat and
    `{"error": {"message": "..."}}` nested) both round-trip cleanly, and an
    error kind such as `{"error": "invalid_request"}` answers with the
    `message` beside it.
    """
    kind_message: Final = _message_beside_kind(detail)
    if isinstance(detail, str):
        return detail, None
    if isinstance(detail, dict):
        err: Final = detail.get("error")
        msg: Final = detail.get("message")
        if isinstance(err, str):
            return (kind_message or err), detail
        if isinstance(err, dict):
            nested_msg: Final = err.get("message")
            if isinstance(nested_msg, str):
                return nested_msg, detail
        if isinstance(msg, str):
            return msg, detail
        return json.dumps(detail, default=str), detail
    return str(detail), None


def _message_beside_kind(detail: object) -> str | None:
    match detail:
        case {"error": str() as kind, "message": str() as message} if message.strip() and is_error_kind(kind):
            return message
        case _:
            return None


_REQUEST_FIELDS: Final = TypeAdapter(Mapping[str, object], config=ConfigDict(strict=True))
_UNSEEN_DEPLOYMENT: Final = DropPolicy(drop_params=True, additional_drop_params=frozenset())


class _DashboardBillingRequest(BaseModel):
    model_config = ConfigDict(frozen=True)
    dashboard_fallback_model: str | None = None


async def _check_dashboard_request_billing(processing: object, auth: object, llm_router: Router | None) -> None:
    if llm_router is None or not isinstance(auth, UserAPIKeyAuth):
        return
    if auth.dashboard_session_origin is None:
        return
    from litellm.proxy.auth.fallback_model_access import dashboard_fallback_billing_allowed

    model: Final = _DashboardBillingRequest.model_validate(processing, from_attributes=True).dashboard_fallback_model
    if isinstance(model, str) and not await dashboard_fallback_billing_allowed(model, auth, RoutingContext(llm_router)):
        raise HTTPException(403, "Dashboard fallbacks cannot change the billing team")


def _is_auto_router(params: Mapping[str, object]) -> bool:
    model: Final = params.get("model")
    return isinstance(model, str) and model.startswith(AUTO_ROUTER_MODEL_PREFIX)


def _named_deployments(llm_router: Router, model: str, team_id: str | None) -> tuple[Mapping[str, object], ...]:
    registry: Final = llm_router.registry()
    group_names: Final = registry.names(kind="group_set")
    by_id: Final = None if model in group_names else registry.deployment(model)
    if by_id is not None:
        return (_REQUEST_FIELDS.validate_python(by_id.litellm_params.model_dump(exclude_none=True)),)
    group: Final = registry.resolve(model, kind="alias") or model
    if group not in group_names or registry.deployments(group, source="routing_groups"):
        return ()
    deployments: Final = tuple(
        _REQUEST_FIELDS.validate_python(deployment["litellm_params"])
        for deployment in registry.deployments(group, source="all", team_id=team_id)
    )
    return () if any(_is_auto_router(params) for params in deployments) else deployments


def _router_defaults(llm_router: Router | None) -> Mapping[str, object]:
    router_settings: Final = llm_router.settings() if llm_router is not None else None
    configured: Final[object] = (
        router_settings.default_litellm_params
        if router_settings is not None and router_settings.is_set("default_litellm_params")
        else None
    )
    if configured is None:
        return {}
    return {name: value for name, value in _REQUEST_FIELDS.validate_python(configured).items() if value is not None}


def counted_drop_policies(
    data: Mapping[str, object], llm_router: Router | None, team_id: str | None
) -> tuple[DropPolicy, ...]:
    requested: Final = {**_router_defaults(llm_router), **data}
    model: Final = data.get("model")
    deployments: Final = (
        _named_deployments(llm_router, model, team_id) if llm_router is not None and isinstance(model, str) else ()
    )
    if not deployments:
        return (drop_policy(requested), _UNSEEN_DEPLOYMENT)
    return tuple(drop_policy({**deployment, **requested}) for deployment in deployments)


def resolve_counted_tool_fields(
    data: Mapping[str, object], llm_router: Router | None, team_id: str | None
) -> Mapping[str, object] | ProxyException:
    resolved: Final = resolve_tool_fields(data, lambda: counted_drop_policies(data, llm_router, team_id))
    if isinstance(resolved, MalformedField):
        return ProxyException(
            message=resolved.message,
            type="invalid_request_error",
            param=resolved.field,
            code=status.HTTP_400_BAD_REQUEST,
        )
    return resolved


def proxy_exception_from_http_exception(
    exc: StarletteHTTPException, headers: dict[str, str], *, keep_status: bool = False
) -> ProxyException:
    raw_detail: Final = attribute_of(exc, "detail", str(exc))
    message, structured_fields = serialize_http_exception_detail(raw_detail)
    existing_fields: Final = getattr(exc, "provider_specific_fields", None) or {}
    merged_fields: Final = {**existing_fields, **structured_fields} if structured_fields else (existing_fields or None)
    error_status: Final = error_status_code(exc, status.HTTP_400_BAD_REQUEST)
    return ProxyException(
        message=message,
        type=openai_error_type(exc, error_status),
        param=openai_error_param(exc) or detail_error_param(raw_detail),
        code=error_status,
        provider_specific_fields=merged_fields,
        headers=under_caller_headers(relayable_headers(exc.headers or {}), headers),
        keep_status=keep_status or _message_beside_kind(raw_detail) is not None,
    )


def proxy_exception_from_route_error(exc: Exception) -> ProxyException:
    if isinstance(exc, ProxyException):
        return exc
    if isinstance(exc, HTTPException):
        return proxy_exception_from_http_exception(exc, {})
    error_status: Final = error_status_code(exc, status.HTTP_500_INTERNAL_SERVER_ERROR)
    message: Final = attribute_of(exc, "message", str(exc))
    carried_code: Final = attribute_of(exc, "code")
    provider_fields: Final = attribute_of(exc, "provider_specific_fields")
    client_message: Final = strip_bug_report_notice(message) if isinstance(message, str) else str(exc)
    return ProxyException(
        message=redact_internal_details_from_client_message(client_message),
        type=openai_error_type(exc, error_status),
        param=openai_error_param(exc),
        code=proxy_exception_status_code(client_message_status_text(client_message), str(error_status)),
        openai_code=carried_code if isinstance(carried_code, str) else None,
        provider_specific_fields=redacted_provider_specific_fields(provider_fields),
        keep_status=True,
    )


def _collect_response_file_search_vector_store_ids(data: Mapping[str, object]) -> set[str]:
    vector_store_ids: Final[set[str]] = set()
    top_level_tools: Final = data.get("tools")
    tools: Final = (
        *(top_level_tools if isinstance(top_level_tools, list) else ()),
        *configuration_update_tool_definitions(data.get("input")),
    )

    for tool in tools:
        if not isinstance(tool, Mapping) or tool.get("type") != "file_search":
            continue
        ids = tool.get("vector_store_ids") or []
        if not isinstance(ids, list):
            raise HTTPException(
                status_code=400,
                detail={"error": "file_search.vector_store_ids must be a list of strings"},
            )
        for vector_store_id in ids:
            if not isinstance(vector_store_id, str) or not vector_store_id or "\x00" in vector_store_id:
                raise HTTPException(
                    status_code=400,
                    detail={"error": "file_search.vector_store_ids must be a list of strings"},
                )
            vector_store_ids.add(vector_store_id)

    return vector_store_ids


async def _authorize_response_file_search_vector_stores(
    data: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    vector_store_ids: Final = _collect_response_file_search_vector_store_ids(data)
    if not vector_store_ids:
        return

    from litellm.proxy.vector_store_endpoints.utils import (
        assert_user_can_access_vector_store,
        get_litellm_managed_vector_stores,
    )

    for vector_store in await get_litellm_managed_vector_stores(sorted(vector_store_ids)):
        await assert_user_can_access_vector_store(
            vector_store=vector_store,
            user_api_key_dict=user_api_key_dict,
        )


@runtime_checkable
class _ResponsesVectorStoreAccessChecker(Protocol):
    async def check_responses_vector_store_access(
        self, data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth
    ) -> None: ...


async def refuse_response_vector_stores_the_key_may_not_use(
    data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth, managed_files: object
) -> None:
    if names_vector_stores(data):
        await vector_store_access_check_for_request(data, user_api_key_dict)
    await _authorize_response_file_search_vector_stores(data, user_api_key_dict)
    if isinstance(managed_files, _ResponsesVectorStoreAccessChecker):
        await managed_files.check_responses_vector_store_access(data, user_api_key_dict)


async def resolve_per_request_model_group_alias(
    requested_model: object,
    router_settings: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router,
) -> str | None:
    """
    Resolve ``router_settings.model_group_alias`` coming from a key or team.

    The Router only ever resolves aliases from its own instance attribute, which
    holds the global config map and is shared across requests, so a per-request
    map has to be applied here instead of being forwarded to the Router.

    Auth already rewrote the body through this map for LLM API routes, so this is
    a fallback for callers that skipped it; the target is authorized in its own
    right before the rewrite, so a key that may not call it gets the usual 403.

    Returns the target model group, or None when no alias applies.
    """
    if not isinstance(requested_model, str):
        return None
    target: Final = resolve_model_group_alias(router_settings.get("model_group_alias"), requested_model)
    if target is None or target == requested_model:
        return None
    from litellm.proxy.common_utils.http_parsing_utils import ResolvedModelTarget

    await can_key_call_resolved_model(
        model=ResolvedModelTarget(target),
        llm_model_list=llm_router.registry().all(),
        valid_token=user_api_key_dict,
        llm_router=llm_router,
    )
    return target


def saved_router_weights(router_settings: Mapping[str, object]) -> RouterWeights | None:
    try:
        return validate_router_weights(router_settings.get("weights"))
    except ValidationError:
        verbose_proxy_logger.warning("Ignoring invalid saved router weights; update team/key router_settings")
        return None


async def hierarchical_router_settings_updates(
    requested_model: object,
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router,
    proxy_config: ProxyConfig,
    proxy_logging_obj: ProxyLogging,
    apply_model_group_alias: bool,
) -> Mapping[str, object]:
    # Apply hierarchical router_settings (Key > Team)
    # Global router_settings are already on the Router object itself.
    # This sits with the other alias rewrites, and ahead of the guardrail
    # merge and the pre-call hooks, so everything that keys off the model
    # group -- model-level guardrails, per-model budgets and rate limits,
    # the logging object -- sees the group that will actually serve.
    from litellm.proxy.proxy_server import prisma_client

    router_settings: Final[Mapping[str, object] | None] = _ROUTER_SETTINGS_ADAPTER.validate_python(
        await proxy_config._get_hierarchical_router_settings(
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            proxy_logging_obj=proxy_logging_obj,
        )
    )
    if router_settings is None:
        return MappingProxyType({})

    # If router_settings found (from key or team), apply them
    # Pass settings as per-request overrides instead of creating a new Router
    # This avoids expensive Router instantiation on each request
    router_weights: Final = saved_router_weights(router_settings)
    alias_target: Final = (
        await resolve_per_request_model_group_alias(
            requested_model=requested_model,
            router_settings=router_settings,
            user_api_key_dict=user_api_key_dict,
            llm_router=llm_router,
        )
        if apply_model_group_alias
        else None
    )
    settings_updates: Final[Mapping[str, object]] = {
        "router_settings_override": router_settings,
        "_router_weights": router_weights,
        **({"model": alias_target} if alias_target is not None else {}),
    }
    return MappingProxyType(settings_updates)


_REQUEST_MODEL: Final[TypeAdapter[str | list[str] | None]] = TypeAdapter(str | list[str] | None)
_FALLBACK_LIST: Final[TypeAdapter[list[object]]] = TypeAdapter(list[object], config=ConfigDict(strict=True))
_DECODED_JSON: Final = TypeAdapter(object)
_ROUTER_SETTINGS_ADAPTER: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(Mapping[str, object] | None)


def _local_rate_limit_fallback_target(
    target: object,
    *,
    request: Request,
    request_data: Mapping[str, object],
    general_settings: Mapping[str, object],
    llm_router: Router | None,
    original_model: str,
    user_api_key_dict: UserAPIKeyAuth,
    group_alias: object,
) -> tuple[str, str, Mapping[str, object], Mapping[str, object]] | None:
    model: Final = fallback_target_name(target)
    if model is None or model == original_model:
        return None
    served_model: Final = pre_call_served_model(model, user_api_key_dict, group_alias)
    if not isinstance(target, Mapping):
        return model, served_model, request_data, MappingProxyType({})
    if served_model == original_model:
        return None
    overrides: Final = _REQUEST_FIELDS.validate_python(target)
    try:
        is_request_body_safe(
            request_body=overrides,
            general_settings=general_settings,
            llm_router=llm_router,
            model=served_model,
            route=get_request_route(request),
            team_id=user_api_key_dict.team_id,
            admits_stored_credential_name=user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN,
        )
    except ValueError:
        return None
    return model, served_model, {**request_data, **overrides}, overrides


def _request_model(data: Mapping[str, object]) -> str | list[str] | None:
    try:
        return _REQUEST_MODEL.validate_python(data.get("model"), strict=True)
    except ValidationError:
        return None


async def _key_may_read_unified_file_id(
    managed_files: ManagedResourceAccessChecker, user_api_key_dict: UserAPIKeyAuth, unified_file_id: str
) -> bool:
    try:
        return await managed_files.can_user_call_unified_file_id(unified_file_id, user_api_key_dict)
    except HTTPException:
        return False


async def _leading_readable_file_ids(
    managed_files: ManagedResourceAccessChecker, user_api_key_dict: UserAPIKeyAuth, unified_file_ids: Iterable[str]
) -> AsyncIterator[str]:
    for file_id in unified_file_ids:
        if not await _key_may_read_unified_file_id(managed_files, user_api_key_dict, file_id):
            return
        yield file_id


async def _unified_file_ids_the_key_may_read(
    data: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    managed_files: object,
    is_refused: Callable[[str], bool],
) -> frozenset[str]:
    if not isinstance(managed_files, ManagedResourceAccessChecker):
        return frozenset()
    file_ids_hiding_a_refused_uri: Final = filter(
        partial(file_id_embeds_s3_uri_matching, matches=is_refused),
        filter(is_base64_encoded_unified_file_id, media_file_ids(data)),
    )
    return frozenset(
        [
            file_id
            async for file_id in _leading_readable_file_ids(
                managed_files, user_api_key_dict, file_ids_hiding_a_refused_uri
            )
        ]
    )


def _general_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import current_general_settings

    return current_general_settings()


def _unlisted_s3_uri_check(general_settings: Mapping[str, object]) -> Callable[[str], bool]:
    if general_settings.get("allow_client_side_credentials") is True:
        return lambda _: False
    return partial(names_an_unlisted_s3_bucket, is_listed=client_side_s3_bucket_check(general_settings))


async def refuse_s3_media_the_key_may_not_read(
    data: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    general_settings: Mapping[str, object],
    managed_files: object,
) -> None:
    if user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN:
        return
    if not s3_media_uris(data):
        return
    is_unlisted: Final = _unlisted_s3_uri_check(general_settings)
    readable_file_ids: Final = await _unified_file_ids_the_key_may_read(
        data, user_api_key_dict, managed_files, lambda uri: is_managed_s3_uri(uri) or is_unlisted(uri)
    )
    s3_uris: Final = s3_media_uris(data, readable_file_ids)
    managed_uris: Final = tuple(filter(is_managed_s3_uri, s3_uris))
    if managed_uris:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Raw s3:// URIs under LiteLLM-managed storage can only be sent by a proxy admin key "
            f"({', '.join(managed_uris)}). Use a LiteLLM managed file id that this key's user or team created.",
        )
    unlisted_uris: Final = tuple(filter(is_unlisted, s3_uris))
    if unlisted_uris:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Raw s3:// URIs can only name a bucket listed in `general_settings.allowed_client_side_s3_buckets` "
            f"({', '.join(unlisted_uris)}). Ask the proxy admin to list the bucket there.",
        )


async def _enforce_guardrail_added_tag_budgets(
    data: Mapping[str, object],
    tags_before_guardrails: frozenset[str],
    route: str,
    llm_router: Router | None,
    user_api_key_dict: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLogging,
    http_method: str | None = None,
) -> None:
    added_tags: Final = tuple(
        tag for tag in get_tags_from_request_body(request_body=data) if tag not in tags_before_guardrails
    )
    if not added_tags or request_skips_budget_checks(
        route=route, model=_request_model(data), llm_router=llm_router, http_method=http_method
    ):
        return
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    try:
        await tag_max_budget_check_for_tags(
            tags=added_tags,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
            valid_token=user_api_key_dict,
        )
    except litellm.BudgetExceededError as e:
        raise ProxyException(
            message=e.message,
            type=ProxyErrorTypes.budget_exceeded,
            param=None,
            code=e.status_code,
        ) from e


SseDataPayload: TypeAlias = Callable[[str | bytes], str | None]


def _sse_text(event_line: str | bytes) -> str:
    return event_line.decode("utf-8") if isinstance(event_line, bytes) else event_line


def _sse_data_payload(event_line: str | bytes) -> str | None:
    text: Final = _sse_text(event_line)
    return text.removeprefix("data: ").strip() if text.startswith("data: ") else None


def _responses_event_data_payload(event_line: str | bytes) -> str | None:
    match SSE_LINE_BREAK.split(_sse_text(event_line).strip()):
        case ["event: error", data_line] if data_line.startswith("data: "):
            return data_line.removeprefix("data: ").strip()
        case _:
            return _sse_data_payload(event_line)


async def _parse_event_data_for_error(
    event_line: str | bytes, data_payload: SseDataPayload = _sse_data_payload
) -> int | None:
    """Parses an event line and returns an error code if present, else None."""
    json_str: Final = data_payload(event_line)
    if json_str is not None:
        if not json_str or json_str == "[DONE]":  # handle empty data or [DONE] message
            return None
        try:
            data: Final = _DECODED_JSON.validate_python(meteorjson.loads(json_str))
            if isinstance(data, dict) and "error" in data and isinstance(data["error"], dict):
                error_code_raw: Final = data["error"].get("code")
                error_code: int | None = None

                if isinstance(error_code_raw, int):
                    error_code = error_code_raw
                elif isinstance(error_code_raw, str):
                    try:
                        error_code = int(error_code_raw)
                    except ValueError:
                        verbose_proxy_logger.warning(
                            "Error code is a string but not a valid integer: %s", error_code_raw
                        )
                        # Not a valid integer string, treat as if no valid code was found for this check

                # Ensure error_code is a valid HTTP status code
                if error_code is not None and 100 <= error_code <= 599:
                    return error_code
                elif error_code_raw is not None:  # Log if original code was present but not valid
                    verbose_proxy_logger.warning("Error has invalid or non-convertible code: %s", error_code_raw)
        except (meteorjson.JSONDecodeError, json.JSONDecodeError):
            # not a known error chunk
            pass
    return None


def _extract_error_from_sse_chunk(
    event_line: str | bytes, data_payload: SseDataPayload = _sse_data_payload
) -> Mapping[str, object]:
    """
    Extract error dictionary from SSE format chunk.

    Args:
        event_line: SSE format event line, e.g. "data: {"error": {...}}\n\n"
        data_payload: Reads the JSON payload out of the event line

    Returns:
        Error dictionary in OpenAI API format
    """
    # Default error format
    default_error: Final = {
        "message": "Unknown error",
        "type": "internal_server_error",
        "param": None,
        "code": "500",
    }

    json_str: Final = data_payload(event_line)
    if json_str is not None:
        if not json_str or json_str == "[DONE]":
            return default_error

        try:
            data: Final = _DECODED_JSON.validate_python(meteorjson.loads(json_str))
            if isinstance(data, dict) and "error" in data:
                error_obj: Final = data["error"]
                if isinstance(error_obj, dict):
                    return error_obj
        except (meteorjson.JSONDecodeError, json.JSONDecodeError):
            pass

    return default_error


async def _close_upstream(upstream: object) -> None:
    aclose: Final[Callable[[], Awaitable[object]] | None] = getattr(upstream, "aclose", None)
    if aclose is not None:
        await aclose()


async def _close_upstream_and_log_its_spend(upstream: object) -> bool:
    """Close the upstream and wait until the spend it collected has been logged. False when it had none to log."""
    await _close_upstream(upstream)
    wait_for_spend_flush: Final[Callable[[], Awaitable[object]] | None] = getattr(
        upstream, "wait_for_spend_flush", None
    )
    return wait_for_spend_flush is not None and await wait_for_spend_flush() is True


class _UpstreamClosingStreamingResponse(StreamingResponse):
    """StreamingResponse that always closes its body iterator and the wrapped
    upstream generator.

    When the client disconnects mid-stream, Starlette abandons the body
    iterator without calling aclose(), leaving the upstream LLM connection
    open until garbage collection; the backend (e.g. vLLM) keeps generating
    into a dead pipe. The upstream generator is closed directly (not via the
    body iterator) because aclose() on a never-started generator skips its
    body, so a cascade through it would be a no-op if the client disconnects
    before the first chunk is sent.
    """

    def __init__(
        self,
        content: AsyncGenerator[str | bytes, None],
        *,
        media_type: str | None = None,
        headers: Mapping[str, str] | None = None,
        status_code: int = status.HTTP_200_OK,
        upstream_generator: AsyncGenerator[str | bytes, None] | None = None,
    ) -> None:
        super().__init__(content, status_code=status_code, headers=headers, media_type=media_type)
        self._upstream_generator = upstream_generator

    @property
    def upstream_generator(self) -> AsyncGenerator[str | bytes, None] | None:
        """The upstream LLM stream, for a caller that has to run this response's cleanup itself."""
        return self._upstream_generator

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                for target in (self.body_iterator, self._upstream_generator):
                    aclose = getattr(target, "aclose", None)
                    if aclose is None:
                        continue
                    try:
                        await aclose()
                    except BaseException as e:
                        verbose_proxy_logger.debug("error closing streaming generator: %s", e)


def _mark_first_stream_frame_refused(request: Request | None) -> None:
    if request is not None:
        request.state.litellm_first_stream_frame_refused = True  # rebind-ok: per-request proxy state


def first_stream_frame_refused(request: Request | None) -> bool:
    """Whether ``create_response`` closed the stream itself to answer its first frame's error as JSON,
    which the stream's generator would otherwise read as the caller leaving."""
    return request is not None and getattr(request.state, "litellm_first_stream_frame_refused", False) is True


class _ClientDisconnectedBeforeFirstChunk(Exception):
    """Client went away while the first chunk of a streamed response was being buffered.

    The upstream LLM stream has already been closed by the time this is raised.
    """


async def _wait_for_http_disconnect(request: Request) -> None:
    try:
        while True:
            message = await request.receive()
            if message.get("type") == "http.disconnect":
                return
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        verbose_proxy_logger.warning(
            "create_response: request.receive() raised %s; first-chunk disconnect monitoring disabled for this request",
            exc,
        )
        # A receive() failure must not masquerade as a disconnect.
        await asyncio.Event().wait()


async def _buffer_first_chunk_honoring_disconnect(
    generator: AsyncGenerator[_ChunkT, None],
    request: Request | None,
) -> _ChunkT:
    """Fetch the first streamed chunk, cancelling the upstream LLM call if the
    client disconnects before it arrives.

    create_response and the guarded passthrough relay buffer the first chunk
    before handing the StreamingResponse to Starlette, which only begins
    listening for client disconnects once it is serving that response. A
    disconnect during a long time-to-first-token would otherwise leave the
    upstream call running until the request timeout (LIT-3568). Cancelling the
    fetch propagates into the generator, whose cleanup closes the upstream
    stream. A cancellation of the caller stops the fetch the same way.
    """
    if request is None:
        return await generator.__anext__()

    chunk_task: Final[asyncio.Task[_ChunkT]] = asyncio.ensure_future(generator.__anext__())
    disconnect_task: Final[asyncio.Task[None]] = asyncio.ensure_future(_wait_for_http_disconnect(request))
    try:
        await asyncio.wait({chunk_task, disconnect_task}, return_when=asyncio.FIRST_COMPLETED)
        # A completed disconnect_task has already consumed the http.disconnect
        # message, so Starlette's later listen_for_disconnect would never see it.
        # Take the cancellation path whenever a disconnect was observed, even if
        # the first chunk landed in the same scheduler turn.
        disconnect_observed: Final = disconnect_task.done()
    except BaseException:
        await _cancel_first_chunk_fetch(chunk_task, generator)
        raise
    finally:
        disconnect_task.cancel()
        try:
            await disconnect_task
        except BaseException:  # noqa: BLE001
            pass

    if not disconnect_observed and chunk_task.done() and not chunk_task.cancelled():
        return chunk_task.result()

    await _cancel_first_chunk_fetch(chunk_task, generator)
    verbose_proxy_logger.info("client disconnected before the first streamed chunk, upstream LLM request cancelled")
    raise _ClientDisconnectedBeforeFirstChunk()


async def _cancel_first_chunk_fetch(
    chunk_task: asyncio.Task[_ChunkT], generator: AsyncGenerator[_ChunkT, None]
) -> None:
    chunk_task.cancel()
    with anyio.CancelScope(shield=True):
        try:
            await chunk_task
        except BaseException:  # noqa: BLE001
            pass
        try:
            await generator.aclose()
        except BaseException as exc:  # noqa: BLE001
            verbose_proxy_logger.debug(
                "error closing the streamed response's generator before its first chunk: %s", exc
            )


def _client_disconnected_response(headers: Mapping[str, str] | None) -> JSONResponse:
    """The 499 returned once the client left before the first streamed chunk, which the client never reads."""
    return JSONResponse(
        status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED,
        content={
            "error": {
                "message": _CLIENT_DISCONNECT_DETAIL,
                "type": "client_disconnect",
                "param": None,
                "code": str(LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED),
            }
        },
        headers=headers,
    )


def sse_error_payload(exc: BaseException) -> tuple[int, Mapping[str, object]]:
    """Build the ProxyException-shaped ``{"error": ...}`` body used in SSE error frames.

    Matches ``ProxyException.to_dict()`` so streaming and non-streaming error frames
    are byte-identical.
    """
    # Preserve status code from HTTPException (e.g. guardrail blocks)
    error_status: Final = error_status_code(exc, status.HTTP_500_INTERNAL_SERVER_ERROR)
    raw_detail: Final = attribute_of(exc, "detail", "Error processing stream start")
    message, structured_fields = serialize_http_exception_detail(raw_detail)

    existing_fields: Final[Mapping[str, object]] = getattr(exc, "provider_specific_fields", None) or {}
    merged_fields: Final = {**existing_fields, **structured_fields} if structured_fields else (existing_fields or None)

    error_obj: Final = {
        "message": redact_aws_sigv4_echoes(message),
        "type": openai_error_type(exc, error_status),
        "param": openai_error_param(exc) or detail_error_param(raw_detail),
        "code": openai_error_body_code(getattr(exc, "code", None), str(error_status)),
    }
    if not merged_fields:
        return error_status, error_obj
    return error_status, {**error_obj, "provider_specific_fields": redact_aws_sigv4_echoes_in_fields(merged_fields)}


def _sse_error_frames(error_obj: Mapping[str, object]) -> tuple[str, str]:
    """The two frames an SSE stream ends with once it can no longer raise."""
    return f"data: {json.dumps({'error': error_obj}, default=str)}\n\n", "data: [DONE]\n\n"


def _responses_error_frames(error_obj: Mapping[str, object]) -> tuple[str, ...]:
    return (ResponsesStreamErrorState().format_error(error_obj),)


def _anthropic_proxy_error_sse_frame(proxy_exc: ProxyException) -> AnthropicErrorSseFrame:
    return anthropic_error_sse_frame(
        status_code=error_status_code(proxy_exc, status.HTTP_500_INTERNAL_SERVER_ERROR),
        raw_message=proxy_exc.message,
        provider_specific_fields=proxy_exc.provider_specific_fields,
    )


def _anthropic_refusal_sse_frame(failure: BaseException) -> AnthropicErrorSseFrame | None:
    if not isinstance(failure, HTTPException):
        return None
    return _anthropic_proxy_error_sse_frame(proxy_exception_from_http_exception(failure, {}))


@dataclass(frozen=True, slots=True)
class LateSseFraming:
    """How a response the keepalive already opened ends once its upstream fails late."""

    failure: Callable[[Exception], tuple[str, ...]]
    body: Callable[[object], tuple[bytes, ...]]
    frames_error_status_streams: bool = False


class _RenderedBody(Protocol):
    @property
    def body(self) -> bytes | memoryview: ...


class _CarriesStatusCode(Protocol):
    @property
    def status_code(self) -> int: ...


class _CarriesResponseHeaders(Protocol):
    @property
    def headers(self) -> Mapping[str, str]: ...


class _CarriesProviderResponseHeaders(Protocol):
    @property
    def litellm_response_headers(self) -> Mapping[str, str] | None: ...


def _response_headers_of(source: object) -> Mapping[str, str] | None:
    return source.headers if has_attributes(source, _CarriesResponseHeaders, "headers") else None


def _headers_the_failure_carries(failure: Exception) -> Mapping[str, object]:
    raised: Final = _response_headers_of(failure)
    if raised:
        return raised
    provider_headers: Final = _response_headers_of(attribute_of(failure, "response")) or (
        failure.litellm_response_headers
        if has_attributes(failure, _CarriesProviderResponseHeaders, "litellm_response_headers")
        else None
    )
    return get_response_headers(dict(provider_headers)) if provider_headers else {}


def _relayed_failure_headers(failure: Exception) -> dict[str, str]:  # mutable-ok: ProxyException.headers
    carried: Final = _headers_the_failure_carries(failure)
    if isinstance(failure, ProxyException):
        return _safe_proxy_set_headers(sendable_headers(carried))
    return relayable_headers(carried)


def _safe_proxy_set_headers(headers: Mapping[str, object]) -> dict[str, str]:  # mutable-ok: ProxyException.headers
    return {name: str(value) for name, value in headers.items() if name.lower() not in UNSAFE_PROXY_RESPONSE_HEADERS}


def _create_that_may_already_exist(error: Exception, route_type: str | None) -> CreatedResource | None:
    created: Final = None if route_type is None else NON_IDEMPOTENT_CREATES.get(route_type)
    return created if created is not None and create_may_already_exist(error) else None


def _with_notice_when_created(exc: ProxyException, error: Exception, created: CreatedResource | None) -> ProxyException:
    return exc if created is None else with_notice_when_the_create_may_exist(exc, error, created)


def _openai_late_failure_frames(exc: Exception) -> tuple[str, ...]:
    _, error_obj = sse_error_payload(exc)
    return _sse_error_frames(error_obj)


def _openai_late_body_frames(produced: object) -> tuple[bytes, ...]:
    return (
        b"data: " + (bytes(require_attributes(produced, _RenderedBody, "body").body) or b"{}") + b"\n\n",
        b"data: [DONE]\n\n",
    )


def _anthropic_late_failure_frames(exc: Exception) -> tuple[str, ...]:
    answered: Final = proxy_exception_from_route_error(with_answered_status(exc))
    return (
        anthropic_error_sse_frame(
            status_code=error_status_code(answered, status.HTTP_500_INTERNAL_SERVER_ERROR),
            raw_message=answered.message,
            provider_specific_fields=relayed_provider_specific_fields(exc),
        ),
    )


def _stream_failure_frame(
    failure: Exception,
    serialize_error: StreamErrorSerializer,
    seal_open_frame: Callable[[bytes], str] | None,
    recent_tail: bytes,
) -> str:
    stream_error_status: Final = error_status_code(failure, status.HTTP_500_INTERNAL_SERVER_ERROR)
    proxy_exception: Final = (
        proxy_exception_from_http_exception(failure, {})
        if isinstance(failure, HTTPException)
        else ProxyException(
            message=redact_internal_details_from_client_message(getattr(failure, "message", str(failure))),
            type=openai_error_type(failure, stream_error_status),
            param=openai_error_param(failure),
            code=proxy_exception_status_code(
                client_message_status_text(str(getattr(failure, "message", failure))), str(stream_error_status)
            ),
            provider_specific_fields=relayed_provider_specific_fields(failure),
            keep_status=True,
        )
    )
    error_frame: Final = serialize_error(proxy_exception)
    seal: Final = "" if seal_open_frame is None else seal_open_frame(recent_tail)
    return seal + error_frame if seal else error_frame


def _after_open_frame_seal(
    frames: tuple[str, ...], seal_open_frame: Callable[[bytes], str] | None, recent_tail: bytes
) -> tuple[str, ...]:
    seal: Final = "" if seal_open_frame is None or not frames else seal_open_frame(recent_tail)
    return (seal, *frames) if seal else frames


class _AnthropicPassthroughBlockReply:
    """Renders a guardrail's passthrough block for what an Anthropic stream has sent so far.

    Nothing sent gets the whole replacement message, a sent ``message_start`` with no
    content block gets the rest of that message, and a stream that already sent
    content gets no frames, so its caller ends it with the error frame.
    """

    __slots__ = ("_content_started", "_message_started")

    def __init__(self) -> None:
        self._message_started = False
        self._content_started = False

    def record(self, frame: object) -> None:
        """Note a frame on its way out. A passthrough relays raw bytes through a serializer typed as str."""
        if self._content_started:
            return
        sent: Final = frame.encode() if isinstance(frame, str) else frame if isinstance(frame, bytes) else b""
        self._content_started = b"content_block_start" in sent
        self._message_started = self._message_started or b"message_start" in sent

    def frames(self, block: ModifyResponseException) -> tuple[str, ...]:
        if self._content_started:
            return ()
        return tuple(
            chunk.decode()
            for chunk in AnthropicMessagesHandler().build_block_sse_chunks(block, stream_started=self._message_started)
        )


def _responses_late_failure_frames(exc: Exception) -> tuple[str, ...]:
    if isinstance(exc, ModifyResponseException):
        return tuple(chunk.decode() for chunk in OpenAIResponsesHandler().build_block_sse_chunks(exc))
    return _responses_error_frames(sse_error_payload(exc)[1])


def _responses_late_body_frames(produced: object) -> tuple[bytes, ...]:
    body: Final = bytes(require_attributes(produced, _RenderedBody, "body").body)
    error_obj: Final = sse_error_object(body or b"{}") or {"message": body.decode()}
    with_status: Final = {
        **error_obj,
        "code": error_obj.get("code")
        or str(require_attributes(produced, _CarriesStatusCode, "status_code").status_code),
    }
    return tuple(frame.encode() for frame in _responses_error_frames(with_status))


def _google_late_failure_frames(exc: Exception) -> tuple[str, ...]:
    error_status: Final = error_status_code(exc, status.HTTP_500_INTERNAL_SERVER_ERROR)
    error: Final = google_error_body(
        error_status, redact_internal_details_from_client_message(proxy_exception_from_route_error(exc).message)
    )
    return (google_late_error_chunk(error).decode(),)


def _google_late_body_frames(produced: object) -> tuple[bytes, ...]:
    return (
        google_late_body_chunk(
            require_attributes(produced, _CarriesStatusCode, "status_code").status_code,
            bytes(require_attributes(produced, _RenderedBody, "body").body),
        ),
    )


OPENAI_LATE_SSE_FRAMING: Final = LateSseFraming(failure=_openai_late_failure_frames, body=_openai_late_body_frames)
ANTHROPIC_LATE_SSE_FRAMING: Final = LateSseFraming(
    failure=_anthropic_late_failure_frames, body=_openai_late_body_frames
)
RESPONSES_LATE_SSE_FRAMING: Final = LateSseFraming(
    failure=_responses_late_failure_frames, body=_responses_late_body_frames
)
GOOGLE_LATE_SSE_FRAMING: Final = LateSseFraming(
    failure=_google_late_failure_frames, body=_google_late_body_frames, frames_error_status_streams=True
)


@dataclass(frozen=True, slots=True)
class FirstChunkSseFraming:
    """How a stream's first chunk is read for an error, and how the stream ends when reading it fails."""

    data_payload: SseDataPayload
    error_frames: Callable[[Mapping[str, object]], tuple[str, ...]]
    lowest_error_status: int


OPENAI_FIRST_CHUNK_FRAMING: Final = FirstChunkSseFraming(
    data_payload=_sse_data_payload, error_frames=_sse_error_frames, lowest_error_status=HTTPStatus.CONTINUE
)
RESPONSES_FIRST_CHUNK_FRAMING: Final = FirstChunkSseFraming(
    data_payload=_responses_event_data_payload,
    error_frames=_responses_error_frames,
    lowest_error_status=HTTPStatus.BAD_REQUEST,
)


@dataclass(frozen=True, slots=True)
class SseFraming:
    first_chunk: FirstChunkSseFraming
    late: LateSseFraming


OPENAI_SSE_FRAMING: Final = SseFraming(first_chunk=OPENAI_FIRST_CHUNK_FRAMING, late=OPENAI_LATE_SSE_FRAMING)
RESPONSES_SSE_FRAMING: Final = SseFraming(first_chunk=RESPONSES_FIRST_CHUNK_FRAMING, late=RESPONSES_LATE_SSE_FRAMING)


def _sse_stream_headers(headers: Mapping[str, str]) -> Mapping[str, str]:
    """`headers` plus the two that stop reverse proxies from buffering SSE (issue #28384)."""
    return MappingProxyType({**headers, **_TTFT_KEEPALIVE_HEADERS})


async def _resolve_stream_headers(
    headers: Mapping[str, str], refresh_headers: Callable[[], Awaitable[Mapping[str, str]]] | None
) -> Mapping[str, str]:
    if refresh_headers is None:
        return headers
    try:
        return await refresh_headers()
    except Exception as e:  # noqa: BLE001  # a stream whose first chunk is already paid for must not fail over its headers
        verbose_proxy_logger.exception("Error refreshing streaming response headers: %s", e)
        return headers


_NO_GENERAL_SETTINGS: Final[Mapping[str, object]] = MappingProxyType({})


async def create_response(
    generator: AsyncGenerator[str | bytes, None] | Coroutine[object, object, AsyncGenerator[str | bytes, None]],
    media_type: str,
    headers: Mapping[str, str],
    default_status_code: int = status.HTTP_200_OK,
    request: Request | None = None,
    refresh_headers: Callable[[], Awaitable[Mapping[str, str]]] | None = None,
    general_settings: Mapping[str, object] = _NO_GENERAL_SETTINGS,
    framing: FirstChunkSseFraming = OPENAI_FIRST_CHUNK_FRAMING,
) -> StreamingResponse | JSONResponse:
    """
    Create streaming response, checking if the first chunk is an error.
    If the first chunk is an error, return a standard JSON error response.
    Otherwise, return StreamingResponse and stream all content.

    ``refresh_headers`` is consulted once the first chunk has been buffered, for
    callers whose headers can only be known then. ``general_settings`` decides whether
    the first-chunk error body also carries the ``x-litellm-call-id`` header's value.
    """
    first_chunk_value: str | bytes | None = None
    final_status_code = default_status_code

    try:
        # Handle coroutine that returns a generator
        if asyncio.iscoroutine(generator):
            generator = await generator

        # Now get the first chunk from the actual generator
        first_chunk_value = await _buffer_first_chunk_honoring_disconnect(generator, request)
        resolved_headers: Final = await _resolve_stream_headers(headers, refresh_headers)

        if isinstance(first_chunk_value, AnthropicErrorSseFrame):
            with contextlib.suppress(Exception):
                await generator.aclose()
            return JSONResponse(
                status_code=first_chunk_value.status_code,
                content=first_chunk_value.json_body(
                    error_body_call_id(general_settings, resolved_headers.get(LITELLM_CALL_ID_HEADER))
                ),
                headers=resolved_headers,
            )

        if first_chunk_value is not None:
            try:
                error_code_from_chunk: Final = await _parse_event_data_for_error(
                    first_chunk_value, framing.data_payload
                )
                if error_code_from_chunk is not None and error_code_from_chunk >= framing.lowest_error_status:
                    # First chunk is an error, stream hasn't really started yet
                    # Should return standard JSON error response instead of SSE format
                    final_status_code = error_code_from_chunk
                    verbose_proxy_logger.debug(
                        "Error detected in first stream chunk. Returning JSON error response with status code: %s",
                        final_status_code,
                    )

                    # Parse error content
                    error_dict: Final = with_call_id(
                        JSON_OBJECT.validate_python(
                            _extract_error_from_sse_chunk(first_chunk_value, framing.data_payload)
                        ),
                        error_body_call_id(general_settings, resolved_headers.get(LITELLM_CALL_ID_HEADER)),
                    )

                    # Consume and close generator (avoid resource leak)
                    _mark_first_stream_frame_refused(request)
                    try:
                        await generator.aclose()
                    except Exception:
                        pass

                    # Return JSON format error response
                    return JSONResponse(
                        status_code=final_status_code,
                        content={"error": error_dict},
                        headers=resolved_headers,
                    )
            except Exception as e:
                verbose_proxy_logger.debug("Error parsing first chunk value: %s", e)

    except _ClientDisconnectedBeforeFirstChunk:
        # Client vanished during the time-to-first-token wait; the upstream
        # stream is already closed. Return a 499 the (now-gone) client never reads.
        return _client_disconnected_response(headers)
    except StopAsyncIteration:
        # Generator was empty. Default status
        async def empty_gen() -> AsyncGenerator[str, None]:
            if False:
                yield

        return StreamingResponse(
            empty_gen(),
            media_type=media_type,
            headers=_sse_stream_headers(await _resolve_stream_headers(headers, refresh_headers)),
            status_code=default_status_code,
        )
    except Exception as e:
        # Unexpected error consuming first chunk.
        verbose_proxy_logger.exception("Error consuming first chunk from generator: %s", e)

        error_status, error_obj = sse_error_payload(e)

        async def error_gen_message() -> AsyncGenerator[str, None]:
            for frame in framing.error_frames(error_obj):
                yield frame

        return StreamingResponse(
            error_gen_message(),
            media_type=media_type,
            headers=_sse_stream_headers(await _resolve_stream_headers(headers, refresh_headers)),
            status_code=error_status,
        )

    async def combined_generator() -> AsyncGenerator[str | bytes, None]:
        if not _DD_STREAMING_TRACE_ENABLED:
            # Fast path: no per-chunk span object / context-manager overhead.
            if first_chunk_value is not None:
                yield first_chunk_value
            async for chunk in generator:
                yield chunk
            return
        if first_chunk_value is not None:
            with tracer.trace(DD_TRACER_STREAMING_CHUNK_YIELD_RESOURCE):
                yield first_chunk_value
        async for chunk in generator:
            with tracer.trace(DD_TRACER_STREAMING_CHUNK_YIELD_RESOURCE):
                yield chunk

    return _UpstreamClosingStreamingResponse(
        combined_generator(),
        media_type=media_type,
        headers=_sse_stream_headers(resolved_headers),
        status_code=final_status_code,
        upstream_generator=generator,
    )


_TTFT_KEEPALIVE_HEADERS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "cache-control": "no-cache",
        "x-accel-buffering": "no",
    }
)


def ttft_keepalive_interval(request_data: Mapping[str, object], llm_router: Router | None = None) -> float | None:
    """The operator's keepalive interval, but only for a request that asked to stream.

    Resolved through the deployments the request could land on, so a deployment's
    `keepalive_seconds: 0` stays the hard disable it is documented to be rather
    than being switched back on by the global default.
    """
    if request_data.get("stream") is not True:
        return None
    requested_model: Final = request_data.get("model")
    deployments: Final = (
        llm_router.registry().deployments(model_name=requested_model) or ()
        if llm_router is not None and isinstance(requested_model, str)
        else ()
    )
    return resolve_ttft_keepalive_interval(deployments, litellm.sse_keepalive_ping_interval_seconds)


async def aclose_streaming_response(produced: object) -> None:
    """Run the cleanup Starlette would have run, for a response it never called.

    Closing an already-closed async generator is a no-op, so this is safe to call
    from both the relay's own teardown and the outer one.
    """
    if not isinstance(produced, StreamingResponse):
        return
    targets: Final = (
        (produced.body_iterator, produced.upstream_generator)
        if isinstance(produced, _UpstreamClosingStreamingResponse)
        else (produced.body_iterator,)
    )
    for target in targets:
        aclose = getattr(target, "aclose", None)
        if aclose is None:
            continue
        try:
            await aclose()
        except BaseException as exc:  # noqa: BLE001  # teardown must not mask why the stream ended
            verbose_proxy_logger.debug("error closing relayed streaming generator: %s", exc)


async def _abandon_late_producer(produce_task: "asyncio.Future[_LateResponseT]") -> None:
    if not produce_task.done():
        produce_task.cancel()
        with anyio.CancelScope(shield=True):
            with contextlib.suppress(BaseException):
                await produce_task
    elif not produce_task.cancelled():
        # The upstream may have answered while nobody was draining this
        # relay, e.g. the client vanished first. Nothing else holds that
        # response, so its stream only gets closed here.
        with anyio.CancelScope(shield=True):
            with contextlib.suppress(BaseException):
                await aclose_streaming_response(produce_task.result())


def _abandoned_producer_failure(produce_task: "asyncio.Future[_LateResponseT]") -> Exception | None:
    answered: Final = not produce_task.cancelled() and produce_task.exception() is None
    if answered:
        return None
    failure: Final = None if produce_task.cancelled() else produce_task.exception()
    if isinstance(failure, Exception):
        return failure
    return HTTPException(status_code=LITELLM_HTTP_STATUS_CLIENT_DISCONNECTED, detail=LITELLM_CLIENT_DISCONNECT_DETAIL)


def _encoded_chunk(chunk: str | bytes | memoryview) -> bytes:
    return chunk.encode("utf-8") if isinstance(chunk, str) else bytes(chunk)


async def _relay_late_response(produced: object, framing: LateSseFraming) -> AsyncGenerator[bytes, None]:
    """Replay a Response that was built after a keepalive had already opened the wire."""
    if not isinstance(produced, StreamingResponse):
        # The status line is already on the wire, so a non-streaming body, an error
        # body included, can only reach the client as an SSE frame.
        for frame in framing.body(produced):
            yield frame
        return

    try:
        if framing.frames_error_status_streams and produced.status_code >= HTTPStatus.BAD_REQUEST:
            error_body: Final = b"".join([_encoded_chunk(chunk) async for chunk in produced.body_iterator])
            for frame in framing.body(Response(content=error_body, status_code=produced.status_code)):
                yield frame
            return
        async for chunk in produced.body_iterator:
            yield _encoded_chunk(chunk)
    finally:
        # Starlette never called this response, so the cleanup its __call__ would
        # have run has to happen here or the upstream LLM connection leaks.
        with anyio.CancelScope(shield=True):
            await aclose_streaming_response(produced)


async def _late_block_or_failure(
    exc: Exception,
    on_passthrough_block: Callable[[ModifyResponseException], Awaitable[Response]] | None,
) -> Response | Exception:
    if not isinstance(exc, ModifyResponseException) or on_passthrough_block is None:
        return exc
    try:
        return await on_passthrough_block(exc)
    except Exception as block_failure:  # noqa: BLE001  # the client still needs a frame that ends the stream
        return block_failure


async def _sanitized_late_failure(
    exc: Exception,
    on_late_failure: "Callable[[Exception], Awaitable[HTTPException | None]] | None",
) -> Exception:
    """Report a late failure and return whatever should reach the client.

    ``post_call_failure_hook`` lets a callback replace the client-facing error, by
    returning a replacement or by raising one, and both are used elsewhere in this
    module. Serializing the original would leak provider detail a deployment had
    configured away, so the hook's answer wins. A callback that fails some other
    way is a bug in the callback, not a reason to lose the real error.
    """
    if on_late_failure is None:
        return exc
    try:
        replacement: Final = await on_late_failure(exc)
    except HTTPException as raised_replacement:
        return raised_replacement
    except Exception as hook_failure:  # noqa: BLE001  # a broken callback must not replace the real error
        verbose_proxy_logger.exception("post_call_failure_hook raised while reporting a late failure: %s", hook_failure)
        return exc
    return replacement if replacement is not None else exc


async def open_sse_before_first_byte(
    produce_response: Awaitable[_LateResponseT],
    ping_interval_seconds: float | str | None,
    media_type: str = "text/event-stream",
    on_late_failure: Callable[[Exception], Awaitable[HTTPException | None]] | None = None,
    late_framing: LateSseFraming = OPENAI_LATE_SSE_FRAMING,
    on_passthrough_block: Callable[[ModifyResponseException], Awaitable[Response]] | None = None,
) -> _LateResponseT | StreamingResponse:
    """Write SSE keepalive comments while the upstream LLM call is still in flight.

    The whole time-to-first-token is spent inside `produce_response`: the upstream
    withholds its response headers until it emits its first token, so nothing has
    entered the ASGI response phase yet and the proxy writes zero bytes. An
    intermediary with an idle read timeout (AWS ALB and nginx both default to 60s)
    then drops a connection that is perfectly healthy.

    When `produce_response` does not finish within one interval, the response is
    opened immediately and `: ping` comments, which every conformant SSE client
    ignores, fill the wire until the real response is ready to be replayed onto it.
    Committing the status line that early is the cost: a failure discovered after
    the first ping reaches the client as an SSE error frame under a 200 rather than
    as an HTTP error status, and LiteLLM's own `x-litellm-*` response headers are
    not yet known. Both are why this stays off until an operator sets an interval.
    A passthrough guardrail block is not a failure: when the route passes
    `on_passthrough_block`, the stream it builds for the block is relayed.
    """
    interval: Final = coerce_keepalive_interval(ping_interval_seconds)
    if interval is None:
        return await produce_response

    # Share admission state with stream cleanup before the producer copies this context.
    get_or_create_request_stash()
    produce_task: Final = asyncio.ensure_future(produce_response)
    try:
        await asyncio.wait((produce_task,), timeout=interval)
    except BaseException:
        await _abandon_late_producer(produce_task)
        raise
    if produce_task.done():
        # Fast path: the upstream answered inside one interval, so nothing was
        # written early and this is byte-identical to not being wrapped at all.
        return produce_task.result()

    async def keepalive_then_relay() -> AsyncGenerator[bytes, None]:
        try:
            while not produce_task.done():
                yield SSE_COMMENT_PING_BYTES
                await asyncio.wait((produce_task,), timeout=interval)
        except BaseException:
            await _abandon_late_producer(produce_task)
            failure: Final = _abandoned_producer_failure(produce_task)
            if failure is not None:
                with anyio.CancelScope(shield=True):
                    await _sanitized_late_failure(failure, on_late_failure)
            raise
        try:
            try:
                produced: Final = produce_task.result()
            except Exception as exc:  # noqa: BLE001  # the status line is already sent; surface it as a frame
                late: Final = await _late_block_or_failure(exc, on_passthrough_block)
                if isinstance(late, Response):
                    async for chunk in _relay_late_response(late, late_framing):
                        yield chunk
                    return
                if _is_client_disconnect(late):
                    verbose_proxy_logger.info("client disconnected after its SSE keepalive had opened the response")
                else:
                    verbose_proxy_logger.exception(
                        "request failed after its SSE keepalive had opened the response: %s", late
                    )
                # The caller's own `except` never sees this, so its failure hook
                # would never fire and the failure would go unaudited. The hook
                # also gets to sanitize what reaches the client, by returning or
                # raising a replacement, so its answer decides the frame.
                for frame in late_framing.failure(await _sanitized_late_failure(late, on_late_failure)):
                    yield frame.encode()
                return
            async for chunk in _relay_late_response(produced, late_framing):
                yield chunk
        finally:
            await _abandon_late_producer(produce_task)

    verbose_proxy_logger.info(
        "no upstream response after %ss, opening the SSE response early and sending keepalives", interval
    )
    return StreamingResponse(
        keepalive_then_relay(),
        media_type=media_type,
        headers=_TTFT_KEEPALIVE_HEADERS,
    )


def is_azure_model_router_request(model: str, hidden_params: Mapping[str, object] | None = None) -> bool:
    """
    Check if a request went down the Azure Model Router route.

    ``model`` here is what the *client* sent, a model group alias with no ``model_router/``
    prefix, so matching on it alone only works when the operator happened to put "model-router"
    in the alias. Where the response is in hand its stamp answers this outright, so callers
    should pass ``hidden_params``.

    Args:
        model: The requested model name
        hidden_params: ``_hidden_params`` from the response, when the caller has it

    Returns:
        bool: True if this is an Azure Model Router request
    """
    from litellm.llms.azure_ai.common_utils import AzureFoundryModelInfo

    return AzureFoundryModelInfo.is_model_router_call(model=model, hidden_params=hidden_params)


_is_azure_model_router_request: Final = is_azure_model_router_request


def _litellm_model_prefix(response: object, logging_obj: LiteLLMLoggingObj) -> str | None:
    prefix: Final = (
        get_hidden_params_dict(response).get(LITELLM_MODEL_PREFIX_HIDDEN_PARAM)
        or get_hidden_params_dict(logging_obj.bridged_model_response).get(LITELLM_MODEL_PREFIX_HIDDEN_PARAM)
        or logging_obj.cached_model_prefix
    )
    return prefix if isinstance(prefix, str) else None


def _without_litellm_model_prefix(
    response_obj: _ResponseT, log_context: str, litellm_model_prefix: str | None
) -> _ResponseT:
    model: Final[object] = (
        response_obj.get("model") if is_str_keyed_dict(response_obj) else getattr(response_obj, "model", None)
    )
    if litellm_model_prefix is None or not isinstance(model, str):
        return response_obj
    served_model: Final = model.removeprefix(litellm_model_prefix)
    if not served_model:
        return response_obj
    return _restamp_response_model(response_obj=response_obj, requested_model=served_model, log_context=log_context)


_INTERACTION_TOKEN_TOTALS: Final = ("total_input_tokens", "total_output_tokens")


def _with_completed_interaction_cost(
    response: _ResponseT, job_cost: float | str, logging_obj: LiteLLMLoggingObj
) -> _ResponseT:
    if not isinstance(response, InteractionsAPIResponse) or response.status != "completed" or not response.usage:
        return response
    stamped_cost: Final = finite_cost(response.hidden_params.get("response_cost"))
    cost: Final = stamped_cost if stamped_cost is not None else finite_cost(job_cost)
    if cost is None or (cost == 0 and not _is_known_zero_interaction_price(response, response.usage, logging_obj)):
        return response
    return response.model_copy(update={"usage": {**response.usage, "cost": cost}})


def _is_known_zero_interaction_price(
    response: InteractionsAPIResponse, usage: Mapping[str, object], logging_obj: LiteLLMLoggingObj
) -> bool:
    reports_zero_tokens: Final = all(
        type(usage.get(field)) is int and usage.get(field) == 0 for field in _INTERACTION_TOKEN_TOTALS
    )
    return logging_obj.is_usage_explicitly_free(response) or (
        reports_zero_tokens and logging_obj.prices_zero_token_usage(response)
    )


def _override_openai_response_model(
    *,
    response_obj: _ResponseT,
    requested_model: str,
    log_context: str,
    return_raw_model_name: bool = False,
    litellm_model_prefix: str | None = None,
    routed_model: str | None = None,
) -> _ResponseT:
    """
    Force the OpenAI-compatible `model` field in the response to match what the client requested.

    LiteLLM internally prefixes some provider/deployment model identifiers (e.g. `hosted_vllm/...`).
    That internal identifier should not be returned to clients in the OpenAI `model` field.

    Note: This is intentionally verbose at debug level. A model mismatch is a useful signal that an
    internal model identifier is being stamped/preserved somewhere in the request/response pipeline.
    We log mismatches as debug (and then restamp to the client-requested value) so these paths stay
    observable for maintainers without breaking client compatibility or alarming operators.

    Responses that omit an OpenAI-style `model` field are left unchanged (silent return),
    including dict responses with no `model` key.

    Exceptions:
    1. If a fallback to another model group occurred (x-litellm-attempted-fallbacks > 0 and
       x-litellm-model-group is neither the requested model nor routed_model, the group a
       proxy alias mapped it to), we preserve the actual model that was used (the fallback
       model). An order fallback stays in the requested group.
    2. If the request was to an Azure Model Router, we preserve the actual model
       that was used (e.g., gpt-5-nano-2025-08-07) instead of the router model.
    3. If this was a fastest_response batch completion, use the winning model's
       model group name instead of the comma-separated list the client sent.
    4. Image responses keep the model the provider reported, or none when it reported
       none, the same as the `completed` event of a streamed image.
    """
    if isinstance(response_obj, ImageResponse):
        return response_obj
    if return_raw_model_name:
        return _without_litellm_model_prefix(response_obj, log_context, litellm_model_prefix)
    if not requested_model:
        return response_obj

    hidden_params: Final = get_hidden_params_dict(response_obj)
    if isinstance(hidden_params, dict):
        # Check if a fallback occurred - if so, preserve the actual model used
        fallback_headers: Final = hidden_params.get("additional_headers", {}) or {}
        attempted_fallbacks: Final = fallback_headers.get("x-litellm-attempted-fallbacks", None)
        serving_model_group: Final = fallback_headers.get("x-litellm-model-group")
        if (
            attempted_fallbacks is not None
            and attempted_fallbacks > 0
            and serving_model_group not in (requested_model, routed_model or requested_model)
        ):
            verbose_proxy_logger.debug(
                "%s: fallback detected (attempted_fallbacks=%d), preserving actual model used instead of overriding to requested model.",
                log_context,
                attempted_fallbacks,
            )
            return response_obj

        # For fastest_response batch completions, use the winning model's group
        # name rather than the comma-separated list the client sent.
        if hidden_params.get("fastest_response_batch_completion"):
            if serving_model_group:
                verbose_proxy_logger.debug(
                    "%s: fastest_response detected, using winning model group=%r instead of requested=%r.",
                    log_context,
                    serving_model_group,
                    requested_model,
                )
                requested_model = serving_model_group
            else:
                verbose_proxy_logger.debug(
                    "%s: fastest_response detected but no model group header found, preserving actual model from response.",
                    log_context,
                )
                return response_obj

    # Check if this is an Azure Model Router request - if so, preserve the actual model used
    if is_azure_model_router_request(requested_model, hidden_params):
        verbose_proxy_logger.debug(
            "%s: Azure Model Router detected - preserving actual model used from response instead of overriding to router model.",
            log_context,
        )
        return response_obj

    return _restamp_response_model(response_obj=response_obj, requested_model=requested_model, log_context=log_context)


def _routed_model(data: Mapping[str, object]) -> str | None:
    model: Final = data.get("model")
    return model if isinstance(model, str) else None


def _restamp_response_model(*, response_obj: _ResponseT, requested_model: str, log_context: str) -> _ResponseT:
    unchanged_response: Final = response_obj
    if isinstance(response_obj, dict):
        if "model" not in response_obj:
            return unchanged_response
        downstream_model = response_obj.get("model")
        if downstream_model != requested_model:
            verbose_proxy_logger.debug(
                "%s: response model mismatch - requested=%r downstream=%r. Overriding response['model'] to requested model.",
                log_context,
                requested_model,
                downstream_model,
            )
        response_obj["model"] = requested_model
        return unchanged_response

    if not hasattr(response_obj, "model"):
        return response_obj

    downstream_model = getattr(response_obj, "model", None)
    if downstream_model != requested_model:
        verbose_proxy_logger.debug(
            "%s: response model mismatch - requested=%r downstream=%r. Overriding response.model to requested model.",
            log_context,
            requested_model,
            downstream_model,
        )

    if isinstance(response_obj, BaseModel) and response_obj.model_config.get("frozen"):
        return response_obj.model_copy(update={"model": requested_model})

    try:
        setattr(response_obj, "model", requested_model)
    except Exception as e:
        verbose_proxy_logger.debug(
            "%s: failed to override response.model=%r on response_type=%s. error=%s",
            log_context,
            requested_model,
            type(response_obj),
            str(e),
            exc_info=True,
        )
    return response_obj


_METADATA_BUCKET_KEYS: Final = ("metadata", "litellm_metadata")
_RESPONSE_REDACTED_KEYS: Final = ("keyword", "snippet", "match", "regex")


def _request_metadata_buckets(request_data: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    return tuple(bucket for key in _METADATA_BUCKET_KEYS if isinstance(bucket := request_data.get(key), Mapping))


def include_guardrail_response_requested(request_data: Mapping[str, object]) -> bool:
    return any(bucket.get("include_guardrail_response") is True for bucket in _request_metadata_buckets(request_data))


def attach_guardrail_information(response: object, request_data: Mapping[str, object]) -> object:
    recorded: Final[Sequence[object]] = next(
        (
            entries
            for bucket in _request_metadata_buckets(request_data)
            if isinstance(
                entries := bucket.get("standard_logging_guardrail_information"),
                list,
            )
        ),
        (),
    )
    guardrail_information: Final = [
        redact_nested_match_and_regex_keys(entry, keys=_RESPONSE_REDACTED_KEYS)
        for entry in recorded
        if isinstance(entry, dict)
    ]
    if isinstance(response, dict):
        return response | MappingProxyType({"guardrail_information": guardrail_information})
    if isinstance(response, BaseModel) and response.model_config.get("extra") == "allow":
        return response.model_copy(update=MappingProxyType({"guardrail_information": guardrail_information}))
    return response


class CostBreakdownHeaderValues(NamedTuple):
    original_cost: float | None = None
    discount_amount: float | None = None
    margin_total_amount: float | None = None
    margin_percent: float | None = None
    input_cost: float | None = None
    output_cost: float | None = None
    cache_read_cost: float | None = None
    cache_creation_cost: float | None = None
    reasoning_cost: float | None = None
    tool_usage_cost: float | None = None


def _uncached_input_cost(
    input_cost: float | None,
    cache_read_cost: float | None,
    cache_creation_cost: float | None,
) -> float | None:
    """The stored input cost nests the cache costs inside it; headers advertise the additive split instead."""
    if input_cost is None:
        return None
    return input_cost - (cache_read_cost or 0.0) - (cache_creation_cost or 0.0)


_ZERO_COST_BREAKDOWN: Final = CostBreakdownHeaderValues(
    original_cost=0.0,
    discount_amount=0.0,
    margin_total_amount=0.0,
    margin_percent=0.0,
    input_cost=0.0,
    output_cost=0.0,
    tool_usage_cost=0.0,
)
"""The component split a call priced at zero advertises, so a client reading the cost headers off a
read or management route still finds the whole family rather than a partially populated one."""


def _totals_to_zero(response_cost: float | str | None) -> bool:
    """Whether the total these headers carry is zero, counting a total no route ever priced as one.

    A component split is only reported as zero alongside a total that agrees with it, so a read
    that did price normally never advertises a real total beside an all-zero split.
    """
    if response_cost is None or response_cost == "":
        return True
    try:
        return float(response_cost) == 0.0
    except (TypeError, ValueError):
        return False


def _is_cache_hit(litellm_logging_obj: LiteLLMLoggingObj) -> bool:
    caching_details: Final = litellm_logging_obj.caching_details
    return caching_details is not None and caching_details.get("cache_hit") is True


_ANTHROPIC_MESSAGES_CALL_TYPES: Final = frozenset({CallTypes.anthropic_messages, CallTypes.aanthropic_messages})


def _anthropic_messages_cache_key_header(response_cache_key: object, logging_obj: LiteLLMLoggingObj) -> object:
    if (
        response_cache_key
        or logging_obj.call_type not in _ANTHROPIC_MESSAGES_CALL_TYPES
        or not _is_cache_hit(logging_obj)
    ):
        return response_cache_key
    return logging_obj.get_preset_cache_key() or response_cache_key


_RESPONSE_HEADERS: Final = TypeAdapter(Mapping[str, object])


def _sendable_provider_headers(provider_headers: Mapping[str, object]) -> Mapping[str, str]:
    return {
        name: sendable
        for name, value in provider_headers.items()
        if (sendable := _sendable_header_value(str(value))) is not None
    }


def _bridged_provider_headers(response: object, logging_obj: LiteLLMLoggingObj) -> Mapping[str, str]:
    if not isinstance(response, dict):
        return {}
    if logging_obj.call_type not in _ANTHROPIC_MESSAGES_CALL_TYPES:
        return _sendable_provider_headers(logging_obj.bridged_provider_headers or {})
    recorded: Final = logging_obj.model_call_details.get("response_headers")
    return _sendable_provider_headers(
        process_response_headers(_RESPONSE_HEADERS.validate_python(recorded))
        if isinstance(recorded, Mapping)
        else fireworks_provider_headers(logging_obj.bridged_model_response)
    )


_ADDITIVE_COST_BREAKDOWN_FIELDS: Final = (
    "input_cost",
    "output_cost",
    "cache_read_cost",
    "cache_creation_cost",
    "reasoning_cost",
    "tool_usage_cost",
    "original_cost",
    "discount_amount",
    "margin_total_amount",
    "guardrail_cost",
    "total_cost",
)
_COST_BREAKDOWN_ADAPTER: Final = TypeAdapter(CostBreakdown)


def _agentic_subcall_costs(litellm_logging_obj: LiteLLMLoggingObj | None) -> tuple[AgenticSubCallCost, ...]:
    if not isinstance(litellm_logging_obj, LiteLLMLoggingObj):
        return ()
    return litellm_logging_obj.agentic_subcall_costs


def _customer_margin_multiplier(litellm_logging_obj: LiteLLMLoggingObj | None) -> float:
    if not isinstance(litellm_logging_obj, LiteLLMLoggingObj):
        return 1.0
    finalized: Final = litellm_logging_obj.finalized_cost
    if finalized is None or finalized.breakdown is None:
        return 1.0
    raw_margin: Final[object] = finalized.breakdown.get("customer_margin_percent")
    if (
        isinstance(raw_margin, (int, float))
        and not isinstance(raw_margin, bool)
        and finite_cost(raw_margin) is not None
    ):
        return 1.0 + float(raw_margin)
    return 1.0


def _response_cost_with_agentic_subcalls(
    response_cost: float | str | None,
    litellm_logging_obj: LiteLLMLoggingObj | None,
) -> float | str | None:
    if isinstance(response_cost, bool) or not isinstance(response_cost, (int, float)):
        return response_cost
    subcalls: Final = _agentic_subcall_costs(litellm_logging_obj)
    if not subcalls:
        return response_cost
    multiplier: Final = _customer_margin_multiplier(litellm_logging_obj)
    return float(response_cost) + sum(entry.cost * multiplier for entry in subcalls)


def _subcall_breakdown_entry(entry: AgenticSubCallCost) -> CostBreakdown | None:
    if entry.cost_breakdown is not None:
        return entry.cost_breakdown
    if entry.is_search:
        return CostBreakdown(
            tool_usage_cost=entry.cost,
            original_cost=entry.cost,
            total_cost=entry.cost,
        )
    return None


def _combine_agentic_subcall_breakdowns(
    base_breakdown: CostBreakdown | None,
    litellm_logging_obj: LiteLLMLoggingObj,
) -> CostBreakdown | None:
    subcalls: Final = _agentic_subcall_costs(litellm_logging_obj)
    if not subcalls:
        return base_breakdown

    base_cost: Final[object] = (
        litellm_logging_obj.finalized_cost.amount
        if litellm_logging_obj.finalized_cost is not None
        else litellm_logging_obj.model_call_details.get("response_cost")
    )
    if base_breakdown is None:
        is_positive_base_cost: Final = (
            isinstance(base_cost, (int, float)) and not isinstance(base_cost, bool) and base_cost > 0
        )
        if is_positive_base_cost:
            return None

    nonzero_subcalls: Final = tuple(entry for entry in subcalls if entry.cost > 0)
    subcall_breakdowns: Final = tuple(_subcall_breakdown_entry(entry) for entry in nonzero_subcalls)
    if any(item is None for item in subcall_breakdowns):
        return None

    breakdowns: Final[tuple[Mapping[str, object], ...]] = (
        *((base_breakdown,) if base_breakdown is not None else ()),
        *(item for item in subcall_breakdowns if item is not None),
    )
    if not breakdowns:
        return None

    additive_totals: Final[Mapping[str, float]] = {
        field: sum(values)
        for field in _ADDITIVE_COST_BREAKDOWN_FIELDS
        if (
            values := tuple(
                float(field_value)
                for breakdown in breakdowns
                if isinstance((field_value := breakdown.get(field)), (int, float)) and not isinstance(field_value, bool)
            )
        )
    }
    margin_percents: Final = tuple(
        float(margin_value)
        for breakdown in breakdowns
        if isinstance((margin_value := breakdown.get("margin_percent")), (int, float))
        and not isinstance(margin_value, bool)
    )
    margin_entry: Final[Mapping[str, float]] = (
        {"margin_percent": margin_percents[0]}
        if len(margin_percents) == len(breakdowns) and len(set(margin_percents)) == 1
        else {}
    )
    return _COST_BREAKDOWN_ADAPTER.validate_python({**additive_totals, **margin_entry})


def _get_cost_breakdown_from_logging_obj(
    litellm_logging_obj: LiteLLMLoggingObj | None,
    response_cost: float | str | None = None,
) -> CostBreakdownHeaderValues:
    """Extract discount, margin, and per-component cost information from logging object's cost breakdown.

    A cache hit reports every component as zero. A non-inference call that priced at zero never
    records a breakdown, so its components are reported as zero too. Any such call that did price
    normally (retrieving a background response, and the cost poller's read of one) reports the
    breakdown it stored, or nothing at all when the breakdown has not landed yet.
    """
    if not litellm_logging_obj or not hasattr(litellm_logging_obj, "cost_breakdown"):
        return CostBreakdownHeaderValues()
    if litellm_logging_obj.finalized_cost is None and _is_cache_hit(litellm_logging_obj):
        return _ZERO_COST_BREAKDOWN

    base_cost_breakdown: Final = (
        litellm_logging_obj.finalized_cost.logging_breakdown()
        if litellm_logging_obj.finalized_cost is not None
        else litellm_logging_obj.cost_breakdown
    )
    cost_breakdown: Final = _combine_agentic_subcall_breakdowns(base_cost_breakdown, litellm_logging_obj)
    if not cost_breakdown:
        if litellm_logging_obj.call_type in NON_INFERENCE_CALL_TYPES and _totals_to_zero(response_cost):
            return _ZERO_COST_BREAKDOWN
        return CostBreakdownHeaderValues()

    return CostBreakdownHeaderValues(
        original_cost=cost_breakdown.get("original_cost"),
        discount_amount=cost_breakdown.get("discount_amount"),
        margin_total_amount=cost_breakdown.get("margin_total_amount"),
        margin_percent=cost_breakdown.get("margin_percent"),
        input_cost=_uncached_input_cost(
            input_cost=cost_breakdown.get("input_cost"),
            cache_read_cost=cost_breakdown.get("cache_read_cost"),
            cache_creation_cost=cost_breakdown.get("cache_creation_cost"),
        ),
        output_cost=cost_breakdown.get("output_cost"),
        cache_read_cost=cost_breakdown.get("cache_read_cost"),
        cache_creation_cost=cost_breakdown.get("cache_creation_cost"),
        reasoning_cost=cost_breakdown.get("reasoning_cost"),
        tool_usage_cost=cost_breakdown.get("tool_usage_cost"),
    )


def _header_value(value: float | None) -> str | None:
    return str(value) if finite_cost(value) is not None else None


def _response_cost_header_value(hidden_params: Mapping[str, object]) -> float | str:
    if hidden_params.get("cache_hit") is True:
        return 0.0
    response_cost: Final = hidden_params.get("response_cost")
    if isinstance(response_cost, str):
        return response_cost
    return response_cost if isinstance(response_cost, int | float) and finite_cost(response_cost) else ""


def response_cost_with_failed_attempts(response_cost: object, logging_obj: object) -> float | str:
    if isinstance(response_cost, str):
        return response_cost
    own_cost: Final = response_cost if isinstance(response_cost, int | float) else 0.0
    if not isinstance(logging_obj, LiteLLMLoggingObj):
        return own_cost or ""
    return logging_obj.with_failed_attempts_owed(own_cost) or ""


def stream_response_cost_header_value(
    served_image: bool, hidden_params: Mapping[str, object], logging_obj: object
) -> float | str:
    if served_image and hidden_params.get("cache_hit") is not True:
        return response_cost_with_failed_attempts(hidden_params.get("response_cost"), logging_obj)
    return _response_cost_header_value(hidden_params)


def _failed_request_response_cost(
    request_data: Mapping[str, object],
    logging_obj: LiteLLMLoggingObj | None,
    failed_in_agentic_follow_up: bool,
) -> float:
    if failed_in_agentic_follow_up:
        return failure_row_response_cost(request_data)
    if logging_obj is not None and logging_obj.finalized_cost is not None:
        return logging_obj.finalized_cost.amount
    return (failure_row_response_cost(request_data) or 0) if request_data.get("call_type") in IMAGE_CALL_TYPES else 0


def cost_headers(
    response_cost: float | str | None, litellm_logging_obj: LiteLLMLoggingObj | None
) -> Mapping[str, str | None]:
    effective_response_cost: Final = _response_cost_with_agentic_subcalls(response_cost, litellm_logging_obj)
    prepared_cost: Final = litellm_logging_obj.prepared_cost if litellm_logging_obj is not None else None
    if effective_response_cost == 0 and prepared_cost is not None and not prepared_cost.price_known:
        return {}
    cost_breakdown: Final = _get_cost_breakdown_from_logging_obj(
        litellm_logging_obj=litellm_logging_obj, response_cost=effective_response_cost
    )
    return {
        "x-litellm-response-cost": str(effective_response_cost),
        "x-litellm-response-cost-original": _header_value(cost_breakdown.original_cost),
        "x-litellm-response-cost-discount-amount": _header_value(cost_breakdown.discount_amount),
        "x-litellm-response-cost-margin-amount": _header_value(cost_breakdown.margin_total_amount),
        "x-litellm-response-cost-margin-percent": _header_value(cost_breakdown.margin_percent),
        "x-litellm-response-cost-input": _header_value(cost_breakdown.input_cost),
        "x-litellm-response-cost-output": _header_value(cost_breakdown.output_cost),
        "x-litellm-response-cost-cache-read": _header_value(cost_breakdown.cache_read_cost),
        "x-litellm-response-cost-cache-creation": _header_value(cost_breakdown.cache_creation_cost),
        "x-litellm-response-cost-reasoning": _header_value(cost_breakdown.reasoning_cost),
        "x-litellm-response-cost-tool-usage": _header_value(cost_breakdown.tool_usage_cost),
    }


def _classifier_cost_from_request_data(request_data: Mapping[str, object] | None) -> float | None:
    """Cost of the auto-router's LLM classifier call, read from the request's routing_decision.

    The pre-routing hook records the decision in `litellm_metadata` on messages/batch-style
    routes and in `metadata` on chat-style routes, so both buckets are consulted, in the same
    precedence `get_or_create_metadata_bucket` writes them.
    """
    from litellm.proxy.spend_tracking.savings import classifier_cost_from_decision

    data: Final = request_data or {}
    for metadata_key in ("litellm_metadata", "metadata"):
        metadata = data.get(metadata_key)
        if not isinstance(metadata, dict):
            continue
        decision = metadata.get("routing_decision")
        if not isinstance(decision, dict):
            continue
        cost = classifier_cost_from_decision(decision)
        if cost is None:
            continue
        return cost
    return None


def _has_attribute_error_in_chain(exc: Exception) -> bool:
    """Walk the exception chain to find an AttributeError at any depth.

    Checks __cause__, __context__, and the litellm-specific original_exception
    attribute iteratively. Depth is capped at DEFAULT_MAX_RECURSE_DEPTH to
    avoid infinite loops from circular exception references.
    """
    stack: Final[list[BaseException]] = [exc]
    seen: Final[set[int]] = set()
    depth = 0
    while stack and depth < DEFAULT_MAX_RECURSE_DEPTH:
        current = stack.pop()
        exc_id = id(current)
        if exc_id in seen:
            continue
        seen.add(exc_id)
        if isinstance(current, AttributeError):
            return True
        for attr in ("__cause__", "__context__", "original_exception"):
            inner = getattr(current, attr, None)
            if inner is not None and isinstance(inner, BaseException):
                stack.append(inner)
        depth += 1
    return False


_CLIENT_DISCONNECT_DETAIL: Final = LITELLM_CLIENT_DISCONNECT_DETAIL


@runtime_checkable
class _CarriesLitellmCallId(Protocol):
    litellm_call_id: str | None


def request_litellm_call_id(data: Mapping[str, object]) -> str | None:
    logging_obj: Final = data.get("litellm_logging_obj")
    logged_id: Final = logging_obj.litellm_call_id if isinstance(logging_obj, _CarriesLitellmCallId) else None
    call_id: Final = logged_id or data.get("litellm_call_id")
    return call_id if isinstance(call_id, str) else None


def _is_client_disconnect(e: BaseException) -> bool:
    return getattr(e, "status_code", None) == 499 and getattr(e, "detail", None) == _CLIENT_DISCONNECT_DETAIL


def log_llm_api_exception(e: Exception, litellm_call_id: str | None) -> None:
    if _is_client_disconnect(e):
        verbose_proxy_logger.info(
            "litellm.proxy.proxy_server._handle_llm_api_exception(): client disconnected, "
            "upstream LLM request cancelled - litellm_call_id=%s",
            litellm_call_id,
            extra=MappingProxyType({"litellm_call_id": litellm_call_id}),
        )
        return
    log_fn: Final = (
        verbose_proxy_logger.error
        if is_expected_client_error(e) and not litellm.log_client_error_tracebacks
        else verbose_proxy_logger.exception
    )
    log_fn(
        "litellm.proxy.proxy_server._handle_llm_api_exception(): Exception occured - litellm_call_id=%s - %s",
        litellm_call_id,
        e,
        extra=MappingProxyType({"litellm_call_id": litellm_call_id}),
    )


async def _cancel_llm_call_on_client_disconnect(
    request: Request,
    llm_api_call: "asyncio.Future[_LlmCallT]",
    disconnect_event: asyncio.Event,
) -> None:
    try:
        while True:
            message = await request.receive()
            if message["type"] == "http.disconnect":
                disconnect_event.set()
                llm_api_call.cancel()
                return
    except Exception as exc:
        verbose_proxy_logger.warning(
            "cancel_on_disconnect: request.receive() raised %s; upstream LLM call will not be cancelled on disconnect",
            exc,
        )


def cancel_on_disconnect_enabled(setting: object) -> bool:
    parsed: Final = lax_bool(setting)
    return bool(setting) if parsed is None else parsed


async def await_llm_call_cancelling_on_disconnect(
    request: Request,
    llm_api_call: "asyncio.Future[_LlmCallT]",
) -> _LlmCallT:
    disconnect_event: Final = asyncio.Event()
    monitor: Final = asyncio.create_task(_cancel_llm_call_on_client_disconnect(request, llm_api_call, disconnect_event))
    try:
        return await llm_api_call
    except asyncio.CancelledError:
        if disconnect_event.is_set():
            raise HTTPException(
                status_code=499,
                detail=_CLIENT_DISCONNECT_DETAIL,
            )
        raise
    finally:
        monitor.cancel()


def _timing_values(
    *,
    hidden_params: Mapping[str, object],
    logging_obj: LiteLLMLoggingObj | None,
    use_logging_obj: bool,
) -> Mapping[str, object]:
    """Both timing values from one source, so the two headers always describe the same window.

    /v1/messages returns a plain dict and the Anthropic / Responses bridge stream wrappers carry no
    ``_hidden_params``, so ``update_response_metadata`` leaves their timing on the logging object.
    """
    if hidden_params.get("_response_ms") is not None or not use_logging_obj or logging_obj is None:
        return hidden_params
    return getattr(logging_obj, "response_timing_metrics", None) or {}


def _fallback_refusal_ends_the_walk(
    exc: Exception, at_saturation: bool, general_settings: Mapping[str, object]
) -> bool:
    """At saturation the requested model still has room, so a fallback refused for any reason is a miss. Otherwise a
    fallback's own non-rate-limit failure, or a hard per-model 429, is the answer the caller gets."""
    from litellm.proxy.common_utils.proxy_rate_limit_error import (
        PER_MODEL_RATE_LIMIT_DESCRIPTOR_KEYS,
        ProxyRateLimitError,
        per_model_rate_limits_disable_fallbacks,
    )

    if at_saturation:
        return False
    if not isinstance(exc, ProxyRateLimitError):
        return True
    return exc.descriptor_key in PER_MODEL_RATE_LIMIT_DESCRIPTOR_KEYS and per_model_rate_limits_disable_fallbacks(
        general_settings
    )


async def _fallback_access_groups(
    fallback_model: str, user_api_key_dict: UserAPIKeyAuth, llm_router: Router, proxy_logging_obj: ProxyLogging
) -> tuple[str, ...]:
    from litellm.proxy.auth.auth_checks import (
        collect_matched_model_access_groups,
        get_project_object,
        get_team_membership,
        get_team_object,
    )
    from litellm.proxy.proxy_server import prisma_client, user_api_key_cache

    if prisma_client is None:
        return ()
    team_id: Final = user_api_key_dict.team_id
    user_id: Final = user_api_key_dict.user_id
    project_id: Final = user_api_key_dict.project_id
    team_object: Final = (
        await get_team_object(
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if team_id is not None
        else None
    )
    team_membership: Final = (
        await get_team_membership(
            user_id=user_id,
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if user_id is not None and team_id is not None
        else None
    )
    project_object: Final = (
        await get_project_object(
            project_id=project_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        if project_id is not None
        else None
    )
    return await collect_matched_model_access_groups(
        model=fallback_model,
        valid_token=user_api_key_dict,
        team_object=team_object,
        project_object=project_object,
        llm_router=llm_router,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
        team_membership=team_membership,
        team_membership_loaded=True,
    )


_PER_TOKEN_PRICES: Final[TypeAdapter[tuple[float, float]]] = TypeAdapter(tuple[float, float])
_RESERVATION_ENTRIES: Final[TypeAdapter[tuple[Mapping[str, object], ...]]] = TypeAdapter(
    tuple[Mapping[str, object], ...]
)
_MODEL_ACCESS_GROUP_ENTITY: Final = "Model access group"


def _per_token_prices(llm_router: Router, model: str) -> tuple[float, float] | None:
    info: Final = llm_router.registry().group(model, field="cached_info")
    if info is None:
        return None
    try:
        return _PER_TOKEN_PRICES.validate_python((info.input_cost_per_token, info.output_cost_per_token))
    except ValidationError:
        return None


def _reserved_access_groups(user_api_key_dict: UserAPIKeyAuth) -> frozenset[str] | None:
    """The model access groups the request's ``budget_reservation`` already holds, None when its entries are
    unreadable."""
    reservation: Final = user_api_key_dict.budget_reservation
    if reservation is None:
        return frozenset()
    try:
        entries: Final = _RESERVATION_ENTRIES.validate_python(reservation.get("entries") or ())
    except ValidationError:
        return None
    return frozenset(
        str(entry.get("entity_id")) for entry in entries if entry.get("entity_type") == _MODEL_ACCESS_GROUP_ENTITY
    )


def _reservation_covers(
    user_api_key_dict: UserAPIKeyAuth,
    access_groups: Sequence[str],
    held: frozenset[str] | None,
    requested_model: str,
    fallback_model: str,
    llm_router: Router,
) -> bool:
    """Whether the budget auth reserved for ``requested_model`` still fits ``fallback_model``: the fallback costs no
    more per token than the model the estimate was made for, and every access group ``held`` by the reservation
    grants the fallback, so settlement never charges a group that did not serve."""
    if user_api_key_dict.budget_reservation is None:
        return True
    if held is None:
        return False
    requested: Final = _per_token_prices(llm_router, requested_model)
    fallback: Final = _per_token_prices(llm_router, fallback_model)
    if requested is None or fallback is None or fallback[0] > requested[0] or fallback[1] > requested[1]:
        return False
    return held <= frozenset(access_groups)


def _fallback_pricing_admits(requested_model: str, fallback_model: str, llm_router: Router) -> bool:
    """A zero-cost ``requested_model`` waived the aggregate budget checks at auth, so only another zero-cost model may
    take its place, and an unpriced fallback is refused while ``block_requests_for_models_without_pricing`` is on."""
    from litellm.proxy.auth.auth_checks import (
        _unpriced_models_in_request,  # pyright: ignore[reportPrivateUsage]  # the pre-call walk shares the auth-time fallback contract
    )

    if is_model_cost_zero(model=requested_model, llm_router=llm_router) and not is_model_cost_zero(
        model=fallback_model, llm_router=llm_router
    ):
        return False
    return not (
        litellm.block_requests_for_models_without_pricing
        and _unpriced_models_in_request(model=fallback_model, llm_router=llm_router)
    )


async def release_pre_call_hold(
    proxy_logging_obj: ProxyLogging,
    request_data: Mapping[str, object],
    refusal: Exception,
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    """Give back the slot and tokens the rate limiter holds for a model the walk is leaving: the requested model a
    later hook rate limited after the limiter admitted it, or a fallback the proxy refused after admitting it. The
    walk's next attempt overwrites the request's stash, so a hold not released here stays charged until the window
    resets. The request has not failed, so only the limiters' releases run, not the failure logging and alerting of
    ``post_call_failure_hook``. The dynamic rate limiter admits through its own inner limiter, so its team-share
    reservation is released alongside the registered limiter's slot and tokens."""
    limiter: Final = proxy_logging_obj.get_proxy_hook("parallel_request_limiter")
    natives: Final = dict.fromkeys(
        callback for callback in litellm.callbacks if isinstance(callback, NativeDynamicRateLimiter)
    )
    for holder in (limiter, *natives):
        if not isinstance(holder, ParallelRequestLimiterHook | NativeDynamicRateLimiter):
            continue
        await holder.async_post_call_failure_hook(  # pyright: ignore[reportUnknownMemberType]  # the limiter hooks take the proxy's bare request dict
            request_data=dict(request_data), original_exception=refusal, user_api_key_dict=user_api_key_dict
        )


async def _fallback_grant(
    fallback_model: str,
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: Router | None,
    proxy_logging_obj: ProxyLogging,
    requested_model: str,
    listed_as: str | None = None,
) -> list[str] | None:
    """The model access groups a pre-call fallback to ``fallback_model`` charges, or None when the caller may not use
    it. The caller passes the group the fallback is served by, through every alias rewrite, and the name the fallback
    list gave it as ``listed_as``, so an alias never skips the budgets of the model that answers nor those set on the
    listed name: an agent-owned key never leaves the model it asked for, as at auth, then the key, team and project allowlists
    while ``enforce_fallback_model_access`` is on, the end user's allowlist, the pricing rules, every per-model budget layer, the budgets of the access groups that grant the model, and the budget auth reserved for
    ``requested_model``, the same checks a direct request passes at auth."""
    from litellm.proxy.auth.auth_checks import (
        _model_access_group_max_budget_check,  # pyright: ignore[reportPrivateUsage]  # the pre-call walk shares the auth-time fallback contract
        can_customer_access_model,
        get_end_user_object,
    )
    from litellm.proxy.auth.fallback_model_access import (
        dashboard_fallback_billing_allowed,
        is_model_authorized_for_token,
        router_fallback_access_check,
    )
    from litellm.proxy.auth.user_api_key_auth import (
        _is_within_every_model_budget,  # pyright: ignore[reportPrivateUsage]  # the pre-call walk shares the auth-time fallback contract
    )
    from litellm.proxy.proxy_server import model_max_budget_limiter, prisma_client, user_api_key_cache

    if llm_router is None:
        return []
    if user_api_key_dict.agent_id is not None:
        return None
    if router_fallback_access_check.is_enforced() and not await is_model_authorized_for_token(
        model=fallback_model, valid_token=user_api_key_dict, llm_router=llm_router
    ):
        return None
    if not _fallback_pricing_admits(requested_model, fallback_model, llm_router):
        return None
    try:
        if not await dashboard_fallback_billing_allowed(fallback_model, user_api_key_dict, llm_router):
            return None
        end_user: Final = (
            await get_end_user_object(
                end_user_id=user_api_key_dict.end_user_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
                parent_otel_span=user_api_key_dict.parent_otel_span,
                proxy_logging_obj=proxy_logging_obj,
            )
            if user_api_key_dict.end_user_id is not None and prisma_client is not None
            else None
        )
        if end_user is not None and end_user.models:
            can_customer_access_model(
                model=fallback_model, end_user_object=end_user, llm_router=llm_router, valid_token=user_api_key_dict
            )
        if not is_model_cost_zero(model=fallback_model, llm_router=llm_router):
            budget_names: Final = tuple(
                dict.fromkeys(
                    (listed_as or fallback_model, fallback_model, llm_router.registry().resolve(fallback_model))
                )
            )
            for budget_name in budget_names:
                if not await _is_within_every_model_budget(
                    valid_token=user_api_key_dict, model_max_budget_limiter=model_max_budget_limiter, model=budget_name
                ):
                    return None
        access_groups: Final = await _fallback_access_groups(
            fallback_model, user_api_key_dict, llm_router, proxy_logging_obj
        )
        held: Final = _reserved_access_groups(user_api_key_dict)
        await _model_access_group_max_budget_check(
            matched_model_access_groups=tuple(group for group in access_groups if group not in (held or ())),
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
        )
        if not _reservation_covers(user_api_key_dict, access_groups, held, requested_model, fallback_model, llm_router):
            return None
    except Exception as e:  # noqa: BLE001  # fail closed: a grant the walk cannot settle must not admit the fallback
        verbose_proxy_logger.warning(
            "Skipping fallback to model=%s: %s",
            fallback_model.replace("\r", "").replace("\n", ""),
            e,
        )
        return None
    return list(access_groups)


async def _team_member_within_fallback_model_budget(
    user_api_key_dict: UserAPIKeyAuth,
    model: str,
    llm_router: Router | None,
    proxy_config: ProxyConfig | None,
    proxy_logging_obj: ProxyLogging,
) -> bool:
    member_caps: Final = user_api_key_dict.team_member_model_max_budget
    user_id: Final = user_api_key_dict.user_id
    team_id: Final = user_api_key_dict.team_id
    if not isinstance(member_caps, Mapping) or not member_caps or user_id is None or team_id is None:
        return True
    from litellm.proxy.proxy_server import model_max_budget_limiter

    try:
        from litellm.proxy.proxy_server import prisma_client

        router_settings: Final = (
            _ROUTER_SETTINGS_ADAPTER.validate_python(
                await proxy_config.get_hierarchical_router_settings(  # pyright: ignore[reportUnknownMemberType]  # legacy bare-dict return
                    user_api_key_dict=user_api_key_dict,
                    prisma_client=prisma_client,
                    proxy_logging_obj=proxy_logging_obj,
                )
            )
            if proxy_config is not None and llm_router is not None
            else None
        )
        served_model: Final = pre_call_served_model(
            model,
            user_api_key_dict,
            router_settings.get("model_group_alias") if router_settings is not None else None,
        )
        if is_model_cost_zero(model=served_model, llm_router=llm_router):
            return True
        budget_models: Final = (
            tuple(dict.fromkeys((model, served_model, llm_router.registry().resolve(served_model))))
            if llm_router is not None
            else tuple(dict.fromkeys((model, served_model)))
        )
        for budget_model in budget_models:
            await model_max_budget_limiter.is_team_member_within_model_budget(
                user_id=user_id,
                team_id=team_id,
                team_member_model_max_budget=member_caps,
                model=budget_model,
            )
    except litellm.BudgetExceededError:
        return False
    except Exception as e:  # noqa: BLE001  # fail closed: a spend lookup failure must not bill the member
        verbose_proxy_logger.warning(
            "Skipping rate limit fallback to model=%s: member budget lookup failed: %s",
            sanitize_for_log(model),
            sanitize_for_log(e),
        )
        return False
    return True


def _content_text(fields: Mapping[str, object]) -> str:
    return str(fields.get("content", ""))


def _streamed_dict_text(proxy_logging_obj: ProxyLogging, fields: Mapping[str, object]) -> str:
    if proxy_logging_obj.is_a2a_streaming_response(fields):
        return extract_text_from_a2a_response(fields)
    return _content_text(fields)


def _hold_stream_failures(logging_obj: LiteLLMLoggingObj | None) -> None:
    if logging_obj is not None:
        logging_obj.hold_stream_failures()


@dataclass(slots=True)
class _DetachedStreamFailureHook:
    request_fields: Mapping[str, object]
    route_type: str | None
    user_api_key_dict: UserAPIKeyAuth
    proxy_logging_obj: ProxyLogging

    def refresh_request_fields(self, request_data: Mapping[str, object]) -> None:
        self.request_fields = without(request_data, "litellm_logging_obj")

    async def __call__(self, failed_logging_obj: LiteLLMLoggingObj, exc: Exception) -> None:
        if not failed_logging_obj.claim_stream_failure_report():
            return
        try:
            await self.proxy_logging_obj.post_call_failure_hook(
                user_api_key_dict=self.user_api_key_dict,
                original_exception=exc,
                request_data={**self.request_fields, "litellm_logging_obj": failed_logging_obj},
                dispatched_call_type=self.route_type,
            )
        except HTTPException:
            return


async def _release_held_stream_failure(
    logging_obj: LiteLLMLoggingObj | None, request_data: Mapping[str, object]
) -> None:
    """Report the detached-stream failure held while the client stream ran, if the stream did not
    report one itself."""
    if logging_obj is None:
        return
    hook: Final = logging_obj.on_detached_stream_failure
    if isinstance(hook, _DetachedStreamFailureHook):
        # Hand off the latest request fields before the upstream drain can report on its own.
        hook.refresh_request_fields(request_data)
    held: Final = logging_obj.release_held_stream_failure()
    if held is None:
        return
    await asyncio.shield(
        spawn_logging_task(
            asyncio.get_running_loop(),
            _report_held_stream_failure(logging_obj, held),
            task_name="stream failure report",
        )
    )


async def _report_held_stream_failure(logging_obj: LiteLLMLoggingObj, failure: Exception) -> None:
    try:
        await logging_obj.report_detached_stream_failure(failure)
    except Exception as hook_failure:  # noqa: BLE001  # a failing failure hook must not skip the stream cleanup
        verbose_proxy_logger.warning(
            "Stream failure hook raised: %s(%s)", type(hook_failure).__name__, sanitize_for_log(hook_failure)
        )


def _metadata_logged_on(logged_on: LiteLLMLoggingObj) -> Mapping[str, object]:
    logged_params: Final = object_mapping(logged_on.model_call_details.get("litellm_params")) or MappingProxyType({})
    return MappingProxyType(
        {key: logged_params[key] for key in ("metadata", "litellm_metadata") if key in logged_params}
    )


def _declares_content(chunk: BaseModel) -> bool:
    return "content" in type(chunk).model_fields or "content" in (chunk.model_extra or {})


def _stream_chunk_text(proxy_logging_obj: ProxyLogging, chunk: object) -> str:
    if isinstance(chunk, (ModelResponse, ModelResponseStream)):
        return litellm.get_response_string(response_obj=chunk)
    if isinstance(chunk, BaseModel) and not _declares_content(chunk):
        return ""
    if has_attributes(chunk, _DumpsStreamChunk, "model_dump"):
        try:
            dumped: Final = chunk.model_dump(mode="json", exclude_none=True)
            if is_str_keyed_dict(dumped):
                return _content_text(dumped)
        except Exception:
            pass
        return ""
    if is_str_keyed_dict(chunk):
        return _streamed_dict_text(proxy_logging_obj, chunk)
    return ""


class ProxyBaseLLMRequestProcessing:
    def __init__(self, data: dict, served_model: str | None = None, route_type: str | None = None):
        self.data = data
        self.served_model = served_model
        self.dashboard_fallback_model: str | None = None
        self._tags_before_guardrails: frozenset[str] | None = None
        self.route_type: str | None = route_type
        self.route_type_sent_to_provider: str | None = None

    @property
    def litellm_call_id(self) -> str | None:
        return request_litellm_call_id(self.data)

    @staticmethod
    def _merge_passthrough_streaming_headers(
        response_headers: httpx.Headers | Mapping[str, str] | None,
        custom_headers: Mapping[str, str],
    ) -> dict[str, str]:
        """
        Merge upstream passthrough headers with proxy/custom headers.

        Proxy/custom headers win on key collisions.
        """
        excluded_headers: Final = {
            "transfer-encoding",
            "content-encoding",
            "set-cookie",
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailer",
            "upgrade",
        }

        merged_headers: Final = {
            key: value for key, value in dict(response_headers or {}).items() if key.lower() not in excluded_headers
        }
        merged_headers.update(custom_headers)
        return merged_headers

    @staticmethod
    def get_custom_headers(
        *,
        user_api_key_dict: UserAPIKeyAuth,
        call_id: str | None = None,
        model_id: object = None,
        cache_key: str | None = None,
        api_base: str | None = None,
        version: str | None = None,
        model_region: str | None = None,
        response_cost: float | str | None = None,
        hidden_params: Mapping[str, object] | None = None,
        fastest_response_batch_completion: bool | None = None,
        request_data: Mapping[str, object] | None = None,
        timeout: float | httpx.Timeout | None = None,
        litellm_logging_obj: LiteLLMLoggingObj | None = None,
        read_timing_from_logging_obj: bool = True,
        **kwargs: object,
    ) -> dict[str, str]:
        exclude_values: Final = {"", None, "None"}
        hidden_params = hidden_params or {}
        resolved_call_id: Final = (
            call_id or hidden_params.get("litellm_call_id") or (request_data or {}).get("litellm_call_id")
        )
        timing_values: Final = _timing_values(
            hidden_params=hidden_params,
            logging_obj=litellm_logging_obj,
            use_logging_obj=read_timing_from_logging_obj,
        )

        # Calculate updated spend for header (include current response_cost)
        effective_response_cost: Final = _response_cost_with_agentic_subcalls(response_cost, litellm_logging_obj)
        current_spend: Final = user_api_key_dict.spend or 0.0
        updated_spend = current_spend
        if effective_response_cost is not None:
            try:
                # Convert response_cost to float if it's a string
                cost_value: Final = (
                    float(effective_response_cost)
                    if isinstance(effective_response_cost, str)
                    else effective_response_cost
                )
                if cost_value > 0:
                    updated_spend = current_spend + cost_value
            except (ValueError, TypeError):
                # If conversion fails, use original spend
                pass

        model_name: Final = ProxyBaseLLMRequestProcessing._get_deployment_model_name(litellm_logging_obj)
        classifier_cost: Final = _classifier_cost_from_request_data(request_data)
        raw_recovered: Final[object] = (
            attribute_or_none(litellm_logging_obj, "recovered_provider_errors")
            or (
                litellm_logging_obj.model_call_details.get("recovered_provider_errors")
                if isinstance(attribute_or_none(litellm_logging_obj, "model_call_details"), Mapping)
                else None
            )
            if litellm_logging_obj is not None
            else None
        )
        recovered_provider_error_count: Final = (
            len(raw_recovered)
            if isinstance(raw_recovered, Sized) and not isinstance(raw_recovered, (str, bytes, Mapping))
            else 0
        )

        headers: Final = {
            "x-litellm-call-id": resolved_call_id,
            "x-litellm-model-id": model_id,
            "x-litellm-model-name": model_name,
            "x-litellm-cache-key": cache_key,
            "x-litellm-model-api-base": (
                api_base.split("?")[0] if api_base else None
            ),  # don't include query params, risk of leaking sensitive info
            "x-litellm-version": version,
            "x-litellm-model-region": model_region,
            **cost_headers(response_cost, litellm_logging_obj),
            "x-litellm-classifier-cost": (str(classifier_cost) if classifier_cost is not None else None),
            "x-litellm-recovered-provider-errors": (
                str(recovered_provider_error_count) if recovered_provider_error_count > 0 else None
            ),
            "x-litellm-key-tpm-limit": str(user_api_key_dict.tpm_limit),
            "x-litellm-key-rpm-limit": str(user_api_key_dict.rpm_limit),
            "x-litellm-key-max-budget": str(user_api_key_dict.max_budget),
            "x-litellm-key-spend": str(updated_spend),
            **customer_budget_headers(getattr(user_api_key_dict, "customer_hierarchy", None), _general_settings()),
            "x-litellm-response-duration-ms": str(timing_values.get("_response_ms")),
            "x-litellm-overhead-duration-ms": str(timing_values.get("litellm_overhead_time_ms")),
            "x-litellm-callback-duration-ms": str(hidden_params.get("callback_duration_ms", None)),
            **(
                {
                    "x-litellm-timing-pre-processing-ms": str(hidden_params.get("timing_pre_processing_ms", None)),
                    "x-litellm-timing-llm-api-ms": str(hidden_params.get("timing_llm_api_ms", None)),
                    "x-litellm-timing-post-processing-ms": str(hidden_params.get("timing_post_processing_ms", None)),
                    "x-litellm-timing-message-copy-ms": str(hidden_params.get("timing_message_copy_ms", None)),
                }
                if LITELLM_DETAILED_TIMING
                else {}
            ),
            "x-litellm-fastest_response_batch_completion": (
                str(fastest_response_batch_completion) if fastest_response_batch_completion is not None else None
            ),
            "x-litellm-timeout": str(timeout) if timeout is not None else None,
            **{k: str(v) for k, v in kwargs.items()},
        }
        if request_data:
            cache_policy: Final = semantic_cache_policy(request_data)
            if cache_policy is not None:
                headers[SEMANTIC_CACHE_SCOPE_HEADER] = cache_policy.scope
            remaining_tokens_header: Final = get_remaining_tokens_and_requests_from_request_data(dict(request_data))
            headers.update(remaining_tokens_header)

            quota_fallback: Final = rate_limit_fallback_from_request_data(request_data)
            if quota_fallback is not None:
                headers.update(rate_limit_fallback_headers(quota_fallback, headers.get(ATTEMPTED_FALLBACKS_HEADER)))

            logging_caching_headers: Final = get_logging_caching_headers(dict(request_data))
            if logging_caching_headers:
                headers.update(logging_caching_headers)

        try:
            present: Final = {key: str(value) for key, value in headers.items() if value not in exclude_values}
        except Exception as e:
            verbose_proxy_logger.error("Error setting custom headers: %s", e)
            return {}
        return {
            key.lower(): sendable
            for key, value in present.items()
            if (sendable := _sendable_header_value(value)) is not None
        }

    async def common_processing_pre_call_logic(
        self,
        request: Request,
        general_settings: dict,
        user_api_key_dict: UserAPIKeyAuth,
        proxy_logging_obj: ProxyLogging,
        proxy_config: ProxyConfig,
        route_type: Literal[
            "acompletion",
            "aembedding",
            "aresponses",
            "_arealtime",
            "_aresponses_websocket",
            "acreate_realtime_client_secret",
            "arealtime_calls",
            "aget_responses",
            "adelete_responses",
            "acancel_responses",
            "acompact_responses",
            "acreate_batch",
            "aretrieve_batch",
            "alist_batches",
            "acancel_batch",
            "afile_content",
            "afile_retrieve",
            "afile_delete",
            "afile_list",
            "atext_completion",
            "acreate_fine_tuning_job",
            "acancel_fine_tuning_job",
            "alist_fine_tuning_jobs",
            "aretrieve_fine_tuning_job",
            "alist_input_items",
            "aimage_edit",
            "agenerate_content",
            "agenerate_content_stream",
            "allm_passthrough_route",
            "avector_store_search",
            "avector_store_create",
            "avector_store_retrieve",
            "avector_store_list",
            "avector_store_update",
            "avector_store_delete",
            "avector_store_file_create",
            "avector_store_file_list",
            "avector_store_file_retrieve",
            "avector_store_file_content",
            "avector_store_file_update",
            "avector_store_file_delete",
            "aocr",
            "asearch",
            "adecisions",
            "asystemone",
            "aextraction",
            "avideo_generation",
            "avideo_list",
            "avideo_status",
            "avideo_content",
            "avideo_remix",
            "avideo_create_character",
            "avideo_get_character",
            "avideo_edit",
            "avideo_extension",
            "acreate_container",
            "alist_containers",
            "aingest",
            "aretrieve_container",
            "adelete_container",
            "aupload_container_file",
            "alist_container_files",
            "aretrieve_container_file",
            "adelete_container_file",
            "aretrieve_container_file_content",
            "acreate_skill",
            "alist_skills",
            "aget_skill",
            "adelete_skill",
            "anthropic_messages",
            "acreate_interaction",
            "aget_interaction",
            "adelete_interaction",
            "acancel_interaction",
            "acreate_agent",
            "alist_agents",
            "aget_agent",
            "adelete_agent",
            "alist_agent_versions",
            "asend_message",
            "call_mcp_tool",
            "acreate_eval",
            "alist_evals",
            "aget_eval",
            "aupdate_eval",
            "adelete_eval",
            "acancel_eval",
            "acreate_run",
            "alist_runs",
            "aget_run",
            "acancel_run",
            "adelete_run",
            "apply_guardrail",
        ],
        version: str | None = None,
        user_model: str | None = None,
        user_temperature: float | None = None,
        user_request_timeout: float | None = None,
        user_max_tokens: int | None = None,
        user_api_base: str | None = None,
        model: str | None = None,
        llm_router: Router | None = None,
        rate_limited_model: str | None = None,
        skip_guardrails: bool = False,
        logging_auth: UserAPIKeyAuth | None = None,
        guardrails_only: bool = False,
    ) -> tuple[dict, LiteLLMLoggingObj]:
        start_time: Final = datetime.now()  # start before calling guardrail hooks
        self.route_type = route_type

        raw_request_fields: Final = _REQUEST_FIELDS.validate_python(self.data)
        requested_model: Final = raw_request_fields.get("model")
        if requested_model is not None and not isinstance(requested_model, str):
            raise ProxyException(
                message="'model' must be a string.",
                type=ProxyErrorTypes.bad_request_error,
                param="model",
                code=status.HTTP_400_BAD_REQUEST,
            )
        if route_type != "call_mcp_tool":
            await refuse_s3_media_the_key_may_not_read(
                raw_request_fields,
                user_api_key_dict,
                _REQUEST_FIELDS.validate_python(general_settings),
                proxy_logging_obj.get_proxy_hook("managed_files"),
            )
        self.data = await add_litellm_data_to_request(
            data=self.data,
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_config=proxy_config,
            route_type=route_type,
        )
        request_fields: Final = _REQUEST_FIELDS.validate_python(self.data)
        customer_auth: Final = customer_request_auth(request_fields)
        metadata_variable_name: Final = get_metadata_variable_name(request, request_fields)
        if logging_auth is not None:
            request_metadata: Final = request_fields.get(metadata_variable_name)
            if isinstance(request_metadata, dict):
                self.data[metadata_variable_name] = {
                    **TypeAdapter(dict[str, object]).validate_python(request_metadata),
                    **LiteLLMProxyRequestSetup.get_sanitized_user_information_from_key(logging_auth),
                }
        if not general_settings.get("expose_fallback_errors_to_caller"):
            self.data.pop("include_fallback_errors", None)
        if route_type in {"aresponses", "_aresponses_websocket"}:
            await _authorize_response_file_search_vector_stores(
                data=self.data,
                user_api_key_dict=user_api_key_dict,
            )
        # Calculate request queue time after add_litellm_data_to_request
        # which sets arrival_time in proxy_server_request. Ends at start_time
        # (not a freshly captured time.time() here) so this window is exactly
        # [arrival_time, start_time], with zero overlap with the
        # litellm_request_total_latency_metric window of [start_time, end_time] --
        # otherwise the few lines of add_litellm_data_to_request's own work would
        # be double-counted across both metrics.
        proxy_server_request: Final = self.data.get("proxy_server_request", {})
        arrival_time: Final = proxy_server_request.get("arrival_time")
        queue_time_seconds = None
        if arrival_time is not None:
            queue_time_seconds = start_time.timestamp() - arrival_time

        # Store queue time in metadata after add_litellm_data_to_request to ensure it's preserved
        if queue_time_seconds is not None:
            if metadata_variable_name not in self.data:
                self.data[metadata_variable_name] = {}
            if not isinstance(self.data[metadata_variable_name], dict):
                self.data[metadata_variable_name] = {}
            self.data[metadata_variable_name]["queue_time_seconds"] = queue_time_seconds

        if isinstance(model, str):
            reject_url_valued_destination("model", model)

        self.data["model"] = resolve_inference_model(
            self.data.get("model"),
            general_settings,
            user_model,
            model,
            kind="image_edit" if route_type == "aimage_edit" else "completion",
        )

        # override with user settings, these are params passed via cli
        if user_temperature:
            self.data["temperature"] = user_temperature
        if user_request_timeout:
            self.data["request_timeout"] = user_request_timeout
        if user_max_tokens:
            self.data["max_tokens"] = user_max_tokens
        if user_api_base:
            self.data["api_base"] = user_api_base

        ### MODEL ALIAS MAPPING ###
        # check if model name in model alias map
        # get the actual model name
        prepared_model: Final = self.data["model"]
        if isinstance(prepared_model, str):
            self.data["model"] = global_then_key_alias_target(prepared_model, user_api_key_dict)

        if llm_router is not None and proxy_config is not None:
            self.data.update(
                await hierarchical_router_settings_updates(
                    requested_model=self.data.get("model"),
                    user_api_key_dict=user_api_key_dict,
                    llm_router=llm_router,
                    proxy_config=proxy_config,
                    proxy_logging_obj=proxy_logging_obj,
                    apply_model_group_alias=True,
                )
            )

        aliased_model: Final = self.data.get("model")
        if llm_router is not None and route_type in ROUTER_SCHEDULED_ROUTE_TYPES and isinstance(aliased_model, str):
            self.data.update(
                llm_router.health().priority_header_fields(
                    model=aliased_model, kwargs=self.data, header=request.headers.get(SCHEDULER_PRIORITY_HEADER)
                )
            )

        litellm_call_id: Final = resolve_litellm_call_id(request.headers.get("x-litellm-call-id"))
        self.data["litellm_call_id"] = litellm_call_id
        bind_telemetry_call_id(litellm_call_id)
        DDSpanTagger.tag_call_id(litellm_call_id)
        DDSpanTagger.tag_request(
            user_api_key_dict=user_api_key_dict,
            requested_model=aliased_model,
        )

        ### AUTO STREAM USAGE TRACKING ###
        self.data.update(
            stream_usage_tracking_updates(
                data=self.data,
                general_settings=general_settings,
                route_type=route_type,
                supports_stream_options=lambda: model_deployments_support_stream_options(
                    model=self.data.get("model"),
                    llm_router=llm_router,
                    team_id=user_api_key_dict.team_id,
                ),
            )
        )
        ### CALL HOOKS ### - modify/reject incoming data before calling the model

        ## LOGGING OBJECT ## - initialize logging object for logging success/failure events for call
        ## IMPORTANT Note: - initialize this before running pre-call checks. Ensures we log rejected requests to langfuse.
        logging_obj, self.data = litellm.utils.function_setup(
            original_function=route_type,
            rules_obj=litellm.utils.Rules(),
            start_time=start_time,
            **self.data,
        )

        self.data["litellm_logging_obj"] = logging_obj
        raise_if_body_param_mistyped(route_type, _REQUEST_FIELDS.validate_python(self.data))

        # Merge model-level guardrails before pre_call_hook so DB/UI-configured
        # guardrails actually execute on pre_call. Without this, guardrails set
        # via litellm_params.guardrails are only honored on post_call paths
        # (#29652, partial fix in #23774 covered non-streaming post_call only).
        # trust_client_model_info=False on pre_call: route_request hasn't run
        # and add_litellm_data_to_request preserves client-supplied
        # model_info when allow_client_pricing_override is set, so a caller
        # could otherwise spoof an unguarded model_info.id while requesting
        # a guarded alias and bypass guardrails (veria-ai HIGH on #29654).
        merged_for_requested: Final = (
            self.data
            if rate_limited_model is None
            else check_and_merge_model_level_guardrails(
                data=self.data, llm_router=llm_router, trust_client_model_info=False, model_alias=rate_limited_model
            )
        )
        self.data = check_and_merge_model_level_guardrails(
            data=merged_for_requested,
            llm_router=llm_router,
            trust_client_model_info=False,
        )

        # An auto router with its own compression policy is authoritative for this
        # request: suppress every other compression guardrail and arm whichever one
        # the policy names for the model call, before those guardrails get a chance
        # to run below.
        await _arm_auto_router_compression(data=self.data, llm_router=llm_router)

        _ = bind_v2_request_scope(self.data, user_api_key_dict, request.headers)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
        if self._tags_before_guardrails is None:
            self._tags_before_guardrails = frozenset(get_tags_from_request_body(request_body=self.data))
        prefetch_model = self.data.get("model")
        if llm_router is not None and isinstance(prefetch_model, str):
            RoutingContext(llm_router).arm_read_prefetch(prefetch_model, self.data)
        messages_before_hooks: Final = _messages_beside_responses_input(
            cast("Mapping[str, object]", self.data),  # cast-ok: the request body is an untyped JSON dict
            route_type,
        )
        self.data = await proxy_logging_obj.pre_call_hook(
            user_api_key_dict=user_api_key_dict,
            data=self.data,
            call_type=route_type,
            guardrails_only=guardrails_only,
            skip_guardrails=skip_guardrails,
        )
        await _enforce_guardrail_added_tag_budgets(
            data=self.data,
            tags_before_guardrails=self._tags_before_guardrails,
            route=get_request_route(request=request),
            llm_router=llm_router,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            http_method=RouteChecks.get_request_method(request),
        )
        if route_type == "aget_responses":
            attach_post_call_pipelines_to_retrieval(
                data=self.data,
                user_api_key_dict=user_api_key_dict,
                llm_router=llm_router,
            )

        # Refresh AFTER pre_call_hook: guardrails (e.g. Presidio PII masking) may
        # have mutated `self.data` in place, and the audit-trail snapshot taken in
        # add_litellm_data_to_request predates that mutation.
        refresh_proxy_server_request_body_snapshot(self.data, guardrails_applied=True)

        logged_input: Final = _logged_input_after_hooks(self.data, route_type, messages_before_hooks)
        if logged_input:
            logging_obj.update_messages(logged_input)

        if (
            self.served_model is not None
            and llm_router is not None
            and isinstance(aliased_model, str)
            and self.data.get("model") == aliased_model
        ):
            self.data["model"] = llm_router.registry().resolve(
                aliased_model, kind="served", served_model=self.served_model
            )

        check_customer_request_model_access(
            _REQUEST_FIELDS.validate_python(self.data),  # pyright: ignore[reportUnknownMemberType]  # validate the legacy request carrier at this boundary
            customer_auth,
            llm_router,
        )

        return self.data, logging_obj

    async def _pre_call_with_fallbacks(
        self,
        request: Request,
        general_settings: dict[str, object],
        proxy_logging_obj: ProxyLogging,
        user_api_key_dict: UserAPIKeyAuth,
        version: str | None,
        proxy_config: ProxyConfig,
        user_model: str | None,
        user_temperature: float | None,
        user_request_timeout: float | None,
        user_max_tokens: int | None,
        user_api_base: str | None,
        model: str | None,
        route_type: str,
        llm_router: Router | None,
    ) -> tuple[dict, LiteLLMLoggingObj]:
        from litellm.proxy.common_utils.proxy_rate_limit_error import (
            PER_MODEL_RATE_LIMIT_DESCRIPTOR_KEYS,
            ProxyRateLimitError,
            RateLimitFallback,
            arm_saturation_fallback_walk,
            disarm_saturation_fallback_walk,
            drop_client_saturation_opt_in,
            fallback_on_saturation_enabled,
            is_saturation_fallback,
            mark_saturation_fallbacks_exhausted,
            per_model_rate_limits_disable_fallbacks,
            with_rate_limit_fallback,
        )

        general_settings_view: Final = cast(  # cast-ok: this method keeps its legacy bare-dict settings parameter
            Mapping[str, object], general_settings
        )

        def is_hard_per_model_limit(exc: ProxyRateLimitError) -> bool:
            return (
                exc.descriptor_key in PER_MODEL_RATE_LIMIT_DESCRIPTOR_KEYS
                and per_model_rate_limits_disable_fallbacks(general_settings_view)
            )

        router_settings: Final = (
            await self._hierarchical_router_settings(user_api_key_dict, proxy_config, proxy_logging_obj)
            if llm_router is not None
            else None
        )
        configured_fallbacks: Final = (
            self._configured_fallbacks(llm_router=llm_router, router_settings=router_settings)
            if llm_router is not None
            else None
        )
        scrubbed: Final[dict] = self.data  # mutable-ok: caller-defined request-payload shape
        payload: Final = cast(MutableMapping[str, object], scrubbed)  # cast-ok: untyped caller payload
        drop_client_saturation_opt_in(payload)
        walk: Final = arm_saturation_fallback_walk()
        self.data = scrubbed
        pristine: Final = (
            independent_snapshot(scrubbed)
            if configured_fallbacks or fallback_on_saturation_enabled(router_settings)
            else None
        )

        try:
            return await self.common_processing_pre_call_logic(
                request=request,
                general_settings=general_settings,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=user_api_key_dict,
                version=version,
                proxy_config=proxy_config,
                user_model=user_model,
                user_temperature=user_temperature,
                user_request_timeout=user_request_timeout,
                user_max_tokens=user_max_tokens,
                user_api_base=user_api_base,
                model=model,
                route_type=route_type,
                llm_router=llm_router,
            )
        except ProxyRateLimitError as original_exc:
            rate_limited_data: Final = self.data
            original_model: Final = rate_limited_data.get("model")
            # The limiter raises this one while the requested model still has room, so a walk that admits nothing
            # ends on that model instead of a 429.
            at_saturation: Final = is_saturation_fallback(original_exc)
            if pristine is None or not isinstance(original_model, str) or is_hard_per_model_limit(original_exc):
                raise
            fallback_models: Final = (
                self._resolve_fallback_models(model=original_model, fallbacks=configured_fallbacks)
                if configured_fallbacks and not rate_limited_data.get("disable_fallbacks")
                else None
            )
            if not fallback_models and not at_saturation:
                raise

            verbose_proxy_logger.info(
                "Local rate limit hit for model=%s, attempting fallbacks: %s",
                original_model,
                fallback_models,
            )
            group_alias: Final = router_settings.get("model_group_alias") if router_settings is not None else None
            await release_pre_call_hold(
                proxy_logging_obj, _REQUEST_FIELDS.validate_python(rate_limited_data), original_exc, user_api_key_dict
            )
            attempt_numbers: Final[Iterator[int]] = itertools.count(1)
            requested_groups: Final = user_api_key_dict.matched_model_access_groups
            try:
                pristine_fields: Final = _REQUEST_FIELDS.validate_python(pristine)
                caller_request: Final = _REQUEST_FIELDS.validate_python(rate_limited_data)
                for fallback_target in fallback_models or ():
                    if (
                        target := _local_rate_limit_fallback_target(
                            fallback_target,
                            request=request,
                            request_data=pristine_fields,
                            general_settings=general_settings_view,
                            llm_router=llm_router,
                            original_model=original_model,
                            user_api_key_dict=user_api_key_dict,
                            group_alias=group_alias,
                        )
                    ) is None:
                        continue
                    fallback_model, served_model, fallback_data, entry = target
                    if (
                        grant := await _fallback_grant(
                            served_model,
                            user_api_key_dict,
                            llm_router,
                            proxy_logging_obj,
                            original_model,
                            listed_as=fallback_model,
                        )
                    ) is None:
                        continue
                    if not await _team_member_within_fallback_model_budget(
                        user_api_key_dict=user_api_key_dict,
                        model=fallback_model,
                        llm_router=llm_router,
                        proxy_config=proxy_config,
                        proxy_logging_obj=proxy_logging_obj,
                    ):
                        continue
                    self.data = independent_snapshot({**fallback_data, "model": fallback_model})
                    self.dashboard_fallback_model = fallback_model
                    try:
                        if endpoint_unsupported_by_model(
                            route_type,
                            {**fallback_data, "model": served_model},
                            llm_router,
                            user_api_key_dict.team_id,
                        ):
                            continue
                        attempt = next(attempt_numbers)
                        user_api_key_dict.matched_model_access_groups = grant  # rebind-ok: bill the fallback's groups
                        admitted: tuple[
                            Mapping[str, object], LiteLLMLoggingObj
                        ] = await self.common_processing_pre_call_logic(
                            request=request,
                            general_settings=general_settings,
                            proxy_logging_obj=proxy_logging_obj,
                            user_api_key_dict=user_api_key_dict,
                            version=version,
                            proxy_config=proxy_config,
                            user_model=user_model,
                            user_temperature=user_temperature,
                            user_request_timeout=user_request_timeout,
                            user_max_tokens=user_max_tokens,
                            user_api_base=user_api_base,
                            model=fallback_model,
                            route_type=route_type,
                            llm_router=llm_router,
                            rate_limited_model=original_model,
                        )
                    except Exception as fallback_exc:  # noqa: BLE001  # the helper decides which refusals end the walk
                        user_api_key_dict.matched_model_access_groups = requested_groups  # rebind-ok: undo the fallback
                        if _fallback_refusal_ends_the_walk(fallback_exc, at_saturation, general_settings_view):
                            raise
                        await release_pre_call_hold(
                            proxy_logging_obj,
                            self.data,  # pyright: ignore[reportUnknownMemberType]  # caller-defined request-payload shape
                            fallback_exc,
                            user_api_key_dict,
                        )
                        continue
                    else:
                        admitted_data, admitted_logging_obj = admitted
                        stamped: dict = dict(  # mutable-ok: caller-defined request-payload shape
                            with_rate_limit_fallback(
                                with_fallback_entry_holdings(
                                    _REQUEST_FIELDS.validate_python(admitted_data), entry, caller_request
                                ),
                                get_metadata_variable_name(request, admitted_data),
                                RateLimitFallback(
                                    original_model_group=original_model,
                                    descriptor_key=original_exc.descriptor_key or "unknown",
                                    attempts=attempt,
                                ),
                            )
                        )
                        self.data = stamped  # pyright: ignore[reportGeneralTypeIssues]  # cyclic payload inference
                        return stamped, admitted_logging_obj
                if not at_saturation:
                    self.data = rate_limited_data
                    raise original_exc
                verbose_proxy_logger.info(
                    "No fallback of model=%s is below the saturation threshold, serving the request on it",
                    original_model.replace("\r", "").replace("\n", ""),
                )
                mark_saturation_fallbacks_exhausted()
                self.data = independent_snapshot(dict(pristine_fields))
                return await self.common_processing_pre_call_logic(
                    request=request,
                    general_settings=general_settings,
                    proxy_logging_obj=proxy_logging_obj,
                    user_api_key_dict=user_api_key_dict,
                    version=version,
                    proxy_config=proxy_config,
                    user_model=user_model,
                    user_temperature=user_temperature,
                    user_request_timeout=user_request_timeout,
                    user_max_tokens=user_max_tokens,
                    user_api_base=user_api_base,
                    model=model,  # the requested name as the first attempt saw it, so its aliases apply once, not again
                    route_type=route_type,  # pyright: ignore[reportArgumentType]  # the proxy hands its route literal over as str, as the two calls above take it
                    llm_router=llm_router,
                )
            except BaseException:
                user_api_key_dict.matched_model_access_groups = requested_groups  # rebind-ok: undo the fallback
                self.data = rate_limited_data
                raise
        finally:
            disarm_saturation_fallback_walk(walk)

    @staticmethod
    async def _hierarchical_router_settings(
        user_api_key_dict: UserAPIKeyAuth, proxy_config: ProxyConfig, proxy_logging_obj: ProxyLogging
    ) -> Mapping[str, object] | None:
        """The key's ``router_settings``, else its team's, read through the same cached lookup the request body
        gets them from, so the pre-call fallback walk and the router agree on Key > Team > Global."""
        from litellm.proxy.proxy_server import prisma_client

        return _ROUTER_SETTINGS_ADAPTER.validate_python(
            await proxy_config.get_hierarchical_router_settings(
                user_api_key_dict=user_api_key_dict,
                prisma_client=prisma_client,
                proxy_logging_obj=proxy_logging_obj,
            )
        )

    @staticmethod
    def _configured_fallbacks(llm_router: Router, router_settings: Mapping[str, object] | None) -> list[object] | None:
        settings_fallbacks: Final = router_settings.get("fallbacks") if router_settings is not None else None
        fallbacks: Final[object] = (
            settings_fallbacks if settings_fallbacks is not None else llm_router.settings().fallbacks
        )
        try:
            configured: Final = _FALLBACK_LIST.validate_python(fallbacks)
        except ValidationError:
            return None
        return configured or None

    @staticmethod
    def _resolve_fallback_models(model: str, fallbacks: list) -> Sequence[object] | None:
        from litellm.router_api import fallback_chain

        fallback_model_group, generic_fallback_idx = fallback_chain(fallbacks, model)
        if fallback_model_group is not None:
            return fallback_model_group
        return fallbacks[generic_fallback_idx]["*"] if generic_fallback_idx is not None else None

    @staticmethod
    def _get_model_id_from_response(hidden_params: Mapping[str, object], data: Mapping[str, object]) -> str:
        """Extract model_id from hidden_params with fallback to litellm_metadata."""
        model_id = hidden_params.get("model_id", None) or ""
        if not model_id:
            litellm_metadata: Final = data.get("litellm_metadata")
            model_info: Final = litellm_metadata.get("model_info") if isinstance(litellm_metadata, Mapping) else None
            model_id = (model_info.get("id") or "") if isinstance(model_info, Mapping) else ""
        return str(model_id) if model_id else ""

    def _stream_response_headers(
        self,
        *,
        served_image: bool,
        hidden_params: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        logging_obj: LiteLLMLoggingObj,
        version: str | None,
        callback_headers: Mapping[str, str],
    ) -> Mapping[str, str]:
        """The streaming response headers describing `hidden_params`' deployment."""
        return MappingProxyType(
            {
                **ProxyBaseLLMRequestProcessing.get_custom_headers(
                    user_api_key_dict=user_api_key_dict,
                    call_id=logging_obj.litellm_call_id,
                    model_id=self._get_model_id_from_response(hidden_params, self.data),
                    cache_key=hidden_params.get("cache_key") or "",
                    api_base=hidden_params.get("api_base") or "",
                    version=version,
                    response_cost=stream_response_cost_header_value(served_image, hidden_params, logging_obj),
                    model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
                    fastest_response_batch_completion=hidden_params.get("fastest_response_batch_completion"),
                    request_data=self.data,
                    hidden_params=hidden_params,
                    litellm_logging_obj=logging_obj,
                    **(hidden_params.get("additional_headers") or MappingProxyType({})),
                ),
                **callback_headers,
            }
        )

    @staticmethod
    def _get_deployment_model_name(
        litellm_logging_obj: LiteLLMLoggingObj | None,
    ) -> str | None:
        """Extract the underlying deployment model string (e.g. ``azure/gpt-4o``).

        The router rewrites the response ``model`` field to the model-group alias
        the client requested, so neither the response body nor the existing
        headers expose the concrete deployment model. The router records it under
        ``litellm_params`` metadata as ``deployment``, so read it back from there.
        """
        litellm_params: Final = getattr(litellm_logging_obj, "litellm_params", None)
        if not isinstance(litellm_params, dict):
            return None
        for key in ("litellm_metadata", "metadata"):
            metadata = litellm_params.get(key, {}) or {}
            deployment = metadata.get("deployment")
            if isinstance(deployment, str) and deployment:
                return deployment if len(deployment) <= MAX_MODEL_NAME_HEADER_LENGTH else None
        return None

    @staticmethod
    def _response_cost_from_logging_obj(
        *,
        response: object,
        logging_obj: LiteLLMLoggingObj,
    ) -> float | str:
        """
        Recover the response cost when the response never recorded one in its
        ``_hidden_params``: Anthropic /v1/messages returns a TypedDict that cannot
        hold the attribute at all, and Google :generateContent carries
        ``_hidden_params`` but no synchronously-populated ``response_cost``. In both
        cases the cost is read back from the logging object instead, recomputing from
        the same calculator only when it has not been stored yet. A response served
        from the cache costs 0, which the calculator cannot tell from a fresh call, and any
        other zero or unknown cost comes back empty so no cost header is sent.
        """
        if _is_cache_hit(logging_obj):
            return 0.0
        stored_cost: Final = logging_obj.model_call_details.get("response_cost")
        if isinstance(stored_cost, (int, float)):
            return float(stored_cost) or ""
        recomputed_cost: Final = logging_obj.response_cost_calculator(result=response)
        return recomputed_cost or "" if isinstance(recomputed_cost, (int, float)) else ""

    def _debug_log_request_payload(self) -> None:
        """Log request payload at DEBUG level, truncating if too large."""
        if not verbose_proxy_logger.isEnabledFor(logging.DEBUG):
            return
        _payload_str: Final = json.dumps(self.data, default=str)
        if len(_payload_str) > MAX_PAYLOAD_SIZE_FOR_DEBUG_LOG:
            verbose_proxy_logger.debug(
                "Request received by LiteLLM: payload too large to log (%d bytes, limit %d). Keys: %s",
                len(_payload_str),
                MAX_PAYLOAD_SIZE_FOR_DEBUG_LOG,
                (list(self.data.keys()) if isinstance(self.data, dict) else type(self.data).__name__),
            )
        else:
            verbose_proxy_logger.debug(
                "Request received by LiteLLM:\n%s",
                _payload_str,
            )

    async def base_process_llm_request(
        self,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        route_type: ProxyRouteType,
        proxy_logging_obj: ProxyLogging,
        general_settings: dict[str, object],
        proxy_config: ProxyConfig,
        select_data_generator: Callable[..., object] | None = None,
        llm_router: Router | None = None,
        model: str | None = None,
        user_model: str | None = None,
        user_temperature: float | None = None,
        user_request_timeout: float | None = None,
        user_max_tokens: int | None = None,
        user_api_base: str | None = None,
        version: str | None = None,
        is_streaming_request: bool | None = False,
        contents: list[object] | None = None,
        skip_pre_call_logic: bool = False,
        read_stream_on_after_disconnect: bool = True,
        sse_framing: SseFraming = OPENAI_SSE_FRAMING,
        on_passthrough_block: Callable[[ModifyResponseException], Awaitable[Response]] | None = None,
    ) -> object:
        """Run the request, sending SSE keepalives while the upstream is still silent.

        Everything below this point, the upstream call included, happens before the
        proxy can write a byte, so a slow time-to-first-token leaves the response
        idle. See ``open_sse_before_first_byte``; unwrapped unless an operator sets
        ``litellm_settings.sse_keepalive_ping_interval_seconds``.
        """
        self.route_type = route_type
        answers_as_anthropic: Final = route_type == "anthropic_messages"

        async def _audit_late_failure(exc: Exception) -> HTTPException | None:
            # Once a keepalive is on the wire this can no longer raise, so the
            # caller's `except` never runs its own post_call_failure_hook.
            return await proxy_logging_obj.post_call_failure_hook(
                user_api_key_dict=user_api_key_dict,
                original_exception=with_answered_status(exc) if answers_as_anthropic else exc,
                request_data=self.data,
                dispatched_call_type=self.route_type,
            )

        return await open_sse_before_first_byte(
            self._within_total_timeout(
                request=request,
                route_type=route_type,
                is_streaming_request=is_streaming_request,
                processing=self._process_llm_request(
                    request=request,
                    fastapi_response=fastapi_response,
                    user_api_key_dict=user_api_key_dict,
                    route_type=route_type,
                    proxy_logging_obj=proxy_logging_obj,
                    general_settings=general_settings,
                    proxy_config=proxy_config,
                    select_data_generator=select_data_generator,
                    llm_router=llm_router,
                    model=model,
                    user_model=user_model,
                    user_temperature=user_temperature,
                    user_request_timeout=user_request_timeout,
                    user_max_tokens=user_max_tokens,
                    user_api_base=user_api_base,
                    version=version,
                    is_streaming_request=is_streaming_request,
                    contents=contents,
                    skip_pre_call_logic=skip_pre_call_logic,
                    read_stream_on_after_disconnect=read_stream_on_after_disconnect,
                    first_chunk_framing=sse_framing.first_chunk,
                ),
            ),
            ping_interval_seconds=ttft_keepalive_interval(self.data, llm_router),
            on_late_failure=_audit_late_failure,
            late_framing=ANTHROPIC_LATE_SSE_FRAMING if answers_as_anthropic else sse_framing.late,
            on_passthrough_block=on_passthrough_block,
        )

    def total_timeout_for(
        self, request: Request, route_type: ProxyRouteType, is_streaming_request: bool | None
    ) -> TotalTimeout | None:
        """The request's ``total_timeout`` when it bounds this request: a body one on a request it cannot
        bound is refused, a header one is ignored."""
        body: Final = _REQUEST_FIELDS.validate_python(self.data)  # pyright: ignore[reportUnknownMemberType]  # self.data is the untyped request dict
        header: Final = request.headers.get(TOTAL_TIMEOUT_HEADER)
        self.data.pop(TOTAL_TIMEOUT_FIELD, None)  # pyright: ignore[reportUnknownMemberType]  # self.data is the untyped request dict
        bounded: Final = (
            route_type in _TOTAL_TIMEOUT_ROUTE_TYPES
            and is_streaming_request is not True
            and bounded_by_total_timeout(body)
        )
        if header is not None and not bounded:
            verbose_proxy_logger.debug("%s ignored for this %s request", TOTAL_TIMEOUT_HEADER, route_type)
            return None
        parsed: Final = total_timeout_from_request(header, body)
        if parsed is None:
            return None
        if isinstance(parsed, InvalidTotalTimeout):
            raise _total_timeout_refused(parsed.message)
        if not bounded:
            raise _total_timeout_refused(
                f"{TOTAL_TIMEOUT_FIELD} applies only to non-streaming, non-background "
                "/v1/chat/completions, /v1/messages and /v1/responses requests"
            )
        return parsed

    async def _within_total_timeout(
        self,
        request: Request,
        route_type: ProxyRouteType,
        is_streaming_request: bool | None,
        processing: Coroutine[object, object, _ProcessedT],
    ) -> _ProcessedT:
        try:
            total_timeout: Final = self.total_timeout_for(request, route_type, is_streaming_request)
        except ProxyException:
            processing.close()
            raise
        if total_timeout is None:
            return await processing
        try:
            async with total_deadline(total_timeout.seconds, from_body=total_timeout.from_body):
                return await processing
        except TotalTimeoutExpired as expired:
            raise ProxyException(message=str(expired), type="timeout", param=TOTAL_TIMEOUT_FIELD, code=408) from expired
        except TotalTimeoutNotApplicable as refused:
            raise _total_timeout_refused(str(refused)) from refused

    async def _process_llm_request(
        self,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        route_type: ProxyRouteType,
        proxy_logging_obj: ProxyLogging,
        general_settings: dict[str, object],
        proxy_config: ProxyConfig,
        select_data_generator: Callable[..., object] | None = None,
        llm_router: Router | None = None,
        model: str | None = None,
        user_model: str | None = None,
        user_temperature: float | None = None,
        user_request_timeout: float | None = None,
        user_max_tokens: int | None = None,
        user_api_base: str | None = None,
        version: str | None = None,
        is_streaming_request: bool | None = False,
        contents: list[object] | None = None,  # Add contents parameter
        skip_pre_call_logic: bool = False,
        read_stream_on_after_disconnect: bool = True,
        first_chunk_framing: FirstChunkSseFraming = OPENAI_FIRST_CHUNK_FRAMING,
    ) -> object:
        """
        Common request processing logic for both chat completions and responses API endpoints
        """
        body_model_missing: Final = object()
        body_model: Final = self.data.get("model", body_model_missing)
        requested_model_from_client: Final[str | None] = get_client_requested_model(request) or (
            body_model if isinstance(body_model, str) else None
        )
        path_model_for_response: Final = (
            model if route_type == "acompletion" and body_model is body_model_missing else None
        )
        self._debug_log_request_payload()

        if skip_pre_call_logic:
            logging_obj = (
                cast(  # cast-ok: pre-call processing stores Logging; preserve the existing duck-typed boundary
                    LiteLLMLoggingObj | None, _REQUEST_FIELDS.validate_python(self.data).get("litellm_logging_obj")
                )
            )
            if logging_obj is None:
                raise ValueError(
                    "skip_pre_call_logic=True requires litellm_logging_obj to be set in data. "
                    "Ensure common_processing_pre_call_logic was called before using this parameter."
                )
            self.route_type = route_type
        else:
            self.data, logging_obj = await self._pre_call_with_fallbacks(
                request=request,
                general_settings=general_settings,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=user_api_key_dict,
                version=version,
                proxy_config=proxy_config,
                user_model=user_model,
                user_temperature=user_temperature,
                user_request_timeout=user_request_timeout,
                user_max_tokens=user_max_tokens,
                user_api_base=user_api_base,
                model=model,
                route_type=route_type,
                llm_router=llm_router,
            )
            phase_event("litellm.request.pre_call_completed")

        await _check_dashboard_request_billing(self, user_api_key_dict, llm_router)

        _post_call_guardrails_active: Final = self._has_post_call_guardrails()

        streams: Final = self._is_streaming_request(data=self.data, is_streaming_request=is_streaming_request)
        if not streams:
            logging_obj.defer_async_logging = True

        call_beside: Final = CallBeside()
        tasks: Final = []
        # Start the moderation check (during_call_hook) as early as possible
        # This gives it a head start to mask/validate input while the proxy handles routing
        tasks.append(
            call_beside.start_during(
                proxy_logging_obj.during_call_hook(
                    data=self.data,
                    user_api_key_dict=user_api_key_dict,
                    call_type=route_type,
                )
            )
        )

        # Pass contents if provided
        if contents:
            self.data["contents"] = contents

        cancels_on_disconnect: Final = cancel_on_disconnect_enabled(general_settings.get("cancel_on_disconnect"))
        try:
            ### ROUTE THE REQUEST ###
            # Do not change this - it should be a constant time fetch - ALWAYS
            stamp: Final = getattr(request.state, "litellm_messages_key_hash_stamp", None)
            self.route_type_sent_to_provider = route_type
            with messages_key_hash_stamp(stamp if isinstance(stamp, MessagesKeyHashStamp) else None):
                llm_call: Final = await route_request(
                    data=self.data,
                    route_type=route_type,
                    llm_router=llm_router,
                    user_model=user_model,
                    user_api_key_dict=user_api_key_dict,
                )
                llm_call_task: Final = call_beside.watch(
                    asyncio.create_task(with_proxy_compaction_executor(llm_call, request))
                )
            try:
                tasks.append(llm_call_task)
                llm_responses: Final = asyncio.gather(*tasks)
                try:
                    try:
                        # The router reads a chat, image, or generateContent stream's first chunk before
                        # create_response watches for a disconnect (#51393).
                        if (
                            streams and route_type in ("acompletion", "aimage_edit", "agenerate_content_stream")
                        ) or cancels_on_disconnect:
                            responses = await await_llm_call_cancelling_on_disconnect(request, llm_responses)
                        else:
                            responses = await llm_responses
                    except BaseException as error:
                        try:
                            if isinstance(error, asyncio.CancelledError) and _total_timeout_expired():
                                await _cost_a_call_answered_past_its_total_timeout(llm_call_task, logging_obj)
                        finally:
                            _close_completed_llm_stream_in_background(llm_call_task)
                        raise
                finally:
                    del llm_responses
            finally:
                del llm_call_task
        finally:
            await _cancel_pending_gather_tasks(tasks)
            call_beside.record_latency_added()
            del tasks

        response = responses[1]
        reads_on: Final = read_stream_on_after_disconnect and not cancels_on_disconnect
        if reads_on and isinstance(responses[1], OutlivesItsConsumer):
            responses[1].outlive_consumer_until_settled()

        _exception_raised = False
        try:
            hidden_params = get_hidden_params_dict(response)
            model_id: Final = self._get_model_id_from_response(hidden_params, self.data)

            cache_key, api_base, response_cost = (
                hidden_params.get("cache_key", None) or "",
                hidden_params.get("api_base", None) or "",
                _response_cost_header_value(hidden_params),
            )
            fastest_response_batch_completion, additional_headers = (
                hidden_params.get("fastest_response_batch_completion", None),
                hidden_params.get("additional_headers", {}) or {},
            )

            # Post Call Processing
            if llm_router is not None:
                self.data["deployment"] = llm_router.registry().deployment(model_id)
            asyncio.create_task(
                proxy_logging_obj.update_request_status(
                    litellm_call_id=self.data.get("litellm_call_id", ""),
                    status="success",
                )
            )
            if streams or self._is_streaming_response(response):  # use generate_responses to stream responses
                if self._is_streaming_response(response):  # pyright: ignore[reportUnknownArgumentType]  # response is the untyped router result
                    stamp_server_span_metadata(
                        self.data  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
                    )
                selected_data_generator: AsyncGenerator[str, None] | None = None
                # Call response headers hook for streaming success
                stream_callback_headers: Final = await proxy_logging_obj.post_call_response_headers_hook(
                    data=self.data,
                    user_api_key_dict=user_api_key_dict,
                    response=response,
                    request_headers=dict(request.headers),
                )
                served_image: Final = isinstance(response, ImageResponse)
                custom_headers: Final = self._stream_response_headers(
                    served_image=served_image,
                    hidden_params=hidden_params,
                    user_api_key_dict=user_api_key_dict,
                    logging_obj=logging_obj,
                    version=version,
                    callback_headers=stream_callback_headers or MappingProxyType({}),
                )

                async def refresh_stream_headers() -> Mapping[str, str]:
                    """`custom_headers` rebuilt for whichever deployment served the stream."""
                    from litellm.router_rust.invoke.streaming import FallbackAwareAnthropicMessagesStream

                    if isinstance(response, FallbackAwareAnthropicMessagesStream):
                        response.follow_source_attribution()
                    return self._stream_response_headers(
                        served_image=served_image,
                        hidden_params=(
                            get_hidden_params_dict(response)
                            if getattr(response, "fallback_headers_adopted", False)
                            else hidden_params
                        ),
                        user_api_key_dict=user_api_key_dict,
                        logging_obj=logging_obj,
                        version=version,
                        callback_headers=stream_callback_headers or MappingProxyType({}),
                    )

                # Preserve the original client-requested model (pre-alias mapping) for downstream
                # streaming generators. Pre-call processing can rewrite `self.data["model"]` for
                # aliasing/routing, but the OpenAI-compatible response `model` field should reflect
                # what the client sent.
                if requested_model_from_client:
                    self.data["_litellm_client_requested_model"] = requested_model_from_client

                if _post_call_guardrails_active:
                    self._arm_deferred_stream_dispatch(
                        response=response,
                        route_type=route_type,
                        user_api_key_dict=user_api_key_dict,
                        logging_obj=logging_obj,
                    )

                if route_type == "allm_passthrough_route":
                    upstream_response_headers: Final = _response_headers_of(response)
                    streaming_headers: Final = (
                        ProxyBaseLLMRequestProcessing._merge_passthrough_streaming_headers(
                            response_headers=upstream_response_headers,
                            custom_headers=custom_headers,
                        )
                        if upstream_response_headers is not None
                        else custom_headers
                    )

                    # Check if response is an async generator
                    if self._is_streaming_response(response):
                        if asyncio.iscoroutine(response):
                            generator = await response
                        else:
                            generator = response

                        post_call_guarded: Final = self._has_post_call_guardrails_for_passthrough()
                        relayed_guardrails: Final = (
                            self._passthrough_stream_guardrails(
                                self.data  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
                            )
                            if post_call_guarded and self._passthrough_stream_is_relayable()
                            else None
                        )
                        if relayed_guardrails is not None:
                            return await self._relay_guarded_passthrough_event_stream(
                                request=request,
                                request_data=self.data,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
                                generator=generator,  # pyright: ignore[reportUnknownArgumentType]  # raw upstream byte stream
                                guardrails=relayed_guardrails,
                                proxy_logging_obj=proxy_logging_obj,
                                user_api_key_dict=user_api_key_dict,
                                headers=streaming_headers,  # pyright: ignore[reportUnknownArgumentType]  # merged upstream headers
                            )
                        if post_call_guarded and self._passthrough_endpoint_has_stream_guardrail_handler():
                            body_bytes: Final = b"".join([chunk async for chunk in generator])
                            modified_bytes: Final = await self._handle_event_stream_allm_passthrough_route(
                                body_bytes=body_bytes,
                                proxy_logging_obj=proxy_logging_obj,
                                user_api_key_dict=user_api_key_dict,
                            )
                            response_headers: Final = {
                                k: v for k, v in custom_headers.items() if k.lower() != "content-length"
                            }
                            return Response(
                                content=modified_bytes,
                                status_code=status.HTTP_200_OK,
                                media_type=self._passthrough_event_stream_media_type(),
                                headers=response_headers,
                            )

                        # For passthrough routes, stream directly without error parsing
                        # since we're dealing with raw binary data (e.g., AWS event streams)
                        return _UpstreamClosingStreamingResponse(
                            content=generator,  # pyright: ignore[reportArgumentType]  # generator-configured StreamingResponse
                            status_code=getattr(response, "status_code", status.HTTP_200_OK),
                            media_type=self._passthrough_event_stream_media_type(),
                            headers=streaming_headers,
                        )
                    else:
                        _early = await self._handle_non_streaming_allm_passthrough_route(
                            response=response,
                            proxy_logging_obj=proxy_logging_obj,
                            user_api_key_dict=user_api_key_dict,
                            custom_headers=custom_headers,
                            request_headers=dict(request.headers),
                            logging_obj=logging_obj,
                        )
                        if _early is not None:
                            return _early
                        return StreamingResponse(
                            content=response.aiter_bytes(),
                            status_code=response.status_code,
                            headers=streaming_headers,
                        )
                elif route_type == "anthropic_messages":
                    # Check if response is actually a streaming response (async generator)
                    # Non-streaming responses (dict) should be returned directly
                    # This handles cases like websearch_interception agentic loop
                    # which returns a non-streaming dict even for streaming requests
                    if self._is_streaming_response(response):
                        self._arm_detached_stream_failure_hook(
                            logging_obj=logging_obj,
                            user_api_key_dict=user_api_key_dict,
                            proxy_logging_obj=proxy_logging_obj,
                        )
                        selected_data_generator = ProxyBaseLLMRequestProcessing.async_sse_data_generator(
                            response=response,
                            user_api_key_dict=user_api_key_dict,
                            request_data=self.data,
                            proxy_logging_obj=proxy_logging_obj,
                            request=request,
                            restamp_model=(
                                None
                                if should_return_raw_model_name(self.data, general_settings)
                                else requested_model_from_client
                            ),
                            keepalive_ping_interval_seconds=litellm.anthropic_sse_ping_interval_seconds,
                        )
                    # Non-streaming response - fall through to normal response handling
                elif select_data_generator:
                    produced_generator: Final[AsyncGenerator[str, None]] = select_data_generator(
                        response=response,
                        user_api_key_dict=user_api_key_dict,
                        request_data=self.data,
                        request=request,
                    )
                    selected_data_generator = (
                        ProxyBaseLLMRequestProcessing._wrap_responses_stream_for_container_ownership(
                            original_stream_response=response,
                            wrapped_generator=produced_generator,
                            user_api_key_dict=user_api_key_dict,
                        )
                        if route_type in ("aresponses", "aget_responses")
                        else produced_generator
                    )
                if selected_data_generator is not None:
                    return await create_response(
                        generator=selected_data_generator,
                        media_type="text/event-stream",
                        headers=custom_headers,
                        request=request,
                        refresh_headers=refresh_stream_headers,
                        general_settings=general_settings,
                        framing=first_chunk_framing,
                    )

            ### CALL HOOKS ### - modify outgoing data
            # If we reach here with a streaming closure still set, it means
            # no early-return route consumed the CSW (hypothetical fallthrough).
            # Clear the closure so guardrails run inline as before — this
            # preserves blocking behavior and avoids double invocation.
            if getattr(logging_obj, "_on_deferred_stream_complete", None):
                logging_obj._on_deferred_stream_complete = None

            if route_type == "allm_passthrough_route":
                _non_streaming_custom_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
                    user_api_key_dict=user_api_key_dict,
                    call_id=logging_obj.litellm_call_id,
                    model_id=model_id,
                    cache_key=cache_key,
                    api_base=api_base,
                    version=version,
                    response_cost=response_cost,
                    model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
                    fastest_response_batch_completion=fastest_response_batch_completion,
                    request_data=self.data,
                    hidden_params=hidden_params,
                    litellm_logging_obj=logging_obj,
                    **additional_headers,
                )
                _early = await self._handle_non_streaming_allm_passthrough_route(
                    response=response,
                    proxy_logging_obj=proxy_logging_obj,
                    user_api_key_dict=user_api_key_dict,
                    custom_headers=_non_streaming_custom_headers,
                    request_headers=dict(request.headers),
                    logging_obj=logging_obj,
                )
                if _early is not None:
                    return _early

            prepare_response_cost(logging_obj, response, datetime.now(timezone.utc))
            response = await proxy_logging_obj.post_call_success_hook(
                data=self.data,
                user_api_key_dict=user_api_key_dict,
                response=response,
            )
            record_served_output_texts(logging_obj.model_call_details, served_output_texts(response))
            request_metadata_bucket: Final[object] = get_or_create_metadata_bucket(self.data)[1]  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # self.data is an untyped dict
            await finalize_proxy_response_cost(
                logging_obj,
                response,
                guardrail_information_cost(
                    _guardrail_entries_for_headers(
                        _REQUEST_FIELDS.validate_python(request_metadata_bucket), logging_obj
                    )
                ),
            )
        except (Exception, asyncio.CancelledError) as exc:
            _exception_raised = True
            if logging_obj.prepared_cost is not None:
                with anyio.CancelScope(shield=True):
                    failure_data: Final = cast("dict[str, object]", self.data)  # cast-ok: untyped request body
                    await finalize_proxy_response_cost(
                        logging_obj,
                        response,
                        _failed_finalization_guardrail_cost(
                            failure_data,
                            get_or_create_metadata_bucket(failure_data)[1],
                            logging_obj,
                            general_settings,
                        ),
                    )
                    if isinstance(exc, asyncio.CancelledError) and not _total_timeout_expired():
                        await proxy_logging_obj.post_call_failure_hook(
                            user_api_key_dict=user_api_key_dict,
                            original_exception=HTTPException(status_code=499, detail=_CLIENT_DISCONNECT_DETAIL),
                            request_data=self.data,
                            dispatched_call_type=self.route_type,
                        )
            raise
        finally:
            ProxyBaseLLMRequestProcessing._flush_deferred_async_logging(
                logging_obj=logging_obj,
                exception_raised=_exception_raised,
            )

            # Streaming cleanup: if an exception occurred AND the deferred
            # streaming closure is still set, no streaming route will
            # consume the CSW — the closure is orphaned.  Clear it and
            # fire logging directly to avoid silent loss.
            #
            # On normal streaming returns the closure must stay: CSW calls
            # it at stream end.  _exception_raised is function-scoped and
            # immune to outer exception context, avoiding false positives.
            if _exception_raised:
                _deferred_fn: Final = getattr(logging_obj, "_on_deferred_stream_complete", None)
                if _deferred_fn is not None:
                    logging_obj._on_deferred_stream_complete = None
                    try:
                        asyncio.create_task(
                            logging_obj.dispatch_success_handlers(
                                response,
                                cache_hit=None,
                                start_time=None,
                                end_time=None,
                                prefer_async_handlers=True,
                            )
                        )
                    except Exception as e:
                        verbose_proxy_logger.exception("Error in orphaned streaming async logging: %s", e)

        hidden_params = get_hidden_params_dict(response)  # get any updated response headers
        additional_headers = hidden_params.get("additional_headers", {}) or {}

        recover_response_cost: Final = not response_cost and hidden_params.get("response_cost") is None
        computed_cost_for_headers: Final = (
            self._response_cost_from_logging_obj(response=response, logging_obj=logging_obj)
            if recover_response_cost and logging_obj.finalized_cost is None
            else response_cost
        )
        llm_cost_for_headers: Final = (
            0.0
            if is_unbilled_non_inference_call_from_params(logging_obj.call_type, logging_obj.litellm_params, response)
            else computed_cost_for_headers
        )
        guardrail_cost_for_headers: Final = guardrail_information_cost(
            _guardrail_entries_for_headers(request_metadata_bucket, logging_obj)  # pyright: ignore[reportUnknownArgumentType]  # bucket comes from the untyped request dict
        )
        response_cost_for_headers: Final = (
            (llm_cost_for_headers if isinstance(llm_cost_for_headers, (int, float)) else 0.0)
            + guardrail_cost_for_headers
            if guardrail_cost_for_headers > 0
            else llm_cost_for_headers
        )

        # Always return the client-requested model name (not provider-prefixed internal identifiers)
        # for OpenAI-compatible responses.
        response_model: Final = requested_model_from_client or path_model_for_response
        if response_model:
            response = _override_openai_response_model(  # rebind-ok: a frozen response comes back as a copy
                response_obj=response,
                requested_model=response_model,
                log_context=f"litellm_call_id={logging_obj.litellm_call_id}",
                return_raw_model_name=should_return_raw_model_name(self.data, general_settings),
                litellm_model_prefix=(
                    _litellm_model_prefix(response, logging_obj)
                    if general_settings.get("return_raw_model_name") is True
                    else None
                ),
                routed_model=_routed_model(self.data),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
            )

        fastapi_response.headers.update(_bridged_provider_headers(response, logging_obj))
        fastapi_response.headers.update(
            ProxyBaseLLMRequestProcessing.get_custom_headers(
                user_api_key_dict=user_api_key_dict,
                call_id=logging_obj.litellm_call_id,
                model_id=model_id,
                cache_key=_anthropic_messages_cache_key_header(cache_key, logging_obj),
                api_base=api_base,
                version=version,
                response_cost=logging_obj.finalized_cost.amount
                if logging_obj.finalized_cost is not None
                else response_cost_for_headers,
                model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
                fastest_response_batch_completion=fastest_response_batch_completion,
                request_data=self.data,
                hidden_params=hidden_params,
                litellm_logging_obj=logging_obj,
                **additional_headers,
            )
        )

        if isinstance(response, dict):
            response.pop("_hidden_params", None)

        if include_guardrail_response_requested(self.data):
            response = attach_guardrail_information(  # rebind-ok: response tail rebinds the copied response
                response=response, request_data=self.data
            )

        # Call response headers hook for non-streaming success
        callback_headers = await proxy_logging_obj.post_call_response_headers_hook(
            data=self.data,
            user_api_key_dict=user_api_key_dict,
            response=response,
            request_headers=dict(request.headers),
        )
        if callback_headers:
            fastapi_response.headers.update(callback_headers)

        if route_type == "aget_interaction":
            response = _with_completed_interaction_cost(  # rebind-ok: the client receives a priced copy
                response, computed_cost_for_headers, logging_obj
            )
        await check_response_size_is_safe(response=response)

        if route_type in {"aresponses", "aget_responses"}:
            await ProxyBaseLLMRequestProcessing._record_container_owners_from_responses_if_needed(
                response=response,
                user_api_key_dict=user_api_key_dict,
            )

        return await unified_guardrail.restored_reply(
            response,
            self.data,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # untyped request dict
            user_api_key_dict,
        )

    @staticmethod
    async def _record_container_owners_from_responses_if_needed(
        response: object,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> None:
        """Register code-interpreter containers so follow-up file APIs pass ownership checks."""
        from litellm.proxy.container_endpoints.ownership import (
            record_container_owners_from_responses_response,
        )

        if response is None:
            return

        try:
            await record_container_owners_from_responses_response(
                response=response,
                user_api_key_dict=user_api_key_dict,
            )
        except Exception as e:
            verbose_proxy_logger.exception(
                "Container ownership recording failed after responses call: %s",
                e,
            )

    @staticmethod
    def extract_completed_responses_response(stream_response: object) -> object:
        """Pull the assembled ``ResponsesAPIResponse`` off a streaming iterator.

        ``ResponsesAPIStreamingIterator`` stores the terminal stream event
        (``response.completed`` / ``response.incomplete`` / ``response.failed``)
        in ``completed_response``; the actual response body hangs off
        that event's ``.response`` attribute. Some iterators store the
        ``ResponsesAPIResponse`` directly. Handle both shapes so the
        container-ownership recording path can walk ``.output`` either way.
        """
        completed: Final = attribute_of(stream_response, "completed_response")
        if completed is None:
            return None
        response_obj: Final = attribute_of(completed, "response")
        if response_obj is not None:
            return response_obj
        return completed

    @staticmethod
    async def _wrap_responses_stream_for_container_ownership(
        original_stream_response: object,
        wrapped_generator: AsyncIterator[_ChunkT],
        user_api_key_dict: UserAPIKeyAuth,
    ) -> AsyncGenerator[_ChunkT, None]:
        """Forward SSE chunks and record container ownership before the terminal chunk goes out.

        Streaming ``/v1/responses`` short-circuits out of
        ``base_process_llm_request`` before the non-streaming ownership
        tail runs. The OpenAI SDK can close the connection right after the terminal
        event and starlette cancels the body task on disconnect, so a write that
        waits for the generator to finish never lands. The iterator sets
        ``completed_response`` before it hands over its terminal chunk, so
        the ``LiteLLM_ManagedObjectTable`` row is written the moment it
        appears, ahead of the chunk carrying ``response.completed``.
        """
        async for chunk in wrapped_generator:
            completed_obj = ProxyBaseLLMRequestProcessing.extract_completed_responses_response(original_stream_response)
            if completed_obj is None:
                yield chunk
                continue
            await ProxyBaseLLMRequestProcessing._record_container_owners_from_responses_if_needed(
                response=completed_obj,
                user_api_key_dict=user_api_key_dict,
            )
            yield chunk
            async for remaining_chunk in wrapped_generator:
                yield remaining_chunk
            return
        late_completed_obj: Final = ProxyBaseLLMRequestProcessing.extract_completed_responses_response(
            original_stream_response
        )
        if late_completed_obj is not None:
            await ProxyBaseLLMRequestProcessing._record_container_owners_from_responses_if_needed(
                response=late_completed_obj,
                user_api_key_dict=user_api_key_dict,
            )
            return
        verbose_proxy_logger.warning(
            "Container ownership recording skipped on streaming "
            "/v1/responses: no completed_response on stream "
            "iterator %s. If this stream created any tool "
            "container (e.g. code_interpreter), follow-up "
            "/v1/containers/<id>/files calls will 403 for "
            "non-admin keys.",
            type(original_stream_response).__name__,
        )

    async def base_passthrough_process_llm_request(
        self,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        proxy_logging_obj: ProxyLogging,
        general_settings: dict,
        proxy_config: ProxyConfig,
        select_data_generator: Callable,
        llm_router: Router | None = None,
        model: str | None = None,
        user_model: str | None = None,
        user_temperature: float | None = None,
        user_request_timeout: float | None = None,
        user_max_tokens: int | None = None,
        user_api_base: str | None = None,
        version: str | None = None,
    ):
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
            HttpPassThroughEndpointHelpers,
        )

        result: Final = await self.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="allm_passthrough_route",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=model,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )

        # Check if result is actually a streaming response by inspecting its type
        if isinstance(result, StreamingResponse):
            return result

        # base_process_llm_request may return a FastAPI Response directly after
        # post-call guardrails buffer and rewrite JSON (e.g. Bedrock Converse passthrough).
        if isinstance(result, Response):
            return result

        upstream: Final = _UPSTREAM_RESPONSE.validate_python(result)
        content: Final = await upstream.aread()
        return Response(
            content=content,
            status_code=upstream.status_code,
            headers=HttpPassThroughEndpointHelpers.get_response_headers(
                headers=upstream.headers,
                custom_headers=dict(fastapi_response.headers),
            ),
        )

    def _request_fields(self) -> Mapping[str, object]:
        return self.data

    def _arm_detached_stream_failure_hook(
        self,
        logging_obj: LiteLLMLoggingObj,
        user_api_key_dict: "UserAPIKeyAuth",
        proxy_logging_obj: ProxyLogging,
    ) -> None:
        """Let a stream that fails after the client left still reach ``post_call_failure_hook``.

        Once the client generator is gone, the upstream drain reports provider
        errors so failed spend is still written and budget reservations are released.
        """
        # The hook lives on the logging object and must not hold it in return (#51277).
        logging_obj.on_detached_stream_failure = _DetachedStreamFailureHook(
            request_fields=without(self._request_fields(), "litellm_logging_obj"),
            route_type=self.route_type,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
        )

    def _is_streaming_response(self, response: object) -> bool:
        """
        Check if the response object is actually a streaming response by inspecting its type.

        This uses standard Python inspection to detect streaming/async iterator objects
        rather than relying on specific wrapper classes.
        """
        import inspect
        from collections.abc import AsyncGenerator, AsyncIterator

        # Check if it's an async generator (most reliable)
        if inspect.isasyncgen(response):
            return True

        # Check if it implements the async iterator protocol
        if isinstance(response, (AsyncIterator, AsyncGenerator)):
            return True

        return False

    def _is_streaming_request(self, data: Mapping[str, object], is_streaming_request: bool | None = False) -> bool:
        """
        Check if the request is a streaming request.

        1. is_streaming_request is a dynamic param passed in
        2. if "stream" in data and data["stream"] is True
        """
        if is_streaming_request is True:
            return True
        if "stream" in data and data["stream"] is True:
            return True
        return False

    @staticmethod
    def _has_post_call_guardrails() -> bool:
        """
        True when a guardrail explicitly registers post_call. event_hook=None
        matches all hooks in should_run_guardrail but must not defer async logging
        on non-streaming /chat/completions (no post_call_success_hook flush path).
        """
        for cb in litellm.callbacks:
            if not isinstance(cb, CustomGuardrail):
                continue
            if cb.event_hook is None:
                continue
            if cb._event_hook_is_event_type(GuardrailEventHooks.post_call):
                return True
        return False

    def _has_post_call_guardrails_for_passthrough(self) -> bool:
        """
        True when a post_call guardrail will actually run for THIS request.

        Mirrors the gate in ProxyLogging.post_call_success_hook
        (should_run_guardrail against the request's merged guardrails) so that a
        guardrail registered globally but not configured for this key/team does
        not force the passthrough stream to be buffered into a single
        non-streaming response. An event_hook=None guardrail still counts here
        because should_run_guardrail treats it as matching every hook.
        """
        from litellm.proxy.proxy_server import llm_router
        from litellm.proxy.utils import check_and_merge_model_level_guardrails

        guardrail_data: Final = check_and_merge_model_level_guardrails(data=self.data, llm_router=llm_router)
        for cb in litellm.callbacks:
            if not isinstance(cb, CustomGuardrail):
                continue
            if cb.should_run_guardrail(
                data=guardrail_data,
                event_type=GuardrailEventHooks.post_call,
            ):
                return True
        return False

    def _passthrough_endpoint_has_stream_guardrail_handler(self) -> bool:
        """
        True when the resolved passthrough provider AND endpoint have an
        event-stream guardrail handler that can rewrite buffered frames. Only such
        endpoints may have their stream buffered for post-call guardrails; every
        other endpoint must keep streaming so the response is not silently turned
        into a non-streaming body when no content modification would occur (e.g.
        Bedrock invoke-with-response-stream of a model other than Claude).
        """
        from litellm.llms.pass_through.guardrail_translation.handler import (
            LlmPassthroughRouteHandler,
        )

        return LlmPassthroughRouteHandler.supports_event_stream_de_anonymization(
            self.data.get("custom_llm_provider"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
            self.data.get("endpoint"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
            getattr(self.data.get("litellm_logging_obj"), "model", None),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
            self.data.get("data"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
        )

    def _passthrough_stream_is_relayable(self) -> bool:
        """True when the passthrough provider's guardrail translation scans this endpoint's stream as it relays."""
        from litellm.llms.pass_through.guardrail_translation.handler import (
            LlmPassthroughRouteHandler,
        )

        return LlmPassthroughRouteHandler.supports_event_stream_relay(
            self.data.get("custom_llm_provider"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
            self.data.get("endpoint"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
            getattr(self.data.get("litellm_logging_obj"), "model", None),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
            self.data.get("data"),  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # self.data is the untyped request dict
        )

    @staticmethod
    def _passthrough_stream_guardrails(
        request_data: dict[str, object],  # mutable-ok: model-level guardrails merge into a copy of it
    ) -> tuple[tuple[CustomGuardrail, bool], ...] | None:
        """
        The post_call guardrails to run on a passthrough event stream relayed frame by frame, each with whether it
        holds the stream until moderated by default, or None when the stream must be buffered whole instead.

        A guardrail relays when ``post_call_success_hook`` would scan it through ``apply_guardrail``. One that runs
        its own ``async_post_call_success_hook``, masks responses with ``mask_response_content``, releases a held
        stream as each scan passes, runs with ``run_in_parallel`` after the sequential guardrails, or is a step of a
        post_call policy pipeline still needs the whole response, so its stream stays buffered.
        """
        from litellm.proxy.proxy_server import llm_router
        from litellm.proxy.utils import pipeline_managed_guardrail_names

        if pipeline_managed_guardrail_names(request_data, "post_call"):
            return None
        guardrail_data: Final = check_and_merge_model_level_guardrails(  # pyright: ignore[reportUnknownVariableType]  # returns the untyped request dict
            data=request_data, llm_router=llm_router
        )
        relayed: Final[list[tuple[CustomGuardrail, bool]]] = []  # mutable-ok: built once per request
        for cb in litellm.callbacks:
            if not isinstance(cb, CustomGuardrail):
                continue
            if (
                cb.should_run_guardrail(  # pyright: ignore[reportUnknownMemberType]  # takes the untyped request dict
                    data=guardrail_data, event_type=GuardrailEventHooks.post_call
                )
                is not True
            ):
                continue
            holds_until_moderated = subclass_overrides_hook(type(cb), "async_post_call_streaming_iterator_hook")
            if (
                not routes_through_apply_guardrail(cb)
                or cb.mask_response_content
                or cb.run_in_parallel
                or ProxyBaseLLMRequestProcessing._releases_held_stream_on_scan(cb, holds_until_moderated)
            ):
                return None
            relayed.append((cb, holds_until_moderated))
        return tuple(relayed)

    @staticmethod
    def _releases_held_stream_on_scan(guardrail: CustomGuardrail, holds_until_moderated: bool) -> bool:
        """
        Whether the unified guardrail holds this guardrail's stream and releases each window once its scan passes
        (``streaming_buffer_release_on_scan``). Those windows go out as received, without the scan's masks.
        """
        from litellm.proxy.utils import unified_guardrail

        def flag(name: str, default: bool) -> bool:
            return bool(unified_guardrail.resolve_streaming_flag(guardrail, name, default))

        return (
            flag("streaming_buffer_until_moderated", holds_until_moderated)
            and flag("streaming_buffer_release_on_scan", False)
            and not flag("streaming_end_of_stream_only", False)
        )

    async def _relay_guarded_passthrough_event_stream(
        self,
        request: Request | None,
        request_data: dict[str, object],  # mutable-ok: the request dict the hooks mutate
        generator: AsyncIterator[bytes],
        guardrails: Sequence[tuple[CustomGuardrail, bool]],
        proxy_logging_obj: ProxyLogging,
        user_api_key_dict: UserAPIKeyAuth,
        headers: Mapping[str, str],
    ) -> StreamingResponse | JSONResponse:
        """
        Relay a passthrough event stream as it arrives while post_call guardrails scan it, the way /v1/messages
        streams are guarded. A failure before the first frame raises, so the caller gets an HTTP error as on the
        buffered path; after it, the failure ends the stream with the provider's in-stream exception frame. A
        client that leaves before the first frame stops the upstream read and gets the 499 chat completions returns.
        """
        from litellm.llms.pass_through.guardrail_translation.handler import (
            LlmPassthroughRouteHandler,
        )

        provider: Final = request_data.get("custom_llm_provider")
        items: Final = LlmPassthroughRouteHandler.event_stream_items(provider, request_data.get("endpoint"), generator)
        if items is None:
            raise TypeError(f"provider {provider!r} has no event-stream framer")
        guarded: Final = proxy_logging_obj.async_post_call_event_stream_iterator_hook(
            response=items,
            user_api_key_dict=user_api_key_dict,
            request_data=request_data,
            guardrails=guardrails,
        )

        async def relay() -> AsyncGenerator[bytes, None]:
            delivered = False  # rebind-ok: set once the first frame reached the caller
            try:
                async for item in guarded:
                    frame = LlmPassthroughRouteHandler.encode_event_stream_item(provider, item)
                    if frame:
                        yield frame
                        delivered = True
            except Exception as e:
                if not delivered:
                    raise
                verbose_proxy_logger.exception("allm_passthrough_route: guarded event stream failed mid-stream: %s", e)
                # The failure hook rewrites the request's logging object, so the stream's spend is logged first.
                await _close_upstream_and_log_its_spend(generator)
                transformed: Final = await proxy_logging_obj.post_call_failure_hook(  # pyright: ignore[reportUnknownMemberType]  # takes the untyped request dict
                    user_api_key_dict=user_api_key_dict,
                    original_exception=e,
                    request_data=request_data,
                )
                failure: Final = transformed if transformed is not None else e
                message: Final = (
                    serialize_http_exception_detail(failure.detail)[0]
                    if isinstance(failure, HTTPException)
                    else redact_internal_details_from_client_message(getattr(failure, "message", str(failure)))
                )
                error_item: Final = LlmPassthroughRouteHandler.event_stream_error_item(
                    provider, message, error_status_code(failure, status.HTTP_500_INTERNAL_SERVER_ERROR)
                )
                if error_item is None:
                    raise
                yield error_item
            finally:
                try:
                    await guarded.aclose()
                finally:
                    await _close_upstream(generator)

        relayed: Final = relay()
        read_ahead: Final[list[bytes]] = []  # mutable-ok: the first frame, read before the response starts
        try:
            read_ahead.append(await _buffer_first_chunk_honoring_disconnect(relayed, request))
        except _ClientDisconnectedBeforeFirstChunk:
            with anyio.CancelScope(shield=True):
                if not await _close_upstream_and_log_its_spend(generator):
                    # No spend row settles a stream that returned nothing it could log, so release what the request
                    # holds, as chat completions does.
                    from litellm.proxy.spend_tracking.budget_reservation import (
                        release_budget_reservation_on_cancel,
                    )

                    await release_budget_reservation_on_cancel(getattr(user_api_key_dict, "budget_reservation", None))
                    await proxy_logging_obj.arelease_max_parallel_requests_on_disconnect(user_api_key_dict)
            return _client_disconnected_response(
                {k: v for k, v in headers.items() if k.lower() not in ("content-length", "content-type")}
            )
        except StopAsyncIteration:
            pass
        except BaseException:
            with anyio.CancelScope(shield=True):
                await _close_upstream_and_log_its_spend(generator)
            raise

        async def body() -> AsyncGenerator[bytes, None]:
            async with contextlib.aclosing(relayed) as rest:
                for frame in read_ahead:
                    yield frame
                async for frame in rest:
                    yield frame

        return _UpstreamClosingStreamingResponse(
            content=body(),  # pyright: ignore[reportArgumentType]  # bytes body, as on the unguarded relay
            media_type=self._passthrough_event_stream_media_type(),
            headers={k: v for k, v in headers.items() if k.lower() != "content-length"},
            upstream_generator=relayed,  # pyright: ignore[reportArgumentType]  # closing it closes the guardrails and the upstream
        )

    def _passthrough_event_stream_media_type(self) -> str | None:
        """
        Content-type for a passthrough event-stream response, resolved from the
        provider handler so the proxy stays provider-agnostic. Mirrors the
        upstream content-type the non-streaming path forwards, since the
        streaming generator carries no headers of its own. Used for both the
        buffered (guardrail-rewritten) and the unbuffered relay paths so
        clients that enforce the event-stream content-type (e.g. Claude Code on
        Bedrock invoke-with-response-stream) see the correct header instead of
        no content-type at all, which they fall back to reading as
        application/octet-stream. Returns None for providers with no
        event-stream media type, leaving the response headers unchanged.
        """
        from litellm.llms.pass_through.guardrail_translation.handler import (
            LlmPassthroughRouteHandler,
        )

        return LlmPassthroughRouteHandler.event_stream_media_type(self.data.get("custom_llm_provider"))

    async def _handle_non_streaming_allm_passthrough_route(
        self,
        response: _UpstreamHttpResponse,
        proxy_logging_obj: "ProxyLogging",
        user_api_key_dict: "UserAPIKeyAuth",
        custom_headers: Mapping[str, str],
        request_headers: dict[str, str],
        logging_obj: LiteLLMLoggingObj | None = None,
    ) -> Response | None:
        if not self._has_post_call_guardrails_for_passthrough():
            return None

        import json as _json

        from litellm.llms.pass_through.guardrail_translation.handler import (
            LlmPassthroughRouteHandler,
        )
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
            HttpPassThroughEndpointHelpers,
        )

        upstream: Final = _as_upstream_response(response)
        try:
            response_status: Final[int] = upstream.status_code
            content_type: Final[str] = _as_header_reader(upstream.headers).get("content-type", "")
        except AttributeError:
            return None

        if response_status >= 300:
            return None

        is_event_stream: Final = LlmPassthroughRouteHandler.is_event_stream_response(
            self.data.get("custom_llm_provider"), content_type
        )
        if not is_event_stream and "application/json" not in content_type:
            return None

        response_headers: Final = HttpPassThroughEndpointHelpers.get_response_headers(
            headers=upstream.headers,
            custom_headers=custom_headers,
        )
        callback_headers: Final = await proxy_logging_obj.post_call_response_headers_hook(
            data=self.data,
            user_api_key_dict=user_api_key_dict,
            response=upstream,
            request_headers=request_headers,
        )
        if callback_headers:
            response_headers.update(callback_headers)

        if is_event_stream:
            body_bytes = await upstream.aread()
            modified_bytes: Final = await self._handle_event_stream_allm_passthrough_route(
                body_bytes=body_bytes,
                proxy_logging_obj=proxy_logging_obj,
                user_api_key_dict=user_api_key_dict,
            )
            return Response(
                content=modified_bytes,
                status_code=response_status,
                media_type=content_type,
                headers=response_headers,
            )

        body_bytes = await upstream.aread()
        try:
            parsed: Final = _json.loads(body_bytes)
        except (_json.JSONDecodeError, UnicodeDecodeError):
            return Response(
                content=body_bytes,
                status_code=response_status,
                media_type="application/json",
                headers=response_headers,
            )
        if logging_obj is not None and not logging_obj.stream:
            prepare_response_cost(logging_obj, response, datetime.now(timezone.utc))
        processed: Final = await proxy_logging_obj.post_call_success_hook(
            data=self.data,
            user_api_key_dict=user_api_key_dict,
            response=parsed,
        )
        if logging_obj is not None and not logging_obj.stream:
            request_metadata_bucket: Final[object] = get_or_create_metadata_bucket(self.data)[1]  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # self.data is an untyped dict
            finalized: Final = await finalize_proxy_response_cost(
                logging_obj,
                response,
                guardrail_information_cost(
                    _guardrail_entries_for_headers(
                        _REQUEST_FIELDS.validate_python(request_metadata_bucket), logging_obj
                    )
                ),
            )
            if finalized is not None:
                response_headers.update(  # pyright: ignore[reportUnknownMemberType]  # legacy header helper returns an unparameterized dict
                    self.get_custom_headers(  # pyright: ignore[reportUnknownMemberType]  # legacy header helper returns an unparameterized dict
                        user_api_key_dict=user_api_key_dict,
                        response_cost=finalized.amount,
                        litellm_logging_obj=logging_obj,
                    )
                )
        if isinstance(processed, dict):
            content = _json.dumps(processed).encode()
        else:
            verbose_proxy_logger.debug(
                "allm_passthrough_route: post_call_success_hook returned %s, leaving JSON response unmodified",
                type(processed).__name__,
            )
            content = body_bytes
        return Response(
            content=content,
            status_code=response_status,
            media_type="application/json",
            headers=response_headers,
        )

    async def _handle_event_stream_allm_passthrough_route(
        self,
        body_bytes: bytes,
        proxy_logging_obj: "ProxyLogging",
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> bytes:
        from litellm.llms.pass_through.guardrail_translation.handler import (
            LlmPassthroughRouteHandler,
        )

        return await LlmPassthroughRouteHandler.de_anonymize_event_stream(
            body_bytes=body_bytes,
            proxy_logging_obj=proxy_logging_obj,
            user_api_key_dict=user_api_key_dict,
            data=self.data,
        )

    @staticmethod
    def _flush_deferred_async_logging(
        logging_obj: object,
        exception_raised: bool,
    ) -> None:
        """
        Fire the deferred async-success closure stored by wrapper_async, then
        clear the slot.

        Called from the finally block around post_call_success_hook so the
        StandardLoggingPayload is built after post-call guardrails write to
        metadata and cost is finalized for non-streaming requests.

        On exception (e.g. a post-call guardrail blocks the response), skip
        firing the closure — the exception propagates to post_call_failure_hook
        which writes its own failure spend log via async_failure_handler.
        Firing both produced a duplicate (Success + Failure) entry per request,
        with the Success row exposing the blocked LLM response.

        For streaming early-returns the closure is never stored (wrapper_async
        returns before the deferred block in litellm/utils.py), so this is a
        no-op there.

        Extracted as a static method so tests can exercise the production
        gating logic directly rather than reimplementing the finally block.
        """
        if not has_attributes(logging_obj, _DeferredLoggingSlot, "enqueue_deferred_logging"):
            return
        _enqueue_fn: Final = logging_obj.enqueue_deferred_logging
        if _enqueue_fn is None:
            return
        logging_obj.enqueue_deferred_logging = None
        if exception_raised:
            return
        try:
            _enqueue_fn()
        except Exception as e:
            verbose_proxy_logger.exception("Error firing deferred logging: %s", e)

    def _arm_deferred_stream_dispatch(
        self,
        response: object,
        route_type: str,
        user_api_key_dict: "UserAPIKeyAuth",
        logging_obj: LiteLLMLoggingObj,
    ) -> None:
        """
        Streaming with post-call guardrails active: attach a closure that
        ProxyLogging._fire_deferred_stream_logging fires after all guardrail
        end-of-stream blocks complete, so the spend log sees
        guardrail_information.

        Two closure shapes, matching who owns logging for the stream:
        - CustomStreamWrapper (chat completions) stores
          (assembled_response, cache_hit); the closure also runs
          non-apply_guardrail post-call hooks via
          _run_deferred_stream_guardrails. A TextCompletionStreamWrapper
          replaying a cached /v1/completions stream converts the chunks of
          the cached CustomStreamWrapper, which stores the same pair, and
          gets the same closure, so a cached reply keeps those hooks. A chat
          stream bridged to the
          Responses API that a client leaves before the wrapper finishes
          holds only its inner Responses stream's dispatch, which is logged
          as it is without those hooks, the way a plain chat stream the
          client leaves is billed.
        - Every other anthropic_messages/aresponses/atext_completion stream
          gets a closure that dispatches on the stored args shape, because the
          arming site cannot tell the producers apart: native iterators store
          a single ready-made logging coroutine to enqueue, while bridged
          streams (LiteLLMCompletionStreamingIterator, a TextCompletionStreamWrapper
          over a live stream, and the plain SSE generator AnthropicStreamWrapper
          returns for bridged /v1/messages) share their inner CustomStreamWrapper's logging_obj and so store
          (assembled_response, cache_hit); for those the closure only
          dispatches success logging, matching the route's pre-existing
          hook surface.

        Raw async generators from passthrough routes bypass both and would
        orphan the closure, so they are not armed here.

        The router wraps iterators that cannot carry _hidden_params in
        HiddenParamsAsyncIteratorWrapper, so class sniffing runs on the
        unwrapped inner iterator.
        """
        from litellm.litellm_core_utils.add_retry_fallback_headers import HiddenParamsAsyncIteratorWrapper
        from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
        from litellm.text_completions.streaming_iterator import TextCompletionStreamWrapper

        unwrapped: Final = response.inner if isinstance(response, HiddenParamsAsyncIteratorWrapper) else response

        if isinstance(unwrapped, CustomStreamWrapper) or (
            isinstance(unwrapped, TextCompletionStreamWrapper) and unwrapped.replays_cached_stream
        ):
            # Intentionally a live reference (not a copy) — mirrors
            # ProxyLogging.post_call_success_hook which also mutates
            # data["guardrail_to_apply"] during iteration.
            _captured_data: Final = self.data
            _captured_user_api_key_dict: Final = user_api_key_dict
            _captured_logging_obj: Final = logging_obj

            async def _run_guardrails_then_log(success: ParkedSuccess) -> None:
                logged_on: Final = success.logged_on
                await ProxyBaseLLMRequestProcessing._run_deferred_stream_guardrails(
                    captured_data=_captured_data
                    if logged_on is None
                    else {
                        **_captured_data,
                        **{
                            key: value for key, value in _metadata_logged_on(logged_on).items() if key in _captured_data
                        },
                        "litellm_logging_obj": logged_on,
                    },
                    captured_user_api_key_dict=_captured_user_api_key_dict,
                    captured_logging_obj=_captured_logging_obj if logged_on is None else logged_on,
                    assembled_response=success.assembled,
                    cache_hit=success.cache_hit,
                )

            async def _on_deferred_stream_complete(*parked: object) -> None:
                await _release_parked_dispatch(parked, _run_guardrails_then_log)

            logging_obj._on_deferred_stream_complete = _on_deferred_stream_complete
            return

        if route_type not in (
            "anthropic_messages",
            "aresponses",
            "atext_completion",
        ) or not self._is_streaming_response(response):
            return

        _captured_native_logging_obj: Final = logging_obj

        async def _log_success(success: ParkedSuccess) -> None:
            await success.dispatch(_captured_native_logging_obj)

        async def _on_deferred_native_stream_complete(*args: object) -> None:
            await _release_parked_dispatch(args, _log_success)

        logging_obj._on_deferred_stream_complete = _on_deferred_native_stream_complete

    @staticmethod
    async def _run_deferred_stream_guardrails(
        captured_data: dict[str, object],
        captured_user_api_key_dict: "UserAPIKeyAuth",
        captured_logging_obj: LiteLLMLoggingObj,
        assembled_response: Any,
        cache_hit: object,
    ) -> None:
        """
        Run non-streaming post-call guardrail hooks on an assembled streaming
        response, then fire success logging via ``dispatch_success_handlers``.

        Called by ProxyLogging._fire_deferred_stream_logging after the full
        streaming pipeline (including unified_guardrail end-of-stream blocks)
        has completed.

        Guardrails routed through unified_guardrail are skipped, since they already ran
        via its streaming iterator, and so are guardrails a post_call policy pipeline
        manages, since the pipeline ran them against the buffered stream.  Guardrails
        that override async_post_call_success_hook directly run here, including those
        that implement apply_guardrail but keep their native lifecycle hooks.

        This is audit-only — content has already been delivered to the client.

        Extracted as a static method so tests can call the production
        implementation directly rather than reimplementing the closure.
        """
        run: Final[HookRun[LLMResponseTypes]] = HookRun(response=assembled_response)
        try:
            from litellm.proxy.proxy_server import llm_router as _global_llm_router
            from litellm.proxy.utils import (
                check_and_merge_model_level_guardrails,
                stream_gated_guardrail_names,
            )

            guardrail_data: Final = check_and_merge_model_level_guardrails(
                data=captured_data, llm_router=_global_llm_router
            )
            stream_gated: Final = stream_gated_guardrail_names(captured_data, captured_user_api_key_dict)
            await run_hook_subscribers(
                hook_subscribers(Hook.post_call_success, litellm.callbacks, parallel=False),
                hook_fields(guardrail_data, run, Field.response),
                partial(
                    ProxyBaseLLMRequestProcessing._deferred_stream_guardrail,
                    run,
                    guardrail_data,
                    stream_gated,
                    captured_user_api_key_dict,
                    captured_logging_obj,
                ),
            )
        except Exception as e:
            verbose_proxy_logger.exception(
                "Error in deferred streaming guardrail initialization: %s",
                e,
            )
        finally:
            try:
                # Proxy streaming always runs in async context and proxy spend
                # logging is async-only; force async dispatch so DB/spend
                # callbacks fire regardless of the call-type heuristic in
                # _is_sync_litellm_request (which only recognizes a subset of
                # async markers stored in litellm_params).
                spawn_logging_task(
                    asyncio.get_running_loop(),
                    _as_success_dispatcher(captured_logging_obj).dispatch_success_handlers(
                        run.response,
                        cache_hit=cache_hit,
                        start_time=None,
                        end_time=None,
                        prefer_async_handlers=True,
                    ),
                    task_name="Deferred stream success log",
                )
            except Exception as e:
                verbose_proxy_logger.exception(
                    "Error in deferred streaming success logging: %s",
                    e,
                )

    @staticmethod
    async def _deferred_stream_guardrail(
        run: HookRun[LLMResponseTypes],
        guardrail_data: dict[str, object],  # mutable-ok: the captured request merged with model-level guardrails
        stream_gated: frozenset[str],
        captured_user_api_key_dict: "UserAPIKeyAuth",
        captured_logging_obj: LiteLLMLoggingObj,
        cb: object,
        request: object,
    ) -> None:
        if not isinstance(cb, CustomGuardrail):
            return
        if cb.guardrail_name in stream_gated:
            return
        if not cb.should_run_guardrail(
            data=guardrail_data,
            event_type=GuardrailEventHooks.post_call,
        ):
            return
        try:
            if routes_through_apply_guardrail(cb):
                # Skip — unified-routed guardrails already ran via
                # unified_guardrail's end-of-stream block in the
                # streaming iterator pipeline.  Running them again
                # here would duplicate the guardrail API call
                # (e.g. double OpenAI Moderation charges).
                return
            if subclass_overrides_hook(type(cb), "async_post_call_streaming_iterator_hook"):
                # Skip — the guardrail already scanned the assembled
                # response via its own streaming iterator hook in the
                # streaming pipeline. re running this function async_post_call_success_hook
                # here would duplicate the scan and can spuriously block the guardrail that already passed / failed.
                return
            run.adopt(
                await cb.async_post_call_success_hook(
                    user_api_key_dict=captured_user_api_key_dict,
                    data=guardrail_data,
                    response=run.response,
                )
            )
        except Exception as e:
            verbose_proxy_logger.exception(
                "Error running post-call guardrail %s on streaming response: %s",
                getattr(cb, "guardrail_name", type(cb).__name__),
                e,
            )
            if isinstance(e, HTTPException) and hasattr(captured_logging_obj, "model_call_details"):
                captured_logging_obj.model_call_details.setdefault("metadata", {})["guardrail_blocked"] = True

    async def _failure_response_headers_from_hook(
        self, user_api_key_dict: UserAPIKeyAuth, proxy_logging_obj: ProxyLogging
    ) -> Mapping[str, str]:
        try:
            return await proxy_logging_obj.post_call_response_headers_hook(
                data=self.data,
                user_api_key_dict=user_api_key_dict,
                response=None,
                request_headers=(self.data.get("proxy_server_request") or {}).get("headers", {}),
            )
        except Exception:
            return {}

    def _apply_router_cooldown_retry_after(self, headers: dict[str, str], e: Exception) -> None:
        if isinstance(e, RouterRateLimitError) and e.cooldown_time > 0:
            headers["retry-after"] = str(math.ceil(e.cooldown_time))

    async def handle_llm_api_exception(
        self,
        e: Exception,
        user_api_key_dict: UserAPIKeyAuth,
        proxy_logging_obj: ProxyLogging,
        version: str | None = None,
    ) -> Never:
        """Raises ProxyException (OpenAI API compatible) if an exception is raised"""
        answered: Final = with_openai_overload_status(e) if self.route_type in _OPENAI_OVERLOAD_ROUTE_TYPES else e
        log_llm_api_exception(answered, self.litellm_call_id)
        billing_logging_obj: Final = _REQUEST_FIELDS.validate_python(self.data).get("litellm_logging_obj")
        failed_in_agentic_follow_up: Final = is_agentic_followup_failure(e)
        # Allow callbacks to transform the error response
        transformed_exception: Final = await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=answered,
            request_data=self.data,
            dispatched_call_type=self.route_type,
        )
        # Use transformed exception if callback returned one, otherwise use original
        failure: Final = transformed_exception if transformed_exception is not None else answered
        litellm_debug_info: Final = getattr(failure, "litellm_debug_info", "")
        verbose_proxy_logger.debug(
            "An error occurred: %s %s",
            failure,
            litellm_debug_info,
        )

        timeout: Final = getattr(
            failure, "timeout", None
        )  # returns the timeout set by the wrapper. Used for testing if model-specific timeout are set correctly
        _litellm_logging_obj: Final = (
            billing_logging_obj if isinstance(billing_logging_obj, LiteLLMLoggingObj) else None
        )

        # Attempt to get model_id from logging object
        #
        # Note: We check the direct model_info path first (not nested in metadata) because that's where the router sets it.
        # The nested metadata path is only a fallback for cases where model_info wasn't set at the top level.
        model_id: Final = self.maybe_get_model_id(_litellm_logging_obj)

        custom_headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            call_id=self.litellm_call_id,
            model_id=model_id,
            version=version,
            response_cost=_failed_request_response_cost(
                _REQUEST_FIELDS.validate_python(self.data), _litellm_logging_obj, failed_in_agentic_follow_up
            ),
            model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
            request_data=self.data,
            timeout=timeout,
            litellm_logging_obj=_litellm_logging_obj,
            # a failed request reports no timing, matching /v1/chat/completions
            read_timing_from_logging_obj=False,
        )
        callback_headers: Final = _safe_proxy_set_headers(
            await self._failure_response_headers_from_hook(user_api_key_dict, proxy_logging_obj)
        )
        relayed_headers: Final = _relayed_failure_headers(failure)
        proxy_set_headers: Final = _safe_proxy_set_headers({**custom_headers, **callback_headers})
        safe_headers: Final = (
            {**under_caller_headers(relayed_headers, callback_headers), **proxy_set_headers}
            if isinstance(failure, ProxyException)
            else under_caller_headers(relayed_headers, proxy_set_headers)
        )

        self._apply_router_cooldown_retry_after(safe_headers, failure)
        created: Final = _create_that_may_already_exist(e, self.route_type_sent_to_provider)
        response_headers: Final = safe_headers if created is None else {**safe_headers, SHOULD_RETRY_HEADER: "false"}

        if isinstance(failure, ProxyException):
            failure.headers = response_headers
            raise failure

        if isinstance(failure, HTTPException):
            raise _with_notice_when_created(
                proxy_exception_from_http_exception(failure, response_headers), e, created
            ) from failure
        elif isinstance(failure, httpx.HTTPStatusError):
            # Handle httpx.HTTPStatusError - extract actual error from response
            # This matches the original behavior before the refactor in commit 511d435f6f
            http_status_error: Final[httpx.HTTPStatusError] = failure
            error_body: Final = await http_status_error.response.aread()
            error_text: Final = decode_error_body(error_body, http_status_error.response)

            raise ProxyHeadersHTTPException(
                status_code=http_status_error.response.status_code,
                detail={"error": redact_internal_details_from_client_message(error_text)},
                headers=response_headers,
            )
        error_msg: Final = f"{failure}"
        # Extract status_code from the exception if it carries one.
        # Provider exceptions (NotFoundError, BadRequestError, GeminiError,
        # VertexAIError, etc.) all have a status_code attribute reflecting
        # the upstream API response. Use it to return the correct HTTP code
        # instead of defaulting to 500.
        _exc_status_code: Final = getattr(failure, "status_code", None)
        own_status: Final = http_error_status(_exc_status_code) if isinstance(_exc_status_code, int) else None
        # An AttributeError anywhere in the chain (e.g. AttributeError -> OpenAIException -> APIConnectionError)
        # means a malformed request, unless the failure already carries a specific status of its own.
        if (
            created is None
            and own_status in (None, status.HTTP_500_INTERNAL_SERVER_ERROR)
            and _has_attribute_error_in_chain(failure)
        ):
            raise ProxyException(
                message="Invalid request format: "
                + redact_internal_details_from_client_message(strip_bug_report_notice(error_msg)),
                type="invalid_request_error",
                param=None,
                code=proxy_exception_status_code(
                    client_message_status_text(strip_bug_report_notice(error_msg)), str(status.HTTP_400_BAD_REQUEST)
                ),
                headers=response_headers,
                keep_status=True,
            )
        if own_status is not None:
            _code = own_status
        else:
            _code = status.HTTP_500_INTERNAL_SERVER_ERROR
            if should_report_bug(failure):
                proxy_server_request: Final = self.data.get("proxy_server_request")
                request_url: Final = (
                    proxy_server_request.get("url") if isinstance(proxy_server_request, Mapping) else None
                )
                request_path: Final = urlparse(str(request_url)).path if request_url is not None else None
                verbose_proxy_logger.error(
                    bug_report_notice(
                        build_proxy_bug_report(
                            failure,
                            call_type=allowlisted(request_path, KNOWN_PROXY_ROUTES),
                            custom_llm_provider=self.data.get("custom_llm_provider"),
                            stream=self.data.get("stream"),
                        )
                    )
                )
        carried_message: Final = getattr(failure, "message", error_msg)
        client_message: Final = (
            strip_bug_report_notice(carried_message) if isinstance(carried_message, str) else error_msg
        )
        redacted_client_message: Final = redact_internal_details_from_client_message(client_message)
        provider_specific_fields: Final = relayed_provider_specific_fields(failure)
        if self.route_type in _OPENAI_OVERLOAD_ROUTE_TYPES and is_provider_overload(failure):
            raise OverloadedProxyException(
                message=redacted_client_message,
                headers=response_headers,
                provider_specific_fields=provider_specific_fields,
            )
        raise _with_notice_when_created(
            ProxyException(
                message=redacted_client_message,
                type=openai_error_type(failure, _code),
                param=openai_error_param(failure),
                openai_code=getattr(failure, "code", None),
                code=proxy_exception_status_code(client_message_status_text(client_message), str(_code)),
                provider_specific_fields=provider_specific_fields,
                headers=response_headers,
                keep_status=True,
            ),
            e,
            created,
        )

    _handle_llm_api_exception = handle_llm_api_exception

    #########################################################
    # Proxy Level Streaming Data Generator
    #########################################################

    @staticmethod
    def return_sse_chunk(chunk: Any) -> str:
        """
        Helper function to format streaming chunks for Anthropic API format

        Args:
            chunk: A string or dictionary to be returned in SSE format

        Returns:
            str: A properly formatted SSE chunk string
        """
        if isinstance(chunk, dict):
            # Use safe_dumps for proper JSON serialization with circular reference detection
            chunk_str: Final = safe_dumps(chunk, non_finite_as_null=True)
            return f"{STREAM_SSE_DATA_PREFIX}{chunk_str}\n\n"
        else:
            return chunk

    @staticmethod
    def _sse_chunk_serializer(restamper: AnthropicStreamModelRestamper | None) -> StreamChunkSerializer:
        if restamper is None:
            return ProxyBaseLLMRequestProcessing.return_sse_chunk

        def serialize(chunk: object) -> str:
            return ProxyBaseLLMRequestProcessing.return_sse_chunk(restamper.process(chunk))

        return serialize

    @staticmethod
    async def finalize_streaming_generator_cleanup(
        request: Request | None,
        request_data: dict[str, object],
        response: object,
        stream_completed: bool = False,
        client_disconnected: bool = False,
        user_api_key_dict: UserAPIKeyAuth | None = None,
        proxy_logging_obj: ProxyLogging | None = None,
        *,
        release_reservation_if_unbilled: bool = False,
        left_before_provider_output: bool = False,
    ) -> None:
        with anyio.CancelScope(shield=True):
            if stream_completed and proxy_logging_obj is not None and user_api_key_dict is not None:
                await proxy_logging_obj.arelease_max_parallel_requests(user_api_key_dict)
            should_record_client_disconnect: Final = client_disconnected or (not stream_completed)
            provider_request_ids: Final = provider_request_id_headers_of_responses_stream(response)
            recorded_client_disconnect = False
            if should_record_client_disconnect:
                recorded_client_disconnect = await _record_streaming_client_disconnect_if_needed(
                    request,
                    request_data,
                    client_disconnected,
                    provider_request_ids,
                )
            request_logging_obj: Final = request_data.get("litellm_logging_obj")
            logging_obj: Final = request_logging_obj if isinstance(request_logging_obj, LiteLLMLoggingObj) else None
            drained_to_provider_usage: Final = await settle_responses_stream_after_consumer_left(
                response, drain=recorded_client_disconnect
            )
            if recorded_client_disconnect:
                await _bill_in_flight_round_on_disconnect(_REQUEST_FIELDS.validate_python(request_data))
                deferred_stream_logging_armed: Final = _deferred_stream_logging_is_armed(request_data)
                fire_deferred_logging: Final[Callable[[], None]] = partial(
                    ProxyLogging.fire_deferred_stream_logging, request_data
                )
                fire_deferred_logging()
                drain_target: Final = (
                    None
                    if deferred_stream_logging_armed or drained_to_provider_usage
                    else _disconnect_drain_target(response)
                )
                if drain_target is not None and _spawn_detached_stream_drain(
                    _bill_drained_stream_after_disconnect(
                        drain_target,
                        _DisconnectedStream(
                            response=response,
                            logging_obj=logging_obj,
                            fire_deferred_logging=fire_deferred_logging,
                            bill_partial_spend=partial(
                                _bill_partial_streamed_spend_on_disconnect, request_data, response
                            ),
                            user_api_key_dict=user_api_key_dict,
                            proxy_logging_obj=proxy_logging_obj,
                        ),
                    )
                ):
                    return
                # A disconnect-time success event (the deferred-guardrail flush
                # above, or the partial-spend billing below) releases the
                # request's max_parallel_requests slot through the limiter's
                # own success callback. Release explicitly when no event fires.
                success_event_owns_slot_release = deferred_stream_logging_armed or drained_to_provider_usage
                if not success_event_owns_slot_release:
                    success_event_owns_slot_release = await _bill_partial_streamed_spend_on_disconnect(
                        request_data, response
                    )
                stream_refused: Final = logging_obj is not None and logging_obj.stream_success_refused
                if (
                    not success_event_owns_slot_release
                    and proxy_logging_obj is not None
                    and user_api_key_dict is not None
                ):
                    if left_before_provider_output and logging_obj is not None and not stream_refused:
                        await _log_disconnect_before_provider_output(
                            logging_obj, request_data, user_api_key_dict, proxy_logging_obj, provider_request_ids
                        )
                    await proxy_logging_obj.arelease_max_parallel_requests_on_disconnect(user_api_key_dict)
                if (
                    release_reservation_if_unbilled
                    and not (success_event_owns_slot_release or stream_refused)
                    and user_api_key_dict is not None
                ):
                    await release_budget_reservation_on_cancel(user_api_key_dict.budget_reservation)

            await _close_stream_and_settle_cache_estimate(response, logging_obj, stream_completed)
            if (
                recorded_client_disconnect
                and not left_before_provider_output
                and not (logging_obj is not None and logging_obj.stream_success_refused)
            ):
                ProxyLogging.fire_deferred_stream_logging(request_data)

    _finalize_streaming_generator_cleanup = finalize_streaming_generator_cleanup

    @staticmethod
    def record_first_chunk_overhead(
        logging_obj: LiteLLMLoggingObj | None, chunk_received_at: float, is_provider_output: bool = True
    ) -> None:
        """The proxy's own work on a chunk; the logging object keeps the first one for the stamped overhead.
        A keepalive ping carries no provider output, so it is never that first chunk."""
        if logging_obj is not None and is_provider_output:
            logging_obj.set_first_chunk_overhead(time.perf_counter() - chunk_received_at)

    @staticmethod
    async def async_streaming_data_generator(
        response: object,
        user_api_key_dict: UserAPIKeyAuth,
        request_data: dict,
        proxy_logging_obj: ProxyLogging,
        *,
        serialize_chunk: StreamChunkSerializer,
        serialize_error: StreamErrorSerializer,
        serialize_guardrail_error: StreamErrorSerializer | None = None,
        request: Request | None = None,
        flush_tail: Callable[[], bytes] | None = None,
        seal_open_frame: Callable[[bytes], str] | None = None,
        answer_status: Callable[[Exception], Exception] | None = None,
        serialize_refusal_after_output: bool = False,
        serialize_passthrough_block: Callable[[ModifyResponseException], Iterable[str]] | None = None,
    ) -> AsyncGenerator[str, None]:
        """
        Shared streaming data generator: runs proxy iterator hook, per-chunk hook,
        cost injection, then yields chunks via serialize_chunk; on exception runs
        failure hook and yields via serialize_error. Use for SSE or NDJSON.

        ``flush_tail`` runs once after the upstream iterator completes cleanly and
        its non-empty result is yielded, so a serializer that buffers bytes across
        chunks can emit anything still held at end of stream.

        ``seal_open_frame`` is given the tail of what has been yielded when the
        error frame goes out, and what it returns is written first. A passthrough
        relays raw upstream bytes, so an upstream that hangs up mid-frame leaves the
        client inside an open frame, where an error frame would be swallowed or
        misparsed instead of raised.

        ``answer_status`` gives a failure the status the route answers it with
        before the failure hook records it.

        ``serialize_passthrough_block`` renders a guardrail's passthrough block, such
        as one on the retry of a stream that broke before output, as the reply a block
        on the first attempt gets. It returns no frames when the stream is too far
        along for that reply, and it is skipped when the failure hook replaced the
        block, so the hook's answer reaches the client.
        """
        verbose_proxy_logger.debug("inside generator")
        # Resolve per-stream (not per-chunk) whether the heavy per-chunk path
        # is needed. When no callback overrides ``async_post_call_streaming_hook``
        # and cost injection is disabled, the
        # per-chunk hook returns the chunk unchanged, ``str_so_far`` is never
        # consumed, and cost injection is a no-op -- so the per-chunk coroutine
        # await, response-string materialization, and cost-injection call are
        # pure overhead on the streaming hot path (the default config).
        request_headers: Final = proxy_request_headers(
            request_data  # pyright: ignore[reportUnknownArgumentType]  # request_data is the untyped proxy request dict
        )
        cost_injection_enabled: Final = stream_cost_injection_requested(request_headers)
        hook_needed_at_start: Final = ProxyLogging.has_streaming_chunk_hook_overrides()
        fast_path = not hook_needed_at_start and not cost_injection_enabled  # rebind-ok: a hook can appear mid-stream
        late_hook_watch: Final = LateStreamChunkHookWatch(
            hook_needed_at_start=hook_needed_at_start or cost_injection_enabled
        )

        def chunk_text(chunk: object) -> str:
            return _stream_chunk_text(proxy_logging_obj, chunk)

        debug_enabled: Final = verbose_proxy_logger.isEnabledFor(logging.DEBUG)
        stream_completed = False
        client_disconnected = False
        delivered_chunk = False
        response_started = False  # rebind-ok: flips once the first yielded frame has sent the response status
        recent_tail = SSE_STREAM_START_TAIL  # rebind-ok: rolling window over the yielded bytes
        stream_logging_obj: Final[object] = request_data.get("litellm_logging_obj")  # pyright: ignore[reportUnknownVariableType, reportUnknownMemberType]  # legacy request data is narrowed to Logging below
        provider_stream: Final = _ProviderChunkTap(
            cast(AsyncIterable[object], response)  # cast-ok: the generator's response parameter is untyped
        )
        guarded_stream: Final[AsyncGenerator[object, None]] = proxy_logging_obj.async_post_call_streaming_iterator_hook(
            user_api_key_dict=user_api_key_dict,
            response=provider_stream,
            request_data=request_data,
        )
        timing_sink: Final = stream_logging_obj if isinstance(stream_logging_obj, LiteLLMLoggingObj) else None
        _hold_stream_failures(timing_sink)
        try:
            str_so_far = ""
            async for chunk in guarded_stream:
                chunk_received_at = time.perf_counter()
                # ``.format(chunk)`` was previously evaluated for every chunk
                # regardless of log level; gate it behind the level check.
                if debug_enabled:
                    verbose_proxy_logger.debug("async_data_generator: received streaming chunk - %s", chunk)

                if fast_path:
                    text_before_hook = late_hook_watch.text_sent_before_hook_appeared(chunk, chunk_text)
                    if text_before_hook is not None:
                        fast_path = False
                        str_so_far = text_before_hook

                if not fast_path:
                    chunk = await proxy_logging_obj.async_post_call_streaming_hook(
                        user_api_key_dict=user_api_key_dict,
                        response=chunk,
                        data=request_data,
                        str_so_far=str_so_far,
                    )
                    str_so_far += chunk_text(chunk)

                    model_name = request_data.get("model", "")
                    chunk = process_chunk_with_cost_injection(
                        chunk, model_name, request_data.get("litellm_logging_obj"), request_headers=request_headers
                    )

                # Set before the yield: an async generator suspends at the yield,
                # so a GeneratorExit on client disconnect is raised there and any
                # statement after the yield never runs. The slow-path hook is
                # awaited above, so a cancellation during it still leaves this
                # False and refunds. A keepalive ping carries no provider output,
                # so it must not suppress that refund.
                delivered_chunk = delivered_chunk or chunk != STREAM_SSE_KEEPALIVE_PING_BYTES
                serialized = serialize_chunk(chunk)
                recent_tail = advance_sse_tail(recent_tail, serialized)
                ProxyBaseLLMRequestProcessing.record_first_chunk_overhead(
                    timing_sink, chunk_received_at, is_provider_output=chunk != STREAM_SSE_KEEPALIVE_PING_BYTES
                )
                response_started = True
                yield serialized
            held_tail: Final = flush_tail() if flush_tail is not None else b""
            if held_tail:
                yield serialize_chunk(held_tail)
            stream_completed = True
        except (asyncio.CancelledError, GeneratorExit):
            # Client disconnected mid-stream. CancelledError / GeneratorExit
            # are BaseException and bypass the success/failure logging
            # callbacks that release the pre-call max_parallel_requests +1.
            # Flag the disconnect; the shielded cleanup in `finally` owns the
            # slot release so it can coordinate with disconnect-time success
            # billing and release exactly once. This is the outermost generator
            # Starlette closes on disconnect, so the nested iterator hook (which
            # only sees GeneratorExit on GC) cannot own the refund.
            client_disconnected = not stream_completed
            await close_guarded_stream(guarded_stream)
            raise
        except Exception as e:
            verbose_proxy_logger.exception(
                "litellm.proxy.proxy_server.async_data_generator(): Exception occured - %s", e
            )
            answered: Final = e if answer_status is None else answer_status(e)
            already_reported: Final = (
                isinstance(stream_logging_obj, LiteLLMLoggingObj)
                and not stream_logging_obj.claim_stream_failure_report()
            )
            transformed_exception: Final = (
                None
                if already_reported
                else await proxy_logging_obj.shield_refused_stream_failure_report(
                    proxy_logging_obj.post_call_failure_hook(
                        user_api_key_dict=user_api_key_dict,
                        original_exception=answered,
                        request_data=request_data,
                    ),
                    stream_logging_obj,  # pyright: ignore[reportUnknownArgumentType]  # legacy request data, narrowed to Logging by the helper
                )
            )
            failure: Final = answered if transformed_exception is None else transformed_exception
            verbose_proxy_logger.debug(
                "An error occurred: %s",
                failure,
            )

            block_frames: Final = (
                tuple(serialize_passthrough_block(e))
                if isinstance(e, ModifyResponseException)
                and serialize_passthrough_block is not None
                and transformed_exception is None
                else ()
            )
            if (
                not block_frames
                and isinstance(failure, HTTPException)
                and not (serialize_refusal_after_output and response_started)
            ):
                if failure is e:
                    raise
                raise failure from e
            stream_completed = True
            for frame in _after_open_frame_seal(block_frames, seal_open_frame, recent_tail) or (
                _stream_failure_frame(
                    failure,
                    (
                        serialize_guardrail_error
                        if serialize_guardrail_error is not None and isinstance(failure, GUARDRAIL_REFUSAL_ERRORS)
                        else serialize_error
                    ),
                    seal_open_frame,
                    recent_tail,
                ),
            ):
                yield frame
        finally:
            try:
                await _release_held_stream_failure(
                    timing_sink,
                    request_data,  # pyright: ignore[reportUnknownArgumentType]  # legacy proxy request dict
                )
            finally:
                provider_answered_messages_stream: Final = (
                    provider_stream.read_provider_chunk
                    and timing_sink is not None
                    and timing_sink.call_type in _ANTHROPIC_MESSAGES_CALL_TYPES
                )
                left_before_provider_output: Final = (
                    client_disconnected
                    and (
                        not (delivered_chunk or provider_answered_messages_stream)
                        or _recorded_no_provider_chunk(response)
                    )
                    and not withheld_provider_output(response)
                )
                await ProxyBaseLLMRequestProcessing.finalize_streaming_generator_cleanup(
                    request=request,
                    request_data=request_data,
                    response=response,
                    stream_completed=stream_completed,
                    client_disconnected=client_disconnected,
                    user_api_key_dict=user_api_key_dict,
                    proxy_logging_obj=proxy_logging_obj,
                    release_reservation_if_unbilled=left_before_provider_output,
                    left_before_provider_output=left_before_provider_output,
                )

    @staticmethod
    def async_sse_data_generator(
        response: object,
        user_api_key_dict: UserAPIKeyAuth,
        request_data: dict[str, object],
        proxy_logging_obj: ProxyLogging,
        request: Request | None = None,
        restamp_model: str | None = None,
        keepalive_ping_interval_seconds: float | str | None = None,
    ) -> AsyncGenerator[str, None]:
        """
        Anthropic /messages streaming data generator, which requires SSE events.

        Returns the underlying ``async_streaming_data_generator`` configured with
        SSE serializers directly (rather than re-wrapping it in another
        ``async for: yield`` trampoline), so a streamed chunk traverses one
        fewer async-generator layer / coroutine resume on the hot path.

        ``restamp_model`` publishes that name on the Anthropic ``message_start``
        event in place of the provider's model, matching what the non-streaming
        response reports.
        """
        restamper: Final = AnthropicStreamModelRestamper(restamp_model) if restamp_model else None
        block_reply: Final = _AnthropicPassthroughBlockReply()
        serialize_chunk: Final = ProxyBaseLLMRequestProcessing._sse_chunk_serializer(restamper)

        def serialize_and_record(chunk: object) -> str:
            frame: Final = serialize_chunk(chunk)
            block_reply.record(frame)
            return frame

        return wrap_sse_stream_with_keepalive_pings(
            stream=ProxyBaseLLMRequestProcessing.async_streaming_data_generator(
                response=response,
                user_api_key_dict=user_api_key_dict,
                request_data=request_data,
                proxy_logging_obj=proxy_logging_obj,
                serialize_chunk=serialize_and_record,
                serialize_error=_anthropic_proxy_error_sse_frame,
                request=request,
                flush_tail=None if restamper is None else restamper.flush,
                seal_open_frame=seal_open_sse_frame,
                answer_status=with_answered_status,
                serialize_refusal_after_output=True,
                serialize_passthrough_block=block_reply.frames,
            ),
            ping_interval_seconds=keepalive_ping_interval_seconds,
            error_frame_after_start=_anthropic_refusal_sse_frame,
            holds_first_ping=lambda: getattr(response, "awaits_fallback", False) is True,
        )

    process_chunk_with_cost_injection = staticmethod(process_chunk_with_cost_injection)
    _process_chunk_with_cost_injection = process_chunk_with_cost_injection
    _inject_cost_into_sse_frame_str = staticmethod(inject_cost_into_sse_frame_str)
    _openai_stream_usage = staticmethod(openai_stream_usage)
    _stream_usage_for_event = staticmethod(stream_usage_for_event)
    _completion_cost_or_none = staticmethod(completion_cost_or_none)
    _logging_obj_cost_or_none = staticmethod(logging_obj_cost_or_none)
    _streamed_usage_cost = staticmethod(streamed_usage_cost)
    _inject_cost_into_usage_dict = staticmethod(inject_cost_into_usage_dict)

    def maybe_get_model_id(self, _logging_obj: LiteLLMLoggingObj | None) -> object:
        """
        Get model_id from logging object or request metadata.

        The router sets model_info.id when selecting a deployment. This tries multiple locations
        where the ID might be stored depending on the request lifecycle stage.
        """
        logged_model_id: Final = _logging_obj_model_id(_logging_obj) if _logging_obj else None
        if logged_model_id:
            return logged_model_id
        return self._metadata_model_id("litellm_metadata") or self._metadata_model_id("metadata")

    def _metadata_model_id(self, metadata_key: str) -> str | None:
        match self.data.get(metadata_key):
            case {"model_info": {"id": str() as request_model_id}}:
                return request_model_id
            case _:
                return None
