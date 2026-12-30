"""
What is this?

Provider-specific Pass-Through Endpoints

Use litellm with Anthropic SDK, Vertex AI SDK, Cohere SDK, etc.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import inspect
import json
import logging
import os
import posixpath
import re
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial, reduce
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Final, Literal, Protocol, TypeAlias, cast, runtime_checkable
from urllib.parse import quote, unquote, urlsplit

import httpx
import openai
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Request,
    Response,
    Security,
    WebSocket,
    WebSocketDisconnect,
    WebSocketException,
)
from fastapi.responses import StreamingResponse
from pydantic import ConfigDict, JsonValue, TypeAdapter, ValidationError
from starlette.websockets import WebSocketState
from typing_extensions import ReadOnly, TypedDict, assert_never

import litellm
from litellm import get_llm_provider
from litellm._logging import (
    CALLER_ERROR_LOG_EXTRA,
    redact_internal_details_from_client_message,
    verbose_proxy_logger,
)
from litellm._uuid import uuid
from litellm.constants import (
    ALLOWED_VERTEX_AI_PASSTHROUGH_HEADERS,
    AWS_ERROR_TYPE_HEADER,
    AZURE_SPEECH_BATCH_PATH_PREFIX,
    AZURE_SPEECH_COGNITIVE_SERVICES_DOMAIN,
    AZURE_SPEECH_CUSTOM_LLM_PROVIDER,
    AZURE_SPEECH_FAST_TRANSCRIPTION_PATH,
    AZURE_SPEECH_PASS_THROUGH_ROUTE_PREFIX,
    AZURE_SPEECH_SHORT_AUDIO_PATH_PREFIX,
    AZURE_SPEECH_STT_DOMAIN,
    AZURE_SPEECH_SUBSCRIPTION_KEY_HEADER,
    BEDROCK_AGENT_RUNTIME_PASS_THROUGH_ROUTES,
    PASS_THROUGH_HEADER_PREFIX,
    REDACTED_HEADER_VALUE,
    WEBSOCKET_SUBPROTOCOL_API_KEY_PREFIX,
)
from litellm.cost.image.providers.fal_ai import (
    fal_ai_passthrough_bills_from_result,
    fal_ai_passthrough_cost,
    fal_ai_queue_base,
)
from litellm.exceptions import (
    AuthenticationError,
    BlockedPiiEntityError,
    GuardrailRaisedException,
    ServiceUnavailableError,
)
from litellm.integrations.custom_guardrail import guardrail_request_data_with_streaming, is_guardrail_intervention
from litellm.litellm_core_utils.aws_partition import get_aws_dns_suffix
from litellm.litellm_core_utils.core_helpers import (
    SupportsGet,
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    require_get,
)
from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata
from litellm.llms.anthropic.common_utils import (
    AnthropicModelInfo,
    anthropic_pass_through_api_base,
    is_anthropic_oauth_key,
    merge_anthropic_beta_headers,
)
from litellm.llms.azure.common_utils import entra_rejection_in
from litellm.llms.azure.passthrough.transformation import (
    foreign_azure_deployment,
    is_azure_body_model_inference_endpoint,
)
from litellm.llms.base_llm.passthrough.transformation import replace_path_segment
from litellm.llms.bedrock.passthrough.transformation import is_bedrock_streaming_endpoint
from litellm.llms.custom_httpx.http_handler import get_async_httpx_client
from litellm.llms.deepgram.common_utils import (
    DeepgramSpeakMeter,
    deepgram_listen_callback_params,
    deepgram_listen_is_priced,
    deepgram_listen_registry_key,
    deepgram_listen_requested_model,
    deepgram_listen_websocket_target,
    deepgram_speak_character_rate,
    deepgram_speak_registry_key,
    deepgram_speak_requested_model,
    deepgram_speak_websocket_target,
)
from litellm.llms.nvidia_nim.passthrough.transformation import nvidia_nim_model_group_in_path
from litellm.llms.openai.common_utils import OpenAIError as LiteLLMOpenAIError
from litellm.llms.openai.common_utils import is_openai_agents_api_path, openai_api_resource
from litellm.llms.openai.workload_identity import get_workload_identity_bearer_token_for_api_base
from litellm.llms.oss_decision import OssDecisionProvider, oss_connection, validate_oss_request
from litellm.llms.soniox.common_utils import get_soniox_api_key
from litellm.llms.soniox.realtime.passthrough import (
    SonioxPassthroughSession,
    soniox_passthrough_url,
    soniox_realtime_deprecation_date,
    soniox_realtime_second_rate,
)
from litellm.llms.vertex_ai.request_labels import (
    VERTEX_LABELS_HEADER,
    VERTEX_REQUEST_LABELS_MAX,
    is_vertex_labels_header,
    resolve_vertex_request_labels,
    vertex_partner_labels_header,
    vertex_request_label_fields,
)
from litellm.llms.vertex_ai.vertex_llm_base import VertexBase
from litellm.llms.vllm.common_utils import endpoint_under_api_base
from litellm.passthrough.main import AsyncPassthroughStreamingResponse, is_provider_error
from litellm.passthrough.utils import BasePassthroughUtils
from litellm.proxy._types import *
from litellm.proxy.auth import jwt as proxy_jwt
from litellm.proxy.auth.access_group_rules import access_group_ids_for_identity
from litellm.proxy.auth.auth_checks import (
    can_agent_call_model,
    can_key_call_resolved_model,
    get_project_object,
    get_team_membership,
    get_team_object,
    key_model_aliases_for_auth_check,
    team_model_aliases_for_auth_check,
)
from litellm.proxy.auth.auth_utils import deployment_clientside_auth_params, get_request_route
from litellm.proxy.auth.route_checks import RouteChecks
from litellm.proxy.auth.user_api_key_auth import (  # noqa: F401  # legacy module exports
    _get_bearer_token,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    api_key_header,
    custom_litellm_key_header,
    get_bearer_token,
    is_key_context_model_authorized,
    is_no_auth_dev_mode,
    user_api_key_auth,
    user_api_key_auth_accepted_websocket_for_model,
    user_api_key_auth_websocket,
    user_api_key_auth_websocket_for_model,
    user_api_key_auth_websocket_with_model,
)
from litellm.proxy.common_request_processing import (
    GOOGLE_LATE_SSE_FRAMING,
    OPENAI_LATE_SSE_FRAMING,
    ProxyBaseLLMRequestProcessing,
    model_deployments_support_stream_options,
    open_sse_before_first_byte,
    resolve_litellm_call_id,
)
from litellm.proxy.common_utils.custom_openapi_spec import inline_request_body
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _safe_get_request_headers,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _safe_set_request_parsed_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    get_form_data,
    get_request_body,
    is_assemblyai_upload,
    is_json_content_type,
    parse_json_route_body,
    read_request_body,
    safe_get_request_headers,
    safe_set_request_parsed_body,
)
from litellm.proxy.common_utils.model_listing_utils import alias_map
from litellm.proxy.common_utils.openai_error_payload import LITELLM_CALL_ID_HEADER
from litellm.proxy.common_utils.realtime_utils import mark_native_websocket_connection
from litellm.proxy.common_utils.registry_read_through import (
    VectorStoreIndexLookup,
    get_vector_store_with_read_through,
    lookup_vector_store_index,
)
from litellm.proxy.common_utils.resource_ownership import is_proxy_admin
from litellm.proxy.common_utils.sse_keepalive import (
    wrap_passthrough_sse_bytes_with_keepalive_pings,
)
from litellm.proxy.common_utils.token_count_log import (
    answered_with_litellm_call_id,
    deployment_model_id,
    logged_provider_token_count,
    rejected_token_count,
)
from litellm.proxy.hooks.parallel_request_limiter_v3 import (
    PARALLEL_REQUEST_SLOT_TTL_SECONDS,
    ParallelRequestLimiterHook,
)
from litellm.proxy.middleware.billable_request_metrics_middleware import mark_model_group_relay
from litellm.proxy.middleware.request_size_limit_middleware import (
    max_request_size_bytes,
    websocket_message_exceeds_limit,
)
from litellm.proxy.pass_through_endpoints.injected_stream_usage import (
    stream_usage_relay,
    without_injected_usage_frames,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.openai_websocket_passthrough_logging_handler import (
    openai_websocket_frame_kind,
)
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    ANTHROPIC_CLIENT_OAUTH_STATE_KEY,
    STORED_PROMPT_PROBE_MODEL,
    HttpPassThroughEndpointHelpers,
    UpstreamRequest,
    WebsocketFrameModelAllowed,
    WebsocketFrameModelGate,
    WebsocketFrameModelRefused,
    WebsocketFrameModelVerdict,
    WebsocketUpstreamFrameClassifier,
    YieldsToConfiguredPassThroughRoute,
    create_pass_through_route,
    create_websocket_passthrough_route,
    refuse_websocket,
    truncated_close_reason,
    websocket_passthrough_request,
)
from litellm.proxy.pass_through_endpoints.vector_store_fallbacks import (
    retargeted_request,
    set_passthrough_fallback_plan,
)
from litellm.proxy.utils import ProxyLogging as ProxyLoggingType
from litellm.proxy.utils import hash_token, is_known_model, normalize_route_for_root_path
from litellm.proxy.vector_store_endpoints.endpoints import build_request_data_from_managed_vector_store
from litellm.proxy.vector_store_endpoints.utils import (
    assert_proxy_admin_for_vector_store_index_management,
    assert_user_can_access_vector_store,
    assert_vector_store_index_access,
    get_litellm_managed_vector_store,
    has_vector_store_index_access,
    is_allowed_to_call_vector_store_endpoint,
    normalize_litellm_params,
)
from litellm.router_api import deployment_allows_native_endpoint
from litellm.secret_managers.main import (
    get_secret_str,
    normalize_nonempty_secret_str,
    resolve_local_oidc_reference,
    str_to_bool,
)
from litellm.types.passthrough_endpoints.eu_jev import EuJevDecisionRequest, EuJevDecisionResponse
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY,
    LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_INFO_STATE_KEY,
    LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_NAME_STATE_KEY,
    LITELLM_PASS_THROUGH_DEPLOYMENT_PRICING_STATE_KEY,
    LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY,
    ConfiguredWebSocketSession,
    DeploymentPricingResolver,
    WebSocketSessionMeter,
)
from litellm.types.passthrough_endpoints.tinyfish import (
    TINYFISH_AUTHENTICATED_RUN_FIELDS,
    TINYFISH_PASSTHROUGH_TIMEOUT_SECONDS,
    TINYFISH_REJECTED_ENVELOPE_FIELDS,
    is_allowed_tinyfish_endpoint,
)
from litellm.types.passthrough_endpoints.vertex_ai import VertexPassThroughCredentials
from litellm.types.router import DeploymentTypedDict, LiteLLMParamsTypedDict, RouterRateLimitError
from litellm.types.utils import (
    DEPLOYMENT_SCOPED_PRICING_FIELDS,
    SERVER_DERIVED_PRICING_FIELDS,
    AdminApiKeySecretReference,
    CallTypes,
    LlmProviders,
    credential_api_key_secret_reference,
)
from litellm.types.vector_stores import LiteLLM_ManagedVectorStore, LiteLLM_ManagedVectorStoreIndex
from litellm.utils import (
    ProviderConfigManager,
    aresolve_api_key_secret_reference,
    calculate_max_parallel_requests,
    with_named_credential,
)
from litellm.vector_stores.fallbacks import native_store_id

from .passthrough_endpoint_router import PassthroughEndpointRouter

if TYPE_CHECKING:
    from litellm.llms.base_llm.vector_store.transformation import BaseVectorStoreConfig
    from litellm.llms.opensearch.vector_stores.index_passthrough import IndexOperation, IndexRefusal
    from litellm.proxy.proxy_server import ProxyConfig as _ProxyConfig
    from litellm.router import Router
    from litellm.vector_stores.fallbacks import VectorStoreTarget

    ProxyConfig = _ProxyConfig  # rebind-ok: conditional type alias
else:
    ProxyConfig = Any  # rebind-ok: runtime fallback

vertex_llm_base: Final = VertexBase()
router: Final = APIRouter()
_DECODED_JSON: Final = TypeAdapter(object)
VERTEX_SEARCH_PATH: Final = re.compile(
    r"(?P<version>v1(?:beta|alpha)?)/projects/(?P<project>[a-z0-9-]+)/locations/(?P<location>[a-z0-9-]+)"
    r"/collections/(?P<collection>[A-Za-z0-9_-]+)/dataStores/[A-Za-z0-9_-]+"
    r"/servingConfigs/(?P<serving_config>[A-Za-z0-9_-]+):search"
)
_AUTH_CREDENTIALS: Final = TypeAdapter(Mapping[str, Mapping[str, str]])
default_vertex_config: Final = None
passthrough_endpoint_router: Final = PassthroughEndpointRouter()


def create_request_copy(request: Request):
    from litellm.proxy.litellm_pre_call_utils import redact_credential_headers

    return {
        "method": request.method,
        "url": str(request.url),
        "headers": redact_credential_headers(request.headers),
        "cookies": request.cookies,
        "query_params": dict(request.query_params),
    }


def is_passthrough_request_using_router_model(
    request_body: Mapping[str, object], llm_router: litellm.Router | None
) -> bool:
    """
    Returns True if the model is in the llm_router model names
    """
    try:
        model: Final = request_body.get("model")
        return isinstance(model, str) and is_known_model(model, llm_router)
    except Exception:
        return False


class RelayRejection(TypedDict):
    error: ReadOnly[str]


def _unreadable_vector_store_index(index_name: str) -> HTTPException:
    unreadable: Final[RelayRejection] = {
        "error": f"Could not read vector store index '{index_name}' from the database in time. Retry the request"
    }
    return HTTPException(status_code=503, detail=unreadable)


def _unroutable_search_index(
    index_name: str, lookup: VectorStoreIndexLookup, relay_configured: bool
) -> HTTPException | None:
    match lookup:
        case "managed":
            return None
        case "unmanaged" | "unknown" if relay_configured:
            return None
        case "unmanaged":
            not_registered: Final[RelayRejection] = {
                "error": f"Azure AI Search index '{index_name}' is not registered on this proxy"
            }
            return HTTPException(status_code=404, detail=not_registered)
        case "unknown":
            return _unreadable_vector_store_index(index_name)
        case _:
            assert_never(lookup)


def _declared_model_and_provider(litellm_params: LiteLLMParamsTypedDict) -> tuple[str, str | None]:
    return litellm_params.get("model", ""), litellm_params.get("custom_llm_provider")


def _deployment_model_name(litellm_params: LiteLLMParamsTypedDict) -> str:
    model, custom_llm_provider = _declared_model_and_provider(litellm_params)
    try:
        return get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)[0]
    except litellm.BadRequestError:
        return model


def _models_served_by_group(llm_router: litellm.Router, model_group: str) -> frozenset[str]:
    return frozenset(
        _deployment_model_name(row["litellm_params"]) for row in llm_router.registry().deployments(model_group) or ()
    )


_AZURE_PASSTHROUGH_PROVIDERS: Final = frozenset((LlmProviders.AZURE.value, LlmProviders.AZURE_AI.value))


def _is_azure_deployment(litellm_params: LiteLLMParamsTypedDict) -> bool:
    model, custom_llm_provider = _declared_model_and_provider(litellm_params)
    try:
        return resolve_model_and_provider_for_metadata(model, custom_llm_provider)[1] in _AZURE_PASSTHROUGH_PROVIDERS
    except litellm.BadRequestError:
        return False


def is_azure_router_model_group(llm_router: litellm.Router | None, model_group: str) -> bool:
    if llm_router is None or not is_known_model(model_group, llm_router):
        return False
    return any(
        _is_azure_deployment(row["litellm_params"]) for row in llm_router.registry().deployments(model_group) or ()
    )


_OBJECT_MAPPING: Final = TypeAdapter(Mapping[str, object])
_DEPLOYMENT_PRICING_FIELDS: Final[frozenset[str]] = SERVER_DERIVED_PRICING_FIELDS | DEPLOYMENT_SCOPED_PRICING_FIELDS


def _object_mapping(value: object) -> Mapping[str, object]:
    return _OBJECT_MAPPING.validate_python(value if isinstance(value, Mapping) else {})


def _anthropic_deployment_model_info(deployment: object, model: str) -> Mapping[str, object] | None:
    fields: Final = _object_mapping(deployment)
    params: Final = _object_mapping(fields.get("litellm_params"))
    backend: Final = params.get("model")
    provider_override: Final = params.get("custom_llm_provider")
    if not isinstance(backend, str):
        return None
    try:
        backend_model, provider, _, _ = get_llm_provider(
            model=backend, custom_llm_provider=provider_override if isinstance(provider_override, str) else None
        )
    except litellm.BadRequestError:
        return None
    if provider != LlmProviders.ANTHROPIC.value or model not in (backend_model, backend.removeprefix(f"{provider}/")):
        return None
    return {
        **_object_mapping(fields.get("model_info")),
        **{field: value for field in _DEPLOYMENT_PRICING_FIELDS if (value := params.get(field)) is not None},
    }


def anthropic_deployment_pricing_model_info(
    llm_router: litellm.Router | None, request_body: Mapping[str, object], team_id: str | None
) -> Mapping[str, object] | None:
    """
    The pass-through selects no deployment, so ``request_body`` is the body it forwards. Only a single deployment in
    that model's group serving that exact Anthropic model can say what it costs: with several, any pick could bill
    another deployment's negotiated price.
    """
    model: Final = request_body.get("model")
    if llm_router is None or not isinstance(model, str) or not model:
        return None
    candidates: Final = tuple(
        model_info
        for deployment in llm_router.registry().deployments(model, team_id=team_id) or ()
        if llm_router.registry().includes(deployment, team_id=team_id)
        and (model_info := _anthropic_deployment_model_info(deployment, model)) is not None
    )
    if len(candidates) != 1:
        return None
    (only_match,) = candidates
    return only_match if any(only_match.get(field) is not None for field in _DEPLOYMENT_PRICING_FIELDS) else None


def is_passthrough_request_streaming(request_body: object) -> bool:
    """
    Returns True if the request is streaming.

    A JSON body need not be an object, so a list or scalar can reach here; it
    carries no streaming flag.
    """
    body: Final = as_str_mapping(request_body)
    return body is not None and bool(body.get("stream", False))


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _string_keyed_mapping(value: object) -> Mapping[str, object] | None:
    if isinstance(value, Mapping):
        return value
    return None


async def _json_request_value(request: Request) -> object:
    return _DECODED_JSON.validate_python(await request.json())


async def _json_request_body(request: Request) -> SupportsGet:
    return require_get(await _json_request_value(request))


_METADATA_ADAPTER: Final = TypeAdapter(Mapping[str, object])
_STR_TUPLE_ADAPTER: Final = TypeAdapter(tuple[str, ...])
_OBJECT_TUPLE_ADAPTER: Final = TypeAdapter(tuple[object, ...])


def _json_object(value: object) -> Mapping[str, object]:
    return _METADATA_ADAPTER.validate_python(value) if isinstance(value, dict) else MappingProxyType({})


def _spend_logs_metadata_with_key_and_team_defaults(
    user_api_key_dict: UserAPIKeyAuth, request_values: object
) -> object:
    """Team values are the defaults, the key's values replace them, and the request's own values win."""
    team_metadata: Final[object] = getattr(user_api_key_dict, "team_metadata", None)
    key_metadata: Final[object] = getattr(user_api_key_dict, "metadata", None)
    defaults: Final = {
        **_json_object(_json_object(team_metadata).get("spend_logs_metadata")),
        **_json_object(_json_object(key_metadata).get("spend_logs_metadata")),
    }
    merged: Final = {**defaults, **_json_object(request_values)}
    return merged if merged and isinstance(request_values, dict | None) else request_values


def get_passthrough_router_request_metadata(
    user_api_key_dict: UserAPIKeyAuth, request: Request | None = None
) -> Mapping[str, object]:
    """
    Build the request metadata carrying key-level spend attribution and the
    pre-call budget reservation for a router-model passthrough request.

    Router-model passthrough branches call ``allm_passthrough_route`` directly,
    bypassing ``add_litellm_data_to_request``. Without this metadata the cost
    callback cannot attribute spend to the calling key and never releases the
    budget reservation minted at auth time, so the shared spend counter drifts
    up until the key falsely trips ``BudgetExceededError``.

    The payload rides the ``litellm_metadata`` bucket, not ``metadata``: the
    router hop ``_ageneric_api_call_with_fallbacks`` canonicalises this call
    type into ``litellm_metadata``, and the cost callback reads spend
    attribution from that bucket while only backfilling ``user_api_key*`` keys
    from ``metadata``. Passing ``metadata=`` would silently drop the secondary
    attribution fields the helper sets (``agent_id``,
    ``user_api_end_user_max_budget``) before the callback ever sees them.
    """
    from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

    request_data: Final[dict[str, object]] = {  # mutable-ok: legacy enrichment writes this wrapper
        "litellm_metadata": {}
    }
    LiteLLMProxyRequestSetup.add_user_api_key_auth_to_request_metadata(
        data=request_data,
        user_api_key_dict=user_api_key_dict,
        _metadata_variable_name="litellm_metadata",
    )
    if request is not None:
        LiteLLMProxyRequestSetup.apply_authenticated_baggage_tags(request, request_data)
    metadata: Final = _METADATA_ADAPTER.validate_python(request_data["litellm_metadata"])
    spend_logs_metadata: Final = _spend_logs_metadata_with_key_and_team_defaults(
        user_api_key_dict,
        LiteLLMProxyRequestSetup.get_spend_logs_metadata_from_request_headers(request.headers)
        if request is not None
        else None,
    )
    ai_tool_tags: Final[object] = getattr(getattr(request, "state", None), "litellm_ai_tool_budget_tags", ())
    verified_tags: Final = _STR_TUPLE_ADAPTER.validate_python(ai_tool_tags if isinstance(ai_tool_tags, tuple) else ())
    existing_tags: Final = metadata.get("tags")
    return {
        **metadata,
        **({"spend_logs_metadata": spend_logs_metadata} if spend_logs_metadata is not None else {}),
        **(
            {
                "tags": [
                    *(_OBJECT_TUPLE_ADAPTER.validate_python(existing_tags) if isinstance(existing_tags, list) else ()),
                    *verified_tags,
                ]
            }
            if verified_tags
            else {}
        ),
        **LiteLLMProxyRequestSetup.get_tenant_logging_metadata(user_api_key_dict),
    }


async def llm_passthrough_factory_proxy_route(
    custom_llm_provider: str,
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Factory function for creating pass-through endpoints for LLM providers.
    """
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    provider_config: Final = ProviderConfigManager.get_provider_model_info(
        provider=LlmProviders(custom_llm_provider),
        model=None,
    )
    if provider_config is None:
        raise HTTPException(status_code=404, detail=f"Provider {custom_llm_provider} not found")

    base_target_url: Final = provider_config.get_api_base()

    if base_target_url is None:
        raise HTTPException(status_code=404, detail=f"Provider {custom_llm_provider} api base not found")

    encoded_endpoint = httpx.URL(endpoint).path

    # Ensure endpoint starts with '/' for proper URL construction
    if not encoded_endpoint.startswith("/"):
        encoded_endpoint = "/" + encoded_endpoint

    # Construct the full target URL using httpx, preserving any base path
    # prefix that the operator configured on base_target_url.
    base_url: Final = httpx.URL(base_target_url)
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, encoded_endpoint)
    )

    # Add or update query parameters
    provider_api_key: Final = passthrough_endpoint_router.get_credentials(
        custom_llm_provider=custom_llm_provider,
        region_name=None,
    )

    auth_headers: Final = provider_config.validate_environment(
        headers={},
        model="",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key=provider_api_key,
        api_base=base_target_url,
    )

    ## check for streaming
    is_streaming_request = False
    # anthropic is streaming when 'stream' = True is in the body
    if request.method == "POST":
        if "multipart/form-data" not in request.headers.get("content-type", ""):
            _request_body = await _json_request_body(request)
        else:
            _request_body = await get_form_data(request)

        if _request_body.get("stream"):
            is_streaming_request = True

    ## CREATE PASS-THROUGH
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(updated_url),
        custom_headers=auth_headers,
        is_streaming_request=is_streaming_request,
    )  # dynamically construct pass-through endpoint based on incoming path
    received_value: Final = await endpoint_func(
        request,
        fastapi_response,
        user_api_key_dict,
    )

    return received_value


_GEMINI_SINGLE_FILE_PATH: Final = re.compile(r"(?:^|/)files/([^/:]+)(?::download)?/?$")


@runtime_checkable
class _ProviderFileAccessGuard(Protocol):
    async def enforce_provider_file_access(self, file_id: str, user_api_key_dict: UserAPIKeyAuth) -> None: ...


@runtime_checkable
class _ProviderFileListGuard(Protocol):
    async def provider_file_ids_denied_to(
        self, file_ids: Sequence[str], user_api_key_dict: UserAPIKeyAuth
    ) -> Sequence[str]: ...


_GEMINI_FILE_LIST_PATH: Final = re.compile(r"(?:^|/)files/?$")

_JSON_VALUE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)


def _decoded_json(raw: bytes) -> JsonValue:
    try:
        return _JSON_VALUE.validate_json(raw)
    except ValidationError:
        return None


def _listed_file_ids(listed: JsonValue) -> tuple[str, ...]:
    if not isinstance(listed, dict):
        return ()
    return tuple(value for value in (listed.get("name"), listed.get("uri")) if isinstance(value, str))


def _iter_listed_file_ids(files: Sequence[JsonValue]) -> Iterator[str]:
    for listed in files:
        yield from _listed_file_ids(listed)


async def _without_files_denied_to_caller(
    response: object, guard: _ProviderFileListGuard, user_api_key_dict: UserAPIKeyAuth
) -> object:
    """A file the response gives no id for cannot be checked, so it is left out"""
    if not isinstance(response, Response) or response.status_code != 200:
        return response
    listing: Final = None if isinstance(response, StreamingResponse) else _decoded_json(bytes(response.body))
    if not isinstance(listing, dict):
        raise HTTPException(status_code=502, detail="The provider returned a file list that is not a JSON object")
    files: Final = listing.get("files")
    if not isinstance(files, list):
        return response
    denied: Final = frozenset(
        await guard.provider_file_ids_denied_to(tuple(_iter_listed_file_ids(files)), user_api_key_dict)
    )
    visible: Final = [listed for listed in files if (ids := _listed_file_ids(listed)) and denied.isdisjoint(ids)]
    if len(visible) == len(files):
        return response
    return Response(
        content=json.dumps({**listing, "files": visible}),
        status_code=response.status_code,
        headers={name: value for name, value in response.headers.items() if name.lower() != "content-length"},
    )


_METHOD_OVERRIDE_HEADERS: Final = ("x-http-method-override", "x-pass-x-http-method-override")


_MAX_PATH_DECODE_ROUNDS: Final = 8
_OVER_ENCODED_PATH_DETAIL: Final = "The request path is percent-encoded too many times"


def _fully_decoded_path(path: str) -> str | None:
    decoded: Final = reduce(lambda current, _: unquote(current), range(_MAX_PATH_DECODE_ROUNDS), path)
    return decoded if unquote(decoded) == decoded else None


def _gemini_methods(method: str, headers: Mapping[str, str]) -> frozenset[str]:
    return frozenset((method.upper(), *(headers.get(name, "").upper() for name in _METHOD_OVERRIDE_HEADERS)))


def _is_gemini_get_or_delete(method: str, headers: Mapping[str, str]) -> bool:
    return not _gemini_methods(method, headers).isdisjoint(("GET", "DELETE"))


def _gemini_passthrough_file_id(decoded_path: str) -> str | None:
    single_file: Final = _GEMINI_SINGLE_FILE_PATH.search(posixpath.normpath(f"/{decoded_path}".replace("\\", "/")))
    return single_file.group(1) if single_file is not None else None


def _is_gemini_file_list(decoded_path: str) -> bool:
    normalized: Final = posixpath.normpath(f"/{decoded_path}".replace("\\", "/"))
    return _GEMINI_FILE_LIST_PATH.search(normalized) is not None


async def _enforce_gemini_passthrough_file_ownership(
    request: Request, path: str, user_api_key_dict: UserAPIKeyAuth
) -> _ProviderFileListGuard | None:
    """Refuse a file the caller does not own, and return the guard to filter the response with when it lists files"""
    from litellm.proxy.proxy_server import proxy_logging_obj

    hook: Final = proxy_logging_obj.get_proxy_hook("managed_files")
    decoded_path: Final = _fully_decoded_path(path)
    is_single_file_method: Final = _is_gemini_get_or_delete(request.method, request.headers)
    if decoded_path is None:
        if is_single_file_method:
            raise HTTPException(status_code=400, detail=_OVER_ENCODED_PATH_DETAIL)
        return None
    file_id: Final = _gemini_passthrough_file_id(decoded_path) if is_single_file_method else None
    if file_id is not None and isinstance(hook, _ProviderFileAccessGuard):
        await hook.enforce_provider_file_access(file_id, user_api_key_dict)
    lists_files: Final = "GET" in _gemini_methods(request.method, request.headers) and _is_gemini_file_list(
        decoded_path
    )
    return hook if isinstance(hook, _ProviderFileListGuard) and lists_files else None


def _is_batch_create(method: str, path: str) -> bool | None:
    if method.upper() != "POST":
        return False
    decoded_path: Final = _fully_decoded_path(re.split("[?#]", path, 1)[0])
    if decoded_path is None:
        return None
    return "batches" in re.split(r"[/\\]", decoded_path.lower())


async def _enforce_batch_input_file_ownership(request: Request, path: str, user_api_key_dict: UserAPIKeyAuth) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    hook: Final = proxy_logging_obj.get_proxy_hook("managed_files")
    if not isinstance(hook, _ProviderFileAccessGuard):
        return
    is_batch_create: Final = _is_batch_create(request.method, path)
    if is_batch_create is None:
        raise HTTPException(status_code=400, detail=_OVER_ENCODED_PATH_DETAIL)
    if not is_batch_create:
        return
    body: Final = TypeAdapter(dict[str, object]).validate_python(await read_request_body(request))
    input_file_id: Final = body.get("input_file_id")
    if isinstance(input_file_id, str):
        await hook.enforce_provider_file_access(input_file_id, user_api_key_dict)


@router.api_route(
    "/gemini/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Google AI Studio Pass-through", "pass-through"],
)
async def gemini_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
):
    """
    [Docs](https://docs.litellm.ai/docs/pass_through/google_ai_studio)
    """
    ## CHECK FOR LITELLM API KEY IN THE QUERY PARAMS - ?..key=LITELLM_API_KEY
    google_ai_studio_api_key: Final = request.query_params.get("key") or request.headers.get("x-goog-api-key")

    user_api_key_dict: Final = await user_api_key_auth(request=request, api_key=f"Bearer {google_ai_studio_api_key}")

    base_target_url: Final = os.getenv("GEMINI_API_BASE") or "https://generativelanguage.googleapis.com"
    encoded_endpoint = httpx.URL(endpoint).path

    # Ensure endpoint starts with '/' for proper URL construction
    if not encoded_endpoint.startswith("/"):
        encoded_endpoint = "/" + encoded_endpoint

    # Construct the full target URL using httpx, preserving any base path
    # prefix that the operator configured on base_target_url.
    base_url: Final = httpx.URL(base_target_url)
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, encoded_endpoint)
    )
    file_list_guard: Final = await _enforce_gemini_passthrough_file_ownership(
        request, updated_url.path, user_api_key_dict
    )

    # Add or update query parameters
    gemini_api_key: Final[str | None] = passthrough_endpoint_router.get_credentials(
        custom_llm_provider="gemini",
        region_name=None,
    )
    if gemini_api_key is None:
        raise Exception(
            "Required 'GEMINI_API_KEY'/'GOOGLE_API_KEY' in environment to make pass-through calls to Google AI Studio."
        )
    # Merge query parameters, giving precedence to those in updated_url
    merged_params: Final = dict(request.query_params)
    merged_params.update({"key": gemini_api_key})

    ## check for streaming
    is_streaming_request = False
    if "stream" in str(updated_url):
        is_streaming_request = True

    ## CREATE PASS-THROUGH
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(updated_url),
        custom_llm_provider="gemini",
        is_streaming_request=is_streaming_request,
        query_params=merged_params,
        late_sse_framing=(
            GOOGLE_LATE_SSE_FRAMING if request.query_params.get("alt") == "sse" else OPENAI_LATE_SSE_FRAMING
        ),
    )  # dynamically construct pass-through endpoint based on incoming path
    received_value: Final = await endpoint_func(
        request,
        fastapi_response,
        user_api_key_dict,
    )

    if file_list_guard is None:
        return received_value
    return await _without_files_denied_to_caller(received_value, file_list_guard, user_api_key_dict)


@router.api_route(
    "/cohere/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Cohere Pass-through", "pass-through"],
)
async def cohere_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [Docs](https://docs.litellm.ai/docs/pass_through/cohere)
    """
    base_target_url: Final = os.getenv("COHERE_API_BASE") or "https://api.cohere.com"
    encoded_endpoint = httpx.URL(endpoint).path

    # Ensure endpoint starts with '/' for proper URL construction
    if not encoded_endpoint.startswith("/"):
        encoded_endpoint = "/" + encoded_endpoint

    # Construct the full target URL using httpx, preserving any base path
    # prefix that the operator configured on base_target_url.
    base_url: Final = httpx.URL(base_target_url)
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, encoded_endpoint)
    )

    # Add or update query parameters
    cohere_api_key: Final = passthrough_endpoint_router.get_credentials(
        custom_llm_provider="cohere",
        region_name=None,
    )

    ## check for streaming
    is_streaming_request = False
    if "stream" in str(updated_url):
        is_streaming_request = True

    ## CREATE PASS-THROUGH
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(updated_url),
        custom_headers={"Authorization": f"Bearer {cohere_api_key}"},
        is_streaming_request=is_streaming_request,
    )  # dynamically construct pass-through endpoint based on incoming path
    received_value: Final = await endpoint_func(
        request,
        fastapi_response,
        user_api_key_dict,
    )

    return received_value


def _fal_target(endpoint: str) -> httpx.URL:
    base_target_url: Final = fal_ai_queue_base()
    encoded_endpoint: Final = httpx.URL(endpoint).path
    normalized_endpoint: Final = encoded_endpoint if encoded_endpoint.startswith("/") else f"/{encoded_endpoint}"
    base_url: Final = httpx.URL(base_target_url)
    return base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, normalized_endpoint),
    )


def _fal_upstream_endpoint(target: httpx.URL) -> str:
    base_url: Final = httpx.URL(fal_ai_queue_base())
    base_path: Final = base_url.copy_with(path=base_url.path).raw_path.partition(b"?")[0].decode("ascii").strip("/")
    upstream_path: Final = target.raw_path.partition(b"?")[0].decode("ascii").lstrip("/")
    return upstream_path.removeprefix(f"{base_path}/") if base_path else upstream_path


@router.api_route(
    "/fal_ai/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Fal AI Pass-through", "pass-through"],
)
async def fal_ai_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    updated_url: Final = _fal_target(endpoint)
    fal_ai_api_key: Final = passthrough_endpoint_router.get_credentials(
        custom_llm_provider="fal_ai",
        region_name=None,
    )
    if fal_ai_api_key is None:
        raise HTTPException(
            status_code=401,
            detail="FAL_AI_API_KEY is not set and no fal_ai pass-through deployment credentials are configured",
        )
    upstream_endpoint: Final = _fal_upstream_endpoint(updated_url)
    if (
        "/requests/" not in upstream_endpoint
        and not fal_ai_passthrough_bills_from_result(upstream_endpoint)
        and fal_ai_passthrough_cost(upstream_endpoint, await read_request_body(request)) is None
    ):
        raise HTTPException(
            status_code=400,
            detail=f"fal_ai/{upstream_endpoint} has no pricing entry for this request; only priced Fal requests can be submitted through /fal_ai",
        )
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(updated_url),
        custom_headers={"Authorization": f"Key {fal_ai_api_key}"},
        custom_llm_provider="fal_ai",
        is_streaming_request=False,
    )
    return await endpoint_func(request, fastapi_response, user_api_key_dict)


@router.api_route(
    "/vllm/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["VLLM Pass-through", "pass-through"],
)
async def vllm_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [Docs](https://docs.litellm.ai/docs/pass_through/vllm)
    """
    from litellm.proxy.litellm_pre_call_utils import passthrough_request_headers
    from litellm.proxy.proxy_server import llm_router

    request_body: Final = await get_request_body(request)
    is_router_model: Final = is_passthrough_request_using_router_model(request_body, llm_router)
    is_streaming_request: Final = is_passthrough_request_streaming(request_body)
    if is_router_model and llm_router:
        _mark_a_relay_that_rewrites_the_path(request, endpoint, str(request_body.get("model")))
        is_json_request: Final = is_json_content_type(request.headers.get("content-type", ""))
        relay: Final = stream_usage_relay(
            endpoint=endpoint,
            request_body=request_body,
            general_settings=_proxy_general_settings(),
            supports_stream_options=lambda: model_deployments_support_stream_options(
                model=request_body.get("model"),
                llm_router=llm_router,
                team_id=user_api_key_dict.team_id,
            ),
        )
        try:
            result: Final = cast(
                httpx.Response,
                await llm_router.allm_passthrough_route(
                    model=request_body.get("model"),
                    method=request.method,
                    endpoint=endpoint,
                    request_query_params=request.query_params,
                    request_headers=await passthrough_request_headers(
                        request, BasePassthroughUtils.client_header_text(safe_get_request_headers(request))
                    ),
                    stream=is_streaming_request,
                    content=None,
                    data=None,
                    files=None,
                    json=(relay.body if is_json_request else None),
                    params=None,
                    headers=None,
                    cookies=None,
                    litellm_metadata=get_passthrough_router_request_metadata(user_api_key_dict, request),
                ),
            )
        except httpx.HTTPStatusError as upstream_error:
            if not is_provider_error(upstream_error):
                raise
            verbose_proxy_logger.warning(
                "vLLM pass-through relayed status %s from the deployment for %s",
                upstream_error.response.status_code,
                endpoint,
            )
            return await _relay_upstream_response(upstream_error.response)

        if is_streaming_request:
            upstream_bytes: Final = _relay_response_bytes(result)
            return StreamingResponse(
                content=(
                    without_injected_usage_frames(upstream_bytes)
                    if relay.strips_usage and is_json_request
                    else upstream_bytes
                ),
                status_code=result.status_code,
                headers=HttpPassThroughEndpointHelpers.get_response_headers(
                    headers=result.headers,
                    custom_headers=None,
                ),
            )

        content: Final = await result.aread()
        return Response(
            content=content,
            status_code=result.status_code,
            headers=HttpPassThroughEndpointHelpers.get_response_headers(
                headers=result.headers,
                custom_headers=None,
            ),
        )

    return await llm_passthrough_factory_proxy_route(
        endpoint=endpoint_under_api_base(endpoint, get_secret_str("VLLM_API_BASE")),
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        custom_llm_provider="vllm",
    )


@router.api_route(
    "/mistral/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Mistral Pass-through", "pass-through"],
)
async def mistral_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [Docs](https://docs.litellm.ai/docs/pass_through/mistral)
    """
    base_target_url: Final = os.getenv("MISTRAL_API_BASE") or "https://api.mistral.ai"
    encoded_endpoint = httpx.URL(endpoint).path

    # Ensure endpoint starts with '/' for proper URL construction
    if not encoded_endpoint.startswith("/"):
        encoded_endpoint = "/" + encoded_endpoint

    # Construct the full target URL using httpx, preserving any base path
    # prefix that the operator configured on base_target_url.
    base_url: Final = httpx.URL(base_target_url)
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, encoded_endpoint)
    )

    # Add or update query parameters
    mistral_api_key: Final = passthrough_endpoint_router.get_credentials(
        custom_llm_provider="mistral",
        region_name=None,
    )

    ## check for streaming
    is_streaming_request: Final = await is_streaming_request_fn(request)

    ## CREATE PASS-THROUGH
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(updated_url),
        custom_headers={"Authorization": f"Bearer {mistral_api_key}"},
        is_streaming_request=is_streaming_request,
    )  # dynamically construct pass-through endpoint based on incoming path
    received_value: Final = await endpoint_func(
        request,
        fastapi_response,
        user_api_key_dict,
    )

    return received_value


_EU_JEV_DECISION_REQUEST_BODY: Final = inline_request_body(
    EuJevDecisionRequest,
    {
        "model": "eu-jeff-latest",
        "state": "I was charged twice. Can I get a refund?",
        "questions": {
            "team": {
                "type": "choice",
                "instructions": "Which team should handle this?",
                "criteria": {"billing": "Payments, invoices, and refunds", "support": "Technical issues and bugs"},
            },
            "is_refund_request": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
            "frustration": {
                "type": "score",
                "instructions": "How frustrated is the customer?",
                "criteria": ["calm", "mildly annoyed", "angry"],
            },
        },
    },
)


eu_jev_router: Final = APIRouter(route_class=YieldsToConfiguredPassThroughRoute)


@eu_jev_router.post(
    "/eu_jev/v1/systemone",
    tags=["eu/jev Pass-through", "pass-through"],
    responses={200: {"model": EuJevDecisionResponse}},
    openapi_extra={"requestBody": _EU_JEV_DECISION_REQUEST_BODY},
)
async def eu_jev_proxy_route(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    """
    Forward a request to eu/jev, an EU-hosted decision API, with `EU_JEV_API_KEY`.

    `POST /eu_jev/v1/systemone` sends a `state` and one to eight named `questions` (`choice`, `noul` or `score`)
    and returns one answer per question name, with spend booked from the reported `usage`. `custom_body` and
    `stream` are rejected with a 400. A pass-through endpoint configured at this path keeps serving it.

    [Docs](https://docs.litellm.ai/docs/pass_through/eu_jev)
    """
    body: Final = TypeAdapter(dict[str, object]).validate_python(await read_request_body(request))
    if "custom_body" in body:
        raise HTTPException(status_code=400, detail="custom_body is not supported for eu_jev requests")
    if body.get("stream"):
        raise HTTPException(status_code=400, detail="Streaming is not supported for eu_jev requests")
    eu_jev_credentials: Final = passthrough_endpoint_router.get_proxy_wide_credentials(custom_llm_provider="eu_jev")
    if eu_jev_credentials is None:
        raise HTTPException(status_code=503, detail="eu_jev is not configured, set EU_JEV_API_KEY on the proxy")
    base_url: Final = httpx.URL(
        (eu_jev_credentials.api_base or get_secret_str("EU_JEV_API_BASE") or "https://eu-jev.com")
        .rstrip("/")
        .removesuffix("/v1")
    )
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, "/v1/systemone"),
    )
    endpoint_func: Final = create_pass_through_route(
        endpoint="v1/systemone",
        target=str(updated_url),
        custom_headers={
            "Authorization": f"Bearer {eu_jev_credentials.api_key}",
            "Content-Type": "application/json",
        },
        custom_llm_provider="eu_jev",
        is_streaming_request=False,
    )
    return TypeAdapter(Response, config=ConfigDict(arbitrary_types_allowed=True)).validate_python(
        await endpoint_func(request, fastapi_response, user_api_key_dict)
    )


router.include_router(eu_jev_router)


@router.post(
    "/laya/v1/systemone",
    tags=["Laya Pass-through", "pass-through"],
)
async def laya_proxy_route(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    return await _oss_decision_proxy_route("laya", request, fastapi_response, user_api_key_dict)


@router.post("/bespoke/v1/systemone", tags=["Bespoke Nimble Pass-through", "pass-through"])
async def bespoke_proxy_route(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    return await _oss_decision_proxy_route("bespoke", request, fastapi_response, user_api_key_dict)


async def _oss_decision_proxy_route(
    provider: OssDecisionProvider, request: Request, fastapi_response: Response, user_api_key_dict: UserAPIKeyAuth
) -> Response:
    body: Final = TypeAdapter(dict[str, object]).validate_python(await read_request_body(request))
    try:
        _ = validate_oss_request(provider, body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    try:
        connection: Final = oss_connection(provider)
    except ValueError as exc:
        raise HTTPException(
            status_code=503, detail=f"{provider} server is not configured correctly; check {provider.upper()}_API_BASE"
        ) from exc
    base_url: Final = httpx.URL(connection.api_base)
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, "/v1/systemone"),
    )
    authorization: Final[Mapping[str, str]] = (
        MappingProxyType({"Authorization": f"Bearer {connection.api_key}"})
        if connection.api_key
        else MappingProxyType({})
    )
    endpoint_func: Final = create_pass_through_route(
        endpoint="v1/systemone",
        target=str(updated_url),
        custom_headers=MappingProxyType({**authorization, "Content-Type": "application/json"}),
        custom_llm_provider=provider,
        is_streaming_request=False,
    )
    return TypeAdapter(Response, config=ConfigDict(arbitrary_types_allowed=True)).validate_python(
        await endpoint_func(request, fastapi_response, user_api_key_dict)
    )


@router.api_route(
    "/openrouter/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["OpenRouter Pass-through", "pass-through"],
)
async def openrouter_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    base_target_url: Final = get_secret_str("OPENROUTER_API_BASE") or "https://openrouter.ai/api/v1"
    api_root: Final = base_target_url.removesuffix("/").removesuffix("/v1")
    encoded_endpoint: Final = httpx.URL(endpoint).path
    normalized_endpoint: Final = encoded_endpoint if encoded_endpoint.startswith("/") else f"/{encoded_endpoint}"
    base_url: Final = httpx.URL(api_root)
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, normalized_endpoint),
    )
    openrouter_api_key: Final = passthrough_endpoint_router.get_credentials(
        custom_llm_provider="openrouter",
        region_name=None,
    )
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(updated_url),
        custom_headers={
            "Authorization": f"Bearer {openrouter_api_key}",
            "Content-Type": "application/json",
        },
        custom_llm_provider="openrouter",
        is_streaming_request=False,
    )
    return await endpoint_func(request, fastapi_response, user_api_key_dict)


def _milvus_upstream(
    provider_config: BaseVectorStoreConfig, endpoint: str, litellm_params: Mapping[str, object]
) -> tuple[httpx.URL, Mapping[str, str]] | None:
    base_target_url: Final = provider_config.get_complete_url(
        api_base=_optional_str(litellm_params.get("api_base")), litellm_params=dict(litellm_params)
    )
    if base_target_url is None:
        return None
    endpoint_path: Final = httpx.URL(endpoint).path
    encoded_endpoint: Final = endpoint_path if endpoint_path.startswith("/") else "/" + endpoint_path
    base_url: Final = httpx.URL(base_target_url)
    auth_credentials: Final = _AUTH_CREDENTIALS.validate_python(
        provider_config.get_auth_credentials(litellm_params=dict(litellm_params))  # pyright: ignore[reportUnknownMemberType]  # provider interface still accepts an untyped parameter dict
    )
    return (
        base_url.copy_with(path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, encoded_endpoint)),
        auth_credentials.get("headers", {}),
    )


async def _milvus_fallback_request(
    provider_config: BaseVectorStoreConfig, endpoint: str, target: VectorStoreTarget, request: httpx.Request
) -> httpx.Request:
    upstream: Final = _milvus_upstream(provider_config, endpoint, with_named_credential(target.params))
    if upstream is None:
        raise ValueError(f"api_base not found in vector store configuration for {target.store_id}")
    return retargeted_request(request, *upstream)


@router.api_route(
    "/milvus/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Milvus Pass-through", "pass-through"],
)
async def milvus_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Enable using Milvus `/vectors` endpoint as a pass-through endpoint.
    """

    provider_config: Final = ProviderConfigManager.get_provider_vector_stores_config(provider=LlmProviders.MILVUS)
    if not provider_config:
        raise HTTPException(
            status_code=500,
            detail="Unable to find Milvus vector store config.",
        )

    # check if managed vector store index is used
    request_body: Final = await get_request_body(request)

    # check collectionName
    _raw_collection_name: Final = request_body.get("collectionName")
    if _raw_collection_name is not None and not isinstance(_raw_collection_name, str):
        raise HTTPException(
            status_code=400,
            detail=f"collectionName must be a string. Got {type(_raw_collection_name).__name__}",
        )
    collection_name: str | None = _raw_collection_name  # rebind-ok: locally scoped conversion
    if not collection_name:
        raise HTTPException(
            status_code=400,
            detail=f"Collection name is required. Got {request_body}",
        )

    collection_lookup: Final = await lookup_vector_store_index(collection_name)
    if collection_lookup == "unknown":
        raise _unreadable_vector_store_index(collection_name)
    if collection_lookup == "unmanaged":
        raise HTTPException(
            status_code=400,
            detail=f"Collection {collection_name} is not a litellm managed vector store index. Only litellm managed vector store indexes are supported.",
        )

    is_allowed_to_call_vector_store_endpoint(
        index_name=collection_name,
        provider=LlmProviders.MILVUS,
        request=request,
        user_api_key_dict=user_api_key_dict,
    )
    # get the vector store name from index registry

    index_object: Final = (
        (litellm.vector_store_index_registry.get_vector_store_index_by_name(vector_store_index_name=collection_name))
        if litellm.vector_store_index_registry is not None
        else None
    )
    if index_object is None:
        raise Exception(f"Vector store index not found for {collection_name}")

    vector_store_name: Final = index_object.litellm_params.vector_store_name
    vector_store_index: Final = index_object.litellm_params.vector_store_index

    request_body["collectionName"] = vector_store_index

    # Update the request object with the modified collection name
    safe_set_request_parsed_body(request, request_body)

    vector_store: Final = await get_vector_store_with_read_through(vector_store_name)
    if vector_store is None:
        raise Exception(f"Vector store not found for {vector_store_name}")
    await assert_user_can_access_vector_store(
        vector_store=vector_store,
        user_api_key_dict=user_api_key_dict,
    )
    if (request.method, endpoint.strip("/")) == ("POST", "v2/vectordb/entities/search"):
        await set_passthrough_fallback_plan(
            request,
            vector_store,
            user_api_key_dict,
            provider="milvus",
            build_request=partial(_milvus_fallback_request, provider_config, endpoint),
        )
    litellm_params = vector_store.get("litellm_params") or {}
    upstream: Final = _milvus_upstream(provider_config, endpoint, litellm_params)
    if upstream is None:
        raise Exception(f"api_base not found in vector store configuration for {vector_store_name}")
    updated_url, extra_headers = upstream
    ## CREATE PASS-THROUGH
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(updated_url),
        custom_headers=extra_headers,
    )  # dynamically construct pass-through endpoint based on incoming path
    received_value: Final = await endpoint_func(
        request,
        fastapi_response,
        user_api_key_dict,
    )

    return received_value


async def _registered_vector_store_index(index_name: str) -> LiteLLM_ManagedVectorStoreIndex:
    index_lookup: Final = await lookup_vector_store_index(index_name)
    if index_lookup == "unknown":
        raise _unreadable_vector_store_index(index_name)
    registry: Final = litellm.vector_store_index_registry if index_lookup == "managed" else None
    index_object: Final = registry.get_vector_store_index_by_name(index_name) if registry is not None else None
    if index_object is None:
        raise HTTPException(
            status_code=400,
            detail=f"Index {index_name} is not a litellm managed vector store index. "
            "Only litellm managed vector store indexes are supported.",
        )
    return index_object


async def _opensearch_store_params(
    index_object: LiteLLM_ManagedVectorStoreIndex, user_api_key_dict: UserAPIKeyAuth
) -> tuple[Mapping[str, object], LiteLLM_ManagedVectorStore]:
    store_name: Final = index_object.litellm_params.vector_store_name
    registry: Final = (
        litellm.vector_store_registry if await get_vector_store_with_read_through(store_name) is not None else None
    )
    named_stores: Final = tuple(
        store
        for store in (registry.vector_stores if registry is not None else ())
        if store.get("vector_store_name") == store_name
    )
    if len(named_stores) > 1:
        raise HTTPException(
            status_code=400,
            detail=f"{len(named_stores)} vector stores are named {store_name}, so LiteLLM cannot tell which one "
            f"index {index_object.index_name} is on. Give each vector store a unique name.",
        )
    if not named_stores:
        raise HTTPException(
            status_code=400,
            detail=f"Vector store {store_name} of index {index_object.index_name} is not registered.",
        )
    vector_store: Final = named_stores[0]
    params: Final = with_named_credential(
        build_request_data_from_managed_vector_store(normalize_litellm_params(vector_store))
    )
    provider: Final = params.get("custom_llm_provider")
    if not isinstance(provider, str) or provider.split("/", 1)[0] != LlmProviders.OPENSEARCH.value:
        raise HTTPException(
            status_code=400,
            detail=f"Index {index_object.index_name} is on vector store {store_name}, "
            "which is not an OpenSearch vector store.",
        )
    await assert_user_can_access_vector_store(vector_store=vector_store, user_api_key_dict=user_api_key_dict)
    return params, vector_store


def _content_type(headers: Mapping[str, str]) -> str | None:
    return headers.get("content-type")


async def _opensearch_fallback_request(
    api: tuple[str, ...],
    operation: IndexOperation | None,
    provider_index: str,
    can_read: bool,
    target: VectorStoreTarget,
    request: httpx.Request,
) -> httpx.Request | IndexRefusal:
    from litellm.llms.opensearch.vector_stores.index_passthrough import (
        IndexPath,
        IndexRefusal,
        prepare_index_request,
    )
    from litellm.llms.opensearch.vector_stores.transformation import OpenSearchIndexAWS, OpenSearchVectorStoreConfig

    prepared: Final = await prepare_index_request(
        config=OpenSearchVectorStoreConfig(aws=OpenSearchIndexAWS()),
        method=request.method,
        path=IndexPath(provider_index, api),
        operation=operation,
        provider_index=provider_index,
        content_type=_content_type(request.headers),
        query=tuple(request.url.params.multi_items()),
        body=request.content,
        store_params=with_named_credential(target.params),
        can_read=can_read,
    )
    if isinstance(prepared, IndexRefusal):
        return prepared
    return httpx.Request(
        request.method, prepared.url, headers=prepared.headers, content=prepared.body, extensions=request.extensions
    )


@router.api_route(
    "/opensearch/{endpoint:path}",
    methods=["GET", "HEAD", "POST", "PUT", "DELETE", "PATCH"],
    tags=["OpenSearch Pass-through", "pass-through"],
    openapi_extra={
        "requestBody": {
            "required": False,
            "content": {
                "application/json": {"schema": {"type": "object", "additionalProperties": True}},
                "application/x-ndjson": {"schema": {"type": "string"}},
            },
        }
    },
    responses={
        200: {
            "description": "OpenSearch's response, unmodified",
            "content": {"application/json": {"schema": {"type": "object", "additionalProperties": True}}},
        }
    },
)
async def opensearch_proxy_route(  # noqa: ANN201  # returns create_pass_through_route's untyped handler result
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    Call an OpenSearch index through the proxy, e.g. `POST /opensearch/<index>/_search`.

    `<index>` is a LiteLLM vector store index on an OpenSearch vector store. The key or its team needs `read` or
    `write` on it in `allowed_vector_store_indexes`, and LiteLLM signs the call with the vector store's AWS identity.
    """
    from litellm.llms.opensearch.vector_stores.index_passthrough import (
        IndexRefusal,
        index_operation,
        parse_index_path,
        prepare_index_request,
    )
    from litellm.llms.opensearch.vector_stores.transformation import OpenSearchIndexAWS, OpenSearchVectorStoreConfig

    path: Final = parse_index_path(endpoint)
    if isinstance(path, IndexRefusal):
        raise HTTPException(status_code=path.status_code, detail=path.message)
    operation: Final = index_operation(request.method, path.api)
    assert_vector_store_index_access(
        user_api_key_dict, path.index_name, operation.permission if operation is not None else None
    )
    index_object: Final = await _registered_vector_store_index(path.index_name)
    store_params, vector_store = await _opensearch_store_params(index_object, user_api_key_dict)
    provider_index: Final = index_object.litellm_params.vector_store_index
    can_read: Final = has_vector_store_index_access(user_api_key_dict, path.index_name, "read")
    if operation is not None and operation.api == "_search":
        await set_passthrough_fallback_plan(
            request,
            vector_store,
            user_api_key_dict,
            provider="opensearch",
            build_request=partial(_opensearch_fallback_request, path.api, operation, provider_index, can_read),
        )
    prepared: Final = await prepare_index_request(
        config=OpenSearchVectorStoreConfig(aws=OpenSearchIndexAWS()),
        method=request.method,
        path=path,
        operation=operation,
        provider_index=provider_index,
        content_type=request.headers.get("content-type"),
        query=tuple(request.query_params.multi_items()),
        body=await request.body(),
        store_params=store_params,
        can_read=can_read,
    )
    if isinstance(prepared, IndexRefusal):
        raise HTTPException(status_code=prepared.status_code, detail=prepared.message)
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=prepared.url,
        custom_headers=prepared.headers,
        custom_llm_provider=LlmProviders.OPENSEARCH.value,
        keep_target_query=True,
        upstream_headers_filter=lambda _forwarded: prepared.headers,
    )
    setattr(request.state, LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY, prepared.body)
    setattr(request.state, LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY, {})
    safe_set_request_parsed_body(request, {})
    return await endpoint_func(request, fastapi_response, user_api_key_dict)


async def is_streaming_request_fn(request: Request) -> bool:
    if request.method == "POST":
        content_type: Final = request.headers.get("content-type", None)
        if content_type and "multipart/form-data" in content_type:
            _request_body = await get_form_data(request)
        else:
            _request_body = await read_request_body(request)  # rebind-ok: pre-existing rebinding on a rename-only line
        return is_passthrough_request_streaming(_request_body)
    return False


@router.api_route(
    "/anthropic/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Anthropic Pass-through", "pass-through"],
)
async def anthropic_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    [Docs](https://docs.litellm.ai/docs/pass_through/anthropic_completion)
    """
    if endpoint.split("/", 1)[0] == "claude-code":
        from litellm.proxy.credential_endpoints.claude_code import relay_claude_code

        return await relay_claude_code(endpoint, request, user_api_key_dict)
    base_target_url = anthropic_pass_through_api_base()
    encoded_endpoint = httpx.URL(endpoint).path

    # Ensure endpoint starts with '/' for proper URL construction
    if not encoded_endpoint.startswith("/"):
        encoded_endpoint = "/" + encoded_endpoint

    # Construct the full target URL using httpx, preserving any base path
    # prefix that the operator configured on base_target_url.
    base_url: Final = httpx.URL(base_target_url)
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, encoded_endpoint)
    )

    # Add or update query parameters
    ## check for streaming
    is_streaming_request: Final = await is_streaming_request_fn(request)

    from litellm.proxy.proxy_server import llm_router

    setattr(
        request.state,
        LITELLM_PASS_THROUGH_DEPLOYMENT_PRICING_STATE_KEY,
        DeploymentPricingResolver(
            resolve=partial(anthropic_deployment_pricing_model_info, llm_router, team_id=user_api_key_dict.team_id)
        ),
    )

    ## CREATE PASS-THROUGH
    auth_header: Final = await anthropic_route_auth_header()
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(updated_url),
        custom_headers=await _upstream_headers_for_anthropic_route(request, user_api_key_dict, auth_header),
        is_streaming_request=is_streaming_request,
    )  # dynamically construct pass-through endpoint based on incoming path
    received_value: Final = await endpoint_func(
        request,
        fastapi_response,
        user_api_key_dict,
    )

    return received_value


# Bedrock endpoint actions - consolidated list used for model extraction and streaming detection
BEDROCK_ENDPOINT_ACTIONS: Final = {
    "invoke",
    "invoke-with-response-stream",
    "converse",
    "converse-stream",
    "count_tokens",
    "count-tokens",
}


def is_bedrock_count_tokens_endpoint(endpoint: str) -> bool:
    return "count_tokens" in endpoint or "count-tokens" in endpoint


def extract_model_from_bedrock_endpoint(endpoint: str) -> str:
    """
    Extract model name from Bedrock endpoint path.

    Handles model names with slashes (e.g., aws/anthropic/bedrock-claude-3-5-sonnet-v1)
    by finding the action in the endpoint and extracting everything between "model" and the action.

    Args:
        endpoint: The endpoint path (e.g., "/model/aws/anthropic/model-name/invoke" or "v2/model/model-name/invoke")

    Returns:
        The extracted model name (e.g., "aws/anthropic/model-name" or "model-name")

    Raises:
        ValueError: If model cannot be extracted from endpoint
    """
    try:
        endpoint_parts: Final = endpoint.split("/")

        if "application-inference-profile" in endpoint:
            # Format: model/application-inference-profile/{profile-id}/{action}
            return "/".join(endpoint_parts[1:3])

        # Format: model/{modelId}/{action} or v2/model/{modelId}/{action}
        # Find the index of "model" in the endpoint parts
        model_index = None
        for idx, part in enumerate(endpoint_parts):
            if part == "model":
                model_index = idx
                break

        # If "model" keyword not found, try to extract model from the endpoint
        # by finding the action and taking everything before it
        if model_index is None:
            # Find the index of the action in the endpoint parts
            action_index = None
            for idx, part in enumerate(endpoint_parts):
                if part in BEDROCK_ENDPOINT_ACTIONS:
                    action_index = idx
                    break

            if action_index is not None and action_index > 1:
                # Join all parts before the action (excluding empty strings)
                model_parts = [p for p in endpoint_parts[1:action_index] if p]
                if model_parts:
                    return "/".join(model_parts)

            raise ValueError(
                f"'model' keyword not found and unable to extract model from endpoint. Expected format: /model/{{modelId}}/{{action}}. Got: {endpoint}"
            )

        # Find the index of the action in the endpoint parts
        action_index = None
        for idx, part in enumerate(endpoint_parts):
            if part in BEDROCK_ENDPOINT_ACTIONS:
                action_index = idx
                break

        if action_index is not None and action_index > model_index + 1:
            # Join all parts between "model" and the action (excluding "model" itself)
            return "/".join(endpoint_parts[model_index + 1 : action_index])

        # Fallback to taking everything after "model" if no action found
        model_parts = [p for p in endpoint_parts[model_index + 1 :] if p]
        if model_parts:
            return "/".join(model_parts)

        raise ValueError(
            f"No model ID found after 'model' keyword. Expected format: /model/{{modelId}}/{{action}}. Got: {endpoint}"
        )

    except ValueError:
        # Re-raise ValueError as-is
        raise
    except Exception as e:
        raise ValueError(
            f"Model missing from endpoint. Expected format: /model/{{modelId}}/{{action}}. Got: {endpoint}"
        ) from e


_extract_model_from_bedrock_endpoint: Final = extract_model_from_bedrock_endpoint


def _guardrail_refusal_status(error: Exception) -> int | None:
    """The status a guardrail blocked the request with. None for a request check that answers with the same 400, 403
    or 422, for a guardrail that failed closed because it could not get a verdict, and for a guardrail block raised
    with a plain-string detail.

    Guardrail hooks stamp ``guardrail_name`` onto the dict detail of an HTTPException they raise."""
    match error:
        case HTTPException():
            detail: Final[object] = error.detail
            stamped: Final = isinstance(detail, dict) and "guardrail_name" in detail
            return error.status_code if stamped and is_guardrail_intervention(error) else None
        case GuardrailRaisedException(blocked_content=True) | BlockedPiiEntityError():
            return error.status_code
        case _:
            return None


def _aws_error_type(error: Exception, handled: ProxyException) -> str | None:
    """The AWS error type to answer the handled error with: ValidationException for a guardrail block, else the type
    the error carried, as LiteLLM's own Bedrock request checks set it. None when the shared handler changed the
    guardrail block's status."""
    refusal_status: Final = _guardrail_refusal_status(error)
    if refusal_status is not None:
        return "ValidationException" if str(refusal_status) == handled.code else None
    return next((value for name, value in handled.headers.items() if name.lower() == AWS_ERROR_TYPE_HEADER), None)


def _bedrock_error_response(error: Exception, handled: HTTPException) -> Response | None:
    """Bedrock's own error response, for an error Bedrock answered the passthrough request with an AWS error
    type."""
    if not isinstance(error, httpx.HTTPStatusError) or not is_provider_error(error):
        return None
    upstream: Final = error.response
    if AWS_ERROR_TYPE_HEADER not in upstream.headers:
        return None
    passed_through: Final = {
        name: upstream.headers[name] for name in (AWS_ERROR_TYPE_HEADER, "content-type") if name in upstream.headers
    }
    return Response(
        content=upstream.content,
        status_code=upstream.status_code,
        headers={**(handled.headers or {}), **passed_through},
    )


async def bedrock_passthrough_error_response(
    processor: ProxyBaseLLMRequestProcessing,
    error: Exception,
    user_api_key_dict: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLoggingType,
) -> Response:
    """Run the shared error handling for a Bedrock passthrough request, then answer a guardrail block, an error
    Bedrock returned, or an error carrying an AWS error type the way Bedrock does, so an AWS SDK reads its code and
    message. Anything else is raised as the shared handler raises it."""
    try:
        await processor.handle_llm_api_exception(
            e=error,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
        )
    except HTTPException as handled:
        response: Final = _bedrock_error_response(error, handled)
        if response is None:
            raise
        return response
    except ProxyException as handled:
        aws_error_type: Final = _aws_error_type(error, handled)
        if aws_error_type is not None:
            raise AwsErrorTypeProxyException(handled, aws_error_type) from handled
        raise


async def _bedrock_pass_through_headers(request: Request) -> Mapping[str, str]:
    from litellm.proxy.litellm_pre_call_utils import filter_iap_provider_headers, without_credential_headers
    from litellm.proxy.proxy_server import general_settings_view

    headers: Final = without_credential_headers(
        BasePassthroughUtils.client_header_text(BasePassthroughUtils.pass_through_prefixed_headers(request.headers))
    )
    return await filter_iap_provider_headers(request, headers, general_settings_view())


async def handle_bedrock_passthrough_router_model(
    model: str,
    endpoint: str,
    request: Request,
    request_body: Mapping[str, object],
    llm_router: litellm.Router,
    user_api_key_dict: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLoggingType,
    general_settings: dict,
    proxy_config: ProxyConfig,
    select_data_generator: Callable[..., object],
    user_model: str | None,
    user_temperature: float | None,
    user_request_timeout: float | None,
    user_max_tokens: int | None,
    user_api_base: str | None,
    version: str | None,
) -> Response | StreamingResponse:
    """
    Handle Bedrock passthrough for router models (models defined in config.yaml).

    Uses the same common processing path as non-router models to ensure
    metadata and hooks are properly initialized.

    Args:
        model: The router model name (e.g., "aws/anthropic/bedrock-claude-3-5-sonnet-v1")
        endpoint: The Bedrock endpoint path (e.g., "/model/{modelId}/invoke")
        request: The FastAPI request object
        request_body: The parsed request body
        llm_router: The LiteLLM router instance
        user_api_key_dict: The user API key authentication dictionary
        (additional args for common processing)

    Returns:
        Response or StreamingResponse depending on endpoint type
    """
    from fastapi import Response as FastAPIResponse

    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    # Detect streaming based on endpoint
    is_streaming: Final = is_bedrock_streaming_endpoint(endpoint)

    verbose_proxy_logger.debug(
        "Bedrock router passthrough: model='%s', endpoint='%s', streaming=%s", model, endpoint, is_streaming
    )

    # Use the common processing path (same as non-router models)
    # This ensures all metadata, hooks, and logging are properly initialized
    bedrock_payload: Final[dict[str, object]] = {
        "model": model,
        "method": request.method,
        "endpoint": endpoint,
        "data": request_body,
        "custom_llm_provider": "bedrock",
        "request_headers": await _bedrock_pass_through_headers(request),
    }
    data: Final[dict[str, object]] = guardrail_request_data_with_streaming(
        MappingProxyType(bedrock_payload),
        is_streaming=is_streaming,
    )
    base_llm_response_processor: Final = ProxyBaseLLMRequestProcessing(data=data)

    # Use the common passthrough processing to handle metadata and hooks
    # This also handles all response formatting (streaming/non-streaming) and exceptions
    try:
        result: Final = await base_llm_response_processor.base_passthrough_process_llm_request(
            request=request,
            fastapi_response=FastAPIResponse(),
            user_api_key_dict=user_api_key_dict,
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
        return result
    except Exception as e:
        return await bedrock_passthrough_error_response(
            base_llm_response_processor, e, user_api_key_dict, proxy_logging_obj
        )


_ROUTING_CAPACITY_MISSES: Final = (RouterRateLimitError, litellm.RateLimitError)


async def handle_bedrock_count_tokens(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth,
    request_body: dict[str, object],
) -> Mapping[str, object]:
    """
    Handle AWS Bedrock CountTokens API requests.

    This function processes count_tokens endpoints like:
    - /v1/messages/count_tokens
    - /v1/messages/count-tokens
    """
    litellm_call_id: Final = resolve_litellm_call_id(request.headers.get(LITELLM_CALL_ID_HEADER))
    return await answered_with_litellm_call_id(
        _bedrock_count_tokens(request, user_api_key_dict, request_body, litellm_call_id),
        litellm_call_id,
        request,
        fastapi_response,
    )


async def _bedrock_count_tokens(
    request: Request, user_api_key_dict: UserAPIKeyAuth, request_body: dict[str, object], litellm_call_id: str
) -> Mapping[str, object]:
    from litellm.llms.bedrock.common_utils import (
        BedrockError,
        get_bedrock_base_model,
        is_bedrock_mantle_model,
        split_bedrock_region_path,
    )
    from litellm.llms.bedrock.count_tokens.handler import (
        BedrockCountTokensHandler,
        BedrockCountTokensRequestError,
        is_caller_refusal,
    )
    from litellm.llms.bedrock.count_tokens.mantle_handler import BedrockMantleCountTokensHandler
    from litellm.llms.bedrock_mantle.common_utils import is_mantle_claude_model
    from litellm.proxy.litellm_pre_call_utils import request_routing_metadata
    from litellm.proxy.proxy_server import route_count

    try:
        # Extract model from request body
        model: Final = _optional_str(request_body.get("model"))
        if not model:
            raise rejected_token_count(
                HTTPException(status_code=400, detail={"error": "Model is required in request body"}),
                litellm_call_id,
                None,
            )

        route: Final = await route_count(
            model, None, user_api_key_dict, request_routing_metadata(request, request_body, user_api_key_dict)
        )
        deployment: Final = route.usable_deployment()
        if route.miss is not None and (deployment is None or not isinstance(route.miss, _ROUTING_CAPACITY_MISSES)):
            raise rejected_token_count(
                HTTPException(
                    status_code=int(proxy_exception_status_code(str(route.miss), "400")),
                    detail={"error": str(route.miss)},
                ),
                litellm_call_id,
                model,
            )
        model_litellm_params: Final = as_str_mapping(None if deployment is None else deployment.get("litellm_params"))
        deployment_model: Final = None if model_litellm_params is None else model_litellm_params.get("model")
        resolved_model: Final = deployment_model if isinstance(deployment_model, str) else model
        # Copy all litellm_params - BaseAWSLLM will handle AWS credential discovery
        litellm_params: Final = {
            **{
                key: value
                for key, value in (model_litellm_params or {}).items()
                if key not in ("user_api_key_dict", "metadata", "litellm_metadata")
            },
            "user_api_key_dict": user_api_key_dict,
            "litellm_metadata": get_passthrough_router_request_metadata(user_api_key_dict),
        }

        verbose_proxy_logger.debug("Count tokens litellm_params: %s", litellm_params)
        verbose_proxy_logger.debug("Resolved model: %s", resolved_model)

        mantle_count: Final = (
            is_bedrock_mantle_model(resolved_model)
            and is_mantle_claude_model(resolved_model)
            and isinstance(request_body.get("messages"), list)
            and not (litellm_params.get("api_base") or litellm_params.get("aws_bedrock_runtime_endpoint"))
        )
        counted_model: Final = resolved_model.removeprefix("bedrock_mantle/") if mantle_count else resolved_model
        path_region, _ = split_bedrock_region_path(counted_model)
        mantle_params: Final = (
            {**litellm_params, "aws_region_name": path_region}
            if path_region is not None and litellm_params.get("aws_region_name") is None
            else litellm_params
        )
        counted: Final = (
            BedrockMantleCountTokensHandler().handle_count_tokens_request(
                request_data=request_body,
                litellm_params=mantle_params,
                resolved_model=get_bedrock_base_model(counted_model),
            )
            if mantle_count
            else BedrockCountTokensHandler().handle_count_tokens_request(
                request_data=request_body,
                litellm_params=litellm_params,
                resolved_model=resolved_model,
            )
        )
        return await logged_provider_token_count(
            counted,
            litellm_call_id=litellm_call_id,
            request_model=model,
            model_id=deployment_model_id(deployment),
            model_used=partial(BedrockCountTokensHandler.count_tokens_model_id, counted_model),
        )

    except BedrockError as e:
        # Convert BedrockError to HTTPException for FastAPI
        is_caller_error: Final = is_caller_refusal(
            e.status_code, e.message, isinstance(e, BedrockCountTokensRequestError)
        )
        verbose_proxy_logger.log(
            logging.WARNING if is_caller_error else logging.ERROR,
            "BedrockError in handle_bedrock_count_tokens: %s",
            e,
            extra=CALLER_ERROR_LOG_EXTRA if is_caller_error else None,
        )
        from litellm.litellm_core_utils.llm_response_utils.get_headers import get_response_headers

        provider_headers: Final = e.response.headers
        raise HTTPException(
            status_code=e.status_code,
            detail={"error": e.message},
            headers=get_response_headers(provider_headers) if provider_headers else None,
        )
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except ProxyException as e:
        raise rejected_token_count(e, litellm_call_id, _optional_str(request_body.get("model")))
    except Exception as e:
        verbose_proxy_logger.error("Error in handle_bedrock_count_tokens: %s", e)
        raise HTTPException(status_code=500, detail={"error": f"CountTokens processing error: {e}"})


async def bedrock_llm_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Handles Bedrock LLM API calls.

    Supports both direct Bedrock models and router models from config.yaml.

    Endpoints:
    - /model/{modelId}/invoke
    - /model/{modelId}/invoke-with-response-stream
    - /model/{modelId}/converse
    - /model/{modelId}/converse-stream
    - /model/application-inference-profile/{profileId}/{action}
    """
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    request_body: Final = await read_request_body(request=request)

    if is_bedrock_count_tokens_endpoint(endpoint):
        return await handle_bedrock_count_tokens(
            endpoint=endpoint,
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            request_body=request_body,
        )

    # Extract model from endpoint path using helper
    try:
        model: Final = extract_model_from_bedrock_endpoint(endpoint=endpoint)
    except ValueError as e:
        raise HTTPException(
            status_code=400,
            detail={"error": str(e)},
        )

    # Check if this is a router model (from config.yaml)
    is_router_model = is_passthrough_request_using_router_model(request_body={"model": model}, llm_router=llm_router)

    # If router model, use dedicated router passthrough handler
    # This uses the same common processing path as non-router models
    if is_router_model and llm_router:
        return await handle_bedrock_passthrough_router_model(
            model=model,
            endpoint=endpoint,
            request=request,
            request_body=request_body,
            llm_router=llm_router,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )

    # Fall back to existing implementation for direct Bedrock models
    verbose_proxy_logger.debug(
        "Bedrock passthrough: Using direct Bedrock model '%s' for endpoint '%s'", model, endpoint
    )

    is_streaming: Final = is_bedrock_streaming_endpoint(endpoint)
    passthrough_payload: Final[dict[str, object]] = {
        "method": request.method,
        "endpoint": endpoint,
        "data": request_body,
        "custom_llm_provider": "bedrock",
        "request_headers": await _bedrock_pass_through_headers(request),
    }
    data: Final[dict[str, object]] = guardrail_request_data_with_streaming(
        MappingProxyType(passthrough_payload),
        is_streaming=is_streaming,
    )
    base_llm_response_processor: Final = ProxyBaseLLMRequestProcessing(data=data)

    try:
        result: Final = await base_llm_response_processor.base_passthrough_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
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

        return result
    except Exception as e:
        return await bedrock_passthrough_error_response(
            base_llm_response_processor, e, user_api_key_dict, proxy_logging_obj
        )


@router.api_route(
    "/bedrock/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Bedrock Pass-through", "pass-through"],
)
async def bedrock_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    This is the v1 passthrough for Bedrock.
    V2 is handled by the `/bedrock/v2` endpoint.
    [Docs](https://docs.litellm.ai/docs/pass_through/bedrock)
    """
    create_request_copy(request)

    if not _is_bedrock_agent_runtime_route(endpoint=endpoint):
        return await bedrock_llm_proxy_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
        )

    if _is_bedrock_agent_runtime_passthrough_disabled():
        raise HTTPException(
            status_code=403,
            detail="bedrock-agent-runtime pass-through is disabled on this proxy.",
        )

    from litellm.llms.bedrock.base_aws_llm import run_aws_signing, sign_aws_json_post
    from litellm.llms.bedrock.passthrough.transformation import BedrockAgentRuntimeAWS

    aws_region_name: Final = await run_aws_signing(get_secret_str, secret_name="AWS_REGION_NAME")
    base_target_url: Final = f"https://bedrock-agent-runtime.{aws_region_name}.{get_aws_dns_suffix(aws_region_name)}"
    encoded_endpoint = httpx.URL(endpoint).path

    # Ensure endpoint starts with '/' for proper URL construction
    if not encoded_endpoint.startswith("/"):
        encoded_endpoint = "/" + encoded_endpoint

    # Construct the full target URL using httpx, preserving any base path
    # prefix that the operator configured on base_target_url.
    base_url: Final = httpx.URL(base_target_url)
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, encoded_endpoint)
    )

    agent_runtime_aws: Final = BedrockAgentRuntimeAWS()
    # Assuming the body contains JSON data, parse it
    try:
        data: Final = await _json_request_value(request)
    except Exception as e:
        raise HTTPException(status_code=400, detail={"error": e})
    prepped: Final = await run_aws_signing(
        sign_aws_json_post,
        get_credentials=partial(
            agent_runtime_aws.get_credentials,
            litellm_params={"litellm_metadata": get_passthrough_router_request_metadata(user_api_key_dict, request)},
        ),
        service_name="bedrock",
        aws_region_name=aws_region_name,
        url=str(updated_url),
        body=json.dumps(data),
        headers=MappingProxyType({"Content-Type": "application/json"}),
    )

    ## check for streaming
    is_streaming_request = False
    if "stream" in str(updated_url):
        is_streaming_request = True

    ## CREATE PASS-THROUGH
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(prepped.url),
        custom_headers=await _upstream_headers_for_bedrock_agent_runtime_route(
            request, user_api_key_dict, prepped.headers
        ),
        is_streaming_request=is_streaming_request,
    )  # dynamically construct pass-through endpoint based on incoming path
    setattr(request.state, LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY, data)
    # SigV4 signs an exact payload; pass-through must send prepped.body, not json.dumps
    # of a dict that hooks may mutate (logging_obj, metadata, etc.).
    setattr(request.state, LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY, prepped.body)
    received_value: Final = await endpoint_func(
        request,
        fastapi_response,
        user_api_key_dict,
    )

    return received_value


COMPREHEND_MEDICAL_TARGET_PREFIX: Final = "ComprehendMedical_20181030"


def _proxy_general_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import general_settings

    return general_settings


def _resolve_aws_passthrough_region() -> str | None:
    region_candidates: Final = (
        get_secret_str(secret_name="AWS_REGION_NAME"),
        get_secret_str(secret_name="AWS_REGION"),
        get_secret_str(secret_name="AWS_DEFAULT_REGION"),
    )
    return next((region for region in region_candidates if region), None)


@router.post(
    "/comprehendmedical/{operation}",
    tags=["AWS Comprehend Medical Pass-through", "pass-through"],
)
async def comprehend_medical_proxy_route(
    operation: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    Pass-through for Amazon Comprehend Medical, e.g. `POST /comprehendmedical/DetectEntitiesV2`.

    The request body is forwarded as-is to the AWS JSON 1.1 API and signed with SigV4
    using the proxy's AWS credentials.

    [Docs](https://docs.litellm.ai/docs/pass_through/comprehend_medical)
    """
    from .llm_provider_handlers.comprehend_medical_passthrough_logging_handler import (
        COMPREHEND_MEDICAL_SUPPORTED_OPERATIONS,
        ComprehendMedicalAWS,
    )

    if operation not in COMPREHEND_MEDICAL_SUPPORTED_OPERATIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported Comprehend Medical operation: {operation}. "
                f"Supported operations: {', '.join(sorted(COMPREHEND_MEDICAL_SUPPORTED_OPERATIONS))}"
            ),
        )

    aws_region_name: Final = _resolve_aws_passthrough_region()
    if aws_region_name is None:
        raise HTTPException(
            status_code=400,
            detail="AWS region not found. Set AWS_REGION_NAME in the proxy environment.",
        )

    try:
        payload: Final = await _json_request_value(request)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    data: Final = as_str_mapping(payload)
    if data is None or not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    if "stream" in data:
        raise HTTPException(status_code=400, detail="'stream' is not a Comprehend Medical request member")

    from litellm.llms.bedrock.base_aws_llm import run_aws_signing, sign_aws_json_post

    target_url: Final = f"https://comprehendmedical.{aws_region_name}.{get_aws_dns_suffix(aws_region_name)}/"
    prepped: Final = await run_aws_signing(
        sign_aws_json_post,
        get_credentials=partial(ComprehendMedicalAWS().get_credentials, aws_region_name=aws_region_name),
        service_name="comprehendmedical",
        aws_region_name=aws_region_name,
        url=target_url,
        body=json.dumps(data),
        headers=MappingProxyType(
            {
                "Content-Type": "application/x-amz-json-1.1",
                "X-Amz-Target": f"{COMPREHEND_MEDICAL_TARGET_PREFIX}.{operation}",
            }
        ),
    )

    endpoint_func: Final = create_pass_through_route(
        endpoint=operation,
        target=str(prepped.url),
        custom_headers=prepped.headers,
        custom_llm_provider="comprehendmedical",
    )
    setattr(request.state, LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY, data)
    setattr(request.state, LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY, prepped.body)
    return await endpoint_func(request, fastapi_response, user_api_key_dict)


@router.post(
    "/comprehendmedical",
    tags=["AWS Comprehend Medical Pass-through", "pass-through"],
)
async def comprehend_medical_sdk_proxy_route(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    AWS-SDK-shaped pass-through for Amazon Comprehend Medical: point the SDK's
    `endpoint_url` at `/comprehendmedical` and the operation is read from the
    `X-Amz-Target` header, per the AWS JSON 1.1 protocol.

    [Docs](https://docs.litellm.ai/docs/pass_through/comprehend_medical)
    """
    target_header: Final = request.headers.get("x-amz-target", "")
    target_prefix, _, operation = target_header.partition(".")
    if target_prefix != COMPREHEND_MEDICAL_TARGET_PREFIX or not operation:
        raise HTTPException(
            status_code=400,
            detail=f"Expected an X-Amz-Target header of the form {COMPREHEND_MEDICAL_TARGET_PREFIX}.<Operation>",
        )
    return await comprehend_medical_proxy_route(
        operation=operation,
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
    )


AZURE_SPEECH_FORWARDED_REQUEST_HEADERS: Final = ("content-type", "accept")
AZURE_SPEECH_ENDPOINT_FAMILY_DOMAINS: Final = MappingProxyType(
    {
        AZURE_SPEECH_SHORT_AUDIO_PATH_PREFIX: AZURE_SPEECH_STT_DOMAIN,
        AZURE_SPEECH_BATCH_PATH_PREFIX: AZURE_SPEECH_COGNITIVE_SERVICES_DOMAIN,
    }
)


def resolve_azure_speech_base_url(endpoint_path: str, api_base: str | None, region: str | None) -> httpx.URL | None:
    """
    Azure AI Speech serves the two REST families from different regional hosts: short-audio
    recognition under ``{region}.stt.speech.microsoft.com`` and batch transcription under
    ``{region}.api.cognitive.microsoft.com``. An operator-configured ``api_base`` (custom
    domain or private endpoint) serves both and wins over the region. Returns ``None`` when
    the path is outside both families so the operator key is never sent for an unknown API.
    """
    domain: Final = next(
        (
            family_domain
            for family_prefix, family_domain in AZURE_SPEECH_ENDPOINT_FAMILY_DOMAINS.items()
            if endpoint_path.startswith(family_prefix)
        ),
        None,
    )
    if domain is None:
        return None
    if api_base:
        return httpx.URL(api_base)
    if not region:
        return None
    return httpx.URL(f"https://{region}.{domain}")


def azure_speech_path_manages_shared_resources(endpoint_path: str) -> bool:
    return (
        endpoint_path.startswith(AZURE_SPEECH_BATCH_PATH_PREFIX)
        and endpoint_path != AZURE_SPEECH_FAST_TRANSCRIPTION_PATH
    )


def canonical_azure_speech_endpoint_path(endpoint: str) -> str:
    """
    The path Azure will actually serve, with ``.`` and ``..`` segments resolved, so the
    endpoint family and the admin guard are decided on the same path the upstream request uses.
    """
    raw_path: Final = httpx.URL(endpoint).path
    resolved_path: Final = posixpath.normpath(f"/{raw_path.lstrip('/')}")
    if raw_path.endswith("/") and resolved_path != "/":
        return f"{resolved_path}/"
    return resolved_path


@router.api_route(
    f"{AZURE_SPEECH_PASS_THROUGH_ROUTE_PREFIX}/{{endpoint:path}}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Azure AI Speech Pass-through", "pass-through"],
)
async def azure_speech_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    Pass-through for the Azure AI Speech REST APIs (speech to text), e.g.
    `POST /azure_speech/speech/recognition/conversation/cognitiveservices/v1?language=en-US`
    with the raw audio as the body, or `POST /azure_speech/speechtotext/v3.2/transcriptions`.

    The body is forwarded byte for byte and the proxy injects its own
    `Ocp-Apim-Subscription-Key`; the caller's `Authorization` header is the LiteLLM key
    and is never forwarded.

    [Docs](https://docs.litellm.ai/docs/pass_through/azure_speech)
    """
    normalized_endpoint_path: Final = canonical_azure_speech_endpoint_path(endpoint)
    base_url: Final = resolve_azure_speech_base_url(
        endpoint_path=normalized_endpoint_path,
        api_base=get_secret_str(secret_name="AZURE_SPEECH_API_BASE"),
        region=get_secret_str(secret_name="AZURE_SPEECH_REGION"),
    )
    if base_url is None:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported Azure Speech path: {normalized_endpoint_path}. Supported prefixes are "
                f"{AZURE_SPEECH_SHORT_AUDIO_PATH_PREFIX} and {AZURE_SPEECH_BATCH_PATH_PREFIX}; set "
                "AZURE_SPEECH_REGION or AZURE_SPEECH_API_BASE in the proxy environment."
            ),
        )
    if azure_speech_path_manages_shared_resources(normalized_endpoint_path) and not is_proxy_admin(user_api_key_dict):
        raise HTTPException(
            status_code=403,
            detail=(
                f"{request.method} {normalized_endpoint_path} manages batch transcription resources that belong to "
                "the proxy's Azure Speech subscription and whose cost is unknown at request time, so it is limited "
                f"to proxy admin keys. Use {AZURE_SPEECH_FAST_TRANSCRIPTION_PATH} for transcription that is priced "
                "per request."
            ),
        )
    azure_speech_api_key: Final = passthrough_endpoint_router.get_credentials(
        custom_llm_provider=AZURE_SPEECH_CUSTOM_LLM_PROVIDER,
        region_name=None,
    )
    if azure_speech_api_key is None:
        raise HTTPException(
            status_code=400,
            detail="Azure Speech credentials not found. Set AZURE_SPEECH_API_KEY in the proxy environment.",
        )

    target_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, normalized_endpoint_path)
    )
    request_headers: Final = safe_get_request_headers(request)
    upstream_headers: Final = MappingProxyType(
        {
            header_name: header_value
            for header_name, header_value in (
                *(
                    (header_name, request_headers[header_name])
                    for header_name in AZURE_SPEECH_FORWARDED_REQUEST_HEADERS
                    if header_name in request_headers
                ),
                (AZURE_SPEECH_SUBSCRIPTION_KEY_HEADER, azure_speech_api_key),
            )
        }
    )
    raw_body: Final = await request.body()

    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(target_url),
        custom_headers=upstream_headers,
        custom_llm_provider=AZURE_SPEECH_CUSTOM_LLM_PROVIDER,
    )
    setattr(request.state, LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY, raw_body)
    return await endpoint_func(request, fastapi_response, user_api_key_dict)


@router.post(
    "/transcribe/{operation}",
    tags=["Amazon Transcribe Pass-through", "pass-through"],
)
async def transcribe_proxy_route(
    operation: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    general_settings: Annotated[Mapping[str, object], Depends(_proxy_general_settings)],
):
    """
    Pass-through for the Amazon Transcribe API, e.g. `POST /transcribe/StartTranscriptionJob`.

    The request body is forwarded to the AWS JSON 1.1 API and signed with SigV4 using the
    proxy's AWS credentials. Standard jobs are tagged with the calling key's owner so that
    only that owner (or a proxy admin) can read or delete them, and keys other than proxy
    admins may only read media from and write transcripts to the S3 buckets listed in
    `general_settings.transcribe_media_buckets`; account-wide operations
    such as ListTranscriptionJobs are limited to proxy admins. Streaming transcription
    (`transcribestreaming`) uses a separate HTTP/2 event-stream protocol and is not served
    by this route.

    [Docs](https://docs.litellm.ai/docs/pass_through/transcribe)
    """
    from .llm_provider_handlers.transcribe_passthrough_logging_handler import (
        TRANSCRIBE_CUSTOM_LLM_PROVIDER,
        TRANSCRIBE_OWNED_JOB_OPERATIONS,
        TRANSCRIBE_PRICED_OPERATION,
        TRANSCRIBE_TARGET_PREFIX,
        TranscribeAWS,
        TranscribeRefusal,
        transcribe_admin_only_refusal,
        transcribe_cost_per_second,
        transcribe_job_access_refusal,
        transcribe_job_lookup,
        transcribe_media_buckets,
        transcribe_owned_start_request,
        transcribe_storage_refusal,
        transcribe_supported_operations,
        transcribe_unpriceable_request_reason,
    )

    if operation not in transcribe_supported_operations():
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported Amazon Transcribe operation: {operation}. "
                f"Supported operations: {', '.join(sorted(transcribe_supported_operations()))}"
            ),
        )

    aws_region_name: Final = _resolve_aws_passthrough_region()
    if aws_region_name is None:
        raise HTTPException(
            status_code=400,
            detail="AWS region not found. Set AWS_REGION_NAME in the proxy environment.",
        )

    try:
        payload: Final = await _json_request_value(request)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Request body must be valid JSON: {e}")

    data: Final = as_str_mapping(payload)
    if data is None or not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")
    if "stream" in data:
        raise HTTPException(status_code=400, detail="'stream' is not an Amazon Transcribe request member")
    unpriceable_reason: Final = transcribe_unpriceable_request_reason(operation, data, transcribe_cost_per_second())
    if unpriceable_reason is not None:
        raise HTTPException(status_code=400, detail=unpriceable_reason)
    admin_only_refusal: Final = transcribe_admin_only_refusal(operation, user_api_key_dict)
    if admin_only_refusal is not None:
        raise HTTPException(status_code=admin_only_refusal.status_code, detail=admin_only_refusal.detail)
    storage_refusal: Final = (
        transcribe_storage_refusal(data, transcribe_media_buckets(general_settings), user_api_key_dict)
        if operation == TRANSCRIBE_PRICED_OPERATION
        else None
    )
    if storage_refusal is not None:
        raise HTTPException(status_code=storage_refusal.status_code, detail=storage_refusal.detail)
    request_body: Final = (
        transcribe_owned_start_request(data, user_api_key_dict) if operation == TRANSCRIBE_PRICED_OPERATION else data
    )
    if isinstance(request_body, TranscribeRefusal):
        raise HTTPException(status_code=request_body.status_code, detail=request_body.detail)
    access_refusal: Final = (
        await transcribe_job_access_refusal(
            data.get("TranscriptionJobName"), user_api_key_dict, transcribe_job_lookup(aws_region_name)
        )
        if operation in TRANSCRIBE_OWNED_JOB_OPERATIONS
        else None
    )
    if access_refusal is not None:
        raise HTTPException(status_code=access_refusal.status_code, detail=access_refusal.detail)

    from litellm.llms.bedrock.base_aws_llm import run_aws_signing, sign_aws_json_post

    target_url: Final = f"https://transcribe.{aws_region_name}.{get_aws_dns_suffix(aws_region_name)}/"
    prepped: Final = await run_aws_signing(
        sign_aws_json_post,
        get_credentials=partial(TranscribeAWS().get_credentials, aws_region_name=aws_region_name),
        service_name="transcribe",
        aws_region_name=aws_region_name,
        url=target_url,
        body=json.dumps(request_body),
        headers=MappingProxyType(
            {
                "Content-Type": "application/x-amz-json-1.1",
                "X-Amz-Target": f"{TRANSCRIBE_TARGET_PREFIX}.{operation}",
            }
        ),
    )

    endpoint_func: Final = create_pass_through_route(
        endpoint=operation,
        target=str(prepped.url),
        custom_headers=prepped.headers,
        custom_llm_provider=TRANSCRIBE_CUSTOM_LLM_PROVIDER,
    )
    setattr(request.state, LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY, request_body)
    setattr(request.state, LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY, prepped.body)
    return await endpoint_func(request, fastapi_response, user_api_key_dict)


@router.post(
    "/transcribe",
    tags=["Amazon Transcribe Pass-through", "pass-through"],
)
async def transcribe_sdk_proxy_route(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
    general_settings: Annotated[Mapping[str, object], Depends(_proxy_general_settings)],
):
    """
    AWS-SDK-shaped pass-through for Amazon Transcribe: point the SDK's `endpoint_url`
    at `/transcribe` and the operation is read from the `X-Amz-Target` header, per the
    AWS JSON 1.1 protocol.

    [Docs](https://docs.litellm.ai/docs/pass_through/transcribe)
    """
    from .llm_provider_handlers.transcribe_passthrough_logging_handler import (
        TRANSCRIBE_TARGET_PREFIX,
    )

    target_header: Final = request.headers.get("x-amz-target", "")
    target_prefix, _, operation = target_header.partition(".")
    if target_prefix != TRANSCRIBE_TARGET_PREFIX or not operation:
        raise HTTPException(
            status_code=400,
            detail=f"Expected an X-Amz-Target header of the form {TRANSCRIBE_TARGET_PREFIX}.<Operation>",
        )
    return await transcribe_proxy_route(
        operation=operation,
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        general_settings=general_settings,
    )


@dataclass(frozen=True, slots=True)
class _ResolvedVertexDeployment:
    model_info: Mapping[str, object]
    model_name: str | None


async def _resolve_vertex_model_from_router(
    model_id: str,
    llm_router: litellm.Router | None,
    call_id: str,
    encoded_endpoint: str,
    endpoint: str,
    vertex_project: str | None,
    vertex_location: str | None,
) -> tuple[str, str, str | None, str | None, _ResolvedVertexDeployment | None]:
    """
    Resolve Vertex AI model configuration from router.

    Args:
        model_id: The model ID extracted from the URL (e.g., "gcp/google/gemini-2.5-flash")
        llm_router: The LiteLLM router instance
        call_id: The id the pick's least-busy reservation is held under
        encoded_endpoint: The encoded endpoint path
        endpoint: The original endpoint path
        vertex_project: Current vertex project (may be from URL)
        vertex_location: Current vertex location (may be from URL)

    Returns:
        tuple of (encoded_endpoint, endpoint, vertex_project, vertex_location, resolved_deployment)
        with resolved values from router config; resolved_deployment carries the resolved
        deployment's `model_info` and `model_name`, or None when no deployment matched
    """
    if not llm_router:
        return encoded_endpoint, endpoint, vertex_project, vertex_location, None

    try:
        deployment: Final = await llm_router.select(model_id, {"litellm_call_id": call_id}, kind="pass_through")
        if not isinstance(deployment, Mapping) or not deployment:
            return encoded_endpoint, endpoint, vertex_project, vertex_location, None

        litellm_params: Final[Mapping[str, object]] = cast(Mapping[str, object], deployment.get("litellm_params", {}))
        model_info: Final = as_str_mapping(deployment.get("model_info"))
        model_name: Final = deployment.get("model_name")
        resolved_deployment: Final = (
            _ResolvedVertexDeployment(model_info, model_name if isinstance(model_name, str) else None)
            if model_info
            else None
        )

        # Always override with router config values (they take precedence over URL values)
        config_vertex_project: Final = cast(str | None, litellm_params.get("vertex_project"))
        config_vertex_location: Final = cast(str | None, litellm_params.get("vertex_location"))
        if config_vertex_project:
            vertex_project = config_vertex_project
        if config_vertex_location:
            vertex_location = config_vertex_location

        # Get the actual Vertex AI model name by stripping the provider prefix
        # e.g., "vertex_ai/gemini-2.0-flash-exp" -> "gemini-2.0-flash-exp"
        model_from_config: Final = cast(str, litellm_params.get("model", ""))
        if model_from_config:
            # get_llm_provider returns (model, custom_llm_provider, dynamic_api_key, api_base)
            # For "vertex_ai/gemini-2.0-flash-exp" it returns:
            # model="gemini-2.0-flash-exp", custom_llm_provider="vertex_ai"
            actual_model, custom_llm_provider, _, _ = get_llm_provider(model=model_from_config)

            # Log only non-sensitive information (model names and provider), never API keys or secrets.
            safe_actual_model: Final = actual_model
            safe_custom_llm_provider: Final = custom_llm_provider
            verbose_proxy_logger.debug(
                "get_llm_provider returned: actual_model=%s, custom_llm_provider=%s, model_id=%s",
                safe_actual_model,
                safe_custom_llm_provider,
                model_id,
            )

            if actual_model and model_id != actual_model:
                verbose_proxy_logger.debug(
                    "Resolved router model '%s' to '%s' (provider=%s) with project=%s, location=%s",
                    model_id,
                    actual_model,
                    custom_llm_provider,
                    vertex_project,
                    vertex_location,
                )
                encoded_endpoint = encoded_endpoint.replace(model_id, actual_model)
                endpoint = endpoint.replace(model_id, actual_model)

        return encoded_endpoint, endpoint, vertex_project, vertex_location, resolved_deployment
    except Exception as e:
        verbose_proxy_logger.debug("Error resolving vertex model from router for model %s: %s", model_id, e)

    return encoded_endpoint, endpoint, vertex_project, vertex_location, None


def _is_bedrock_agent_runtime_route(endpoint: str) -> bool:
    """
    Return True, if the endpoint should be routed to the `bedrock-agent-runtime` endpoint.
    """
    for _route in BEDROCK_AGENT_RUNTIME_PASS_THROUGH_ROUTES:
        if _route in endpoint:
            return True
    return False


def _is_bedrock_agent_runtime_passthrough_disabled() -> bool:
    from litellm.proxy.proxy_server import general_settings

    setting: Final = general_settings.get("disable_bedrock_agent_runtime_passthrough")
    if isinstance(setting, str):
        return str_to_bool(setting) is True
    return setting is True


@router.api_route(
    "/assemblyai/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["AssemblyAI Pass-through", "pass-through"],
)
@router.api_route(
    "/eu.assemblyai/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["AssemblyAI EU Pass-through", "pass-through"],
)
async def assemblyai_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.assembly_passthrough_logging_handler import (
        AssemblyAIPassthroughLoggingHandler,
    )

    """
    [Docs](https://api.assemblyai.com)
    """
    # Set base URL based on the route
    assembly_region: Final = AssemblyAIPassthroughLoggingHandler.get_assembly_region_from_url(url=str(request.url))
    base_target_url: Final = AssemblyAIPassthroughLoggingHandler.get_assembly_base_url_from_region(
        region=assembly_region
    )
    encoded_endpoint = httpx.URL(endpoint).path
    # Ensure endpoint starts with '/' for proper URL construction
    if not encoded_endpoint.startswith("/"):
        encoded_endpoint = "/" + encoded_endpoint

    # Construct the full target URL using httpx, preserving any base path
    # prefix that the operator configured on base_target_url.
    base_url: Final = httpx.URL(base_target_url)
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, encoded_endpoint)
    )

    # Add or update query parameters
    assemblyai_api_key: Final = passthrough_endpoint_router.get_credentials(
        custom_llm_provider="assemblyai",
        region_name=assembly_region,
    )

    is_upload: Final = is_assemblyai_upload(get_request_route(request), request.headers.get("content-type", ""))
    upload_content_type: Final = request.headers.get("content-type") if is_upload else None

    ## check for streaming
    is_streaming_request = False
    # assemblyai is streaming when 'stream' = True is in the body
    if request.method == "POST":
        if is_upload:
            setattr(request.state, LITELLM_PASS_THROUGH_RAW_BODY_STATE_KEY, await request.body())
        else:
            _request_body: Final = require_get(_DECODED_JSON.validate_python(await parse_json_route_body(request)))
            if _request_body.get("stream"):
                is_streaming_request = True

    ## CREATE PASS-THROUGH
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(updated_url),
        custom_headers={
            "Authorization": f"{assemblyai_api_key}",
            **({"Content-Type": upload_content_type} if upload_content_type is not None else {}),
        },
        is_streaming_request=is_streaming_request,
    )  # dynamically construct pass-through endpoint based on incoming path
    received_value: Final = await endpoint_func(
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
    )

    return received_value


def get_azure_ai_search_index_from_endpoint(endpoint: str) -> str | None:
    """Return the index name in the ``/indexes/{name}`` position of an Azure AI
    Search passthrough path, or ``None`` when the path targets no index.

    Only the segment immediately after ``indexes`` is the operable target. Any
    other segment (for example the trailing ``index`` in ``.../docs/index``) must
    never be treated as the index, otherwise a caller authorized on one index
    could have Azure apply the operation to a different index on the same service.
    """
    segments: Final = endpoint.split("?", 1)[0].strip("/").split("/")
    for position, segment in enumerate(segments):
        if segment == "indexes" and position + 1 < len(segments):
            return segments[position + 1] or None
    return None


def is_azure_ai_search_service_level_index_create(method: str, endpoint: str) -> bool:
    """Return True for ``POST /indexes``, Azure AI Search's service-level index create.

    No index name appears in that path, so ``get_azure_ai_search_index_from_endpoint``
    yields None and the managed-index branch can never claim the request. Without an
    explicit guard it reaches the generic Azure passthrough on the proxy's own
    credential, so a non-admin could create an index whenever ``AZURE_API_BASE``
    points at the Search service.
    """
    if method != "POST":
        return False
    path: Final = endpoint.split("?", 1)[0].strip("/")
    return path == "indexes" or path.endswith("/indexes")


def azure_ai_search_endpoint_on_index(endpoint: str, index_name: str) -> str:
    segments: Final = endpoint.split("/")
    index_position: Final = segments.index("indexes") + 1
    return "/".join((*segments[:index_position], index_name, *segments[index_position + 1 :]))


_AZURE_AI_SEARCH_INDEX_DEFINITION: Final = TypeAdapter(Mapping[str, object])


async def name_azure_ai_search_index_definition(
    request: Request, endpoint: str, virtual_index: str, vector_store_index: str
) -> None:
    if endpoint.strip("/") != f"indexes/{virtual_index}":
        return
    body: Final = _AZURE_AI_SEARCH_INDEX_DEFINITION.validate_python(await read_request_body(request))
    if isinstance(body.get("custom_body"), Mapping):
        custom_body: Final = _AZURE_AI_SEARCH_INDEX_DEFINITION.validate_python(body["custom_body"])
        if custom_body.get("name") == virtual_index:
            setattr(
                request.state,
                LITELLM_PASS_THROUGH_CUSTOM_BODY_STATE_KEY,
                {**custom_body, "name": vector_store_index},
            )
        return
    if body.get("name") != virtual_index:
        return
    safe_set_request_parsed_body(request, {**body, "name": vector_store_index})


async def _relay_upstream_bytes(upstream: AsyncGenerator[bytes, bytes]) -> AsyncGenerator[bytes, None]:
    try:
        async for chunk in upstream:
            yield chunk
    finally:
        await upstream.aclose()


async def _relay_response_bytes(upstream: httpx.Response) -> AsyncGenerator[bytes, None]:
    try:
        async for chunk in upstream.aiter_bytes():
            yield chunk
    finally:
        await upstream.aclose()


async def _relay_upstream_response(upstream: httpx.Response) -> Response:
    return Response(
        content=await upstream.aread(),
        status_code=upstream.status_code,
        headers=HttpPassThroughEndpointHelpers.get_response_headers(headers=upstream.headers, custom_headers=None),
    )


async def _relay_azure_router_model(
    llm_router: litellm.Router,
    model: str,
    endpoint: str,
    request: Request,
    request_body: Mapping[str, object],
    is_streaming_request: bool,
    user_api_key_dict: UserAPIKeyAuth,
) -> Response:
    foreign_deployment: Final = foreign_azure_deployment(
        endpoint, model, lambda: _models_served_by_group(llm_router, model)
    )
    if foreign_deployment is not None:
        rejection: Final[RelayRejection] = {
            "error": f"deployment '{foreign_deployment}' in the path is not served by model group '{model}'; "
            "put the model group name in the deployments segment"
        }
        raise HTTPException(status_code=400, detail=rejection)
    return await _relay_router_model(
        llm_router=llm_router,
        model=model,
        endpoint=endpoint,
        request=request,
        request_body=request_body,
        is_streaming_request=is_streaming_request,
        user_api_key_dict=user_api_key_dict,
    )


def _mark_a_relay_that_rewrites_the_path(request: Request, endpoint: str, model_group: str) -> None:
    if replace_path_segment(endpoint, model_group, "") != endpoint:
        mark_model_group_relay(request)


async def _relay_router_model(
    llm_router: litellm.Router,
    model: str,
    endpoint: str,
    request: Request,
    request_body: Mapping[str, object],
    is_streaming_request: bool,
    user_api_key_dict: UserAPIKeyAuth,
) -> Response:
    from litellm.proxy.litellm_pre_call_utils import passthrough_request_headers

    _mark_a_relay_that_rewrites_the_path(request, endpoint, model)
    try:
        result: Final = _DECODED_JSON.validate_python(
            await llm_router.allm_passthrough_route(
                model=model,
                method=request.method,
                endpoint=endpoint,
                request_query_params=request.query_params,
                request_headers=await passthrough_request_headers(
                    request, BasePassthroughUtils.client_header_text(safe_get_request_headers(request))
                ),
                stream=is_streaming_request,
                content=None,
                data=None,
                files=None,
                json=(request_body if is_json_content_type(request.headers.get("content-type", "")) else None),
                params=None,
                headers=None,
                cookies=None,
                litellm_metadata=get_passthrough_router_request_metadata(user_api_key_dict, request),
            )
        )
    except httpx.HTTPStatusError as upstream_error:
        return await _relay_upstream_response(upstream_error.response)
    except Exception as error:
        rejection: Final = entra_rejection_in(error)
        if rejection is None:
            raise
        raise ProxyException(
            message=redact_internal_details_from_client_message(rejection.message),
            type=ProxyErrorTypes.auth_error,
            param=None,
            code=rejection.status_code,
        ) from error

    if not is_streaming_request:
        return await _relay_upstream_response(cast(httpx.Response, result))

    if inspect.isasyncgen(result):
        sse_headers: Final = {"content-type": "text/event-stream"}
        return StreamingResponse(
            content=wrap_passthrough_sse_bytes_with_keepalive_pings(
                stream=_relay_upstream_bytes(result),
                ping_interval_seconds=litellm.sse_keepalive_ping_interval_seconds,
                upstream_headers=sse_headers,
            ),
            status_code=200,
            headers=sse_headers,
        )

    upstream_stream: Final = cast(AsyncPassthroughStreamingResponse, result)
    return StreamingResponse(
        content=wrap_passthrough_sse_bytes_with_keepalive_pings(
            stream=_relay_upstream_bytes(upstream_stream),
            ping_interval_seconds=litellm.sse_keepalive_ping_interval_seconds,
            upstream_headers=upstream_stream.headers,
        ),
        status_code=upstream_stream.status_code,
        headers=HttpPassThroughEndpointHelpers.get_response_headers(
            headers=upstream_stream.headers, custom_headers=None
        ),
    )


@router.api_route(
    "/nvidia_nim/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["NVIDIA NIM Pass-through", "pass-through"],
)
async def nvidia_nim_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
):
    """
    Relay a native NVIDIA NIM request through a LiteLLM model group.

    `{PROXY_BASE_URL}/nvidia_nim/{model_group}/v1/infer` forwards the body unchanged to the deployment's
    `api_base`, so object detection and OCR NIMs whose payload carries no `model` field still go through
    virtual key auth, model access checks, and spend logging.
    """
    from litellm.proxy.proxy_server import llm_router

    return await relay_nvidia_nim_request(
        llm_router=llm_router,
        endpoint=endpoint,
        request=request,
        request_body=await get_request_body(request),
        user_api_key_dict=user_api_key_dict,
    )


async def relay_nvidia_nim_request(
    llm_router: litellm.Router | None,
    endpoint: str,
    request: Request,
    request_body: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
) -> Response:
    model_group: Final = (
        nvidia_nim_model_group_in_path(endpoint, llm_router.registry().deployments()) if llm_router else None
    )
    if llm_router is None or model_group is None:
        rejection: Final[RelayRejection] = {
            "error": "no NVIDIA NIM model group in the path; call /nvidia_nim/{model_group}/v1/infer with a model "
            "group from your `model_list` whose deployments all use `nvidia_nim/` models"
        }
        raise HTTPException(status_code=400, detail=rejection)

    is_streaming_request: Final = is_passthrough_request_streaming(request_body)
    return await open_sse_before_first_byte(
        _relay_router_model(
            llm_router=llm_router,
            model=model_group,
            endpoint=endpoint,
            request=request,
            request_body=request_body,
            is_streaming_request=is_streaming_request,
            user_api_key_dict=user_api_key_dict,
        ),
        ping_interval_seconds=(litellm.sse_keepalive_ping_interval_seconds if is_streaming_request else None),
    )


async def _relay_azure_body_model_group(
    llm_router: litellm.Router | None,
    endpoint: str,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth,
) -> Response | None:
    if llm_router is None or not is_azure_body_model_inference_endpoint(endpoint):
        return None
    if not is_json_content_type(request.headers.get("content-type", "")):
        return None
    request_body: Final = await get_request_body(request)
    model: Final = _optional_str(request_body.get("model"))
    if model is None or not is_azure_router_model_group(llm_router, model):
        return None
    is_streaming_request: Final = is_passthrough_request_streaming(request_body)
    return await open_sse_before_first_byte(
        _relay_azure_router_model(
            llm_router=llm_router,
            model=model,
            endpoint=endpoint,
            request=request,
            request_body=request_body,
            is_streaming_request=is_streaming_request,
            user_api_key_dict=user_api_key_dict,
        ),
        ping_interval_seconds=(litellm.sse_keepalive_ping_interval_seconds if is_streaming_request else None),
    )


async def _azure_search_fallback_request(
    provider_config: BaseVectorStoreConfig, endpoint: str, target: VectorStoreTarget, request: httpx.Request
) -> httpx.Request:
    litellm_params: Final = dict(with_named_credential(target.params))
    base_target_url: Final = provider_config.get_complete_url(
        api_base=_optional_str(litellm_params.get("api_base")), litellm_params=litellm_params
    )
    auth_credentials: Final = _AUTH_CREDENTIALS.validate_python(
        provider_config.get_auth_credentials(litellm_params=litellm_params)  # pyright: ignore[reportUnknownMemberType]  # provider interface still accepts an untyped parameter dict
    )
    return retargeted_request(
        request,
        BaseOpenAIPassThroughHandler.target_url(endpoint, base_target_url, litellm.LlmProviders.AZURE_AI),
        auth_credentials.get("headers", {}),
    )


@router.api_route(
    "/azure_ai/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Azure AI Pass-through", "pass-through"],
)
@router.api_route(
    "/azure/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Azure Pass-through", "pass-through"],
)
async def azure_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Call any azure endpoint using the proxy.

    Just use `{PROXY_BASE_URL}/azure/{endpoint:path}`

    Checks if the deployment id in the url is a litellm model name. If so, it will route using the llm_router.allm_passthrough_route.
    """
    from litellm.proxy.proxy_server import llm_router

    if is_azure_ai_search_service_level_index_create(method=request.method, endpoint=endpoint):
        assert_proxy_admin_for_vector_store_index_management(user_api_key_dict, operation="create")

    parts: Final = endpoint.split(
        "/"
    )  # azure model is in the url - e.g. https://{endpoint}/openai/deployments/{deployment-id}/completions?api-version=2024-10-21

    search_index_name: Final = get_azure_ai_search_index_from_endpoint(endpoint)
    search_index_lookup: Final = (
        await lookup_vector_store_index(search_index_name) if search_index_name is not None else None
    )
    is_managed_search_index: Final = search_index_lookup == "managed"

    if len(parts) > 1 and llm_router:
        for part in parts:
            # check if LLM MODEL
            is_router_model = is_azure_router_model_group(llm_router, part)
            # check if vector store index
            is_vector_store_index = is_managed_search_index and part == search_index_name

            if is_router_model:
                await _enforce_batch_input_file_ownership(request, f"/{endpoint}", user_api_key_dict)
                request_body = await get_request_body(request)
                is_streaming_request = is_passthrough_request_streaming(request_body)
                return await open_sse_before_first_byte(
                    _relay_azure_router_model(
                        llm_router=llm_router,
                        model=part,
                        endpoint=endpoint,
                        request=request,
                        request_body=request_body,
                        is_streaming_request=is_streaming_request,
                        user_api_key_dict=user_api_key_dict,
                    ),
                    ping_interval_seconds=(
                        litellm.sse_keepalive_ping_interval_seconds if is_streaming_request else None
                    ),
                )
            elif is_vector_store_index:
                # get the api key from the provider config
                provider_config = ProviderConfigManager.get_provider_vector_stores_config(
                    provider=litellm.LlmProviders.AZURE_AI
                )
                if provider_config is None:
                    raise Exception("Provider config not found for Azure AI")
                is_allowed_to_call_vector_store_endpoint(
                    index_name=part,
                    provider=litellm.LlmProviders.AZURE_AI,
                    request=request,
                    user_api_key_dict=user_api_key_dict,
                )
                # get the vector store name from index registry
                index_object = (
                    (litellm.vector_store_index_registry.get_vector_store_index_by_name(vector_store_index_name=part))
                    if litellm.vector_store_index_registry is not None
                    else None
                )
                if index_object is None:
                    raise Exception(f"Vector store index not found for {part}")

                vector_store_name = index_object.litellm_params.vector_store_name

                vector_store = await get_vector_store_with_read_through(vector_store_name)
                if vector_store is None:
                    raise Exception(f"Vector store not found for {vector_store_name}")
                await assert_user_can_access_vector_store(
                    vector_store=vector_store,
                    user_api_key_dict=user_api_key_dict,
                )
                if (request.method, endpoint.strip("/")) in (
                    ("POST", f"indexes/{part}/docs/search"),
                    ("GET", f"indexes/{part}/docs"),
                ):
                    await set_passthrough_fallback_plan(
                        request,
                        vector_store,
                        user_api_key_dict,
                        provider="azure_ai",
                        build_request=partial(
                            _azure_search_fallback_request,
                            provider_config,
                            azure_ai_search_endpoint_on_index(endpoint, index_object.litellm_params.vector_store_index),
                        ),
                    )
                litellm_params = vector_store.get("litellm_params") or {}
                auth_credentials = provider_config.get_auth_credentials(litellm_params=litellm_params)

                extra_headers = auth_credentials.get("headers") or {}

                base_target_url = _optional_str(litellm_params.get("api_base"))
                if base_target_url is None:
                    raise Exception(f"API base not found for {part}")
                await name_azure_ai_search_index_definition(
                    request=request,
                    endpoint=endpoint,
                    virtual_index=part,
                    vector_store_index=index_object.litellm_params.vector_store_index,
                )
                return await BaseOpenAIPassThroughHandler.base_openai_pass_through_handler(
                    endpoint=azure_ai_search_endpoint_on_index(
                        endpoint, index_object.litellm_params.vector_store_index
                    ),
                    request=request,
                    fastapi_response=fastapi_response,
                    user_api_key_dict=user_api_key_dict,
                    base_target_url=base_target_url,
                    api_key=None,
                    custom_llm_provider=litellm.LlmProviders.AZURE_AI,
                    is_streaming_request=False,
                    extra_headers=extra_headers,
                )

    body_model_group_relay: Final = await _relay_azure_body_model_group(
        llm_router=llm_router, endpoint=endpoint, request=request, user_api_key_dict=user_api_key_dict
    )
    if body_model_group_relay is not None:
        return body_model_group_relay

    base_target_url = get_secret_str(secret_name="AZURE_API_BASE")
    unroutable_index: Final = (
        _unroutable_search_index(search_index_name, search_index_lookup, relay_configured=base_target_url is not None)
        if search_index_name is not None and search_index_lookup is not None
        else None
    )
    if unroutable_index is not None:
        raise unroutable_index
    if base_target_url is None:
        raise Exception("Required 'AZURE_API_BASE' in environment to make pass-through calls to Azure.")
    # Add or update query parameters
    azure_api_key: Final = passthrough_endpoint_router.get_credentials(
        custom_llm_provider=litellm.LlmProviders.AZURE.value,
        region_name=None,
    )
    if azure_api_key is None:
        raise Exception("Required 'AZURE_API_KEY' in environment to make pass-through calls to Azure.")

    return await BaseOpenAIPassThroughHandler.base_openai_pass_through_handler(
        endpoint=endpoint,
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        base_target_url=base_target_url,
        api_key=azure_api_key,
        custom_llm_provider=litellm.LlmProviders.AZURE,
    )


from abc import ABC, abstractmethod

_VERTEX_LOCATION_REQUIRED_DETAIL: Final = (
    "No Vertex AI location for this request. Include /projects/<project>/locations/<location>/ in the "
    "route, set vertex_location in default_vertex_config (or DEFAULT_VERTEXAI_LOCATION), or add the "
    "model to model_list with use_in_pass_through: true."
)


class BaseVertexAIPassThroughHandler(ABC):
    @staticmethod
    @abstractmethod
    def get_default_base_target_url(vertex_location: str | None) -> str:
        pass


class VertexAIDiscoveryPassThroughHandler(BaseVertexAIPassThroughHandler):
    @staticmethod
    def get_default_base_target_url(vertex_location: str | None) -> str:
        return "https://discoveryengine.googleapis.com/"


class VertexAIPassThroughHandler(BaseVertexAIPassThroughHandler):
    @staticmethod
    def get_default_base_target_url(vertex_location: str | None) -> str:
        if vertex_location is None:
            raise HTTPException(status_code=400, detail=_VERTEX_LOCATION_REQUIRED_DETAIL)
        return get_vertex_base_url(vertex_location)


def get_vertex_base_url(vertex_location: str | None) -> str:
    """
    Base URL for Vertex AI pass-through (trailing slash for URL joining).

    Keep location rules aligned with ``litellm.llms.vertex_ai.common_utils.get_vertex_base_url``.
    """
    if vertex_location == "global":
        return "https://aiplatform.googleapis.com/"
    if vertex_location is None:
        raise ValueError("vertex_location is required")
    if not re.match(r"^[a-z][a-z0-9-]*$", vertex_location):
        raise ValueError("Invalid vertex_location format")
    if "-" not in vertex_location:
        return f"https://aiplatform.{vertex_location}.rep.googleapis.com/"
    return f"https://{vertex_location}-aiplatform.googleapis.com/"


async def get_vertex_ai_allowed_incoming_headers(request: Request) -> Mapping[str, str]:
    """
    Extract only the allowed headers from incoming request for Vertex AI pass-through.

    Uses an allowlist approach for security - only forwards headers we explicitly trust.
    This prevents accidentally forwarding sensitive headers like the LiteLLM auth token.

    Args:
        request: The FastAPI request object

    Returns:
        dict: Headers dictionary with only allowed headers
    """
    from litellm.proxy.litellm_pre_call_utils import (
        configured_proxy_key_header,
        filter_iap_provider_headers,
        without_configured_proxy_header,
    )

    incoming_headers: Final = without_configured_proxy_header(request.headers, configured_proxy_key_header())
    headers: Final = {
        name: incoming_headers[name] for name in ALLOWED_VERTEX_AI_PASSTHROUGH_HEADERS if name in incoming_headers
    }
    return await filter_iap_provider_headers(request, headers, _proxy_general_settings())


def _is_vertex_anthropic_count_tokens_route(endpoint: str) -> bool:
    return endpoint.rsplit("/", 1)[-1].split(":", 1)[0] == "count-tokens"


_VERTEX_DROPPED_ANTHROPIC_BETAS_SETTING: Final = "vertex_ai_pass_through_drop_anthropic_betas"
_VERTEX_DROPPED_ANTHROPIC_BETAS: Final[TypeAdapter[frozenset[str] | None]] = TypeAdapter(frozenset[str] | None)
_ANTHROPIC_BETA_REQUEST_HEADERS: Final = ("anthropic-beta", f"{PASS_THROUGH_HEADER_PREFIX}anthropic-beta")


def _vertex_dropped_anthropic_betas(
    general_settings: Mapping[str, object], request_headers: Mapping[str, str]
) -> frozenset[str]:
    if not any(name in request_headers for name in _ANTHROPIC_BETA_REQUEST_HEADERS):
        return frozenset()
    try:
        configured: Final = _VERTEX_DROPPED_ANTHROPIC_BETAS.validate_python(
            general_settings.get(_VERTEX_DROPPED_ANTHROPIC_BETAS_SETTING)
        )
    except ValidationError as error:
        raise HTTPException(
            status_code=500,
            detail=f"general_settings.{_VERTEX_DROPPED_ANTHROPIC_BETAS_SETTING} must be a list of strings",
        ) from error
    listed_betas: Final = (beta.strip() for beta in ",".join(configured or ()).split(","))
    return frozenset(beta for beta in listed_betas if beta)


def _upstream_vertex_header_value(name: str, value: str, dropped_anthropic_betas: frozenset[str]) -> str | None:
    if name.lower() != "anthropic-beta":
        return value
    betas: Final = tuple(beta.strip() for beta in value.split(","))
    if dropped_anthropic_betas.isdisjoint(betas):
        return value
    return ",".join(beta for beta in betas if beta and beta not in dropped_anthropic_betas) or None


def _without_dropped_anthropic_betas(
    dropped_anthropic_betas: frozenset[str], headers: Mapping[str, str]
) -> Mapping[str, str]:
    upstream_values: Final = (
        (name, _upstream_vertex_header_value(name, value, dropped_anthropic_betas)) for name, value in headers.items()
    )
    return MappingProxyType({name: value for name, value in upstream_values if value is not None})


def _upstream_headers_for_vertex_route(endpoint: str, headers: Mapping[str, str]) -> Mapping[str, str]:
    if not _is_vertex_anthropic_count_tokens_route(endpoint):
        return headers
    return MappingProxyType({name: value for name, value in headers.items() if name.lower() != "anthropic-beta"})


_VERTEX_BODY_LABELLED_METHODS: Final = frozenset(
    {"generateContent", "streamGenerateContent", "predict", "predictLongRunning", "batchPredictionJobs"}
)
_VERTEX_HEADER_LABELLED_METHODS: Final = frozenset({"rawPredict", "streamRawPredict"})
_VERTEX_HEADER_LABELLED_PUBLISHERS: Final = frozenset({"anthropic", "mistralai"})

VertexLabelPlacement: TypeAlias = Literal["header", "body", "caller_body"]


def _vertex_publisher(segments: tuple[str, ...]) -> str | None:
    match segments[-4:]:
        case ("publishers", publisher, "models", _):
            return publisher
        case _:
            return None


def _vertex_label_placement(http_method: str, endpoint: str) -> VertexLabelPlacement | None:
    if http_method != "POST":
        return None
    segments: Final = tuple(endpoint.strip("/").split("/"))
    method: Final = segments[-1].partition(":")[2] or segments[-1]
    if method in _VERTEX_HEADER_LABELLED_METHODS:
        return "header" if _vertex_publisher(segments) in _VERTEX_HEADER_LABELLED_PUBLISHERS else None
    return "body" if method in _VERTEX_BODY_LABELLED_METHODS else "caller_body"


def _without_vertex_labels_header(headers: Mapping[str, str]) -> Mapping[str, str]:
    return {name: value for name, value in headers.items() if not is_vertex_labels_header(name)}


def _with_vertex_body_labels(
    allowed_fields: tuple[str, ...],
    headers: Mapping[str, str],
    body: Mapping[str, object],
    litellm_params: Mapping[str, object],
) -> UpstreamRequest:
    resolved: Final = resolve_vertex_request_labels(
        allowed_fields, body.get("labels"), litellm_params, VERTEX_REQUEST_LABELS_MAX
    )
    unlabelled: Final = {key: value for key, value in body.items() if key != "labels"}
    labelled_body: Final = {**unlabelled, "labels": dict(resolved)} if resolved else unlabelled
    return _without_vertex_labels_header(headers), labelled_body


def _with_vertex_labels_header(
    allowed_fields: tuple[str, ...],
    headers: Mapping[str, str],
    body: Mapping[str, object] | None,
    litellm_params: Mapping[str, object],
) -> UpstreamRequest:
    caller_labels: Final = body.get("labels") if body is not None else None
    labels_header: Final = vertex_partner_labels_header(allowed_fields, caller_labels, headers, litellm_params)
    unlabelled_headers: Final = _without_vertex_labels_header(headers)
    unlabelled_body: Final = None if body is None else {key: value for key, value in body.items() if key != "labels"}
    if labels_header is None:
        return unlabelled_headers, unlabelled_body
    return {**unlabelled_headers, VERTEX_LABELS_HEADER: labels_header}, unlabelled_body


def _with_vertex_request_labels(
    placement: VertexLabelPlacement | None,
    headers: Mapping[str, str],
    body: Mapping[str, object] | None,
    litellm_params: Mapping[str, object],
) -> UpstreamRequest:
    allowed_fields: Final = vertex_request_label_fields()
    if not allowed_fields:
        return headers, body
    match placement:
        case "header":
            return _with_vertex_labels_header(allowed_fields, headers, body, litellm_params)
        case "body" if body is not None:
            return _with_vertex_body_labels(allowed_fields, headers, body, litellm_params)
        case "caller_body" if body is not None and "labels" in body:
            return _with_vertex_body_labels(allowed_fields, headers, body, litellm_params)
        case _:
            return headers, body


def get_vertex_pass_through_handler(
    call_type: Literal["discovery", "aiplatform"],
) -> BaseVertexAIPassThroughHandler:
    if call_type == "discovery":
        return VertexAIDiscoveryPassThroughHandler()
    elif call_type == "aiplatform":
        return VertexAIPassThroughHandler()
    else:
        raise ValueError(f"Invalid call type: {call_type}")


def _override_vertex_params_from_router_credentials(
    router_credentials: LiteLLM_ManagedVectorStore | None,
    vertex_project: str | None,
    vertex_location: str | None,
) -> tuple[str | None, str | None]:
    """
    Override vertex_project and vertex_location with values from router_credentials if available.

    Args:
        router_credentials: Optional vector store credentials from registry (LiteLLM_ManagedVectorStore)
        vertex_project: Current vertex project ID (from URL)
        vertex_location: Current vertex location (from URL)

    Returns:
        tuple of (vertex_project, vertex_location) with overridden values if applicable
    """
    if router_credentials is None:
        return vertex_project, vertex_location

    verbose_proxy_logger.debug("Using vector store credentials to override vertex project and location")

    litellm_params: Final = _string_keyed_mapping(router_credentials.get("litellm_params"))
    if not litellm_params:
        verbose_proxy_logger.warning("Vector store credentials found but litellm_params is empty")
        return vertex_project, vertex_location

    # Extract vertex_project and vertex_location from litellm_params
    vector_store_project: Final = _optional_str(litellm_params.get("vertex_project"))
    vector_store_location: Final = _optional_str(litellm_params.get("vertex_location"))

    if vector_store_project:
        verbose_proxy_logger.debug(
            "Overriding vertex_project from URL (%s) with vector store value: %s",
            vertex_project,
            vector_store_project,
        )
    else:
        verbose_proxy_logger.warning("Vector store credentials found but missing vertex_project in litellm_params")

    if vector_store_location:
        verbose_proxy_logger.debug(
            "Overriding vertex_location from URL (%s) with vector store value: %s",
            vertex_location,
            vector_store_location,
        )
    else:
        verbose_proxy_logger.warning("Vector store credentials found but missing vertex_location in litellm_params")

    return vector_store_project or vertex_project, vector_store_location or vertex_location


_CREDENTIALLESS_VERTEX_MISSING_CREDENTIAL_DETAIL: Final = (
    "No Vertex AI credential is configured on this proxy and the request carried no upstream "
    "Google credential. The LiteLLM virtual key is not forwarded to Google. Configure a Vertex "
    "credential (DEFAULT_VERTEXAI_PROJECT / DEFAULT_VERTEXAI_LOCATION / DEFAULT_VERTEXAI_CREDENTIALS, "
    "or a model with use_in_pass_through: true), or send your own Google OAuth token in the "
    "Authorization header."
)


def _normalize_credential_value(value: str) -> str:
    normalized: Final = value.strip()
    parts: Final = normalized.split(maxsplit=1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return (get_bearer_token(normalized) or normalized).strip()


_VERTEX_UPSTREAM_CREDENTIAL_HEADERS: Final = frozenset({"authorization", "x-goog-api-key"})
_HEADERS_NEVER_FORWARDED_TO_VERTEX: Final = frozenset({"content-length", "host"}) | (
    SpecialHeaders.litellm_credential_header_names() - _VERTEX_UPSTREAM_CREDENTIAL_HEADERS
)

_CREDENTIALLESS_ANTHROPIC_MISSING_CREDENTIAL_DETAIL: Final = (
    "No Anthropic credential is configured on this proxy and the request carried no upstream "
    "Anthropic credential. The LiteLLM virtual key is not forwarded to Anthropic. Configure an "
    "Anthropic credential (ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN, or a model with "
    "use_in_pass_through: true), or send your own Anthropic API key in the x-api-key header or "
    "your own Anthropic OAuth token in the Authorization header."
)

_ANTHROPIC_UPSTREAM_CREDENTIAL_HEADERS: Final = frozenset({"authorization", "x-api-key"})
_HEADERS_NEVER_FORWARDED_TO_ANTHROPIC: Final = frozenset({"content-length", "host", "accept-encoding"}) | (
    SpecialHeaders.litellm_credential_header_names() - _ANTHROPIC_UPSTREAM_CREDENTIAL_HEADERS
)
_HEADERS_NEVER_FORWARDED_TO_BEDROCK: Final = (
    frozenset({"content-length", "host", "accept-encoding"}) | SpecialHeaders.litellm_credential_header_names()
)


_MAPPED_ROUTE_CALLER_KEY_HEADER: Final = "litellm_user_api_key"


def _operator_configured_caller_key_header_names() -> tuple[str, ...]:
    """Operator-configured header names ``user_api_key_auth`` reads the caller's key from."""
    from litellm.proxy.proxy_server import general_settings

    custom_key_header: Final = general_settings.get("litellm_key_header_name")
    override: Final = (custom_key_header.lower(),) if isinstance(custom_key_header, str) else ()
    pass_through_endpoints: Final = general_settings.get("pass_through_endpoints")
    endpoints: Final = pass_through_endpoints if isinstance(pass_through_endpoints, list) else ()
    pass_through: Final = tuple(
        dict.fromkeys(
            headers["litellm_user_api_key"].lower()
            for endpoint in endpoints
            if isinstance(endpoint, dict)
            for headers in (endpoint.get("headers"),)
            if isinstance(headers, dict) and isinstance(headers.get("litellm_user_api_key"), str)
        )
    )
    return override + pass_through


def _is_authenticated_caller_secret(value: str, user_api_key_dict: UserAPIKeyAuth) -> bool:
    """Whether a header value is the master key, the JWT that authenticated, or the key stored as ``api_key``.

    A proxy in no-auth dev mode without custom auth authenticated nothing, so none of the caller's values is one.
    """
    from litellm.proxy.proxy_server import general_settings, master_key, user_custom_auth

    normalized: Final = _normalize_credential_value(value)
    if master_key is not None and hmac.compare_digest(normalized.encode(), master_key.encode()):
        return True
    jwt_claims: Final = user_api_key_dict.jwt_claims
    if jwt_claims and proxy_jwt.presents_claims(normalized, jwt_claims):
        return True
    if is_no_auth_dev_mode(master_key, general_settings) and user_custom_auth is None:
        return False
    authenticated_key: Final = user_api_key_dict.api_key
    if authenticated_key is None:
        return False
    stored_representation: Final = UserAPIKeyAuth._safe_hash_litellm_api_key(normalized)  # pyright: ignore[reportPrivateUsage]  # the exact transform auth applied when it stored api_key
    return hmac.compare_digest(stored_representation.encode(), authenticated_key.encode()) or hmac.compare_digest(
        hash_token(normalized).encode(), authenticated_key.encode()
    )


def _caller_key_header_names() -> frozenset[str]:
    return frozenset((_MAPPED_ROUTE_CALLER_KEY_HEADER, *_operator_configured_caller_key_header_names()))


def redact_caller_secrets(headers: Mapping[str, str], user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, str]:
    key_headers: Final = _caller_key_header_names()
    return {
        name: REDACTED_HEADER_VALUE
        if name.lower() in key_headers
        or name.lower().startswith(PASS_THROUGH_HEADER_PREFIX)
        or _is_authenticated_caller_secret(value, user_api_key_dict)
        else value
        for name, value in headers.items()
    }


async def caller_headers_without_litellm_secrets(
    request: Request, user_api_key_dict: UserAPIKeyAuth, never_forwarded: frozenset[str]
) -> Mapping[str, str]:
    from litellm.proxy.litellm_pre_call_utils import filter_iap_provider_headers
    from litellm.proxy.proxy_server import general_settings_view

    incoming: Final = safe_get_request_headers(request)
    dropped_by_name: Final = never_forwarded | _caller_key_header_names()
    caller_headers: Final = {
        name: value
        for name, value in incoming.items()
        if name not in dropped_by_name and not _is_authenticated_caller_secret(value, user_api_key_dict)
    }
    return MappingProxyType(await filter_iap_provider_headers(request, caller_headers, general_settings_view()))


async def _forwarded_headers_for_credentialless_vertex_passthrough(
    request: Request, user_api_key_dict: UserAPIKeyAuth
) -> Mapping[str, str]:
    """Caller headers to forward on the bring-your-own-credentials Vertex branch, minus LiteLLM secrets."""
    forwarded: Final = await caller_headers_without_litellm_secrets(
        request, user_api_key_dict, _HEADERS_NEVER_FORWARDED_TO_VERTEX
    )
    if _VERTEX_UPSTREAM_CREDENTIAL_HEADERS.isdisjoint(forwarded):
        raise HTTPException(status_code=401, detail=_CREDENTIALLESS_VERTEX_MISSING_CREDENTIAL_DETAIL)
    return forwarded


async def anthropic_route_auth_header() -> Mapping[str, str] | None:
    credential: Final = passthrough_endpoint_router.get_credentials(custom_llm_provider="anthropic", region_name=None)
    return await AnthropicModelInfo.aget_auth_header(credential or None, allow_workload_identity=True)


async def anthropic_route_uses_client_oauth(request: Request, user_api_key_dict: UserAPIKeyAuth) -> bool:
    route: Final = normalize_route_for_root_path(request.url.path) or request.url.path
    if route.startswith("/anthropic/claude-code/"):
        return is_anthropic_oauth_key(request.headers.get("authorization"))
    await _upstream_headers_for_anthropic_route(request, user_api_key_dict, await anthropic_route_auth_header())
    return getattr(request.state, ANTHROPIC_CLIENT_OAUTH_STATE_KEY, False) is True


async def _upstream_headers_for_anthropic_route(
    request: Request, user_api_key_dict: UserAPIKeyAuth, proxy_auth_header: Mapping[str, str] | None
) -> Mapping[str, str]:
    setattr(request.state, ANTHROPIC_CLIENT_OAUTH_STATE_KEY, False)
    caller_headers: Final = await caller_headers_without_litellm_secrets(
        request, user_api_key_dict, _HEADERS_NEVER_FORWARDED_TO_ANTHROPIC
    )
    if proxy_auth_header is None:
        if _ANTHROPIC_UPSTREAM_CREDENTIAL_HEADERS.isdisjoint(caller_headers):
            raise HTTPException(status_code=401, detail=_CREDENTIALLESS_ANTHROPIC_MISSING_CREDENTIAL_DETAIL)
        setattr(
            request.state,
            ANTHROPIC_CLIENT_OAUTH_STATE_KEY,
            is_anthropic_oauth_key(caller_headers.get("authorization"))
            or is_anthropic_oauth_key(caller_headers.get("x-api-key")),
        )
        return caller_headers
    forwarded: Final = MappingProxyType(
        {name: value for name, value in caller_headers.items() if name not in _ANTHROPIC_UPSTREAM_CREDENTIAL_HEADERS}
    )
    caller_beta, credential_beta = caller_headers.get("anthropic-beta"), proxy_auth_header.get("anthropic-beta")
    merged_beta: Final = (
        {"anthropic-beta": merge_anthropic_beta_headers(caller_beta, credential_beta)}
        if caller_beta and credential_beta
        else {}
    )
    return MappingProxyType({**forwarded, **proxy_auth_header, **merged_beta})


async def _upstream_headers_for_bedrock_agent_runtime_route(
    request: Request, user_api_key_dict: UserAPIKeyAuth, signed_headers: Mapping[str, object]
) -> Mapping[str, object]:
    caller_headers: Final = await caller_headers_without_litellm_secrets(
        request,
        user_api_key_dict,
        _HEADERS_NEVER_FORWARDED_TO_BEDROCK | frozenset(name.lower() for name in signed_headers),
    )
    return MappingProxyType({**caller_headers, **signed_headers})


async def _prepare_vertex_auth_headers(
    request: Request,
    vertex_credentials: VertexPassThroughCredentials | None,
    router_credentials: LiteLLM_ManagedVectorStore | None,
    vertex_project: str | None,
    vertex_location: str | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> tuple[Mapping[str, str], bool, str | None, str | None]:
    """
    Prepare authentication headers for Vertex AI pass-through requests.

    Args:
        request: FastAPI request object
        vertex_credentials: Vertex AI credentials from config
        router_credentials: Optional vector store credentials from registry
        vertex_project: Vertex project ID
        vertex_location: Vertex location
        user_api_key_dict: The caller's resolved authentication, so only the secret that
            authenticated them is stripped on the credential-less branch

    Returns:
        tuple containing:
            - headers: dict - Authentication headers to use
            - headers_passed_through: bool - Whether headers were passed through from request
            - vertex_project: str | None - Updated vertex project ID
            - vertex_location: str | None - Updated vertex location
    """
    vertex_llm_base: Final = VertexBase()
    headers_passed_through = False

    # Use headers from the incoming request if no vertex credentials are found
    if (vertex_credentials is None or vertex_credentials.vertex_project is None) and router_credentials is None:
        headers = await _forwarded_headers_for_credentialless_vertex_passthrough(request, user_api_key_dict)
        headers_passed_through = True
        verbose_proxy_logger.debug(
            "default_vertex_config not set, forwarding caller-provided headers %s", tuple(headers.keys())
        )
    else:
        if router_credentials is not None:
            vertex_credentials_str = None
        elif vertex_credentials is not None:
            # Use credentials from vertex_credentials
            # When vertex_credentials are provided (including default credentials),
            # use their project/location values if available
            if vertex_credentials.vertex_project is not None:
                vertex_project = vertex_credentials.vertex_project
            if vertex_credentials.vertex_location is not None:
                vertex_location = vertex_credentials.vertex_location
            vertex_credentials_str = vertex_credentials.vertex_credentials
        else:
            raise ValueError("No vertex credentials found")

        _auth_header, vertex_project = await vertex_llm_base.ensure_access_token_async(
            credentials=vertex_credentials_str,
            project_id=vertex_project,
            custom_llm_provider="vertex_ai_beta",
        )

        auth_header, _ = vertex_llm_base.get_token_and_url(
            model="",
            auth_header=_auth_header,
            gemini_api_key=None,
            vertex_credentials=vertex_credentials_str,
            vertex_project=vertex_project,
            vertex_location=vertex_location,
            stream=False,
            custom_llm_provider="vertex_ai_beta",
            api_base="",
        )

        # Use allowlist approach - only forward specific safe headers
        headers = dict(await get_vertex_ai_allowed_incoming_headers(request))
        # Add the Authorization header with vendor credentials
        headers["Authorization"] = f"Bearer {auth_header}"

    return (
        headers,
        headers_passed_through,
        vertex_project,
        vertex_location,
    )


async def _base_vertex_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    get_vertex_pass_through_handler: BaseVertexAIPassThroughHandler,
    general_settings: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    router_credentials: LiteLLM_ManagedVectorStore | None = None,
):
    from litellm.proxy.proxy_server import llm_router

    call_id: Final = str(uuid.uuid4())
    with contextlib.nullcontext() if llm_router is None else llm_router.reserving_picks(call_id):
        return await _relay_vertex_call(
            endpoint,
            request,
            fastapi_response,
            get_vertex_pass_through_handler,
            general_settings,
            user_api_key_dict,
            router_credentials,
            llm_router,
            call_id,
        )


async def _relay_vertex_call(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    get_vertex_pass_through_handler: BaseVertexAIPassThroughHandler,
    general_settings: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    router_credentials: LiteLLM_ManagedVectorStore | None,
    llm_router: litellm.Router | None,
    call_id: str,
) -> object:
    """
    Base function for Vertex AI passthrough routes.
    Handles common logic for all Vertex AI services.

    Default base_target_url is derived from ``get_vertex_base_url`` in this module
    (regional, ``global``, or multi-region ``.rep.`` hosts), with a trailing slash.

    Args:
        endpoint: The endpoint path
        request: FastAPI request object
        fastapi_response: FastAPI response object
        get_vertex_pass_through_handler: Handler for the specific Vertex AI service
        general_settings: Proxy general settings, read per request for the anthropic-beta values to drop
        user_api_key_dict: The caller the route authenticated
        router_credentials: Optional vector store credentials from registry (LiteLLM_ManagedVectorStore)
        llm_router: The proxy's router, which picks the deployment for a model in the URL
        call_id: The id the router's least-busy pick is reserved under
    """
    from litellm.llms.vertex_ai.common_utils import (
        construct_target_url,
        get_vertex_location_from_url,
        get_vertex_model_id_from_url,
        get_vertex_project_id_from_url,
    )

    encoded_endpoint = httpx.URL(endpoint).path
    verbose_proxy_logger.debug("requested endpoint %s", endpoint)
    headers: Mapping[str, str] = {}
    if router_credentials is not None:
        await assert_user_can_access_vector_store(
            vector_store=router_credentials,
            user_api_key_dict=user_api_key_dict,
        )

    vertex_project: str | None = get_vertex_project_id_from_url(endpoint)
    vertex_location: str | None = get_vertex_location_from_url(endpoint)

    # Override with vector store credentials if available
    vertex_project, vertex_location = _override_vertex_params_from_router_credentials(
        router_credentials=router_credentials,
        vertex_project=vertex_project,
        vertex_location=vertex_location,
    )

    # Check if model is in router config - always do this to resolve custom model names
    model_id: Final = get_vertex_model_id_from_url(endpoint)
    if model_id:
        if llm_router:
            # Resolve model configuration from router
            (
                encoded_endpoint,
                endpoint,
                vertex_project,
                vertex_location,
                resolved_deployment,
            ) = await _resolve_vertex_model_from_router(
                model_id=model_id,
                llm_router=llm_router,
                call_id=call_id,
                encoded_endpoint=encoded_endpoint,
                endpoint=endpoint,
                vertex_project=vertex_project,
                vertex_location=vertex_location,
            )
            if resolved_deployment is not None:
                setattr(
                    request.state, LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_INFO_STATE_KEY, resolved_deployment.model_info
                )
                setattr(
                    request.state, LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_NAME_STATE_KEY, resolved_deployment.model_name
                )

    vertex_credentials: Final = passthrough_endpoint_router.get_vertex_credentials(
        project_id=vertex_project,
        location=vertex_location,
    )

    # Prepare authentication headers
    (
        headers,
        headers_passed_through,
        vertex_project,
        vertex_location,
    ) = await _prepare_vertex_auth_headers(
        request=request,
        vertex_credentials=vertex_credentials,
        router_credentials=router_credentials,
        vertex_project=vertex_project,
        vertex_location=vertex_location,
        user_api_key_dict=user_api_key_dict,
    )

    base_target_url: Final = get_vertex_pass_through_handler.get_default_base_target_url(vertex_location)

    request_route: Final = encoded_endpoint
    verbose_proxy_logger.debug("request_route %s", request_route)

    # Ensure endpoint starts with '/' for proper URL construction
    if not encoded_endpoint.startswith("/"):
        encoded_endpoint = "/" + encoded_endpoint

    # Construct the full target URL using httpx
    updated_url: Final = construct_target_url(
        base_url=base_target_url,
        requested_route=encoded_endpoint,
        vertex_location=vertex_location,
        vertex_project=vertex_project,
    )

    verbose_proxy_logger.debug("updated url %s", updated_url)

    ## check for streaming
    target = str(updated_url)
    if ":rawPredict" in target or ":streamRawPredict" in target:
        is_streaming_request = await is_streaming_request_fn(request)
    else:
        is_streaming_request = "stream" in target
    if is_streaming_request:
        target += "?alt=sse"

    ## CREATE PASS-THROUGH
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=target,
        custom_headers=_upstream_headers_for_vertex_route(endpoint, headers),
        is_streaming_request=is_streaming_request,
        upstream_headers_filter=partial(
            _without_dropped_anthropic_betas, _vertex_dropped_anthropic_betas(general_settings, request.headers)
        ),
        upstream_request_filter=partial(
            _with_vertex_request_labels, _vertex_label_placement(request.method, updated_url.path)
        ),
        late_sse_framing=(GOOGLE_LATE_SSE_FRAMING if "streamGenerateContent" in endpoint else OPENAI_LATE_SSE_FRAMING),
    )  # dynamically construct pass-through endpoint based on incoming path

    try:
        received_value: Final = await endpoint_func(
            request,
            fastapi_response,
            user_api_key_dict,
        )
    except ProxyException as e:
        if headers_passed_through:
            e.message = f"No credentials found on proxy for project_name={vertex_project} + location={vertex_location}, check `/model/info` for allowed project + region combinations with `use_in_pass_through: true`. Headers were passed through directly but request failed with error: {e.message}"
        raise e

    return received_value


async def _authenticate_vertex_caller(
    request: Request,
    authorization: Annotated[str | None, Security(api_key_header)],
    litellm_api_key: Annotated[str | None, Security(custom_litellm_key_header)],
) -> UserAPIKeyAuth:
    return await user_api_key_auth(
        request=request,
        api_key=authorization,  # pyright: ignore[reportArgumentType]  # its own Security default is None when unset
        custom_litellm_key_header=litellm_api_key,
    )


async def _vertex_search_fallback_request(
    matched: re.Match[str], target: VectorStoreTarget, request: httpx.Request
) -> httpx.Request:
    litellm_params: Final = with_named_credential(target.params)
    token, project = await VertexBase().ensure_access_token_async(
        credentials=_optional_str(litellm_params.get("vertex_credentials")),
        project_id=_optional_str(litellm_params.get("vertex_project")),
        custom_llm_provider="vertex_ai",
    )
    location: Final = _optional_str(litellm_params.get("vertex_location")) or matched["location"]
    path: Final = "/".join(
        (
            matched["version"],
            "projects",
            quote(project, safe=""),
            "locations",
            quote(location, safe=""),
            "collections",
            matched["collection"],
            "dataStores",
            quote(native_store_id(target), safe=""),
            "servingConfigs",
            f"{matched['serving_config']}:search",
        )
    )
    base_target_url: Final = get_vertex_pass_through_handler(call_type="discovery").get_default_base_target_url(
        location
    )
    return retargeted_request(request, base_target_url + path, {"Authorization": f"Bearer {token}"})


@router.api_route(
    "/vertex_ai/discovery/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Vertex AI Pass-through", "pass-through"],
)
async def vertex_discovery_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(_authenticate_vertex_caller)],
):
    """
    Call any vertex discovery endpoint using the proxy.

    Just use `{PROXY_BASE_URL}/vertex_ai/discovery/{endpoint:path}`

    Target url: `https://discoveryengine.googleapis.com`
    """
    import re

    # Extract vector store ID from endpoint if present (e.g., dataStores/test-litellm-app_1761094730750)
    vector_store_credentials: LiteLLM_ManagedVectorStore | None = None
    vector_store_id_match: Final = re.search(r"dataStores/([^/]+)", endpoint)

    if vector_store_id_match:
        vector_store_id: Final = vector_store_id_match.group(1)
        verbose_proxy_logger.debug("Extracted vector store ID from endpoint: %s", vector_store_id)

        # Retrieve LiteLLM-managed vector store credentials if the datastore id
        # is registered with LiteLLM. Unknown datastore ids keep the existing
        # direct Vertex pass-through behavior.
        vector_store_credentials = await get_litellm_managed_vector_store(vector_store_id=vector_store_id)

        if vector_store_credentials:
            verbose_proxy_logger.debug("Found vector store credentials for ID: %s", vector_store_id)
        else:
            verbose_proxy_logger.debug(
                "Vector store ID %s found in endpoint but no credentials found in registry",
                vector_store_id,
            )

    vertex_search: Final = VERTEX_SEARCH_PATH.fullmatch(endpoint.strip("/")) if request.method == "POST" else None
    if vector_store_credentials is not None and vertex_search is not None:
        await set_passthrough_fallback_plan(
            request,
            vector_store_credentials,
            user_api_key_dict,
            provider="vertex_ai",
            build_request=partial(_vertex_search_fallback_request, vertex_search),
        )

    discovery_handler: Final = get_vertex_pass_through_handler(call_type="discovery")
    return await _base_vertex_proxy_route(
        endpoint=endpoint,
        request=request,
        fastapi_response=fastapi_response,
        get_vertex_pass_through_handler=discovery_handler,
        general_settings=_proxy_general_settings(),
        user_api_key_dict=user_api_key_dict,
        router_credentials=vector_store_credentials,
    )


@router.api_route(
    "/vertex-ai/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Vertex AI Pass-through", "pass-through"],
    include_in_schema=False,
)
@router.api_route(
    "/vertex_ai/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Vertex AI Pass-through", "pass-through"],
)
async def vertex_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(_authenticate_vertex_caller)],
):
    """
    Call LiteLLM proxy via Vertex AI SDK.

    [Docs](https://docs.litellm.ai/docs/pass_through/vertex_ai)
    """
    ai_platform_handler: Final = get_vertex_pass_through_handler(call_type="aiplatform")

    return await _base_vertex_proxy_route(
        endpoint=endpoint,
        request=request,
        fastapi_response=fastapi_response,
        get_vertex_pass_through_handler=ai_platform_handler,
        general_settings=_proxy_general_settings(),
        user_api_key_dict=user_api_key_dict,
    )


_OPENAI_WS_TOKEN_EXCHANGE_FAILED_REASON: Final = "OpenAI workload identity token exchange failed"


def openai_passthrough_base_url() -> str:
    return os.getenv("OPENAI_API_BASE") or "https://api.openai.com/"


def openai_api_key_headers(api_key: str | None) -> Mapping[str, str]:
    return {} if api_key is None else {"authorization": f"Bearer {api_key}", "api-key": api_key}


async def openai_passthrough_poll_headers(base_target_url: str) -> Mapping[str, str] | None:
    api_key: Final = await openai_passthrough_credential(base_target_url)
    return None if api_key is None else openai_api_key_headers(api_key)


async def fal_ai_passthrough_poll_headers(base_target_url: str) -> Mapping[str, str] | None:
    api_key: Final = passthrough_endpoint_router.get_credentials(custom_llm_provider="fal_ai", region_name=None)
    return None if api_key is None else {"Authorization": f"Key {api_key}"}


_VERTEX_INTERACTIONS_TARGET: Final = re.compile(
    r"/projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+)/interactions"
)


def _same_origin(url: httpx.URL, base_url: str) -> bool:
    base: Final = httpx.URL(base_url)
    return (url.scheme, url.host, url.port) == (base.scheme, base.host, base.port)


def _is_vertex_interactions_host(url: httpx.URL, location: str) -> bool:
    try:
        return _same_origin(url, get_vertex_base_url(location))
    except ValueError:
        return False


async def interactions_passthrough_poll_headers(url: httpx.URL) -> Mapping[str, str] | None:
    vertex_target: Final = _VERTEX_INTERACTIONS_TARGET.search(url.path)
    if vertex_target is None:
        if not _same_origin(url, os.getenv("GEMINI_API_BASE") or "https://generativelanguage.googleapis.com"):
            return None
        gemini_api_key: Final = passthrough_endpoint_router.get_credentials(
            custom_llm_provider=litellm.LlmProviders.GEMINI.value, region_name=None
        )
        return None if gemini_api_key is None else {"x-goog-api-key": gemini_api_key}
    if not _is_vertex_interactions_host(url, vertex_target["location"]):
        return None
    vertex_credentials: Final = passthrough_endpoint_router.get_vertex_credentials(
        project_id=vertex_target["project"], location=vertex_target["location"]
    )
    if vertex_credentials is None or vertex_credentials.vertex_project is None:
        return None
    access_token, _ = await VertexBase().ensure_access_token_async(
        credentials=vertex_credentials.vertex_credentials,
        project_id=vertex_credentials.vertex_project,
        custom_llm_provider="vertex_ai_beta",
    )
    return {"authorization": f"Bearer {access_token}"}


async def openai_passthrough_credential(base_target_url: str) -> str | None:
    static_api_key: Final = normalize_nonempty_secret_str(
        passthrough_endpoint_router.get_credentials(
            custom_llm_provider=litellm.LlmProviders.OPENAI.value,
            region_name=None,
        )
    )
    if static_api_key is not None:
        return static_api_key
    return await get_workload_identity_bearer_token_for_api_base(base_target_url)


@router.api_route(
    "/openai/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["OpenAI Pass-through", "pass-through"],
)
async def openai_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Pass-through endpoint for OpenAI API calls.

    Available on both routes:
    - /openai/{endpoint:path} - Standard OpenAI passthrough route
    - /openai_passthrough/{endpoint:path} - Dedicated passthrough route (recommended for Responses API)

    Use /openai_passthrough/* when you need guaranteed passthrough to OpenAI without conflicts
    with LiteLLM's native implementations (e.g., for the Responses API at /v1/responses).

    Examples:
        Standard route:
        - /openai/v1/chat/completions

        Dedicated passthrough (for Responses API):
        - /openai_passthrough/v1/responses
        - /openai_passthrough/v1/responses/{response_id}
        - /openai_passthrough/v1/responses/{response_id}/input_items

    [Docs](https://docs.litellm.ai/docs/pass_through/openai_passthrough)
    """
    base_target_url: Final = openai_passthrough_base_url()
    openai_api_key: Final = await openai_passthrough_credential(base_target_url)
    if openai_api_key is None:
        raise Exception("Required 'OPENAI_API_KEY' in environment to make pass-through calls to OpenAI.")

    return await BaseOpenAIPassThroughHandler.base_openai_pass_through_handler(
        endpoint=endpoint,
        request=request,
        fastapi_response=fastapi_response,
        user_api_key_dict=user_api_key_dict,
        base_target_url=base_target_url,
        api_key=openai_api_key,
        custom_llm_provider=litellm.LlmProviders.OPENAI,
    )


def _join_url_paths(base_url: httpx.URL, path: str, custom_llm_provider: litellm.LlmProviders) -> str:
    """
    Properly joins a base URL with a path, preserving any existing path in the base URL.
    """
    # Combine paths via the shared helper so any '..' in the path cannot
    # climb above the configured base path.
    joined_path_str = str(
        base_url.copy_with(path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, path))
    )

    # Apply OpenAI-specific path handling for both branches
    if custom_llm_provider == litellm.LlmProviders.OPENAI and "/v1/" not in joined_path_str:
        # Insert v1 after api.openai.com for OpenAI requests
        joined_path_str = joined_path_str.replace("api.openai.com/", "api.openai.com/v1/")

    return joined_path_str


@dataclass(frozen=True, slots=True)
class _OpenAIWebsocketRefusal:
    close_reason: str
    message: str


class _OpenAIWebsocketErrorDetail(TypedDict):
    type: ReadOnly[Literal["invalid_request_error"]]
    message: ReadOnly[str]


class _OpenAIWebsocketErrorFrame(TypedDict):
    type: ReadOnly[Literal["error"]]
    error: ReadOnly[_OpenAIWebsocketErrorDetail]


_OPENAI_WS_UNAVAILABLE_AUTH_REFUSAL: Final = (
    "This gateway could not authorize the model named in this frame, so the session was closed. Try again, "
    "and ask a proxy admin to check the gateway logs if it keeps happening."
)

_OPENAI_WS_ALIASED_MODEL_REFUSAL: Final = (
    "This key cannot use a model alias over OpenAI websocket passthrough. The passthrough sends each frame to "
    "OpenAI unchanged, so name the model this key may use directly."
)

_OPENAI_WS_DISABLED_REFUSAL: Final = _OpenAIWebsocketRefusal(
    close_reason="OpenAI websocket passthrough is disabled",
    message=(
        "OpenAI websocket passthrough is disabled on this gateway. A proxy admin can turn it on by "
        "setting general_settings.enable_openai_websocket_passthrough to true."
    ),
)


def _is_openai_websocket_passthrough_enabled(general_settings: Mapping[str, object]) -> bool:
    setting: Final = general_settings.get("enable_openai_websocket_passthrough")
    if isinstance(setting, str):
        return str_to_bool(setting) is True
    return setting is True


def _openai_websocket_refusal(general_settings: Mapping[str, object]) -> _OpenAIWebsocketRefusal | None:
    if not _is_openai_websocket_passthrough_enabled(general_settings):
        return _OPENAI_WS_DISABLED_REFUSAL
    return None


class _WebsocketRelay(Protocol):
    async def __call__(
        self,
        *,
        websocket: WebSocket,
        target: str,
        custom_headers: dict[str, str],  # mutable-ok: the relay takes a plain dict of upstream headers
        user_api_key_dict: UserAPIKeyAuth,
        forward_headers: bool,
        endpoint: str,
        accept_websocket: bool,
        client_frame_model_gate: WebsocketFrameModelGate | None = None,
        upstream_frame_kind: WebsocketUpstreamFrameClassifier | None = None,
        meter: WebSocketSessionMeter | None = None,
        model: str | None = None,
        prepare_session: Callable[[], Awaitable[ConfiguredWebSocketSession | None]] | None = None,
    ) -> None: ...


def _websocket_relay() -> _WebsocketRelay:
    return websocket_passthrough_request


def _proxy_error_type(denial: ProxyException) -> str:
    return denial.type.value if isinstance(denial.type, ProxyErrorTypes) else denial.type


FrameModelAuthorizer: TypeAlias = Callable[[WebSocket, str], Awaitable[UserAPIKeyAuth]]


def _frame_model_authorizer() -> FrameModelAuthorizer:
    return user_api_key_auth_accepted_websocket_for_model


def _proxy_model_list() -> Sequence[object] | None:
    from litellm.proxy import proxy_server

    return as_object_list(attribute_or_none(proxy_server, "llm_model_list"))


def _gateway_remaps_model(model: str, frame_auth: UserAPIKeyAuth, llm_router: Router | None) -> bool:
    alias_maps: Final = (
        key_model_aliases_for_auth_check(frame_auth) or {},
        team_model_aliases_for_auth_check(frame_auth) or {},
        alias_map(litellm.model_alias_map),
    )
    targets: Final = (
        *(aliases.get(model) for aliases in alias_maps),
        llm_router.registry().resolve(model, kind="alias") if llm_router is not None else None,
    )
    return any(target not in (None, model) for target in targets)


def _aliased_model_verdict(
    allowed: WebsocketFrameModelAllowed, probe: WebsocketFrameModelVerdict
) -> WebsocketFrameModelVerdict:
    match probe:
        case WebsocketFrameModelRefused(error_type=error_type) if error_type.endswith("_model_access_denied"):
            return WebsocketFrameModelRefused(message=_OPENAI_WS_ALIASED_MODEL_REFUSAL, error_type=error_type)
        case WebsocketFrameModelRefused():
            return probe
        case WebsocketFrameModelAllowed():
            return allowed


def _proxy_frame_model_gate(
    authorize_frame_model: Annotated[FrameModelAuthorizer, Depends(_frame_model_authorizer)],
) -> WebsocketFrameModelGate:
    from litellm.proxy import proxy_server
    from litellm.proxy.spend_tracking.budget_reservation import release_or_invalidate_budget_reservation

    async def authorize(websocket: WebSocket, model: str) -> WebsocketFrameModelVerdict:
        connect_reservation: Final = attribute_or_none(websocket.state, "budget_reservation")
        await release_or_invalidate_budget_reservation(
            budget_reservation=connect_reservation if isinstance(connect_reservation, dict) else None
        )
        frame_auth: Final = await authorize_frame_model(websocket, model)
        access_groups: Final = tuple(frame_auth.matched_model_access_groups or ())
        llm_router: Final = proxy_server.llm_router
        try:
            await can_key_call_resolved_model(
                model=model, llm_model_list=_proxy_model_list(), valid_token=frame_auth, llm_router=llm_router
            )
            await can_agent_call_model(
                model=model,
                valid_token=frame_auth,
                llm_router=llm_router,
                prisma_client=proxy_server.prisma_client,
                user_api_key_cache=proxy_server.user_api_key_cache,
                proxy_logging_obj=proxy_server.proxy_logging_obj,
            )
        finally:
            await release_or_invalidate_budget_reservation(budget_reservation=frame_auth.budget_reservation)
        allowed: Final = WebsocketFrameModelAllowed(access_groups=access_groups)
        if not _gateway_remaps_model(model, frame_auth, llm_router):
            return allowed
        return _aliased_model_verdict(allowed, await gate(websocket, STORED_PROMPT_PROBE_MODEL))

    async def gate(websocket: WebSocket, model: str, /) -> WebsocketFrameModelVerdict:
        try:
            return await authorize(websocket, model)
        except ProxyException as denial:
            return WebsocketFrameModelRefused(message=denial.message, error_type=_proxy_error_type(denial))
        except HTTPException as denial:
            return WebsocketFrameModelRefused(message=str(denial.detail), error_type="invalid_request_error")
        except litellm.BudgetExceededError as exhausted:
            return WebsocketFrameModelRefused(message=exhausted.message, error_type="budget_exceeded")
        except Exception:  # noqa: BLE001  # fail closed: a gate that cannot answer refuses, and says so in band
            verbose_proxy_logger.exception("OpenAI websocket passthrough: the frame model gate failed on %s", model)
            return WebsocketFrameModelRefused(message=_OPENAI_WS_UNAVAILABLE_AUTH_REFUSAL, error_type="server_error")

    return gate


def _negotiated_websocket_subprotocol(websocket: WebSocket, *, allow_key_protocol: bool = True) -> str | None:
    requested_subprotocols: Final = tuple(
        protocol.strip()
        for protocol in (websocket.headers.get("sec-websocket-protocol") or "").split(",")
        if protocol.strip()
    )
    return next(
        (
            protocol
            for protocol in requested_subprotocols
            if allow_key_protocol or not protocol.startswith(WEBSOCKET_SUBPROTOCOL_API_KEY_PREFIX)
        ),
        None,
    )


async def _opening_model_refusal(
    websocket: WebSocket, query_string: str, frame_model_gate: WebsocketFrameModelGate
) -> WebsocketFrameModelRefused | None:
    opening_models: Final = dict.fromkeys(httpx.QueryParams(query_string).get_list("model"))
    verdicts: Final = tuple([await frame_model_gate(websocket, model) for model in opening_models])
    return next((verdict for verdict in verdicts if isinstance(verdict, WebsocketFrameModelRefused)), None)


@router.websocket("/openai_passthrough/{endpoint:path}")
@router.websocket("/openai/{endpoint:path}")
async def openai_websocket_proxy_route(
    websocket: WebSocket,
    endpoint: str,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth_websocket)],
    general_settings: Annotated[Mapping[str, object], Depends(_proxy_general_settings)],
    relay: Annotated[_WebsocketRelay, Depends(_websocket_relay)],
    frame_model_gate: Annotated[WebsocketFrameModelGate, Depends(_proxy_frame_model_gate)],
) -> None:
    """WebSocket passthrough for OpenAI prefixes (realtime / responses.connect)."""
    negotiated_subprotocol: Final = _negotiated_websocket_subprotocol(websocket)

    refusal: Final = _openai_websocket_refusal(general_settings)
    if refusal is not None:
        await websocket.accept(subprotocol=negotiated_subprotocol)
        error_frame: Final[_OpenAIWebsocketErrorFrame] = {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": refusal.message},
        }
        await websocket.send_text(json.dumps(error_frame))
        await websocket.close(code=1008, reason=refusal.close_reason)
        return

    base_target_url: Final = openai_passthrough_base_url()
    try:
        openai_api_key: Final = await openai_passthrough_credential(base_target_url)
    except (openai.OpenAIError, httpx.HTTPError, LiteLLMOpenAIError):
        verbose_proxy_logger.exception("OpenAI workload identity token exchange failed for websocket passthrough")
        await websocket.close(code=1011, reason=_OPENAI_WS_TOKEN_EXCHANGE_FAILED_REASON)
        return
    if openai_api_key is None:
        await websocket.close(
            code=1011,
            reason="Required 'OPENAI_API_KEY' in environment to make pass-through calls to OpenAI.",
        )
        return

    raw_path: Final = httpx.URL(endpoint).path
    encoded_endpoint: Final = raw_path if raw_path.startswith("/") else f"/{raw_path}"
    base_url: Final = httpx.URL(base_target_url)
    updated_url: Final = _join_url_paths(
        base_url=base_url,
        path=encoded_endpoint,
        custom_llm_provider=litellm.LlmProviders.OPENAI,
    )
    wss_base: Final = (
        "wss://" + updated_url[len("https://") :]
        if updated_url.startswith("https://")
        else "ws://" + updated_url[len("http://") :]
        if updated_url.startswith("http://")
        else updated_url
    )
    query_string: Final = websocket.url.query
    wss_target: Final = f"{wss_base}{'&' if '?' in wss_base else '?'}{query_string}" if query_string else wss_base
    custom_headers: Final = {"Authorization": f"Bearer {openai_api_key}"}

    await websocket.accept(subprotocol=negotiated_subprotocol)

    opening_refusal: Final = await _opening_model_refusal(websocket, query_string, frame_model_gate)
    if opening_refusal is not None:
        await refuse_websocket(websocket, opening_refusal)
        return

    await relay(
        websocket=websocket,
        target=wss_target,
        custom_headers=custom_headers,
        user_api_key_dict=user_api_key_dict,
        forward_headers=False,
        endpoint=normalize_route_for_root_path(websocket.url.path) or websocket.url.path,
        accept_websocket=False,
        client_frame_model_gate=frame_model_gate,
        upstream_frame_kind=openai_websocket_frame_kind,
    )


_DEEPGRAM_WS_MISSING_KEY_REASON: Final = (
    "Required 'DEEPGRAM_API_KEY' in environment to make pass-through calls to Deepgram."
)
_DEEPGRAM_WS_CALLBACK_REASON: Final = "Deepgram callback delivery is not supported through the proxy: remove {params}"
_DEEPGRAM_WS_UNPRICED_REASON: Final = (
    "No streaming price for '{registry_key}': add it to the model cost map to enable it"
)


async def deepgram_listen_user_api_key_auth(websocket: WebSocket) -> UserAPIKeyAuth:
    return await user_api_key_auth_websocket_for_model(
        websocket, model=deepgram_listen_requested_model(websocket.url.query)
    )


@router.websocket("/deepgram/v1/listen")
@router.websocket("/deepgram/listen")
async def deepgram_listen_websocket_route(
    websocket: WebSocket,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(deepgram_listen_user_api_key_auth)],
    relay: Annotated[_WebsocketRelay, Depends(_websocket_relay)],
) -> None:
    deepgram_api_key: Final = passthrough_endpoint_router.get_credentials(
        custom_llm_provider=litellm.LlmProviders.DEEPGRAM.value,
        region_name=None,
    )
    if deepgram_api_key is None:
        await websocket.close(code=1011, reason=_DEEPGRAM_WS_MISSING_KEY_REASON)
        return

    await websocket.accept(subprotocol=_negotiated_websocket_subprotocol(websocket))
    callback_params: Final = deepgram_listen_callback_params(websocket.url.query)
    if callback_params:
        await websocket.close(
            code=1008,
            reason=_DEEPGRAM_WS_CALLBACK_REASON.format(params=", ".join(callback_params)),
        )
        return

    target: Final = deepgram_listen_websocket_target(
        api_base=get_secret_str("DEEPGRAM_API_BASE"),
        query_string=websocket.url.query,
    )
    if not deepgram_listen_is_priced(target):
        await websocket.close(
            code=1008,
            reason=truncated_close_reason(
                _DEEPGRAM_WS_UNPRICED_REASON.format(registry_key=deepgram_listen_registry_key(target))
            ),
        )
        return

    await relay(
        websocket=websocket,
        target=target,
        custom_headers={"Authorization": f"Token {deepgram_api_key}"},
        user_api_key_dict=user_api_key_dict,
        forward_headers=False,
        endpoint=websocket.url.path,
        accept_websocket=False,
    )


async def deepgram_speak_user_api_key_auth(websocket: WebSocket) -> UserAPIKeyAuth:
    return await user_api_key_auth_websocket_for_model(
        websocket, model=deepgram_speak_requested_model(websocket.url.query)
    )


@router.websocket("/deepgram/v1/speak")
@router.websocket("/deepgram/speak")
async def deepgram_speak_websocket_route(
    websocket: WebSocket,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(deepgram_speak_user_api_key_auth)],
    relay: Annotated[_WebsocketRelay, Depends(_websocket_relay)],
) -> None:
    deepgram_api_key: Final = passthrough_endpoint_router.get_credentials(
        custom_llm_provider=litellm.LlmProviders.DEEPGRAM.value,
        region_name=None,
    )
    if deepgram_api_key is None:
        await websocket.close(code=1011, reason=_DEEPGRAM_WS_MISSING_KEY_REASON)
        return

    await websocket.accept(subprotocol=_negotiated_websocket_subprotocol(websocket))
    target: Final = deepgram_speak_websocket_target(
        api_base=get_secret_str("DEEPGRAM_API_BASE"),
        query_string=websocket.url.query,
    )
    character_rate: Final = deepgram_speak_character_rate(target)
    if character_rate is None:
        await websocket.close(
            code=1008,
            reason=truncated_close_reason(
                _DEEPGRAM_WS_UNPRICED_REASON.format(registry_key=deepgram_speak_registry_key(target))
            ),
        )
        return

    await relay(
        websocket=websocket,
        target=target,
        custom_headers={"Authorization": f"Token {deepgram_api_key}"},
        user_api_key_dict=user_api_key_dict,
        forward_headers=False,
        endpoint=websocket.url.path,
        accept_websocket=False,
        meter=DeepgramSpeakMeter(target, character_rate),
    )


@dataclass(frozen=True)
class _SonioxAdmission:
    auth: UserAPIKeyAuth
    model_group: str


def _soniox_is_single_model_group(name: str) -> bool:
    # Shared authorization splits on commas and trims each model name.
    return "," not in name and name == name.strip()


def _soniox_default_candidates(deployments: Sequence[DeploymentTypedDict]) -> Iterator[tuple[str, tuple[bool, str]]]:
    for row in deployments:
        name = row["model_name"]
        if "*" in name or not _soniox_is_single_model_group(name) or not _is_proxy_wide_soniox_deployment(row):
            continue
        backend, rate = _soniox_backend_and_rate(row)
        if rate is not None:
            yield name, (not (retired_on := soniox_realtime_deprecation_date(backend)), retired_on)


async def _soniox_default_group(
    candidates: Sequence[tuple[str, tuple[bool, str]]], llm_router: Router | None, identity: UserAPIKeyAuth
) -> str:
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    auth: Final = identity.model_copy()
    auth.apply_access_group_rule_grants(await access_group_ids_for_identity(identity))
    team: Final = (
        await get_team_object(
            team_id=auth.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=auth.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
            for_auth=True,
            auth_user_id=auth.user_id,
        )
        if auth.team_id is not None and auth.team_id != UI_TEAM_ID
        else None
    )
    membership: Final = (
        await get_team_membership(auth.user_id, team.team_id, prisma_client, user_api_key_cache)
        if team is not None and auth.user_id is not None
        else None
    )
    project: Final = (
        await get_project_object(auth.project_id, prisma_client, user_api_key_cache)
        if auth.project_id is not None
        else None
    )

    # Try current groups first and use the public group name to break equal dates.
    for name, _ in sorted(frozenset(candidates), key=lambda row: (row[1], row[0]), reverse=True):
        if await is_key_context_model_authorized(
            model=name,
            valid_token=auth,
            llm_model_list=None,
            llm_router=llm_router,
            prisma_client=prisma_client,
            team_object=team,
            team_membership=membership,
            project_object=project,
        ):
            return name
    _soniox_refuse("no allowed exact Soniox model group")
    raise HTTPException(403, "Specify an eligible Soniox model group with the model query parameter")


async def soniox_user_api_key_auth(websocket: WebSocket) -> _SonioxAdmission:
    from litellm.proxy.proxy_server import current_general_settings, llm_router

    mark_native_websocket_connection()
    requested: Final = websocket.query_params.get("model") or ""
    if not _soniox_is_single_model_group(requested):
        _soniox_refuse("expected a single Soniox model group")
        raise WebSocketException(code=1008, reason="Specify one Soniox model group")
    deployments: Final = () if requested or llm_router is None else llm_router.registry().deployments() or ()
    candidates: Final = tuple(_soniox_default_candidates(deployments))
    if not requested and not candidates:
        _soniox_refuse("no exact Soniox model group")
        raise WebSocketException(
            code=1008, reason="Specify an eligible Soniox model group with the model query parameter"
        )
    names: Final = frozenset(name for name, _ in candidates)
    only_group: Final = next(iter(names)) if len(names) == 1 else ""
    configured_key_header: Final = current_general_settings().get("litellm_key_header_name")
    auth, model_group = await user_api_key_auth_websocket_with_model(
        websocket,
        requested or only_group,
        fixed_model=True,
        custom_key_header=configured_key_header if isinstance(configured_key_header, str) else None,
        select_default=partial(_soniox_default_group, candidates, llm_router),
    )
    return _SonioxAdmission(auth, model_group)


def _soniox_deployment_model_info(deployment: Mapping[str, object]) -> Mapping[str, object]:
    return as_str_mapping(deployment.get("model_info")) or {}


def _is_proxy_wide_soniox_deployment(deployment: DeploymentTypedDict) -> bool:
    model_info: Final = _soniox_deployment_model_info(deployment)
    return (
        deployment["litellm_params"].get("model", "").startswith("soniox/")
        and model_info.get("blocked") is not True
        and model_info.get("team_id") is None
        and deployment_allows_native_endpoint(model_info, _SONIOX_WEBSOCKET_ROUTE)
    )


def _soniox_has_deployment_quota(deployment: DeploymentTypedDict) -> bool:
    minute_limits: Final = ("rpm", "tpm", "itpm", "otpm")
    model_info: Final = _soniox_deployment_model_info(deployment)
    for section in (as_str_mapping(deployment), as_str_mapping(deployment["litellm_params"]), model_info):
        if section is not None and any(section.get(limit) is not None for limit in minute_limits):
            return True
    return False


def _soniox_refuse(reason: str) -> None:
    verbose_proxy_logger.warning("Soniox /soniox admission refused: %s", reason)


def _soniox_deployment_matches_upstream(
    deployment: DeploymentTypedDict, target: str, api_key: str, default_parallel_limit: int | None
) -> bool:
    params: Final = deployment["litellm_params"]
    raw_params: Final = as_str_mapping(params) or {}
    if raw_params.get("guardrails"):
        _soniox_refuse("deployment guardrails")
        return False
    parallel_limit: Final = calculate_max_parallel_requests(
        max_parallel_requests=params.get("max_parallel_requests"),
        rpm=params.get("rpm"),
        tpm=params.get("tpm"),
        default_max_parallel_requests=default_parallel_limit,
    )
    unsupported_settings: Final = ("litellm_credential_name", "max_budget", "rpd", "tpd")
    if parallel_limit is not None or any(raw_params.get(setting) is not None for setting in unsupported_settings):
        _soniox_refuse("deployment concurrency limit, budget, quota, or named credential")
        return False
    if _soniox_has_deployment_quota(deployment):
        _soniox_refuse("deployment rate limit")
        return False
    configured_key: Final = params.get("api_key")
    if configured_key is not None:
        key: Final = (
            get_secret_str(configured_key)
            if configured_key.startswith("os.environ/")
            else resolve_local_oidc_reference(configured_key)
        )
        if not isinstance(key, str) or not hmac.compare_digest(key.encode(), api_key.encode()):
            _soniox_refuse("deployment key differs from SONIOX_API_KEY")
            return False
    configured_base: Final = params.get("api_base")
    if configured_base is None:
        return True
    base: Final = get_secret_str(configured_base) if configured_base.startswith("os.environ/") else configured_base
    try:
        if base is not None and soniox_passthrough_url(base) == target:
            return True
    except ValueError:
        pass
    _soniox_refuse("deployment URL differs from the native Soniox upstream")
    return False


def _soniox_backend_and_rate(deployment: DeploymentTypedDict) -> tuple[str, float | None]:
    params: Final = deployment["litellm_params"]
    backend: Final = params.get("model", "")
    raw_params: Final = as_str_mapping(params) or {}
    explicit_rate: Final = raw_params.get("input_cost_per_second")
    model_info: Final = _soniox_deployment_model_info(deployment)
    rate: Final = explicit_rate if explicit_rate is not None else model_info.get("input_cost_per_second")
    return backend, soniox_realtime_second_rate(backend, rate)


async def _soniox_deployment_price(
    llm_router: Router,
    admission: _SonioxAdmission,
    target: str,
    api_key: str,
    caller_router_settings: Mapping[str, object],
) -> tuple[str, float, str] | None:
    """Require a fixed upstream that honors the eligible deployments and the end user's region."""
    settings: Final = llm_router.settings()
    provider_budgets: Final = settings.provider_budget_config
    if provider_budgets is not None and "soniox" in provider_budgets:
        return _soniox_refuse("router provider budget")
    auth: Final = admission.auth
    model_group: Final = admission.model_group
    registry: Final = llm_router.registry()
    deployments: Final = registry.deployments(model_group, source="named")
    if "*" in model_group or (
        not deployments and registry.deployments(model_group, source="wildcard", team_id=auth.team_id)
    ):
        return _soniox_refuse("wildcard deployment")
    if not deployments:
        team_only: Final = registry.deployments(model_group, source="all", team_id=auth.team_id)
        return _soniox_refuse("team-only deployment" if team_only else "no exact Soniox model group")
    # The fixed upstream cannot take part in the router's tag-based selection.
    if (
        settings.enable_tag_filtering
        or caller_router_settings.get("enable_tag_filtering") is True
        or any(_soniox_deployment_model_info(row).get("enable_tag_filtering") is True for row in deployments)
    ):
        return _soniox_refuse("router tag filtering")
    request: Final[Mapping[str, object]] = {
        "model": model_group,
        "metadata": {"user_api_key_auth": auth, "user_api_key_team_id": auth.team_id},
    }
    routable: Final = registry.deployments(model_group, source="routable", request=request)
    allowed_ids: Final = frozenset(
        deployment_id
        for row in routable
        if isinstance(deployment_id := _soniox_deployment_model_info(row).get("id"), str)
    )
    # Intersect with the exact configured name to exclude aliases, wildcard routes and defaults.
    eligible: Final = tuple(
        deployment
        for deployment in deployments
        if _is_proxy_wide_soniox_deployment(deployment)
        and _soniox_deployment_model_info(deployment).get("id") in allowed_ids
    )
    if not eligible:
        return _soniox_refuse("no proxy-wide deployment after access, blocked-model, or endpoint checks")
    regions: Final = frozenset(row["litellm_params"].get("region_name") for row in eligible)
    if len(regions) > 1 or (auth.allowed_model_region is not None and auth.allowed_model_region not in regions):
        return _soniox_refuse("deployment region mismatch or multiple regions")
    if not all(
        _soniox_deployment_matches_upstream(deployment, target, api_key, settings.default_max_parallel_requests)
        for deployment in eligible
    ):
        return None
    priced_models: Final = frozenset(_soniox_backend_and_rate(deployment) for deployment in eligible)
    if len(priced_models) != 1:
        return _soniox_refuse("deployments disagree on model or price")
    backend, rate = next(iter(priced_models))
    if rate is None:
        return _soniox_refuse("deployment has no supported Soniox realtime per-second price")
    try:
        permitted: Final = await registry.filter_deployment_candidates(model_group, eligible, request)
    except ValueError:
        # The router budget filter raises when every candidate is over budget.
        return _soniox_refuse("router deployment filter or budget")
    served_deployment_id: Final = next(
        (
            candidate_id
            for row in eligible
            if isinstance(candidate_id := _soniox_deployment_model_info(row).get("id"), str)
            and candidate_id in permitted
        ),
        None,
    )
    if served_deployment_id is None:
        return _soniox_refuse("router deployment filter")
    return backend, rate, served_deployment_id


async def _soniox_has_unsupported_content_controls(
    auth: UserAPIKeyAuth, model_group: str, request: Request, key_header: object
) -> bool:
    from litellm.integrations.custom_guardrail import CustomGuardrail
    from litellm.integrations.custom_logger import subclass_overrides_hook
    from litellm.integrations.custom_logger_v2 import Hook
    from litellm.integrations.custom_logger_v2.enums import Activation
    from litellm.integrations.custom_logger_v2.legacy import hook_subscribers
    from litellm.integrations.otel.langfuse_logger import LangfuseContentOpenTelemetryV2
    from litellm.proxy.hooks.message_thread_ownership import MessageThreadOwnership
    from litellm.proxy.hooks.responses_id_security import ResponsesIDSecurity
    from litellm.proxy.litellm_pre_call_utils import (
        LiteLLMProxyRequestSetup,
        add_guardrails_from_auth_metadata,
        add_guardrails_from_policy_engine,
        guardrail_request_context,
    )
    from litellm.proxy.proxy_server import general_settings_view
    from litellm.types.guardrails import GuardrailEventHooks

    metadata: Final = LiteLLMProxyRequestSetup.add_team_and_project_level_controls(
        auth, {"tags": list(LiteLLMProxyRequestSetup.get_inherited_tags(auth))}
    )
    request_context: Final = guardrail_request_context(request, general_settings_view(), auth)
    data: Final = guardrail_request_data_with_streaming(
        {
            "model": model_group,
            "metadata": metadata,
            "proxy_server_request": {
                "url": request_context["url"],
                "method": request_context["method"],
                "headers": redact_caller_secrets(request_context["headers"], auth),
            },
        },
        is_streaming=True,
    )
    LiteLLMProxyRequestSetup.apply_client_tag_policy_pre_auth(request, data, auth, passthrough_key_header=key_header)
    add_guardrails_from_auth_metadata(auth, data, "metadata")
    await add_guardrails_from_policy_engine(data, "metadata", auth)
    resolved: Final = as_str_mapping(data.get("metadata")) or {}

    capabilities: Final = ProxyLoggingType.callback_capabilities()
    events: Final = (
        GuardrailEventHooks.pre_call,
        GuardrailEventHooks.during_call,
        GuardrailEventHooks.post_call,
        GuardrailEventHooks.realtime_input_transcription,
    )
    # The native relay cannot apply these hooks to setup or transcript frames.
    unsupported_policy_hooks: Final = (
        Hook.during_call,
        Hook.pre_deployment_call,
        Hook.post_deployment_success,
        Hook.post_call_success,
    )
    # These built-ins only observe output or handle IDs on other routes.
    native_safe_streaming_callbacks: Final = (
        LangfuseContentOpenTelemetryV2,
        MessageThreadOwnership,
        ResponsesIDSecurity,
    )
    return (
        bool(resolved.get("guardrails") or resolved.get("applied_policies"))
        or any(
            isinstance(callback, CustomGuardrail)
            and any(callback.should_run_guardrail(data, event) for event in events)
            for callback in capabilities.resolved_callbacks
        )
        or capabilities.has_content_enforcer
        or capabilities.has_moderation_override
        or any(
            not isinstance(callback, CustomGuardrail)
            and type(callback) not in native_safe_streaming_callbacks
            and (
                subclass_overrides_hook(type(callback), "async_post_call_streaming_hook")
                or subclass_overrides_hook(type(callback), "async_post_call_streaming_iterator_hook")
            )
            for callback in capabilities.resolved_callbacks
        )
        or (
            capabilities.has_v2
            and any(
                any(
                    (entry.subscription.may_abort or entry.subscription.writes)
                    and not entry.subscription.legacy
                    and entry.activation is not Activation.opt_in
                    for entry in hook_subscribers(hook, capabilities.hook_callbacks).entries
                )
                for hook in unsupported_policy_hooks
            )
        )
    )


def _soniox_auth_seconds_remaining(auth: UserAPIKeyAuth, now: datetime) -> float | None:
    expires: Final = auth.expires
    expiry: Final = datetime.fromisoformat(expires) if isinstance(expires, str) else expires
    key_expiry: Final = expiry.replace(tzinfo=timezone.utc) if expiry is not None and expiry.tzinfo is None else expiry
    claims: Final = as_str_mapping(attribute_or_none(auth, "jwt_claims"))
    jwt_expiry: Final = claims.get("exp") if claims is not None else None
    # JWT auth validates NumericDate and treats its whole seconds as the expiration.
    expirations: Final = (
        key_expiry.timestamp() if key_expiry is not None else None,
        int(jwt_expiry) if isinstance(jwt_expiry, (int, float)) else None,
    )
    earliest: Final = min((value for value in expirations if value is not None), default=None)
    return earliest - now.timestamp() if earliest is not None else None


_SONIOX_SETUP_MAX_BYTES: Final = 16 * 1024
_SONIOX_SETUP_TIMEOUT_SECONDS: Final = 10


async def _prepare_soniox_session(
    websocket: WebSocket, api_key: str, model: str, rate: float, auth: UserAPIKeyAuth, lease_deadline: float | None
) -> SonioxPassthroughSession | None:
    from litellm.proxy.proxy_server import configured_max_request_size_mb, premium_user

    max_bytes: Final = max_request_size_bytes(
        websocket.scope, configured_max_request_size_mb() if premium_user is True else None, {}
    )
    try:
        message: Final[Mapping[str, object]] = await asyncio.wait_for(
            websocket.receive(), timeout=_SONIOX_SETUP_TIMEOUT_SECONDS
        )
        if message["type"] == "websocket.disconnect":
            return None
        auth_remaining: Final = _soniox_auth_seconds_remaining(auth, datetime.now(timezone.utc))
        if auth_remaining is not None and auth_remaining <= 0:
            await websocket.close(code=4001, reason="Credential expired before Soniox setup")
            return None
        config: Final = message.get("text")
        if isinstance(config, str):
            setup_max_bytes: Final = (
                min(max_bytes, _SONIOX_SETUP_MAX_BYTES) if max_bytes is not None else _SONIOX_SETUP_MAX_BYTES
            )
            if websocket_message_exceeds_limit(config, setup_max_bytes):
                await websocket.close(code=1009, reason="Soniox setup exceeds the request size limit")
                return None
            auth_deadline: Final = (
                asyncio.get_running_loop().time() + auth_remaining if auth_remaining is not None else None
            )
            deadlines: Final = tuple(d for d in (auth_deadline, lease_deadline) if d is not None)
            return SonioxPassthroughSession(
                config,
                api_key,
                rate,
                model=model,
                max_client_message_bytes=max_bytes,
                deadline=min(deadlines, default=None),
            )
    except WebSocketDisconnect:
        return None
    except asyncio.TimeoutError:
        await websocket.close(
            code=1008,
            reason=f"Soniox setup timed out: send the configuration within {_SONIOX_SETUP_TIMEOUT_SECONDS} seconds",
        )
        return None
    except (ValueError, RecursionError):
        pass
    await websocket.close(
        code=1008,
        reason="Invalid Soniox setup: use the deployment model and disable reconnect and separately billed options",
    )
    return None


_SONIOX_WEBSOCKET_ROUTE: Final = "/soniox"


@router.websocket(_SONIOX_WEBSOCKET_ROUTE)
async def soniox_websocket_route(
    websocket: WebSocket,
    admission: Annotated[_SonioxAdmission, Depends(soniox_user_api_key_auth)],
    relay: Annotated[_WebsocketRelay, Depends(_websocket_relay)],
) -> None:
    from litellm.proxy.proxy_server import (
        current_general_settings,
        llm_router,
        prisma_client,
        proxy_config,
        proxy_logging_obj,
    )
    from litellm.proxy.spend_tracking.budget_reservation import release_or_invalidate_budget_reservation

    user_api_key_dict: Final = admission.auth
    session: SonioxPassthroughSession | None = None  # rebind-ok: tracks reservation ownership
    try:
        subprotocol: Final = _negotiated_websocket_subprotocol(websocket, allow_key_protocol=False)
        if subprotocol is None and websocket.headers.get("sec-websocket-protocol"):
            _soniox_refuse("browser clients must offer a subprotocol without credentials")
            await websocket.close(code=1008, reason="Offer a WebSocket subprotocol without credentials")
            return
        if RouteChecks.matching_denied_passthrough_route(
            _SONIOX_WEBSOCKET_ROUTE,
            (as_str_mapping(attribute_or_none(user_api_key_dict, "metadata")), user_api_key_dict.team_metadata),
        ) is not None or await _soniox_has_unsupported_content_controls(
            user_api_key_dict,
            admission.model_group,
            Request({**websocket.scope, "type": "http", "method": "GET"}),
            current_general_settings().get("litellm_key_header_name") or "",
        ):
            _soniox_refuse("guardrail, moderation, or passthrough policy applies to this request")
            await websocket.close(code=1008, reason="Soniox realtime is unavailable under the configured policy")
            return
        api_key: Final = get_soniox_api_key()
        if not api_key:
            _soniox_refuse("SONIOX_API_KEY is unset")
            await websocket.close(code=1011, reason="Soniox realtime credentials unavailable")
            return
        try:
            target: Final = soniox_passthrough_url(get_secret_str("SONIOX_REALTIME_API_BASE"))
        except ValueError:
            _soniox_refuse("invalid SONIOX_REALTIME_API_BASE")
            await websocket.close(code=1011, reason="Invalid Soniox upstream WebSocket URL")
            return
        caller_router_settings: Final = await proxy_config.get_hierarchical_router_settings(
            user_api_key_dict, prisma_client, proxy_logging_obj
        )
        priced_model: Final = (
            await _soniox_deployment_price(llm_router, admission, target, api_key, caller_router_settings or {})
            if llm_router is not None
            else _soniox_refuse("router is unavailable")
        )
        if priced_model is None:
            await websocket.close(code=1008, reason="Soniox realtime is unavailable under the configured deployment")
            return
        backend, rate, deployment_id = priced_model
        setattr(websocket.state, LITELLM_PASS_THROUGH_DEPLOYMENT_MODEL_INFO_STATE_KEY, {"id": deployment_id})

        # The v3 limiter prunes slots after one hour. Allow a minute for upstream close and cleanup.
        limiter: Final = proxy_logging_obj.get_proxy_hook("parallel_request_limiter")
        if current_general_settings().get("global_max_parallel_requests") is not None or (
            user_api_key_dict.max_parallel_requests is not None and not isinstance(limiter, ParallelRequestLimiterHook)
        ):
            _soniox_refuse("global or legacy concurrency limit")
            await websocket.close(code=1008, reason="Soniox realtime requires a supported parallel request limit")
            return
        lease_deadline: Final = (
            asyncio.get_running_loop().time() + PARALLEL_REQUEST_SLOT_TTL_SECONDS - 60
            if user_api_key_dict.max_parallel_requests is not None
            else None
        )

        async def prepare_session() -> SonioxPassthroughSession | None:
            nonlocal session
            await websocket.accept(subprotocol=subprotocol)
            session = await _prepare_soniox_session(  # rebind-ok: setup completed
                websocket, api_key, backend, rate, user_api_key_dict, lease_deadline
            )
            return session

        await relay(
            websocket=websocket,
            target=target,
            custom_headers={},
            user_api_key_dict=user_api_key_dict,
            forward_headers=False,
            endpoint=_SONIOX_WEBSOCKET_ROUTE,
            accept_websocket=False,
            model=admission.model_group,
            prepare_session=prepare_session,
        )
    finally:
        if session is None:
            try:
                await proxy_logging_obj.arelease_refused_responses_websocket_slot(user_api_key_dict)
            finally:
                await release_or_invalidate_budget_reservation(budget_reservation=user_api_key_dict.budget_reservation)


_OPENAI_BETA_HEADER: Final = "openai-beta"
_CLIENT_OPENAI_BETA_RESOURCES: Final = frozenset({"agents", "vaults", "chatkit"})


class BaseOpenAIPassThroughHandler:
    @staticmethod
    async def base_openai_pass_through_handler(
        endpoint: str,
        request: Request,
        fastapi_response: Response,
        user_api_key_dict: UserAPIKeyAuth,
        base_target_url: str,
        api_key: str | None,
        custom_llm_provider: litellm.LlmProviders,
        extra_headers: Mapping[str, str] | None = None,
        is_streaming_request: bool | None = None,
    ):
        updated_url: Final = BaseOpenAIPassThroughHandler.target_url(endpoint, base_target_url, custom_llm_provider)
        await _enforce_batch_input_file_ownership(request, urlsplit(updated_url).path, user_api_key_dict)

        relay_as_stream: Final = "stream" in str(updated_url) if is_streaming_request is None else is_streaming_request

        ## CREATE PASS-THROUGH
        endpoint_func: Final = create_pass_through_route(
            endpoint=endpoint,
            target=str(updated_url),
            custom_headers=BaseOpenAIPassThroughHandler._assemble_headers(
                api_key=api_key,
                endpoint=endpoint,
                request=request,
                custom_llm_provider=custom_llm_provider,
                extra_headers=extra_headers,
            ),
            is_streaming_request=relay_as_stream,
            custom_llm_provider=(
                custom_llm_provider.value
                if hasattr(custom_llm_provider, "value")
                else str(custom_llm_provider)
                if custom_llm_provider
                else None
            ),
        )  # dynamically construct pass-through endpoint based on incoming path
        received_value: Final = await endpoint_func(
            request,
            fastapi_response,
            user_api_key_dict,
        )

        return received_value

    _base_openai_pass_through_handler = base_openai_pass_through_handler

    @staticmethod
    def target_url(endpoint: str, base_target_url: str, custom_llm_provider: litellm.LlmProviders) -> str:
        encoded_endpoint: Final = httpx.URL(endpoint).path
        return _join_url_paths(
            base_url=httpx.URL(base_target_url),
            path=encoded_endpoint if encoded_endpoint.startswith("/") else "/" + encoded_endpoint,
            custom_llm_provider=custom_llm_provider,
        )

    @staticmethod
    def _openai_beta(endpoint: str, request: Request, custom_llm_provider: litellm.LlmProviders) -> str | None:
        if (
            custom_llm_provider == litellm.LlmProviders.OPENAI
            and openai_api_resource(endpoint) in _CLIENT_OPENAI_BETA_RESOURCES
        ):
            return request.headers.get(_OPENAI_BETA_HEADER) or (
                "agents=v1" if is_openai_agents_api_path(endpoint) else None
            )
        return "assistants=v2" if RouteChecks.is_assistants_api_request(request) else None

    @staticmethod
    def _append_openai_beta_header(
        headers: Mapping[str, str], endpoint: str, request: Request, custom_llm_provider: litellm.LlmProviders
    ) -> dict[str, str]:
        if any(name.lower() == _OPENAI_BETA_HEADER for name in headers):
            return {**headers}
        openai_beta: Final = BaseOpenAIPassThroughHandler._openai_beta(endpoint, request, custom_llm_provider)
        return {**headers} if openai_beta is None else {**headers, _OPENAI_BETA_HEADER: openai_beta}

    @staticmethod
    def _assemble_headers(
        api_key: str | None,
        endpoint: str,
        request: Request,
        custom_llm_provider: litellm.LlmProviders,
        extra_headers: Mapping[str, str] | None = None,
    ) -> dict[str, str]:
        return BaseOpenAIPassThroughHandler._append_openai_beta_header(
            headers={**openai_api_key_headers(api_key), **(extra_headers or {})},
            endpoint=endpoint,
            request=request,
            custom_llm_provider=custom_llm_provider,
        )


@router.api_route(
    "/cursor/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Cursor Pass-through", "pass-through"],
)
async def cursor_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Pass-through endpoint for the Cursor Cloud Agents API.

    Supports all Cursor Cloud Agents endpoints:
    - GET    /v0/agents         — List agents
    - POST   /v0/agents         — Launch an agent
    - GET    /v0/agents/{id}    — Agent status
    - GET    /v0/agents/{id}/conversation — Agent conversation
    - POST   /v0/agents/{id}/followup    — Add follow-up
    - POST   /v0/agents/{id}/stop        — Stop an agent
    - DELETE /v0/agents/{id}    — Delete an agent
    - GET    /v0/me             — API key info
    - GET    /v0/models         — List models
    - GET    /v0/repositories   — List GitHub repositories

    Uses Basic Authentication (base64-encoded `API_KEY:`).

    Credential lookup order:
    1. passthrough_endpoint_router (config.yaml deployments with use_in_pass_through)
    2. litellm.credential_list (credentials added via UI)
    3. CURSOR_API_KEY environment variable
    """
    import base64

    base_target_url = os.getenv("CURSOR_API_BASE") or "https://api.cursor.com"

    cursor_api_key = passthrough_endpoint_router.get_credentials(
        custom_llm_provider="cursor",
        region_name=None,
    )

    if cursor_api_key is None:
        for credential in litellm.credential_list:
            if credential.credential_info and credential.credential_info.get("custom_llm_provider") == "cursor":
                credential_values = credential_api_key_secret_reference(credential.credential_values)
                credential_api_base = credential_values.get("api_base")
                cursor_api_key = await _cursor_credential_api_key(credential_values)
                if credential_api_base:
                    base_target_url = credential_api_base
                break

    if cursor_api_key is None:
        raise HTTPException(
            status_code=401,
            detail="Cursor API key not found. Add Cursor credentials via the UI (Models + Endpoints → LLM Credentials) or set CURSOR_API_KEY environment variable.",
        )

    encoded_endpoint = httpx.URL(endpoint).path

    if not encoded_endpoint.startswith("/"):
        encoded_endpoint = "/" + encoded_endpoint

    base_url: Final = httpx.URL(base_target_url)
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, encoded_endpoint)
    )

    auth_value: Final = base64.b64encode(f"{cursor_api_key}:".encode()).decode("ascii")

    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(updated_url),
        custom_headers={"Authorization": f"Basic {auth_value}"},
        custom_llm_provider="cursor",
    )
    received_value: Final = await endpoint_func(
        request,
        fastapi_response,
        user_api_key_dict,
    )

    return received_value


async def _cursor_credential_api_key(credential_values: Mapping[str, object]) -> object:
    api_key: Final = credential_values.get("api_key")
    if not isinstance(api_key, AdminApiKeySecretReference):
        return api_key
    try:
        return await aresolve_api_key_secret_reference(
            api_key,
            None,
            "cursor",
            {"api_base": credential_values.get("api_base")},
            call_type=CallTypes.allm_passthrough_route.value,
        )
    except (AuthenticationError, ServiceUnavailableError) as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


TINYFISH_JSON_OBJECT_BODY_DETAIL: Final = (
    "TinyFish requests must be a JSON object body sent with Content-Type: application/json."
)


async def _tinyfish_json_object_field_names(request: Request) -> frozenset[str] | None:
    content_type: Final = request.headers.get("content-type", "")
    if content_type and not is_json_content_type(content_type):
        return None
    raw_body: Final = await request.body()
    if not raw_body:
        return frozenset()
    try:
        parsed: Final = _DECODED_JSON.validate_python(json.loads(raw_body))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    fields: Final = as_str_mapping(parsed)
    return None if fields is None else frozenset(fields)


def _tinyfish_route_timeout() -> float | None:
    # only raise the 600s default to cover legal 1200s runs; an operator's configured timeout still wins
    proxy_server: Final = sys.modules.get("litellm.proxy.proxy_server")
    operator_settings: Final = getattr(proxy_server, "general_settings", None)
    operator_timeout: Final = (
        operator_settings.get("pass_through_request_timeout") if isinstance(operator_settings, Mapping) else None
    )
    return None if operator_timeout is not None else TINYFISH_PASSTHROUGH_TIMEOUT_SECONDS


@router.api_route(
    "/tinyfish/{endpoint:path}",
    methods=["GET", "POST"],
    tags=["TinyFish Pass-through", "pass-through"],
)
async def tinyfish_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI dependency injection
) -> Response:
    """
    Pass-through for the TinyFish Agent API (goal-based web automation).

    Forwarded endpoints:
    - POST /v1/automation/run        — run to completion (blocking)
    - POST /v1/automation/run-async  — submit a run, poll GET /v1/runs/{id} for the result
    - POST /v1/automation/run-sse    — run with SSE progress events
    - GET  /v1/runs/{id}             — run status / result
    - POST /v1/runs/{id}/cancel      — cancel a run

    Every other Agent API endpoint (vault, wallet, browser profiles, and the GET /v1/runs
    listing, which would let any caller discover other callers' run ids) returns 403: all
    proxy callers share one upstream key.

    Credential lookup order:
    1. passthrough_endpoint_router (config.yaml deployments with use_in_pass_through)
    2. TINYFISH_API_KEY environment variable

    [Docs](https://docs.litellm.ai/docs/pass_through/tinyfish)
    """
    from .llm_provider_handlers.tinyfish_passthrough_logging_handler import (
        resolve_tinyfish_agent_api_base,
    )

    raw_endpoint_path: Final = httpx.URL(endpoint).path
    encoded_endpoint: Final = raw_endpoint_path if raw_endpoint_path.startswith("/") else f"/{raw_endpoint_path}"

    if not is_allowed_tinyfish_endpoint(request.method, encoded_endpoint):
        raise HTTPException(
            status_code=403,
            detail=f"{request.method} {encoded_endpoint} is not an allowed TinyFish Agent passthrough endpoint. "
            "Allowed: POST /v1/automation/run, POST /v1/automation/run-async, POST /v1/automation/run-sse, "
            "GET /v1/runs/{id}, POST /v1/runs/{id}/cancel.",
        )

    if request.method == "POST":
        body_fields: Final = await _tinyfish_json_object_field_names(request)
        if body_fields is None:
            raise HTTPException(status_code=400, detail=TINYFISH_JSON_OBJECT_BODY_DETAIL)
        envelope_fields: Final = tuple(sorted(body_fields & TINYFISH_REJECTED_ENVELOPE_FIELDS))
        if envelope_fields:
            raise HTTPException(
                status_code=400,
                detail=f"Request fields [{', '.join(envelope_fields)}] are LiteLLM pass-through envelope controls "
                "and are not accepted on the TinyFish route. Send the native TinyFish request body; streaming is "
                "determined by the endpoint.",
            )
        blocked_fields: Final = tuple(sorted(body_fields & TINYFISH_AUTHENTICATED_RUN_FIELDS))
        if (
            blocked_fields
            and encoded_endpoint.startswith("/v1/automation/")
            and str_to_bool(os.getenv("TINYFISH_ALLOW_AUTHENTICATED_RUNS")) is not True
        ):
            raise HTTPException(
                status_code=403,
                detail=f"Request fields [{', '.join(blocked_fields)}] run with the shared TinyFish account's saved "
                "credentials and are disabled on this proxy. Ask the proxy admin to set "
                "TINYFISH_ALLOW_AUTHENTICATED_RUNS=true to allow them.",
            )

    tinyfish_api_key: Final = passthrough_endpoint_router.get_credentials(
        custom_llm_provider="tinyfish",
        region_name=None,
    )
    if tinyfish_api_key is None:
        raise HTTPException(
            status_code=401,
            detail="TinyFish API key not found. Set the TINYFISH_API_KEY environment variable or add a "
            "deployment with use_in_pass_through: true.",
        )

    base_url: Final = httpx.URL(resolve_tinyfish_agent_api_base())
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, encoded_endpoint)
    )

    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(updated_url),
        custom_headers=MappingProxyType({"X-API-Key": tinyfish_api_key}),
        custom_llm_provider="tinyfish",
        timeout=_tinyfish_route_timeout(),
    )
    received_value: Final = await endpoint_func(
        request,
        fastapi_response,
        user_api_key_dict,
    )

    return received_value


VERTEX_LIVE_UNCONFIGURED_CLOSE_REASON: Final = (
    "Vertex AI auth failed: set a use_in_pass_through vertex model, default_vertex_config, or DEFAULT_VERTEXAI_* env"
)

VERTEX_LIVE_UNPINNED_PROJECT_CLOSE_REASON: Final = (
    "Rejected Request: vertex_project must come from the proxy's configuration, see allow_client_side_credentials"
)

VERTEX_PUBLISHER_MODEL_PREFIX: Final = "publishers/google/models/"

VERTEX_PUBLISHERS_SEGMENT: Final = "publishers/"


def _vertex_publisher_model_suffix(model: str) -> str:
    """
    Turn whatever the client named into the ``publishers/<publisher>/models/<id>`` tail of a Vertex resource name.

    Clients send bare ids, LiteLLM ids (``vertex_ai/gemini-live-2.5-flash``), and the Live SDK's ``models/<id>``,
    and a publisher model id never contains a slash, so anything ahead of the last one is addressing, not identity
    """
    publishers_at: Final = model.find(VERTEX_PUBLISHERS_SEGMENT)
    if publishers_at != -1:
        return model[publishers_at:]
    return f"{VERTEX_PUBLISHER_MODEL_PREFIX}{model.rsplit('/', 1)[-1]}"


def _get_llm_router() -> Router | None:
    from litellm.proxy.proxy_server import llm_router

    return llm_router


@dataclass(frozen=True, slots=True)
class _ConfiguredVertexLiveTarget:
    credentials: VertexPassThroughCredentials | None


@dataclass(frozen=True, slots=True)
class _DeploymentVertexLiveTarget:
    credentials: VertexPassThroughCredentials
    deployment_params: LiteLLMParamsTypedDict


_VertexLiveTarget = _ConfiguredVertexLiveTarget | _DeploymentVertexLiveTarget


def _resolve_vertex_live_target(
    vertex_project: str | None,
    vertex_location: str | None,
    model: str | None,
) -> _VertexLiveTarget:
    """
    Resolution order: an explicit project/location registration, then ``default_vertex_config`` (which the proxy
    fills from the ``DEFAULT_VERTEXAI_*`` env vars whenever the yaml leaves it out), then any DB model entry
    flagged ``use_in_pass_through``.

    DB entries come last on purpose: an operator who set a global default already said which project
    pass-through traffic should bill to, and this route silently ignoring that would be the worse surprise
    """
    keyed: Final = passthrough_endpoint_router.get_vertex_credentials(
        project_id=vertex_project,
        location=vertex_location,
    )
    if keyed is not None and keyed.vertex_project is not None:
        return _ConfiguredVertexLiveTarget(credentials=keyed)
    from_deployments: Final = passthrough_endpoint_router.get_vertex_deployment_from_router(model=model)
    if from_deployments is not None:
        deployment, credentials = from_deployments
        return _DeploymentVertexLiveTarget(credentials=credentials, deployment_params=deployment["litellm_params"])
    if keyed is not None:
        return _ConfiguredVertexLiveTarget(credentials=keyed)
    passthrough_endpoint_router.set_default_vertex_config()
    return _ConfiguredVertexLiveTarget(
        credentials=passthrough_endpoint_router.get_vertex_credentials(
            project_id=vertex_project,
            location=vertex_location,
        )
    )


def _requested_vertex_live_target(
    credentials: VertexPassThroughCredentials, vertex_project: str | None, vertex_location: str | None
) -> tuple[tuple[str, str | None, str | None], ...]:
    return (
        ("vertex_project", vertex_project, credentials.vertex_project),
        ("vertex_location", vertex_location, credentials.vertex_location),
    )


def _proxy_configured_vertex_projects() -> frozenset[str]:
    return frozenset(
        project
        for project in (
            litellm.vertex_project,
            get_secret_str("VERTEXAI_PROJECT"),
            get_secret_str("DEFAULT_VERTEXAI_PROJECT"),
        )
        if project
    )


def _names_an_unconfigured_project(
    credentials: VertexPassThroughCredentials | None, vertex_project: str | None
) -> bool:
    return (
        bool(vertex_project)
        and (credentials is None or credentials.vertex_project is None)
        and vertex_project not in _proxy_configured_vertex_projects()
    )


def _live_target_override_reason(
    target: _VertexLiveTarget,
    vertex_project: str | None,
    vertex_location: str | None,
    allow_client_side_credentials: bool,
) -> str | None:
    if allow_client_side_credentials:
        return None
    match target:
        case _ConfiguredVertexLiveTarget(credentials=credentials) if _names_an_unconfigured_project(
            credentials, vertex_project
        ):
            return VERTEX_LIVE_UNPINNED_PROJECT_CLOSE_REASON
        case _ConfiguredVertexLiveTarget(credentials=VertexPassThroughCredentials() as credentials):
            configured_field: Final = next(
                (
                    name
                    for name, asked, pinned in _requested_vertex_live_target(
                        credentials, vertex_project, vertex_location
                    )
                    if asked and pinned and asked != pinned
                ),
                None,
            )
            if configured_field is None:
                return None
            return (
                f"Rejected Request: {configured_field} is pinned by default_vertex_config, "
                "see allow_client_side_credentials"
            )
        case _ConfiguredVertexLiveTarget():
            return None
        case _DeploymentVertexLiveTarget(credentials=credentials, deployment_params=deployment_params):
            opted_in: Final = deployment_clientside_auth_params(deployment_params) or ()
            deployment_field: Final = next(
                (
                    name
                    for name, asked, pinned in _requested_vertex_live_target(
                        credentials, vertex_project, vertex_location
                    )
                    if asked and asked != pinned and name not in opted_in
                ),
                None,
            )
            if deployment_field is None:
                return None
            return (
                f"Rejected Request: {deployment_field} is pinned by the deployment, "
                "see configurable_clientside_auth_params"
            )


_VERTEX_RESOURCE_PROJECT_AND_LOCATION: Final = re.compile(r"projects/[^/]+/locations/(?P<location>[^/]+)/")


def _build_vertex_live_setup_model_rewriter(
    vertex_project: str | None,
    vertex_location: str | None,
    configured_location: str | None,
    llm_router: Router | None,
    keeps_caller_resource_path: bool,
) -> Callable[[str], str] | None:
    """
    Rewrite the ``setup`` frame's model into the full Vertex resource path the Live API requires.

    Clients address the gateway the way they address LiteLLM (bare id or model alias); Vertex reads anything
    that is not a ``projects/...`` path as a project name and closes the socket. A ``projects/...`` path
    picks the project the proxy's token is spent on, so it is moved onto the connection's project, and onto its
    region when one is configured, unless ``allow_client_side_credentials`` lets callers choose them
    """
    if vertex_project is None or vertex_location is None:
        return None

    def rewrite(setup_model: str) -> str:
        if setup_model.startswith("projects/"):
            resource_prefix: Final = _VERTEX_RESOURCE_PROJECT_AND_LOCATION.match(setup_model)
            if keeps_caller_resource_path or resource_prefix is None:
                return setup_model
            location: Final = configured_location or resource_prefix.group("location")
            return f"projects/{vertex_project}/locations/{location}/{setup_model[resource_prefix.end() :]}"
        aliased: Final = _resolve_alias_to_upstream_model(setup_model, llm_router)
        return f"projects/{vertex_project}/locations/{vertex_location}/{_vertex_publisher_model_suffix(aliased)}"

    return rewrite


def _resolve_alias_to_upstream_model(setup_model: str, llm_router: Router | None) -> str:
    """
    The Live SDK wraps whatever the caller typed as ``models/<name>``, so a gateway alias arrives prefixed
    """
    if llm_router is None:
        return setup_model
    candidates: Final = (setup_model, setup_model.rsplit("/", 1)[-1])
    upstream: Final = next(
        (
            deployment["litellm_params"].get("model")
            for deployment in (llm_router.registry().deployments() or ())
            if deployment.get("model_name") in candidates
        ),
        None,
    )
    if upstream is None:
        return setup_model
    try:
        _, provider, _, _ = litellm.get_llm_provider(model=upstream)
    except litellm.exceptions.BadRequestError:
        return upstream
    return upstream.removeprefix(f"{provider}/")


async def vertex_ai_live_websocket_passthrough(
    websocket: WebSocket,
    model: str | None = None,
    vertex_project: str | None = None,
    vertex_location: str | None = None,
    user_api_key_dict: UserAPIKeyAuth | None = None,
):
    """
    Vertex AI Live API WebSocket Pass-through Function

    This function provides WebSocket passthrough functionality for Vertex AI Live API,
    allowing real-time communication with Google's Live API service.

    Note: This function should be registered in proxy_server.py using:
    app.websocket("/vertex_ai/live")(vertex_ai_live_websocket_passthrough)
    """
    from litellm.proxy.litellm_pre_call_utils import (
        configured_proxy_key_header,
        filter_iap_provider_headers,
        without_configured_proxy_header,
    )
    from litellm.proxy.proxy_server import proxy_logging_obj

    _ = user_api_key_dict  # passthrough route already authenticated; avoid lint warnings

    await websocket.accept()

    incoming_headers: Final = without_configured_proxy_header(websocket.headers, configured_proxy_key_header())
    live_target: Final = _resolve_vertex_live_target(
        vertex_project=vertex_project,
        vertex_location=vertex_location,
        model=model,
    )
    allow_client_side_credentials: Final = _proxy_general_settings().get("allow_client_side_credentials") is True
    override_reason: Final = _live_target_override_reason(
        live_target,
        vertex_project=vertex_project,
        vertex_location=vertex_location,
        allow_client_side_credentials=allow_client_side_credentials,
    )
    if override_reason is not None:
        await websocket.close(code=1008, reason=override_reason)
        return
    vertex_credentials_config: Final = live_target.credentials

    configured_project: Final = vertex_project or (
        vertex_credentials_config.vertex_project if vertex_credentials_config is not None else None
    )
    configured_location: Final = vertex_location or (
        vertex_credentials_config.vertex_location if vertex_credentials_config is not None else None
    )
    credentials_value: Final = (
        vertex_credentials_config.vertex_credentials if vertex_credentials_config is not None else None
    )

    try:
        resolved_location: Final = (
            vertex_llm_base.get_vertex_region(
                vertex_region=configured_location or vertex_llm_base.get_default_vertex_location(),
                model=model,
            )
            if model
            else configured_location or vertex_llm_base.get_default_vertex_location()
        )

        (
            access_token,
            resolved_project,
        ) = await vertex_llm_base.ensure_access_token_async(
            credentials=credentials_value,
            project_id=configured_project,
            custom_llm_provider="vertex_ai_beta",
        )
    except Exception as e:
        verbose_proxy_logger.exception("Failed to prepare Vertex AI credentials for live passthrough")
        # Log the authentication failure using proxy_logging_obj
        if proxy_logging_obj and user_api_key_dict:
            await proxy_logging_obj.post_call_failure_hook(
                user_api_key_dict=user_api_key_dict,
                original_exception=e,
                request_data={
                    "model": model or "",
                    "custom_llm_provider": litellm.LlmProviders.VERTEX_AI.value,
                    "call_type": CallTypes.pass_through.value,
                    "litellm_call_id": str(uuid.uuid4()),
                },
            )
        if websocket.client_state != WebSocketState.DISCONNECTED:
            await websocket.close(code=1011, reason=VERTEX_LIVE_UNCONFIGURED_CLOSE_REASON)
        return

    host_location: Final = resolved_location or vertex_llm_base.get_default_vertex_location()
    host: Final = get_vertex_base_url(host_location).removeprefix("https://").rstrip("/")
    service_url: Final = f"wss://{host}/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"

    upstream_headers: Final = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }
    if resolved_project:
        upstream_headers["x-goog-user-project"] = resolved_project

    # Forward any custom x-goog-* headers provided by the caller if we haven't overridden them
    caller_headers: Final = {
        name: value
        for name, value in incoming_headers.items()
        if name.lower().startswith("x-goog-") and name not in upstream_headers
    }
    upstream_headers.update(await filter_iap_provider_headers(websocket, caller_headers, _proxy_general_settings()))

    # Use the new WebSocket passthrough pattern
    if user_api_key_dict is None:
        raise ValueError("user_api_key_dict is required for WebSocket passthrough")

    return await websocket_passthrough_request(
        websocket=websocket,
        target=service_url,
        custom_headers=upstream_headers,
        user_api_key_dict=user_api_key_dict,
        forward_headers=False,
        endpoint="/vertex_ai/live",
        accept_websocket=False,
        builtin_provider_route=True,
        model=model,
        setup_model_rewriter=_build_vertex_live_setup_model_rewriter(
            vertex_project=resolved_project,
            vertex_location=resolved_location,
            configured_location=configured_location,
            llm_router=_get_llm_router(),
            keeps_caller_resource_path=allow_client_side_credentials,
        ),
    )


def create_vertex_ai_live_websocket_endpoint():
    """
    Create a Vertex AI Live WebSocket endpoint using the new passthrough pattern.

    This demonstrates how to use the create_websocket_passthrough_route function
    for a provider-specific WebSocket endpoint.
    """
    # This would be used like:
    # endpoint_func = create_vertex_ai_live_websocket_endpoint()
    # app.websocket("/vertex_ai/live")(endpoint_func)

    # For now, we'll keep the existing implementation since it has
    # provider-specific logic for Vertex AI credentials and headers
    return vertex_ai_live_websocket_passthrough


def create_generic_websocket_passthrough_endpoint(
    provider: str,
    target_url: str,
    custom_headers: dict[str, object] | None = None,
    forward_headers: bool = False,
    cost_per_request: float | None = None,
):
    """
    Create a generic WebSocket passthrough endpoint for any provider.

    This demonstrates the new WebSocket passthrough pattern that's similar to
    the HTTP create_pass_through_route function.

    Args:
        provider: The provider name (e.g., "anthropic", "cohere")
        target_url: The target WebSocket URL
        custom_headers: Custom headers to include
        forward_headers: Whether to forward incoming headers

    Returns:
        A WebSocket endpoint function that can be registered with app.websocket()

    Example usage:
        # Create a WebSocket endpoint for Anthropic
        anthropic_ws_func = create_generic_websocket_passthrough_endpoint(
            provider="anthropic",
            target_url="wss://api.anthropic.com/v1/ws",
            custom_headers={"x-api-key": "your-api-key"},
            forward_headers=True
        )

        # Register it in proxy_server.py
        app.websocket("/anthropic/ws")(anthropic_ws_func)
    """
    return create_websocket_passthrough_route(
        endpoint=f"/{provider}/ws",
        target=target_url,
        custom_headers=custom_headers,
        _forward_headers=forward_headers,
        cost_per_request=cost_per_request,
    )


@router.api_route(
    "/gigachat/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Gigachat Pass-through", "pass-through"],
)
async def gigachat_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    """
    [Docs](https://docs.litellm.ai/docs/pass_through/gigachat)
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    ## check for streaming
    request_body: Final[dict[str, object]] = await get_request_body(request)
    is_router_model = False  # rebind-ok: conditionally set to True when model uses router

    raw_model: Final = request_body.get("model")
    model: Final = raw_model if isinstance(raw_model, str) else None
    if model:
        is_router_model = is_passthrough_request_using_router_model(request_body, llm_router)
    elif any(word in endpoint for word in ("completions", "embeddings")):
        raise HTTPException(status_code=400, detail={"error": "Model is required in request body"})

    # If router model, use dedicated router passthrough handler
    # This uses the same common processing path as non-router models
    if model and is_router_model and llm_router:
        _mark_a_relay_that_rewrites_the_path(request, endpoint, model)
        return await handle_gigachat_passthrough_router_model(
            model=model,
            endpoint=endpoint,
            request=request,
            request_body=request_body,
            fastapi_response=fastapi_response,
            llm_router=llm_router,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )

    verbose_proxy_logger.debug(
        "Gigachat passthrough: Using direct Gigachat model '%s' for endpoint '%s'", model, endpoint
    )

    from litellm.llms.gigachat.authenticator import get_access_token
    from litellm.llms.gigachat.utils import GIGACHAT_BASE_URL

    base_target_url: Final = get_secret_str("GIGACHAT_API_BASE") or GIGACHAT_BASE_URL
    request_path: Final = httpx.URL(endpoint).path
    encoded_endpoint: Final = request_path if request_path.startswith("/") else f"/{request_path}"

    base_url: Final = httpx.URL(base_target_url)
    updated_url: Final = base_url.copy_with(
        path=HttpPassThroughEndpointHelpers.join_base_and_endpoint_path(base_url, encoded_endpoint)
    )

    is_streaming_request: Final = await is_streaming_request_fn(request)

    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(updated_url),
        custom_headers={"Authorization": f"Bearer {get_access_token()}"},
        is_streaming_request=is_streaming_request,
    )
    return await endpoint_func(
        request,
        fastapi_response,
        user_api_key_dict,
    )


async def handle_gigachat_passthrough_router_model(
    model: str,
    endpoint: str,
    request: Request,
    request_body: dict[str, object],
    fastapi_response: Response,
    llm_router: litellm.Router,
    user_api_key_dict: UserAPIKeyAuth,
    proxy_logging_obj: ProxyLoggingType,
    general_settings: dict,
    proxy_config: ProxyConfig,
    select_data_generator: Callable,
    user_model: str | None,
    user_temperature: float | None,
    user_request_timeout: float | None,
    user_max_tokens: int | None,
    user_api_base: str | None,
    version: str | None,
) -> Response | StreamingResponse:
    """
    Handle Gigachat passthrough for router models (models defined in config.yaml).

    Uses the same common processing path as non-router models to ensure
    metadata and hooks are properly initialized.

    Args:
        model: The router model name (e.g., "gigachat/gigachat-2")
        endpoint: The Gigachat endpoint path (e.g., "/chat/completions")
        request: The FastAPI request object
        request_body: The parsed request body
        llm_router: The LiteLLM router instance
        user_api_key_dict: The user API key authentication dictionary
        proxy_logging_obj: Proxy logging
        general_settings: Proxy general settings
        proxy_config: Proxy config
        select_data_generator: Select data generator function
        (additional args for common processing)

    Returns:
        Response or StreamingResponse depending on endpoint type
    """
    from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing

    is_streaming: Final = request_body.get("stream", False)  # pyright: ignore[reportUnknownVariableType]  # request_body is dict[Unknown, Unknown]

    data: Final[dict[str, object]] = await read_request_body(request=request)
    if user_api_key_dict is not None:
        auth_metadata: Final = {
            metadata_key: value
            for metadata_key, value in (
                ("user_api_key_user_id", getattr(user_api_key_dict, "user_id", None)),
                ("user_api_key_team_id", getattr(user_api_key_dict, "team_id", None)),
                ("user_api_key_org_id", getattr(user_api_key_dict, "org_id", None)),
                ("agent_id", getattr(user_api_key_dict, "agent_id", None)),
            )
            if value is not None
        }
        existing_metadata: Final = data.get("metadata")
        data["metadata"] = {
            **(existing_metadata if isinstance(existing_metadata, dict) else {}),
            **auth_metadata,
        }

    verbose_proxy_logger.debug(
        "Gigachat router passthrough: model='%s', endpoint='%s', streaming=%s", model, endpoint, is_streaming
    )

    # Use the common processing path (same as non-router models)
    # This ensures all metadata, hooks, and logging are properly initialized

    data["model"] = model
    data["method"] = request.method
    data["endpoint"] = endpoint
    data["json"] = request_body
    data["custom_llm_provider"] = "gigachat"

    keys: Final = [
        "gigachat_auth_url",
        "gigachat_access_token",
        "gigachat_scope",
        "api_base",
        "api_key",
    ]
    for key in keys:
        data.pop(key, None)

    client: Final = get_async_httpx_client(
        llm_provider=LlmProviders.GIGACHAT,
        params={
            "timeout": httpx.Timeout(timeout=600.0, connect=5.0),
        },
    )

    data["client"] = client
    base_llm_response_processor: Final = ProxyBaseLLMRequestProcessing(data=data)

    # Use the common passthrough processing to handle metadata and hooks
    # This also handles all response formatting (streaming/non-streaming) and exceptions
    try:
        result = await base_llm_response_processor.base_passthrough_process_llm_request(  # rebind-ok: assigned once in try block
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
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
    except Exception as e:  # noqa: BLE001 # Safe catch-all for handle exception
        # Use common exception handling
        raise await base_llm_response_processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
        )
    else:
        if isinstance(result, StreamingResponse):
            if result.headers.get("Content-Type") is None:
                result.headers["Content-Type"] = "text/event-stream; charset=utf-8"

        return result


@router.api_route(
    "/watsonx/{endpoint:path}",
    methods=["GET", "POST", "PUT", "DELETE", "PATCH"],
    tags=["Watsonx Pass-through", "pass-through"],
)
async def watsonx_proxy_route(
    endpoint: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Watsonx pass-through endpoint.
    Allows using Watsonx APIs with automatic IAM token management and version parameter injection.

    Example:
        POST /watsonx/ml/v1/text/tokenization
        POST /watsonx/ml/v1/text/generation
    """
    # Direct passthrough with WatsonxPassthroughConfig
    from litellm.types.utils import LlmProviders
    from litellm.utils import ProviderConfigManager

    provider_config: Final = ProviderConfigManager.get_provider_passthrough_config(
        provider=LlmProviders.WATSONX,
        model="",
    )

    if provider_config is None:
        raise HTTPException(status_code=404, detail="Watsonx passthrough config not found")

    watsonx_credentials: Final = passthrough_endpoint_router.get_proxy_wide_deployment_credentials(
        custom_llm_provider="watsonx"
    )
    api_key: Final = watsonx_credentials.api_key if watsonx_credentials is not None else None
    api_base: Final = watsonx_credentials.api_base if watsonx_credentials is not None else None

    # Get complete URL with version parameter
    complete_url, _ = provider_config.get_complete_url(
        api_base=api_base,
        api_key=api_key,
        model="",
        endpoint=endpoint,
        request_query_params=None,
        litellm_params={},
    )

    # Get auth headers with IAM token
    auth_headers: Final = provider_config.validate_environment(
        headers={},
        model="",
        messages=[],
        optional_params={},
        litellm_params={},
        api_key=api_key,
        api_base=api_base,
    )

    # Check for streaming
    is_streaming_request = False
    if request.method == "POST":
        if "multipart/form-data" not in request.headers.get("content-type", ""):
            _request_body = await _json_request_body(request)
        else:
            _request_body = await get_form_data(request)

        if _request_body.get("stream"):
            is_streaming_request = True

    request_query_params: Final = dict(request.query_params)
    if request_query_params.get("version") is None:
        request_query_params["version"] = litellm.WATSONX_DEFAULT_API_VERSION

    # Create pass-through endpoint
    endpoint_func: Final = create_pass_through_route(
        endpoint=endpoint,
        target=str(complete_url),
        custom_headers=auth_headers,
        is_streaming_request=is_streaming_request,
        custom_llm_provider="watsonx",
        query_params=request_query_params,
    )

    return await endpoint_func(
        request,
        fastapi_response,
        user_api_key_dict,
    )
