import asyncio
import contextlib
import copy
import json
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from functools import partial
from itertools import chain
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    Literal,
    NamedTuple,
    Protocol,
    TypeAlias,
    cast,
    get_args,
    runtime_checkable,
)

import fastapi
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from openai.types.responses import ResponseItemList
from openai.types.responses.response_create_params import ResponseInputParam
from pydantic import BeforeValidator, ConfigDict, JsonValue, TypeAdapter, ValidationError, with_config
from starlette.websockets import WebSocket, WebSocketDisconnect
from typing_extensions import NotRequired, ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.anthropic_interface.exceptions.exception_mapping_utils import AnthropicExceptionMapping
from litellm.caching.dual_cache import DualCache
from litellm.constants import (
    AGENT_ATTRIBUTION_METADATA_KEYS,
    CALLER_SESSION_ID_METADATA_KEY,
    EMPTY_MAPPING,
    MANAGED_BACKGROUND_RESPONSE_METADATA_KEY,
    PROXY_BATCH_POLLING_ENABLED,
    SESSION_ID_GENERATED_METADATA_KEY,
    SESSION_ID_OMITTED_METADATA_KEY,
    TERMINAL_RESPONSE_STATUSES,
)
from litellm.cost.shared.response_usage import requested_background_options
from litellm.exceptions import EndpointNotSupportedByModelError, RateLimitError
from litellm.integrations.custom_guardrail import (
    ModifyResponseException,
    guardrail_request_data_with_streaming,
    without_server_streaming_classification,
)
from litellm.litellm_core_utils.attempt_settlement import release_in_background
from litellm.litellm_core_utils.core_helpers import (
    UPSTREAM_USAGE_COST,
    apply_best_effort_alias,
    as_str_mapping,
    get_metadata_variable_name_from_kwargs,
)
from litellm.litellm_core_utils.internal_call_metadata import is_background_response, requests_background
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias
from litellm.litellm_core_utils.socket_logging import collect_socket_logging
from litellm.litellm_core_utils.token_counter import usage_tokenizer_model
from litellm.litellm_core_utils.tool_fields import TOOL_FIELDS, first_validation_error
from litellm.llms.openai.responses.guardrail_translation.handler import (
    OpenAIResponsesHandler,
    build_blocked_response,
)
from litellm.proxy._types import *
from litellm.proxy.auth.auth_checks import (
    can_customer_access_model,
    check_end_user_spend,
    get_team_object,
    is_model_cost_zero,
    requests_guardrail_modification,
    require_guardrail_modification_permission,
    resolve_and_validate_end_user_id,
    token_end_user_budget_id,
)
from litellm.proxy.auth.auth_utils import carries_client_side_overrides, get_end_user_id_from_request_body
from litellm.proxy.auth.user_api_key_auth import (
    UserAPIKeyAuth,
    user_api_key_auth,
    user_api_key_auth_websocket,
)
from litellm.proxy.common_request_processing import (
    RESPONSES_SSE_FRAMING,
    ProxyBaseLLMRequestProcessing,
    cost_headers,
    create_response,
    proxy_exception_from_route_error,
    refuse_response_vector_stores_the_key_may_not_use,
    refuse_s3_media_the_key_may_not_read,
    resolve_counted_tool_fields,
    resolve_litellm_call_id,
)
from litellm.proxy.common_utils.error_body_call_id import error_body_call_id, with_call_id
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    _safe_set_request_parsed_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
    safe_get_request_headers,
    safe_set_request_parsed_body,
)
from litellm.proxy.common_utils.openai_error_payload import (
    LITELLM_CALL_ID_HEADER,
    error_status_code,
    openai_error_type_for_status,
    with_litellm_call_id,
)
from litellm.proxy.common_utils.token_count_log import answered_with_litellm_call_id, rejected_token_count
from litellm.proxy.common_utils.token_count_settings import count_source_fields
from litellm.proxy.hooks.proxy_track_cost_callback import ProxyDBLogger
from litellm.proxy.hooks.responses_id_security import ResponsesIDSecurity, decrypted_response_id
from litellm.proxy.litellm_pre_call_utils import (
    _CLIENT_PRICING_METADATA_FIELDS,  # pyright: ignore[reportPrivateUsage]  # the HTTP path's own strip list
    _UNTRUSTED_METADATA_CONTROL_FIELDS,  # pyright: ignore[reportPrivateUsage]  # the HTTP path's own strip list
    _UNTRUSTED_ROOT_CONTROL_FIELDS,  # pyright: ignore[reportPrivateUsage]  # the HTTP path's own strip list
    ROUTER_RESERVED_METADATA_FIELDS,
    LiteLLMProxyRequestSetup,
    add_guardrails_from_policy_engine,
    caller_alias_target,
    client_pricing_fields_stripped_for,
    is_chat_completions_body,
    request_routing_metadata,
    request_served_model,
    should_auto_drop_params_for_agentic_cli,
)
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.batch_attribution import (
    request_tags_from_request_data,
)
from litellm.proxy.route_llm_request import raise_if_required_body_param_missing
from litellm.proxy.utils import (
    FAILURE_ROW_ALREADY_WRITTEN,
    FAILURE_ROW_ALREADY_WRITTEN_KEY,
    count_request_input_tokens,
    handle_exception_on_proxy,
)
from litellm.redis.stores.spend_counters import end_user_counter
from litellm.responses.input_items_query import INPUT_ITEMS_QUERY_KEYS
from litellm.responses.litellm_completion_transformation.compaction_items import messages_since_newest_compaction
from litellm.responses.litellm_completion_transformation.count_request import MODEL_FILE_ID_MAPPING_FIELD
from litellm.responses.retrieve_stream_query import RETRIEVE_INCLUDE_QUERY_KEYS, RETRIEVE_STREAM_QUERY_KEYS
from litellm.responses.streaming_iterator import (
    GuardedResponsesWsFrame,
    ResponsesWsFrameGuard,
    ResponsesWsFrameRejection,
    ResponsesWsModelCheck,
    is_warmup_response_create,
    responses_ws_error_frame,
    responses_ws_error_type,
    spawn_logging_task,
    turn_refusal_frame,
)
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.router import Router
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import (
    REASONING_EFFORT,
    ResponsesAPIResponse,
)
from litellm.types.responses.main import DeleteResponseResult
from litellm.types.router import Deployment
from litellm.types.token_count import TokenCountSourceFields
from litellm.types.utils import ADDRESSED_RESPONSE_ID_FIELD, CallTypes, TokenCountResponse
from litellm.utils import get_base_model_from_metadata

if TYPE_CHECKING:
    from litellm.proxy.utils import ProxyLogging

router: Final = APIRouter()
_RESPONSES_WS_CONFIG_VALUE_ADAPTER: Final[TypeAdapter[object | None]] = TypeAdapter(object | None)
_DECODED_JSON: Final = TypeAdapter(object)
_PROXY_SERVER_REQUEST_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_MODEL_GROUP_ALIAS_ADAPTER: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])
_RETRIEVE_QUERY_PARAMS: Final = tuple(sorted(RETRIEVE_INCLUDE_QUERY_KEYS | RETRIEVE_STREAM_QUERY_KEYS))
_INPUT_ITEMS_QUERY_PARAMS: Final = tuple(sorted(INPUT_ITEMS_QUERY_KEYS))
_RETRIEVE_QUERY_OPENAPI: Final = {
    "parameters": [
        {
            "name": "stream",
            "in": "query",
            "required": False,
            "schema": {"type": "boolean"},
            "description": "Replay the response's events as server-sent events (OpenAI, Azure, and Azure AI Foundry)",
        },
        {
            "name": "starting_after",
            "in": "query",
            "required": False,
            "schema": {"type": "integer", "minimum": 0},
            "description": "With stream=true, replay only the events after this sequence number",
        },
        {
            "name": "include",
            "in": "query",
            "required": False,
            "schema": {"type": "array", "items": {"type": "string"}},
            "description": "Additional output data to include, forwarded to the provider",
        },
        {
            "name": "include_obfuscation",
            "in": "query",
            "required": False,
            "schema": {"type": "boolean"},
            "description": "With stream=true, whether delta events carry obfuscation padding",
        },
    ]
}

_INPUT_ITEMS_QUERY_OPENAPI: Final = {
    "parameters": [
        {
            "name": "after",
            "in": "query",
            "required": False,
            "schema": {"type": "string"},
            "description": "An item ID to list items after, used in pagination",
        },
        {
            "name": "before",
            "in": "query",
            "required": False,
            "schema": {"type": "string"},
            "description": "An item ID to list items before, used in pagination",
        },
        {
            "name": "include",
            "in": "query",
            "required": False,
            "schema": {"type": "array", "items": {"type": "string"}},
            "description": "Additional fields to include in the response, forwarded to the provider",
        },
        {
            "name": "limit",
            "in": "query",
            "required": False,
            "schema": {"type": "integer", "minimum": 0, "default": 20},
            "description": "How many items to return, with the range enforced by the provider",
        },
        {
            "name": "order",
            "in": "query",
            "required": False,
            "schema": {"type": "string", "enum": ["asc", "desc"], "default": "desc"},
            "description": "The order to return the input items in",
        },
    ]
}

_ResponseDocSchemas: TypeAlias = dict[int | str, dict[str, object]]  # fastapi's responses kwarg

RESPONSES_API_RESPONSE_SCHEMAS: Final[_ResponseDocSchemas] = {
    200: {
        "model": ResponsesAPIResponse,
        "content": {
            "text/event-stream": {"schema": {"type": "string", "description": "Server sent events when stream=true"}}
        },
    }
}
DELETE_RESPONSE_SCHEMAS: Final[_ResponseDocSchemas] = {200: {"model": DeleteResponseResult}}
RESPONSE_ITEM_LIST_SCHEMAS: Final[_ResponseDocSchemas] = {200: {"model": ResponseItemList}}

_user_api_key_auth_dep: Final = Depends(user_api_key_auth)
_RESPONSES_TAGS: Final[list[str | Enum]] = ["responses"]  # mutable-ok: fastapi's route signature requires list tags

_TOOL_PAYLOAD_KEYS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "custom": ("name", "description", "format"),
        "function": ("name", "description", "parameters", "strict"),
    }
)
_EMPTY_TOOL_PAYLOAD: Final[Mapping[str, object]] = MappingProxyType({})


def _extra_query_with_query_params(
    body_extra_query: object, request: Request, keys: Sequence[str]
) -> Mapping[str, object] | None:
    query: Final = {
        key: values[0] if len(values) == 1 else values for key in keys if (values := request.query_params.getlist(key))
    }
    if not query:
        return None
    return {**(body_extra_query if isinstance(body_extra_query, dict) else {}), **query}


def _convert_tool_payload_value(key: str, value: object, *, to_chat: bool) -> object:
    if key != "format" or not isinstance(value, dict):
        return value
    from litellm.litellm_core_utils.prompt_templates.common_utils import (
        convert_custom_tool_format_to_chat_shape,
        convert_custom_tool_format_to_responses_shape,
    )

    convert = convert_custom_tool_format_to_chat_shape if to_chat else convert_custom_tool_format_to_responses_shape
    return convert(value)


def _convert_tool_envelope(obj: object, *, to_chat: bool) -> object:
    if not isinstance(obj, dict):
        return obj
    tool_type: Final = obj.get("type")
    payload_keys: Final = _TOOL_PAYLOAD_KEYS.get(tool_type)
    if payload_keys is None:
        return obj
    nested: Final = obj.get(tool_type)
    nested_source: Final = nested if isinstance(nested, dict) else _EMPTY_TOOL_PAYLOAD
    payload: Final = {
        key: _convert_tool_payload_value(key, nested_source[key] if key in nested_source else obj[key], to_chat=to_chat)
        for key in payload_keys
        if key in nested_source or key in obj
    }
    if "name" not in payload:
        return obj
    return {"type": tool_type, tool_type: payload} if to_chat else {"type": tool_type, **payload}


def _normalize_tool_dialect(
    data: dict[str, object], *, to_chat: bool
) -> dict[str, object]:  # mutable-ok: the parsed request body contract is a plain dict
    tools: Final = data.get("tools")
    tool_choice: Final = data.get("tool_choice")
    normalized_tools: Final = (
        [_convert_tool_envelope(tool, to_chat=to_chat) for tool in tools] if isinstance(tools, list) else tools
    )
    normalized_choice: Final = _convert_tool_envelope(tool_choice, to_chat=to_chat)
    if normalized_tools == tools and normalized_choice == tool_choice:
        return data
    replaceable: Final = (("tools", normalized_tools), ("tool_choice", normalized_choice))
    return {**data, **{key: value for key, value in replaceable if key in data}}


_CURSOR_THINKING_SEPARATOR: Final = "-thinking-"
_CURSOR_FAST_SUFFIX: Final = "-fast"
_CURSOR_THINKING_LEVELS: Final[frozenset[str]] = frozenset(get_args(REASONING_EFFORT))


class _CursorModelVariant(NamedTuple):
    base_model: str
    reasoning_effort: str | None


def _parse_cursor_model_variant(model: str) -> _CursorModelVariant:
    stripped: Final = model.removesuffix(_CURSOR_FAST_SUFFIX)
    base, separator, level = stripped.rpartition(_CURSOR_THINKING_SEPARATOR)
    if separator and base and level in _CURSOR_THINKING_LEVELS:
        return _CursorModelVariant(base, level)
    return _CursorModelVariant(stripped, None)


def _router_can_serve(model: str, llm_router: "Router | None") -> bool:
    if llm_router is None:
        return False
    registry: Final = llm_router.registry()
    if registry.resolve(model, kind="recognized"):
        return True
    if model in registry.names(kind="team_public"):
        return True
    return bool(registry.patterns().get_pattern(model))


def _resolve_cursor_model_variant(
    data: dict[str, object], llm_router: "Router | None"
) -> dict[str, object]:  # mutable-ok: the parsed request body contract is a plain dict
    model: Final = data.get("model")
    if not isinstance(model, str) or _router_can_serve(model, llm_router):
        return data
    variant: Final = _parse_cursor_model_variant(model)
    if variant.base_model == model or not _router_can_serve(variant.base_model, llm_router):
        return data
    resolved: Final = {**data, "model": variant.base_model}
    if variant.reasoning_effort is None:
        return resolved
    if is_chat_completions_body(data):
        if "reasoning_effort" in data:
            return resolved
        return {**resolved, "reasoning_effort": variant.reasoning_effort}
    reasoning: Final = data.get("reasoning")
    if isinstance(reasoning, dict):
        if reasoning.get("effort"):
            return resolved
        return {**resolved, "reasoning": {**reasoning, "effort": variant.reasoning_effort}}
    return {**resolved, "reasoning": {"effort": variant.reasoning_effort}}


async def _resolve_cursor_model_variant_before_auth(request: Request) -> None:
    from litellm.proxy.proxy_server import llm_router

    try:
        raw_body: Final = await read_request_body(request=request)
    except (json.JSONDecodeError, ProxyException):
        return
    resolved: Final = _resolve_cursor_model_variant(raw_body, llm_router)
    if resolved is not raw_body:
        safe_set_request_parsed_body(request=request, parsed_body=resolved)


@router.post(
    "/v1/responses",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
    responses=RESPONSES_API_RESPONSE_SCHEMAS,
)
@router.post(
    "/responses",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
    responses=RESPONSES_API_RESPONSE_SCHEMAS,
)
@router.post(
    "/openai/v1/responses",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
    responses=RESPONSES_API_RESPONSE_SCHEMAS,
)
async def responses_api(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Follows the OpenAI Responses API spec: https://platform.openai.com/docs/api-reference/responses

    Supports background mode with polling_via_cache for partial response retrieval.
    When background=true and polling_via_cache is enabled, returns a polling_id immediately
    and streams the response in the background, updating Redis cache.

    ```bash
    # Normal request
    curl -X POST http://localhost:4000/v1/responses \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
    -d '{
        "model": "gpt-4o",
        "input": "Tell me about AI"
    }'

    # Background request with polling
    curl -X POST http://localhost:4000/v1/responses \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
    -d '{
        "model": "gpt-4o",
        "input": "Tell me about AI",
        "background": true
    }'
    ```
    """
    from litellm.proxy.proxy_server import (
        background_responses_input_error,
        general_settings,
        llm_router,
        native_background_mode,
        polling_cache_ttl,
        polling_via_cache_enabled,
        proxy_config,
        proxy_logging_obj,
        read_request_body,
        redis_usage_cache,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    native_data_generator: Final = partial(select_data_generator, responses_stream_errors=True)
    data = await read_request_body(request=request)  # rebind-ok: pre-existing rebinding on a rename-only line

    # Check if polling via cache should be used for this request
    from litellm.proxy.response_polling.polling_handler import (
        should_use_polling_for_request,
    )

    should_use_polling: Final = should_use_polling_for_request(
        background_mode=data.get("background", False),
        polling_via_cache_enabled=polling_via_cache_enabled,
        redis_cache=redis_usage_cache,
        model=data.get("model", ""),
        llm_router=llm_router,
        native_background_mode=native_background_mode,
    )

    # If polling is enabled, use polling mode
    if should_use_polling:
        from litellm.proxy.response_polling.background_streaming import (
            background_streaming_task,
        )
        from litellm.proxy.response_polling.polling_handler import (
            ResponsePollingHandler,
        )

        verbose_proxy_logger.info("Starting background response with polling for model=%s", data.get("model"))

        # Run pre-call checks (rate limits, guardrails, budget) BEFORE creating
        # polling ID. This ensures rate-limited requests get a synchronous 429
        # instead of a polling ID that immediately fails in the background task.
        processor = ProxyBaseLLMRequestProcessing(data=data, route_type="aresponses")
        try:
            # A background request runs after its polling id is returned, so a total_timeout it
            # cannot apply is refused (or a header one dropped) before the id is handed out.
            _ = processor.total_timeout_for(request, "aresponses", is_streaming_request=None)
            data, _logging_obj = await processor.common_processing_pre_call_logic(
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
                model=None,
                route_type="aresponses",
                llm_router=llm_router,
            )
            responses_request: Final = _PROXY_SERVER_REQUEST_ADAPTER.validate_python(data)
            raise_if_required_body_param_missing(route_type="aresponses", data=responses_request, llm_router=llm_router)
            refused_input: Final = background_responses_input_error(responses_request)
            if refused_input is not None:
                raise refused_input
        except Exception as e:
            raise await processor.handle_llm_api_exception(
                e=e,
                user_api_key_dict=user_api_key_dict,
                proxy_logging_obj=proxy_logging_obj,
                version=version,
            )

        # Initialize polling handler with configured TTL (from global config)
        polling_handler: Final = ResponsePollingHandler(
            redis_cache=redis_usage_cache,
            ttl=polling_cache_ttl,  # Global var set at startup
        )

        # Generate polling ID
        polling_id: Final = ResponsePollingHandler.generate_polling_id()

        # Create initial state in Redis
        initial_state: Final = await polling_handler.create_initial_state(
            polling_id=polling_id,
            request_data=data,
        )

        # Start background task to stream and update cache.
        # Pass pre-processed data so the background task skips pre-call logic
        # (rate limits, guardrails already checked above).
        asyncio.create_task(
            background_streaming_task(
                polling_id=polling_id,
                data=dict(_without_managed_background_marker(data)),
                polling_handler=polling_handler,
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                general_settings=general_settings,
                llm_router=llm_router,
                proxy_config=proxy_config,
                proxy_logging_obj=proxy_logging_obj,
                select_data_generator=native_data_generator,
                user_model=user_model,
                user_temperature=user_temperature,
                user_request_timeout=user_request_timeout,
                user_max_tokens=user_max_tokens,
                user_api_base=user_api_base,
                version=version,
            )
        )

        # Return OpenAI Response object format (initial state)
        # https://platform.openai.com/docs/api-reference/responses/object
        return initial_state

    # Normal response flow
    processor = ProxyBaseLLMRequestProcessing(data=data)
    try:
        response: Final = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="aresponses",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=(
                partial(_streamed_background_data_generator, native_data_generator, proxy_logging_obj)
                if requests_background(_PROXY_SERVER_REQUEST_ADAPTER.validate_python(data))
                else native_data_generator
            ),
            sse_framing=RESPONSES_SSE_FRAMING,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )

        if isinstance(response, ResponsesAPIResponse) and (data.get("background") or is_background_response(response)):
            managed_files_obj: Final = _managed_files_hook(proxy_logging_obj)

            if managed_files_obj and llm_router:
                try:
                    hidden_params: Final = getattr(response, "_hidden_params", {}) or {}
                    model_id: Final = hidden_params.get("model_id", None)

                    if not model_id:
                        verbose_proxy_logger.warning(
                            "No model_id found in response hidden params for response %s, skipping managed object storage",
                            response.id,
                        )
                        raise Exception("No model_id found in response hidden params")
                    request_data: Final = _PROXY_SERVER_REQUEST_ADAPTER.validate_python(processor.data)
                    await managed_files_obj.store_unified_object_id(
                        unified_object_id=response.id,
                        file_object=_with_requested_background_options(response, request_data),
                        litellm_parent_otel_span=None,
                        model_object_id=decrypted_response_id(response.id),
                        file_purpose="response",
                        user_api_key_dict=user_api_key_dict,
                        request_tags=_background_response_spend_tags(request_data),
                        persist_attribution=True,
                    )

                    verbose_proxy_logger.info(
                        "Stored background response %s in managed objects table with unified_id=%s",
                        response.id,
                        response.id,
                    )
                except Exception as e:
                    verbose_proxy_logger.error("Failed to store background response in managed objects table: %s", e)

        return response
    except ModifyResponseException as e:
        # Guardrail passthrough: return violation message in Responses API format (200)
        _data: Final = e.request_data
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=e,
            request_data=_data,
        )

        if data.get("stream") is True:
            block_chunks: Final = OpenAIResponsesHandler().build_block_sse_chunks(e)

            async def _blocked_stream() -> AsyncGenerator[str, None]:
                for chunk in block_chunks:
                    yield chunk.decode()

            return await create_response(generator=_blocked_stream(), media_type="text/event-stream", headers={})
        return build_blocked_response(e)
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


@router.get(
    "/cursor/models",
    dependencies=(_user_api_key_auth_dep,),
    tags=_RESPONSES_TAGS,
)
@router.get(
    "/cursor/v1/models",
    dependencies=(_user_api_key_auth_dep,),
    tags=_RESPONSES_TAGS,
)
async def cursor_model_list(
    user_api_key_dict: UserAPIKeyAuth = _user_api_key_auth_dep,
):
    """
    OpenAI-compatible model listing for the Cursor BYOK base URL.

    Clients pointed at `<proxy>/cursor` as an OpenAI-compatible base URL resolve and
    verify models via `GET {base}/models` (the OpenAI SDK contract). Without this
    route those requests fall through to the Cursor Cloud Agents passthrough, which
    demands a Cursor API key and 401s, so key verification silently fails before any
    chat request is ever sent. Delegates to the standard `/v1/models` handler.
    """
    from litellm.proxy.proxy_server import model_list

    return await model_list(user_api_key_dict=user_api_key_dict)


def _dispatched_prompt_token_counter(logging_obj: LiteLLMLoggingObj) -> Callable[[], int]:
    return lambda: count_request_input_tokens(
        model=usage_tokenizer_model(
            str(logging_obj.model_call_details.get("model") or ""),
            get_base_model_from_metadata(logging_obj.model_call_details),
        ),
        request_input=messages_since_newest_compaction(logging_obj.model_call_details.get("messages")),
        system_input=None,
    )


@router.post(
    "/cursor/chat/completions",
    dependencies=[
        Depends(_resolve_cursor_model_variant_before_auth),
        Depends(user_api_key_auth),
    ],
    tags=["responses"],
)
async def cursor_chat_completions(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Cursor BYOK endpoint. Accepts both request shapes Cursor sends to its OpenAI-compatible
    base URL and always answers in chat completions format.

    Cursor agent mode sends Responses API format bodies (`input`, flat tool defs, `reasoning`,
    custom tools) to the chat/completions path while expecting chat completions responses;
    those are routed through the Responses API pipeline and converted back. Genuine chat
    completions bodies (`messages` present) are routed through the standard chat completions
    pipeline, after normalizing each level of the `tools` array and `tool_choice` to the chat
    completions shapes OpenAI requires. Cursor mixes Responses API shapes into chat bodies
    per level, independently: a flat tool def (`{"type": "custom", "name": "ApplyPatch", ...}`)
    gets nested under `custom`, and a flat grammar format
    (`{"type": "grammar", "definition", "syntax"}`) gets wrapped as
    `{"type": "grammar", "grammar": {...}}` wherever it appears, including inside tool defs
    Cursor already sent pre-nested.

    ```bash
    curl -X POST http://localhost:4000/cursor/chat/completions \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
    -d '{
        "model": "gpt-4o",
        "input": [{"role": "user", "content": "Hello"}]
    }'
    Responds back in chat completions format.
    ```
    """
    from litellm.completion_extras.litellm_responses_transformation.handler import (
        responses_api_bridge,
    )
    from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
    from litellm.proxy.proxy_server import (
        async_data_generator,
        chat_completion,
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )
    from litellm.types.llms.openai import ResponseAPIUsage, ResponsesAPIResponse
    from litellm.types.utils import ModelResponse

    raw_body: Final = await read_request_body(request=request)

    if is_chat_completions_body(raw_body):
        # Genuine chat completions body (Cursor sends these for models whose BYOK it
        # already fixed); delegate so behavior matches /chat/completions exactly.
        # Keyed on messages CONTENT, not key presence: Cursor can send a null or
        # empty messages stub alongside a real agent-mode input array
        normalized: Final = _normalize_tool_dialect(raw_body, to_chat=True)
        if normalized is not raw_body:
            safe_set_request_parsed_body(request=request, parsed_body=normalized)
        return await chat_completion(
            request=request,
            fastapi_response=fastapi_response,
            model=None,
            user_api_key_dict=user_api_key_dict,
        )

    # OpenAI's Responses API rejects chat-completions-only stream_options
    # (Cursor sends include_usage); usage arrives via response.completed anyway.
    # Rebuild rather than pop: _read_request_body can return the request-scope
    # cached parsed-body dict itself, and removing keys from it corrupts the
    # cache's key snapshot so later readers get an empty body
    body_without_stream_options: Final = {key: value for key, value in raw_body.items() if key != "stream_options"}

    data: Final = _normalize_tool_dialect(body_without_stream_options, to_chat=False)

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)

    def cursor_data_generator(
        response: object, user_api_key_dict: UserAPIKeyAuth, request_data, request: Request | None = None
    ):
        """
        Custom generator that transforms Responses API streaming chunks to chat completion chunks.

        This generator is used for the cursor endpoint to convert Responses API format responses
        to chat completion format that Cursor IDE expects.

        Args:
            response: The streaming Responses API event iterator (router-wrapped or not)
            user_api_key_dict: User API key authentication dict
            request_data: Request data containing model, logging_obj, etc.
            request: The originating FastAPI request, forwarded for disconnect handling

        Returns:
            Async generator that yields SSE-formatted chat completion chunks
        """
        # Any async-iterable here is a Responses API event stream needing conversion.
        # Class-identity checks miss router-wrapped streams (e.g.
        # HiddenParamsAsyncIteratorWrapper around LiteLLMCompletionStreamingIterator),
        # which previously leaked raw Responses events to the client.
        if hasattr(response, "__anext__"):
            # Transform Responses API iterator to chat completion iterator
            # Cast to AsyncIterator[str] since the stream implements __aiter__/__anext__
            completion_stream: Final = responses_api_bridge.transformation_handler.get_model_response_iterator(
                streaming_response=cast(AsyncIterator[str], response),
                sync_stream=False,
                json_mode=False,
            )
            # Wrap in CustomStreamWrapper to get the async generator
            logging_obj: Final = request_data.get("litellm_logging_obj")
            streamwrapper: Final = CustomStreamWrapper(
                completion_stream=completion_stream,
                model=request_data.get("model", ""),
                custom_llm_provider=None,
                logging_obj=logging_obj,
                count_prompt_tokens=(
                    _dispatched_prompt_token_counter(logging_obj)
                    if isinstance(logging_obj, LiteLLMLoggingObj)
                    else None
                ),
            )
            # Use async_data_generator to format as SSE
            return async_data_generator(
                response=streamwrapper,
                user_api_key_dict=user_api_key_dict,
                request_data=request_data,
                request=request,
                dispatched_call_type=processor.route_type,
            )
        # Otherwise, use the default generator
        return async_data_generator(
            response=response,
            user_api_key_dict=user_api_key_dict,
            request_data=request_data,
            request=request,
            dispatched_call_type=processor.route_type,
        )

    try:
        response: Final = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="aresponses",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=cursor_data_generator,
            read_stream_on_after_disconnect=False,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )

        # Transform non-streaming Responses API response to chat completions format
        if isinstance(response, ResponsesAPIResponse):
            logging_obj: Final = _DECODED_JSON.validate_python(processor.data.get("litellm_logging_obj"))
            hidden_params: Final = response.hidden_params
            chat_source: Final = (
                response.model_copy(
                    update={"usage": response.usage.model_copy(update={"cost": hidden_params[UPSTREAM_USAGE_COST]})}
                )
                if isinstance(response.usage, ResponseAPIUsage) and UPSTREAM_USAGE_COST in hidden_params
                else response
            )
            transformed_response: Final = responses_api_bridge.transformation_handler.transform_response(
                model=processor.data.get("model", ""),
                raw_response=chat_source,
                model_response=ModelResponse(),
                logging_obj=logging_obj,
                request_data=processor.data,
                messages=processor.data.get("input", []),
                optional_params={},
                litellm_params={},
                encoding=None,
                api_key=None,
                json_mode=None,
            )
            return transformed_response

        # Streaming responses are already transformed by cursor_select_data_generator
        return response
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


@router.get(
    "/v1/responses/{response_id}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
    responses=RESPONSES_API_RESPONSE_SCHEMAS,
    openapi_extra=_RETRIEVE_QUERY_OPENAPI,
)
@router.get(
    "/responses/{response_id}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
    responses=RESPONSES_API_RESPONSE_SCHEMAS,
    openapi_extra=_RETRIEVE_QUERY_OPENAPI,
)
@router.get(
    "/openai/v1/responses/{response_id}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
    responses=RESPONSES_API_RESPONSE_SCHEMAS,
    openapi_extra=_RETRIEVE_QUERY_OPENAPI,
)
async def get_response(
    response_id: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Get a response by ID.
    
    Supports both:
    - Polling IDs (litellm_poll_*): Returns cumulative cached content from background responses
    - Provider response IDs: Passes through to provider API
    
    Follows the OpenAI Responses API spec: https://platform.openai.com/docs/api-reference/responses/get
    
    ```bash
    # Get polling response
    curl -X GET http://localhost:4000/v1/responses/litellm_poll_abc123 \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    
    # Get provider response
    curl -X GET http://localhost:4000/v1/responses/resp_abc123 \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY"

    # Resume a background response's event stream after sequence number 7
    curl -N "http://localhost:4000/v1/responses/resp_abc123?stream=true&starting_after=7" \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        read_request_body,
        redis_usage_cache,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )
    from litellm.proxy.response_polling.polling_handler import ResponsePollingHandler

    # Check if this is a polling ID
    if ResponsePollingHandler.is_polling_id(response_id):
        # Handle polling response
        if not redis_usage_cache:
            raise HTTPException(
                status_code=500,
                detail="Redis cache not configured. Polling requires Redis.",
            )

        polling_handler: Final = ResponsePollingHandler(redis_cache=redis_usage_cache)

        # Get current state from cache
        state: Final = await polling_handler.get_state(response_id)

        if not state:
            raise HTTPException(
                status_code=404,
                detail=f"Polling response {response_id} not found or expired",
            )

        # Return the whole state directly (OpenAI Response object format)
        # https://platform.openai.com/docs/api-reference/responses/object
        return state

    # Normal provider response flow
    data: Final[dict[str, object]] = await read_request_body(request=request)
    read_settles_billing: Final = not carries_client_side_overrides(
        data, serving_deployment=_serving_deployment(response_id, llm_router)
    )
    data["response_id"] = response_id
    retrieve_extra_query: Final = _extra_query_with_query_params(
        data.get("extra_query"), request, _RETRIEVE_QUERY_PARAMS
    )
    if retrieve_extra_query is not None:
        data["extra_query"] = retrieve_extra_query
    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        response: Final[object] = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="aget_responses",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=partial(
                _streamed_retrieval_data_generator,
                partial(select_data_generator, responses_stream_errors=True),
                response_id,
                read_settles_billing,
            ),
            sse_framing=RESPONSES_SSE_FRAMING,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    await _bill_finished_background_response(
        response=response,
        response_id=response_id,
        user_api_key_dict=user_api_key_dict,
        fastapi_response=fastapi_response,
        read_settles_billing=read_settles_billing,
    )
    return response


def _background_response_spend_tags(data: Mapping[str, object]) -> tuple[str, ...] | None:
    proxy_server_request: Final = data.get("proxy_server_request")
    client_tags: Final = (
        StandardLoggingPayloadSetup.get_request_tags(
            {}, _PROXY_SERVER_REQUEST_ADAPTER.validate_python(proxy_server_request)
        )
        if isinstance(proxy_server_request, dict)
        else []
    )
    tags: Final = (*(request_tags_from_request_data(data) or ()), *client_tags)
    return tags or None


@runtime_checkable
class _BackgroundResponseStore(Protocol):
    async def store_unified_object_id(
        self,
        unified_object_id: str,
        file_object: ResponsesAPIResponse,
        litellm_parent_otel_span: None,
        model_object_id: str,
        file_purpose: Literal["response"],
        user_api_key_dict: UserAPIKeyAuth,
        request_tags: Sequence[str] | None = None,
        persist_attribution: bool = False,
    ) -> None: ...

    async def track_untracked_background_response(
        self,
        response_id: str,
        response: ResponsesAPIResponse,
        user_api_key_dict: UserAPIKeyAuth,
        request_tags: Sequence[str] | None = None,
    ) -> bool: ...


def _managed_files_hook(proxy_logging_obj: "ProxyLogging") -> _BackgroundResponseStore | None:
    hook: Final = proxy_logging_obj.get_proxy_hook("managed_files")
    return hook if isinstance(hook, _BackgroundResponseStore) else None


async def _bill_finished_background_response(
    response: object,
    response_id: str,
    user_api_key_dict: UserAPIKeyAuth,
    fastapi_response: Response,
    read_settles_billing: bool,
) -> None:
    _report_charge(
        await _settle_finished_background_read(response, response_id, user_api_key_dict, read_settles_billing),
        fastapi_response,
    )


async def _settle_finished_background_read(
    response: object,
    response_id: str,
    user_api_key_dict: UserAPIKeyAuth,
    read_settles_billing: bool,
) -> "_BilledCharge | None":
    from litellm.proxy.proxy_server import proxy_logging_obj

    if not isinstance(response, ResponsesAPIResponse) or not is_background_response(response):
        return None
    if response.status not in TERMINAL_RESPONSE_STATUSES:
        return None
    managed_files_hook: Final = _managed_files_hook(proxy_logging_obj)
    track_untracked: Final = (
        partial(
            managed_files_hook.track_untracked_background_response,
            response_id,
            user_api_key_dict=user_api_key_dict,
        )
        if managed_files_hook is not None
        else None
    )
    return await _settle_background_billing(
        (lambda cost_check: cost_check.bill_if_finished(response_id, response, track_untracked))
        if read_settles_billing
        else (lambda cost_check: cost_check.bill_from_deployment(response_id, track_untracked))
    )


class _BilledCharge(Protocol):
    @property
    def cost(self) -> float | None: ...

    @property
    def logging_obj(self) -> "LiteLLMLoggingObj": ...


_UntrackedResponseTracker: TypeAlias = Callable[[ResponsesAPIResponse], Awaitable[bool]]


class _BackgroundCostCheck(Protocol):
    async def is_tracked(self, response_id: str) -> bool: ...

    async def bill_from_deployment(
        self, response_id: str, track_untracked: _UntrackedResponseTracker | None = None
    ) -> _BilledCharge | None: ...

    async def bill_if_finished(
        self,
        response_id: str,
        response: ResponsesAPIResponse,
        track_untracked: _UntrackedResponseTracker | None = None,
    ) -> _BilledCharge | None: ...


def _serving_deployment(response_id: str, llm_router: Router | None) -> Deployment | None:
    model_id: Final = ResponsesAPIRequestUtils.get_model_id_from_response_id(response_id)
    if llm_router is None or model_id is None:
        return None
    return llm_router.registry().deployment(model_id)


def _background_cost_check() -> _BackgroundCostCheck | None:
    from litellm.proxy.proxy_server import llm_router, prisma_client, proxy_logging_obj

    if prisma_client is None or llm_router is None:
        return None
    try:
        from litellm_enterprise.proxy.common_utils.check_responses_cost import CheckResponsesCost
    except ImportError:
        return None

    return CheckResponsesCost(  # pyright: ignore[reportUnknownVariableType]  # litellm_enterprise is absent from the type-check venv
        proxy_logging_obj=proxy_logging_obj, prisma_client=prisma_client, llm_router=llm_router
    )


_BillingSettlement: TypeAlias = Callable[[_BackgroundCostCheck], Awaitable[_BilledCharge | None]]
_BILLING_RETRY_DELAYS_SECONDS: Final = (5.0, 30.0, 120.0)
_billing_retries: Final[set["asyncio.Task[None]"]] = set()  # mutable-ok: the event loop keeps only weak task refs


@dataclass(frozen=True, slots=True)
class _BillingFailed:
    error: Exception


async def _attempt_billing(
    settle: _BillingSettlement, cost_check: _BackgroundCostCheck
) -> _BilledCharge | None | _BillingFailed:
    try:
        return await settle(cost_check)
    except Exception as e:
        return _BillingFailed(e)


async def _retry_background_billing(
    settle: _BillingSettlement, cost_check: _BackgroundCostCheck, retry_delays: Sequence[float]
) -> None:
    for delay in retry_delays:
        await asyncio.sleep(delay)
        outcome = await _attempt_billing(settle, cost_check)
        if not isinstance(outcome, _BillingFailed):
            return
        verbose_proxy_logger.warning("Retrying the bill for a finished background response failed: %s", outcome.error)
    verbose_proxy_logger.error("Gave up billing a finished background response; the cost poll bills it when enabled")


def _schedule_billing_retry(
    settle: _BillingSettlement, cost_check: _BackgroundCostCheck, retry_delays: Sequence[float]
) -> None:
    retry: Final = asyncio.create_task(_retry_background_billing(settle, cost_check, retry_delays))
    _billing_retries.add(retry)
    retry.add_done_callback(_billing_retries.discard)


async def _settle_background_billing(
    settle: _BillingSettlement, retry_delays: Sequence[float] = _BILLING_RETRY_DELAYS_SECONDS
) -> _BilledCharge | None:
    cost_check: Final = _background_cost_check()
    if cost_check is None:
        return None
    outcome: Final = await _attempt_billing(settle, cost_check)
    if not isinstance(outcome, _BillingFailed):
        return outcome
    verbose_proxy_logger.warning(
        "Billing a finished background response failed, retrying in background: %s", outcome.error
    )
    _schedule_billing_retry(settle, cost_check, retry_delays)
    return None


def _report_charge(charge: _BilledCharge | None, fastapi_response: Response) -> None:
    if charge is None or charge.cost is None:
        return
    billed_headers: Final = cost_headers(charge.cost, charge.logging_obj)
    fastapi_response.headers.update({name: value for name, value in billed_headers.items() if value is not None})


def _caller_may_address_response(
    response_id: str, user_api_key_dict: UserAPIKeyAuth, proxy_logging_obj: "ProxyLogging"
) -> bool:
    security_hook: Final = proxy_logging_obj.get_proxy_hook("responses_id_security")
    if not isinstance(security_hook, ResponsesIDSecurity):
        return True
    try:
        security_hook.authorize_response_id(response_id, user_api_key_dict)
    except HTTPException:
        return False
    return True


def _without_managed_background_marker(request_data: Mapping[str, object]) -> Mapping[str, object]:
    metadata: Final = request_data.get("litellm_metadata")
    if not isinstance(metadata, Mapping):
        return dict(request_data)
    return {
        **request_data,
        "litellm_metadata": {
            key: value
            for key, value in _PROXY_SERVER_REQUEST_ADAPTER.validate_python(metadata).items()
            if key != MANAGED_BACKGROUND_RESPONSE_METADATA_KEY
        },
    }


def _with_requested_background_options(
    response: ResponsesAPIResponse, data: Mapping[str, object]
) -> ResponsesAPIResponse:
    """The response as it is stored for billing. The request's `background_options` replace the provider's, and
    its completion window picks the rate the finished response is billed at. Only the scalar values of the options
    the API defines are kept, so a nested value the client sent cannot stop the row from being stored and no other
    key can be stored as the window."""
    background_options: Final = requested_background_options(data)
    if background_options is None:
        return response
    return response.model_copy(
        update={
            "background_options": {
                key: value
                for key, value in background_options.items()
                if key in ("completion_window", "continuation_id")
                and (value is None or isinstance(value, (str, int, float, bool)))
            }
        }
    )


def _streamed_background_data_generator(
    select_data_generator: Callable[..., AsyncIterator[str | bytes]],
    proxy_logging_obj: "ProxyLogging",
    response: object,
    user_api_key_dict: UserAPIKeyAuth,
    request_data: dict[str, object],
    request: Request | None = None,
) -> AsyncIterator[str | bytes]:
    chunks: Final = select_data_generator(
        response=response, user_api_key_dict=user_api_key_dict, request_data=request_data, request=request
    )
    managed_files_hook: Final = _managed_files_hook(proxy_logging_obj)
    if managed_files_hook is None:
        return chunks
    request_tags: Final = _background_response_spend_tags(request_data)

    async def track_untracked(response_id: str, completed: ResponsesAPIResponse) -> bool:
        return await managed_files_hook.track_untracked_background_response(
            response_id,
            _with_requested_background_options(completed, request_data),
            user_api_key_dict=user_api_key_dict,
            request_tags=request_tags,
        )

    async def track_unfinished(unfinished: object) -> bool:
        """Whether the cost poll will bill this job or a read already has. With the poll off nothing but a read
        would, so the job is not left to it."""
        cost_check: Final = _background_cost_check()
        if not isinstance(unfinished, ResponsesAPIResponse) or cost_check is None or not PROXY_BATCH_POLLING_ENABLED:
            return False
        return await track_untracked(unfinished.id, unfinished) or await cost_check.is_tracked(unfinished.id)

    logging_obj: Final = request_data.get("litellm_logging_obj")
    if isinstance(logging_obj, LiteLLMLoggingObj):
        logging_obj.settle_unfinished_background_response = track_unfinished
    return _bill_streamed_background_response(
        response, chunks, partial(_bill_finished_stream, track_untracked=track_untracked)
    )


def _streamed_retrieval_data_generator(
    select_data_generator: Callable[..., AsyncIterator[str | bytes]],
    response_id: str,
    read_settles_billing: bool,
    response: object,
    user_api_key_dict: UserAPIKeyAuth,
    request_data: Mapping[str, object],
    request: Request | None = None,
) -> AsyncIterator[str | bytes]:
    chunks: Final = select_data_generator(
        response=response, user_api_key_dict=user_api_key_dict, request_data=request_data, request=request
    )
    return _bill_streamed_background_response(
        response,
        chunks,
        partial(
            _settle_finished_background_read,
            response_id=response_id,
            user_api_key_dict=user_api_key_dict,
            read_settles_billing=read_settles_billing,
        ),
    )


async def _bill_streamed_background_response(
    stream: object,
    chunks: AsyncIterator[str | bytes],
    bill: Callable[[ResponsesAPIResponse], Awaitable[object]],
) -> AsyncIterator[str | bytes]:
    async for chunk in chunks:
        completed: object = ProxyBaseLLMRequestProcessing.extract_completed_responses_response(stream)
        if not isinstance(completed, ResponsesAPIResponse):
            yield chunk
            continue
        await bill(completed)
        yield chunk
        async for remaining_chunk in chunks:
            yield remaining_chunk
        return
    late_completed: Final = ProxyBaseLLMRequestProcessing.extract_completed_responses_response(stream)
    if isinstance(late_completed, ResponsesAPIResponse):
        await bill(late_completed)


async def _bill_finished_stream(
    response: ResponsesAPIResponse, track_untracked: Callable[[str, ResponsesAPIResponse], Awaitable[bool]]
) -> None:
    if not is_background_response(response):
        return
    await _settle_background_billing(
        lambda cost_check: cost_check.bill_if_finished(response.id, response, partial(track_untracked, response.id))
    )


@router.delete(
    "/v1/responses/{response_id}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
    responses=DELETE_RESPONSE_SCHEMAS,
)
@router.delete(
    "/responses/{response_id}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
    responses=DELETE_RESPONSE_SCHEMAS,
)
@router.delete(
    "/openai/v1/responses/{response_id}",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
    responses=DELETE_RESPONSE_SCHEMAS,
)
async def delete_response(
    response_id: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Delete a response by ID.
    
    Supports both:
    - Polling IDs (litellm_poll_*): Deletes from Redis cache
    - Provider response IDs: Passes through to provider API
    
    Follows the OpenAI Responses API spec: https://platform.openai.com/docs/api-reference/responses/delete
    
    ```bash
    curl -X DELETE http://localhost:4000/v1/responses/resp_abc123 \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        read_request_body,
        redis_usage_cache,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )
    from litellm.proxy.response_polling.polling_handler import ResponsePollingHandler

    # Check if this is a polling ID
    if ResponsePollingHandler.is_polling_id(response_id):
        # Handle polling response deletion
        if not redis_usage_cache:
            raise HTTPException(status_code=500, detail="Redis cache not configured.")

        polling_handler: Final = ResponsePollingHandler(redis_cache=redis_usage_cache)

        # Get state to verify access
        state: Final = await polling_handler.get_state(response_id)

        if not state:
            raise HTTPException(status_code=404, detail=f"Polling response {response_id} not found")

        # Delete from cache
        success: Final = await polling_handler.delete_polling(response_id)

        if success:
            return DeleteResponseResult(id=response_id, object="response", deleted=True)
        else:
            raise HTTPException(status_code=500, detail="Failed to delete polling response")

    # Normal provider response flow
    data: Final = await read_request_body(request=request)
    data["response_id"] = response_id
    charge: Final = (
        await _settle_background_billing(lambda cost_check: cost_check.bill_from_deployment(response_id))
        if _caller_may_address_response(response_id, user_api_key_dict, proxy_logging_obj)
        else None
    )
    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        deleted: Final = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="adelete_responses",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    _report_charge(charge, fastapi_response)
    return deleted


@router.get(
    "/v1/responses/{response_id}/input_items",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
    responses=RESPONSE_ITEM_LIST_SCHEMAS,
    openapi_extra=_INPUT_ITEMS_QUERY_OPENAPI,
)
@router.get(
    "/responses/{response_id}/input_items",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
    responses=RESPONSE_ITEM_LIST_SCHEMAS,
    openapi_extra=_INPUT_ITEMS_QUERY_OPENAPI,
)
@router.get(
    "/openai/v1/responses/{response_id}/input_items",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
    responses=RESPONSE_ITEM_LIST_SCHEMAS,
    openapi_extra=_INPUT_ITEMS_QUERY_OPENAPI,
)
async def get_response_input_items(
    response_id: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """List input items for a response."""
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        read_request_body,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    body: Final[dict[str, object]] = await read_request_body(request=request)
    body_extra_query: Final = body.get("extra_query")
    input_items_extra_query: Final = (
        None
        if isinstance(body_extra_query, str | list | int | float)
        else _extra_query_with_query_params(body_extra_query, request, _INPUT_ITEMS_QUERY_PARAMS)
    )
    data: Final = {
        **body,
        "response_id": response_id,
        **({} if input_items_extra_query is None else {"extra_query": input_items_extra_query}),
    }
    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="alist_input_items",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


@router.post(
    "/v1/responses/compact",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
)
@router.post(
    "/responses/compact",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
)
@router.post(
    "/openai/v1/responses/compact",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
)
async def compact_response(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Compact a response by running a compaction pass over a conversation.
    
    Returns encrypted, opaque items that can be used to reduce context size.
    
    Follows the OpenAI Responses API spec: https://platform.openai.com/docs/api-reference/responses/compact
    
    ```bash
    curl -X POST http://localhost:4000/v1/responses/compact \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
    -d '{
        "model": "gpt-4o",
        "input": [{"role": "user", "content": "Hello"}]
    }'
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        read_request_body,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data: Final = await read_request_body(request=request)
    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="acompact_responses",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


class _ResponsesApiErrorDetail(TypedDict):
    message: ReadOnly[str]
    type: ReadOnly[str]
    param: ReadOnly[str | None]
    code: ReadOnly[str | None]


class _ResponsesApiErrorBody(TypedDict):
    error: ReadOnly[_ResponsesApiErrorDetail]


class _ResponsesInputTokensResult(TokenCountSourceFields):
    object: ReadOnly[str]
    input_tokens: ReadOnly[int]


class _TokenCountPayload(TypedDict):
    model: ReadOnly[str]
    messages: ReadOnly[tuple[Mapping[str, object], ...]]
    tools: ReadOnly[object]
    tool_choice: ReadOnly[object]
    response_format: ReadOnly[object]


class _TokenCounter(Protocol):
    def __call__(
        self,
        *,
        request: TokenCountRequest,
        call_endpoint: bool,
        responses_request: Mapping[str, object] | None,
        litellm_call_id: str | None,
        caller: UserAPIKeyAuth | None,
        request_routing: Mapping[str, object],
    ) -> Awaitable[TokenCountResponse]: ...


def _proxy_token_counter() -> _TokenCounter:
    from litellm.proxy.proxy_server import count_request_tokens

    return count_request_tokens


_token_counter_dep: Final = Depends(_proxy_token_counter)


def _proxy_llm_router() -> Router | None:
    from litellm.proxy.proxy_server import llm_router

    return llm_router


_llm_router_dep: Final = Depends(_proxy_llm_router)


def _proxy_response_id_security() -> ResponsesIDSecurity | None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    security_hook: Final = proxy_logging_obj.get_proxy_hook("responses_id_security")
    return security_hook if isinstance(security_hook, ResponsesIDSecurity) else None


_response_id_security_dep: Final = Depends(_proxy_response_id_security)


@runtime_checkable
class _ManagedFileAccess(Protocol):
    async def async_pre_call_hook(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        cache: DualCache,
        data: dict[str, object],
        call_type: Literal["aresponses"],
    ) -> object: ...


def _proxy_managed_files_hook() -> _ManagedFileAccess | None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    managed_files: Final = proxy_logging_obj.get_proxy_hook("managed_files")
    return managed_files if isinstance(managed_files, _ManagedFileAccess) else None


_managed_files_hook_dep: Final = Depends(_proxy_managed_files_hook)


def _proxy_general_settings() -> Mapping[str, object]:
    from litellm.proxy.proxy_server import general_settings_view

    return general_settings_view()


async def _with_managed_file_id_mapping(
    data: Mapping[str, object], managed_files: _ManagedFileAccess | None, user_api_key_dict: UserAPIKeyAuth
) -> Mapping[str, object]:
    caller_fields: Final = {name: value for name, value in data.items() if name != MODEL_FILE_ID_MAPPING_FIELD}
    if managed_files is None:
        return caller_fields
    from litellm.proxy.proxy_server import hook_cache

    hooked: Final = dict(caller_fields)
    try:
        await managed_files.async_pre_call_hook(
            user_api_key_dict=user_api_key_dict, cache=hook_cache, data=hooked, call_type="aresponses"
        )
    except HTTPException as e:
        raise ProxyException(message=str(e.detail), type="permission_error", param=None, code=e.status_code) from e
    mapping: Final = hooked.get(MODEL_FILE_ID_MAPPING_FIELD)
    return caller_fields if mapping is None else {**caller_fields, MODEL_FILE_ID_MAPPING_FIELD: mapping}


def _with_authorized_previous_response(
    data: Mapping[str, object], security: ResponsesIDSecurity | None, user_api_key_dict: UserAPIKeyAuth
) -> Mapping[str, object]:
    previous_response_id: Final = data.get("previous_response_id")
    if security is None or not isinstance(previous_response_id, str) or not previous_response_id:
        return data
    try:
        authorized_id: Final = security.authorize_response_id(previous_response_id, user_api_key_dict)
    except HTTPException as e:
        raise ProxyException(message=str(e.detail), type="permission_error", param=None, code=e.status_code) from e
    return {**data, "previous_response_id": authorized_id, ADDRESSED_RESPONSE_ID_FIELD: previous_response_id}


def _responses_invalid_request_response(
    message: str, param: str | None, code: str | None, body_call_id: str | None
) -> JSONResponse:
    body: Final[_ResponsesApiErrorBody] = {
        "error": {
            "message": message,
            "type": "invalid_request_error",
            "param": param,
            "code": code,
        }
    }
    return JSONResponse(status_code=400, content={"error": with_call_id({**body["error"]}, body_call_id)})


class _ProviderErrorMessage(TypedDict):
    message: ReadOnly[str]


class _NestedProviderError(TypedDict):
    error: ReadOnly[_ProviderErrorMessage]


@with_config(ConfigDict(extra="ignore"))
class _ProviderOpenAIErrorDetail(TypedDict):
    message: ReadOnly[str]
    type: ReadOnly[str]
    param: NotRequired[ReadOnly[str | None]]
    code: NotRequired[ReadOnly[str | None]]


@with_config(ConfigDict(extra="forbid"))
class _ProviderOpenAIError(TypedDict):
    error: ReadOnly[_ProviderOpenAIErrorDetail]


_PROVIDER_COUNT_ERROR_TYPE: Final = "token_counting_error"
_PROVIDER_OPENAI_ERROR: Final = TypeAdapter(_ProviderOpenAIError)
_NESTED_PROVIDER_ERROR: Final = TypeAdapter(_NestedProviderError)


def _provider_error_json(raw_message: str) -> str:
    start: Final = raw_message.find("{")
    return raw_message if start == -1 else raw_message[start:]


def _provider_error_message(raw_message: str) -> str:
    error_json: Final = _provider_error_json(raw_message)
    try:
        return _NESTED_PROVIDER_ERROR.validate_json(error_json)["error"]["message"]
    except ValidationError:
        flat_message: Final = AnthropicExceptionMapping.extract_error_message(error_json)
        return raw_message if flat_message == error_json else flat_message


def _provider_count_error_body(raw_message: str, status_code: int) -> _ResponsesApiErrorBody:
    try:
        provider_error: Final = _PROVIDER_OPENAI_ERROR.validate_json(_provider_error_json(raw_message))["error"]
    except ValidationError:
        return {
            "error": {
                "message": _provider_error_message(raw_message),
                "type": openai_error_type_for_status(status_code),
                "param": None,
                "code": None,
            }
        }
    return {
        "error": {
            "message": provider_error["message"],
            "type": provider_error["type"],
            "param": provider_error.get("param"),
            "code": provider_error.get("code"),
        }
    }


def _provider_count_error_response(
    exc: ProxyException, request: Request, general_settings: Mapping[str, object]
) -> JSONResponse:
    from litellm.proxy.proxy_server import (
        _close_dangling_otel_server_span,  # pyright: ignore[reportPrivateUsage]  # proxy_server keeps the span-close helper private; a route that answers an error itself must stamp the OTel server span like the global ProxyException handler does
    )

    status_code: Final = error_status_code(exc, 500)
    _close_dangling_otel_server_span(request, status_code, exc=exc)
    body: Final = _provider_count_error_body(exc.message, status_code)
    call_id: Final = error_body_call_id(general_settings, exc.headers.get(LITELLM_CALL_ID_HEADER))
    return JSONResponse(
        status_code=status_code,
        content={"error": with_call_id({**body["error"]}, call_id)},
        headers=exc.headers,
    )


def _missing_responses_param_response(param: str, body_call_id: str | None) -> JSONResponse:
    return _responses_invalid_request_response(
        message=f"Missing required parameter: '{param}'.",
        param=param,
        code="missing_required_parameter",
        body_call_id=body_call_id,
    )


def _responses_text_format_as_response_format(request_params: Mapping[str, object]) -> object:
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    return LiteLLMCompletionResponsesConfig.transform_text_format_to_response_format(request_params.get("text"))


def _responses_input_as_token_count_messages(
    input_value: str | ResponseInputParam,
    request_params: Mapping[str, object],
) -> tuple[Mapping[str, object], ...]:
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    transformed: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
        input=input_value,
        responses_api_request={
            "instructions": request_params.get("instructions"),
            "tools": request_params.get("tools"),
        },
        only_since_compaction=True,
    )
    return tuple(
        message if isinstance(message, dict) else message.model_dump(exclude_none=True) for message in transformed
    )


@router.post(
    "/v1/responses/input_tokens",
    dependencies=(_user_api_key_auth_dep,),
    tags=_RESPONSES_TAGS,
)
@router.post(
    "/responses/input_tokens",
    dependencies=(_user_api_key_auth_dep,),
    tags=_RESPONSES_TAGS,
)
@router.post(
    "/openai/v1/responses/input_tokens",
    dependencies=(_user_api_key_auth_dep,),
    tags=_RESPONSES_TAGS,
)
async def responses_input_tokens(
    request: Request,
    fastapi_response: Response,
    general_settings: Annotated[Mapping[str, object], Depends(_proxy_general_settings)],
    token_counter: _TokenCounter = _token_counter_dep,
    llm_router: Router | None = _llm_router_dep,
    user_api_key_dict: UserAPIKeyAuth = _user_api_key_auth_dep,
    response_id_security: ResponsesIDSecurity | None = _response_id_security_dep,
    managed_files: _ManagedFileAccess | None = _managed_files_hook_dep,
):
    """
    Count the input tokens of a Responses API request without calling the model.

    Follows the OpenAI Responses API spec: https://platform.openai.com/docs/api-reference/responses/input-tokens

    ```bash
    curl -X POST http://localhost:4000/v1/responses/input_tokens \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
    -d '{
        "model": "gpt-4o",
        "input": "Hello, how are you?"
    }'
    ```

    Returns: `{"object": "response.input_tokens", "input_tokens": <count>}`
    """
    litellm_call_id: Final = resolve_litellm_call_id(request.headers.get(LITELLM_CALL_ID_HEADER))
    return await answered_with_litellm_call_id(
        _responses_input_tokens(
            request,
            token_counter,
            llm_router,
            user_api_key_dict,
            response_id_security,
            managed_files,
            litellm_call_id,
            general_settings,
        ),
        litellm_call_id,
        request,
        fastapi_response,
    )


async def _responses_input_tokens(
    request: Request,
    token_counter: _TokenCounter,
    llm_router: Router | None,
    user_api_key_dict: UserAPIKeyAuth,
    response_id_security: ResponsesIDSecurity | None,
    managed_files: _ManagedFileAccess | None,
    litellm_call_id: str,
    general_settings: Mapping[str, object],
) -> JSONResponse | _ResponsesInputTokensResult:
    body_call_id: Final = error_body_call_id(general_settings, litellm_call_id)
    request_data: Final[Mapping[str, JsonValue]] = await read_request_body(request=request)
    data: Final = {**request_data}
    apply_best_effort_alias(data)
    model_name: Final = data.get("model")
    input_value: Final = data.get("input")
    if not isinstance(model_name, str) or not model_name:
        return rejected_token_count(_missing_responses_param_response("model", body_call_id), litellm_call_id, None)
    if input_value is None:
        return rejected_token_count(
            _missing_responses_param_response("input", body_call_id), litellm_call_id, model_name
        )
    if isinstance(input_value, (str, list)) and not input_value:
        return rejected_token_count(
            _responses_invalid_request_response(
                message="""One of "input" or "previous_response_id" or 'prompt' or 'conversation' must be provided.""",
                param=None,
                code="missing_required_parameter",
                body_call_id=body_call_id,
            ),
            litellm_call_id,
            model_name,
        )

    from litellm.proxy.proxy_server import proxy_config

    auto_drop_params: Final = should_auto_drop_params_for_agentic_cli(
        request.headers.get("user-agent", ""), "drop_params" in data, proxy_config
    )
    counted_fields: Final = {
        **{
            name: data[name]
            for name in ("model", "drop_params", "additional_drop_params", *TOOL_FIELDS)
            if name in data
        },
        **({"drop_params": True} if auto_drop_params else {}),
    }
    token_fields: Final = resolve_counted_tool_fields(counted_fields, llm_router, user_api_key_dict.team_id)
    if isinstance(token_fields, ProxyException):
        return rejected_token_count(
            _responses_invalid_request_response(
                message=token_fields.message, param=token_fields.param, code=None, body_call_id=body_call_id
            ),
            litellm_call_id,
            model_name,
        )

    request_fields: Final = _PROXY_SERVER_REQUEST_ADAPTER.validate_python(data)
    try:
        payload: Final[_TokenCountPayload] = {
            "model": model_name,
            "messages": _responses_input_as_token_count_messages(input_value=input_value, request_params=data),
            "tools": token_fields.get("tools"),
            "tool_choice": token_fields.get("tool_choice"),
            "response_format": _responses_text_format_as_response_format(request_fields),
        }
        token_request: Final = TokenCountRequest.model_validate(payload)
    except ValidationError as e:
        return rejected_token_count(
            _responses_invalid_request_response(
                message=first_validation_error(e),
                param=str(e.errors(include_url=False)[0]["loc"][0]),
                code=None,
                body_call_id=body_call_id,
            ),
            litellm_call_id,
            model_name,
        )
    except litellm.BadRequestError as e:
        return rejected_token_count(
            _responses_invalid_request_response(
                message=str(e.message), param=e.param, code=None, body_call_id=body_call_id
            ),
            litellm_call_id,
            model_name,
        )
    except Exception as e:
        return rejected_token_count(
            _responses_invalid_request_response(
                message=f"Invalid request for token counting: {e}", param=None, code=None, body_call_id=body_call_id
            ),
            litellm_call_id,
            model_name,
        )

    left_out_fields: Final = counted_fields.keys() | client_pricing_fields_stripped_for(user_api_key_dict)
    try:
        responses_request: Final = await _with_managed_file_id_mapping(
            _with_authorized_previous_response(
                {
                    **{name: value for name, value in request_fields.items() if name not in left_out_fields},
                    **token_fields,
                },
                response_id_security,
                user_api_key_dict,
            ),
            managed_files,
            user_api_key_dict,
        )
    except Exception as e:
        rejected_token_count(e, litellm_call_id, model_name)
        raise
    try:
        token_response: Final = await token_counter(
            request=token_request,
            call_endpoint=True,
            responses_request=responses_request,
            litellm_call_id=litellm_call_id,
            caller=user_api_key_dict,
            request_routing=request_routing_metadata(request, request_fields, user_api_key_dict),
        )
    except ProxyException as e:
        if e.type != _PROVIDER_COUNT_ERROR_TYPE:
            raise
        return _provider_count_error_response(with_litellm_call_id(e, litellm_call_id), request, general_settings)
    result: Final[_ResponsesInputTokensResult] = {
        "object": "response.input_tokens",
        "input_tokens": token_response.total_tokens,
        **count_source_fields(token_response),
    }
    return result


@router.post(
    "/v1/responses/{response_id}/cancel",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
)
@router.post(
    "/responses/{response_id}/cancel",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
)
@router.post(
    "/openai/v1/responses/{response_id}/cancel",
    dependencies=[Depends(user_api_key_auth)],
    tags=["responses"],
)
async def cancel_response(
    response_id: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Cancel a response by ID.
    
    Supports both:
    - Polling IDs (litellm_poll_*): Cancels background response and updates status in Redis
    - Provider response IDs: Passes through to provider API
    
    Follows the OpenAI Responses API spec: https://platform.openai.com/docs/api-reference/responses/cancel
    
    ```bash
    # Cancel polling response
    curl -X POST http://localhost:4000/v1/responses/litellm_poll_abc123/cancel \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    
    # Cancel provider response
    curl -X POST http://localhost:4000/v1/responses/resp_abc123/cancel \
    -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        polling_cache_ttl,
        proxy_config,
        proxy_logging_obj,
        read_request_body,
        redis_usage_cache,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )
    from litellm.proxy.response_polling.polling_handler import ResponsePollingHandler

    # Check if this is a polling ID
    if ResponsePollingHandler.is_polling_id(response_id):
        # Handle polling response cancellation
        if not redis_usage_cache:
            raise HTTPException(status_code=500, detail="Redis cache not configured.")

        polling_handler: Final = ResponsePollingHandler(redis_cache=redis_usage_cache, ttl=polling_cache_ttl)

        # Get current state to verify it exists
        state: Final = await polling_handler.get_state(response_id)

        if not state:
            raise HTTPException(status_code=404, detail=f"Polling response {response_id} not found")

        # Cancel the polling response (sets status to "cancelled")
        success: Final = await polling_handler.cancel_polling(response_id)

        if success:
            # Fetch the updated state with cancelled status
            updated_state: Final = await polling_handler.get_state(response_id)

            # Return the whole state directly (now with status="cancelled")
            return updated_state
        else:
            raise HTTPException(status_code=500, detail="Failed to cancel polling response")

    # Normal provider response flow
    data: Final = await read_request_body(request=request)
    read_settles_billing: Final = not carries_client_side_overrides(
        data, serving_deployment=_serving_deployment(response_id, llm_router)
    )
    data["response_id"] = response_id
    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        response: Final[object] = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="acancel_responses",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    await _bill_finished_background_response(
        response=response,
        response_id=response_id,
        user_api_key_dict=user_api_key_dict,
        fastapi_response=fastapi_response,
        read_settles_billing=read_settles_billing,
    )
    return response


def _resolve_responses_ws_session_limit_seconds() -> float:
    from litellm.proxy.proxy_server import general_settings

    field: Final = "responses_websocket_session_limit_seconds"
    raw: Final = _RESPONSES_WS_CONFIG_VALUE_ADAPTER.validate_python(general_settings.get(field))
    try:
        return ConfigGeneralSettings.model_validate(
            {} if raw is None else {field: raw}
        ).responses_websocket_session_limit_seconds
    except ValidationError as e:
        default: Final = DEFAULT_RESPONSES_WEBSOCKET_SESSION_LIMIT_SECONDS
        verbose_proxy_logger.warning("invalid general_settings.%s=%r (%s); using default %ss", field, raw, e, default)
        return default


_RESPONSES_WS_FIRST_FRAME_TYPES: Final = frozenset(
    {
        "response.create",
        "content_part_buffer.create",
        "content_part_buffer.append",
        "content_part_buffer.delete",
    }
)


async def _read_ws_model_from_first_frame(
    websocket: WebSocket,
    query_model: str | None = None,
) -> tuple[str, str] | None:
    """Read the first WS frame and return (model, raw_message), or None on error.

    Sends an appropriate error frame and closes the socket before returning None.
    The session-duration deadline is enforced by the caller, not here.
    """
    try:
        first_message: Final = await websocket.receive_text()
    except WebSocketDisconnect:
        return None
    except Exception:
        verbose_proxy_logger.exception("Responses WebSocket error reading first message")
        await websocket.close(code=1011, reason="Internal server error")
        return None

    try:
        first_event: Final = as_str_mapping(_DECODED_JSON.validate_python(json.loads(first_message)))
    except json.JSONDecodeError:
        await websocket.send_text(
            responses_ws_error_frame(400, "invalid_request_error", "First message is not valid JSON.")
        )
        await websocket.close(code=1008, reason="Invalid JSON in first message")
        return None

    first_type: Final = first_event.get("type") if first_event is not None else None
    if not isinstance(first_type, str) or first_type not in _RESPONSES_WS_FIRST_FRAME_TYPES:
        await websocket.send_text(
            responses_ws_error_frame(
                400,
                "invalid_request_error",
                "First message must be a response.create or content_part_buffer JSON object.",
            )
        )
        await websocket.close(code=1008, reason="Invalid first message")
        return None

    model: Final = query_model or _extract_model_from_first_ws_event(first_event)
    if not model:
        await websocket.send_text(
            responses_ws_error_frame(
                400,
                "invalid_request_error",
                "No model provided. Supply ?model=<model> in the URL or include 'model' in the first response.create event.",
            )
        )
        await websocket.close(code=1008, reason="No model provided")
        return None

    return model, first_message


def _extract_model_from_first_ws_event(first_event: object) -> str | None:
    """Extract model from a response.create WS event, handling flat and nested formats.

    Flat:   {"type": "response.create", "model": "gpt-4o", ...}
    Nested: {"type": "response.create", "response": {"model": "gpt-4o", ...}}
    """
    if not isinstance(first_event, dict):
        return None
    nested: Final = first_event.get("response")
    return (nested.get("model") if isinstance(nested, dict) else None) or first_event.get("model")


def _is_response_create(first_message: str) -> bool:
    first_event: Final = as_str_mapping(_DECODED_JSON.validate_python(json.loads(first_message)))
    return first_event is not None and first_event.get("type") == "response.create"


async def _release_admission_budget_hold(user_api_key_dict: UserAPIKeyAuth) -> None:
    """A socket that opens with a buffer event starts no turn, so nothing would settle the budget its admission
    reserved until it closes. Every turn it runs later charges its cost directly, like the turns after the first."""
    from litellm.proxy.spend_tracking.budget_reservation import release_or_invalidate_budget_reservation

    await release_or_invalidate_budget_reservation(user_api_key_dict.budget_reservation)
    user_api_key_dict.budget_reservation = None  # rebind-ok: the released hold must not reach the turn's metadata


def _none_unless(*kinds: type[object]) -> BeforeValidator:
    def keep(value: object) -> object:
        return value if isinstance(value, kinds) else None

    return BeforeValidator(keep)


class _ResponseCreateRoutingHints(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    input: Annotated[str | Sequence[object] | None, _none_unless(Sequence)] = None
    previous_response_id: Annotated[str | None, _none_unless(str)] = None
    response: Annotated["_ResponseCreateRoutingHints | None", _none_unless(Mapping)] = None


def _routing_hints_from_first_ws_frame(first_message: str) -> Mapping[str, object]:
    try:
        frame: Final = _ResponseCreateRoutingHints.model_validate_json(first_message)
    except ValidationError:
        return EMPTY_MAPPING
    nested: Final = frame.response or frame
    hints: Final = {
        "generate": False if is_warmup_response_create(first_message) else None,
        "input": frame.input if nested.input is None else nested.input,
        "previous_response_id": (
            frame.previous_response_id if nested.previous_response_id is None else nested.previous_response_id
        ),
    }
    return MappingProxyType({key: value for key, value in hints.items() if value is not None})


def _responses_ws_failure_frame(failure: Exception) -> str:
    if isinstance(failure, EndpointNotSupportedByModelError):
        return responses_ws_error_frame(400, "invalid_request_error", failure.message.split("\n\n", 1)[0])
    proxy_exception: Final = handle_exception_on_proxy(failure)
    status: Final = int(proxy_exception.code) if str(proxy_exception.code).isdigit() else 500
    return responses_ws_error_frame(status, responses_ws_error_type(status), proxy_exception.message)


def _ws_pre_call_request(
    websocket: WebSocket, model: str, turn: Mapping[str, object] = MappingProxyType({})
) -> Request:
    scope: Final[dict[str, object]] = {
        "type": "http",
        "method": "POST",
        "path": "/v1/responses",
        "headers": list(websocket.scope.get("headers") or []),
        "client": websocket.scope.get("client"),
    }
    request: Final = Request(scope=scope)
    request._url = websocket.url  # pyright: ignore[reportPrivateUsage]  # Starlette WebSocket URL storage
    body: Final = json.dumps({**turn, "model": model}).encode()

    async def return_body() -> bytes:
        return body

    request.body = return_body
    return request


async def _enforce_responses_ws_first_frame_model_auth(
    request: Request,
    model: str,
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: "Router | None",
    *,
    sub_call: bool = False,
    turn: Mapping[str, object] = MappingProxyType({}),
) -> None:
    from litellm.proxy.auth.user_api_key_auth import (
        enforce_key_and_fallback_model_access,
        run_centralized_common_checks,
    )
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_model_list,
        master_key,
        user_custom_auth,
    )

    request_data: Final[dict[str, object]] = {**turn, "model": model}
    route: Final = request.scope.get("path") or "/v1/responses"
    if master_key is None and not (
        general_settings.get("enable_jwt_auth", False)
        or general_settings.get("enable_oauth2_auth", False)
        or general_settings.get("enable_oauth2_proxy_auth", False)
    ):
        return
    if user_custom_auth is not None and not general_settings.get("custom_auth_run_common_checks", False):
        return
    await enforce_key_and_fallback_model_access(
        valid_token=user_api_key_dict,
        request_data=request_data,
        route=route,
        request=request,
        llm_model_list=llm_model_list,
        llm_router=llm_router,
    )
    await run_centralized_common_checks(
        user_api_key_auth_obj=user_api_key_dict,
        request=request,
        request_data=request_data,
        route=route,
        sub_call=sub_call,
    )


_WS_FRAME: Final = TypeAdapter(dict[str, object])
_MODEL_FILE_ID_MAPPING: Final = TypeAdapter(dict[str, dict[str, str]])
_GUARDRAIL_INFORMATION: Final = TypeAdapter(list[dict[str, object]])
_PII_TOKENS: Final = TypeAdapter(dict[str, str])
_GUARDRAIL_INFORMATION_KEY: Final = "standard_logging_guardrail_information"
_GUARDED_FRAME_FIELDS: Final = ("input", "instructions", "tools", "tool_choice", "extra_body")
_CLIENT_METADATA_KEYS: Final = ("metadata", "litellm_metadata")
_CLIENT_GUARDRAIL_SELECTORS: Final = ("guardrails", "guardrail_config", "policies")
_METADATA_GUARDRAIL_SELECTORS: Final = ("guardrails", "guardrail_config")
_PROXY_ONLY_FRAME_FIELDS: Final = (*_CLIENT_GUARDRAIL_SELECTORS, "include_guardrail_response")
_UNFORWARDED_FRAME_FIELDS: Final = (*_GUARDED_FRAME_FIELDS, *_PROXY_ONLY_FRAME_FIELDS, "litellm_metadata")
_UNTRUSTED_TURN_FIELDS: Final = frozenset(
    (*_UNTRUSTED_ROOT_CONTROL_FIELDS, "standard_callback_dynamic_params", "litellm_params")
)
_SOCKET_ATTRIBUTION_METADATA_FIELDS: Final = (
    *AGENT_ATTRIBUTION_METADATA_KEYS,
    "session_id",
    SESSION_ID_GENERATED_METADATA_KEY,
    SESSION_ID_OMITTED_METADATA_KEY,
    CALLER_SESSION_ID_METADATA_KEY,
)
_SOCKET_OWNED_METADATA_FIELDS: Final = frozenset(("tags", "model_group", *_SOCKET_ATTRIBUTION_METADATA_FIELDS))
_TURN_ROW_FIELDS: Final = ("model", "litellm_call_id")
_OBJECTS: Final = TypeAdapter(list[object])
_TURN_COPIED_CONTAINERS: Final = (list, dict)


class _GuardrailWalk(Protocol):
    async def pre_call_hook(
        self,
        *,
        user_api_key_dict: UserAPIKeyAuth,
        data: dict[str, object],  # mutable-ok: ProxyLogging.pre_call_hook hands the guardrails a dict they edit
        call_type: Literal["aresponses"],
        guardrails_only: bool,
    ) -> dict[str, object]: ...  # mutable-ok: ProxyLogging.pre_call_hook returns the guardrails' own dict

    async def during_call_hook(
        self,
        *,
        data: dict[str, object],  # mutable-ok: ProxyLogging.during_call_hook hands the guardrails a dict they edit
        user_api_key_dict: UserAPIKeyAuth | None,
        call_type: Literal["aresponses"],
        guardrails_only: bool,
    ) -> object: ...


async def _key_team_object(user_api_key_dict: UserAPIKeyAuth) -> LiteLLM_TeamTable | None:
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    team_id: Final = user_api_key_dict.team_id
    if team_id is None or team_id == UI_TEAM_ID:
        return None
    team_from_key: Final = LiteLLM_TeamTable(team_id=team_id, metadata=user_api_key_dict.team_metadata)
    if prisma_client is None:
        return team_from_key
    try:
        return await get_team_object(
            team_id=team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=user_api_key_dict.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
        )
    except HTTPException:
        return team_from_key


async def _refuse_s3_media_this_proxy_bars(data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth) -> None:
    from litellm.proxy.proxy_server import general_settings, proxy_logging_obj

    await refuse_s3_media_the_key_may_not_read(
        data,
        user_api_key_dict,
        _WS_FRAME.validate_python(general_settings),
        proxy_logging_obj.get_proxy_hook("managed_files"),
    )


async def _refuse_vector_stores_the_key_may_not_use(
    data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth
) -> None:
    from litellm.proxy.proxy_server import proxy_logging_obj

    await refuse_response_vector_stores_the_key_may_not_use(
        data, user_api_key_dict, proxy_logging_obj.get_proxy_hook("managed_files")
    )


async def _managed_file_ids_the_key_may_read(
    data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth, managed_files: _ManagedFileAccess | None
) -> Mapping[str, Mapping[str, str]]:
    mapped: Final = await _with_managed_file_id_mapping(data, managed_files, user_api_key_dict)
    return _MODEL_FILE_ID_MAPPING.validate_python(mapped.get(MODEL_FILE_ID_MAPPING_FIELD) or {})


_TurnEndUserAuth: TypeAlias = Callable[
    [UserAPIKeyAuth, str, tuple[str, ...], Mapping[str, object] | None], Awaitable[UserAPIKeyAuth]
]
_NO_TURN_END_USER: Final[Mapping[str, object]] = MappingProxyType({})


def _responses_ws_frame_guard(
    admitted: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    proxy_logging_obj: _GuardrailWalk,
    record_refused_turn: Callable[[tuple[Mapping[str, object], ...], Exception], None],
    *,
    team_object: Callable[[UserAPIKeyAuth], Awaitable[LiteLLM_TeamTable | None]] = _key_team_object,
    refuse_s3_media: Callable[[Mapping[str, object], UserAPIKeyAuth], Awaitable[None]] = (
        _refuse_s3_media_this_proxy_bars
    ),
    refuse_vector_stores: Callable[[Mapping[str, object], UserAPIKeyAuth], Awaitable[None]] = (
        _refuse_vector_stores_the_key_may_not_use
    ),
    managed_files: Callable[[], _ManagedFileAccess | None] = _proxy_managed_files_hook,
    turn_end_user_auth: _TurnEndUserAuth | None = None,
    frames_name_end_user: bool = True,
    opened_model: str | None = None,
) -> ResponsesWsFrameGuard:
    """Socket admission skips guardrails (the first frame's ``input`` is not part of the admitted request), so every
    ``response.create`` frame gets the pre_call and during_call guardrail walks the HTTP ``/v1/responses`` path runs on
    its body. during_call runs before the frame is forwarded, since a forwarded frame cannot be recalled, and like HTTP,
    which sends the model call beside during_call, the frame carries the pre_call output and not during_call rewrites.
    A frame that names its own end user on a socket opened without one is admitted and billed as that end user, the
    way HTTP reads ``user`` from each body, and every turn on a socket opened with an end user gets that end user's
    checks, as each HTTP request does."""
    metadata_key: Final = get_metadata_variable_name_from_kwargs(admitted)
    admitted_bucket: Final = admitted.get(metadata_key)
    bucket: Final = {
        key: value
        for key, value in (
            _WS_FRAME.validate_python(admitted_bucket) if isinstance(admitted_bucket, dict) else {}
        ).items()
        if key != _GUARDRAIL_INFORMATION_KEY
    }
    model: Final = admitted.get("model")

    # a blocked or refused turn is billed as its own failed request; the socket settles the admission reservation
    rejected_frame_auth: Final = user_api_key_dict.model_copy(update={"budget_reservation": None})

    failure_row: Final = partial(_turn_failure_row, metadata_key, admitted)

    async def bill_refusal(
        turn_auth: UserAPIKeyAuth,
        turn: Mapping[str, object],
        guardrail_information: tuple[Mapping[str, object], ...],
        started_at: datetime,
        refusal: Exception,
    ) -> None:
        record_refused_turn(guardrail_information, refusal)
        await asyncio.shield(
            spawn_logging_task(
                asyncio.get_running_loop(),
                _bill_rejected_frame(
                    turn_auth,
                    refusal,
                    {**failure_row(turn, started_at), "proxy_server_request": _turn_stored_request(metadata_key, turn)},
                ),
                task_name="Responses WebSocket refused turn row",
            )
        )

    async def rejection(
        exception: Exception,
        data: dict[str, object],  # mutable-ok: billed
        turn_auth: UserAPIKeyAuth,
    ) -> ResponsesWsFrameRejection:
        await _bill_rejected_frame(turn_auth, exception, data)
        proxy_exception: Final = proxy_exception_from_route_error(exception)
        # a passthrough block is a 200 on HTTP, and an error frame must never invite a retry of the blocked turn
        status_code: Final = (
            400 if isinstance(exception, ModifyResponseException) else error_status_code(proxy_exception, 500)
        )
        return ResponsesWsFrameRejection(proxy_exception.message, proxy_exception.provider_specific_fields, status_code)

    async def guard(frame: str) -> GuardedResponsesWsFrame:
        started_at: Final = datetime.now()  # noqa: DTZ005  # the request pipeline logs naive local start times
        frame_obj: Final = _WS_FRAME.validate_json(frame)
        nested: Final = frame_obj.get("response")
        body: Final = _WS_FRAME.validate_python(nested) if isinstance(nested, dict) else frame_obj
        selection_sources: Final = (frame_obj, body) if isinstance(nested, dict) else (body,)
        litellm_call_id: Final = str(uuid.uuid4())

        def turn_request(
            turn_bucket: Mapping[str, object],
        ) -> dict[str, object]:  # mutable-ok: the guardrail walk edits the turn's request dict
            return guardrail_request_data_with_streaming(
                {
                    **{
                        key: _without_untrusted_metadata(key, value)
                        for key, value in body.items()
                        if key != "type" and key not in _PROXY_ONLY_FRAME_FIELDS
                    },
                    "model": model,
                    "litellm_call_id": litellm_call_id,
                    metadata_key: {**turn_bucket},
                },
                is_streaming=True,
            )

        frame_end_user: Final = _frame_end_user_id(selection_sources) if frames_name_end_user else None
        turn_end_user: Final = frame_end_user or user_api_key_dict.end_user_id
        checked_models: Final = tuple(
            dict.fromkeys(
                name
                for name in (opened_model or model, *map(_frame_model_name, reversed(selection_sources)))
                if isinstance(name, str)
            )
        )
        try:
            turn_auth: Final = (
                rejected_frame_auth
                if turn_end_user_auth is None or turn_end_user is None
                else await turn_end_user_auth(
                    rejected_frame_auth, turn_end_user, checked_models, user_api_key_dict.budget_reservation
                )
            )
        except Exception as e:
            refused_as: Final = rejected_frame_auth.model_copy(update={"end_user_id": turn_end_user})
            raise await rejection(
                e, failure_row(turn_request({**bucket, **_turn_end_user_fields(refused_as)}), started_at), refused_as
            ) from e
        turn_metadata: Final = (
            _NO_TURN_END_USER if turn_auth is rejected_frame_auth else _turn_end_user_fields(turn_auth)
        )
        turn_bucket: Final = {**bucket, **turn_metadata}
        turn_data: Final = turn_request(turn_bucket)
        guardrail_auth: Final = user_api_key_dict if turn_auth is rejected_frame_auth else turn_auth
        try:
            _reject_guarded_field_beside_nested_response(frame_obj, nested)
            await refuse_s3_media({**frame_obj, **body, "model": model}, user_api_key_dict)
            await refuse_vector_stores({**frame_obj, **body, "model": model}, user_api_key_dict)
            model_file_id_mapping: Final = await _managed_file_ids_the_key_may_read(
                {**body, "model": model}, user_api_key_dict, managed_files()
            )
            await _check_frame_may_modify_guardrails(selection_sources, user_api_key_dict, team_object)
            frame_data: Final = {
                **turn_data,
                metadata_key: await _metadata_with_frame_guardrails(
                    turn_bucket, selection_sources, model, metadata_key, user_api_key_dict
                ),
            }
        except Exception as e:
            raise await rejection(e, failure_row(turn_data, started_at), turn_auth) from e
        try:
            guarded_data: Final = await proxy_logging_obj.pre_call_hook(
                user_api_key_dict=guardrail_auth, data=frame_data, call_type="aresponses", guardrails_only=True
            )
            # a guardrail may delete a field (the Responses translation pops ``instructions``), so start without them
            guarded_fields: Final = {
                key: copy.deepcopy(guarded_data[key]) for key in _GUARDED_FRAME_FIELDS if key in guarded_data
            }
            pii_tokens: Final = _recorded_pii_tokens(guarded_data.get("metadata"))
            await proxy_logging_obj.during_call_hook(
                data=guarded_data, user_api_key_dict=guardrail_auth, call_type="aresponses", guardrails_only=True
            )
        except Exception as e:
            raise await rejection(e, failure_row(frame_data, started_at), turn_auth) from e
        if guarded_data.get("model") != model:
            rerouted: Final = ValueError(
                f"a guardrail rerouted this turn to {guarded_data.get('model')!r}; an open Responses WebSocket"
                f" is bound to {model!r}, send this turn over HTTP /v1/responses"
            )
            await _bill_rejected_frame(turn_auth, rerouted, failure_row(frame_data, started_at))
            raise rerouted
        rewritten: Final = (
            {**_forwarded_frame_fields(frame_obj), "response": {**_forwarded_frame_fields(body), **guarded_fields}}
            if isinstance(nested, dict)
            else {**_forwarded_frame_fields(body), **guarded_fields}
        )
        guardrail_information: Final = _recorded_guardrail_information(guarded_data.get(metadata_key))
        return GuardedResponsesWsFrame(
            frame=json.dumps(rewritten),
            guardrail_information=guardrail_information,
            pii_tokens=pii_tokens,
            bill_refusal=partial(bill_refusal, turn_auth, guarded_data, guardrail_information, started_at),
            model_file_id_mapping=model_file_id_mapping,
            turn_metadata=turn_metadata,
        )

    return guard


def _frame_end_user_id(sources: tuple[Mapping[str, object], ...]) -> str | None:
    """A frame names its end user where an HTTP ``/v1/responses`` body does, a nested ``response`` body first"""
    return next(
        (end_user for end_user in map(get_end_user_id_from_request_body, reversed(sources)) if end_user is not None),
        None,
    )


def _frame_model_name(source: Mapping[str, object]) -> str | None:
    name: Final = source.get("model")
    return name if isinstance(name, str) and name != "" else None


class _HeldCounter(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    counter_key: str | None = None
    reserved_cost: float | None = None


class _SocketBudgetHold(LiteLLMBaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)

    finalized: bool = False
    reserved_cost: float | None = None
    entries: tuple[_HeldCounter, ...] = ()


def _unsettled_hold(reservation: Mapping[str, object] | None, counter_key: str) -> float:
    """What the socket's admission still holds on ``counter_key``. The spend counter carries it until the socket's
    first turn settles or releases it, which stamps it finalized, and HTTP never counts a request's own hold against
    that request"""
    if not reservation:
        return 0.0
    try:
        hold: Final = _SocketBudgetHold.model_validate(reservation)
    except ValidationError:
        return 0.0
    if hold.finalized:
        return 0.0
    return sum(
        entry.reserved_cost if entry.reserved_cost is not None else hold.reserved_cost or 0.0
        for entry in hold.entries
        if entry.counter_key == counter_key
    )


def _turn_end_user_fields(turn_auth: UserAPIKeyAuth) -> Mapping[str, object]:
    return MappingProxyType(
        {
            "user_api_key_end_user_id": turn_auth.end_user_id,
            "user_api_end_user_max_budget": turn_auth.end_user_max_budget,
            "user_api_key_end_user_model_max_budget": turn_auth.end_user_model_max_budget,
            "user_api_key_auth": LiteLLMProxyRequestSetup.auth_for_request_metadata(turn_auth),
        }
    )


def _frames_may_name_end_user(request: Request, user_api_key_dict: UserAPIKeyAuth) -> bool:
    """Frames name the turn's end user only on a socket opened without one. A socket that opened with an end user,
    from a header, the JWT, custom auth or ``?user=``, holds that end user's budget from its admission, so a frame
    naming another would charge both. A header that named an end user the proxy then dropped keeps the frames from
    naming one too, as HTTP keeps the body's ``user`` behind any header"""
    return (
        user_api_key_dict.end_user_id is None
        and get_end_user_id_from_request_body({}, safe_get_request_headers(request)) is None
    )


async def _turn_auth_for_end_user(
    request: Request,
    user_api_key_dict: UserAPIKeyAuth,
    raw_end_user_id: str,
    models: tuple[str, ...],
    socket_reservation: Mapping[str, object] | None,
) -> UserAPIKeyAuth:
    """Admits a turn as HTTP ``/v1/responses`` admits a request's end user. An id ``validate_end_user_id_in_db``
    drops keeps the socket's auth. Otherwise the end user's model allowlist, budget and per-model caps are checked
    wherever HTTP checks them: custom auth checks a body's end user only with ``custom_auth_run_common_checks``, and the
    end user its own auth bound also with ``enable_post_custom_auth_checks``. Only those, since the socket was admitted
    for the key once. ``models`` holds the socket's model and any the frame names, since a native socket runs the
    turn on its own model and a managed one on the frame's, so the end user must be allowed both"""
    from litellm.proxy.auth.user_api_key_auth import (
        is_no_auth_dev_mode,
        lookup_end_user_and_apply_budget,
    )
    from litellm.proxy.proxy_server import (
        general_settings_view,
        llm_router,
        master_key,
        model_max_budget_limiter,
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
        user_custom_auth,
    )

    route: Final = request.scope.get("path") or "/v1/responses"
    end_user_id: Final = await resolve_and_validate_end_user_id(
        raw_end_user_id=raw_end_user_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=user_api_key_dict.parent_otel_span,
        proxy_logging_obj=proxy_logging_obj,
        route=route,
        key_end_user_budget_id=token_end_user_budget_id(user_api_key_dict),
    )
    if end_user_id is None:
        return user_api_key_dict
    settings: Final = general_settings_view()
    runs_common_checks: Final = not is_no_auth_dev_mode(master_key, settings) and (
        user_custom_auth is None or bool(settings.get("custom_auth_run_common_checks", False))
    )
    runs_post_custom_auth_checks: Final = (
        user_custom_auth is not None
        and end_user_id == user_api_key_dict.end_user_id
        and bool(getattr(litellm, "enable_post_custom_auth_checks", False))
    )
    if not (runs_common_checks or runs_post_custom_auth_checks):
        return user_api_key_dict.model_copy(update={"end_user_id": end_user_id})
    looked_up, end_user_object = await lookup_end_user_and_apply_budget(
        valid_token=user_api_key_dict.model_copy(update={"end_user_id": end_user_id}),
        route=route,
        parent_otel_span=user_api_key_dict.parent_otel_span,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        proxy_logging_obj=proxy_logging_obj,
    )
    own_budget: Final = end_user_object.litellm_budget_table if end_user_object is not None else None
    turn_auth: Final = (
        looked_up
        if looked_up.end_user_max_budget is not None or own_budget is None or user_custom_auth is not None
        else looked_up.model_copy(update={"end_user_max_budget": own_budget.max_budget})
    )
    if runs_common_checks and end_user_object is not None and end_user_object.models:
        for model in models:
            can_customer_access_model(
                model=model, end_user_object=end_user_object, llm_router=llm_router, valid_token=turn_auth
            )
    if is_model_cost_zero(model=models, llm_router=llm_router):
        return turn_auth
    budget: Final = min(
        (
            limit
            for limit in (own_budget.max_budget if own_budget is not None else None, turn_auth.end_user_max_budget)
            if limit is not None
        ),
        default=None,
    )
    if budget is not None:
        await check_end_user_spend(
            end_user_id,
            budget,
            end_user_object.spend if end_user_object is not None else 0.0,
            _unsettled_hold(socket_reservation, end_user_counter(end_user_id)),
        )
    model_caps: Final = turn_auth.end_user_model_max_budget
    if model_caps:
        for model in models:
            await model_max_budget_limiter.is_end_user_within_model_budget(
                end_user_id=end_user_id, end_user_model_max_budget=model_caps, model=model, team_id=turn_auth.team_id
            )
    return turn_auth


def _caller_model_group_alias(router_settings: Mapping[str, object] | None) -> Mapping[str, object]:
    aliases: Final = router_settings.get("model_group_alias") if router_settings is not None else None
    return _MODEL_GROUP_ALIAS_ADAPTER.validate_python(aliases) if isinstance(aliases, Mapping) else MappingProxyType({})


def _has_string_target(aliases: Mapping[str, object], name: str) -> bool:
    return isinstance(aliases.get(name, ""), str)


def _served_group(
    name: str,
    user_api_key_dict: UserAPIKeyAuth,
    caller_group_alias: Mapping[str, object],
    router_aliases: Mapping[str, object],
    llm_router: Router | None,
) -> str | None:
    staged: Final = resolve_model_group_alias(caller_group_alias, name) or name
    if not _has_string_target(litellm.model_alias_map, caller_alias_target(staged, user_api_key_dict, llm_router)):
        return None
    served: Final = request_served_model(staged, user_api_key_dict, caller_group_alias, llm_router)
    return resolve_model_group_alias(router_aliases, served) or served


async def _turn_model_refusal(
    websocket: WebSocket,
    model: str,
    turn: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    caller_group_alias: Mapping[str, object],
    llm_router: Router | None,
) -> ProxyException | None:
    from litellm.proxy.auth.auth_exception_handler import (
        _as_proxy_exception,  # pyright: ignore[reportPrivateUsage]  # one auth-failure mapping, shared with user_api_key_auth
    )
    from litellm.proxy.proxy_server import current_general_settings
    from litellm.proxy.spend_tracking.own_hold import own_hold_excluded

    routed: Final = resolve_model_group_alias(caller_group_alias, model) or model
    try:
        with own_hold_excluded(user_api_key_dict.budget_reservation):
            await _enforce_responses_ws_first_frame_model_auth(
                request=_ws_pre_call_request(websocket, routed, turn),
                model=routed,
                user_api_key_dict=user_api_key_dict.model_copy(),
                llm_router=llm_router,
                sub_call=True,
                turn=turn,
            )
    except Exception as refusal:  # noqa: BLE001  # the shared auth checks refuse with plain Exception too, and the turn answers with the refusal HTTP gives
        return _as_proxy_exception(refusal, current_general_settings())
    return None


def _router_aliases(llm_router: Router | None) -> Mapping[str, object]:
    return llm_router.registry().aliases() if llm_router is not None else MappingProxyType({})


def _socket_model_check(
    websocket: WebSocket,
    opened_as: str,
    routed_as: object,
    user_api_key_dict: UserAPIKeyAuth,
    caller_group_alias: Mapping[str, object],
    llm_router: Router | None,
) -> ResponsesWsModelCheck:
    opening_aliases: Final = _router_aliases(llm_router)
    group: Final = (
        resolve_model_group_alias(opening_aliases, routed_as) or routed_as
        if isinstance(routed_as, str)
        else _served_group(opened_as, user_api_key_dict, caller_group_alias, opening_aliases, llm_router)
    )

    async def is_socket_model(name: str, turn: Mapping[str, object]) -> bool | ProxyException:
        if (
            group is None
            or _served_group(name, user_api_key_dict, caller_group_alias, _router_aliases(llm_router), llm_router)
            != group
        ):
            return False
        refusal: Final = await _turn_model_refusal(
            websocket, name, turn, user_api_key_dict, caller_group_alias, llm_router
        )
        return True if refusal is None else refusal

    return is_socket_model


def _socket_trace_id(socket: Mapping[str, object]) -> Mapping[str, str]:
    logging_obj: Final = socket.get("litellm_logging_obj")
    return (
        MappingProxyType({"litellm_trace_id": logging_obj.litellm_trace_id})
        if isinstance(logging_obj, LiteLLMLoggingObj)
        else MappingProxyType({})
    )


def _turn_failure_row(
    metadata_key: str,
    socket: Mapping[str, object],
    turn: Mapping[str, object],
    started_at: datetime,
) -> dict[str, object]:  # mutable-ok: the spend logger stamps the failure row on the request dict
    socket_bucket: Final = socket.get(metadata_key)
    socket_request: Final = socket.get("proxy_server_request")
    turn_bucket: Final = turn.get(metadata_key)
    turn_metadata: Final = _WS_FRAME.validate_python(turn_bucket) if isinstance(turn_bucket, dict) else {}
    request_tags: Final = StandardLoggingPayloadSetup.get_request_tags(
        {metadata_key: turn_metadata},
        _PROXY_SERVER_REQUEST_ADAPTER.validate_python(socket_request) if isinstance(socket_request, dict) else {},
    )
    socket_metadata: Final = _WS_FRAME.validate_python(socket_bucket) if isinstance(socket_bucket, dict) else {}
    model_group: Final = socket_metadata.get("model_group")
    client_metadata: Final = _without_untrusted_metadata("metadata", turn.get("metadata"))
    return {
        **{key: turn[key] for key in _TURN_ROW_FIELDS if key in turn},
        **_socket_trace_id(socket),
        "metadata": {
            **(
                {
                    name: item
                    for name, item in _WS_FRAME.validate_python(client_metadata).items()
                    if name not in _SOCKET_OWNED_METADATA_FIELDS
                }
                if isinstance(client_metadata, dict)
                else {}
            ),
            **{name: socket_metadata[name] for name in _SOCKET_ATTRIBUTION_METADATA_FIELDS if name in socket_metadata},
        },
        metadata_key: {
            **turn_metadata,
            **({"tags": request_tags} if request_tags else {}),
            **({"model_group": model_group} if isinstance(model_group, str) else {}),
        },
        "call_type": CallTypes.aresponses_websocket.value,
        "start_time": started_at,
    }


def _turn_stored_request(metadata_key: str, turn: Mapping[str, object]) -> Mapping[str, object]:
    return {
        "body": {
            key: _without_untrusted_metadata(key, value)
            for key, value in without_server_streaming_classification(turn).items()
            if key not in _UNTRUSTED_TURN_FIELDS and key not in (metadata_key, "litellm_call_id")
        }
    }


def _reject_guarded_field_beside_nested_response(frame: Mapping[str, object], nested: object) -> None:
    """Only the nested ``response`` body runs through the guardrails, so a guarded field beside it would go upstream
    unguarded"""
    stray: Final = (
        next((key for key in _GUARDED_FRAME_FIELDS if key in frame), None) if isinstance(nested, dict) else None
    )
    if stray is not None:
        raise ValueError(f"response.create sends {stray} at the top level next to response; send it inside response")


async def _check_frame_may_modify_guardrails(
    sources: tuple[Mapping[str, object], ...],
    user_api_key_dict: UserAPIKeyAuth,
    team_object: Callable[[UserAPIKeyAuth], Awaitable[LiteLLM_TeamTable | None]],
) -> None:
    """A frame that picks guardrails or policies needs the team's permission to modify guardrails"""
    if any(
        "policies" in source or requests_guardrail_modification(_without_client_metadata(source)) for source in sources
    ):
        require_guardrail_modification_permission(await team_object(user_api_key_dict))


def _without_client_metadata(source: Mapping[str, object]) -> Mapping[str, object]:
    metadata: Final = source.get("metadata")
    return {**source, "metadata": _metadata_picks("metadata", metadata)} if isinstance(metadata, dict) else source


def _forwarded_frame_fields(source: Mapping[str, object]) -> dict[str, object]:
    return {
        key: _without_guardrail_selection(value) if key == "metadata" else value
        for key, value in source.items()
        if key not in _UNFORWARDED_FRAME_FIELDS
    }


class _FrameGuardrailSelection(TypedDict, total=False):
    guardrails: ReadOnly[Sequence[str | Mapping[str, Mapping[str, object]]]]
    guardrail_config: ReadOnly[Mapping[str, object]]
    policies: ReadOnly[Sequence[str]]


_FRAME_GUARDRAIL_SELECTION: Final = TypeAdapter(_FrameGuardrailSelection)


async def _metadata_with_frame_guardrails(
    bucket: Mapping[str, object],
    sources: tuple[Mapping[str, object], ...],
    model: object,
    metadata_key: str,
    user_api_key_dict: UserAPIKeyAuth,
) -> Mapping[str, object]:
    """A frame selects guardrails the way an HTTP ``/v1/responses`` body does, adding to the key, team and policy
    guardrails the socket was admitted with, so a frame can never shrink that list. A nested frame selects at its top
    level and in its ``response`` body, the body last so its ``guardrail_config`` wins"""
    selections: Final = tuple(chain.from_iterable(_frame_guardrail_selections(source) for source in sources))
    picked_policies: Final = tuple(selection["policies"] for selection in selections if "policies" in selection)
    metadata: Final = (
        await _metadata_with_frame_policies(
            bucket, tuple(chain.from_iterable(picked_policies)), model, metadata_key, user_api_key_dict
        )
        if picked_policies
        else bucket
    )
    selected_guardrails: Final = tuple(chain.from_iterable(selection.get("guardrails", ()) for selection in selections))
    selected_config: Final = dict(
        chain.from_iterable(
            selection["guardrail_config"].items() for selection in selections if "guardrail_config" in selection
        )
    )
    existing_guardrails: Final = metadata.get("guardrails")
    existing_config: Final = metadata.get("guardrail_config")
    return {
        **metadata,
        **(
            {
                "guardrails": [
                    *(_OBJECTS.validate_python(existing_guardrails) if isinstance(existing_guardrails, list) else ()),
                    *selected_guardrails,
                ]
            }
            if selected_guardrails
            else {}
        ),
        **(
            {
                "guardrail_config": {
                    **(_WS_FRAME.validate_python(existing_config) if isinstance(existing_config, dict) else {}),
                    **selected_config,
                }
            }
            if selected_config
            else {}
        ),
    }


def _frame_guardrail_selections(body: Mapping[str, object]) -> tuple[_FrameGuardrailSelection, ...]:
    """Like HTTP ``/v1/responses``, a frame selects guardrails at its top level and in its ``metadata`` and
    ``litellm_metadata``, the top level last so its ``guardrail_config`` wins"""
    return (
        *(
            _frame_guardrail_selection((key,), _metadata_picks(key, value), _METADATA_GUARDRAIL_SELECTORS)
            for key, value in body.items()
            if key in _CLIENT_METADATA_KEYS and isinstance(value, dict)
        ),
        _frame_guardrail_selection((), body, _CLIENT_GUARDRAIL_SELECTORS),
    )


def _metadata_picks(key: str, metadata: object) -> Mapping[str, object]:
    """OpenAI ``metadata`` values are strings, so a string there is the client's own metadata and never a pick"""
    validated: Final = _WS_FRAME.validate_python(metadata)
    if key != "metadata":
        return validated
    return {
        name: item
        for name, item in validated.items()
        if name not in _METADATA_GUARDRAIL_SELECTORS or not isinstance(item, str)
    }


def _frame_guardrail_selection(
    location: tuple[str, ...], source: Mapping[str, object], selectors: tuple[str, ...]
) -> _FrameGuardrailSelection:
    try:
        return _FRAME_GUARDRAIL_SELECTION.validate_python({key: source[key] for key in selectors if key in source})
    except ValidationError as e:
        raise ValueError(f"response.create {first_validation_error(e, prefix=location)}") from e


def _without_guardrail_selection(metadata: object) -> object:
    if not isinstance(metadata, dict):
        return metadata
    return {
        name: item
        for name, item in _WS_FRAME.validate_python(metadata).items()
        if name not in _METADATA_GUARDRAIL_SELECTORS or isinstance(item, str)
    }


async def _metadata_with_frame_policies(
    bucket: Mapping[str, object],
    policies: Sequence[str],
    model: object,
    metadata_key: str,
    user_api_key_dict: UserAPIKeyAuth,
) -> Mapping[str, object]:
    selection: Final = {
        "model": model,
        "policies": list(policies),
        metadata_key: {key: _turn_copy(value) for key, value in bucket.items()},
    }
    await add_guardrails_from_policy_engine(
        data=selection, metadata_variable_name=metadata_key, user_api_key_dict=user_api_key_dict
    )
    return _WS_FRAME.validate_python(selection[metadata_key])


def _turn_copy(value: object) -> object:
    """Shallow, since the bucket carries proxy-owned objects (the OTEL parent span) that cannot be copied, and the
    policy engine writes its lists in place"""
    return copy.copy(value) if type(value) in _TURN_COPIED_CONTAINERS else value


def _without_untrusted_metadata(key: str, value: object) -> object:
    """Like the HTTP path, drop the proxy-owned ``user_api_key_*``, guardrail control and router keys a client may
    forge."""
    if key not in _CLIENT_METADATA_KEYS or not isinstance(value, dict):
        return value
    return {
        name: item
        for name, item in _WS_FRAME.validate_python(value).items()
        if not name.startswith("user_api_key_")
        and name not in _UNTRUSTED_METADATA_CONTROL_FIELDS
        and name not in _CLIENT_PRICING_METADATA_FIELDS
        and name not in ROUTER_RESERVED_METADATA_FIELDS
        and name not in ("headers", "pii_tokens", _GUARDRAIL_INFORMATION_KEY, *_CLIENT_GUARDRAIL_SELECTORS)
    }


async def _bill_rejected_frame(
    user_api_key_dict: UserAPIKeyAuth,
    exception: Exception,
    frame_data: dict[str, object],  # mutable-ok: the spend logger stamps the failure row on the request dict
) -> None:
    """Only the spend logger sees a rejected frame; the other failure hooks (the rate limiter's release of the
    connection's slot and TPM reservation, alerting) belong to the live connection, which stays open. Billing never
    replaces the guardrail's own error."""
    for callback in litellm.callbacks:
        if isinstance(callback, ProxyDBLogger):
            try:
                await callback.async_post_call_failure_hook(  # pyright: ignore[reportUnknownMemberType]  # bare dict
                    request_data=frame_data, original_exception=exception, user_api_key_dict=user_api_key_dict
                )
            except Exception:  # noqa: BLE001  # billing never replaces the guardrail's own error
                verbose_proxy_logger.exception("[Non-Blocking] Responses WebSocket: billing a rejected frame failed")
    from litellm.proxy.hooks.rust_spend_logger import bill_failure_in_rust

    try:
        await bill_failure_in_rust(user_api_key_dict, exception, frame_data)
    except Exception:  # noqa: BLE001  # billing never replaces the guardrail's own error
        verbose_proxy_logger.exception("[Non-Blocking] Responses WebSocket: billing a rejected frame failed")


def _recorded_pii_tokens(metadata: object) -> Mapping[str, str]:
    """Presidio stores the tokens it masked a frame with in ``metadata.pii_tokens``; the socket unmasks with them."""
    recorded: Final = _WS_FRAME.validate_python(metadata).get("pii_tokens") if isinstance(metadata, dict) else None
    return MappingProxyType(_PII_TOKENS.validate_python(recorded)) if isinstance(recorded, dict) else _NO_PII_TOKENS


_NO_PII_TOKENS: Final[Mapping[str, str]] = MappingProxyType({})


@dataclass(slots=True)
class _RefusedTurns:
    """Each turn the deployment refused wrote its own failure row when refused. The first refusal is still the
    socket's close-time failure, so its failure hooks run once, even when the session limit cancels the relay before
    it returns one, and see every refused turn's guardrail records, but they write no second row for them. A close on
    any other error writes that error's own row, which must not bill the refused turns' guardrail records again."""

    first: Exception | None = None
    records: tuple[Mapping[str, object], ...] = ()

    def add(self, records: tuple[Mapping[str, object], ...], refusal: Exception) -> None:
        self.records = (*self.records, *records)
        if self.first is None:
            self.first = refusal

    def failure_hook_data(self, exception: Exception, request_data: Mapping[str, object]) -> Mapping[str, object]:
        if exception is not self.first:
            return request_data
        metadata_key: Final = get_metadata_variable_name_from_kwargs(request_data)
        bucket: Final = request_data.get(metadata_key)
        fields: Final = _WS_FRAME.validate_python(bucket) if isinstance(bucket, dict) else {}
        recorded: Final = (*_recorded_guardrail_information(fields), *self.records)
        return {
            **request_data,
            FAILURE_ROW_ALREADY_WRITTEN_KEY: FAILURE_ROW_ALREADY_WRITTEN,
            **(
                {metadata_key: {**fields, _GUARDRAIL_INFORMATION_KEY: [dict(record) for record in recorded]}}
                if recorded
                else {}
            ),
        }


def _recorded_guardrail_information(bucket: object) -> tuple[Mapping[str, object], ...]:
    recorded: Final = (
        _WS_FRAME.validate_python(bucket).get(_GUARDRAIL_INFORMATION_KEY) if isinstance(bucket, dict) else None
    )
    return tuple(_GUARDRAIL_INFORMATION.validate_python(recorded)) if recorded else ()


async def _responses_websocket_session(
    websocket: WebSocket,
    model: str | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> None:
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        prisma_client,
        proxy_config,
        proxy_logging_obj,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )
    from litellm.proxy.route_llm_request import route_request

    result: Final = await _read_ws_model_from_first_frame(websocket, query_model=model)
    if result is None:
        return
    resolved_model, first_message = result

    data: dict[str, object] = {
        "model": resolved_model,
        "websocket": websocket,
        "first_message": first_message,
    }

    request: Final = _ws_pre_call_request(websocket, resolved_model)

    # Phase 1: pre-call processing (auth, guardrails, rate limits)
    base_llm_response_processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        if not model:
            await _enforce_responses_ws_first_frame_model_auth(
                request=request,
                model=resolved_model,
                user_api_key_dict=user_api_key_dict,
                llm_router=llm_router,
            )
        if not _is_response_create(first_message):
            await _release_admission_budget_hold(user_api_key_dict)
        (
            data,
            litellm_logging_obj,
        ) = await base_llm_response_processor.common_processing_pre_call_logic(
            request=request,
            general_settings=general_settings,
            user_api_key_dict=user_api_key_dict,
            version=version,
            proxy_logging_obj=proxy_logging_obj,
            proxy_config=proxy_config,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            route_type="_aresponses_websocket",
            skip_guardrails=True,
        )
        router_settings: Final = await proxy_config.get_hierarchical_router_settings(
            user_api_key_dict=user_api_key_dict, prisma_client=prisma_client, proxy_logging_obj=proxy_logging_obj
        )
        socket_model_check: Final = _socket_model_check(
            websocket,
            resolved_model,
            data.get("model"),
            user_api_key_dict,
            _caller_model_group_alias(router_settings),
            llm_router,
        )
    except RateLimitError as e:
        await proxy_logging_obj.arelease_refused_responses_websocket_slot(user_api_key_dict)
        verbose_proxy_logger.info("Responses WebSocket refused at open by a rate limit: %s", e)
        with contextlib.suppress(WebSocketDisconnect, RuntimeError, OSError):
            await websocket.send_text(turn_refusal_frame(e))
        await websocket.close(code=1008, reason="Rate limit exceeded")
        return
    except Exception as e:
        await proxy_logging_obj.arelease_refused_responses_websocket_slot(user_api_key_dict)
        verbose_proxy_logger.exception("Responses WebSocket pre-call error")
        try:
            open_status: Final = error_status_code(e, 500)
            await websocket.send_text(
                responses_ws_error_frame(open_status, responses_ws_error_type(open_status), str(e))
            )
        except (WebSocketDisconnect, RuntimeError, OSError):
            pass
        await websocket.close(code=1008, reason="Pre-call error")
        return

    proxy_logging_obj.leave_responses_websocket_reservation_to_close()
    refused_turns: Final = _RefusedTurns()
    unfinished_turn: Final = asyncio.Event()
    relay_crashed: Final = asyncio.Event()
    routed_data: Final = dict(
        data,
        **_socket_trace_id(data),
        user_api_key_dict=user_api_key_dict,
        responses_ws_frame_guard=_responses_ws_frame_guard(
            data,
            user_api_key_dict,
            proxy_logging_obj,
            refused_turns.add,
            turn_end_user_auth=partial(_turn_auth_for_end_user, request),
            frames_name_end_user=_frames_may_name_end_user(request, user_api_key_dict),
            opened_model=resolved_model,
        ),
        responses_ws_on_unfinished_turn=unfinished_turn.set,
        responses_ws_socket_model_check=socket_model_check,
        **_routing_hints_from_first_ws_frame(first_message),
    )

    async def run_failure_hooks(exception: Exception) -> None:
        await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=exception,
            request_data=dict(refused_turns.failure_hook_data(exception, routed_data)),
        )

    def bill_socket_failure(exception: Exception) -> asyncio.Task[object]:
        return spawn_logging_task(
            asyncio.get_running_loop(), run_failure_hooks(exception), task_name="Responses WebSocket failure row"
        )

    async def relay_and_bill_failure() -> asyncio.Task[object] | None:
        try:
            llm_call: Final = await route_request(
                data=routed_data,
                route_type="_aresponses_websocket",
                llm_router=llm_router,
                user_model=user_model,
            )
            outcome: Final = _DECODED_JSON.validate_python(await llm_call)
        except asyncio.CancelledError:
            if refused_turns.first is not None:
                _ = bill_socket_failure(refused_turns.first)
            raise
        except Exception as e:
            relay_crashed.set()
            crash_row: Final = bill_socket_failure(e)
            with contextlib.suppress(Exception):
                await websocket.send_text(_responses_ws_failure_frame(e))
            with contextlib.suppress(Exception):
                await websocket.close(
                    code=1008 if isinstance(e, EndpointNotSupportedByModelError) else 1011,
                    reason="Pre-call error"
                    if isinstance(e, EndpointNotSupportedByModelError)
                    else "Internal server error",
                )
            return crash_row
        return bill_socket_failure(outcome) if isinstance(outcome, Exception) else None

    # Phase 2: route to upstream provider
    with collect_socket_logging() as socket_logging:
        try:
            failure_row: Final = await relay_and_bill_failure()
        finally:
            _ = release_in_background(socket_logging.give_back_unclaimed())
            await proxy_logging_obj.arelease_responses_websocket_slot(
                user_api_key_dict,
                "turn_unfinished"
                if unfinished_turn.is_set()
                else "relay_failed"
                if relay_crashed.is_set()
                else "turns_finished",
                socket_logging.finished,
            )
    if failure_row is not None:
        with contextlib.suppress(Exception):
            await asyncio.shield(failure_row)


@router.websocket("/v1/responses")
@router.websocket("/responses")
async def responses_websocket_endpoint(
    websocket: WebSocket,
    model: str | None = fastapi.Query(None, description="The model to use for the responses WebSocket session."),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth_websocket),
):
    """
    Responses API WebSocket mode endpoint.

    Keeps a persistent WebSocket connection for response.create events,
    enabling lower-latency agentic workflows with many tool-call round trips.

    Follows the OpenAI split: the bearer token is validated at connection time
    (before accept); the model is resolved either from the ?model= query param
    or from the first response.create frame, whichever is present.

    The session is bounded by a lifetime measured from accept, configured via
    general_settings.responses_websocket_session_limit_seconds (60-7200,
    default 3600). There is no separate first-frame deadline, so
    pre-established connections may sit idle until their first response.create.

    See: https://developers.openai.com/api/docs/guides/websocket-mode/
    """
    # Accept the WebSocket handshake. Key was already validated by the Depends
    # above; we can safely accept regardless of whether ?model= was supplied.
    requested_protocols: Final = [
        p.strip() for p in (websocket.headers.get("sec-websocket-protocol") or "").split(",") if p.strip()
    ]
    accept_kwargs: Final[dict] = {}
    if requested_protocols:
        accept_kwargs["subprotocol"] = requested_protocols[0]
    await websocket.accept(**accept_kwargs)

    limit_seconds: Final = _resolve_responses_ws_session_limit_seconds()
    session_task: Final = asyncio.ensure_future(
        _responses_websocket_session(websocket=websocket, model=model, user_api_key_dict=user_api_key_dict)
    )
    try:
        await asyncio.wait_for(asyncio.shield(session_task), timeout=limit_seconds)
    except asyncio.TimeoutError:
        verbose_proxy_logger.info("Responses WebSocket closed: session duration limit reached")
        session_task.cancel()
        with contextlib.suppress(Exception):
            await websocket.close(code=1000, reason="Session duration limit reached")
    finally:
        if not session_task.done():
            session_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await session_task
