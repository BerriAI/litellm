import asyncio
import contextvars
import json
from collections.abc import Callable, Coroutine, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, NoReturn, Optional, TypeAlias, cast, get_type_hints

import httpx
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError
from typing_extensions import (
    TypeIs,  # noqa: TID251  # narrows a client input item before its mark is read
    assert_never,
)

import litellm
from litellm._internal_context import internal_sub_call
from litellm._logging import verbose_logger
from litellm.completion_extras.litellm_responses_transformation.transformation import (
    LiteLLMResponsesTransformationHandler,
)
from litellm.constants import (
    DEFAULT_CHAT_COMPLETION_PARAM_VALUES,
    OPENAI_CHAT_COMPLETION_PARAMS,
    OPENAI_CHAT_COMPLETION_TRANSPORT_PARAMS,
    request_timeout,
)
from litellm.exceptions import UnsupportedParamsError
from litellm.integrations.anthropic_cache_control_hook import (
    CARRY_UNMATCHED_MESSAGE_POINTS,
    AnthropicCacheControlHook,
    configured_injection_points,
    routed_model_info,
)
from litellm.litellm_core_utils.allowed_tools_tool_choice import (
    allowed_tools_tool_choice_in_effect,
    allowed_tools_tool_choice_with_gateway_tools_as_functions,
    raise_if_mcp_tool_choice_forces_a_gateway_server,
)
from litellm.litellm_core_utils.asyncify import run_async_function
from litellm.litellm_core_utils.bridged_audio_output import (
    AudioOnlyModel,
    AudioRequested,
    bridged_audio_output_request,
    raise_audio_output_refusal,
)
from litellm.litellm_core_utils.call_kwargs import http_client_of, logging_obj_of, shared_session_of
from litellm.litellm_core_utils.completion_timeout import CompletionTimeout, StreamKind
from litellm.litellm_core_utils.core_helpers import (
    allowed_openai_param_names,
    as_str_mapping,
    drops_unsupported_params,
    has_attributes,
    normalize_drop_params,
    require_attributes,
    require_get,
    str_param,
)
from litellm.litellm_core_utils.get_llm_provider_logic import (
    declared_authenticating_provider,
    get_provider_affinity_header,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
from litellm.litellm_core_utils.prompt_templates.file_id_utils import (
    update_responses_input_with_model_file_ids,
    update_responses_tools_with_model_file_ids,
)
from litellm.litellm_core_utils.provider_affinity import add_provider_affinity_header
from litellm.litellm_core_utils.reasoning_effort_capability import (
    deployment_reasoning_effort_levels,
    model_group_from_metadata,
    resolve_deployment_reasoning_effort,
)
from litellm.llms.azure_ai.common_utils import is_foundry_v1_model_router
from litellm.llms.base_llm.responses.transformation import BaseResponsesAPIConfig
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.llms.openai.common_utils import get_openai_credentials
from litellm.llms.openai_like.responses.transformation import OpenAILikeResponsesConfig
from litellm.responses.dependencies import ResponsesDependencies, responses_dependencies
from litellm.responses.litellm_completion_transformation.compaction_items import (
    with_compaction_items_as_summaries,
)
from litellm.responses.litellm_completion_transformation.handler import (
    LiteLLMCompletionTransformationHandler,
)
from litellm.responses.litellm_completion_transformation.session_handler import (
    NO_MCP_CALL_NAMES,
    McpCallNames,
    ResponsesSessionHandler,
    StoredTurnsSource,
    TurnReplay,
    prefetched_stored_turns,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    with_compaction_items_as_params,
)
from litellm.responses.mcp.request_context import MCPRequestContext, resolve_inference_mcp_auth
from litellm.responses.mcp.round_billing import (
    billed_for_every_round,
    first_round_billed_on_failure,
    summed_cost_breakdown,
)
from litellm.responses.mcp.tool_precheck import may_name_litellm_mcp_gateway
from litellm.responses.utils import ResponsesAPIRequestUtils, answered_by_the_chat_bridge
from litellm.types.integrations.custom_logger import CHAT_COMPLETION_AGENTIC_SURFACE
from litellm.types.llms.openai import (
    AllMessageValues,
    PromptObject,
    Reasoning,
    ResponseIncludable,
    ResponseInputParam,
    ResponsesAPIOptionalRequestParams,
    ResponsesAPIResponse,
    ToolChoice,
    ToolParam,
)

# Handle ResponseText import with fallback
if TYPE_CHECKING:
    from openai.types.responses.response_text_config_param import ResponseTextConfigParam

    from litellm.responses.streaming_iterator import (
        ResponsesWsFrameGuard,
        ResponsesWsTurnAdmission,
        ResponsesWsTurnUsageRecorder,
    )
    from litellm.types.llms.openai import ResponseText
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
else:
    ResponseText = str  # Fallback for ResponseText import
from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
from litellm.litellm_core_utils.get_llm_provider_logic import is_openai_compatible_endpoint
from litellm.llms.openai.data_residency import infer_openai_data_residency
from litellm.types.litellm_params import (
    PROMPT_TEMPLATE_APPLIED,
    params_the_prompt_hook_changed,
    prompt_management_applied,
)
from litellm.types.responses.main import *
from litellm.types.responses.streaming_websocket import ResponsesWebSocketRequestDefaults
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import (
    ADDRESSED_RESPONSE_ID_FIELD,
    AgenticLoopParams,
    CallTypes,
    CostBreakdown,
    CostPerToken,
    LlmProviders,
    all_litellm_params,
)
from litellm.utils import (
    ProviderConfigManager,
    client,
    responses_input_without_foreign_thought_signatures,
)

if TYPE_CHECKING:
    from fastapi import WebSocket
    from mcp.types import Tool as MCPTool

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.responses.mcp.direct_url_claims import (
        DirectClientFactory,
        DirectListing,
        DirectToolGuard,
        HostedMCPClaims,
    )
    from litellm.responses.mcp.litellm_proxy_mcp_handler import MCPToolResult
    from litellm.responses.mcp.openai_mcp_items import OpenAIMCPItems, OpenAIStreamShaper
    from litellm.types.mcp_server.mcp_server_manager import MCPServer
else:
    MCPTool = Any

from .input_items_query import (
    DEFAULT_INPUT_ITEMS_QUERY,
    InputItemsQuery,
    InvalidInputItemsQuery,
    parse_input_items_extra_query,
    parse_input_items_query,
)
from .retrieve_stream_query import (
    RETRIEVE_INCLUDE_QUERY_KEYS,
    InvalidRetrieveStreamQuery,
    RetrieveStreamQuery,
    parse_retrieve_stream_query,
)
from .streaming_iterator import (
    BaseResponsesAPIStreamingIterator,
    ResponsesAPIStreamingIterator,
    SyncResponsesAPIStreamingIterator,
)

__all__ = (
    "acancel_responses",
    "acompact_responses",
    "adelete_responses",
    "aget_responses",
    "alist_input_items",
    "aresponses",
    "aresponses_api_with_mcp",
    "cancel_responses",
    "compact_responses",
    "delete_responses",
    "get_responses",
    "list_input_items",
    "mock_responses_api_response",
    "responses",
)

####### ENVIRONMENT VARIABLES ###################
# Initialize any necessary instances or variables here
base_llm_http_handler = BaseLLMHTTPHandler()
litellm_completion_transformation_handler: Final = LiteLLMCompletionTransformationHandler()
#################################################


def _metadata_dict_of(value: object) -> dict[str, object] | None:
    return value if has_attributes(value, dict[str, object], "get") else None


def _user_api_key_auth_of(value: object) -> "UserAPIKeyAuth | None":
    if value is None:
        return None
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

    return require_attributes(value, UserAPIKeyAuth, "api_key")


def _prompt_version_of(value: object) -> int | None:
    if isinstance(value, int):
        return value
    return int(value) if isinstance(value, str) and value.isdecimal() else None


def _has_file_search_tool(tools: Iterable[Mapping[str, object]] | None) -> bool:
    """Return True if any tool in the list has type 'file_search'."""
    if not tools:
        return False
    return any(isinstance(t, dict) and t.get("type") == "file_search" for t in tools)


def mock_responses_api_response(
    mock_response: str = "In a peaceful grove beneath a silver moon, a unicorn named Lumina discovered a hidden pool that reflected the stars. As she dipped her horn into the water, the pool began to shimmer, revealing a pathway to a magical realm of endless night skies. Filled with wonder, Lumina whispered a wish for all who dream to find their own hidden magic, and as she glanced back, her hoofprints sparkled like stardust.",
):
    return ResponsesAPIResponse.model_validate(
        {
            "id": "resp_67ccd2bed1ec8190b14f964abc0542670bb6a6b452d3795b",
            "object": "response",
            "created_at": 1741476542,
            "status": "completed",
            "error": None,
            "incomplete_details": None,
            "instructions": None,
            "max_output_tokens": None,
            "model": "gpt-4.1-2025-04-14",
            "output": [
                {
                    "type": "message",
                    "id": "msg_67ccd2bf17f0819081ff3bb2cf6508e60bb6a6b452d3795b",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": mock_response,
                            "annotations": [],
                        }
                    ],
                }
            ],
            "parallel_tool_calls": True,
            "previous_response_id": None,
            "reasoning": {"effort": None, "summary": None},
            "store": True,
            "temperature": 1.0,
            "text": {"format": {"type": "text"}},
            "tool_choice": "auto",
            "tools": [],
            "top_p": 1.0,
            "truncation": "disabled",
            "usage": {
                "input_tokens": 36,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 87,
                "output_tokens_details": {},
                "total_tokens": 123,
            },
            "user": None,
            "metadata": {},
        }
    )


_STR_MAPPING: Final = TypeAdapter(Mapping[str, object])
_TOOL_MAPPINGS: Final = TypeAdapter(tuple[Mapping[str, object], ...])
_KNOWN_PROVIDERS: Final = frozenset(provider.value for provider in LlmProviders)
_STR_DICT: Final = TypeAdapter(dict[str, object])
_FORWARDED_VALUE: Final = TypeAdapter(object)


def _client_trace_id(request_kwargs: Mapping[str, object]) -> str | None:
    trace_id: Final = request_kwargs.get("litellm_trace_id")
    return trace_id if isinstance(trace_id, str) else None


def _request_call_id(request_kwargs: Mapping[str, object]) -> str | None:
    call_id: Final = request_kwargs.get("litellm_call_id")
    return call_id if isinstance(call_id, str) else None


def _logging_params(logging_obj: LiteLLMLoggingObj) -> Mapping[str, object]:
    return _STR_MAPPING.validate_python(logging_obj.litellm_params)


def _request_logging_params(
    logging_obj: LiteLLMLoggingObj, request_kwargs: Mapping[str, object]
) -> Mapping[str, object]:
    logged_metadata: Final = (
        request_kwargs["litellm_metadata"] if "litellm_metadata" in request_kwargs else request_kwargs.get("metadata")
    )
    return {**_logging_params(logging_obj), **request_kwargs, "metadata": logged_metadata}


def _request_trace_id(request_kwargs: Mapping[str, object]) -> str | None:
    logging_obj: Final = request_kwargs.get("litellm_logging_obj")
    if isinstance(logging_obj, LiteLLMLoggingObj):
        return StandardLoggingPayloadSetup.get_standard_logging_payload_trace_id(
            logging_obj=logging_obj, litellm_params=_logging_params(logging_obj)
        )
    return _client_trace_id(request_kwargs)


def _langfuse_request_trace_id(request_kwargs: Mapping[str, object], standard_trace_id: str | None) -> str | None:
    from litellm.integrations.langfuse.langfuse import request_langfuse_trace_id

    logging_obj: Final = request_kwargs.get("litellm_logging_obj")
    if not isinstance(logging_obj, LiteLLMLoggingObj):
        return None
    return request_langfuse_trace_id(
        _request_logging_params(logging_obj, request_kwargs),
        standard_trace_id=standard_trace_id,
        litellm_trace_id=logging_obj.litellm_trace_id,
        litellm_call_id=logging_obj.litellm_call_id,
    )


def _listing_trace_id(request_kwargs: Mapping[str, object], *, bridged_first_turn: bool) -> str | None:
    logging_obj: Final = request_kwargs.get("litellm_logging_obj")
    if bridged_first_turn and isinstance(logging_obj, LiteLLMLoggingObj):
        return StandardLoggingPayloadSetup.get_standard_logging_payload_trace_id(
            logging_obj=logging_obj, litellm_params=_request_logging_params(logging_obj, request_kwargs)
        )
    return _request_trace_id(request_kwargs)


async def _aresponses_api_with_mcp(
    hosted_mcp_claims: "HostedMCPClaims | None",
    dependencies: ResponsesDependencies,
    /,
    input: str | ResponseInputParam,
    model: str,
    include: Sequence[ResponseIncludable] | None = None,
    instructions: str | None = None,
    max_output_tokens: int | None = None,
    prompt: PromptObject | None = None,
    metadata: Mapping[str, object] | None = None,
    parallel_tool_calls: bool | None = None,
    previous_response_id: str | None = None,
    reasoning: Reasoning | None = None,
    store: bool | None = None,
    background: bool | None = None,
    stream: bool | None = None,
    temperature: float | None = None,
    text: "ResponseTextConfigParam | None" = None,
    tool_choice: ToolChoice | None = None,
    tools: Iterable[ToolParam] | None = None,
    top_p: float | None = None,
    truncation: Literal["auto", "disabled"] | None = None,
    user: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: Mapping[str, object] | None = None,
    extra_query: Mapping[str, object] | None = None,
    extra_body: Mapping[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    **kwargs: object,
) -> ResponsesAPIResponse | BaseResponsesAPIStreamingIterator:
    """
    Async version of responses API with MCP integration.

    When MCP tools with server_url="litellm_proxy" are provided, this function will:
    1. Get available tools from the MCP server manager
    2. Insert the tools into the messages/input
    3. Call the standard responses API
    4. If require_approval="never" and tool calls are returned, automatically execute them
    """
    from litellm.litellm_core_utils.tool_fields import declared_function_names
    from litellm.responses.mcp.direct_url_claims import (
        gateway_tools_with_direct,
        raise_if_direct_tool_names_clash,
    )
    from litellm.responses.mcp.litellm_proxy_mcp_handler import (
        LiteLLM_Proxy_MCP_Handler,
        admitted_by_server_allowed_tools,
    )

    request_kwargs: Final = _STR_MAPPING.validate_python(kwargs)
    tool_choice_in_effect: Final = allowed_tools_tool_choice_in_effect(
        tool_choice, model, drops_unsupported_params(request_kwargs.get("drop_params"))
    )

    # Parse MCP tools and separate from other tools
    (
        mcp_tools_with_litellm_proxy,
        other_tools,
    ) = await LiteLLM_Proxy_MCP_Handler.split_mcp_tools(tools)
    raise_if_mcp_tool_choice_forces_a_gateway_server(
        tool_choice, _servers_the_gateway_runs(mcp_tools_with_litellm_proxy, hosted_mcp_claims), model
    )

    # Process MCP tools through the complete pipeline (fetch + filter + deduplicate + transform)
    # Extract user_api_key_auth from litellm_metadata (where it's added by add_user_api_key_auth_to_request_metadata)
    user_api_key_auth: Final = await resolve_inference_mcp_auth(
        kwargs.get("user_api_key_auth") or require_get(kwargs.get("litellm_metadata", {})).get("user_api_key_auth")
    )

    # Extract MCP auth headers from request (for dynamic auth when fetching tools)
    secret_fields: Final = kwargs.get("secret_fields")
    mcp_auth_header, mcp_server_auth_headers, discovery_oauth2_headers, discovery_raw_headers = (
        ResponsesAPIRequestUtils.extract_mcp_headers_from_request(
            secret_fields=secret_fields, tools=tools, mcp_auth=user_api_key_auth
        )
        if isinstance(secret_fields, dict) and secret_fields
        else (None, None, None, None)
    )

    logging_obj: Final = request_kwargs.get("litellm_logging_obj")
    joins_request_trace: Final = isinstance(logging_obj, LiteLLMLoggingObj)
    bridged_first_turn: Final = (
        joins_request_trace
        and not stream
        and previous_response_id is None
        and not provider_stores_the_conversation(model, custom_llm_provider, request_kwargs)
    )

    listing_trace_id: Final = (
        _client_trace_id(request_kwargs)
        if stream
        else _listing_trace_id(request_kwargs, bridged_first_turn=bridged_first_turn)
    )

    # Get original MCP tools (for events) and OpenAI tools (for LLM) by reusing existing methods
    (
        fetched_mcp_tools,
        fetched_tool_server_map,
    ) = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
        user_api_key_auth=user_api_key_auth,
        mcp_tools_with_litellm_proxy=mcp_tools_with_litellm_proxy,
        litellm_trace_id=listing_trace_id,
        request_trace_id=None if stream else _langfuse_request_trace_id(request_kwargs, listing_trace_id),
        mcp_auth_header=mcp_auth_header,
        mcp_server_auth_headers=mcp_server_auth_headers,
        request_tags=LiteLLM_Proxy_MCP_Handler.get_parent_request_tags(kwargs),
        raw_headers=discovery_raw_headers,
    )
    original_mcp_tools, tool_server_map = admitted_by_server_allowed_tools(
        fetched_mcp_tools,
        fetched_tool_server_map,
        MappingProxyType({}) if hosted_mcp_claims is None else hosted_mcp_claims.registered_allowed_tools,
    )
    direct_listing: Final = await _direct_listing(
        hosted_mcp_claims, dependencies.direct_client_factory, user_api_key_auth, discovery_raw_headers
    )
    raise_if_direct_tool_names_clash(
        direct_listing,
        frozenset(tool.name for tool in original_mcp_tools) | declared_function_names(other_tools),
        model,
    )
    client_ids: Final = previous_response_client_ids(previous_response_id, request_kwargs)
    turns_source: Final = (
        dependencies.stored_turns_source
        if hosted_mcp_claims is None
        else await _stored_turns_read_once(dependencies.stored_turns_source, previous_response_id, client_ids)
    )
    openai_tools: Final = LiteLLM_Proxy_MCP_Handler.transform_mcp_tools_to_openai(
        [*original_mcp_tools, *direct_listing.tools]
    )
    gateway: Final = gateway_tools_with_direct(
        await LiteLLM_Proxy_MCP_Handler.gateway_tools(
            tool_choice_in_effect, tool_server_map, mcp_tools_with_litellm_proxy, user_api_key_auth
        ),
        direct_listing,
    )
    claimed_items: Final = (
        None
        if hosted_mcp_claims is None
        else _claimed_mcp_items(
            hosted_mcp_claims,
            original_mcp_tools,
            tool_server_map,
            direct_listing,
            mcp_tools_with_litellm_proxy,
            await _conversation_items(input, previous_response_id, client_ids, turns_source),
        )
    )
    turn_replay: Final = TurnReplay(
        turns_source, NO_MCP_CALL_NAMES if claimed_items is None else _mcp_call_names(claimed_items)
    )

    # Combine with other tools
    all_tools: Final = openai_tools + other_tools if (openai_tools or other_tools) else None

    # Prepare call parameters for reuse
    call_params: Final = {
        "include": include,
        "instructions": instructions,
        "max_output_tokens": max_output_tokens,
        "prompt": prompt,
        "metadata": metadata,
        "parallel_tool_calls": parallel_tool_calls,
        "reasoning": reasoning,
        "store": store,
        "background": background,
        "stream": stream,
        "temperature": temperature,
        "text": text,
        "tool_choice": allowed_tools_tool_choice_with_gateway_tools_as_functions(tool_choice_in_effect, gateway),
        "top_p": top_p,
        "truncation": truncation,
        "user": user,
        "extra_headers": extra_headers,
        "extra_query": extra_query,
        "extra_body": extra_body,
        "timeout": timeout,
        "custom_llm_provider": custom_llm_provider,
        **kwargs,
        "_skip_mcp_handler": True,
        "_turn_replay": turn_replay,
    }

    # Handle MCP streaming if requested
    if stream and (mcp_tools_with_litellm_proxy or claimed_items is not None):
        # Generate MCP discovery events using the already processed tools
        from litellm._uuid import uuid
        from litellm.responses.mcp.mcp_streaming_iterator import (
            create_mcp_list_tools_events,
        )

        base_item_id: Final = f"mcp_{uuid.uuid4().hex[:8]}"
        mcp_discovery_events: Final = (
            []
            if claimed_items is not None
            else await create_mcp_list_tools_events(
                mcp_tools_with_litellm_proxy=mcp_tools_with_litellm_proxy,
                user_api_key_auth=user_api_key_auth,
                base_item_id=base_item_id,
                pre_processed_mcp_tools=original_mcp_tools,
            )
        )

        mcp_streaming_response: Final = LiteLLM_Proxy_MCP_Handler._create_mcp_streaming_response(
            direct_listing.by_name,
            None if claimed_items is None else _stream_shaper(claimed_items),
            input=input,
            model=model,
            all_tools=all_tools,
            mcp_tools_with_litellm_proxy=mcp_tools_with_litellm_proxy,
            mcp_discovery_events=mcp_discovery_events,
            call_params=call_params,
            previous_response_id=previous_response_id,
            tool_server_map=tool_server_map,
            served_tools=original_mcp_tools,
            tool_choice=tool_choice_in_effect,
            gateway=gateway,
            mcp_execution_auth=user_api_key_auth,
            **kwargs,
        )
        await mcp_streaming_response.start_initial_response()
        return mcp_streaming_response

    # Determine if we should auto-execute tools
    should_auto_execute = claimed_items is not None or (
        bool(mcp_tools_with_litellm_proxy)
        and LiteLLM_Proxy_MCP_Handler.should_auto_execute_tools(
            mcp_tools_with_litellm_proxy=mcp_tools_with_litellm_proxy
        )
    )

    # Prepare parameters for the initial call
    initial_call_params: Final = LiteLLM_Proxy_MCP_Handler.prepare_initial_call_params(
        call_params=call_params, should_auto_execute=should_auto_execute
    )

    #########################################################
    # Make initial response API call
    #########################################################
    if isinstance(logging_obj, LiteLLMLoggingObj):
        logging_obj.carry_failed_attempt_usage()
    with internal_sub_call(logging_obj.litellm_call_id if isinstance(logging_obj, LiteLLMLoggingObj) else None):
        response: Final = await aresponses(
            input=input,
            model=model,
            tools=all_tools,
            previous_response_id=previous_response_id,
            **initial_call_params,
        )
    first_round_breakdown: Final = logging_obj.cost_breakdown if isinstance(logging_obj, LiteLLMLoggingObj) else None

    verbose_logger.debug("Initial response %s", response)

    if claimed_items is not None and isinstance(response, ResponsesAPIResponse):
        from litellm.proxy._types import UserAPIKeyAuth
        from litellm.responses.mcp.hosted_mcp_rounds import ClaimedRounds, run_claimed_rounds

        tool_trace_id_for_claims: Final = _request_trace_id(request_kwargs)
        claimed_user_auth: Final = user_api_key_auth if isinstance(user_api_key_auth, UserAPIKeyAuth) else None
        claimed_follow_up_params: Final = LiteLLM_Proxy_MCP_Handler.prepare_follow_up_call_params(
            call_params=_STR_MAPPING.validate_python(call_params), original_stream_setting=False
        )

        async def execute_claimed_calls(tool_calls: Sequence[object]) -> "Sequence[MCPToolResult]":
            return await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
                tool_server_map=tool_server_map,
                served_tools=original_mcp_tools,
                tool_calls=tool_calls,
                user_api_key_auth=claimed_user_auth,
                mcp_auth_header=mcp_auth_header,
                mcp_server_auth_headers=mcp_server_auth_headers,
                oauth2_headers=discovery_oauth2_headers,
                raw_headers=discovery_raw_headers,
                litellm_call_id=_request_call_id(request_kwargs),
                litellm_trace_id=tool_trace_id_for_claims,
                request_tags=LiteLLM_Proxy_MCP_Handler.get_parent_request_tags(dict(request_kwargs)),
                guardrail_context=MCPRequestContext.resolve_guardrail_context(
                    MappingProxyType({**request_kwargs, "metadata": metadata, "model": model})
                ),
                request_trace_id=_langfuse_request_trace_id(request_kwargs, tool_trace_id_for_claims),
                direct_tools=direct_listing.by_name,
                reports_errors=True,
            )

        def record_claimed_breakdown(breakdown: CostBreakdown | None) -> None:
            if isinstance(logging_obj, LiteLLMLoggingObj):
                logging_obj.cost_breakdown = breakdown

        async def claimed_follow_up(
            follow_up_input: Sequence[object], with_tools: bool
        ) -> ResponsesAPIResponse | BaseResponsesAPIStreamingIterator:
            with internal_sub_call(logging_obj.litellm_call_id if isinstance(logging_obj, LiteLLMLoggingObj) else None):
                return await LiteLLM_Proxy_MCP_Handler.make_follow_up_call(
                    follow_up_input=list(follow_up_input),
                    model=model,
                    all_tools=all_tools if with_tools else None,
                    response_id=previous_response_id,
                    **claimed_follow_up_params,
                )

        return await run_claimed_rounds(
            ClaimedRounds(
                items=claimed_items,
                execute=execute_claimed_calls,
                follow_up=claimed_follow_up,
                record_breakdown=record_claimed_breakdown,
                logging_obj=logging_obj,
                max_rounds=_max_tool_call_rounds(request_kwargs),
                tool_choice=tool_choice_in_effect,
                gateway=gateway,
            ),
            first=response,
            first_breakdown=first_round_breakdown,
            original_input=input,
        )

    #########################################################
    # Auto-Execute Tools Handling
    # If auto-execute tools is True, then we need to execute the tool calls
    #########################################################
    if should_auto_execute and isinstance(response, ResponsesAPIResponse):
        with first_round_billed_on_failure(logging_obj, response):
            tool_calls: Final = LiteLLM_Proxy_MCP_Handler.tool_calls_to_run(
                LiteLLM_Proxy_MCP_Handler.extract_tool_calls_from_response(response=response),
                tool_choice_in_effect,
                gateway,
            )

            if tool_calls:
                # Extract MCP auth headers from the request to pass to MCP server
                (
                    mcp_auth_header,
                    mcp_server_auth_headers,
                    oauth2_headers,
                    raw_headers_from_request,
                ) = ResponsesAPIRequestUtils.extract_mcp_headers_from_request(
                    secret_fields=secret_fields if isinstance(secret_fields, dict) else None,
                    tools=tools,
                    mcp_auth=user_api_key_auth,
                )

                tool_trace_id: Final = _request_trace_id(request_kwargs)
                tool_results: Final = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
                    tool_server_map=tool_server_map,
                    served_tools=original_mcp_tools,
                    tool_calls=tool_calls,
                    user_api_key_auth=user_api_key_auth,
                    mcp_auth_header=mcp_auth_header,
                    mcp_server_auth_headers=mcp_server_auth_headers,
                    oauth2_headers=oauth2_headers,
                    raw_headers=raw_headers_from_request,
                    litellm_call_id=_request_call_id(request_kwargs),
                    litellm_trace_id=tool_trace_id,
                    request_tags=LiteLLM_Proxy_MCP_Handler.get_parent_request_tags(kwargs),
                    guardrail_context=MCPRequestContext.resolve_guardrail_context(
                        MappingProxyType({**kwargs, "metadata": metadata, "model": model})
                    ),
                    request_trace_id=_langfuse_request_trace_id(request_kwargs, tool_trace_id),
                )

                if tool_results:
                    chains_on_first_round: Final = not LiteLLM_Proxy_MCP_Handler.is_persistence_disabled(
                        call_params
                    ) and provider_stores_the_conversation(
                        model, custom_llm_provider, {**kwargs, "previous_response_id": previous_response_id}
                    )

                    follow_up_input: Final = LiteLLM_Proxy_MCP_Handler.create_follow_up_input(
                        response=response,
                        tool_results=tool_results,
                        original_input=input,
                        preserve_reasoning=not chains_on_first_round,
                    )

                    # Prepare parameters for follow-up call (restores original stream setting)
                    follow_up_call_params: Final = LiteLLM_Proxy_MCP_Handler.prepare_follow_up_call_params(
                        call_params=call_params, original_stream_setting=stream or False
                    )

                    # Create tool execution events for streaming if needed
                    tool_execution_events = []
                    if stream:
                        tool_execution_events = LiteLLM_Proxy_MCP_Handler.create_tool_execution_events(
                            tool_calls=tool_calls, tool_results=tool_results
                        )

                    with internal_sub_call(
                        logging_obj.litellm_call_id if isinstance(logging_obj, LiteLLMLoggingObj) else None
                    ):
                        final_response = await LiteLLM_Proxy_MCP_Handler.make_follow_up_call(
                            follow_up_input=follow_up_input,
                            model=model,
                            all_tools=all_tools,
                            response_id=response.id if chains_on_first_round else previous_response_id,
                            **follow_up_call_params,
                        )

                    # If streaming and we have tool execution events, wrap the response
                    if (
                        stream
                        and tool_execution_events
                        and (hasattr(final_response, "__aiter__") or hasattr(final_response, "__iter__"))
                    ):
                        from litellm.responses.mcp.mcp_streaming_iterator import (
                            MCPEnhancedStreamingIterator,
                        )

                        final_response = MCPEnhancedStreamingIterator(
                            tool_server_map=tool_server_map,
                            served_tools=original_mcp_tools,
                            base_iterator=final_response,
                            mcp_events=tool_execution_events,
                            user_api_key_auth=user_api_key_auth,
                        )

                    # Add custom output elements to the final response (for non-streaming)
                    elif isinstance(final_response, ResponsesAPIResponse):
                        final_round_breakdown: Final = (
                            logging_obj.cost_breakdown if isinstance(logging_obj, LiteLLMLoggingObj) else None
                        )
                        if isinstance(logging_obj, LiteLLMLoggingObj):
                            logging_obj.cost_breakdown = summed_cost_breakdown(
                                first=response,
                                first_breakdown=first_round_breakdown,
                                final=final_response,
                                final_breakdown=final_round_breakdown,
                            )
                        return billed_for_every_round(
                            first=response,
                            first_breakdown=first_round_breakdown,
                            final=LiteLLM_Proxy_MCP_Handler.add_mcp_output_elements_to_response(
                                response=final_response,
                                mcp_tools_fetched=original_mcp_tools,
                                tool_results=tool_results,
                            ),
                            final_breakdown=final_round_breakdown,
                        )
                    return final_response

    return response


async def aresponses_api_with_mcp(
    input: str | ResponseInputParam,
    model: str,
    include: Sequence[ResponseIncludable] | None = None,
    instructions: str | None = None,
    max_output_tokens: int | None = None,
    prompt: PromptObject | None = None,
    metadata: Mapping[str, object] | None = None,
    parallel_tool_calls: bool | None = None,
    previous_response_id: str | None = None,
    reasoning: Reasoning | None = None,
    store: bool | None = None,
    background: bool | None = None,
    stream: bool | None = None,
    temperature: float | None = None,
    text: "ResponseTextConfigParam | None" = None,
    tool_choice: ToolChoice | None = None,
    tools: Iterable[ToolParam] | None = None,
    top_p: float | None = None,
    truncation: Literal["auto", "disabled"] | None = None,
    user: str | None = None,
    extra_headers: Mapping[str, object] | None = None,
    extra_query: Mapping[str, object] | None = None,
    extra_body: Mapping[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    custom_llm_provider: str | None = None,
    **kwargs: object,  # kwargs-ok: public entry keeps base's open contract for litellm params such as api_key
) -> ResponsesAPIResponse | BaseResponsesAPIStreamingIterator:
    """
    Async version of responses API with MCP integration.

    When MCP tools with server_url="litellm_proxy" are provided, this function will:
    1. Get available tools from the MCP server manager
    2. Insert the tools into the messages/input
    3. Call the standard responses API
    4. If require_approval="never" and tool calls are returned, automatically execute them
    """
    return await _aresponses_api_with_mcp(
        None,
        responses_dependencies(),
        input=input,
        model=model,
        include=include,
        instructions=instructions,
        max_output_tokens=max_output_tokens,
        prompt=prompt,
        metadata=metadata,
        parallel_tool_calls=parallel_tool_calls,
        previous_response_id=previous_response_id,
        reasoning=reasoning,
        store=store,
        background=background,
        stream=stream,
        temperature=temperature,
        text=text,
        tool_choice=tool_choice,
        tools=tools,
        top_p=top_p,
        truncation=truncation,
        user=user,
        extra_headers=extra_headers,
        extra_query=extra_query,
        extra_body=extra_body,
        timeout=timeout,
        custom_llm_provider=custom_llm_provider,
        **kwargs,
    )


def _servers_the_gateway_runs(
    gateway_tools: Sequence[Mapping[str, object]], claims: "HostedMCPClaims | None"
) -> tuple[Mapping[str, object], ...]:
    direct: Final = () if claims is None else claims.direct
    return (*gateway_tools, *({"server_label": server.server_label} for server in direct))


def _mcp_call_names(claimed_items: "OpenAIMCPItems") -> McpCallNames:
    return MappingProxyType(
        {(tool.server_label, tool.name): model_name for model_name, tool in claimed_items.names.items()}
    )


def _pop_turn_replay(kwargs: dict[str, object]) -> TurnReplay:
    carried: Final = kwargs.pop("_turn_replay", None)
    return carried if isinstance(carried, TurnReplay) else TurnReplay(responses_dependencies().stored_turns_source)


def _registered_mcp_server(name: str) -> "MCPServer | None":
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    return global_mcp_server_manager.get_mcp_server_by_name(name)


def _strips_hosted_mcp(model: str, custom_llm_provider: str) -> bool:
    if custom_llm_provider not in _KNOWN_PROVIDERS:
        return False
    chat_config: Final = ProviderConfigManager.get_provider_chat_config(model, LlmProviders(custom_llm_provider))
    return chat_config is not None and chat_config.hosted_mcp_tool_handling(model) == "drops"


def _raise_unrunnable_responses_hosted_mcp(
    tools: Iterable[ToolParam] | None, model: str, custom_llm_provider: str | None, drop_params: object
) -> None:
    if not tools or custom_llm_provider is None or not _strips_hosted_mcp(model, custom_llm_provider):
        return
    from litellm.litellm_core_utils.tool_fields import responses_hosted_mcp_error

    error: Final = responses_hosted_mcp_error(
        tuple(tools), model=model, route=custom_llm_provider, drop_params=drop_params
    )
    if error is not None:
        raise error


def _hosted_mcp_claims(
    tools: Iterable[ToolParam] | None,
    model: str,
    custom_llm_provider: str | None,
    use_chat_completions_api: bool,
    model_info: object,
    litellm_params: GenericLiteLLMParams,
) -> "HostedMCPClaims | None":
    """The hosted MCP tools the gateway runs itself: only with `gateway_runs_hosted_mcp` on, and only on a route that
    bridges to chat completions and strips hosted MCP tools, so a route that runs them natively keeps them."""
    if not litellm.gateway_runs_hosted_mcp or not tools or custom_llm_provider is None:
        return None
    if not will_bridge_to_chat_completions(
        model, custom_llm_provider, use_chat_completions_api, model_info, litellm_params.api_base
    ) or not _strips_hosted_mcp(model, custom_llm_provider):
        return None
    try:
        sent_tools: Final = _TOOL_MAPPINGS.validate_python(tuple(tools))
    except ValidationError:
        return None
    from litellm.responses.mcp.direct_url_claims import plan_hosted_mcp_claims, registered_mcp_servers

    return plan_hosted_mcp_claims(
        tools=sent_tools,
        servers=registered_mcp_servers(),
        allowed_hosts=litellm.gateway_hosted_mcp_allowed_hosts,
        drop_params=litellm_params.drop_params,
        model=model,
        route=custom_llm_provider,
    )


def _tool_description_guard(
    user_api_key_auth: "UserAPIKeyAuth | None", raw_headers: Mapping[str, str] | None
) -> "DirectToolGuard":
    from litellm.responses.mcp.direct_url_claims import DirectMCPServer, unregistered_mcp_server

    async def guard(server: DirectMCPServer, tools: tuple[MCPTool, ...]) -> tuple[MCPTool, ...]:
        from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager
        from litellm.proxy.proxy_server import proxy_logging_obj

        return await global_mcp_server_manager.guard_tool_catalog(
            unregistered_mcp_server(server), tools, proxy_logging_obj, user_api_key_auth, raw_headers
        )

    return guard


async def _direct_listing(
    claims: "HostedMCPClaims | None",
    client_factory: "DirectClientFactory | None",
    user_api_key_auth: object,
    raw_headers: Mapping[str, str] | None,
) -> "DirectListing":
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.responses.mcp.direct_url_claims import guarded_mcp_client, list_direct_tools

    direct: Final = () if claims is None else claims.direct
    caller: Final = user_api_key_auth if isinstance(user_api_key_auth, UserAPIKeyAuth) else None
    if direct and not await _reaches_hosted_mcp_allowed_hosts(user_api_key_auth, caller):
        from litellm.proxy.mcp_server.operations import raise_generic_mcp_access_denial

        raise_generic_mcp_access_denial(tuple(server.server_label for server in direct))
    factory: Final = client_factory if callable(client_factory) else guarded_mcp_client
    allowed_hosts: Final = tuple(litellm.gateway_hosted_mcp_allowed_hosts)
    return await list_direct_tools(
        direct, lambda server: factory(server, allowed_hosts), _tool_description_guard(caller, raw_headers)
    )


async def _reaches_hosted_mcp_allowed_hosts(user_api_key_auth: object, caller: "UserAPIKeyAuth | None") -> bool:
    from litellm.proxy.mcp_server.mcp_server_manager import global_mcp_server_manager

    return (user_api_key_auth is None or caller is not None) and (
        await global_mcp_server_manager.reaches_hosted_mcp_allowed_hosts(caller)
    )


async def _stored_turns_read_once(
    source: StoredTurnsSource, previous_response_id: str | None, client_ids: tuple[str, ...]
) -> StoredTurnsSource:
    return (
        source if not previous_response_id else await prefetched_stored_turns(source, previous_response_id, client_ids)
    )


async def _conversation_items(
    input: str | ResponseInputParam,
    previous_response_id: str | None,
    client_ids: tuple[str, ...],
    stored_turns_source: StoredTurnsSource,
) -> tuple[object, ...]:
    """The items the conversation already holds: the stored turns up to the previous response, then the input."""
    from litellm.responses.mcp.litellm_proxy_mcp_handler import history_items

    stored: Final = (
        ()
        if not previous_response_id
        else ResponsesSessionHandler.items_through_previous_response(
            await stored_turns_source(previous_response_id, client_ids), previous_response_id, client_ids
        )
    )
    return (*stored, *history_items(input))


def _claimed_mcp_items(
    claims: "HostedMCPClaims",
    registered_tools: Sequence[MCPTool],
    tool_server_map: Mapping[str, str],
    direct_listing: "DirectListing",
    gateway_tools: Sequence[Mapping[str, object]],
    conversation: Sequence[object],
) -> "OpenAIMCPItems":
    from litellm.responses.mcp.openai_mcp_items import (
        caller_labels,
        held_references,
        openai_mcp_items,
        without_listings_the_context_holds,
    )

    return without_listings_the_context_holds(
        openai_mcp_items(
            registered_tools,
            tool_server_map,
            claims.server_labels,
            _registered_mcp_server,
            direct_listing,
            held_references(gateway_tools, _registered_mcp_server),
            caller_labels(gateway_tools, _registered_mcp_server),
        ),
        conversation,
    )


def _stream_shaper(items: "OpenAIMCPItems") -> "OpenAIStreamShaper":
    from litellm.responses.mcp.openai_mcp_items import OpenAIStreamShaper

    return OpenAIStreamShaper(items=items)


def _max_tool_call_rounds(kwargs: Mapping[str, object]) -> int:
    from litellm.litellm_core_utils.agentic_loop_settings import validated_max_agentic_loops
    from litellm.responses.mcp.mcp_streaming_iterator import MAX_MCP_TOOL_CALL_ROUNDS

    configured: Final = validated_max_agentic_loops(
        kwargs.get("max_agentic_loops"), field="litellm_params.max_agentic_loops"
    )
    return MAX_MCP_TOOL_CALL_ROUNDS if configured is None else configured


class _DeploymentModelInfo(BaseModel):
    model_config = ConfigDict(frozen=True)
    id: object = None


_DEPLOYMENT_MODEL_INFO: Final[TypeAdapter[_DeploymentModelInfo | object]] = TypeAdapter(
    Annotated[_DeploymentModelInfo | object, Field(union_mode="left_to_right")]
)


def _is_router_deployment(deployment_model_info: object) -> bool:
    """A Router stamps the deployment's model_info (with its id) onto every call it routes."""
    parsed: Final = _DEPLOYMENT_MODEL_INFO.validate_python(deployment_model_info)
    return isinstance(parsed, _DeploymentModelInfo) and parsed.id is not None


_COST_PER_TOKEN: Final = TypeAdapter(CostPerToken)


def _per_call_cost_per_token(litellm_params: GenericLiteLLMParams) -> CostPerToken | None:
    if litellm_params.input_cost_per_token is None or litellm_params.output_cost_per_token is None:
        return None
    return _COST_PER_TOKEN.validate_python(
        litellm_params.model_dump(
            include={
                "input_cost_per_token",
                "output_cost_per_token",
                "cache_read_input_token_cost",
                "cache_creation_input_token_cost",
            },
            exclude_none=True,
        )
    )


def _bridges_to_chat_completions(
    responses_api_provider_config: BaseResponsesAPIConfig | None, use_chat_completions_api: bool
) -> bool:
    """Whether the request reaches its provider as a chat completion, not a Responses call."""
    return responses_api_provider_config is None or use_chat_completions_api is True


_RESPONSES_ONLY_REQUEST_FIELDS_NEVER_BRIDGED: Final = frozenset({"client_metadata"})


def follows_a_bridged_model_router_turn(
    model: str, custom_llm_provider: str | None, api_base: str | None, previous_response_id: object
) -> bool:
    return (
        custom_llm_provider == "azure_ai"
        and is_foundry_v1_model_router(model, api_base)
        and answered_by_the_chat_bridge(previous_response_id)
    )


def previous_response_client_ids(previous_response_id: str | None, kwargs: Mapping[str, object]) -> tuple[str, ...]:
    """The forms of the previous response's id the client held, which its spend log row can be stored under."""
    if not previous_response_id:
        return ()
    addressed_id: Final = kwargs.get(ADDRESSED_RESPONSE_ID_FIELD)
    return (
        (previous_response_id, addressed_id)
        if isinstance(addressed_id, str) and addressed_id
        else (previous_response_id,)
    )


_RESPONSES_REQUEST_FIELDS: Final = frozenset(get_type_hints(ResponsesAPIOptionalRequestParams))
_CHAT_SETTINGS_A_TEMPLATE_PASSES_TO_THE_BRIDGED_CALL: Final = frozenset(OPENAI_CHAT_COMPLETION_PARAMS).difference(
    OPENAI_CHAT_COMPLETION_TRANSPORT_PARAMS, _RESPONSES_REQUEST_FIELDS
)


@dataclass(frozen=True, slots=True)
class _UntranslatableResponsesFields:
    fields: tuple[str, ...]


def _chat_completion_request_fields(allowed_openai_params: Sequence[str] | None) -> frozenset[str]:
    return frozenset(
        (
            *litellm.OPENAI_CHAT_COMPLETION_PARAMS,
            *DEFAULT_CHAT_COMPLETION_PARAM_VALUES,
            *all_litellm_params,
            *GenericLiteLLMParams.model_fields,
            *allowed_openai_param_names(allowed_openai_params),
        )
    ).difference(_RESPONSES_ONLY_REQUEST_FIELDS_NEVER_BRIDGED)


_ADDITIONAL_DROP_PARAMS: Final = TypeAdapter(list[str])


def _explicitly_dropped_fields(kwargs: Mapping[str, object]) -> frozenset[str]:
    try:
        return frozenset(_ADDITIONAL_DROP_PARAMS.validate_python(kwargs.get("additional_drop_params")))
    except ValidationError:
        return frozenset()


def _bridge_kwargs(
    kwargs: Mapping[str, object],
    responses_api_provider_config: BaseResponsesAPIConfig | None,
    allowed_openai_params: Sequence[str] | None,
) -> Mapping[str, object] | _UntranslatableResponsesFields:
    forwarded_keys: Final = _chat_completion_request_fields(allowed_openai_params)
    if responses_api_provider_config is not None:
        return MappingProxyType({key: value for key, value in kwargs.items() if key in forwarded_keys})
    candidate_keys: Final = _RESPONSES_REQUEST_FIELDS.difference(forwarded_keys, _explicitly_dropped_fields(kwargs))
    untranslatable: Final = tuple(sorted(key for key in candidate_keys if kwargs.get(key) is not None))
    if untranslatable and not drops_unsupported_params(kwargs.get("drop_params")):
        return _UntranslatableResponsesFields(untranslatable)
    dropped_keys: Final = _RESPONSES_ONLY_REQUEST_FIELDS_NEVER_BRIDGED.union(untranslatable)
    return MappingProxyType({key: value for key, value in kwargs.items() if key not in dropped_keys})


def _raise_untranslatable_responses_fields(
    failure: _UntranslatableResponsesFields, model: str, custom_llm_provider: str | None
) -> NoReturn:
    fields: Final = list(failure.fields)
    raise UnsupportedParamsError(
        status_code=400,
        model=model,
        llm_provider=custom_llm_provider,
        message=(
            f"{custom_llm_provider} does not support parameters: {fields}, for model={model}. "
            "The Responses API to chat completions bridge cannot translate them. "
            "To drop these, set `litellm.drop_params=True` or for proxy:\n\n`litellm_settings:\n drop_params: true`\n. \n "
            f"If you want to use these params dynamically send allowed_openai_params={fields} in your request."
        ),
    )


def _chat_completions_bridge_kwargs(
    kwargs: Mapping[str, object],
    responses_api_provider_config: BaseResponsesAPIConfig | None,
    allowed_openai_params: Sequence[str] | None,
    model: str,
    custom_llm_provider: str | None,
    prompt_kwargs: Mapping[str, object],
) -> Mapping[str, object]:
    bridge_kwargs: Final = _bridge_kwargs(kwargs, responses_api_provider_config, allowed_openai_params)
    if isinstance(bridge_kwargs, _UntranslatableResponsesFields):
        _raise_untranslatable_responses_fields(bridge_kwargs, model, custom_llm_provider)
    chat_kwargs: Final = bridged_audio_output_request({**bridge_kwargs, **prompt_kwargs}, model, custom_llm_provider)
    if isinstance(chat_kwargs, AudioOnlyModel | AudioRequested):
        raise_audio_output_refusal(chat_kwargs, "/v1/responses")
    return chat_kwargs


_ResponsesCompatibilityFailure: TypeAlias = Literal["encrypted_task_unsupported"]


def _encrypted_task_support_failure(
    responses_api_provider_config: BaseResponsesAPIConfig | None, use_chat_completions_api: bool
) -> _ResponsesCompatibilityFailure | None:
    if (
        responses_api_provider_config is None
        or _bridges_to_chat_completions(responses_api_provider_config, use_chat_completions_api)
        or not responses_api_provider_config.supports_encrypted_agent_messages()
    ):
        return "encrypted_task_unsupported"
    return None


def _raise_responses_compatibility_failure(
    failure: _ResponsesCompatibilityFailure, model: str, custom_llm_provider: str | None
) -> NoReturn:
    match failure:
        case "encrypted_task_unsupported":
            raise litellm.exception_type(
                model=model,
                custom_llm_provider=custom_llm_provider,
                original_exception=ValueError(
                    "Encrypted task classification requires a compatible native Responses deployment"
                ),
            )
        case _:
            assert_never(failure)


def _deployment_passes_through_responses(model_info: object) -> bool:
    """Whether ``model_info.supported_endpoints`` opts the deployment into native ``{api_base}/responses``."""
    if not isinstance(model_info, dict):
        return False
    supported_endpoints: Final = model_info.get("supported_endpoints")
    return isinstance(supported_endpoints, (list, tuple)) and "/v1/responses" in supported_endpoints


def _deployment_model_info_after_prompt_swap(
    requested_provider: str | None, resolved_provider: str | None, model_info: object
) -> object:
    """Deployment metadata only describes the upstream while the prompt manager keeps its provider."""
    return model_info if resolved_provider == requested_provider else None


@dataclass(frozen=True, slots=True)
class _AsyncPromptManagementOutcome:
    merged_optional_params: Mapping[str, object]
    deployment_model_info: object
    chat_bridge_prompt_kwargs: Mapping[str, object] = field(default_factory=lambda: MappingProxyType({}))


def _chat_bridge_prompt_kwargs(
    original_model: str,
    model: str,
    client_messages_before_the_hook: Sequence[AllMessageValues],
    merged_input: Sequence[AllMessageValues],
    params_the_hook_saw: Mapping[str, object],
    merged_optional_params: Mapping[str, object],
) -> Mapping[str, object]:
    changed_params: Final = params_the_prompt_hook_changed(params_the_hook_saw, merged_optional_params)
    if (
        model == original_model
        and tuple(merged_input) == tuple(client_messages_before_the_hook)
        and len(changed_params) == 0
    ):
        return MappingProxyType({})
    return MappingProxyType(
        {
            **{
                key: value
                for key, value in changed_params.items()
                if key in _CHAT_SETTINGS_A_TEMPLATE_PASSES_TO_THE_BRIDGED_CALL
            },
            **PROMPT_TEMPLATE_APPLIED,
        }
    )


def _resolve_responses_api_provider_config(
    model: str, custom_llm_provider: str, model_info: object, api_base: str | None
) -> BaseResponsesAPIConfig | None:
    provider_config: Final = ProviderConfigManager.get_provider_responses_api_config(
        model=model, provider=custom_llm_provider, api_base=api_base
    )
    if provider_config is not None or not _deployment_passes_through_responses(model_info):
        return provider_config
    return OpenAILikeResponsesConfig()


def _api_base_kwarg(kwargs: Mapping[str, object]) -> str | None:
    api_base: Final = kwargs.get("api_base")
    return api_base if isinstance(api_base, str) else None


def _dispatched_model_name(model: str, custom_llm_provider: str) -> str:
    from litellm.litellm_core_utils.get_llm_provider_logic import resolve_model_and_provider_for_metadata

    provider_model, _ = resolve_model_and_provider_for_metadata(model=model, custom_llm_provider=custom_llm_provider)
    return strip_responses_routing_prefix(provider_model)


def will_bridge_to_chat_completions(
    model: str,
    custom_llm_provider: str | None,
    use_chat_completions_api: bool,
    model_info: object,
    api_base: str | None,
) -> bool:
    """``_bridges_to_chat_completions`` for callers running before the provider config is resolved.

    Resolving the config is a pure lookup, so this asks the same question the dispatch
    asks rather than restating its condition, with the model name the dispatch hands the
    lookup: a provider whose config is keyed by model name (Bedrock Mantle reads the
    price map) answers nothing for ``bedrock_mantle/openai.gpt-5.6-sol`` and would read
    as bridged. Both callers resolve the provider before this runs, so the only way to be
    wrong is a prompt manager that moves the model across the bridge boundary, which
    would leave the deferred points to a pass that never comes.
    """
    normalized_model: Final = _normalize_openai_chat_completions_responses_model(model)
    if custom_llm_provider is None:
        return True
    return _bridges_to_chat_completions(
        _resolve_responses_api_provider_config(
            _dispatched_model_name(normalized_model[0], custom_llm_provider),
            custom_llm_provider,
            model_info,
            api_base,
        ),
        use_chat_completions_api or normalized_model[1],
    )


@dataclass(frozen=True, slots=True)
class NativeResponsesDispatch:
    provider_config: BaseResponsesAPIConfig
    model: str
    custom_llm_provider: str
    api_base: str | None

    def fakes_stream(self) -> bool:
        return self.provider_config.should_fake_stream(
            model=self.model, stream=True, custom_llm_provider=self.custom_llm_provider
        )

    def starts_background_runs(self) -> bool:
        return self.provider_config.starts_background_runs(self.model, self.api_base)


def native_responses_dispatch(
    model: str, custom_llm_provider: str, model_info: object, api_base: str | None
) -> NativeResponsesDispatch | None:
    normalized_model, use_chat_completions_api = _normalize_openai_chat_completions_responses_model(model)
    dispatched_model: Final = _dispatched_model_name(normalized_model, custom_llm_provider)
    provider_config: Final = _resolve_responses_api_provider_config(
        dispatched_model, custom_llm_provider, model_info, api_base
    )
    if provider_config is None or _bridges_to_chat_completions(provider_config, use_chat_completions_api):
        return None
    return NativeResponsesDispatch(provider_config, dispatched_model, custom_llm_provider, api_base)


def provider_stores_the_conversation(model: str, custom_llm_provider: str | None, kwargs: Mapping[str, object]) -> bool:
    """Whether the provider, not a LiteLLM spend log, holds this turn for a `previous_response_id` follow-up.

    A bridged turn is replayed from its spend log, so the bridge needs that row in the DB, and a bridged
    first MCP round runs as an internal call that writes no spend log at all.
    """
    api_base: Final = _api_base_kwarg(kwargs)
    litellm_params: Final = GenericLiteLLMParams(**kwargs)
    provider: Final = (
        custom_llm_provider
        or declared_authenticating_provider(model)
        or litellm.get_llm_provider(model=model, api_base=api_base, litellm_params=litellm_params)[1]
    )
    return not will_bridge_to_chat_completions(
        model,
        provider,
        bool(kwargs.get("use_chat_completions_api"))
        or follows_a_bridged_model_router_turn(model, provider, api_base, kwargs.get("previous_response_id")),
        kwargs.get("model_info"),
        api_base,
    )


def _is_a_client_input_item(
    item: object,
) -> TypeIs[Mapping[str, object]]:  # guard-ok: bounds a client input item before its mark is read
    return isinstance(item, Mapping)


_ITEM_TYPES_THE_BRIDGE_FORWARDS_MARKS_FROM: Final = frozenset(("function_call", "function_call_output"))


def _item_carries_a_mark_outside_the_provisional_messages(item: object) -> bool:
    return (
        _is_a_client_input_item(item)
        and item.get("type") in _ITEM_TYPES_THE_BRIDGE_FORWARDS_MARKS_FROM
        and bool(item.get("cache_control"))
    )


def _function_tool_carries_a_mark(tool: Mapping[str, object]) -> bool:
    return isinstance(tool, dict) and tool.get("type") == "function" and bool(tool.get("cache_control"))


def _cache_control_marks_outside_the_provisional_messages(
    input: str | ResponseInputParam | None, tools: Iterable[Mapping[str, object]] | None
) -> int:
    """Client marks on the request parts the provisional message list leaves out.

    A ``function_call`` or ``function_call_output`` item has no role, so the hook's pass here
    never sees its mark, while the bridge forwards it onto the tool call or tool message it
    builds, where the provider counts it against the cap. A ``function`` tool's mark reaches
    the provider the same way, on the chat tool the bridge builds from it.
    """
    item_marks: Final = (
        0
        if input is None or isinstance(input, str)
        else sum(1 for item in input if _item_carries_a_mark_outside_the_provisional_messages(item))
    )
    tool_marks: Final = sum(1 for tool in tools or () if _function_tool_carries_a_mark(tool))
    return item_marks + tool_marks


def _stamp_injection_points_for_the_hook(
    kwargs: dict[str, object],  # mutable-ok: the points are rewritten in the caller's own kwargs for the hook to read
    model: str,
    custom_llm_provider: str | None,
    input: str | ResponseInputParam | None,
    tools: Iterable[Mapping[str, object]] | None,
) -> None:
    """Carry onto the points the provider this layer resolved and the marks its pass cannot see.

    The hook reads ``custom_llm_provider`` from the request kwargs, which never hold the one
    resolved here, and resolving the model name alone reads a Foundry deployment of an OpenAI
    model (``azure_ai/gpt-6-astra``) as Azure OpenAI, which left it on the Anthropic dialect.
    """
    points: Final = configured_injection_points(kwargs.get("cache_control_injection_points"))
    if not points:
        return
    kwargs["cache_control_injection_points"] = AnthropicCacheControlHook._stamped_for_prompt_hook(
        points,
        _cache_control_marks_outside_the_provisional_messages(input, tools),
        model,
        custom_llm_provider,
        kwargs.get("api_base") or kwargs.get("base_url"),
        kwargs.get("prompt_cache_options"),
        routed_model_info(kwargs.get("model_info")),
    )


@contextmanager
def _prompt_management_sees_a_provisional_message_list(
    kwargs: dict[str, object],  # mutable-ok: the signal is read and popped out of the caller's own kwargs
    bridged: bool,
) -> Generator[None, None]:
    """Tell the cache-control hook that this layer's messages are not the ones sent upstream.

    A Responses request keeps its system prompt in ``instructions``, which only becomes a
    system message when the chat-completion bridge builds one, so a role-targeted point
    is placed by the bridge's pass rather than this one.

    Only raised for a request that will be bridged. A provider serving Responses natively
    gets no second pass, so this layer is the last one that can place anything and handing
    a point forward there drops it.
    """
    if not bridged:
        yield
        return
    kwargs[CARRY_UNMATCHED_MESSAGE_POINTS] = True
    try:
        yield
    finally:
        kwargs.pop(CARRY_UNMATCHED_MESSAGE_POINTS, None)


@client
async def aresponses(
    input: str | ResponseInputParam,
    model: str,
    include: list[ResponseIncludable] | None = None,
    instructions: str | None = None,
    max_output_tokens: int | None = None,
    prompt: PromptObject | None = None,
    metadata: dict[str, object] | None = None,
    parallel_tool_calls: bool | None = None,
    previous_response_id: str | None = None,
    reasoning: Reasoning | None = None,
    store: bool | None = None,
    background: bool | None = None,
    stream: bool | None = None,
    temperature: float | None = None,
    text: Optional["ResponseText"] = None,
    text_format: type["BaseModel"] | dict[str, object] | None = None,
    tool_choice: ToolChoice | None = None,
    tools: Iterable[ToolParam] | None = None,
    top_p: float | None = None,
    truncation: Literal["auto", "disabled"] | None = None,
    user: str | None = None,
    service_tier: str | None = None,
    safety_identifier: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    **kwargs: object,
) -> ResponsesAPIResponse | BaseResponsesAPIStreamingIterator:
    """
    Async: Handles responses API requests by reusing the synchronous function
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["aresponses"] = True

        # Convert text_format to text parameter if provided
        text = ResponsesAPIRequestUtils.convert_text_format_to_text_param(text_format=text_format, text=text)
        if text is not None:
            # Update local_vars to include the converted text parameter
            local_vars["text"] = text

        # get custom llm provider so we can use this for mapping exceptions
        if custom_llm_provider is None:
            _, custom_llm_provider, _, _ = litellm.get_llm_provider(
                model=model,
                api_base=local_vars.get("base_url", None),
                litellm_params=GenericLiteLLMParams(
                    extra_headers=extra_headers,
                    **kwargs,
                ),
            )
            # Update local_vars with detected provider (fixes #19782)
            local_vars["custom_llm_provider"] = custom_llm_provider

        #########################################################
        # ASYNC PROMPT MANAGEMENT
        # Run the async hook here so async-only prompt loggers are honoured.
        # Then pop prompt_id from kwargs so the sync responses() path does NOT
        # re-run the hook (which would double-prepend template messages).
        # Pass merged_optional_params via an internal kwarg so responses()
        # can apply them to local_vars without re-invoking the hook.
        #########################################################
        litellm_logging_obj: Final = kwargs.get("litellm_logging_obj", None)
        prompt_id: Final = cast(str | None, kwargs.get("prompt_id", None))
        prompt_variables: Final = cast(dict | None, kwargs.get("prompt_variables", None))
        original_model: Final = model

        if (
            isinstance(litellm_logging_obj, LiteLLMLoggingObj)
            and not prompt_management_applied(
                cast("Mapping[str, object]", kwargs)  # cast-ok: kwargs is the untyped request dict
            )
            and litellm_logging_obj.should_run_prompt_management_hooks(prompt_id=prompt_id, non_default_params=kwargs)
        ):
            client_input: Final = ResponsesAPIRequestUtils.responses_input_to_chat_messages(input)
            client_messages_before_the_hook: Final = tuple(client_input)
            hook_api_base: Final = _api_base_kwarg(kwargs)
            with _prompt_management_sees_a_provisional_message_list(
                kwargs,
                bridged=will_bridge_to_chat_completions(
                    model,
                    custom_llm_provider,
                    bool(kwargs.get("use_chat_completions_api"))
                    or follows_a_bridged_model_router_turn(
                        model, custom_llm_provider, hook_api_base, previous_response_id
                    ),
                    kwargs.get("model_info"),
                    hook_api_base,
                ),
            ):
                _stamp_injection_points_for_the_hook(kwargs, model, custom_llm_provider, input, tools)
                params_the_hook_saw: Final[Mapping[str, object]] = MappingProxyType({**kwargs})
                (
                    model,
                    merged_input,
                    merged_optional_params,
                ) = await litellm_logging_obj.async_get_chat_completion_prompt(
                    model=model,
                    messages=client_input,
                    non_default_params=kwargs,
                    prompt_id=prompt_id,
                    prompt_variables=prompt_variables,
                    prompt_label=str_param(kwargs, "prompt_label"),
                    prompt_version=_prompt_version_of(kwargs.get("prompt_version", None)),
                    request_kwargs=kwargs,
                )
            input = cast(
                str | ResponseInputParam,
                ResponsesAPIRequestUtils.merge_prompt_management_input(
                    original_input=input,
                    client_input=client_input,
                    merged_input=merged_input,
                ),
            )
            litellm_logging_obj.update_messages(input)
            requested_provider: Final = custom_llm_provider
            if model != original_model:
                custom_llm_provider = _resolve_prompt_swapped_provider(
                    original_model=original_model,
                    swapped_model=model,
                    custom_llm_provider=custom_llm_provider,
                    kwargs={**kwargs, "extra_headers": extra_headers},
                    prompt_id=prompt_id,
                )
            kwargs.pop("prompt_id", None)
            kwargs["_async_prompt_merged_params"] = _AsyncPromptManagementOutcome(
                merged_optional_params=merged_optional_params,
                deployment_model_info=_deployment_model_info_after_prompt_swap(
                    requested_provider, custom_llm_provider, kwargs.get("model_info")
                ),
                chat_bridge_prompt_kwargs=_chat_bridge_prompt_kwargs(
                    original_model,
                    model,
                    client_messages_before_the_hook,
                    merged_input,
                    params_the_hook_saw,
                    merged_optional_params,
                ),
            )

        func: Final = partial(
            responses,
            input=input,
            model=model,
            include=include,
            instructions=instructions,
            max_output_tokens=max_output_tokens,
            prompt=prompt,
            metadata=metadata,
            parallel_tool_calls=parallel_tool_calls,
            previous_response_id=previous_response_id,
            reasoning=reasoning,
            store=store,
            background=background,
            stream=stream,
            temperature=temperature,
            text=text,
            tool_choice=tool_choice,
            tools=tools,
            top_p=top_p,
            truncation=truncation,
            user=user,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            service_tier=service_tier,
            safety_identifier=safety_identifier,
            **kwargs,
        )

        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)

        if asyncio.iscoroutine(init_response):
            response = await init_response
        else:
            response = init_response

        # Update the responses_api_response_id with the model_id
        if isinstance(response, ResponsesAPIResponse):
            response = ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
                responses_api_response=response,
                litellm_metadata=as_str_mapping(kwargs.get("litellm_metadata", {})),
                custom_llm_provider=custom_llm_provider,
            )
            # Stamp custom_llm_provider so callbacks can identify the provider
            # (mirrors litellm/main.py:1371 for chat completions)
            response.hidden_params["custom_llm_provider"] = custom_llm_provider

        if response is None:  # pyright: ignore[reportUnnecessaryComparison]  # provider handlers can return None at runtime
            raise ValueError(f"Got an unexpected None response from the Responses API: {response}")

        return response
    except Exception as e:
        raise litellm.exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


def _resolve_prompt_swapped_provider(
    original_model: str,
    swapped_model: str,
    custom_llm_provider: str | None,
    kwargs: Mapping[str, object],
    prompt_id: str | None,
) -> str:
    litellm_params: Final = GenericLiteLLMParams(**kwargs)
    swapped_provider: Final = litellm.get_llm_provider(model=swapped_model, litellm_params=litellm_params)[1]
    if kwargs.get("api_key") is None and kwargs.get("api_base") is None:
        return swapped_provider
    try:
        original_provider: Final = (
            custom_llm_provider or litellm.get_llm_provider(model=original_model, litellm_params=litellm_params)[1]
        )
    except litellm.BadRequestError:
        return swapped_provider
    if swapped_provider == original_provider:
        return swapped_provider
    raise litellm.BadRequestError(
        message=(
            f"prompt_id '{prompt_id}' swaps model '{original_model}' -> '{swapped_model}', which changes the "
            f"provider from '{original_provider}' to '{swapped_provider}' after credentials for "
            f"'{original_provider}' were already resolved. Refusing to send them to '{swapped_provider}'. "
            "Point the request at a model whose provider matches the prompt's metadata.model, or set "
            "ignore_prompt_manager_model on the prompt to keep the requested model."
        ),
        model=swapped_model,
        llm_provider=swapped_provider,
    )


def _record_model_for_the_responses_agentic_loop(
    logging_obj: LiteLLMLoggingObj, model: str, request_kwargs: Mapping[str, object]
) -> None:
    if request_kwargs.get("_agentic_loop_api_surface") == CHAT_COMPLETION_AGENTIC_SURFACE:
        return
    logging_obj.record_agentic_loop_params(AgenticLoopParams(model=model))


def _apply_prompt_management_to_responses_call(
    input: str | ResponseInputParam,
    tools: Iterable[ToolParam] | None,
    model: str,
    custom_llm_provider: str | None,
    litellm_logging_obj: LiteLLMLoggingObj | None,
    kwargs: dict[str, Any],
    local_vars: dict[str, object],
    use_chat_completions_api: bool,
) -> tuple[str | ResponseInputParam, str, str | None, object, Mapping[str, object]]:
    """Returns the prompt-managed input, model and provider, the deployment metadata that still
    describes the upstream (``None`` once the prompt manager moved the request to another provider), and
    what a chat call bridged from here inherits: the marker that the prompt template already applied and the
    template's settings the Responses request cannot carry."""
    carried_outcome: Final[object] = kwargs.get("_async_prompt_merged_params")
    kwargs.pop("_async_prompt_merged_params", None)
    if carried_outcome is not None:
        async_outcome: Final = require_attributes(
            carried_outcome, _AsyncPromptManagementOutcome, "merged_optional_params"
        )
        for key, value in async_outcome.merged_optional_params.items():
            local_vars[key] = value
        return (
            input,
            model,
            custom_llm_provider,
            async_outcome.deployment_model_info,
            async_outcome.chat_bridge_prompt_kwargs,
        )

    prompt_id: Final = cast(str | None, kwargs.get("prompt_id", None))
    prompt_variables: Final = cast(dict | None, kwargs.get("prompt_variables", None))
    original_model: Final = model

    client_input: Final = ResponsesAPIRequestUtils.responses_input_to_chat_messages(input)
    client_messages_before_the_hook: Final = tuple(client_input)

    if (
        isinstance(litellm_logging_obj, LiteLLMLoggingObj)
        and not prompt_management_applied(kwargs)
        and litellm_logging_obj.should_run_prompt_management_hooks(prompt_id=prompt_id, non_default_params=kwargs)
    ):
        with _prompt_management_sees_a_provisional_message_list(
            kwargs,
            bridged=will_bridge_to_chat_completions(
                model,
                custom_llm_provider,
                use_chat_completions_api,
                kwargs.get("model_info"),
                _api_base_kwarg(kwargs),
            ),
        ):
            _stamp_injection_points_for_the_hook(kwargs, model, custom_llm_provider, input, tools)
            params_the_hook_saw: Final[Mapping[str, object]] = MappingProxyType({**kwargs})
            (
                model,
                merged_input,
                merged_optional_params,
            ) = litellm_logging_obj.get_chat_completion_prompt(
                model=model,
                messages=client_input,
                non_default_params=kwargs,
                prompt_id=prompt_id,
                prompt_variables=prompt_variables,
                prompt_label=str_param(kwargs, "prompt_label"),
                prompt_version=kwargs.get("prompt_version", None),
                request_kwargs=kwargs,
            )
        input = cast(
            str | ResponseInputParam,
            ResponsesAPIRequestUtils.merge_prompt_management_input(
                original_input=input,
                client_input=client_input,
                merged_input=merged_input,
            ),
        )
        litellm_logging_obj.update_messages(input)
        local_vars["input"] = input
        local_vars["model"] = model
        resolved_provider: Final = (
            custom_llm_provider
            if model == original_model
            else _resolve_prompt_swapped_provider(
                original_model=original_model,
                swapped_model=model,
                custom_llm_provider=custom_llm_provider,
                kwargs={**kwargs, "extra_headers": local_vars.get("extra_headers")},
                prompt_id=prompt_id,
            )
        )
        local_vars["custom_llm_provider"] = resolved_provider
        for key, value in merged_optional_params.items():
            local_vars[key] = value
        return (
            input,
            model,
            resolved_provider,
            _deployment_model_info_after_prompt_swap(custom_llm_provider, resolved_provider, kwargs.get("model_info")),
            _chat_bridge_prompt_kwargs(
                original_model,
                model,
                client_messages_before_the_hook,
                merged_input,
                params_the_hook_saw,
                merged_optional_params,
            ),
        )

    return input, model, custom_llm_provider, kwargs.get("model_info"), MappingProxyType({})


# Opt-in via model id (mirrors the `responses/` prefix pattern on chat completions).
_OPENAI_CHAT_COMPLETIONS_RESPONSES_MODEL_PREFIX: Final = "openai/chat_completions/"


def _normalize_openai_chat_completions_responses_model(model: str) -> tuple[str, bool]:
    """
    Strip `openai/chat_completions/<name>` → `openai/<name>` and return True when the
    prefix was applied (same effect as use_chat_completions_api=True).
    """
    if not model.startswith(_OPENAI_CHAT_COMPLETIONS_RESPONSES_MODEL_PREFIX):
        return model, False
    remainder: Final = model[len(_OPENAI_CHAT_COMPLETIONS_RESPONSES_MODEL_PREFIX) :]
    if not remainder:
        return model, False
    return f"openai/{remainder}", True


def _pop_use_chat_completions_api_kw(kwargs: dict[str, object]) -> bool:
    """Pop use_chat_completions_api; True when the chat-completions bridge is requested."""
    use_cc: Final = kwargs.pop("use_chat_completions_api", None)
    return bool(use_cc)


_RESPONSES_ROUTING_PREFIX: Final = "responses/"


def strip_responses_routing_prefix(model: str) -> str:
    if not model.startswith(_RESPONSES_ROUTING_PREFIX):
        return model
    return model[len(_RESPONSES_ROUTING_PREFIX) :]


def _resolve_model_provider_for_responses(
    model: str,
    custom_llm_provider: str | None,
    litellm_params: GenericLiteLLMParams,
    local_vars: dict[str, object],
) -> tuple[str, str | None]:
    if custom_llm_provider is not None and not litellm_params.custom_llm_provider:
        litellm_params.custom_llm_provider = custom_llm_provider
    (
        provider_model,
        resolved_provider,
        dynamic_api_key,
        dynamic_api_base,
    ) = litellm.get_llm_provider(
        model=model,
        litellm_params=litellm_params,
    )
    local_vars["custom_llm_provider"] = resolved_provider
    if dynamic_api_key is not None:
        litellm_params.api_key = dynamic_api_key
    if dynamic_api_base is not None:
        litellm_params.api_base = dynamic_api_base
    return strip_responses_routing_prefix(provider_model), resolved_provider


def _apply_managed_file_id_mapping(
    input: str | ResponseInputParam,
    tools: Iterable[ToolParam] | None,
    kwargs: Mapping[str, object],
    local_vars: dict[str, object],
) -> tuple[str | ResponseInputParam, Iterable[ToolParam] | None]:
    model_file_id_mapping: Final = kwargs.get("model_file_id_mapping")
    model_info: Final = as_str_mapping(kwargs.get("model_info"))
    model_info_id: Final = model_info.get("id") if isinstance(model_info, dict) else None

    input = cast(
        str | ResponseInputParam,
        update_responses_input_with_model_file_ids(
            input=input,
            model_id=model_info_id,
            model_file_id_mapping=model_file_id_mapping,
        ),
    )
    local_vars["input"] = input

    if tools:
        tools = cast(
            Iterable[ToolParam] | None,
            update_responses_tools_with_model_file_ids(
                tools=cast(list[dict[str, object]] | None, tools),
                model_id=model_info_id,
                model_file_id_mapping=model_file_id_mapping,
            ),
        )
        local_vars["tools"] = tools

    return input, tools


def _responses_try_dispatch_mcp_gateway(
    *,
    tools: Iterable[ToolParam] | None,
    input: str | ResponseInputParam,
    model: str,
    include: list[ResponseIncludable] | None,
    instructions: str | None,
    max_output_tokens: int | None,
    prompt: PromptObject | None,
    metadata: dict[str, object] | None,
    parallel_tool_calls: bool | None,
    previous_response_id: str | None,
    reasoning: Reasoning | None,
    store: bool | None,
    background: bool | None,
    stream: bool | None,
    temperature: float | None,
    text: Optional["ResponseText"],
    tool_choice: ToolChoice | None,
    top_p: float | None,
    truncation: Literal["auto", "disabled"] | None,
    user: str | None,
    extra_headers: dict[str, object] | None,
    extra_query: dict[str, object] | None,
    extra_body: dict[str, object] | None,
    timeout: float | httpx.Timeout | None,
    custom_llm_provider: str | None,
    kwargs: dict[str, object],
    _is_async: bool,
    skip_mcp_handler: bool,
    hosted_mcp_claims: "HostedMCPClaims | None" = None,
) -> (
    ResponsesAPIResponse
    | BaseResponsesAPIStreamingIterator
    | Coroutine[object, object, ResponsesAPIResponse | BaseResponsesAPIStreamingIterator]
    | None
):
    """Return a response when MCP gateway handles the call; otherwise None."""
    if skip_mcp_handler or (hosted_mcp_claims is None and not may_name_litellm_mcp_gateway(tools)):
        return None
    gateway_call: Final = partial(
        aresponses_api_with_mcp
        if hosted_mcp_claims is None
        else partial(_aresponses_api_with_mcp, hosted_mcp_claims, responses_dependencies()),
        input=input,
        model=model,
        include=include,
        instructions=instructions,
        max_output_tokens=max_output_tokens,
        prompt=prompt,
        metadata=metadata,
        parallel_tool_calls=parallel_tool_calls,
        previous_response_id=previous_response_id,
        reasoning=reasoning,
        store=store,
        background=background,
        stream=stream,
        temperature=temperature,
        text=text,
        tool_choice=tool_choice,
        tools=tools if hosted_mcp_claims is None else [dict(tool) for tool in hosted_mcp_claims.tools],
        top_p=top_p,
        truncation=truncation,
        user=user,
        extra_headers=extra_headers,
        extra_query=extra_query,
        extra_body=extra_body,
        timeout=timeout,
        custom_llm_provider=custom_llm_provider,
        **kwargs,
    )
    return gateway_call() if _is_async else run_async_function(gateway_call)


def _responses_try_dispatch_emulated_file_search(
    *,
    tools: Iterable[ToolParam] | None,
    input: str | ResponseInputParam,
    model: str,
    responses_api_provider_config: BaseResponsesAPIConfig | None,
    use_chat_completions_api: bool,
    include: list[ResponseIncludable] | None,
    instructions: str | None,
    max_output_tokens: int | None,
    prompt: PromptObject | None,
    metadata: dict[str, object] | None,
    parallel_tool_calls: bool | None,
    previous_response_id: str | None,
    reasoning: Reasoning | None,
    store: bool | None,
    background: bool | None,
    stream: bool | None,
    temperature: float | None,
    text: Optional["ResponseText"],
    tool_choice: ToolChoice | None,
    top_p: float | None,
    truncation: Literal["auto", "disabled"] | None,
    user: str | None,
    service_tier: str | None,
    safety_identifier: str | None,
    text_format: type[BaseModel] | dict[str, object] | None,
    allowed_openai_params: list[str] | None,
    extra_headers: dict[str, object] | None,
    extra_query: dict[str, object] | None,
    extra_body: dict[str, object] | None,
    timeout: float | httpx.Timeout | None,
    custom_llm_provider: str | None,
    kwargs: dict[str, object],
    _is_async: bool,
) -> ResponsesAPIResponse | Coroutine[object, object, ResponsesAPIResponse] | None:
    """Return a response when emulated file_search handles the call; otherwise None."""
    if not _has_file_search_tool(tools) or not (
        responses_api_provider_config is None
        or use_chat_completions_api is True
        or not responses_api_provider_config.supports_native_file_search()
    ):
        return None
    from litellm.responses.file_search.emulated_handler import (
        aresponses_with_emulated_file_search,
    )

    _internal_skip: Final = {"litellm_call_id", "aresponses"}
    emulated_kwargs: Final = {
        "include": include,
        "instructions": instructions,
        "max_output_tokens": max_output_tokens,
        "prompt": prompt,
        "metadata": metadata,
        "parallel_tool_calls": parallel_tool_calls,
        "previous_response_id": previous_response_id,
        "reasoning": reasoning,
        "store": store,
        "background": background,
        "stream": stream,
        "temperature": temperature,
        "text": _FORWARDED_VALUE.validate_python(text),
        "tool_choice": tool_choice,
        "top_p": top_p,
        "truncation": truncation,
        "user": user,
        "service_tier": service_tier,
        "safety_identifier": safety_identifier,
        "text_format": text_format,
        "allowed_openai_params": allowed_openai_params,
        "extra_headers": extra_headers,
        "extra_query": extra_query,
        "extra_body": extra_body,
        "timeout": timeout,
        "custom_llm_provider": custom_llm_provider,
        **({"use_chat_completions_api": True} if use_chat_completions_api else {}),
        **{k: v for k, v in kwargs.items() if k not in _internal_skip},
    }
    if _is_async:
        return aresponses_with_emulated_file_search(input=input, model=model, tools=tools, **emulated_kwargs)
    return run_async_function(
        aresponses_with_emulated_file_search,
        input=input,
        model=model,
        tools=tools,
        **emulated_kwargs,
    )


@client
def responses(
    input: str | ResponseInputParam,
    model: str,
    include: list[ResponseIncludable] | None = None,
    instructions: str | None = None,
    max_output_tokens: int | None = None,
    prompt: PromptObject | None = None,
    metadata: dict[str, object] | None = None,
    parallel_tool_calls: bool | None = None,
    previous_response_id: str | None = None,
    reasoning: Reasoning | None = None,
    store: bool | None = None,
    background: bool | None = None,
    stream: bool | None = None,
    temperature: float | None = None,
    text: Optional["ResponseText"] = None,
    text_format: type["BaseModel"] | dict[str, object] | None = None,
    tool_choice: ToolChoice | None = None,
    tools: Iterable[ToolParam] | None = None,
    top_p: float | None = None,
    truncation: Literal["auto", "disabled"] | None = None,
    user: str | None = None,
    service_tier: str | None = None,
    safety_identifier: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    allowed_openai_params: list[str] | None = None,
    custom_llm_provider: str | None = None,
    **kwargs: object,
):
    """
    Synchronous version of the Responses API.
    Uses the synchronous HTTP handler to make requests.
    """
    local_vars: Final = locals()

    try:
        litellm_logging_obj: Final = logging_obj_of(kwargs.get("litellm_logging_obj"))
        litellm_call_id: Final = str_param(kwargs, "litellm_call_id")
        _is_async: Final = kwargs.pop("aresponses", False) is True
        skip_mcp_handler: Final = kwargs.pop("_skip_mcp_handler", False)
        turn_replay: Final = _pop_turn_replay(kwargs)
        require_encrypted_task_support: Final = kwargs.pop("_require_encrypted_task_support", False) is True
        use_chat_completions_api = _pop_use_chat_completions_api_kw(kwargs)

        client_headers: Final = kwargs.get("headers")
        extra_headers = ResponsesAPIRequestUtils.merge_client_forwarded_headers(
            extra_headers=extra_headers,
            client_headers=client_headers if isinstance(client_headers, dict) else None,
        )
        local_vars["extra_headers"] = extra_headers

        # Convert text_format to text parameter if provided
        text = ResponsesAPIRequestUtils.convert_text_format_to_text_param(text_format=text_format, text=text)
        if text is not None:
            # Update local_vars to include the converted text parameter
            local_vars["text"] = text

        #########################################################
        # PROMPT MANAGEMENT
        # If aresponses() already ran the async hook, it pops prompt_id and
        # passes the result via _async_prompt_merged_params — apply those
        # directly and skip the sync hook to avoid double-merging.
        #########################################################
        _stripped_model, _from_chat_completions_prefix = _normalize_openai_chat_completions_responses_model(model)
        model = _stripped_model
        local_vars["model"] = model

        if custom_llm_provider is None:
            _, custom_llm_provider, _, _ = litellm.get_llm_provider(
                model=model,
                api_base=local_vars.get("base_url", None),
                litellm_params=GenericLiteLLMParams(
                    extra_headers=extra_headers,
                    **kwargs,
                ),
            )
            local_vars["custom_llm_provider"] = custom_llm_provider

        request_kwargs: Final = cast("Mapping[str, object]", kwargs)  # cast-ok: kwargs is the untyped request dict
        use_chat_completions_api = (
            use_chat_completions_api
            or _from_chat_completions_prefix
            or follows_a_bridged_model_router_turn(
                model, custom_llm_provider, _api_base_kwarg(request_kwargs), previous_response_id
            )
        )

        input, model, custom_llm_provider, deployment_model_info, chat_bridge_prompt_kwargs = (
            _apply_prompt_management_to_responses_call(
                input=input,
                tools=tools,
                model=model,
                custom_llm_provider=custom_llm_provider,
                litellm_logging_obj=litellm_logging_obj,
                kwargs=kwargs,
                local_vars=local_vars,
                use_chat_completions_api=use_chat_completions_api,
            )
        )
        _record_model_for_the_responses_agentic_loop(litellm_logging_obj, model, request_kwargs)

        from litellm.litellm_core_utils.core_helpers import attribute_or_none

        litellm_params: Final = GenericLiteLLMParams(extra_headers=extra_headers, **kwargs)
        provider_headers: Final = ResponsesAPIRequestUtils.merge_provider_specific_headers(
            extra_headers=extra_headers,
            provider_specific_header=attribute_or_none(litellm_params, "provider_specific_header"),
            custom_llm_provider=custom_llm_provider,
        )
        local_vars["extra_headers"] = provider_headers

        affinity_api_base: Final = (
            get_openai_credentials(api_base=litellm_params.api_base).api_base
            if custom_llm_provider == "openai"
            else litellm_params.api_base
        )
        default_affinity_header: Final = get_provider_affinity_header(affinity_api_base)
        try:
            effective_extra_headers: Final = (
                add_provider_affinity_header(
                    headers=provider_headers or MappingProxyType({}),
                    litellm_params=MappingProxyType(
                        {
                            "provider_affinity_header": litellm_params.provider_affinity_header,
                            "litellm_session_id": kwargs.get("litellm_session_id"),
                            "session_id": kwargs.get("session_id"),
                            "metadata": metadata,
                            "litellm_metadata": kwargs.get("litellm_metadata"),
                        }
                    ),
                    default_header=default_affinity_header,
                )
                if litellm_params.provider_affinity_header is not None or default_affinity_header is not None
                else provider_headers
            )
        except ValueError as affinity_error:
            raise litellm.BadRequestError(
                message=str(affinity_error), model=model, llm_provider=custom_llm_provider
            ) from affinity_error

        #########################################################
        # MOCK RESPONSE LOGIC
        #########################################################
        if litellm_params.mock_response and isinstance(litellm_params.mock_response, str):
            return mock_responses_api_response(mock_response=litellm_params.mock_response)

        model, custom_llm_provider = _resolve_model_provider_for_responses(
            model=model,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            local_vars=local_vars,
        )

        #########################################################
        # Update input and tools with provider-specific file IDs if managed files are used
        #########################################################
        input, tools = _apply_managed_file_id_mapping(input=input, tools=tools, kwargs=kwargs, local_vars=local_vars)
        tools_the_route_keeps: Final = None if "tools" in _explicitly_dropped_fields(kwargs) else tools

        #########################################################
        # Native MCP Responses API
        #########################################################
        _mcp_dispatch: Final = _responses_try_dispatch_mcp_gateway(
            tools=tools,
            input=input,
            model=model,
            include=include,
            instructions=instructions,
            max_output_tokens=max_output_tokens,
            prompt=prompt,
            metadata=metadata,
            parallel_tool_calls=parallel_tool_calls,
            previous_response_id=previous_response_id,
            reasoning=reasoning,
            store=store,
            background=background,
            stream=stream,
            temperature=temperature,
            text=text,
            tool_choice=tool_choice,
            top_p=top_p,
            truncation=truncation,
            user=user,
            extra_headers=effective_extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            kwargs=kwargs,
            _is_async=_is_async,
            skip_mcp_handler=bool(skip_mcp_handler),
            hosted_mcp_claims=None
            if skip_mcp_handler
            else _hosted_mcp_claims(
                tools_the_route_keeps,
                model,
                custom_llm_provider,
                use_chat_completions_api,
                deployment_model_info,
                litellm_params,
            ),
        )
        if _mcp_dispatch is not None:
            return _mcp_dispatch

        # get provider config
        responses_api_provider_config: BaseResponsesAPIConfig | None
        if custom_llm_provider is None:
            responses_api_provider_config = None
        else:
            responses_api_provider_config = _resolve_responses_api_provider_config(
                model, custom_llm_provider, deployment_model_info, litellm_params.api_base
            )

        if (
            require_encrypted_task_support
            and (
                compatibility_failure := _encrypted_task_support_failure(
                    responses_api_provider_config, use_chat_completions_api
                )
            )
            is not None
        ):
            _raise_responses_compatibility_failure(compatibility_failure, model, custom_llm_provider)

        local_vars.update(kwargs)
        current_reasoning: Final = cast(  # cast-ok: prompt-managed reasoning arrives as a plain dict
            Reasoning | None, local_vars.get("reasoning")
        )
        reasoning_effort: Final[object] = local_vars.get("reasoning_effort")
        request_reasoning: Final = (
            LiteLLMResponsesTransformationHandler().map_reasoning_effort(reasoning_effort, model, custom_llm_provider)
            if current_reasoning is None and reasoning_effort is not None
            else current_reasoning
        )
        deployment_reasoning: Final = cast(  # cast-ok: the resolver hands a Reasoning back in the shape it was given
            Reasoning | None,
            resolve_deployment_reasoning_effort(
                request_reasoning,
                model=model,
                custom_llm_provider=custom_llm_provider,
                deployment_model_info=deployment_model_info,
                model_group=model_group_from_metadata(request_kwargs.get("litellm_metadata")),
                drop_params=litellm.drop_params is True
                or normalize_drop_params(request_kwargs.get("drop_params")) is True,
            ).value,
        )
        response_api_optional_params: Final[ResponsesAPIOptionalRequestParams] = (
            ResponsesAPIRequestUtils.get_requested_response_api_optional_param(
                {k: v for k, v in {**local_vars, "reasoning": deployment_reasoning}.items() if k != "reasoning_effort"}
            )
        )

        _file_search_dispatch: Final = _responses_try_dispatch_emulated_file_search(
            tools=tools,
            input=input,
            model=model,
            responses_api_provider_config=responses_api_provider_config,
            use_chat_completions_api=use_chat_completions_api,
            include=include,
            instructions=instructions,
            max_output_tokens=max_output_tokens,
            prompt=prompt,
            metadata=metadata,
            parallel_tool_calls=parallel_tool_calls,
            previous_response_id=previous_response_id,
            reasoning=deployment_reasoning,
            store=store,
            background=background,
            stream=stream,
            temperature=temperature,
            text=text,
            tool_choice=tool_choice,
            top_p=top_p,
            truncation=truncation,
            user=user,
            service_tier=service_tier,
            safety_identifier=safety_identifier,
            text_format=text_format,
            allowed_openai_params=allowed_openai_params,
            extra_headers=effective_extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            kwargs=kwargs,
            _is_async=_is_async,
        )
        if _file_search_dispatch is not None:
            return _file_search_dispatch

        if _bridges_to_chat_completions(responses_api_provider_config, use_chat_completions_api):
            chat_kwargs: Final = _chat_completions_bridge_kwargs(
                kwargs,
                responses_api_provider_config,
                allowed_openai_params,
                model,
                custom_llm_provider,
                chat_bridge_prompt_kwargs,
            )
            _raise_unrunnable_responses_hosted_mcp(
                tools_the_route_keeps, model, custom_llm_provider, litellm_params.drop_params
            )
            return litellm_completion_transformation_handler.response_api_handler(
                previous_response_client_ids(previous_response_id, kwargs),
                turn_replay,
                model=model,
                input=input,
                responses_api_request=response_api_optional_params,
                custom_llm_provider=custom_llm_provider,
                _is_async=_is_async,
                stream=stream,
                extra_headers=effective_extra_headers,
                extra_body=extra_body,
                timeout=timeout if timeout is not None else request_timeout,
                allowed_openai_params=allowed_openai_params,
                **chat_kwargs,
            )

        # Get optional parameters for the responses API
        request_drop_params: Final = kwargs.get("drop_params")
        responses_api_request_params: Final[dict] = ResponsesAPIRequestUtils.get_optional_params_responses_api(
            model=model,
            responses_api_provider_config=responses_api_provider_config,
            response_api_optional_params=response_api_optional_params,
            allowed_openai_params=allowed_openai_params,
            drop_params=normalize_drop_params(request_drop_params),
            declared_reasoning_efforts=deployment_reasoning_effort_levels(deployment_model_info) or (),
        )

        litellm_logging_obj.update_from_kwargs(
            kwargs=kwargs,
            model=model,
            user=user,
            optional_params=dict(responses_api_request_params),
            litellm_params={
                **responses_api_request_params,
                **litellm_params.custom_pricing_overrides(),
                "custom_llm_provider": custom_llm_provider,
                "aresponses": _is_async,
                "litellm_call_id": litellm_call_id,
                "model_info": kwargs.get("model_info"),
                "data_residency": infer_openai_data_residency(custom_llm_provider, litellm_params.api_base),
                "metadata": (kwargs["litellm_metadata"] if "litellm_metadata" in kwargs else kwargs.get("metadata")),
                "provider_affinity_header": litellm_params.provider_affinity_header,
            },
            custom_llm_provider=custom_llm_provider,
        )

        if not _is_router_deployment(deployment_model_info):
            litellm_logging_obj.custom_cost_per_token = _per_call_cost_per_token(litellm_params)
            litellm_logging_obj.custom_cost_per_second = litellm_params.cost_per_second
        # Decode any litellm-encoded encrypted-content item IDs back to their original IDs
        input = with_compaction_items_as_summaries(
            with_compaction_items_as_params(
                responses_input_without_foreign_thought_signatures(
                    ResponsesAPIRequestUtils.restore_encrypted_content_item_ids_in_input(input),
                    model,
                    custom_llm_provider,
                )
            )
        )

        # Call the handler with _is_async flag instead of directly calling the async handler
        if custom_llm_provider is None:
            raise ValueError("custom_llm_provider is required but passed as None")

        fake_stream: Final = responses_api_provider_config.should_fake_stream(
            model=model, stream=stream, custom_llm_provider=custom_llm_provider
        )
        applied_timeout: Final = CompletionTimeout.for_stream(
            (StreamKind.FAKED if fake_stream else StreamKind.LIVE) if stream is True else StreamKind.NOT_STREAMED,
            CompletionTimeout.as_limit(timeout or request_timeout),
            None
            if stream is not True or litellm_params.stream_timeout is None
            else float(litellm_params.stream_timeout),
        )
        litellm_logging_obj.record_applied_timeout(applied_timeout)
        response = base_llm_http_handler.response_api_handler(
            model=model,
            input=input,
            responses_api_provider_config=responses_api_provider_config,
            response_api_optional_request_params=responses_api_request_params,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=litellm_logging_obj,
            extra_headers=effective_extra_headers,
            extra_body=extra_body,
            timeout=applied_timeout,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
            fake_stream=fake_stream,
            litellm_metadata=_metadata_dict_of(kwargs.get("litellm_metadata", {})),
            shared_session=shared_session_of(kwargs.get("shared_session")),
        )

        # Update the responses_api_response_id with the model_id
        if isinstance(response, ResponsesAPIResponse):
            response = ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
                responses_api_response=response,
                litellm_metadata=as_str_mapping(kwargs.get("litellm_metadata", {})),
                custom_llm_provider=custom_llm_provider,
            )
            # Stamp custom_llm_provider so callbacks can identify the provider
            # (mirrors litellm/main.py:1371 for chat completions)
            response.hidden_params["custom_llm_provider"] = custom_llm_provider

        return response
    except Exception as e:
        raise litellm.exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
async def adelete_responses(
    response_id: str,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    **kwargs: object,
) -> DeleteResponseResult:
    """
    Async version of the DELETE Responses API

    DELETE /v1/responses/{response_id} endpoint in the responses API

    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["adelete_responses"] = True

        # get custom llm provider from response_id
        decoded_response_id: Final[DecodedResponseId] = ResponsesAPIRequestUtils.decode_responses_api_response_id(
            response_id=response_id,
        )
        response_id = decoded_response_id.get("response_id") or response_id
        custom_llm_provider = decoded_response_id.get("custom_llm_provider") or custom_llm_provider

        func: Final = partial(
            delete_responses,
            response_id=response_id,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            timeout=timeout,
            **kwargs,
        )

        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)

        if asyncio.iscoroutine(init_response):
            response = await init_response
        else:
            response = init_response
        return response
    except Exception as e:
        raise litellm.exception_type(
            model=None,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
def delete_responses(
    response_id: str,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    **kwargs: object,
) -> DeleteResponseResult | Coroutine[object, object, DeleteResponseResult]:
    """
    Synchronous version of the DELETE Responses API

    DELETE /v1/responses/{response_id} endpoint in the responses API

    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = logging_obj_of(kwargs.get("litellm_logging_obj"))
        litellm_call_id: Final = str_param(kwargs, "litellm_call_id")
        _is_async: Final = kwargs.pop("adelete_responses", False) is True

        # get llm provider logic
        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        # get custom llm provider from response_id
        decoded_response_id: Final[DecodedResponseId] = ResponsesAPIRequestUtils.decode_responses_api_response_id(
            response_id=response_id,
        )
        response_id = decoded_response_id.get("response_id") or response_id
        custom_llm_provider = decoded_response_id.get("custom_llm_provider") or custom_llm_provider

        if custom_llm_provider is None:
            raise ValueError("custom_llm_provider is required but passed as None")

        # get provider config
        responses_api_provider_config: Final[BaseResponsesAPIConfig | None] = (
            ProviderConfigManager.get_provider_responses_api_config(
                model=None,
                provider=custom_llm_provider,
                api_base=litellm_params.api_base,
            )
        )

        if responses_api_provider_config is None:
            raise ValueError(f"DELETE responses is not supported for {custom_llm_provider}")

        local_vars.update(kwargs)

        # Pre Call logging
        litellm_logging_obj.update_from_kwargs(
            kwargs=local_vars,
            model=None,
            optional_params={
                "response_id": response_id,
            },
            litellm_params={
                "litellm_call_id": litellm_call_id,
                "custom_llm_provider": custom_llm_provider,
            },
            custom_llm_provider=custom_llm_provider,
        )

        # Call the handler with _is_async flag instead of directly calling the async handler
        response: Final = base_llm_http_handler.delete_response_api_handler(
            response_id=response_id,
            custom_llm_provider=custom_llm_provider,
            responses_api_provider_config=responses_api_provider_config,
            litellm_params=litellm_params,
            logging_obj=litellm_logging_obj,
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout or request_timeout,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
            shared_session=shared_session_of(kwargs.get("shared_session")),
        )

        return response
    except Exception as e:
        raise litellm.exception_type(
            model=None,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


def _requested_retrieve_stream_query(
    stream: bool | None,
    starting_after: int | None,
    extra_query: Mapping[str, object] | None,
    custom_llm_provider: str | None,
    drop_malformed: bool,
) -> RetrieveStreamQuery:
    explicit: Final = {
        key: value for key, value in (("stream", stream), ("starting_after", starting_after)) if value is not None
    }
    requested: Final = {**explicit, **(extra_query or {})}
    parsed: Final = parse_retrieve_stream_query(
        requested.get("stream"), requested.get("starting_after"), drop_malformed=drop_malformed
    )
    if isinstance(parsed, InvalidRetrieveStreamQuery):
        raise litellm.BadRequestError(
            message=parsed.message,
            model=None,
            llm_provider=custom_llm_provider,
            body={"message": parsed.message, "type": "invalid_request_error", "param": parsed.param},
        )
    return parsed


def _supported_retrieve_stream_query(
    requested: RetrieveStreamQuery,
    responses_api_provider_config: BaseResponsesAPIConfig,
    custom_llm_provider: str,
    drop_params: object,
) -> RetrieveStreamQuery:
    if not requested.stream:
        return RetrieveStreamQuery(stream=False, starting_after=None)
    if responses_api_provider_config.supports_streamed_retrieval():
        return requested
    if drops_unsupported_params(drop_params):
        return RetrieveStreamQuery(stream=False, starting_after=None)
    raise UnsupportedParamsError(
        status_code=400,
        llm_provider=custom_llm_provider,
        message=(
            f"{custom_llm_provider} does not support streaming a stored response (stream=true on "
            "GET /v1/responses/{response_id}). To drop it, set `litellm.drop_params=True` or for proxy:\n\n"
            "`litellm_settings:\n drop_params: true`\n"
        ),
    )


@client
async def aget_responses(
    response_id: str,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    stream: bool | None = None,
    starting_after: int | None = None,
    **kwargs: object,
) -> ResponsesAPIResponse | BaseResponsesAPIStreamingIterator:
    """
    Async: Fetch a response by its ID.

    GET /v1/responses/{response_id} endpoint in the responses API

    Args:
        response_id: The ID of the response to fetch.
        custom_llm_provider: Optional provider name. If not specified, will be decoded from response_id.

    Returns:
        The response object with complete information about the stored response.
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["aget_responses"] = True

        # get custom llm provider from response_id
        decoded_response_id: Final[DecodedResponseId] = ResponsesAPIRequestUtils.decode_responses_api_response_id(
            response_id=response_id,
        )
        response_id = decoded_response_id.get("response_id") or response_id
        custom_llm_provider = decoded_response_id.get("custom_llm_provider") or custom_llm_provider

        func: Final = partial(
            get_responses,
            response_id=response_id,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            timeout=timeout,
            stream=stream,
            starting_after=starting_after,
            **kwargs,
        )

        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)

        if asyncio.iscoroutine(init_response):
            response = await init_response
        else:
            response = init_response

        # Update the responses_api_response_id with the model_id
        if not isinstance(response, ResponsesAPIResponse):
            return response
        return ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
            responses_api_response=response,
            litellm_metadata=cast(  # cast-ok: litellm_metadata is a plain dict when present
                "dict[str, object]", kwargs.get("litellm_metadata", {})
            ),
            custom_llm_provider=custom_llm_provider,
        )
    except Exception as e:
        raise litellm.exception_type(
            model=None,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
def get_responses(
    response_id: str,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    stream: bool | None = None,
    starting_after: int | None = None,
    **kwargs: object,
) -> (
    ResponsesAPIResponse
    | SyncResponsesAPIStreamingIterator
    | Coroutine[object, object, ResponsesAPIResponse | ResponsesAPIStreamingIterator]
):
    """
    Fetch a response by its ID.

    GET /v1/responses/{response_id} endpoint in the responses API

    Args:
        response_id: The ID of the response to fetch.
        custom_llm_provider: Optional provider name. If not specified, will be decoded from response_id.

    Returns:
        The response object with complete information about the stored response.
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = logging_obj_of(kwargs.get("litellm_logging_obj"))
        litellm_call_id: Final = str_param(kwargs, "litellm_call_id")
        _is_async: Final = kwargs.pop("aget_responses", False) is True

        # get llm provider logic
        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        # get custom llm provider from response_id
        decoded_response_id: Final[DecodedResponseId] = ResponsesAPIRequestUtils.decode_responses_api_response_id(
            response_id=response_id,
        )
        response_id = decoded_response_id.get("response_id") or response_id
        custom_llm_provider = decoded_response_id.get("custom_llm_provider") or custom_llm_provider

        if custom_llm_provider is None:
            raise ValueError("custom_llm_provider is required but passed as None")

        # get provider config
        responses_api_provider_config: Final[BaseResponsesAPIConfig | None] = (
            ProviderConfigManager.get_provider_responses_api_config(
                model=None,
                provider=custom_llm_provider,
                api_base=litellm_params.api_base,
            )
        )

        if responses_api_provider_config is None:
            raise ValueError(f"GET responses is not supported for {custom_llm_provider}")

        stream_query: Final = _supported_retrieve_stream_query(
            requested=_requested_retrieve_stream_query(
                stream=stream,
                starting_after=starting_after,
                extra_query=extra_query,
                custom_llm_provider=custom_llm_provider,
                drop_malformed=drops_unsupported_params(litellm_params.drop_params),
            ),
            responses_api_provider_config=responses_api_provider_config,
            custom_llm_provider=custom_llm_provider,
            drop_params=litellm_params.drop_params,
        )
        litellm_metadata: Final = _STR_DICT.validate_python(kwargs.get("litellm_metadata") or {})

        local_vars.update(kwargs)

        # Pre Call logging
        litellm_logging_obj.update_from_kwargs(
            kwargs=local_vars,
            model=None,
            optional_params={
                "response_id": response_id,
            },
            litellm_params={
                "litellm_call_id": litellm_call_id,
                "custom_llm_provider": custom_llm_provider,
            },
            custom_llm_provider=custom_llm_provider,
        )

        # Call the handler with _is_async flag instead of directly calling the async handler
        response = base_llm_http_handler.get_responses(
            response_id=response_id,
            custom_llm_provider=custom_llm_provider,
            responses_api_provider_config=responses_api_provider_config,
            litellm_params=litellm_params,
            logging_obj=litellm_logging_obj,
            extra_headers=extra_headers,
            extra_query={
                key: value for key, value in (extra_query or {}).items() if key in RETRIEVE_INCLUDE_QUERY_KEYS
            },
            extra_body=extra_body,
            stream=stream_query.stream,
            starting_after=stream_query.starting_after,
            litellm_metadata=litellm_metadata,
            timeout=timeout or request_timeout,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
            shared_session=shared_session_of(kwargs.get("shared_session")),
        )

        # Update the responses_api_response_id with the model_id
        if isinstance(response, ResponsesAPIResponse):
            response = ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
                responses_api_response=response,
                litellm_metadata=litellm_metadata,
                custom_llm_provider=custom_llm_provider,
            )

        return response
    except Exception as e:
        raise litellm.exception_type(
            model=None,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


def _raise_invalid_input_items_query(invalid: InvalidInputItemsQuery, custom_llm_provider: str) -> NoReturn:
    raise litellm.BadRequestError(
        message=invalid.message,
        model=None,
        llm_provider=custom_llm_provider,
        body={"message": invalid.message, "type": "invalid_request_error", "param": invalid.param},
    )


def _requested_input_items_query(
    arguments: Mapping[str, object],
    extra_query: object,
    custom_llm_provider: str,
    drop_malformed: bool,
) -> InputItemsQuery:
    called_with: Final = parse_input_items_query(arguments, DEFAULT_INPUT_ITEMS_QUERY, drop_malformed=drop_malformed)
    if isinstance(called_with, InvalidInputItemsQuery):
        _raise_invalid_input_items_query(called_with, custom_llm_provider)
    requested: Final = parse_input_items_extra_query(extra_query, called_with, drop_malformed=drop_malformed)
    if isinstance(requested, InvalidInputItemsQuery):
        _raise_invalid_input_items_query(requested, custom_llm_provider)
    return requested


@client
async def alist_input_items(
    response_id: str,
    after: str | None = None,
    before: str | None = None,
    include: list[str] | None = None,
    limit: int | None = 20,
    order: Literal["asc", "desc"] | None = "desc",
    extra_headers: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    custom_llm_provider: str | None = None,
    extra_query: Mapping[str, object] | None = None,
    **kwargs: object,
) -> dict[str, object]:
    """Async: List input items for a response"""
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["alist_input_items"] = True

        decoded_response_id: Final = ResponsesAPIRequestUtils.decode_responses_api_response_id(response_id=response_id)
        response_id = decoded_response_id.get("response_id") or response_id
        custom_llm_provider = decoded_response_id.get("custom_llm_provider") or custom_llm_provider

        func: Final = partial(
            list_input_items,
            response_id=response_id,
            after=after,
            before=before,
            include=include,
            limit=limit,
            order=order,
            extra_headers=extra_headers,
            extra_query=extra_query,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            **kwargs,
        )

        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)

        if asyncio.iscoroutine(init_response):
            response = await init_response
        else:
            response = init_response
        return response
    except Exception as e:
        raise litellm.exception_type(
            model=None,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
def list_input_items(
    response_id: str,
    after: str | None = None,
    before: str | None = None,
    include: list[str] | None = None,
    limit: int | None = 20,
    order: Literal["asc", "desc"] | None = "desc",
    extra_headers: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    custom_llm_provider: str | None = None,
    extra_query: Mapping[str, object] | None = None,
    **kwargs: object,
) -> dict[str, object] | Coroutine[object, object, dict[str, object]]:
    """List input items for a response"""
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = logging_obj_of(kwargs.get("litellm_logging_obj"))
        litellm_call_id: Final = str_param(kwargs, "litellm_call_id")
        _is_async: Final = kwargs.pop("alist_input_items", False) is True

        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        decoded_response_id: Final = ResponsesAPIRequestUtils.decode_responses_api_response_id(response_id=response_id)
        response_id = decoded_response_id.get("response_id") or response_id
        custom_llm_provider = decoded_response_id.get("custom_llm_provider") or custom_llm_provider

        if custom_llm_provider is None:
            raise ValueError("custom_llm_provider is required but passed as None")

        responses_api_provider_config: Final[BaseResponsesAPIConfig | None] = (
            ProviderConfigManager.get_provider_responses_api_config(
                model=None,
                provider=custom_llm_provider,
                api_base=litellm_params.api_base,
            )
        )

        if responses_api_provider_config is None:
            raise ValueError(f"list_input_items is not supported for {custom_llm_provider}")

        local_vars.update(kwargs)

        litellm_logging_obj.update_from_kwargs(
            kwargs=local_vars,
            model=None,
            optional_params={"response_id": response_id},
            litellm_params={"litellm_call_id": litellm_call_id, "custom_llm_provider": custom_llm_provider},
            custom_llm_provider=custom_llm_provider,
        )

        query: Final = _requested_input_items_query(
            arguments={"after": after, "before": before, "include": include, "limit": limit, "order": order},
            extra_query=extra_query,
            custom_llm_provider=custom_llm_provider,
            drop_malformed=drops_unsupported_params(litellm_params.drop_params),
        )

        response: Final = base_llm_http_handler.list_responses_input_items(
            response_id=response_id,
            custom_llm_provider=custom_llm_provider,
            responses_api_provider_config=responses_api_provider_config,
            litellm_params=litellm_params,
            logging_obj=litellm_logging_obj,
            after=query.after,
            before=query.before,
            include=list(query.include),
            limit=query.limit,
            order=query.order,
            extra_headers=extra_headers,
            timeout=timeout or request_timeout,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
            shared_session=shared_session_of(kwargs.get("shared_session")),
        )

        return response
    except Exception as e:
        raise litellm.exception_type(
            model=None,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
async def acancel_responses(
    response_id: str,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    litellm_metadata: Mapping[str, object] | None = None,
    **kwargs: object,
) -> ResponsesAPIResponse:
    """
    Async version of the POST Cancel Responses API

    POST /v1/responses/{response_id}/cancel endpoint in the responses API

    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["acancel_responses"] = True

        # get custom llm provider from response_id
        decoded_response_id: Final[DecodedResponseId] = ResponsesAPIRequestUtils.decode_responses_api_response_id(
            response_id=response_id,
        )
        response_id = decoded_response_id.get("response_id") or response_id
        custom_llm_provider = decoded_response_id.get("custom_llm_provider") or custom_llm_provider

        func: Final = partial(
            cancel_responses,
            response_id=response_id,
            custom_llm_provider=custom_llm_provider,
            litellm_metadata=litellm_metadata,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            timeout=timeout,
            **kwargs,
        )

        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)

        if asyncio.iscoroutine(init_response):
            response = await init_response
        else:
            response = init_response

        return ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
            responses_api_response=response,
            litellm_metadata=litellm_metadata,
            custom_llm_provider=custom_llm_provider,
        )
    except Exception as e:
        raise litellm.exception_type(
            model=None,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
def cancel_responses(
    response_id: str,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    litellm_metadata: Mapping[str, object] | None = None,
    **kwargs: object,
) -> ResponsesAPIResponse | Coroutine[object, object, ResponsesAPIResponse]:
    """
    Synchronous version of the POST Responses API

    POST /v1/responses/{response_id}/cancel endpoint in the responses API

    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = logging_obj_of(kwargs.get("litellm_logging_obj"))
        litellm_call_id: Final = str_param(kwargs, "litellm_call_id")
        _is_async: Final = kwargs.pop("acancel_responses", False) is True

        # get llm provider logic
        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        # get custom llm provider from response_id
        decoded_response_id: Final[DecodedResponseId] = ResponsesAPIRequestUtils.decode_responses_api_response_id(
            response_id=response_id,
        )
        response_id = decoded_response_id.get("response_id") or response_id
        custom_llm_provider = decoded_response_id.get("custom_llm_provider") or custom_llm_provider

        if custom_llm_provider is None:
            raise ValueError("custom_llm_provider is required but passed as None")

        # get provider config
        responses_api_provider_config: Final[BaseResponsesAPIConfig | None] = (
            ProviderConfigManager.get_provider_responses_api_config(
                model=None,
                provider=custom_llm_provider,
                api_base=litellm_params.api_base,
            )
        )

        if responses_api_provider_config is None:
            raise ValueError(f"CANCEL responses is not supported for {custom_llm_provider}")

        local_vars.update(kwargs)

        # Pre Call logging
        litellm_logging_obj.update_from_kwargs(
            kwargs=local_vars,
            model=None,
            optional_params={
                "response_id": response_id,
            },
            litellm_params={
                "litellm_call_id": litellm_call_id,
                "custom_llm_provider": custom_llm_provider,
            },
            custom_llm_provider=custom_llm_provider,
        )

        # Call the handler with _is_async flag instead of directly calling the async handler
        response: Final = base_llm_http_handler.cancel_response_api_handler(
            response_id=response_id,
            custom_llm_provider=custom_llm_provider,
            responses_api_provider_config=responses_api_provider_config,
            litellm_params=litellm_params,
            logging_obj=litellm_logging_obj,
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout or request_timeout,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
            shared_session=shared_session_of(kwargs.get("shared_session")),
        )

        if not isinstance(response, ResponsesAPIResponse):
            return response
        return ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
            responses_api_response=response,
            litellm_metadata=litellm_metadata,
            custom_llm_provider=custom_llm_provider,
        )
    except Exception as e:
        raise litellm.exception_type(
            model=None,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
async def acompact_responses(
    input: str | ResponseInputParam,
    model: str,
    instructions: str | None = None,
    previous_response_id: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    **kwargs: object,
) -> ResponsesAPIResponse:
    """
    Async version of the POST Compact Responses API

    POST /v1/responses/compact endpoint in the responses API

    Runs a compaction pass over a conversation, returning encrypted, opaque items.
    """
    local_vars: Final = locals()
    try:
        loop: Final = asyncio.get_event_loop()
        kwargs["acompact_responses"] = True

        # get custom llm provider so we can use this for mapping exceptions
        if custom_llm_provider is None:
            _, custom_llm_provider, _, _ = litellm.get_llm_provider(
                model=model,
                api_base=local_vars.get("base_url", None),
                litellm_params=GenericLiteLLMParams(
                    **kwargs,
                ),
            )
            # Update local_vars with detected provider (fixes #19782)
            local_vars["custom_llm_provider"] = custom_llm_provider

        func: Final = partial(
            compact_responses,
            input=input,
            model=model,
            instructions=instructions,
            previous_response_id=previous_response_id,
            extra_headers=extra_headers,
            extra_query=extra_query,
            extra_body=extra_body,
            timeout=timeout,
            custom_llm_provider=custom_llm_provider,
            **kwargs,
        )

        ctx: Final = contextvars.copy_context()
        func_with_context: Final = partial(ctx.run, func)
        init_response: Final = await loop.run_in_executor(None, func_with_context)

        if asyncio.iscoroutine(init_response):
            response = await init_response
        else:
            response = init_response

        # Update the responses_api_response_id with the model_id
        if not isinstance(response, ResponsesAPIResponse):  # pyright: ignore[reportUnnecessaryIsInstance]  # handlers can return non-ResponsesAPIResponse objects at runtime
            return response
        return ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
            responses_api_response=response,
            litellm_metadata=cast(  # cast-ok: litellm_metadata is a plain dict when present
                "dict[str, object]", kwargs.get("litellm_metadata", {})
            ),
            custom_llm_provider=custom_llm_provider,
        )
    except Exception as e:
        raise litellm.exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


@client
def compact_responses(
    input: str | ResponseInputParam,
    model: str,
    instructions: str | None = None,
    previous_response_id: str | None = None,
    # Use the following arguments if you need to pass additional parameters to the API that aren't available via kwargs.
    # The extra values given here take precedence over values defined on the client or passed to this method.
    extra_headers: dict[str, object] | None = None,
    extra_query: dict[str, object] | None = None,
    extra_body: dict[str, object] | None = None,
    timeout: float | httpx.Timeout | None = None,
    # LiteLLM specific params,
    custom_llm_provider: str | None = None,
    **kwargs: object,
) -> ResponsesAPIResponse | Coroutine[object, object, ResponsesAPIResponse]:
    """
    Synchronous version of the POST Compact Responses API

    POST /v1/responses/compact endpoint in the responses API

    Runs a compaction pass over a conversation, returning encrypted, opaque items.
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = logging_obj_of(kwargs.get("litellm_logging_obj"))
        litellm_call_id: Final = str_param(kwargs, "litellm_call_id")
        _is_async: Final = kwargs.pop("acompact_responses", False) is True

        # get llm provider logic
        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        model, custom_llm_provider = _resolve_model_provider_for_responses(
            model=model,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            local_vars=local_vars,
        )

        if custom_llm_provider is None:
            raise ValueError("custom_llm_provider is required but passed as None")

        # get provider config
        responses_api_provider_config: Final[BaseResponsesAPIConfig | None] = (
            ProviderConfigManager.get_provider_responses_api_config(
                model=model,
                provider=custom_llm_provider,
                api_base=litellm_params.api_base,
            )
        )

        if responses_api_provider_config is None:
            raise ValueError(f"COMPACT responses is not supported for {custom_llm_provider}")

        local_vars.update(kwargs)

        # Build optional params for compact endpoint
        response_api_optional_params: Final[ResponsesAPIOptionalRequestParams] = (
            ResponsesAPIRequestUtils.get_requested_response_api_optional_param(local_vars)
        )

        # Get optional parameters for the responses API
        request_drop_params: Final = kwargs.get("drop_params")
        responses_api_request_params: Final[dict] = ResponsesAPIRequestUtils.get_optional_params_responses_api(
            model=model,
            responses_api_provider_config=responses_api_provider_config,
            response_api_optional_params=response_api_optional_params,
            allowed_openai_params=None,
            drop_params=normalize_drop_params(request_drop_params),
        )

        # Pre Call logging
        litellm_logging_obj.update_from_kwargs(
            kwargs=local_vars,
            model=model,
            optional_params=dict(responses_api_request_params),
            litellm_params={
                **responses_api_request_params,
                "custom_llm_provider": custom_llm_provider,
                "litellm_call_id": litellm_call_id,
                "data_residency": infer_openai_data_residency(custom_llm_provider, litellm_params.api_base),
            },
            custom_llm_provider=custom_llm_provider,
        )

        # Decode any litellm-encoded encrypted-content item IDs back to their original IDs
        # before forwarding to the upstream provider.
        input = with_compaction_items_as_summaries(
            with_compaction_items_as_params(
                responses_input_without_foreign_thought_signatures(
                    ResponsesAPIRequestUtils.restore_encrypted_content_item_ids_in_input(input),
                    model,
                    custom_llm_provider,
                )
            )
        )

        # Call the handler with _is_async flag instead of directly calling the async handler
        response = base_llm_http_handler.compact_response_api_handler(
            model=model,
            input=input,
            responses_api_provider_config=responses_api_provider_config,
            response_api_optional_request_params=responses_api_request_params,
            litellm_params=litellm_params,
            logging_obj=litellm_logging_obj,
            custom_llm_provider=custom_llm_provider,
            extra_headers=extra_headers,
            extra_body=extra_body,
            timeout=timeout or request_timeout,
            _is_async=_is_async,
            client=http_client_of(kwargs.get("client")),
            shared_session=shared_session_of(kwargs.get("shared_session")),
        )

        # Update the responses_api_response_id with the model_id
        if isinstance(response, ResponsesAPIResponse):
            response = ResponsesAPIRequestUtils.update_responses_api_response_id_with_model_id(
                responses_api_response=response,
                litellm_metadata=as_str_mapping(kwargs.get("litellm_metadata", {})),
                custom_llm_provider=custom_llm_provider,
            )

        return response
    except Exception as e:
        raise litellm.exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )


# ---------------------------------------------------------------------------
# Responses API WebSocket mode
# ---------------------------------------------------------------------------


def _build_litellm_metadata_for_ws(kwargs: dict) -> dict[str, object]:
    metadata: Final[dict] = {**(kwargs.get("litellm_metadata") or {})}
    guardrails: Final = (kwargs.get("metadata") or {}).get("guardrails") or kwargs.get("guardrails") or []
    if guardrails:
        metadata["guardrails"] = guardrails
    return metadata


_JSON_OBJECT_ADAPTER: Final[TypeAdapter[dict[str, object] | None]] = TypeAdapter(dict[str, object] | None)


def _deployment_reasoning_default(kwargs: Mapping[str, object]) -> Reasoning | dict[str, object] | None:
    if kwargs.get("reasoning") is not None:
        return None
    reasoning_effort: Final = kwargs.get("reasoning_effort")
    if reasoning_effort is None:
        return None
    if isinstance(reasoning_effort, Mapping):
        return _JSON_OBJECT_ADAPTER.validate_python(reasoning_effort)
    return LiteLLMResponsesTransformationHandler().map_reasoning_effort(reasoning_effort)


_RESPONSES_WS_ROUTING_HINT_KEYS: Final = frozenset({"generate", "input", "previous_response_id"})


def _first_ws_frame_with_routed_input(first_message: str, routed_input: object) -> str:
    try:
        frame: Final = _JSON_OBJECT_ADAPTER.validate_json(first_message)
    except ValidationError:
        return first_message
    if frame is None or routed_input is None:
        return first_message
    raw_nested: Final = frame.get("response")
    nested: Final = _JSON_OBJECT_ADAPTER.validate_python(raw_nested) if isinstance(raw_nested, Mapping) else None
    if nested is not None and nested.get("input") is not None:
        if nested["input"] == routed_input:
            return first_message
        return json.dumps({**frame, "response": {**nested, "input": routed_input}})
    if frame.get("input") == routed_input:
        return first_message
    return json.dumps({**frame, "input": routed_input})


def _build_responses_websocket_request_defaults(kwargs: Mapping[str, object]) -> ResponsesWebSocketRequestDefaults:
    default_reasoning: Final = _deployment_reasoning_default(kwargs)
    candidate_params: Final[dict[str, object]] = {
        **kwargs,
        **({"reasoning": default_reasoning} if default_reasoning is not None else {}),
    }
    fill_missing: Final = ResponsesAPIRequestUtils.get_requested_response_api_optional_param(candidate_params)
    return ResponsesWebSocketRequestDefaults(
        fill_missing=MappingProxyType(dict(fill_missing)),
        overrides=MappingProxyType(_JSON_OBJECT_ADAPTER.validate_python(kwargs.get("extra_body")) or {}),
    )


def _websocket_custom_llm_provider(custom_llm_provider: str | None, api_base: str | None) -> str | None:
    is_openai_on_known_provider_host: Final = (
        custom_llm_provider == "openai" and api_base is not None and is_openai_compatible_endpoint(api_base)
    )
    return None if is_openai_on_known_provider_host else custom_llm_provider


@client
async def _aresponses_websocket(
    model: str,
    websocket: "WebSocket",
    api_base: str | None = None,
    api_key: str | None = None,
    timeout: float | None = None,
    turn_admission: "ResponsesWsTurnAdmission | None" = None,
    turn_usage_recorder: "ResponsesWsTurnUsageRecorder | None" = None,
    responses_ws_frame_guard: "ResponsesWsFrameGuard | None" = None,
    responses_ws_on_unfinished_turn: Callable[[], None] | None = None,
    **kwargs: object,
) -> Exception | None:
    """
    Private function to handle the Responses API WebSocket mode.

    For PROXY use only. Returns the provider failure that ended the connection, if any.

    Resolves the LLM provider from ``model``, looks up the matching
    ``BaseResponsesAPIConfig``, and hands off to
    ``BaseLLMHTTPHandler.async_responses_websocket``.
    """
    litellm_logging_obj: Final = logging_obj_of(kwargs.get("litellm_logging_obj"))
    user: Final = kwargs.get("user", None)
    litellm_params: Final = GenericLiteLLMParams(**kwargs)
    litellm_params_dict: Final = {**get_litellm_params(**kwargs), CallTypes.aresponses_websocket.value: True}

    (
        provider_model,
        _custom_llm_provider,
        dynamic_api_key,
        dynamic_api_base,
    ) = litellm.get_llm_provider(
        model=model,
        custom_llm_provider=_websocket_custom_llm_provider(litellm_params.custom_llm_provider, api_base),
        api_base=api_base,
        api_key=api_key,
        litellm_params=litellm_params,
    )
    resolved_model: Final = strip_responses_routing_prefix(provider_model)

    litellm_params_dict["data_residency"] = infer_openai_data_residency(
        _custom_llm_provider,
        dynamic_api_base or litellm_params.api_base or litellm.api_base,
    )

    litellm_logging_obj.update_from_kwargs(
        kwargs=kwargs,
        model=resolved_model,
        user=user,
        optional_params={},
        litellm_params={**litellm_params_dict, "custom_llm_provider": _custom_llm_provider},
        custom_llm_provider=_custom_llm_provider,
    )

    resolved_api_base: Final = dynamic_api_base or litellm_params.api_base or litellm.api_base or None
    responses_api_provider_config: Final = (
        None
        if _custom_llm_provider is None
        else ProviderConfigManager.get_provider_responses_api_config(
            model=resolved_model,
            provider=litellm.LlmProviders(_custom_llm_provider),
            api_base=resolved_api_base,
        )
    )

    resolved_api_key: Final = api_key or dynamic_api_key

    # Extract params that we're passing explicitly to avoid duplicates in **kwargs
    _explicit_keys: Final = {
        "user_api_key_dict",
        "litellm_metadata",
        "custom_llm_provider",
        "model",
        "websocket",
        "litellm_logging_obj",
        "api_base",
        "api_key",
        "timeout",
        "first_message",
        *_RESPONSES_WS_ROUTING_HINT_KEYS,
    }
    remaining_kwargs: Final = {k: v for k, v in kwargs.items() if k not in _explicit_keys}
    deployment_kwargs: Final = {k: v for k, v in kwargs.items() if k not in _RESPONSES_WS_ROUTING_HINT_KEYS}
    first_message: Final = kwargs.get("first_message")

    return await base_llm_http_handler.async_responses_websocket(
        model=resolved_model,
        websocket=websocket,
        logging_obj=litellm_logging_obj,
        responses_api_provider_config=responses_api_provider_config,
        api_base=resolved_api_base,
        api_key=resolved_api_key,
        timeout=timeout,
        first_message=(
            _first_ws_frame_with_routed_input(first_message, kwargs.get("input"))
            if isinstance(first_message, str)
            else None
        ),
        user_api_key_dict=_user_api_key_auth_of(kwargs.get("user_api_key_dict")),
        litellm_metadata=_build_litellm_metadata_for_ws(kwargs),
        custom_llm_provider=_custom_llm_provider,
        request_defaults=_build_responses_websocket_request_defaults(deployment_kwargs),
        turn_admission=turn_admission,
        turn_usage_recorder=turn_usage_recorder,
        frame_guard=responses_ws_frame_guard,
        on_unfinished_turn=responses_ws_on_unfinished_turn,
        **remaining_kwargs,
    )
