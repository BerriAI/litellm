"""
Unified /v1/messages endpoint - (Anthropic Spec)
"""

from collections.abc import AsyncGenerator, Mapping
from types import MappingProxyType
from typing import Final

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm.anthropic_interface.exceptions import (
    AnthropicExceptionMapping,
)
from litellm.integrations.custom_guardrail import ModifyResponseException
from litellm.litellm_core_utils.agentic_followup_failure import is_agentic_followup_failure
from litellm.litellm_core_utils.core_helpers import apply_best_effort_alias, as_str_mapping
from litellm.litellm_core_utils.tool_fields import first_validation_error
from litellm.llms.anthropic.chat.guardrail_translation.handler import AnthropicMessagesHandler
from litellm.llms.anthropic.count_tokens.transformation import COUNT_TOKEN_OPTION_NAMES, without_dropped_paths
from litellm.llms.anthropic.messages.context_management import (
    AnthropicContextManagementError,
)
from litellm.llms.anthropic.messages.native.mcp_gateway_calls import with_request_gateway_calls_replayed
from litellm.proxy._types import *
from litellm.proxy.anthropic_endpoints.answered_status import with_answered_status
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import (
    ProxyBaseLLMRequestProcessing,
    create_response,
    log_llm_api_exception,
    proxy_exception_from_http_exception,
    proxy_exception_from_route_error,
    resolve_counted_tool_fields,
    resolve_litellm_call_id,
)
from litellm.proxy.common_utils.anthropic_error_payload import (
    anthropic_handler_error_json_response,
)
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)
from litellm.proxy.common_utils.openai_error_payload import (
    LITELLM_CALL_ID_HEADER,
    error_status_code,
    litellm_call_id_headers,
    openai_error_param,
    openai_error_type,
    relayed_provider_specific_fields,
    with_litellm_call_id,
)
from litellm.proxy.common_utils.token_count_log import answered_with_litellm_call_id, rejected_token_count
from litellm.proxy.common_utils.token_count_settings import count_source_fields
from litellm.proxy.hooks.proxy_track_cost_callback import failure_row_response_cost
from litellm.proxy.litellm_pre_call_utils import (
    forwarded_request_anthropic_oauth_token,
    request_routing_metadata,
    should_auto_drop_params_for_agentic_cli,
)
from litellm.proxy.utils import ProxyLogging
from litellm.router import Router
from litellm.types.utils import TokenCountResponse

router: Final = APIRouter()

_NO_HEADERS: Final[Mapping[str, str]] = MappingProxyType({})


def _anthropic_error_json_response(exc: ProxyException, request: Request) -> JSONResponse:
    return anthropic_handler_error_json_response(exc, request)


_TOKEN_COUNT_FIELDS: Final = ("model", "messages", "tools", "tool_choice", "system")


def _token_count_request(fields: Mapping[str, object]) -> TokenCountRequest | ProxyException:
    try:
        return TokenCountRequest.model_validate({name: fields[name] for name in _TOKEN_COUNT_FIELDS if name in fields})
    except ValidationError as e:
        return ProxyException(
            message=first_validation_error(e),
            type="invalid_request_error",
            param=str(e.errors(include_url=False)[0]["loc"][0]),
            code=status.HTTP_400_BAD_REQUEST,
        )


def _token_count_fields(
    data: Mapping[str, object], auto_drop_params: bool, llm_router: Router | None, team_id: str | None
) -> Mapping[str, object] | ProxyException:
    fields: Final = {
        name: data[name] for name in (*_TOKEN_COUNT_FIELDS, "drop_params", "additional_drop_params") if name in data
    }
    resolving: Final = {**fields, "drop_params": True} if auto_drop_params else fields
    return resolve_counted_tool_fields(resolving, llm_router, team_id)


def _request_model_id(data: Mapping[str, object]) -> str:
    metadata: Final = as_str_mapping(data.get("litellm_metadata"))
    model_info: Final = as_str_mapping(metadata.get("model_info")) if metadata is not None else None
    model_id: Final = model_info.get("id") if model_info is not None else None
    return model_id if isinstance(model_id, str) else ""


def _strip_total_tokens_from_anthropic_response(response: object) -> None:
    """Remove the OpenAI-flavored `usage.total_tokens` field that LiteLLM
    injects into Anthropic /v1/messages responses.

    The Anthropic /v1/messages spec only defines:
        input_tokens, output_tokens, cache_creation_input_tokens,
        cache_read_input_tokens, cache_creation.{ephemeral_5m,ephemeral_1h}
    The streaming SSE path (message_delta.usage) already does not include
    total_tokens; this brings the non-streaming path into the same shape.

    Handles both shapes returned by `base_process_llm_request`:
    - plain `dict` (most common — `AnthropicMessagesResponse` is a TypedDict
      and is `dict` at runtime)
    - Pydantic model whose `usage` attribute is dict-shaped (e.g. a
      BaseModel that holds raw Anthropic usage as a `dict[str, int]`)

    Streaming results (StreamingResponse, AsyncIterator, etc.) and Pydantic
    models with strongly-typed Usage sub-models are left untouched —
    those paths either have separate serialization handling or impose
    type constraints the helper does not try to subvert.
    """
    if response is None:
        return
    if isinstance(response, dict):
        usage = response.get("usage")
        if isinstance(usage, dict) and "total_tokens" in usage:
            usage.pop("total_tokens", None)
        return
    # Pydantic-model fallback: only mutate if `usage` is a dict.
    usage = getattr(response, "usage", None)
    if isinstance(usage, dict) and "total_tokens" in usage:
        usage.pop("total_tokens", None)


async def _record_passthrough_block(
    e: ModifyResponseException, proxy_logging_obj: ProxyLogging, user_api_key_dict: UserAPIKeyAuth
) -> None:
    await proxy_logging_obj.post_call_failure_hook(
        user_api_key_dict=user_api_key_dict,
        original_exception=e,
        request_data=e.request_data,
    )


async def _stream_passthrough_block(
    e: ModifyResponseException,
    proxy_logging_obj: ProxyLogging,
    user_api_key_dict: UserAPIKeyAuth,
    headers: Mapping[str, str],
) -> StreamingResponse | JSONResponse:
    await _record_passthrough_block(e, proxy_logging_obj, user_api_key_dict)
    block_chunks: Final = AnthropicMessagesHandler().build_block_sse_chunks(e)

    async def _blocked_stream() -> AsyncGenerator[str, None]:
        for chunk in block_chunks:
            yield chunk.decode()

    return await create_response(generator=_blocked_stream(), media_type="text/event-stream", headers=headers)


@router.post(
    "/v1/messages",
    tags=["Anthropic `/v1/messages`"],
    dependencies=[Depends(user_api_key_auth)],
)
async def anthropic_response(
    fastapi_response: Response,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Use `{PROXY_BASE_URL}/anthropic/v1/messages` instead - [Docs](https://docs.litellm.ai/docs/pass_through/anthropic_completion).

    This was a BETA endpoint that calls 100+ LLMs in the anthropic format.
    """
    from litellm.proxy.proxy_server import (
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

    data: Final = dict(with_request_gateway_calls_replayed(await read_request_body(request=request)))
    base_llm_response_processor: Final = ProxyBaseLLMRequestProcessing(data=data, route_type="anthropic_messages")
    try:
        result: Final = await base_llm_response_processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="anthropic_messages",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=None,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
            on_passthrough_block=lambda block: _stream_passthrough_block(
                block, proxy_logging_obj, user_api_key_dict, _NO_HEADERS
            ),
        )
        # Optionally strip the non-Anthropic `usage.total_tokens` field
        # LiteLLM adds internally. Anthropic's official /v1/messages spec
        # only defines input_tokens / output_tokens / cache_*_input_tokens;
        # total_tokens is an OpenAI convention. Default off
        # (`litellm.strip_anthropic_total_tokens = False`) to preserve
        # backward compatibility for clients that currently read it; set
        # to True to align the wire response with the spec (and with the
        # streaming SSE path, which already omits total_tokens).
        # spend_logs / Prometheus still compute total internally — this
        # only affects the wire response.
        if litellm.strip_anthropic_total_tokens:
            _strip_total_tokens_from_anthropic_response(result)
        return result
    except ModifyResponseException as e:
        block_headers: Final = litellm_call_id_headers(base_llm_response_processor.litellm_call_id) or _NO_HEADERS
        if data.get("stream") is True:
            return await _stream_passthrough_block(e, proxy_logging_obj, user_api_key_dict, block_headers)
        await _record_passthrough_block(e, proxy_logging_obj, user_api_key_dict)
        fastapi_response.headers.update(block_headers)
        return AnthropicMessagesHandler().build_block_response(e)
    except AnthropicContextManagementError as e:
        if e.status_code >= 500:
            # Server-side polyfill failures hit the failure hook for spend/alert
            # parity with the generic handler; 4xx validation errors do not.
            transformed_polyfill_failure: Final = await proxy_logging_obj.post_call_failure_hook(
                user_api_key_dict=user_api_key_dict,
                original_exception=e,
                request_data=base_llm_response_processor.data,
            )
            if transformed_polyfill_failure is not None:
                return _anthropic_error_json_response(
                    proxy_exception_from_http_exception(
                        transformed_polyfill_failure,
                        litellm_call_id_headers(base_llm_response_processor.litellm_call_id) or {},
                    ),
                    request,
                )
        body: Final = AnthropicExceptionMapping.transform_to_anthropic_error(
            status_code=e.status_code,
            raw_message=e.message,
            request_id=request.headers.get("x-request-id"),
        )
        return JSONResponse(status_code=e.status_code, content=body)
    except Exception as raised:
        answered: Final = with_answered_status(raised)
        transformed: Final = await proxy_logging_obj.post_call_failure_hook(
            user_api_key_dict=user_api_key_dict,
            original_exception=answered,
            request_data=base_llm_response_processor.data,
            dispatched_call_type=base_llm_response_processor.route_type,
        )
        log_llm_api_exception(answered, base_llm_response_processor.litellm_call_id)
        failure: Final = transformed if transformed is not None else answered

        if isinstance(failure, ProxyException):
            return _anthropic_error_json_response(
                with_litellm_call_id(failure, base_llm_response_processor.litellm_call_id), request
            )

        model_id: Final = _request_model_id(data)

        # Get headers
        headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=user_api_key_dict,
            call_id=base_llm_response_processor.litellm_call_id,
            model_id=model_id,
            version=version,
            response_cost=(
                failure_row_response_cost(base_llm_response_processor.data)
                if is_agentic_followup_failure(answered)
                else 0
            ),
            model_region=getattr(user_api_key_dict, "allowed_model_region", ""),
            request_data=data,
            timeout=getattr(failure, "timeout", None),
            litellm_logging_obj=None,
        )

        if isinstance(failure, HTTPException):
            return _anthropic_error_json_response(proxy_exception_from_http_exception(failure, headers), request)

        error_msg: Final = f"{failure}"
        return _anthropic_error_json_response(
            ProxyException(
                message=getattr(failure, "message", error_msg),
                type=openai_error_type(failure, error_status_code(failure, 500)),
                param=openai_error_param(failure),
                code=error_status_code(failure, 500),
                headers=headers,
                provider_specific_fields=relayed_provider_specific_fields(failure),
            ),
            request,
        )


def _requested_output_format(data: Mapping[str, JsonValue]) -> JsonValue:
    output_format: Final = data.get("output_format")
    output_config: Final = data.get("output_config")
    if isinstance(output_format, dict) or not isinstance(output_config, dict):
        return output_format
    return output_config.get("format")


_COUNTED_LITELLM_PARAMS: Final = (
    "additional_drop_params",
    "allowed_openai_params",
    "drop_params",
    "store",
    "extra_body",
    "chat_template_kwargs",
    "reasoning_effort",
    "previous_response_id",
    "conversation",
    "truncation",
    "instructions",
    "stop_sequences",
    "reasoning_summary",
    "reasoningSummary",
)


class _CountTokensBodyOptions(TypedDict):
    output_format: ReadOnly[JsonValue]
    context_management: ReadOnly[JsonValue]
    request_litellm_params: ReadOnly[Mapping[str, JsonValue]]
    count_options: ReadOnly[Mapping[str, JsonValue]]


def _count_tokens_body_options(data: Mapping[str, JsonValue], auto_drop_params: bool) -> _CountTokensBodyOptions:
    sent_params: Final[Mapping[str, JsonValue]] = {key: data[key] for key in _COUNTED_LITELLM_PARAMS if key in data}
    return {
        "output_format": _requested_output_format(data),
        "context_management": data.get("context_management"),
        "request_litellm_params": MappingProxyType(
            {"drop_params": True, **sent_params} if auto_drop_params else sent_params
        ),
        "count_options": MappingProxyType(
            without_dropped_paths(
                {name: data[name] for name in COUNT_TOKEN_OPTION_NAMES if name in data},
                data.get("additional_drop_params"),
            )
        ),
    }


_PROVIDER_COUNT_REPLY: Final[TypeAdapter[Mapping[str, object] | None]] = TypeAdapter(Mapping[str, object] | None)
_COUNT_REQUEST_FIELDS: Final[TypeAdapter[Mapping[str, object]]] = TypeAdapter(Mapping[str, object])


def _provider_context_management(response: TokenCountResponse) -> Mapping[str, object]:
    original: Final = _PROVIDER_COUNT_REPLY.validate_python(response.original_response)
    context_management: Final = original.get("context_management") if original is not None else None
    return {} if context_management is None else {"context_management": context_management}


@router.post(
    "/v1/messages/count_tokens",
    tags=["Anthropic Messages Token Counting"],
    dependencies=[Depends(user_api_key_auth)],
)
async def count_tokens(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # Used for auth
):
    """
    Count tokens for Anthropic Messages API format.
    
    This endpoint follows the Anthropic Messages API token counting specification.
    It accepts the same parameters as the /v1/messages endpoint but returns
    token counts instead of generating a response.
    
    Example usage:
    ```
    curl -X POST "http://localhost:4000/v1/messages/count_tokens?beta=true" \
      -H "Content-Type: application/json" \
      -H "Authorization: Bearer your-key" \
      -d '{
        "model": "claude-3-sonnet-20240229",
        "messages": [{"role": "user", "content": "Hello Claude!"}]
      }'
    ```
    
    Returns: {"input_tokens": <number>}
    """
    litellm_call_id: Final = resolve_litellm_call_id(request.headers.get(LITELLM_CALL_ID_HEADER))
    return await answered_with_litellm_call_id(
        _count_tokens(request, user_api_key_dict, litellm_call_id), litellm_call_id, request, fastapi_response
    )


async def _count_tokens(
    request: Request, user_api_key_dict: UserAPIKeyAuth, litellm_call_id: str
) -> JSONResponse | Mapping[str, object]:
    from litellm.proxy.proxy_server import count_request_tokens, general_settings_view, llm_router, proxy_config

    try:
        request_data: Final = await read_request_body(request=request)
        data: Final = dict[str, JsonValue](request_data)
        apply_best_effort_alias(data)

        # Extract required fields
        model_name: Final = data.get("model")
        messages: Final = data.get("messages", [])
        request_model: Final = model_name if isinstance(model_name, str) else None

        if not model_name:
            raise rejected_token_count(
                HTTPException(status_code=400, detail="model parameter is required"), litellm_call_id, request_model
            )

        if not messages:
            raise rejected_token_count(
                HTTPException(status_code=400, detail="messages parameter is required"), litellm_call_id, request_model
            )

        auto_drop_params: Final = should_auto_drop_params_for_agentic_cli(
            request.headers.get("user-agent", ""), "drop_params" in data, proxy_config
        )
        token_fields: Final = _token_count_fields(data, auto_drop_params, llm_router, user_api_key_dict.team_id)
        token_request: Final = (
            token_fields if isinstance(token_fields, ProxyException) else _token_count_request(token_fields)
        )
        if isinstance(token_request, ProxyException):
            return rejected_token_count(
                _anthropic_error_json_response(with_litellm_call_id(token_request, litellm_call_id), request),
                litellm_call_id,
                request_model,
            )

        token_response: Final = await count_request_tokens(
            request=token_request,
            call_endpoint=True,
            messages_format="anthropic",
            litellm_call_id=litellm_call_id,
            client_oauth_token=await forwarded_request_anthropic_oauth_token(request, general_settings_view()),
            caller=user_api_key_dict,
            request_routing=request_routing_metadata(
                request, _COUNT_REQUEST_FIELDS.validate_python(data), user_api_key_dict
            ),
            **_count_tokens_body_options(data, auto_drop_params),
        )
    except HTTPException as e:
        return _anthropic_error_json_response(
            proxy_exception_from_http_exception(e, litellm_call_id_headers(litellm_call_id) or {}), request
        )
    except ProxyException as e:
        return _anthropic_error_json_response(with_litellm_call_id(e, litellm_call_id), request)
    except Exception as e:
        answered: Final = with_answered_status(e)
        log_llm_api_exception(answered, litellm_call_id)
        return _anthropic_error_json_response(
            with_litellm_call_id(proxy_exception_from_route_error(answered), litellm_call_id), request
        )
    else:
        return {
            "input_tokens": token_response.total_tokens,
            **_provider_context_management(token_response),
            **count_source_fields(token_response),
        }


@router.post(
    "/api/event_logging/batch",
    tags=["[beta] Anthropic Event Logging"],
)
async def event_logging_batch(
    request: Request,
):
    """
    Stubbed endpoint for Anthropic event logging batch requests.

    This endpoint accepts event logging requests but does nothing with them.
    It exists to prevent 404 errors from Claude Code clients that send telemetry.
    """
    return {"status": "ok"}
