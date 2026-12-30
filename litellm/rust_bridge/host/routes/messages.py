from __future__ import annotations

import asyncio
import contextlib
import datetime
import errno
import functools
import http
import http.client
import inspect
import ipaddress
import json
import os
import socket
import ssl
import typing
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from types import MappingProxyType
from typing import (
    Final,
    NoReturn,
    TypeAlias,
    TypeVar,
    cast,  # noqa: TID251  # narrows native payloads to public TypedDicts
)
from urllib.parse import SplitResult, urlsplit

import httpx
from aiohttp import ClientPayloadError
from aiohttp.http_exceptions import ContentLengthError, TransferEncodingError
from pydantic import JsonValue, TypeAdapter, ValidationError
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm import anthropic_beta_headers_manager
from litellm._logging import verbose_logger
from litellm.caching.caching_handler import LLMCachingHandler
from litellm.constants import (
    ANTHROPIC_MESSAGES_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS,
    ANTHROPIC_MESSAGES_MAX_DETACHED_STREAM_DRAINS,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils import exception_mapping_utils
from litellm.litellm_core_utils.core_helpers import (
    as_str_mapping,
    drops_unsupported_params,
    normalize_drop_params,
    only,
    proxy_request_headers,
    require_attributes,
    stream_cost_injection_requested,
)
from litellm.litellm_core_utils.exception_mapping_utils import is_aws_credential_error, with_deployment_debug_info
from litellm.litellm_core_utils.get_llm_provider_logic import get_provider_affinity_header
from litellm.litellm_core_utils.get_provider_specific_headers import ProviderSpecificHeaderUtils
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import (
    priced_router_model_id,
    resolve_mantle_region_for_cost,
    resolve_vertex_location_for_cost,
    router_pricing_provider,
    sets_custom_rates_for_model,
    use_custom_pricing_for_model,
)
from litellm.litellm_core_utils.model_latest_aliases import is_model_latest_alias
from litellm.litellm_core_utils.per_call_pricing import per_call_model_info, request_set_prices
from litellm.litellm_core_utils.provider_affinity import (
    ANTHROPIC_MESSAGES_PROTOCOL_HEADERS,
    add_provider_affinity_header,
)
from litellm.litellm_core_utils.reasoning_effort_capability import deployment_reasoning_effort_levels
from litellm.litellm_core_utils.request_timeout_resolver import get_configured_request_timeout
from litellm.litellm_core_utils.url_utils import ensure_api_route, join_api_base
from litellm.llms.anthropic.common_utils import (
    AnthropicError,
    AnthropicModelInfo,
    anthropic_pass_through_api_base,
    drop_clear_thinking_edits_for_dropped_thinking,
    strip_provider_specific_fields_from_anthropic_messages,
    with_resolved_native_advisor_models,
)
from litellm.llms.anthropic.messages.convertible_blocks import reject_non_string_system_text
from litellm.llms.anthropic.messages.deferred_tools import (
    native_messages_deferred_tools_refusal,
    refusal_unless_dropped,
    unknown_deferred_tools_refusal,
)
from litellm.llms.anthropic.messages.native import handler
from litellm.llms.anthropic.messages.native import utils as native_utils
from litellm.llms.anthropic.messages.native.handler import (
    _bridge_target as _bridged,  # pyright: ignore[reportPrivateUsage]  # the handler's own bridge target
)
from litellm.llms.anthropic.messages.native.handler import (
    _BridgeTarget,  # pyright: ignore[reportPrivateUsage]  # the handler's own bridge target
    native_messages_config,
    with_deployment_output_effort,
)
from litellm.llms.anthropic.messages.native.handler import (
    _resolve_requested_provider as _requested_provider,  # pyright: ignore[reportPrivateUsage]  # the handler's own provider resolution
)
from litellm.llms.anthropic.messages.native.handler import (
    _sets_own_entra_credential as _own_entra_credential,  # pyright: ignore[reportPrivateUsage]  # the handler's own credential check
)
from litellm.llms.anthropic.messages.native.interceptors import MessagesInterceptor, get_messages_interceptors
from litellm.llms.anthropic.messages.native.utils import (
    cleaned_native_messages,
    continues_message_thread,
    diagnostics_refusal,
    message_thread_not_found_body,
    message_thread_unsupported_body,
    normalize_native_messages,
    prepare_native_messages,
)
from litellm.llms.anthropic.messages.safeguards import (
    SafeguardsEvaluator,
    StreamedSafeguardResults,
    native_route_classifies,
    with_safeguard_results,
)
from litellm.llms.anthropic.messages.utils import (
    current_messages_key_hash_stamp,
    is_reasoning_auto_summary_enabled,
    request_base_model,
)
from litellm.llms.anthropic.wif import get_anthropic_wif_token
from litellm.llms.base_llm.anthropic_messages.transformation import BaseAnthropicMessagesConfig
from litellm.llms.base_llm.auth.provider_oauth import provider_oauth_token
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.bedrock.chat.inference_profile_pricing import ApplicationProfilePricing, request_profile_pricing
from litellm.llms.bedrock.common_utils import (
    bedrock_capability_model,
    bedrock_price_region,
    bedrock_runtime_endpoint,
    ensure_bedrock_anthropic_messages_tool_names,  # pyright: ignore[reportUnknownVariableType]  # takes an untyped request dict
    normalize_custom_field_on_tools,  # pyright: ignore[reportUnknownVariableType]  # takes an untyped request dict
    normalize_tool_input_schema_types_for_bedrock_invoke,  # pyright: ignore[reportUnknownVariableType]  # takes an untyped request dict
)
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    credential_header_values,
    get_async_httpx_client,  # pyright: ignore[reportUnknownVariableType]  # its params dict is untyped
    get_ssl_configuration,
    mask_echoed_credentials,
    mask_sensitive_info,
)
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.llms.custom_httpx.llm_http_handler import (
    _merge_messages_header_sources as _merged_headers,  # pyright: ignore[reportPrivateUsage]  # the handler's own header merge
)
from litellm.responses.mcp.tool_precheck import may_name_litellm_mcp_gateway
from litellm.rust_bridge import _rust, detectors, execution, failures
from litellm.rust_bridge.execution import AsyncStream
from litellm.rust_bridge.host import cache, callbacks_legacy_python, http_transport
from litellm.rust_bridge.messages.entrypoints import MessagesStreamHead
from litellm.rust_bridge.public_call import NativeCall, known_params, optional_sequence, optional_str
from litellm.secret_managers.main import get_secret_str
from litellm.types.integrations.custom_logger import WEBSEARCH_CONVERTED_STREAM_KEY
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicMessagesResponse
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import (
    CallTypes,
    ProviderSpecificHeader,
    anthropic_wif_litellm_params,
    provider_oauth_litellm_params,
)
from litellm.utils import clamp_max_tokens, get_base_model_from_metadata

_RaisedT = TypeVar("_RaisedT", bound=Exception)
_METADATA: Final = TypeAdapter(dict[str, object])
_BODY_FIELDS: Final = frozenset(_rust.messages_optional_params())

WORKLOAD_IDENTITY_FIELDS: Final = anthropic_wif_litellm_params
ANTHROPIC_AUTH_FIELDS: Final = (*WORKLOAD_IDENTITY_FIELDS, *provider_oauth_litellm_params)


@dataclass(frozen=True, slots=True)
class MessagesSettings:
    drop_params: bool
    reasoning_auto_summary: bool
    additional_drop_params: Sequence[str]
    request_timeout: float | None
    drops_unsupported_params: bool
    model: str | None = None
    mock_response: Mapping[str, object] | None = None
    stream_cost_model: str | None = None
    extra_headers: Mapping[str, object] | None = None
    mcp_gateway: bool = False
    ascii_response_headers: bool = False
    joined_reads: bool = False
    ascii_request_headers: bool = True
    detached_drain_timeout: float | None = None
    detached_drain_limit: int | None = None
    connect_retry: bool = False
    pricing: PricingIdentity | None = None


class PricingIdentity(TypedDict):
    """The deployment facts ``Logging.response_cost_calculator`` prices a call with, read where it reads them."""

    deployment_id: ReadOnly[str | None]
    base_model: ReadOnly[str | None]
    region: ReadOnly[str | None]
    vertex_location: ReadOnly[str | None]
    data_residency: ReadOnly[str | None]


def response(value: Mapping[str, object]) -> AnthropicMessagesResponse:
    return cast(  # cast-ok: AnthropicMessagesResponse is a TypedDict over the normalized native payload
        AnthropicMessagesResponse,
        dict(value),
    )


def inferred_provider(model: str, api_base: str | None) -> str | None:
    """The provider Python's handler resolves for a call that names none, or None when the model
    carries no provider `get_llm_provider` knows."""
    try:
        _, provider, _, _ = litellm.get_llm_provider(model=model, api_base=api_base)
    except litellm.BadRequestError:
        return None
    return provider


def modify_max_tokens(
    model: object,
    args: tuple[object, ...],
    kwargs: dict[str, object],  # mutable-ok: the call's keyword view, rewritten in place as `@client` does
) -> None:
    unclamped: Final = kwargs.get("max_tokens")
    clamp_max_tokens(model, args, kwargs, CallTypes.anthropic_messages.value)
    if kwargs.get("max_tokens") != unclamped:
        cache.remember_unclamped(kwargs.get("litellm_logging_obj"), unclamped)


def _anthropic_metadata(params: Mapping[str, object]) -> Mapping[str, object]:
    metadata: Final = as_str_mapping(params.get("metadata"))
    if metadata is None:
        return params
    return {**params, "metadata": only(metadata, "user_id")}


def _without_unthought_edits(
    params: Mapping[str, object], request: Mapping[str, object], dropped: Sequence[str]
) -> Mapping[str, object]:
    if "thinking" not in dropped or request.get("thinking") is None:
        return params
    kept: Final = {**params}
    drop_clear_thinking_edits_for_dropped_thinking(
        kept, str(request["model"]), optional_str(request.get("custom_llm_provider")) or "anthropic"
    )
    return kept


def _body_fields(request: Mapping[str, object]) -> Mapping[str, object]:
    dropped: Final = handler.additional_drop_paths(request)
    params: Final = _anthropic_metadata(
        _without_unthought_edits(
            known_params(
                _BODY_FIELDS.difference(
                    dropped,
                    _dropped_thread(request),
                    () if _diagnostics_provider(request) is None else ("diagnostics",),
                ),
                request,
            ),
            request,
            dropped,
        )
    )
    stamp: Final = current_messages_key_hash_stamp()
    stamped_params: Final = (
        {
            **params,
            "metadata": {**(as_str_mapping(params.get("metadata")) or {}), "user_id": stamp.key_hash},
        }
        if stamp is not None
        else params
    )
    if deployment_reasoning_effort_levels(request.get("model_info")) is None:
        return stamped_params
    return _with_deployment_effort(stamped_params, request)


def _messages_config(request: Mapping[str, object]) -> tuple[str, BaseAnthropicMessagesConfig | None]:
    """The provider and Messages config of a call, as Python's handler resolves them."""
    model, provider, _, _ = _requested_provider(
        str(request["model"]), optional_str(request.get("custom_llm_provider")), _handler_params(request)
    )
    return str(provider), native_messages_config(
        model, provider, request.get("model_info"), optional_str(request.get("api_base")), request.get("base_model")
    )


def _thread_provider(request: Mapping[str, object]) -> str | None:
    """The provider of a call carrying a thread its Messages config cannot serve, as Python's handler
    resolves it, or None when the call carries no thread or its config serves threads."""
    if request.get("thread") is None:
        return None
    provider, config = _messages_config(request)
    if config is not None and config.supports_message_threads():
        return None
    return provider


def _diagnostics_provider(request: Mapping[str, object]) -> str | None:
    """The provider of a call carrying diagnostics its native Messages config rejects, or None."""
    if request.get("diagnostics") is None or "diagnostics" in handler.additional_drop_paths(request):
        return None
    provider, config = _messages_config(request)
    if config is None or config.supports_diagnostics():
        return None
    return provider


def _refuse_unsupported_diagnostics(request: Mapping[str, object], asynchronous: bool) -> None:
    """Python's handler refuses diagnostics its provider rejects, or drops them under drop_params."""
    provider: Final = _diagnostics_provider(request)
    if provider is None:
        return
    refusal: Final = diagnostics_refusal(provider, str(request["model"]), request.get("drop_params"))
    if refusal is None:
        return
    _flag_messages_call(request.get("litellm_logging_obj"), asynchronous)
    raise refusal


def _dropped_thread(request: Mapping[str, object]) -> tuple[str, ...]:
    return () if _thread_provider(request) is None else ("thread",)


def _thread_refusal(thread: object, provider: str, drop_params: object) -> AnthropicError | None:
    if continues_message_thread(thread):
        return AnthropicError(
            status_code=404,
            message=message_thread_not_found_body(
                f"message threads are not supported for provider {provider}, "
                "so this thread cannot be continued. Send the full conversation to start over"
            ),
        )
    if not drops_unsupported_params(drop_params):
        return AnthropicError(
            status_code=400,
            message=message_thread_unsupported_body(
                f"message threads are not supported for provider {provider}. "
                "Send the request without thread, or set drop_params to serve it without a server-side thread"
            ),
        )
    verbose_logger.warning(
        "Dropping thread for provider %s: message threads are not supported there, "
        "so the request is served without a server-side thread",
        provider,
    )
    return None


def _refuse_unsupported_thread(request: Mapping[str, object], asynchronous: bool) -> None:
    """Python's handler refuses a thread its provider cannot serve, or drops it under drop_params."""
    provider: Final = _thread_provider(request)
    if provider is None:
        return
    refusal: Final = _thread_refusal(request.get("thread"), provider, request.get("drop_params"))
    if refusal is None:
        return
    _flag_messages_call(request.get("litellm_logging_obj"), asynchronous)
    _raise_provider_refusal(refusal, request, provider)


def _refuse_unusable_deferred_tools(request: Mapping[str, object], asynchronous: bool) -> None:
    """Python's handler refuses a model_info.deferred_tools it cannot apply, or ignores it under drop_params."""
    model_info: Final = request.get("model_info")
    if (as_str_mapping(model_info) or {}).get("deferred_tools") is None:
        return
    drop_params: Final = drops_unsupported_params(request.get("drop_params"))
    provider, config = _messages_config(request)
    refusal: Final = refusal_unless_dropped(
        unknown_deferred_tools_refusal(model_info)
        or (None if config is None else native_messages_deferred_tools_refusal(model_info, provider)),
        drop_params,
    )
    if refusal is None:
        return
    _flag_messages_call(request.get("litellm_logging_obj"), asynchronous)
    _raise_provider_refusal(AnthropicError(status_code=400, message=refusal), request, provider)


def _raise_provider_refusal(refusal: AnthropicError, request: Mapping[str, object], provider: str) -> NoReturn:
    try:
        raise refusal
    except AnthropicError as provider_error:
        _exception_type(
            model=str(request["model"]),
            custom_llm_provider=provider,
            original_exception=provider_error,
            extra_kwargs={name: value for name, value in request.items() if name not in _ENTRY_PARAMS},
        )
        raise


def _shape_bedrock_tools(tools: object, model: str) -> None:
    """Python's Bedrock invoke transform shapes the caller's own tool dicts in place, so its logs show them shaped."""
    if not isinstance(tools, list):
        return
    from litellm.llms.bedrock.messages.invoke_transformations.anthropic_claude_transformation import (
        AmazonAnthropicClaudeMessagesConfig,
    )

    body: Final[dict[str, object]] = {"tools": tools}  # mutable-ok: the Bedrock transform helpers shape it in place
    AmazonAnthropicClaudeMessagesConfig()._remove_ttl_from_cache_control(  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]  # the transform's own in-place step
        anthropic_messages_request=body, model=model
    )
    normalize_custom_field_on_tools(body)
    normalize_tool_input_schema_types_for_bedrock_invoke(body)
    ensure_bedrock_anthropic_messages_tool_names(body)


def body_params(
    request: Mapping[str, object], asynchronous: bool, hooked: bool = False, shapes_invoke_tools: bool = False
) -> Mapping[str, object]:
    """`shapes_invoke_tools` is set by Rust for a Bedrock invoke call, whose Python transform shapes the caller's
    own tool dicts in place."""
    fields: Final = _with_native_advisor_models(_body_fields(request), request)
    if shapes_invoke_tools:
        _shape_bedrock_tools(
            fields.get("tools"),
            bedrock_capability_model(
                str(request["model"]).removeprefix("bedrock/"),
                request_base_model(request.get("base_model"), request.get("model_info")),
            ),
        )
    if not detectors.cache_control_injection(NativeCall(args=(), kwargs=request, base={})):
        return {**fields, "messages": request["messages"]} if hooked else fields
    messages, system, tools = _prompt_cached(request, asynchronous, hooked)
    return {
        **fields,
        "messages": messages,
        **({"system": system} if "system" in fields else {}),
        **(
            {"tools": with_resolved_native_advisor_models(tools, request)}
            if tools is not None and "tools" in fields
            else {}
        ),
    }


def _with_native_advisor_models(fields: Mapping[str, object], request: Mapping[str, object]) -> Mapping[str, object]:
    if "tools" not in fields:
        return fields
    return {**fields, "tools": with_resolved_native_advisor_models(fields["tools"], request)}


def _with_deployment_effort(params: Mapping[str, object], request: Mapping[str, object]) -> Mapping[str, object]:
    """Python's handler rounds the requested effort to the levels the deployment declares in
    `model_info.reasoning_effort_levels`, the one place a deployment, not the model, decides."""
    explicit_provider: Final = optional_str(request.get("custom_llm_provider"))
    try:
        model, provider, _, _ = litellm.get_llm_provider(
            model=str(request["model"]), custom_llm_provider=explicit_provider
        )
    except litellm.BadRequestError:
        return params
    return with_deployment_output_effort(
        params,
        model=model,
        custom_llm_provider=provider,
        kwargs=request,
        drop_params=litellm.drop_params is True or request.get("drop_params") is True,
    )


def cached_function() -> Callable[..., object]:
    return cast(  # cast-ok: the @client cache read names and checks the legacy handler it wraps
        "Callable[..., object]",
        handler.anthropic_messages,  # noqa: TID251  # the @client cache read names and checks the legacy handler it wraps
    )


_ENTRY: Final = cast(  # cast-ok: only the untyped handler's signature is read
    Callable[..., object],
    handler.anthropic_messages,  # noqa: TID251  # reads the handler's signature, never calls it
)
_HANDLER: Final = cast(  # cast-ok: only the untyped handler's signature is read
    Callable[..., object],
    handler.anthropic_messages_handler,  # noqa: TID251  # reads the handler's signature, never calls it
)
_ENTRY_PARAMS: Final = frozenset(inspect.signature(_ENTRY).parameters) - {"kwargs"}
_MAIN_NATIVE_ERROR_PROVIDERS: Final = frozenset({"anthropic"})
_HANDLER_PARAMS: Final = frozenset(inspect.signature(_HANDLER).parameters) - {"kwargs"}
_JsonBlocks: TypeAlias = list[dict[str, JsonValue]]
_Prepared: TypeAlias = tuple[_JsonBlocks, str | _JsonBlocks | None, Sequence[object] | None]
_SecretsRead: TypeAlias = list[tuple[str, str | None]]


def _prompt_cached(request: Mapping[str, object], asynchronous: bool, hooked: bool) -> _Prepared:
    model: Final = str(request["model"])
    provider: Final = optional_str(request.get("custom_llm_provider"))
    api_base: Final = optional_str(request.get("api_base"))
    tools: Final = cast(_JsonBlocks | None, request.get("tools"))  # cast-ok: handed on unchecked, as the handler does
    messages: Final = cast(_JsonBlocks, request["messages"])  # cast-ok: handed on unchecked, as the handler does
    system: Final = cast(  # cast-ok: handed on unchecked, as the handler does
        str | _JsonBlocks | None, request.get("system")
    )
    if not asynchronous:
        return _handler_prepared(
            request,
            messages,
            system,
            model=model,
            provider=provider,
            tools=tools,
            api_base=api_base,
            presanitized=False,
        )
    entry_kwargs: Final = {name: value for name, value in request.items() if name not in _ENTRY_PARAMS}
    if hooked:
        return _handler_prepared(
            entry_kwargs,
            messages,
            system,
            model=model,
            provider=handler.provider_after_pre_request_hooks(model, provider, entry_kwargs),
            tools=tools,
            api_base=api_base,
            presanitized=True,
        )
    entry_messages, entry_system = prepare_native_messages(
        messages, system, entry_kwargs, model=model, custom_llm_provider=provider, tools=tools, api_base=api_base
    )
    return _handler_prepared(
        entry_kwargs,
        entry_messages,
        entry_system,
        model=model,
        provider=handler.provider_after_pre_request_hooks(model, provider, entry_kwargs),
        tools=tools,
        api_base=api_base,
        presanitized=True,
    )


def _handler_prepared(
    call: Mapping[str, object],
    messages: _JsonBlocks,
    system: str | _JsonBlocks | None,
    *,
    model: str,
    provider: str | None,
    tools: _JsonBlocks | None,
    api_base: str | None,
    presanitized: bool,
) -> _Prepared:
    handler_kwargs: Final = {name: value for name, value in call.items() if name not in _HANDLER_PARAMS}
    prepared_messages, prepared_system = prepare_native_messages(
        messages,
        system,
        handler_kwargs,
        model=model,
        custom_llm_provider=provider,
        tools=tools,
        api_base=api_base,
        presanitized=presanitized,
    )
    return prepared_messages, prepared_system, handler.tools_marked_for_cache_points(tools, handler_kwargs)


_execute_pre_request_hooks: Final = cast(  # cast-ok: the handler's untyped pre-request hook loop
    Callable[..., Awaitable[dict[str, object]]],
    handler._execute_pre_request_hooks,  # pyright: ignore[reportPrivateUsage]  # the handler's own pre-request hook loop
)
_HOOKED_PARAMS: Final = (
    "tools",
    "stream",
    "metadata",
    "stop_sequences",
    "system",
    "temperature",
    "thinking",
    "tool_choice",
    "top_k",
    "top_p",
)


def runs_pre_request_hooks() -> bool:
    return detectors.overridden("async_pre_request_hook", litellm.callbacks) or any(
        isinstance(callback, CustomLogger) and "async_pre_request_hook" in vars(callback)
        for callback in litellm.callbacks
    )


def _unsupported(provider: str | None, model: str, unsupported: str) -> litellm.UnsupportedParamsError:
    return litellm.UnsupportedParamsError(
        message=(
            f"provider {provider} on /v1/messages runs only on the Rust path, which does not support {unsupported}"
        ),
        llm_provider=provider,
        model=model,
    )


async def pre_request_hooks(request: Mapping[str, object]) -> Mapping[str, object]:
    model: Final = str(request["model"])
    provider: Final = optional_str(request.get("custom_llm_provider"))
    tools: Final = cast(_JsonBlocks | None, request.get("tools"))  # cast-ok: handed on unchecked, as the handler does
    kwargs: Final = {name: value for name, value in request.items() if name not in _ENTRY_PARAMS}
    messages, system = prepare_native_messages(
        cast(_JsonBlocks, request["messages"]),  # cast-ok: handed on unchecked, as the handler does
        cast(str | _JsonBlocks | None, request.get("system")),  # cast-ok: handed on unchecked, as the handler does
        kwargs,
        model=model,
        custom_llm_provider=provider,
        tools=tools,
        api_base=optional_str(request.get("api_base")),
    )
    named: Final = {**{name: request.get(name) for name in _ENTRY_PARAMS}, "messages": messages, "system": system}
    hooked: Final = await _execute_pre_request_hooks(
        model=model,
        messages=messages,
        tools=tools,
        stream=cast(bool | None, named["stream"]),  # cast-ok: handed on unchecked, as the handler does
        custom_llm_provider=provider,
        tool_choice=named["tool_choice"],
        **kwargs,
    )
    for name in _HOOKED_PARAMS:
        named[name] = hooked.pop(name, named[name])
    hooked_provider: Final = handler.provider_after_pre_request_hooks(model, provider, hooked)
    hooked.pop("litellm_params", None)
    kwargs.update(hooked)
    requested_provider: Final = handler.provider_after_pre_request_hooks(model, provider, {})
    functools.partial(
        _HANDLER,
        **{name: value for name, value in named.items() if name in _HANDLER_PARAMS - {"custom_llm_provider"}},
        custom_llm_provider=hooked_provider,
        _litellm_messages_presanitized=True,
        **kwargs,
    )
    _python_handler_params({**named, **kwargs}, hooked_provider)
    if hooked_provider != requested_provider:
        raise _unsupported(requested_provider, model, f"a pre-request hook routing the call to {hooked_provider}")
    hooked_request: Final = {**named, **kwargs}
    lookup: Final = _profile_lookup(hooked_request)
    if lookup is not None:
        await lookup
    return hooked_request


def _intercepted_provider(request: Mapping[str, object]) -> str | None:
    return handler.provider_after_pre_request_hooks(
        str(request["model"]), optional_str(request.get("custom_llm_provider")), {}
    )


def has_interceptors() -> bool:
    return bool(get_messages_interceptors())


def short_circuits() -> bool:
    from litellm.integrations.websearch_interception.handler import WebSearchInterceptionLogger

    stock: Final[object] = WebSearchInterceptionLogger.try_short_circuit_search  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the logger annotates bare dicts
    return any(
        isinstance(callback, WebSearchInterceptionLogger) and type(callback).try_short_circuit_search is not stock  # pyright: ignore[reportUnknownMemberType]  # the logger annotates bare dicts
        for callback in litellm.callbacks
    )


def interceptor(request: Mapping[str, object]) -> MessagesInterceptor | None:
    tools: Final = cast(_JsonBlocks | None, request.get("tools"))  # cast-ok: handed on unchecked, as the handler does
    provider: Final = _intercepted_provider(request)
    return next((owner for owner in get_messages_interceptors() if owner.can_handle(tools, provider)), None)


def _entry_messages(
    request: Mapping[str, object],
    kwargs: dict[str, object],  # mutable-ok: the call's own kwargs, rewritten in place by the handler's normalizers
    hooked: bool,
) -> tuple[_JsonBlocks, str | _JsonBlocks | None]:
    messages: Final = cast(_JsonBlocks, request["messages"])  # cast-ok: handed on unchecked, as the handler does
    system: Final = cast(  # cast-ok: handed on unchecked, as the handler does
        str | _JsonBlocks | None, request.get("system")
    )
    if hooked:
        return messages, system
    return prepare_native_messages(
        messages,
        system,
        kwargs,
        model=str(request["model"]),
        custom_llm_provider=optional_str(request.get("custom_llm_provider")),
        tools=cast(_JsonBlocks | None, request.get("tools")),  # cast-ok: handed on unchecked, as the handler does
        api_base=optional_str(request.get("api_base")),
    )


def short_circuit(request: Mapping[str, object], stream: bool, hooked: bool) -> Awaitable[object]:
    kwargs: Final = {name: value for name, value in request.items() if name not in _ENTRY_PARAMS}
    messages, _ = _entry_messages(request, kwargs, hooked)
    return handler._try_websearch_short_circuit(  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType, reportUnknownVariableType]  # the handler's own short-circuit, which annotates bare dicts
        model=str(request["model"]),
        messages=messages,
        tools=cast(_JsonBlocks | None, request.get("tools")),  # cast-ok: handed on unchecked, as the handler does
        custom_llm_provider=_intercepted_provider(request),
        stream=stream or bool(kwargs.get(WEBSEARCH_CONVERTED_STREAM_KEY, False)),
        kwargs={**kwargs, "metadata": request.get("metadata")},
    )


def respond(owner: MessagesInterceptor, request: Mapping[str, object], stream: bool, hooked: bool) -> Awaitable[object]:
    model: Final = str(request["model"])
    tools: Final = cast(_JsonBlocks | None, request.get("tools"))  # cast-ok: handed on unchecked, as the handler does
    kwargs: Final = {name: value for name, value in request.items() if name not in _ENTRY_PARAMS}
    messages, system = _entry_messages(request, kwargs, hooked)
    handle: Final = cast(  # cast-ok: the interceptor answers with whatever the caller receives
        Callable[..., Awaitable[object]], owner.handle
    )
    return handle(
        model=model,
        messages=messages,
        tools=tools,
        stream=stream or kwargs.get("_websearch_interception_converted_stream", False),
        max_tokens=cast(int, request["max_tokens"]),  # cast-ok: admission requires an int max_tokens
        custom_llm_provider=_intercepted_provider(request),
        api_key=request.get("api_key"),
        api_base=request.get("api_base"),
        metadata=request.get("metadata"),
        stop_sequences=request.get("stop_sequences"),
        system=system,
        temperature=request.get("temperature"),
        thinking=request.get("thinking"),
        tool_choice=request.get("tool_choice"),
        top_k=request.get("top_k"),
        top_p=request.get("top_p"),
        **kwargs,
    )


def stream_hidden_params(headers: Sequence[tuple[str, str]], relayed: bool = False) -> Mapping[str, object]:
    """The stream's head. `relayed` says the stream runs through Python's native Messages relay,
    `BaseAnthropicMessagesStreamingIterator.async_sse_wrapper`, rather than its pass-through."""
    from litellm.llms.anthropic.messages.native.streaming_iterator import (
        anthropic_messages_stream_hidden_params,
    )

    head: Final = MessagesStreamHead(
        anthropic_messages_stream_hidden_params(callbacks_legacy_python.wire_headers(headers))
    )
    head.relayed = relayed
    return head


async def _unrequested_stream_delivered(
    stream: object,
    kwargs: dict[str, object],  # mutable-ok: the call's own kwargs, as `@client` hands them on
) -> object:
    try:
        delivered: Final = await callbacks_legacy_python.after_deployment_success(
            kwargs, stream, CallTypes.anthropic_messages.value
        )
        function: Final = cached_function()
        caching: Final = LLMCachingHandler(
            original_function=function,
            request_kwargs=kwargs,
            start_time=datetime.datetime.now(),  # noqa: DTZ005  # @client's naive start time
        )
        store: Final = cast(  # cast-ok: the handler leaves its original_function untyped
            Callable[..., Awaitable[None]], caching.async_set_cache
        )
        await store(result=delivered, original_function=function, kwargs=kwargs)
    except BaseException:
        from litellm.llms.anthropic.messages.native.streaming_iterator import aclose_if_supported

        await aclose_if_supported(stream)
        raise
    return delivered


def python_stream_types(head: object, kwargs: dict[str, object]) -> None:  # mutable-ok: the call's own kwargs
    """Has the head hand back the stream types Python returns: its streaming response, the cached replay a hit
    returns with the metadata `@client` stamps on it, or the cache writer a miss is wrapped in."""
    logger: Final = kwargs.get("litellm_logging_obj")
    if not isinstance(head, MessagesStreamHead):
        return
    head.python_types = True  # rebind-ok: the head carries it back
    if not isinstance(logger, LiteLLMLoggingObj):
        return
    head.logger = logger  # rebind-ok: the head carries it back
    hit: Final = cache.stream_hit(logger)
    if hit is None:
        head.cache_writer = functools.partial(cache.stream_writer, logger)  # rebind-ok: the head carries it back
        return
    served: Final = datetime.datetime.now(datetime.timezone.utc).astimezone().replace(tzinfo=None)
    callbacks_legacy_python.finalize(hit, logger, kwargs, logger.start_time, served, cache_hit=True)
    head.cached = hit  # rebind-ok: the head carries the cached stream back


def unrequested_stream(
    head: object,
    kwargs: dict[str, object],  # mutable-ok: the call's own kwargs, as `@client` hands them on
) -> None:
    if not isinstance(head, MessagesStreamHead):
        return
    deliver: Final = functools.partial(_unrequested_stream_delivered, kwargs=kwargs)
    head.deliver = deliver  # rebind-ok: the head carries the delivery back


_UPSTREAM_ARGS: Final = TypeAdapter(tuple[int, str])
_UPSTREAM_HEADERS: Final = TypeAdapter(list[tuple[str, str]])
_INVOCATION_METRICS: Final = "amazon-bedrock-invocationMetrics"
_CHUNK_JSON: Final = TypeAdapter(object)
_BODY_CUT: Final = TypeAdapter(tuple[int, int | None, bool])
_ERROR_CLASS: TypeAlias = Callable[..., Exception]
_GOOGLE_LOGIN_FAILURE: Final = TypeAdapter(tuple[str, str])
_validate_metadata: Final = cast(  # cast-ok: the handler's untyped metadata validator
    Callable[[object], object], handler.validate_anthropic_api_metadata
)
_mock_response: Final = cast(  # cast-ok: the handler's mock builder takes untyped messages
    Callable[..., Mapping[str, object]], native_utils.mock_response
)
_exception_type: Final = cast(  # cast-ok: the legacy public exception mapper is untyped
    Callable[..., Exception], exception_mapping_utils.exception_type
)
_BODY_READ_TIMEOUT: Final = "Timeout on reading data from socket"  # aiohttp's SocketTimeoutError text
_UNREACHABLE: Final = "could not reach the provider: "
_UNSENDABLE_HEADER: Final = "invalid request: failed to parse header value"
_AIOHTTP_UNSENDABLE_HEADER: Final = "Forbidden control character detected in headers. Potential header injection attack."  # aiohttp's `_safe_header` text
_TOO_MANY_REDIRECTS: Final = "upstream network error: error following redirect: too many redirects"
_SEND_FAILED: Final = "upstream network error: error sending request: client error (SendRequest): "
_DNS_FAILURE: Final = "failed to lookup address information: "
_HTTPX_DNS_ERRNO: Final = {
    "Name or service not known": socket.EAI_NONAME,
    "Temporary failure in name resolution": socket.EAI_AGAIN,
}
# rustls' text for a TLS peer that closed without `close_notify`, which is how a provider reached
# through a CONNECT tunnel closes before sending headers.
_TLS_CLOSED_WITHOUT_NOTIFY: Final = (
    "peer closed connection without sending TLS close_notify: "
    "https://docs.rs/rustls/latest/rustls/manual/_03_howto/index.html#unexpected-eof"
)
_TRANSPORT_TIMEOUTS: Final[Mapping[object, type[httpx.TimeoutException]]] = {
    "Connection": httpx.ConnectTimeout,
    "Read": httpx.ReadTimeout,
}
_MISSING_KEY: Final = (
    "Missing Anthropic API Key - A call is being made to anthropic but no key is set "
    "either in the environment variables or via params. Please set `ANTHROPIC_API_KEY` "
    "or `ANTHROPIC_AUTH_TOKEN` in your environment vars"
)


def _rejection(error: Exception, request: Mapping[str, object], request_provider: str, asynchronous: bool) -> Exception:
    """The error Python's handler raises for a request it refuses before sending it."""
    if getattr(error, "messages_unresolved_rejection", False):
        return _raised(
            litellm.BadRequestError(message=str(error), model=str(request["model"]), llm_provider=request_provider)
        )
    metadata: Final = request.get("metadata")
    if isinstance(metadata, dict):
        try:
            _validate_metadata(_METADATA.validate_python(metadata))
        except ValidationError as invalid:
            return invalid
    provider_rejection: Final = getattr(error, "messages_provider_rejection", None)
    model: Final = _provider_model(error, request, request_provider)
    if isinstance(provider_rejection, str):
        # Python's handler logs the route model before its provider config's transform refuses the call.
        log_resolved_call(request, request_provider, optional_str(getattr(error, "messages_logged_model", None)))
        _flag_messages_call(request.get("litellm_logging_obj"), asynchronous)
        rejection: Final = _provider_rejection(
            provider_rejection,
            getattr(error, "messages_provider_bad_request", False) is True,
            optional_str(getattr(error, "messages_provider", None)),
            request,
            request_provider,
            model,
        )
        if isinstance(rejection, litellm.BadRequestError):
            return rejection
        return _public_provider_error(rejection, error, request, request_provider)
    if getattr(error, "messages_unsupported_param", False):
        _flag_messages_call(request.get("litellm_logging_obj"), asynchronous)
        attributed_model: Final = getattr(error, "messages_unsupported_param_model", None)
        if isinstance(attributed_model, str):
            return litellm.UnsupportedParamsError(
                message=str(error), llm_provider=request_provider, model=attributed_model
            )
        return litellm.UnsupportedParamsError(message=str(error))
    named_provider: Final = optional_str(getattr(error, "messages_provider", None))
    return litellm.BadRequestError(
        message=str(error), model=model, llm_provider=request_provider if named_provider is None else named_provider
    )


def _provider_rejection(
    text: str,
    bad_request: bool,
    named_provider: str | None,
    request: Mapping[str, object],
    request_provider: str,
    model: str,
) -> Exception:
    """The Bedrock invoke config raises its own `BadRequestError`, which other configs' HTTP handler
    maps into their error class by its text. A config that raises it naming another provider, as
    the Mantle configs name `bedrock`, is one Rust names."""
    if not bad_request:
        return _config_error(400, text, (), request, request_provider)
    raised: Final = litellm.BadRequestError(
        message=text, model=model, llm_provider=request_provider if named_provider is None else named_provider
    )
    if request_provider == "bedrock" or named_provider is not None:
        return raised
    return _config_error(400, str(raised), (), request, request_provider)


def _timeout_text(phase: str, request: Mapping[str, object]) -> str:
    """`litellm.Timeout`'s text as Python's HTTP client raises it for the same timeout."""
    seconds: Final = request.get("timeout")
    logging_obj: Final = request.get("litellm_logging_obj")
    start_time: Final = getattr(logging_obj, "start_time", None)
    time_taken: Final = (
        round(
            (datetime.datetime.now() - start_time).total_seconds(),  # noqa: DTZ005  # the logger's start_time is naive local time
            3,
        )
        if isinstance(start_time, datetime.datetime)
        else None
    )
    return str(
        litellm.Timeout(
            message=f"{phase} timed out. Timeout passed={seconds}, time taken={time_taken} seconds",
            model="default-model-name",
            llm_provider="litellm-httpx-handler",
        )
    )


def _body_cut(received: int, expected: int | None, reset: bool) -> httpx.TransportError:
    if not http_transport.uses_aiohttp_transport():
        if reset:
            return httpx.ReadError("")
        detail: Final = (
            "incomplete chunked read" if expected is None else f"received {received} bytes, expected {expected}"
        )
        return httpx.RemoteProtocolError(f"peer closed connection without sending complete message body ({detail})")
    payload: Final = (
        TransferEncodingError("Not enough data to satisfy transfer length header.")
        if expected is None
        else ContentLengthError(
            f"Not enough data to satisfy content length header (received {received} of {expected} bytes)."
        )
    )
    completed: Final = f"Response payload is not completed: {payload!r}"
    text: Final = (
        f"{completed}. {ConnectionResetError(errno.ECONNRESET, os.strerror(errno.ECONNRESET))!r}"
        if reset
        else completed
    )
    payload_error: Final = ClientPayloadError(text)
    payload_error.__cause__ = payload
    read_error: Final = httpx.ReadError(text)
    read_error.__cause__ = payload_error
    read_error.__context__ = payload_error
    return read_error


@dataclass(frozen=True, slots=True)
class _ProviderCall:
    config: BaseAnthropicMessagesConfig
    model: str
    params: dict[str, object]  # mutable-ok: the config hooks take a params dict


def _provider_call(request: Mapping[str, object]) -> _ProviderCall | None:
    """The config, model and params Python's handler hands its provider config for the call."""
    model, provider, _, _ = _requested_provider(
        str(request["model"]), optional_str(request.get("custom_llm_provider")), _handler_params(request)
    )
    config: Final = native_messages_config(
        model, provider, request.get("model_info"), optional_str(request.get("api_base")), request.get("base_model")
    )
    if config is None:
        return None
    return _ProviderCall(config=config, model=model, params=dict(_python_handler_params(request, provider)))


def _complete_url(call: _ProviderCall, request: Mapping[str, object]) -> str:
    return call.config.get_complete_url(  # pyright: ignore[reportUnknownMemberType]  # the config's untyped params dicts
        api_base=optional_str(request.get("api_base")),
        api_key=optional_str(request.get("api_key")),
        model=call.model,
        optional_params=call.params,
        litellm_params=call.params,
        stream=request.get("stream") is True,
    )


def _signing_failure(kind: str, profile: str | None) -> Exception | None:
    """The exception Python's AWS signing raises for a credential failure whose outcome needs no STS,
    IMDS or secret manager call. botocore's environment provider raises `PartialCredentialsError`
    for an access key without its secret, where Rust's default chain finds nothing."""
    from botocore.exceptions import NoCredentialsError, ProfileNotFound

    from litellm.llms.bedrock.base_aws_llm import AwsAuthError

    if kind == "web_identity_reference":
        return AwsAuthError(status_code=400, message="Invalid web identity token reference.")
    if kind == "missing_web_identity_token":
        return AwsAuthError(status_code=401, message="OIDC token could not be retrieved from secret manager.")
    if kind == "no_credentials" and not os.environ.get("AWS_ACCESS_KEY_ID"):
        return NoCredentialsError()
    if kind == "profile_not_found" and profile is not None:
        return ProfileNotFound(profile=profile)
    return None


def _sts_failure(failure: object) -> Exception | None:
    """The exception Python's AWS credential code lets through for an STS call that failed, which the
    Bedrock Mantle signer does not wrap: botocore's own class, or `AwsAuthError` for a refused web identity token."""
    from botocore.exceptions import ClientError, EndpointConnectionError

    from litellm.llms.bedrock.base_aws_llm import AwsAuthError

    if not isinstance(failure, _rust.StsFailure):
        return None
    if failure.kind == "invalid_web_identity_token":
        return AwsAuthError(status_code=401, message=f"AWS STS rejected the web identity token: {failure.message}")
    if failure.kind == "rejected":
        return ClientError({"Error": {"Code": failure.code, "Message": failure.message}}, failure.operation)
    return EndpointConnectionError(endpoint_url="AWS STS") if failure.kind == "unreachable" else None


def _python_signing_failure(request: Mapping[str, object]) -> Exception | None:
    # TODO: Rust migration: this reruns Python's signing to produce the exception for credential failures Rust
    # does not name yet. Have Rust name each kind (as it does for `profile_not_found`) and drop the replay.
    call: Final = _provider_call(request)
    if call is None:
        return None
    try:
        call.config.sign_request(  # pyright: ignore[reportUnknownMemberType]  # the config's untyped params dicts
            headers={},
            optional_params=call.params,
            request_data={},
            api_base=_complete_url(call, request),
            api_key=optional_str(request.get("api_key")),
            model=call.model,
            stream=request.get("stream") is True,
            fake_stream=False,
        )
    except Exception as python_failure:  # noqa: BLE001  # the exception Python's signing raises is the answer
        return python_failure
    return None


def _bedrock_credential_failure(
    error: Exception, request: Mapping[str, object], request_provider: str
) -> Exception | None:
    """The exception Python's bedrock config raises while signing a call whose credentials Rust
    could not acquire, from botocore's `NoCredentialsError` to an STS or `AwsAuthError` failure. A failure
    Rust does not name runs Python's signing again for its exception."""
    from litellm.llms.bedrock.base_aws_llm import AwsAuthError
    from litellm.llms.bedrock_mantle.common_utils import MANTLE_AUTH_FAILED, BedrockMantleAuthError

    kind: Final = getattr(error, "messages_credential_failure", None)
    if not isinstance(kind, str):
        return None
    known: Final = _signing_failure(kind, optional_str(getattr(error, "messages_missing_profile", None)))
    if request_provider == "bedrock_mantle":
        sts: Final = _sts_failure(getattr(error, "messages_sts_failure", None))
        if sts is not None:
            return _raised(sts)
        if isinstance(known, AwsAuthError):
            return _raised(known)
        if kind in ("no_credentials", "profile_not_found"):
            return _raised(BedrockMantleAuthError())
        replayed: Final = _python_signing_failure(request)
        return _raised(
            replayed if replayed is not None and is_aws_credential_error(replayed) else ValueError(MANTLE_AUTH_FAILED)
        )
    if known is not None:
        return _raised(known)
    if kind == "unavailable":
        from botocore.exceptions import NoCredentialsError

        sts_failure: Final = _sts_failure(getattr(error, "messages_sts_failure", None))
        if sts_failure is not None:
            return _raised(sts_failure)
        signing_failure: Final = _python_signing_failure(request)
        return _raised(signing_failure if signing_failure is not None else NoCredentialsError())
    return _python_signing_failure(request)


def _sent_base(
    error: Exception, request: Mapping[str, object], request_provider: str, secrets_read: _SecretsRead
) -> str | None:
    """The base the call was sent to: azure_ai's falls back to the `AZURE_API_BASE` the host read
    to send it and anthropic's to its default. Bedrock's is the origin Rust could not connect to,
    which can differ from the caller's `api_base` (Mantle rebuilds a public host in its region)."""
    origin: Final = optional_str(getattr(error, "messages_connect_origin", None))
    if origin is not None and request_provider in ("bedrock", "bedrock_mantle"):
        return origin
    api_base: Final = request.get("api_base")
    if isinstance(api_base, str) and (api_base or request_provider != "azure_ai"):
        return api_base
    if request_provider == "anthropic":
        return anthropic_pass_through_api_base()
    if request_provider == "azure_ai":
        return dict(secrets_read).get("AZURE_API_BASE")
    return None


def _connect_failure(
    error: Exception, request: Mapping[str, object], request_provider: str, secrets_read: _SecretsRead
) -> str | None:
    rust_error_text: Final = str(error)
    base: Final = _sent_base(error, request, request_provider, secrets_read)
    if base is None:
        return None
    refused: Final = "tcp connect error: Connection refused" in rust_error_text
    dns_reason: Final = rust_error_text.rsplit(_DNS_FAILURE, 1)[1] if _DNS_FAILURE in rust_error_text else None
    tls_eof: Final = rust_error_text.endswith("tls handshake eof")
    if not http_transport.uses_aiohttp_transport():
        if refused:
            return "All connection attempts failed"
        dns_errno: Final = None if dns_reason is None else _HTTPX_DNS_ERRNO.get(dns_reason)
        if dns_errno is not None:
            return f"[Errno {dns_errno}] {dns_reason}"
        return "" if tls_eof else None
    url: Final = httpx.URL(base)
    port: Final = url.port or (443 if url.scheme == "https" else 80)
    if refused:
        try:
            address: Final = ipaddress.ip_address(url.host)
        except ValueError:
            return None
        peer: Final = (str(address), port) if address.version == 4 else (str(address), port, 0, 0)
        return _aiohttp_connect_failure(url, port, request, f"Connect call failed {peer}")
    if dns_reason is not None:
        return _aiohttp_connect_failure(url, port, request, dns_reason)
    if tls_eof:
        return _aiohttp_connect_failure(url, port, request, None)
    return None


def _aiohttp_connect_failure(url: httpx.URL, port: int, request: Mapping[str, object], reason: str | None) -> str:
    ssl_verify: Final = request.get("ssl_verify")
    ssl_config: Final = get_ssl_configuration(ssl_verify if isinstance(ssl_verify, bool | str) else None)
    return f"Cannot connect to host {url.host}:{port} ssl:{'default' if ssl_config is True else ssl_config} [{reason}]"


@functools.cache
def _google_login_failure_classes() -> Mapping[str, _ERROR_CLASS]:
    """The classes a Vertex AI login Rust could not complete may raise, by the name Rust gives."""
    from google.auth import exceptions as google_exceptions

    return MappingProxyType(
        {
            "ValueError": ValueError,
            "OSError": OSError,
            "google.auth.exceptions.DefaultCredentialsError": google_exceptions.DefaultCredentialsError,
            "google.auth.exceptions.MalformedError": google_exceptions.MalformedError,
            "google.auth.exceptions.InvalidValue": google_exceptions.InvalidValue,
            "google.auth.exceptions.InvalidResource": google_exceptions.InvalidResource,
            "google.auth.exceptions.RefreshError": google_exceptions.RefreshError,
            "google.auth.exceptions.TransportError": google_exceptions.TransportError,
            "google.auth.exceptions.OAuthError": google_exceptions.OAuthError,
        }
    )


def _google_login_failure(error: Exception) -> Exception | None:
    """The exception Python's `VertexBase.load_auth` raises for a Vertex AI login Rust could not
    complete, from the class and text Rust names."""
    try:
        name, message = _GOOGLE_LOGIN_FAILURE.validate_python(getattr(error, "messages_google_login_failure", None))
    except ValidationError:
        return None
    login_failure: Final = _google_login_failure_classes().get(name)
    return None if login_failure is None else login_failure(message)


def _transport_failure(
    error: Exception, request: Mapping[str, object], request_provider: str, secrets_read: _SecretsRead
) -> str | None:
    """The text Python's HTTP client raises for a call that failed before any response arrived."""
    body_cut: Final = getattr(error, "messages_body_cut", None)
    if body_cut is not None:
        return str(_body_cut(*_BODY_CUT.validate_python(body_cut)))
    rust_error: Final = str(error)
    if rust_error == _UNSENDABLE_HEADER and request_provider not in _MAIN_NATIVE_ERROR_PROVIDERS:
        # httpx names the header value in its text, which may be a credential.
        return _AIOHTTP_UNSENDABLE_HEADER if http_transport.uses_aiohttp_transport() else rust_error
    if rust_error == _TOO_MANY_REDIRECTS:
        return "Exceeded maximum allowed redirects."
    if rust_error.startswith(_SEND_FAILED):
        reset: Final = rust_error.endswith(f"Connection reset by peer (os error {errno.ECONNRESET})")
        closed: Final = rust_error.endswith("connection closed before message completed") or (
            request_provider == "vertex_ai" and rust_error.endswith(_TLS_CLOSED_WITHOUT_NOTIFY)
        )
        if http_transport.uses_aiohttp_transport():
            if reset:
                return str(ConnectionResetError(errno.ECONNRESET, os.strerror(errno.ECONNRESET)))
            return "Server disconnected" if closed else rust_error
        if reset:
            return ""
        return "Server disconnected without sending a response." if closed else rust_error
    if not rust_error.startswith(_UNREACHABLE):
        return None
    connect: Final = _connect_failure(error, request, request_provider, secrets_read)
    return rust_error if connect is None else connect


def _upstream_failure(
    error: Exception, request: Mapping[str, object]
) -> tuple[int, str, Sequence[tuple[str, str]]] | None:
    """The status, text and headers Python's HTTP client reports for the same failure."""
    timeout_phase: Final = getattr(error, "messages_timeout", None)
    if isinstance(timeout_phase, str):
        return 408, _timeout_text(timeout_phase, request), ()
    try:
        status, text = _UPSTREAM_ARGS.validate_python(error.args)
        headers: Final = _UPSTREAM_HEADERS.validate_python(getattr(error, "headers", None))
    except ValidationError:
        return None
    masked: Final = mask_echoed_credentials(mask_sensitive_info(text), _sent_credentials(request))
    if not headers:
        return status, masked, headers
    # Python's `MaskedHTTPStatusError` drops the wire's content-encoding and states the decoded body's
    # length before masking, which httpx states only for a non-empty body.
    rebuilt: Final = httpx.Response(
        status,
        content=text.encode(),
        headers=[
            (name, value) for name, value in headers if name.lower() not in ("content-encoding", "content-length")
        ],
    )
    return status, masked, tuple(rebuilt.headers.items())


def _sent_credentials(request: Mapping[str, object]) -> tuple[str, ...]:
    api_key: Final = optional_str(request.get("api_key"))
    return (
        *(() if api_key is None else (api_key,)),
        *credential_header_values(as_str_mapping(request.get("headers"))),
        *credential_header_values(as_str_mapping(request.get("extra_headers"))),
    )


def _provider_error(
    error: Exception, request: Mapping[str, object], request_provider: str, secrets_read: _SecretsRead
) -> Exception | None:
    """The provider exception Python's `_handle_error` builds for the same failure."""
    transport: Final = _transport_failure(error, request, request_provider, secrets_read)
    failure: Final = _upstream_failure(error, request) if transport is None else (500, transport, ())
    if failure is None:
        return None
    status, text, headers = failure
    provider_error: Final = _config_error(status, text, headers, request, request_provider)
    if transport is not None and isinstance(provider_error, BaseLLMException):
        # Python's `_handle_error` gives a failure without a response the status 500.
        provider_error.status_code_is_synthesized = True
    return provider_error


def _config_error(
    status: int,
    text: str,
    headers: Sequence[tuple[str, str]],
    request: Mapping[str, object],
    request_provider: str,
) -> Exception:
    api_base: Final = request.get("api_base")
    config: Final = native_messages_config(
        str(request["model"]).removeprefix(f"{request_provider}/"),
        request_provider,
        request.get("model_info"),
        api_base if isinstance(api_base, str) else None,
        request.get("base_model"),
    )
    if config is None:
        return AnthropicError(status_code=status, message=text, headers=httpx.Headers(headers))
    return cast(_ERROR_CLASS, config.get_error_class)(  # cast-ok: the config's untyped headers parameter
        error_message=text, status_code=status, headers=dict(headers)
    )


def _mapped_kwargs(
    request: Mapping[str, object], request_provider: str
) -> dict[str, object]:  # mutable-ok: the legacy mapper takes a dict
    """What the exception mapping reads for the debug info. A provider mapped as Python's handler maps it
    reads the entry's `**kwargs`, so the named `api_base` adds no API Base line. Anthropic, by the owner's
    ruling, keeps main's native mapping of the whole call, which names the `api_base`."""
    if request_provider in _MAIN_NATIVE_ERROR_PROVIDERS:
        return dict(request)
    return {name: value for name, value in request.items() if name not in _ENTRY_PARAMS}


def _public_provider_error(
    provider_error: Exception, error: Exception, request: Mapping[str, object], request_provider: str
) -> Exception:
    try:
        return _exception_type(
            model=str(request["model"]),
            custom_llm_provider=request_provider,
            original_exception=provider_error,
            extra_kwargs=_mapped_kwargs(request, request_provider),
        )
    except Exception as mapped:  # noqa: BLE001  # exception_type raises the mapped public error
        mapped.__context__ = error
        return mapped


def _provider_model(error: Exception, request: Mapping[str, object], request_provider: str) -> str:
    """The model the provider config resolved the call to: the one Rust names, else the request's own."""
    named: Final = optional_str(getattr(error, "messages_provider_model", None))
    return named if named is not None else str(request["model"]).removeprefix(f"{request_provider}/")


def log_resolved_call(request: Mapping[str, object], request_provider: str, model: str | None = None) -> None:
    """Tells the logger the resolved call, as Python's handler does before its provider config
    transforms the request: under `model` when Rust names it, else the request's own."""
    logger: Final = request.get("litellm_logging_obj")
    if not isinstance(logger, LiteLLMLoggingObj):
        return
    callbacks_legacy_python.update_logging(
        logger,
        kwargs={name: value for name, value in request.items() if name != "metadata"},
        model=model if model is not None else str(request["model"]).removeprefix(f"{request_provider}/"),
        optional_params=dict(_logged_optional_params(request)),
        litellm_params={"model_info": request.get("model_info"), **_body_fields(request)},
        custom_llm_provider=request_provider,
    )


def _logged_optional_params(request: Mapping[str, object]) -> Mapping[str, object]:
    model_id: Final = optional_str(request.get("model_id"))
    fields: Final = _body_fields(request)
    return fields if model_id is None else {**fields, "model_id": model_id}


def _with_deployment_debug_info(error: Exception, request: Mapping[str, object], request_provider: str) -> Exception:
    logger: Final = request.get("litellm_logging_obj")
    if not isinstance(logger, LiteLLMLoggingObj):
        return error
    details: Final = logger.model_call_details
    provider: Final = details.get("custom_llm_provider")
    return with_deployment_debug_info(
        error,
        logger.model,
        provider if isinstance(provider, str) and provider else request_provider,
        details.get("litellm_params"),
    )


def _raised(error: _RaisedT) -> _RaisedT:
    """`error` raised through a Python frame, so its failure log carries a traceback as the one Python raises does."""
    try:
        raise error
    except Exception:  # noqa: BLE001  # catches only the exception it just raised
        return error


def _raised_like_python(error: _RaisedT, request_provider: str) -> _RaisedT:
    """`error` raised through a Python frame, as Python's handler raises it. Anthropic, by the owner's ruling,
    keeps main's native route, which hands the exception back unraised, without a traceback."""
    return error if request_provider in _MAIN_NATIVE_ERROR_PROVIDERS else _raised(error)


class _ChunkPayload(typing.Protocol):
    def pop(self, key: str, default: Mapping[str, object], /) -> object: ...


def _chunk_parser_failure(text: str) -> Exception:
    try:
        require_attributes(_CHUNK_JSON.validate_python(json.loads(text)), _ChunkPayload, "pop").pop(
            _INVOCATION_METRICS, {}
        )
    except Exception as error:  # noqa: BLE001  # the chunk parser's own failure is what Python raised
        return error
    return ValueError(text)


def _json_failure(text: str) -> Exception:
    try:
        json.loads(text)
    except json.JSONDecodeError as error:
        return error
    return ValueError(text)


def bedrock_stream_raise(kind: str, arguments: Sequence[object]) -> Exception:
    """The exception Python's Bedrock stream decoder raised unmapped for a body it could not parse."""
    from botocore import eventstream

    raises: Final[Mapping[str, Callable[..., Exception]]] = {
        "ChecksumMismatch": eventstream.ChecksumMismatch,
        "InvalidHeadersLength": eventstream.InvalidHeadersLength,
        "InvalidPayloadLength": eventstream.InvalidPayloadLength,
        "DuplicateHeader": eventstream.DuplicateHeader,
        "InvalidJson": _json_failure,
        "NotAnObject": _chunk_parser_failure,
    }
    return _raise_with(raises[kind], arguments)


def _raise_with(factory: Callable[..., Exception], arguments: Sequence[object]) -> Exception:
    return factory(*arguments)


def stream_failure(error: BaseException, request: Mapping[str, object], request_provider: str) -> BaseException:
    """Python's Bedrock Messages stream raises a failure after its head with the deployment's debug info."""
    if request_provider in _MAIN_NATIVE_ERROR_PROVIDERS or not isinstance(error, Exception):
        return error
    return _with_deployment_debug_info(error, request, request_provider)


def _bedrock_stream_error(error: Exception, request: Mapping[str, object]) -> Exception | None:
    """Python's Bedrock stream decoder raises its `BedrockError` as built, unmapped."""
    try:
        status, text = _UPSTREAM_ARGS.validate_python(error.args)
        headers: Final = _UPSTREAM_HEADERS.validate_python(getattr(error, "headers", None))
    except ValidationError:
        return None
    return _config_error(status, text, headers, request, "bedrock")


def map_failure(
    error: Exception,
    request: Mapping[str, object],
    request_provider: str,
    asynchronous: bool = False,
    secrets_read: _SecretsRead | None = None,
) -> Exception:
    """Raises what Python's Messages handler raises for the same failure. `secrets_read` are the
    secrets the host read to send the call, such as azure_ai's `AZURE_API_BASE`."""
    if request_provider == "bedrock" and getattr(error, "messages_stream_failure", False):
        stream_error: Final = _bedrock_stream_error(error, request)
        if stream_error is not None:
            return stream_error
    if getattr(error, "messages_timeout", None) == "Body":
        # Python reads a stream's body outside its HTTP client's error mapping, so the transport's
        # own timeout reaches the caller unmapped.
        return _with_deployment_debug_info(
            httpx.ReadTimeout(_BODY_READ_TIMEOUT if http_transport.uses_aiohttp_transport() else ""),
            request,
            request_provider,
        )
    body_cut: Final = getattr(error, "messages_body_cut", None)
    if body_cut is not None and request.get("stream") is True:
        # Python reads a stream's body outside its HTTP client's error mapping, so a body the
        # connection cut short reaches the caller as its transport raised it.
        return _with_deployment_debug_info(_body_cut(*_BODY_CUT.validate_python(body_cut)), request, request_provider)
    transport_timeout: Final = _TRANSPORT_TIMEOUTS.get(getattr(error, "messages_timeout", None))
    if transport_timeout is not None:
        # Python's `litellm.Timeout` is raised while handling httpx's own timeout, which the proxy's
        # failure spend reads to bill a read timeout's prompt.
        chained: Final = transport_timeout(str(error))
        error.__context__ = chained  # rebind-ok: Python chains the transport timeout as the exception context
    if getattr(error, "messages_late_rejection", False):
        log_resolved_call(request, request_provider, _provider_model(error, request, request_provider))
    if getattr(error, "messages_python_raised", False):
        # Python's request transform raises this builtin exception unmapped, e.g. the TypeError
        # of comparing a string max_tokens while capping the thinking budget.
        _flag_messages_call(request.get("litellm_logging_obj"), asynchronous)
        return _raised_like_python(error, request_provider)
    if getattr(error, "messages_request_error", False):
        return _rejection(error, request, request_provider, asynchronous)
    if getattr(error, "messages_refused_reply", False):
        return litellm.APIError(
            status_code=500,
            message=str(error),
            llm_provider=request_provider,
            model=_provider_model(error, request, request_provider),
        )
    if getattr(error, "messages_missing_credential", False):
        return _raised_like_python(
            litellm.AuthenticationError(
                message=optional_str(getattr(error, "messages_missing_param", None)) or _MISSING_KEY,
                llm_provider=request_provider,
                model=str(
                    getattr(error, "messages_raised_model", str(request["model"]).removeprefix(f"{request_provider}/"))
                ),
            ),
            request_provider,
        )
    google_login_failure: Final = _google_login_failure(error) if request_provider == "vertex_ai" else None
    if google_login_failure is not None:
        return map_token_failure(_raised(google_login_failure), request, request_provider, asynchronous)
    credential_failure: Final = (
        _bedrock_credential_failure(error, request, request_provider)
        if request_provider in ("bedrock", "bedrock_mantle")
        else None
    )
    if credential_failure is not None:
        log_resolved_call(request, request_provider, _provider_model(error, request, request_provider))
        return map_token_failure(credential_failure, request, request_provider, asynchronous)
    provider_error: Final = _provider_error(error, request, request_provider, secrets_read or [])
    if provider_error is None:
        return failures.map_native_failure(
            error,
            str(request["model"]),
            request_provider,
            _mapped_kwargs(request, request_provider),
            optional_str(request.get("api_base")),
        )
    return _public_provider_error(provider_error, error, request, request_provider)


def _drop_params(kwargs: Mapping[str, object]) -> bool:
    return bool(litellm.drop_params) or normalize_drop_params(kwargs.get("drop_params")) is True


def _python_handler_params(request: Mapping[str, object], custom_llm_provider: object) -> GenericLiteLLMParams:
    return GenericLiteLLMParams(
        **{name: value for name, value in request.items() if name not in _HANDLER_PARAMS},
        api_key=request.get("api_key"),
        api_base=request.get("api_base"),
        custom_llm_provider=custom_llm_provider,
    )


def _resolved_provider(request: Mapping[str, object]) -> str | None:
    return optional_str(request.get("custom_llm_provider")) or inferred_provider(
        str(request["model"]), optional_str(request.get("api_base"))
    )


def failure_provider(request: Mapping[str, object]) -> str:
    return _resolved_provider(request) or "anthropic"


def filters_beta_headers(
    model: str, custom_llm_provider: str | None, api_base: str | None, base_model: str | None
) -> bool:
    """Whether the call's provider config filters the caller's `anthropic-beta` before Python's client encodes it."""
    config: Final = native_messages_config(
        model.removeprefix(f"{custom_llm_provider}/"), custom_llm_provider, None, api_base, base_model
    )
    return config is not None and config.should_filter_anthropic_beta_headers()


def loaded_beta_headers_config() -> Mapping[str, object] | None:
    return anthropic_beta_headers_manager.loaded_beta_headers_config()


def load_beta_headers_config_in_background() -> None:
    anthropic_beta_headers_manager.load_beta_headers_config_in_background()


def record_guardrail(public: Mapping[str, object], request: Mapping[str, object]) -> None:
    logger: Final = _logger(request)
    if logger is not None:
        logger.record_native_bedrock_guardrail(public)


def _scope_provider_specific_header(request: Mapping[str, object]) -> None:
    scoped: Final = request.get("provider_specific_header")
    if scoped is None:
        return
    ProviderSpecificHeaderUtils.get_provider_specific_headers(
        provider_specific_header=cast(  # cast-ok: the handler hands the caller's value on unvalidated
            ProviderSpecificHeader | None, scoped
        ),
        custom_llm_provider=_resolved_provider(request),
        native_anthropic_messages=True,
    )


def _python_messages_url(api_base: str | None) -> str:
    """`AnthropicMessagesConfig.get_complete_url`, untrimmed, whose `urlsplit` raises a bare
    ValueError for a base it cannot split (``Invalid IPv6 URL``)."""
    return ensure_api_route(AnthropicModelInfo.get_api_base(api_base) or "https://api.anthropic.com", "v1/messages")


def _raise_as_python_does(request: Mapping[str, object], asynchronous: bool) -> None:
    iter(cast(Iterable[object], request.get("messages")))  # cast-ok: iterated unchecked, as Python's handler does
    tools: Final = request.get("tools")
    if tools is not None and not isinstance(tools, list | tuple) and has_interceptors():
        interceptor(request)
    _python_handler_params(request, request.get("custom_llm_provider"))
    # Python's handler scopes the caller's provider_specific_header before it builds any header, so
    # a value of the wrong shape raises its own error (a str: "'str' object has no attribute 'get'"),
    # and then builds the URL, unmapped.
    logger: Final = request.get("litellm_logging_obj")
    try:
        _scope_provider_specific_header(request)
    except Exception:
        _flag_messages_call(logger, asynchronous)
        raise
    api_base: Final = request.get("api_base")
    if not isinstance(api_base, str) or _resolved_provider(request) != "anthropic":
        return
    try:
        _python_messages_url(api_base)
    except ValueError:
        log_resolved_call(request, "anthropic")
        _flag_messages_call(logger, asynchronous)
        raise


def settings(
    kwargs: Mapping[str, object], request: Mapping[str, object] | None = None, asynchronous: bool = False
) -> dict[str, object]:
    if request is not None:
        _raise_as_python_does(request, asynchronous)
    aiohttp: Final = http_transport.uses_aiohttp_transport()
    configured: Final = MessagesSettings(
        drop_params=_drop_params(kwargs),
        reasoning_auto_summary=is_reasoning_auto_summary_enabled(),
        additional_drop_params=handler.additional_drop_paths(kwargs),
        request_timeout=get_configured_request_timeout(),
        drops_unsupported_params=drops_unsupported_params(kwargs.get("drop_params")),
        ascii_response_headers=aiohttp,
        joined_reads=aiohttp,
        detached_drain_timeout=ANTHROPIC_MESSAGES_DETACHED_STREAM_DRAIN_TIMEOUT_SECONDS if asynchronous else None,
        detached_drain_limit=ANTHROPIC_MESSAGES_MAX_DETACHED_STREAM_DRAINS if asynchronous else None,
        connect_retry=asynchronous,
    )
    if request is None:
        return asdict(configured)
    call_settings: Final = _with_call_settings(configured, request, kwargs.get("litellm_logging_obj"))
    if call_settings.mock_response is None and not call_settings.mcp_gateway:
        _refuse_unsupported_thread(request, asynchronous)
        _refuse_unsupported_diagnostics(request, asynchronous)
        _refuse_unusable_deferred_tools(request, asynchronous)
    return asdict(call_settings)


def _flag_messages_call(logger: object, asynchronous: bool) -> None:
    if not isinstance(logger, LiteLLMLoggingObj):
        return
    logger.model_call_details.setdefault("litellm_params", {})[CallTypes.aanthropic_messages.value] = asynchronous


@dataclass(frozen=True, slots=True)
class _Completed:
    value: object

    def send(self, _value: object) -> execution.Complete:
        return execution.Complete(self.value)

    def throw(self, error: BaseException) -> execution.Step:
        raise error

    def close(self) -> None:
        return None


def sync_respond(request: Mapping[str, object]) -> _Completed | None:
    _ = cleaned_native_messages(
        optional_sequence(request.get("messages")) or (),
        request.get("drop_params"),
        model=str(request["model"]),
        custom_llm_provider=optional_str(request.get("custom_llm_provider")),
    )
    reject_non_string_system_text(
        request.get("system"),
        request.get("drop_params"),
        str(request["model"]),
        optional_str(request.get("custom_llm_provider")),
    )
    logger: Final = request.get("litellm_logging_obj")
    mock: Final = _mock(request, logger, asynchronous=False)
    if mock is not None:
        _flag_messages_call(logger, asynchronous=False)
        return _Completed(response(mock))
    served: Final = gateway(request, asynchronous=False)
    return None if served is None else _Completed(served)


def _handler_params(request: Mapping[str, object]) -> GenericLiteLLMParams:
    return GenericLiteLLMParams(
        **{name: value for name, value in request.items() if name not in _HANDLER_PARAMS},
        api_key=optional_str(request.get("api_key")),
        api_base=optional_str(request.get("api_base")),
        custom_llm_provider=optional_str(request.get("custom_llm_provider")),
    )


def _requested_model(request: Mapping[str, object]) -> str:
    model, _, _, _ = _requested_provider(
        str(request["model"]), optional_str(request.get("custom_llm_provider")), _handler_params(request)
    )
    return model


def _model_without_latest_alias(request: Mapping[str, object], model: str, custom_llm_provider: str | None) -> str:
    if not is_model_latest_alias(model, custom_llm_provider):
        return model
    resolved, provider, _, _ = _requested_provider(model, custom_llm_provider, _handler_params(request))
    prefix, separator, _ = model.partition("/")
    return f"{prefix}/{resolved}" if separator and prefix == provider else resolved


def _mock(request: Mapping[str, object], logger: object, asynchronous: bool) -> Mapping[str, object] | None:
    mock: Final = request.get("mock_response")
    if not mock or not isinstance(mock, str):
        return None
    _validate_metadata(request.get("metadata"))
    messages: Final = request.get("messages")
    max_tokens: Final = request.get("max_tokens")
    model: Final = _requested_model(request)
    try:
        return dict(
            _mock_response(
                model=model,
                messages=messages if isinstance(messages, list) else [],
                max_tokens=max_tokens if isinstance(max_tokens, int) else 0,
                mock_response=mock,
            )
        )
    except Exception:
        _flag_messages_call(logger, asynchronous)
        raise


def _stream_cost_model(request: Mapping[str, object]) -> str | None:
    if request.get("stream") is not True or not stream_cost_injection_requested(proxy_request_headers(request)):
        return None
    return _requested_model(request)


def _affinity_extra_headers(
    request: Mapping[str, object], model: str, explicit_provider: str | None
) -> Mapping[str, object] | None:
    api_base: Final = optional_str(request.get("api_base"))
    anthropic_header: Final = get_provider_affinity_header(AnthropicModelInfo.get_api_base(api_base))
    other_header: Final = get_provider_affinity_header(api_base)
    configured: Final = request.get("provider_affinity_header") is not None
    if not configured and anthropic_header is None and other_header is None:
        return None
    provider: Final = explicit_provider or inferred_provider(model, api_base)
    default_header: Final = anthropic_header if provider == "anthropic" else other_header
    if not configured and default_header is None:
        return None
    headers: Final = as_str_mapping(request.get("headers"))
    extra_headers: Final = as_str_mapping(request.get("extra_headers"))
    merged: Final = _merged_headers(
        headers,
        extra_headers,
        ProviderSpecificHeaderUtils.get_provider_specific_headers(
            provider_specific_header=cast(  # cast-ok: the handler hands the caller's value on unvalidated
                ProviderSpecificHeader | None, request.get("provider_specific_header")
            ),
            custom_llm_provider=provider,
            native_anthropic_messages=True,
        ),
    )
    try:
        added: Final = add_provider_affinity_header(
            merged, _handler_params(request), default_header, ANTHROPIC_MESSAGES_PROTOCOL_HEADERS
        )
    except ValueError as affinity_error:
        raise litellm.BadRequestError(
            message=str(affinity_error), model=model, llm_provider=provider or ""
        ) from affinity_error
    affinity: Final = {name: value for name, value in added.items() if name not in merged}
    if not affinity:
        return None
    return dict(_merged_headers(headers, extra_headers, affinity))


def _with_call_settings(
    configured: MessagesSettings, request: Mapping[str, object], logger: object
) -> MessagesSettings:
    explicit_provider: Final = optional_str(request.get("custom_llm_provider"))
    model: Final = _model_without_latest_alias(request, str(request["model"]), explicit_provider)
    mock: Final = _mock(request, logger, asynchronous=True)
    if mock is not None:
        return replace(configured, model=model, mock_response=mock)
    model_id: Final = _invoked_model_id(request)
    profile: Final = _profile_pricing(request) if isinstance(logger, LiteLLMLoggingObj) else None
    profile_model: Final = None if profile is None else profile.settled_model_id()
    if isinstance(logger, LiteLLMLoggingObj):
        logger.set_price_region(_bedrock_price_region(request))
        _price_like_chat(request, logger, model_id, profile_model)
    return replace(
        configured,
        model=model,
        stream_cost_model=_stream_cost_model(request),
        extra_headers=_affinity_extra_headers(request, model, explicit_provider),
        mcp_gateway=_takes_mcp_gateway(request),
        pricing=_pricing_identity(
            request, logger, profile_model, profile_pending=profile is not None and profile_model is None
        ),
    )


def _bedrock_price_region(request: Mapping[str, object]) -> str | None:
    if _resolved_provider(request) != "bedrock":
        return None
    api_base: Final = optional_str(request.get("api_base"))
    return bedrock_price_region(
        "invoke", _requested_model(request), api_base or bedrock_runtime_endpoint(request), request
    )


def _invoked_model_id(request: Mapping[str, object]) -> str | None:
    model_id: Final = request.get("model_id")
    if model_id is None or isinstance(model_id, str):
        return model_id
    if _resolved_provider(request) != "bedrock":
        return None
    raise litellm.BadRequestError(
        message=f"model_id must be a string naming the Bedrock model or profile to call, got {type(model_id).__name__}",
        model=str(request["model"]),
        llm_provider="bedrock",
    )


def _price_like_chat(
    request: Mapping[str, object], logger: LiteLLMLoggingObj, model_id: str | None, profile_model: str | None
) -> None:
    provider: Final = _resolved_provider(request)
    logger.set_per_call_pricing(
        None if provider is None else per_call_model_info(_requested_model(request), provider, request, "chat"),
        request_set_prices(request),
    )
    if model_id is not None:
        logger.price_as_invoked_model(model_id)
    if profile_model is not None:
        logger.price_as_base_model(profile_model)


def _priced_by_rates(request: Mapping[str, object]) -> bool:
    return use_custom_pricing_for_model(litellm_params=request) or router_pricing_provider(request) is not None


def _priced_another_way(request: Mapping[str, object]) -> bool:
    return _invoked_model_id(request) is not None or _priced_by_rates(request)


def _configured_base_model(request: Mapping[str, object]) -> str | None:
    return get_base_model_from_metadata(model_call_details={"litellm_params": request})


def _with_named_credential(request: Mapping[str, object]) -> Mapping[str, object]:
    from litellm.litellm_core_utils.credential_accessor import CredentialAccessor

    name: Final = request.get("litellm_credential_name")
    return {**CredentialAccessor.get_credential_values(name), **request} if isinstance(name, str) and name else request


def profile_lookup(request: Mapping[str, object]) -> Coroutine[object, object, str | None] | None:
    return None if runs_pre_request_hooks() else _profile_lookup(request)


def _profile_lookup(request: Mapping[str, object]) -> Coroutine[object, object, str | None] | None:
    pricing: Final = _profile_pricing(request)
    return None if pricing is None else pricing.amodel_id()


def _profile_pricing(request: Mapping[str, object]) -> ApplicationProfilePricing | None:
    resolved: Final = _with_named_credential(request)
    if (
        resolved.get("mock_response") is not None
        or sets_custom_rates_for_model(litellm_params=resolved)
        or _configured_base_model(resolved) is not None
    ):
        return None
    return request_profile_pricing(str(resolved["model"]), _resolved_provider(resolved), resolved)


def price_if_settled(request: Mapping[str, object]) -> None:
    logger: Final = request.get("litellm_logging_obj")
    pricing: Final = _profile_pricing(request) if isinstance(logger, LiteLLMLoggingObj) else None
    model_id: Final = None if pricing is None else pricing.settled_model_id()
    if isinstance(logger, LiteLLMLoggingObj) and model_id is not None:
        logger.price_as_base_model(model_id)


def _pricing_identity(
    request: Mapping[str, object], logger: object, profile_model: str | None, profile_pending: bool
) -> PricingIdentity | None:
    """What the Rust route prices the call with, or ``None`` for a call ``completion_cost`` prices another way: custom
    pricing, a pricing provider override, an invoked Bedrock model id, or a profile lookup still running, whose model
    ``price_if_settled`` hands the logger once Bedrock answers. The deployment facts come from this attempt's routed
    request, since on the proxy the logger still names the previous attempt's deployment during a retry or a
    fallback."""
    if not isinstance(logger, LiteLLMLoggingObj) or profile_pending or _priced_another_way(request):
        return None
    # Let the same logger price stream events and final spend. The native meter only
    # knows token rates and cannot tell covered usage from paid overage.
    if request.get("anthropic_auth_type") == "claude_subscription":
        return None
    provider: Final = _resolved_provider(request)
    data_residency: Final = request.get("data_residency")
    model: Final = _requested_model(request)
    configured_base_model: Final = _configured_base_model(request)
    return PricingIdentity(
        deployment_id=priced_router_model_id(request),
        base_model=configured_base_model if configured_base_model is not None else profile_model,
        region=resolve_mantle_region_for_cost(custom_llm_provider=provider, litellm_params=request, model=model)
        or (logger.price_region if provider == "bedrock" else None),
        vertex_location=resolve_vertex_location_for_cost(
            custom_llm_provider=provider,
            litellm_params=request,
            optional_params=request,
            model=model,
        ),
        data_residency=data_residency if isinstance(data_residency, str) else None,
    )


def _takes_mcp_gateway(request: Mapping[str, object]) -> bool:
    tools: Final = optional_sequence(request.get("tools"))
    return not request.get("_skip_mcp_handler", False) and bool(tools) and may_name_litellm_mcp_gateway(tools)


MessagesResult: TypeAlias = AnthropicMessagesResponse | Iterator[bytes] | AsyncIterator[object]


def gateway(
    request: Mapping[str, object], asynchronous: bool, hooked: bool = False
) -> Coroutine[object, object, MessagesResult] | None:
    if not _takes_mcp_gateway(request):
        return None
    model: Final = str(request["model"])
    provider: Final = optional_str(request.get("custom_llm_provider"))
    api_base: Final = optional_str(request.get("api_base"))
    tools: Final = cast(_JsonBlocks, request.get("tools"))  # cast-ok: handed on unchecked, as the handler does
    messages: Final = cast(_JsonBlocks, request["messages"])  # cast-ok: handed on unchecked, as the handler does
    system: Final = cast(  # cast-ok: handed on unchecked, as the handler does
        str | _JsonBlocks | None, request.get("system")
    )
    if not asynchronous:
        return _gateway(request, messages, system, model=model, provider=provider, tools=tools, presanitized=False)
    entry_kwargs: Final = {name: value for name, value in request.items() if name not in _ENTRY_PARAMS}
    entry_messages, entry_system = (
        (messages, system)
        if hooked
        else prepare_native_messages(
            messages, system, entry_kwargs, model=model, custom_llm_provider=provider, tools=tools, api_base=api_base
        )
    )
    return _gateway(
        {**request, **entry_kwargs, "is_async": True},
        entry_messages,
        entry_system,
        model=model,
        provider=handler.provider_after_pre_request_hooks(model, provider, entry_kwargs),
        tools=tools,
        presanitized=True,
    )


def _gateway(
    call: Mapping[str, object],
    messages: _JsonBlocks,
    system: str | _JsonBlocks | None,
    *,
    model: str,
    provider: str | None,
    tools: _JsonBlocks,
    presanitized: bool,
) -> Coroutine[object, object, MessagesResult]:
    kwargs: Final = {name: value for name, value in call.items() if name not in _HANDLER_PARAMS}
    api_key: Final = optional_str(call.get("api_key"))
    api_base: Final = optional_str(call.get("api_base"))
    prepared_messages, prepared_system = prepare_native_messages(
        messages,
        system,
        kwargs,
        model=model,
        custom_llm_provider=provider,
        tools=tools,
        api_base=api_base,
        presanitized=presanitized,
    )
    metadata: Final = _validate_metadata(call.get("metadata"))
    is_async: Final = kwargs.pop("is_async", False)
    logging_obj: Final = kwargs.get("litellm_logging_obj")
    litellm_params: Final = GenericLiteLLMParams(
        **kwargs, api_key=api_key, api_base=api_base, custom_llm_provider=provider
    )
    resolved_model, resolved_provider, dynamic_api_key, dynamic_api_base = _requested_provider(
        model, provider, litellm_params
    )
    if isinstance(logging_obj, LiteLLMLoggingObj):
        logging_obj.model_call_details["agentic_loop_params"] = {
            "model": model,
            "custom_llm_provider": resolved_provider,
        }
        logging_obj.model_call_details.setdefault("litellm_params", {})[CallTypes.aanthropic_messages.value] = is_async
        logging_obj.model_call_details["websearch_interception_converted_stream"] = bool(
            kwargs.get(WEBSEARCH_CONVERTED_STREAM_KEY, False)
        )
    bridge: Final = _bridged(
        _BridgeTarget(model=model, api_key=api_key, api_base=api_base),
        _BridgeTarget(
            model=resolved_model,
            api_key=None if _own_entra_credential(litellm_params) else dynamic_api_key,
            api_base=dynamic_api_base,
        ),
        resolved_provider,
    )
    kwargs.pop("_skip_mcp_handler", False)
    from litellm.llms.anthropic.messages.native.mcp_handler import anthropic_messages_with_mcp

    return anthropic_messages_with_mcp(
        max_tokens=cast(int, call["max_tokens"]),  # cast-ok: handed on unchecked, as the handler does
        messages=prepared_messages,
        model=resolved_model,
        metadata=metadata,
        stop_sequences=call.get("stop_sequences"),
        stream=call.get("stream", False),
        system=prepared_system,
        temperature=call.get("temperature"),
        thinking=call.get("thinking"),
        tool_choice=call.get("tool_choice"),
        tools=tools,
        top_k=call.get("top_k"),
        top_p=call.get("top_p"),
        container=call.get("container"),
        api_key=bridge.api_key,
        api_base=bridge.api_base,
        client=call.get("client"),
        custom_llm_provider=resolved_provider,
        **kwargs,
    )


def inject_stream_cost(frames: bytes, model: str, request: Mapping[str, object]) -> object:
    from litellm.litellm_core_utils.stream_cost_injection import process_chunk_with_cost_injection

    logger: Final = request.get("litellm_logging_obj")
    logging_obj: Final = logger if isinstance(logger, LiteLLMLoggingObj) else None
    return process_chunk_with_cost_injection(
        frames,
        model,
        logging_obj,
        request_headers=proxy_request_headers(
            as_str_mapping(logging_obj.model_call_details.get("litellm_params")) if logging_obj else None
        ),
    )


def azure_ad_token(arguments: Mapping[str, object]) -> str:
    from litellm.llms.azure.common_utils import get_azure_ad_token

    return get_azure_ad_token(_handler_params(arguments)) or ""


def map_token_failure(
    error: Exception, request: Mapping[str, object], request_provider: str, asynchronous: bool = False
) -> Exception:
    """Python's handler maps a litellm exception or an AWS credential error raised while it gets the call's
    credential, and lets any other exception through as raised."""
    _flag_messages_call(request.get("litellm_logging_obj"), asynchronous)
    if not isinstance(error, BaseLLMException) and not is_aws_credential_error(error):
        return error
    return _public_provider_error(error, error, request, request_provider)


def azure_ad_token_failure(error: Exception) -> Exception:
    """What `get_azure_ad_token` logs and raises when its token provider fails with `error`."""
    from litellm.llms.azure.common_utils import azure_ad_token_failure as python_failure

    verbose_logger.error("Error calling Azure AD token provider: %s", error)
    failure: Final = python_failure(error)
    failure.__cause__ = error
    return _raised(failure)


def non_string_azure_ad_token(token: object) -> TypeError:
    """What `get_azure_ad_token` logs and raises when its token provider returns `token`, not a string."""
    verbose_logger.error("Azure AD token provider returned non-string value: %s", type(token))
    return _raised(TypeError(f"Azure AD token must be a string, got {type(token)}"))


def entra_token_failure(reason: str) -> Exception:
    """What `get_azure_ad_token` raises when azure-identity's `ClientSecretCredential` fails for `reason`."""
    from azure.core.exceptions import ClientAuthenticationError

    return azure_ad_token_failure(ClientAuthenticationError(message=f"Authentication failed: {reason}"))


def requests_proxy_unreachable(host: str, port: int, code: int) -> str:
    """What `requests` reports when it cannot open a connection to its proxy."""
    from urllib3.connection import HTTPSConnection
    from urllib3.exceptions import NewConnectionError, ProxyError

    refused: Final = NewConnectionError(
        HTTPSConnection(host, port), f"Failed to establish a new connection: [Errno {code}] {os.strerror(code)}"
    )
    return str(ProxyError(_PROXY_UNREACHABLE, refused))


def requests_proxy_unresolved(host: str, port: int, code: int, lookup: str) -> str:
    """What `requests` reports when the name of its proxy does not resolve."""
    from urllib3.connection import HTTPSConnection
    from urllib3.exceptions import NameResolutionError, ProxyError

    unresolved: Final = NameResolutionError(host, HTTPSConnection(host, port), socket.gaierror(code, lookup))
    return str(ProxyError(_PROXY_UNREACHABLE, unresolved))


def requests_proxy_authentication_required() -> str:
    """What `requests` reports when its proxy answers the tunnel with 407."""
    from urllib3.exceptions import ProxyError

    status: Final = http.HTTPStatus.PROXY_AUTHENTICATION_REQUIRED
    return str(ProxyError(_PROXY_UNREACHABLE, OSError(f"Tunnel connection failed: {status.value} {status.phrase}")))


def requests_proxy_disconnected() -> str:
    """What `requests` reports when the tunnel through its proxy closes before the token response."""
    from urllib3.exceptions import ProxyError

    return str(ProxyError(_PROXY_UNREACHABLE, http.client.RemoteDisconnected(_REMOTE_CLOSED)))


def requests_connection_aborted(code: int | None) -> str:
    """What `requests` reports when the connection is reset (errno `code`) or closed (None) before an answer."""
    from urllib3.exceptions import ProtocolError

    cause: Final = http.client.RemoteDisconnected(_REMOTE_CLOSED) if code is None else OSError(code, os.strerror(code))
    return str(ProtocolError("Connection aborted.", cause))


def requests_tls_eof() -> str:
    """What `requests` reports when the connection ends inside the TLS handshake, as this build's `ssl` words it."""
    incoming: Final = ssl.MemoryBIO()
    handshake: Final = ssl.create_default_context().wrap_bio(incoming, ssl.MemoryBIO(), server_hostname="eof.invalid")
    with contextlib.suppress(ssl.SSLWantReadError):
        handshake.do_handshake()
    incoming.write_eof()
    try:
        handshake.do_handshake()
    except ssl.SSLError as eof:
        return str(eof)
    raise AssertionError("a handshake over a closed connection completed")


def requests_certificate_rejected(reason: str) -> str:
    """What `requests` reports when OpenSSL rejects the server certificate for `reason`."""
    site: Final = requests_tls_eof().rsplit(" ", 1)[-1]
    return f"[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: {reason} {site}"


def requests_read_timeout(host: str, port: int) -> str:
    """What `requests` reports when azure-identity's default read timeout passes with no answer."""
    from azure.core.configuration import ConnectionConfiguration
    from urllib3 import HTTPSConnectionPool
    from urllib3.exceptions import ReadTimeoutError

    seconds: Final = ConnectionConfiguration().read_timeout
    return str(ReadTimeoutError(HTTPSConnectionPool(host, port), None, f"Read timed out. (read timeout={seconds})"))


_PROXY_UNREACHABLE: Final = "Unable to connect to proxy"
_REMOTE_CLOSED: Final = "Remote end closed connection without response"


def entra_token_response_failure(status: int, headers: Sequence[tuple[str, str]], body: bytes) -> Exception | None:
    """What `get_azure_ad_token` raises when the token endpoint gave a native client secret flow this
    final answer, read by azure-identity's own `ClientSecretCredential` replaying it."""
    from azure.core.exceptions import ClientAuthenticationError

    from litellm.rust_bridge.host.routes.entra_replay import replayed_credential

    with replayed_credential(status, tuple(headers), body) as credential:
        try:
            credential.get_token(_ENTRA_SCOPE)
        except ClientAuthenticationError as error:
            return azure_ad_token_failure(error)
    return None


_ENTRA_SCOPE: Final = "https://cognitiveservices.azure.com/.default"


def workload_identity_token(params: Mapping[str, object], api_base: str | None) -> str | None:
    litellm_params: Final = GenericLiteLLMParams(**params)
    return get_anthropic_wif_token(dict(litellm_params), api_base, "")


def client_credentials_token(params: Mapping[str, object], api_base: str | None, model: str) -> str | None:
    return provider_oauth_token(params, api_base=api_base, provider="anthropic", model=model)


class RawTransportFailure(Exception):
    def __init__(self, error: Exception) -> None:
        super().__init__(str(error))
        self.error = error


@dataclass(frozen=True, slots=True)
class Sent:
    status: int
    headers: Sequence[tuple[str, str]]
    text: str | None = None
    chunks: AsyncIterator[bytes] | None = None
    rejection: httpx.HTTPStatusError | None = None


def _unsendable_api_base(api_base: object) -> bool:
    """A caller api_base the native URL parser rejects or reads otherwise than httpx and aiohttp
    (no http(s) scheme, whitespace, control or non-ASCII characters, credentials, no host or a port
    Python cannot read): Python's client decides what such a URL does, from a relative-URL error to
    a request on the host it finds."""
    if not isinstance(api_base, str) or not api_base:
        return False
    return not (
        api_base.isascii()
        and api_base.isprintable()
        and " " not in api_base
        and api_base.lower().startswith(("http://", "https://"))
        and _plain_authority(api_base)
    )


def _plain_authority(api_base: str) -> bool:
    try:
        parts: Final = urlsplit(api_base)
    except ValueError:
        return True
    return bool(parts.hostname) and parts.username is None and _readable_port(parts)


def _readable_port(parts: SplitResult) -> bool:
    try:
        return parts.port is None or parts.port >= 0
    except ValueError:
        return False


def _sent_api_base(request: Mapping[str, object]) -> tuple[object, _SecretsRead]:
    """The base Python's URL builder reads, and the secrets read to find it: azure_ai falls back to
    `AZURE_API_BASE` and anthropic to `ANTHROPIC_API_BASE` then `ANTHROPIC_BASE_URL`, each read
    once, which the native route then reuses."""
    api_base: Final = request.get("api_base")
    if api_base or "model" not in request:
        return api_base, []
    provider: Final = _resolved_provider(request)
    if provider == "anthropic":
        return _anthropic_environment_base()
    if provider != "azure_ai":
        return api_base, []
    environment: Final = get_secret_str("AZURE_API_BASE")
    return environment, [("AZURE_API_BASE", environment)]


def _anthropic_environment_base() -> tuple[str | None, _SecretsRead]:
    api_base: Final = get_secret_str("ANTHROPIC_API_BASE")
    if api_base:
        return api_base, [("ANTHROPIC_API_BASE", api_base)]
    base_url: Final = get_secret_str("ANTHROPIC_BASE_URL")
    return base_url, [("ANTHROPIC_API_BASE", api_base), ("ANTHROPIC_BASE_URL", base_url)]


def transport_handler(request: Mapping[str, object]) -> tuple[AsyncHTTPHandler | None, _SecretsRead]:
    """The client the call sends through (None for the native one), and the secrets read to choose
    it, which the native route reuses rather than reading them again."""
    client: Final = request.get("client")
    if isinstance(client, AsyncHTTPHandler):
        return client, []
    if http_transport.sends_through_python(client, request.get("timeout")):
        return get_async_httpx_client(llm_provider=litellm.LlmProviders.ANTHROPIC), []
    api_base, read = _sent_api_base(request)
    if not _unsendable_api_base(api_base):
        return None, read
    return get_async_httpx_client(llm_provider=litellm.LlmProviders.ANTHROPIC), read


def decoding_failure(message: str, request: Mapping[str, object], request_provider: str) -> Exception:
    error: Final = httpx.DecodingError(message)
    if request.get("stream") is True:
        # Python's stream iterator attaches the deployment's debug info. Anthropic, by the owner's ruling,
        # keeps main's native route, which raises the decoding error bare.
        if request_provider in _MAIN_NATIVE_ERROR_PROVIDERS:
            return error
        return _with_deployment_debug_info(error, request, request_provider)
    return map_transport_failure(error, request, request_provider)


def unencodable_header(value: bytes, received: bool) -> Exception:
    text: Final = value.decode("utf-8", "surrogateescape" if received else "surrogatepass")
    try:
        text.encode("ascii")
    except UnicodeEncodeError as unencodable:
        return unencodable
    return ValueError(text)


def unsendable_url(message: str) -> Exception:
    """The `InvalidURL` Python's HTTP client raises for a URL it will not send, with the text Rust wrote."""
    return httpx.InvalidURL(message)


def _sent_url(request: Mapping[str, object], url: str) -> str:
    """The native URL builder trims the caller's api_base; Python sends it as given."""
    api_base: Final = request.get("api_base")
    if not isinstance(api_base, str) or api_base == api_base.strip() or not _unsendable_api_base(api_base):
        return url
    provider: Final = _resolved_provider(request)
    if provider not in ("anthropic", "bedrock"):
        return url
    if provider == "bedrock":
        trimmed: Final = f"{api_base.strip().rstrip('/')}/"
        return join_api_base(api_base, url.removeprefix(trimmed)) if url.startswith(trimmed) else url
    try:
        return _python_messages_url(api_base) if url == _python_messages_url(api_base.strip()) else url
    except ValueError:  # a base urlsplit cannot split keeps the URL the native builder made
        return url


async def transport_send(
    handler: AsyncHTTPHandler,
    request: Mapping[str, object],
    url: str,
    headers: Sequence[tuple[str, str]],
    body: bytes,
    stream: bool,
) -> Sent:
    try:
        response: Final = await handler.post(  # pyright: ignore[reportUnknownMemberType]  # the handler's untyped dict params
            url=_sent_url(request, url),
            headers=dict(headers),
            data=body,
            stream=stream,
            logging_obj=cast(  # cast-ok: the call's logger, handed on as Python's handler hands it
                "LiteLLMLoggingObj | None", request.get("litellm_logging_obj")
            ),
            timeout=cast(  # cast-ok: the call's timeout as the handler resolved it for the post
                "float | httpx.Timeout | None", request.get("timeout")
            ),
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as rejection:
        try:
            text: Final = rejection.response.text
        except Exception as unreadable:  # noqa: BLE001  # Python's retry check raises it from its except block, unmapped
            raise RawTransportFailure(unreadable) from None
        return Sent(rejection.response.status_code, rejection.response.headers.multi_items(), text, None, rejection)
    if stream:
        return Sent(response.status_code, response.headers.multi_items(), chunks=response.aiter_bytes())
    return Sent(response.status_code, response.headers.multi_items(), text=response.text)


def map_transport_failure(error: Exception, request: Mapping[str, object], request_provider: str) -> Exception:
    api_base: Final = request.get("api_base")
    config: Final = native_messages_config(
        str(request["model"]).removeprefix(f"{request_provider}/"),
        request_provider,
        request.get("model_info"),
        api_base if isinstance(api_base, str) else None,
        request.get("base_model"),
    )
    try:
        handler.base_llm_http_handler._handle_error(e=error, provider_config=config)  # pyright: ignore[reportPrivateUsage, reportArgumentType]  # the handler's own error mapping, which always raises
    except Exception as provider_error:  # noqa: BLE001  # _handle_error raises the provider exception it builds
        provider_error.__context__ = error
        if not isinstance(provider_error, BaseLLMException):
            return provider_error
        try:
            return _exception_type(
                model=str(request["model"]),
                custom_llm_provider=request_provider,
                original_exception=provider_error,
                extra_kwargs=_mapped_kwargs(request, request_provider),
            )
        except Exception as mapped:  # noqa: BLE001  # exception_type raises the mapped public error
            mapped.__context__ = provider_error
            return mapped
    return error


_AGENTIC_UNSENT_PARAMS: Final = frozenset({"model", "messages", "max_tokens", "system"})
_HANDLER_POPPED: Final = frozenset(
    {"is_async", "_litellm_messages_presanitized", "_skip_mcp_handler", "cache_control_injection_points"}
)


def _logger(request: Mapping[str, object]) -> LiteLLMLoggingObj | None:
    logger: Final = request.get("litellm_logging_obj")
    return logger if isinstance(logger, LiteLLMLoggingObj) else None


def runs_agentic_hooks(request: Mapping[str, object]) -> bool:
    logger: Final = _logger(request)
    if logger is None:
        return False
    return BaseLLMHTTPHandler._has_agentic_completion_hook(logger) or bool(  # pyright: ignore[reportPrivateUsage]  # the handler's own agentic gate
        request.get(WEBSEARCH_CONVERTED_STREAM_KEY, False)
    )


def record_agentic_loop(request: Mapping[str, object], custom_llm_provider: str) -> None:
    logger: Final = _logger(request)
    if logger is None:
        return
    logger.model_call_details["agentic_loop_params"] = {
        "model": request["model"],
        "custom_llm_provider": custom_llm_provider,
    }
    logger.model_call_details["websearch_interception_converted_stream"] = bool(
        request.get(WEBSEARCH_CONVERTED_STREAM_KEY, False)
    )


@dataclass(frozen=True, slots=True)
class _AgenticCall:
    model: str
    messages: list[dict[str, object]]  # mutable-ok: the handler's agentic hooks take a message list
    config: BaseAnthropicMessagesConfig
    params: dict[str, object]  # mutable-ok: the handler's agentic hooks take a params dict
    logger: LiteLLMLoggingObj
    provider: str
    kwargs: dict[str, object]  # mutable-ok: the handler's agentic hooks take a kwargs dict


def _agentic_params(
    sent: Mapping[str, object], requested: Mapping[str, object], request: Mapping[str, object]
) -> dict[str, object]:  # mutable-ok: the handler's agentic hooks take a params dict
    requested_system: Final = requested.get("system")
    params: Final = {
        **{name: value for name, value in sent.items() if name not in _AGENTIC_UNSENT_PARAMS},
        **({"system": requested_system} if "system" in sent and requested_system is not None else {}),
        **({"max_tokens": requested["max_tokens"]} if "max_tokens" in requested else {}),
    }
    if "tools" not in params:
        return params
    caller_tools: Final = request.get("tools")
    requested_tools: Final = requested.get("tools")
    return {**params, "tools": caller_tools if caller_tools == requested_tools else requested_tools}


def _agentic_call(
    request: Mapping[str, object],
    sent: Mapping[str, object],
    model: str,
    custom_llm_provider: str,
    requested: Mapping[str, object],
    hooked: bool,
) -> _AgenticCall:
    logger: Final = _logger(request)
    api_base: Final = optional_str(request.get("api_base"))
    config: Final = native_messages_config(
        model, custom_llm_provider, request.get("model_info"), api_base, request.get("base_model")
    )
    if logger is None or config is None:
        raise ValueError("an agentic Messages call needs its logger and provider config")
    kwargs: Final = {
        name: value for name, value in request.items() if name not in _HANDLER_PARAMS and name not in _HANDLER_POPPED
    }
    messages, _, _ = _prompt_cached(request, asynchronous=True, hooked=hooked)
    return _AgenticCall(
        model=model,
        messages=cast(  # cast-ok: the handler hands its prepared messages to the hooks as dicts
            list[dict[str, object]], strip_provider_specific_fields_from_anthropic_messages(messages)
        ),
        config=config,
        params=_agentic_params(sent, requested, request),
        logger=logger,
        provider=custom_llm_provider,
        kwargs=BaseLLMHTTPHandler._agentic_hook_kwargs(  # pyright: ignore[reportPrivateUsage]  # the handler's own follow-up kwargs
            kwargs=kwargs, api_key=optional_str(request.get("api_key")), api_base=api_base
        ),
    )


async def _failed_deployment(request: Mapping[str, object], error: Exception) -> None:
    from litellm.utils import async_post_call_failure_deployment_hook

    try:
        await async_post_call_failure_deployment_hook(
            request_data=request, exception=error, call_type=CallTypes.anthropic_messages.value
        )
    except asyncio.CancelledError:
        raise
    except BaseException:  # noqa: BLE001, S110  # a failing hook never replaces the agentic loop's own failure, as in `@client`
        pass


async def agentic_response(
    response: object,
    request: Mapping[str, object],
    sent: Mapping[str, object],
    model: str,
    custom_llm_provider: str,
    requested: Mapping[str, object],
    hooked: bool,
) -> object:
    try:
        call: Final = _agentic_call(request, sent, model, custom_llm_provider, requested, hooked)
        initial: Final = cast(AnthropicMessagesResponse, response)  # cast-ok: the public response the handler finishes
        return await handler.base_llm_http_handler._finalize_anthropic_messages_response(  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType, reportUnknownVariableType]  # the handler's own agentic finish, typed with bare dicts
            initial_response=initial,
            model=call.model,
            messages=call.messages,
            anthropic_messages_provider_config=call.config,
            anthropic_messages_optional_request_params=call.params,
            logging_obj=call.logger,
            custom_llm_provider=call.provider,
            kwargs=call.kwargs,
        )
    except Exception as error:
        await _failed_deployment(request, error)
        raise


def _agentic_stream(stream: AsyncStream, call: _AgenticCall, held: frozenset[str]) -> object:
    from litellm.llms.anthropic.messages.native.agentic_streaming_iterator import AgenticAnthropicStreamingIterator
    from litellm.llms.anthropic.messages.native.streaming_iterator import (
        AnthropicMessagesStreamHiddenParams,
        AnthropicMessagesStreamingResponse,
    )

    return AnthropicMessagesStreamingResponse(
        completion_stream=AgenticAnthropicStreamingIterator(
            completion_stream=stream,
            http_handler=handler.base_llm_http_handler,
            model=call.model,
            messages=call.messages,
            anthropic_messages_provider_config=call.config,
            anthropic_messages_optional_request_params=call.params,
            logging_obj=call.logger,
            custom_llm_provider=call.provider,
            kwargs=call.kwargs,
            hold_back=bool(held),
            server_fulfilled_tool_names=held,
        ),
        hidden_params=cast(  # cast-ok: the stream's stamped hidden params, shared as Python's handler shares them
            AnthropicMessagesStreamHiddenParams,
            stream._hidden_params,  # pyright: ignore[reportPrivateUsage]  # the native stream's own hidden params
        ),
        litellm_logging_obj=call.logger,
    )


def agentic_stream(
    head: object,
    request: Mapping[str, object],
    sent: Mapping[str, object],
    model: str,
    custom_llm_provider: str,
    requested: Mapping[str, object],
    hooked: bool,
) -> None:
    logger: Final = _logger(request)
    if (
        not isinstance(head, MessagesStreamHead)
        or logger is None
        or not BaseLLMHTTPHandler._has_agentic_completion_hook(logger)  # pyright: ignore[reportPrivateUsage]  # the handler's own agentic gate
    ):
        return
    call: Final = _agentic_call(request, sent, model, custom_llm_provider, requested, hooked)
    held: Final = BaseLLMHTTPHandler._server_fulfilled_tools_in_request(  # pyright: ignore[reportPrivateUsage]  # the handler's own hold-back gate
        logging_obj=logger, tools=call.params.get("tools")
    )
    wrap: Final = functools.partial(_agentic_stream, call=call, held=held)
    head.agentic = wrap  # rebind-ok: the head carries the stream wrapper back


class MessagesSafeguards:
    def __init__(self, request: Mapping[str, object]) -> None:
        self._request: Final = request
        self._frames: _StampedFrames | None = None
        self._results: object = None

    async def _evaluator(self) -> SafeguardsEvaluator | None:
        model, provider = _handler_model(self._request)
        if not await handler.proxy_classifies_tool_uses(model, provider, self._request):
            return None
        messages: Final = normalize_native_messages(optional_sequence(self._request.get("messages")) or ())
        return await asyncio.to_thread(
            handler._native_safeguards_evaluator,  # pyright: ignore[reportPrivateUsage]  # the handler's own evaluator build
            self._request,
            messages,
        )

    async def results(self, value: Mapping[str, object]) -> object:
        evaluator: Final = await self._evaluator()
        if evaluator is None:
            return None
        unstamped: Final = response(value)
        stamped: Final = await with_safeguard_results(unstamped, evaluator)
        if stamped is unstamped:
            return None
        self._results = stamped.get("safeguard_results")
        return self._results

    def published(self, public: Mapping[str, object]) -> Mapping[str, object]:
        return public if self._results is None else {**public, "safeguard_results": self._results}

    async def open_stream(self) -> bool:
        evaluator: Final = await self._evaluator()
        if evaluator is None:
            return False
        self._frames = _StampedFrames(StreamedSafeguardResults(evaluator))
        return True

    async def frames(self, chunk: bytes) -> Sequence[bytes]:
        return await self._open_frames().feed(chunk)

    async def flush(self) -> Sequence[bytes]:
        return await self._open_frames().flush()

    def _open_frames(self) -> _StampedFrames:
        if self._frames is None:
            raise RuntimeError("safeguards stream frames before the stream opened")
        return self._frames


class _StampedFrames:
    def __init__(self, safeguard_results: StreamedSafeguardResults) -> None:
        self._safeguard_results: Final = safeguard_results
        self._open_frame: Final = bytearray()

    async def feed(self, chunk: bytes) -> Sequence[bytes]:
        from litellm.llms.anthropic.messages.native.streaming_iterator import (
            _SSE_FRAME_END,  # pyright: ignore[reportPrivateUsage]  # the handler's own SSE framing
            _SSE_TERMINATOR_OVERLAP,  # pyright: ignore[reportPrivateUsage]  # the handler's own SSE framing
            _ends_a_frame,  # pyright: ignore[reportPrivateUsage]  # the handler's own SSE framing
            _stamped_sse_frame,  # pyright: ignore[reportPrivateUsage]  # the handler's own SSE framing
        )

        scan_from: Final = max(len(self._open_frame) - _SSE_TERMINATOR_OVERLAP, 0)
        self._open_frame.extend(chunk)
        if not _ends_a_frame(self._open_frame, scan_from):
            return ()
        *frames, unterminated = _SSE_FRAME_END.split(self._open_frame)
        self._open_frame[:] = unterminated
        return tuple([bytes(await _stamped_sse_frame(frame, self._safeguard_results)) for frame in frames])

    async def flush(self) -> Sequence[bytes]:
        if not self._open_frame:
            return ()
        from litellm.llms.anthropic.messages.native.streaming_iterator import (
            _stamped_sse_frame,  # pyright: ignore[reportPrivateUsage]  # the handler's own SSE framing
        )

        return (bytes(await _stamped_sse_frame(bytes(self._open_frame), self._safeguard_results)),)


def _handler_model(request: Mapping[str, object]) -> tuple[str, str | None]:
    explicit_provider: Final = optional_str(request.get("custom_llm_provider"))
    try:
        model, provider, _, _ = litellm.get_llm_provider(
            model=str(request["model"]), custom_llm_provider=explicit_provider
        )
    except litellm.BadRequestError:
        return str(request["model"]), explicit_provider
    return model, provider


def safeguards(request: Mapping[str, object]) -> MessagesSafeguards | None:
    if "safeguards" not in request or not native_route_classifies(str(request["model"]), request["safeguards"]):
        return None
    return MessagesSafeguards(request)
