"""
- call /messages on Anthropic API
- Make streaming + non-streaming request - just pass it through direct to Anthropic. No need to do anything special here
- Ensure requests are logged in the DB - stream + non-stream

"""

import asyncio
import contextvars
from collections.abc import AsyncIterator, Coroutine, Iterator, Mapping, Sequence
from functools import partial
from typing import Final, TypeVar, cast

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.integrations.anthropic_cache_control_hook import AnthropicCacheControlHook
from litellm.litellm_core_utils.bridged_audio_output import (
    AudioOnlyModel,
    AudioRequested,
    bridged_audio_output_request,
    raise_audio_output_refusal,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, drops_unsupported_params
from litellm.litellm_core_utils.exception_mapping_utils import exception_type
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.llms.anthropic.common_utils import (
    AnthropicError,
    strip_provider_specific_fields_from_anthropic_messages,
    tools_marked_for_a_tool_config_point,
)
from litellm.llms.base_llm.anthropic_messages.transformation import (
    BaseAnthropicMessagesConfig,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.responses.mcp.tool_precheck import may_name_litellm_mcp_gateway
from litellm.types.llms.anthropic import AllAnthropicToolsValues
from litellm.types.llms.anthropic_messages.anthropic_request import AnthropicMetadata
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicMessagesResponse,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import CallTypes
from litellm.utils import client

from ..adapters.handler import (
    LiteLLMMessagesToCompletionTransformationHandler,
    model_info_with_request_base_model,
    request_safeguards_evaluator,
)
from ..deferred_tools import (
    native_messages_deferred_tools_refusal,
    native_stop_sequences_refusal,
    native_tool_search_name,
    refusal_unless_dropped,
    routed_deferred_tools_mode,
    unknown_deferred_tools_refusal,
    unusable_deferred_tools_refusal,
)
from ..responses_adapters.handler import LiteLLMMessagesToResponsesAPIHandler
from ..safeguards import (
    SafeguardsEvaluator,
    native_route_classifies,
    proxy_serves_safeguards,
    with_safeguard_results,
)
from ..utils import RESPONSES_API_PROVIDERS, messages_with_valid_roles
from .interceptors import get_messages_interceptors
from .utils import AnthropicMessagesRequestUtils, mock_response, prepare_native_messages, provider_messages_config

__all__ = ("anthropic_messages", "anthropic_messages_handler")

_SAFEGUARD_KWARGS: Final = TypeAdapter(Mapping[str, object])
_SAFEGUARD_MESSAGES: Final = TypeAdapter(Sequence[Mapping[str, object]])
_DROP_PATHS: Final = TypeAdapter(list[object])


def additional_drop_paths(kwargs: Mapping[str, object]) -> tuple[str, ...]:
    try:
        configured: Final = _DROP_PATHS.validate_python(kwargs.get("additional_drop_params"))
    except ValidationError:
        return ()
    return tuple(path for path in configured if isinstance(path, str))


def _bridges_to_responses_api(model: str, custom_llm_provider: str) -> bool:
    from litellm.responses.bridge_check import responses_api_bridge_check

    model_info, _ = responses_api_bridge_check(model=model, custom_llm_provider=custom_llm_provider)
    return model_info.get("mode") == "responses"


def _responses_mode_is_lost_by_prefix_strip(
    requested_model: str, resolved_model: str, custom_llm_provider: str
) -> bool:
    """Whether a Responses-only deployment stops looking like one once its provider prefix is stripped.

    ``litellm.completion`` re-derives the Responses bridge from the stripped id alone, so a
    deployment id such as ``perplexity/perplexity/sonar`` (mode ``responses``) is shadowed by the
    chat entry ``perplexity/sonar`` and would otherwise be sent to chat/completions.
    """
    if requested_model == resolved_model:
        return False
    return _bridges_to_responses_api(requested_model, custom_llm_provider) and not _bridges_to_responses_api(
        resolved_model, custom_llm_provider
    )


def _should_route_to_responses_api(
    custom_llm_provider: str | None,
    requested_model: str | None = None,
    resolved_model: str | None = None,
    native_deferred_tools: bool = False,
) -> bool:
    """Return True when the request should use the Responses API path.

    Set ``litellm.use_chat_completions_url_for_anthropic_messages = True`` to
    opt out and route OpenAI/Azure requests through chat/completions instead,
    except on deployments with ``model_info.deferred_tools: native``.
    """
    if native_deferred_tools:
        return True
    if litellm.use_chat_completions_url_for_anthropic_messages:
        return False
    if custom_llm_provider in RESPONSES_API_PROVIDERS:
        return True
    if custom_llm_provider is None or requested_model is None or resolved_model is None:
        return False
    return _responses_mode_is_lost_by_prefix_strip(requested_model, resolved_model, custom_llm_provider)


def _refuse_deferred_tools(refusal: str | None, drop_params: bool) -> None:
    kept_refusal: Final = refusal_unless_dropped(refusal, drop_params)
    if kept_refusal is not None:
        raise AnthropicError(status_code=400, message=kept_refusal)


_ToolChoice: Final = TypeVar("_ToolChoice", bound=Mapping[str, object])


def _without_forced_native_tool_search(
    tool_choice: _ToolChoice | None, tool_search_name: str | None, drop_params: bool
) -> _ToolChoice | None:
    if tool_search_name is None or (as_str_mapping(tool_choice) or {}).get("name") != tool_search_name:
        return tool_choice
    if drop_params:
        return None
    raise AnthropicError(
        status_code=400,
        message=(
            f"tool_choice cannot force {tool_search_name} when model_info.deferred_tools is native, since the Responses "
            "API has no way to force a tool search. Remove tool_choice, or set drop_params to drop it"
        ),
    )


async def _with_native_safeguard_results(
    pending: Coroutine[object, object, AnthropicMessagesResponse | AsyncIterator[bytes]],
    evaluator: SafeguardsEvaluator,
) -> AnthropicMessagesResponse | AsyncIterator[bytes]:
    from .streaming_iterator import AnthropicMessagesStreamingResponse, SafeguardedAnthropicSSEStream

    response: Final = await pending
    if isinstance(response, AnthropicMessagesStreamingResponse):
        return AnthropicMessagesStreamingResponse(
            completion_stream=SafeguardedAnthropicSSEStream(response, evaluator),
            hidden_params=response.hidden_params,
            litellm_logging_obj=response.litellm_logging_obj,
        )
    if isinstance(response, dict):
        return await with_safeguard_results(response, evaluator)
    return SafeguardedAnthropicSSEStream(response, evaluator)


def _deployment_passes_through_anthropic_messages(model_info: object) -> bool:
    """Whether the deployment opted into forwarding /v1/messages untranslated.

    The opt-in is ``model_info.supported_endpoints`` containing ``"/v1/messages"``,
    declared per deployment in config.yaml and plumbed here as ``kwargs["model_info"]``
    by the router.
    """
    if not isinstance(model_info, dict):
        return False
    supported_endpoints: Final = model_info.get("supported_endpoints")
    return isinstance(supported_endpoints, (list, tuple)) and "/v1/messages" in supported_endpoints


def _deployment_supports_cache_control_ttl(model_info: object) -> bool:
    return isinstance(model_info, dict) and model_info.get("cache_control_ttl") is True


def _native_messages_config(
    model: str, custom_llm_provider: str | None, model_info: object
) -> BaseAnthropicMessagesConfig | None:
    provider_config: Final = provider_messages_config(model, custom_llm_provider)
    if provider_config is not None or not _deployment_passes_through_anthropic_messages(model_info):
        return provider_config
    from litellm.llms.openai_like.messages.transformation import (
        OpenAILikeAnthropicMessagesConfig,
    )

    return OpenAILikeAnthropicMessagesConfig(cache_control_ttl=_deployment_supports_cache_control_ttl(model_info))


def messages_request_bridges(model: str, custom_llm_provider: str | None, model_info: object) -> bool:
    return _native_messages_config(model, custom_llm_provider, model_info) is None


def proxy_classifies_tool_uses(model: str, custom_llm_provider: str | None, kwargs: Mapping[str, object]) -> bool:
    """Whether this proxy, rather than the upstream, answers ``safeguards`` for a request routed this way."""
    safeguards: Final = kwargs.get("safeguards")
    native_config: Final = _native_messages_config(model, custom_llm_provider, kwargs.get("model_info"))
    if native_config is None:
        return proxy_serves_safeguards(safeguards)
    return _native_config_classifies(model, safeguards, native_config, kwargs)


def _native_config_classifies(
    model: str, safeguards: object, native_config: BaseAnthropicMessagesConfig, kwargs: Mapping[str, object]
) -> bool:
    return native_route_classifies(model, safeguards) or (
        proxy_serves_safeguards(safeguards) and native_config.drops_model_safeguards(model, kwargs)
    )


####### ENVIRONMENT VARIABLES ###################
# Initialize any necessary instances or variables here
base_llm_http_handler = BaseLLMHTTPHandler()
#################################################


async def _execute_pre_request_hooks(
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    stream: bool | None,
    custom_llm_provider: str | None,
    **kwargs,
) -> dict:
    """
    Execute pre-request hooks from CustomLogger callbacks.

    Allows CustomLoggers to modify request parameters before the API call.
    Used for WebSearch tool conversion, stream modification, etc.

    Args:
        model: Model name
        messages: List of messages
        tools: Optional tools list
        stream: Optional stream flag
        custom_llm_provider: Provider name (if not set, will be extracted from model)
        **kwargs: Additional request parameters

    Returns:
        Dict containing all (potentially modified) request parameters including tools, stream
    """
    # If custom_llm_provider not provided, extract from model
    if not custom_llm_provider:
        try:
            _, custom_llm_provider, _, _ = litellm.get_llm_provider(model=model)
        except Exception:
            # If extraction fails, continue without provider
            pass

    # Build complete request kwargs dict
    request_kwargs = {
        "tools": tools,
        "stream": stream,
        "litellm_params": {
            "custom_llm_provider": custom_llm_provider,
        },
        **kwargs,
    }

    if not litellm.callbacks:
        return request_kwargs

    from litellm.integrations.custom_logger import CustomLogger as _CustomLogger

    for callback in litellm.callbacks:
        if not isinstance(callback, _CustomLogger):
            continue

        # Call the pre-request hook
        modified_kwargs = await callback.async_pre_request_hook(model, messages, request_kwargs)

        # If hook returned modified kwargs, use them
        if modified_kwargs is not None:
            request_kwargs = modified_kwargs

    return request_kwargs


async def _try_websearch_short_circuit(
    model: str,
    messages: list[dict],
    tools: list[dict] | None,
    custom_llm_provider: str | None,
    stream: bool | None,
    kwargs: dict | None = None,
) -> AnthropicMessagesResponse | AsyncIterator | None:
    """
    Attempt to short-circuit a web-search-only request.

    Claude Code sends web search as a separate, standalone /v1/messages
    request. For providers that don't natively support web search (e.g.
    github_copilot), we detect this pattern, execute the search via
    Tavily/Perplexity, and return a synthetic Anthropic response — bypassing
    the backend LLM entirely.

    Returns the synthetic response if short-circuited, or None to continue
    normal processing.
    """
    if not litellm.callbacks:
        return None

    from litellm.integrations.websearch_interception.handler import (
        WebSearchInterceptionLogger,
    )

    for callback in litellm.callbacks:
        if not isinstance(callback, WebSearchInterceptionLogger):
            continue

        response = await callback.try_short_circuit_search(
            model=model,
            messages=messages,
            tools=tools,
            custom_llm_provider=custom_llm_provider,
            kwargs=kwargs,
        )
        if response is not None:
            anthropic_response = await with_safeguard_results(
                cast(AnthropicMessagesResponse, response),
                _short_circuit_safeguards_evaluator(
                    _SAFEGUARD_KWARGS.validate_python(kwargs) if kwargs is not None else None,
                    _SAFEGUARD_MESSAGES.validate_python(messages),
                ),
            )
            if stream:
                from litellm.llms.anthropic.pass_through.messages.fake_stream_iterator import (
                    FakeAnthropicMessagesStreamIterator,
                )

                return FakeAnthropicMessagesStreamIterator(anthropic_response)
            return anthropic_response

    return None


def _short_circuit_safeguards_evaluator(
    kwargs: Mapping[str, object] | None, messages: Sequence[Mapping[str, object]]
) -> SafeguardsEvaluator | None:
    if kwargs is None or "safeguards" not in kwargs:
        return None
    return request_safeguards_evaluator(kwargs, messages)


@client
async def anthropic_messages(
    max_tokens: int,
    messages: list[dict],
    model: str,
    metadata: dict | None = None,
    stop_sequences: list[str] | None = None,
    stream: bool | None = False,
    system: str | list | None = None,
    temperature: float | None = None,
    thinking: dict | None = None,
    tool_choice: dict | None = None,
    tools: list[dict] | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client: AsyncHTTPHandler | None = None,
    custom_llm_provider: str | None = None,
    **kwargs,
) -> AnthropicMessagesResponse | Iterator[bytes] | AsyncIterator[object]:
    """
    Async: Make llm api request in Anthropic /messages API spec.

    Runs the empty-content-block sanitizer before any backend dispatch.
    """
    messages, system = prepare_native_messages(
        messages, system, kwargs, model=model, custom_llm_provider=custom_llm_provider, tools=tools, api_base=api_base
    )

    original_stream: Final = stream or kwargs.get("_websearch_interception_converted_stream", False)

    # Execute pre-request hooks to allow CustomLoggers to modify request.
    # tool_choice is forwarded explicitly (it is a named param, not in kwargs)
    # so hooks that rename tools — e.g. websearch_interception converting
    # web_search -> litellm_web_search — can keep a forced tool_choice in sync.
    request_kwargs: Final = await _execute_pre_request_hooks(
        model=model,
        messages=messages,
        tools=tools,
        stream=stream,
        custom_llm_provider=custom_llm_provider,
        tool_choice=tool_choice,
        **kwargs,
    )

    # Extract modified parameters. Pop every named param of `anthropic_messages`
    # that we may forward explicitly downstream, so we (a) honor pre-request hook
    # overrides and (b) avoid duplicate-keyword conflicts when splatting `kwargs`
    # into call sites that already pass these as named arguments.
    tools = request_kwargs.pop("tools", tools)
    stream = request_kwargs.pop("stream", stream)
    metadata = request_kwargs.pop("metadata", metadata)
    stop_sequences = request_kwargs.pop("stop_sequences", stop_sequences)
    system = request_kwargs.pop("system", system)
    temperature = request_kwargs.pop("temperature", temperature)
    thinking = request_kwargs.pop("thinking", thinking)
    tool_choice = request_kwargs.pop("tool_choice", tool_choice)
    top_k = request_kwargs.pop("top_k", top_k)
    top_p = request_kwargs.pop("top_p", top_p)
    # Propagate the provider derived inside pre-request hooks, if not already set.
    # The litellm_params dict may have been overwritten by **kwargs in
    # _execute_pre_request_hooks, so fall back to get_llm_provider() if needed.
    if not custom_llm_provider:
        custom_llm_provider = request_kwargs.get("litellm_params", {}).get("custom_llm_provider")
        if not custom_llm_provider:
            try:
                _, custom_llm_provider, _, _ = litellm.get_llm_provider(model=model)
            except Exception:
                pass
    # Remove litellm_params from kwargs (only needed for hooks)
    request_kwargs.pop("litellm_params", None)
    # Merge back any other modifications
    kwargs.update(request_kwargs)

    # Short-circuit web-search-only requests: detect the pattern, execute
    # search directly via Tavily/Perplexity, and return a synthetic response
    # without ever touching the backend LLM or the adapter path.
    # Use original_stream (not the hook-converted stream) so streaming
    # callers get SSE events instead of a plain dict.
    short_circuit_response: Final = await _try_websearch_short_circuit(
        model=model,
        messages=messages,
        tools=tools,
        custom_llm_provider=custom_llm_provider,
        stream=original_stream,
        kwargs={**kwargs, "metadata": metadata},
    )
    if short_circuit_response is not None:
        return short_circuit_response

    # Run registered MessagesInterceptors (e.g. advisor orchestration loop).
    # Named params on `anthropic_messages` are bound to locals, not `**kwargs`,
    # so forward them explicitly — otherwise interceptor sub-calls drop them.
    for interceptor in get_messages_interceptors():
        if interceptor.can_handle(tools, custom_llm_provider):
            return await interceptor.handle(
                model=model,
                messages=messages,
                tools=tools,
                stream=original_stream,
                max_tokens=max_tokens,
                custom_llm_provider=custom_llm_provider,
                api_key=api_key,
                api_base=api_base,
                metadata=metadata,
                stop_sequences=stop_sequences,
                system=system,
                temperature=temperature,
                thinking=thinking,
                tool_choice=tool_choice,
                top_k=top_k,
                top_p=top_p,
                **kwargs,
            )

    loop: Final = asyncio.get_event_loop()
    kwargs["is_async"] = True

    func: Final = partial(
        anthropic_messages_handler,
        max_tokens=max_tokens,
        messages=messages,
        model=model,
        metadata=metadata,
        stop_sequences=stop_sequences,
        stream=stream,
        system=system,
        temperature=temperature,
        thinking=thinking,
        tool_choice=tool_choice,
        tools=tools,
        top_k=top_k,
        top_p=top_p,
        api_key=api_key,
        api_base=api_base,
        client=client,
        custom_llm_provider=custom_llm_provider,
        # messages were already empty-content-block sanitized at the top of this
        # function and are NOT reassigned before this dispatch, so the handler
        # can skip its (otherwise redundant) second full-messages scan. Passed
        # explicitly (not via **kwargs) so it only affects this direct
        # dispatch -- interceptor / sync entry points still sanitize.
        _litellm_messages_presanitized=True,
        **kwargs,
    )
    ctx: Final = contextvars.copy_context()
    func_with_context: Final = partial(ctx.run, func)
    try:
        init_response: Final = await loop.run_in_executor(None, func_with_context)
        if asyncio.iscoroutine(init_response):
            return await init_response
        return init_response
    except BaseLLMException as e:
        raise exception_type(
            model=model,
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            extra_kwargs=kwargs,
        )


def validate_anthropic_api_metadata(metadata: dict | None = None) -> dict | None:
    """
    Validate Anthropic API metadata - This is done to ensure only allowed `metadata` fields are passed to Anthropic API

    If there are any litellm specific metadata fields, use `litellm_metadata` key to pass them.
    """
    if metadata is None:
        return None
    anthropic_metadata_obj: Final = AnthropicMetadata(**metadata)
    return anthropic_metadata_obj.model_dump(exclude_none=True)


def anthropic_messages_handler(
    max_tokens: int,
    messages: list[dict],
    model: str,
    metadata: dict | None = None,
    stop_sequences: list[str] | None = None,
    stream: bool | None = False,
    system: str | list | None = None,
    temperature: float | None = None,
    thinking: dict[str, object] | None = None,
    tool_choice: dict[str, object] | None = None,
    tools: list[dict] | None = None,
    top_k: int | None = None,
    top_p: float | None = None,
    container: str | dict[str, object] | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client: AsyncHTTPHandler | None = None,
    custom_llm_provider: str | None = None,
    **kwargs,
) -> (
    AnthropicMessagesResponse
    | Iterator[bytes]
    | AsyncIterator[object]
    | Coroutine[object, None, AnthropicMessagesResponse | AsyncIterator[object] | Iterator[bytes]]
):
    """
    Makes Anthropic `/v1/messages` API calls In the Anthropic API Spec

    Args:
        container: Container config with skills for code execution
    """
    messages, system = prepare_native_messages(
        messages,
        system,
        kwargs,
        model=model,
        custom_llm_provider=custom_llm_provider,
        tools=tools,
        api_base=api_base,
        presanitized=bool(kwargs.pop("_litellm_messages_presanitized", False)),
    )

    metadata = validate_anthropic_api_metadata(metadata)

    local_vars: Final = locals()
    is_async: Final = kwargs.pop("is_async", False)
    # Use provided client or create a new one
    litellm_logging_obj: Final[LiteLLMLoggingObj] = kwargs.get("litellm_logging_obj")

    # Store original model name before get_llm_provider strips the provider prefix
    # This is needed by agentic hooks (e.g., websearch_interception) to make follow-up requests
    original_model: Final = model

    litellm_params: Final = GenericLiteLLMParams(
        **kwargs,
        api_key=api_key,
        api_base=api_base,
        custom_llm_provider=custom_llm_provider,
    )
    (
        model,
        custom_llm_provider,
        dynamic_api_key,
        dynamic_api_base,
    ) = litellm.get_llm_provider(
        model=model,
        custom_llm_provider=custom_llm_provider,
        api_base=litellm_params.api_base,
        api_key=litellm_params.api_key,
        litellm_params=litellm_params,
    )

    # Store agentic loop params in logging object for agentic hooks
    # This provides original request context needed for follow-up calls
    if litellm_logging_obj is not None:
        litellm_logging_obj.model_call_details["agentic_loop_params"] = {
            "model": original_model,
            "custom_llm_provider": custom_llm_provider,
        }
        litellm_logging_obj.model_call_details.setdefault("litellm_params", {})[CallTypes.aanthropic_messages.value] = (
            is_async
        )

        # Check if stream was converted for WebSearch interception
        # This is set in the async wrapper above when stream=True is converted to stream=False
        if kwargs.get("_websearch_interception_converted_stream", False):
            litellm_logging_obj.model_call_details["websearch_interception_converted_stream"] = True

    if litellm_params.mock_response and isinstance(litellm_params.mock_response, str):
        return mock_response(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            mock_response=litellm_params.mock_response,
        )

    # Expand litellm_proxy MCP references through the MCP gateway before dispatch, so every
    # downstream path (native passthrough and both bridges) gets real tools rather than a
    # reference the provider cannot resolve. Popped from kwargs so it never reaches the provider.
    skip_mcp_handler: Final = kwargs.pop("_skip_mcp_handler", False)
    if not skip_mcp_handler and tools and may_name_litellm_mcp_gateway(tools):  # pyright: ignore[reportUnknownArgumentType]  # untyped tools list
        from litellm.llms.anthropic.pass_through.messages.mcp_handler import (
            anthropic_messages_with_mcp,
        )

        return anthropic_messages_with_mcp(
            max_tokens=max_tokens,
            messages=messages,
            model=model,
            metadata=metadata,
            stop_sequences=stop_sequences,
            stream=stream,
            system=cast(  # cast-ok: anthropic accepts list system blocks; handler signature is narrower
                "str | None", system
            ),
            temperature=temperature,
            thinking=thinking,
            tool_choice=tool_choice,
            tools=tools,
            top_k=top_k,
            top_p=top_p,
            container=container,
            api_key=api_key,
            api_base=api_base,
            client=client,
            custom_llm_provider=custom_llm_provider,
            **kwargs,
        )

    anthropic_messages_provider_config: Final = _native_messages_config(
        model, custom_llm_provider, kwargs.get("model_info")
    )
    deployment_model_info: Final = as_str_mapping(kwargs.get("model_info"))
    drops_deferred_tools_setting: Final = drops_unsupported_params(litellm_params.drop_params)
    _refuse_deferred_tools(unknown_deferred_tools_refusal(deployment_model_info), drops_deferred_tools_setting)
    if anthropic_messages_provider_config is None:
        # Route to Responses API for OpenAI / Azure, chat/completions for everything else.
        request_tools: Final = cast("list[dict[str, object]] | None", tools)  # cast-ok: the handler takes untyped dicts
        route_model_info: Final = model_info_with_request_base_model(kwargs)
        _refuse_deferred_tools(
            unusable_deferred_tools_refusal(route_model_info, custom_llm_provider, model, api_base),
            drops_deferred_tools_setting,
        )
        deferred_tools: Final = routed_deferred_tools_mode(route_model_info, custom_llm_provider, model, api_base)
        native_deferred_tools: Final = deferred_tools == "native"
        routes_to_responses_api: Final = _should_route_to_responses_api(
            custom_llm_provider,
            original_model,
            model,
            native_deferred_tools=native_deferred_tools and not stop_sequences,
        )
        _refuse_deferred_tools(
            None
            if routes_to_responses_api
            else native_stop_sequences_refusal(deferred_tools, stop_sequences, request_tools),
            drops_deferred_tools_setting,
        )
        request_messages: Final = messages_with_valid_roles(
            cast("list[dict[str, object]]", messages),  # cast-ok: the handler takes untyped dicts
            original_model,
            custom_llm_provider,
            litellm_params.drop_params,
        )
        from ..deferred_tool_emulation import deferred_tool_emulation, deferred_tools_messages

        emulation: Final = deferred_tool_emulation(
            deployment_model_info, tools=request_tools, tool_choice=tool_choice, messages=request_messages
        )
        _refuse_deferred_tools(
            None if emulation is None else emulation.strict_input_refusal(), drops_deferred_tools_setting
        )
        bridged_messages: Final = list(deferred_tools_messages(request_messages, emulation, deferred_tools))
        bridged_tools: Final = (
            request_tools if emulation is None or request_tools is None else list(emulation.tools(request_tools))
        )
        bridged_tool_choice: Final = tool_choice if emulation is None else emulation.tool_choice(tool_choice)
        if kwargs.get("compaction") is None and routes_to_responses_api:
            responses_result: Final = LiteLLMMessagesToResponsesAPIHandler.anthropic_messages_handler(
                max_tokens=max_tokens,
                messages=bridged_messages,
                model=original_model,
                metadata=metadata,
                stop_sequences=stop_sequences,
                stream=stream,
                system=cast(  # cast-ok: anthropic accepts list system blocks; handler signature is narrower
                    "str | None", system
                ),
                temperature=temperature,
                thinking=thinking,
                tool_choice=_without_forced_native_tool_search(
                    bridged_tool_choice,
                    native_tool_search_name(deployment_model_info, custom_llm_provider, request_tools),
                    drops_deferred_tools_setting,
                ),
                tools=cast(  # cast-ok: dict tools already fit the handler's union
                    "list[AllAnthropicToolsValues | dict[str, object]] | None", bridged_tools
                ),
                top_k=top_k,
                top_p=top_p,
                container=container,
                _is_async=is_async,
                api_key=api_key,
                api_base=api_base,
                client=client,
                custom_llm_provider=custom_llm_provider,
                **kwargs,
            )
            return responses_result if emulation is None else emulation.restored(responses_result)

        chat_kwargs: Final = bridged_audio_output_request(kwargs, model, custom_llm_provider)
        if isinstance(chat_kwargs, AudioOnlyModel | AudioRequested):
            raise_audio_output_refusal(chat_kwargs, "/v1/messages")
        # The in-gateway context_management polyfill runs inside
        # ``async_anthropic_messages_handler`` so it can ``await`` the
        # summarization model for ``compact_20260112``. ``context_management``
        # is passed through as a regular kwarg.
        chat_result: Final = LiteLLMMessagesToCompletionTransformationHandler.anthropic_messages_handler(
            max_tokens=max_tokens,
            messages=bridged_messages,
            model=original_model,
            metadata=metadata,
            stop_sequences=stop_sequences,
            stream=stream,
            system=cast(  # cast-ok: anthropic accepts list system blocks; handler signature is narrower
                "str | None", system
            ),
            temperature=temperature,
            thinking=thinking,
            tool_choice=bridged_tool_choice,
            tools=bridged_tools,
            top_k=top_k,
            top_p=top_p,
            _is_async=is_async,
            api_key=api_key,
            api_base=api_base,
            client=client,
            custom_llm_provider=custom_llm_provider,
            **chat_kwargs,  # pyright: ignore[reportArgumentType]  # output_format only arrives through untyped **kwargs
        )
        return chat_result if emulation is None else emulation.restored(chat_result)

    if custom_llm_provider is None:
        raise ValueError(
            f"custom_llm_provider is required for Anthropic messages, passed in model={model}, custom_llm_provider={custom_llm_provider}"
        )

    _refuse_deferred_tools(
        native_messages_deferred_tools_refusal(deployment_model_info, custom_llm_provider), drops_deferred_tools_setting
    )
    request_kwargs: Final = cast(dict[str, object], kwargs)  # cast-ok: **kwargs of the handler is untyped
    marked_tools: Final = tools_marked_for_a_tool_config_point(
        local_vars.get("tools"), request_kwargs.pop("cache_control_injection_points", None)
    )
    if marked_tools is not None:
        AnthropicCacheControlHook.record_gateway_injection(request_kwargs, 1)
    local_vars.update({**request_kwargs, **({"tools": list(marked_tools)} if marked_tools is not None else {})})
    anthropic_messages_optional_request_params: Final = (
        AnthropicMessagesRequestUtils.get_requested_anthropic_messages_optional_param(
            params=local_vars,
            model=model,
            drop_params=litellm_params.get("drop_params") is True,
            custom_llm_provider=custom_llm_provider,
            additional_drop_params=additional_drop_paths(request_kwargs),
        )
    )
    resolved_api_base: Final = (
        dynamic_api_base
        if dynamic_api_base is not None and anthropic_messages_provider_config.uses_get_llm_provider_api_base()
        else api_base
    )
    safeguard_kwargs: Final = (
        _SAFEGUARD_KWARGS.validate_python(kwargs) if is_async is True and "safeguards" in kwargs else None
    )
    safeguards_evaluator: Final = (
        request_safeguards_evaluator(safeguard_kwargs, _SAFEGUARD_MESSAGES.validate_python(messages))
        if safeguard_kwargs is not None
        and _native_config_classifies(
            model, safeguard_kwargs.get("safeguards"), anthropic_messages_provider_config, safeguard_kwargs
        )
        else None
    )
    native_response: Final = base_llm_http_handler.anthropic_messages_handler(
        model=model,
        messages=cast(  # cast-ok: anthropic messages are dicts at runtime
            "list[dict[str, object]]",
            strip_provider_specific_fields_from_anthropic_messages(
                cast(Sequence[object], messages)  # cast-ok: anthropic payloads arrive as untyped dicts
            ),
        ),
        anthropic_messages_provider_config=anthropic_messages_provider_config,
        anthropic_messages_optional_request_params=dict(anthropic_messages_optional_request_params),
        _is_async=is_async,
        client=client,
        custom_llm_provider=custom_llm_provider,
        litellm_params=litellm_params,
        logging_obj=litellm_logging_obj,
        api_key=api_key,
        api_base=resolved_api_base,
        stream=stream,
        kwargs=kwargs,
    )
    if safeguards_evaluator is None or not isinstance(native_response, Coroutine):
        return native_response
    return _with_native_safeguard_results(native_response, safeguards_evaluator)
