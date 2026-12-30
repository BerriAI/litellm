"""
MCP gateway support for the Anthropic `/v1/messages` API.

Mirrors ``litellm.responses.mcp.chat_completions_handler`` but speaks the
Anthropic Messages shapes: tools carry an ``input_schema``, the model asks for a
tool through a ``tool_use`` content block, and results are fed back as
``tool_result`` blocks in a user message.
"""

from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from itertools import chain
from types import MappingProxyType
from typing import Final, NamedTuple

from litellm._logging import verbose_logger
from litellm.llms.anthropic.messages.native.fake_stream_iterator import FakeAnthropicMessagesStreamIterator
from litellm.llms.anthropic.messages.native.mcp_gateway_calls import (
    content_blocks,
    surfaced_call,
    surfaced_result,
)
from litellm.llms.anthropic.messages.native.mcp_round_billing import BilledRounds, RoundBilling
from litellm.responses.mcp.request_context import MCPRequestContext
from litellm.types.integrations.custom_logger import converted_stream_requested
from litellm.types.llms.anthropic import (
    AnthropicMessagesTool,
    AnthropicMessagesToolResultParam,
    AnthropicMessagesUserMessageParam,
)
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicMessagesResponse,
    AnthropicResponseMCPToolResultBlock,
    AnthropicResponseMCPToolUseBlock,
)

MAX_MCP_TOOL_USE_ITERATIONS: Final = 10


class _AnthropicMessagesCall(NamedTuple):
    fn: Callable[..., Awaitable[AnthropicMessagesResponse | Iterator[bytes] | AsyncIterator[object]]]


def _extract_tool_use_blocks(response: AnthropicMessagesResponse) -> Sequence[Mapping[str, object]]:
    """Return the ``tool_use`` content blocks the model emitted."""
    return tuple(block for block in content_blocks(response) if block.get("type") == "tool_use")


def _gateway_tool_names(
    tool_server_map: Mapping[str, str], client_tools: Sequence[Mapping[str, object]]
) -> frozenset[str]:
    return frozenset(tool_server_map).difference(tool.get("name") for tool in client_tools)


def _is_gateway_tool_use(block: Mapping[str, object], gateway_tool_names: frozenset[str]) -> bool:
    return block.get("type") == "tool_use" and block.get("name") in gateway_tool_names


def _is_client_tool_use(block: Mapping[str, object], gateway_tool_names: frozenset[str]) -> bool:
    return block.get("type") == "tool_use" and block.get("name") not in gateway_tool_names


def _gateway_calls_in_a_turn_for_the_client(
    response: AnthropicMessagesResponse, gateway_tool_names: frozenset[str]
) -> Sequence[Mapping[str, object]]:
    tool_use_blocks: Final = _extract_tool_use_blocks(response)
    if _get_stop_reason(response) != "tool_use" or not any(
        _is_client_tool_use(block, gateway_tool_names) for block in tool_use_blocks
    ):
        return ()
    return tuple(block for block in tool_use_blocks if _is_gateway_tool_use(block, gateway_tool_names))


def _surfaced_gateway_calls(
    tool_uses: Sequence[Mapping[str, object]],
    tool_result_message: Mapping[str, object],
    tool_server_map: Mapping[str, str],
    rounds_before_turn: int,
) -> Iterator[AnthropicResponseMCPToolUseBlock | AnthropicResponseMCPToolResultBlock]:
    results_by_id: Final = MappingProxyType(
        {result.get("tool_use_id"): result for result in content_blocks(tool_result_message)}
    )
    ran: Final = tuple(
        (tool_use, result) for tool_use in tool_uses if (result := results_by_id.get(tool_use.get("id"))) is not None
    )
    yield from (
        surfaced_call(tool_use, tool_server_map.get(str(tool_use.get("name")), ""), rounds_before_turn)
        for tool_use, _ in ran
    )
    yield from (surfaced_result(result, rounds_before_turn) for _, result in ran)


def _gateway_calls_from_earlier_rounds(
    loop_messages: Sequence[Mapping[str, object]], tool_server_map: Mapping[str, str]
) -> Iterator[AnthropicResponseMCPToolUseBlock | AnthropicResponseMCPToolResultBlock]:
    rounds: Final = tuple(zip(loop_messages[::2], loop_messages[1::2]))
    for index, (assistant, tool_results) in enumerate(rounds):
        tool_uses = tuple(block for block in content_blocks(assistant) if block.get("type") == "tool_use")
        yield from _surfaced_gateway_calls(tool_uses, tool_results, tool_server_map, len(rounds) - index)


def _turn_for_the_client(
    response: AnthropicMessagesResponse,
    earlier_gateway_calls: Sequence[AnthropicResponseMCPToolUseBlock | AnthropicResponseMCPToolResultBlock],
    turn_tool_results: Mapping[str, object],
    gateway_tool_names: frozenset[str],
    tool_server_map: Mapping[str, str],
) -> AnthropicMessagesResponse:
    if not any(_is_client_tool_use(block, gateway_tool_names) for block in content_blocks(response)):
        return response
    turn: Final = chain.from_iterable(
        (
            _surfaced_gateway_calls((block,), turn_tool_results, tool_server_map, 0)
            if isinstance(block, dict) and _is_gateway_tool_use(block, gateway_tool_names)
            else (block,)
        )
        for block in response.get("content") or ()
    )
    for_the_client: Final[AnthropicMessagesResponse] = {
        **response,
        "content": [
            *earlier_gateway_calls,
            *sorted(turn, key=lambda block: isinstance(block, dict) and block.get("type") == "mcp_tool_result"),
        ],
    }
    return for_the_client


def _get_stop_reason(response: AnthropicMessagesResponse) -> str | None:
    stop_reason: Final = response.get("stop_reason")
    return stop_reason if isinstance(stop_reason, str) else None


async def _messages_round(
    call: Awaitable[AnthropicMessagesResponse | Iterator[bytes] | AsyncIterator[object]],
) -> AnthropicMessagesResponse:
    response: Final = await call
    if isinstance(response, dict):
        return response
    if isinstance(response, FakeAnthropicMessagesStreamIterator):
        return response.response
    raise TypeError("A non-streaming MCP tool loop round returned a stream")


def _requests_stream(kwargs: Mapping[str, object]) -> bool:
    return bool(kwargs.get("stream", False))


def _client_awaits_stream(kwargs: Mapping[str, object]) -> bool:
    return _requests_stream(kwargs) or (converted_stream_requested(kwargs) and not kwargs.get("_agentic_loop_depth"))


def _tool_result_block(result: Mapping[str, object]) -> AnthropicMessagesToolResultParam:
    block: Final = AnthropicMessagesToolResultParam(
        type="tool_result",
        tool_use_id=str(result.get("tool_call_id") or ""),
        content=str(result.get("result") or ""),
    )
    return {**block, "is_error": True} if result.get("is_error") is True else block


def _build_tool_result_message(tool_results: Sequence[Mapping[str, object]]) -> AnthropicMessagesUserMessageParam:
    """Turn executed tool results into the user message Anthropic expects."""
    return AnthropicMessagesUserMessageParam(
        role="user",
        content=[_tool_result_block(result) for result in tool_results],
    )


async def anthropic_messages_with_mcp(
    max_tokens: int,
    messages: Sequence[Mapping[str, object]],
    model: str,
    tools: Sequence[Mapping[str, object]] | None = None,
    **kwargs: object,  # kwargs-ok: forwarded verbatim to litellm.anthropic_messages, which owns the param contract
) -> AnthropicMessagesResponse | Iterator[bytes] | AsyncIterator[object]:
    """
    Expand litellm_proxy MCP references for `/v1/messages` and run the tool loop.

    The MCP gateway owns the expansion so the reference resolves against the
    caller's own credentials and access control, rather than being handed to the
    upstream provider as a url it cannot reach.
    """
    import litellm
    from litellm.llms.anthropic.messages.adapters.handler import request_safeguards_evaluator
    from litellm.llms.anthropic.messages.native.handler import proxy_classifies_tool_uses
    from litellm.llms.anthropic.messages.safeguards import with_safeguard_results
    from litellm.mcp_client.tools import (
        transform_mcp_tool_to_anthropic_tool,
    )
    from litellm.responses.mcp.litellm_proxy_mcp_handler import (
        LiteLLM_Proxy_MCP_Handler,
    )

    mcp_references, other_tools = await LiteLLM_Proxy_MCP_Handler.split_mcp_tools(tools)

    if not mcp_references:
        return await _AnthropicMessagesCall(fn=litellm.anthropic_messages).fn(
            max_tokens=max_tokens,
            messages=list(messages),
            model=model,
            tools=list(tools) if tools else None,
            _skip_mcp_handler=True,
            **kwargs,
        )

    context: Final = MCPRequestContext.resolve(kwargs=MappingProxyType({**kwargs, "model": model}), tools=tools)

    (
        deduplicated_mcp_tools,
        tool_server_map,
    ) = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
        context.user_api_key_auth,
        mcp_references,
        litellm_trace_id=context.litellm_trace_id,
        mcp_auth_header=context.mcp_auth_header,
        mcp_server_auth_headers=context.mcp_server_auth_headers,
        request_tags=list(context.request_tags) if context.request_tags else None,
    )

    anthropic_tools: Final[Sequence[AnthropicMessagesTool]] = tuple(
        transform_mcp_tool_to_anthropic_tool(mcp_tool) for mcp_tool in deduplicated_mcp_tools
    )
    all_tools: Final = [*anthropic_tools, *(other_tools or ())]
    gateway_tool_names: Final = _gateway_tool_names(tool_server_map, other_tools or ())

    should_auto_execute: Final = LiteLLM_Proxy_MCP_Handler.should_auto_execute_tools(
        mcp_tools_with_litellm_proxy=mcp_references
    )
    stream: Final = _requests_stream(kwargs)
    client_awaits_stream: Final = _client_awaits_stream(kwargs)
    kwargs.pop("stream", None)

    base_call_args: Final[Mapping[str, object]] = {
        "max_tokens": max_tokens,
        "model": model,
        "tools": all_tools or None,
        "_skip_mcp_handler": True,
        **kwargs,
    }

    if not should_auto_execute:
        return await _AnthropicMessagesCall(fn=litellm.anthropic_messages).fn(
            messages=list(messages), stream=stream, **base_call_args
        )

    custom_llm_provider: Final = kwargs.get("custom_llm_provider")
    classified_here: Final = await proxy_classifies_tool_uses(
        model, custom_llm_provider if isinstance(custom_llm_provider, str) else None, kwargs
    )
    loop_call_args: Final[Mapping[str, object]] = (
        {key: value for key, value in base_call_args.items() if key != "safeguards"}
        if classified_here
        else base_call_args
    )
    billing: Final = RoundBilling.of(kwargs.get("litellm_logging_obj"))
    billing.start()

    async def run_gateway_calls(tool_calls: Sequence[Mapping[str, object]]) -> Sequence[Mapping[str, object]]:
        return await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map=tool_server_map,
            served_tools=deduplicated_mcp_tools,
            tool_calls=list(tool_calls),
            user_api_key_auth=context.user_api_key_auth,
            mcp_auth_header=context.mcp_auth_header,
            mcp_server_auth_headers=context.mcp_server_auth_headers,
            oauth2_headers=context.oauth2_headers,
            raw_headers=context.raw_headers,
            litellm_call_id=context.litellm_call_id,
            litellm_trace_id=context.litellm_trace_id,
            request_tags=list(context.request_tags) if context.request_tags else None,
            guardrail_context=context.guardrail_context,
            request_logging_obj=kwargs.get("litellm_logging_obj"),
        )

    def model_round(round_messages: Sequence[Mapping[str, object]]) -> Awaitable[BilledRounds]:
        return billing.round(
            _messages_round(
                _AnthropicMessagesCall(fn=litellm.anthropic_messages).fn(
                    messages=list(round_messages), stream=False, **loop_call_args
                )
            )
        )

    async def tool_loop(
        billed: BilledRounds, round_messages: Sequence[Mapping[str, object]], iterations_left: int
    ) -> tuple[BilledRounds, Sequence[Mapping[str, object]]]:
        if _get_stop_reason(billed.response) != "tool_use":
            return billed, round_messages
        tool_use_blocks: Final = _extract_tool_use_blocks(billed.response)
        if not tool_use_blocks or not all(_is_gateway_tool_use(block, gateway_tool_names) for block in tool_use_blocks):
            return billed, round_messages
        if iterations_left == 0:
            verbose_logger.warning(
                "MCP tool loop hit its %s iteration cap for model %s; returning the last response",
                MAX_MCP_TOOL_USE_ITERATIONS,
                model,
            )
            return billed, round_messages
        with billing.billed_on_failure(billed):
            tool_results: Final = await run_gateway_calls(tool_use_blocks)
            if not tool_results:
                return billed, round_messages
            next_messages: Final = (
                *round_messages,
                {"role": "assistant", "content": list(content_blocks(billed.response))},
                _build_tool_result_message(tool_results),
            )
            later: Final = await model_round(next_messages)
        return await tool_loop(billed.then(later), next_messages, iterations_left - 1)

    billed, final_messages = await tool_loop(await model_round(messages), tuple(messages), MAX_MCP_TOOL_USE_ITERATIONS)
    with billing.billed_on_failure(billed):
        gateway_calls_in_turn: Final = _gateway_calls_in_a_turn_for_the_client(billed.response, gateway_tool_names)
        handed_back: Final = _turn_for_the_client(
            billed.response,
            tuple(_gateway_calls_from_earlier_rounds(final_messages[len(messages) :], tool_server_map)),
            _build_tool_result_message(await run_gateway_calls(gateway_calls_in_turn) if gateway_calls_in_turn else ()),
            gateway_tool_names,
            tool_server_map,
        )
        client_response: Final = (
            await with_safeguard_results(handed_back, request_safeguards_evaluator(kwargs, final_messages))
            if classified_here
            else handed_back
        )
    return billing.finish(billed, client_response, client_awaits_stream)
