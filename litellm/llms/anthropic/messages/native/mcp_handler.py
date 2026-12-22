"""
MCP gateway support for the Anthropic `/v1/messages` API.

Mirrors ``litellm.responses.mcp.chat_completions_handler`` but speaks the
Anthropic Messages shapes: tools carry an ``input_schema``, the model asks for a
tool through a ``tool_use`` content block, and results are fed back as
``tool_result`` blocks in a user message.
"""

from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from itertools import accumulate, chain, groupby
from types import MappingProxyType
from typing import Final, NamedTuple

from pydantic import TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.responses.mcp.request_context import MCPRequestContext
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
_CONTENT_BLOCKS: Final = TypeAdapter(tuple[Mapping[str, object], ...])


class _AnthropicMessagesCall(NamedTuple):
    fn: Callable[..., Awaitable[AnthropicMessagesResponse | Iterator[bytes] | AsyncIterator[object]]]


def _content_blocks(message: Mapping[str, object]) -> Sequence[Mapping[str, object]]:
    try:
        return _CONTENT_BLOCKS.validate_python(message.get("content"))
    except ValidationError:
        return ()


def _extract_tool_use_blocks(response: AnthropicMessagesResponse) -> Sequence[Mapping[str, object]]:
    """Return the ``tool_use`` content blocks the model emitted."""
    return tuple(block for block in _content_blocks(response) if block.get("type") == "tool_use")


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


def _mcp_tool_use_block(
    tool_use: Mapping[str, object], tool_server_map: Mapping[str, str]
) -> AnthropicResponseMCPToolUseBlock:
    name: Final = str(tool_use.get("name") or "")
    return AnthropicResponseMCPToolUseBlock(
        type="mcp_tool_use",
        id=str(tool_use.get("id") or ""),
        name=name,
        server_name=tool_server_map.get(name, ""),
        input=tool_use.get("input", {}),
    )


def _mcp_tool_result_block(tool_result: Mapping[str, object]) -> AnthropicResponseMCPToolResultBlock:
    return AnthropicResponseMCPToolResultBlock(
        type="mcp_tool_result",
        tool_use_id=str(tool_result.get("tool_use_id") or ""),
        is_error=False,
        content=[{"type": "text", "text": str(tool_result.get("content") or "")}],
    )


def _surfaced_gateway_calls(
    tool_uses: Sequence[Mapping[str, object]],
    tool_result_message: Mapping[str, object],
    tool_server_map: Mapping[str, str],
) -> Iterator[AnthropicResponseMCPToolUseBlock | AnthropicResponseMCPToolResultBlock]:
    results_by_id: Final = MappingProxyType(
        {result.get("tool_use_id"): result for result in _content_blocks(tool_result_message)}
    )
    for tool_use in tool_uses:
        if (result := results_by_id.get(tool_use.get("id"))) is not None:
            yield _mcp_tool_use_block(tool_use, tool_server_map)
            yield _mcp_tool_result_block(result)


def _gateway_calls_from_earlier_rounds(
    loop_messages: Sequence[Mapping[str, object]], tool_server_map: Mapping[str, str]
) -> Iterator[AnthropicResponseMCPToolUseBlock | AnthropicResponseMCPToolResultBlock]:
    for assistant, tool_results in zip(loop_messages[::2], loop_messages[1::2]):
        tool_uses = tuple(block for block in _content_blocks(assistant) if block.get("type") == "tool_use")
        yield from _surfaced_gateway_calls(tool_uses, tool_results, tool_server_map)


def _turn_for_the_client(
    response: AnthropicMessagesResponse,
    earlier_gateway_calls: Sequence[AnthropicResponseMCPToolUseBlock | AnthropicResponseMCPToolResultBlock],
    turn_tool_results: Mapping[str, object],
    gateway_tool_names: frozenset[str],
    tool_server_map: Mapping[str, str],
) -> AnthropicMessagesResponse:
    if not any(_is_client_tool_use(block, gateway_tool_names) for block in _content_blocks(response)):
        return response
    turn: Final = chain.from_iterable(
        (
            _surfaced_gateway_calls((block,), turn_tool_results, tool_server_map)
            if isinstance(block, dict) and _is_gateway_tool_use(block, gateway_tool_names)
            else (block,)
        )
        for block in response.get("content") or ()
    )
    for_the_client: Final[AnthropicMessagesResponse] = {
        **response,
        "content": [
            *earlier_gateway_calls,
            *sorted(turn, key=lambda block: isinstance(block, dict) and _is_client_tool_use(block, gateway_tool_names)),
        ],
    }
    return for_the_client


def _is_surfaced_gateway_call(
    block: Mapping[str, object], gateway_tool_names: frozenset[str], tool_server_map: Mapping[str, str]
) -> bool:
    name: Final = block.get("name")
    return (
        block.get("type") == "mcp_tool_use"
        and name in gateway_tool_names
        and block.get("server_name") == tool_server_map.get(str(name))
    )


def _is_answered_call(block: Mapping[str, object], answered: frozenset[object]) -> bool:
    return block.get("type") == "mcp_tool_use" and block.get("id") in answered


def _is_answer(block: Mapping[str, object], answered: frozenset[object]) -> bool:
    return block.get("type") == "mcp_tool_result" and block.get("tool_use_id") in answered


def _replayed_round(
    message: Mapping[str, object], blocks: Sequence[Mapping[str, object]], answered: frozenset[object]
) -> Iterator[Mapping[str, object]]:
    calls: Final = tuple(
        {"type": "tool_use", "id": block.get("id"), "name": block.get("name"), "input": block.get("input", {})}
        if _is_answered_call(block, answered)
        else block
        for block in blocks
        if not _is_answer(block, answered)
    )
    results: Final = tuple(
        {
            "type": "tool_result",
            "tool_use_id": block.get("tool_use_id"),
            "content": block.get("content", []),
            "is_error": block.get("is_error") is True,
        }
        for block in blocks
        if _is_answer(block, answered)
    )
    if calls:
        yield {**message, "content": list(calls)}
    if results:
        yield {"role": "user", "content": list(results)}


def _with_gateway_calls_replayed(
    message: Mapping[str, object], gateway_tool_names: frozenset[str], tool_server_map: Mapping[str, str]
) -> Sequence[Mapping[str, object]]:
    if message.get("role") != "assistant":
        return (message,)
    blocks: Final = _content_blocks(message)
    call_ids: Final = frozenset(
        block.get("id") for block in blocks if _is_surfaced_gateway_call(block, gateway_tool_names, tool_server_map)
    )
    answered: Final = call_ids.intersection(
        block.get("tool_use_id") for block in blocks if block.get("type") == "mcp_tool_result"
    )
    if not call_ids:
        return (message,)
    kept: Final = tuple(
        block
        for block in blocks
        if not (block.get("type") == "mcp_tool_use" and block.get("id") in call_ids - answered)
    )
    after_answers: Final = tuple(_is_answer(block, answered) for block in kept)
    round_of_block: Final = accumulate(
        int(previous and not current) for previous, current in zip((False, *after_answers), after_answers)
    )
    return tuple(
        chain.from_iterable(
            _replayed_round(message, tuple(block for _, block in round_blocks), answered)
            for _, round_blocks in groupby(zip(round_of_block, kept), key=lambda numbered: numbered[0])
        )
    )


def _get_stop_reason(response: AnthropicMessagesResponse) -> str | None:
    stop_reason: Final = response.get("stop_reason")
    return stop_reason if isinstance(stop_reason, str) else None


def _requests_stream(kwargs: Mapping[str, object]) -> bool:
    return bool(kwargs.get("stream", False))


def _build_tool_result_message(tool_results: Sequence[Mapping[str, object]]) -> AnthropicMessagesUserMessageParam:
    """Turn executed tool results into the user message Anthropic expects."""
    return AnthropicMessagesUserMessageParam(
        role="user",
        content=[
            AnthropicMessagesToolResultParam(
                type="tool_result",
                tool_use_id=str(result.get("tool_call_id") or ""),
                content=str(result.get("result") or ""),
            )
            for result in tool_results
        ],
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
    replayed_messages: Final = tuple(
        chain.from_iterable(
            _with_gateway_calls_replayed(message, gateway_tool_names, tool_server_map) for message in messages
        )
    )

    should_auto_execute: Final = LiteLLM_Proxy_MCP_Handler.should_auto_execute_tools(
        mcp_tools_with_litellm_proxy=mcp_references
    )
    stream: Final = _requests_stream(kwargs)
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
            messages=list(replayed_messages), stream=stream, **base_call_args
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
        )

    working_messages: Sequence[Mapping[str, object]] = replayed_messages
    response: AnthropicMessagesResponse = await _AnthropicMessagesCall(fn=litellm.anthropic_messages).fn(
        messages=list(working_messages), stream=False, **loop_call_args
    )

    for _ in range(MAX_MCP_TOOL_USE_ITERATIONS):
        if _get_stop_reason(response) != "tool_use":
            break

        tool_use_blocks = _extract_tool_use_blocks(response)
        if not tool_use_blocks:
            break

        if not all(_is_gateway_tool_use(block, gateway_tool_names) for block in tool_use_blocks):
            break

        tool_results = await run_gateway_calls(tool_use_blocks)

        # Every tool call was skipped, so there is nothing to feed back; a
        # tool_result message with empty content is rejected by Anthropic.
        if not tool_results:
            break

        working_messages = (
            *working_messages,
            {"role": "assistant", "content": list(_content_blocks(response))},
            _build_tool_result_message(tool_results),
        )
        response = await _AnthropicMessagesCall(fn=litellm.anthropic_messages).fn(
            messages=list(working_messages), stream=False, **loop_call_args
        )
    else:
        verbose_logger.warning(
            "MCP tool loop hit its %s iteration cap for model %s; returning the last response",
            MAX_MCP_TOOL_USE_ITERATIONS,
            model,
        )

    gateway_calls_in_turn: Final = _gateway_calls_in_a_turn_for_the_client(response, gateway_tool_names)
    handed_back: Final = _turn_for_the_client(
        response,
        tuple(_gateway_calls_from_earlier_rounds(working_messages[len(replayed_messages) :], tool_server_map)),
        _build_tool_result_message(await run_gateway_calls(gateway_calls_in_turn) if gateway_calls_in_turn else ()),
        gateway_tool_names,
        tool_server_map,
    )
    client_response: Final = (
        await with_safeguard_results(handed_back, request_safeguards_evaluator(kwargs, working_messages))
        if classified_here
        else handed_back
    )
    if stream:
        from litellm.llms.anthropic.messages.native.fake_stream_iterator import (
            FakeAnthropicMessagesStreamIterator,
        )

        return FakeAnthropicMessagesStreamIterator(client_response)
    return client_response
