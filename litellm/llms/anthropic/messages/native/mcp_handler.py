"""
MCP gateway support for the Anthropic `/v1/messages` API.

Mirrors ``litellm.responses.mcp.chat_completions_handler`` but speaks the
Anthropic Messages shapes: tools carry an ``input_schema``, the model asks for a
tool through a ``tool_use`` content block, and results are fed back as
``tool_result`` blocks in a user message.
"""

from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Final, NamedTuple

from litellm._logging import verbose_logger
from litellm.responses.mcp.request_context import MCPRequestContext
from litellm.types.llms.anthropic import (
    AnthropicMessagesTool,
    AnthropicMessagesToolResultParam,
    AnthropicMessagesUserMessageParam,
)
from litellm.types.llms.anthropic_messages.anthropic_response import (
    AnthropicMessagesResponse,
)

MAX_MCP_TOOL_USE_ITERATIONS: Final = 10


class _AnthropicMessagesCall(NamedTuple):
    fn: Callable[..., Awaitable[AnthropicMessagesResponse | Iterator[bytes] | AsyncIterator[object]]]


def _get_response_content(response: AnthropicMessagesResponse) -> Sequence[Mapping[str, object]]:
    content: Final = response.get("content")
    if not isinstance(content, list):
        return ()
    return tuple(block for block in content if isinstance(block, dict))


def _extract_tool_use_blocks(response: AnthropicMessagesResponse) -> Sequence[Mapping[str, object]]:
    """Return the ``tool_use`` content blocks the model emitted."""
    return tuple(block for block in _get_response_content(response) if block.get("type") == "tool_use")


def _split_owned_tool_use_blocks(
    tool_use_blocks: Sequence[Mapping[str, object]], tool_server_map: Mapping[str, str]
) -> tuple[Sequence[Mapping[str, object]], Sequence[Mapping[str, object]]]:
    """
    Split a turn's ``tool_use`` blocks into the ones the proxy owns and the ones the client owns.

    A block is proxy-owned when its name resolves in ``tool_server_map``, i.e. the proxy injected that tool and is
    the only party that can run it. Every other block belongs to the client (``Read``, ``Bash``, ...): the proxy has
    no server for it, and running it here is what produced the swallowed ``Error executing tool: '<name>'``.
    """
    owned: list[Mapping[str, object]] = []
    client_owned: list[Mapping[str, object]] = []
    for block in tool_use_blocks:
        name: Final = block.get("name")
        (owned if isinstance(name, str) and name in tool_server_map else client_owned).append(block)
    return tuple(owned), tuple(client_owned)


def _without_owned_blocks(
    response: AnthropicMessagesResponse, tool_server_map: Mapping[str, str]
) -> AnthropicMessagesResponse:
    """Return the response as the client must see it: with the proxy's injected ``tool_use`` blocks removed."""
    content: Final = response.get("content")
    if not isinstance(content, list):
        return response
    visible: Final = [
        block
        for block in content
        if not (
            isinstance(block, dict)
            and block.get("type") == "tool_use"
            and isinstance(block.get("name"), str)
            and block["name"] in tool_server_map
        )
    ]
    if len(visible) == len(content):
        return response
    return {**response, "content": visible}  # type: ignore[return-value]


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
    working_messages: Sequence[Mapping[str, object]] = tuple(messages)
    response: AnthropicMessagesResponse = await _AnthropicMessagesCall(fn=litellm.anthropic_messages).fn(
        messages=list(working_messages), stream=False, **loop_call_args
    )

    for _ in range(MAX_MCP_TOOL_USE_ITERATIONS):
        if _get_stop_reason(response) != "tool_use":
            break

        tool_use_blocks = _extract_tool_use_blocks(response)
        if not tool_use_blocks:
            break

        owned_blocks, client_owned_blocks = _split_owned_tool_use_blocks(tool_use_blocks, tool_server_map)
        # The turn goes back to the client whenever it carries a call the client owns, and also when it carries
        # none of ours. Running our subset here would spend a call whose result cannot reach the model before the
        # client answers its own, so the injected work waits for the client's next request, where the model can
        # re-issue it. This is the case that used to reach the executor and fail on a name it has no server for.
        if client_owned_blocks or not owned_blocks:
            break

        tool_results = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
            tool_server_map=tool_server_map,
            served_tools=deduplicated_mcp_tools,
            tool_calls=list(owned_blocks),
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

        # Every tool call was skipped, so there is nothing to feed back; a
        # tool_result message with empty content is rejected by Anthropic.
        if not tool_results:
            break

        working_messages = (
            *working_messages,
            {"role": "assistant", "content": list(_get_response_content(response))},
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

    # Whatever path ended the loop, the client must never see a ``tool_use`` block for a tool it cannot run: the
    # injected tools are the gateway's, and their results stay in the conversation upstream.
    client_response: Final = _without_owned_blocks(
        (
            await with_safeguard_results(response, request_safeguards_evaluator(kwargs, working_messages))
            if classified_here
            else response
        ),
        tool_server_map,
    )
    if stream:
        from litellm.llms.anthropic.messages.native.fake_stream_iterator import (
            FakeAnthropicMessagesStreamIterator,
        )

        return FakeAnthropicMessagesStreamIterator(client_response)
    return client_response
