"""Helpers for handling MCP-aware `/chat/completions` requests."""

import asyncio
import logging
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, cast

import anyio
from pydantic import TypeAdapter
from typing_extensions import TypedDict, Unpack

from litellm._internal_context import internal_sub_call
from litellm.litellm_core_utils.agentic_loop_settings import validated_max_agentic_loops
from litellm.litellm_core_utils.allowed_tools_tool_choice import (
    allowed_tools_tool_choice_kept_on_follow_up,
    allowed_tools_tool_choice_with_gateway_tools_as_functions,
    is_allowed_tools_tool_choice,
    raise_if_mcp_tool_choice_forces_a_gateway_server,
)
from litellm.litellm_core_utils.hidden_params import (
    HIDDEN_PARAMS_ATTR,
    served_from_cache,
    set_hidden_param,
    set_hidden_params,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.responses.mcp.chat_stream_round_billing import ChatStreamRoundBilling, engaged_round_billing
from litellm.responses.mcp.litellm_proxy_mcp_handler import (
    LiteLLM_Proxy_MCP_Handler,
    MCPToolResult,
)
from litellm.responses.mcp.mcp_streaming_iterator import MAX_MCP_TOOL_CALL_ROUNDS
from litellm.responses.mcp.request_context import MCPRequestContext, resolve_inference_mcp_auth
from litellm.responses.mcp.round_billing import (
    billed_for_every_round,
    first_round_billed_on_failure,
    summed_cost_breakdown,
)
from litellm.types.utils import Message, ModelResponse, Usage
from litellm.utils import CustomStreamWrapper

if TYPE_CHECKING:
    from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth

_DELEGATED_ATTRIBUTE: Final = TypeAdapter(object)


class _MCPCompletionKwargs(TypedDict, total=False, extra_items=object):
    """Extra keywords forwarded verbatim to ``litellm.acompletion``, which owns their contract."""


def _add_mcp_metadata_to_response(
    response: ModelResponse | CustomStreamWrapper,
    openai_tools: Sequence[object] | None,
    tool_calls: Sequence[object] | None = None,
    tool_results: Sequence[object] | None = None,
) -> None:
    """
    Add MCP metadata to response's provider_specific_fields.

    This function adds MCP-related information to the response so that
    clients can access which tools were available, which were called, and
    what results were returned.

    For ModelResponse: adds to choices[].message.provider_specific_fields
    For CustomStreamWrapper: stores in _hidden_params and automatically adds to
    final chunk's delta.provider_specific_fields via CustomStreamWrapper._add_mcp_metadata_to_final_chunk()
    """
    if isinstance(response, CustomStreamWrapper):
        # For streaming, store MCP metadata in _hidden_params
        # CustomStreamWrapper._add_mcp_metadata_to_final_chunk() will automatically
        # add it to the final chunk's delta.provider_specific_fields
        if not hasattr(response, HIDDEN_PARAMS_ATTR):
            set_hidden_params(response, {})

        mcp_metadata: Final = {}
        if openai_tools:
            mcp_metadata["mcp_list_tools"] = openai_tools
        if tool_calls:
            mcp_metadata["mcp_tool_calls"] = tool_calls
        if tool_results:
            mcp_metadata["mcp_call_results"] = tool_results

        if mcp_metadata:
            hidden_params: Final = cast(  # cast-ok: preserve mapping operations on dynamic response metadata
                dict[str, object], getattr(response, HIDDEN_PARAMS_ATTR)
            )
            hidden_params["mcp_metadata"] = mcp_metadata
        return

    if not isinstance(response, ModelResponse):
        return

    if not hasattr(response, "choices") or not response.choices:
        return

    # Add MCP metadata to all choices' messages
    for choice in response.choices:
        message: Message | None = getattr(choice, "message", None)
        if message is not None:
            # Get existing provider_specific_fields or create new dict
            provider_fields = getattr(message, "provider_specific_fields", None) or {}

            # Add MCP metadata
            if openai_tools:
                provider_fields["mcp_list_tools"] = openai_tools
            if tool_calls:
                provider_fields["mcp_tool_calls"] = tool_calls
            if tool_results:
                provider_fields["mcp_call_results"] = tool_results

            # Set the provider_specific_fields
            setattr(message, "provider_specific_fields", provider_fields)


async def acompletion_with_mcp(
    model: str,
    messages: list,
    tools: list | None = None,
    **kwargs: Unpack[_MCPCompletionKwargs],  # kwargs-ok: forwarded verbatim to litellm.acompletion, which owns them
) -> ModelResponse | CustomStreamWrapper:
    """
    Async completion with MCP integration.

    This function handles MCP tool integration following the same pattern as aresponses_api_with_mcp.
    It's designed to be called from the synchronous completion() function and return a coroutine.

    When MCP tools with server_url="litellm_proxy" are provided, this function will:
    1. Get available tools from the MCP server manager
    2. Transform them to OpenAI format
    3. Call acompletion with the transformed tools
    4. If require_approval="never" and tool calls are returned, automatically execute them
    5. Continue with the tool results up to the configured round limit
    """
    from litellm import acompletion as litellm_acompletion

    # Parse MCP tools and separate from other tools
    (
        mcp_tools_with_litellm_proxy,
        other_tools,
    ) = await LiteLLM_Proxy_MCP_Handler.split_mcp_tools(tools)

    if not mcp_tools_with_litellm_proxy:
        # No MCP tools, proceed with regular completion
        return await litellm_acompletion(
            model=model,
            messages=messages,
            tools=tools,
            _skip_mcp_handler=True,
            **kwargs,
        )
    raise_if_mcp_tool_choice_forces_a_gateway_server(kwargs.get("tool_choice"), mcp_tools_with_litellm_proxy, model)

    user_api_key_auth: Final = await resolve_inference_mcp_auth(MCPRequestContext.caller_auth(kwargs))
    context: Final = MCPRequestContext.resolve(
        kwargs=MappingProxyType({**kwargs, "model": model}), tools=tools, mcp_auth=user_api_key_auth
    )
    request_tags: Final = list(context.request_tags) if context.request_tags else None
    mcp_auth_header: Final = context.mcp_auth_header
    mcp_server_auth_headers: Final = context.mcp_server_auth_headers
    oauth2_headers: Final = context.oauth2_headers
    raw_headers: Final = context.raw_headers

    # Process MCP tools (pass auth headers for dynamic auth)
    (
        deduplicated_mcp_tools,
        tool_server_map,
    ) = await LiteLLM_Proxy_MCP_Handler.process_mcp_tools_without_openai_transform(
        user_api_key_auth=user_api_key_auth,
        mcp_tools_with_litellm_proxy=mcp_tools_with_litellm_proxy,
        litellm_trace_id=context.litellm_trace_id,
        mcp_auth_header=mcp_auth_header,
        mcp_server_auth_headers=mcp_server_auth_headers,
        request_tags=request_tags,
        raw_headers=raw_headers,
    )

    openai_tools: Final = LiteLLM_Proxy_MCP_Handler.transform_mcp_tools_to_openai(
        deduplicated_mcp_tools,
        target_format="chat",
    )
    gateway: Final = await LiteLLM_Proxy_MCP_Handler.gateway_tools(
        kwargs.get("tool_choice"), tool_server_map, mcp_tools_with_litellm_proxy, user_api_key_auth
    )

    # Combine with other tools
    all_tools: Final = openai_tools + other_tools if (openai_tools or other_tools) else None

    # Determine if we should auto-execute tools
    should_auto_execute: Final = LiteLLM_Proxy_MCP_Handler.should_auto_execute_tools(
        mcp_tools_with_litellm_proxy=mcp_tools_with_litellm_proxy
    )

    # Prepare call parameters
    # Remove keys that shouldn't be passed to acompletion
    clean_kwargs: Final = {k: v for k, v in kwargs.items() if k not in ["acompletion"]}

    base_call_args: Final[dict[str, object]] = {
        "model": model,
        "messages": messages,
        "tools": all_tools,
        "_skip_mcp_handler": True,  # Prevent recursion
        **clean_kwargs,
        "tool_choice": allowed_tools_tool_choice_with_gateway_tools_as_functions(kwargs.get("tool_choice"), gateway),
    }

    # If not auto-executing, just make the call with transformed tools
    choice: Final = kwargs.get("tool_choice")
    if not should_auto_execute or choice == "none":
        response = await litellm_acompletion(**base_call_args)
        if isinstance(response, (ModelResponse, CustomStreamWrapper)):
            _add_mcp_metadata_to_response(
                response=response,
                openai_tools=openai_tools,
            )
        return response

    configured_rounds: Final = validated_max_agentic_loops(
        kwargs.get("max_agentic_loops"), field="litellm_params.max_agentic_loops"
    )
    # A forced choice would require the same tool on every follow-up. Only
    # allowed_tools already relaxes its mode to auto while retaining the list.
    ceiling: Final = MAX_MCP_TOOL_CALL_ROUNDS if configured_rounds is None else configured_rounds
    max_rounds: Final = ceiling if choice in (None, "auto") or is_allowed_tools_tool_choice(choice) else 1

    def gateway_calls(answer: ModelResponse) -> Sequence[object]:
        calls: Final = LiteLLM_Proxy_MCP_Handler.tool_calls_to_run(
            LiteLLM_Proxy_MCP_Handler.extract_tool_calls_from_chat_response(response=answer),
            choice,
            gateway,
        )
        if any(LiteLLM_Proxy_MCP_Handler.extract_tool_call_details(call)[0] not in tool_server_map for call in calls):
            return ()
        return calls

    stream: Final[object] = kwargs.get("stream", False)
    mock_tool_calls: Final = base_call_args.pop("mock_tool_calls", None)

    if stream:
        # Streaming mode: make initial call with streaming, collect chunks, detect tool calls
        initial_call_args = dict(base_call_args)
        initial_call_args["stream"] = True
        if mock_tool_calls is not None:
            initial_call_args["mock_tool_calls"] = mock_tool_calls

        # Make initial streaming call
        initial_stream: Final = await litellm_acompletion(**initial_call_args)

        if not isinstance(initial_stream, CustomStreamWrapper):
            # Not a stream, return as-is
            if isinstance(initial_stream, ModelResponse):
                _add_mcp_metadata_to_response(
                    response=initial_stream,
                    openai_tools=openai_tools,
                )
            return initial_stream

        # Create a custom async generator that collects chunks and handles tool execution
        from litellm.main import stream_chunk_builder
        from litellm.types.utils import ModelResponseStream

        class MCPStreamingIterator:
            """Custom iterator that collects chunks, detects tool calls, and adds MCP metadata to final chunk."""

            def __init__(
                self,
                stream_wrapper: CustomStreamWrapper,
                messages: list[object],
                tool_server_map,
                user_api_key_auth: "UserAPIKeyAuth | None",
                mcp_auth_header: str | None,
                mcp_server_auth_headers: dict[str, dict[str, str]] | None,
                oauth2_headers: dict[str, str] | None,
                raw_headers: dict[str, str] | None,
                litellm_call_id: str | None,
                litellm_trace_id: str | None,
                openai_tools: Sequence[object],
                base_call_args: Mapping[str, object],
                request_tags: list[str] | None,
            ):
                self.stream_wrapper = stream_wrapper
                self.messages = messages
                self.tool_server_map = tool_server_map
                self.user_api_key_auth = user_api_key_auth
                self.mcp_auth_header = mcp_auth_header
                self.mcp_server_auth_headers = mcp_server_auth_headers
                self.oauth2_headers = oauth2_headers
                self.raw_headers = raw_headers
                self.litellm_call_id = litellm_call_id
                self.litellm_trace_id = litellm_trace_id
                self.openai_tools = openai_tools
                self.base_call_args = base_call_args
                self.request_tags = request_tags
                self.collected_chunks: list[ModelResponseStream] = []
                self.tool_calls: Sequence[object] | None = None
                self.tool_results: list[MCPToolResult] | None = None
                self.complete_response: ModelResponse | None = None
                self.stream_exhausted = False
                self.tool_round = 0
                self.follow_up_stream = None
                self.follow_up_iterator = None
                self.follow_up_exhausted = False
                self._round_billing: ChatStreamRoundBilling | None = engaged_round_billing(initial_stream.logging_obj)
                self._unsent_usage_chunk: ModelResponseStream | None = None

            def __aiter__(self):
                return self

            def __del__(self) -> None:
                self.release_abandoned()

            def release_abandoned(self) -> None:
                round_billing: Final[object] = getattr(self, "_round_billing", None)
                if isinstance(round_billing, ChatStreamRoundBilling):
                    round_billing.release_abandoned()

            def _add_mcp_list_tools_to_chunk(self, chunk: ModelResponseStream) -> ModelResponseStream:
                """Add mcp_list_tools to the first chunk."""
                from litellm.types.utils import (
                    StreamingChoices,
                    add_provider_specific_fields,
                )

                if not self.openai_tools:
                    return chunk

                if hasattr(chunk, "choices") and chunk.choices:
                    for choice in chunk.choices:
                        if isinstance(choice, StreamingChoices) and hasattr(choice, "delta") and choice.delta:
                            # Get existing provider_specific_fields or create new dict
                            existing_fields = getattr(choice.delta, "provider_specific_fields", None) or {}
                            provider_fields = dict(existing_fields)  # Create a copy to avoid mutating the original

                            # Add only mcp_list_tools to first chunk
                            provider_fields["mcp_list_tools"] = self.openai_tools

                            # Use add_provider_specific_fields to ensure proper setting
                            # This function handles Pydantic model attribute setting correctly
                            add_provider_specific_fields(choice.delta, provider_fields)

                return chunk

            def _add_mcp_tool_metadata_to_final_chunk(self, chunk: ModelResponseStream) -> ModelResponseStream:
                """Add mcp_tool_calls and mcp_call_results to the final chunk."""
                from litellm.types.utils import (
                    StreamingChoices,
                    add_provider_specific_fields,
                )

                if hasattr(chunk, "choices") and chunk.choices:
                    for choice in chunk.choices:
                        if isinstance(choice, StreamingChoices) and hasattr(choice, "delta") and choice.delta:
                            # Get existing provider_specific_fields or create new dict
                            # Access the attribute directly to handle Pydantic model attributes correctly
                            existing_fields = {}
                            if hasattr(choice.delta, "provider_specific_fields"):
                                attr_value = getattr(choice.delta, "provider_specific_fields", None)
                                if attr_value is not None:
                                    # Create a copy to avoid mutating the original
                                    existing_fields = dict(attr_value) if isinstance(attr_value, dict) else {}

                            provider_fields = existing_fields

                            # Add tool_calls and tool_results if available
                            if self.tool_calls:
                                provider_fields["mcp_tool_calls"] = self.tool_calls
                            if self.tool_results:
                                provider_fields["mcp_call_results"] = self.tool_results

                            # Use add_provider_specific_fields to ensure proper setting
                            # This function handles Pydantic model attribute setting correctly
                            add_provider_specific_fields(choice.delta, provider_fields)

                return chunk

            async def _drain_inner_stream(self, stream: CustomStreamWrapper) -> tuple[ModelResponseStream, ...]:
                try:
                    return tuple([chunk async for chunk in stream])
                except Exception:
                    logging.getLogger("LiteLLM").exception(
                        "Error draining inner MCP stream after final chunk; spend logging may be incomplete"
                    )
                    return ()

            async def _complete_round(self, stream: CustomStreamWrapper) -> ModelResponseStream | None:
                drained: Final = await self._drain_inner_stream(stream)
                if self._round_billing is not None:
                    self._round_billing.complete_round()
                usage_chunks: Final = tuple(
                    chunk for chunk in drained if isinstance(getattr(chunk, "usage", None), Usage)
                )
                return usage_chunks[-1] if usage_chunks else None

            async def _follow_up_or_release(self, usage_chunk: ModelResponseStream | None) -> None:
                if self.tool_results and self.complete_response:
                    await self._prepare_follow_up_call()
                if self.follow_up_stream is not None:
                    return
                self._unsent_usage_chunk = usage_chunk
                if self._round_billing is not None:
                    self._round_billing.finish()

            async def __anext__(self) -> ModelResponseStream:
                round_billing: Final = self._round_billing
                if round_billing is None:
                    return await self._next_chunk()
                with round_billing.armed_while_reading():
                    try:
                        return await self._next_chunk()
                    except StopAsyncIteration:
                        finished: Final = round_billing.finish()
                        if finished.billed_cost is not None:
                            self.stream_wrapper.hidden_params["response_cost"] = finished.billed_cost
                        if finished.usage_chunk is None:
                            raise
                        return finished.usage_chunk
                    except asyncio.CancelledError:
                        with anyio.CancelScope(shield=True):
                            await round_billing.bill_in_flight_round()
                        raise
                    except Exception:
                        round_billing.fail()
                        raise

            async def _next_chunk(self) -> ModelResponseStream:
                # Phase 1: Collect and yield initial stream chunks
                if not self.stream_exhausted:
                    # Get the iterator from the stream wrapper
                    if not hasattr(self, "_stream_iterator"):
                        self._stream_iterator = self.stream_wrapper.__aiter__()
                        # Add mcp_list_tools to the first chunk (available from the start)
                        _add_mcp_metadata_to_response(
                            response=self.stream_wrapper,
                            openai_tools=self.openai_tools,
                        )

                    try:
                        chunk = await self._stream_iterator.__anext__()
                        self.collected_chunks.append(chunk)

                        # Add mcp_list_tools to the first chunk
                        if len(self.collected_chunks) == 1:
                            chunk = self._add_mcp_list_tools_to_chunk(chunk)

                        # Check if this is the final chunk (has finish_reason)
                        is_final: Final = (
                            hasattr(chunk, "choices")
                            and chunk.choices
                            and hasattr(chunk.choices[0], "finish_reason")
                            and chunk.choices[0].finish_reason is not None
                        )

                        if is_final:
                            self.stream_exhausted = True
                            usage_chunk: Final = await self._complete_round(self.stream_wrapper)
                            self._collect_tool_calls()
                            await self._process_tool_calls()
                            chunk = self._add_mcp_tool_metadata_to_final_chunk(chunk)
                            await self._follow_up_or_release(usage_chunk)

                        return chunk
                    except StopAsyncIteration:
                        self.stream_exhausted = True
                        drained_usage_chunk: Final = await self._complete_round(self.stream_wrapper)
                        # Process tool calls after stream is exhausted
                        self._collect_tool_calls()
                        await self._process_tool_calls()
                        # If we have chunks, yield the final one with metadata
                        if self.collected_chunks:
                            final_chunk = self.collected_chunks[-1]
                            final_chunk = self._add_mcp_tool_metadata_to_final_chunk(final_chunk)
                            await self._follow_up_or_release(drained_usage_chunk)
                            return final_chunk

                # Phase 2: Yield follow-up stream chunks if available
                if self.follow_up_stream and not self.follow_up_exhausted:
                    if not self.follow_up_iterator:
                        self.follow_up_iterator = self.follow_up_stream.__aiter__()
                        from litellm._logging import verbose_logger

                        verbose_logger.debug("Follow-up stream iterator created")

                    try:
                        chunk = await self.follow_up_iterator.__anext__()
                        from litellm._logging import verbose_logger

                        verbose_logger.debug("Follow-up chunk yielded: %s", chunk)
                    except StopAsyncIteration:
                        self.follow_up_exhausted = True
                        from litellm._logging import verbose_logger

                        verbose_logger.debug("Follow-up stream exhausted")
                        # After follow-up stream is exhausted, check if we need to raise StopAsyncIteration
                        raise StopAsyncIteration
                    if self._follow_up_has_calls(chunk):
                        usage: Final = await self._complete_round(self.follow_up_stream)
                        self.follow_up_stream = None
                        self.follow_up_iterator = None
                        await self._process_tool_calls()
                        self._add_mcp_tool_metadata_to_final_chunk(chunk)
                        await self._follow_up_or_release(usage)
                        return chunk
                    client_chunk: Final = (
                        chunk if self._round_billing is None else self._round_billing.client_chunk(chunk)
                    )
                    return await self._next_chunk() if client_chunk is None else client_chunk

                # If we're here and follow_up_stream is None but we expected it, log a warning
                if (
                    self.stream_exhausted
                    and self.tool_results
                    and self.complete_response
                    and self.follow_up_stream is None
                ):
                    from litellm._logging import verbose_logger

                    verbose_logger.warning("Follow-up stream was not created despite having tool results")

                unsent_usage_chunk: Final = self._unsent_usage_chunk
                if unsent_usage_chunk is None:
                    raise StopAsyncIteration
                self._unsent_usage_chunk = None
                return unsent_usage_chunk

            def _follow_up_has_calls(self, chunk: ModelResponseStream) -> bool:
                if self.tool_round >= max_rounds:
                    return False
                self.collected_chunks.append(chunk)
                if not chunk.choices or getattr(chunk.choices[0], "finish_reason", None) is None:
                    return False
                if not any(any(c.delta.tool_calls for c in part.choices) for part in self.collected_chunks):
                    return False
                self._collect_tool_calls()
                return bool(self.tool_calls)

            def _collect_tool_calls(self) -> None:
                if not self.collected_chunks:
                    return
                answer: Final = stream_chunk_builder(chunks=self.collected_chunks, messages=self.messages)
                if isinstance(answer, ModelResponse):
                    self.complete_response = answer
                    self.tool_calls = gateway_calls(answer)

            async def _process_tool_calls(self) -> None:
                if self.tool_calls:
                    # Execute tool calls
                    self.tool_results = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
                        tool_server_map=self.tool_server_map,
                        served_tools=deduplicated_mcp_tools,
                        tool_calls=self.tool_calls,
                        user_api_key_auth=self.user_api_key_auth,
                        mcp_auth_header=self.mcp_auth_header,
                        mcp_server_auth_headers=self.mcp_server_auth_headers,
                        oauth2_headers=self.oauth2_headers,
                        raw_headers=self.raw_headers,
                        litellm_call_id=self.litellm_call_id,
                        litellm_trace_id=self.litellm_trace_id,
                        request_tags=self.request_tags,
                        guardrail_context=context.guardrail_context,
                    )

            async def _prepare_follow_up_call(self):
                """Prepare and initiate follow-up call with tool results."""
                if self.follow_up_stream is not None:
                    return  # Already prepared

                if not self.tool_results or not self.complete_response:
                    return

                # Create follow-up messages with tool results
                follow_up_messages: Final = LiteLLM_Proxy_MCP_Handler.create_follow_up_messages_for_chat(
                    original_messages=self.messages,
                    response=self.complete_response,
                    tool_results=self.tool_results,
                )

                # Make follow-up call with streaming
                follow_up_call_args: Final[dict[str, object]] = {
                    **self.base_call_args,
                    **allowed_tools_tool_choice_kept_on_follow_up(self.base_call_args.get("tool_choice")),
                    "messages": follow_up_messages,
                    "stream": True,
                    "_skip_mcp_handler": True,
                }

                # Import litellm here to ensure we get the patched version
                # This ensures the patch works correctly in tests
                import litellm

                earlier_rounds: Final = None if self._round_billing is None else self._round_billing.bank_first_round()
                follow_up_response: Final = await litellm.acompletion(**follow_up_call_args)

                # Ensure follow-up response is a CustomStreamWrapper
                if isinstance(follow_up_response, CustomStreamWrapper):
                    if earlier_rounds is not None:
                        follow_up_response.bill_failure_after_earlier_rounds(earlier_rounds)
                    follow_up_response.messages = follow_up_messages
                    if self._round_billing is not None:
                        self._round_billing.follow_up_started(follow_up_response.partial_response)
                    self.messages = list(follow_up_messages)
                    self.collected_chunks = []
                    self.tool_calls = None
                    self.tool_results = None
                    self.complete_response = None
                    self.tool_round += 1
                    self.follow_up_stream = follow_up_response
                    from litellm._logging import verbose_logger

                    verbose_logger.debug("Follow-up stream created successfully")
                else:
                    # Unexpected response type - log and set to None
                    from litellm._logging import verbose_logger

                    verbose_logger.warning(
                        "Follow-up response is not a CustomStreamWrapper: %s", type(follow_up_response)
                    )
                    self.follow_up_stream = None

        # Create the custom iterator
        iterator: Final = MCPStreamingIterator(
            stream_wrapper=initial_stream,
            messages=messages,
            tool_server_map=tool_server_map,
            user_api_key_auth=user_api_key_auth,
            mcp_auth_header=mcp_auth_header,
            mcp_server_auth_headers=mcp_server_auth_headers,
            oauth2_headers=oauth2_headers,
            raw_headers=raw_headers,
            litellm_call_id=context.litellm_call_id,
            litellm_trace_id=context.litellm_trace_id,
            openai_tools=openai_tools,
            base_call_args=base_call_args,
            request_tags=request_tags,
        )

        # Create a wrapper class that delegates to our custom iterator
        # We'll use a simple approach: just replace the __aiter__ method
        class MCPStreamWrapper(CustomStreamWrapper):
            def __init__(self, original_wrapper: CustomStreamWrapper, custom_iterator: MCPStreamingIterator):
                # Initialize with the same parameters as original wrapper
                super().__init__(
                    completion_stream=None,
                    model=getattr(original_wrapper, "model", "unknown"),
                    logging_obj=original_wrapper.logging_obj,
                    custom_llm_provider=getattr(original_wrapper, "custom_llm_provider", None),
                    stream_options=getattr(original_wrapper, "stream_options", None),
                    make_call=getattr(original_wrapper, "make_call", None),
                    _response_headers=getattr(original_wrapper, "_response_headers", None),
                )
                self._original_wrapper = original_wrapper
                self._custom_iterator = custom_iterator
                # Copy important attributes from original wrapper
                if hasattr(original_wrapper, "_hidden_params"):
                    self._hidden_params = original_wrapper._hidden_params
                # For synchronous iteration, we need to run the async iterator
                self._sync_iterator = None
                self._sync_loop = None

            def __aiter__(self):
                return self._custom_iterator

            async def aclose(self) -> None:
                self._custom_iterator.release_abandoned()
                await super().aclose()

            def __iter__(self):
                # For synchronous iteration, create a sync wrapper
                if self._sync_iterator is None:
                    try:
                        self._sync_loop = asyncio.get_event_loop()
                    except RuntimeError:
                        self._sync_loop = asyncio.new_event_loop()
                        asyncio.set_event_loop(self._sync_loop)
                    self._sync_iterator = _SyncIteratorWrapper(self._custom_iterator, self._sync_loop)
                return self._sync_iterator

            def __next__(self):
                # Delegate to sync iterator
                if self._sync_iterator is None:
                    self.__iter__()
                return next(self._sync_iterator)

            def __getattr__(self, name: str) -> object:
                # Delegate all other attributes to original wrapper
                return _DELEGATED_ATTRIBUTE.validate_python(getattr(self._original_wrapper, name))

        # Helper class to wrap async iterator for sync iteration
        class _SyncIteratorWrapper:
            def __init__(self, async_iterator, loop: asyncio.AbstractEventLoop):
                self._async_iterator = async_iterator
                self._loop = loop
                self._iterator = None

            def __iter__(self):
                return self

            def __next__(self):
                if self._iterator is None:
                    # __aiter__ might be async, so we need to await it
                    aiter_result: Final = self._async_iterator.__aiter__()
                    if hasattr(aiter_result, "__await__"):
                        # It's a coroutine, await it
                        self._iterator = self._loop.run_until_complete(aiter_result)
                    else:
                        # It's already an iterator
                        self._iterator = aiter_result
                try:
                    return self._loop.run_until_complete(self._iterator.__anext__())
                except StopAsyncIteration:
                    raise StopIteration

        return cast(CustomStreamWrapper, MCPStreamWrapper(initial_stream, iterator))

    initial_call_args = dict(base_call_args)
    initial_call_args["stream"] = False
    if mock_tool_calls is not None:
        initial_call_args["mock_tool_calls"] = mock_tool_calls

    logging_obj: Final = kwargs.get("litellm_logging_obj")
    if isinstance(logging_obj, LiteLLMLoggingObj):
        logging_obj.carry_failed_attempt_usage()
    with internal_sub_call(logging_obj.litellm_call_id if isinstance(logging_obj, LiteLLMLoggingObj) else None):
        initial_response: Final = await litellm_acompletion(**initial_call_args)
    if not isinstance(initial_response, ModelResponse):
        return initial_response

    current = initial_response  # rebind-ok: carries the response and usage through each round
    history: Sequence[Mapping[str, object]] | None = None  # rebind-ok: grows by one turn per tool round
    all_calls: tuple[object, ...] = ()  # rebind-ok: append each completed batch
    all_results: tuple[MCPToolResult, ...] = ()  # rebind-ok: append each completed batch
    for _ in range(max_rounds):
        calls = gateway_calls(current)
        if not calls:
            break
        prior_cost = logging_obj.cost_breakdown if isinstance(logging_obj, LiteLLMLoggingObj) else None
        with first_round_billed_on_failure(logging_obj, current):
            results = await LiteLLM_Proxy_MCP_Handler.execute_tool_calls(
                tool_server_map=tool_server_map,
                tool_calls=calls,
                served_tools=deduplicated_mcp_tools,
                user_api_key_auth=user_api_key_auth,
                mcp_auth_header=mcp_auth_header,
                mcp_server_auth_headers=mcp_server_auth_headers,
                oauth2_headers=oauth2_headers,
                raw_headers=raw_headers,
                litellm_call_id=context.litellm_call_id,
                litellm_trace_id=context.litellm_trace_id,
                request_tags=request_tags,
                guardrail_context=context.guardrail_context,
            )
            all_calls = (*all_calls, *calls)
            if not results:
                break
            all_results = (*all_results, *results)
            history = LiteLLM_Proxy_MCP_Handler.create_follow_up_messages_for_chat(
                original_messages=messages if history is None else history,
                response=current,
                tool_results=results,
            )
            follow_up_call_args = {
                **base_call_args,
                **allowed_tools_tool_choice_kept_on_follow_up(base_call_args.get("tool_choice")),
                "messages": history,
                "stream": stream,
            }
            with internal_sub_call(logging_obj.litellm_call_id if isinstance(logging_obj, LiteLLMLoggingObj) else None):
                following = await litellm_acompletion(**follow_up_call_args)
        if not isinstance(following, ModelResponse):
            return following
        new_cost = logging_obj.cost_breakdown if isinstance(logging_obj, LiteLLMLoggingObj) else None
        if isinstance(logging_obj, LiteLLMLoggingObj):
            logging_obj.cost_breakdown = summed_cost_breakdown(current, prior_cost, following, new_cost)
        billed = billed_for_every_round(current, prior_cost, following, new_cost)
        if not served_from_cache(current) and served_from_cache(following):
            set_hidden_param(billed, "cache_hit", False)
        current = billed

    _add_mcp_metadata_to_response(current, openai_tools, list(all_calls), list(all_results))
    return current
