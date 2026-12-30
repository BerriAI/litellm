import json
from collections.abc import Mapping
from typing import Final

import httpx
from pydantic import ConfigDict, TypeAdapter

import litellm
from litellm import verbose_logger
from litellm.llms.base_llm.base_model_iterator import InBodyStreamError, raise_on_upstream_abort, stream_error_frame
from litellm.llms.custom_httpx.sse_lines import is_sse_payload_line
from litellm.llms.openai_like.common_utils import OpenAILikeError
from litellm.types.llms.openai import (
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionUsageBlock,
)
from litellm.types.utils import GenericStreamingChunk, Usage


def _usage_block(usage: Usage) -> ChatCompletionUsageBlock:
    return ChatCompletionUsageBlock(
        prompt_tokens=usage.prompt_tokens or 0,
        completion_tokens=usage.completion_tokens or 0,
        total_tokens=usage.total_tokens or 0,
        prompt_tokens_details=usage.prompt_tokens_details.model_dump() if usage.prompt_tokens_details else None,
        completion_tokens_details=(
            usage.completion_tokens_details.model_dump() if usage.completion_tokens_details else None
        ),
    )


_JSON_CHUNK: Final = TypeAdapter(dict[str, object], config=ConfigDict(strict=True))


def _raise_on_error_frame(chunk: Mapping[str, object]) -> None:
    error_frame: Final = stream_error_frame(chunk)
    if error_frame is not None:
        raise OpenAILikeError(
            status_code=error_frame.status_code, message=error_frame.message, body=error_frame.body
        ) from InBodyStreamError(error_frame)


class ModelResponseIterator:
    def __init__(self, streaming_response, sync_stream: bool, http_response: httpx.Response | None = None):
        self.streaming_response = streaming_response
        self.http_response: Final = http_response

    async def aclose(self) -> None:
        if self.http_response is not None:
            await self.http_response.aclose()

    def close(self) -> None:
        if self.http_response is not None:
            self.http_response.close()

    def chunk_parser(self, chunk: dict) -> GenericStreamingChunk:
        try:
            processed_chunk: Final = litellm.ModelResponseStream(**chunk)

            text = ""
            tool_use: ChatCompletionToolCallChunk | None = None
            is_finished = False
            finish_reason = ""
            usage: ChatCompletionUsageBlock | None = None

            # Usage-only final chunk (OpenAI ``stream_options.include_usage``)
            # arrives with an empty ``choices`` list — return usage without
            # indexing ``choices[0]``.
            if len(processed_chunk.choices) == 0:
                final_usage: Final[Usage | None] = getattr(processed_chunk, "usage", None)
                return GenericStreamingChunk(
                    text="",
                    tool_use=None,
                    is_finished=False,
                    finish_reason="",
                    usage=_usage_block(final_usage) if final_usage is not None else None,
                    index=0,
                )

            if processed_chunk.choices[0].delta.content is not None:
                text = processed_chunk.choices[0].delta.content

            if (
                processed_chunk.choices[0].delta.tool_calls is not None
                and len(processed_chunk.choices[0].delta.tool_calls) > 0
                and processed_chunk.choices[0].delta.tool_calls[0].function is not None
                and processed_chunk.choices[0].delta.tool_calls[0].function.arguments is not None
            ):
                tool_use = ChatCompletionToolCallChunk(
                    id=processed_chunk.choices[0].delta.tool_calls[0].id,
                    type="function",
                    function=ChatCompletionToolCallFunctionChunk(
                        name=processed_chunk.choices[0].delta.tool_calls[0].function.name,
                        arguments=processed_chunk.choices[0].delta.tool_calls[0].function.arguments,
                    ),
                    index=processed_chunk.choices[0].delta.tool_calls[0].index,
                )

            if processed_chunk.choices[0].finish_reason is not None:
                is_finished = True
                finish_reason = processed_chunk.choices[0].finish_reason

            usage_chunk: Final[Usage | None] = getattr(processed_chunk, "usage", None)
            if usage_chunk is not None:
                usage = _usage_block(usage_chunk)

            return GenericStreamingChunk(
                text=text,
                tool_use=tool_use,
                is_finished=is_finished,
                finish_reason=finish_reason,
                usage=usage,
                index=0,
            )
        except json.JSONDecodeError:
            raise ValueError(f"Failed to decode JSON from chunk: {chunk}")

    # Sync iterator
    def __iter__(self):
        self.response_iterator = self.streaming_response
        return self

    def __next__(self):
        if not hasattr(self, "response_iterator"):
            self.response_iterator = self.streaming_response
        chunk: Final = self._next_sse_data()
        try:
            json_chunk: Final = _JSON_CHUNK.validate_python(json.loads(chunk))
            _raise_on_error_frame(json_chunk)
            raise_on_upstream_abort(json_chunk)
            return self.chunk_parser(chunk=json_chunk)
        except ValueError as e:
            verbose_logger.debug(
                "Error parsing chunk: %s,\nReceived chunk: %s. Defaulting to empty chunk here.", e, chunk
            )
            return _empty_generic_chunk()

    def _next_sse_data(self) -> str:
        try:
            for raw_chunk in self.response_iterator:
                if sse_data := _sse_data(raw_chunk):
                    return sse_data
        except ValueError as e:
            raise RuntimeError(f"Error receiving chunk from stream: {e}")
        raise StopIteration

    # Async iterator
    def __aiter__(self):
        self.async_response_iterator = self.streaming_response.__aiter__()
        return self

    async def __anext__(self):
        chunk: Final = await self._anext_sse_data()
        if chunk == "[DONE]":
            raise StopAsyncIteration
        try:
            json_chunk: Final = _JSON_CHUNK.validate_python(json.loads(chunk))
            _raise_on_error_frame(json_chunk)
            raise_on_upstream_abort(json_chunk)
            return self.chunk_parser(chunk=json_chunk)
        except ValueError as e:
            verbose_logger.debug(
                "Error parsing chunk: %s,\nReceived chunk: %s. Defaulting to empty chunk here.", e, chunk
            )
            return _empty_generic_chunk()

    async def _anext_sse_data(self) -> str:
        try:
            async for raw_chunk in self.async_response_iterator:
                if sse_data := _sse_data(raw_chunk):
                    return sse_data
        except ValueError as e:
            raise RuntimeError(f"Error receiving chunk from stream: {e}")
        raise StopAsyncIteration


def _sse_data(raw_chunk: str) -> str:
    if not is_sse_payload_line(raw_chunk):
        return ""
    return (litellm.CustomStreamWrapper.strip_sse_data_from_chunk(raw_chunk) or "").strip()


def _empty_generic_chunk() -> GenericStreamingChunk:
    return GenericStreamingChunk(
        text="",
        is_finished=False,
        finish_reason="",
        usage=None,
        index=0,
        tool_use=None,
    )
