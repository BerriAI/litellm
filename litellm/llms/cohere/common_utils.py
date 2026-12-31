import json
from collections.abc import Mapping
from typing import Final, Literal

from pydantic import TypeAdapter

from litellm.llms.base_llm.base_utils import BaseLLMModelInfo
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.types.llms.cohere import (
    CohereV2StreamedContent,
    CohereV2StreamedMessageEnd,
    CohereV2StreamedToolCall,
    CohereV2Usage,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import (
    ChatCompletionToolCallChunk,
    ChatCompletionUsageBlock,
    Delta,
    GenericStreamingChunk,
    ModelResponseStream,
    ProviderSpecificModelInfo,
    StreamingChoices,
    Usage,
    generate_id,
)

_DECODED_JSON: Final = TypeAdapter(object)


class CohereError(BaseLLMException):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(status_code=status_code, message=message)


class CohereModelInfo(BaseLLMModelInfo):
    def get_provider_info(
        self,
        model: str,
    ) -> ProviderSpecificModelInfo | None:
        """
        Default values all models of this provider support.
        """
        return None

    def get_models(self, api_key: str | None = None, api_base: str | None = None) -> list[str]:
        """
        Returns a list of models supported by this provider.
        """
        return []

    @staticmethod
    def get_api_key(api_key: str | None = None) -> str | None:
        return api_key

    @staticmethod
    def get_api_base(
        api_base: str | None = None,
    ) -> str | None:
        return api_base

    def validate_environment(
        self,
        headers: Mapping[str, object],
        model: str,
        messages: list[AllMessageValues],
        optional_params: Mapping[str, object],
        litellm_params: Mapping[str, object],
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict[str, object]:
        return {}

    @staticmethod
    def get_base_model(model: str) -> str | None:
        """
        Returns the base model name from the given model name.

        Some providers like bedrock - can receive model=`invoke/anthropic.claude-3-opus-20240229-v1:0` or `converse/anthropic.claude-3-opus-20240229-v1:0`
            This function will return `anthropic.claude-3-opus-20240229-v1:0`
        """

    @staticmethod
    def get_cohere_route(model: str) -> Literal["v1", "v2"]:
        """
        Get the Cohere route for the given model.

        Args:
            model: The model name (e.g., "cohere_chat/v2/command-r-plus", "command-r-plus")

        Returns:
            "v2" for standard Cohere v2 API (default), "v1" for Cohere v1 API
        """
        # Check for explicit v1 route
        if "v1/" in model:
            return "v1"

        # Default to v2 for all other cases
        return "v2"


def validate_environment(
    headers: dict[str, object],
    model: str,
    messages: list[AllMessageValues],
    optional_params: dict,
    api_key: str | None = None,
) -> dict:
    """
    Return headers to use for cohere chat completion request

    Cohere API Ref: https://docs.cohere.com/reference/chat
    Expected headers:
    {
        "Request-Source": "unspecified:litellm",
        "accept": "application/json",
        "content-type": "application/json",
        "Authorization": "Bearer $CO_API_KEY"
    }
    """
    headers.update(
        {
            "Request-Source": "unspecified:litellm",
            "accept": "application/json",
            "content-type": "application/json",
        }
    )
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


class ModelResponseIterator:
    def __init__(self, streaming_response, sync_stream: bool, json_mode: bool | None = False):
        self.streaming_response = streaming_response
        self.response_iterator = self.streaming_response
        self.content_blocks: list[object] = []
        self.tool_index = -1
        self.json_mode = json_mode

    def chunk_parser(self, chunk: dict) -> GenericStreamingChunk:
        try:
            text = ""
            tool_use: Final[ChatCompletionToolCallChunk | None] = None
            is_finished = False
            finish_reason = ""
            usage: Final[ChatCompletionUsageBlock | None] = None
            provider_specific_fields = None

            index: Final = int(chunk.get("index", 0))

            if "text" in chunk:
                text = chunk["text"]
            elif "is_finished" in chunk and chunk["is_finished"] is True:
                is_finished = chunk["is_finished"]
                finish_reason = chunk["finish_reason"]

            if "citations" in chunk:
                provider_specific_fields = {"citations": chunk["citations"]}

            returned_chunk: Final = GenericStreamingChunk(
                text=text,
                tool_use=tool_use,
                is_finished=is_finished,
                finish_reason=finish_reason,
                usage=usage,
                index=index,
                provider_specific_fields=provider_specific_fields,
            )

            return returned_chunk

        except json.JSONDecodeError:
            raise ValueError(f"Failed to decode JSON from chunk: {chunk}")

    # Sync iterator
    def __iter__(self) -> "ModelResponseIterator":
        return self

    def __next__(self) -> GenericStreamingChunk:
        try:
            chunk: Final = self.response_iterator.__next__()
        except StopIteration:
            raise StopIteration
        except ValueError as e:
            raise RuntimeError(f"Error receiving chunk from stream: {e}")

        try:
            return self.convert_str_chunk_to_generic_chunk(chunk=chunk)
        except StopIteration:
            raise StopIteration
        except ValueError as e:
            raise RuntimeError(f"Error parsing chunk: {e},\nReceived chunk: {chunk}")

    def convert_str_chunk_to_generic_chunk(self, chunk: str) -> GenericStreamingChunk:
        """
        Convert a string chunk to a GenericStreamingChunk

        Note: This is used for Cohere pass through streaming logging
        """
        str_line = chunk
        if isinstance(chunk, bytes):  # Handle binary data
            str_line = chunk.decode("utf-8")  # Convert bytes to string
            index: Final = str_line.find("data:")
            if index != -1:
                str_line = str_line[index:]

        data_json: Final = _DECODED_JSON.validate_python(json.loads(str_line))
        if isinstance(data_json, dict):
            return self.chunk_parser(chunk=data_json)
        raise AttributeError(f"{type(data_json).__name__!r} object has no attribute 'get'", name="get", obj=data_json)

    # Async iterator
    def __aiter__(self) -> "ModelResponseIterator":
        self.async_response_iterator = self.streaming_response.__aiter__()
        return self

    async def __anext__(self) -> GenericStreamingChunk:
        try:
            chunk: Final = await self.async_response_iterator.__anext__()
        except StopAsyncIteration:
            raise StopAsyncIteration
        except ValueError as e:
            raise RuntimeError(f"Error receiving chunk from stream: {e}")

        try:
            return self.convert_str_chunk_to_generic_chunk(chunk=chunk)
        except StopAsyncIteration:
            raise StopAsyncIteration
        except ValueError as e:
            raise RuntimeError(f"Error parsing chunk: {e},\nReceived chunk: {chunk}")


def cohere_v2_usage(usage: CohereV2Usage) -> Usage | None:
    counted: Final = usage.billed_units or usage.tokens
    if counted is None:
        return None
    reasoning: Final = None if usage.tokens is None else usage.tokens.reasoning_tokens
    return Usage(
        prompt_tokens=counted.input_tokens,
        completion_tokens=counted.output_tokens,
        total_tokens=counted.input_tokens + counted.output_tokens,
        reasoning_tokens=None if reasoning is None else min(reasoning, counted.output_tokens),
    )


class CohereV2ModelResponseIterator:
    """V2-specific response iterator for Cohere streaming"""

    def __init__(self, streaming_response, sync_stream: bool, json_mode: bool | None = False):
        self.streaming_response = streaming_response
        self.response_iterator = self.streaming_response
        self.content_blocks: list[object] = []
        self.tool_index = -1
        self.json_mode = json_mode
        self.tool_call_indexes_with_arguments: frozenset[int] = frozenset()
        self.response_id: Final = generate_id()

    def _parse_content_delta(self, chunk: dict) -> tuple[str, str]:
        """Parse content-delta chunks into their answer text and their thinking text."""
        content: Final = CohereV2StreamedContent.model_validate(chunk)
        return content.text, content.thinking

    def _parse_tool_call_delta(self, chunk: dict, index: int) -> ChatCompletionToolCallChunk:
        """Parse tool-call-start and tool-call-delta chunks to extract tool calls."""
        tool_call: Final = CohereV2StreamedToolCall.model_validate(chunk)
        if tool_call.arguments:
            self.tool_call_indexes_with_arguments = self.tool_call_indexes_with_arguments | {index}
        return {
            "id": tool_call.id,
            "type": "function",
            "function": {"name": tool_call.name, "arguments": tool_call.arguments},
            "index": index,
        }

    def _parse_tool_call_end(self, index: int) -> ChatCompletionToolCallChunk | None:
        """Close a tool call that streamed no arguments with an empty JSON object, as OpenAI streams one."""
        if index in self.tool_call_indexes_with_arguments:
            return None
        return {"id": None, "type": "function", "function": {"name": None, "arguments": "{}"}, "index": index}

    def _parse_tool_plan_delta(self, chunk: dict) -> dict[str, object] | None:
        """Parse tool-plan-delta events to extract tool plan."""
        data: Final = chunk.get("data", {})
        delta: Final = data.get("delta", {})
        message: Final = delta.get("message", {})
        tool_plan: Final = message.get("tool_plan", "")
        if tool_plan:
            return {"tool_plan": tool_plan}
        return None

    def _parse_citation_start(self, chunk: dict) -> dict[str, object] | None:
        """Parse citation-start events to extract citations."""
        data: Final = chunk.get("data", {})
        delta: Final = data.get("delta", {})
        message: Final = delta.get("message", {})
        citations: Final = message.get("citations", {})
        if citations:
            citation_data: Final = {
                "start": citations.get("start", 0),
                "end": citations.get("end", 0),
                "text": citations.get("text", ""),
                "sources": citations.get("sources", []),
                "type": citations.get("type", "TEXT_CONTENT"),
            }
            return {"citations": [citation_data]}
        return None

    def _parse_message_end(self, chunk: dict) -> tuple[str, Usage | None]:
        """Parse message-end events to extract finish info and usage."""
        message_end: Final = CohereV2StreamedMessageEnd.model_validate(chunk)
        finish_reason: Final = message_end.finish_reason or "COMPLETE"
        return finish_reason, None if message_end.usage is None else cohere_v2_usage(message_end.usage)

    def chunk_parser(self, chunk: dict) -> GenericStreamingChunk | ModelResponseStream:
        """
        Parse Cohere v2 streaming chunks.

        v2 format:
        - Content: chunk.type == "content-delta" -> chunk.delta.message.content.text or .thinking
        - Tool calls: chunk.type in ("tool-call-start", "tool-call-delta") -> chunk.delta.message.tool_calls
        - Tool call end: chunk.type == "tool-call-end" -> "{}" arguments when the call streamed none
        - Tool plan: chunk.event == "tool-plan-delta" -> chunk.data.delta.message.tool_plan
        - Citations: chunk.event == "citation-start" -> chunk.data.delta.message.citations
        - Finish: chunk.type == "message-end" -> chunk.delta.finish_reason and chunk.delta.usage
        """
        try:
            text = ""
            reasoning_content = ""
            tool_use: ChatCompletionToolCallChunk | None = None
            finish_reason: str | None = None
            usage: Usage | None = None
            provider_specific_fields = None

            index: Final = int(chunk.get("index", 0))
            chunk_type: Final = chunk.get("type", "")
            event_type: Final = chunk.get("event", "")

            # Handle different chunk types
            if chunk_type == "content-delta":
                text, reasoning_content = self._parse_content_delta(chunk)
                if text and not reasoning_content and "citations" not in chunk:
                    return GenericStreamingChunk(
                        text=text, tool_use=None, is_finished=False, finish_reason="", usage=None, index=0
                    )
            elif chunk_type in ("tool-call-start", "tool-call-delta", "tool-call-end"):
                tool_use = (
                    self._parse_tool_call_end(index)
                    if chunk_type == "tool-call-end"
                    else self._parse_tool_call_delta(chunk, index)
                )
            elif event_type == "tool-plan-delta":
                provider_specific_fields = self._parse_tool_plan_delta(chunk)
            elif event_type == "citation-start":
                provider_specific_fields = self._parse_citation_start(chunk)
            elif chunk_type == "message-end":
                finish_reason, usage = self._parse_message_end(chunk)

            # Handle citations in any chunk type (fallback)
            if "citations" in chunk:
                if provider_specific_fields is None:
                    provider_specific_fields = {}
                provider_specific_fields["citations"] = chunk["citations"]

            return ModelResponseStream(
                choices=[
                    StreamingChoices(
                        index=0,
                        delta=Delta(
                            content=text,
                            reasoning_content=reasoning_content or None,
                            tool_calls=[tool_use] if tool_use is not None else None,
                            provider_specific_fields=provider_specific_fields,
                        ),
                        finish_reason=finish_reason,
                    )
                ],
                usage=usage,
                id=self.response_id,
            )

        except Exception as e:
            raise ValueError(f"Failed to parse v2 chunk: {e}, chunk: {chunk}")

    # Sync iterator
    def __iter__(self) -> "CohereV2ModelResponseIterator":
        return self

    def __next__(self) -> GenericStreamingChunk | ModelResponseStream:
        try:
            chunk: Final = self.response_iterator.__next__()
        except StopIteration:
            raise StopIteration
        except ValueError as e:
            raise RuntimeError(f"Error receiving chunk from stream: {e}")

        try:
            return self.convert_str_chunk_to_generic_chunk(chunk=chunk)
        except StopIteration:
            raise StopIteration
        except ValueError as e:
            raise RuntimeError(f"Error parsing chunk: {e},\nReceived chunk: {chunk}")

    def convert_str_chunk_to_generic_chunk(self, chunk: str) -> GenericStreamingChunk | ModelResponseStream:
        """
        Convert a string chunk to a streaming chunk for v2

        Note: This is used for Cohere v2 pass through streaming logging
        """
        str_line = chunk
        if isinstance(chunk, bytes):  # Handle binary data
            str_line = chunk.decode("utf-8")  # Convert bytes to string
            index: Final = str_line.find("data:")
            if index != -1:
                str_line = str_line[index:]

        data_json: Final = _DECODED_JSON.validate_python(json.loads(str_line))
        if isinstance(data_json, dict):
            return self.chunk_parser(chunk=data_json)
        raise ValueError(
            f"Failed to parse v2 chunk: {type(data_json).__name__!r} object has no attribute 'get', chunk: {data_json}"
        )

    # Async iterator
    def __aiter__(self) -> "CohereV2ModelResponseIterator":
        self.async_response_iterator = self.streaming_response.__aiter__()
        return self

    async def __anext__(self) -> GenericStreamingChunk | ModelResponseStream:
        try:
            chunk: Final = await self.async_response_iterator.__anext__()
        except StopAsyncIteration:
            raise StopAsyncIteration
        except ValueError as e:
            raise RuntimeError(f"Error receiving chunk from stream: {e}")

        try:
            return self.convert_str_chunk_to_generic_chunk(chunk=chunk)
        except StopAsyncIteration:
            raise StopAsyncIteration
        except ValueError as e:
            raise RuntimeError(f"Error parsing chunk: {e},\nReceived chunk: {chunk}")
