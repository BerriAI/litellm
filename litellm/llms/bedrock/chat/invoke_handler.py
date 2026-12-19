import json
import types
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Annotated, Final, TypeVar, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field, RootModel, TypeAdapter, ValidationError

import litellm
from litellm import verbose_logger
from litellm._uuid import uuid
from litellm.constants import RESPONSE_FORMAT_TOOL_NAME
from litellm.litellm_core_utils.aws_event_stream import EventStreamTally
from litellm.litellm_core_utils.core_helpers import map_finish_reason
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.llm_cost_calc.guardrail_cost import object_mapping
from litellm.litellm_core_utils.llm_response_utils.get_headers import provider_request_id_headers
from litellm.litellm_core_utils.optional_imports import ensure_optional_import
from litellm.litellm_core_utils.prompt_templates.common_utils import native_redacted_thinking_data
from litellm.llms.anthropic.chat.handler import (
    ModelResponseIterator as AnthropicModelResponseIterator,
)
from litellm.llms.anthropic.chat.transformation import JsonModeRequest
from litellm.llms.base_llm.base_utils import ResponseFormatSchema
from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig, converse_original_tool_names
from litellm.llms.bedrock.common_utils import BEDROCK_INVOKE_TRACE_FIELD
from litellm.llms.custom_httpx.http_handler import (
    AsyncHTTPHandler,
    HTTPHandler,
    get_async_httpx_client,
    get_httpx_client,
)
from litellm.llms.custom_httpx.stream_close import aclose_if_supported, aiter_bytes_then_close
from litellm.types.llms.bedrock import *
from litellm.types.llms.openai import (
    ChatCompletionRedactedThinkingBlock,
    ChatCompletionThinkingBlock,
    ChatCompletionToolCallChunk,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionUsageBlock,
)
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageToolCall,
    Choices,
    Delta,
    Function,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    Usage,
)
from litellm.types.utils import GenericStreamingChunk as GChunk

from ..common_utils import (
    BedrockError,
    BedrockEventStreamResponseDict,
    bedrock_event_stream_header,
    bedrock_event_stream_response,
    bedrock_stream_event_error_status,
    build_bedrock_stream_error,
    build_bedrock_stream_event_error,
    error_response_text,
    get_bedrock_response_stream_shape,
    get_bedrock_stream_event_statuses,
    invoke_takes_openai_chat_body,
    served_service_tier,
)

if TYPE_CHECKING:
    from botocore.eventstream import EventStreamMessage
    from botocore.model import Shape

    from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler

converse_config: Final = AmazonConverseConfig()
_NO_TOOL_RENAMES: Final[Mapping[str, str]] = types.MappingProxyType({})
NOVA_INVOKE_STREAM_EVENT_TYPES: Final = (
    "messageStart",
    "contentBlockStart",
    "contentBlockDelta",
    "contentBlockStop",
    "messageStop",
    "metadata",
)
NOVA_INVOKE_STREAM_EVENT_PAYLOAD: Final = TypeAdapter(dict[str, object])


class _MistralInvokeChatFunction(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    arguments: str


class _MistralInvokeChatToolCall(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    function: _MistralInvokeChatFunction


class _MistralInvokeChatToolCalls(RootModel[tuple[_MistralInvokeChatToolCall, ...]]):
    model_config = ConfigDict(frozen=True)


class _MistralInvokeChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    content: Annotated[str | object, Field(union_mode="left_to_right")] = None
    tool_calls: Annotated[_MistralInvokeChatToolCalls | object, Field(union_mode="left_to_right")] = None


class _MistralInvokeChatChoice(BaseModel):
    model_config = ConfigDict(frozen=True)

    message: _MistralInvokeChatMessage
    finish_reason: str | None = None
    stop_reason: str | None = None


class _MistralInvokeChatUsage(BaseModel):
    model_config = ConfigDict(frozen=True)

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class _MistralInvokeChatEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    choices: Annotated[tuple[_MistralInvokeChatChoice, ...], Field(min_length=1)]
    usage: Annotated[_MistralInvokeChatUsage | object, Field(union_mode="left_to_right")] = None


class _OpenAIDeltaChoice(BaseModel):
    model_config = ConfigDict(frozen=True)

    delta: Mapping[str, object]


class _OpenAIDeltaEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    choices: Annotated[tuple[_OpenAIDeltaChoice, ...], Field(min_length=1)]


_MISTRAL_INVOKE_EVENT: Final[TypeAdapter[_MistralInvokeChatEvent | _OpenAIDeltaEvent | Mapping[str, object]]] = (
    TypeAdapter(
        Annotated[_MistralInvokeChatEvent | _OpenAIDeltaEvent | Mapping[str, object], Field(union_mode="left_to_right")]
    )
)


class _InvocationTokenCounts(BaseModel):
    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(alias="inputTokenCount")
    output_tokens: int = Field(alias="outputTokenCount")


_INVOCATION_TOKEN_COUNTS_OR_OTHER: Final[TypeAdapter[_InvocationTokenCounts | object]] = TypeAdapter(
    Annotated[_InvocationTokenCounts | object, Field(union_mode="left_to_right")]
)


def _with_invocation_metrics_usage(
    event: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: OpenAIChatCompletionStreamingHandler.chunk_parser takes a dict
    counts: Final = _INVOCATION_TOKEN_COUNTS_OR_OTHER.validate_python(event.get("amazon-bedrock-invocationMetrics"))
    if not isinstance(counts, _InvocationTokenCounts):
        return dict(event)
    return {
        **event,
        "usage": Usage(
            prompt_tokens=counts.input_tokens,
            completion_tokens=counts.output_tokens,
            total_tokens=counts.input_tokens + counts.output_tokens,
        ),
    }


def _mistral_invoke_tool_call_chunk(
    text: str,
    tool_calls: _MistralInvokeChatToolCalls,
    finish_reason: str | None,
    usage: _MistralInvokeChatUsage | None,
) -> ModelResponseStream:
    return ModelResponseStream(
        choices=[
            StreamingChoices(
                index=0,
                delta=Delta(
                    content=text or None,
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            index=index,
                            id=call.id,
                            type="function",
                            function=Function(name=call.function.name, arguments=call.function.arguments),
                        )
                        for index, call in enumerate(tool_calls.root)
                    ],
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=(
            Usage(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
            )
            if usage is not None
            else None
        ),
    )


def _mistral_invoke_chat_chunk(event: _MistralInvokeChatEvent) -> GChunk | ModelResponseStream:
    choice: Final = event.choices[0]
    finish_reason: Final = choice.finish_reason or choice.stop_reason
    text: Final = choice.message.content if isinstance(choice.message.content, str) else ""
    usage: Final = event.usage if isinstance(event.usage, _MistralInvokeChatUsage) else None
    if isinstance(choice.message.tool_calls, _MistralInvokeChatToolCalls) and choice.message.tool_calls.root:
        return _mistral_invoke_tool_call_chunk(text, choice.message.tool_calls, finish_reason, usage)
    return GChunk(
        text=text,
        is_finished=finish_reason is not None,
        finish_reason=finish_reason or "",
        usage=(
            ChatCompletionUsageBlock(
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                total_tokens=usage.total_tokens,
            )
            if usage is not None
            else None
        ),
        index=0,
        tool_use=None,
    )


class AmazonCohereChatConfig:
    """
    Reference - https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-cohere-command-r-plus.html
    """

    documents: list[Document] | None = None
    search_queries_only: bool | None = None
    preamble: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    p: float | None = None
    k: float | None = None
    prompt_truncation: str | None = None
    frequency_penalty: float | None = None
    presence_penalty: float | None = None
    seed: int | None = None
    return_prompt: bool | None = None
    stop_sequences: list[str] | None = None
    raw_prompting: bool | None = None

    def __init__(
        self,
        documents: list[Document] | None = None,
        search_queries_only: bool | None = None,
        preamble: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        p: float | None = None,
        k: float | None = None,
        prompt_truncation: str | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        seed: int | None = None,
        return_prompt: bool | None = None,
        stop_sequences: str | None = None,
        raw_prompting: bool | None = None,
    ) -> None:
        locals_: Final[Mapping[str, object]] = types.MappingProxyType(locals().copy())
        for key, value in locals_.items():
            if key != "self" and value is not None:
                setattr(self.__class__, key, value)

    @classmethod
    def get_config(cls):
        class_attributes: Final[Mapping[str, object]] = types.MappingProxyType(cls.__dict__)
        return {
            k: v
            for k, v in class_attributes.items()
            if not k.startswith("__")
            and not isinstance(
                v,
                (
                    types.FunctionType,
                    types.BuiltinFunctionType,
                    classmethod,
                    staticmethod,
                ),
            )
            and v is not None
        }

    def get_supported_openai_params(self) -> list[str]:
        return [
            "max_tokens",
            "max_completion_tokens",
            "stream",
            "stop",
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "seed",
            "stop",
            "tools",
            "tool_choice",
        ]

    def map_openai_params(self, non_default_params: dict, optional_params: dict) -> dict:
        for param, value in non_default_params.items():
            if param == "max_tokens" or param == "max_completion_tokens":
                optional_params["max_tokens"] = value
            if param == "stream":
                optional_params["stream"] = value
            if param == "stop":
                if isinstance(value, str):
                    value = [value]
                optional_params["stop_sequences"] = value
            if param == "temperature":
                optional_params["temperature"] = value
            if param == "top_p":
                optional_params["p"] = value
            if param == "frequency_penalty":
                optional_params["frequency_penalty"] = value
            if param == "presence_penalty":
                optional_params["presence_penalty"] = value
            if "seed":
                optional_params["seed"] = value
        return optional_params


_REQUEST_BODY: Final = TypeAdapter(Mapping[str, object])
_MESSAGES: Final = TypeAdapter(tuple[object, ...])


def response_format_schema_from_request(data: str, json_mode: bool | None) -> ResponseFormatSchema | None:
    if not json_mode:
        return None
    try:
        body: Final = _REQUEST_BODY.validate_python(json.loads(data))
    except (json.JSONDecodeError, ValidationError):
        return None
    return JsonModeRequest.model_validate(body).tool_schema()


def _stream_decoder(
    bedrock_invoke_provider: litellm.BEDROCK_INVOKE_PROVIDERS_LITERAL | None,
    *,
    model: str,
    json_mode: bool | None,
    sync_stream: bool,
    response_format_schema: ResponseFormatSchema | None = None,
    optional_params: Mapping[str, object] | None = None,
    messages: Iterable[object] = (),
) -> "AWSEventStreamDecoder":
    if bedrock_invoke_provider == "anthropic":
        return AmazonAnthropicClaudeStreamDecoder(
            model=model,
            sync_stream=sync_stream,
            json_mode=json_mode,
            response_format_schema=response_format_schema,
        )
    if bedrock_invoke_provider == "deepseek_r1":
        return AmazonDeepSeekR1StreamDecoder(model=model, sync_stream=sync_stream)
    if bedrock_invoke_provider == "moonshot":
        return AmazonOpenAICompatibleStreamDecoder(model=model, sync_stream=sync_stream)
    if bedrock_invoke_provider is not None and invoke_takes_openai_chat_body(model):
        from litellm.llms.bedrock.chat.chat_completions.transformation import (
            BedrockRuntimeChatCompletionsStreamingHandler,
        )

        return AmazonOpenAICompatibleStreamDecoder(
            model=model,
            sync_stream=sync_stream,
            chunk_handler=BedrockRuntimeChatCompletionsStreamingHandler(
                streaming_response=None, sync_stream=sync_stream
            ),
        )
    if bedrock_invoke_provider == "mistral":
        return AmazonMistralStreamDecoder(model=model, sync_stream=sync_stream, json_mode=json_mode)
    return AWSEventStreamDecoder(
        model=model,
        json_mode=json_mode,
        original_tool_names=converse_original_tool_names(optional_params or {}, messages),
    )


def get_bedrock_event_stream_decoder(
    invoke_provider: litellm.BEDROCK_INVOKE_PROVIDERS_LITERAL | None, model: str, sync_stream: bool, json_mode: bool
) -> "AWSEventStreamDecoder":
    return _stream_decoder(invoke_provider, model=model, json_mode=json_mode, sync_stream=sync_stream)


_StreamChunk: Final = TypeVar("_StreamChunk")


def _with_served_service_tier(chunk: _StreamChunk, served_tier: str | None) -> _StreamChunk:
    if served_tier is None or not isinstance(chunk, ModelResponseStream):
        return chunk
    return chunk.model_copy(update={"service_tier": served_tier})


async def make_call(
    client: AsyncHTTPHandler | None,
    api_base: str,
    headers: dict,
    data: str,
    model: str,
    messages: list,
    logging_obj: Logging,
    fake_stream: bool = False,
    json_mode: bool | None = False,
    bedrock_invoke_provider: litellm.BEDROCK_INVOKE_PROVIDERS_LITERAL | None = None,
    stream_chunk_size: int | None = None,
    timeout: float | httpx.Timeout | None = None,
    optional_params: Mapping[str, object] | None = None,
) -> "tuple[MockResponseIterator | AsyncIterator[GChunk | ModelResponseStream | dict], httpx.Headers]":
    try:
        if client is None:
            client = get_async_httpx_client(
                llm_provider=litellm.LlmProviders.BEDROCK,
                params=(
                    {"ssl_verify": logging_obj.litellm_params.get("ssl_verify")}
                    if logging_obj and logging_obj.litellm_params and logging_obj.litellm_params.get("ssl_verify")
                    else None
                ),
            )  # Create a new client if none provided

        response: Final = await client.post(
            api_base,
            headers=headers,
            data=data,
            stream=not fake_stream,
            logging_obj=logging_obj,
            timeout=timeout,
        )

        if response.status_code != 200:
            raise BedrockError(
                status_code=response.status_code,
                message=error_response_text(response),
                headers=response.headers,
                response=response,
            )

        if fake_stream:
            model_response: Final[ModelResponse] = litellm.AmazonConverseConfig()._transform_response(
                model=model,
                response=response,
                model_response=litellm.ModelResponse(),
                stream=True,
                logging_obj=logging_obj,
                optional_params={},
                api_key="",
                data=data,
                messages=messages,
                encoding=litellm.encoding,
                original_tool_names=converse_original_tool_names(
                    optional_params or {}, _MESSAGES.validate_python(messages)
                ),
            )
            completion_stream: MockResponseIterator | AsyncIterator[GChunk | ModelResponseStream | dict] = (
                MockResponseIterator(model_response=model_response, json_mode=json_mode)
            )
        else:
            decoder: Final = _stream_decoder(
                bedrock_invoke_provider,
                model=model,
                json_mode=json_mode,
                sync_stream=False,
                response_format_schema=response_format_schema_from_request(data, json_mode),
                optional_params=optional_params,
                messages=_MESSAGES.validate_python(messages),
            )
            completion_stream = decoder.aiter_bytes(
                aiter_bytes_then_close(response, chunk_size=stream_chunk_size), response_headers=response.headers
            )

        # LOGGING
        logging_obj.post_call(
            input=messages,
            api_key="",
            original_response="first stream response received",
            additional_args={"complete_input_dict": data},
        )

        return completion_stream, response.headers
    except (BedrockError, ImportError):
        raise
    except httpx.HTTPStatusError as err:
        error_code: Final = err.response.status_code
        raise BedrockError(
            status_code=error_code,
            message=error_response_text(err.response),
            headers=err.response.headers,
            response=err.response,
        )
    except httpx.TimeoutException:
        raise BedrockError(status_code=408, message="Timeout error occurred.")
    except Exception as e:
        raise BedrockError(status_code=500, message=str(e))


def make_sync_call(
    client: HTTPHandler | None,
    api_base: str,
    headers: dict,
    data: str,
    signed_json_body: bytes | None,
    model: str,
    messages: list,
    logging_obj: Logging,
    fake_stream: bool = False,
    json_mode: bool | None = False,
    bedrock_invoke_provider: litellm.BEDROCK_INVOKE_PROVIDERS_LITERAL | None = None,
    stream_chunk_size: int | None = None,
    timeout: float | httpx.Timeout | None = None,
    optional_params: Mapping[str, object] | None = None,
) -> "tuple[MockResponseIterator | Iterator[GChunk | ModelResponseStream | dict], httpx.Headers]":
    try:
        if client is None:
            client = get_httpx_client(
                params=(
                    {"ssl_verify": logging_obj.litellm_params.get("ssl_verify")}
                    if logging_obj and logging_obj.litellm_params and logging_obj.litellm_params.get("ssl_verify")
                    else None
                )
            )

        response: Final = client.post(
            api_base,
            headers=headers,
            data=signed_json_body if signed_json_body is not None else data,
            stream=not fake_stream,
            logging_obj=logging_obj,
            timeout=timeout,
        )

        if response.status_code != 200:
            raise BedrockError(
                status_code=response.status_code,
                message=error_response_text(response),
                headers=response.headers,
                response=response,
            )

        if fake_stream:
            model_response: Final[ModelResponse] = litellm.AmazonConverseConfig()._transform_response(
                model=model,
                response=response,
                model_response=litellm.ModelResponse(),
                stream=True,
                logging_obj=logging_obj,
                optional_params={},
                api_key="",
                data=data,
                messages=messages,
                encoding=litellm.encoding,
                original_tool_names=converse_original_tool_names(
                    optional_params or {}, _MESSAGES.validate_python(messages)
                ),
            )
            completion_stream: MockResponseIterator | Iterator[GChunk | ModelResponseStream | dict] = (
                MockResponseIterator(model_response=model_response, json_mode=json_mode)
            )
        else:
            decoder: Final = _stream_decoder(
                bedrock_invoke_provider,
                model=model,
                json_mode=json_mode,
                sync_stream=True,
                response_format_schema=response_format_schema_from_request(data, json_mode),
                optional_params=optional_params,
                messages=_MESSAGES.validate_python(messages),
            )
            completion_stream = decoder.iter_bytes(
                response.iter_bytes(chunk_size=stream_chunk_size), response_headers=response.headers
            )

        # LOGGING
        logging_obj.post_call(
            input=messages,
            api_key="",
            original_response="first stream response received",
            additional_args={"complete_input_dict": data},
        )

        return completion_stream, response.headers
    except (BedrockError, ImportError):
        raise
    except httpx.HTTPStatusError as err:
        error_code: Final = err.response.status_code
        raise BedrockError(
            status_code=error_code,
            message=error_response_text(err.response),
            headers=err.response.headers,
            response=err.response,
        )
    except httpx.TimeoutException:
        raise BedrockError(status_code=408, message="Timeout error occurred.")
    except Exception as e:
        raise BedrockError(status_code=500, message=str(e))


class AWSEventStreamDecoder:
    def __init__(
        self,
        model: str,
        json_mode: bool | None = False,
        *,
        original_tool_names: Mapping[str, str] = _NO_TOOL_RENAMES,
    ) -> None:
        ensure_optional_import("botocore")
        from botocore.parsers import EventStreamJSONParser

        self.model = model
        self.parser = EventStreamJSONParser()
        self.content_blocks: list[ContentBlockDeltaEvent] = []
        self.tool_calls_index: int | None = None
        self.response_id: str | None = None
        self.json_mode = json_mode
        self._current_tool_name: str | None = None
        self._original_tool_names = original_tool_names
        self._thinking_ran = False
        self._thinking_block_index = -1
        self._thinking_content_block_index: int | None = None
        self._provider_reasoning_tokens: int | None = None

    def check_empty_tool_call_args(self) -> bool:
        """
        Check if the tool call block so far has been an empty string
        """
        args = ""
        # if text content block -> skip
        if len(self.content_blocks) == 0:
            return False

        if (
            "toolUse" not in self.content_blocks[0]
        ):  # be explicit - only do this if tool use block, as this is to prevent json decoding errors
            return False

        for block in self.content_blocks:
            if "toolUse" in block:
                args += block["toolUse"]["input"]

        if len(args) == 0:
            return True
        return False

    def extract_reasoning_content_str(
        self, reasoning_content_block: BedrockConverseReasoningContentBlockDelta
    ) -> str | None:
        if "text" in reasoning_content_block:
            return reasoning_content_block["text"]
        return None

    def _thinking_block_index_for(self, content_block_index: int) -> int:
        if self._thinking_content_block_index != content_block_index:
            self._thinking_content_block_index = content_block_index
            self._thinking_block_index += 1
        return self._thinking_block_index

    def translate_thinking_blocks(
        self, thinking_block: BedrockConverseReasoningContentBlockDelta, content_block_index: int = 0
    ) -> list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None:
        """
        Translate the thinking blocks to a string
        """

        thinking_blocks_list: Final[list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock]] = []
        _thinking_block: ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock | None = None
        index: Final = self._thinking_block_index_for(content_block_index)

        if "text" in thinking_block:
            _thinking_block = ChatCompletionThinkingBlock(type="thinking", index=index)
            _thinking_block["thinking"] = thinking_block["text"]
        elif "signature" in thinking_block:
            _thinking_block = ChatCompletionThinkingBlock(type="thinking", index=index)
            _thinking_block["signature"] = thinking_block["signature"]
            _thinking_block["thinking"] = ""  # consistent with anthropic response
        elif "redactedContent" in thinking_block:
            _thinking_block = ChatCompletionRedactedThinkingBlock(
                type="redacted_thinking",
                data=native_redacted_thinking_data(thinking_block["redactedContent"]),
                index=index,
            )
        if _thinking_block is not None:
            thinking_blocks_list.append(_thinking_block)
        return thinking_blocks_list

    def _initialize_converse_response_id(self, chunk_data: dict):
        """Initialize response_id from chunk data if not already set."""
        if self.response_id is None:
            if "messageStart" in chunk_data:
                conversation_id: Final = chunk_data["messageStart"].get("conversationId")
                if conversation_id:
                    self.response_id = f"chatcmpl-{conversation_id}"
            else:
                # Fallback to generating a UUID if the first chunk is not messageStart
                self.response_id = f"chatcmpl-{uuid.uuid4()}"

    def _handle_converse_start_event(
        self,
        start_obj: ContentBlockStartEvent,
        content_block_index: int = 0,
    ) -> tuple[
        ChatCompletionToolCallChunk | None,
        dict,
        list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None,
    ]:
        """Handle 'start' event in converse chunk parsing."""
        tool_use: ChatCompletionToolCallChunk | None = None
        provider_specific_fields: dict = {}
        thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None = None

        self.content_blocks = []  # reset
        if start_obj is not None:
            if "toolUse" in start_obj and start_obj["toolUse"] is not None:
                _response_tool_name: Final = start_obj["toolUse"]["name"]
                response_tool_name: Final = self._original_tool_names.get(_response_tool_name, _response_tool_name)
                self._current_tool_name = response_tool_name

                # When json_mode is True, suppress the internal json_tool_call
                # and convert its content to text in delta events instead
                if self.json_mode is True and response_tool_name == RESPONSE_FORMAT_TOOL_NAME:
                    return tool_use, provider_specific_fields, thinking_blocks

                self.tool_calls_index = 0 if self.tool_calls_index is None else self.tool_calls_index + 1
                tool_use = {
                    "id": start_obj["toolUse"]["toolUseId"],
                    "type": "function",
                    "function": {
                        "name": response_tool_name,
                        "arguments": "",
                    },
                    "index": self.tool_calls_index,
                }
            elif (
                "reasoningContent" in start_obj and start_obj["reasoningContent"] is not None
            ):  # redacted thinking can be in start object
                thinking_blocks = self.translate_thinking_blocks(start_obj["reasoningContent"], content_block_index)
                provider_specific_fields = {
                    "reasoningContent": start_obj["reasoningContent"],
                }
        return tool_use, provider_specific_fields, thinking_blocks

    def _handle_converse_delta_event(
        self,
        delta_obj: ContentBlockDeltaEvent,
        index: int,
    ) -> tuple[
        str,
        ChatCompletionToolCallChunk | None,
        dict,
        str | None,
        list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None,
    ]:
        """Handle 'delta' event in converse chunk parsing."""
        text = ""
        tool_use: ChatCompletionToolCallChunk | None = None
        provider_specific_fields: dict = {}
        reasoning_content: str | None = None
        thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None = None

        if "text" in delta_obj:
            text = delta_obj["text"]
        elif "toolUse" in delta_obj:
            self.content_blocks.append(delta_obj)
            # When json_mode is True and this is the internal json_tool_call,
            # convert tool input to text content instead of tool call arguments
            if self.json_mode is True and self._current_tool_name == RESPONSE_FORMAT_TOOL_NAME:
                text = delta_obj["toolUse"]["input"]
            else:
                tool_use = {
                    "id": None,
                    "type": "function",
                    "function": {
                        "name": None,
                        "arguments": delta_obj["toolUse"]["input"],
                    },
                    "index": (self.tool_calls_index if self.tool_calls_index is not None else index),
                }
        elif "reasoningContent" in delta_obj:
            provider_specific_fields = {
                "reasoningContent": delta_obj["reasoningContent"],
            }
            reasoning_content = self.extract_reasoning_content_str(delta_obj["reasoningContent"])
            thinking_blocks = self.translate_thinking_blocks(delta_obj["reasoningContent"], index)
            if thinking_blocks and len(thinking_blocks) > 0 and reasoning_content is None:
                reasoning_content = ""  # set to non-empty string to ensure consistency with Anthropic
        elif "citationsContent" in delta_obj:
            # Handle Nova grounding citations in streaming responses
            provider_specific_fields = {
                "citationsContent": delta_obj["citationsContent"],
            }
        return (
            text,
            tool_use,
            provider_specific_fields,
            reasoning_content,
            thinking_blocks,
        )

    def _handle_converse_stop_event(self, index: int) -> ChatCompletionToolCallChunk | None:
        """Handle stop/contentBlockIndex event in converse chunk parsing."""
        tool_use: ChatCompletionToolCallChunk | None = None

        # If the ending block was the internal json_tool_call, skip emitting
        # the empty-args tool chunk and reset tracking state
        if self.json_mode is True and self._current_tool_name == RESPONSE_FORMAT_TOOL_NAME:
            self._current_tool_name = None
            return tool_use

        self._current_tool_name = None
        is_empty: Final = self.check_empty_tool_call_args()
        if is_empty:
            tool_use = {
                "id": None,
                "type": "function",
                "function": {
                    "name": None,
                    "arguments": "{}",
                },
                "index": (self.tool_calls_index if self.tool_calls_index is not None else index),
            }
        return tool_use

    def converse_chunk_parser(self, chunk_data: dict) -> ModelResponseStream:
        try:
            # Capture the conversationId from the first messageStart event
            # and use it as the consistent ID for all subsequent chunks.
            self._initialize_converse_response_id(chunk_data)

            verbose_logger.debug("\n\nRaw Chunk: %s\n\n", chunk_data)
            text = ""
            tool_use: ChatCompletionToolCallChunk | None = None
            finish_reason = ""
            usage: Usage | None = None
            provider_specific_fields: dict = {}
            reasoning_content: str | None = None
            thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None = None

            content_block_index: Final = int(chunk_data.get("contentBlockIndex", 0))
            if "start" in chunk_data:
                start_obj: Final = ContentBlockStartEvent(**chunk_data["start"])
                (
                    tool_use,
                    provider_specific_fields,
                    thinking_blocks,
                ) = self._handle_converse_start_event(start_obj, content_block_index)
            elif "delta" in chunk_data:
                delta_obj: Final = ContentBlockDeltaEvent(**chunk_data["delta"])
                (
                    text,
                    tool_use,
                    provider_specific_fields,
                    reasoning_content,
                    thinking_blocks,
                ) = self._handle_converse_delta_event(delta_obj, content_block_index)
            elif "contentBlockIndex" in chunk_data:  # stop block, no 'start' or 'delta' object
                tool_use = self._handle_converse_stop_event(content_block_index)
            elif "stopReason" in chunk_data:
                finish_reason = map_finish_reason(chunk_data.get("stopReason", "stop"))
                self._provider_reasoning_tokens = AmazonConverseConfig.thinking_tokens_from_additional_fields(
                    chunk_data.get("additionalModelResponseFields")
                )
            elif "usage" in chunk_data:
                usage = converse_config.transform_usage(
                    chunk_data.get("usage", {}),
                    thinking_ran=self._thinking_ran,
                    provider_reasoning_tokens=self._provider_reasoning_tokens,
                )
            if thinking_blocks:
                self._thinking_ran = True

            trace: Final = chunk_data.get("trace")
            carries_message_content: Final = bool(trace) or any(
                key in chunk_data for key in ("start", "delta", "contentBlockIndex", "stopReason")
            )

            model_response_provider_specific_fields: Final = {"trace": trace} if trace else {}
            response: Final = ModelResponseStream(
                choices=[
                    StreamingChoices(
                        finish_reason=finish_reason,
                        index=0,  # Always 0 - Bedrock never returns multiple choices
                        delta=Delta(
                            content=text if carries_message_content else None,
                            role="assistant" if carries_message_content else None,
                            tool_calls=[tool_use] if tool_use else None,
                            provider_specific_fields=(provider_specific_fields if provider_specific_fields else None),
                            thinking_blocks=thinking_blocks,
                            reasoning_content=reasoning_content,
                        ),
                    )
                ],
                id=self.response_id,
                model=self.model,
                usage=usage,
                provider_specific_fields=model_response_provider_specific_fields,
            )

            match chunk_data:
                case {"serviceTier": {"type": str() as served_tier}} if served_tier:
                    return response.model_copy(update={"service_tier": served_tier})
                case _:
                    return response
        except Exception as e:
            raise Exception(f"Received streaming error - {e}")

    def _chunk_parser(self, chunk_data: dict) -> GChunk | ModelResponseStream | dict:
        text = ""
        is_finished = False
        finish_reason = ""
        if "outputText" in chunk_data:
            text = chunk_data["outputText"]
        # ai21 mapping
        elif "ai21" in self.model:  # fake ai21 streaming
            text = chunk_data["completions"][0]["data"]["text"]
            is_finished = True
            finish_reason = "stop"
        ######## /bedrock/converse mappings ###############
        elif (
            "contentBlockIndex" in chunk_data
            or "stopReason" in chunk_data
            or "metrics" in chunk_data
            or "trace" in chunk_data
        ):
            return self.converse_chunk_parser(chunk_data=chunk_data)
        ######### /bedrock/invoke nova mappings ###############
        elif nova_event_type := next((key for key in NOVA_INVOKE_STREAM_EVENT_TYPES if key in chunk_data), None):
            return self.converse_chunk_parser(
                chunk_data=NOVA_INVOKE_STREAM_EVENT_PAYLOAD.validate_python(chunk_data[nova_event_type])
            )
        ######## bedrock.mistral mappings ###############
        elif "outputs" in chunk_data:
            if len(chunk_data["outputs"]) == 1 and chunk_data["outputs"][0].get("text", None) is not None:
                text = chunk_data["outputs"][0]["text"]
            stop_reason: Final = chunk_data.get("stop_reason", None)
            if stop_reason is not None:
                is_finished = True
                finish_reason = stop_reason
        ######## bedrock.cohere mappings ###############
        # meta mapping
        elif "generation" in chunk_data:
            text = chunk_data["generation"]  # bedrock.meta
        # cohere mapping
        elif "text" in chunk_data:
            text = chunk_data["text"]  # bedrock.cohere
        # cohere mapping for finish reason
        elif "finish_reason" in chunk_data:
            finish_reason = chunk_data["finish_reason"]
            is_finished = True
        elif chunk_data.get("completionReason", None):
            is_finished = True
            finish_reason = chunk_data["completionReason"]
        return GChunk(
            text=text,
            is_finished=is_finished,
            finish_reason=finish_reason,
            usage=None,
            index=0,
            tool_use=None,
        )

    def chunk_parser(
        self,
        chunk_data: dict[str, object],  # mutable-ok: mirrors override contract
    ) -> GChunk | ModelResponseStream | dict[str, object]:  # mutable-ok: mirrors override contract
        return self._chunk_parser(chunk_data)

    def iter_bytes(
        self, iterator: Iterator[bytes], *, response_headers: Mapping[str, str] | None = None
    ) -> Iterator[GChunk | ModelResponseStream | dict[str, object]]:
        """Given an iterator that yields lines, iterate over it & yield every event encountered"""
        tally: Final = EventStreamTally("Bedrock", get_bedrock_stream_event_statuses())
        request_id_headers: Final = provider_request_id_headers(response_headers)
        served_tier: Final = served_service_tier(response_headers)
        for event in tally.decode(iterator):
            message = self._decode_event(event, tally, request_id_headers)
            if message:
                # sse_event = ServerSentEvent(data=message, event="completion")
                _data = json.loads(message)
                yield _with_served_service_tier(self.chunk_parser(chunk_data=_data), served_tier)
        undecoded: Final = tally.undecoded_stream(response_headers)
        if undecoded is not None:
            raise BedrockError(status_code=undecoded.status_code, message=undecoded.message, headers=undecoded.headers)

    async def aiter_bytes(
        self, iterator: AsyncIterator[bytes], *, response_headers: Mapping[str, str] | None = None
    ) -> AsyncIterator[GChunk | ModelResponseStream | dict]:
        """Given an async iterator that yields lines, iterate over it & yield every event encountered"""
        tally: Final = EventStreamTally("Bedrock", get_bedrock_stream_event_statuses())
        request_id_headers: Final = provider_request_id_headers(response_headers)
        served_tier: Final = served_service_tier(response_headers)
        try:
            async for event in tally.adecode(iterator):
                message = self._decode_event(event, tally, request_id_headers)
                if message:
                    _data = json.loads(message)
                    yield _with_served_service_tier(self.chunk_parser(chunk_data=_data), served_tier)
        finally:
            await aclose_if_supported(iterator)
        undecoded: Final = tally.undecoded_stream(response_headers)
        if undecoded is not None:
            raise BedrockError(status_code=undecoded.status_code, message=undecoded.message, headers=undecoded.headers)

    def _response_stream_shape(self) -> "Shape":
        response_stream_shape: Final = get_bedrock_response_stream_shape()
        if response_stream_shape is None:
            raise BedrockError(
                status_code=500,
                message=(
                    "Bedrock event-stream shape could not be loaded from botocore. "
                    "Ensure botocore is correctly installed."
                ),
            )
        return response_stream_shape

    def _decode_event(
        self, event: "EventStreamMessage", tally: EventStreamTally, request_id_headers: httpx.Headers | None
    ) -> str | None:
        response_stream_shape: Final = self._response_stream_shape()
        response_dict: Final = bedrock_event_stream_response(event)
        tally.add_event(event, response_dict["headers"])
        return self._parse_message_from_response(response_dict, response_stream_shape, request_id_headers)

    def _parse_message_from_event(self, event: "EventStreamMessage") -> str | None:
        response_stream_shape: Final = self._response_stream_shape()
        return self._parse_message_from_response(bedrock_event_stream_response(event), response_stream_shape)

    def _parse_message_from_response(
        self,
        response_dict: BedrockEventStreamResponseDict,
        response_stream_shape: "Shape",
        request_id_headers: httpx.Headers | None = None,
    ) -> str | None:
        parsed_response: Final = self.parser.parse(response_dict, response_stream_shape)

        if response_dict["status_code"] != 200:
            raise build_bedrock_stream_error(response_dict, response_stream_shape, headers=request_id_headers)
        event_type: Final = bedrock_event_stream_header(response_dict["headers"], ":event-type")
        event_error_status: Final = bedrock_stream_event_error_status(event_type)
        if event_type is not None and event_error_status is not None:
            raise build_bedrock_stream_event_error(
                event_type, event_error_status, response_dict["body"], headers=request_id_headers
            )
        if "chunk" in parsed_response:
            chunk = parsed_response.get("chunk")
            if not chunk:
                return None
            return chunk.get("bytes").decode()
        else:
            chunk = response_dict.get("body")
            if not chunk:
                return None

            return chunk.decode()


class AmazonAnthropicClaudeStreamDecoder(AWSEventStreamDecoder):
    def __init__(
        self,
        model: str,
        sync_stream: bool,
        json_mode: bool | None = None,
        response_format_schema: ResponseFormatSchema | None = None,
    ) -> None:
        """
        Child class of AWSEventStreamDecoder that handles the streaming response from the Anthropic family of models

        The only difference between AWSEventStreamDecoder and AmazonAnthropicClaudeStreamDecoder is the `chunk_parser` method
        """
        super().__init__(model=model)
        self.anthropic_model_response_iterator = AnthropicModelResponseIterator(
            streaming_response=None,
            sync_stream=sync_stream,
            json_mode=json_mode,
            response_format_schema=response_format_schema,
        )

    def _chunk_parser(self, chunk_data: dict[str, object]) -> ModelResponseStream:
        parsed: Final = self.anthropic_model_response_iterator.chunk_parser(chunk=chunk_data)
        trace: Final = object_mapping(chunk_data.get(BEDROCK_INVOKE_TRACE_FIELD))
        if trace is None:
            return parsed
        return parsed.model_copy(
            update={
                "provider_specific_fields": {
                    **(parsed.provider_specific_fields or {}),
                    BEDROCK_INVOKE_TRACE_FIELD: trace,
                }
            }
        )


class AmazonDeepSeekR1StreamDecoder(AWSEventStreamDecoder):
    def __init__(
        self,
        model: str,
        sync_stream: bool,
    ) -> None:
        super().__init__(model=model)
        from litellm.llms.bedrock.chat.invoke_transformations.amazon_deepseek_transformation import (
            AmazonDeepseekR1ResponseIterator,
        )

        self.deepseek_model_response_iterator = AmazonDeepseekR1ResponseIterator(
            streaming_response=None,
            sync_stream=sync_stream,
        )

    def _chunk_parser(self, chunk_data: dict) -> GChunk | ModelResponseStream | dict:
        return self.deepseek_model_response_iterator.chunk_parser(chunk=chunk_data)


class AmazonOpenAICompatibleStreamDecoder(AWSEventStreamDecoder):
    def __init__(
        self,
        model: str,
        sync_stream: bool,
        chunk_handler: "OpenAIChatCompletionStreamingHandler | None" = None,
    ) -> None:
        super().__init__(model=model)
        from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler

        self.openai_model_response_iterator = chunk_handler or OpenAIChatCompletionStreamingHandler(
            streaming_response=None,
            sync_stream=sync_stream,
        )

    def _chunk_parser(self, chunk_data: dict[str, object]) -> ModelResponseStream:
        return self.openai_model_response_iterator.chunk_parser(chunk=chunk_data)


class MockResponseIterator:  # for returning ai21 streaming responses
    def __init__(self, model_response, json_mode: bool | None = False):
        self.model_response = model_response
        self.json_mode = json_mode
        self.is_done = False

    # Sync iterator
    def __iter__(self):
        return self

    def _handle_json_mode_chunk(
        self, text: str, tool_calls: list[ChatCompletionToolCallChunk] | None
    ) -> tuple[str, ChatCompletionToolCallChunk | None]:
        """
        If JSON mode is enabled, convert the tool call to a message.

        Bedrock returns the JSON schema as part of the tool call
        OpenAI returns the JSON schema as part of the content, this handles placing it in the content

        Args:
            text: str
            tool_use: Optional[ChatCompletionToolCallChunk]
        Returns:
            Tuple[str, Optional[ChatCompletionToolCallChunk]]

            text: The text to use in the content
            tool_use: The ChatCompletionToolCallChunk to use in the chunk response
        """
        tool_use: ChatCompletionToolCallChunk | None = None
        if self.json_mode is True and tool_calls is not None:
            message: Final = litellm.AnthropicConfig().convert_tool_response_to_message(tool_calls=tool_calls)
            if message is not None:
                text = message.content or ""
                tool_use = None
        elif tool_calls is not None and len(tool_calls) > 0:
            tool_use = tool_calls[0]
        return text, tool_use

    def _chunk_parser(self, chunk_data: ModelResponse) -> GChunk:
        try:
            chunk_usage: Final[Usage] = getattr(chunk_data, "usage")
            text = chunk_data.choices[0].message.content or ""
            tool_use = None
            _model_response_tool_call: Final = cast(
                list[ChatCompletionMessageToolCall] | None,
                cast(Choices, chunk_data.choices[0]).message.tool_calls,
            )
            if self.json_mode is True:
                text, tool_use = self._handle_json_mode_chunk(
                    text=text,
                    tool_calls=chunk_data.choices[0].message.tool_calls,
                )
            elif _model_response_tool_call is not None:
                tool_use = ChatCompletionToolCallChunk(
                    id=_model_response_tool_call[0].id,
                    type="function",
                    function=ChatCompletionToolCallFunctionChunk(
                        name=_model_response_tool_call[0].function.name,
                        arguments=_model_response_tool_call[0].function.arguments,
                    ),
                    index=0,
                )
            processed_chunk: Final = GChunk(
                text=text,
                tool_use=tool_use,
                is_finished=True,
                finish_reason=map_finish_reason(finish_reason=chunk_data.choices[0].finish_reason or ""),
                usage=ChatCompletionUsageBlock(
                    prompt_tokens=chunk_usage.prompt_tokens,
                    completion_tokens=chunk_usage.completion_tokens,
                    total_tokens=chunk_usage.total_tokens,
                ),
                index=0,
            )
            return processed_chunk
        except Exception as e:
            raise ValueError(f"Failed to decode chunk: {chunk_data}. Error: {e}")

    def __next__(self):
        if self.is_done:
            raise StopIteration
        self.is_done = True
        return self._chunk_parser(self.model_response)

    # Async iterator
    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.is_done:
            raise StopAsyncIteration
        self.is_done = True
        return self._chunk_parser(self.model_response)


class AmazonMistralStreamDecoder(AWSEventStreamDecoder):
    def __init__(self, model: str, sync_stream: bool, json_mode: bool | None = False) -> None:
        super().__init__(model=model, json_mode=json_mode)
        from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler

        self._openai_chunks: Final = OpenAIChatCompletionStreamingHandler(
            streaming_response=None, sync_stream=sync_stream
        )

    def _chunk_parser(
        self,
        chunk_data: dict[str, object],  # mutable-ok: mirrors override contract
    ) -> GChunk | ModelResponseStream | dict[str, object]:  # mutable-ok: mirrors override contract
        match _MISTRAL_INVOKE_EVENT.validate_python(chunk_data):
            case _MistralInvokeChatEvent() as event:
                return _mistral_invoke_chat_chunk(event)
            case _OpenAIDeltaEvent():
                return self._openai_chunks.chunk_parser(chunk=_with_invocation_metrics_usage(chunk_data))
            case _:
                return super()._chunk_parser(chunk_data)
