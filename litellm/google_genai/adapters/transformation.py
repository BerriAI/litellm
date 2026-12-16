import json
import re
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from itertools import chain
from types import MappingProxyType
from typing import Annotated, Final, TypeAlias, TypeVar, cast

from pydantic import (
    AllowInfNan,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    JsonValue,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
    ValidationError,
)
from typing_extensions import NotRequired, ReadOnly, Required, TypedDict

from litellm import verbose_logger
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none, iter_items
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.get_supported_openai_params import get_supported_openai_params
from litellm.litellm_core_utils.json_validation_rule import normalize_json_schema_types, normalize_tool_schema
from litellm.litellm_core_utils.prompt_templates.common_utils import filter_value_from_dict
from litellm.litellm_core_utils.prompt_templates.factory import THOUGHT_SIGNATURE_SEPARATOR
from litellm.llms.custom_httpx.stream_close import aclose_if_supported, close_if_supported
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantMessage,
    ChatCompletionAssistantToolCall,
    ChatCompletionFileObject,
    ChatCompletionFileObjectFile,
    ChatCompletionImageObject,
    ChatCompletionSystemMessage,
    ChatCompletionTextObject,
    ChatCompletionToolCallFunctionChunk,
    ChatCompletionToolChoiceValues,
    ChatCompletionToolMessage,
    ChatCompletionToolParam,
    ChatCompletionUserMessage,
)
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import (
    AdapterCompletionStreamWrapper,
    ChatCompletionDeltaCustomToolCall,
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    Choices,
    Delta,
    Function,
    Message,
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
)

_JsonDict: TypeAlias = dict[str, object]


class _GenAICompletionRequest(TypedDict, extra_items=object):
    model: ReadOnly[str]
    messages: ReadOnly[list[AllMessageValues]]


class _ToolCallAccumulator(TypedDict):
    name: ReadOnly[str]
    arguments: ReadOnly[str]
    thought_signature: NotRequired[ReadOnly[str]]


class _GenAIFunctionCall(TypedDict):
    name: ReadOnly[str]
    args: ReadOnly[Mapping[str, object]]


class _GenAIPart(TypedDict, total=False):
    text: ReadOnly[str]
    functionCall: ReadOnly[_GenAIFunctionCall]
    thoughtSignature: ReadOnly[str]


class _GenAIFunctionResponse(TypedDict, total=False):
    name: ReadOnly[str]
    response: ReadOnly[object]
    parts: ReadOnly[object]


class _GenAIRequestFunctionCall(TypedDict, total=False):
    name: ReadOnly[str]
    args: ReadOnly[object]
    thoughtSignature: ReadOnly[str]
    thought_signature: ReadOnly[str]


class _GenAIInlineData(TypedDict, total=False):
    data: Required[ReadOnly[str]]
    mime_type: ReadOnly[str]
    mimeType: ReadOnly[str]


class _GenAIFileData(TypedDict, total=False):
    file_uri: ReadOnly[str]
    fileUri: ReadOnly[str]
    mime_type: ReadOnly[str]
    mimeType: ReadOnly[str]


class _GenAIFunctionDeclaration(TypedDict, total=False):
    name: ReadOnly[str]
    description: ReadOnly[str]
    parameters: ReadOnly[object]
    parametersJsonSchema: ReadOnly[object]


class _GenAITool(TypedDict, total=False):
    functionDeclarations: ReadOnly[Sequence[_GenAIFunctionDeclaration]]


class _GenAIFunctionCallingConfig(TypedDict, total=False):
    mode: ReadOnly[str]


class _GenAIToolConfig(TypedDict, total=False):
    functionCallingConfig: ReadOnly[_GenAIFunctionCallingConfig]


class _GenAISystemInstruction(TypedDict, total=False):
    parts: ReadOnly[Sequence[Mapping[str, str]]]


_EMPTY_STR_MAPPING: Final[Mapping[str, str]] = MappingProxyType({})
_RESPONSE_MIME_TYPE_KEYS: Final = ("responseMimeType", "response_mime_type")
_RESPONSE_SCHEMA_KEYS: Final = ("responseJsonSchema", "response_json_schema", "responseSchema", "response_schema")
_TOOL_PARAMETERS_KEYS: Final = ("parametersJsonSchema", "parameters")
_JSON_MIME_TYPE: Final = "application/json"
_TEXT_MIME_TYPE: Final = "text/plain"
_RESPONSE_FORMAT_CONFIG_KEYS: Final = frozenset({*_RESPONSE_MIME_TYPE_KEYS, *_RESPONSE_SCHEMA_KEYS})
_GEMINI_ONLY_SCHEMA_KEYS: Final = frozenset({"propertyOrdering", "property_ordering"})
_COMPLETION_PARAM_CONFIG_KEYS: Final = (
    ("temperature", ("temperature",)),
    ("max_tokens", ("maxOutputTokens", "max_output_tokens")),
    ("top_p", ("topP", "top_p")),
    ("stop", ("stopSequences", "stop_sequences")),
)
_ADAPTER_SCALAR_CONFIG_KEYS: Final = frozenset(chain.from_iterable(keys for _, keys in _COMPLETION_PARAM_CONFIG_KEYS))
_COMPLETION_PARAM_CONFIG_KEY_NAMES: Final = MappingProxyType(
    {param: "/".join(keys) for param, keys in _COMPLETION_PARAM_CONFIG_KEYS}
)
_ADAPTER_DEFAULT_GENERATION_CONFIG: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"responseModalities": ["TEXT"], "response_modalities": ["TEXT"], "candidateCount": 1, "candidate_count": 1}
)
_CONFIG_FIELDS: Final = TypeAdapter(Mapping[str, object])
_JSON_OBJECT_SCHEMA: Final = TypeAdapter(dict[str, JsonValue])
_Validated = TypeVar("_Validated")
_GENAI_CONTENT_PARTS: Final = TypeAdapter(Sequence[object])
_GENAI_INLINE_DATA: Final = TypeAdapter(_GenAIInlineData)
_GENAI_FILE_DATA: Final = TypeAdapter(_GenAIFileData)
_GENAI_FUNCTION_RESPONSE: Final = TypeAdapter(_GenAIFunctionResponse)
_GENAI_FUNCTION_CALL: Final = TypeAdapter(_GenAIRequestFunctionCall)
_GenAIMessagePart: TypeAlias = ChatCompletionTextObject | ChatCompletionImageObject | ChatCompletionFileObject


def adapter_untranslated_generation_config(config: Mapping[str, object]) -> tuple[str, ...]:
    keeps_response_format: Final = _asks_for_plain_text(config) or _translate_response_format(config) is not None
    return tuple(sorted(key for key, value in config.items() if not _adapter_honors(key, value, keeps_response_format)))


def _adapter_honors(key: str, value: object, keeps_response_format: bool) -> bool:
    if key in _RESPONSE_FORMAT_CONFIG_KEYS:
        return keeps_response_format
    return key in _ADAPTER_SCALAR_CONFIG_KEYS or (
        key in _ADAPTER_DEFAULT_GENERATION_CONFIG and _ADAPTER_DEFAULT_GENERATION_CONFIG[key] == value
    )


def _first_present(config: Mapping[str, object], keys: Sequence[str]) -> object | None:
    return next((config[key] for key in keys if config.get(key) is not None), None)


GOOGLE_GENAI_CONFIG_FIELDS: Final = ("config", "generationConfig", "generation_config")


def google_genai_config_field(data: object) -> str | None:
    fields: Final = as_str_mapping(data)
    if fields is None:
        return None
    return next((field for field in GOOGLE_GENAI_CONFIG_FIELDS if fields.get(field)), None)


def google_genai_request_config(data: object) -> object:
    fields: Final = as_str_mapping(data)
    config_field: Final = google_genai_config_field(fields)
    if fields is None or config_field is None:
        return None
    return fields[config_field]


def generate_content_body_to_completion(body: Mapping[str, object], model: str) -> _GenAICompletionRequest | None:
    contents: Final = body.get("contents")
    if not isinstance(contents, (dict, list)):
        return None
    config: Final = google_genai_request_config(body)
    return GoogleGenAIAdapter().translate_generate_content_to_completion(
        model=model,
        contents=contents,
        config=config if isinstance(config, dict) else None,
        systemInstruction=body.get("systemInstruction"),
        system_instruction=body.get("system_instruction"),
        tools=body.get("tools"),
        toolConfig=body.get("toolConfig"),
        tool_config=body.get("tool_config"),
    )


_INTEGER_STRING: Final = re.compile(r"[+-]?\d+")
_NUMBER_STRING: Final = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _google_int(value: object) -> object:
    if isinstance(value, str) and _INTEGER_STRING.fullmatch(value):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _google_float(value: object) -> object:
    if isinstance(value, str) and _NUMBER_STRING.fullmatch(value):
        return float(value)
    return value


_GoogleInt: TypeAlias = Annotated[StrictInt, BeforeValidator(_google_int)]
_GoogleFloat: TypeAlias = Annotated[StrictFloat, AllowInfNan(False), BeforeValidator(_google_float)]


class _CompletionConfigParams(BaseModel):
    model_config = ConfigDict(frozen=True)

    temperature: _GoogleFloat | None = None
    max_tokens: _GoogleInt | None = None
    top_p: _GoogleFloat | None = None
    stop: StrictStr | Sequence[StrictStr] | None = None


def _completion_params(config: Mapping[str, object], model: str, llm_provider: str | None) -> Mapping[str, JsonValue]:
    sent: Final = MappingProxyType(
        {
            param: value
            for param, keys in _COMPLETION_PARAM_CONFIG_KEYS
            if (value := _first_present(config, keys)) is not None
        }
    )
    try:
        return MappingProxyType(_CompletionConfigParams.model_validate(sent).model_dump(exclude_none=True))
    except ValidationError as error:
        issue: Final = error.errors()[0]
        raise BadRequestError(
            message=f"generationConfig {_COMPLETION_PARAM_CONFIG_KEY_NAMES[str(issue['loc'][0])]}: {issue['msg']}",
            model=model,
            llm_provider=llm_provider,
        ) from error


def _asks_for_plain_text(config: Mapping[str, object]) -> bool:
    return _first_present(config, _RESPONSE_SCHEMA_KEYS) is None and _first_present(
        config, _RESPONSE_MIME_TYPE_KEYS
    ) in (None, _TEXT_MIME_TYPE)


def _validated(adapter: TypeAdapter[_Validated], value: object) -> _Validated | None:
    try:
        return adapter.validate_python(value)
    except ValidationError:
        return None


def _translate_response_format(config: object) -> Mapping[str, object] | None:
    fields: Final = _validated(_CONFIG_FIELDS, config)
    if fields is None or _first_present(fields, _RESPONSE_MIME_TYPE_KEYS) not in (None, _JSON_MIME_TYPE):
        return None
    schema: Final = _validated(
        _JSON_OBJECT_SCHEMA, normalize_json_schema_types(_first_present(fields, _RESPONSE_SCHEMA_KEYS))
    )
    if schema is None or schema.get("type") != "object":
        return None
    for key in _GEMINI_ONLY_SCHEMA_KEYS:
        filter_value_from_dict(schema, key)
    return {"type": "json_schema", "json_schema": {"name": "response", "schema": schema}}


def _deployment_supports_response_format(model: str, custom_llm_provider: str | None) -> bool:
    try:
        provider_model, provider, _, _ = get_llm_provider(model=model, custom_llm_provider=custom_llm_provider)
    except BadRequestError:
        return True
    supported_params: Final = get_supported_openai_params(model=provider_model, custom_llm_provider=provider)
    return supported_params is None or "response_format" in supported_params


def genai_media_part(part: Mapping[str, object]) -> ChatCompletionImageObject | ChatCompletionFileObject | None:
    inline: Final = _validated(_GENAI_INLINE_DATA, part.get("inline_data")) or _validated(
        _GENAI_INLINE_DATA, part.get("inlineData")
    )
    file: Final = _validated(_GENAI_FILE_DATA, part.get("file_data")) or _validated(
        _GENAI_FILE_DATA, part.get("fileData")
    )
    media: Final = inline if inline is not None else file
    if media is None:
        return None
    mime: Final = media.get("mime_type") or media.get("mimeType") or ("image/jpeg" if inline is not None else None)
    file_uri: Final = (file.get("file_uri") or file.get("fileUri") or "") if file is not None else ""
    source: Final = f"data:{mime};base64,{inline['data']}" if inline is not None else file_uri
    if not source:
        return None
    if mime is not None and mime.lower().startswith("image/"):
        return ChatCompletionImageObject(type="image_url", image_url={"url": source, "format": mime})
    file_payload: Final[ChatCompletionFileObjectFile] = (
        ChatCompletionFileObjectFile(file_data=source, format=mime)
        if inline is not None and mime is not None
        else ChatCompletionFileObjectFile(file_id=source, format=mime)
        if mime is not None
        else ChatCompletionFileObjectFile(file_id=source)
    )
    return ChatCompletionFileObject(type="file", file=file_payload)


def _genai_message_part(part: object) -> _GenAIMessagePart | None:
    if isinstance(part, str):
        return ChatCompletionTextObject(type="text", text=part)
    fields: Final = _validated(_CONFIG_FIELDS, part)
    if fields is None:
        return None
    text: Final = fields.get("text")
    return ChatCompletionTextObject(type="text", text=text) if isinstance(text, str) else genai_media_part(fields)


def _genai_content_parts(value: object) -> Sequence[object]:
    single_part: Final = _validated(_CONFIG_FIELDS, value)
    return (single_part,) if single_part is not None else _validated(_GENAI_CONTENT_PARTS, value) or ()


def _genai_message_parts(parts: object) -> tuple[_GenAIMessagePart, ...]:
    items: Final = _validated(_GENAI_CONTENT_PARTS, parts) or ()
    return tuple(converted for part in items if (converted := _genai_message_part(part)) is not None)


def _genai_tool_response(part: object) -> ChatCompletionToolMessage | None:
    fields: Final = _validated(_CONFIG_FIELDS, part)
    if fields is None:
        return None
    response: Final = _validated(_GENAI_FUNCTION_RESPONSE, fields.get("functionResponse")) or _validated(
        _GENAI_FUNCTION_RESPONSE, fields.get("function_response")
    )
    if response is None:
        return None
    result: Final = json.dumps(response.get("response", {}))
    media_fields: Final = (
        part_fields
        for part in (_validated(_GENAI_CONTENT_PARTS, response.get("parts", ())) or ())
        if (part_fields := _validated(_CONFIG_FIELDS, part)) is not None
    )
    media: Final = tuple(converted for fields in media_fields if (converted := genai_media_part(fields)) is not None)
    return ChatCompletionToolMessage(
        role="tool",
        tool_call_id=f"call_{response.get('name', 'unknown')}",
        content=[ChatCompletionTextObject(type="text", text=result), *media] if media else result,
    )


_THINKING_CONFIG_KEYS: Final = ("thinkingConfig", "thinking_config")
_THINKING_LEVEL_TO_REASONING_EFFORT: Final[Mapping[str, str]] = MappingProxyType(
    {
        "MINIMAL": "low",
        "LOW": "low",
        "MEDIUM": "medium",
        "HIGH": "high",
    }
)
_THOUGHT_SIGNATURE_ID_SEPARATORS: Final = (THOUGHT_SIGNATURE_SEPARATOR, "__sig_")


def _extract_thought_signature_from_provider_fields(container: object) -> str | None:
    fields: Final = as_str_mapping(attribute_or_none(container, "provider_specific_fields"))
    if fields is None:
        return None
    for key in ("thought_signature", "thoughtSignature"):
        sig = fields.get(key)
        if isinstance(sig, str) and sig:
            return sig
    return None


def _extract_tool_call_thought_signature(tool_call: object) -> str | None:
    sig: Final = _extract_thought_signature_from_provider_fields(tool_call)
    if sig:
        return sig
    function_obj: Final = attribute_or_none(tool_call, "function")
    if function_obj is not None:
        func_sig: Final = _extract_thought_signature_from_provider_fields(function_obj)
        if func_sig:
            return func_sig
    tool_call_id: Final = attribute_or_none(tool_call, "id")
    if isinstance(tool_call_id, str):
        for sep in _THOUGHT_SIGNATURE_ID_SEPARATORS:
            if sep in tool_call_id:
                extracted = tool_call_id.split(sep, 1)[1]
                if extracted:
                    return extracted
    return None


def _translate_thinking_config(config: Mapping[str, object]) -> str | None:
    thinking_cfg: Final = _validated(_CONFIG_FIELDS, _first_present(config, _THINKING_CONFIG_KEYS))
    if thinking_cfg is None:
        return None
    level: Final = _first_present(thinking_cfg, ("thinkingLevel", "thinking_level"))
    if isinstance(level, str) and level:
        return _THINKING_LEVEL_TO_REASONING_EFFORT.get(level.upper())
    budget: Final = _first_present(thinking_cfg, ("thinkingBudget", "thinking_budget"))
    coerced_budget: Final = _google_int(budget)
    if isinstance(coerced_budget, int) and not isinstance(coerced_budget, bool) and coerced_budget > 0:
        return "low" if coerced_budget < 8000 else ("medium" if coerced_budget <= 24000 else "high")
    return None


def _genai_tool_call(part: object) -> ChatCompletionAssistantToolCall | None:
    fields: Final = _validated(_CONFIG_FIELDS, part)
    if fields is None:
        return None
    call: Final = _validated(_GENAI_FUNCTION_CALL, fields.get("functionCall")) or _validated(
        _GENAI_FUNCTION_CALL, fields.get("function_call")
    )
    if call is None:
        return None
    thought_sig: Final = _first_present(fields, ("thoughtSignature", "thought_signature")) or _first_present(
        call, ("thoughtSignature", "thought_signature")
    )
    function_chunk: ChatCompletionToolCallFunctionChunk = ChatCompletionToolCallFunctionChunk(
        name=call.get("name", ""), arguments=json.dumps(call.get("args", {}))
    )
    if isinstance(thought_sig, str) and thought_sig:
        function_chunk["provider_specific_fields"] = {"thought_signature": thought_sig}
    return ChatCompletionAssistantToolCall(
        id=f"call_{call.get('name', 'unknown')}",
        type="function",
        function=function_chunk,
    )


def _genai_content_messages(content: object) -> tuple[AllMessageValues, ...]:
    fields: Final = _validated(_CONFIG_FIELDS, content)
    if fields is None:
        return ()
    parts: Final = _genai_content_parts(fields.get("parts", ()))
    converted: Final = _genai_message_parts(parts)
    role: Final = fields.get("role", "user")
    if role == "user":
        user_message: Final = (
            (
                ChatCompletionUserMessage(
                    role="user",
                    content=converted[0]["text"]
                    if len(converted) == 1 and converted[0]["type"] == "text"
                    else list(converted),
                ),
            )
            if converted
            else ()
        )
        responses: Final = tuple(response for part in parts if (response := _genai_tool_response(part)) is not None)
        return (*user_message, *responses)
    if role != "model":
        return ()
    text: Final = "".join(part["text"] for part in converted if part["type"] == "text")
    calls: Final = [call for part in parts if (call := _genai_tool_call(part)) is not None]
    assistant_content: Final = list(converted) if any(part["type"] != "text" for part in converted) else text or None
    return (
        ChatCompletionAssistantMessage(role="assistant", content=assistant_content, tool_calls=calls)
        if calls
        else ChatCompletionAssistantMessage(role="assistant", content=assistant_content),
    )


def _is_single_content(contents: object) -> bool:
    return isinstance(contents, dict)


class GoogleGenAIStreamWrapper(AdapterCompletionStreamWrapper):
    """
    Wrapper for streaming Google GenAI generate_content responses.
    Transforms OpenAI streaming chunks to Google GenAI format.
    """

    sent_first_chunk: bool = False
    _parse_accumulated_args: Callable[[str], Mapping[str, object]] = staticmethod(json.loads)

    def __init__(self, completion_stream: object):
        self.sent_first_chunk = False
        self.accumulated_tool_calls = dict[int, _ToolCallAccumulator]()
        self._returned_response = False
        self.finish_chunk_awaiting_usage: Mapping[str, object] | None = None
        super().__init__(completion_stream)

    def hold_finish_chunk_for_usage(self, finish_chunk: Mapping[str, object]) -> None:
        self.finish_chunk_awaiting_usage = finish_chunk

    def take_finish_chunk_awaiting_usage(self) -> Mapping[str, object] | None:
        finish_chunk: Final = self.finish_chunk_awaiting_usage
        self.finish_chunk_awaiting_usage = None
        return finish_chunk

    def close(self) -> None:
        close_if_supported(attribute_or_none(self, "completion_stream"))

    async def aclose(self) -> None:
        await aclose_if_supported(attribute_or_none(self, "completion_stream"))

    def __next__(self):
        try:
            if not hasattr(self.completion_stream, "__iter__"):
                if self._returned_response:
                    raise StopIteration
                self._returned_response = True
                return GoogleGenAIAdapter().translate_completion_to_generate_content(self.completion_stream)

            for chunk in self.completion_stream:
                if chunk == "None" or chunk is None:
                    continue

                transformed_chunk = GoogleGenAIAdapter().translate_streaming_completion_to_generate_content(chunk, self)
                if transformed_chunk:
                    return transformed_chunk

            finish_chunk: Final = self.take_finish_chunk_awaiting_usage()
            if finish_chunk:
                return finish_chunk
            raise StopIteration
        except StopIteration:
            raise
        except Exception:
            raise StopIteration

    async def __anext__(self):
        try:
            if not hasattr(self.completion_stream, "__aiter__"):
                if self._returned_response:
                    raise StopAsyncIteration
                self._returned_response = True
                return GoogleGenAIAdapter().translate_completion_to_generate_content(self.completion_stream)

            async for chunk in self.completion_stream:
                if chunk == "None" or chunk is None:
                    continue

                transformed_chunk = GoogleGenAIAdapter().translate_streaming_completion_to_generate_content(chunk, self)
                if transformed_chunk:
                    return transformed_chunk

            finish_chunk: Final = self.take_finish_chunk_awaiting_usage()
            if finish_chunk:
                return finish_chunk

            # After the stream is exhausted, check for any remaining accumulated tool calls
            if self.accumulated_tool_calls:
                try:
                    parts: Final = list[_GenAIPart]()
                    for (
                        tool_call_index,
                        tool_call_data,
                    ) in self.accumulated_tool_calls.items():
                        try:
                            # For tool calls with no arguments, accumulated_args will be "", which is not valid JSON.
                            # We default to an empty JSON object in this case.
                            parsed_args: Mapping[str, object] = self._parse_accumulated_args(
                                tool_call_data["arguments"] or "{}"
                            )
                            accumulated_sig = tool_call_data.get("thought_signature")
                            fn_call_payload: _GenAIFunctionCall = {
                                "name": tool_call_data["name"] or "undefined_tool_name",
                                "args": parsed_args,
                            }
                            function_call_part: _GenAIPart = (
                                {"functionCall": fn_call_payload, "thoughtSignature": accumulated_sig}
                                if accumulated_sig
                                else {"functionCall": fn_call_payload}
                            )
                            parts.append(function_call_part)
                        except json.JSONDecodeError:
                            # This can happen if the stream is abruptly cut off mid-argument string.
                            verbose_logger.warning(
                                "Could not parse tool call arguments at end of stream for index %s. Name: %s. Partial args: %s",
                                tool_call_index,
                                tool_call_data["name"],
                                tool_call_data["arguments"],
                            )
                    if parts:
                        final_chunk: Final[_JsonDict] = {
                            "candidates": [
                                {
                                    "content": {"parts": parts, "role": "model"},
                                    "finishReason": "STOP",
                                    "index": 0,
                                    "safetyRatings": [],
                                }
                            ]
                        }
                        return final_chunk
                finally:
                    # Ensure the accumulator is always cleared to prevent memory leaks
                    self.accumulated_tool_calls.clear()
            raise StopAsyncIteration
        except StopAsyncIteration:
            raise
        except Exception:
            raise StopAsyncIteration

    def google_genai_sse_wrapper(self) -> Iterator[bytes]:
        """
        Convert Google GenAI streaming chunks to Server-Sent Events format.
        """
        for chunk in self.completion_stream:
            if isinstance(chunk, dict):
                payload = f"data: {json.dumps(chunk)}\n\n"
                yield payload.encode()
            else:
                yield chunk

    async def async_google_genai_sse_wrapper(self) -> AsyncIterator[bytes]:
        """
        Async version of google_genai_sse_wrapper.
        """
        from litellm.types.utils import ModelResponseStream

        async for chunk in self.completion_stream:
            if isinstance(chunk, dict):
                payload = f"data: {json.dumps(chunk)}\n\n"
                yield payload.encode()
            elif isinstance(chunk, ModelResponseStream):
                # Transform OpenAI streaming chunk to Google GenAI format
                transformed_chunk = GoogleGenAIAdapter().translate_streaming_completion_to_generate_content(chunk, self)

                if isinstance(transformed_chunk, dict):  # Only return non-empty chunks
                    payload = f"data: {json.dumps(transformed_chunk)}\n\n"
                    yield payload.encode()
                else:
                    # For empty chunks, continue to next iteration
                    continue
            else:
                # For other chunk types, yield them directly
                if hasattr(chunk, "encode"):
                    yield chunk.encode()
                else:
                    yield str(chunk).encode()

        finish_chunk: Final = self.take_finish_chunk_awaiting_usage()
        if finish_chunk:
            yield f"data: {json.dumps(finish_chunk)}\n\n".encode()


class GoogleGenAIAdapter:
    """Adapter for transforming Google GenAI generate_content requests to/from litellm.completion format"""

    _parse_tool_call_args: Callable[[str], Mapping[str, object]] = staticmethod(json.loads)

    def __init__(self) -> None:
        pass

    def translate_generate_content_to_completion(
        self,
        model: str,
        contents: object,
        config: Mapping[str, object] | None = None,
        litellm_params: GenericLiteLLMParams | None = None,
        **kwargs,
    ) -> _GenAICompletionRequest:
        """
        Transform generate_content request to litellm completion format

        Args:
            model: The model name
            contents: Generate content contents (can be list or single dict)
            config: Optional config parameters
            **kwargs: Additional parameters from the original request

        Returns:
            Dict in OpenAI format
        """

        # Extract top-level fields from kwargs
        system_instruction: Final = kwargs.get("systemInstruction") or kwargs.get("system_instruction")
        tools: Final = kwargs.get("tools")
        tool_config: Final = kwargs.get("toolConfig") or kwargs.get("tool_config")

        # Normalize contents to list format
        contents_list: Final = [contents] if _is_single_content(contents) else contents

        # Transform contents to OpenAI messages format
        messages: Final = self._transform_contents_to_messages(contents_list, system_instruction=system_instruction)

        # Create base request as dict (which is compatible with ChatCompletionRequest)
        config_fields: Final = _validated(_CONFIG_FIELDS, config) or {}
        completion_request: Final = _GenAICompletionRequest(
            model=model,
            messages=messages,
            **_completion_params(config_fields, model, litellm_params.custom_llm_provider if litellm_params else None),
        )

        #########################################################
        # Supported OpenAI chat completion params
        # - temperature
        # - max_tokens
        # - top_p
        # - frequency_penalty
        # - presence_penalty
        # - stop
        # - tools
        # - tool_choice
        #########################################################

        response_format: Final = _translate_response_format(config)
        if response_format is not None and _deployment_supports_response_format(
            model, litellm_params.custom_llm_provider if litellm_params else None
        ):
            completion_request["response_format"] = response_format

        reasoning_effort: Final = _translate_thinking_config(config_fields)
        if reasoning_effort is not None:
            completion_request["reasoning_effort"] = reasoning_effort

        # Handle tools transformation
        if tools:
            # Check if tools are already in OpenAI format or Google GenAI format
            if isinstance(tools, list) and len(tools) > 0:
                # Tools are in Google GenAI format, transform them
                openai_tools: Final = self._transform_google_genai_tools_to_openai(tools)

                if openai_tools:
                    completion_request["tools"] = openai_tools

        # Handle tool_config (tool choice)
        if tool_config:
            tool_choice: Final = self._transform_google_genai_tool_config_to_openai(tool_config)
            if tool_choice:
                completion_request["tool_choice"] = tool_choice

        #########################################################
        # forward any litellm specific params
        #########################################################
        completion_request_dict = completion_request.copy()
        if litellm_params:
            completion_request_dict = self._add_generic_litellm_params_to_request(
                completion_request_dict=completion_request_dict,
                litellm_params=litellm_params,
            )

        return completion_request_dict

    def _add_generic_litellm_params_to_request(
        self,
        completion_request_dict: _GenAICompletionRequest,
        litellm_params: GenericLiteLLMParams | None = None,
    ) -> _GenAICompletionRequest:
        """Add generic litellm params to request. e.g add api_base, api_key, api_version, etc.

        Args:
            completion_request_dict: Dict[str, Any]
            litellm_params: GenericLiteLLMParams

        Returns:
            Dict[str, Any]
        """
        allowed_fields: Final = GenericLiteLLMParams.model_fields.keys()
        if litellm_params:
            litellm_dict: Final[_JsonDict] = litellm_params.model_dump(exclude_none=True)
            for key, value in litellm_dict.items():
                if key in allowed_fields:
                    completion_request_dict[key] = value
        return completion_request_dict

    def translate_completion_output_params_streaming(
        self,
        completion_stream: object,
    ) -> AsyncIterator[bytes] | None:
        """Transform streaming completion output to Google GenAI format"""
        google_genai_wrapper: Final = GoogleGenAIStreamWrapper(completion_stream=completion_stream)
        # Return the SSE-wrapped version for proper event formatting
        return google_genai_wrapper.async_google_genai_sse_wrapper()

    def _transform_google_genai_tools_to_openai(
        self,
        tools: Sequence[_GenAITool],
    ) -> list[ChatCompletionToolParam]:
        """Transform Google GenAI tools to OpenAI tools format"""
        openai_tools: Final = list[_JsonDict]()

        for tool in tools:
            if "functionDeclarations" in tool:
                for func_decl in tool["functionDeclarations"]:
                    function_chunk: _JsonDict = {
                        "name": func_decl.get("name", ""),
                    }

                    if "description" in func_decl:
                        function_chunk["description"] = func_decl["description"]
                    parameters = _validated(_JSON_OBJECT_SCHEMA, _first_present(func_decl, _TOOL_PARAMETERS_KEYS))
                    if parameters is not None:
                        function_chunk["parameters"] = parameters

                    openai_tool: _JsonDict = {"type": "function", "function": function_chunk}
                    openai_tools.append(openai_tool)

        # normalize the tool schemas
        normalized_tools: Final = [normalize_tool_schema(tool) for tool in openai_tools]

        return cast(list[ChatCompletionToolParam], normalized_tools)

    def _transform_google_genai_tool_config_to_openai(
        self,
        tool_config: _GenAIToolConfig,
    ) -> ChatCompletionToolChoiceValues | None:
        """Transform Google GenAI tool_config to OpenAI tool_choice"""
        function_calling_config: Final = tool_config.get("functionCallingConfig", {})
        mode: Final = function_calling_config.get("mode", "AUTO")

        mode_mapping: Final = {"AUTO": "auto", "ANY": "required", "NONE": "none"}

        tool_choice: Final = mode_mapping.get(mode, "auto")
        return cast(ChatCompletionToolChoiceValues, tool_choice)

    def _transform_contents_to_messages(
        self,
        contents: object,
        system_instruction: _GenAISystemInstruction | None = None,
    ) -> list[AllMessageValues]:
        """Transform Google GenAI contents to OpenAI messages format"""
        system_parts: Final = system_instruction.get("parts", ()) if system_instruction else ()
        system_messages: Final = (
            (ChatCompletionSystemMessage(role="system", content=system_parts[0]["text"]),)
            if system_parts and "text" in system_parts[0]
            else ()
        )
        return [
            *system_messages,
            *chain.from_iterable(_genai_content_messages(content) for content in iter_items(contents)),
        ]

    def translate_completion_to_generate_content(
        self,
        response: ModelResponse,
    ) -> _JsonDict:
        """
        Transform litellm completion response to Google GenAI generate_content format

        Args:
            response: ModelResponse from litellm.completion

        Returns:
            Dict in Google GenAI generate_content response format
        """

        # Extract the main response content
        choice: Final = response.choices[0] if response.choices else None
        if not choice:
            raise ValueError("Invalid completion response: no choices found")

        # Handle different choice types (Choices vs StreamingChoices)
        if isinstance(choice, Choices):
            if not choice.message:
                raise ValueError("Invalid completion response: no message found in choice")
            parts = self._transform_openai_message_to_google_genai_parts(choice.message)
        else:
            # Fallback for generic choice objects
            message_content: str = getattr(choice, "message", _EMPTY_STR_MAPPING).get("content", "") or getattr(
                choice, "delta", _EMPTY_STR_MAPPING
            ).get("content", "")
            parts = [{"text": message_content}] if message_content else []

        # Create Google GenAI format response
        generate_content_response: Final[_JsonDict] = {
            "candidates": [
                {
                    "content": {"parts": parts, "role": "model"},
                    "finishReason": self._map_finish_reason(getattr(choice, "finish_reason", None)),
                    "index": 0,
                    "safetyRatings": [],
                }
            ],
            "usageMetadata": (
                self._map_usage(getattr(response, "usage", None))
                if hasattr(response, "usage") and getattr(response, "usage", None)
                else {
                    "promptTokenCount": 0,
                    "candidatesTokenCount": 0,
                    "totalTokenCount": 0,
                }
            ),
        }

        return generate_content_response

    def translate_streaming_completion_to_generate_content(
        self,
        response: ModelResponse | ModelResponseStream,
        wrapper: GoogleGenAIStreamWrapper,
    ) -> Mapping[str, object] | None:
        """
        Transform streaming litellm completion chunk to Google GenAI generate_content format

        Args:
            response: Streaming ModelResponse chunk from litellm.completion
            wrapper: GoogleGenAIStreamWrapper instance

        Returns:
            Dict in Google GenAI streaming generate_content response format
        """

        # Extract the main response content from streaming chunk
        choice: Final = response.choices[0] if response.choices else None
        if not choice:
            return self._usage_only_streaming_chunk(response, wrapper)

        # Handle streaming choice
        if isinstance(choice, StreamingChoices):
            if choice.delta:
                parts = self._transform_openai_delta_to_google_genai_parts_with_accumulation(choice.delta, wrapper)
            else:
                parts = []
            finish_reason: str | None = getattr(choice, "finish_reason", None)
        else:
            # Fallback for generic choice objects
            message_content: Final[str] = getattr(choice, "delta", _EMPTY_STR_MAPPING).get("content", "")
            parts = [{"text": message_content}] if message_content else []
            finish_reason = getattr(choice, "finish_reason", None)

        # Only create response chunk if we have parts or it's the final chunk
        if not parts and not finish_reason:
            return self._usage_only_streaming_chunk(response, wrapper)

        # Create Google GenAI streaming format response
        streaming_chunk: Final[_JsonDict] = {
            "candidates": [
                {
                    "content": {"parts": parts, "role": "model"},
                    "finishReason": (self._map_finish_reason(finish_reason) if finish_reason else None),
                    "index": 0,
                    "safetyRatings": [],
                }
            ]
        }

        if not finish_reason:
            return streaming_chunk

        finish_usage: Final[object] = getattr(response, "usage", None)
        if finish_usage:
            return {**streaming_chunk, "usageMetadata": self._map_usage(finish_usage)}

        wrapper.hold_finish_chunk_for_usage(
            {
                **streaming_chunk,
                "usageMetadata": {"promptTokenCount": 0, "candidatesTokenCount": 0, "totalTokenCount": 0},
            }
        )
        return None

    def _usage_only_streaming_chunk(
        self, response: ModelResponse | ModelResponseStream, wrapper: GoogleGenAIStreamWrapper
    ) -> Mapping[str, object] | None:
        usage: Final[object] = getattr(response, "usage", None)
        if not usage:
            return None
        finish_chunk: Final = wrapper.take_finish_chunk_awaiting_usage()
        if finish_chunk:
            return {**finish_chunk, "usageMetadata": self._map_usage(usage)}
        return {
            "candidates": [{"content": {"parts": [{"text": ""}], "role": "model"}, "index": 0}],
            "usageMetadata": self._map_usage(usage),
        }

    def _transform_openai_message_to_google_genai_parts(
        self,
        message: Message,
    ) -> Sequence[_GenAIPart]:
        """Transform OpenAI message to Google GenAI parts format"""
        parts: Final = list[_GenAIPart]()

        # Add text content if present
        if hasattr(message, "content") and message.content:
            parts.append({"text": message.content})

        # Add tool calls if present
        if hasattr(message, "tool_calls") and message.tool_calls:
            tool_calls: Final[Sequence[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall]] = (
                message.tool_calls
            )
            for tool_call in tool_calls:
                function: Function | None = getattr(tool_call, "function", None)
                if function:
                    try:
                        args: Mapping[str, object] = (
                            self._parse_tool_call_args(function.arguments) if function.arguments else {}
                        )
                    except json.JSONDecodeError:
                        args = {}

                    thought_sig = _extract_tool_call_thought_signature(tool_call)
                    fn_call_payload: _GenAIFunctionCall = {
                        "name": function.name or "undefined_tool_name",
                        "args": args,
                    }
                    function_call_part: _GenAIPart = (
                        {"functionCall": fn_call_payload, "thoughtSignature": thought_sig}
                        if thought_sig
                        else {"functionCall": fn_call_payload}
                    )
                    parts.append(function_call_part)

        return parts if parts else [{"text": ""}]

    def _transform_openai_delta_to_google_genai_parts_with_accumulation(
        self, delta: Delta, wrapper: GoogleGenAIStreamWrapper
    ) -> Sequence[_GenAIPart]:
        """Transforms OpenAI delta to Google GenAI parts, accumulating streaming tool calls."""

        # 1. Initialize wrapper state if it doesn't exist
        if not hasattr(wrapper, "accumulated_tool_calls"):
            wrapper.accumulated_tool_calls = {}

        parts: Final = list[_GenAIPart]()

        if hasattr(delta, "content") and delta.content:
            parts.append({"text": delta.content})

        # 2. Ensure tool_calls is iterable
        tool_calls: Final[Sequence[ChatCompletionDeltaToolCall | ChatCompletionDeltaCustomToolCall]] = (
            delta.tool_calls or []
        )

        for tool_call in tool_calls:
            if not hasattr(tool_call, "function") or isinstance(tool_call, ChatCompletionDeltaCustomToolCall):
                continue

            # 3. Use `index` as the primary key for accumulation
            tool_call_index: int | None = getattr(tool_call, "index", None)
            if tool_call_index is None:
                continue  # Index is essential for tracking streaming tool calls

            # Initialize accumulator for this index if it's new
            if tool_call_index not in wrapper.accumulated_tool_calls:
                wrapper.accumulated_tool_calls[tool_call_index] = {
                    "name": "",
                    "arguments": "",
                }

            # Accumulate name, arguments, and optional thought_signature
            delta_function: Function | None = getattr(tool_call, "function", None)
            function_name: str | None = getattr(delta_function, "name", None)
            args_chunk: str | None = getattr(delta_function, "arguments", None)
            delta_sig: str | None = _extract_tool_call_thought_signature(tool_call)

            # Optimization: Skip chunks that have no new data
            if not function_name and not args_chunk and not delta_sig:
                verbose_logger.debug("Skipping empty tool call chunk for index: %s", tool_call_index)
                continue

            previous_data: _ToolCallAccumulator = wrapper.accumulated_tool_calls[tool_call_index]
            merged_sig: str | None = delta_sig or previous_data.get("thought_signature")
            merged_name: str = function_name or previous_data["name"]
            merged_args: str = previous_data["arguments"] + (args_chunk or "")
            wrapper.accumulated_tool_calls[tool_call_index] = (
                _ToolCallAccumulator(name=merged_name, arguments=merged_args, thought_signature=merged_sig)
                if merged_sig
                else _ToolCallAccumulator(name=merged_name, arguments=merged_args)
            )

            # Attempt to parse and emit a complete tool call
            accumulated_data = wrapper.accumulated_tool_calls[tool_call_index]
            accumulated_name = accumulated_data["name"]
            accumulated_args = accumulated_data["arguments"]

            # 5. Attempt to parse arguments even if name hasn't arrived.
            try:
                # Attempt to parse the accumulated arguments string
                parsed_args: Mapping[str, object] = self._parse_tool_call_args(accumulated_args)

                # If parsing succeeds, but we don't have a name yet, wait.
                # The part will be created by a later chunk that brings the name.
                if accumulated_name:
                    # If successful, create the part and clean up
                    accumulated_sig = accumulated_data.get("thought_signature")
                    fn_call_payload: _GenAIFunctionCall = {"name": accumulated_name, "args": parsed_args}
                    function_call_part: _GenAIPart = (
                        {"functionCall": fn_call_payload, "thoughtSignature": accumulated_sig}
                        if accumulated_sig
                        else {"functionCall": fn_call_payload}
                    )
                    parts.append(function_call_part)

                    # Remove the completed tool call from the accumulator
                    del wrapper.accumulated_tool_calls[tool_call_index]

            except json.JSONDecodeError:
                # The JSON for arguments is still incomplete.
                # We will continue to accumulate and wait for more chunks.
                pass

        return parts

    def _map_finish_reason(self, finish_reason: str | None) -> str:
        """Map OpenAI finish reasons to Google GenAI finish reasons"""
        if not finish_reason:
            return "STOP"

        mapping: Final = {
            "stop": "STOP",
            "length": "MAX_TOKENS",
            "content_filter": "SAFETY",
            "tool_calls": "STOP",
            "function_call": "STOP",
        }

        return mapping.get(finish_reason, "STOP")

    def _map_usage(self, usage: object) -> Mapping[str, int]:
        """Map OpenAI usage to Google GenAI usage format"""
        return {
            "promptTokenCount": getattr(usage, "prompt_tokens", 0) or 0,
            "candidatesTokenCount": getattr(usage, "completion_tokens", 0) or 0,
            "totalTokenCount": getattr(usage, "total_tokens", 0) or 0,
        }
