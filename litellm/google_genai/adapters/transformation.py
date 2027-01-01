import json
import re
from collections import defaultdict, deque
from collections.abc import AsyncGenerator, Callable, Iterable, Iterator, Mapping, Sequence
from itertools import chain, count, groupby
from types import MappingProxyType, TracebackType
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
from typing_extensions import NamedTuple, NotRequired, ReadOnly, Required, TypedDict

from litellm import verbose_logger
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none, iter_items
from litellm.litellm_core_utils.get_llm_provider_logic import get_llm_provider
from litellm.litellm_core_utils.get_supported_openai_params import get_supported_openai_params
from litellm.litellm_core_utils.hidden_params import PricedAtStreamEnd
from litellm.litellm_core_utils.json_validation_rule import normalize_json_schema_types, normalize_tool_schema
from litellm.litellm_core_utils.prompt_templates.common_utils import filter_value_from_dict
from litellm.litellm_core_utils.prompt_templates.factory import (
    THOUGHT_SIGNATURE_SEPARATOR,
    cap_tool_call_id_length,
    missing_tool_result_message,
    portable_tool_call_id,
    suffixed_tool_call_id,
)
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
    id: NotRequired[ReadOnly[str | None]]
    name: ReadOnly[str]
    arguments: ReadOnly[str]


class _GenAIFunctionCall(TypedDict):
    id: NotRequired[ReadOnly[str]]
    name: ReadOnly[str]
    args: ReadOnly[Mapping[str, object]]


class _GenAIPart(TypedDict, total=False):
    text: ReadOnly[str]
    functionCall: ReadOnly[_GenAIFunctionCall]


class _GenAIFunctionResponse(TypedDict, total=False):
    id: ReadOnly[object]
    name: ReadOnly[str]
    response: ReadOnly[object]
    parts: ReadOnly[object]


class _ContentEntry(NamedTuple):
    message: AllMessageValues
    response: _GenAIFunctionResponse | None


class _GenAIRequestFunctionCall(TypedDict, total=False):
    id: ReadOnly[object]
    name: ReadOnly[str]
    args: ReadOnly[object]


class _GenAIInlineData(TypedDict, total=False):
    data: Required[ReadOnly[str]]
    mime_type: ReadOnly[str]
    mimeType: ReadOnly[str]


class _GenAIFileData(TypedDict, total=False):
    file_uri: ReadOnly[str]
    fileUri: ReadOnly[str]
    mime_type: ReadOnly[str]
    mimeType: ReadOnly[str]


class _GenAISystemInstruction(TypedDict, total=False):
    parts: ReadOnly[Sequence[Mapping[str, str]]]


_EMPTY_STR_MAPPING: Final[Mapping[str, str]] = MappingProxyType({})
_RESPONSE_MIME_TYPE_KEYS: Final = ("responseMimeType", "response_mime_type")
_RESPONSE_SCHEMA_KEYS: Final = ("responseJsonSchema", "response_json_schema", "responseSchema", "response_schema")
_TOOL_PARAMETERS_KEYS: Final = ("parametersJsonSchema", "parameters_json_schema", "parameters")
_FUNCTION_DECLARATIONS_KEYS: Final = ("functionDeclarations", "function_declarations")
_FUNCTION_CALLING_CONFIG_KEYS: Final = ("functionCallingConfig", "function_calling_config")
_TOOL_CHOICE_BY_MODE: Final[Mapping[str, ChatCompletionToolChoiceValues]] = MappingProxyType(
    {"AUTO": "auto", "ANY": "required", "NONE": "none"}
)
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


def _function_declarations(tool: object) -> tuple[Mapping[str, object], ...]:
    declarations: Final = _first_present(as_str_mapping(tool) or _EMPTY_STR_MAPPING, _FUNCTION_DECLARATIONS_KEYS)
    if not isinstance(declarations, (list, tuple)):
        return ()
    items: Final = _GENAI_CONTENT_PARTS.validate_python(declarations)
    return tuple(mapping for item in items if (mapping := as_str_mapping(item)) is not None)


def _tool_choice(tool_config: object) -> ChatCompletionToolChoiceValues:
    calling_config: Final = as_str_mapping(
        _first_present(as_str_mapping(tool_config) or _EMPTY_STR_MAPPING, _FUNCTION_CALLING_CONFIG_KEYS)
    )
    mode: Final = calling_config.get("mode") if calling_config is not None else None
    return _TOOL_CHOICE_BY_MODE.get(mode, "auto") if isinstance(mode, str) else "auto"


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


def _default_tool_call_id(name: str | None) -> str:
    return f"call_{name or 'unknown'}"


def _client_id(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _genai_function_call_part(call_id: str | None, name: str, args: Mapping[str, object]) -> _GenAIPart:
    function_call: Final[_GenAIFunctionCall] = (
        {"id": call_id, "name": name, "args": args} if call_id else {"name": name, "args": args}
    )
    return {"functionCall": function_call}


def _genai_function_response(part: object) -> _GenAIFunctionResponse | None:
    fields: Final = _validated(_CONFIG_FIELDS, part)
    if fields is None:
        return None
    return _validated(_GENAI_FUNCTION_RESPONSE, fields.get("functionResponse")) or _validated(
        _GENAI_FUNCTION_RESPONSE, fields.get("function_response")
    )


def _genai_tool_response(part: object) -> ChatCompletionToolMessage | None:
    response: Final = _genai_function_response(part)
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
        tool_call_id=_client_id(response.get("id")) or _default_tool_call_id(response.get("name")),
        content=[ChatCompletionTextObject(type="text", text=result), *media] if media else result,
    )


def _genai_tool_call(part: object) -> ChatCompletionAssistantToolCall | None:
    fields: Final = _validated(_CONFIG_FIELDS, part)
    if fields is None:
        return None
    call: Final = _validated(_GENAI_FUNCTION_CALL, fields.get("functionCall")) or _validated(
        _GENAI_FUNCTION_CALL, fields.get("function_call")
    )
    if call is None:
        return None
    return ChatCompletionAssistantToolCall(
        id=_client_id(call.get("id")),
        type="function",
        function=ChatCompletionToolCallFunctionChunk(
            name=call.get("name", ""), arguments=json.dumps(call.get("args", {}))
        ),
    )


def _genai_content_entries(content: object) -> Iterator[_ContentEntry]:
    fields: Final = _validated(_CONFIG_FIELDS, content)
    parts: Final = _genai_content_parts(fields.get("parts") if fields is not None else None)
    responses: Final = iter(resp for part in parts if (resp := _genai_function_response(part)) is not None)
    return (
        _ContentEntry(message, next(responses, None) if message["role"] == "tool" else None)
        for message in _genai_content_messages(content)
    )


def _unsigned_tool_call_id(tool_call_id: str) -> str:
    return tool_call_id.partition(THOUGHT_SIGNATURE_SEPARATOR)[0]


class _PendingToolCalls:
    def __init__(self) -> None:
        self._unmatched: Final = dict[str, str | None]()
        self._queues: Final = defaultdict[tuple[str, str | None], deque[str]](deque)
        self._first_call_by_explicit_id: Final = dict[tuple[str, str], str]()
        self._call_by_explicit_id: Final = dict[tuple[str, str], str]()
        self._default_id_by_call: Final = dict[str, str]()
        self._waiting_by_portable_id: Final = defaultdict[tuple[str, str], deque[str]](deque)
        self._first_call_by_function: Final = dict[str, str]()
        self._functions_called_this_turn: Final = set[str]()
        self._taken_ids: Final = set[str]()
        self._batch_settled = False

    def clear(self) -> None:
        self._unmatched.clear()
        self._queues.clear()
        self._waiting_by_portable_id.clear()
        self._first_call_by_explicit_id.clear()
        self._functions_called_this_turn.clear()
        self._taken_ids.clear()
        self._batch_settled = False

    def add(self, call_id: str, name: str | None, explicit_id: str | None, default_id: str) -> None:
        self._unmatched[call_id] = name
        self._default_id_by_call[_unsigned_tool_call_id(call_id)] = default_id
        self.take(call_id)
        self._queues[default_id, None].append(call_id)
        self._waiting_by_portable_id[default_id, portable_tool_call_id(explicit_id or default_id)].append(call_id)
        if default_id not in self._functions_called_this_turn:
            self._functions_called_this_turn.add(default_id)
            self._first_call_by_function[default_id] = call_id
        if explicit_id is not None:
            self._queues[default_id, explicit_id].append(call_id)
            self._call_by_explicit_id[default_id, explicit_id] = self._first_call_by_explicit_id.setdefault(
                (default_id, explicit_id), call_id
            )

    def take(self, tool_call_id: str) -> None:
        self._taken_ids.add(_unsigned_tool_call_id(tool_call_id))

    def is_taken(self, tool_call_id: str) -> bool:
        return _unsigned_tool_call_id(tool_call_id) in self._taken_ids

    def _called_function(self, tool_call_id: str) -> str | None:
        return self._default_id_by_call.get(_unsigned_tool_call_id(tool_call_id))

    def _claim(self, call_id: str, default_id: str) -> str | None:
        if call_id not in self._unmatched or self._called_function(call_id) != default_id:
            return None
        del self._unmatched[call_id]
        return call_id

    def settle(self) -> None:
        self._batch_settled = True

    def unanswered(self) -> tuple[tuple[str, str | None], ...]:
        return () if self._batch_settled else tuple(self._unmatched.items())

    def _pop(self, default_id: str, explicit_id: str | None) -> str | None:
        queue: Final = self._queues.get((default_id, explicit_id))
        while queue:
            if (claimed := self._claim(queue.popleft(), default_id)) is not None:
                return claimed
        return None

    def _claim_waiting(self, default_id: str, portable_id: str) -> str | None:
        queue: Final = self._waiting_by_portable_id.get((default_id, portable_id))
        while queue:
            if (claimed := self._claim(queue.popleft(), default_id)) is not None:
                return claimed
        return None

    def match_exact_id(self, response: _GenAIFunctionResponse) -> str | None:
        client_id: Final = _client_id(response.get("id"))
        if client_id is None:
            return None
        return self._pop(_default_tool_call_id(response.get("name")), client_id)

    def _call_with_id(self, response: _GenAIFunctionResponse) -> str | None:
        client_id: Final = _client_id(response.get("id"))
        if client_id is None:
            return None
        return self._call_by_explicit_id.get((_default_tool_call_id(response.get("name")), client_id))

    def _requested_ids(self, response: _GenAIFunctionResponse) -> Iterator[str]:
        requested_id: Final = _client_id(response.get("id")) or _default_tool_call_id(response.get("name"))
        return (
            _unsigned_tool_call_id(tool_call_id)
            for tool_call_id in (requested_id, self._call_with_id(response))
            if tool_call_id is not None
        )

    def reserve_requested_ids(self, responses: Iterable[_GenAIFunctionResponse]) -> None:
        self._taken_ids.update(chain.from_iterable(map(self._requested_ids, responses)))

    def _claim_by_id(self, client_id: str, default_id: str) -> str | None:
        if (default_id, client_id) in self._queues:
            return self._claim(client_id, default_id)
        portable_id: Final = portable_tool_call_id(client_id)
        return self._claim_waiting(default_id, portable_id) or self._claim(portable_id, default_id)

    def match_id(self, response: _GenAIFunctionResponse) -> str | None:
        client_id: Final = _client_id(response.get("id"))
        if client_id is None:
            return None
        default_id: Final = _default_tool_call_id(response.get("name"))
        claimed: Final = self._claim_by_id(client_id, default_id)
        if claimed is None:
            return self._first_call_by_explicit_id.get((default_id, client_id))
        self._first_call_by_explicit_id.setdefault((default_id, client_id), claimed)
        return claimed

    def match_name(self, response: _GenAIFunctionResponse) -> str | None:
        default_id: Final = _default_tool_call_id(response.get("name"))
        requested_id: Final = _client_id(response.get("id")) or default_id
        fallback_id: Final = (
            requested_id
            if self._called_function(cap_tool_call_id_length(requested_id)) in (None, default_id)
            else default_id
        )
        portable_id: Final = portable_tool_call_id(fallback_id)
        fallback_is_free: Final = self._called_function(portable_id) in (None, default_id) and (
            portable_id == requested_id or not self.is_taken(portable_id)
        )
        names_a_call: Final = self._called_function(portable_id) == default_id
        return (
            self._pop(default_id, None)
            or self._call_with_id(response)
            or (portable_id if fallback_is_free and names_a_call else None)
            or self._first_call_by_function.get(default_id)
            or (portable_id if fallback_is_free else None)
        )


def _reconcile_tool_call_ids(contents: Iterable[object]) -> Iterator[AllMessageValues]:
    used_ids: Final = set[str]()
    suffix_counters: Final = defaultdict[str, Iterator[int]](lambda: count(2))
    orphan_suffix_counters: Final = defaultdict[str, Iterator[int]](lambda: count(2))
    pending: Final = _PendingToolCalls()

    def next_unique_id(base_id: str) -> str:
        call_id, separator, thought_signature = base_id.partition(THOUGHT_SIGNATURE_SEPARATOR)
        bounded_id: Final = cap_tool_call_id_length(call_id)
        suffixes: Final = suffix_counters[portable_tool_call_id(bounded_id)]
        candidates: Final = chain((bounded_id,), (suffixed_tool_call_id(bounded_id, str(n)) for n in suffixes))
        unique_id: Final = next(
            portable_id for candidate in candidates if (portable_id := portable_tool_call_id(candidate)) not in used_ids
        )
        used_ids.add(unique_id)
        return f"{unique_id}{separator}{thought_signature}"

    def orphan_result_id(base_id: str) -> str:
        call_id, separator, thought_signature = base_id.partition(THOUGHT_SIGNATURE_SEPARATOR)
        bounded_id: Final = cap_tool_call_id_length(call_id)
        orphan_id: Final = next(
            portable_id
            for n in orphan_suffix_counters[portable_tool_call_id(bounded_id)]
            if (portable_id := portable_tool_call_id(suffixed_tool_call_id(bounded_id, str(n)))) not in used_ids
            and not pending.is_taken(portable_id)
        )
        return f"{orphan_id}{separator}{thought_signature}"

    def register_call(call: ChatCompletionAssistantToolCall) -> ChatCompletionAssistantToolCall:
        name: Final = call["function"].get("name")
        default_id: Final = _default_tool_call_id(name)
        explicit_id: Final = _client_id(call["id"])
        call_id: Final = next_unique_id(explicit_id or default_id)
        pending.add(call_id=call_id, name=name, explicit_id=explicit_id, default_id=default_id)
        return ChatCompletionAssistantToolCall(id=call_id, type=call["type"], function=call["function"])

    def reconcile_model_turn(turn: tuple[_ContentEntry, ...]) -> Iterator[AllMessageValues]:
        if any(message["role"] == "assistant" and message.get("tool_calls") for message, _ in turn):
            pending.clear()
        else:
            pending.settle()
        for message, _ in turn:
            if message["role"] == "assistant" and (tool_calls := message.get("tool_calls")):
                yield ChatCompletionAssistantMessage(
                    role="assistant",
                    content=message.get("content"),
                    tool_calls=[register_call(call) for call in tool_calls],
                )
            else:
                yield message

    def reconcile_reply_entry(entry: _ContentEntry, id_match: str | None) -> AllMessageValues:
        message, response = entry
        if message["role"] != "tool" or response is None:
            return message
        tool_call_id: Final = (
            id_match
            or pending.match_name(response)
            or orphan_result_id(_client_id(response.get("id")) or _default_tool_call_id(response.get("name")))
        )
        pending.take(tool_call_id)
        return ChatCompletionToolMessage(role="tool", tool_call_id=tool_call_id, content=message["content"])

    def reconcile_reply_turn(turn: tuple[_ContentEntry, ...]) -> Iterator[AllMessageValues]:
        pending.reserve_requested_ids(entry.response for entry in turn if entry.response is not None)
        exact_matches: Final = tuple(
            pending.match_exact_id(entry.response) if entry.response is not None else None for entry in turn
        )
        id_matches: Final = tuple(
            exact_match or (pending.match_id(entry.response) if entry.response is not None else None)
            for entry, exact_match in zip(turn, exact_matches, strict=True)
        )
        messages: Final = tuple(
            reconcile_reply_entry(entry, id_match) for entry, id_match in zip(turn, id_matches, strict=True)
        )
        results: Final = tuple(message for message in messages if message["role"] == "tool")
        answered_functions: Final = frozenset(
            _default_tool_call_id(entry.response.get("name")) for entry in turn if entry.response is not None
        )
        unanswered: Final = tuple(
            missing_tool_result_message(call_id, name)
            for call_id, name in pending.unanswered()
            if _default_tool_call_id(name) in answered_functions
        )
        return chain(results, unanswered, (message for message in messages if message["role"] != "tool"))

    entries: Final = chain.from_iterable(_genai_content_entries(content) for content in contents)
    return chain.from_iterable(
        reconcile_model_turn(tuple(turn)) if is_model else reconcile_reply_turn(tuple(turn))
        for is_model, turn in groupby(entries, key=lambda entry: entry.message["role"] == "assistant")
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
        return (*responses, *user_message)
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


class GoogleGenAISSEStream(AsyncGenerator[bytes, None], PricedAtStreamEnd):
    def __init__(self, byte_stream: AsyncGenerator[bytes, None], bridged: Mapping[str, object]) -> None:
        self._byte_stream: Final = byte_stream
        self._hidden_params: Final[dict[str, object]] = dict(bridged)  # mutable-ok: the proxy tags it

    async def __anext__(self) -> bytes:
        return await self._byte_stream.__anext__()

    async def asend(self, value: None) -> bytes:
        return await self._byte_stream.asend(value)

    async def athrow(
        self,
        typ: BaseException | type[BaseException],
        val: object = None,
        tb: TracebackType | None = None,
    ) -> bytes:
        if val is None and tb is None:
            return await self._byte_stream.athrow(typ)
        if isinstance(typ, BaseException):
            return await self._byte_stream.athrow(typ, None, tb)
        return await self._byte_stream.athrow(typ, val, tb)

    async def aclose(self) -> None:
        await self._byte_stream.aclose()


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
                            parts.append(
                                _genai_function_call_part(
                                    tool_call_data.get("id"),
                                    tool_call_data["name"] or "undefined_tool_name",
                                    parsed_args,
                                )
                            )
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

    async def async_google_genai_sse_wrapper(self) -> AsyncGenerator[bytes, None]:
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
            completion_request["tool_choice"] = self._transform_google_genai_tool_config_to_openai(tool_config)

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
    ) -> AsyncGenerator[bytes, None] | None:
        """Transform streaming completion output to Google GenAI format"""
        google_genai_wrapper: Final = GoogleGenAIStreamWrapper(completion_stream=completion_stream)
        # Return the SSE-wrapped version for proper event formatting
        return google_genai_wrapper.async_google_genai_sse_wrapper()

    def _transform_google_genai_tools_to_openai(
        self,
        tools: Sequence[object],
    ) -> list[ChatCompletionToolParam]:
        """Transform Google GenAI tools to OpenAI tools format"""
        openai_tools: Final = list[_JsonDict]()

        for tool in tools:
            for func_decl in _function_declarations(tool):
                function_chunk: _JsonDict = {"name": name if isinstance(name := func_decl.get("name"), str) else ""}

                if isinstance(description := func_decl.get("description"), str):
                    function_chunk["description"] = description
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
        tool_config: object,
    ) -> ChatCompletionToolChoiceValues:
        """Transform Google GenAI tool_config to OpenAI tool_choice"""
        return _tool_choice(tool_config)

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
        return [*system_messages, *_reconcile_tool_call_ids(iter_items(contents))]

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

                    parts.append(
                        _genai_function_call_part(
                            getattr(tool_call, "id", None),
                            function.name or "undefined_tool_name",
                            args,
                        )
                    )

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

            tool_call_id: str | None = getattr(tool_call, "id", None)
            # Accumulate name and arguments
            delta_function: Function | None = getattr(tool_call, "function", None)
            function_name: str | None = getattr(delta_function, "name", None)
            args_chunk: str | None = getattr(delta_function, "arguments", None)

            previous_data: _ToolCallAccumulator = wrapper.accumulated_tool_calls.get(
                tool_call_index, _ToolCallAccumulator(name="", arguments="")
            )
            wrapper.accumulated_tool_calls[tool_call_index] = _ToolCallAccumulator(
                id=tool_call_id or previous_data.get("id"),
                name=function_name or previous_data["name"],
                arguments=previous_data["arguments"] + (args_chunk or ""),
            )

            # Optimization: Skip chunks that have no new data
            if not function_name and not args_chunk:
                verbose_logger.debug("Skipping empty tool call chunk for index: %s", tool_call_index)
                continue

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
                    parts.append(
                        _genai_function_call_part(
                            accumulated_data.get("id"),
                            accumulated_name,
                            parsed_args,
                        )
                    )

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
