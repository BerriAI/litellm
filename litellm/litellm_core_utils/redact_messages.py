# +-----------------------------------------------+
# |                                               |
# |           Give Feedback / Get Help            |
# | https://github.com/BerriAI/litellm/issues/new |
# |                                               |
# +-----------------------------------------------+
#
#  Thank you users! We ❤️ you! - Krrish & Ishaan

import asyncio
import copy
import inspect
import json
import pickle
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate, chain, islice, repeat, takewhile
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Protocol, TypeVar

from pydantic import BaseModel, JsonValue, TypeAdapter, ValidationError
from pydantic_core import PydanticSerializationError, to_json, to_jsonable_python

import litellm
from litellm.constants import (
    CACHE_HIT_MAY_KEEP_PROMPT_FIELDS,
    JSON_MODE_PREAMBLE_TEXT_KEY,
    REDACTED_BY_LITELLM,
    VLLM_PROMPT_DERIVED_FIELDS,
    VLLM_PROMPT_FIELD_REQUEST_PARAMS,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.custom_logger_v2.enums import Field
from litellm.integrations.custom_logger_v2.outcomes import Patch
from litellm.integrations.custom_logger_v2.patches import LiveFields, apply_patch
from litellm.litellm_core_utils.classifier_logging import without_classifier_audit
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    attribute_or_none,
    get_metadata_variable_name_from_kwargs,
    has_attributes,
)
from litellm.litellm_core_utils.hidden_params import get_hidden_params, set_hidden_param
from litellm.litellm_core_utils.served_output_texts import SERVED_OUTPUT_TEXTS_KEY, keeps_original_output
from litellm.litellm_core_utils.typed_result_redaction import redacted_typed_result
from litellm.llms.base_llm.guardrail_translation.utils import stream_item_field, stream_item_items
from litellm.llms.vertex_ai.common_utils import redact_vertex_ai_metadata_from_logged_object
from litellm.responses.utils import responses_api_response_typed_where_valid
from litellm.secret_managers.main import str_to_bool
from litellm.types.decisions import DecisionsResponse, OpenAIDecisionResponse
from litellm.types.extraction import ExtractionResponse
from litellm.types.llms.vertex_ai import VERTEX_AI_PROVIDER_METADATA_FIELDS
from litellm.types.router import BaselineRouteStamp
from litellm.types.utils import (
    PROMPT_CARRYING_GUARDRAIL_FIELDS,
    CallTypes,
    StandardCallbackDynamicParams,
    StandardLoggingHiddenParams,
    StandardLoggingRecoveredProviderError,
)
from litellm.types.vector_stores import RETRIEVAL_QUERY_PARAMS

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import (
        Logging as _LiteLLMLoggingObject,
    )

    LiteLLMLoggingObject = _LiteLLMLoggingObject
else:
    LiteLLMLoggingObject = Any


class _HasArguments(Protocol):
    arguments: str


class _HasChoices(Protocol):
    choices: Iterable[object]


class _HasOutput(Protocol):
    output: Iterable[object]


class _HasReasoning(Protocol):
    reasoning: object


class _HasEncryptedContent(Protocol):
    encrypted_content: str


class _HasInput(Protocol):
    input: str


class _HasAction(Protocol):
    action: object


class _HasActions(Protocol):
    actions: object


MESSAGE_REDACTION_ENABLE_HEADERS: Final = ("litellm-enable-message-redaction", "x-litellm-enable-message-redaction")


def opted_out_of_message_logging(custom_logger: CustomLogger) -> bool:
    return hasattr(custom_logger, "message_logging") and custom_logger.message_logging is not True


def redacted_model_call_details_for_custom_logger(
    model_call_details: dict[str, object], custom_logger: CustomLogger
) -> dict[str, object]:
    """
    Returns a copy of model_call_details with the request messages, instructions and streaming responses
    redacted when the custom logger has opted out of message logging. The shared model_call_details is left
    untouched so other callbacks and the spend log still receive the unredacted values.
    """
    if not opted_out_of_message_logging(custom_logger):
        return model_call_details
    return {
        **{key: value for key, value in model_call_details.items() if key != SERVED_OUTPUT_TEXTS_KEY},
        **_redacted_entries_for_opted_out_logger(model_call_details),
    }


def _redacted_entries_for_opted_out_logger(model_call_details: Mapping[str, object]) -> Mapping[str, object]:
    optional_params: Final = _as_mapping(model_call_details.get("optional_params"))
    litellm_params: Final = _as_mapping(model_call_details.get("litellm_params"))
    standard_logging_object: Final = _as_mapping(model_call_details.get("standard_logging_object"))
    recovered_errors: Final = _redacted_recovered_provider_errors(
        model_call_details.get("recovered_provider_errors"), REDACTED_BY_LITELLM
    )
    call_type: Final = model_call_details.get("call_type")
    return {
        "messages": [{"role": "user", "content": REDACTED_BY_LITELLM}],
        "prompt": "",
        "input": "",
        **_logged_param_redactions(model_call_details, call_type),
        **_raw_rerank_response_redaction(model_call_details, call_type),
        **redacted_mcp_tool_call_entry(model_call_details),
        **({"recovered_provider_errors": recovered_errors} if recovered_errors is not None else {}),
        **(
            {"optional_params": {**optional_params, **_logged_param_redactions(optional_params, call_type)}}
            if optional_params is not None
            else {}
        ),
        **(
            {
                "litellm_params": _without_vertex_ai_metadata(
                    redacted_litellm_params(
                        _with_redacted_hidden_provider_specific_fields(litellm_params), call_type=call_type
                    )
                )
            }
            if litellm_params is not None
            else {}
        ),
        **(
            {"standard_logging_object": _redact_standard_logging_object(standard_logging_object, call_type=call_type)}
            if standard_logging_object is not None
            else {}
        ),
        **{
            streaming_key: _redacted_streaming_response_copy(model_call_details[streaming_key])
            for streaming_key in (
                "complete_streaming_response",
                "async_complete_streaming_response",
                "complete_response",
            )
            if model_call_details.get(streaming_key) is not None
        },
    }


def _is_container(value: object) -> bool:
    return type(value) is dict or type(value) is list


def _entries(node: object) -> tuple[tuple[object, object], ...]:
    """A plain dict's items or a plain list's indexed items, read in one pass so a writer elsewhere cannot tear the
    copy."""
    if (mapping := _as_mapping(node)) is not None:
        return tuple(mapping.items())
    if (items := as_object_list(node)) is not None:
        return tuple(enumerate(items))
    return ()


def _empty_copy_of(container: object) -> dict[object, object] | list[object]:  # mutable-ok: filled by the walk
    return {} if type(container) is dict else []


_OWN_CONTAINER_DEPTH: Final = 4


def with_own_containers(details: Mapping[str, object]) -> Mapping[str, object]:
    """Copies each dict and list within four levels of details once, nearest first, so aliases stay aliased in the
    copy and a hook's write to the call's params, metadata, tags, request body or optional params stays the copy's
    own. Deeper containers and every other object, such as a span or a result, stay shared, so a large nested
    payload costs no deep copy."""
    root: Final = dict(details)
    own_root: Final[dict[object, object]] = {}  # mutable-ok: filled by the walk below
    copies: Final[dict[int, dict[object, object] | list[object]]] = {id(root): own_root}  # mutable-ok: id memo
    pending: Final[deque[tuple[object, dict[object, object] | list[object], int]]] = deque(  # mutable-ok: walk queue
        [(root, own_root, 0)]
    )
    while pending:
        node, own, depth = pending.popleft()
        entries = _entries(node)
        for _, value in entries:
            if depth < _OWN_CONTAINER_DEPTH and _is_container(value) and id(value) not in copies:
                copies[id(value)] = (child := _empty_copy_of(value))
                pending.append((value, child, depth + 1))
        if isinstance(own, dict):
            own.update((key, copies.get(id(value), value)) for key, value in entries)
        else:
            own.extend(copies.get(id(value), value) for _, value in entries)
    return {str(key): value for key, value in own_root.items()}


def fully_redacted_response_obj_for_custom_logger(response_obj: object, custom_logger: CustomLogger) -> object:
    if not opted_out_of_message_logging(custom_logger):
        return response_obj
    if response_obj is None or _is_redactable_response(response_obj):
        return perform_redaction({}, response_obj)
    return redacted_typed_result(response_obj)


_ANSWER_RESPONSE_TYPES: Final = (DecisionsResponse, OpenAIDecisionResponse, ExtractionResponse)


def _is_redactable_response(response_obj: object) -> bool:
    return isinstance(
        response_obj,
        (
            litellm.ModelResponse,
            litellm.TextCompletionResponse,
            litellm.ResponsesAPIResponse,
            litellm.EmbeddingResponse,
            *_ANSWER_RESPONSE_TYPES,
        ),
    ) or (isinstance(response_obj, dict) and ("choices" in response_obj or "output" in response_obj))


def _redacted_answer_response(
    response: DecisionsResponse | OpenAIDecisionResponse | ExtractionResponse,
) -> DecisionsResponse | OpenAIDecisionResponse | ExtractionResponse:
    """Rebuild from the non-content fields only, so provider extras such as citations never reach a callback."""
    redacted: Final = _without_answer_content(response)
    redacted.set_hidden_params(response.hidden_params)
    return redacted


def _without_answer_content(
    response: DecisionsResponse | OpenAIDecisionResponse | ExtractionResponse,
) -> DecisionsResponse | OpenAIDecisionResponse | ExtractionResponse:
    match response:
        case ExtractionResponse():
            return ExtractionResponse(
                model=response.model, answers={}, truncated=response.truncated, usage=response.usage
            )
        case OpenAIDecisionResponse():
            return OpenAIDecisionResponse(model=response.model, answers=(), usage=response.usage)
        case DecisionsResponse():
            return DecisionsResponse(model=response.model, answers={}, usage=response.usage)


DEEPCOPY_REFUSALS: Final = (
    TypeError,
    copy.Error,
    pickle.PickleError,
    AttributeError,
    RecursionError,
    NotImplementedError,
)
_COPIED_LEVELS: Final = 64
_OBJECT_DICT: Final = TypeAdapter(dict[object, object])
_Copied = TypeVar("_Copied")


def _logged_copy(value: _Copied) -> _Copied:
    try:
        return copy.deepcopy(value)
    except DEEPCOPY_REFUSALS:
        return copy.deepcopy(value, dict(_fallback_copy_memo(value)))


def _children(node: object) -> tuple[object, ...]:
    if isinstance(node, BaseModel):
        return (
            *vars(node).values(),
            *(node.__pydantic_extra__ or {}).values(),
            *(node.__pydantic_private__ or {}).values(),
        )
    if isinstance(node, dict):
        return tuple(chain.from_iterable(_OBJECT_DICT.validate_python(node).items()))
    if isinstance(node, (list, tuple)):
        return _RESPONSE_ITEMS.validate_python(node)
    return ()


def _is_copyable(leaf: object) -> bool:
    try:
        copy.deepcopy(leaf)
    except DEEPCOPY_REFUSALS:
        return False
    return True


@dataclass(frozen=True, slots=True)
class _CopyWalk:
    frontier: tuple[object, ...]
    seen: frozenset[int]


def _next_copy_walk(walk: _CopyWalk, _: object) -> _CopyWalk:
    children: Final = chain.from_iterable(_children(node) for node in walk.frontier)
    fresh: Final = tuple({id(child): child for child in children if id(child) not in walk.seen}.values())
    return _CopyWalk(frontier=fresh, seen=walk.seen | frozenset(id(child) for child in fresh))


def _fallback_copy_memo(value: object) -> Iterator[tuple[int, object]]:
    walks: Final = accumulate(
        repeat(None), _next_copy_walk, initial=_CopyWalk(frontier=(value,), seen=frozenset({id(value)}))
    )
    levels: Final = tuple(islice(takewhile(lambda walk: bool(walk.frontier), walks), _COPIED_LEVELS + 1))
    copied: Final = chain.from_iterable(walk.frontier for walk in levels[:_COPIED_LEVELS])
    uncopyable: Final = (node for node in copied if not _children(node) and not _is_copyable(node))
    too_deep: Final = chain.from_iterable(walk.frontier for walk in levels[_COPIED_LEVELS:])
    return ((id(node), node) for node in chain(uncopyable, too_deep))


def _redacted_streaming_response_copy(streaming_response: object) -> object:
    redacted_response: Final = (
        streaming_response
        if isinstance(streaming_response, litellm.ResponsesAPIResponse)
        else _logged_copy(streaming_response)
    )
    return _redact_streaming_response(redacted_response)


BEDROCK_GUARDRAIL_TRACE_FIELDS: Final = ("trace", "amazon-bedrock-trace")
_MATCHED_TEXT_KEYS: Final = frozenset({"match", "regex"})
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])


def _without_matched_text(trace: Mapping[str, JsonValue]) -> Mapping[str, JsonValue]:
    redacted: Final = dict(copy.deepcopy(trace))
    stack: Final[list[JsonValue]] = [redacted]  # mutable-ok: iterative walk, recursive_detector bans recursion here
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key in _MATCHED_TEXT_KEYS & node.keys():
                node[key] = "[REDACTED]"
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return redacted


def _redacted_bedrock_trace(trace: object) -> object:
    try:
        return _without_matched_text(_JSON_OBJECT.validate_python(trace))
    except ValidationError:
        return trace


def _redact_bedrock_guardrail_trace(response: object) -> None:
    """A Bedrock guardrail trace echoes the matched text of its sensitive-information and word findings back."""
    mapping: Final = _as_mapping(response)
    if isinstance(response, dict):
        traces: Final = {
            field: _redacted_bedrock_trace(value)
            for field, value in (mapping or {}).items()
            if field in BEDROCK_GUARDRAIL_TRACE_FIELDS
        }
        response.update(traces)
        return
    for field, value in ((name, attribute_or_none(response, name)) for name in BEDROCK_GUARDRAIL_TRACE_FIELDS):
        if value is not None:
            setattr(response, field, _redacted_bedrock_trace(value))


def _redact_streaming_response(streaming_response: object) -> object:
    if has_attributes(streaming_response, _HasChoices, "choices"):
        for choice in streaming_response.choices:
            _redact_choice_content(choice)
        _redact_prompt_derived_fields(streaming_response)
        _redact_response_hidden_provider_specific_fields(streaming_response)
        if isinstance(streaming_response, litellm.ModelResponse):
            _redact_bedrock_guardrail_trace(streaming_response)
    elif isinstance(streaming_response, litellm.ResponsesAPIResponse):
        return perform_redaction({}, streaming_response)
    elif isinstance(streaming_response, litellm.TranscriptionResponse):
        streaming_response.text = REDACTED_BY_LITELLM
    elif has_attributes(streaming_response, _HasOutput, "output"):
        _redact_responses_api_output(streaming_response.output)
        if has_attributes(streaming_response, _HasReasoning, "reasoning") and streaming_response.reasoning is not None:
            streaming_response.reasoning = None
    return streaming_response


def _redact_tool_calls(tool_calls: Iterable[object] | None) -> None:
    """Redact tool call arguments (assistant tool calls carry prompt-derived data)."""
    if not tool_calls:
        return
    for tool_call in tool_calls:
        function = attribute_or_none(tool_call, "function")
        if function is not None and has_attributes(function, _HasArguments, "arguments"):
            function.arguments = REDACTED_BY_LITELLM


def _redact_function_call(function_call: object) -> None:
    """Redact legacy assistant function_call arguments."""
    if function_call is not None and has_attributes(function_call, _HasArguments, "arguments"):
        function_call.arguments = REDACTED_BY_LITELLM


def _redact_choice_content(choice: object) -> None:
    """Helper to redact content in a choice (message or delta)."""
    if isinstance(choice, (litellm.Choices, litellm.utils.StreamingChoices, litellm.utils.TextChoices)):
        drop_token_ids(choice)
        _drop_field_when_present(choice, "logprobs")
        _drop_prompt_derived_fields(choice)
        _redact_provider_specific_fields(choice)
    if isinstance(choice, litellm.Choices):
        if choice.message.content is not None:
            choice.message.content = REDACTED_BY_LITELLM
        if getattr(choice.message, "reasoning_content", None) is not None:
            choice.message.reasoning_content = REDACTED_BY_LITELLM
        _redact_field_when_present(choice.message, "refusal")
        if hasattr(choice.message, "thinking_blocks"):
            choice.message.thinking_blocks = None
        _drop_field_when_present(choice.message, "reasoning_items")
        _drop_field_when_present(choice.message, "audio")
        _drop_field_when_present(choice.message, "images")
        _drop_field_when_present(choice.message, "annotations")
        _redact_provider_specific_fields(choice.message)
        _redact_tool_calls(getattr(choice.message, "tool_calls", None))
        _redact_function_call(getattr(choice.message, "function_call", None))
    elif isinstance(choice, litellm.utils.StreamingChoices):
        if choice.delta.content is not None:
            choice.delta.content = REDACTED_BY_LITELLM
        if getattr(choice.delta, "reasoning_content", None) is not None:
            choice.delta.reasoning_content = REDACTED_BY_LITELLM
        _redact_field_when_present(choice.delta, "refusal")
        if hasattr(choice.delta, "thinking_blocks"):
            choice.delta.thinking_blocks = None
        _drop_field_when_present(choice.delta, "reasoning_items")
        _drop_field_when_present(choice.delta, "audio")
        _drop_field_when_present(choice.delta, "images")
        _drop_field_when_present(choice.delta, "annotations")
        _redact_provider_specific_fields(choice.delta)
        _redact_tool_calls(getattr(choice.delta, "tool_calls", None))
        _redact_function_call(getattr(choice.delta, "function_call", None))
    elif isinstance(choice, litellm.utils.TextChoices):
        _redact_field_when_present(choice, "text")
        _redact_field_when_present(choice, "reasoning_content")


def _as_mapping(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, Mapping) else None  # pyright: ignore[reportUnknownVariableType]  # keys are read one by one


_NUMERIC_COMPRESSION_STAT_KEYS: Final = frozenset(
    {"tokens_before", "tokens_after", "tokens_saved", "compression_ratio"}
)


def numeric_compression_stats(guardrail_entry: Mapping[str, object]) -> dict[str, int | float] | None:
    fields: Final = _as_mapping(guardrail_entry.get("guardrail_response"))
    if fields is None:
        return None
    stats: Final = {
        key: value
        for key, value in fields.items()
        if key in _NUMERIC_COMPRESSION_STAT_KEYS and isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    return stats or None


def _guardrail_entry_without_prompt_text(entry: object) -> object:
    fields: Final = _as_mapping(entry)
    if fields is None:
        return entry
    redacted: Final = {
        field: REDACTED_BY_LITELLM if field in PROMPT_CARRYING_GUARDRAIL_FIELDS and value is not None else value
        for field, value in fields.items()
    }
    stats: Final = numeric_compression_stats(fields)
    return redacted if stats is None else {**redacted, "guardrail_response": stats}


def _guardrail_information_without_prompt_text(guardrail_information: object) -> object:
    entries: Final = as_object_list(guardrail_information)
    if entries is None:
        return _guardrail_entry_without_prompt_text(guardrail_information)
    return [_guardrail_entry_without_prompt_text(entry) for entry in entries]


def _redact_provider_specific_fields(message: object) -> None:
    if (fields := _as_mapping(getattr(message, "provider_specific_fields", None))) is not None:
        setattr(message, "provider_specific_fields", _redacted_provider_specific_fields(fields))  # noqa: B010  # typed as object


def _set_field(holder: object, field: str, value: object) -> None:
    if isinstance(holder, dict):
        holder[field] = value  # rebind-ok: the served response is edited in place, like the setattr branch
    else:
        setattr(holder, field, value)


def _drop_provider_specific_token_ids(holder: object) -> None:
    fields: Final = _as_mapping(stream_item_field(holder, "provider_specific_fields"))
    if fields is not None and fields.get("token_ids") is not None:
        _set_field(holder, "provider_specific_fields", {**fields, "token_ids": None})


def drop_token_ids(choice: object) -> None:
    if stream_item_field(choice, "token_ids") is not None:
        _set_field(choice, "token_ids", None)
    for holder in (choice, stream_item_field(choice, "delta"), stream_item_field(choice, "message")):
        _drop_provider_specific_token_ids(holder)


_MESSAGE_OUTPUT_FIELDS: Final = (
    "content",
    "reasoning_content",
    "thinking_blocks",
    "tool_calls",
    "function_call",
    "refusal",
    "audio",
)


_JSONABLE: Final = TypeAdapter(object)


def _comparable_value(value: object) -> object:
    return _JSONABLE.validate_python(to_jsonable_python(value, serialize_unknown=True))


def _comparable_message(message: object) -> tuple[object, ...]:
    return tuple(_comparable_value(stream_item_field(message, field)) for field in _MESSAGE_OUTPUT_FIELDS)


def _holder_output(holder: object) -> tuple[object, ...]:
    return (*_comparable_message(stream_item_field(holder, "message")), stream_item_field(holder, "text"))


def _carries_logprobs(holder: object) -> bool:
    return stream_item_field(holder, "logprobs") not in (None, [])


def _carries_token_data(holder: object) -> bool:
    return (
        stream_item_field(holder, "token_ids") is not None
        or _carries_logprobs(holder)
        or any(
            stream_item_field(stream_item_field(field_holder, "provider_specific_fields"), "token_ids") is not None
            for field_holder in (holder, stream_item_field(holder, "message"))
        )
    )


def _token_data_holders(response: object) -> Iterator[object]:
    yield from stream_item_items(response, "choices")
    for item in stream_item_items(response, "output"):
        yield from stream_item_items(item, "content")


def _logprob_entries(logprobs: object) -> tuple[object, ...]:
    if isinstance(logprobs, (list, tuple)):
        return _RESPONSE_ITEMS.validate_python(logprobs)
    return (*stream_item_items(logprobs, "content"), *stream_item_items(logprobs, "refusal"))


def _logprob_entry_key(entry: object) -> tuple[object, object]:
    return stream_item_field(entry, "logprob"), stream_item_field(entry, "bytes")


def _logprobs_key(logprobs: object) -> tuple[object, ...]:
    values: Final = (
        *map(_logprob_entry_key, _logprob_entries(logprobs)),
        *stream_item_items(logprobs, "token_logprobs"),
        *stream_item_items(logprobs, "text_offset"),
    )
    return values if values or logprobs in (None, []) else (logprobs,)


def _comparable_key(part: tuple[object, ...]) -> str:
    return json.dumps(to_jsonable_python(part, serialize_unknown=True)) if part else ""


@dataclass(frozen=True, slots=True)
class _TokenData:
    token_ids: frozenset[str]
    logprobs: str

    def pairs_with(self, served: "_TokenData") -> bool:
        if served.token_ids:
            return not self.token_ids.isdisjoint(served.token_ids)
        return bool(served.logprobs) and self.logprobs == served.logprobs


def _token_data(holder: object) -> _TokenData:
    token_ids: Final = (
        stream_item_items(holder, "token_ids"),
        *(
            stream_item_items(stream_item_field(field_holder, "provider_specific_fields"), "token_ids")
            for field_holder in (holder, stream_item_field(holder, "message"))
        ),
    )
    return _TokenData(
        token_ids=frozenset(key for key in map(_comparable_key, token_ids) if key),
        logprobs=_comparable_key(_logprobs_key(stream_item_field(holder, "logprobs"))),
    )


@dataclass(frozen=True, slots=True)
class _TokenDataOutput:
    token_data: _TokenData
    output: tuple[object, ...]


def _token_data_outputs(response: object) -> tuple[_TokenDataOutput, ...]:
    return tuple(
        _TokenDataOutput(_token_data(holder), _holder_output(holder))
        for holder in _token_data_holders(response)
        if _carries_token_data(holder)
    )


def _drop_token_data(holder: object) -> None:
    drop_token_ids(holder)
    if _carries_logprobs(holder):
        _set_field(holder, "logprobs", None)


def _keeps_every_field(original: tuple[object, ...], served: tuple[object, ...]) -> bool:
    return all(keeps_original_output(before, after) for before, after in zip(original, served, strict=True))


def _hides_original_output(holder: object, outputs_before: tuple[_TokenDataOutput, ...]) -> bool:
    token_data: Final = _token_data(holder)
    output: Final = _holder_output(holder)
    originals: Final = tuple(before.output for before in outputs_before if before.token_data.pairs_with(token_data))
    return bool(originals) and not all(_keeps_every_field(original, output) for original in originals)


def _drop_token_data_of_rewritten_outputs(response: object, outputs_before: tuple[_TokenDataOutput, ...]) -> None:
    for holder in _token_data_holders(response):
        if _carries_token_data(holder) and _hides_original_output(holder, outputs_before):
            _drop_token_data(holder)


_Hooked = TypeVar("_Hooked")


async def without_hidden_token_data(response: object, hooked: Awaitable[_Hooked]) -> _Hooked:
    outputs_before: Final = _token_data_outputs(response)
    result: Final = await hooked
    _drop_token_data_of_rewritten_outputs(response if result is None else result, outputs_before)
    return result


class TokenDataCheckedFields(LiveFields):
    __slots__ = ("_inner",)

    def __init__(self, inner: Mapping[Field, object]) -> None:
        self._inner: Final = inner

    def __getitem__(self, field: Field) -> object:
        return self._inner[field]

    def __iter__(self) -> Iterator[Field]:
        return iter(self._inner)

    def __len__(self) -> int:
        return len(self._inner)

    def apply(self, patch: Patch) -> Mapping[Field, object]:
        outputs_before: Final = _token_data_outputs(self._inner.get(Field.response))
        applied: Final = apply_patch(self._inner, patch)
        _drop_token_data_of_rewritten_outputs(applied.get(Field.response), outputs_before)
        return self if applied is self._inner else TokenDataCheckedFields(applied)


def _redact_provider_specific_fields_dict(choice: Mapping[str, object]) -> None:
    for holder in (choice, choice.get("message"), choice.get("delta")):
        if (
            (readable := _as_mapping(holder)) is not None
            and (fields := _as_mapping(readable.get("provider_specific_fields"))) is not None
            and isinstance(holder, dict)
        ):
            holder["provider_specific_fields"] = _redacted_provider_specific_fields(fields)


def _redacted_provider_specific_fields(fields: Mapping[str, object]) -> Mapping[str, object]:
    """Copy of provider_specific_fields with its reasoning redacted the same way as the message's own."""
    return {
        **fields,
        **({"reasoning_content": REDACTED_BY_LITELLM} if fields.get("reasoning_content") is not None else {}),
        **({"reasoning": REDACTED_BY_LITELLM} if fields.get("reasoning") is not None else {}),
        **({"reasoning_text": REDACTED_BY_LITELLM} if fields.get("reasoning_text") is not None else {}),
        **(
            {JSON_MODE_PREAMBLE_TEXT_KEY: REDACTED_BY_LITELLM}
            if fields.get(JSON_MODE_PREAMBLE_TEXT_KEY) is not None
            else {}
        ),
        **{
            key: None
            for key in (
                "thinking_blocks",
                "reasoningContentBlocks",
                "reasoningContent",
                "annotations",
                "citations",
                "citation",
                "citationsContent",
                "compaction_blocks",
                "compaction_start",
                "compaction_delta",
                "reasoning_details",
                "web_search_calls",
                "web_search_results",
                "tool_results",
                "code_interpreter_results",
                "search_results",
                "rerank_results",
                "executed_tools",
                "custom_outputs",
                "tool_search_items",
                "token_ids",
            )
            if key in fields
        },
        **(
            {"server_tool_calls": _redacted_tool_call_dicts(fields["server_tool_calls"])}
            if "server_tool_calls" in fields
            else {}
        ),
        **(
            {"web_search_calls": _redacted_web_search_calls(fields["web_search_calls"])}
            if "web_search_calls" in fields
            else {}
        ),
    }


def _redacted_tool_call_dict(call: object) -> object:
    if (mapping := _as_mapping(call)) is None or (function := _as_mapping(mapping.get("function"))) is None:
        return call
    return {**mapping, "function": {**function, "arguments": REDACTED_BY_LITELLM}}


def _redacted_tool_call_dicts(calls: object) -> object:
    return [_redacted_tool_call_dict(call) for call in calls] if isinstance(calls, list) else calls


_WEB_ACTION_TEXT_FIELDS: Final = ("query", "url", "pattern")
_WEB_ACTION_LIST_FIELDS: Final = ("queries", "sources")


def _web_action_redactions(action: Mapping[str, object]) -> Mapping[str, object]:
    return {
        **{key: REDACTED_BY_LITELLM for key in _WEB_ACTION_TEXT_FIELDS if action.get(key) is not None},
        **{key: None for key in _WEB_ACTION_LIST_FIELDS if action.get(key) is not None},
    }


def _computer_action_redactions(action: Mapping[str, object]) -> Mapping[str, object]:
    return {"text": REDACTED_BY_LITELLM} if action.get("text") is not None else {}


def _redacted_action(action: object, redactions: Callable[[Mapping[str, object]], Mapping[str, object]]) -> object:
    if isinstance(action, BaseModel):
        return action.model_copy(update=dict(redactions(action.model_dump())))
    mapping: Final = _as_mapping(action)
    return action if mapping is None else {**mapping, **redactions(mapping)}


def _redacted_web_search_action(action: object) -> object:
    return _redacted_action(action, _web_action_redactions)


def _redacted_computer_action(action: object) -> object:
    return _redacted_action(action, _computer_action_redactions)


def _redacted_computer_actions(actions: object) -> object:
    if not isinstance(actions, list):
        return actions
    return [_redacted_computer_action(action) for action in _RESPONSE_ITEMS.validate_python(actions)]


_ACTION_REDACTORS: Final[Mapping[str, Callable[[object], object]]] = MappingProxyType(
    {"web_search_call": _redacted_web_search_action, "computer_call": _redacted_computer_action}
)


def _action_redactor(output_type: object) -> Callable[[object], object] | None:
    return _ACTION_REDACTORS.get(output_type) if isinstance(output_type, str) else None


def _redacted_action_field(item_mapping: Mapping[str, object]) -> Mapping[str, object]:
    redacted: Final = _action_redactor(item_mapping.get("type"))
    action: Final = item_mapping.get("action")
    actions: Final = item_mapping.get("actions")
    return {
        **({} if redacted is None or action is None else {"action": redacted(action)}),
        **(
            {"actions": _redacted_computer_actions(actions)}
            if item_mapping.get("type") == "computer_call" and actions is not None
            else {}
        ),
    }


def _redacted_web_search_call(item: object) -> object:
    if isinstance(item, BaseModel):
        action: Final = attribute_or_none(item, "action")
        return item if action is None else item.model_copy(update={"action": _redacted_web_search_action(action)})
    mapping: Final = _as_mapping(item)
    if mapping is None or mapping.get("action") is None:
        return item
    return {**mapping, "action": _redacted_web_search_action(mapping["action"])}


def _redacted_web_search_calls(calls: object) -> object:
    if (mapping := _as_mapping(calls)) is not None:
        return {key: _redacted_web_search_call(call) for key, call in mapping.items()}
    return [_redacted_web_search_call(call) for call in calls] if isinstance(calls, list) else calls


def _redact_field_when_present(item: object, field: str) -> None:
    if getattr(item, field, None) is not None:
        setattr(item, field, REDACTED_BY_LITELLM)


def _drop_field_when_present(item: object, field: str) -> None:
    if getattr(item, field, None) is not None:
        setattr(item, field, None)


def _empty_list_field_when_present(item: object, field: str) -> None:
    if getattr(item, field, None):
        setattr(item, field, [])


def _drop_prompt_derived_fields(response: object) -> None:
    for field in VLLM_PROMPT_DERIVED_FIELDS:
        if isinstance(response, dict) and field in response:
            del response[field]  # rebind-ok: redaction scrubs the logged object in place for every caller
        else:
            _drop_field_when_present(response, field)


def _carries_own_prompt_derived_fields(item: object) -> bool:
    mapping: Final = _as_mapping(item)
    return any(
        (mapping.get(field) if mapping is not None else attribute_or_none(item, field)) is not None
        for field in VLLM_PROMPT_DERIVED_FIELDS
    )


def _carries_prompt_derived_fields(response: object) -> bool:
    return _carries_own_prompt_derived_fields(response) or any(
        _carries_own_prompt_derived_fields(choice) for choice in stream_item_items(response, "choices")
    )


_CallDetails = TypeVar("_CallDetails", bound=Mapping[str, object])


def _mapping_without_prompt_derived_fields(mapping: Mapping[str, object]) -> Mapping[str, object]:
    return {key: value for key, value in mapping.items() if key not in VLLM_PROMPT_DERIVED_FIELDS}


def _without_own_prompt_derived_fields(item: object) -> object:
    if not _carries_own_prompt_derived_fields(item):
        return item
    if (mapping := _as_mapping(item)) is not None:
        return _mapping_without_prompt_derived_fields(mapping)
    if not isinstance(item, BaseModel):
        return item
    logged_copy: Final = item.model_copy()
    _drop_prompt_derived_fields(logged_copy)
    return logged_copy


def _without_prompt_derived_fields(response: object) -> object:
    if not _carries_prompt_derived_fields(response):
        return response
    logged_choices: Final = [
        _without_own_prompt_derived_fields(choice) for choice in stream_item_items(response, "choices")
    ]
    choices_update: Final = {"choices": logged_choices} if logged_choices else {}
    if (mapping := _as_mapping(response)) is not None:
        return {**_mapping_without_prompt_derived_fields(mapping), **choices_update}
    if not isinstance(response, BaseModel):
        return response
    logged_copy: Final = response.model_copy(update=choices_update)
    _drop_prompt_derived_fields(logged_copy)
    return logged_copy


def _sets_prompt_field_param(params: Mapping[str, object]) -> bool:
    return any(
        params.get(name) is not None and params.get(name) is not False for name in VLLM_PROMPT_FIELD_REQUEST_PARAMS
    )


def asks_for_prompt_derived_fields(params: Mapping[str, object]) -> bool:
    extra_body: Final = _as_mapping(params.get("extra_body")) or {}
    return _sets_prompt_field_param(params) or _sets_prompt_field_param(extra_body)


def _requests_prompt_derived_fields(model_call_details: Mapping[str, object]) -> bool:
    return asks_for_prompt_derived_fields(_as_mapping(model_call_details.get("optional_params")) or {})


def _cache_hit_may_keep_prompt_derived_fields(model_call_details: Mapping[str, object]) -> bool:
    litellm_params: Final = _as_mapping(model_call_details.get("litellm_params")) or {}
    return litellm_params.get(CACHE_HIT_MAY_KEEP_PROMPT_FIELDS) is True


def _may_carry_prompt_derived_fields(model_call_details: Mapping[str, object]) -> bool:
    return _requests_prompt_derived_fields(model_call_details) or _cache_hit_may_keep_prompt_derived_fields(
        model_call_details
    )


def logged_content_fingerprint(model_call_details: Mapping[str, object], result: object) -> bytes | None:
    if not _may_carry_prompt_derived_fields(model_call_details):
        return None
    try:
        return to_json((model_call_details.get("messages"), result), fallback=repr)
    except PydanticSerializationError:
        return None


def logs_without_prompt_fields_once_masked(
    masked_earlier: bool, content_before_hook: bytes | None, model_call_details: _CallDetails, result: object
) -> tuple[bool, _CallDetails | dict[str, object], object]:  # mutable-ok: logging hooks hand every logger a plain dict
    if (
        not masked_earlier
        and content_before_hook is not None
        and logged_content_fingerprint(model_call_details, result) == content_before_hook
    ):
        return False, model_call_details, result
    return True, *_logs_without_prompt_derived_fields(model_call_details, result)


def _logs_without_prompt_derived_fields(
    model_call_details: _CallDetails, result: object
) -> tuple[_CallDetails | dict[str, object], object]:  # mutable-ok: logging hooks hand every logger a plain dict
    logged_entries: Final = _logged_entries_without_prompt_derived_fields(model_call_details)
    if not logged_entries and not _carries_prompt_derived_fields(result):
        return model_call_details, result
    return {**model_call_details, **logged_entries}, _without_prompt_derived_fields(result)


def _logged_entries_without_prompt_derived_fields(model_call_details: Mapping[str, object]) -> Mapping[str, object]:
    standard_logging_object: Final = _as_mapping(model_call_details.get("standard_logging_object"))
    logged_response: Final = standard_logging_object.get("response") if standard_logging_object is not None else None
    return {
        **{
            streaming_key: _without_prompt_derived_fields(model_call_details[streaming_key])
            for streaming_key in ("complete_streaming_response", "async_complete_streaming_response")
            if _carries_prompt_derived_fields(model_call_details.get(streaming_key))
        },
        **(
            {
                "standard_logging_object": {
                    **standard_logging_object,
                    "response": _without_prompt_derived_fields(logged_response),
                }
            }
            if standard_logging_object is not None and _carries_prompt_derived_fields(logged_response)
            else {}
        ),
    }


def _redact_prompt_derived_fields(response: object) -> None:
    _drop_prompt_derived_fields(response)
    redact_vertex_ai_metadata_from_logged_object(response)


def _redact_responses_api_output(output_items: Iterable[object]) -> None:
    """Helper to redact ResponsesAPIResponse output items."""
    for output_item in output_items:
        output_type = stream_item_field(output_item, "type")
        for field in ("text", "result") if output_type == "image_generation_call" else ("text",):
            _redact_field_when_present(output_item, field)

        for content_part in stream_item_items(output_item, "content"):
            _redact_field_when_present(content_part, "text")
            _redact_field_when_present(content_part, "refusal")
            _drop_field_when_present(content_part, "logprobs")
            _empty_list_field_when_present(content_part, "annotations")

        if output_type == "reasoning":
            for summary_item in stream_item_items(output_item, "summary"):
                _redact_field_when_present(summary_item, "text")

        if output_type == "compaction" and has_attributes(output_item, _HasEncryptedContent, "encrypted_content"):
            output_item.encrypted_content = REDACTED_BY_LITELLM
        if output_type == "function_call" and has_attributes(output_item, _HasArguments, "arguments"):
            output_item.arguments = REDACTED_BY_LITELLM
        if output_type == "custom_tool_call" and has_attributes(output_item, _HasInput, "input"):
            output_item.input = REDACTED_BY_LITELLM
        if output_type == "code_interpreter_call":
            _redact_field_when_present(output_item, "code")
            _drop_field_when_present(output_item, "outputs")
        if (
            (redacted_action := _action_redactor(output_type)) is not None
            and has_attributes(output_item, _HasAction, "action")
            and output_item.action is not None
        ):
            output_item.action = redacted_action(output_item.action)
        if (
            output_type == "computer_call"
            and has_attributes(output_item, _HasActions, "actions")
            and output_item.actions is not None
        ):
            output_item.actions = _redacted_computer_actions(output_item.actions)


_RESPONSE_ITEMS: Final = TypeAdapter(tuple[object, ...])


def _redacted_responses_api_output_part(part: object, fields: tuple[str, ...], redacted_str: str) -> object:
    if (part_mapping := _as_mapping(part)) is None:
        return part
    return {
        key: _redacted_output_part_value(key, value, fields, redacted_str)
        for key, value in part_mapping.items()
        if key != "logprobs"
    }


def _redacted_output_part_value(key: str, value: object, fields: tuple[str, ...], redacted_str: str) -> object:
    if key in fields and value is not None:
        return redacted_str
    if key == "annotations" and value:
        return list[object]()
    return value


def _redacted_responses_api_output_item(item: object, redacted_str: str) -> object:
    if (item_mapping := _as_mapping(item)) is None:
        return item
    content: Final = item_mapping.get("content")
    summary: Final = item_mapping.get("summary")
    return {
        **item_mapping,
        **({"text": redacted_str} if item_mapping.get("text") is not None else {}),
        **(
            {
                "content": [
                    _redacted_responses_api_output_part(part, ("text", "refusal"), redacted_str)
                    for part in _RESPONSE_ITEMS.validate_python(content)
                ]
            }
            if isinstance(content, list)
            else {}
        ),
        **(
            {
                "summary": [
                    _redacted_responses_api_output_part(part, ("text",), redacted_str)
                    for part in _RESPONSE_ITEMS.validate_python(summary)
                ]
            }
            if item_mapping.get("type") == "reasoning" and isinstance(summary, list)
            else {}
        ),
        **(
            {"encrypted_content": redacted_str}
            if item_mapping.get("type") == "compaction" and "encrypted_content" in item_mapping
            else {}
        ),
        **(
            {"arguments": redacted_str}
            if item_mapping.get("type") == "function_call" and "arguments" in item_mapping
            else {}
        ),
        **(
            {"input": redacted_str}
            if item_mapping.get("type") == "custom_tool_call" and "input" in item_mapping
            else {}
        ),
        **(
            {"result": redacted_str}
            if item_mapping.get("type") == "image_generation_call" and item_mapping.get("result") is not None
            else {}
        ),
        **_redacted_code_interpreter_fields(item_mapping, redacted_str),
        **_redacted_action_field(item_mapping),
    }


def _redacted_code_interpreter_fields(item_mapping: Mapping[str, object], redacted_str: str) -> Mapping[str, object]:
    if item_mapping.get("type") != "code_interpreter_call":
        return {}
    return {
        **({"code": redacted_str} if item_mapping.get("code") is not None else {}),
        **({"outputs": None} if item_mapping.get("outputs") is not None else {}),
    }


def _redact_responses_api_output_dict(output_items: Sequence[object], redacted_str: str) -> Sequence[object]:
    return [_redacted_responses_api_output_item(item, redacted_str) for item in output_items]


_REDACTED_REQUEST_FIELDS: Final = (
    "instructions",
    "query_image",
    "images",
    "inputs",
    "retried_request_body",
    *RETRIEVAL_QUERY_PARAMS,
)
_RERANK_CALL_TYPES: Final = frozenset({CallTypes.rerank.value, CallTypes.arerank.value})
_REDACTED_RERANK_REQUEST_FIELDS: Final = (
    "query",
    "queries",
    "documents",
    "texts",
    "passages",
    "inputs",
    "records",
    "sources",
    "instruction",
    "task",
)
_SEARCH_CALL_TYPES: Final = frozenset(
    {
        CallTypes.search.value,
        CallTypes.asearch.value,
        CallTypes.vector_store_search.value,
        CallTypes.avector_store_search.value,
    }
)
_REDACTED_SEARCH_REQUEST_FIELDS: Final = ("query",)
_SYSTEMONE_CALL_TYPES: Final = frozenset({CallTypes.systemone.value, CallTypes.asystemone.value})
_REDACTED_SYSTEMONE_REQUEST_FIELDS: Final = ("state", "input", "assets", "audio", "videos", "documents")
_NESTED_REQUEST_FIELDS: Final = ("extra_body", "additional_args", "complete_input_dict")
_PROVIDER_REQUEST_FIELDS_KEPT_FOR_NO_LOG: Final = ("model", "tools", "toolConfig", "tool_choice")
_HIDDEN_PARAMS_KEPT_FOR_NO_LOG: Final = frozenset(
    (
        *StandardLoggingHiddenParams.__annotations__,
        "custom_llm_provider",
        "provider_response_model",
        "litellm_call_id",
        "_response_ms",
        "callback_duration_ms",
    )
)
_RAW_PROVIDER_PAYLOAD_HIDDEN_PARAMS: Final = ("original_response", "scaledown_response", "provider_native_response")
_REQUEST_BODY_FIELDS_REDACTED_FOR_NO_LOG: Final = ("document", "contents", "systemInstruction", "system_instruction")
_MCP_TOOL_CONTENT_FIELDS: Final = frozenset({"arguments", "result"})
REDACTED_MCP_TOOL_ERROR: Final = "The MCP tool returned an error"
KEEP_MCP_TOOL_ARGUMENTS: Final = "keep_mcp_tool_arguments"


def keeps_mcp_tool_arguments(dynamic_params: object) -> bool:
    """Whether the gateway set the flag. StandardCallbackDynamicParams does not declare it, since a key or a team can
    save every field that type has."""
    return (_as_mapping(dynamic_params) or {}).get(KEEP_MCP_TOOL_ARGUMENTS) is True


def redacted_mcp_tool_call_entry(holder: Mapping[str, object]) -> Mapping[str, object]:
    """The holder's mcp_tool_call_metadata without the tool's arguments and result, or nothing when it has none."""
    tool_call: Final = _as_mapping(holder.get("mcp_tool_call_metadata"))
    if tool_call is None:
        return {}
    return {
        "mcp_tool_call_metadata": {
            field: value for field, value in tool_call.items() if field not in _MCP_TOOL_CONTENT_FIELDS
        }
    }


def call_details_for_callbacks(
    model_call_details: dict[str, object],  # mutable-ok: callbacks take the call details as a dict
) -> dict[str, object]:  # mutable-ok: callbacks take the call details as a dict
    """With message logging off, a copy whose MCP tool call has no arguments or result. perform_redaction leaves
    them on the shared details, because guardrails still read them there after it runs."""
    tool_call: Final = redacted_mcp_tool_call_entry(model_call_details)
    if (
        not tool_call
        or keeps_mcp_tool_arguments(model_call_details.get("standard_callback_dynamic_params"))
        or not should_redact_message_logging(model_call_details)
    ):
        return model_call_details
    return {**model_call_details, **tool_call}


def redacted_mcp_tool_error(model_call_details: Mapping[str, object]) -> str | None:
    """What to log in place of the text a failed MCP tool returned, or nothing while message logging is on."""
    return REDACTED_MCP_TOOL_ERROR if should_redact_message_logging({**model_call_details}) else None


def spend_row_litellm_params(
    litellm_params: Mapping[str, object], call_type: object, dynamic_params: object
) -> Mapping[str, object]:
    """The Rust spend row builder redacts a stored request body too, but it does not know an MCP tool call's
    arguments, which a failed call still has here."""
    redacts: Final = (
        call_type == CallTypes.call_mcp_tool.value
        and not keeps_mcp_tool_arguments(dynamic_params)
        and should_redact_message_logging(
            {"litellm_params": litellm_params, "standard_callback_dynamic_params": dynamic_params}
        )
    )
    return redacted_litellm_params(litellm_params, call_type=call_type) if redacts else litellm_params


def _redacted_recovered_provider_errors(entries: object, redacted_str: str) -> Sequence[object] | None:
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        return None
    items: Final = _RESPONSE_ITEMS.validate_python(entries)
    return [
        {**entry_map, "error_message": redacted_str} if (entry_map := _as_mapping(item)) is not None else item
        for item in items
    ]


def recovered_provider_errors_for_logging(
    errors: Sequence[StandardLoggingRecoveredProviderError], *, redact: bool
) -> Sequence[StandardLoggingRecoveredProviderError]:
    if not redact:
        return errors
    return [{**error, "error_message": REDACTED_BY_LITELLM} for error in errors]


def _is_rerank(call_type: object) -> bool:
    return isinstance(call_type, str) and call_type in _RERANK_CALL_TYPES


def _is_search(call_type: object) -> bool:
    return isinstance(call_type, str) and call_type in _SEARCH_CALL_TYPES


def _call_type_request_fields(call_type: object) -> tuple[str, ...]:
    if _is_rerank(call_type):
        return _REDACTED_RERANK_REQUEST_FIELDS
    if _is_search(call_type):
        return _REDACTED_SEARCH_REQUEST_FIELDS
    if isinstance(call_type, str) and call_type in _SYSTEMONE_CALL_TYPES:
        return _REDACTED_SYSTEMONE_REQUEST_FIELDS
    return ()


def _request_field_redactions(params: Mapping[str, object], call_type: object = None) -> Mapping[str, object]:
    fields: Final = (*_REDACTED_REQUEST_FIELDS, *_call_type_request_fields(call_type))
    return {
        **{field: REDACTED_BY_LITELLM for field in fields if params.get(field) is not None},
        **{
            field: _with_redacted_request_fields(nested, call_type)
            for field in _NESTED_REQUEST_FIELDS
            if (nested := _as_mapping(params.get(field))) is not None
        },
    }


def _with_redacted_request_fields(params: Mapping[str, object], call_type: object = None) -> Mapping[str, object]:
    redactions: Final = _request_field_redactions(params, call_type)
    return {**params, **redactions} if redactions else params


def _logged_param_redactions(params: Mapping[str, object], call_type: object) -> Mapping[str, object]:
    """Request field redactions, plus the proxy request copy some rerank providers keep in their params."""
    request: Final = _as_mapping(params.get("proxy_server_request")) if _is_rerank(call_type) else None
    return {
        **_request_field_redactions(params, call_type),
        **(
            {"proxy_server_request": _redacted_proxy_server_request(request, redact_body=True, call_type=call_type)}
            if request is not None
            else {}
        ),
    }


def _raw_rerank_response_redaction(model_call_details: Mapping[str, object], call_type: object) -> Mapping[str, object]:
    """
    A rerank provider can echo the documents in its response, and a cache hit logs the cached response
    with them, so the raw response of a rerank call is redacted whole.
    """
    if not _is_rerank(call_type) or model_call_details.get("original_response") is None:
        return {}
    return {"original_response": REDACTED_BY_LITELLM}


def redacted_request_text_entries(model_call_details: Mapping[str, object]) -> Mapping[str, object]:
    """The entries of a rerank or search call's model_call_details that carry its request text, redacted."""
    call_type: Final = model_call_details.get("call_type")
    if not (_is_rerank(call_type) or _is_search(call_type)):
        return {}
    optional_params: Final = _as_mapping(model_call_details.get("optional_params"))
    return {
        "messages": [{"role": "user", "content": REDACTED_BY_LITELLM}],
        "input": "",
        **_logged_param_redactions(model_call_details, call_type),
        **_raw_rerank_response_redaction(model_call_details, call_type),
        **(
            {"optional_params": {**optional_params, **_logged_param_redactions(optional_params, call_type)}}
            if optional_params is not None
            else {}
        ),
    }


def _redacted_responses_api_response(
    response: Mapping[str, object], *, redact_instructions: bool = True
) -> Mapping[str, object]:
    output: Final = response.get("output")
    redacted: Final = {
        **response,
        "output": _redact_responses_api_output_dict(_RESPONSE_ITEMS.validate_python(output), REDACTED_BY_LITELLM)
        if isinstance(output, list)
        else output,
    }
    return _with_redacted_request_fields(redacted) if redact_instructions else redacted


def redacted_standard_logging_payload(
    payload: Mapping[str, object], *, keep_mcp_tool_call: bool = False
) -> Mapping[str, object]:
    """
    Return a copy of a ``StandardLoggingPayload`` with its messages, response and guardrail
    prompt text redacted.
    """
    return _redact_standard_logging_object(payload, keep_mcp_tool_call=keep_mcp_tool_call)


def _redact_standard_logging_object(
    payload: Mapping[str, object],
    *,
    redact_shared_fields: bool = True,
    call_type: object = None,
    keep_mcp_tool_call: bool = False,
) -> dict[str, object]:
    standard_logging_object: Final = _logged_copy(without_classifier_audit(payload))
    redacted_str: Final = REDACTED_BY_LITELLM

    if standard_logging_object.get("messages") is not None:
        standard_logging_object["messages"] = [{"role": "user", "content": redacted_str}]
    guardrail_information: Final = standard_logging_object.get("guardrail_information")
    if guardrail_information is not None and redact_shared_fields:
        standard_logging_object["guardrail_information"] = _guardrail_information_without_prompt_text(
            guardrail_information
        )
    model_parameters: Final = _as_mapping(standard_logging_object.get("model_parameters"))
    if model_parameters is not None and redact_shared_fields:
        standard_logging_object["model_parameters"] = _with_redacted_request_fields(
            model_parameters,
            call_type if _is_rerank(call_type) or _is_search(call_type) else standard_logging_object.get("call_type"),
        )
    recovered_errors: Final = _redacted_recovered_provider_errors(
        standard_logging_object.get("recovered_provider_errors"), redacted_str
    )
    if recovered_errors is not None and redact_shared_fields:
        standard_logging_object["recovered_provider_errors"] = recovered_errors
    metadata: Final = _as_mapping(standard_logging_object.get("metadata")) or {}
    hides_mcp_tool_call: Final = redact_shared_fields and not keep_mcp_tool_call
    if hides_mcp_tool_call and (mcp_tool_call := redacted_mcp_tool_call_entry(metadata)):
        standard_logging_object["metadata"] = {**metadata, **mcp_tool_call}

    response: Final = standard_logging_object.get("response")
    if response is not None:
        if isinstance(response, dict) and "output" in response:
            standard_logging_object["response"] = _redacted_responses_api_response(
                response, redact_instructions=redact_shared_fields
            )
            redact_vertex_ai_metadata_from_logged_object(standard_logging_object["response"])
        elif isinstance(response, dict) and "choices" in response:
            # ModelResponse dict format - redact content in choices
            if isinstance(response.get("choices"), list):
                _redact_model_response_dict_choices(response["choices"], redacted_str)
            _redact_prompt_derived_fields(response)
            _redact_bedrock_guardrail_trace(response)
        elif isinstance(response, str):
            standard_logging_object["response"] = redacted_str
        else:
            # For other formats (empty dict, None, etc.), use simple text format
            standard_logging_object["response"] = {"text": redacted_str}
    return standard_logging_object


def _redact_tool_calls_dict(message: Mapping[str, object]) -> None:
    """Redact tool call / function_call arguments in a dict-form message or delta."""
    tool_calls: Final = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for tool_call in tool_calls:
            if isinstance(tool_call, dict) and isinstance(tool_call.get("function"), dict):
                tool_call["function"]["arguments"] = REDACTED_BY_LITELLM

    function_call: Final = message.get("function_call")
    if isinstance(function_call, dict) and "arguments" in function_call:
        function_call["arguments"] = REDACTED_BY_LITELLM


def _redact_model_response_dict_choices(choices: Iterable[object], redacted_str: str) -> None:
    for choice in choices:
        if isinstance(choice, dict):
            _redact_provider_specific_fields_dict(choice)
            _drop_prompt_derived_fields(choice)
            for field in ("token_ids", "logprobs"):
                if choice.get(field) is not None:
                    choice[field] = None
            if (
                body := next((choice[key] for key in ("message", "delta") if isinstance(choice.get(key), dict)), None)
            ) is not None:
                for field in ("content", "reasoning_content", "refusal"):
                    if body.get(field) is not None:
                        body[field] = redacted_str
                for field in ("thinking_blocks", "reasoning_items", "audio", "images", "annotations"):
                    if field in body:
                        body[field] = None
                _redact_tool_calls_dict(body)
            elif choice.get("text") is not None:
                choice["text"] = redacted_str
        else:
            _redact_choice_content(choice)


def _redacted_baseline_metadata(metadata: Mapping[str, object]) -> Mapping[str, object]:
    route: Final = metadata.get("_autorouter_baseline_route")
    if not isinstance(route, BaselineRouteStamp):
        return metadata
    return {**metadata, "_autorouter_baseline_route": replace(route, request_parameters=None)}


def _redacted_proxy_server_request(
    request: Mapping[str, object], *, redact_body: bool, call_type: object = None
) -> Mapping[str, object]:
    """Copy of proxy_server_request; redact_body redacts its body the same way as the top-level request."""
    body: Final = _as_mapping(request.get("body"))
    if not redact_body or body is None:
        return without_classifier_audit(request)
    redacted_body: Final = {**body}
    perform_redaction(redacted_body, result=None, call_type=call_type)
    return {**without_classifier_audit(request), "body": redacted_body}


def _redact_hidden_provider_specific_fields(params: Mapping[str, object]) -> None:
    """Redact the provider_specific_fields copied into metadata hidden_params, keeping each metadata dict."""
    for metadata in (params.get("metadata"), params.get("litellm_metadata")):
        if (
            (readable := _as_mapping(metadata)) is not None
            and (hidden_params := _as_mapping(readable.get("hidden_params"))) is not None
            and (fields := _as_mapping(hidden_params.get("provider_specific_fields"))) is not None
            and isinstance(metadata, dict)
        ):
            metadata["hidden_params"] = {
                **hidden_params,
                "provider_specific_fields": _redacted_provider_specific_fields(fields),
            }


def _with_redacted_hidden_provider_specific_fields(params: Mapping[str, object]) -> Mapping[str, object]:
    """Copy of litellm_params whose metadata hidden_params carry redacted provider_specific_fields."""
    return {
        **params,
        **{
            key: {
                **metadata,
                "hidden_params": {
                    **hidden_params,
                    "provider_specific_fields": _redacted_provider_specific_fields(fields),
                },
            }
            for key in ("metadata", "litellm_metadata")
            if (metadata := _as_mapping(params.get(key))) is not None
            and (hidden_params := _as_mapping(metadata.get("hidden_params"))) is not None
            and (fields := _as_mapping(hidden_params.get("provider_specific_fields"))) is not None
        },
    }


def _redact_response_hidden_provider_specific_fields(response: object) -> None:
    hidden_params: Final = _as_mapping(getattr(response, "_hidden_params", None))
    if hidden_params is not None and (fields := _as_mapping(hidden_params.get("provider_specific_fields"))) is not None:
        setattr(  # noqa: B010  # typed as object
            response,
            "_hidden_params",
            {**hidden_params, "provider_specific_fields": _redacted_provider_specific_fields(fields)},
        )


def _without_vertex_ai_metadata(params: Mapping[str, object]) -> Mapping[str, object]:
    """
    success_handler() merges response._hidden_params into litellm_params.metadata['hidden_params'] before
    redaction runs, so the Vertex metadata is dropped from that copy too. The metadata is rebuilt rather than
    edited, since its hidden_params can be the response's own dict.
    """
    stripped: Final = {
        key: {**metadata, "hidden_params": _hidden_params_without_vertex_ai_metadata(metadata)}
        for key, value in params.items()
        if key in ("metadata", "litellm_metadata")
        and (metadata := _as_mapping(value)) is not None
        and _holds_vertex_ai_metadata(metadata.get("hidden_params"))
    }
    return {**params, **stripped} if stripped else params


def _holds_vertex_ai_metadata(hidden_params: object) -> bool:
    fields: Final = _as_mapping(hidden_params)
    return fields is not None and any(field in fields for field in VERTEX_AI_PROVIDER_METADATA_FIELDS)


def _hidden_params_without_vertex_ai_metadata(metadata: Mapping[str, object]) -> Mapping[str, object]:
    hidden_params: Final = _as_mapping(metadata.get("hidden_params")) or {}
    return {key: value for key, value in hidden_params.items() if key not in VERTEX_AI_PROVIDER_METADATA_FIELDS}


def _hidden_params_without_content(metadata: object) -> Mapping[str, object] | None:
    hidden_params: Final = _as_mapping((_as_mapping(metadata) or {}).get("hidden_params"))
    if hidden_params is None:
        return None
    return {
        field: value if field in _HIDDEN_PARAMS_KEPT_FOR_NO_LOG or value is None else REDACTED_BY_LITELLM
        for field, value in hidden_params.items()
    }


def _redact_hidden_params_content(params: Mapping[str, object]) -> None:
    """Redact the metadata hidden_params values the standard logging payload leaves out, keeping each dict."""
    for metadata in (params.get("metadata"), params.get("litellm_metadata")):
        if (redacted := _hidden_params_without_content(metadata)) is not None and isinstance(metadata, dict):
            metadata["hidden_params"] = redacted


def _redact_raw_provider_payloads_in_hidden_params(response: object) -> None:
    """Redact the raw provider payloads a logged response copy keeps in its own hidden params."""
    hidden_params: Final = get_hidden_params(response) or {}
    for field in _RAW_PROVIDER_PAYLOAD_HIDDEN_PARAMS:
        if hidden_params.get(field) is not None:
            set_hidden_param(response, field, REDACTED_BY_LITELLM)


def redacted_litellm_params(
    params: Mapping[str, object], *, redact_request_body: bool = True, call_type: object = None
) -> dict[str, object]:
    """
    Copy of litellm_params without classifier audit fields or baseline route request parameters.
    redact_request_body also redacts the request instructions and the nested proxy_server_request body.
    A rerank call_type also redacts the rerank query, documents, and instruction.
    """
    request: Final = _as_mapping(params.get("proxy_server_request"))
    return {
        **(_with_redacted_request_fields(params, call_type) if redact_request_body else params),
        **{
            key: _redacted_baseline_metadata(value)
            for key, value in params.items()
            if key in ("metadata", "litellm_metadata") and isinstance(value, Mapping)
        },
        **(
            {
                "proxy_server_request": _redacted_proxy_server_request(
                    request, redact_body=redact_request_body, call_type=call_type
                )
            }
            if request is not None
            else {}
        ),
    }


def perform_redaction(
    model_call_details: dict[str, object],
    result: object,
    redact_streaming_responses: bool = True,
    call_type: object = None,
) -> object:
    """
    Performs the actual redaction on the logging object and result.

    redact_streaming_responses=False skips the in-place redaction of the shared streaming
    response entries; per-callback redaction hands each opted-out callback its own redacted
    copy via redacted_model_call_details_for_custom_logger instead. It also leaves the shared
    request instructions, guardrail prompt text, proxy request body and hidden provider fields
    as they are, since the spend log and the other callbacks read them.

    call_type names the call when model_call_details is a request body, which carries none itself.
    """
    request_call_type: Final = call_type if call_type is not None else model_call_details.get("call_type")
    keeps_arguments: Final = keeps_mcp_tool_arguments(model_call_details.get("standard_callback_dynamic_params"))
    # Redact model_call_details
    params: Final = _as_mapping(model_call_details.get("litellm_params"))
    if params is not None:
        if redact_streaming_responses:
            _redact_hidden_provider_specific_fields(params)
            if is_redacted_no_log_call(params):
                _redact_hidden_params_content(params)
        model_call_details["litellm_params"] = _without_vertex_ai_metadata(
            redacted_litellm_params(
                params,
                redact_request_body=redact_streaming_responses,
                call_type=None if keeps_arguments else request_call_type,
            )
        )
    model_call_details["messages"] = [{"role": "user", "content": REDACTED_BY_LITELLM}]
    model_call_details["prompt"] = ""
    model_call_details["input"] = ""
    if call_type == CallTypes.call_mcp_tool.value:
        model_call_details.pop("arguments", None)
    recovered_errors: Final = _redacted_recovered_provider_errors(
        model_call_details.get("recovered_provider_errors"), REDACTED_BY_LITELLM
    )
    optional_params: Final = _as_mapping(model_call_details.get("optional_params"))
    if redact_streaming_responses:
        model_call_details.update(
            {
                **_logged_param_redactions(model_call_details, request_call_type),
                **_raw_rerank_response_redaction(model_call_details, request_call_type),
                **({"recovered_provider_errors": recovered_errors} if recovered_errors is not None else {}),
                **(
                    {
                        "optional_params": {
                            **optional_params,
                            **_logged_param_redactions(optional_params, request_call_type),
                        }
                    }
                    if optional_params
                    else {}
                ),
            }
        )
        model_call_details.update(_no_log_request_redactions(model_call_details))
        if redacts_no_log_request(model_call_details):
            model_call_details.update(
                {
                    field: REDACTED_BY_LITELLM
                    for field in _REQUEST_BODY_FIELDS_REDACTED_FOR_NO_LOG
                    if model_call_details.get(field) is not None
                }
            )
    model_call_details.pop(SERVED_OUTPUT_TEXTS_KEY, None)
    standard_logging_object: Final = model_call_details.get("standard_logging_object")
    if isinstance(standard_logging_object, Mapping):
        model_call_details["standard_logging_object"] = _redact_standard_logging_object(
            standard_logging_object,
            redact_shared_fields=redact_streaming_responses,
            call_type=request_call_type,
            keep_mcp_tool_call=keeps_arguments,
        )

    # Redact streaming response
    if redact_streaming_responses and model_call_details.get("stream", False) is True:
        model_call_details.update(
            {
                streaming_key: _redact_streaming_response(model_call_details[streaming_key])
                for streaming_key in ("complete_streaming_response", "async_complete_streaming_response")
                if model_call_details.get(streaming_key) is not None
            }
        )

    # Redact result
    if result is not None:
        # Check if result is a coroutine, async generator, or other async object - these cannot be deepcopied
        if (
            asyncio.iscoroutine(result)
            or inspect.iscoroutinefunction(result)
            or hasattr(result, "__aiter__")
            or hasattr(result, "__anext__")  # async generator
        ):  # async iterator
            # For async objects, return a simple redacted response without deepcopy
            return {"text": REDACTED_BY_LITELLM}

        if not _is_redactable_response(result):
            return {"text": REDACTED_BY_LITELLM}

        _result: Final = _logged_copy(result)
        if isinstance(_result, (litellm.ModelResponse, litellm.TextCompletionResponse)):
            if hasattr(_result, "choices") and _result.choices is not None:
                for choice in _result.choices:
                    _redact_choice_content(choice)
            _redact_prompt_derived_fields(_result)
            _redact_response_hidden_provider_specific_fields(_result)
            _redact_bedrock_guardrail_trace(_result)
            if params is not None and is_redacted_no_log_call(params):
                _redact_raw_provider_payloads_in_hidden_params(_result)
        elif isinstance(_result, dict) and "choices" in _result:
            # Handle dict representation of ModelResponse (e.g., from model_dump())
            if _result.get("choices") is not None:
                _redact_model_response_dict_choices(_result["choices"], REDACTED_BY_LITELLM)
            _redact_prompt_derived_fields(_result)
            _redact_bedrock_guardrail_trace(_result)
        elif isinstance(_result, dict) and "output" in _result:
            return _redacted_responses_api_response(_result, redact_instructions=redact_streaming_responses)
        elif isinstance(_result, litellm.ResponsesAPIResponse):
            typed_result: Final = responses_api_response_typed_where_valid(_result)
            output: Final[object] = getattr(typed_result, "output", None)
            if isinstance(output, list):
                _redact_responses_api_output(output)
            # Redact reasoning field in ResponsesAPIResponse
            if typed_result.reasoning is not None:
                typed_result.reasoning = None
            return typed_result.model_copy(
                update={
                    **(
                        {"instructions": REDACTED_BY_LITELLM}
                        if redact_streaming_responses and typed_result.instructions is not None
                        else {}
                    ),
                    **(
                        {
                            "output": _redact_responses_api_output_dict(
                                _RESPONSE_ITEMS.validate_python(output), REDACTED_BY_LITELLM
                            )
                        }
                        if isinstance(output, list)
                        else {}
                    ),
                }
            )
        elif isinstance(_result, litellm.EmbeddingResponse):
            if hasattr(_result, "data") and _result.data is not None:
                _result.data = []
        elif isinstance(_result, _ANSWER_RESPONSE_TYPES):
            return _redacted_answer_response(_result)
        else:
            return {"text": REDACTED_BY_LITELLM}
        return _result


def _provider_request_without_content(provider_request: Mapping[str, object]) -> Mapping[str, object]:
    """The provider request with every field but the model and the tool fields replaced by the redaction marker."""
    extra_body: Final = _as_mapping(provider_request.get("extra_body"))
    return {
        **{
            field: value if field in _PROVIDER_REQUEST_FIELDS_KEPT_FOR_NO_LOG else REDACTED_BY_LITELLM
            for field, value in provider_request.items()
        },
        **(
            {
                "extra_body": {
                    field: value if field in _PROVIDER_REQUEST_FIELDS_KEPT_FOR_NO_LOG else REDACTED_BY_LITELLM
                    for field, value in extra_body.items()
                }
            }
            if extra_body is not None
            else {}
        ),
    }


def _no_log_request_redactions(model_call_details: Mapping[str, object]) -> Mapping[str, object]:
    """The raw provider request and response of a ``"no-log": true`` request that ``no_log_mode: redact`` logs."""
    if not is_redacted_no_log_call(model_call_details.get("litellm_params")):
        return {}
    additional_args: Final = _as_mapping(model_call_details.get("additional_args"))
    provider_request: Final = (additional_args or {}).get("complete_input_dict")
    raw_request: Final = _as_mapping(model_call_details.get("raw_request_typed_dict"))
    raw_request_body: Final = (raw_request or {}).get("raw_request_body")
    return {
        **(
            {"original_response": REDACTED_BY_LITELLM}
            if model_call_details.get("original_response") is not None
            else {}
        ),
        **(
            {
                "additional_args": {
                    **additional_args,
                    **(
                        {"complete_input_dict": _provider_request_without_content(_as_mapping(provider_request) or {})}
                        if provider_request is not None
                        else {}
                    ),
                    **({"request_str": REDACTED_BY_LITELLM} if additional_args.get("request_str") is not None else {}),
                }
            }
            if additional_args is not None
            else {}
        ),
        **(
            {
                "raw_request_typed_dict": {
                    **raw_request,
                    "raw_request_body": _provider_request_without_content(_as_mapping(raw_request_body) or {}),
                }
            }
            if raw_request is not None and raw_request_body is not None
            else {}
        ),
    }


def redacts_no_log_request(request: Mapping[str, object] | None) -> bool:
    """Whether ``no_log_mode: redact`` turns this ``"no-log": true`` client request into message redaction."""
    return (
        litellm.no_log_mode == "redact"
        and not litellm.global_disable_no_log_param
        and request is not None
        and request.get("no-log") is True
    )


def is_redacted_no_log_call(fields: object) -> bool:
    """Whether this proxy call is a ``"no-log": true`` request that ``no_log_mode: redact`` logs redacted.

    ``fields`` is the proxy's request data or a call's ``litellm_params``. Both keep the client's request body,
    with its own ``no-log`` value, under ``proxy_server_request``.
    """
    proxy_server_request: Final = as_str_mapping((as_str_mapping(fields) or {}).get("proxy_server_request"))
    return redacts_no_log_request(as_str_mapping((proxy_server_request or {}).get("body")))


def litellm_params_with_redacted_request_body(params: Mapping[str, object]) -> Mapping[str, object]:
    """Copy of ``litellm_params`` whose ``proxy_server_request`` body is redacted like a logged call's."""
    request: Final = as_str_mapping(params.get("proxy_server_request"))
    if request is None:
        return params
    return {**params, "proxy_server_request": _redacted_proxy_server_request(request, redact_body=True)}


def should_redact_message_logging(model_call_details: dict) -> bool:
    """
    Determine if message logging should be redacted.

    Priority order:
    1. Dynamic parameter (turn_off_message_logging in request)
    2. Headers (litellm-disable-message-redaction / litellm-enable-message-redaction)
    3. Global setting (litellm.turn_off_message_logging)
    """
    litellm_params: Final = model_call_details.get("litellm_params", {})

    metadata_field: Final = get_metadata_variable_name_from_kwargs(litellm_params)
    metadata = litellm_params.get(metadata_field, {})
    if not isinstance(metadata, dict):
        # Fall back: litellm_metadata was None, try metadata
        metadata = litellm_params.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    # Get headers from the metadata
    request_headers: Final = metadata.get("headers", {})

    # Check for headers that explicitly control redaction
    if request_headers and bool(request_headers.get("litellm-disable-message-redaction", False)):
        # User explicitly disabled redaction via header
        return False

    is_redaction_enabled_via_header = False
    for header in MESSAGE_REDACTION_ENABLE_HEADERS:
        if bool(request_headers.get(header, False)):
            is_redaction_enabled_via_header = True
            break

    # Priority 1: Check dynamic parameter first (if explicitly set)
    dynamic_turn_off: Final = _get_turn_off_message_logging_from_dynamic_params(model_call_details)
    if dynamic_turn_off is not None:
        # Dynamic parameter is explicitly set, use it
        return dynamic_turn_off

    # Priority 2: Check if header explicitly enables redaction
    if is_redaction_enabled_via_header:
        return True

    # Priority 3: Fall back to global setting
    return litellm.turn_off_message_logging is True


def mcp_tool_log_settings(request_log: object) -> Mapping[str, bool]:
    """How a tool call's log follows the request that ran it, and a failed call's spend row the call's own log.

    Opting out of global redaction only keeps the tool's arguments, the rest of its log stays redacted. The gateway
    puts the request's headers in litellm_metadata on the APIs where metadata is the client's own, else in metadata,
    where a guardrail can add a litellm_metadata without them."""
    details: Final = _as_mapping(attribute_or_none(request_log, "model_call_details")) or {}
    params: Final = _as_mapping(details.get("litellm_params")) or {}
    litellm_metadata: Final = _as_mapping(params.get("litellm_metadata")) or {}
    metadata: Final = litellm_metadata if "headers" in litellm_metadata else _as_mapping(params.get("metadata")) or {}
    headers: Final = {**(_as_mapping(metadata.get("headers")) or {})}
    redacts: Final = should_redact_message_logging({**details, "litellm_params": {"metadata": {"headers": headers}}})
    if litellm.turn_off_message_logging is not True:
        return {"turn_off_message_logging": True} if redacts else {}
    keeps_arguments: Final = keeps_mcp_tool_arguments(
        attribute_or_none(request_log, "standard_callback_dynamic_params")
    )
    return {KEEP_MCP_TOOL_ARGUMENTS: True} if keeps_arguments or not redacts else {}


def redact_message_input_output_from_logging(
    model_call_details: dict, result: object, input: object | None = None
) -> object:
    """
    Removes messages, prompts, input, response from logging. This modifies the data in-place
    only redacts when litellm.turn_off_message_logging == True
    """
    if should_redact_message_logging(model_call_details):
        return perform_redaction(model_call_details, result)
    return result


def _get_turn_off_message_logging_from_dynamic_params(
    model_call_details: dict,
) -> bool | None:
    """
    gets the value of `turn_off_message_logging` from the dynamic params, if it exists.

    handles boolean and string values of `turn_off_message_logging`
    """
    standard_callback_dynamic_params: Final[StandardCallbackDynamicParams | None] = model_call_details.get(
        "standard_callback_dynamic_params", None
    )
    if standard_callback_dynamic_params:
        _turn_off_message_logging: Final = standard_callback_dynamic_params.get("turn_off_message_logging")
        if isinstance(_turn_off_message_logging, bool):
            return _turn_off_message_logging
        elif isinstance(_turn_off_message_logging, str):
            return str_to_bool(_turn_off_message_logging)
    return None


def redact_user_api_key_info(metadata: dict) -> dict[str, object]:
    """
    removes any user_api_key_info before passing to logging object, if flag set

    Usage:

    SDK
    ```python
    litellm.redact_user_api_key_info = True
    ```

    PROXY:
    ```yaml
    litellm_settings:
        redact_user_api_key_info: true
    ```
    """
    if litellm.redact_user_api_key_info is not True:
        return metadata

    new_metadata: Final = {}
    for k, v in metadata.items():
        if isinstance(k, str) and k.startswith("user_api_key"):
            pass
        else:
            new_metadata[k] = v

    return new_metadata
