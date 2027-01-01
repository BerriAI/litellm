import asyncio
import json
import re
import time
import traceback
from bisect import bisect_left
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from itertools import accumulate, chain, groupby
from types import MappingProxyType
from typing import Final, Literal, NoReturn, Protocol, TypeAlias, cast

from pydantic import ConfigDict, TypeAdapter, ValidationError, with_config
from typing_extensions import ReadOnly, TypedDict

import litellm
from litellm._logging import verbose_logger
from litellm.constants import (
    LITELLM_MODEL_PREFIX_HIDDEN_PARAM,
    NESTED_PROVIDER_FIELDS_HIDDEN_PARAM,
    RESPONSE_FORMAT_TOOL_NAME,
    RESPONSE_LEVEL_FIELDS_HIDDEN_PARAM,
    STREAM_CHUNK_CHOICE_FIELDS,
    STREAM_FINISH_CHOICE_FIELDS,
    STREAM_USAGE_METRICS_FIELD,
    VLLM_CHOICE_FIELDS,
    VLLM_STREAM_PROMPT_FIELDS,
)
from litellm.litellm_core_utils.core_helpers import iter_items, json_contains, require_attributes, subscript
from litellm.litellm_core_utils.hidden_params import (
    get_hidden_params,
    set_extra_attribute,
    set_hidden_param,
    set_hidden_params,
)
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    extract_reasoning_content,
)
from litellm.llms.ollama.common_utils import OllamaResponseIdNormalizer
from litellm.types.llms.databricks import DatabricksTool
from litellm.types.llms.openai import (
    ChatCompletionAnnotation,
    ChatCompletionThinkingBlock,
    ImageURLListItem,
    OpenAIModerationResponse,
)
from litellm.types.rerank import provider_usage_or_none
from litellm.types.utils import (
    ChatCompletionDeltaToolCall,
    ChatCompletionMessageCustomToolCall,
    ChatCompletionMessageToolCall,
    ChatCompletionRedactedThinkingBlock,
    ChoiceLogprobs,
    Choices,
    CompletionTokensDetailsWrapper,
    Delta,
    EmbeddingResponse,
    Function,
    HiddenParams,
    ImageResponse,
    Message,
    ModelResponse,
    ModelResponseStream,
    PromptTokensDetailsWrapper,
    RerankResponse,
    StreamingChoices,
    TextChoices,
    TextCompletionResponse,
    TranscriptionResponse,
    TranscriptionUsageDurationObject,
    TranscriptionUsageTokensObject,
    Usage,
    chat_completion_tool_call_from_dict,
)
from litellm.types.utils import Logprobs as TextCompletionLogprobs

from .get_headers import get_response_headers

_MESSAGE_FIELDS: Final[frozenset[str]] = frozenset(Message.model_fields.keys())
_CHOICES_FIELDS: Final[frozenset[str]] = frozenset(Choices.model_fields.keys())
_MODEL_RESPONSE_FIELDS: Final[frozenset[str]] = frozenset(ModelResponse.model_fields.keys()) | {"usage"}
_NOT_REPLAYED_AS_RESPONSE_FIELDS: Final[frozenset[str]] = _MODEL_RESPONSE_FIELDS | {
    *VLLM_STREAM_PROMPT_FIELDS,
    "provider_specific_fields",
    STREAM_USAGE_METRICS_FIELD,
}


_ANNOTATION_ENTRIES: Final = TypeAdapter(tuple[object, ...])

JsonArrayOrScalar: TypeAlias = list[object] | str | int | float
DecodedJson: TypeAlias = dict[str, object] | JsonArrayOrScalar | None


class JsonResponse(Protocol):
    def json(self) -> DecodedJson: ...


def decoded_json(response: JsonResponse) -> DecodedJson:
    return response.json()


def _raise_missing_attribute(value: object, name: str) -> NoReturn:
    require_attributes(value, object, name)
    raise AttributeError(f"{type(value).__name__!r} object has no attribute {name!r}")


def _raise_unsubscriptable(value: object, key: str) -> NoReturn:
    subscript(value, key)
    raise TypeError(f"{type(value).__name__!r} object is not subscriptable")


def _raise_on_present_keys(value: object, keys: Iterable[str]) -> None:
    for key in keys:
        if json_contains(value, key):
            _raise_unsubscriptable(value, key)


def _raise_invalid_rerank_fields(value: object) -> NoReturn:
    _RERANK_RESPONSE_FIELDS.validate_python(value)
    raise TypeError(f"{type(value).__name__!r} object is not a mapping")


class _ImageResponseFields(TypedDict, total=False, extra_items=object):
    pass


def _image_response_from_fields(fields: Mapping[str, object]) -> ImageResponse:
    return ImageResponse(**_ImageResponseFields(**fields))


def _is_provider_specific_annotation(annotation: object) -> bool:
    match annotation:
        case {"type": "url_citation"}:
            return False
        case {"type": _}:
            return True
        case _:
            return False


def _annotation_entries(annotations: object) -> tuple[object, ...]:
    return _ANNOTATION_ENTRIES.validate_python(annotations) if isinstance(annotations, list) else ()


def partition_annotations(annotations: object) -> tuple[object, tuple[object, ...]]:
    entries: Final = _annotation_entries(annotations)
    others: Final = tuple(annotation for annotation in entries if _is_provider_specific_annotation(annotation))
    if not others:
        return annotations, ()
    return [annotation for annotation in entries if not _is_provider_specific_annotation(annotation)] or None, others


def _normalize_images_for_message(
    images: list[dict[str, object]] | None,
) -> list[ImageURLListItem] | None:
    """
    Ensure each image has an 'index' field, as required by ImageURLListItem.
    Some providers (e.g. OpenRouter) return images without index.
    """
    if not images:
        return cast(list[ImageURLListItem] | None, images)
    normalized: Final[list[ImageURLListItem]] = []
    for i, img in enumerate(images):
        if isinstance(img, dict) and "index" not in img:
            normalized.append(cast(ImageURLListItem, {**img, "index": i}))
        else:
            normalized.append(cast(ImageURLListItem, img))
    return normalized


def safe_convert_created_field(created_value: object) -> int:
    """
    Safely convert a 'created' field value to an integer.

    Some providers (like SambaNova) return the 'created' field as a float
    (Unix timestamp with fractional seconds), but LiteLLM expects an integer.

    Args:
        created_value: The value from response_object["created"]

    Returns:
        int: Unix timestamp as integer
    """
    if created_value is None:
        return int(time.time())
    elif isinstance(created_value, int):
        return created_value
    elif isinstance(created_value, float):
        return int(created_value)
    else:
        try:
            return int(float(cast(float | str, created_value)))
        except (ValueError, TypeError):
            return int(time.time())


_safe_convert_created_field = safe_convert_created_field


def convert_tool_call_to_json_mode(
    tool_calls: list[ChatCompletionMessageToolCall],
    convert_tool_call_to_json_mode: bool,
) -> tuple[Message | None, str | None]:
    if should_convert_tool_call_to_json_mode(
        tool_calls=tool_calls,
        convert_tool_call_to_json_mode=convert_tool_call_to_json_mode,
    ):
        # to support 'json_schema' logic on older models
        json_mode_content_str: Final[str | None] = tool_calls[0]["function"].get("arguments")
        if json_mode_content_str is not None:
            message: Final = litellm.Message(content=json_mode_content_str)
            finish_reason: Final = "stop"
            return message, finish_reason
    return None, None


# Whitespace-preserving word splitter used by the cache-hit replay generators.
# Each match is any leading whitespace plus a non-whitespace run plus any
# trailing whitespace, so concatenating the matches losslessly reconstructs
# the original string (including content that starts with whitespace).
_REPLAY_CONTENT_SLICE_RE: Final = re.compile(r"\s*\S+\s*", re.UNICODE)


def _split_assembled_content_for_replay(content: str | None) -> list[str]:
    """
    Slice an assembled cached completion's ``content`` into word-shaped pieces
    for cadence-preserving streaming replay. The split is lossless:
    ``"".join(_split_assembled_content_for_replay(s)) == s`` for every
    non-empty ``s``. Returns ``[]`` for ``None`` / empty / all-whitespace
    content.
    """
    if not content or content.isspace():
        # isspace() guard: on all-whitespace content the regex backtracks
        # quadratically before returning no matches.
        return []
    return _REPLAY_CONTENT_SLICE_RE.findall(content)


def _drop_choice_fields(choice: StreamingChoices, fields: Iterable[str]) -> None:
    for name in fields:
        if hasattr(choice, name):
            delattr(choice, name)


def _vllm_choice_fields(choice: Mapping[str, object]) -> Mapping[str, object]:
    cached_fields: Final = _choice_provider_specific_fields(choice)
    return MappingProxyType(
        {
            field: choice[field] if field in choice else cached_fields[field]
            for field in VLLM_CHOICE_FIELDS
            if field in choice or field in cached_fields
        }
    )


def _choice_provider_specific_fields(choice: Mapping[str, object]) -> Mapping[str, object]:
    fields: Final = choice.get("provider_specific_fields")
    return _FIELD_MAP.validate_python(fields) if isinstance(fields, dict) else MappingProxyType({})


_REPLAY_REASONING_FIELDS: Final = frozenset({"reasoning_content", "thinking_blocks", "reasoning_items"})
_REPLAY_LEAD_FIELDS: Final = _REPLAY_REASONING_FIELDS | {"role", "provider_specific_fields"}
_REPLAY_TOOL_FIELDS: Final = frozenset({"tool_calls", "function_call"})
_REPLAY_TEXT_FIELDS: Final = frozenset({"content", "annotations"})


def _fields_in(fields: Mapping[str, object], keys: frozenset[str]) -> dict[str, object]:
    return {key: value for key, value in fields.items() if key in keys}


def _content_pieces(content: str | None) -> tuple[str, ...]:
    return tuple(_split_assembled_content_for_replay(content)) or ((content,) if content else ())


def _pieces_in_phase(text: str, phase: Mapping[str, object]) -> Iterator[tuple[str, Mapping[str, object]]]:
    return ((piece, phase) for piece in _content_pieces(text))


_NO_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class _ReplayChunk:
    delta: Delta
    provider_specific_fields: Mapping[str, object] = field(default_factory=lambda: _NO_FIELDS)


def _replay_pieces(
    content: str | None, provider_specific_fields: object
) -> tuple[tuple[str, Mapping[str, object]], ...]:
    from litellm.completion_extras.litellm_responses_transformation.history import PHASE_FIELD, phased_message_texts

    messages: Final = phased_message_texts(provider_specific_fields, content) if content else ()
    if not messages:
        return tuple(_pieces_in_phase(content or "", _NO_FIELDS))
    return tuple(
        chain.from_iterable(
            _pieces_in_phase(text, MappingProxyType({PHASE_FIELD: phase}) if phase is not None else _NO_FIELDS)
            for text, phase in messages
        )
    )


def _replay_chunks(delta: Delta) -> tuple[_ReplayChunk, ...]:
    fields: Final[dict[str, object]] = delta.model_dump(exclude_none=True)
    lead: Final = _fields_in(fields, _REPLAY_LEAD_FIELDS) if _REPLAY_REASONING_FIELDS.intersection(fields) else {}
    pieces: Final = _replay_pieces(delta.content, fields.get("provider_specific_fields"))
    if not pieces and not lead:
        return (_ReplayChunk(delta),)
    if not pieces:
        held_back: Final = lead.keys() | {"content"}
        rest: Final = {key: value for key, value in fields.items() if key not in held_back}
        return (_ReplayChunk(Delta.model_validate(lead)),) + (
            (_ReplayChunk(Delta.model_validate(rest)),) if rest else ()
        )
    tools: Final = _fields_in(fields, _REPLAY_TOOL_FIELDS)
    annotations: Final = _fields_in(fields, frozenset({"annotations"}))
    moved: Final = lead.keys() | _REPLAY_TOOL_FIELDS | _REPLAY_TEXT_FIELDS
    first_slice: Final = {key: value for key, value in fields.items() if key not in moved}
    last_index: Final = len(pieces) - 1
    return (
        ((_ReplayChunk(Delta.model_validate(lead)),) if lead else ())
        + tuple(
            _ReplayChunk(
                Delta.model_validate(
                    {
                        **(first_slice if index == 0 else {}),
                        "content": piece,
                        **(annotations if index == last_index else {}),
                    }
                ),
                phase,
            )
            for index, (piece, phase) in enumerate(pieces)
        )
        + ((_ReplayChunk(Delta.model_validate(tools)),) if tools else ())
    )


def _cached_prompt_fields(cached: "_CachedPromptFields") -> Mapping[str, object]:
    return MappingProxyType({field: value for field, value in cached.items() if value is not None})


def _replay_frame(
    response: ModelResponseStream,
    chunk: _ReplayChunk,
    finish_reason: str | None,
    keeps_choice_metadata: bool,
    prompt_fields: Mapping[str, object] = _NO_FIELDS,
    logprobs: object = None,
) -> ModelResponseStream:
    frame: Final = response.model_copy(deep=True, update=dict(prompt_fields))
    choice: Final = frame.choices[0]
    choice.delta = chunk.delta
    choice.finish_reason = finish_reason
    if chunk.provider_specific_fields:
        frame.provider_specific_fields = {**(frame.provider_specific_fields or {}), **chunk.provider_specific_fields}
    set_extra_attribute(choice, "logprobs", logprobs)
    if not keeps_choice_metadata:
        _drop_choice_fields(choice, ("enhancements", *STREAM_CHUNK_CHOICE_FIELDS))
    if finish_reason is None:
        _drop_choice_fields(choice, STREAM_FINISH_CHOICE_FIELDS)
    return frame


@dataclass(frozen=True, slots=True)
class _CachedResponseFields:
    own_provider_fields: Mapping[str, object]
    top_level: Mapping[str, object]


def _cached_response_fields(cached: Mapping[str, object]) -> _CachedResponseFields:
    own: Final = _cached_provider_specific_fields(_CACHED_MESSAGE_PROVIDER_FIELDS.validate_python(cached)) or {}
    return _CachedResponseFields(
        own_provider_fields=MappingProxyType({key: value for key, value in own.items() if value is not None}),
        top_level=MappingProxyType(
            {
                key: value
                for key, value in cached.items()
                if key not in _NOT_REPLAYED_AS_RESPONSE_FIELDS and value is not None
            }
        ),
    )


def _with_own_provider_fields(fields: Mapping[str, object], cached: _CachedResponseFields) -> Mapping[str, object]:
    own: Final = cached.own_provider_fields
    return {**fields, "provider_specific_fields": dict(own)} if own else fields


def _naming_fields(frame: ModelResponseStream, param: str, names: tuple[str, ...]) -> ModelResponseStream:
    if names:
        set_hidden_params(frame, {**(get_hidden_params(frame) or {}), param: names})
    return frame


def _logprobs_by_chunk(logprobs: object, texts: Sequence[str]) -> tuple[object, ...]:
    """Each token's logprobs ride the chunk that completes its text, as on a live stream, so a guardrail that
    stops the stream part way also stops the tokens. Logprobs that cannot be placed wait for the last text chunk."""
    with_text: Final = tuple(index for index, text in enumerate(texts) if text)
    if not with_text:
        return (logprobs,) + (None,) * (len(texts) - 1)
    entries: Final = (logprobs.content or ()) if isinstance(logprobs, ChoiceLogprobs) else ()
    if not isinstance(logprobs, ChoiceLogprobs) or not (entries or logprobs.refusal):
        return tuple(logprobs if index == with_text[0] else None for index in range(len(texts)))
    if logprobs.refusal or "".join(entry.token for entry in entries) != "".join(texts):
        return tuple(logprobs if index == with_text[-1] else None for index in range(len(texts)))
    text_ends: Final = tuple(accumulate(len(texts[index]) for index in with_text))
    token_ends: Final = accumulate(len(entry.token) for entry in entries)
    chunk_of: Final = tuple(with_text[bisect_left(text_ends, token_end)] for token_end in token_ends)
    placed: Final[Mapping[int, ChoiceLogprobs]] = {
        index: ChoiceLogprobs(content=[entries[position] for position in positions])
        for index, positions in groupby(range(len(entries)), key=chunk_of.__getitem__)
    }
    return tuple(placed.get(index) for index in range(len(texts)))


def _replay_frames(
    response: ModelResponseStream, prompt_fields: Mapping[str, object], response_fields: _CachedResponseFields
) -> Iterator[ModelResponseStream]:
    top_level: Final = response_fields.top_level
    response_level: Final = tuple(top_level)
    nested: Final = tuple(key for key in response_fields.own_provider_fields if key not in top_level)
    if len(response.choices) != 1:
        provider_fields: Final = {**response_fields.own_provider_fields, **top_level}
        yield _naming_fields(
            _naming_fields(
                response.model_copy(
                    update={
                        **prompt_fields,
                        **({"provider_specific_fields": provider_fields} if provider_fields else {}),
                    }
                ),
                RESPONSE_LEVEL_FIELDS_HIDDEN_PARAM,
                response_level,
            ),
            NESTED_PROVIDER_FIELDS_HIDDEN_PARAM,
            nested,
        )
        return
    usage: Final = getattr(response, "usage", None)
    if usage is not None:
        delattr(response, "usage")
    choice: Final = response.choices[0]
    chunks: Final = _replay_chunks(choice.delta)
    first_text: Final = next((index for index, chunk in enumerate(chunks) if chunk.delta.content), 0)
    logprobs: Final = _logprobs_by_chunk(
        getattr(choice, "logprobs", None), tuple(chunk.delta.content or "" for chunk in chunks)
    )
    # Each frame copies the response and gets its own logprobs, so the copies leave the whole list behind.
    without_logprobs: Final = response.model_copy(update={"choices": [choice.model_copy(update={"logprobs": None})]})
    for index, chunk in enumerate(chunks):
        yield _naming_fields(
            _replay_frame(
                without_logprobs,
                chunk,
                finish_reason=None,
                keeps_choice_metadata=index == first_text,
                prompt_fields=_with_own_provider_fields(prompt_fields, response_fields) if index == 0 else _NO_FIELDS,
                logprobs=logprobs[index],
            ),
            NESTED_PROVIDER_FIELDS_HIDDEN_PARAM,
            nested if index == 0 else (),
        )
    finish_frame: Final = _replay_frame(
        without_logprobs,
        _ReplayChunk(Delta(), top_level),
        finish_reason=choice.finish_reason,
        keeps_choice_metadata=False,
    )
    if usage is not None:
        setattr(finish_frame, "usage", usage)
    yield _naming_fields(finish_frame, RESPONSE_LEVEL_FIELDS_HIDDEN_PARAM, response_level)


def _first_replay_delta(message: Mapping[str, object]) -> Delta:
    return Delta.model_validate(
        {
            **message,
            "provider_specific_fields": _cached_provider_specific_fields(
                _CACHED_MESSAGE_PROVIDER_FIELDS.validate_python(message)
            ),
        }
    )


def _invalid_choices_message(response_object: Mapping[str, object]) -> str:
    raw_keys: Final = list(response_object.keys())
    if "choices" not in response_object:
        return f"LiteLLM: provider returned a response with no 'choices'. Raw keys: {raw_keys}"
    return (
        f"LiteLLM: provider returned 'choices' that is not a list ({type(response_object['choices']).__name__}). "
        f"Raw keys: {raw_keys}"
    )


async def convert_to_streaming_response_async(
    response_object: dict | None = None,
):
    """
    Asynchronously converts a response object to a streaming response.

    Args:
        response_object (Optional[dict]): The response object to be converted. Defaults to None.

    Raises:
        Exception: If the response object is None.

    Yields:
        ModelResponse: The converted streaming response object.

    Returns:
        None
    """
    if response_object is None:
        raise Exception("Error in response object format")

    model_response_object: Final = ModelResponseStream()

    if model_response_object is None:
        raise Exception("Error in response creating model response object")

    choice_list: Final[list[StreamingChoices]] = []

    if not isinstance(response_object.get("choices"), list):
        from litellm.exceptions import APIError

        raise APIError(
            status_code=500,
            message=_invalid_choices_message(response_object),
            llm_provider="",
            model="",
        )

    for idx, choice in enumerate(response_object["choices"]):
        if (
            choice["message"].get("tool_calls", None) is not None
            and isinstance(choice["message"]["tool_calls"], list)
            and len(choice["message"]["tool_calls"]) > 0
            and isinstance(choice["message"]["tool_calls"][0], dict)
        ):
            pydantic_tool_calls = []
            for index, t in enumerate(choice["message"]["tool_calls"]):
                if "index" not in t:
                    t["index"] = index
                pydantic_tool_calls.append(ChatCompletionDeltaToolCall(**t))
            choice["message"]["tool_calls"] = pydantic_tool_calls
        delta = _first_replay_delta(choice["message"])
        finish_reason = choice.get("finish_reason", None)

        if finish_reason is None:
            finish_reason = choice.get("finish_details")

        logprobs = choice.get("logprobs", None)

        choice = StreamingChoices(
            finish_reason=finish_reason, index=idx, delta=delta, logprobs=logprobs, **_vllm_choice_fields(choice)
        )
        choice_list.append(choice)

    model_response_object.choices = choice_list

    if "usage" in response_object and response_object["usage"] is not None:
        setattr(
            model_response_object,
            "usage",
            _replayed_usage(_CACHED_USAGE_DETAILS.validate_python(response_object["usage"])),
        )

    if "id" in response_object:
        model_response_object.id = response_object["id"]

    if "created" in response_object:
        model_response_object.created = safe_convert_created_field(response_object["created"])

    if "system_fingerprint" in response_object:
        model_response_object.system_fingerprint = response_object["system_fingerprint"]

    if "model" in response_object:
        model_response_object.model = response_object["model"]

    cached: Final = _FIELD_MAP.validate_python(response_object)
    for frame in _replay_frames(
        model_response_object,
        _cached_prompt_fields(_CACHED_PROMPT_FIELDS.validate_python(cached)),
        _cached_response_fields(cached),
    ):
        yield frame
        await asyncio.sleep(0)


def convert_to_streaming_response(
    response_object: dict | JsonArrayOrScalar | None = None,
) -> Generator[ModelResponseStream, None, None]:
    # used for yielding Cache hits when stream == True
    if response_object is None:
        raise Exception("Error in response object format")

    model_response_object: Final = ModelResponseStream()
    choice_list: Final[list[StreamingChoices]] = []

    if isinstance(response_object, (list, str, int, float)):
        _raise_missing_attribute(response_object, "get")

    if not isinstance(response_object.get("choices"), list):
        from litellm.exceptions import APIError

        raise APIError(
            status_code=500,
            message=_invalid_choices_message(response_object),
            llm_provider="",
            model="",
        )

    for idx, choice in enumerate(response_object["choices"]):
        delta = Delta(**choice["message"])
        finish_reason = choice.get("finish_reason", None)
        if finish_reason is None:
            # gpt-4 vision can return 'finish_reason' or 'finish_details'
            finish_reason = choice.get("finish_details")
        logprobs = choice.get("logprobs", None)
        enhancements = choice.get("enhancements", None)
        choice = StreamingChoices(
            finish_reason=finish_reason,
            index=idx,
            delta=delta,
            logprobs=logprobs,
            enhancements=enhancements,
            **_vllm_choice_fields(choice),
        )

        choice_list.append(choice)
    model_response_object.choices = choice_list

    if "usage" in response_object and response_object["usage"] is not None:
        setattr(
            model_response_object,
            "usage",
            _replayed_usage(_CACHED_USAGE_DETAILS.validate_python(response_object["usage"])),
        )

    if "id" in response_object:
        model_response_object.id = response_object["id"]

    if "created" in response_object:
        model_response_object.created = safe_convert_created_field(response_object["created"])

    if "system_fingerprint" in response_object:
        model_response_object.system_fingerprint = response_object["system_fingerprint"]

    if "model" in response_object:
        model_response_object.model = response_object["model"]

    cached: Final = _FIELD_MAP.validate_python(response_object)
    yield from _replay_frames(
        model_response_object,
        _cached_prompt_fields(_CACHED_PROMPT_FIELDS.validate_python(cached)),
        _cached_response_fields(cached),
    )


from collections import defaultdict


@with_config(ConfigDict(extra="allow", strict=True))
class _FakeToolUse(TypedDict):
    parameters: ReadOnly[object]
    recipient_name: ReadOnly[str]


@with_config(ConfigDict(extra="allow", strict=True))
class _ParallelToolUseArgs(TypedDict):
    tool_uses: ReadOnly[Sequence[_FakeToolUse]]


_PARALLEL_TOOL_USE_ARGS: Final = TypeAdapter(_ParallelToolUseArgs)
_DECODED_TOOL_ARGUMENTS: Final = TypeAdapter(object)


class _CachedMessageProviderFields(TypedDict, total=False):
    provider_specific_fields: ReadOnly[object]


class _CachedPromptFields(TypedDict, total=False):
    prompt_token_ids: ReadOnly[object]
    prompt_text: ReadOnly[object]


class _CachedUsageDetails(TypedDict, total=False):
    completion_tokens: ReadOnly[object]
    prompt_tokens: ReadOnly[object]
    total_tokens: ReadOnly[object]
    completion_tokens_details: ReadOnly[object]
    prompt_tokens_details: ReadOnly[object]
    cache_read_input_tokens: ReadOnly[object]
    cache_creation_input_tokens: ReadOnly[object]


class _PromptCacheTokenCounts(TypedDict, total=False):
    cache_read_input_tokens: ReadOnly[int]
    cache_creation_input_tokens: ReadOnly[int]


_CACHED_MESSAGE_PROVIDER_FIELDS: Final = TypeAdapter(_CachedMessageProviderFields)
_CACHED_PROMPT_FIELDS: Final = TypeAdapter(_CachedPromptFields)
_CACHED_USAGE_DETAILS: Final = TypeAdapter(_CachedUsageDetails)
_FIELD_MAP: Final = TypeAdapter(dict[str, object])
_RERANK_RESPONSE_FIELDS: Final[TypeAdapter[Mapping[object, object]]] = TypeAdapter(Mapping[object, object])
_COMPLETION_TOKENS_DETAILS: Final = TypeAdapter(CompletionTokensDetailsWrapper)
_PROMPT_TOKENS_DETAILS: Final = TypeAdapter(PromptTokensDetailsWrapper)
_PROMPT_CACHE_TOKEN_COUNTS: Final = TypeAdapter(_PromptCacheTokenCounts)
_TOKEN_COUNT: Final = TypeAdapter(int)
_PROMPT_CACHE_TOKEN_FIELDS: Final = ("cache_read_input_tokens", "cache_creation_input_tokens")


def _cached_provider_specific_fields(message: _CachedMessageProviderFields) -> Mapping[str, object] | None:
    fields: Final = message.get("provider_specific_fields")
    return _FIELD_MAP.validate_python(fields) if isinstance(fields, dict) else None


def _cached_completion_tokens_details(usage: _CachedUsageDetails) -> CompletionTokensDetailsWrapper | None:
    details: Final = usage.get("completion_tokens_details")
    if not isinstance(details, dict):
        return None
    try:
        return _COMPLETION_TOKENS_DETAILS.validate_python(details)
    except ValidationError:
        return None


def _cached_prompt_tokens_details(usage: _CachedUsageDetails) -> PromptTokensDetailsWrapper | None:
    details: Final = usage.get("prompt_tokens_details")
    if not isinstance(details, dict):
        return None
    try:
        return _PROMPT_TOKENS_DETAILS.validate_python(details)
    except ValidationError:
        return None


def _cached_token_count(count: object) -> int | None:
    try:
        return _TOKEN_COUNT.validate_python(count)
    except ValidationError:
        return None


def _cached_prompt_cache_token_counts(usage: _CachedUsageDetails) -> _PromptCacheTokenCounts:
    return _PROMPT_CACHE_TOKEN_COUNTS.validate_python(
        {
            field: count
            for field in _PROMPT_CACHE_TOKEN_FIELDS
            if (count := _cached_token_count(usage.get(field))) is not None
        }
    )


def _replayed_usage(usage: _CachedUsageDetails) -> Usage:
    return Usage(
        completion_tokens=_cached_token_count(usage.get("completion_tokens")) or 0,
        prompt_tokens=_cached_token_count(usage.get("prompt_tokens")) or 0,
        total_tokens=_cached_token_count(usage.get("total_tokens")) or 0,
        completion_tokens_details=_cached_completion_tokens_details(usage),
        prompt_tokens_details=_cached_prompt_tokens_details(usage),
        **_cached_prompt_cache_token_counts(usage),
    )


def handle_invalid_parallel_tool_calls(
    tool_calls: list[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall],
) -> list[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall] | None:
    """
    Handle hallucinated parallel tool call from openai - https://community.openai.com/t/model-tries-to-call-unknown-function-multi-tool-use-parallel/490653

    Code modified from: https://github.com/phdowling/openai_multi_tool_use_parallel_patch/blob/main/openai_multi_tool_use_parallel_patch.py
    """

    if tool_calls is None:
        return
    try:
        replacements: Final[dict[int, list[ChatCompletionMessageToolCall]]] = defaultdict(list)
        for i, tool_call in enumerate(tool_calls):
            if isinstance(tool_call, ChatCompletionMessageCustomToolCall):
                continue
            current_function = tool_call.function.name
            function_args = _DECODED_TOOL_ARGUMENTS.validate_python(json.loads(tool_call.function.arguments))
            if current_function == "multi_tool_use.parallel":
                verbose_logger.debug("OpenAI did a weird pseudo-multi-tool-use call, fixing call structure..")
                for _fake_i, _fake_tool_use in enumerate(
                    _PARALLEL_TOOL_USE_ARGS.validate_python(function_args)["tool_uses"]
                ):
                    _function_args = _fake_tool_use["parameters"]
                    _current_function = _fake_tool_use["recipient_name"]
                    _current_function = _current_function.removeprefix("functions.")

                    fixed_tc = ChatCompletionMessageToolCall(
                        id=f"{tool_call.id}_{_fake_i}",
                        type="function",
                        function=Function(name=_current_function, arguments=json.dumps(_function_args)),
                    )
                    replacements[i].append(fixed_tc)

        shift = 0
        for i, replacement in replacements.items():
            tool_calls[:] = tool_calls[: i + shift] + replacement + tool_calls[i + shift + 1 :]
            shift += len(replacement) - 1

        return tool_calls
    except json.JSONDecodeError:
        # if there is a JSONDecodeError, return the original tool_calls
        return tool_calls


_handle_invalid_parallel_tool_calls = handle_invalid_parallel_tool_calls


class LiteLLMResponseObjectHandler:
    @staticmethod
    def convert_to_image_response(
        response_object: dict,
        model_response_object: ImageResponse | None = None,
        hidden_params: Mapping[str, object] | None = None,
    ) -> ImageResponse:
        response_object.update({"hidden_params": hidden_params})

        # Handle gpt-image-1 usage field with None values
        if "usage" in response_object and response_object["usage"] is not None:
            usage: Final = response_object["usage"]
            # Check if usage fields are None and provide defaults
            if usage.get("input_tokens") is None:
                usage["input_tokens"] = 0
            if usage.get("output_tokens") is None:
                usage["output_tokens"] = 0
            if usage.get("total_tokens") is None:
                usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
            if usage.get("input_tokens_details") is None:
                usage["input_tokens_details"] = {
                    "image_tokens": 0,
                    "text_tokens": 0,
                }

            # Map Responses API naming to Chat Completions API naming for cost calculator
            if usage.get("prompt_tokens") is None:
                usage["prompt_tokens"] = usage.get("input_tokens", 0)
            if usage.get("completion_tokens") is None:
                usage["completion_tokens"] = usage.get("output_tokens", 0)

            # Convert dicts to wrapper objects so getattr() works in cost calculation
            if isinstance(usage.get("input_tokens_details"), dict):
                usage["prompt_tokens_details"] = PromptTokensDetailsWrapper(**usage["input_tokens_details"])
            if isinstance(usage.get("output_tokens_details"), dict):
                usage["completion_tokens_details"] = CompletionTokensDetailsWrapper(**usage["output_tokens_details"])

        if model_response_object is None:
            model_response_object = ImageResponse(**response_object)
            return model_response_object
        else:
            model_response_dict: Final = model_response_object.model_dump()

            model_response_dict.update(response_object)
            model_response_object = _image_response_from_fields(model_response_dict)
            return model_response_object

    @staticmethod
    def convert_to_moderation_response(
        response_object: dict,
    ) -> OpenAIModerationResponse:
        return OpenAIModerationResponse(**response_object)

    @staticmethod
    def convert_chat_to_text_completion(
        response: ModelResponse,
        text_completion_response: TextCompletionResponse,
        custom_llm_provider: str | None = None,
    ) -> TextCompletionResponse:
        """
        Converts a chat completion response to a text completion response format.

        Note: This is used for huggingface. For OpenAI / Azure Text the providers files directly return TextCompletionResponse which we then send to user

        Args:
            response (ModelResponse): The chat completion response to convert

        Returns:
            TextCompletionResponse: The converted text completion response

        Example:
            chat_response = completion(model="gpt-3.5-turbo", messages=[{"role": "user", "content": "Hi"}])
            text_response = convert_chat_to_text_completion(chat_response)
        """
        transformed_logprobs: Final = (
            LiteLLMResponseObjectHandler._convert_provider_response_logprobs_to_text_completion_logprobs(
                response=response,
                custom_llm_provider=custom_llm_provider,
            )
        )

        text_completion_response["id"] = response.get("id", None)
        text_completion_response["object"] = "text_completion"
        text_completion_response["created"] = response.get("created", None)
        text_completion_response["model"] = response.get("model", None)
        choices_list: Final[list[TextChoices]] = []

        # Convert each choice to TextChoices
        for choice in iter_items(subscript(response, "choices")):
            text_choices = TextChoices()
            text_choices["text"] = subscript(subscript(choice, "message"), "content")
            text_choices["index"] = subscript(choice, "index")
            text_choices["logprobs"] = transformed_logprobs
            text_choices["finish_reason"] = subscript(choice, "finish_reason")
            choices_list.append(text_choices)

        text_completion_response["choices"] = choices_list
        text_completion_response["usage"] = response.get("usage", None)
        response_hidden_params: Final = get_hidden_params(response) or {}
        generated_audio_outputs: Final = sum(
            1
            for choice in iter_items(subscript(response, "choices"))
            if getattr(subscript(choice, "message"), "audio", None) is not None
        )
        text_completion_response.hidden_params = HiddenParams.model_validate(
            {**response_hidden_params, "generated_audio_outputs": generated_audio_outputs}
            if generated_audio_outputs
            else response_hidden_params
        )
        return text_completion_response

    @staticmethod
    def _convert_provider_response_logprobs_to_text_completion_logprobs(
        response: ModelResponse,
        custom_llm_provider: str | None = None,
    ) -> TextCompletionLogprobs | None:
        """
        Convert logprobs from provider to OpenAI.Completion() format

        Only supported for HF TGI models
        """
        transformed_logprobs: Final[TextCompletionLogprobs | None] = None

        return transformed_logprobs


def should_convert_tool_call_to_json_mode(
    tool_calls: (
        Sequence[ChatCompletionMessageToolCall | ChatCompletionMessageCustomToolCall] | Sequence[DatabricksTool] | None
    ) = None,
    convert_tool_call_to_json_mode: bool | None = None,
) -> bool:
    """
    Determine if tool calls should be converted to JSON mode
    """
    if convert_tool_call_to_json_mode and tool_calls is not None and len(tool_calls) == 1:
        function: Final = tool_calls[0].get("function")
        return function is not None and subscript(function, "name") == RESPONSE_FORMAT_TOOL_NAME
    return False


_should_convert_tool_call_to_json_mode = should_convert_tool_call_to_json_mode


def _transcription_optional_keys(hidden_params: Mapping[str, object]) -> tuple[str, ...]:
    cache_hit_keys: Final = ("request_id", "truncated") if hidden_params.get("cache_hit") is True else ()
    return ("language", "task", "duration", "words", "segments", *cache_hit_keys)


def convert_to_model_response_object(
    response_object: dict | JsonArrayOrScalar | None = None,
    model_response_object: ModelResponse
    | EmbeddingResponse
    | ImageResponse
    | TranscriptionResponse
    | RerankResponse
    | None = None,
    response_type: Literal[
        "completion", "embedding", "image_generation", "audio_transcription", "rerank"
    ] = "completion",
    stream: object = False,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    hidden_params: dict | None = None,
    _response_headers: dict | None = None,
    convert_tool_call_to_json_mode: bool | None = None,  # used for supporting 'json_schema' on older models
    *,
    preserve_stored_finish_reason: bool = False,
):
    additional_headers = get_response_headers(_response_headers)

    if hidden_params is None:
        hidden_params = {}

    # Preserve existing additional_headers if they contain important provider headers
    # For responses API, additional_headers may already be set with LLM provider headers
    existing_additional_headers: Final = hidden_params.get("additional_headers", {})
    if existing_additional_headers and _response_headers is None:
        # Keep existing headers when _response_headers is None (responses API case)
        additional_headers = existing_additional_headers
    else:
        # Merge new headers with existing ones
        if existing_additional_headers:
            additional_headers.update(existing_additional_headers)

    hidden_params["additional_headers"] = additional_headers

    ### CHECK IF ERROR IN RESPONSE ### - openrouter returns these in the dictionary
    # Some OpenAI-compatible providers (e.g., Apertis) return empty error objects
    # even on success. Only raise if the error contains meaningful data.
    if isinstance(response_object, (list, str, int, float)):
        _raise_on_present_keys(response_object, ("error",))
    elif response_object is not None and "error" in response_object and response_object["error"] is not None:
        error_obj: Final = response_object["error"]
        has_meaningful_error = False

        if isinstance(error_obj, dict):
            # Check if error dict has non-empty message or non-null code
            error_message: Final = error_obj.get("message", "")
            error_code: Final = error_obj.get("code")
            has_meaningful_error = bool(error_message) or error_code is not None
        elif isinstance(error_obj, str):
            # String error is meaningful if non-empty
            has_meaningful_error = bool(error_obj)
        else:
            # Any other truthy value is considered meaningful
            has_meaningful_error = True

        if has_meaningful_error:
            error_args: Final = {"status_code": 422, "message": "Error in response object"}
            if isinstance(error_obj, dict):
                if "code" in error_obj:
                    error_args["status_code"] = error_obj["code"]
                if "message" in error_obj:
                    if isinstance(error_obj["message"], dict):
                        message_str = json.dumps(error_obj["message"])
                    else:
                        message_str = str(error_obj["message"])
                    error_args["message"] = message_str
            raised_exception: Final = Exception()
            setattr(raised_exception, "status_code", error_args["status_code"])
            setattr(raised_exception, "message", error_args["message"])
            raise raised_exception

    try:
        if response_type == "completion" and (
            model_response_object is None or isinstance(model_response_object, ModelResponse)
        ):
            if response_object is None or model_response_object is None:
                raise Exception("Error in response object format")
            if stream is True:
                # for returning cached responses, we need to yield a generator
                return convert_to_streaming_response(response_object=response_object)
            choice_list: Final[list[Choices]] = []

            if isinstance(response_object, (list, str, int, float)):
                _raise_missing_attribute(response_object, "get")

            if not isinstance(response_object.get("choices"), list):
                from litellm.exceptions import APIError

                raise APIError(
                    status_code=500,
                    message=_invalid_choices_message(response_object),
                    llm_provider="",
                    model="",
                )

            for idx, choice in enumerate(response_object["choices"]):
                ## HANDLE JSON MODE - anthropic returns single function call]
                tool_calls = choice["message"].get("tool_calls", None)
                if tool_calls is not None:
                    _openai_tool_calls = []
                    for _tc in tool_calls:
                        _openai_tc = chat_completion_tool_call_from_dict(_tc)
                        _openai_tool_calls.append(_openai_tc)
                    fixed_tool_calls = handle_invalid_parallel_tool_calls(_openai_tool_calls)

                    if fixed_tool_calls is not None:
                        tool_calls = fixed_tool_calls

                message: Message | None = None
                finish_reason: str | None = None
                if tool_calls is not None and should_convert_tool_call_to_json_mode(
                    tool_calls=tool_calls,
                    convert_tool_call_to_json_mode=convert_tool_call_to_json_mode,
                ):
                    # to support 'json_schema' logic on older models
                    json_mode_content_str: str | None = tool_calls[0]["function"].get("arguments")
                    if json_mode_content_str is not None:
                        message = litellm.Message(content=json_mode_content_str)
                        finish_reason = "stop"
                if message is None:
                    # Preserve provider_specific_fields if already present
                    # in the response (e.g. from proxy passthrough)
                    provider_specific_fields = dict(choice["message"].get("provider_specific_fields", None) or {})
                    for f in choice["message"].keys() - _MESSAGE_FIELDS:
                        provider_specific_fields[f] = choice["message"][f]
                    annotations, other_annotations = partition_annotations(choice["message"].get("annotations", None))
                    if other_annotations:
                        provider_specific_fields["annotations"] = list(other_annotations)

                    # Handle reasoning models that display `reasoning_content` within `content`
                    reasoning_content, content = extract_reasoning_content(choice["message"])

                    # Handle thinking models that display `thinking_blocks` within `content`
                    thinking_blocks: list[ChatCompletionThinkingBlock | ChatCompletionRedactedThinkingBlock] | None = (
                        None
                    )
                    if "thinking_blocks" in choice["message"]:
                        thinking_blocks = choice["message"]["thinking_blocks"]
                        provider_specific_fields["thinking_blocks"] = thinking_blocks

                    message = Message(
                        content=content,
                        role=choice["message"].get("role") or "assistant",
                        function_call=choice["message"].get("function_call", None),
                        tool_calls=tool_calls,
                        audio=choice["message"].get("audio", None),
                        provider_specific_fields=provider_specific_fields,
                        reasoning_content=reasoning_content,
                        thinking_blocks=thinking_blocks,
                        reasoning_items=choice["message"].get("reasoning_items", None),
                        annotations=cast(  # cast-ok: provider annotation dicts pass through whole, keeping keys such as url_citation.content
                            list[ChatCompletionAnnotation] | None, annotations
                        ),
                        images=_normalize_images_for_message(choice["message"].get("images", None)),
                    )
                    finish_reason = choice.get("finish_reason", None)
                if "refusal" in choice["message"]:
                    message.refusal = choice["message"]["refusal"]
                if finish_reason is None:
                    # gpt-4 vision can return 'finish_reason' or 'finish_details'
                    finish_reason = choice.get("finish_details") or "stop"
                    if finish_reason == "stop" and message.tool_calls:
                        finish_reason = "tool_calls"
                elif not preserve_stored_finish_reason and finish_reason == "stop" and message.tool_calls:
                    finish_reason = "tool_calls"

                ## PROVIDER SPECIFIC FIELDS ##
                provider_specific_fields = {f: choice[f] for f in choice.keys() - _CHOICES_FIELDS}
                logprobs = choice.get("logprobs", None)
                provider_sent_logprobs = "logprobs" in choice
                enhancements = choice.get("enhancements", None)

                choice = Choices(
                    finish_reason=finish_reason,
                    index=idx,
                    message=message,
                    logprobs=logprobs,
                    enhancements=enhancements,
                    provider_specific_fields=provider_specific_fields,
                    **_vllm_choice_fields(choice),
                )
                if provider_sent_logprobs and logprobs is None:
                    choice.logprobs = None

                choice_list.append(choice)
            model_response_object.choices = choice_list

            if "usage" in response_object and response_object["usage"] is not None:
                usage_object: Final = litellm.Usage(**response_object["usage"])
                setattr(model_response_object, "usage", usage_object)
            else:
                set_hidden_param(model_response_object, "usage_missing", True)
            if "created" in response_object:
                model_response_object.created = safe_convert_created_field(response_object["created"])

            if "id" in response_object:
                # Preserve the auto-generated id from ModelResponse.__init__
                # when the provider returns a falsy id (None, "")
                model_response_object.id = response_object["id"] or model_response_object.id

            if "system_fingerprint" in response_object:
                model_response_object.system_fingerprint = response_object["system_fingerprint"]

            if "model" in response_object:
                if model_response_object.model is None:
                    model_response_object.model = response_object["model"]
                elif "/" in model_response_object.model and response_object["model"] is not None:
                    openai_compatible_provider: Final = model_response_object.model.split("/")[0]
                    model_response_object.model = openai_compatible_provider + "/" + response_object["model"]
                    set_hidden_param(
                        model_response_object, LITELLM_MODEL_PREFIX_HIDDEN_PARAM, openai_compatible_provider + "/"
                    )

            if start_time is not None and end_time is not None:
                if isinstance(start_time, type(end_time)):
                    model_response_object._response_ms = (end_time - start_time).total_seconds() * 1000

            if hidden_params is not None:
                if model_response_object.hidden_params is None:
                    model_response_object.hidden_params = {}
                model_response_object.hidden_params.update(hidden_params)

            if _response_headers is not None:
                model_response_object._response_headers = _response_headers

            for k, v in response_object.items():
                if k not in _MODEL_RESPONSE_FIELDS:
                    setattr(model_response_object, k, v)

            ollama_ids: Final = OllamaResponseIdNormalizer()
            ollama_ids.observe(model_response_object)
            return ollama_ids.apply(model_response_object)
        elif response_type == "embedding" and (
            model_response_object is None or isinstance(model_response_object, EmbeddingResponse)
        ):
            if response_object is None:
                raise Exception("Error in response object format")

            if model_response_object is None:
                model_response_object = EmbeddingResponse()

            if isinstance(response_object, (list, str, int, float)):
                _raise_on_present_keys(response_object, ("model", "object"))
                _raise_unsubscriptable(response_object, "data")

            if "model" in response_object:
                model_response_object.model = response_object["model"]

            if "object" in response_object:
                model_response_object.object = response_object["object"]

            model_response_object.data = response_object["data"]

            if "usage" in response_object and response_object["usage"] is not None:
                embedding_usage: Final = model_response_object.usage or Usage()
                embedding_usage.completion_tokens = response_object["usage"].get("completion_tokens", 0)
                embedding_usage.prompt_tokens = response_object["usage"].get("prompt_tokens", 0)
                embedding_usage.total_tokens = response_object["usage"].get("total_tokens", 0)
                model_response_object.usage = embedding_usage

            if start_time is not None and end_time is not None:
                model_response_object._response_ms = (
                    end_time - start_time
                ).total_seconds() * 1000  # return response latency in ms like openai

            if hidden_params is not None:
                model_response_object.hidden_params = hidden_params

            if _response_headers is not None:
                model_response_object._response_headers = _response_headers

            return model_response_object
        elif response_type == "image_generation" and (
            model_response_object is None or isinstance(model_response_object, ImageResponse)
        ):
            if response_object is None:
                raise Exception("Error in response object format")

            if isinstance(response_object, (list, str, int, float)):
                _raise_missing_attribute(response_object, "update")

            return LiteLLMResponseObjectHandler.convert_to_image_response(
                response_object=response_object,
                model_response_object=model_response_object,
                hidden_params=hidden_params,
            )

        elif response_type == "audio_transcription" and (
            model_response_object is None or isinstance(model_response_object, TranscriptionResponse)
        ):
            if response_object is None:
                raise Exception("Error in response object format")

            if model_response_object is None:
                model_response_object = TranscriptionResponse()

            if isinstance(response_object, (list, str, int, float)):
                _raise_on_present_keys(response_object, ("text",))
                _raise_on_present_keys(
                    response_object, _transcription_optional_keys(_FIELD_MAP.validate_python(hidden_params))
                )
                _raise_missing_attribute(response_object, "get")

            if "text" in response_object:
                model_response_object.text = response_object["text"]

            optional_keys: Final = _transcription_optional_keys(_FIELD_MAP.validate_python(hidden_params))
            for key in optional_keys:  # not guaranteed to be in response
                if key in response_object:
                    setattr(model_response_object, key, response_object[key])

            detected_languages: Final = TranscriptionResponse.detected_languages(response_object.get("languages"))
            if detected_languages is not None:
                model_response_object.languages = detected_languages

            if "usage" in response_object and response_object["usage"] is not None:
                tr_usage_object: TranscriptionUsageDurationObject | TranscriptionUsageTokensObject | None = None

                if response_object["usage"].get("type", None) == "duration":
                    tr_usage_object = TranscriptionUsageDurationObject(**response_object["usage"])
                elif response_object["usage"].get("type", None) == "tokens":
                    tr_usage_object = TranscriptionUsageTokensObject(**response_object["usage"])
                if tr_usage_object is not None:
                    setattr(model_response_object, "usage", tr_usage_object)

            if hidden_params is not None:
                model_response_object.hidden_params = hidden_params

            # Store internally-calculated duration in _hidden_params for cost
            # tracking without exposing it in the response body. Must be set
            # after hidden_params assignment to avoid being overwritten.
            if "_audio_transcription_duration" in response_object:
                model_response_object.hidden_params["audio_transcription_duration"] = response_object[
                    "_audio_transcription_duration"
                ]

            if _response_headers is not None:
                model_response_object._response_headers = _response_headers

            return model_response_object
        elif response_type == "rerank" and (
            model_response_object is None or isinstance(model_response_object, RerankResponse)
        ):
            if response_object is None:
                raise Exception("Error in response object format")

            if model_response_object is None:
                model_response_object = RerankResponse.model_validate(response_object)
                return model_response_object

            if isinstance(response_object, (list, str, int, float)):
                _raise_on_present_keys(response_object, ("id", "meta", "results"))
                _raise_invalid_rerank_fields(response_object)

            if "id" in response_object:
                model_response_object.id = response_object["id"]

            if "meta" in response_object:
                model_response_object.meta = response_object["meta"]

            if "results" in response_object:
                model_response_object.results = response_object["results"]

            rerank_fields: Final = _RERANK_RESPONSE_FIELDS.validate_python(response_object)
            if "usage" in rerank_fields or "provider_usage" in rerank_fields:
                set_extra_attribute(
                    model_response_object,
                    "provider_usage",
                    provider_usage_or_none(rerank_fields.get("usage", rerank_fields.get("provider_usage"))),
                )
            return model_response_object
    except Exception as e:
        from litellm.exceptions import APIError

        if isinstance(e, APIError):
            raise

        hide_reply: Final = response_type == "audio_transcription"
        received_args: Final = dict(
            response_object="<hidden>" if hide_reply else response_object,
            model_response_object="<hidden>" if hide_reply else model_response_object,
            response_type=response_type,
            stream=stream,
            start_time=start_time,
            end_time=end_time,
            convert_tool_call_to_json_mode=convert_tool_call_to_json_mode,
        )
        # The conversion's own traceback, without the errors being handled when it ran: a router
        # retry runs inside the handler of the attempt before it, and that attempt's error text
        # (a rate limit) would otherwise decide how this one is classified.
        own_traceback: Final = "".join(traceback.format_exception(type(e), e, e.__traceback__, chain=False))
        raise Exception(f"Invalid response object {own_traceback}\n\nreceived_args={received_args}")
