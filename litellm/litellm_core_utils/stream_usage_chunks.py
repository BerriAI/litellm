from collections.abc import AsyncIterator, Iterable, Mapping
from typing import Final

from litellm.constants import STREAM_USAGE_METRICS_FIELD, VLLM_CHOICE_FIELDS
from litellm.litellm_core_utils.hidden_params import stored_attribute
from litellm.types.utils import ModelResponseStream, StreamingChoices

_USAGE_FIELDS: Final = ("usage", STREAM_USAGE_METRICS_FIELD)


def is_empty_streaming_choice(choice: StreamingChoices) -> bool:
    if choice.finish_reason is not None:
        return False
    if getattr(choice, "logprobs", None) is not None:
        return False
    if not _all_values_none(_vllm_choice_values(choice)):
        return False
    delta: Final = choice.delta if hasattr(choice, "delta") else None
    if delta is None:
        return True
    return _all_values_none(delta.model_dump().values())


def _vllm_choice_values(choice: StreamingChoices) -> Iterable[object]:
    choice_extras: Final = choice.model_extra or {}
    return (choice_extras.get(field) for field in VLLM_CHOICE_FIELDS)


def _all_values_none(values: Iterable[object]) -> bool:
    return all(value is None for value in values)


def is_injected_stream_usage_artifact(chunk: object) -> bool:
    if not isinstance(chunk, ModelResponseStream):
        return False
    if chunk.provider_specific_fields is not None:
        return False
    return all(is_empty_streaming_choice(choice) for choice in chunk.choices or [])


def _finishes_a_choice(chunk: object) -> bool:
    return isinstance(chunk, ModelResponseStream) and any(choice.finish_reason is not None for choice in chunk.choices)


def _usage_of(chunk: ModelResponseStream) -> Mapping[str, object]:
    return {field: value for field in _USAGE_FIELDS if (value := stored_attribute(chunk, field)) is not None}


async def usage_on_finish_chunk(stream: AsyncIterator[object]) -> AsyncIterator[object]:
    """Streams chat chunks the way Mistral's API does: every chunk carries a choice, and the usage rides the finish
    chunk instead of a chunk of its own"""
    finish_chunk: ModelResponseStream | None = None  # rebind-ok: the finish chunk waits for the usage behind it
    async for chunk in stream:
        if isinstance(chunk, ModelResponseStream) and is_injected_stream_usage_artifact(chunk):
            if (usage := _usage_of(chunk)) and finish_chunk is not None:
                yield finish_chunk.model_copy(update=usage)
                finish_chunk = None
            elif usage:
                yield chunk
            continue
        if finish_chunk is not None:
            yield finish_chunk
            finish_chunk = None
        if isinstance(chunk, ModelResponseStream) and _finishes_a_choice(chunk):
            finish_chunk = chunk
            continue
        yield chunk
    if finish_chunk is not None:
        yield finish_chunk
