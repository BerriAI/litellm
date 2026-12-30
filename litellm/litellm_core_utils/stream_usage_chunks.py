from collections.abc import AsyncIterator, Iterable, Mapping
from typing import Final

from pydantic import TypeAdapter

from litellm.constants import STREAM_USAGE_METRICS_FIELD, TEXT_COMPLETION_VLLM_CHOICE_FIELDS
from litellm.litellm_core_utils.hidden_params import get_hidden_params, stored_attribute
from litellm.types.utils import ModelResponseStream, StreamingChoices

_USAGE_FIELDS: Final = ("usage", STREAM_USAGE_METRICS_FIELD)
_CHUNK_ENVELOPE: Final = frozenset({"id", "created", "model", "object", "choices", *_USAGE_FIELDS})
_FIELDS: Final = TypeAdapter(Mapping[str, object])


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
    return (choice_extras.get(field) for field in TEXT_COMPLETION_VLLM_CHOICE_FIELDS)


def _all_values_none(values: Iterable[object]) -> bool:
    return all(value is None for value in values)


def is_injected_stream_usage_artifact(chunk: object) -> bool:
    if not isinstance(chunk, ModelResponseStream):
        return False
    if chunk.provider_specific_fields is not None:
        return False
    return all(is_empty_streaming_choice(choice) for choice in chunk.choices or [])


def _finishes_a_choice(chunk: ModelResponseStream) -> bool:
    return any(choice.finish_reason is not None for choice in chunk.choices)


def _carries_no_choice(chunk: ModelResponseStream) -> bool:
    return not chunk.choices or is_injected_stream_usage_artifact(chunk)


def _usage_of(chunk: ModelResponseStream) -> Mapping[str, object]:
    return {field: value for field in _USAGE_FIELDS if (value := stored_attribute(chunk, field)) is not None}


def _fields_beside_the_choices(chunk: ModelResponseStream) -> Mapping[str, object]:
    extras: Final = _FIELDS.validate_python(chunk.model_extra or {})
    provider_fields: Final = chunk.provider_specific_fields
    return {
        **{key: value for key, value in extras.items() if key not in _CHUNK_ENVELOPE and value is not None},
        **({} if provider_fields is None else {"provider_specific_fields": provider_fields}),
    }


def _merged_provider_fields(chunk: ModelResponseStream, carried: object) -> Mapping[str, object]:
    if not isinstance(carried, Mapping) or not carried:
        return {}
    return {"provider_specific_fields": {**_FIELDS.validate_python(carried), **(chunk.provider_specific_fields or {})}}


def _with_fields(chunk: ModelResponseStream, fields: Mapping[str, object]) -> ModelResponseStream:
    missing: Final = {
        key: value
        for key, value in fields.items()
        if key != "provider_specific_fields" and stored_attribute(chunk, key) is None
    }
    update: Final = {**missing, **_merged_provider_fields(chunk, fields.get("provider_specific_fields"))}
    return chunk.model_copy(update=update) if update else chunk


def _reported_usage(chunk: ModelResponseStream) -> Mapping[str, object]:
    usage: Final = (get_hidden_params(chunk) or {}).get("usage")
    return {} if usage is None else {"usage": usage}


async def mistral_shaped_stream(stream: AsyncIterator[object]) -> AsyncIterator[object]:
    carried: Mapping[str, object] = {}  # rebind-ok: fields a choiceless chunk leaves for the next chunk with a choice
    usage: Mapping[str, object] = {}  # rebind-ok: the usage the stream has reported so far
    last_chunk: ModelResponseStream | None = None  # rebind-ok: held from the first finish on, to take the usage
    try:
        async for chunk in stream:
            if not isinstance(chunk, ModelResponseStream):
                if last_chunk is not None:
                    yield _with_fields(last_chunk, carried)
                    last_chunk = None
                    carried = {}
                yield chunk
                continue
            if _carries_no_choice(chunk):
                usage = {**usage, **_usage_of(chunk)}
                carried = {**carried, **_fields_beside_the_choices(chunk)}
                continue
            if last_chunk is not None:
                yield last_chunk
                last_chunk = _with_fields(chunk, carried)
            elif _finishes_a_choice(chunk):
                last_chunk = _with_fields(chunk, carried)
            else:
                yield _with_fields(chunk, carried)
            carried = {}
    except Exception:
        if last_chunk is not None:
            yield _with_fields(last_chunk, {**carried, **(usage or _reported_usage(last_chunk))})
        raise
    if last_chunk is None:
        return
    yield _with_fields(last_chunk, {**carried, **(usage or _reported_usage(last_chunk))})
