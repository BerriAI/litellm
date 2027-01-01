import asyncio
import collections.abc
import contextvars
import datetime
import inspect
import json
import logging
import threading
import time
import traceback
from collections.abc import (
    AsyncIterable,
    AsyncIterator,
    Awaitable,
    Callable,
    Container,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
    Sized,
)
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, NoReturn, ParamSpec, Protocol, TypeAlias, TypeVar, cast, runtime_checkable

import anyio
import httpx
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice as ChunkChoice
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from pydantic import BaseModel, TypeAdapter, ValidationError
from typing_extensions import NotRequired, TypedDict

import litellm
from litellm import verbose_logger
from litellm._internal_context import is_resent_failure
from litellm._uuid import uuid
from litellm.constants import (
    LITELLM_MODEL_PREFIX_HIDDEN_PARAM,
    PROVIDER_FINISH_REASONS_HIDDEN_PARAM,
    STREAM_CHUNK_CHOICE_FIELDS,
    STREAM_FINISH_CHOICE_FIELDS,
    STREAM_USAGE_METRICS_FIELD,
    TEXT_COMPLETION_CHUNK_CHOICE_FIELDS,
    VLLM_FINISH_CHOICE_FIELDS,
    VLLM_PROMPT_CHOICE_FIELDS,
)
from litellm.cost.shared.guardrail_cost import object_items
from litellm.cost.shared.response_usage import served_service_tier
from litellm.integrations.agent_tracing import is_agent_tracing_active
from litellm.litellm_core_utils.asyncify import asyncify, finish_even_if_cancelled
from litellm.litellm_core_utils.core_helpers import (
    PROVIDERS_BILLED_FROM_THEIR_OWN_USAGE_FIELDS,
    UPSTREAM_USAGE_COST,
    FinishEvidence,
    as_str_mapping,
    attribute_or_none,
    chunk_usage,
    concatenated,
    decoded_json_object,
    has_attributes,
    json_contains,
    provider_reported_usage_cost,
    require_attributes,
    stamp_litellm_bill_on_usage,
    subscript,
    without,
)
from litellm.litellm_core_utils.hidden_params import (
    HIDDEN_PARAMS_ATTR,
    get_hidden_params,
    set_extra_attribute,
    set_hidden_param,
    set_hidden_params,
    stored_attribute,
)
from litellm.litellm_core_utils.model_response_utils import (
    is_model_response_stream_empty,
)
from litellm.litellm_core_utils.redact_messages import LiteLLMLoggingObject, drop_token_ids
from litellm.litellm_core_utils.service_tier_utils import usage_with_service_tier
from litellm.litellm_core_utils.thread_pool_executor import executor
from litellm.llms.base_llm.base_model_iterator import UpstreamAbortError, upstream_abort_error
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.custom_httpx.first_output_deadline import first_output_miss_or
from litellm.llms.custom_httpx.stream_close import close_if_supported
from litellm.llms.github_copilot.usage import chat_usage_with_copilot_cache
from litellm.llms.ollama.common_utils import OllamaResponseIdNormalizer
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import (
    CHOICE_LOGPROBS_OR_JSON,
    CacheCreationTokenDetails,
    CallTypes,
    CompletionTokensDetailsWrapper,
    Delta,
    LlmProviders,
    ModelResponse,
    ModelResponseStream,
    PromptTokensDetailsWrapper,
    StreamingChoices,
    TextCompletionResponse,
    UnreportedUsage,
    Usage,
)
from litellm.types.utils import GenericStreamingChunk as GChunk

from ..exceptions import OpenAIError, Timeout
from .core_helpers import (
    finish_reason_cuts_generation_short,
    map_finish_reason,
    process_response_headers,
    upstream_non_openai_attributes,
)
from .exception_mapping_utils import exception_type, with_deployment_api_base
from .llm_response_utils.get_api_base import get_api_base
from .rules import Rules

if TYPE_CHECKING:
    from .litellm_logging import BilledRoundsSpend

# Constants for special delta attribute names
AUDIO_ATTRIBUTE: Final = "audio"
IMAGE_ATTRIBUTE: Final = "images"
TOOL_CALLS_ATTRIBUTE: Final = "tool_calls"
FUNCTION_CALL_ATTRIBUTE: Final = "function_call"

_SYNC_ITER_EXHAUSTED: Final = object()
_ASYNC_ITER_EXHAUSTED: Final = object()


def _has_no_parts(chunk: object) -> bool:
    parts: Final[object] = getattr(chunk, "parts", None)
    return isinstance(parts, Sized) and len(parts) == 0


_TOKEN_DELTA_FIELDS: Final = (
    "content",
    "tool_calls",
    "function_call",
    "audio",
    "images",
    "thinking_blocks",
    "reasoning_items",
)


def _carries_no_token(chunk: ModelResponseStream) -> bool:
    return bool(chunk.choices) and all(
        choice.finish_reason is None and not any(getattr(choice.delta, field, None) for field in _TOKEN_DELTA_FIELDS)
        for choice in chunk.choices
    )


def _has_only_empty_reasoning(chunk: ModelResponseStream) -> bool:
    return all(getattr(choice.delta, "reasoning_content", None) == "" for choice in chunk.choices)


async def _read_upstream_chunk(iterator: AsyncIterator[object]) -> object:
    try:
        return await iterator.__anext__()
    except StopAsyncIteration:
        return _ASYNC_ITER_EXHAUSTED


_STREAMING_CHOICE_KEYS: Final = frozenset({"finish_reason", "index", "delta", "logprobs", "message"})

_GCHUNK_FIELDS: Final[frozenset[str]] = frozenset(GChunk.__annotations__)
_GCHUNK_REQUIRED_FIELDS: Final[frozenset[str]] = GChunk.__required_keys__
_GCHUNK_VALUE_FIELDS: Final[tuple[str, ...]] = (
    *sorted(_GCHUNK_REQUIRED_FIELDS),
    "tool_use",
    "provider_specific_fields",
)
_ABSENT_FIELD: Final = object()
_CompleteStreamingResponse = ModelResponse | TextCompletionResponse | ModelResponseStream | None
_USAGE_COST_HEADER_PROVIDERS: Final[frozenset[str]] = frozenset(
    {LlmProviders.OPENROUTER.value, LlmProviders.OPENCODE.value, LlmProviders.OPENCODE_GO.value}
)


def _next_sync_or_exhausted(it: Iterator[object]) -> object:
    """
    Call next(it) from a thread and return _SYNC_ITER_EXHAUSTED on StopIteration.

    asyncio.to_thread re-raises thread exceptions inside a coroutine, where PEP 479
    converts StopIteration to RuntimeError before any except clause can catch it.
    Returning a sentinel instead keeps StopIteration out of the coroutine boundary.
    """
    try:
        return next(it)
    except StopIteration:
        return _SYNC_ITER_EXHAUSTED


_ThreadReadArgs = ParamSpec("_ThreadReadArgs")


def _reader_in_thread(
    read: Callable[_ThreadReadArgs, object],
    *args: _ThreadReadArgs.args,
    **kwargs: _ThreadReadArgs.kwargs,  # kwargs-ok: forwards a ParamSpec unchanged, as asyncio.to_thread does
) -> Callable[[], Awaitable[object]]:
    async def read_in_thread() -> object:
        chunk: Final = await asyncio.to_thread(read, *args, **kwargs)
        if chunk is _SYNC_ITER_EXHAUSTED:
            raise StopAsyncIteration
        return chunk

    return read_in_thread


_NO_CHUNK: Final = object()
_DELTA_PAYLOAD_FIELDS: Final = (
    "content",
    "reasoning_content",
    "tool_calls",
    "function_call",
    "annotations",
    "thinking_blocks",
    "reasoning_details",
    "reasoning_items",
    "provider_specific_fields",
)
_LOGPROB_FIELDS: Final = ("content", "refusal")
_FinishChunk: TypeAlias = Mapping[str, object] | ChatCompletionChunk | ModelResponseStream


@dataclass(frozen=True, slots=True)
class _FinishView:
    chunk: _FinishChunk
    index: object
    finishes: bool
    is_stop: bool
    carries_output: bool
    carries_usage: bool

    @property
    def carries_only_usage(self) -> bool:
        return self.carries_usage and not self.carries_output and not self.finishes

    @property
    def is_bare_finish(self) -> bool:
        return self.finishes and not self.carries_output and not self.carries_usage


def _generic_chunk(chunk: object) -> Mapping[str, object] | None:
    fields: Final = as_str_mapping(chunk)
    return fields if type(chunk) is dict and fields is not None and "is_finished" in fields else None


def _finish_view(chunk: object) -> _FinishView | None:
    generic: Final = _generic_chunk(chunk)
    if generic is not None:
        return _FinishView(
            chunk=generic,
            index=generic.get("index", 0),
            finishes=bool(generic.get("is_finished")) and not _has_null_finish_reason(generic),
            is_stop=(generic.get("finish_reason") or "stop") == "stop",
            carries_output=bool(generic.get("text"))
            or generic.get("tool_use") is not None
            or bool(generic.get("provider_specific_fields")),
            carries_usage=generic.get("usage") is not None,
        )
    if not isinstance(chunk, (ChatCompletionChunk, ModelResponseStream)) or len(chunk.choices or ()) != 1:
        return None
    choice: Final = chunk.choices[0]
    return _FinishView(
        chunk=chunk,
        index=stored_attribute(choice, "index"),
        finishes=bool(stored_attribute(choice, "finish_reason")),
        is_stop=stored_attribute(choice, "finish_reason") == "stop",
        carries_output=_choice_carries_output(choice),
        carries_usage=stored_attribute(chunk, "usage") is not None,
    )


def _choice_carries_output(choice: object) -> bool:
    delta: Final = stored_attribute(choice, "delta")
    logprobs: Final = stored_attribute(choice, "logprobs")
    return (
        any(stored_attribute(delta, field) for field in _DELTA_PAYLOAD_FIELDS)
        or any(stored_attribute(choice, field) for field in STREAM_CHUNK_CHOICE_FIELDS)
        or any(stored_attribute(logprobs, field) for field in _LOGPROB_FIELDS)
    )


def _without_finish(chunk: _FinishChunk) -> _FinishChunk:
    if isinstance(chunk, (ChatCompletionChunk, ModelResponseStream)):
        return chunk.model_copy(update={"choices": [chunk.choices[0].model_copy(update={"finish_reason": None})]})
    return {**chunk, "is_finished": False, "finish_reason": ""}


@dataclass(frozen=True, slots=True)
class _HeldFinish:
    view: _FinishView
    overtaken: bool = False


@dataclass(slots=True)
class _FinishHolder:
    held: _HeldFinish | None = None
    ready: tuple[object, ...] = ()
    deferred_end: Exception | None = None

    def read(self, fetch: Callable[[], object]) -> object:
        while (ready := self._take_ready()) is _NO_CHUNK:
            try:
                self._receive(fetch())
            except Exception as end:
                if not self._defer(end):
                    raise
        return ready

    async def aread(self, fetch: Callable[[], Awaitable[object]]) -> object:
        while (ready := self._take_ready()) is _NO_CHUNK:
            try:
                self._receive(await fetch())
            except Exception as end:
                if not self._defer(end):
                    raise
        return ready

    def _take_ready(self) -> object:
        if self.ready:
            first: Final = self.ready[0]
            self.ready = self.ready[1:]
            return first
        end: Final = self.deferred_end
        if end is None:
            return _NO_CHUNK
        self.deferred_end = None
        raise end

    def _receive(self, chunk: object) -> None:
        view: Final = _finish_view(chunk)
        if view is None or view.carries_only_usage:
            self.ready = (*self._release(), chunk)
            return
        prior: Final = self.held if self.held is not None and self.held.view.index == view.index else None
        if prior is None:
            self.ready = (*self._release(), *self._hold_or_pass(view))
            return
        if not view.finishes:
            self.ready = (chunk,)
            if view.carries_output:
                self.held = _HeldFinish(prior.view, overtaken=True)
            return
        if not view.carries_output and (not prior.overtaken or view.is_stop):
            self.ready = (*self._release(), chunk)
            return
        self.held = None
        self.ready = (_without_finish(prior.view.chunk), *self._hold_or_pass(view))

    def _hold_or_pass(self, view: _FinishView) -> tuple[object, ...]:
        if not view.is_bare_finish:
            return (view.chunk,)
        self.held = _HeldFinish(view)
        return ()

    def _release(self) -> tuple[object, ...]:
        held: Final = self.held
        self.held = None
        return () if held is None else (held.view.chunk,)

    def _defer(self, end: Exception) -> bool:
        if self.held is None:
            return False
        self.ready = self._release()
        self.deferred_end = end
        return True


def _stamp_usage_cost(
    usage_chunk: ModelResponse | TextCompletionResponse | ModelResponseStream,
    complete_response: ModelResponse | TextCompletionResponse | ModelResponseStream,
) -> None:
    complete_hidden: Final = get_hidden_params(complete_response) or {}
    bill: Final = complete_hidden.get("response_cost")
    usage: Final[object] = getattr(usage_chunk, "usage", None)
    if usage is None or isinstance(bill, bool) or not isinstance(bill, (int, float)):
        return
    complete_usage: Final = getattr(complete_response, "usage", None)
    if (
        bill <= 0
        and not isinstance(getattr(usage, "cost", None), (int, float))
        and not (bill == 0 and getattr(complete_usage, "cost", None) == 0)
    ):
        return
    chunk_hidden: Final = get_hidden_params(usage_chunk)
    if chunk_hidden is not None and UPSTREAM_USAGE_COST in complete_hidden:
        chunk_hidden[UPSTREAM_USAGE_COST] = complete_hidden[UPSTREAM_USAGE_COST]
    stamp_litellm_bill_on_usage(usage_chunk, usage, float(bill))


def _stamp_served_service_tier(response: ModelResponseStream, complete_streaming_response: ModelResponse) -> None:
    served_tier: Final = complete_streaming_response.model_dump().get("service_tier")
    if isinstance(served_tier, str) and served_tier:
        setattr(response, "service_tier", served_tier)  # noqa: B010  # pydantic extra, not a declared field


_USAGE_CHUNK_FIELDS: Final = frozenset({"usage", STREAM_USAGE_METRICS_FIELD})


def _stamp_streamed_metrics(response: ModelResponseStream, complete_streaming_response: object) -> None:
    metrics: Final = getattr(complete_streaming_response, STREAM_USAGE_METRICS_FIELD, None)
    if metrics is not None:
        setattr(response, STREAM_USAGE_METRICS_FIELD, metrics)


def _apply_provider_fields(response: ModelResponseStream, fields: Mapping[str, object]) -> None:
    for key, value in fields.items():
        setattr(response, key, value)


def _provider_attributes(original_chunk: BaseModel) -> Mapping[str, object]:
    return MappingProxyType(
        {
            key: value
            for key, value in upstream_non_openai_attributes(ModelResponseStream, original_chunk)
            if value is not None and not key.startswith("_") and not hasattr(ModelResponseStream, key)
        }
    )


def _apply_provider_fields_litellm_left_unset(response: ModelResponseStream, fields: Mapping[str, object]) -> None:
    _apply_provider_fields(
        response, {key: value for key, value in fields.items() if getattr(response, key, None) is None}
    )


def _entry_len(entries: Mapping[str, object], key: str) -> int:
    value: Final = entries[key]
    if isinstance(value, Sized):
        return len(value)
    raise TypeError(f"object of type '{type(value).__name__}' has no len()")


def _prepend_upstream_choice_extras(
    choice: StreamingChoices, upstream_choice: ChunkChoice | StreamingChoices, extra_keys: frozenset[str]
) -> None:
    if not extra_keys:
        return
    upstream_pydantic_extras: Final[Mapping[str, object]] = upstream_choice.__pydantic_extra__ or {}
    stored_extras: Final = {key: value for key, value in upstream_pydantic_extras.items() if key in extra_keys}
    upstream_extras: Final[Mapping[str, object]] = (
        stored_extras
        if _holds_only_scalars(stored_extras.items())
        else upstream_choice.model_dump(include=set(extra_keys))
    )
    choice.__pydantic_extra__ = {**upstream_extras, **(choice.__pydantic_extra__ or {})}  # rebind-ok: reuse choice
    choice.__pydantic_fields_set__.update(upstream_extras)


_CHOICE_EXTRAS_NOT_CARRIED_TO_FINISH: Final = frozenset(
    {"message", *STREAM_CHUNK_CHOICE_FIELDS, *ChunkChoice.model_fields}
)


def _keep_single_upstream_choice_extras(
    model_response: ModelResponseStream, response_obj: Mapping[str, object]
) -> None:
    original_chunk: Final = response_obj.get("original_chunk")
    if not isinstance(original_chunk, (ChatCompletionChunk, ModelResponseStream)) or len(original_chunk.choices) != 1:
        return
    upstream_choice: Final = original_chunk.choices[0]
    if tuple(choice.index for choice in model_response.choices) != (upstream_choice.index,):
        return
    upstream_extras: Final[Mapping[str, object]] = upstream_choice.model_extra or {}
    non_null_extras: Final = frozenset(key for key, value in upstream_extras.items() if value is not None)
    _prepend_upstream_choice_extras(
        model_response.choices[0], upstream_choice, non_null_extras - _CHOICE_EXTRAS_NOT_CARRIED_TO_FINISH
    )


_NO_UPSTREAM_CHOICE_FIELDS: Final[Mapping[str, object]] = MappingProxyType({})
_PROVIDER_SPECIFIC_FIELDS: Final = TypeAdapter(dict[str, object])
_CLOSING_CHOICE_INDEX: Final = 0
_CLOSING_ONLY_FINISH_FIELDS: Final = frozenset(STREAM_FINISH_CHOICE_FIELDS) - frozenset(VLLM_FINISH_CHOICE_FIELDS)
_NO_CHOICE_FIELDS_BY_INDEX: Final[Mapping[int, Mapping[str, object]]] = MappingProxyType({})
_NO_FINISH_REASONS_BY_INDEX: Final[Mapping[int, str]] = MappingProxyType({})


def _indexed_finish_reason(choice: object) -> tuple[int, str] | None:
    reason: Final[object] = getattr(choice, "finish_reason", None)
    index: Final[object] = getattr(choice, "index", None)
    if not isinstance(reason, str) or not reason or not isinstance(index, int):
        return None
    return index, reason


_PROVIDER_FINISH_REASONS: Final = TypeAdapter(tuple[tuple[int, str], ...])


def _provider_finish_reasons(evidence: object) -> Mapping[int, str]:
    if evidence is None:
        return _NO_FINISH_REASONS_BY_INDEX
    try:
        return MappingProxyType(dict(_PROVIDER_FINISH_REASONS.validate_python(evidence, strict=True)))
    except ValidationError:
        return _NO_FINISH_REASONS_BY_INDEX


def _finish_reasons_by_index(upstream_chunk: object) -> Mapping[int, str]:
    hidden_params: Final = get_hidden_params(upstream_chunk)
    if hidden_params is not None and hidden_params.get("is_finished") is False:
        return _provider_finish_reasons(hidden_params.get(PROVIDER_FINISH_REASONS_HIDDEN_PARAM))
    choices: Final[object] = getattr(upstream_chunk, "choices", None)
    return MappingProxyType(dict(filter(None, map(_indexed_finish_reason, object_items(choices)))))


def _sibling_choice_from_upstream(
    upstream_chunk: object, index: int, choice_fields: Mapping[str, object]
) -> StreamingChoices:
    upstream_choice: Final = next(
        (
            choice
            for choice in object_items(attribute_or_none(upstream_chunk, "choices"))
            if attribute_or_none(choice, "index") == index
        ),
        None,
    )
    upstream_delta: Final = attribute_or_none(upstream_choice, "delta")
    sibling: Final = StreamingChoices(
        index=index,
        delta=(
            Delta(**_keyword_fields(upstream_delta.model_dump(exclude_none=True)))
            if isinstance(upstream_delta, BaseModel)
            else Delta(content=None)
        ),
        logprobs=attribute_or_none(upstream_choice, "logprobs"),
    )
    _apply_choice_fields(sibling, choice_fields)
    return sibling


def _non_null_fields(fields: Mapping[str, object]) -> Mapping[str, object]:
    return MappingProxyType({field: value for field, value in fields.items() if value is not None})


def _field_names_released_under_rules(streamed_fields: Sequence[str]) -> tuple[str, ...]:
    if not litellm.post_call_rules:
        return tuple(streamed_fields)
    return tuple(field for field in streamed_fields if field in VLLM_PROMPT_CHOICE_FIELDS)


def _released_chunk_choice_fields(fields: Mapping[str, object]) -> Mapping[str, object]:
    if not litellm.post_call_rules:
        return fields
    return MappingProxyType({field: value for field, value in fields.items() if field in VLLM_PROMPT_CHOICE_FIELDS})


def _merged_carried_field(field: str, carried: Mapping[str, object], current: Mapping[str, object]) -> object:
    if field in VLLM_PROMPT_CHOICE_FIELDS:
        return carried.get(field, current.get(field))
    return [*object_items(carried.get(field)), *object_items(current.get(field))]


def _carries_chunk_choice_fields(choice: object, fields: Sequence[str]) -> bool:
    return any(attribute_or_none(choice, field) is not None for field in fields)


def _later_choice_indices_carrying_chunk_fields(
    upstream_chunk: object, released_fields: Sequence[str]
) -> frozenset[int]:
    return frozenset(
        index
        for choice in object_items(attribute_or_none(upstream_chunk, "choices"))[1:]
        if isinstance(index := attribute_or_none(choice, "index"), int)
        and _carries_chunk_choice_fields(choice, released_fields)
    )


def _upstream_first_choice(upstream_chunk: object) -> BaseModel | None:
    match getattr(upstream_chunk, "choices", None):
        case [BaseModel() as first_choice, *_]:
            return first_choice
        case _:
            return None


def _upstream_choice_fields_at(upstream_chunk: object, index: int, fields: Sequence[str]) -> Mapping[str, object]:
    choice: Final = next(
        (
            choice
            for choice in object_items(getattr(upstream_chunk, "choices", None))
            if isinstance(choice, BaseModel) and getattr(choice, "index", None) == index
        ),
        None,
    )
    upstream_extras: Final[Mapping[str, object]] = (choice.model_extra or {}) if choice is not None else {}
    return MappingProxyType({field: upstream_extras[field] for field in fields if field in upstream_extras})


def _upstream_choice_index(upstream_chunk: object) -> int:
    upstream_index: Final[object] = getattr(_upstream_first_choice(upstream_chunk), "index", 0)
    return upstream_index if isinstance(upstream_index, int) else 0


def _response_choice_index(response_obj: Mapping[str, object]) -> int:
    choice_index: Final = response_obj.get("choice_index")
    if isinstance(choice_index, int):
        return choice_index
    return _upstream_choice_index(response_obj.get("original_chunk"))


def _tool_calling_choice_indices(upstream_choices: Sequence[object]) -> frozenset[int]:
    return frozenset(
        index
        for choice in upstream_choices
        if isinstance(index := attribute_or_none(choice, "index"), int)
        and attribute_or_none(attribute_or_none(choice, "delta"), "tool_calls")
    )


def _carries_payload(choice: StreamingChoices) -> bool:
    return choice.logprobs is not None or any(choice.delta.model_dump(exclude_none=True, exclude={"role"}).values())


def _later_upstream_choice_carries_payload_its_finish_does_not_relay(
    upstream_chunk: object, streamed_fields: Sequence[str]
) -> bool:
    finish_chunk_yields_to_first_choice_fields: Final = bool(
        _non_null_upstream_choice_fields(upstream_chunk, streamed_fields)
    ) and not attribute_or_none(_upstream_first_choice(upstream_chunk), "finish_reason")
    return any(
        (
            finish_chunk_yields_to_first_choice_fields
            or not attribute_or_none(choice, "finish_reason")
            or attribute_or_none(choice, "index") == _CLOSING_CHOICE_INDEX
        )
        and isinstance(delta := attribute_or_none(choice, "delta"), BaseModel)
        and any(delta.model_dump(exclude_none=True, exclude={"role"}).values())
        for choice in object_items(attribute_or_none(upstream_chunk, "choices"))[1:]
    )


def _delta_choice_index(completion_fields: Mapping[str, object], response_fields: Mapping[str, object]) -> object:
    return completion_fields.get("index", response_fields.get("choice_index"))


def _non_null_upstream_choice_fields(upstream_chunk: object, fields: Sequence[str]) -> Mapping[str, object]:
    first_choice: Final = _upstream_first_choice(upstream_chunk)
    upstream_extras: Final = first_choice.model_extra if first_choice is not None else None
    if not upstream_extras:
        return _NO_UPSTREAM_CHOICE_FIELDS
    return MappingProxyType(
        {field: upstream_extras[field] for field in fields if upstream_extras.get(field) is not None}
    )


def _provider_specific_fields_sent(choice: StreamingChoices) -> Mapping[str, object] | None:
    sent: Final[object] = getattr(choice, "provider_specific_fields", None)
    if not sent:
        return {}
    try:
        return _PROVIDER_SPECIFIC_FIELDS.validate_python(sent)
    except ValidationError:
        return None


def _apply_choice_fields(choice: StreamingChoices, fields: Mapping[str, object]) -> None:
    for field, value in fields.items():
        setattr(choice, field, value)


def _closing_only_fields_to_hold_back(upstream_chunk: object, upstream_choice: BaseModel) -> frozenset[str]:
    held_back: Final = _CLOSING_ONLY_FINISH_FIELDS.intersection(upstream_choice.model_extra or {})
    if (
        not held_back
        or getattr(upstream_choice, "index", None) != _CLOSING_CHOICE_INDEX
        or _CLOSING_CHOICE_INDEX not in _finish_reasons_by_index(upstream_chunk)
    ):
        return frozenset()
    return held_back


def _choice_fields_chunk(
    model_response: ModelResponseStream, upstream_index: int, fields: Mapping[str, object]
) -> ModelResponseStream:
    model_response.choices[0].delta = Delta(content="")  # rebind-ok: chunks are built in place here
    model_response.choices[0].index = upstream_index  # rebind-ok: chunks are built in place here
    _apply_choice_fields(model_response.choices[0], fields)
    return model_response


def _without_token_ids_under_post_call_rules(chunk: ModelResponseStream | None) -> ModelResponseStream | None:
    if chunk is None or not litellm.post_call_rules:
        return chunk
    for choice in chunk.choices:
        drop_token_ids(choice)
    return chunk


def _holds_only_scalars(fields: Iterable[tuple[str, object]]) -> bool:
    return all(value is None or isinstance(value, (str, int, float, bool)) for _, value in fields)


class _KeywordFields(TypedDict, total=False, extra_items=object):
    pass


def _keyword_fields(fields: Mapping[str, object]) -> _KeywordFields:
    return _KeywordFields(**fields)


def _delta_from_upstream(upstream_delta: "BaseModel | _UpstreamDeltaLike | None") -> Delta | None:
    if upstream_delta is None:
        return Delta()
    if not isinstance(upstream_delta, BaseModel):
        return None
    try:
        return Delta(**_keyword_fields(dict(iter(upstream_delta))))
    except Exception:
        return None


def _is_transport_timeout(error: BaseException) -> bool:
    return isinstance(error, httpx.TimeoutException) or (
        isinstance(error, Timeout) and isinstance(error.__cause__, httpx.TimeoutException)
    )


def _skips_stream_fallback(status_code: int | None) -> bool:
    return status_code is not None and 400 <= status_code < 500 and status_code != 429


def is_async_iterable(obj: object) -> bool:
    """
    Check if an object is an async iterable (can be used with 'async for').

    Args:
        obj: Any Python object to check

    Returns:
        bool: True if the object is async iterable, False otherwise
    """
    return isinstance(obj, collections.abc.AsyncIterable)


def print_verbose(print_statement: object):
    try:
        if litellm.set_verbose:
            print(print_statement)  # noqa: T201
    except Exception:
        pass


@dataclass(frozen=True, slots=True)
class _ProviderChunkParsed:
    response_obj: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class _ProviderChunkEarlyReturn:
    value: "ModelResponseStream | None"


_ProviderChunkResult = _ProviderChunkParsed | _ProviderChunkEarlyReturn


@runtime_checkable
class _SubscriptableChunk(Protocol):
    def __getitem__(self, key: str, /) -> object: ...


class _Replaceable(Protocol):
    def replace(self, old: str, new: str, /) -> object: ...


class _DeltaDumpDict(TypedDict):
    role: NotRequired[str | None]
    tool_calls: NotRequired[Sequence[Mapping[str, object]]]


class _UpstreamFunctionCallLike(Protocol):
    arguments: str | None


class _UpstreamToolCallLike(Protocol):
    function: _UpstreamFunctionCallLike


class _UpstreamDeltaLike(Protocol):
    function_call: _UpstreamFunctionCallLike | None
    tool_calls: Sequence[_UpstreamToolCallLike] | None

    def __iter__(self) -> Iterator[tuple[str, object]]: ...

    def model_dump(self) -> _DeltaDumpDict: ...


class _UpstreamChoiceLike(Protocol):
    delta: _UpstreamDeltaLike | None


class _UpstreamChunkLike(Protocol):
    id: str
    choices: Sequence[_UpstreamChoiceLike]
    system_fingerprint: str | None


class _TextCompletionChoiceLike(Protocol):
    text: str
    finish_reason: str | None


def _raise_on_text_completion_abort(choices: Sequence[_TextCompletionChoiceLike]) -> None:
    if any(choice.finish_reason == "abort" for choice in choices):
        raise upstream_abort_error()


class _VertexFunctionCallLike(Protocol):
    name: str
    args: Mapping[str, Iterable[object]]


class _VertexPartLike(Protocol):
    function_call: _VertexFunctionCallLike


class _VertexContentLike(Protocol):
    parts: Sequence[_VertexPartLike]


class _VertexFinishReasonLike(Protocol):
    name: str


class _VertexCandidateLike(Protocol):
    content: _VertexContentLike
    finish_reason: _VertexFinishReasonLike


class _VertexChunkLike(Protocol):
    text: str
    candidates: Sequence[_VertexCandidateLike]


class _TokenTotalsLike(Protocol):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class _ParamsLookupLike(Protocol):
    def get(self, key: str, default: object, /) -> object: ...


class _IdentifiedChunkLike(Protocol):
    id: str


class _ModelNamedChunkLike(Protocol):
    model: str | None


class _Decodable(Protocol):
    def decode(self, encoding: str, /) -> str: ...


class _VllmRequestOutputLike(Protocol):
    outputs: object


class _VllmCompletionOutputLike(Protocol):
    text: object


class _ParsedChunkHiddenParams(LiteLLMBaseModel):
    provider_specific_fields: Mapping[str, object] | None = None
    upstream_provider: str | None = None
    anthropic_message_start: bool = False


_DECODED_JSON: Final = TypeAdapter(object)


def _provider_response_model(chunk: object) -> str | None:
    mapping: Final = as_str_mapping(chunk)
    model: Final[object] = mapping.get("model") if mapping is not None else getattr(chunk, "model", None)
    return model if isinstance(model, str) and model else None


def _parsed_provider_hidden_params(hidden: object) -> _ParsedChunkHiddenParams | None:
    if not isinstance(hidden, dict):
        return None
    try:
        return _ParsedChunkHiddenParams.model_validate(hidden)
    except ValidationError:
        return None


def _provider_upstream_provider(chunk: object) -> str | None:
    parsed: Final = _parsed_provider_hidden_params(get_hidden_params(chunk))
    if parsed is None or not parsed.upstream_provider:
        return None
    return parsed.upstream_provider


def _provider_hidden_params(
    chunk: object,
    provider_response_model: str | None,
    upstream_provider: str | None,
) -> Mapping[str, object] | None:
    hidden: Final = get_hidden_params(chunk)
    parsed: Final = _parsed_provider_hidden_params(hidden)
    provider_specific_fields: Final[object | None] = (
        dict(parsed.provider_specific_fields) if parsed is not None and parsed.provider_specific_fields else None
    )
    params: Final[Mapping[str, object]] = MappingProxyType(
        {
            key: value
            for key, value in (
                ("provider_response_model", provider_response_model),
                ("provider_specific_fields", provider_specific_fields),
                (
                    "upstream_provider",
                    parsed.upstream_provider if parsed is not None and parsed.upstream_provider else upstream_provider,
                ),
                ("anthropic_message_start", True if parsed is not None and parsed.anthropic_message_start else None),
            )
            if value is not None
        }
    )
    return params or None


_CallbackArgs = ParamSpec("_CallbackArgs")
_CallbackResult = TypeVar("_CallbackResult")


def _with_agent_context(callback: Callable[_CallbackArgs, _CallbackResult]) -> Callable[_CallbackArgs, _CallbackResult]:
    if not is_agent_tracing_active():
        return callback
    context: Final = contextvars.copy_context()

    def run(
        *args: _CallbackArgs.args,
        **kwargs: _CallbackArgs.kwargs,  # kwargs-ok: preserve the callback signature
    ) -> _CallbackResult:
        return context.run(callback, *args, **kwargs)

    return run


class CustomStreamWrapper:
    _earlier_rounds_spend: "BilledRoundsSpend | None" = None
    _drains_upstream_on_disconnect: bool = False
    _upstream_iterator: AsyncIterator[object] | None = None
    _upstream_iterator_source: object = None
    _pending_upstream_read: "asyncio.Future[object] | None" = None

    @property
    def hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    def __init__(
        self,
        completion_stream,
        model,
        logging_obj: LiteLLMLoggingObject,
        custom_llm_provider: str | None = None,
        stream_options=None,
        make_call: Callable | None = None,
        _response_headers: Mapping[str, object] | httpx.Headers | None = None,
        count_prompt_tokens: Callable[[], int] | None = None,
        is_mock: bool = False,
        response_cost: float | None = None,
        stored_finish_reason_indices: frozenset[int] = frozenset(),
        recorded_model_prefix: str = "",
    ):
        self.model = model
        self.stored_finish_reason_indices: Final = stored_finish_reason_indices
        self.make_call = make_call
        self.count_prompt_tokens = count_prompt_tokens
        self.custom_llm_provider = custom_llm_provider
        self.is_mock = is_mock
        self.uses_openai_chat_stream = False
        self.logging_obj: LiteLLMLoggingObject = logging_obj
        self._usage_recorded_before_this_stream: object = logging_obj.model_call_details.get("combined_usage_object")
        self.completion_stream = completion_stream
        self._finish_holder: Final = _FinishHolder()
        self.sent_first_chunk = False
        self._first_token_time_recorded = False
        self._merged_away_empty_reasoning = False
        self._choice_indexes_given_role: frozenset[int] = frozenset()
        self.sent_last_chunk = False
        self._attributes_before_first_choice: tuple[tuple[str, object], ...] = ()
        self._usage_chunk_attributes: Mapping[str, object] = MappingProxyType({})
        self._openai_handler_receives_chunk_objects = False
        self._failure_logging: asyncio.Task[None] | None = None
        self._closed = False
        self._stream_created_time: float = time.time()

        raw_litellm_params: Final = dict[str, object](**self.logging_obj.model_call_details.get("litellm_params", {}))
        litellm_params: Final[GenericLiteLLMParams] = GenericLiteLLMParams.model_validate(raw_litellm_params)
        self.merge_reasoning_content_in_choices: bool = litellm_params.merge_reasoning_content_in_choices or False
        self.sent_first_thinking_block = False
        self.sent_last_thinking_block = False
        self.thinking_content = ""

        self.system_fingerprint: str | None = None
        self._provider_response_model: str | None = None
        self._upstream_provider: str | None = None
        self.received_finish_reason: str | None = None
        self.received_finish_choice_fields: Mapping[int, Mapping[str, object]] = _NO_CHOICE_FIELDS_BY_INDEX
        self.received_finish_reasons: Mapping[int, str] = _NO_FINISH_REASONS_BY_INDEX
        self.carried_chunk_choice_fields: Mapping[int, Mapping[str, object]] = _NO_CHOICE_FIELDS_BY_INDEX
        self.intermittent_finish_reason: str | None = None  # finish reasons that show up mid-stream
        self.received_any_finish_reason = False  # a later chunk can reset intermittent_finish_reason
        self.special_tokens = [
            "<|assistant|>",
            "<|system|>",
            "<|user|>",
            "<s>",
            "</s>",
            "<|im_end|>",
            "<|im_start|>",
        ]
        self.holding_chunk = ""
        self.complete_response = ""
        self.response_uptil_now = ""
        self._emitted_disqualifying_content = False
        _model_info: Final[Mapping[str, object]] = litellm_params.model_info or {}

        _api_base: Final = get_api_base(
            model=model or "",
            optional_params=raw_litellm_params,
        )

        self._hidden_params: dict[str, object] = {
            "model_id": (_model_info.get("id", None)),
            **(
                {"anthropic_auth_type": "claude_subscription"}
                if custom_llm_provider == "anthropic"
                and raw_litellm_params.get("anthropic_auth_type") == "claude_subscription"
                else {}
            ),
            "api_base": _api_base,
            **({} if response_cost is None else {"response_cost": response_cost}),
        }  # returned as x-litellm-model-id response header in proxy

        self._hidden_params["additional_headers"] = process_response_headers(
            _response_headers or {}
        )  # GUARANTEE OPENAI HEADERS IN RESPONSE

        self._response_headers = _response_headers
        self._response_cost_pending = False
        self.response_id: str | None = None
        self._ollama_response_ids = OllamaResponseIdNormalizer()
        self.received_model_id: str | None = None
        self.logging_loop = None
        self.rules = Rules()
        self.stream_options = stream_options or getattr(logging_obj, "stream_options", None)
        self.messages = getattr(logging_obj, "messages", None)
        self.sent_stream_usage = False
        self.send_stream_usage = True if self.check_send_stream_usage(self.stream_options) else False
        self.caller_requested_stream_usage: Final = (
            self.check_send_stream_usage(getattr(logging_obj, "stream_options", None))
            and getattr(logging_obj, "stream_usage_injected", False) is not True
        )
        self.proxy_drops_choiceless_chunks: Final = getattr(logging_obj, "stream_usage_stripped", False) is True
        self.tool_call = False
        self.tool_call_choice_indices: frozenset[int] = frozenset()
        # keep track of the returned chunks - used for calculating the input/output tokens for stream options
        self.chunks: list[ModelResponseStream] = []
        self._repeated_messages_count = 1
        self.is_function_call = self.check_is_function_call(logging_obj=logging_obj)
        self.created: int | None = None
        self._last_returned_hidden_params: dict[str, object] | None = None
        self._caller_logs_whole_response = False

        _cached_logging_provider: Final = self.logging_obj.model_call_details.get("custom_llm_provider", None)
        self._cached_logging_llm_provider: str | None = _cached_logging_provider
        added_model_prefix: Final = (
            f"{_cached_logging_provider}/"
            if custom_llm_provider == "openai" and custom_llm_provider != _cached_logging_provider
            else ""
        )
        self._cached_model_prefix: Final = added_model_prefix or recorded_model_prefix
        self._cached_model_name: str = added_model_prefix + (model or "")

        # Snapshot assumes self._hidden_params is populated from litellm_params
        # at init and never mutated during the stream. If that ever changes,
        # this cache must be removed.
        self._base_hidden_params: dict[str, object] = {
            **self._hidden_params,
            "response_cost": response_cost,
        }

        self._post_streaming_hooks: list | None = None

    def _check_max_streaming_duration(self) -> None:
        """Raise litellm.Timeout if the stream has exceeded LITELLM_MAX_STREAMING_DURATION_SECONDS."""
        from litellm.constants import LITELLM_MAX_STREAMING_DURATION_SECONDS

        if LITELLM_MAX_STREAMING_DURATION_SECONDS is None:
            return
        elapsed: Final = time.time() - self._stream_created_time
        if elapsed > LITELLM_MAX_STREAMING_DURATION_SECONDS:
            raise litellm.Timeout(
                message=f"Stream exceeded max streaming duration of {LITELLM_MAX_STREAMING_DURATION_SECONDS}s (elapsed {elapsed:.1f}s)",
                model=self.model or "",
                llm_provider=self.custom_llm_provider or "",
            )

    def __iter__(self) -> Iterator["ModelResponseStream"]:
        return self

    def __aiter__(self) -> AsyncIterator["ModelResponseStream"]:
        return self

    def __enter__(self) -> "CustomStreamWrapper":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    async def __aenter__(self) -> "CustomStreamWrapper":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    def _restore_consumer_correlation_context(self, *, guarded: bool = False) -> None:
        """Restore trace_id/session_id in the *consuming* thread/task/context.

        wrapper_async() deliberately skips restoring correlation context when
        it returns a stream, so log lines emitted while the caller iterates it
        still carry this call's ids (see request_correlation_in_logs).
        wrapper() (the sync path) never stamps anything in the first place -
        see Logging.__init__'s supports_correlation_logging - so this method
        is an inert no-op for sync-created streams, harmless to call anyway
        since the class is shared between __next__ and __anext__.
        But the terminal success/failure handlers this stream dispatches to
        finish the job run on a *different* Task/thread (asyncio.create_task,
        threading.Thread, or the shared executor) - restoring there fixes up
        that detached context, not the one actually running the caller's
        `for`/`async for` loop. Call this at every point control genuinely
        returns to that consuming context: natural exhaustion (StopIteration/
        StopAsyncIteration), a raised failure, or explicit aclose(). Never let
        this raise - it must not break the caller's actual stream handling.

        guarded=True (only __del__ uses this) skips the restore unless the
        contextvars still hold the ids this stream's own call set, so a
        delayed finalizer never overwrites a different, still-active call
        that has since taken over the same Task/thread's context.
        """
        try:
            logging_obj: Final[object | None] = getattr(self, "logging_obj", None)
            if logging_obj is None:
                return
            method_name: Final = (
                "_restore_correlation_context_if_unclaimed" if guarded else "_restore_correlation_context"
            )
            restore: Final[Callable[[], object] | None] = getattr(logging_obj, method_name, None)
            if restore is not None:
                restore()
        except Exception as restore_error:  # noqa: BLE001  # best-effort cleanup; must not raise into the caller
            verbose_logger.debug("could not restore correlation context: %s", restore_error)

    def __del__(self) -> None:
        """Best-effort correlation-context cleanup for an abandoned async stream.

        Only meaningfully applies to streams created by wrapper_async(): it
        leaves contextvars "open" across the caller's iteration, so if the
        caller never fully consumes the stream - stops early, drops the
        reference, cancels it - none of the exit points
        _restore_consumer_correlation_context() is called from ever run. For a
        sync stream (wrapper()), this is a no-op in practice: wrapper() never
        stamps trace_id/session_id for sync calls in the first place (see
        Logging.__init__'s supports_correlation_logging), so there is nothing
        for this to clean up.

        This is a best-effort fallback, not a guarantee: __del__ timing is
        unpredictable (delayed by cyclic GC, not guaranteed at interpreter
        shutdown, and may run on a different thread), so this can only reduce
        how long the leak persists, not eliminate it. That's an acceptable
        trade specifically because its blast radius is bounded to the one
        asyncio Task this stream's own call ran in - each async call has its
        own copy of the contextvars, and Tasks (unlike a thread pool's worker
        threads) are never recycled across requests, so a delayed or missed
        cleanup here can never misattribute a *different* request's logs.
        guarded=True additionally ensures it never clobbers a different,
        still-active call's context within that same Task if this fires late.
        """
        self._restore_consumer_correlation_context(guarded=True)

    def close(self) -> None:
        stream_to_close: Final = cast(object, self.completion_stream)  # cast-ok: completion_stream is untyped
        self.completion_stream = None
        self._closed = True
        close_stream: Final = getattr(stream_to_close, "close", None)
        if callable(close_stream):
            try:
                result: Final = close_stream()
                if inspect.iscoroutine(result):
                    result.close()
            except Exception as e:  # noqa: BLE001  # best-effort cleanup; must not raise into the caller
                verbose_logger.debug("CustomStreamWrapper.close: error closing completion_stream: %s", e)
        self._restore_consumer_correlation_context()

    async def aclose(self):
        # Restore the consumer's outer context only after the underlying
        # provider stream's own close (and its diagnostic logging below, if
        # closing fails) completes - not before - so those log lines still
        # carry this closing stream's own trace_id/session_id.
        self._closed = True
        if self.completion_stream is not None:
            stream_to_close: Final = self.completion_stream
            self.completion_stream = None
            pending_read: Final = self._pending_upstream_read
            self._pending_upstream_read = None
            # Shield from anyio cancellation so cleanup awaits can complete.
            # Without this, CancelledError is thrown into every await during
            # task group cancellation, preventing HTTP connection release.
            with anyio.CancelScope(shield=True):
                if pending_read is not None:
                    pending_read.cancel()
                    await asyncio.gather(pending_read, return_exceptions=True)
                try:
                    if hasattr(stream_to_close, "aclose"):
                        await stream_to_close.aclose()
                    elif hasattr(stream_to_close, "close"):
                        result: Final = stream_to_close.close()
                        if result is not None:
                            await result
                except BaseException as e:
                    verbose_logger.debug(
                        "CustomStreamWrapper.aclose: error closing completion_stream: %s",
                        e,
                    )
        self._restore_consumer_correlation_context()

    def arm_disconnect_drain(self) -> None:
        """Keep the provider stream readable when the consumer is cancelled mid-read.

        Reads then run in a task the consumer awaits through ``asyncio.shield``, so a
        cancellation (a client disconnect tearing down the proxy's response task)
        stops the wait instead of unwinding the provider's async generators, and
        ``disconnect_drain_target`` can hand the stream to a drain that reads it to
        the terminal usage chunk the provider billed. ``aclose`` still aborts it.
        """
        self._drains_upstream_on_disconnect = True

    @property
    def drains_upstream_on_disconnect(self) -> bool:
        return self._drains_upstream_on_disconnect

    def disconnect_drain_target(self) -> "CustomStreamWrapper | None":
        """The stream to read to its end after the consumer left, or None when there is nothing to drain."""
        if not self._drains_upstream_on_disconnect or self._closed or not is_async_iterable(self.completion_stream):
            return None
        if not self.chunks or self.logging_obj.model_call_details.get("has_dispatched_final_stream_success"):
            return None
        return self

    def final_usage(self) -> object:
        """The usage the provider reported on the chunks read so far, None when it reported none."""
        return _reported_total_usage(chunks=self.chunks)

    def report_disconnect_drain(self, last: object, error: Exception | None = None) -> None:
        """Called once a disconnect drain read this stream to its end (``last`` is its final item) or to ``error``."""

    def _next_sync_upstream_chunk(self) -> object:
        return next(self.completion_stream)

    def _every_expected_choice_finished(self) -> bool:
        if self.received_finish_reason is None:
            return False
        optional_params: Final = as_str_mapping(getattr(self.logging_obj, "optional_params", None))
        requested: Final = optional_params.get("n") if optional_params is not None else None
        started: Final = {choice.index for choice in chain.from_iterable(chunk.choices for chunk in self.chunks)}
        expected: Final = started.union(range(requested if isinstance(requested, int) else 0))
        return expected <= {_CLOSING_CHOICE_INDEX, *self.received_finish_reasons}

    def _warn_connection_lost_after_finish(self, e: Exception) -> None:
        verbose_logger.warning(
            "%s stream lost its upstream connection after finish_reason=%s, ending it normally: %s: %s",
            self.custom_llm_provider,
            self.received_finish_reason,
            type(e).__name__,
            e,
        )

    def _read_sync_chunk(self) -> object:
        try:
            return self._finish_holder.read(self._next_sync_upstream_chunk)
        except (httpx.ReadError, httpx.RemoteProtocolError) as e:
            if not self._every_expected_choice_finished():
                raise
            self._warn_connection_lost_after_finish(e)
            raise StopIteration from e

    async def _anext_upstream_chunk(self) -> object:
        stream: Final[object] = self.completion_stream
        if not isinstance(stream, AsyncIterable):
            raise StopAsyncIteration
        if self._upstream_iterator is None or self._upstream_iterator_source is not stream:
            self._upstream_iterator_source = stream
            self._upstream_iterator = cast(  # cast-ok: provider streams yield untyped chunks
                "AsyncIterable[object]", stream
            ).__aiter__()
        if not self._drains_upstream_on_disconnect:
            return await self._upstream_iterator.__anext__()
        pending: Final = self._pending_upstream_read or asyncio.ensure_future(
            _read_upstream_chunk(self._upstream_iterator)
        )
        self._pending_upstream_read = pending
        try:
            chunk: Final = await asyncio.shield(pending)
        except asyncio.CancelledError:
            if pending.cancelled():
                self._pending_upstream_read = None
            raise
        except Exception:
            self._pending_upstream_read = None
            raise
        self._pending_upstream_read = None
        if chunk is _ASYNC_ITER_EXHAUSTED:
            raise StopAsyncIteration
        return chunk

    def check_send_stream_usage(self, stream_options: Mapping[str, object] | None):
        return stream_options is not None and stream_options.get("include_usage", False) is True

    def check_is_function_call(self, logging_obj) -> bool:
        from litellm.litellm_core_utils.prompt_templates.common_utils import (
            is_function_call,
        )

        if hasattr(logging_obj, "optional_params") and isinstance(logging_obj.optional_params, dict):
            if is_function_call(logging_obj.optional_params):
                return True

        return False

    def process_chunk(self, chunk: str):
        """
        NLP Cloud streaming returns the entire response, for each chunk. Process this, to only return the delta.
        """
        try:
            chunk = chunk.strip()
            self.complete_response = self.complete_response.strip()

            chunk = chunk.removeprefix(self.complete_response)

            self.complete_response += chunk
            return chunk
        except Exception as e:
            raise e

    def raise_on_model_repetition(self) -> None:
        """
        Fixes - https://github.com/BerriAI/litellm/issues/5158

        if the model enters a loop and starts repeating the same chunk again, break out of loop and raise an internalservererror - allows for retries.

        Raises - InternalServerError, if LLM enters infinite loop while streaming
        """
        if len(self.chunks) < 2:
            return

        # Providers like Vertex Gemini (Flash / Flash Lite with web search) emit
        # metadata-only / usage-only chunks with no choices. These get stored in
        # self.chunks but carry no comparable content, so skip repetition detection.
        if not self.chunks[-1].choices or not self.chunks[-2].choices:
            return

        last_content: Final = self.chunks[-1].choices[0].delta.content

        if (
            not isinstance(last_content, str) or len(last_content) <= 2
        ):  # ignore empty content - https://github.com/BerriAI/litellm/issues/5158#issuecomment-2287156946
            self._repeated_messages_count = 1
            return

        second_to_last_content: Final = self.chunks[-2].choices[0].delta.content

        if last_content == second_to_last_content:
            self._repeated_messages_count += 1
        else:
            self._repeated_messages_count = 1

        if self._repeated_messages_count >= litellm.REPEATED_STREAMING_CHUNK_LIMIT:
            # All last n chunks are identical
            raise litellm.InternalServerError(
                message=f"The model is repeating the same chunk = {last_content}.",
                model="",
                llm_provider="",
            )

    def check_special_tokens(self, chunk: object, finish_reason: str | None):
        """
        Output parse <s> / </s> special tokens for sagemaker + hf streaming.
        """
        hold = False
        if self.custom_llm_provider != "sagemaker":
            return hold, chunk

        if finish_reason:
            for token in self.special_tokens:
                if json_contains(chunk, token):
                    chunk = require_attributes(chunk, _Replaceable, "replace").replace(token, "")
            return hold, chunk

        if self.sent_first_chunk is True:
            return hold, chunk

        curr_chunk = concatenated(self.holding_chunk, chunk)
        curr_chunk = curr_chunk.strip()

        for token in self.special_tokens:
            if len(curr_chunk) < len(token) and curr_chunk in token:
                hold = True
                self.holding_chunk = curr_chunk
            elif len(curr_chunk) >= len(token):
                if token in curr_chunk:
                    self.holding_chunk = curr_chunk.replace(token, "")
                    hold = True
            else:
                pass

        if hold is False:  # reset
            self.holding_chunk = ""
        return hold, curr_chunk

    def handle_predibase_chunk(self, chunk: object):
        try:
            if not isinstance(chunk, str):
                chunk = require_attributes(chunk, _Decodable, "decode").decode(
                    "utf-8"
                )  # DO NOT REMOVE this: This is required for HF inference API + Streaming
            text = ""
            is_finished = False
            finish_reason = ""
            print_verbose(f"chunk: {chunk}")
            if chunk.startswith("data:"):
                data_json: Final = _DECODED_JSON.validate_python(json.loads(chunk[5:]))
                print_verbose(f"data json: {data_json}")
                if json_contains(data_json, "token") and json_contains(subscript(data_json, "token"), "text"):
                    text = subscript(subscript(data_json, "token"), "text")
                data_lookup: Final = require_attributes(data_json, _ParamsLookupLike, "get")
                if data_lookup.get("details", False) and require_attributes(
                    subscript(data_json, "details"), _ParamsLookupLike, "get"
                ).get("finish_reason", False):
                    is_finished = True
                    finish_reason = subscript(subscript(data_json, "details"), "finish_reason")
                elif data_lookup.get("generated_text", False):  # if full generated text exists, then stream is complete
                    text = ""  # don't return the final bos token
                    is_finished = True
                    finish_reason = "stop"
                elif data_lookup.get("error", False):
                    raise Exception(data_lookup.get("error", None))
                return {
                    "text": text,
                    "is_finished": is_finished,
                    "finish_reason": finish_reason,
                }
            elif "error" in chunk:
                raise ValueError(chunk)
            return {
                "text": text,
                "is_finished": is_finished,
                "finish_reason": finish_reason,
            }
        except Exception as e:
            raise e

    def handle_nlp_cloud_chunk(self, chunk):
        text = ""
        is_finished = False
        finish_reason = ""
        try:
            if self.model and "dolphin" in self.model:
                chunk = self.process_chunk(chunk=chunk)
            else:
                data_json: Final = _DECODED_JSON.validate_python(json.loads(chunk))
                chunk = subscript(data_json, "generated_text")
            text = chunk
            if json_contains(text, "[DONE]"):
                text = require_attributes(text, _Replaceable, "replace").replace("[DONE]", "")
                is_finished = True
                finish_reason = "stop"
            return {
                "text": text,
                "is_finished": is_finished,
                "finish_reason": finish_reason,
            }
        except Exception:
            raise ValueError(f"Unable to parse response. Original response: {chunk}")

    def handle_aleph_alpha_chunk(self, chunk):
        chunk = chunk.decode("utf-8")
        data_json: Final = _DECODED_JSON.validate_python(json.loads(chunk))
        try:
            text: Final = subscript(subscript(subscript(data_json, "completions"), 0), "completion")
            is_finished: Final = True
            finish_reason: Final = "stop"
            return {
                "text": text,
                "is_finished": is_finished,
                "finish_reason": finish_reason,
            }
        except Exception:
            raise ValueError(f"Unable to parse response. Original response: {chunk}")

    def handle_replicate_chunk(self, chunk):
        try:
            text = ""
            is_finished = False
            finish_reason = ""
            if "output" in chunk:
                text = chunk["output"]
            if "status" in chunk:
                if chunk["status"] == "succeeded":
                    is_finished = True
                    finish_reason = "stop"
            elif chunk.get("error", None):
                raise Exception(chunk["error"])
            return {
                "text": text,
                "is_finished": is_finished,
                "finish_reason": finish_reason,
            }
        except Exception:
            raise ValueError(f"Unable to parse response. Original response: {chunk}")

    def handle_openai_chat_completion_chunk(self, chunk):
        try:
            str_line: Final = chunk
            text = ""
            is_finished = False
            finish_reason = None
            logprobs = None
            if str_line and str_line.choices and len(str_line.choices) > 0:
                if str_line.choices[0].delta is not None and str_line.choices[0].delta.content is not None:
                    text = str_line.choices[0].delta.content
                else:  # function/tool calling chunk - when content is None. in this case we just return the original chunk from openai
                    pass
                if str_line.choices[0].finish_reason:
                    is_finished = True  # check if str_line._hidden_params["is_finished"] is True
                    str_line_hidden_params: Final = get_hidden_params(str_line)
                    is_finished_from_hidden_params: Final = (
                        str_line_hidden_params.get("is_finished") if str_line_hidden_params is not None else None
                    )
                    if isinstance(is_finished_from_hidden_params, bool):
                        is_finished = is_finished_from_hidden_params
                    finish_reason = str_line.choices[0].finish_reason

                # checking for logprobs
                if hasattr(str_line.choices[0], "logprobs") and str_line.choices[0].logprobs is not None:
                    logprobs = str_line.choices[0].logprobs
                else:
                    logprobs = None

            usage: Final[object] = getattr(str_line, "usage", None)
            copilot_usage: Final[object] = (
                getattr(str_line, "copilot_usage", None)
                if "github_copilot" in (self._cached_logging_llm_provider, self.custom_llm_provider)
                and isinstance(str_line, BaseModel)
                else None
            )
            payload: Final[dict[str, object] | None] = (
                usage.model_dump(exclude_unset=True)
                if copilot_usage is not None and isinstance(usage, BaseModel)
                else None
            )
            normalized_usage: Final = (
                chat_usage_with_copilot_cache(payload, copilot_usage) if payload is not None else None
            )

            return {
                "text": text,
                "is_finished": is_finished,
                "finish_reason": finish_reason,
                "logprobs": logprobs,
                "original_chunk": str_line,
                "usage": normalized_usage if normalized_usage is not payload else usage,
                "copilot_usage_normalized": normalized_usage is not payload,
                "chunk_choice_fields": _non_null_upstream_choice_fields(str_line, STREAM_CHUNK_CHOICE_FIELDS),
            }
        except Exception as e:
            raise e

    def handle_azure_text_completion_chunk(self, chunk: object):
        try:
            text = ""
            is_finished = False
            finish_reason = None
            choices: Final[Sequence[_TextCompletionChoiceLike]] = getattr(chunk, "choices", [])
            _raise_on_text_completion_abort(choices)
            if len(choices) > 0:
                text = choices[0].text
                if choices[0].finish_reason is not None:
                    is_finished = True
                    finish_reason = choices[0].finish_reason
            return {
                "text": text,
                "is_finished": is_finished,
                "finish_reason": finish_reason,
            }

        except Exception as e:
            raise e

    def _surfaced_error(self, error: Exception) -> Exception:
        if not isinstance(error, UpstreamAbortError):
            return error
        return litellm.InternalServerError(
            message=error.message, model=self.logging_obj.model, llm_provider=self.custom_llm_provider
        )

    def handle_openai_text_completion_chunk(self, chunk: object):
        try:
            text = ""
            is_finished = False
            finish_reason = None
            usage = None
            choices: Final[Sequence[_TextCompletionChoiceLike]] = getattr(chunk, "choices", [])
            _raise_on_text_completion_abort(choices)
            if len(choices) > 0:
                text = choices[0].text
                if choices[0].finish_reason is not None:
                    is_finished = True
                    finish_reason = choices[0].finish_reason
            usage = getattr(chunk, "usage", None)
            choice_index: Final = _upstream_choice_index(chunk)
            return {
                "text": text,
                "is_finished": is_finished,
                "finish_reason": finish_reason,
                "usage": usage,
                "chunk_choice_fields": _non_null_upstream_choice_fields(
                    chunk, self._streamed_chunk_choice_field_names()
                ),
                "choice_index": choice_index,
                "sibling_finish_reason": finish_reason if choice_index != _CLOSING_CHOICE_INDEX else None,
            }

        except Exception as e:
            raise e

    def handle_triton_stream(self, chunk: object):
        try:
            if isinstance(chunk, dict):
                parsed_response = chunk
            elif isinstance(chunk, (str, bytes)):
                if isinstance(chunk, bytes):
                    chunk = chunk.decode("utf-8")
                if "text_output" in chunk:
                    response = CustomStreamWrapper.strip_sse_data_from_chunk(chunk) or ""
                    response = response.strip()
                    parsed_response = decoded_json_object(_DECODED_JSON.validate_python(json.loads(response)))
                else:
                    return {
                        "text": "",
                        "is_finished": False,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                    }
            else:
                print_verbose(f"chunk: {chunk} (Type: {type(chunk)})")
                raise ValueError(f"Unable to parse response. Original response: {chunk}")
            text: Final = parsed_response.get("text_output", "")
            finish_reason: Final = parsed_response.get("stop_reason")
            is_finished: Final = parsed_response.get("is_finished", False)
            return {
                "text": text,
                "is_finished": is_finished,
                "finish_reason": finish_reason,
                "prompt_tokens": parsed_response.get("input_token_count", 0),
                "completion_tokens": parsed_response.get("generated_token_count", 0),
            }
        except Exception as e:
            raise e

    def _served_openrouter_model(self) -> str | None:
        if self.custom_llm_provider == LlmProviders.OPENROUTER.value or (
            self.custom_llm_provider == "cached_response"
            and self.logging_obj.model_call_details.get("custom_llm_provider") == LlmProviders.OPENROUTER.value
        ):
            return self._provider_response_model
        return None

    def model_response_creator(
        self,
        chunk: dict[str, object] | None = None,
        hidden_params: Mapping[str, object] | None = None,
        delta: Delta | None = None,
    ) -> ModelResponseStream:
        _model: Final = self._served_openrouter_model() or self._cached_model_name
        _logging_obj_llm_provider: Final = self._cached_logging_llm_provider
        recorded_model_prefix: Final = (
            {LITELLM_MODEL_PREFIX_HIDDEN_PARAM: self._cached_model_prefix}
            if self._cached_model_prefix and _model == self._cached_model_name
            else {}
        )

        if chunk is not None:
            chunk.pop("model", None)
        chunk_fields: Final[Mapping[str, object]] = {k: v for k, v in chunk.items() if k != "stream"} if chunk else {}
        args: Final = _keyword_fields({"model": _model, **chunk_fields})

        model_response: Final = (
            ModelResponseStream(**args)
            if delta is None
            else ModelResponseStream(**args, choices=[StreamingChoices(delta=delta)])
        )
        if self.response_id is not None:
            model_response.id = self.response_id
        elif model_response.id:
            self.response_id = model_response.id
        if self.system_fingerprint is not None:
            model_response.system_fingerprint = self.system_fingerprint

        if (
            self.created is not None
        ):  # maintain same 'created' across all chunks - https://github.com/BerriAI/litellm/issues/11437
            model_response.created = self.created
        else:
            self.created = model_response.created

        # Spread order is load-bearing: _base_hidden_params (model_id, api_base, ...)
        # must win over both caller-supplied hidden_params and the computed
        # custom_llm_provider/created_at values, so it comes last.
        if hidden_params is not None:
            model_response.hidden_params = {
                **hidden_params,
                "custom_llm_provider": _logging_obj_llm_provider,
                "created_at": time.time(),
                **recorded_model_prefix,
                **self._base_hidden_params,
            }
        else:
            model_response.hidden_params = {
                "custom_llm_provider": _logging_obj_llm_provider,
                "created_at": time.time(),
                **recorded_model_prefix,
                **self._base_hidden_params,
            }

        if len(model_response.choices) > 0 and getattr(model_response.choices[0], "delta") is not None:
            # do nothing, if object instantiated
            pass
        else:
            model_response.choices = [StreamingChoices(finish_reason=None)]
        return self._ollama_response_ids.apply(model_response)

    def is_delta_empty(self, delta: Delta) -> bool:
        is_empty = True
        if delta.content or delta.tool_calls is not None or delta.function_call is not None:
            is_empty = False
        return is_empty

    def set_model_id(self, id: str, model_response: ModelResponseStream) -> ModelResponseStream:
        """
        Set the model id and response id to the given id.

        Ensure model id is always the same across all chunks.

        If a valid ID is received in any chunk, use it for the response.
        """
        if self.response_id is None and id and isinstance(id, str) and id.strip():
            self.response_id = id

        if id and isinstance(id, str) and id.strip():
            self.received_model_id = id
            model_response.hidden_params["received_model_id"] = id

        if self.response_id is not None and isinstance(self.response_id, str):
            model_response.id = self.response_id
        return model_response

    def copy_model_response_level_provider_specific_fields(
        self,
        original_chunk: object,
        model_response: ModelResponseStream,
    ) -> ModelResponseStream:
        """
        Copy provider_specific_fields from original_chunk to model_response.
        """
        provider_specific_fields: Final = getattr(original_chunk, "provider_specific_fields", None)
        if provider_specific_fields is not None:
            model_response.provider_specific_fields = provider_specific_fields
            if model_response.provider_specific_fields is not None:
                _apply_provider_fields(model_response, model_response.provider_specific_fields)
        return model_response

    def is_chunk_non_empty(
        self,
        completion_obj: Mapping[str, object],
        model_response: ModelResponseStream,
        response_obj: Mapping[str, object],
    ) -> bool:
        if (
            "content" in completion_obj
            and (isinstance(completion_obj["content"], str) and len(completion_obj["content"]) > 0)
            or (
                "tool_calls" in completion_obj
                and completion_obj["tool_calls"] is not None
                and _entry_len(completion_obj, "tool_calls") > 0
            )
            or ("function_call" in completion_obj and completion_obj["function_call"] is not None)
            or (
                "tool_calls" in model_response.choices[0].delta
                and model_response.choices[0].delta.tool_calls is not None
                and len(model_response.choices[0].delta.tool_calls) > 0
            )
            or (
                "function_call" in model_response.choices[0].delta
                and model_response.choices[0].delta["function_call"] is not None
            )
            or (
                "reasoning_content" in model_response.choices[0].delta
                and model_response.choices[0].delta.reasoning_content is not None
            )
            or (model_response.choices[0].delta.provider_specific_fields is not None)
            or (
                "provider_specific_fields" in model_response
                and model_response.choices[0].delta.provider_specific_fields is not None
            )
            or ("provider_specific_fields" in response_obj and response_obj["provider_specific_fields"] is not None)
            or (
                "annotations" in model_response.choices[0].delta
                and model_response.choices[0].delta.annotations is not None
            )
            or (
                _response_choice_index(response_obj) not in self._choice_indexes_given_role
                and hasattr(model_response.choices[0].delta, "role")
                and model_response.choices[0].delta.role is not None
            )
            or (getattr(model_response.choices[0].delta, "reasoning_items", None) is not None)
            or getattr(model_response.choices[0].delta, "thinking_blocks", None)
            or getattr(model_response.choices[0].delta, "reasoning_details", None)
            or getattr(model_response.choices[0].delta, "refusal", None)
            or _later_upstream_choice_carries_payload_its_finish_does_not_relay(
                response_obj.get("original_chunk"), self._streamed_chunk_choice_field_names()
            )
        ):
            return True
        else:
            return False

    def strip_role_from_delta(self, model_response: ModelResponseStream) -> ModelResponseStream:
        """
        Strip the role from the delta.
        """
        if self._claim_role_for_choice(model_response.choices[0].index):
            model_response.choices[0].delta["role"] = "assistant"
        elif hasattr(model_response.choices[0].delta, "role"):
            _initial_delta: Final = without(model_response.choices[0].delta.model_dump(), "role")
            set_extra_attribute(model_response.choices[0], "delta", Delta(**_keyword_fields(_initial_delta)))
        return model_response

    def _prebuilt_plain_delta(self, chunk: object) -> Delta | None:
        if (
            not self._openai_handler_receives_chunk_objects
            or not isinstance(chunk, (ChatCompletionChunk, ModelResponseStream))
            or not chunk.choices
        ):
            return None
        upstream_delta: Final = cast(  # cast-ok: [LIT006] runtime delta may be absent
            ChoiceDelta | Delta | None,
            chunk.choices[0].delta,
        )
        if (
            upstream_delta is None
            or upstream_delta.function_call is not None
            or upstream_delta.tool_calls is not None
            or self._has_any_special_delta_attributes(upstream_delta)
        ):
            return None
        return _delta_from_upstream(upstream_delta)

    def _claim_role_for_choice(self, choice_index: int | None) -> bool:
        index: Final = 0 if choice_index is None else choice_index
        if index in self._choice_indexes_given_role:
            return False
        self._choice_indexes_given_role = self._choice_indexes_given_role | {index}
        self.sent_first_chunk = True
        return True

    def _set_role_on_fresh_delta(self, model_response: ModelResponseStream) -> None:
        first_choice_claimed: Final = self._claim_role_for_choice(model_response.choices[0].index)
        for choice in model_response.choices[1:]:
            set_extra_attribute(
                choice.delta, "role", "assistant" if self._claim_role_for_choice(choice.index) else None
            )
        delta: Final = model_response.choices[0].delta
        if first_choice_claimed:
            set_extra_attribute(delta, "role", "assistant")
            return
        if not _holds_only_scalars(delta):
            self.strip_role_from_delta(model_response)
            return
        set_extra_attribute(delta, "role", None)
        if "provider_specific_fields" not in delta.model_fields_set:
            delta.provider_specific_fields = None

    def _has_special_delta_content(self, model_response: ModelResponseStream) -> bool:
        """
        Check if the delta contains special content types (tool_calls, function_call, audio, or image).
        """
        if len(model_response.choices) == 0:
            return False

        delta: Final = model_response.choices[0].delta

        # Check for tool_calls or function_call
        if (
            getattr(delta, TOOL_CALLS_ATTRIBUTE, None) is not None
            or getattr(delta, FUNCTION_CALL_ATTRIBUTE, None) is not None
        ):
            return True

        # Check for audio
        if hasattr(delta, AUDIO_ATTRIBUTE) and getattr(delta, AUDIO_ATTRIBUTE, None) is not None:
            return True

        # Check for image
        if hasattr(delta, IMAGE_ATTRIBUTE) and getattr(delta, IMAGE_ATTRIBUTE, None) is not None:
            return True

        return False

    def _handle_special_delta_content(self, model_response: ModelResponseStream) -> ModelResponseStream:
        """
        Handle special delta content types by stripping role and returning the response.
        """
        return self.strip_role_from_delta(model_response)

    def _has_special_delta_attribute(self, delta: object, attribute_name: str) -> bool:
        """
        Check if delta has a specific attribute and it's not None.
        """
        return delta is not None and stored_attribute(delta, attribute_name) is not None

    def _copy_delta_attribute(self, source_delta: object, target_delta: object, attribute_name: str) -> None:
        """
        Copy a specific attribute from source delta to target delta.
        """
        setattr(target_delta, attribute_name, getattr(source_delta, attribute_name))

    def _has_any_special_delta_attributes(self, delta: object) -> bool:
        """
        Check if delta has any special attributes (audio, image).
        """
        special_attributes: Final = [AUDIO_ATTRIBUTE, IMAGE_ATTRIBUTE]
        for attribute in special_attributes:
            if self._has_special_delta_attribute(delta, attribute):
                return True
        return False

    def _handle_special_delta_attributes(self, delta: object, model_response: "ModelResponseStream") -> None:
        """
        Handle special delta attributes (audio, image) by copying them to model_response.
        """
        special_attributes: Final = [AUDIO_ATTRIBUTE, IMAGE_ATTRIBUTE, "provider_specific_fields"]
        for attribute in special_attributes:
            if self._has_special_delta_attribute(delta, attribute):
                self._copy_delta_attribute(delta, model_response.choices[0].delta, attribute)

    def return_processed_chunk_logic(  # noqa: C901
        self,
        completion_obj: dict[str, object],
        model_response: ModelResponseStream,
        response_obj: Mapping[str, Any],
        plain_delta_created: bool = False,
    ):
        from litellm.litellm_core_utils.core_helpers import (
            preserve_upstream_non_openai_attributes,
        )

        response_fields: Final[Mapping[str, object]] = response_obj
        is_chunk_non_empty: Final = self.is_chunk_non_empty(completion_obj, model_response, response_obj)
        upstream_chunk_choice_fields: Final = _released_chunk_choice_fields(
            as_str_mapping(response_fields.get("chunk_choice_fields")) or _NO_UPSTREAM_CHOICE_FIELDS
        )
        chunk_choice_fields: Final = self._take_carried_chunk_choice_fields(response_obj, upstream_chunk_choice_fields)
        sibling_finish_reason: Final[str | None] = response_obj.get("sibling_finish_reason")

        if is_chunk_non_empty:  # cannot set content of an OpenAI Object to be an empty string
            self.raise_on_model_repetition()
            hold, model_response_str = self.check_special_tokens(
                chunk=completion_obj["content"],
                finish_reason=model_response.choices[0].finish_reason,
            )  # filter out bos/eos tokens from openai-compatible hf endpoints

            if hold is False:
                ## check if openai/azure chunk
                original_chunk: Final[object] = response_fields.get("original_chunk", None)
                if original_chunk:
                    upstream_chunk: Final = require_attributes(original_chunk, _UpstreamChunkLike, "choices")
                    if len(upstream_chunk.choices) > 0:
                        upstream_choice: Final = (
                            original_chunk.choices[0]
                            if plain_delta_created
                            and isinstance(original_chunk, (ChatCompletionChunk, ModelResponseStream))
                            and len(original_chunk.choices) == 1
                            else None
                        )
                        upstream_delta: Final = cast(  # cast-ok: [LIT006] runtime delta may be absent
                            ChoiceDelta | Delta | None,
                            getattr(upstream_choice, "delta", None),
                        )
                        upstream_choice_extra_keys: Final = frozenset(
                            (upstream_choice.__pydantic_extra__ or {}) if upstream_choice is not None else ()
                        )
                        upstream_logprobs: Final[object] = getattr(upstream_choice, "logprobs", None)
                        can_reuse_choice: Final = (
                            upstream_choice is not None
                            and upstream_delta is not None
                            and "enhancements" not in upstream_choice_extra_keys
                            and upstream_logprobs is None
                            and _holds_only_scalars(upstream_delta)
                        )
                        if can_reuse_choice and upstream_choice is not None:
                            set_extra_attribute(model_response.choices[0], "finish_reason", None)
                            set_extra_attribute(model_response.choices[0], "index", upstream_choice.index)
                            _prepend_upstream_choice_extras(
                                model_response.choices[0],
                                upstream_choice,
                                upstream_choice_extra_keys
                                - _STREAMING_CHOICE_KEYS
                                - _closing_only_fields_to_hold_back(original_chunk, upstream_choice),
                            )
                        else:
                            choices: Final[list[StreamingChoices]] = []
                            for choice in upstream_chunk.choices:
                                try:
                                    if isinstance(choice, BaseModel):
                                        choices.append(
                                            StreamingChoices(
                                                **_keyword_fields(
                                                    without(
                                                        choice.model_dump(),
                                                        "finish_reason",
                                                        "logprobs",
                                                        *_closing_only_fields_to_hold_back(original_chunk, choice),
                                                    )
                                                ),  # for mistral etc. which return a value in their last chunk (not-openai compatible).
                                                logprobs=getattr(choice, "logprobs", None),
                                            )
                                        )
                                except Exception:
                                    choices.append(StreamingChoices())
                            setattr(model_response, "choices", choices)
                    else:
                        return
                    model_response.system_fingerprint = upstream_chunk.system_fingerprint
                    set_extra_attribute(model_response, "citations", stored_attribute(upstream_chunk, "citations"))
                    preserve_upstream_non_openai_attributes(
                        model_response=model_response,
                        original_chunk=original_chunk,
                    )

                    self._set_role_on_fresh_delta(model_response)
                    if verbose_logger.isEnabledFor(logging.DEBUG):
                        verbose_logger.debug(
                            "model_response.choices[0].delta: %s",
                            model_response.choices[0].delta,
                        )
                else:
                    ## else
                    completion_obj["content"] = model_response_str
                    _index: Final = _delta_choice_index(completion_obj, response_obj)
                    if self._claim_role_for_choice(_index if isinstance(_index, int) else 0):
                        completion_obj["role"] = "assistant"
                    if response_obj.get("provider_specific_fields") is not None:
                        completion_obj["provider_specific_fields"] = response_obj["provider_specific_fields"]
                    model_response.choices[0].delta = Delta(**_keyword_fields(completion_obj))
                    if _index is not None:
                        set_extra_attribute(model_response.choices[0], "index", _index)

                _apply_choice_fields(model_response.choices[0], chunk_choice_fields)
                if sibling_finish_reason is not None:
                    self._finish_sibling_choice(model_response.choices[0], sibling_finish_reason)
                elif response_obj.get("is_finished"):
                    self._apply_finish_choice_fields(model_response.choices[0], VLLM_FINISH_CHOICE_FIELDS)
                self._relay_batched_sibling_choices(model_response, response_obj)
                self._optional_combine_thinking_block_in_choices(model_response=model_response)

                return model_response
            else:
                return
        elif sibling_finish_reason is not None:
            sibling_chunk: Final = _choice_fields_chunk(
                model_response, _response_choice_index(response_obj), chunk_choice_fields
            )
            sibling_chunk.choices[0].delta = Delta(content=None)
            self._finish_sibling_choice(sibling_chunk.choices[0], sibling_finish_reason)
            self._relay_batched_sibling_choices(sibling_chunk, response_obj)
            return sibling_chunk
        elif self.received_finish_reason is not None:
            chunk_upstream_index: Final = _response_choice_index(response_obj)
            if chunk_choice_fields and (
                self._holds_choice_fields_until_text(response_obj)
                or self._streams_past_the_pending_finish(model_response, response_obj, chunk_upstream_index)
            ):
                self.carried_chunk_choice_fields = MappingProxyType(
                    {**self.carried_chunk_choice_fields, chunk_upstream_index: chunk_choice_fields}
                )
            else:
                another_choice_fields_chunk: Final = self._another_choice_fields_chunk(
                    model_response, response_obj, chunk_choice_fields
                )
                if another_choice_fields_chunk is not None:
                    self._relay_batched_sibling_choices(another_choice_fields_chunk, response_obj)
                    return another_choice_fields_chunk
            if self.sent_last_chunk is True:
                # Bedrock returns the guardrail trace in the last chunk - we want to return this here
                if self.custom_llm_provider == "bedrock" and "trace" in model_response:
                    return model_response

                if getattr(model_response, "usage", None) is not None:
                    payload_choices: Final = [choice for choice in model_response.choices if _carries_payload(choice)]
                    if not payload_choices and self.custom_llm_provider == LlmProviders.BEDROCK.value:
                        self._record_usage_only_chunk(model_response)
                        return
                    return model_response.model_copy(
                        update={"choices": [*payload_choices, *self._batched_sibling_choices(response_obj)]}
                    )
                return self._batched_sibling_chunk(model_response, response_obj)
            # flush any remaining holding chunk
            if len(self.holding_chunk) > 0:
                if model_response.choices[0].delta.content is None:
                    model_response.choices[0].delta.content = self.holding_chunk
                else:
                    model_response.choices[0].delta.content = (
                        self.holding_chunk + model_response.choices[0].delta.content
                    )
                self.holding_chunk = ""
            # if delta is None
            _is_delta_empty: Final = self.is_delta_empty(delta=model_response.choices[0].delta)

            # Preserve custom attributes from original chunk (applies to both
            # empty and non-empty delta final chunks).
            _original_chunk: Final[object] = response_fields.get("original_chunk", None)
            if _original_chunk is not None:
                preserve_upstream_non_openai_attributes(
                    model_response=model_response,
                    original_chunk=_original_chunk,
                )
                _keep_single_upstream_choice_extras(model_response, response_obj)

            if _is_delta_empty:
                is_first_chunk: Final = not self.sent_first_chunk
                finishes_its_own_choice: Final = _response_choice_index(response_obj) == model_response.choices[0].index
                model_response.choices[0].delta = Delta(
                    content=self._close_open_think_block(),
                    role=(
                        "assistant"
                        if finishes_its_own_choice and self._claim_role_for_choice(model_response.choices[0].index)
                        else None
                    ),
                )
                if is_first_chunk:
                    self._add_mcp_list_tools_to_first_chunk(model_response)
                # get any function call arguments
                model_response.choices[0].finish_reason = self._normalize_tool_call_finish_reason(
                    map_finish_reason(
                        finish_reason=self.received_finish_reasons.get(
                            model_response.choices[0].index, self.received_finish_reason
                        )
                    ),
                    model_response.choices[0].index,
                )  # ensure consistent output to openai
                self._apply_finish_choice_fields(model_response.choices[0])
                if (
                    response_obj.get("is_finished")
                    and _response_choice_index(response_obj) == model_response.choices[0].index
                ):
                    _apply_choice_fields(model_response.choices[0], chunk_choice_fields)
                self._relay_batched_sibling_choices(model_response, response_obj)

                self.sent_last_chunk = True

            return model_response
        elif self._has_special_delta_content(model_response):
            return self._handle_special_delta_content(model_response)
        elif chunk_choice_fields and litellm.post_call_rules:
            self.carried_chunk_choice_fields = MappingProxyType(
                {**self.carried_chunk_choice_fields, _response_choice_index(response_obj): chunk_choice_fields}
            )
            return self._batched_sibling_chunk(model_response, response_obj)
        elif chunk_choice_fields:
            choice_fields_chunk: Final = _choice_fields_chunk(
                model_response, _response_choice_index(response_obj), chunk_choice_fields
            )
            self._relay_batched_sibling_choices(choice_fields_chunk, response_obj)
            return choice_fields_chunk
        elif (batched_sibling_chunk := self._batched_sibling_chunk(model_response, response_obj)) is not None:
            return batched_sibling_chunk
        else:
            if hasattr(model_response, "usage"):
                self.chunks.append(model_response)
            return

    def _optional_combine_thinking_block_in_choices(self, model_response: ModelResponseStream) -> None:
        """
        UI's Like OpenWebUI expect to get 1 chunk with <think>...</think> tags in the chunk content

        In place updates the model_response object with reasoning_content in content with <think>...</think> tags

        Enabled when `merge_reasoning_content_in_choices=True` passed in request params


        """
        if self.merge_reasoning_content_in_choices is not True:
            return
        delta: Final = model_response.choices[0].delta
        self._merged_away_empty_reasoning = _has_only_empty_reasoning(model_response)
        reasoning_content: Final = getattr(delta, "reasoning_content", None) or ""
        content: Final = delta.content or ""
        ends_thinking: Final = bool(content or delta.tool_calls or delta.function_call)
        inside_think_block: Final = self.sent_first_thinking_block and not self.sent_last_thinking_block
        opening: Final = "<think>" if reasoning_content and not inside_think_block else ""
        closing: Final = "</think>" if ends_thinking and (reasoning_content or inside_think_block) else ""
        if hasattr(delta, "reasoning_content"):
            del delta.reasoning_content
        if not reasoning_content and not closing:
            return
        delta.content = opening + reasoning_content + closing + content
        self.sent_first_thinking_block = True
        self.sent_last_thinking_block = bool(closing)
        self._emitted_disqualifying_content = self._emitted_disqualifying_content or bool(reasoning_content)

    def _is_empty_reasoning_keepalive(self, chunk: ModelResponseStream) -> bool:
        return _carries_no_token(chunk) and (self._merged_away_empty_reasoning or _has_only_empty_reasoning(chunk))

    def _close_open_think_block(self) -> str | None:
        if not self.sent_first_thinking_block or self.sent_last_thinking_block:
            return None
        self.sent_last_thinking_block = True
        return "</think>"

    def _dispatch_provider_chunk(
        self,
        chunk: object,
        model_response: ModelResponseStream,
        completion_obj: dict[str, object],
    ) -> _ProviderChunkResult:
        response_obj: dict[str, Any] = {}
        if isinstance(chunk, ModelResponseStream) and self._is_registered_custom_provider():
            _has_content: Final = bool(
                chunk.choices
                and chunk.choices[0].delta is not None
                and (chunk.choices[0].delta.content or chunk.choices[0].delta.tool_calls)
            )
            self._record_finishes(chunk)
            if self.received_finish_reason is not None:
                if not _has_content:
                    raise StopIteration
            if chunk.choices and chunk.choices[0].finish_reason:
                self.received_finish_reason = chunk.choices[0].finish_reason
                if not _has_content:
                    return _ProviderChunkEarlyReturn(None)
                # Strip finish_reason from the content chunk so it appears
                # only on the trailing empty-delta chunk (OpenAI spec).
                # finish_reason_handler() will emit the proper terminal chunk.
                chunk.choices[0].finish_reason = None
            return _ProviderChunkEarlyReturn(chunk)

        chunk_fields: Final = as_str_mapping(chunk)
        generic_chunk: Final = chunk_fields if isinstance(chunk_fields, dict) else None
        has_only_generic_fields: Final = generic_chunk is not None and generic_chunk_has_all_required_fields(
            chunk=generic_chunk
        )
        if has_only_generic_fields or self._is_registered_custom_provider():
            if self.received_finish_reason is not None:
                _chunk_has_content: Final = generic_chunk is not None and (
                    bool(generic_chunk.get("text", ""))
                    or generic_chunk.get("tool_use") is not None
                    # Usage-only final chunks are valid and needed to surface
                    # finish_reason/usage to downstream translators.
                    or generic_chunk.get("usage") is not None
                )
                if not _chunk_has_content and (
                    generic_chunk is None or "provider_specific_fields" not in generic_chunk
                ):
                    raise StopIteration
            anthropic_response_obj: Final[GChunk] = cast(GChunk, _generic_chunk_fields(chunk))
            shape_error: Final = (
                None if has_only_generic_fields else generic_chunk_shape_error(chunk, anthropic_response_obj)
            )
            if shape_error is not None:
                raise ValueError(
                    f"Streaming chunk from {self.custom_llm_provider} is not a GenericStreamingChunk: {shape_error}"
                )
            generic_finish_reason: Final = anthropic_response_obj.get("finish_reason", "")
            completion_obj["content"] = anthropic_response_obj.get("text", "")
            if anthropic_response_obj.get("is_finished", False) and not _has_null_finish_reason(anthropic_response_obj):
                self.received_finish_reason = generic_finish_reason or self.intermittent_finish_reason or "stop"

            if generic_finish_reason:
                self.intermittent_finish_reason = generic_finish_reason

            generic_usage: Final = anthropic_response_obj.get("usage")
            if generic_usage is not None:
                setattr(
                    model_response,
                    "usage",
                    litellm.Usage(**generic_usage),
                )

            if "tool_use" in anthropic_response_obj and anthropic_response_obj["tool_use"] is not None:
                completion_obj["tool_calls"] = [anthropic_response_obj["tool_use"]]

            if (
                "provider_specific_fields" in anthropic_response_obj
                and anthropic_response_obj["provider_specific_fields"] is not None
            ):
                _apply_provider_fields(model_response, anthropic_response_obj["provider_specific_fields"])

            response_obj = cast(dict[str, object], chunk)
        elif self.model == "replicate" or self.custom_llm_provider == "replicate":
            response_obj = self.handle_replicate_chunk(chunk)
            completion_obj["content"] = response_obj["text"]
            if response_obj["is_finished"]:
                self.received_finish_reason = response_obj["finish_reason"]
        elif self.custom_llm_provider and self.custom_llm_provider == "predibase":
            response_obj = self.handle_predibase_chunk(chunk)
            completion_obj["content"] = response_obj["text"]
            if response_obj["is_finished"]:
                self.received_finish_reason = response_obj["finish_reason"]
        elif self.custom_llm_provider and self.custom_llm_provider == "vllm":
            vllm_output: Final = require_attributes(
                subscript(require_attributes(subscript(chunk, 0), _VllmRequestOutputLike, "outputs").outputs, 0),
                _VllmCompletionOutputLike,
                "text",
            )
            completion_obj["content"] = vllm_output.text
        elif (
            self.custom_llm_provider and self.custom_llm_provider == "aleph_alpha"
        ):  # aleph alpha doesn't provide streaming
            response_obj = self.handle_aleph_alpha_chunk(chunk)
            completion_obj["content"] = response_obj["text"]
            if response_obj["is_finished"]:
                self.received_finish_reason = response_obj["finish_reason"]
        elif self.custom_llm_provider == "nlp_cloud":
            try:
                response_obj = self.handle_nlp_cloud_chunk(chunk)
                completion_obj["content"] = response_obj["text"]
                if response_obj["is_finished"]:
                    self.received_finish_reason = response_obj["finish_reason"]
            except Exception as e:
                if self.received_finish_reason:
                    raise e
                else:
                    if self.sent_first_chunk is False:
                        raise Exception("An unknown error occurred with the stream")
                    self.received_finish_reason = "stop"
        elif self.custom_llm_provider == "vertex_ai" and not isinstance(chunk, ModelResponseStream):
            vertex_chunk: Final = cast(_VertexChunkLike, chunk)
            import proto

            if hasattr(vertex_chunk, "candidates") is True:
                try:
                    try:
                        completion_obj["content"] = vertex_chunk.text
                    except Exception as e:
                        original_exception: Final = e
                        if "Part has no text." in str(e):
                            ## check for function calling
                            function_call: Final = vertex_chunk.candidates[0].content.parts[0].function_call

                            args_dict: Final = {}

                            # Check if it's a RepeatedComposite instance
                            for key, val in function_call.args.items():
                                if isinstance(
                                    val,
                                    proto.marshal.collections.repeated.RepeatedComposite,
                                ):
                                    # If so, convert to list
                                    args_dict[key] = [v for v in val]
                                else:
                                    args_dict[key] = val

                            try:
                                args_str: Final = json.dumps(args_dict)
                            except Exception as e:
                                raise e
                            _delta_obj: Final = litellm.utils.Delta(
                                content=None,
                                tool_calls=[
                                    {
                                        "id": f"call_{uuid.uuid4()}",
                                        "function": {
                                            "arguments": args_str,
                                            "name": function_call.name,
                                        },
                                        "type": "function",
                                    }
                                ],
                            )
                            _streaming_response: Final = StreamingChoices(delta=_delta_obj)
                            _model_response: Final = ModelResponseStream()
                            _model_response.choices = [_streaming_response]
                            response_obj = {"original_chunk": _model_response}
                        else:
                            raise original_exception
                    if (
                        hasattr(vertex_chunk.candidates[0], "finish_reason")
                        and vertex_chunk.candidates[0].finish_reason.name != "FINISH_REASON_UNSPECIFIED"
                    ):  # every non-final chunk in vertex ai has this
                        self.received_finish_reason = map_finish_reason(vertex_chunk.candidates[0].finish_reason.name)
                except Exception:
                    if vertex_chunk.candidates[0].finish_reason.name == "SAFETY":
                        raise Exception(f"The response was blocked by VertexAI. {vertex_chunk}")
            else:
                completion_obj["content"] = str(vertex_chunk)
        elif self.custom_llm_provider == "petals":
            if self.completion_stream is None or len(self.completion_stream) == 0:
                if self.received_finish_reason is not None:
                    raise StopIteration
                else:
                    self.received_finish_reason = "stop"
            chunk_size = 30
            stream = cast(Any, self.completion_stream)
            new_chunk = stream[:chunk_size]
            completion_obj["content"] = new_chunk
            self.completion_stream = stream[chunk_size:]
        elif self.custom_llm_provider == "triton":
            response_obj = self.handle_triton_stream(chunk)
            completion_obj["content"] = response_obj["text"]
            print_verbose(f"completion obj content: {completion_obj['content']}")
            if response_obj["is_finished"]:
                self.received_finish_reason = response_obj["finish_reason"]
        elif self.custom_llm_provider == "text-completion-openai":
            response_obj = self.handle_openai_text_completion_chunk(chunk)
            completion_obj["content"] = response_obj["text"]
            print_verbose(f"completion obj content: {completion_obj['content']}")
            self._record_finishes(chunk)
            if response_obj["is_finished"] and response_obj["sibling_finish_reason"] is None:
                self.received_finish_reason = response_obj["finish_reason"]
            if response_obj["usage"] is not None:
                _text_completion_usage: Final = require_attributes(
                    _DECODED_JSON.validate_python(response_obj["usage"]),
                    _TokenTotalsLike,
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                )
                setattr(
                    model_response,
                    "usage",
                    litellm.Usage(
                        prompt_tokens=_text_completion_usage.prompt_tokens,
                        completion_tokens=_text_completion_usage.completion_tokens,
                        total_tokens=_text_completion_usage.total_tokens,
                    ),
                )
        elif self.custom_llm_provider == "text-completion-codestral":
            if not isinstance(chunk, str):
                raise ValueError(f"chunk is not a string: {chunk}")
            response_obj = cast(
                dict[str, object],
                litellm.CodestralTextCompletionConfig().chunk_parser(chunk),
            )
            completion_obj["content"] = response_obj["text"]
            print_verbose(f"completion obj content: {completion_obj['content']}")
            if response_obj["is_finished"]:
                self.received_finish_reason = response_obj["finish_reason"]
            if "usage" in response_obj is not None:
                _codestral_usage: Final = require_attributes(
                    _DECODED_JSON.validate_python(response_obj["usage"]),
                    _TokenTotalsLike,
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                )
                setattr(
                    model_response,
                    "usage",
                    litellm.Usage(
                        prompt_tokens=_codestral_usage.prompt_tokens,
                        completion_tokens=_codestral_usage.completion_tokens,
                        total_tokens=_codestral_usage.total_tokens,
                    ),
                )
        elif self.custom_llm_provider == "azure_text":
            response_obj = self.handle_azure_text_completion_chunk(chunk)
            completion_obj["content"] = response_obj["text"]
            print_verbose(f"completion obj content: {completion_obj['content']}")
            if response_obj["is_finished"]:
                self.received_finish_reason = response_obj["finish_reason"]
        elif self.custom_llm_provider == "cached_response":
            cached_chunk: Final = cast(ModelResponseStream, chunk)
            cached_choice: Final = cached_chunk.choices[0] if cached_chunk.choices else None
            chunk_finish_reason: Final = cached_choice.finish_reason if cached_choice is not None else None
            response_obj = {
                "text": cached_choice.delta.content if cached_choice is not None else None,
                "is_finished": chunk_finish_reason is not None,
                "finish_reason": chunk_finish_reason,
                "original_chunk": cached_chunk,
                "tool_calls": cached_choice.delta.tool_calls if cached_choice is not None else None,
            }

            completion_obj["content"] = response_obj["text"]
            if response_obj["tool_calls"] is not None:
                completion_obj["tool_calls"] = response_obj["tool_calls"]
            print_verbose(f"completion obj content: {completion_obj['content']}")
            if hasattr(cached_chunk, "id"):
                model_response.id = cached_chunk.id
                self.response_id = cached_chunk.id
            if hasattr(cached_chunk, "system_fingerprint"):
                self.system_fingerprint = cached_chunk.system_fingerprint
            self._record_finishes(cached_chunk)
            if response_obj["is_finished"] and _upstream_choice_index(cached_chunk) == _CLOSING_CHOICE_INDEX:
                self.received_finish_reason = response_obj["finish_reason"]
            elif response_obj["is_finished"]:
                response_obj["sibling_finish_reason"] = response_obj["finish_reason"]
        else:  # openai / azure chat model
            self.uses_openai_chat_stream = True
            if isinstance(chunk, (ChatCompletionChunk, ModelResponseStream)):
                self._openai_handler_receives_chunk_objects = True
            if isinstance(chunk, ChatCompletionChunk) and any(
                str(choice.finish_reason) == "abort" for choice in chunk.choices or ()
            ):
                raise litellm.InternalServerError(
                    message="Upstream generation aborted (finish_reason=abort)",
                    model=chunk.model,
                    llm_provider=self.custom_llm_provider,
                )
            if self.custom_llm_provider in [
                LlmProviders.AZURE.value,
                LlmProviders.AZURE_AI.value,
            ]:
                upstream_model: Final = (
                    chunk.model
                    if isinstance(chunk, BaseModel) and has_attributes(chunk, _ModelNamedChunkLike, "model")
                    else None
                )
                if upstream_model is not None:
                    self.model = upstream_model
            response_obj = self.handle_openai_chat_completion_chunk(chunk)
            if response_obj is None:
                return _ProviderChunkEarlyReturn(None)
            completion_obj["content"] = response_obj["text"]
            self.intermittent_finish_reason = response_obj.get("finish_reason", None)
            self.received_any_finish_reason |= response_obj["finish_reason"] is not None
            if response_obj["is_finished"]:
                if response_obj["finish_reason"] == "error":
                    raise Exception(
                        f"{self.custom_llm_provider} raised a streaming error - finish_reason: error, no content string given. Received Chunk={response_obj}"
                    )
                if _upstream_choice_index(chunk) == _CLOSING_CHOICE_INDEX:
                    self.received_finish_reason = response_obj["finish_reason"]
                else:
                    response_obj["sibling_finish_reason"] = response_obj["finish_reason"]
            self._record_finishes(chunk)
            if response_obj.get("original_chunk", None) is not None:
                if hasattr(response_obj["original_chunk"], "id"):
                    model_response = self.set_model_id(response_obj["original_chunk"].id, model_response)
                if hasattr(response_obj["original_chunk"], "system_fingerprint"):
                    model_response.system_fingerprint = response_obj["original_chunk"].system_fingerprint
                    self.system_fingerprint = response_obj["original_chunk"].system_fingerprint
            if response_obj["logprobs"] is not None:
                model_response.choices[0].logprobs = CHOICE_LOGPROBS_OR_JSON.validate_python(response_obj["logprobs"])

            if response_obj["usage"] is not None:
                if isinstance(response_obj["usage"], dict):
                    setattr(
                        model_response,
                        "usage",
                        _usage_from_payload(response_obj["usage"]),
                    )
                elif isinstance(response_obj["usage"], Usage):
                    setattr(
                        model_response,
                        "usage",
                        response_obj["usage"],
                    )
                elif isinstance(response_obj["usage"], BaseModel):
                    setattr(
                        model_response,
                        "usage",
                        litellm.Usage(**response_obj["usage"].model_dump()),
                    )
        return _ProviderChunkParsed(response_obj)

    def chunk_creator(self, chunk: object):
        if isinstance(chunk, ModelResponseStream) and chunk.provider_specific_fields:
            self.logging_obj.record_native_bedrock_guardrail(chunk.provider_specific_fields)
        if self.custom_llm_provider != "cached_response" and isinstance(
            chunk, (ChatCompletionChunk, ModelResponseStream)
        ):
            self._ollama_response_ids.observe(chunk)
        if has_attributes(chunk, _IdentifiedChunkLike, "id"):
            self.response_id = chunk.id
        if self._ollama_response_ids.response_id is not None:
            self.response_id = self._ollama_response_ids.response_id
        provider_response_model: Final = _provider_response_model(chunk)
        if provider_response_model is not None:
            self._provider_response_model = provider_response_model
        upstream_provider: Final = _provider_upstream_provider(chunk)
        if self._upstream_provider is None and upstream_provider is not None:
            self._upstream_provider = upstream_provider
        prebuilt_delta: Final = self._prebuilt_plain_delta(chunk)
        plain_delta_created: bool = prebuilt_delta is not None  # rebind-ok: the first chunk builds its delta below
        model_response = self.model_response_creator(
            hidden_params=_provider_hidden_params(
                chunk,
                self._provider_response_model,
                self._upstream_provider,
            ),
            delta=prebuilt_delta,
        )
        response_obj: Mapping[str, object] = {}
        try:
            # return this for all models
            completion_obj: Final[dict[str, object]] = {"content": ""}
            dispatch_result: Final = self._dispatch_provider_chunk(
                chunk=chunk,
                model_response=model_response,
                completion_obj=completion_obj,
            )
            if isinstance(dispatch_result, _ProviderChunkEarlyReturn):
                return _without_token_ids_under_post_call_rules(dispatch_result.value)
            response_obj = dispatch_result.response_obj

            model_response.model = self._served_openrouter_model() or self.model
            ## FUNCTION CALL PARSING
            original_chunk: Final = response_obj.get("original_chunk") if response_obj is not None else None
            if (
                original_chunk is not None
            ):  # function / tool calling branch - only set for openai/azure compatible endpoints
                # enter this branch when no content has been passed in response
                if has_attributes(original_chunk, _IdentifiedChunkLike, "id"):
                    model_response = self.set_model_id(original_chunk.id, model_response)
                if stored_attribute(original_chunk, "provider_specific_fields") is not None:
                    model_response = self.copy_model_response_level_provider_specific_fields(
                        original_chunk, model_response
                    )
                upstream_chunk: Final = require_attributes(original_chunk, _UpstreamChunkLike, "choices")
                if upstream_chunk.choices and len(upstream_chunk.choices) > 0:
                    self.tool_call_choice_indices |= _tool_calling_choice_indices(upstream_chunk.choices[1:])
                    delta: Final = upstream_chunk.choices[0].delta
                    if delta is not None and (delta.function_call is not None or delta.tool_calls is not None):
                        try:
                            model_response.system_fingerprint = upstream_chunk.system_fingerprint
                            ## AZURE - check if arguments is not None
                            if delta.function_call is not None:
                                if delta.function_call.arguments is None:
                                    delta.function_call.arguments = ""
                            elif delta.tool_calls is not None:
                                if isinstance(delta.tool_calls, list):
                                    for t in delta.tool_calls:
                                        if hasattr(t, "functions") and hasattr(
                                            attribute_or_none(t, "functions"), "arguments"
                                        ):
                                            if t.function.arguments is None:
                                                t.function.arguments = ""
                            _json_delta: Final[_DeltaDumpDict] = delta.model_dump()
                            if "role" not in _json_delta or _json_delta["role"] is None:
                                _json_delta["role"] = "assistant"  # mistral's api returns role as None
                            if "tool_calls" in _json_delta and isinstance(_json_delta["tool_calls"], list):
                                for tool in _json_delta["tool_calls"]:
                                    if (
                                        isinstance(tool, dict)
                                        and "function" in tool
                                        and isinstance(tool["function"], dict)
                                        and ("type" not in tool or tool["type"] is None)
                                    ):
                                        # if function returned but type set to None - mistral's api returns type: None
                                        tool["type"] = "function"
                            model_response.choices[0].delta = Delta(**_json_delta)
                            if model_response.choices[0].delta.tool_calls:
                                self.tool_call = True
                                self.tool_call_choice_indices |= {_response_choice_index(response_obj)}
                        except Exception as e:
                            verbose_logger.exception(
                                "litellm.CustomStreamWrapper.chunk_creator(): Exception occured - %s", e
                            )
                            model_response.choices[0].delta = Delta()
                    elif self._has_any_special_delta_attributes(delta):
                        self._handle_special_delta_attributes(delta, model_response)
                    elif prebuilt_delta is None:
                        plain_delta: Final = _delta_from_upstream(delta)
                        model_response.choices[0].delta = plain_delta if plain_delta is not None else Delta()
                        plain_delta_created = plain_delta is not None  # rebind-ok: the first chunk builds its delta
                else:
                    if isinstance(original_chunk, BaseModel):
                        if not self.sent_first_chunk:
                            self._hold_attributes_before_first_choice(original_chunk)
                        elif (
                            self.send_stream_usage is True
                            and isinstance(original_chunk, ChatCompletionChunk)
                            and original_chunk.usage is not None
                        ):
                            self._usage_chunk_attributes = MappingProxyType(
                                {**self._usage_chunk_attributes, **_provider_attributes(original_chunk)}
                            )
                    if (upstream_metrics := stored_attribute(original_chunk, STREAM_USAGE_METRICS_FIELD)) is not None:
                        set_extra_attribute(model_response, STREAM_USAGE_METRICS_FIELD, upstream_metrics)
                    if self.send_stream_usage is True:
                        model_response.choices = []
                        if not self.proxy_drops_choiceless_chunks:
                            self._release_attributes_before_first_choice(model_response)
                        return model_response
                    self._record_usage_only_chunk(model_response=model_response)
                    return
            ## CHECK FOR TOOL USE

            if "tool_calls" in completion_obj and _entry_len(completion_obj, "tool_calls") > 0:
                if self.is_function_call is True:  # user passed in 'functions' param
                    completion_obj["function_call"] = subscript(subscript(completion_obj["tool_calls"], 0), "function")
                    completion_obj["tool_calls"] = None

                self.tool_call = True
                self.tool_call_choice_indices |= {_response_choice_index(response_obj)}

            chunk_usage: Final = (
                None if response_obj.get("copilot_usage_normalized") is True else getattr(chunk, "usage", None)
            )
            if isinstance(chunk_usage, Usage):
                model_response.usage = chunk_usage
                if self.custom_llm_provider == LlmProviders.BEDROCK.value:
                    served_tier: Final = stored_attribute(chunk, "service_tier")
                    if isinstance(served_tier, str) and served_tier:
                        set_extra_attribute(model_response, "service_tier", served_tier)
            elif isinstance(chunk_usage, BaseModel):
                model_response.usage = Usage(**_keyword_fields(chunk_usage.model_dump()))

            ## RETURN ARG
            if isinstance(chunk, ModelResponseStream) and chunk.provider_specific_fields:
                self.copy_model_response_level_provider_specific_fields(chunk, model_response)
            result: Final = self.return_processed_chunk_logic(
                completion_obj=completion_obj,
                model_response=model_response,
                response_obj=response_obj,
                plain_delta_created=plain_delta_created,
            )
            if result is not None:
                self._release_attributes_before_first_choice(result)
            return _without_token_ids_under_post_call_rules(result)

        except StopIteration:
            raise StopIteration
        except UpstreamAbortError:
            raise
        except Exception as e:
            traceback.format_exc()
            setattr(e, "message", str(e))
            raise self._map_stream_exception(e)

    def set_logging_event_loop(self, loop: asyncio.AbstractEventLoop):
        """
        import litellm, asyncio

        loop = asyncio.get_event_loop() # 👈 gets the current event loop

        response = litellm.completion(.., stream=True)

        response.set_logging_event_loop(loop=loop) # 👈 enables async_success callbacks for sync logging

        for chunk in response:
            ...
        """
        self.logging_loop = loop

    async def _call_post_streaming_deployment_hook(self, chunk):
        """
        Call the post-call streaming deployment hook for callbacks.

        This allows callbacks to modify streaming chunks before they're returned.
        """
        try:
            import litellm
            from litellm.integrations.custom_logger import CustomLogger
            from litellm.types.utils import CallTypes

            if self._post_streaming_hooks is None:
                self._post_streaming_hooks = [
                    cb
                    for cb in litellm.callbacks
                    if isinstance(cb, CustomLogger) and hasattr(cb, "async_post_call_streaming_deployment_hook")
                ]

            if not self._post_streaming_hooks:
                return chunk

            request_data: Final = self.logging_obj.model_call_details
            call_type_str: Final = self.logging_obj.call_type

            try:
                typed_call_type = CallTypes(call_type_str)
            except ValueError:
                typed_call_type = None

            for callback in self._post_streaming_hooks:
                result = await callback.async_post_call_streaming_deployment_hook(
                    request_data=request_data,
                    response_chunk=chunk,
                    call_type=typed_call_type,
                )
                if result is not None:
                    chunk = result

            return chunk
        except Exception as e:
            from litellm._logging import verbose_logger

            verbose_logger.exception("Error in post-call streaming deployment hook: %s", e)
            return chunk

    def _add_mcp_list_tools_to_first_chunk(self, chunk: ModelResponseStream) -> ModelResponseStream:
        """
        Add mcp_list_tools from _hidden_params to the first chunk's delta.provider_specific_fields.

        This method checks if MCP metadata with mcp_list_tools is stored in _hidden_params
        and adds it to the first chunk's delta.provider_specific_fields.
        """
        try:
            # Check if MCP metadata should be added to first chunk
            if not hasattr(self, "_hidden_params") or not self._hidden_params:
                return chunk

            mcp_metadata: Final = self._hidden_params.get("mcp_metadata")
            if not mcp_metadata or not isinstance(mcp_metadata, dict):
                return chunk

            # Only add mcp_list_tools to first chunk (not tool_calls or tool_results)
            mcp_list_tools: Final = mcp_metadata.get("mcp_list_tools")
            if not mcp_list_tools:
                return chunk

            # Add mcp_list_tools to delta.provider_specific_fields
            if hasattr(chunk, "choices") and chunk.choices:
                for choice in chunk.choices:
                    if isinstance(choice, StreamingChoices) and hasattr(choice, "delta") and choice.delta:
                        # Get existing provider_specific_fields or create new dict
                        provider_fields = getattr(choice.delta, "provider_specific_fields", None) or {}

                        # Add only mcp_list_tools to first chunk
                        provider_fields["mcp_list_tools"] = mcp_list_tools

                        # Set the provider_specific_fields
                        setattr(choice.delta, "provider_specific_fields", provider_fields)

        except Exception as e:
            from litellm._logging import verbose_logger

            verbose_logger.exception("Error adding MCP list tools to first chunk: %s", e)

        return chunk

    def _add_mcp_metadata_to_final_chunk(self, chunk: ModelResponseStream) -> ModelResponseStream:
        """
        Add MCP metadata from _hidden_params to the final chunk's delta.provider_specific_fields.

        This method checks if MCP metadata is stored in _hidden_params and adds it to
        the chunk's delta.provider_specific_fields, similar to how RAG adds search results.
        """
        try:
            # Check if MCP metadata should be added to final chunk
            if not hasattr(self, "_hidden_params") or not self._hidden_params:
                return chunk

            mcp_metadata: Final = self._hidden_params.get("mcp_metadata")
            if not mcp_metadata:
                return chunk

            # Add MCP metadata to delta.provider_specific_fields
            if hasattr(chunk, "choices") and chunk.choices:
                for choice in chunk.choices:
                    if isinstance(choice, StreamingChoices) and hasattr(choice, "delta") and choice.delta:
                        # Get existing provider_specific_fields or create new dict
                        provider_fields = getattr(choice.delta, "provider_specific_fields", None) or {}

                        # Add MCP metadata
                        if isinstance(mcp_metadata, dict):
                            provider_fields.update(mcp_metadata)

                        # Set the provider_specific_fields
                        setattr(choice.delta, "provider_specific_fields", provider_fields)

        except Exception as e:
            from litellm._logging import verbose_logger

            verbose_logger.exception("Error adding MCP metadata to final chunk: %s", e)

        return chunk

    def cache_streaming_response(self, processed_chunk, cache_hit: bool):
        """
        Caches the streaming response
        """
        if not cache_hit and self.logging_obj.llm_caching_handler is not None:
            self.logging_obj.llm_caching_handler.sync_add_streaming_response_to_cache(processed_chunk)

    async def async_cache_streaming_response(self, processed_chunk, cache_hit: bool):
        """
        Caches the streaming response
        """
        if not cache_hit and self.logging_obj.llm_caching_handler is not None:
            await self.logging_obj.llm_caching_handler.add_streaming_response_to_cache(processed_chunk)

    def run_success_logging_and_cache_storage(self, processed_chunk: object, cache_hit: bool):
        """
        Runs success logging in a thread and adds the response to the cache
        """
        if litellm.disable_streaming_logging is True:
            """
            [NOT RECOMMENDED]
            Set this via `litellm.disable_streaming_logging = True`.

            Disables streaming logging.
            """
            return
        ## ASYNC LOGGING
        # Create an event loop for the new thread
        if self.logging_loop is not None:
            future: Final = asyncio.run_coroutine_threadsafe(
                self.logging_obj.async_success_handler(processed_chunk, None, None, cache_hit),
                loop=self.logging_loop,
            )
            future.result()
        else:
            asyncio.run(self.logging_obj.async_success_handler(processed_chunk, None, None, cache_hit))
        ## SYNC LOGGING — only for sync SDK entrypoints; async proxy paths export via async_success_handler
        litellm_params: Final = require_attributes(
            _DECODED_JSON.validate_python(self.logging_obj.model_call_details.get("litellm_params", {})),
            _ParamsLookupLike,
            "get",
        )
        if self.logging_obj.is_sync_litellm_request(litellm_params):
            self.logging_obj.success_handler(processed_chunk, None, None, cache_hit)

    @property
    def finish_evidence(self) -> FinishEvidence:
        return FinishEvidence(
            by_choice=self.received_finish_reasons,
            unindexed=None if self.received_finish_reasons else self.received_finish_reason,
        )

    def _record_finishes(self, upstream_chunk: object) -> None:
        received: Final = _finish_reasons_by_index(upstream_chunk)
        if not received:
            return
        self.received_finish_reasons = MappingProxyType({**self.received_finish_reasons, **received})
        self.received_finish_choice_fields = MappingProxyType(
            {
                **self.received_finish_choice_fields,
                **{
                    index: _upstream_choice_fields_at(upstream_chunk, index, STREAM_FINISH_CHOICE_FIELDS)
                    for index in received
                },
            }
        )

    def _choice_called_tools(self, index: int) -> bool:
        if self.tool_call_choice_indices:
            return index in self.tool_call_choice_indices
        return self.tool_call

    def _is_registered_custom_provider(self) -> bool:
        return self.custom_llm_provider in litellm._custom_providers

    def _normalize_tool_call_finish_reason(self, finish_reason: str, index: int) -> str:
        if (
            finish_reason == "stop"
            and self._choice_called_tools(index)
            and index not in self.stored_finish_reason_indices
        ):
            return "tool_calls"
        return finish_reason

    def _apply_finish_choice_fields(
        self, choice: StreamingChoices, fields: Sequence[str] = STREAM_FINISH_CHOICE_FIELDS
    ) -> None:
        received: Final = self.received_finish_choice_fields.get(choice.index, _NO_UPSTREAM_CHOICE_FIELDS)
        _apply_choice_fields(choice, {field: received[field] for field in fields if field in received})

    def _finish_sibling_choice(self, choice: StreamingChoices, finish_reason: str) -> None:
        choice.finish_reason = self._normalize_tool_call_finish_reason(  # rebind-ok: chunks are built in place here
            map_finish_reason(finish_reason), choice.index
        )
        self._apply_finish_choice_fields(choice)

    def _relay_batched_sibling_choices(
        self, model_response: ModelResponseStream, response_obj: Mapping[str, object]
    ) -> None:
        upstream_chunk: Final = response_obj.get("original_chunk")
        handled_indices: Final = (_CLOSING_CHOICE_INDEX, model_response.choices[0].index)
        sibling_finish_reasons: Final = {
            index: finish_reason
            for index, finish_reason in _finish_reasons_by_index(upstream_chunk).items()
            if index not in handled_indices
        }
        emitted_indices: Final = frozenset(choice.index for choice in model_response.choices)
        model_response.choices.extend(
            self._sibling_choice(upstream_chunk, index, index in sibling_finish_reasons)
            for index in sorted(
                {
                    *sibling_finish_reasons,
                    *_later_choice_indices_carrying_chunk_fields(
                        upstream_chunk, self._released_chunk_choice_field_names()
                    ),
                }
            )
            if index not in emitted_indices
        )
        for choice in model_response.choices:
            if choice.index in sibling_finish_reasons:
                self._finish_sibling_choice(choice, sibling_finish_reasons[choice.index])

    def _batched_sibling_choices(self, response_obj: Mapping[str, object]) -> Sequence[StreamingChoices]:
        upstream_chunk: Final = response_obj.get("original_chunk")
        sibling_finish_reasons: Final = {
            index: finish_reason
            for index, finish_reason in _finish_reasons_by_index(upstream_chunk).items()
            if index != _CLOSING_CHOICE_INDEX
        }
        sibling_choices: Final = [
            self._sibling_choice(upstream_chunk, index, index in sibling_finish_reasons)
            for index in sorted(
                {
                    *sibling_finish_reasons,
                    *_later_choice_indices_carrying_chunk_fields(
                        upstream_chunk, self._released_chunk_choice_field_names()
                    ),
                }
            )
        ]
        for choice in sibling_choices:
            if choice.index in sibling_finish_reasons:
                self._finish_sibling_choice(choice, sibling_finish_reasons[choice.index])
        return sibling_choices

    def _batched_sibling_chunk(
        self, model_response: ModelResponseStream, response_obj: Mapping[str, object]
    ) -> ModelResponseStream | None:
        sibling_choices: Final = self._batched_sibling_choices(response_obj)
        if not sibling_choices:
            return None
        return model_response.model_copy(update={"choices": sibling_choices})

    def _streamed_chunk_choice_field_names(self) -> tuple[str, ...]:
        if self.custom_llm_provider == "text-completion-openai" and self._serves_a_text_completion_call():
            return TEXT_COMPLETION_CHUNK_CHOICE_FIELDS
        return STREAM_CHUNK_CHOICE_FIELDS

    def _serves_a_text_completion_call(self) -> bool:
        return self.logging_obj.call_type in (CallTypes.text_completion.value, CallTypes.atext_completion.value)

    def _released_chunk_choice_field_names(self) -> tuple[str, ...]:
        return _field_names_released_under_rules(self._streamed_chunk_choice_field_names())

    @staticmethod
    def _holds_choice_fields_until_text(response_obj: Mapping[str, object]) -> bool:
        return bool(litellm.post_call_rules) and not response_obj.get("is_finished")

    def _streams_past_the_pending_finish(
        self, model_response: ModelResponseStream, response_obj: Mapping[str, object], upstream_index: int
    ) -> bool:
        finishing_index: Final = model_response.choices[0].index
        return (
            not self.sent_last_chunk
            and not response_obj.get("is_finished")
            and upstream_index != finishing_index
            and finishing_index in self.received_finish_choice_fields
        )

    def _sibling_choice(self, upstream_chunk: object, index: int, finishing: bool) -> StreamingChoices:
        sibling: Final = _sibling_choice_from_upstream(
            upstream_chunk,
            index,
            self._take_carried_choice_fields_at(
                index,
                _non_null_fields(
                    _upstream_choice_fields_at(upstream_chunk, index, self._released_chunk_choice_field_names())
                ),
            ),
        )
        gets_role: Final = (finishing or not self.is_delta_empty(sibling.delta)) and self._claim_role_for_choice(index)
        set_extra_attribute(sibling.delta, "role", "assistant" if gets_role else None)
        return sibling

    def _take_carried_chunk_choice_fields(
        self, response_obj: Mapping[str, object], chunk_choice_fields: Mapping[str, object]
    ) -> Mapping[str, object]:
        if not self.carried_chunk_choice_fields:
            return chunk_choice_fields
        return self._take_carried_choice_fields_at(_response_choice_index(response_obj), chunk_choice_fields)

    def _take_carried_choice_fields_at(
        self, upstream_index: int, chunk_choice_fields: Mapping[str, object]
    ) -> Mapping[str, object]:
        carried: Final = self.carried_chunk_choice_fields.get(upstream_index)
        if carried is None:
            return chunk_choice_fields
        self.carried_chunk_choice_fields = MappingProxyType(
            {index: fields for index, fields in self.carried_chunk_choice_fields.items() if index != upstream_index}
        )
        return MappingProxyType(
            {
                field: _merged_carried_field(field, carried, chunk_choice_fields)
                for field in TEXT_COMPLETION_CHUNK_CHOICE_FIELDS
                if field in carried or field in chunk_choice_fields
            }
        )

    def _another_choice_fields_chunk(
        self,
        model_response: ModelResponseStream,
        response_obj: Mapping[str, object],
        chunk_choice_fields: Mapping[str, object],
    ) -> ModelResponseStream | None:
        upstream_index: Final = _response_choice_index(response_obj)
        is_finished: Final = bool(response_obj.get("is_finished"))
        if is_finished and upstream_index == model_response.choices[0].index and not self.sent_last_chunk:
            return None
        finish_fields: Final = (
            self.received_finish_choice_fields.get(upstream_index, _NO_UPSTREAM_CHOICE_FIELDS)
            if is_finished
            else _NO_UPSTREAM_CHOICE_FIELDS
        )
        if not chunk_choice_fields and all(value is None for value in finish_fields.values()):
            return None
        return _choice_fields_chunk(
            model_response, upstream_index, MappingProxyType({**finish_fields, **chunk_choice_fields})
        )

    def finish_reason_handler(self):
        model_response: Final = self.model_response_creator(
            hidden_params=None if self.received_model_id is None else {"received_model_id": self.received_model_id}
        )
        served_tier: Final = next(
            (
                tier
                for chunk in reversed(self.chunks)
                if isinstance(tier := getattr(chunk, "service_tier", None), str) and tier
            ),
            None,
        )
        if served_tier is not None:
            setattr(model_response, "service_tier", served_tier)  # noqa: B010  # pydantic extra, not a declared field
        _finish_reason: Final = (
            self.received_finish_reason
            or self.received_finish_reasons.get(model_response.choices[0].index)
            or self.intermittent_finish_reason
        )
        sent_finish_reason: Final = _finish_reason or "stop"
        keeps_sent_finish_reason: Final = self._is_registered_custom_provider()
        mapped_finish_reason: Final = (
            sent_finish_reason if keeps_sent_finish_reason else map_finish_reason(sent_finish_reason)
        )
        model_response.choices[0].finish_reason = (
            mapped_finish_reason
            if not keeps_sent_finish_reason and finish_reason_cuts_generation_short(sent_finish_reason)
            else self._normalize_tool_call_finish_reason(mapped_finish_reason, model_response.choices[0].index)
        )
        self._apply_finish_choice_fields(model_response.choices[0])
        sent_provider_fields: Final = _provider_specific_fields_sent(model_response.choices[0])
        if sent_finish_reason != mapped_finish_reason and sent_provider_fields is not None:
            _apply_choice_fields(
                model_response.choices[0],
                {"provider_specific_fields": {**sent_provider_fields, "native_finish_reason": sent_finish_reason}},
            )
        close_tag: Final = self._close_open_think_block()
        if close_tag is not None:
            model_response.choices[0].delta.content = close_tag
        return model_response

    def _should_fail_on_clean_eof(self) -> bool:
        return (
            not self.is_mock
            and self.uses_openai_chat_stream
            and self.received_finish_reason is None
            and self.intermittent_finish_reason is None
            and not self.received_any_finish_reason
        )

    @staticmethod
    def _stream_eof_error() -> httpx.RemoteProtocolError:
        return httpx.RemoteProtocolError(
            "Stream ended before a finish_reason was received",
            request=httpx.Request(method="POST", url="https://docs.litellm.ai/docs"),
        )

    def _final_chunk_for_logging(self, processed_chunk: "ModelResponseStream") -> "ModelResponseStream | None":
        if self.received_finish_reason is not None or self.intermittent_finish_reason is not None:
            return processed_chunk
        if processed_chunk.choices[0].delta.content is None:
            return None
        return processed_chunk.model_copy(
            update={"choices": [processed_chunk.choices[0].model_copy(update={"finish_reason": None})]}
        )

    def _hold_attributes_before_first_choice(self, original_chunk: BaseModel) -> None:
        held: Final = tuple(
            (key, value)
            for key, value in upstream_non_openai_attributes(ModelResponseStream, original_chunk)
            if value is not None
        )
        self._attributes_before_first_choice = (*self._attributes_before_first_choice, *held)

    def _release_attributes_before_first_choice(self, model_response: ModelResponseStream) -> None:
        held: Final = self._attributes_before_first_choice
        if not held:
            return
        self._attributes_before_first_choice = ()
        _apply_provider_fields(
            model_response,
            {key: value for key, value in held if getattr(model_response, key, None) is None},
        )

    def _record_usage_only_chunk(self, model_response: "ModelResponseStream") -> None:
        """
        Keep provider usage-only chunks (e.g. OpenRouter's post-finish chunk, which carries a
        provider-reported cost) available to cost tracking. They are never returned to the
        caller; ``stream_options.include_usage`` only controls what the caller sees.
        """
        if getattr(model_response, "usage", None) is None:
            return
        self.chunks.append(model_response.model_copy(update={"choices": []}))

    @staticmethod
    def _resolve_provider_reported_cost(usage_cost: object) -> float | None:
        """
        Providers report usage.cost either as a number or as a breakdown object
        whose total lives under ``total_cost``.
        """
        if isinstance(usage_cost, bool):
            return None
        if isinstance(usage_cost, (int, float)):
            return float(usage_cost)
        if isinstance(usage_cost, dict):
            return CustomStreamWrapper._resolve_provider_reported_cost(usage_cost.get("total_cost"))
        return None

    @staticmethod
    def _propagate_usage_cost_to_hidden_params(
        response: "ModelResponse",
        custom_llm_provider: str | None,
        chunks: Sequence[object] = (),
    ) -> None:
        """The builder's usage only keeps declared fields, so provider blocks like usage.opencode are read off the chunks."""
        if custom_llm_provider not in _USAGE_COST_HEADER_PROVIDERS:
            return
        usages: Final = (
            getattr(response, "usage", None),
            *(chunk_usage(chunk) for chunk in reversed(chunks)),
        )
        costs: Final = (provider_reported_usage_cost(usage, custom_llm_provider) for usage in usages)
        _cost: Final = next((cost for cost in costs if cost is not None), None)
        if _cost is not None:
            if "additional_headers" not in response.hidden_params:
                response.hidden_params["additional_headers"] = {}
            response.hidden_params["additional_headers"]["llm_provider-x-litellm-response-cost"] = _cost

    def _builder_failure_response(self, error: Exception) -> ModelResponseStream | None:
        verbose_logger.warning(
            "stream_chunk_builder raised at end-of-stream (%s); logging best-effort usage from chunks.",
            str(error),
        )
        try:
            return self.model_response_creator(chunk={"usage": calculate_total_usage(chunks=self.chunks)})
        except Exception:
            return None

    def _build_complete_streaming_response(self) -> _CompleteStreamingResponse:
        try:
            return litellm.stream_chunk_builder(
                chunks=self.chunks,
                messages=self.messages,
                logging_obj=self.logging_obj,
                count_prompt_tokens=self.count_prompt_tokens,
            )
        except Exception as e:
            return self._builder_failure_response(e)

    async def _async_build_complete_streaming_response(self) -> _CompleteStreamingResponse:
        try:
            return await asyncify(litellm.stream_chunk_builder)(
                chunks=self.chunks,
                messages=self.messages,
                logging_obj=self.logging_obj,
                count_prompt_tokens=self.count_prompt_tokens,
            )
        except Exception as e:
            return self._builder_failure_response(e)

    def _set_final_chunk_usage(self, chunk: ModelResponseStream) -> None:
        reported_usage: Final = _reported_total_usage(chunks=self.chunks)
        set_hidden_param(
            chunk,
            "usage",
            UnreportedUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0)
            if reported_usage is None
            else reported_usage,
        )
        self._last_returned_hidden_params = cast(  # cast-ok: preserve dynamic mapping behavior
            dict[str, object], getattr(chunk, HIDDEN_PARAMS_ATTR)
        )

    def _maybe_set_final_chunk_usage(self, chunk: ModelResponseStream) -> None:
        if self.sent_last_chunk is True and not self.send_stream_usage:
            self._set_final_chunk_usage(chunk)

    def defer_response_cost_to_stream_end(self) -> None:
        self._response_cost_pending = True

    def _final_response_cost_needs_pricing(
        self, complete_streaming_response: ModelResponse | TextCompletionResponse | ModelResponseStream
    ) -> bool:
        if not self._response_cost_pending:
            return False
        self._response_cost_pending = False
        built_cost: Final = (get_hidden_params(complete_streaming_response) or {}).get("response_cost")
        if built_cost is not None:
            self._hidden_params["response_cost"] = built_cost
            return False
        return (
            not isinstance(complete_streaming_response, ModelResponse)
            or self.logging_obj.model_call_details.get("custom_llm_provider")
            in PROVIDERS_BILLED_FROM_THEIR_OWN_USAGE_FIELDS
        )

    def _record_final_response_cost(
        self, complete_streaming_response: ModelResponse | TextCompletionResponse | ModelResponseStream
    ) -> None:
        if self._final_response_cost_needs_pricing(complete_streaming_response):
            self._hidden_params["response_cost"] = self.logging_obj.response_cost_calculator(
                result=complete_streaming_response
            )

    async def _async_record_final_response_cost(
        self, complete_streaming_response: ModelResponse | TextCompletionResponse | ModelResponseStream
    ) -> None:
        if not self._final_response_cost_needs_pricing(complete_streaming_response):
            return
        with anyio.CancelScope(shield=True):
            self._hidden_params["response_cost"] = await asyncify(self.logging_obj.response_cost_calculator)(
                result=complete_streaming_response
            )

    def __next__(self) -> "ModelResponseStream":
        if self._closed:
            raise StopIteration
        cache_hit = False
        if self.custom_llm_provider is not None and self.custom_llm_provider == "cached_response":
            cache_hit = True
        try:
            self._check_max_streaming_duration()
        except litellm.Timeout:
            try:
                close_if_supported(cast(object, self.completion_stream))  # cast-ok: completion_stream is untyped
            except Exception as e:  # noqa: BLE001  # best-effort cleanup; the Timeout is what the caller must see
                verbose_logger.debug("CustomStreamWrapper: error closing completion_stream after max duration: %s", e)
            raise
        try:
            if self.completion_stream is None:
                self.fetch_sync_stream()

            while True:
                if (
                    isinstance(self.completion_stream, str)
                    or isinstance(self.completion_stream, bytes)
                    or isinstance(self.completion_stream, ModelResponse)
                ):
                    chunk = self.completion_stream
                else:
                    chunk = self._read_sync_chunk()
                if chunk is not None and chunk != b"":
                    print_verbose(
                        f"PROCESSED CHUNK PRE CHUNK CREATOR: {chunk.decode('utf-8', errors='replace') if isinstance(chunk, bytes) else chunk}; custom_llm_provider: {self.custom_llm_provider}"
                    )
                    response: ModelResponseStream | None = self.chunk_creator(chunk=chunk)
                    print_verbose(f"PROCESSED CHUNK POST CHUNK CREATOR: {response}")

                    if response is None:
                        continue
                    if not self._first_token_time_recorded and not self._is_empty_reasoning_keepalive(response):
                        self.logging_obj.record_first_streamed_token(datetime.datetime.now())
                        self._first_token_time_recorded = True
                    ## LOGGING
                    if not litellm.disable_streaming_logging:
                        executor.submit(
                            _with_agent_context(self.run_success_logging_and_cache_storage),
                            response,
                            cache_hit,
                        )  # log response
                    if response.choices:
                        choice = response.choices[0]
                        if isinstance(choice, StreamingChoices):
                            self._accumulate_streamed_delta(choice.delta)
                    self.rules.post_call_rules(input=self.response_uptil_now, model=self.model)
                    # HANDLE STREAM OPTIONS
                    self.chunks.append(response)

                    # Add mcp_list_tools to first chunk if present
                    if not self.sent_first_chunk and response.choices:
                        response = self._add_mcp_list_tools_to_first_chunk(response)
                        self.sent_first_chunk = True

                    # ModelResponseStream declares `usage` as a field, so
                    # hasattr(response, "usage") is always True — must check
                    # `is not None` to avoid running this path on every chunk.
                    if getattr(response, "usage", None) is not None:
                        usage_to_preserve = response.usage
                        if usage_to_preserve:
                            response_hidden_params_for_usage = cast(  # cast-ok: preserve dynamic mapping behavior
                                dict[str, object], getattr(response, HIDDEN_PARAMS_ATTR)
                            )
                            response_hidden_params_for_usage["usage"] = usage_to_preserve

                        obj_dict = {
                            key: value for key, value in response.model_dump().items() if key not in _USAGE_CHUNK_FIELDS
                        }

                        response_hidden_params_for_model = cast(  # cast-ok: preserve dynamic mapping behavior
                            Mapping[str, object], getattr(response, HIDDEN_PARAMS_ATTR)
                        )
                        response = self.model_response_creator(
                            chunk=obj_dict, hidden_params=response_hidden_params_for_model
                        )
                        ## check if empty
                        is_empty = is_model_response_stream_empty(model_response=cast(ModelResponseStream, response))

                        if is_empty:
                            continue
                    # add usage as hidden param
                    self._maybe_set_final_chunk_usage(response)
                    if self.sent_last_chunk is True and self.stream_options is None:
                        # Add MCP metadata to final chunk if present
                        response = self._add_mcp_metadata_to_final_chunk(response)
                    # RETURN RESULT
                    return response

        except StopIteration:
            if self._should_fail_on_clean_eof():
                error: Final = self._stream_eof_error()
                eof_traceback: Final = traceback.format_exc()
                self._record_partial_usage_for_failure()
                threading.Thread(
                    target=_with_agent_context(self.logging_obj.failure_handler),
                    args=(error, eof_traceback),
                ).start()
                self.close()
                self._handle_stream_fallback_error(error)
            if self.sent_last_chunk is True:
                complete_streaming_response: Final = self._build_complete_streaming_response()
                response = self._new_usage_chunk()
                logs_stream_end: Final = not self.sent_stream_usage
                if complete_streaming_response is not None:
                    self._propagate_usage_cost_to_hidden_params(
                        complete_streaming_response, self.custom_llm_provider, self.chunks
                    )

                    setattr(
                        response,
                        "usage",
                        getattr(complete_streaming_response, "usage"),
                    )
                    _stamp_served_service_tier(response, complete_streaming_response)
                    _stamp_streamed_metrics(response, complete_streaming_response)
                    _stamp_usage_cost(response, complete_streaming_response)
                    self._record_final_response_cost(complete_streaming_response)
                    try:
                        _cache_copy = complete_streaming_response.model_copy(deep=True)
                        _log_copy = complete_streaming_response.model_copy(deep=True)
                    except RuntimeError:
                        _cache_copy = complete_streaming_response.model_copy()
                        _log_copy = complete_streaming_response.model_copy()
                    self.cache_streaming_response(
                        processed_chunk=_cache_copy,
                        cache_hit=cache_hit,
                    )
                    if logs_stream_end:
                        executor.submit(
                            _with_agent_context(self.logging_obj.success_handler),
                            _log_copy,
                            cache_hit=cache_hit,
                            ends_stream=True,
                        )
                elif logs_stream_end:
                    executor.submit(
                        _with_agent_context(self.logging_obj.success_handler),
                        response,
                        cache_hit=cache_hit,
                        ends_stream=True,
                    )
                # Update hidden_params with final usage from
                # stream_chunk_builder.  Some providers (e.g. OpenRouter)
                # send usage in a chunk after finish_reason, which arrives
                # after _hidden_params["usage"] was initially set.  The
                # _hidden_params dict is the same object the user received
                # (shared by reference), so mutating it here also corrects
                # the user's copy.
                if (
                    not self.send_stream_usage
                    and complete_streaming_response is not None
                    and self._last_returned_hidden_params is not None
                ):
                    final_usage: Final = getattr(complete_streaming_response, "usage", None)
                    if final_usage is not None:
                        self._last_returned_hidden_params["usage"] = final_usage

                if self.sent_stream_usage is False and self.send_stream_usage is True:
                    self.sent_stream_usage = True
                    _apply_provider_fields_litellm_left_unset(response, self._usage_chunk_attributes)
                    return response
                self.close()
                raise  # Re-raise StopIteration
            else:
                self.sent_last_chunk = True
                processed_chunk: Final = self.finish_reason_handler()
                final_chunk_for_logging: Final = self._final_chunk_for_logging(processed_chunk)
                if final_chunk_for_logging is not None:
                    self.chunks.append(final_chunk_for_logging)
                self._maybe_set_final_chunk_usage(processed_chunk)
                ## LOGGING
                executor.submit(
                    _with_agent_context(self.run_success_logging_and_cache_storage),
                    processed_chunk,
                    cache_hit,
                )  # log response
                # Deliberately do NOT restore context here even though
                # completion_stream is already exhausted: this chunk is still
                # real data belonging to this call, and the caller's own
                # (application-level) log statements processing it run
                # immediately after this return, in this same synchronous
                # frame - restoring first would make those lines carry the
                # wrong ids, which is exactly what leaving context open during
                # iteration is meant to prevent (see
                # _restore_consumer_correlation_context's docstring). A caller
                # that keeps iterating gets cleaned up on its next __next__()
                # call (immediate StopIteration, handled above); one that
                # stops right here relies on aclose() or the best-effort
                # __del__ guard instead.
                return processed_chunk
        except Exception as e:
            surfaced_error: Final = first_output_miss_or(self._surfaced_error(e))
            traceback_exception: Final = traceback.format_exc()
            self._record_partial_usage_for_failure()
            # LOG FAILURE - handle streaming failure logging in the _next_ object, remove `handle_failure` once it's deprecated
            if not is_resent_failure(surfaced_error):
                threading.Thread(
                    target=_with_agent_context(self.logging_obj.failure_handler),
                    args=(surfaced_error, traceback_exception),
                ).start()
            self.close()
            self._handle_stream_fallback_error(surfaced_error)

    def fetch_sync_stream(self):
        if self.completion_stream is None and self.make_call is not None:
            # Call make_call to get the completion stream
            try:
                self.completion_stream = self.make_call(client=litellm.module_level_client)
            except (BaseLLMException, httpx.HTTPError) as e:
                self._raise_open_error(e)
            self._stream_iter = self.completion_stream.__iter__()

        return self.completion_stream

    async def fetch_stream(self):
        if self.completion_stream is None and self.make_call is not None:
            # Call make_call to get the completion stream
            try:
                self.completion_stream = await self.make_call(client=litellm.module_level_aclient)
            except (BaseLLMException, httpx.HTTPError) as e:
                self._raise_open_error(e)
            self._stream_iter = self.completion_stream.__aiter__()

        return self.completion_stream

    async def __anext__(self) -> "ModelResponseStream":
        if self._closed:
            raise StopAsyncIteration
        cache_hit = False
        if self.custom_llm_provider is not None and self.custom_llm_provider == "cached_response":
            cache_hit = True
        try:
            # Inside the try (not before it) so a raised litellm.Timeout flows
            # through the same except Exception -> _handle_stream_fallback_error
            # path as every other failure, restoring the consumer's correlation
            # context - a check before the try would bypass that entirely.
            self._check_max_streaming_duration()
            if self.completion_stream is None:
                await self.fetch_stream()

            if is_async_iterable(self.completion_stream):
                while True:
                    chunk = await self._finish_holder.aread(self._anext_upstream_chunk)
                    if chunk == "None" or chunk is None:
                        continue  # skip None chunks

                    elif self.custom_llm_provider == "gemini" and _has_no_parts(chunk):
                        continue
                    processed_chunk: ModelResponseStream | None = self.chunk_creator(chunk=chunk)
                    if processed_chunk is None:
                        continue

                    if not self._first_token_time_recorded and not self._is_empty_reasoning_keepalive(processed_chunk):
                        self.logging_obj.record_first_streamed_token(datetime.datetime.now())
                        self._first_token_time_recorded = True

                    if processed_chunk.choices:
                        choice = processed_chunk.choices[0]
                        if isinstance(choice, StreamingChoices):
                            self._accumulate_streamed_delta(choice.delta)
                    self.rules.post_call_rules(input=self.response_uptil_now, model=self.model)
                    # Add mcp_list_tools to first chunk if present
                    if not self.sent_first_chunk and processed_chunk.choices:
                        processed_chunk = self._add_mcp_list_tools_to_first_chunk(processed_chunk)
                        self.sent_first_chunk = True

                    _has_usage = (
                        hasattr(processed_chunk, "usage") and getattr(processed_chunk, "usage", None) is not None
                    )

                    if _has_usage:
                        usage_free_chunk = self._record_and_strip_usage_chunk(processed_chunk)
                        if usage_free_chunk is None:
                            continue
                        processed_chunk = usage_free_chunk
                    else:
                        # No usage data — safe to store directly without copying
                        self.chunks.append(processed_chunk)

                    # add usage as hidden param
                    self._maybe_set_final_chunk_usage(processed_chunk)

                    # Call post-call streaming deployment hook for final chunk
                    if self.sent_last_chunk is True:
                        processed_chunk = await self._call_post_streaming_deployment_hook(processed_chunk)
                        # Add MCP metadata to final chunk if present (after hooks)
                        processed_chunk = self._add_mcp_metadata_to_final_chunk(processed_chunk)

                    return processed_chunk
            else:  # temporary patch for non-aiohttp async calls
                # example - boto3 bedrock llms
                while True:
                    if isinstance(self.completion_stream, str) or isinstance(self.completion_stream, bytes):
                        chunk = self.completion_stream
                    else:
                        chunk = await self._finish_holder.aread(
                            _reader_in_thread(_next_sync_or_exhausted, self.completion_stream)
                        )
                    if chunk is not None and chunk != b"":
                        processed_chunk = self.chunk_creator(chunk=chunk)
                        if processed_chunk is None:
                            continue

                        if processed_chunk.choices:
                            choice = processed_chunk.choices[0]
                            if isinstance(choice, StreamingChoices):
                                self._accumulate_streamed_delta(choice.delta)
                        self.rules.post_call_rules(input=self.response_uptil_now, model=self.model)
                        if (returned_chunk := self._returned_sync_stream_chunk(processed_chunk)) is None:
                            continue
                        self._maybe_set_final_chunk_usage(returned_chunk)
                        return returned_chunk
        except (StopAsyncIteration, StopIteration):
            if self._should_fail_on_clean_eof():
                await self.aclose()
                await self._log_stream_failure_and_raise(self._stream_eof_error())
            return await self._finalize_completed_stream(cache_hit=cache_hit)
        except httpx.TimeoutException as e:  # if httpx read timeout error occues
            traceback_exception = traceback.format_exc()
            ## ADD DEBUG INFORMATION - E.G. LITELLM REQUEST TIMEOUT
            traceback_exception += f"\nLiteLLM Default Request Timeout - {litellm.request_timeout}"
            try:
                await self._dispatch_stream_failure(e, traceback_exception)
            finally:
                await self.aclose()
            self._handle_stream_fallback_error(e)
        except (httpx.ReadError, httpx.RemoteProtocolError) as e:
            if self.received_finish_reason is None:
                await self.aclose()
                await self._log_stream_failure_and_raise(e)
            self._warn_connection_lost_after_finish(e)
            return await self._finalize_completed_stream(cache_hit=cache_hit)
        except Exception as e:
            await self.aclose()
            await self._log_stream_failure_and_raise(e)

    async def read_to_end(self) -> ModelResponse:
        """The whole response, or the provider's own error, with the logging and caching left to the caller"""
        from litellm.exceptions import MidStreamFallbackError

        self._caller_logs_whole_response = True
        try:
            async for _ in self:
                pass
        except MidStreamFallbackError as error:
            raise error.original_exception or error from error
        complete: Final = await self._async_build_complete_streaming_response()
        if not isinstance(complete, ModelResponse):
            raise self._stream_eof_error()
        set_hidden_params(complete, {**self._hidden_params, **(get_hidden_params(complete) or {})})
        return complete

    async def _finalize_completed_stream(self, cache_hit: bool) -> "ModelResponseStream":
        from litellm.responses.streaming_iterator import spawn_logging_task

        if self.sent_last_chunk is True and self._caller_logs_whole_response:
            await self.aclose()
            raise StopAsyncIteration
        if self.sent_last_chunk is True:
            complete_streaming_response: Final = await self._async_build_complete_streaming_response()
            response: Final = self._new_usage_chunk()
            if complete_streaming_response is not None:
                self._propagate_usage_cost_to_hidden_params(
                    complete_streaming_response, self.custom_llm_provider, self.chunks
                )

                setattr(
                    response,
                    "usage",
                    getattr(complete_streaming_response, "usage"),
                )
                _stamp_served_service_tier(response, complete_streaming_response)
                _stamp_streamed_metrics(response, complete_streaming_response)
                _stamp_usage_cost(response, complete_streaming_response)
                await self._async_record_final_response_cost(complete_streaming_response)
                try:
                    _copy = complete_streaming_response.model_copy(deep=True)
                except RuntimeError:
                    _copy = complete_streaming_response.model_copy()
                asyncio.create_task(
                    self.async_cache_streaming_response(
                        processed_chunk=_copy,
                        cache_hit=cache_hit,
                    )
                )
            # Update hidden_params with final usage from
            # stream_chunk_builder (see sync __next__ for full comment).
            if (
                not self.send_stream_usage
                and complete_streaming_response is not None
                and self._last_returned_hidden_params is not None
            ):
                final_usage: Final = getattr(complete_streaming_response, "usage", None)
                if final_usage is not None:
                    self._last_returned_hidden_params["usage"] = final_usage

            if self.sent_stream_usage is False and self.send_stream_usage is True:
                self.sent_stream_usage = True
                _apply_provider_fields_litellm_left_unset(response, self._usage_chunk_attributes)
                return response

            _deferred_cb: Final = getattr(
                self.logging_obj,
                "_on_deferred_stream_complete",
                None,
            )
            if _deferred_cb is not None:
                # Proxy has post-call guardrails. Store the assembled
                # response so the outer streaming consumer
                # (ProxyLogging.async_post_call_streaming_iterator_hook)
                # can fire the deferred callback AFTER all guardrail
                # end-of-stream blocks complete.  Scheduling here via
                # create_task would race with unified_guardrail's
                # end-of-stream block for short-stream providers.
                self.logging_obj._deferred_stream_complete_args = (
                    complete_streaming_response,
                    cache_hit,
                )
            elif self.logging_obj.claim_stream_success():
                # prefer_async_handlers routes CustomLogger to async_success_handler
                # when consumers use ``async for`` on sync-SDK streams. Legacy string
                # callbacks still run via executor.submit inside dispatch_success_handlers.
                self.logging_obj.track_stream_success_log(
                    spawn_logging_task(
                        asyncio.get_running_loop(),
                        self.logging_obj.dispatch_success_handlers(
                            complete_streaming_response,
                            cache_hit=cache_hit,
                            start_time=None,
                            end_time=None,
                            prefer_async_handlers=True,
                        ),
                        task_name="Chat completions stream success log",
                    )
                )

            await self.aclose()
            raise StopAsyncIteration  # Re-raise StopIteration
        else:
            self.sent_last_chunk = True
            processed_chunk: Final = self.finish_reason_handler()
            final_chunk_for_logging: Final = self._final_chunk_for_logging(processed_chunk)
            if final_chunk_for_logging is not None:
                self.chunks.append(final_chunk_for_logging)
            self._maybe_set_final_chunk_usage(processed_chunk)
            # see sync __next__'s sibling branch: deliberately do NOT restore
            # here - this chunk is still this call's own data, and restoring
            # before returning it would corrupt the caller's own log
            # statements processing it. A caller that keeps iterating gets
            # cleaned up on the next __anext__() call; one that stops here
            # relies on aclose() or the best-effort __del__ guard.
            return processed_chunk

    async def _log_stream_failure_and_raise(self, e: Exception) -> NoReturn:
        surfaced_error: Final = self._surfaced_error(e)
        await self._dispatch_stream_failure(surfaced_error, traceback.format_exc())
        self._handle_stream_fallback_error(surfaced_error)

    async def _dispatch_stream_failure(self, e: Exception, traceback_exception: str) -> None:
        try:
            if litellm.disable_token_counter is True and self.chunks:
                await finish_even_if_cancelled(asyncify(self._record_partial_usage_for_failure)())
            else:
                self._record_partial_usage_for_failure()
        finally:
            if not self._caller_logs_whole_response:
                self._failure_logging = asyncio.create_task(
                    self.logging_obj.dispatch_attempt_failure_handlers(e, traceback_exception)
                )

    @property
    def has_dispatched_failure_logging(self) -> bool:
        return self._failure_logging is not None

    async def wait_for_failure_logging(self, timeout: float | None) -> None:
        """Let this stream's failure log read its own deployment before a fallback reuses the logging object."""
        if self._failure_logging is None:
            return
        await asyncio.wait((self._failure_logging,), timeout=timeout)

    def bill_failure_after_earlier_rounds(self, earlier: "BilledRoundsSpend") -> None:
        self._earlier_rounds_spend = earlier

    def partial_response(self) -> "ModelResponse | TextCompletionResponse | None":
        partial: Final = (
            litellm.stream_chunk_builder(
                chunks=self.chunks,
                messages=self.messages if isinstance(self.messages, list) else None,
                logging_obj=self.logging_obj,
                count_prompt_tokens=self.count_prompt_tokens,
            )
            if self.chunks
            else None
        )
        usage: Final[object] = getattr(partial, "usage", None)
        if partial is None or not isinstance(usage, Usage):
            return None
        if self.model:
            partial.model = self._served_openrouter_model() or self.model
        backfill_missing_cache_usage_fields(usage)
        return partial

    def _zero_partial_response(self) -> ModelResponse | None:
        from litellm.litellm_core_utils.streaming_chunk_builder_utils import stamp_streaming_usage_cost

        partial: Final = ModelResponse(
            model=self._served_openrouter_model() or self.model,
            choices=[],
            usage=Usage(
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                completion_tokens_details=CompletionTokensDetailsWrapper(reasoning_tokens=0, text_tokens=0),
            ),
            hidden_params=dict(get_hidden_params(self.chunks[0]) or {}),
        )
        usage: Final[object] = getattr(partial, "usage", None)
        if not isinstance(usage, Usage):
            return None
        stamp_streaming_usage_cost(usage, partial, self.logging_obj)
        backfill_missing_cache_usage_fields(usage)
        return partial

    def _failure_usage_the_wrapped_stream_recorded(self) -> tuple[Usage, float] | None:
        """A Responses API stream bridged to chat records the usage its provider reported for a failed response, and
        its failure callback logs that usage, so a rebuild from the chunks seen here must not replace it."""
        recorded: Final[object] = self.logging_obj.model_call_details.get("combined_usage_object")
        if not isinstance(recorded, Usage) or recorded is self._usage_recorded_before_this_stream:
            return None
        cost: Final[object] = self.logging_obj.model_call_details.get("response_cost")
        return recorded, cost if isinstance(cost, float) else 0.0

    def _record_partial_usage_for_failure(self) -> None:
        """
        A stream that breaks mid-flight still billed the provider for the chunks
        already delivered. Recover that partial usage from the chunks seen so
        far and stash it, with its cost, on the logging object so the failure
        handler records the real partial spend instead of zero. The router
        moves it into terminal failure usage before opening the next attempt,
        so a recovered attempt logs its own usage.
        """
        if self.logging_obj is None or not self.chunks:
            return
        recorded: Final = self._failure_usage_the_wrapped_stream_recorded()
        if recorded is not None:
            if self._earlier_rounds_spend is not None:
                self.logging_obj.record_failure_after_earlier_rounds(self._earlier_rounds_spend, *recorded)
            return
        try:
            from litellm.litellm_core_utils.streaming_chunk_builder_utils import should_skip_partial_stream_rebuild

            partial_response: Final = (
                self._zero_partial_response()
                if self._earlier_rounds_spend is None
                and should_skip_partial_stream_rebuild(self.chunks, self.logging_obj)
                else self.partial_response()
            )
            if partial_response is None:
                return
            usage: Final[object] = getattr(partial_response, "usage", None)
            if not isinstance(usage, Usage):
                return
            partial_cost: Final = self.logging_obj.response_cost_calculator(result=partial_response) or 0.0
            served_usage: Final = usage_with_service_tier(usage, served_service_tier(partial_response, None))
            if self._earlier_rounds_spend is None:
                self.logging_obj.model_call_details["combined_usage_object"] = served_usage
                self.logging_obj.model_call_details["response_cost"] = partial_cost
                return
            self.logging_obj.record_failure_after_earlier_rounds(self._earlier_rounds_spend, served_usage, partial_cost)
        except Exception as recover_error:
            verbose_logger.debug(
                "could not recover partial usage for interrupted stream: %s",
                recover_error,
            )

    # Delta fields a text-only prefill continuation cannot carry, so a stream
    # that emitted any of them is not eligible for mid-stream continuation.
    _CONTINUATION_DISQUALIFYING_DELTA_FIELDS: Final = (
        "tool_calls",
        "function_call",
        "reasoning_content",
        "reasoning_details",
        "thinking_blocks",
        "reasoning_items",
        "audio",
        "images",
        "annotations",
        "refusal",
    )

    @classmethod
    def _delta_disqualifies_continuation(cls, delta: object) -> bool:
        get: Final = getattr(delta, "get", None)
        if not callable(get):
            return False
        return any(get(field) for field in cls._CONTINUATION_DISQUALIFYING_DELTA_FIELDS)

    def _new_usage_chunk(self) -> ModelResponseStream:
        usage_chunk: Final = self.model_response_creator()
        if self.caller_requested_stream_usage:
            usage_chunk.choices = []
        return usage_chunk

    def _record_and_strip_usage_chunk(self, chunk: ModelResponseStream) -> ModelResponseStream | None:
        self.chunks.append(chunk.model_copy())
        dumped_chunk: Final = MappingProxyType[str, object](chunk.model_dump())
        usage_free_chunk: Final = self.model_response_creator(
            chunk={key: value for key, value in dumped_chunk.items() if key not in _USAGE_CHUNK_FIELDS},
            hidden_params=cast(  # cast-ok: preserve mapping operations on dynamic storage
                Mapping[str, object], getattr(chunk, HIDDEN_PARAMS_ATTR)
            ),
        )
        return None if is_model_response_stream_empty(model_response=usage_free_chunk) else usage_free_chunk

    def _returned_sync_stream_chunk(self, chunk: ModelResponseStream) -> ModelResponseStream | None:
        if getattr(chunk, "usage", None) is None or (not self.send_stream_usage and chunk.choices):
            self.chunks.append(chunk)
            return chunk
        return self._record_and_strip_usage_chunk(chunk)

    def _accumulate_streamed_delta(self, delta: object) -> None:
        get: Final = getattr(delta, "get", None)
        content: Final = get("content") if callable(get) else None
        self.response_uptil_now += content if isinstance(content, str) else ""
        if not self._emitted_disqualifying_content and self._delta_disqualifies_continuation(delta):
            self._emitted_disqualifying_content = True

    def _raise_open_error(self, error: BaseLLMException | httpx.HTTPError) -> NoReturn:
        try:
            raise self._map_stream_exception(error)
        except Exception as mapped:
            raise mapped from error

    def _map_stream_exception(self, original_exception: Exception) -> Exception:
        if isinstance(original_exception, Timeout):
            explanation: Final = self._stalled_stream_explanation(original_exception, original_exception.__cause__)
            original_exception.message += explanation  # rebind-ok: an inner stream already mapped this timeout
        try:
            return exception_type(
                model=self.model,
                custom_llm_provider=self.custom_llm_provider,
                original_exception=original_exception,
                extra_kwargs=with_deployment_api_base(self.logging_obj.model_call_details.get("litellm_params")),
            )
        except Timeout as stalled:
            stalled.message += self._stalled_stream_explanation(stalled, original_exception)
            raise

    def _stalled_stream_explanation(self, stalled: Timeout, transport_error: BaseException | None) -> str:
        if not isinstance(transport_error, httpx.ReadTimeout):
            return ""
        applied: Final = self.logging_obj.applied_timeout
        read: Final = applied.read if isinstance(applied, httpx.Timeout) else applied
        silence: Final = f" for {read:g}s" if isinstance(read, int | float) else ""
        deployment: Final = "/".join(part for part in (stalled.llm_provider, stalled.model) if part)
        explanation: Final = (
            f". The stream from {deployment} sent no data{silence}, the longest silence this request allows. "
            "Raise `stream_timeout` on the model to allow longer pauses between chunks."
        )
        return "" if stalled.message.endswith(explanation) else explanation

    def _handle_stream_fallback_error(self, e: Exception) -> "NoReturn":
        """
        Common error handling for both __next__ and __anext__.

        Maps the raw exception to an OpenAI-compatible type, then decides
        whether to raise it directly (non-retriable 4xx) or wrap it in
        MidStreamFallbackError so the Router can trigger a fallback.

        429 (rate-limit) is explicitly exempted from the 4xx filter because
        it is transient and the Router should switch to another model group.
        So is a transport read timeout, which maps to a 408 Timeout, including
        one an inner Responses stream already mapped for the chat bridge.

        An error an inner stream already wrapped (the chat-to-Responses bridge
        consumes a Responses stream) is rebuilt around the provider exception
        with this wrapper's own bookkeeping, so the Router's one-level unwrap
        surfaces the provider exception and is_pre_first_chunk says whether
        this wrapper's consumer received anything (the inner stream counts a
        lifecycle event the bridge never forwards as its first chunk).
        """
        from litellm.exceptions import MidStreamFallbackError

        if isinstance(e, MidStreamFallbackError):
            self._restore_consumer_correlation_context()
            if e.original_exception is None:
                raise e
            raise MidStreamFallbackError(
                message=str(e.original_exception),
                model=self.model,
                llm_provider=self.custom_llm_provider or "anthropic",
                original_exception=e.original_exception,
                generated_content=self.response_uptil_now,
                is_pre_first_chunk=not self.sent_first_chunk,
                emitted_disqualifying_content=self._emitted_disqualifying_content or e.emitted_disqualifying_content,
            )

        # Map to OpenAI exception format. Some providers' mappers (e.g.
        # _map_anthropic_exception, _map_aleph_alpha_exception) synchronously
        # log a debug diagnostic (the raw status code) as part of mapping -
        # restore the consumer's outer context only after this completes, so
        # that diagnostic log line still carries the failing stream's own
        # trace_id/session_id instead of the consumer's (or an empty one).
        if isinstance(e, OpenAIError):
            mapped_exception: Exception = e
        else:
            try:
                mapped_exception = self._map_stream_exception(e)
            except Exception as mapping_error:
                mapped_exception = mapping_error
        self._restore_consumer_correlation_context()

        def _normalize_status_code(exc: Exception) -> int | None:
            """Best-effort status_code extraction."""
            try:
                code: Final[int | str | None] = getattr(exc, "status_code", None)
                if code is not None:
                    return int(code)
            except Exception:
                pass

            response: Final[object | None] = getattr(exc, "response", None)
            if response is not None:
                try:
                    status_code: Final[int | str | None] = getattr(response, "status_code", None)
                    if status_code is not None:
                        return int(status_code)
                except Exception:
                    pass
            return None

        mapped_status_code: Final = _normalize_status_code(mapped_exception)
        original_status_code: Final = _normalize_status_code(e)

        # Raise non-retriable client errors directly (skip fallback).
        # Exception: 429 (rate-limit) IS retriable/transient — allow it
        # through so the Router can switch to a different model group.
        if not _is_transport_timeout(e) and (
            _skips_stream_fallback(mapped_status_code) or _skips_stream_fallback(original_status_code)
        ):
            raise mapped_exception

        raise MidStreamFallbackError(
            message=str(mapped_exception),
            model=self.model,
            llm_provider=self.custom_llm_provider or "anthropic",
            original_exception=mapped_exception,
            generated_content=self.response_uptil_now,
            is_pre_first_chunk=not self.sent_first_chunk,
            emitted_disqualifying_content=self._emitted_disqualifying_content,
        )

    @staticmethod
    def strip_sse_data_from_chunk(chunk: str | None) -> str | None:
        """
        Strips the 'data: ' prefix from Server-Sent Events (SSE) chunks.

        Some providers like sagemaker send it as `data:`, need to handle both

        SSE messages are prefixed with 'data: ' which is part of the protocol,
        not the actual content from the LLM. This method removes that prefix
        and returns the actual content.

        Args:
            chunk: The SSE chunk that may contain the 'data: ' prefix (string or bytes)

        Returns:
            The chunk with the 'data: ' prefix removed, or the original chunk
            if no prefix was found. Returns None if input is None.

        See OpenAI Python Ref for this: https://github.com/openai/openai-python/blob/041bf5a8ec54da19aad0169671793c2078bd6173/openai/api_requestor.py#L100
        """
        if chunk is None:
            return None

        if isinstance(chunk, str):
            # OpenAI sends `data: `
            if chunk.startswith("data: "):
                # Strip the prefix and any leading whitespace that might follow it
                _length_of_sse_data_prefix = len("data: ")
                return chunk[_length_of_sse_data_prefix:]
            elif chunk.startswith("data:"):
                # Sagemaker sends `data:`, no trailing whitespace
                _length_of_sse_data_prefix = len("data:")
                return chunk[_length_of_sse_data_prefix:]

        return chunk

    _strip_sse_data_from_chunk = strip_sse_data_from_chunk


def _usage_from_payload(payload: Mapping[str, object]) -> Usage:
    """Build ``Usage`` from a wire-shaped usage dict, forwarding every key."""
    return litellm.Usage(**_keyword_fields(payload))


def _cache_token_count(details: PromptTokensDetailsWrapper | None, keys: tuple[str, ...]) -> int:
    for key in keys:
        value = getattr(details, key, None)
        if isinstance(value, int) and not isinstance(value, bool) and value:
            return value
    return 0


def backfill_missing_cache_usage_fields(usage: Usage) -> None:
    """Give partial-stream usage the same cache fields a complete stream reports.

    Carries OpenAI-style ``prompt_tokens_details`` counts up to the Anthropic-style
    top-level keys, defaulting to zero. It must carry the real count rather than a
    flat zero: downstream readers treat these keys as authoritative once present and
    skip their own normalization, so a zero here would overwrite a real cache read.
    """
    details: Final = usage.prompt_tokens_details
    if getattr(usage, "cache_read_input_tokens", None) is None:
        usage.cache_read_input_tokens = _cache_token_count(  # rebind-ok: in-place backfill is the contract
            details, ("cached_tokens",)
        )
    if getattr(usage, "cache_creation_input_tokens", None) is None:
        usage.cache_creation_input_tokens = _cache_token_count(  # rebind-ok: in-place backfill is the contract
            details, ("cache_write_tokens", "cache_creation_tokens")
        )
    if usage.prompt_tokens_details is None:
        usage.prompt_tokens_details = PromptTokensDetailsWrapper(cached_tokens=0)  # rebind-ok: backfill in place


_TokenDetails = TypeVar("_TokenDetails", PromptTokensDetailsWrapper, CompletionTokensDetailsWrapper)


def _coerce_token_details(usage: object, field: str, details_type: type[_TokenDetails]) -> _TokenDetails | None:
    raw = usage.get(field) if isinstance(usage, dict) else getattr(usage, field, None)
    if raw is None:
        return None
    if isinstance(raw, details_type):
        return raw
    return details_type(**(raw if isinstance(raw, dict) else raw.model_dump()))


def _reports_usage(chunk: ModelResponse | ModelResponseStream) -> bool:
    return "usage" in chunk and chunk["usage"] is not None and not isinstance(chunk["usage"], UnreportedUsage)


def _reported_total_usage(chunks: Sequence[ModelResponse | ModelResponseStream]) -> Usage | None:
    reporting_chunks: Final = tuple(filter(_reports_usage, chunks))
    return calculate_total_usage(chunks=reporting_chunks) if reporting_chunks else None


def calculate_total_usage(chunks: Sequence[ModelResponse | ModelResponseStream]) -> Usage:
    """Assume most recent usage chunk has total usage uptil then."""
    from litellm.litellm_core_utils.streaming_chunk_builder_utils import (
        attach_cache_creation_token_details,
        capture_cache_creation_token_details,
    )

    prompt_tokens: int = 0
    completion_tokens: int = 0
    latest_usage_chunk: Usage | Mapping[str, int] | None = None
    prompt_tokens_details: PromptTokensDetailsWrapper | None = None
    completion_tokens_details: CompletionTokensDetailsWrapper | None = None
    cache_creation_token_details: CacheCreationTokenDetails | None = None

    for chunk in chunks:
        if "usage" in chunk and chunk["usage"] is not None:
            usage = chunk["usage"]
            reported_usage = _DECODED_JSON.validate_python(usage)
            latest_usage_chunk = usage
            if "prompt_tokens" in usage:
                prompt_tokens = usage.get("prompt_tokens", 0) or 0
            if "completion_tokens" in usage:
                completion_tokens = usage.get("completion_tokens", 0) or 0
            incoming_prompt_tokens_details = _coerce_token_details(
                reported_usage, "prompt_tokens_details", PromptTokensDetailsWrapper
            )
            cache_creation_token_details = capture_cache_creation_token_details(
                incoming_prompt_tokens_details, cache_creation_token_details
            )
            prompt_tokens_details = incoming_prompt_tokens_details or prompt_tokens_details
            completion_tokens_details = (
                _coerce_token_details(reported_usage, "completion_tokens_details", CompletionTokensDetailsWrapper)
                or completion_tokens_details
            )

    returned_usage_chunk: Final = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        prompt_tokens_details=attach_cache_creation_token_details(prompt_tokens_details, cache_creation_token_details),
        completion_tokens_details=completion_tokens_details,
    )

    if latest_usage_chunk is not None:
        latest_cost: Final = (
            latest_usage_chunk.get("cost")
            if isinstance(latest_usage_chunk, dict)
            else getattr(latest_usage_chunk, "cost", None)
        )
        if latest_cost is not None:
            returned_usage_chunk.cost = latest_cost

    return returned_usage_chunk


def generic_chunk_has_all_required_fields(chunk: Mapping[str, object]) -> bool:
    """
    Checks if every key in the chunk dictionary is a GenericStreamingChunk field.

    :param chunk: The dictionary to check.
    :return: True if the chunk has no keys outside GenericStreamingChunk, False otherwise.
    """
    return all(key in _GCHUNK_FIELDS for key in chunk)


def generic_chunk_shape_error(chunk: object, read_fields: Mapping[str, object]) -> str | None:
    fields: Final = as_str_mapping(chunk)
    if fields is None:
        return _chunk_object_shape_error(chunk, read_fields)
    missing: Final = sorted(_GCHUNK_REQUIRED_FIELDS.difference(read_fields))
    has_text: Final = isinstance(read_fields.get("text"), str)
    if not missing or has_text or any(read_fields.get(key) for key in _GCHUNK_VALUE_FIELDS):
        return None
    unexpected: Final = sorted((key for key in fields if key not in _GCHUNK_FIELDS), key=str)
    if not unexpected:
        return None
    return f"missing {missing}, unexpected {unexpected}"


def _has_null_finish_reason(fields: Mapping[str, object]) -> bool:
    return fields.get("finish_reason", "") is None


def _chunk_object_shape_error(chunk: object, read_fields: Mapping[str, object]) -> str | None:
    if not isinstance(chunk, _SubscriptableChunk):
        return f"expected a dict, got {type(chunk).__name__}"
    missing: Final = sorted(_GCHUNK_REQUIRED_FIELDS.difference(read_fields))
    return f"{type(chunk).__name__} is missing {missing}" if missing else None


def _generic_chunk_fields(chunk: object) -> Mapping[str, object]:
    fields: Final = as_str_mapping(chunk)
    if fields is not None and type(chunk) is dict:
        return fields
    if not isinstance(chunk, _SubscriptableChunk):
        return MappingProxyType({})
    return MappingProxyType(
        {key: value for key in _GCHUNK_VALUE_FIELDS if (value := _subscripted_field(chunk, key)) is not _ABSENT_FIELD}
    )


def _subscripted_field(chunk: _SubscriptableChunk, key: str) -> object:
    try:
        return chunk[key] if key in _GCHUNK_REQUIRED_FIELDS or _chunk_has_key(chunk, key) else _ABSENT_FIELD
    except (LookupError, AttributeError, TypeError):
        return _ABSENT_FIELD


def _chunk_has_key(chunk: object, key: str) -> bool:
    return isinstance(chunk, (Container, Iterable)) and key in chunk


def convert_generic_chunk_to_model_response_stream(
    chunk: GChunk,
) -> ModelResponseStream:
    from litellm.types.utils import Delta

    model_response_stream: Final = ModelResponseStream(
        id=str(uuid.uuid4()),
        model="",
        choices=[
            StreamingChoices(
                index=chunk.get("index", 0),
                delta=Delta(
                    content=chunk.get("text", ""),
                    tool_calls=chunk.get("tool_use", None),
                ),
            )
        ],
        finish_reason=chunk.get("finish_reason", "") if chunk.get("is_finished", False) else None,
    )

    if "usage" in chunk and chunk["usage"] is not None:
        setattr(model_response_stream, "usage", chunk["usage"])

    return model_response_stream
