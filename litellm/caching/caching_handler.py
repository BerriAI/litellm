"""
This contains LLMCachingHandler

This exposes two methods:
    - async_get_cache
    - async_set_cache

This file is a wrapper around caching.py

This class is used to handle caching logic specific for LLM API requests (completion / embedding / text_completion / transcription etc)

It utilizes the (RedisCache, s3Cache, RedisSemanticCache, QdrantSemanticCache, InMemoryCache) based on what the user has setup

In each method it will call the appropriate method from caching.py
"""

import asyncio
import datetime
import inspect
import math
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Optional, Protocol, TypeVar

from pydantic import ConfigDict, SkipValidation, TypeAdapter, ValidationError
from typing_extensions import TypedDict

import litellm
from litellm._internal_context import is_internal_call, post_response_phase
from litellm._logging import print_verbose, verbose_logger
from litellm.caching import InMemoryCache
from litellm.caching.caching import (
    S3Cache,
    SerializedResponse,
    cached_entry_timestamp,
    has_per_input_extra_body,
    kwargs_for_input,
    prompt_is_filled_after_the_cache_lookup,
    response_cache_phase,
    serialized_response,
)
from litellm.constants import (
    CACHE_ENTRY_PROMPT_FOLLOWS_KEY,
    CACHE_HIT_MAY_KEEP_PROMPT_FIELDS,
    CACHE_WRITE_SHUTDOWN_FLUSH_TIMEOUT_SECONDS,
    LITELLM_MODEL_PREFIX_HIDDEN_PARAM,
    RESPONSE_CACHE_EXCLUDED_PROVIDERS,
)
from litellm.litellm_core_utils.hidden_params import get_hidden_params, recorded_model_prefix
from litellm.litellm_core_utils.llm_response_utils.response_metadata import (
    update_response_metadata,
)
from litellm.litellm_core_utils.logging_utils import (
    assemble_complete_response_from_streaming_chunks,
)
from litellm.litellm_core_utils.redact_messages import asks_for_prompt_derived_fields
from litellm.llms.base_llm.embedding.transformation import extra_body_for_inputs
from litellm.llms.custom_httpx.sse_lines import split_sse_lines
from litellm.types.caching import (
    CACHED_STREAM_EVENTS_KEY,
    EMBEDDING_CACHE_FORMAT_VERSION,
    CachedEmbedding,
    CachedPromptTokensDetails,
)
from litellm.types.integrations.custom_logger import converted_stream_requested
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.llms.openai import ChatCompletionFileObject, ResponsesAPIResponse
from litellm.types.rerank import RerankResponse
from litellm.types.semantic_cache import semantic_cache_policy
from litellm.types.utils import (
    CachingDetails,
    CallTypes,
    Choices,
    Embedding,
    EmbeddingResponse,
    ModelResponse,
    PromptTokensDetailsWrapper,
    TextChoices,
    TextCompletionResponse,
    TranscriptionResponse,
    Usage,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.llms.anthropic.messages.native.response_cache import (
        AnthropicMessagesStreamCacheWriter,
    )
    from litellm.types.utils import ModelResponseStream
else:
    LiteLLMLoggingObj = Any

_StreamResultT = TypeVar("_StreamResultT")


from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    get_parent_otel_span_from_kwargs,
    json_contains,
    require_attributes,
)
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper

EmbeddingCacheInputElement = str | list[int] | ChatCompletionFileObject


@dataclass(frozen=True, slots=True)
class CacheRead:
    kwargs: dict[str, object]  # mutable-ok: the @client call kwargs the embedding path keeps reading and rewriting
    checked: bool = False
    cached_result: object | None = None
    model: str = ""
    end_time: datetime.datetime | None = None
    model_prefix: str | None = None
    cache_age: float | None = None

    @property
    def hit(self) -> bool:
        return self.end_time is not None


class CachingHandlerResponse(LiteLLMBaseModel):
    """
    This is the response object for the caching handler. We need to separate embedding cached responses and (completion / text_completion / transcription) cached responses

    For embeddings there can be a cache hit for some of the inputs in the list and a cache miss for others
    """

    cached_result: object | None = None
    final_embedding_cached_response: EmbeddingResponse | None = None
    embedding_all_elements_cache_hit: bool = False  # this is set to True when all elements in the list have a cache hit in the embedding cache, if true return the final_embedding_cached_response no need to make an API call
    embedding_uncached_input: SkipValidation[list[EmbeddingCacheInputElement]] | None = None
    embedding_uncached_extra_body: SkipValidation[object] = None


in_memory_cache_obj: Final = InMemoryCache.for_responses()
_CACHE_READS: Final = TypeAdapter(tuple[object, ...])


def _missed_input_indexes(cached_result: object) -> tuple[int, ...]:
    return tuple(idx for idx, hit in enumerate(_CACHE_READS.validate_python(cached_result)) if hit is None)


class _CacheCallKwargs(TypedDict, total=False, extra_items=object):
    pass


def _drop_logging_obj_from_kwargs(request_kwargs: dict[str, object]) -> dict[str, object]:
    """
    The caching handler is stored on the Logging object
    (``logging_obj._llm_caching_handler``), so keeping ``litellm_logging_obj``
    inside ``request_kwargs`` closes a reference cycle
    (Logging -> LLMCachingHandler -> kwargs -> Logging) that keeps the full
    request payload (messages included) alive until a generational GC pass
    instead of being freed by refcount when the request ends. Nothing in the
    caching layer reads the logging object from these kwargs; cache-key
    generation ignores litellm-internal params.
    """
    if "litellm_logging_obj" not in request_kwargs:
        return request_kwargs
    return {k: v for k, v in request_kwargs.items() if k != "litellm_logging_obj"}


def _is_response_cache_excluded(model: str | None, kwargs: Mapping[str, object]) -> bool:
    from litellm.llms.github_copilot.per_user_auth import is_github_copilot_per_user_request

    custom_llm_provider: Final = kwargs.get("custom_llm_provider")
    model_provider: Final = model.split("/", maxsplit=1)[0] if model is not None else None
    return (
        (isinstance(custom_llm_provider, str) and custom_llm_provider in RESPONSE_CACHE_EXCLUDED_PROVIDERS)
        or model_provider in RESPONSE_CACHE_EXCLUDED_PROVIDERS
        or is_github_copilot_per_user_request(kwargs)
    )


def _is_chat_completion_cached_dict(cached_result: Mapping[str, object]) -> bool:
    obj: Final = cached_result.get("object")
    if obj == "response":
        return False
    cached_id: Final = cached_result.get("id")
    if isinstance(cached_id, str) and cached_id.startswith("chatcmpl"):
        return True
    if isinstance(obj, str):
        return obj.startswith("chat.completion")
    return "choices" in cached_result


_SSE_EVENT_DATA: Final = TypeAdapter(Mapping[str, object])


_CACHED_CHOICES: Final = TypeAdapter(tuple[Mapping[str, object], ...])


def _stored_finish_reason_indices(cached_result: Mapping[str, object]) -> frozenset[int]:
    try:
        choices: Final = _CACHED_CHOICES.validate_python(cached_result.get("choices"))
    except ValidationError:
        return frozenset()
    return frozenset(index for index, choice in enumerate(choices) if choice.get("finish_reason") is not None)


def _without_logprobs(
    cached_result: Mapping[str, object],
) -> dict[str, object]:  # mutable-ok: the dict shape the stream converters read
    try:
        choices: Final = _CACHED_CHOICES.validate_python(cached_result.get("choices"))
    except ValidationError:
        return dict(cached_result)
    return {**cached_result, "choices": [{**choice, "logprobs": None} for choice in choices]}


def _sse_event_data(line: str) -> Mapping[str, object] | None:
    if not line.startswith("data:"):
        return None
    try:
        return _SSE_EVENT_DATA.validate_json(line.removeprefix("data:"))
    except ValidationError:
        return None


def _content_block_payload(event: Mapping[str, object]) -> object:
    match event.get("type"):
        case "content_block_start":
            return event.get("content_block")
        case "content_block_delta":
            return event.get("delta")
        case _:
            return None


def _content_block_carries_output(block: object) -> bool:
    fields: Final = as_str_mapping(block)
    return fields is not None and any(key != "type" and value not in ("", [], None) for key, value in fields.items())


def _sse_line_carries_output(line: str) -> bool:
    event: Final = _sse_event_data(line)
    return event is not None and _content_block_carries_output(_content_block_payload(event))


def _sse_frame_carries_output(frame: object) -> bool:
    text: Final = frame.decode("utf-8", errors="replace") if isinstance(frame, bytes) else frame
    return isinstance(text, str) and any(_sse_line_carries_output(line) for line in split_sse_lines(text))


_REPLAY_METADATA_FIELDS: Final = frozenset({"thought_signatures", "continuation_token"})


def _message_field_carries_output(key: str, value: object) -> bool:
    match key:
        case "role":
            return False
        case "provider_specific_fields":
            fields: Final = as_str_mapping(value) or {}
            return any(
                name not in _REPLAY_METADATA_FIELDS and field not in ("", [], {}, None)
                for name, field in fields.items()
            )
        case _:
            return value not in ("", [], {}, None)


def _chat_message_fields(choice: object) -> Mapping[str, object] | None:
    match choice:
        case Choices():
            return choice.message.model_dump(exclude_none=True)
        case TextChoices():
            return None
        case _:
            return as_str_mapping((as_str_mapping(choice) or {}).get("message"))


def _choice_carries_output(choice: object) -> bool:
    message: Final = _chat_message_fields(choice)
    return message is None or any(_message_field_carries_output(key, value) for key, value in message.items())


def _choices_carry_output(choices: object) -> bool:
    return any(_choice_carries_output(choice) for choice in as_object_list(choices) or ())


def _as_tool_sequence(value: object) -> Sequence[object] | None:
    return value if isinstance(value, (list, tuple)) else None  # pyright: ignore[reportUnknownVariableType]  # narrowed from object


def _web_search_tool_types(tools: object) -> frozenset[str]:
    return frozenset(
        tool_type
        for tool in _as_tool_sequence(tools) or ()
        if isinstance(tool_type := (as_str_mapping(tool) or {}).get("type", getattr(tool, "type", None)), str)
        and tool_type.startswith("web_search")
    )


def _tools_the_provider_is_sent(kwargs: Mapping[str, object]) -> Sequence[object]:
    from litellm.utils import ProviderConfigManager

    tools: Final = _as_tool_sequence(kwargs.get("tools")) or ()
    model: Final = kwargs.get("model")
    if not isinstance(model, str):
        return tools
    named_provider: Final = kwargs.get("custom_llm_provider")
    api_base: Final = kwargs.get("api_base")
    try:
        provider_model, provider, _, _ = litellm.get_llm_provider(
            model=model,
            custom_llm_provider=named_provider if isinstance(named_provider, str) else None,
            api_base=api_base if isinstance(api_base, str) else None,
        )
    except litellm.BadRequestError:
        return tools
    config: Final = ProviderConfigManager.get_provider_responses_api_config(provider=provider, model=provider_model)
    return tools if config is None else config.tools_sent_to_provider(tools)


def is_response_missing_dropped_web_search(result: object, kwargs: Mapping[str, object]) -> bool:
    from litellm.litellm_core_utils.core_helpers import drops_unsupported_params

    if not drops_unsupported_params(kwargs.get("drop_params")) or not _web_search_tool_types(kwargs.get("tools")):
        return False
    answered_with: Final = result.tools if isinstance(result, ResponsesAPIResponse) else None
    if not isinstance(answered_with, (list, tuple)) or _web_search_tool_types(answered_with):
        return False
    return bool(_web_search_tool_types(_tools_the_provider_is_sent(kwargs)))


def is_response_without_output(result: object) -> bool:
    if isinstance(result, (ModelResponse, TextCompletionResponse)):
        return not _choices_carry_output(result.choices)
    if isinstance(result, ResponsesAPIResponse):
        return not getattr(result, "output", None)
    cached: Final = as_str_mapping(result)
    if cached is None:
        return False
    cached_stream_events: Final = cached.get(CACHED_STREAM_EVENTS_KEY)
    if isinstance(cached_stream_events, (list, tuple)):
        return not any(_sse_frame_carries_output(event) for event in cached_stream_events)
    if "choices" in cached:
        return not _choices_carry_output(cached["choices"])
    if cached.get("object") == "response":
        return not cached.get("output")
    if cached.get("type") == "message":
        return not any(_content_block_carries_output(block) for block in as_object_list(cached.get("content")) or ())
    return False


def _text_choice_carries_output(choice: TextChoices) -> bool:
    text: Final[object] = choice.text
    return text != ""


def _assembled_stream_without_output(response: ModelResponse | TextCompletionResponse) -> bool:
    if isinstance(response, TextCompletionResponse):
        return not any(_text_choice_carries_output(choice) for choice in response.choices)
    return is_response_without_output(response)


def _stream_replay_requested(kwargs: Mapping[str, object]) -> bool:
    if kwargs.get("stream", False) is True:
        return True
    return converted_stream_requested(kwargs) and not kwargs.get("_agentic_loop_depth")


class _CacheControls(Protocol):
    def get(self, key: str, default: bool, /) -> object: ...


def _caching_requested(kwargs: Mapping[str, object]) -> bool:
    return (kwargs.get("caching", None) is None and litellm.cache is not None) or kwargs.get("caching", False) is True


def _cache_reads_disabled(kwargs: Mapping[str, object]) -> bool:
    requested: Final = kwargs.get("cache")
    cache_controls: Final = require_attributes({} if requested is None else requested, _CacheControls, "get")
    return cache_controls.get("no-cache", False) is True


def _should_defer_streaming_cache_hit_callbacks(*, cached_result: object) -> bool:
    """
    When the cache hit is replayed as a stream, do not run success callbacks at cache-hit time.

    Cached chat/text completion replay uses CustomStreamWrapper; cached Responses
    replay uses CachedResponsesAPIStreamingIterator; cached Anthropic Messages
    replay uses CachedAnthropicMessagesStreamIterator. All invoke logging success
    handlers when the stream finishes; firing them here too would double-count
    spend and callback records. A plain (non-stream) replay logs here, since nothing
    else will.
    """
    from litellm.llms.anthropic.messages.native.response_cache import (
        CachedAnthropicMessagesStreamIterator,
    )
    from litellm.responses.streaming_iterator import BaseResponsesAPIStreamingIterator

    return isinstance(
        cached_result, (CustomStreamWrapper, BaseResponsesAPIStreamingIterator, CachedAnthropicMessagesStreamIterator)
    )


def _prompt_tokens_details_as_mapping(details: "PromptTokensDetailsWrapper") -> Mapping[str, object]:
    """Dump prompt token details to an opaque field mapping, tolerating non-pydantic stand-ins."""
    return details.model_dump(exclude_none=True) if hasattr(details, "model_dump") else {}


_PENDING_CACHE_WRITES: Final[set["asyncio.Task[None]"]] = set()  # mutable-ok: strong refs to pending write tasks


async def _complete_cache_write_despite_cancellation(write_factory: Callable[[], Awaitable[None]]) -> None:
    with response_cache_phase("set"):
        try:
            await write_factory()
        except asyncio.CancelledError:
            try:
                await asyncio.wait_for(write_factory(), timeout=CACHE_WRITE_SHUTDOWN_FLUSH_TIMEOUT_SECONDS)
            except Exception as flush_error:  # noqa: BLE001  # shutdown flush failures are logged, never raised
                verbose_logger.warning(
                    "LiteLLM Cache: pending cache write failed during event loop shutdown: %s", flush_error
                )
            raise


def create_cache_write_task(write_factory: Callable[[], Awaitable[None]]) -> "asyncio.Task[None]":
    with post_response_phase():
        task: Final = asyncio.create_task(_complete_cache_write_despite_cancellation(write_factory))
    _PENDING_CACHE_WRITES.add(task)
    task.add_done_callback(_PENDING_CACHE_WRITES.discard)
    return task


def _request_cache_key(request_kwargs: Mapping[str, object]) -> object:
    """Read the caller-supplied ``cache_key`` off the request kwargs, inside the caller's exact-cache partition."""
    caller_key: Final = request_kwargs.get("cache_key", None)
    if caller_key is None or litellm.cache is None:
        return caller_key
    return litellm.cache.scoped_cache_key(str(caller_key), request_kwargs)


def _is_cache_miss(cached_result: object) -> bool:
    return cached_result is None or isinstance(cached_result, list)


def _set_cached_hidden_param(response: object, key: str, value: object) -> None:
    if isinstance(response, TextCompletionResponse):
        setattr(response.hidden_params, key, value)
        return
    hidden_params: Final = get_hidden_params(response)
    if hidden_params is not None:
        hidden_params[key] = value


def _stored_model_prefix(cached_result: object) -> str | None:
    entry: Final = as_str_mapping(cached_result)
    prefix: Final = entry.get(LITELLM_MODEL_PREFIX_HIDDEN_PARAM) if entry is not None else None
    return prefix if isinstance(prefix, str) else None


def _with_bridged_model_prefix(result: object, logging_obj: object) -> object:
    from litellm.litellm_core_utils.litellm_logging import Logging

    entry: Final = as_str_mapping(result)
    if entry is None or not isinstance(logging_obj, Logging):
        return result
    model_prefix: Final = recorded_model_prefix(logging_obj.bridged_model_response)
    return result if model_prefix is None else SerializedResponse(response=entry, model_prefix=model_prefix)


_STORED_ENTRY_FIELDS: Final = frozenset((LITELLM_MODEL_PREFIX_HIDDEN_PARAM, CACHE_ENTRY_PROMPT_FOLLOWS_KEY))


def _without_stored_entry_fields(cached_result: object) -> object:
    entry: Final = as_str_mapping(cached_result)
    if entry is None or _STORED_ENTRY_FIELDS.isdisjoint(entry):
        return cached_result
    return {key: value for key, value in entry.items() if key not in _STORED_ENTRY_FIELDS}


def _entry_prompt_follows_key(cached_result: object) -> bool:
    entry: Final = as_str_mapping(cached_result)
    return entry is not None and entry.get(CACHE_ENTRY_PROMPT_FOLLOWS_KEY) is True


def _finite_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric: Final = float(value)
        if math.isfinite(numeric):
            return numeric
    return None


def _cache_age_seconds(timestamp: float | None) -> float | None:
    if timestamp is None or not math.isfinite(timestamp):
        return None
    age: Final = time.time() - timestamp
    if not math.isfinite(age):
        return None
    return max(0.0, age)


def _oldest_embedding_cache_age(non_null_entries: Sequence[tuple[int, CachedEmbedding]]) -> float | None:
    if not non_null_entries:
        return None
    timestamps: Final[tuple[float, ...]] = tuple(
        ts for _, cr in non_null_entries if (ts := _finite_float(cr.get("timestamp"))) is not None
    )
    return _cache_age_seconds(min(timestamps)) if len(timestamps) == len(non_null_entries) else None


class _CachedEmbeddingRecord(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    embedding: list[float] | str | None
    index: int | None
    object: str | None
    model: str | None
    prompt_tokens: int | None
    prompt_tokens_details: CachedPromptTokensDetails | None
    format_version: int
    litellm_model_prefix: str | None = None


def _current_format_embedding_entry(entry: object) -> CachedEmbedding | None:
    try:
        record: Final = _CachedEmbeddingRecord.model_validate(entry)
    except ValidationError:
        return None
    if record.format_version != EMBEDDING_CACHE_FORMAT_VERSION:
        return None
    raw_entry: Final = as_str_mapping(entry)
    raw_timestamp: Final = raw_entry.get("timestamp") if raw_entry is not None else None
    entry_timestamp: Final = cached_entry_timestamp(entry)
    resolved_timestamp: Final = (
        entry_timestamp
        if entry_timestamp is not None and math.isfinite(entry_timestamp)
        else _finite_float(raw_timestamp)
    )
    cached: Final[CachedEmbedding] = (
        {
            "embedding": record.embedding,
            "index": record.index,
            "object": record.object,
            "model": record.model,
            "prompt_tokens": record.prompt_tokens,
            "prompt_tokens_details": record.prompt_tokens_details,
            "format_version": record.format_version,
            "litellm_model_prefix": record.litellm_model_prefix,
            "timestamp": resolved_timestamp,
        }
        if resolved_timestamp is not None
        else {
            "embedding": record.embedding,
            "index": record.index,
            "object": record.object,
            "model": record.model,
            "prompt_tokens": record.prompt_tokens,
            "prompt_tokens_details": record.prompt_tokens_details,
            "format_version": record.format_version,
            "litellm_model_prefix": record.litellm_model_prefix,
        }
    )
    return cached


def _is_per_input_embedding_entry(cached: object) -> bool:
    entry: Final = as_str_mapping(cached)
    return isinstance(cached, dict) and entry is not None and "embedding" in entry and "data" not in entry


def _is_single_embedding_input(request_input: object) -> bool:
    items: Final = as_object_list(request_input)
    return items is None or all(isinstance(item, int) for item in items)


def _count_text_tokens(text: str) -> int:
    from litellm.utils import token_counter

    return token_counter(text=text, count_response_tokens=True)


def _cached_prompt_tokens_details(entry: CachedEmbedding) -> PromptTokensDetailsWrapper | None:
    if not entry["prompt_tokens_details"]:
        return None
    try:
        return PromptTokensDetailsWrapper.model_validate(entry["prompt_tokens_details"])
    except ValidationError:
        return None


def _per_input_embedding_response(
    cached: object, request_input: object, fallback_model: str
) -> EmbeddingResponse | None:
    """Expand the per-input entry aembedding stores under the key a single-input embedding request also uses."""
    entry: Final = _current_format_embedding_entry(cached)
    if entry is None or entry["embedding"] is None or not _is_single_embedding_input(request_input):
        return None
    stored_tokens: Final = entry["prompt_tokens"]
    prompt_tokens: Final = (
        stored_tokens
        if stored_tokens is not None
        else _count_text_tokens(request_input)
        if isinstance(request_input, str)
        else 0
    )
    entry_timestamp: Final = _finite_float(entry.get("timestamp"))
    cache_age: Final = _cache_age_seconds(entry_timestamp)
    return EmbeddingResponse(
        model=entry["model"] or fallback_model,
        data=[Embedding(embedding=entry["embedding"], index=0, object="embedding")],
        usage=Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            total_tokens=prompt_tokens,
            prompt_tokens_details=_cached_prompt_tokens_details(entry),
        ),
        hidden_params={
            "cache_hit": True,
            **({"cache_age": cache_age} if cache_age is not None else {}),
        },
    )


class LLMCachingHandler:
    def __init__(
        self,
        original_function: Callable[..., object],
        request_kwargs: dict[str, object],
        start_time: datetime.datetime,
    ):
        from litellm.caching import DualCache, RedisCache

        self.async_streaming_chunks: list[object] = []
        self.sync_streaming_chunks: list[object] = []
        self.request_kwargs = _drop_logging_obj_from_kwargs(request_kwargs)
        self.preset_cache_key: object = None
        self.original_function = original_function
        self.start_time = start_time
        if litellm.cache is not None and isinstance(litellm.cache.cache, RedisCache):
            self.dual_cache: DualCache | None = DualCache(
                redis_cache=litellm.cache.cache,
                in_memory_cache=in_memory_cache_obj,
            )
        else:
            self.dual_cache = None

    async def async_get_cache(
        self,
        model: str,
        original_function: Callable[..., object],
        logging_obj: LiteLLMLoggingObj,
        start_time: datetime.datetime,
        call_type: str,
        kwargs: dict[str, object],
        args: tuple[object, ...] | None = None,
    ) -> CachingHandlerResponse | None:
        """
        Internal method to get from the cache.
        Handles different call types (embeddings, chat/completions, text_completion, transcription)
        and accordingly returns the cached response

        Args:
            model: str:
            original_function: Callable:
            logging_obj: LiteLLMLoggingObj:
            start_time: datetime.datetime:
            call_type: str:
            kwargs: Dict[str, Any]:
            args: Optional[Tuple[Any, ...]] = None:


        Returns:
            CachingHandlerResponse:
        Raises:
            None
        """
        if not self.reads_cache(model=model, kwargs=kwargs):
            self._remember_skipped_read_cache_key(original_function=original_function, kwargs=kwargs, args=args or ())
            return None
        args = args or ()
        final_embedding_cached_response: EmbeddingResponse | None = None
        embedding_all_elements_cache_hit: bool = False
        read: Final = await self.async_read_cache(
            model=model,
            original_function=original_function,
            logging_obj=logging_obj,
            call_type=call_type,
            kwargs=kwargs,
            args=args,
        )
        kwargs = read.kwargs
        cached_result: object | None = read.cached_result
        if litellm.cache is not None and read.checked:
            if read.end_time is not None:
                cached_result = self._convert_cached_result_to_model_response(
                    cached_result=cached_result,
                    call_type=original_function.__name__,
                    kwargs=kwargs,
                    logging_obj=logging_obj,
                    model=read.model,
                    custom_llm_provider=kwargs.get("custom_llm_provider", None),
                    args=args,
                    stored_model_prefix=read.model_prefix,
                )
                if read.cache_age is not None:
                    _set_cached_hidden_param(cached_result, "cache_age", read.cache_age)
                if not _should_defer_streaming_cache_hit_callbacks(cached_result=cached_result):
                    # LOG SUCCESS
                    self._async_log_cache_hit_on_callbacks(
                        logging_obj=logging_obj,
                        cached_result=cached_result,
                        start_time=start_time,
                        end_time=read.end_time,
                        cache_hit=True,
                    )
                _set_cached_hidden_param(cached_result, "cache_key", self.hit_cache_key())
                return CachingHandlerResponse(cached_result=cached_result)
            elif (
                call_type == CallTypes.aembedding.value
                and cached_result is not None
                and isinstance(cached_result, list)
                and litellm.cache is not None
                and not isinstance(litellm.cache.cache, S3Cache)  # s3 doesn't support bulk writing. Exclude.
            ):
                (
                    final_embedding_cached_response,
                    embedding_all_elements_cache_hit,
                ) = self._process_async_embedding_cached_response(
                    final_embedding_cached_response=final_embedding_cached_response,
                    cached_result=cached_result,
                    kwargs=kwargs,
                    logging_obj=logging_obj,
                    start_time=start_time,
                    model=model,
                )
                return CachingHandlerResponse(
                    final_embedding_cached_response=final_embedding_cached_response,
                    embedding_all_elements_cache_hit=embedding_all_elements_cache_hit,
                    embedding_uncached_input=self.handle_kwargs_input_list_or_str(kwargs),
                    embedding_uncached_extra_body=extra_body_for_inputs(
                        kwargs.get("extra_body"), _missed_input_indexes(read.cached_result)
                    )
                    if has_per_input_extra_body(kwargs)
                    else kwargs.get("extra_body"),
                )

        verbose_logger.debug("CACHE RESULT: %s", cached_result)
        return CachingHandlerResponse(
            cached_result=cached_result,
            final_embedding_cached_response=final_embedding_cached_response,
        )

    _async_get_cache = async_get_cache

    def reads_cache(
        self,
        model: str,
        kwargs: dict[str, Any],  # pyright: ignore[reportExplicitAny]  # mutable-ok: the @client call kwargs, read as the wrapper reads them
    ) -> bool:
        if _is_response_cache_excluded(model=model, kwargs=kwargs):
            self.request_kwargs = _drop_logging_obj_from_kwargs(kwargs)
            return False
        return _caching_requested(kwargs) and not _cache_reads_disabled(kwargs)

    async def async_read_cache(
        self,
        model: str,
        original_function: Callable[..., object],
        logging_obj: LiteLLMLoggingObj,
        call_type: str,
        kwargs: Mapping[str, Any],  # pyright: ignore[reportExplicitAny]  # the @client call kwargs, read as the wrapper reads them
        args: tuple[object, ...],
    ) -> CacheRead:
        cache_check_start_time: Final = time.perf_counter()
        read_kwargs: Final = dict(kwargs)
        read_kwargs["parent_otel_span"] = get_parent_otel_span_from_kwargs(read_kwargs)
        if litellm.cache is None or not self._is_call_type_supported_by_cache(original_function=original_function):
            return CacheRead(kwargs=read_kwargs)
        verbose_logger.debug("Checking Async Cache")
        logging_obj.reset_caching_details()
        stored: Final = await self._retrieve_from_cache(
            call_type=call_type,
            kwargs=read_kwargs,
            args=args,
        )
        cache_check_end_time: Final = time.perf_counter()
        if _is_cache_miss(stored):
            return CacheRead(kwargs=read_kwargs, checked=True, cached_result=stored)
        cache_age: Final = _cache_age_seconds(cached_entry_timestamp(stored))
        cached_result: Final = _without_stored_entry_fields(stored)
        verbose_logger.debug("Cache Hit!")
        end_time: Final = datetime.datetime.now()
        provider_model, custom_llm_provider, _, _ = litellm.get_llm_provider(
            model=model,
            custom_llm_provider=read_kwargs.get("custom_llm_provider", None),
            api_base=read_kwargs.get("api_base", None),
            api_key=read_kwargs.get("api_key", None),
        )
        self._update_litellm_logging_obj_environment(
            logging_obj=logging_obj,
            model=provider_model,
            kwargs=read_kwargs,
            cached_result=cached_result,
            is_async=True,
            custom_llm_provider=custom_llm_provider,
            cache_duration_ms=(cache_check_end_time - cache_check_start_time) * 1000,
            cache_age=cache_age,
            entry_prompt_follows_key=_entry_prompt_follows_key(stored),
        )
        return CacheRead(
            kwargs=read_kwargs,
            checked=True,
            cached_result=cached_result,
            model=provider_model,
            end_time=end_time,
            model_prefix=_stored_model_prefix(stored),
            cache_age=cache_age,
        )

    def hit_cache_key(self) -> object:
        if litellm.cache is None:
            return None
        return (
            self.preset_cache_key
            or self.request_kwargs.get("cache_key")
            or litellm.cache.get_cache_key(**self.request_kwargs)
        )

    def sync_get_cache(
        self,
        model: str,
        original_function: Callable[..., object],
        logging_obj: LiteLLMLoggingObj,
        start_time: datetime.datetime,
        call_type: str,
        kwargs: dict[str, Any],
        args: tuple[object, ...] | None = None,
    ) -> CachingHandlerResponse:
        cached_result: object | None = None

        # Check if caching should be performed BEFORE doing expensive kwargs copy
        if _is_response_cache_excluded(model=model, kwargs=kwargs):
            self.request_kwargs = _drop_logging_obj_from_kwargs(kwargs)
            return CachingHandlerResponse(cached_result=None)
        if litellm.cache is not None and self._is_call_type_supported_by_cache(original_function=original_function):
            args = args or ()
            # Now that we confirmed caching will happen, prepare kwargs
            new_kwargs: Final = dict[str, object](kwargs)
            new_kwargs.update(
                convert_args_to_kwargs(
                    self.original_function,
                    args,
                )
            )
            if new_kwargs.get("metadata") is None:
                new_kwargs.pop("metadata", None)
            if _cache_reads_disabled(new_kwargs):
                self._remember_skipped_read_cache_key(original_function=original_function, kwargs=new_kwargs, args=())
                return CachingHandlerResponse(cached_result=None)
            self._remember_lookup_cache_key(new_kwargs)
            if new_kwargs.get("stream") is True and "cache_key" not in new_kwargs:
                new_kwargs["cache_key"] = self.preset_cache_key or litellm.cache.get_cache_key(**new_kwargs)
            self.request_kwargs = _drop_logging_obj_from_kwargs(new_kwargs)
            print_verbose("Checking Sync Cache")
            logging_obj.reset_caching_details()
            with response_cache_phase("get"):
                cached_result = litellm.cache.get_cache(
                    **_CacheCallKwargs(**new_kwargs, **self._known_cache_key_kwargs(new_kwargs))
                )
            if is_response_without_output(cached_result):
                verbose_logger.debug("LiteLLM Cache: cached response has no output, treating it as a miss")
                return CachingHandlerResponse(cached_result=None)
            if cached_result is not None:
                if json_contains(cached_result, "detail"):
                    # implies an error occurred
                    pass
                else:
                    call_type = original_function.__name__
                    per_input_entry: Final = call_type == CallTypes.embedding.value and _is_per_input_embedding_entry(
                        cached_result
                    )
                    expanded_entry: Final = (
                        _per_input_embedding_response(
                            cached=cached_result, request_input=new_kwargs.get("input"), fallback_model=model
                        )
                        if per_input_entry
                        else None
                    )
                    if per_input_entry and expanded_entry is None:
                        verbose_logger.debug("LiteLLM Cache: unusable per-input embedding entry, treating it as a miss")
                        return CachingHandlerResponse(cached_result=None)
                    expanded_hidden_params: Final = (
                        get_hidden_params(expanded_entry) if expanded_entry is not None else None
                    )
                    expanded_cache_age: Final = _finite_float(
                        expanded_hidden_params.get("cache_age") if expanded_hidden_params is not None else None
                    )
                    cache_age: Final = (
                        expanded_cache_age
                        if expanded_cache_age is not None
                        else _cache_age_seconds(cached_entry_timestamp(cached_result))
                    )
                    stored_response: Final = (
                        _without_stored_entry_fields(cached_result) if expanded_entry is None else expanded_entry
                    )
                    provider_model, custom_llm_provider, _, _ = litellm.get_llm_provider(
                        model=model or "",
                        custom_llm_provider=kwargs.get("custom_llm_provider", None),
                        api_base=kwargs.get("api_base", None),
                        api_key=kwargs.get("api_key", None),
                    )
                    self._update_litellm_logging_obj_environment(
                        logging_obj=logging_obj,
                        model=f"{custom_llm_provider}/{provider_model}",
                        kwargs=kwargs,
                        cached_result=stored_response,
                        original_response="",
                        is_async=False,
                        custom_llm_provider=custom_llm_provider,
                        cache_age=cache_age,
                        entry_prompt_follows_key=_entry_prompt_follows_key(cached_result),
                    )
                    try:
                        converted_result: Final = self._convert_cached_result_to_model_response(
                            cached_result=stored_response,
                            call_type=call_type,
                            kwargs=kwargs,
                            logging_obj=logging_obj,
                            model=model,
                            custom_llm_provider=kwargs.get("custom_llm_provider", None),
                            args=args,
                            stored_model_prefix=_stored_model_prefix(cached_result),
                        )
                    except Exception:
                        logging_obj.model_call_details["original_response"] = str(  # rebind-ok: failure callbacks
                            stored_response
                        )
                        raise
                    logging_obj.model_call_details["original_response"] = str(  # rebind-ok: callbacks read it later
                        converted_result
                    )

                    if cache_age is not None:
                        _set_cached_hidden_param(converted_result, "cache_age", cache_age)

                    cache_hit: Final = True
                    end_time: Final = datetime.datetime.now()

                    if not is_internal_call.get() and not _should_defer_streaming_cache_hit_callbacks(
                        cached_result=converted_result
                    ):
                        logging_obj.handle_sync_cache_hit_success_callbacks(
                            result=converted_result,
                            start_time=start_time,
                            end_time=end_time,
                            cache_hit=cache_hit,
                        )
                    cache_key: Final = (
                        self.preset_cache_key
                        or self.request_kwargs.get("cache_key")
                        or litellm.cache.get_cache_key(**self.request_kwargs)
                    )
                    _set_cached_hidden_param(converted_result, "cache_key", cache_key)
                    return CachingHandlerResponse(cached_result=converted_result)
        return CachingHandlerResponse(cached_result=cached_result)

    _sync_get_cache = sync_get_cache

    def _remember_lookup_cache_key(self, call_kwargs: Mapping[str, object]) -> None:
        cache: Final = litellm.cache
        if cache is None or self.preset_cache_key is not None or cache.should_use_cache(**call_kwargs) is not True:
            return
        try:
            self.preset_cache_key = _request_cache_key(call_kwargs) or cache.get_cache_key(
                **{key: value for key, value in call_kwargs.items() if key != "cache_key"}
            )
        except Exception as key_error:  # noqa: BLE001  # like Cache.get_cache, an unkeyable request is just not cached
            verbose_logger.debug("LiteLLM Cache: could not compute the cache key: %s", key_error)

    def _remember_skipped_read_cache_key(
        self, original_function: Callable[..., object], kwargs: Mapping[str, object], args: tuple[object, ...]
    ) -> None:
        if litellm.cache is None or not _caching_requested(kwargs) or not _cache_reads_disabled(kwargs):
            return
        call_kwargs: Final = {**kwargs, **convert_args_to_kwargs(original_function, args)}
        if self.should_store_result_in_cache(original_function=original_function, kwargs=call_kwargs):
            self._remember_lookup_cache_key(call_kwargs)

    def _known_cache_key_kwargs(self, kwargs: Mapping[str, object]) -> Mapping[str, object]:
        if self.preset_cache_key is None or "cache_key" in kwargs:
            return {}
        return {"cache_key": self.preset_cache_key}

    def handle_kwargs_input_list_or_str(self, kwargs: dict[str, object]) -> list[EmbeddingCacheInputElement]:
        """
        Handles the input of kwargs['input'] being a list or a string
        """
        if isinstance(kwargs["input"], str):
            return [kwargs["input"]]
        elif isinstance(kwargs["input"], list):
            return kwargs["input"]
        else:
            raise litellm.BadRequestError(
                message="input must be a string or a list of strings and content blocks",
                model=str(kwargs.get("model")),
                llm_provider=str(kwargs.get("custom_llm_provider")),
            )

    def _extract_model_from_cached_results(self, non_null_list: Sequence[tuple[int, CachedEmbedding]]) -> str | None:
        """
        Helper method to extract the model name from cached results.

        Args:
            non_null_list: List of (idx, cr) tuples where cr is the cached result dict

        Returns:
            Optional[str]: The model name if found, None otherwise
        """
        for _, cr in non_null_list:
            if isinstance(cr, dict) and cr.get("model"):
                return cr["model"]
        return None

    @staticmethod
    def _model_prefix_from_cached_results(cached_result: Sequence[CachedEmbedding | None]) -> str | None:
        entries: Final = (as_str_mapping(cr) for cr in cached_result)
        first_with_model: Final = next((entry for entry in entries if entry is not None and entry.get("model")), None)
        prefix: Final = None if first_with_model is None else first_with_model.get("litellm_model_prefix")
        return prefix if isinstance(prefix, str) else None

    def _process_async_embedding_cached_response(
        self,
        final_embedding_cached_response: EmbeddingResponse | None,
        cached_result: list[CachedEmbedding | None],
        kwargs: dict[str, Any],
        logging_obj: LiteLLMLoggingObj,
        start_time: datetime.datetime,
        model: str,
    ) -> tuple[EmbeddingResponse | None, bool]:
        """
        Returns the final embedding cached response and a boolean indicating if all elements in the list have a cache hit

        For embedding responses, there can be a cache hit for some of the inputs in the list and a cache miss for others
        This function processes the cached embedding responses and returns the final embedding cached response and a boolean indicating if all elements in the list have a cache hit

        Args:
            final_embedding_cached_response: Optional[EmbeddingResponse]:
            cached_result: List[Optional[Dict[str, Any]]]:
            kwargs: Dict[str, Any]:
            logging_obj: LiteLLMLoggingObj:
            start_time: datetime.datetime:
            model: str:

        Returns:
            Tuple[Optional[EmbeddingResponse], bool]:
            Returns the final embedding cached response and a boolean indicating if all elements in the list have a cache hit


        """
        embedding_all_elements_cache_hit: bool = False
        remaining_list: Final[list[EmbeddingCacheInputElement]] = []
        kwargs_input_as_list: Final = self.handle_kwargs_input_list_or_str(kwargs)
        for idx, cr in enumerate(cached_result):
            if cr is None:
                remaining_list.append(kwargs_input_as_list[idx])
        non_null_list: Final[tuple[tuple[int, CachedEmbedding], ...]] = tuple(
            (idx, cr) for idx, cr in enumerate(cached_result) if cr is not None
        )
        kwargs["input"] = remaining_list
        cache_age: Final[float | None] = _oldest_embedding_cache_age(non_null_list)
        if len(non_null_list) > 0:
            # Use the model from the first non-null cached result, fallback to kwargs if not present
            model_name = self._extract_model_from_cached_results(non_null_list)
            if not model_name:
                model_name = kwargs.get("model")
            model_prefix: Final = self._model_prefix_from_cached_results(cached_result)
            final_embedding_cached_response = EmbeddingResponse(
                model=model_name,
                data=[None] * len(kwargs_input_as_list),
                hidden_params={
                    "cache_hit": True,
                    **({} if cache_age is None else {"cache_age": cache_age}),
                    **({} if model_prefix is None else {LITELLM_MODEL_PREFIX_HIDDEN_PARAM: model_prefix}),
                },
            )

            prompt_tokens = 0
            aggregated_details: dict | None = None
            for val in non_null_list:
                idx, cr = val  # (idx, cr) tuple
                if cr is not None:
                    embedding_data = cr.get("embedding")
                    if embedding_data is not None:
                        final_embedding_cached_response.data[idx] = Embedding(
                            embedding=embedding_data,
                            index=idx,
                            object="embedding",
                        )
                    cached_prompt_tokens = cr.get("prompt_tokens")
                    if cached_prompt_tokens is not None:
                        prompt_tokens += cached_prompt_tokens
                    elif isinstance(kwargs_input_as_list[idx], str):
                        prompt_tokens += _count_text_tokens(kwargs_input_as_list[idx])
                    # Aggregate prompt_tokens_details from cached items
                    item_details = cr.get("prompt_tokens_details")
                    if item_details:
                        if aggregated_details is None:
                            aggregated_details = {}
                        for key, value in item_details.items():
                            if isinstance(value, (int, float)):
                                aggregated_details[key] = aggregated_details.get(key, 0) + value
                            else:
                                aggregated_details[key] = value

            ## USAGE
            from litellm.types.utils import PromptTokensDetailsWrapper

            prompt_tokens_details: PromptTokensDetailsWrapper | None = None
            if aggregated_details:
                try:
                    prompt_tokens_details = PromptTokensDetailsWrapper(**aggregated_details)
                except Exception:
                    prompt_tokens_details = None
            usage: Final = Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=0,
                total_tokens=prompt_tokens,
                prompt_tokens_details=prompt_tokens_details,
            )
            final_embedding_cached_response.usage = usage
        if len(remaining_list) == 0:
            # LOG SUCCESS
            cache_hit: Final = True
            embedding_all_elements_cache_hit = True
            end_time: Final = datetime.datetime.now()
            (
                model,
                custom_llm_provider,
                dynamic_api_key,
                api_base,
            ) = litellm.get_llm_provider(
                model=model,
                custom_llm_provider=kwargs.get("custom_llm_provider", None),
                api_base=kwargs.get("api_base", None),
                api_key=kwargs.get("api_key", None),
            )

            self._update_litellm_logging_obj_environment(
                logging_obj=logging_obj,
                model=model,
                kwargs=kwargs,
                cached_result=final_embedding_cached_response,
                is_async=True,
                is_embedding=True,
                custom_llm_provider=custom_llm_provider,
                cache_age=cache_age,
            )
            self._async_log_cache_hit_on_callbacks(
                logging_obj=logging_obj,
                cached_result=final_embedding_cached_response,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
            )
            return final_embedding_cached_response, embedding_all_elements_cache_hit
        return final_embedding_cached_response, embedding_all_elements_cache_hit

    def combine_usage(self, usage1: Usage, usage2: Usage) -> Usage:
        return Usage(
            prompt_tokens=usage1.prompt_tokens + usage2.prompt_tokens,
            completion_tokens=usage1.completion_tokens + usage2.completion_tokens,
            total_tokens=usage1.total_tokens + usage2.total_tokens,
            prompt_tokens_details=self._merge_prompt_tokens_details(
                usage1.prompt_tokens_details,
                usage2.prompt_tokens_details,
            ),
        )

    def _merge_prompt_tokens_details(
        self,
        details1: Optional["PromptTokensDetailsWrapper"],
        details2: Optional["PromptTokensDetailsWrapper"],
    ) -> Optional["PromptTokensDetailsWrapper"]:
        """Merge two PromptTokensDetailsWrapper objects by summing numeric fields."""
        if details1 is None and details2 is None:
            return None
        if details1 is None:
            return details2
        if details2 is None:
            return details1

        dict1: Final = _prompt_tokens_details_as_mapping(details1)
        dict2: Final = _prompt_tokens_details_as_mapping(details2)

        merged: Final[dict[str, object]] = {}
        for key in set(dict1.keys()) | set(dict2.keys()):
            v1 = dict1.get(key, 0)
            v2 = dict2.get(key, 0)
            if isinstance(v1, (int, float)) and isinstance(v2, (int, float)):
                merged[key] = v1 + v2
            elif isinstance(v1, dict) and isinstance(v2, dict):
                # Recursively merge nested dicts (e.g. cache_creation_token_details)
                nested: dict[object, object] = {}
                for nk in set(v1.keys()) | set(v2.keys()):
                    nv1 = v1.get(nk, 0)
                    nv2 = v2.get(nk, 0)
                    if isinstance(nv1, (int, float)) and isinstance(nv2, (int, float)):
                        nested[nk] = nv1 + nv2
                    elif nv1:
                        nested[nk] = nv1
                    else:
                        nested[nk] = nv2
                merged[key] = nested
            elif v1:
                merged[key] = v1
            else:
                merged[key] = v2

        if not merged:
            return None

        from litellm.types.utils import PromptTokensDetailsWrapper

        try:
            return PromptTokensDetailsWrapper(**merged)
        except Exception:
            return None

    def combine_cached_embedding_response_with_api_result(
        self,
        _caching_handler_response: CachingHandlerResponse,
        embedding_response: EmbeddingResponse,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> EmbeddingResponse:
        """
        Combines the cached embedding response with the API EmbeddingResponse

        For caching there can be a cache hit for some of the inputs in the list and a cache miss for others
        This function combines the cached embedding response with the API EmbeddingResponse

        Args:
            caching_handler_response: CachingHandlerResponse:
            embedding_response: EmbeddingResponse:

        Returns:
            EmbeddingResponse:
        """
        if _caching_handler_response.final_embedding_cached_response is None:
            return embedding_response

        cached: Final = _caching_handler_response.final_embedding_cached_response
        fresh_items: Final = iter(embedding_response.data or ())
        merged_usage: Final = (
            self.combine_usage(usage1=cached.usage, usage2=embedding_response.usage)
            if cached.usage is not None and embedding_response.usage is not None
            else cached.usage
        )
        cached_hidden_params: Final = cached.hidden_params
        merged: Final = EmbeddingResponse(
            model=cached.model,
            data=[
                item
                if item is not None
                else Embedding(embedding=next(fresh_items)["embedding"], index=position, object="embedding")
                for position, item in enumerate(cached.data)
            ],
            usage=merged_usage,
            hidden_params={
                **cached_hidden_params,
                "cache_hit": True,
            },
            _response_headers=cached._response_headers,
        )
        merged._response_ms = (end_time - start_time).total_seconds() * 1000
        return merged

    _combine_cached_embedding_response_with_api_result = combine_cached_embedding_response_with_api_result

    def async_log_cache_hit_on_callbacks(
        self,
        logging_obj: LiteLLMLoggingObj,
        cached_result: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
        cache_hit: bool,
    ) -> None:
        """
        Helper function to log the success of a cached result on callbacks

        Args:
            logging_obj (LiteLLMLoggingObj): The logging object.
            cached_result: The cached result.
            start_time (datetime): The start time of the operation.
            end_time (datetime): The end time of the operation.
            cache_hit (bool): Whether it was a cache hit.

        An internal sub-call's hit fires nothing, since the parent call that folds it in logs it.
        """
        if is_internal_call.get():
            return

        if logging_obj.defer_async_logging and not logging_obj.stream:
            from litellm.utils import dispatch_success_logging

            logging_obj.model_call_details["cache_hit"] = cache_hit  # rebind-ok: capture cache status before deferring
            dispatch_success_logging(logging_obj, cached_result, start_time, end_time, False, False)
            return

        if not logging_obj.claim_async_success_log():
            return

        from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

        logging_obj.mark_async_success_log_enqueued()
        GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(
            async_coroutine=logging_obj.async_success_handler(
                result=cached_result,
                start_time=start_time,
                end_time=end_time,
                cache_hit=cache_hit,
            ),
            on_discard=logging_obj.release_held_sync_success,
        )

        logging_obj.handle_sync_success_callbacks_for_async_calls(
            result=cached_result,
            start_time=start_time,
            end_time=end_time,
            cache_hit=cache_hit,
        )

    _async_log_cache_hit_on_callbacks = async_log_cache_hit_on_callbacks

    async def _retrieve_from_cache(
        self, call_type: str, kwargs: dict[str, object], args: tuple[object, ...]
    ) -> object | None:
        """
        Internal method to
        - get cache key
        - check what type of cache is used - Redis, RedisSemantic, Qdrant, S3
        - async get cache value
        - return the cached value

        Args:
            call_type: str:
            kwargs: Dict[str, Any]:
            args: Optional[Tuple[Any, ...]] = None:

        Returns:
            Optional[Any]:
        Raises:
            None
        """
        if litellm.cache is None:
            return None

        new_kwargs: Final = kwargs.copy()
        new_kwargs.update(
            convert_args_to_kwargs(
                self.original_function,
                args,
            )
        )
        if new_kwargs.get("metadata") is None:
            new_kwargs.pop("metadata", None)
        model_value: Final = new_kwargs.get("model")
        model: Final = model_value if isinstance(model_value, str) else None
        self.request_kwargs = _drop_logging_obj_from_kwargs(new_kwargs)
        if _is_response_cache_excluded(model=model, kwargs=new_kwargs):
            return None
        if new_kwargs.get("stream") is True and "cache_key" not in new_kwargs:
            new_kwargs["cache_key"] = litellm.cache.get_cache_key(**new_kwargs)
        cached_result: object | None = None
        if call_type == CallTypes.aembedding.value:
            scoped_controls: Final = (
                {"cache": new_kwargs["cache"]}
                if not litellm.cache.is_semantic_cache() and semantic_cache_policy(new_kwargs) is not None
                else {}
            )
            new_kwargs["input"] = self.handle_kwargs_input_list_or_str(new_kwargs)
            tasks: Final[list[Awaitable[object]]] = []
            for idx, i in enumerate(new_kwargs["input"]):
                preset_cache_key = litellm.cache.get_cache_key(**kwargs_for_input(new_kwargs, i, idx))
                tasks.append(
                    litellm.cache.async_get_cache(
                        cache_key=preset_cache_key,
                        dynamic_cache_object=self.dual_cache,
                        **scoped_controls,
                    )
                )
            with response_cache_phase("get"):
                entries: Final = await asyncio.gather(*tasks)
            cached_result = [_current_format_embedding_entry(entry) for entry in entries]
            ## check if cached result is None ##
            if cached_result is not None and isinstance(cached_result, list):
                # set cached_result to None if all elements are None
                if all(result is None for result in cached_result):
                    cached_result = None
        else:
            request_kwargs: Final = new_kwargs.copy()
            request_cache_key: Final = _request_cache_key(request_kwargs)
            request_kwargs.pop("cache_key", None)
            if litellm.cache.supports_async() is True:
                ## check if dual cache is supported ##
                self.preset_cache_key = request_cache_key or litellm.cache.get_cache_key(**request_kwargs)
                with response_cache_phase("get"):
                    cached_result = await litellm.cache.async_get_cache(
                        dynamic_cache_object=self.dual_cache,
                        cache_key=self.preset_cache_key,
                        **request_kwargs,
                    )
            else:  # fallback for caches that don't support async
                self.preset_cache_key = request_cache_key or litellm.cache.get_cache_key(**request_kwargs)
                with response_cache_phase("get"):
                    cached_result = litellm.cache.get_cache(
                        dynamic_cache_object=self.dual_cache,
                        cache_key=self.preset_cache_key,
                        **request_kwargs,
                    )
        if is_response_without_output(cached_result):
            verbose_logger.debug("LiteLLM Cache: cached response has no output, treating it as a miss")
            self._forget_worker_copy()
            return None
        return cached_result

    def _forget_worker_copy(self) -> None:
        """Drop this worker's memory copy of a stored response without output, so the next read reaches Redis,
        where the refill lands: the text completion and messages writers skip the memory tier."""
        if self.dual_cache is None or self.preset_cache_key is None:
            return
        self.dual_cache.in_memory_cache.delete_cache(self.preset_cache_key)

    def _convert_cached_result_to_model_response(
        self,
        cached_result: object,
        call_type: str,
        kwargs: dict[str, object],
        logging_obj: LiteLLMLoggingObj,
        model: str,
        args: tuple[object, ...],
        custom_llm_provider: object = None,
        stored_model_prefix: str | None = None,
    ) -> object:
        """
        Internal method to process the cached result

        Checks the call type and converts the cached result to the appropriate model response object
        example if call type is text_completion -> returns TextCompletionResponse object

        Args:
            cached_result: Any:
            call_type: str:
            kwargs: Dict[str, Any]:
            logging_obj: LiteLLMLoggingObj:
            model: str:
            custom_llm_provider: Optional[str] = None:
            args: Optional[Tuple[Any, ...]] = None:
            stored_model_prefix: the provider prefix the cache entry recorded, if any

        Returns:
            Optional[Any]:
        """
        from litellm.utils import convert_to_model_response_object

        if (call_type == CallTypes.acompletion.value or call_type == CallTypes.completion.value) and isinstance(
            cached_result, dict
        ):
            if _stream_replay_requested(kwargs):
                cached_result = self._convert_cached_stream_response(
                    cached_result=cached_result,
                    call_type=call_type,
                    logging_obj=logging_obj,
                    model=model,
                    stored_model_prefix=stored_model_prefix,
                )
            else:
                cached_result = convert_to_model_response_object(
                    response_object=cached_result,
                    model_response_object=ModelResponse(),
                    preserve_stored_finish_reason=True,
                )
        if (
            call_type == CallTypes.atext_completion.value or call_type == CallTypes.text_completion.value
        ) and isinstance(cached_result, dict):
            if _stream_replay_requested(kwargs):
                cached_result = self._convert_cached_stream_response(
                    cached_result=cached_result,
                    call_type=call_type,
                    logging_obj=logging_obj,
                    model=model,
                    stored_model_prefix=stored_model_prefix,
                )
            else:
                cached_result = TextCompletionResponse(**cached_result)
        elif (call_type == CallTypes.aembedding.value or call_type == CallTypes.embedding.value) and isinstance(
            cached_result, dict
        ):
            cached_result = convert_to_model_response_object(
                response_object=cached_result,
                model_response_object=EmbeddingResponse(),
                response_type="embedding",
            )

        elif (call_type == CallTypes.arerank.value or call_type == CallTypes.rerank.value) and isinstance(
            cached_result, dict
        ):
            cached_result = convert_to_model_response_object(
                response_object=cached_result,
                model_response_object=None,
                response_type="rerank",
            )
        elif (call_type == CallTypes.atranscription.value or call_type == CallTypes.transcription.value) and isinstance(
            cached_result, dict
        ):
            hidden_params: Final = {
                "model": "whisper-1",
                "custom_llm_provider": custom_llm_provider,
                "cache_hit": True,
            }
            cached_result = convert_to_model_response_object(
                response_object=cached_result,
                model_response_object=TranscriptionResponse(),
                response_type="audio_transcription",
                hidden_params=hidden_params,
            )
        elif (
            call_type == CallTypes.anthropic_messages.value or call_type == CallTypes.aanthropic_messages.value
        ) and isinstance(cached_result, dict):
            from litellm.llms.anthropic.messages.native.response_cache import (
                convert_cached_anthropic_messages_result,
            )

            cached_result = convert_cached_anthropic_messages_result(
                cached_result=cached_result,
                logging_obj=logging_obj,
                kwargs=kwargs,
            )
        elif (call_type == "aresponses" or call_type == "responses") and isinstance(cached_result, dict):
            use_chat_completion_cache: Final = _is_chat_completion_cached_dict(cached_result)
            if use_chat_completion_cache:
                if _stream_replay_requested(kwargs):
                    bridge_call_type: Final = (
                        CallTypes.acompletion.value if call_type == "aresponses" else CallTypes.completion.value
                    )
                    cached_result = self._convert_cached_stream_response(
                        cached_result=cached_result,
                        call_type=bridge_call_type,
                        logging_obj=logging_obj,
                        model=model,
                        stored_model_prefix=stored_model_prefix,
                    )
                else:
                    cached_result = convert_to_model_response_object(
                        response_object=cached_result,
                        model_response_object=ModelResponse(),
                        preserve_stored_finish_reason=True,
                    )
            else:
                from litellm.responses.streaming_iterator import (
                    CachedResponsesAPIStreamingIterator,
                )

                response_obj: Final = ResponsesAPIResponse(**cached_result)
                _set_cached_hidden_param(response_obj, "cache_hit", True)
                if stored_model_prefix is not None:
                    _set_cached_hidden_param(response_obj, LITELLM_MODEL_PREFIX_HIDDEN_PARAM, stored_model_prefix)

                if _stream_replay_requested(kwargs):
                    cached_result = CachedResponsesAPIStreamingIterator(
                        response=response_obj,
                        logging_obj=logging_obj,
                        request_data=kwargs,
                        call_type=call_type,
                    )
                else:
                    cached_result = response_obj

        if stored_model_prefix is not None:
            _set_cached_hidden_param(cached_result, LITELLM_MODEL_PREFIX_HIDDEN_PARAM, stored_model_prefix)
            logging_obj.record_cached_model_prefix(stored_model_prefix)
        _set_cached_hidden_param(cached_result, "cache_hit", True)

        #########################################################
        # Add final timing metrics to the cached result
        #########################################################
        update_response_metadata(
            result=cached_result,
            logging_obj=logging_obj,
            model=model,
            kwargs=kwargs,
            start_time=self.start_time,
            end_time=datetime.datetime.now(),
            cache_hit=True,
        )
        return cached_result

    def _convert_cached_stream_response(
        self,
        cached_result: dict[str, object],
        call_type: str,
        logging_obj: LiteLLMLoggingObj,
        model: str,
        stored_model_prefix: str | None,
    ) -> CustomStreamWrapper:
        from litellm.litellm_core_utils.streaming_chunk_builder_utils import a_callback_can_rewrite_replies
        from litellm.utils import (
            CustomStreamWrapper,
            convert_to_streaming_response,
            convert_to_streaming_response_async,
        )

        replayed_result: Final = _without_logprobs(cached_result) if a_callback_can_rewrite_replies() else cached_result
        _stream_cached_result: AsyncGenerator[ModelResponseStream, None] | Generator[ModelResponseStream, None, None]
        if call_type == CallTypes.acompletion.value or call_type == CallTypes.atext_completion.value:
            _stream_cached_result = convert_to_streaming_response_async(
                response_object=replayed_result,
            )
        else:
            _stream_cached_result = convert_to_streaming_response(
                response_object=replayed_result,
            )
        return CustomStreamWrapper(
            completion_stream=_stream_cached_result,
            model=model,
            custom_llm_provider="cached_response",
            logging_obj=logging_obj,
            stored_finish_reason_indices=_stored_finish_reason_indices(cached_result),
            recorded_model_prefix=stored_model_prefix or "",
        )

    async def async_set_cache(
        self,
        result: object,
        original_function: Callable[..., object],
        kwargs: Mapping[str, object],
        args: tuple[object, ...] | None = None,
    ):
        """
        Internal method to check the type of the result & cache used and adds the result to the cache accordingly

        Args:
            result: Any:
            original_function: Callable:
            kwargs: Dict[str, Any]:
            args: Optional[Tuple[Any, ...]] = None:

        Returns:
            None
        Raises:
            None
        """
        from litellm.litellm_core_utils.core_helpers import (
            get_parent_otel_span_from_kwargs,
        )

        if litellm.cache is None:
            return
        if is_response_without_output(result):
            verbose_logger.debug("LiteLLM Cache: not caching a response with no output")
            return
        cache: Final = litellm.cache

        new_kwargs: Final = dict(kwargs)
        new_kwargs.update(
            convert_args_to_kwargs(
                original_function,
                args,
            )
        )
        if is_response_missing_dropped_web_search(result, new_kwargs):
            verbose_logger.debug("LiteLLM Cache: not caching a response answered without the requested web search")
            return
        parent_otel_span: Final = get_parent_otel_span_from_kwargs(new_kwargs)
        new_kwargs["parent_otel_span"] = parent_otel_span
        # [OPTIONAL] ADD TO CACHE
        lookup_cache_key: Final = self._known_cache_key_kwargs(new_kwargs)
        if self.should_store_result_in_cache(original_function=original_function, kwargs=new_kwargs):
            if (
                isinstance(result, litellm.ModelResponse)
                or isinstance(result, litellm.EmbeddingResponse)
                or isinstance(result, TranscriptionResponse)
                or isinstance(result, RerankResponse)
                or isinstance(result, ResponsesAPIResponse)
            ):
                if (
                    isinstance(result, EmbeddingResponse)
                    and not isinstance(cache.cache, S3Cache)  # s3 doesn't support bulk writing. Exclude.
                ):
                    create_cache_write_task(
                        lambda: cache.async_add_cache_pipeline(
                            result, dynamic_cache_object=self.dual_cache, **new_kwargs
                        )
                    )
                else:
                    stored_response: Final = serialized_response(result)
                    create_cache_write_task(
                        lambda: cache.async_add_cache(
                            stored_response,
                            dynamic_cache_object=self.dual_cache,
                            **new_kwargs,
                            **lookup_cache_key,
                        )
                    )
            else:
                create_cache_write_task(
                    lambda: cache.async_add_cache(
                        _with_bridged_model_prefix(result, new_kwargs.get("litellm_logging_obj")),
                        **_CacheCallKwargs(**new_kwargs, **lookup_cache_key),
                    )
                )

    def sync_set_cache(
        self,
        result: object,
        kwargs: dict[str, object],
        args: tuple[object, ...] | None = None,
    ):
        """
        Sync internal method to add the result to the cache
        """
        if litellm.cache is None:
            return
        if is_response_without_output(result):
            verbose_logger.debug("LiteLLM Cache: not caching a response with no output")
            return

        new_kwargs: Final = kwargs.copy()
        new_kwargs.update(
            convert_args_to_kwargs(
                self.original_function,
                args,
            )
        )
        if is_response_missing_dropped_web_search(result, new_kwargs):
            verbose_logger.debug("LiteLLM Cache: not caching a response answered without the requested web search")
            return

        if self.should_store_result_in_cache(original_function=self.original_function, kwargs=new_kwargs):
            with response_cache_phase("set"):
                litellm.cache.add_cache(result, **new_kwargs, **self._known_cache_key_kwargs(new_kwargs))

        return

    def should_store_result_in_cache(
        self, original_function: Callable[..., object], kwargs: Mapping[str, object]
    ) -> bool:
        """
        Helper function to determine if the result should be stored in the cache.

        Returns:
            bool: True if the result should be stored in the cache, False otherwise.
        """
        model_value: Final = kwargs.get("model")
        model: Final = model_value if isinstance(model_value, str) else None
        cache_options_value: Final = kwargs.get("cache")
        cache_options: Final[Mapping[str, object]] = (
            TypeAdapter(Mapping[str, object]).validate_python(cache_options_value)
            if isinstance(cache_options_value, Mapping)
            else {}
        )
        no_store: Final = cache_options.get("no-store", False)
        return (
            not _is_response_cache_excluded(model=model, kwargs=kwargs)
            and self._is_call_type_supported_by_cache(original_function=original_function)
            and no_store is not True
        )

    _should_store_result_in_cache = should_store_result_in_cache

    def wrap_streaming_result_for_cache(
        self, result: _StreamResultT, call_type: str
    ) -> "_StreamResultT | AnthropicMessagesStreamCacheWriter":
        if call_type not in (
            CallTypes.anthropic_messages.value,
            CallTypes.aanthropic_messages.value,
        ):
            return result
        if litellm.cache is None or not self.should_store_result_in_cache(
            original_function=self.original_function, kwargs=self.request_kwargs
        ):
            return result
        if not isinstance(result, AsyncIterator):
            return result
        from litellm.llms.anthropic.messages.native.response_cache import (
            AnthropicMessagesStreamCacheWriter,
        )

        return AnthropicMessagesStreamCacheWriter(stream=result, caching_handler=self)

    def _is_call_type_supported_by_cache(
        self,
        original_function: Callable[..., object],
    ) -> bool:
        """
        Helper function to determine if the call type is supported by the cache.

        call types are acompletion, aembedding, atext_completion, atranscription, arerank

        Defined on `litellm.types.utils.CallTypes`

        Returns:
            bool: True if the call type is supported by the cache, False otherwise.
        """
        if litellm.cache is None or litellm.cache.supported_call_types is None:
            return False
        call_type: Final = str(original_function.__name__)
        covering_call_types: Final = ("aresponses", "responses") if call_type == "aresponses" else (call_type,)
        return any(name in litellm.cache.supported_call_types for name in covering_call_types)

    async def add_streaming_response_to_cache(self, processed_chunk: ModelResponse) -> None:
        """
        Internal method to add the streaming response to the cache


        - If 'streaming_chunk' has a 'finish_reason' then assemble a litellm.ModelResponse object
        - Else append the chunk to self.async_streaming_chunks

        """

        if not self.should_store_result_in_cache(
            original_function=self.original_function,
            kwargs=self.request_kwargs,
        ):
            return
        complete_streaming_response: Final[ModelResponse | TextCompletionResponse | None] = (
            assemble_complete_response_from_streaming_chunks(
                result=processed_chunk,
                start_time=self.start_time,
                end_time=datetime.datetime.now(),
                request_kwargs=self.request_kwargs,
                streaming_chunks=self.async_streaming_chunks,
                is_async=True,
            )
        )
        if complete_streaming_response is None or _assembled_stream_without_output(complete_streaming_response):
            return
        await self.async_set_cache(
            result=complete_streaming_response,
            original_function=self.original_function,
            kwargs=self.request_kwargs,
        )

    _add_streaming_response_to_cache = add_streaming_response_to_cache

    def sync_add_streaming_response_to_cache(self, processed_chunk: ModelResponse) -> None:
        """
        Sync internal method to add the streaming response to the cache
        """
        if not self.should_store_result_in_cache(
            original_function=self.original_function,
            kwargs=self.request_kwargs,
        ):
            return
        complete_streaming_response: Final[ModelResponse | TextCompletionResponse | None] = (
            assemble_complete_response_from_streaming_chunks(
                result=processed_chunk,
                start_time=self.start_time,
                end_time=datetime.datetime.now(),
                request_kwargs=self.request_kwargs,
                streaming_chunks=self.sync_streaming_chunks,
                is_async=False,
            )
        )

        if complete_streaming_response is None or _assembled_stream_without_output(complete_streaming_response):
            return
        self.sync_set_cache(
            result=complete_streaming_response,
            kwargs=self.request_kwargs,
        )

    _sync_add_streaming_response_to_cache = sync_add_streaming_response_to_cache

    def _update_litellm_logging_obj_environment(
        self,
        logging_obj: LiteLLMLoggingObj,
        model: str,
        kwargs: Mapping[str, object],
        cached_result: object,
        is_async: bool,
        is_embedding: bool = False,
        custom_llm_provider: str | None = None,
        cache_duration_ms: float | None = None,
        cache_age: float | None = None,
        entry_prompt_follows_key: bool = False,
        original_response: str | None = None,
    ):
        """
        Helper function to update the LiteLLMLoggingObj environment variables.

        Args:
            logging_obj (LiteLLMLoggingObj): The logging object to update.
            model (str): The model being used.
            kwargs (Dict[str, Any]): The keyword arguments from the original function call.
            cached_result (Any): The cached result to log.
            is_async (bool): Whether the call is asynchronous or not.
            is_embedding (bool): Whether the call is for embeddings or not.
            custom_llm_provider (Optional[str]): The custom llm provider being used.

        Returns:
            None
        """
        request_kwargs: Final = dict[str, object](kwargs)
        litellm_params: Final = {
            "logger_fn": kwargs.get("logger_fn", None),
            "acompletion": is_async,
            "api_base": kwargs.get("api_base", ""),
            "metadata": kwargs.get("metadata", {}),
            "model_info": kwargs.get("model_info", {}),
            "proxy_server_request": kwargs.get("proxy_server_request", None),
            "stream_response": kwargs.get("stream_response", {}),
            "custom_llm_provider": custom_llm_provider,
            "vertex_location": kwargs.get("vertex_location") or kwargs.get("vertex_ai_location"),
        }

        if litellm.cache is not None:
            litellm_params["preset_cache_key"] = (
                self.preset_cache_key or litellm.cache.get_preset_cache_key_from_kwargs(**request_kwargs)
            )
            litellm_params[CACHE_HIT_MAY_KEEP_PROMPT_FIELDS] = (
                entry_prompt_follows_key
                and asks_for_prompt_derived_fields(request_kwargs)
                and litellm.cache.derives_key_from_request(request_kwargs)
                and not prompt_is_filled_after_the_cache_lookup(model, request_kwargs)
            )
        else:
            litellm_params["preset_cache_key"] = None

        logging_obj.model_call_details.pop("model_id", None)
        logging_obj.update_environment_variables(
            model=model,
            user=kwargs.get("user", None),
            optional_params={},
            litellm_params=litellm_params,
            input=(request_kwargs.get("messages", "") if not is_embedding else request_kwargs.get("input", "")),
            api_key=request_kwargs.get("api_key", None),
            original_response=str(cached_result) if original_response is None else original_response,
            additional_args=None,
            stream=request_kwargs.get("stream", False),
            custom_llm_provider=custom_llm_provider,
        )
        from litellm.utils import call_headers

        logging_obj.record_call_credential(request_kwargs.get("api_key"), call_headers(request_kwargs))

        resolved_cache_age: Final = _finite_float(cache_age)
        logging_obj.caching_details = (  # rebind-ok: records cache hit metadata on the caller's logging object
            CachingDetails(
                cache_hit=True,
                cache_duration_ms=cache_duration_ms,
                cache_age=resolved_cache_age,
            )
            if resolved_cache_age is not None
            else CachingDetails(
                cache_hit=True,
                cache_duration_ms=cache_duration_ms,
            )
        )


def convert_args_to_kwargs(
    original_function: Callable[..., object],
    args: tuple[object, ...] | None = None,
) -> dict[str, object]:
    # Get the signature of the original function
    signature: Final = inspect.signature(original_function)

    # Get parameter names in the order they appear in the original function
    param_names: Final = list(signature.parameters.keys())

    # Create a mapping of positional arguments to parameter names
    args_to_kwargs: Final[dict[str, object]] = {}
    if args:
        for index, arg in enumerate(args):
            if index < len(param_names):
                param_name = param_names[index]
                args_to_kwargs[param_name] = arg

    return args_to_kwargs
